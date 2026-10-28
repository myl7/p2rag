// The server side of one query: the query-validity gate, dot product,
// secret shuffle, the selection levels of the profile, the final all-pairs
// stage, and the payload assembly.
//
// Correctness-critical conventions:
// - The compared value is the composite key w_j = u_j * 2^b + j, formed
//   locally before the shuffle (S0 adds j; pre-shuffle positions are
//   public). All keys are distinct, so c = 1{w_first >= w_second} always
//   means "first ranks above second" and pair orientation is irrelevant.
// - All branch decisions depend only on public data (opened masked values,
//   opened ranks/counts, the fixed profile), never on secret shares.
//
// Query validity (malicious users): the servers must verify p is in the
// valid set (|p_n| <= 2^16 and ||p||^2 <= T) BEFORE any selection branch,
// at a fixed point of the protocol, so the reject time never depends on
// the corpus. The gate adds no rounds: the norm opening v rides on the
// shuffle messages, the verdict share e rides on the level-1 slot (z)
// opening, and both servers check e = m + 1 right after it.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "dealer.h"
#include "material.h"
#include "pir.h"
#include "transport.h"

namespace p2rag {

// Debug flag: consistency assertions (candidate vectors sorted by shuffled
// position; pools never over-consumed). Kept on in all tests.
extern bool g_query_debug;
void QueryDebugCheck(bool ok, const char *what);

// User-request wire format: k (u32) || p_share (m words). One request per
// query; the servers keep p for every attempt of that query.
constexpr size_t kUserRequestBytes = 4 + (size_t)kEmbdim * 8;
// Server reply: status byte (kReplyOk: payload follows; kReplyReject: the
// query failed the validity gate, nothing else follows), then on ok the k
// payload rows (4 words each, ascending shuffled-position order; the
// positions themselves are not sent).
constexpr uint8_t kReplyOk = 0;
constexpr uint8_t kReplyReject = 1;

struct QueryStats {
    int64_t e2e_ns = 0;
    int64_t dot_wall_ns = 0, shuffle_wall_ns = 0, level_wall_ns[3] = {0, 0, 0}, final_wall_ns = 0;
    int64_t dot_wait_ns = 0, shuffle_wait_ns = 0, level_wait_ns[3] = {0, 0, 0}, final_wait_ns = 0;
    int restarts = 0;
    int rejected = 0;  // query-validity gate rejections
    uint32_t k = 0;    // the request's k (set by the serving loop)
    // PIR batch (filled when the connection's batch was answered).
    int64_t pir_answer_ns = 0;
    int64_t pir_req_bytes = 0, pir_ans_bytes = 0;
    size_t evals = 0;  // DCF evaluations used
    size_t provisioned_bytes = 0, used_bytes = 0;
    PhaseCounters ph[kNumPhases];
    // Logical inter-server rounds actually executed, per phase id.
    int rounds[kNumPhases] = {0};
    // Branch counters (tests check coverage; zeroed by RunQueryAttempt).
    int fin_lvl[3] = {0, 0, 0};         // finished on a pivot / sample-element hit
    int fin_takeall = 0;                // finished via kk >= |C|
    int fin_final = 0;                  // finished via the final stage
    int skip_final = 0;                 // |C| <= m: went straight to the final
    int p2_bucket[3] = {0, 0, 0};       // P2 continued into top/middle/bottom
    int restart_lvl[4] = {0, 0, 0, 0};  // restart raised at level l (3 = final)
};

enum class QueryStatus { kComplete, kRestart, kReject, kError };

// Testable building blocks.
// One shuffle step, sender side: sends W + A (4*N words) plus one trailing
// share word, then replaces W by -R.
void ShuffleSend(Transport &peer, int phase, std::vector<uint64_t> &W, const uint64_t *A,
    const uint64_t *R, uint32_t N, uint64_t trail);
// One shuffle step, receiver side: replaces W by pi(W + m) - B and reads
// the trailing share word.
void ShuffleRecv(Transport &peer, int phase, std::vector<uint64_t> &W, const uint64_t *Bv,
    const uint32_t *pi, uint32_t N, uint64_t *trail);
// Compaction/re-mask open over the (2*width+1)-bit domain: msg[c] =
// raw[positions[c]] + masks[c], exchanged and opened into open[].
void CompactOpen(Transport &peer, int phase, const uint64_t *raw, const uint32_t *positions,
    const uint64_t *masks, uint32_t n, int in_bits, uint64_t *open);
// Comparison-gadget batch evaluation exposed for tests (identity indexing).
void EvalPairsForTest(
    int party, int in_bits, size_t n, const uint64_t *xhat, const uint8_t *keys, uint32_t *out);

// SHA-256 over the public inputs of one attempt (qid, attempt, N, k, m and
// the byte length of the user's request). Round 1 carries it so the two
// servers can reject a user that made them disagree on the public inputs.
void PublicInputHash(uint32_t qid, uint32_t attempt, uint32_t N, uint32_t k, uint32_t m,
    uint64_t user_request_bytes, uint8_t out[32]);

// Query-validity gate pieces (all evaluated on the material's validity
// section). x is the opened masked query (m words), a = the dot mask.
// This party's share (Z_{2^32}) of sum_n 1{p_n in [-2^16, 2^16]}: the sum
// of the per-coordinate arc-indicator shares y_U - y_L + c.
uint32_t ValidityCoordShare(int party, const uint64_t *x, const MaterialFile &mat);
// This party's share of the norm opening v = ||p||^2 + r:
// server 0 adds the public sum x_n^2 and its share of 2 sum x_n a_n +
// s_a + r, server 1 adds its share of the same terms.
uint64_t ValidityNormOpenShare(int party, const uint64_t *x, const MaterialFile &mat);
// This party's share (Z_{2^32}) of 1{v in [r, r + T + 1)}.
uint32_t ValidityNormArcShare(int party, uint64_t v, const MaterialFile &mat);

// One attempt. Returns kRestart if the attempt must be redone with fresh
// material and kReject if the query failed the validity gate (no payload
// was released; selection never ran). On kComplete, fills out_positions
// (shuffled positions) and the party's payload shares for the user (4
// words per selected position, in ascending position order: w share,
// index share, K_lo, K_hi). qp carries the request's k; mat must be
// material of qp's profile class.
QueryStatus RunQueryAttempt(int party, const QueryParams &qp, const uint64_t *E, const uint64_t *B,
    const uint64_t *K,  // N*2 words (this party)
    const uint64_t *p_share, MaterialFile &mat, Transport &peer, QueryStats *st,
    std::vector<uint32_t> *out_positions, std::vector<uint64_t> *payload_out);

// Outcome of serving one query on the user connection.
enum class ServeResult {
    kServed,            // reply sent (payload or reject); continue serving
    kRestartExhausted,  // all attempts restarted; caller exits 3, no reply
    kFatal,             // malformed request, unsupported k, or material
                        // mismatch; reply sent when possible, session over
};

// Serves one query on an established user connection: reads the request,
// runs the public checks, resolves the profile from the request's k,
// cross-checks the pre-generated material's class, runs attempts until the
// query completes, is rejected or restart-exhausts, and sends the user the
// reply. Rejects (invalid p or public-input disagreement between the
// servers) happen at the fixed point of the protocol and leave the
// connection in sync for the next query.
ServeResult ServeUserQuery(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t qid, uint32_t attempts, Transport &user, Transport &peer,
    QueryStats *st_out);

// The same serving core for an already-read request buffer (used by
// ServeConnection, which reads query and PIR messages off one connection).
ServeResult ServeQueryFromReq(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t qid, uint32_t attempts, const uint8_t req[kUserRequestBytes],
    Transport &user, Transport &peer, QueryStats *st_out);

// Serves one user connection end to end: nq queries, each followed (after
// an accepted query) by its PIR batch. Every incoming message is either a
// query request or a PIR request; a PIR request is answered only when it
// names the most recent accepted query and no batch was answered for it
// yet - anything else (a second batch, a batch after a reject, a batch
// before any query) is refused with a status byte and the connection stays
// in sync. pir may be null (every batch is then refused).
ServeResult ServeConnection(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t qid_start, uint32_t nq, uint32_t attempts, PirService *pir,
    Transport &user, Transport &peer, FILE *statsf);

std::string StatsToJson(const QueryStats &st, int party, uint32_t query_idx, const QueryParams &qp);

}  // namespace p2rag
