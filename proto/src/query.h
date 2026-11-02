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

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <thread>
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
// Test seam: when set, adjusts the profile the servers resolve from a
// request's k for the given qid (tests force capacities so that every
// attempt restarts). Null in the binaries.
extern void (*g_test_params_hook)(uint32_t qid, QueryParams *qp);

// User-request wire format: user id (u64) || k (u32) || p_share (m
// words). One request per query; the servers keep p for every attempt of
// that query. The qid is not in the request: it is the servers'
// sequence number (ServerState::next_qid).
constexpr size_t kUserRequestBytes = 12 + (size_t)kEmbdim * 8;
// Server reply: a 5-byte header, status (u8) || qid (u32) of the request,
// then on kReplyOk the k payload rows (4 words each, ascending
// shuffled-position order; the positions themselves are not sent). The
// user names that qid in its PIR batch. kReplyReject: the query failed the
// public checks or the validity gate; kReplyFail: every attempt
// restarted. Nothing follows either, no PIR batch is answered for the
// query, and the connection stays open for the next query.
constexpr size_t kReplyHeaderBytes = 5;
constexpr uint8_t kReplyOk = 0;
constexpr uint8_t kReplyReject = 1;
constexpr uint8_t kReplyFail = 2;

// One server's state across queries and user connections (in memory):
// the qid sequence number, the per-user plaintext extraction counters c_u
// with their budget, and the number of requests handled. Both servers
// advance next_qid by one exactly when the public-check exchange of a
// request completes (including a request one server could not parse),
// whatever its outcome (reject, failure or success), so the two stay in
// sync and no qid's material is ever used twice.
struct ServerState {
    uint32_t next_qid = 0;  // advanced when a public-check exchange completes
    uint32_t handled = 0;   // requests handled (each consumed one qid)
    uint64_t budget = UINT64_MAX;
    std::map<uint64_t, uint64_t> spent;  // c_u per user id
    // c_u + k <= budget.
    bool BudgetAllows(uint64_t user_id, uint32_t k) const;
    void Charge(uint64_t user_id, uint32_t k);
    // qid high-water mark: every qid below `mark` may have been used. The
    // mark is kept durably in mark_path (empty: not persisted), raised in
    // blocks of kQidReserveBlock before the frame of a qid at or above it
    // is sent, so a restarted server starts at the mark and never serves a
    // used qid again, also not from regenerated material.
    std::string mark_path;
    uint32_t mark = 0;
    // Persists a mark above qid if needed; false if the write failed.
    bool ReserveQid(uint32_t qid);
};
constexpr uint32_t kQidReserveBlock = 1024;
// Reads a mark file (decimal text); a missing file reads as 0. False on a
// malformed file.
bool LoadQidMark(const std::string &path, uint32_t *mark);
// Writes the mark durably: temporary file, fsync, rename, fsync of the
// directory.
bool StoreQidMark(const std::string &path, uint32_t mark);

// The public checks of one query, sent by each server to the other in one
// fixed-length frame right after it took the request half and before any
// profile-dependent step. Both accept iff the two frames agree on
// (user_id, qid, k, attempts), both request halves are ok and both
// material and budget bits are set; the qid in the frame catches a
// sequence desync between the servers and the attempt count A a
// configuration mismatch.
//
// Pairing: the servers handle one request at a time. S0 names in its
// frame the user of the earliest pending request half it holds and sends
// it first; S1 takes that user's next half (waiting for it if needed) and
// answers with its own frame, so the two halves always come from the same
// user. A user is a connection: its first request binds the user id, a
// later request with another id is ill-formed, and a second open
// connection claiming a bound id is refused.
enum HalfStatus : uint8_t {
    kHalfOk = 0,
    kHalfUnparsable = 1,  // the frame was not a request at all
    kHalfIllFormed = 2,   // a request frame, but k is not in the table for N
                          // or it names another user id than its connection
};
struct PublicCheck {
    uint64_t user_id = 0;
    uint32_t qid = 0, k = 0;
    uint32_t attempts = 0;  // the attempt budget A of this server
    HalfStatus half = kHalfUnparsable;
    bool material = false;  // material for this qid and k's class available
    bool budget = false;    // c_u + k <= budget
};
constexpr size_t kPublicCheckBytes = 24;
void PackPublicCheck(const PublicCheck &c, uint8_t out[kPublicCheckBytes]);
// The joint decision over both frames (identical on both servers).
bool PublicChecksPass(const uint8_t a[kPublicCheckBytes], const uint8_t b[kPublicCheckBytes]);

struct QueryStats {
    int64_t e2e_ns = 0;
    int64_t dot_wall_ns = 0, shuffle_wall_ns = 0, level_wall_ns[3] = {0, 0, 0}, final_wall_ns = 0;
    int64_t dot_wait_ns = 0, shuffle_wait_ns = 0, level_wait_ns[3] = {0, 0, 0}, final_wait_ns = 0;
    int restarts = 0;
    int rejected = 0;         // rejections (public checks or the validity gate)
    int check_rejected = 0;   // of which at the public checks
    int failed = 0;           // every attempt restarted (kReplyFail sent)
    uint32_t k = 0;           // the request's k (set by the serving loop)
    uint32_t qid = 0;         // the request's qid (set by the serving loop)
    int64_t peak_rss_kb = 0;  // process peak RSS when the row is written
    // Request half read -> public checks decided, and -> reply sent.
    int64_t wait_check_ns = 0, serve_ns = 0;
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
// The P1 pivot rank rule exposed for tests (the simulator's onesided_t).
uint32_t OneSidedTForTest(uint32_t kk, uint32_t m, uint32_t n, double eps);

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
    kServed,      // reply sent (payload, reject or failure); continue serving
    kUserClosed,  // unparseable user frame: this user connection is closed
    kUserLeft,    // the user closed its connection
    kFatal,       // local error (material I/O); the server stops
};

// Sends the user the reply header (status, qid).
void SendReplyHeader(Transport &user, uint8_t status, uint32_t qid);

// A server's serving loop over all its user connections. Every incoming
// message is a query request half or a PIR request. Request halves queue
// per connection in arrival order; S0 serves the earliest one it holds,
// S1 the next half of the user S0's frame names (see PublicCheck). After
// the frame exchange the qid is consumed and its material retired: each
// attempt file q<qid>a<att>.bin is renamed to .used (and deleted when the
// query ends), so no file is served twice, also not by a restarted
// server. An accepted query runs its attempts and replies; every outcome
// leaves the connection in sync for the next request.
//
// A PIR request is answered only when it names the most recent query on
// its connection, that query was accepted and did not fail, and no batch
// was answered for it yet; anything else (a second batch, a batch after a
// reject or a failure, a batch for an older qid, a batch of the wrong
// size) is refused with a status byte and the connection stays in sync.
// pir may be null (every batch is refused).
//
// Connection ends: a user that closes its connection, or whose
// connection fails mid-frame (or stalls in a frame for 30 s), loses only
// that connection; if halves were pending there, one unparsable half
// takes their place (see CloseConn). When S0 names a user of whom S1 has
// no half within the pair timeout, S1 answers with an unparsable half;
// both reject, consume the qid and close the user's connections. An unparsable
// frame on a bound connection is paired like a request; both servers then
// reply reject with the qid and close that user's connection. An
// unparsable first frame (no user id yet) gets a reject naming the next
// qid, which is not consumed, and the connection is closed.
class ServerSession {
public:
    ServerSession(int party, const CorpusShares &corpus, const uint64_t *K, const std::string &qdir,
        uint32_t attempts, PirService *pir, Transport &peer, ServerState &state, FILE *statsf);
    ~ServerSession();
    ServerSession(const ServerSession &) = delete;
    ServerSession &operator=(const ServerSession &) = delete;

    // Adds an established user connection (deleted with the session when
    // own). The transport is switched to throwing mode.
    void AddUser(Transport *t, bool own);
    // Accepts further user connections on listen_fd (with this shim).
    void SetListener(int listen_fd, int64_t delay_ns, double bw_bps);
    // S1 only: how long to wait for the half of the user S0's frame names
    // before answering it as unparsable (default 5000 ms).
    void SetPairTimeoutMs(int ms) {
        pair_timeout_ms_ = ms;
    }
    // Serves until state.handled reaches nq and every PIR story is closed,
    // or until no user connection is left and there is no listener.
    // kFatal on a local error (material I/O).
    ServeResult Serve(uint32_t nq);

    size_t open_connections() const;
    uint32_t closed_unparsable() const {
        return closed_unparsable_;
    }
    uint32_t closed_left() const {
        return closed_left_;
    }

private:
    struct Half;
    struct Conn;
    void FlushRow(Conn &c);
    // Closes c. A one-sided close (the user left or its socket failed) of a
    // bound connection that still holds request halves replaces them by
    // one unparsable half, so the pairing with the peer's halves of that
    // user ends in a joint reject instead of a drift. paired: the close
    // both servers make after an unparsable half; nothing is kept.
    void CloseConn(Conn &c, bool unparsable, bool paired = false);
    // After a paired reject: replies reject (with qid) on every other open
    // connection of the user and closes all of them, dropping their halves.
    void PurgeUser(uint64_t user_id, uint32_t qid, Conn *skip);
    // S1: S0 named a user with no half here within the pair timeout.
    ServeResult ServeNoHalf(const uint8_t peer_frame[kPublicCheckBytes]);
    // Renames this qid's attempt files to .used; false if a file could be
    // neither renamed nor deleted.
    bool RetireMaterial(uint32_t qid);
    void UnlinkUsedAsync(uint32_t qid);
    bool Reply(Conn &c, uint8_t status, uint32_t qid);
    void ReadOne(Conn &c);
    void HandlePir(Conn &c, size_t pir_len);
    Conn *BoundWithPending(uint64_t user_id);
    Conn *EarliestPending();
    // Polls the listener and the readable user connections (and the peer
    // when with_peer) and handles what arrived; returns whether the peer
    // is readable.
    bool PollUsers(bool with_peer, int timeout_ms);
    ServeResult ServeHalf(Conn &c, const uint8_t *peer_frame);
    void JoinReaper();

    int party_;
    const CorpusShares &corpus_;
    const uint64_t *K_;
    std::string qdir_;
    uint32_t attempts_;
    PirService *pir_;
    Transport &peer_;
    ServerState &state_;
    FILE *statsf_;
    std::vector<uint8_t> pir_buf_;
    std::vector<std::unique_ptr<Conn>> conns_;
    int listen_fd_ = -1;
    int64_t delay_ns_ = 0;
    double bw_bps_ = 0;
    uint64_t next_seq_ = 0;
    uint32_t closed_unparsable_ = 0, closed_left_ = 0;
    int pair_timeout_ms_ = 5000;
    std::thread reaper_;  // deletes the last query's used material files
};

// One session over one established user connection (tests): serves nq
// requests on it. Returns kUserClosed when the connection was closed after
// an unparsable frame, kUserLeft when the user closed it, else the
// session's result.
ServeResult ServeConnection(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t nq, uint32_t attempts, PirService *pir, Transport &user,
    Transport &peer, ServerState &state, FILE *statsf);

std::string StatsToJson(const QueryStats &st, int party, uint32_t query_idx, const QueryParams &qp);

}  // namespace p2rag
