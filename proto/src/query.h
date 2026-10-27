// The server side of one query: dot product, secret shuffle, the
// selection levels of the profile, the final all-pairs stage, and the
// payload assembly.
//
// Correctness-critical conventions:
// - The compared value is the composite key w_j = u_j * 2^b + j, formed
//   locally before the shuffle (S0 adds j; pre-shuffle positions are
//   public). All keys are distinct, so c = 1{w_first >= w_second} always
//   means "first ranks above second" and pair orientation is irrelevant.
// - All branch decisions depend only on public data (opened masked values,
//   opened ranks/counts, the fixed profile), never on secret shares.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "material.h"
#include "transport.h"

namespace p2rag {

// Debug flag: consistency assertions (candidate vectors sorted by shuffled
// position; pools never over-consumed). Kept on in all tests.
extern bool g_query_debug;
void QueryDebugCheck(bool ok, const char *what);

struct QueryStats {
    int64_t e2e_ns = 0;
    int64_t dot_wall_ns = 0, shuffle_wall_ns = 0, level_wall_ns[3] = {0, 0, 0}, final_wall_ns = 0;
    int64_t dot_wait_ns = 0, shuffle_wait_ns = 0, level_wait_ns[3] = {0, 0, 0}, final_wait_ns = 0;
    int restarts = 0;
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

enum class QueryStatus { kComplete, kRestart, kError };

// Testable building blocks.
// One shuffle step, sender side: sends W + A (4*N words), then replaces W
// by -R.
void ShuffleSend(Transport &peer, int phase, std::vector<uint64_t> &W, const uint64_t *A,
    const uint64_t *R, uint32_t N);
// One shuffle step, receiver side: replaces W by pi(W + m) - B.
void ShuffleRecv(Transport &peer, int phase, std::vector<uint64_t> &W, const uint64_t *Bv,
    const uint32_t *pi, uint32_t N);
// Compaction/re-mask open over the (2*width+1)-bit domain: msg[c] =
// raw[positions[c]] + masks[c], exchanged and opened into open[].
void CompactOpen(Transport &peer, int phase, const uint64_t *raw, const uint32_t *positions,
    const uint64_t *masks, uint32_t n, int in_bits, uint64_t *open);
// Comparison-gadget batch evaluation exposed for tests (identity indexing).
void EvalPairsForTest(
    int party, int in_bits, size_t n, const uint64_t *xhat, const uint8_t *keys, uint32_t *out);

// One attempt. Returns kRestart if the attempt must be redone with fresh
// material. On kComplete, fills out_positions (shuffled positions) and the
// party's payload shares for the user (3 words per selected position:
// index, K_lo, K_hi). qp must equal mat.params().
QueryStatus RunQueryAttempt(int party, const QueryParams &qp, const uint64_t *E, const uint64_t *B,
    const uint64_t *K,  // N*2 words (this party)
    const uint64_t *p_share, MaterialFile &mat, Transport &peer, QueryStats *st,
    std::vector<uint32_t> *out_positions, std::vector<uint64_t> *payload_out);

std::string StatsToJson(const QueryStats &st, int party, uint32_t query_idx, const QueryParams &qp);

}  // namespace p2rag
