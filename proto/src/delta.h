// P2RAG delta protocol: shuffle-then-reveal selection.
//
// Retrieval-regime selection (spec_retrieval_selection.md): a fixed list of
// levels (P1 one-sided pivot / P2 bracket / F full-sample partition) plus a
// final all-pairs stage, driven by the public profile table in
// retrieval_profiles.inc (generated from .agents/retrieval_profiles.json).
// Comparisons run on the composite key w_j = u_j * 2^b + j (b = ceil(log2 N),
// j = original document index) formed locally before the shuffle: all keys
// are distinct, so the order is a fixed function of the data, orientation
// does not affect correctness, and ties resolve by the smaller index.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "transport.h"

namespace p2rag {

// Transport phase ids for delta (beta's stay below 6).
enum DeltaPhaseId {
  kPhDShuffle = 7,
  kPhDStage1 = 8,   // selection level 1
  kPhDStage2 = 9,   // selection level 2
  kPhDStageT = 10,  // selection level 3
  kPhDFinal = 11,
  kPhDOut = 12,     // payload to user (outside server timing)
};

// Level types.
enum DeltaLevelType { kLvlP1 = 0, kLvlP2 = 1, kLvlF = 2 };

// One row of the fixed public profile table.
struct SelProfileEntry {
  uint32_t N, kmin, kmax;
  int variant;  // 0 = r12, 1 = r14
  int type[3];
  uint32_t m[3];
  uint32_t caps[3];  // caps[l]: capacity of the set leaving level l;
                     // caps[2] = F (final-stage capacity)
  double eps, z;
  size_t prov_keys;  // simulator reference
  double restart_sim;
  int rounds;
};
size_t SelProfileCount();
const SelProfileEntry* SelProfiles();
// Matching table row, or nullptr. The unique profile for a query's
// (N, k, variant).
const SelProfileEntry* DeltaFindProfile(uint32_t N, uint32_t k, int variant);

struct DeltaParams {
  uint32_t N = 0, k = 0;
  int variant = 0;  // 0 = r12, 1 = r14
  int lvl_type[3] = {kLvlP1, kLvlP2, kLvlF};
  uint32_t lvl_m[3] = {0, 0, 0};
  uint32_t caps[3] = {0, 0, 0};
  double eps = 3e-3, z = 3.0;
  int prg = 0;  // 0 = AES-MMO (CPU path); kept for header compatibility

  // Resolves the profile for (N, k, variant); exits loudly when the table
  // has no entry (the dealer and the servers must both fail, never tune).
  static DeltaParams FromProfile(uint32_t N, uint32_t k, int variant);  uint32_t LevelIn(uint32_t lvl) const {
    return lvl == 0 ? N : caps[lvl - 1];
  }
  uint32_t F() const { return caps[2]; }
  int IdxBits() const { return CeilLog2(N); }
  int InBits() const { return kScoreBits + IdxBits(); }  // 34 + b
};

// Number of DCF keys per pool (provisioned).
struct DeltaCounts {
  size_t n_samp_keys[3] = {0, 0, 0};  // m(m-1)/2 per level
  size_t n_cand_keys[3] = {0, 0, 0};  // P1: in-m; P2: 2(in-m); F: (in-m)m
  size_t n_final_keys = 0;            // F(F-1)/2
  static DeltaCounts For(const DeltaParams& p);
  size_t total_keys() const {
    return n_samp_keys[0] + n_samp_keys[1] + n_samp_keys[2] +
           n_cand_keys[0] + n_cand_keys[1] + n_cand_keys[2] + n_final_keys;
  }
};

// Bytes of one stored comparison-key entry (opaque fss key + rho_H share).
inline size_t DeltaKeyEnt(int in_bits) { return DcfKeyBytesW(in_bits) + 4; }
// Legacy 34-bit entry size (kept for the DCF microbenchmark).
constexpr size_t kKeyEnt = kDcfKeyBytes34 + 4;

// Byte layout of one server's per-attempt material (party-dependent in the
// shuffle section).
struct DeltaLayout {
  size_t off_header, off_a, off_ba, off_shuf, off_pos_masks, total;
  size_t shuf_bytes = 0;
  size_t off_l_piv[3] = {0, 0, 0};    // pivot-slot masks (P levels only)
  size_t off_l_cm[3] = {0, 0, 0};     // compact-slot masks (levels >= 2)
  size_t off_l_skeys[3] = {0, 0, 0};  // sample all-pairs keys
  size_t off_l_ckeys[3] = {0, 0, 0};  // candidate comparison keys
  size_t off_f_masks = 0, off_f_keys = 0;
};
DeltaLayout DeltaLayoutFor(const DeltaParams& p, int party);

// Debug flag: invariant assertions (candidate vectors sorted by shuffled
// position; pools never over-consumed). Kept on in all tests.
extern bool g_delta_debug;
void DeltaDebugCheck(bool ok, const char* what);

// Canonical index of pair (a, b) with a < b < M.
inline size_t PairIdx(size_t a, size_t b, size_t M) {
  return a * M - a * (a + 1) / 2 + (b - a - 1);
}

// mmap-backed per-attempt material with consuming cursors and used-byte
// accounting per category.
class DeltaMaterial {
 public:
  DeltaMaterial() = default;
  ~DeltaMaterial();
  DeltaMaterial(const DeltaMaterial&) = delete;
  DeltaMaterial& operator=(const DeltaMaterial&) = delete;

  bool LoadFile(const std::string& path);  // false if missing
  const DeltaParams& params() const { return p_; }

  // Raw pool views.
  const uint64_t* a_share = nullptr;    // m words (dot product)
  const uint64_t* ba_share = nullptr;   // N words
  const uint64_t* shuf = nullptr;       // party-dependent block
  const uint32_t* shuf_pi = nullptr;    // this server's permutation (N u32)
  const uint64_t* pos_masks = nullptr;  // N (level-1 z masks, shares)
  const uint64_t* l_piv[3] = {nullptr, nullptr, nullptr};
  const uint64_t* l_cm[3] = {nullptr, nullptr, nullptr};
  const uint64_t* f_masks = nullptr;
  const uint8_t* l_skeys(int lvl) const {
    return base_ + lay_.off_l_skeys[lvl];
  }
  const uint8_t* l_ckeys(int lvl) const {
    return base_ + lay_.off_l_ckeys[lvl];
  }
  const uint8_t* f_keys() const { return base_ + lay_.off_f_keys; }
  const DeltaLayout& layout() const { return lay_; }

  // Used-byte accounting: call Consume* once per item actually touched.
  void ConsumeKeys(size_t n) { used_bytes_ += n * DeltaKeyEnt(p_.InBits()); }
  void ConsumeMasks(size_t n) { used_bytes_ += n * 8; }
  void ConsumeShuf() { used_bytes_ += lay_.shuf_bytes; }
  void ConsumeDot() {
    used_bytes_ += (size_t)p_.N * 8 + (size_t)kEmbdim * 8;
  }
  size_t provisioned_bytes() const { return lay_.total; }
  size_t used_bytes() const { return used_bytes_; }

 private:
  uint8_t* base_ = nullptr;
  size_t map_len_ = 0;
  int fd_ = -1;
  DeltaParams p_{};
  DeltaLayout lay_{};
  size_t used_bytes_ = 0;
};

// Dealer: writes s0/q<qid>a<att>.bin and s1/... for one attempt.
// gen_seconds reports wall time of the call.
void DealerDelta(const std::string& dir, const DeltaParams& p,
                 uint32_t qid, uint32_t attempt, const uint8_t seed[16],
                 double* gen_seconds);

struct DeltaStats {
  int64_t e2e_ns = 0;
  int64_t dot_wall_ns = 0, shuffle_wall_ns = 0, level_wall_ns[3] = {0, 0, 0},
           final_wall_ns = 0;
  int64_t dot_wait_ns = 0, shuffle_wait_ns = 0, level_wait_ns[3] = {0, 0, 0},
           final_wait_ns = 0;
  int restarts = 0;
  size_t evals = 0;  // DCF evaluations used
  size_t provisioned_bytes = 0, used_bytes = 0;
  PhaseCounters ph[kNumPhases];
  // Logical inter-server rounds actually executed, per phase id.
  int rounds[kNumPhases] = {0};
  // Branch counters (tests check coverage; zeroed by RunDeltaAttempt).
  int fin_lvl[3] = {0, 0, 0};   // finished on a pivot / sample-element hit
  int fin_takeall = 0;          // finished via kk >= |C|
  int fin_final = 0;            // finished via the final stage
  int skip_final = 0;           // |C| <= m: went straight to the final
  int p2_bucket[3] = {0, 0, 0}; // P2 continued into top/middle/bottom
  int restart_lvl[4] = {0, 0, 0, 0};  // restart raised at level l (3 = final)
};

enum class DeltaStatus { kComplete, kRestart, kError };

// Testable building blocks (also used by the protocol).
// One shuffle step, sender side: sends W + A (kElemWords*N words), then
// replaces W by -R.
void DeltaShuffleSend(Transport& peer, int phase, std::vector<uint64_t>& W,
                      const uint64_t* A, const uint64_t* R, uint32_t N);
// One shuffle step, receiver side: replaces W by pi(W + m) - B.
void DeltaShuffleRecv(Transport& peer, int phase, std::vector<uint64_t>& W,
                      const uint64_t* Bv, const uint32_t* pi, uint32_t N);
// Compaction/re-mask open over the (2*width+1)-bit domain: msg[c] =
// raw[positions[c]] + masks[c], exchanged and opened into open[].
void DeltaCompactOpen(Transport& peer, int phase, const uint64_t* raw,
                      const uint32_t* positions, const uint64_t* masks,
                      uint32_t n, int in_bits, uint64_t* open);
// Comparison-gadget batch evaluation exposed for tests (identity indexing).
void DeltaEvalPairsForTest(int party, int in_bits, size_t n,
                           const uint64_t* xhat, const uint8_t* keys,
                           uint32_t* out);

// One attempt. Returns kRestart if the attempt must be redone with fresh
// material. On kComplete, fills out_positions (shuffled positions) and the
// party's payload shares for the user (3 words per selected position).
// dp must equal mat.params().
DeltaStatus RunDeltaAttempt(int party, const DeltaParams& dp,
                            const uint64_t* E, const uint64_t* B,
                            const uint64_t* K,  // N*2 words (this party)
                            const uint64_t* p_share, DeltaMaterial& mat,
                            Transport& peer, DeltaStats* st,
                            std::vector<uint32_t>* out_positions,
                            std::vector<uint64_t>* payload_out);

std::string DeltaStatsToJson(const DeltaStats& st, int party,
                             uint32_t query_idx, const DeltaParams& dp);

}  // namespace p2rag
