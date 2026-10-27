// Protocol gadgets.

#include "gadgets.h"

#include "dcf_wrap.h"

#include <omp.h>

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>

namespace p2rag {

void AndBatch(Transport& tp, size_t W, QueryMaterial& mat, int party,
              TriPool pool, const std::vector<const uint64_t*>& xs,
              const std::vector<const uint64_t*>& ys,
              const std::vector<uint64_t*>& out, int phase) {
  size_t n = xs.size();
  assert(ys.size() == n && out.size() == n);
  std::vector<TripleView> tr(n);
  for (size_t i = 0; i < n; i++)
    tr[i] = pool == kPoolA2b ? mat.TakeA2b() : mat.TakeSearch();
  // All inputs are consumed into msg before any output is written, so dst
  // may alias an input of any gate in the batch.
  std::vector<uint64_t> msg(2 * n * W);
  for (size_t i = 0; i < n; i++)
    for (size_t w = 0; w < W; w++) msg[i * W + w] = xs[i][w] ^ tr[i].t[0][w];
  for (size_t i = 0; i < n; i++)
    for (size_t w = 0; w < W; w++)
      msg[(n + i) * W + w] = ys[i][w] ^ tr[i].t[1][w];
  std::vector<uint64_t> peer(2 * n * W);
  tp.Exchange(phase, msg.data(), msg.size() * 8, peer.data(),
              peer.size() * 8);
  // Public constant term e1&e2 is added by S0 only (spec rule).
  const uint64_t pub = party == 0 ? ~0ull : 0ull;
#pragma omp parallel for num_threads(RegionThreads(n * W, omp_get_max_threads()))
  for (int64_t ii = 0; ii < (int64_t)n; ii++) {
    size_t i = (size_t)ii;
    const uint64_t* e1 = msg.data() + i * W;
    const uint64_t* e1p = peer.data() + i * W;
    const uint64_t* e2 = msg.data() + (n + i) * W;
    const uint64_t* e2p = peer.data() + (n + i) * W;
    uint64_t* z = out[i];
    for (size_t w = 0; w < W; w++) {
      uint64_t e1o = e1[w] ^ e1p[w];
      uint64_t e2o = e2[w] ^ e2p[w];
      z[w] = (pub & (e1o & e2o)) ^ (e1o & tr[i].t[1][w]) ^
             (tr[i].t[0][w] & e2o) ^ tr[i].t[2][w];
    }
  }
}

namespace {

constexpr int kGBase = 0;    // G slots 0..32
constexpr int kPBase = 100;  // P slots 100..133
constexpr int kSaveBase = 200;  // per-level saved old G, 200..232

// Builds the Sklansky plan for positions [lo, hi). Returns the AND depth of
// the subtree. After the whole tree, G[i] holds the prefix over [0, i].
int BuildPrefix(int lo, int hi, AdderPlan* plan) {
  if (hi - lo <= 1) return 0;
  int mid = lo + (hi - lo + 1) / 2;
  int dl = BuildPrefix(lo, mid, plan);
  int dr = BuildPrefix(mid, hi, plan);
  int lvl = 1 + (dl > dr ? dl : dr);
  if ((int)plan->levels.size() < lvl) {
    plan->levels.resize(lvl);
    plan->saves.resize(lvl);
    plan->fixes.resize(lvl);
  }
  std::vector<PrefixOp>& ops = plan->levels[lvl - 1];
  std::vector<PrefixSave>& saves = plan->saves[lvl - 1];
  std::vector<PrefixFix>& fixes = plan->fixes[lvl - 1];
  for (int i = mid; i < hi; i++) {
    // G_i <- (P_i AND G_ref) XOR G_i(old)  =  G_R ^ (P_R & G_L):
    // the right window's generate survives; the left's passes only through
    // the right's propagate.
    // P_i <- P_ref AND P_i                 =  P_L & P_R
    saves.push_back({kGBase + i, kSaveBase + i});
    ops.push_back({kPBase + i, kGBase + (mid - 1), kGBase + i});
    ops.push_back({kPBase + (mid - 1), kPBase + i, kPBase + i});
    fixes.push_back({kGBase + i, kSaveBase + i});
  }
  return lvl;
}

}  // namespace

const AdderPlan& GetAdderPlan() {
  static AdderPlan plan = [] {
    AdderPlan p;
    BuildPrefix(0, kScoreBits - 1, &p);
    p.depth = (int)p.levels.size();
    p.num_prefix_ands = 0;
    for (const auto& lvl : p.levels) p.num_prefix_ands += (int)lvl.size();
    return p;
  }();
  return plan;
}

void A2B(Transport& tp, QueryMaterial& mat, int party,
         const std::vector<uint64_t>& d_share,
         std::vector<std::vector<uint64_t>>* key_bits) {
  const Params& par = mat.params();
  size_t N = par.N, W = par.words();
  const uint64_t mask = (1ull << kScoreBits) - 1;
  std::vector<uint64_t> u(N);
#pragma omp parallel for num_threads(RegionThreads(N, omp_get_max_threads()))
  for (int64_t j = 0; j < (int64_t)N; j++) u[j] = d_share[j] & mask;
  // This party's addend bits. A = S0's u0 bits, B = S1's u1 bits; the other
  // operand of every input AND is the all-zero share.
  std::vector<std::vector<uint64_t>> bits;
  BitSliceLow(u.data(), N, kScoreBits, &bits);
  std::vector<uint64_t> zeros(W, 0);

  // P share = A_p XOR B_p = own bits; G filled by the level-0 ANDs.
  std::vector<std::vector<uint64_t>> slots(100 + kScoreBits);
  for (int i = 0; i < kScoreBits; i++) slots[kPBase + i] = bits[i];
  for (int i = 0; i < kScoreBits - 1; i++) slots[kGBase + i].assign(W, 0);
  // The prefix computation overwrites P_i with the group propagate, but the
  // sum bit s_i = p_i XOR c_i needs the original p_i: keep a copy.
  std::vector<std::vector<uint64_t>> p_init;
  p_init.reserve(kScoreBits);
  for (int i = 0; i < kScoreBits; i++) p_init.push_back(slots[kPBase + i]);
  {
    std::vector<const uint64_t*> xs, ys;
    std::vector<uint64_t*> outs;
    for (int i = 0; i < kScoreBits - 1; i++) {
      xs.push_back(party == 0 ? bits[i].data() : zeros.data());
      ys.push_back(party == 0 ? zeros.data() : bits[i].data());
      outs.push_back(slots[kGBase + i].data());
    }
    AndBatch(tp, W, mat, party, kPoolA2b, xs, ys, outs, kPhA2b);
  }
  const AdderPlan& plan = GetAdderPlan();
  std::vector<std::vector<uint64_t>> slots_save(33);
  for (size_t d = 0; d < plan.levels.size(); d++) {
    for (const PrefixSave& s : plan.saves[d]) {
      if (slots_save[s.dst - 200].empty()) slots_save[s.dst - 200].assign(W, 0);
      slots_save[s.dst - 200] = slots[s.src];
    }
    const std::vector<PrefixOp>& ops = plan.levels[d];
    std::vector<const uint64_t*> xs, ys;
    std::vector<uint64_t*> outs;
    for (const PrefixOp& op : ops) {
      xs.push_back(slots[op.x].data());
      ys.push_back(slots[op.y].data());
      outs.push_back(slots[op.dst].data());
    }
    AndBatch(tp, W, mat, party, kPoolA2b, xs, ys, outs, kPhA2b);
    for (const PrefixFix& f : plan.fixes[d]) {
      uint64_t* dst = slots[f.dst].data();
      const uint64_t* src = slots_save[f.xor_src - 200].data();
#pragma omp parallel for num_threads(RegionThreads(W, omp_get_max_threads()))
      for (int64_t w = 0; w < (int64_t)W; w++) dst[w] ^= src[w];
    }
  }
  // s_0 = p_0; s_i = p_i XOR G_{i-1} (original p, prefixed carry).
  key_bits->assign(kScoreBits, std::vector<uint64_t>(W, 0));
  for (int i = 0; i < kScoreBits; i++) {
    (*key_bits)[i] = p_init[i];
    if (i > 0)
      for (size_t w = 0; w < W; w++)
        (*key_bits)[i][w] ^= slots[kGBase + i - 1][w];
  }
}

uint32_t B2aRound(Transport& tp, const Params& par, QueryMaterial& mat,
                  int party, const std::vector<uint64_t>& ge,
                  std::vector<uint32_t>* ge_arith) {
  size_t N = par.N, W = par.words();
  DabitView db = mat.TakeDabit();
  std::vector<uint64_t> e(W), peer(W);
  for (size_t w = 0; w < W; w++) e[w] = ge[w] ^ db.r_bool[w];
  tp.Exchange(kPhSearch, e.data(), W * 8, peer.data(), W * 8);
  std::vector<uint32_t>& ar = *ge_arith;
  uint64_t csum = 0;
#pragma omp parallel for reduction(+ : csum) num_threads(RegionThreads(N, omp_get_max_threads()))
  for (int64_t j = 0; j < (int64_t)N; j++) {
    uint32_t ebit = (peer[j >> 6] >> (j & 63)) & 1u;
    ebit ^= (uint32_t)((e[j >> 6] >> (j & 63)) & 1u);
    // [ge] = e + r - 2 e r in Z_{2^32}; e is public, added by S0.
    uint32_t v = (party == 0) ? ebit : 0;
    v += ebit ? (uint32_t)0 - db.r_arith[j] : db.r_arith[j];
    ar[j] = v;
    csum += v;
  }
  return (uint32_t)csum;
}

uint8_t DcfCompareBit(Transport& tp, QueryMaterial& mat, int party,
                      uint32_t c_share) {
  // Interval-containment comparison (spec, round C): opens x = c + r_c and
  // computes b = g_B - g_A + w with g_T = 1{x < T} as additive shares in
  // Z_{2^32} (the fss DCF's Uint<uint32_t> group); the low bit of each
  // party's combined share XOR-sums to b.
  DcfView dv = mat.TakeDcf();
  uint32_t x_share = c_share + *dv.rc_share;
  uint32_t peer = 0;
  tp.Exchange(kPhSearch, &x_share, 4, &peer, 4);
  uint32_t x = x_share + peer;  // c + r_c mod 2^32
  uint32_t gA = DcfEval32(party, dv.key[0], x);
  uint32_t gB = DcfEval32(party, dv.key[1], x);
  uint32_t s = gB - gA + (*dv.w_share & 1u);
  return (uint8_t)(s & 1u);
}

namespace {

// Computes z = b AND vec (scalar-vector Beaver), where eb_mask masks the
// opened b XOR alpha, evec_own/peer open the vector, sv is the triple and
// gi selects which gamma of the triple. Adds the public eb&evec term to
// party 0.
void SvAndInto(size_t W, int party, uint64_t eb_mask,
               const uint64_t* evec_own, const uint64_t* evec_peer,
               const SvView& sv, int gi, uint64_t* z) {
  const uint64_t pub = party == 0 ? ~0ull : 0ull;
  const uint64_t am = (uint64_t)0 - (sv.alpha & 1ull);
#pragma omp parallel for num_threads(RegionThreads(W, omp_get_max_threads()))
  for (int64_t w = 0; w < (int64_t)W; w++) {
    uint64_t ev = evec_own[w] ^ evec_peer[w];
    z[w] = (pub & (eb_mask & ev)) ^ (eb_mask & sv.g[gi][w]) ^
           (am & ev) ^ sv.prod[gi][w];
  }
}

}  // namespace

void RoundD(Transport& tp, const Params& par, QueryMaterial& mat, int party,
            uint8_t b_share, const std::vector<uint64_t>& eq,
            const std::vector<uint64_t>& y, std::vector<uint64_t>* z1,
            std::vector<uint64_t>* z2) {
  size_t W = par.words();
  SvView s = mat.TakeSv();
  std::vector<uint64_t> msg(1 + 2 * W), peer(1 + 2 * W);
  msg[0] = (uint64_t)b_share ^ s.alpha;  // bit 0 carries e_b
  for (size_t w = 0; w < W; w++) msg[1 + w] = eq[w] ^ s.g[0][w];
  for (size_t w = 0; w < W; w++) msg[1 + W + w] = y[w] ^ s.g[1][w];
  tp.Exchange(kPhSearch, msg.data(), msg.size() * 8, peer.data(),
              peer.size() * 8);
  uint64_t eb_mask = (uint64_t)0 - ((msg[0] ^ peer[0]) & 1ull);
  SvAndInto(W, party, eb_mask, msg.data() + 1, peer.data() + 1, s, 0,
            z1->data());
  SvAndInto(W, party, eb_mask, msg.data() + 1 + W, peer.data() + 1 + W, s, 1,
            z2->data());
}

uint32_t B2aRoundOpt(Transport& tp, const Params& par, QueryMaterial& mat,
                     int party, const std::vector<uint64_t>& ge,
                     const std::vector<uint64_t>& eq,
                     const std::vector<uint64_t>& y, NextBitKind next,
                     const std::vector<uint64_t>& key_next,
                     const std::vector<uint64_t>& idx_next,
                     std::vector<uint32_t>* ge_arith,
                     std::vector<uint64_t>* cand0,
                     std::vector<uint64_t>* cand1) {
  size_t W = par.words();
  DabitView db = mat.TakeDabit();
  bool beaver = next == kNextScore;
  std::vector<TripleView> tr;
  if (beaver) {
    tr.push_back(mat.TakeSearch());
    tr.push_back(mat.TakeSearch());
  }
  std::vector<uint64_t> msg(W * (beaver ? 5 : 1));
  std::vector<uint64_t> eqy(W);
  for (size_t w = 0; w < W; w++) msg[w] = ge[w] ^ db.r_bool[w];
  if (beaver) {
    for (size_t w = 0; w < W; w++) eqy[w] = eq[w] ^ y[w];
    for (size_t w = 0; w < W; w++) msg[W + w] = eqy[w] ^ tr[0].t[0][w];
    for (size_t w = 0; w < W; w++) msg[2 * W + w] = key_next[w] ^ tr[0].t[1][w];
    for (size_t w = 0; w < W; w++) msg[3 * W + w] = y[w] ^ tr[1].t[0][w];
    for (size_t w = 0; w < W; w++) msg[4 * W + w] = key_next[w] ^ tr[1].t[1][w];
  }
  std::vector<uint64_t> peer(msg.size());
  tp.Exchange(kPhSearch, msg.data(), msg.size() * 8, peer.data(),
              peer.size() * 8);

  // daBit part: same as B2aRound.
  size_t N = par.N;
  std::vector<uint32_t>& ar = *ge_arith;
  uint64_t csum = 0;
#pragma omp parallel for reduction(+ : csum) num_threads(RegionThreads(N, omp_get_max_threads()))
  for (int64_t j = 0; j < (int64_t)N; j++) {
    uint32_t ebit =
        ((msg[j >> 6] ^ peer[j >> 6]) >> (j & 63)) & 1u;
    uint32_t v = (party == 0) ? ebit : 0;
    v += ebit ? (uint32_t)0 - db.r_arith[j] : db.r_arith[j];
    ar[j] = v;
    csum += v;
  }
  uint32_t c_share = (uint32_t)csum;

  if (beaver) {
    const uint64_t pub = party == 0 ? ~0ull : 0ull;
#pragma omp parallel for num_threads(RegionThreads(W, omp_get_max_threads()))
    for (int64_t w = 0; w < (int64_t)W; w++) {
      uint64_t e1o0 = msg[W + w] ^ peer[W + w];
      uint64_t e2o0 = msg[2 * W + w] ^ peer[2 * W + w];
      uint64_t e1o1 = msg[3 * W + w] ^ peer[3 * W + w];
      uint64_t e2o1 = msg[4 * W + w] ^ peer[4 * W + w];
      (*cand0)[w] = (pub & (e1o0 & e2o0)) ^ (e1o0 & tr[0].t[1][w]) ^
                    (tr[0].t[0][w] & e2o0) ^ tr[0].t[2][w];
      (*cand1)[w] = (pub & (e1o1 & e2o1)) ^ (e1o1 & tr[1].t[1][w]) ^
                    (tr[1].t[0][w] & e2o1) ^ tr[1].t[2][w];
    }
  } else if (next == kNextIndex) {
    for (size_t w = 0; w < W; w++) {
      (*cand0)[w] = (eq[w] ^ y[w]) & idx_next[w];
      (*cand1)[w] = y[w] & idx_next[w];
    }
  }
  return c_share;
}

void RoundDOpt(Transport& tp, const Params& par, QueryMaterial& mat, int party,
               uint8_t b_share, const std::vector<uint64_t>& eq,
               const std::vector<uint64_t>& y,
               const std::vector<uint64_t>& diff, std::vector<uint64_t>* z1,
               std::vector<uint64_t>* z2, std::vector<uint64_t>* zsel) {
  size_t W = par.words();
  SvView s = mat.TakeSv();
  SvView s3 = mat.TakeSv();
  std::vector<uint64_t> msg(2 + 3 * W), peer(2 + 3 * W);
  msg[0] = (uint64_t)b_share ^ s.alpha;
  msg[1] = (uint64_t)b_share ^ s3.alpha;
  for (size_t w = 0; w < W; w++) msg[2 + w] = eq[w] ^ s.g[0][w];
  for (size_t w = 0; w < W; w++) msg[2 + W + w] = y[w] ^ s.g[1][w];
  for (size_t w = 0; w < W; w++) msg[2 + 2 * W + w] = diff[w] ^ s3.g[0][w];
  tp.Exchange(kPhSearch, msg.data(), msg.size() * 8, peer.data(),
              peer.size() * 8);
  uint64_t eb1 = (uint64_t)0 - ((msg[0] ^ peer[0]) & 1ull);
  uint64_t eb2 = (uint64_t)0 - ((msg[1] ^ peer[1]) & 1ull);
  SvAndInto(W, party, eb1, msg.data() + 2, peer.data() + 2, s, 0, z1->data());
  SvAndInto(W, party, eb1, msg.data() + 2 + W, peer.data() + 2 + W, s, 1,
            z2->data());
  SvAndInto(W, party, eb2, msg.data() + 2 + 2 * W, peer.data() + 2 + 2 * W,
            s3, 0, zsel->data());
}

}  // namespace p2rag
