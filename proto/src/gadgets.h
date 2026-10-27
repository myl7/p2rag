// Protocol gadgets.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "common.h"
#include "preproc.h"
#include "transport.h"

namespace p2rag {

enum TriPool { kPoolA2b, kPoolSearch };

// One round of batched Beaver ANDs over word vectors. xs[i]/ys[i] are this
// party's shares (W words each); out[i] receives the result share. Consumes
// xs.size() triples from `pool`. One framed message per party. The public
// constant term e1&e2 is added by S0 only (per the spec's constants rule).
void AndBatch(Transport& tp, size_t W, QueryMaterial& mat, int party,
              TriPool pool, const std::vector<const uint64_t*>& xs,
              const std::vector<const uint64_t*>& ys,
              const std::vector<uint64_t*>& out, int phase);

// Sklansky parallel-prefix plan over kScoreBits-1 = 33 generate/propagate
// positions (positions 0..32; position 33's carry-out is not needed).
// Slots: G_i = i in [0,33), P_i = 100+i in [0,34), Gsave_i = 200+i.
//
// Merging the left (earlier) window (G_L,P_L) at ref into the running
// right-window prefix (G_R,P_R) at i uses the composition
//   G = G_R XOR (P_R AND G_L),  P = P_L AND P_R
// (the right window's generate survives; the left's reaches the output only
// through the right's propagate). Since the AND batch overwrites its
// destination, each level first saves G_i, computes P_i & G_ref into G_i,
// then XORs the saved value back.
struct PrefixOp {
  int x, y, dst;  // dst = x AND y (overwrite)
};
struct PrefixSave {
  int src, dst;  // dst = src (local copy, before the level's ANDs)
};
struct PrefixFix {
  int dst, xor_src;  // dst ^= xor_src after the level's ANDs
};
struct AdderPlan {
  std::vector<std::vector<PrefixOp>> levels;
  std::vector<std::vector<PrefixSave>> saves;
  std::vector<std::vector<PrefixFix>> fixes;
  int num_prefix_ands = 0;
  int depth = 0;                // prefix AND levels
  int num_init_ands = kScoreBits - 1;  // g_i = A_i AND B_i, i in [0, 33)
  int total_ands() const { return num_prefix_ands + num_init_ands; }
  int and_depth() const { return depth + 1; }  // + level-0 ANDs
};
const AdderPlan& GetAdderPlan();

// A2B of the 34 low bits of u. Input: this party's arithmetic share of d;
// S0 must pass d_share + 2^33 (it adds the public offset). key_bits[i]
// receives XOR shares of bit i of u. AND-depth rounds, one framed message
// each.
void A2B(Transport& tp, QueryMaterial& mat, int party,
         const std::vector<uint64_t>& d_share,
         std::vector<std::vector<uint64_t>>* key_bits);

// Round B: B2A of the ge bits with daBits; returns this party's share of
// c = sum_j ge_j in Z_{2^32}. ge_arith (N words) receives per-doc shares.
uint32_t B2aRound(Transport& tp, const Params& par, QueryMaterial& mat,
                  int party, const std::vector<uint64_t>& ge,
                  std::vector<uint32_t>* ge_arith);

// Round C: opens c + r_c and evaluates the two DCFs of the
// interval-containment gate (b = 1{x >= k+r_c} - 1{x >= 2^31+r_c} + w,
// exact for every mask r_c). Returns this party's XOR share of
// b = 1{c >= k}.
uint8_t DcfCompareBit(Transport& tp, QueryMaterial& mat, int party,
                      uint32_t c_share);

// Round D (baseline): z1 = b AND eq, z2 = b AND y, one framed message. Both
// ANDs share one scalar alpha triple (SvView carries two gamma vectors).
void RoundD(Transport& tp, const Params& par, QueryMaterial& mat, int party,
            uint8_t b_share, const std::vector<uint64_t>& eq,
            const std::vector<uint64_t>& y, std::vector<uint64_t>* z1,
            std::vector<uint64_t>* z2);

enum NextBitKind { kNoNext = 0, kNextScore, kNextIndex };

// Round B for the round-reduced mode: B2A of ge plus, unless kNoNext, the
// two candidate y's for bit i-1, all in one framed message.
//   cand0 = (eq XOR y) AND key_bits[i-1]   (eq after update if b = 0)
//   cand1 = y AND key_bits[i-1]            (eq after update if b = 1)
// kNextScore consumes two search triples; kNextIndex computes both
// candidates locally with the own index-bit share idx_next. Returns the
// c share, like B2aRound.
uint32_t B2aRoundOpt(Transport& tp, const Params& par, QueryMaterial& mat,
                     int party, const std::vector<uint64_t>& ge,
                     const std::vector<uint64_t>& eq,
                     const std::vector<uint64_t>& y, NextBitKind next,
                     const std::vector<uint64_t>& key_next,
                     const std::vector<uint64_t>& idx_next,
                     std::vector<uint32_t>* ge_arith,
                     std::vector<uint64_t>* cand0,
                     std::vector<uint64_t>* cand1);

// Round D for the round-reduced mode: z1 = b AND eq, z2 = b AND y with one
// alpha, zsel = b AND (cand0 XOR cand1) with a second alpha. One framed
// message (two e_b opens).
void RoundDOpt(Transport& tp, const Params& par, QueryMaterial& mat, int party,
               uint8_t b_share, const std::vector<uint64_t>& eq,
               const std::vector<uint64_t>& y,
               const std::vector<uint64_t>& diff, std::vector<uint64_t>* z1,
               std::vector<uint64_t>* z2, std::vector<uint64_t>* zsel);

}  // namespace p2rag
