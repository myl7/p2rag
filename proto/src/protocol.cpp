// Server-side protocol orchestration.

#include "protocol.h"

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>

#include "gadgets.h"

namespace p2rag {

namespace {

// d[j] = E_j . v + B_j . delta + ba[j], all in Z_{2^64}. Two matrix-vector
// products fused into one pass so each row of E and B is read once.
void MatVecAdd(const uint64_t* E, const uint64_t* v, const uint64_t* B,
               const uint64_t* delta, const uint64_t* ba, size_t N, uint32_t m,
               uint64_t* d) {
#pragma omp parallel for schedule(static)
  for (int64_t j = 0; j < (int64_t)N; j++) {
    const uint64_t* e = E + (size_t)j * m;
    const uint64_t* b = B + (size_t)j * m;
    uint64_t s1 = 0, s2 = 0;
    for (uint32_t t = 0; t < m; t++) {
      s1 += e[t] * v[t];
      s2 += b[t] * delta[t];
    }
    d[j] = s1 + s2 + ba[j];
  }
}

const uint64_t* MapRo(const std::string& path, size_t expect, int* fd) {
  *fd = open(path.c_str(), O_RDONLY);
  if (*fd < 0) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    exit(1);
  }
  void* p = mmap(nullptr, expect, PROT_READ, MAP_PRIVATE, *fd, 0);
  if (p == MAP_FAILED) {
    fprintf(stderr, "cannot mmap %s\n", path.c_str());
    exit(1);
  }
  return (const uint64_t*)p;
}

}  // namespace

Server::Server(int party, const Params& par, const std::string& setup_dir,
               int threads)
    : party_(party), par_(par), threads_(threads) {
  omp_set_num_threads(threads_);
  size_t bytes = (size_t)par_.N * par_.m * 8;
  std::string sdir = setup_dir + "/s" + std::to_string(party);
  E_ = MapRo(sdir + "/E.bin", bytes, &fd_e_);
  B_ = MapRo(sdir + "/B.bin", bytes, &fd_b_);
}

Server::~Server() {
  size_t bytes = (size_t)par_.N * par_.m * 8;
  munmap((void*)E_, bytes);
  munmap((void*)B_, bytes);
  if (fd_e_ >= 0) close(fd_e_);
  if (fd_b_ >= 0) close(fd_b_);
}

void Server::Pretouch() {
  size_t bytes = (size_t)par_.N * par_.m * 8;
  const size_t page = 4096;
#pragma omp parallel for schedule(static)
  for (int64_t off = 0; off < (int64_t)bytes; off += (int64_t)page)
    if (*(volatile const uint64_t*)((const uint8_t*)E_ + off) == 0xdeadbeef)
      fprintf(stderr, "unreachable\n");
#pragma omp parallel for schedule(static)
  for (int64_t off = 0; off < (int64_t)bytes; off += (int64_t)page)
    if (*(volatile const uint64_t*)((const uint8_t*)B_ + off) == 0xdeadbeef)
      fprintf(stderr, "unreachable\n");
}

QueryStats Server::RunQuery(const uint64_t* p_share, QueryMaterial& mat,
                            bool test_mode, std::vector<uint8_t>* sel_open,
                            uint64_t* dbg_d, std::vector<uint8_t>* dbg_b) {
  const Params& par = mat.params();
  if (par.N != par_.N || par.m != par_.m || par.k != par_.k ||
      par.mode != par_.mode) {
    fprintf(stderr, "material params differ from server params\n");
    exit(1);
  }
  size_t N = par.N, m = par.m, W = par.words();
  int tau = par.tau(), l = par.l();
  QueryStats st;

  int64_t t0 = NowNs();

  // ---- Phase 1: dot product. Open delta = p - a, then two matvecs. ----
  std::vector<uint64_t> delta(m), v(m), d(N);
  for (uint32_t t = 0; t < m; t++) delta[t] = p_share[t] - mat.a_share()[t];
  peer_->Exchange(kPhDot, delta.data(), m * 8, v.data(), m * 8);
  for (uint32_t t = 0; t < m; t++) delta[t] += v[t];  // v reused below
  if (party_ == 0) {
    for (uint32_t t = 0; t < m; t++) v[t] = mat.a_share()[t] + delta[t];
    MatVecAdd(E_, v.data(), B_, delta.data(), mat.ba_share(), N, m, d.data());
  } else {
    MatVecAdd(E_, mat.a_share(), B_, delta.data(), mat.ba_share(), N, m,
              d.data());
  }
  st.dot_wall_ns = NowNs() - t0;
  if (dbg_d != nullptr) memcpy(dbg_d, d.data(), N * 8);

  // ---- Phase 2: offset and A2B. ----
  int64_t t1 = NowNs();
  if (party_ == 0)
    for (size_t j = 0; j < N; j++) d[j] += kScoreOffset;
  std::vector<std::vector<uint64_t>> key_bits;
  A2B(*peer_, mat, party_, d, &key_bits);
  st.a2b_wall_ns = NowNs() - t1;

  // Index bits are public (j is known to both servers); as key-bit shares
  // S0 would hold the bit and S1 a zero, but for the local ANDs below both
  // parties just use the public pattern.
  std::vector<std::vector<uint64_t>> idx_bits(tau);
  for (int t = 0; t < tau; t++) IndexBitWords(N, t, &idx_bits[t]);

  // ---- Phase 3: MSB-first threshold search. ----
  std::vector<uint64_t> eq(W), gt(W), y(W), ge(W), z1(W), z2(W);
  if (party_ == 0)
    std::fill(eq.begin(), eq.end(), ~0ull);
  std::vector<uint64_t> zeros(W, 0);
  std::vector<uint32_t> ge_arith(N);
  std::vector<uint64_t> cand0(W), cand1(W), zsel(W), diff(W);
  st.iter_wall_ns.reserve(l);
  st.iter_wait_ns.reserve(l);
  int64_t wait_base = 0;

  for (int i = l - 1; i >= 0; i--) {
    int64_t ti = NowNs();
    // Key layout: key = u * 2^tau + j. Positions [tau, l) carry the score
    // bits of u (shared, from A2B); positions [0, tau) the public index
    // bits of j.
    bool score_bit = i >= tau;
    if (par.mode == 0) {
      if (score_bit) {
        std::vector<const uint64_t*> xs{eq.data()},
            ys{key_bits[i - tau].data()};
        std::vector<uint64_t*> outs{y.data()};
        AndBatch(*peer_, W, mat, party_, kPoolSearch, xs, ys, outs,
                 kPhSearch);
      } else {
        // Index bits are public (j is known to both servers): local AND,
        // no triple, no round.
        const std::vector<uint64_t>& pb = idx_bits[i];
        for (size_t w = 0; w < W; w++) y[w] = eq[w] & pb[w];
      }
    } else {
      if (i == l - 1) {
        // First iteration processes u's MSB, a shared bit: one Beaver AND.
        std::vector<const uint64_t*> xs{eq.data()},
            ys{key_bits[i - tau].data()};
        std::vector<uint64_t*> outs{y.data()};
        AndBatch(*peer_, W, mat, party_, kPoolSearch, xs, ys, outs,
                 kPhSearch);
      }
      // else y was selected by the previous round D.
    }
    for (size_t w = 0; w < W; w++) ge[w] = gt[w] ^ y[w];

    uint32_t c_share;
    if (par.mode == 0) {
      c_share = B2aRound(*peer_, par, mat, party_, ge, &ge_arith);
    } else {
      NextBitKind next = kNoNext;
      if (i >= 1) next = (i - 1 >= tau) ? kNextScore : kNextIndex;
      const std::vector<uint64_t>& key_next =
          next == kNextScore ? key_bits[i - 1 - tau] : zeros;
      const std::vector<uint64_t>& idx_next =
          next == kNextIndex ? idx_bits[i - 1] : zeros;
      c_share = B2aRoundOpt(*peer_, par, mat, party_, ge, eq, y, next,
                            key_next, idx_next, &ge_arith, &cand0, &cand1);
    }
    uint8_t b_share = DcfCompareBit(*peer_, mat, party_, c_share);
    if (dbg_b != nullptr) dbg_b->push_back(b_share);

    if (par.mode == 0 || i == 0) {
      RoundD(*peer_, par, mat, party_, b_share, eq, y, &z1, &z2);
      for (size_t w = 0; w < W; w++) {
        eq[w] ^= y[w] ^ z1[w];
        gt[w] ^= y[w] ^ z2[w];
      }
    } else {
      for (size_t w = 0; w < W; w++) diff[w] = cand0[w] ^ cand1[w];
      RoundDOpt(*peer_, par, mat, party_, b_share, eq, y, diff, &z1, &z2,
                &zsel);
      for (size_t w = 0; w < W; w++) {
        eq[w] ^= y[w] ^ z1[w];
        gt[w] ^= y[w] ^ z2[w];
      }
      for (size_t w = 0; w < W; w++) y[w] = cand0[w] ^ zsel[w];
    }
    st.iter_wall_ns.push_back(NowNs() - ti);
    int64_t w_now = peer_->Get(kPhSearch).wait_ns;
    st.iter_wait_ns.push_back(w_now - wait_base);
    wait_base = w_now;
  }
  st.search_wall_ns = 0;
  for (int64_t w : st.iter_wall_ns) st.search_wall_ns += w;

  // ---- Final: sel = gt XOR eq. ----
  int64_t t3 = NowNs();
  std::vector<uint64_t> sel(W);
  for (size_t w = 0; w < W; w++) sel[w] = gt[w] ^ eq[w];
  st.final_wall_ns = NowNs() - t3;
  st.e2e_ns = NowNs() - t0;

  if (test_mode) {
    int64_t t4 = NowNs();
    std::vector<uint64_t> sel_peer(W);
    peer_->Exchange(kPhTestOpen, sel.data(), W * 8, sel_peer.data(), W * 8);
    for (size_t w = 0; w < W; w++) sel[w] ^= sel_peer[w];
    int pc = PopcountWords(sel);
    if (pc != (int)par.k) {
      fprintf(stderr,
              "party %d: warning: sel popcount %d != k %u (continuing for "
              "diagnosis)\n",
              party_, pc, par.k);
    }
    sel_open->assign(N, 0);
    for (size_t j = 0; j < N; j++)
      (*sel_open)[j] = (uint8_t)((sel[j >> 6] >> (j & 63)) & 1);
    st.testopen_wall_ns = NowNs() - t4;
  }
  mat.AssertAllConsumed();

  for (int p = 0; p < kNumPhases; p++) st.ph[p] = peer_->Get(p);
  return st;
}

std::string StatsToJson(const QueryStats& st, int party, uint32_t query_idx,
                        const Params& par, const QueryMaterial& mat) {
  JsonLine j;
  j.Add("party", (int64_t)party);
  j.Add("query", (int64_t)query_idx);
  j.Add("N", (int64_t)par.N);
  j.Add("k", (int64_t)par.k);
  j.Add("mode", (int64_t)par.mode);
  j.Add("e2e_ns", st.e2e_ns);
  j.Add("dot_wall_ns", st.dot_wall_ns);
  j.Add("dot_wait_ns", st.ph[kPhDot].wait_ns);
  j.Add("a2b_wall_ns", st.a2b_wall_ns);
  j.Add("a2b_wait_ns", st.ph[kPhA2b].wait_ns);
  j.Add("search_wall_ns", st.search_wall_ns);
  j.Add("search_wait_ns", st.ph[kPhSearch].wait_ns);
  j.Add("final_wall_ns", st.final_wall_ns);
  j.Add("testopen_wall_ns", st.testopen_wall_ns);
  j.Add("dot_rounds", st.ph[kPhDot].rounds);
  j.Add("a2b_rounds", st.ph[kPhA2b].rounds);
  j.Add("search_rounds", st.ph[kPhSearch].rounds);
  j.Add("testopen_rounds", st.ph[kPhTestOpen].rounds);
  j.Add("dot_bytes", st.ph[kPhDot].bytes_sent);
  j.Add("a2b_bytes", st.ph[kPhA2b].bytes_sent);
  j.Add("search_bytes", st.ph[kPhSearch].bytes_sent);
  j.Add("testopen_bytes", st.ph[kPhTestOpen].bytes_sent);
  // Mean per-iteration wall and compute (wall - shim wait).
  double it_mean = 0, it_compute_mean = 0;
  if (!st.iter_wall_ns.empty()) {
    double sw = 0, sc = 0;
    for (size_t i = 0; i < st.iter_wall_ns.size(); i++) {
      sw += (double)st.iter_wall_ns[i];
      sc += (double)(st.iter_wall_ns[i] - st.iter_wait_ns[i]);
    }
    it_mean = sw / st.iter_wall_ns.size();
    it_compute_mean = sc / st.iter_wall_ns.size();
  }
  j.Add("iter_wall_mean_ns", it_mean);
  j.Add("iter_compute_mean_ns", it_compute_mean);
  QueryMaterial::CategoryBytes cb = mat.CategorySizes();
  j.Add("off_ba_bytes", (int64_t)cb.ba);
  j.Add("off_a2b_bytes", (int64_t)cb.a2b);
  j.Add("off_search_bytes", (int64_t)cb.search);
  j.Add("off_dabit_bytes", (int64_t)cb.dabit);
  j.Add("off_dcf_bytes", (int64_t)cb.dcf);
  j.Add("off_sv_bytes", (int64_t)cb.sv);
  j.Add("off_total_bytes", (int64_t)cb.total);
  j.Add("static_eb_bytes",
        (int64_t)(2 * (size_t)par.N * par.m * 8));
  return j.Render();
}

}  // namespace p2rag
