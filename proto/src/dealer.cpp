// Trusted dealer: setup and per-query material generation.

#include "dealer.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <numeric>

#include "dcf_wrap.h"
#include "prng.h"

namespace p2rag {

namespace {

constexpr uint32_t kMetaMagic = 0x4d455450;  // "PTFM"

// One query in flight: [a] shares (needed for the shared [Ba] sweep) and
// the two material buffers.
struct QueryGen {
  std::vector<uint64_t> a0, a1;  // m words each
  std::vector<uint64_t> a;       // true a
  std::vector<uint64_t> ba0, ba1;  // N words each, filled by the sweep
  std::vector<uint8_t> mat[2];
};

void GenA(const uint8_t key_q[16], uint32_t m, QueryGen* g) {
  g->a0.resize(m);
  g->a1.resize(m);
  g->a.resize(m);
  PrfStream prf(key_q);
  prf.Bytes(0, (uint64_t)m * 8, (uint8_t*)g->a0.data());
  prf.Bytes((uint64_t)m * 8, (uint64_t)m * 8, (uint8_t*)g->a1.data());
  for (uint32_t t = 0; t < m; t++) g->a[t] = g->a0[t] + g->a1[t];
}

// One sweep over the regenerated B fills [Ba] for all queries at once.
void BaSweep(const SetupMeta& meta, QueryGen* qs, size_t Q) {
  uint32_t N = meta.par.N, m = meta.par.m;
  for (size_t q = 0; q < Q; q++) {
    qs[q].ba0.assign(N, 0);
    qs[q].ba1.assign(N, 0);
  }
#pragma omp parallel
  {
    std::vector<uint64_t> lb0(m), lb1(m);
    PrfStream s0(meta.seed_b0), s1(meta.seed_b1);
#pragma omp for schedule(static)
    for (int64_t j = 0; j < (int64_t)N; j++) {
      s0.Bytes((uint64_t)j * m * 8, m * 8, (uint8_t*)lb0.data());
      s1.Bytes((uint64_t)j * m * 8, m * 8, (uint8_t*)lb1.data());
      for (size_t q = 0; q < Q; q++) {
        const uint64_t* a = qs[q].a.data();
        uint64_t acc0 = 0, acc1 = 0;
        for (uint32_t t = 0; t < m; t++) {
          acc0 += lb0[t] * a[t];
          acc1 += lb1[t] * a[t];
        }
        qs[q].ba0[j] = acc0;
        qs[q].ba1[j] = acc1;
      }
    }
  }
}

// Fills both servers' material for one query (assumes [a] and [Ba] ready).
void GenQueryMaterial(const SetupMeta& meta, const Params& par,
                      const uint8_t key_q[16], QueryGen* g) {
  size_t N = par.N, m = par.m, W = par.words();
  MaterialCounts c = MaterialCounts::For(par);
  MatWriter w0(par, c), w1(par, c);
  w0.Begin(&g->mat[0]);
  w1.Begin(&g->mat[1]);
  w0.SetPrgState(meta.prg_state);
  w1.SetPrgState(meta.prg_state);

  PrfStream prf(key_q);
  uint64_t off = 4ull * m * 8;  // [a] randomness came from the same stream
  auto Next = [&](void* dst, size_t len) {
    prf.Bytes(off, len, (uint8_t*)dst);
    off += len;
  };

  for (uint32_t t = 0; t < m; t++) {
    w0.a()[t] = g->a0[t];
    w1.a()[t] = g->a1[t];
  }
  memcpy(w0.ba(), g->ba0.data(), N * 8);
  memcpy(w1.ba(), g->ba1.data(), N * 8);

  // Bit-sliced Beaver triples: tA, tB uniform; tC = tA & tB; party 0 holds
  // uniform shares, party 1 the XOR complements. Randomness per gate:
  // tA (W), tB (W), party-0 shares (3W).
  std::vector<uint64_t> r5(5 * W);
  auto GenTriple = [&](TripleView* t0, TripleView* t1) {
    Next(r5.data(), 5 * W * 8);
    uint64_t* a0w = const_cast<uint64_t*>(t0->t[0]);
    uint64_t* a1w = const_cast<uint64_t*>(t1->t[0]);
    uint64_t* b0w = const_cast<uint64_t*>(t0->t[1]);
    uint64_t* b1w = const_cast<uint64_t*>(t1->t[1]);
    uint64_t* c0w = const_cast<uint64_t*>(t0->t[2]);
    uint64_t* c1w = const_cast<uint64_t*>(t1->t[2]);
    for (size_t w = 0; w < W; w++) {
      uint64_t ta = r5[w], tb = r5[W + w];
      uint64_t tc = ta & tb;
      a0w[w] = r5[2 * W + w];
      a1w[w] = ta ^ r5[2 * W + w];
      b0w[w] = r5[3 * W + w];
      b1w[w] = tb ^ r5[3 * W + w];
      c0w[w] = r5[4 * W + w];
      c1w[w] = tc ^ r5[4 * W + w];
    }
  };
  for (size_t i = 0; i < c.n_a2b; i++) {
    TripleView t0 = w0.NewA2b(), t1 = w1.NewA2b();
    GenTriple(&t0, &t1);
  }
  for (size_t i = 0; i < c.n_search; i++) {
    TripleView t0 = w0.NewSearch(), t1 = w1.NewSearch();
    GenTriple(&t0, &t1);
  }

  // daBits: value r (bit j of doc j), <r> as words and [r] in Z_{2^32}.
  {
    std::vector<uint64_t> rv(W), rb0(W);
    std::vector<uint32_t> ra0(N);
    for (size_t i = 0; i < c.n_dabit; i++) {
      DabitView d0 = w0.NewDabit();
      DabitView d1 = w1.NewDabit();
      Next(rv.data(), W * 8);
      Next(rb0.data(), W * 8);
      Next(ra0.data(), N * 4);
      uint64_t* b0w = const_cast<uint64_t*>(d0.r_bool);
      uint64_t* b1w = const_cast<uint64_t*>(d1.r_bool);
      uint32_t* a0w = const_cast<uint32_t*>(d0.r_arith);
      uint32_t* a1w = const_cast<uint32_t*>(d1.r_arith);
      for (size_t w = 0; w < W; w++) {
        b0w[w] = rb0[w];
        b1w[w] = rv[w] ^ rb0[w];
      }
      for (size_t j = 0; j < N; j++) {
        uint32_t rbit = (uint32_t)((rv[j >> 6] >> (j & 63)) & 1ull);
        a0w[j] = ra0[j];
        a1w[j] = rbit - ra0[j];
      }
    }
  }

  // DCF keys for the two-sided interval-containment comparison
  // (spec, round C): b = g_B - g_A + w with g_T = 1{x < T} (the fss DCF's
  // native lt predicate, beta = 1), A = (k + r_c) mod 2^32,
  // B = (2^31 + r_c) mod 2^32, and w = [A > B]. The arc [A, B) has length
  // 2^31 - k < 2^32 and its membership is exactly 1{c >= k} for every mask
  // r_c; the lt form has no degenerate threshold (alpha = 0 is simply
  // "never"), so w = [A > B] suffices.
  EnsureDcfInit(meta);
  {
    uint8_t seeds[2][16];
    for (size_t i = 0; i < c.n_dcf; i++) {
      DcfView d0 = w0.NewDcf();
      DcfView d1 = w1.NewDcf();
      uint32_t rc = 0, rc0 = 0, w = 0, w0 = 0;
      Next(&rc, 4);
      Next(&rc0, 4);
      const uint32_t A = (uint32_t)(par.k + rc);
      const uint32_t B = (uint32_t)(0x80000000u + rc);
      w = A > B ? 1u : 0u;
      Next(&w0, 1);
      w0 &= 1u;
      const uint32_t alphas[2] = {A, B};
      for (int keyi = 0; keyi < 2; keyi++) {
        Next(seeds, 32);
        uint8_t k0[kDcfKeyLen], k1[kDcfKeyLen];
        DcfGen32(alphas[keyi], seeds, k0, k1);
        memcpy(const_cast<uint8_t*>(d0.key[keyi]), k0, kDcfKeyLen);
        memcpy(const_cast<uint8_t*>(d1.key[keyi]), k1, kDcfKeyLen);
      }
      *(const_cast<uint32_t*>(d0.rc_share)) = rc0;
      *(const_cast<uint32_t*>(d1.rc_share)) = rc - rc0;
      *(const_cast<uint8_t*>(d0.w_share)) = (uint8_t)w0;
      *(const_cast<uint8_t*>(d1.w_share)) = (uint8_t)(w ^ w0);
    }
  }

  // Scalar-vector triples: scalar alpha (bit), vectors gamma (2 per set),
  // products alpha & gamma. Randomness: alpha val, alpha share0, then per
  // vector: value, share0, product share0.
  {
    uint64_t hdr[2];
    std::vector<uint64_t> r3(3 * W);
    for (size_t i = 0; i < c.n_sv; i++) {
      SvView s0v = w0.NewSv();
      SvView s1v = w1.NewSv();
      Next(hdr, 16);
      uint64_t alpha = hdr[0] & 1ull;
      uint64_t alpha0 = hdr[1] & 1ull;
      w0.SetSvAlpha(s0v, alpha0);
      w1.SetSvAlpha(s1v, alpha ^ alpha0);
      uint64_t am = (uint64_t)0 - alpha;
      for (int vec = 0; vec < 2; vec++) {
        Next(r3.data(), 3 * W * 8);
        uint64_t* g0w = const_cast<uint64_t*>(s0v.g[vec]);
        uint64_t* g1w = const_cast<uint64_t*>(s1v.g[vec]);
        uint64_t* p0w = const_cast<uint64_t*>(s0v.prod[vec]);
        uint64_t* p1w = const_cast<uint64_t*>(s1v.prod[vec]);
        for (size_t w = 0; w < W; w++) {
          uint64_t gv = r3[w];
          uint64_t g0 = r3[W + w];
          uint64_t prod0 = r3[2 * W + w];
          g0w[w] = g0;
          g1w[w] = gv ^ g0;
          p0w[w] = prod0;
          p1w[w] = (am & gv) ^ prod0;
        }
      }
    }
  }

  w0.Finish();
  w1.Finish();
}

// Generates material for a batch of queries. Optionally writes files.
void GenerateQueries(const SetupMeta& meta, const Params& par,
                     const uint8_t seed[16], const uint32_t* qids, size_t nq,
                     const std::string* dir, QueryGen* gs) {
  uint8_t key_q[16];
  for (size_t q = 0; q < nq; q++) {
    PrfStream::DeriveKey(seed, 0x40000000u + qids[q], key_q);
    GenA(key_q, par.m, &gs[q]);
  }
  BaSweep(meta, gs, nq);
  for (size_t q = 0; q < nq; q++) {
    PrfStream::DeriveKey(seed, 0x40000000u + qids[q], key_q);
    GenQueryMaterial(meta, par, key_q, &gs[q]);
    if (dir != nullptr) {
      char path[512];
      snprintf(path, sizeof(path), "%s/s0/q%u.bin", dir->c_str(), qids[q]);
      WriteFileBytes(path, gs[q].mat[0].data(), gs[q].mat[0].size());
      snprintf(path, sizeof(path), "%s/s1/q%u.bin", dir->c_str(), qids[q]);
      WriteFileBytes(path, gs[q].mat[1].data(), gs[q].mat[1].size());
    }
  }
}

void WriteMeta(const std::string& dir, const SetupMeta& meta) {
  std::vector<uint8_t> buf(4 + 4 + 4 + 4 + 16 + 16 + 16 + 64);
  uint32_t magic = kMetaMagic;
  memcpy(buf.data(), &magic, 4);
  memcpy(buf.data() + 4, &meta.par.N, 4);
  memcpy(buf.data() + 8, &meta.par.m, 4);
  memcpy(buf.data() + 12, &meta.ties, 4);
  memcpy(buf.data() + 16, meta.seed_x, 16);
  memcpy(buf.data() + 32, meta.seed_b0, 16);
  memcpy(buf.data() + 48, meta.seed_b1, 16);
  memcpy(buf.data() + 64, meta.prg_state, 64);
  WriteFileBytes(dir + "/meta.bin", buf.data(), buf.size());
}

}  // namespace

void EnsureDcfInit(const SetupMeta& meta) {
  static bool done = false;
  if (!done) {
    // meta.prg_state is 64 bytes = 4 AES-128 keys for the DCF PRG.
    DcfInit(reinterpret_cast<const uint8_t(*)[16]>(meta.prg_state));
    done = true;
  }
}


SetupMeta LoadSetupMeta(const std::string& dir) {
  std::string data = ReadFileBytes(dir + "/meta.bin", 4096);
  SetupMeta meta;
  uint32_t magic = 0;
  memcpy(&magic, data.data(), 4);
  if (magic != kMetaMagic) {
    fprintf(stderr, "bad setup meta magic in %s\n", dir.c_str());
    exit(1);
  }
  memcpy(&meta.par.N, data.data() + 4, 4);
  memcpy(&meta.par.m, data.data() + 8, 4);
  memcpy(&meta.ties, data.data() + 12, 4);
  memcpy(meta.seed_x, data.data() + 16, 16);
  memcpy(meta.seed_b0, data.data() + 32, 16);
  memcpy(meta.seed_b1, data.data() + 48, 16);
  memcpy(meta.prg_state, data.data() + 64, 64);
  return meta;
}

void DealerSetup(const std::string& dir, uint32_t N, uint32_t m, int ties,
                 const uint8_t seed[16]) {
  if (ties && N < 64) {
    fprintf(stderr, "tie mode needs N >= 64\n");
    exit(1);
  }
  mkdir(dir.c_str(), 0755);
  mkdir((dir + "/s0").c_str(), 0755);
  mkdir((dir + "/s1").c_str(), 0755);
  SetupMeta meta;
  meta.par.N = N;
  meta.par.m = m;
  meta.ties = (uint32_t)ties;
  PrfStream::DeriveKey(seed, 1, meta.seed_x);
  PrfStream::DeriveKey(seed, 2, meta.seed_b0);
  PrfStream::DeriveKey(seed, 3, meta.seed_b1);
  uint8_t prg_seed[16];
  PrfStream::DeriveKey(seed, 4, prg_seed);
  PrfStream(prg_seed).Bytes(0, 64, meta.prg_state);
  WriteMeta(dir, meta);

  // Delta payload keys: K_j random 128-bit, additively shared.
  {
    std::vector<uint64_t> k0((size_t)N * 2), k1((size_t)N * 2);
    {
      uint8_t kseed[16];
      PrfStream::DeriveKey(seed, 7, kseed);
      std::vector<uint64_t> kv((size_t)N * 2);
      PrfStream(kseed).Bytes(0, (size_t)N * 2 * 8, (uint8_t*)kv.data());
      std::vector<uint64_t> r((size_t)N * 2);
      PrfStream::DeriveKey(seed, 8, kseed);
      PrfStream(kseed).Bytes(0, (size_t)N * 2 * 8, (uint8_t*)r.data());
      for (size_t i = 0; i < (size_t)N * 2; i++) {
        k0[i] = r[i];
        k1[i] = kv[i] - r[i];
      }
    }
    WriteFileBytes(dir + "/s0/K.bin", k0.data(), (size_t)N * 16);
    WriteFileBytes(dir + "/s1/K.bin", k1.data(), (size_t)N * 16);
  }
  const char* names[5] = {"/X.bin", "/s0/E.bin", "/s1/E.bin", "/s0/B.bin",
                          "/s1/B.bin"};
  int fds[5];
  for (int i = 0; i < 5; i++) {
    std::string p = dir + names[i];
    fds[i] = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fds[i] < 0) {
      fprintf(stderr, "cannot create %s\n", p.c_str());
      exit(1);
    }
  }
  // Tie modes: 1 = N/64 distinct (cyclic), 2 = N/16 distinct (cyclic),
  // 3 = every value exactly twice (pairs, doc = j/2).
  uint32_t group = ties == 3 ? (N + 1) / 2
                   : ties == 2 ? N / 16
                               : N / 64;
  size_t rows_per_chunk = 128;
#pragma omp parallel
  {
    std::vector<uint64_t> x((size_t)rows_per_chunk * m),
        b0((size_t)rows_per_chunk * m), b1((size_t)rows_per_chunk * m),
        e((size_t)rows_per_chunk * m);
    uint8_t rk[16];
    PrfStream s0(meta.seed_b0), s1(meta.seed_b1);
#pragma omp for schedule(static)
    for (int64_t chunk = 0;
         chunk < (int64_t)((N + rows_per_chunk - 1) / rows_per_chunk);
         chunk++) {
      size_t r0 = (size_t)chunk * rows_per_chunk;
      size_t nr = std::min<size_t>(rows_per_chunk, N - r0);
      size_t words = nr * m;
      s0.Bytes((uint64_t)r0 * m * 8, words * 8, (uint8_t*)b0.data());
      s1.Bytes((uint64_t)r0 * m * 8, words * 8, (uint8_t*)b1.data());
      for (size_t j = 0; j < nr; j++) {
        uint32_t doc = ties == 0 ? (uint32_t)(r0 + j)
                       : ties == 3 ? (uint32_t)((r0 + j) / 2)
                                   : (uint32_t)((r0 + j) % group);
        PrfStream::DeriveKey(meta.seed_x, doc, rk);
        GenQueryFixed(rk, m, &x[j * m]);
        for (uint32_t t = 0; t < m; t++)
          e[j * m + t] = x[j * m + t] - b0[j * m + t] - b1[j * m + t];
      }
      // pwrite at absolute offsets: threads write disjoint ranges, no
      // ordering hazard.
      ssize_t rc;
      rc = pwrite(fds[0], x.data(), words * 8, (off_t)(r0 * m * 8));
      rc = pwrite(fds[1], e.data(), words * 8, (off_t)(r0 * m * 8));
      rc = pwrite(fds[2], e.data(), words * 8, (off_t)(r0 * m * 8));
      rc = pwrite(fds[3], b0.data(), words * 8, (off_t)(r0 * m * 8));
      rc = pwrite(fds[4], b1.data(), words * 8, (off_t)(r0 * m * 8));
      (void)rc;
    }
  }
  for (int i = 0; i < 5; i++) close(fds[i]);
}

void DealerQueries(const std::string& dir, const Params& par,
                   const uint8_t seed[16], uint32_t qid_start, uint32_t nq) {
  SetupMeta meta = LoadSetupMeta(dir);
  if (meta.par.N != par.N || meta.par.m != par.m) {
    fprintf(stderr, "query params N/m do not match setup\n");
    exit(1);
  }
  std::vector<uint32_t> qids(nq);
  for (uint32_t i = 0; i < nq; i++) qids[i] = qid_start + i;
  std::vector<QueryGen> gs(nq);
  GenerateQueries(meta, par, seed, qids.data(), nq, &dir, gs.data());
}

void DealerQueryPair(const SetupMeta& meta, const Params& par,
                     const uint8_t seed[16], uint32_t qid,
                     std::vector<uint8_t>* out0, std::vector<uint8_t>* out1) {
  QueryGen g;
  GenerateQueries(meta, par, seed, &qid, 1, nullptr, &g);
  *out0 = std::move(g.mat[0]);
  *out1 = std::move(g.mat[1]);
}

void RegenerateX(const SetupMeta& meta, int ties, std::vector<uint64_t>* x) {
  uint32_t N = meta.par.N, m = meta.par.m;
  uint32_t group = ties == 3 ? (N + 1) / 2
                   : ties == 2 ? N / 16
                               : N / 64;
  x->assign((size_t)N * m, 0);
#pragma omp parallel for
  for (int64_t j = 0; j < (int64_t)N; j++) {
    uint32_t doc = ties == 0 ? (uint32_t)j
                   : ties == 3 ? (uint32_t)(j / 2)
                               : (uint32_t)(j % group);
    uint8_t rk[16];
    PrfStream::DeriveKey(meta.seed_x, doc, rk);
    GenQueryFixed(rk, m, x->data() + (size_t)j * m);
  }
}

}  // namespace p2rag
