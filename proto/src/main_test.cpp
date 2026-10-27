// Unit tests and in-process end-to-end tests for the beta-server spike.
//
// Every test runs both parties on loopback TCP with in-memory dealer
// material, so the gadget/protocol code paths are exactly the ones the
// measurement binaries use.

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <omp.h>

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "dealer.h"
#include "gadgets.h"
#include "preproc.h"
#include "prng.h"
#include "protocol.h"
#include "transport.h"

using namespace p2rag;

static int g_failures = 0;

#define CHECK(cond)                                                      \
  do {                                                                   \
    if (!(cond)) {                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, \
              #cond);                                                    \
      g_failures++;                                                      \
    }                                                                    \
  } while (0)

namespace {

struct PairRun {
  std::unique_ptr<Transport> t0, t1;
  PairRun() {
    int lfd = ListenOn(0);
    sockaddr_in addr;
    socklen_t alen = sizeof(addr);
    getsockname(lfd, (sockaddr*)&addr, &alen);
    int port = ntohs(addr.sin_port);
    int cfd = ConnectRetry("127.0.0.1", port, 100, 20);
    int afd = AcceptConn(lfd);
    close(lfd);
    t0.reset(new Transport(afd, 0, 0));
    t1.reset(new Transport(cfd, 0, 0));
  }
};

void RunPair(std::function<void(Transport*)> f0,
             std::function<void(Transport*)> f1) {
  PairRun pr;
  std::thread th0([&] { f0(pr.t0.get()); });
  std::thread th1([&] { f1(pr.t1.get()); });
  th0.join();
  th1.join();
}

std::string g_tmpdir;

struct TestCtx {
  SetupMeta meta;
  Params par;  // N = 256
};

TestCtx g_ctx;

const uint64_t* MapX(const std::string& dir, size_t bytes) {
  int fd = open((dir + "/X.bin").c_str(), O_RDONLY);
  if (fd < 0) {
    fprintf(stderr, "cannot open X.bin\n");
    exit(1);
  }
  void* p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (p == MAP_FAILED) {
    fprintf(stderr, "cannot mmap X.bin\n");
    exit(1);
  }
  return (const uint64_t*)p;
}

struct PairMat {
  QueryMaterial m0, m1;
  PairMat(const Params& par, uint32_t qid) {
    std::vector<uint8_t> b0, b1;
    uint8_t seed[16];
    OsRandom(seed, 16);
    DealerQueryPair(g_ctx.meta, par, seed, qid, &b0, &b1);
    m0.Load(b0.data(), b0.size());
    m1.Load(b1.data(), b1.size());
  }
};

// Opens this party's word vector to both sides (test-only helper).
std::vector<uint64_t> OpenMine(Transport* tp, std::vector<uint64_t> v) {
  std::vector<uint64_t> peer(v.size());
  tp->Exchange(kPhTestOpen, v.data(), v.size() * 8, peer.data(),
               peer.size() * 8);
  for (size_t i = 0; i < v.size(); i++) v[i] ^= peer[i];
  return v;
}

// Writes one DCF material entry for both parties with a forced mask rc,
// mirroring the dealer's generation (two-key interval containment + w).
void GenDcfEntryForTest(DcfView* dv, uint32_t rc, uint32_t k,
                        std::mt19937_64& rng) {
  const uint32_t A = (uint32_t)(k + rc);
  const uint32_t B = (uint32_t)(0x80000000u + rc);
  uint32_t w = A > B ? 1u : 0u;
  uint32_t w0 = (uint32_t)(rng() & 1u);
  const uint32_t alphas[2] = {A, B};
  for (int keyi = 0; keyi < 2; keyi++) {
    uint8_t seeds[2][16];
    for (auto& row : seeds)
      for (auto& b : row) b = (uint8_t)rng();
    uint8_t k0[kDcfKeyLen], k1[kDcfKeyLen];
    DcfGen32(alphas[keyi], seeds, k0, k1);
    memcpy(const_cast<uint8_t*>(dv[0].key[keyi]), k0, kDcfKeyLen);
    memcpy(const_cast<uint8_t*>(dv[1].key[keyi]), k1, kDcfKeyLen);
  }
  uint32_t rc0 = (uint32_t)rng();
  *(const_cast<uint32_t*>(dv[0].rc_share)) = rc0;
  *(const_cast<uint32_t*>(dv[1].rc_share)) = rc - rc0;
  *(const_cast<uint8_t*>(dv[0].w_share)) = (uint8_t)w0;
  *(const_cast<uint8_t*>(dv[1].w_share)) = (uint8_t)(w ^ w0);
}

void TestAdderPlan() {
  const AdderPlan& p = GetAdderPlan();
  printf("adder plan: %d init + %d prefix ANDs = %d total, depth %d (+1)\n",
         p.num_init_ands, p.num_prefix_ands, p.total_ands(), p.depth);
  CHECK(p.num_init_ands == 33);
  CHECK(p.num_prefix_ands == 162);  // 81 Sklansky nodes x 2
  CHECK(p.total_ands() == 195);
  CHECK(p.total_ands() == kA2bAnds);
  CHECK(p.depth == 6);
  CHECK(p.and_depth() == 7);

  // Plaintext simulation of the plan: W words, random addends, verify the
  // bits the A2B output expression produces.
  std::mt19937_64 rng(555);
  const size_t W = 3;  // 192 docs
  const size_t N = W * 64;
  bool sim_ok = true;
  for (int trial = 0; trial < 20; trial++) {
    std::vector<uint64_t> a(N), b(N);
    for (size_t j = 0; j < N; j++) {
      a[j] = rng() & ((1ull << 34) - 1);
      b[j] = rng() & ((1ull << 34) - 1);
    }
    // Level 0: G_i = a & b, P_i = a ^ b (plaintext), bit-sliced.
    std::vector<std::vector<uint64_t>> slots(100 + kScoreBits,
                                             std::vector<uint64_t>(W, 0));
    for (int i = 0; i < kScoreBits; i++)
      for (size_t w = 0; w < W; w++) {
        uint64_t av = 0, bv = 0;
        for (int t = 0; t < 64; t++) {
          size_t j = w * 64 + t;
          if (j < N) {
            av |= ((a[j] >> i) & 1ull) << t;
            bv |= ((b[j] >> i) & 1ull) << t;
          }
        }
        slots[100 + i][w] = av ^ bv;
        if (i < kScoreBits - 1) slots[i][w] = av & bv;
      }
    // The prefix overwrites P_i; save original p_i for the output check.
    std::vector<uint64_t> p_init_w(kScoreBits * W);
    for (int i = 0; i < kScoreBits; i++)
      for (size_t w = 0; w < W; w++) p_init_w[i * W + w] = slots[100 + i][w];
    for (size_t d = 0; d < p.levels.size(); d++) {
      std::vector<std::vector<uint64_t>> saved(33);
      for (const PrefixSave& sv : p.saves[d])
        saved[sv.dst - 200] = slots[sv.src];
      for (const PrefixOp& op : p.levels[d])
        for (size_t w = 0; w < W; w++)
          slots[op.dst][w] = slots[op.x][w] & slots[op.y][w];
      for (const PrefixFix& f : p.fixes[d])
        for (size_t w = 0; w < W; w++)
          slots[f.dst][w] ^= saved[f.xor_src - 200][w];
    }
    for (size_t j = 0; j < N; j++)
      for (int i = 0; i < kScoreBits; i++) {
        uint64_t sum = (a[j] + b[j]) & ((1ull << 34) - 1);  // mod 2^34
        int want = (int)((sum >> i) & 1ull);
        int pw = (int)((p_init_w[i * W + (j >> 6)] >> (j & 63)) & 1ull);
        if (i > 0) pw ^= (int)((slots[i - 1][j >> 6] >> (j & 63)) & 1ull);
        if (pw != want && sim_ok) {
          printf("sim first mismatch: trial %d j %zu bit %d want %d got %d "
                 "(a=%llu b=%llu)\n",
                 trial, j, i, want, pw, (unsigned long long)a[j],
                 (unsigned long long)b[j]);
          sim_ok = false;
        }
      }
  }
  CHECK(sim_ok);
  printf("adder plan plaintext sim: %s\n", sim_ok ? "ok" : "FAIL");
}

// Property test of the fss DCF wrapper: reconstruction g0 + g1 = 1{x<alpha}
// in Z_{2^32}, the low-bit XOR-share trick, and boundary alphas.
void TestDcfWrap() {
  uint8_t keys[4][16];
  OsRandom((uint8_t*)keys, sizeof(keys));
  DcfInit(keys);
  std::mt19937_64 rng(12345);
  bool recon_ok = true, lowbit_ok = true;
  for (int trial = 0; trial < 30; trial++) {
    uint32_t alpha = (uint32_t)rng();
    if (trial == 1) alpha = 0;
    if (trial == 2) alpha = 0xffffffffu;
    if (trial == 3) alpha = 1;
    uint8_t seeds[2][16];
    for (auto& row : seeds)
      for (auto& b : row) b = (uint8_t)rng();
    uint8_t k0[kDcfKeyBytes32], k1[kDcfKeyBytes32];
    DcfGen32(alpha, seeds, k0, k1);
    std::vector<uint32_t> xs = {alpha, alpha - 1, alpha + 1, 0, 0xffffffffu};
    for (int i = 0; i < 6; i++) xs.push_back((uint32_t)rng());
    for (uint32_t x : xs) {
      uint32_t g0 = DcfEval32(0, k0, x);
      uint32_t g1 = DcfEval32(1, k1, x);
      uint32_t want = x < alpha ? 1u : 0u;
      if (g0 + g1 != want) recon_ok = false;
      if (((g0 ^ g1) & 1u) != want) lowbit_ok = false;
    }
  }
  CHECK(recon_ok);
  CHECK(lowbit_ok);
  printf("dcf wrap: reconstruction %s, low-bit trick %s\n",
         recon_ok ? "ok" : "FAIL", lowbit_ok ? "ok" : "FAIL");
}

void TestAndBatch() {
  Params par = g_ctx.par;
  size_t W = par.words();
  std::mt19937_64 rng(777);
  std::vector<uint64_t> x0(W), x1(W), y0(W), y1(W);
  for (size_t w = 0; w < W; w++) {
    x0[w] = rng();
    x1[w] = rng();
    y0[w] = rng();
    y1[w] = rng();
  }
  std::vector<uint64_t> z0(W), z1(W);
  PairMat pm(par, 0);
  QueryMaterial* mats[2] = {&pm.m0, &pm.m1};
  std::vector<uint64_t>* xin[2] = {&x0, &x1};
  std::vector<uint64_t>* yin[2] = {&y0, &y1};
  std::vector<uint64_t>* zout[2] = {&z0, &z1};
  RunPair(
      [&](Transport* tp) {
        AndBatch(*tp, W, *mats[0], 0, kPoolA2b, {&(*xin[0])[0]},
                 {&(*yin[0])[0]}, {&(*zout[0])[0]}, kPhSearch);
      },
      [&](Transport* tp) {
        AndBatch(*tp, W, *mats[1], 1, kPoolA2b, {&(*xin[1])[0]},
                 {&(*yin[1])[0]}, {&(*zout[1])[0]}, kPhSearch);
      });
  bool ok = true;
  for (size_t w = 0; w < W; w++) {
    uint64_t xv = x0[w] ^ x1[w];
    uint64_t yv = y0[w] ^ y1[w];
    if ((z0[w] ^ z1[w]) != (xv & yv)) ok = false;
  }
  CHECK(ok);
  printf("and batch: %s\n", ok ? "ok" : "FAIL");
}

void TestA2B() {
  Params par = g_ctx.par;
  size_t N = par.N, W = par.words();
  std::mt19937_64 rng(4242);
  bool ok = true;
  for (int trial = 0; trial < 5; trial++) {
    std::vector<uint64_t> u(N), sh0(N), sh1(N);
    for (size_t j = 0; j < N; j++) {
      if (trial == 0 && j == 0) u[j] = 0;
      else if (trial == 0 && j == 1) u[j] = (1ull << 34) - 1;
      else if (trial == 0 && j == 2) u[j] = 1;
      else u[j] = rng() & ((1ull << 34) - 1);
      sh0[j] = rng();
      sh1[j] = u[j] - sh0[j];
    }
    // Fresh material per trial: one A2B consumes all 195 triples.
    PairMat pm(par, (uint32_t)(100 + trial));
    std::vector<std::vector<uint64_t>> kb0, kb1;
    std::vector<uint64_t>* dsh[2] = {&sh0, &sh1};
    QueryMaterial* mats[2] = {&pm.m0, &pm.m1};
    RunPair(
        [&](Transport* tp) { A2B(*tp, *mats[0], 0, *dsh[0], &kb0); },
        [&](Transport* tp) { A2B(*tp, *mats[1], 1, *dsh[1], &kb1); });
    for (int i = 0; i < kScoreBits; i++)
      for (size_t w = 0; w < W; w++) {
        uint64_t got = kb0[i][w] ^ kb1[i][w];
        uint64_t want = 0;
        for (int b = 0; b < 64; b++) {
          size_t j = w * 64 + b;
          if (j < N) want |= ((u[j] >> i) & 1ull) << b;
        }
        if (got != want && ok) {
          printf("a2b first mismatch: trial %d bit %d word %zu got %llu "
                 "want %llu\n",
                 trial, i, w, (unsigned long long)got,
                 (unsigned long long)want);
          ok = false;
        }
      }
  }
  CHECK(ok);
  printf("a2b: %s\n", ok ? "ok" : "FAIL");
}

void TestB2a() {
  Params par = g_ctx.par;
  size_t N = par.N;
  std::mt19937_64 rng(999);
  PairMat pm(par, 200);
  bool ok = true;
  for (int trial = 0; trial < 5; trial++) {
    std::vector<uint64_t> ge0(par.words()), ge1(par.words());
    std::vector<uint32_t> gea0(N), gea1(N);
    uint32_t want = 0;
    for (size_t w = 0; w < par.words(); w++) {
      ge0[w] = rng();
      ge1[w] = rng();
      uint64_t v = ge0[w] ^ ge1[w];
      for (int b = 0; b < 64; b++) want += (uint32_t)((v >> b) & 1ull);
    }
    uint32_t c0 = 0, c1 = 0;
    RunPair(
        [&](Transport* tp) { c0 = B2aRound(*tp, par, pm.m0, 0, ge0, &gea0); },
        [&](Transport* tp) { c1 = B2aRound(*tp, par, pm.m1, 1, ge1, &gea1); });
    if (c0 + c1 != want) ok = false;
  }
  CHECK(ok);
  printf("b2a: %s\n", ok ? "ok" : "FAIL");
}

void TestDcfGadget() {
  Params par = g_ctx.par;
  std::mt19937_64 rng(31337);
  PairMat pm(par, 201);
  bool ok = true;
  for (int trial = 0; trial < 20; trial++) {
    uint32_t c = (uint32_t)(rng() % (par.N + 1));
    uint8_t b0 = 0, b1 = 0;
    RunPair(
        [&](Transport* tp) { b0 = DcfCompareBit(*tp, pm.m0, 0, c); },
        [&](Transport* tp) { b1 = DcfCompareBit(*tp, pm.m1, 1, c); });
    int want = c >= par.k ? 1 : 0;
    if ((b0 ^ b1) != want) ok = false;
  }
  CHECK(ok);
  printf("dcf gadget: %s (k=%u)\n", ok ? "ok" : "FAIL", par.k);
}

// Regression test for the Round C wrap bug: a single threshold comparison on
// x = c + r_c vs k - 1 + r_c is wrong whenever exactly one of the two sums
// wraps mod 2^32. Forces masks r_c at the wrap boundary and checks
// b = 1{c >= k} through the real DcfCompareBit gadget.
void TestDcfWrapRegression() {
  Params par = g_ctx.par;  // N = 256, k = 13
  const uint32_t k = par.k;
  struct Case {
    uint32_t c, rc;
  };
  std::vector<Case> cases;
  const uint64_t T32 = 1ull << 32;
  for (uint32_t c : {k, k + 1, k + 2, 50u, 100u, 200u, 255u, 256u}) {
    // rc where c + rc wraps but k - 1 + rc does not (old code fails).
    cases.push_back({c, (uint32_t)((T32 - c) % T32)});
    cases.push_back({c, (uint32_t)((T32 - c + 1) % T32)});
    // rc where k - 1 + rc wraps but c + rc does not.
    cases.push_back({c, (uint32_t)((T32 - (k - 1) - 1) % T32)});
    cases.push_back({c, (uint32_t)((T32 - (k - 1)) % T32)});
    // Benign and far-from-boundary masks.
    cases.push_back({c, 0});
    cases.push_back({c, 0x80000000u});
    cases.push_back({c, 123456789u});
  }
  for (uint32_t c : {0u, 1u, k - 1u}) {
    cases.push_back({c, (uint32_t)((T32 - c) % T32)});
    cases.push_back({c, (uint32_t)((T32 - (k - 1)) % T32)});
    cases.push_back({c, 7u});
  }
  MaterialCounts mc = MaterialCounts::For(par);
  if (cases.size() > mc.n_dcf) cases.resize(mc.n_dcf);
  while (cases.size() < mc.n_dcf) cases.push_back({k, 42});
  std::vector<uint8_t> buf[2];
  MatWriter w[2] = {MatWriter(par, mc), MatWriter(par, mc)};
  for (int p = 0; p < 2; p++) {
    w[p].Begin(&buf[p]);
    w[p].SetPrgState(g_ctx.meta.prg_state);
  }
  std::mt19937_64 rng(777);
  for (const Case& cs : cases) {
    DcfView dv[2] = {w[0].NewDcf(), w[1].NewDcf()};
    GenDcfEntryForTest(dv, cs.rc, k, rng);
  }
  QueryMaterial mats[2];
  mats[0].Load(buf[0].data(), buf[0].size());
  mats[1].Load(buf[1].data(), buf[1].size());
  int fails = 0, total = 0;
  for (const Case& cs : cases) {
    uint8_t b0 = 0, b1 = 0;
    RunPair(
        [&](Transport* tp) { b0 = DcfCompareBit(*tp, mats[0], 0, cs.c); },
        [&](Transport* tp) { b1 = DcfCompareBit(*tp, mats[1], 1, cs.c); });
    int want = cs.c >= k ? 1 : 0;
    total++;
    if ((b0 ^ b1) != want) {
      if (fails < 5)
        printf("wrap regression FAIL: c=%u k=%u rc=%u got %d want %d\n",
               cs.c, k, cs.rc, (int)(b0 ^ b1), want);
      fails++;
    }
  }
  CHECK(fails == 0);
  printf("dcf wrap regression: %d/%d cases failed -> %s\n", fails, total,
         fails == 0 ? "ok" : "FAIL");
}

// One full search iteration at a score-bit position with public key bits:
// verifies eq/gt updates and the threshold bit against plaintext keys.
void TestOneIteration() {
  Params par = g_ctx.par;
  size_t N = par.N, W = par.words();
  PairMat pm(par, 202);
  const int i = 20;
  std::mt19937_64 rng(2024);
  std::vector<uint64_t> key(N);
  // Keys with bits above i all zero: with an empty prefix this makes
  // ge_j = bit_i(key_j) = 1{key_j >= 2^i} and b = bit i of the k-th key.
  for (size_t j = 0; j < N; j++)
    key[j] = ((rng() & ((1ull << (i + 1)) - 1)) << par.tau()) | j;
  std::vector<uint64_t> sorted = key;
  std::sort(sorted.begin(), sorted.end(), std::greater<uint64_t>());
  uint64_t kth = sorted[par.k - 1];
  // With an empty prefix (eq starts all-ones), T_i = 2^i, so
  // b = 1{k-th largest key >= 2^i}.
  int b_want = kth >= (1ull << i) ? 1 : 0;
  std::vector<uint64_t> eq0(W, ~0ull), eq1(W, 0), gt0(W, 0), gt1(W, 0);
  std::vector<uint64_t> bit0(W, 0), bit1(W, 0);
  for (size_t j = 0; j < N; j++)
    if ((key[j] >> i) & 1ull) bit0[j >> 6] |= 1ull << (j & 63);
  uint8_t bshare[2] = {0, 0};
  std::vector<uint64_t> eq_open, gt_open;
  QueryMaterial* mats[2] = {&pm.m0, &pm.m1};
  std::vector<uint64_t>* eqp[2] = {&eq0, &eq1};
  std::vector<uint64_t>* gtp[2] = {&gt0, &gt1};
  std::vector<uint64_t>* bitp[2] = {&bit0, &bit1};
  RunPair(
      [&](Transport* tp) {
        int p = 0;
        std::vector<uint64_t> y(W), ge(W), z1(W), z2(W);
        std::vector<uint32_t> gea(N);
        std::vector<const uint64_t*> xs{eqp[p]->data()},
            ys{bitp[p]->data()};
        std::vector<uint64_t*> outs{y.data()};
        AndBatch(*tp, W, *mats[p], p, kPoolSearch, xs, ys, outs, kPhSearch);
        for (size_t w = 0; w < W; w++) ge[w] = (*gtp[p])[w] ^ y[w];
        uint32_t c = B2aRound(*tp, par, *mats[p], p, ge, &gea);
        uint8_t b = DcfCompareBit(*tp, *mats[p], p, c);
        bshare[p] = b;
        RoundD(*tp, par, *mats[p], p, b, *eqp[p], y, &z1, &z2);
        for (size_t w = 0; w < W; w++) {
          (*eqp[p])[w] ^= y[w] ^ z1[w];
          (*gtp[p])[w] ^= y[w] ^ z2[w];
        }
        eq_open = OpenMine(tp, *eqp[p]);
        gt_open = OpenMine(tp, *gtp[p]);
      },
      [&](Transport* tp) {
        int p = 1;
        std::vector<uint64_t> y(W), ge(W), z1(W), z2(W);
        std::vector<uint32_t> gea(N);
        std::vector<const uint64_t*> xs{eqp[p]->data()},
            ys{bitp[p]->data()};
        std::vector<uint64_t*> outs{y.data()};
        AndBatch(*tp, W, *mats[p], p, kPoolSearch, xs, ys, outs, kPhSearch);
        for (size_t w = 0; w < W; w++) ge[w] = (*gtp[p])[w] ^ y[w];
        uint32_t c = B2aRound(*tp, par, *mats[p], p, ge, &gea);
        uint8_t b = DcfCompareBit(*tp, *mats[p], p, c);
        bshare[p] = b;
        RoundD(*tp, par, *mats[p], p, b, *eqp[p], y, &z1, &z2);
        for (size_t w = 0; w < W; w++) {
          (*eqp[p])[w] ^= y[w] ^ z1[w];
          (*gtp[p])[w] ^= y[w] ^ z2[w];
        }
        OpenMine(tp, *eqp[p]);
        OpenMine(tp, *gtp[p]);
      });
  bool ok = (bshare[0] ^ bshare[1]) == b_want;
  for (size_t j = 0; j < N && ok; j++) {
    int eqv = (int)((eq_open[j >> 6] >> (j & 63)) & 1ull);
    int gtv = (int)((gt_open[j >> 6] >> (j & 63)) & 1ull);
    int biti = (int)((key[j] >> i) & 1ull);
    int want_eq = biti == b_want ? 1 : 0;
    int want_gt = b_want == 0 ? biti : 0;
    if (eqv != want_eq || gtv != want_gt) ok = false;
  }
  CHECK(ok);
  printf("one iteration: %s (b=%d expected %d)\n", ok ? "ok" : "FAIL",
         (int)(bshare[0] ^ bshare[1]), b_want);
}

// Full in-process e2e run of RunQuery; verifies sel and optionally d.
bool RunE2e(uint32_t N, uint32_t k, int mode, uint32_t qid,
            const uint8_t pseed[16], const std::string& setup_dir,
            const SetupMeta& meta, std::vector<uint64_t>* d_open) {
  Params par;
  par.N = N;
  par.k = k;
  par.m = meta.par.m;
  par.mode = mode;
  std::vector<uint8_t> b0, b1;
  DealerQueryPair(meta, par, pseed, qid, &b0, &b1);
  QueryMaterial mats[2];
  mats[0].Load(b0.data(), b0.size());
  mats[1].Load(b1.data(), b1.size());

  std::vector<uint64_t> p(meta.par.m), p0(meta.par.m), p1(meta.par.m);
  GenQueryFixed(pseed, meta.par.m, p.data());
  PrfStream(pseed).Bytes((uint64_t)meta.par.m * 8, (uint64_t)meta.par.m * 8,
                         (uint8_t*)p0.data());
  for (uint32_t t = 0; t < meta.par.m; t++) p1[t] = p[t] - p0[t];

  const uint64_t* X = MapX(setup_dir, (size_t)N * meta.par.m * 8);
  std::vector<uint8_t> want = PlainTopK(X, p.data(), N, meta.par.m, k);

  std::vector<uint8_t> sel[2];
  std::vector<uint64_t> dbg[2];
  std::vector<uint8_t> dbg_b[2];
  dbg[0].resize(N);
  dbg[1].resize(N);
  RunPair(
      [&](Transport* tp) {
        Server s(0, par, setup_dir, 4);
        s.SetPeer(tp);
        std::vector<uint8_t> out;
        s.RunQuery(p0.data(), mats[0], true, &out, dbg[0].data(), &dbg_b[0]);
        sel[0] = std::move(out);
      },
      [&](Transport* tp) {
        Server s(1, par, setup_dir, 4);
        s.SetPeer(tp);
        std::vector<uint8_t> out;
        s.RunQuery(p1.data(), mats[1], true, &out, dbg[1].data(), &dbg_b[1]);
        sel[1] = std::move(out);
      });
  // Check the b sequence against the k-th largest key's bits.
  if (dbg_b[0].size() == dbg_b[1].size() && !dbg_b[0].empty()) {
    std::vector<uint64_t> keys(N);
    for (uint32_t j = 0; j < N; j++) {
      int64_t dsum = 0;
      for (uint32_t t = 0; t < meta.par.m; t++)
        dsum += (int64_t)(X[(size_t)j * meta.par.m + t] * p[t]);
      uint64_t u = (uint64_t)(dsum + (int64_t)kScoreOffset);
      keys[j] = (u << CeilLog2(N)) | j;
    }
    std::sort(keys.begin(), keys.end(), std::greater<uint64_t>());
    uint64_t K = keys[k - 1];
    int l = par.l();
    for (size_t idx = 0; idx < dbg_b[0].size(); idx++) {
      int bitpos = l - 1 - (int)idx;
      int kb = (int)((K >> bitpos) & 1ull);
      int got = (int)(dbg_b[0][idx] ^ dbg_b[1][idx]);
      if (got != kb) {
        printf("b-sequence divergence at iteration %zu (bit %d): got %d "
               "want %d (K=%llu)\n",
               idx, bitpos, got, kb, (unsigned long long)K);
        break;
      }
    }
  }
  if (d_open != nullptr) {
    d_open->resize(N);
    for (size_t j = 0; j < N; j++) (*d_open)[j] = dbg[0][j] + dbg[1][j];
  }
  bool ok = sel[0] == sel[1];
  if (!ok) {
    printf("e2e: parties disagree on sel\n");
    munmap((void*)X, (size_t)N * meta.par.m * 8);
    return false;
  }
  for (size_t j = 0; j < N; j++)
    if (sel[0][j] != want[j]) {
      printf("e2e mismatch: N=%u k=%u mode=%d first doc %zu sel %u want %u\n",
             N, k, mode, j, sel[0][j], want[j]);
      munmap((void*)X, (size_t)N * meta.par.m * 8);
      return false;
    }
  munmap((void*)X, (size_t)N * meta.par.m * 8);
  return true;
}

void TestFullSearch() {
  uint8_t seed[16] = {9, 8, 7, 6, 5, 4, 3, 2};
  std::vector<uint64_t> d;
  bool ok = RunE2e(g_ctx.par.N, g_ctx.par.k, 0, 10, seed, g_tmpdir,
                   g_ctx.meta, &d);
  const uint64_t* X = MapX(g_tmpdir, (size_t)g_ctx.par.N * g_ctx.par.m * 8);
  std::vector<uint64_t> p(g_ctx.par.m);
  GenQueryFixed(seed, g_ctx.par.m, p.data());
  bool dok = true;
  for (uint32_t j = 0; j < g_ctx.par.N; j++) {
    uint64_t acc = 0;
    for (uint32_t t = 0; t < g_ctx.par.m; t++)
      acc += X[(size_t)j * g_ctx.par.m + t] * p[t];
    if (acc != d[j]) {
      dok = false;
      break;
    }
  }
  munmap((void*)X, (size_t)g_ctx.par.N * g_ctx.par.m * 8);
  CHECK(ok);
  CHECK(dok);
  printf("full search (mode 0, N=%u k=%u): sel %s, dot %s\n", g_ctx.par.N,
         g_ctx.par.k, ok ? "ok" : "FAIL", dok ? "ok" : "FAIL");
  ok = RunE2e(g_ctx.par.N, 37, 1, 11, seed, g_tmpdir, g_ctx.meta, nullptr);
  CHECK(ok);
  printf("full search (mode 1, N=%u k=37): %s\n", g_ctx.par.N,
         ok ? "ok" : "FAIL");
}

void TestKEdges() {
  uint8_t seed[16];
  OsRandom(seed, 16);
  uint32_t N = g_ctx.par.N;
  for (uint32_t k : {1u, N / 2, N - 1, N}) {
    bool ok = RunE2e(N, k, 0, 20 + k, seed, g_tmpdir, g_ctx.meta, nullptr);
    CHECK(ok);
    printf("k edge k=%u: %s\n", k, ok ? "ok" : "FAIL");
  }
}

void TestE2EN16k() {
  // Stage-1 gate: full e2e at N = 2^14 through the real Server path.
  std::string dir = g_tmpdir + "/n16k";
  mkdir(dir.c_str(), 0755);
  uint8_t seed[16] = {0x11, 0x22, 0x33, 0x44};
  DealerSetup(dir, 1u << 14, kEmbdim, 0, seed);
  SetupMeta meta = LoadSetupMeta(dir);
  uint8_t qseed[16];
  OsRandom(qseed, 16);
  bool ok = true;
  for (int q = 0; q < 3; q++) {
    uint8_t s[16];
    PrfStream::DeriveKey(qseed, (uint32_t)q, s);
    ok = RunE2e(1u << 14, 16, 0, (uint32_t)q, s, dir, meta, nullptr) && ok;
    ok = RunE2e(1u << 14, 16, 1, 100 + (uint32_t)q, s, dir, meta, nullptr) && ok;
  }
  CHECK(ok);
  printf("e2e N=2^14 (modes 0 and 1): %s\n", ok ? "ok" : "FAIL");
}

}  // namespace

int main(int argc, char** argv) {
  omp_set_num_threads(4);
  char tmpl[] = "/tmp/p2rag-spike-test-XXXXXX";
  g_tmpdir = mkdtemp(tmpl);
  printf("test tmpdir %s\n", g_tmpdir.c_str());
  uint8_t seed[16] = {1, 2, 3, 4, 5, 6, 7, 8};
  uint32_t N = 256;
  DealerSetup(g_tmpdir, N, kEmbdim, 0, seed);
  g_ctx.meta = LoadSetupMeta(g_tmpdir);
  g_ctx.par.N = N;
  g_ctx.par.k = 13;
  g_ctx.par.m = kEmbdim;

  TestAdderPlan();
  TestDcfWrap();
  TestAndBatch();
  TestA2B();
  TestB2a();
  TestDcfGadget();
  TestDcfWrapRegression();
  TestOneIteration();
  TestFullSearch();
  TestKEdges();
  TestE2EN16k();

  printf("%s: %d failures\n", g_failures == 0 ? "ALL OK" : "FAILURES",
         g_failures);
  return g_failures == 0 ? 0 : 1;
}
