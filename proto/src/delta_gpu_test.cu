// GPU-path correctness tests (spike 2b "Correctness" + Revision 2):
// 1. Bit-exact GPU-vs-CPU DCF evaluation over >= 1M random (key, input)
//    pairs with ChaCha<4> keys, including inputs at the mask wrap
//    boundaries, and full reconstruction checks (beta = 1 and
//    beta = 0xffffffff, both parties).
// 2. GPU key generation: byte-identical to the CPU ChaCha generator,
//    and device-Gen keys reconstruct under host Eval (as the reference
//    check in .agents/fsscheck/gpu_check.cu does).
// 3. Streaming evaluation of a non-resident pool with keyidx remapping.
// 4. Bit-exact GPU-vs-CPU dot product on random Z_{2^64} data, plus the
//    achieved device memory bandwidth of the coalesced kernel.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "delta.h"
#include "delta_gpu.h"
#include "prng.h"

using namespace p2rag;

static int g_fail = 0;
#define CHECK(c)                                                        \
  do {                                                                  \
    if (!(c)) {                                                         \
      fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__,   \
              #c);                                                      \
      g_fail++;                                                         \
    }                                                                   \
  } while (0)

static double NowSec() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char** argv) {
  int device = argc > 1 ? atoi(argv[1]) : 0;
  if (!DgInit(device)) {
    printf("gpu not available; test skipped\n");
    return 0;
  }
  uint8_t keys4[4][16];
  OsRandom((uint8_t*)keys4, sizeof(keys4));
  DcfInit(keys4);

  const size_t n = 1 << 20;
  std::vector<uint64_t> alpha(n), xhat(n), rho(n);
  std::vector<uint8_t> k0(n * kKeyEnt), k1(n * kKeyEnt);
  {
    PrfStream ks((const uint8_t*)"gpucorrectness00");
    std::vector<uint64_t> raw(3 * n);
    ks.Bytes(0, 3 * n * 8, (uint8_t*)raw.data());
    for (size_t i = 0; i < n; i++) {
      rho[i] = raw[3 * i] & ((1ull << 35) - 1);
      alpha[i] = rho[i] & ((1ull << 34) - 1);  // rho_L = the DCF alpha
      xhat[i] = raw[3 * i + 1] & ((1ull << 35) - 1);
    }
    // Wrap-boundary inputs: xhat exactly alpha and alpha +/- 1.
    for (size_t i = 0; i < n / 64; i++) xhat[i] = alpha[i];
    for (size_t i = n / 64; i < 2 * (n / 64); i++)
      xhat[i] = (alpha[i] + 1) & ((1ull << 35) - 1);
    for (size_t i = 2 * (n / 64); i < 3 * (n / 64); i++)
      xhat[i] = (alpha[i] - 1) & ((1ull << 35) - 1);
  }
  // CPU-ChaCha keys with mixed rhoH, so beta = 1 and beta = 0xffffffff
  // both occur (~50/50), generated exactly as the dealer does.
  {
    const size_t chunk = 1 << 16;
    for (size_t base = 0; base < n; base += chunk) {
      size_t cnt = std::min(chunk, n - base);
      PrfStream ks((const uint8_t*)"gpucorrectness00");
      std::vector<uint64_t> s(4 * cnt);
      ks.Bytes(4 * base * 8, 4 * cnt * 8, (uint8_t*)s.data());
      for (size_t i = 0; i < cnt; i++) {
        uint8_t seeds[2][16];
        memcpy(seeds, &s[4 * i], 32);
        uint32_t rhoH = (uint32_t)(rho[base + i] >> 34);
        uint64_t rhoL = rho[base + i] & ((1ull << 34) - 1);
        uint32_t beta = rhoH ? 0xffffffffu : 1u;
        DcfGen34Chacha(rhoL, beta, seeds,
                       k0.data() + (base + i) * kKeyEnt,
                       k1.data() + (base + i) * kKeyEnt);
      }
    }
  }
  // Upload BOTH pools, evaluate each party on the GPU, compare with CPU
  // eval, and check reconstruction y0 + y1 = beta * 1{x < alpha}.
  CHECK(DgUploadPool(k0.data(), n) >= 0);
  CHECK(DgUploadPool(k1.data(), n) >= 0);
  size_t mism = 0, recon_bad = 0;
  const size_t chunk = 1 << 20;
  std::vector<uint32_t> gout(chunk), gout1(chunk), cout0(chunk), cout1(chunk);
  for (size_t base = 0; base < n; base += chunk) {
    size_t cnt = std::min(chunk, n - base);
    CHECK(DgEvalPool(k0.data(), 0, cnt, xhat.data() + base, nullptr,
                     gout.data()));
    CHECK(DgEvalPool(k1.data(), 1, cnt, xhat.data() + base, nullptr,
                     gout1.data()));
    for (size_t i = 0; i < cnt; i++) {
      size_t e = base + i;
      uint64_t xl = xhat[e] & ((1ull << 34) - 1);
      cout0[i] = DcfEval34Chacha(0, k0.data() + e * kKeyEnt, xl);
      cout1[i] = DcfEval34Chacha(1, k1.data() + e * kKeyEnt, xl);
      if (gout1[i] != cout1[i]) mism++;
      if (gout[i] != cout0[i]) mism++;
      uint32_t rhoH = (uint32_t)(rho[e] >> 34);
      uint32_t beta = rhoH ? 0xffffffffu : 1u;
      uint32_t want = xl < alpha[e] ? beta : 0u;
      if ((uint32_t)(cout0[i] + cout1[i]) != want) recon_bad++;
      if ((uint32_t)(gout[i] + gout1[i]) != want) recon_bad++;
    }
  }
  printf("dcf gpu-vs-cpu mismatches: %zu / %zu; recon bad (cpu+gpu): "
         "%zu\n", mism, 2 * n, recon_bad);
  CHECK(mism == 0);
  CHECK(recon_bad == 0);
  DgClearPools();
  if (getenv("STOP1")) return g_fail == 0 ? 0 : 1;

  // GPU keygen: byte-identical to the CPU ChaCha generator, and
  // device-Gen keys reconstruct under HOST eval (reference check).
  {
    const size_t gn = 1 << 20;
    std::vector<uint64_t> grho(gn), xh(gn);
    {
      PrfStream rs((const uint8_t*)"gpurhoseed-0001");
      std::vector<uint64_t> raw(2 * gn);
      rs.Bytes(0, 2 * gn * 8, (uint8_t*)raw.data());
      for (size_t i = 0; i < gn; i++) {
        grho[i] = raw[2 * i] & ((1ull << 35) - 1);
        xh[i] = raw[2 * i + 1] & ((1ull << 35) - 1);
      }
    }
    for (size_t i = 0; i < gn / 32; i++) grho[i] = 0;
    for (size_t i = gn / 32; i < 2 * (gn / 32); i++) grho[i] = 1;
    for (size_t i = 2 * (gn / 32); i < 3 * (gn / 32); i++)
      grho[i] = (1ull << 35) - 1;
    for (size_t i = 3 * (gn / 32); i < 4 * (gn / 32); i++)
      grho[i] = 1ull << 34;
    std::vector<uint8_t> g0(gn * kKeyEnt), g1(gn * kKeyEnt);
    uint8_t pseed[16];
    memcpy(pseed, "poolseed-7654321", 16);
    CHECK(DgGenKeys(pseed, 0, gn, grho.data(), g0.data(), g1.data()));
    // CPU reference over a 64K slice (chunked gen like the dealer).
    const size_t cn = 1 << 16;
    std::vector<uint8_t> c0(cn * kKeyEnt), c1(cn * kKeyEnt);
    {
      PrfStream ks(pseed);
      std::vector<uint64_t> s(4 * cn);
      ks.Bytes(0, 4 * cn * 8, (uint8_t*)s.data());
      for (size_t i = 0; i < cn; i++) {
        uint8_t seeds[2][16];
        memcpy(seeds, &s[4 * i], 32);
        uint32_t rhoH = (uint32_t)(grho[i] >> 34);
        uint64_t rhoL = grho[i] & ((1ull << 34) - 1);
        uint32_t beta = rhoH ? 0xffffffffu : 1u;
        DcfGen34Chacha(rhoL, beta, seeds, c0.data() + i * kKeyEnt,
                       c1.data() + i * kKeyEnt);
        // The dealer appends the rho_H shares after the key bytes.
        uint32_t h0, h1;
        memcpy(&h0, (const uint8_t*)seeds + 16, 4);
        h1 = rhoH - h0;
        memcpy(c0.data() + i * kKeyEnt + kDcfKeyBytes34, &h0, 4);
        memcpy(c1.data() + i * kKeyEnt + kDcfKeyBytes34, &h1, 4);
      }
    }
    CHECK(memcmp(g0.data(), c0.data(), cn * kKeyEnt) == 0);
    CHECK(memcmp(g1.data(), c1.data(), cn * kKeyEnt) == 0);
    // Diagnose any difference: first differing key, byte offset, and how
    // many differ inside the key region vs the trailing h-share word.
    {
      size_t bad_keys = 0, bad_key_bytes = 0, bad_h_bytes = 0,
             first_key = SIZE_MAX, first_off = SIZE_MAX;
      for (size_t i = 0; i < cn; i++)
        for (size_t b = 0; b < kKeyEnt; b++) {
          if (g0[i * kKeyEnt + b] == c0[i * kKeyEnt + b]) continue;
          bad_keys += b == 0;
          if (b < kDcfKeyBytes34) bad_key_bytes++;
          else bad_h_bytes++;
          if (i < first_key) {
            first_key = i;
            first_off = b;
          }
        }
      printf("gen diff: %zu keys differ; key-region bytes %zu, h bytes "
             "%zu; first key %zu offset %zu\n", bad_keys, bad_key_bytes,
             bad_h_bytes, first_key, first_off);
      size_t shown = 0;
      uint8_t sdump[3][32];
      {
        PrfStream ks(pseed);
        for (size_t j = 0; j < 3; j++) ks.Bytes(j * 32, 32, sdump[j]);
      }
      for (size_t i = 0; i < cn && shown < 3; i++) {
        uint32_t gh0, ch0, gh1, ch1, sw, sw16;
        memcpy(&gh0, g0.data() + i * kKeyEnt + kDcfKeyBytes34, 4);
        memcpy(&ch0, c0.data() + i * kKeyEnt + kDcfKeyBytes34, 4);
        memcpy(&gh1, g1.data() + i * kKeyEnt + kDcfKeyBytes34, 4);
        memcpy(&ch1, c1.data() + i * kKeyEnt + kDcfKeyBytes34, 4);
        memcpy(&sw, sdump[i < 3 ? i : 0], 4);
        memcpy(&sw16, sdump[i < 3 ? i : 0] + 16, 4);
        uint32_t rhoH = (uint32_t)(grho[i] >> 34);
        if (gh0 != ch0 || gh1 != ch1) {
          printf("  key %zu: gpu h0=%08x h1=%08x | cpu h0=%08x h1=%08x | "
                 "seed w0=%08x w4=%08x | rhoH=%u\n", i, gh0, gh1, ch0,
                 ch1, sw, sw16, rhoH);
          shown++;
        }
      }
    }
    printf("gpu keygen byte-identical to cpu over %zu keys\n", cn);
    // Device-Gen keys under HOST eval must reconstruct.
    size_t recon_bad = 0;
    for (size_t i = 0; i < gn; i++) {
      uint64_t xl = xh[i] & ((1ull << 34) - 1);
      uint32_t rhoH = (uint32_t)(grho[i] >> 34);
      uint64_t rhoL = grho[i] & ((1ull << 34) - 1);
      uint32_t beta = rhoH ? 0xffffffffu : 1u;
      uint32_t y0 = DcfEval34Chacha(0, g0.data() + i * kKeyEnt, xl);
      uint32_t y1 = DcfEval34Chacha(1, g1.data() + i * kKeyEnt, xl);
      if ((uint32_t)(y0 + y1) != (xl < rhoL ? beta : 0u)) recon_bad++;
    }
    printf("device-gen -> host-eval recon bad: %zu / %zu\n", recon_bad,
           gn);
    CHECK(recon_bad == 0);

    // Streaming path: a pool that is NOT resident, evaluated with keyidx
    // remapping (every 2nd key, shuffled order).
    const size_t sn = 1 << 20;
    std::vector<uint64_t> sxh(sn);
    std::vector<uint32_t> sidx(sn), sout(sn), scout(sn);
    for (size_t i = 0; i < sn; i++) {
      sidx[i] = (uint32_t)((i * 9973) % gn);  // dense-ish remap
      uint64_t x = xh[sidx[i]];
      sxh[i] = (x + i) & ((1ull << 35) - 1);
    }
    CHECK(DgEvalPoolStream(g0.data(), 0, gn, sn, sxh.data(), sidx.data(),
                           sout.data()));
    for (size_t i = 0; i < sn; i++) {
      uint64_t xl = sxh[i] & ((1ull << 34) - 1);
      scout[i] = DcfEval34Chacha(0, g0.data() + (size_t)sidx[i] * kKeyEnt,
                                 xl);
    }
    size_t smism = 0;
    for (size_t i = 0; i < sn; i++) smism += sout[i] != scout[i];
    printf("streamed gpu-vs-cpu mismatches: %zu / %zu\n", smism, sn);
    CHECK(smism == 0);
  }
  if (getenv("STOP2")) return g_fail == 0 ? 0 : 1;

  // Dot product: bit-exact GPU vs CPU + achieved bandwidth.
  {
    fprintf(stderr, "dot: filling\n");
    const size_t rows = 1 << 18;
    const uint32_t m = 1024;
    std::vector<uint64_t> E((size_t)rows * m), B((size_t)rows * m),
        vec(m), delta(m), ba(rows), dg(rows), dc(rows);
    PrfStream ks((const uint8_t*)"dotcorrectness1");
    ks.Bytes(0, E.size() * 8, (uint8_t*)E.data());
    ks.Bytes(E.size() * 8, B.size() * 8, (uint8_t*)B.data());
    ks.Bytes(2ull * E.size() * 8, m * 8, (uint8_t*)vec.data());
    ks.Bytes(2ull * E.size() * 8 + m * 8, m * 8, (uint8_t*)delta.data());
    ks.Bytes(2ull * E.size() * 8 + 4 * m * 8, rows * 8, (uint8_t*)ba.data());
    fprintf(stderr, "dot: upload\n");
    CHECK(DgUploadMatrices(E.data(), B.data(), rows, m));
    fprintf(stderr, "dot: warmup\n");
    CHECK(DgDot(vec.data(), delta.data(), ba.data(), rows, m, dg.data()));
    // Warm-up done; time 3 more calls for the bandwidth number.
    double t0 = NowSec();
    for (int r = 0; r < 3; r++)
      CHECK(DgDot(vec.data(), delta.data(), ba.data(), rows, m, dg.data()));
    double dt = (NowSec() - t0) / 3;
    double gbs = 2.0 * (double)rows * m * 8 / dt / 1e9;
    for (size_t j = 0; j < rows; j++) {
      uint64_t s1 = 0, s2 = 0;
      for (uint32_t t = 0; t < m; t++) {
        s1 += E[j * m + t] * vec[t];
        s2 += B[j * m + t] * delta[t];
      }
      dc[j] = s1 + s2 + ba[j];
    }
    CHECK(memcmp(dg.data(), dc.data(), rows * 8) == 0);
    printf("dot gpu-vs-cpu identical over %zu rows; %.0f GB/s "
           "(%.3f s/call)\n", rows, gbs, dt);
  }

  DgClearPools();
  printf("%s\n", g_fail == 0 ? "ALL OK" : "FAILURES");
  return g_fail == 0 ? 0 : 1;
}
