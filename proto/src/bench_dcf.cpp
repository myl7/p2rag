// Microbenchmark for the fss DCF (per the spike spec): Gen and Eval time
// per call at 32 and 35 input bits on 1 thread, and Eval throughput on 36
// threads (run pinned to one socket via numactl).

#include <omp.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "delta.h"

using namespace p2rag;

namespace {

struct Res {
  double ns_per_call;
  size_t calls;
};

Res TimeGen32(uint32_t alpha, int iters) {
  uint8_t seeds[2][16];
  for (auto& row : seeds)
    for (auto& b : row) b = 0x5a;
  std::vector<uint8_t> k0(kDcfKeyBytes32), k1(kDcfKeyBytes32);
  DcfGen32(alpha, seeds, k0.data(), k1.data());  // warmup
  int64_t t0 = NowNs();
  for (int i = 0; i < iters; i++)
    DcfGen32(alpha + (uint32_t)i, seeds, k0.data(), k1.data());
  int64_t t1 = NowNs();
  return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res TimeGen35(uint64_t alpha, int iters) {
  uint8_t seeds[2][16];
  for (auto& row : seeds)
    for (auto& b : row) b = 0x5a;
  std::vector<uint8_t> k0(kDcfKeyBytes35), k1(kDcfKeyBytes35);
  DcfGen35(alpha, seeds, k0.data(), k1.data());
  int64_t t0 = NowNs();
  for (int i = 0; i < iters; i++)
    DcfGen35(alpha + (uint64_t)i, seeds, k0.data(), k1.data());
  int64_t t1 = NowNs();
  return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res TimeEval32(const uint8_t* key, int iters) {
  uint32_t x = 0x12345678u;
  uint32_t acc = DcfEval32(0, key, x);  // warmup
  int64_t t0 = NowNs();
  for (int i = 0; i < iters; i++) {
    x = x * 1664525u + 1013904223u;
    acc ^= DcfEval32(i & 1, key, x);
  }
  int64_t t1 = NowNs();
  if (acc == 0xdeadbeef) printf("x");
  return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res TimeEval35(const uint8_t* key, int iters) {
  uint64_t x = 0x123456789abcdef0ull;
  uint64_t acc = DcfEval35(0, key, x);
  int64_t t0 = NowNs();
  for (int i = 0; i < iters; i++) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    acc ^= DcfEval35(i & 1, key, x);
  }
  int64_t t1 = NowNs();
  if (acc == 0xdeadbeef) printf("x");
  return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res ThroughputEval32(const uint8_t* key, int64_t iters) {
  uint32_t acc = 0;
  int64_t t0 = NowNs();
#pragma omp parallel for reduction(^ : acc)
  for (int64_t i = 0; i < iters; i++) {
    uint32_t x = (uint32_t)i * 1664525u + 1013904223u;
    acc ^= DcfEval32((int)(i & 1), key, x);
  }
  int64_t t1 = NowNs();
  if (acc == 0xdeadbeef) printf("x");
  double s = (double)(t1 - t0) / 1e9;
  return {(double)(t1 - t0) / iters, (size_t)(iters / s)};
}

// Retrieval-regime widths (composite key): Gen/Eval at --bits W.
Res TimeGenW(int bits, uint64_t alpha, int iters) {
  uint8_t seeds[2][16];
  for (auto& row : seeds)
    for (auto& b : row) b = 0x5a;
  std::vector<uint8_t> k0(DcfKeyBytesW(bits)), k1(DcfKeyBytesW(bits));
  DcfGenW(bits, alpha, 1u, seeds, k0.data(), k1.data());
  int64_t t0 = NowNs();
  for (int i = 0; i < iters; i++)
    DcfGenW(bits, alpha + (uint64_t)i, 1u, seeds, k0.data(), k1.data());
  int64_t t1 = NowNs();
  return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res TimeEvalW(int bits, const uint8_t* key, int iters) {
  uint64_t x = 0x123456789abcdef0ull;
  uint32_t acc = DcfEvalW(bits, 0, key, (uint32_t)x);
  int64_t t0 = NowNs();
  for (int i = 0; i < iters; i++) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    acc ^= DcfEvalW(bits, i & 1, key, (uint32_t)(x >> (bits > 32 ? 0 : 0)) &
                                          ((1ull << bits) - 1));
  }
  int64_t t1 = NowNs();
  if (acc == 0xdeadbeef) printf("x");
  return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res ThroughputEvalW(int bits, const uint8_t* key, int64_t iters) {
  uint32_t acc = 0;
  int64_t t0 = NowNs();
#pragma omp parallel for reduction(^ : acc)
  for (int64_t i = 0; i < iters; i++) {
    uint64_t x = (uint64_t)i * 6364136223846793005ull;
    acc ^= DcfEvalW(bits, (int)(i & 1), key, x & ((1ull << bits) - 1));
  }
  int64_t t1 = NowNs();
  if (acc == 0xdeadbeef) printf("x");
  double s = (double)(t1 - t0) / 1e9;
  return {(double)(t1 - t0) / iters, (size_t)(iters / s)};
}

}  // namespace

int main(int argc, char** argv) {
  uint8_t keys[4][16];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) keys[i][j] = (uint8_t)(i * 16 + j);
  DcfInit(keys);
  int threads = (int)ArgInt(argc, argv, "--threads", 36);
  omp_set_num_threads(threads);

  uint8_t seeds[2][16];
  for (auto& row : seeds)
    for (auto& b : row) b = 0xa5;
  uint8_t k32_0[kDcfKeyBytes32], k32_1[kDcfKeyBytes32];
  uint8_t k35_0[kDcfKeyBytes35], k35_1[kDcfKeyBytes35];
  DcfGen32(0x12345678u, seeds, k32_0, k32_1);
  DcfGen35(0x123456789abcdef0ull, seeds, k35_0, k35_1);
  // Sanity before timing.
  uint32_t r = DcfEval32(0, k32_0, 1) + DcfEval32(1, k32_1, 1);
  printf("sanity: 1{1 < 0x12345678} = %u (want 1)\n", r);

  printf("kind,bits,threads,ns_per_call,calls_or_evals_per_s\n");
  Res g32 = TimeGen32(0x01020304u, 2000);
  printf("gen,32,1,%.1f,%zu\n", g32.ns_per_call, g32.calls);
  Res g35 = TimeGen35(0x0102030405060708ull, 2000);
  printf("gen,35,1,%.1f,%zu\n", g35.ns_per_call, g35.calls);
  Res e32 = TimeEval32(k32_0, 200000);
  printf("eval,32,1,%.1f,%zu\n", e32.ns_per_call,
         (size_t)(1e9 / e32.ns_per_call));
  Res e35 = TimeEval35(k35_0, 200000);
  printf("eval,35,1,%.1f,%zu\n", e35.ns_per_call,
         (size_t)(1e9 / e35.ns_per_call));
  Res t32 = ThroughputEval32(k32_0, 20000000);
  printf("eval,32,%d,%.1f,%zu\n", threads, t32.ns_per_call, t32.calls);

  // Composite-key widths: key bytes, Gen/Eval cost, 1 and N threads.
  int bits = (int)ArgInt(argc, argv, "--bits", 0);
  if (bits > 0) {
    uint8_t seeds[2][16];
    for (auto& row : seeds)
      for (auto& b : row) b = 0xa5;
    std::vector<uint8_t> kw0(DcfKeyBytesW(bits)), kw1(DcfKeyBytesW(bits));
    DcfGenW(bits, (1ull << bits) / 3, 1u, seeds, kw0.data(), kw1.data());
    printf("keybytes,%d,0,%zu,%zu\n", bits, DcfKeyBytesW(bits),
           DeltaKeyEnt(bits));
    Res gw = TimeGenW(bits, (1ull << bits) / 5, 2000);
    printf("gen,%d,1,%.1f,%zu\n", bits, gw.ns_per_call, gw.calls);
    Res ew = TimeEvalW(bits, kw0.data(), 200000);
    printf("eval,%d,1,%.1f,%zu\n", bits, ew.ns_per_call,
           (size_t)(1e9 / ew.ns_per_call));
    Res tw = ThroughputEvalW(bits, kw0.data(), 20000000);
    printf("eval,%d,%d,%.1f,%zu\n", bits, threads, tw.ns_per_call, tw.calls);
  }
  return 0;
}
