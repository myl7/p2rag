// W3 GPU microbenchmark: fss 1.3.0 batched DCF evaluation, 34-bit input
// domain, group Uint<uint32_t>, PRG ChaCha<4>. Keys generated once
// (CPU Gen with ChaCha) and kept resident in GPU memory; batches of
// 1M/4M/16M (key, input) pairs evaluate in one kernel launch each.
// Also measures H2D/D2H copy times and CPU ChaCha throughput
// (1 and 36 threads) for the same PRG.
//
// Run on cs11369a with CUDA_VISIBLE_DEVICES selecting an idle GPU.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <vector>

#include "common.h"
#include "prng.h"

using namespace p2rag;

// Device-side DCF instantiation comes from the fss headers.
#include <fss/dcf.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/chacha.cuh>

constexpr int kInBits = 34;
using In = uint64_t;
using Group = fss::group::Uint<uint32_t>;
using DcfPrg = fss::prg::ChaCha<4>;
using DcfT = fss::Dcf<kInBits, Group, DcfPrg, In>;

constexpr int kThreads = 256;
constexpr uint64_t kMask34 = (1ull << 34) - 1;

#define CU(x)                                                          \
  do {                                                                 \
    cudaError_t e = (x);                                               \
    if (e != cudaSuccess) {                                            \
      fprintf(stderr, "CUDA error %s at %d: %s\n", #x, __LINE__,      \
              cudaGetErrorString(e));                                  \
      exit(1);                                                         \
    }                                                                  \
  } while (0)

__global__ void DcfEvalKernel(uint32_t* ys, int party,
                              const DcfT::Key* keys, const In* xs,
                              long long n) {
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  DcfPrg prg(0x12345678, 0x9abcdef0);
  DcfT dcf{prg};
  ys[tid] = (uint32_t)dcf.Eval(party != 0, keys[tid], xs[tid]).x;
}

__global__ void DcfGenKernel(DcfT::Key* k0s, DcfT::Key* k1s,
                             const int4* seeds, const In* alphas,
                             const uint32_t* betas, long long n) {
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  DcfPrg prg(0x12345678, 0x9abcdef0);
  DcfT dcf{prg};
  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  int4 beta = {(int)betas[tid], 0, 0, 0};
  dcf.Gen(k0s[tid], k1s[tid], cuda::std::span<const int4, 2>(s, 2),
          alphas[tid], beta);
}

static double Secs(std::chrono::steady_clock::time_point a,
                  std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

int main(int argc, char** argv) {
  long long nkeys = 1024;  // distinct keys generated then tiled
  if (argc > 1) nkeys = atoll(argv[1]);
  printf("kind,batch,metric,value\n");

  // Host key material: generate keys with CPU ChaCha Gen (the same PRG
  // the GPU eval uses, so keys are device-compatible).
  std::vector<DcfT::Key> h_k0(nkeys), h_k1(nkeys);
  {
    DcfPrg prg(0x12345678, 0x9abcdef0);
    DcfT dcf{prg};
    uint8_t seed[16] = {1};
    std::vector<uint64_t> alpha(nkeys);
    for (long long i = 0; i < nkeys; i++) {
      PrfStream ks(seed);
      uint8_t sb[32];
      ks.Bytes(i * 32, 32, sb);
      int4 s0 = *(int4*)sb;
      int4 s1 = *(int4*)(sb + 16);
      int4 ss[2] = {s0, s1};
      alpha[i] = (uint64_t)i * 0x9e3779b97f4a7c15ull & kMask34;
      uint32_t beta = i & 1 ? 0xffffffffu : 1u;
      int4 b4 = {(int)beta, 0, 0, 0};
      dcf.Gen(h_k0[i], h_k1[i], cuda::std::span<const int4, 2>(ss, 2),
               alpha[i], b4);
    }
  }

  // Device buffers.
  DcfT::Key* d_k0;
  In* d_xs;
  uint32_t* d_ys;
  CU(cudaMalloc(&d_k0, sizeof(DcfT::Key) * nkeys));
  CU(cudaMalloc(&d_xs, sizeof(In) * nkeys));
  CU(cudaMalloc(&d_ys, sizeof(uint32_t) * nkeys));

  auto t0 = std::chrono::steady_clock::now();
  CU(cudaMemcpy(d_k0, h_k0.data(), sizeof(DcfT::Key) * nkeys,
                cudaMemcpyHostToDevice));
  auto t1 = std::chrono::steady_clock::now();
  printf("h2d,keys %lld,MB/s,%.0f (%zu MB in %.3f s)\n", nkeys,
         (double)(nkeys * sizeof(DcfT::Key)) / 1e6 / Secs(t0, t1),
         nkeys * sizeof(DcfT::Key), Secs(t0, t1));

  std::vector<In> h_xs(nkeys);
  for (long long i = 0; i < nkeys; i++)
    h_xs[i] = (uint64_t)i * 0x2545f4914f6cdd1dull & kMask34;
  t0 = std::chrono::steady_clock::now();
  CU(cudaMemcpy(d_xs, h_xs.data(), sizeof(In) * nkeys,
                cudaMemcpyHostToDevice));
  t1 = std::chrono::steady_clock::now();
  printf("h2d,inputs %lld,MB/s,%.0f (%lld MB in %.3f s)\n", nkeys,
         (double)(nkeys * 8) / 1e6 / Secs(t0, t1), nkeys * 8 / 1000000,
         Secs(t0, t1));

  // Warm-up launch.
  DcfEvalKernel<<<(unsigned)((nkeys + kThreads - 1) / kThreads),
                  kThreads>>>(d_ys, 0, d_k0, d_xs, nkeys);
  CU(cudaGetLastError());
  CU(cudaDeviceSynchronize());

  for (int rep = 0; rep < 3; rep++) {
    t0 = std::chrono::steady_clock::now();
    DcfEvalKernel<<<(unsigned)((nkeys + kThreads - 1) / kThreads),
                    kThreads>>>(d_ys, 0, d_k0, d_xs, nkeys);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    t1 = std::chrono::steady_clock::now();
    printf("eval,gpu %lld keys,evals_per_s,%.0f (%.3f s)\n", nkeys,
           (double)nkeys / Secs(t0, t1), Secs(t0, t1));
  }

  std::vector<uint32_t> h_ys(nkeys);
  t0 = std::chrono::steady_clock::now();
  CU(cudaMemcpy(h_ys.data(), d_ys, sizeof(uint32_t) * nkeys,
                cudaMemcpyDeviceToHost));
  t1 = std::chrono::steady_clock::now();
  printf("d2h,outputs %lld,MB/s,%.0f (%lld MB in %.3f s)\n", nkeys,
         (double)(nkeys * 4) / 1e6 / Secs(t0, t1), nkeys * 4 / 1000000,
         Secs(t0, t1));

  // CPU ChaCha comparison on the same keys/inputs, 1 and 36 threads.
  for (int nthr : {1, 36}) {
    std::vector<uint32_t> cys(nkeys);
    double best = 1e30;
    for (int rep = 0; rep < 2; rep++) {
      t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nthr)
      {
        DcfPrg prg(0x12345678, 0x9abcdef0);
        DcfT dcf{prg};
#pragma omp for schedule(static)
        for (int64_t i = 0; i < nkeys; i++)
          cys[i] = (uint32_t)dcf.Eval(false, h_k0[i], h_xs[i]).x;
      }
      t1 = std::chrono::steady_clock::now();
      best = std::min(best, Secs(t0, t1));
    }
    printf("eval,cpu-chacha %d thr %lld keys,evals_per_s,%.0f (%.3f s)\n",
           nthr, nkeys, (double)nkeys / best, best);
    // Bit-exact check against the GPU result.
    long long bad = 0;
    for (long long i = 0; i < nkeys; i++)
      if (cys[i] != h_ys[i]) bad++;
    printf("bitexact,cpu-vs-gpu %lld keys,mismatches,%lld\n", nkeys, bad);
  }

  // GPU Gen (dealer-side): can fss generate keys on the device?
  {
    DcfT::Key *d_g0, *d_g1;
    int4* d_seeds;
    In* d_alphas;
    uint32_t* d_betas;
    CU(cudaMalloc(&d_g0, sizeof(DcfT::Key) * nkeys));
    CU(cudaMalloc(&d_g1, sizeof(DcfT::Key) * nkeys));
    CU(cudaMalloc(&d_seeds, sizeof(int4) * 2 * nkeys));
    CU(cudaMalloc(&d_alphas, sizeof(In) * nkeys));
    CU(cudaMalloc(&d_betas, sizeof(uint32_t) * nkeys));
    std::vector<int4> seeds(2 * nkeys);
    std::vector<In> alphas(nkeys);
    std::vector<uint32_t> betas(nkeys);
    for (long long i = 0; i < nkeys; i++) {
      seeds[2 * i] = {0x11111111, 0x22222222, 0x33333333, 0x44444444};
      seeds[2 * i + 1] = {0x55555555, 0x66666666, 0x77777777,
                          (int)0x88888888};
      alphas[i] = (uint64_t)i & kMask34;
      betas[i] = 1;
    }
    CU(cudaMemcpy(d_seeds, seeds.data(), sizeof(int4) * 2 * nkeys,
                  cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_alphas, alphas.data(), sizeof(In) * nkeys,
                  cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_betas, betas.data(), sizeof(uint32_t) * nkeys,
                  cudaMemcpyHostToDevice));
    t0 = std::chrono::steady_clock::now();
    DcfGenKernel<<<(unsigned)((nkeys + kThreads - 1) / kThreads),
                   kThreads>>>(d_g0, d_g1, d_seeds, d_alphas, d_betas,
                              nkeys);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    t1 = std::chrono::steady_clock::now();
    printf("gen,gpu %lld keys,keys_per_s,%.0f (%.3f s)\n", nkeys,
           (double)nkeys / Secs(t0, t1), Secs(t0, t1));
    // Compare GPU-gen vs CPU-gen for a few keys.
    std::vector<DcfT::Key> g0(nkeys);
    CU(cudaMemcpy(g0.data(), d_g0, sizeof(DcfT::Key) * nkeys,
                  cudaMemcpyDeviceToHost));
    {
      DcfPrg prg(0x12345678, 0x9abcdef0);
      DcfT dcf{prg};
      int4 ss[2] = {seeds[0], seeds[1]};
      int4 b4 = {1, 0, 0, 0};
      DcfT::Key c0, c1;
      dcf.Gen(c0, c1, cuda::std::span<const int4, 2>(ss, 2), alphas[0],
              b4);
      printf("gen,cpu-vs-gpu key0,identical,%d\n",
             memcmp(&c0, &g0[0], sizeof(DcfT::Key)) == 0);
    }
    cudaFree(d_g0);
    cudaFree(d_g1);
    cudaFree(d_seeds);
    cudaFree(d_alphas);
    cudaFree(d_betas);
  }

  cudaFree(d_k0);
  cudaFree(d_xs);
  cudaFree(d_ys);
  return 0;
}
