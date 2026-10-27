// GPU path implementation. See delta_gpu.h. One .cu translation unit so
// the rest of the protocol stays plain C++.

#include "delta_gpu.h"

#include <cuda_runtime.h>
#include <stdio.h>

#include <chrono>
#include <cstring>
#include <mutex>
#include <vector>

#include "delta.h"
#include "prng.h"

#include <fss/dcf.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/chacha.cuh>

namespace p2rag {
namespace {

constexpr int kThreads = 256;
constexpr int kNonce0 = 0x12345678;
constexpr int kNonce1 = (int)0x9abcdef0;

constexpr int kInBits = 34;
using In = uint64_t;
using Group = fss::group::Uint<uint32_t>;
using DcfPrg = fss::prg::ChaCha<4>;
using DcfT = fss::Dcf<kInBits, Group, DcfPrg, In>;

// Raw 34-bit key layout inside a KeyEnt (kDcfKeyBytes34 bytes).
struct RawKey {
  // Must match fss Dcf<34, ...>::Key: Cw cws[35]; int4 s0.
  unsigned char cws[35 * 32];
  int4 s0;
};
static_assert(sizeof(RawKey) == 1136, "key size");

#define CU(x)                                                            \
  do {                                                                   \
    cudaError_t e = (x);                                                 \
    if (e != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA %s at %d: %s\n", #x, __LINE__,               \
              cudaGetErrorString(e));                                    \
      return false;                                                      \
    }                                                                    \
  } while (0)

struct Pool {
  const uint8_t* host_base;
  RawKey* d_keys;
  size_t n;
};

std::vector<Pool> g_pools;
bool g_ready = false;
std::mutex g_mu;
double g_last_upload_s = 0.0;

// Matrices.
uint64_t* g_E = nullptr;
uint64_t* g_B = nullptr;
size_t g_rows = 0;
uint32_t g_m = 0;

__global__ void EvalKernel(uint32_t* out, int party, const RawKey* keys,
                           const uint64_t* xhat, const uint32_t* keyidx,
                           long long n, int use_keyidx) {
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  DcfPrg prg(kNonce0, kNonce1);
  DcfT dcf{prg};
  uint64_t idx = use_keyidx ? keyidx[tid] : (uint64_t)tid;
  uint64_t xh = xhat[tid] & ((1ull << 35) - 1);
  uint64_t xhL = xh & ((1ull << 34) - 1);
  RawKey k = keys[idx];
  out[tid] = (uint32_t)dcf.Eval(party != 0, *(typename DcfT::Key*)&k, xhL)
                      .x;
}

constexpr size_t kEnt = 1140;  // kKeyEnt; fixed name to avoid include
                                // ordering issues in device code

// Keys are written through global-memory scratch, not thread-local
// objects: a Dcf::Key is 1136 B, and two per thread overflow the default
// device stack. This mirrors the reference check's kernel shape.
__global__ void GenKernel(typename DcfT::Key* keys0, typename DcfT::Key* keys1,
                          unsigned char* k0s, unsigned char* k1s,
                          const uint64_t* rho, const int4* seeds,
                          long long n, long long base) {
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  DcfPrg prg(kNonce0, kNonce1);
  DcfT dcf{prg};
  long long abs_i = base + tid;
  // seeds[2*abs_i] and [2*abs_i+1] are the two 16-byte seeds of key
  // abs_i; both loads are naturally 16-byte aligned.
  int4 ss[2] = {seeds[2 * abs_i], seeds[2 * abs_i + 1]};
  uint64_t r = rho[tid] & ((1ull << 35) - 1);
  uint32_t rhoH = (uint32_t)(r >> 34);
  uint64_t rhoL = r & ((1ull << 34) - 1);
  uint32_t beta = rhoH ? 0xffffffffu : 1u;
  int4 b4 = {(int)beta, 0, 0, 0};
  dcf.Gen(keys0[tid], keys1[tid],
          cuda::std::span<const int4, 2>(ss, 2), rhoL, b4);
  memcpy(k0s + (size_t)tid * kEnt, &keys0[tid], kDcfKeyBytes34);
  memcpy(k1s + (size_t)tid * kEnt, &keys1[tid], kDcfKeyBytes34);
  // rhoH shares mirror the CPU generator: h0 from seeds[16..20), h1 =
  // rhoH - h0.
  uint32_t h0 = ((const uint32_t*)seeds)[8 * abs_i + 4];
  uint32_t h1 = rhoH - h0;
  memcpy(k0s + (size_t)tid * kEnt + kDcfKeyBytes34, &h0, 4);
  memcpy(k1s + (size_t)tid * kEnt + kDcfKeyBytes34, &h1, 4);
}

__global__ void DotKernel(uint64_t* d, const uint64_t* E, const uint64_t* B,
                         const uint64_t* vec, const uint64_t* delta,
                         const uint64_t* ba, long long rows, int m) {
  // One warp per row: lanes read consecutive 64-bit words, so every load
  // is coalesced. The Z_{2^64} sum is order-independent, so the warp
  // shuffle reduction stays bit-exact with the CPU loop.
  long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= rows) return;
  const uint64_t* e = E + warp * m;
  const uint64_t* b = B + warp * m;
  uint64_t s1 = 0, s2 = 0;
  for (int t = lane; t < m; t += 32) {
    s1 += e[t] * vec[t];
    s2 += b[t] * delta[t];
  }
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_down_sync(0xffffffffu, s1, off);
    s2 += __shfl_down_sync(0xffffffffu, s2, off);
  }
  if (lane == 0) d[warp] = s1 + s2 + ba[warp];
}

}  // namespace

bool DgInit(int device) {
  std::lock_guard<std::mutex> lk(g_mu);
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) {
    fprintf(stderr, "DgInit: cudaSetDevice(%d): %s\n", device,
            cudaGetErrorString(e));
    return false;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || device >= count)
    return false;
  g_ready = true;
  return true;
}

bool DgReady() { return g_ready; }

// Free-device-memory guard: leaves headroom so two processes can share
// one device (both servers, or servers + dealer) and streaming still has
// room. Returns false when the allocation should not be attempted.
bool FitsInFree(size_t bytes) {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
  // Keep 25% headroom plus 3 GB for streaming chunks and eval buffers.
  size_t budget = free_b / 4 * 3 > (3ull << 30)
                      ? free_b / 4 * 3 - (3ull << 30)
                      : 0;
  return bytes <= budget;
}

int DgUploadPool(const uint8_t* host_pool, size_t n) {
  if (!g_ready || n == 0) return -1;
  size_t bytes = sizeof(RawKey) * n;
  if (!FitsInFree(bytes)) {
    fprintf(stderr, "DgUploadPool: %zu keys (%.1f GB) do not fit; "
            "pool will stream\n", n, (double)bytes / 1073741824.0);
    return -1;
  }
  auto t0 = std::chrono::steady_clock::now();
  RawKey* d_keys = nullptr;
  if (cudaMalloc(&d_keys, bytes) != cudaSuccess) {
    fprintf(stderr, "DgUploadPool: cudaMalloc(%zu keys) failed\n", n);
    return -1;
  }
  // Strided copy: KeyEnt is kKeyEnt = 1136 + 4 bytes; take the first
  // 1136 per entry.
  if (n > 0) {
    if (cudaMemcpy2D(d_keys, sizeof(RawKey), host_pool, kKeyEnt,
                     sizeof(RawKey), n, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
      cudaFree(d_keys);
      fprintf(stderr, "DgUploadPool: copy failed\n");
      return -1;
    }
  }
  g_pools.push_back({host_pool, d_keys, n});
  g_last_upload_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  return (int)g_pools.size() - 1;
}

size_t DgPoolBytes() {
  size_t t = 0;
  for (const Pool& p : g_pools) t += p.n * sizeof(RawKey);
  return t;
}

bool DgPoolResident(const uint8_t* host_base) {
  std::lock_guard<std::mutex> lk(g_mu);
  for (const Pool& q : g_pools)
    if (q.host_base == host_base) return true;
  return false;
}

bool DgFreePool(const uint8_t* host_base) {
  std::lock_guard<std::mutex> lk(g_mu);
  for (auto it = g_pools.begin(); it != g_pools.end(); ++it)
    if (it->host_base == host_base) {
      cudaFree(it->d_keys);
      g_pools.erase(it);
      return true;
    }
  return false;
}

bool DgEvalPool(const uint8_t* host_pool, int party, size_t n,
                const uint64_t* xhat, const uint32_t* keyidx,
                uint32_t* out) {
  if (!g_ready || n == 0) return false;
  Pool* p = nullptr;
  for (Pool& q : g_pools)
    if (q.host_base == host_pool) p = &q;
  if (p == nullptr) return false;
  uint64_t* d_x = nullptr;
  uint32_t* d_idx = nullptr;
  uint32_t* d_out = nullptr;
  CU(cudaMalloc(&d_x, 8 * n));
  if (keyidx) CU(cudaMalloc(&d_idx, 4 * n));
  CU(cudaMalloc(&d_out, 4 * n));
  CU(cudaMemcpy(d_x, xhat, 8 * n, cudaMemcpyHostToDevice));
  if (keyidx)
    CU(cudaMemcpy(d_idx, keyidx, 4 * n, cudaMemcpyHostToDevice));
  long long blocks = ((long long)n + kThreads - 1) / kThreads;
  EvalKernel<<<(unsigned)blocks, kThreads>>>(d_out, party, p->d_keys, d_x,
                                            d_idx, (long long)n,
                                            keyidx ? 1 : 0);
  CU(cudaGetLastError());
  CU(cudaDeviceSynchronize());
  CU(cudaMemcpy(out, d_out, 4 * n, cudaMemcpyDeviceToHost));
  cudaFree(d_x);
  cudaFree(d_idx);
  cudaFree(d_out);
  return true;
}

void DgClearPools() {
  for (Pool& p : g_pools) cudaFree(p.d_keys);
  g_pools.clear();
}

bool DgEvalPoolStream(const uint8_t* host_pool, int party, size_t pool_keys,
                      size_t n, const uint64_t* xhat, const uint32_t* keyidx,
                      uint32_t* out) {
  if (!g_ready || n == 0 || pool_keys == 0) return false;
  constexpr size_t kChunk = 1 << 21;  // 2M keys ~ 2.3 GB per slice
  if (keyidx == nullptr) {
    for (size_t c0 = 0; c0 < pool_keys; c0 += kChunk) {
      size_t cnt = std::min(kChunk, pool_keys - c0);
      const uint8_t* cp = host_pool + c0 * kEnt;
      if (DgUploadPool(cp, cnt) < 0) return false;
      bool ok = DgEvalPool(cp, party, cnt, xhat + c0, nullptr, out + c0);
      DgFreePool(cp);
      if (!ok) return false;
    }
    return true;
  }
  std::vector<uint64_t> xh(n);
  std::vector<uint32_t> idx(n), res(n), order(n);
  for (size_t c0 = 0; c0 < pool_keys; c0 += kChunk) {
    size_t c1 = std::min(kChunk, pool_keys - c0);
    size_t m = 0;
    for (size_t e = 0; e < n; e++) {
      uint32_t ki = keyidx[e];
      if (ki >= c0 && ki < c0 + c1) {
        xh[m] = xhat[e];
        idx[m] = (uint32_t)(ki - c0);
        order[m++] = (uint32_t)e;
      }
    }
    if (m == 0) continue;
    const uint8_t* cp = host_pool + c0 * kEnt;
    if (DgUploadPool(cp, c1) < 0) return false;
    bool ok = DgEvalPool(cp, party, m, xh.data(), idx.data(), res.data());
    DgFreePool(cp);
    if (!ok) return false;
    for (size_t i = 0; i < m; i++) out[order[i]] = res[i];
  }
  return true;
}

bool DgUploadMatrices(const uint64_t* E, const uint64_t* B, size_t rows,
                      uint32_t m) {
  if (!g_ready) return false;
  size_t bytes = rows * m * 8;
  // Both servers' matrices plus streaming room must fit when the device
  // is shared; otherwise the caller keeps the (cheap) CPU dot.
  if (!FitsInFree(2 * bytes)) {
    fprintf(stderr, "DgUploadMatrices: 2x%.1f GB do not fit; cpu dot\n",
            (double)bytes / 1073741824.0);
    return false;
  }
  auto t0 = std::chrono::steady_clock::now();
  if (g_E) cudaFree(g_E);
  if (g_B) cudaFree(g_B);
  if (cudaMalloc(&g_E, bytes) != cudaSuccess ||
      cudaMalloc(&g_B, bytes) != cudaSuccess) {
    fprintf(stderr, "DgUploadMatrices: malloc %zu B failed\n", bytes);
    return false;
  }
  CU(cudaMemcpy(g_E, E, bytes, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(g_B, B, bytes, cudaMemcpyHostToDevice));
  g_rows = rows;
  g_m = m;
  g_last_upload_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  return true;
}

bool DgDot(const uint64_t* vec, const uint64_t* delta, const uint64_t* ba,
           size_t rows, uint32_t m, uint64_t* d) {
  if (!g_ready || g_rows != rows || g_m != m) return false;
  // Persistent scratch so repeated queries do not pay malloc/free.
  static uint64_t *d_v = nullptr, *d_d = nullptr, *d_ba = nullptr,
                  *d_out = nullptr;
  static size_t cap_v = 0, cap_r = 0;
  size_t vecb = (size_t)m * 8;
  if (cap_v < m) {
    if (d_v) cudaFree(d_v);
    if (d_d) cudaFree(d_d);
    CU(cudaMalloc(&d_v, vecb));
    CU(cudaMalloc(&d_d, vecb));
    cap_v = m;
  }
  if (cap_r < rows) {
    if (d_ba) cudaFree(d_ba);
    if (d_out) cudaFree(d_out);
    CU(cudaMalloc(&d_ba, (size_t)rows * 8));
    CU(cudaMalloc(&d_out, (size_t)rows * 8));
    cap_r = rows;
  }
  CU(cudaMemcpy(d_v, vec, vecb, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(d_d, delta, vecb, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(d_ba, ba, (size_t)rows * 8, cudaMemcpyHostToDevice));
  long long threads = (long long)rows * 32;  // one warp per row
  long long blocks = (threads + kThreads - 1) / kThreads;
  DotKernel<<<(unsigned)blocks, kThreads>>>(d_out, g_E, g_B, d_v, d_d, d_ba,
                                           (long long)rows, (int)m);
  CU(cudaGetLastError());
  CU(cudaDeviceSynchronize());
  CU(cudaMemcpy(d, d_out, (size_t)rows * 8, cudaMemcpyDeviceToHost));
  return true;
}

bool DgGenKeys(const uint8_t pool_seed[16], size_t base, size_t n,
               const uint64_t* rho, uint8_t* k0s, uint8_t* k1s) {
  if (!g_ready || n == 0) return false;
  // Absolute-index-keyed 32-byte seeds: the same byte layout as the CPU
  // dealer path (PrfStream(pool_seed), 32 bytes at offset i*32 per key),
  // so GPU- and CPU-generated pools are byte-identical.
  static PrfStream* s_prg = nullptr;
  static uint8_t s_seed[16];
  if (s_prg == nullptr || memcmp(s_seed, pool_seed, 16) != 0) {
    delete s_prg;
    memcpy(s_seed, pool_seed, 16);
    s_prg = new PrfStream(pool_seed);
  }
  std::vector<uint32_t> seeds4((size_t)(base + n) * 8);
  s_prg->Bytes(0, (size_t)(base + n) * 32, (uint8_t*)seeds4.data());
  uint64_t* d_rho = nullptr;
  int4* d_seeds = nullptr;
  unsigned char *d_k0 = nullptr, *d_k1 = nullptr;
  DcfT::Key *d_k0raw = nullptr, *d_k1raw = nullptr;
  CU(cudaMalloc(&d_rho, 8 * n));
  CU(cudaMalloc(&d_seeds, sizeof(int4) * (base + n) * 2));
  CU(cudaMalloc(&d_k0, kEnt * n));
  CU(cudaMalloc(&d_k1, kEnt * n));
  CU(cudaMalloc(&d_k0raw, sizeof(DcfT::Key) * n));
  CU(cudaMalloc(&d_k1raw, sizeof(DcfT::Key) * n));
  CU(cudaMemcpy(d_rho, rho, 8 * n, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(d_seeds, seeds4.data(), sizeof(int4) * (base + n) * 2,
                cudaMemcpyHostToDevice));
  long long blocks = ((long long)n + kThreads - 1) / kThreads;
  GenKernel<<<(unsigned)blocks, kThreads>>>(d_k0raw, d_k1raw, d_k0, d_k1,
                                           d_rho, d_seeds, (long long)n,
                                           (long long)base);
  CU(cudaGetLastError());
  CU(cudaDeviceSynchronize());
  CU(cudaMemcpy(k0s, d_k0, kEnt * n, cudaMemcpyDeviceToHost));
  CU(cudaMemcpy(k1s, d_k1, kEnt * n, cudaMemcpyDeviceToHost));
  cudaFree(d_rho);
  cudaFree(d_seeds);
  cudaFree(d_k0);
  cudaFree(d_k1);
  cudaFree(d_k0raw);
  cudaFree(d_k1raw);
  return true;
}

double DgLastUploadSeconds() { return g_last_upload_s; }

}  // namespace p2rag
