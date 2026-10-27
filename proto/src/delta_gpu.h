// GPU path for delta (W3 step 2 + dot product, per the 2026-10-25
// revision): ChaCha<4> DCF evaluation with keys resident on the device,
// one kernel per stage batch; a Z_{2^64} matrix-vector kernel for the
// dot product with E/[B] resident; and GPU key generation for the dealer
// in ChaCha mode.
//
// All entry points are no-ops returning false/-1 when the GPU path is
// not initialized, so the CPU code path is the fallback.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace p2rag {

// Initializes the device and the fixed ChaCha nonce. Returns false on
// failure (caller falls back to CPU).
bool DgInit(int device);

// True when the GPU path is live.
bool DgReady();

// --- DCF pools (keys resident) -------------------------------------------
// Uploads `n` KeyEnt entries (stride kKeyEnt, key bytes at offset 0) as
// device-resident keys for the pool identified by the host base pointer
// `host_pool`. Returns an opaque handle id >= 0, or -1 when the pool does
// not fit in free device memory (leave a headroom for a second process
// sharing the device and for streaming buffers).
int DgUploadPool(const uint8_t* host_pool, size_t n);
// True when the pool at host_base is resident on the device.
bool DgPoolResident(const uint8_t* host_base);
// Frees one pool (identified by its host base). Returns false if unknown.
bool DgFreePool(const uint8_t* host_base);
// Device memory used by all pools, bytes.
size_t DgPoolBytes();
// Evaluates n pairs: xhat[i] (35-bit), key = pool[host_pool] selected by
// keyidx ? keyidx[i] : i. Writes the raw uint32 eval output shares into
// out[i]. Returns false when the pool is unknown or the GPU path is off.
bool DgEvalPool(const uint8_t* host_pool, int party, size_t n,
                const uint64_t* xhat, const uint32_t* keyidx,
                uint32_t* out);
// Streaming evaluation for a pool that is NOT resident: uploads the pool
// in fixed-size key slices and evaluates the entries whose keyidx falls
// in each slice. pool_keys is the pool's entry count. Returns false on
// CUDA failure (caller falls back to CPU).
bool DgEvalPoolStream(const uint8_t* host_pool, int party, size_t pool_keys,
                      size_t n, const uint64_t* xhat, const uint32_t* keyidx,
                      uint32_t* out);
// Frees all pools.
void DgClearPools();

// --- Dot product (E, [B] resident) ---------------------------------------
// Uploads the row-major N x m matrices E and Bshare (uint64). Keeps them
// resident. Returns false on failure or when both servers' matrices plus
// streaming room would not fit on a shared device (caller uses the CPU
// dot, which is cheap).
bool DgUploadMatrices(const uint64_t* E, const uint64_t* B, size_t rows,
                      uint32_t m);
// d[j] = E[j,*] . vec + B[j,*] . delta + ba[j] in Z_{2^64}; vec/delta are
// m words, ba is N words. Returns false when not ready.
bool DgDot(const uint64_t* vec, const uint64_t* delta, const uint64_t* ba,
           size_t rows, uint32_t m, uint64_t* d);

// --- GPU key generation (dealer, ChaCha mode) -----------------------------
// Generates `n` key pairs for the pool with absolute indices [base,
// base+n): rho[i] is the i-th mask difference OF THE CHUNK, s.t. key for
// absolute index base+i uses rho[i]. Writes n*kKeyEnt bytes per party.
// Seeds derive on-device from (pool_seed, absolute index). Returns false
// when not ready.
bool DgGenKeys(const uint8_t pool_seed[16], size_t base, size_t n,
               const uint64_t* rho, uint8_t* k0s, uint8_t* k1s);

// Offline timing of the last uploads (seconds, wall).
double DgLastUploadSeconds();

}  // namespace p2rag
