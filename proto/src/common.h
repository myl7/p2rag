// Common types and helpers for the P2RAG beta-server spike.
//
// Notation follows the spike spec: m = embedding dim, N docs, k top-k,
// arithmetic shares in Z_{2^64} ([x]), Boolean shares XOR (<x>).

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <time.h>

#include <string>
#include <vector>

namespace p2rag {

// Fixed-point fraction bits f = 16; vectors are L2-normalized before scaling.
constexpr int kFixedShift = 16;
constexpr uint64_t kFixedScale = 1ull << kFixedShift;
// Score bit count L = 34: |d| < 2^33, so u = d + 2^33 lies in [0, 2^34).
constexpr int kScoreBits = 34;
constexpr uint64_t kScoreOffset = 1ull << 33;
constexpr int kEmbdim = 1024;  // m
// AND gates in the A2B parallel-prefix adder: 33 initial g_i plus 162
// prefix-node ANDs (81 Sklansky nodes x 2). main_test asserts this equals
// GetAdderPlan().total_ands().
constexpr int kA2bAnds = 195;

inline int CeilLog2(uint64_t v) {
  int r = 0;
  while ((1ull << r) < v) r++;
  return r;
}

struct Params {
  uint32_t N = 0;      // documents
  uint32_t k = 0;      // top-k, public
  uint32_t m = kEmbdim;
  int mode = 0;        // 0 = baseline, 1 = round-reduced (stretch goal)
  int tau() const { return CeilLog2(N); }   // index bits
  int l() const { return kScoreBits + tau(); }  // key width
  size_t words() const { return (N + 63) / 64; }  // bit-slice words per vector
};

inline int64_t NowNs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000ll + int64_t(ts.tv_nsec);
}

// OpenMP regions in the search/A2B path are tiny (a few thousand word ops);
// on a loaded shared machine a 36-thread fork/join barrier can cost
// milliseconds, dwarfing the work. Scale the region's thread count with the
// work: ~4096 word-ops per thread, capped at the team maximum.
inline int RegionThreads(size_t work_items, int max_threads) {
  int t = (int)((work_items + 4095) / 4096);
  if (t > max_threads) t = max_threads;
  if (t < 1) t = 1;
  return t;
}

void SleepUntilNs(int64_t deadline_ns);

// Bit-slices the low `nbits` bits of each of the n values: out[i][w] holds
// bit i of documents w*64..w*64+63. out is resized to nbits vectors of
// ceil(n/64) zero-initialized words.
void BitSliceLow(const uint64_t* vals, size_t n, int nbits,
                 std::vector<std::vector<uint64_t>>* out);

// Sets bit j of `words` for every j in [0, n) whose bit pattern matches.
void IndexBitWords(size_t n, int bit, std::vector<uint64_t>* words);

inline int PopcountWords(const std::vector<uint64_t>& ws) {
  int pc = 0;
  for (uint64_t w : ws) pc += __builtin_popcountll(w);
  return pc;
}

std::string ReadFileBytes(const std::string& path, size_t max_bytes);
void WriteFileBytes(const std::string& path, const void* buf, size_t len);

// Minimal flat JSON line builder (keys in insertion order).
class JsonLine {
 public:
  void Add(const std::string& key, const std::string& val);
  void Add(const std::string& key, const char* val) { Add(key, std::string(val)); }
  void Add(const std::string& key, int64_t val);
  void Add(const std::string& key, double val);
  std::string Render() const;

 private:
  std::vector<std::pair<std::string, std::string>> items_;
};

// Fills a fixed-point embedding: n values sampled as normalized Gaussians
// scaled by 2^kFixedShift, rounded to nearest. Deterministic given seed.
void GenQueryFixed(const uint8_t seed[16], uint32_t m, uint64_t* out);

// Tiny argv helpers: --name value.
std::string ArgStr(int argc, char** argv, const char* name,
                   const std::string& dflt);
int64_t ArgInt(int argc, char** argv, const char* name, int64_t dflt);
// Parses a 32-char hex string into 16 bytes (random on "auto").
void ArgSeed16(int argc, char** argv, const char* name, uint8_t out[16]);

// Delta verification: checks that the selected documents form a valid
// top-k of the plaintext scores (exactly k distinct indices; every selected
// score is at least every unselected score; ties may resolve either way).
// Returns the number of violations.
int PlainValidTopK(const uint64_t* X, const uint64_t* p, uint32_t N,
                   uint32_t m, uint32_t k, const std::vector<uint32_t>& sel);

// Plaintext helper for tests: top-k selection indicator over keys
// key_j = ((d_j + 2^33) << tau) + j, where d_j = X_j . p (fixed point).
// X is N*m words, p is m words. Returns a bit vector (one byte per doc).
std::vector<uint8_t> PlainTopK(const uint64_t* X, const uint64_t* p,
                               uint32_t N, uint32_t m, uint32_t k);

}  // namespace p2rag
