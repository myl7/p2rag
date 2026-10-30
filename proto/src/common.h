// Common types and helpers for the P2RAG implementation.
//
// Notation: m = embedding dim, N docs, k top-k, arithmetic shares in
// Z_{2^64} ([x]), Boolean shares XOR (<x>).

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
// Valid query set: every coordinate |p_n| <= 2^16 and ||p||^2 <= T =
// floor((1 + 2^-10) * 2^32) = 2^32 + 2^22. An honest quantized unit query
// has norm at most 2^16 + 16, so it always passes with slack. The
// coordinate bound keeps ||p||^2, computed mod 2^64, from wrapping
// (1024 * (2^17)^2 < 2^63), which is what makes the norm check sound.
constexpr uint64_t kCoordBound = 1ull << 16;
constexpr uint64_t kNormBoundSq = (1ull << 32) + (1ull << 22);

inline int CeilLog2(uint64_t v) {
    int r = 0;
    while ((1ull << r) < v) r++;
    return r;
}

struct Params {
    uint32_t N = 0;  // documents
    uint32_t k = 0;  // top-k, public
    uint32_t m = kEmbdim;
};

inline int64_t NowNs() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000ll + int64_t(ts.tv_nsec);
}

// OpenMP regions in the query path are tiny (a few thousand word ops); on
// a loaded shared machine a 36-thread fork/join barrier can cost
// milliseconds, dwarfing the work. Scale the region's thread count with the
// work: ~4096 word-ops per thread, capped at the team maximum.
inline int RegionThreads(size_t work_items, int max_threads) {
    int t = (int)((work_items + 4095) / 4096);
    if (t > max_threads) t = max_threads;
    if (t < 1) t = 1;
    return t;
}

void SleepUntilNs(int64_t deadline_ns);

// Peak resident set size of this process so far (KiB; file-backed pages
// such as mmapped corpus files included).
int64_t PeakRssKb();

std::string ReadFileBytes(const std::string &path, size_t max_bytes);
void WriteFileBytes(const std::string &path, const void *buf, size_t len);

// Minimal flat JSON line builder (keys in insertion order).
class JsonLine {
public:
    void Add(const std::string &key, const std::string &val);
    void Add(const std::string &key, const char *val) {
        Add(key, std::string(val));
    }
    void Add(const std::string &key, int64_t val);
    void Add(const std::string &key, double val);
    std::string Render() const;

private:
    std::vector<std::pair<std::string, std::string>> items_;
};

// Fills a fixed-point embedding: n values sampled as normalized Gaussians
// scaled by 2^kFixedShift, rounded to nearest. Deterministic given seed.
void GenQueryFixed(const uint8_t seed[16], uint32_t m, uint64_t *out);

// The shared quantizer: normalizes q in float64 and rounds every coordinate
// to 2^kFixedShift units. The result is a valid query vector: it asserts
// the rounded norm-squared stays within kNormBoundSq (it always does for
// finite inputs, since rounding moves the norm by at most sqrt(m)/2 units,
// so the assert only fires on non-normalized caller bugs). The user and
// the data owner must call this same function.
void QuantizeUnit(const double *q, uint32_t m, uint64_t *out);

// Tiny argv helpers: --name value.
std::string ArgStr(int argc, char **argv, const char *name, const std::string &dflt);
int64_t ArgInt(int argc, char **argv, const char *name, int64_t dflt);
// Parses a 32-char hex string into 16 bytes (random on "auto").
void ArgSeed16(int argc, char **argv, const char *name, uint8_t out[16]);

// True when the bare flag --name is present.
bool ArgFlag(int argc, char **argv, const char *name);

// Plaintext reference selection over the composite keys
// key_j = ((d_j + 2^33) << tau) + j, where d_j = X_j . p (fixed point).
// X is N*m words, p is m words. Returns a bit vector (one byte per doc).
std::vector<uint8_t> PlainTopK(
    const uint64_t *X, const uint64_t *p, uint32_t N, uint32_t m, uint32_t k);

}  // namespace p2rag
