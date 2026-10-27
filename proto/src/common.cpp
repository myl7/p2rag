// Common helpers for the P2RAG beta-server spike.

#include "common.h"

#include <omp.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <numeric>

#include "prng.h"

namespace p2rag {

void SleepUntilNs(int64_t deadline_ns) {
  timespec ts;
  ts.tv_sec = deadline_ns / 1000000000ll;
  ts.tv_nsec = deadline_ns % 1000000000ll;
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

void BitSliceLow(const uint64_t* vals, size_t n, int nbits,
                 std::vector<std::vector<uint64_t>>* out) {
  size_t words = (n + 63) / 64;
  out->assign(nbits, std::vector<uint64_t>(words, 0));
#pragma omp parallel for num_threads(RegionThreads(n, omp_get_max_threads()))
  for (int i = 0; i < nbits; i++) {
    std::vector<uint64_t>& dst = (*out)[i];
    for (size_t j = 0; j < n; j++)
      if ((vals[j] >> i) & 1) dst[j >> 6] |= 1ull << (j & 63);
  }
}

void IndexBitWords(size_t n, int bit, std::vector<uint64_t>* words) {
  words->assign((n + 63) / 64, 0);
  for (size_t j = 0; j < n; j++)
    if ((j >> bit) & 1) (*words)[j >> 6] |= 1ull << (j & 63);
}

std::string ReadFileBytes(const std::string& path, size_t max_bytes) {
  FILE* f = fopen(path.c_str(), "rb");
  if (f == nullptr) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    exit(1);
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fprintf(stderr, "cannot seek %s\n", path.c_str());
    exit(1);
  }
  long sz = ftell(f);
  if (sz < 0 || (size_t)sz > max_bytes) {
    fprintf(stderr, "%s too large (%ld bytes)\n", path.c_str(), sz);
    exit(1);
  }
  rewind(f);
  std::string data;
  data.resize((size_t)sz);
  if (sz > 0 && fread(data.data(), 1, (size_t)sz, f) != (size_t)sz) {
    fprintf(stderr, "short read from %s\n", path.c_str());
    exit(1);
  }
  fclose(f);
  return data;
}

void WriteFileBytes(const std::string& path, const void* buf, size_t len) {
  FILE* f = fopen(path.c_str(), "wb");
  if (f == nullptr) {
    fprintf(stderr, "cannot create %s\n", path.c_str());
    exit(1);
  }
  if (len > 0 && fwrite(buf, 1, len, f) != len) {
    fprintf(stderr, "short write to %s\n", path.c_str());
    exit(1);
  }
  fclose(f);
}

void JsonLine::Add(const std::string& key, const std::string& val) {
  items_.emplace_back(key, "\"" + val + "\"");
}

void JsonLine::Add(const std::string& key, int64_t val) {
  items_.emplace_back(key, std::to_string(val));
}

void JsonLine::Add(const std::string& key, double val) {
  char buf[64];
  snprintf(buf, sizeof(buf), "%.3f", val);
  items_.emplace_back(key, buf);
}

std::string JsonLine::Render() const {
  std::string s = "{";
  for (size_t i = 0; i < items_.size(); i++) {
    if (i > 0) s += ",";
    s += "\"" + items_[i].first + "\":" + items_[i].second;
  }
  s += "}";
  return s;
}

void GenQueryFixed(const uint8_t seed[16], uint32_t m, uint64_t* out) {
  PrfStream prg(seed);
  // Box-Muller over pairs of uniforms from the PRF stream.
  std::vector<double> z(m);
  std::vector<uint64_t> raw((m / 2 + 1) * 2);
  prg.Bytes(0, raw.size() * sizeof(uint64_t),
            reinterpret_cast<uint8_t*>(raw.data()));
  for (uint32_t i = 0; i < m / 2; i++) {
    double u1 = (raw[2 * i] >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (raw[2 * i + 1] >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-300) u1 = 1e-300;
    double r = sqrt(-2.0 * log(u1));
    z[2 * i] = r * cos(2.0 * M_PI * u2);
    z[2 * i + 1] = r * sin(2.0 * M_PI * u2);
  }
  double norm = 0;
  for (uint32_t i = 0; i < m; i++) norm += z[i] * z[i];
  norm = sqrt(norm);
  for (uint32_t i = 0; i < m; i++) {
    long long v = llrint(z[i] / norm * (double)kFixedScale);
    out[i] = (uint64_t)v;
  }
}

int PlainValidTopK(const uint64_t* X, const uint64_t* p, uint32_t N,
                   uint32_t m, uint32_t k, const std::vector<uint32_t>& sel) {
  int bad = 0;
  if (sel.size() != k) return 1;
  std::vector<uint8_t> chosen(N, 0);
  for (uint32_t j : sel) {
    if (j >= N) return 2;
    if (chosen[j]) return 3;
    chosen[j] = 1;
  }
  // Scores are signed fixed-point; compare as int64.
  std::vector<int64_t> sel_scores, unsel_scores;
  for (uint32_t j = 0; j < N; j++) {
    int64_t dsum = 0;
    for (uint32_t t = 0; t < m; t++)
      dsum += (int64_t)(X[(size_t)j * m + t] * p[t]);
    if (chosen[j]) sel_scores.push_back(dsum);
    else unsel_scores.push_back(dsum);
  }
  if (unsel_scores.empty()) return bad;  // k == N selects everything
  int64_t mn = *std::min_element(sel_scores.begin(), sel_scores.end());
  int64_t mx = *std::max_element(unsel_scores.begin(), unsel_scores.end());
  if (mn < mx) bad = 4;
  return bad;
}

std::vector<uint8_t> PlainTopK(const uint64_t* X, const uint64_t* p,
                               uint32_t N, uint32_t m, uint32_t k) {
  int tau = CeilLog2(N);
  std::vector<std::pair<uint64_t, uint32_t>> keys(N);
#pragma omp parallel for
  for (int64_t j = 0; j < (int64_t)N; j++) {
    const uint64_t* row = X + (size_t)j * m;
    int64_t d = 0;
    for (uint32_t t = 0; t < m; t++) d += (int64_t)(row[t] * p[t]);
    uint64_t u = (uint64_t)(d + (int64_t)kScoreOffset);
    keys[j] = {(u << tau) | (uint64_t)j, (uint32_t)j};
  }
  // Descending order: positions [0, k) hold the k largest keys.
  std::nth_element(keys.begin(), keys.begin() + k, keys.end(),
                   std::greater<>());
  std::vector<uint8_t> sel(N, 0);
  for (uint32_t i = 0; i < k; i++) sel[keys[i].second] = 1;
  return sel;
}

std::string ArgStr(int argc, char** argv, const char* name,
                   const std::string& dflt) {
  for (int i = 1; i + 1 < argc; i++)
    if (strcmp(argv[i], name) == 0) return argv[i + 1];
  return dflt;
}

int64_t ArgInt(int argc, char** argv, const char* name, int64_t dflt) {
  for (int i = 1; i + 1 < argc; i++)
    if (strcmp(argv[i], name) == 0) return strtoll(argv[i + 1], nullptr, 10);
  return dflt;
}

void ArgSeed16(int argc, char** argv, const char* name, uint8_t out[16]) {
  std::string s = ArgStr(argc, argv, name, "auto");
  if (s == "auto") {
    OsRandom(out, 16);
    return;
  }
  if (s.size() != 32) {
    fprintf(stderr, "--%s must be 32 hex chars or 'auto'\n", name);
    exit(1);
  }
  for (int i = 0; i < 16; i++) {
    unsigned v;
    if (sscanf(s.c_str() + 2 * i, "%2x", &v) != 1) {
      fprintf(stderr, "--%s: bad hex\n", name);
      exit(1);
    }
    out[i] = (uint8_t)v;
  }
}

}  // namespace p2rag
