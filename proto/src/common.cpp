// Common helpers for the P2RAG implementation.

#include "common.h"

#include <omp.h>
#include <sys/resource.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include "prng.h"

namespace p2rag {

void SleepUntilNs(int64_t deadline_ns) {
    timespec ts;
    ts.tv_sec = deadline_ns / 1000000000ll;
    ts.tv_nsec = deadline_ns % 1000000000ll;
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
}

int64_t PeakRssKb() {
    rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
    return (int64_t)ru.ru_maxrss;
}

std::string ReadFileBytes(const std::string &path, size_t max_bytes) {
    FILE *f = fopen(path.c_str(), "rb");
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

void WriteFileBytes(const std::string &path, const void *buf, size_t len) {
    FILE *f = fopen(path.c_str(), "wb");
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

void JsonLine::Add(const std::string &key, const std::string &val) {
    items_.emplace_back(key, "\"" + val + "\"");
}

void JsonLine::Add(const std::string &key, int64_t val) {
    items_.emplace_back(key, std::to_string(val));
}

void JsonLine::Add(const std::string &key, double val) {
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

void QuantizeUnit(const double *q, uint32_t m, uint64_t *out) {
    double norm = 0;
    for (uint32_t i = 0; i < m; i++) norm += q[i] * q[i];
    norm = sqrt(norm);
    for (uint32_t i = 0; i < m; i++) {
        long long v = llrint(q[i] / norm * (double)kFixedScale);
        out[i] = (uint64_t)v;
    }
    // The servers' validity gate accepts |p_n| <= 2^16 and
    // ||p||^2 <= kNormBoundSq; an honest quantized query must meet both.
    for (uint32_t i = 0; i < m; i++) {
        const int64_t v = (int64_t)out[i];
        if (v > (int64_t)kCoordBound || v < -(int64_t)kCoordBound) {
            fprintf(stderr, "quantized coordinate %u = %lld exceeds the valid-query bound\n", i,
                (long long)v);
            abort();
        }
    }
    uint64_t nsq = 0;
    for (uint32_t i = 0; i < m; i++) nsq += out[i] * out[i];
    if (nsq > kNormBoundSq) {
        fprintf(stderr, "quantized norm-squared %llu exceeds the valid-query bound\n",
            (unsigned long long)nsq);
        abort();
    }
}

void GenQueryFixed(const uint8_t seed[16], uint32_t m, uint64_t *out) {
    PrfStream prg(seed);
    // Box-Muller over pairs of uniforms from the PRF stream.
    std::vector<double> z(m);
    std::vector<uint64_t> raw((m / 2 + 1) * 2);
    prg.Bytes(0, raw.size() * sizeof(uint64_t), reinterpret_cast<uint8_t *>(raw.data()));
    for (uint32_t i = 0; i < m / 2; i++) {
        double u1 = (raw[2 * i] >> 11) * (1.0 / 9007199254740992.0);
        double u2 = (raw[2 * i + 1] >> 11) * (1.0 / 9007199254740992.0);
        if (u1 < 1e-300) u1 = 1e-300;
        double r = sqrt(-2.0 * log(u1));
        z[2 * i] = r * cos(2.0 * M_PI * u2);
        z[2 * i + 1] = r * sin(2.0 * M_PI * u2);
    }
    QuantizeUnit(z.data(), m, out);
}

std::vector<uint8_t> PlainTopK(
    const uint64_t *X, const uint64_t *p, uint32_t N, uint32_t m, uint32_t k) {
    int tau = CeilLog2(N);
    std::vector<std::pair<uint64_t, uint32_t>> keys(N);
#pragma omp parallel for
    for (int64_t j = 0; j < (int64_t)N; j++) {
        const uint64_t *row = X + (size_t)j * m;
        int64_t d = 0;
        for (uint32_t t = 0; t < m; t++) d += (int64_t)(row[t] * p[t]);
        uint64_t u = (uint64_t)(d + (int64_t)kScoreOffset);
        keys[j] = {(u << tau) | (uint64_t)j, (uint32_t)j};
    }
    // Descending order: positions [0, k) hold the k largest keys.
    std::nth_element(keys.begin(), keys.begin() + k, keys.end(), std::greater<>());
    std::vector<uint8_t> sel(N, 0);
    for (uint32_t i = 0; i < k; i++) sel[keys[i].second] = 1;
    return sel;
}

std::string ArgStr(int argc, char **argv, const char *name, const std::string &dflt) {
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return dflt;
}

int64_t ArgInt(int argc, char **argv, const char *name, int64_t dflt) {
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0) return strtoll(argv[i + 1], nullptr, 10);
    return dflt;
}

bool ArgFlag(int argc, char **argv, const char *name) {
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], name) == 0) return true;
    return false;
}

void ArgSeed16(int argc, char **argv, const char *name, uint8_t out[16]) {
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
