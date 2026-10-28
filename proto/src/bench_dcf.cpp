// Microbenchmark for the fss DCF at the runtime input widths: Gen and Eval
// time per call on 1 thread, and Eval throughput on the full thread count
// (run pinned to one socket via numactl).

#include <omp.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "material.h"

using namespace p2rag;

namespace {

struct Res {
    double ns_per_call;
    size_t calls;
};

Res TimeGenW(int bits, uint64_t alpha, int iters) {
    uint8_t seeds[2][16];
    for (auto &row : seeds)
        for (auto &b : row) b = 0x5a;
    std::vector<uint8_t> k0(DcfKeyBytesW(bits)), k1(DcfKeyBytesW(bits));
    DcfGenW(bits, alpha, 1u, seeds, k0.data(), k1.data());
    int64_t t0 = NowNs();
    for (int i = 0; i < iters; i++)
        DcfGenW(bits, alpha + (uint64_t)i, 1u, seeds, k0.data(), k1.data());
    int64_t t1 = NowNs();
    return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res TimeEvalW(int bits, const uint8_t *key, int iters) {
    uint64_t x = 0x123456789abcdef0ull;
    uint32_t acc = DcfEvalW(bits, 0, key, (uint32_t)x);
    int64_t t0 = NowNs();
    for (int i = 0; i < iters; i++) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        acc ^= DcfEvalW(bits, i & 1, key, x & ((1ull << bits) - 1));
    }
    int64_t t1 = NowNs();
    if (acc == 0xdeadbeef) printf("x");
    return {(double)(t1 - t0) / iters, (size_t)iters};
}

Res ThroughputEvalW(int bits, const uint8_t *key, int64_t iters) {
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

int main(int argc, char **argv) {
    uint8_t keys[4][16];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 16; j++) keys[i][j] = (uint8_t)(i * 16 + j);
    DcfInit(keys);
    int threads = (int)ArgInt(argc, argv, "--threads", 36);
    omp_set_num_threads(threads);
    // Default width: 2^20 documents (b = 20 -> 54 bits).
    int bits = (int)ArgInt(argc, argv, "--bits", 54);
    if (bits < kDcfMinBits || bits > kDcfMaxBits) {
        fprintf(stderr, "--bits must be %d..%d\n", kDcfMinBits, kDcfMaxBits);
        return 1;
    }

    uint8_t seeds[2][16];
    for (auto &row : seeds)
        for (auto &b : row) b = 0xa5;
    std::vector<uint8_t> kw0(DcfKeyBytesW(bits)), kw1(DcfKeyBytesW(bits));
    DcfGenW(bits, (1ull << bits) / 3, 1u, seeds, kw0.data(), kw1.data());
    // Sanity before timing: y0 + y1 = 1{x < alpha}.
    uint32_t r = DcfEvalW(bits, 0, kw0.data(), 1) + DcfEvalW(bits, 1, kw1.data(), 1);
    printf("sanity: 1{1 < alpha} = %u (want 1)\n", r);

    printf("kind,bits,threads,ns_per_call,calls_or_evals_per_s\n");
    printf("keybytes,%d,0,%zu,%zu\n", bits, DcfKeyBytesW(bits), KeyEntryBytes(bits));
    Res gw = TimeGenW(bits, (1ull << bits) / 5, 2000);
    printf("gen,%d,1,%.1f,%zu\n", bits, gw.ns_per_call, gw.calls);
    Res ew = TimeEvalW(bits, kw0.data(), 200000);
    printf("eval,%d,1,%.1f,%zu\n", bits, ew.ns_per_call, (size_t)(1e9 / ew.ns_per_call));
    Res tw = ThroughputEvalW(bits, kw0.data(), 20000000);
    printf("eval,%d,%d,%.1f,%zu\n", bits, threads, tw.ns_per_call, tw.calls);

    // DPF full-domain evaluation, both fss variants (this is the
    // measurement that picks the variant the PIR path uses). Domain
    // 2^dpf_bits, one key per variant.
    int dpf_bits = (int)ArgInt(argc, argv, "--dpf-bits", 15);
    if (dpf_bits >= kDpfMinBits && dpf_bits <= kDpfMaxBits) {
        const size_t dom = (size_t)1 << dpf_bits;
        const uint32_t alpha = (uint32_t)(dom / 3);
        uint8_t seeds[2][16];
        for (auto &row : seeds)
            for (auto &b : row) b = 0x5a;
        std::vector<uint8_t> kp(DpfKeyBytesPlain(dpf_bits)), kh(DpfKeyBytesHalfTree(dpf_bits));
        {
            uint8_t a0[700], a1[700];  // sized by the active variant
            (void)a0;
            (void)a1;
        }
        DpfGenPlainPairForBench(dpf_bits, alpha, seeds, kp.data(), kh.data());
        std::vector<uint8_t> o0(dom), o1(dom);
        printf("dpf,variant,threads,domain,ms_per_eval\n");
        for (int v = 0; v < 2; v++) {
            const char *name = v == 0 ? "plain" : "halftree";
            const uint8_t *key = v == 0 ? kp.data() : kh.data();
            if (v == 0) DpfEvalAllPlain(dpf_bits, 0, key, o0.data());
            else DpfEvalAllHalfTree(dpf_bits, 0, key, o0.data());
            if (v == 0) DpfEvalAllPlain(dpf_bits, 1, key, o1.data());
            else DpfEvalAllHalfTree(dpf_bits, 1, key, o1.data());
            size_t bad = 0;
            for (size_t x = 0; x < dom; x++) {
                uint8_t sum = (uint8_t)(o0[x] + o1[x]);
                if (sum != (x == alpha ? 1u : 0u)) bad++;
            }
            const int64_t reps = std::max<int64_t>(1, (int64_t)(8e9 / ((int64_t)dom * 40)));
            int64_t t0 = NowNs();
            for (int64_t r = 0; r < reps; r++) {
                if (v == 0) DpfEvalAllPlain(dpf_bits, 0, key, o0.data());
                else DpfEvalAllHalfTree(dpf_bits, 0, key, o0.data());
            }
            double ms = (double)(NowNs() - t0) / 1e6 / reps;
            printf("dpf,%s,%d,%zu,%.3f,recon_fails=%zu\n", name, threads, dom, ms, bad);
        }
    }
    return 0;
}
