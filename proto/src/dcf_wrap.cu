// DCF wrapper implementation: the only translation unit that includes the
// myl7/fss headers. Compiled as CUDA host code (the fss headers need
// libcu++ / cuda_runtime.h even on the CPU path) and with AES-NI enabled.

#include "dcf_wrap.h"

#include <fss/dcf.cuh>
#include <fss/dpf.cuh>
#include <fss/group/uint.cuh>
#include <fss/half_tree_dpf.cuh>
#include <fss/prg/aes128_mmo_raw.cuh>

#include <stdio.h>
#include <string.h>

#include <vector>

namespace p2rag {

namespace {

using DcfPrg = fss::prg::Aes128MmoRaw<4>;
uint8_t g_w_keys[4][16];  // PRG keys for the runtime-width instances
bool g_init = false;

}  // namespace

void DcfInit(const uint8_t prg_keys[4][16]) {
    if (!g_init) {
        memcpy(g_w_keys, prg_keys, sizeof(g_w_keys));
        g_init = true;
    }
}

namespace {

template <int Bits>
using DcfW = fss::Dcf<Bits, fss::group::Uint<uint32_t>, DcfPrg, uint64_t>;

template <int Bits>
DcfW<Bits> *GetW() {
    static DcfW<Bits> inst{DcfPrg(g_w_keys)};
    return &inst;
}

template <int Bits>
void GenWImpl(
    uint64_t alpha, uint32_t beta, const uint8_t seeds[2][16], uint8_t *key0, uint8_t *key1) {
    typename DcfW<Bits>::Key k0, k1;
    int4 b = {(int)beta, 0, 0, 0};
    GetW<Bits>()->Gen(
        k0, k1, cuda::std::span<const int4, 2>(reinterpret_cast<const int4 *>(seeds), 2), alpha, b);
    DcfW<Bits>::PackKey(k0, key0);
    DcfW<Bits>::PackKey(k1, key1);
}

template <int Bits>
uint32_t EvalWImpl(int party, const uint8_t *key, uint64_t x) {
    int4 y = GetW<Bits>()->EvalCompact(party != 0, key, x);
    return (uint32_t)y.x;
}

#define W_CASES(MACRO) \
    MACRO(43) \
    MACRO(44) \
    MACRO(45) \
    MACRO(46) \
    MACRO(47) \
    MACRO(48) \
    MACRO(49) \
    MACRO(50) \
    MACRO(51) \
    MACRO(52) \
    MACRO(53) \
    MACRO(54) \
    MACRO(55) \
    MACRO(56) \
    MACRO(57) \
    MACRO(64)

#define KEYBYTES_CASE(B) \
    case B: return DcfW<B>::kCompactKeyBytes;
#define GEN_CASE(B) \
    case B: GenWImpl<B>(alpha, beta, seeds, key0, key1); return;
#define EVAL_CASE(B) \
    case B: return EvalWImpl<B>(party, key, x);

}  // namespace

size_t DcfKeyBytesW(int in_bits) {
    switch (in_bits) {
        W_CASES(KEYBYTES_CASE)
        default: fprintf(stderr, "DcfKeyBytesW: unsupported width %d\n", in_bits); exit(1);
    }
}

void DcfGenW(int in_bits, uint64_t alpha, uint32_t beta, const uint8_t seeds[2][16], uint8_t *key0,
    uint8_t *key1) {
    if (!g_init) {
        fprintf(stderr, "dcf not initialized\n");
        exit(1);
    }
    switch (in_bits) {
        W_CASES(GEN_CASE)
        default: fprintf(stderr, "DcfGenW: unsupported width %d\n", in_bits); exit(1);
    }
}

uint32_t DcfEvalW(int in_bits, int party, const uint8_t *key, uint64_t x) {
    switch (in_bits) {
        W_CASES(EVAL_CASE)
        default: fprintf(stderr, "DcfEvalW: unsupported width %d\n", in_bits); exit(1);
    }
}

// --- DPF (PIR batch fetch) --------------------------------------------------
//
// f(x) = 1{x == alpha} over a power-of-two domain, output group Z_{2^8}
// (additive byte shares). kDpfUseHalfTree selects the variant with the
// faster host full-domain evaluation, as measured by p2rag_dcf_bench on
// cs11369a (2026-10-28: HalfTreeDpf wins at every tested width).

namespace {

constexpr bool kDpfUseHalfTree = true;
using ByteGroup = fss::group::Uint<uint8_t>;
// The DPF tree expansions need PRGs of fan-out 2 (plain) and 1
// (half-tree); the DCF's fan-out-4 PRG is a different instantiation.
using DpfPrg2 = fss::prg::Aes128MmoRaw<2>;
using DpfPrg1 = fss::prg::Aes128MmoRaw<1>;

template <int Bits>
using DpfPlain = fss::Dpf<Bits, ByteGroup, DpfPrg2, uint32_t>;
template <int Bits>
using DpfHalf = fss::HalfTreeDpf<Bits, ByteGroup, DpfPrg1, uint32_t>;

template <int Bits>
DpfPlain<Bits> *GetDpfPlain() {
    static DpfPlain<Bits> inst{DpfPrg2(g_w_keys)};
    return &inst;
}
template <int Bits>
DpfHalf<Bits> *GetDpfHalf() {
    static DpfHalf<Bits> inst{DpfPrg1(g_w_keys)};
    return &inst;
}

template <int Bits>
void DpfGenPlainImpl(uint32_t alpha, const uint8_t seeds[2][16], uint8_t *key0, uint8_t *key1) {
    typename DpfPlain<Bits>::Key k0, k1;
    int4 b = {1, 0, 0, 0};
    GetDpfPlain<Bits>()->Gen(
        k0, k1, cuda::std::span<const int4, 2>(reinterpret_cast<const int4 *>(seeds), 2), alpha, b);
    memcpy(key0, &k0, sizeof(k0));
    memcpy(key1, &k1, sizeof(k1));
}

template <int Bits>
void DpfGenHalfImpl(uint32_t alpha, const uint8_t seeds[2][16], uint8_t *key0, uint8_t *key1) {
    typename DpfHalf<Bits>::Key k0, k1;
    int4 b = {1, 0, 0, 0};
    GetDpfHalf<Bits>()->Gen(
        k0, k1, cuda::std::span<const int4, 2>(reinterpret_cast<const int4 *>(seeds), 2), alpha, b);
    memcpy(key0, &k0, sizeof(k0));
    memcpy(key1, &k1, sizeof(k1));
}

template <int Bits>
void DpfEvalPlainImpl(int party, const uint8_t *key, uint8_t *out) {
    using D = DpfPlain<Bits>;
    typename D::Key k;
    memcpy(&k, key, sizeof(k));
    std::vector<int4> ys((size_t)1 << Bits);
    GetDpfPlain<Bits>()->EvalAll(party != 0, k, cuda::std::span<int4>(ys));
    for (size_t x = 0; x < ys.size(); x++) out[x] = (uint8_t)ys[x].x;
}

template <int Bits>
void DpfEvalHalfImpl(int party, const uint8_t *key, uint8_t *out) {
    using D = DpfHalf<Bits>;
    typename D::Key k;
    memcpy(&k, key, sizeof(k));
    std::vector<int4> ys((size_t)1 << Bits);
    GetDpfHalf<Bits>()->EvalAll(party != 0, k, cuda::std::span<int4>(ys));
    for (size_t x = 0; x < ys.size(); x++) out[x] = (uint8_t)ys[x].x;
}

#define P_CASES(MACRO) \
    MACRO(1) \
    MACRO(2) \
    MACRO(3) \
    MACRO(4) MACRO(5) MACRO(6) MACRO(7) MACRO(8) MACRO(9) MACRO(10) MACRO(11) MACRO(12) MACRO(13) \
        MACRO(14) MACRO(15) MACRO(16) MACRO(17) MACRO(18) MACRO(19) MACRO(20)

#define P_KEYBYTES(B) \
    case B: return sizeof(typename DpfPlain<B>::Key);
#define P_KEYBYTES_HT(B) \
    case B: return sizeof(typename DpfHalf<B>::Key);
#define P_GEN_PLAIN(B) \
    case B: DpfGenPlainImpl<B>(alpha, seeds, key0, key1); return;
#define P_GEN_HALF(B) \
    case B: DpfGenHalfImpl<B>(alpha, seeds, key0, key1); return;
#define P_EVAL_PLAIN(B) \
    case B: DpfEvalPlainImpl<B>(party, key, out); return;
#define P_EVAL_HALF(B) \
    case B: DpfEvalHalfImpl<B>(party, key, out); return;

}  // namespace

size_t DpfKeyBytesPlain(int bits) {
    switch (bits) {
        P_CASES(P_KEYBYTES)
        default: fprintf(stderr, "DpfKeyBytes: unsupported width %d\n", bits); exit(1);
    }
}
size_t DpfKeyBytesHalfTree(int bits) {
    switch (bits) {
        P_CASES(P_KEYBYTES_HT)
        default: fprintf(stderr, "DpfKeyBytes: unsupported width %d\n", bits); exit(1);
    }
}

size_t DpfKeyBytes(int bits) {
    return kDpfUseHalfTree ? DpfKeyBytesHalfTree(bits) : DpfKeyBytesPlain(bits);
}

void DpfGen(int bits, uint32_t alpha, const uint8_t seeds[2][16], uint8_t *key0, uint8_t *key1) {
    if (kDpfUseHalfTree) {
        switch (bits) {
            P_CASES(P_GEN_HALF)
            default: fprintf(stderr, "DpfGen: unsupported width %d\n", bits); exit(1);
        }
    }
    switch (bits) {
        P_CASES(P_GEN_PLAIN)
        default: fprintf(stderr, "DpfGen: unsupported width %d\n", bits); exit(1);
    }
}

void DpfEvalAllPlain(int bits, int party, const uint8_t *key, uint8_t *out) {
    switch (bits) {
        P_CASES(P_EVAL_PLAIN)
        default: fprintf(stderr, "DpfEvalAll: unsupported width %d\n", bits); exit(1);
    }
}

void DpfEvalAllHalfTree(int bits, int party, const uint8_t *key, uint8_t *out) {
    switch (bits) {
        P_CASES(P_EVAL_HALF)
        default: fprintf(stderr, "DpfEvalAll: unsupported width %d\n", bits); exit(1);
    }
}

void DpfEvalAllBytes(int bits, int party, const uint8_t *key, uint8_t *out) {
    if (kDpfUseHalfTree) DpfEvalAllHalfTree(bits, party, key, out);
    else DpfEvalAllPlain(bits, party, key, out);
}

void DpfGenPlainPairForBench(
    int bits, uint32_t alpha, const uint8_t seeds[2][16], uint8_t *key_plain, uint8_t *key_half) {
#define GEN_PAIR(B) \
    case B: { \
        typename DpfPlain<B>::Key kp0, kp1; \
        int4 b = {1, 0, 0, 0}; \
        GetDpfPlain<B>()->Gen(kp0, kp1, \
            cuda::std::span<const int4, 2>(reinterpret_cast<const int4 *>(seeds), 2), alpha, b); \
        memcpy(key_plain, &kp0, sizeof(kp0)); \
        typename DpfHalf<B>::Key kh0, kh1; \
        GetDpfHalf<B>()->Gen(kh0, kh1, \
            cuda::std::span<const int4, 2>(reinterpret_cast<const int4 *>(seeds), 2), alpha, b); \
        memcpy(key_half, &kh0, sizeof(kh0)); \
        return; \
    }
    switch (bits) {
        P_CASES(GEN_PAIR)
        default: fprintf(stderr, "DpfGenPair: unsupported width %d\n", bits); exit(1);
    }
#undef GEN_PAIR
}

}  // namespace p2rag
