// DCF wrapper implementation: the only translation unit that includes the
// myl7/fss headers. Compiled as CUDA host code (the fss headers need
// libcu++ / cuda_runtime.h even on the CPU path) and with AES-NI enabled.

#include "dcf_wrap.h"

#include <fss/dcf.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/aes128_mmo_raw.cuh>

#include <stdio.h>
#include <string.h>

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

}  // namespace p2rag
