// DCF wrapper implementation: the only translation unit that includes the
// myl7/fss headers. Compiled as CUDA host code (the fss headers need
// libcu++ / cuda_runtime.h even on the CPU path) and with AES-NI enabled.

#include "dcf_wrap.h"

#include <fss/dcf.cuh>
#include <fss/prg/chacha.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/aes128_mmo_raw.cuh>

#include <stdio.h>
#include <string.h>

namespace p2rag {

namespace {

using DcfPrg = fss::prg::Aes128MmoRaw<4>;
using ChaPrg = fss::prg::ChaCha<4>;
using Dcf32 = fss::Dcf<32, fss::group::Uint<uint32_t>, DcfPrg, uint32_t>;
using Dcf34 = fss::Dcf<34, fss::group::Uint<uint32_t>, DcfPrg, uint64_t>;
using Dcf35 = fss::Dcf<35, fss::group::Uint<uint64_t>, DcfPrg, uint64_t>;
using Cha34 = fss::Dcf<34, fss::group::Uint<uint32_t>, ChaPrg, uint64_t>;

Dcf32* g_d32 = nullptr;
Dcf34* g_d34 = nullptr;
Dcf35* g_d35 = nullptr;
Cha34* g_c34 = nullptr;
uint8_t g_w_keys[4][16];  // PRG keys for the runtime-width instances

}  // namespace

void DcfInit(const uint8_t prg_keys[4][16]) {
  if (g_d32 == nullptr) {
    g_d32 = new Dcf32{DcfPrg(prg_keys)};
    g_d34 = new Dcf34{DcfPrg(prg_keys)};
    g_d35 = new Dcf35{DcfPrg(prg_keys)};
    g_c34 = new Cha34{ChaPrg(0x12345678, 0x9abcdef0)};
    memcpy(g_w_keys, prg_keys, sizeof(g_w_keys));
  }
}

void DcfGen32(uint32_t alpha, const uint8_t seeds[2][16], uint8_t* key0,
              uint8_t* key1) {
  if (g_d32 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  Dcf32::Key k0, k1;
  int4 beta = {1, 0, 0, 0};
  g_d32->Gen(k0, k1,
             cuda::std::span<const int4, 2>(
                 reinterpret_cast<const int4*>(seeds), 2),
             alpha, beta);
  memcpy(key0, &k0, kDcfKeyBytes32);
  memcpy(key1, &k1, kDcfKeyBytes32);
}

uint32_t DcfEval32(int party, const uint8_t* key, uint32_t x) {
  if (g_d32 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  alignas(32) Dcf32::Key k;
  memcpy(&k, key, kDcfKeyBytes32);
  int4 y = g_d32->Eval(party != 0, k, x);
  // The Uint<uint32_t> group keeps the share in the first 4 bytes.
  return (uint32_t)y.x;
}

void DcfGen35(uint64_t alpha, const uint8_t seeds[2][16], uint8_t* key0,
              uint8_t* key1) {
  if (g_d35 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  Dcf35::Key k0, k1;
  int4 beta = {1, 0, 0, 0};
  g_d35->Gen(k0, k1,
             cuda::std::span<const int4, 2>(
                 reinterpret_cast<const int4*>(seeds), 2),
             alpha, beta);
  memcpy(key0, &k0, kDcfKeyBytes35);
  memcpy(key1, &k1, kDcfKeyBytes35);
}

void DcfGen34(uint64_t alpha, uint32_t beta, const uint8_t seeds[2][16],
              uint8_t* key0, uint8_t* key1) {
  if (g_d34 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  Dcf34::Key k0, k1;
  int4 b = {(int)beta, 0, 0, 0};
  g_d34->Gen(k0, k1,
             cuda::std::span<const int4, 2>(
                 reinterpret_cast<const int4*>(seeds), 2),
             alpha, b);
  memcpy(key0, &k0, kDcfKeyBytes34);
  memcpy(key1, &k1, kDcfKeyBytes34);
}

uint32_t DcfEval34(int party, const uint8_t* key, uint64_t x) {
  if (g_d34 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  alignas(32) Dcf34::Key k;
  memcpy(&k, key, kDcfKeyBytes34);
  int4 y = g_d34->Eval(party != 0, k, x);
  return (uint32_t)y.x;
}

void DcfGen34Chacha(uint64_t alpha, uint32_t beta,
                    const uint8_t seeds[2][16], uint8_t* key0,
                    uint8_t* key1) {
  if (g_c34 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  Cha34::Key k0, k1;
  int4 b = {(int)beta, 0, 0, 0};
  g_c34->Gen(k0, k1,
             cuda::std::span<const int4, 2>(
                 reinterpret_cast<const int4*>(seeds), 2),
             alpha, b);
  memcpy(key0, &k0, kDcfKeyBytes34);
  memcpy(key1, &k1, kDcfKeyBytes34);
}

uint32_t DcfEval34Chacha(int party, const uint8_t* key, uint64_t x) {
  if (g_c34 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  alignas(32) Cha34::Key k;
  memcpy(&k, key, kDcfKeyBytes34);
  int4 y = g_c34->Eval(party != 0, k, x);
  return (uint32_t)y.x;
}

uint64_t DcfEval35(int party, const uint8_t* key, uint64_t x) {
  if (g_d35 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  alignas(32) Dcf35::Key k;
  memcpy(&k, key, kDcfKeyBytes35);
  int4 y = g_d35->Eval(party != 0, k, x);
  uint64_t lo = (uint32_t)y.x;
  uint64_t hi = (uint32_t)y.y;
  return lo | (hi << 32);
}

// --- runtime-width DCF (retrieval-regime composite key) --------------------

namespace {

template <int Bits>
using DcfW = fss::Dcf<Bits, fss::group::Uint<uint32_t>, DcfPrg, uint64_t>;

template <int Bits>
DcfW<Bits>* GetW() {
  static DcfW<Bits> inst{DcfPrg(g_w_keys)};
  return &inst;
}

template <int Bits>
void GenWImpl(uint64_t alpha, uint32_t beta, const uint8_t seeds[2][16],
              uint8_t* key0, uint8_t* key1) {
  typename DcfW<Bits>::Key k0, k1;
  int4 b = {(int)beta, 0, 0, 0};
  GetW<Bits>()->Gen(k0, k1,
                    cuda::std::span<const int4, 2>(
                        reinterpret_cast<const int4*>(seeds), 2),
                    alpha, b);
  DcfW<Bits>::PackKey(k0, key0);
  DcfW<Bits>::PackKey(k1, key1);
}

template <int Bits>
uint32_t EvalWImpl(int party, const uint8_t* key, uint64_t x) {
  int4 y = GetW<Bits>()->EvalCompact(party != 0, key, x);
  return (uint32_t)y.x;
}

}  // namespace

size_t DcfKeyBytesW(int in_bits) {
  switch (in_bits) {
#define KEYBYTES_CASE(B) \
  case B: return DcfW<B>::kCompactKeyBytes;
    KEYBYTES_CASE(34)
    KEYBYTES_CASE(40)
    KEYBYTES_CASE(41)
    KEYBYTES_CASE(42)
    KEYBYTES_CASE(43)
    KEYBYTES_CASE(44)
    KEYBYTES_CASE(45)
    KEYBYTES_CASE(46)
    KEYBYTES_CASE(47)
    KEYBYTES_CASE(48)
    KEYBYTES_CASE(49)
    KEYBYTES_CASE(50)
    KEYBYTES_CASE(51)
    KEYBYTES_CASE(52)
    KEYBYTES_CASE(53)
    KEYBYTES_CASE(54)
    KEYBYTES_CASE(55)
    KEYBYTES_CASE(56)
#undef KEYBYTES_CASE
    default:
      fprintf(stderr, "DcfKeyBytesW: unsupported width %d\n", in_bits);
      exit(1);
  }
}

void DcfGenW(int in_bits, uint64_t alpha, uint32_t beta,
             const uint8_t seeds[2][16], uint8_t* key0, uint8_t* key1) {
  if (g_d32 == nullptr) {
    fprintf(stderr, "dcf not initialized\n");
    exit(1);
  }
  switch (in_bits) {
#define GEN_CASE(B) case B: GenWImpl<B>(alpha, beta, seeds, key0, key1); return;
    GEN_CASE(34)
    GEN_CASE(40)
    GEN_CASE(41)
    GEN_CASE(42)
    GEN_CASE(43)
    GEN_CASE(44)
    GEN_CASE(45)
    GEN_CASE(46)
    GEN_CASE(47)
    GEN_CASE(48)
    GEN_CASE(49)
    GEN_CASE(50)
    GEN_CASE(51)
    GEN_CASE(52)
    GEN_CASE(53)
    GEN_CASE(54)
    GEN_CASE(55)
    GEN_CASE(56)
#undef GEN_CASE
    default:
      fprintf(stderr, "DcfGenW: unsupported width %d\n", in_bits);
      exit(1);
  }
}

uint32_t DcfEvalW(int in_bits, int party, const uint8_t* key, uint64_t x) {
  switch (in_bits) {
#define EVAL_CASE(B) case B: return EvalWImpl<B>(party, key, x);
    EVAL_CASE(34)
    EVAL_CASE(40)
    EVAL_CASE(41)
    EVAL_CASE(42)
    EVAL_CASE(43)
    EVAL_CASE(44)
    EVAL_CASE(45)
    EVAL_CASE(46)
    EVAL_CASE(47)
    EVAL_CASE(48)
    EVAL_CASE(49)
    EVAL_CASE(50)
    EVAL_CASE(51)
    EVAL_CASE(52)
    EVAL_CASE(53)
    EVAL_CASE(54)
    EVAL_CASE(55)
    EVAL_CASE(56)
#undef EVAL_CASE
    default:
      fprintf(stderr, "DcfEvalW: unsupported width %d\n", in_bits);
      exit(1);
  }
}

}  // namespace p2rag
