// Thin wrapper around the myl7/fss DCF (v1.3.0, commit 5c5605f, vendored in
// vendor/fss with a compact key layout; see vendor/fss/VENDORED.md).
//
// This is the ONLY place the fss library is touched, so a GPU evaluation
// path can be added behind the same interface later. CPU-only for now:
// fss::Dcf<in_bits, fss::group::Uint<uint32_t>, fss::prg::Aes128MmoRaw<4>,
// uint32_t> with AES-NI. The Uint<uint32_t> group is Z_{2^32}, so the low
// bit of the two parties' additive output shares XOR-sums to the comparison
// bit.
//
// Semantics of a key pair: y0 + y1 = beta * 1{x < alpha} mod 2^32 with
// beta = 1, for x, alpha in Z_{2^32}.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace p2rag {

// Key sizes: fss Dcf Key = (in_bits + 1) 32-byte correction words + a
// 16-byte seed. 32-bit inputs for the protocol's round C, 35-bit inputs
// for the microbenchmark only, 34-bit inputs for the delta comparison
// gadget (input domain Z_{2^34}, output group Uint<uint32_t>).
constexpr size_t kDcfKeyBytes32 = 32 * (32 + 1) + 16;  // 1072
constexpr size_t kDcfKeyBytes35 = 32 * (35 + 1) + 16;  // 1136
constexpr size_t kDcfKeyBytes34 = 32 * (34 + 1) + 16;  // 1136

// Initializes the DCF instances with 4 AES-128 PRG keys. Must be called
// once per process before Gen/Eval; the same keys must be used by the
// dealer and both servers (they travel in the setup meta). Idempotent;
// Eval is safe to call from multiple threads afterwards (read-only state).
void DcfInit(const uint8_t prg_keys[4][16]);

// Generates a key pair for f(x) = 1{x < alpha}. seeds: 2 x 16 random bytes
// (the library clears the LSB internally). key0/key1: kDcfKeyBytes32 each.
void DcfGen32(uint32_t alpha, const uint8_t seeds[2][16], uint8_t* key0,
              uint8_t* key1);

// Evaluates a 32-bit key; returns this party's additive share in Z_{2^32}.
uint32_t DcfEval32(int party, const uint8_t* key, uint32_t x);

// 35-bit variants (uint64_t input domain), for the microbenchmark.
void DcfGen35(uint64_t alpha, const uint8_t seeds[2][16], uint8_t* key0,
              uint8_t* key1);
uint64_t DcfEval35(int party, const uint8_t* key, uint64_t x);

// 34-bit domain for the delta comparison gadget: keys for
// f(x) = beta * 1{x < alpha} (mod 2^32), alpha in [0, 2^34).
void DcfGen34(uint64_t alpha, uint32_t beta, const uint8_t seeds[2][16],
              uint8_t* key0, uint8_t* key1);
uint32_t DcfEval34(int party, const uint8_t* key, uint64_t x);

// Same contract with the ChaCha<4> PRG (GPU-path keys; CPU reference for
// bit-exactness tests).
void DcfGen34Chacha(uint64_t alpha, uint32_t beta,
                    const uint8_t seeds[2][16], uint8_t* key0,
                    uint8_t* key1);
uint32_t DcfEval34Chacha(int party, const uint8_t* key, uint64_t x);

// Retrieval-regime composite-key comparisons: the compared value is
// w = u*2^b + j with u in [0, 2^34) and b = ceil(log2 N), so differences
// live in Z_{2^(35+b)} and the DCF covers the 34+b low bits. Same Gen/Eval
// contract as the 34-bit variants above, with the input width selected at
// runtime from the supported set (34 plus 40..56, i.e. N up to 2^22).
// Fails loudly on any other width. Keys use the compact fss layout
// (Dcf::PackKey): 16 + 20 * in_bits + 4 + ceil(in_bits / 8) bytes, e.g.,
// 1107 B at 54 bits instead of 1776 B. No alignment is required.
size_t DcfKeyBytesW(int in_bits);
void DcfGenW(int in_bits, uint64_t alpha, uint32_t beta,
             const uint8_t seeds[2][16], uint8_t* key0, uint8_t* key1);
uint32_t DcfEvalW(int in_bits, int party, const uint8_t* key, uint64_t x);

}  // namespace p2rag
