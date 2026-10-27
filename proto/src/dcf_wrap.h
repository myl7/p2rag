// Thin wrapper around the myl7/fss DCF (v1.3.0, commit 5c5605f, vendored in
// vendor/fss with a compact key layout; see vendor/fss/VENDORED.md).
//
// This is the ONLY place the fss library is touched. CPU only:
// fss::Dcf<in_bits, fss::group::Uint<uint32_t>, fss::prg::Aes128MmoRaw<4>,
// uint64_t> with AES-NI. The Uint<uint32_t> group is Z_{2^32}, so the low
// bits of the two parties' additive output shares sum to the comparison bit.
//
// Semantics of a key pair: y0 + y1 = beta * 1{x < alpha} mod 2^32 with
// beta = 1, for x, alpha in the input domain Z_{2^in_bits}.
//
// The compared value is w = u*2^b + j with u in [0, 2^34) and
// b = ceil(log2 N), so differences live in Z_{2^(35+b)} and the DCF covers
// the 34+b low bits. The input width is selected at runtime from the
// supported set: every width 34 + b for b = 9 to 23, i.e. 43 to 57 bits
// (N up to 2^23), plus the full 64-bit width for the query-validity
// interval indicators. Any other width fails loudly. Keys use the compact
// fss layout (Dcf::PackKey): 16 + 20 * in_bits + 4 + ceil(in_bits / 8)
// bytes, e.g., 1107 B at 54 bits instead of 1776 B, 1308 B at 64 bits.
// No alignment is required.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace p2rag {

// Smallest and largest supported runtime input width.
constexpr int kDcfMinBits = 43;
constexpr int kDcfMaxBits = 64;

// Initializes the DCF instances with 4 AES-128 PRG keys. Must be called
// once per process before Gen/Eval; the same keys must be used by the
// dealer and both servers (they travel in the setup meta). Idempotent;
// Eval is safe to call from multiple threads afterwards (read-only state).
void DcfInit(const uint8_t prg_keys[4][16]);

// Key bytes of a compact key at the given width (fails loudly outside the
// supported set).
size_t DcfKeyBytesW(int in_bits);

// Generates a key pair for f(x) = beta * 1{x < alpha} (mod 2^32), alpha in
// [0, 2^in_bits). seeds: 2 x 16 random bytes.
void DcfGenW(int in_bits, uint64_t alpha, uint32_t beta, const uint8_t seeds[2][16], uint8_t *key0,
    uint8_t *key1);

// Evaluates a compact key; returns this party's additive share in Z_{2^32}.
uint32_t DcfEvalW(int in_bits, int party, const uint8_t *key, uint64_t x);

}  // namespace p2rag
