// Group implementation for the DCF: Z_{2^127} under addition.
//
// Group elements are kLambda little-endian bytes whose MSB (bit 127) is
// always 0. Addition is integer addition mod 2^127: compute the mod-2^128
// sum and clear the MSB, which is exactly reduction by 2^127.
//
// With this group the DCF output shares out0, out1 satisfy
// out0 + out1 = f(x) mod 2^127, so adding 2^127 never disturbs the low 127
// bits and taking the low bit of each share gives XOR shares of a 0/1
// output. (The repo's other group impl, u64.c, is Z_p for a prime p and
// does not have this property -- see summary.md, deviations.)

// SPDX-License-Identifier: Apache-2.0

#include <fss/group.h>
#include <string.h>

FSS_CUDA_HOST_DEVICE void group_add(uint8_t* val, const uint8_t* rhs) {
  uint8_t carry = 0;
  for (int i = 0; i < kLambda; i++) {
    uint16_t s = (uint16_t)val[i] + (uint16_t)rhs[i] + carry;
    val[i] = (uint8_t)s;
    carry = (uint8_t)(s >> 8);
  }
  val[kLambda - 1] &= 0x7f;
}

FSS_CUDA_HOST_DEVICE void group_neg(uint8_t* val) {
  // -v mod 2^127: two's complement of v mod 2^128, then clear the MSB.
  uint8_t carry = 1;
  for (int i = 0; i < kLambda; i++) {
    uint8_t b = (uint8_t)~val[i];
    uint16_t s = (uint16_t)b + carry;
    val[i] = (uint8_t)s;
    carry = (uint8_t)(s >> 8);
  }
  val[kLambda - 1] &= 0x7f;
}

FSS_CUDA_HOST_DEVICE void group_zero(uint8_t* val) { memset(val, 0, kLambda); }
