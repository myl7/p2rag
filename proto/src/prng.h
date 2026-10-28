// AES-128-CTR pseudorandom stream (AES-NI via OpenSSL EVP) for dealer-side
// bulk randomness. Deterministic: same seed + byte offset -> same bytes.
// Instances are not thread-safe; create one per thread.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace p2rag {

class PrfStream {
public:
    explicit PrfStream(const uint8_t key[16]);
    ~PrfStream();
    PrfStream(const PrfStream &) = delete;
    PrfStream &operator=(const PrfStream &) = delete;

    // Writes `len` keystream bytes starting at `byte_offset` (must be <= 16-byte
    // aligned usage; offsets must be multiples of 16 across calls or the caller
    // must manage alignment -- we always use 8-byte aligned buffers and pass
    // offsets that are multiples of 16).
    void Bytes(uint64_t byte_offset, uint64_t len, uint8_t *out);

    // Derives a 16-byte subkey from a master seed (deterministic):
    // AES_master(label || 0^12). A key used as a derivation parent must
    // never also key a PrfStream: the derivation input of label 0 equals
    // the CTR block of counter 0, so the two uses would share outputs.
    static void DeriveKey(const uint8_t master[16], uint32_t label, uint8_t out[16]);

private:
    void *ctx_ = nullptr;  // EVP_CIPHER_CTX*
};

// Random bytes from the OS (/dev/urandom). Used for per-run seeds.
void OsRandom(uint8_t *out, size_t len);

}  // namespace p2rag
