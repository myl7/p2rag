// AES-128-CTR pseudorandom stream.

#include "prng.h"

#include <openssl/evp.h>

#include <algorithm>
#include <stdio.h>
#include <string.h>

namespace p2rag {

namespace {

// EVP CTR mode increments the IV as a 128-bit big-endian counter, so seeking
// is just "set IV = start block".
void SetCtrIv(void *ctx, uint64_t block_offset) {
    uint8_t iv[16];
    memset(iv, 0, sizeof(iv));
    for (int i = 0; i < 8; i++) iv[15 - i] = (uint8_t)(block_offset >> (8 * i));
    EVP_EncryptInit_ex2(reinterpret_cast<EVP_CIPHER_CTX *>(ctx), nullptr, nullptr, iv, nullptr);
}

constexpr size_t kChunk = 1 << 20;
const uint8_t kZeroChunk[kChunk] = {0};

}  // namespace

PrfStream::PrfStream(const uint8_t key[16]) {
    ctx_ = EVP_CIPHER_CTX_new();
    if (ctx_ == nullptr) {
        fprintf(stderr, "EVP_CIPHER_CTX_new failed\n");
        exit(1);
    }
    if (EVP_EncryptInit_ex2(reinterpret_cast<EVP_CIPHER_CTX *>(ctx_), EVP_aes_128_ctr(), key,
            nullptr, nullptr) != 1) {
        fprintf(stderr, "EVP_EncryptInit_ex2 failed\n");
        exit(1);
    }
}

PrfStream::~PrfStream() {
    EVP_CIPHER_CTX_free(reinterpret_cast<EVP_CIPHER_CTX *>(ctx_));
}

void PrfStream::Bytes(uint64_t byte_offset, uint64_t len, uint8_t *out) {
    // CTR keystream is block-aligned; handle an unaligned start by generating
    // the covering block first and skipping into it.
    uint64_t done = 0;
    unsigned skip = (unsigned)(byte_offset % 16);
    if (skip != 0) {
        SetCtrIv(ctx_, byte_offset / 16);
        uint8_t head[16];
        int outl = 0;
        if (EVP_EncryptUpdate(
                reinterpret_cast<EVP_CIPHER_CTX *>(ctx_), head, &outl, kZeroChunk, 16) != 1 ||
            outl != 16) {
            fprintf(stderr, "EVP_EncryptUpdate failed\n");
            exit(1);
        }
        size_t take = (size_t)std::min<uint64_t>(16 - skip, len);
        memcpy(out, head + skip, take);
        done = take;
    }
    if (done < len) {
        SetCtrIv(ctx_, (byte_offset + done) / 16);
        while (done < len) {
            uint64_t take = std::min<uint64_t>(kChunk, len - done);
            int outl = 0;
            if (EVP_EncryptUpdate(reinterpret_cast<EVP_CIPHER_CTX *>(ctx_), out + done, &outl,
                    kZeroChunk, (int)take) != 1 ||
                (uint64_t)outl != take) {
                fprintf(stderr, "EVP_EncryptUpdate failed\n");
                exit(1);
            }
            done += take;
        }
    }
}

void PrfStream::DeriveKey(const uint8_t master[16], uint32_t label, uint8_t out[16]) {
    // out = AES_master(label || 0^12), a deterministic length-preserving PRF.
    uint8_t in[16];
    memcpy(in, &label, 4);
    memset(in + 4, 0, 12);
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (ctx == nullptr) {
        fprintf(stderr, "EVP_CIPHER_CTX_new failed\n");
        exit(1);
    }
    EVP_EncryptInit_ex2(ctx, EVP_aes_128_ecb(), master, nullptr, nullptr);
    int outl = 0;
    if (EVP_EncryptUpdate(ctx, out, &outl, in, 16) != 1 || outl != 16) {
        fprintf(stderr, "derive key failed\n");
        exit(1);
    }
    EVP_CIPHER_CTX_free(ctx);
}

void OsRandom(uint8_t *out, size_t len) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (f == nullptr || fread(out, 1, len, f) != len) {
        fprintf(stderr, "cannot read /dev/urandom\n");
        exit(1);
    }
    fclose(f);
}

}  // namespace p2rag
