// Trusted dealer: offline generation of the shared corpus and per-query
// correlated randomness. Untimed by the protocol.
//
// Setup (per corpus): shares X as E = X - B plus [B]; writes per-server
// E/B copies (identical E content, per-server B share) and the plaintext X
// for test verification, plus per-server shares of the per-document
// payload keys K_j. B is never stored: it is regenerated on the fly from
// its seed whenever the dealer needs it (for [Ba]).
//
// Per query: one material file per server per attempt (layout in
// material.h). All randomness derives from AES-CTR streams keyed by
// (run seed, qid, attempt) under the p2rag-query domain, so nothing is
// kept between runs and every attempt is an independent draw.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "common.h"
#include "material.h"
#include "store.h"

namespace p2rag {

struct SetupMeta {
    Params par;             // N, m (k is per query)
    uint32_t ties = 0;      // tie-stress dataset
    uint32_t doc_len = 0;   // public document plaintext length L
    uint8_t seed_x[16];     // X seed
    uint8_t pir_salt[16];   // public PIR bucket-hash salt (fixed at setup)
    uint8_t seed_b0[16];    // B0 stream seed (S0's B share)
    uint8_t seed_b1[16];    // B1 stream seed
    uint8_t prg_state[64];  // DCF PRG state, shared by dealer and servers
};

// Generates a synthetic corpus under `dir`: s0/E.bin, s0/B.bin, s1/E.bin,
// s1/B.bin, s0/K.bin, s1/K.bin, X.bin, s0/store.bin, s1/store.bin (random
// texts of length doc_len), meta.bin. ties mode: 0 = all distinct;
// 1 = N/64 distinct vectors repeated ~64x; 2 = N/16 distinct ~16x; 3 =
// every value exactly twice. Ties land top-k cuts inside tie groups.
void DealerSetup(const std::string &dir, uint32_t N, uint32_t m, int ties, uint32_t doc_len,
    const uint8_t seed[16]);

// Data-owner corpus import: reads embeddings (float32 rows, .npy or raw
// P2RF header) and documents (JSONL {"id", "text"} in the same order),
// applies a uniformly random permutation (so the released index j is a
// random label carrying no corpus metadata), quantizes with the shared
// quantizer, and writes the same layout as DealerSetup with the real
// texts, plus owner_map.jsonl (the data owner keeps the map from j to the
// original id). A document whose id + text do not fit doc_len is an error
// unless truncate is set (the text is cut and counted in *truncated_out).
// Re-encrypting a document after an update must draw a new K_j (the nonce
// is public and fixed per index; see store.h).
void DealerImport(const std::string &dir, const std::string &emb_path, const std::string &docs_path,
    uint32_t doc_len, bool truncate, const uint8_t seed[16], size_t *truncated_out);

// A uniformly random permutation of [0, n) derived from seed (Fisher-Yates
// over a seeded mt19937_64 stream).
void RandomPermutation(uint32_t n, const uint8_t seed[16], std::vector<uint32_t> *pi);

SetupMeta LoadSetupMeta(const std::string &dir);

// Initializes the global fss DCF instances from the setup meta's PRG keys
// (idempotent). Shared by the material generation and the servers.
void EnsureDcfInit(const SetupMeta &meta);

// Regenerates the full plaintext X (for tests/verification).
void RegenerateX(const SetupMeta &meta, int ties, std::vector<uint64_t> *x);

// Writes s0/q<qid>a<att>.bin and s1/... for one attempt. gen_seconds
// reports wall time of the call.
void DealerMaterial(const std::string &dir, const QueryParams &p, uint32_t qid, uint32_t attempt,
    const uint8_t seed[16], double *gen_seconds);

// One server's read-only view of the corpus shares: mmaps
// <setup_dir>/s<party>/{E,B}.bin and optionally faults the pages in
// (untimed; call before READY).
class CorpusShares {
public:
    CorpusShares(int party, uint32_t N, uint32_t m, const std::string &setup_dir, int threads);
    ~CorpusShares();
    CorpusShares(const CorpusShares &) = delete;
    CorpusShares &operator=(const CorpusShares &) = delete;

    const uint64_t *E_ptr() const {
        return E_;
    }
    const uint64_t *B_ptr() const {
        return B_;
    }
    uint32_t N() const {
        return N_;
    }
    void Pretouch();

private:
    int party_;
    uint32_t N_, m_;
    int threads_;
    int fd_e_ = -1, fd_b_ = -1;
    const uint64_t *E_ = nullptr;
    const uint64_t *B_ = nullptr;
};

}  // namespace p2rag
