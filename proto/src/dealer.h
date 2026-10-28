// Trusted dealer: offline generation of the shared corpus and per-query
// correlated randomness. Untimed by the protocol.
//
// Setup output, split by who may read it (root = the setup directory):
// - root/public.bin: the public corpus parameters (N, m, doc_len, the PIR
//   bucket salt, the fixed AES keys of the DCF/DPF PRG). Servers and users
//   load it.
// - root/s<b>/: server b's own files only: E.bin (E = X - B, identical for
//   both), B.bin (its share B^(b)), K.bin (its shares of the document keys
//   K_j), store.bin (the ciphertexts, identical for both).
// - root/dealer/: dealer-private: dealer.bin (master seed, X seed, both B
//   seeds, tie mode), X.bin (the plaintext corpus), owner_map.jsonl. No
//   server binary opens it; the user binary reads X.bin only in test mode
//   through an explicit --x-file.
//
// Per query: one material file per server per attempt (layout in
// material.h), written to out_root/s<b>/. Every pool derives from an
// AES-CTR stream keyed by the attempt seed under its own label (see
// DealerLabel in dealer.cpp), so nothing is kept between runs and every
// attempt is an independent draw.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "common.h"
#include "material.h"
#include "store.h"

namespace p2rag {

// The public corpus parameters (root/public.bin).
struct SetupMeta {
    Params par;             // N, m (k is per query)
    uint32_t doc_len = 0;   // public document plaintext length L
    uint8_t pir_salt[16];   // public PIR bucket-hash salt (fixed at setup)
    uint8_t prg_state[64];  // public fixed AES keys of the DCF/DPF PRG
};

// The dealer-private setup secrets (root/dealer/dealer.bin).
struct DealerSecrets {
    uint8_t master[16];   // master seed of the setup
    uint8_t seed_x[16];   // X seed (synthetic corpora)
    uint8_t seed_b0[16];  // stream seed of B^(0) (S0's share of B)
    uint8_t seed_b1[16];  // stream seed of B^(1)
    uint32_t ties = 0;    // tie-stress mode of a synthetic corpus
};

// Paths of the setup layout.
std::string PublicMetaPath(const std::string &root);        // root/public.bin
std::string ServerDir(const std::string &root, int party);  // root/s<party>
std::string DealerPrivateDir(const std::string &root);      // root/dealer

// Generates a synthetic corpus under `dir` (layout above; random texts of
// length doc_len). ties mode: 0 = all distinct; 1 = N/64 distinct vectors
// repeated ~64x; 2 = N/16 distinct ~16x; 3 = every value exactly twice.
// Ties land top-k cuts inside tie groups. doc_len must be a multiple of
// 16 bytes.
void DealerSetup(const std::string &dir, uint32_t N, uint32_t m, int ties, uint32_t doc_len,
    const uint8_t seed[16]);

// Data-owner corpus import: reads embeddings (float32 rows, .npy or raw
// P2RF header) and documents (JSONL {"id", "text"} in the same order),
// applies a uniformly random permutation (so the released index j is a
// random label carrying no corpus metadata), quantizes with the shared
// quantizer, and writes the same layout as DealerSetup with the real
// texts, plus dealer/owner_map.jsonl (the data owner keeps the map from j
// to the original id). A document whose id + text do not fit doc_len is
// an error unless truncate is set (the text is cut and counted in
// *truncated_out). Re-encrypting a document after an update must draw a
// new K_j (the nonce is public and fixed per index; see store.h).
void DealerImport(const std::string &dir, const std::string &emb_path, const std::string &docs_path,
    uint32_t doc_len, bool truncate, const uint8_t seed[16], size_t *truncated_out);

// A uniformly random permutation of [0, n): Fisher-Yates driven by the
// AES-CTR stream keyed by seed, with rejection sampling for each uniform
// index in [0, i).
void RandomPermutation(uint32_t n, const uint8_t seed[16], std::vector<uint32_t> *pi);

// Loads a public parameter file (root/public.bin).
SetupMeta LoadPublicMeta(const std::string &path);
// Loads root/dealer/dealer.bin (dealer only).
DealerSecrets LoadDealerSecrets(const std::string &root);

// Initializes the global fss DCF instances from the setup meta's PRG keys
// (idempotent). Shared by the material generation and the servers.
void EnsureDcfInit(const SetupMeta &meta);

// Writes out_root/s0/q<qid>a<att>.bin and out_root/s1/... for one
// attempt; reads the public parameters and the B seeds from the setup
// root. seed is the dealer's material master seed (never given to a
// server). A deployment never reuses a qid under one material master seed.
// gen_seconds reports wall time of the call.
void DealerMaterial(const std::string &setup_root, const std::string &out_root,
    const QueryParams &p, uint32_t qid, uint32_t attempt, const uint8_t seed[16],
    double *gen_seconds);

// One server's read-only view of the corpus shares: mmaps
// <share_dir>/{E,B}.bin and optionally faults the pages in (untimed; call
// before READY).
class CorpusShares {
public:
    CorpusShares(uint32_t N, uint32_t m, const std::string &share_dir, int threads);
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
    uint32_t N_, m_;
    int threads_;
    int fd_e_ = -1, fd_b_ = -1;
    const uint64_t *E_ = nullptr;
    const uint64_t *B_ = nullptr;
};

}  // namespace p2rag
