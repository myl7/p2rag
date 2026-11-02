// Batch two-server DPF-PIR for the ciphertext store: cuckoo-hashed bucket
// layouts, the user's fetch flow, and the server's answer path.
//
// Batching: 3 public hash functions map every document to a distinct
// 3-subset of [B] buckets (B per k class from profiles/pir_buckets.json);
// every document is listed in all 3 of its buckets, so a server touches
// about 3N store rows per query independent of k. The user places its k
// indices into buckets by an exact bipartite matching (augmenting paths)
// and sends one DPF key per bucket to each server: the real in-bucket
// position for a used bucket, a random position for an empty one. With
// these B the placement failure probability is below 2^-40 for every k of
// each class; there is never a second batch. On failure the user still
// sends the same B keys (random positions for the unplaced indices) and
// reports a local error for the unplaced documents.
//
// A server answers exactly one batch per accepted query, bound to its qid;
// a batch for any other qid, a second batch for the same qid, or a batch
// after a rejected query is refused with a status byte and the connection
// stays in sync.
//
// Wire formats (phase kPhPir on the user connection):
//   request: [qid u32][B DPF keys, the public size of each bucket's domain]
//   reply:   [status u8][on ok: B blocks of L + 16 bytes]

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "dcf_wrap.h"
#include "profiles.h"
#include "store.h"
#include "transport.h"

namespace p2rag {

// The distinct 3-subset of [0, B) assigned to document j, from a salted
// SHA-256: h1 mod B, h2 mod (B - 1), h3 mod (B - 2), each skipping the
// buckets already chosen (a uniform 3-subset).
void PirBucketsOf(uint64_t j, uint32_t B, const uint8_t salt[16], uint32_t out[3]);

// The public bucket layout of one (N, k class): per bucket the sorted list
// of its documents, the domain width, and prefix offsets into a flat
// index array. Identical on both servers and recomputable by the user
// from (N, B, salt) alone.
struct PirLayout {
    uint32_t B = 0;
    std::vector<uint32_t> counts;  // documents per bucket
    // Per bucket: the DPF domain is D = 2^dom_bits with dom_bits =
    // max(1, ceil(log2(max(1, n)))) for n entries (the DPF needs at least
    // one bit, so D = 2 for n <= 1). Positions n..D-1 are padding entries,
    // all-zero ciphertexts.
    std::vector<int> dom_bits;
    std::vector<uint32_t> offsets;  // prefix sums, B + 1 entries
    std::vector<uint32_t> docs;     // concatenated sorted bucket lists
    static PirLayout Build(uint32_t N, uint32_t B, const uint8_t salt[16]);
    // In-bucket position of document j in bucket b (j must be in b).
    uint32_t PositionOf(uint32_t b, uint32_t j) const;
    // On-disk form: header (magic, version, N, B, salt), counts, docs.
    // Load returns false unless the file holds exactly this (N, B, salt).
    bool Save(const std::string &path, uint32_t N, const uint8_t salt[16]) const;
    static bool Load(
        const std::string &path, uint32_t N, uint32_t B, const uint8_t salt[16], PirLayout *out);
};

// Prepares the user's layout of (N, B, salt) in the in-memory cache that
// PirFetch uses: loads <cache_dir>/pirlayout-<N>-<B>-<salt hex>.bin when it
// holds this layout, otherwise builds the layout and writes that file
// (with an empty cache_dir it only builds). Returns the time spent in ms;
// *built tells whether the layout was built.
double PirPrepareUserLayout(
    uint32_t N, uint32_t B, const uint8_t salt[16], const std::string &cache_dir, bool *built);

// Request size of a layout: qid plus one key per bucket.
size_t PirRequestBytes(const PirLayout &lay);

// Places indices into their candidate buckets by an exact bipartite
// matching (Kuhn's augmenting paths). match[b] receives the index placed
// in bucket b or -1. Returns the list of unplaced indices (empty with
// probability >= 1 - 2^-40 for honest queries).
std::vector<uint32_t> PirPlace(const std::vector<uint32_t> &indices,
    const std::vector<uint32_t> &buckets_of /* 3 per index, row-major */, uint32_t B,
    std::vector<int32_t> *match);

// One user-side released row (index, key, composite key) as in F3.
struct PirRow {
    uint32_t j;
    uint64_t k_lo, k_hi;
    uint64_t w;
};

// User-side PIR timings (ms).
struct PirTimings {
    double keygen_ms = 0, transfer_ms = 0, decode_ms = 0;
};

// Builds and sends the batch for the given rows on both user connections,
// then reads, combines and decrypts the answers. seed is fresh secret user
// randomness for this batch: it derives the DPF root seeds and the random
// positions of the unused buckets. Unplaced indices are fetched at random
// positions and reported in *unplaced_out. For every successfully fetched
// row, docs_out receives the decrypted document (id, text). Returns false
// on a refused batch, a GCM tag failure (a wrong key or a corrupted
// answer), or any unplaced index.
bool PirFetch(uint32_t qid, uint32_t N, uint32_t doc_len, const uint8_t salt[16],
    const uint8_t seed[16], const std::vector<PirRow> &rows, Transport &s0, Transport &s1,
    std::vector<JsonlDoc> *docs_out, std::vector<uint32_t> *unplaced_out, PirTimings *tim,
    bool *refused_out);

// Server-side PIR state: the store mapping and the per-class layouts.
class PirService {
public:
    // Maps <share_dir>/store.bin (N rows of doc_len + 16 bytes), this
    // server's own copy of the ciphertext store, and builds the layout of
    // every k class the profile table supports for N, so no query pays
    // for a layout.
    PirService(int party, const std::string &share_dir, uint32_t N, uint32_t doc_len,
        const uint8_t salt[16]);
    ~PirService();
    PirService(const PirService &) = delete;
    PirService &operator=(const PirService &) = delete;

    const PirLayout &LayoutFor(uint32_t k) const;
    uint32_t doc_len() const {
        return doc_len_;
    }
    // Time spent building the layouts at construction (ms) and their count.
    double layout_build_ms() const {
        return layout_build_ms_;
    }
    size_t layout_count() const;
    // Largest request size over the layouts built at construction.
    size_t max_request_bytes() const;
    size_t answer_bytes(uint32_t k) const {
        return (size_t)LayoutFor(k).B * (doc_len_ + 16);
    }

    // Computes the B answer blocks for an already-read, qid-validated
    // request of the class of k and sends them (status byte then blocks).
    // answer_ns receives the compute time, bytes_out the answer size. A
    // request whose size is not the class's request size gets the refusal
    // status byte instead, and the call returns false.
    bool AnswerFrom(const uint8_t *req, size_t req_len, uint32_t k, Transport &user,
        int64_t *answer_ns, int64_t *bytes_out);

private:
    struct Impl;
    mutable Impl *impl_ = nullptr;
    uint32_t doc_len_ = 0;
    double layout_build_ms_ = 0;
};

}  // namespace p2rag
