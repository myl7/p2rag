// Batch two-server DPF-PIR: bucket assignment, layouts, cuckoo placement,
// the user's fetch flow, and the server's answer computation.

#include "pir.h"

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <openssl/sha.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <map>

#include "common.h"
#include "prng.h"

namespace p2rag {

// ---- bucket assignment ----

namespace {

// Layout cache for the user side (the server holds its layouts in
// PirService). Keyed by (N, B, salt).
std::map<std::string, PirLayout> &UserLayoutCache() {
    static std::map<std::string, PirLayout> cache;
    return cache;
}

std::string UserLayoutKey(uint32_t N, uint32_t B, const uint8_t salt[16]) {
    std::string key = std::to_string(N) + ":" + std::to_string(B) + ":";
    key.append((const char *)salt, 16);
    return key;
}

PirLayout &UserLayout(uint32_t N, uint32_t B, const uint8_t salt[16]) {
    std::map<std::string, PirLayout> &cache = UserLayoutCache();
    const std::string key = UserLayoutKey(N, B, salt);
    auto it = cache.find(key);
    if (it == cache.end()) it = cache.emplace(key, PirLayout::Build(N, B, salt)).first;
    return it->second;
}

constexpr uint32_t kLayoutMagic = 0x4c503250;  // "P2PL"
constexpr uint32_t kLayoutVersion = 1;

}  // namespace

void PirBucketsOf(uint64_t j, uint32_t B, const uint8_t salt[16], uint32_t out[3]) {
    uint8_t buf[24], digest[32];
    memcpy(buf, salt, 16);
    memcpy(buf + 16, &j, 8);
    SHA256(buf, sizeof(buf), digest);
    uint64_t w[3];
    memcpy(w, digest, 24);
    out[0] = (uint32_t)(w[0] % B);
    uint32_t b = (uint32_t)(w[1] % (B - 1));
    if (b >= out[0]) b++;
    out[1] = b;
    b = (uint32_t)(w[2] % (B - 2));
    const uint32_t x0 = out[0] < out[1] ? out[0] : out[1];
    const uint32_t x1 = out[0] < out[1] ? out[1] : out[0];
    if (b >= x0) b++;
    if (b >= x1) b++;
    out[2] = b;
}

// ---- layout ----

PirLayout PirLayout::Build(uint32_t N, uint32_t B, const uint8_t salt[16]) {
    PirLayout lay;
    lay.B = B;
    lay.counts.assign(B, 0);
    lay.offsets.assign(B + 1, 0);
    std::vector<uint32_t> assign((size_t)N * 3);
#pragma omp parallel for
    for (int64_t j = 0; j < (int64_t)N; j++)
        PirBucketsOf((uint64_t)j, B, salt, &assign[(size_t)j * 3]);
    for (size_t j = 0; j < (size_t)N * 3; j++) lay.counts[assign[j]]++;
    for (uint32_t b = 0; b < B; b++) lay.offsets[b + 1] = lay.offsets[b] + lay.counts[b];
    lay.docs.resize((size_t)N * 3);
    {
        std::vector<uint32_t> cursor(lay.offsets.begin(), lay.offsets.end() - 1);
        for (uint32_t j = 0; j < N; j++)
            for (int t = 0; t < 3; t++) {
                const uint32_t b = assign[(size_t)j * 3 + t];
                lay.docs[cursor[b]++] = j;
            }
    }
    // Bucket lists sorted by document index: the in-bucket position of a
    // document is its rank, the same value the user computes.
    lay.dom_bits.assign(B, 1);
#pragma omp parallel for
    for (int64_t b = 0; b < (int64_t)B; b++) {
        std::sort(lay.docs.begin() + lay.offsets[b], lay.docs.begin() + lay.offsets[b + 1]);
        int bits = 1;
        while ((1u << bits) < lay.counts[b]) bits++;
        lay.dom_bits[b] = bits;
    }
    return lay;
}

uint32_t PirLayout::PositionOf(uint32_t b, uint32_t j) const {
    const uint32_t *begin = docs.data() + offsets[b];
    const uint32_t *end = docs.data() + offsets[b + 1];
    return (uint32_t)(std::lower_bound(begin, end, j) - begin);
}

bool PirLayout::Save(const std::string &path, uint32_t N, const uint8_t salt[16]) const {
    const std::string tmp = path + ".tmp" + std::to_string(getpid());
    FILE *f = fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    const uint32_t hdr[4] = {kLayoutMagic, kLayoutVersion, N, B};
    bool ok = fwrite(hdr, sizeof(hdr), 1, f) == 1 && fwrite(salt, 16, 1, f) == 1 &&
        fwrite(counts.data(), 4, counts.size(), f) == counts.size() &&
        fwrite(docs.data(), 4, docs.size(), f) == docs.size();
    ok = fclose(f) == 0 && ok;
    // Rename last, so a reader never sees a partial file.
    if (ok) ok = rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) unlink(tmp.c_str());
    return ok;
}

bool PirLayout::Load(
    const std::string &path, uint32_t N, uint32_t B, const uint8_t salt[16], PirLayout *out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint32_t hdr[4];
    uint8_t fsalt[16];
    PirLayout lay;
    lay.B = B;
    lay.counts.resize(B);
    lay.docs.resize((size_t)N * 3);
    bool ok = fread(hdr, sizeof(hdr), 1, f) == 1 && fread(fsalt, 16, 1, f) == 1 &&
        hdr[0] == kLayoutMagic && hdr[1] == kLayoutVersion && hdr[2] == N && hdr[3] == B &&
        memcmp(fsalt, salt, 16) == 0 && fread(lay.counts.data(), 4, B, f) == B &&
        fread(lay.docs.data(), 4, lay.docs.size(), f) == lay.docs.size();
    fclose(f);
    if (!ok) return false;
    lay.offsets.assign(B + 1, 0);
    for (uint32_t b = 0; b < B; b++) lay.offsets[b + 1] = lay.offsets[b] + lay.counts[b];
    if (lay.offsets[B] != (uint32_t)lay.docs.size()) return false;
    lay.dom_bits.assign(B, 1);
    for (uint32_t b = 0; b < B; b++) {
        int bits = 1;
        while ((1u << bits) < lay.counts[b]) bits++;
        lay.dom_bits[b] = bits;
    }
    *out = std::move(lay);
    return true;
}

double PirPrepareUserLayout(
    uint32_t N, uint32_t B, const uint8_t salt[16], const std::string &cache_dir, bool *built) {
    const int64_t t0 = NowNs();
    std::map<std::string, PirLayout> &cache = UserLayoutCache();
    const std::string key = UserLayoutKey(N, B, salt);
    *built = false;
    if (cache.count(key) == 0) {
        PirLayout lay;
        std::string path;
        if (!cache_dir.empty()) {
            char hex[33];
            for (int i = 0; i < 16; i++) snprintf(hex + 2 * i, 3, "%02x", salt[i]);
            path = cache_dir + "/pirlayout-" + std::to_string(N) + "-" + std::to_string(B) + "-" +
                hex + ".bin";
        }
        if (path.empty() || !PirLayout::Load(path, N, B, salt, &lay)) {
            lay = PirLayout::Build(N, B, salt);
            *built = true;
            if (!path.empty() && !lay.Save(path, N, salt))
                fprintf(stderr, "cannot write the layout cache %s\n", path.c_str());
        }
        cache.emplace(key, std::move(lay));
    }
    return (double)(NowNs() - t0) / 1e6;
}

size_t PirRequestBytes(const PirLayout &lay) {
    size_t n = 4;
    for (uint32_t b = 0; b < lay.B; b++) n += DpfKeyBytes(lay.dom_bits[b]);
    return n;
}

// ---- cuckoo placement (exact bipartite matching) ----

namespace {

// Kuhn's algorithm: bucket b is matched to the index placed in it.
bool Augment(uint32_t idx, const std::vector<uint32_t> &cand, std::vector<uint8_t> &visited,
    std::vector<int32_t> &match) {
    for (uint32_t t = 0; t < 3; t++) {
        const uint32_t b = cand[(size_t)idx * 3 + t];
        if (visited[b]) continue;
        visited[b] = 1;
        if (match[b] < 0 || Augment((uint32_t)match[b], cand, visited, match)) {
            match[b] = (int32_t)idx;
            return true;
        }
    }
    return false;
}

}  // namespace

std::vector<uint32_t> PirPlace(const std::vector<uint32_t> &indices,
    const std::vector<uint32_t> &buckets_of, uint32_t B, std::vector<int32_t> *match) {
    match->assign(B, -1);
    std::vector<uint8_t> matched(indices.size(), 0);
    std::vector<uint8_t> visited(B);
    for (size_t i = 0; i < indices.size(); i++) {
        std::fill(visited.begin(), visited.end(), 0);
        if (Augment((uint32_t)i, buckets_of, visited, *match)) matched[i] = 1;
    }
    std::vector<uint32_t> unplaced;
    for (size_t i = 0; i < indices.size(); i++)
        if (!matched[i]) unplaced.push_back(indices[i]);
    return unplaced;
}

// ---- user side ----

bool PirFetch(uint32_t qid, uint32_t N, uint32_t doc_len, const uint8_t salt[16],
    const uint8_t seed[16], const std::vector<PirRow> &rows, Transport &s0, Transport &s1,
    std::vector<JsonlDoc> *docs_out, std::vector<uint32_t> *unplaced_out, PirTimings *tim,
    bool *refused_out) {
    docs_out->clear();
    unplaced_out->clear();
    if (refused_out) *refused_out = false;
    const uint32_t k = (uint32_t)rows.size();
    const uint32_t B = PirBucketsFor(k);
    const PirLayout &lay = UserLayout(N, B, salt);
    // Key generation time: placement, positions and the DPF keys.
    int64_t t0 = NowNs();
    std::vector<uint32_t> idx(k);
    for (uint32_t i = 0; i < k; i++) idx[i] = rows[i].j;
    std::vector<uint32_t> cand((size_t)k * 3);
    for (uint32_t i = 0; i < k; i++) PirBucketsOf(rows[i].j, B, salt, &cand[(size_t)i * 3]);
    std::vector<int32_t> match;
    *unplaced_out = PirPlace(idx, cand, B, &match);
    uint8_t pos_key[16], dpf_key[16];
    PrfStream::DeriveKey(seed, 1, pos_key);
    PrfStream::DeriveKey(seed, 2, dpf_key);

    // Position per bucket: the real in-bucket position for a used bucket,
    // a uniform random position for an empty one. Unplaced indices keep no
    // bucket (they are reported as local errors), and every unused or
    // unplaced bucket keeps its random position, so the request shape never
    // depends on the placement.
    std::vector<uint32_t> pos(B);
    {
        // Dummy positions are uniform over the whole domain [0, D), padding
        // included (D is a power of two, so masking is exact); this also
        // covers empty buckets.
        PrfStream rng(pos_key);
        for (uint32_t b = 0; b < B; b++) {
            const uint64_t dmask = ((uint64_t)1 << lay.dom_bits[b]) - 1;
            uint64_t raw = 0;
            rng.Bytes((uint64_t)b * 8, 8, (uint8_t *)&raw);
            pos[b] = (uint32_t)(raw & dmask);
        }
    }
    std::vector<int32_t> row_bucket(k, -1);
    for (uint32_t b = 0; b < B; b++) {
        const int32_t i = match[b];
        if (i >= 0) {
            row_bucket[i] = (int32_t)b;
            pos[b] = lay.PositionOf(b, idx[i]);
        }
    }

    // Key generation: one DPF key pair per bucket.
    const size_t req_bytes = PirRequestBytes(lay);
    std::vector<uint8_t> req(req_bytes), req1(req_bytes);
    memcpy(req.data(), &qid, 4);
    memcpy(req1.data(), &qid, 4);
    {
        PrfStream kseed(dpf_key);
        size_t off = 4;
        for (uint32_t b = 0; b < B; b++) {
            uint8_t seeds[32];
            kseed.Bytes((uint64_t)b * 32, 32, seeds);
            DpfGen(lay.dom_bits[b], pos[b], (const uint8_t (*)[16])seeds, req.data() + off,
                req1.data() + off);
            off += DpfKeyBytes(lay.dom_bits[b]);
        }
    }
    if (tim) tim->keygen_ms = (double)(NowNs() - t0) / 1e6;

    t0 = NowNs();
    s0.Send(kPhPir, req.data(), req.size());
    s1.Send(kPhPir, req1.data(), req1.size());
    uint8_t st0 = 255, st1 = 255;
    s0.Recv(kPhPir, &st0, 1);
    s1.Recv(kPhPir, &st1, 1);
    if (tim) tim->transfer_ms = (double)(NowNs() - t0) / 1e6;
    if (st0 != 0 || st1 != 0) {
        if (refused_out) *refused_out = true;
        return false;
    }
    const size_t row = (size_t)doc_len + 16;
    std::vector<uint8_t> blocks0((size_t)B * row), blocks1((size_t)B * row);
    t0 = NowNs();
    s0.Recv(kPhPir, blocks0.data(), blocks0.size());
    s1.Recv(kPhPir, blocks1.data(), blocks1.size());
    if (tim) tim->transfer_ms += (double)(NowNs() - t0) / 1e6;

    t0 = NowNs();
    for (uint32_t i = 0; i < k; i++) {
        const int32_t b = row_bucket[i];
        if (b < 0) continue;  // unplaced: reported as a local error
        std::vector<uint8_t> ct(row), pt(doc_len);
        for (size_t t = 0; t < row; t++)
            ct[t] = blocks0[(size_t)b * row + t] ^ blocks1[(size_t)b * row + t];
        uint8_t key[16];
        memcpy(key, &rows[i].k_lo, 8);
        memcpy(key + 8, &rows[i].k_hi, 8);
        if (!GcmDecrypt(key, rows[i].j, ct.data(), doc_len, pt.data())) {
            fprintf(stderr, "PIR: GCM tag failure for document %u (bucket %d, pos %u, count %u)\n",
                rows[i].j, (int)b, pos[b], lay.counts[b]);
            return false;
        }
        JsonlDoc doc;
        if (!DocUnpack(pt.data(), doc_len, &doc.id, &doc.text)) {
            fprintf(stderr, "PIR: malformed plaintext for document %u\n", rows[i].j);
            return false;
        }
        docs_out->push_back(doc);
    }
    if (tim) tim->decode_ms = (double)(NowNs() - t0) / 1e6;
    return unplaced_out->empty();
}

// ---- server side ----

struct PirService::Impl {
    int party = 0;
    uint32_t N = 0;
    const uint8_t *store = nullptr;  // mmap, N rows of doc_len + 16
    size_t store_bytes = 0;
    int fd = -1;
    uint8_t salt[16];
    std::map<uint32_t, PirLayout> layouts;
};

PirService::PirService(
    int party, const std::string &share_dir, uint32_t N, uint32_t doc_len, const uint8_t salt[16])
    : doc_len_(doc_len) {
    impl_ = new Impl;
    impl_->party = party;
    impl_->N = N;
    memcpy(impl_->salt, salt, 16);
    char path[512];
    snprintf(path, sizeof(path), "%s/store.bin", share_dir.c_str());
    impl_->fd = open(path, O_RDONLY);
    if (impl_->fd < 0) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    struct stat sb;
    if (fstat(impl_->fd, &sb) != 0) {
        fprintf(stderr, "cannot stat %s\n", path);
        exit(1);
    }
    impl_->store_bytes = (size_t)N * (doc_len + 16);
    if ((size_t)sb.st_size < impl_->store_bytes) {
        fprintf(stderr, "store %s truncated\n", path);
        exit(1);
    }
    impl_->store =
        (const uint8_t *)mmap(nullptr, impl_->store_bytes, PROT_READ, MAP_PRIVATE, impl_->fd, 0);
    if (impl_->store == MAP_FAILED) {
        fprintf(stderr, "cannot mmap %s\n", path);
        exit(1);
    }
    // Every class the table supports for N gets its layout now.
    const int64_t t0 = NowNs();
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = SelProfiles()[i];
        if (e.N != N) continue;
        const uint32_t B = PirBucketsFor(e.kmin);
        if (impl_->layouts.count(B) == 0)
            impl_->layouts.emplace(B, PirLayout::Build(N, B, impl_->salt));
    }
    layout_build_ms_ = (double)(NowNs() - t0) / 1e6;
}

size_t PirService::layout_count() const {
    return impl_->layouts.size();
}

size_t PirService::max_request_bytes() const {
    size_t mx = 0;
    for (const auto &kv : impl_->layouts) mx = std::max(mx, PirRequestBytes(kv.second));
    return mx;
}

PirService::~PirService() {
    if (impl_ == nullptr) return;
    if (impl_->store != nullptr) munmap((void *)impl_->store, impl_->store_bytes);
    if (impl_->fd >= 0) close(impl_->fd);
    delete impl_;
}

const PirLayout &PirService::LayoutFor(uint32_t k) const {
    const uint32_t B = PirBucketsFor(k);
    auto it = impl_->layouts.find(B);
    if (it == impl_->layouts.end())
        it = impl_->layouts.emplace(B, PirLayout::Build(impl_->N, B, impl_->salt)).first;
    return it->second;
}

namespace {

// Cumulative key offset of bucket b inside a request buffer.
std::vector<size_t> KeyOffsets(const PirLayout &lay) {
    std::vector<size_t> off(lay.B + 1, 4);
    for (uint32_t b = 0; b < lay.B; b++) off[b + 1] = off[b] + DpfKeyBytes(lay.dom_bits[b]);
    return off;
}

}  // namespace

bool PirService::AnswerFrom(const uint8_t *req, size_t req_len, uint32_t k, Transport &user,
    int64_t *answer_ns, int64_t *bytes_out) {
    const PirLayout &lay = LayoutFor(k);
    const std::vector<size_t> koff = KeyOffsets(lay);
    if (req_len != koff[lay.B]) {
        // A malformed batch is refused with the status byte; the connection
        // stays in sync (the frame was read whole).
        fprintf(stderr, "PIR request size %zu, want %zu: refused\n", req_len, koff[lay.B]);
        uint8_t refuse = 1;
        user.Send(kPhPir, &refuse, 1);
        return false;
    }
    const size_t row = (size_t)doc_len_ + 16;
    const int party = impl_->party;
    const uint8_t *store = impl_->store;
    std::vector<uint8_t> blocks((size_t)lay.B * row);
    int64_t t0 = NowNs();
#pragma omp parallel
    {
        // Per-thread scratch for the full-domain evaluation (the wrapper
        // writes one share byte per point).
        std::vector<uint8_t> shares;
        uint8_t *blk = nullptr;
#pragma omp for schedule(dynamic, 4)
        for (int64_t b = 0; b < (int64_t)lay.B; b++) {
            const int bits = lay.dom_bits[b];
            const size_t dom = (size_t)1 << bits;
            const uint32_t n = lay.counts[b];
            shares.assign(dom, 0);
            DpfEvalAllBytes(bits, party, req + koff[b], shares.data());
            blk = blocks.data() + (size_t)b * row;
            memset(blk, 0, row);
            // The share bytes sum to 1{x = alpha} in Z_{2^8}; the low bit
            // of each party's share is its selection mask, so the two
            // blocks XOR to the selected row. The answer covers the whole
            // domain: positions n..D-1 are padding entries, all-zero
            // ciphertexts, whose XOR contribution is zero, so only the n
            // stored rows are read.
            for (uint32_t x = 0; x < n; x++) {
                if ((shares[x] & 1) == 0) continue;
                const uint8_t *src = store + (size_t)lay.docs[lay.offsets[b] + x] * row;
                for (size_t t = 0; t < row; t++) blk[t] ^= src[t];
            }
        }
    }
    if (answer_ns) *answer_ns = NowNs() - t0;
    uint8_t ok = 0;
    user.Send(kPhPir, &ok, 1);
    user.Send(kPhPir, blocks.data(), blocks.size());
    if (bytes_out) *bytes_out = (int64_t)((size_t)lay.B * row + 1);
    return true;
}

}  // namespace p2rag
