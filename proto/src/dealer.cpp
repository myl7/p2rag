// Trusted dealer: corpus setup and per-attempt material generation.

#include "dealer.h"

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <numeric>
#include <random>

#include <functional>

#include "prng.h"

namespace p2rag {

namespace {

constexpr uint32_t kMetaMagic = 0x4d455450;  // "PTFM"
// Domain label "p2rag-query": per-query material keys derive from it, so
// two queries (or two attempts of one query) never share masks or
// permutations.
constexpr uint32_t kQueryDomain = 0x50325251;  // "P2RQ"
// Words per shuffled element: composite key, index, K0, K1.
constexpr size_t kElemWords = 4;

inline uint64_t DomMask(int in_bits) {
    return in_bits >= 63 ? ~0ull : ((1ull << (in_bits + 1)) - 1);
}

// Slot mask of level lvl: level 1's slots are the shuffled positions
// (position masks); later levels use their compact-slot masks.
inline const uint64_t &SlotMask(
    const std::vector<uint64_t> *lc, const std::vector<uint64_t> &pos, int lvl, uint32_t i) {
    return lvl == 0 ? pos[i] : lc[lvl][i];
}

void GenKeyPairs(uint8_t *k0s, uint8_t *k1s, size_t base, size_t n, const uint64_t *rho,
    const uint8_t pool_seed[16], int in_bits) {
    // Generates keys [base, base+n) into k0s/k1s (n * KeyEntryBytes each),
    // using stream offsets keyed by the absolute index so any chunking is
    // deterministic.
    const size_t ke = KeyEntryBytes(in_bits);
    const uint64_t mask_dom = DomMask(in_bits);
    const uint64_t mask_low = (1ull << in_bits) - 1;
#pragma omp parallel
    {
        PrfStream prf(pool_seed);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < (int64_t)n; i++) {
            uint8_t seeds[32];
            prf.Bytes((uint64_t)(base + (size_t)i) * 32, 32, seeds);
            uint64_t r = rho[base + (size_t)i] & mask_dom;
            uint32_t rhoH = (uint32_t)(r >> in_bits);
            uint64_t rhoL = r & mask_low;
            uint32_t beta = rhoH ? 0xffffffffu : 1u;
            uint8_t *k0 = k0s + (size_t)i * ke;
            uint8_t *k1 = k1s + (size_t)i * ke;
            DcfGenW(in_bits, rhoL, beta, (const uint8_t (*)[16])seeds, k0, k1);
            uint32_t h0;
            memcpy(&h0, seeds + 16, 4);
            memcpy(k0 + DcfKeyBytesW(in_bits), &h0, 4);
            uint32_t h1 = rhoH - h0;
            memcpy(k1 + DcfKeyBytesW(in_bits), &h1, 4);
        }
    }
}

// Streaming pool writer: chunked generation + immediate pwrite so peak RAM
// stays at two chunk buffers regardless of pool size.
void WriteKeyPool(int fd0, int fd1, size_t off0, size_t n, const uint64_t *rho,
    const uint8_t pool_seed[16], size_t *peak_bytes, int in_bits) {
    constexpr size_t kChunk = 1 << 16;
    const size_t ke = KeyEntryBytes(in_bits);
    // Buffers sized to the smaller of the chunk and the pool: std::vector
    // zero-initializes, and a fixed 64K-key chunk is ~200 MB at the wide
    // key sizes, which dwarfed small-N dealer passes.
    const size_t cap = std::min(kChunk, n);
    if (cap == 0) return;
    std::vector<uint8_t> c0(cap * ke), c1(cap * ke);
    *peak_bytes = std::max(*peak_bytes, 2 * c0.size());
    for (size_t base = 0; base < n; base += kChunk) {
        size_t cnt = std::min(kChunk, n - base);
        GenKeyPairs(c0.data(), c1.data(), base, cnt, rho, pool_seed, in_bits);
        ssize_t rc;
        rc = pwrite(fd0, c0.data(), cnt * ke, (off_t)(off0 + base * ke));
        rc = pwrite(fd1, c1.data(), cnt * ke, (off_t)(off0 + base * ke));
        (void)rc;
    }
}

void PwriteAll(int fd, const void *buf, size_t len, size_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t rc = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (rc <= 0) {
            fprintf(stderr, "pwrite failed: %s\n", strerror(errno));
            exit(1);
        }
        done += (size_t)rc;
    }
}

void RandPerm(uint32_t n, const uint8_t seed[16], std::vector<uint32_t> *pi) {
    uint8_t sd[16];
    PrfStream(seed).Bytes(0, 16, sd);
    uint64_t sd64[2];
    memcpy(sd64, sd, 16);
    std::mt19937_64 rng(sd64[0] ^ (sd64[1] << 21));
    pi->resize(n);
    std::iota(pi->begin(), pi->end(), 0u);
    for (uint32_t i = n; i > 1; i--) {
        uint32_t j = (uint32_t)(rng() % i);
        std::swap((*pi)[i - 1], (*pi)[j]);
    }
}

// Uniform masks over Z_{2^(in_bits+1)}.
void MaskPool(
    const uint8_t seed[16], uint32_t label, size_t n, int in_bits, std::vector<uint64_t> *vals) {
    uint8_t sub[16];
    PrfStream::DeriveKey(seed, label, sub);
    vals->resize(n);
    if (n > 0) PrfStream(sub).Bytes(0, n * 8, (uint8_t *)vals->data());
    const uint64_t mask = DomMask(in_bits);
    for (auto &v : *vals) v &= mask;
}

void WriteMeta(const std::string &dir, const SetupMeta &meta) {
    std::vector<uint8_t> buf(4 + 4 + 4 + 4 + 4 + 4 + 16 + 16 + 16 + 16 + 64);
    uint32_t magic = kMetaMagic;
    memcpy(buf.data(), &magic, 4);
    memcpy(buf.data() + 4, &meta.par.N, 4);
    memcpy(buf.data() + 8, &meta.par.m, 4);
    memcpy(buf.data() + 12, &meta.ties, 4);
    memcpy(buf.data() + 16, &meta.doc_len, 4);
    // 4 bytes reserved (offset 20).
    memcpy(buf.data() + 24, meta.seed_x, 16);
    memcpy(buf.data() + 40, meta.seed_b0, 16);
    memcpy(buf.data() + 56, meta.seed_b1, 16);
    memcpy(buf.data() + 72, meta.pir_salt, 16);
    memcpy(buf.data() + 88, meta.prg_state, 64);
    WriteFileBytes(dir + "/meta.bin", buf.data(), buf.size());
}

const uint64_t *MapRo(const std::string &path, size_t expect, int *fd) {
    *fd = open(path.c_str(), O_RDONLY);
    if (*fd < 0) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    void *p = mmap(nullptr, expect, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "cannot mmap %s\n", path.c_str());
        exit(1);
    }
    return (const uint64_t *)p;
}

}  // namespace

void EnsureDcfInit(const SetupMeta &meta) {
    static bool done = false;
    if (!done) {
        // meta.prg_state is 64 bytes = 4 AES-128 keys for the DCF PRG.
        DcfInit(reinterpret_cast<const uint8_t (*)[16]>(meta.prg_state));
        done = true;
    }
}

SetupMeta LoadSetupMeta(const std::string &dir) {
    std::string data = ReadFileBytes(dir + "/meta.bin", 4096);
    if (data.size() < 152) {
        fprintf(stderr, "bad setup meta size in %s\n", dir.c_str());
        exit(1);
    }
    SetupMeta meta;
    uint32_t magic = 0;
    memcpy(&magic, data.data(), 4);
    if (magic != kMetaMagic) {
        fprintf(stderr, "bad setup meta magic in %s\n", dir.c_str());
        exit(1);
    }
    memcpy(&meta.par.N, data.data() + 4, 4);
    memcpy(&meta.par.m, data.data() + 8, 4);
    memcpy(&meta.ties, data.data() + 12, 4);
    memcpy(&meta.doc_len, data.data() + 16, 4);
    memcpy(meta.seed_x, data.data() + 24, 16);
    memcpy(meta.seed_b0, data.data() + 40, 16);
    memcpy(meta.seed_b1, data.data() + 56, 16);
    memcpy(meta.pir_salt, data.data() + 72, 16);
    memcpy(meta.prg_state, data.data() + 88, 64);
    return meta;
}

void RandomPermutation(uint32_t n, const uint8_t seed[16], std::vector<uint32_t> *pi) {
    RandPerm(n, seed, pi);
}

// Writes X.bin and the per-server E/B share files from a row source,
// chunked: the full X never needs to live in RAM at once.
void WriteShareFiles(const std::string &dir, const SetupMeta &meta,
    const std::function<void(uint32_t, uint64_t *)> &row_of) {
    const uint32_t N = meta.par.N, m = meta.par.m;
    const char *names[5] = {"/X.bin", "/s0/E.bin", "/s1/E.bin", "/s0/B.bin", "/s1/B.bin"};
    int fds[5];
    for (int i = 0; i < 5; i++) {
        std::string p = dir + names[i];
        fds[i] = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fds[i] < 0) {
            fprintf(stderr, "cannot create %s\n", p.c_str());
            exit(1);
        }
    }
    const size_t rows_per_chunk = 128;
#pragma omp parallel
    {
        std::vector<uint64_t> x((size_t)rows_per_chunk * m), b0((size_t)rows_per_chunk * m),
            b1((size_t)rows_per_chunk * m), e((size_t)rows_per_chunk * m);
        PrfStream s0(meta.seed_b0), s1(meta.seed_b1);
#pragma omp for schedule(static)
        for (int64_t chunk = 0; chunk < (int64_t)((N + rows_per_chunk - 1) / rows_per_chunk);
            chunk++) {
            size_t r0 = (size_t)chunk * rows_per_chunk;
            size_t nr = std::min<size_t>(rows_per_chunk, N - r0);
            size_t words = nr * m;
            s0.Bytes((uint64_t)r0 * m * 8, words * 8, (uint8_t *)b0.data());
            s1.Bytes((uint64_t)r0 * m * 8, words * 8, (uint8_t *)b1.data());
            for (size_t j = 0; j < nr; j++) {
                row_of((uint32_t)(r0 + j), &x[j * m]);
                for (uint32_t t = 0; t < m; t++)
                    e[j * m + t] = x[j * m + t] - b0[j * m + t] - b1[j * m + t];
            }
            // pwrite at absolute offsets: threads write disjoint ranges, no
            // ordering hazard.
            ssize_t rc;
            rc = pwrite(fds[0], x.data(), words * 8, (off_t)(r0 * m * 8));
            rc = pwrite(fds[1], e.data(), words * 8, (off_t)(r0 * m * 8));
            rc = pwrite(fds[2], e.data(), words * 8, (off_t)(r0 * m * 8));
            rc = pwrite(fds[3], b0.data(), words * 8, (off_t)(r0 * m * 8));
            rc = pwrite(fds[4], b1.data(), words * 8, (off_t)(r0 * m * 8));
            (void)rc;
        }
    }
    for (int i = 0; i < 5; i++) close(fds[i]);
}

// Fresh 128-bit document keys K_j, written as word-wise additive shares,
// and the per-server ciphertext stores (identical content).
void WriteKeysAndStore(const std::string &dir, const uint8_t seed[16], uint32_t N, uint32_t doc_len,
    const std::function<void(uint32_t, JsonlDoc *)> &doc_of, bool truncate, size_t *truncated_out) {
    std::vector<uint64_t> kv((size_t)N * 2), k0((size_t)N * 2), k1((size_t)N * 2);
    {
        uint8_t kseed[16];
        PrfStream::DeriveKey(seed, 7, kseed);
        PrfStream(kseed).Bytes(0, (size_t)N * 2 * 8, (uint8_t *)kv.data());
        std::vector<uint64_t> r((size_t)N * 2);
        PrfStream::DeriveKey(seed, 8, kseed);
        PrfStream(kseed).Bytes(0, (size_t)N * 2 * 8, (uint8_t *)r.data());
        for (size_t i = 0; i < (size_t)N * 2; i++) {
            k0[i] = r[i];
            k1[i] = kv[i] - r[i];
        }
    }
    WriteFileBytes(dir + "/s0/K.bin", k0.data(), (size_t)N * 16);
    WriteFileBytes(dir + "/s1/K.bin", k1.data(), (size_t)N * 16);

    const size_t row = StoreRowBytes(doc_len);
    const char *paths[2] = {"s0/store.bin", "s1/store.bin"};
    int fds[2];
    for (int i = 0; i < 2; i++) {
        std::string p = dir + "/" + paths[i];
        fds[i] = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fds[i] < 0) {
            fprintf(stderr, "cannot create %s\n", p.c_str());
            exit(1);
        }
    }
    size_t truncated = 0;
    long pack_failed = -1;
    const size_t rows_per_chunk = 256;
#pragma omp parallel reduction(+ : truncated)
    {
        std::vector<uint8_t> pt(doc_len), ct(row);
        JsonlDoc doc;
#pragma omp for schedule(static)
        for (int64_t c = 0; c < (int64_t)((N + rows_per_chunk - 1) / rows_per_chunk); c++) {
            size_t r0 = (size_t)c * rows_per_chunk;
            size_t nr = std::min<size_t>(rows_per_chunk, N - r0);
            for (size_t j = 0; j < nr; j++) {
                const uint32_t idx = (uint32_t)(r0 + j);
                bool was_trunc = false;
                if (doc_of) {
                    doc_of(idx, &doc);
                    if (!DocPack(doc.id, doc.text, doc_len, truncate, &pt, &was_trunc)) {
                        // Record and fail after the region: exiting inside
                        // the parallel section is not safe.
#pragma omp critical
                        {
                            if (pack_failed < 0) pack_failed = (long)idx;
                        }
                        continue;
                    }
                } else {
                    uint8_t tseed[16];
                    PrfStream::DeriveKey(seed, 10, tseed);
                    // Synthetic documents: no id, a deterministic random text
                    // that fills the plaintext.
                    PrfStream::DeriveKey(tseed, idx, tseed);
                    std::string text;
                    GenSyntheticText(tseed, doc_len - kDocHeaderBytes, &text);
                    DocPack("", text, doc_len, false, &pt, &was_trunc);
                }
                if (was_trunc) truncated++;
                uint8_t key[16];
                memcpy(key, &kv[(size_t)idx * 2], 8);
                memcpy(key + 8, &kv[(size_t)idx * 2 + 1], 8);
                GcmEncrypt(key, idx, pt.data(), doc_len, ct.data());
                ssize_t rc;
                rc = pwrite(fds[0], ct.data(), row, (off_t)((size_t)idx * row));
                rc = pwrite(fds[1], ct.data(), row, (off_t)((size_t)idx * row));
                (void)rc;
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        if (fsync(fds[i]) != 0) {
            fprintf(stderr, "fsync failed\n");
            exit(1);
        }
        close(fds[i]);
    }
    if (pack_failed >= 0) {
        fprintf(
            stderr, "document %ld does not fit doc_len %u; use --truncate\n", pack_failed, doc_len);
        exit(1);
    }
    if (truncated_out) *truncated_out = truncated;
}

void DealerSetup(const std::string &dir, uint32_t N, uint32_t m, int ties, uint32_t doc_len,
    const uint8_t seed[16]) {
    if (ties && N < 64) {
        fprintf(stderr, "tie mode needs N >= 64\n");
        exit(1);
    }
    if (doc_len < kDocHeaderBytes) {
        fprintf(stderr, "doc length must be at least %zu\n", kDocHeaderBytes);
        exit(1);
    }
    mkdir(dir.c_str(), 0755);
    mkdir((dir + "/s0").c_str(), 0755);
    mkdir((dir + "/s1").c_str(), 0755);
    SetupMeta meta;
    meta.par.N = N;
    meta.par.m = m;
    meta.ties = (uint32_t)ties;
    meta.doc_len = doc_len;
    PrfStream::DeriveKey(seed, 1, meta.seed_x);
    PrfStream::DeriveKey(seed, 2, meta.seed_b0);
    PrfStream::DeriveKey(seed, 3, meta.seed_b1);
    uint8_t prg_seed[16];
    PrfStream::DeriveKey(seed, 4, prg_seed);
    PrfStream(prg_seed).Bytes(0, 64, meta.prg_state);
    PrfStream::DeriveKey(seed, 11, meta.pir_salt);
    WriteMeta(dir, meta);

    // Tie modes: 1 = N/64 distinct (cyclic), 2 = N/16 distinct (cyclic),
    // 3 = every value exactly twice (pairs, doc = j/2).
    const uint32_t group = ties == 3 ? (N + 1) / 2 : ties == 2 ? N / 16 : N / 64;
    WriteShareFiles(dir, meta, [&](uint32_t j, uint64_t *x) {
        uint32_t doc = ties == 0 ? j : ties == 3 ? j / 2 : j % group;
        uint8_t rk[16];
        PrfStream::DeriveKey(meta.seed_x, doc, rk);
        GenQueryFixed(rk, m, x);
    });
    WriteKeysAndStore(dir, seed, N, doc_len, nullptr, false, nullptr);
}

void DealerImport(const std::string &dir, const std::string &emb_path, const std::string &docs_path,
    uint32_t doc_len, bool truncate, const uint8_t seed[16], size_t *truncated_out) {
    std::vector<float> emb;
    uint32_t n = 0, m = 0;
    if (!LoadFloatMatrix(emb_path, &emb, &n, &m)) exit(1);
    if (m != kEmbdim) {
        fprintf(stderr, "embedding width %u, want %u\n", m, kEmbdim);
        exit(1);
    }
    if (doc_len < kDocHeaderBytes) {
        fprintf(stderr, "doc length must be at least %zu\n", kDocHeaderBytes);
        exit(1);
    }
    std::vector<JsonlDoc> docs;
    {
        std::string data = ReadFileBytes(docs_path, (size_t)8 << 30);
        size_t start = 0;
        while (start < data.size()) {
            size_t end = data.find('\n', start);
            if (end == std::string::npos) end = data.size();
            if (end > start) {
                docs.emplace_back();
                if (!ParseJsonlDoc(data.substr(start, end - start), &docs.back())) {
                    fprintf(stderr, "malformed document line %zu\n", docs.size());
                    exit(1);
                }
            }
            start = end + 1;
        }
    }
    if (docs.size() != n) {
        fprintf(stderr, "%zu documents for %u embeddings: counts must match\n", docs.size(), n);
        exit(1);
    }

    // Random label: permute first, then everything downstream (X rows,
    // keys, ciphertexts) is indexed by the permuted position.
    std::vector<uint32_t> pi;
    {
        uint8_t perm_seed[16];
        PrfStream::DeriveKey(seed, 9, perm_seed);
        RandomPermutation(n, perm_seed, &pi);
    }
    const uint32_t N = n;
    std::vector<uint64_t> xq((size_t)N * m);
#pragma omp parallel for
    for (int64_t j = 0; j < (int64_t)N; j++) {
        std::vector<double> row(m);
        const float *src = emb.data() + (size_t)pi[j] * m;
        double norm = 0;
        for (uint32_t t = 0; t < m; t++) norm += (double)src[t] * src[t];
        if (norm == 0) {
            fprintf(stderr, "embedding %u is all zeros\n", pi[j]);
            exit(1);
        }
        for (uint32_t t = 0; t < m; t++) row[t] = src[t];
        QuantizeUnit(row.data(), m, &xq[(size_t)j * m]);
    }

    mkdir(dir.c_str(), 0755);
    mkdir((dir + "/s0").c_str(), 0755);
    mkdir((dir + "/s1").c_str(), 0755);
    SetupMeta meta;
    meta.par.N = N;
    meta.par.m = m;
    meta.ties = 0;
    meta.doc_len = doc_len;
    PrfStream::DeriveKey(seed, 1, meta.seed_x);
    PrfStream::DeriveKey(seed, 2, meta.seed_b0);
    PrfStream::DeriveKey(seed, 3, meta.seed_b1);
    uint8_t prg_seed[16];
    PrfStream::DeriveKey(seed, 4, prg_seed);
    PrfStream(prg_seed).Bytes(0, 64, meta.prg_state);
    PrfStream::DeriveKey(seed, 11, meta.pir_salt);
    WriteMeta(dir, meta);
    WriteShareFiles(
        dir, meta, [&](uint32_t j, uint64_t *x) { memcpy(x, &xq[(size_t)j * m], (size_t)m * 8); });
    WriteKeysAndStore(
        dir, seed, N, doc_len, [&](uint32_t j, JsonlDoc *doc) { *doc = docs[pi[j]]; }, truncate,
        truncated_out);
    // The data owner keeps the map from the released index to the source
    // id (written once at import; not read by the servers).
    {
        FILE *f = fopen((dir + "/owner_map.jsonl").c_str(), "w");
        if (f == nullptr) {
            fprintf(stderr, "cannot create owner map\n");
            exit(1);
        }
        for (uint32_t j = 0; j < N; j++)
            fprintf(f, "{\"j\":%u,\"id\":\"%s\"}\n", j, JsonEscape(docs[pi[j]].id).c_str());
        fclose(f);
    }
}

void RegenerateX(const SetupMeta &meta, int ties, std::vector<uint64_t> *x) {
    uint32_t N = meta.par.N, m = meta.par.m;
    uint32_t group = ties == 3 ? (N + 1) / 2 : ties == 2 ? N / 16 : N / 64;
    x->assign((size_t)N * m, 0);
#pragma omp parallel for
    for (int64_t j = 0; j < (int64_t)N; j++) {
        uint32_t doc = ties == 0 ? (uint32_t)j
            : ties == 3          ? (uint32_t)(j / 2)
                                 : (uint32_t)(j % group);
        uint8_t rk[16];
        PrfStream::DeriveKey(meta.seed_x, doc, rk);
        GenQueryFixed(rk, m, x->data() + (size_t)j * m);
    }
}

void DealerMaterial(const std::string &dir, const QueryParams &p, uint32_t qid, uint32_t attempt,
    const uint8_t base_seed[16], double *gen_seconds) {
    // Every pool and both shuffle permutations below derive from a
    // (seed, qid, attempt)-bound subkey ("p2rag-query"), so a restart gets
    // fresh masks and a fresh shuffle (independent overflow), and two
    // queries never share position masks or permutations (cross-query
    // difference leakage).
    uint8_t seed[16];
    {
        uint8_t dom[16];
        PrfStream::DeriveKey(base_seed, kQueryDomain, dom);
        PrfStream(dom).Bytes(((uint64_t)qid * 64 + attempt) * 16, 16, seed);
    }
    const int in_bits = p.InBits();
    const uint64_t mask_dom = DomMask(in_bits);
    // Profile sanity: each level's input capacity must at least hold its
    // sample (true for every table profile; forced test capacities too).
    for (int lvl = 1; lvl < 3; lvl++)
        if (p.LevelIn(lvl) < p.lvl_m[lvl]) {
            fprintf(stderr, "invalid params: level %d input cap %u < sample %u\n", lvl,
                p.LevelIn(lvl), p.lvl_m[lvl]);
            exit(1);
        }
    int64_t t0 = NowNs();
    SetupMeta meta = LoadSetupMeta(dir);
    EnsureDcfInit(meta);
    const uint32_t N = p.N;
    MaterialCounts c = MaterialCounts::For(p);
    MaterialLayout lay = MaterialLayoutFor(p, 0);
    uint8_t sub[16];

    // Streaming: two pre-sized files; only small sections and one chunk of
    // keys per pool ever live in RAM.
    char path0[512], path1[512];
    snprintf(path0, sizeof(path0), "%s/s0/q%ua%u.bin", dir.c_str(), qid, attempt);
    snprintf(path1, sizeof(path1), "%s/s1/q%ua%u.bin", dir.c_str(), qid, attempt);
    int fd0 = open(path0, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int fd1 = open(path1, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd0 < 0 || fd1 < 0) {
        fprintf(stderr, "cannot create query material files\n");
        exit(1);
    }
    if (ftruncate(fd0, (off_t)lay.total) != 0 || ftruncate(fd1, (off_t)lay.total) != 0) {
        fprintf(stderr, "cannot size query material files\n");
        exit(1);
    }
    size_t peak_bytes = 0;
    MaterialHeader h = {};
    h.magic = kMaterialMagic;
    h.version = kMaterialVersion;
    h.N = N;
    // The material serves every k of the generation k's profile class.
    {
        const SelProfileEntry *e = FindProfile(p.N, p.k);
        h.kmin = e->kmin;
        h.kmax = e->kmax;
    }
    h.n_levels = 3;
    h.qid = qid;
    h.attempt = attempt;
    h.b_bits = (uint32_t)p.IdxBits();
    h.in_bits = (uint32_t)in_bits;
    h.eps = p.eps;
    h.z = p.z;
    for (int l = 0; l < 3; l++) {
        h.lvl_type[l] = (uint32_t)p.lvl_type[l];
        h.lvl_m[l] = p.lvl_m[l];
        h.caps[l] = p.caps[l];
    }
    PwriteAll(fd0, &h, sizeof(h), 0);
    h.party = 1;
    PwriteAll(fd1, &h, sizeof(h), 0);

    // Mask pools (full values kept for key derivation; shares per party).
    std::vector<uint64_t> pos, fm;
    std::vector<uint64_t> lp[3], lc[3];
    MaskPool(seed, 0xA0, N, in_bits, &pos);
    for (int lvl = 0; lvl < 3; lvl++) {
        MaskPool(seed, (uint32_t)(0xA1 + 2 * lvl), PivotSlots(p.lvl_type[lvl]), in_bits, &lp[lvl]);
        if (lvl > 0) MaskPool(seed, (uint32_t)(0xA7 + lvl), p.LevelIn(lvl), in_bits, &lc[lvl]);
    }
    MaskPool(seed, 0xA9, p.F(), in_bits, &fm);
    // Shuffle correlations.
    const size_t V4 = kElemWords * (size_t)N;
    std::vector<uint64_t> A1(V4), R1(V4), A2(V4), R2(V4), B1(V4), B2(V4);
    std::vector<uint32_t> pi0, pi1;
    {
        PrfStream::DeriveKey(seed, 0xB0, sub);
        PrfStream st(sub);
        st.Bytes(0, V4 * 8, (uint8_t *)A1.data());
        st.Bytes(V4 * 8, V4 * 8, (uint8_t *)R1.data());
        st.Bytes(2 * V4 * 8, V4 * 8, (uint8_t *)A2.data());
        st.Bytes(3 * V4 * 8, V4 * 8, (uint8_t *)R2.data());
    }
    {
        uint8_t s0[16], s1k[16];
        PrfStream::DeriveKey(seed, 0xB1, s0);
        PrfStream::DeriveKey(seed, 0xB2, s1k);
        RandPerm(N, s0, &pi0);
        RandPerm(N, s1k, &pi1);
    }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)N; i++) {
        uint32_t src0 = pi0[i], src1 = pi1[i];
        for (size_t w = 0; w < kElemWords; w++) {
            B1[kElemWords * (size_t)i + w] =
                A1[kElemWords * (size_t)src0 + w] - R1[kElemWords * (size_t)i + w];
            B2[kElemWords * (size_t)i + w] =
                A2[kElemWords * (size_t)src1 + w] - R2[kElemWords * (size_t)i + w];
        }
    }
    {
        // Party 0 block [B1|A2|R2|pi0]; party 1 [A1|R1|B2|pi1].
        std::vector<uint64_t> blk0(3 * V4 + (N + 1) / 2 + 1);
        std::vector<uint64_t> blk1(blk0.size());
        memcpy(blk0.data(), B1.data(), V4 * 8);
        memcpy(blk0.data() + V4, A2.data(), V4 * 8);
        memcpy(blk0.data() + 2 * V4, R2.data(), V4 * 8);
        memcpy((uint8_t *)blk0.data() + 3 * V4 * 8, pi0.data(), (size_t)N * 4);
        memcpy(blk1.data(), A1.data(), V4 * 8);
        memcpy(blk1.data() + V4, R1.data(), V4 * 8);
        memcpy(blk1.data() + 2 * V4, B2.data(), V4 * 8);
        memcpy((uint8_t *)blk1.data() + 3 * V4 * 8, pi1.data(), (size_t)N * 4);
        peak_bytes = std::max(peak_bytes, 2 * blk0.size() * 8);
        PwriteAll(fd0, blk0.data(), lay.shuf_bytes, lay.off_shuf);
        PwriteAll(fd1, blk1.data(), lay.shuf_bytes, lay.off_shuf);
    }

    // Dot correlations [a] and [Ba].
    std::vector<uint64_t> a0(kEmbdim), a1(kEmbdim), avec(kEmbdim);
    {
        PrfStream::DeriveKey(seed, 0xC0, sub);
        PrfStream st(sub);
        st.Bytes(0, kEmbdim * 8, (uint8_t *)a0.data());
        st.Bytes(kEmbdim * 8, kEmbdim * 8, (uint8_t *)a1.data());
    }
    for (int t = 0; t < kEmbdim; t++) avec[t] = a0[t] + a1[t];
    PwriteAll(fd0, a0.data(), kEmbdim * 8, lay.off_a);
    PwriteAll(fd1, a1.data(), kEmbdim * 8, lay.off_a);
    std::vector<uint64_t> ba0(N), ba1(N);
    {
#pragma omp parallel
        {
            std::vector<uint64_t> lb0(kEmbdim), lb1(kEmbdim);
            PrfStream s0(meta.seed_b0), s1(meta.seed_b1);
#pragma omp for schedule(static)
            for (int64_t j = 0; j < (int64_t)N; j++) {
                s0.Bytes((uint64_t)j * kEmbdim * 8, kEmbdim * 8, (uint8_t *)lb0.data());
                s1.Bytes((uint64_t)j * kEmbdim * 8, kEmbdim * 8, (uint8_t *)lb1.data());
                uint64_t acc0 = 0, acc1 = 0;
                for (int t = 0; t < kEmbdim; t++) {
                    acc0 += lb0[t] * avec[t];
                    acc1 += lb1[t] * avec[t];
                }
                ba0[j] = acc0;
                ba1[j] = acc1;
            }
        }
    }
    peak_bytes = std::max(peak_bytes, 2 * ba0.size() * 8);
    PwriteAll(fd0, ba0.data(), (size_t)N * 8, lay.off_ba);
    PwriteAll(fd1, ba1.data(), (size_t)N * 8, lay.off_ba);

    // Mask share sections: share splits derived from one PRG stream. Pools
    // in order: pos, lp[0..2], lc[1..2], f.
    {
        const std::vector<uint64_t> *pools[7] = {&pos, &lp[0], &lp[1], &lp[2], &lc[1], &lc[2], &fm};
        const size_t ns[7] = {(size_t)N, (size_t)PivotSlots(p.lvl_type[0]),
            (size_t)PivotSlots(p.lvl_type[1]), (size_t)PivotSlots(p.lvl_type[2]),
            (size_t)p.LevelIn(1), (size_t)p.LevelIn(2), (size_t)p.F()};
        const size_t offs[7] = {lay.off_pos_masks, lay.off_l_piv[0], lay.off_l_piv[1],
            lay.off_l_piv[2], lay.off_l_cm[1], lay.off_l_cm[2], lay.off_f_masks};
        size_t total_sh = 0;
        for (int q = 0; q < 7; q++) total_sh += ns[q];
        std::vector<uint64_t> sh_stream(total_sh);
        {
            uint8_t sub16[16];
            PrfStream::DeriveKey(seed, 0xD0, sub16);
            if (total_sh > 0) PrfStream(sub16).Bytes(0, total_sh * 8, (uint8_t *)sh_stream.data());
        }
        size_t off = 0;
        for (int q = 0; q < 7; q++) {
            std::vector<uint64_t> sh0(ns[q]), sh1(ns[q]);
            peak_bytes = std::max(peak_bytes, 2 * ns[q] * 8);
            for (size_t i = 0; i < ns[q]; i++) {
                uint64_t s0v = sh_stream[off + i] & mask_dom;
                uint64_t s1v = ((*pools[q])[i] - s0v) & mask_dom;
                sh0[i] = s0v;
                sh1[i] = s1v;
            }
            if (ns[q] > 0) {
                PwriteAll(fd0, sh0.data(), ns[q] * 8, offs[q]);
                PwriteAll(fd1, sh1.data(), ns[q] * 8, offs[q]);
            }
            off += ns[q];
        }
    }

    // Key pools: rho values derived from the mask values.
    for (int lvl = 0; lvl < 3; lvl++) {
        const uint32_t m = p.lvl_m[lvl];
        const uint32_t in = p.LevelIn(lvl);
        const int type = p.lvl_type[lvl];
        const uint64_t stride = CandStride(type, m);
        // Sample all-pairs, canonical slot-pair order.
        {
            std::vector<uint64_t> rho(c.n_samp_keys[lvl]);
#pragma omp parallel for schedule(static)
            for (int64_t a = 0; a < (int64_t)m; a++)
                for (uint32_t b = a + 1; b < m; b++)
                    rho[PairIdx(a, b, m)] =
                        (SlotMask(lc, pos, lvl, a) - SlotMask(lc, pos, lvl, b)) & mask_dom;
            PrfStream::DeriveKey(seed, (uint32_t)(0xE0 + 2 * lvl), sub);
            WriteKeyPool(fd0, fd1, lay.off_l_skeys[lvl], c.n_samp_keys[lvl], rho.data(), sub,
                &peak_bytes, in_bits);
        }
        // Candidate keys: (non-sample slot cc, pivot q) for P levels with the
        // pivot FIRST (rho = pivot mask - slot mask); (sample s first, slot cc)
        // for F levels.
        {
            std::vector<uint64_t> rho(c.n_cand_keys[lvl]);
#pragma omp parallel for schedule(static)
            for (int64_t cc = 0; cc < (int64_t)(in - m); cc++)
                for (uint64_t j = 0; j < stride; j++) {
                    uint64_t d;
                    if (type == kLvlF)
                        d = SlotMask(lc, pos, lvl, j) - SlotMask(lc, pos, lvl, m + cc);
                    else d = lp[lvl][j] - SlotMask(lc, pos, lvl, m + cc);
                    rho[(size_t)cc * stride + j] = d & mask_dom;
                }
            PrfStream::DeriveKey(seed, (uint32_t)(0xE1 + 2 * lvl), sub);
            WriteKeyPool(fd0, fd1, lay.off_l_ckeys[lvl], c.n_cand_keys[lvl], rho.data(), sub,
                &peak_bytes, in_bits);
        }
    }
    // Final all-pairs keys.
    {
        std::vector<uint64_t> rho(c.n_final_keys);
        const uint32_t fcap = p.F();
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < (int64_t)fcap; a++)
            for (uint32_t b = a + 1; b < fcap; b++)
                rho[PairIdx(a, b, fcap)] = (fm[a] - fm[b]) & mask_dom;
        PrfStream::DeriveKey(seed, 0xE6, sub);
        WriteKeyPool(
            fd0, fd1, lay.off_f_keys, c.n_final_keys, rho.data(), sub, &peak_bytes, in_bits);
    }

    // Query-validity section. The dot product opens x = p - a, so
    // p_n in [-2^16, 2^16] is the arc [L_n, U_n) of Z_{2^64} with
    // L_n = -a_n - 2^16 and U_n = -a_n + 2^16 + 1, and the norm check opens
    // v = ||p||^2 + r, so ||p||^2 <= T is the arc [r, r + T + 1). Each arc
    // gets two plain 64-bit keys (beta = 1) plus a wrap-constant share
    // c = 1{L > U}; the servers' shares sum to the arc indicator. Also
    // written: the shares of s_a = sum a_n^2 (each server computes its
    // share of ||p||^2 = sum x_n^2 + 2 sum x_n a_n + s_a locally) and of
    // the fresh norm-opening mask r.
    {
        const size_t kb64 = DcfKeyBytesW(64);
        const size_t nv = c.n_valid_keys;  // 2(m + 1)
        uint64_t r_mask = 0;
        std::vector<uint64_t> alpha(nv);
        {
            // Share-split stream: r, r0, s_a0, then one c0 per arc
            // (m coordinate arcs + the norm arc).
            const size_t n_arcs = (size_t)kEmbdim + 1;
            std::vector<uint64_t> head(4);
            std::vector<uint32_t> c0(n_arcs), c1(n_arcs);
            PrfStream::DeriveKey(seed, 0xC1, sub);
            PrfStream st(sub);
            st.Bytes(0, 4 * 8, (uint8_t *)head.data());
            st.Bytes(4 * 8, n_arcs * 4, (uint8_t *)c0.data());
            r_mask = head[0];
            const uint64_t r1 = r_mask - head[1];
            uint64_t sa = 0;
            for (int t = 0; t < kEmbdim; t++) sa += avec[t] * avec[t];
            const uint64_t sa1 = sa - head[2];
            for (int n = 0; n < kEmbdim; n++) {
                const uint64_t neg_a = 0 - avec[n];
                alpha[2 * n] = neg_a + kCoordBound + 1;  // U_n
                alpha[2 * n + 1] = neg_a - kCoordBound;  // L_n
            }
            alpha[2 * kEmbdim] = r_mask + kNormBoundSq + 1;  // U_norm
            alpha[2 * kEmbdim + 1] = r_mask;                 // L_norm
            for (size_t i = 0; i < n_arcs; i++)
                c1[i] = (uint32_t)(alpha[2 * i + 1] > alpha[2 * i]) - c0[i];
            PwriteAll(fd0, &head[2], 8, lay.off_valid_sa);
            PwriteAll(fd1, &sa1, 8, lay.off_valid_sa);
            PwriteAll(fd0, &head[1], 8, lay.off_valid_r);
            PwriteAll(fd1, &r1, 8, lay.off_valid_r);
            PwriteAll(fd0, c0.data(), n_arcs * 4, lay.off_valid_c);
            PwriteAll(fd1, c1.data(), n_arcs * 4, lay.off_valid_c);
        }
        // Key pairs, seeds from a dedicated pool stream keyed by index.
        std::vector<uint8_t> k0s(nv * kb64), k1s(nv * kb64);
        {
            uint8_t pool_seed[16];
            PrfStream::DeriveKey(seed, 0xC2, pool_seed);
#pragma omp parallel
            {
                PrfStream prf(pool_seed);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < (int64_t)nv; i++) {
                    uint8_t seeds[32];
                    prf.Bytes((uint64_t)i * 32, 32, seeds);
                    DcfGenW(64, alpha[i], 1u, (const uint8_t (*)[16])seeds,
                        k0s.data() + (size_t)i * kb64, k1s.data() + (size_t)i * kb64);
                }
            }
        }
        peak_bytes = std::max(peak_bytes, 2 * k0s.size());
        PwriteAll(fd0, k0s.data(), k0s.size(), lay.off_valid_keys);
        PwriteAll(fd1, k1s.data(), k1s.size(), lay.off_valid_keys);
    }

    if (fsync(fd0) != 0 || fsync(fd1) != 0) {
        fprintf(stderr, "fsync failed\n");
        exit(1);
    }
    close(fd0);
    close(fd1);
    fprintf(stderr,
        "[query material dealer] N=%u k=%u keys=%zu peak scratch ~%.2f GB "
        "(tmpfs %.2f GB/server)\n",
        N, p.k, c.total_keys(), (double)peak_bytes / 1073741824.0,
        (double)lay.total / 1073741824.0);
    if (gen_seconds) *gen_seconds = (double)(NowNs() - t0) / 1e9;
}

CorpusShares::CorpusShares(
    int party, uint32_t N, uint32_t m, const std::string &setup_dir, int threads)
    : party_(party), N_(N), m_(m), threads_(threads) {
    omp_set_num_threads(threads_);
    size_t bytes = (size_t)N_ * m_ * 8;
    std::string sdir = setup_dir + "/s" + std::to_string(party);
    E_ = MapRo(sdir + "/E.bin", bytes, &fd_e_);
    B_ = MapRo(sdir + "/B.bin", bytes, &fd_b_);
}

CorpusShares::~CorpusShares() {
    size_t bytes = (size_t)N_ * m_ * 8;
    munmap((void *)E_, bytes);
    munmap((void *)B_, bytes);
    if (fd_e_ >= 0) close(fd_e_);
    if (fd_b_ >= 0) close(fd_b_);
}

void CorpusShares::Pretouch() {
    size_t bytes = (size_t)N_ * m_ * 8;
    const size_t page = 4096;
#pragma omp parallel for schedule(static)
    for (int64_t off = 0; off < (int64_t)bytes; off += (int64_t)page)
        if (*(volatile const uint64_t *)((const uint8_t *)E_ + off) == 0xdeadbeef)
            fprintf(stderr, "unreachable\n");
#pragma omp parallel for schedule(static)
    for (int64_t off = 0; off < (int64_t)bytes; off += (int64_t)page)
        if (*(volatile const uint64_t *)((const uint8_t *)B_ + off) == 0xdeadbeef)
            fprintf(stderr, "unreachable\n");
}

}  // namespace p2rag
