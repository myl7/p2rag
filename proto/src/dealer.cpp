// Dealer preprocessing and honest-owner corpus setup.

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

#include <functional>

#include "prng.h"

namespace p2rag {

namespace {

constexpr uint32_t kPublicMagic = 0x42503250;  // "P2PB"
constexpr uint32_t kDealerMagic = 0x32443250;  // "P2D2"
constexpr size_t kPublicBytes = 100;
constexpr size_t kDealerBytes = 36;
constexpr size_t kOwnerMaskBytes = kPublicBytes + 32;
// Words per shuffled element: composite key, index, K0, K1.
constexpr size_t kElemWords = 4;

// Every derivation label for setup and material generation. Setup labels
// use the corresponding owner or dealer seed, query labels the attempt seed; each pool
// and each share split has its own label, so no two of them ever read the
// same stream.
enum DealerLabel : uint32_t {
    // Setup (master seed).
    kLblSeedX = 1,
    kLblSeedB0 = 2,
    kLblSeedB1 = 3,
    kLblPrgState = 4,
    kLblDocKeys = 7,
    kLblDocKeyShare = 8,
    kLblImportPerm = 9,
    kLblSynthText = 10,
    kLblPirSalt = 11,
    // Domain "p2rag-query" (material master seed): the attempt seed is
    // DeriveKey(DeriveKey(DeriveKey(seed, kLblQueryDomain), qid), attempt).
    kLblQueryDomain = 0x50325251,  // "P2RQ"
    // Query (attempt seed): mask values.
    kLblPosMask = 0x100,
    kLblPivMask0,
    kLblPivMask1,
    kLblPivMask2,
    kLblCmpMask1,
    kLblCmpMask2,
    kLblFinalMask,
    // Share splits of the mask pools (server 0's share).
    kLblPosMaskShare,
    kLblPivMaskShare0,
    kLblPivMaskShare1,
    kLblPivMaskShare2,
    kLblCmpMaskShare1,
    kLblCmpMaskShare2,
    kLblFinalMaskShare,
    // Shuffle correlation.
    kLblShufA1,
    kLblShufR1,
    kLblShufA2,
    kLblShufR2,
    kLblShufPerm0,
    kLblShufPerm1,
    // Dot-product correlation.
    kLblDotA0,
    kLblDotA1,
    kLblBaShare,
    // Comparison key pools: FSS root seeds, and server 0's share of each
    // key's high part rho_H.
    kLblSampKeys0,
    kLblSampKeys1,
    kLblSampKeys2,
    kLblCandKeys0,
    kLblCandKeys1,
    kLblCandKeys2,
    kLblFinalKeys,
    kLblSampHShare0,
    kLblSampHShare1,
    kLblSampHShare2,
    kLblCandHShare0,
    kLblCandHShare1,
    kLblCandHShare2,
    kLblFinalHShare,
    // Query-validity section.
    kLblNormMask,
    kLblNormMaskShare,
    kLblSaShare,
    kLblWrapShare,
    kLblValidKeys,
};

constexpr uint32_t kAllLabels[] = {kLblSeedX, kLblSeedB0, kLblSeedB1, kLblPrgState, kLblDocKeys,
    kLblDocKeyShare, kLblImportPerm, kLblSynthText, kLblPirSalt, kLblQueryDomain, kLblPosMask,
    kLblPivMask0, kLblPivMask1, kLblPivMask2, kLblCmpMask1, kLblCmpMask2, kLblFinalMask,
    kLblPosMaskShare, kLblPivMaskShare0, kLblPivMaskShare1, kLblPivMaskShare2, kLblCmpMaskShare1,
    kLblCmpMaskShare2, kLblFinalMaskShare, kLblShufA1, kLblShufR1, kLblShufA2, kLblShufR2,
    kLblShufPerm0, kLblShufPerm1, kLblDotA0, kLblDotA1, kLblBaShare, kLblSampKeys0, kLblSampKeys1,
    kLblSampKeys2, kLblCandKeys0, kLblCandKeys1, kLblCandKeys2, kLblFinalKeys, kLblSampHShare0,
    kLblSampHShare1, kLblSampHShare2, kLblCandHShare0, kLblCandHShare1, kLblCandHShare2,
    kLblFinalHShare, kLblNormMask, kLblNormMaskShare, kLblSaShare, kLblWrapShare, kLblValidKeys};

constexpr bool LabelsDistinct() {
    const size_t n = sizeof(kAllLabels) / sizeof(kAllLabels[0]);
    for (size_t i = 0; i < n; i++)
        for (size_t j = i + 1; j < n; j++)
            if (kAllLabels[i] == kAllLabels[j]) return false;
    return true;
}
static_assert(LabelsDistinct(), "dealer derivation labels must be distinct");

// Key usage: every AES key below is either a derivation parent (Derive,
// StreamWords and PrfStream::DeriveKey: inputs are labels or indices) or a
// CTR stream key (PrfStream: inputs are block counters), never both,
// because DeriveKey's input for label 0 equals the CTR block of counter 0.
// Parents: the master seed, the material master seed, the query-domain
// key, the per-qid key, the attempt seed, seed_x, the synthetic-text key.
// Stream keys: the derived pool/share/permutation/key-seed subkeys, the B
// seeds, the PRG-state key, the per-document X and text keys.
void Derive(const uint8_t key[16], DealerLabel label, uint8_t out[16]) {
    PrfStream::DeriveKey(key, (uint32_t)label, out);
}

// n words of the stream of `label` under key.
void StreamWords(const uint8_t key[16], DealerLabel label, size_t n, uint64_t *out) {
    if (n == 0) return;
    uint8_t sub[16];
    Derive(key, label, sub);
    PrfStream(sub).Bytes(0, n * 8, (uint8_t *)out);
}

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
    const uint8_t pool_seed[16], const uint8_t share_seed[16], int in_bits) {
    // Generates keys [base, base+n) into k0s/k1s (n * KeyEntryBytes each),
    // using stream offsets keyed by the absolute index so any chunking is
    // deterministic. The FSS root seeds come from pool_seed's stream; the
    // share h0 of the high part rho_H comes from share_seed's stream, which
    // is independent of every root seed (party 1's key holds its root
    // seed, so h0 must not be computable from it).
    const size_t ke = KeyEntryBytes(in_bits);
    const uint64_t mask_dom = DomMask(in_bits);
    const uint64_t mask_low = (1ull << in_bits) - 1;
#pragma omp parallel
    {
        PrfStream prf(pool_seed);
        PrfStream hsh(share_seed);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < (int64_t)n; i++) {
            const uint64_t idx = (uint64_t)(base + (size_t)i);
            uint8_t seeds[32];
            prf.Bytes(idx * 32, 32, seeds);
            uint64_t r = rho[idx] & mask_dom;
            uint32_t rhoH = (uint32_t)(r >> in_bits);
            uint64_t rhoL = r & mask_low;
            uint32_t beta = rhoH ? 0xffffffffu : 1u;
            uint8_t *k0 = k0s + (size_t)i * ke;
            uint8_t *k1 = k1s + (size_t)i * ke;
            DcfGenW(in_bits, rhoL, beta, (const uint8_t (*)[16])seeds, k0, k1);
            uint8_t hb[16];
            hsh.Bytes(idx * 16, 16, hb);
            uint32_t h0;
            memcpy(&h0, hb, 4);
            memcpy(k0 + DcfKeyBytesW(in_bits), &h0, 4);
            uint32_t h1 = rhoH - h0;
            memcpy(k1 + DcfKeyBytesW(in_bits), &h1, 4);
        }
    }
}

// Streaming pool writer: chunked generation + immediate pwrite so peak RAM
// stays at two chunk buffers regardless of pool size. The pool's seed and
// share streams derive from the attempt seed under their own labels.
void WriteKeyPool(int fd0, int fd1, size_t off0, size_t n, const uint64_t *rho,
    const uint8_t attempt_seed[16], DealerLabel key_label, DealerLabel share_label,
    size_t *peak_bytes, int in_bits) {
    constexpr size_t kChunk = 1 << 16;
    const size_t ke = KeyEntryBytes(in_bits);
    // Buffers sized to the smaller of the chunk and the pool: std::vector
    // zero-initializes, and a fixed 64K-key chunk is ~200 MB at the wide
    // key sizes, which dwarfed small-N dealer passes.
    const size_t cap = std::min(kChunk, n);
    if (cap == 0) return;
    uint8_t pool_seed[16], share_seed[16];
    Derive(attempt_seed, key_label, pool_seed);
    Derive(attempt_seed, share_label, share_seed);
    std::vector<uint8_t> c0(cap * ke), c1(cap * ke);
    *peak_bytes = std::max(*peak_bytes, 2 * c0.size());
    for (size_t base = 0; base < n; base += kChunk) {
        size_t cnt = std::min(kChunk, n - base);
        GenKeyPairs(c0.data(), c1.data(), base, cnt, rho, pool_seed, share_seed, in_bits);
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
    pi->resize(n);
    std::iota(pi->begin(), pi->end(), 0u);
    if (n < 2) return;
    // Fisher-Yates over the AES-CTR stream of seed. Each index in [0, i)
    // comes from a 64-bit word by rejection: words at or above the largest
    // multiple of i below 2^64 are skipped, so j = u mod i is exactly
    // uniform. The buffer holds about one word per step.
    PrfStream st(seed);
    const size_t buf_words = std::min<size_t>(4096, (size_t)n + 16);
    std::vector<uint64_t> buf(buf_words);
    size_t used = buf_words;
    uint64_t off = 0;
    auto next = [&]() {
        if (used == buf_words) {
            st.Bytes(off, buf_words * 8, (uint8_t *)buf.data());
            off += buf_words * 8;
            used = 0;
        }
        return buf[used++];
    };
    for (uint32_t i = n; i > 1; i--) {
        const uint64_t rem = (UINT64_MAX % i + 1) % i;  // 2^64 mod i
        uint64_t u;
        do u = next();
        while (u > UINT64_MAX - rem);
        const uint32_t j = (uint32_t)(u % i);
        std::swap((*pi)[i - 1], (*pi)[j]);
    }
}

// Uniform masks over Z_{2^(in_bits+1)} from the stream of label.
void MaskPool(
    const uint8_t seed[16], DealerLabel label, size_t n, int in_bits, std::vector<uint64_t> *vals) {
    vals->resize(n);
    StreamWords(seed, label, n, vals->data());
    const uint64_t mask = DomMask(in_bits);
    for (auto &v : *vals) v &= mask;
}

void WritePublicMeta(const std::string &dir, const SetupMeta &meta) {
    std::vector<uint8_t> buf(kPublicBytes, 0);
    uint32_t magic = kPublicMagic;
    memcpy(buf.data(), &magic, 4);
    memcpy(buf.data() + 4, &meta.par.N, 4);
    memcpy(buf.data() + 8, &meta.par.m, 4);
    memcpy(buf.data() + 12, &meta.doc_len, 4);
    // 4 bytes reserved (offset 16).
    memcpy(buf.data() + 20, meta.pir_salt, 16);
    memcpy(buf.data() + 36, meta.prg_state, 64);
    WriteFileBytes(PublicMetaPath(dir), buf.data(), buf.size());
}

void WriteDealerSecrets(const std::string &dir, const DealerSecrets &sec) {
    std::vector<uint8_t> buf(kDealerBytes, 0);
    uint32_t magic = kDealerMagic;
    memcpy(buf.data(), &magic, 4);
    memcpy(buf.data() + 4, sec.seed_b0, 16);
    memcpy(buf.data() + 20, sec.seed_b1, 16);
    WriteFileBytes(DealerPrivateDir(dir) + "/dealer.bin", buf.data(), buf.size());
}

// Derives only public parameters and B seeds from the dealer seed.
void InitSetup(const std::string &dir, uint32_t N, uint32_t m, uint32_t doc_len,
    const uint8_t seed[16], SetupMeta *meta, DealerSecrets *sec) {
    if (access((DealerPrivateDir(dir) + "/X.bin").c_str(), F_OK) == 0 ||
        access((DealerPrivateDir(dir) + "/owner_map.jsonl").c_str(), F_OK) == 0) {
        fprintf(stderr,
            "legacy setup at %s contains owner data; keep it private and "
            "create a fresh setup directory\n",
            dir.c_str());
        exit(1);
    }
    mkdir(dir.c_str(), 0755);
    mkdir(ServerDir(dir, 0).c_str(), 0755);
    mkdir(ServerDir(dir, 1).c_str(), 0755);
    mkdir(DealerPrivateDir(dir).c_str(), 0700);
    meta->par.N = N;
    meta->par.m = m;
    meta->doc_len = doc_len;
    uint8_t prg_seed[16];
    Derive(seed, kLblPrgState, prg_seed);
    PrfStream(prg_seed).Bytes(0, 64, meta->prg_state);
    Derive(seed, kLblPirSalt, meta->pir_salt);
    Derive(seed, kLblSeedB0, sec->seed_b0);
    Derive(seed, kLblSeedB1, sec->seed_b1);
    WritePublicMeta(dir, *meta);
    WriteDealerSecrets(dir, *sec);
}

void CheckDocLen(uint32_t doc_len) {
    if (doc_len < kDocHeaderBytes) {
        fprintf(stderr, "doc length must be at least %zu\n", kDocHeaderBytes);
        exit(1);
    }
    // The GCM argument assumes whole 16-byte blocks and no wrap of the
    // 32-bit block counter (at most 2^36 - 32 bytes; a u32 length never
    // reaches it, the check documents the bound).
    if (doc_len % 16 != 0) {
        fprintf(stderr, "doc length %u is not a multiple of 16 bytes\n", doc_len);
        exit(1);
    }
    if ((uint64_t)doc_len > (1ull << 36) - 32) {
        fprintf(stderr, "doc length %u exceeds 2^36 - 32 bytes\n", doc_len);
        exit(1);
    }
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

std::string PublicMetaPath(const std::string &root) {
    return root + "/public.bin";
}

std::string ServerDir(const std::string &root, int party) {
    return root + "/s" + std::to_string(party);
}

std::string DealerPrivateDir(const std::string &root) {
    return root + "/dealer";
}

std::string OwnerPrivateDir(const std::string &root) {
    return root + "/owner";
}

void EnsureDcfInit(const SetupMeta &meta) {
    static bool done = false;
    if (!done) {
        // meta.prg_state is 64 bytes = 4 AES-128 keys for the DCF PRG.
        DcfInit(reinterpret_cast<const uint8_t (*)[16]>(meta.prg_state));
        done = true;
    }
}

SetupMeta LoadPublicMeta(const std::string &path) {
    std::string data = ReadFileBytes(path, 4096);
    uint32_t magic = 0;
    if (data.size() >= 4) memcpy(&magic, data.data(), 4);
    if (data.size() != kPublicBytes || magic != kPublicMagic) {
        fprintf(stderr, "bad public parameter file %s\n", path.c_str());
        exit(1);
    }
    SetupMeta meta;
    memcpy(&meta.par.N, data.data() + 4, 4);
    memcpy(&meta.par.m, data.data() + 8, 4);
    memcpy(&meta.doc_len, data.data() + 12, 4);
    memcpy(meta.pir_salt, data.data() + 20, 16);
    memcpy(meta.prg_state, data.data() + 36, 64);
    return meta;
}

DealerSecrets LoadDealerSecrets(const std::string &root) {
    const std::string path = DealerPrivateDir(root) + "/dealer.bin";
    std::string data = ReadFileBytes(path, 4096);
    uint32_t magic = 0;
    if (data.size() >= 4) memcpy(&magic, data.data(), 4);
    if (data.size() != kDealerBytes || magic != kDealerMagic) {
        fprintf(stderr, "bad dealer secrets file %s\n", path.c_str());
        exit(1);
    }
    DealerSecrets sec;
    memcpy(sec.seed_b0, data.data() + 4, 16);
    memcpy(sec.seed_b1, data.data() + 20, 16);
    return sec;
}

void RandomPermutation(uint32_t n, const uint8_t seed[16], std::vector<uint32_t> *pi) {
    RandPerm(n, seed, pi);
}

// Writes owner/X.bin and the per-server E files from a row
// source, chunked: the full X never needs to live in RAM at once.
void WriteShareFiles(const std::string &dir, const SetupMeta &meta, const DealerSecrets &sec,
    const std::function<void(uint32_t, uint64_t *)> &row_of) {
    const uint32_t N = meta.par.N, m = meta.par.m;
    const std::string paths[3] = {OwnerPrivateDir(dir) + "/X.bin", ServerDir(dir, 0) + "/E.bin",
        ServerDir(dir, 1) + "/E.bin"};
    int fds[3];
    for (int i = 0; i < 3; i++) {
        const std::string &p = paths[i];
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
        PrfStream s0(sec.seed_b0), s1(sec.seed_b1);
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
            (void)rc;
        }
    }
    for (int i = 0; i < 3; i++) close(fds[i]);
}

// Fresh 128-bit document keys K_j, written as word-wise additive shares,
// and the per-server ciphertext stores (identical content).
void WriteKeysAndStore(const std::string &dir, const uint8_t seed[16], uint32_t N, uint32_t doc_len,
    const std::function<void(uint32_t, JsonlDoc *)> &doc_of, bool truncate, size_t *truncated_out) {
    std::vector<uint64_t> kv((size_t)N * 2), k0((size_t)N * 2), k1((size_t)N * 2);
    {
        StreamWords(seed, kLblDocKeys, (size_t)N * 2, kv.data());
        std::vector<uint64_t> r((size_t)N * 2);
        StreamWords(seed, kLblDocKeyShare, (size_t)N * 2, r.data());
        for (size_t i = 0; i < (size_t)N * 2; i++) {
            k0[i] = r[i];
            k1[i] = kv[i] - r[i];
        }
    }
    WriteFileBytes(ServerDir(dir, 0) + "/K.bin", k0.data(), (size_t)N * 16);
    WriteFileBytes(ServerDir(dir, 1) + "/K.bin", k1.data(), (size_t)N * 16);

    const size_t row = StoreRowBytes(doc_len);
    int fds[2];
    for (int i = 0; i < 2; i++) {
        std::string p = ServerDir(dir, i) + "/store.bin";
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
                    Derive(seed, kLblSynthText, tseed);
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

void WriteSyntheticCorpus(const std::string &dir, const SetupMeta &meta, const DealerSecrets &sec,
    int ties, const uint8_t seed[16]) {
    const uint32_t N = meta.par.N, m = meta.par.m, doc_len = meta.doc_len;
    if (ties && N < 64) {
        fprintf(stderr, "tie mode needs N >= 64\n");
        exit(1);
    }
    CheckDocLen(doc_len);
    uint8_t seed_x[16];
    Derive(seed, kLblSeedX, seed_x);

    // Tie modes: 1 = N/64 distinct (cyclic), 2 = N/16 distinct (cyclic),
    // 3 = every value exactly twice (pairs, doc = j/2).
    const uint32_t group = ties == 3 ? (N + 1) / 2 : ties == 2 ? N / 16 : N / 64;
    WriteShareFiles(dir, meta, sec, [&](uint32_t j, uint64_t *x) {
        uint32_t doc = ties == 0 ? j : ties == 3 ? j / 2 : j % group;
        uint8_t rk[16];
        PrfStream::DeriveKey(seed_x, doc, rk);
        GenQueryFixed(rk, m, x);
    });
    WriteKeysAndStore(dir, seed, N, doc_len, nullptr, false, nullptr);
}

void WriteImportedCorpus(const std::string &dir, const SetupMeta &meta, const DealerSecrets &sec,
    const std::string &emb_path, const std::string &docs_path, bool truncate,
    const uint8_t seed[16], size_t *truncated_out) {
    const uint32_t doc_len = meta.doc_len;
    std::vector<float> emb;
    uint32_t n = 0, m = 0;
    if (!LoadFloatMatrix(emb_path, &emb, &n, &m)) exit(1);
    if (m != meta.par.m || n != meta.par.N) {
        fprintf(stderr, "embedding shape %u x %u does not match public %u x %u\n", n, m, meta.par.N,
            meta.par.m);
        exit(1);
    }
    CheckDocLen(doc_len);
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
        Derive(seed, kLblImportPerm, perm_seed);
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

    WriteShareFiles(dir, meta, sec,
        [&](uint32_t j, uint64_t *x) { memcpy(x, &xq[(size_t)j * m], (size_t)m * 8); });
    WriteKeysAndStore(
        dir, seed, N, doc_len, [&](uint32_t j, JsonlDoc *doc) { *doc = docs[pi[j]]; }, truncate,
        truncated_out);
    // The data owner keeps the map from the released index to the source
    // id (written once at import; not read by the servers).
    {
        FILE *f = fopen((OwnerPrivateDir(dir) + "/owner_map.jsonl").c_str(), "w");
        if (f == nullptr) {
            fprintf(stderr, "cannot create owner map\n");
            exit(1);
        }
        for (uint32_t j = 0; j < N; j++)
            fprintf(f, "{\"j\":%u,\"id\":\"%s\"}\n", j, JsonEscape(docs[pi[j]].id).c_str());
        fclose(f);
    }
}

namespace {

void InitOwner(const std::string &dir, const uint8_t seed[16]) {
    mkdir(ServerDir(dir, 0).c_str(), 0755);
    mkdir(ServerDir(dir, 1).c_str(), 0755);
    mkdir(OwnerPrivateDir(dir).c_str(), 0700);
    WriteFileBytes(OwnerPrivateDir(dir) + "/seed.bin", seed, 16);
}

void FreshDir(const std::string &dir) {
    if (mkdir(dir.c_str(), 0700) != 0) {
        fprintf(stderr, "output directory must be new: %s\n", dir.c_str());
        exit(1);
    }
}

void WriteBShares(const std::string &dir, const SetupMeta &meta, const DealerSecrets &sec) {
    const size_t words = (size_t)meta.par.N * meta.par.m;
    const uint8_t *seeds[2] = {sec.seed_b0, sec.seed_b1};
    const size_t chunk = (size_t)128 * meta.par.m;
    std::vector<uint64_t> buf(chunk);
    for (int party = 0; party < 2; party++) {
        const std::string path = ServerDir(dir, party) + "/B.bin";
        FILE *f = fopen(path.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "cannot create %s\n", path.c_str());
            exit(1);
        }
        PrfStream stream(seeds[party]);
        for (size_t start = 0; start < words; start += chunk) {
            const size_t count = std::min(chunk, words - start);
            stream.Bytes(start * 8, count * 8, (uint8_t *)buf.data());
            if (fwrite(buf.data(), 8, count, f) != count) {
                fprintf(stderr, "cannot write %s\n", path.c_str());
                exit(1);
            }
        }
        if (fclose(f) != 0) {
            fprintf(stderr, "cannot close %s\n", path.c_str());
            exit(1);
        }
    }
}

void ReadOwnerMask(const std::string &path, SetupMeta *meta, DealerSecrets *sec) {
    const std::string data = ReadFileBytes(path, 4096);
    uint32_t magic = 0;
    if (data.size() >= 4) memcpy(&magic, data.data(), 4);
    if (data.size() != kOwnerMaskBytes || magic != kPublicMagic) {
        fprintf(stderr, "bad owner mask capability %s\n", path.c_str());
        exit(1);
    }
    memcpy(&meta->par.N, data.data() + 4, 4);
    memcpy(&meta->par.m, data.data() + 8, 4);
    memcpy(&meta->doc_len, data.data() + 12, 4);
    memcpy(meta->pir_salt, data.data() + 20, 16);
    memcpy(meta->prg_state, data.data() + 36, 64);
    memcpy(sec->seed_b0, data.data() + kPublicBytes, 16);
    memcpy(sec->seed_b1, data.data() + kPublicBytes + 16, 16);
    if (meta->par.N == 0 || meta->par.m == 0) {
        fprintf(stderr, "owner mask capability has an empty corpus shape\n");
        exit(1);
    }
    CheckDocLen(meta->doc_len);
}

}  // namespace

void DealerPrepare(const std::string &dir, const std::string &owner_mask_path, uint32_t N,
    uint32_t m, uint32_t doc_len, const uint8_t seed[16]) {
    CheckDocLen(doc_len);
    if (N == 0 || m == 0) {
        fprintf(stderr, "corpus shape must be nonzero\n");
        exit(1);
    }
    FreshDir(dir);
    SetupMeta meta;
    DealerSecrets sec;
    InitSetup(dir, N, m, doc_len, seed, &meta, &sec);
    WriteBShares(dir, meta, sec);
    std::string mask = ReadFileBytes(PublicMetaPath(dir), kPublicBytes);
    mask.append((const char *)sec.seed_b0, 16);
    mask.append((const char *)sec.seed_b1, 16);
    const int fd = open(owner_mask_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0 || write(fd, mask.data(), mask.size()) != (ssize_t)mask.size()) {
        fprintf(stderr, "cannot create owner mask capability %s\n", owner_mask_path.c_str());
        exit(1);
    }
    if (close(fd) != 0) {
        fprintf(stderr, "cannot close owner mask capability\n");
        exit(1);
    }
}

void OwnerSetup(
    const std::string &dir, const std::string &owner_mask_path, int ties, const uint8_t seed[16]) {
    SetupMeta meta;
    DealerSecrets sec;
    ReadOwnerMask(owner_mask_path, &meta, &sec);
    FreshDir(dir);
    InitOwner(dir, seed);
    WritePublicMeta(dir, meta);
    WriteSyntheticCorpus(dir, meta, sec, ties, seed);
}

void OwnerImport(const std::string &dir, const std::string &owner_mask_path,
    const std::string &emb_path, const std::string &docs_path, bool truncate,
    const uint8_t seed[16], size_t *truncated_out) {
    SetupMeta meta;
    DealerSecrets sec;
    ReadOwnerMask(owner_mask_path, &meta, &sec);
    FreshDir(dir);
    InitOwner(dir, seed);
    WritePublicMeta(dir, meta);
    WriteImportedCorpus(dir, meta, sec, emb_path, docs_path, truncate, seed, truncated_out);
}

void DealerSetup(const std::string &dir, uint32_t N, uint32_t m, int ties, uint32_t doc_len,
    const uint8_t seed[16]) {
    SetupMeta meta;
    DealerSecrets sec;
    InitSetup(dir, N, m, doc_len, seed, &meta, &sec);
    InitOwner(dir, seed);
    WriteBShares(dir, meta, sec);
    WriteSyntheticCorpus(dir, meta, sec, ties, seed);
}

void DealerImport(const std::string &dir, const std::string &emb_path, const std::string &docs_path,
    uint32_t doc_len, bool truncate, const uint8_t seed[16], size_t *truncated_out) {
    std::vector<float> emb;
    uint32_t N = 0, m = 0;
    if (!LoadFloatMatrix(emb_path, &emb, &N, &m)) exit(1);
    if (m != kEmbdim) {
        fprintf(stderr, "embedding width %u, want %u\n", m, kEmbdim);
        exit(1);
    }
    SetupMeta meta;
    DealerSecrets sec;
    InitSetup(dir, N, m, doc_len, seed, &meta, &sec);
    InitOwner(dir, seed);
    WriteBShares(dir, meta, sec);
    WriteImportedCorpus(dir, meta, sec, emb_path, docs_path, truncate, seed, truncated_out);
}

void DealerMaterial(const std::string &setup_root, const std::string &out_root,
    const QueryParams &p, uint32_t qid, uint32_t attempt, const uint8_t base_seed[16],
    double *gen_seconds) {
    // Every pool and both shuffle permutations below derive from the
    // attempt seed under their own labels, so a restart gets fresh masks
    // and a fresh shuffle (independent overflow), and two queries never
    // share position masks or permutations (cross-query difference
    // leakage). The attempt seed nests the derivations, so every
    // (qid, attempt) pair has its own seed; a deployment never reuses a
    // qid under one material master seed.
    uint8_t seed[16];
    {
        uint8_t dom[16], qkey[16];
        Derive(base_seed, kLblQueryDomain, dom);
        PrfStream::DeriveKey(dom, qid, qkey);
        PrfStream::DeriveKey(qkey, attempt, seed);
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
    const SetupMeta meta = LoadPublicMeta(PublicMetaPath(setup_root));
    const DealerSecrets sec = LoadDealerSecrets(setup_root);
    EnsureDcfInit(meta);
    const uint32_t N = p.N;
    MaterialCounts c = MaterialCounts::For(p);
    MaterialLayout lay = MaterialLayoutFor(p, 0);

    // Streaming: two pre-sized files; only small sections and one chunk of
    // keys per pool ever live in RAM.
    mkdir(out_root.c_str(), 0755);
    mkdir(ServerDir(out_root, 0).c_str(), 0755);
    mkdir(ServerDir(out_root, 1).c_str(), 0755);
    char path0[512], path1[512];
    snprintf(path0, sizeof(path0), "%s/q%ua%u.bin", ServerDir(out_root, 0).c_str(), qid, attempt);
    snprintf(path1, sizeof(path1), "%s/q%ua%u.bin", ServerDir(out_root, 1).c_str(), qid, attempt);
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
    // Each pool has its own label; level l's pivot pool and compact pool
    // are distinct from each other and from the final-stage pool.
    static const DealerLabel kPivLbl[3] = {kLblPivMask0, kLblPivMask1, kLblPivMask2};
    static const DealerLabel kCmpLbl[3] = {kLblPosMask, kLblCmpMask1, kLblCmpMask2};
    std::vector<uint64_t> pos, fm;
    std::vector<uint64_t> lp[3], lc[3];
    MaskPool(seed, kLblPosMask, N, in_bits, &pos);
    for (int lvl = 0; lvl < 3; lvl++) {
        MaskPool(seed, kPivLbl[lvl], PivotSlots(p.lvl_type[lvl]), in_bits, &lp[lvl]);
        if (lvl > 0) MaskPool(seed, kCmpLbl[lvl], p.LevelIn(lvl), in_bits, &lc[lvl]);
    }
    MaskPool(seed, kLblFinalMask, p.F(), in_bits, &fm);
    // Shuffle correlations.
    const size_t V4 = kElemWords * (size_t)N;
    std::vector<uint64_t> A1(V4), R1(V4), A2(V4), R2(V4), B1(V4), B2(V4);
    std::vector<uint32_t> pi0, pi1;
    StreamWords(seed, kLblShufA1, V4, A1.data());
    StreamWords(seed, kLblShufR1, V4, R1.data());
    StreamWords(seed, kLblShufA2, V4, A2.data());
    StreamWords(seed, kLblShufR2, V4, R2.data());
    {
        uint8_t s0[16], s1k[16];
        Derive(seed, kLblShufPerm0, s0);
        Derive(seed, kLblShufPerm1, s1k);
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

    // Dot correlations [a] and [Ba]. Ba = (B^(0) + B^(1)) a is split by a
    // fresh uniform t: [Ba]_0 = t, [Ba]_1 = Ba - t. (A split along the B
    // shares, [Ba]_b = B^(b) a, would let S_b recover p from its own B^(b)
    // and the opened x = p - a.)
    std::vector<uint64_t> a0(kEmbdim), a1(kEmbdim), avec(kEmbdim);
    StreamWords(seed, kLblDotA0, kEmbdim, a0.data());
    StreamWords(seed, kLblDotA1, kEmbdim, a1.data());
    for (int t = 0; t < kEmbdim; t++) avec[t] = a0[t] + a1[t];
    PwriteAll(fd0, a0.data(), kEmbdim * 8, lay.off_a);
    PwriteAll(fd1, a1.data(), kEmbdim * 8, lay.off_a);
    std::vector<uint64_t> ba0(N), ba1(N);
    StreamWords(seed, kLblBaShare, N, ba0.data());
    {
#pragma omp parallel
        {
            std::vector<uint64_t> lb0(kEmbdim), lb1(kEmbdim);
            PrfStream s0(sec.seed_b0), s1(sec.seed_b1);
#pragma omp for schedule(static)
            for (int64_t j = 0; j < (int64_t)N; j++) {
                s0.Bytes((uint64_t)j * kEmbdim * 8, kEmbdim * 8, (uint8_t *)lb0.data());
                s1.Bytes((uint64_t)j * kEmbdim * 8, kEmbdim * 8, (uint8_t *)lb1.data());
                uint64_t acc = 0;
                for (int t = 0; t < kEmbdim; t++) acc += (lb0[t] + lb1[t]) * avec[t];
                ba1[j] = acc - ba0[j];
            }
        }
    }
    peak_bytes = std::max(peak_bytes, 2 * ba0.size() * 8);
    PwriteAll(fd0, ba0.data(), (size_t)N * 8, lay.off_ba);
    PwriteAll(fd1, ba1.data(), (size_t)N * 8, lay.off_ba);

    // Mask share sections: each pool is split by its own share stream.
    {
        const std::vector<uint64_t> *pools[7] = {&pos, &lp[0], &lp[1], &lp[2], &lc[1], &lc[2], &fm};
        const DealerLabel share_lbl[7] = {kLblPosMaskShare, kLblPivMaskShare0, kLblPivMaskShare1,
            kLblPivMaskShare2, kLblCmpMaskShare1, kLblCmpMaskShare2, kLblFinalMaskShare};
        const size_t offs[7] = {lay.off_pos_masks, lay.off_l_piv[0], lay.off_l_piv[1],
            lay.off_l_piv[2], lay.off_l_cm[1], lay.off_l_cm[2], lay.off_f_masks};
        for (int q = 0; q < 7; q++) {
            const size_t n = pools[q]->size();
            if (n == 0) continue;
            std::vector<uint64_t> sh0(n), sh1(n);
            peak_bytes = std::max(peak_bytes, 2 * n * 8);
            StreamWords(seed, share_lbl[q], n, sh0.data());
            for (size_t i = 0; i < n; i++) {
                sh0[i] &= mask_dom;
                sh1[i] = ((*pools[q])[i] - sh0[i]) & mask_dom;
            }
            PwriteAll(fd0, sh0.data(), n * 8, offs[q]);
            PwriteAll(fd1, sh1.data(), n * 8, offs[q]);
        }
    }

    // Key pools: rho values derived from the mask values.
    static const DealerLabel kSampKeyLbl[3] = {kLblSampKeys0, kLblSampKeys1, kLblSampKeys2};
    static const DealerLabel kSampShLbl[3] = {kLblSampHShare0, kLblSampHShare1, kLblSampHShare2};
    static const DealerLabel kCandKeyLbl[3] = {kLblCandKeys0, kLblCandKeys1, kLblCandKeys2};
    static const DealerLabel kCandShLbl[3] = {kLblCandHShare0, kLblCandHShare1, kLblCandHShare2};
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
            WriteKeyPool(fd0, fd1, lay.off_l_skeys[lvl], c.n_samp_keys[lvl], rho.data(), seed,
                kSampKeyLbl[lvl], kSampShLbl[lvl], &peak_bytes, in_bits);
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
            WriteKeyPool(fd0, fd1, lay.off_l_ckeys[lvl], c.n_cand_keys[lvl], rho.data(), seed,
                kCandKeyLbl[lvl], kCandShLbl[lvl], &peak_bytes, in_bits);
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
        WriteKeyPool(fd0, fd1, lay.off_f_keys, c.n_final_keys, rho.data(), seed, kLblFinalKeys,
            kLblFinalHShare, &peak_bytes, in_bits);
    }

    // Query-validity section. The dot product opens x = p - a, so
    // p_n in [-2^16, 2^16] is the arc [L_n, U_n) of Z_{2^64} with
    // L_n = -a_n - 2^16 and U_n = -a_n + 2^16 + 1, and the norm check opens
    // v = ||p||^2 + r, so ||p||^2 <= T is the arc [r, r + T + 1). Each arc
    // gets two plain 64-bit keys (beta = 1) plus a wrap-constant share
    // c = 1{L > U}; the servers' shares sum to the arc indicator. Also
    // written: the shares of s_a = sum a_n^2 (each server computes its
    // share of ||p||^2 = sum x_n^2 + 2 sum x_n a_n + s_a locally) and of
    // the fresh norm-opening mask r. Every share split draws server 0's
    // share from its own stream, independent of the key seeds.
    {
        const size_t kb64 = DcfKeyBytesW(64);
        const size_t nv = c.n_valid_keys;  // 2(m + 1)
        const size_t n_arcs = (size_t)kEmbdim + 1;
        std::vector<uint64_t> alpha(nv);
        uint64_t r_mask = 0, r0 = 0, sa0 = 0;
        StreamWords(seed, kLblNormMask, 1, &r_mask);
        StreamWords(seed, kLblNormMaskShare, 1, &r0);
        StreamWords(seed, kLblSaShare, 1, &sa0);
        std::vector<uint32_t> c0(n_arcs), c1(n_arcs);
        {
            uint8_t sub[16];
            Derive(seed, kLblWrapShare, sub);
            PrfStream(sub).Bytes(0, n_arcs * 4, (uint8_t *)c0.data());
        }
        const uint64_t r1 = r_mask - r0;
        uint64_t sa = 0;
        for (int t = 0; t < kEmbdim; t++) sa += avec[t] * avec[t];
        const uint64_t sa1 = sa - sa0;
        for (int n = 0; n < kEmbdim; n++) {
            const uint64_t neg_a = 0 - avec[n];
            alpha[2 * n] = neg_a + kCoordBound + 1;  // U_n
            alpha[2 * n + 1] = neg_a - kCoordBound;  // L_n
        }
        alpha[2 * kEmbdim] = r_mask + kNormBoundSq + 1;  // U_norm
        alpha[2 * kEmbdim + 1] = r_mask;                 // L_norm
        for (size_t i = 0; i < n_arcs; i++)
            c1[i] = (uint32_t)(alpha[2 * i + 1] > alpha[2 * i]) - c0[i];
        PwriteAll(fd0, &sa0, 8, lay.off_valid_sa);
        PwriteAll(fd1, &sa1, 8, lay.off_valid_sa);
        PwriteAll(fd0, &r0, 8, lay.off_valid_r);
        PwriteAll(fd1, &r1, 8, lay.off_valid_r);
        PwriteAll(fd0, c0.data(), n_arcs * 4, lay.off_valid_c);
        PwriteAll(fd1, c1.data(), n_arcs * 4, lay.off_valid_c);
        // Key pairs, root seeds from the validity key stream keyed by index.
        std::vector<uint8_t> k0s(nv * kb64), k1s(nv * kb64);
        {
            uint8_t pool_seed[16];
            Derive(seed, kLblValidKeys, pool_seed);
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

CorpusShares::CorpusShares(uint32_t N, uint32_t m, const std::string &share_dir, int threads)
    : N_(N), m_(m), threads_(threads) {
    omp_set_num_threads(threads_);
    size_t bytes = (size_t)N_ * m_ * 8;
    E_ = MapRo(share_dir + "/E.bin", bytes, &fd_e_);
    B_ = MapRo(share_dir + "/B.bin", bytes, &fd_b_);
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
