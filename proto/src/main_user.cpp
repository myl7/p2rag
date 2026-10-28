// User binary: plays the client. Query vectors come from a file of float32
// rows (quantized with the shared quantizer) or, without --q-file, are
// generated at random. The request (k and the query shares) is sent once
// per query; the reply carries one payload row per selected document
// (w share, index share, K shares) in a position order both servers share.
// The user reconstructs (j, K_j, w_j), orders the rows by w (descending
// score; w carries the index tie-break), and in test mode checks the
// result against the plaintext reference top-k computed from the
// quantized corpus.

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "common.h"
#include "dealer.h"
#include "pir.h"
#include "prng.h"
#include "query.h"
#include "store.h"
#include "transport.h"

using namespace p2rag;

namespace {

const uint64_t *MapX(const std::string &path, size_t bytes) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    void *p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "cannot mmap %s\n", path.c_str());
        exit(1);
    }
    return (const uint64_t *)p;
}

// One released row after reconstruction.
struct ResultRow {
    uint64_t w;
    uint32_t j;
    uint64_t k_lo, k_hi;
};

}  // namespace

int main(int argc, char **argv) {
    std::string host0 = ArgStr(argc, argv, "--host0", "127.0.0.1");
    std::string host1 = ArgStr(argc, argv, "--host1", "127.0.0.1");
    int port0 = (int)ArgInt(argc, argv, "--port0", 0);
    int port1 = (int)ArgInt(argc, argv, "--port1", 0);
    uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
    uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
    uint32_t k = (uint32_t)ArgInt(argc, argv, "--k", 0);
    uint32_t m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
    std::string q_file = ArgStr(argc, argv, "--q-file", "");
    std::string x_file = ArgStr(argc, argv, "--x-file", "");
    std::string meta_file = ArgStr(argc, argv, "--meta", "");
    uint32_t qid_start = (uint32_t)ArgInt(argc, argv, "--qid-start", 0);
    bool test_mode = ArgInt(argc, argv, "--test", 1) != 0;
    std::string out = ArgStr(argc, argv, "--out", "");
    if (port0 == 0 || port1 == 0 || N == 0 || k == 0 || (test_mode && x_file.empty())) {
        fprintf(stderr,
            "p2rag_user --host0 H --port0 P --host1 H --port1 P --N --k "
            "[--q-file F (float32 rows, .npy or raw)] [--queries Q] [--m 1024] "
            "[--x-file F] [--meta M] [--qid-start S] [--test 0|1] "
            "[--out verify.jsonl] [--seed hex32]\n"
            "--meta takes the corpus setup dir (public PIR salt); with it the "
            "user fetches the documents by PIR after each query\n");
        return 1;
    }
    uint8_t seed[16];
    ArgSeed16(argc, argv, "--seed", seed);

    // Query vectors: from the file (quantized row by row) or random.
    std::vector<float> qemb;
    uint32_t qn = 0, qm = 0;
    if (!q_file.empty()) {
        if (!LoadFloatMatrix(q_file, &qemb, &qn, &qm)) return 1;
        if (qm != m) {
            fprintf(stderr, "query file width %u, want %u\n", qm, m);
            return 1;
        }
        nq = qn;
    }

    const uint64_t *X = nullptr;
    size_t x_bytes = (size_t)N * m * 8;
    if (test_mode) X = MapX(x_file, x_bytes);
    const uint64_t wmask = (1ull << (kScoreBits + CeilLog2(N) + 1)) - 1;
    // Public corpus parameters for the PIR fetch (bucket salt, doc_len).
    // --meta takes the corpus setup directory. Without it the user still
    // runs queries but skips the fetch.
    SetupMeta meta;
    bool have_pir = false;
    if (!meta_file.empty()) {
        meta = LoadSetupMeta(meta_file);
        if (meta.par.N != N) {
            fprintf(stderr, "meta N %u, want %u\n", meta.par.N, N);
            return 1;
        }
        have_pir = true;
        // The DPF keys the user generates must expand under the same PRG
        // keys the servers evaluate with (they travel in the setup meta).
        DcfInit(reinterpret_cast<const uint8_t (*)[16]>(meta.prg_state));
    }

    int fd0 = ConnectRetry(host0, port0, 600, 100);
    int fd1 = ConnectRetry(host1, port1, 600, 100);
    Transport t0(fd0, 0, 0), t1(fd1, 0, 0);

    FILE *outf = nullptr;
    if (!out.empty()) outf = fopen(out.c_str(), "w");

    uint32_t mismatches_total = 0;
    uint32_t rejects = 0;
    uint32_t pir_fails = 0;
    // Per-query PIR randomness (DPF root seeds, dummy positions).
    uint8_t pir_master[16];
    PrfStream::DeriveKey(seed, 1, pir_master);
    std::vector<uint64_t> p(m), p0(m), p1(m);
    for (uint32_t q = 0; q < nq; q++) {
        if (q_file.empty()) {
            uint8_t qseed[16];
            PrfStream::DeriveKey(seed, 0x7fffffffu + q, qseed);
            GenQueryFixed(qseed, m, p.data());
        } else {
            std::vector<double> row(m);
            for (uint32_t t = 0; t < m; t++) row[t] = qemb[(size_t)q * m + t];
            QuantizeUnit(row.data(), m, p.data());
        }
        // p shares: p0 uniform, p1 = p - p0. The request (k || p share) is
        // sent once per query; the servers keep p for every attempt.
        {
            uint8_t qseed[16];
            PrfStream::DeriveKey(seed, 0x7fffffffu + q, qseed);
            PrfStream(qseed).Bytes((uint64_t)m * 8, (uint64_t)m * 8, (uint8_t *)p0.data());
        }
        for (uint32_t t = 0; t < m; t++) p1[t] = p[t] - p0[t];
        uint8_t req0[4 + (size_t)m * 8], req1[4 + (size_t)m * 8];
        memcpy(req0, &k, 4);
        memcpy(req1, &k, 4);
        memcpy(req0 + 4, p0.data(), (size_t)m * 8);
        memcpy(req1 + 4, p1.data(), (size_t)m * 8);
        t0.Send(kPhUser, req0, sizeof(req0));
        t1.Send(kPhUser, req1, sizeof(req1));

        // Each server replies with a status byte; on ok follow the k
        // payload rows (4 words each, the same order on both servers).
        uint8_t st0 = 0, st1 = 0;
        t0.Recv(kPhUser, &st0, 1);
        t1.Recv(kPhUser, &st1, 1);
        if (st0 != kReplyOk || st1 != kReplyOk) {
            rejects += st0 != kReplyOk || st1 != kReplyOk;
            printf("query %u: REJECT (status %u/%u)\n", q, st0, st1);
            JsonLine j;
            j.Add("query", (int64_t)q);
            j.Add("rejected", (int64_t)1);
            if (outf != nullptr) fprintf(outf, "%s\n", j.Render().c_str());
            continue;
        }
        std::vector<uint64_t> pl0((size_t)k * 4), pl1((size_t)k * 4);
        t0.Recv(kPhUser, pl0.data(), (size_t)k * 4 * 8);
        t1.Recv(kPhUser, pl1.data(), (size_t)k * 4 * 8);

        // Reconstruct the rows and order them by w (descending score; all
        // w are distinct because the index is part of the key).
        std::vector<ResultRow> rows(k);
        for (uint32_t i = 0; i < k; i++) {
            rows[i].w = (pl0[i * 4] + pl1[i * 4]) & wmask;
            rows[i].j = (uint32_t)(pl0[i * 4 + 1] + pl1[i * 4 + 1]);
            rows[i].k_lo = pl0[i * 4 + 2] + pl1[i * 4 + 2];
            rows[i].k_hi = pl0[i * 4 + 3] + pl1[i * 4 + 3];
        }
        std::sort(rows.begin(), rows.end(),
            [](const ResultRow &a, const ResultRow &b) { return a.w > b.w; });

        uint32_t mism = 0;
        // Row correspondence between the servers: the reconstructed index
        // must be < N and distinct.
        {
            std::vector<uint8_t> seen(N, 0);
            for (uint32_t i = 0; i < k && mism == 0; i++) {
                if (rows[i].j >= N || seen[rows[i].j]) mism = N + 2;
                else seen[rows[i].j] = 1;
            }
        }
        if (mism == 0) {
            // w descends strictly (distinct keys) or the rows are out of
            // order.
            for (uint32_t i = 1; i < k; i++)
                if (rows[i - 1].w <= rows[i].w) mism = N + 4;
        }
        if (mism == 0 && test_mode) {
            // Exact check against the plaintext reference over the
            // quantized corpus: the released set is the composite-key
            // top-k, and every released w equals the reference key of its
            // index.
            std::vector<uint8_t> want = PlainTopK(X, p.data(), N, m, k);
            const int b = CeilLog2(N);
            for (uint32_t i = 0; i < k && mism == 0; i++) {
                if (!want[rows[i].j]) {
                    mism = N + 5;
                    break;
                }
                const uint64_t *xr = X + (size_t)rows[i].j * m;
                int64_t d = 0;
                for (uint32_t t = 0; t < m; t++) d += (int64_t)(xr[t] * p[t]);
                uint64_t wref =
                    (uint64_t)(((uint64_t)(d + (int64_t)kScoreOffset) << b) | (uint64_t)rows[i].j);
                if (rows[i].w != wref) mism = N + 6;
            }
            if (mism == 0) {
                // All k selected indices are covered (the set check).
                uint32_t hit = 0;
                for (uint32_t i = 0; i < k; i++) hit += want[rows[i].j];
                if (hit != k) mism = N + 7;
            }
        }
        // PIR fetch of the k returned documents (skipped without --meta).
        PirTimings ptim;
        std::vector<JsonlDoc> docs;
        std::vector<uint32_t> unplaced;
        bool pir_refused = false, pir_ok = true;
        if (have_pir) {
            std::vector<PirRow> pr(k);
            for (uint32_t i = 0; i < k; i++) {
                pr[i].j = rows[i].j;
                pr[i].k_lo = rows[i].k_lo;
                pr[i].k_hi = rows[i].k_hi;
                pr[i].w = rows[i].w;
            }
            uint8_t pseed[16];
            PrfStream::DeriveKey(pir_master, q, pseed);
            pir_ok = PirFetch(qid_start + q, N, meta.doc_len, meta.pir_salt, pseed, pr, t0, t1,
                &docs, &unplaced, &ptim, &pir_refused);
            for (uint32_t i = 0; i < docs.size(); i++)
                printf("  doc %u: id='%s' text[%zu]=%s...\n", i, docs[i].id.c_str(),
                    docs[i].text.size(), docs[i].text.substr(0, 24).c_str());
        }
        if (!unplaced.empty())
            printf("  PIR local error: %zu documents unplaced\n", unplaced.size());
        if (pir_refused) {
            printf("query %u: PIR REFUSED\n", q);
            pir_fails++;
        } else if (have_pir && !pir_ok) pir_fails++;
        mismatches_total += mism;
        JsonLine j;
        j.Add("query", (int64_t)q);
        j.Add("mismatches", (int64_t)mism);
        j.Add("pir_docs", (int64_t)docs.size());
        j.Add("pir_unplaced", (int64_t)unplaced.size());
        j.Add("pir_keygen_ms", ptim.keygen_ms);
        j.Add("pir_transfer_ms", ptim.transfer_ms);
        j.Add("pir_decode_ms", ptim.decode_ms);
        printf("query %u: %s (%u mismatches)\n", q, mism == 0 ? "OK" : "FAIL", mism);
        for (uint32_t i = 0; i < k; i++)
            printf("  rank %u: j=%u w=%llu\n", i, rows[i].j, (unsigned long long)rows[i].w);
        if (outf != nullptr) fprintf(outf, "%s\n", j.Render().c_str());
    }
    if (outf != nullptr) fclose(outf);
    printf("user done: %u queries, %u rejects, %u total mismatches, %u PIR failures\n", nq, rejects,
        mismatches_total, pir_fails);
    return (mismatches_total == 0 && rejects == 0 && pir_fails == 0) ? 0 : 1;
}
