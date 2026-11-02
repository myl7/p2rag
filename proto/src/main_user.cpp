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

// User randomness. --seed derives only the synthetic test queries (label
// kUserLblQuery, then keyed by the query index), so a test run can be
// reproduced; --seed and the per-purpose key are derivation parents, the
// per-query keys key the CTR streams. Every secret of a query comes fresh
// from the OS for that query: the stream key of the share p^(0) and the
// PIR key (PirFetch derives its DPF root seeds and dummy positions from
// it), so no two queries share a share or a DPF seed, also across user
// processes started with the same --seed.
enum UserLabel : uint32_t {
    kUserLblQuery = 2,  // synthetic test query vectors
};

// One released row after reconstruction.
struct ResultRow {
    uint64_t w;
    uint32_t j;
    uint64_t k_lo, k_hi;
};

// Exact check against the plaintext reference over the quantized corpus:
// the released set is the composite-key top-k, and every released w equals
// the reference key of its index. Returns 0 or a mismatch code (> N).
uint32_t PlainCheck(const uint64_t *X, const uint64_t *p, uint32_t N, uint32_t m,
    const std::vector<ResultRow> &rows) {
    const uint32_t k = (uint32_t)rows.size();
    std::vector<uint8_t> want = PlainTopK(X, p, N, m, k);
    const int b = CeilLog2(N);
    for (uint32_t i = 0; i < k; i++) {
        if (rows[i].j >= N || !want[rows[i].j]) return N + 5;
        const uint64_t *xr = X + (size_t)rows[i].j * m;
        int64_t d = 0;
        for (uint32_t t = 0; t < m; t++) d += (int64_t)(xr[t] * p[t]);
        uint64_t wref =
            (uint64_t)(((uint64_t)(d + (int64_t)kScoreOffset) << b) | (uint64_t)rows[i].j);
        if (rows[i].w != wref) return N + 6;
    }
    // All k selected indices are covered (the set check).
    uint32_t hit = 0;
    for (uint32_t i = 0; i < k; i++) hit += want[rows[i].j];
    return hit == k ? 0 : N + 7;
}

// The synthetic test query of index q under --seed.
void SyntheticQuery(const uint8_t seed[16], uint32_t q, uint32_t m, uint64_t *p) {
    uint8_t query_master[16], qseed[16];
    PrfStream::DeriveKey(seed, kUserLblQuery, query_master);
    PrfStream::DeriveKey(query_master, q, qseed);
    GenQueryFixed(qseed, m, p);
}

// --verify-rows: checks the rows a --defer-verify run wrote (one JSON line
// per query with "query" and "rows" = "j:w;j:w;...") against the plaintext
// top-k of the synthetic query of that index under --seed.
int VerifyRows(const std::string &path, const uint64_t *X, const uint8_t seed[16], uint32_t N,
    uint32_t m, uint32_t k) {
    FILE *f = fopen(path.c_str(), "r");
    if (f == nullptr) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return 1;
    }
    char line[1 << 16];
    uint32_t n = 0, bad = 0;
    std::vector<uint64_t> p(m);
    while (fgets(line, sizeof(line), f) != nullptr) {
        const char *qs = strstr(line, "\"query\":");
        const char *rs = strstr(line, "\"rows\":\"");
        if (qs == nullptr || rs == nullptr) continue;
        const uint32_t q = (uint32_t)strtoul(qs + 8, nullptr, 10);
        std::vector<ResultRow> rows;
        for (const char *c = rs + 8; *c != '"' && *c != '\0';) {
            ResultRow r = {};
            char *end = nullptr;
            r.j = (uint32_t)strtoul(c, &end, 10);
            if (*end != ':') break;
            r.w = strtoull(end + 1, &end, 10);
            rows.push_back(r);
            c = *end == ';' ? end + 1 : end;
        }
        SyntheticQuery(seed, q, m, p.data());
        n++;
        if (rows.size() != k || PlainCheck(X, p.data(), N, m, rows) != 0) {
            bad++;
            printf("query %u: FAIL\n", q);
        }
    }
    fclose(f);
    printf("verify-rows: %u queries, %u failed\n", n, bad);
    return bad == 0 && n > 0 ? 0 : 1;
}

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
    std::string pub_path = ArgStr(argc, argv, "--public", "");
    const uint64_t user_id = (uint64_t)ArgInt(argc, argv, "--user-id", 0);
    bool test_mode = ArgInt(argc, argv, "--test", 1) != 0;
    std::string out = ArgStr(argc, argv, "--out", "");
    std::string layout_cache = ArgStr(argc, argv, "--layout-cache", "");
    // --defer-verify 1: skip the plaintext check and write the released
    // rows into the --out line instead (throughput runs check them later
    // with --verify-rows, outside the timed region).
    const bool defer_verify = ArgInt(argc, argv, "--defer-verify", 0) != 0;
    const std::string verify_rows = ArgStr(argc, argv, "--verify-rows", "");
    // Shim of the user links (the servers take the same values as
    // --user-delay-ns / --user-bw-bytes-per-s).
    const int64_t delay_ns = ArgInt(argc, argv, "--delay-ns", 0);
    const double bw_bps = (double)ArgInt(argc, argv, "--bw-bytes-per-s", 0);
    if (!verify_rows.empty()) {
        if (N == 0 || k == 0 || x_file.empty()) {
            fprintf(stderr, "--verify-rows needs --N --k --x-file --seed\n");
            return 1;
        }
        uint8_t vseed[16];
        ArgSeed16(argc, argv, "--seed", vseed);
        return VerifyRows(verify_rows, MapX(x_file, (size_t)N * m * 8), vseed, N, m, k);
    }
    if (port0 == 0 || port1 == 0 || N == 0 || k == 0 || (test_mode && x_file.empty())) {
        fprintf(stderr,
            "p2rag_user --host0 H --port0 P --host1 H --port1 P --N --k "
            "[--q-file F (float32 rows, .npy or raw)] [--queries Q] [--m 1024] "
            "[--x-file F] [--public F] [--user-id U] [--test 0|1] "
            "[--out verify.jsonl] [--seed hex32] [--layout-cache DIR]\n"
            "[--delay-ns N --bw-bytes-per-s B (shim of the user links)]\n"
            "[--defer-verify 1]   or   --verify-rows F --N --k --x-file X --seed S\n"
            "--public takes the corpus public parameter file (PIR salt, doc length);\n"
            "with it the user fetches the documents by PIR after each query, using\n"
            "the bucket layout of k's class from --layout-cache (built and cached\n"
            "there when absent) prepared before the first query.\n"
            "--x-file (test mode only) is the dealer's plaintext corpus.\n"
            "Exit status: 0 all ok, 3 some query failed by restart exhaustion\n"
            "(and nothing else went wrong), 1 otherwise.\n");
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
    // --public takes the corpus public parameter file. Without it the user
    // still runs queries but skips the fetch.
    SetupMeta meta;
    bool have_pir = false;
    if (!pub_path.empty()) {
        meta = LoadPublicMeta(pub_path);
        if (meta.par.N != N) {
            fprintf(stderr, "meta N %u, want %u\n", meta.par.N, N);
            return 1;
        }
        have_pir = true;
        // The DPF keys the user generates must expand under the same PRG
        // keys the servers evaluate with (public parameters).
        DcfInit(reinterpret_cast<const uint8_t (*)[16]>(meta.prg_state));
    }
    // The PIR layout of k's class, ready before any query is timed.
    double layout_ms = 0;
    bool layout_built = false;
    if (have_pir)
        layout_ms =
            PirPrepareUserLayout(N, PirBucketsFor(k), meta.pir_salt, layout_cache, &layout_built);

    int fd0 = ConnectRetry(host0, port0, 600, 100);
    int fd1 = ConnectRetry(host1, port1, 600, 100);
    Transport t0(fd0, delay_ns, bw_bps), t1(fd1, delay_ns, bw_bps);

    FILE *outf = nullptr;
    if (!out.empty()) outf = fopen(out.c_str(), "w");

    uint32_t mismatches_total = 0;
    uint32_t rejects = 0;
    uint32_t failures = 0;
    uint32_t pir_fails = 0;
    std::vector<uint64_t> p(m), p0(m), p1(m);
    for (uint32_t q = 0; q < nq; q++) {
        if (q_file.empty()) {
            SyntheticQuery(seed, q, m, p.data());
        } else {
            std::vector<double> row(m);
            for (uint32_t t = 0; t < m; t++) row[t] = qemb[(size_t)q * m + t];
            QuantizeUnit(row.data(), m, p.data());
        }
        // p shares: p0 uniform from its own stream, p1 = p - p0. The
        // request (user id || k || p share) is sent once per query; the
        // servers keep p for every attempt.
        {
            uint8_t sseed[16];
            OsRandom(sseed, sizeof(sseed));
            PrfStream(sseed).Bytes(0, (uint64_t)m * 8, (uint8_t *)p0.data());
        }
        for (uint32_t t = 0; t < m; t++) p1[t] = p[t] - p0[t];
        std::vector<uint8_t> req0(12 + (size_t)m * 8), req1(12 + (size_t)m * 8);
        for (std::vector<uint8_t> *r : {&req0, &req1}) {
            memcpy(r->data(), &user_id, 8);
            memcpy(r->data() + 8, &k, 4);
        }
        memcpy(req0.data() + 12, p0.data(), (size_t)m * 8);
        memcpy(req1.data() + 12, p1.data(), (size_t)m * 8);
        // User-perceived latency: from sending the request to the last
        // document decrypted. Link counters are per query deltas (S0's
        // link; S1's carries the same sizes).
        const PhaseCounters q0 = t0.Get(kPhUser), r0 = t0.Get(kPhPir);
        const int64_t ts_send = NowNs();
        t0.Send(kPhUser, req0.data(), req0.size());
        t1.Send(kPhUser, req1.data(), req1.size());

        // Each server replies with (status, qid); on ok follow the k
        // payload rows (4 words each, the same order on both servers). The
        // qid is the servers' sequence number; the PIR batch names it.
        uint8_t h0[kReplyHeaderBytes], h1[kReplyHeaderBytes];
        t0.Recv(kPhUser, h0, sizeof(h0));
        t1.Recv(kPhUser, h1, sizeof(h1));
        const int64_t ts_hdr = NowNs();
        const uint8_t st0 = h0[0], st1 = h1[0];
        uint32_t qid = 0, qid1 = 0;
        memcpy(&qid, h0 + 1, 4);
        memcpy(&qid1, h1 + 1, 4);
        if (qid != qid1) {
            fprintf(stderr, "query %u: the servers report qids %u and %u\n", q, qid, qid1);
            return 1;
        }
        if (st0 != kReplyOk || st1 != kReplyOk) {
            // No payload and no PIR batch for this query.
            const bool failed = st0 == kReplyFail && st1 == kReplyFail;
            if (failed) failures++;
            else rejects++;
            printf("query %u (qid %u): %s (status %u/%u)\n", q, qid,
                failed ? "FAILED (every attempt restarted)" : "REJECT", st0, st1);
            JsonLine j;
            j.Add("query", (int64_t)q);
            j.Add("qid", (int64_t)qid);
            j.Add(failed ? "failed" : "rejected", (int64_t)1);
            j.Add("u_select_ms", (double)(ts_hdr - ts_send) / 1e6);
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

        const int64_t ts_rows = NowNs();
        // PIR fetch of the k returned documents (skipped without --public).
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
            OsRandom(pseed, sizeof(pseed));
            pir_ok = PirFetch(qid, N, meta.doc_len, meta.pir_salt, pseed, pr, t0, t1, &docs,
                &unplaced, &ptim, &pir_refused);
        }
        const int64_t ts_done = NowNs();
        // The per-document lines are printed outside the timed region (at
        // large k they are tens of MB).
        for (uint32_t i = 0; i < docs.size(); i++)
            printf("  doc %u: id='%s' text[%zu]=%s...\n", i, docs[i].id.c_str(),
                docs[i].text.size(), docs[i].text.substr(0, 24).c_str());
        const int64_t rss_kb = PeakRssKb();
        const PhaseCounters q1 = t0.Get(kPhUser), r1 = t0.Get(kPhPir);
        // Correctness checks, outside the timed region.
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
        if (mism == 0 && test_mode && !defer_verify) mism = PlainCheck(X, p.data(), N, m, rows);
        if (!unplaced.empty())
            printf("  PIR local error: %zu documents unplaced\n", unplaced.size());
        if (pir_refused) {
            printf("query %u: PIR REFUSED\n", q);
            pir_fails++;
        } else if (have_pir && !pir_ok) pir_fails++;
        mismatches_total += mism;
        JsonLine j;
        j.Add("query", (int64_t)q);
        j.Add("qid", (int64_t)qid);
        j.Add("mismatches", (int64_t)mism);
        j.Add("pir_ok", (int64_t)(have_pir && pir_ok && !pir_refused ? 1 : 0));
        j.Add("u_total_ms", (double)(ts_done - ts_send) / 1e6);
        j.Add("u_select_ms", (double)(ts_hdr - ts_send) / 1e6);
        j.Add("u_release_ms", (double)(ts_rows - ts_hdr) / 1e6);
        j.Add("u_pir_ms", (double)(ts_done - ts_rows) / 1e6);
        j.Add("u_query_up_bytes", q1.bytes_sent - q0.bytes_sent);
        j.Add("u_query_down_bytes", q1.bytes_recv - q0.bytes_recv);
        j.Add("u_pir_up_bytes", r1.bytes_sent - r0.bytes_sent);
        j.Add("u_pir_down_bytes", r1.bytes_recv - r0.bytes_recv);
        j.Add("u_msgs_up", (q1.rounds - q0.rounds) + (r1.rounds - r0.rounds));
        j.Add("u_msgs_down", (q1.msgs_recv - q0.msgs_recv) + (r1.msgs_recv - r0.msgs_recv));
        j.Add("u_layout_ms", layout_ms);
        j.Add("u_layout_built", (int64_t)(layout_built ? 1 : 0));
        j.Add("u_peak_rss_kb", rss_kb);
        if (defer_verify) {
            std::string rs;
            for (uint32_t i = 0; i < k; i++)
                rs += (i ? ";" : "") + std::to_string(rows[i].j) + ":" + std::to_string(rows[i].w);
            j.Add("rows", rs);
            j.Add("deferred", (int64_t)1);
        }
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
    printf("user done: %u queries, %u rejects, %u failures, %u total mismatches, %u PIR failures\n",
        nq, rejects, failures, mismatches_total, pir_fails);
    if (mismatches_total != 0 || rejects != 0 || pir_fails != 0) return 1;
    return failures != 0 ? 3 : 0;
}
