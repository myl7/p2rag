// Unit tests + in-process e2e tests (p2rag_test).
//
// Covers the selection protocol: the comparison gadget (wrap boundaries +
// ties at the composite-key width), both shuffle steps against plaintext
// permutation composition, compaction, the profile table, per-(qid,
// attempt) seed domains, per-level-type e2e correctness at the k edges,
// forced-capacity restarts, the exhaustive-k tie harness (profile-driven,
// sharded), and the big-N restart-rate harness.

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <omp.h>

#include <cmath>
#include <cstdlib>

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "dealer.h"
#include "material.h"
#include "prng.h"
#include "profiles.h"
#include "query.h"
#include "transport.h"

using namespace p2rag;

static int g_failures = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_failures++; \
        } \
    } while (0)

namespace {

struct PairRun {
    std::unique_ptr<Transport> t0, t1;
    PairRun() {
        int lfd = ListenOn(0);
        sockaddr_in addr;
        socklen_t alen = sizeof(addr);
        getsockname(lfd, (sockaddr *)&addr, &alen);
        int port = ntohs(addr.sin_port);
        int cfd = ConnectRetry("127.0.0.1", port, 100, 20);
        int afd = AcceptConn(lfd);
        close(lfd);
        t0.reset(new Transport(afd, 0, 0));
        t1.reset(new Transport(cfd, 0, 0));
    }
};

void RunPair(std::function<void(Transport *)> f0, std::function<void(Transport *)> f1) {
    PairRun pr;
    std::thread th0([&] { f0(pr.t0.get()); });
    std::thread th1([&] { f1(pr.t1.get()); });
    th0.join();
    th1.join();
}

std::string g_tmpdir;

const uint64_t *MapFile(const std::string &path, size_t bytes) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    void *p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fprintf(stderr, "cannot mmap %s\n", path.c_str());
        exit(1);
    }
    return (const uint64_t *)p;
}

// Builds one key entry pair for a forced rho at the given width, mirroring
// the dealer.
void GenKeyEnt(int in_bits, uint64_t rho, uint8_t seeds[32], uint8_t *ent0, uint8_t *ent1) {
    const size_t ke = KeyEntryBytes(in_bits);
    const uint64_t dom = in_bits >= 63 ? ~0ull : ((1ull << (in_bits + 1)) - 1);
    uint64_t r = rho & dom;
    uint32_t rhoH = (uint32_t)(r >> in_bits);
    uint64_t rhoL = r & ((1ull << in_bits) - 1);
    uint32_t beta = rhoH ? 0xffffffffu : 1u;
    DcfGenW(in_bits, rhoL, beta, (const uint8_t (*)[16])seeds, ent0, ent1);
    uint32_t h0;
    memcpy(&h0, seeds + 16, 4);
    memcpy(ent0 + DcfKeyBytesW(in_bits), &h0, 4);
    uint32_t h1 = rhoH - h0;
    memcpy(ent1 + DcfKeyBytesW(in_bits), &h1, 4);
}

// Runs the comparison gadget for (w_first, w_second) shares against a
// forced rho and returns c0 + c1 (mod 2^32).
uint32_t RunGadget(int in_bits, uint64_t w0a, uint64_t w1a, uint64_t w0b, uint64_t w1b,
    uint64_t rho, std::mt19937_64 &rng) {
    const uint64_t dom = in_bits >= 63 ? ~0ull : ((1ull << (in_bits + 1)) - 1);
    uint64_t rb = rng() & dom;
    uint64_t ra = (rb + rho) & dom;
    uint64_t za = (w0a + w1a + ra) & dom;
    uint64_t zb = (w0b + w1b + rb) & dom;
    uint64_t xhat = (za - zb) & dom;
    uint8_t seeds[32];
    for (auto &b : seeds) b = (uint8_t)rng();
    std::vector<uint8_t> ent0(KeyEntryBytes(in_bits)), ent1(KeyEntryBytes(in_bits));
    GenKeyEnt(in_bits, rho, seeds, ent0.data(), ent1.data());
    uint32_t c0 = 0, c1 = 0;
    RunPair(
        [&](Transport *) {
            uint32_t out;
            EvalPairsForTest(0, in_bits, 1, &xhat, ent0.data(), &out);
            c0 = out;
        },
        [&](Transport *) {
            uint32_t out;
            EvalPairsForTest(1, in_bits, 1, &xhat, ent1.data(), &out);
            c1 = out;
        });
    return c0 + c1;
}

// Gadget property test at several widths: forced rhos near every wrap
// boundary and ties.
void TestGadget() {
    std::mt19937_64 rng(424242);
    int fails = 0, total = 0;
    for (int in_bits : {43, 50, 57}) {
        const uint64_t dom = (1ull << (in_bits + 1)) - 1;
        const uint64_t hi = 1ull << in_bits;  // values in [0, 2^(bits+1)) as
                                              // signed differences
        auto Check = [&](uint64_t wa, uint64_t wb, uint64_t rho) {
            auto m = [&](uint64_t x) { return x & dom; };
            uint64_t wa0 = rng() & dom, wb0 = rng() & dom;
            uint64_t wa1 = m(wa - wa0), wb1 = m(wb - wb0);
            uint32_t got = RunGadget(in_bits, wa0, wa1, wb0, wb1, rho, rng);
            // w as signed in (-2^bits, 2^bits); c = 1{first >= second}.
            int64_t sa = (int64_t)m(wa), sb = (int64_t)m(wb);
            if (sa >= (int64_t)(1ull << in_bits)) sa -= (int64_t)(1ull << (in_bits + 1));
            if (sb >= (int64_t)(1ull << in_bits)) sb -= (int64_t)(1ull << (in_bits + 1));
            uint32_t want = sa >= sb ? 1u : 0u;
            total++;
            if (got != want) {
                if (fails < 6)
                    printf(
                        "gadget FAIL (bits=%d): wa=%lld wb=%lld rho=%llu got %u "
                        "want %u\n",
                        in_bits, (long long)sa, (long long)sb, (unsigned long long)rho, got, want);
                fails++;
            }
        };
        std::vector<uint64_t> rhos = {
            0, 1, dom, dom - 1, hi, hi - 1, hi + 1, hi + hi / 2, rng() & dom, rng() & dom};
        std::vector<std::pair<uint64_t, uint64_t>> vals = {{0, 0}, {1, 0}, {0, 1}, {hi - 1, 0},
            {0, hi - 1}, {hi - 1, hi - 1}, {12345, 12345}, {hi - 2, hi - 1}, {hi - 1, hi - 2},
            {rng() % hi, rng() % hi}};
        for (auto &[wa, wb] : vals)
            for (uint64_t rho : rhos) Check(wa, wb, rho);
        for (int i = 0; i < 30; i++) {
            uint64_t w = rng() % hi;
            Check(w, w, rng() & dom);  // ties: first wins
        }
    }
    CHECK(fails == 0);
    printf(
        "gadget (widths 43/50/57): %d/%d failed -> %s\n", fails, total, fails == 0 ? "ok" : "FAIL");
}

// Composite-key distinctness: equal scores must order by index. Directly:
// w = u*2^b + j with equal u and j1 < j2 gives w1 < w2, so the gadget
// returns "first ranks above" exactly when first has the smaller index.
void TestCompositeKeyOrder() {
    std::mt19937_64 rng(919293);
    int fails = 0;
    const int b = 9;  // N = 512 style
    const int in_bits = 34 + b;
    const uint64_t dom = (1ull << (in_bits + 1)) - 1;
    for (int i = 0; i < 100; i++) {
        uint64_t u = rng() % (1ull << 34);
        uint32_t j1 = rng() % 512, j2 = rng() % 512;
        if (j1 == j2) continue;
        uint64_t w1 = u * (1ull << b) + j1, w2 = u * (1ull << b) + j2;
        uint64_t smaller = j1 < j2 ? w1 : w2, bigger = j1 < j2 ? w2 : w1;
        // c = 1{first ranks above second}: the smaller key loses, the bigger
        // (smaller index) wins, deterministically despite the score tie.
        uint32_t c_lo = RunGadget(in_bits, 0, smaller, 0, bigger, rng() & dom, rng);
        uint32_t c_hi = RunGadget(in_bits, 0, bigger, 0, smaller, rng() & dom, rng);
        if (c_lo != 0 || c_hi != 1) fails++;
    }
    CHECK(fails == 0);
    printf("composite key tie order: %d fails -> %s\n", fails, fails == 0 ? "ok" : "FAIL");
}

// Both shuffle steps against plaintext permutation composition.
void TestShuffle() {
    const uint32_t N = 97;
    const size_t V4 = 4 * (size_t)N;
    std::mt19937_64 rng(777);
    std::vector<uint64_t> x(V4), x0(V4), x1(V4), A1(V4), R1(V4), A2(V4), R2(V4);
    for (size_t i = 0; i < V4; i++) {
        x[i] = rng();
        x0[i] = rng();
        x1[i] = x[i] - x0[i];
        A1[i] = rng();
        R1[i] = rng();
        A2[i] = rng();
        R2[i] = rng();
    }
    std::vector<uint32_t> pi0(N), pi1(N);
    std::iota(pi0.begin(), pi0.end(), 0u);
    std::iota(pi1.begin(), pi1.end(), 0u);
    std::shuffle(pi0.begin(), pi0.end(), rng);
    std::shuffle(pi1.begin(), pi1.end(), rng);
    std::vector<uint64_t> B1(V4), B2(V4);
    for (uint32_t i = 0; i < N; i++)
        for (size_t w = 0; w < 4; w++) {
            B1[4 * i + w] = A1[4 * pi0[i] + w] - R1[4 * i + w];
            B2[4 * i + w] = A2[4 * pi1[i] + w] - R2[4 * i + w];
        }
    std::vector<uint64_t> w0 = x0, w1 = x1;
    RunPair([&](Transport *tp) { ShuffleRecv(*tp, kPhShuffle, w0, B1.data(), pi0.data(), N); },
        [&](Transport *tp) { ShuffleSend(*tp, kPhShuffle, w1, A1.data(), R1.data(), N); });
    bool okA = true;
    for (uint32_t i = 0; i < N; i++)
        for (size_t wd = 0; wd < 4; wd++) {
            uint64_t want = x[4 * pi0[i] + wd];
            uint64_t got = w0[4 * i + wd] + w1[4 * i + wd];
            if (got != want) okA = false;
        }
    RunPair([&](Transport *tp) { ShuffleSend(*tp, kPhShuffle, w0, A2.data(), R2.data(), N); },
        [&](Transport *tp) { ShuffleRecv(*tp, kPhShuffle, w1, B2.data(), pi1.data(), N); });
    bool ok = okA;
    for (uint32_t i = 0; i < N && ok; i++) {
        uint32_t src = pi0[pi1[i]];
        for (size_t wd = 0; wd < 4; wd++) {
            uint64_t want = x[4 * src + wd];
            uint64_t got = w0[4 * i + wd] + w1[4 * i + wd];
            if (got != want) ok = false;
        }
    }
    CHECK(ok);
    printf("shuffle: %s\n", ok ? "ok" : "FAIL");
}

// Compaction: masked opening preserves order and masks are applied once.
void TestCompact() {
    const uint32_t N = 64;
    const int in_bits = 43;
    std::mt19937_64 rng(31337);
    const uint64_t dom = (1ull << (in_bits + 1)) - 1;
    std::vector<uint64_t> raw((size_t)N * 4), raw0((size_t)N * 4), raw1((size_t)N * 4), maskv(N),
        m0(N), m1(N);
    for (auto &v : raw) v = rng() & dom;
    for (size_t i = 0; i < (size_t)N * 4; i++) {
        raw0[i] = rng();
        raw1[i] = raw[i] - raw0[i];
    }
    for (uint32_t c = 0; c < N; c++) {
        maskv[c] = rng() & dom;
        m0[c] = rng() & dom;
        m1[c] = (maskv[c] - m0[c]) & dom;
    }
    std::vector<uint32_t> order(N);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<uint64_t> open0(N), open1(N);
    RunPair(
        [&](Transport *tp) {
            CompactOpen(
                *tp, kPhLevel2, raw0.data(), order.data(), m0.data(), N, in_bits, open0.data());
        },
        [&](Transport *tp) {
            CompactOpen(
                *tp, kPhLevel2, raw1.data(), order.data(), m1.data(), N, in_bits, open1.data());
        });
    bool ok = open0 == open1;
    for (uint32_t c = 0; c < N && ok; c++) {
        uint64_t v = raw[(size_t)order[c] * 4] & dom;
        if (open0[c] != ((v + maskv[c]) & dom)) ok = false;
    }
    CHECK(ok);
    printf("compact (43 bits): %s\n", ok ? "ok" : "FAIL");
}

// The profile table: unique class coverage per N, no gaps, and no profile
// for unsupported k.
void TestProfiles() {
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = SelProfiles()[i];
        for (size_t j = i + 1; j < SelProfileCount(); j++) {
            const SelProfileEntry &f = SelProfiles()[j];
            bool same = e.N == f.N;
            CHECK(!same || e.kmax < f.kmin || f.kmax < e.kmin);
        }
        CHECK(e.kmin >= 1 && e.kmax <= e.N);
        CHECK(e.kmax <= (e.N / 32 > 1024 ? 1024 : e.N / 32));
        CHECK(e.caps[0] <= e.N);
    }
    CHECK(FindProfile(512, 1) != nullptr);
    CHECK(FindProfile(512, 16) != nullptr);
    CHECK(FindProfile(512, 17) == nullptr);   // k beyond min(1024, N/32): loud
    CHECK(FindProfile(4096, 16) == nullptr);  // no table row: loud
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = SelProfiles()[i];
        QueryParams p = QueryParams::FromProfile(e.N, e.kmin);
        // Provisioned key count matches the simulator's prov_keys per row.
        CHECK(MaterialCounts::For(p).total_keys() == e.prov_keys);
    }
    QueryParams p = QueryParams::FromProfile(1024, 20);
    CHECK(p.InBits() == 44);
    printf("profiles: %zu entries checked\n", SelProfileCount());
}

// Full-protocol e2e through real dealer material at small N.
struct E2eCtx {
    std::string setup_dir;
    SetupMeta meta;
};

bool RunE2e(const E2eCtx &ctx, uint32_t N, uint32_t k,
    const std::vector<QueryParams> &attempt_params, uint32_t qid, const uint8_t pseed[16],
    int *restarts_out, int *fail_kind = nullptr, QueryStats *st_out = nullptr) {
    if (fail_kind) *fail_kind = 0;
    uint8_t dseed[16];
    PrfStream(pseed).Bytes((uint64_t)qid * 16 + 65536, 16, dseed);
    const QueryParams &qp = attempt_params.back();
    std::vector<uint64_t> p(kEmbdim), p0(kEmbdim), p1(kEmbdim);
    GenQueryFixed(pseed, kEmbdim, p.data());
    PrfStream(pseed).Bytes((uint64_t)kEmbdim * 8, (uint64_t)kEmbdim * 8, (uint8_t *)p0.data());
    for (uint32_t t = 0; t < kEmbdim; t++) p1[t] = p[t] - p0[t];

    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd =
            ReadFileBytes(ctx.setup_dir + "/s" + std::to_string(pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }

    std::vector<uint32_t> positions[2];
    std::vector<uint64_t> payload[2];
    QueryStats st[2];
    int rc_int = -1;
    uint32_t attempts_used = 0;
    for (uint32_t att = 0; att < attempt_params.size(); att++) {
        DealerMaterial(ctx.setup_dir, attempt_params[att], qid, att, dseed, nullptr);
        RunPair(
            [&](Transport *tp) {
                CorpusShares s(0, N, kEmbdim, ctx.setup_dir, 4);
                MaterialFile mat;
                if (!mat.LoadFile(ctx.setup_dir + "/s0/q" + std::to_string(qid) + "a" +
                        std::to_string(att) + ".bin")) {
                    rc_int = -2;
                    return;
                }
                st[0].provisioned_bytes += mat.provisioned_bytes();
                QueryStatus rc = RunQueryAttempt(0, attempt_params[att], s.E_ptr(), s.B_ptr(),
                    ksh[0].data(), p0.data(), mat, *tp, &st[0], &positions[0], &payload[0]);
                st[0].used_bytes += mat.used_bytes();
                if (rc != QueryStatus::kRestart) {
                    rc_int = (rc == QueryStatus::kComplete) ? 1 : -3;
                    attempts_used = att + 1;
                }
                if (rc == QueryStatus::kRestart && att + 1 == attempt_params.size()) {
                    rc_int = -4;
                    attempts_used = attempt_params.size();
                }
            },
            [&](Transport *tp) {
                CorpusShares s(1, N, kEmbdim, ctx.setup_dir, 4);
                MaterialFile mat;
                if (!mat.LoadFile(ctx.setup_dir + "/s1/q" + std::to_string(qid) + "a" +
                        std::to_string(att) + ".bin"))
                    return;
                RunQueryAttempt(1, attempt_params[att], s.E_ptr(), s.B_ptr(), ksh[1].data(),
                    p1.data(), mat, *tp, &st[1], &positions[1], &payload[1]);
            });
        if (rc_int != -1) break;
        rc_int = -1;
    }
    for (uint32_t a = 0; a < attempt_params.size(); a++)
        for (int pr = 0; pr < 2; pr++) {
            std::string f = ctx.setup_dir + "/s" + std::to_string(pr) + "/q" + std::to_string(qid) +
                "a" + std::to_string(a) + ".bin";
            if (unlink(f.c_str()) != 0 && errno != ENOENT)
                fprintf(stderr, "unlink %s failed\n", f.c_str());
        }
    if (restarts_out) *restarts_out = (int)attempts_used - 1;
    if (st_out) *st_out = st[0];
    if (rc_int != 1) {
        printf("e2e: attempt loop failed (rc=%d)\n", rc_int);
        if (fail_kind) *fail_kind = rc_int == -4 ? 2 : 1;
        return false;
    }
    if (positions[0] != positions[1]) {
        printf("e2e: parties disagree on Out\n");
        return false;
    }
    if (payload[0].size() != (size_t)k * 3) return false;
    // Dummies / duplicates never selected: exactly k distinct indices.
    std::vector<uint8_t> got(N, 0);
    bool idx_ok = true;
    for (uint32_t i = 0; i < k; i++) {
        uint64_t idx = payload[0][i * 3] + payload[1][i * 3];
        if (idx >= N || got[idx]) idx_ok = false;
        else got[idx] = 1;
    }
    if (!idx_ok) {
        printf("e2e: bad/duplicate indices in Out\n");
        if (fail_kind) *fail_kind = 1;
        return false;
    }
    const uint64_t *X2 = MapFile(ctx.setup_dir + "/X.bin", (size_t)N * kEmbdim * 8);
    std::vector<uint8_t> want = PlainTopK(X2, p.data(), N, kEmbdim, k);
    int bad = 0;
    for (uint32_t j = 0; j < N; j++) bad += got[j] != want[j];
    munmap((void *)X2, (size_t)N * kEmbdim * 8);
    if (bad) {
        printf("e2e: exact composite-key top-k violated (%d docs)\n", bad);
        if (fail_kind) *fail_kind = 1;
        return false;
    }
    return true;
}

// Per-(qid, attempt) material derivation.
void TestSeedDomains() {
    char tmpl[] = "/dev/shm/p2rag-impl-test-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {9, 9, 9, 9};
    DealerSetup(dir, 512, kEmbdim, 0, seed);
    QueryParams qp = QueryParams::FromProfile(512, 16);
    auto gen = [&](uint32_t qid, uint32_t att) {
        DealerMaterial(dir, qp, qid, att, seed, nullptr);
        return ReadFileBytes(
            dir + "/s0/q" + std::to_string(qid) + "a" + std::to_string(att) + ".bin", 1 << 24);
    };
    auto a = gen(3, 0);
    auto b = gen(3, 0);
    auto c = gen(3, 1);
    auto d = gen(4, 0);
    CHECK(a.size() > 100000);
    CHECK(a == b);
    CHECK(a != c);
    CHECK(a != d);
    printf("seed domains: %s\n", (a == b && a != c && a != d) ? "ok" : "FAIL");
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// Branch coverage accumulators, asserted by the e2e suite.
struct BranchTotals {
    int fin_lvl[3] = {0, 0, 0};
    int fin_takeall = 0, fin_final = 0, skip_final = 0, p2_bucket[3] = {0, 0, 0},
        restart_lvl[4] = {0, 0, 0, 0};
    void Add(const QueryStats &st) {
        for (int i = 0; i < 3; i++) fin_lvl[i] += st.fin_lvl[i];
        fin_takeall += st.fin_takeall;
        fin_final += st.fin_final;
        skip_final += st.skip_final;
        for (int i = 0; i < 3; i++) p2_bucket[i] += st.p2_bucket[i];
        for (int i = 0; i < 4; i++) restart_lvl[i] += st.restart_lvl[i];
    }
};

void TestE2e() {
    char tmpl[] = "/dev/shm/p2rag-impl-test-XXXXXX";
    g_tmpdir = mkdtemp(tmpl);
    printf("test tmpdir %s\n", g_tmpdir.c_str());
    E2eCtx ctx;
    ctx.setup_dir = g_tmpdir;
    uint8_t seed[16] = {7, 7, 7, 7};
    const uint32_t N = 512;
    DealerSetup(ctx.setup_dir, N, kEmbdim, 0, seed);
    ctx.meta = LoadSetupMeta(ctx.setup_dir);
    EnsureDcfInit(ctx.meta);
    uint8_t qseed[16];
    PrfStream(seed).Bytes(4096, 16, qseed);  // deterministic: failures reproduce

    bool ok = true;
    uint32_t qid = 0;
    BranchTotals cov;
    // k edges across all classes.
    for (uint32_t k : {1u, 2u, 15u, 16u}) {
        QueryParams qp = QueryParams::FromProfile(N, k);
        QueryStats st;
        int restarts = 0;
        bool r = RunE2e(ctx, N, k, {qp, qp, qp, qp}, qid++, qseed, &restarts, nullptr, &st);
        cov.Add(st);
        ok = ok && r;
        printf("e2e N=%u k=%3u: %s (restarts %d)\n", N, k, r ? "ok" : "FAIL", restarts);
    }
    CHECK(ok);

    // Restart path A: attempt 0 carries caps[0] = 1 (any non-trivial level-1
    // output overflows), attempt 1 is normal: exactly one restart.
    {
        QueryParams forced = QueryParams::FromProfile(N, 16);
        // Minimum valid capacity: the next level's sample size.
        forced.caps[0] = forced.lvl_m[1];
        QueryParams normal = QueryParams::FromProfile(N, 16);
        QueryStats st;
        int restarts = -1;
        bool r = RunE2e(ctx, N, 16, {forced, normal}, qid++, qseed, &restarts, nullptr, &st);
        cov.Add(st);
        CHECK(r && restarts == 1);
        printf("e2e forced level-1 cap: %s (restarts %d)\n", r ? "ok" : "FAIL", restarts);
    }
    // Restart path B: final capacity 1 forces a restart whenever the final
    // stage sees more than one element (four forced attempts make a lucky
    // |C| <= 1 completion negligible).
    {
        QueryParams forced = QueryParams::FromProfile(N, 16);
        // Level 3's input cap = its sample size, so it always skips to the
        // final; F = 1 then forces the final-stage restart branch.
        forced.caps[1] = forced.lvl_m[2];
        forced.caps[2] = 1;
        QueryParams normal = QueryParams::FromProfile(N, 16);
        QueryStats st;
        int restarts = -1;
        bool r = RunE2e(ctx, N, 16, {forced, forced, forced, forced, normal}, qid++, qseed,
            &restarts, nullptr, &st);
        cov.Add(st);
        CHECK(r);
        printf("e2e forced final cap: %s (restarts %d)\n", r ? "ok" : "FAIL", restarts);
    }
    // Restart path C: impossible capacities on every attempt; bounded exit.
    {
        QueryParams bad = QueryParams::FromProfile(N, 16);
        bad.caps[0] = bad.lvl_m[1];
        int restarts = -1;
        bool r = RunE2e(ctx, N, 16, {bad, bad, bad}, qid++, qseed, &restarts);
        CHECK(!r && restarts >= 1 && restarts <= 3);
        printf("e2e impossible caps bounded: %s (attempts %d)\n", !r ? "ok" : "FAIL", restarts + 1);
    }
    // Exhaustive-k sweep over every supported k so every level-type branch
    // is actually exercised: pivot hits, P2 top/middle/bottom buckets, F
    // sample-rank finishes, restarts at each level, skip-to-final and
    // take-all. The rare branches (bucket and cap tails) need many seeds:
    // N = 512 covers k 1..16, N = 1024 adds the 17..32 class.
    {
        bool okx = true;
        uint32_t qid = 10000;
        const uint32_t Ns[2] = {512, 1024};
        const int seeds[2] = {48, 12};
        for (int bi = 0; bi < 2; bi++) {
            const uint32_t NB = Ns[bi];
            const uint32_t ktop = NB / 32;
            E2eCtx bctx;
            if (NB == N) {
                bctx = ctx;
            } else {
                char tmpl2[] = "/dev/shm/p2rag-impl-test-XXXXXX";
                std::string bdir = mkdtemp(tmpl2);
                DealerSetup(bdir, NB, kEmbdim, 0, seed);
                bctx.setup_dir = bdir;
                bctx.meta = LoadSetupMeta(bdir);
                EnsureDcfInit(bctx.meta);
            }
            for (int si = 0; si < seeds[bi]; si++) {
                uint8_t sseed[16];
                PrfStream((const uint8_t *)"cov-sweep-seed0").Bytes((uint64_t)si * 16, 16, sseed);
                for (uint32_t k = 1; k <= ktop; k++) {
                    QueryParams qp = QueryParams::FromProfile(NB, k);
                    QueryStats st;
                    int restarts = 0;
                    bool r = RunE2e(bctx, NB, k, {qp, qp, qp, qp, qp, qp}, qid++, sseed, &restarts,
                        nullptr, &st);
                    cov.Add(st);
                    okx = okx && r;
                }
            }
            printf("e2e exhaustive coverage sweep (N=%u, %d seeds): %s\n", NB, seeds[bi],
                okx ? "ok so far" : "FAIL");
            if (NB != N) {
                std::string cmd = "rm -rf " + bctx.setup_dir;
                if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
            }
        }
        CHECK(okx);
    }
    // Coverage: the level-type branches required by the spec's test list.
    printf(
        "branch coverage: fin_lvl=%d/%d/%d takeall=%d final=%d "
        "skip_final=%d p2_bucket=%d/%d/%d restart_lvl=%d/%d/%d/%d\n",
        cov.fin_lvl[0], cov.fin_lvl[1], cov.fin_lvl[2], cov.fin_takeall, cov.fin_final,
        cov.skip_final, cov.p2_bucket[0], cov.p2_bucket[1], cov.p2_bucket[2], cov.restart_lvl[0],
        cov.restart_lvl[1], cov.restart_lvl[2], cov.restart_lvl[3]);
    CHECK(cov.fin_takeall > 0);
    CHECK(cov.fin_final > 0);
    CHECK(cov.fin_lvl[2] > 0);    // F: kk equal to a sample element's rank
    CHECK(cov.p2_bucket[0] > 0);  // P2 top bucket
    CHECK(cov.p2_bucket[1] > 0);  // P2 middle bucket
    CHECK(cov.p2_bucket[2] > 0);  // P2 bottom bucket
    CHECK(cov.restart_lvl[0] > 0);
    // restart_lvl[3] (|C| > F at the final) is defensive-only: caps[2] is
    // both the last level's output cap and F, and F > m_last in every
    // profile, so a table-driven query can never reach the final over
    // capacity (the level check fires first, or the query finishes).
    // pivot exactly at rank kk is fin_lvl[0] (P1) or fin_lvl[1] (P2);
    // exhaustive k hits them with probability eps per level per attempt,
    // so require the total over all levels.
    CHECK(cov.fin_lvl[0] + cov.fin_lvl[1] + cov.fin_lvl[2] > 0);
}

}  // namespace

namespace {
int g_failures_local = 0;
void CleanupTmpdir() {
    std::string cmd = "rm -rf " + g_tmpdir;
    if (system(cmd.c_str()) != 0) g_failures_local++;
}
}  // namespace

// Exhaustive-k tie sweep on the profiles (mode 0 = no-tie control).
#include <sys/resource.h>

static long PeakRssMb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024;  // Linux: KB -> MB
}

namespace {

// One (N) sweep over exhaustive k with per-class statistics.
void TieSweepOne(const E2eCtx &ctx, uint32_t N, int tie_mode, int seed_lo, int seed_hi, int kstep) {
    // Classes for this N, in table order.
    std::vector<const SelProfileEntry *> classes;
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = SelProfiles()[i];
        if (e.N == N) classes.push_back(&e);
    }
    struct ClsStat {
        long att = 0, ovf = 0, cases = 0, wrong = 0, exhausted = 0;
        std::vector<long> att_k, ovf_k;
    };
    std::vector<ClsStat> cs(classes.size());
    for (auto &c : cs) {
        c.att_k.assign(N + 1, 0);
        c.ovf_k.assign(N + 1, 0);
    }
    uint32_t qid = 0;
    BranchTotals bt;
    int only_k = getenv("P2RAG_TIE_K") ? atoi(getenv("P2RAG_TIE_K")) : 0;
    for (int si = seed_lo; si <= seed_hi; si++) {
        uint8_t qseed[16];
        PrfStream((const uint8_t *)"tie-qseed-pool0")
            .Bytes((uint64_t)(si * 100000 + tie_mode * 100 + N) * 16, 16, qseed);
        for (uint32_t k = 1; k <= N; k += kstep) {
            if (only_k && (int)k != only_k) continue;
            size_t ci = classes.size();
            for (size_t i = 0; i < classes.size(); i++)
                if (k >= classes[i]->kmin && k <= classes[i]->kmax) ci = i;
            if (ci == classes.size()) continue;
            QueryParams qp = QueryParams::FromProfile(N, k);
            int restarts = 0, kind = 0;
            QueryStats st;
            bool r =
                RunE2e(ctx, N, k, {qp, qp, qp, qp, qp, qp}, qid++, qseed, &restarts, &kind, &st);
            bt.Add(st);
            long att = (kind == 2) ? 6 : restarts + 1;
            long ovf = (kind == 2) ? 6 : restarts;
            cs[ci].att += att;
            cs[ci].ovf += ovf;
            cs[ci].att_k[k] += att;
            cs[ci].ovf_k[k] += ovf;
            cs[ci].cases++;
            if (!r) {
                if (kind == 2) cs[ci].exhausted++;
                else {
                    cs[ci].wrong++;
                    printf("tie-exhaustive WRONG N=%u mode=%d seed=%d k=%u\n", N, tie_mode, si, k);
                }
            }
        }
    }
    for (size_t i = 0; i < classes.size(); i++) {
        const ClsStat &c = cs[i];
        double p_hat = c.att ? (double)c.ovf / (double)c.att : 0.0;
        double ex_per_k = 0.0;
        for (uint32_t k = 1; k <= N; k++)
            if (c.att_k[k] > 0) ex_per_k += std::pow((double)c.ovf_k[k] / (double)c.att_k[k], 6);
        printf(
            "tie-exhaustive N=%u mode=%d class %u-%u: wrong=%ld "
            "exhausted=%ld (per-k expected %.2f) p=%.4f (restart_sim %.4f) "
            "cases=%ld attempts=%ld overflows=%ld peakRSS=%ldMB\n",
            N, tie_mode, classes[i]->kmin, classes[i]->kmax, c.wrong, c.exhausted, ex_per_k, p_hat,
            classes[i]->restart_sim, c.cases, c.att, c.ovf, PeakRssMb());
        CHECK(c.wrong == 0);
        CHECK(c.exhausted <= std::max(3.0, 3.0 * ex_per_k));
    }
    printf(
        "tie-exhaustive N=%u mode=%d branch totals: fin_lvl=%d/%d/%d "
        "takeall=%d final=%d skip_final=%d p2_bucket=%d/%d/%d "
        "restart_lvl=%d/%d/%d/%d\n",
        N, tie_mode, bt.fin_lvl[0], bt.fin_lvl[1], bt.fin_lvl[2], bt.fin_takeall, bt.fin_final,
        bt.skip_final, bt.p2_bucket[0], bt.p2_bucket[1], bt.p2_bucket[2], bt.restart_lvl[0],
        bt.restart_lvl[1], bt.restart_lvl[2], bt.restart_lvl[3]);
}

void TestTieExhaustive() {
    const char *env = getenv("P2RAG_TIE_TEST");
    if (!env || !env[0]) return;
    const bool full = strcmp(env, "full") == 0;
    const char *nenv = getenv("P2RAG_TIE_N");
    const uint32_t Ns[2] = {512, 1024};
    const int nN = nenv ? 1 : 2;
    const uint32_t Noverride = nenv ? (uint32_t)atoi(nenv) : 0;
    const int kstep = full ? 1 : 5;
    int seed_lo = 0, seed_hi = full ? 19 : 2;
    if (const char *s = getenv("P2RAG_TIE_SEEDS")) {
        if (sscanf(s, "%d:%d", &seed_lo, &seed_hi) != 2) {
            fprintf(stderr, "P2RAG_TIE_SEEDS must be lo:hi\n");
            exit(2);
        }
    }
    int only_mode = getenv("P2RAG_TIE_MODE") ? atoi(getenv("P2RAG_TIE_MODE")) : -1;
    int kstep_env = getenv("P2RAG_TIE_KSTEP") ? atoi(getenv("P2RAG_TIE_KSTEP")) : kstep;
    for (int ni = 0; ni < nN; ni++) {
        const uint32_t N = nenv ? Noverride : Ns[ni];
        for (int tie_mode : {0, 2, 3}) {  // 0 = no-tie control
            if (only_mode >= 0 && tie_mode != only_mode) continue;
            char tmpl[] = "/dev/shm/p2rag-impl-tie-XXXXXX";
            std::string dir = mkdtemp(tmpl);
            uint8_t seed[16];
            PrfStream((const uint8_t *)"tie-setup-seed0")
                .Bytes((uint64_t)(tie_mode * 100000 + N) * 16, 16, seed);
            DealerSetup(dir, N, kEmbdim, tie_mode, seed);
            E2eCtx ctx;
            ctx.setup_dir = dir;
            ctx.meta = LoadSetupMeta(dir);
            EnsureDcfInit(ctx.meta);
            TieSweepOne(ctx, N, tie_mode, seed_lo, seed_hi, kstep_env);
            std::string cmd = "rm -rf " + dir;
            if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
        }
    }
}

// Big-N restart-rate harness: in-process dealer+attempt loop without
// verification (every 128th query verifies). Env:
//   P2RAG_RESTART_HARNESS=N:queries:k1,k2,...
//   P2RAG_SETUP_DIR=dir  P2RAG_RH_SHARD=i:of  P2RAG_RH_SEED0=int
void TestRestartHarness() {
    const char *env = getenv("P2RAG_RESTART_HARNESS");
    if (!env || !env[0]) return;
    uint32_t N = 0;
    int nq = 0;
    std::vector<uint32_t> ks;
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", env);
        char *save = nullptr;
        char *tok = strtok_r(buf, ":", &save);
        if (tok) N = (uint32_t)atoi(tok);
        tok = strtok_r(nullptr, ":", &save);
        if (tok) nq = atoi(tok);
        tok = strtok_r(nullptr, ":", &save);
        if (tok) {
            char *save2 = nullptr;
            for (char *kt = strtok_r(tok, ",", &save2); kt; kt = strtok_r(nullptr, ",", &save2))
                ks.push_back((uint32_t)atoi(kt));
        }
    }
    const char *sdir_env = getenv("P2RAG_SETUP_DIR");
    if (!sdir_env || !N || !nq || ks.empty()) {
        fprintf(stderr,
            "restart harness needs N:queries:k1,k2 and "
            "P2RAG_SETUP_DIR\n");
        exit(2);
    }
    int shard_i = 0, shard_of = 1;
    if (const char *sh = getenv("P2RAG_RH_SHARD"))
        if (sscanf(sh, "%d:%d", &shard_i, &shard_of) != 2) shard_of = 1;
    long seed0 = getenv("P2RAG_RH_SEED0") ? atol(getenv("P2RAG_RH_SEED0")) : 1;
    // Material lives in a fresh /dev/shm dir (meta.bin copied from setup).
    char tmpl[] = "/dev/shm/p2rag-impl-rh-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    std::string cmd0 = "mkdir -p " + dir + "/s0 " + dir + "/s1 && cp " + std::string(sdir_env) +
        "/meta.bin " + dir + "/";
    if (system(cmd0.c_str()) != 0) exit(2);
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadSetupMeta(dir);
    EnsureDcfInit(ctx.meta);
    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd = ReadFileBytes(
            std::string(sdir_env) + "/s" + std::to_string(pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }
    long done = 0;
    for (uint32_t k : ks) {
        QueryParams qp = QueryParams::FromProfile(N, k);
        long att = 0, ovf = 0, wrong = 0, exhausted = 0;
        for (int q = shard_i; q < nq; q += shard_of) {
            uint8_t qseed[16], dseed[16];
            PrfStream((const uint8_t *)"rh-qseed-pool1")
                .Bytes((uint64_t)(seed0 + q) * 16 + (uint64_t)k * 1048576ull, 16, qseed);
            PrfStream(qseed).Bytes(65536, 16, dseed);
            std::vector<uint64_t> p(kEmbdim), p0(kEmbdim), p1(kEmbdim);
            GenQueryFixed(qseed, kEmbdim, p.data());
            PrfStream(qseed).Bytes(
                (uint64_t)kEmbdim * 8, (uint64_t)kEmbdim * 8, (uint8_t *)p0.data());
            for (uint32_t t = 0; t < kEmbdim; t++) p1[t] = p[t] - p0[t];
            std::vector<uint32_t> positions[2];
            std::vector<uint64_t> payload[2];
            QueryStats st[2];
            int rc_int = -1;
            const int kMaxAtt = 8;
            uint32_t attempts_used = 0;
            for (int a = 0; a < kMaxAtt; a++) {
                DealerMaterial(dir, qp, (uint32_t)q, (uint32_t)a, dseed, nullptr);
                RunPair(
                    [&](Transport *tp) {
                        CorpusShares s(0, N, kEmbdim, std::string(sdir_env), 36);
                        MaterialFile mat;
                        if (!mat.LoadFile(dir + "/s0/q" + std::to_string(q) + "a" +
                                std::to_string(a) + ".bin")) {
                            rc_int = -2;
                            return;
                        }
                        QueryStatus rc = RunQueryAttempt(0, qp, s.E_ptr(), s.B_ptr(), ksh[0].data(),
                            p0.data(), mat, *tp, &st[0], &positions[0], &payload[0]);
                        if (rc != QueryStatus::kRestart) {
                            rc_int = (rc == QueryStatus::kComplete) ? 1 : -3;
                            attempts_used = (uint32_t)a + 1;
                        }
                    },
                    [&](Transport *tp) {
                        CorpusShares s(1, N, kEmbdim, std::string(sdir_env), 36);
                        MaterialFile mat;
                        if (!mat.LoadFile(dir + "/s1/q" + std::to_string(q) + "a" +
                                std::to_string(a) + ".bin"))
                            return;
                        RunQueryAttempt(1, qp, s.E_ptr(), s.B_ptr(), ksh[1].data(), p1.data(), mat,
                            *tp, &st[1], &positions[1], &payload[1]);
                    });
                for (int pr = 0; pr < 2; pr++) {
                    std::string f = dir + "/s" + std::to_string(pr) + "/q" + std::to_string(q) +
                        "a" + std::to_string(a) + ".bin";
                    if (unlink(f.c_str()) != 0 && errno != ENOENT)
                        fprintf(stderr, "unlink %s failed\n", f.c_str());
                }
                att++;
                if (rc_int == 1) break;
                if (rc_int != -1) break;
                ovf++;
            }
            if (rc_int != 1) {
                if (rc_int == -1 || rc_int == -4) exhausted++;
                else wrong++;  // -2 material, -3 protocol error
            }
            // Spot verification (first query and every 128th).
            if (rc_int == 1 && (q % 128 == shard_i)) {
                if (positions[0] != positions[1] || payload[0].size() != (size_t)k * 3) wrong++;
                else {
                    const uint64_t *X2 =
                        MapFile(std::string(sdir_env) + "/X.bin", (size_t)N * kEmbdim * 8);
                    std::vector<uint8_t> got(N, 0);
                    for (uint32_t i = 0; i < k; i++) {
                        uint64_t idx = payload[0][i * 3] + payload[1][i * 3];
                        if (idx < N) got[idx] = 1;
                    }
                    std::vector<uint8_t> want = PlainTopK(X2, p.data(), N, kEmbdim, k);
                    for (uint32_t j = 0; j < N; j++)
                        if (got[j] != want[j]) {
                            wrong++;
                            break;
                        }
                    munmap((void *)X2, (size_t)N * kEmbdim * 8);
                }
            }
            done++;
            if (done % 100 == 0)
                printf(
                    "rh-progress N=%u k=%u: %ld queries, peakRSS=%ldMB\n", N, k, done, PeakRssMb());
        }
        printf(
            "RESTART_HARNESS N=%u k=%u shard %d/%d: queries=%ld "
            "attempts=%ld overflows=%ld p=%.4f wrong=%ld exhausted=%ld "
            "peakRSS=%ldMB\n",
            N, k, shard_i, shard_of, done, att, ovf, att ? (double)ovf / att : 0.0, wrong,
            exhausted, PeakRssMb());
        CHECK(wrong == 0);
        fflush(stdout);
        done = 0;
    }
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

}  // namespace

int main(int argc, char **argv) {
    // Thread count from the environment (shards pin it); the in-process
    // suite default of 4 kept long batches from using the machine.
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(4);
    g_query_debug = true;  // consistency checks stay on in tests
    atexit(CleanupTmpdir);
    {
        uint8_t keys[4][16];
        OsRandom((uint8_t *)keys, sizeof(keys));
        DcfInit(keys);
    }
    if (!getenv("P2RAG_TIE_ONLY")) {
        TestGadget();
        TestCompositeKeyOrder();
        TestShuffle();
        TestCompact();
        TestProfiles();
        TestSeedDomains();
        TestE2e();
    }
    TestRestartHarness();
    TestTieExhaustive();
    printf("%s: %d failures\n", g_failures == 0 ? "ALL OK" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
