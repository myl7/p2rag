// Unit tests + in-process e2e tests (p2rag_test).
//
// Covers the selection protocol: the comparison gadget (wrap boundaries +
// ties at the composite-key width), both shuffle steps against plaintext
// permutation composition, compaction, the profile table, per-(qid,
// attempt) seed domains, per-level-type e2e correctness at the k edges,
// forced-capacity restarts, the exhaustive-k tie harness (profile-driven,
// sharded), and the big-N restart-rate harness.

#include <arpa/inet.h>
#include <dirent.h>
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
#include <atomic>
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
// returns "first ranks above" exactly when first has the larger index.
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
        // (larger index) wins, deterministically despite the score tie.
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
    uint64_t trail_in = 0x123456789abcdef0, trail_out = 0;
    RunPair(
        [&](Transport *tp) {
            ShuffleRecv(*tp, kPhShuffle, w0, B1.data(), pi0.data(), N, &trail_out);
        },
        [&](Transport *tp) {
            ShuffleSend(*tp, kPhShuffle, w1, A1.data(), R1.data(), N, trail_in);
        });
    CHECK(trail_out == trail_in);  // the trailing share word rides the step
    bool okA = true;
    for (uint32_t i = 0; i < N; i++)
        for (size_t wd = 0; wd < 4; wd++) {
            uint64_t want = x[4 * pi0[i] + wd];
            uint64_t got = w0[4 * i + wd] + w1[4 * i + wd];
            if (got != want) okA = false;
        }
    RunPair(
        [&](Transport *tp) {
            ShuffleSend(*tp, kPhShuffle, w0, A2.data(), R2.data(), N, trail_in + 1);
        },
        [&](Transport *tp) {
            uint64_t t = 0;
            ShuffleRecv(*tp, kPhShuffle, w1, B2.data(), pi1.data(), N, &t);
            CHECK(t == trail_in + 1);
        });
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

// The interval-arc identity ok = 1{x < U} - 1{x < L} + 1{L > U} (all in
// Z_{2^32}) reconstructs the arc indicator 1{L <= x < U} with and without
// wrap-around. Exhaustive on a small ring, then at the wrap boundaries of
// Z_{2^64} with the real 64-bit DCF.
void TestIntervalIdentity() {
    int fails = 0, total = 0;
    for (uint32_t L = 0; L < 16; L++)
        for (uint32_t U = 0; U < 16; U++)
            for (uint32_t x = 0; x < 16; x++) {
                uint32_t ok = (x < U) - (x < L) + (L > U ? 1u : 0u);
                uint32_t want =
                    (L <= U) ? (uint32_t)(L <= x && x < U) : (uint32_t)(x >= L || x < U);
                total++;
                if (ok != want) fails++;
            }
    CHECK(fails == 0);
    printf("interval identity (ring 2^4, exhaustive): %d/%d failed -> %s\n", fails, total,
        fails == 0 ? "ok" : "FAIL");

    // Real 64-bit DCF pairs at the Z_{2^64} wrap boundaries: the share sum
    // must equal the arc indicator for x on and around the boundaries.
    std::mt19937_64 rng(31415);
    const uint64_t edges[6] = {0, 1, (1ull << 63) - 1, 1ull << 63, ~1ull, ~0ull};
    const size_t kb = DcfKeyBytesW(64);
    fails = 0;
    total = 0;
    for (uint64_t base : edges)
        for (int64_t dl = -1; dl <= 1; dl++)
            for (int64_t du = -1; du <= 1; du++) {
                uint64_t L = base + (uint64_t)dl, U = base + (uint64_t)du;
                uint8_t seeds[32], seeds2[32];
                for (auto &b : seeds) b = (uint8_t)rng();
                for (auto &b : seeds2) b = (uint8_t)rng();
                std::vector<uint8_t> kU0(kb), kU1(kb), kL0(kb), kL1(kb);
                DcfGenW(64, U, 1u, (const uint8_t (*)[16])seeds, kU0.data(), kU1.data());
                DcfGenW(64, L, 1u, (const uint8_t (*)[16])seeds2, kL0.data(), kL1.data());
                for (uint64_t x : {L, L == U ? U : (U - 1), U, base, rng()}) {
                    uint32_t yU = DcfEvalW(64, 0, kU0.data(), x) + DcfEvalW(64, 1, kU1.data(), x);
                    uint32_t yL = DcfEvalW(64, 0, kL0.data(), x) + DcfEvalW(64, 1, kL1.data(), x);
                    uint32_t ok = yU - yL + (uint32_t)(L > U);
                    uint32_t want =
                        (L <= U) ? (uint32_t)(L <= x && x < U) : (uint32_t)(x >= L || x < U);
                    total++;
                    if (ok != want) fails++;
                }
            }
    CHECK(fails == 0);
    printf("interval identity (64-bit DCF at wrap boundaries): %d/%d failed -> %s\n", fails, total,
        fails == 0 ? "ok" : "FAIL");
}

// 64-bit DCF point evaluation at the domain edges: y0 + y1 = 1{x < alpha}
// for x and alpha in {0, 1, 2^63, 2^64 - 1}.
void TestDcf64Edges() {
    std::mt19937_64 rng(2718);
    const uint64_t vs[4] = {0, 1, 1ull << 63, ~0ull};
    const size_t kb = DcfKeyBytesW(64);
    int fails = 0, total = 0;
    for (uint64_t alpha : vs)
        for (uint64_t x : vs) {
            uint8_t seeds[32];
            for (auto &b : seeds) b = (uint8_t)rng();
            std::vector<uint8_t> k0(kb), k1(kb);
            DcfGenW(64, alpha, 1u, (const uint8_t (*)[16])seeds, k0.data(), k1.data());
            uint32_t y = DcfEvalW(64, 0, k0.data(), x) + DcfEvalW(64, 1, k1.data(), x);
            total++;
            if (y != (x < alpha ? 1u : 0u)) fails++;
        }
    CHECK(fails == 0);
    printf("64-bit DCF edges: %d/%d failed -> %s\n", fails, total, fails == 0 ? "ok" : "FAIL");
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
        CHECK(MaterialCounts::For(p).selection_keys() == e.prov_keys);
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
    int *restarts_out, int *fail_kind = nullptr, QueryStats *st_out = nullptr,
    std::vector<uint64_t> *payload0_out = nullptr, std::vector<uint64_t> *payload1_out = nullptr) {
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
        DealerMaterial(ctx.setup_dir, ctx.setup_dir, attempt_params[att], qid, att, dseed, nullptr);
        RunPair(
            [&](Transport *tp) {
                CorpusShares s(N, kEmbdim, ServerDir(ctx.setup_dir, 0), 4);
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
                    rc_int =
                        (rc == QueryStatus::kComplete) ? 1 : (rc == QueryStatus::kReject ? -5 : -3);
                    attempts_used = att + 1;
                }
                if (rc == QueryStatus::kRestart && att + 1 == attempt_params.size()) {
                    rc_int = -4;
                    attempts_used = attempt_params.size();
                }
            },
            [&](Transport *tp) {
                CorpusShares s(N, kEmbdim, ServerDir(ctx.setup_dir, 1), 4);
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
    if (payload0_out) *payload0_out = payload[0];
    if (payload1_out) *payload1_out = payload[1];
    if (payload[0].size() != (size_t)k * 4) return false;
    // Rows arrive in ascending shuffled-position order on both servers.
    for (size_t i = 1; i < positions[0].size(); i++)
        if (positions[0][i - 1] >= positions[0][i]) {
            printf("e2e: payload rows not in ascending position order\n");
            return false;
        }
    // Dummies / duplicates never selected: exactly k distinct indices.
    std::vector<uint8_t> got(N, 0);
    bool idx_ok = true;
    for (uint32_t i = 0; i < k; i++) {
        uint64_t idx = payload[0][i * 4 + 1] + payload[1][i * 4 + 1];
        if (idx >= N || got[idx]) idx_ok = false;
        else got[idx] = 1;
    }
    if (!idx_ok) {
        printf("e2e: bad/duplicate indices in Out\n");
        if (fail_kind) *fail_kind = 1;
        return false;
    }
    const uint64_t *X2 =
        MapFile(DealerPrivateDir(ctx.setup_dir) + "/X.bin", (size_t)N * kEmbdim * 8);
    std::vector<uint8_t> want = PlainTopK(X2, p.data(), N, kEmbdim, k);
    int bad = 0;
    for (uint32_t j = 0; j < N; j++) bad += got[j] != want[j];
    if (bad) {
        munmap((void *)X2, (size_t)N * kEmbdim * 8);
        printf("e2e: exact composite-key top-k violated (%d docs)\n", bad);
        if (fail_kind) *fail_kind = 1;
        return false;
    }
    // Every released composite key w must equal the plaintext reference key
    // of its index, and the user-side order (w descending) must match.
    {
        const uint64_t wmask = (1ull << (kScoreBits + CeilLog2(N) + 1)) - 1;
        const int b = CeilLog2(N);
        std::vector<std::pair<uint64_t, uint32_t>> rows(k);
        for (uint32_t i = 0; i < k; i++) {
            uint32_t j = (uint32_t)(payload[0][i * 4 + 1] + payload[1][i * 4 + 1]);
            const uint64_t *xr = X2 + (size_t)j * kEmbdim;
            int64_t d = 0;
            for (uint32_t t = 0; t < kEmbdim; t++) d += (int64_t)(xr[t] * p[t]);
            uint64_t wref = ((uint64_t)(d + (int64_t)kScoreOffset) << b) | (uint64_t)j;
            rows[i] = {(payload[0][i * 4] + payload[1][i * 4]) & wmask, j};
            if (rows[i].first != wref) bad++;
        }
        std::sort(rows.begin(), rows.end(), std::greater<>());
        if (bad == 0)
            for (uint32_t i = 1; i < k; i++)
                if (rows[i - 1].first <= rows[i].first) bad++;
    }
    munmap((void *)X2, (size_t)N * kEmbdim * 8);
    if (bad) {
        printf("e2e: released composite keys wrong or unordered (%d)\n", bad);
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
    DealerSetup(dir, 512, kEmbdim, 0, 512, seed);
    QueryParams qp = QueryParams::FromProfile(512, 16);
    auto gen = [&](uint32_t qid, uint32_t att) {
        DealerMaterial(dir, dir, qp, qid, att, seed, nullptr);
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

// Lists the entry names of a directory (sorted, without . and ..).
std::vector<std::string> DirEntries(const std::string &dir) {
    std::vector<std::string> out;
    if (DIR *d = opendir(dir.c_str())) {
        while (dirent *e = readdir(d)) {
            std::string n = e->d_name;
            if (n != "." && n != "..") out.push_back(n);
        }
        closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Setup layout and dealer secret material: each server directory holds only
// that server's files, no file a server reads contains a dealer seed, [Ba]
// is a fresh uniform split (not B^(b) a), and the mask pools of different
// labels are distinct.
void TestDealerSecrets() {
    char tmpl[] = "/dev/shm/p2rag-impl-sec-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {21, 21, 21, 21};
    const uint32_t N = 512;
    DealerSetup(dir, N, kEmbdim, 0, 512, seed);
    const SetupMeta meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(meta);
    const DealerSecrets sec = LoadDealerSecrets(dir);
    const QueryParams qp = QueryParams::FromProfile(N, 16);
    DealerMaterial(dir, dir, qp, 0, 0, seed, nullptr);
    int bad = 0;

    // Layout: who holds what.
    const std::vector<std::string> want_root = {"dealer", "public.bin", "s0", "s1"};
    const std::vector<std::string> want_srv = {"B.bin", "E.bin", "K.bin", "q0a0.bin", "store.bin"};
    const std::vector<std::string> want_dealer = {"X.bin", "dealer.bin"};
    bad += DirEntries(dir) != want_root;
    bad += DirEntries(ServerDir(dir, 0)) != want_srv;
    bad += DirEntries(ServerDir(dir, 1)) != want_srv;
    bad += DirEntries(DealerPrivateDir(dir)) != want_dealer;

    // No server-readable file contains a dealer seed (16-byte search).
    const uint8_t *seeds[5] = {seed, sec.master, sec.seed_x, sec.seed_b0, sec.seed_b1};
    std::vector<std::string> files = {PublicMetaPath(dir)};
    for (int pr = 0; pr < 2; pr++)
        for (const std::string &f : want_srv) files.push_back(ServerDir(dir, pr) + "/" + f);
    for (const std::string &f : files) {
        const std::string data = ReadFileBytes(f, (size_t)1 << 30);
        for (const uint8_t *sd : seeds)
            if (data.find(std::string((const char *)sd, 16)) != std::string::npos) {
                fprintf(stderr, "dealer seed found in %s\n", f.c_str());
                bad++;
            }
    }

    // [Ba]: shares sum to (B^(0) + B^(1)) a, and [Ba]_0 != B^(0) a.
    MaterialFile m0, m1;
    CHECK(m0.LoadFile(ServerDir(dir, 0) + "/q0a0.bin"));
    CHECK(m1.LoadFile(ServerDir(dir, 1) + "/q0a0.bin"));
    const uint64_t *B0 = MapFile(ServerDir(dir, 0) + "/B.bin", (size_t)N * kEmbdim * 8);
    const uint64_t *B1 = MapFile(ServerDir(dir, 1) + "/B.bin", (size_t)N * kEmbdim * 8);
    std::vector<uint64_t> a(kEmbdim);
    for (int t = 0; t < kEmbdim; t++) a[t] = m0.a_share[t] + m1.a_share[t];
    uint32_t sum_bad = 0, eq0 = 0, eq1 = 0;
    for (uint32_t j = 0; j < N; j++) {
        uint64_t b0a = 0, b1a = 0;
        for (int t = 0; t < kEmbdim; t++) {
            b0a += B0[(size_t)j * kEmbdim + t] * a[t];
            b1a += B1[(size_t)j * kEmbdim + t] * a[t];
        }
        sum_bad += m0.ba_share[j] + m1.ba_share[j] != b0a + b1a;
        eq0 += m0.ba_share[j] == b0a;
        eq1 += m1.ba_share[j] == b1a;
    }
    munmap((void *)B0, (size_t)N * kEmbdim * 8);
    munmap((void *)B1, (size_t)N * kEmbdim * 8);
    bad += sum_bad != 0 || eq0 != 0 || eq1 != 0;

    // Mask pools: the final-stage masks and the level-3 compact masks (one
    // label in the past) are unrelated, and so are the other pools.
    const uint64_t dom = qp.InBits() >= 63 ? ~0ull : ((1ull << (qp.InBits() + 1)) - 1);
    auto full = [&](const uint64_t *s0, const uint64_t *s1, size_t i) {
        return (s0[i] + s1[i]) & dom;
    };
    uint32_t same = 0;
    const size_t nf = qp.F();
    for (int lvl = 1; lvl < 3; lvl++) {
        const size_t nl = std::min<size_t>(qp.LevelIn(lvl), nf);
        for (size_t i = 0; i < nl; i++)
            same += full(m0.f_masks, m1.f_masks, i) == full(m0.l_cm[lvl], m1.l_cm[lvl], i);
    }
    for (size_t i = 0; i < std::min<size_t>(N, nf); i++)
        same += full(m0.f_masks, m1.f_masks, i) == full(m0.pos_masks, m1.pos_masks, i);
    bad += same != 0;
    CHECK(bad == 0);
    printf(
        "dealer secrets: layout, no seeds in server files, [Ba]_0 != B0 a (%u/%u equal), "
        "distinct pools -> %s\n",
        eq0, N, bad == 0 ? "ok" : "FAIL");
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// RandomPermutation is uniform: chi-square over the 120 permutations of 5
// elements from 10^6 independently seeded draws (119 degrees of freedom;
// the 0.001 critical value is about 165).
void TestRandPermUniform() {
    const uint32_t n = 5, kDraws = 1000000;
    std::vector<uint64_t> cnt(120, 0);
    uint8_t base[16] = {'r', 'a', 'n', 'd', 'p', 'e', 'r', 'm'};
    std::vector<uint32_t> pi;
    for (uint32_t d = 0; d < kDraws; d++) {
        uint8_t sd[16];
        PrfStream::DeriveKey(base, d, sd);
        RandomPermutation(n, sd, &pi);
        // Lehmer code -> index in [0, 120).
        uint32_t idx = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t smaller = 0;
            for (uint32_t j = i + 1; j < n; j++) smaller += pi[j] < pi[i];
            idx = idx * (n - i) + smaller;
        }
        cnt[idx]++;
    }
    const double expect = (double)kDraws / 120.0;
    double chi2 = 0;
    for (uint64_t c : cnt) chi2 += ((double)c - expect) * ((double)c - expect) / expect;
    const bool ok = chi2 < 170.0;
    CHECK(ok);
    printf(
        "randperm chi-square (n=5, 10^6 draws, 119 dof): %.1f -> %s\n", chi2, ok ? "ok" : "FAIL");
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
    DealerSetup(ctx.setup_dir, N, kEmbdim, 0, 512, seed);
    ctx.meta = LoadPublicMeta(PublicMetaPath(ctx.setup_dir));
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
                DealerSetup(bdir, NB, kEmbdim, 0, 512, seed);
                bctx.setup_dir = bdir;
                bctx.meta = LoadPublicMeta(PublicMetaPath(bdir));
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

// ---- Query-validity gate tests. ----

// Runs the gate arithmetic for a full query vector p against two loaded
// material files (both parties over loopback, exactly the share flow of
// the protocol) and returns the opened e (mod 2^32).
uint32_t RunGateE(MaterialFile &m0, MaterialFile &m1, const uint64_t *p, std::mt19937_64 &rng) {
    std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
    for (int t = 0; t < kEmbdim; t++) {
        p0[t] = rng();
        p1[t] = p[t] - p0[t];
    }
    uint32_t e0 = 0, e1 = 0;
    RunPair(
        [&](Transport *tp) {
            std::vector<uint64_t> x(kEmbdim), xr(kEmbdim);
            for (int t = 0; t < kEmbdim; t++) x[t] = p0[t] - m0.a_share[t];
            tp->Exchange(kPhDot, x.data(), kEmbdim * 8, xr.data(), kEmbdim * 8);
            for (int t = 0; t < kEmbdim; t++) x[t] += xr[t];
            uint32_t ec = ValidityCoordShare(0, x.data(), m0);
            uint64_t vs = ValidityNormOpenShare(0, x.data(), m0), vp = 0;
            tp->Exchange(kPhShuffle, &vs, 8, &vp, 8);
            e0 = ec + ValidityNormArcShare(0, vs + vp, m0);
        },
        [&](Transport *tp) {
            std::vector<uint64_t> x(kEmbdim), xr(kEmbdim);
            for (int t = 0; t < kEmbdim; t++) x[t] = p1[t] - m1.a_share[t];
            tp->Exchange(kPhDot, x.data(), kEmbdim * 8, xr.data(), kEmbdim * 8);
            for (int t = 0; t < kEmbdim; t++) x[t] += xr[t];
            uint32_t ec = ValidityCoordShare(1, x.data(), m1);
            uint64_t vs = ValidityNormOpenShare(1, x.data(), m1), vp = 0;
            tp->Exchange(kPhShuffle, &vs, 8, &vp, 8);
            e1 = ec + ValidityNormArcShare(1, vs + vp, m1);
        });
    return e0 + e1;
}

// One full attempt pair on a given full query vector; returns the pair of
// status codes (both must reject for invalid p, since the gate decision
// does not depend on the party).
void RunAttemptWithP(const E2eCtx &ctx, uint32_t N, const QueryParams &qp, uint32_t qid,
    const uint64_t *p, std::mt19937_64 &rng, QueryStatus *rc0, QueryStatus *rc1) {
    std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
    for (int t = 0; t < kEmbdim; t++) {
        p0[t] = rng();
        p1[t] = p[t] - p0[t];
    }
    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd =
            ReadFileBytes(ctx.setup_dir + "/s" + std::to_string(pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }
    DealerMaterial(
        ctx.setup_dir, ctx.setup_dir, qp, qid, 0, (const uint8_t *)"gate-reject-seed0", nullptr);
    std::vector<uint32_t> positions[2];
    std::vector<uint64_t> payload[2];
    QueryStats st[2];
    *rc0 = *rc1 = QueryStatus::kError;
    RunPair(
        [&](Transport *tp) {
            CorpusShares s(N, kEmbdim, ServerDir(ctx.setup_dir, 0), 4);
            MaterialFile mat;
            if (!mat.LoadFile(ctx.setup_dir + "/s0/q" + std::to_string(qid) + "a0.bin")) return;
            QueryStats one;
            QueryStatus rc = RunQueryAttempt(0, qp, s.E_ptr(), s.B_ptr(), ksh[0].data(), p0.data(),
                mat, *tp, &one, &positions[0], &payload[0]);
            *rc0 = rc;
        },
        [&](Transport *tp) {
            CorpusShares s(N, kEmbdim, ServerDir(ctx.setup_dir, 1), 4);
            MaterialFile mat;
            if (!mat.LoadFile(ctx.setup_dir + "/s1/q" + std::to_string(qid) + "a0.bin")) return;
            QueryStats one;
            QueryStatus rc = RunQueryAttempt(1, qp, s.E_ptr(), s.B_ptr(), ksh[1].data(), p1.data(),
                mat, *tp, &one, &positions[1], &payload[1]);
            *rc1 = rc;
        });
    for (int pr = 0; pr < 2; pr++) {
        std::string f =
            ctx.setup_dir + "/s" + std::to_string(pr) + "/q" + std::to_string(qid) + "a0.bin";
        if (unlink(f.c_str()) != 0 && errno != ENOENT)
            fprintf(stderr, "unlink %s failed\n", f.c_str());
    }
}

// The gate on real dealer material: honest queries pass, boundary and
// wrap vectors fail, and the full protocol rejects an invalid p before
// any selection runs.
void TestValidityGate() {
    char tmpl[] = "/dev/shm/p2rag-impl-gate-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {11, 11, 11, 11};
    const uint32_t N = 512;
    DealerSetup(dir, N, kEmbdim, 0, 512, seed);
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    const QueryParams qp = QueryParams::FromProfile(N, 16);
    std::mt19937_64 rng(6060);

    // 10^4 honest quantized unit queries over 5 fresh materials.
    int bad = 0, done = 0;
    for (uint32_t qid = 0; qid < 5; qid++) {
        DealerMaterial(dir, dir, qp, qid, 0, seed, nullptr);
        MaterialFile m0, m1;
        CHECK(m0.LoadFile(dir + "/s0/q" + std::to_string(qid) + "a0.bin"));
        CHECK(m1.LoadFile(dir + "/s1/q" + std::to_string(qid) + "a0.bin"));
        for (int i = 0; i < 2000; i++) {
            std::vector<uint64_t> p(kEmbdim);
            uint8_t qs[16];
            PrfStream(seed).Bytes((uint64_t)(qid * 2000 + i) * 16 + 1048576, 16, qs);
            GenQueryFixed(qs, kEmbdim, p.data());
            uint32_t e = RunGateE(m0, m1, p.data(), rng);
            done++;
            if (e != kEmbdim + 1) bad++;
        }
        for (int pr = 0; pr < 2; pr++)
            unlink(
                (dir + "/s" + std::to_string(pr) + "/q" + std::to_string(qid) + "a0.bin").c_str());
    }
    CHECK(bad == 0);
    printf("validity gate honest queries: %d/%d passed -> %s\n", done - bad, done,
        bad == 0 ? "ok" : "FAIL");

    // Boundaries and wraps against one material.
    DealerMaterial(dir, dir, qp, 90, 0, seed, nullptr);
    MaterialFile m0, m1;
    CHECK(m0.LoadFile(dir + "/s0/q90a0.bin"));
    CHECK(m1.LoadFile(dir + "/s1/q90a0.bin"));
    struct Case {
        const char *name;
        int64_t c0, c1;  // first two coordinates; the rest are zero
        bool valid;
    };
    const Case cases[] = {
        {"norm == T", 1ll << 16, 2048, true},          // 2^32 + 2^22 exactly
        {"norm == T + 4097", 1ll << 16, 2049, false},  // 2^32 + 2049^2
        {"coord +2^16", 1ll << 16, 0, true},
        {"coord +(2^16+1)", (1ll << 16) + 1, 0, false},
        {"coord -2^16", -(1ll << 16), 0, true},
        {"coord -(2^16+1)", -(1ll << 16) - 1, 0, false},
        {"wrap coord 2^63", (int64_t)1 << 63, 0, false},
        {"wrap coord 2^64-2^16-1", (int64_t)(~0ull - (1ull << 16)), 0, false},
        {"wrap norm (2^32 coord)", 1ll << 32, 0, false},  // true norm 2^64, mod 0
        {"attack p = 2^34 e_0", (int64_t)1 << 34, 0, false},
    };
    int bfail = 0;
    for (const Case &c : cases) {
        std::vector<uint64_t> p(kEmbdim, 0);
        p[0] = (uint64_t)c.c0;
        if (c.c1 != 0) p[1] = (uint64_t)c.c1;
        uint32_t e = RunGateE(m0, m1, p.data(), rng);
        bool got = e == kEmbdim + 1;
        // Every invalid case violates exactly one indicator, so e == m.
        bool exact = got == c.valid && (!c.valid || e == kEmbdim + 1) && (c.valid || e == kEmbdim);
        if (!exact) bfail++;
        printf("validity boundary %-22s e-1024=%u want %s -> %s\n", c.name, e - kEmbdim,
            c.valid ? "pass" : "reject", exact ? "ok" : "FAIL");
    }
    CHECK(bfail == 0);

    // The full protocol rejects an invalid p (the 2^34 e_n attack) on both
    // servers, before any selection runs.
    {
        std::vector<uint64_t> p(kEmbdim, 0);
        p[0] = 1ull << 34;
        QueryStatus rc0, rc1;
        RunAttemptWithP(ctx, N, qp, 91, p.data(), rng, &rc0, &rc1);
        CHECK(rc0 == QueryStatus::kReject && rc1 == QueryStatus::kReject);
        printf("full protocol rejects p = 2^34 e_n: %s\n",
            rc0 == QueryStatus::kReject && rc1 == QueryStatus::kReject ? "ok" : "FAIL");
    }
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// The 2^34 e_n attack in plaintext: with p = 2^34 * e_n, the composite key
// w_j = ((d_j + 2^33) << b) + j reduced to 35 + b bits depends only on the
// lowest bit of X_jn and on j, so the selection is a function of one
// embedding bit per document. A wrap-aware fixed-point model of the server
// computation shows the invariance (even changes to column n leave the
// output unchanged; lowest-bit flips change it); the gate test above shows
// the real protocol rejects this p.
void TestPlaintextAttack() {
    const uint32_t N = 512, k = 256;
    const int b = CeilLog2(N);
    const uint64_t wmask = (1ull << (35 + b)) - 1;
    std::vector<uint64_t> X((size_t)N * kEmbdim, 0), p(kEmbdim, 0);
    p[0] = 1ull << 34;
    // Column 0 carries the lowest-bit pattern: bit 1 exactly for the lower
    // half of the documents; everything else stays out of the dot product
    // (p_t = 0 for t != 0).
    for (uint32_t j = 0; j < N; j++) X[(size_t)j * kEmbdim] = (j < N / 2) ? 3 : 2;
    auto ModelTopK = [&](const std::vector<uint64_t> &Xv) {
        std::vector<std::pair<uint64_t, uint32_t>> keys(N);
        for (uint32_t j = 0; j < N; j++) {
            uint64_t d = Xv[(size_t)j * kEmbdim] * p[0];
            uint64_t w = ((d + (1ull << 33)) << b) + j;
            keys[j] = {w & wmask, j};
        }
        std::nth_element(keys.begin(), keys.begin() + k, keys.end(), std::greater<>());
        std::vector<uint8_t> sel(N, 0);
        for (uint32_t i = 0; i < k; i++) sel[keys[i].second] = 1;
        return sel;
    };
    std::vector<uint8_t> base = ModelTopK(X);
    // The upper half (bit 1) is selected: the output is a function of the
    // lowest bit of column 0 and the index.
    bool shape_ok = true;
    for (uint32_t j = 0; j < N; j++)
        if (base[j] != (uint8_t)(j < N / 2)) shape_ok = false;
    CHECK(shape_ok);
    // Adding even amounts to column 0 leaves the output unchanged.
    std::vector<uint64_t> X2 = X;
    std::mt19937_64 rng(777);
    for (uint32_t j = 0; j < N; j++) X2[(size_t)j * kEmbdim] += 2 * (rng() % 1000);
    CHECK(ModelTopK(X2) == base);
    // Flipping the lowest bit of one selected document moves it across the
    // cut: doc 255 drops out and the best bit-0 doc (the largest index,
    // doc 511) enters.
    std::vector<uint64_t> X3 = X;
    X3[255 * kEmbdim] = 2;  // was 3
    std::vector<uint8_t> flipped = ModelTopK(X3);
    CHECK(flipped != base);
    CHECK(flipped[255] == 0 && flipped[511] == 1 && base[255] == 1 && base[511] == 0);
    printf("plaintext 2^34 e_n attack model: bit-only selection -> %s\n",
        shape_ok && ModelTopK(X2) == base && flipped != base ? "ok" : "FAIL");
}

// End-to-end over the real user-server transports: a rejected query
// returns the reject status at the fixed point, the next query on the same
// connection works, and a request whose k differs between the two servers
// is rejected the same way.
void TestServeE2E() {
    char tmpl[] = "/dev/shm/p2rag-impl-serve-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {13, 13, 13, 13};
    const uint32_t N = 1024;
    DealerSetup(dir, N, kEmbdim, 0, 512, seed);
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    const QueryParams qp1 = QueryParams::FromProfile(N, 16);  // class 1..16
    const QueryParams qp2 = QueryParams::FromProfile(N, 17);  // class 17..32
    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd = ReadFileBytes(ServerDir(dir, pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }
    std::mt19937_64 rng(999);
    std::vector<uint64_t> honest(kEmbdim), attack(kEmbdim, 0);
    GenQueryFixed((const uint8_t *)"serve-honest-q", kEmbdim, honest.data());
    attack[0] = 1ull << 34;

    // Runs both servers in-process (nq queries each, server b reading its
    // material from mat_root/s<b>, a per-server budget of `limit`) while
    // `drive` plays the user. Returns true iff both servers served every
    // query without a fatal result.
    struct UserSide {
        Transport *t[2];
        std::mt19937_64 *rng;
        uint32_t last_qid[2] = {~0u, ~0u};  // qid of the last reply per server
        // One query: per-server k (k[0] to S0, k[1] to S1), the user id,
        // the vector. Returns both status bytes and reads the payload on ok.
        std::pair<uint8_t, uint8_t> Ask(
            const uint32_t k[2], const uint64_t uid[2], const std::vector<uint64_t> &p) {
            std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
            for (int t = 0; t < kEmbdim; t++) p0[t] = (*rng)();
            for (int t = 0; t < kEmbdim; t++) p1[t] = p[t] - p0[t];
            const std::vector<uint64_t> *sh[2] = {&p0, &p1};
            for (int b = 0; b < 2; b++) {
                std::vector<uint8_t> req(kUserRequestBytes);
                memcpy(req.data(), &uid[b], 8);
                memcpy(req.data() + 8, &k[b], 4);
                memcpy(req.data() + 12, sh[b]->data(), (size_t)kEmbdim * 8);
                t[b]->Send(kPhUser, req.data(), req.size());
            }
            uint8_t st[2] = {9, 9};
            for (int b = 0; b < 2; b++) {
                uint8_t hdr[kReplyHeaderBytes];
                t[b]->Recv(kPhUser, hdr, sizeof(hdr));
                st[b] = hdr[0];
                memcpy(&last_qid[b], hdr + 1, 4);
            }
            for (int b = 0; b < 2; b++)
                if (st[b] == kReplyOk) {
                    std::vector<uint64_t> pl((size_t)k[b] * 4);
                    t[b]->Recv(kPhUser, pl.data(), pl.size() * 8);
                }
            return {st[0], st[1]};
        }
        std::pair<uint8_t, uint8_t> Ask(uint32_t k, uint64_t uid, const std::vector<uint64_t> &p) {
            const uint32_t kk[2] = {k, k};
            const uint64_t uu[2] = {uid, uid};
            return Ask(kk, uu, p);
        }
    };
    auto RunServe = [&](const std::string mat_root[2], uint32_t nq, uint64_t limit,
                        const std::function<void(UserSide &)> &drive) {
        PairRun peer, u0, u1;
        std::atomic<bool> ok0{true}, ok1{true};
        auto srv = [&](int party, Transport *user, Transport *peert, std::atomic<bool> &ok) {
            CorpusShares s(N, kEmbdim, ServerDir(dir, party), 4);
            ServerState state;
            state.budget = limit;
            for (uint32_t q = 0; q < nq; q++) {
                QueryStats st;
                if (ServeUserQuery(party, s, ksh[party].data(), ServerDir(mat_root[party], party),
                        1, *user, *peert, state, &st) != ServeResult::kServed)
                    ok = false;
            }
        };
        std::thread t0(srv, 0, u0.t0.get(), peer.t0.get(), std::ref(ok0));
        std::thread t1(srv, 1, u1.t0.get(), peer.t1.get(), std::ref(ok1));
        UserSide us{{u0.t1.get(), u1.t1.get()}, &rng};
        drive(us);
        t0.join();
        t1.join();
        return ok0 && ok1;
    };
    const std::string same[2] = {dir, dir};
    auto Both = [](std::pair<uint8_t, uint8_t> st, uint8_t want) {
        return st.first == want && st.second == want;
    };

    // --- Part 1: honest query, rejected query, honest query again, all on
    // one connection pair. Material: class 1 for qids 0..2.
    for (uint32_t qid = 0; qid < 3; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        bool ok = RunServe(same, 3, UINT64_MAX, [&](UserSide &u) {
            fine &= Both(u.Ask(16, 0, honest), kReplyOk);
            fine &= Both(u.Ask(16, 0, attack), kReplyReject);
            fine &= Both(u.Ask(16, 0, honest), kReplyOk);
        });
        CHECK(ok && fine);
        printf("serve e2e: reject at fixed point, next query works -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // --- Part 2: k differs between the servers (16 vs 17, both in-table
    // at N = 1024) and each server holds material of its own k's class
    // (S0 class 1, S1 class 2 for qid 0). Every check bit is set on both
    // sides, but the frames disagree on k: both reject at the public
    // checks. qid 1 is class 1 on both sides and completes.
    {
        char tmplA[] = "/dev/shm/p2rag-impl-serve-XXXXXX";
        char tmplB[] = "/dev/shm/p2rag-impl-serve-XXXXXX";
        std::string dirA = mkdtemp(tmplA), dirB = mkdtemp(tmplB);
        DealerMaterial(dir, dirA, qp1, 0, 0, seed, nullptr);
        DealerMaterial(dir, dirA, qp1, 1, 0, seed, nullptr);
        DealerMaterial(dir, dirB, qp2, 0, 0, seed, nullptr);
        DealerMaterial(dir, dirB, qp1, 1, 0, seed, nullptr);
        const std::string roots[2] = {dirA, dirB};
        bool fine = true;
        bool ok = RunServe(roots, 2, UINT64_MAX, [&](UserSide &u) {
            const uint32_t k01[2] = {16, 17};
            const uint64_t u00[2] = {0, 0};
            fine &= Both(u.Ask(k01, u00, honest), kReplyReject);
            fine &= Both(u.Ask(16, 0, honest), kReplyOk);
        });
        CHECK(ok && fine);
        printf("serve e2e: k mismatch (own-class material) rejected, next query works -> %s\n",
            ok && fine ? "ok" : "FAIL");
        for (const std::string &d : {dirA, dirB}) {
            std::string cmd = "rm -rf " + d;
            if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
        }
    }

    // --- Part 3: k = 16 to S0 and k = 17 to S1 with class-1 material on
    // both: S1's material bit is 0 (17 is outside the material's class),
    // so both servers reject at the public checks, before any
    // profile-dependent step, and the next query works. Then the two halves
    // name different user ids (the pairing rule): both reject, and the next
    // query works.
    for (uint32_t qid = 0; qid < 4; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        bool ok = RunServe(same, 4, UINT64_MAX, [&](UserSide &u) {
            const uint32_t k01[2] = {16, 17};
            const uint64_t u00[2] = {0, 0};
            fine &= Both(u.Ask(k01, u00, honest), kReplyReject);
            fine &= Both(u.Ask(16, 0, honest), kReplyOk);
            // Halves naming different user ids are rejected by both.
            const uint32_t k16[2] = {16, 16};
            const uint64_t u12[2] = {1, 2};
            fine &= Both(u.Ask(k16, u12, honest), kReplyReject);
            fine &= Both(u.Ask(16, 0, honest), kReplyOk);
        });
        CHECK(ok && fine);
        printf(
            "serve e2e: k 16/17 on class-1 material and mismatched user ids rejected by both, "
            "next query works -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // --- Part 4: budget 20 per user. k = 16 is admitted and charged; a
    // second k = 16 would exceed 20 and is rejected by both servers (not
    // charged); a k = 4 query then fits (16 + 4 = 20). A different user id
    // has its own counter. A query rejected at the validity gate is not
    // charged.
    for (uint32_t qid = 0; qid < 6; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        bool ok = RunServe(same, 6, 20, [&](UserSide &u) {
            fine &= Both(u.Ask(16, 7, honest), kReplyOk);
            fine &= Both(u.Ask(16, 7, honest), kReplyReject);
            fine &= Both(u.Ask(4, 7, honest), kReplyOk);
            fine &= Both(u.Ask(1, 7, honest), kReplyReject);   // 20 + 1 > 20
            fine &= Both(u.Ask(16, 8, attack), kReplyReject);  // gate, not charged
            fine &= Both(u.Ask(16, 8, honest), kReplyOk);      // user 8 still has 20
        });
        CHECK(ok && fine);
        printf("serve e2e: budget 20 (16 ok, 16 rejected, 4 ok, per-user counters) -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // --- Part 5: S0's user connection carries a frame that is neither a
    // query nor a PIR request. S0 sends S1 the public-check frame of qid 0
    // with all bits 0, so S1 rejects its (valid) request; S0 replies
    // reject, closes only that user connection, and serves the next
    // connection with qid 1, in sync with S1.
    for (uint32_t qid = 0; qid < 2; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        PairRun peer, u0a, u0b, u1;
        ServeResult rc0a = ServeResult::kFatal, rc0b = ServeResult::kFatal,
                    rc1 = ServeResult::kFatal;
        std::thread t0([&] {
            CorpusShares s(N, kEmbdim, ServerDir(dir, 0), 4);
            ServerState state;
            rc0a = ServeConnection(0, s, ksh[0].data(), ServerDir(dir, 0), 2, 1, nullptr, *u0a.t0,
                *peer.t0, state, nullptr);
            rc0b = ServeConnection(0, s, ksh[0].data(), ServerDir(dir, 0), 2, 1, nullptr, *u0b.t0,
                *peer.t0, state, nullptr);
        });
        std::thread t1([&] {
            CorpusShares s(N, kEmbdim, ServerDir(dir, 1), 4);
            ServerState state;
            rc1 = ServeConnection(1, s, ksh[1].data(), ServerDir(dir, 1), 2, 1, nullptr, *u1.t0,
                *peer.t1, state, nullptr);
        });
        UserSide ua{{u0a.t1.get(), u1.t1.get()}, &rng};
        const uint8_t junk[5] = {1, 2, 3, 4, 5};
        ua.t[0]->Send(kPhUser, junk, sizeof(junk));
        std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
        for (int t = 0; t < kEmbdim; t++) p0[t] = rng();
        for (int t = 0; t < kEmbdim; t++) p1[t] = honest[t] - p0[t];
        std::vector<uint8_t> req(kUserRequestBytes, 0);
        const uint32_t k16 = 16;
        memcpy(req.data() + 8, &k16, 4);
        memcpy(req.data() + 12, p1.data(), (size_t)kEmbdim * 8);
        ua.t[1]->Send(kPhUser, req.data(), req.size());
        uint8_t ha[kReplyHeaderBytes], hb[kReplyHeaderBytes];
        ua.t[0]->Recv(kPhUser, ha, sizeof(ha));
        ua.t[1]->Recv(kPhUser, hb, sizeof(hb));
        uint32_t qa = 9, qb = 9;
        memcpy(&qa, ha + 1, 4);
        memcpy(&qb, hb + 1, 4);
        bool fine = ha[0] == kReplyReject && hb[0] == kReplyReject && qa == 0 && qb == 0;
        UserSide ub{{u0b.t1.get(), u1.t1.get()}, &rng};
        fine &= Both(ub.Ask(16, 0, honest), kReplyOk);
        fine &= ub.last_qid[0] == 1 && ub.last_qid[1] == 1;
        t0.join();
        t1.join();
        fine &= rc0a == ServeResult::kUserClosed && rc0b == ServeResult::kServed &&
            rc1 == ServeResult::kServed;
        CHECK(fine);
        printf(
            "serve e2e: unparseable frame closes only that user connection, peer rejects, "
            "next connection works -> %s\n",
            fine ? "ok" : "FAIL");
    }
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// ---- Owner import and key-release tests. ----

// Reconstructs (w, j, K_j) rows from the two payloads.
struct ReleasedRow {
    uint64_t w, k_lo, k_hi;
    uint32_t j;
};
std::vector<ReleasedRow> ReleasedRows(
    const std::vector<uint64_t> &pl0, const std::vector<uint64_t> &pl1, uint32_t k, uint32_t N) {
    const uint64_t wmask = (1ull << (kScoreBits + CeilLog2(N) + 1)) - 1;
    std::vector<ReleasedRow> rows(k);
    for (uint32_t i = 0; i < k; i++) {
        rows[i].w = (pl0[i * 4] + pl1[i * 4]) & wmask;
        rows[i].j = (uint32_t)(pl0[i * 4 + 1] + pl1[i * 4 + 1]);
        rows[i].k_lo = pl0[i * 4 + 2] + pl1[i * 4 + 2];
        rows[i].k_hi = pl0[i * 4 + 3] + pl1[i * 4 + 3];
    }
    std::sort(rows.begin(), rows.end(),
        [](const ReleasedRow &a, const ReleasedRow &b) { return a.w > b.w; });
    return rows;
}

// Decrypts one store row with the reconstructed key and returns the
// unpacked document.
bool DecryptRow(const std::string &store, uint32_t L, const ReleasedRow &r, std::string *id,
    std::string *text) {
    const size_t row = StoreRowBytes(L);
    std::vector<uint8_t> pt(L), ct(row);
    memcpy(ct.data(), store.data() + (size_t)r.j * row, row);
    uint8_t key[16];
    memcpy(key, &r.k_lo, 8);
    memcpy(key + 8, &r.k_hi, 8);
    if (!GcmDecrypt(key, r.j, ct.data(), L, pt.data())) return false;
    return DocUnpack(pt.data(), L, id, text);
}

// A synthetic corpus at N = 2^14 end to end: the released rows carry
// (w, j, K_j); every K_j decrypts its store row to the synthetic document.
void TestSyntheticStore() {
    const uint32_t N = 1u << 14, L = 512;
    char tmpl[] = "/dev/shm/p2rag-impl-f3-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {21, 21, 21, 21};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    CHECK(ctx.meta.doc_len == L);
    QueryParams qp = QueryParams::FromProfile(N, 16);
    uint8_t qseed[16];
    PrfStream(seed).Bytes(8192, 16, qseed);
    std::vector<uint64_t> pl0, pl1;
    int restarts = 0;
    bool r = RunE2e(
        ctx, N, 16, {qp, qp, qp, qp, qp, qp}, 0, qseed, &restarts, nullptr, nullptr, &pl0, &pl1);
    CHECK(r);
    const std::string store = ReadFileBytes(dir + "/s0/store.bin", (size_t)N * StoreRowBytes(L));
    CHECK(store == ReadFileBytes(dir + "/s1/store.bin", (size_t)N * StoreRowBytes(L)));
    int bad = 0;
    for (const ReleasedRow &row : ReleasedRows(pl0, pl1, 16, N)) {
        std::string id, text;
        if (!DecryptRow(store, L, row, &id, &text)) {
            bad++;
            continue;
        }
        uint8_t tseed0[16], tseed[16];
        PrfStream::DeriveKey(seed, 10, tseed0);
        PrfStream::DeriveKey(tseed0, row.j, tseed);
        std::string want;
        GenSyntheticText(tseed, L - kDocHeaderBytes, &want);
        if (!id.empty() || text != want) bad++;
    }
    CHECK(bad == 0);
    printf("synthetic corpus N=2^14: %d/%u rows decrypt to their text -> %s\n", 16 - bad, 16,
        bad == 0 && r ? "ok" : "FAIL");
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// The data-owner import on a small real-format corpus: random float
// embeddings (.npy) and random JSONL documents (mixed id kinds, escapes,
// one over-long text). Verifies the permutation, the quantization, the
// owner map, an end-to-end query, and that every released key decrypts
// the right ciphertext (locally, straight from the store).
void TestOwnerImport() {
    const uint32_t N = 512, L = 256;
    char tmpl[] = "/dev/shm/p2rag-impl-f3i-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {31, 31, 31, 31};

    // Source corpus: deterministic random embeddings and documents. Doc 7
    // is too long for L and must come back truncated.
    std::vector<float> emb((size_t)N * kEmbdim);
    {
        std::vector<uint64_t> raw((size_t)N * kEmbdim / 2 + 2);
        PrfStream(seed).Bytes(0, raw.size() * 8, (uint8_t *)raw.data());
        for (size_t i = 0; i < emb.size(); i++) {
            uint64_t v = raw[i / 2] >> (i % 2 ? 32 : 0);
            emb[i] = (float)((double)(v & 0xFFFFFF) / 16777216.0 * 2.0 - 1.0);
        }
    }
    const std::string emb_path = dir + "-emb.npy";
    {
        const std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
            std::to_string(N) + ", " + std::to_string(kEmbdim) + "), }";
        size_t hlen = dict.size() + 1;
        while ((10 + hlen) % 64 != 0) hlen++;
        std::string hdr = dict;
        hdr.resize(hlen - 1, ' ');
        hdr += '\n';
        FILE *f = fopen(emb_path.c_str(), "wb");
        if (f == nullptr) exit(1);
        const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
        uint16_t l16 = (uint16_t)hdr.size();
        fwrite(magic, 1, 8, f);
        fwrite(&l16, 2, 1, f);
        fwrite(hdr.data(), 1, hdr.size(), f);
        fwrite(emb.data(), 4, emb.size(), f);
        fclose(f);
    }
    std::vector<JsonlDoc> docs(N);
    for (uint32_t i = 0; i < N; i++) {
        docs[i].id = (i % 2 == 0) ? std::to_string(1000000 + i) : "i\"d\\" + std::to_string(i);
        docs[i].text = "text \xc3\xa9 \"quoted\" \\ " + std::to_string(i);
        if (i == 7) docs[i].text = std::string(400, 'x') + " tail";
    }
    const std::string docs_path = dir + "-docs.jsonl";
    {
        FILE *f = fopen(docs_path.c_str(), "w");
        if (f == nullptr) exit(1);
        for (uint32_t i = 0; i < N; i++) {
            if (i % 2 == 0)
                fprintf(f, "{\"id\": %s, \"text\": \"%s\"}\n", docs[i].id.c_str(),
                    JsonEscape(docs[i].text).c_str());
            else
                fprintf(f, "{\"id\": \"%s\", \"text\": \"%s\"}\n", JsonEscape(docs[i].id).c_str(),
                    JsonEscape(docs[i].text).c_str());
        }
        fclose(f);
    }

    size_t truncated = 0;
    DealerImport(dir, emb_path, docs_path, L, true, seed, &truncated);
    CHECK(truncated == 1);

    // The released index j is a random label: row j of X must be the
    // quantized embedding of source document pi[j].
    std::vector<uint32_t> pi;
    {
        uint8_t perm_seed[16];
        PrfStream::DeriveKey(seed, 9, perm_seed);
        RandomPermutation(N, perm_seed, &pi);
    }
    const uint64_t *X2 = MapFile(DealerPrivateDir(dir) + "/X.bin", (size_t)N * kEmbdim * 8);
    int bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int64_t j = 0; j < (int64_t)N; j++) {
        std::vector<double> row(kEmbdim);
        for (uint32_t t = 0; t < kEmbdim; t++) row[t] = emb[(size_t)pi[j] * kEmbdim + t];
        std::vector<uint64_t> q(kEmbdim);
        QuantizeUnit(row.data(), kEmbdim, q.data());
        if (memcmp(q.data(), X2 + (size_t)j * kEmbdim, (size_t)kEmbdim * 8) != 0) bad++;
    }
    CHECK(bad == 0);
    // Owner map: j -> the source id.
    {
        std::string map =
            ReadFileBytes(DealerPrivateDir(dir) + "/owner_map.jsonl", (size_t)64 << 20);
        size_t line = 0;
        int map_bad = 0;
        for (uint32_t j = 0; j < N; j++) {
            size_t end = map.find('\n', line);
            if (end == std::string::npos) {
                map_bad++;
                break;
            }
            std::string l = map.substr(line, end - line);
            line = end + 1;
            std::string id;
            if (!JsonFieldString(l, "id", &id) || id != docs[pi[j]].id) map_bad++;
        }
        CHECK(map_bad == 0);
    }

    // End-to-end query on the imported corpus, then decrypt every released
    // row against its source document.
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    QueryParams qp = QueryParams::FromProfile(N, 16);
    uint8_t qseed[16];
    PrfStream(seed).Bytes(12288, 16, qseed);
    std::vector<uint64_t> pl0, pl1;
    int restarts = 0;
    bool r = RunE2e(
        ctx, N, 16, {qp, qp, qp, qp, qp, qp}, 0, qseed, &restarts, nullptr, nullptr, &pl0, &pl1);
    CHECK(r);
    const std::string store = ReadFileBytes(dir + "/s0/store.bin", (size_t)N * StoreRowBytes(L));
    CHECK(store == ReadFileBytes(dir + "/s1/store.bin", (size_t)N * StoreRowBytes(L)));
    int dec_bad = 0;
    for (const ReleasedRow &row : ReleasedRows(pl0, pl1, 16, N)) {
        std::string id, text;
        if (!DecryptRow(store, L, row, &id, &text)) {
            dec_bad++;
            continue;
        }
        const JsonlDoc &src = docs[pi[row.j]];
        std::string want_text = src.text;
        if (8 + src.id.size() + want_text.size() > L) want_text.resize(L - 8 - src.id.size());
        if (id != src.id || text != want_text) dec_bad++;
    }
    CHECK(dec_bad == 0);
    printf("owner import: permutation %d bad rows, %d/%u decrypt mismatches -> %s\n", bad, dec_bad,
        16, bad == 0 && dec_bad == 0 && r && truncated == 1 ? "ok" : "FAIL");
    munmap((void *)X2, (size_t)N * kEmbdim * 8);
    std::string cmd = "rm -rf " + dir + " " + emb_path + " " + docs_path;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// ---- PIR tests. ----

// The user side of one batch: runs PirFetch against two in-process server
// threads (each reads the request and answers from the store).
struct PirE2e {
    std::vector<JsonlDoc> docs;
    std::vector<uint32_t> unplaced;
    bool refused = false;
    bool ok = false;
};

PirE2e PirRoundTrip(const std::string &dir, uint32_t N, uint32_t L, const uint8_t salt[16],
    uint32_t qid, const std::vector<PirRow> &rows) {
    PirE2e out;
    PairRun u0, u1;
    auto server = [&](int party, Transport *tp) {
        PirService svc(party, ServerDir(dir, party), N, L, salt);
        const PirLayout &lay = svc.LayoutFor((uint32_t)rows.size());
        std::vector<uint8_t> buf(PirRequestBytes(lay));
        tp->Recv(kPhPir, buf.data(), buf.size());
        int64_t ans_ns = 0, bytes_out = 0;
        svc.AnswerFrom(buf.data(), buf.size(), (uint32_t)rows.size(), *tp, &ans_ns, &bytes_out);
    };
    std::thread t0(server, 0, u0.t0.get());
    std::thread t1(server, 1, u1.t0.get());
    PirTimings tim;
    uint8_t seed[16];
    OsRandom(seed, 16);
    out.ok = PirFetch(
        qid, N, L, salt, seed, rows, *u0.t1, *u1.t1, &out.docs, &out.unplaced, &tim, &out.refused);
    t0.join();
    t1.join();
    return out;
}

// Documents of the synthetic corpus (the derivation the setup uses).
std::string SyntheticTextOf(const uint8_t seed[16], uint32_t j, uint32_t L) {
    uint8_t tseed0[16], tseed[16];
    PrfStream::DeriveKey(seed, 10, tseed0);
    PrfStream::DeriveKey(tseed0, j, tseed);
    std::string text;
    GenSyntheticText(tseed, L - kDocHeaderBytes, &text);
    return text;
}

// N = 2^14 and 2^16, every k class including k = 1: run one e2e query per
// k, fetch the k documents by PIR, and check every returned plaintext
// equals the document.
void TestPirFetch() {
    int bad = 0;
    for (uint32_t N : {1u << 14, 1u << 16}) {
        char tmpl[] = "/dev/shm/p2rag-impl-pir-XXXXXX";
        std::string dir = mkdtemp(tmpl);
        uint8_t seed[16] = {41, 41, 41, 41};
        const uint32_t L = 256;
        DealerSetup(dir, N, kEmbdim, 0, L, seed);
        E2eCtx ctx;
        ctx.setup_dir = dir;
        ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
        EnsureDcfInit(ctx.meta);
        std::vector<uint64_t> ksh[2];
        for (int pr = 0; pr < 2; pr++) {
            std::string kd =
                ReadFileBytes(dir + "/s" + std::to_string(pr) + "/K.bin", (size_t)N * 16);
            ksh[pr].resize((size_t)N * 2);
            memcpy(ksh[pr].data(), kd.data(), kd.size());
        }
        const uint32_t kmax = N / 32 > 1024 ? 1024 : N / 32;
        for (uint32_t k : {1u, 16u, 17u, 100u, 101u, kmax}) {
            QueryParams qp = QueryParams::FromProfile(N, k);
            uint8_t qseed[16];
            PrfStream(seed).Bytes((uint64_t)(N + k) * 16, 16, qseed);
            std::vector<uint64_t> pl0, pl1;
            int restarts = 0;
            bool r = RunE2e(
                ctx, N, k, {qp, qp, qp, qp}, 500, qseed, &restarts, nullptr, nullptr, &pl0, &pl1);
            if (!r) {
                printf("pir fetch N=%u k=%u: e2e query failed\n", N, k);
                bad++;
                continue;
            }
            std::vector<PirRow> rows;
            for (const ReleasedRow &rr : ReleasedRows(pl0, pl1, k, N))
                rows.push_back({rr.j, rr.k_lo, rr.k_hi, rr.w});
            PirE2e e = PirRoundTrip(dir, N, L, ctx.meta.pir_salt, 500, rows);
            if (e.refused || e.unplaced.size() != 0 || e.docs.size() != k) {
                printf("pir fetch N=%u k=%u: refused=%d unplaced=%zu docs=%zu/%u\n", N, k,
                    (int)e.refused, e.unplaced.size(), e.docs.size(), k);
                bad++;
                continue;
            }
            int dbad = 0;
            for (uint32_t i = 0; i < k; i++) {
                if (e.docs[i].text != SyntheticTextOf(seed, rows[i].j, L)) {
                    dbad++;
                    if (dbad <= 3)
                        printf("  mismatch row %u: j=%u (fresh %u) got '%s' want '%s'\n", i,
                            rows[i].j, ReleasedRows(pl0, pl1, k, N)[i].j,
                            e.docs[i].text.substr(0, 16).c_str(),
                            SyntheticTextOf(seed, rows[i].j, L).substr(0, 16).c_str());
                }
            }
            if (dbad) {
                printf("pir fetch N=%u k=%u: %d documents mismatch\n", N, k, dbad);
                bad += dbad;
            }
        }
        printf("pir fetch N=%u: all k classes checked\n", N);
        std::string cmd = "rm -rf " + dir;
        if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
    }
    CHECK(bad == 0);
    printf("pir fetch (N=2^14,2^16; k=1,16,17,100,101,kmax): %d failures -> %s\n", bad,
        bad == 0 ? "ok" : "FAIL");
}

// Forced cuckoo failure: duplicate indices make the exact matching leave
// the duplicates unplaced (their candidate buckets collide); the request
// still has the same shape and the user reports the local error.
// Empty buckets: a small corpus in the largest class (3N < B) leaves most
// buckets empty; their DPF domain is 2 (padding only), the dummy positions
// cover the whole domain, and every fetched document still decrypts.
void TestPirEmptyBuckets() {
    const uint32_t N = 256, L = 256, k = 101;
    char tmpl[] = "/dev/shm/p2rag-impl-pire-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {53, 53, 53, 53};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    const SetupMeta meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(meta);
    const PirLayout lay = PirLayout::Build(N, PirBucketsFor(k), meta.pir_salt);
    uint32_t empty = 0, bad_dom = 0;
    for (uint32_t b = 0; b < lay.B; b++) {
        empty += lay.counts[b] == 0;
        const uint32_t n = std::max<uint32_t>(1, lay.counts[b]);
        int want = 1;
        while ((1u << want) < n) want++;
        bad_dom += lay.dom_bits[b] != want;
    }
    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd = ReadFileBytes(ServerDir(dir, pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }
    std::vector<PirRow> rows(k);
    for (uint32_t i = 0; i < k; i++) {
        const uint32_t j = i * 2;
        rows[i] = PirRow{j, ksh[0][(size_t)j * 2] + ksh[1][(size_t)j * 2],
            ksh[0][(size_t)j * 2 + 1] + ksh[1][(size_t)j * 2 + 1], 0};
    }
    int fails = 0;
    for (uint32_t rep = 0; rep < 4; rep++) {
        PirE2e e = PirRoundTrip(dir, N, L, meta.pir_salt, rep, rows);
        if (!e.ok || e.refused || !e.unplaced.empty() || e.docs.size() != k) {
            fails++;
            continue;
        }
        for (uint32_t i = 0; i < k; i++)
            if (e.docs[i].text != SyntheticTextOf(seed, rows[i].j, L)) fails++;
    }
    const bool ok = empty > lay.B / 2 && bad_dom == 0 && fails == 0;
    CHECK(ok);
    printf("pir empty buckets (N=256, B=%u, %u empty): %d failures -> %s\n", lay.B, empty, fails,
        ok ? "ok" : "FAIL");
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

void TestPirForcedFailure() {
    const uint32_t N = 1u << 14, L = 256;
    char tmpl[] = "/dev/shm/p2rag-impl-pirf-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {43, 43, 43, 43};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd = ReadFileBytes(dir + "/s" + std::to_string(pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }
    // The placer itself on a crafted graph: four indices whose candidates
    // live in three buckets cannot all be placed.
    {
        std::vector<uint32_t> idx = {0, 1, 2, 3};
        std::vector<uint32_t> cand = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
        std::vector<int32_t> match;
        std::vector<uint32_t> unplaced = PirPlace(idx, cand, 3, &match);
        CHECK(unplaced.size() == 1);
        int placed = 0;
        for (int32_t m : match) placed += m >= 0;
        CHECK(placed == 3);
        printf("pir forced failure (placer): %zu unplaced of 4 -> %s\n", unplaced.size(),
            unplaced.size() == 1 ? "ok" : "FAIL");
    }
    // Full fetch with the same document four times: its three candidate
    // buckets hold at most three of the rows, so the fourth reports the
    // local error; the request shape is unchanged (the server answers it
    // normally) and the placed copies decrypt. Each row carries the full
    // reconstructed key (PirFetch decrypts per row).
    {
        const uint32_t j0 = 77;
        const uint64_t klo = ksh[0][(size_t)j0 * 2] + ksh[1][(size_t)j0 * 2];
        const uint64_t khi = ksh[0][(size_t)j0 * 2 + 1] + ksh[1][(size_t)j0 * 2 + 1];
        std::vector<PirRow> rows(4, PirRow{j0, klo, khi, 0});
        PirE2e e = PirRoundTrip(dir, N, L, ctx.meta.pir_salt, 9, rows);
        CHECK(!e.refused);
        CHECK(e.unplaced.size() == 1);
        CHECK(e.docs.size() == 3);
        int dbad = 0;
        for (const JsonlDoc &d : e.docs)
            if (d.text != SyntheticTextOf(seed, j0, L)) dbad++;
        CHECK(dbad == 0);
        printf("pir forced failure (duplicated index): refused=%d unplaced=%zu docs=%zu -> %s\n",
            (int)e.refused, e.unplaced.size(), e.docs.size(),
            !e.refused && e.unplaced.size() == 1 && e.docs.size() == 3 && dbad == 0 ? "ok"
                                                                                    : "FAIL");
    }
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// The refusal rules over a real connection: a second batch for the same
// qid and a batch after a rejected query are refused; honest batches are
// answered; the next query on the same connection works throughout.
void TestPirRefusal() {
    const uint32_t N = 1024, L = 256;
    char tmpl[] = "/dev/shm/p2rag-impl-pirr-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {47, 47, 47, 47};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    const QueryParams qp = QueryParams::FromProfile(N, 16);
    // qid 3 runs with a forced level-1 capacity (the next level's sample
    // size), so every attempt overflows and the query restart-exhausts.
    QueryParams forced = qp;
    forced.caps[0] = forced.lvl_m[1];
    for (uint32_t qid = 0; qid < 7; qid++)
        for (uint32_t att = 0; att < 3; att++)
            DealerMaterial(dir, dir, qid == 3 ? forced : qp, qid, att, seed, nullptr);
    g_test_params_hook = [](uint32_t qid, QueryParams *p) {
        if (qid == 3) p->caps[0] = p->lvl_m[1];
    };
    std::vector<uint64_t> ksh[2];
    for (int pr = 0; pr < 2; pr++) {
        std::string kd = ReadFileBytes(dir + "/s" + std::to_string(pr) + "/K.bin", (size_t)N * 16);
        ksh[pr].resize((size_t)N * 2);
        memcpy(ksh[pr].data(), kd.data(), kd.size());
    }
    std::vector<uint64_t> honest(kEmbdim), attack(kEmbdim, 0);
    GenQueryFixed((const uint8_t *)"pir-refusal-q", kEmbdim, honest.data());
    attack[0] = 1ull << 34;
    PairRun peer, u0, u1;
    std::atomic<bool> ok0{true}, ok1{true};
    auto srv = [&](int party, Transport *user, Transport *peert, std::atomic<bool> &ok) {
        CorpusShares s(N, kEmbdim, ServerDir(dir, party), 4);
        PirService pir(party, ServerDir(dir, party), N, L, ctx.meta.pir_salt);
        ServerState state;
        state.budget = 52;
        if (ServeConnection(party, s, ksh[party].data(), ServerDir(dir, party), 7, 3, &pir, *user,
                *peert, state, nullptr) != ServeResult::kServed)
            ok = false;
    };
    std::thread t0(srv, 0, u0.t0.get(), peer.t0.get(), std::ref(ok0));
    std::thread t1(srv, 1, u1.t0.get(), peer.t1.get(), std::ref(ok1));
    std::mt19937_64 rng(1234);
    auto SharesOf = [&](const std::vector<uint64_t> &p) {
        std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
        for (int t = 0; t < kEmbdim; t++) p0[t] = rng();
        for (int t = 0; t < kEmbdim; t++) p1[t] = p[t] - p0[t];
        return std::make_pair(p0, p1);
    };
    auto SendReq = [&](const std::vector<uint64_t> &p, uint32_t k, uint64_t uid = 0) {
        auto pr = SharesOf(p);
        std::vector<uint8_t> req(kUserRequestBytes, 0);
        memcpy(req.data(), &uid, 8);
        memcpy(req.data() + 8, &k, 4);
        memcpy(req.data() + 12, pr.first.data(), (size_t)kEmbdim * 8);
        u0.t1->Send(kPhUser, req.data(), req.size());
        memcpy(req.data() + 12, pr.second.data(), (size_t)kEmbdim * 8);
        u1.t1->Send(kPhUser, req.data(), req.size());
    };
    uint32_t expect_qid = 0;
    int qid_errors = 0;
    auto ReadStatus = [&]() {
        uint8_t h0[kReplyHeaderBytes], h1[kReplyHeaderBytes];
        u0.t1->Recv(kPhUser, h0, sizeof(h0));
        u1.t1->Recv(kPhUser, h1, sizeof(h1));
        uint32_t q0 = 0, q1 = 0;
        memcpy(&q0, h0 + 1, 4);
        memcpy(&q1, h1 + 1, 4);
        if (q0 != expect_qid || q1 != expect_qid) qid_errors++;
        expect_qid++;
        return std::make_pair(h0[0], h1[0]);
    };
    auto ReadPayload = [&](uint32_t k = 16) {
        std::vector<uint64_t> pl((size_t)k * 4);
        u0.t1->Recv(kPhUser, pl.data(), (size_t)k * 4 * 8);
        u1.t1->Recv(kPhUser, pl.data(), (size_t)k * 4 * 8);
        return pl;
    };
    const uint32_t B = PirBucketsFor(16);
    // A well-formed batch for qid: random positions, correct sizes.
    auto SendBatch = [&](uint32_t qid) {
        const uint32_t Nl = N;
        const PirLayout lay = PirLayout::Build(Nl, B, ctx.meta.pir_salt);
        const size_t req_bytes = PirRequestBytes(lay);
        std::vector<uint8_t> req(req_bytes);
        memcpy(req.data(), &qid, 4);
        PrfStream kseed((const uint8_t *)"pir-refusal-key0");
        size_t off = 4;
        for (uint32_t b = 0; b < B; b++) {
            uint8_t seeds[32];
            kseed.Bytes((uint64_t)b * 32, 32, seeds);
            DpfGen(lay.dom_bits[b], 0, (const uint8_t (*)[16])seeds, req.data() + off,
                req.data() + off);
            off += DpfKeyBytes(lay.dom_bits[b]);
        }
        u0.t1->Send(kPhPir, req.data(), req.size());
        u1.t1->Send(kPhPir, req.data(), req.size());
    };
    auto BatchStatus = [&]() {
        uint8_t s0 = 9, s1 = 9;
        u0.t1->Recv(kPhPir, &s0, 1);
        u1.t1->Recv(kPhPir, &s1, 1);
        return std::make_pair(s0, s1);
    };
    auto DrainBlocks = [&]() {
        std::vector<uint8_t> blk((size_t)B * (L + 16));
        u0.t1->Recv(kPhPir, blk.data(), blk.size());
        u1.t1->Recv(kPhPir, blk.data(), blk.size());
    };
    int failures = 0;
    // Budget 52 for user 0 on both servers. Every request consumes the
    // next qid (0, 1, 2, ...) on both servers whatever its outcome.
    // qid 0 accepted, batch answered, second batch refused. c_0 = 16.
    SendReq(honest, 16);
    if (ReadStatus() != std::make_pair(kReplyOk, kReplyOk)) failures++;
    ReadPayload();
    SendBatch(0);
    if (BatchStatus() != std::make_pair((uint8_t)0, (uint8_t)0)) failures++;
    DrainBlocks();
    SendBatch(0);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    // qid 1 rejected at the gate (attack vector, not charged); a batch for
    // it is refused.
    SendReq(attack, 16);
    if (ReadStatus() != std::make_pair(kReplyReject, kReplyReject)) failures++;
    SendBatch(1);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    // qid 2 honest works and its batch is answered. c_0 = 32.
    SendReq(honest, 16);
    if (ReadStatus() != std::make_pair(kReplyOk, kReplyOk)) failures++;
    ReadPayload();
    SendBatch(2);
    if (BatchStatus() != std::make_pair((uint8_t)0, (uint8_t)0)) failures++;
    DrainBlocks();
    // qid 3 restart-exhausts: both servers send the failure status, keep
    // the connection, and refuse a batch for it. The first attempt passed
    // the gate, so it is charged: c_0 = 48.
    SendReq(honest, 16);
    if (ReadStatus() != std::make_pair(kReplyFail, kReplyFail)) failures++;
    SendBatch(3);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    // qid 4: k = 16 would bring c_0 to 64 > 52 (the restart was charged):
    // both reject at the public checks.
    SendReq(honest, 16);
    if (ReadStatus() != std::make_pair(kReplyReject, kReplyReject)) failures++;
    // qid 5: k = 4 fits (c_0 = 52) and its batch is answered.
    SendReq(honest, 4);
    if (ReadStatus() != std::make_pair(kReplyOk, kReplyOk)) failures++;
    ReadPayload(4);
    SendBatch(5);
    if (BatchStatus() != std::make_pair((uint8_t)0, (uint8_t)0)) failures++;
    DrainBlocks();
    // qid 6: another user, own counter, works. A batch naming the older
    // qid 5 is refused; the batch for qid 6 is answered.
    SendReq(honest, 16, 9);
    if (ReadStatus() != std::make_pair(kReplyOk, kReplyOk)) failures++;
    ReadPayload();
    SendBatch(5);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    SendBatch(6);
    if (BatchStatus() != std::make_pair((uint8_t)0, (uint8_t)0)) failures++;
    DrainBlocks();
    t0.join();
    t1.join();
    g_test_params_hook = nullptr;
    CHECK(ok0 && ok1);
    CHECK(failures == 0);
    printf(
        "pir refusal rules (second batch, after reject, after restart failure, older qid), "
        "restart charged to the budget, reply qids: %d failures -> %s\n",
        failures, failures == 0 && ok0 && ok1 ? "ok" : "FAIL");
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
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
            DealerSetup(dir, N, kEmbdim, tie_mode, 512, seed);
            E2eCtx ctx;
            ctx.setup_dir = dir;
            ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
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
    // Material lives in a fresh /dev/shm dir; the setup stays in place.
    char tmpl[] = "/dev/shm/p2rag-impl-rh-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    E2eCtx ctx;
    ctx.setup_dir = sdir_env;
    ctx.meta = LoadPublicMeta(PublicMetaPath(sdir_env));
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
                DealerMaterial(sdir_env, dir, qp, (uint32_t)q, (uint32_t)a, dseed, nullptr);
                RunPair(
                    [&](Transport *tp) {
                        CorpusShares s(N, kEmbdim, ServerDir(std::string(sdir_env), 0), 36);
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
                        CorpusShares s(N, kEmbdim, ServerDir(std::string(sdir_env), 1), 36);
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
                if (positions[0] != positions[1] || payload[0].size() != (size_t)k * 4) wrong++;
                else {
                    const uint64_t *X2 =
                        MapFile(DealerPrivateDir(sdir_env) + "/X.bin", (size_t)N * kEmbdim * 8);
                    std::vector<uint8_t> got(N, 0);
                    for (uint32_t i = 0; i < k; i++) {
                        uint64_t idx = payload[0][i * 4 + 1] + payload[1][i * 4 + 1];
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
        if (!getenv("P2RAG_F4_ONLY")) {
            TestGadget();
            TestCompositeKeyOrder();
            TestShuffle();
            TestCompact();
            TestIntervalIdentity();
            TestDcf64Edges();
            TestProfiles();
            TestSeedDomains();
            TestDealerSecrets();
            TestRandPermUniform();
            TestE2e();
            TestValidityGate();
            TestPlaintextAttack();
            TestServeE2E();
            TestSyntheticStore();
            TestOwnerImport();
        }
        TestPirFetch();
        TestPirForcedFailure();
        TestPirEmptyBuckets();
        TestPirRefusal();
    }
    TestRestartHarness();
    TestTieExhaustive();
    printf("%s: %d failures\n", g_failures == 0 ? "ALL OK" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
