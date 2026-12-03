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
#include <sys/resource.h>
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
// The shim models each direction as a FIFO link: back-to-back messages
// queue behind each other, so n messages of b bytes arrive no earlier than
// n * b / bw + delay after the first send. A close between frames reads
// as kRecvClosed.
void TestTransportShim() {
    int lfd = ListenOn(0);
    sockaddr_in addr;
    socklen_t alen = sizeof(addr);
    getsockname(lfd, (sockaddr *)&addr, &alen);
    const int port = ntohs(addr.sin_port);
    const int cfd = ConnectRetry("127.0.0.1", port, 100, 20);
    const int afd = AcceptConn(lfd);
    close(lfd);
    const int64_t delay = 2000000;  // 2 ms
    const double bw = 1e6;          // 1 MB/s
    std::unique_ptr<Transport> a(new Transport(afd, delay, bw));
    std::unique_ptr<Transport> c(new Transport(cfd, delay, bw));
    const size_t len = 10000;
    std::vector<uint8_t> buf(len, 7);
    const int64_t t0 = NowNs();
    for (int i = 0; i < 3; i++) c->Send(kPhUser, buf.data(), len);
    for (int i = 0; i < 3; i++) a->Recv(kPhUser, buf.data(), len);
    const double ms = (double)(NowNs() - t0) / 1e6;
    const double want = 3 * (double)(len + 13) / bw * 1e3 + 2.0;
    CHECK(ms >= want - 0.1 && ms < want + 50);
    c.reset();  // closes the connection between frames
    uint8_t req[8];
    size_t got_len = 0;
    const int got = a->RecvEither(kPhUser, req, sizeof(req), kPhPir, req, sizeof(req), &got_len);
    CHECK(got == Transport::kRecvClosed);
    printf("transport shim: 3 x %zu B at 1 MB/s + 2 ms in %.1f ms (want %.1f), clean close %s\n",
        len, ms, want, got == Transport::kRecvClosed ? "ok" : "BAD");
    // Throwing mode: a close in the middle of a frame and a peer that
    // closes during an Exchange raise TransportError (no exit, no spin).
    bool mid_ok = false, exch_ok = false;
    {
        PairRun pr;
        pr.t0->SetThrowOnError(true);
        uint8_t hdr_part[5] = {(uint8_t)kPhUser, 0, 0, 0, 0};
        if (send(pr.t1->fd(), hdr_part, sizeof(hdr_part), MSG_NOSIGNAL) != 5) mid_ok = false;
        pr.t1.reset();
        try {
            pr.t0->RecvEither(kPhUser, req, sizeof(req), kPhPir, req, sizeof(req), &got_len);
        } catch (const TransportError &) {
            mid_ok = true;
        }
    }
    {
        PairRun pr;
        pr.t0->SetThrowOnError(true);
        pr.t1.reset();
        uint8_t x[4] = {0}, y[4];
        try {
            pr.t0->Exchange(kPhCheck, x, 4, y, 4);
        } catch (const TransportError &) {
            exch_ok = true;
        }
    }
    CHECK(mid_ok && exch_ok);
    printf("transport errors: mid-frame close %s, peer close in exchange %s\n",
        mid_ok ? "ok" : "BAD", exch_ok ? "ok" : "BAD");
    // A send timestamp in the future is clamped: the shim receiver does
    // not sleep until it.
    {
        int lfd2 = ListenOn(0);
        sockaddr_in ad;
        socklen_t al = sizeof(ad);
        getsockname(lfd2, (sockaddr *)&ad, &al);
        const int cfd2 = ConnectRetry("127.0.0.1", ntohs(ad.sin_port), 100, 20);
        Transport rx(AcceptConn(lfd2), 1000000, 0);  // 1 ms delay
        close(lfd2);
        uint8_t frame[13 + 4];
        frame[0] = (uint8_t)kPhUser;
        const int64_t future = NowNs() + 3600ll * 1000000000ll;
        memcpy(frame + 1, &future, 8);
        const uint32_t four = 4;
        memcpy(frame + 9, &four, 4);
        memset(frame + 13, 1, 4);
        const int64_t t1 = NowNs();
        bool sent = send(cfd2, frame, sizeof(frame), MSG_NOSIGNAL) == (ssize_t)sizeof(frame);
        uint8_t got4[4];
        rx.Recv(kPhUser, got4, 4);
        const double wait_ms = (double)(NowNs() - t1) / 1e6;
        close(cfd2);
        const bool clamp_ok = sent && wait_ms < 100;
        CHECK(clamp_ok);
        printf("shim: future send timestamp clamped (%.1f ms) -> %s\n", wait_ms,
            clamp_ok ? "ok" : "BAD");
    }
    // Accept under descriptor exhaustion: AcceptOnce returns -1 (EMFILE)
    // instead of ending the process, and accepts once a descriptor is free.
    {
        int lfd3 = ListenOn(0);
        sockaddr_in ad;
        socklen_t al = sizeof(ad);
        getsockname(lfd3, (sockaddr *)&ad, &al);
        const int cfd3 = ConnectRetry("127.0.0.1", ntohs(ad.sin_port), 100, 20);
        rlimit old;
        getrlimit(RLIMIT_NOFILE, &old);
        std::vector<int> fill;
        rlimit lim = old;
        lim.rlim_cur = (rlim_t)(cfd3 + 64);
        setrlimit(RLIMIT_NOFILE, &lim);
        for (;;) {
            const int d = dup(lfd3);
            if (d < 0) break;
            fill.push_back(d);
        }
        const int first = AcceptOnce(lfd3);
        if (!fill.empty()) {
            close(fill.back());
            fill.pop_back();
        }
        const int second = AcceptOnce(lfd3);
        for (int d : fill) close(d);
        setrlimit(RLIMIT_NOFILE, &old);
        const bool acc_ok = first == -1 && second >= 0;
        if (second >= 0) close(second);
        close(cfd3);
        close(lfd3);
        CHECK(acc_ok);
        printf("accept under EMFILE: transient -1, then accepted -> %s\n", acc_ok ? "ok" : "BAD");
    }
}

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
        // Small-k classes stay within min(1024, N/32); the large-k classes
        // are doubling classes (2^j + 1, 2^(j+1)) up to N/4.
        // A class above min(1024, N/32) is a large-k class, e.g., (513, 1024)
        // for N = 2^14.
        if (e.kmax > (e.N / 32 > 1024 ? 1024 : e.N / 32))
            CHECK(e.kmax <= e.N / 4 && (e.kmax & (e.kmax - 1)) == 0 && e.kmin == e.kmax / 2 + 1);
        CHECK(e.caps[0] <= e.N);
        // Each level's input capacity holds its sample (the dealer refuses
        // a row that breaks this).
        CHECK(e.caps[0] >= e.m[1] && e.caps[1] >= e.m[2]);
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
    // Every k of 1..N/4 has a row at N = 2^20 (no gaps up to the large-k
    // range), and its PIR class exists.
    for (uint32_t k = 1; k <= (1u << 18); k = k < 64 ? k + 1 : k + 61) {
        CHECK(FindProfile(1u << 20, k) != nullptr);
        CHECK(PirBucketsFor(k) >= k);
    }
    CHECK(FindProfile(1u << 20, (1u << 18) + 1) == nullptr);
    // The P1 pivot rule equals the simulator's onesided_t (values from
    // proto/profiles/sim.py), on the plain path and on the log-domain path
    // (the last two inputs).
    {
        struct T {
            uint32_t kk, m, n, t;
        } cases[] = {{16, 256, 1048576, 2}, {1024, 256, 1048576, 3}, {1000, 128, 30000, 12},
            {300, 64, 1200, 29}, {200000, 1024, 300000, 756}, {65536, 512, 1048576, 50},
            {1, 256, 1000, 1}, {4095, 2048, 5088, 1735}, {262144, 2048, 351786, 1635}};
        for (const T &c : cases) CHECK(OneSidedTForTest(c.kk, c.m, c.n, 3e-3) == c.t);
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
        MapFile(OwnerPrivateDir(ctx.setup_dir) + "/X.bin", (size_t)N * kEmbdim * 8);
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
// Alternative profile table (--profile-file): rows load, replace the
// compiled table, and run end to end with the general-rank level shapes of
// the ablation baselines (P2-P2-F and F-F-F); the reset restores the table.
// Reuses the N = 512 setup of TestE2e in g_tmpdir.
void TestProfileFile() {
    const uint32_t N = 512;
    const std::string path = g_tmpdir + "/profile_file.txt";
    {
        FILE *f = fopen(path.c_str(), "w");
        fprintf(f, "# test table\n");
        fprintf(f, "512 1 8 1 1 2 64 32 8 200 60 40 0.003 3 12345 0.01 14\n");
        fprintf(f, "  512 9 16 2 2 2 4 8 8 400 200 60 0.003 3 777 0.02 10\n");
        fclose(f);
    }
    const SelProfileEntry *orig = FindProfile(N, 1);
    const int orig_type0 = orig->type[0];
    LoadProfileFile(path.c_str());
    CHECK(SelProfileCount() == 2);
    const SelProfileEntry *a = FindProfile(N, 8), *b = FindProfile(N, 9);
    CHECK(a != nullptr && b != nullptr && a != b);
    CHECK(FindProfile(N, 17) == nullptr);
    CHECK(a->type[0] == kLvlP2 && a->m[1] == 32 && a->caps[2] == 40 && a->prov_keys == 12345);
    CHECK(b->type[2] == kLvlF && b->caps[0] == 400 && b->rounds == 10 && b->restart_sim == 0.02);
    E2eCtx ctx;
    ctx.setup_dir = g_tmpdir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(ctx.setup_dir));
    uint8_t qseed[16] = {9, 1, 9, 1};
    bool ok = true;
    uint32_t qid = 50000;
    for (uint32_t k : {1u, 8u, 9u, 16u}) {
        QueryParams qp = QueryParams::FromProfile(N, k);
        CHECK(qp.lvl_type[0] == (k <= 8 ? kLvlP2 : kLvlF));
        int restarts = 0;
        bool r = RunE2e(ctx, N, k, {qp, qp, qp, qp}, qid++, qseed, &restarts);
        ok = ok && r;
        printf("e2e profile file N=%u k=%2u %s: %s (restarts %d)\n", N, k,
            k <= 8 ? "P2-P2-F" : "F-F-F", r ? "ok" : "FAIL", restarts);
    }
    CHECK(ok);
    ResetProfileFile();
    CHECK(FindProfile(N, 1) == orig && FindProfile(N, 1)->type[0] == orig_type0);
    CHECK(FindProfile(N, 9) != nullptr && FindProfile(N, 9)->type[0] == orig_type0);
    printf("profile file: loaded, ran, reset: %s\n", ok ? "ok" : "FAIL");
}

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
    const std::vector<std::string> want_root = {"dealer", "owner", "public.bin", "s0", "s1"};
    const std::vector<std::string> want_srv = {"B.bin", "E.bin", "K.bin", "q0a0.bin", "store.bin"};
    const std::vector<std::string> want_dealer = {"dealer.bin"};
    bad += DirEntries(dir) != want_root;
    bad += DirEntries(ServerDir(dir, 0)) != want_srv;
    bad += DirEntries(ServerDir(dir, 1)) != want_srv;
    bad += DirEntries(DealerPrivateDir(dir)) != want_dealer;

    // No server-readable file contains a dealer seed (16-byte search).
    const uint8_t *seeds[3] = {seed, sec.seed_b0, sec.seed_b1};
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
    // Runs both servers in-process as one session each over n_users user
    // connection pairs (attempt budget `attempts[b]` on server b), while
    // `drive` plays the users. Returns true iff both sessions served nq
    // requests without a fatal result.
    auto RunServeN =
        [&](const std::string mat_root[2], uint32_t nq, uint64_t limit, uint32_t n_users,
            const std::function<void(std::vector<UserSide> &)> &drive, const uint32_t attempts[2]) {
            PairRun peer;
            std::vector<std::unique_ptr<PairRun>> conn[2];
            for (int b = 0; b < 2; b++)
                for (uint32_t i = 0; i < n_users; i++) conn[b].emplace_back(new PairRun);
            std::atomic<bool> ok0{true}, ok1{true};
            auto srv = [&](int party, Transport *peert, std::atomic<bool> &ok) {
                CorpusShares s(N, kEmbdim, ServerDir(dir, party), 4);
                ServerState state;
                state.budget = limit;
                ServerSession sess(party, s, ksh[party].data(), ServerDir(mat_root[party], party),
                    attempts[party], nullptr, *peert, state, nullptr);
                for (auto &c : conn[party]) sess.AddUser(c->t0.get(), false);
                if (sess.Serve(nq) != ServeResult::kServed || state.handled != nq) ok = false;
            };
            std::thread t0(srv, 0, peer.t0.get(), std::ref(ok0));
            std::thread t1(srv, 1, peer.t1.get(), std::ref(ok1));
            std::vector<UserSide> us;
            for (uint32_t i = 0; i < n_users; i++)
                us.push_back(UserSide{{conn[0][i]->t1.get(), conn[1][i]->t1.get()}, &rng});
            drive(us);
            t0.join();
            t1.join();
            return ok0 && ok1;
        };
    const uint32_t one_attempt[2] = {1, 1};
    auto RunServe = [&](const std::string mat_root[2], uint32_t nq, uint64_t limit,
                        const std::function<void(UserSide &)> &drive) {
        return RunServeN(
            mat_root, nq, limit, 1, [&](std::vector<UserSide> &us) { drive(us[0]); }, one_attempt);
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
        bool ok = RunServeN(
            same, 6, 20, 2,
            [&](std::vector<UserSide> &us) {
                UserSide &u = us[0], &v = us[1];
                fine &= Both(u.Ask(16, 7, honest), kReplyOk);
                fine &= Both(u.Ask(16, 7, honest), kReplyReject);
                fine &= Both(u.Ask(4, 7, honest), kReplyOk);
                fine &= Both(u.Ask(1, 7, honest), kReplyReject);   // 20 + 1 > 20
                fine &= Both(v.Ask(16, 8, attack), kReplyReject);  // gate, not charged
                fine &= Both(v.Ask(16, 8, honest), kReplyOk);      // user 8 still has 20
            },
            one_attempt);
        CHECK(ok && fine);
        printf("serve e2e: budget 20 (16 ok, 16 rejected, 4 ok, per-user counters) -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // --- Part 5: connection rules. User 3 (connection pair A) binds its
    // connections with an honest query (qid 0), then sends a frame to S0
    // that is neither a query nor a PIR request and a valid half to S1. S0
    // names user 3 with half = unparsable, S1 takes user 3's half: both
    // reply reject with qid 1 and both close user 3's connections. A
    // request with another user id on a bound connection (pair B, bound to
    // 4) works (qid 2). A second connection claiming the bound id 4 (pair
    // C) is refused before any frame (reject naming the next qid, 3, which
    // is not consumed). A request with another user id on B's bound
    // connection is ill-formed and rejected (qid 3).
    for (uint32_t qid = 0; qid < 4; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        uint32_t open_after[2] = {9, 9};
        PairRun peer;
        PairRun c[2][3];
        std::atomic<bool> ok0{true}, ok1{true};
        auto srv = [&](int party, Transport *peert, std::atomic<bool> &ok) {
            CorpusShares s(N, kEmbdim, ServerDir(dir, party), 4);
            ServerState state;
            ServerSession sess(party, s, ksh[party].data(), ServerDir(dir, party), 1, nullptr,
                *peert, state, nullptr);
            for (int i = 0; i < 3; i++) sess.AddUser(c[party][i].t0.get(), false);
            if (sess.Serve(4) != ServeResult::kServed || state.next_qid != 4) ok = false;
            open_after[party] = (uint32_t)sess.open_connections();
        };
        std::thread t0(srv, 0, peer.t0.get(), std::ref(ok0));
        std::thread t1(srv, 1, peer.t1.get(), std::ref(ok1));
        UserSide ua{{c[0][0].t1.get(), c[1][0].t1.get()}, &rng};
        UserSide ub{{c[0][1].t1.get(), c[1][1].t1.get()}, &rng};
        UserSide uc{{c[0][2].t1.get(), c[1][2].t1.get()}, &rng};
        fine &= Both(ua.Ask(16, 3, honest), kReplyOk);
        const uint8_t junk[5] = {1, 2, 3, 4, 5};
        ua.t[0]->Send(kPhUser, junk, sizeof(junk));
        std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
        for (int t = 0; t < kEmbdim; t++) p0[t] = rng();
        for (int t = 0; t < kEmbdim; t++) p1[t] = honest[t] - p0[t];
        std::vector<uint8_t> req(kUserRequestBytes, 0);
        const uint64_t uid3 = 3;
        const uint32_t k16 = 16;
        memcpy(req.data(), &uid3, 8);
        memcpy(req.data() + 8, &k16, 4);
        memcpy(req.data() + 12, p1.data(), (size_t)kEmbdim * 8);
        ua.t[1]->Send(kPhUser, req.data(), req.size());
        uint8_t ha[kReplyHeaderBytes], hb[kReplyHeaderBytes];
        ua.t[0]->Recv(kPhUser, ha, sizeof(ha));
        ua.t[1]->Recv(kPhUser, hb, sizeof(hb));
        uint32_t qa = 9, qb = 9;
        memcpy(&qa, ha + 1, 4);
        memcpy(&qb, hb + 1, 4);
        fine &= ha[0] == kReplyReject && hb[0] == kReplyReject && qa == 1 && qb == 1;
        // Both servers closed user 3's connections: the next read sees EOF.
        for (int b = 0; b < 2; b++) {
            uint8_t x[8];
            size_t xl = 0;
            fine &= ua.t[b]->RecvEither(kPhUser, x, 8, kPhPir, x, 8, &xl) == Transport::kRecvClosed;
        }
        const uint32_t kk[2] = {16, 16};
        const uint64_t u45[2] = {4, 5};
        fine &= Both(ub.Ask(16, 4, honest), kReplyOk) && ub.last_qid[0] == 2;
        // A second connection with id 4 is refused before any frame.
        {
            std::vector<uint8_t> r(kUserRequestBytes, 0);
            const uint64_t uid4 = 4;
            memcpy(r.data(), &uid4, 8);
            memcpy(r.data() + 8, &k16, 4);
            for (int b = 0; b < 2; b++) uc.t[b]->Send(kPhUser, r.data(), r.size());
            for (int b = 0; b < 2; b++) {
                uint8_t h[kReplyHeaderBytes];
                uc.t[b]->Recv(kPhUser, h, sizeof(h));
                uint32_t q = 9;
                memcpy(&q, h + 1, 4);
                fine &= h[0] == kReplyReject && q == 3;
            }
        }
        // Bound to 4: halves naming 4 and 5 are ill-formed on S1 only, the
        // frames still pair user 4, and both reject (qid 3). nq = 4 is
        // reached; pair B stays open.
        fine &= Both(ub.Ask(kk, u45, honest), kReplyReject) && ub.last_qid[0] == 3;
        t0.join();
        t1.join();
        fine &= ok0 && ok1 && open_after[0] == 1 && open_after[1] == 1;
        CHECK(fine);
        printf(
            "serve e2e: unparseable half closes the user on both servers (qid 1), other user id "
            "on a bound connection rejected, duplicate id refused -> %s\n",
            fine ? "ok" : "FAIL");
    }

    // --- Part 6: two users whose requests reach the servers in opposite
    // order (S0 sees A then B, S1 sees B then A). S0 names A first, S1
    // takes A's half although B's arrived earlier: both queries are served.
    for (uint32_t qid = 0; qid < 2; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        bool ok = RunServeN(
            same, 2, UINT64_MAX, 2,
            [&](std::vector<UserSide> &us) {
                const std::string xd = ReadFileBytes(dir + "/owner/X.bin", (size_t)N * kEmbdim * 8);
                const std::vector<uint8_t> want =
                    PlainTopK((const uint64_t *)xd.data(), honest.data(), N, kEmbdim, 16);
                std::vector<uint8_t> req[2][2];  // [user][server]
                for (int u = 0; u < 2; u++) {
                    std::vector<uint64_t> p0(kEmbdim), p1(kEmbdim);
                    for (int t = 0; t < kEmbdim; t++) p0[t] = rng();
                    for (int t = 0; t < kEmbdim; t++) p1[t] = honest[t] - p0[t];
                    const uint64_t uid = 10 + u;
                    const uint32_t k = 16;
                    for (int b = 0; b < 2; b++) {
                        req[u][b].assign(kUserRequestBytes, 0);
                        memcpy(req[u][b].data(), &uid, 8);
                        memcpy(req[u][b].data() + 8, &k, 4);
                        memcpy(
                            req[u][b].data() + 12, (b == 0 ? p0 : p1).data(), (size_t)kEmbdim * 8);
                    }
                }
                us[1].t[1]->Send(kPhUser, req[1][1].data(), kUserRequestBytes);  // B -> S1
                usleep(100000);
                us[0].t[0]->Send(kPhUser, req[0][0].data(), kUserRequestBytes);  // A -> S0
                usleep(100000);
                us[1].t[0]->Send(kPhUser, req[1][0].data(), kUserRequestBytes);  // B -> S0
                usleep(100000);
                us[0].t[1]->Send(kPhUser, req[0][1].data(), kUserRequestBytes);  // A -> S1
                uint32_t qids[2][2];
                for (int u = 0; u < 2; u++) {
                    uint8_t h[2][kReplyHeaderBytes];
                    std::vector<uint64_t> pl[2];
                    for (int b = 0; b < 2; b++) {
                        us[u].t[b]->Recv(kPhUser, h[b], kReplyHeaderBytes);
                        memcpy(&qids[u][b], h[b] + 1, 4);
                        fine &= h[b][0] == kReplyOk;
                        pl[b].resize(16 * 4);
                        if (h[b][0] == kReplyOk)
                            us[u].t[b]->Recv(kPhUser, pl[b].data(), pl[b].size() * 8);
                    }
                    // The reconstructed rows are the plaintext top-16.
                    std::vector<ReleasedRow> rows = ReleasedRows(pl[0], pl[1], 16, N);
                    for (const ReleasedRow &r : rows) fine &= r.j < N && want[r.j];
                }
                // A was named first (earliest at S0): qid 0 for A, 1 for B.
                fine &= qids[0][0] == 0 && qids[0][1] == 0 && qids[1][0] == 1 && qids[1][1] == 1;
            },
            one_attempt);
        CHECK(ok && fine);
        printf("serve e2e: two users in opposite arrival order at S0/S1 both served -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // --- Part 7: the attempt budget A is in the frame. S0 runs with A = 1,
    // S1 with A = 2 (both hold the files): both reject at the public
    // checks; no attempt starts.
    for (uint32_t att = 0; att < 2; att++) DealerMaterial(dir, dir, qp1, 0, att, seed, nullptr);
    {
        bool fine = true;
        const uint32_t a12[2] = {1, 2};
        bool ok = RunServeN(
            same, 1, UINT64_MAX, 1,
            [&](std::vector<UserSide> &us) {
                fine &= Both(us[0].Ask(16, 0, honest), kReplyReject);
            },
            a12);
        CHECK(ok && fine);
        printf(
            "serve e2e: attempt budgets 1/2 rejected by both -> %s\n", ok && fine ? "ok" : "FAIL");
    }

    // --- Part 8: material retirement and the header check. A served qid's
    // files are gone afterwards (renamed to .used, then deleted), so a
    // restarted server pair with the same qid start rejects at the
    // material check. A file copied to another qid's name is refused (its
    // header names qid 0).
    DealerMaterial(dir, dir, qp1, 0, 0, seed, nullptr);
    {
        bool fine = true;
        bool ok = RunServe(same, 1, UINT64_MAX,
            [&](UserSide &u) { fine &= Both(u.Ask(16, 0, honest), kReplyOk); });
        for (int b = 0; b < 2; b++) {
            const std::string q = ServerDir(dir, b) + "/q0a0";
            fine &=
                access((q + ".bin").c_str(), F_OK) != 0 && access((q + ".used").c_str(), F_OK) != 0;
        }
        ok &= RunServe(same, 1, UINT64_MAX,
            [&](UserSide &u) { fine &= Both(u.Ask(16, 0, honest), kReplyReject); });
        DealerMaterial(dir, dir, qp1, 0, 0, seed, nullptr);
        for (int b = 0; b < 2; b++) {
            const std::string src = ServerDir(dir, b) + "/q0a0.bin";
            const std::string dst = ServerDir(dir, b) + "/q1a0.bin";
            fine &= rename(src.c_str(), dst.c_str()) == 0;
            MaterialFile mf;
            fine &= !mf.LoadFileFor(dst, 1, 0, b);
            MaterialFile wrong_party;
            fine &= !wrong_party.LoadFileFor(dst, 0, 0, 1 - b);
            unlink(dst.c_str());
        }
        CHECK(ok && fine);
        printf("serve e2e: used material retired (restart rejects), copied file refused -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // Builds the request half of `uid` for server b (share b of p).
    auto HalfOf = [&](uint64_t uid, uint32_t k, const std::vector<uint64_t> &p0,
                      const std::vector<uint64_t> &p1, int b) {
        std::vector<uint8_t> r(kUserRequestBytes, 0);
        memcpy(r.data(), &uid, 8);
        memcpy(r.data() + 8, &k, 4);
        memcpy(r.data() + 12, (b == 0 ? p0 : p1).data(), (size_t)kEmbdim * 8);
        return r;
    };
    auto Shares = [&](const std::vector<uint64_t> &p, std::vector<uint64_t> *p0,
                      std::vector<uint64_t> *p1) {
        p0->resize(kEmbdim);
        p1->resize(kEmbdim);
        for (int t = 0; t < kEmbdim; t++) (*p0)[t] = rng();
        for (int t = 0; t < kEmbdim; t++) (*p1)[t] = p[t] - (*p0)[t];
    };
    // Runs both servers as sessions over n user pairs with the given S1
    // pair timeout until nq requests were handled.
    auto RunSessions = [&](uint32_t nq, int pair_ms, std::vector<std::unique_ptr<PairRun>> conn[2],
                           uint32_t qid_start, const std::function<void()> &drive) {
        PairRun peer;
        std::atomic<bool> ok0{true}, ok1{true};
        auto srv = [&](int party, Transport *peert, std::atomic<bool> &ok) {
            CorpusShares cs(N, kEmbdim, ServerDir(dir, party), 4);
            ServerState state;
            state.next_qid = qid_start;
            ServerSession sess(party, cs, ksh[party].data(), ServerDir(dir, party), 1, nullptr,
                *peert, state, nullptr);
            sess.SetPairTimeoutMs(pair_ms);
            for (auto &c : conn[party]) sess.AddUser(c->t0.get(), false);
            if (sess.Serve(nq) != ServeResult::kServed || state.next_qid != qid_start + nq)
                ok = false;
        };
        std::thread t0(srv, 0, peer.t0.get(), std::ref(ok0));
        std::thread t1(srv, 1, peer.t1.get(), std::ref(ok1));
        drive();
        t0.join();
        t1.join();
        return ok0 && ok1;
    };

    // --- Part 9: a user killed after sending only its S0 half. S0 names
    // it; S1 has no half within its pair timeout (300 ms) and answers
    // unparsable: both reject, qid 0 is consumed on both, and the next
    // user is served with qid 1.
    for (uint32_t qid = 0; qid < 2; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        std::vector<std::unique_ptr<PairRun>> conn[2];
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < 2; i++) conn[b].emplace_back(new PairRun);
        bool ok = RunSessions(2, 300, conn, 0, [&]() {
            std::vector<uint64_t> p0, p1;
            Shares(honest, &p0, &p1);
            const std::vector<uint8_t> a0 = HalfOf(21, 16, p0, p1, 0);
            conn[0][0]->t1->Send(kPhUser, a0.data(), a0.size());
            usleep(50000);
            conn[0][0]->t1.reset();  // the user dies
            conn[1][0]->t1.reset();
            UserSide ub{{conn[0][1]->t1.get(), conn[1][1]->t1.get()}, &rng};
            fine &= Both(ub.Ask(16, 22, honest), kReplyOk);
            fine &= ub.last_qid[0] == 1 && ub.last_qid[1] == 1;
        });
        CHECK(ok && fine);
        printf(
            "serve e2e: user killed after its S0 half: S1 times out, both reject qid 0, next "
            "user served with qid 1 -> %s\n",
            ok && fine ? "ok" : "FAIL");
    }

    // --- Part 10: one-sided close with a pending half. User 31 sends its
    // S1 half and its S1 connection fails; S1 keeps one unparsable half for
    // user 31 in its place. S0 then gets the S0 half and names user 31; S1
    // pairs it with the unparsable half at once (no timeout wait, here
    // 5 s): both reject (qid 0) and close user 31. On new connections user
    // 31 is served with qid 1, its queues on both servers in step.
    for (uint32_t qid = 0; qid < 2; qid++) DealerMaterial(dir, dir, qp1, qid, 0, seed, nullptr);
    {
        bool fine = true;
        std::vector<std::unique_ptr<PairRun>> conn[2];
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < 2; i++) conn[b].emplace_back(new PairRun);
        int64_t reject_ms = -1;
        bool ok = RunSessions(2, 5000, conn, 0, [&]() {
            std::vector<uint64_t> p0, p1;
            Shares(honest, &p0, &p1);
            const std::vector<uint8_t> h1 = HalfOf(31, 16, p0, p1, 1);
            conn[1][0]->t1->Send(kPhUser, h1.data(), h1.size());
            usleep(100000);
            conn[1][0]->t1.reset();  // S1 link of user 31 fails
            usleep(100000);
            const int64_t t0 = NowNs();
            const std::vector<uint8_t> h0 = HalfOf(31, 16, p0, p1, 0);
            conn[0][0]->t1->Send(kPhUser, h0.data(), h0.size());
            uint8_t hdr[kReplyHeaderBytes];
            conn[0][0]->t1->Recv(kPhUser, hdr, sizeof(hdr));
            reject_ms = (NowNs() - t0) / 1000000;
            uint32_t q = 9;
            memcpy(&q, hdr + 1, 4);
            fine &= hdr[0] == kReplyReject && q == 0;
            uint8_t x[8];
            size_t xl = 0;
            fine &= conn[0][0]->t1->RecvEither(kPhUser, x, 8, kPhPir, x, 8, &xl) ==
                Transport::kRecvClosed;
            UserSide u{{conn[0][1]->t1.get(), conn[1][1]->t1.get()}, &rng};
            fine &= Both(u.Ask(16, 31, honest), kReplyOk);
            fine &= u.last_qid[0] == 1 && u.last_qid[1] == 1;
        });
        fine &= reject_ms >= 0 && reject_ms < 2000;
        CHECK(ok && fine);
        printf(
            "serve e2e: one-sided close with a pending half paired as unparsable (%lld ms), "
            "both reject and close, user served again in step -> %s\n",
            (long long)reject_ms, ok && fine ? "ok" : "FAIL");
    }

    // --- Part 11: the qid mark. A session with a mark file raises it
    // durably above every qid it sends a frame for; a new state loads it.
    // A material directory where the attempt file can be neither renamed
    // nor deleted ends the session before any opening.
    {
        bool fine = true;
        const std::string mark = dir + "/qid_mark_test";
        unlink(mark.c_str());
        ServerState st;
        st.mark_path = mark;
        uint32_t m = 7;
        fine &= LoadQidMark(mark, &m) && m == 0;  // missing file reads as 0
        fine &= st.ReserveQid(0) && st.mark == kQidReserveBlock;
        fine &= st.ReserveQid(5) && st.mark == kQidReserveBlock;  // inside the block
        fine &= LoadQidMark(mark, &m) && m == kQidReserveBlock;
        fine &= st.ReserveQid(kQidReserveBlock) && st.mark == 2 * kQidReserveBlock;
        fine &= LoadQidMark(mark, &m) && m == 2 * kQidReserveBlock;
        fine &= access((mark + ".tmp").c_str(), F_OK) != 0;
        {
            FILE *f = fopen(mark.c_str(), "w");
            fputs("garbage\n", f);
            fclose(f);
        }
        fine &= !LoadQidMark(mark, &m);
        unlink(mark.c_str());
        CHECK(fine);
        printf(
            "qid mark: missing = 0, reserve in blocks of %u, durable reload, malformed refused "
            "-> %s\n",
            kQidReserveBlock, fine ? "ok" : "FAIL");
    }
    if (geteuid() != 0) {
        // Material in read-only directories: the frames are exchanged (the
        // .bin files are readable), the retirement fails, both sessions
        // stop with kFatal before the attempt runs, and the files stay.
        DealerMaterial(dir, dir, qp1, 0, 0, seed, nullptr);
        for (int b = 0; b < 2; b++) chmod(ServerDir(dir, b).c_str(), 0555);
        PairRun peer, u0, u1;
        ServeResult rc[2] = {ServeResult::kServed, ServeResult::kServed};
        auto srv = [&](int party, Transport *user, Transport *peert) {
            CorpusShares cs(N, kEmbdim, ServerDir(dir, party), 4);
            ServerState state;
            ServerSession sess(party, cs, ksh[party].data(), ServerDir(dir, party), 1, nullptr,
                *peert, state, nullptr);
            sess.AddUser(user, false);
            rc[party] = sess.Serve(1);
            shutdown(user->fd(), SHUT_RDWR);
        };
        std::thread t0(srv, 0, u0.t0.get(), peer.t0.get());
        std::thread t1(srv, 1, u1.t0.get(), peer.t1.get());
        std::vector<uint64_t> p0, p1;
        Shares(honest, &p0, &p1);
        const std::vector<uint8_t> r0 = HalfOf(0, 16, p0, p1, 0), r1 = HalfOf(0, 16, p0, p1, 1);
        u0.t1->Send(kPhUser, r0.data(), r0.size());
        u1.t1->Send(kPhUser, r1.data(), r1.size());
        t0.join();
        t1.join();
        bool fine = rc[0] == ServeResult::kFatal && rc[1] == ServeResult::kFatal;
        for (int b = 0; b < 2; b++) {
            fine &= access((ServerDir(dir, b) + "/q0a0.bin").c_str(), F_OK) == 0;
            chmod(ServerDir(dir, b).c_str(), 0755);
            unlink((ServerDir(dir, b) + "/q0a0.bin").c_str());
        }
        CHECK(fine);
        printf("material that cannot be retired: both servers stop before any opening -> %s\n",
            fine ? "ok" : "FAIL");
    }
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
}

// ---- Owner import and key-release tests. ----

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
    const uint64_t *X2 = MapFile(OwnerPrivateDir(dir) + "/X.bin", (size_t)N * kEmbdim * 8);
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
            ReadFileBytes(OwnerPrivateDir(dir) + "/owner_map.jsonl", (size_t)64 << 20);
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
// threads (each reads the request and answers from the store). shape_ok
// checks the two-server IT-PIR request: both halves carry the qid and
// have zero tail bits, and their bit vectors differ in exactly one bit in
// every non-empty bucket and in none of the empty ones.
struct PirE2e {
    std::vector<JsonlDoc> docs;
    std::vector<uint32_t> unplaced;
    bool refused = false;
    bool ok = false;
    bool shape_ok = false;
};

bool PirRequestShapeOk(const PirLayout &lay, uint32_t qid, const std::vector<uint8_t> &r0,
    const std::vector<uint8_t> &r1) {
    const size_t want = PirRequestBytes(lay), vbits = lay.offsets[lay.B];
    if (r0.size() != want || r1.size() != want) return false;
    uint32_t q0 = 0, q1 = 0;
    memcpy(&q0, r0.data(), 4);
    memcpy(&q1, r1.data(), 4);
    if (q0 != qid || q1 != qid) return false;
    auto bit = [](const std::vector<uint8_t> &r, size_t i) {
        return (r[4 + i / 8] >> (i % 8)) & 1;
    };
    for (size_t i = vbits; i < (want - 4) * 8; i++)
        if (bit(r0, i) || bit(r1, i)) return false;
    for (uint32_t b = 0; b < lay.B; b++) {
        uint32_t diff = 0;
        for (uint32_t s = lay.offsets[b]; s < lay.offsets[b + 1]; s++)
            diff += bit(r0, s) != bit(r1, s);
        if (diff != (lay.counts[b] > 0 ? 1u : 0u)) return false;
    }
    return true;
}

PirE2e PirRoundTrip(const std::string &dir, uint32_t N, uint32_t L, const uint8_t salt[16],
    uint32_t qid, const std::vector<PirRow> &rows) {
    PirE2e out;
    PairRun u0, u1;
    std::vector<uint8_t> got[2];
    auto server = [&](int party, Transport *tp) {
        PirService svc(party, ServerDir(dir, party), N, L, salt);
        const PirLayout &lay = svc.LayoutFor((uint32_t)rows.size());
        std::vector<uint8_t> buf(PirRequestBytes(lay));
        tp->Recv(kPhPir, buf.data(), buf.size());
        got[party] = buf;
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
    const PirLayout lay = PirLayout::Build(N, PirBucketsFor((uint32_t)rows.size()), salt);
    out.shape_ok = PirRequestShapeOk(lay, qid, got[0], got[1]);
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
        // At N = 2^14 the server splits every bucket of more than 100
        // slots into segments (an uneven last one included).
        g_pir_answer_seg = N == (1u << 14) ? 100 : 2048;
        for (uint32_t k : {1u, 16u, 17u, 256u, 257u, kmax}) {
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
            if (e.refused || e.unplaced.size() != 0 || e.docs.size() != k || !e.shape_ok) {
                printf("pir fetch N=%u k=%u: refused=%d unplaced=%zu docs=%zu/%u shape=%d\n", N, k,
                    (int)e.refused, e.unplaced.size(), e.docs.size(), k, (int)e.shape_ok);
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
        g_pir_answer_seg = 2048;
        printf("pir fetch N=%u: all k classes checked\n", N);
        std::string cmd = "rm -rf " + dir;
        if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
    }
    CHECK(bad == 0);
    printf("pir fetch (N=2^14,2^16; k=1,16,17,256,257,kmax): %d failures -> %s\n", bad,
        bad == 0 ? "ok" : "FAIL");
}

// Large k (k > 1024, up to N/4) end to end at N = 2^14: two large-k rows
// loaded from a profile file (the compiled large-k rows start at N = 2^20,
// whose corpus is too big for the unit suite), one P1-P2-F and one
// P1-P2-P2 shape, caps from proto/profiles/sim.py at the class's kmax.
// Per k: the selected set equals the plaintext top-k, and all k documents
// fetched by PIR with the compiled large-k bucket classes (B = 3226 and
// 6424) decrypt to the corpus documents.
void TestLargeK() {
    const uint32_t N = 1u << 14, L = 256;
    char tmpl[] = "/dev/shm/p2rag-impl-lk-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {43, 43, 43, 43};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    const std::string path = dir + "/largek_profiles.txt";
    {
        FILE *f = fopen(path.c_str(), "w");
        fprintf(f, "16384 1025 2048 0 1 2 256 256 32 4188 897 130 0.003 3 125833 0.0135 14\n");
        fprintf(f, "16384 2049 4096 0 1 1 256 256 256 6955 1532 299 0.003 3 174549 0.013 16\n");
        fclose(f);
    }
    LoadProfileFile(path.c_str());
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = SelProfiles()[i];
        CHECK(MaterialCounts::For(QueryParams::FromProfile(e.N, e.kmin)).selection_keys() ==
            e.prov_keys);
    }
    E2eCtx ctx;
    ctx.setup_dir = dir;
    ctx.meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(ctx.meta);
    int bad = 0;
    uint32_t qid = 700;
    for (uint32_t k : {1025u, 2048u, 2049u, 4096u}) {
        // k = 2049 and 4096 decrypt on the OpenMP threads.
        g_pir_parallel_decode_min = k > 2048 ? 2049 : 8192;
        QueryParams qp = QueryParams::FromProfile(N, k);
        uint8_t qseed[16];
        PrfStream(seed).Bytes((uint64_t)(N + k) * 16, 16, qseed);
        std::vector<uint64_t> pl0, pl1;
        int restarts = 0;
        bool r = RunE2e(
            ctx, N, k, {qp, qp, qp, qp}, qid, qseed, &restarts, nullptr, nullptr, &pl0, &pl1);
        if (!r) {
            printf("large k N=%u k=%u: e2e query failed\n", N, k);
            bad++;
            qid++;
            continue;
        }
        std::vector<PirRow> rows;
        for (const ReleasedRow &rr : ReleasedRows(pl0, pl1, k, N))
            rows.push_back({rr.j, rr.k_lo, rr.k_hi, rr.w});
        PirE2e e = PirRoundTrip(dir, N, L, ctx.meta.pir_salt, qid, rows);
        int dbad = 0;
        if (e.refused || e.unplaced.size() != 0 || e.docs.size() != k || !e.shape_ok) dbad = (int)k;
        else
            for (uint32_t i = 0; i < k; i++)
                dbad += e.docs[i].text != SyntheticTextOf(seed, rows[i].j, L);
        bad += dbad;
        printf(
            "large k N=%u k=%u (B=%u, %s): top-k exact, %u docs fetched, %d bad, restarts %d: "
            "%s\n",
            N, k, PirBucketsFor(k), k <= 2048 ? "P1-P2-F" : "P1-P2-P2", (unsigned)e.docs.size(),
            dbad, restarts, dbad == 0 ? "ok" : "FAIL");
        qid++;
    }
    g_pir_parallel_decode_min = 8192;
    ResetProfileFile();
    std::string cmd = "rm -rf " + dir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup failed\n");
    CHECK(bad == 0);
    printf("large k (N=2^14; k=1025,2048,2049,4096): %d failures -> %s\n", bad,
        bad == 0 ? "ok" : "FAIL");
}

// Forced cuckoo failure: duplicate indices make the exact matching leave
// the duplicates unplaced (their candidate buckets collide); the request
// still has the same shape and the user reports the local error.
// Empty and unused buckets: a small corpus in a large class (3N < B)
// leaves most buckets empty (no request bits, a zero answer block) and
// most non-empty buckets unused (a uniform dummy position); every fetched
// document still decrypts and the request has the IT-PIR shape.
void TestPirEmptyBuckets() {
    const uint32_t N = 64, L = 256, k = 17;
    char tmpl[] = "/dev/shm/p2rag-impl-pire-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {53, 53, 53, 53};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    const SetupMeta meta = LoadPublicMeta(PublicMetaPath(dir));
    EnsureDcfInit(meta);
    const PirLayout lay = PirLayout::Build(N, PirBucketsFor(k), meta.pir_salt);
    uint32_t empty = 0;
    for (uint32_t b = 0; b < lay.B; b++) empty += lay.counts[b] == 0;
    const bool size_ok = PirRequestBytes(lay) == 4 + ((size_t)3 * N + 7) / 8;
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
        if (!e.ok || e.refused || !e.unplaced.empty() || e.docs.size() != k || !e.shape_ok) {
            fails++;
            continue;
        }
        for (uint32_t i = 0; i < k; i++)
            if (e.docs[i].text != SyntheticTextOf(seed, rows[i].j, L)) fails++;
    }
    const bool ok = empty > lay.B / 2 && size_ok && fails == 0;
    CHECK(ok);
    printf("pir empty buckets (N=%u, B=%u, %u empty): %d failures -> %s\n", N, lay.B, empty, fails,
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

// The placer (stamps, free candidate first) leaves exactly the indices
// unplaced that Kuhn's plain depth-first search with the visited array
// cleared before every search leaves unplaced (the reference below), and
// its matching is valid: every placed index sits in one of its candidate
// buckets, in exactly one bucket. Random candidate graphs at the bucket
// ratios of the profile classes and on a tight one (B = k) where many
// indices stay unplaced.
bool RefAugment(uint32_t idx, const std::vector<uint32_t> &cand, std::vector<uint8_t> &vis,
    std::vector<int32_t> &match) {
    for (uint32_t t = 0; t < 3; t++) {
        const uint32_t b = cand[(size_t)idx * 3 + t];
        if (vis[b]) continue;
        vis[b] = 1;
        if (match[b] < 0 || RefAugment((uint32_t)match[b], cand, vis, match)) {
            match[b] = (int32_t)idx;
            return true;
        }
    }
    return false;
}

void TestPirPlaceLinear() {
    std::mt19937_64 rng(77);
    int diffs = 0, cases = 0;
    for (uint32_t k : {16u, 256u, 1024u, 5000u})
        for (uint32_t B : {k, PirBucketsFor(std::min(k, 1024u)) * (k > 1024 ? 5 : 1)})
            for (int rep = 0; rep < 5; rep++) {
                std::vector<uint32_t> idx(k), cand((size_t)k * 3);
                for (uint32_t i = 0; i < k; i++) {
                    idx[i] = i;
                    uint32_t c[3];
                    PirBucketsOf(rng(), B, (const uint8_t *)"place-linear-sal", c);
                    memcpy(&cand[(size_t)i * 3], c, 12);
                }
                std::vector<int32_t> m_new, m_ref(B, -1);
                std::vector<uint32_t> un_new = PirPlace(idx, cand, B, &m_new), un_ref;
                std::vector<uint8_t> vis(B);
                for (uint32_t i = 0; i < k; i++) {
                    std::fill(vis.begin(), vis.end(), 0);
                    if (!RefAugment(i, cand, vis, m_ref)) un_ref.push_back(i);
                }
                std::vector<int> seen(k, 0);
                bool valid = true;
                for (uint32_t b = 0; b < B; b++) {
                    const int32_t i = m_new[b];
                    if (i < 0) continue;
                    seen[i]++;
                    valid &= cand[(size_t)i * 3] == b || cand[(size_t)i * 3 + 1] == b ||
                        cand[(size_t)i * 3 + 2] == b;
                }
                for (uint32_t i = 0; i < k; i++) valid &= seen[i] <= 1;
                size_t placed = 0;
                for (int c : seen) placed += c;
                valid &= placed + un_new.size() == k;
                diffs += !valid || un_new != un_ref;
                cases++;
            }
    CHECK(diffs == 0);
    printf("pir placement vs plain Kuhn (%d graphs): %d differ -> %s\n", cases, diffs,
        diffs == 0 ? "ok" : "FAIL");
}

// Malformed lengths at the answer path: a request one byte short or one
// byte long is refused with status 1 and no blocks; the exact length is
// answered with status 0 and B blocks.
void TestPirMalformed() {
    const uint32_t N = 1024, L = 256, k = 16;
    char tmpl[] = "/dev/shm/p2rag-impl-pirm-XXXXXX";
    std::string dir = mkdtemp(tmpl);
    uint8_t seed[16] = {59, 59, 59, 59};
    DealerSetup(dir, N, kEmbdim, 0, L, seed);
    const SetupMeta meta = LoadPublicMeta(PublicMetaPath(dir));
    PirService svc(0, ServerDir(dir, 0), N, L, meta.pir_salt);
    const PirLayout &lay = svc.LayoutFor(k);
    const size_t want = PirRequestBytes(lay);
    int fails = 0;
    for (size_t len : {want - 1, want + 1, want}) {
        PairRun u;
        std::vector<uint8_t> req(len, 0x5a);
        uint8_t st = 9;
        std::vector<uint8_t> blk((size_t)lay.B * (L + 16));
        std::thread rd([&]() {
            u.t1->Recv(kPhPir, &st, 1);
            if (st == 0) u.t1->Recv(kPhPir, blk.data(), blk.size());
        });
        int64_t ns = 0, bytes = 0;
        const bool r = svc.AnswerFrom(req.data(), req.size(), k, *u.t0, &ns, &bytes);
        rd.join();
        const bool good = len == want ? r && st == 0 : !r && st == 1;
        fails += !good;
    }
    CHECK(fails == 0);
    printf("pir malformed length (want %zu bytes, tried -1/+1/exact): %d failures -> %s\n", want,
        fails, fails == 0 ? "ok" : "FAIL");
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
    for (uint32_t qid = 0; qid < 8; qid++)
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
    FILE *stats0 = tmpfile();
    std::atomic<bool> ok0{true}, ok1{true};
    auto srv = [&](int party, Transport *user, Transport *peert, std::atomic<bool> &ok) {
        CorpusShares s(N, kEmbdim, ServerDir(dir, party), 4);
        PirService pir(party, ServerDir(dir, party), N, L, ctx.meta.pir_salt);
        ServerState state;
        state.budget = 52;
        if (ServeConnection(party, s, ksh[party].data(), ServerDir(dir, party), 8, 3, &pir, *user,
                *peert, state, party == 0 ? stats0 : nullptr) != ServeResult::kServed)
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
    // A well-formed batch for qid: random bit vectors of the right length.
    auto SendBatch = [&](uint32_t qid) {
        const PirLayout lay = PirLayout::Build(N, B, ctx.meta.pir_salt);
        std::vector<uint8_t> req(PirRequestBytes(lay));
        PrfStream((const uint8_t *)"pir-refusal-key0").Bytes(0, req.size(), req.data());
        memcpy(req.data(), &qid, 4);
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
    // qid 5: k = 4 fits (c_0 = 52). A batch of the wrong size is refused
    // with the status byte (the servers keep running and the connection
    // stays in sync); it was the query's one batch, so the well-formed
    // batch after it is refused too.
    SendReq(honest, 4);
    if (ReadStatus() != std::make_pair(kReplyOk, kReplyOk)) failures++;
    ReadPayload(4);
    {
        std::vector<uint8_t> bad(100, 0);
        const uint32_t q5 = 5;
        memcpy(bad.data(), &q5, 4);
        u0.t1->Send(kPhPir, bad.data(), bad.size());
        u1.t1->Send(kPhPir, bad.data(), bad.size());
    }
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    SendBatch(5);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    // qid 6: a request naming user 9 on the connection bound to user 0 is
    // ill-formed: both reject, and a batch for it or for the older qid 5
    // is refused.
    SendReq(honest, 16, 9);
    if (ReadStatus() != std::make_pair(kReplyReject, kReplyReject)) failures++;
    SendBatch(6);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    SendBatch(5);
    if (BatchStatus() != std::make_pair((uint8_t)1, (uint8_t)1)) failures++;
    // qid 7: the last request (the session serves 8). User 0's budget is
    // spent (c_0 = 52): k = 1 is rejected at the public checks. The servers
    // stop after it, so every batch above had to come before it.
    SendReq(honest, 1);
    if (ReadStatus() != std::make_pair(kReplyReject, kReplyReject)) failures++;
    t0.join();
    t1.join();
    g_test_params_hook = nullptr;
    // Per-query counters in a long session: every accepted query's
    // dot-product bytes are the same (m + 1 words each way), not a running
    // total of the session.
    {
        rewind(stats0);
        char line[1 << 14];
        std::vector<long long> dot;
        while (fgets(line, sizeof(line), stats0) != nullptr) {
            const char *b = strstr(line, "\"bytes_dot\":");
            const char *e = strstr(line, "\"e2e_ns\":");
            if (b != nullptr && e != nullptr && atoll(e + 9) > 0 &&
                strstr(line, "\"restarts\":0,") != nullptr &&
                strstr(line, "\"failed\":0,") != nullptr)
                dot.push_back(atoll(b + 12));
        }
        fclose(stats0);
        bool same = dot.size() >= 3;
        for (long long d : dot) same &= d == dot[0] && d > 0;
        if (!same) failures++;
        printf("per-query peer counters over %zu queries of one session: %s\n", dot.size(),
            same ? "ok" : "FAIL");
    }
    CHECK(ok0 && ok1);
    CHECK(failures == 0);
    printf(
        "pir refusal rules (second batch, after reject, after restart failure, wrong size, older "
        "qid), restart charged to the budget, user id bound, reply qids: %d failures -> %s\n",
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
                        MapFile(OwnerPrivateDir(sdir_env) + "/X.bin", (size_t)N * kEmbdim * 8);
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
            TestTransportShim();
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
            TestProfileFile();
            TestValidityGate();
            TestPlaintextAttack();
            TestServeE2E();
            TestSyntheticStore();
            TestOwnerImport();
        }
        TestPirFetch();
        TestLargeK();
        TestPirForcedFailure();
        TestPirEmptyBuckets();
        TestPirPlaceLinear();
        TestPirMalformed();
        TestPirRefusal();
    }
    TestRestartHarness();
    TestTieExhaustive();
    printf("%s: %d failures\n", g_failures == 0 ? "ALL OK" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
