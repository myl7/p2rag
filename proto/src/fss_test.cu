// Checks the compact DCF key layout added to the vendored fss
// (proto/vendor/fss): EvalCompact() on the packed key must equal Eval() on
// the full key bit for bit, across the widths the query path uses (43..57
// = 34 + b for b = 9..23, plus a small domain for exhaustive checks),
// groups and PRGs, and Uint<uint32_t> shares must reconstruct
// beta * 1{x < alpha}.
#include <fss/dcf.cuh>
#include <fss/group/bytes.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/aes128_mmo_raw.cuh>
#include <fss/prg/chacha.cuh>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

static long g_fail = 0;

template <int kBits, class Group, class Prg>
void Run(fss::Dcf<kBits, Group, Prg, uint64_t> &dcf, const char *name, int iters, uint64_t seed) {
    using Dcf = fss::Dcf<kBits, Group, Prg, uint64_t>;
    constexpr bool kRecon = std::is_same_v<Group, fss::group::Uint<uint32_t>>;
    const uint64_t mask = (1ull << kBits) - 1;
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> p0(Dcf::kCompactKeyBytes + 1), p1(Dcf::kCompactKeyBytes + 1);
    long diff = 0, recon_fail = 0, total = 0;
    for (int it = 0; it < iters; ++it) {
        uint64_t alpha = rng() & mask;
        int4 seeds[2];
        for (auto &s : seeds) s = {(int)rng(), (int)rng(), (int)rng(), (int)rng()};
        int4 b = {(int)rng(), (int)rng(), (int)rng(), (int)rng()};
        if (kRecon) b = {(int)rng(), 0, 0, 0};
        typename Dcf::Key k0, k1;
        dcf.Gen(k0, k1, cuda::std::span<const int4, 2>(seeds, 2), alpha, b);
        // Pack at an odd offset to exercise unaligned reads.
        Dcf::PackKey(k0, p0.data() + 1);
        Dcf::PackKey(k1, p1.data() + 1);
        uint64_t xs[5] = {0, (alpha - 1) & mask, alpha, (alpha + 1) & mask, rng() & mask};
        for (uint64_t x : xs) {
            int4 f0 = dcf.Eval(false, k0, x), c0 = dcf.EvalCompact(false, p0.data() + 1, x);
            int4 f1 = dcf.Eval(true, k1, x), c1 = dcf.EvalCompact(true, p1.data() + 1, x);
            ++total;
            if (memcmp(&f0, &c0, 16) != 0 || memcmp(&f1, &c1, 16) != 0) ++diff;
            if (kRecon) {
                uint32_t out = (uint32_t)c0.x + (uint32_t)c1.x;
                uint32_t want = x < alpha ? (uint32_t)b.x : 0u;
                if (out != want) ++recon_fail;
            }
        }
    }
    printf("%-22s bits=%2d compact=%5zu B full=%5d B  compact!=full %ld/%ld  recon_fail %ld\n",
        name, kBits, Dcf::kCompactKeyBytes, 32 * (kBits + 1) + 16, diff, total, recon_fail);
    g_fail += diff + recon_fail;
}

int main() {
    uint8_t keys[4][16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 16; ++j) keys[i][j] = (uint8_t)(17 * i + j + 1);
    using Aes = fss::prg::Aes128MmoRaw<4>;
    using Cha = fss::prg::ChaCha<4>;
    using U32 = fss::group::Uint<uint32_t>;
    using U64 = fss::group::Uint<uint64_t>;
    using U127 = fss::group::Uint<__uint128_t, static_cast<__uint128_t>(1) << 127>;
    using Bytes = fss::group::Bytes;

    fss::Dcf<8, U32, Aes, uint64_t> a8{Aes(keys)};
    fss::Dcf<43, U32, Aes, uint64_t> a43{Aes(keys)};
    fss::Dcf<50, U32, Aes, uint64_t> a50{Aes(keys)};
    fss::Dcf<54, U32, Aes, uint64_t> a54{Aes(keys)};
    fss::Dcf<57, U32, Aes, uint64_t> a57{Aes(keys)};
    fss::Dcf<43, U64, Aes, uint64_t> a43u64{Aes(keys)};
    fss::Dcf<43, U127, Aes, uint64_t> a43u127{Aes(keys)};
    fss::Dcf<43, Bytes, Aes, uint64_t> a43bytes{Aes(keys)};
    fss::Dcf<54, U32, Cha, uint64_t> c54{Cha(0x12345678, 0x9abcdef0)};

    Run(a8, "AES-raw U32", 20000, 1);
    Run(a43, "AES-raw U32", 20000, 2);
    Run(a50, "AES-raw U32", 20000, 3);
    Run(a54, "AES-raw U32", 20000, 4);
    Run(a57, "AES-raw U32", 20000, 5);
    Run(a43u64, "AES-raw U64", 20000, 6);
    Run(a43u127, "AES-raw U127", 20000, 7);
    Run(a43bytes, "AES-raw Bytes", 20000, 8);
    Run(c54, "ChaCha4 U32", 20000, 9);
    printf(g_fail ? "FAIL: %ld\n" : "ALL OK\n", g_fail);
    return g_fail ? 1 : 0;
}
