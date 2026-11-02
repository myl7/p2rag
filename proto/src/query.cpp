// The server side of one query.
//
// Masking model: the raw composite-key shares live at their shuffled
// positions and are never modified. Level 1 opens z_i = w_i + r_i over the
// position masks; every later level compacts C into fresh slots with fresh
// masks in one exchange (slot order equals position order), so each dealer
// key's rho involves exactly the two provisioned slot masks of its pair.
// Payload shares stay at their shuffled positions.
//
// The validity gate sits at a fixed point: v = ||p||^2 + r opens with the
// shuffle messages, e (the share sum of the validity indicators) opens
// with the level-1 slot (z) opening, and both servers decide immediately
// after it, before any selection work. A rejected query never reaches a
// selection branch, so its reject time is corpus-independent.

#include <omp.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <openssl/evp.h>

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "query.h"

namespace p2rag {

bool g_query_debug = false;
void (*g_test_params_hook)(uint32_t qid, QueryParams *qp) = nullptr;
void QueryDebugCheck(bool ok, const char *what) {
    if (!g_query_debug || ok) return;
    fprintf(stderr, "[query consistency VIOLATED] %s\n", what);
    abort();
}

namespace {

constexpr size_t kElemWords = 4;

inline uint64_t DomMask(int in_bits) {
    return in_bits >= 63 ? ~0ull : ((1ull << (in_bits + 1)) - 1);
}
inline uint64_t LowMask(int in_bits) {
    return in_bits >= 64 ? ~0ull : ((1ull << in_bits) - 1);
}

// Evaluates n comparison gadgets over the (in_bits+1)-bit domain. Entry e
// uses xhat[e] and the key at pool + keyidx[e] * KeyEntryBytes (identity
// indexing if keyidx == nullptr). cshare[e] receives this party's share of
// c = 1{w_first >= w_second}; with the composite key all values are
// distinct, so this is exactly "first ranks above second".
void EvalPairs(int party, int in_bits, size_t n, const uint64_t *xhat, const uint8_t *pool,
    const uint32_t *keyidx, uint32_t *cshare) {
    if (n == 0) return;
    const uint64_t dom = DomMask(in_bits), low = LowMask(in_bits);
    const size_t ke = KeyEntryBytes(in_bits);
    const size_t kb = DcfKeyBytesW(in_bits);
#pragma omp parallel for schedule(static)
    for (int64_t e = 0; e < (int64_t)n; e++) {
        size_t ki = keyidx ? keyidx[e] : (size_t)e;
        const uint8_t *kentry = pool + ki * ke;
        uint64_t xh = xhat[e] & dom;
        uint32_t xhH = (uint32_t)(xh >> in_bits);
        uint64_t xhL = xh & low;
        uint32_t rhoH;
        memcpy(&rhoH, kentry + kb, 4);
        // [g] = [rho_H] + Eval(x_hat_L); MSB = x_hat_H + (1-2 x_hat_H) g;
        // c = 1 - MSB.
        uint32_t ev = DcfEvalW(in_bits, party, kentry, xhL);
        uint32_t g = rhoH + ev;
        uint32_t msb = xhH ? (0u - g) : g;
        if (party == 0) msb += xhH;
        cshare[e] = (party == 0 ? 1u : 0u) - msb;
    }
}

void TraceLine(const std::string &s) {
    fwrite(s.data(), 1, s.size(), stderr);
}
std::string JoinPos(const std::vector<uint32_t> &v, size_t cap = 24) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < cap; i++) s += " " + std::to_string(v[i]);
    if (v.size() > cap) s += " ...(" + std::to_string(v.size()) + ")";
    return s;
}

// Candidate vectors must stay sorted by shuffled position (slot order =
// position order; keeps traces readable and later levels well defined).
void AssertSortedPos(const std::vector<uint32_t> &v, const char *what) {
    if (!g_query_debug) return;
    for (size_t i = 1; i < v.size(); i++) QueryDebugCheck(v[i - 1] < v[i], what);
}

void OpenU32(Transport &peer, int phase, const uint32_t *mine, uint32_t *open, size_t n) {
    std::vector<uint32_t> other(n);
    peer.Exchange(phase, mine, n * 4, other.data(), n * 4);
    for (size_t i = 0; i < n; i++) open[i] = mine[i] + other[i];
}

void OpenU64(Transport &peer, int phase, const uint64_t *mine, uint64_t *open, size_t n) {
    std::vector<uint64_t> other(n);
    peer.Exchange(phase, mine, n * 8, other.data(), n * 8);
    for (size_t i = 0; i < n; i++) open[i] = mine[i] + other[i];
}

// Rank-share aggregation over pairs (a, b), a < b, of a slot universe of
// size M with shares carr[PairIdx(a,b,M)]: rank_x = 1 + #above(x).
void AccumRanks(int party, uint32_t M, const uint32_t *carr, uint32_t *rshare) {
    for (uint32_t x = 0; x < M; x++) rshare[x] = party == 0 ? 1u : 0u;
#pragma omp parallel for schedule(static)
    for (int64_t a = 0; a < (int64_t)M; a++) {
        uint32_t acc = 0;
        for (uint32_t b = a + 1; b < M; b++) acc += (party == 0 ? 1u : 0u) - carr[PairIdx(a, b, M)];
        rshare[a] += acc;
    }
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < (int64_t)M; b++) {
        uint32_t acc = 0;
        for (uint32_t a = 0; a < b; a++) acc += carr[PairIdx(a, b, M)];
        rshare[b] += acc;
    }
}

// Smallest sample rank t >= 1 with P(Bin(kk - 1, m / n) >= t) <= eps,
// capped at m (public function of the profile constants, kk and n). It
// mirrors the simulator's onesided_t: one pass over the partial sums of
// the binomial pmf, so the tail for t is 1 minus the sum of the first t
// terms of the recurrence term_{i+1} = term_i (n - i) / (i + 1) p / q.
// When q^(kk - 1) would underflow (an expected sample count above about
// 700, only at large k), the terms run in the log domain; the plain path
// is unchanged.
uint32_t OneSidedT(uint32_t kk, uint32_t m, uint32_t n, double eps) {
    const double p = (double)m / n;
    const int64_t nn = (int64_t)kk - 1;
    if (nn <= 0) return 1;
    const double q = 1.0 - p;
    const bool logp = (double)nn * std::log(q) < -700.0;
    double term = 0, lt = 0;
    if (logp) lt = (double)nn * std::log(q);
    else term = std::pow(q, (double)nn);
    double s = 0.0;
    int64_t i = 0;
    for (uint32_t t = 1;; t++) {
        for (; i < std::min<int64_t>(t, nn + 1); i++) {
            if (logp) {
                s += std::exp(lt);
                lt = nn - i > 0 ? lt + std::log((double)(nn - i) / (i + 1) * p / q) : -INFINITY;
            } else {
                s += term;
                term *= (double)(nn - i) / (i + 1) * p / q;
            }
        }
        if (!(std::max(0.0, 1.0 - s) > eps && t < m)) return t;
    }
}

// P2 bracket ranks th (high pivot) and tl (low pivot); public and
// deterministic.
void P2Bracket(uint32_t kk, uint32_t m, uint32_t n, double z, uint32_t *th, uint32_t *tl) {
    double lam = (double)kk * m / n;
    double d = z * std::sqrt(std::max(lam * (1.0 - (double)kk / n), 1.0));
    int64_t thi = std::max<int64_t>(1, (int64_t)std::floor(lam - d));
    int64_t tli = std::min<int64_t>(m, std::max<int64_t>(thi + 1, (int64_t)std::ceil(lam + d)));
    *th = (uint32_t)thi;
    *tl = (uint32_t)tli;
}

}  // namespace

void ShuffleSend(Transport &peer, int phase, std::vector<uint64_t> &W, const uint64_t *A,
    const uint64_t *R, uint32_t N, uint64_t trail) {
    const size_t V4 = kElemWords * (size_t)N;
    std::vector<uint64_t> msg(V4 + 1);
    for (size_t i = 0; i < V4; i++) msg[i] = W[i] + A[i];
    msg[V4] = trail;
    peer.Send(phase, msg.data(), (V4 + 1) * 8);
    for (size_t i = 0; i < V4; i++) W[i] = 0 - R[i];
}

void ShuffleRecv(Transport &peer, int phase, std::vector<uint64_t> &W, const uint64_t *Bv,
    const uint32_t *pi, uint32_t N, uint64_t *trail) {
    const size_t V4 = kElemWords * (size_t)N;
    std::vector<uint64_t> msg(V4 + 1), out(V4);
    peer.Recv(phase, msg.data(), (V4 + 1) * 8);
    *trail = msg[V4];
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)N; i++) {
        uint32_t src = pi[i];
        for (size_t w = 0; w < kElemWords; w++)
            out[kElemWords * (size_t)i + w] = W[kElemWords * (size_t)src + w] +
                msg[kElemWords * (size_t)src + w] - Bv[kElemWords * (size_t)i + w];
    }
    W.swap(out);
}

void CompactOpen(Transport &peer, int phase, const uint64_t *raw, const uint32_t *positions,
    const uint64_t *masks, uint32_t n, int in_bits, uint64_t *open) {
    const uint64_t dom = DomMask(in_bits);
    std::vector<uint64_t> msg(n), other(n);
    for (uint32_t c = 0; c < n; c++)
        msg[c] = (raw[(size_t)positions[c] * kElemWords] + masks[c]) & dom;
    peer.Exchange(phase, msg.data(), (size_t)n * 8, other.data(), (size_t)n * 8);
    for (uint32_t c = 0; c < n; c++) open[c] = (msg[c] + other[c]) & dom;
}

void EvalPairsForTest(
    int party, int in_bits, size_t n, const uint64_t *xhat, const uint8_t *keys, uint32_t *out) {
    EvalPairs(party, in_bits, n, xhat, keys, nullptr, out);
}

uint32_t OneSidedTForTest(uint32_t kk, uint32_t m, uint32_t n, double eps) {
    return OneSidedT(kk, m, n, eps);
}

void PublicInputHash(uint32_t qid, uint32_t attempt, uint32_t N, uint32_t k, uint32_t m,
    uint64_t user_request_bytes, uint8_t out[32]) {
    uint8_t in[28];
    memcpy(in + 0, &qid, 4);
    memcpy(in + 4, &attempt, 4);
    memcpy(in + 8, &N, 4);
    memcpy(in + 12, &k, 4);
    memcpy(in + 16, &m, 4);
    memcpy(in + 20, &user_request_bytes, 8);
    unsigned len = 0;
    if (EVP_Digest(in, sizeof(in), out, &len, EVP_sha256(), nullptr) != 1 || len != 32) {
        fprintf(stderr, "public-input hash failed\n");
        exit(1);
    }
}

uint32_t ValidityCoordShare(int party, const uint64_t *x, const MaterialFile &mat) {
    // Keys are interleaved per coordinate as (U_n, L_n), plain 64-bit
    // indicators with beta = 1; ok_n = y_U - y_L + c_n sums to the arc
    // indicator 1{L_n <= x_n < U_n} (with and without wrap-around).
    const size_t kb = DcfKeyBytesW(64);
    const uint8_t *keys = mat.valid_keys();
    const uint32_t *c = mat.valid_c();
    uint32_t sum = 0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
    for (int64_t n = 0; n < kEmbdim; n++) {
        const uint8_t *kU = keys + (size_t)(2 * n) * kb;
        const uint8_t *kL = keys + (size_t)(2 * n + 1) * kb;
        uint32_t yU = DcfEvalW(64, party, kU, x[n]);
        uint32_t yL = DcfEvalW(64, party, kL, x[n]);
        sum += yU - yL + c[n];
    }
    return sum;
}

uint64_t ValidityNormOpenShare(int party, const uint64_t *x, const MaterialFile &mat) {
    // ||p||^2 = sum (x_n + a_n)^2 = sum x_n^2 + 2 sum x_n a_n + s_a, with
    // a = a0 + a1 and s_a = sum a_n^2 shared by the dealer. Party i holds
    // a_i, s_a_i and r_i; party 0 adds the public sum x_n^2. The shares
    // open v = ||p||^2 + r.
    uint64_t acc = 0;
    const uint64_t *a = mat.a_share;
#pragma omp parallel for schedule(static) reduction(+ : acc)
    for (int64_t n = 0; n < kEmbdim; n++) acc += 2 * x[n] * a[n];
    if (party == 0)
        for (int n = 0; n < kEmbdim; n++) acc += x[n] * x[n];
    acc += mat.valid_sa() + mat.valid_r();
    return acc;
}

uint32_t ValidityNormArcShare(int party, uint64_t v, const MaterialFile &mat) {
    // The norm pair is (U = r + T + 1, L = r), the last two keys.
    const size_t kb = DcfKeyBytesW(64);
    const uint8_t *kU = mat.valid_keys() + (size_t)(2 * kEmbdim) * kb;
    const uint8_t *kL = mat.valid_keys() + (size_t)(2 * kEmbdim + 1) * kb;
    uint32_t yU = DcfEvalW(64, party, kU, v);
    uint32_t yL = DcfEvalW(64, party, kL, v);
    return yU - yL + mat.valid_c()[kEmbdim];
}

QueryStatus RunQueryAttempt(int party, const QueryParams &qp, const uint64_t *E, const uint64_t *B,
    const uint64_t *K, const uint64_t *p_share, MaterialFile &mat, Transport &peer, QueryStats *st,
    std::vector<uint32_t> *out_positions, std::vector<uint64_t> *payload_out) {
    // qp (resolved from the request's k) drives the selection; the material
    // must be of qp's profile class (pools do not depend on k).
    QueryDebugCheck(mat.params().N == qp.N && qp.k >= mat.class_kmin() && qp.k <= mat.class_kmax(),
        "material class covers qp");
    QueryDebugCheck(memcmp(mat.params().lvl_m, qp.lvl_m, sizeof(qp.lvl_m)) == 0 &&
            memcmp(mat.params().caps, qp.caps, sizeof(qp.caps)) == 0,
        "material levels match qp");
    const QueryParams &p = qp;
    const uint32_t N = p.N, m = kEmbdim;
    const int in_bits = p.InBits();
    const uint64_t dom = DomMask(in_bits);
    const uint32_t b = (uint32_t)p.IdxBits();
    int64_t t0 = NowNs();

    const bool tr = getenv("P2RAG_TRACE") != nullptr;

    // ---- Phase 1: dot product + public-input agreement. ----
    // Round 1 opens the masked query x = p - a and carries this server's
    // hash of the attempt's public inputs, so a user that made the two
    // servers disagree (on k, say) is caught at the gate below.
    std::vector<uint64_t> qopen(m), v(m), d(N);
    uint8_t pubhash[32], peer_pubhash[32];
    {
        PublicInputHash(mat.qid(), mat.attempt(), N, p.k, m, kUserRequestBytes, pubhash);
        std::vector<uint64_t> msg(m + 4), rmsg(m + 4);
        for (uint32_t t = 0; t < m; t++) msg[t] = p_share[t] - mat.a_share[t];
        memcpy(msg.data() + m, pubhash, 32);
        peer.Exchange(kPhDot, msg.data(), (m + 4) * 8, rmsg.data(), (m + 4) * 8);
        memcpy(peer_pubhash, rmsg.data() + m, 32);
        for (uint32_t t = 0; t < m; t++) qopen[t] = msg[t] + rmsg[t];
    }
    const bool pub_mismatch = memcmp(pubhash, peer_pubhash, 32) != 0;
    st->rounds[kPhDot]++;
    // qopen is now the opened masked query; x = p - a.
    // Validity shares of the coordinates, and this party's share of the
    // norm opening (both computed from x and the validity section).
    const uint32_t ecoord = ValidityCoordShare(party, qopen.data(), mat);
    const uint64_t vshare = ValidityNormOpenShare(party, qopen.data(), mat);
    if (party == 0)
        for (uint32_t t = 0; t < m; t++) v[t] = mat.a_share[t] + qopen[t];
    {
        const uint64_t *vec = party == 0 ? v.data() : mat.a_share;
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < (int64_t)N; j++) {
            const uint64_t *e = E + (size_t)j * m;
            const uint64_t *bb = B + (size_t)j * m;
            uint64_t s1 = 0, s2 = 0;
            for (uint32_t t = 0; t < m; t++) {
                s1 += e[t] * vec[t];
                s2 += bb[t] * qopen[t];
            }
            d[j] = s1 + s2 + mat.ba_share[j];
        }
    }
    if (party == 0)
        for (uint32_t j = 0; j < N; j++) d[j] += (uint64_t)1 << 33;
    st->dot_wall_ns = NowNs() - t0;
    st->dot_wait_ns = peer.Get(kPhDot).wait_ns;
    mat.ConsumeDot();

    // Element words: [composite key w, index, K0, K1]. Both servers lift
    // their u-share by 2^b; S0 appends the public pre-shuffle index j.
    std::vector<uint64_t> W((size_t)N * kElemWords);
    for (uint32_t j = 0; j < N; j++) {
        uint64_t wj = d[j] << b;
        if (party == 0) wj += j;
        W[(size_t)j * kElemWords] = wj;
        W[(size_t)j * kElemWords + 1] = party == 0 ? j : 0;
        W[(size_t)j * kElemWords + 2] = K[(size_t)j * 2];
        W[(size_t)j * kElemWords + 3] = K[(size_t)j * 2 + 1];
    }

    // ---- Phase 2: secret shuffle (two directional steps). ----
    // Each step's message carries the sender's share of the norm opening
    // v = ||p||^2 + r, so both servers hold v after step B without an
    // extra round.
    uint64_t vpeer = 0;
    int64_t ts = NowNs();
    {
        const size_t V4 = kElemWords * (size_t)N;
        const uint64_t *shuf = mat.shuf;
        const uint32_t *pi = mat.shuf_pi;
        // Step A: pi_0 known to S0; S1 sends m = x1 + A1 (and its v share).
        if (party == 1) ShuffleSend(peer, kPhShuffle, W, shuf, shuf + V4, N, vshare);
        else ShuffleRecv(peer, kPhShuffle, W, shuf, pi, N, &vpeer);
        st->rounds[kPhShuffle]++;
        // Step B: pi_1 known to S1; S0 sends m = y0 + A2 (and its v share).
        if (party == 0) ShuffleSend(peer, kPhShuffle, W, shuf + V4, shuf + 2 * V4, N, vshare);
        else ShuffleRecv(peer, kPhShuffle, W, shuf + 2 * V4, pi, N, &vpeer);
        st->rounds[kPhShuffle]++;
    }
    st->shuffle_wall_ns = NowNs() - ts;
    st->shuffle_wait_ns = peer.Get(kPhShuffle).wait_ns;
    mat.ConsumeShuf();

    // Raw composite-key shares by shuffled position (never modified again).
    const uint64_t *raw = W.data();
    auto raw_at = [&](uint32_t pos) { return raw[(size_t)pos * kElemWords]; };

    // ---- Level-1 slot (z) opening, carrying the validity verdict. ----
    // The e share rides on the z opening (the next bidirectional message),
    // and both servers decide immediately after it: the query is valid iff
    // e = m + 1 and the public-input hashes agree. This is a fixed point
    // of the protocol - no selection branch has run, none of the work
    // above depends on the corpus, and a rejected query never reaches the
    // selection. Adds no rounds.
    std::vector<uint64_t> zc(N);
    {
        const uint64_t v_open = vshare + vpeer;  // v = ||p||^2 + r
        const uint32_t e_share = ecoord + ValidityNormArcShare(party, v_open, mat);
        std::vector<uint64_t> zsh(N + 1), zop(N + 1);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)N; i++) zsh[i] = (raw_at(i) + mat.pos_masks[i]) & dom;
        zsh[N] = e_share;
        peer.Exchange(kPhLevel1, zsh.data(), (size_t)(N + 1) * 8, zop.data(), (size_t)(N + 1) * 8);
        st->rounds[kPhLevel1]++;
        mat.ConsumeMasks(N);
        for (int64_t i = 0; i < (int64_t)N; i++) zc[i] = (zsh[i] + zop[i]) & dom;
        const uint32_t e_open = e_share + (uint32_t)zop[N];
        mat.ConsumeValidity();
        st->evals += (size_t)2 * (kEmbdim + 1);
        if (pub_mismatch || e_open != m + 1) {
            st->rejected++;
            st->e2e_ns = NowNs() - t0;
            fprintf(stderr, "[srv%d] query rejected (%s) e=%u want=%u\n", party,
                e_open != m + 1 ? "invalid query vector" : "public inputs disagree", e_open, m + 1);
            return QueryStatus::kReject;
        }
    }

    std::vector<uint32_t> out_sel;
    std::vector<uint32_t> C;  // candidate set, slot order = position order
    uint32_t kk = p.k;
    auto finish_ok = [&]() {
        st->e2e_ns = NowNs() - t0;
        if (out_sel.size() != p.k) {
            fprintf(stderr, "[query] error@end |Out|=%zu k=%u kk=%u |C|=%zu\n", out_sel.size(), p.k,
                kk, C.size());
            return QueryStatus::kError;
        }
        *out_positions = std::move(out_sel);
        // Rows go out in ascending shuffled-position order (identical on
        // both servers, so the user can pair the shares row by row; the
        // positions themselves are not released). Each row is the full
        // element: [w share, index share, K share]. The ideal
        // functionality returns the ordered list of (index, document,
        // score) for the top k; the servers instead release one unordered
        // row per selected document plus the composite key w, and the user
        // orders the rows by w (descending score; w carries the index
        // tie-break, and all w are distinct). Ordering inside the servers
        // would cost k(k-1)/2 further comparisons.
        std::sort(out_positions->begin(), out_positions->end());
        payload_out->clear();
        payload_out->reserve((size_t)p.k * kElemWords);
        for (uint32_t pos : *out_positions)
            for (size_t w = 0; w < kElemWords; w++)
                payload_out->push_back(W[(size_t)pos * kElemWords + w]);
        for (int ph = 0; ph < kNumPhases; ph++) st->ph[ph] = peer.Get(ph);
        return QueryStatus::kComplete;
    };

    if (p.k >= N) {
        // k >= N selects everything; no levels run.
        out_sel.resize(N);
        std::iota(out_sel.begin(), out_sel.end(), 0u);
        return finish_ok();
    }

    C.resize(N);
    std::iota(C.begin(), C.end(), 0u);

    // ---- Selection levels. ----
    bool skip_to_final = false;
    for (int lvl = 0; lvl < 3 && !skip_to_final; lvl++) {
        const int phase = lvl == 0 ? kPhLevel1 : lvl == 1 ? kPhLevel2 : kPhLevel3;
        int64_t tl0 = NowNs();
        const uint32_t n = (uint32_t)C.size();
        const uint32_t lm = p.lvl_m[lvl];
        const int type = p.lvl_type[lvl];
        if (kk >= n) {
            out_sel.insert(out_sel.end(), C.begin(), C.end());
            st->fin_takeall++;
            st->level_wall_ns[lvl] = NowNs() - tl0;
            return finish_ok();
        }
        if (n <= lm) {
            skip_to_final = true;
            st->skip_final++;
            break;
        }
        // Slot values: level 1 uses the z values opened before the gate;
        // later levels compact C into fresh slots (position order) and
        // open.
        std::vector<uint64_t> zcur;
        if (lvl == 0) {
            zcur = std::move(zc);
        } else {
            zcur.resize(n);
            CompactOpen(peer, phase, raw, C.data(), mat.l_cm[lvl], n, in_bits, zcur.data());
            st->rounds[phase]++;
            mat.ConsumeMasks(n);
        }
        const uint64_t *zc = zcur.data();

        // Sample all-pairs over the first lm slots.
        const size_t npairs = (size_t)lm * (lm - 1) / 2;
        std::vector<uint64_t> xh(npairs);
        std::vector<uint32_t> carr(npairs);
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < (int64_t)lm; a++)
            for (uint32_t bb = a + 1; bb < lm; bb++)
                xh[PairIdx(a, bb, lm)] = (zc[a] - zc[bb]) & dom;
        EvalPairs(party, in_bits, npairs, xh.data(), mat.l_skeys(lvl), nullptr, carr.data());
        st->evals += npairs;
        mat.ConsumeKeys(npairs);
        std::vector<uint32_t> rshare(lm);
        AccumRanks(party, lm, carr.data(), rshare.data());

        const uint32_t ncand = n - lm;
        const uint32_t stride = type == kLvlF ? lm : (type == kLvlP2 ? 2u : 1u);
        const size_t nck = (size_t)ncand * stride;

        if (type == kLvlF) {
            // Full-sample partition: every non-sample slot vs every sample slot
            // (sample first), then ONE exchange opens the sample ranks and the
            // per-slot counts together.
            std::vector<uint64_t> cxh(nck);
            std::vector<uint32_t> ccp(nck);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t)ncand; i++)
                for (uint32_t s = 0; s < lm; s++) {
                    size_t e = (size_t)i * lm + s;
                    cxh[e] = (zc[s] - zc[lm + i]) & dom;
                }
            EvalPairs(party, in_bits, nck, cxh.data(), mat.l_ckeys(lvl), nullptr, ccp.data());
            st->evals += nck;
            mat.ConsumeKeys(nck);
            std::vector<uint32_t> cnt(ncand);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t)ncand; i++) {
                uint32_t acc = 0;
                for (uint32_t s = 0; s < lm; s++) acc += ccp[(size_t)i * lm + s];
                cnt[i] = acc;
            }
            std::vector<uint32_t> both(lm + ncand), open(lm + ncand);
            memcpy(both.data(), rshare.data(), (size_t)lm * 4);
            memcpy(both.data() + lm, cnt.data(), (size_t)ncand * 4);
            OpenU32(peer, phase, both.data(), open.data(), lm + ncand);
            st->rounds[phase]++;
            std::vector<uint32_t> srank(open.begin(), open.begin() + lm);
            std::vector<uint32_t> counts(open.begin() + lm, open.end());
            // Global ranks S[j] of the sample, best-first (S[j] = j+1 + #cands
            // with count <= j); cum[j] = #{counts < j}, so #{counts <= j} =
            // cum[j+1].
            std::vector<uint32_t> cum(lm + 2, 0);
            for (uint32_t i = 0; i < ncand; i++) {
                QueryDebugCheck(counts[i] <= lm, "F count range");
                cum[counts[i] + 1]++;
            }
            for (uint32_t j = 0; j + 1 < cum.size() - 1; j++) cum[j + 1] += cum[j];
            std::vector<uint32_t> S(lm + 1);
            for (uint32_t j = 0; j < lm; j++) S[j] = (j + 1) + cum[j + 1];
            S[lm] = n + 1;
            uint32_t i = 0;
            while (i < lm && S[i] < kk) i++;
            if (S[i] == kk) {
                // The kk-th element is the sample element of rank i+1.
                std::vector<uint32_t> pos_of_rank(lm + 1);
                for (uint32_t s = 0; s < lm; s++) pos_of_rank[srank[s]] = s;
                for (uint32_t r = 1; r <= i + 1; r++) out_sel.push_back(C[pos_of_rank[r]]);
                for (uint32_t c = 0; c < ncand; c++)
                    if (counts[c] <= i) out_sel.push_back(C[lm + c]);
                st->fin_lvl[lvl]++;
                st->level_wall_ns[lvl] = NowNs() - tl0;
                st->level_wait_ns[lvl] = peer.Get(phase).wait_ns;
                return finish_ok();
            }
            const uint32_t up = i > 0 ? S[i - 1] : 0;
            // Everything above the bucket goes to Out: sample e_0..e_{i-1} plus
            // candidates with count <= i-1 (exactly `up` elements).
            for (uint32_t s = 0; s < lm; s++)
                if (srank[s] <= i) out_sel.push_back(C[s]);
            for (uint32_t c = 0; c < ncand; c++)
                if (counts[c] + 1 <= i) out_sel.push_back(C[lm + c]);
            std::vector<uint32_t> next;
            next.reserve(S[i] - up - 1);
            for (uint32_t c = 0; c < ncand; c++)
                if (counts[c] == i) next.push_back(C[lm + c]);
            QueryDebugCheck(next.size() == S[i] - up - 1, "F bucket size");
            if (next.size() > p.caps[lvl]) {
                st->restart_lvl[lvl]++;
                return QueryStatus::kRestart;
            }
            C = std::move(next);
            kk -= up;
            AssertSortedPos(C, "F C order");
        } else {
            // P1 / P2: open the sample ranks, choose pivot slot(s), re-mask into
            // pivot slots, compare every non-sample slot, open the outcomes.
            std::vector<uint32_t> srank(lm);
            OpenU32(peer, phase, rshare.data(), srank.data(), lm);
            st->rounds[phase]++;
            std::vector<uint32_t> pos_of_rank(lm + 1);
            for (uint32_t s = 0; s < lm; s++) {
                QueryDebugCheck(srank[s] >= 1 && srank[s] <= lm, "sample rank range");
                pos_of_rank[srank[s]] = s;
            }
            const uint32_t sp = type == kLvlP2 ? 2u : 1u;
            uint32_t r1 = 0, r2 = 0;
            if (type == kLvlP1) {
                r1 = OneSidedT(kk, lm, n, p.eps);
            } else {
                P2Bracket(kk, lm, n, p.z, &r1, &r2);
            }
            std::vector<uint32_t> pslots;
            pslots.push_back(pos_of_rank[r1]);
            if (type == kLvlP2) pslots.push_back(pos_of_rank[r2]);
            // Re-mask the pivots into dedicated pivot slots (one exchange).
            std::vector<uint64_t> w(sp);
            {
                std::vector<uint64_t> wq(sp);
                for (uint32_t q = 0; q < sp; q++)
                    wq[q] = (raw_at(C[pslots[q]]) + mat.l_piv[lvl][q]) & dom;
                OpenU64(peer, phase, wq.data(), w.data(), sp);
            }
            st->rounds[phase]++;
            mat.ConsumeMasks(sp);
            // Every non-sample slot vs every pivot slot, pivot first.
            std::vector<uint64_t> cxh(nck);
            std::vector<uint32_t> ccp(nck);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t)ncand; i++)
                for (uint32_t q = 0; q < sp; q++) {
                    size_t e = (size_t)i * sp + q;
                    cxh[e] = (w[q] - zc[lm + i]) & dom;
                }
            EvalPairs(party, in_bits, nck, cxh.data(), mat.l_ckeys(lvl), nullptr, ccp.data());
            st->evals += nck;
            mat.ConsumeKeys(nck);
            // tbit = number of pivots the candidate ranks above.
            std::vector<uint32_t> cnt(ncand);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t)ncand; i++) {
                uint32_t acc = party == 0 ? sp : 0u;
                for (uint32_t q = 0; q < sp; q++) acc -= ccp[(size_t)i * sp + q];
                cnt[i] = acc;
            }
            std::vector<uint32_t> tbit(ncand);
            OpenU32(peer, phase, cnt.data(), tbit.data(), ncand);
            st->rounds[phase]++;

            uint32_t ns_above1 = 0, ns_above2 = 0;
            for (uint32_t i = 0; i < ncand; i++) {
                if (tbit[i] == sp) ns_above1++;
                if (type == kLvlP2 && tbit[i] >= 1) ns_above2++;
            }
            if (type == kLvlP1) {
                // R = pivot rank in C = (t - 1) sample above + ns above + 1.
                const uint32_t R = (r1 - 1) + ns_above1 + 1;
                if (R == kk) {
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] <= r1) out_sel.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] == 1) out_sel.push_back(C[lm + i]);
                    st->fin_lvl[lvl]++;
                    st->level_wall_ns[lvl] = NowNs() - tl0;
                    st->level_wait_ns[lvl] = peer.Get(phase).wait_ns;
                    return finish_ok();
                }
                if (R < kk) {
                    st->restart_lvl[lvl]++;
                    return QueryStatus::kRestart;
                }
                std::vector<uint32_t> next;
                next.reserve(R - 1);
                for (uint32_t s = 0; s < lm; s++)
                    if (srank[s] < r1) next.push_back(C[s]);
                for (uint32_t i = 0; i < ncand; i++)
                    if (tbit[i] == 1) next.push_back(C[lm + i]);
                if (next.size() > p.caps[lvl]) {
                    st->restart_lvl[lvl]++;
                    return QueryStatus::kRestart;
                }
                C = std::move(next);
                AssertSortedPos(C, "P1 C order");
            } else {
                const uint32_t RH = r1 + ns_above1;  // rank of the high pivot
                const uint32_t RL = r2 + ns_above2;  // rank of the low pivot
                if (kk == RH || kk == RL) {
                    const uint32_t rk = kk == RH ? r1 : r2;
                    const uint32_t tb = kk == RH ? 2 : 1;  // candidates above rk
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] <= rk) out_sel.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] >= tb) out_sel.push_back(C[lm + i]);
                    st->fin_lvl[lvl]++;
                    st->level_wall_ns[lvl] = NowNs() - tl0;
                    st->level_wait_ns[lvl] = peer.Get(phase).wait_ns;
                    return finish_ok();
                }
                std::vector<uint32_t> next;
                if (kk < RH) {
                    // Top bucket: above the high pivot.
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] < r1) next.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] == 2) next.push_back(C[lm + i]);
                    st->p2_bucket[0]++;
                } else if (kk > RL) {
                    // Bottom bucket: everything above it (down to and including the
                    // low pivot) goes to Out, exactly RL elements.
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] <= r2) out_sel.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] >= 1) out_sel.push_back(C[lm + i]);
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] > r2) next.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] == 0) next.push_back(C[lm + i]);
                    kk -= RL;
                    st->p2_bucket[2]++;
                } else {
                    // Middle bucket: everything above it (down to and including the
                    // high pivot) goes to Out, exactly RH elements.
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] <= r1) out_sel.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] == 2) out_sel.push_back(C[lm + i]);
                    for (uint32_t s = 0; s < lm; s++)
                        if (srank[s] > r1 && srank[s] < r2) next.push_back(C[s]);
                    for (uint32_t i = 0; i < ncand; i++)
                        if (tbit[i] == 1) next.push_back(C[lm + i]);
                    kk -= RH;
                    st->p2_bucket[1]++;
                }
                if (next.size() > p.caps[lvl]) {
                    st->restart_lvl[lvl]++;
                    return QueryStatus::kRestart;
                }
                C = std::move(next);
                AssertSortedPos(C, "P2 C order");
            }
        }
        QueryDebugCheck(out_sel.size() + kk == p.k, "|Out| + kk == k");
        st->level_wall_ns[lvl] = NowNs() - tl0;
        st->level_wait_ns[lvl] = peer.Get(phase).wait_ns;
        if (tr)
            TraceLine("[tr] p" + std::to_string(party) + " lvl" + std::to_string(lvl) +
                " done: |C|=" + std::to_string(C.size()) + " kk=" + std::to_string(kk) +
                " C:" + JoinPos(C) + "\n");
    }

    // ---- Final stage: all pairs over C, top kk to Out. ----
    {
        int64_t tf = NowNs();
        const uint32_t nF = (uint32_t)C.size();
        if (kk >= nF) {
            out_sel.insert(out_sel.end(), C.begin(), C.end());
            st->fin_takeall++;
            st->final_wall_ns = NowNs() - tf;
            return finish_ok();
        }
        if (nF > p.F()) {
            st->restart_lvl[3]++;
            return QueryStatus::kRestart;
        }
        std::vector<uint64_t> zf(nF);
        CompactOpen(peer, kPhFinal, raw, C.data(), mat.f_masks, nF, in_bits, zf.data());
        st->rounds[kPhFinal]++;
        mat.ConsumeMasks(nF);
        const size_t np = (size_t)nF * (nF - 1) / 2;
        std::vector<uint64_t> xh(np);
        std::vector<uint32_t> cp(np), keyidx(np);
        {
            size_t e = 0;
            for (uint32_t a = 0; a < nF; a++)
                for (uint32_t bb = a + 1; bb < nF; bb++) {
                    xh[e] = (zf[a] - zf[bb]) & dom;
                    keyidx[e] = (uint32_t)PairIdx(a, bb, p.F());
                    e++;
                }
        }
        EvalPairs(party, in_bits, np, xh.data(), mat.f_keys(), keyidx.data(), cp.data());
        st->evals += np;
        mat.ConsumeKeys(np);
        std::vector<uint32_t> rshare(nF);
        {
            for (uint32_t x = 0; x < nF; x++) rshare[x] = party == 0 ? 1u : 0u;
            size_t e = 0;
            for (uint32_t a = 0; a < nF; a++)
                for (uint32_t bb = a + 1; bb < nF; bb++) {
                    rshare[a] += (party == 0 ? 1u : 0u) - cp[e];
                    rshare[bb] += cp[e];
                    e++;
                }
        }
        std::vector<uint32_t> fr(nF);
        OpenU32(peer, kPhFinal, rshare.data(), fr.data(), nF);
        st->rounds[kPhFinal]++;
        std::vector<uint32_t> order(nF);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(
            order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return fr[a] < fr[b]; });
        for (uint32_t i = 0; i < kk; i++) out_sel.push_back(C[order[i]]);
        st->fin_final++;
        st->final_wall_ns = NowNs() - tf;
        st->final_wait_ns = peer.Get(kPhFinal).wait_ns;
        if (tr) TraceLine("[tr] p" + std::to_string(party) + " final ranks:" + JoinPos(fr) + "\n");
    }

    return finish_ok();
}

bool ServerState::BudgetAllows(uint64_t user_id, uint32_t k) const {
    auto it = spent.find(user_id);
    const uint64_t used = it == spent.end() ? 0 : it->second;
    return used <= budget && (uint64_t)k <= budget - used;
}

void ServerState::Charge(uint64_t user_id, uint32_t k) {
    spent[user_id] += k;
}

bool ServerState::ReserveQid(uint32_t qid) {
    if (mark_path.empty() || qid < mark) return true;
    const uint32_t next = qid + kQidReserveBlock;
    if (!StoreQidMark(mark_path, next)) return false;
    mark = next;
    return true;
}

bool LoadQidMark(const std::string &path, uint32_t *mark) {
    *mark = 0;
    FILE *f = fopen(path.c_str(), "r");
    if (f == nullptr) return errno == ENOENT;
    unsigned long v = 0;
    const bool ok = fscanf(f, "%lu", &v) == 1 && v <= UINT32_MAX;
    fclose(f);
    if (ok) *mark = (uint32_t)v;
    return ok;
}

bool StoreQidMark(const std::string &path, uint32_t mark) {
    const std::string tmp = path + ".tmp";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    char buf[32];
    const int n = snprintf(buf, sizeof(buf), "%u\n", mark);
    bool ok = write(fd, buf, (size_t)n) == n && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
    if (ok) {
        // The rename itself must reach the disk.
        const size_t slash = path.rfind('/');
        const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash);
        const int dfd = open(dir.c_str(), O_RDONLY);
        ok = dfd >= 0 && fsync(dfd) == 0;
        if (dfd >= 0) close(dfd);
    }
    if (!ok) fprintf(stderr, "cannot store the qid mark %s: %s\n", path.c_str(), strerror(errno));
    return ok;
}

void SendReplyHeader(Transport &user, uint8_t status, uint32_t qid) {
    uint8_t hdr[kReplyHeaderBytes];
    hdr[0] = status;
    memcpy(hdr + 1, &qid, 4);
    user.Send(kPhUser, hdr, sizeof(hdr));
}

void PackPublicCheck(const PublicCheck &c, uint8_t out[kPublicCheckBytes]) {
    // Frame: user_id u64 | qid u32 | k u32 | attempts u32 | half u8 |
    // material u8 | budget u8 | 1 byte zero.
    memset(out, 0, kPublicCheckBytes);
    memcpy(out, &c.user_id, 8);
    memcpy(out + 8, &c.qid, 4);
    memcpy(out + 12, &c.k, 4);
    memcpy(out + 16, &c.attempts, 4);
    out[20] = (uint8_t)c.half;
    out[21] = c.material ? 1 : 0;
    out[22] = c.budget ? 1 : 0;
}

bool PublicChecksPass(const uint8_t a[kPublicCheckBytes], const uint8_t b[kPublicCheckBytes]) {
    auto passes = [](const uint8_t f[kPublicCheckBytes]) {
        return f[20] == kHalfOk && f[21] == 1 && f[22] == 1;
    };
    // Agreement on (user_id, qid, k, attempts) is equality of the first 20
    // bytes.
    return memcmp(a, b, 20) == 0 && passes(a) && passes(b);
}

namespace {

std::string MaterialPath(const std::string &qdir, uint32_t qid, uint32_t att) {
    return qdir + "/q" + std::to_string(qid) + "a" + std::to_string(att) + ".bin";
}

std::string UsedMaterialPath(const std::string &qdir, uint32_t qid, uint32_t att) {
    return qdir + "/q" + std::to_string(qid) + "a" + std::to_string(att) + ".used";
}

// Whether the material file exists, names this qid, attempt and party, and
// serves qp (its N and class).
bool MaterialServes(
    const std::string &path, uint32_t qid, uint32_t att, int party, const QueryParams &qp) {
    MaterialFile mat;
    if (!mat.LoadFileFor(path, qid, att, party)) return false;
    return mat.params().N == qp.N && qp.k >= mat.class_kmin() && qp.k <= mat.class_kmax() &&
        memcmp(mat.params().lvl_m, qp.lvl_m, sizeof(qp.lvl_m)) == 0 &&
        memcmp(mat.params().caps, qp.caps, sizeof(qp.caps)) == 0;
}

// PIR request buffer: at least 2 MiB (the classes k <= 1024 need about
// 1 MB: 1632 buckets of <= 20-bit domains, keys <= 672 B each), or the
// largest request of the service's layouts when that is more (the large-k
// classes); the true length comes from the frame header.
constexpr size_t kPirCap = 2u << 20;

}  // namespace

// One request half held by a server: its status, the user id and k it
// names, and the request bytes.
struct ServerSession::Half {
    HalfStatus status = kHalfUnparsable;
    uint64_t seq = 0;     // arrival order across all connections
    int64_t read_ns = 0;  // when the half was read
    uint32_t k = 0;
    std::vector<uint8_t> req;
};

// One user connection: the user id bound to it by its first request, its
// pending request halves, and the PIR story and stats row of the most
// recent query served on it.
struct ServerSession::Conn {
    Transport *t = nullptr;
    bool own = false;
    bool open = true;
    bool bound = false;
    uint64_t user_id = 0;
    bool input_dead = false;  // after an unparsable frame nothing more is read
    std::deque<Half> pending;
    bool pir_open = false;  // an accepted query whose batch is still open
    uint32_t pir_qid = 0, pir_k = 0;
    QueryStats st;
    bool row_dirty = false;  // st holds a query whose row is not written yet
    uint32_t row_idx = 0;
};

ServerSession::ServerSession(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t attempts, PirService *pir, Transport &peer,
    ServerState &state, FILE *statsf)
    : party_(party),
      corpus_(corpus),
      K_(K),
      qdir_(qdir),
      attempts_(attempts),
      pir_(pir),
      peer_(peer),
      state_(state),
      statsf_(statsf),
      pir_buf_(std::max(kPirCap, pir != nullptr ? pir->max_request_bytes() : 0)) {}

void ServerSession::JoinReaper() {
    if (reaper_.joinable()) reaper_.join();
}

ServerSession::~ServerSession() {
    JoinReaper();
    for (auto &c : conns_)
        if (c->own) delete c->t;
}

void ServerSession::AddUser(Transport *t, bool own) {
    t->SetThrowOnError(true);
    SetIoTimeout(t->fd(), 30);
    std::unique_ptr<Conn> c(new Conn);
    c->t = t;
    c->own = own;
    conns_.push_back(std::move(c));
}

void ServerSession::SetListener(int listen_fd, int64_t delay_ns, double bw_bps) {
    listen_fd_ = listen_fd;
    delay_ns_ = delay_ns;
    bw_bps_ = bw_bps;
}

size_t ServerSession::open_connections() const {
    size_t n = 0;
    for (const auto &c : conns_) n += c->open ? 1 : 0;
    return n;
}

void ServerSession::FlushRow(Conn &c) {
    if (!c.row_dirty) return;
    c.row_dirty = false;
    if (statsf_ == nullptr || c.st.k == 0) return;
    c.st.peak_rss_kb = PeakRssKb();
    fprintf(statsf_, "%s\n",
        StatsToJson(c.st, party_, c.row_idx, QueryParams::FromProfile(corpus_.N(), c.st.k))
            .c_str());
    fflush(statsf_);
}

void ServerSession::CloseConn(Conn &c, bool unparsable, bool paired) {
    if (!c.open) {
        if (paired) c.pending.clear();
        return;
    }
    FlushRow(c);
    c.pir_open = false;
    c.open = false;
    const bool had_halves = !c.pending.empty();
    c.pending.clear();
    if (c.bound && had_halves && !paired) {
        Half g;
        g.status = kHalfUnparsable;
        g.seq = next_seq_++;
        g.read_ns = NowNs();
        c.pending.push_back(std::move(g));
    }
    if (unparsable) closed_unparsable_++;
    else closed_left_++;
    // The user sees the connection end also when the transport is not
    // owned by the session.
    shutdown(c.t->fd(), SHUT_RDWR);
    if (c.own) {
        delete c.t;
        c.own = false;
    }
    c.t = nullptr;
}

// Sends a reply header; a user that is gone closes its connection.
bool ServerSession::Reply(Conn &c, uint8_t status, uint32_t qid) {
    if (!c.open) return false;
    try {
        SendReplyHeader(*c.t, status, qid);
        return true;
    } catch (const TransportError &e) {
        fprintf(stderr, "[srv%d] user connection lost: %s\n", party_, e.what());
        CloseConn(c, false);
        return false;
    }
}

void ServerSession::ReadOne(Conn &c) {
    uint8_t req[kUserRequestBytes];
    size_t pir_len = 0;
    int got;
    try {
        got = c.t->RecvEither(
            kPhUser, req, sizeof(req), kPhPir, pir_buf_.data(), pir_buf_.size(), &pir_len);
    } catch (const TransportError &e) {
        fprintf(stderr, "[srv%d] user connection lost: %s\n", party_, e.what());
        CloseConn(c, false);
        return;
    }
    if (got == Transport::kRecvClosed) {
        CloseConn(c, false);
        return;
    }
    if (got == kPhPir) {
        HandlePir(c, pir_len);
        return;
    }
    Half h;
    h.seq = next_seq_++;
    h.read_ns = NowNs();
    if (got == kPhUser) {
        uint64_t uid = 0;
        memcpy(&uid, req, 8);
        memcpy(&h.k, req + 8, 4);
        if (!c.bound) {
            // The first request binds the connection to its user id; a user
            // id another open connection holds is refused (no frame: no
            // request of this connection was ever paired).
            for (const auto &o : conns_)
                if (o->open && o->bound && o->user_id == uid) {
                    fprintf(stderr, "[srv%d] user id %llu already connected: closed\n", party_,
                        (unsigned long long)uid);
                    if (Reply(c, kReplyReject, state_.next_qid)) CloseConn(c, true);
                    return;
                }
            c.bound = true;
            c.user_id = uid;
        }
        // A request naming another user id than the connection's is
        // ill-formed.
        h.status = uid == c.user_id ? kHalfOk : kHalfIllFormed;
        h.req.assign(req, req + sizeof(req));
    } else {
        // Unparsable: neither a request nor a PIR batch. The connection
        // cannot be read further. Unbound, there is no user to pair it
        // with: reject (with the next qid, not consumed) and close. Bound,
        // the half goes into the queue like a request and is paired.
        c.input_dead = true;
        if (!c.bound) {
            if (Reply(c, kReplyReject, state_.next_qid)) CloseConn(c, true);
            return;
        }
        h.status = kHalfUnparsable;
    }
    c.pending.push_back(std::move(h));
}

void ServerSession::HandlePir(Conn &c, size_t pir_len) {
    uint32_t req_qid = 0;
    if (pir_len >= 4) memcpy(&req_qid, pir_buf_.data(), 4);
    try {
        // Answerable: the accepted query whose batch is still open, named
        // by the request. Anything else is refused.
        if (c.pir_open && pir_ != nullptr && req_qid == c.pir_qid) {
            int64_t ans_ns = 0, bytes_out = 0;
            const bool ok =
                pir_->AnswerFrom(pir_buf_.data(), pir_len, c.pir_k, *c.t, &ans_ns, &bytes_out);
            if (ok) {
                c.st.pir_answer_ns = ans_ns;
                c.st.pir_req_bytes = (int64_t)pir_len;
                c.st.pir_ans_bytes = bytes_out;
                fprintf(stderr, "[srv%d] PIR batch of q%u answered in %.1f ms\n", party_, c.pir_qid,
                    (double)ans_ns / 1e6);
            }
            c.pir_open = false;  // one batch per query, answered or refused
            FlushRow(c);
        } else {
            uint8_t refuse = 1;
            c.t->Send(kPhPir, &refuse, 1);
            fprintf(stderr, "[srv%d] refused PIR batch\n", party_);
        }
    } catch (const TransportError &e) {
        fprintf(stderr, "[srv%d] user connection lost: %s\n", party_, e.what());
        CloseConn(c, false);
    }
}

// Closed connections still count while they hold their unparsable half.
ServerSession::Conn *ServerSession::BoundWithPending(uint64_t user_id) {
    Conn *best = nullptr;
    for (auto &c : conns_)
        if (c->bound && c->user_id == user_id && !c->pending.empty() &&
            (best == nullptr || c->pending.front().seq < best->pending.front().seq))
            best = c.get();
    return best;
}

ServerSession::Conn *ServerSession::EarliestPending() {
    Conn *best = nullptr;
    for (auto &c : conns_)
        if (!c->pending.empty() &&
            (best == nullptr || c->pending.front().seq < best->pending.front().seq))
            best = c.get();
    return best;
}

bool ServerSession::PollUsers(bool with_peer, int timeout_ms) {
    std::vector<pollfd> fds;
    std::vector<Conn *> who;
    if (listen_fd_ >= 0) {
        fds.push_back({listen_fd_, POLLIN, 0});
        who.push_back(nullptr);
    }
    for (auto &c : conns_)
        if (c->open && !c->input_dead) {
            fds.push_back({c->t->fd(), POLLIN, 0});
            who.push_back(c.get());
        }
    const size_t peer_slot = fds.size();
    if (with_peer) fds.push_back({peer_.fd(), POLLIN, 0});
    if (fds.empty()) {
        if (timeout_ms > 0) usleep((useconds_t)std::min(timeout_ms, 10) * 1000);
        return false;
    }
    int rc;
    do {
        rc = poll(fds.data(), fds.size(), timeout_ms);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        fprintf(stderr, "poll failed: %s\n", strerror(errno));
        exit(1);
    }
    for (size_t i = 0; i < who.size(); i++) {
        if (fds[i].revents == 0) continue;
        if (who[i] == nullptr) {
            const int fd = AcceptOnce(listen_fd_);
            if (fd >= 0) AddUser(new Transport(fd, delay_ns_, bw_bps_), true);
        } else if (who[i]->open) {
            ReadOne(*who[i]);
        }
    }
    return with_peer && (fds[peer_slot].revents != 0);
}

ServeResult ServerSession::ServeHalf(Conn &c, const uint8_t *peer_frame) {
    Half h = std::move(c.pending.front());
    c.pending.pop_front();
    const uint32_t N = corpus_.N();
    const uint32_t qid = state_.next_qid;
    // Public checks, before any profile-dependent step: the half parsed and
    // names the connection's user id, k is in the table for N, every
    // attempt's material for this qid exists and serves k's class, and the
    // user's budget covers k. Both servers send their verdicts in one
    // fixed-length frame and decide identically, so a check that fails on
    // one side rejects on both and the qid sequence stays in sync.
    PublicCheck chk;
    chk.user_id = c.user_id;
    chk.qid = qid;
    chk.k = h.status == kHalfUnparsable ? 0 : h.k;
    chk.attempts = attempts_;
    chk.half = h.status;
    QueryParams qp;
    if (chk.half == kHalfOk && FindProfile(N, h.k) == nullptr) chk.half = kHalfIllFormed;
    if (chk.half == kHalfOk) {
        qp = QueryParams::FromProfile(N, h.k);
        if (g_test_params_hook != nullptr) g_test_params_hook(qid, &qp);
        chk.material = attempts_ > 0;
        for (uint32_t att = 0; att < attempts_ && chk.material; att++)
            chk.material = MaterialServes(MaterialPath(qdir_, qid, att), qid, att, party_, qp);
        chk.budget = state_.BudgetAllows(c.user_id, h.k);
    }
    uint8_t mf[kPublicCheckBytes], pf[kPublicCheckBytes];
    PackPublicCheck(chk, mf);
    // The qid mark is durable before the frame leaves, so a restarted
    // server never serves this qid again.
    if (!state_.ReserveQid(qid)) return ServeResult::kFatal;
    // S0 sends first; S1 answers with the frame of the half it took for
    // the user S0 named.
    if (party_ == 0) {
        peer_.Send(kPhCheck, mf, kPublicCheckBytes);
        peer_.Recv(kPhCheck, pf, kPublicCheckBytes);
    } else {
        memcpy(pf, peer_frame, kPublicCheckBytes);
        peer_.Send(kPhCheck, mf, kPublicCheckBytes);
    }
    const bool accepted = PublicChecksPass(mf, pf);
    const int64_t checked_ns = NowNs();
    // An unparsable half on either side closes this user's connection on
    // both servers (after the reject), so they never drift apart.
    const bool close_user = mf[20] == kHalfUnparsable || pf[20] == kHalfUnparsable;
    // The frames are exchanged: the qid is used whatever the outcome (a
    // rejected request may already have opened p - a in a later step).
    state_.next_qid++;
    state_.handled++;
    // Retire this qid's material before any opening: a used file is never
    // served again (the public check looks for .bin only).
    if (!RetireMaterial(qid)) return ServeResult::kFatal;
    auto unlink_used = [&]() { UnlinkUsedAsync(qid); };

    FlushRow(c);  // the previous query's row on this connection, if still open
    c.pir_open = false;
    c.st = QueryStats();
    c.st.qid = qid;
    c.row_idx = state_.handled - 1;
    c.row_dirty = true;
    QueryStats &st = c.st;
    st.wait_check_ns = checked_ns - h.read_ns;
    if (!accepted) {
        unlink_used();
        st.k = chk.half == kHalfOk ? h.k : 0;
        st.rejected = 1;
        st.check_rejected = 1;
        fprintf(stderr,
            "[srv%d] q%u rejected at the public checks (half=%d/%d material=%d budget=%d)\n",
            party_, qid, (int)mf[20], (int)pf[20], (int)chk.material, (int)chk.budget);
        if (Reply(c, kReplyReject, qid)) FlushRow(c);
        if (close_user) {
            PurgeUser(c.user_id, qid, &c);
            CloseConn(c, true, true);
        }
        return ServeResult::kServed;
    }
    st.k = h.k;
    std::vector<uint64_t> p_share(kEmbdim);
    memcpy(p_share.data(), h.req.data() + 12, (size_t)kEmbdim * 8);
    std::vector<uint32_t> positions;
    std::vector<uint64_t> payload;
    // The peer transport's counters run over the whole session; this
    // query's bytes, rounds and shim waits are the differences.
    PhaseCounters base[kNumPhases];
    for (int ph = 0; ph < kNumPhases; ph++) base[ph] = peer_.Get(ph);
    QueryStatus rc = QueryStatus::kError;
    uint32_t att = 0;
    for (; att < attempts_; att++) {
        MaterialFile mat;
        const std::string mpath = UsedMaterialPath(qdir_, qid, att);
        if (!mat.LoadFileFor(mpath, qid, att, party_)) {
            fprintf(stderr, "cannot load %s\n", mpath.c_str());
            return ServeResult::kFatal;
        }
        st.provisioned_bytes += mat.provisioned_bytes();
        rc = RunQueryAttempt(party_, qp, corpus_.E_ptr(), corpus_.B_ptr(), K_, p_share.data(), mat,
            peer_, &st, &positions, &payload);
        st.used_bytes += mat.used_bytes();
        // Charged once, when the first attempt's validation passes (the
        // attempt completed or restarted after the gate), also if every
        // attempt later restarts. A rejected query is not charged.
        if (att == 0 && (rc == QueryStatus::kComplete || rc == QueryStatus::kRestart))
            state_.Charge(c.user_id, h.k);
        if (rc != QueryStatus::kRestart) break;
    }
    for (int ph = 0; ph < kNumPhases; ph++) {
        const PhaseCounters now = peer_.Get(ph);
        st.ph[ph].bytes_sent = now.bytes_sent - base[ph].bytes_sent;
        st.ph[ph].bytes_recv = now.bytes_recv - base[ph].bytes_recv;
        st.ph[ph].rounds = now.rounds - base[ph].rounds;
        st.ph[ph].wait_ns = now.wait_ns - base[ph].wait_ns;
        st.ph[ph].msgs_recv = now.msgs_recv - base[ph].msgs_recv;
    }
    // The per-phase wait fields were read from the session counters too
    // (a phase that did not run keeps 0).
    auto rebase = [](int64_t &x, int64_t b) { x = x >= b ? x - b : 0; };
    rebase(st.dot_wait_ns, base[kPhDot].wait_ns);
    rebase(st.shuffle_wait_ns, base[kPhShuffle].wait_ns);
    for (int l = 0; l < 3; l++) rebase(st.level_wait_ns[l], base[kPhLevel1 + l].wait_ns);
    rebase(st.final_wait_ns, base[kPhFinal].wait_ns);
    if (rc != QueryStatus::kComplete) unlink_used();

    if (rc == QueryStatus::kRestart) {
        // Restart-exhausted: a failure status, no payload and no PIR batch;
        // the connection stays open for the next query.
        st.failed = 1;
        st.restarts = (int)att;
        fprintf(stderr, "[srv%d] q%u restart-exhausted after %u attempts\n", party_, qid, att);
        if (Reply(c, kReplyFail, qid)) FlushRow(c);
        return ServeResult::kServed;
    }
    if (rc == QueryStatus::kReject) {
        // The attempt stopped at the fixed point; the connection is in
        // sync and the next query can be served.
        st.rejected = 1;
        fprintf(stderr, "[srv%d] q%u rejected at the gate\n", party_, qid);
        if (Reply(c, kReplyReject, qid)) FlushRow(c);
        return ServeResult::kServed;
    }
    if (rc != QueryStatus::kComplete) {
        fprintf(stderr, "query %u failed after %u attempts\n", qid, att);
        return ServeResult::kFatal;
    }
    st.restarts = (int)att;
    fprintf(stderr, "[srv%d] q%u done: e2e=%.1fms\n", party_, qid, (double)st.e2e_ns / 1e6);
    // Output round (outside the server-side timing): status byte, then the
    // k payload rows in ascending shuffled-position order (positions are
    // not sent).
    const bool replied = Reply(c, kReplyOk, qid);
    if (replied) {
        try {
            c.t->Send(kPhUser, payload.data(), (size_t)h.k * 4 * 8);
        } catch (const TransportError &e) {
            fprintf(stderr, "[srv%d] user connection lost: %s\n", party_, e.what());
            CloseConn(c, false);
        }
    }
    st.serve_ns = NowNs() - h.read_ns;
    unlink_used();
    if (!replied || !c.open) return ServeResult::kServed;
    // An accepted query opens its PIR story; without a PIR service it is
    // complete now.
    c.pir_open = pir_ != nullptr;
    c.pir_qid = qid;
    c.pir_k = h.k;
    if (!c.pir_open) FlushRow(c);
    return ServeResult::kServed;
}

bool ServerSession::RetireMaterial(uint32_t qid) {
    bool ok = true;
    for (uint32_t att = 0; att < attempts_; att++) {
        const std::string bin = MaterialPath(qdir_, qid, att);
        if (rename(bin.c_str(), UsedMaterialPath(qdir_, qid, att).c_str()) == 0 || errno == ENOENT)
            continue;
        // Not renamed: delete it instead; a file that stays is fatal.
        fprintf(stderr, "[srv%d] cannot retire %s: %s\n", party_, bin.c_str(), strerror(errno));
        if (unlink(bin.c_str()) != 0 && errno != ENOENT) ok = false;
    }
    return ok;
}

// Deleting the used files frees their pages, which takes tens of ms for
// large material; a helper thread does it off the serving path.
void ServerSession::UnlinkUsedAsync(uint32_t qid) {
    std::vector<std::string> paths;
    for (uint32_t att = 0; att < attempts_; att++)
        paths.push_back(UsedMaterialPath(qdir_, qid, att));
    JoinReaper();
    reaper_ = std::thread([paths]() {
        for (const std::string &p : paths) unlink(p.c_str());
    });
}

void ServerSession::PurgeUser(uint64_t user_id, uint32_t qid, Conn *skip) {
    for (auto &c : conns_) {
        if (c.get() == skip || !c->bound || c->user_id != user_id) continue;
        if (c->open) Reply(*c, kReplyReject, qid);
        CloseConn(*c, true, true);
    }
}

ServeResult ServerSession::ServeNoHalf(const uint8_t peer_frame[kPublicCheckBytes]) {
    uint64_t uid = 0;
    memcpy(&uid, peer_frame, 8);
    const uint32_t qid = state_.next_qid;
    PublicCheck chk;  // half = kHalfUnparsable, every bit 0
    chk.user_id = uid;
    chk.qid = qid;
    chk.attempts = attempts_;
    uint8_t mf[kPublicCheckBytes];
    PackPublicCheck(chk, mf);
    if (!state_.ReserveQid(qid)) return ServeResult::kFatal;
    peer_.Send(kPhCheck, mf, kPublicCheckBytes);
    // The exchange completed: the qid is consumed as for any request.
    state_.next_qid++;
    state_.handled++;
    if (!RetireMaterial(qid)) return ServeResult::kFatal;
    UnlinkUsedAsync(qid);
    fprintf(stderr, "[srv1] q%u: no half of user %llu within %d ms, rejected\n", qid,
        (unsigned long long)uid, pair_timeout_ms_);
    PurgeUser(uid, qid, nullptr);
    return ServeResult::kServed;
}

ServeResult ServerSession::Serve(uint32_t nq) {
    for (;;) {
        bool stories_open = false;
        for (const auto &c : conns_) stories_open |= c->open && c->pir_open;
        if (state_.handled >= nq && !stories_open) break;
        if (listen_fd_ < 0 && open_connections() == 0) break;
        const bool want_req = state_.handled < nq;
        if (party_ == 0) {
            // S0 serves the earliest pending half it holds.
            Conn *c = want_req ? EarliestPending() : nullptr;
            if (c != nullptr) {
                const ServeResult rc = ServeHalf(*c, nullptr);
                if (rc != ServeResult::kServed) return rc;
                continue;
            }
            PollUsers(false, -1);
            continue;
        }
        // S1: S0's frame names the user; take that user's next half,
        // reading the user connections (and serving PIR batches) until it
        // is there.
        if (!PollUsers(want_req, -1)) continue;
        uint8_t pf[kPublicCheckBytes];
        peer_.Recv(kPhCheck, pf, kPublicCheckBytes);
        uint64_t uid = 0;
        memcpy(&uid, pf, 8);
        Conn *c = BoundWithPending(uid);
        const int64_t deadline = NowNs() + (int64_t)pair_timeout_ms_ * 1000000;
        while (c == nullptr) {
            const int64_t left_ms = (deadline - NowNs()) / 1000000;
            if (left_ms <= 0) break;
            PollUsers(false, (int)left_ms);
            c = BoundWithPending(uid);
        }
        const ServeResult rc = c != nullptr ? ServeHalf(*c, pf) : ServeNoHalf(pf);
        if (rc != ServeResult::kServed) return rc;
    }
    for (auto &c : conns_) FlushRow(*c);
    JoinReaper();
    return ServeResult::kServed;
}

ServeResult ServeConnection(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t nq, uint32_t attempts, PirService *pir, Transport &user,
    Transport &peer, ServerState &state, FILE *statsf) {
    ServerSession s(party, corpus, K, qdir, attempts, pir, peer, state, statsf);
    s.AddUser(&user, false);
    const ServeResult rc = s.Serve(nq);
    if (rc != ServeResult::kServed) return rc;
    if (s.closed_unparsable() > 0) return ServeResult::kUserClosed;
    if (s.closed_left() > 0) return ServeResult::kUserLeft;
    return ServeResult::kServed;
}

std::string StatsToJson(
    const QueryStats &st, int party, uint32_t query_idx, const QueryParams &qp) {
    JsonLine j;
    j.Add("party", (int64_t)party);
    j.Add("query", (int64_t)query_idx);
    j.Add("qid", (int64_t)st.qid);
    j.Add("peak_rss_kb", st.peak_rss_kb);
    j.Add("wait_check_ns", st.wait_check_ns);
    j.Add("serve_ns", st.serve_ns);
    j.Add("N", (int64_t)qp.N);
    j.Add("k", (int64_t)qp.k);
    j.Add("in_bits", (int64_t)qp.InBits());
    for (int l = 0; l < 3; l++)
        j.Add("lvl" + std::to_string(l),
            std::to_string(qp.lvl_type[l]) + ":" + std::to_string(qp.lvl_m[l]) + ":" +
                std::to_string(qp.caps[l]));
    j.Add("e2e_ns", st.e2e_ns);
    j.Add("dot_wall_ns", st.dot_wall_ns);
    j.Add("shuffle_wall_ns", st.shuffle_wall_ns);
    j.Add("level1_wall_ns", st.level_wall_ns[0]);
    j.Add("level2_wall_ns", st.level_wall_ns[1]);
    j.Add("level3_wall_ns", st.level_wall_ns[2]);
    j.Add("final_wall_ns", st.final_wall_ns);
    j.Add("dot_wait_ns", st.dot_wait_ns);
    j.Add("shuffle_wait_ns", st.shuffle_wait_ns);
    j.Add("level1_wait_ns", st.level_wait_ns[0]);
    j.Add("level2_wait_ns", st.level_wait_ns[1]);
    j.Add("level3_wait_ns", st.level_wait_ns[2]);
    j.Add("final_wait_ns", st.final_wait_ns);
    j.Add("restarts", (int64_t)st.restarts);
    j.Add("rejected", (int64_t)st.rejected);
    j.Add("check_rejected", (int64_t)st.check_rejected);
    j.Add("failed", (int64_t)st.failed);
    j.Add("pir_answer_ns", st.pir_answer_ns);
    j.Add("pir_req_bytes", st.pir_req_bytes);
    j.Add("pir_ans_bytes", st.pir_ans_bytes);
    j.Add("evals", (int64_t)st.evals);
    j.Add("rounds_total",
        (int64_t)(st.rounds[kPhDot] + st.rounds[kPhShuffle] + st.rounds[kPhLevel1] +
            st.rounds[kPhLevel2] + st.rounds[kPhLevel3] + st.rounds[kPhFinal]));
    j.Add("rounds_dot", (int64_t)st.rounds[kPhDot]);
    j.Add("rounds_shuffle", (int64_t)st.rounds[kPhShuffle]);
    j.Add("rounds_level1", (int64_t)st.rounds[kPhLevel1]);
    j.Add("rounds_level2", (int64_t)st.rounds[kPhLevel2]);
    j.Add("rounds_level3", (int64_t)st.rounds[kPhLevel3]);
    j.Add("rounds_final", (int64_t)st.rounds[kPhFinal]);
    j.Add("bytes_dot", st.ph[kPhDot].bytes_sent);
    j.Add("bytes_shuffle", st.ph[kPhShuffle].bytes_sent);
    j.Add("bytes_level1", st.ph[kPhLevel1].bytes_sent);
    j.Add("bytes_level2", st.ph[kPhLevel2].bytes_sent);
    j.Add("bytes_level3", st.ph[kPhLevel3].bytes_sent);
    j.Add("bytes_final", st.ph[kPhFinal].bytes_sent);
    j.Add("provisioned_bytes", (int64_t)st.provisioned_bytes);
    j.Add("used_bytes", (int64_t)st.used_bytes);
    j.Add("fin_lvl", (int64_t)(st.fin_lvl[0] + st.fin_lvl[1] + st.fin_lvl[2]));
    j.Add("fin_takeall", (int64_t)st.fin_takeall);
    j.Add("fin_final", (int64_t)st.fin_final);
    j.Add("skip_final", (int64_t)st.skip_final);
    j.Add("p2_bucket", (int64_t)(st.p2_bucket[0] * 100 + st.p2_bucket[1] * 10 + st.p2_bucket[2]));
    j.Add("restart_lvl",
        (int64_t)(st.restart_lvl[0] * 1000 + st.restart_lvl[1] * 100 + st.restart_lvl[2] * 10 +
            st.restart_lvl[3]));
    return j.Render();
}

}  // namespace p2rag
