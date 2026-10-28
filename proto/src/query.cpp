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

#include <openssl/evp.h>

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

// P(Bin(n, p) >= t), mirroring the simulator's binom_tail.
double BinomTail(int64_t n, double p, int64_t t) {
    if (t <= 0) return 1.0;
    if (n <= 0 || p <= 0) return 0.0;
    double q = 1.0 - p;
    double term = std::pow(q, (double)n), s = 0.0;
    for (int64_t i = 0; i < std::min(t, n + 1); i++) {
        s += term;
        term *= (double)(n - i) / (i + 1) * p / q;
    }
    return std::max(0.0, 1.0 - s);
}

// Smallest sample rank t >= 1 with P(Bin(kk - 1, m / n) >= t) <= eps,
// capped at m (public function of the profile constants, kk and n).
uint32_t OneSidedT(uint32_t kk, uint32_t m, uint32_t n, double eps) {
    double p = (double)m / n;
    uint32_t t = 1;
    while (BinomTail((int64_t)kk - 1, p, (int64_t)t) > eps && t < m) t++;
    return t;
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

void SendReplyHeader(Transport &user, uint8_t status, uint32_t qid) {
    uint8_t hdr[kReplyHeaderBytes];
    hdr[0] = status;
    memcpy(hdr + 1, &qid, 4);
    user.Send(kPhUser, hdr, sizeof(hdr));
}

bool ExchangePublicCheck(Transport &peer, const PublicCheck &mine) {
    // Frame: user_id u64 | qid u32 | k u32 | half status u8 | material u8
    // | budget u8 | 5 bytes zero.
    auto pack = [](const PublicCheck &c, uint8_t out[kPublicCheckBytes]) {
        memset(out, 0, kPublicCheckBytes);
        memcpy(out, &c.user_id, 8);
        memcpy(out + 8, &c.qid, 4);
        memcpy(out + 12, &c.k, 4);
        out[16] = (uint8_t)c.half;
        out[17] = c.material ? 1 : 0;
        out[18] = c.budget ? 1 : 0;
    };
    auto passes = [](const uint8_t f[kPublicCheckBytes]) {
        return f[16] == kHalfOk && f[17] == 1 && f[18] == 1;
    };
    uint8_t mf[kPublicCheckBytes], pf[kPublicCheckBytes];
    pack(mine, mf);
    peer.Exchange(kPhCheck, mf, kPublicCheckBytes, pf, kPublicCheckBytes);
    // Agreement on (user_id, qid, k) is equality of the first 16 bytes.
    return memcmp(mf, pf, 16) == 0 && passes(mf) && passes(pf);
}

namespace {

std::string MaterialPath(const std::string &qdir, uint32_t qid, uint32_t att) {
    return qdir + "/q" + std::to_string(qid) + "a" + std::to_string(att) + ".bin";
}

// Whether the material file exists and serves qp (its N and class).
bool MaterialServes(const std::string &path, const QueryParams &qp) {
    MaterialFile mat;
    if (!mat.LoadFile(path)) return false;
    return mat.params().N == qp.N && qp.k >= mat.class_kmin() && qp.k <= mat.class_kmax() &&
        memcmp(mat.params().lvl_m, qp.lvl_m, sizeof(qp.lvl_m)) == 0 &&
        memcmp(mat.params().caps, qp.caps, sizeof(qp.caps)) == 0;
}

}  // namespace

ServeResult ServeUserQuery(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t attempts, Transport &user, Transport &peer,
    ServerState &state, QueryStats *st_out, uint32_t *qid_out) {
    // One request per query; p is kept for every attempt of this query.
    uint8_t req[kUserRequestBytes];
    user.Recv(kPhUser, req, sizeof(req));
    return ServeQueryFromReq(
        party, corpus, K, qdir, attempts, req, user, peer, state, st_out, qid_out);
}

ServeResult ServeQueryFromReq(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t attempts, const uint8_t req[kUserRequestBytes],
    Transport &user, Transport &peer, ServerState &state, QueryStats *st_out, uint32_t *qid_out) {
    const uint32_t N = corpus.N();
    uint64_t user_id = 0;
    uint32_t k = 0;
    memcpy(&user_id, req, 8);
    memcpy(&k, req + 8, 4);
    std::vector<uint64_t> p_share(kEmbdim);
    memcpy(p_share.data(), req + 12, (size_t)kEmbdim * 8);
    QueryStats st;
    // This request's qid is the servers' next sequence number; it is
    // consumed below as soon as the public-check exchange completes.
    const uint32_t qid = state.next_qid;
    if (qid_out != nullptr) *qid_out = qid;

    // Public checks, before any profile-dependent step: k must be in the
    // table for this N, every attempt's material for this qid must exist
    // and serve k's class, and the user's budget must cover k. Both
    // servers exchange their verdicts in one fixed-length frame and decide
    // identically, so a check that fails on one side rejects on both and
    // the connection stays in sync.
    PublicCheck chk;
    chk.user_id = user_id;
    chk.qid = qid;
    chk.k = k;
    chk.half = FindProfile(N, k) != nullptr ? kHalfOk : kHalfIllFormed;
    QueryParams qp;
    if (chk.half == kHalfOk) {
        qp = QueryParams::FromProfile(N, k);
        if (g_test_params_hook != nullptr) g_test_params_hook(qid, &qp);
        chk.material = attempts > 0;
        for (uint32_t att = 0; att < attempts && chk.material; att++)
            chk.material = MaterialServes(MaterialPath(qdir, qid, att), qp);
    }
    chk.budget = state.BudgetAllows(user_id, k);
    const bool accepted = ExchangePublicCheck(peer, chk);
    // The exchange completed: the qid is used whatever the outcome (a
    // rejected request may already have opened p - a in a later step).
    state.next_qid++;
    state.handled++;
    if (!accepted) {
        st.k = chk.half == kHalfOk ? k : 0;
        st.rejected = 1;
        st.check_rejected = 1;
        if (st_out) *st_out = st;
        SendReplyHeader(user, kReplyReject, qid);
        fprintf(stderr,
            "[srv%d] q%u rejected at the public checks (half=%d material=%d budget=%d)\n", party,
            qid, (int)chk.half, (int)chk.material, (int)chk.budget);
        return ServeResult::kServed;
    }
    st.k = k;
    std::vector<uint32_t> positions;
    std::vector<uint64_t> payload;
    QueryStatus rc = QueryStatus::kError;
    uint32_t att = 0;
    for (; att < attempts; att++) {
        MaterialFile mat;
        const std::string mpath = MaterialPath(qdir, qid, att);
        if (!mat.LoadFile(mpath)) {
            fprintf(stderr, "cannot load %s\n", mpath.c_str());
            return ServeResult::kFatal;
        }
        st.provisioned_bytes += mat.provisioned_bytes();
        rc = RunQueryAttempt(party, qp, corpus.E_ptr(), corpus.B_ptr(), K, p_share.data(), mat,
            peer, &st, &positions, &payload);
        st.used_bytes += mat.used_bytes();
        // Charged once, when the first attempt's validation passes (the
        // attempt completed or restarted after the gate), also if every
        // attempt later restarts. A rejected query is not charged.
        if (att == 0 && (rc == QueryStatus::kComplete || rc == QueryStatus::kRestart))
            state.Charge(user_id, k);
        if (rc != QueryStatus::kRestart) break;
    }
    if (st_out) *st_out = st;
    if (rc == QueryStatus::kRestart) {
        // Restart-exhausted: a failure status, no payload and no PIR batch;
        // the connection stays open for the next query.
        st.failed = 1;
        st.restarts = (int)att;
        if (st_out) *st_out = st;
        SendReplyHeader(user, kReplyFail, qid);
        fprintf(stderr, "[srv%d] q%u restart-exhausted after %u attempts\n", party, qid, att);
        return ServeResult::kServed;
    }
    if (rc == QueryStatus::kReject) {
        // The attempt stopped at the fixed point; the connection is in
        // sync and the next query can be served.
        SendReplyHeader(user, kReplyReject, qid);
        fprintf(stderr, "[srv%d] q%u rejected at the gate\n", party, qid);
        return ServeResult::kServed;
    }
    if (rc != QueryStatus::kComplete) {
        fprintf(stderr, "query %u failed after %u attempts\n", qid, att);
        return ServeResult::kFatal;
    }
    st.restarts = (int)att;
    fprintf(stderr, "[srv%d] q%u done: e2e=%.1fms\n", party, qid, (double)st.e2e_ns / 1e6);
    // Output round (outside the server-side timing): status byte, then the
    // k payload rows in ascending shuffled-position order (positions are
    // not sent).
    SendReplyHeader(user, kReplyOk, qid);
    user.Send(kPhUser, payload.data(), (size_t)k * 4 * 8);
    if (st_out) *st_out = st;
    return ServeResult::kServed;
}

ServeResult ServeConnection(int party, const CorpusShares &corpus, const uint64_t *K,
    const std::string &qdir, uint32_t nq, uint32_t attempts, PirService *pir, Transport &user,
    Transport &peer, ServerState &state, FILE *statsf) {
    // PIR request cap: the largest class is 1632 buckets of <= 20-bit
    // domains (keys <= 672 B each), about 1 MB; the true length comes from
    // the frame header.
    constexpr size_t kPirCap = 2u << 20;
    std::vector<uint8_t> pir_buf(kPirCap);
    uint8_t req[kUserRequestBytes];
    // One message pump: every incoming frame is a query request or a PIR
    // request. A PIR request is answerable only while the most recent
    // accepted query has no batch answered yet; everything else is refused
    // with a status byte.
    bool have_req = false;
    uint32_t pending_qid = 0, pending_k = 0, pending_idx = 0;
    QueryStats st;  // stats of the pending query
    // st_row_open: an accepted query whose PIR story is still open.
    // st_row_dirty: st holds a query whose row has not been written yet.
    bool st_row_open = false, st_row_dirty = false;
    auto FlushRow = [&]() {
        if (!st_row_dirty) return;
        st_row_dirty = false;
        if (statsf == nullptr || st.k == 0) return;
        fprintf(statsf, "%s\n",
            StatsToJson(st, party, pending_idx, QueryParams::FromProfile(corpus.N(), st.k))
                .c_str());
        fflush(statsf);
    };
    auto RefusePir = [&]() {
        uint8_t refuse = 1;
        user.Send(kPhPir, &refuse, 1);
        fprintf(stderr, "[srv%d] refused PIR batch\n", party);
    };
    while (state.handled < nq || st_row_open || st_row_dirty) {
        if (have_req) {
            FlushRow();  // the previous query's row, if still open
            st = QueryStats();
            pending_idx = state.handled;
            uint32_t qid = 0;
            const ServeResult rc = ServeQueryFromReq(
                party, corpus, K, qdir, attempts, req, user, peer, state, &st, &qid);
            have_req = false;
            if (rc != ServeResult::kServed) return rc;
            // An accepted query opens its PIR story; a rejected or failed
            // one (or any query without a PIR service) is complete
            // immediately.
            st_row_open = st.rejected == 0 && st.failed == 0 && pir != nullptr;
            st_row_dirty = true;
            pending_qid = qid;
            pending_k = st.k;
            if (!st_row_open) FlushRow();
            continue;
        }
        // Wait for one message: the next query request, or a PIR batch.
        size_t pir_len = 0;
        const int got =
            user.RecvEither(kPhUser, req, sizeof(req), kPhPir, pir_buf.data(), kPirCap, &pir_len);
        if (got < 0) {
            // Unparseable frame: it consumes the next qid like any request.
            // The peer gets this qid's public-check frame with all bits 0
            // (so it rejects its request too), the user a reject, and this
            // user connection is closed by the caller.
            FlushRow();
            if (state.handled < nq) {
                PublicCheck bad;  // half = kHalfUnparsable, bits 0
                bad.qid = state.next_qid;
                ExchangePublicCheck(peer, bad);
                state.next_qid++;
                state.handled++;
                SendReplyHeader(user, kReplyReject, bad.qid);
            }
            return ServeResult::kUserClosed;
        }
        if (got == kPhUser) {
            if (state.handled >= nq) return ServeResult::kServed;  // past --queries
            have_req = true;
            continue;
        }
        uint32_t req_qid = 0;
        if (pir_len >= 4) memcpy(&req_qid, pir_buf.data(), 4);
        // Answerable: an accepted query whose batch is still open, named
        // by the request. Anything else is refused.
        if (st_row_open && pir != nullptr && req_qid == pending_qid) {
            int64_t ans_ns = 0, bytes_out = 0;
            pir->AnswerFrom(pir_buf.data(), pir_len, pending_k, user, &ans_ns, &bytes_out);
            st.pir_answer_ns = ans_ns;
            st.pir_req_bytes = (int64_t)pir_len;
            st.pir_ans_bytes = bytes_out;
            fprintf(stderr, "[srv%d] PIR batch of q%u answered in %.1f ms\n", party, pending_qid,
                (double)ans_ns / 1e6);
            st_row_open = false;
            FlushRow();
        } else {
            RefusePir();
        }
    }
    return ServeResult::kServed;
}

std::string StatsToJson(
    const QueryStats &st, int party, uint32_t query_idx, const QueryParams &qp) {
    JsonLine j;
    j.Add("party", (int64_t)party);
    j.Add("query", (int64_t)query_idx);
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
