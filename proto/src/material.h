// Per-attempt preprocessing material: the query parameters it is keyed to,
// the byte layout of one server's material file, and the mmap reader.
//
// The material is a single file per server per attempt
// (<dir>/s<party>/q<qid>a<attempt>.bin): dot-product correlations, the
// shuffle section, every mask pool and DCF key pool of the selection levels
// and the final stage, and the query-validity section (the interval keys,
// constants and norm-correlation shares of the malicious-user gate).
// Every value derives from the dealer seed under the p2rag-query domain,
// so each attempt is an independent draw.
//
// The material depends only on (N, the profile class of the generation k,
// qid, attempt): the header records the class bounds kmin/kmax, and the
// servers accept any request k inside them, so a deployment can
// pre-generate one attempt file per class and serve every k of that class
// with it.

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <string>

#include "common.h"
#include "dcf_wrap.h"
#include "profiles.h"
#include "transport.h"

namespace p2rag {

// Selection parameters of one query, resolved from the profile table.
struct QueryParams {
    uint32_t N = 0, k = 0;
    int lvl_type[3] = {kLvlP1, kLvlP2, kLvlF};
    uint32_t lvl_m[3] = {0, 0, 0};
    uint32_t caps[3] = {0, 0, 0};
    double eps = 3e-3, z = 3.0;

    // Resolves the profile for (N, k); exits loudly when the table has no
    // entry (the dealer and the servers must both fail, never tune).
    static QueryParams FromProfile(uint32_t N, uint32_t k);
    uint32_t LevelIn(uint32_t lvl) const {
        return lvl == 0 ? N : caps[lvl - 1];
    }
    uint32_t F() const {
        return caps[2];
    }
    int IdxBits() const {
        return CeilLog2(N);
    }
    int InBits() const {
        return kScoreBits + IdxBits();
    }  // 34 + b
};

// Number of DCF keys per pool (provisioned). The validity pool is separate
// because its keys are plain 64-bit interval indicators, one pair per
// coordinate plus one pair for the norm.
struct MaterialCounts {
    size_t n_samp_keys[3] = {0, 0, 0};  // m(m-1)/2 per level
    size_t n_cand_keys[3] = {0, 0, 0};  // P1: in-m; P2: 2(in-m); F: (in-m)m
    size_t n_final_keys = 0;            // F(F-1)/2
    size_t n_valid_keys = 0;            // 2(m + 1) interval indicators
    static MaterialCounts For(const QueryParams &p);
    // Comparison keys of the selection (the simulator's prov_keys).
    size_t selection_keys() const {
        return n_samp_keys[0] + n_samp_keys[1] + n_samp_keys[2] + n_cand_keys[0] + n_cand_keys[1] +
            n_cand_keys[2] + n_final_keys;
    }
    size_t total_keys() const {
        return selection_keys() + n_valid_keys;
    }
};

// Bytes of one stored comparison-key entry (opaque compact fss key + the
// 4-byte high-part share of the domain mask).
inline size_t KeyEntryBytes(int in_bits) {
    return DcfKeyBytesW(in_bits) + 4;
}

// Pivot slots per level type: P1 = 1, P2 = 2, F = 0.
uint32_t PivotSlots(int type);
// Candidate keys per non-sample slot per level type.
uint64_t CandStride(int type, uint32_t m);

// Canonical index of pair (a, b) with a < b < M.
inline size_t PairIdx(size_t a, size_t b, size_t M) {
    return a * M - a * (a + 1) / 2 + (b - a - 1);
}

// Byte layout of one server's per-attempt material (party-dependent in the
// shuffle section).
struct MaterialLayout {
    size_t off_header, off_a, off_ba, off_shuf, off_pos_masks, total;
    size_t shuf_bytes = 0;
    size_t off_l_piv[3] = {0, 0, 0};    // pivot-slot masks (P levels only)
    size_t off_l_cm[3] = {0, 0, 0};     // compact-slot masks (levels >= 2)
    size_t off_l_skeys[3] = {0, 0, 0};  // sample all-pairs keys
    size_t off_l_ckeys[3] = {0, 0, 0};  // candidate comparison keys
    size_t off_f_masks = 0, off_f_keys = 0;
    size_t off_valid_keys = 0;  // 2(m+1) plain 64-bit interval keys
    size_t off_valid_c = 0;     // m+1 wrap-constant shares (Z_{2^32})
    size_t off_valid_sa = 0;    // share of sum a_n^2 (u64)
    size_t off_valid_r = 0;     // share of the norm-opening mask r (u64)
};
MaterialLayout MaterialLayoutFor(const QueryParams &p, int party);

// Fixed-size material header (written by the dealer, parsed by the reader).
// kmin/kmax are the profile-class bounds of the generation k: the material
// serves every k in [kmin, kmax].
constexpr uint32_t kMaterialMagic = 0x5032524D;  // "P2RM"
constexpr uint32_t kMaterialVersion = 3;
struct MaterialHeader {
    uint32_t magic, version, N, kmin, kmax, party, n_levels, b_bits, in_bits, qid, attempt;
    uint32_t lvl_type[3], lvl_m[3], caps[3];
    uint32_t rsv1[7];
    double eps, z;
};

// mmap-backed per-attempt material with consuming cursors and used-byte
// accounting per category.
class MaterialFile {
public:
    MaterialFile() = default;
    ~MaterialFile();
    MaterialFile(const MaterialFile &) = delete;
    MaterialFile &operator=(const MaterialFile &) = delete;

    bool LoadFile(const std::string &path);  // false if missing
    // LoadFile plus a header check: the file must name exactly this qid,
    // attempt and party (a renamed or copied file is refused).
    bool LoadFileFor(const std::string &path, uint32_t qid, uint32_t attempt, int party);
    // The material's own parameters. k is the class-representative k the
    // dealer generated for (layout and pools do not depend on k); the
    // request's k must lie in the material's class, which the caller
    // checks via class kmin/kmax.
    const QueryParams &params() const {
        return p_;
    }
    uint32_t class_kmin() const {
        return kmin_;
    }
    uint32_t class_kmax() const {
        return kmax_;
    }
    uint32_t qid() const {
        return qid_;
    }
    uint32_t attempt() const {
        return attempt_;
    }

    // Raw pool views.
    const uint64_t *a_share = nullptr;    // m words (dot product)
    const uint64_t *ba_share = nullptr;   // N words
    const uint64_t *shuf = nullptr;       // party-dependent block
    const uint32_t *shuf_pi = nullptr;    // this server's permutation (N u32)
    const uint64_t *pos_masks = nullptr;  // N (level-1 z masks, shares)
    const uint64_t *l_piv[3] = {nullptr, nullptr, nullptr};
    const uint64_t *l_cm[3] = {nullptr, nullptr, nullptr};
    const uint64_t *f_masks = nullptr;
    const uint8_t *l_skeys(int lvl) const {
        return base_ + lay_.off_l_skeys[lvl];
    }
    const uint8_t *l_ckeys(int lvl) const {
        return base_ + lay_.off_l_ckeys[lvl];
    }
    const uint8_t *f_keys() const {
        return base_ + lay_.off_f_keys;
    }
    // Validity section: keys interleaved per coordinate as (U_n, L_n) for
    // n = 0..m-1, then the norm pair (U = r + T + 1, L = r).
    const uint8_t *valid_keys() const {
        return base_ + lay_.off_valid_keys;
    }
    const uint32_t *valid_c() const {
        return (const uint32_t *)(base_ + lay_.off_valid_c);
    }
    uint64_t valid_sa() const {
        uint64_t v;
        memcpy(&v, base_ + lay_.off_valid_sa, 8);
        return v;
    }
    uint64_t valid_r() const {
        uint64_t v;
        memcpy(&v, base_ + lay_.off_valid_r, 8);
        return v;
    }
    const MaterialLayout &layout() const {
        return lay_;
    }

    // Used-byte accounting: call Consume* once per item actually touched.
    void ConsumeKeys(size_t n) {
        used_bytes_ += n * KeyEntryBytes(p_.InBits());
    }
    void ConsumeMasks(size_t n) {
        used_bytes_ += n * 8;
    }
    void ConsumeShuf() {
        used_bytes_ += lay_.shuf_bytes;
    }
    void ConsumeDot() {
        used_bytes_ += (size_t)p_.N * 8 + (size_t)kEmbdim * 8;
    }
    void ConsumeValidity() {
        used_bytes_ += c_.n_valid_keys * DcfKeyBytesW(64) + (size_t)(kEmbdim + 1) * 4 + 2 * 8;
    }
    size_t provisioned_bytes() const {
        return lay_.total;
    }
    size_t used_bytes() const {
        return used_bytes_;
    }

private:
    uint8_t *base_ = nullptr;
    size_t map_len_ = 0;
    int fd_ = -1;
    QueryParams p_{};
    uint32_t kmin_ = 0, kmax_ = 0, qid_ = 0, attempt_ = 0, party_ = 0;
    MaterialLayout lay_{};
    MaterialCounts c_{};
    size_t used_bytes_ = 0;
};

}  // namespace p2rag
