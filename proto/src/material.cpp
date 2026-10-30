// Per-attempt preprocessing material: parameter resolution, key counts,
// byte layout and the mmap reader.

#include "material.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace p2rag {

namespace {

constexpr size_t kMaterialHeader = 256;
// Words per shuffled element: composite key, index, K0, K1.
constexpr size_t kElemWords = 4;

size_t Align8(size_t x) {
    return (x + 7) / 8 * 8;
}

}  // namespace

uint32_t PivotSlots(int type) {
    switch (type) {
        case kLvlP1: return 1;
        case kLvlP2: return 2;
        default: return 0;
    }
}

uint64_t CandStride(int type, uint32_t m) {
    switch (type) {
        case kLvlP1: return 1;
        case kLvlP2: return 2;
        default: return m;  // F: every sample slot
    }
}

QueryParams QueryParams::FromProfile(uint32_t N, uint32_t k) {
    const SelProfileEntry *e = FindProfile(N, k);
    if (e == nullptr) {
        fprintf(stderr,
            "no selection profile for N=%u k=%u: refusing to invent one "
            "(profiles are fixed public constants)\n",
            N, k);
        exit(1);
    }
    QueryParams p;
    p.N = N;
    p.k = k;
    for (int l = 0; l < 3; l++) {
        p.lvl_type[l] = e->type[l];
        p.lvl_m[l] = e->m[l];
        p.caps[l] = e->caps[l];
    }
    p.eps = e->eps;
    p.z = e->z;
    return p;
}

MaterialCounts MaterialCounts::For(const QueryParams &p) {
    MaterialCounts c;
    for (int l = 0; l < 3; l++) {
        const uint64_t m = p.lvl_m[l], in = p.LevelIn(l);
        c.n_samp_keys[l] = (size_t)(m * (m - 1) / 2);
        c.n_cand_keys[l] = (size_t)((in - m) * CandStride(p.lvl_type[l], m));
    }
    c.n_final_keys = (size_t)p.F() * (p.F() - 1) / 2;
    c.n_valid_keys = (size_t)2 * (kEmbdim + 1);
    return c;
}

MaterialLayout MaterialLayoutFor(const QueryParams &p, int party) {
    MaterialLayout l;
    const size_t ke = KeyEntryBytes(p.InBits());
    MaterialCounts c = MaterialCounts::For(p);
    l.off_header = 0;
    l.off_a = kMaterialHeader;
    l.off_ba = l.off_a + kEmbdim * 8;
    l.shuf_bytes = Align8(3 * kElemWords * (size_t)p.N * 8 + (size_t)p.N * 4);
    l.off_shuf = l.off_ba + Align8((size_t)p.N * 8);
    l.off_pos_masks = l.off_shuf + l.shuf_bytes;
    size_t off = l.off_pos_masks + Align8((size_t)p.N * 8);
    for (int lvl = 0; lvl < 3; lvl++) {
        l.off_l_piv[lvl] = off;
        off += Align8((size_t)PivotSlots(p.lvl_type[lvl]) * 8);
        l.off_l_cm[lvl] = off;
        off += lvl == 0 ? 0 : Align8((size_t)p.LevelIn(lvl) * 8);
        l.off_l_skeys[lvl] = off;
        off += c.n_samp_keys[lvl] * ke;
        l.off_l_ckeys[lvl] = off;
        off += c.n_cand_keys[lvl] * ke;
    }
    l.off_f_masks = off;
    off += Align8((size_t)p.F() * 8);
    l.off_f_keys = off;
    off += c.n_final_keys * ke;
    l.off_valid_keys = off;
    off += c.n_valid_keys * DcfKeyBytesW(64);
    l.off_valid_c = off;
    off += Align8((size_t)(kEmbdim + 1) * 4);
    l.off_valid_sa = off;
    off += 8;
    l.off_valid_r = off;
    off += 8;
    l.total = off;
    (void)party;
    return l;
}

MaterialFile::~MaterialFile() {
    if (base_ != nullptr) munmap(base_, map_len_);
    if (fd_ >= 0) close(fd_);
}

bool MaterialFile::LoadFile(const std::string &path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    struct stat sb;
    if (fstat(fd_, &sb) != 0 || sb.st_size < (off_t)kMaterialHeader) {
        fprintf(stderr, "bad query material %s\n", path.c_str());
        return false;
    }
    MaterialHeader h = {};
    if (pread(fd_, &h, sizeof(h), 0) != (int)sizeof(h)) return false;
    if (h.magic != kMaterialMagic || h.version != kMaterialVersion) {
        fprintf(stderr, "bad query material magic/version in %s\n", path.c_str());
        return false;
    }
    p_.N = h.N;
    // k is the class-representative k of the generation; pools and layout
    // do not depend on it.
    p_.k = h.kmin;
    kmin_ = h.kmin;
    kmax_ = h.kmax;
    qid_ = h.qid;
    attempt_ = h.attempt;
    party_ = h.party;
    for (int l = 0; l < 3; l++) {
        p_.lvl_type[l] = (int)h.lvl_type[l];
        p_.lvl_m[l] = h.lvl_m[l];
        p_.caps[l] = h.caps[l];
    }
    p_.eps = h.eps;
    p_.z = h.z;
    lay_ = MaterialLayoutFor(p_, (int)h.party);
    c_ = MaterialCounts::For(p_);
    map_len_ = lay_.total;
    if ((size_t)sb.st_size < map_len_) {
        fprintf(stderr, "query material truncated: %s\n", path.c_str());
        return false;
    }
    base_ = (uint8_t *)mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (base_ == MAP_FAILED) {
        base_ = nullptr;
        fprintf(stderr, "cannot mmap %s\n", path.c_str());
        return false;
    }
    a_share = (const uint64_t *)(base_ + lay_.off_a);
    ba_share = (const uint64_t *)(base_ + lay_.off_ba);
    shuf = (const uint64_t *)(base_ + lay_.off_shuf);
    shuf_pi = (const uint32_t *)(base_ + lay_.off_shuf + 3 * kElemWords * (size_t)p_.N * 8);
    pos_masks = (const uint64_t *)(base_ + lay_.off_pos_masks);
    for (int l = 0; l < 3; l++) {
        l_piv[l] = (const uint64_t *)(base_ + lay_.off_l_piv[l]);
        l_cm[l] = (const uint64_t *)(base_ + lay_.off_l_cm[l]);
    }
    f_masks = (const uint64_t *)(base_ + lay_.off_f_masks);
    used_bytes_ = 0;
    return true;
}

bool MaterialFile::LoadFileFor(const std::string &path, uint32_t qid, uint32_t attempt, int party) {
    if (!LoadFile(path)) return false;
    if (qid_ != qid || attempt_ != attempt || party_ != (uint32_t)party) {
        fprintf(stderr, "query material %s names qid %u attempt %u party %u, want %u/%u/%d\n",
            path.c_str(), qid_, attempt_, party_, qid, attempt, party);
        return false;
    }
    return true;
}

}  // namespace p2rag
