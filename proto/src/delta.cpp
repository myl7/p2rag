// P2RAG delta protocol: shuffle-then-reveal selection (spec_retrieval_
// selection.md).
//
// Correctness-critical conventions:
// - The compared value is the composite key w_j = u_j * 2^b + j, formed
//   locally before the shuffle (S0 adds j; pre-shuffle positions are
//   public). All keys are distinct, so c = 1{w_first >= w_second} always
//   means "first ranks above second" and pair orientation is irrelevant.
// - All branch decisions depend only on public data (opened masked values,
//   opened ranks/counts, the fixed profile), never on secret shares.

#include "delta.h"

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include "dealer.h"
#include "dcf_wrap.h"
#include "prng.h"

namespace p2rag {

bool g_delta_debug = false;
void DeltaDebugCheck(bool ok, const char* what) {
  if (!g_delta_debug || ok) return;
  fprintf(stderr, "[delta invariant VIOLATED] %s\n", what);
  abort();
}

namespace {

constexpr uint32_t kDeltaMagic = 0x44523250;  // "P2RD"
constexpr uint32_t kDeltaVersion = 2;
constexpr size_t kDeltaHeader = 256;
// Words per shuffled element: composite key, index, K0, K1.
constexpr size_t kElemWords = 4;

#include "retrieval_profiles.inc"

size_t Align8(size_t x) { return (x + 7) / 8 * 8; }

struct DHeader {
  uint32_t magic, version, N, k, variant, party, prg, n_levels, b_bits,
      in_bits, rsv0;
  uint32_t lvl_type[3], lvl_m[3], caps[3];
  uint32_t rsv1[8];
  double eps, z;
};

// Pivot slots per level type: P1 = 1, P2 = 2, F = 0.
uint32_t PivotSlots(int type) {
  switch (type) {
    case kLvlP1: return 1;
    case kLvlP2: return 2;
    default: return 0;
  }
}

// Candidate keys per non-sample slot per level type.
uint64_t CandStride(int type, uint32_t m) {
  switch (type) {
    case kLvlP1: return 1;
    case kLvlP2: return 2;
    default: return m;  // F: every sample slot
  }
}

// Slot mask of level lvl: level 1's slots are the shuffled positions
// (position masks); later levels use their compact-slot masks.
inline const uint64_t& SlotMask(const std::vector<uint64_t>* lc,
                                const std::vector<uint64_t>& pos, int lvl,
                                uint32_t i) {
  return lvl == 0 ? pos[i] : lc[lvl][i];
}

}  // namespace

size_t SelProfileCount() {
  return sizeof(kSelProfiles) / sizeof(kSelProfiles[0]);
}
const SelProfileEntry* SelProfiles() { return kSelProfiles; }

const SelProfileEntry* DeltaFindProfile(uint32_t N, uint32_t k, int variant) {
  for (size_t i = 0; i < SelProfileCount(); i++) {
    const SelProfileEntry& e = kSelProfiles[i];
    if (e.N == N && (int)e.variant == variant && k >= e.kmin && k <= e.kmax)
      return &e;
  }
  return nullptr;
}

DeltaParams DeltaParams::FromProfile(uint32_t N, uint32_t k, int variant) {
  const SelProfileEntry* e = DeltaFindProfile(N, k, variant);
  if (e == nullptr) {
    fprintf(stderr,
            "no selection profile for N=%u k=%u variant=%d: refusing to "
            "invent one (profiles are fixed public constants)\n",
            N, k, variant);
    exit(1);
  }
  DeltaParams p;
  p.N = N;
  p.k = k;
  p.variant = variant;
  for (int l = 0; l < 3; l++) {
    p.lvl_type[l] = e->type[l];
    p.lvl_m[l] = e->m[l];
    p.caps[l] = e->caps[l];
  }
  p.eps = e->eps;
  p.z = e->z;
  return p;
}

DeltaCounts DeltaCounts::For(const DeltaParams& p) {
  DeltaCounts c;
  for (int l = 0; l < 3; l++) {
    const uint64_t m = p.lvl_m[l], in = p.LevelIn(l);
    c.n_samp_keys[l] = (size_t)(m * (m - 1) / 2);
    c.n_cand_keys[l] = (size_t)((in - m) * CandStride(p.lvl_type[l], m));
  }
  c.n_final_keys = (size_t)p.F() * (p.F() - 1) / 2;
  return c;
}

DeltaLayout DeltaLayoutFor(const DeltaParams& p, int party) {
  DeltaLayout l;
  const size_t ke = DeltaKeyEnt(p.InBits());
  DeltaCounts c = DeltaCounts::For(p);
  l.off_header = 0;
  l.off_a = kDeltaHeader;
  l.off_ba = l.off_a + kEmbdim * 8;
  l.shuf_bytes =
      Align8(3 * kElemWords * (size_t)p.N * 8 + (size_t)p.N * 4);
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
  l.total = off;
  (void)party;
  return l;
}

DeltaMaterial::~DeltaMaterial() {
  if (base_ != nullptr) munmap(base_, map_len_);
  if (fd_ >= 0) close(fd_);
}

bool DeltaMaterial::LoadFile(const std::string& path) {
  fd_ = open(path.c_str(), O_RDONLY);
  if (fd_ < 0) return false;
  struct stat sb;
  if (fstat(fd_, &sb) != 0 || sb.st_size < (off_t)kDeltaHeader) {
    fprintf(stderr, "bad delta material %s\n", path.c_str());
    return false;
  }
  DHeader h = {};
  if (pread(fd_, &h, sizeof(h), 0) != (int)sizeof(h)) return false;
  if (h.magic != kDeltaMagic || h.version != kDeltaVersion) {
    fprintf(stderr, "bad delta material magic/version in %s\n", path.c_str());
    return false;
  }
  p_.N = h.N;
  p_.k = h.k;
  p_.variant = (int)h.variant;
  for (int l = 0; l < 3; l++) {
    p_.lvl_type[l] = (int)h.lvl_type[l];
    p_.lvl_m[l] = h.lvl_m[l];
    p_.caps[l] = h.caps[l];
  }
  p_.eps = h.eps;
  p_.z = h.z;
  p_.prg = (int)h.prg;
  lay_ = DeltaLayoutFor(p_, (int)h.party);
  map_len_ = lay_.total;
  if ((size_t)sb.st_size < map_len_) {
    fprintf(stderr, "delta material truncated: %s\n", path.c_str());
    return false;
  }
  base_ = (uint8_t*)mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (base_ == MAP_FAILED) {
    base_ = nullptr;
    fprintf(stderr, "cannot mmap %s\n", path.c_str());
    return false;
  }
  a_share = (const uint64_t*)(base_ + lay_.off_a);
  ba_share = (const uint64_t*)(base_ + lay_.off_ba);
  shuf = (const uint64_t*)(base_ + lay_.off_shuf);
  shuf_pi = (const uint32_t*)(base_ + lay_.off_shuf +
                              3 * kElemWords * (size_t)p_.N * 8);
  pos_masks = (const uint64_t*)(base_ + lay_.off_pos_masks);
  for (int l = 0; l < 3; l++) {
    l_piv[l] = (const uint64_t*)(base_ + lay_.off_l_piv[l]);
    l_cm[l] = (const uint64_t*)(base_ + lay_.off_l_cm[l]);
  }
  f_masks = (const uint64_t*)(base_ + lay_.off_f_masks);
  used_bytes_ = 0;
  return true;
}

namespace {

void GenKeyPairs(uint8_t* k0s, uint8_t* k1s, size_t base, size_t n,
                 const uint64_t* rho, const uint8_t pool_seed[16],
                 int in_bits) {
  // Generates keys [base, base+n) into k0s/k1s (n * DeltaKeyEnt each), using
  // stream offsets keyed by the absolute index so any chunking is
  // deterministic.
  const size_t ke = DeltaKeyEnt(in_bits);
  const uint64_t mask_dom = (in_bits >= 63) ? ~0ull : ((1ull << (in_bits + 1)) - 1);
  const uint64_t mask_low = (1ull << in_bits) - 1;
#pragma omp parallel
  {
    PrfStream prf(pool_seed);
#pragma omp for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; i++) {
      uint8_t seeds[32];
      prf.Bytes((uint64_t)(base + (size_t)i) * 32, 32, seeds);
      uint64_t r = rho[base + (size_t)i] & mask_dom;
      uint32_t rhoH = (uint32_t)(r >> in_bits);
      uint64_t rhoL = r & mask_low;
      uint32_t beta = rhoH ? 0xffffffffu : 1u;
      uint8_t* k0 = k0s + (size_t)i * ke;
      uint8_t* k1 = k1s + (size_t)i * ke;
      DcfGenW(in_bits, rhoL, beta, (const uint8_t(*)[16])seeds, k0, k1);
      uint32_t h0;
      memcpy(&h0, seeds + 16, 4);
      memcpy(k0 + DcfKeyBytesW(in_bits), &h0, 4);
      uint32_t h1 = rhoH - h0;
      memcpy(k1 + DcfKeyBytesW(in_bits), &h1, 4);
    }
  }
}

// Streaming pool writer: chunked generation + immediate pwrite so peak RAM
// stays at two chunk buffers regardless of pool size.
void WriteKeyPool(int fd0, int fd1, size_t off0, size_t n,
                  const uint64_t* rho, const uint8_t pool_seed[16],
                  size_t* peak_bytes, int in_bits) {
  constexpr size_t kChunk = 1 << 16;
  const size_t ke = DeltaKeyEnt(in_bits);
  // Buffers sized to the smaller of the chunk and the pool: std::vector
  // zero-initializes, and a fixed 64K-key chunk is ~200 MB at the wide
  // key sizes, which dwarfed small-N dealer passes.
  const size_t cap = std::min(kChunk, n);
  if (cap == 0) return;
  std::vector<uint8_t> c0(cap * ke), c1(cap * ke);
  *peak_bytes = std::max(*peak_bytes, 2 * c0.size());
  for (size_t base = 0; base < n; base += kChunk) {
    size_t cnt = std::min(kChunk, n - base);
    GenKeyPairs(c0.data(), c1.data(), base, cnt, rho, pool_seed, in_bits);
    ssize_t rc;
    rc = pwrite(fd0, c0.data(), cnt * ke, (off_t)(off0 + base * ke));
    rc = pwrite(fd1, c1.data(), cnt * ke, (off_t)(off0 + base * ke));
    (void)rc;
  }
}

void PwriteAll(int fd, const void* buf, size_t len, size_t off) {
  const uint8_t* p = (const uint8_t*)buf;
  size_t done = 0;
  while (done < len) {
    ssize_t rc = pwrite(fd, p + done, len - done, (off_t)(off + done));
    if (rc <= 0) {
      fprintf(stderr, "pwrite failed: %s\n", strerror(errno));
      exit(1);
    }
    done += (size_t)rc;
  }
}

void RandPerm(uint32_t n, const uint8_t seed[16],
              std::vector<uint32_t>* pi) {
  uint8_t sd[16];
  PrfStream(seed).Bytes(0, 16, sd);
  uint64_t sd64[2];
  memcpy(sd64, sd, 16);
  std::mt19937_64 rng(sd64[0] ^ (sd64[1] << 21));
  pi->resize(n);
  std::iota(pi->begin(), pi->end(), 0u);
  for (uint32_t i = n; i > 1; i--) {
    uint32_t j = (uint32_t)(rng() % i);
    std::swap((*pi)[i - 1], (*pi)[j]);
  }
}

// Uniform masks over Z_{2^(in_bits+1)}.
void MaskPool(const uint8_t seed[16], uint32_t label, size_t n, int in_bits,
              std::vector<uint64_t>* vals) {
  uint8_t sub[16];
  PrfStream::DeriveKey(seed, label, sub);
  vals->resize(n);
  if (n > 0) PrfStream(sub).Bytes(0, n * 8, (uint8_t*)vals->data());
  const uint64_t mask =
      (in_bits >= 63) ? ~0ull : ((1ull << (in_bits + 1)) - 1);
  for (auto& v : *vals) v &= mask;
}

}  // namespace

void DealerDelta(const std::string& dir, const DeltaParams& p, uint32_t qid,
                 uint32_t attempt, const uint8_t base_seed[16],
                 double* gen_seconds) {
  // Every pool and both shuffle permutations below derive from a
  // (seed, qid, attempt)-bound subkey ("delta-qa"), so a restart gets
  // fresh masks and a fresh shuffle (independent overflow), and two
  // queries never share position masks or permutations (cross-query
  // difference leakage).
  uint8_t seed[16];
  {
    uint8_t dom[16];
    PrfStream::DeriveKey(base_seed, 0xDA9A, dom);
    PrfStream(dom).Bytes(((uint64_t)qid * 64 + attempt) * 16, 16, seed);
  }
  const int in_bits = p.InBits();
  const uint64_t mask_dom =
      (in_bits >= 63) ? ~0ull : ((1ull << (in_bits + 1)) - 1);
  // Profile sanity: each level's input capacity must at least hold its
  // sample (true for every table profile; forced test capacities too).
  for (int lvl = 1; lvl < 3; lvl++)
    if (p.LevelIn(lvl) < p.lvl_m[lvl]) {
      fprintf(stderr,
              "invalid params: level %d input cap %u < sample %u\n", lvl,
              p.LevelIn(lvl), p.lvl_m[lvl]);
      exit(1);
    }
  int64_t t0 = NowNs();
  SetupMeta meta = LoadSetupMeta(dir);
  EnsureDcfInit(meta);
  const uint32_t N = p.N;
  DeltaCounts c = DeltaCounts::For(p);
  DeltaLayout lay = DeltaLayoutFor(p, 0);
  uint8_t sub[16];

  // Streaming: two pre-sized files; only small sections and one chunk of
  // keys per pool ever live in RAM.
  char path0[512], path1[512];
  snprintf(path0, sizeof(path0), "%s/s0/d%ua%u.bin", dir.c_str(), qid,
           attempt);
  snprintf(path1, sizeof(path1), "%s/s1/d%ua%u.bin", dir.c_str(), qid,
           attempt);
  int fd0 = open(path0, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  int fd1 = open(path1, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd0 < 0 || fd1 < 0) {
    fprintf(stderr, "cannot create delta material files\n");
    exit(1);
  }
  if (ftruncate(fd0, (off_t)lay.total) != 0 ||
      ftruncate(fd1, (off_t)lay.total) != 0) {
    fprintf(stderr, "cannot size delta material files\n");
    exit(1);
  }
  size_t peak_bytes = 0;
  DHeader h = {};
  h.magic = kDeltaMagic;
  h.version = kDeltaVersion;
  h.N = N;
  h.k = p.k;
  h.variant = (uint32_t)p.variant;
  h.n_levels = 3;
  h.b_bits = (uint32_t)p.IdxBits();
  h.in_bits = (uint32_t)in_bits;
  h.prg = (uint32_t)p.prg;
  h.eps = p.eps;
  h.z = p.z;
  for (int l = 0; l < 3; l++) {
    h.lvl_type[l] = (uint32_t)p.lvl_type[l];
    h.lvl_m[l] = p.lvl_m[l];
    h.caps[l] = p.caps[l];
  }
  h.party = 0;
  PwriteAll(fd0, &h, sizeof(h), 0);
  h.party = 1;
  PwriteAll(fd1, &h, sizeof(h), 0);

  // Mask pools (full values kept for key derivation; shares per party).
  std::vector<uint64_t> pos, fm;
  std::vector<uint64_t> lp[3], lc[3];
  MaskPool(seed, 0xA0, N, in_bits, &pos);
  for (int lvl = 0; lvl < 3; lvl++) {
    MaskPool(seed, (uint32_t)(0xA1 + 2 * lvl), PivotSlots(p.lvl_type[lvl]),
             in_bits, &lp[lvl]);
    if (lvl > 0)
      MaskPool(seed, (uint32_t)(0xA7 + lvl), p.LevelIn(lvl), in_bits,
               &lc[lvl]);
  }
  MaskPool(seed, 0xA9, p.F(), in_bits, &fm);
  // Shuffle correlations.
  const size_t V4 = kElemWords * (size_t)N;
  std::vector<uint64_t> A1(V4), R1(V4), A2(V4), R2(V4), B1(V4), B2(V4);
  std::vector<uint32_t> pi0, pi1;
  {
    PrfStream::DeriveKey(seed, 0xB0, sub);
    PrfStream st(sub);
    st.Bytes(0, V4 * 8, (uint8_t*)A1.data());
    st.Bytes(V4 * 8, V4 * 8, (uint8_t*)R1.data());
    st.Bytes(2 * V4 * 8, V4 * 8, (uint8_t*)A2.data());
    st.Bytes(3 * V4 * 8, V4 * 8, (uint8_t*)R2.data());
  }
  {
    uint8_t s0[16], s1k[16];
    PrfStream::DeriveKey(seed, 0xB1, s0);
    PrfStream::DeriveKey(seed, 0xB2, s1k);
    RandPerm(N, s0, &pi0);
    RandPerm(N, s1k, &pi1);
  }
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < (int64_t)N; i++) {
    uint32_t src0 = pi0[i], src1 = pi1[i];
    for (size_t w = 0; w < kElemWords; w++) {
      B1[kElemWords * (size_t)i + w] =
          A1[kElemWords * (size_t)src0 + w] - R1[kElemWords * (size_t)i + w];
      B2[kElemWords * (size_t)i + w] =
          A2[kElemWords * (size_t)src1 + w] - R2[kElemWords * (size_t)i + w];
    }
  }
  {
    // Party 0 block [B1|A2|R2|pi0]; party 1 [A1|R1|B2|pi1].
    std::vector<uint64_t> blk0(3 * V4 + (N + 1) / 2 + 1);
    std::vector<uint64_t> blk1(blk0.size());
    memcpy(blk0.data(), B1.data(), V4 * 8);
    memcpy(blk0.data() + V4, A2.data(), V4 * 8);
    memcpy(blk0.data() + 2 * V4, R2.data(), V4 * 8);
    memcpy((uint8_t*)blk0.data() + 3 * V4 * 8, pi0.data(), (size_t)N * 4);
    memcpy(blk1.data(), A1.data(), V4 * 8);
    memcpy(blk1.data() + V4, R1.data(), V4 * 8);
    memcpy(blk1.data() + 2 * V4, B2.data(), V4 * 8);
    memcpy((uint8_t*)blk1.data() + 3 * V4 * 8, pi1.data(), (size_t)N * 4);
    peak_bytes = std::max(peak_bytes, 2 * blk0.size() * 8);
    PwriteAll(fd0, blk0.data(), lay.shuf_bytes, lay.off_shuf);
    PwriteAll(fd1, blk1.data(), lay.shuf_bytes, lay.off_shuf);
  }

  // Dot correlations [a] and [Ba] (same construction as beta).
  std::vector<uint64_t> a0(kEmbdim), a1(kEmbdim), avec(kEmbdim);
  {
    PrfStream::DeriveKey(seed, 0xC0, sub);
    PrfStream st(sub);
    st.Bytes(0, kEmbdim * 8, (uint8_t*)a0.data());
    st.Bytes(kEmbdim * 8, kEmbdim * 8, (uint8_t*)a1.data());
  }
  for (int t = 0; t < kEmbdim; t++) avec[t] = a0[t] + a1[t];
  PwriteAll(fd0, a0.data(), kEmbdim * 8, lay.off_a);
  PwriteAll(fd1, a1.data(), kEmbdim * 8, lay.off_a);
  std::vector<uint64_t> ba0(N), ba1(N);
  {
#pragma omp parallel
    {
      std::vector<uint64_t> lb0(kEmbdim), lb1(kEmbdim);
      PrfStream s0(meta.seed_b0), s1(meta.seed_b1);
#pragma omp for schedule(static)
      for (int64_t j = 0; j < (int64_t)N; j++) {
        s0.Bytes((uint64_t)j * kEmbdim * 8, kEmbdim * 8,
                 (uint8_t*)lb0.data());
        s1.Bytes((uint64_t)j * kEmbdim * 8, kEmbdim * 8,
                 (uint8_t*)lb1.data());
        uint64_t acc0 = 0, acc1 = 0;
        for (int t = 0; t < kEmbdim; t++) {
          acc0 += lb0[t] * avec[t];
          acc1 += lb1[t] * avec[t];
        }
        ba0[j] = acc0;
        ba1[j] = acc1;
      }
    }
  }
  peak_bytes = std::max(peak_bytes, 2 * ba0.size() * 8);
  PwriteAll(fd0, ba0.data(), (size_t)N * 8, lay.off_ba);
  PwriteAll(fd1, ba1.data(), (size_t)N * 8, lay.off_ba);

  // Mask share sections: share splits derived from one PRG stream. Pools
  // in order: pos, lp[0..2], lc[1..2], f.
  {
    const std::vector<uint64_t>* pools[7] = {&pos, &lp[0], &lp[1], &lp[2],
                                             &lc[1], &lc[2], &fm};
    const size_t ns[7] = {(size_t)N,
                          (size_t)PivotSlots(p.lvl_type[0]),
                          (size_t)PivotSlots(p.lvl_type[1]),
                          (size_t)PivotSlots(p.lvl_type[2]),
                          (size_t)p.LevelIn(1),
                          (size_t)p.LevelIn(2),
                          (size_t)p.F()};
    const size_t offs[7] = {lay.off_pos_masks, lay.off_l_piv[0],
                            lay.off_l_piv[1], lay.off_l_piv[2],
                            lay.off_l_cm[1], lay.off_l_cm[2],
                            lay.off_f_masks};
    size_t total_sh = 0;
    for (int q = 0; q < 7; q++) total_sh += ns[q];
    std::vector<uint64_t> sh_stream(total_sh);
    {
      uint8_t sub16[16];
      PrfStream::DeriveKey(seed, 0xD0, sub16);
      if (total_sh > 0)
        PrfStream(sub16).Bytes(0, total_sh * 8, (uint8_t*)sh_stream.data());
    }
    size_t off = 0;
    for (int q = 0; q < 7; q++) {
      std::vector<uint64_t> sh0(ns[q]), sh1(ns[q]);
      peak_bytes = std::max(peak_bytes, 2 * ns[q] * 8);
      for (size_t i = 0; i < ns[q]; i++) {
        uint64_t s0v = sh_stream[off + i] & mask_dom;
        uint64_t s1v = ((*pools[q])[i] - s0v) & mask_dom;
        sh0[i] = s0v;
        sh1[i] = s1v;
      }
      if (ns[q] > 0) {
        PwriteAll(fd0, sh0.data(), ns[q] * 8, offs[q]);
        PwriteAll(fd1, sh1.data(), ns[q] * 8, offs[q]);
      }
      off += ns[q];
    }
  }

  // Key pools: rho values derived from the mask values.
  for (int lvl = 0; lvl < 3; lvl++) {
    const uint32_t m = p.lvl_m[lvl];
    const uint32_t in = p.LevelIn(lvl);
    const int type = p.lvl_type[lvl];
    const uint64_t stride = CandStride(type, m);
    // Sample all-pairs, canonical slot-pair order.
    {
      std::vector<uint64_t> rho(c.n_samp_keys[lvl]);
#pragma omp parallel for schedule(static)
      for (int64_t a = 0; a < (int64_t)m; a++)
        for (uint32_t b = a + 1; b < m; b++)
          rho[PairIdx(a, b, m)] =
              (SlotMask(lc, pos, lvl, a) - SlotMask(lc, pos, lvl, b)) &
              mask_dom;
      PrfStream::DeriveKey(seed, (uint32_t)(0xE0 + 2 * lvl), sub);
      WriteKeyPool(fd0, fd1, lay.off_l_skeys[lvl], c.n_samp_keys[lvl],
                   rho.data(), sub, &peak_bytes, in_bits);
    }
    // Candidate keys: (non-sample slot cc, pivot q) for P levels with the
    // pivot FIRST (rho = pivot mask - slot mask); (sample s first, slot cc)
    // for F levels.
    {
      std::vector<uint64_t> rho(c.n_cand_keys[lvl]);
#pragma omp parallel for schedule(static)
      for (int64_t cc = 0; cc < (int64_t)(in - m); cc++)
        for (uint64_t j = 0; j < stride; j++) {
          uint64_t d;
          if (type == kLvlF)
            d = SlotMask(lc, pos, lvl, j) - SlotMask(lc, pos, lvl, m + cc);
          else
            d = lp[lvl][j] - SlotMask(lc, pos, lvl, m + cc);
          rho[(size_t)cc * stride + j] = d & mask_dom;
        }
      PrfStream::DeriveKey(seed, (uint32_t)(0xE1 + 2 * lvl), sub);
      WriteKeyPool(fd0, fd1, lay.off_l_ckeys[lvl], c.n_cand_keys[lvl],
                   rho.data(), sub, &peak_bytes, in_bits);
    }
  }
  // Final all-pairs keys.
  {
    std::vector<uint64_t> rho(c.n_final_keys);
    const uint32_t fcap = p.F();
#pragma omp parallel for schedule(static)
    for (int64_t a = 0; a < (int64_t)fcap; a++)
      for (uint32_t b = a + 1; b < fcap; b++)
        rho[PairIdx(a, b, fcap)] = (fm[a] - fm[b]) & mask_dom;
    PrfStream::DeriveKey(seed, 0xE6, sub);
    WriteKeyPool(fd0, fd1, lay.off_f_keys, c.n_final_keys, rho.data(), sub,
                 &peak_bytes, in_bits);
  }

  if (fsync(fd0) != 0 || fsync(fd1) != 0) {
    fprintf(stderr, "fsync failed\n");
    exit(1);
  }
  close(fd0);
  close(fd1);
  fprintf(stderr,
          "[delta dealer] N=%u k=%u v=%d keys=%zu peak scratch ~%.2f GB "
          "(tmpfs %.2f GB/server)\n",
          N, p.k, p.variant, c.total_keys(),
          (double)peak_bytes / 1073741824.0,
          (double)lay.total / 1073741824.0);
  if (gen_seconds) *gen_seconds = (double)(NowNs() - t0) / 1e9;
}

}  // namespace p2rag
