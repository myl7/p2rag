// Per-query preprocessing material: layout, cursor, serialization.

#include "preproc.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

namespace p2rag {

namespace {

constexpr uint32_t kMagic = 0x51523250;  // "P2RQ"
constexpr uint32_t kVersion = 1;

constexpr size_t Align8(size_t x) { return (x + 7) / 8 * 8; }

struct Header {
  uint32_t magic, version, N, k, m, mode, n_a2b, n_search, n_dabit, n_dcf,
      n_sv;
};
constexpr size_t kHeaderFields = 11;  // keep in sync with Header above

constexpr size_t kHeaderSize = Align8(kHeaderFields * 4 + 64);

}  // namespace

MaterialCounts MaterialCounts::For(const Params& p) {
  MaterialCounts c;
  // One triple per AND gate of the A2B adder plan (verified by the plan
  // test: 33 initial + 162 prefix ANDs for L = 34).
  c.n_a2b = (size_t)kA2bAnds;
  c.n_dabit = (size_t)p.l();
  c.n_dcf = (size_t)p.l();
  if (p.mode == 0) {
    // Baseline: round A needs one Beaver AND per score-bit iteration.
    // Score-bit iterations are i in [0, kScoreBits) = 34.
    c.n_search = kScoreBits;
    // Round D: one scalar alpha per iteration; its SvView carries the two
    // gamma vectors (eq-mask, y-mask).
    c.n_sv = (size_t)p.l();
  } else {
    // Round-reduced: the first iteration computes y = eq AND u's MSB with
    // one Beaver AND; afterwards round B computes both candidate y's for
    // the next bit via two Beaver ANDs whenever the next bit is a score
    // bit, i.e. for iterations i in [tau+1, l-1] (33 of them).
    c.n_search = 2 * (size_t)kScoreBits - 1;
    // Round D: one alpha for (eq, y) and a second for the candidate
    // selection, except the last iteration needs no selection.
    c.n_sv = 2 * (size_t)p.l() - 1;
  }
  return c;
}

MatLayout LayoutFor(const Params& p, const MaterialCounts& c) {
  MatLayout l;
  size_t W = p.words();
  l.off_header = 0;
  l.off_a = kHeaderSize;
  l.off_ba = l.off_a + Align8((size_t)p.m * 8);
  l.off_a2b = l.off_ba + Align8((size_t)p.N * 8);
  l.off_search = l.off_a2b + c.n_a2b * 3 * W * 8;
  l.off_dabit = l.off_search + c.n_search * 3 * W * 8;
  l.off_dcf =
      l.off_dabit + c.n_dabit * (Align8(W * 8) + (size_t)p.N * 4);
  l.off_sv = l.off_dcf + c.n_dcf * kDcfMaterialLen;
  l.total = l.off_sv + c.n_sv * (8 + 4 * W * 8);
  return l;
}

void QueryMaterial::Load(const uint8_t* data, size_t len) {
  Header h;
  memcpy(&h, data, sizeof(h));
  if (h.magic != kMagic || h.version != kVersion) {
    fprintf(stderr, "bad material magic/version\n");
    exit(1);
  }
  params_.N = h.N;
  params_.k = h.k;
  params_.m = h.m;
  params_.mode = (int)h.mode;
  counts_.n_a2b = h.n_a2b;
  counts_.n_search = h.n_search;
  counts_.n_dabit = h.n_dabit;
  counts_.n_dcf = h.n_dcf;
  counts_.n_sv = h.n_sv;
  memcpy(prg_state_, data + kHeaderFields * 4, 64);
  MaterialCounts expect = MaterialCounts::For(params_);
  if (counts_.n_search != expect.n_search || counts_.n_sv != expect.n_sv ||
      counts_.n_dabit != expect.n_dabit || counts_.n_dcf != expect.n_dcf ||
      counts_.n_a2b != expect.n_a2b) {
    fprintf(stderr,
            "material counts do not match params: N=%u k=%u mode=%d "
            "a2b %zu/%zu search %zu/%zu dabit %zu/%zu dcf %zu/%zu sv %zu/%zu\n",
            params_.N, params_.k, params_.mode, counts_.n_a2b, expect.n_a2b,
            counts_.n_search, expect.n_search, counts_.n_dabit, expect.n_dabit,
            counts_.n_dcf, expect.n_dcf, counts_.n_sv, expect.n_sv);
    exit(1);
  }
  layout_ = LayoutFor(params_, counts_);
  if (layout_.total > len) {
    fprintf(stderr, "material file truncated: need %zu have %zu\n",
            layout_.total, len);
    exit(1);
  }
  buf_.assign(data, data + layout_.total);
  a_ = (const uint64_t*)(buf_.data() + layout_.off_a);
  ba_ = (const uint64_t*)(buf_.data() + layout_.off_ba);
  cur_a2b_ = cur_search_ = cur_dabit_ = cur_dcf_ = cur_sv_ = 0;
}

void QueryMaterial::LoadFile(const std::string& path) {
  std::string data = ReadFileBytes(path, (size_t)1 << 40);
  Load((const uint8_t*)data.data(), data.size());
}

TripleView QueryMaterial::TakeA2b() {
  assert(cur_a2b_ < counts_.n_a2b);
  if (cur_a2b_ >= counts_.n_a2b) {
    fprintf(stderr, "A2B triple pool exhausted\n");
    exit(1);
  }
  size_t W = params_.words();
  const uint8_t* base = buf_.data() + layout_.off_a2b + cur_a2b_ * 3 * W * 8;
  cur_a2b_++;
  return {{(const uint64_t*)base, (const uint64_t*)(base + W * 8),
           (const uint64_t*)(base + 2 * W * 8)}};
}

TripleView QueryMaterial::TakeSearch() {
  assert(cur_search_ < counts_.n_search);
  if (cur_search_ >= counts_.n_search) {
    fprintf(stderr, "search triple pool exhausted\n");
    exit(1);
  }
  size_t W = params_.words();
  const uint8_t* base =
      buf_.data() + layout_.off_search + cur_search_ * 3 * W * 8;
  cur_search_++;
  return {{(const uint64_t*)base, (const uint64_t*)(base + W * 8),
           (const uint64_t*)(base + 2 * W * 8)}};
}

DabitView QueryMaterial::TakeDabit() {
  assert(cur_dabit_ < counts_.n_dabit);
  if (cur_dabit_ >= counts_.n_dabit) {
    fprintf(stderr, "daBit pool exhausted\n");
    exit(1);
  }
  size_t W = params_.words();
  const uint8_t* base =
      buf_.data() + layout_.off_dabit + cur_dabit_ * (Align8(W * 8) + (size_t)params_.N * 4);
  cur_dabit_++;
  return {(const uint64_t*)base, (const uint32_t*)(base + Align8(W * 8))};
}

DcfView QueryMaterial::TakeDcf() {
  assert(cur_dcf_ < counts_.n_dcf);
  if (cur_dcf_ >= counts_.n_dcf) {
    fprintf(stderr, "DCF key pool exhausted\n");
    exit(1);
  }
  const uint8_t* base = buf_.data() + layout_.off_dcf + cur_dcf_ * kDcfMaterialLen;
  cur_dcf_++;
  DcfView v;
  for (int i = 0; i < 2; i++) v.key[i] = base + (size_t)i * kDcfKeyLen;
  v.rc_share = (const uint32_t*)(base + 2 * kDcfKeyLen);
  v.w_share = base + 2 * kDcfKeyLen + 4;
  return v;
}

SvView QueryMaterial::TakeSv() {
  assert(cur_sv_ < counts_.n_sv);
  if (cur_sv_ >= counts_.n_sv) {
    fprintf(stderr, "scalar-vector triple pool exhausted\n");
    exit(1);
  }
  size_t W = params_.words();
  const uint8_t* base = buf_.data() + layout_.off_sv + cur_sv_ * (8 + 4 * W * 8);
  cur_sv_++;
  SvView v;
  memcpy(&v.alpha, base, 8);
  const uint64_t* g = (const uint64_t*)(base + 8);
  v.g[0] = g;
  v.g[1] = g + W;
  v.prod[0] = g + 2 * W;
  v.prod[1] = g + 3 * W;
  return v;
}

void QueryMaterial::AssertAllConsumed() const {
  if (cur_a2b_ != counts_.n_a2b || cur_search_ != counts_.n_search ||
      cur_dabit_ != counts_.n_dabit || cur_dcf_ != counts_.n_dcf ||
      cur_sv_ != counts_.n_sv) {
    fprintf(stderr,
            "material not fully consumed: a2b %zu/%zu search %zu/%zu dabit "
            "%zu/%zu dcf %zu/%zu sv %zu/%zu\n",
            cur_a2b_, counts_.n_a2b, cur_search_, counts_.n_search,
            cur_dabit_, counts_.n_dabit, cur_dcf_, counts_.n_dcf, cur_sv_,
            counts_.n_sv);
    exit(1);
  }
}

QueryMaterial::CategoryBytes QueryMaterial::CategorySizes() const {
  CategoryBytes b;
  size_t W = params_.words();
  b.ba = (size_t)params_.N * 8;
  b.a2b = counts_.n_a2b * 3 * W * 8;
  b.search = counts_.n_search * 3 * W * 8;
  b.dabit = counts_.n_dabit * (Align8(W * 8) + (size_t)params_.N * 4);
  b.dcf = counts_.n_dcf * kDcfMaterialLen;
  b.sv = counts_.n_sv * (8 + 4 * W * 8);
  b.total = b.ba + (size_t)params_.m * 8 + b.a2b + b.search + b.dabit + b.dcf +
            b.sv + kHeaderSize;
  return b;
}

MatWriter::MatWriter(const Params& p, const MaterialCounts& c) : p_(p), c_(c) {
  lay_ = LayoutFor(p_, c_);
}

void MatWriter::Begin(std::vector<uint8_t>* out) {
  out->assign(lay_.total, 0);
  base_ = out->data();
  Header h;
  h.magic = kMagic;
  h.version = kVersion;
  h.N = p_.N;
  h.k = p_.k;
  h.m = p_.m;
  h.mode = (uint32_t)p_.mode;
  h.n_a2b = (uint32_t)c_.n_a2b;
  h.n_search = (uint32_t)c_.n_search;
  h.n_dabit = (uint32_t)c_.n_dabit;
  h.n_dcf = (uint32_t)c_.n_dcf;
  h.n_sv = (uint32_t)c_.n_sv;
  memcpy(base_, &h, sizeof(h));
  a_ = (uint64_t*)(base_ + lay_.off_a);
  ba_ = (uint64_t*)(base_ + lay_.off_ba);
  cur_a2b_ = cur_search_ = cur_dabit_ = cur_dcf_ = cur_sv_ = 0;
}

void MatWriter::SetPrgState(const uint8_t state[64]) {
  memcpy(base_ + kHeaderFields * 4, state, 64);
}

void MatWriter::Finish() {
  if (cur_a2b_ != c_.n_a2b || cur_search_ != c_.n_search ||
      cur_dabit_ != c_.n_dabit || cur_dcf_ != c_.n_dcf ||
      cur_sv_ != c_.n_sv) {
    fprintf(stderr, "dealer did not produce all material items\n");
    exit(1);
  }
}

TripleView MatWriter::NewA2b() {
  assert(cur_a2b_ < c_.n_a2b);
  size_t W = p_.words();
  uint8_t* base = base_ + lay_.off_a2b + cur_a2b_ * 3 * W * 8;
  cur_a2b_++;
  return {{(uint64_t*)base, (uint64_t*)(base + W * 8),
           (uint64_t*)(base + 2 * W * 8)}};
}

TripleView MatWriter::NewSearch() {
  assert(cur_search_ < c_.n_search);
  size_t W = p_.words();
  uint8_t* base = base_ + lay_.off_search + cur_search_ * 3 * W * 8;
  cur_search_++;
  return {{(uint64_t*)base, (uint64_t*)(base + W * 8),
           (uint64_t*)(base + 2 * W * 8)}};
}

DabitView MatWriter::NewDabit() {
  assert(cur_dabit_ < c_.n_dabit);
  size_t W = p_.words();
  uint8_t* base =
      base_ + lay_.off_dabit + cur_dabit_ * (Align8(W * 8) + (size_t)p_.N * 4);
  cur_dabit_++;
  return {(uint64_t*)base, (uint32_t*)(base + Align8(W * 8))};
}

DcfView MatWriter::NewDcf() {
  assert(cur_dcf_ < c_.n_dcf);
  uint8_t* base = base_ + lay_.off_dcf + cur_dcf_ * kDcfMaterialLen;
  cur_dcf_++;
  DcfView v;
  for (int i = 0; i < 2; i++) v.key[i] = base + (size_t)i * kDcfKeyLen;
  v.rc_share = (const uint32_t*)(base + 2 * kDcfKeyLen);
  v.w_share = base + 2 * kDcfKeyLen + 4;
  return v;
}

SvView MatWriter::NewSv() {
  assert(cur_sv_ < c_.n_sv);
  size_t W = p_.words();
  uint8_t* base = base_ + lay_.off_sv + cur_sv_ * (8 + 4 * W * 8);
  cur_sv_++;
  SvView v;
  memcpy(&v.alpha, base, 8);
  uint64_t* g = (uint64_t*)(base + 8);
  v.g[0] = g;
  v.g[1] = g + W;
  v.prod[0] = g + 2 * W;
  v.prod[1] = g + 3 * W;
  return v;
}

void MatWriter::SetSvAlpha(const SvView& v, uint64_t alpha) {
  // The alpha word sits right before g[0].
  *(const_cast<uint64_t*>(v.g[0]) - 1) = alpha;
}

}  // namespace p2rag
