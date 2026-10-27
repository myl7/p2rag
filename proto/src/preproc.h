// Per-query preprocessing material: binary layout + consuming cursor.
//
// The dealer (or tests) serialize one buffer per server per query. The
// cursor enforces single use: every take advances and underflow aborts (and
// asserts in debug builds). At the end of a query the caller must find every
// category fully consumed.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "common.h"

namespace p2rag {

// DCF material per search iteration: TWO keys (the two-sided
// interval-containment comparison), the r_c mask share, and the wrap
// correction share w. Keys are opaque blobs from the fss DCF wrapper
// (dcf_wrap.h); 32-bit input domain.
constexpr size_t kDcfKeyLen = 32 * (32 + 1) + 16;  // 1072
constexpr size_t kDcfMaterialLen = 2 * kDcfKeyLen + 4 + 1;

// How many of each item a query consumes (deterministic from Params).
struct MaterialCounts {
  size_t n_a2b = 0;     // bit-sliced AND triples for the A2B adder
  size_t n_search = 0;  // bit-sliced AND triples for the search (round A / candidates)
  size_t n_dabit = 0;   // daBit sets (one per iteration)
  size_t n_dcf = 0;     // DCF keys (one per iteration)
  size_t n_sv = 0;      // scalar-vector AND triples (round D)
  static MaterialCounts For(const Params& p);
};

// Byte layout of the per-server, per-query material file.
struct MatLayout {
  size_t off_header, off_a, off_ba, off_a2b, off_search, off_dabit, off_dcf,
      off_sv, total;
};
MatLayout LayoutFor(const Params& p, const MaterialCounts& c);

struct TripleView {
  const uint64_t* t[3];  // tA, tB, tC with tC = tA & tB word-wise
};

struct DabitView {
  const uint64_t* r_bool;   // XOR share of bit r, bit-sliced over docs
  const uint32_t* r_arith;  // additive share of r in Z_{2^32}, one per doc
};

struct DcfView {
  const uint8_t* key[2];       // opaque fss DCF keys, kDcfKeyLen each
  const uint32_t* rc_share;    // additive share of the mask r_c
  const uint8_t* w_share;      // share of the wrap-correction bit w
};

struct SvView {
  uint64_t alpha;           // XOR share of scalar bit (word with only bit 0 used)
  const uint64_t* g[2];     // XOR shares of gamma vectors (eq-mask, y-mask)
  const uint64_t* prod[2];  // XOR shares of alpha & gamma
};

class QueryMaterial {
 public:
  // Parses (and keeps) a serialized buffer produced by SerializeLayout.
  void Load(const uint8_t* data, size_t len);
  void LoadFile(const std::string& path);

  const Params& params() const { return params_; }
  const MaterialCounts& counts() const { return counts_; }
  const uint64_t* a_share() const { return a_; }   // m words
  const uint64_t* ba_share() const { return ba_; } // N words
  const uint8_t* prg_state() const { return prg_state_; }  // 64 bytes

  TripleView TakeA2b();
  TripleView TakeSearch();
  DabitView TakeDabit();
  DcfView TakeDcf();
  SvView TakeSv();

  void AssertAllConsumed() const;

  // Exact offline bytes per category for one query (one server).
  struct CategoryBytes {
    size_t ba, a2b, search, dabit, dcf, sv, total;
  };
  CategoryBytes CategorySizes() const;

  size_t total_bytes() const { return layout_.total; }

 private:
  std::vector<uint8_t> buf_;
  Params params_{};
  MaterialCounts counts_{};
  MatLayout layout_{};
  const uint64_t* a_ = nullptr;
  const uint64_t* ba_ = nullptr;
  uint8_t prg_state_[64] = {0};
  size_t cur_a2b_ = 0, cur_search_ = 0, cur_dabit_ = 0, cur_dcf_ = 0,
      cur_sv_ = 0;
};

// Serializes one server's query material. Begin() clears and resizes `out`
// and returns its base; the New* accessors hand out writable views in layout
// order. The dealer fills them and then calls SetPrgState.
class MatWriter {
 public:
  MatWriter(const Params& p, const MaterialCounts& c);
  void Begin(std::vector<uint8_t>* out);
  uint64_t* a() { return a_; }
  uint64_t* ba() { return ba_; }
  TripleView NewA2b();
  TripleView NewSearch();
  DabitView NewDabit();
  DcfView NewDcf();
  SvView NewSv();
  // Writes the scalar-alpha word of an SvView produced by NewSv (the view
  // itself is read-only).
  void SetSvAlpha(const SvView& v, uint64_t alpha);
  void SetPrgState(const uint8_t state[64]);
  void Finish();  // asserts every item was produced

 private:
  Params p_;
  MaterialCounts c_;
  MatLayout lay_{};
  size_t cur_a2b_ = 0, cur_search_ = 0, cur_dabit_ = 0, cur_dcf_ = 0,
      cur_sv_ = 0;
  uint64_t* a_ = nullptr;
  uint64_t* ba_ = nullptr;
  uint8_t* base_ = nullptr;
};

}  // namespace p2rag
