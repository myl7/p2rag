// Server-side protocol orchestration: phases 1-3 plus the final selection.
//
// One Server instance per process. E and B are mmapped from the setup dir;
// each query loads its preprocessing material and runs against the peer
// transport. The user transport only carries [p] and (test mode) sel.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "common.h"
#include "preproc.h"
#include "transport.h"

namespace p2rag {

struct QueryStats {
  int64_t e2e_ns = 0;
  int64_t dot_wall_ns = 0, a2b_wall_ns = 0, search_wall_ns = 0,
           final_wall_ns = 0, testopen_wall_ns = 0;
  int64_t dot_wait_ns = 0, a2b_wait_ns = 0, search_wait_ns = 0,
           final_wait_ns = 0;
  std::vector<int64_t> iter_wall_ns, iter_wait_ns;
  PhaseCounters ph[kNumPhases];
};

class Server {
 public:
  // Mmaps <setup_dir>/s<party>/{E,B}.bin. par must match the setup.
  Server(int party, const Params& par, const std::string& setup_dir,
         int threads);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  void SetPeer(Transport* peer) { peer_ = peer; }
  const uint64_t* E_ptr() const { return E_; }
  const uint64_t* B_ptr() const { return B_; }

  // Faults in E and B (untimed; call before READY).
  void Pretouch();

  // Runs one query. p_share: m words. test_mode opens sel and returns the
  // N-byte selection indicator; dbg_d, if non-null, receives this party's
  // d share right after phase 1 (test hook); dbg_b, if non-null, receives
  // this party's b share per search iteration (test hook).
  QueryStats RunQuery(const uint64_t* p_share, QueryMaterial& mat,
                      bool test_mode, std::vector<uint8_t>* sel_open,
                      uint64_t* dbg_d = nullptr,
                      std::vector<uint8_t>* dbg_b = nullptr);

 private:
  int party_;
  Params par_;
  int threads_;
  Transport* peer_ = nullptr;
  int fd_e_ = -1, fd_b_ = -1;
  const uint64_t* E_ = nullptr;
  const uint64_t* B_ = nullptr;
};

// Formats one query's stats as a flat JSON line (plus run metadata).
std::string StatsToJson(const QueryStats& st, int party, uint32_t query_idx,
                        const Params& par, const QueryMaterial& mat);

}  // namespace p2rag
