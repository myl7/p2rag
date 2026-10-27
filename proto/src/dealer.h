// Trusted dealer: offline generation of the shared database and per-query
// correlated randomness. Untimed by the protocol.
//
// Setup (per dataset): shares X as E = X - B plus [B]; writes per-server
// E/B copies (identical E content, per-server B share) and the plaintext X
// for test verification. B is never stored: it is regenerated on the fly
// from its seed whenever the dealer needs it (for [Ba]).
//
// Queries: per query q, material per server consisting of [a], [Ba],
// A2B/search Beaver triples, daBits, DCF keys (one per search iteration,
// alpha = k - 1 + r_c, bound kGtAlpha, beta = 1 in Z_2^127), and
// scalar-vector triples. All randomness from AES-CTR streams derived from
// (run_seed, query id), so nothing is kept between runs.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "common.h"
#include "preproc.h"

namespace p2rag {

struct SetupMeta {
  Params par;             // N, m (k/mode are per query)
  uint32_t ties = 0;      // tie-stress dataset
  uint8_t seed_x[16];     // X seed
  uint8_t seed_b0[16];    // B0 stream seed (S0's B share)
  uint8_t seed_b1[16];    // B1 stream seed
  uint8_t prg_state[64];  // DCF PRG state, shared by dealer and servers
};

// Generates setup under `dir`: s0/E.bin, s0/B.bin, s1/E.bin, s1/B.bin,
// X.bin, meta.bin (SetupMeta). ties mode: 0 = all distinct; 1 = N/64
// distinct vectors repeated ~64x; 2 = N/16 distinct ~16x; 3 = every
// value exactly twice. Ties land top-k cuts inside tie groups.
void DealerSetup(const std::string& dir, uint32_t N, uint32_t m, int ties,
                 const uint8_t seed[16]);

SetupMeta LoadSetupMeta(const std::string& dir);

// Generates `nq` queries (qid_start .. qid_start+nq-1) into dir/s0/q<i>.bin
// and dir/s1/q<i>.bin. k and mode come from par. One sweep over the
// regenerated B computes [Ba] for all queries.
void DealerQueries(const std::string& dir, const Params& par,
                   const uint8_t seed[16], uint32_t qid_start, uint32_t nq);

// Initializes the global fss DCF instances from the setup meta's PRG keys
// (idempotent). Shared by the beta and delta dealer paths.
void EnsureDcfInit(const SetupMeta& meta);

// In-memory variant used by tests: returns the two servers' material for
// one query. The caller supplies the setup meta (B regenerated internally).
void DealerQueryPair(const SetupMeta& meta, const Params& par,
                     const uint8_t seed[16], uint32_t qid,
                     std::vector<uint8_t>* out0, std::vector<uint8_t>* out1);

// Regenerates the full plaintext X (for tests/verification).
void RegenerateX(const SetupMeta& meta, int ties, std::vector<uint64_t>* x);

}  // namespace p2rag
