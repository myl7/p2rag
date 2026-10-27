// Dealer binary: setup and per-query preprocessing generation.

#include <sys/stat.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "dealer.h"
#include "delta.h"
#include "prng.h"

using namespace p2rag;

static void Hex16(const uint8_t s[16]) {
  for (int i = 0; i < 16; i++) printf("%02x", s[i]);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: spike_dealer setup --dir D --N N [--m 1024] [--ties 1] "
            "[--seed hex32|auto]\n"
            "       spike_dealer queries --dir D --k K --mode 0|1 --queries Q "
            "[--qid-start S] [--seed hex32|auto] [--threads T]\n"
            "       spike_dealer delta --dir D --N N --k K --delta-variant "
            "0|1 [--queries Q] [--attempts A] [--qid-delta S] "
            "[--seed hex32|auto]\n");
    return 1;
  }
  uint8_t seed[16];
  ArgSeed16(argc, argv, "--seed", seed);
  if (strcmp(argv[1], "setup") == 0) {
    std::string dir = ArgStr(argc, argv, "--dir", "");
    uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
    uint32_t m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
    bool ties = ArgInt(argc, argv, "--ties", 0) != 0;
    if (dir.empty() || N == 0) {
      fprintf(stderr, "setup needs --dir and --N\n");
      return 1;
    }
    mkdir(dir.c_str(), 0755);
    for (const char* sub : {"/s0", "/s1"})
      mkdir((dir + sub).c_str(), 0755);
    DealerSetup(dir, N, m, ties ? 1 : 0, seed);
    printf("setup done N=%u m=%u ties=%d seed=", N, m, ties ? 1 : 0);
    Hex16(seed);
    printf("\n");
  } else if (strcmp(argv[1], "delta") == 0) {
    std::string dir = ArgStr(argc, argv, "--dir", "");
    DeltaParams dp;
    dp.N = (uint32_t)ArgInt(argc, argv, "--N", 0);
    dp.k = (uint32_t)ArgInt(argc, argv, "--k", 0);
    // The profile (levels and caps) comes from the fixed public table;
    // caps are never tuned here. Unknown (N, k) fails loudly.
    dp = DeltaParams::FromProfile(dp.N, dp.k,
                                  (int)ArgInt(argc, argv, "--delta-variant",
                                              0));
    uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
    uint32_t attempts = (uint32_t)ArgInt(argc, argv, "--attempts", 2);
    uint32_t qid0 = (uint32_t)ArgInt(argc, argv, "--qid-delta", 0);
    if (dir.empty() || dp.N == 0 || dp.k == 0) {
      fprintf(stderr, "delta needs --dir --N --k\n");
      return 1;
    }
    int64_t t0 = NowNs();
    double gen_total = 0;
    for (uint32_t q = qid0; q < qid0 + nq; q++)
      for (uint32_t a = 0; a < attempts; a++) {
        double gsec = 0;
        DealerDelta(dir, dp, q, a, seed, &gsec);
        gen_total += gsec;
      }
    DeltaCounts c = DeltaCounts::For(dp);
    const SelProfileEntry* pe = DeltaFindProfile(dp.N, dp.k, dp.variant);
    printf("delta material done N=%u k=%u variant=%d levels=%u%u%u "
           "m=%u/%u/%u caps=%u/%u/%u keys=%zu (sim %zu) "
           "provisioned=%zu MiB/server/attempt gen=%.1fs\n",
           dp.N, dp.k, dp.variant, dp.lvl_type[0], dp.lvl_type[1],
           dp.lvl_type[2], dp.lvl_m[0], dp.lvl_m[1], dp.lvl_m[2], dp.caps[0],
           dp.caps[1], dp.caps[2], c.total_keys(),
           pe ? pe->prov_keys : 0,
           (size_t)DeltaLayoutFor(dp, 0).total / (1 << 20), gen_total);
    (void)t0;
  } else if (strcmp(argv[1], "queries") == 0) {
    std::string dir = ArgStr(argc, argv, "--dir", "");
    Params par;
    par.N = (uint32_t)ArgInt(argc, argv, "--N", 0);
    par.k = (uint32_t)ArgInt(argc, argv, "--k", 0);
    par.m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
    par.mode = (int)ArgInt(argc, argv, "--mode", 0);
    uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
    uint32_t qstart = (uint32_t)ArgInt(argc, argv, "--qid-start", 0);
    if (dir.empty() || par.N == 0 || par.k == 0) {
      fprintf(stderr, "queries needs --dir --N --k\n");
      return 1;
    }
    int64_t t0 = NowNs();
    DealerQueries(dir, par, seed, qstart, nq);
    printf("queries done qid %u..%u k=%u mode=%d in %.1f s seed=", qstart,
           qstart + nq - 1, par.k, par.mode,
           (double)(NowNs() - t0) / 1e9);
    Hex16(seed);
    printf("\n");
  } else {
    fprintf(stderr, "unknown dealer command %s\n", argv[1]);
    return 1;
  }
  return 0;
}
