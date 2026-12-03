// Dealer preprocessing, with combined setup/import commands for tests.

#include <sys/stat.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "dealer.h"
#include "material.h"
#include "prng.h"

using namespace p2rag;

static void Hex16(const uint8_t s[16]) {
    for (int i = 0; i < 16; i++) printf("%02x", s[i]);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "usage: p2rag_dealer prepare --dir D --owner-mask F --N N [--m 1024] "
            "[--L 512] [--seed hex32|auto]\n"
            "       p2rag_dealer setup --dir D --N N [--m 1024] [--ties 1] "
            "[--L 512] [--seed hex32|auto]\n"
            "       p2rag_dealer import --dir D --emb F --docs F --L bytes "
            "[--truncate] [--seed hex32|auto]\n"
            "       p2rag_dealer material --dir D [--out O] --N N --k K [--queries "
            "Q] "
            "[--attempts A] [--qid-start S] [--seed hex32|auto] [--profile-file "
            "F]\n"
            "prepare writes a new D with public parameters, B shares and B-only "
            "secrets.\n"
            "F contains public parameters and both B seeds, for the owner only.\n"
            "run p2rag_owner separately with its own seed to prepare the corpus.\n"
            "setup/import are combined test helpers and write owner secrets under "
            "D/owner.\n"
            "--L must be a multiple of 16.\n"
            "import reads float32 embeddings (.npy or raw P2RF) and JSONL "
            "documents,\npermutes the corpus, quantizes, and writes the "
            "shares, keys and ciphertext store. "
            "Re-encrypting a document after an update must draw a new K_j "
            "(the\nnonce is public and fixed per index).\n"
            "material reads D and writes O/s0/q<qid>a<att>.bin and O/s1/... (O "
            "defaults\n"
            "to D); --seed is the material master seed, and a qid is never reused "
            "under\n"
            "one seed.\n");
        return 1;
    }
    uint8_t seed[16];
    ArgSeed16(argc, argv, "--seed", seed);
    // Ablation only: an alternative selection-profile table (both servers
    // must load the same file).
    const std::string profile_file = ArgStr(argc, argv, "--profile-file", "");
    if (!profile_file.empty()) LoadProfileFile(profile_file.c_str());
    if (strcmp(argv[1], "prepare") == 0) {
        const std::string dir = ArgStr(argc, argv, "--dir", "");
        const std::string mask = ArgStr(argc, argv, "--owner-mask", "");
        const uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
        const uint32_t m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
        const uint32_t L = (uint32_t)ArgInt(argc, argv, "--L", 512);
        if (dir.empty() || mask.empty() || N == 0 || m == 0) {
            fprintf(stderr, "prepare needs --dir --owner-mask --N and nonzero --m\n");
            return 1;
        }
        DealerPrepare(dir, mask, N, m, L, seed);
        printf("dealer prepare done N=%u m=%u L=%u\n", N, m, L);
    } else if (strcmp(argv[1], "setup") == 0) {
        std::string dir = ArgStr(argc, argv, "--dir", "");
        uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
        uint32_t m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
        bool ties = ArgInt(argc, argv, "--ties", 0) != 0;
        uint32_t L = (uint32_t)ArgInt(argc, argv, "--L", 512);
        if (dir.empty() || N == 0) {
            fprintf(stderr, "setup needs --dir and --N\n");
            return 1;
        }
        DealerSetup(dir, N, m, ties ? 1 : 0, L, seed);
        printf("setup done N=%u m=%u ties=%d L=%u seed=", N, m, ties ? 1 : 0, L);
        Hex16(seed);
        printf("\n");
    } else if (strcmp(argv[1], "import") == 0) {
        std::string dir = ArgStr(argc, argv, "--dir", "");
        std::string emb = ArgStr(argc, argv, "--emb", "");
        std::string docs = ArgStr(argc, argv, "--docs", "");
        uint32_t L = (uint32_t)ArgInt(argc, argv, "--L", 0);
        bool truncate = ArgFlag(argc, argv, "--truncate");
        if (dir.empty() || emb.empty() || docs.empty() || L == 0) {
            fprintf(stderr, "import needs --dir --emb --docs --L\n");
            return 1;
        }
        size_t truncated = 0;
        int64_t t0 = NowNs();
        DealerImport(dir, emb, docs, L, truncate, seed, &truncated);
        printf("import done L=%u truncated=%zu in %.1fs seed=", L, truncated,
            (double)(NowNs() - t0) / 1e9);
        Hex16(seed);
        printf("\n");
    } else if (strcmp(argv[1], "material") == 0) {
        std::string dir = ArgStr(argc, argv, "--dir", "");
        std::string out_dir = ArgStr(argc, argv, "--out", dir);
        uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
        uint32_t k = (uint32_t)ArgInt(argc, argv, "--k", 0);
        // The profile (levels and caps) comes from the fixed public table;
        // caps are never tuned here. Unknown (N, k) fails loudly.
        QueryParams qp = QueryParams::FromProfile(N, k);
        uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
        uint32_t attempts = (uint32_t)ArgInt(argc, argv, "--attempts", 2);
        uint32_t qid0 = (uint32_t)ArgInt(argc, argv, "--qid-start", 0);
        if (dir.empty() || N == 0 || k == 0) {
            fprintf(stderr, "material needs --dir --N --k\n");
            return 1;
        }
        double gen_total = 0;
        for (uint32_t q = qid0; q < qid0 + nq; q++)
            for (uint32_t a = 0; a < attempts; a++) {
                double gsec = 0;
                DealerMaterial(dir, out_dir, qp, q, a, seed, &gsec);
                gen_total += gsec;
            }
        MaterialCounts c = MaterialCounts::For(qp);
        const SelProfileEntry *pe = FindProfile(qp.N, qp.k);
        printf(
            "material done N=%u k=%u levels=%u%u%u m=%u/%u/%u caps=%u/%u/%u "
            "keys=%zu (sim %zu) provisioned=%zu MiB/server/attempt gen=%.1fs\n",
            qp.N, qp.k, qp.lvl_type[0], qp.lvl_type[1], qp.lvl_type[2], qp.lvl_m[0], qp.lvl_m[1],
            qp.lvl_m[2], qp.caps[0], qp.caps[1], qp.caps[2], c.total_keys(), pe ? pe->prov_keys : 0,
            (size_t)MaterialLayoutFor(qp, 0).total / (1 << 20), gen_total);
    } else {
        fprintf(stderr, "unknown dealer command %s\n", argv[1]);
        return 1;
    }
    return 0;
}
