// Honest-owner corpus setup. No dealer private directory is read.

#include <stdio.h>
#include <string.h>

#include "common.h"
#include "dealer.h"

using namespace p2rag;

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "usage: p2rag_owner setup --dir O --mask F [--ties 0] [--seed "
            "hex32|auto]\n"
            "       p2rag_owner import --dir O --mask F --emb F --docs F "
            "[--truncate] [--seed hex32|auto]\n"
            "O must be a new directory, separate from the dealer output.\n"
            "F is the private owner capability exported by p2rag_dealer prepare.\n"
            "the owner seed must be independent of the dealer seed.\n");
        return 1;
    }
    const std::string dir = ArgStr(argc, argv, "--dir", "");
    const std::string mask = ArgStr(argc, argv, "--mask", "");
    if (dir.empty() || mask.empty()) {
        fprintf(stderr, "owner setup/import needs --dir and --mask\n");
        return 1;
    }
    uint8_t seed[16];
    ArgSeed16(argc, argv, "--seed", seed);
    if (strcmp(argv[1], "setup") == 0) {
        const int ties = (int)ArgInt(argc, argv, "--ties", 0);
        if (ties < 0 || ties > 3) {
            fprintf(stderr, "tie mode must be between 0 and 3\n");
            return 1;
        }
        OwnerSetup(dir, mask, ties, seed);
        printf("owner setup done\n");
    } else if (strcmp(argv[1], "import") == 0) {
        const std::string emb = ArgStr(argc, argv, "--emb", "");
        const std::string docs = ArgStr(argc, argv, "--docs", "");
        if (emb.empty() || docs.empty()) {
            fprintf(stderr, "owner import needs --emb and --docs\n");
            return 1;
        }
        size_t truncated = 0;
        OwnerImport(dir, mask, emb, docs, ArgFlag(argc, argv, "--truncate"), seed, &truncated);
        printf("owner import done truncated=%zu\n", truncated);
    } else {
        fprintf(stderr, "unknown owner command %s\n", argv[1]);
        return 1;
    }
    return 0;
}
