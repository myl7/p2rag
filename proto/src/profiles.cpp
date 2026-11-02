// The fixed public selection-profile table.

#include "profiles.h"

#include <stddef.h>

#include <stdio.h>
#include <stdlib.h>

#include <vector>

namespace p2rag {

#include "profiles.inc"

namespace {
// The final stage indexes its F(F-1)/2 pair keys with u32 (query.cpp), so
// every row must keep that count below 2^32 (F <= 92681).
constexpr bool FinalPairsFit(uint32_t F) {
    return (uint64_t)F * (F - 1) / 2 <= UINT32_MAX;
}
constexpr bool AllFinalPairsFit() {
    for (const SelProfileEntry &e : kSelProfiles)
        if (!FinalPairsFit(e.caps[2])) return false;
    return true;
}
static_assert(AllFinalPairsFit(), "a profile's final capacity overflows the u32 pair index");
}  // namespace

namespace {
std::vector<SelProfileEntry> g_file_rows;
bool g_use_file = false;
}  // namespace

void LoadProfileFile(const char *path) {
    FILE *f = fopen(path, "r");
    if (f == nullptr) {
        fprintf(stderr, "cannot open profile file %s\n", path);
        exit(1);
    }
    std::vector<SelProfileEntry> rows;
    char line[1024];
    int lineno = 0;
    while (fgets(line, sizeof(line), f) != nullptr) {
        lineno++;
        const char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        SelProfileEntry e = {};
        unsigned long long pk = 0;
        char tail[2];
        int n = sscanf(p, "%u %u %u %d %d %d %u %u %u %u %u %u %lf %lf %llu %lf %d %1s", &e.N,
            &e.kmin, &e.kmax, &e.type[0], &e.type[1], &e.type[2], &e.m[0], &e.m[1], &e.m[2],
            &e.caps[0], &e.caps[1], &e.caps[2], &e.eps, &e.z, &pk, &e.restart_sim, &e.rounds, tail);
        bool ok = n == 17 && e.N > 0 && e.kmin >= 1 && e.kmin <= e.kmax;
        for (int l = 0; l < 3 && ok; l++)
            ok = e.type[l] >= kLvlP1 && e.type[l] <= kLvlF && e.m[l] >= 2 && e.caps[l] >= 1;
        ok = ok && FinalPairsFit(e.caps[2]);
        if (!ok) {
            fprintf(stderr, "profile file %s: malformed line %d\n", path, lineno);
            exit(1);
        }
        e.prov_keys = (size_t)pk;
        rows.push_back(e);
    }
    fclose(f);
    if (rows.empty()) {
        fprintf(stderr, "profile file %s has no rows\n", path);
        exit(1);
    }
    g_file_rows = rows;
    g_use_file = true;
}

void ResetProfileFile() {
    g_file_rows.clear();
    g_use_file = false;
}

size_t SelProfileCount() {
    if (g_use_file) return g_file_rows.size();
    return sizeof(kSelProfiles) / sizeof(kSelProfiles[0]);
}
const SelProfileEntry *SelProfiles() {
    if (g_use_file) return g_file_rows.data();
    return kSelProfiles;
}

const SelProfileEntry *FindProfile(uint32_t N, uint32_t k) {
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = SelProfiles()[i];
        if (e.N == N && k >= e.kmin && k <= e.kmax) return &e;
    }
    return nullptr;
}

uint32_t PirBucketsFor(uint32_t k) {
    for (const auto &row : kPirBucketClasses)
        if (k >= row[0] && k <= row[1]) return row[2];
    fprintf(stderr, "no PIR bucket class for k=%u\n", k);
    exit(1);
}

}  // namespace p2rag
