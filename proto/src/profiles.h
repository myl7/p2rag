// The fixed public selection-profile table.
//
// One row per (N, k class): the level list (P1 one-sided pivot / P2 bracket
// / F full-sample partition), the capacity caps (cap of the set leaving each
// level; the last is the final-stage capacity F), and the eps / z constants
// of the pivot rules. Profiles are public constants generated from
// proto/profiles/profiles.json by proto/scripts/gen_profiles.py into
// profiles.inc: the dealer provisions from the table before a query arrives
// and both servers load the same rows. Capacities are never tuned in code;
// a query whose (N, k) has no row fails loudly.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace p2rag {

// Selection level types.
enum SelLevelType { kLvlP1 = 0, kLvlP2 = 1, kLvlF = 2 };

// One row of the table. Supported k: 1 to min(1024, N/32) in the three
// classes (1,16), (17,100), (101,1024) clipped to that bound, plus the
// large-k rows (proto/profiles/profiles_largek.json): the doubling classes
// (2^j + 1, 2^(j+1)) from 1025 up to N/4 at N = 2^20 and N/32 at 2^22.
struct SelProfileEntry {
    uint32_t N, kmin, kmax;
    int type[3];
    uint32_t m[3];
    uint32_t caps[3];  // caps[l]: capacity of the set leaving level l;
                       // caps[2] = F (final-stage capacity)
    double eps, z;
    size_t prov_keys;  // simulator reference
    double restart_sim;
    int rounds;
};

// Replaces the compiled table with the rows of a text file (one row per
// line: N kmin kmax type0 type1 type2 m0 m1 m2 cap0 cap1 cap2 eps z
// prov_keys restart_sim rounds; '#' starts a comment). Used for the
// ablation baselines; the dealer and both servers must load the same file.
// Exits loudly on a malformed file.
void LoadProfileFile(const char *path);
// Restores the compiled table (tests).
void ResetProfileFile();

size_t SelProfileCount();
const SelProfileEntry *SelProfiles();
// Matching row, or nullptr when the table has no entry for (N, k).
const SelProfileEntry *FindProfile(uint32_t N, uint32_t k);

// PIR bucket count of the k class containing k (from the generated bucket
// table, sourced from proto/profiles/pir_buckets.json); exits loudly when
// k is outside every class.
uint32_t PirBucketsFor(uint32_t k);

}  // namespace p2rag
