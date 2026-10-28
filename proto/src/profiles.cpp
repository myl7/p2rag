// The fixed public selection-profile table.

#include "profiles.h"

#include <stddef.h>

#include <stdio.h>
#include <stdlib.h>

namespace p2rag {

#include "profiles.inc"

size_t SelProfileCount() {
    return sizeof(kSelProfiles) / sizeof(kSelProfiles[0]);
}
const SelProfileEntry *SelProfiles() {
    return kSelProfiles;
}

const SelProfileEntry *FindProfile(uint32_t N, uint32_t k) {
    for (size_t i = 0; i < SelProfileCount(); i++) {
        const SelProfileEntry &e = kSelProfiles[i];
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
