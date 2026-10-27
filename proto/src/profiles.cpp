// The fixed public selection-profile table.

#include "profiles.h"

#include <stddef.h>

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

}  // namespace p2rag
