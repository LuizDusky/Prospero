#pragma once
#include <cstdint>

namespace Libs::Graphics::Metal {
// Metal RG11B10 puts the guest 10-bit component in blue. Invert X/Z
// on both sides of a storage write -> sampled view round trip. Zero,
// one, Y and W selectors are invariant under this permutation.
constexpr uint32_t PackedHdrSelectors(uint32_t selectors) {
    for (unsigned shift = 0; shift < 12; shift += 3) {
        const auto sel = (selectors >> shift) & 7u;
        if (sel == 4u || sel == 6u) selectors ^= 2u << shift;
    }
    return selectors;
}
} // namespace Libs::Graphics::Metal
