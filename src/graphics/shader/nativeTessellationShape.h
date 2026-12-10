#pragma once

#include <cstdint>

namespace Libs::Graphics {

// The guest VGT_LS_HS_CONFIG decoder accepts 1..32 control points. The
// LS/HS staging ABI derives its storage from that input count rather than
// a list of observed game variants. Metal accepts 1..32 evaluation
// control points independently of triangle/quad domain. Domain determines
// coordinates and factor count, not the number of control records.
inline constexpr uint32_t NativeTessellationMaxControlPoints=32;
// Low bits remain the existing per-attribute bounds/ownership faults.
// Distinguish the producer stage's iteration guard from the factor packer.
inline constexpr uint32_t NativeTessellationFactorFault=0x80000000u;
inline constexpr uint32_t NativeTessellationLocalLoopFault=0x40000000u;
inline constexpr uint32_t NativeTessellationControlLoopFault=0x20000000u;
inline constexpr uint32_t NativeTessellationSubgroupFault=0x10000000u;
inline constexpr bool NativeTessellationControlCounts(uint32_t input,uint32_t output) {
    return input>0 && input<=NativeTessellationMaxControlPoints && output>0 && output<=NativeTessellationMaxControlPoints;
}
inline constexpr uint32_t NativeTessellationFactorCount(uint32_t domain) {
    return domain==1?4u:domain==2?6u:0u;
}
inline constexpr bool NativeTessellationShape(uint32_t input,uint32_t output,uint32_t domain,uint32_t partition,uint32_t topology) {
    return NativeTessellationControlCounts(input,output) &&
        NativeTessellationFactorCount(domain)!=0 && partition<=3 && (topology==2 || topology==3);
}

} // namespace Libs::Graphics
