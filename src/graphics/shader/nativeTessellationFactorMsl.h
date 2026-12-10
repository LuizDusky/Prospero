#pragma once

#include "nativeTessellationShape.h"
#include <string>
#include <string_view>

namespace Libs::Graphics {
// One canonical factor conversion for separate dispatch and fused HS.
// The caller must order every factor and fault producer before this call.
inline std::string NativePatchFactorPackMsl(uint32_t factor_count) {
    if(factor_count!=4 && factor_count!=6)return {};
    return "#define PATCH_FACTORS "+std::to_string(factor_count)+"u\n#define PATCH_EDGES "+std::to_string(factor_count==4?3:4)+"u\n#define FACTOR_FAULT "+std::to_string(NativeTessellationFactorFault)+"u\n"+R"msl(
inline void kyty_pack_patch_factors(device const uint* raw,device ushort* packed,
                                    device atomic_uint* faults,uint patch_index) {
    const uint base = patch_index * PATCH_FACTORS;
    uint flags = atomic_load_explicit(faults + patch_index, memory_order_relaxed);
    ushort result[PATCH_FACTORS];
    bool culled = false;
    for (uint i = 0; i < PATCH_FACTORS; ++i) {
        const uint bits = raw[base + i];
        const uint magnitude = bits & 0x7fffffffu;
        // Metal Programming Guide, Tessellation / Rules for Discarding Patches:
        // a nonpositive edge discards the patch, a nonpositive inside level
        // is clamped. Keep non-finite producer results as diagnostics: the
        // NaN initializer may mean a missing store, not an intentional cull.
        if (magnitude >= 0x7f800000u) { flags |= FACTOR_FAULT; result[i]=0; continue; }
        const bool nonpositive = (bits & 0x80000000u) || magnitude==0u;
        if (i < PATCH_EDGES && nonpositive) culled=true;
        // Clamp finite values to the existing native [1,64] envelope before
        // fp16 conversion. Metal applies its partition-specific bounds next.
        // In particular, a positive float32 must not round to a culling zero.
        const uint level = nonpositive ? 0x3f800000u : clamp(magnitude,0x3f800000u,0x42800000u);
        result[i] = as_type<ushort>(half(as_type<float>(level)));
    }
    atomic_store_explicit(faults + patch_index, flags, memory_order_relaxed);
    for (uint i = 0; i < PATCH_FACTORS; ++i) packed[base + i] = (flags || culled) ? 0 : result[i];
}
#undef PATCH_FACTORS
#undef PATCH_EDGES
#undef FACTOR_FAULT
)msl";
}

// Only rewrite the precise entry ABI emitted by the native HS backend.
// Return from the original helper is not a return from the wrapper kernel:
// all lanes reconverge at the final barrier before lane zero reads factors.
// A readback pass never packs the deliberately unwritten phase-zero factors.
inline bool FuseNativePatchFactors(std::string& source,uint32_t count,bool readback,bool subgroup) {
    if(count!=4 && count!=6)return false;
    constexpr std::string_view prefix="\nkernel void main0(";
    const auto pos=source.find(prefix);if(pos==std::string::npos || source.find(prefix,pos+1)!=std::string::npos)return false;
    std::string args="constant KytyArgumentBuffer& ab [[buffer(0)]], constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]], device const uint* tess_local [[buffer(3)]], device uint* tess_control [[buffer(4)]], device uint* tess_aux [[buffer(5)]], device uint* tess_factors [[buffer(6)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_patch [[threadgroup_position_in_grid]], uint liid [[thread_index_in_threadgroup]]";
    std::string call="ab, pc_data, sizes, tess_local, tess_control, tess_aux, tess_factors, tess_count, tess_fault, tess_patch, liid";
    if(readback){args+=", constant uint& tess_phase [[buffer(9)]]";call+=", tess_phase";}
    if(subgroup){args+=", uint tess_simd_width [[threads_per_simdgroup]], uint tess_simd_lane [[thread_index_in_simdgroup]]";call+=", tess_simd_width, tess_simd_lane";}
    const auto old=std::string(prefix)+args+") {";
    if(source.compare(pos,old.size(),old)!=0)return false;
    auto plain=args;
    size_t at=0;
    while((at=plain.find(" [[",at))!=std::string::npos){const auto end=plain.find("]]",at);if(end==std::string::npos)return false;plain.erase(at,end+2-at);}
    source.replace(pos,old.size(),"\ninline void kyty_hs_impl("+plain+") {");
    source+="\n"+NativePatchFactorPackMsl(count)+"\nkernel void main0("+args+", device ushort* tess_packed [[buffer(10)]]) {\n";
    source+="    if(tess_patch >= tess_count) return;\n    kyty_hs_impl("+call+");\n";
    if(readback)source+="    if(tess_phase == 0u) return;\n";
    source+="    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n    if(liid == 0u) kyty_pack_patch_factors(tess_factors,tess_packed,tess_fault,tess_patch);\n}\n";
    return true;
}
} // namespace Libs::Graphics
