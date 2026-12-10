#pragma once
#include <string>
#include <string_view>
#include <cstdint>
#include "nativeTessellationShape.h"

namespace Libs::Graphics {
// Both sources must be successfully emitted native patch stages with proven
// patch-local writes and no guest memory side effects. The renderer supplies
// separate immutable argument/push/size bindings. We keep device scratch and
// the exact original record addressing; only the dispatch boundary changes.
// One 64-lane group owns exactly one patch. LS runs on input CP lanes, then
// every lane meets a device/threadgroup barrier before entering the original HS.
inline bool FuseNativePatchPhases(std::string_view ls,std::string_view hs,uint32_t cp,bool readback,std::string& out) {
    if(!cp || cp>NativeTessellationMaxControlPoints)return false;
    const std::string common="constant KytyArgumentBuffer& ab [[buffer(0)]], constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]]";
    const std::string local_args=common+", device const uint2* tess_invocations [[buffer(2)]], device uint* tess_local [[buffer(3)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_vertex [[thread_position_in_grid]]";
    std::string control_args=common+", device const uint* tess_local [[buffer(3)]], device uint* tess_control [[buffer(4)]], device uint* tess_aux [[buffer(5)]], device uint* tess_factors [[buffer(6)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_patch [[threadgroup_position_in_grid]], uint liid [[thread_index_in_threadgroup]]";
    if(readback)control_args+=", constant uint& tess_phase [[buffer(9)]]";
    const bool subgroup=hs.find("uint tess_simd_width [[threads_per_simdgroup]]")!=hs.npos;
    if(subgroup)control_args+=", uint tess_simd_width [[threads_per_simdgroup]], uint tess_simd_lane [[thread_index_in_simdgroup]]";
    control_args+=", device ushort* tess_packed [[buffer(10)]]";
    const auto plain=[](std::string args){size_t at=0;while((at=args.find(" [[",at))!=args.npos){const auto end=args.find("]]",at);if(end==args.npos)return std::string{};args.erase(at,end+2-at);}return args;};
    auto wrap=[&](std::string_view src,const std::string& args,const char* ns,std::string& dst,bool hull){
        constexpr std::string_view prefix="\nkernel void main0(";
        const auto pos=src.find(prefix);const auto signature=std::string(prefix)+args+") {";
        if(pos==src.npos || src.find(prefix,pos+1)!=src.npos || src.substr(pos,signature.size())!=signature)return false;
        if(!hull) {
            const auto body=src.substr(pos+signature.size());
            if(body.find("const uint tess_patch=tess_vertex/"+std::to_string(cp)+"u;")==body.npos ||
               body.find("threadgroup_barrier")!=body.npos || body.find("simd_")!=body.npos ||
               body.find("kyty_ballot(")!=body.npos || body.find("kyty_shuffle")!=body.npos)return false;
        }
        // Only the known emitter preamble and factor-pack macros are allowed.
        // Avoid accidental macro leakage between independent shader namespaces.
        std::string body(src);body.replace(pos,signature.size(),"\ninline void entry("+plain(args)+") {");
        dst="\nnamespace "+std::string(ns)+" {\n";
        for(size_t a=0;a<body.size();){const auto e=body.find('\n',a);const auto len=e==body.npos?body.size()-a:e-a;const auto line=std::string_view(body).substr(a,len);
            if(line=="#include <metal_stdlib>" || line=="#include <simd/simd.h>"){}
            else {
                if(line.starts_with('#') && !(hull && (line.starts_with("#define PATCH_FACTORS ") || line.starts_with("#define PATCH_EDGES ") || line.starts_with("#define FACTOR_FAULT ") || line=="#undef PATCH_FACTORS" || line=="#undef PATCH_EDGES" || line=="#undef FACTOR_FAULT")))return false;
                dst.append(line);dst+='\n';
            }
            if(e==body.npos)break;a=e+1;
        }
        dst+="}\n";return true;
    };
    // Keep identical language/precision profiles. A different language mode
    // may change semantics of either source and is not eligible in this pass.
    constexpr std::string_view coherent="// KYTY_MSL_DEVICE_COHERENCE_3_2";
    const bool lc=ls.find(coherent)!=ls.npos,hc=hs.find(coherent)!=hs.npos;
    if(lc!=hc)return false;
    std::string l,h;
    if(!wrap(ls,local_args,"KytyLocal",l,false)||!wrap(hs,control_args,"KytyHull",h,true))return false;
    out="// generated native patch phase fusion v1\n";
    if(lc)out+=std::string(coherent)+"\n";
    out+="#include <metal_stdlib>\n#include <simd/simd.h>\nusing namespace metal;\n"+l+h;
    auto entry=control_args;
    const auto at=entry.find("device const uint* tess_local");if(at==entry.npos)return false;
    entry.replace(at,std::string("device const uint*").size(),"device uint*");
    // Qualify only the original HS types, not resources shared by both stages.
    entry.replace(entry.find("KytyArgumentBuffer"),std::string("KytyArgumentBuffer").size(),"KytyHull::KytyArgumentBuffer");
    entry.replace(entry.find("PushData"),std::string("PushData").size(),"KytyHull::PushData");
    out+="\nkernel void main0("+entry+", constant KytyLocal::KytyArgumentBuffer& local_ab [[buffer(11)]], constant KytyLocal::PushData& local_push [[buffer(12)]], constant uint* local_sizes [[buffer(26)]], device const uint2* tess_invocations [[buffer(2)]]) {\n";
    out+="    if(tess_patch >= tess_count) return;\n";
    if(readback)out+="    if(tess_phase == 0u) {\n";
    out+="    if(liid < "+std::to_string(cp)+"u) KytyLocal::entry(local_ab,local_push,local_sizes,tess_invocations,tess_local,tess_count,tess_fault,tess_patch * "+std::to_string(cp)+"u + liid);\n";
    out+="    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n";
    if(readback)out+="    }\n";
    out+="    KytyHull::entry(ab,pc_data,sizes,tess_local,tess_control,tess_aux,tess_factors,tess_count,tess_fault,tess_patch,liid";
    if(readback)out+=",tess_phase";
    if(subgroup)out+=",tess_simd_width,tess_simd_lane";
    out+=",tess_packed);\n}\n";return true;
}
} // namespace Libs::Graphics
