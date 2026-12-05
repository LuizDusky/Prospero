#pragma once

// Checked host-side ABI for 1 -> 4 and 4 -> 4 quad patches.
// No guest addresses are dereferenced by this helper.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Metal {

struct QuadInvocation {
    uint32_t vertex;
    uint32_t instance;
    bool operator==(const QuadInvocation&) const = default;
};
static_assert(sizeof(QuadInvocation) == 8);

inline constexpr uint32_t MaxQuadPatches = 65536;
inline constexpr uint64_t MaxQuadScratchBytes = 64ull << 20;

// Match the logical V# bounds, not the largest statically referenced byte.
// An empty descriptor is legal and does not authorize any memory access.
// A nonempty descriptor with no address is not an empty resource.
enum class QuadBufferKind { Empty, Backed, Invalid };
struct QuadBufferRange {
    QuadBufferKind kind=QuadBufferKind::Invalid;
    uint64_t address=0;
    uint32_t bytes=0;
};
inline QuadBufferRange PlanQuadBuffer(std::span<const uint32_t,4> words,bool written,bool atomic) {
    if(written || atomic) return {};
    const uint64_t address=uint64_t(words[0])|(uint64_t(words[1]&0xffffu)<<32u);
    const uint32_t stride=(words[1]>>16u)&0x3fffu;
    const uint64_t bytes=uint64_t(words[2])*(stride?stride:1u);
    if(!bytes)return {QuadBufferKind::Empty,0,0};
    if(!address || bytes>(256ull<<20) || (words[3]>>30u)!=0u)return {};
    return {QuadBufferKind::Backed,address,static_cast<uint32_t>(bytes)};
}

// Embedded vertex attributes have already had their byte offsets applied to
// their V# bases. Bind through the last complete element, not the unused
// trailing padding of an interleaved record. Preserve the descriptor's
// logical byte bound, including zero-stride unchecked constant attributes.
inline QuadBufferRange PlanQuadVertexBuffer(std::span<const uint32_t,4> words,uint32_t element_bytes) {
    const uint64_t address=uint64_t(words[0])|(uint64_t(words[1]&0xffffu)<<32u);
    const uint32_t stride=(words[1]>>16u)&0x3fffu,records=words[2];
    const uint32_t oob=(words[3]>>28u)&3u;
    if(!element_bytes || element_bytes>16 || (words[1]>>31u) ||
        (words[3]&(1u<<23u)) || (words[3]>>30u))return {};
    if(!records)return {QuadBufferKind::Empty,0,0};
    const uint64_t logical=stride?uint64_t(stride)*records:(oob==2?element_bytes:records);
    const uint64_t extent=stride?std::min(logical,uint64_t(stride)*(records-1u)+element_bytes):std::min(logical,uint64_t(element_bytes));
    if(!address || !extent || extent>(256ull<<20) || address>UINT64_MAX-extent)return {};
    return {QuadBufferKind::Backed,address,static_cast<uint32_t>(extent)};
}

inline bool BuildQuadInvocations(uint32_t count, int64_t base_vertex, uint32_t instance,
                                 uint32_t index_bytes, std::span<const uint8_t> indices,
                                 std::vector<QuadInvocation>& out, std::string& error) {
    out.clear();
    if(count > MaxQuadPatches || (index_bytes != 0 && index_bytes != 1 && index_bytes != 2 && index_bytes != 4) ||
       indices.size() != uint64_t(count) * index_bytes ||
       base_vertex < INT32_MIN || base_vertex > UINT32_MAX) {
        error = "unsupported patch count, index buffer or base vertex";
        return false;
    }
    std::vector<QuadInvocation> result;
    result.reserve(count);
    for(uint32_t i=0;i<count;++i) {
        uint32_t index=i;
        if(index_bytes) {
            index=0;
            std::memcpy(&index,indices.data()+size_t(i)*index_bytes,index_bytes);
        }
        const int64_t v=base_vertex+index;
        if(v<0 || v>UINT32_MAX) {error="patch vertex index overflow";return false;}
        result.push_back({static_cast<uint32_t>(v),instance});
    }
    out=std::move(result);
    return true;
}

struct QuadScratchSizes {
    size_t local=0, control=0, aux=0, raw_factors=0, faults=0;
};

inline bool GetQuadScratchSizes(uint32_t count,uint32_t local_stride,uint32_t control_stride,
                                uint32_t aux_stride,QuadScratchSizes& out,uint32_t input_cp=1) {
    if(!count || count>MaxQuadPatches || (input_cp!=1 && input_cp!=4 && input_cp!=16 && input_cp!=22) || !local_stride || !control_stride ||
       ((local_stride|control_stride|aux_stride)&3u)) return false;
    const uint64_t local=uint64_t(count)*input_cp*local_stride,control=uint64_t(count)*4*control_stride;
    const uint64_t aux=uint64_t(count)*aux_stride,raw=uint64_t(count)*24,faults=uint64_t(count)*4;
    if(local+control+aux+raw+faults>MaxQuadScratchBytes) return false;
    out={size_t(local),size_t(control),size_t(aux?aux:4),size_t(raw),size_t(faults)};
    return true;
}

// Draw count is the number of input vertices, not the number of patches.
// Validate the complete list before allocating scratch or encoding GPU work.
inline bool QuadPatchCount(uint32_t vertices,uint32_t input_cp,uint32_t& patches) {
    if(!vertices || vertices>MaxQuadPatches || (input_cp!=1 && input_cp!=4 && input_cp!=16 && input_cp!=22) || vertices%input_cp) return false;
    patches=vertices/input_cp;return true;
}

#ifdef __OBJC__
inline bool ConfigureQuadPipeline(MTLRenderPipelineDescriptor* desc,id<MTLFunction> fn,uint32_t topology=3,uint32_t partition=2) {
    if(partition!=2 && partition!=3) return false;
    if((topology!=2 && topology!=3) || !desc || !fn || fn.patchType!=MTLPatchTypeQuad || fn.patchControlPointCount!=4) return false;
    desc.tessellationPartitionMode = partition == 3 ? MTLTessellationPartitionModeFractionalEven
                                                   : MTLTessellationPartitionModeFractionalOdd;
    desc.tessellationFactorFormat=MTLTessellationFactorFormatHalf;
    desc.tessellationFactorStepFunction=MTLTessellationFactorStepFunctionPerPatch;
    desc.tessellationControlPointIndexType=MTLTessellationControlPointIndexTypeNone;
    desc.maxTessellationFactor=64;
    desc.tessellationOutputWindingOrder=topology==2?MTLWindingClockwise:MTLWindingCounterClockwise;
    desc.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;
    return true;
}

// The control shader produces six float32 values. Keep conversion and fault
// containment on the renderer queue so the CPU can encode the following draw.
inline id<MTLComputePipelineState> NewQuadFactorPipeline(id<MTLDevice> device, NSError** error) {
    const char* source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void pack_quad_factors(device const uint* raw [[buffer(0)]],
                              device ushort* packed [[buffer(1)]],
                              device uint* faults [[buffer(2)]],
                              uint patch_index [[thread_position_in_grid]]) {
    const uint base = patch_index * 6u;
    uint flags = faults[patch_index];
    ushort result[6];
    for (uint i = 0; i < 6; ++i) {
        const uint bits = raw[base + i];
        // Unsigned float encoding orders all positive finite values. Permit
        // either signed zero and reject NaN, negatives, infinities and >64.
        if (bits != 0x80000000u && bits > as_type<uint>(64.0f)) flags |= 0x80000000u;
        result[i] = as_type<ushort>(half(as_type<float>(bits)));
        if ((bits & 0x7fffffffu) && !(result[i] & 0x7fffu)) flags |= 0x80000000u;
    }
    faults[patch_index] = flags;
    for (uint i = 0; i < 6; ++i) packed[base + i] = flags ? 0 : result[i];
}
)msl";
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:error];
    if (!library) return nil;
    auto function = [library newFunctionWithName:@"pack_quad_factors"];
    return [device newComputePipelineStateWithFunction:function error:error];
}

// Explicit visibility between serial dispatch phases sharing a compute
// encoder. Keep a full buffer barrier: fault words and all scratch records
// (including readback-phase control data) are producer/consumer dependencies.
inline void QuadPhaseBarrier(id<MTLComputeCommandEncoder> encoder) {
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

inline void EncodeQuadFactors(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                              id<MTLBuffer> raw, id<MTLBuffer> packed, id<MTLBuffer> faults, uint32_t count) {
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:raw offset:0 atIndex:0];
    [encoder setBuffer:packed offset:0 atIndex:1];
    [encoder setBuffer:faults offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(count,1,1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(count,pipeline.threadExecutionWidth),1,1)];
}

// RDNA quad factor ring stores the four outer factors followed by two
// inner factors (Mesa ac_nir_lower_tess_io_to_mem.c, hs_store_tess_factors_for_tessellator).
// Metal uses u=0,v=0,u=1,v=1 and inner U,V in that order (Metal Programming Guide,
// Tessellation chapter). Do not reorder by output winding.
inline bool PackQuadFactors(std::span<const uint32_t> raw,
                            std::span<MTLQuadTessellationFactorsHalf> dst,
                            std::string& error,bool require_equal=false) {
    if(raw.size()!=dst.size()*6) {error="invalid factor storage";return false;}
    // Check every factor before modifying the destination, so a failed
    // conversion cannot partially replace a prior valid patch.
    for(size_t i=0;i<raw.size();++i) {
        const float value=std::bit_cast<float>(raw[i]);
        if(!std::isfinite(value) || value<0 || value>64) {error="invalid guest tessellation factor";return false;}
        if(require_equal && value!=std::bit_cast<float>(raw[(i/6)*6])) {error="unequal quad factors";return false;}
        if(value>0 && static_cast<_Float16>(value)==0) {error="guest factor underflows Metal half";return false;}
    }
    for(size_t i=0;i<dst.size();++i) {
        for(unsigned j=0;j<6;++j) {
            const uint16_t bits=std::bit_cast<uint16_t>(static_cast<_Float16>(std::bit_cast<float>(raw[i*6+j])));
            if(j<4) dst[i].edgeTessellationFactor[j]=bits;
            else dst[i].insideTessellationFactor[j-4]=bits;
        }
    }
    return true;
}
inline bool PackEqualQuadFactors(std::span<const uint32_t> raw,
                                 std::span<MTLQuadTessellationFactorsHalf> dst,
                                 std::string& error) {
    return PackQuadFactors(raw,dst,error,true);
}
#endif

} // namespace Libs::Graphics::Metal
