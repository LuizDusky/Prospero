#pragma once

// Checked host-side ABI for supported quad and triangle patches.
// No guest addresses are dereferenced by this helper.
#include "../../shader/nativeTessellationShape.h"
#include "../../shader/nativeTessellationFactorMsl.h"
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

#ifdef __OBJC__
// Integer sampled images use exact typed loads. Never bind an integer
// texture to a float declaration or silently reinterpret signed data.
enum class PatchSampleNumeric {Float,Uint,Sint,Invalid};
inline PatchSampleNumeric PatchTextureNumeric(MTLPixelFormat f) {
    switch(f) {
        case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGB10A2Uint: return PatchSampleNumeric::Uint;
        case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint: return PatchSampleNumeric::Sint;
        case MTLPixelFormatInvalid: case MTLPixelFormatStencil8: case MTLPixelFormatX32_Stencil8:
        case MTLPixelFormatDepth32Float_Stencil8: return PatchSampleNumeric::Invalid;
        default:return PatchSampleNumeric::Float;
    }
}
#endif

struct QuadInvocation {
    uint32_t vertex;
    uint32_t instance;
    bool operator==(const QuadInvocation&) const = default;
};
static_assert(sizeof(QuadInvocation) == 8);

inline constexpr uint32_t MaxQuadPatches = 65536;
inline constexpr uint32_t MaxQuadInputControlPoints = NativeTessellationMaxControlPoints;
// The index/vertex list can contain several input control points per patch.
// Keep an independent hard bound before allocating or reading any list.
inline constexpr uint32_t MaxQuadInvocations = MaxQuadPatches * MaxQuadInputControlPoints;
inline constexpr uint64_t MaxQuadScratchBytes = 64ull << 20;
inline constexpr bool SupportedPatchControlPoints(uint32_t input_cp,uint32_t output_cp) {
    return NativeTessellationControlCounts(input_cp,output_cp);
}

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
    if(count > MaxQuadInvocations || (index_bytes != 0 && index_bytes != 1 && index_bytes != 2 && index_bytes != 4) ||
       indices.size() != uint64_t(count) * index_bytes ||
       base_vertex < INT32_MIN || base_vertex > UINT32_MAX) {
        error = "unsupported invocation count, index buffer or base vertex";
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
                                uint32_t aux_stride,QuadScratchSizes& out,uint32_t input_cp=1,uint32_t output_cp=4,uint32_t domain=2) {
    const uint32_t factor_count=NativeTessellationFactorCount(domain);
    if(!factor_count || !count || count>MaxQuadPatches || !SupportedPatchControlPoints(input_cp,output_cp) || !local_stride || !control_stride ||
       ((local_stride|control_stride|aux_stride)&3u)) return false;
    const uint64_t local=uint64_t(count)*input_cp*local_stride,control=uint64_t(count)*output_cp*control_stride;
    const uint64_t aux=std::max<uint64_t>(4,uint64_t(count)*aux_stride),raw=uint64_t(count)*factor_count*4,faults=uint64_t(count)*4;
    const uint64_t invocation_bytes=uint64_t(count)*input_cp*sizeof(QuadInvocation);
    const uint64_t factor_bytes=uint64_t(count)*factor_count*2; // Metal half factors
    if(local+control+aux+raw+faults+invocation_bytes+factor_bytes>MaxQuadScratchBytes) return false;
    out={size_t(local),size_t(control),size_t(aux),size_t(raw),size_t(faults)};
    return true;
}

// Draw count is the number of input vertices, not the number of patches.
// Validate the complete list before allocating scratch or encoding GPU work.
inline bool QuadPatchCount(uint32_t vertices,uint32_t input_cp,uint32_t& patches,uint32_t output_cp=4) {
    if(!vertices || vertices>MaxQuadInvocations || !SupportedPatchControlPoints(input_cp,output_cp) || vertices%input_cp) return false;
    const uint32_t count=vertices/input_cp;
    if(count>MaxQuadPatches)return false;
    patches=count;return true;
}

#ifdef __OBJC__
inline bool ConfigurePatchPipeline(MTLRenderPipelineDescriptor* desc,id<MTLFunction> fn,uint32_t topology=3,uint32_t partition=2) {
    // AMD PART_INTEGER=0, PART_POW2=1; Metal's first two enum values
    // are reversed. Never use a numeric cast for this guest register.
    if(partition>3 || (topology!=2 && topology!=3) || !desc || !fn ||
       (fn.patchType!=MTLPatchTypeQuad && fn.patchType!=MTLPatchTypeTriangle) ||
       fn.patchControlPointCount<=0 || fn.patchControlPointCount>NativeTessellationMaxControlPoints) return false;
    constexpr MTLTessellationPartitionMode partitions[]={MTLTessellationPartitionModeInteger,MTLTessellationPartitionModePow2,
        MTLTessellationPartitionModeFractionalOdd,MTLTessellationPartitionModeFractionalEven};
    desc.tessellationPartitionMode=partitions[partition];
    desc.tessellationFactorFormat=MTLTessellationFactorFormatHalf;
    desc.tessellationFactorStepFunction=MTLTessellationFactorStepFunctionPerPatch;
    desc.tessellationControlPointIndexType=MTLTessellationControlPointIndexTypeNone;
    desc.maxTessellationFactor=64;
    desc.tessellationOutputWindingOrder=topology==2?MTLWindingClockwise:MTLWindingCounterClockwise;
    desc.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;
    return true;
}

inline bool ConfigureQuadPipeline(MTLRenderPipelineDescriptor* desc,id<MTLFunction> fn,uint32_t topology=3,uint32_t partition=2) {
    return fn && fn.patchType==MTLPatchTypeQuad && ConfigurePatchPipeline(desc,fn,topology,partition);
}

// The control shader produces four (triangle) or six (quad) float32 values. Keep conversion and fault
// containment on the renderer queue so the CPU can encode the following draw.
inline id<MTLComputePipelineState> NewPatchFactorPipeline(id<MTLDevice> device, NSError** error,uint32_t factor_count) {
    if(factor_count!=4 && factor_count!=6)return nil;
    static_assert(sizeof(MTLTriangleTessellationFactorsHalf)==8 && sizeof(MTLQuadTessellationFactorsHalf)==12);
    // RDNA triangle ring order: outer0,outer1,outer2,inner0 (Mesa
    // ac_nir_lower_tess_io_to_mem.c). Metal uses the same order. Do not
    // reinterpret triangle data as a six-half quad record.
    const std::string source="#include <metal_stdlib>\nusing namespace metal;\n"+NativePatchFactorPackMsl(factor_count)+R"msl(
kernel void pack_quad_factors(device const uint* raw [[buffer(0)]],
                              device ushort* packed [[buffer(1)]],
                              device atomic_uint* faults [[buffer(2)]],
                              uint patch_index [[thread_position_in_grid]]) {
    kyty_pack_patch_factors(raw,packed,faults,patch_index);
}
)msl";
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:nil error:error];
    if (!library) return nil;
    auto function = [library newFunctionWithName:@"pack_quad_factors"];
    return [device newComputePipelineStateWithFunction:function error:error];
}

inline id<MTLComputePipelineState> NewQuadFactorPipeline(id<MTLDevice> device, NSError** error) {
    return NewPatchFactorPipeline(device,error,6);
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
        if((raw[i]&0x7fffffffu)>=0x7f800000u) {error="non-finite guest tessellation factor";return false;}
        if(require_equal && value!=std::bit_cast<float>(raw[(i/6)*6])) {error="unequal quad factors";return false;}
    }
    for(size_t i=0;i<dst.size();++i) {
        bool culled=false;
        for(unsigned j=0;j<4;++j){const auto word=raw[i*6+j];culled|=(word>>31)!=0 || (word&0x7fffffffu)==0;}
        for(unsigned j=0;j<6;++j) {
            const auto word=raw[i*6+j];const auto level=(word>>31)?0x3f800000u:std::clamp(word,0x3f800000u,0x42800000u);
            const uint16_t bits=culled?0:std::bit_cast<uint16_t>(static_cast<_Float16>(std::bit_cast<float>(level)));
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
