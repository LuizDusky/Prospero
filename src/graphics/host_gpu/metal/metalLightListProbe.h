#pragma once
// Diagnostic only. The original guest shader decodes three counts out of
// the sampled integer texture's Y component. Observe GPU-visible words
// without changing either texture, guest list buffer, or shader execution.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

namespace Libs::Graphics::Metal {
struct LightListSample {uint32_t first,packed;};
static_assert(sizeof(LightListSample)==8);
struct LightListProbePlan {
    uint32_t width=0,height=0,layers=0,total=0,count=0;
    static constexpr uint32_t MaxSamples=65536;
};
inline bool MakeLightListProbePlan(uint64_t w,uint64_t h,uint64_t layers,LightListProbePlan& p) {
    p={};
    if(!w||!h||!layers||w>UINT32_MAX||h>UINT32_MAX||layers>UINT32_MAX||
        w>UINT32_MAX/h || w*h>UINT32_MAX/layers)return false;
    const auto total=uint32_t(w*h*layers);
    p={uint32_t(w),uint32_t(h),uint32_t(layers),total,std::min(total,LightListProbePlan::MaxSamples)};
    return true;
}
inline bool LightListProbeFormat(MTLPixelFormat f) {
    return f==MTLPixelFormatRG32Uint || f==MTLPixelFormatRGBA32Uint ||
        f==MTLPixelFormatRG16Uint || f==MTLPixelFormatRGBA16Uint ||
        f==MTLPixelFormatRG8Uint || f==MTLPixelFormatRGBA8Uint;
}
struct LightListStats {
    std::array<uint32_t,3> maximum{};
    std::array<uint64_t,3> sum{};
    uint32_t max_total=0,nonempty=0,outside_list=0,above_guard=0;
    LightListSample worst{};
};
inline LightListStats AnalyzeLightList(std::span<const LightListSample> samples,uint64_t list_words) {
    LightListStats s{};
    for(auto row:samples) {
        const std::array<uint32_t,3> count{row.packed&0xffffu,(row.packed>>16u)&255u,row.packed>>24u};
        uint32_t total=0;
        for(size_t i=0;i<3;++i){s.maximum[i]=std::max(s.maximum[i],count[i]);s.sum[i]+=count[i];total+=count[i];}
        if(total>s.max_total){s.max_total=total;s.worst=row;}
        s.nonempty+=total!=0;
        s.above_guard+=count[0]>8192u;
        // This is the declared linear list extent, not proof of which
        // cells the actual shader accesses or whether every cell is live.
        s.outside_list+=total!=0 && uint64_t(row.first)+total>list_words;
    }
    return s;
}
inline id<MTLComputePipelineState> MakeLightListProbePipeline(id<MTLDevice> dev) {
    NSError* error=nil;
    auto lib=[dev newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct Plan { uint w,h,layers,total,count; };\n"
         "kernel void kyty_light_probe(texture2d_array<uint,access::read> tex [[texture(0)]], "
         "device uint2* out [[buffer(0)]], constant Plan& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
         " if(i>=p.count) return; uint at=uint(ulong(i)*ulong(p.total)/ulong(p.count)); "
         " uint x=at%p.w; at/=p.w; uint y=at%p.h; uint z=at/p.h;"
         " out[i]=tex.read(uint2(x,y),z,0).xy; }"
        options:nil error:&error];
    if(!lib)return nil;
    return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kyty_light_probe"] error:&error];
}
inline bool EncodeLightListProbe(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pipeline,
    id<MTLTexture> texture,id<MTLBuffer> output,const LightListProbePlan& plan) {
    if(!enc||!pipeline||!texture||!output||texture.textureType!=MTLTextureType2DArray||
        !LightListProbeFormat(texture.pixelFormat)||
        plan.width!=texture.width||plan.height!=texture.height||plan.layers!=texture.arrayLength||
        !plan.count||output.length<uint64_t(plan.count)*sizeof(LightListSample))return false;
    LightListProbePlan expected{};
    if(!MakeLightListProbePlan(texture.width,texture.height,texture.arrayLength,expected)||
       expected.total!=plan.total||expected.count!=plan.count)return false;
    [enc setComputePipelineState:pipeline];
    [enc setTexture:texture atIndex:0];[enc setBuffer:output offset:0 atIndex:0];
    [enc setBytes:&plan length:sizeof(plan) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(plan.count,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
    return true;
}
} // namespace Libs::Graphics::Metal
