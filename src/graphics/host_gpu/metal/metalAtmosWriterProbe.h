#pragma once
// Observe actual GPU-produced volumes at the writer, before later writes can
// change them. No shader edits, guest writes, CPU wait or fake completion.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

namespace Libs::Graphics::Metal {
struct AtmosVoxel {float r,g,b,a;};
static_assert(sizeof(AtmosVoxel)==16);
inline constexpr uint32_t AtmosSampleCount=225;
struct AtmosSampleStats {
    uint32_t zero=0,nonfinite=0,nonzero=0;
    std::array<double,3> sum{};
};
inline AtmosSampleStats AnalyzeAtmosSamples(std::span<const AtmosVoxel> samples) {
    AtmosSampleStats result{};
    for(const auto& v:samples) {
        if(!std::isfinite(v.r)||!std::isfinite(v.g)||!std::isfinite(v.b)){++result.nonfinite;continue;}
        if(v.r==0 && v.g==0 && v.b==0){++result.zero;continue;}
        ++result.nonzero;
        result.sum[0]+=v.r;result.sum[1]+=v.g;result.sum[2]+=v.b;
    }
    return result;
}
inline bool AtmosProbeFormat(MTLPixelFormat fmt) {
    return fmt==MTLPixelFormatRG11B10Float || fmt==MTLPixelFormatRGBA32Float || fmt==MTLPixelFormatRGBA16Float;
}
inline id<MTLComputePipelineState> MakeAtmosWriterProbePipeline(id<MTLDevice> device) {
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void atmos_writer_sample(texture3d<float,access::read> src [[texture(0)]], "
         "device float4* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
         " if(i>=225) return; uint x=i%5, y=(i/5)%5, z=i/25;"
         " uint3 p=uint3((src.get_width()-1)*x/4,(src.get_height()-1)*y/4,(src.get_depth()-1)*z/8);"
         " out[i]=src.read(p,0); }" options:nil error:&error];
    return lib?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"atmos_writer_sample"] error:&error]:nil;
}
inline bool EncodeAtmosWriterProbe(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pipeline,
    id<MTLTexture> texture,id<MTLBuffer> output) {
    if(!enc||!pipeline||!texture||!output||texture.textureType!=MTLTextureType3D||
       !AtmosProbeFormat(texture.pixelFormat)||!(texture.usage&MTLTextureUsageShaderRead)||
       texture.width==0||texture.height==0||texture.depth==0||
       output.length<AtmosSampleCount*sizeof(AtmosVoxel))return false;
    [enc setComputePipelineState:pipeline];[enc setTexture:texture atIndex:0];[enc setBuffer:output offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(AtmosSampleCount,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
    return true;
}
// The integration shader explicitly writes 64512 to all three channels
// beyond its integration interval. Do not let that marker dominate the
// summary of real integrated scattering. Preserve the original stats.
struct AtmosIntegratedStats {
    uint32_t markers=0,valid=0,nonfinite=0;
    std::array<double,3> sum{};
};
inline AtmosIntegratedStats AnalyzeIntegratedAtmos(std::span<const AtmosVoxel> samples) {
    AtmosIntegratedStats r{};
    for(const auto& v:samples) {
        if(!std::isfinite(v.r)||!std::isfinite(v.g)||!std::isfinite(v.b)){++r.nonfinite;continue;}
        if(v.r==64512.f&&v.g==64512.f&&v.b==64512.f){++r.markers;continue;}
        ++r.valid;r.sum[0]+=v.r;r.sum[1]+=v.g;r.sum[2]+=v.b;
    }
    return r;
}
inline bool AtmosDepthProbeFormat(MTLPixelFormat f) {
    return f==MTLPixelFormatR16Float||f==MTLPixelFormatR32Float;
}
struct AtmosDepthPlan {uint32_t level=0,w=0,h=0,count=0;};
inline bool MakeAtmosDepthPlan(id<MTLTexture> texture,uint32_t level,AtmosDepthPlan& plan) {
    plan={};
    if(!texture||texture.textureType!=MTLTextureType2D||!AtmosDepthProbeFormat(texture.pixelFormat)||
       !(texture.usage&MTLTextureUsageShaderRead)||level>=texture.mipmapLevelCount||level>=32)return false;
    const uint64_t w=std::max<NSUInteger>(1,texture.width>>level),h=std::max<NSUInteger>(1,texture.height>>level);
    if(w>UINT32_MAX||h>UINT32_MAX||w*h>65536)return false;
    plan={level,uint32_t(w),uint32_t(h),uint32_t(w*h)};return true;
}
inline id<MTLComputePipelineState> MakeAtmosDepthProbePipeline(id<MTLDevice> device) {
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct Plan{uint level,w,h,count;};"
         "kernel void depth_sample(texture2d<float,access::read> src [[texture(0)]],device float* out [[buffer(0)]],constant Plan& p [[buffer(1)]],uint i [[thread_position_in_grid]]){"
         "if(i<p.count)out[i]=src.read(uint2(i%p.w,i/p.w),p.level).x;}" options:nil error:&error];
    return lib?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"depth_sample"] error:&error]:nil;
}
inline bool EncodeAtmosDepthProbe(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pipeline,
    id<MTLTexture> texture,id<MTLBuffer> output,const AtmosDepthPlan& plan) {
    AtmosDepthPlan check{};
    if(!enc||!pipeline||!output||!MakeAtmosDepthPlan(texture,plan.level,check)||
       check.w!=plan.w||check.h!=plan.h||check.count!=plan.count||
       output.length<uint64_t(plan.count)*4)return false;
    [enc setComputePipelineState:pipeline];[enc setTexture:texture atIndex:0];[enc setBuffer:output offset:0 atIndex:0];
    [enc setBytes:&plan length:sizeof(plan) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(plan.count,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
    return true;
}
// Read each actual GPU-produced cube face at 25 fixed coordinates.
// This samples an array texture, not the guest backing or a new lookup.
inline constexpr uint32_t SkyFaceSampleCount=25,SkyCubeSampleCount=150;
inline id<MTLComputePipelineState> MakeSkyWriterProbePipeline(id<MTLDevice> device) {
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void sky_writer_sample(texture2d_array<float,access::read> src [[texture(0)]],device float4* out [[buffer(0)]],uint i [[thread_position_in_grid]]) {"
         "if(i>=150)return; uint x=i%5,y=(i/5)%5,face=i/25;"
         "out[i]=src.read(uint2((src.get_width()-1)*x/4,(src.get_height()-1)*y/4),face,0);}" options:nil error:&error];
    return lib?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sky_writer_sample"] error:&error]:nil;
}
inline bool EncodeSkyWriterProbe(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pipeline,
    id<MTLTexture> texture,id<MTLBuffer> output) {
    if(!enc||!pipeline||!texture||!output||texture.textureType!=MTLTextureType2DArray||
       texture.arrayLength!=6||!AtmosProbeFormat(texture.pixelFormat)||!(texture.usage&MTLTextureUsageShaderRead)||
       texture.width==0||texture.height==0||output.length<SkyCubeSampleCount*sizeof(AtmosVoxel))return false;
    [enc setComputePipelineState:pipeline];[enc setTexture:texture atIndex:0];[enc setBuffer:output offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(SkyCubeSampleCount,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
    return true;
}
} // namespace Libs::Graphics::Metal
