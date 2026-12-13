#pragma once
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>

namespace Libs::Graphics::Metal {
// One row per layer and mip. Each lane visits a disjoint set of pixels.
// Read RGB only because the implicit alpha of RG11B10 is always one.
struct CubeLane { uint32_t nonzero, invalid; float peak; uint32_t count; };
constexpr unsigned CubeLanes = 256;
inline id<MTLComputePipelineState> MakeCubeAudit(id<MTLDevice> device) {
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
    else options.fastMathEnabled = NO;
    auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void audit_cube(texture2d_array<float,access::read> src [[texture(0)]],
                       device uint4* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint lane = i % 256, row = i / 256, level = row / src.get_array_size();
    uint width = src.get_width(level), pixels = width * src.get_height(level);
    uint nz = 0, bad = 0, count = 0;
    float peak = 0;
    for (uint p = lane; p < pixels; p += 256) {
        float3 v = src.read(uint2(p % width, p / width), row % src.get_array_size(), level).rgb;
        ++count;
        if (!all(isfinite(v))) { ++bad; continue; }
        nz += any(v != 0.0f);
        peak = max(peak, max(v.x, max(v.y, v.z)));
    }
    out[i] = uint4(nz, bad, as_type<uint>(peak), count);
}
)msl"] options:options error:&error];
    if (!lib) { NSLog(@"Cube audit compilation failed %@", error); return nil; }
    return [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"audit_cube"] error:&error];
}
inline id<MTLBuffer> EncodeCubeAudit(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipe,
                                    id<MTLTexture> t) {
    if (!pipe || !enc || !t || t.textureType != MTLTextureType2DArray ||
        t.pixelFormat != MTLPixelFormatRG11B10Float || !(t.usage & MTLTextureUsageShaderRead) ||
        t.width != t.height || t.width > 512 || t.arrayLength > 24 || t.arrayLength % 6) return nil;
    const NSUInteger lanes = CubeLanes * t.arrayLength * t.mipmapLevelCount;
    auto b = [t.device newBufferWithLength:lanes * sizeof(CubeLane) options:MTLResourceStorageModeShared];
    if (!b) return nil;
    [enc setComputePipelineState:pipe];
    [enc setTexture:t atIndex:0];
    [enc setBuffer:b offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(lanes,1,1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64,pipe.maxTotalThreadsPerThreadgroup),1,1)];
    return b;
}
inline CubeLane CubeRow(const CubeLane* lanes, unsigned row) {
    CubeLane result{};
    for (unsigned i = 0; i < CubeLanes; ++i) {
        const auto& part = lanes[row * CubeLanes + i];
        result.nonzero += part.nonzero;
        result.invalid += part.invalid;
        result.peak = std::max(result.peak, part.peak);
        result.count += part.count;
    }
    return result;
}
}
