#pragma once
#include <array>
#include <cstdint>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

namespace Libs::Graphics::Metal {
// A unit sampled volume with only ZERO/ONE component selectors needs no
// guest texel. Materialize those selected channels in a correctly typed
// texture. Do not apply the selectors again to the returned object.
inline bool ConstantVolumeSelectors(const std::array<uint32_t,4>& selectors) {
    for(auto c:selectors)if(c>1)return false;
    return true;
}
inline id<MTLTexture> MakeConstantVolume(id<MTLDevice> device,MTLPixelFormat format,
    const std::array<uint32_t,4>& selectors) {
    if(!device||!ConstantVolumeSelectors(selectors)||
       (format!=MTLPixelFormatRGBA32Float && format!=MTLPixelFormatRGBA32Uint && format!=MTLPixelFormatRGBA32Sint))return nil;
    MTLTextureDescriptor* desc=[[MTLTextureDescriptor alloc] init];
    desc.textureType=MTLTextureType3D;desc.pixelFormat=format;
    desc.width=desc.height=desc.depth=1;
    desc.mipmapLevelCount=1;desc.storageMode=MTLStorageModeShared;
    desc.usage=MTLTextureUsageShaderRead;
    auto image=[device newTextureWithDescriptor:desc];
    if(!image)return nil;
    std::array<uint32_t,4> words=selectors;
    if(format==MTLPixelFormatRGBA32Float)for(auto& w:words)w=w?0x3f800000u:0u;
    [image replaceRegion:MTLRegionMake3D(0,0,0,1,1,1) mipmapLevel:0 slice:0
         withBytes:words.data() bytesPerRow:16 bytesPerImage:16];
    return image;
}
inline bool VolumeShapeMatches(id<MTLTexture> image,uint32_t w,uint32_t h,uint32_t d) {
    return image && image.textureType==MTLTextureType3D &&
           image.width==w && image.height==h && image.depth==d;
}
} // namespace Libs::Graphics::Metal
