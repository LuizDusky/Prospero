#pragma once
#import <Metal/Metal.h>
#include <cstdint>
#include <span>
#include <cstring>
#include <vector>
namespace Libs::Graphics::Metal {
// Only a proven single-slice, single-level integer view of existing storage.
// Never reinterpret a multi-layer allocation as one layer, or invent data.
inline bool CanMakeExactSingleSliceArray(id<MTLTexture> texture,uint32_t w,uint32_t h,
    uint32_t last_slice,uint32_t base_slice,uint32_t base_mip,uint32_t last_mip,uint32_t max_mip,
    MTLPixelFormat expected) {
    return texture && texture.textureType==MTLTextureType2D &&
        texture.width==w && texture.height==h && texture.depth==1 &&
        texture.arrayLength==1 && texture.sampleCount==1 && texture.mipmapLevelCount==1 &&
        texture.pixelFormat==expected && expected!=MTLPixelFormatInvalid &&
        !last_slice && !base_slice && !base_mip && !last_mip && !max_mip;
}
inline id<MTLTexture> MakeExactSingleSliceArray(id<MTLTexture> source) {
    if(!source || source.textureType!=MTLTextureType2D || source.mipmapLevelCount!=1)return nil;
    auto view=[source newTextureViewWithPixelFormat:source.pixelFormat textureType:MTLTextureType2DArray
        levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
    if(!view || view.textureType!=MTLTextureType2DArray || view.arrayLength!=1 ||
        view.width!=source.width || view.height!=source.height || view.pixelFormat!=source.pixelFormat)return nil;
    return view;
}
struct LinearArrayCopyPlan {
    uint32_t width=0,height=0,layers=0,bpp=0;
    uint64_t row_bytes=0,slice_bytes=0,total_bytes=0;
};
inline bool MakeLinearArrayCopyPlan(uint32_t w,uint32_t h,uint32_t layers,uint32_t bpp,
    uint64_t row,uint64_t slice,LinearArrayCopyPlan& out) {
    out={};
    if(!w||!h||!layers||layers>2048||!bpp||bpp>16||row<uint64_t(w)*bpp||
       row%256||row>UINT64_MAX/h||slice<row*h||slice%256||slice>UINT64_MAX/layers)return false;
    out={w,h,layers,bpp,row,slice,slice*layers};
    return true;
}
inline bool EncodeLinearArrayCopy(id<MTLBlitCommandEncoder> enc,id<MTLBuffer> source,uint64_t offset,
    id<MTLTexture> dest,const LinearArrayCopyPlan& p) {
    LinearArrayCopyPlan check{};
    if(!MakeLinearArrayCopyPlan(p.width,p.height,p.layers,p.bpp,p.row_bytes,p.slice_bytes,check)||
       check.total_bytes!=p.total_bytes||!enc||!source||!dest||offset%p.bpp||
       offset>source.length||p.total_bytes>source.length-offset||
       dest.textureType!=MTLTextureType2DArray||dest.width!=p.width||dest.height!=p.height||
       dest.arrayLength!=p.layers||dest.mipmapLevelCount!=1)return false;
    for(uint32_t layer=0;layer<p.layers;++layer)
        [enc copyFromBuffer:source sourceOffset:offset+layer*p.slice_bytes
            sourceBytesPerRow:p.row_bytes sourceBytesPerImage:p.slice_bytes
            sourceSize:MTLSizeMake(p.width,p.height,1) toTexture:dest destinationSlice:layer
            destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    return true;
}
// The CPU snapshot is ONLY valid after all prior GPU producers really
// complete and the guest mapping is revalidated. Compare full bytes,
// not a hash, address, or flip counter. Padding differences conservatively
// cause a miss. Commit the cache key only after a successful GPU encode.
class ExactLinearArraySnapshot {
public:
    bool Matches(std::span<const uint8_t> bytes)const {
        return !data.empty() && data.size()==bytes.size() &&
            std::memcmp(data.data(),bytes.data(),bytes.size())==0;
    }
    bool Remember(std::span<const uint8_t> bytes){
        if(bytes.empty()||bytes.size()>(2ull<<20)){Invalidate();return false;}
        data.assign(bytes.begin(),bytes.end());return true;
    }
    void Invalidate(){data.clear();}
private:
    std::vector<uint8_t> data;
};
// One typed dispatch instead of one blit command per slice. The caller
// must retain the same proven GPU ordering as the original blit path.
inline id<MTLComputePipelineState> MakeLinearRG32ArrayCopyPipeline(id<MTLDevice> dev){
    if(!dev)return nil;
    NSError* error=nil;
    auto lib=[dev newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct Layout { uint w,h,layers,row_words,slice_words; };\n"
         "kernel void kyty_linear_rg32_array_copy(device const uint* src [[buffer(0)]],"
         "constant Layout& p [[buffer(1)]],texture2d_array<uint,access::write> dst [[texture(0)]],"
         "uint3 xy [[thread_position_in_grid]]){"
         " if(xy.x>=p.w || xy.y>=p.h || xy.z>=p.layers)return;"
         " uint i=xy.z*p.slice_words+xy.y*p.row_words+xy.x*2;"
         " dst.write(uint4(src[i],src[i+1],0,1),xy.xy,xy.z); }"
        options:nil error:&error];
    return lib?[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kyty_linear_rg32_array_copy"] error:&error]:nil;
}
inline bool EncodeLinearRG32ArrayCopy(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pipeline,
    id<MTLBuffer> source,uint64_t offset,id<MTLTexture> dest,const LinearArrayCopyPlan& p){
    LinearArrayCopyPlan check{};
    if(!MakeLinearArrayCopyPlan(p.width,p.height,p.layers,p.bpp,p.row_bytes,p.slice_bytes,check)||
       check.total_bytes!=p.total_bytes||p.bpp!=8||p.total_bytes/4>UINT32_MAX||
       !enc||!pipeline||!source||!dest||offset%8||
       offset>source.length||p.total_bytes>source.length-offset||
       dest.textureType!=MTLTextureType2DArray||dest.pixelFormat!=MTLPixelFormatRG32Uint||
       !(dest.usage&MTLTextureUsageShaderWrite)||dest.width!=p.width||dest.height!=p.height||
       dest.arrayLength!=p.layers||dest.mipmapLevelCount!=1)return false;
    const uint32_t layout[5]={p.width,p.height,p.layers,uint32_t(p.row_bytes/4),uint32_t(p.slice_bytes/4)};
    [enc setComputePipelineState:pipeline];[enc setBuffer:source offset:offset atIndex:0];
    [enc setBytes:layout length:sizeof(layout) atIndex:1];[enc setTexture:dest atIndex:0];
    [enc dispatchThreads:MTLSizeMake(p.width,p.height,p.layers) threadsPerThreadgroup:MTLSizeMake(8,4,1)];
    return true;
}
} // namespace Libs::Graphics::Metal
