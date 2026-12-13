#pragma once
#import <Metal/Metal.h>
#include <array>
#include <cstdint>

namespace Libs::Graphics::Metal {
// Cube array descriptors use an inclusive last face, not a count relative
// to the base. Preserve the writer's mip chain for subsequent mip views.
inline id<MTLTexture> CubeArrayTail(id<MTLTexture> writer, uint32_t first, uint32_t last) {
    if (!writer || writer.textureType != MTLTextureType2DArray || writer.width != writer.height ||
        writer.sampleCount != 1 || first > last || last >= writer.arrayLength ||
        last + 1u != writer.arrayLength || first % 6 || writer.arrayLength % 6) return nil;
    if (!first) return writer;
    return [writer newTextureViewWithPixelFormat:writer.pixelFormat textureType:MTLTextureType2DArray
        levels:NSMakeRange(0, writer.mipmapLevelCount) slices:NSMakeRange(first, writer.arrayLength - first)];
}

// A cube is one six-layer allocation, with independent mip chains.
// A 2D view selects exactly one face without copying or losing its mips.
struct CubeRtFaces {
    id<MTLTexture> root=nil;
    std::array<id<MTLTexture>,6> faces{};
    uint32_t base_written=0;
    bool Init(id<MTLTexture> t) {
        if(!t || t.textureType!=MTLTextureType2DArray || t.arrayLength!=6 ||
           t.width!=t.height || !t.mipmapLevelCount || t.sampleCount!=1)return false;
        std::array<id<MTLTexture>,6> v{};
        for(unsigned i=0;i<6;++i) {
            v[i]=[t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D
                  levels:NSMakeRange(0,t.mipmapLevelCount) slices:NSMakeRange(i,1)];
            if(!v[i] || v[i].parentTexture!=t || v[i].width!=t.width ||
               v[i].height!=t.height || v[i].mipmapLevelCount!=t.mipmapLevelCount)return false;
        }
        root=t;faces=v;base_written=0;return true;
    }
    id<MTLTexture> Face(uint32_t slice)const {return slice<faces.size()?faces[slice]:nil;}
    bool Complete()const{return base_written==63u;}
    void NoteRender(uint32_t slice,uint32_t level) {
        if(slice<6 && level==0)base_written|=1u<<slice;
    }
};
}
