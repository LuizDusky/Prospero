#pragma once
#import <Metal/Metal.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include "graphics/host_gpu/metal/metalOrder.h"

namespace Libs::Graphics::Metal {
// A deterministic packed-word probe of the actual typed texture. Metal
// may canonicalize NaN payloads during a typed blit; the classification
// remains meaningful. No shader math, format view, CPU access to guest
// memory or substitution of invalid data.
struct HdrAuditPlan {
    static constexpr unsigned Side=16, Grid=3, Tiles=Grid*Grid, Row=256;
    static constexpr unsigned TileBytes=Row*Side, Bytes=TileBytes*Tiles;
    static constexpr unsigned Samples=Side*Side*Tiles;
    unsigned width=0,height=0;
    bool Valid()const{return width>=Side*Grid && height>=Side*Grid && width<=16384 && height<=16384;}
    unsigned X(unsigned tile)const{return (width-Side)*(tile%Grid)/(Grid-1);}
    unsigned Y(unsigned tile)const{return (height-Side)*(tile/Grid)/(Grid-1);}
};
struct HdrAuditStats {
    unsigned nan[3]{},inf[3]{},bad_pixels=0,zero_pixels=0;
    // Peak finite channel in the top, middle and bottom sample rows.
    // A zero peak with no valid samples is not a black region.
    std::array<unsigned, HdrAuditPlan::Grid> valid{};
    std::array<float, HdrAuditPlan::Grid> peak{};
    unsigned first_bad=UINT32_MAX,first_word=0;
};
inline HdrAuditStats AnalyzePackedHdr(const void* data,const HdrAuditPlan& p) {
    HdrAuditStats s{};
    if(!data || !p.Valid())return s;
    const auto* bytes=static_cast<const uint8_t*>(data);
    for(unsigned t=0;t<p.Tiles;++t)for(unsigned y=0;y<p.Side;++y)for(unsigned x=0;x<p.Side;++x){
        uint32_t word=0;
        std::memcpy(&word,bytes+t*p.TileBytes+y*p.Row+x*4,4);
        const uint32_t c[3]={word&0x7ffu,(word>>11)&0x7ffu,word>>22};
        bool bad=false;
        for(unsigned k=0;k<3;++k){
            const unsigned mant=k==2?5:6;
            if((c[k]>>mant)==31){
                if(c[k]&((1u<<mant)-1u))++s.nan[k];else ++s.inf[k];
                bad=true;
            }
        }
        if(bad){
            ++s.bad_pixels;
            if(s.first_bad==UINT32_MAX){s.first_bad=(p.Y(t)+y)*p.width+p.X(t)+x;s.first_word=word;}
        } else {
            const auto row = t / p.Grid;
            ++s.valid[row];
            for (unsigned k = 0; k < 3; ++k) {
                const unsigned bits = k == 2 ? 5 : 6;
                const int exponent = int(c[k] >> bits);
                const unsigned hidden = 1u << bits;
                const unsigned significand = (c[k] & (hidden - 1)) + (exponent ? hidden : 0u);
                const float value = std::ldexp(float(significand), std::max(1, exponent) - 15 - int(bits));
                s.peak[row] = std::max(s.peak[row], value);
            }
        }
        s.zero_pixels+=word==0;
    }
    return s;
}
inline bool EncodePackedHdrAudit(id<MTLCommandBuffer> cb,id<MTLTexture> tex,id<MTLBuffer> out,const HdrAuditPlan& p) {
    if(!cb||!tex||!out||!p.Valid()||tex.textureType!=MTLTextureType2D||
       tex.pixelFormat!=MTLPixelFormatRG11B10Float||tex.width!=p.width||tex.height!=p.height||
       tex.sampleCount!=1||tex.storageMode==MTLStorageModeMemoryless||out.length<p.Bytes)return false;
    auto e=[cb blitCommandEncoder];if(!e)return false;
    OrderBegin(e);
    for(unsigned t=0;t<p.Tiles;++t){
        [e copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(p.X(t),p.Y(t),0)
          sourceSize:MTLSizeMake(p.Side,p.Side,1) toBuffer:out destinationOffset:t*p.TileBytes
          destinationBytesPerRow:p.Row destinationBytesPerImage:p.TileBytes];
    }
    OrderEnd(e);[e endEncoding];return true;
}
// Owner-only hooks; the completion callback owns all staging buffers.
// Never inject a readback into an already active replacement encoder.
void EndHdrPassAudit(id<MTLCommandBuffer> cb);
void AbandonHdrPassAudit();
}
