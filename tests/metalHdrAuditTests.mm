#include "graphics/host_gpu/metal/metalHdrAudit.h"
#include <cstdio>
#include <cstdlib>
using namespace Libs::Graphics::Metal;
static void Check(bool b,const char* message){if(!b){std::fprintf(stderr,"FAIL: %s\n",message);std::exit(1);}}
int main(){@autoreleasepool{
    auto dev=MTLCreateSystemDefaultDevice();auto q=[dev newCommandQueue];Check(dev&&q,"M4 device");
    HdrAuditPlan p{192,96};Check(p.Valid(),"plan");
    HdrAuditPlan small{16,16};Check(!small.Valid(),"reject overlapping tile plan");
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float width:p.width height:p.height mipmapped:NO];
    td.storageMode=MTLStorageModePrivate;td.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    auto tex=[dev newTextureWithDescriptor:td];auto source=[dev newBufferWithLength:p.width*p.height*4 options:MTLResourceStorageModeShared];
    auto before=[dev newBufferWithLength:p.Bytes options:MTLResourceStorageModeShared];auto after=[dev newBufferWithLength:p.Bytes options:MTLResourceStorageModeShared];
    Check(tex&&source&&before&&after,"resources");
    const uint32_t patterns[]={0u,0x000007c1u,0x003e0000u,0xf8400000u,0x780f01e0u,0x800003c0u};
    auto words=static_cast<uint32_t*>(source.contents);
    for(unsigned y=0;y<p.height;++y)for(unsigned x=0;x<p.width;++x)
        words[y*p.width+x]=patterns[(x+3*y)%6];
    auto cb=[q commandBuffer];
    auto e=[cb blitCommandEncoder];
    [e copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:p.width*4 sourceBytesPerImage:p.width*p.height*4 sourceSize:MTLSizeMake(p.width,p.height,1)
        toTexture:tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [e endEncoding];
    Check(EncodePackedHdrAudit(cb,tex,before,p),"before raw probe");
    auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture=tex;rp.colorAttachments[0].loadAction=MTLLoadActionClear;
    rp.colorAttachments[0].storeAction=MTLStoreActionStore;rp.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);
    auto render=[cb renderCommandEncoderWithDescriptor:rp];Check(bool(render),"actual render producer");[render endEncoding];
    Check(EncodePackedHdrAudit(cb,tex,after,p),"after raw probe");
    [cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"actual GPU completion");
    auto b=AnalyzePackedHdr(before.contents,p),a=AnalyzePackedHdr(after.contents,p);
    unsigned nan[3]{},inf[3]{},bad=0,zero=0;
    for(unsigned t=0;t<p.Tiles;++t)for(unsigned y=0;y<p.Side;++y)for(unsigned x=0;x<p.Side;++x){
        uint32_t v=words[(p.Y(t)+y)*p.width+p.X(t)+x];
        uint32_t got;std::memcpy(&got,static_cast<const uint8_t*>(before.contents)+t*p.TileBytes+y*p.Row+x*4,4);
        // Metal's typed blits may canonicalize NaN payloads. The
        // finite values and the classification of each channel must
        // survive exactly; do not assume NaN bit-for-bit preservation.
        const uint32_t expected[]={v&2047u,(v>>11)&2047u,v>>22};
        const uint32_t actual[]={got&2047u,(got>>11)&2047u,got>>22};
        for(unsigned k=0;k<3;++k){
            const unsigned mant=k==2?5:6;
            const auto is_nan=[&](uint32_t c){return (c>>mant)==31 && (c&((1u<<mant)-1));};
            Check(expected[k]==actual[k] || (is_nan(expected[k])&&is_nan(actual[k])),"finite/invalid packed component preserved");
        }
        bool invalid=false;
        const uint32_t c[]={v&2047u,(v>>11)&2047u,v>>22};
        for(unsigned k=0;k<3;++k){
            unsigned mant=k==2?5:6;
            if((c[k]>>mant)==31){invalid=true;if(c[k]&((1u<<mant)-1))++nan[k];else ++inf[k];}
        }
        bad+=invalid;zero+=v==0;
    }
    Check(b.bad_pixels==bad && b.zero_pixels==zero && bad>0,"before raw invalid count");
    for(unsigned k=0;k<3;++k)Check(b.nan[k]==nan[k]&&b.inf[k]==inf[k],"per-channel invalid classification");
    Check(a.bad_pixels==0 && a.zero_pixels==p.Samples,"actual clear changed only after snapshot");
    for (unsigned row = 0; row < p.Grid; ++row) {
        Check(a.valid[row] == p.Grid*p.Side*p.Side && a.peak[row] == 0, "black row after clear");
        Check(b.valid[row] == p.Grid*p.Side*p.Side/2 && b.peak[row] == 2.0f, "finite blue peak");
    }
    std::array<uint8_t, HdrAuditPlan::Bytes> fixture{};
    const uint32_t probes[] = {1u, 1u << 22, (30u << 6 | 63u) << 11};
    for (unsigned row = 0; row < p.Grid; ++row)
        std::memcpy(fixture.data()+row*p.Grid*p.TileBytes, &probes[row], 4);
    const auto tiny = AnalyzePackedHdr(fixture.data(), p);
    Check(tiny.peak[0] == 0x1p-20f && tiny.peak[1] == 0x1p-19f && tiny.peak[2] == 65024.0f,
          "subnormal red and blue and largest finite green");
    std::printf("PASS: %u classified before words and %u after words; invalid before=%u after=%u; NaN RGB=%u/%u/%u; same physical command buffer\n",
        p.Samples,p.Samples,b.bad_pixels,a.bad_pixels,b.nan[0],b.nan[1],b.nan[2]);
}}
