#include "graphics/host_gpu/metal/metalBuffer.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "common/logging/log.h"
#include "kernel/memory.h"
#import <Metal/Metal.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace Log {
bool IsSilent(){return true;}
void Write(std::string_view s){std::fprintf(stderr,"%.*s",int(s.size()),s.data());}
void Write(fmt::text_style,std::string_view s){Write(s);}
}
namespace Common {
int DbgExitIfHandler(const char* expr,const char* file,int line){
    std::fprintf(stderr,"fixture assert %s at %s:%d\n",expr,file,line);return 1;
}
void DbgExit(){std::abort();}
}
namespace Libs::Graphics::Metal {
MetalContext::MetalContext(){m_device=MTLCreateSystemDefaultDevice();m_command_queue=[m_device newCommandQueue];}
MetalContext::~MetalContext()=default;
MetalContext& MetalContext::Instance(){static MetalContext context;return context;}
}
namespace Libs::LibKernel::Memory {
static uint64_t backing=0,page=0;
static constexpr uint64_t guest=0x1234000000ull;
static bool remap=false,gap=false;
bool GetGuestBackingAlias(uint64_t* base,uint64_t* size){
    if(!backing)return false;*base=backing;*size=4*page;return true;
}
bool TryGetGuestBackingOffset(uint64_t address,uint64_t length,uint64_t* offset){
    if(!backing || !length || address<guest || address-guest>=2*page ||
       length>2*page-(address-guest))return false;
    auto relative=address-guest;
    if(gap && relative+length>page)return false;
    *offset=relative+(remap?2*page:0);return true;
}
}
using namespace Libs::Graphics::Metal;
using namespace Libs::LibKernel::Memory;
static void Check(bool b,const char* what){if(!b){std::fprintf(stderr,"FAIL: %s\n",what);std::exit(1);}}
int main(){@autoreleasepool{
    page=getpagesize();
    void* allocation=nullptr;Check(posix_memalign(&allocation,page,4*page)==0,"aligned fixture");
    backing=reinterpret_cast<uint64_t>(allocation);
    std::memset(allocation,0,4*page);
    // Deliberately cross a page and use a nonzero offset, as real large
    // indexed draws do. Only the first three indices are consumed.
    constexpr size_t start=128;
    const size_t bytes=page+1024;
    auto* old_idx=reinterpret_cast<uint16_t*>(backing+start);
    auto* new_idx=reinterpret_cast<uint16_t*>(backing+2*page+start);
    old_idx[0]=0;old_idx[1]=1;old_idx[2]=2;
    new_idx[0]=3;new_idx[1]=4;new_idx[2]=5;
    auto& manager=MetalBufferManager::Instance();
    auto device=MetalContext::Instance().GetDevice();auto queue=[device newCommandQueue];
    Check(bool(queue),"device");
    auto a=manager.GetStableIndexBuffer(guest+start,bytes);
    Check(a.IsValid() && a.size==bytes && a.offset==start &&
        static_cast<uint8_t*>(a.buffer.contents)+a.offset==reinterpret_cast<uint8_t*>(old_idx),"verified two-page span");
    auto b=manager.GetStableIndexBuffer(guest+start,bytes);
    auto shared=manager.GetBufferForGuestRange(guest+start,bytes);
    Check(a.buffer==b.buffer && a.buffer==shared.buffer,"hot stable and ordinary resource share identity");
    gap=true;
    Check(!manager.GetStableIndexBuffer(guest+start,bytes).IsValid(),"reject gap despite warm cache");
    gap=false;

    NSError* error=nil;
    auto source=@R"(
#include <metal_stdlib>
using namespace metal;
struct Out{float4 pos [[position]];float4 color;};
vertex Out vs(uint i [[vertex_id]]){
    const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
    return {float4(p[i%3],0,1),i<3?float4(1,0,0,1):float4(0,1,0,1)};
}
fragment float4 fs(Out o [[stage_in]]){return o.color;}
)";
    auto lib=[device newLibraryWithSource:source options:nil error:&error];
    Check(bool(lib),"shader fixture");
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"vs"];
    pd.fragmentFunction=[lib newFunctionWithName:@"fs"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto pipeline=[device newRenderPipelineStateWithDescriptor:pd error:&error];
    Check(bool(pipeline),"pipeline");
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    auto red=[device newTextureWithDescriptor:td],green=[device newTextureWithDescriptor:td];
    auto encode=[&](id<MTLCommandBuffer> cb,id<MTLTexture> target,const MetalBufferAllocation& ib){
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture=target;rp.colorAttachments[0].loadAction=MTLLoadActionClear;
        rp.colorAttachments[0].storeAction=MTLStoreActionStore;rp.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);
        auto enc=[cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pipeline];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16 indexBuffer:ib.buffer indexBufferOffset:ib.offset];
        [enc endEncoding];
    };
    auto gate=[device newSharedEvent];
    auto first=[queue commandBuffer];[first encodeWaitForEvent:gate value:1];encode(first,red,a);[first commit];
    remap=true;
    auto changed=manager.GetStableIndexBuffer(guest+start,bytes);
    Check(changed.IsValid() && changed.buffer!=a.buffer &&
          static_cast<uint8_t*>(changed.buffer.contents)+changed.offset==reinterpret_cast<uint8_t*>(new_idx),"mapping revalidated before reuse");
    auto second=[queue commandBuffer];encode(second,green,changed);[second commit];
    gate.signaledValue=1;[first waitUntilCompleted];[second waitUntilCompleted];
    Check(first.status==MTLCommandBufferStatusCompleted && second.status==MTLCommandBufferStatusCompleted,"actual GPU completion");
    std::array<uint8_t,256> pixels{};
    for(unsigned k=0;k<2;++k){
        auto image=k?green:red;
        [image getBytes:pixels.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
        for(unsigned j=0;j<256;j+=4)Check(pixels[j]==(k?0:255)&&pixels[j+1]==(k?255:0)&&pixels[j+2]==0&&pixels[j+3]==255,"correct indexed pixels and old in-flight backing");
    }
    // Timed host-side allocation benchmark only: no claim of gameplay
    // gain; compare raw wrapper creation with stable hot lookup.
    using Clock=std::chrono::steady_clock;
    double totals[2]{};
    for(unsigned phase=0;phase<4;++phase){
        const unsigned mode=phase==1||phase==2;
        auto start_time=Clock::now();
        for(unsigned i=0;i<512;++i){@autoreleasepool{
            if(mode)Check(manager.GetStableIndexBuffer(guest+start,bytes).buffer==changed.buffer,"hot identity");
            else{MetalBuffer raw;Check(raw.WrapHostMemory(new_idx,bytes,"RawIndexFixture"),"raw wrapper");}
        }}
        totals[mode]+=std::chrono::duration<double,std::micro>(Clock::now()-start_time).count();
    }
    std::printf("PASS: 128 exact rendered pixels; stable cross-page backing, warm identity, gap rejection, remap with old GPU work retained. raw=%.3f us cached=%.3f us per lookup\n",totals[0]/1024,totals[1]/1024);
    a={};b={};changed={};shared={};first=nil;second=nil;manager.ClearCache();backing=0;std::free(allocation);
}}
