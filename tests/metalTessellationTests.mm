#include "../src/graphics/host_gpu/metal/metalQuadTessellation.h"
#include "../src/graphics/host_gpu/metal/metalQuadScratchPool.h"
#include <chrono>
#include <semaphore>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Exercise the native Metal scheduling and patch storage shape observed on
// the first GT7 tessellated draw: 1 local record -> 4 control records -> quad
// patch. This is independent synthetic shader code, not a game shader replay.
static const char* source=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct LocalRecord { float2 seed; }; // 8 bytes
struct ControlRecord { float4 position; float4 attributes; uint4 data; }; // 48 bytes
struct PatchAux { uint4 value[6]; }; // 96 bytes, distinct from control points

kernel void prepare_local(device const float2* seeds [[buffer(0)]], device LocalRecord* local_records [[buffer(1)]],
                          uint patch_index [[thread_position_in_grid]]) {
    local_records[patch_index].seed=seeds[patch_index];
}
kernel void prepare_control(device const LocalRecord* local_records [[buffer(0)]],
                            device ControlRecord* control_records [[buffer(1)]],
                            device PatchAux* aux [[buffer(2)]],device float* factors [[buffer(3)]],
                            constant float* requested [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    const uint p=id/4u, cp=id%4u;
    float2 seed=local_records[p].seed;
    float2 corner=float2(float(cp&1u),float(cp>>1u));
    control_records[id].position=float4(seed.x+corner.x*0.9f, -0.9f+corner.y*1.8f,0.0f,1.0f);
    control_records[id].attributes=float4(corner, float(p),1.0f);
    control_records[id].data=uint4(p,cp,0x1234u,0x5678u);
    if(cp==0u){
        for(uint i=0;i<6;++i) aux[p].value[i]=uint4(100u*p+i,0u,0u,0u);
        for(uint i=0;i<6;++i) factors[p*6+i]=requested[p];
    }
}
struct VertexOut { float4 position [[position]]; float4 color; };
[[patch(quad, 4)]] vertex VertexOut evaluate_patch(device const ControlRecord* controls [[buffer(0)]],
    device const PatchAux* aux [[buffer(1)]], float2 uv [[position_in_patch]], uint p [[patch_id]]) {
    VertexOut out;
    const uint base=4u*p;
    out.position=mix(mix(controls[base].position,controls[base+1].position,uv.x),
                     mix(controls[base+2].position,controls[base+3].position,uv.x),uv.y);
    const bool right=aux[p].value[5].x==105u;
    const bool valid=controls[base+3].data.y==3u && controls[base+3].data.z==0x1234u && controls[base].data.x==p;
    out.color=valid?(right?float4(0,1,0,1):float4(1,0,0,1)):float4(0,0,1,1);
    return out;
}
fragment float4 shade_patch(VertexOut in [[stage_in]]) { return in.color; }
)MSL";
static void Check(bool ok,const char* message){if(!ok){std::fprintf(stderr,"%s\n",message);std::exit(1);}}
static id<MTLComputePipelineState> Pipeline(id<MTLDevice> dev,id<MTLLibrary> lib,NSString* name){
    NSError* error=nil;id<MTLComputePipelineState> state=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
    if(!state)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(state!=nil,"compute pipeline failed");return state;
}
int main(){@autoreleasepool{
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();Check(dev!=nil,"missing Metal device");
    NSError* error=nil;MTLCompileOptions* opts=[MTLCompileOptions new];
    id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&error];
    if(!lib)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(lib!=nil,"patch MSL compile failed");
    auto local=Pipeline(dev,lib,@"prepare_local");auto control=Pipeline(dev,lib,@"prepare_control");
    MTLRenderPipelineDescriptor* pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"evaluate_patch"];pd.fragmentFunction=[lib newFunctionWithName:@"shade_patch"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipelines[2];
    for (unsigned i=0; i<2; ++i) {
        Check(Libs::Graphics::Metal::ConfigureQuadPipeline(pd,pd.vertexFunction,3,2+i),"quad partition rejected");
        Check(pd.tessellationPartitionMode==(i==0 ? MTLTessellationPartitionModeFractionalOdd : MTLTessellationPartitionModeFractionalEven),"wrong Metal partition");
        pipelines[i]=[dev newRenderPipelineStateWithDescriptor:pd error:&error];
        Check(pipelines[i]!=nil,"quad render pipeline failed");
    }
    static_assert(sizeof(MTLQuadTessellationFactorsHalf)==12);
    const float seed[4]={-0.95f,0.0f,0.05f,0.0f};
    auto seeds=[dev newBufferWithBytes:seed length:sizeof(seed) options:MTLResourceStorageModeShared];
    auto ls=[dev newBufferWithLength:2*8 options:MTLResourceStorageModeShared];
    auto hs=[dev newBufferWithLength:2*4*48 options:MTLResourceStorageModeShared];
    auto aux=[dev newBufferWithLength:2*96 options:MTLResourceStorageModeShared];
    auto tf=[dev newBufferWithLength:2*sizeof(MTLQuadTessellationFactorsHalf) options:MTLResourceStorageModeShared];
    MTLTextureDescriptor* td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:32 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    id<MTLTexture> rt=[dev newTextureWithDescriptor:td];Check(rt!=nil,"target allocation failed");
    auto queue=[dev newCommandQueue];
    auto packing=Libs::Graphics::Metal::NewQuadFactorPipeline(dev,&error);
    Check(packing!=nil,"quad factor packing pipeline failed");
    auto raw=[dev newBufferWithLength:12*sizeof(float) options:MTLResourceStorageModeShared];
    auto faults=[dev newBufferWithLength:2*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    // Invalid writes and existing shader bounds faults must zero only their patch.
    const std::array<uint32_t,8> invalid{0x7fc00000u,0x7f800000u,0xff800000u,0xbf800000u,
                                         0x42800001u,1u,0x33000000u,0x3f800000u};
    const std::array<float,6> valid{0.0f,-0.0f,0x1p-24f,1.75f,6.125f,64.0f};
    for (size_t i=0;i<invalid.size();++i) {
        auto words=static_cast<uint32_t*>(raw.contents);
        std::memcpy(words,valid.data(),sizeof(valid));
        std::copy_n(words,6,words+6);
        words[6+i%6]=invalid[i];
        auto flags=static_cast<uint32_t*>(faults.contents);
        flags[0]=0; flags[1]=i==invalid.size()-1 ? 2u : 0u;
        auto cmd=[queue commandBuffer];auto encoder=[cmd computeCommandEncoder];
        Libs::Graphics::Metal::EncodeQuadFactors(encoder,packing,raw,tf,faults,2);
        [encoder endEncoding];[cmd commit];[cmd waitUntilCompleted];
        Check(cmd.status==MTLCommandBufferStatusCompleted,"factor packing GPU command failed");
        Check(flags[0]==0 && flags[1]==(i==invalid.size()-1 ? 2u : 0x80000000u),"factor fault isolation failed");
        auto halves=static_cast<uint16_t*>(tf.contents);
        for (size_t j=0;j<6;++j) {
            Check(halves[j]==std::bit_cast<uint16_t>(static_cast<_Float16>(valid[j])),"factor differs from CPU conversion");
            Check(halves[6+j]==0,"faulted patch escaped culling");
        }
    }
    std::memset(faults.contents,0,faults.length);
    std::array<std::array<uint8_t,64*32*4>,4> reference{};
    for(unsigned mode=0;mode<2;++mode)for(unsigned test=0;test<4;++test){
        float factors[2]={3.0f,test%2==0?3.0f:0.0f};
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:local];[enc setBuffer:seeds offset:0 atIndex:0];[enc setBuffer:ls offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
        if(mode)Libs::Graphics::Metal::QuadPhaseBarrier(enc);else {[enc endEncoding];enc=[cb computeCommandEncoder];}
        [enc setComputePipelineState:control];[enc setBuffer:ls offset:0 atIndex:0];[enc setBuffer:hs offset:0 atIndex:1];
        [enc setBuffer:aux offset:0 atIndex:2];[enc setBuffer:raw offset:0 atIndex:3];[enc setBytes:factors length:sizeof(factors) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        if(mode)Libs::Graphics::Metal::QuadPhaseBarrier(enc);else {[enc endEncoding];enc=[cb computeCommandEncoder];}
        Libs::Graphics::Metal::EncodeQuadFactors(enc,packing,raw,tf,faults,2);
        [enc endEncoding];
        MTLRenderPassDescriptor* pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=rt;
        pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto draw=[cb renderCommandEncoderWithDescriptor:pass];[draw setRenderPipelineState:pipelines[test/2]];[draw setCullMode:MTLCullModeNone];
        [draw setVertexBuffer:hs offset:0 atIndex:0];[draw setVertexBuffer:aux offset:0 atIndex:1];[draw setTessellationFactorBuffer:tf offset:0 instanceStride:0];
        [draw drawPatches:4 patchStart:0 patchCount:2 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[draw endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);Check(cb.status==MTLCommandBufferStatusCompleted,"quad patch command failed");
        uint8_t pixels[64*32*4];[rt getBytes:pixels bytesPerRow:64*4 fromRegion:MTLRegionMake2D(0,0,64,32) mipmapLevel:0];
        if(mode)Check(std::memcmp(pixels,reference[test].data(),sizeof(pixels))==0,"batched phase changed pixels");
        else std::memcpy(reference[test].data(),pixels,sizeof(pixels));
        const uint8_t* a=pixels+(16*64+16)*4;const uint8_t* b=pixels+(16*64+48)*4;
        Check(a[0]==255 && a[1]==0 && a[2]==0,"left patch or storage mapping wrong");
        Check(b[0]==0 && b[1]==(test%2==0?255:0) && b[2]==0,"right patch identity or zero factor culling wrong");
        uint32_t* records=static_cast<uint32_t*>(hs.contents);auto* patch_data=static_cast<uint32_t*>(aux.contents);
        for(unsigned i=0;i<8;++i)Check(records[12*i+8]==i/4 && records[12*i+9]==i%4,"control stride or patch isolation wrong");
        for(unsigned p=0;p<2;++p)for(unsigned j=0;j<6;++j)Check(patch_data[24*p+j*4]==100*p+j,"patch auxiliary data overwritten");
        std::printf("Native quad patch test %u mode=%s: GPU local/control/evaluation, patch isolation, pixels and factor culling passed\n",test+1,mode?"batched":"separate");
    }
    using namespace Libs::Graphics::Metal;
    auto pool=std::make_shared<QuadScratchPool>(4096,8);
    auto lease=std::make_shared<QuadScratchLease>(pool);
    auto alloc=[&]{return [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];};
    auto buf=lease->Acquire(256,alloc);Check(buf!=nil,"pool allocation failed");
    auto gate=[dev newSharedEvent];auto first=[queue commandBuffer];auto second=[queue commandBuffer];
    auto blit=[first blitCommandEncoder];[blit fillBuffer:buf range:NSMakeRange(0,256) value:0x5a];[blit endEncoding];
    auto validated=std::make_shared<std::binary_semaphore>(0),finished=std::make_shared<std::binary_semaphore>(0);
    [first addCompletedHandler:^(id<MTLCommandBuffer> done){Check(done.status==MTLCommandBufferStatusCompleted,"pool producer failed");Check(static_cast<uint8_t*>(buf.contents)[0]==0x5a,"pool producer data lost");lease->Complete();validated->release();}];
    [second encodeWaitForEvent:gate value:1];auto dest=alloc();blit=[second blitCommandEncoder];[blit copyFromBuffer:buf sourceOffset:0 toBuffer:dest destinationOffset:0 size:256];[blit endEncoding];
    [second addCompletedHandler:^(id<MTLCommandBuffer> done){Check(done.status==MTLCommandBufferStatusCompleted,"pool consumer failed");Check(static_cast<uint8_t*>(dest.contents)[0]==0x5a,"scratch reused before consumer");lease->Complete();finished->release();}];
    [first commit];[second commit];validated->acquire();Check(pool->GetStats().count==0,"pool returned on producer completion alone");
    auto other=pool->Acquire(256,alloc);Check(other!=buf,"live scratch was recycled");
    gate.signaledValue=1;finished->acquire();Check(pool->GetStats().count==1,"pool did not recycle after both completions");
    auto reused=pool->Acquire(256,alloc);Check(reused==buf,"exact-size pool reuse failed");
    auto different=pool->Acquire(128,[&]{return [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];});Check(different.length==128 && different!=buf,"pool size isolation failed");
    pool->Return({reused,other,different});Check(pool->GetStats().count==3,"pool count wrong");
    auto limited=std::make_shared<QuadScratchPool>(256,1);limited->Return({buf,other});Check(limited->GetStats().count==1 && limited->GetStats().bytes==256,"pool budget exceeded");
    std::puts("PASS: real GPU producer + gated consumer, exact-size reuse, no early recycling, bounded pool");
    // Bind the same cached encoder to distinct argument/SRT allocations,
    // encode all dispatches before submitting, then verify the GPU sees each
    // original argument value. Exercise both compute and render consumers.
    const char* arg_source=R"msl(
#include <metal_stdlib>
using namespace metal;
struct A { device const uint* words [[id(0)]]; device const uint* srt [[id(160)]]; };
kernel void read_a(constant A& a [[buffer(0)]],device uint* out [[buffer(1)]],constant uint& i [[buffer(2)]]){out[i]=a.words[0]+a.srt[0];}
struct V{float4 pos [[position]];uint value [[flat]];};
vertex V read_v(constant A& a [[buffer(0)]],uint id [[vertex_id]]){V v;v.pos=float4(id==1?3.0f:-1.0f,id==2?3.0f:-1.0f,0,1);v.value=a.words[0]+a.srt[0];return v;}
fragment float4 read_p(V v [[stage_in]]){return float4(float(v.value)/255.0f,0,0,1);}
)msl";
    auto arglib=[dev newLibraryWithSource:[NSString stringWithUTF8String:arg_source] options:nil error:&error];
    if(!arglib)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(arglib!=nil,"binding test MSL failed");
    auto afn=[arglib newFunctionWithName:@"read_a"],vfn=[arglib newFunctionWithName:@"read_v"];
    auto apipe=[dev newComputePipelineStateWithFunction:afn error:&error];Check(apipe!=nil,"binding test compute pipeline failed");
    auto rd=[MTLRenderPipelineDescriptor new];rd.vertexFunction=vfn;rd.fragmentFunction=[arglib newFunctionWithName:@"read_p"];rd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto rpipe=[dev newRenderPipelineStateWithDescriptor:rd error:&error];Check(rpipe!=nil,"binding test render pipeline failed");
    auto argpool=std::make_shared<QuadScratchPool>();QuadArgumentEncoderCache cache;
    auto make_owned=[&](QuadScratchLease& l,size_t n){return l.Acquire(n,[&]{return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];});};
    for(unsigned round=0;round<2;++round) {
        auto hold=std::make_shared<QuadScratchLease>(argpool);auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];
        auto out=[dev newBufferWithLength:16 options:MTLResourceStorageModeShared];[enc setComputePipelineState:apipe];
        for(uint32_t i=0;i<4;++i){auto ae=cache.Get(afn);auto a=make_owned(*hold,ae.encodedLength),v=make_owned(*hold,4),flat=make_owned(*hold,4);
            std::memset(a.contents,0,a.length);*static_cast<uint32_t*>(v.contents)=i+round*20;*static_cast<uint32_t*>(flat.contents)=100+i;
            [ae setArgumentBuffer:a offset:0];[ae setBuffer:v offset:0 atIndex:0];[ae setBuffer:flat offset:0 atIndex:160];
            [enc setBuffer:a offset:0 atIndex:0];[enc setBuffer:out offset:0 atIndex:1];[enc setBytes:&i length:4 atIndex:2];[enc useResource:v usage:MTLResourceUsageRead];[enc useResource:flat usage:MTLResourceUsageRead];[enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];}
        [enc endEncoding];
        auto ae=cache.Get(vfn);auto a=make_owned(*hold,ae.encodedLength),v=make_owned(*hold,4),flat=make_owned(*hold,4);
        std::memset(a.contents,0,a.length);*static_cast<uint32_t*>(v.contents)=17+round;*static_cast<uint32_t*>(flat.contents)=25;
        [ae setArgumentBuffer:a offset:0];[ae setBuffer:v offset:0 atIndex:0];[ae setBuffer:flat offset:0 atIndex:160];
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];rp.colorAttachments[0].texture=rt;rp.colorAttachments[0].loadAction=MTLLoadActionClear;rp.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto draw=[cmd renderCommandEncoderWithDescriptor:rp];[draw setRenderPipelineState:rpipe];[draw setVertexBuffer:a offset:0 atIndex:0];[draw useResource:v usage:MTLResourceUsageRead stages:MTLRenderStageVertex];[draw useResource:flat usage:MTLResourceUsageRead stages:MTLRenderStageVertex];[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[draw endEncoding];
        [cmd commit];[cmd waitUntilCompleted];Check(cmd.status==MTLCommandBufferStatusCompleted,"cached binding GPU command failed");
        auto* words=static_cast<uint32_t*>(out.contents);for(unsigned i=0;i<4;++i)Check(words[i]==100+round*20+i*2,"argument encoder rebinding modified earlier dispatch");
        uint8_t px[4];[rt getBytes:px bytesPerRow:4 fromRegion:MTLRegionMake2D(16,16,1,1) mipmapLevel:0];Check(px[0]==42+round,"cached argument vertex binding lost");
        hold->Complete();hold->Complete();
    }
    Check(cache.Hits()>=6 && argpool->GetStats().hits==15,"argument encoder or stage allocation cache not used");
    std::puts("PASS: cached exact-function encoders and leased arguments/SRT across compute+vertex, original values and pixels preserved");
    // CPU-side allocation/initialization work only; no claim about game FPS.
    const auto measure_bind=[&](bool reuse){
        auto bp=std::make_shared<QuadScratchPool>();QuadArgumentEncoderCache ec;auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<4000;++i)@autoreleasepool {
            auto l=reuse?std::make_shared<QuadScratchLease>(bp):nullptr;
            for(auto fn:{afn,vfn,afn}) {auto ae=reuse?ec.Get(fn):[fn newArgumentEncoderWithBufferIndex:0];auto make=[&](size_t n){return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];};
                auto a=l?l->Acquire(ae.encodedLength,[&]{return make(ae.encodedLength);}):make(ae.encodedLength);auto flat=l?l->Acquire(4,[&]{return make(4);}):make(4);
                std::memset(a.contents,0,a.length);*static_cast<uint32_t*>(flat.contents)=i;[ae setArgumentBuffer:a offset:0];[ae setBuffer:flat offset:0 atIndex:0];[ae setBuffer:flat offset:0 atIndex:160];}
            if(l){l->Complete();l->Complete();}
        }
        auto st=bp->GetStats();std::printf("Binding CPU fixture reuse=%d draws=4000 wall_ms=%.3f buffer_hits=%llu buffer_misses=%llu encoder_hits=%llu encoder_misses=%llu\n",int(reuse),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),(unsigned long long)st.hits,(unsigned long long)st.misses,(unsigned long long)ec.Hits(),(unsigned long long)ec.Misses());
    };
    measure_bind(false);measure_bind(true);measure_bind(false);

    constexpr unsigned n=4000;
    const auto measure=[&](bool reuse){
        auto local_pool=std::make_shared<QuadScratchPool>();auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<n;++i)@autoreleasepool {
            auto l=reuse?std::make_shared<QuadScratchLease>(local_pool):nullptr;
            std::array<id<MTLBuffer>,7> values;
            for(unsigned j=0;j<7;++j){const auto size=256u*(1+(i%16)+j);auto make=[&]{return [dev newBufferWithLength:size options:MTLResourceStorageModeShared];};values[j]=l?l->Acquire(size,make):make();std::memset(values[j].contents,0,size);}
            if(l){l->Complete();l->Complete();}
        }
        const auto st=local_pool->GetStats();std::printf("Scratch CPU fixture reuse=%d draws=%u wall_ms=%.3f hits=%llu misses=%llu\n",int(reuse),n,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),(unsigned long long)st.hits,(unsigned long long)st.misses);
    };
    measure(false);measure(true);measure(false);
}}
