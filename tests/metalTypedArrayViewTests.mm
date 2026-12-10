#include "graphics/host_gpu/metal/metalTypedArrayView.h"
#include "graphics/host_gpu/metal/metalLightListProbe.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <chrono>
using namespace Libs::Graphics::Metal;
static void Check(bool ok,const char* msg){if(!ok){std::fprintf(stderr,"FAIL %s\n",msg);std::exit(1);}}
int main(){ @autoreleasepool {
    auto d=MTLCreateSystemDefaultDevice();auto q=[d newCommandQueue];
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Uint width:30 height:17 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsagePixelFormatView;
    auto src=[d newTextureWithDescriptor:td];Check(bool(src),"source");
    Check(CanMakeExactSingleSliceArray(src,30,17,0,0,0,0,0,MTLPixelFormatRG32Uint),"exact admission");
    Check(!CanMakeExactSingleSliceArray(src,30,17,1,0,0,0,0,MTLPixelFormatRG32Uint),"multiple slices rejected");
    Check(!CanMakeExactSingleSliceArray(src,30,17,0,1,0,0,0,MTLPixelFormatRG32Uint),"base slice rejected");
    Check(!CanMakeExactSingleSliceArray(src,30,17,0,0,0,1,1,MTLPixelFormatRG32Uint),"mips rejected");
    Check(!CanMakeExactSingleSliceArray(src,31,17,0,0,0,0,0,MTLPixelFormatRG32Uint),"size mismatch");
    Check(!CanMakeExactSingleSliceArray(src,30,17,0,0,0,0,0,MTLPixelFormatRG32Float),"format mismatch");
    auto view=MakeExactSingleSliceArray(src);Check(view && view.parentTexture==src,"array view aliases real source");
    auto pipeline=MakeLightListProbePipeline(d);LightListProbePlan plan{};
    Check(MakeLightListProbePlan(30,17,1,plan)&&plan.count==510,"exact plan");
    NSError* error=nil;
    auto lib=[d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void write_data(texture2d<uint,access::write> t [[texture(0)]],constant uint& epoch [[buffer(0)]],uint2 p [[thread_position_in_grid]]){ if(p.x<30&&p.y<17){uint i=p.y*30+p.x;t.write(uint4(i*17u+epoch,((i+epoch)%64u)|(((i+epoch)%17u)<<16u),0,1),p);}}" options:nil error:&error];
    Check(bool(lib),"writer library");
    auto writer=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"write_data"] error:&error];
    auto out=[d newBufferWithLength:510*sizeof(LightListSample) options:MTLResourceStorageModeShared];
    Check(pipeline&&writer&&out,"pipelines");
    for(uint32_t epoch=1;epoch<=16;++epoch){
        auto cb=[q commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:writer];[enc setTexture:src atIndex:0];[enc setBytes:&epoch length:4 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(30,17,1) threadsPerThreadgroup:MTLSizeMake(8,4,1)];[enc endEncoding];
        enc=[cb computeCommandEncoder];
        Check(EncodeLightListProbe(enc,pipeline,view,out,plan),"reader encoding");[enc endEncoding];[cb commit];[cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted,"GPU completion");
        auto* data=static_cast<const LightListSample*>(out.contents);
        for(uint32_t i=0;i<510;++i)Check(data[i].first==i*17u+epoch && data[i].packed==(((i+epoch)%64u)|(((i+epoch)%17u)<<16u)),"GPU writer/array reader identity");
    }
    std::puts("PASS: actual 2D writer -> single-slice array reader, 8160 exact GPU texels; reject nonzero slice/mip and wrong shape/format");
    LinearArrayCopyPlan copy{};
    Check(MakeLinearArrayCopyPlan(30,17,16,8,256,4352,copy)&&copy.total_bytes==69632,"real guest padded layout");
    LinearArrayCopyPlan bad{};
    Check(!MakeLinearArrayCopyPlan(30,17,16,8,240,4080,bad),"tight stride rejected");
    Check(!MakeLinearArrayCopyPlan(30,17,16,8,256,4096,bad),"short slice rejected");
    td.textureType=MTLTextureType2DArray;td.arrayLength=16;td.storageMode=MTLStorageModePrivate;td.usage|=MTLTextureUsageShaderWrite;
    auto array=[d newTextureWithDescriptor:td];auto backing=[d newBufferWithLength:copy.total_bytes+256 options:MTLResourceStorageModeShared];
    auto readback=[d newBufferWithLength:8160*sizeof(LightListSample) options:MTLResourceStorageModeShared];
    auto ev=[d newEvent];
    Check(array&&backing&&readback&&ev,"linear array resources");
    auto words=static_cast<uint32_t*>(backing.contents);
    std::memset(words,0xcc,backing.length);
    auto write_lib=[d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void write_array(device uint* b [[buffer(0)]],constant uint& epoch [[buffer(1)]],uint3 p [[thread_position_in_grid]]) {if(p.x<30&&p.y<17&&p.z<16){uint i=(p.z*17+p.y)*30+p.x; uint off=64+p.z*1088+p.y*64+p.x*2; b[off]=i*13+epoch;b[off+1]=(p.z<<24)|(p.y<<16)|(p.x+epoch);}}" options:nil error:&error];
    Check(bool(write_lib),"linear writer library");
    auto write_pso=[d newComputePipelineStateWithFunction:[write_lib newFunctionWithName:@"write_array"] error:&error];
    Check(bool(write_pso),"linear writer pipeline");
    LightListProbePlan full{};Check(MakeLightListProbePlan(30,17,16,full)&&full.count==8160,"complete array sample plan");
    for(uint32_t epoch=1;epoch<=4;++epoch){
        auto first=[q commandBuffer];auto e=[first computeCommandEncoder];
        [e setComputePipelineState:write_pso];[e setBuffer:backing offset:0 atIndex:0];[e setBytes:&epoch length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(30,17,16) threadsPerThreadgroup:MTLSizeMake(8,4,1)];[e endEncoding];
        [first encodeSignalEvent:ev value:epoch];[first commit];
        auto second=[q commandBuffer];[second encodeWaitForEvent:ev value:epoch];
        auto blit=[second blitCommandEncoder];
        Check(!EncodeLinearArrayCopy(blit,backing,512,array,copy),"outside backing rejected");
        Check(EncodeLinearArrayCopy(blit,backing,256,array,copy),"all 16 slices encoded");
        [blit endEncoding];e=[second computeCommandEncoder];
        Check(EncodeLightListProbe(e,pipeline,array,readback,full),"array probe");
        [e endEncoding];[second commit];[second waitUntilCompleted];
        Check(first.status==MTLCommandBufferStatusCompleted&&second.status==MTLCommandBufferStatusCompleted,"ordered GPU completion");
        auto* got=static_cast<const LightListSample*>(readback.contents);
        for(uint32_t z=0;z<16;++z)for(uint32_t y=0;y<17;++y)for(uint32_t x=0;x<30;++x){
            const auto i=(z*17+y)*30+x;
            Check(got[i].first==i*13+epoch && got[i].packed==((z<<24)|(y<<16)|(x+epoch)),"exact padded array texel");
        }
    }
    std::puts("PASS: 4 ordered GPU producer/copy/read cycles, 32640 exact texels over 16 padded slices, no CPU data substitute");



    // Compare exact blit and single-dispatch copies under identical GPU
    // producer and readback, with separate physical CBs as in the renderer.
    auto copy_pso=MakeLinearRG32ArrayCopyPipeline(d);Check(bool(copy_pso),"linear array copy pipeline");
    for(unsigned mode=0;mode<2;++mode){
        double encode_ms=0,gpu_ms=0;
        for(uint32_t epoch=1;epoch<=32;++epoch){
            auto first=[q commandBuffer];auto e=[first computeCommandEncoder];
            [e setComputePipelineState:write_pso];[e setBuffer:backing offset:0 atIndex:0];[e setBytes:&epoch length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(30,17,16) threadsPerThreadgroup:MTLSizeMake(8,4,1)];[e endEncoding];
            // Fresh event, matching the actual runtime prefix split.
            auto gate=[d newEvent];[first encodeSignalEvent:gate value:1];[first commit];
            auto cb=[q commandBuffer];[cb encodeWaitForEvent:gate value:1];
            auto start=std::chrono::steady_clock::now();
            if(mode){
                e=[cb computeCommandEncoder];
                Check(!EncodeLinearRG32ArrayCopy(e,copy_pso,backing,512,array,copy),"kernel range rejection");
                Check(EncodeLinearRG32ArrayCopy(e,copy_pso,backing,256,array,copy),"single dispatch");
                [e endEncoding];
            }else{
                auto blit=[cb blitCommandEncoder];
                Check(EncodeLinearArrayCopy(blit,backing,256,array,copy),"16 blits");[blit endEncoding];
            }
            encode_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            e=[cb computeCommandEncoder];Check(EncodeLightListProbe(e,pipeline,array,readback,full),"copy comparison reader");
            [e endEncoding];[cb commit];[cb waitUntilCompleted];
            Check(first.status==MTLCommandBufferStatusCompleted&&cb.status==MTLCommandBufferStatusCompleted,"copy comparison completion");
            gpu_ms+=(cb.GPUEndTime-cb.GPUStartTime)*1000;
            auto* got=static_cast<const LightListSample*>(readback.contents);
            for(uint32_t z=0;z<16;++z)for(uint32_t y=0;y<17;++y)for(uint32_t x=0;x<30;++x){
                const auto i=(z*17+y)*30+x;
                Check(got[i].first==i*13+epoch && got[i].packed==((z<<24)|(y<<16)|(x+epoch)),"blit/kernel exact comparison");
            }
        }
        std::printf("PASS: %s 32 cycles 261120 exact texels, encode_ms=%.3f gpu_plus_probe_ms=%.3f\n",mode?"kernel":"blits",encode_ms,gpu_ms);
    }
    // Two distinct Metal objects over the exact same physical pages:
    // hazard tracking by object identity alone is not sufficient.
    const auto page=size_t(sysconf(_SC_PAGESIZE));
    const auto length=(copy.total_bytes+256+page-1)/page*page;
    auto* mapped=mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    Check(mapped!=MAP_FAILED,"alias mapping");
    auto producer=[d newBufferWithBytesNoCopy:mapped length:length options:MTLResourceStorageModeShared deallocator:nil];
    auto consumer=[d newBufferWithBytesNoCopy:mapped length:length options:MTLResourceStorageModeShared deallocator:nil];
    Check(producer&&consumer&&producer!=consumer&&producer.contents==consumer.contents,"two alias resources");
    auto event=[d newEvent];Check(bool(event),"local event");
    auto begin=std::chrono::steady_clock::now();
    uint64_t serial=0;
    // Reuse destination after earlier reads, with a fresh event value
    // following the earlier encoders. Verify every epoch, not only last.
    for(uint32_t batch=0;batch<8;++batch){
        auto cb=[q commandBuffer];
        std::array<id<MTLBuffer>,8> results{};
        for(uint32_t k=0;k<8;++k){
            const uint32_t epoch=1+batch*8+k;
            auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:write_pso];[e setBuffer:producer offset:0 atIndex:0];[e setBytes:&epoch length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(30,17,16) threadsPerThreadgroup:MTLSizeMake(8,4,1)];[e endEncoding];
            [cb encodeSignalEvent:event value:++serial];
            [cb encodeWaitForEvent:event value:serial];
            auto blit=[cb blitCommandEncoder];
            Check(EncodeLinearArrayCopy(blit,std::getenv("ALIAS_NEGATIVE_TEST")?consumer:producer,256,array,copy),"same-buffer alias copy");[blit endEncoding];
            results[k]=[d newBufferWithLength:8160*sizeof(LightListSample) options:MTLResourceStorageModeShared];
            e=[cb computeCommandEncoder];
            Check(EncodeLightListProbe(e,pipeline,array,results[k],full),"same-buffer reader");[e endEncoding];
            // Ensure the next alias writer cannot race the prior copy.
            [cb encodeSignalEvent:event value:++serial];[cb encodeWaitForEvent:event value:serial];
        }
        [cb commit];[cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted,"same command buffer complete");
        for(uint32_t k=0;k<8;++k){
            const uint32_t epoch=1+batch*8+k;
            auto* got=static_cast<const LightListSample*>(results[k].contents);
            for(uint32_t z=0;z<16;++z)for(uint32_t y=0;y<17;++y)for(uint32_t x=0;x<30;++x){
                const auto i=(z*17+y)*30+x;
                if(got[i].first!=i*13+epoch || got[i].packed!=((z<<24)|(y<<16)|(x+epoch))){
                    std::fprintf(stderr,"ALIAS mismatch batch=%u epoch=%u xyz=%u,%u,%u actual=%08x:%08x expected=%08x:%08x CPU=%08x:%08x\n",batch,epoch,x,y,z,got[i].first,got[i].packed,i*13+epoch,(z<<24)|(y<<16)|(x+epoch),static_cast<uint32_t*>(mapped)[64+z*1088+y*64+x*2],static_cast<uint32_t*>(mapped)[65+z*1088+y*64+x*2]);
                    std::exit(1);
                }
            }
        }
    }

    // Distinct objects need a REAL submission boundary on this GPU;
    // exercise exactly the signal/wait protocol used in production.
    for(unsigned mode=0;mode<2;++mode){
        for(uint32_t epoch=1;epoch<=32;++epoch){
            auto first=[q commandBuffer];auto e=[first computeCommandEncoder];
            [e setComputePipelineState:write_pso];[e setBuffer:producer offset:0 atIndex:0];[e setBytes:&epoch length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(30,17,16) threadsPerThreadgroup:MTLSizeMake(8,4,1)];[e endEncoding];
            auto gate=[d newEvent];[first encodeSignalEvent:gate value:1];[first commit];
            if(!std::getenv("ALIAS_EVENT_ONLY_TEST"))[first waitUntilCompleted];
            auto cb=[q commandBuffer];[cb encodeWaitForEvent:gate value:1];
            if(mode){
                e=[cb computeCommandEncoder];
                Check(EncodeLinearRG32ArrayCopy(e,copy_pso,consumer,256,array,copy),"alias separate kernel");
                [e endEncoding];
            }else{
                auto blit=[cb blitCommandEncoder];Check(EncodeLinearArrayCopy(blit,consumer,256,array,copy),"alias separate blits");
                [blit endEncoding];
            }
            e=[cb computeCommandEncoder];Check(EncodeLightListProbe(e,pipeline,array,readback,full),"alias separate reader");
            [e endEncoding];[cb commit];[cb waitUntilCompleted];
            Check(first.status==MTLCommandBufferStatusCompleted&&cb.status==MTLCommandBufferStatusCompleted,"alias separate completion");
            auto* got=static_cast<const LightListSample*>(readback.contents);
            for(uint32_t z=0;z<16;++z)for(uint32_t y=0;y<17;++y)for(uint32_t x=0;x<30;++x){
                const auto i=(z*17+y)*30+x;
                if(got[i].first!=i*13+epoch || got[i].packed!=((z<<24)|(y<<16)|(x+epoch))){
                    std::fprintf(stderr,"separate alias mismatch mode=%u epoch=%u i=%u actual=%08x:%08x expected=%08x:%08x\n",mode,epoch,i,got[i].first,got[i].packed,i*13+epoch,(z<<24)|(y<<16)|(x+epoch));
                    std::exit(1);
                }
            }
        }
        std::printf("PASS: %s, distinct physical alias wrappers, real producer completion, 261120 exact texels\n",mode?"kernel":"blits");
    }

    // Actual writer completes before CPU snapshot. Exact-byte equality
    // permits skipping the transfer even when the producer ran again.
    ExactLinearArraySnapshot cache;
    std::vector<uint8_t> raw(copy.total_bytes);
    unsigned hits=0,updates=0;
    for(uint32_t cycle=0;cycle<16;++cycle){
        const uint32_t epoch=1+cycle/4; // three identical repeats per epoch
        auto first=[q commandBuffer];auto e=[first computeCommandEncoder];
        [e setComputePipelineState:write_pso];[e setBuffer:producer offset:0 atIndex:0];[e setBytes:&epoch length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(30,17,16) threadsPerThreadgroup:MTLSizeMake(8,4,1)];[e endEncoding];
        [first commit];[first waitUntilCompleted];
        Check(first.status==MTLCommandBufferStatusCompleted,"snapshot producer complete");
        std::memcpy(raw.data(),static_cast<uint8_t*>(mapped)+256,raw.size());
        auto cb=[q commandBuffer];
        if(cache.Matches(raw))++hits;
        else{
            auto staging=[d newBufferWithBytes:raw.data() length:raw.size() options:MTLResourceStorageModeShared];
            Check(bool(staging),"immutable staging");
            e=[cb computeCommandEncoder];Check(EncodeLinearRG32ArrayCopy(e,copy_pso,staging,0,array,copy),"snapshot update");
            [e endEncoding];Check(cache.Remember(raw),"remember exact content");++updates;
        }
        // Once the snapshot is taken, a later CPU write to guest backing
        // must not change the array that this draw consumes.
        auto* first_word=static_cast<uint32_t*>(mapped)+64;
        *first_word=0x1234abcd;
        e=[cb computeCommandEncoder];Check(EncodeLightListProbe(e,pipeline,array,readback,full),"snapshot reader");
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted,"snapshot read complete");
        auto* got=static_cast<const LightListSample*>(readback.contents);
        for(uint32_t z=0;z<16;++z)for(uint32_t y=0;y<17;++y)for(uint32_t x=0;x<30;++x){
            const auto i=(z*17+y)*30+x;
            Check(got[i].first==i*13+epoch&&got[i].packed==((z<<24)|(y<<16)|(x+epoch)),"snapshot reuse exact");
        }
    }
    Check(hits==12&&updates==4,"cache reuse counts");
    raw[0]^=1;Check(!cache.Matches(raw),"one changed byte misses");
    raw[0]^=1;Check(cache.Matches(raw),"same bytes match");
    raw.back()^=1;Check(!cache.Matches(raw),"padding change misses");
    cache.Invalidate();Check(!cache.Matches(raw),"invalidate");
    std::puts("PASS: 16 real GPU producer/snapshot/read cycles, 130560 exact texels; 12 copies eliminated, 4 updates, later guest write cannot mutate snapshot");
    producer=nil;consumer=nil;
    munmap(mapped,length);
    std::printf("PASS: 64 same-resource writer/copy/reader epochs, 522240 texels, 8 physical command buffers, %.2f ms\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
    return 0;
}}
