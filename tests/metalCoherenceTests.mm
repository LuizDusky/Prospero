// Isolated MSL 3.2 device-publication probe. Does not change emulator lowering.
// Distinguishes payload errors from finite polling/forward-progress timeouts.
#import <Metal/Metal.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

static const char* source=R"MSL(
#include <metal_stdlib>
using namespace metal;
#ifndef PROBE_FENCES
#define PROBE_FENCES 1
#endif
struct ProbeAB {
    coherent(device) device atomic_uint* words [[id(0)]];
    coherent(device) device atomic_uint* started [[id(1)]];
    device uint4* result [[id(2)]];
};
struct ProbeParams { uint word_count; uint epoch; };
inline uint expected_word(uint record,uint component,uint epoch) {
    return record*0x9e3779b9u ^ component*0x85ebca6bu ^ epoch ^ 0xa53cc35au;
}
inline void device_fence() {
#if PROBE_FENCES
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
#endif
}
kernel void coherent_probe(constant ProbeAB& ab [[buffer(0)]],
    constant ProbeParams& p [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]],uint3 local [[thread_position_in_threadgroup]]) {
    if(group.x>1 || group.y || group.z || local.x>=32 || local.y || local.z)return;
    constexpr uint records=64,cap=8192;
    for(uint wave_half=0;wave_half!=2;++wave_half) {
        const uint i=local.x+wave_half*32,base=i*5,out=group.x==0?records+i:i;
        if(base>p.word_count || p.word_count-base<5) {
            ab.result[out]=uint4(3,0,i,0);continue;
        }
        if(group.x==0) {
            uint k=0;
            for(;k!=cap;++k)
                if(atomic_load_explicit(&ab.started[i],memory_order_relaxed)==p.epoch)break;
            for(uint c=0;c!=4;++c)
                atomic_store_explicit(&ab.words[base+c],expected_word(i,c,p.epoch),memory_order_relaxed);
            device_fence();
            atomic_store_explicit(&ab.words[base+4],p.epoch,memory_order_relaxed);
            ab.result[out]=uint4(k==cap?4:0,k,i,p.epoch);
        } else {
            atomic_store_explicit(&ab.started[i],p.epoch,memory_order_relaxed);
            uint ready=0,k=0;
            for(;k!=cap;++k) {
                ready=atomic_load_explicit(&ab.words[base+4],memory_order_relaxed);
                device_fence();
                if(ready==p.epoch)break;
            }
            uint mismatch=0;
            if(ready==p.epoch)for(uint c=0;c!=4;++c)
                mismatch|=atomic_load_explicit(&ab.words[base+c],memory_order_relaxed)^expected_word(i,c,p.epoch);
            ab.result[out]=uint4(ready!=p.epoch?1:mismatch!=0?2:0,k,i,mismatch);
        }
    }
}
)MSL";
static void Check(bool ok,const char* text) { if(!ok)throw std::runtime_error(text); }
int main() { @autoreleasepool { try {
    auto device=MTLCreateSystemDefaultDevice();Check(device!=nil,"no Metal device");
    auto queue=[device newCommandQueue];
    for(unsigned fences=0;fences<2;++fences) {
        auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion3_2;
        opts.preprocessorMacros=@{@"PROBE_FENCES":@(fences)};
        if(@available(macOS 15.0,*)) {
            opts.mathMode=MTLMathModeSafe;
            opts.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        } else throw std::runtime_error("MSL 3.2 requires macOS 15");
        NSError* error=nil;
        auto library=[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&error];
        if(!library)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
        Check(library!=nil,"MSL 3.2 coherent argument-buffer compilation failed");
        auto function=[library newFunctionWithName:@"coherent_probe"];
        auto pipeline=[device newComputePipelineStateWithFunction:function error:&error];
        Check(pipeline!=nil,"coherent compute pipeline failed");
        auto ae=[function newArgumentEncoderWithBufferIndex:0];
        auto ab=[device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
        auto words=[device newBufferWithLength:352*4 options:MTLResourceStorageModeShared];
        auto started=[device newBufferWithLength:64*4 options:MTLResourceStorageModeShared];
        auto result=[device newBufferWithLength:132*16 options:MTLResourceStorageModeShared];
        [ae setArgumentBuffer:ab offset:0];[ae setBuffer:words offset:0 atIndex:0];
        [ae setBuffer:started offset:0 atIndex:1];[ae setBuffer:result offset:0 atIndex:2];
        uint64_t success=0,timeouts=0,producer_timeouts=0,payload_errors=0,polls=0,bounds=0,concurrent=0;
        double gpu_ms=0;
        for(uint32_t epoch=1;epoch<=9;++epoch) {
            const uint32_t count=epoch==9?319:320;
            auto w=static_cast<uint32_t*>(words.contents);
            for(uint32_t i=0;i<352;++i)w[i]=i<count?0:0xdeadbeefu;
            std::memset(started.contents,0,started.length);
            std::memset(result.contents,0xcd,result.length);
            const uint32_t params[2]={count,epoch};
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline];[enc setBuffer:ab offset:0 atIndex:0];
            [enc setBytes:params length:sizeof(params) atIndex:1];
            [enc useResource:words usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            [enc useResource:started usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            [enc useResource:result usage:MTLResourceUsageWrite];
            [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);
            Check(cb.status==MTLCommandBufferStatusCompleted,"coherence GPU command failed");
            gpu_ms+=(cb.GPUEndTime-cb.GPUStartTime)*1000;
            const auto r=static_cast<const uint32_t*>(result.contents);
            for(uint32_t i=0;i<64;++i) {
                const uint32_t cs=r[i*4],ps=r[(64+i)*4];
                Check(r[i*4+2]==i && r[(64+i)*4+2]==i,"missing result record");
                if(count==319 && i==63) {
                    Check(cs==3 && ps==3,"truncated record accessed");bounds+=2;continue;
                }
                Check(cs<=2 && (ps==0 || ps==4),"unexpected probe status");
                success+=cs==0;timeouts+=cs==1;payload_errors+=cs==2;producer_timeouts+=ps==4;
                concurrent+=ps==0;polls+=r[i*4+1];
            }
            for(uint32_t i=count;i<352;++i)Check(w[i]==0xdeadbeefu,"coherence word guard changed");
            for(uint32_t i=128*4;i<132*4;++i)Check(r[i]==0xcdcdcdcdu,"coherence result guard changed");
        }
        std::printf("coherence fences=%u success=%llu consumer_cap=%llu producer_cap=%llu handshake=%llu payload_errors=%llu polls=%llu bounds=%llu GPU_ms=%.3f AB_bytes=%lu\n",
            fences,(unsigned long long)success,(unsigned long long)timeouts,(unsigned long long)producer_timeouts,
            (unsigned long long)concurrent,(unsigned long long)payload_errors,(unsigned long long)polls,
            (unsigned long long)bounds,gpu_ms,(unsigned long)ae.encodedLength);
        Check(success>0 && payload_errors==0,"publication payload mismatch");
    }
    std::puts("PASS: coherent device AB, atomic words, MSL 3.2 fence API and bounded GPU publication probe; relaxed control passing does not prove ordering");
    return 0;
} catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what());return 1; } } }
