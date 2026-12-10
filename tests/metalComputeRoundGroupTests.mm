#include "graphics/guest_gpu/command_processor/pm4ComputeRoundGroup.h"
#include "graphics/host_gpu/metal/metalCompletionTimeline.h"
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace Libs::Graphics;
using namespace Libs::Graphics::Metal;
static void Check(bool ok,const char* why){if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}}
int main(){ @autoreleasepool {
    const std::array<uint32_t,5> direct{0xc0031500,1,1,1,0};
    Check(IsComputeRoundGroupRoot(direct),"direct root grammar");
    auto device=MTLCreateSystemDefaultDevice();
    auto queue=[device newCommandQueue];
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint *d [[buffer(0)]],constant uint &mode [[buffer(1)]],uint i [[thread_position_in_grid]]) { if(mode==0)d[i]=i*17u+3u;else d[i]=d[i]*2u+1u; }" options:nil error:nullptr];
    auto pso=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:nullptr];
    auto buffer=[device newBufferWithLength:64*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    Check(device&&queue&&lib&&pso&&buffer,"Metal fixture initialization");
    for(unsigned i=0;i<64;++i) {
        auto prefix=std::make_shared<QueueCompletionPrefix>();
        auto timeline=std::make_shared<CompletionTimeline>();
        std::memset(buffer.contents,0,buffer.length);
        auto cmd=[queue commandBuffer];
        auto fence=[device newFence];
        Check(cmd&&fence,"command buffer and fence");
        for(uint32_t pass=0;pass<2;++pass){
            auto enc=[cmd computeCommandEncoder];
            if(pass)[enc waitForFence:fence];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buffer offset:0 atIndex:0];
            [enc setBytes:&pass length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            if(!pass)[enc updateFence:fence];
            [enc endEncoding];
        }
        const auto serial=prefix->Submit();
        prefix->AttachLatest(timeline,1);
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> done){prefix->Finish(serial,done.status==MTLCommandBufferStatusCompleted);}];
        Check(!timeline->IsComplete(1),"unsubmitted work advanced timeline");
        [cmd commit];
        Check(timeline->WaitFor(1,std::chrono::seconds(3))==CompletionTimeline::Result::Complete,"physical completion");
        Check(prefix->Submitted()==1&&prefix->WaitIdle(),"exactly one physical submit");
        const auto* words=static_cast<const uint32_t*>(buffer.contents);
        for(unsigned w=0;w<64;++w)Check(words[w]==(w*17u+3u)*2u+1u,"ordered RAW result");
    }
    std::puts("PASS: 64 real two-encoder Metal groups, one physical submit each, 4096 exact words, no pre-submit tick completion");
    return 0;
}}
