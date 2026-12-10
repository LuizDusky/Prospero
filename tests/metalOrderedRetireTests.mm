#include "graphics/host_gpu/metal/metalCompletionHandler.h"
#include "graphics/host_gpu/metal/metalCompletionTimeline.h"
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <algorithm>
#include <semaphore>
using namespace Libs::Graphics::Metal;
using namespace std::chrono_literals;
using Clock=std::chrono::steady_clock;
static void Check(bool ok,const char* why){if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}}
int main(){@autoreleasepool{
    auto device=MTLCreateSystemDefaultDevice();
    auto queue=[device newCommandQueue];
    Check(bool(queue),"Metal queue");
    std::vector<double> measurements[2];
    unsigned verified=0;
    for(unsigned phase=0;phase<4;++phase){
        const unsigned mode=(phase==1 || phase==2);
        for(unsigned i=0;i<96;++i){@autoreleasepool{
            auto prefix=std::make_shared<QueueCompletionPrefix>();
            auto timeline=std::make_shared<CompletionTimeline>();
            auto data=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            auto cb=[queue commandBuffer];
            Check(bool(data)&&bool(cb),"resource creation");
            auto gate=[device newSharedEvent];
            const bool gated=i==0;
            if(gated)[cb encodeWaitForEvent:gate value:1];
            auto e=[cb blitCommandEncoder];
            [e fillBuffer:data range:NSMakeRange(0,64) value:uint8_t(i+1)];[e endEncoding];
            auto state=std::make_shared<std::atomic<unsigned>>(0);
            const auto serial=prefix->Submit();
            prefix->AttachLatest(timeline,1,[state,data,i]{
                Check(state->fetch_add(1)==1,"publication must follow retirement once");
                for(unsigned k=0;k<64;++k)Check(static_cast<const uint8_t*>(data.contents)[k]==uint8_t(i+1),"GPU output stale");
            });
            MTLCommandBufferHandler retire=^(id<MTLCommandBuffer> done){
                Check(done.status==MTLCommandBufferStatusCompleted,"real retirement status");
                Check(state->fetch_add(1)==0,"retirement must occur once");
            };
            MTLCommandBufferHandler publish=^(id<MTLCommandBuffer> done){
                prefix->Finish(serial,done.status==MTLCommandBufferStatusCompleted);
            };
            if(mode)InstallOrderedCompletion(cb,retire,publish);
            else{[cb addCompletedHandler:retire];InstallOrderedCompletion(cb,nil,publish);}
            auto t0=Clock::now();[cb commit];
            if(gated){
                Check(timeline->WaitFor(1,2ms)==CompletionTimeline::Result::Pending,"premature timeline");
                Check(state->load()==0,"premature callback");
                gate.signaledValue=1;
            }
            Check(timeline->WaitFor(1,3s)==CompletionTimeline::Result::Complete,"completed timeline");
            Check(prefix->WaitIdle()&&state->load()==2,"exact once completion");
            if(i>=8)measurements[mode].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t0).count());
            ++verified;
        }}
    }
    for(unsigned mode=0;mode<2;++mode){
        auto& a=measurements[mode];std::sort(a.begin(),a.end());
        std::printf("mode=%u n=%zu end_to_end_p50_us=%.2f p95_us=%.2f\n",mode,a.size(),a[a.size()/2],a[a.size()*95/100]);
    }
    std::printf("PASS: %u actual GPU submissions, %u exact bytes, no early retirement or duplicate publication\n",verified,verified*64);
}}
