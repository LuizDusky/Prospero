#include "graphics/host_gpu/metal/metalInflightBudget.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <thread>
#include <semaphore>
#include <memory>
using namespace Libs::Graphics::Metal;
static void Check(bool ok,const char* why) {
    if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}
}
int main(){@autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();auto queue=[dev newCommandQueue];
    auto gate=[dev newSharedEvent];
    Check(queue&&gate,"Metal unavailable");
    auto budget=std::make_shared<InflightBudget>(4);
    for(unsigned i=0;i<4;++i) {
        budget->Acquire();
        auto cb=[queue commandBuffer];
        [cb encodeWaitForEvent:gate value:i+1];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b){
            Check(b.status==MTLCommandBufferStatusCompleted,"GPU completion");
            budget->Release();
        }];
        [cb commit];
    }
    std::atomic<bool> acquired{false};
    std::thread worker([&]{budget->Acquire();acquired=true;budget->Release();});
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Check(!acquired,"four permits must block fifth");
    Check(budget->SetLimit(8),"raise limit");
    worker.join();
    auto first=budget->TakeStats();
    Check(acquired&&first.peak==5&&first.live==4&&first.blocked==1&&first.wait_ns>0,"raise limit stats");
    Check(budget->SetLimit(2),"lower limit");
    acquired=false;
    std::thread lower([&]{budget->Acquire();acquired=true;budget->Release();});
    gate.signaledValue=2;
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    Check(!acquired,"lower limit must not discard permits");
    gate.signaledValue=3;
    lower.join();
    gate.signaledValue=4;
    auto tail=[queue commandBuffer];[tail commit];[tail waitUntilCompleted];
    for(unsigned i=0;i<100 && budget->TakeStats().live!=0;++i)std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Check(budget->TakeStats().live==0,"permit leak");
    Check(!budget->SetLimit(0)&&!budget->SetLimit(65),"invalid limit");
    Check(budget->SetLimit(64),"source default limit");
    for(unsigned i=0;i<64;++i)budget->Acquire();
    Check(budget->TakeStats().peak==64,"64 permits");
    for(unsigned i=0;i<64;++i)budget->Release();
    Check(!budget->TakeStats().live,"CPU release");
    std::puts("PASS: live Metal completion permits; 4->8->2, no early release, exact wait accounting; 64 permits and invalid limit rejection");
}}
