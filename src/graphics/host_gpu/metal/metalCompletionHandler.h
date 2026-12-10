#pragma once
#import <Metal/Metal.h>

namespace Libs::Graphics::Metal {
// Both actions belong to the same successfully submitted physical buffer.
// Preserve retirement-before-prefix order, keep Metal's actual status,
// and retain both captures until invocation. Do not wait or publish a
// software completion in this adapter.
inline void InstallOrderedCompletion(id<MTLCommandBuffer> cb,
    MTLCommandBufferHandler retire, MTLCommandBufferHandler publish) {
    if(!retire){[cb addCompletedHandler:publish];return;}
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
        retire(done);
        publish(done);
    }];
}
}
