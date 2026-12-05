#pragma once
#import <Metal/Metal.h>
#include <cstdint>
#include <span>
#include <limits>

namespace Libs::Graphics::Metal {
struct LabelBlitCopy {
    id<MTLBuffer> destination = nil;
    uint64_t offset = 0;
    uint32_t size = 0;
};

inline bool ValidLabelRange(uint64_t address, uint32_t size) {
    return (size==4 || size==8) && address && !(address&(size-1u)) &&
           address<=UINT64_MAX-size;
}

// Called in actual queue commit order, with no active encoder. The event
// chain cannot jump past a prior CB: each final signal waits on its
// predecessor. The intermediate signal/wait gates the copies on *all*
// commands previously encoded into this CB, not just tracked resources.
// The copies deliberately occur at the logical EOP tick tail, matching
// the old CPU publication boundary. Never use these events as CPU ticks.
inline bool EncodeLabelBlitTail(id<MTLCommandBuffer> cb,id<MTLEvent> prefix,
                                uint64_t serial,id<MTLBuffer> source,uint64_t base,
                                std::span<const LabelBlitCopy> copies) {
    if(!cb || !prefix || !serial || serial>UINT64_MAX/2) return false;
    if(!copies.empty()) {
        if(!source || (base&3u) || base>source.length ||
           copies.size()>(source.length-base)/8u)return false;
        for(const auto& c:copies)
            if(!c.destination || (c.size!=4 && c.size!=8) ||
               (c.offset&(c.size-1u)) || c.offset>c.destination.length ||
               c.size>c.destination.length-c.offset)return false;
    }
    const uint64_t done=serial*2, previous=done-2;
    if(previous)[cb encodeWaitForEvent:prefix value:previous];
    if(!copies.empty()) {
        const uint64_t ready=done-1;
        [cb encodeSignalEvent:prefix value:ready];
        [cb encodeWaitForEvent:prefix value:ready];
        id<MTLBlitCommandEncoder> blit=[cb blitCommandEncoder];
        if(!blit)return false;
        blit.label=@"Guest EOP label tail";
        for(size_t i=0;i<copies.size();++i) {
            const auto& c=copies[i];
            [blit copyFromBuffer:source sourceOffset:base+8u*i
                        toBuffer:c.destination destinationOffset:c.offset size:c.size];
        }
        [blit endEncoding];
    }
    [cb encodeSignalEvent:prefix value:done];
    return true;
}
} // namespace Libs::Graphics::Metal
