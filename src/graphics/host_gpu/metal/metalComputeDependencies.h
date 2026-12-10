#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#ifdef __OBJC__
#import <Metal/Metal.h>
#include <cstdlib>
#endif

namespace Libs::Graphics::Metal {

// Half-open intervals in one canonical physical backing store, not
// virtual addresses, wrapper IDs or shader hashes. A read/read overlap
// is independent. RAW/WAR/WAW require an actual buffer memory barrier.
struct ComputeAccessRange {
    uint64_t begin=0,end=0;
    bool written=false;
    uintptr_t object=0;
    [[nodiscard]] bool Valid()const{return begin<end;}
    [[nodiscard]] bool Conflicts(const ComputeAccessRange& b)const{
        return (written||b.written)&&begin<b.end&&b.begin<end;
    }
};

class ComputeDependencyWindow {
public:
    static constexpr std::size_t Capacity=256;
    enum class Admission{Independent,Barrier,AliasWait,Invalid};
    [[nodiscard]] Admission Classify(std::span<const ComputeAccessRange> next)const {
        if(next.empty()||next.size()>Capacity)return Admission::Invalid;
        for(const auto& n:next)if(!n.Valid())return Admission::Invalid;
        if(next.size()>Capacity-used)return Admission::AliasWait;
        bool barrier=false;
        for(const auto& n:next)for(std::size_t i=0;i<used;++i) {
            if(!n.Conflicts(ranges[i]))continue;
            // Actual Metal object identity matters even for the same physical
            // bytes. A GPU scope/event barrier alone failed on distinct UMA
            // wrappers. Retain earlier history until true completion.
            if(!n.object || !ranges[i].object || n.object!=ranges[i].object)
                return Admission::AliasWait;
            barrier=true;
        }
        return barrier?Admission::Barrier:Admission::Independent;
    }
    // Caller must encode same-object barrier or complete prior alias work.
    void Append(std::span<const ComputeAccessRange> next){
        for(const auto& n:next)ranges[used++]=n;
    }
    void Reset(){used=0;}
    [[nodiscard]] std::size_t Size()const{return used;}
private:
    std::array<ComputeAccessRange,Capacity> ranges{};
    std::size_t used=0;
};

#ifdef __OBJC__
// GPU-side ordering of a concurrent encoder at an owner boundary.
// This does NOT establish visibility between different UMA wrappers;
// the experimental compute graph must isolate known alias conflicts.
inline bool CloseConcurrentComputeEpoch(id<MTLCommandBuffer> cb,id<MTLComputeCommandEncoder> enc,
                                        __strong id<MTLEvent>& event,uint64_t& value) {
    if(!enc || enc.dispatchType!=MTLDispatchTypeConcurrent)return false;
    if(!cb)std::abort();
    if(!event){event=[cb.device newEvent];value=0;}
    if(!event || value==UINT64_MAX)std::abort();
    [enc endEncoding];
    ++value;
    [cb encodeSignalEvent:event value:value];
    [cb encodeWaitForEvent:event value:value];
    return true;
}
#endif

} // namespace Libs::Graphics::Metal
