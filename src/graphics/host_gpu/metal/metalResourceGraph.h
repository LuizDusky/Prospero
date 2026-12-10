#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <span>
#include <cstdlib>

namespace Libs::Graphics::Metal {

// Explicit access to physical memory or a retained independent Metal
// allocation. Different texture views have one storage identity but
// may have different binding identities. Unknown/overflow is not proof.
struct ResourceAccess {
    enum class Domain : uint8_t { Physical, Allocation, Texture };
    Domain domain=Domain::Allocation;
    uint64_t storage=0,begin=0,end=0;
    uintptr_t binding=0;
    bool write=false;
    bool Valid() const {return storage && binding && begin<end;}
    bool Overlaps(const ResourceAccess& b) const {
        return domain==b.domain && storage==b.storage && begin<b.end && b.begin<end;
    }
    bool Hazard(const ResourceAccess& b) const {return (write||b.write)&&Overlaps(b);}
};
class ResourceGraph {
public:
    static constexpr size_t Capacity=256;
    enum class Decision {Independent,Barrier,Alias,Full,Unknown};
    static bool TextureViewBarrierEnabled(){
        static const bool on=[] {const char* v=std::getenv("KYTY_METAL_TEXTURE_VIEW_BARRIER");return v&&v[0]=='1';}();
        return on;
    }
    Decision Classify(std::span<const ResourceAccess> next,bool use_frontier=false,bool* already_ordered=nullptr) const {
        if(already_ordered)*already_ordered=false;
        if(next.empty()||next.size()>Capacity)return Decision::Unknown;
        for(const auto& r:next)if(!r.Valid())return Decision::Unknown;
        bool barrier=false,unordered=false;
        for(const auto& r:next)for(size_t i=0;i<used;++i){
            if(!r.Hazard(history[i]))continue;
            if(r.binding!=history[i].binding &&
               !(r.domain==ResourceAccess::Domain::Texture && TextureViewBarrierEnabled()))return Decision::Alias;
            barrier=true;
            // A full scope barrier orders all previous dispatches in this
            // encoder before every subsequent dispatch. Same-object RAW,
            // WAR and WAW before that frontier do not need another barrier.
            // Keep ALL alias history: a GPU barrier is not proof of
            // coherence between distinct physical backing objects.
            unordered|=i>=barrier_frontier;
        }
        if(next.size()>Capacity-used)return Decision::Full;
        if(already_ordered)*already_ordered=barrier&&!unordered;
        return (use_frontier?unordered:barrier)?Decision::Barrier:Decision::Independent;
    }
    bool Append(std::span<const ResourceAccess> next) {
        if(next.size()>Capacity-used)return false;
        for(const auto& r:next)if(!r.Valid())return false;
        for(const auto& r:next)history[used++]=r;
        return true;
    }
    // Call only AFTER encoding a real full buffer+texture scope barrier,
    // before appending the next dispatch's accesses.
    void RecordFullBarrier(){barrier_frontier=used;}
    void Reset(){used=barrier_frontier=0;}
    size_t Size()const{return used;}
private:
    std::array<ResourceAccess,Capacity> history{};
    size_t used=0,barrier_frontier=0;
};
} // namespace Libs::Graphics::Metal

#ifdef __OBJC__
#import <Metal/Metal.h>
#include <cstring>
#include <vector>
#include "kernel/memory.h"

namespace Libs::Graphics::Metal {
inline uintptr_t ResourceIdentity(id<MTLResource> r) {
    return reinterpret_cast<uintptr_t>((__bridge void*)r);
}
inline ResourceAccess PhysicalBufferAccess(id<MTLBuffer> b,uint64_t offset,uint64_t bytes,bool write) {
    if(!b || !bytes || offset>b.length || bytes>b.length-offset || b.heap || !b.contents)return {};
    uint64_t base=0,capacity=0;
    if(!LibKernel::Memory::GetGuestBackingAlias(&base,&capacity)||!base)return {};
    const auto contents=reinterpret_cast<uint64_t>(b.contents);
    if(contents<base || contents-base>capacity || offset>capacity-(contents-base) ||
       bytes>capacity-(contents-base)-offset)return {};
    const uint64_t physical=contents-base+offset;
    return {ResourceAccess::Domain::Physical,base,physical,physical+bytes,ResourceIdentity(b),write};
}
inline ResourceAccess OwnedBufferAccess(id<MTLBuffer> b,uint64_t offset,uint64_t bytes,bool write) {
    if(!b||!bytes||b.heap||offset>b.length||bytes>b.length-offset)return {};
    const auto identity=ResourceIdentity(b);
    return {ResourceAccess::Domain::Allocation,identity,offset,offset+bytes,identity,write};
}
inline ResourceAccess TextureStorageAccess(id<MTLTexture> texture,bool write) {
    if(!texture)return {};
    auto root=texture;
    unsigned views=0;
    while(root.parentTexture && views++<16)root=root.parentTexture;
    if(root.parentTexture || root.heap || root.iosurface || root.storageMode==MTLStorageModeMemoryless)return {};
    // Buffer-backed textures can overlap raw buffer accesses. Use the
    // entire actual backing buffer conservatively; no guessed row span.
    if(auto b=root.buffer){
        auto a=PhysicalBufferAccess(b,0,b.length,write);
        if(a.Valid())a.binding=ResourceIdentity(texture);
        return a;
    }
    return {ResourceAccess::Domain::Texture,ResourceIdentity(root),0,1,ResourceIdentity(texture),write};
}

// Immutable binds for one native dispatch. Bytes are copied before
// returning to the interpreter. Resource ownership is retained by the
// packet until useResource and dispatch are encoded on the owner lane.
struct NativeComputePacket {
    id<MTLComputePipelineState> pipeline=nil;
    struct Inline {uint32_t index;std::vector<uint8_t> data;};
    struct Residency {id<MTLResource> object;MTLResourceUsage usage;};
    std::vector<Inline> constants;
    std::vector<Residency> resources;
    std::vector<ResourceAccess> accesses;
    bool complete=true;
    void Bytes(const void* ptr,size_t size,uint32_t index){
        if(!ptr||!size)return;
        auto* b=static_cast<const uint8_t*>(ptr);
        for(auto& item:constants)if(item.index==index){item.data.assign(b,b+size);return;}
        constants.push_back({index,{b,b+size}});
    }
    void Use(id<MTLResource> r,MTLResourceUsage usage){
        if(!r)return;
        for(auto& e:resources)if(e.object==r){e.usage=static_cast<MTLResourceUsage>(e.usage|usage);return;}
        resources.push_back({r,usage});
    }
    void Access(ResourceAccess a){
        if(!a.Valid()||accesses.size()>=ResourceGraph::Capacity){complete=false;return;}
        accesses.push_back(a);
    }
    void Encode(id<MTLComputeCommandEncoder> encoder)const{
        [encoder setComputePipelineState:pipeline];
        for(const auto& c:constants)[encoder setBytes:c.data.data() length:c.data.size() atIndex:c.index];
        for(const auto& r:resources)[encoder useResource:r.object usage:r.usage];
    }

};
} // namespace Libs::Graphics::Metal
#endif
