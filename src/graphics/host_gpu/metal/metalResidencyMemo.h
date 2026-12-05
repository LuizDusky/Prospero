#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
namespace Libs::Graphics::Metal {
template<size_t N=1024> class ResidencyMemo {
    static_assert(N>0 && (N&(N-1))==0);
    struct Entry {uint64_t serial=0;uintptr_t resource=0;uint32_t usage=0;};
    std::array<Entry,N> entries{};
    Entry& At(uintptr_t r){return entries[((r>>4)^(r>>14))&(N-1)];}
public:
    bool Contains(uint64_t serial,uintptr_t resource,uint32_t usage) {
        auto& e=At(resource);
        return resource && e.serial==serial && e.resource==resource && (e.usage&usage)==usage;
    }
    void Record(uint64_t serial,uintptr_t resource,uint32_t usage) {
        auto& e=At(resource);
        if(e.serial!=serial || e.resource!=resource)e={serial,resource,usage};else e.usage|=usage;
    }
};
}
