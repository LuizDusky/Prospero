#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace Libs::Graphics {

// GPU-thread-only bounded history of encoded Metal compute write descriptors.
// A descriptor overlapping a changed command buffer is a candidate, not proof
// of a physical GPU write (the kernel might not touch that byte).
struct Pm4WriteCandidate {
    uint64_t address, bytes, guest_hash, native_hash, submit;
    uint32_t slot;
};
struct Pm4WriteHistory {
    std::array<Pm4WriteCandidate,32768> ring{};
    uint64_t count=0;
};
inline Pm4WriteHistory* Pm4WriteHistoryForThread() {
    static const bool enabled = [] {
        const char* value=std::getenv("KYTY_PM4_WRITE_HISTORY");
        return value && value[0]=='1';
    }();
    if (!enabled) return nullptr;
    static thread_local auto history=std::make_unique<Pm4WriteHistory>();
    return history.get();
}
inline void RecordPm4WriteCandidate(uint64_t address,uint64_t bytes,uint64_t guest_hash,
                                    uint64_t native_hash,uint64_t submit,uint32_t slot) {
    if(address==0 || bytes==0 || bytes>UINT64_MAX-address) return;
    if(auto* h=Pm4WriteHistoryForThread()) h->ring[h->count++%h->ring.size()]={address,bytes,guest_hash,native_hash,submit,slot};
}
inline void DumpPm4WriteCandidates(uint64_t address,uint64_t bytes) {
    if(bytes==0 || bytes>UINT64_MAX-address) return;
    auto* h=Pm4WriteHistoryForThread();
    if(!h) return;
    size_t matches=0;
    for(uint64_t i=h->count;i>0 && h->count-i<h->ring.size() && matches<16;--i) {
        const auto& e=h->ring[(i-1)%h->ring.size()];
        if(e.address<address+bytes && address<e.address+e.bytes) {
            ++matches;
            std::fprintf(stderr,"[Pm4WriterCandidate] guest=0x%llx native=0x%llx submit=%llu slot=%u range=0x%llx+%llu\n",
                (unsigned long long)e.guest_hash,(unsigned long long)e.native_hash,(unsigned long long)e.submit,e.slot,
                (unsigned long long)e.address,(unsigned long long)e.bytes);
        }
    }
    std::fprintf(stderr,"[Pm4WriterCandidate] range=0x%llx+%llu matches=%zu (bounded history, descriptors only)\n",
        (unsigned long long)address,(unsigned long long)bytes,matches);
}
} // namespace Libs::Graphics
