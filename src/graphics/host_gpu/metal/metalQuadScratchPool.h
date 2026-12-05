#pragma once
#import <Metal/Metal.h>
#include <atomic>
#include <array>
#include <utility>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace Libs::Graphics::Metal {
// Only exact-size, CPU-visible private-to-this-draw scratch allocations.
// No guest backing, resource aliases, or reuse before both GPU consumers finish.
class QuadScratchPool {
public:
    struct Stats {uint64_t hits=0,misses=0,bytes=0,count=0;};
    explicit QuadScratchPool(uint64_t byte_limit=64ull<<20,uint64_t count_limit=4096)
        : max_bytes(byte_limit),max_count(count_limit) {}
    template<class Allocate>
    id<MTLBuffer> Acquire(NSUInteger bytes,Allocate&& allocate) {
        {
            std::lock_guard lock(mutex);
            auto it=free.find(bytes);
            if(it!=free.end()) {
                id<MTLBuffer> result=it->second.back();it->second.pop_back();
                if(it->second.empty())free.erase(it);
                stats.bytes-=bytes;--stats.count;++stats.hits;return result;
            }
            ++stats.misses;
        }
        return allocate();
    }
    void Return(const std::vector<id<MTLBuffer>>& buffers) {
        std::lock_guard lock(mutex);
        for(id<MTLBuffer> b:buffers) {
            if(!b)continue;
            const auto n=b.length;
            if(n>max_bytes-stats.bytes || stats.count>=max_count)continue;
            free[n].push_back(b);stats.bytes+=n;++stats.count;
        }
    }
    Stats GetStats(){std::lock_guard lock(mutex);return stats;}
private:
    std::mutex mutex;
    std::map<NSUInteger,std::vector<id<MTLBuffer>>> free;
    const uint64_t max_bytes,max_count;
    Stats stats;
};
// Single recording-thread cache: retain the exact function identity, never
// infer layout equivalence from a guest hash or recycled ObjC pointer.
class QuadArgumentEncoderCache {
public:
    id<MTLArgumentEncoder> Get(id<MTLFunction> function) {
        const auto key=reinterpret_cast<uintptr_t>((__bridge void*)function);
        const auto home=(key>>4u)%entries.size();
        Entry* available=nullptr;
        for(size_t probe=0;probe<4;++probe) {
            auto& entry=entries[(home+probe)%entries.size()];
            if(entry.function==function && entry.encoder){++hits;return entry.encoder;}
            if(!entry.function && !available)available=&entry;
        }
        auto& entry=available?*available:entries[home];
        entry.function=function;
        entry.encoder=[function newArgumentEncoderWithBufferIndex:0];
        ++misses;
        return entry.encoder;
    }
    uint64_t Hits() const{return hits;}
    uint64_t Misses() const{return misses;}
private:
    struct Entry {id<MTLFunction> function=nil;id<MTLArgumentEncoder> encoder=nil;};
    std::array<Entry,64> entries{};
    uint64_t hits=0,misses=0;
};
class QuadScratchLease {
public:
    explicit QuadScratchLease(std::shared_ptr<QuadScratchPool> p):pool(std::move(p)){buffers.reserve(7);}
    template<class Allocate> id<MTLBuffer> Acquire(NSUInteger bytes,Allocate&& allocate) {
        auto b=pool->Acquire(bytes,std::forward<Allocate>(allocate));
        if(b)buffers.push_back(b);return b;
    }
    // The LS/HS/factor CB and the actual TES CB may differ. Two completions
    // are required even when they are the same CB; validation runs first.
    void Complete() {
        if(remaining.fetch_sub(1,std::memory_order_acq_rel)==1) {
            pool->Return(buffers);buffers.clear();
        }
    }
private:
    std::shared_ptr<QuadScratchPool> pool;
    std::vector<id<MTLBuffer>> buffers;
    std::atomic<unsigned> remaining{2};
};
} // namespace Libs::Graphics::Metal
