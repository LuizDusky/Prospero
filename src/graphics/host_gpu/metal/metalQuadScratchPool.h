#pragma once
#import <Metal/Metal.h>
#include <atomic>
#include <array>
#include <utility>
#include <cstdint>
#include <map>
#include <list>
#include <iterator>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace Libs::Graphics::Metal {
// CPU-visible private-to-this-draw scratch allocations. Exact-size by
// default; explicitly bounded near-fit reuse for logical patch records only.
// No guest backing, resource aliases, or reuse before both GPU consumers finish.
class QuadScratchPool {
public:
    struct Stats {uint64_t hits=0,misses=0,bytes=0,count=0,evictions=0;};
    explicit QuadScratchPool(uint64_t byte_limit=64ull<<20,uint64_t count_limit=4096,bool near_fit=false,bool replace_old=false)
        : max_bytes(byte_limit),max_count(count_limit),allow_near_fit(near_fit),replace_oldest(replace_old) {}
    template<class Allocate>
    id<MTLBuffer> Acquire(NSUInteger bytes,Allocate&& allocate) {
        {
            std::lock_guard lock(mutex);
            auto it=free.lower_bound(bytes);
            // Only buffers already allocated at their original logical size
            // are eligible. No round-up allocation and no change to any
            // shader-visible record count or stride. Avoid oversized reuse.
            if(it!=free.end() && (it->first==bytes ||
                (allow_near_fit && bytes>=256u && it->first-bytes<=bytes/8u))) {
                const auto capacity=it->first;
                auto entry=it->second.back();id<MTLBuffer> result=entry->buffer;
                it->second.pop_back();recent.erase(entry);
                if(it->second.empty())free.erase(it);
                stats.bytes-=capacity;--stats.count;++stats.hits;return result;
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
            if(n>max_bytes || max_count==0)continue;
            if(replace_oldest) {
                // A scene change must not permanently pin old size classes.
                // The oldest COMPLETED free entry is always at the front of
                // its size bucket. No leased buffer is in either container.
                while(!recent.empty() && (n>max_bytes-stats.bytes || stats.count>=max_count)) {
                    const auto size=recent.front().bytes;
                    auto bucket=free.find(size);
                    bucket->second.pop_front();if(bucket->second.empty())free.erase(bucket);
                    recent.pop_front();stats.bytes-=size;--stats.count;++stats.evictions;
                }
            }
            if(n>max_bytes-stats.bytes || stats.count>=max_count)continue;
            recent.push_back({n,b});free[n].push_back(std::prev(recent.end()));stats.bytes+=n;++stats.count;
        }
    }
    Stats GetStats(){std::lock_guard lock(mutex);return stats;}
private:
    std::mutex mutex;
    struct FreeEntry {NSUInteger bytes;id<MTLBuffer> buffer;};
    std::list<FreeEntry> recent;
    std::map<NSUInteger,std::deque<std::list<FreeEntry>::iterator>> free;
    const uint64_t max_bytes,max_count;
    const bool allow_near_fit,replace_oldest;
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
