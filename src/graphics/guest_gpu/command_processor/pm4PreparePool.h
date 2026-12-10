#pragma once

#include "graphics/guest_gpu/command_processor/pm4PreparedWork.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>
#include <utility>
#include <cstddef>

namespace Libs::Graphics {

// Read-only PM4 front end. No worker accesses guest addresses, invokes a
// handler, resolves an indirect buffer, evaluates predication, or mutates
// a CP/renderer. Only a CPU-submitted immutable root may enter this pool.
template<class Handler>
class Pm4PreparePool {
    struct LiveBudget {
        std::atomic<size_t> jobs{0},words{0};
    };
public:
    using Storage=std::shared_ptr<const std::vector<uint32_t>>;
    struct Packet {
        Handler handler{};
        uint32_t offset=0, header=0, length=0;
        uint8_t opcode=0;
        uint32_t work=UINT32_MAX;
    };
    struct IndirectTarget {uint64_t address=0;uint32_t dwords=0,offset=0;};
    class Job {
    public:
        ~Job() {
            budget->words.fetch_sub(words->size(),std::memory_order_relaxed);
            budget->jobs.fetch_sub(1,std::memory_order_relaxed);
        }
        [[nodiscard]] bool Ready() const noexcept {
            return ready.load(std::memory_order_acquire);
        }
        [[nodiscard]] bool Valid() const noexcept {return Ready() && valid;}
        [[nodiscard]] std::span<const uint32_t> Words() const noexcept {return *words;}
        [[nodiscard]] size_t PacketCount() const noexcept {return Valid()?packets.size():0;}
        [[nodiscard]] size_t WorkCount() const noexcept {return Valid()?work_items.size():0;}
        [[nodiscard]] std::span<const IndirectTarget> IndirectTargets() const noexcept {
            return Valid()?std::span<const IndirectTarget>(indirect_targets):std::span<const IndirectTarget>{};
        }

        // Entire live payload must still match the worker's immutable
        // copy, not just the header. No speculative task can substitute
        // stale draw counts/addresses/flags after a graphics-root rewrite.
        [[nodiscard]] const Pm4PreparedWork* WorkFor(const Packet& p,
                std::span<const uint32_t> live,bool owned) const noexcept {
            if(!Valid() || p.work>=work_items.size() || p.offset>words->size() ||
               p.length>words->size()-p.offset || live.size()<p.length)return nullptr;
            if(!owned && !std::equal(words->begin()+p.offset,words->begin()+p.offset+p.length,live.begin()))return nullptr;
            return &work_items[p.work];
        }

        // A handler can consume more/less than its declared TYPE3 length
        // (conditional skips, custom NOPs). Never assume the nominal plan
        // determines the next guest PC. Look up the actual cursor offset.
        [[nodiscard]] const Packet* Lookup(uint32_t offset,size_t& hint) const noexcept {
            if(!Valid())return nullptr;
            if(hint<packets.size() && packets[hint].offset==offset)
                return &packets[hint++];
            if(hint>0 && hint<=packets.size() && packets[hint-1].offset==offset)
                return &packets[hint-1]; // suspended WAIT_REG_MEM retry
            auto it=std::lower_bound(packets.begin(),packets.end(),offset,
                         [](const Packet& p,uint32_t at){return p.offset<at;});
            hint=size_t(it-packets.begin());
            if(it==packets.end() || it->offset!=offset)return nullptr;
            ++hint;
            return &*it;
        }
        // Speculative plans for live roots are only a decode hint. The exact
        // current header (including predicate and length) wins on every lookup.
        [[nodiscard]] const Packet* LookupChecked(uint32_t offset,size_t& hint,uint32_t live_header) const noexcept {
            const auto* p=Lookup(offset,hint);
            return p && p->header==live_header ? p : nullptr;
        }
    private:
        friend class Pm4PreparePool;
        explicit Job(Storage source,std::shared_ptr<LiveBudget> lease)
            :words(std::move(source)),budget(std::move(lease)) {
            budget->words.fetch_add(words->size(),std::memory_order_relaxed);
            budget->jobs.fetch_add(1,std::memory_order_relaxed);
        }
        Storage words;
        std::shared_ptr<LiveBudget> budget;
        std::vector<Packet> packets;
        std::vector<Pm4PreparedWork> work_items;
        std::vector<IndirectTarget> indirect_targets;
        bool valid=false;
        std::atomic<bool> ready{false};
    };
    struct Stats {
        uint64_t offered=0, admitted=0, small=0, over_budget=0;
        uint64_t finished=0, invalid=0, dwords=0, packets=0, work_items=0;
        size_t active_workers=0, outstanding=0, peak=0;
    };

    explicit Pm4PreparePool(const std::array<Handler,256>& table,
                            unsigned worker_count=std::thread::hardware_concurrency(),
                            size_t min_dwords=128, size_t max_jobs=128,
                            size_t max_words=2u*1024u*1024u,bool prepare_work=false)
        :handlers(table),minimum(min_dwords),job_limit(max_jobs),word_limit(max_words),prepare_work_items(prepare_work) {
        const unsigned n=std::clamp(worker_count,1u,64u);
        worker_jobs.resize(n);
        workers.reserve(n);
        for(unsigned i=0;i<n;++i)workers.emplace_back([this,i]{Work(i);});
    }
    ~Pm4PreparePool() {
        {
            std::lock_guard lock(mutex);
            stopping=true;
        }
        cv.notify_all();
        for(auto& worker:workers)worker.join();
    }
    Pm4PreparePool(const Pm4PreparePool&)=delete;
    Pm4PreparePool& operator=(const Pm4PreparePool&)=delete;

    // Nonblocking admission. A small root or a saturated preparation queue
    // executes exactly as before. A job holds the same immutable allocation
    // as the root, so moving/requeueing/destruction cannot invalidate it.
    [[nodiscard]] std::shared_ptr<Job> Submit(const Storage& words) {
        // Most compute roots are smaller than the preparation threshold.
        // Reject these before touching the shared worker queue lock; count
        // the exact same offered/small event in one relaxed atomic.
        if(!words || words->size()<minimum){small_offers[SmallOfferShard()].value.fetch_add(1,std::memory_order_relaxed);return {};}
        std::lock_guard lock(mutex);
        ++stats.offered;
        // Limit both source and worst-case decoded metadata memory.
        if(stopping || budget->jobs.load(std::memory_order_relaxed)>=job_limit ||
           words->size()>word_limit ||
           budget->words.load(std::memory_order_relaxed)>word_limit-words->size()) {++stats.over_budget;return {};}
        auto job=std::shared_ptr<Job>(new Job(words,budget));
        ++outstanding;++stats.admitted;
        stats.peak=std::max(stats.peak,outstanding);
        queue.push_back(job);
        cv.notify_one();
        return job;
    }
    [[nodiscard]] Stats TakeStats() {
        std::lock_guard lock(mutex);
        auto result=stats;
        uint64_t small=0;
        for(auto& shard:small_offers)small+=shard.value.exchange(0,std::memory_order_relaxed);
        result.small+=small;result.offered+=small;
        result.active_workers=std::count_if(worker_jobs.begin(),worker_jobs.end(),[](uint64_t n){return n!=0;});
        result.outstanding=outstanding;
        stats={};stats.peak=outstanding;
        std::fill(worker_jobs.begin(),worker_jobs.end(),0);
        return result;
    }
    [[nodiscard]] size_t WorkerCount() const noexcept {return workers.size();}

private:
    static bool Decode(Job& job,const std::array<Handler,256>& table,bool prepare_work) {
        const auto words=job.Words();
        if(words.empty() || words.size()>UINT32_MAX)return false;
        // Avoid a second large allocation on small or mostly long packets.
        job.packets.reserve(std::min<size_t>(words.size()/4+1,4096));
        size_t offset=0;
        while(offset<words.size()) {
            const auto header=words[offset];
            if(header==0x80000000u) {
                job.packets.push_back({{},uint32_t(offset),header,1,0});
                ++offset;continue;
            }
            const auto length=((header>>16)&0x3fffu)+2u;
            if((header>>30)!=3u || length>words.size()-offset) {
                job.packets.clear();job.work_items.clear();job.indirect_targets.clear();return false;
            }
            const auto op=uint8_t(header>>8);
            Packet packet{table[op],uint32_t(offset),header,length,op};
            if(prepare_work && packet.handler) {
                // Only the plain four-word indirect call/chain form. The
                // conditional 14-word branch and arbitrary pointers are
                // never chased by a preparation worker.
                if(op==0x3fu && length==4u && job.indirect_targets.size()<32) {
                    const auto n=words[offset+3]&0xfffffu;
                    const auto addr=uint64_t(words[offset+1])|(uint64_t(words[offset+2])<<32);
                    if(addr && !(addr&3u) && n)job.indirect_targets.push_back({addr,n,uint32_t(offset)});
                }
                const auto work=Pm4PreparedWork::Decode(words.subspan(offset,length));
                if(work.kind!=Pm4PreparedWork::Kind::None) {
                    packet.work=uint32_t(job.work_items.size());
                    job.work_items.push_back(work);
                }
            }
            job.packets.push_back(packet);
            offset+=length;
        }
        return true;
    }
    void Work(unsigned i) {
        for(;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(mutex);
                cv.wait(lock,[&]{return stopping||!queue.empty();});
                if(queue.empty())return;
                job=std::move(queue.front());queue.pop_front();
            }
            // Bad nominal layout is only a cache miss. Let the ordered
            // interpreter decide whether the malformed bytes are reached.
            job->valid=Decode(*job,handlers,prepare_work_items);
            {
                std::lock_guard lock(mutex);
                ++stats.finished;++worker_jobs[i];
                stats.dwords+=job->words->size();
                stats.packets+=job->packets.size();
                stats.work_items+=job->work_items.size();
                stats.invalid+=!job->valid;
                --outstanding;
            }
            job->ready.store(true,std::memory_order_release);
        }
    }
    const std::array<Handler,256> handlers;
    const size_t minimum,job_limit,word_limit;
    const bool prepare_work_items;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> queue;
    std::vector<std::thread> workers;
    std::vector<uint64_t> worker_jobs;
    std::shared_ptr<LiveBudget> budget=std::make_shared<LiveBudget>();
    size_t outstanding=0;
    bool stopping=false;
    Stats stats{};
    // Apple silicon has 128-byte cache lines. Avoid a single bouncing
    // counter on many producer cores; assignment costs one RMW per thread.
    static constexpr size_t small_shards=64;
    struct alignas(128) SmallCounter {std::atomic<uint64_t> value{0};};
    static size_t SmallOfferShard() noexcept {
        static std::atomic<size_t> next{0};
        thread_local const size_t slot=next.fetch_add(1,std::memory_order_relaxed)%small_shards;
        return slot;
    }
    std::array<SmallCounter,small_shards> small_offers{};
};

} // namespace Libs::Graphics
