#pragma once

#include "common/threads.h"

#include <cstdint>
#include <atomic>
#include <utility>
#include <cstdlib>
#include <limits>
#include <chrono>
#include <thread>

namespace Libs::Graphics {

// Short completion wait, not a substitute for a guest memory predicate.
// The owner may use it only when there is no other runnable queue and
// a real submitted prefix is expected to publish the requested label.
template<class Ready>
bool PollCompletedPrefix(uint32_t budget_us,Ready&& ready) {
    if(ready())return true;
    if(!budget_us)return false;
    using Clock=std::chrono::steady_clock;
    const auto deadline=Clock::now()+std::chrono::microseconds(budget_us);
    do{
        for(unsigned i=0;i<32;++i){
            if(ready())return true;
#if defined(__aarch64__) || defined(__arm64__)
            asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
            asm volatile("pause" ::: "memory");
#else
            std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
        }
    }while(Clock::now()<deadline);
    return ready();
}

// The queue lock and its condition outlive GuestGpu when a completion callback is pending.
struct GuestQueueWake {
	Common::Mutex mutex;
	Common::CondVar available;
    // Hints are not dependencies. Hash both halves of an aligned 64-bit
    // label so a 32-bit waiter overlapping either half is retried. Hash
    // collisions only produce an extra real predicate read. Unknown
    // producers use every bit; aliases/CPU writes retain timed fallback.
    std::atomic<uint64_t> published_mask{0};
    static bool TargetedEnabled() {
        static const bool enabled=[] {const char* v=std::getenv("KYTY_PM4_TARGETED_WAKE");return v&&v[0]=='1';}();
        return enabled;
    }
    static uint64_t LabelMask(uint64_t address,uint32_t size) noexcept {
        if(!address || (address&3u) || (size!=4 && size!=8) ||
           address>UINT64_MAX-(size-1))return UINT64_MAX;
        auto bit=[](uint64_t a) {
            uint64_t n=a>>2;
            n^=n>>17;n*=0x9e3779b97f4a7c15ull;n^=n>>29;
            return uint64_t{1}<<(n&63u);
        };
        return bit(address)|(size==8?bit(address+4):0);
    }
    void PublishMask(uint64_t mask) {
        // One atomic is both the pending bit and the coalesced hints.
        // Release RMW transfers visibility of every completed producer.
        // Signal under the mutex to close the condition-variable race.
        if(!mask || published_mask.fetch_or(mask,std::memory_order_acq_rel))return;
        Common::LockGuard lock(mutex);
        available.Signal();
    }
    void PublishLabel(uint64_t address=0,uint32_t size=0) {
        PublishMask(TargetedEnabled()?LabelMask(address,size):UINT64_MAX);
    }
    uint64_t ConsumeMask() {
        return published_mask.exchange(0,std::memory_order_acq_rel);
    }

    // With mutex held; never mark a predicate satisfied. If exact virtual
    // range is unavailable, conservatively retry. Only queue heads change.
    template<class Queues>
    static unsigned RetryMask(Queues& queues,uint64_t mask) {
        if(!mask)return 0;
        unsigned eligible=0;
        for(auto& queue:queues) {
            if(queue.empty())continue;
            auto& head=queue.front();
            if(!head.blocked || !head.wait_blocked)continue;
            if constexpr(requires {head.wait_address;head.wait_size;}) {
                if(!(mask&LabelMask(head.wait_address,head.wait_size)))continue;
            }
            head.blocked=false;++eligible;
        }
        return eligible;
    }
    template<class Queues>
    unsigned RetryPublishedLabels(Queues& queues) {
        return RetryMask(queues,ConsumeMask());
    }

    uint64_t WaitForRetryMask(uint32_t timeout_us=100) {
        if(!published_mask.load(std::memory_order_acquire))available.WaitFor(&mutex,timeout_us);
        return ConsumeMask();
    }
    bool WaitForRetry(uint32_t timeout_us=100) {
        return WaitForRetryMask(timeout_us)!=0;
    }

};

} // namespace Libs::Graphics
