#include "graphics/guest_gpu/guestQueueWake.h"

#include <atomic>
#include <array>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <semaphore>
#include <thread>
#include <vector>
#include <chrono>

static void Check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main() {
    using Libs::Graphics::GuestQueueWake;
    auto wake = std::make_shared<GuestQueueWake>();
    wake->PublishLabel();
    wake->PublishLabel();
    {
        Common::LockGuard lock(wake->mutex);
        Check(wake->WaitForRetry(), "publication before wait was lost");
        Check(!wake->WaitForRetry(), "consumed hint prevented timed fallback");
    }
    std::binary_semaphore ready {0};
    std::atomic<unsigned> label {0};
    // A retained callback is allowed to outlive the owner's reference.
    std::thread callback([retained = wake, &ready, &label] {
        ready.acquire();
        label.store(42);
        retained->PublishLabel();
    });
    auto waiter = std::move(wake);
    {
        Common::LockGuard lock(waiter->mutex);
        ready.release();
        Check(waiter->WaitForRetry(1000000) && label.load() == 42,
              "blocked queue did not wake after the real write");
    }
    callback.join();
    // Queue selection must consider a newly published label even when a
    // different queue is already runnable. Only the blocked WAIT head may
    // be retried: FIFO, non-WAIT suspensions and the actual predicate survive.
    struct Head {bool blocked,wait_blocked;};
    std::array<std::deque<Head>,4> queues;
    queues[0]={{true,true},{true,true}};
    queues[1]={{false,false}};
    queues[2]={{true,false}};
    {
        Common::LockGuard lock(waiter->mutex);
        Check(waiter->RetryPublishedLabels(queues)==0 && queues[0].front().blocked,"no publication changed eligibility");
    }
    waiter->PublishLabel();waiter->PublishLabel();
    {
        Common::LockGuard lock(waiter->mutex);
        Check(waiter->RetryPublishedLabels(queues)==1,"published label did not unblock wait head beside runnable compute");
        Check(!queues[0].front().blocked && queues[0].front().wait_blocked,"actual predicate retry identity lost");
        Check(queues[0][1].blocked && !queues[1].front().blocked && queues[2].front().blocked,"FIFO/non-label wait changed");
        queues[0].front().blocked=true; // predicate still false: suspend again
        Check(waiter->RetryPublishedLabels(queues)==0 && queues[0].front().blocked,"hint satisfied wait without new publication");
    }
    waiter->PublishLabel();
    {
        Common::LockGuard lock(waiter->mutex);
        Check(waiter->RetryPublishedLabels(queues)==1,"subsequent publication lost");
        Check(!waiter->WaitForRetry(),"consumed early hint prevented timed fallback");
    }
    // Exact-width coalescing: an 8-byte publication can satisfy either
    // 4-byte half, and a different address does not wake unrelated work.
    // Bloom collisions are harmless extra retries, so select disjoint bits.
    {
        struct WaitHead {bool blocked,wait_blocked;uint64_t wait_address;uint32_t wait_size;};
        std::array<std::deque<WaitHead>,5> q;
        constexpr uint64_t addr=0x12340000;
        const auto bits=GuestQueueWake::LabelMask(addr,8);
        uint64_t unrelated=addr+8;
        while(bits&GuestQueueWake::LabelMask(unrelated,4))unrelated+=4;
        q[0]={{true,true,addr,4},{true,true,addr,8}};
        q[1]={{true,true,addr+4,4}};
        q[2]={{true,true,unrelated,4}};
        q[3]={{true,false,addr,4}};
        q[4]={{true,true,0,0}};
        waiter->PublishMask(bits);
        {
            Common::LockGuard lock(waiter->mutex);
            Check(waiter->RetryPublishedLabels(q)==3,"exact width or unknown hint lost");
            Check(q[0][1].blocked&&q[2].front().blocked&&q[3].front().blocked,"unrelated or non-head changed");
            Check(waiter->RetryPublishedLabels(q)==0,"consumed mask reused");
        }
        waiter->PublishMask(GuestQueueWake::LabelMask(unrelated,4));
        {
            Common::LockGuard lock(waiter->mutex);
            const auto hint=waiter->WaitForRetryMask();
            Check(GuestQueueWake::RetryMask(q,hint)==1&&!q[2].front().blocked,"later exact publication lost");
            Check(waiter->WaitForRetryMask()==0,"timed fallback lost");
        }
        q[2].front().blocked=true;
        waiter->PublishLabel(); // unknown actual writer: broad retry
        {
            Common::LockGuard lock(waiter->mutex);
            Check(waiter->RetryPublishedLabels(q)==1,"unknown producer must retry all WAIT heads");
        }
        std::puts("PASS: coalesced address/width hints, 32-bit halves of 64-bit writes, unrelated and non-WAIT heads preserved; timed fallback");
    }
    // Bounded prefix polling is only a completion test. A matching
    // predicted value is not enough; the real writer must publish it.
    {
        using Libs::Graphics::PollCompletedPrefix;
        std::atomic<uint64_t> tick{0};
        Check(!PollCompletedPrefix(0,[&]{return tick.load(std::memory_order_acquire)>=1;}),"zero budget invented completion");
        Check(!PollCompletedPrefix(50,[&]{return tick.load(std::memory_order_acquire)>=1;}),"bounded wait invented completion");
        unsigned payload=0;
        std::binary_semaphore go{0};
        std::thread producer([&]{go.acquire();payload=91;tick.store(1,std::memory_order_release);});
        go.release();
        // CI scheduling can take more than a short production spin;
        // test the successful branch without a timing assertion.
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
        bool done=false;
        do{
            done=PollCompletedPrefix(256,[&]{return tick.load(std::memory_order_acquire)>=1;});
            if(!done)std::this_thread::yield();
        }while(!done && std::chrono::steady_clock::now()<deadline);
        producer.join();
        Check(done&&payload==91,"real prefix publication not acquired");
        Check(PollCompletedPrefix(0,[&]{return tick.load(std::memory_order_acquire)>=1;}),"already-complete prefix rejected");
        std::puts("PASS: bounded completion poll, timeout and acquire of actual producer data");
    }
    // Many real producers publish independent data. The last release
    // exchange of a coalesced run must not lose visibility of earlier
    // publishers; the retry hint itself is never a satisfied predicate.
    {
        constexpr unsigned producers=8,iterations=10000;
        auto w=std::make_shared<GuestQueueWake>();
        std::array<std::atomic<unsigned>,producers> labels{};
        std::array<unsigned,producers> seen{};
        std::vector<std::thread> workers;
        for(unsigned i=0;i<producers;++i)workers.emplace_back([&,i]{for(unsigned j=1;j<=iterations;++j){labels[i].store(j,std::memory_order_relaxed);w->PublishLabel();}});
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        uint64_t wakes=0;
        while(true){
            Common::LockGuard lock(w->mutex);
            if(w->WaitForRetry(1000)){++wakes;for(unsigned i=0;i<producers;++i)seen[i]=labels[i].load(std::memory_order_relaxed);}
            bool done=true;for(auto v:seen)done &= v==iterations;
            if(done)break;
            Check(std::chrono::steady_clock::now()<deadline,"coalesced final publication lost");
        }
        for(auto& t:workers)t.join();
        Check(wakes>0 && wakes<=producers*iterations,"invalid coalesced wake count");
        std::printf("PASS: %u concurrent label publications, %llu actual retry hints; all final values visible\n",producers*iterations,(unsigned long long)wakes);
    }
    std::puts("Queue wake passed: early and concurrent publication, coalescing, timed retry and runnable-queue selection");
}
