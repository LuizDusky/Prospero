#include "graphics/guest_gpu/guestQueueWake.h"

#include <atomic>
#include <array>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <semaphore>
#include <thread>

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
    std::puts("Queue wake passed: early and concurrent publication, coalescing, timed retry and runnable-queue selection");
}
