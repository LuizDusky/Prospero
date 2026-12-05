#pragma once

#include "common/threads.h"

#include <cstdint>
#include <utility>

namespace Libs::Graphics {

// The queue lock and its condition outlive GuestGpu when a completion callback is pending.
struct GuestQueueWake {
	Common::Mutex mutex;
	Common::CondVar available;
	bool label_published = false; // protected by mutex

	void PublishLabel() {
		Common::LockGuard lock(mutex);
		if (!label_published) {
			label_published = true;
			available.Signal();
		}
	}

    // Called with mutex held at the start of queue selection. A publication
    // is only permission to re-evaluate a guest wait, never satisfaction.
    // Do not bypass FIFO or change DE/CE/other suspend conditions.
    template<class Queues>
    unsigned RetryPublishedLabels(Queues& queues) {
        if(!std::exchange(label_published,false))return 0;
        unsigned eligible=0;
        for(auto& queue:queues) {
            if(!queue.empty() && queue.front().blocked && queue.front().wait_blocked) {
                queue.front().blocked=false;
                ++eligible;
            }
        }
        return eligible;
    }

	bool WaitForRetry(uint32_t timeout_us = 100) {
		// Called with mutex held. A completion between the failed read and the
		// wait remains visible. Other writers still have the timed retry.
		if (!label_published) available.WaitFor(&mutex, timeout_us);
		return std::exchange(label_published, false);
	}
};

} // namespace Libs::Graphics
