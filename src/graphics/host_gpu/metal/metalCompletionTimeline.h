#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <deque>
#include <memory>
#include <functional>
#include <utility>
#include <vector>

namespace Libs::Graphics::Metal {

inline bool OrderedCompletionEnabled() noexcept {
    static const bool enabled=[] {
        const char* value=std::getenv("KYTY_METAL_ORDERED_COMPLETION");
        return value && value[0]=='1';
    }();
    return enabled;
}

// A renderer submission tick becomes visible only after its Metal command
// buffer actually completes. Same-queue completion of tick N also proves
// execution of earlier ticks. Keep the state alive in completion handlers,
// independently of the scheduler object's lifetime.
class CompletionTimeline {
public:
    [[nodiscard]] uint64_t Completed() const noexcept {
        return m_completed.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool IsComplete(uint64_t tick) const noexcept {
        return Completed()>=tick;
    }
    void Complete(uint64_t tick) {
        if(IsComplete(tick))return;
        {
            std::lock_guard lock(m_mutex);
            if(tick<=m_completed.load(std::memory_order_relaxed))return;
            m_completed.store(tick,std::memory_order_release);
        }
        m_cv.notify_all();
    }
    void Fail(uint64_t tick) {
        {
            std::lock_guard lock(m_mutex);
            if(m_failed==0 || tick<m_failed) m_failed=tick;
        }
        m_cv.notify_all();
    }
    enum class Result { Complete, Failed, Pending };
    [[nodiscard]] Result WaitFor(uint64_t tick,std::chrono::milliseconds timeout) {
        std::unique_lock lock(m_mutex);
        const auto ready=[&]{return (m_failed!=0 && m_failed<=tick) || IsComplete(tick);};
        if(!m_cv.wait_for(lock,timeout,ready)) return Result::Pending;
        if(m_failed!=0 && m_failed<=tick) return Result::Failed;
        return Result::Complete;
    }
private:
    std::atomic<uint64_t> m_completed{0};
    uint64_t m_failed=0;
    std::mutex m_mutex;
    std::condition_variable m_cv;
};
// Logical guest ticks may refer to the same already-submitted queue prefix.
// Completion callbacks can arrive out of order: do not release any tick until
// all earlier actual command buffers have reported success.
class QueueCompletionPrefix {
public:
    // Only bounded publication actions which do not submit/wait for GPU work
    // may be registered. The real CB prefix owns their lifetime.
    using Action=std::function<void()>;
    uint64_t Submit() {
        std::lock_guard lock(mutex);
        records.emplace_back();
        records.back().serial=++submitted;
        return submitted;
    }
    void AttachLatest(const std::shared_ptr<CompletionTimeline>& timeline,uint64_t tick,Action action={}) {
        std::unique_lock lock(mutex);
        if(failed) {timeline->Fail(tick);return;}
        if(records.empty()) {
            if(!action) {timeline->Complete(tick);return;}
            // Already-complete actual prefix. A synthetic ready record
            // serializes the publication with concurrent Attach/Submit
            // without creating any GPU work or advancing actual serials.
            records.emplace_back();
            records.back().serial=completed;
            records.back().done=true;
        }
        auto& record=records.back();
        if(action)record.actions.push_back(std::move(action));
        bool found=false;
        for(auto& waiter:record.waiters) if(waiter.timeline==timeline) {
            if(tick>waiter.tick)waiter.tick=tick;
            if(tick<waiter.first_tick)waiter.first_tick=tick;
            found=true;break;
        }
        if(!found)record.waiters.push_back({timeline,tick,tick});
        DrainReady(lock);
    }
    void Finish(uint64_t serial,bool success) {
        std::unique_lock lock(mutex);
        if(serial<=completed || serial>submitted || failed)return;
        if(!success) {
            failed=true;
            for(auto& record:records)for(auto& waiter:record.waiters)waiter.timeline->Fail(waiter.first_tick);
            cv.notify_all();
            return;
        }
        const size_t index=serial-completed-1+
            (!records.empty() && records.front().serial==completed ? 1u : 0u);
        if(index>=records.size() || records[index].serial!=serial)return;
        records[index].done=true;
        DrainReady(lock);
    }
    bool WaitIdle() {
        std::unique_lock lock(mutex);
        const auto target=submitted;
        cv.wait(lock,[&]{return failed||(completed>=target &&
                                     (records.empty() || records.front().serial>target));});
        return !failed;
    }
    uint64_t Submitted() const {std::lock_guard lock(mutex);return submitted;}
    uint64_t Completed() const {std::lock_guard lock(mutex);return completed;}
private:
    struct Waiter {std::shared_ptr<CompletionTimeline> timeline;uint64_t tick,first_tick;};
    struct Record {uint64_t serial=0;bool done=false;std::vector<Waiter> waiters;std::vector<Action> actions;};
    void DrainReady(std::unique_lock<std::mutex>& lock) {
        // There is exactly one drainer. Do not hold the prefix mutex across
        // memory writes or queue wakeups. A concurrent attach to this same
        // ready record is picked up before releasing any of its waiters.
        if(draining || records.empty() || !records.front().done)return;
        draining=true;
        while(!failed && !records.empty() && records.front().done) {
            if(!records.front().actions.empty()) {
                std::vector<Action> actions;
                actions.swap(records.front().actions);
                lock.unlock();
                for(auto& action:actions)action();
                lock.lock();
                continue;
            }
            for(auto& waiter:records.front().waiters)waiter.timeline->Complete(waiter.tick);
            completed=records.front().serial;
            records.pop_front();
        }
        draining=false;
        cv.notify_all();
    }
    mutable std::mutex mutex;
    std::condition_variable cv;
    std::deque<Record> records;
    uint64_t submitted=0,completed=0;
    bool failed=false,draining=false;
};

inline bool PrefixCompletionEnabled() noexcept {
    static const bool enabled=[] {
        const char* value=std::getenv("KYTY_METAL_PREFIX_COMPLETION");
        return OrderedCompletionEnabled() && value && value[0]=='1' &&
               std::getenv("KYTY_SYNC_ENCODERS")==nullptr;
    }();
    return enabled;
}

} // namespace Libs::Graphics::Metal
