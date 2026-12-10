#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace Libs::Graphics::Metal {

// Counts open + committed renderer CBs, not logical guest submissions.
// Keep the existing completion ownership. Changing the limit neither
// grants completion early nor invalidates existing permits.
class InflightBudget {
public:
    static constexpr unsigned MaxLimit=64;
    struct Stats {
        unsigned limit=0, live=0, peak=0;
        uint64_t acquisitions=0, blocked=0, wait_ns=0;
    };
    explicit InflightBudget(unsigned limit):limit_(std::clamp(limit,1u,MaxLimit)) {}
    bool SetLimit(unsigned value) {
        if(!value || value>MaxLimit)return false;
        std::lock_guard lock(mutex_);
        if(value!=limit_) {limit_=value;cv_.notify_all();}
        return true;
    }
    void Acquire() {
        std::unique_lock lock(mutex_);
        ++acquisitions_;
        if(live_>=limit_) {
            ++blocked_;
            const auto begin=std::chrono::steady_clock::now();
            cv_.wait(lock,[&]{return live_<limit_;});
            wait_ns_+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-begin).count();
        }
        peak_=std::max(peak_,++live_);
    }
    void Release() {
        std::lock_guard lock(mutex_);
        if(!live_)std::abort();
        --live_;cv_.notify_one();
    }
    Stats TakeStats() {
        std::lock_guard lock(mutex_);
        Stats s{limit_,live_,peak_,acquisitions_,blocked_,wait_ns_};
        peak_=live_;acquisitions_=blocked_=wait_ns_=0;
        return s;
    }
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    unsigned limit_,live_=0,peak_=0;
    uint64_t acquisitions_=0,blocked_=0,wait_ns_=0;
};
}
