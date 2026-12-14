#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stop_token>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics::Metal {
// Retain the actual primary order; append only additional observed
// demand tokens in their observed order. Never turn journal-only keys into
// fake demand. A bounded union is a coverage hint, not a guest trace.
inline void AppendObservedDemand(std::vector<uint64_t>& primary,const std::vector<uint64_t>& additional,size_t limit) {
    std::unordered_set<uint64_t> seen(primary.begin(),primary.end());
    for(const auto token:additional) {
        if(primary.size()>=limit)break;
        if(seen.insert(token).second)primary.push_back(token);
    }
}

// Prefer the exact previous first-use trace. Journal-only historical
// keys do not describe scene order and must not move the forecast frontier.
// Retain the full journal for normal exact-key demand and sync/ahead modes.
template<class Job,class Token>
size_t OrderForecastJobs(std::vector<Job>& jobs,const std::vector<uint64_t>& prior,Token token) {
    if(prior.empty())return 0;
    std::unordered_map<uint64_t,size_t> rank;
    for(size_t i=0;i<prior.size();++i)rank.try_emplace(prior[i],i);
    // Compute a rank once per original job. Never repeatedly hash a job
    // while sorting or use a potentially absent key in the comparator.
    std::vector<std::pair<size_t,size_t>> ranked;
    ranked.reserve(jobs.size());
    for(size_t i=0;i<jobs.size();++i) {
        const auto it=rank.find(token(jobs[i]));
        if(it!=rank.end())ranked.emplace_back(it->second,i);
    }
    if(ranked.empty())return 0;
    const size_t excluded=jobs.size()-ranked.size();
    std::stable_sort(ranked.begin(),ranked.end(),[](auto a,auto b){return a.first<b.first;});
    std::vector<Job> ordered;ordered.reserve(ranked.size());
    for(const auto& [position,index]:ranked)ordered.push_back(std::move(jobs[index]));
    jobs=std::move(ordered);
    return excluded;
}

// Candidate keys are scheduling hints, never actual observed demand.
// Interleave only predictions with a known observed predecessor. Existing
// actual tokens retain their relative order; never write this expanded
// vector to the persistent demand trace or coverage.
inline std::vector<uint64_t> ExpandPredictedDemand(
    const std::vector<uint64_t>& actual,
    const std::unordered_map<uint64_t,std::vector<uint64_t>>& predictions,
    size_t extra_limit) {
    std::unordered_set<uint64_t> seen(actual.begin(),actual.end());
    std::vector<uint64_t> result;result.reserve(actual.size());
    size_t added=0;
    for(auto token:actual) {
        if(auto it=predictions.find(token);it!=predictions.end()) {
            for(auto candidate:it->second) {
                if(added>=extra_limit)break;
                if(candidate && seen.insert(candidate).second) {
                    result.push_back(candidate);++added;
                }
            }
        }
        result.push_back(token);
    }
    return result;
}

// Scheduling hints only. A fingerprint never identifies a shader or a PSO
// for execution. The journal retains exact full keys; collisions can affect
// speculative ordering but cannot substitute a pipeline.
class PipelineForecast {
public:
    struct Snapshot {size_t next,frontier,total,omitted,backfilled;};
    PipelineForecast(const std::vector<uint64_t>& tokens,size_t horizon,size_t scene_window=0,
                     size_t recent_end=SIZE_MAX)
        : total(tokens.size()),window(std::max(size_t(1),horizon)),
          scene(std::min(scene_window,size_t(4096))),recent(std::min(total,recent_end)) {
        for(size_t i=0;i<tokens.size();++i)positions.try_emplace(tokens[i],i);
    }
    void Observe(uint64_t token) {
        {std::lock_guard lock(mutex);
            auto it=positions.find(token);if(it==positions.end())return;
            const size_t position=it->second+1;
            if(position<=frontier)return;
            // One isolated out-of-order first use is not a scene change.
            // Require a second distinct, nearby forward anchor before
            // abandoning a prefix. Normal in-window progress needs no
            // confirmation. Keep the old horizon until evidence arrives.
            if(position-frontier>window) {
                if(!far_anchor || position<=*far_anchor || position-*far_anchor>window) {
                    far_anchor=position;
                    return;
                }
            }
            far_anchor.reset();
            const size_t old_frontier=frontier;
            frontier=position;
            const auto floor=frontier>window?frontier-window:0;
            // A scene jump changes priority, not the set of work.
            // Keep disjoint unclaimed intervals; when the forward window
            // is satisfied, recover these exact keys on idle workers.
            // A jump into merged history must not discard the already
            // eligible tail of the last route. Drain just that bounded
            // interval first, then resume at the new window.
            if(next<floor){
                const size_t end=std::min(recent,old_frontier+std::min(scene,total-old_frontier));
                const size_t keep=scene && old_frontier && position>recent ? std::min(end,floor) : 0;
                if(next<keep)priority.emplace_back(next,keep);
                const size_t start=std::max(next,keep);
                if(start<floor)deferred.emplace_back(start,floor);
                omitted+=floor-start;
                next=floor;
            }
        }
        cv.notify_all();
    }
    // No foreground request is delayed by a speculative queue. Already
    // issued driver IPC cannot be preempted; do not admit new work while
    // observed foreground compilation requests are outstanding.
    std::optional<size_t> Claim(std::stop_token stop,const std::atomic<uint32_t>& foreground) {
        std::unique_lock lock(mutex);
        // After a real first use, prioritize the next scene over abandoned
        // prefixes. Do not enlarge the startup burst or jump detection radius.
        const auto forward_ready=[&]{
            const size_t extra=frontier && frontier<recent ? std::min(scene,recent-frontier) : 0;
            return next<frontier+std::min(std::max(window,extra),total-frontier);
        };
        const auto work_ready=[&]{return !priority.empty() || forward_ready() || !deferred.empty();};
        while(!stop.stop_requested() && (next<total || !priority.empty() || !deferred.empty())) {
            if(foreground.load(std::memory_order_acquire)==0) {
                if(!priority.empty()) {
                    auto& range=priority.front();
                    const auto index=range.first++;
                    if(range.first==range.second)priority.pop_front();
                    return index;
                }
                if(forward_ready())return next++;
                if(!deferred.empty()) {
                    auto& range=deferred.front();
                    const auto index=range.first++;
                    if(range.first==range.second)deferred.pop_front();
                    ++backfilled;
                    return index;
                }
            }
            cv.wait_for(lock,stop,std::chrono::milliseconds(10),[&]{
                return (next==total && priority.empty() && deferred.empty()) ||
                    (work_ready() && foreground.load(std::memory_order_acquire)==0);
            });
        }
        return std::nullopt;
    }
    Snapshot GetSnapshot() const {std::lock_guard lock(mutex);return {next,frontier,total,omitted,backfilled};}
private:
    const size_t total,window,scene,recent;
    mutable std::mutex mutex;
    std::condition_variable_any cv;
    std::unordered_map<uint64_t,size_t> positions;
    size_t next=0,frontier=0,omitted=0,backfilled=0;
    std::deque<std::pair<size_t,size_t>> priority,deferred;
    std::optional<size_t> far_anchor;
};
} // namespace Libs::Graphics::Metal
