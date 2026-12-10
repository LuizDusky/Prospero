#pragma once
#include <condition_variable>
#include <mutex>
#include <unordered_set>

namespace Libs::Graphics::Metal {
// Cache hits bypass the gate. For an exact miss, one producer owns the
// key until publication or failure; unrelated keys compile concurrently.
// No cache mutex is held across Metal compiler IPC or a condition wait.
template<class Key,class Hash=std::hash<Key>> class PipelineCompileGate {
public:
    class Lease {
    public:
        Lease(PipelineCompileGate& gate,const Key& key):owner(gate),value(key) {
            std::unique_lock lock(owner.mutex);
            owner.cv.wait(lock,[&]{return owner.pending.count(value)==0;});
            owner.pending.insert(value);
        }
        Lease(const Lease&)=delete;
        Lease& operator=(const Lease&)=delete;
        ~Lease(){
            {std::lock_guard lock(owner.mutex);owner.pending.erase(value);}
            owner.cv.notify_all();
        }
    private:
        PipelineCompileGate& owner;
        Key value;
    };
    [[nodiscard]] Lease Acquire(const Key& key){return Lease(*this,key);}
private:
    std::mutex mutex;
    std::condition_variable cv;
    std::unordered_set<Key,Hash> pending;
};
} // namespace Libs::Graphics::Metal
