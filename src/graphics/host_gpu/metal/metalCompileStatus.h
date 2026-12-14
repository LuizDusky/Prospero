#pragma once

#include <atomic>
#include <cstdint>
#include <chrono>

namespace Libs::Graphics::Metal {

// Shared with the UI thread. Never acquire a renderer/compiler lock to read
// status: a synchronous driver compile can block that lock for minutes.
enum class CompileKind { Shader, Pipeline };
struct CompileCounters {
    std::atomic<uint32_t> active {0};
    std::atomic<uint64_t> completed {0};
    std::atomic<uint64_t> failed {0};
};
inline CompileCounters g_shader_compiles, g_pipeline_compiles;
inline std::atomic<uint64_t> g_library_reads{0}, g_archive_hits{0}, g_archive_misses{0};
inline std::atomic<uint32_t> g_library_pending{0};
inline std::atomic<uint32_t> g_foreground_compile_requests{0};
// Sum of request wall times (overlap is possible). Distinguish this from
// actual GPU idle time. Counts and timings include exact-key gate waits.
inline std::atomic<uint64_t> g_foreground_compile_count{0},g_foreground_compile_ns{0};
// Covers a required exact cache miss, including waiting for an already
// active compiler. Hot cache hits and speculative work bypass this scope.
class ForegroundCompileScope {
public:
    explicit ForegroundCompileScope(bool required=true):active(required){
        if(active){begin=std::chrono::steady_clock::now();g_foreground_compile_requests.fetch_add(1,std::memory_order_acq_rel);}
    }
    ~ForegroundCompileScope(){
        if(active){
            g_foreground_compile_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count(),std::memory_order_relaxed);
            g_foreground_compile_count.fetch_add(1,std::memory_order_relaxed);
            g_foreground_compile_requests.fetch_sub(1,std::memory_order_acq_rel);
        }
    }
    ForegroundCompileScope(const ForegroundCompileScope&)=delete;
    ForegroundCompileScope& operator=(const ForegroundCompileScope&)=delete;
private:
    bool active;
    std::chrono::steady_clock::time_point begin{};
};

class CompileActivity {
public:
    explicit CompileActivity(CompileKind kind): counters(kind == CompileKind::Shader ? g_shader_compiles : g_pipeline_compiles) {
        counters.active.fetch_add(1, std::memory_order_relaxed);
    }
    CompileActivity(const CompileActivity&) = delete;
    CompileActivity& operator=(const CompileActivity&) = delete;
    ~CompileActivity() { Finish(false); }
    void Finish(bool success) {
        if (finished) return;
        finished = true;
        (success ? counters.completed : counters.failed).fetch_add(1, std::memory_order_relaxed);
        counters.active.fetch_sub(1, std::memory_order_release);
    }
private:
    CompileCounters& counters;
    bool finished = false;
};

struct CompileStatus {
    uint32_t active_shaders, active_pipelines;
    // Preserve the original total of successful shader preparations for diagnostics.
    uint64_t shaders, pipelines, failures, library_reads, archive_hits;
    uint32_t pending;
    uint64_t NewShaders() const { return shaders >= library_reads ? shaders - library_reads : 0; }
};
inline CompileStatus GetCompileStatus() {
    return {g_shader_compiles.active.load(std::memory_order_acquire),
            g_pipeline_compiles.active.load(std::memory_order_acquire),
            g_shader_compiles.completed.load(std::memory_order_relaxed),
            g_pipeline_compiles.completed.load(std::memory_order_relaxed),
            g_shader_compiles.failed.load(std::memory_order_relaxed) + g_pipeline_compiles.failed.load(std::memory_order_relaxed),
            g_library_reads.load(std::memory_order_relaxed), g_archive_hits.load(std::memory_order_relaxed),
            g_library_pending.load(std::memory_order_relaxed)};
}
} // namespace Libs::Graphics::Metal
