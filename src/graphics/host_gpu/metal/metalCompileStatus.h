#pragma once

#include <atomic>
#include <cstdint>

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
    uint64_t shaders, pipelines, failures;
};
inline CompileStatus GetCompileStatus() {
    return {g_shader_compiles.active.load(std::memory_order_acquire),
            g_pipeline_compiles.active.load(std::memory_order_acquire),
            g_shader_compiles.completed.load(std::memory_order_relaxed),
            g_pipeline_compiles.completed.load(std::memory_order_relaxed),
            g_shader_compiles.failed.load(std::memory_order_relaxed) + g_pipeline_compiles.failed.load(std::memory_order_relaxed)};
}
} // namespace Libs::Graphics::Metal
