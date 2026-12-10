#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <source_location>

#if defined(__APPLE__)
#include "graphics/host_gpu/metal/metalRenderer.h"
#include "graphics/host_gpu/metal/metalCompletionTimeline.h"
#include <memory>
#endif

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;

class MasterSemaphore {
public:
	explicit MasterSemaphore(GraphicContext& graphics);
	~MasterSemaphore();
	KYTY_CLASS_NO_COPY(MasterSemaphore);

	[[nodiscard]] uint64_t CurrentTick() const noexcept {
		return m_current_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t KnownGpuTick() const noexcept {
		#if defined(__APPLE__)
        if (m_metal_timeline) return m_metal_timeline->Completed();
#endif
        return m_gpu_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool     IsFree(uint64_t tick) const noexcept {
#if defined(__APPLE__)
		if (Metal::UseNativeMetalBackend()) return !m_metal_timeline || m_metal_timeline->IsComplete(tick);
#endif
		return KnownGpuTick() >= tick;
	}
	[[nodiscard]] uint64_t NextTick() noexcept {
		return m_current_tick.fetch_add(1, std::memory_order_release);
	}
	[[nodiscard]] vk::Semaphore Handle() const noexcept { return m_semaphore; }

#if defined(__APPLE__)
    [[nodiscard]] std::shared_ptr<Metal::CompletionTimeline> MetalTimeline() const noexcept { return m_metal_timeline; }
#endif
	void Refresh();
	void Wait(uint64_t tick, std::source_location site = std::source_location::current());
	void SetProfiler(CommandScheduler* scheduler) noexcept { m_profiler = scheduler; }

private:
#if defined(__APPLE__)
    std::shared_ptr<Metal::CompletionTimeline> m_metal_timeline;
#endif
	GraphicContext&       m_graphics;
	CommandScheduler*     m_profiler = nullptr;
	vk::Semaphore         m_semaphore = nullptr;
	std::atomic<uint64_t> m_gpu_tick {0};
	std::atomic<uint64_t> m_current_tick {1};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_
