#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALCONTEXT_H_

#include "common/common.h"
#include "graphics/host_gpu/metal/metalCompletionTimeline.h"
#include "graphics/host_gpu/metal/metalInflightBudget.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#else
typedef void* id;
#endif

namespace Libs::Graphics { struct GuestQueueWake; }

namespace Libs::Graphics::Metal {

struct MetalDeviceCapabilities {
	std::string device_name;
	bool        has_unified_memory          = true;
	bool        supports_metal3             = false;
	bool        supports_metal4             = false;
	bool        supports_family_apple7      = false;
	bool        supports_family_apple8      = false;
	bool        supports_family_apple9      = false;
	bool        supports_family_apple10     = false;
	bool        supports_barycentrics       = false;
	bool        supports_argument_buffers_tier2 = false;
	uint32_t    max_threads_per_threadgroup = 1024;
	uint32_t    max_buffer_length_mb        = 0;
};

// Registers and commits a helper command buffer on the renderer queue; do not commit it again. `what` names the watchdog path.
void KytyCommitTrackedCommandBuffer(id commandBuffer, const char* what);

class MetalContext {
public:
	static MetalContext& Instance();

	MetalContext();
	~MetalContext();

	KYTY_CLASS_NO_COPY(MetalContext);

	[[nodiscard]] bool Initialize();
	void               Shutdown();
	[[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }

#ifdef __OBJC__
	[[nodiscard]] id<MTLDevice>              GetDevice() const noexcept { return m_device; }
	[[nodiscard]] id<MTLCommandQueue>        GetCommandQueue() const noexcept { return m_command_queue; }
	[[nodiscard]] id<MTLCommandBuffer>       GetCurrentCommandBuffer();
	[[nodiscard]] id<MTLRenderCommandEncoder>  GetActiveRenderEncoder() const noexcept { return m_active_render_encoder; }
	[[nodiscard]] id<MTLComputeCommandEncoder> GetActiveComputeEncoder() const noexcept { return m_active_compute_encoder; }

	void SetActiveRenderEncoder(id<MTLRenderCommandEncoder> encoder) noexcept;
	void SetActiveComputeEncoder(id<MTLComputeCommandEncoder> encoder) noexcept;
#else
	[[nodiscard]] id GetDevice() const noexcept { return m_device; }
	[[nodiscard]] id GetCommandQueue() const noexcept { return m_command_queue; }
	[[nodiscard]] id GetCurrentCommandBuffer();
	[[nodiscard]] id GetActiveRenderEncoder() const noexcept { return m_active_render_encoder; }
	[[nodiscard]] id GetActiveComputeEncoder() const noexcept { return m_active_compute_encoder; }

	void SetActiveRenderEncoder(id encoder) noexcept;
	void SetActiveComputeEncoder(id encoder) noexcept;
#endif

	void EndCurrentEncoder();
	// Grows with every encoder the context starts. Residency declared on an encoder holds for that encoder only, so callers keying a
	// cache of "already declared" resources on it must drop the cache when this changes.
	[[nodiscard]] uint64_t EncoderSerial() const noexcept { return m_encoder_serial; }
	// A byte fill of guest memory requested while a render pass is open: it runs, in GPU order after that pass, in one blit encoder
	// when the pass ends, instead of splitting the pass after every draw (hundreds of 1920x1080 load/store round trips per frame).
	void QueueBlitFill(id buffer, uint64_t offset, uint64_t length, uint8_t value);
    // Only an already-open renderer CB may accept a simple EOP label.
    // The logical tick owns the pending copies even if internal helpers
    // commit the physical CB before the scheduler flushes that tick.
    bool QueueEopLabelBlit(id buffer,uint64_t offset,uint64_t physical,uint64_t value,uint32_t size,
                           const std::shared_ptr<CompletionTimeline>& timeline,uint64_t tick,
                           const std::shared_ptr<GuestQueueWake>& wake);

	void CommitCommandBuffer(bool wait = false, std::shared_ptr<CompletionTimeline> timeline = {}, uint64_t tick = 0,
                             QueueCompletionPrefix::Action publication = {});
	void WaitUntilIdle();
    [[nodiscard]] bool HasOpenWork();

	[[nodiscard]] const MetalDeviceCapabilities& GetCapabilities() const noexcept { return m_capabilities; }

private:
	void QueryCapabilities();

#ifdef __OBJC__
	id<MTLDevice>              m_device                 = nil;
	id<MTLCommandQueue>        m_command_queue          = nil;
	id<MTLCommandBuffer>       m_current_command_buffer = nil;
	// Bounds committed-but-unfinished command buffers; IOGPU blocks forever in
	// -[MTLCommandQueue commandBuffer] once its in-flight limit is reached.

	id<MTLRenderCommandEncoder>  m_active_render_encoder  = nil;
	id<MTLComputeCommandEncoder> m_active_compute_encoder = nil;
#else
	id m_device                 = nullptr;
	id m_command_queue          = nullptr;
	id m_current_command_buffer = nullptr;
	id m_active_render_encoder  = nullptr;
	id m_active_compute_encoder = nullptr;
#endif

    std::shared_ptr<InflightBudget> m_inflight_budget;
	struct PendingBlitFill {
		id       buffer = nullptr;
		uint64_t offset = 0;
		uint64_t length = 0;
		uint8_t  value  = 0;
	};
	std::vector<PendingBlitFill> m_pending_fills;
    struct PendingEopLabel {
        id buffer = nullptr;
        uint64_t offset = 0, physical = 0, value = 0;
        uint32_t size = 0;
    };
    std::vector<PendingEopLabel> m_pending_eop_labels;
    std::shared_ptr<CompletionTimeline> m_eop_label_timeline;
    std::shared_ptr<GuestQueueWake> m_eop_label_wake;
    uint64_t m_eop_label_tick = 0;

	uint64_t                     m_encoder_serial = 0;
	bool                         m_command_buffer_handed_out = false;

	MetalDeviceCapabilities m_capabilities {};
	std::mutex              m_mutex;
	bool                    m_initialized = false;
};

// KYTY_GPU_CAPTURE=<frame>: start a Metal GPU trace (device capture) at the start of that frame and
// stop it at the start of the next one. Writes <KYTY_GPU_CAPTURE_DIR or runs dir>/frame<N>.gputrace.
// Needs MTL_CAPTURE_ENABLED=1 in the environment of the process.
void GpuCaptureTick(uint64_t frame);
// Hotkey support (F9 in the game window): capture the next presented frame as a .gputrace (needs MTL_CAPTURE_ENABLED=1 at launch),
// and a short status string for the window title ("" when idle).
void        RequestGpuCapture();
std::string GpuCaptureTitleSuffix();
// Vulkan (MoltenVK) counterpart, driven by KYTY_VK_GPU_CAPTURE.
void VkGpuCaptureTick(uint64_t frame);

} // namespace Libs::Graphics::Metal

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALCONTEXT_H_
