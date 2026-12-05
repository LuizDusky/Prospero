#include "graphics/host_gpu/metal/metalPassTimer.h"
#include "graphics/host_gpu/metal/metalEnv.h"
#include <mach/mach.h>
#include <mach/task_info.h>
#include <algorithm>
#include <unistd.h>
#include <thread>
#include <deque>
#include <map>
#include <string>
#include <mutex>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <vector>
#include "graphics/host_gpu/metal/metalContext.h"
#include "graphics/host_gpu/metal/metalIndirect.h"
#include "graphics/host_gpu/metal/metalOrder.h"
#include "graphics/host_gpu/metal/metalLabelBlit.h"
#include "graphics/host_gpu/metal/metalBuffer.h"
#include "graphics/guest_gpu/guestQueueWake.h"
#include <cstring>
#include "graphics/host_gpu/metal/metalShaderCache.h"
#include "common/logging/log.h"
#include "common/assert.h"

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

namespace Libs::Graphics::Metal {
std::string MetalCacheReport();
}

namespace Libs::Graphics::Metal {

std::string KytyTakeCbOps();  // metalDraw.mm: op labels since the last commit (KYTY_MTL_GPU_TIME)

MetalContext& MetalContext::Instance() {
	static MetalContext context;
	return context;
}

MetalContext::MetalContext() = default;

MetalContext::~MetalContext() {
	Shutdown();
}

bool MetalContext::Initialize() {
	std::lock_guard lock(m_mutex);
	if (m_initialized) {
		return true;
	}

	@autoreleasepool {
		m_device = MTLCreateSystemDefaultDevice();
		if (!m_device) {
			LOGF_COLOR(Log::Color::BrightRed, "Metal: Failed to create default Metal device!\n");
			return false;
		}

        // Allow Metal to schedule independent compiler work on more CPU cores.
        // Opt-in for A/B tests; synchronous requests still need a prewarm queue
        // to benefit from concurrent compilation of independent shaders.
        if (@available(macOS 13.3, *)) {
            if (const char* parallel = std::getenv("KYTY_METAL_PARALLEL_COMPILE");
                parallel && std::string_view(parallel) == "1") {
                const auto before = m_device.maximumConcurrentCompilationTaskCount;
                m_device.shouldMaximizeConcurrentCompilation = YES;
                std::fprintf(stderr, "[MetalCompile] concurrency %lu -> %lu\n",
                    (unsigned long)before, (unsigned long)m_device.maximumConcurrentCompilationTaskCount);
            }
        }
		m_command_queue = [m_device newCommandQueue];
        if (!m_inflight_budget) {
            unsigned inflight=InflightBudget::MaxLimit;
            if(const char* value=std::getenv("KYTY_MAX_INFLIGHT_CBS")) {
                char* end=nullptr;
                const long requested=std::strtol(value,&end,10);
                if(end!=value && !*end && requested>0 && requested<=InflightBudget::MaxLimit)
                    inflight=static_cast<unsigned>(requested);
            }
            m_inflight_budget=std::make_shared<InflightBudget>(inflight);
            std::fprintf(stderr,"[MetalInflight] initial_limit=%u max=%u\n",inflight,InflightBudget::MaxLimit);
        }
		if (!m_command_queue) {
			LOGF_COLOR(Log::Color::BrightRed, "Metal: Failed to create command queue!\n");
			m_device = nil;
			return false;
		}

		QueryCapabilities();
		m_initialized = true;
		if (const char* archive = std::getenv("KYTY_METAL_BINARY_ARCHIVE"); archive && std::string_view(archive) == "1") {
			MetalBinaryCache::Instance().Initialize(m_device);
		}

		LOGF_COLOR(Log::Color::BrightGreen,
		           "Metal backend initialized: %s (Apple10: %s, Metal 4: %s, UMA: %s)\n",
		           m_capabilities.device_name.c_str(),
		           m_capabilities.supports_family_apple10 ? "Yes" : "No",
		           m_capabilities.supports_metal4 ? "Yes" : "No",
		           m_capabilities.has_unified_memory ? "Yes" : "No");
	}

	return true;
}

void MetalContext::Shutdown() {
	std::lock_guard lock(m_mutex);
	if (!m_initialized) {
		return;
	}

	WaitUntilIdle();
	EndCurrentEncoder();
	MetalBinaryCache::Instance().Shutdown();

	@autoreleasepool {
		m_current_command_buffer = nil;
		m_command_queue          = nil;
		m_device                 = nil;
	}

	m_initialized = false;
	LOGF("Metal backend shut down.\n");
}

void MetalContext::QueryCapabilities() {
	if (!m_device) {
		return;
	}

	m_capabilities.device_name = [m_device.name UTF8String] ? [m_device.name UTF8String] : "Unknown Metal Device";
	m_capabilities.has_unified_memory = [m_device hasUnifiedMemory];

	if (@available(macOS 13.0, *)) {
		m_capabilities.supports_metal3 = [m_device supportsFamily:MTLGPUFamilyMetal3];
	} else {
		m_capabilities.supports_metal3 = false;
	}

#if defined(MTLLanguageVersion4_0)
	m_capabilities.supports_metal4 = true;
#endif

	if (@available(macOS 11.0, *)) {
		m_capabilities.supports_family_apple7 = [m_device supportsFamily:MTLGPUFamilyApple7];
	}
	if (@available(macOS 12.0, *)) {
		m_capabilities.supports_family_apple8 = [m_device supportsFamily:MTLGPUFamilyApple8];
	}
	if (@available(macOS 14.0, *)) {
		m_capabilities.supports_family_apple9 = [m_device supportsFamily:MTLGPUFamilyApple9];
	}
	m_capabilities.supports_family_apple10 = [m_device supportsFamily:MTLGPUFamilyApple10];

	m_capabilities.supports_barycentrics = [m_device supportsShaderBarycentricCoordinates];
	m_capabilities.supports_argument_buffers_tier2 =
	    (m_device.argumentBuffersSupport == MTLArgumentBuffersTier2);
	m_capabilities.max_threads_per_threadgroup =
	    static_cast<uint32_t>(m_device.maxThreadsPerThreadgroup.width *
	                          m_device.maxThreadsPerThreadgroup.height *
	                          m_device.maxThreadsPerThreadgroup.depth);

	if (@available(macOS 12.0, *)) {
		m_capabilities.max_buffer_length_mb =
		    static_cast<uint32_t>(m_device.maxBufferLength / (1024 * 1024));
	} else {
		m_capabilities.max_buffer_length_mb = 256;
	}
}

static uint64_t GpuWatchdogCommitted(const std::string& ops);
static void     GpuWatchdogCompleted(uint64_t id);

// All commits on the renderer queue (including presentation/readback) go
// through this lock. Serial assignment and actual commit must be ordered
// together. Completion handlers never acquire the submission lock.
static std::mutex s_prefix_submit_mutex;
static auto s_queue_prefix=std::make_shared<QueueCompletionPrefix>();
static std::atomic<uint64_t> s_prefix_elided{0};
static bool LabelBlitEnabled() {
    static const bool enabled=[] {
        const char* v=std::getenv("KYTY_METAL_LABEL_BLIT");
        return PrefixCompletionEnabled() && v && v[0]=='1';
    }();
    return enabled;
}
static id<MTLEvent> s_label_prefix_event=nil;
static std::atomic<uint64_t> s_label_blit_count{0},s_label_blit_batches{0};

static void CommitQueueBuffer(id<MTLCommandBuffer> cb,
                              const std::shared_ptr<CompletionTimeline>& timeline={},uint64_t tick=0,
                              id<MTLBuffer> label_source=nil,uint64_t label_offset=0,
                              std::span<const LabelBlitCopy> labels={},
                              const std::shared_ptr<GuestQueueWake>& label_wake={},
                              QueueCompletionPrefix::Action publication={}) {
    EXIT_IF(publication && (!timeline || !PrefixCompletionEnabled()));
    if(!PrefixCompletionEnabled()) {[cb commit];return;}
    std::lock_guard lock(s_prefix_submit_mutex);
    auto prefix=s_queue_prefix;
    const uint64_t serial=prefix->Submit();
    if(timeline)prefix->AttachLatest(timeline,tick,std::move(publication));
    if(LabelBlitEnabled()) {
        if(!s_label_prefix_event)s_label_prefix_event=[cb.device newEvent];
        EXIT_IF(!EncodeLabelBlitTail(cb,s_label_prefix_event,serial,label_source,label_offset,labels));
        if(!labels.empty()) {
            const auto n=s_label_blit_count.fetch_add(labels.size())+labels.size();
            const auto batches=++s_label_blit_batches;
            if(batches<=8 || batches%2000==0)
                std::fprintf(stderr,"[MetalLabelBlit] batches=%llu labels=%llu last=%zu serial=%llu\n",
                   (unsigned long long)batches,(unsigned long long)n,labels.size(),(unsigned long long)serial);
        }
    } else EXIT_IF(!labels.empty());
    const auto wake=label_wake;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> buffer){
        const bool ok=buffer.status==MTLCommandBufferStatusCompleted;
        prefix->Finish(serial,ok);
        if(!ok) {
            std::fprintf(stderr,"[MetalPrefix] failed submission=%llu status=%ld: %s\n",
                (unsigned long long)serial,(long)buffer.status,
                buffer.error?buffer.error.localizedDescription.UTF8String:"unknown");
            std::fflush(stderr);_exit(3);
        }
        // A hint only, never a replacement for WAIT_REG_MEM's actual load.
        if(wake)wake->PublishLabel();
    }];
    [cb commit];
}
static void AttachQueuePrefix(const std::shared_ptr<CompletionTimeline>& timeline,uint64_t tick,
                              QueueCompletionPrefix::Action publication={}) {
    std::lock_guard lock(s_prefix_submit_mutex);
    s_queue_prefix->AttachLatest(timeline,tick,std::move(publication));
    const auto skipped=++s_prefix_elided;
    if(skipped%10000u==0)std::fprintf(stderr,"[MetalPrefix] elided=%llu actual=%llu completed=%llu\n",
        (unsigned long long)skipped,(unsigned long long)s_queue_prefix->Submitted(),
        (unsigned long long)s_queue_prefix->Completed());
}


// Poll only while acquiring a real renderer command buffer, not on every
// logical PM4 tick or encoder bind. A control file enables same-scene A/B.
static void RefreshInflightBudget(const std::shared_ptr<InflightBudget>& budget) {
    static const char* control=std::getenv("KYTY_METAL_INFLIGHT_CONTROL");
    static const bool report=control || std::getenv("KYTY_METAL_INFLIGHT_STATS");
    if(!report || !budget)return;
    using Clock=std::chrono::steady_clock;
    static auto poll=Clock::time_point{},next_report=Clock::time_point{};
    static unsigned previous=0;
    const auto now=Clock::now();
    if(control && now>=poll) {
        poll=now+std::chrono::milliseconds(500);
        if(FILE* f=std::fopen(control,"r")) {
            unsigned requested=0;char extra=0;
            if(std::fscanf(f,"%u %c",&requested,&extra)==1 &&
               requested!=previous && budget->SetLimit(requested)) {
                previous=requested;
                std::fprintf(stderr,"[MetalInflight] control_limit=%u\n",requested);
            }
            std::fclose(f);
        }
    }
    if(now>=next_report) {
        next_report=now+std::chrono::seconds(3);
        const auto s=budget->TakeStats();
        std::fprintf(stderr,"[MetalInflight] limit=%u live=%u peak=%u acquire=%llu blocked=%llu wait_ms=%.3f\n",
            s.limit,s.live,s.peak,(unsigned long long)s.acquisitions,(unsigned long long)s.blocked,s.wait_ns/1.0e6);
    }
}

id<MTLCommandBuffer> MetalContext::GetCurrentCommandBuffer() {
	std::lock_guard lock(m_mutex);
	// KYTY_SYNC_ENCODERS=1 (diagnostic): every encoder gets a command buffer of its own that finishes before the next one is
	// recorded. A frame that is right only with this flag points at a missing dependency between encoders (guest memory is reached
	// through raw GPU addresses and through buffer-backed texture views of the same pages, which Metal's tracking cannot relate).
	static const bool s_sync_encoders = KYTY_ENV("KYTY_SYNC_ENCODERS") != nullptr;
	if (s_sync_encoders && m_current_command_buffer && m_command_buffer_handed_out && !m_active_render_encoder && !m_active_compute_encoder) {
		auto budget = m_inflight_budget;
		const uint64_t wd_id = GpuWatchdogCommitted("sync-encoders: " + ((KYTY_ENV("KYTY_MTL_GPU_TIME") != nullptr || KYTY_ENV("KYTY_MTL_WATCHDOG_OPS") != nullptr) ? KytyTakeCbOps() : std::string()));
		[m_current_command_buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
			GpuWatchdogCompleted(wd_id);
			if (budget) budget->Release();
		}];
		PassTimerOnCommit(m_current_command_buffer);
		CommitQueueBuffer(m_current_command_buffer);
		[m_current_command_buffer waitUntilCompleted];
		m_current_command_buffer = nil;
	}
	if (!m_current_command_buffer) {
		m_command_buffer_handed_out = false;
		if (!m_command_queue) {
			return nil;
		}
		// Backpressure: never let the number of submitted-but-unfinished command
		// buffers reach IOGPU's internal limit, where -commandBuffer blocks forever.
		if(m_inflight_budget) {
            RefreshInflightBudget(m_inflight_budget);
            m_inflight_budget->Acquire();
        }
		// KYTY_MTL_FAULT_INFO=1: ask Metal for per-encoder execution status when a command buffer fails.
		if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
			MTLCommandBufferDescriptor* cbd = [[MTLCommandBufferDescriptor alloc] init];
			cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
			m_current_command_buffer = [m_command_queue commandBufferWithDescriptor:cbd];
		} else {
			m_current_command_buffer = [m_command_queue commandBuffer];
		}
		if (!m_current_command_buffer && m_inflight_budget) {
            m_inflight_budget->Release();
        }
	}
	m_command_buffer_handed_out = true;
	return m_current_command_buffer;
}

void MetalContext::SetActiveRenderEncoder(id<MTLRenderCommandEncoder> encoder) noexcept {
	if (m_active_render_encoder == encoder) {
		return;
	}
	if (m_active_render_encoder && encoder != nil) {
		OrderEnd(m_active_render_encoder); [m_active_render_encoder endEncoding];
	}
	if (m_active_compute_encoder && encoder != nil) {
		OrderEnd(m_active_compute_encoder); [m_active_compute_encoder endEncoding];
		m_active_compute_encoder = nil;
	}
	m_active_render_encoder = encoder;
	if (encoder != nil) ++m_encoder_serial;
}

void MetalContext::SetActiveComputeEncoder(id<MTLComputeCommandEncoder> encoder) noexcept {
	if (m_active_compute_encoder == encoder) {
		return;
	}
	if (m_active_compute_encoder && encoder != nil) {
		OrderEnd(m_active_compute_encoder); [m_active_compute_encoder endEncoding];
	}
	if (m_active_render_encoder && encoder != nil) {
		OrderEnd(m_active_render_encoder); [m_active_render_encoder endEncoding];
		m_active_render_encoder = nil;
	}
	m_active_compute_encoder = encoder;
	if (encoder != nil) ++m_encoder_serial;
}

void MetalContext::EndCurrentEncoder() {
	if (m_active_render_encoder) {
		OrderEnd(m_active_render_encoder); [m_active_render_encoder endEncoding];
		m_active_render_encoder = nil;
	}
	if (m_active_compute_encoder) {
		OrderEnd(m_active_compute_encoder); [m_active_compute_encoder endEncoding];
		m_active_compute_encoder = nil;
	}
	if (!m_pending_fills.empty()) {
		std::vector<PendingBlitFill> fills;
		fills.swap(m_pending_fills);
		if (m_current_command_buffer) {
			id<MTLBlitCommandEncoder> blit = [m_current_command_buffer blitCommandEncoder];
				OrderBegin(blit);
			for (const auto& f: fills) {
				[blit fillBuffer:f.buffer range:NSMakeRange(static_cast<NSUInteger>(f.offset), static_cast<NSUInteger>(f.length)) value:f.value];
			}
			OrderEnd(blit);
				[blit endEncoding];
		}
	}
}

void MetalContext::QueueBlitFill(id buffer, uint64_t offset, uint64_t length, uint8_t value) {
	if (buffer == nil || length == 0) return;
	for (const auto& f: m_pending_fills) {
		if (f.buffer == buffer && f.offset == offset && f.length == length && f.value == value) return;
	}
	m_pending_fills.push_back({buffer, offset, length, value});
}

bool MetalContext::QueueEopLabelBlit(id buffer,uint64_t offset,uint64_t physical,
                                     uint64_t value,uint32_t size,
                                     const std::shared_ptr<CompletionTimeline>& timeline,uint64_t tick,
                                     const std::shared_ptr<GuestQueueWake>& wake) {
    std::lock_guard lock(m_mutex);
    if(!LabelBlitEnabled() || !m_current_command_buffer || !buffer || !timeline ||
       (size!=4 && size!=8) || (offset&(size-1u)) || (physical&(size-1u)) ||
       m_pending_eop_labels.size()>=256)return false;
    if(!m_pending_eop_labels.empty() &&
       (m_eop_label_timeline!=timeline || m_eop_label_tick!=tick))return false;
    // A repeated/partially overlapping label falls back to the original
    // ordered CPU callback. It must not race a later blit of the same bytes.
    for(const auto& e:m_pending_eop_labels)
        if(physical<e.physical+e.size && e.physical<physical+size)return false;
    m_eop_label_timeline=timeline;m_eop_label_tick=tick;
    if(wake)m_eop_label_wake=wake;
    m_pending_eop_labels.push_back({buffer,offset,physical,value,size});
    return true;
}

static std::atomic<uint64_t> s_cb_committed {0};
static std::atomic<uint64_t> s_cb_completed {0};

// GPU watchdog: a command buffer that does not finish for KYTY_GPU_WATCHDOG_S seconds (default 20, 0 = off) means a runaway kernel. macOS
// then starves WindowServer and, after 120 s, panics the whole machine (observed 2026-10-26), so the emulator exits first.
static std::mutex                       s_wd_mutex;
struct WatchdogEntry {
	std::chrono::steady_clock::time_point when;
	std::string                           ops; // what the command buffer holds (KYTY_MTL_GPU_TIME=1) and which path committed it
};
// Keyed by commit order; a buffer is removed by its own completion (not "the oldest one"), so every path that commits and waits can register.
static std::map<uint64_t, WatchdogEntry> s_wd_inflight;
static uint64_t                          s_wd_next = 1;
static uint64_t GpuWatchdogCommitted(const std::string& ops) {
	static const double limit = [] {
		const char* v = std::getenv("KYTY_GPU_WATCHDOG_S");
		return v != nullptr ? std::atof(v) : 20.0;
	}();
	uint64_t id = 0;
	{
		std::lock_guard<std::mutex> lock(s_wd_mutex);
		id = s_wd_next++;
		s_wd_inflight[id] = {std::chrono::steady_clock::now(), ops};
	}
	static const bool started = [&] {
		if (limit <= 0.0) return false;
		std::thread([] {
			for (;;) {
				std::this_thread::sleep_for(std::chrono::milliseconds(250));
				// Compute-indirect arguments the total-groups guard had to zero (garbage counts where a producer's should be).
				const std::string guard_line = Libs::Graphics::Metal::KytyPollIndirectGuard();
				if (!guard_line.empty()) std::fprintf(stderr, "%s\n", guard_line.c_str());
				double      age = 0.0;
				std::string ops;
				{
					std::lock_guard<std::mutex> lock(s_wd_mutex);
					if (!s_wd_inflight.empty()) {
						age = std::chrono::duration<double>(std::chrono::steady_clock::now() - s_wd_inflight.begin()->second.when).count();
						if (age > limit) ops = s_wd_inflight.begin()->second.ops;
					}
				}
				if (age > limit) {
					std::fprintf(stderr, "[GpuWatchdog] a command buffer has been running for %.0f s (limit %.0f s): exiting before the system watchdog fires\n", age, limit);
					if (!ops.empty()) std::fprintf(stderr, "[GpuWatchdog] ops of the stuck command buffer: %s\n", ops.c_str());
					// The shared argument buffers still hold what the GPU wrote last: for a hung indirect op, its own arguments.
					std::fprintf(stderr, "[GpuWatchdog] indirect snapshots: %s\n", Libs::Graphics::Metal::KytyDescribeIndirectArguments().c_str());
					std::fflush(stderr);
					_exit(3);
				}
			}
		}).detach();
		return true;
	}();
	(void)started;
	return id;
}
static void GpuWatchdogCompleted(uint64_t id) {
	std::lock_guard<std::mutex> lock(s_wd_mutex);
	s_wd_inflight.erase(id);
}

// A command buffer some path commits and waits on itself (a helper copy, a readback, a dump): registered with the watchdog so a hang in it is
// named too. Call before commit. `what` says which path.
void KytyCommitTrackedCommandBuffer(id commandBuffer, const char* what) {
	if (commandBuffer == nil) return;
	const uint64_t id_ = GpuWatchdogCommitted(std::string(what));
	[(id<MTLCommandBuffer>)commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) { GpuWatchdogCompleted(id_); }];
    CommitQueueBuffer((id<MTLCommandBuffer>)commandBuffer);
}

void MetalContext::CommitCommandBuffer(bool wait, std::shared_ptr<CompletionTimeline> timeline, uint64_t tick,
                                       QueueCompletionPrefix::Action publication) {
    EXIT_IF(publication && (!timeline || !PrefixCompletionEnabled()));
    // If an earlier path committed the encoder already, submit an empty
    // marker on the SAME renderer queue rather than pretending it completed.
    // Acquire through the ordinary in-flight budget/watchdog path.
    const bool coalesce=PrefixCompletionEnabled()&&!wait;
    if(timeline && !coalesce && GetCurrentCommandBuffer()==nil) {
        timeline->Fail(tick);
        EXIT("Metal timeline could not acquire command buffer\n");
    }
    std::unique_lock lock(m_mutex);
    const bool take_labels=timeline && !m_pending_eop_labels.empty() &&
        m_eop_label_timeline==timeline;
    if(take_labels)EXIT_IF(tick!=m_eop_label_tick);
    if(coalesce && !m_current_command_buffer && (!m_pending_fills.empty() || take_labels)) {
        lock.unlock();
        if(GetCurrentCommandBuffer()==nil)EXIT("Metal pending fills lost their command buffer\n");
        lock.lock();
    }
	EndCurrentEncoder();
    if(coalesce && timeline && !m_current_command_buffer) {
        AttachQueuePrefix(timeline,tick,std::move(publication));
        return;
    }
	if (m_current_command_buffer) {
		auto budget = m_inflight_budget;
		std::string cb_ops;
        if (KYTY_ENV("KYTY_MTL_GPU_TIME") != nullptr || KYTY_ENV("KYTY_MTL_WATCHDOG_OPS") != nullptr) {
            cb_ops=KytyTakeCbOps();
            if(KYTY_ENV("KYTY_MTL_GPU_TIME")!=nullptr)
                m_current_command_buffer.label=[NSString stringWithUTF8String:cb_ops.c_str()];
        }
		const uint64_t wd_id = GpuWatchdogCommitted(cb_ops.empty() ? std::string("commit") : cb_ops);
        if(timeline && !PrefixCompletionEnabled()) {
            [m_current_command_buffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
                if(buffer.status==MTLCommandBufferStatusCompleted) {
                    timeline->Complete(tick);
                } else {
                    timeline->Fail(tick);
                    // Do not publish guest completion after failed GPU work.
                    std::fprintf(stderr,"[MetalTimeline] failed tick=%llu status=%ld\n",(unsigned long long)tick,(long)buffer.status);
                    std::fflush(stderr);
                    _exit(3);
                }
            }];
            if(tick%2000==0) std::fprintf(stderr,"[MetalTimeline] submitted=%llu completed=%llu\n",
                (unsigned long long)tick,(unsigned long long)timeline->Completed());
        }
		if (budget) {
			[m_current_command_buffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
				// KYTY_GPU_BUSY=1: share of wall time the GPU spent executing our command buffers, every ~3 s (is the frame GPU-bound?).
				// Overlapping buffers are merged: only the part after the latest end seen so far counts.
				static const bool s_busy = KYTY_ENV("KYTY_GPU_BUSY") != nullptr;
				if (s_busy && buffer.GPUEndTime > buffer.GPUStartTime) {
					static std::mutex s_busy_mutex;
					static double     s_window = 0.0, s_sum = 0.0, s_last_end = 0.0;
					std::lock_guard<std::mutex> busy_lock(s_busy_mutex);
					const double start = std::max(buffer.GPUStartTime, s_last_end);
					if (buffer.GPUEndTime > start) s_sum += buffer.GPUEndTime - start;
					s_last_end = std::max(s_last_end, buffer.GPUEndTime);
					if (s_window == 0.0) s_window = buffer.GPUStartTime;
					if (buffer.GPUEndTime - s_window >= 3.0) {
						std::fprintf(stderr, "[GpuBusy] %.0f%% of %.1f s\n", 100.0 * s_sum / (buffer.GPUEndTime - s_window), buffer.GPUEndTime - s_window);
						s_window = buffer.GPUEndTime;
						s_sum    = 0.0;
					}
				}
				if (KYTY_ENV("KYTY_MTL_GPU_TIME") != nullptr && buffer.GPUEndTime > buffer.GPUStartTime &&
				    buffer.GPUEndTime - buffer.GPUStartTime > 0.02) {
					std::fprintf(stderr, "[GpuTime] command buffer %.1f ms ops: %s\n", (buffer.GPUEndTime - buffer.GPUStartTime) * 1000.0, buffer.label ? [buffer.label UTF8String] : "");
				}
				if (buffer.status == MTLCommandBufferStatusError) {
					static std::atomic<uint32_t> s_gpu_errors {0};
					const uint32_t count = s_gpu_errors.fetch_add(1);
					if (count < 10) {
						std::fprintf(stderr, "[Metal] command buffer error (%u): %s\n", count,
						             buffer.error ? [[buffer.error localizedDescription] UTF8String]
						                          : "unknown");
						// With KYTY_MTL_GPU_TIME=1 the label lists the ops of the buffer: the first error names the hung shader.
						if (count == 0 && buffer.label != nil && buffer.label.length != 0) {
							std::fprintf(stderr, "[Metal] ops of the failed command buffer: %.6000s\n", [buffer.label UTF8String]);
						}
					}
					// KYTY_MTL_FAULT_INFO=1: report which encoder faulted and its last signpost.
					if (count < 10 && buffer.error && KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
						NSArray* infos = buffer.error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
						for (id<MTLCommandBufferEncoderInfo> info in infos) {
							NSString* signposts = [[info debugSignposts] componentsJoinedByString:@" | "];
							std::fprintf(stderr, "[FaultInfo] encoder=%s state=%ld signposts=%s\n",
							             [[info label] UTF8String], (long)[info errorState],
							             [signposts UTF8String]);
						}
					}
				}
				GpuWatchdogCompleted(wd_id);
				s_cb_completed.fetch_add(1, std::memory_order_relaxed);
				budget->Release();
			}];
		}
		s_cb_committed.fetch_add(1, std::memory_order_relaxed);
		PassTimerOnCommit(m_current_command_buffer);
        if(take_labels) {
            // One immutable staging slice and one encoder for the whole
            // batch. Dynamic ring rollover retains older backing in CBs.
            auto staging=MetalBufferManager::Instance().AllocateDynamic(m_pending_eop_labels.size()*8,8);
            EXIT_IF(!staging.IsValid() || !staging.cpu_addr);
            std::vector<LabelBlitCopy> copies;copies.reserve(m_pending_eop_labels.size());
            for(size_t i=0;i<m_pending_eop_labels.size();++i) {
                const auto& e=m_pending_eop_labels[i];
                std::memcpy(static_cast<uint8_t*>(staging.cpu_addr)+8*i,&e.value,8);
                copies.push_back({e.buffer,e.offset,e.size});
            }
            CommitQueueBuffer(m_current_command_buffer,timeline,tick,staging.buffer,staging.offset,
                              copies,m_eop_label_wake,std::move(publication));
            m_pending_eop_labels.clear();m_eop_label_timeline.reset();m_eop_label_wake.reset();m_eop_label_tick=0;
        } else CommitQueueBuffer(m_current_command_buffer,timeline,tick,nil,0,{}, {},std::move(publication));
		if (wait) {
			[m_current_command_buffer waitUntilCompleted];
            if(PrefixCompletionEnabled()&&!s_queue_prefix->WaitIdle())EXIT("Metal queue completion failed\n");
		}
		m_current_command_buffer = nil;
	}
}

bool MetalContext::HasOpenWork() {
    std::lock_guard lock(m_mutex);
    return m_current_command_buffer!=nil || !m_pending_fills.empty() || !m_pending_eop_labels.empty() ||
           m_active_render_encoder!=nil || m_active_compute_encoder!=nil;
}

void MetalContext::WaitUntilIdle() {
	EndCurrentEncoder();
	if (m_current_command_buffer) {
		auto budget = m_inflight_budget;
		// The CPU waits here for everything recorded since the last commit (the CP's BufferWait): the watchdog must see this buffer too.
		const uint64_t wd_id = GpuWatchdogCommitted("WaitUntilIdle: " + ((KYTY_ENV("KYTY_MTL_GPU_TIME") != nullptr || KYTY_ENV("KYTY_MTL_WATCHDOG_OPS") != nullptr) ? KytyTakeCbOps() : std::string()));
		[m_current_command_buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
			GpuWatchdogCompleted(wd_id);
			if (budget) budget->Release();
		}];
		PassTimerOnCommit(m_current_command_buffer);
		CommitQueueBuffer(m_current_command_buffer);
		[m_current_command_buffer waitUntilCompleted];
		m_current_command_buffer = nil;
	}
    if(PrefixCompletionEnabled()&&!s_queue_prefix->WaitIdle())EXIT("Metal queue completion failed\n");
}

// KYTY_MEM_LOG=1: process footprint and Metal allocation every ~3 s (finds unbounded growth).
static void MemoryLogTick(uint64_t frame) {
	static const bool on = KYTY_ENV("KYTY_MEM_LOG") != nullptr;
	if (!on) return;
	static std::atomic<uint64_t> s_last_ns {0};
	const uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	uint64_t last = s_last_ns.load();
	if (now - last < 3000000000ull || !s_last_ns.compare_exchange_strong(last, now)) return;
	task_vm_info_data_t info {};
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
	double footprint_mb = 0;
	if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
		footprint_mb = static_cast<double>(info.phys_footprint) / (1024.0 * 1024.0);
	}
	id<MTLDevice> dev = MetalContext::Instance().GetDevice();
	const double alloc_mb = dev ? static_cast<double>([dev currentAllocatedSize]) / (1024.0 * 1024.0) : 0.0;
	std::fprintf(stderr, "[Mem] flip=%llu footprint=%.0f MB metal_alloc=%.0f MB%s\n", (unsigned long long)frame, footprint_mb, alloc_mb, Libs::Graphics::Metal::MetalCacheReport().c_str());
}

static std::atomic<bool> s_capture_requested {false};
static std::mutex s_capture_msg_mutex;
static std::string s_capture_msg;
static std::chrono::steady_clock::time_point s_capture_msg_until {};

static void SetCaptureMessage(const std::string& text, double seconds) {
	std::lock_guard<std::mutex> lock(s_capture_msg_mutex);
	s_capture_msg = text;
	s_capture_msg_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int64_t>(seconds * 1000.0));
}

void RequestGpuCapture() {
	s_capture_requested.store(true);
	SetCaptureMessage("CAPTURE REQUESTED (F9)", 10.0);
}

std::string GpuCaptureTitleSuffix() {
	std::lock_guard<std::mutex> lock(s_capture_msg_mutex);
	if (s_capture_msg.empty()) return {};
	if (std::chrono::steady_clock::now() > s_capture_msg_until) {
		s_capture_msg.clear();
		return {};
	}
	return "  *** " + s_capture_msg + " ***";
}

void GpuCaptureTick(uint64_t frame) {
	MemoryLogTick(frame);
	// KYTY_LOG_INFLIGHT=1: how far the GPU runs behind the encoder (committed - completed command buffers) at each presented frame.
	{
		static const bool s_on = KYTY_ENV("KYTY_LOG_INFLIGHT") != nullptr;
		static uint64_t s_max = 0, s_sum = 0, s_n = 0;
		if (s_on) {
			const uint64_t lag = s_cb_committed.load(std::memory_order_relaxed) - s_cb_completed.load(std::memory_order_relaxed);
			s_max = std::max(s_max, lag);
			s_sum += lag;
			++s_n;
			if (frame % 120 == 0) {
				std::fprintf(stderr, "[Inflight] flip=%llu committed=%llu completed=%llu lag_now=%llu lag_avg=%.1f lag_max=%llu\n",
				             static_cast<unsigned long long>(frame), static_cast<unsigned long long>(s_cb_committed.load()),
				             static_cast<unsigned long long>(s_cb_completed.load()), static_cast<unsigned long long>(lag),
				             s_n != 0 ? static_cast<double>(s_sum) / static_cast<double>(s_n) : 0.0, static_cast<unsigned long long>(s_max));
				s_max = 0; s_sum = 0; s_n = 0;
			}
		}
	}
	// A comma-separated list still records separate one-frame documents, never a
	// continuous capture spanning the gaps. A single number keeps the old behavior.
	static std::vector<uint64_t> s_targets = [] {
		std::vector<uint64_t> targets;
		const char* v = KYTY_ENV("KYTY_GPU_CAPTURE");
		if (v == nullptr || *v == '-') return targets;
		while (*v) {
			char* end = nullptr;
			const uint64_t target = std::strtoull(v, &end, 10);
			if (end == v) break;
			if (target > 0) targets.push_back(target);
			v = end;
			while (*v == ',' || *v == ' ') ++v;
		}
		std::sort(targets.begin(), targets.end());
		targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
		return targets;
	}();
	static size_t s_next = 0;
	static bool s_running = false;
	// KYTY_GPU_CAPTURE_TRIGGER=<path>: while the game runs, creating that file captures the next presented frame (the file is removed).
	// Needs MTL_CAPTURE_ENABLED=1 at launch; lets a tester play a match and have a frame recorded on request.
	static const char* s_trigger_path = KYTY_ENV("KYTY_GPU_CAPTURE_TRIGGER");
	const bool hotkey_request = !s_running && s_capture_requested.exchange(false);
	if (hotkey_request || (s_trigger_path != nullptr && !s_running && access(s_trigger_path, F_OK) == 0)) {
		if (!hotkey_request) unlink(s_trigger_path);
		const uint64_t target = frame + 2;
		s_targets.push_back(target);
		std::fprintf(stderr, "[GpuCapture] trigger file seen at flip %llu: capturing frame %llu\n",
		             static_cast<unsigned long long>(frame), static_cast<unsigned long long>(target));
	}
	if (s_next >= s_targets.size()) return;
	MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
	if (s_running) {
		if (frame < s_targets[s_next]) return;
		(void)MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().CommitCommandBuffer(true);
		[mgr stopCapture];
		SetCaptureMessage("SAVED frame" + std::to_string(s_targets[s_next]) + ".gputrace", 30.0);
		std::fprintf(stderr, "[GpuCapture] stopped at flip %llu (window = frame %llu)\n",
		             static_cast<unsigned long long>(frame),
		             static_cast<unsigned long long>(s_targets[s_next]));
		s_running = false;
		++s_next;
	}
	while (s_next < s_targets.size() && s_targets[s_next] <= frame) {
		std::fprintf(stderr, "[GpuCapture] missed frame %llu at flip %llu\n",
		             static_cast<unsigned long long>(s_targets[s_next]),
		             static_cast<unsigned long long>(frame));
		++s_next;
	}
	if (s_next >= s_targets.size()) return;
	const uint64_t target = s_targets[s_next];
	// Guest frame N's draws run between the flip N-1 and flip N ticks, so the window opens at
	// flip N-1 and closes at flip N (after committing the pending command buffers).
	if (frame == target - 1) {
		// The renderer holds its encoding lock around this tick. Drain commands
		// recorded before the requested frame, so they cannot enter this capture.
		(void)MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().CommitCommandBuffer(true);
		const char* dir_env = KYTY_ENV("KYTY_GPU_CAPTURE_DIR");
		NSString* dir = dir_env != nullptr ? [NSString stringWithUTF8String:dir_env]
		                                   : @"/Users/tx/Developer/fex-spike/runs";
		[[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
		NSString* path = [NSString stringWithFormat:@"%@/frame%llu.gputrace", dir,
		                  static_cast<unsigned long long>(target)];
		MTLCaptureDescriptor* desc = [[MTLCaptureDescriptor alloc] init];
		desc.captureObject = MetalContext::Instance().GetDevice();
		desc.destination = MTLCaptureDestinationGPUTraceDocument;
		desc.outputURL = [NSURL fileURLWithPath:path];
		NSError* err = nil;
		if ([mgr startCaptureWithDescriptor:desc error:&err]) {
			SetCaptureMessage("RECORDING frame " + std::to_string(target) + " - the game pauses while the trace is written", 600.0);
			s_running = true;
			std::fprintf(stderr, "[GpuCapture] started frame %llu -> %s\n",
			             static_cast<unsigned long long>(target), [path UTF8String]);
		} else {
			SetCaptureMessage("CAPTURE FAILED", 20.0);
			std::fprintf(stderr, "[GpuCapture] start failed: %s\n",
			             err ? [[err localizedDescription] UTF8String] : "unknown");
			++s_next;
		}
	}
}

// KYTY_VK_GPU_CAPTURE=<flip>: Metal device capture of the MoltenVK (Vulkan) build around one flip.
// Captures the default device (the same GPU MoltenVK submits to) from flip N to N+1, written to
// KYTY_GPU_CAPTURE_DIR/vk_f<N>.gputrace. Requires MTL_CAPTURE_ENABLED=1 at launch.
void VkGpuCaptureTick(uint64_t frame) {
	static const long long s_target = [] {
		const char* v = KYTY_ENV("KYTY_VK_GPU_CAPTURE");
		return v != nullptr ? std::atoll(v) : -1LL;
	}();
	static bool s_running = false;
	if (s_target < 0) return;
	MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
	if (!s_running && static_cast<long long>(frame) == s_target) {
		const char* dir_env = KYTY_ENV("KYTY_GPU_CAPTURE_DIR");
		NSString* dir = dir_env != nullptr ? [NSString stringWithUTF8String:dir_env]
		                                   : @"/Users/tx/Developer/fex-spike/runs/compare";
		[[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
		NSString* path = [NSString stringWithFormat:@"%@/vk_f%lld.gputrace", dir, s_target];
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		MTLCaptureDescriptor* desc = [[MTLCaptureDescriptor alloc] init];
		desc.captureObject = device;
		desc.destination = MTLCaptureDestinationGPUTraceDocument;
		desc.outputURL = [NSURL fileURLWithPath:path];
		NSError* err = nil;
		if ([mgr startCaptureWithDescriptor:desc error:&err]) {
			s_running = true;
			std::fprintf(stderr, "[VkGpuCapture] started flip %lld -> %s\n", s_target, [path UTF8String]);
		} else {
			std::fprintf(stderr, "[VkGpuCapture] start failed: %s\n",
			             err ? [[err localizedDescription] UTF8String] : "unknown");
		}
	} else if (s_running && static_cast<long long>(frame) == s_target + 1) {
		[mgr stopCapture];
		s_running = false;
		std::fprintf(stderr, "[VkGpuCapture] stopped at flip %llu\n", static_cast<unsigned long long>(frame));
	}
}

} // namespace Libs::Graphics::Metal
