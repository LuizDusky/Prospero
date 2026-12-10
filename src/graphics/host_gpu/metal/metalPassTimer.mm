#include "graphics/host_gpu/metal/metalPassTimer.h"

#include "graphics/host_gpu/metal/metalContext.h"
#include "graphics/presentation/traceWindow.h"
#include <cstring>

#include <mach/mach_time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Metal {
namespace {

constexpr NSUInteger kSamplesPerBuffer = 4096; // two per pass

struct PassSlot {
	std::string label;
	uint32_t    items = 0;
    bool render=false;
    bool mixed=false;
};

// Samples of one command buffer: a pooled counter sample buffer and the labels of its passes (slot i = samples 2i, 2i+1).
struct CbSamples {
	id<MTLCounterSampleBuffer> buffer = nil;
	std::vector<PassSlot>      slots;
};

struct Stats {
	uint64_t ticks = 0;
	uint64_t passes = 0;
	uint64_t items = 0;
    uint64_t peak_ticks=0;
    uint32_t peak_items=0;
};

std::mutex                                      g_mutex;
std::vector<id<MTLCounterSampleBuffer>>         g_pool;      // free sample buffers
size_t                                          g_created = 0;
id<MTLCommandBuffer>                            g_cmd = nil; // command buffer the open samples belong to
std::unique_ptr<CbSamples>                      g_open;
std::unordered_map<std::string, Stats>          g_stats;
uint64_t                                        g_total_ticks = 0;
std::chrono::steady_clock::time_point           g_last_report {};
double                                          g_ns_per_tick = 0.0;
// False when the current encoder could not allocate a counter slot.
bool g_active_slot=false;

id<MTLCounterSet> TimestampSet(id<MTLDevice> device) {
	for (id<MTLCounterSet> set in device.counterSets) {
		if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) return set;
	}
	return nil;
}

// GPU ticks to nanoseconds from two (CPU, GPU) timestamp pairs taken some time apart.
void CalibrateLocked(id<MTLDevice> device) {
	static MTLTimestamp s_cpu0 = 0, s_gpu0 = 0;
	static auto s_wall0 = std::chrono::steady_clock::now();
	MTLTimestamp cpu = 0, gpu = 0;
	[device sampleTimestamps:&cpu gpuTimestamp:&gpu];
	const auto wall = std::chrono::steady_clock::now();
	if (s_cpu0 == 0) {
		s_cpu0 = cpu;
		s_gpu0 = gpu;
		s_wall0 = wall;
		return;
	}
	if (gpu <= s_gpu0 || cpu <= s_cpu0) return;
	mach_timebase_info_data_t tb {};
	mach_timebase_info(&tb);
	// Metal on Apple Silicon reports CPU timestamps in nanoseconds, not
	// mach_absolute_time ticks. Detect the unit against steady clock so
	// other driver implementations can still report raw Mach ticks.
	const double cpu_delta = static_cast<double>(cpu - s_cpu0);
	const double mach_ns = cpu_delta * tb.numer / tb.denom;
	const double wall_ns = std::chrono::duration<double, std::nano>(wall - s_wall0).count();
	const double cpu_ns = std::abs(cpu_delta - wall_ns) <= std::abs(mach_ns - wall_ns) ? cpu_delta : mach_ns;
	g_ns_per_tick = cpu_ns / static_cast<double>(gpu - s_gpu0);
}

// The open sample set for `cmd` (a different command buffer drops the old set: it was committed elsewhere).
CbSamples* OpenLocked(id<MTLCommandBuffer> cmd) {
	if (g_cmd != cmd) {
		if (g_open && g_open->buffer != nil) g_pool.push_back(g_open->buffer);
		g_open.reset();
		g_cmd = cmd;
	}
	if (!g_open) {
		id<MTLCounterSampleBuffer> buffer = nil;
		if (!g_pool.empty()) {
			buffer = g_pool.back();
			g_pool.pop_back();
		} else if (g_created < 64) {
			id<MTLDevice> device = MetalContext::Instance().GetDevice();
			id<MTLCounterSet> set = TimestampSet(device);
			if (set == nil || ![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return nullptr;
			MTLCounterSampleBufferDescriptor* d = [[MTLCounterSampleBufferDescriptor alloc] init];
			d.counterSet = set;
			d.storageMode = MTLStorageModeShared;
			d.sampleCount = kSamplesPerBuffer;
			NSError* error = nil;
			buffer = [device newCounterSampleBufferWithDescriptor:d error:&error];
			if (buffer == nil) return nullptr;
			++g_created;
		}
		if (buffer == nil) return nullptr;
		g_open = std::make_unique<CbSamples>();
		g_open->buffer = buffer;
	}
	if (g_open->slots.size() * 2 + 2 > kSamplesPerBuffer) return nullptr;
	return g_open.get();
}

void ReportLocked() {
	const auto now = std::chrono::steady_clock::now();
	if (now - g_last_report < std::chrono::seconds(3) || g_total_ticks == 0) return;
	g_last_report = now;
	CalibrateLocked(MetalContext::Instance().GetDevice());
	std::vector<std::pair<std::string, Stats>> rows(g_stats.begin(), g_stats.end());
	std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
	uint64_t passes = 0;
	for (const auto& [l, s]: rows) passes += s.passes;
	std::fprintf(stderr, "[GpuPass] %.1f ms GPU in %llu passes (%zu kinds) since last report; top:\n",
	             g_ns_per_tick > 0.0 ? g_total_ticks * g_ns_per_tick / 1e6 : 0.0, static_cast<unsigned long long>(passes), rows.size());
	Stats render {};
	for (const auto& [label, stats]: rows) {
		if (label == "render" || label.starts_with("R ")) {
			render.ticks += stats.ticks;
			render.passes += stats.passes;
			render.items += stats.items;
		}
	}
	if (g_ns_per_tick > 0) {
		std::fprintf(stderr, "[GpuRender] ms=%.3f passes=%llu encoded_items=%llu\n",
		             render.ticks * g_ns_per_tick / 1e6, (unsigned long long)render.passes,
		             (unsigned long long)render.items);
	}
	for (size_t i = 0; i < rows.size() && i < 15; ++i) {
		const auto& [label, s] = rows[i];
		std::fprintf(stderr, "[GpuPass]   %5.1f%% %8.2f ms  passes=%-5llu items=%-6llu %s\n", 100.0 * s.ticks / g_total_ticks,
		             g_ns_per_tick > 0.0 ? s.ticks * g_ns_per_tick / 1e6 : 0.0, static_cast<unsigned long long>(s.passes),
		             static_cast<unsigned long long>(s.items), label.c_str());
	}
    // Report the worst individual completed passes, not just cumulative
    // cost. Mixed draws must never be attributed to the first shader.
    if(g_ns_per_tick>0.0) {
        std::sort(rows.begin(),rows.end(),[](const auto& a,const auto& b){return a.second.peak_ticks>b.second.peak_ticks;});
        for(size_t i=0;i<rows.size() && i<8;++i){
            const auto& [label,stat]=rows[i];const double ms=stat.peak_ticks*g_ns_per_tick/1e6;
            if(ms<1.0)break;
            std::fprintf(stderr,"[GpuPassPeak] ms=%.3f items=%u %s\n",ms,stat.peak_items,label.c_str());
        }
    }
    if(std::getenv("KYTY_GPU_PASS_TARGET")) {
        for(const auto& [label,stat]:rows)if(label.starts_with("R target=") && stat.items && g_ns_per_tick>0.0) {
            std::fprintf(stderr,"[GpuTargetPass] ms=%.3f peak_ms=%.3f passes=%llu items=%llu %s\n",
                stat.ticks*g_ns_per_tick/1e6,stat.peak_ticks*g_ns_per_tick/1e6,
                (unsigned long long)stat.passes,(unsigned long long)stat.items,label.c_str());
        }
    }
	g_stats.clear();
	g_total_ticks = 0;
}

} // namespace

bool PassTimerEnabled() {
	static const bool s_on = std::getenv("KYTY_GPU_PASS_TIME") != nullptr;
    static const uint64_t from=[] {const char* v=std::getenv("KYTY_GPU_PASS_TIME_FROM");return v?std::strtoull(v,nullptr,10):0ull;}();
	static const uint64_t to=[] {const char* v=std::getenv("KYTY_GPU_PASS_TIME_TO");return v?std::strtoull(v,nullptr,10):UINT64_MAX;}();
    const auto flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
    if(!s_on || flip<from || flip>to)return false;
    static const char* path=std::getenv("KYTY_GPU_PASS_TIME_CONTROL");
    if(!path)return true;
    static thread_local uint64_t checked=UINT64_MAX;
    static thread_local bool enabled=false;
    if(checked!=flip){
        checked=flip;enabled=false;
        if(FILE* f=std::fopen(path,"r")){
            unsigned n=0;char extra=0;
            enabled=std::fscanf(f,"%u %c",&n,&extra)==1 && n==1;
            std::fclose(f);
        }
    }
    return enabled;
}

void PassTimerAttachRender(id<MTLCommandBuffer> cmd, MTLRenderPassDescriptor* desc) {
	if (!PassTimerEnabled() || cmd == nil || desc == nil) return;
	std::lock_guard lock(g_mutex);
    g_active_slot=false;
	CbSamples* s = OpenLocked(cmd);
	if (s == nullptr) return;
	const NSUInteger i = s->slots.size() * 2;
	MTLRenderPassSampleBufferAttachmentDescriptor* a = desc.sampleBufferAttachments[0];
	a.sampleBuffer = s->buffer;
    static const bool fragment_only=[] {const char* v=std::getenv("KYTY_GPU_PASS_FRAGMENT_ONLY");return v&&v[0]=='1';}();
    a.startOfVertexSampleIndex = fragment_only?MTLCounterDontSample:i;
    a.endOfVertexSampleIndex = MTLCounterDontSample;
    a.startOfFragmentSampleIndex = fragment_only?i:MTLCounterDontSample;
    a.endOfFragmentSampleIndex = i + 1;
	s->slots.push_back({"render", 0, true, false});
    g_active_slot=true;
}

MTLComputePassDescriptor* PassTimerComputeDescriptor(id<MTLCommandBuffer> cmd) {
	if (!PassTimerEnabled() || cmd == nil) return nil;
	std::lock_guard lock(g_mutex);
    g_active_slot=false;
	CbSamples* s = OpenLocked(cmd);
	if (s == nullptr) return nil;
	const NSUInteger i = s->slots.size() * 2;
	MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
	d.sampleBufferAttachments[0].sampleBuffer = s->buffer;
	d.sampleBufferAttachments[0].startOfEncoderSampleIndex = i;
	d.sampleBufferAttachments[0].endOfEncoderSampleIndex = i + 1;
	s->slots.push_back({"compute", 0, false, false});
    g_active_slot=true;
	return d;
}

std::string g_current;

void PassTimerNote(const char* label) {
	if (!PassTimerEnabled() || label == nullptr) return;
	std::lock_guard lock(g_mutex);
	g_current = label;
}

void PassTimerItem() {
	if (!PassTimerEnabled()) return;
	std::lock_guard lock(g_mutex);
	if (!g_active_slot || !g_open || g_open->slots.empty()) return;
	auto& slot = g_open->slots.back();
    const auto label=(slot.render?"R ":"C ")+(g_current.empty()?std::string("unidentified"):g_current);
    if(slot.items++==0)slot.label=label;
    else if(!slot.mixed && slot.label!=label){slot.mixed=true;slot.label=slot.render?"R mixed":"C mixed";}
}

void PassTimerOnCommit(id<MTLCommandBuffer> cmd) {
    static const bool on=std::getenv("KYTY_GPU_PASS_TIME")!=nullptr;
	if (!on || cmd == nil) return;
	std::shared_ptr<CbSamples> samples;
	{
		std::lock_guard lock(g_mutex);
		if (g_cmd != cmd || !g_open) return;
		samples = std::shared_ptr<CbSamples>(g_open.release());
		g_cmd = nil;
        g_active_slot=false;
	}
	if (samples->slots.empty()) {
		std::lock_guard lock(g_mutex);
		g_pool.push_back(samples->buffer);
		return;
	}
	[cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
		NSData* data = completed.status==MTLCommandBufferStatusCompleted?[samples->buffer resolveCounterRange:NSMakeRange(0, samples->slots.size() * 2)]:nil;
		std::lock_guard lock(g_mutex);
		if (data != nil && data.length >= samples->slots.size() * 2 * sizeof(MTLCounterResultTimestamp)) {
			const auto* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
			for (size_t k = 0; k < samples->slots.size(); ++k) {
				const uint64_t a = ts[2 * k].timestamp, b = ts[2 * k + 1].timestamp;
				if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b <= a) continue;
				auto& st = g_stats[samples->slots[k].label];
				st.ticks += b - a;
				st.passes += 1;
				st.items += samples->slots[k].items;
                if(b-a>st.peak_ticks){st.peak_ticks=b-a;st.peak_items=samples->slots[k].items;}
				g_total_ticks += b - a;
			}
		}
		g_pool.push_back(samples->buffer);
		ReportLocked();
	}];
}

} // namespace Libs::Graphics::Metal
