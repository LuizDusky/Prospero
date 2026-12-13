#include "graphics/host_gpu/metal/metalPassTimer.h"
#include "graphics/host_gpu/metal/metalLightListProbe.h"
#include "graphics/host_gpu/metal/metalTypedArrayView.h"
#include "graphics/host_gpu/metal/metalAtmosWriterProbe.h"
#include "graphics/host_gpu/metal/metalVolumeBinding.h"
#include "graphics/host_gpu/metal/metalEnv.h"
#include "graphics/host_gpu/metal/metalRenderer.h"
#include "graphics/host_gpu/metal/metalShaderAbi.h"
#include "graphics/host_gpu/metal/metalShaderCache.h"
#include "graphics/presentation/traceWindow.h"
#include "graphics/host_gpu/metal/metalBuffer.h"
#include "graphics/host_gpu/metal/metalIndirect.h"
#include "graphics/host_gpu/metal/metalOrder.h"
#include "graphics/host_gpu/metal/metalPreparedRender.h"
#include "graphics/host_gpu/metal/metalLabelBlit.h"
#include "graphics/host_gpu/metal/metalPresenter.h"
#include "graphics/host_gpu/metal/metalSampler.h"
#include "graphics/host_gpu/metal/metalTiling.h"
#include "graphics/host_gpu/metal/metalCubeRt.h"
#include "graphics/host_gpu/metal/metalCubeSnapshot.h"
#include "graphics/host_gpu/metal/metalLegacyDetile.h"
#include "graphics/host_gpu/metal/metalAddressSpace.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/guest_gpu/command_processor/pm4WriteCandidates.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/renderDraw.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/backend/msl/MslEmitter.h"
#include "graphics/host_gpu/metal/metalQuadTessellation.h"
#include "graphics/host_gpu/metal/metalQuadScratchPool.h"
#include "common/logging/log.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <unistd.h>
#include <deque>
#include <map>
#include <tuple>
#include <cstring>
#include <chrono>
#include <mutex>
#include <optional>
#import <objc/runtime.h>
#include <unordered_set>
#include <set>
#include <vector>

namespace Libs::Graphics::Metal {
void KytyFaultOpSet(const char* label);  // metalDraw.mm: per-op label for GPU fault attribution
// Residency usage for a texture must match its creation usage: requesting Write on a texture that was not
// created with ShaderWrite is rejected by Metal validation ("flags ... do not match shader usage").
// A guest format with no Metal equivalent used to be silently replaced by RGBA8/BGRA8, which shows up as wrong colours far from
// the cause. Every such substitution is now reported once per (site, format); KYTY_FALLBACK_FATAL=1 aborts instead.
static void NoteFallback(const char* site, uint32_t guest_format, uint32_t a = 0, uint32_t b = 0) {
	static std::mutex s_mutex;
	static std::set<std::tuple<const char*, uint32_t, uint32_t, uint32_t>> s_seen;
	std::lock_guard<std::mutex> lock(s_mutex);
	if (s_seen.insert({site, guest_format, a, b}).second) {
		std::fprintf(stderr, "[Fallback] %s: key=%u extra=%u/%u (default substituted; KYTY_FALLBACK_FATAL=1 aborts)\n", site, guest_format, a, b);
		if (KYTY_ENV("KYTY_FALLBACK_FATAL") != nullptr) std::abort();
	}
}


// KYTY_MEM_LOG: bytes of every texture / buffer this file allocates, per source line (top lines go to the memory log).
static std::mutex s_newres_mutex;
static std::map<int, std::pair<uint64_t, uint64_t>> s_newres_by_line; // line -> (count, bytes)
static void NoteNewResource(int line, uint64_t bytes) {
	static const bool s_on = KYTY_ENV("KYTY_MEM_LOG") != nullptr;
	if (!s_on) return;
	std::lock_guard<std::mutex> lock(s_newres_mutex);
	auto& e = s_newres_by_line[line];
	++e.first;
	e.second += bytes;
}
static id<MTLTexture> KytyNewTexture(id<MTLDevice> dev, MTLTextureDescriptor* d, int line) {
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	if (t != nil) NoteNewResource(line, static_cast<uint64_t>(t.allocatedSize));
	return t;
}
static id<MTLBuffer> KytyNewBuffer(id<MTLDevice> dev, NSUInteger length, MTLResourceOptions opts, int line) {
	id<MTLBuffer> b = [dev newBufferWithLength:length options:opts];
	if (b != nil) NoteNewResource(line, static_cast<uint64_t>(length));
	return b;
}

static MTLResourceUsage ResidencyUsage(id<MTLResource> r) {
	// conformsToProtocol is a slow Objective-C runtime query (about a fifth of the command thread when asked for every resource of every
	// draw), and the class of a resource settles the answer: there are only a few resource classes, so remember it per class.
	static thread_local std::unordered_map<Class, bool> s_is_texture_by_class;
	Class cls = object_getClass(r);
	auto  hit = s_is_texture_by_class.find(cls);
	if (hit == s_is_texture_by_class.end()) hit = s_is_texture_by_class.emplace(cls, [r conformsToProtocol:@protocol(MTLTexture)] ? true : false).first;
	if (hit->second) {
		id<MTLTexture> t = (id<MTLTexture>)r;
		return (t.usage & MTLTextureUsageShaderWrite) != 0 ? (MTLResourceUsageRead | MTLResourceUsageWrite)
		                                                    : MTLResourceUsageRead;
	}
	return MTLResourceUsageRead | MTLResourceUsageWrite;
}

static id<MTLSamplerState> StageSampler(const ShaderStageRuntime& stage, uint32_t resource) {
	if (!stage.program || !stage.resources || resource >= stage.program->info.samplers.size()) return nil;
	const auto& info = stage.program->info.samplers[resource];
	if (info.snapshot_index >= stage.resources->samplers.size()) return nil;
	const auto& descriptor = stage.resources->samplers[info.snapshot_index];
	if (descriptor.dword_count < 4) return nil;
	ShaderSamplerResource sampler {};
	std::copy_n(descriptor.dwords.begin(), 4, sampler.fields);
	if (info.force_point_filtering) sampler.SetPointFiltering();
	return GetSampler(MetalContext::Instance().GetDevice(), sampler);
}
static void FillSamplerComparisons(const ShaderStageRuntime& stage, uint32_t* functions) {
	using namespace ShaderRecompiler::Msl;
	std::fill_n(functions, SamplerCount, static_cast<uint32_t>(MTLCompareFunctionLessEqual));
	static const bool legacy_compare = std::getenv("KYTY_LEGACY_DEPTH_COMPARE") != nullptr;
	if (legacy_compare || !stage.program || !stage.resources) return;
	const auto& samplers = stage.program->info.samplers;
	for (size_t i = 0; i < std::min<size_t>(SamplerCount, samplers.size()); ++i) {
		const auto index = samplers[i].snapshot_index;
		if (!samplers[i].depth_compare || index >= stage.resources->samplers.size()) continue;
		const auto& words = stage.resources->samplers[index];
		if (words.dword_count < 4) continue;
		ShaderSamplerResource descriptor {};
		std::copy_n(words.dwords.begin(), 4, descriptor.fields);
		functions[i] = descriptor.DepthCompareFunc();
	}
}
// Size in bytes the V# declares (num_records, times stride for strided buffers). RDNA returns 0 for any access
// past it, so this - not the largest extent the shader statically uses - is the bound the shader must honour.
template <typename Dwords>
static uint32_t VsharpBytes(const Dwords& dwords) {
	const uint32_t stride = (dwords[1] >> 16) & 0x3fffu;
	const uint64_t bytes = static_cast<uint64_t>(dwords[2]) * std::max<uint32_t>(stride, 1u);
	return static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX));
}
// Constant data lives in guest memory that the CPU recycles (per-frame rings) while this renderer's GPU work is
// still queued, so a draw/dispatch could read values written for a later frame (observed: a loop count turned
// into a float, hanging the GPU). Small read-only buffers are copied into the dynamic ring at encode time.
// Only the CPU-written constant arena is snapshotted: GPU-produced buffers (counters in the 0x8241.. region) must be
// read live, because their producer has not run yet when the consumer is encoded.
static MetalBufferAllocation SnapshotBytes(const MetalBufferAllocation& src, uint64_t vaddr, size_t bytes,
                                           bool cpu_staging = false) {
	const size_t limit = cpu_staging ? 512u * 1024u : 16384u;
	if (vaddr < 0x8190000000ull || vaddr >= 0x81a0000000ull || bytes == 0 || bytes > limit ||
	    bytes > 0x81a0000000ull - vaddr) {
		return src;
	}
	auto dyn = MetalBufferManager::Instance().SnapshotReadOnly(src, bytes);
	return dyn.IsValid() ? dyn : src;
}

static bool SnapshotGt7LightingConstants(uint64_t guest_hash, size_t slot, size_t size,
                                         const ShaderRecompiler::IR::BufferResource& resource) {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_SNAPSHOT_GT7_LIGHT_CONSTANTS");
		return value == nullptr || std::strcmp(value, "0") != 0;
	}();
	// GT7's lighting pass receives 92 dwords of scalar constants in a recycled
	// guest upload ring. A queued read of dword 72 can see the next upload's data.
	return enabled && guest_hash == 0x638927c13ebca246ull && slot == 0 && size == 92 * sizeof(uint32_t) &&
	       resource.read && !resource.written && !resource.atomic;
}

// Sample the range-copy kernel's output in GPU order. CPU reads of the live matrix pool at
// encode time are not evidence of what the later vertex shader consumes. This probe copies
// selected output rows immediately after the dispatch, then checks them only on completion.
static void ProbeSkinUpload(const std::array<MetalBufferAllocation, 64>& buffers) {
	static const bool enabled = KYTY_ENV("KYTY_PROBE_SKIN_UPLOAD") != nullptr;
	if (!enabled) return;
	const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load();
	static uint64_t last_flip = UINT64_MAX;
	if (flip < 1500 || (last_flip != UINT64_MAX && flip < last_flip + 100)) return;
	last_flip = flip;
	const auto& ranges = buffers[0];
	const auto& source = buffers[1];
	const auto& dest = buffers[2];
	if (!ranges.IsValid() || !source.IsValid() || !dest.IsValid() || ranges.cpu_addr == nullptr || source.cpu_addr == nullptr) return;
	struct Sample { uint32_t dest_row, source_row; std::array<uint32_t, 4> expected; };
	std::vector<Sample> samples;
	for (size_t r = 0; r < std::min<uint64_t>(ranges.size / 16, 16); ++r) {
		uint32_t range[4];
		std::memcpy(range, static_cast<const uint8_t*>(ranges.cpu_addr) + r * 16, 16);
		const uint64_t count = range[0], dst_row = range[1], src_row = range[2];
		if (count == 0 || src_row + count > source.size / 16 || dst_row + count > dest.size / 16) continue;
		for (uint64_t row: {uint64_t{0}, count / 2, count - 1}) {
			Sample sample {static_cast<uint32_t>(dst_row + row), static_cast<uint32_t>(src_row + row), {}};
			std::memcpy(sample.expected.data(), static_cast<const uint8_t*>(source.cpu_addr) + (src_row + row) * 16, 16);
			samples.push_back(sample);
		}
	}
	if (samples.empty()) return;
	auto& context = MetalContext::Instance();
	id<MTLBuffer> output = KytyNewBuffer(context.GetDevice(), samples.size() * 16, MTLResourceStorageModeShared, __LINE__);
	if (output == nil) return;
	context.EndCurrentEncoder();
	id<MTLCommandBuffer> command = context.GetCurrentCommandBuffer();
	id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
	if (blit == nil) return;
	for (size_t i = 0; i < samples.size(); ++i) {
		[blit copyFromBuffer:dest.buffer sourceOffset:dest.offset + uint64_t{samples[i].dest_row} * 16
		           toBuffer:output destinationOffset:i * 16 size:16];
	}
	[blit endEncoding];
	MetalContext::Instance().RequireHostCompletionForLabelTail();
	[command addCompletedHandler:^(id<MTLCommandBuffer> completed) {
		if (completed.status == MTLCommandBufferStatusError) {
			std::fprintf(stderr, "[SkinProbe] flip=%llu GPU error; samples invalid\n", (unsigned long long)flip);
			return;
		}
		const auto* actual = static_cast<const uint32_t*>(output.contents);
		size_t mismatches = 0, first = 0;
		for (size_t i = 0; i < samples.size(); ++i) {
			if (std::memcmp(actual + i * 4, samples[i].expected.data(), 16) != 0) {
				if (mismatches++ == 0) first = i;
			}
		}
		std::fprintf(stderr, "[SkinProbe] flip=%llu rows=%zu mismatches=%zu\n", (unsigned long long)flip, samples.size(), mismatches);
		if (mismatches != 0) {
			const auto& s = samples[first];
			const uint32_t* a = actual + first * 4;
			std::fprintf(stderr, "[SkinProbe] dst_row=%u src_row=%u expected=%08x,%08x,%08x,%08x actual=%08x,%08x,%08x,%08x\n",
			             s.dest_row, s.source_row, s.expected[0], s.expected[1], s.expected[2], s.expected[3], a[0], a[1], a[2], a[3]);
		}
	}];
}
// Set by DrawAuto for a single-rectangle RECTLIST draw; read when the vertex sizes table is built (sizes[63] == 1
// tells the vertex shader wrapper to synthesise the fourth corner).
static bool s_draw_is_rect_list = false;
static bool s_draw_is_indirect_rect_list = false;
static uint32_t s_rect_idx[3] = {0, 0, 0};  // source vertex ids of an indexed rect list (sizes[59..61])
static bool s_rect_indexed = false;
// Zero-filled stand-in for an image slot whose guest descriptor is empty (a null V# reads as zeros on RDNA). The
// texture type must match the shader's declaration, so it is keyed by dimension, cube, numeric class and storage.
static id<MTLTexture> NullImageFor(const ShaderRecompiler::IR::ImageResource& img, bool storage,
                                    bool unit_cube = false) {
	using Dim = ShaderRecompiler::Decoder::ImageDimension;
	static std::unordered_map<uint32_t, id<MTLTexture>> s_cache;
	const uint32_t key = (static_cast<uint32_t>(img.dimension) << 8) | (img.cube ? 0x80u : 0u) |
	                     (static_cast<uint32_t>(img.numeric_class) << 1) | (storage ? 1u : 0u) |
	                     (unit_cube ? 0x10000u : 0u);
	if (const auto it = s_cache.find(key); it != s_cache.end()) {
		return it->second;
	}
	MTLTextureType type = MTLTextureType2D;
	switch (img.dimension) {
		case Dim::Dim1D: type = MTLTextureType1D; break;
		case Dim::Dim1DArray: type = MTLTextureType1DArray; break;
		case Dim::Dim2D: type = img.cube ? MTLTextureType2DArray : MTLTextureType2D; break;
		case Dim::Dim3D: type = MTLTextureType3D; break;
		case Dim::Dim2DArray: type = MTLTextureType2DArray; break;
		default: s_cache[key] = nil; return nil;  // multisampled: no stand-in
	}
	MTLPixelFormat fmt = MTLPixelFormatRGBA8Unorm;
	if (img.numeric_class == Prospero::TextureNumericClass::Uint) fmt = MTLPixelFormatRGBA32Uint;
	if (img.numeric_class == Prospero::TextureNumericClass::Sint) fmt = MTLPixelFormatRGBA32Sint;
	MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
	td.textureType = type;
	td.pixelFormat = fmt;
	td.width = unit_cube ? 1u : 4u;
	td.height = (type == MTLTextureType1D || type == MTLTextureType1DArray) ? 1u : td.width;
	td.depth = type == MTLTextureType3D ? 4 : 1;
	td.arrayLength = img.cube ? 6u : 1u;
	td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	if (storage) td.usage |= MTLTextureUsageShaderWrite;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> tex = KytyNewTexture(MetalContext::Instance().GetDevice(), td, __LINE__);
	if (tex != nil) {
		// A new Metal texture has undefined contents. Initialize every slice,
		// including the six array slices sampled by the cube lowering.
		const std::array<uint8_t, 4 * 4 * 4 * 16> zero {};
		const NSUInteger row_bytes = td.width * BytesPerPixel(fmt);
		const NSUInteger image_bytes = row_bytes * td.height;
		const MTLRegion region = MTLRegionMake3D(0, 0, 0, td.width, td.height, td.depth);
		for (NSUInteger slice = 0; slice < td.arrayLength; ++slice) {
			[tex replaceRegion:region mipmapLevel:0 slice:slice withBytes:zero.data()
			       bytesPerRow:row_bytes bytesPerImage:image_bytes];
		}
	}
	s_cache[key] = tex;
	return tex;
}

// ---- Colour-metadata clears (DCC / CMASK fast clear) ----
// The game clears many render targets by filling their DCC/CMASK metadata with a clear code (a recognised "uniform fill" compute kernel);
// the pixels are never written, the hardware reads cleared blocks as the clear colour. The Vulkan backend turns such a fill into an image
// clear (TextureCache::TryConsumeColorMetaUniformFill / DecodeColorClear). Metal executes the fill as plain byte writes, so the pixel
// memory kept stale data (a previous frame at another resolution => sheared garbage). Here a fill over a known target's metadata range
// queues a clear colour that the target's next render pass applies as its load action. KYTY_NO_META_CLEAR=1 disables it.
namespace {
struct MetaClearRt {
	uint64_t       rt_addr = 0;
	uint32_t       clear_word0 = 0, clear_word1 = 0;
	MTLPixelFormat format = MTLPixelFormatInvalid;
	bool           cmask = false;
};
std::mutex s_meta_mutex;
std::unordered_map<uint64_t, MetaClearRt> s_meta_by_base;          // metadata base address -> target
std::unordered_map<uint64_t, std::array<float, 4>> s_pending_meta_clear;  // target address -> clear colour

float DecodeSmallFloat(uint32_t v, uint32_t exp_bits_unused, uint32_t mant_bits) {
	(void)exp_bits_unused;
	const uint32_t e = (v >> mant_bits) & 0x1fu;
	const uint32_t m = v & ((1u << mant_bits) - 1u);
	const float scale = static_cast<float>(1u << mant_bits);
	if (e == 0u) return (static_cast<float>(m) / scale) * std::ldexp(1.0f, -14);
	if (e == 31u) return 65504.0f;
	return (1.0f + static_cast<float>(m) / scale) * std::ldexp(1.0f, static_cast<int>(e) - 15);
}

float HalfToFloat(uint32_t h) {
	const uint16_t bits = static_cast<uint16_t>(h);
	__fp16 half;
	std::memcpy(&half, &bits, sizeof(half));
	return static_cast<float>(half);
}

// CB_COLOR_CLEAR_WORD0/1 -> colour, per target format. Only formats the packing is known for.
bool DecodeRegisterClear(MTLPixelFormat fmt, uint32_t w0, uint32_t w1, std::array<float, 4>& out) {
	if (w0 == 0 && w1 == 0) {
		out = {0.f, 0.f, 0.f, 0.f};
		return true;
	}
	const auto byte = [](uint32_t w, uint32_t i) { return static_cast<float>((w >> (8u * i)) & 0xffu) / 255.0f; };
	switch (fmt) {
		case MTLPixelFormatR8Unorm: out = {byte(w0, 0), 0.f, 0.f, 1.f}; return true;
		case MTLPixelFormatRG8Unorm: out = {byte(w0, 0), byte(w0, 1), 0.f, 1.f}; return true;
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatRGBA8Unorm_sRGB: out = {byte(w0, 0), byte(w0, 1), byte(w0, 2), byte(w0, 3)}; return true;
		case MTLPixelFormatBGRA8Unorm:
		case MTLPixelFormatBGRA8Unorm_sRGB: out = {byte(w0, 2), byte(w0, 1), byte(w0, 0), byte(w0, 3)}; return true;
		case MTLPixelFormatRGB10A2Unorm:
			out = {static_cast<float>(w0 & 0x3ffu) / 1023.f, static_cast<float>((w0 >> 10) & 0x3ffu) / 1023.f,
			       static_cast<float>((w0 >> 20) & 0x3ffu) / 1023.f, static_cast<float>(w0 >> 30) / 3.f};
			return true;
		case MTLPixelFormatRG11B10Float:
			out = {DecodeSmallFloat(w0 & 0x7ffu, 5, 6), DecodeSmallFloat((w0 >> 11) & 0x7ffu, 5, 6),
			       DecodeSmallFloat((w0 >> 22) & 0x3ffu, 5, 5), 1.f};
			return true;
		case MTLPixelFormatRG16Float: out = {HalfToFloat(w0 & 0xffffu), HalfToFloat(w0 >> 16), 0.f, 1.f}; return true;
		case MTLPixelFormatRGBA16Float:
			out = {HalfToFloat(w0 & 0xffffu), HalfToFloat(w0 >> 16), HalfToFloat(w1 & 0xffffu), HalfToFloat(w1 >> 16)};
			return true;
		default: return false;
	}
}

// Clear code -> colour (the Vulkan DecodeColorClear): DCC 0x20 = clear register, 0x00/0x40/0x80/0xc0 = constants; CMASK 0 = register.
bool DecodeMetaClearCode(const MetaClearRt& rt, uint32_t code, std::array<float, 4>& out) {
	if (rt.cmask ? code == 0u : code == 0x20u) {
		return DecodeRegisterClear(rt.format, rt.clear_word0, rt.clear_word1, out);
	}
	if (rt.cmask) return false;
	switch (code) {
		case 0x00: out = {0.f, 0.f, 0.f, 0.f}; return true;
		case 0x40: out = {0.f, 0.f, 0.f, 1.f}; return true;
		case 0x80: out = {1.f, 1.f, 1.f, 0.f}; return true;
		case 0xc0: out = {1.f, 1.f, 1.f, 1.f}; return true;
		default: return false;
	}
}

bool MetaClearEnabled() {
	static const bool s_on = KYTY_ENV("KYTY_NO_META_CLEAR") == nullptr;
	return s_on;
}
} // namespace

static void RegisterMetaClearRt(uint64_t rt_addr, uint64_t dcc_addr, uint64_t cmask_addr, bool dcc_enabled, bool cmask_fast_clear,
                                uint32_t w0, uint32_t w1, MTLPixelFormat fmt) {
	if (!MetaClearEnabled() || rt_addr == 0) return;
	std::lock_guard<std::mutex> lock(s_meta_mutex);
	if (dcc_enabled && dcc_addr != 0) s_meta_by_base[dcc_addr] = {rt_addr, w0, w1, fmt, false};
	if (cmask_fast_clear && cmask_addr != 0) s_meta_by_base[cmask_addr] = {rt_addr, w0, w1, fmt, true};
}

// A recognised uniform fill of [addr, addr+size) with `value` (one word per element): if it covers a known target's metadata, queue the
// clear. Called when the dispatch is encoded; the fill itself still runs on the GPU.
static void NoteUniformMetadataFill(uint64_t addr, uint64_t size, uint32_t value) {
	if (!MetaClearEnabled() || addr == 0 || size == 0) return;
	const uint32_t code = value & 0xffu;
	if (value != code * 0x01010101u) return;
	std::lock_guard<std::mutex> lock(s_meta_mutex);
	for (const auto& [base, rt] : s_meta_by_base) {
		if (base < addr || base >= addr + size) continue;
		std::array<float, 4> color {};
		const bool ok = DecodeMetaClearCode(rt, code, color);
		static std::atomic<uint32_t> s_log {0};
		if (s_log.fetch_add(1) < 40) {
			std::fprintf(stderr, "[MetaClear] flip=%llu fill addr=0x%llx size=%llu code=0x%02x -> rt=0x%llx %s fmt=%lu color=(%g,%g,%g,%g) %s\n",
			             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)),
			             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(size), code,
			             static_cast<unsigned long long>(rt.rt_addr), rt.cmask ? "cmask" : "dcc", static_cast<unsigned long>(rt.format),
			             color[0], color[1], color[2], color[3], ok ? "queued" : "unsupported");
		}
		if (ok) s_pending_meta_clear[rt.rt_addr] = color;
	}
}

static bool TakePendingMetaClear(uint64_t rt_addr, float out[4]) {
	if (!MetaClearEnabled()) return false;
	std::lock_guard<std::mutex> lock(s_meta_mutex);
	const auto it = s_pending_meta_clear.find(rt_addr);
	if (it == s_pending_meta_clear.end()) return false;
	for (int i = 0; i < 4; ++i) out[i] = it->second[static_cast<size_t>(i)];
	s_pending_meta_clear.erase(it);
	return true;
}

// ---- Depth-metadata clears (HTILE fast clear) ----
// The game never clears depth with a DEPTH_CLEAR_ENABLE draw: it fills the depth target's HTILE metadata with a compute kernel and the
// hardware then reads cleared tiles as DB_DEPTH_CLEAR. The Vulkan backend treats a compute dispatch that only writes a registered HTILE
// range as that clear (RenderExecutor::TryConsumeComputeMetaClear -> TextureCache::ClearMeta) and reloads the depth clear value at the
// target's next pass. Metal never saw it, so depth survived from frame to frame (reversed-Z GEQUAL tests against last frame's depth).
// KYTY_NO_HTILE_CLEAR=1 disables it.
namespace {
std::unordered_map<uint64_t, uint64_t> s_htile_by_base;   // HTILE base address -> depth surface (z read) address
std::unordered_set<uint64_t> s_pending_depth_clear;       // depth surface addresses cleared through their HTILE since their last pass

bool HtileClearEnabled() {
	static const bool s_on = KYTY_ENV("KYTY_NO_HTILE_CLEAR") == nullptr;
	return s_on;
}
} // namespace

static void RegisterHtile(uint64_t htile_addr, uint64_t z_addr) {
	if (!HtileClearEnabled() || htile_addr == 0 || z_addr == 0) return;
	std::lock_guard<std::mutex> lock(s_meta_mutex);
	s_htile_by_base[htile_addr] = z_addr;
}

// A compute dispatch that writes (and does not read) a buffer at a registered HTILE base clears that depth target.
static void NoteHtileWrite(uint64_t base) {
	if (!HtileClearEnabled() || base == 0) return;
	std::lock_guard<std::mutex> lock(s_meta_mutex);
	const auto it = s_htile_by_base.find(base);
	if (it == s_htile_by_base.end()) return;
	s_pending_depth_clear.insert(it->second);
	static std::atomic<uint32_t> s_log {0};
	if (s_log.fetch_add(1) < 40) {
		std::fprintf(stderr, "[MetaClear] flip=%llu htile write base=0x%llx -> depth=0x%llx queued\n",
		             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(base), static_cast<unsigned long long>(it->second));
	}
}

static bool TakePendingDepthClear(uint64_t z_addr) {
	if (!HtileClearEnabled()) return false;
	std::lock_guard<std::mutex> lock(s_meta_mutex);
	return s_pending_depth_clear.erase(z_addr) != 0;
}

// RT metadata (CMASK) written by the hardware CB: the game clears it with a compute fill, then a compute pass turns
// non-zero bytes into per-tile visibility bits that the composite consults. Metal never writes the metadata, so a
// draw into a CMASK-tracked target marks its tiles touched with a blit fill, in GPU order (after the game's clear).
// KYTY_LOG_CMASK=1 (diagnostic): the CMASK fill below writes a guessed number of bytes of guest memory. Print every distinct fill and
// warn when the range reaches the base of another render target or CMASK the game used (a fill overwriting somebody else's memory is
// a "false GPU write"). Never ask the guest memory manager from here: its lock can be held by a guest thread that waits for this one.
static void LogCmaskFill(uint64_t addr, size_t bytes, uint64_t rt_addr, uint32_t w, uint32_t h) {
	static std::mutex                        s_mutex;
	static std::set<std::pair<uint64_t, size_t>> s_seen;
	static std::set<uint64_t>                s_bases;   // render target and CMASK bases seen so far
	std::lock_guard<std::mutex> lock(s_mutex);
	s_bases.insert(rt_addr);
	if (!s_seen.insert({addr, bytes}).second) return;
	std::string overlaps;
	for (const uint64_t base: s_bases) {
		if (base > addr && base < addr + bytes) {
			char text[48];
			std::snprintf(text, sizeof(text), " 0x%llx", static_cast<unsigned long long>(base));
			overlaps += text;
		}
	}
	for (const auto& [other, other_bytes]: s_seen) {
		if (other > addr && other < addr + bytes) {
			char text[48];
			std::snprintf(text, sizeof(text), " cmask@0x%llx", static_cast<unsigned long long>(other));
			overlaps += text;
		}
	}
	std::fprintf(stderr, "[CmaskFill] cmask=0x%llx bytes=%zu rt=0x%llx %ux%u%s%s\n",
	             static_cast<unsigned long long>(addr), bytes, static_cast<unsigned long long>(rt_addr), w, h,
	             overlaps.empty() ? "" : "  WARNING reaches:", overlaps.c_str());
	s_bases.insert(addr);
}

static void MarkCmaskTouched(uint64_t addr, size_t bytes) {
	if (addr == 0 || bytes == 0) {
		return;
	}
	auto alloc = MetalBufferManager::Instance().GetBufferForGuestRange(addr, bytes);
	if (!alloc.buffer) {
		return;
	}
	// The fill used to end the render pass after every draw. It only has to land after the draws and before the next reader of the
	// metadata (a later compute pass), so it is queued and runs when the pass ends (KYTY_CMASK_SPLIT=1 restores the per-draw split).
	static const bool s_split = KYTY_ENV("KYTY_CMASK_SPLIT") != nullptr;
	if (!s_split) {
		MetalContext::Instance().QueueBlitFill(alloc.buffer, alloc.offset, bytes, 0xFF);
		return;
	}
	MetalContext::Instance().EndCurrentEncoder();
	id<MTLCommandBuffer> cb = MetalContext::Instance().GetCurrentCommandBuffer();
	if (!cb) {
		return;
	}
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit fillBuffer:alloc.buffer range:NSMakeRange(alloc.offset, bytes) value:0xFF];
	[blit endEncoding];
}

// Mip support for surfaces the guest renders at level 0 but samples/writes at other levels through T# base/last level
// (downsample chains). A consumer asks for a level count; the render target of that address is then created as a real
// mipmapped texture, and compute binds a view of the requested level range.
static std::mutex s_mip_req_mutex;
static std::unordered_map<uint64_t, uint32_t> s_mip_requests;
static void RequestRtMips(uint64_t addr, uint32_t levels) {
	std::lock_guard<std::mutex> lock(s_mip_req_mutex);
	uint32_t& cur = s_mip_requests[addr];
	cur = std::max(cur, levels);
}
static uint32_t RequestedRtMips(uint64_t addr) {
	std::lock_guard<std::mutex> lock(s_mip_req_mutex);
	const auto it = s_mip_requests.find(addr);
	return it != s_mip_requests.end() ? it->second : 1u;
}
// View caches keyed by the parent texture's address. A view keeps its parent alive, so a cache that is never trimmed keeps every
// texture the game ever bound in memory (tens of GB over a session). Entries are stamped with the presented-frame counter and the
// ones unused for kViewCacheEvictFlips frames are dropped (the key pointers stay valid while their entry lives: the view owns the parent).
static constexpr uint64_t kViewCacheEvictFlips = 90;
template <class Map>
static void SweepViewCache(Map& cache, uint64_t& last_sweep) {
	const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	if (flip < last_sweep + 30) return;
	last_sweep = flip;
	for (auto it = cache.begin(); it != cache.end();) {
		if (it->second.second + kViewCacheEvictFlips < flip) it = cache.erase(it);
		else ++it;
	}
}
static uint64_t ViewCacheNow() { return Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed); }

static id<MTLTexture> MipRangeView(id<MTLTexture> tex, NSUInteger base, NSUInteger count) {
	static std::mutex s_view_mutex;
	static std::map<std::tuple<void*, NSUInteger, NSUInteger>, std::pair<id<MTLTexture>, uint64_t>> s_views;
	static uint64_t s_views_sweep = 0;
	std::lock_guard<std::mutex> lock(s_view_mutex);
	SweepViewCache(s_views, s_views_sweep);
	const auto key = std::make_tuple((__bridge void*)tex, base, count);
	if (const auto it = s_views.find(key); it != s_views.end()) {
		it->second.second = ViewCacheNow();
		return it->second.first;
	}
	id<MTLTexture> view = [tex newTextureViewWithPixelFormat:tex.pixelFormat textureType:tex.textureType
	                                                  levels:NSMakeRange(base, count) slices:NSMakeRange(0, tex.arrayLength)];
	s_views[key] = {view, ViewCacheNow()};
	return view;
}

// The game reuses transient memory: one guest address can hold a full-size render target in one pass and a quarter-size
// image pyramid in another. A compute image whose size differs from every render target at its address is that other
// resource, so it gets its own (optionally mipmapped) texture instead of the render target's object.
static MTLTextureUsage GuestTextureUsage(MTLPixelFormat format);
struct AliasedImage {
	id<MTLTexture> tex = nil;
	uint32_t levels = 1;
	uint64_t used_flip = 0; // presented frame of the last request (entries unused for kAliasedEvictFlips frames are dropped)
};
using AliasedImageKey = std::tuple<uint64_t, uint32_t, uint32_t, MTLPixelFormat, uint32_t>;
static std::map<AliasedImageKey, AliasedImage> s_aliased_images;
static std::map<AliasedImageKey, uint32_t> s_aliased_level_req;
static std::mutex s_aliased_mutex;
// The key holds the size, and dynamic resolution moves the size of the transient targets every few frames (1600x904, 1624x912,
// 1640x920, ...): one mipped full-screen texture per size, never freed, passed 20 GB within 90 s of the 3D menu scene. Entries not
// requested for kAliasedEvictFlips presented frames are dropped (registries that still hold the texture keep it alive meanwhile).
static constexpr uint64_t kAliasedEvictFlips = 120;
static uint64_t s_alloc_cs_hash; // hash of the compute kernel being recorded (defined with the allocation probe)
static id<MTLTexture> AliasedImageFor(uint64_t addr, uint32_t w, uint32_t h, MTLPixelFormat fmt, uint32_t levels_wanted,
                                      uint32_t array_layers = 0) {
	std::lock_guard<std::mutex> lock(s_aliased_mutex);
	const uint64_t now = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	static uint64_t s_aliased_sweep = 0;
	if (now >= s_aliased_sweep + 30) {
		s_aliased_sweep = now;
		for (auto it = s_aliased_images.begin(); it != s_aliased_images.end();) {
			if (it->second.used_flip + kAliasedEvictFlips < now) {
				s_aliased_level_req.erase(it->first);
				it = s_aliased_images.erase(it);
			} else {
				++it;
			}
		}
	}
	const AliasedImageKey key {addr, w, h, fmt, array_layers};
	uint32_t& req = s_aliased_level_req[key];
	req = std::max(req, std::max<uint32_t>(levels_wanted, 1u));
	// A pyramid kernel chain asks for one more level per dispatch (2, 3, ... 11). Growing the texture level by level re-created it
	// for every dispatch and dropped the levels written so far (the next downsample read an empty level); dynamic resolution brings
	// a new size every few frames, so that happened all the time. The deepest chain ever asked for at this address and format sizes
	// a new texture from its first mipped request. (The textures cannot be grown with a copy here: the dispatch's compute encoder is
	// already open when its images are bound.)
	if (levels_wanted > 1) {
		static std::map<std::pair<uint64_t, uint32_t>, uint32_t> s_level_hint;
		uint32_t& hint = s_level_hint[{addr, static_cast<uint32_t>(fmt)}];
		hint = std::max(hint, levels_wanted);
		req = std::max(req, std::min<uint32_t>(hint, static_cast<uint32_t>(std::bit_width(std::max(w, h)))));
	}
	AliasedImage& img = s_aliased_images[key];
	if (img.tex == nil || img.levels < req) {
		MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:req > 1];
		if (array_layers != 0) {
			d.textureType = MTLTextureType2DArray;
			d.arrayLength = array_layers;
		}
		if (req > 1) d.mipmapLevelCount = std::min<NSUInteger>(req, d.mipmapLevelCount);
		d.usage = GuestTextureUsage(fmt) | MTLTextureUsageShaderRead;
		d.storageMode = MTLStorageModeShared;
		img.tex = KytyNewTexture(MetalContext::Instance().GetDevice(), d, __LINE__);
		img.levels = req;
		std::fprintf(stderr, "[AliasImg] addr=0x%llx %ux%u fmt=%lu levels=%u layers=%u cs=0x%016llx\n", (unsigned long long)addr, w, h, (unsigned long)fmt, req, array_layers,
		             (unsigned long long)s_alloc_cs_hash);
	}
	img.used_flip = now;
	return img.tex;
}

// T# DST_SEL (0 = zero, 1 = one, 4..7 = X,Y,Z,W) reorders or constant-fills channels when sampling; Metal has no notion
// of it, so a swizzled view of the texture is bound instead (e.g. BGRA selection of an RGBA8 image).
template <typename Tex>
static id<MTLTexture> ApplyDstSel(id<MTLTexture> texture, const Tex& tex) {
	if (texture == nil) {
		return nil;
	}
	uint32_t sel[4] = {tex.DstSelX(), tex.DstSelY(), tex.DstSelZ(), tex.DstSelW()};
	if (tex.Format() == Prospero::BufferFormat::k10_11_11Float) {
		// Interpret the packed guest channels through Metal's reversed red and blue.
		for (auto& component: sel) {
			if (component == 4 || component == 6) {
				component = 10 - component;
			}
		}
	}
	if (sel[0] == 4 && sel[1] == 5 && sel[2] == 6 && sel[3] == 7) {
		return texture;
	}
	if (@available(macOS 15.0, *)) {
		const auto to_channel = [](uint32_t v, MTLTextureSwizzle identity) -> MTLTextureSwizzle {
			switch (v) {
				case 0: return MTLTextureSwizzleZero;
				case 1: return MTLTextureSwizzleOne;
				case 4: return MTLTextureSwizzleRed;
				case 5: return MTLTextureSwizzleGreen;
				case 6: return MTLTextureSwizzleBlue;
				case 7: return MTLTextureSwizzleAlpha;
				default: return identity;
			}
		};
		static std::mutex s_swz_mutex;
		static std::map<std::tuple<void*, uint32_t>, std::pair<id<MTLTexture>, uint64_t>> s_swz_views;
		static uint64_t s_swz_sweep = 0;
		const uint32_t key = sel[0] | (sel[1] << 4) | (sel[2] << 8) | (sel[3] << 12);
		std::lock_guard<std::mutex> lock(s_swz_mutex);
		SweepViewCache(s_swz_views, s_swz_sweep);
		const auto k = std::make_tuple((__bridge void*)texture, key);
		if (const auto it = s_swz_views.find(k); it != s_swz_views.end()) {
			it->second.second = ViewCacheNow();
			return it->second.first;
		}
		MTLTextureSwizzleChannels ch = MTLTextureSwizzleChannelsMake(
		    to_channel(sel[0], MTLTextureSwizzleRed), to_channel(sel[1], MTLTextureSwizzleGreen),
		    to_channel(sel[2], MTLTextureSwizzleBlue), to_channel(sel[3], MTLTextureSwizzleAlpha));
		id<MTLTexture> view = [texture newTextureViewWithPixelFormat:texture.pixelFormat textureType:texture.textureType
		                                                      levels:NSMakeRange(0, texture.mipmapLevelCount)
		                                                      slices:NSMakeRange(0, texture.arrayLength) swizzle:ch];
		s_swz_views[k] = {view != nil ? view : texture, ViewCacheNow()};
		return s_swz_views[k].first;
	}
	return texture;
}

// Storage images a compute shader bound at a guest address, with a serial that grows on every bind. A draw that samples the
// same address as a surface of another layout (the UI icon kernel writes 128-bit block elements, the draw reads RGBA8)
// converts them through the shared tiled memory image; the serial tells when that conversion is stale.
struct CsStorageEntry {
	id<MTLTexture> tex = nil;
	uint64_t serial = 0;
	Prospero::TileMode tile = Prospero::TileMode::kLinear; // layout the guest declared for the surface
	uint64_t flip = 0;                                      // presented-frame counter when it was last written
	uint64_t guest_bytes = 0, guest_hash = 0;               // compute writers: hash of the guest bytes when bound (0: not taken)
	uint64_t checked_flip = 0;                              // AliasConvert: flip of the last "guest bytes unchanged" check
	bool     guest_same = false;
};
static uint64_t GuestTexSourceHash(uint64_t addr, uint64_t bytes);
static std::mutex s_cs_storage_mutex;
static std::unordered_map<uint64_t, CsStorageEntry> s_cs_storage;
static uint64_t s_cs_storage_serial = 0;
static bool GpuWritableArraysEnabled() {
	static const bool enabled = [] {
		if (const char* value = KYTY_ENV("KYTY_METAL_GPU_ARRAYS")) return std::strcmp(value, "0") != 0;
		std::string title_id, version;
		return Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) && title_id == "PPSA01317" &&
		       Loader::SystemContentParamSfoGetString("APP_VER", &version) && version == "01.710.000";
	}();
	return enabled;
}
static bool AllocateGpuWritableArray(uint64_t guest_address) {
	static const uint64_t filter = [] {
		const char* value = KYTY_ENV("KYTY_GPU_ARRAY_ADDRESS");
		return value != nullptr ? std::strtoull(value, nullptr, 16) : uint64_t{0};
	}();
	return GpuWritableArraysEnabled() && (filter == 0 || filter == guest_address);
}
// Last GPU writer of a guest address (compute storage image or render target): the surface converter uses it as the source of
// truth when a later pass reads the same memory with another format, size or tile layout.
static void TraceRangeOp(const char* op, uint64_t addr, uint64_t bytes);
// hash_guest (compute storage bindings, not the per-draw render-target calls): also hash the guest bytes behind the image, so a reader
// many frames later can tell whether the CPU has replaced them since (AliasConvert).
static void RecordComputeStorage(uint64_t addr, id<MTLTexture> tex, Prospero::TileMode tile = Prospero::TileMode::kLinear, bool hash_guest = false) {
	if (addr == 0 || tex == nil || (tex.textureType != MTLTextureType2D &&
	    (tex.textureType != MTLTextureType2DArray || !GpuWritableArraysEnabled()))) return;
	const uint64_t texels = static_cast<uint64_t>(tex.width) * tex.height * tex.arrayLength;
	TraceRangeOp("storage_write", addr, texels * 4);
	const uint64_t bytes = hash_guest && tex.textureType == MTLTextureType2D && !IsCompressedFormat(tex.pixelFormat) ?
	    texels * BytesPerPixel(tex.pixelFormat) : 0;
	const uint64_t hash = bytes != 0 ? GuestTexSourceHash(addr, bytes) : 0;
	std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
	CsStorageEntry& e = s_cs_storage[addr];
	e.tex = tex;
	e.serial = ++s_cs_storage_serial;
	e.tile = tile;
	e.flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	e.guest_bytes = hash != 0 ? bytes : 0;
	e.guest_hash = hash;
	e.checked_flip = 0;
}

// The newest GPU writer (render-target pass or compute storage binding) of a guest address. A sampled compute image must read what
// that writer produced, not an older object the registry still holds for the address: the game reuses addresses for unrelated
// surfaces within one frame (a compute-written image earlier, the lit scene render target later), and a stale entry fed the tonemap
// kernel garbage. KYTY_NO_LAST_WRITER=1 restores the registry-first order.
static id<MTLTexture> LastGpuWriterTexture(uint64_t addr, uint64_t* out_flip = nullptr, Prospero::TileMode* out_tile = nullptr) {
	static const bool s_off = KYTY_ENV("KYTY_NO_LAST_WRITER") != nullptr;
	if (s_off || addr == 0) return nil;
	std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
	const auto it = s_cs_storage.find(addr);
	if (it == s_cs_storage.end()) return nil;
	if (out_flip != nullptr) *out_flip = it->second.flip;
	if (out_tile != nullptr) *out_tile = it->second.tile;
	return it->second.tex;
}

// Drop the registry entry of `addr` when it still holds `tex` (the surface behind it is being freed).
static void ForgetGpuWriter(uint64_t addr, id<MTLTexture> tex) {
	std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
	const auto it = s_cs_storage.find(addr);
	if (it != s_cs_storage.end() && it->second.tex == tex) s_cs_storage.erase(it);
}

// Same bytes, different pixel format of the same size (compute writes R8Uint, a draw samples R8Unorm): a cached
// pixel-format view of the object, so both sides keep sharing the memory.
static id<MTLTexture> ReinterpretFormat(id<MTLTexture> cand, MTLPixelFormat want) {
	if (cand == nil || want == MTLPixelFormatInvalid || want == cand.pixelFormat ||
	    IsCompressedFormat(want) || IsCompressedFormat(cand.pixelFormat) || BytesPerPixel(want) != BytesPerPixel(cand.pixelFormat)) {
		return cand;
	}
	// Render targets are linear textures over guest memory (a wrapped MTLBuffer), which carry no PixelFormatView usage: a second
	// linear texture of the wanted format over the same buffer shares the memory just as well (and a raw 32-bit copy kernel,
	// declared uint, then really sees the colour bits instead of an RGBA8 float texture it cannot read).
	const bool buffer_backed = cand.buffer != nil;
	if (!buffer_backed && (cand.usage & MTLTextureUsagePixelFormatView) == 0) {
		return cand;
	}
	// A view keeps its parent texture alive, and this cache used to keep every view forever: every texture that was ever
	// reinterpreted (detile copies, render targets, aliased images) stayed in memory for the whole run - the 50-100 GB of
	// growth per instance. Entries not asked for during kViewEvictFlips presented frames are dropped.
	struct CachedView {
		id<MTLTexture> view = nil;
		uint64_t       used_flip = 0;
	};
	static std::mutex s_fv_mutex;
	static std::map<std::pair<void*, uint32_t>, CachedView> s_fv;
	static uint64_t s_fv_sweep_flip = 0;
	constexpr uint64_t kViewEvictFlips = 90;
	std::lock_guard<std::mutex> lock(s_fv_mutex);
	const uint64_t fv_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	if (fv_flip >= s_fv_sweep_flip + 30) {
		s_fv_sweep_flip = fv_flip;
		for (auto it = s_fv.begin(); it != s_fv.end();) {
			if (it->second.used_flip + kViewEvictFlips < fv_flip) it = s_fv.erase(it);
			else ++it;
		}
	}
	const auto key = std::make_pair((__bridge void*)cand, static_cast<uint32_t>(want));
	if (const auto it = s_fv.find(key); it != s_fv.end()) {
		it->second.used_flip = fv_flip;
		return it->second.view;
	}
	id<MTLTexture> view = nil;
	if (buffer_backed) {
		MTLTextureDescriptor* vd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:want width:cand.width height:cand.height mipmapped:NO];
		vd.usage = GuestTextureUsage(want);
		vd.storageMode = cand.buffer.storageMode;
		view = [cand.buffer newTextureWithDescriptor:vd offset:cand.bufferOffset bytesPerRow:cand.bufferBytesPerRow];
		if (view == nil) {
			std::fprintf(stderr, "[Reinterpret] buffer-backed view failed: %lux%lu fmt %lu -> %lu rowbytes=%lu\n", (unsigned long)cand.width,
			             (unsigned long)cand.height, (unsigned long)cand.pixelFormat, (unsigned long)want, (unsigned long)cand.bufferBytesPerRow);
		}
	} else {
		// A full-chain view preserves every mip. Raw uint copy/clear kernels also alias mipped colour targets.
		view = [cand newTextureViewWithPixelFormat:want];
	}
	s_fv[key] = {view != nil ? view : cand, fv_flip};
	return s_fv[key].view;
}

static bool IsDepthStencilPixelFormat(MTLPixelFormat f) {
	switch (f) {
		case MTLPixelFormatDepth16Unorm:
		case MTLPixelFormatDepth32Float:
		case MTLPixelFormatStencil8:
		case MTLPixelFormatDepth32Float_Stencil8:
		case MTLPixelFormatX32_Stencil8: return true;
		default: return false;
	}
}

// Depth/stencil storage has an extra stencil plane on Metal. Float reads
// still address its depth component through a sampled 2D texture.
static bool CanSampleDepthAsFloat(MTLPixelFormat depth, MTLPixelFormat target) {
	return (depth == MTLPixelFormatDepth16Unorm && target == MTLPixelFormatR16Unorm) ||
	       ((depth == MTLPixelFormatDepth32Float || depth == MTLPixelFormatDepth32Float_Stencil8) &&
	        target == MTLPixelFormatR32Float);
}

// The registry remembers the last texture bound at an address, whatever its format. A registered texture of another texel size is
// another resource that merely lived at the same address, so it must not be reused for this descriptor.
static bool SameTexelSize(id<MTLTexture> t, MTLPixelFormat want) {
	if (t == nil || want == MTLPixelFormatInvalid) return true;
	if (t.pixelFormat == want) return true;
	return BytesPerPixel(t.pixelFormat) == BytesPerPixel(want);
}

// ---- GPU-produced surfaces as views over guest memory ----
// The game aliases transient memory heavily (one address is a depth buffer, a half-resolution image and an HDR target at different times of a
// frame), and the hardware has no resource objects, only bytes. Render targets already are linear views over the guest pages; compute
// images used to be separate textures chosen by "last writer" heuristics, so a reader could pick another object than the writer wrote
// (stale render-target memory: NaN, zeros). GPU-produced images are views over the same memory now: whatever format or size a later pass
// uses on those bytes, it reads exactly what was written. CPU-provided assets (tiled data the GPU never wrote) keep their decoded copies.
static void NoteLinearRenderAddress(uint64_t addr); // defined with the render-target registry
struct GpuSurface {
	id<MTLTexture> tex       = nil;
	id<MTLBuffer>  buf       = nil; // keeps the wrapper of the guest pages alive with the view
	uint64_t       used_flip = 0;
};
static std::mutex                                                                    s_gpusurf_mutex;
static std::map<std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>, GpuSurface> s_gpusurf;
static uint64_t                                                                      s_gpusurf_sweep = 0;
// GPU writes are matched by their exact start address: a read surface that begins where a GPU pass wrote one is the same transient
// resource (or an alias of it). Merged byte ranges were tried first and were too generous: adjacent render targets fused into pool-sized
// blocks, so tiled CPU textures that merely lie inside such a pool were taken for GPU data and read as linear pixels (coloured noise).
struct GpuWriteStamp {
	uint64_t bytes = 0;
	uint64_t flip  = 0; // presented-frame counter of the newest write that started at this address
};
static std::unordered_map<uint64_t, GpuWriteStamp> s_gpu_written; // start address -> newest write
// Diagnostic comparison (KYTY_UMA_RANGE=overlap): merged ranges as used by the first version.
struct GpuMergedRange {
	uint64_t end  = 0;
	uint64_t flip = 0;
};
static std::map<uint64_t, GpuMergedRange> s_gpu_written_merged;

static void NoteGpuWrite(uint64_t addr, uint64_t bytes) {
	if (addr == 0 || bytes == 0) return;
	const uint64_t now_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	std::lock_guard<std::mutex> lock(s_gpusurf_mutex);
	GpuWriteStamp& e = s_gpu_written[addr];
	e.bytes          = std::max(e.bytes, bytes);
	e.flip           = now_flip;
	{
		uint64_t start = addr, end = addr + bytes;
		auto     it    = s_gpu_written_merged.lower_bound(start);
		if (it != s_gpu_written_merged.begin()) {
			auto prev = std::prev(it);
			if (prev->second.end >= start) { start = prev->first; end = std::max(end, prev->second.end); it = s_gpu_written_merged.erase(prev); }
		}
		while (it != s_gpu_written_merged.end() && it->first <= end) { end = std::max(end, it->second.end); it = s_gpu_written_merged.erase(it); }
		s_gpu_written_merged[start] = {end, now_flip};
	}
	static uint64_t s_sweep = 0;
	if (now_flip >= s_sweep + 300) {
		s_sweep = now_flip;
		for (auto it = s_gpu_written.begin(); it != s_gpu_written.end();) {
			if (it->second.flip + 600 < now_flip) it = s_gpu_written.erase(it);
			else ++it;
		}
	}
}
// 2: a GPU write started exactly at `addr`; 1: only inside a merged written range (KYTY_UMA_RANGE=overlap); 0: not GPU-written (or too old).
// `max_age` presented frames: memory the GPU wrote longer ago may have been reused by the CPU since (streamed assets, freed pools), which
// the GPU-write table cannot see; those reads fall back to the per-object lookups (they still reach the same texture through the registries).
static int GpuWrittenKind(uint64_t addr, uint64_t bytes, uint64_t max_age = 4) {
	static const bool s_overlap_mode = [] { const char* v = KYTY_ENV("KYTY_UMA_RANGE"); return v != nullptr && std::strcmp(v, "overlap") == 0; }();
	const uint64_t now_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	std::lock_guard<std::mutex> lock(s_gpusurf_mutex);
	const auto it = s_gpu_written.find(addr);
	if (it != s_gpu_written.end() && it->second.flip + max_age >= now_flip) return 2;
	if (!s_overlap_mode) return 0;
	auto mit = s_gpu_written_merged.upper_bound(addr + bytes - 1);
	if (mit == s_gpu_written_merged.begin()) return 0;
	--mit;
	return mit->second.end > addr && mit->second.flip + max_age >= now_flip ? 1 : 0;
}
static bool GpuWrittenOverlaps(uint64_t addr, uint64_t bytes, uint64_t max_age = 4) { return GpuWrittenKind(addr, bytes, max_age) != 0; }

static Prospero::BufferFormat RepresentativeFormat(uint32_t element_bytes);

// Row stride of a linear host view of a guest surface. A guest surface is identified by its address and its padded layout, not by the visible
// size of one descriptor: a compute kernel declares the 1600x904 image of a surface a render pass declares as 1616x912, and both share the
// pitch the tiling rules give (1664 texels here). Views of one surface therefore take the guest pitch, so every descriptor of it meets in
// the same bytes. KYTY_UMA_PITCH=tight restores the old rule (visible width only) for comparison.
static size_t GuestViewRowBytes(MTLPixelFormat fmt, uint32_t w, Prospero::TileMode tile) {
	const uint32_t bpp = BytesPerPixel(fmt);
	if (bpp == 0) return 0;
	id<MTLDevice> device = MetalContext::Instance().GetDevice();
	NSUInteger align = LinearTextureRowAlignment(device, fmt);
	if (align == 0) align = 256;
	if (align < 64) align = 64;
	static const bool s_tight = [] { const char* v = KYTY_ENV("KYTY_UMA_PITCH"); return v != nullptr && std::strcmp(v, "tight") == 0; }();
	uint32_t pitch = w;
	if (!s_tight && bpp <= 16) pitch = std::max(w, TileGetTexturePitch(RepresentativeFormat(bpp), w, tile));
	return (static_cast<size_t>(pitch) * bpp + align - 1) & ~(static_cast<size_t>(align) - 1);
}

// A view of `w` x `h` texels of `fmt` over the guest memory at `addr`, laid out like the render-target views (rows at the guest pitch, see
// GuestViewRowBytes). `for_write` records the range as GPU-written; a read only gets a view when the GPU wrote that memory.
static id<MTLTexture> GpuSurfaceFor(uint64_t addr, uint32_t w, uint32_t h, MTLPixelFormat fmt, Prospero::TileMode tile, bool for_write) {
	if (addr == 0 || w == 0 || h == 0 || w > 16384 || h > 16384 || fmt == MTLPixelFormatInvalid || IsCompressedFormat(fmt)) return nil;
	const uint32_t bpp = BytesPerPixel(fmt);
	if (bpp == 0) return nil;
	const size_t bytes_per_row = GuestViewRowBytes(fmt, w, tile);
	const size_t total_bytes   = bytes_per_row * h;
	if (!for_write && !GpuWrittenOverlaps(addr, total_bytes)) return nil;
	const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	id<MTLTexture> result = nil;
	{
		std::lock_guard<std::mutex> lock(s_gpusurf_mutex);
		if (flip >= s_gpusurf_sweep + 30) {
			s_gpusurf_sweep = flip;
			for (auto sit = s_gpusurf.begin(); sit != s_gpusurf.end();) {
				if (sit->second.used_flip + kViewCacheEvictFlips < flip) sit = s_gpusurf.erase(sit);
				else ++sit;
			}
		}
		const auto key = std::make_tuple(addr, w, h, static_cast<uint32_t>(fmt), static_cast<uint32_t>(bytes_per_row));
		const auto it  = s_gpusurf.find(key);
		if (it != s_gpusurf.end()) {
			it->second.used_flip = flip;
			result               = it->second.tex;
		}
	}
	if (result == nil) {
		MetalBuffer buf;
		if (!buf.WrapHostMemory(reinterpret_cast<void*>(addr), total_bytes, "GpuSurface")) return nil;
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
		td.usage       = GuestTextureUsage(fmt);
		td.storageMode = MTLStorageModeShared;
		result         = buf.CreateTextureView(td, 0, bytes_per_row);
		if (result == nil) return nil;
		std::lock_guard<std::mutex> lock(s_gpusurf_mutex);
		s_gpusurf[std::make_tuple(addr, w, h, static_cast<uint32_t>(fmt), static_cast<uint32_t>(bytes_per_row))] = {result, buf.GetHandle(), flip};
	}
	if (for_write) {
		NoteGpuWrite(addr, total_bytes);
		NoteLinearRenderAddress(addr); // a later sampler must not detile this linear data
	}
	return result;
}

// The GPU surfaces (views over guest memory) whose byte range contains [addr, addr+bytes), as text; empty when none. Diagnostic: guest data
// that a game keeps in memory it also uses as a render target (indirect dispatch arguments) is overwritten by whatever writes that surface.
static std::string GpuSurfacesCovering(uint64_t addr, uint64_t bytes) {
	std::string out;
	char        line[160];
	std::lock_guard<std::mutex> lock(s_gpusurf_mutex);
	int shown = 0;
	for (const auto& [key, surface]: s_gpusurf) {
		const uint64_t start = std::get<0>(key);
		const uint64_t size  = static_cast<uint64_t>(std::get<4>(key)) * std::get<2>(key);
		if (addr + bytes <= start || addr >= start + size) continue;
		if (++shown > 3) break;
		std::snprintf(line, sizeof(line), "%s0x%llx %ux%u fmt=%u bpr=%u +0x%llx used_flip=%llu", out.empty() ? "" : " | ", (unsigned long long)start,
		              std::get<1>(key), std::get<2>(key), std::get<3>(key), std::get<4>(key), (unsigned long long)(addr - start),
		              (unsigned long long)surface.used_flip);
		out += line;
	}
	return out;
}

// KYTY_RT_PRIVATE=1: colour render targets are private textures keyed by (address, format, size) instead of views of guest memory.
static bool PrivateRenderTargets() {
	static const bool on = KYTY_ENV("KYTY_RT_PRIVATE") != nullptr && KYTY_ENV("KYTY_RT_PRIVATE")[0] == '1';
	return on;
}

// KYTY_UMA_SURFACES=1: GPU-produced images are views over guest memory (compute and graphics readers alike). Opt-in until validated.
static bool UmaSurfacesEnabled() {
	static const bool on = KYTY_ENV("KYTY_UMA_SURFACES") != nullptr && KYTY_ENV("KYTY_NO_UMA_SURFACES") == nullptr;
	return on;
}

// The newest render target at a guest address with the sampled surface's size and texel size (defined with the RT registry below).
static id<MTLTexture> NewestRenderTargetFor(uint64_t addr, uint32_t w, uint32_t h, MTLPixelFormat want);

// A kernel that declares an array image (cube faces are sampled as 2D-array slices) must get an array texture; a plain 2D
// object (a render target aliasing the cube memory) is shown as a one-slice array view of itself.
static id<MTLTexture> ConformToDeclaredArray(id<MTLTexture> tex, bool declared_array) {
	if (tex == nil || !declared_array || tex.textureType != MTLTextureType2D) return tex;
	static std::mutex s_arr_mutex;
	static std::map<void*, std::pair<id<MTLTexture>, uint64_t>> s_arr;
	static uint64_t s_arr_sweep = 0;
	std::lock_guard<std::mutex> lock(s_arr_mutex);
	SweepViewCache(s_arr, s_arr_sweep);
	const auto it = s_arr.find((__bridge void*)tex);
	if (it != s_arr.end()) { it->second.second = ViewCacheNow(); return it->second.first; }
	id<MTLTexture> v = tex.mipmapLevelCount==1 ? MakeExactSingleSliceArray(tex) :
        [tex newTextureViewWithPixelFormat:tex.pixelFormat textureType:MTLTextureType2DArray
            levels:NSMakeRange(0,tex.mipmapLevelCount) slices:NSMakeRange(0,1)];
	s_arr[(__bridge void*)tex] = {v != nil ? v : tex, ViewCacheNow()};
	return s_arr[(__bridge void*)tex].first;
}

// Opt-in native sampled integer array correction. A live control file is
// sampled once per flip for reproducible same-scene comparisons. No shader
// hash changes, resource allocation copies, or changes to the writer registry.
static bool TypedArrayViewConfigured(){
    static const bool on=KYTY_ENV("KYTY_METAL_TYPED_ARRAY_CONTROL")!=nullptr || KYTY_ENV("KYTY_METAL_TYPED_ARRAY_VIEW")!=nullptr;
    return on;
}
static unsigned TypedArrayViewMode(){
    if(!TypedArrayViewConfigured())return 0;
    static const char* path=KYTY_ENV("KYTY_METAL_TYPED_ARRAY_CONTROL");
    if(!path)return 2;
    static uint64_t checked=UINT64_MAX;
    static unsigned enabled=0;
    const auto flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
    if(flip!=checked){
        checked=flip;unsigned n=0;char extra=0;
        if(FILE* f=std::fopen(path,"r")){
            if(std::fscanf(f,"%u %c",&n,&extra)==1 && n<=2 && enabled!=n){
                enabled=n;std::fprintf(stderr,"[TypedArrayMode] mode=%u flip=%llu\n",n,(unsigned long long)flip);
            }
            std::fclose(f);
        }
    }
    return enabled;
}
static bool TypedArrayViewEnabled(){return TypedArrayViewMode()!=0;}
static id<MTLTexture> TypedGraphicsArrayView(const ShaderStageRuntime& stage,size_t slot,
    const ShaderTextureResource& tex,id<MTLTexture> base,bool actual_binding){
    if(!TypedArrayViewConfigured() || !stage.program || !stage.program->native_msl ||
       slot>=stage.program->info.images.size() || !base)return base;
    const auto& r=stage.program->info.images[slot];
    if(r.dimension!=ShaderRecompiler::Decoder::ImageDimension::Dim2DArray ||
       r.resource_class!=ShaderRecompiler::IR::ImageResourceClass::Sampled ||
       r.numeric_class!=Prospero::TextureNumericClass::Uint || r.cube || r.written || r.atomic || r.atomic64 ||
       r.depth_compare || r.indirect_root!=ShaderRecompiler::IR::ImageResource::NoIndirectImage ||
       tex.Type()!=Prospero::ImageType::kColor2DArray)return base;
    const bool mode=TypedArrayViewEnabled();
    const auto expected=MetalFormatFromBufferFormat(tex.Format());
    const bool exact=CanMakeExactSingleSliceArray(base,tex.Width5()+1u,tex.Height5()+1u,
        tex.Depth(),tex.BaseArray5(),tex.BaseLevel(),tex.LastLevel(),tex.MaxMip(),expected);
    id<MTLTexture> result=base;
    if(mode && exact){
        // Use existing lifetime-aware view cache, with exact shape checked
        // before and after. Apply the guest channel selection afterwards.
        auto view=ConformToDeclaredArray(base,true);
        if(view && view.textureType==MTLTextureType2DArray && view.arrayLength==1 &&
           view.pixelFormat==expected && view.width==base.width && view.height==base.height)result=view;
    }
    if(actual_binding && stage.program->shader_hash==0xbf0758e17f12cc90ull && slot==12){
        static unsigned printed[2]={};
        if(printed[unsigned(mode)]<8){
            ++printed[unsigned(mode)];
            Prospero::TileMode writer_tile{};
            auto writer=LastGpuWriterTexture(tex.Base40(),nullptr,&writer_tile);
            std::fprintf(stderr,"[TypedArrayBind] mode=%u ps=%016llx slot=%zu addr=%llx d4=%08x d5=%08x guest=%ux%u last_slice=%u base_slice=%u mips=%u:%u:%u fmt=%u tile=%u host=%lu:%lux%lux%lu:%lu writer=%lu:%lux%lux%lu:%lu:%u exact=%u result=%lu\n",
                unsigned(mode),(unsigned long long)stage.program->shader_hash,slot,(unsigned long long)tex.Base40(),tex.fields[4],tex.fields[5],
                tex.Width5()+1u,tex.Height5()+1u,tex.Depth(),tex.BaseArray5(),tex.BaseLevel(),tex.LastLevel(),tex.MaxMip(),unsigned(tex.Format()),unsigned(tex.TileMode()),
                (unsigned long)base.textureType,(unsigned long)base.width,(unsigned long)base.height,(unsigned long)base.arrayLength,(unsigned long)base.pixelFormat,
                (unsigned long)writer.textureType,(unsigned long)writer.width,(unsigned long)writer.height,(unsigned long)writer.arrayLength,(unsigned long)writer.pixelFormat,unsigned(writer_tile),
                unsigned(exact),(unsigned long)result.textureType);
        }
    }
    return result;
}

// Image bound by a draw: an image a compute shader produced at this address (texture conversion/upload kernels write
// the UI atlases this way, guest memory stays empty) wins over a copy of guest memory when the size matches.
static id<MTLTexture> ComputeGuestImage(const ShaderTextureResource& tex, uint32_t w, uint32_t h, uint64_t addr,bool sampled_readonly=false);
static id<MTLTexture> AliasConvert(uint64_t addr, uint32_t w, uint32_t h, Prospero::BufferFormat format, Prospero::TileMode tile);
// Last render pass begun by EnsureActiveRenderPass: reused to reopen the pass around a multi-draw clamp, and read by image binding.
static MetalRenderPassDesc s_last_pass_desc;
static thread_local uint64_t s_profile_target_rt=0;
static void ProfileTargetDraw(uint64_t address,uint64_t ps){
    s_profile_target_rt=0;
    static const uint64_t target=[] {const char* v=KYTY_ENV("KYTY_GPU_PASS_TARGET");return v?std::strtoull(v,nullptr,16):0ull;}();
    static const auto hashes=[]{
        std::set<uint64_t> out;
        const char* p=KYTY_ENV("KYTY_GPU_PASS_TARGET_SHADERS");
        while(p && *p){
            char* end=nullptr;auto v=std::strtoull(p,&end,16);
            if(end==p || (*end && *end!=',')){out.clear();break;}
            out.insert(v);p=*end?end+1:end;
        }
        return out;
    }();
    static uint64_t last_isolated=UINT64_MAX;
    auto& ctx=MetalContext::Instance();
    if(!target || !PassTimerEnabled()){last_isolated=UINT64_MAX;return;}
    const bool selected=address==target && (hashes.empty() || hashes.contains(ps));
    const bool close_previous=last_isolated==ctx.EncoderSerial();
    if(selected || close_previous){
        auto& exec=MetalDrawExecutor::Instance();
        const bool split=exec.SplitRenderForProfile();
        if(selected && split){
            s_profile_target_rt=address;last_isolated=ctx.EncoderSerial();
        }else last_isolated=UINT64_MAX;
    }
}

static bool s_last_pass_valid = false;
// A 1x1 sampled cubemap with constant component selectors has no texel
// dependency. Games use such descriptors to disable a material contribution.
static bool IsConstantUnitCube(const ShaderTextureResource& tex) {
	return tex.Type() == Prospero::ImageType::kCube && tex.Width5() == 0u &&
	       tex.Height5() == 0u && tex.BaseLevel() == 0u && tex.LastLevel() == 0u &&
	       tex.DstSelX() <= 1u && tex.DstSelY() <= 1u && tex.DstSelZ() <= 1u && tex.DstSelW() <= 1u;
}

static bool TypedVolumeBindings() {
    static const bool on=KYTY_ENV("KYTY_METAL_VOLUME_BINDINGS")!=nullptr;
    return on;
}
static bool DeclaresVolume(const ShaderRecompiler::IR::ImageResource* img) {
    return img && img->dimension==ShaderRecompiler::Decoder::ImageDimension::Dim3D;
}
static id<MTLTexture> ConstantSampledVolume(const ShaderRecompiler::IR::ImageResource* image,
                                           const ShaderTextureResource& tex) {
    if(!TypedVolumeBindings()||!DeclaresVolume(image)||
       image->resource_class!=ShaderRecompiler::IR::ImageResourceClass::Sampled||
       tex.Type()!=Prospero::ImageType::kColor3D||tex.Width5()!=0||tex.Height5()!=0||tex.Depth()!=0||
       tex.BaseLevel()!=0||tex.LastLevel()!=0||tex.MaxMip()!=0)return nil;
    const std::array<uint32_t,4> selectors{tex.DstSelX(),tex.DstSelY(),tex.DstSelZ(),tex.DstSelW()};
    if(!ConstantVolumeSelectors(selectors))return nil;
    MTLPixelFormat fmt=MTLPixelFormatRGBA32Float;
    switch(image->numeric_class) {
        case Prospero::TextureNumericClass::Float:break;
        case Prospero::TextureNumericClass::Uint:fmt=MTLPixelFormatRGBA32Uint;break;
        case Prospero::TextureNumericClass::Sint:fmt=MTLPixelFormatRGBA32Sint;break;
        default:return nil;
    }
    static std::map<std::pair<MTLPixelFormat,std::array<uint32_t,4>>,id<MTLTexture>> cache;
    const auto key=std::make_pair(fmt,selectors);
    auto it=cache.find(key);
    if(it!=cache.end())return it->second;
    auto volume=MakeConstantVolume(MetalContext::Instance().GetDevice(),fmt,selectors);
    if(volume)cache.emplace(key,volume);
    return volume;
}

static id<MTLTexture> ConstantComputeCube(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                            uint32_t slot, const ShaderTextureResource& tex) {
	if (!program.native_msl || slot >= program.info.images.size()) return nil;
	const auto& image = program.info.images[slot];
	if (!image.cube || image.resource_class != ShaderRecompiler::IR::ImageResourceClass::Sampled ||
	    !IsConstantUnitCube(tex)) return nil;
	return ApplyDstSel(NullImageFor(image, false, true), tex);
}

static id<MTLTexture> GpuWrittenArrayFor(const ShaderTextureResource& tex, uint32_t w, uint32_t h) {
	if ((tex.Type() != Prospero::ImageType::kCube && tex.Type() != Prospero::ImageType::kColor2DArray) ||
	    (tex.BaseArray5() != 0 && tex.Type() != Prospero::ImageType::kCube) || tex.BaseLevel() > tex.LastLevel()) return nil;
	std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
	const auto it = s_cs_storage.find(tex.Base40());
	if (it == s_cs_storage.end() || it->second.tile != tex.TileMode()) return nil;
	id<MTLTexture> writer = it->second.tex;
	if (writer.textureType != MTLTextureType2DArray || writer.width != w || writer.height != h ||
	    writer.arrayLength != uint32_t(tex.Depth()) + 1u || writer.mipmapLevelCount <= tex.LastLevel() ||
	    writer.pixelFormat != MetalFormatFromBufferFormat(tex.Format())) return nil;
    if (tex.BaseArray5() != 0) {
        // Nonzero cube bases are relative to the same GPU allocation.
        // Keep the full writer registered, even for multiple concurrent views.
        static std::map<std::pair<void*, uint32_t>, std::pair<id<MTLTexture>, uint64_t>> views;
        static uint64_t last_sweep = 0;
        SweepViewCache(views, last_sweep);
        const auto key = std::make_pair((__bridge void*)writer, uint32_t(tex.BaseArray5()));
        if (auto found = views.find(key); found != views.end()) {
            found->second.second = ViewCacheNow();
            return found->second.first;
        }
        auto view = CubeArrayTail(writer, tex.BaseArray5(), tex.Depth());
        if (view) views[key] = {view, ViewCacheNow()};
        return view;
    }
	return writer;
}

static bool StrictCubeBindings() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_METAL_STRICT_CUBES");
		return value == nullptr || std::strcmp(value, "0") != 0;
	}();
	return enabled;
}

static id<MTLTexture> GraphicsImageFor(const ShaderTextureResource& tex, uint32_t w, uint32_t h, uint64_t addr,bool sampled_readonly=false) {
    if(TypedVolumeBindings() && tex.Type()==Prospero::ImageType::kColor3D)
        return ComputeGuestImage(tex,w,h,addr);
	if (id<MTLTexture> array = GpuWrittenArrayFor(tex, w, h)) {
		const NSUInteger count = uint32_t(tex.LastLevel()) + 1u - tex.BaseLevel();
		if (tex.BaseLevel() != 0 || count != array.mipmapLevelCount) {
			return MipRangeView(array, tex.BaseLevel(), count);
		}
		return array;
	}
	// A matching 2D view of the allocation can hold only one cubemap face.
	if (StrictCubeBindings() && tex.Type() == Prospero::ImageType::kCube) return ComputeGuestImage(tex, w, h, addr);
	// GPU-produced plain 2D images are read from the same guest-memory views the writers used (see GpuSurfaceFor). A depth surface or a mipped
	// image the GPU wrote has no guest-memory form: the lookups below handle those.
	if (UmaSurfacesEnabled() && tex.Type() == Prospero::ImageType::kColor2D && tex.BaseLevel() == 0 && tex.LastLevel() == 0) {
		const MTLPixelFormat uma_fmt = MetalFormatFromBufferFormat(tex.Format());
		if (uma_fmt != MTLPixelFormatInvalid && !IsCompressedFormat(uma_fmt)) {
			bool special_writer = false;
			if (id<MTLTexture> lw = LastGpuWriterTexture(addr)) {
				special_writer = lw.mipmapLevelCount > 1 || lw.pixelFormat == MTLPixelFormatDepth32Float || lw.pixelFormat == MTLPixelFormatDepth16Unorm ||
				                 lw.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
			}
			if (!special_writer) {
				if (id<MTLTexture> uma = GpuSurfaceFor(addr, w, h, uma_fmt, tex.TileMode(), false)) {
					static const bool s_log = KYTY_ENV("KYTY_LOG_UMA") != nullptr;
					if (s_log) {
						static std::mutex s_log_mutex;
						static std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>> s_seen;
						std::lock_guard<std::mutex> lock(s_log_mutex);
						if (s_seen.size() < 600 && s_seen.insert({addr, w, h, static_cast<uint32_t>(tex.Format()), static_cast<uint32_t>(tex.TileMode())}).second) {
							const uint32_t bpp_log = BytesPerPixel(uma_fmt);
							std::fprintf(stderr, "[UmaGfx] flip=%llu addr=0x%llx %ux%u guestfmt=%u metal=%lu tile=%u match=%s\n",
							             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)),
							             static_cast<unsigned long long>(addr), w, h, static_cast<unsigned>(tex.Format()), static_cast<unsigned long>(uma_fmt),
							             static_cast<unsigned>(tex.TileMode()),
							             GpuWrittenKind(addr, static_cast<uint64_t>(w) * h * std::max<uint32_t>(bpp_log, 1u)) == 2 ? "exact" : "overlap");
						}
					}
					return uma;
				}
			}
		}
	}
	if (id<MTLTexture> conv = AliasConvert(addr, w, h, tex.Format(), tex.TileMode())) {
		return conv;
	}
	// A draw that samples a surface the GPU wrote (the scene depth read by the velocity/TAA passes, a lit render target) must see the
	// writer's own texture. Depth lives only in a private Metal depth texture (guest memory behind it is empty), so without this the
	// draw read a "GuestTex" copy of near-zero memory: garbage velocity, noisy TAA and smeared text. Same-pass reads of the bound
	// depth attachment are left alone (a feedback loop).
	{
		uint64_t wr_flip = 0;
		if (id<MTLTexture> last = LastGpuWriterTexture(addr, &wr_flip)) {
			const uint64_t now_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
			const bool depth_writer = IsDepthFormat(last.pixelFormat);
			const bool in_current_pass = s_last_pass_valid && s_last_pass_desc.has_depth && s_last_pass_desc.depth_attachment.texture == last;
			if (last.width == w && last.height == h && last.mipmapLevelCount == 1 && last.textureType == MTLTextureType2D && !in_current_pass) {
				const MTLPixelFormat want_fmt = MetalFormatFromBufferFormat(tex.Format());
				if (depth_writer) {
					const uint32_t web = last.pixelFormat == MTLPixelFormatDepth16Unorm ? 2u : 4u;
					if (now_flip <= wr_flip + 2 && (CanSampleDepthAsFloat(last.pixelFormat, want_fmt) ||
					    (last.pixelFormat != MTLPixelFormatDepth32Float_Stencil8 && want_fmt != MTLPixelFormatInvalid &&
					     !IsCompressedFormat(want_fmt) && BytesPerPixel(want_fmt) == web))) {
						return last;
					}
				} else if (SameTexelSize(last, want_fmt)) {
					return ReinterpretFormat(last, want_fmt);
				}
			}
		}
	}
	// The last writer of the address may be an unrelated resource of another size (the game aliases memory inside a frame); a render
	// target of this surface's exact size still holds the scene, whereas the registry below may hold an old copy.
	if (id<MTLTexture> rt = NewestRenderTargetFor(addr, w, h, MetalFormatFromBufferFormat(tex.Format()))) {
		return ReinterpretFormat(rt, MetalFormatFromBufferFormat(tex.Format()));
	}
	if (void* wr = GetComputeWrittenImageForAddress(addr)) {
		id<MTLTexture> cand = (__bridge id<MTLTexture>)wr;
		if (cand.width == w && cand.height == h && cand.textureType == MTLTextureType2D &&
		    SameTexelSize(cand, MetalFormatFromBufferFormat(tex.Format()))) {
			return ReinterpretFormat(cand, MetalFormatFromBufferFormat(tex.Format()));
		}
	}
	// No object of this layout at an address the GPU wrote in the last frames (the game's transient memory): the Vulkan reference
	// creates a new image that starts empty (it uploads guest memory only for CPU-written pages). Decoding the guest bytes instead read
	// another resource's texels in this format - the DoF overlay draw (PS ac6862e0) sampled the R8 CoC mask as RGBA16F and added NaN
	// and 31232 to the scene, which the bloom pyramid spread over the frame. Only a writer of another texel size counts: render targets
	// are views of guest memory, so a reader of the same texel size (a padded 1616x912 view of a 1600x904 target) decodes the
	// writer's real texels. KYTY_GFX_GUEST_DECODE=1 restores the decode in all cases.
	{
		static const bool s_decode = KYTY_ENV("KYTY_GFX_GUEST_DECODE") != nullptr;
		const MTLPixelFormat want_fmt = MetalFormatFromBufferFormat(tex.Format());
		uint64_t wr_flip = 0;
		id<MTLTexture> writer = s_decode ? nil : LastGpuWriterTexture(addr, &wr_flip);
		if (writer != nil && tex.Type() == Prospero::ImageType::kColor2D && want_fmt != MTLPixelFormatInvalid && !IsCompressedFormat(want_fmt) &&
		    !IsCompressedFormat(writer.pixelFormat) && BytesPerPixel(writer.pixelFormat) != BytesPerPixel(want_fmt) &&
		    Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed) <= wr_flip + 2) {
			return AliasedImageFor(addr, w, h, want_fmt, 1u);
		}
	}
	return ComputeGuestImage(tex, w, h, addr,sampled_readonly);
}

// Current host protection of the page holding `a` (-1 when unmapped): guest memory uses mprotect write tracking.
static int HostProtectionAt(uint64_t a) {
	vm_address_t addr = static_cast<vm_address_t>(a & ~static_cast<uint64_t>(getpagesize() - 1));
	vm_size_t vsize = 0;
	vm_region_basic_info_data_64_t info {};
	mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
	mach_port_t object = 0;
	if (vm_region_64(mach_task_self(), &addr, &vsize, VM_REGION_BASIC_INFO_64,
	                 reinterpret_cast<vm_region_info_t>(&info), &count, &object) != KERN_SUCCESS) {
		return -1;
	}
	if (addr > static_cast<vm_address_t>(a)) return -1;
	return info.protection;
}

// KYTY_DIAG_DEBUG_PS=1 (diagnostic): a draw whose pixel shader has no Metal function is drawn with a
// constant red pixel function instead of being skipped. Shows whether geometry and culling work.
static id<MTLFunction> DiagRedPixelFunction() {
	static id<MTLFunction> s_fn = nil;
	if (s_fn == nil) {
		id<MTLDevice> dev = MetalContext::Instance().GetDevice();
		NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
		                 "fragment float4 kyty_diag_red() { return float4(1.0, 0.0, 0.0, 1.0); }\n";
		NSError* err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
		if (lib) {
			s_fn = [lib newFunctionWithName:@"kyty_diag_red"];
		}
	}
	return s_fn;
}

static const bool s_diag_debug_ps = KYTY_ENV("KYTY_DIAG_DEBUG_PS") != nullptr;

// Per-flip draw accounting (diagnostic): submitted by the game, executed, and dropped by stage.
namespace {
std::mutex s_draw_stats_mutex;
uint32_t s_ds_submitted = 0, s_ds_executed = 0, s_ds_drop_vs = 0, s_ds_drop_ps = 0, s_ds_drop_pipe = 0;
uint64_t s_draw_cpu_ns = 0, s_draw_wall_ns = 0;
uint32_t s_timed_draws = 0;

// Measure the calling thread separately from elapsed time, which can include GPU waits.
struct DrawHostTimer {
	bool enabled = PassTimerEnabled();
	uint64_t wall = enabled ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
	uint64_t cpu = enabled ? clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) : 0;
	~DrawHostTimer() {
		if (!enabled) return;
		const uint64_t cpu_ns = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu;
		const uint64_t wall_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - wall;
		std::lock_guard lock(s_draw_stats_mutex);
		s_draw_cpu_ns += cpu_ns;
		s_draw_wall_ns += wall_ns;
		++s_timed_draws;
	}
};
}
// Last render pass begun by EnsureActiveRenderPass: reused to reopen the pass around a multi-draw clamp.

// ---- Surface conversion: guest tiled memory as the common ground between passes ----
// A pass that reads a guest address with another element size, size or tile layout than its last GPU writer used must see what
// the hardware would: the writer's texels laid out in guest memory by the writer's tile mode, re-read through the reader's.
// The writer's texture is exported to a scratch image of that tiled memory and imported into a texture of the reader's layout
// (both with the generic GPU tiling kernels, in command-buffer order). Same-layout accesses never get here.
struct SurfaceConv {
	id<MTLTexture> elem = nil; // uint texture of the reader's element size, filled by the import kernel
	id<MTLTexture> view = nil; // what the reader binds (a view of elem, or a block-compressed copy)
	uint64_t serial = 0;
	uint32_t w = 0, h = 0, fmt = 0, tile = 0;
};
using SurfaceConvKey = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>;
static std::map<SurfaceConvKey, SurfaceConv> s_surface_conv;

static Prospero::BufferFormat RepresentativeFormat(uint32_t element_bytes) {
	switch (element_bytes) {
		case 1: return Prospero::BufferFormat::k8UNorm;
		case 2: return Prospero::BufferFormat::k16UNorm;
		case 4: return Prospero::BufferFormat::k8_8_8_8UNorm;
		case 8: return Prospero::BufferFormat::k16_16_16_16UNorm;
		default: return Prospero::BufferFormat::k32_32_32_32UInt;
	}
}

// Tiling tables (and element grid size) of a 2D level-0 surface; cached per layout.
static const TileTables* SurfaceTables(Prospero::BufferFormat format, Prospero::TileMode tile, uint32_t width, uint32_t height,
                                       uint32_t& elem_w, uint32_t& elem_h) {
	TileTextureBlockLayout layout {};
	if (width == 0 || height == 0 || !TileGetTextureBlockLayout(format, tile, false, layout)) return nullptr;
	elem_w = (width + layout.texel_width - 1) / layout.texel_width;
	elem_h = (height + layout.texel_height - 1) / layout.texel_height;
	const uint32_t pitch_elems = TileGetTexturePitch(format, width, tile) / layout.texel_width;
	static std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, TileTables> s_cache;
	const auto key = std::make_tuple(static_cast<uint32_t>(layout.block.family), layout.block.bytes_per_element, std::max(pitch_elems, elem_w), elem_h);
	auto it = s_cache.find(key);
	if (it == s_cache.end()) {
		TileTables t;
		if (!BuildTileTables(layout.block, std::max(pitch_elems, elem_w), elem_h, t)) {
			std::fprintf(stderr, "[Surface] tile tables failed: family=%u eb=%u pitch=%u h=%u\n", key == key ? static_cast<uint32_t>(layout.block.family) : 0u,
			             layout.block.bytes_per_element, std::max(pitch_elems, elem_w), elem_h);
			return nullptr;
		}
		it = s_cache.emplace(key, std::move(t)).first;
	}
	return &it->second;
}

static id<MTLTexture> AliasConvert(uint64_t addr, uint32_t w, uint32_t h, Prospero::BufferFormat format, Prospero::TileMode tile) {
	static const bool s_off = KYTY_ENV("KYTY_NO_ALIAS") != nullptr;
	if (s_off || tile == Prospero::TileMode::kLinear || addr == 0 || w == 0 || h == 0) return nil;
	CsStorageEntry wr;
	{
		std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
		const auto it = s_cs_storage.find(addr);
		if (it == s_cs_storage.end()) return nil;
		wr = it->second;
	}
	// Only a recent writer is trusted: older content may have been replaced by the CPU or a DMA the Metal path does not track.
	// KYTY_ALIAS_OLD_WRITER=1 (experiment): an older compute writer also is while the guest bytes behind it are the ones it was bound
	// over (checked once per flip). The FC News badge (BC3 156x72) is written once by the texture copy kernel (guest e5941d54) as a
	// 39x18 RGBA32Uint image and sampled for minutes: decoded from guest memory it shows block-shaped letters filled with noise, from
	// the old writer it is black (the copy's 64x64 staging source was all zeros when the dispatch was encoded) - neither is right.
	const uint64_t now_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	if (wr.tex == nil || wr.tex.textureType != MTLTextureType2D || wr.tile == Prospero::TileMode::kLinear ||
	    wr.tex.mipmapLevelCount != 1) return nil;
	if (now_flip > wr.flip + 2) {
		static const bool s_old = KYTY_ENV("KYTY_ALIAS_OLD_WRITER") != nullptr;
		if (!s_old || wr.guest_hash == 0) return nil;
		if (wr.checked_flip != now_flip) {
			wr.guest_same = GuestTexSourceHash(addr, wr.guest_bytes) == wr.guest_hash;
			wr.checked_flip = now_flip;
			std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
			const auto it = s_cs_storage.find(addr);
			if (it != s_cs_storage.end() && it->second.serial == wr.serial) {
				it->second.checked_flip = now_flip;
				it->second.guest_same = wr.guest_same;
			}
		}
		if (!wr.guest_same) return nil;
	}
	const MTLPixelFormat want = MetalFormatFromBufferFormat(format);
	if (want == MTLPixelFormatInvalid) return nil;
	const uint32_t bc_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	const bool writer_is_depth = wr.tex.pixelFormat == MTLPixelFormatDepth32Float || wr.tex.pixelFormat == MTLPixelFormatDepth16Unorm;
	const uint32_t web = writer_is_depth ? (wr.tex.pixelFormat == MTLPixelFormatDepth16Unorm ? 2u : 4u)
	                     : (IsCompressedFormat(wr.tex.pixelFormat) ? 0u : static_cast<uint32_t>(BytesPerPixel(wr.tex.pixelFormat)));
	if (web == 0 || web > 16) return nil;
	uint32_t ww = 0, wh = 0, cw = 0, ch = 0;
	const TileTables* wt = SurfaceTables(RepresentativeFormat(web), wr.tile, static_cast<uint32_t>(wr.tex.width),
	                                     static_cast<uint32_t>(wr.tex.height), ww, wh);
	const TileTables* ct = SurfaceTables(format, tile, w, h, cw, ch);
	if (wt == nullptr || ct == nullptr) return nil;
	const uint32_t ceb = ct->block.bytes_per_element;
	// Same surface (element size, grid, layout family, row pitch): the plain shared-image path handles it.
	if (web == ceb && ww == cw && wh == ch && wt->block.family == ct->block.family && wt->columns == ct->columns) return nil;
	if (TileElementFormat(ceb) == MTLPixelFormatInvalid || TileElementFormat(web) == MTLPixelFormatInvalid) return nil;

	// Several descriptors can read one address through different layouts in the
	// same draw. Keep each conversion so preparation and binding reuse it.
	const SurfaceConvKey key {addr, w, h, static_cast<uint32_t>(want), static_cast<uint32_t>(tile)};
	const auto cit = s_surface_conv.find(key);
	if (cit != s_surface_conv.end() && cit->second.serial == wr.serial && cit->second.w == w && cit->second.h == h &&
	    cit->second.fmt == static_cast<uint32_t>(want) && cit->second.tile == static_cast<uint32_t>(tile)) {
		return cit->second.view;
	}
	id<MTLDevice> dev = MetalContext::Instance().GetDevice();
	id<MTLTexture> src = writer_is_depth ? nil : ReinterpretFormat(wr.tex, TileElementFormat(web));
	if (writer_is_depth) {
		// A depth texture cannot be read as raw elements: stage it through a linear buffer into an uint texture of the same size.
		static std::map<std::tuple<uint32_t, uint32_t, uint32_t>, id<MTLTexture>> s_depth_stage;
		const auto key = std::make_tuple(static_cast<uint32_t>(wr.tex.width), static_cast<uint32_t>(wr.tex.height), web);
		id<MTLTexture> st = s_depth_stage[key];
		if (st == nil) {
			MTLTextureDescriptor* sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:TileElementFormat(web) width:wr.tex.width
			                                                                              height:wr.tex.height mipmapped:NO];
			sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
			sd.storageMode = MTLStorageModePrivate;
			st = KytyNewTexture(dev, sd, __LINE__);
			s_depth_stage[key] = st;
		}
		src = st;
	}
	if (src == nil || src.pixelFormat != TileElementFormat(web)) {
		NoteFallback("surface writer cannot be read as raw elements", static_cast<uint32_t>(wr.tex.pixelFormat), web);
		return nil;
	}
	SurfaceConv& conv = s_surface_conv[key];
	if (conv.elem == nil || conv.w != w || conv.h != h || conv.fmt != static_cast<uint32_t>(want) || conv.tile != static_cast<uint32_t>(tile)) {
		MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:TileElementFormat(ceb) width:cw height:ch mipmapped:NO];
		d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
		d.storageMode = MTLStorageModeShared;
		conv.elem = KytyNewTexture(dev, d, __LINE__);
		conv.view = nil;
		if (bc_bytes != 0) {
			MTLTextureDescriptor* bd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:want width:cw * 4 height:ch * 4 mipmapped:NO];
			bd.usage = MTLTextureUsageShaderRead;
			bd.storageMode = MTLStorageModeShared;
			conv.view = KytyNewTexture(dev, bd, __LINE__);
		} else if (conv.elem != nil) {
			conv.view = want == conv.elem.pixelFormat ? conv.elem : [conv.elem newTextureViewWithPixelFormat:want];
		}
		if (conv.elem == nil || conv.view == nil) {
			NoteFallback("surface reader texture", static_cast<uint32_t>(want), ceb);
			conv = SurfaceConv {};
			return nil;
		}
		conv.w = w; conv.h = h; conv.fmt = static_cast<uint32_t>(want); conv.tile = static_cast<uint32_t>(tile);
	}
	const size_t need = std::max<size_t>(static_cast<size_t>(wt->columns) * wt->rows * wt->block.block_size,
	                                     static_cast<size_t>(ct->columns) * ct->rows * ct->block.block_size);
	static id<MTLBuffer> s_scratch = nil;
	if (s_scratch == nil || s_scratch.length < need) {
		s_scratch = KytyNewBuffer(dev, std::max<size_t>(need, 4u << 20), MTLResourceStorageModePrivate, __LINE__);
		if (s_scratch == nil) return nil;
	}
	const bool reopen = MetalContext::Instance().GetActiveRenderEncoder() != nil && s_last_pass_valid;
	MetalDrawExecutor::Instance().EndRenderPass();
	MetalContext::Instance().EndCurrentEncoder();
	id<MTLCommandBuffer> cmd = MetalContext::Instance().GetCurrentCommandBuffer();
	if (cmd == nil) return nil;
	id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
	[blit fillBuffer:s_scratch range:NSMakeRange(0, need) value:0];
	[blit endEncoding];
	if (writer_is_depth) {
		const size_t drow = static_cast<size_t>(wr.tex.width) * web;
		id<MTLBuffer> dtmp = KytyNewBuffer(dev, drow * wr.tex.height, MTLResourceStorageModePrivate, __LINE__);
		id<MTLBlitCommandEncoder> db = [cmd blitCommandEncoder];
		[db copyFromTexture:wr.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(wr.tex.width, wr.tex.height, 1)
		           toBuffer:dtmp destinationOffset:0 destinationBytesPerRow:drow destinationBytesPerImage:drow * wr.tex.height
		            options:MTLBlitOptionDepthFromDepthStencil];
		[db copyFromBuffer:dtmp sourceOffset:0 sourceBytesPerRow:drow sourceBytesPerImage:drow * wr.tex.height
		        sourceSize:MTLSizeMake(wr.tex.width, wr.tex.height, 1) toTexture:src destinationSlice:0 destinationLevel:0
		 destinationOrigin:MTLOriginMake(0, 0, 0)];
		[db endEncoding];
	}
	bool ok = EncodeTileExport(dev, cmd, src, s_scratch, 0, *wt, static_cast<uint32_t>(wr.tex.width), static_cast<uint32_t>(wr.tex.height)) &&
	          EncodeTileImport(dev, cmd, s_scratch, 0, conv.elem, *ct, cw, ch);
	if (ok && bc_bytes != 0) {
		// Metal cannot write block-compressed textures from a kernel: copy the imported blocks across through a buffer.
		const size_t row = static_cast<size_t>(cw) * bc_bytes;
		id<MTLBuffer> tmp = KytyNewBuffer(dev, row * ch, MTLResourceStorageModePrivate, __LINE__);
		id<MTLBlitCommandEncoder> bb = [cmd blitCommandEncoder];
		[bb copyFromTexture:conv.elem sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
		           toBuffer:tmp destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * ch];
		[bb copyFromBuffer:tmp sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * ch sourceSize:MTLSizeMake(cw * 4, ch * 4, 1)
		         toTexture:conv.view destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		[bb endEncoding];
	}
	if (reopen) {
		MetalRenderPassDesc ro = s_last_pass_desc;
		for (uint32_t i = 0; i < ro.color_attachment_count; ++i) ro.color_attachments[i].load_action = MTLLoadActionLoad;
		if (ro.has_depth) ro.depth_attachment.load_action = MTLLoadActionLoad;
		if (ro.has_stencil) ro.stencil_attachment.load_action = MTLLoadActionLoad;
		MetalDrawExecutor::Instance().BeginRenderPass(ro);
	}
	if (!ok) {
		NoteFallback("surface tiling kernels", static_cast<uint32_t>(wr.tex.pixelFormat), web, ceb);
		return nil;
	}
	conv.serial = wr.serial;
	static std::atomic<uint32_t> s_log {0};
	if (s_log.fetch_add(1) < 24) {
		std::fprintf(stderr, "[Surface] addr=0x%llx writer %lux%lu eb=%u tile=%u -> reader %ux%u eb=%u tile=%u fmt=%lu\n", (unsigned long long)addr,
		             (unsigned long)wr.tex.width, (unsigned long)wr.tex.height, web, (unsigned)wr.tile, w, h, ceb, (unsigned)tile, (unsigned long)want);
	}
	return conv.view;
}


// ---- GDS ----
static id<MTLBuffer> GdsBuffer() {
	static id<MTLBuffer> s_gds = nil;
	if (s_gds == nil) {
		s_gds = KytyNewBuffer(MetalContext::Instance().GetDevice(), 64 * 1024, MTLResourceStorageModeShared, __LINE__);
		std::memset([s_gds contents], 0, 64 * 1024);
	}
	return s_gds;
}

static void GdsBlit(id<MTLBuffer> src, NSUInteger src_off, id<MTLBuffer> dst, NSUInteger dst_off, NSUInteger bytes) {
	MetalContext::Instance().EndCurrentEncoder();
	id<MTLCommandBuffer> cmd = MetalContext::Instance().GetCurrentCommandBuffer();
	if (cmd == nil) return;
	id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
	[blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:bytes];
	[blit endEncoding];
}

static void GdsDmaLocked(bool dst_gds, bool src_gds, uint64_t dst, uint64_t src, uint32_t bytes) {
	if (bytes == 0 || (dst_gds && src_gds)) return;
	id<MTLBuffer> gds = GdsBuffer();
	if (dst_gds) {
		if (dst + bytes > gds.length) return;
		auto a = MetalBufferManager::Instance().GetBufferForGuestRange(src, bytes);
		if (a.buffer == nil) return;
		GdsBlit(a.buffer, a.offset, gds, dst, bytes);
	} else if (src_gds) {
		if (src + bytes > gds.length) return;
		auto a = MetalBufferManager::Instance().GetBufferForGuestRange(dst, bytes);
		if (a.buffer == nil) return;
		GdsBlit(gds, src, a.buffer, a.offset, bytes);
	}
	static std::atomic<uint32_t> s_log {0};
	if (KYTY_ENV("KYTY_LOG_GDS") != nullptr && s_log.fetch_add(1) < 16) {
		std::fprintf(stderr, "[GdsDmaMetal] dst_gds=%d src_gds=%d dst=0x%llx src=0x%llx bytes=%u\n", dst_gds ? 1 : 0, src_gds ? 1 : 0,
		             (unsigned long long)dst, (unsigned long long)src, bytes);
	}
}

static void GdsFillLocked(uint64_t dst_offset, uint32_t bytes, uint32_t value) {
	id<MTLBuffer> gds = GdsBuffer();
	if (bytes == 0 || dst_offset + bytes > gds.length) return;
	auto tmp = MetalBufferManager::Instance().AllocateDynamic(bytes, 16);
	if (!tmp.IsValid()) return;
	uint32_t* d = static_cast<uint32_t*>(tmp.cpu_addr);
	for (uint32_t i = 0; i < bytes / 4; ++i) d[i] = value;
	GdsBlit(tmp.buffer, tmp.offset, gds, dst_offset, bytes);
}

void MetalRenderer::GdsDmaGuarded(bool dst_gds, bool src_gds, uint64_t dst, uint64_t src, uint32_t bytes) {
	if (!m_active) return;
	std::lock_guard lock(m_mutex);
	GdsDmaLocked(dst_gds, src_gds, dst, src, bytes);
}
void MetalRenderer::GdsFillGuarded(uint64_t dst_offset, uint32_t bytes, uint32_t value) {
	if (!m_active) return;
	std::lock_guard lock(m_mutex);
	GdsFillLocked(dst_offset, bytes, value);
}
void GdsDma(bool dst_gds, bool src_gds, uint64_t dst, uint64_t src, uint32_t bytes) {
	MetalRenderer::Instance().GdsDmaGuarded(dst_gds, src_gds, dst, src, bytes);
}
void GdsFill(uint64_t dst_offset, uint32_t bytes, uint32_t value) {
	MetalRenderer::Instance().GdsFillGuarded(dst_offset, bytes, value);
}

static void MslDrawStatSubmitted() { std::lock_guard<std::mutex> l(s_draw_stats_mutex); ++s_ds_submitted; }
static void MslDrawStatExecuted() { std::lock_guard<std::mutex> l(s_draw_stats_mutex); ++s_ds_executed; }
static void MslDrawStatDropped(int stage) {
	std::lock_guard<std::mutex> l(s_draw_stats_mutex);
	if (stage == 0) ++s_ds_drop_vs; else if (stage == 1) ++s_ds_drop_ps; else ++s_ds_drop_pipe;
}


// Per-op trace for one guest flip (KYTY_TRACE_OPS_FLIP=<flip>): before each compute op, the inputs are
// measured (after committing the previous work); the previous op's outputs are measured at the same point.
static uint64_t s_trace_flip = 0;
static bool s_trace_on = false;
static int s_trace_op = 0;
struct TraceRes { uint64_t addr; uint64_t size; };
static std::vector<std::pair<int, TraceRes>> s_trace_prev_outputs;  // (op index, resource)

static double TraceNonZero(uint64_t addr, uint64_t size) {
	auto a = MetalBufferManager::Instance().GetBufferForGuestRange(addr, size);
	if (a.buffer == nil) return -1.0;
	const uint32_t* p = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([a.buffer contents]) + a.offset);
	const size_t words = std::min<size_t>(size / 4, size_t {1} << 22);
	if (words == 0) return -1.0;
	size_t nz = 0;
	for (size_t i = 0; i < words; ++i) nz += p[i] != 0;
	return 100.0 * static_cast<double>(nz) / static_cast<double>(words);
}

// Compute-written images live on the GPU, so guest memory does not show their content. Read the
// registered texture back (RGBA32F or RGBA8 only) and report non-zero share plus the corner and
// centre texels, so a zero LUT output can be told apart from a missing copy.
static void TraceTextureOutput(int op, void* tex_ptr) {
	id<MTLTexture> tex = (__bridge id<MTLTexture>)tex_ptr;
	// getBytes needs shared storage; private textures cannot be read from the CPU.
	const size_t bpp = tex.storageMode == MTLStorageModePrivate ? 0u
	                 : tex.pixelFormat == MTLPixelFormatRGBA32Float ? 16u
	                 : (tex.pixelFormat == MTLPixelFormatRGBA8Unorm || tex.pixelFormat == MTLPixelFormatBGRA8Unorm) ? 4u : 0u;
	if (bpp == 0) {
		std::fprintf(stderr, "[OP] %d out tex fmt=%lu unreadable\n", op, (unsigned long)tex.pixelFormat);
		return;
	}
	const NSUInteger w = tex.width, h = tex.height, d = tex.depth > 0 ? tex.depth : 1;
	std::vector<uint8_t> bytes(static_cast<size_t>(w) * h * d * bpp);
	// One call for the whole volume: 3D textures take the depth from the region origin/size.
	[tex getBytes:bytes.data() bytesPerRow:w * bpp bytesPerImage:w * h * bpp
	    fromRegion:MTLRegionMake3D(0, 0, 0, w, h, d) mipmapLevel:0 slice:0];
	size_t nz = 0;
	for (uint8_t b: bytes) nz += b != 0;
	auto texel = [&](NSUInteger x, NSUInteger y, NSUInteger z) {
		const size_t off = ((static_cast<size_t>(z) * h + y) * w + x) * bpp;
		if (bpp == 16) {
			float v[4];
			std::memcpy(v, &bytes[off], sizeof(v));
			return std::make_tuple(v[0], v[1], v[2], v[3]);
		}
		return std::make_tuple(bytes[off] / 255.f, bytes[off + 1] / 255.f, bytes[off + 2] / 255.f, bytes[off + 3] / 255.f);
	};
	const auto c0 = texel(0, 0, 0);
	const auto cm = texel(w / 2, h / 2, d / 2);
	std::fprintf(stderr, "[OP] %d out tex %lux%lux%lu fmt=%lu nz=%.2f%% corner=(%g,%g,%g,%g) centre=(%g,%g,%g,%g)\n", op,
	             (unsigned long)w, (unsigned long)h, (unsigned long)d, (unsigned long)tex.pixelFormat,
	             100.0 * static_cast<double>(nz) / static_cast<double>(bytes.size()), std::get<0>(c0), std::get<1>(c0),
	             std::get<2>(c0), std::get<3>(c0), std::get<0>(cm), std::get<1>(cm), std::get<2>(cm), std::get<3>(cm));
}

static void TraceFlushOutputs(const char* why) {
	MetalContext::Instance().CommitCommandBuffer(true);
	for (const auto& [op, res]: s_trace_prev_outputs) {
		if (void* tex = GetComputeWrittenImageForAddress(res.addr)) {
			TraceTextureOutput(op, tex);
			continue;
		}
		std::fprintf(stderr, "[OP] %d out %s addr=0x%llx size=%llu nz=%.2f%%\n", op, why,
		             (unsigned long long)res.addr, (unsigned long long)res.size, TraceNonZero(res.addr, res.size));
	}
	s_trace_prev_outputs.clear();
}

// Draw op: vertex buffers are inputs; the color target 0 (1080p-sized, assumed) is the output.
static void TraceDrawOp(const ShaderVertexInputInfo& vi, uint64_t rt_addr, uint64_t hash) {
	if (!s_trace_on) return;
	TraceFlushOutputs("prev-op");
	const int op = s_trace_op++;
	std::fprintf(stderr, "[OP] %d draw vs=0x%016llx rt=0x%llx\n", op, (unsigned long long)hash, (unsigned long long)rt_addr);
	for (int i = 0; i < vi.buffers_num && i < 8; ++i) {
		const auto& vb = vi.buffers[i];
		const uint64_t size = static_cast<uint64_t>(vb.stride) * vb.num_records;
		if (vb.addr == 0 || size == 0) continue;
		std::fprintf(stderr, "[OP] %d in  vbuf addr=0x%llx size=%llu nz=%.2f%%\n", op, (unsigned long long)vb.addr,
		             (unsigned long long)size, TraceNonZero(vb.addr, size));
	}
	if (rt_addr != 0) {
		s_trace_prev_outputs.push_back({op, {rt_addr, 8294400ull}});
	}
}

// Called per flip: the ops of guest frame (target) run between the ticks of target-1 and target.
static void TraceOpsFlipTick(uint64_t flip) {
	static const uint64_t target = KYTY_ENV("KYTY_TRACE_OPS_FLIP") ? std::strtoull(KYTY_ENV("KYTY_TRACE_OPS_FLIP"), nullptr, 0) : 0ull;
	if (target == 0) return;
	if (flip + 1 == target) {
		s_trace_flip = target;
		s_trace_on = true;
		s_trace_op = 0;
		std::fprintf(stderr, "[OP] window open for flip %llu\n", (unsigned long long)target);
	} else if (flip == target && s_trace_on) {
		TraceFlushOutputs("flip-end");
		s_trace_on = false;
		std::fprintf(stderr, "[OP] window closed, ops=%d\n", s_trace_op);
	}
}

// Called before each compute op with its resources: logs the inputs now, and the previous op's outputs.
static void TraceComputeOp(const ShaderComputeInputInfo& info, uint64_t hash) {
	if (!s_trace_on || info.stage.program == nullptr || info.stage.resources == nullptr) return;
	TraceFlushOutputs("prev-op");
	const auto& prog = *info.stage.program;
	const auto& snap = *info.stage.resources;
	const int op = s_trace_op++;
	std::fprintf(stderr, "[OP] %d compute hash=0x%016llx\n", op, (unsigned long long)hash);
	for (const auto& b: prog.bindings.descriptors) {
		const auto kind = static_cast<uint32_t>(b.kind);
		if (kind < ShaderRecompiler::IR::FirstImageBinding ||
		    kind >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) continue;
		const bool storage = kind >= static_cast<uint32_t>(ShaderRecompiler::IR::FirstStorageImageBinding);
		for (uint32_t res: b.resources) {
			if (res >= snap.images.size()) continue;
			ShaderTextureResource tx {};
			for (size_t f = 0; f < 8; ++f) tx.fields[f] = snap.images[res].dwords[f];
			const uint64_t addr = tx.Base40();
			const uint64_t size = static_cast<uint64_t>(tx.Width5() + 1u) * (tx.Height5() + 1u) * 4u;
			if (addr == 0) continue;
			if (storage) {
				s_trace_prev_outputs.push_back({op, {addr, size}});
			} else {
				std::fprintf(stderr, "[OP] %d in  img addr=0x%llx size=%llu nz=%.2f%%\n", op, (unsigned long long)addr,
				             (unsigned long long)size, TraceNonZero(addr, size));
			}
		}
	}
	for (size_t bi = 0; bi < snap.buffers.size() && bi < 64; ++bi) {
		const auto& d = snap.buffers[bi];
		const uint64_t addr = (static_cast<uint64_t>(d.dwords[1] & 0xFFFF) << 32) | d.dwords[0];
		if (addr == 0) continue;
		const uint64_t size = bi < prog.info.buffers.size() && prog.info.buffers[bi].max_byte_extent != 0
		                          ? prog.info.buffers[bi].max_byte_extent : 4096u;
		const bool written = bi < prog.info.buffers.size() && prog.info.buffers[bi].written;
		if (written) {
			s_trace_prev_outputs.push_back({op, {addr, size}});
		} else {
			std::fprintf(stderr, "[OP] %d in  buf addr=0x%llx size=%llu nz=%.2f%%\n", op, (unsigned long long)addr,
			             (unsigned long long)size, TraceNonZero(addr, size));
			// KYTY_TRACE_WORDS=1: also print the first 8 dwords (hex and float) to read small constant buffers.
			static const bool s_words = KYTY_ENV("KYTY_TRACE_WORDS") != nullptr;
			if (s_words) {
				auto wa = MetalBufferManager::Instance().GetBufferForGuestRange(addr, 32);
				if (wa.buffer != nil) {
					const uint32_t* p = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([wa.buffer contents]) + wa.offset);
					for (int i = 0; i < 8; ++i) {
						float f;
						std::memcpy(&f, &p[i], sizeof(f));
						std::fprintf(stderr, "[OP] %d   dw%d=0x%08x (%g)\n", op, i, p[i], static_cast<double>(f));
					}
				}
			}
		}
	}
}

static std::mutex s_disp_stat_mutex;
static uint64_t s_disp_stat[6] = {};

void CountDispatchStat(int kind) {
	std::lock_guard<std::mutex> l(s_disp_stat_mutex);
	if (kind >= 0 && kind < 6) ++s_disp_stat[kind];
}

static std::mutex s_cs_skip_mutex;
static std::unordered_map<uint64_t, uint64_t> s_cs_skip_count;
static uint64_t s_cs_skip_total = 0;

// Ranking of skipped compute shaders by dispatch count (top 20 with cumulative share).
static void PrintSkippedComputeRanking(uint64_t flip) {
	std::lock_guard<std::mutex> cl(s_cs_skip_mutex);
	if (s_cs_skip_total == 0) return;
	std::vector<std::pair<uint64_t, uint64_t>> ranked;
	for (const auto& [hash, count]: s_cs_skip_count) ranked.emplace_back(count, hash);
	std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
	std::fprintf(stderr, "[CsRank] flip=%llu skipped_total=%llu shaders=%zu\n", (unsigned long long)flip,
	             (unsigned long long)s_cs_skip_total, ranked.size());
	uint64_t cum = 0;
	for (size_t i = 0; i < ranked.size() && i < 20; ++i) {
		cum += ranked[i].first;
		std::fprintf(stderr, "[CsRank]   %2zu hash=0x%016llx dispatches=%llu cum=%.1f%%\n", i + 1,
		             (unsigned long long)ranked[i].second, (unsigned long long)ranked[i].first,
		             100.0 * (double)cum / (double)s_cs_skip_total);
	}
}

// Called once per guest flip: prints draw accounting every 25 flips and resets the window.
void MetalDrawFrameStatsTick(uint64_t flip) {
	TraceOpsFlipTick(flip);
	std::lock_guard<std::mutex> l(s_draw_stats_mutex);
	if (flip == 0 || flip % 25 != 0) return;
	if (flip % 100 == 0) PrintSkippedComputeRanking(flip);
	{
		std::lock_guard<std::mutex> dl(s_disp_stat_mutex);
		const double f = static_cast<double>(flip);
		std::fprintf(stderr,
		             "[DispatchPerFlip] flip=%llu cp=%.1f renderer=%.1f encoded=%.1f nopipe=%.1f noenc=%.1f emptygrid=%.1f (totals since start)\n",
		             (unsigned long long)flip, s_disp_stat[0] / f, s_disp_stat[1] / f, s_disp_stat[2] / f,
		             s_disp_stat[3] / f, s_disp_stat[4] / f, s_disp_stat[5] / f);
	}
	std::fprintf(stderr, "[DrawStats] flip=%llu submitted=%u executed=%u dropped_vs=%u dropped_ps=%u dropped_pipe=%u\n",
	             (unsigned long long)flip, s_ds_submitted, s_ds_executed, s_ds_drop_vs, s_ds_drop_ps, s_ds_drop_pipe);
	if (PassTimerEnabled()) {
		std::fprintf(stderr, "[DrawHost] flip=%llu completed_calls=%u thread_cpu_ms=%.3f elapsed_ms=%.3f\n",
		             (unsigned long long)flip, s_timed_draws, s_draw_cpu_ns / 1e6, s_draw_wall_ns / 1e6);
		s_draw_cpu_ns = s_draw_wall_ns = s_timed_draws = 0;
	}
	s_ds_submitted = s_ds_executed = s_ds_drop_vs = s_ds_drop_ps = s_ds_drop_pipe = 0;
}
// KYTY_MSL_ONLY: draws whose vertex or pixel shader has no Metal function are skipped. Counts per
// shader hash feed the coverage ranking (draws cost per unsupported shader).
namespace {
std::mutex s_msl_skip_mutex;
std::unordered_map<uint64_t, uint32_t> s_msl_skip_by_hash;
uint32_t s_msl_skipped_draws = 0;

void MslNoteSkippedDraw(uint64_t vs_hash, uint64_t ps_hash) {
	std::lock_guard<std::mutex> lock(s_msl_skip_mutex);
	++s_msl_skipped_draws;
	++s_msl_skip_by_hash[vs_hash];
	if (ps_hash != 0) {
		++s_msl_skip_by_hash[ps_hash];
	}
	if (s_msl_skipped_draws % 500 == 0) {
		std::vector<std::pair<uint32_t, uint64_t>> ranked;
		for (const auto& [hash, count]: s_msl_skip_by_hash) {
			ranked.emplace_back(count, hash);
		}
		std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		std::fprintf(stderr, "[MSL-skip] skipped_draws=%u top:", s_msl_skipped_draws);
		for (size_t i = 0; i < ranked.size() && i < 8; ++i) {
			std::fprintf(stderr, " 0x%016llx=%u", (unsigned long long)ranked[i].second, ranked[i].first);
		}
		std::fprintf(stderr, "\n");
	}
}
} // namespace


bool UseNativeMetalBackend() noexcept {
	static const bool enabled = [] {
		const char* b = KYTY_ENV("KYTY_BACKEND");
		if (b != nullptr && std::strcmp(b, "metal") == 0) return true;
		const char* m = KYTY_ENV("KYTY_USE_METAL");
		return m != nullptr && (std::strcmp(m, "1") == 0 || std::strcmp(m, "true") == 0);
	}();
	return enabled;
}

uint32_t NativeMetalThreadgroupLimitDwords() {
	return static_cast<uint32_t>(MetalContext::Instance().GetDevice().maxThreadgroupMemoryLength / sizeof(uint32_t));
}

MetalRenderer& MetalRenderer::Instance() {
	static MetalRenderer instance;
	return instance;
}

MetalRenderer::MetalRenderer() = default;
MetalRenderer::~MetalRenderer() {
	Shutdown();
}

bool MetalRenderer::Initialize() {
	if (m_active) return true;
	if (!MetalContext::Instance().Initialize()) {
		LOGF_COLOR(Log::Color::BrightRed, "MetalRenderer: Failed to initialize MetalContext\n");
		return false;
	}
	m_active = true;
	LOGF_COLOR(Log::Color::BrightGreen, "MetalRenderer: Native Apple Metal backend initialized successfully\n");
	return true;
}

void MetalRenderer::Shutdown() {
	if (!m_active) return;
	WaitIdle();
    MetalBinaryCache::Instance().StopPrewarmAhead();
	MetalShaderManager::Instance().ClearCache();
	MetalPipelineManager::Instance().ClearCaches();
	MetalContext::Instance().Shutdown();
	m_active = false;
}

bool MetalRenderer::TryQueueEopLabelBlit(uint64_t address,uint64_t value,uint32_t size,
                                       const std::shared_ptr<CompletionTimeline>& timeline,uint64_t tick,
                                       const std::shared_ptr<GuestQueueWake>& wake) {
    if(!m_active || !timeline || !PrefixCompletionEnabled() ||
       !ValidLabelRange(address,size))return false;
    std::lock_guard lock(m_mutex);
    auto& ctx=MetalContext::Instance();
    if(!ctx.HasOpenWork() || !ctx.GetCapabilities().has_unified_memory)return false;
    uint64_t physical=0,alias=0,bytes=0,probe=0;
    if(!LibKernel::Memory::TryGetGuestBackingOffset(address,size,&physical) ||
       !LibKernel::Memory::GetGuestBackingAlias(&alias,&bytes) ||
       physical>bytes || size>bytes-physical ||
       alias>UINT64_MAX-physical || (physical&(size-1u)) ||
       !LibKernel::Memory::TryReadGpuCleanBacking(address,&probe,size))return false;
    // The destination is the permanently mapped backing, not a guest VA
    // wrapper which might survive a mapping change. Limit the number of
    // pinned label pages; use the reference CPU path on new pages beyond it.
    const uint64_t page_size=getpagesize();
    const uint64_t page=physical&~(page_size-1u);
    if((alias&(page_size-1u)) || page>bytes || page_size>bytes-page)return false;
    static std::map<uint64_t,std::unique_ptr<MetalBuffer>> pages;
    auto it=pages.find(alias+page);
    if(it==pages.end()) {
        if(pages.size()>=256)return false;
        auto b=std::make_unique<MetalBuffer>();
        if(!b->WrapHostMemory(reinterpret_cast<void*>(alias+page),page_size,"EopLabelBacking"))return false;
        it=pages.emplace(alias+page,std::move(b)).first;
    }
    return ctx.QueueEopLabelBlit(it->second->GetHandle(),physical-page,physical,value,size,timeline,tick,wake);
}

void MetalRenderer::Flush(std::shared_ptr<CompletionTimeline> timeline, uint64_t tick,
                          QueueCompletionPrefix::Action publication,bool chain_safe) {
    if (!m_active) {
        if(timeline) {
            auto& context=MetalContext::Instance();
            if(context.IsInitialized()) {
                context.CommitCommandBuffer(false,std::move(timeline),tick,std::move(publication),chain_safe);
            } else {
                // Memory setup can submit an empty scheduler tick before any
                // Metal queue exists. No GPU work can be pending at that point.
                if(publication || !timeline->IsComplete(tick-1)) EXIT("Metal timeline lost its queue with pending work\n");
                timeline->Complete(tick);
            }
        }
        return;
    }
	std::lock_guard lock(m_mutex);
	MetalDrawExecutor::Instance().EndRenderPass();
	// KYTY_SYNC_FLUSH=1 (diagnostic): wait for the GPU at every flush; a frame that is right only with this flag points at a hazard.
	static const bool s_sync_flush = KYTY_ENV("KYTY_SYNC_FLUSH") != nullptr;
	MetalContext::Instance().CommitCommandBuffer(s_sync_flush,std::move(timeline),tick,std::move(publication),chain_safe);
}

bool MetalRenderer::PrepareDisplayTexture(uint64_t address, std::shared_ptr<void>& storage) {
	std::lock_guard lock(m_mutex);
	auto& context = MetalContext::Instance();
	MetalDrawExecutor::Instance().EndRenderPass();
    id<MTLTexture> legacy=(__bridge id<MTLTexture>)GetComputeWrittenImageForAddress(address);
    if(!legacy)legacy=(__bridge id<MTLTexture>)GetRenderTextureForAddress(address);
    uint64_t writer_flip=0;Prospero::TileMode writer_tile{};
    id<MTLTexture> latest=LastGpuWriterTexture(address,&writer_flip,&writer_tile);
    static const char* control=KYTY_ENV("KYTY_METAL_PRESENT_WRITER_CONTROL");
    static bool mode=false;
    if(control){
        unsigned n=0;char extra=0;
        if(FILE* f=std::fopen(control,"r")){
            if(std::fscanf(f,"%u %c",&n,&extra)==1 && n<=1)mode=n!=0;
            std::fclose(f);
        }
    }
    // The unified writer registry tracks both compute and graphics.
    // Do not substitute a depth, array, differently shaped or differently
    // formatted intermediate for the registered display surface.
    const bool compatible=legacy && latest && latest.textureType==MTLTextureType2D &&
        writer_tile!=Prospero::TileMode::kDepth && latest.width==legacy.width && latest.height==legacy.height &&
        latest.pixelFormat==legacy.pixelFormat && latest.sampleCount==1;
    id<MTLTexture> source=mode && compatible ? latest : legacy;
    if(control){
        static uint64_t flips=0,different=0,accepted=0;
        ++flips;different+=latest && latest!=legacy;accepted+=compatible && latest!=legacy;
        if(flips<=8 || flips%120==0)std::fprintf(stderr,
            "[PresentWriter] flip=%llu addr=%llx mode=%u legacy=%p:%lux%lu:%lu latest=%p:%lux%lu:%lu writer_flip=%llu tile=%u compatible=%u different=%llu eligible=%llu selected=%p\n",
            (unsigned long long)TraceWindow::g_flip.load(),(unsigned long long)address,unsigned(mode),
            (__bridge void*)legacy,(unsigned long)legacy.width,(unsigned long)legacy.height,(unsigned long)legacy.pixelFormat,
            (__bridge void*)latest,(unsigned long)latest.width,(unsigned long)latest.height,(unsigned long)latest.pixelFormat,
            (unsigned long long)writer_flip,unsigned(writer_tile),unsigned(compatible),(unsigned long long)different,
            (unsigned long long)accepted,(__bridge void*)source);
    }
    if (source == nil || source.textureType != MTLTextureType2D) return false;

	id<MTLTexture> target = (__bridge id<MTLTexture>)storage.get();
	if (target == nil || target.width != source.width || target.height != source.height ||
	    target.pixelFormat != source.pixelFormat) {
		auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:source.pixelFormat
		                                                                width:source.width height:source.height mipmapped:NO];
		desc.storageMode = MTLStorageModePrivate;
		desc.usage = MTLTextureUsageShaderRead;
		target = KytyNewTexture(context.GetDevice(), desc, __LINE__);
		if (target == nil) return false;
		storage.reset((__bridge_retained void*)target, [](void* object) { CFRelease(object); });
	}
	id<MTLCommandBuffer> cmd = context.GetCurrentCommandBuffer();
	id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
	if (blit == nil) return false;
	[blit copyFromTexture:source sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
	           sourceSize:MTLSizeMake(source.width, source.height, 1) toTexture:target
	     destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	[blit endEncoding];
	context.CommitCommandBuffer(false);
	return true;
}

void MetalRenderer::CaptureFrameTick(uint64_t frame) {
	if (!m_active) return;
	// Capture start/stop may commit the shared command buffer. Serialize them
	// with encoding, just like Flush on the present thread.
	std::lock_guard lock(m_mutex);
	GpuCaptureTick(frame);
}

void MetalRenderer::WaitIdle() {
	if (!m_active) return;
	std::lock_guard lock(m_mutex);
	MetalDrawExecutor::Instance().EndRenderPass();
	MetalContext::Instance().WaitUntilIdle();
}

static id<MTLTexture> s_last_rt_tex = nil;
static std::atomic<uint64_t> s_last_rt_addr {0};
static std::atomic<uint32_t> s_last_rt_width {0};
static std::atomic<uint32_t> s_last_rt_height {0};
static std::atomic<uint32_t> s_last_rt_fmt {0};

static id<MTLTexture> s_best_rt_tex = nil;
static std::atomic<uint64_t> s_best_rt_addr {0};
static std::atomic<uint32_t> s_best_rt_width {0};
static std::atomic<uint32_t> s_best_rt_height {0};
static std::atomic<uint32_t> s_best_rt_fmt {0};
static uint64_t s_best_rt_draws = 0;
static std::unordered_map<uint64_t, uint64_t> s_rt_draw_counts;

void* MetalRenderer::GetLastRenderTexture() const {
	static const bool s_force_best = (KYTY_ENV("KYTY_FORCE_BEST_RT") != nullptr);
	if (s_force_best && s_best_rt_tex != nil) {
		return (__bridge void*)s_best_rt_tex;
	}
	if (s_last_rt_tex != nil) {
		return (__bridge void*)s_last_rt_tex;
	}
	return (__bridge void*)s_best_rt_tex;
}

static std::unordered_map<uint32_t, id<MTLTexture>> s_rt_by_format;
struct TrackedRt {
	id<MTLTexture> tex = nil;
	uint32_t width = 0, height = 0, format = 0;
	uint64_t sequence = 0;
};
// One entry per (guest address, metal format): the same address is commonly bound
// as both RGBA8 and RG11B10 across passes.
static std::unordered_map<uint64_t, std::unordered_map<uint32_t, TrackedRt>> s_rt_by_addr;
static std::atomic<uint64_t> s_rt_sequence {0};

// Guest addresses we render into with linear texture views. When such a surface is
// later sampled through a guest descriptor, its declared tile mode must be ignored:
// the data in memory is linear because this backend wrote it.
static std::unordered_set<uint64_t> s_render_target_addresses;
static std::mutex                   s_render_target_mutex;
static void NoteLinearRenderAddress(uint64_t addr) {
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	s_render_target_addresses.insert(addr);
}

static id<MTLTexture> NewestRenderTargetFor(uint64_t addr, uint32_t w, uint32_t h, MTLPixelFormat want) {
	static const bool s_off = KYTY_ENV("KYTY_NO_LAST_WRITER") != nullptr;
	if (s_off || addr == 0 || want == MTLPixelFormatInvalid || IsCompressedFormat(want)) return nil;
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	const auto it = s_rt_by_addr.find(addr);
	if (it == s_rt_by_addr.end()) return nil;
	const size_t want_bpp = BytesPerPixel(want);
	const TrackedRt* best = nullptr;
	int best_score = 0;
	for (const auto& [f, rt]: it->second) {
		// A render target rendered as the base level of a mip chain (the scene colour that a bloom pyramid is built from) still holds the
		// scene in level 0; consumers read level 0 of the T#.
		if (!rt.tex || rt.tex.width != w || rt.tex.height != h || rt.tex.textureType != MTLTextureType2D) continue;
		const int score = rt.tex.pixelFormat == want ? 4 : (want_bpp != 0 && BytesPerPixel(rt.tex.pixelFormat) == want_bpp ? 3 : 0);
		if (score > best_score || (score == best_score && score > 0 && best != nullptr && rt.sequence > best->sequence)) {
			best = &rt;
			best_score = score;
		}
	}
	return best != nullptr ? best->tex : nil;
}

static bool IsLinearRenderTargetAddress(uint64_t addr) {
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	return s_render_target_addresses.find(addr) != s_render_target_addresses.end();
}

void* MetalRenderer::GetRenderTextureForFormat(uint32_t format) const {
	const auto it = s_rt_by_format.find(format);
	return it != s_rt_by_format.end() ? (__bridge void*)it->second : nullptr;
}

void* MetalRenderer::GetRenderTextureForAddress(uint64_t addr) const {
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	const auto it = s_rt_by_addr.find(addr);
	if (it == s_rt_by_addr.end()) {
		return nullptr;
	}
	const TrackedRt* newest = nullptr;
	for (const auto& [format, rt]: it->second) {
		if (newest == nullptr || rt.sequence > newest->sequence) {
			newest = &rt;
		}
	}
	return newest != nullptr ? (__bridge void*)newest->tex : nullptr;
}

void* MetalRenderer::GetRenderTextureForAddressFormat(uint64_t addr, uint32_t format) const {
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	const auto it = s_rt_by_addr.find(addr);
	if (it == s_rt_by_addr.end()) {
		return nullptr;
	}
	const auto found = it->second.find(format);
	return found != it->second.end() ? (__bridge void*)found->second.tex : nullptr;
}

// KYTY_DUMP_IMG=<addr[,addr...]|all> KYTY_DUMP_IMG_TRIGGER=<file> KYTY_DUMP_IMG_PREFIX=<path prefix>: when the trigger file appears
// (consumed once) the presenter calls this, and every tracked render target / compute storage image at the listed guest addresses
// (all images of at least 200k pixels for "all", half resolution) is read back and written as <prefix>-<present>-<addr>-<rt|cs>-<w>x<h>-f<fmt>.ppm,
// with one [DumpImg] log line carrying min/max/NaN counts. Floats are shown as Reinhard + gamma. This is how the lit scene, TAA and
// tonemap inputs are compared pass by pass without a GPU trace.
static float DumpHalfToFloat(uint16_t h) {
	const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
	float          v;
	if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
	else if (exp == 31) v = man != 0 ? std::nanf("") : INFINITY;
	else v = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
	return sign != 0 ? -v : v;
}

static float DumpSmallFloat(uint32_t bits, uint32_t man_bits) {
	const uint32_t exp = bits >> man_bits, man = bits & ((1u << man_bits) - 1u);
	if (exp == 31) return man != 0 ? std::nanf("") : INFINITY;
	if (exp == 0) return std::ldexp(static_cast<float>(man), -14 - static_cast<int>(man_bits));
	return std::ldexp(1.0f + static_cast<float>(man) / static_cast<float>(1u << man_bits), static_cast<int>(exp) - 15);
}

// KYTY_PASS_TRACE_TRIGGER=<file>: a targeted frame snapshot. When the file appears (consumed once) every compute dispatch of the
// next presented frame is run to completion on its own and the float images it binds are read back: one [PassTrace] line per dispatch
// names the kernel and gives NaN/Inf counts and min/max of each image it reads (IN) and writes (OUT). The first dispatch whose OUT has
// NaN while every IN is clean is where a NaN is born.
// KYTY_LOG_ADDR=<addr[,addr...]>: every render-target pass and compute image binding at those guest addresses, with the presented-frame counter.
static bool AddrLogWanted(uint64_t addr) {
	static const std::vector<uint64_t> s_list = [] {
		std::vector<uint64_t> v;
		const char* value = KYTY_ENV("KYTY_LOG_ADDR");
		while (value != nullptr && *value != '\0') {
			char* end = nullptr;
			const uint64_t a = std::strtoull(value, &end, 0);
			if (end == value) break;
			if (a != 0) v.push_back(a);
			value = *end == ',' ? end + 1 : nullptr;
		}
		return v;
	}();
	return !s_list.empty() && std::find(s_list.begin(), s_list.end(), addr) != s_list.end();
}

struct PassTraceItem {
	uint64_t       addr;
	id<MTLTexture> tex;
	bool           store;
	uint32_t       res;
	const char*    via; // which lookup produced the texture (compute image binding)
};
static std::vector<PassTraceItem> s_pass_items;
// KYTY_PASS_TRACE_CS=<hash>: every dispatch of that kernel is traced (inputs and outputs read back), in any frame.
static bool PassTraceCsFilter() {
	static const uint64_t s_hash = KYTY_ENV("KYTY_PASS_TRACE_CS") ? std::strtoull(KYTY_ENV("KYTY_PASS_TRACE_CS"), nullptr, 0) : 0ull;
	return s_hash != 0 && s_alloc_cs_hash == s_hash;
}

static bool PassTraceCsBuffers() {
	static const bool on = KYTY_ENV("KYTY_PASS_TRACE_CSBUF") != nullptr;
	static const uint32_t limit = KYTY_ENV("KYTY_PASS_TRACE_CSBUF_N") ?
	    std::strtoul(KYTY_ENV("KYTY_PASS_TRACE_CSBUF_N"), nullptr, 0) : 16u;
	static uint32_t seen = 0;
	return on && PassTraceCsFilter() && seen++ < limit;
}

// KYTY_TRACE_CS_WORD=<hash>,<buffer slot>,<byte offset>. Compare the CPU-visible
// bytes at bind time with a copy ordered on Metal's queue when GPU mode is set.
struct ComputeWordTrace {
	uint64_t id = 0, offset = 0;
	unsigned slot = 0;
};

static ComputeWordTrace PrepareComputeWordTrace(uint64_t shader, const ShaderComputeInputInfo& info) {
	struct Options { unsigned long long shader = 0, offset = 0; unsigned slot = 0; bool gpu = false; };
	static const Options options = [] {
		Options out;
		if (const char* value = KYTY_ENV("KYTY_TRACE_CS_WORD")) {
			if (std::sscanf(value, "%llx,%u,%llu", &out.shader, &out.slot, &out.offset) != 3 ||
			    out.slot >= 64 || out.offset % 4 != 0) return Options {};
			out.gpu = KYTY_ENV("KYTY_TRACE_CS_WORD_GPU") != nullptr;
		}
		return out;
	}();
	if (options.shader == 0 || shader != options.shader || !info.stage.resources ||
	    options.slot >= info.stage.resources->buffers.size()) return {};
	const auto& desc = info.stage.resources->buffers[options.slot];
	const uint64_t address = (uint64_t(desc.dwords[1] & 0xffff) << 32) | desc.dwords[0];
	const uint64_t size = VsharpBytes(desc.dwords);
	if (address == 0 || options.offset > size || size - options.offset < 16) return {};
	static uint64_t sequence = 0;
	if (sequence >= 1024) return {};
	const uint64_t sequence_id = ++sequence;
	if (!options.gpu) return {sequence_id, options.offset, options.slot};
	const auto source = MetalBufferManager::Instance().GetBufferForGuestRange(address, size);
	if (!source.IsValid() || source.offset > source.buffer.length ||
	    options.offset + 16 > source.buffer.length - source.offset) return {};
	auto& context = MetalContext::Instance();
	id<MTLBuffer> copy = KytyNewBuffer(context.GetDevice(), 16, MTLResourceStorageModeShared, __LINE__);
	if (copy == nil) return {};
	context.EndCurrentEncoder();
	id<MTLCommandBuffer> command = context.GetCurrentCommandBuffer();
	id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
	if (encoder == nil) return {};
	OrderBegin(encoder);
	[encoder copyFromBuffer:source.buffer sourceOffset:source.offset + options.offset
	              toBuffer:copy destinationOffset:0 size:16];
	OrderEnd(encoder);
	[encoder endEncoding];
	const uint64_t gpu_address = source.gpu_addr;
	MetalContext::Instance().RequireHostCompletionForLabelTail();
	[command addCompletedHandler:^(id<MTLCommandBuffer> done) {
		if (done.status != MTLCommandBufferStatusCompleted) return;
		uint32_t words[4];
		std::memcpy(words, copy.contents, sizeof(words));
		std::fprintf(stderr, "[CsWordGPU] id=%llu guest=%llx gpu=%llx words=%08x,%08x,%08x,%08x\n",
		             (unsigned long long)sequence_id, (unsigned long long)(address + options.offset),
		             (unsigned long long)gpu_address, words[0], words[1], words[2], words[3]);
	}];
	context.CommitCommandBuffer(false);
	return {sequence_id, options.offset, options.slot};
}

// KYTY_PASS_TRACE_CS=<hash>[,<hash>...]: the first 16 dispatches of each listed kernel are traced the same way at any flip (a LUT
// builder runs once, long before a triggered frame), with the first dwords of its buffers. KYTY_PASS_TRACE_DUMP=<dir> also writes the
// 3D volumes such a dispatch reads and writes as raw texels: <dir>/cs<hash>_<n>_<IN|OUT>_r<res>_<addr>_<w>x<h>x<d>_f<pixel format>.raw.
static bool s_pass_force = false;
static bool PassTraceForcedKernel(uint64_t hash, uint64_t guest_hash) {
	static const std::vector<uint64_t> s_list = [] {
		std::vector<uint64_t> list;
		for (const char* p = KYTY_ENV("KYTY_PASS_TRACE_CS"); p != nullptr && *p != '\0';) {
			char* end = nullptr;
			const uint64_t v = std::strtoull(p, &end, 16);
			if (end == p) break;
			list.push_back(v);
			p = *end == ',' ? end + 1 : end;
		}
		return list;
	}();
	static const uint64_t first_flip = [] {
		const char* value = KYTY_ENV("KYTY_PASS_TRACE_CS_MIN_FLIP");
		return value ? std::strtoull(value, nullptr, 10) : 0ull;
	}();
	static std::map<uint64_t, uint32_t> s_seen;
	return !s_list.empty() && (std::find(s_list.begin(), s_list.end(), hash) != s_list.end() ||
	                           std::find(s_list.begin(), s_list.end(), guest_hash) != s_list.end()) &&
	       Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed) >= first_flip &&
	       s_seen[hash]++ < 16;
}

// KYTY_MSL_NAN_TRACE=<hash>[,<hash>...]: guest shader hashes whose float results are checked for NaN (pixel: first id into the colour output;
// compute: first id into a debug buffer, printed as [NanTrace] in a traced frame).
static bool NanTraceCs(uint64_t hash) {
	static const std::vector<uint64_t> list = [] {
		std::vector<uint64_t> v;
		if (const char* trace = KYTY_ENV("KYTY_MSL_NAN_TRACE")) {
			for (const char* p = trace; *p != '\0';) {
				char*          end = nullptr;
				const uint64_t h   = std::strtoull(p, &end, 0);
				if (end == p) break;
				v.push_back(h);
				p = *end == ',' ? end + 1 : end;
			}
		}
		return v;
	}();
	return std::find(list.begin(), list.end(), hash) != list.end();
}

static bool PassTraceActive() {
	if (s_pass_force) return true;
	static const char* s_trigger = KYTY_ENV("KYTY_PASS_TRACE_TRIGGER");
	if (s_trigger == nullptr || *s_trigger == '\0') return false;
	static uint64_t s_frame = ~0ull;
	static uint64_t s_count = 0;
	// A present can split a guest render sequence. Capture consecutive flips so
	// a clear before the lighting passes is not outside the diagnostic window.
	static const uint64_t s_span = [] {
		const char* value = KYTY_ENV("KYTY_PASS_TRACE_FLIPS");
		return std::clamp<uint64_t>(value ? std::strtoull(value, nullptr, 10) : 1u, 1u, 16u);
	}();
	const uint64_t  flip    = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	if (s_frame != ~0ull && flip >= s_frame && flip - s_frame < s_span) return true;
	if (s_frame != ~0ull) {
		std::fprintf(stderr, "[PassTrace] end frame flip=%llu dispatches=%llu\n", static_cast<unsigned long long>(s_frame), static_cast<unsigned long long>(s_count));
		s_frame = ~0ull;
	}
	// The trigger file is polled once per flip (or every 200 ms while flips stall): a remove() per draw / dispatch cost about a
	// third of the GPU thread (lstat in the profile) whenever KYTY_PASS_TRACE_TRIGGER was set, which every scripted run does.
	static uint64_t s_polled_flip = ~0ull;
	static auto     s_polled_at   = std::chrono::steady_clock::time_point {};
	const auto      now           = std::chrono::steady_clock::now();
	if (flip == s_polled_flip && now - s_polled_at < std::chrono::milliseconds(200)) return false;
	s_polled_flip = flip;
	s_polled_at   = now;
	if (std::remove(s_trigger) == 0) {
		s_frame = flip;
		s_count = 0;
		s_pass_items.clear();
		std::fprintf(stderr, "[PassTrace] begin frame flip=%llu\n", static_cast<unsigned long long>(flip));
		return true;
	}
	return false;
}

// KYTY_PASS_TRACE_SENTINEL=1: in a traced frame every float colour target starts each draw filled with (1024, 0.5, 0.5, 1), and the trace of
// the draw reports how many pixels still hold that value ("untouched"): the coverage of the draw, told apart from stale memory. The frame's
// later passes see the sentinel instead of what the game had there, so only use it to read per-draw coverage.
static bool PassTraceSentinel() {
	static const bool s_on = KYTY_ENV("KYTY_PASS_TRACE_SENTINEL") != nullptr;
	return s_on && PassTraceActive();
}

// KYTY_PASS_TRACE_FRAGS=1 (or the sentinel mode): every traced draw reports "FRAGS n", the samples it wrote (occlusion counting).
static bool PassTraceFrags() {
	static const bool s_on = KYTY_ENV("KYTY_PASS_TRACE_FRAGS") != nullptr || KYTY_ENV("KYTY_PASS_TRACE_SENTINEL") != nullptr;
	return s_on && PassTraceActive();
}

static void PassTraceNote(uint64_t addr, id<MTLTexture> tex, bool store, uint32_t res, const char* via = "") {
	if (tex == nil || (tex.textureType != MTLTextureType2D && tex.textureType != MTLTextureType3D) || !(PassTraceActive() || PassTraceCsFilter())) return;
	for (const auto& it: s_pass_items) {
		if (it.tex == tex && it.store == store) return;
	}
	s_pass_items.push_back({addr, tex, store, res, via});
}
// The binding replaced a noted image by a view of its T# level range: the trace reports what the shader really reads or writes.
// Only the item just noted for this binding: a kernel that reads level N and writes level N+1 of one texture has two items with it.
static void PassTraceRebind(id<MTLTexture> full, id<MTLTexture> view, bool store) {
	if (full == nil || view == nil || full == view) return;
	for (auto it = s_pass_items.rbegin(); it != s_pass_items.rend(); ++it) {
		if (it->tex == full && it->store == store) {
			it->tex = view;
			return;
		}
	}
}

static std::string PassTraceStatsImpl(id<MTLTexture> tex);
// KYTY_PASS_TRACE_PIXEL=u,v[/u,v...] (fractions; ';' also separates of the image size): every traced image also reports its texel there ("px=" list), so one
// screen position can be followed through the passes of a frame (G-buffer, lighting, HDR, tonemap) whatever the image sizes.
static const std::vector<std::pair<float, float>>& PassTracePixels() {
	static const std::vector<std::pair<float, float>> s_px = [] {
		std::vector<std::pair<float, float>> v;
		for (const char* p = KYTY_ENV("KYTY_PASS_TRACE_PIXEL"); p != nullptr && *p != '\0';) {
			float u = 0, w = 0;
			int   used = 0;
			if (std::sscanf(p, "%f,%f%n", &u, &w, &used) != 2) break;
			v.emplace_back(u, w);
			p += used;
			if (*p == ';' || *p == '/') ++p;
		}
		return v;
	}();
	return s_px;
}
// The probe texels of a read-back level 0 (tightly packed rows of `row` bytes).
static std::string PassTraceProbe(MTLPixelFormat pf, const uint8_t* src, size_t w, size_t h, size_t row, size_t bpp) {
	std::string out;
	for (const auto& [u, v]: PassTracePixels()) {
		const size_t x = std::min(w - 1, static_cast<size_t>(u * static_cast<float>(w)));
		const size_t y = std::min(h - 1, static_cast<size_t>(v * static_cast<float>(h)));
		const uint8_t* px = src + y * row + x * bpp;
		char t[160];
		if (pf == MTLPixelFormatRGBA16Float || pf == MTLPixelFormatRG16Float || pf == MTLPixelFormatR16Float) {
			float c[4] = {0, 0, 0, 0};
			for (size_t k = 0; k < bpp / 2 && k < 4; ++k) { uint16_t hv; std::memcpy(&hv, px + 2 * k, 2); c[k] = DumpHalfToFloat(hv); }
			std::snprintf(t, sizeof(t), " px(%zu,%zu)=%g,%g,%g,%g", x, y, c[0], c[1], c[2], c[3]);
		} else if (pf == MTLPixelFormatRG11B10Float) {
			uint32_t b; std::memcpy(&b, px, 4);
			std::snprintf(t, sizeof(t), " px(%zu,%zu)=%g,%g,%g", x, y, DumpSmallFloat(b & 0x7ffu, 6), DumpSmallFloat((b >> 11) & 0x7ffu, 6),
			              DumpSmallFloat((b >> 22) & 0x3ffu, 5));
		} else if (pf == MTLPixelFormatR32Float || pf == MTLPixelFormatRG32Float || pf == MTLPixelFormatRGBA32Float) {
			float c[4] = {0, 0, 0, 0};
			std::memcpy(c, px, std::min<size_t>(bpp, 16));
			std::snprintf(t, sizeof(t), " px(%zu,%zu)=%g,%g,%g,%g", x, y, c[0], c[1], c[2], c[3]);
		} else {
			std::snprintf(t, sizeof(t), " px(%zu,%zu)=", x, y);
			std::string bytes = t;
			for (size_t k = 0; k < bpp && k < 8; ++k) { char b2[8]; std::snprintf(b2, sizeof(b2), "%02x", px[k]); bytes += b2; }
			out += bytes;
			continue;
		}
		out += t;
	}
	return out;
}
// The readback buffers of a traced frame (hundreds of full-screen copies) must not pile up in the thread's autorelease pool.
static std::string PassTraceStats(id<MTLTexture> tex) {
	@autoreleasepool { return PassTraceStatsImpl(tex); }
}
// Level 0 of a 3D texture as tightly packed texels (waits for the GPU).
static bool ReadbackVolume(id<MTLTexture> tex, std::vector<uint8_t>& out) {
	const size_t bpp = BytesPerPixel(tex.pixelFormat);
	const size_t w = tex.width, h = tex.height, d = tex.depth, rowb = w * bpp;
	if (tex.textureType != MTLTextureType3D || bpp == 0 || bpp > 16 || w * h * d > (4u << 20)) return false;
	id<MTLBuffer>        b  = KytyNewBuffer(MetalContext::Instance().GetDevice(), rowb * h * d, MTLResourceStorageModeShared, __LINE__);
	id<MTLCommandBuffer> c  = [MetalContext::Instance().GetCommandQueue() commandBuffer];
	id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder];
	if (b == nil || c == nil || bl == nil) return false;
	[bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
	           toBuffer:b destinationOffset:0 destinationBytesPerRow:rowb destinationBytesPerImage:rowb * h];
	[bl endEncoding];
	KytyCommitTrackedCommandBuffer(c, "metalRenderer.mm:c#1");
	[c waitUntilCompleted];
	out.assign(static_cast<const uint8_t*>(b.contents), static_cast<const uint8_t*>(b.contents) + rowb * h * d);
	return true;
}

static std::string PassTraceStatsImpl(id<MTLTexture> tex) {
	const MTLPixelFormat pf  = tex.pixelFormat;
	const size_t         bpp = BytesPerPixel(pf);
	const size_t         w = tex.width, h = tex.height;
	const bool is_float = pf == MTLPixelFormatRGBA16Float || pf == MTLPixelFormatRG11B10Float || pf == MTLPixelFormatRG16Float ||
	                      pf == MTLPixelFormatR16Float || pf == MTLPixelFormatR32Float || pf == MTLPixelFormatRG32Float || pf == MTLPixelFormatRGBA32Float;
	if (tex.textureType != MTLTextureType2D) {
		// 3D volume (a LUT): byte range over all slices; arrays are not read.
		std::vector<uint8_t> volume;
		if (!ReadbackVolume(tex, volume)) return "3d/array " + std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(tex.depth);
		const size_t d = tex.depth, rowb = w * bpp;
		const uint8_t* bytes = volume.data();
		uint32_t lo = 255, hi = 0;
		size_t   nonzero = 0;
		for (size_t i = 0; i < rowb * h * d; ++i) { lo = std::min<uint32_t>(lo, bytes[i]); hi = std::max<uint32_t>(hi, bytes[i]); nonzero += bytes[i] != 0; }
		// The eight corner voxels (x, y, z each 0 or max) of a 4-byte volume as 10:10:10 / bytes: the axes of a colour LUT show up here.
		std::string corners;
		if (bpp == 4) {
			for (int c = 0; c < 8; ++c) {
				const size_t cx = (c & 1) ? w - 1 : 0, cy = (c & 2) ? h - 1 : 0, cz = (c & 4) ? d - 1 : 0;
				uint32_t v;
				std::memcpy(&v, bytes + ((cz * h + cy) * w + cx) * 4, 4);
				char ct[48];
				std::snprintf(ct, sizeof(ct), " [%d%d%d]=%u,%u,%u", int(c & 1), int((c >> 1) & 1), int((c >> 2) & 1), v & 0x3ffu, (v >> 10) & 0x3ffu, (v >> 20) & 0x3ffu);
				corners += ct;
			}
		}
		if (bpp == 4) {
			for (int k = 1; k <= 7; ++k) {
				const size_t cx = (w - 1) * k / 8, cy = (h - 1) * k / 8, cz = (d - 1) * k / 8;
				uint32_t v;
				std::memcpy(&v, bytes + ((cz * h + cy) * w + cx) * 4, 4);
				char ct[48];
				std::snprintf(ct, sizeof(ct), " diag%d/8=%u,%u,%u", k, v & 0x3ffu, (v >> 10) & 0x3ffu, (v >> 20) & 0x3ffu);
				corners += ct;
			}
		}
		char t[160];
		std::snprintf(t, sizeof(t), "3d %zux%zux%zu fmt-bytes min=%u max=%u nonzero=%zu/%zu first_px=%02x%02x%02x%02x last_px=%02x%02x%02x%02x", w, h, d, lo, hi, nonzero, rowb * h * d,
		              bytes[0], bytes[1], bytes[2], bytes[3], bytes[rowb * h * d - 4], bytes[rowb * h * d - 3], bytes[rowb * h * d - 2], bytes[rowb * h * d - 1]);
		return std::string(t) + " corners(x,y,z=0|max; RGB10 as r,g,b):" + corners;
	}
	if (bpp == 0 || bpp > 16 || w * h > (4u << 20)) return "n/a";
	if (!is_float) {
		// 8-bit style formats: byte range only (tells an all-black or all-white input apart).
		if (bpp > 4) return "n/a";
		id<MTLDevice>       dev  = MetalContext::Instance().GetDevice();
		id<MTLCommandQueue> que  = MetalContext::Instance().GetCommandQueue();
		const size_t        rowb = w * bpp;
		id<MTLBuffer>       b    = KytyNewBuffer(dev, rowb * h, MTLResourceStorageModeShared, __LINE__);
		id<MTLCommandBuffer> c   = [que commandBuffer];
		id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder];
		if (b == nil || c == nil || bl == nil) return "n/a";
		[bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
		           toBuffer:b destinationOffset:0 destinationBytesPerRow:rowb destinationBytesPerImage:rowb * h];
		[bl endEncoding];
		KytyCommitTrackedCommandBuffer(c, "metalRenderer.mm:c#2");
		[c waitUntilCompleted];
		const uint8_t* bytes = static_cast<const uint8_t*>(b.contents);
		uint32_t       lo = 255, hi = 0;
		for (size_t i = 0; i < rowb * h; ++i) { lo = std::min<uint32_t>(lo, bytes[i]); hi = std::max<uint32_t>(hi, bytes[i]); }
		return "bytes min=" + std::to_string(lo) + " max=" + std::to_string(hi) + PassTraceProbe(pf, bytes, w, h, rowb, bpp);
	}
	id<MTLDevice>       device = MetalContext::Instance().GetDevice();
	id<MTLCommandQueue> queue  = MetalContext::Instance().GetCommandQueue();
	const size_t        row    = w * bpp;
	id<MTLBuffer>       buf    = KytyNewBuffer(device, row * h, MTLResourceStorageModeShared, __LINE__);
	id<MTLCommandBuffer> cb    = [queue commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	if (buf == nil || cb == nil || blit == nil) return "n/a";
	[blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
	             toBuffer:buf destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h];
	[blit endEncoding];
	KytyCommitTrackedCommandBuffer(cb, "metalRenderer.mm:cb#3");
	[cb waitUntilCompleted];
	const uint8_t* src = static_cast<const uint8_t*>(buf.contents);
	double         vmin = 1e30, vmax = -1e30;
	size_t         nan_count = 0, inf_count = 0, first_nan = ~size_t(0);
	double         ch_min[3] = {1e30, 1e30, 1e30}, ch_max[3] = {-1e30, -1e30, -1e30};
	size_t         ch_nan[3] = {0, 0, 0};
	const auto     stat = [&](float v, size_t at) {
		if (std::isnan(v)) { if (nan_count++ == 0) first_nan = at; return; }
		if (std::isinf(v)) { ++inf_count; return; }
		vmin = std::min<double>(vmin, v);
		vmax = std::max<double>(vmax, v);
	};
	for (size_t y = 0; y < h; ++y) {
		for (size_t x = 0; x < w; ++x) {
			const uint8_t* px = src + y * row + x * bpp;
			const size_t   at = y * w + x;
			if (pf == MTLPixelFormatRGBA16Float) {
				for (int k = 0; k < 4; ++k) { uint16_t hv; std::memcpy(&hv, px + 2 * k, 2); stat(DumpHalfToFloat(hv), at); }
			} else if (pf == MTLPixelFormatRG16Float) {
				for (int k = 0; k < 2; ++k) { uint16_t hv; std::memcpy(&hv, px + 2 * k, 2); stat(DumpHalfToFloat(hv), at); }
			} else if (pf == MTLPixelFormatR16Float) {
				uint16_t hv; std::memcpy(&hv, px, 2); stat(DumpHalfToFloat(hv), at);
			} else if (pf == MTLPixelFormatRG11B10Float) {
				uint32_t v;
				std::memcpy(&v, px, 4);
				const float c3[3] = {DumpSmallFloat(v & 0x7ffu, 6), DumpSmallFloat((v >> 11) & 0x7ffu, 6), DumpSmallFloat((v >> 22) & 0x3ffu, 5)};
				for (int k = 0; k < 3; ++k) {
					stat(c3[k], at);
					if (std::isnan(c3[k])) { ++ch_nan[k]; } else if (!std::isinf(c3[k])) { ch_min[k] = std::min<double>(ch_min[k], c3[k]); ch_max[k] = std::max<double>(ch_max[k], c3[k]); }
				}
			} else {
				for (size_t k = 0; k < bpp / 4; ++k) { float f; std::memcpy(&f, px + 4 * k, 4); stat(f, at); }
			}
		}
	}
	// KYTY_PASS_TRACE_PAIRS=1: the most common (red, green) pairs of an RGBA16F image - the output of a KYTY_PS_PROBE=nan shader.
	std::string pairs;
	static const bool s_pairs = KYTY_ENV("KYTY_PASS_TRACE_PAIRS") != nullptr;
	if (s_pairs && pf == MTLPixelFormatRG11B10Float) {
		// The same for an RG11B10 target: the most common (red, green, blue) triples (NaN id parts of a KYTY_PS_PROBE=nan shader).
		std::map<std::array<float, 3>, size_t> tally;
		for (size_t i = 0; i < w * h; ++i) {
			uint32_t v;
			std::memcpy(&v, src + i * 4, 4);
			++tally[{DumpSmallFloat(v & 0x7ffu, 6), DumpSmallFloat((v >> 11) & 0x7ffu, 6), DumpSmallFloat((v >> 22) & 0x3ffu, 5)}];
		}
		std::vector<std::pair<size_t, std::array<float, 3>>> order;
		for (const auto& [k, v]: tally) order.push_back({v, k});
		std::sort(order.begin(), order.end(), [](const auto& l, const auto& r) { return l.first > r.first; });
		pairs = " triples:";
		for (size_t i = 0; i < order.size() && i < 6; ++i) {
			char t[80];
			std::snprintf(t, sizeof(t), " (%g,%g,%g)x%zu", order[i].second[0], order[i].second[1], order[i].second[2], order[i].first);
			pairs += t;
		}
	}
	if (s_pairs && pf == MTLPixelFormatRGBA16Float) {
		std::map<std::pair<float, float>, size_t> tally;
		for (size_t i = 0; i < w * h; ++i) {
			uint16_t a, b;
			std::memcpy(&a, src + i * 8, 2);
			std::memcpy(&b, src + i * 8 + 2, 2);
			++tally[{DumpHalfToFloat(a), DumpHalfToFloat(b)}];
		}
		std::vector<std::pair<size_t, std::pair<float, float>>> order;
		for (const auto& [k, v]: tally) order.push_back({v, k});
		std::sort(order.begin(), order.end(), [](const auto& l, const auto& r) { return l.first > r.first; });
		pairs = " pairs:";
		for (size_t i = 0; i < order.size() && i < 6; ++i) {
			char t[64];
			std::snprintf(t, sizeof(t), " (%g,%g)x%zu", order[i].second.first, order[i].second.second, order[i].first);
			pairs += t;
		}
	}
	char text[160];
	std::snprintf(text, sizeof(text), "nan=%zu inf=%zu min=%g max=%g%s", nan_count, inf_count, vmin, vmax,
	              nan_count != 0 ? (" first_nan=(" + std::to_string(first_nan % w) + "," + std::to_string(first_nan / w) + ")").c_str() : "");
	std::string untouched_text;
	if (KYTY_ENV("KYTY_PASS_TRACE_SENTINEL") != nullptr && (pf == MTLPixelFormatRG11B10Float || pf == MTLPixelFormatRGBA16Float)) {
		size_t untouched = 0;
		for (size_t y = 0; y < h; ++y) {
			for (size_t x = 0; x < w; ++x) {
				const uint8_t* px = src + y * row + x * bpp;
				float a, b;
				if (pf == MTLPixelFormatRGBA16Float) {
					uint16_t ha, hb;
					std::memcpy(&ha, px, 2);
					std::memcpy(&hb, px + 2, 2);
					a = DumpHalfToFloat(ha);
					b = DumpHalfToFloat(hb);
				} else {
					uint32_t v;
					std::memcpy(&v, px, 4);
					a = DumpSmallFloat(v & 0x7ffu, 6);
					b = DumpSmallFloat((v >> 11) & 0x7ffu, 6);
				}
				untouched += a == 1024.0f && b == 0.5f;
			}
		}
		char u[48];
		std::snprintf(u, sizeof(u), " untouched=%zu", untouched);
		untouched_text = u;
	}
	// The smallest mip levels of a mipped float image (the luminance pyramid of the auto exposure ends in a 1x1 level): their values.
	std::string mips;
	if (tex.mipmapLevelCount > 1 && (pf == MTLPixelFormatRG11B10Float || pf == MTLPixelFormatRGBA16Float)) {
		for (NSUInteger lvl = tex.mipmapLevelCount - 1; lvl >= 1 && lvl + 3 >= tex.mipmapLevelCount; --lvl) {
			const size_t lw = std::max<size_t>(1, w >> lvl), lh = std::max<size_t>(1, h >> lvl), lrow = lw * bpp;
			id<MTLBuffer>        lb = [device newBufferWithLength:lrow * lh options:MTLResourceStorageModeShared];
			id<MTLCommandBuffer> lc = [queue commandBuffer];
			id<MTLBlitCommandEncoder> lbl = [lc blitCommandEncoder];
			if (lb == nil || lc == nil || lbl == nil) break;
			[lbl copyFromTexture:tex sourceSlice:0 sourceLevel:lvl sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(lw, lh, 1)
			            toBuffer:lb destinationOffset:0 destinationBytesPerRow:lrow destinationBytesPerImage:lrow * lh];
			[lbl endEncoding];
			KytyCommitTrackedCommandBuffer(lc, "metalRenderer.mm:lc#4");
			[lc waitUntilCompleted];
			const uint8_t* lp = static_cast<const uint8_t*>(lb.contents);
			double sum[3] = {0, 0, 0};
			size_t cnt = 0;
			for (size_t i = 0; i < lw * lh; ++i) {
				float c3[3];
				if (pf == MTLPixelFormatRG11B10Float) {
					uint32_t v;
					std::memcpy(&v, lp + i * 4, 4);
					c3[0] = DumpSmallFloat(v & 0x7ffu, 6); c3[1] = DumpSmallFloat((v >> 11) & 0x7ffu, 6); c3[2] = DumpSmallFloat((v >> 22) & 0x3ffu, 5);
				} else {
					for (int k = 0; k < 3; ++k) { uint16_t hv; std::memcpy(&hv, lp + i * 8 + 2 * k, 2); c3[k] = DumpHalfToFloat(hv); }
				}
				for (int k = 0; k < 3; ++k) sum[k] += std::isfinite(c3[k]) ? c3[k] : 0.0;
				++cnt;
			}
			char mt[120];
			std::snprintf(mt, sizeof(mt), " mip%lu(%zux%zu)avg=(%g,%g,%g)", static_cast<unsigned long>(lvl), lw, lh, sum[0] / cnt, sum[1] / cnt, sum[2] / cnt);
			mips += mt;
		}
	}
	// KYTY_PASS_TRACE_SAT=<v>: float colour images also report how many texels have a colour channel >= v, their bounding box, a 4x4
	// grid of their counts and the first one's value (is a saturated region the sun, a light, or a block of garbage?).
	std::string sat;
	static const float s_sat = KYTY_ENV("KYTY_PASS_TRACE_SAT") != nullptr ? std::strtof(KYTY_ENV("KYTY_PASS_TRACE_SAT"), nullptr) : 0.0f;
	if (s_sat > 0.0f && (pf == MTLPixelFormatRG11B10Float || pf == MTLPixelFormatRGBA16Float)) {
		size_t n = 0, x0 = w, y0 = h, x1 = 0, y1 = 0, grid[16] = {};
		float  first[3] = {0, 0, 0};
		for (size_t y = 0; y < h; ++y) {
			for (size_t x = 0; x < w; ++x) {
				const uint8_t* px = src + y * row + x * bpp;
				float c3[3];
				if (pf == MTLPixelFormatRG11B10Float) {
					uint32_t v;
					std::memcpy(&v, px, 4);
					c3[0] = DumpSmallFloat(v & 0x7ffu, 6); c3[1] = DumpSmallFloat((v >> 11) & 0x7ffu, 6); c3[2] = DumpSmallFloat((v >> 22) & 0x3ffu, 5);
				} else {
					for (int k = 0; k < 3; ++k) { uint16_t hv; std::memcpy(&hv, px + 2 * k, 2); c3[k] = DumpHalfToFloat(hv); }
				}
				if (!(c3[0] >= s_sat || c3[1] >= s_sat || c3[2] >= s_sat)) continue;
				if (n++ == 0) std::memcpy(first, c3, sizeof(first));
				x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
				++grid[(y * 4 / h) * 4 + x * 4 / w];
			}
		}
		if (n != 0) {
			char t[200];
			std::snprintf(t, sizeof(t), " sat=%zu box=(%zu,%zu)-(%zu,%zu) first=%g,%g,%g grid=", n, x0, y0, x1, y1, first[0], first[1], first[2]);
			sat = t;
			for (int i = 0; i < 16; ++i) sat += std::to_string(grid[i]) + (i == 15 ? "" : i % 4 == 3 ? "/" : ",");
		}
	}
	std::string channels;
	if (pf == MTLPixelFormatRG11B10Float && KYTY_ENV("KYTY_PASS_TRACE_CHANNELS") != nullptr) {
		char t[200];
		std::snprintf(t, sizeof(t), " ch0=[%g,%g]n%zu ch1=[%g,%g]n%zu ch2=[%g,%g]n%zu", ch_min[0], ch_max[0], ch_nan[0], ch_min[1], ch_max[1], ch_nan[1], ch_min[2], ch_max[2], ch_nan[2]);
		channels = t;
	}
	return std::string(text) + untouched_text + pairs + sat + channels + PassTraceProbe(pf, src, w, h, row, bpp);
}

// After a dispatch: finish the GPU work so far, then report the images the dispatch bound.
// Fixed-function state of the draw being recorded (pass trace only): depth/stencil test, blend, target mask, viewport and scissors.
static std::string s_trace_state;
static uint64_t    s_trace_indirect_addr = 0, s_trace_instances = 0; // draw arguments written by the GPU (DrawIndirect), and the CPU-side instance count otherwise
static uint64_t    s_trace_count_addr = 0;                           // GPU-written draw count of a multi-draw (0: single indirect draw)
static uint32_t    s_trace_max_count = 0, s_trace_stride = 0;
static void PassTraceNoteDrawState(const HW::Context& context, uint32_t prim, uint32_t count) {
	if (!PassTraceActive()) return;
	const auto& dc = context.GetDepthControl();
	const auto& sm = context.GetStencilMask();
	const auto& sv = context.GetScreenViewport();
	const auto& vp = sv.viewports[0];
	const auto& bc = context.GetBlendControl(0);
	const auto& mc = context.GetModeControl();
	char t[520];
	std::snprintf(t, sizeof(t), " | ST cbm=%u rop=%x shm=%x cull=%d%d face=%d prim=%u cnt=%u z=%d/%d/%u st=%d/%u/%u ref=%u msk=%u blend=%d(%u,%u,%u) tmask=%x vp=(%g,%g,%g,%g) vps=%d,%d,%d,%d gen=%d,%d,%d,%d scr=%d,%d,%d,%d",
	              static_cast<unsigned>(context.GetColorControl().mode), static_cast<unsigned>(context.GetColorControl().op),
	              static_cast<unsigned>(context.GetShaderRegisters().m_cbShaderMask),
	              mc.cull_front ? 1 : 0, mc.cull_back ? 1 : 0, mc.face ? 1 : 0, prim, count, dc.z_enable ? 1 : 0, dc.z_write_enable ? 1 : 0, static_cast<unsigned>(dc.zfunc), dc.stencil_enable ? 1 : 0, static_cast<unsigned>(dc.stencilfunc),
	              static_cast<unsigned>(dc.stencilfunc_bf), static_cast<unsigned>(sm.stencil_testval), static_cast<unsigned>(sm.stencil_mask), bc.enable ? 1 : 0,
	              static_cast<unsigned>(bc.color_srcblend), static_cast<unsigned>(bc.color_destblend), static_cast<unsigned>(bc.color_comb_fcn), context.GetRenderTargetMask(),
	              vp.xscale, vp.xoffset, vp.yscale, vp.yoffset, vp.viewport_scissor_left, vp.viewport_scissor_top, vp.viewport_scissor_right, vp.viewport_scissor_bottom,
	              sv.generic_scissor_left, sv.generic_scissor_top, sv.generic_scissor_right, sv.generic_scissor_bottom, sv.screen_scissor_left, sv.screen_scissor_top,
	              sv.screen_scissor_right, sv.screen_scissor_bottom);
	s_trace_state = t;
}

// Submission of the draw / dispatch being recorded (the guest command processor's submit id): tells the graphics queue from the async compute queues in a trace.
static uint64_t s_trace_submit_id = 0;
static uint64_t s_trace_gcs_hash = 0; // guest hash of the traced kernel (the Vulkan reference trace prints guest hashes)
static void PassTraceReport(uint64_t cs_hash, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz,
                            id<MTLBuffer> indirect_args = nil) {
	if (!(PassTraceActive() || PassTraceCsFilter()) || (s_pass_items.empty() && !indirect_args)) { s_pass_items.clear(); return; }
	static uint64_t s_n = 0;
	// Split-op may have left no current buffer. An explicit queue fence must
	// exist before commit-and-wait; WaitUntilIdle alone is a no-op in that case.
	(void)MetalContext::Instance().GetCurrentCommandBuffer();
	MetalContext::Instance().CommitCommandBuffer(true);
	std::string line;
	if (indirect_args) {
		// Split-op diagnostics may already have committed without waiting.
		// CPU reads here are observational only and follow a queue completion.
		const auto* args = static_cast<const uint32_t*>(indirect_args.contents);
		gx = args[0]; gy = args[1]; gz = args[2];
		char raw[128];
		std::snprintf(raw, sizeof(raw), " | INDIRECT raw=%ux%ux%u", args[4], args[5], args[6]);
		line += raw;
	}
	static const char* s_dump_dir = KYTY_ENV("KYTY_PASS_TRACE_DUMP");
	for (const auto& it: s_pass_items) {
		char head[160];
		std::snprintf(head, sizeof(head), " | %s r%u 0x%llx %lux%lu f%d via=%s @%p ", it.store ? "OUT" : "IN", it.res, static_cast<unsigned long long>(it.addr),
		              static_cast<unsigned long>(it.tex.width), static_cast<unsigned long>(it.tex.height), static_cast<int>(it.tex.pixelFormat), it.via,
		              (__bridge void*)it.tex);
		line += head + PassTraceStats(it.tex);
		std::vector<uint8_t> volume;
		if (s_dump_dir != nullptr && s_pass_force && ReadbackVolume(it.tex, volume)) {
			char path[512];
			std::snprintf(path, sizeof(path), "%s/cs%016llx_%llu_%s_r%u_%llx_%lux%lux%lu_f%d.raw", s_dump_dir, static_cast<unsigned long long>(cs_hash),
			              static_cast<unsigned long long>(s_n), it.store ? "OUT" : "IN", it.res, static_cast<unsigned long long>(it.addr),
			              static_cast<unsigned long>(it.tex.width), static_cast<unsigned long>(it.tex.height), static_cast<unsigned long>(it.tex.depth),
			              static_cast<int>(it.tex.pixelFormat));
			if (FILE* f = std::fopen(path, "wb")) {
				std::fwrite(volume.data(), 1, volume.size(), f);
				std::fclose(f);
			}
		}
	}
	s_pass_items.clear();
	std::fprintf(stderr, "[PassTrace] n=%llu cs=0x%016llx gcs=0x%016llx sub=%llu grp=%ux%ux%u loc=%ux%ux%u%s\n", static_cast<unsigned long long>(s_n++),
	             static_cast<unsigned long long>(cs_hash), static_cast<unsigned long long>(s_trace_gcs_hash), static_cast<unsigned long long>(s_trace_submit_id), gx, gy, gz, lx, ly, lz, line.c_str());
}

static uint64_t s_trace_vs_hash = 0, s_trace_ps_hash = 0, s_trace_gps_hash = 0;
struct TraceInput {
	id<MTLTexture> tex;
	uint32_t       slot;
	uint64_t       addr; // guest address of the T# (0 when unknown)
	uint32_t       w, h, tfmt, tile; // what the T# declared
};
static std::vector<TraceInput> s_trace_draw_inputs; // textures of the current draw's pixel stage
struct TraceBuf {
	uint32_t       index;
	id<MTLBuffer>  buf;
	NSUInteger     offset;
	uint32_t       size; // bytes the shader may read (its sizes[] entry)
};
static std::vector<TraceBuf> s_trace_draw_bufs; // buffers of the current draw's pixel stage
static std::vector<TraceBuf> s_trace_vs_bufs;   // buffers of the current draw's vertex stage

// KYTY_PASS_TRACE_TRIGGER also runs every draw of the traced frame as a render pass of its own and reports the float render targets
// it wrote ([PassTrace] draw ...).
// KYTY_MEM_LOG: Metal allocation growth attributed to the draw / dispatch that was being recorded (device.currentAllocatedSize before
// and after; the positive part is summed per shader pair). The top entries are printed in the memory log line.
static std::map<std::tuple<int, uint64_t, uint64_t>, uint64_t> s_alloc_by_site;
static std::mutex s_alloc_mutex;
struct AllocProbe {
	int      kind;
	uint64_t before = 0;
	explicit AllocProbe(int k): kind(k) {
		static const bool s_on = KYTY_ENV("KYTY_MEM_LOG") != nullptr;
		if (s_on) before = [MetalContext::Instance().GetDevice() currentAllocatedSize];
	}
	~AllocProbe() {
		if (before == 0) return;
		const uint64_t after = [MetalContext::Instance().GetDevice() currentAllocatedSize];
		if (after <= before) return;
		std::lock_guard<std::mutex> lock(s_alloc_mutex);
		s_alloc_by_site[{kind, kind == 2 ? s_alloc_cs_hash : s_trace_vs_hash, kind == 2 ? 0 : s_trace_ps_hash}] += after - before;
	}
};

// Polygon offset and the blend constant, as the Vulkan path sets them per draw (renderDraw.cpp): the Metal rasterizer state only
// carried the enable bit (constant 0, slope 0) and the blend colour was never set (CONSTANT_COLOR factors blended with zero).
// KYTY_NO_GUEST_DEPTH_BIAS=1 / KYTY_NO_GUEST_BLEND_COLOR=1 revert them.
static void ApplyGuestDepthBiasAndBlendColor(const HW::Context& context, MetalRasterizerState& rasterizer) {
	static const bool s_no_bias  = KYTY_ENV("KYTY_NO_GUEST_DEPTH_BIAS") != nullptr;
	static const bool s_no_color = KYTY_ENV("KYTY_NO_GUEST_BLEND_COLOR") != nullptr;
	const auto& mode = context.GetModeControl();
	const auto& poly = context.GetPolyOffset();
	const bool  use_front = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back  = mode.poly_offset_back_enable && !mode.cull_back;
	rasterizer.depth_bias_enable = !s_no_bias && (use_front || use_back);
	if (rasterizer.depth_bias_enable) {
		// Metal attachments here are Depth32Float: the guest constant is used as is (the Vulkan path's
		// ConvertPolygonOffsetConstantFactor does the same for float host formats), with the Apple factor of 2 on float guest depth.
		const float apple_scale       = poly.db_is_float_fmt ? 2.0f : 1.0f;
		rasterizer.depth_bias_constant = (use_front ? poly.front_offset : poly.back_offset) * apple_scale;
		rasterizer.depth_bias_slope    = (use_front ? poly.front_scale : poly.back_scale) / 16.0f * apple_scale;
		rasterizer.depth_bias_clamp    = poly.clamp;
	}
	if (!s_no_color) {
		const auto& c = context.GetBlendColor();
		MetalDrawExecutor::Instance().SetBlendColor(c.red, c.green, c.blue, c.alpha);
	}
}

struct DrawPassTrace {
	~DrawPassTrace() {
		if (!PassTraceActive() || MetalContext::Instance().GetActiveRenderEncoder() == nil) return;
		const MetalRenderPassDesc desc = MetalDrawExecutor::Instance().LastRenderPassDesc();
		MetalDrawExecutor::Instance().EndRenderPass();
		MetalContext::Instance().CommitCommandBuffer(true);
		static uint64_t s_n = 0;
		std::string     line;
		if (PassTraceFrags()) {
			// Samples that passed the depth / stencil tests and were not discarded (blend-independent coverage of the draw).
			char frags[40];
			std::snprintf(frags, sizeof(frags), " | FRAGS %llu", static_cast<unsigned long long>(MetalDrawExecutor::Instance().LastPassVisibleSamples()));
			line += frags;
		}
		for (uint32_t i = 0; i < desc.color_attachment_count; ++i) {
			id<MTLTexture> tex = desc.color_attachments[i].texture;
			if (tex == nil) continue;
			uint64_t addr = 0;
			{
				std::lock_guard<std::mutex> lock(s_render_target_mutex);
				for (const auto& [a, by_format]: s_rt_by_addr) {
					for (const auto& [format, rt]: by_format) {
						if (rt.tex == tex) addr = a;
					}
				}
			}
			char head[160];
			std::snprintf(head, sizeof(head), " | RT%u 0x%llx %lux%lu f%d lvl%u @%p load=%d ", i, static_cast<unsigned long long>(addr),
			              static_cast<unsigned long>(tex.width), static_cast<unsigned long>(tex.height), static_cast<int>(tex.pixelFormat),
			              desc.color_attachments[i].level, (__bridge void*)tex, static_cast<int>(desc.color_attachments[i].load_action));
			line += head + PassTraceStats(tex);
		}
		if (desc.has_depth && desc.depth_attachment.texture != nil) {
			// The depth surface of the pass: its guest address (the compute registry knows the depth surfaces), how the pass began and what it holds after.
			id<MTLTexture> dtex = desc.depth_attachment.texture;
			uint64_t       daddr = 0;
			{
				std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
				for (const auto& [a, e]: s_cs_storage)
					if (e.tex == dtex) daddr = a;
			}
			char head[160];
			std::snprintf(head, sizeof(head), " | DS 0x%llx %lux%lu f%d @%p load=%d ", static_cast<unsigned long long>(daddr), static_cast<unsigned long>(dtex.width),
			              static_cast<unsigned long>(dtex.height), static_cast<int>(dtex.pixelFormat), (__bridge void*)dtex,
			              static_cast<int>(desc.depth_attachment.load_action));
			line += head + PassTraceStats(dtex);
		}
		std::fprintf(stderr, "[PassTrace] draw n=%llu vs=0x%016llx ps=0x%016llx gps=0x%016llx sub=%llu%s\n", static_cast<unsigned long long>(s_n++),
		             static_cast<unsigned long long>(s_trace_vs_hash), static_cast<unsigned long long>(s_trace_ps_hash),
		             static_cast<unsigned long long>(s_trace_gps_hash), static_cast<unsigned long long>(s_trace_submit_id), (line + s_trace_state).c_str());
		s_trace_state.clear();
		if (s_trace_indirect_addr != 0) {
			// The draw reads its arguments on the GPU: the values the producer wrote by now (vertex count, instance count, first vertex, first instance).
			const uint32_t* a = reinterpret_cast<const uint32_t*>(s_trace_indirect_addr);
			std::fprintf(stderr, "[PassTrace]   INDIRECT draw n=%llu args@0x%llx=[%u,%u,%u,%u] count@0x%llx=%u max=%u stride=%u\n", static_cast<unsigned long long>(s_n - 1),
			             static_cast<unsigned long long>(s_trace_indirect_addr), a[0], a[1], a[2], a[3], static_cast<unsigned long long>(s_trace_count_addr),
			             s_trace_count_addr != 0 ? *reinterpret_cast<const uint32_t*>(s_trace_count_addr) : 0u, s_trace_max_count, s_trace_stride);
		} else if (s_trace_instances > 1) {
			std::fprintf(stderr, "[PassTrace]   INSTANCES draw n=%llu count=%llu\n", static_cast<unsigned long long>(s_n - 1), static_cast<unsigned long long>(s_trace_instances));
		}
		s_trace_indirect_addr = 0;
		s_trace_instances = 0;
		s_trace_count_addr = 0;
		// The first draws whose output holds NaN also report the float images their pixel stage samples.
		static uint32_t s_input_reports = 0;
		// KYTY_PASS_TRACE_INPUTS=<ps hash>[,<ps hash>...], or "all" (every draw of the traced frame), or "size:<w>x<h>" (the draws
		// whose trace line names an image of that size, e.g. size:1920x1080 for the UI passes)
		static const std::vector<uint64_t> s_inputs_ps = [] {
			std::vector<uint64_t> list;
			for (const char* p = KYTY_ENV("KYTY_PASS_TRACE_INPUTS"); p != nullptr && *p != '\0';) {
				char* end = nullptr;
				const uint64_t v = std::strtoull(p, &end, 0);
				if (end == p) break;
				list.push_back(v);
				p = *end == ',' ? end + 1 : end;
			}
			return list;
		}();
		static const std::string s_inputs_mode = KYTY_ENV("KYTY_PASS_TRACE_INPUTS") != nullptr ? KYTY_ENV("KYTY_PASS_TRACE_INPUTS") : "";
		const bool inputs_wanted = s_inputs_mode == "all" ||
		    (s_inputs_mode.starts_with("size:") && line.find(" " + s_inputs_mode.substr(5) + " ") != std::string::npos) ||
		    std::find(s_inputs_ps.begin(), s_inputs_ps.end(), s_trace_ps_hash) != s_inputs_ps.end();
		if (inputs_wanted || line.find("nan=") != std::string::npos) {
			bool has_nan = false;
			for (size_t at = line.find("nan="); at != std::string::npos; at = line.find("nan=", at + 4)) has_nan |= line[at + 4] != '0' || (line[at + 5] != ' ');
			if (inputs_wanted || (has_nan && s_input_reports < 8)) {
				++s_input_reports;
				std::string in_line;
				for (const auto& in: s_trace_draw_inputs) {
					const id<MTLTexture> tex = in.tex;
					const uint32_t       slot = in.slot;
					uint64_t addr = in.addr;
					{
						std::lock_guard<std::mutex> lock(s_render_target_mutex);
						for (const auto& [a, by_format]: s_rt_by_addr)
							for (const auto& [format, rt]: by_format)
								if (rt.tex == tex) addr = a;
					}
					if (addr == 0) {
						std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
						for (const auto& [a, e]: s_cs_storage)
							if (e.tex == tex) addr = a;
					}
					char head[256];
					std::snprintf(head, sizeof(head), "\n[PassTrace]   IN slot%u 0x%llx %lux%lu f%d @%p | T# %ux%u tfmt=%u tile=%u | ", slot, static_cast<unsigned long long>(addr),
					              static_cast<unsigned long>(tex.width), static_cast<unsigned long>(tex.height), static_cast<int>(tex.pixelFormat), (__bridge void*)tex,
					              in.w, in.h, in.tfmt, in.tile);
					in_line += head + PassTraceStats(tex);
					uint64_t writer_flip = 0;
					if (id<MTLTexture> writer = LastGpuWriterTexture(addr, &writer_flip)) {
						char writer_info[200];
						std::snprintf(writer_info, sizeof(writer_info), " | writer=%p %lux%lu f%lu flip=%llu", (__bridge void*)writer,
						              (unsigned long)writer.width, (unsigned long)writer.height, (unsigned long)writer.pixelFormat,
						              (unsigned long long)writer_flip);
						in_line += writer_info;
					}
				}
				std::fprintf(stderr, "[PassTrace]   inputs of draw n=%llu:%s\n", static_cast<unsigned long long>(s_n - 1), in_line.c_str());
				if (inputs_wanted) {
					for (const auto& b: s_trace_draw_bufs) {
						if (b.buf == nil) continue;
						const uint32_t* dw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([b.buf contents]) + b.offset);
						const size_t    avail = b.offset < b.buf.length ? (b.buf.length - b.offset) / 4 : 0;
						std::string     text;
						for (size_t k = 0; k < std::min<size_t>(avail, 160); ++k) {
							float f;
							std::memcpy(&f, &dw[k], 4);
							char t[48];
							std::snprintf(t, sizeof(t), "%s[%zx]=%08x(%g)", (k % 8) == 0 ? "\n[PassTrace]       " : " ", k, dw[k], f);
							text += t;
						}
						std::fprintf(stderr, "[PassTrace]   BUF%u size=%u avail=%zu dwords:%s\n", b.index, b.size, avail * 4, text.c_str());
					}
					for (const auto& b: s_trace_vs_bufs) {
						if (b.buf == nil) continue;
						const uint32_t* dw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([b.buf contents]) + b.offset);
						const size_t    avail = b.offset < b.buf.length ? (b.buf.length - b.offset) / 4 : 0;
						std::string     text;
						for (size_t k = 0; k < std::min<size_t>(avail, 48); ++k) {
							float f;
							std::memcpy(&f, &dw[k], 4);
							char t[48];
							std::snprintf(t, sizeof(t), "%s[%zx]=%08x(%g)", (k % 8) == 0 ? "\n[PassTrace]       " : " ", k, dw[k], f);
							text += t;
						}
						std::fprintf(stderr, "[PassTrace]   VBUF%u size=%u avail=%zu dwords:%s\n", b.index, b.size, avail * 4, text.c_str());
					}
				}
			}
		}
	}
};


void DumpTrackedImages(uint64_t present_index) {
	static const char* s_list    = KYTY_ENV("KYTY_DUMP_IMG");
	static const char* s_trigger = KYTY_ENV("KYTY_DUMP_IMG_TRIGGER");
	static const char* s_prefix  = KYTY_ENV("KYTY_DUMP_IMG_PREFIX");
	if (s_list == nullptr || s_trigger == nullptr || *s_trigger == '\0' || std::remove(s_trigger) != 0) return;
	// Tokens: "all" (images of >= 200k pixels, half resolution), "small" (every smaller image, full resolution, raw values of
	// the first pixels logged: the auto-exposure reduction chain), or guest addresses.
	bool all = false, small = false;
	std::vector<uint64_t> wanted;
	for (const char* p = s_list; *p != '\0';) {
		if (std::strncmp(p, "all", 3) == 0) { all = true; p += 3; }
		else if (std::strncmp(p, "small", 5) == 0) { small = true; p += 5; }
		else {
			char*              endp = nullptr;
			const unsigned long long v = std::strtoull(p, &endp, 0);
			if (endp == p) break;
			wanted.push_back(v);
			p = endp;
		}
		while (*p == ',' || *p == ' ') ++p;
	}
	struct Item {
		uint64_t       addr;
		const char*    kind;
		id<MTLTexture> tex;
		uint64_t       note;
	};
	std::vector<Item> items;
	const auto want = [&](uint64_t addr, id<MTLTexture> t) {
		if (t == nil || t.textureType != MTLTextureType2D) return false;
		if (all && t.width * t.height >= 200000) return true;
		if (small && t.width * t.height < 200000) return true;
		return std::find(wanted.begin(), wanted.end(), addr) != wanted.end();
	};
	{
		std::lock_guard<std::mutex> lock(s_render_target_mutex);
		for (const auto& [addr, by_format]: s_rt_by_addr) {
			for (const auto& [format, rt]: by_format) {
				if (want(addr, rt.tex)) items.push_back({addr, "rt", rt.tex, rt.sequence});
			}
		}
	}
	{
		std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
		for (const auto& [addr, e]: s_cs_storage) {
			if (want(addr, e.tex)) items.push_back({addr, "cs", e.tex, e.flip});
		}
	}
	// "all" would otherwise write every surface the game ever bound (thousands); keep the ones touched in the current frame.
	if (all) {
		uint64_t max_rt_note = 0, max_cs_flip = 0;
		for (const Item& it: items) {
			if (std::strcmp(it.kind, "rt") == 0) max_rt_note = std::max(max_rt_note, it.note);
			else max_cs_flip = std::max(max_cs_flip, it.note);
		}
		items.erase(std::remove_if(items.begin(), items.end(),
		                           [&](const Item& it) {
			                           if (std::find(wanted.begin(), wanted.end(), it.addr) != wanted.end()) return false;
			                           if (small && it.tex.width * it.tex.height < 200000) return false;
			                           return std::strcmp(it.kind, "rt") == 0 ? it.note + 20000 < max_rt_note : it.note + 1 < max_cs_flip;
		                           }),
		            items.end());
	}
	id<MTLDevice> device = MetalContext::Instance().GetDevice();
	id<MTLCommandQueue> queue = MetalContext::Instance().GetCommandQueue();
	if (device == nil || queue == nil) return;
	const std::string prefix = (s_prefix != nullptr && *s_prefix != '\0') ? s_prefix : "img";
	for (const Item& it: items) {
		const size_t bpp = BytesPerPixel(it.tex.pixelFormat);
		if (bpp == 0 || bpp > 8) continue;
		const size_t   w = it.tex.width, h = it.tex.height, row = w * bpp;
		id<MTLBuffer>  buf = KytyNewBuffer(device, row * h, MTLResourceStorageModeShared, __LINE__);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		if (buf == nil || cb == nil || blit == nil) continue;
		[blit copyFromTexture:it.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
		             toBuffer:buf destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h];
		[blit endEncoding];
		KytyCommitTrackedCommandBuffer(cb, "metalRenderer.mm:cb#5");
		[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){
            std::fprintf(stderr,"[DumpImg] readback failed addr=%llx status=%lu\n",(unsigned long long)it.addr,(unsigned long)cb.status);
            continue;
        }
		const uint8_t*   src  = static_cast<const uint8_t*>(buf.contents);
		const size_t     step = (all && w * h >= 200000) ? 2 : 1;
		std::string      first_px;
		const size_t     ow = w / step, oh = h / step;
		const MTLPixelFormat pf = it.tex.pixelFormat;
		std::vector<uint8_t> out(ow * oh * 3);
		double  vmin = 1e30, vmax = -1e30;
		size_t  nan_count = 0, inf_count = 0;
		const auto tone = [](float x) {
			if (!(x > 0.0f)) return 0.0f;
			return std::pow(x / (1.0f + x), 1.0f / 2.2f);
		};
		const auto stat = [&](float v) {
			if (std::isnan(v)) { ++nan_count; return; }
			if (std::isinf(v)) { ++inf_count; return; }
			vmin = std::min<double>(vmin, v);
			vmax = std::max<double>(vmax, v);
		};
		const auto q8 = [](float v) { return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
		for (size_t y = 0; y < oh; ++y) {
			for (size_t x = 0; x < ow; ++x) {
				const uint8_t* px = src + (y * step) * row + (x * step) * bpp;
				float          c[3] = {0, 0, 0};
				bool           is_float = true;
				if (pf == MTLPixelFormatRGBA16Float) {
					for (int k = 0; k < 3; ++k) { uint16_t hv; std::memcpy(&hv, px + 2 * k, 2); c[k] = DumpHalfToFloat(hv); }
				} else if (pf == MTLPixelFormatRG11B10Float) {
					uint32_t v;
					std::memcpy(&v, px, 4);
					c[0] = DumpSmallFloat(v & 0x7ffu, 6);
					c[1] = DumpSmallFloat((v >> 11) & 0x7ffu, 6);
					c[2] = DumpSmallFloat((v >> 22) & 0x3ffu, 5);
				} else if (pf == MTLPixelFormatRG16Float) {
					for (int k = 0; k < 2; ++k) { uint16_t hv; std::memcpy(&hv, px + 2 * k, 2); c[k] = DumpHalfToFloat(hv); }
				} else if (pf == MTLPixelFormatR16Float) {
					uint16_t hv; std::memcpy(&hv, px, 2); c[0] = c[1] = c[2] = DumpHalfToFloat(hv);
				} else if (pf == MTLPixelFormatR32Float) {
					std::memcpy(&c[0], px, 4); c[1] = c[2] = c[0];
				} else {
					is_float = false;
					if (pf == MTLPixelFormatRGB10A2Unorm) {
						uint32_t v;
						std::memcpy(&v, px, 4);
						c[0] = static_cast<float>(v & 0x3ffu) / 1023.0f;
						c[1] = static_cast<float>((v >> 10) & 0x3ffu) / 1023.0f;
						c[2] = static_cast<float>((v >> 20) & 0x3ffu) / 1023.0f;
					} else if (pf == MTLPixelFormatBGRA8Unorm || pf == MTLPixelFormatBGRA8Unorm_sRGB) {
						c[0] = px[2] / 255.0f; c[1] = px[1] / 255.0f; c[2] = px[0] / 255.0f;
					} else if (bpp >= 3) {
						c[0] = px[0] / 255.0f; c[1] = px[1] / 255.0f; c[2] = px[2] / 255.0f;
					} else {
						c[0] = c[1] = c[2] = px[0] / 255.0f;
					}
				}
				for (int k = 0; k < 3; ++k) {
					stat(c[k]);
					out[(y * ow + x) * 3 + k] = q8(is_float ? tone(c[k]) : c[k]);
				}
				if (w * h <= 4096 && y == 0 && x < 6) {
					char px_text[96];
					std::snprintf(px_text, sizeof(px_text), " (%g %g %g)", c[0], c[1], c[2]);
					first_px += px_text;
				}
			}
		}
		char name[1200];
		std::snprintf(name, sizeof(name), "%s-%llu-%llx-%s-%zux%zu-f%d.ppm", prefix.c_str(), static_cast<unsigned long long>(present_index),
		              static_cast<unsigned long long>(it.addr), it.kind, w, h, static_cast<int>(pf));
		if (FILE* f = std::fopen(name, "wb")) {
			std::fprintf(f, "P6\n%zu %zu\n255\n", ow, oh);
			std::fwrite(out.data(), 1, out.size(), f);
			std::fclose(f);
		}
		std::fprintf(stderr, "[DumpImg] present=%llu addr=0x%llx %s %zux%zu fmt=%d note=%llu min=%g max=%g nan=%zu inf=%zu -> %s%s%s\n",
		             static_cast<unsigned long long>(present_index), static_cast<unsigned long long>(it.addr), it.kind, w, h,
		             static_cast<int>(pf), static_cast<unsigned long long>(it.note), vmin, vmax, nan_count, inf_count, name,
		             first_px.empty() ? "" : " px:", first_px.c_str());
	}
}

std::vector<MetalRenderer::TrackedRenderTarget> MetalRenderer::GetTrackedRenderTargets() const {
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	std::vector<TrackedRenderTarget> result;
	result.reserve(s_rt_by_addr.size());
	for (const auto& [addr, by_format]: s_rt_by_addr) {
		for (const auto& [format, rt]: by_format) {
			result.push_back({addr, rt.width, rt.height, rt.format, (__bridge void*)rt.tex});
		}
	}
	return result;
}

MetalRenderer::LastRenderTarget MetalRenderer::GetLastRenderTarget() const {
	static const bool s_force_best = (KYTY_ENV("KYTY_FORCE_BEST_RT") != nullptr);
	if (s_force_best && s_best_rt_tex != nil) {
		return {
			.addr = s_best_rt_addr.load(std::memory_order_relaxed),
			.width = s_best_rt_width.load(std::memory_order_relaxed),
			.height = s_best_rt_height.load(std::memory_order_relaxed),
			.format = s_best_rt_fmt.load(std::memory_order_relaxed),
		};
	}
	if (s_last_rt_tex != nil) {
		return {
			.addr = s_last_rt_addr.load(std::memory_order_relaxed),
			.width = s_last_rt_width.load(std::memory_order_relaxed),
			.height = s_last_rt_height.load(std::memory_order_relaxed),
			.format = s_last_rt_fmt.load(std::memory_order_relaxed),
		};
	}
	return {
		.addr = s_best_rt_addr.load(std::memory_order_relaxed),
		.width = s_best_rt_width.load(std::memory_order_relaxed),
		.height = s_best_rt_height.load(std::memory_order_relaxed),
		.format = s_best_rt_fmt.load(std::memory_order_relaxed),
	};
}

static bool IsDisplayableColorFormat(uint32_t fmt_val) {
	MTLPixelFormat fmt = static_cast<MTLPixelFormat>(fmt_val);
	return (fmt == MTLPixelFormatRG11B10Float ||
	        fmt == MTLPixelFormatRGBA8Unorm ||
	        fmt == MTLPixelFormatRGBA8Unorm_sRGB ||
	        fmt == MTLPixelFormatBGRA8Unorm ||
	        fmt == MTLPixelFormatBGRA8Unorm_sRGB ||
	        fmt == MTLPixelFormatRGB10A2Unorm ||
	        fmt == MTLPixelFormatRGBA16Float ||
	        fmt == MTLPixelFormatRGBA16Unorm);
}

namespace {
std::mutex                                     s_flip_mutex;
std::vector<std::pair<uint64_t, uint64_t>>     s_flip_ranges;
std::vector<std::pair<uint64_t, uint64_t>>     s_flip_backing; // (backing offset, bytes)
} // namespace

void RegisterFlipBuffer(uint64_t addr, uint64_t bytes) {
	if (addr == 0 || bytes == 0) return;
	std::lock_guard<std::mutex> lock(s_flip_mutex);
	for (auto& r: s_flip_ranges) {
		if (r.first == addr) {
			r.second = std::max(r.second, bytes);
			return;
		}
	}
	s_flip_ranges.emplace_back(addr, bytes);
	uint64_t backing = 0;
	const bool has_backing = Libs::LibKernel::Memory::TryGetGuestBackingOffset(addr, bytes, &backing);
	if (has_backing) {
		s_flip_backing.emplace_back(backing, bytes);
	}
	std::fprintf(stderr, "[FlipReg] addr=0x%llx bytes=%llu backing=%s0x%llx\n",
	             (unsigned long long)addr, (unsigned long long)bytes, has_backing ? "" : "NONE/",
	             (unsigned long long)backing);
}

// KYTY_TRACE_TEX_BACKING=1: for large guest textures, compare the bytes read through the
// kernel backing path with the bytes read directly at the guest vaddr (host pointer).
static void TraceTexBacking(uint64_t addr, uint64_t bytes) {
	static const bool s_on = KYTY_ENV("KYTY_TRACE_TEX_BACKING") != nullptr;
	if (!s_on || addr == 0 || bytes < (512u << 10)) return;
	static std::unordered_set<uint64_t> s_seen;
	if (s_seen.size() >= 60 || !s_seen.insert(addr).second) return;
	const uint64_t n = std::min<uint64_t>(bytes, 16ull << 20);
	std::vector<uint8_t> via_backing(n);
	const bool ok = Libs::LibKernel::Memory::TryReadBacking(addr, via_backing.data(), n);
	const auto* direct = reinterpret_cast<const uint8_t*>(addr);
	uint64_t nz_b = 0, nz_d = 0, diff = 0;
	for (uint64_t i = 0; i < n; ++i) {
		nz_b += via_backing[i] != 0;
		nz_d += direct[i] != 0;
		diff += via_backing[i] != direct[i];
	}
	std::fprintf(stderr, "[TexBacking] addr=0x%llx bytes=%llu backing_ok=%d nz_backing=%llu nz_direct=%llu diff=%llu\n",
	             (unsigned long long)addr, (unsigned long long)n, ok ? 1 : 0,
	             (unsigned long long)nz_b, (unsigned long long)nz_d, (unsigned long long)diff);
}

// KYTY_TRACE_RANGE=lo,hi,flip_lo,flip_hi: every renderer operation that touches [lo,hi) while the presented-flip counter is
// inside the window, in encode order (render passes, buffer/texture binds, compute storage writes).
static void TraceRangeOp(const char* op, uint64_t addr, uint64_t bytes) {
	struct Cfg {
		bool on = false;
		uint64_t lo = 0, hi = 0, f0 = 0, f1 = ~0ull;
	};
	static const Cfg cfg = [] {
		Cfg c;
		if (const char* v = KYTY_ENV("KYTY_TRACE_RANGE")) {
			char* e = nullptr;
			c.lo = std::strtoull(v, &e, 0);
			if (*e == ',') c.hi = std::strtoull(e + 1, &e, 0);
			if (*e == ',') c.f0 = std::strtoull(e + 1, &e, 0);
			if (*e == ',') c.f1 = std::strtoull(e + 1, &e, 0);
			c.on = c.hi > c.lo;
		}
		return c;
	}();
	if (!cfg.on || addr == 0 || bytes == 0 || !(addr < cfg.hi && cfg.lo < addr + bytes)) return;
	const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	if (flip < cfg.f0 || flip > cfg.f1) return;
	static std::atomic<uint32_t> s_seq {0};
	const uint32_t n = s_seq.fetch_add(1);
	if (n < 20000) {
		std::fprintf(stderr, "[RangeOp] #%u flip=%llu %s addr=0x%llx bytes=%llu\n", n, static_cast<unsigned long long>(flip), op,
		             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(bytes));
	}
}

// KYTY_LOG_STENCIL=1: periodic histogram of the depth/stencil state of draws, per render target size. The Metal pass has no stencil
// attachment, so any draw counted here with sten=1 renders without its guest stencil test.
static void NoteStencilUse(const HW::Context& context, uint64_t vs_hash, uint64_t ps_hash) {
	static const bool s_on = KYTY_ENV("KYTY_LOG_STENCIL") != nullptr;
	if (!s_on) return;
	const auto& dc = context.GetDepthControl();
	const auto& sc = context.GetStencilControl();
	const auto& sm = context.GetStencilMask();
	const auto& rt = context.GetRenderTarget(0);
	const auto& dt = context.GetDepthRenderTarget();
	static std::mutex s_mutex;
	static std::map<std::array<uint32_t, 10>, uint64_t> s_counts;
	static uint64_t s_total = 0;
	const std::array<uint32_t, 10> key = {rt.attrib2.width + 1u, rt.attrib2.height + 1u, dc.stencil_enable ? 1u : 0u, dc.stencilfunc,
	                                      sc.stencil_zpass, sc.stencil_fail, sm.stencil_testval, sm.stencil_writemask,
	                                      dt.stencil_read_base_addr != 0 ? 1u : 0u, dc.z_enable ? 1u : 0u};
	std::lock_guard<std::mutex> lock(s_mutex);
	++s_counts[key];
	// Per-shader histogram of stencil-tested draws into 1920x1080 targets (which guest draws lose their test).
	static std::map<std::array<uint64_t, 6>, uint64_t> s_by_shader;
	if (dc.stencil_enable && rt.attrib2.width + 1u == 1920u) {
		++s_by_shader[{vs_hash, ps_hash, dc.stencilfunc, sc.stencil_zpass, sm.stencil_testval, sm.stencil_writemask}];
	}
	if (s_total % 20000 == 19999) {
		for (const auto& [k, n]: s_by_shader) {
			if (n >= 200) {
				std::fprintf(stderr, "[StencilShader] vs=%016llx ps=%016llx func=%llu zpass=%llu ref=%llu wmask=0x%llx count=%llu\n",
				             (unsigned long long)k[0], (unsigned long long)k[1], (unsigned long long)k[2], (unsigned long long)k[3],
				             (unsigned long long)k[4], (unsigned long long)k[5], static_cast<unsigned long long>(n));
			}
		}
	}
	if (++s_total % 20000 == 0) {
		for (const auto& [k, n]: s_counts) {
			std::fprintf(stderr, "[StencilUse] total=%llu rt=%ux%u sten=%u func=%u zpass=%u sfail=%u ref=%u wmask=0x%x stencil_buf=%u z_en=%u count=%llu\n",
			             static_cast<unsigned long long>(s_total), k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9],
			             static_cast<unsigned long long>(n));
		}
	}
}

// KYTY_LOG_DEPTH=1: histogram of the depth state every draw runs with (target size, depth enable/write/func, clear value, depth-clear
// draw, HTILE/stencil presence) so a pass whose depth never gets written can be told apart from one that merely tests.
static void NoteDepthUse(const HW::Context& context) {
	static const bool s_on = KYTY_ENV("KYTY_LOG_DEPTH") != nullptr;
	if (!s_on) return;
	const auto& dc = context.GetDepthControl();
	const auto& dt = context.GetDepthRenderTarget();
	const auto& rt = context.GetRenderTarget(0);
	static std::mutex s_mutex;
	static std::map<std::array<uint32_t, 12>, uint64_t> s_counts;
	static uint64_t s_total = 0;
	float clear = context.GetDepthClearValue();
	uint32_t clear_bits;
	std::memcpy(&clear_bits, &clear, sizeof(clear_bits));
	const std::array<uint32_t, 12> key = {rt.attrib2.width + 1u, rt.attrib2.height + 1u, dc.z_enable ? 1u : 0u, dc.z_write_enable ? 1u : 0u,
	                                      dc.zfunc, static_cast<uint32_t>(dt.z_info.format), dt.z_read_base_addr != 0 ? 1u : 0u,
	                                      dt.z_write_base_addr != 0 ? 1u : 0u, clear_bits,
	                                      context.GetRenderControl().depth_clear_enable ? 1u : 0u,
	                                      dt.htile_data_base_addr != 0 ? 1u : 0u, dt.z_info.htile_acceleration ? 1u : 0u};
	std::lock_guard<std::mutex> lock(s_mutex);
	++s_counts[key];
	if (++s_total % 5000 == 0) {
		for (const auto& [k, n]: s_counts) {
			std::fprintf(stderr, "[DepthUse] total=%llu rt=%ux%u z_en=%u z_wr=%u zfunc=%u zfmt=%u z_rd=%u z_wr_addr=%u clear=%g clear_draw=%u htile=%u/%u count=%llu\n",
			             static_cast<unsigned long long>(s_total), k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], [&] { float f; std::memcpy(&f, &k[8], 4); return f; }(),
			             k[9], k[10], k[11], static_cast<unsigned long long>(n));
		}
	}
}

// The guest depth target carries a stencil plane (DB_STENCIL_INFO + stencil base address) that draws test and write. Metal gets it as a
// separate Stencil8 attachment next to the Depth32Float depth attachment. Without it every stencil-tested draw loses its test: the UI's
// NEVER+REPLACE "mask" draws (which must not touch colour at all) paint the whole target. KYTY_NO_STENCIL=1 restores the old behaviour.
static bool GuestPassHasStencil(const HW::Context& context) {
	static const bool s_disabled = KYTY_ENV("KYTY_NO_STENCIL") != nullptr;
	if (s_disabled) return false;
	const auto& dt = context.GetDepthRenderTarget();
	return dt.z_read_base_addr != 0 && dt.z_info.format != Prospero::DepthFormat::kInvalid &&
	       dt.stencil_read_base_addr != 0 && dt.stencil_info.format != Prospero::StencilFormat::kInvalid;
}

void TraceFlipOverlap(const char* op, uint64_t addr, uint64_t bytes) {
	TraceRangeOp(op, addr, bytes);
	static const bool s_on = KYTY_ENV("KYTY_TRACE_FLIP_WRITES") != nullptr;
	if (!s_on || addr == 0 || bytes == 0) return;
	std::lock_guard<std::mutex> lock(s_flip_mutex);
	uint64_t backing = 0;
	const bool has_backing = Libs::LibKernel::Memory::TryGetGuestBackingOffset(addr, bytes, &backing);
	for (const auto& [base, size]: s_flip_ranges) {
		if (addr < base + size && base < addr + bytes) {
			static std::atomic<uint32_t> s_hits {0};
			if (s_hits.fetch_add(1) < 400) {
				std::fprintf(stderr, "[FlipWrite] %s addr=0x%llx bytes=%llu flip=0x%llx\n", op,
				             (unsigned long long)addr, (unsigned long long)bytes,
				             (unsigned long long)base);
			}
			return;
		}
	}
	// Aliasing check: same backing (physical) range as a flip buffer under a different vaddr.
	if (has_backing) {
		for (const auto& [fb, fsize]: s_flip_backing) {
			if (backing < fb + fsize && fb < backing + bytes) {
				static std::atomic<uint32_t> s_alias_hits {0};
				if (s_alias_hits.fetch_add(1) < 400) {
					std::fprintf(stderr,
					             "[FlipAlias] %s addr=0x%llx bytes=%llu backing=0x%llx flip_backing=0x%llx\n",
					             op, (unsigned long long)addr, (unsigned long long)bytes,
					             (unsigned long long)backing, (unsigned long long)fb);
				}
				return;
			}
		}
	}
}

// KYTY_TRACE_PS_RT=<rt addr>: log the fragment hash of every draw into that RT.
static void TracePsRt(uint64_t rt_addr, uint64_t ps_hash) {
	static const uint64_t s_trace_rt = [] {
		const char* v = KYTY_ENV("KYTY_TRACE_PS_RT");
		return v != nullptr ? std::strtoull(v, nullptr, 0) : 0ull;
	}();
	if (s_trace_rt != 0 && rt_addr == s_trace_rt) {
		std::fprintf(stderr, "[PsRt] rt0=0x%llx ps=0x%016llx\n", (unsigned long long)rt_addr,
		             (unsigned long long)ps_hash);
	}
}

static void RecordDrawForRT(uint64_t addr) {
	if (addr == 0) return;
	std::lock_guard<std::mutex> lock(s_render_target_mutex);
	uint64_t count = ++s_rt_draw_counts[addr];
	if (count > s_best_rt_draws) {
		auto it = s_rt_by_addr.find(addr);
		if (it != s_rt_by_addr.end() && !it->second.empty()) {
			const TrackedRt* best_trk = nullptr;
			for (const auto& [fmt, trk] : it->second) {
				if (trk.tex != nil && trk.width >= 960 && trk.height >= 540 && IsDisplayableColorFormat(trk.format)) {
					if (!best_trk || trk.format == MTLPixelFormatRGBA8Unorm || trk.format == MTLPixelFormatRG11B10Float) {
						best_trk = &trk;
					}
				}
			}
			if (best_trk != nullptr) {
				s_best_rt_draws = count;
				s_best_rt_tex = best_trk->tex;
				s_best_rt_addr.store(addr, std::memory_order_relaxed);
				s_best_rt_width.store(best_trk->width, std::memory_order_relaxed);
				s_best_rt_height.store(best_trk->height, std::memory_order_relaxed);
				s_best_rt_fmt.store(best_trk->format, std::memory_order_relaxed);
			}
		}
	}
}

static MTLTextureUsage GuestTextureUsage(MTLPixelFormat format);

struct NativeColorTargetLayout {
	uint64_t address = 0;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t levels = 0;
	uint32_t mip = 0;
	MTLPixelFormat format = MTLPixelFormatInvalid;
	bool operator==(const NativeColorTargetLayout&) const = default;
};

static std::array<NativeColorTargetLayout, 8> NativeColorLayout(const HW::Context& context) {
	std::array<NativeColorTargetLayout, 8> layout {};
	const uint32_t slots = NativeColorTargetMask(context);
	const auto& vp = context.GetScreenViewport().viewports[0];
	for (uint32_t slot = 0; slot < layout.size(); ++slot) {
		if ((slots & (1u << slot)) == 0) continue;
		const auto& rt = context.GetRenderTarget(slot);
		auto& color = layout[slot];
		color.address = rt.base.addr;
		color.width = rt.attrib2.width > 0 ? rt.attrib2.width + 1u :
		              (std::fabs(vp.xscale) > 0 ? static_cast<uint32_t>(std::fabs(vp.xscale) * 2.0) : 1920u);
		color.height = rt.attrib2.height > 0 ? rt.attrib2.height + 1u :
		               (std::fabs(vp.yscale) > 0 ? static_cast<uint32_t>(std::fabs(vp.yscale) * 2.0) : 1080u);
		color.levels = std::max<uint32_t>(rt.attrib2.num_mip_levels + 1u, RequestedRtMips(rt.base.addr));
		color.mip = rt.view.current_mip_level;
		color.format = MetalFormatFromRenderTarget(rt.info.format, rt.info.channel_type, rt.info.channel_order);
		if (color.format == MTLPixelFormatInvalid) {
			NoteFallback("render target format", static_cast<uint32_t>(rt.info.format),
			             static_cast<uint32_t>(rt.info.channel_type), static_cast<uint32_t>(rt.info.channel_order));
			color.format = MTLPixelFormatBGRA8Unorm;
		}
	}
	return layout;
}

static void ConfigureNativeColorTargets(MetalRenderPipelineKey& key, const HW::Context& context,
                                        const ShaderPixelInputInfo& pixel) {
	const auto layout = NativeColorLayout(context);
	for (uint32_t slot = 0; slot < layout.size(); ++slot) {
		if (layout[slot].address != 0) ConfigureNativeColorTarget(key, context, slot, layout[slot].format);
	}
	if (pixel.alpha_blend_source_remap && key.color_targets[0].blending_enabled) {
		auto remap = [](MTLBlendFactor factor) {
			if (factor == MTLBlendFactorSourceAlpha) return MTLBlendFactorSource1Color;
			if (factor == MTLBlendFactorOneMinusSourceAlpha) return MTLBlendFactorOneMinusSource1Color;
			return factor;
		};
		auto& color = key.color_targets[0];
		color.src_rgb = remap(color.src_rgb);
		color.dst_rgb = remap(color.dst_rgb);
		color.src_alpha = remap(color.src_alpha);
		color.dst_alpha = remap(color.dst_alpha);
	}
}

static void EnsureActiveRenderPass(const HW::Context& context,bool prepare_patch=false) {
	const auto& rt0 = context.GetRenderTarget(0);
	const auto& dt  = context.GetDepthRenderTarget();

	if (rt0.base.addr >= 0x8170000000ull && rt0.base.addr < 0x8180000000ull) {
		static std::atomic<uint32_t> s_flip_pass {0};
		if (s_flip_pass.fetch_add(1) < 20) {
			std::fprintf(stderr, "[FlipWatch] render pass targeted flip rt=0x%llx fmt=%u\n",
			             static_cast<unsigned long long>(rt0.base.addr),
			             static_cast<uint32_t>(rt0.info.format));
		}
	}
	const auto color_layout = NativeColorLayout(context);
	if (NativeColorTargetMask(context) == 0 && dt.z_read_base_addr == 0) {
		return;
	}

	const auto& vp0 = context.GetScreenViewport().viewports[0];
	// A viewport with a flipped Y axis has a negative scale: the guard used to fail for it and every depth-only pass (shadow maps, half
	// resolution depth) got the default height of 1080 - the 812x1080 depth surface of an 812x456 pass.
	uint32_t width  = rt0.attrib2.width > 0 ? (rt0.attrib2.width + 1) :
	                  (std::fabs(vp0.xscale) > 0 ? static_cast<uint32_t>(std::fabs(vp0.xscale) * 2.0) : 1920);
	uint32_t height = rt0.attrib2.height > 0 ? (rt0.attrib2.height + 1) :
	                  (std::fabs(vp0.yscale) > 0 ? static_cast<uint32_t>(std::fabs(vp0.yscale) * 2.0) : 1080);
	if (width == 0) width = 1920;
	if (height == 0) height = 1080;

	// Every active MRT slot participates in pass compatibility. A G-buffer draw can
	// change an auxiliary target while retaining RT0 and the same depth buffer.
	static std::array<NativeColorTargetLayout, 8> s_pass_colors {};
	static uint64_t s_pass_z_addr = 0;
	static uint64_t s_pass_stencil_addr = 0;
	static uint32_t s_pass_width = 0;
	static uint32_t s_pass_height = 0;
	static Prospero::DepthFormat s_pass_z_format = Prospero::DepthFormat::kInvalid;
	const bool pass_has_stencil = GuestPassHasStencil(context);
	const bool same_pass = s_pass_colors == color_layout &&
	                       s_pass_z_addr == dt.z_read_base_addr && s_pass_z_format == dt.z_info.format &&
	                       s_pass_stencil_addr == (pass_has_stencil ? dt.stencil_read_base_addr : 0ull) &&
	                       s_pass_width == width && s_pass_height == height;

	// DB_RENDER_CONTROL.DEPTH_CLEAR_ENABLE: this draw is a depth clear (the hardware writes DB_DEPTH_CLEAR instead of running the
	// shader), so a new pass starts with a clear load action even when the render targets are unchanged.
	const bool depth_clear_draw = context.GetRenderControl().depth_clear_enable && dt.z_read_base_addr != 0;
	const bool stencil_clear_draw = pass_has_stencil && context.GetRenderControl().stencil_clear_enable;
	if (MetalContext::Instance().GetActiveRenderEncoder() != nil) {
		if (same_pass && !depth_clear_draw && !stencil_clear_draw) {
			return;
		}
		MetalDrawExecutor::Instance().EndRenderPass();
	}
	s_pass_colors = {};
	s_pass_z_addr = 0;
	s_pass_stencil_addr = 0;
	s_pass_width = 0;
	s_pass_height = 0;
	s_pass_z_format = Prospero::DepthFormat::kInvalid;

	MetalRenderPassDesc pass_desc {};

	for (uint32_t slot = 0; slot < color_layout.size(); ++slot) {
		const auto& color = color_layout[slot];
		if (color.address == 0) continue;
		const auto& rt0 = context.GetRenderTarget(slot);
		const uint32_t width = color.width;
		const uint32_t height = color.height;
		const uint32_t rt_mip_levels = color.levels;
		const uint32_t cur_mip = color.mip;
		const MTLPixelFormat fmt = color.format;
		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		NSUInteger align = LinearTextureRowAlignment(device, fmt);
		if (align == 0) {
			align = 256;
		}
		if (align < 64) align = 64;

		uint32_t bpp = BytesPerPixel(fmt);
		if (bpp == 0) bpp = 4;
		size_t bytes_per_row = (width * bpp + align - 1) & ~(align - 1);
		// With KYTY_UMA_SURFACES the guest-memory views of one surface share the guest pitch (see GuestViewRowBytes).
		if (UmaSurfacesEnabled() && !IsCompressedFormat(fmt)) bytes_per_row = GuestViewRowBytes(fmt, width, rt0.attrib3.tile_mode);
		size_t total_bytes = bytes_per_row * height;
		TraceFlipOverlap("draw_rt", rt0.base.addr, total_bytes);
		// KYTY_LOG_RT_LAYOUT=1: every distinct render-target layout the guest declares (guest tile mode vs the linear host view).
		{
			static const bool s_log_rtl = KYTY_ENV("KYTY_LOG_RT_LAYOUT") != nullptr;
			if (s_log_rtl) {
				static std::mutex s_rtl_mutex;
				static std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>> s_rtl_seen;
				std::lock_guard<std::mutex> rtl_lock(s_rtl_mutex);
				if (s_rtl_seen.emplace(rt0.base.addr, width, height, static_cast<uint32_t>(fmt),
				                       static_cast<uint32_t>(rt0.attrib3.tile_mode)).second) {
					std::fprintf(stderr, "[RtLayout] flip=%llu slot=%u addr=0x%llx %ux%u mtlfmt=%lu guestfmt=%u tile=%u bpp=%u host_bpr=%zu align=%lu mips=%u cmask=0x%llx dcc=%d\n",
					             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)), slot,
					             static_cast<unsigned long long>(rt0.base.addr), width, height, static_cast<unsigned long>(fmt),
					             static_cast<unsigned>(rt0.info.format), static_cast<unsigned>(rt0.attrib3.tile_mode), bpp, bytes_per_row,
					             static_cast<unsigned long>(align), rt_mip_levels, static_cast<unsigned long long>(rt0.cmask.addr),
					             rt0.info.dcc_compression_enable ? 1 : 0);
				}
			}
		}

		struct CachedRT {
			id<MTLTexture> tex = nil;
			id<MTLBuffer>  buf = nil;
			uint32_t       width = 0;
			uint32_t       height = 0;
			MTLPixelFormat fmt = MTLPixelFormatInvalid;
		};
		static std::unordered_map<uint64_t, std::unordered_map<uint32_t, CachedRT>> s_rt_cache;

		id<MTLTexture> color_tex = nil;
		auto& by_fmt = s_rt_cache[rt0.base.addr];
		auto it = by_fmt.find(static_cast<uint32_t>(fmt));
		const bool mipped_rt = rt_mip_levels > 1u || cur_mip > 0u;
		if (mipped_rt) {
			// Real mip chain (not backed by guest memory): sampled mips and per-level passes need separate levels.
			static std::unordered_map<uint64_t, id<MTLTexture>> s_mip_rt_cache;
			const uint64_t key = rt0.base.addr ^ (static_cast<uint64_t>(fmt) << 48) ^
			                     (static_cast<uint64_t>(width) << 20) ^ (static_cast<uint64_t>(height) << 8) ^ rt_mip_levels;
			auto mit = s_mip_rt_cache.find(key);
			if (mit != s_mip_rt_cache.end()) {
				color_tex = mit->second;
			} else {
				MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
				                                                                              width:width
				                                                                             height:height
				                                                                          mipmapped:YES];
				md.mipmapLevelCount = std::min<NSUInteger>(std::max<NSUInteger>(rt_mip_levels, cur_mip + 1u), md.mipmapLevelCount);
				md.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView |
				           (GuestTextureUsage(fmt) & MTLTextureUsageShaderWrite);
				md.storageMode = MTLStorageModeShared;
				color_tex = KytyNewTexture(MetalContext::Instance().GetDevice(), md, __LINE__);
				s_mip_rt_cache[key] = color_tex;
				std::fprintf(stderr, "[RtMip] addr=0x%llx %ux%u levels=%u cur=%u fmt=%lu\n", (unsigned long long)rt0.base.addr, width,
				             height, rt_mip_levels, cur_mip, (unsigned long)fmt);
			}
		} else if (it != by_fmt.end() && it->second.width == width && it->second.height == height) {
			color_tex = it->second.tex;
		} else if (IsCompressedFormat(fmt)) {
			NoteFallback("compressed render target cannot use a linear buffer view", static_cast<uint32_t>(fmt));
			MTLTextureDescriptor* tex_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
			                                                                                    width:width
			                                                                                   height:height
			                                                                                mipmapped:NO];
			tex_desc.usage = GuestTextureUsage(fmt);
			tex_desc.storageMode = MTLStorageModeShared;
			tex_desc.allowGPUOptimizedContents = NO;
			color_tex = KytyNewTexture(device, tex_desc, __LINE__);
			if (color_tex) {
				by_fmt[static_cast<uint32_t>(fmt)] = {color_tex, nil, width, height, fmt};
			}
		} else if (PrivateRenderTargets() && !(rt0.base.addr >= 0x8170000000ull && rt0.base.addr < 0x8180000000ull)) {
			// KYTY_RT_PRIVATE=1: one texture per (address, format, size), like the Vulkan reference's image cache, instead of a view of the guest
			// pages. Resources that share transient memory then keep their own content between uses (a light pass that covers a few tiles of
			// the HDR target no longer leaves the bytes of whatever else lived at that address - NaN - in the rest). Video-out buffers stay
			// guest-memory views.
			MTLTextureDescriptor* tex_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
			                                                                                    width:width
			                                                                                   height:height
			                                                                                mipmapped:NO];
			tex_desc.usage       = MTLTextureUsageRenderTarget | GuestTextureUsage(fmt) | MTLTextureUsagePixelFormatView;
			tex_desc.storageMode = MTLStorageModeShared;
			color_tex            = KytyNewTexture(device, tex_desc, __LINE__);
			if (color_tex) {
				by_fmt[static_cast<uint32_t>(fmt)] = {color_tex, nil, width, height, fmt};
			}
		} else {
			MetalBuffer rt_buf;
			if (rt_buf.WrapHostMemory(reinterpret_cast<void*>(rt0.base.addr), total_bytes, "ColorRT")) {
				MTLTextureDescriptor* tex_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
				                                                                                    width:width
				                                                                                   height:height
				                                                                                mipmapped:NO];
				tex_desc.usage = MTLTextureUsageRenderTarget | GuestTextureUsage(fmt);
				tex_desc.storageMode = MTLStorageModeShared;

				color_tex = rt_buf.CreateTextureView(tex_desc, 0, bytes_per_row);
				if (color_tex) {
					by_fmt[static_cast<uint32_t>(fmt)] = {color_tex, rt_buf.GetHandle(), width, height, fmt};
				}
			}
		}

		if (color_tex && !mipped_rt && !IsCompressedFormat(fmt) && color_tex.buffer != nil) NoteGpuWrite(rt0.base.addr, total_bytes);
		if (color_tex) {
			// Opt-in observation before this pass writes anything. The normal
			// DrawPassTrace statistics are post-draw and cannot establish this.
			static const uint64_t s_pre_rt = [] {
				const char* value = KYTY_ENV("KYTY_PASS_TRACE_PRE_RT");
				return value && std::strcmp(value, "hdr") == 0 ? UINT64_MAX : value ? std::strtoull(value, nullptr, 0) : 0ull;
			}();
			const bool pre_matches = s_pre_rt == UINT64_MAX
			    ? fmt == MTLPixelFormatRG11B10Float && width >= 800 && height >= 450 : s_pre_rt != 0 && rt0.base.addr == s_pre_rt;
			if (pre_matches && PassTraceActive()) {
				MetalDrawExecutor::Instance().EndRenderPass();
				MetalContext::Instance().CommitCommandBuffer(true);
				uint64_t writer_flip = 0;
				id<MTLTexture> writer = LastGpuWriterTexture(rt0.base.addr, &writer_flip);
				std::fprintf(stderr, "[PassTrace] PRE-RT flip=%llu addr=0x%llx fmt=%lu tex=%p writer=%p writer_fmt=%lu writer_flip=%llu %s\n",
				             (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load(), (unsigned long long)rt0.base.addr,
				             (unsigned long)fmt, (__bridge void*)color_tex, (__bridge void*)writer,
				             (unsigned long)(writer ? writer.pixelFormat : MTLPixelFormatInvalid),
				             (unsigned long long)writer_flip, PassTraceStats(color_tex).c_str());
			}
			if (rt0.base.addr >= 0x8170000000ull && rt0.base.addr < 0x8180000000ull) {
				static std::atomic<uint32_t> s_flip_rt {0};
				if (s_flip_rt.fetch_add(1) < 20) {
					std::fprintf(stderr, "[FlipWatch] draw rt=0x%llx %ux%u fmt=%u\n",
					             static_cast<unsigned long long>(rt0.base.addr), width, height,
					             static_cast<uint32_t>(fmt));
				}
			}
			{
				std::lock_guard<std::mutex> lock(s_render_target_mutex);
				s_render_target_addresses.insert(rt0.base.addr);
				s_rt_by_addr[rt0.base.addr][static_cast<uint32_t>(fmt)] = {
				    color_tex, width, height, static_cast<uint32_t>(fmt),
				    s_rt_sequence.fetch_add(1, std::memory_order_relaxed)};
			}
			// A pass renders into this surface: it is now the last writer of the guest address (see AliasConvert).
			if (!mipped_rt) RecordComputeStorage(rt0.base.addr, color_tex, rt0.attrib3.tile_mode);
			pass_desc.color_attachment_count = slot + 1u;
			pass_desc.color_attachments[slot].texture = color_tex;
            pass_desc.color_attachments[slot].guest_address=rt0.base.addr;
			pass_desc.color_attachments[slot].level = mipped_rt ? cur_mip : 0u;
			static const bool s_clear_rt = [] {
				const char* value = KYTY_ENV("KYTY_CLEAR_RT");
				return value != nullptr && value[0] == '1';
			}();
			// Experiment (KYTY_FC_CLEAR=1): a CMASK fast-clear target is cleared by metadata only, so the hardware
			// reads it as the clear colour at the start of every frame. Metal keeps the previous frame's pixels
			// (LoadActionLoad); clear such a target on its first pass of each flip instead.
			static const bool s_fc_clear = [] {
				const char* value = KYTY_ENV("KYTY_FC_CLEAR");
				return value != nullptr && value[0] == '1';
			}();
			bool fc_clear_now = false;
			float fc_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
			if (AddrLogWanted(rt0.base.addr))
				std::fprintf(stderr, "[AddrLog] flip=%llu RT-pass addr=0x%llx %ux%u fmt=%lu slot=%u\n", static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load()),
				             static_cast<unsigned long long>(rt0.base.addr), width, height, static_cast<unsigned long>(fmt), slot);
			RegisterMetaClearRt(rt0.base.addr, rt0.dcc_addr.addr, rt0.cmask.addr, rt0.info.dcc_compression_enable,
			                    rt0.cmask.addr != 0 && rt0.info.cmask_fast_clear_enable, rt0.clear_word0.word0, rt0.clear_word1.word1, fmt);
			if (!mipped_rt && TakePendingMetaClear(rt0.base.addr, fc_color)) {
				fc_clear_now = true;
			}
			// KYTY_DCC_CLEAR=1 widens the same experiment to DCC targets (their clear is a metadata fill the Metal path never
			// turns into pixels).
			static const bool s_dcc_clear = KYTY_ENV("KYTY_DCC_CLEAR") != nullptr;
			const bool meta_clear_rt = (rt0.cmask.addr != 0 && rt0.info.cmask_fast_clear_enable) ||
			                           (s_dcc_clear && rt0.info.dcc_compression_enable);
			if ((s_fc_clear || s_dcc_clear) && !fc_clear_now && !s_clear_rt && !mipped_rt && meta_clear_rt) {
				static std::mutex s_fc_mutex;
				static std::unordered_map<uint64_t, uint64_t> s_fc_flip;
				const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
				std::lock_guard<std::mutex> fc_lock(s_fc_mutex);
				const auto [fc_it, fc_new] = s_fc_flip.try_emplace(rt0.base.addr, flip);
				if (fc_new || fc_it->second != flip) {
					fc_it->second = flip;
					const uint32_t w0 = rt0.clear_word0.word0;
					const uint32_t w1 = rt0.clear_word1.word1;
					if (w0 == 0 && w1 == 0) {
						fc_clear_now = true;
					} else if (fmt == MTLPixelFormatRGBA8Unorm || fmt == MTLPixelFormatRGBA8Unorm_sRGB) {
						for (uint32_t c = 0; c < 4; ++c) fc_color[c] = static_cast<float>((w0 >> (8u * c)) & 0xffu) / 255.0f;
						fc_clear_now = true;
					} else if (fmt == MTLPixelFormatBGRA8Unorm || fmt == MTLPixelFormatBGRA8Unorm_sRGB) {
						fc_color[2] = static_cast<float>(w0 & 0xffu) / 255.0f;
						fc_color[1] = static_cast<float>((w0 >> 8u) & 0xffu) / 255.0f;
						fc_color[0] = static_cast<float>((w0 >> 16u) & 0xffu) / 255.0f;
						fc_color[3] = static_cast<float>((w0 >> 24u) & 0xffu) / 255.0f;
						fc_clear_now = true;
					}
					static std::atomic<uint32_t> s_fc_log {0};
					if (s_fc_log.fetch_add(1) < 24) {
						std::fprintf(stderr, "[FcClear] flip=%llu rt=0x%llx cmask=0x%llx fmt=%lu clear=%08x:%08x applied=%d\n",
						             static_cast<unsigned long long>(flip), static_cast<unsigned long long>(rt0.base.addr),
						             static_cast<unsigned long long>(rt0.cmask.addr), static_cast<unsigned long>(fmt), w0, w1,
						             fc_clear_now ? 1 : 0);
					}
				}
			}
			// KYTY_CLEAR_HDR_FIRST=1 (experiment): clear a screen-size RG11B10 target to zero on its first pass of each presented frame. The game
			// accumulates lights into such targets with additive blending and no declared meta clear, and a target that is never cleared
			// keeps the previous frame (or an aliased surface) under the lights: NaN garbage that grows until the picture is green/white noise.
			static const bool s_clear_hdr_first = KYTY_ENV("KYTY_CLEAR_HDR_FIRST") != nullptr;
			// =2 widens it to RGBA16Float targets and quarter-resolution sizes.
			static const bool s_clear_hdr_wide = KYTY_ENV("KYTY_CLEAR_HDR_FIRST") != nullptr && KYTY_ENV("KYTY_CLEAR_HDR_FIRST")[0] == '2';
			const bool hdr_candidate = s_clear_hdr_wide ? ((fmt == MTLPixelFormatRG11B10Float || fmt == MTLPixelFormatRGBA16Float) && width >= 400 && height >= 225)
			                                            : (fmt == MTLPixelFormatRG11B10Float && width >= 800 && height >= 450);
			if (s_clear_hdr_first && !fc_clear_now && !mipped_rt && hdr_candidate) {
				static std::mutex s_ch_mutex;
				static std::unordered_map<uint64_t, uint64_t> s_ch_flip;
				const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
				std::lock_guard<std::mutex> ch_lock(s_ch_mutex);
				const auto [ch_it, ch_new] = s_ch_flip.try_emplace(rt0.base.addr, flip);
				if (ch_new || ch_it->second != flip) {
					ch_it->second = flip;
					fc_clear_now = true;
					for (uint32_t c = 0; c < 4; ++c) fc_color[c] = 0.0f;
				}
			}
			if (PassTraceActive()) {
				// What the guest declares about this target's metadata: a DCC/CMASK fast-cleared target reads as its clear colour where nothing was drawn.
				std::fprintf(stderr, "[PassTrace]   RTMETA slot=%u 0x%llx %ux%u f%lu tile=%u dcc=%d/0x%llx cmask=0x%llx fast=%d clear=%08x:%08x metaclear=%d\n", slot,
				             static_cast<unsigned long long>(rt0.base.addr), width, height, static_cast<unsigned long>(fmt), static_cast<unsigned>(rt0.attrib3.tile_mode),
				             rt0.info.dcc_compression_enable ? 1 : 0, static_cast<unsigned long long>(rt0.dcc_addr.addr), static_cast<unsigned long long>(rt0.cmask.addr),
				             rt0.info.cmask_fast_clear_enable ? 1 : 0, rt0.clear_word0.word0, rt0.clear_word1.word1, fc_clear_now ? 1 : 0);
			}
			pass_desc.color_attachments[slot].load_action =
			    (s_clear_rt || fc_clear_now) ? MTLLoadActionClear : MTLLoadActionLoad;
			pass_desc.color_attachments[slot].store_action = MTLStoreActionStore;
			if (PassTraceSentinel() && (fmt == MTLPixelFormatRG11B10Float || fmt == MTLPixelFormatRGBA16Float || fmt == MTLPixelFormatRGBA32Float)) {
				pass_desc.color_attachments[slot].load_action = MTLLoadActionClear;
				pass_desc.color_attachments[slot].clear_color[0] = 1024.0f;
				pass_desc.color_attachments[slot].clear_color[1] = 0.5f;
				pass_desc.color_attachments[slot].clear_color[2] = 0.5f;
				pass_desc.color_attachments[slot].clear_color[3] = 1.0f;
			} else if (s_clear_rt) {
				pass_desc.color_attachments[slot].clear_color[0] = 1.0f;
				pass_desc.color_attachments[slot].clear_color[1] = 0.0f;
				pass_desc.color_attachments[slot].clear_color[2] = 1.0f;
				pass_desc.color_attachments[slot].clear_color[3] = 1.0f;
			} else if (fc_clear_now) {
				for (uint32_t c = 0; c < 4; ++c) pass_desc.color_attachments[slot].clear_color[c] = fc_color[c];
			}

			// Only consider displayable color formats:
			// RG11B10Float (92), RGBA8 (70/71), BGRA8 (80/81), RGB10A2 (90), RGBA16 (115/110)
			// Exclude non-color / auxiliary formats: RG16Float (65 - motion vectors), R8, RG8, etc.
			bool is_displayable_color = (fmt == MTLPixelFormatRG11B10Float ||
			                             fmt == MTLPixelFormatRGBA8Unorm ||
			                             fmt == MTLPixelFormatRGBA8Unorm_sRGB ||
			                             fmt == MTLPixelFormatBGRA8Unorm ||
			                             fmt == MTLPixelFormatBGRA8Unorm_sRGB ||
			                             fmt == MTLPixelFormatRGB10A2Unorm ||
			                             fmt == MTLPixelFormatRGBA16Float ||
			                             fmt == MTLPixelFormatRGBA16Unorm);

			if (slot == 0 && width >= 960 && height >= 540 && is_displayable_color) {
				s_rt_by_format[static_cast<uint32_t>(fmt)] = color_tex;
				s_last_rt_tex = color_tex;
				s_last_rt_addr.store(rt0.base.addr, std::memory_order_relaxed);
				s_last_rt_width.store(width, std::memory_order_relaxed);
				s_last_rt_height.store(height, std::memory_order_relaxed);
				s_last_rt_fmt.store(static_cast<uint32_t>(fmt), std::memory_order_relaxed);
			} else if (slot == 0 && s_last_rt_tex == nil && is_displayable_color) {
				s_last_rt_tex = color_tex;
				s_last_rt_addr.store(rt0.base.addr, std::memory_order_relaxed);
				s_last_rt_width.store(width, std::memory_order_relaxed);
				s_last_rt_height.store(height, std::memory_order_relaxed);
				s_last_rt_fmt.store(static_cast<uint32_t>(fmt), std::memory_order_relaxed);
			}
		} else {
			static std::atomic<uint32_t> s_rt_err {0};
			if (s_rt_err.fetch_add(1) < 5) {
				std::fprintf(stderr, "[MetalRenderer] Failed to create color_tex view for rt=0x%llx %ux%u fmt=%u bpr=%zu!\n",
				             (unsigned long long)rt0.base.addr, width, height, (uint32_t)fmt, bytes_per_row);
			}
		}
	}

	// Depth render target
	if (dt.z_read_base_addr != 0 && dt.z_info.format != Prospero::DepthFormat::kInvalid) {
		MTLPixelFormat depth_fmt = MetalFormatFromDepthFormat(dt.z_info.format, false);
		if (depth_fmt != MTLPixelFormatInvalid) {
			// One depth surface per guest address, kept across passes: depth written by one pass is tested by the next, and a
			// later reader of the same memory finds it through the surface converter.
			struct DepthSurface {
				id<MTLTexture> tex = nil;
				uint32_t w = 0, h = 0;
				MTLPixelFormat fmt = MTLPixelFormatInvalid;
				uint64_t used_flip = 0;
			};
			static std::unordered_map<uint64_t, DepthSurface> s_depth_by_addr;
			id<MTLDevice> dev = MetalContext::Instance().GetDevice();
			// The depth surface has the extent DB_DEPTH_SIZE_XY declares (what the Vulkan path uses), not the render area of the pass.
			const uint32_t depth_w = dt.size.valid ? static_cast<uint32_t>(dt.size.x_max) + 1u : width;
			const uint32_t depth_h = dt.size.valid ? static_cast<uint32_t>(dt.size.y_max) + 1u : height;
			// The game renders depth at transient addresses that change from frame to frame: a surface kept per address forever
			// grew by a 6 MB private texture per frame (hundreds alive, tens of GB in a long session). Surfaces not bound for
			// kDepthEvictFlips presented frames are dropped, together with the registry entries that still point at them.
			constexpr uint64_t kDepthEvictFlips = 120;
			const uint64_t depth_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
			{
				static uint64_t s_depth_sweep_flip = 0;
				if (depth_flip >= s_depth_sweep_flip + 30) {
					s_depth_sweep_flip = depth_flip;
					for (auto it = s_depth_by_addr.begin(); it != s_depth_by_addr.end();) {
						if (it->first != dt.z_read_base_addr && it->second.used_flip + kDepthEvictFlips < depth_flip) {
							ForgetGpuWriter(it->first, it->second.tex);
							it = s_depth_by_addr.erase(it);
						} else {
							++it;
						}
					}
				}
			}
			DepthSurface& ds = s_depth_by_addr[dt.z_read_base_addr];
			ds.used_flip = depth_flip;
			if (AddrLogWanted(dt.z_read_base_addr))
				std::fprintf(stderr, "[AddrLog] flip=%llu DEPTH-pass addr=0x%llx pass=%ux%u fmt=%lu existing=%lux%lu\n", static_cast<unsigned long long>(depth_flip),
				             static_cast<unsigned long long>(dt.z_read_base_addr), width, height, static_cast<unsigned long>(depth_fmt),
				             ds.tex != nil ? (unsigned long)ds.tex.width : 0ul, ds.tex != nil ? (unsigned long)ds.tex.height : 0ul);
			bool fresh = false;
			if (!ds.tex || ds.w != depth_w || ds.h != depth_h || ds.fmt != depth_fmt) {
				MTLTextureDescriptor* d_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth_fmt
				                                                                                  width:depth_w
				                                                                                 height:depth_h
				                                                                              mipmapped:NO];
				d_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
				d_desc.storageMode = MTLStorageModePrivate;
				ds.tex = KytyNewTexture(dev, d_desc, __LINE__);
				ds.w = depth_w;
				ds.h = depth_h;
				ds.fmt = depth_fmt;
				fresh = true;
			}

			if (ds.tex) {
				pass_desc.has_depth = true;
				pass_desc.depth_attachment.texture = ds.tex;
				if (dt.z_info.htile_acceleration && dt.htile_data_base_addr != 0) RegisterHtile(dt.htile_data_base_addr, dt.z_read_base_addr);
				const bool htile_clear = TakePendingDepthClear(dt.z_read_base_addr);
				const bool clear = fresh || depth_clear_draw || htile_clear;
				pass_desc.depth_attachment.load_action = clear ? MTLLoadActionClear : MTLLoadActionLoad;
				pass_desc.depth_attachment.store_action = MTLStoreActionStore;
				pass_desc.depth_attachment.clear_depth = clear ? static_cast<double>(context.GetDepthClearValue()) : 1.0;
				RecordComputeStorage(dt.z_read_base_addr, ds.tex, Prospero::TileMode::kDepth);

				if (pass_has_stencil) {
					// One Stencil8 surface per guest stencil address, kept across passes like the depth surface.
					struct StencilSurface {
						id<MTLTexture> tex = nil;
						uint32_t w = 0, h = 0;
						uint64_t used_flip = 0;
					};
					static std::unordered_map<uint64_t, StencilSurface> s_stencil_by_addr;
					{
						// Same transient addresses as the depth surfaces: drop the ones not used for a while.
						static uint64_t s_stencil_sweep_flip = 0;
						if (depth_flip >= s_stencil_sweep_flip + 30) {
							s_stencil_sweep_flip = depth_flip;
							for (auto it = s_stencil_by_addr.begin(); it != s_stencil_by_addr.end();) {
								if (it->first != dt.stencil_read_base_addr && it->second.used_flip + kDepthEvictFlips < depth_flip) {
									it = s_stencil_by_addr.erase(it);
								} else {
									++it;
								}
							}
						}
					}
					StencilSurface& ss = s_stencil_by_addr[dt.stencil_read_base_addr];
					ss.used_flip = depth_flip;
					bool stencil_fresh = false;
					if (!ss.tex || ss.w != depth_w || ss.h != depth_h) {
						MTLTextureDescriptor* s_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatStencil8
						                                                                                  width:depth_w
						                                                                                 height:depth_h
						                                                                              mipmapped:NO];
						s_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
						s_desc.storageMode = MTLStorageModePrivate;
						ss.tex = KytyNewTexture(dev, s_desc, __LINE__);
						ss.w = depth_w;
						ss.h = depth_h;
						stencil_fresh = true;
					}
					if (ss.tex) {
						pass_desc.has_stencil = true;
						pass_desc.stencil_attachment.texture = ss.tex;
						const bool sclear = stencil_fresh || stencil_clear_draw;
						pass_desc.stencil_attachment.load_action = sclear ? MTLLoadActionClear : MTLLoadActionLoad;
						pass_desc.stencil_attachment.store_action = MTLStoreActionStore;
						pass_desc.stencil_attachment.clear_stencil = sclear ? context.GetStencilClearValue() : 0u;
					}
				}
			}
		}
	}

	if (pass_desc.color_attachment_count > 0 || pass_desc.has_depth) {
		if (pass_desc.color_attachment_count > 1 && KYTY_ENV("KYTY_LOG_MRT") != nullptr) {
			static std::atomic<uint32_t> seen_slots {0};
			const uint32_t slots = NativeColorTargetMask(context);
			if ((slots & ~seen_slots.fetch_or(slots)) != 0) {
				std::fprintf(stderr, "[MRT] slots=%x target_mask=%08x shader_mask=%08x", NativeColorTargetMask(context),
				             context.GetRenderTargetMask(), context.GetShaderRegisters().m_cbShaderMask);
				for (uint32_t slot = 0; slot < color_layout.size(); ++slot) {
					const auto& color = color_layout[slot];
					if (color.address != 0) std::fprintf(stderr, " rt%u=%llx:%ux%u:%lu:m%u", slot,
					    (unsigned long long)color.address, color.width, color.height, (unsigned long)color.format, color.mip);
				}
				std::fprintf(stderr, "\n");
			}
		}
		s_last_pass_desc = pass_desc;
		s_last_pass_valid = true;
        const bool tracing=PassTraceFrags();
        MetalDrawExecutor::Instance().SetTraceVisibility(tracing);
        static const bool defer_patch=KYTY_ENV("KYTY_METAL_TESS_DEFER_LOAD_PASS")!=nullptr;
        const bool defer=prepare_patch && defer_patch && !tracing && !PassTraceActive() &&
            !PassTimerEnabled() && CanDeferLoadOnlyRenderPass(pass_desc);
        if(defer) {
            // Preserve ordering and pending fills, but do not open an empty
            // render encoder just to end it before LS/HS dispatch. The patch
            // path opens the same attachments after compute has completed.
            MetalContext::Instance().EndCurrentEncoder();
            static uint64_t deferred=0;
            if(++deferred<=4 || deferred%10000==0)
                std::fprintf(stderr,"[TessDeferredPass] count=%llu\n",(unsigned long long)deferred);
        }
		if (defer || MetalDrawExecutor::Instance().BeginRenderPass(pass_desc)) {
			s_pass_colors = color_layout;
			s_pass_z_addr = dt.z_read_base_addr;
			s_pass_stencil_addr = pass_desc.has_stencil ? dt.stencil_read_base_addr : 0ull;
			s_pass_width = width;
			s_pass_height = height;
			s_pass_z_format = dt.z_info.format;
		}
	}
}

static std::atomic<uint64_t> s_draw_seq {0};

static std::atomic<uint64_t> s_pending_indirect_addr {0};

// Multi-draw predicate: copies max_count entries of `stride` bytes from the game's arguments into a pooled
// scratch buffer and zeroes instanceCount (dword 1 of both AMD and Metal layouts) for entries >= *count.
// The game's own arguments are left untouched. Runs as its own compute encoder; the render pass is ended
// around it and reopened with loadAction = Load so the frame content is kept.
static id<MTLBuffer> s_multi_draw_buffer = nil;

static bool PrepareMultiDrawArguments(const PendingIndirectDraw& p, uint64_t vs_hash) {
	s_multi_draw_buffer = nil;
	if (p.max_count == 0) return false;
	const size_t argument_bytes = p.indexed ? 20u : 16u;
	const size_t bytes = static_cast<size_t>(p.max_count - 1) * p.stride + argument_bytes;
	const auto args = MetalBufferManager::Instance().GetBufferForGuestRange(p.args_addr, bytes);
	const auto count = p.count_addr ? MetalBufferManager::Instance().GetBufferForGuestRange(p.count_addr, 4)
	                                : MetalBufferAllocation {};
	if (args.buffer == nil || (p.count_addr && count.buffer == nil)) return false;
	uint32_t index_limit = 0;
	if (p.indexed) {
		const auto indices = MetalBufferManager::Instance().GetBufferForGuestRange(p.index_base, p.index_bytes);
		if (indices.buffer == nil || indices.offset > indices.buffer.length) return false;
		const uint64_t available = std::min<uint64_t>(p.index_bytes, indices.buffer.length - indices.offset);
		index_limit = static_cast<uint32_t>(std::min<uint64_t>(UINT32_MAX, available / (p.index_type == 1u ? 4u : 2u)));
	}
	MetalDrawExecutor::Instance().EndRenderPass();
	id<MTLCommandBuffer> command = MetalContext::Instance().GetCurrentCommandBuffer();
	static MetalMultiDrawIndirect prepare;
	s_multi_draw_buffer = prepare.Encode(command, args.buffer, args.offset, count.buffer, count.offset,
	                                    p.max_count, p.stride, p.indexed, index_limit);
	if (s_multi_draw_buffer == nil) return false;

	// Optional, bounded CPU inspection after this GPU snapshot has completed,
	// before any draw state is set. Normal rendering never reads these arguments.
	if (const char* hash = KYTY_ENV("KYTY_MDI_TRACE_HASH");
	    hash != nullptr && std::strtoull(hash, nullptr, 0) == vs_hash) {
		static uint32_t packets = 0;
		const uint32_t limit = KYTY_ENV("KYTY_MDI_TRACE_N") ? std::strtoul(KYTY_ENV("KYTY_MDI_TRACE_N"), nullptr, 0) : 4u;
		if (packets < limit) {
			const uint32_t packet = ++packets;
			char label[160];
			std::snprintf(label, sizeof(label), "mdi_snapshot vs=0x%016llx args=0x%llx max=%u stride=%u",
			              (unsigned long long)vs_hash, (unsigned long long)p.args_addr, p.max_count, p.stride);
			KytyFaultOpSet(label);
			MetalContext::Instance().CommitCommandBuffer(true);
			const auto* data = static_cast<const uint32_t*>(s_multi_draw_buffer.contents);
			for (uint32_t k = 0; k < std::min(p.max_count, 8u); ++k) {
				const uint32_t* cooked = data + k * (MetalMultiDrawIndirect::RecordBytes / 4);
				const uint32_t* raw = cooked + MetalMultiDrawIndirect::OriginalArgumentsOffset / 4;
				std::fprintf(stderr, "[MdiArgs] packet=%u k=%u vs=0x%016llx args=0x%llx indexed=%d raw=%u,%u,%u,%d,%u gpu_count=%u index_limit=%u cooked=%u,%u,%u,%d,%u\n",
				             packet, k, (unsigned long long)vs_hash, (unsigned long long)p.args_addr, p.indexed,
				             raw[0], raw[1], raw[2], int32_t(raw[3]), raw[4], raw[5], raw[6],
				             cooked[0], cooked[1], cooked[2], int32_t(cooked[3]), cooked[4]);
			}
			std::fflush(stderr);
		}
	}
	if (s_last_pass_valid) {
		MetalRenderPassDesc reopen = s_last_pass_desc;
		for (uint32_t i = 0; i < reopen.color_attachment_count; ++i)
			reopen.color_attachments[i].load_action = MTLLoadActionLoad;
		if (reopen.has_depth) reopen.depth_attachment.load_action = MTLLoadActionLoad;
		if (reopen.has_stencil) reopen.stencil_attachment.load_action = MTLLoadActionLoad;
		MetalDrawExecutor::Instance().BeginRenderPass(reopen);
	}
	return true;
}

static bool MultiDrawHasPreparedArguments(const PendingIndirectDraw& p) {
	return p.indexed || p.count_addr != 0;
}

static uint32_t MultiDrawArgumentsStride(const PendingIndirectDraw& p) {
	return MultiDrawHasPreparedArguments(p) ? MetalMultiDrawIndirect::RecordBytes : p.stride;
}

static id<MTLBuffer> MultiDrawArguments(const PendingIndirectDraw& p, uint64_t& base_offset) {
	base_offset = 0;
	if (MultiDrawHasPreparedArguments(p)) return s_multi_draw_buffer;
	const auto alloc = MetalBufferManager::Instance().GetBufferForGuestRange(p.args_addr, static_cast<size_t>(p.max_count) * p.stride);
	base_offset = alloc.offset;
	return alloc.buffer;
}

static std::mutex s_pending_indirect_mutex;
static PendingIndirectDraw s_pending_indirect {};

void SetPendingIndirectDraw(PendingIndirectDraw pending) {
	std::lock_guard<std::mutex> lock(s_pending_indirect_mutex);
	s_pending_indirect = pending;
}

PendingIndirectDraw TakePendingIndirectDraw() {
	std::lock_guard<std::mutex> lock(s_pending_indirect_mutex);
	PendingIndirectDraw out = s_pending_indirect;
	s_pending_indirect = PendingIndirectDraw {};
	return out;
}

static std::mutex s_cs_written_mutex;
static std::unordered_map<uint64_t, void*> s_cs_written_by_addr;

void RegisterComputeWrittenImage(uint64_t addr, void* texture) {
	if (addr == 0 || texture == nullptr) {
		return;
	}
	static const bool s_log_reg = KYTY_ENV("KYTY_LOG_REG") != nullptr;
	static std::atomic<uint32_t> s_reg_n {0};
	if (s_log_reg && addr >= 0x8179000000ull && addr < 0x817c000000ull && s_reg_n.fetch_add(1) < 40) {
		id<MTLTexture> rt = (__bridge id<MTLTexture>)texture;
		std::fprintf(stderr, "[Reg] addr=0x%llx tex=%p %lux%lux%lu fmt=%lu usage=%lu storage=%lu\n", (unsigned long long)addr, texture,
		             (unsigned long)rt.width, (unsigned long)rt.height, (unsigned long)rt.depth,
		             (unsigned long)rt.pixelFormat, (unsigned long)rt.usage, (unsigned long)rt.storageMode);
	}
	std::lock_guard<std::mutex> lock(s_cs_written_mutex);
	// The registry owns its textures: a raw pointer dangled once the texture cache replaced the object, and
	// the next lookup then called into freed (or reused) memory. A replaced texture may still be referenced by
	// in-flight command buffers (argument-buffer handles are not retained), so it is released late.
	static std::deque<void*> s_graveyard;
	const auto it = s_cs_written_by_addr.find(addr);
	if (it != s_cs_written_by_addr.end()) {
		if (it->second == texture) {
			return;
		}
		s_graveyard.push_back(it->second);
		while (s_graveyard.size() > 512) {
			CFRelease(s_graveyard.front());
			s_graveyard.pop_front();
		}
		it->second = const_cast<void*>(CFRetain(texture));
		return;
	}
	s_cs_written_by_addr[addr] = const_cast<void*>(CFRetain(texture));
}

void* GetComputeWrittenImageForAddress(uint64_t addr) {
	std::lock_guard<std::mutex> lock(s_cs_written_mutex);
	const auto it = s_cs_written_by_addr.find(addr);
	return it != s_cs_written_by_addr.end() ? it->second : nullptr;
}

uint64_t MetalDrawSequence() {
	return s_draw_seq.load(std::memory_order_relaxed);
}

// Guest textures are sampled and, for storage-image bindings, written by compute. Writes are
// only allowed for formats that Metal exposes as writable; others stay read-only.
static MTLTextureUsage GuestTextureUsage(MTLPixelFormat format) {
	switch (format) {
		case MTLPixelFormatR8Unorm:
		case MTLPixelFormatRG8Unorm:
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatRGBA8Uint:
		case MTLPixelFormatR16Float:
		case MTLPixelFormatRG16Float:
		case MTLPixelFormatRGBA16Float:
		case MTLPixelFormatRGBA16Unorm:
		case MTLPixelFormatR32Float:
		case MTLPixelFormatRG32Float:
		case MTLPixelFormatRGBA32Float:
		case MTLPixelFormatR32Uint:
		case MTLPixelFormatRG32Uint:
		case MTLPixelFormatRGBA32Uint:
		// Integer views of byte-addressed copies (the UI atlas kernel writes R8 data as R8Uint): writes were dropped
		// with ShaderRead only, leaving the atlas empty.
		case MTLPixelFormatR8Uint:
		case MTLPixelFormatR8Sint:
		case MTLPixelFormatRG8Uint:
		case MTLPixelFormatRG8Sint:
		case MTLPixelFormatRGBA8Sint:
		case MTLPixelFormatR16Uint:
		case MTLPixelFormatR16Sint:
		case MTLPixelFormatRG16Uint:
		case MTLPixelFormatRG16Sint:
		case MTLPixelFormatRGBA16Uint:
		case MTLPixelFormatRGBA16Sint:
		case MTLPixelFormatR32Sint:
		case MTLPixelFormatRG32Sint:
		case MTLPixelFormatRGBA32Sint:
		case MTLPixelFormatRGB10A2Unorm:  // flip/composite output format (fmt 90); writes were dropped with ShaderRead only
		case MTLPixelFormatRG11B10Float:
			return MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
		default:
			return MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	}
}

struct CachedGuestTex {
	id<MTLTexture> tex = nil;
	bool had_nz = false;
	uint64_t serial = 0;
	bool cs_written = false; // a compute shader owns the content: never refresh it from (empty) guest memory
	Prospero::TileMode tile = Prospero::TileMode::kLinear;
	uint64_t src_bytes = 0;    // extent of the guest bytes the copy was decoded from (0: a live view of guest memory, never stale)
	uint64_t src_hash = 0;     // GuestTexSourceHash of those bytes at decode time
	uint64_t checked_flip = 0;
	uint64_t used_flip = 0;    // last flip that bound it (0: not yet stamped)
    bool immutable_sample=false; // never hand out this copy to a potentially writable binding
};
static std::unordered_map<uint64_t, CachedGuestTex> s_guest_textures;

// Decoded copies are rebuilt from guest memory on demand, so copies no draw has bound for KYTY_GUEST_TEX_EVICT_FLIPS flips
// (opt-in, e.g. 900 = ~30 s; unset or 0 keeps everything) are dropped once per 60 flips. Opt-in because view caches are keyed by
// the texture object's address (ApplyDstSel, ReinterpretFormat): a freed copy whose address is reused by a new texture would get
// the old object's view back. Fix those keys before enabling it by default: the cache grew by every scene the game ever showed
// (10k copies, 3+ GB after a menu tour and a match). Copies a compute shader wrote hold GPU-only content and are kept.
static void EvictIdleGuestTextures(uint64_t flip) {
	static const uint64_t s_after = [] {
		const char* v = KYTY_ENV("KYTY_GUEST_TEX_EVICT_FLIPS");
		return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull;
	}();
	static uint64_t s_swept = 0;
	if (s_after == 0 || flip < s_swept + 60) return;
	s_swept = flip;
	size_t n = 0, bytes = 0;
	for (auto it = s_guest_textures.begin(); it != s_guest_textures.end();) {
		auto& e = it->second;
		if (e.used_flip == 0) e.used_flip = flip;
		if (!e.cs_written && flip > e.used_flip + s_after) {
			++n;
			bytes += e.tex != nil ? static_cast<size_t>(e.tex.allocatedSize) : 0;
			it = s_guest_textures.erase(it);
		} else {
			++it;
		}
	}
	static uint64_t s_total = 0;
	s_total += n;
	if (n != 0 && KYTY_ENV("KYTY_MEM_LOG") != nullptr) {
		std::fprintf(stderr, "[TexEvict] flip=%llu dropped %zu idle copies (%zu MB), %llu so far\n", (unsigned long long)flip, n, bytes >> 20,
		             (unsigned long long)s_total);
	}
}

// A decoded copy of guest texture bytes goes stale when the CPU writes new content to the same memory (texture streaming into a
// recycled pool block, the FC News promo images, the profile badge): the native Metal path does not page-protect guest memory
// (pageManager.cpp), so nothing else reports the write and the old copy (often garbage that was there first) stayed on screen for
// good. The source bytes are hashed when the copy is made and compared once per flip: the whole range up to 64 KiB, else four
// 512-byte windows spread over it (one guarded read each). KYTY_GUEST_TEX_NO_REFRESH=1 restores the old behaviour.
static uint64_t GuestTexSourceHash(uint64_t addr, uint64_t bytes) {
	constexpr uint64_t kWhole = 64u << 10, kWindow = 512, kWindows = 4;
	uint8_t  buf[kWindow];
	uint64_t h = 14695981039346656037ull;
	const auto mix = [&](const uint8_t* p, size_t n) {
        size_t k=0;
		for (; k + 8 <= n; k += 8) {
			uint64_t v;
			std::memcpy(&v, p + k, 8);
			h = (h ^ v) * 1099511628211ull;
		}
        // The old loop silently ignored every texture smaller than 8 bytes.
        for(;k<n;++k)h=(h^p[k])*1099511628211ull;
	};
	if (bytes <= kWhole) {
		std::vector<uint8_t> all(bytes);
		if (!Libs::LibKernel::Memory::TryReadBacking(addr, all.data(), bytes)) return 0;
		mix(all.data(), all.size());
		return h;
	}
	for (uint64_t i = 0; i < kWindows; ++i) {
		const uint64_t off = (bytes - kWindow) * i / (kWindows - 1);
		if (!Libs::LibKernel::Memory::TryReadBacking(addr + off, buf, kWindow)) return 0;
		mix(buf, kWindow);
	}
	return h;
}
static void NoteGuestTexSource(uint64_t addr, uint64_t bytes) {
	const auto it = s_guest_textures.find(addr);
	if (it == s_guest_textures.end() || bytes == 0) return;
	it->second.src_bytes = bytes;
	it->second.src_hash = GuestTexSourceHash(addr, bytes);
	it->second.checked_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
}
// A compute dispatch's read-only images are checked at every dispatch instead: the texture copy kernel (guest e5941d54, Metal
// 0xa3465640...) streams textures and UI images through one staging block that the CPU refills before each copy (six dispatches in a
// row copied 64x64 tiles of one 512x512 atlas from 0x81b4fc0000 and all got the first cached copy).
static bool s_guest_tex_check_each = false;
// False when the guest bytes behind a cached copy changed since it was decoded (checked once per flip, or per compute dispatch).
static bool GuestTexStillCurrent(CachedGuestTex& e, uint64_t addr) {
	static const bool s_off = KYTY_ENV("KYTY_GUEST_TEX_NO_REFRESH") != nullptr;
	if (s_off || e.cs_written || e.src_bytes == 0) return true;
	const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	if (e.checked_flip == flip && !s_guest_tex_check_each) return true;
	e.checked_flip = flip;
	const uint64_t h = GuestTexSourceHash(addr, e.src_bytes);
	if (h == 0 || h == e.src_hash) return true;
	static uint64_t s_window_flip = 0, s_window_count = 0, s_window_bytes = 0;
	++s_window_count;
	s_window_bytes += e.src_bytes;
	if (flip >= s_window_flip + 300) {
		std::fprintf(stderr, "[TexRefresh] flip=%llu: %llu copies (%llu MB of guest bytes) decoded again since flip %llu\n", static_cast<unsigned long long>(flip),
		             static_cast<unsigned long long>(s_window_count), static_cast<unsigned long long>(s_window_bytes >> 20), static_cast<unsigned long long>(s_window_flip));
		s_window_flip = flip;
		s_window_count = 0;
		s_window_bytes = 0;
	}
	static std::atomic<uint32_t> s_logged {0};
	if (s_logged.fetch_add(1) < 32) {
		std::fprintf(stderr, "[TexRefresh] flip=%llu addr=0x%llx %lux%lu f%lu bytes=%llu: guest bytes changed, decoding again\n",
		             static_cast<unsigned long long>(flip), static_cast<unsigned long long>(addr), static_cast<unsigned long>(e.tex.width),
		             static_cast<unsigned long>(e.tex.height), static_cast<unsigned long>(e.tex.pixelFormat), static_cast<unsigned long long>(e.src_bytes));
	}
	return false;
}
// Zero-content textures are re-detiled on every bind otherwise (no cache hit):
// a 2048x2048 detile per draw is what collapsed FPS to ~0.8. Refresh them only
// every kZeroTexRefreshBinds lookups instead.
static constexpr uint64_t kZeroTexRefreshBinds = 512;
static uint64_t s_guest_tex_serial = 0;
static void MarkGuestTexComputeWritten(uint64_t addr) {
	const auto it = s_guest_textures.find(addr);
	if (it != s_guest_textures.end()) {
        if(it->second.immutable_sample)s_guest_textures.erase(it);
        else it->second.cs_written = true;
    }
}
static auto DetileToLinear(std::span<const uint8_t> src, uint32_t width, uint32_t height,
                                Prospero::BufferFormat format, Prospero::TileMode tile,
                                std::vector<uint8_t>& out, uint32_t& pitch) -> bool {
	uint32_t element_bytes = Prospero::NumBytesPerElement(format);
	uint32_t block_w = 1;
	uint32_t block_h = 1;
	if (element_bytes == 0) {
		const uint32_t bc_bytes = Prospero::BlockCompressedBytesPerBlock(format);
		if (bc_bytes == 8 || bc_bytes == 16) {
			element_bytes = bc_bytes;
			block_w = 4;
			block_h = 4;
		} else {
			return false;
		}
	}
	const uint32_t w_elems = (width + block_w - 1) / block_w;
	const uint32_t h_elems = (height + block_h - 1) / block_h;
    if(!w_elems || !h_elems || uint64_t(w_elems)*element_bytes*h_elems>MaxCpuTextureSnapshotBytes)return false;
    pitch=w_elems*element_bytes;
    if(tile==Prospero::TileMode::kLinear) {
        const size_t bytes=size_t(pitch)*h_elems;
        if(src.size()<bytes)return false;
        out.assign(src.begin(),src.begin()+bytes);return true;
    }
	uint32_t block_bytes = 0;
	uint32_t block_width = 0;
	uint32_t block_height = 0;
	bool standard64 = false;
	switch (tile) {
		case Prospero::TileMode::kStandard4KB:
			block_bytes = 4096;
			block_width = element_bytes <= 2 ? 64u : (element_bytes <= 8 ? 32u : 16u);
			break;
		case Prospero::TileMode::kStandard64KB:
		case Prospero::TileMode::kPrt:
		case Prospero::TileMode::kDepth:
		case Prospero::TileMode::kRenderTarget:
			block_bytes  = 65536;
			block_width  = element_bytes <= 2 ? 256u : (element_bytes <= 8 ? 128u : 64u);
			standard64   = true;
			break;
		default: return false;
	}
	block_height = block_bytes / (block_width * element_bytes);
	if (block_height == 0) {
		return false;
	}
    const auto needed=LegacyDetileSourceSize(w_elems,h_elems,element_bytes,block_bytes,block_width,block_height);
    if(!needed || src.size()<needed)return false;
    out.assign(size_t(pitch)*h_elems,0);
	// Common element sizes use fixed-size copies and precomputed tile offsets.
	// Keep the reference path for unusual element sizes and A/B diagnostics.
	static const bool legacy_scalar = KYTY_ENV("KYTY_LEGACY_CPU_DETILE") != nullptr;
	if (!legacy_scalar) {
		const auto copy = [&]<uint32_t Bytes>() {
			return LegacyDetileRows<Bytes>(src, out, w_elems, h_elems, block_bytes,
			                       block_width, block_height, standard64);
		};
		switch (element_bytes) {
			case 1: return copy.operator()<1>();
			case 2: return copy.operator()<2>();
			case 4: return copy.operator()<4>();
			case 8: return copy.operator()<8>();
			case 16: return copy.operator()<16>();
			default: break;
		}
	}
	const uint32_t blocks_per_row = (w_elems + block_width - 1) / block_width;
	for (uint32_t y = 0; y < h_elems; ++y) {
		for (uint32_t x = 0; x < w_elems; ++x) {
			const uint32_t bx = x / block_width;
			const uint32_t by = y / block_height;
			const uint32_t sx = x % block_width;
			const uint32_t sy = y % block_height;
			const uint32_t block_index = by * blocks_per_row + bx;
			const uint32_t offset = block_index * block_bytes +
			                        (standard64 ? Standard64Offset(sx, sy, element_bytes)
			                                    : StandardOffset(sx, sy, element_bytes));
			uint8_t* dst = out.data() + static_cast<size_t>(y) * pitch + x * element_bytes;
			if(offset>src.size() || element_bytes>src.size()-offset ||
               (offset%block_bytes)>block_bytes-element_bytes)return false;
            std::memcpy(dst,src.data()+offset,element_bytes);
		}
	}
	return true;
}
// The guest bytes DetileToLinear reads for that image (whole tiles), 0 when it cannot decode it.
static uint64_t DetileSourceBytes(uint32_t width, uint32_t height, Prospero::BufferFormat format, Prospero::TileMode tile) {
	uint32_t element_bytes = Prospero::NumBytesPerElement(format), block = 1;
	if (element_bytes == 0) {
		element_bytes = Prospero::BlockCompressedBytesPerBlock(format);
		block = 4;
		if (element_bytes != 8 && element_bytes != 16) return 0;
	}
	const uint64_t w_elems = (width + block - 1) / block, h_elems = (height + block - 1) / block;
	if (tile == Prospero::TileMode::kLinear) return w_elems * h_elems * element_bytes;
	if(tile!=Prospero::TileMode::kStandard4KB && tile!=Prospero::TileMode::kStandard64KB &&
       tile!=Prospero::TileMode::kPrt && tile!=Prospero::TileMode::kDepth && tile!=Prospero::TileMode::kRenderTarget)return 0;
    const bool     small = tile == Prospero::TileMode::kStandard4KB;
	const uint64_t tile_bytes = small ? 4096u : 65536u;
	const uint64_t tile_w = small ? (element_bytes <= 2 ? 64u : element_bytes <= 8 ? 32u : 16u)
	                              : (element_bytes <= 2 ? 256u : element_bytes <= 8 ? 128u : 64u);
	const uint64_t tile_h = tile_bytes / (tile_w * element_bytes);
	if (tile_h == 0) return 0;
	return LegacyDetileSourceSize(static_cast<uint32_t>(w_elems),static_cast<uint32_t>(h_elems),
        element_bytes,static_cast<uint32_t>(tile_bytes),static_cast<uint32_t>(tile_w),static_cast<uint32_t>(tile_h));
}


// Sizes of the long-lived Metal resource caches, appended to the KYTY_MEM_LOG line (finds which cache grows without bound). The
// command thread computes it (it owns most of these maps); the memory log only reads the text.
static std::mutex  s_cache_report_mutex;
static std::string s_cache_report;
static void UpdateCacheReport() {
	static const bool s_on = KYTY_ENV("KYTY_MEM_LOG") != nullptr;
	if (!s_on) return;
	static std::chrono::steady_clock::time_point s_last {};
	const auto now = std::chrono::steady_clock::now();
	if (now - s_last < std::chrono::seconds(3)) return;
	s_last = now;
	char text[512];
	const auto sum_tex = [](id<MTLTexture> t) -> size_t { return t != nil ? static_cast<size_t>(t.allocatedSize) : 0; };
	size_t gt_n = 0, gt_b = 0, rt_n = 0, rt_b = 0, cs_n = 0, cs_b = 0, al_n = 0, al_b = 0;
	for (const auto& [a, e]: s_guest_textures) { ++gt_n; gt_b += sum_tex(e.tex); }
	{
		std::lock_guard<std::mutex> lock(s_render_target_mutex);
		for (const auto& [a, by_format]: s_rt_by_addr) for (const auto& [f, rt]: by_format) { ++rt_n; rt_b += sum_tex(rt.tex); }
	}
	{
		std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
		for (const auto& [a, e]: s_cs_storage) { ++cs_n; cs_b += sum_tex(e.tex); }
	}
	{
		std::lock_guard<std::mutex> lock(s_aliased_mutex);
		for (const auto& [k, e]: s_aliased_images) { ++al_n; al_b += sum_tex(e.tex); }
	}
	size_t   pc_n = 0;
	uint64_t pc_b = 0;
	MetalBufferManager::Instance().CacheStats(&pc_n, &pc_b);
	std::snprintf(text, sizeof(text), " | guest_tex n=%zu %zuMB | rt n=%zu %zuMB | cs n=%zu %zuMB | aliased n=%zu %zuMB | page_cache n=%zu %lluMB", gt_n, gt_b >> 20, rt_n, rt_b >> 20, cs_n, cs_b >> 20, al_n, al_b >> 20, pc_n, static_cast<unsigned long long>(pc_b >> 20));
	std::string top;
	{
		std::lock_guard<std::mutex> alock(s_alloc_mutex);
		std::vector<std::pair<uint64_t, std::tuple<int, uint64_t, uint64_t>>> order;
		for (const auto& [k, v]: s_alloc_by_site) order.push_back({v, k});
		std::sort(order.begin(), order.end(), [](const auto& l, const auto& r2) { return l.first > r2.first; });
		for (size_t i = 0; i < order.size() && i < 6; ++i) {
			char t[160];
			std::snprintf(t, sizeof(t), " [%s %016llx/%016llx +%lluMB]", std::get<0>(order[i].second) == 2 ? "CS" : "DRAW", static_cast<unsigned long long>(std::get<1>(order[i].second)),
			              static_cast<unsigned long long>(std::get<2>(order[i].second)), static_cast<unsigned long long>(order[i].first >> 20));
			top += t;
		}
	}
	std::string lines;
	{
		std::lock_guard<std::mutex> nlock(s_newres_mutex);
		std::vector<std::pair<uint64_t, int>> order;
		for (const auto& [ln, e]: s_newres_by_line) order.push_back({e.second, ln});
		std::sort(order.begin(), order.end(), [](const auto& l, const auto& r2) { return l.first > r2.first; });
		for (size_t i = 0; i < order.size() && i < 10; ++i) {
			char t[96];
			const auto& e = s_newres_by_line[order[i].second];
			std::snprintf(t, sizeof(t), " L%d:%llux/%lluMB", order[i].second, static_cast<unsigned long long>(e.first), static_cast<unsigned long long>(e.second >> 20));
			lines += t;
		}
	}
	std::lock_guard<std::mutex> lock(s_cache_report_mutex);
	s_cache_report = std::string(text) + " | top allocators:" + top + " | by line:" + lines;
}
std::string MetalCacheReport() {
	std::lock_guard<std::mutex> lock(s_cache_report_mutex);
	return s_cache_report;
}

static bool SnapshotTextureUpload(uint64_t addr,uint64_t bytes,uint32_t w,uint32_t h,
        Prospero::BufferFormat fmt,Prospero::TileMode tile,const char* path,std::vector<uint8_t>& out) {
    if(ReadCpuTextureSnapshot(addr,bytes,out,Libs::LibKernel::Memory::TryReadBacking))return true;
    static std::set<std::tuple<uint64_t,uint32_t,uint32_t,uint32_t,uint32_t>> seen;
    if(seen.size()<128 && seen.insert({addr,w,h,unsigned(fmt),unsigned(tile)}).second)
        std::fprintf(stderr,"[TexBackingMissing] path=%s addr=0x%llx %ux%u fmt=%u tile=%u bytes=%llu flip=%llu\n",
            path,(unsigned long long)addr,w,h,unsigned(fmt),unsigned(tile),(unsigned long long)bytes,
            (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load());
    return false;
}
// Owner-thread texture census: count cache decisions, actual successful
// texture creation/upload, and elapsed miss-path time. No refresh or
// synchronization policy changes. The 25-flip report is a bounded sample.
struct GuestTextureCensus {
    enum Reason : unsigned {NewAddress,Layout,ZeroRefresh,Changed,Reasons};
    struct Entry {uint64_t addr=0,calls=0,bytes=0,ns=0;uint32_t w=0,h=0,fmt=0,tile=0;};
    uint64_t first_flip=0,calls=0,rt=0,hit=0,invalid=0,miss=0,created=0,copy=0,view=0,bytes=0,ns=0,evicted_ns=0;
    uint64_t reasons[Reasons]{},reason_ns[Reasons]{};
    std::array<Entry,512> entries{};
    static bool Enabled(){static const bool on=[] {const char* v=std::getenv("KYTY_TEXTURE_CENSUS");return v&&v[0]=='1';}();return on;}
    void Begin(uint64_t flip){
        if(!first_flip)first_flip=flip;
        if(flip>=first_flip+25){
            std::fprintf(stderr,"[TextureCensus] flip_lo=%llu flip_hi=%llu calls=%llu rt_hits=%llu cache_hits=%llu invalid=%llu misses=%llu created=%llu copies=%llu views=%llu bytes=%llu miss_ms=%.3f new=%llu layout=%llu zero=%llu changed=%llu new_ms=%.3f layout_ms=%.3f zero_ms=%.3f changed_ms=%.3f evicted_ms=%.3f\n",
                (unsigned long long)first_flip,(unsigned long long)flip,(unsigned long long)calls,(unsigned long long)rt,
                (unsigned long long)hit,(unsigned long long)invalid,(unsigned long long)miss,(unsigned long long)created,
                (unsigned long long)copy,(unsigned long long)view,(unsigned long long)bytes,ns/1e6,
                (unsigned long long)reasons[0],(unsigned long long)reasons[1],(unsigned long long)reasons[2],(unsigned long long)reasons[3],
                reason_ns[0]/1e6,reason_ns[1]/1e6,reason_ns[2]/1e6,reason_ns[3]/1e6,evicted_ns/1e6);
            auto sorted=entries;
            std::sort(sorted.begin(),sorted.end(),[](const Entry& a,const Entry& b){return a.ns>b.ns;});
            for(unsigned i=0;i<8 && sorted[i].calls;++i){
                const auto& e=sorted[i];
                std::fprintf(stderr,"[TextureCensusAddr] addr=%llx w=%u h=%u fmt=%u tile=%u misses=%llu bytes=%llu ms=%.3f\n",
                    (unsigned long long)e.addr,e.w,e.h,e.fmt,e.tile,(unsigned long long)e.calls,(unsigned long long)e.bytes,e.ns/1e6);
            }
            *this={};first_flip=flip;
        }
        ++calls;
    }
    void Record(uint64_t addr,uint32_t w,uint32_t h,uint32_t fmt,uint32_t tile,Reason r,uint64_t elapsed,bool made,uint64_t size){
        ++miss;ns+=elapsed;++reasons[r];reason_ns[r]+=elapsed;
        if(made){++created;if(size){++copy;bytes+=size;}else ++view;}
        const uint64_t hash=(addr>>8)^(addr>>22)^(uint64_t(w)<<5)^h^(uint64_t(fmt)<<3)^tile;
        auto& e=entries[hash&(entries.size()-1)];
        if(e.calls&&(e.addr!=addr||e.w!=w||e.h!=h||e.fmt!=fmt||e.tile!=tile)){evicted_ns+=e.ns;e={};}
        if(!e.calls){e.addr=addr;e.w=w;e.h=h;e.fmt=fmt;e.tile=tile;}
        ++e.calls;e.bytes+=size;e.ns+=elapsed;
    }
};
// Tiny readonly sampled images can share immutable CPU-authored copies
// only by exact contents and exact format. No address-only cache alias,
// no live GPU producer, no storage-image write, no eviction/object reuse.
static id<MTLTexture> ExactTinySample(uint64_t addr,Prospero::BufferFormat format,MTLPixelFormat mtl){
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_EXACT_TINY_SAMPLE");return v&&v[0]=='1';}();
    if(!enabled || mtl==MTLPixelFormatInvalid || IsCompressedFormat(mtl) ||
       format==Prospero::BufferFormat::k10_11_11Float)return nil;
    const auto bytes=BytesPerPixel(mtl);
    if(!bytes || bytes>4)return nil;
    // This function is now reached ONLY at the old CPU-copy miss path,
    // after actual render/compute-writer lookup and ordinary cache hit.
    // Read the exact same bytes as the legacy copy, not a guessed value.
    // An unrelated tracked writer of the surrounding page does not imply
    // the selected legacy CPU-copy image is that writer's storage.
    uint32_t value=0;uint64_t physical=0;
    if(!LibKernel::Memory::TryGetGuestBackingOffset(addr,bytes,&physical) ||
       !LibKernel::Memory::TryReadBacking(addr,&value,bytes))return nil;
    using Key=std::tuple<uint32_t,uint32_t,uint32_t,uint32_t>;
    static std::map<Key,id<MTLTexture>> objects;
    static uint64_t hits=0,created=0;
    const Key key{uint32_t(format),uint32_t(mtl),uint32_t(bytes),value};
    if(auto it=objects.find(key);it!=objects.end()){
        ++hits;
        if(hits%32768==0)std::fprintf(stderr,"[ExactTinySample] hits=%llu created=%llu\n",(unsigned long long)hits,(unsigned long long)created);
        return it->second;
    }
    if(objects.size()>=256)return nil;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtl width:1 height:1 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
    auto texture=KytyNewTexture(MetalContext::Instance().GetDevice(),td,__LINE__);
    if(!texture)return nil;
    [texture replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&value bytesPerRow:bytes];
    objects.emplace(key,texture);++created;
    std::fprintf(stderr,"[ExactTinySample] hits=%llu created=%llu fmt=%u bytes=%u\n",(unsigned long long)hits,(unsigned long long)created,unsigned(format),unsigned(bytes));
    return texture;
}
// Retain bounded full raw snapshots of large zero-refresh copies. Never
// replace the periodic refresh by a sampled hash or first-page heuristic.
struct ZeroRefreshCopy {uint64_t addr=0,serial=0;std::vector<uint8_t> raw;};
static std::array<ZeroRefreshCopy,4> s_zero_refresh_copies;
static bool ExactZeroRefreshEnabled(){
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_EXACT_ZERO_REFRESH");return v&&v[0]=='1';}();
    return enabled;
}
static void RememberZeroRefresh(uint64_t addr,uint64_t serial,bool nonzero,const std::vector<uint8_t>& source){
    if(!ExactZeroRefreshEnabled() || nonzero || source.empty() || source.size()>(24ull<<20) || source.size()<(1ull<<20))return;
    auto slot=std::find_if(s_zero_refresh_copies.begin(),s_zero_refresh_copies.end(),[&](const auto& e){return e.addr==addr;});
    if(slot==s_zero_refresh_copies.end())slot=std::min_element(s_zero_refresh_copies.begin(),s_zero_refresh_copies.end(),[](const auto& a,const auto& b){return a.serial<b.serial;});
    *slot={addr,serial,source};
}
static bool ExactZeroRefresh(uint64_t addr,CachedGuestTex& e,uint64_t serial){
    if(!ExactZeroRefreshEnabled() || !e.src_bytes || e.cs_written || LastGpuWriterTexture(addr) ||
       GetComputeWrittenImageForAddress(addr) || GpuWrittenOverlaps(addr,e.src_bytes))return false;
    for(auto& snapshot:s_zero_refresh_copies){
        if(snapshot.addr!=addr || snapshot.serial!=e.serial || snapshot.raw.size()!=e.src_bytes)continue;
        const auto start=std::chrono::steady_clock::now();
        if(!LibKernel::Memory::MatchesGpuCleanBacking(addr,snapshot.raw.data(),snapshot.raw.size()))return false;
        snapshot.serial=e.serial=serial;
        e.checked_flip=Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
        static uint64_t hits=0,bytes=0,ns=0;
        ++hits;bytes+=snapshot.raw.size();ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
        if(hits<=4 || hits%50==0)std::fprintf(stderr,"[ExactZeroRefresh] hits=%llu verified_bytes=%llu compare_ms=%.3f\n",(unsigned long long)hits,(unsigned long long)bytes,double(ns)/1e6);
        return true;
    }
    return false;
}
static id<MTLTexture> GuestTexture(uint64_t addr, uint32_t width, uint32_t height,
                                   Prospero::BufferFormat format,
                                   Prospero::TileMode tile, uint32_t levels,bool sampled_readonly) {
    static thread_local GuestTextureCensus census;
    const bool census_on=GuestTextureCensus::Enabled();
    if(census_on)census.Begin(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed));
	// Opt-in, bounded CPU-side evidence for small UI image uploads. Do not change
	// texture/cache contents: compare the guest bytes with the trace's blank icon.
	if (const char* dump_dir = KYTY_ENV("KYTY_SMALL_TEX_DIR");
	    dump_dir != nullptr && addr != 0 && height == 32 && (width == 32 || width == 40)) {
		static std::map<uint64_t, uint64_t> seen_flip;
		static std::map<uint64_t, uint64_t> seen_hash;
		static uint32_t snapshots = 0;
		const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
		if ((!seen_flip.contains(addr) || flip >= seen_flip[addr] + 100) && snapshots < 64) {
			seen_flip[addr] = flip;
			TileSurfaceLayout layout {};
			const TileSurfaceDescription description {format, tile, TileSurfaceDimension::Dim2D,
			                                          width, height, 1, 1, 1};
			const bool tiled = tile != Prospero::TileMode::kLinear && TileGetTiledTextureLayout(description, layout);
			const size_t bytes = tiled ? layout.total_size :
			    static_cast<size_t>(TileGetTexturePitch(format, width, tile)) * height *
			    std::max(Prospero::NumBytesPerElement(format), 1u);
			std::vector<uint8_t> raw(bytes);
			if (bytes > 0 && bytes <= (1u << 20) && Libs::LibKernel::Memory::TryReadBacking(addr, raw.data(), bytes)) {
				uint64_t hash = 14695981039346656037ull;
				size_t nz = 0;
				for (uint8_t b : raw) { hash = (hash ^ b) * 1099511628211ull; nz += b != 0; }
				const auto cached = s_guest_textures.find(addr);
				std::fprintf(stderr, "[SmallTex] flip=%llu addr=0x%llx %ux%u fmt=%u tile=%u bytes=%zu nz=%zu hash=%llx tail=%u off0=%llu cached=%p had_nz=%d cs=%d\n",
				             (unsigned long long)flip, (unsigned long long)addr, width, height,
				             (unsigned)format, (unsigned)tile, bytes, nz, (unsigned long long)hash,
				             layout.first_tail_level, (unsigned long long)layout.mips[0].offset,
				             cached == s_guest_textures.end() ? nullptr : (__bridge void*)cached->second.tex,
				             cached == s_guest_textures.end() ? 0 : cached->second.had_nz,
				             cached == s_guest_textures.end() ? 0 : cached->second.cs_written);
				if (!seen_hash.contains(addr) || seen_hash[addr] != hash) {
					seen_hash[addr] = hash;
					++snapshots;
					char path[1024];
					std::snprintf(path, sizeof(path), "%s/tex-%llx-%ux%u-f%u-t%u-%llx.bin", dump_dir,
					              (unsigned long long)addr, width, height, (unsigned)format, (unsigned)tile,
					              (unsigned long long)hash);
					if (FILE* f = std::fopen(path, "wb")) { std::fwrite(raw.data(), 1, raw.size(), f); std::fclose(f); }
				}
			}
		}
	}
	// KYTY_SCAN_TEX=1: for flips 1..300, log the non-zero ratio of the guest bytes behind each sampled texture
	// (once per flip and address). Diagnostic only: finds the first draw that samples real content.
	if (KYTY_ENV("KYTY_SCAN_TEX") != nullptr && addr != 0 && width > 0 && height > 0) {
		const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
		if (flip >= 1 && flip <= 300) {
			static std::mutex s_scan_mutex;
			static std::set<std::pair<uint64_t, uint64_t>> s_scan_seen;
			std::lock_guard<std::mutex> lock(s_scan_mutex);
			if (s_scan_seen.insert({flip, addr}).second) {
				MTLPixelFormat sfmt = MetalFormatFromBufferFormat(format);
				size_t sbpp = sfmt == MTLPixelFormatInvalid ? 4 : BytesPerPixel(sfmt);
				if (sbpp == 0) sbpp = 4;
				const uint64_t sbytes = std::min<uint64_t>(static_cast<uint64_t>(width) * height * sbpp, 4ull << 20);
				std::vector<uint8_t> sbuf(sbytes);
				if (Libs::LibKernel::Memory::TryReadBacking(addr, sbuf.data(), sbytes)) {
					uint64_t snz = 0;
					for (uint8_t v: sbuf) snz += v != 0;
					std::fprintf(stderr, "[Scan] flip=%llu addr=0x%llx %ux%u fmt=%u tile=%u nz=%.3f%%\n",
					             (unsigned long long)flip, (unsigned long long)addr, width, height,
					             (unsigned)format, (unsigned)tile, 100.0 * (double)snz / (double)sbytes);
				}
			}
		}
	}
	if (addr == 0 || width == 0 || height == 0 || width > 8192 || height > 8192) {
        if(census_on)++census.invalid;
		return nil;
	}
	TraceFlipOverlap("bind_tex", addr, static_cast<uint64_t>(width) * height * 4);
	TraceTexBacking(addr, static_cast<uint64_t>(width) * height * 4);
	{
		std::lock_guard<std::mutex> lock(s_render_target_mutex);
		auto rt_it = s_rt_by_addr.find(addr);
		if (rt_it != s_rt_by_addr.end() && !rt_it->second.empty()) {
			// The game reuses one address for unrelated render targets (RG11B10 colour, then an RG8 buffer, ...). Take the newest
			// target that is the same surface as the descriptor: same Metal format and size, then same texel size and size.
			// A target of another texel size is different data, never a match.
			const MTLPixelFormat want_rt = MetalFormatFromBufferFormat(format);
			const size_t want_bpp = want_rt == MTLPixelFormatInvalid ? 0 : BytesPerPixel(want_rt);
			const TrackedRt* best = nullptr;
			int best_score = 0;
			for (const auto& [f, rt]: rt_it->second) {
				if (!rt.tex) continue;
				const bool dims = rt.tex.width == width && rt.tex.height == height;
				int score = 0;
				if (dims && rt.tex.pixelFormat == want_rt) score = 4;
				else if (dims && want_bpp != 0 && BytesPerPixel(rt.tex.pixelFormat) == want_bpp) score = 3;
				else if (want_bpp != 0 && BytesPerPixel(rt.tex.pixelFormat) == want_bpp) score = 2;
				if (score > best_score || (score == best_score && score > 0 && best != nullptr && rt.sequence > best->sequence)) {
					best = &rt;
					best_score = score;
				}
			}
			if (best != nullptr) {
                if(census_on)++census.rt;
				return ReinterpretFormat(best->tex, want_rt);
			}
			NoteFallback("sampled address has only render targets of another texel size", static_cast<uint32_t>(format),
			             static_cast<uint32_t>(want_rt), static_cast<uint32_t>(rt_it->second.size()));
		}
	}
	const uint64_t now = ++s_guest_tex_serial;
	const uint64_t bind_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
	EvictIdleGuestTextures(bind_flip);
	const auto it = s_guest_textures.find(addr);
	if (it != s_guest_textures.end()) it->second.used_flip = bind_flip;
	MTLPixelFormat want = MetalFormatFromBufferFormat(format);
	if (want == MTLPixelFormatInvalid) {
		NoteFallback("guest texture cache lookup", static_cast<uint32_t>(format));
		want = MTLPixelFormatRGBA8Unorm;
	}
	const uint32_t block = IsCompressedFormat(want) ? 4u : 1u;
	const bool upload_mips = levels > 1 && tile != Prospero::TileMode::kLinear && !IsLinearRenderTargetAddress(addr);
	const uint32_t expected_w = upload_mips ? width : (width + block - 1u) & ~(block - 1u);
	const uint32_t expected_h = upload_mips ? height : (height + block - 1u) & ~(block - 1u);
	// Transient guest allocations are reused for unrelated images. Equal byte
	// counts do not make RGBA8 and BC1 compatible texture views.
	const bool cache_layout_matches = it != s_guest_textures.end() && !it->second.immutable_sample && it->second.tile == tile &&
	    it->second.tex.width == expected_w && it->second.tex.height == expected_h &&
	    it->second.tex.mipmapLevelCount == (upload_mips ? levels : 1u) &&
	    (it->second.tex.pixelFormat == want ||
	     (!IsCompressedFormat(want) && !IsCompressedFormat(it->second.tex.pixelFormat) &&
	      BytesPerPixel(want) == BytesPerPixel(it->second.tex.pixelFormat)));
    const bool refresh_allowed=cache_layout_matches &&
        (it->second.had_nz || it->second.cs_written || now-it->second.serial<kZeroTexRefreshBinds);
    if(cache_layout_matches && !refresh_allowed && ExactZeroRefresh(addr,it->second,now)){
        if(census_on)++census.hit;
        return ReinterpretFormat(it->second.tex,want);
    }
    if(refresh_allowed && GuestTexStillCurrent(it->second,addr)){
        if(census_on)++census.hit;
        return ReinterpretFormat(it->second.tex,want);
    }
    if(sampled_readonly && width==1 && height==1 && levels==1 && tile==Prospero::TileMode::kLinear){
        if(auto tiny=ExactTinySample(addr,format,MetalFormatFromBufferFormat(format))){
            // Keep the address cache's latest identity consistent with a
            // normal copy. A potentially writable/unknown future caller
            // cannot hit immutable_sample and must materialize its own object.
            CachedGuestTex entry{};
            entry.tex=tiny;entry.had_nz=true;entry.serial=now;entry.tile=tile;
            entry.used_flip=bind_flip;entry.checked_flip=bind_flip;entry.immutable_sample=true;
            s_guest_textures[addr]=entry;
            if(census_on)++census.hit;
            return tiny;
        }
    }
    const auto reason=it==s_guest_textures.end()?GuestTextureCensus::NewAddress:
        !cache_layout_matches?GuestTextureCensus::Layout:
        !refresh_allowed?GuestTextureCensus::ZeroRefresh:GuestTextureCensus::Changed;
    struct MissScope {
        GuestTextureCensus* c; uint64_t addr,serial;uint32_t w,h,fmt,tile;GuestTextureCensus::Reason reason;
        std::chrono::steady_clock::time_point start;
        ~MissScope(){
            if(!c)return;
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
            auto it=s_guest_textures.find(addr);const bool made=it!=s_guest_textures.end() && it->second.serial==serial && it->second.tex;
            c->Record(addr,w,h,fmt,tile,reason,elapsed,made,made?it->second.src_bytes:0);
        }
    } profile{census_on?&census:nullptr,addr,now,width,height,uint32_t(format),uint32_t(tile),reason,
        census_on?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{}};
	if (upload_mips) {
		// Unlike a single-level image, a small mip chain may place even level 0
		// inside a shared mip tail. Decode the full descriptor layout, not (0,0)
		// in the first tile (that read blank pixels for the 32x32 button icon).
		TileSurfaceLayout layout {};
		const TileSurfaceDescription desc {format, tile, TileSurfaceDimension::Dim2D,
		                                   width, height, 1, levels, 1};
		if (levels > std::bit_width(std::max(width, height)) ||
		    !TileGetTiledTextureLayout(desc, layout) || layout.total_size > (256ull << 20)) return nil;
		std::vector<uint8_t> source(layout.total_size);
		if (!LibKernel::Memory::TryReadBacking(addr, source.data(), source.size())) return nil;
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:want
		                                                                            width:width height:height mipmapped:YES];
		td.mipmapLevelCount = levels;
		td.usage = GuestTextureUsage(want);
		td.storageMode = MTLStorageModeShared;
		td.allowGPUOptimizedContents = NO;
		id<MTLTexture> texture = KytyNewTexture(MetalContext::Instance().GetDevice(), td, __LINE__);
		if (texture == nil) return nil;
		bool has_nz = false;
		for (uint32_t level = 0; level < levels; ++level) {
			std::vector<uint8_t> linear;
			uint32_t pitch = 0;
			if (!DecodeTiledTextureLevel(source, layout, level, 0, linear, pitch)) return nil;
			if (level == 0) has_nz = std::any_of(linear.begin(), linear.end(), [](uint8_t b) { return b != 0; });
			[texture replaceRegion:MTLRegionMake2D(0, 0, std::max(width >> level, 1u), std::max(height >> level, 1u))
			           mipmapLevel:level withBytes:linear.data() bytesPerRow:pitch];
		}
		s_guest_textures[addr] = {texture, has_nz, now, false, tile};
		NoteGuestTexSource(addr, layout.total_size);
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1) < 24 || (height == 32 && (width == 32 || width == 40)))
			std::fprintf(stderr, "[TexMip] addr=0x%llx %ux%u fmt=%u tile=%u levels=%u tail=%u xy=%u,%u nz=%d\n",
			             (unsigned long long)addr, width, height, (unsigned)format, (unsigned)tile,
			             levels, layout.first_tail_level, layout.mips[0].tail_x, layout.mips[0].tail_y, has_nz);
		return texture;
	}
	if (tile != Prospero::TileMode::kLinear && !IsLinearRenderTargetAddress(addr)) {
		std::vector<uint8_t> linear;
		uint32_t             pitch = 0;
		const uint64_t source_bytes=DetileSourceBytes(width,height,format,tile);
        std::vector<uint8_t> source;
        if(!SnapshotTextureUpload(addr,source_bytes,width,height,format,tile,"legacy-detile",source))return nil;
        if (DetileToLinear(source,width,height,format,tile,linear,pitch)) {
			MTLPixelFormat mtl = MetalFormatFromBufferFormat(format);
			if (mtl == MTLPixelFormatInvalid) {
				NoteFallback("detiled guest texture", static_cast<uint32_t>(format));
				mtl = MTLPixelFormatRGBA8Unorm;
			}
			uint32_t block_w = 1;
			uint32_t block_h = 1;
			if (Prospero::BlockCompressedBytesPerBlock(format) != 0) {
				block_w = 4;
				block_h = 4;
			}
			uint32_t alloc_w = (width + block_w - 1) & ~(block_w - 1);
			uint32_t alloc_h = (height + block_h - 1) & ~(block_h - 1);
			if (alloc_w == 0) alloc_w = block_w;
			if (alloc_h == 0) alloc_h = block_h;

			MTLTextureDescriptor* td =
			    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtl
			                                                       width:alloc_w
			                                                      height:alloc_h
			                                                   mipmapped:NO];
			td.usage       = GuestTextureUsage(td.pixelFormat);
			td.storageMode = MTLStorageModeShared;
			td.allowGPUOptimizedContents = NO;
			id<MTLTexture> tex =
			    KytyNewTexture(MetalContext::Instance().GetDevice(), td, __LINE__);
			if (tex) {
				[tex replaceRegion:MTLRegionMake2D(0, 0, alloc_w, alloc_h)
				       mipmapLevel:0
				         withBytes:linear.data()
				       bytesPerRow:pitch];
				bool has_nz = false;
				for (size_t i = 0; i < std::min<size_t>(linear.size(), 4096); ++i) {
					if (linear[i] != 0) {
						has_nz = true;
						break;
					}
				}
				s_guest_textures[addr] = {tex, has_nz, now, false, tile};
				NoteGuestTexSource(addr,source_bytes);
                RememberZeroRefresh(addr,now,has_nz,source);
				static std::atomic<uint32_t> s_detile_log {0};
				if (s_detile_log.fetch_add(1) < 16) {
					std::fprintf(stderr, "[Detile] addr=0x%llx %ux%u (alloc %ux%u) fmt=%u mtl=%u tile=%u pitch=%u nz=%d\n",
					             static_cast<unsigned long long>(addr), width, height,
					             alloc_w, alloc_h,
					             static_cast<uint32_t>(format), static_cast<uint32_t>(mtl),
					             static_cast<uint32_t>(tile), pitch, has_nz ? 1 : 0);
				}
				return tex;
			}
		}
        return nil; // failed tiled upload is not a linear surface
	}
	// Metal aborts the process when a texture view fails stride validation
	// (_mtlValidateStrideTextureParameters), so keep the known-good linear view
	// layout for now: RGBA8 with width*4 pitch. The format/tile fields are logged
	// so a validated per-format path can be added later.
	(void)tile;
	MTLPixelFormat mtl_format = MetalFormatFromBufferFormat(format);
	if (mtl_format == MTLPixelFormatInvalid) {
		NoteFallback("linear guest texture", static_cast<uint32_t>(format));
		mtl_format = MTLPixelFormatRGBA8Unorm;
	}
	id<MTLDevice> device = MetalContext::Instance().GetDevice();
	const uint32_t bc_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	if (bc_bytes != 0 || IsCompressedFormat(mtl_format)) {
		const uint32_t block_bytes = bc_bytes != 0 ? bc_bytes : 16u;
		uint32_t alloc_w = (width + 3u) & ~3u;
		uint32_t alloc_h = (height + 3u) & ~3u;
		if (alloc_w == 0) alloc_w = 4;
		if (alloc_h == 0) alloc_h = 4;
		const size_t pitch = (static_cast<size_t>(alloc_w) / 4u) * block_bytes;
		const size_t total_bytes = pitch * (alloc_h / 4u);
        std::vector<uint8_t> source;
        if(!SnapshotTextureUpload(addr,total_bytes,width,height,format,tile,"linear-bc",source))return nil;
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtl_format
		                                                                              width:alloc_w
		                                                                             height:alloc_h
		                                                                          mipmapped:NO];
		td.usage = GuestTextureUsage(td.pixelFormat);
		td.storageMode = MTLStorageModeShared;
		td.allowGPUOptimizedContents = NO;
		id<MTLTexture> texture = device ? KytyNewTexture(device, td, __LINE__) : nil;
		if (texture) {
			[texture replaceRegion:MTLRegionMake2D(0, 0, alloc_w, alloc_h)
			           mipmapLevel:0
			             withBytes:source.data()
			           bytesPerRow:pitch];
		}
		if (texture) {
			s_guest_textures[addr] = {texture, true, now, false, tile};
			NoteGuestTexSource(addr, total_bytes);
		}
		return texture;
	}
	uint32_t bpp = BytesPerPixel(mtl_format);
	if (bpp == 0) bpp = 4;
	const size_t row_bytes = static_cast<size_t>(width) * bpp;
	// Linear surfaces carry no pitch in the T#: rows are padded to the hardware's linear alignment (R8 1920 wide -> 2048),
	// as TileGetTexturePitch computes for the Vulkan path. Reading with a tight pitch shears video planes into stripes.
	size_t row_stride = row_bytes;
	if (tile == Prospero::TileMode::kLinear) {
		const uint32_t pitch_texels = TileGetTexturePitch(format, width, tile);
		if (pitch_texels > width) row_stride = static_cast<size_t>(pitch_texels) * bpp;
	}
	MetalBuffer buffer;
	const size_t total_bytes = row_stride * (height - 1) + row_bytes;
	if (!buffer.WrapHostMemory(reinterpret_cast<void*>(addr), total_bytes, "GuestTex")) {
		// The encoded address/extent does not resolve to a mapped guest range.
		// Do not read it: past the mapping this faults the host process.
		static std::atomic<uint32_t> s_wrap_fail {0};
		if (s_wrap_fail.fetch_add(1) < 5) {
			std::fprintf(stderr, "[TexData] wrap FAILED addr=0x%llx %ux%u\n",
			             static_cast<unsigned long long>(addr), width, height);
		}
		return nil;
	}
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtl_format
	                                                                              width:width
	                                                                             height:height
	                                                                          mipmapped:NO];
	td.usage       = GuestTextureUsage(td.pixelFormat);
	td.storageMode = MTLStorageModeShared;
	{
		static std::atomic<uint32_t> s_view_log {0};
		if (s_view_log.fetch_add(1) < 12) {
			std::fprintf(stderr,
			             "[TexView] addr=0x%llx %ux%u fmt=%u row=%zu total=%zu m_off=%llu len=%zu\n",
			             static_cast<unsigned long long>(addr), width, height, (uint32_t)mtl_format, row_bytes,
			             total_bytes, static_cast<unsigned long long>(buffer.GetOffset()),
			             buffer.GetLength());
		}
	}
	NSUInteger align = LinearTextureRowAlignment(device, mtl_format);
	if (align == 0) {
		align = 256;
	}
	if (align < 64) align = 64;
	id<MTLTexture> texture = nil;
	const bool repack = format == Prospero::BufferFormat::k10_11_11Float && tile == Prospero::TileMode::kLinear;
    const bool copied = repack || row_bytes < 64 || (row_stride % align) != 0;
	if (copied) {
		td.usage       = GuestTextureUsage(td.pixelFormat);
		td.storageMode = MTLStorageModeShared;
		texture = KytyNewTexture(device, td, __LINE__);
        if (texture && repack) {
            std::vector<uint32_t> pixels(static_cast<size_t>(width)*height);
            for (uint32_t y=0;y<height;++y) {
                uint32_t* row=pixels.data()+static_cast<size_t>(y)*width;
                if (!Libs::LibKernel::Memory::TryReadBacking(addr + y*row_stride,row,row_bytes)) return nil;
                for (uint32_t x=0;x<width;++x) {
                    const uint32_t word=row[x];
                    row[x]=(word>>21) | (((word>>10)&0x7ffu)<<11) | ((word&0x3ffu)<<22);
                }
            }
            [texture replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:row_bytes];
        } else if (texture) {
            std::vector<uint8_t> source;
            if(!SnapshotTextureUpload(addr,total_bytes,width,height,format,tile,"linear-copy",source))return nil;
            [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                       mipmapLevel:0
                         withBytes:source.data()
			           bytesPerRow:row_stride];
		}
	} else {
		texture = buffer.CreateTextureView(td, 0, row_stride);
	}
	if (texture) {
		s_guest_textures[addr] = {texture, true, now, false, tile};
		if (copied) NoteGuestTexSource(addr, total_bytes);
	} else {
		static std::atomic<uint32_t> s_view_fail {0};
		if (s_view_fail.fetch_add(1) < 5) {
			std::fprintf(stderr, "[TexData] view FAILED addr=0x%llx %ux%u\n",
			             static_cast<unsigned long long>(addr), width, height);
		}
	}
	return texture;
}

// 3D guest images (compute storage): a shared 3D texture cached per guest address, so the
// dispatch's write and the debug readback see the same object. No upload yet (write test).
// A sampled volume (a colour-grading LUT) is guest data: the game fills it from CPU memory, and the kernels that build the final
// LUT sample it. It used to be created empty, so every LUT derived from it came out constant and the graded frame was black. The bytes
// are decoded on creation and again whenever the guest memory changes (small volumes only); a volume that a compute shader writes is
// owned by the GPU and never refreshed from guest memory.
struct GuestVolume {
	id<MTLTexture> tex = nil;
	uint64_t       hash = 0;
	uint64_t       checked_flip = ~0ull;
	bool           gpu_written = false;
};
static id<MTLTexture> GuestTexture3D(uint64_t addr, uint32_t width, uint32_t height, uint32_t depth,
                                     Prospero::BufferFormat format, Prospero::TileMode tile = Prospero::TileMode::kLinear,
                                     bool storage = false, uint32_t levels = 1) {
	static std::unordered_map<uint64_t, GuestVolume> s_tex3d;
	const auto upload = [&](GuestVolume& vol, MTLPixelFormat mtl) {
		const MTLPixelFormat src_mtl = MetalFormatFromBufferFormat(format);
		// RG11B10Float volumes are stored as RGBA32Float (Metal cannot write the packed format): the voxels are widened on upload.
		const bool widen = src_mtl == MTLPixelFormatRG11B10Float && mtl == MTLPixelFormatRGBA32Float;
		const bool bc4 = src_mtl == MTLPixelFormatBC4_RUnorm && mtl == MTLPixelFormatR8Unorm;
		if (vol.tex == nil || vol.gpu_written || tile == Prospero::TileMode::kLinear || src_mtl == MTLPixelFormatInvalid ||
		    (mtl != src_mtl && !widen && !bc4)) return;
		TileSurfaceLayout            layout {};
		// The whole mip chain is described: level 0 sits after the smaller levels in guest memory (tile.h), only level 0 is uploaded.
		const TileSurfaceDescription desc {format, tile, TileSurfaceDimension::Dim3D, width, height, depth, std::clamp(levels, 1u, 16u), 1};
		if (!TileGetTiledTextureLayout(desc, layout) || layout.total_size > (64ull << 20)) return;
		const size_t bpp = bc4 ? 8 : BytesPerPixel(src_mtl);
		if (bpp == 0 || bpp != layout.texture.block.bytes_per_element) return;
		std::vector<uint8_t> source(layout.total_size);
		if (!Libs::LibKernel::Memory::TryReadBacking(addr, source.data(), source.size())) return;
		uint64_t hash = 14695981039346656037ull;
		for (size_t k = 0; k < source.size(); k += 8) {
			uint64_t v = 0;
			std::memcpy(&v, source.data() + k, std::min<size_t>(8, source.size() - k));
			hash = (hash ^ v) * 1099511628211ull;
		}
		if (hash == vol.hash) return;
		// KYTY_PASS_TRACE_DUMP=<dir>: the guest bytes of every uploaded volume, as tiled in guest memory (checks the decoder offline).
		if (const char* dir = KYTY_ENV("KYTY_PASS_TRACE_DUMP")) {
			char path[512];
			std::snprintf(path, sizeof(path), "%s/tex3d_%llx_%ux%ux%u_fmt%u_tile%u_%016llx.tiled", dir, static_cast<unsigned long long>(addr), width, height,
			              depth, static_cast<unsigned>(format), static_cast<unsigned>(tile), static_cast<unsigned long long>(hash));
			if (FILE* f = std::fopen(path, "wb")) {
				std::fwrite(source.data(), 1, source.size(), f);
				std::fclose(f);
			}
		}
		std::vector<uint8_t> linear;
		if (!DecodeTiledVolume(source, layout, linear)) return;
		if (bc4) {
			linear = DecodeBc4Volume(linear, width, height, depth);
			if (linear.empty()) return;
		}
		std::vector<float> widened;
		const void*        upload_bytes = linear.data();
		size_t             upload_bpp   = bc4 ? 1 : bpp;
		if (widen) {
			widened.resize(static_cast<size_t>(width) * height * depth * 4);
			for (size_t v = 0; v < static_cast<size_t>(width) * height * depth; ++v) {
				uint32_t packed;
				std::memcpy(&packed, linear.data() + v * 4, 4);
				widened[v * 4 + 0] = DumpSmallFloat(packed & 0x7ffu, 6);
				widened[v * 4 + 1] = DumpSmallFloat((packed >> 11) & 0x7ffu, 6);
				widened[v * 4 + 2] = DumpSmallFloat((packed >> 22) & 0x3ffu, 5);
				widened[v * 4 + 3] = 1.0f;
			}
			upload_bytes = widened.data();
			upload_bpp   = 16;
		}
		[vol.tex replaceRegion:MTLRegionMake3D(0, 0, 0, width, height, depth) mipmapLevel:0 slice:0 withBytes:upload_bytes
		           bytesPerRow:static_cast<NSUInteger>(width) * upload_bpp bytesPerImage:static_cast<NSUInteger>(width) * height * upload_bpp];
		vol.hash = hash;
		static std::atomic<uint32_t> s_up_log {0};
		if (s_up_log.fetch_add(1) < 12) {
			uint8_t first[4] {};
			std::memcpy(first, linear.data(), std::min(sizeof(first), linear.size()));
			std::fprintf(stderr, "[Tex3D] upload addr=0x%llx %ux%ux%u fmt=%lu tile=%u levels=%u hash=%016llx first=%02x%02x%02x%02x\n", (unsigned long long)addr, width,
			             height, depth, (unsigned long)mtl, (unsigned)tile, levels, (unsigned long long)hash, first[0], first[1], first[2], first[3]);
		}
	};
	auto it = s_tex3d.find(addr);
	if (it != s_tex3d.end()) {
        if(TypedVolumeBindings() && it->second.tex && !VolumeShapeMatches(it->second.tex,width,height,depth)) {
            // Incompatible view: report rather than treating an existing
            // volume as another shape. Ownership/alias migration requires
            // separate provenance; do not erase a GPU-written allocation.
            static std::set<std::tuple<uint64_t,uint32_t,uint32_t,uint32_t>> seen;
            if(seen.size()<64 && seen.insert({addr,width,height,depth}).second)
                std::fprintf(stderr,"[VolumeShapeMismatch] addr=%llx requested=%ux%ux%u actual=%lux%lux%lu gpu_written=%u\n",
                    (unsigned long long)addr,width,height,depth,(unsigned long)it->second.tex.width,
                    (unsigned long)it->second.tex.height,(unsigned long)it->second.tex.depth,unsigned(it->second.gpu_written));
            // Keep legacy ownership behavior for this distinct issue until
            // a real conflicting descriptor can be captured and resolved.
        }
		if (storage) it->second.gpu_written = true;
		else if (it->second.tex != nil && static_cast<uint64_t>(width) * height * depth <= (1u << 18)) {
			// Re-read and hash the guest volume once per flip, not on every bind (it was ~5% of the GPU thread with colour LUTs).
			const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
			if (it->second.checked_flip != flip) {
				it->second.checked_flip = flip;
				upload(it->second, it->second.tex.pixelFormat);
			}
		}
		return it->second.tex;
	}
	// Guard: a bad guest descriptor must not turn into a huge GPU allocation / OOB access.
	const uint64_t voxels = static_cast<uint64_t>(width) * height * depth;
	if (width == 0 || height == 0 || depth == 0 || width > 16384 || height > 16384 || depth > 2048 ||
	    voxels > (1ull << 28)) {
		std::fprintf(stderr, "[Tex3D] REJECT addr=0x%llx %ux%ux%u (implausible size)\n",
		             (unsigned long long)addr, width, height, depth);
		s_tex3d[addr] = {};
		return nil;
	}
	MTLPixelFormat mtl = MetalFormatFromBufferFormat(format);
	if (mtl == MTLPixelFormatInvalid) {
		NoteFallback("3D guest texture", static_cast<uint32_t>(format));
		mtl = MTLPixelFormatRGBA8Unorm;
	}
	// Metal rejects writes to formats outside the storage-writable set (e.g. RG11B10Float): writes
	// would be dropped silently. Use a writable float format for such 3D storage images.
	if (mtl == MTLPixelFormatBC4_RUnorm) mtl = MTLPixelFormatR8Unorm;
	if ((GuestTextureUsage(mtl) & MTLTextureUsageShaderWrite) == 0) {
		std::fprintf(stderr, "[Tex3D] fmt=%lu not storage-writable -> RGBA32Float\n", (unsigned long)mtl);
		mtl = MTLPixelFormatRGBA32Float;
	}
	id<MTLDevice> dev = MetalContext::Instance().GetDevice();
	if (!dev) return nil;
	MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
	td.textureType = MTLTextureType3D;
	td.pixelFormat = mtl;
	td.width = width;
	td.height = height;
	td.depth = depth;
	td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> tex = KytyNewTexture(dev, td, __LINE__);
	GuestVolume& vol = s_tex3d[addr];
	vol.tex = tex;
	vol.gpu_written = storage;
	if (!storage && (voxels <= (1u << 18) || format == Prospero::BufferFormat::kBc4UNorm)) upload(vol, mtl);
	std::fprintf(stderr, "[Tex3D] addr=0x%llx %ux%ux%u fmt=%lu\n", (unsigned long long)addr, width, height,
	             depth, (unsigned long)mtl);
	return tex;
}

// RDNA cube sampling uses face coordinates, so native MSL binds a 2D array.
// Each guest array slice contains the full reversed mip chain, including its
// shared mip tail. Preserve BC formats so Metal decodes the actual blocks.
static id<MTLTexture> GuestTextureCube(const ShaderTextureResource& guest, uint64_t addr,
                                      uint32_t width, uint32_t height, bool strict_array=false) {
	using Key = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
	static std::map<Key, id<MTLTexture>> cache;
    struct ArrayCopy {id<MTLTexture> texture=nil; CubeSnapshot snapshot;};
    static std::map<Key,ArrayCopy> array_cache;
    if(strict_array && (guest.Type()!=Prospero::ImageType::kColor2DArray ||
       guest.BaseArray5()!=0 || guest.BaseLevel()>guest.LastLevel()))return nil;
	const uint32_t levels = std::max<uint32_t>(guest.LastLevel(), guest.MaxMip()) + 1u;
	const uint32_t layers = uint32_t(guest.Depth()) + 1u;
	const Key key {addr, width, height, guest.fields[1] & 0x1ff00000u,
	               guest.fields[3] & 0xf1fff000u, guest.fields[4], levels};
	// Standard-tiled reflection arrays may be streamed after the first bind.
    // Keep their snapshots separate from writable and render-target cubes.
    const bool streamed = !strict_array && guest.Type() == Prospero::ImageType::kCube &&
        guest.TileMode() == Prospero::TileMode::kStandard4KB && guest.BaseArray5() == 0 &&
        layers > 6 && layers % 6 == 0 && levels == 1 && width == height && width <= 64 &&
        guest.Format() == Prospero::BufferFormat::k11_11_10Float;
    if (!strict_array && !streamed) {
        if (const auto it = cache.find(key); it != cache.end()) return it->second;
    }
    if (addr == 0 || width == 0 || height == 0 || width > 8192 || height > 8192 ||
	    layers > 2048 || levels > std::bit_width(std::max(width, height))) return nil;
	const auto format = guest.Format();
	const MTLPixelFormat mtl = MetalFormatFromBufferFormat(format);
	if (mtl == MTLPixelFormatInvalid) return nil;
	TileSurfaceLayout layout {};
	const TileSurfaceDescription desc {format, guest.TileMode(), TileSurfaceDimension::Dim2D,
	                                   width, height, 1u, levels, layers};
    const bool tracked = strict_array || streamed;
    if (!TileGetTiledTextureLayout(desc,layout) || layout.total_size > (tracked ? (64ull<<20) : (256ull<<20))) return nil;
    const uint64_t flip = TraceWindow::g_flip.load(std::memory_order_relaxed);
    std::vector<uint8_t> temporary;
    // Each refresh replaces the texture, so earlier command buffers keep
    // their own contents. Reuse the read buffer on unchanged frames.
    static std::vector<uint8_t> staging;
    auto& source = streamed ? staging : temporary;
    if (tracked) {
        auto it = array_cache.find(key);
        if (streamed && it != array_cache.end() && it->second.snapshot.flip == flip) return it->second.texture;
        if (LastGpuWriterTexture(addr) || GpuWrittenOverlaps(addr,layout.total_size)) return nil;
        CubeSnapshot initial;
        auto& prior = it == array_cache.end() ? initial : it->second.snapshot;
        auto result = prior.Check(flip,layout.total_size,source,[addr](uint8_t* dst, size_t bytes) {
            return LibKernel::Memory::TryReadGpuCleanBacking(addr,dst,bytes);
        },[addr](const uint8_t* expected, size_t bytes) {
            return LibKernel::Memory::MatchesGpuCleanBacking(addr,expected,bytes);
        });
        if (result == CubeSnapshot::Result::Unavailable) return nil;
        if (result == CubeSnapshot::Result::Reuse) return it->second.texture;
        if (streamed) std::fprintf(stderr, "[CubeRefresh] flip=%llu addr=%llx bytes=%zu initial=%u\n",
            (unsigned long long)flip,(unsigned long long)addr,source.size(),unsigned(it == array_cache.end()));
    }
    MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
	td.textureType = MTLTextureType2DArray;
	td.pixelFormat = mtl;
	td.width = width;
	td.height = height;
	td.arrayLength = layers;
	td.mipmapLevelCount = levels;
	td.usage = GuestTextureUsage(mtl);
	td.storageMode = MTLStorageModeShared;
	td.allowGPUOptimizedContents = NO;
	id<MTLTexture> texture = KytyNewTexture(MetalContext::Instance().GetDevice(), td, __LINE__);
	if (texture == nil) return nil;
    bool readable=true;
    if(!tracked) {
        source.resize(layout.total_size);
        readable=LibKernel::Memory::TryReadBacking(addr,source.data(),source.size());
    }
	uint64_t nonzero = 0;
	{
		const auto& block = layout.texture.block;
		for (uint32_t layer = 0; layer < layers; ++layer) {
			for (uint32_t level = 0; level < levels; ++level) {
				const auto& mip = layout.mips[level];
				const uint32_t pitch = mip.width * block.bytes_per_element;
				std::vector<uint8_t> linear(static_cast<size_t>(pitch) * mip.height);
				for (uint32_t y = 0; y < mip.height; ++y) for (uint32_t x = 0; x < mip.width; ++x) {
					const bool tail = level >= layout.first_tail_level;
					const uint32_t bx = tail ? 0u : x / block.block_width;
					const uint32_t by = tail ? 0u : y / block.block_height;
					uint32_t within = 0, bank = 0;
					if (!TileGetBlockOffset(block, tail ? x + mip.tail_x : x % block.block_width,
					                        tail ? y + mip.tail_y : y % block.block_height, 0, within) ||
					    !TileGetBlockXor(block, bx, by, layer, bank)) return nil;
					const uint64_t offset = uint64_t(layer) * layout.block_slice_size + mip.offset +
					    uint64_t(by * (mip.padded_width / block.block_width) + bx) * block.block_size + (within ^ bank);
					if (offset > source.size() || block.bytes_per_element > source.size() - offset) return nil;
					auto* out = linear.data() + size_t(y) * pitch + x * block.bytes_per_element;
					std::memcpy(out, source.data() + offset, block.bytes_per_element);
				}
				for (auto byte: linear) nonzero += byte != 0;
				[texture replaceRegion:MTLRegionMake2D(0, 0, std::max(width >> level, 1u), std::max(height >> level, 1u))
				           mipmapLevel:level slice:layer withBytes:linear.data()
				           bytesPerRow:pitch bytesPerImage:linear.size()];
			}
		}
	}
    if(tracked) {
        array_cache.erase(key);
        // Bound CPU snapshots and retained textures; no unbounded streaming cache.
        size_t bytes=source.size();
        for(const auto& [k,v]:array_cache)bytes+=v.snapshot.bytes.size();
        while(!array_cache.empty() && (array_cache.size()>=8 || bytes>(128ull<<20))) {
            const auto oldest=std::min_element(array_cache.begin(),array_cache.end(),
                [](const auto& x,const auto& y){return x.second.snapshot.flip<y.second.snapshot.flip;});
            bytes-=oldest->second.snapshot.bytes.size();array_cache.erase(oldest);
        }
        array_cache.emplace(key,ArrayCopy{texture,{std::move(source),flip}});
    } else cache[key]=texture;
	std::fprintf(stderr, "[TexCube] addr=0x%llx %ux%u layers=%u levels=%u fmt=%lu tile=%u readable=%d nonzero=%llu\n",
	             (unsigned long long)addr, width, height, layers, levels, (unsigned long)mtl,
	             (unsigned)guest.TileMode(), readable, (unsigned long long)nonzero);
	return texture;
}

static id<MTLTexture> ComputeGuestImage(const ShaderTextureResource& tex, uint32_t w, uint32_t h, uint64_t addr,bool sampled_readonly) {
	if (tex.Type() == Prospero::ImageType::kCube) {
		return GuestTextureCube(tex, addr, w, h);
	}
	if (tex.Type() == Prospero::ImageType::kColor3D) {
		return GuestTexture3D(addr, w, h, static_cast<uint32_t>(tex.Depth()) + 1u, tex.Format(), tex.TileMode(), false,
		                      std::max<uint32_t>(tex.LastLevel(), tex.MaxMip()) + 1u);
	}
	const uint32_t levels = std::max<uint32_t>(tex.LastLevel(), tex.MaxMip()) + 1u;
	if (KYTY_ENV("KYTY_SMALL_TEX_DIR") != nullptr && h == 32 && (w == 32 || w == 40)) {
		static std::set<uint64_t> seen;
		if (seen.insert(addr).second)
			std::fprintf(stderr, "[SmallTexDesc] addr=0x%llx %ux%u base=%u last=%u max=%u levels=%u T#=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
			             (unsigned long long)addr, w, h, (unsigned)tex.BaseLevel(), (unsigned)tex.LastLevel(),
			             (unsigned)tex.MaxMip(), levels, tex.fields[0], tex.fields[1], tex.fields[2], tex.fields[3],
			             tex.fields[4], tex.fields[5], tex.fields[6], tex.fields[7]);
	}
	auto image=GuestTexture(addr,w,h,tex.Format(),tex.TileMode(),levels,sampled_readonly && tex.BaseLevel()==0);
    if(!image && addr) {
        static std::set<std::array<uint32_t,8>> seen;
        std::array<uint32_t,8> words;
        std::copy_n(tex.fields,8,words.begin());
        if(seen.size()<128 && seen.insert(words).second)
            std::fprintf(stderr,"[TexUnavailable] addr=0x%llx %ux%u T#=%08x %08x %08x %08x %08x %08x %08x %08x\n",
                (unsigned long long)addr,w,h,words[0],words[1],words[2],words[3],words[4],words[5],words[6],words[7]);
    }
    return image;
}

// Compute image creation: the program's declared dimension decides 3D, not the T# type field (the LUT
// kernel declares texture3d while its descriptor reads as a 2D surface).
// A sampled, linear (tile 0) compute source is a live view of guest memory, but the GPU runs behind the guest CPU: the game
// refills its staging buffer for the next upload before this dispatch executes. Copying the bytes at encode time keeps the
// data the dispatch was recorded with (glyph atlas uploads were garbled otherwise).
static id<MTLTexture> LinearSourceSnapshot(const ShaderTextureResource& tex, uint32_t w, uint32_t h, uint64_t addr) {
	const MTLPixelFormat fmt = MetalFormatFromBufferFormat(tex.Format());
	const size_t bpp = fmt == MTLPixelFormatInvalid ? 0 : BytesPerPixel(fmt);
	if (bpp == 0 || w == 0 || h == 0 || w > 8192 || h > 8192 || Prospero::BlockCompressedBytesPerBlock(tex.Format()) != 0) return nil;
	const size_t bytes = static_cast<size_t>(w) * h * bpp;
	if (bytes > (32u << 20)) return nil;
	std::vector<uint8_t> data(bytes);
	if (!Libs::LibKernel::Memory::TryReadBacking(addr, data.data(), bytes)) return nil;
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = KytyNewTexture(MetalContext::Instance().GetDevice(), td, __LINE__);
	[t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data.data() bytesPerRow:w * bpp];
	return t;
}

static id<MTLTexture> ComputeGuestImageFor(const ShaderRecompiler::IR::CompiledShaderInfo& prog, uint32_t res,
                                           const ShaderTextureResource& tex, uint32_t w, uint32_t h, uint64_t addr,
                                           bool storage = false) {
	static const bool s_snap = KYTY_ENV("KYTY_SNAPSHOT_LINEAR") != nullptr;
	if (s_snap && !storage && (!TypedVolumeBindings() ||
        !DeclaresVolume(res<prog.info.images.size()?&prog.info.images[res]:nullptr)) &&
        tex.TileMode() == Prospero::TileMode::kLinear && tex.Type() != Prospero::ImageType::kCube &&
	    tex.Type() != Prospero::ImageType::kColor3D) {
		if (id<MTLTexture> snap = LinearSourceSnapshot(tex, w, h, addr)) return snap;
	}
	const bool is3d = res < prog.info.images.size() &&
	                  prog.info.images[res].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D;
	if (is3d) {
		return GuestTexture3D(addr, w, h, static_cast<uint32_t>(tex.Depth()) + 1u, tex.Format(), tex.TileMode(), storage,
		                      std::max<uint32_t>(tex.LastLevel(), tex.MaxMip()) + 1u);
	}
	s_guest_tex_check_each = !storage;
    const auto* resource=res<prog.info.images.size()?&prog.info.images[res]:nullptr;
    const bool readonly=!storage && resource && resource->resource_class==ShaderRecompiler::IR::ImageResourceClass::Sampled &&
        !resource->written && !resource->atomic && !resource->atomic64;
	id<MTLTexture> image = ComputeGuestImage(tex, w, h, addr,readonly);
	s_guest_tex_check_each = false;
	return image;
}

// Argument capture for the MTLArgumentEncoder graphics path (KYTY_ARGENC_GFX): every write the legacy
// binders make into vs_args/ps_args is also recorded as an object (buffer+offset, texture, or sampler)
// at the same argument index, so the encoder reproduces the legacy binding element by element.
struct ArgCapture {
	uint32_t             index  = 0;
	id<MTLBuffer>        buffer = nil;
	NSUInteger           offset = 0;
	id<MTLTexture>       texture = nil;
	id<MTLSamplerState>  sampler = nil;
};
static std::vector<ArgCapture> s_ps_caps;
static std::vector<ArgCapture> s_vs_caps;
// KYTY_VS_DBG: debug buffer bound at vertex buffer 27 for the probed vertex shader (see ApplyVsDbg).
static id<MTLBuffer> s_vsdbg_buf = nil;

// Same as the GuestGpuAddress lambda inside BindMetalShaderResources, but returns the whole allocation
// (buffer + offset) so argument captures can bind it by object.
static MetalBufferAllocation GuestGpuAllocation(uint64_t vaddr, size_t size) {
	if (vaddr == 0) {
		return {};
	}
	auto alloc = MetalBufferManager::Instance().GetBufferForGuestRange(vaddr, size != 0 ? size : 4096);
	if (alloc.IsValid() && alloc.buffer) {
		MetalDrawExecutor::Instance().UseResource(alloc.buffer, MTLResourceUsageRead);
	}
	return alloc;
}

// Direct MSL indexes user data relative to the stage's first user SGPR.
static bool BindNativeUserData(const ShaderStageRuntime& stage, ShaderRecompiler::IR::PushData& out) {
	if (!stage.program || !stage.program->native_msl) return false;
	if (stage.resources) {
		const auto& words = stage.resources->user_data;
		std::copy_n(words.begin(), std::min(words.size(), out.dwords.size()), out.dwords.begin());
	}
	return true;
}

// Prewarm only exact wrappers of actual descriptors. This does not
// snapshot mutable guest bytes or resolve GPU-written textures on workers.
static bool ParallelGuestResourcesEnabled() {
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_PARALLEL_RESOURCES");return v&&v[0]=='1';}();
    return enabled;
}
static void PrepareGraphicsBufferRanges(const ShaderVertexInputInfo& vs,const ShaderPixelInputInfo& ps,
                                       bool pixel_active,bool strict_quad_vertex) {
    if(!ParallelGuestResourcesEnabled())return;
    std::array<MetalBufferManager::GuestRange,155> requests{};
    size_t count=0;
    const auto stage=[&](const ShaderStageRuntime& st){
        if(!st || !st.program->native_msl)return;
        for(size_t b=0;b<st.resources->buffers.size() && b<64;++b){
            const auto& d=st.resources->buffers[b].dwords;
            const uint64_t addr=(uint64_t(d[1]&0xffffu)<<32)|d[0];
            const size_t extent=b<st.program->info.buffers.size()?st.program->info.buffers[b].max_byte_extent:0;
            const size_t bytes=std::max<size_t>(extent,std::min<size_t>(VsharpBytes(d),256u<<20));
            if(addr)requests[count++]={addr,bytes?bytes:4096};
        }
    };
    if(!strict_quad_vertex){
        stage(vs.stage);
        if(vs.stage && vs.stage.program->native_msl && vs.stage.program->info.buffers.size()<=32)
            for(int i=0;i<vs.resources_num && i<27;++i){
                const auto& d=vs.resources[i];
                const auto bytes=static_cast<size_t>(d.VertexFetchSize(Prospero::NumBytesPerElement(d.Format())));
                if(d.Base48() && bytes)requests[count++]={d.Base48(),bytes};
            }
    }
    if(pixel_active)stage(ps.stage);
    MetalBufferManager::Instance().PrepareStableRanges({requests.data(),count});
}

// One draw-local resource, prepared BEFORE setting pipeline/viewport/binds.
// A copy is a real GPU-ordered read of the entire stable guest range, never
// a CPU read of potentially GPU-dirty bytes or an invented extra slice.
struct PreparedLinearArray {
    const ShaderRecompiler::IR::ResourceSnapshot* snapshot=nullptr;
    uint64_t hash=0,sequence=0;
    size_t slot=0;
    std::array<uint32_t,8> descriptor{};
    id<MTLTexture> image=nil;
};
static thread_local PreparedLinearArray s_prepared_linear_array;
static bool SelectedLinearArray(const ShaderStageRuntime& stage,size_t slot,const ShaderTextureResource& tex){
    // Initial compatibility experiment: exact verified native PS/slot.
    if(!TypedArrayViewEnabled() || !stage || !stage.program->native_msl ||
       stage.program->shader_hash!=0xbf0758e17f12cc90ull || slot!=12 ||
       slot>=stage.program->info.images.size())return false;
    const auto& r=stage.program->info.images[slot];
    return r.dimension==ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
        r.resource_class==ShaderRecompiler::IR::ImageResourceClass::Sampled &&
        r.numeric_class==Prospero::TextureNumericClass::Uint && !r.cube && !r.written && !r.atomic && !r.atomic64 &&
        !r.depth_compare && r.indirect_root==ShaderRecompiler::IR::ImageResource::NoIndirectImage &&
        tex.Type()==Prospero::ImageType::kColor2DArray && tex.TileMode()==Prospero::TileMode::kLinear &&
        tex.Depth()>0 && !tex.BaseArray5() && !tex.BaseLevel() && !tex.LastLevel() && !tex.MaxMip();
}
static id<MTLTexture> PreparedLinearArrayFor(const ShaderStageRuntime& stage,size_t slot,
    const ShaderTextureResource& tex,uint64_t sequence,bool consume){
    auto& a=s_prepared_linear_array;
    if(!a.image || !stage || a.snapshot!=stage.resources || a.hash!=stage.program->shader_hash ||
       a.slot!=slot || a.sequence!=sequence || !std::equal(a.descriptor.begin(),a.descriptor.end(),tex.fields))return nil;
    auto image=a.image;
    if(consume)a={};
    return image;
}
static void CapturePreparedLightArray(id<MTLCommandBuffer> cb,id<MTLTexture> image,const ShaderStageRuntime& stage,
    const ShaderTextureResource& tex,const LinearArrayCopyPlan& layout){
    static const bool on=KYTY_ENV("KYTY_METAL_LIGHT_LIST_PROBE")!=nullptr;
    if(!on || stage.resources->buffers.size()<=2)return;
    static unsigned captures=0;static uint64_t last_flip=UINT64_MAX;
    const uint64_t flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
    static const uint64_t min_flip=[] {const char* v=KYTY_ENV("KYTY_METAL_LIGHT_ARRAY_MIN_FLIP");return v?std::strtoull(v,nullptr,10):0ull;}();
    if(captures>=8 || flip<min_flip || flip==last_flip)return;
    auto view=ApplyDstSel(image,tex);
    LightListProbePlan plan{};
    if(!view || !MakeLightListProbePlan(view.width,view.height,view.arrayLength,plan))return;
    auto dev=MetalContext::Instance().GetDevice();
    static auto pipeline=MakeLightListProbePipeline(dev);
    auto output=[dev newBufferWithLength:size_t(plan.count)*sizeof(LightListSample) options:MTLResourceStorageModeShared];
    if(!pipeline || !output)return;
    auto enc=[cb computeCommandEncoder];
    if(!enc)return;
    OrderBegin(enc);
    const bool ok=EncodeLightListProbe(enc,pipeline,view,output,plan);
    OrderEnd(enc);[enc endEncoding];
    if(!ok)return;
    const unsigned capture=++captures;last_flip=flip;
    const uint64_t list_words=VsharpBytes(stage.resources->buffers[2].dwords)/4u;
    const uint64_t address=tex.Base40(),row=layout.row_bytes,slice=layout.slice_bytes;
    MetalContext::Instance().RequireHostCompletionForLabelTail();
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
        if(done.status!=MTLCommandBufferStatusCompleted){
            std::fprintf(stderr,"[LightArrayData] capture=%u failed GPU completion\n",capture);return;
        }
        const auto* data=static_cast<const LightListSample*>(output.contents);
        const auto stats=AnalyzeLightList({data,plan.count},list_words);
        uint32_t nonempty_layers=0;
        for(uint32_t z=0;z<plan.layers;++z){
            bool nonempty=false;
            if(plan.count==plan.total)
                for(uint32_t i=0;i<plan.width*plan.height;++i)nonempty|=data[z*plan.width*plan.height+i].packed!=0;
            nonempty_layers+=nonempty;
        }
        std::fprintf(stderr,"[LightArrayData] capture=%u flip=%llu addr=%llx dim=%ux%ux%u row=%llu slice=%llu samples=%u/%u list_words=%llu nonempty=%u nonempty_layers=%u max_counts=%u/%u/%u max_total=%u outside=%u above8192=%u worst=%08x:%08x\n",
            capture,(unsigned long long)flip,(unsigned long long)address,plan.width,plan.height,plan.layers,
            (unsigned long long)row,(unsigned long long)slice,plan.count,plan.total,(unsigned long long)list_words,
            stats.nonempty,nonempty_layers,stats.maximum[0],stats.maximum[1],stats.maximum[2],stats.max_total,
            stats.outside_list,stats.above_guard,stats.worst.first,stats.worst.packed);
    }];
}
static bool PrepareLinearArray(const ShaderStageRuntime& stage,size_t slot,const ShaderTextureResource& tex){
    if(!SelectedLinearArray(stage,slot,tex))return false;
    s_prepared_linear_array={};
    auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
    if(!PrefixCompletionEnabled() || PreparedRender::Enabled() || PassTimerEnabled() || PassTraceActive() ||
       ctx.HasPendingEncoderFills() || !ctx.HasEncodedGuestWorkForCompile())return false;
    const auto w=uint32_t(tex.Width5())+1u,h=uint32_t(tex.Height5())+1u,layers=uint32_t(tex.Depth())+1u;
    const auto fmt=MetalFormatFromBufferFormat(tex.Format());
    if(!LightListProbeFormat(fmt) || w>512 || h>512 || layers>64)return false;
    const uint32_t bpp=BytesPerPixel(fmt);
    TileSizeAlign size{};TileSizeOffset mip{};TilePaddedSize padded{};
    TileGetTextureSize(tex.Format(),w,h,1,tex.TileMode(),&size,&mip,&padded);
    LinearArrayCopyPlan p{};
    if(mip.offset || padded.height!=h || !MakeLinearArrayCopyPlan(w,h,layers,bpp,uint64_t(padded.width)*bpp,size.size,p) ||
       p.total_bytes>(2ull<<20) || tex.Base40()>UINT64_MAX-p.total_bytes)return false;
    // A separate texture producer may not have written its data back to the
    // guest buffer. Never replace it with stale backing. Existing exact
    // array-writer resolution remains the normal path in that case.
    if(LastGpuWriterTexture(tex.Base40()) || GpuWrittenOverlaps(tex.Base40(),p.total_bytes))return false;
    auto alloc=MetalBufferManager::Instance().GetBufferForGuestRange(tex.Base40(),p.total_bytes);
    auto physical=PhysicalBufferAccess(alloc.buffer,alloc.offset,p.total_bytes,false);
    uint64_t guest_offset=0;
    if(!alloc.IsValid() || alloc.size<p.total_bytes || !physical.Valid() ||
       !LibKernel::Memory::TryGetGuestBackingOffset(tex.Base40(),p.total_bytes,&guest_offset) ||
       guest_offset!=physical.begin)return false;
    // Distinct Metal wrappers of the same physical pages can have stale
    // GPU caches even after a signal/wait. Real prefix completion is the
    // admission boundary for the CPU snapshot. Do not relax it based on
    // an address, the current flip, or an unproven write history.
    const unsigned mode=TypedArrayViewMode();
    auto dev=ctx.GetDevice();
    using Key=std::tuple<uint32_t,uint32_t,uint32_t,uint32_t>;
    struct Entry {id<MTLTexture> texture=nil;ExactLinearArraySnapshot content;};
    static std::map<Key,Entry> pool;
    const Key key{w,h,layers,uint32_t(fmt)};
    auto it=pool.find(key);
    if(it==pool.end()){
        auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        td.textureType=MTLTextureType2DArray;td.arrayLength=layers;
        td.storageMode=MTLStorageModePrivate;td.usage=MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
        if(fmt==MTLPixelFormatRG32Uint)td.usage|=MTLTextureUsageShaderWrite;
        auto made=KytyNewTexture(dev,td,__LINE__);if(!made)return false;
        if(pool.size()>=8)pool.erase(pool.begin());
        it=pool.emplace(key,Entry{made,{}}).first;
    }
    auto& entry=it->second;
    auto texture=entry.texture;
    static id<MTLComputePipelineState> copy_pipeline=nil;
    static bool attempted=false;
    if(mode==2 && fmt==MTLPixelFormatRG32Uint && !attempted){
        attempted=true;copy_pipeline=MakeLinearRG32ArrayCopyPipeline(dev);
    }
    MetalRenderPassDesc resume{};bool reopen=false;
    const auto before=std::chrono::steady_clock::now();
    if(!exec.SubmitBeforeCompile(resume,reopen,nil,true))return false;
    const auto wait_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-before).count();
    const auto restore=[&] {if(reopen)EXIT_IF(!exec.BeginRenderPass(resume));};
    // The physical mapping may change while the host waited. A failed
    // revalidation restores the original pass and takes the legacy path.
    uint64_t after_offset=0;
    if(!LibKernel::Memory::TryGetGuestBackingOffset(tex.Base40(),p.total_bytes,&after_offset) ||
       after_offset!=guest_offset){restore();return false;}
    static thread_local std::vector<uint8_t> snapshot;
    snapshot.resize(p.total_bytes);
    if(!LibKernel::Memory::TryReadBacking(tex.Base40(),snapshot.data(),snapshot.size())){
        restore();return false;
    }
    // Take a second mapping check so a remap across the read cannot seed
    // the cache. An immutable snapshot avoids a subsequent live GPU write
    // racing this draw's source copy. CPU writes follow guest synchronization.
    if(!LibKernel::Memory::TryGetGuestBackingOffset(tex.Base40(),p.total_bytes,&after_offset) ||
       after_offset!=guest_offset){restore();return false;}
    const bool reuse=mode==2 && entry.content.Matches(snapshot);
    bool kernel=false;
    if(!reuse){
        auto staging=MetalBufferManager::Instance().AllocateDynamic(p.total_bytes,256);
        if(!staging.IsValid()||!staging.cpu_addr){restore();return false;}
        std::memcpy(staging.cpu_addr,snapshot.data(),snapshot.size());
        auto cb=ctx.GetCurrentCommandBuffer();EXIT_IF(!cb);
        if(mode==2 && fmt==MTLPixelFormatRG32Uint && copy_pipeline){
            auto enc=[cb computeCommandEncoder];EXIT_IF(!enc);OrderBegin(enc);
            kernel=EncodeLinearRG32ArrayCopy(enc,copy_pipeline,staging.buffer,staging.offset,texture,p);
            OrderEnd(enc);[enc endEncoding];
        }
        if(!kernel){
            auto blit=[cb blitCommandEncoder];EXIT_IF(!blit);OrderBegin(blit);
            EXIT_IF(!EncodeLinearArrayCopy(blit,staging.buffer,staging.offset,texture,p));
            OrderEnd(blit);[blit endEncoding];
        }
        KytyFaultOpSet("typed_linear_array_copy");
        if(mode==2)EXIT_IF(!entry.content.Remember(snapshot));
        else entry.content.Invalidate();
    }
    // On a hit, all previous uses and the materializing writer have
    // really completed; the texture itself has not been exposed as a
    // guest writable image. No upload, copy or dispatch on the hit.
    auto cb=ctx.GetCurrentCommandBuffer();EXIT_IF(!cb);
    CapturePreparedLightArray(cb,texture,stage,tex,p);
    restore();
    static uint64_t offered=0,hits=0,kernels=0,blits=0,wait_total=0;
    ++offered;hits+=reuse;kernels+=kernel;blits+=!reuse&&!kernel;wait_total+=wait_ns;
    if(offered<=8 || offered%250==0)std::fprintf(stderr,
        "[LinearArrayReuse] mode=%u offered=%llu hits=%llu kernels=%llu blits=%llu wait_ms=%.3f flip=%llu\n",
        mode,(unsigned long long)offered,(unsigned long long)hits,(unsigned long long)kernels,(unsigned long long)blits,
        double(wait_total)/1e6,(unsigned long long)TraceWindow::g_flip.load());
    auto& prepared=s_prepared_linear_array;
    prepared.snapshot=stage.resources;prepared.hash=stage.program->shader_hash;
    prepared.slot=slot;prepared.sequence=s_draw_seq.load(std::memory_order_relaxed)+1;
    std::copy_n(tex.fields,8,prepared.descriptor.begin());prepared.image=texture;
    static uint64_t copies=0;if(!reuse)++copies;
    if(!reuse && (copies<=8 || copies%500==0))std::fprintf(stderr,"[LinearArrayCopy] copies=%llu flip=%llu addr=%llx dim=%ux%ux%u row=%llu slice=%llu bytes=%llu\n",
        (unsigned long long)copies,(unsigned long long)TraceWindow::g_flip.load(),(unsigned long long)tex.Base40(),w,h,layers,
        (unsigned long long)p.row_bytes,(unsigned long long)p.slice_bytes,(unsigned long long)p.total_bytes);
    return true;
}

static void BindMetalShaderResources(const ShaderVertexInputInfo& vs_info,
                                     const ShaderPixelInputInfo& ps_info,
                                     bool pixel_active,
                                     std::span<const uint32_t> mesh_draw = {},
                                     bool strict_quad_vertex = false) {
    // The caller supplies and binds the complete strict TES ABI immediately
    // after this call. Generic VS argument bytes, SRT copies and V# snapshots
    // would all be discarded. Never apply this to ordinary/mesh vertices.
    EXIT_IF(strict_quad_vertex && (!mesh_draw.empty() || !vs_info.stage.program ||
        !vs_info.stage.program->native_msl || !vs_info.stage.program->metal_tessellation));
    if(mesh_draw.empty())PrepareGraphicsBufferRanges(vs_info,ps_info,pixel_active,strict_quad_vertex);
	s_draw_seq.fetch_add(1, std::memory_order_relaxed);
	s_trace_draw_inputs.clear();
	s_trace_draw_bufs.clear();
	s_trace_vs_bufs.clear();
	s_trace_vs_hash = vs_info.stage.program != nullptr ? vs_info.stage.program->shader_hash : 0ull;
	s_trace_ps_hash = (pixel_active && ps_info.stage.program != nullptr) ? ps_info.stage.program->shader_hash : 0ull;
	// Guest hashes (the Metal function keys above differ) so the lines can be matched with the Vulkan reference trace.
	s_trace_gps_hash = (pixel_active && ps_info.stage.program != nullptr) ? ps_info.stage.program->guest_hash : 0ull;
	if (PassTimerEnabled()) {
		char label[128];
        if(s_profile_target_rt)
            std::snprintf(label,sizeof(label),"target=%llx vs=%016llx ps=%016llx",
                (unsigned long long)s_profile_target_rt,(unsigned long long)s_trace_vs_hash,(unsigned long long)s_trace_ps_hash);
        else
            std::snprintf(label, sizeof(label), "vs=%016llx ps=%016llx", static_cast<unsigned long long>(s_trace_vs_hash),static_cast<unsigned long long>(s_trace_ps_hash));
		PassTimerNote(label);
	}
	s_ps_caps.clear();
	s_vs_caps.clear();
    static const bool fast_bind=KYTY_ENV("KYTY_METAL_FAST_BIND")!=nullptr;
    static const bool object_capture=KYTY_ENV("KYTY_ARGENC_GFX")!=nullptr || KYTY_ENV("KYTY_ARGENC_CHECK")!=nullptr;
    const bool raw_vs=fast_bind && !object_capture && mesh_draw.empty() && vs_info.stage.program && vs_info.stage.program->native_msl;
    const bool raw_ps=fast_bind && !object_capture && ps_info.stage.program && ps_info.stage.program->native_msl;
	// KYTY_BIND_TRACE=1: one BIND line per draw (hashes, first user dwords, buffers, images).
	const bool bind_trace = KYTY_ENV("KYTY_BIND_TRACE") != nullptr && TraceWindow::Active();
	std::string bt;
	char stage_tag = '-';
	{
		static std::atomic<uint32_t> s_bind_entry {0};
		if (s_bind_entry.fetch_add(1) < 6) {
			std::fprintf(stderr,
			             "[Bind] entry vs_prog=%d vs_res=%d ps_prog=%d ps_res=%d pixel=%d\n",
			             vs_info.stage.program ? 1 : 0, vs_info.stage.resources ? 1 : 0,
			             ps_info.stage.program ? 1 : 0, ps_info.stage.resources ? 1 : 0,
			             pixel_active ? 1 : 0);
		}
	}
	// 1. Buffer 1: Push constants / user data registers. Each stage gets its own block: the VS and
	// PS user-data layouts are independent and must not overwrite each other.
	const auto fill_push_data = [](const ShaderStageRuntime& si, ShaderRecompiler::IR::PushData& out) {
		if (BindNativeUserData(si, out) || !si.program || !si.resources) {
			return;
		}
		const auto& prog = *si.program;
		const auto& snap = *si.resources;
		const uint32_t start = prog.bindings.push_data_start_dword;
		if (start == ShaderRecompiler::IR::PushData::NoStart) {
			return;
		}
		for (size_t i = 0; i < prog.bindings.user_data_registers.size(); ++i) {
			const uint32_t reg = prog.bindings.user_data_registers[i];
			if (reg >= prog.user_data_base && (reg - prog.user_data_base) < snap.user_data.size() &&
			    start + i < out.dwords.size()) {
				out.dwords[start + i] = snap.user_data[reg - prog.user_data_base];
			}
		}
		// Per-buffer byte adjustment (offset within the 256-byte aligned binding), packed 4 per dword
		// starting at memory_offset_dword. Mirrors pack_memory_offset in the Vulkan path.
		// The Metal mesh argument encoder binds the exact V# offset, so its adjustment stays zero.
		if (prog.stage != ShaderType::Mesh && prog.bindings.memory_offset_count != 0 && !prog.bindings.descriptors.empty() &&
		    prog.bindings.memory_offset_dword != ShaderRecompiler::IR::PushData::NoStart) {
			const auto& resources = prog.bindings.descriptors.front().resources;
			for (uint32_t i = 0; i < prog.bindings.memory_offset_count && i < resources.size(); ++i) {
				const uint32_t b = resources[i];
				if (b >= snap.buffers.size()) {
					continue;
				}
				const auto& desc = snap.buffers[b];
				const uint64_t addr = (static_cast<uint64_t>(desc.dwords[1] & 0xFFFF) << 32) | desc.dwords[0];
				size_t size = 0;
				if (b < prog.info.buffers.size()) {
					size = prog.info.buffers[b].max_byte_extent;
				}
				const auto ga = GuestGpuAllocation(addr, size);
				const uint32_t adjust = static_cast<uint32_t>(ga.offset & 255u);
				const uint32_t dword = prog.bindings.memory_offset_dword + i / 4u;
				if (dword < out.dwords.size()) {
					out.dwords[dword] |= adjust << ((i % 4u) * 8u);
				}
			}
		}
	};
	ShaderRecompiler::IR::PushData vs_push_data {};
	ShaderRecompiler::IR::PushData ps_push_data {};
	if(!strict_quad_vertex)fill_push_data(vs_info.stage, vs_push_data);
	fill_push_data(ps_info.stage, ps_push_data);
	{
		static const bool s_log_push = KYTY_ENV("KYTY_LOG_PUSH") != nullptr;
		static std::atomic<uint32_t> s_push_log {0};
		static const uint64_t s_push_hash = KYTY_ENV("KYTY_PROBE_HASH") ? std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) : 0ull;
		const bool push_hash_ok = s_push_hash == 0 || (ps_info.stage.program != nullptr && ps_info.stage.program->shader_hash == s_push_hash);
		if (s_log_push && push_hash_ok && s_push_log.fetch_add(1) < 6) {
			const auto dump = [](const char* tag, const ShaderStageRuntime& si, const ShaderRecompiler::IR::PushData& pd) {
				if (!si.program || !si.resources) {
					std::fprintf(stderr, "[Push] %s: no program/resources\n", tag);
					return;
				}
				const auto& prog = *si.program;
				const auto& snap = *si.resources;
				std::fprintf(stderr, "[Push] %s start=%u regs=%zu user_data=%zu base=%u memoff_cnt=%u memoff_dw=%u dw0=%08x dw1=%08x dw2=%08x dw3=%08x\n",
				             tag, prog.bindings.push_data_start_dword, prog.bindings.user_data_registers.size(),
				             snap.user_data.size(), prog.user_data_base, prog.bindings.memory_offset_count,
				             prog.bindings.memory_offset_dword, pd.dwords[0], pd.dwords[1], pd.dwords[2], pd.dwords[3]);
				for (size_t i = 0; i < prog.bindings.user_data_registers.size() && i < 8; ++i) {
					std::fprintf(stderr, "[Push]   reg[%zu]=%u\n", i, prog.bindings.user_data_registers[i]);
				}
			};
			dump("vs", vs_info.stage, vs_push_data);
			dump("ps", ps_info.stage, ps_push_data);
		}
	}
	if (mesh_draw.empty()) {
		if(!strict_quad_vertex)MetalDrawExecutor::Instance().SetVertexBytes(&vs_push_data, sizeof(vs_push_data), 1);
	} else {
		std::copy(mesh_draw.begin(), mesh_draw.end(), vs_push_data.dwords.begin());
		if (ps_info.stage.program && !ps_info.stage.program->native_msl) {
			std::copy(mesh_draw.begin(), mesh_draw.end(), ps_push_data.dwords.begin());
		}
		[MetalContext::Instance().GetActiveRenderEncoder() setMeshBytes:&vs_push_data
		                                                        length:sizeof(vs_push_data) atIndex:1];
	}
	MetalDrawExecutor::Instance().SetFragmentBytes(&ps_push_data, sizeof(ps_push_data), 1);

	// 2. Buffer 25: spvBufferSizeConstants (buffer bounds)
	// Separate vertex and fragment stage buffer size arrays so vertex buffer extents
	// do not truncate pixel shader uniform buffer bounds checks.
	uint32_t vs_sizes[ShaderRecompiler::Msl::StageMetadataWords] {};
    std::copy(vs_info.metal_fixed_clip_words.begin(), vs_info.metal_fixed_clip_words.end(),
              vs_sizes + ShaderRecompiler::Msl::FixedClipPlaneBase);
	uint32_t ps_sizes[ShaderRecompiler::Msl::StageMetadataWords] {};
	FillSamplerComparisons(vs_info.stage, vs_sizes + ShaderRecompiler::Msl::SamplerCompareBase);
	if (pixel_active) FillSamplerComparisons(ps_info.stage, ps_sizes + ShaderRecompiler::Msl::SamplerCompareBase);
	for (size_t i = 0; i < 64; ++i) {
		vs_sizes[i] = 65536;
		ps_sizes[i] = 65536;
	}
	for (int i = 0; i < vs_info.buffers_num && i < 64; ++i) {
		const uint32_t sz = vs_info.buffers[i].num_records * vs_info.buffers[i].stride;
		if (sz > 0) {
			vs_sizes[i] = std::max(vs_sizes[i], sz);
		}
	}
	if (vs_info.stage.program) {
		for (size_t b = 0; b < vs_info.stage.program->info.buffers.size() && b < 64; ++b) {
			const uint32_t extent = vs_info.stage.program->info.buffers[b].max_byte_extent;
			if (extent > vs_sizes[b]) {
				vs_sizes[b] = extent;
			}
		}
		if (vs_info.stage.resources) {
			for (size_t b = 0; b < vs_info.stage.resources->buffers.size() && b < 64; ++b) {
				const auto& vd = vs_info.stage.resources->buffers[b];
				const uint64_t vbase = (static_cast<uint64_t>(vd.dwords[1] & 0xFFFF) << 32) | vd.dwords[0];
				if (vbase != 0) {
					vs_sizes[b] = VsharpBytes(vd.dwords);
				}
			}
		}
	}
	if (pixel_active && ps_info.stage.program) {
		for (size_t b = 0; b < ps_info.stage.program->info.buffers.size() && b < 64; ++b) {
			const uint32_t extent = ps_info.stage.program->info.buffers[b].max_byte_extent;
			if (extent > ps_sizes[b]) {
				ps_sizes[b] = extent;
			}
		}
		if (ps_info.stage.resources) {
			for (size_t b = 0; b < ps_info.stage.resources->buffers.size() && b < 64; ++b) {
				const auto& pd = ps_info.stage.resources->buffers[b];
				const uint64_t pbase = (static_cast<uint64_t>(pd.dwords[1] & 0xFFFF) << 32) | pd.dwords[0];
				if (pbase != 0) {
					ps_sizes[b] = VsharpBytes(pd.dwords);
				}
			}
		}
	}
	// KYTY_LOG_VBUF=<VS hash>: V# dwords, size limits and the shader's own extents/strides of that vertex shader's buffers (first draws).
	{
		static const uint64_t s_vb_hash = KYTY_ENV("KYTY_LOG_VBUF") ? std::strtoull(KYTY_ENV("KYTY_LOG_VBUF"), nullptr, 0) : 0ull;
		static std::atomic<uint32_t> s_vb_n {0};
		// KYTY_LOG_VBUF=1 selects the skinning-style vertex shaders instead (buffer 8 declared as a >= 20 MB pool).
		if (s_vb_hash != 0 && vs_info.stage.program && vs_info.stage.resources &&
		    (s_vb_hash == 1 ? vs_sizes[8] >= 20000000u : vs_info.stage.program->shader_hash == s_vb_hash) && s_vb_n.fetch_add(1) < 6) {
			const auto& vp = *vs_info.stage.program;
			const auto& vr = *vs_info.stage.resources;
			std::fprintf(stderr, "[VBuf] draw#%u vs=0x%llx buffers=%zu\n", s_vb_n.load(), (unsigned long long)vp.shader_hash, vr.buffers.size());
			if (vr.buffers.size() > 4) {
				// Instance records (stride 28 here): the first four, as raw dwords.
				const auto& d4 = vr.buffers[4];
				const uint64_t b4 = (static_cast<uint64_t>(d4.dwords[1] & 0xFFFF) << 32) | d4.dwords[0];
				uint32_t rec[28] = {};
				if (Libs::LibKernel::Memory::TryReadBacking(b4, rec, sizeof(rec))) {
					for (int r = 0; r < 4; ++r) {
						std::fprintf(stderr, "[VBuf]   b4 rec%d: %08x %08x %08x %08x %08x %08x %08x\n", r, rec[r * 7], rec[r * 7 + 1], rec[r * 7 + 2],
						             rec[r * 7 + 3], rec[r * 7 + 4], rec[r * 7 + 5], rec[r * 7 + 6]);
					}
					// Matrix pool rows (buffer 8, 16 B per row) at the two indices of each record, 4 rows each.
					if (vr.buffers.size() > 8) {
						const auto& d8 = vr.buffers[8];
						const uint64_t b8 = (static_cast<uint64_t>(d8.dwords[1] & 0xFFFF) << 32) | d8.dwords[0];
						for (int r = 0; r < 3; ++r) {
							for (int which = 0; which < 2; ++which) {
								const uint32_t idx = rec[r * 7 + 2 + which];
								float rows[16] = {};
								if (idx < 1600000u && Libs::LibKernel::Memory::TryReadBacking(b8 + static_cast<uint64_t>(idx) * 16u, rows, sizeof(rows))) {
									std::fprintf(stderr, "[VBuf]   pool[%u]: (%g %g %g %g) (%g %g %g %g) (%g %g %g %g) (%g %g %g %g)\n", idx,
									             static_cast<double>(rows[0]), static_cast<double>(rows[1]), static_cast<double>(rows[2]), static_cast<double>(rows[3]),
									             static_cast<double>(rows[4]), static_cast<double>(rows[5]), static_cast<double>(rows[6]), static_cast<double>(rows[7]),
									             static_cast<double>(rows[8]), static_cast<double>(rows[9]), static_cast<double>(rows[10]), static_cast<double>(rows[11]),
									             static_cast<double>(rows[12]), static_cast<double>(rows[13]), static_cast<double>(rows[14]), static_cast<double>(rows[15]));
								}
							}
						}
					}
				}
			}
			for (size_t b = 0; b < vr.buffers.size() && b < 16; ++b) {
				const auto& d = vr.buffers[b];
				const uint64_t base = (static_cast<uint64_t>(d.dwords[1] & 0xFFFF) << 32) | d.dwords[0];
				const auto& bi = b < vp.info.buffers.size() ? vp.info.buffers[b] : vp.info.buffers[0];
				if (((d.dwords[1] >> 16) & 0x3fffu) == 12u && d.dwords[2] > 0 && d.dwords[2] <= 65536) {
					// 12-byte streams are float3 positions: report their range and how many vertices are zero/non-finite.
					std::vector<float> fv(static_cast<size_t>(d.dwords[2]) * 3u);
					if (Libs::LibKernel::Memory::TryReadBacking(base, fv.data(), fv.size() * sizeof(float))) {
						float lo = 1e30f, hi = -1e30f;
						uint32_t zero = 0, bad = 0;
						for (uint32_t v = 0; v < d.dwords[2]; ++v) {
							const float* f = &fv[v * 3u];
							const bool fin = std::isfinite(f[0]) && std::isfinite(f[1]) && std::isfinite(f[2]);
							if (!fin) { ++bad; continue; }
							if (f[0] == 0.f && f[1] == 0.f && f[2] == 0.f) ++zero;
							lo = std::min({lo, f[0], f[1], f[2]});
							hi = std::max({hi, f[0], f[1], f[2]});
						}
						std::fprintf(stderr, "[VBuf]   b%zu positions: n=%u zero=%u nonfinite=%u range=[%g, %g] first=(%g,%g,%g) last=(%g,%g,%g)\n", b,
						             d.dwords[2], zero, bad, static_cast<double>(lo), static_cast<double>(hi), static_cast<double>(fv[0]),
						             static_cast<double>(fv[1]), static_cast<double>(fv[2]), static_cast<double>(fv[fv.size() - 3]),
						             static_cast<double>(fv[fv.size() - 2]), static_cast<double>(fv[fv.size() - 1]));
					}
				}
				std::fprintf(stderr, "[VBuf]  b%zu base=0x%llx dw=%08x %08x %08x %08x stride=%u nrec=%u size=%u sizes[]=%u shader_extent=%u packed_stride=%u read=%d written=%d\n",
				             b, (unsigned long long)base, d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3], (d.dwords[1] >> 16) & 0x3fffu,
				             d.dwords[2], VsharpBytes(d.dwords), vs_sizes[b], b < vp.info.buffers.size() ? bi.max_byte_extent : 0u,
				             b < vp.info.buffers.size() ? bi.packed_stride : 0u, b < vp.info.buffers.size() ? (bi.read ? 1 : 0) : 0,
				             b < vp.info.buffers.size() ? (bi.written ? 1 : 0) : 0);
			}
		}
	}
	// KYTY_LOG_DESC=1 + KYTY_PROBE_HASH=<PS hash>: descriptor-set contents for the probed draw
	// (size constants, buffer table, image/sampler counts). Diagnostic only, first 2 matches.
	{
		static const bool s_log_desc = KYTY_ENV("KYTY_LOG_DESC") != nullptr;
		static const uint64_t s_desc_hash = KYTY_ENV("KYTY_PROBE_HASH") ? std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) : 0ull;
		static std::atomic<uint32_t> s_desc_n {0};
		if (s_log_desc && ps_info.stage.program && ps_info.stage.program->shader_hash == s_desc_hash && s_desc_n.fetch_add(1) < 2) {
			std::fprintf(stderr, "[Desc] sizes vs[0..7]=%u %u %u %u %u %u %u %u ps[0..7]=%u %u %u %u %u %u %u %u\n",
			             vs_sizes[0], vs_sizes[1], vs_sizes[2], vs_sizes[3], vs_sizes[4], vs_sizes[5], vs_sizes[6], vs_sizes[7],
			             ps_sizes[0], ps_sizes[1], ps_sizes[2], ps_sizes[3], ps_sizes[4], ps_sizes[5], ps_sizes[6], ps_sizes[7]);
			for (int i = 0; i < vs_info.buffers_num && i < 8; ++i) {
				std::fprintf(stderr, "[Desc]   vb%d addr=0x%llx num=%u stride=%u\n", i,
				             (unsigned long long)vs_info.buffers[i].addr, vs_info.buffers[i].num_records, vs_info.buffers[i].stride);
			}
			if (vs_info.stage.resources) {
				const auto& vr = *vs_info.stage.resources;
				std::fprintf(stderr, "[Desc] vs resources buffers=%zu images=%zu samplers=%zu\n", vr.buffers.size(), vr.images.size(), vr.samplers.size());
				for (size_t b = 0; b < vr.buffers.size() && b < 8; ++b) {
					const auto& d = vr.buffers[b];
					std::fprintf(stderr, "[Desc]   vs buf%zu addr=0x%llx dw2=%u dw3=%08x\n", b,
					             (unsigned long long)((static_cast<uint64_t>(d.dwords[1] & 0xFFFF) << 32) | d.dwords[0]), d.dwords[2], d.dwords[3]);
				}
			}
			if (ps_info.stage.resources) {
				const auto& rs = *ps_info.stage.resources;
				std::fprintf(stderr, "[Desc] ps resources buffers=%zu images=%zu samplers=%zu\n", rs.buffers.size(), rs.images.size(), rs.samplers.size());
				for (size_t b = 0; b < rs.buffers.size() && b < 8; ++b) {
					const auto& d = rs.buffers[b];
					std::fprintf(stderr, "[Desc]   ps buf%zu addr=0x%llx dw2=%u dw3=%08x\n", b,
					             (unsigned long long)((static_cast<uint64_t>(d.dwords[1] & 0xFFFF) << 32) | d.dwords[0]), d.dwords[2], d.dwords[3]);
				}
			}
		}
	}
	// 3. Buffer 0: argument buffer. The layout depends on how each stage was
	// compiled: the direct RDNA->MSL backend uses flat ids with GPU addresses
	// (buffers 0..63, images 64..127, samplers 128..159, SRT 160), while the
	// SPIRV-Cross fallback keeps its historical overlapping layout
	// (vertex base 0, pixel base 55).
	uint64_t vs_args[256] = {0};
	uint64_t ps_args[256] = {0};
    const auto capture=[&](const uint64_t* args) {return args==ps_args?!raw_ps:!raw_vs;};

	// 4. Default texture, sampler and zero buffer used to fill unused slots.
	static id<MTLTexture> s_default_tex = nil;
	static id<MTLSamplerState> s_default_sampler = nil;
	static id<MTLBuffer> s_default_buf = nil;
	static dispatch_once_t s_init_once;
	dispatch_once(&s_init_once, ^{
		id<MTLDevice> dev = MetalContext::Instance().GetDevice();
		if (dev) {
			s_default_buf = KytyNewBuffer(dev, 65536, MTLResourceStorageModeShared, __LINE__);
			std::memset([s_default_buf contents], 0, 65536);

			MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			                                                                              width:4 height:4 mipmapped:NO];
			td.usage = GuestTextureUsage(td.pixelFormat);
			td.storageMode = MTLStorageModeShared;
			s_default_tex = KytyNewTexture(dev, td, __LINE__);
			uint32_t white[16];
			// KYTY_UNBOUND_ZERO=1 (experiment): fill unbound image slots with zero (what a null T# returns on the real GPU) instead of white.
			const uint32_t fill = KYTY_ENV("KYTY_UNBOUND_ZERO") != nullptr ? 0u : 0xFFFFFFFFu;
			for (int i = 0; i < 16; i++) white[i] = fill;
			[s_default_tex replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:white bytesPerRow:16];

			MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
			sd.minFilter = MTLSamplerMinMagFilterLinear;
			sd.magFilter = MTLSamplerMinMagFilterLinear;
			sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
			sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
			sd.supportArgumentBuffers = KYTY_ENV("KYTY_OLD_SAMPLER") == nullptr; // without it gpuResourceID is 0
			s_default_sampler = [dev newSamplerStateWithDescriptor:sd];
		}
	});
	const uint64_t def_buf_addr = s_default_buf ? [s_default_buf gpuAddress] : 0;
	const uint64_t def_tex_id = s_default_tex ? [s_default_tex gpuResourceID]._impl : 0;
	const uint64_t def_samp_id = s_default_sampler ? [s_default_sampler gpuResourceID]._impl : 0;

	// CPU detile for the standard RDNA2 block layouts (4 KB and 64 KB). The GPU
	// tiler in the Vulkan backend uses the same swizzle; sampling tiled guest memory
	// as a linear texture produces the striped garbage seen before.



	const auto BindMslStage = [&](uint64_t* args, const ShaderStageRuntime& stage,
	                              const ShaderVertexInputBuffer* vertex_buffers, int vertex_count) {
		if (stage.program != nullptr) {
			for (const auto& binding: stage.program->bindings.descriptors) {
				if (binding.kind == ShaderRecompiler::IR::DescriptorBindingKind::BdaPagetable) {
					args[162] = BindGuestAddressSpace();
				}
			}
		}
		const auto BindGuestBuffer = [&](uint32_t resource, uint64_t vaddr, size_t size, size_t snapshot_bytes = 0) {
			if (resource >= 64 || vaddr == 0) {
				return;
			}
			TraceFlipOverlap("bind_buf", vaddr, size != 0 ? size : 4096);
			if (bind_trace) {
				char b[160];
				std::snprintf(b, sizeof(b), " %c%u:buf@%llx:%zu", stage_tag, resource,
				              (unsigned long long)vaddr, size);
				bt += b;
			}
			auto alloc = MetalBufferManager::Instance().GetBufferForGuestRange(
			    vaddr, size != 0 ? size : 4096);
			if (!alloc.IsValid() && size > 4096) {
				// The V# range reaches unmapped guest memory: fall back to one page (the old view).
				alloc = MetalBufferManager::Instance().GetBufferForGuestRange(vaddr, 4096);
			}
			// Opt-in evidence for the solid red UI draw, before the CPU arena snapshot.
			// Record guest descriptors and backing bytes; never alter the draw's data.
			FILE* red_probe = nullptr;
			std::array<uint8_t, 64> probe_guest {};
			static const char* s_red_probe_dir = KYTY_ENV("KYTY_UI_RED_PROBE_DIR");
			if (s_red_probe_dir && args == vs_args && resource == 2 && stage.program &&
			    stage.program->shader_hash == 0xbc0210100fe76732ull && alloc.buffer &&
			    alloc.offset + probe_guest.size() <= alloc.buffer.length && [alloc.buffer contents]) {
				uint32_t color = 0;
				std::memcpy(&color, static_cast<const uint8_t*>([alloc.buffer contents]) + alloc.offset, sizeof(color));
				static uint32_t s_red_probe_count = 0;
				if (color == 0x990000ff && s_red_probe_count < 24) {
					char path[1024];
					std::snprintf(path, sizeof(path), "%s/red-%02u.txt", s_red_probe_dir, s_red_probe_count++);
					red_probe = std::fopen(path, "w");
					if (red_probe) {
						const bool ok = Libs::LibKernel::Memory::TryReadBacking(vaddr, probe_guest.data(), probe_guest.size());
						std::fprintf(red_probe, "vaddr=%llx size=%zu snapshot=%zu backing_ok=%d rt=%llx\nguest:",
						             (unsigned long long)vaddr, size, snapshot_bytes, ok, (unsigned long long)s_last_rt_addr.load());
						for (auto byte: probe_guest) std::fprintf(red_probe, " %02x", byte);
						std::fprintf(red_probe, "\noriginal:");
						const auto* original = static_cast<const uint8_t*>([alloc.buffer contents]) + alloc.offset;
						for (size_t n = 0; n < probe_guest.size(); ++n) std::fprintf(red_probe, " %02x", original[n]);
						if (stage.resources) {
							for (size_t b = 0; b < stage.resources->buffers.size(); ++b) {
								const auto& words = stage.resources->buffers[b].dwords;
								const uint64_t addr = (uint64_t(words[1] & 0xffff) << 32) | words[0];
								std::array<uint32_t, 16> data {};
								const bool read = Libs::LibKernel::Memory::TryReadBacking(addr, data.data(), sizeof(data));
								std::fprintf(red_probe, "\nres%zu desc=%08x %08x %08x %08x ok=%d data:", b, words[0], words[1], words[2], words[3], read);
								for (auto word: data) std::fprintf(red_probe, " %08x", word);
							}
						}
					}
				}
			}
			if (snapshot_bytes != 0 && alloc.gpu_addr != 0) {
				alloc = SnapshotBytes(alloc, vaddr, snapshot_bytes);
			}
			if (red_probe) {
				const auto* bound = static_cast<const uint8_t*>([alloc.buffer contents]) + alloc.offset;
				std::fprintf(red_probe, "\nbound:");
				for (size_t n = 0; n < probe_guest.size(); ++n) std::fprintf(red_probe, " %02x", bound[n]);
				std::fprintf(red_probe, "\n");
				std::fclose(red_probe);
			}
			if (alloc.gpu_addr != 0) {
				auto* stage_sizes = args == ps_args ? ps_sizes : vs_sizes;
				size_t available = alloc.offset < alloc.buffer.length ? alloc.buffer.length - alloc.offset : 0;
                if(CanonicalGuestBackingEnabled())available=std::min<size_t>(available,alloc.size);
				const size_t valid = snapshot_bytes != 0 ? std::min(available, snapshot_bytes) : available;
				stage_sizes[resource] = static_cast<uint32_t>(std::min<size_t>(stage_sizes[resource], valid));
				// The raw GPU pointer is stored in the argument buffer, so Metal does not see this
				// buffer as referenced: make it resident or the GPU reads zeros through it.
				MetalDrawExecutor::Instance().UseResource(alloc.buffer, MTLResourceUsageRead);
				args[resource] = alloc.gpu_addr;
				if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
					static std::atomic<uint32_t> s_drawbuf_log {0};
					static const uint64_t s_drawbuf_hash = KYTY_ENV("KYTY_PROBE_HASH") ? std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) : 0ull;
					const bool hash_match = s_drawbuf_hash != 0 && stage.program && stage.program->shader_hash == s_drawbuf_hash;
					if ((hash_match ? (s_drawbuf_log.fetch_add(1) % 50 == 0) : (s_drawbuf_log.fetch_add(1) < 600)) && alloc.buffer != nil) {
						const uint32_t* dp = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([alloc.buffer contents]) + alloc.offset);
						if (hash_match && args != ps_args && resource == 0) {
							std::fprintf(stderr, "[VBDump] vaddr=0x%llx:", (unsigned long long)vaddr);
							for (int w = 0; w < 36; ++w) std::fprintf(stderr, " %g", *reinterpret_cast<const float*>(&dp[w]));
							std::fprintf(stderr, "\n");
						}
						std::fprintf(stderr, "[DrawBuf] stage=%c res=%u vaddr=0x%llx size=%zu dw0=0x%08x dw1=0x%08x dw2=0x%08x dw3=0x%08x hash=0x%llx\n",
						             args == ps_args ? 'P' : 'V', resource, (unsigned long long)vaddr, size, dp[0], dp[1], dp[2], dp[3],
						             (unsigned long long)(stage.program ? stage.program->shader_hash : 0));
					}
				}
				if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({resource, alloc.buffer, alloc.offset, nil, nil});
				if (args == ps_args && PassTraceActive() && s_trace_draw_bufs.size() < 16) s_trace_draw_bufs.push_back({resource, alloc.buffer, alloc.offset, stage_sizes[resource]});
				if (args == vs_args && PassTraceActive() && s_trace_vs_bufs.size() < 16) s_trace_vs_bufs.push_back({resource, alloc.buffer, alloc.offset, stage_sizes[resource]});				if (KYTY_ENV("KYTY_TRACE_VB") != nullptr && args == vs_args && alloc.buffer != nil &&
				    Libs::Graphics::TraceWindow::Active()) {
					static std::atomic<uint32_t> s_vb2 {0};
					if (s_vb2.fetch_add(1) < 12) {
						const size_t nb = std::min<size_t>(size != 0 ? size : 4096, 256);
						std::vector<uint8_t> gm(nb, 0);
						const bool gok = Libs::LibKernel::Memory::TryReadBacking(vaddr, gm.data(), nb);
						const uint8_t* bp = static_cast<const uint8_t*>([alloc.buffer contents]) + alloc.offset;
						size_t dif = 0;
						for (size_t b = 0; b < nb; ++b) dif += gm[b] != bp[b];
						const uint32_t* g32 = reinterpret_cast<const uint32_t*>(gm.data());
						const uint32_t* b32 = reinterpret_cast<const uint32_t*>(bp);
						std::fprintf(stderr, "[VB2] res=%u vaddr=0x%llx size=%zu off=%llu backing_ok=%d diff=%zu/%zu guest=%08x %08x %08x %08x bound=%08x %08x %08x %08x\n",
						             resource, (unsigned long long)vaddr, size, (unsigned long long)alloc.offset, gok ? 1 : 0, dif, nb,
						             g32[0], g32[1], g32[2], g32[3], b32[0], b32[1], b32[2], b32[3]);
					}
				}
			} else {
				static std::atomic<uint32_t> s_addr_fail {0};
				if (s_addr_fail.fetch_add(1) < 5) {
					std::fprintf(stderr,
					             "[Bind] no GPU address for resource=%u vaddr=0x%llx size=%zu\n",
					             resource, static_cast<unsigned long long>(vaddr), size);
				}
			}
		};
		for (int i = 0; vertex_buffers != nullptr && i < vertex_count && i < 64; ++i) {
			// Vertex data written by the CPU into a recycled ring is copied at encode time, like constants.
			const size_t vb_bytes = static_cast<size_t>(vertex_buffers[i].stride) * vertex_buffers[i].num_records;
			BindGuestBuffer(static_cast<uint32_t>(i), vertex_buffers[i].addr, vb_bytes, vb_bytes);
		}
		if (args == vs_args && stage.program && stage.program->native_msl &&
		    stage.program->info.buffers.size() <= 32) {
			for (int i = 0; i < vs_info.resources_num && i < 27; ++i) {
				const auto& resource = vs_info.resources[i];
				const auto bytes = static_cast<size_t>(resource.VertexFetchSize(Prospero::NumBytesPerElement(resource.Format())));
				const auto slot = 32u + static_cast<uint32_t>(i);
				vs_sizes[slot] = static_cast<uint32_t>(std::min<size_t>(bytes, UINT32_MAX));
				if (bytes != 0) BindGuestBuffer(slot, resource.Base48(), bytes, bytes);
			}
		}
		if (stage.resources) {
			const auto& snap = *stage.resources;
			for (size_t b = 0; b < snap.buffers.size() && b < 64; ++b) {
				const auto& desc = snap.buffers[b];
				const uint64_t addr =
				    (static_cast<uint64_t>(desc.dwords[1] & 0xFFFF) << 32) | desc.dwords[0];
				size_t size = 0;
				if (stage.program && b < stage.program->info.buffers.size()) {
					size = stage.program->info.buffers[b].max_byte_extent;
				}
				size_t snapshot_bytes = 0;
				if (stage.program && b < stage.program->info.buffers.size() && !stage.program->info.buffers[b].written) {
					snapshot_bytes = std::max<size_t>(size, VsharpBytes(desc.dwords));
				}
				// The guest-memory view must cover the whole V# range. max_byte_extent is only the static offset + width of the
				// accesses: a dynamically indexed buffer (the bone matrix pool of the skinned players, 25 MB) got a one-page view,
				// sizes[] was clamped to it and every matrix past the first page read as zeros - vertices at w = 0, the long dark
				// "spikes" and stretched objects across the screen (whether a bigger view of the page was cached decided each run).
				const size_t view_bytes = std::max<size_t>(size, std::min<size_t>(VsharpBytes(desc.dwords), 256u << 20));
				BindGuestBuffer(static_cast<uint32_t>(b), addr, view_bytes, snapshot_bytes);
			}
			{
				static std::atomic<uint32_t> s_srt_log {0};
				static std::atomic<uint32_t> s_nonempty_log {0};
				const bool nonempty = !snap.buffers.empty() || !snap.images.empty();
				if (s_srt_log.fetch_add(1) < 8 || (nonempty && s_nonempty_log.fetch_add(1) < 8)) {
					std::fprintf(stderr, "[Bind] MSL stage=%u srt=%zu bufs=%zu imgs=%zu\n",
					             static_cast<uint32_t>(stage.program ? stage.program->stage : ShaderType::Unknown),
					             snap.flattened_srt.size(), snap.buffers.size(), snap.images.size());
				}
			}
			{
				// KYTY_LOG_DESC=1 + KYTY_PROBE_HASH: CPU-side values behind the probed shader's
				// descriptors (first 8 dwords of each guest buffer, SRT words used for UV/colour).
				static const bool s_log_vals = KYTY_ENV("KYTY_LOG_DESC") != nullptr;
				static const uint64_t s_vals_hash = KYTY_ENV("KYTY_PROBE_HASH") ? std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) : 0ull;
				static std::atomic<uint32_t> s_vals_n {0};
				if (s_log_vals && stage.program && stage.program->shader_hash == s_vals_hash && s_vals_n.fetch_add(1) < 2) {
					for (size_t b = 0; b < snap.buffers.size() && b < 4; ++b) {
						const auto& d = snap.buffers[b];
						const uint64_t a = (static_cast<uint64_t>(d.dwords[1] & 0xFFFF) << 32) | d.dwords[0];
						uint32_t w[8] = {};
						const bool ok = a != 0 && Libs::LibKernel::Memory::TryReadBacking(a, w, sizeof(w));
						std::fprintf(stderr, "[Vals] buf%zu addr=0x%llx read=%d dw=%08x %08x %08x %08x %08x %08x %08x %08x\n", b,
						             (unsigned long long)a, ok ? 1 : 0, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
					}
					if (!snap.flattened_srt.empty()) {
						std::fprintf(stderr, "[Vals] srt n=%zu [24]=%08x [25]=%08x [27]=%08x [28]=%08x\n", snap.flattened_srt.size(),
						             snap.flattened_srt.size() > 24 ? snap.flattened_srt[24] : 0u,
						             snap.flattened_srt.size() > 25 ? snap.flattened_srt[25] : 0u,
						             snap.flattened_srt.size() > 27 ? snap.flattened_srt[27] : 0u,
						             snap.flattened_srt.size() > 28 ? snap.flattened_srt[28] : 0u);
					}
				}
			}
			if (!snap.flattened_srt.empty()) {
				// Pad and zero the tail: a stray SRT index in a fallback shader must not
				// walk off the allocation into unmapped pages.
				const size_t bytes = snap.flattened_srt.size() * sizeof(uint32_t);
				const size_t padded = bytes + 1024;
				auto alloc = MetalBufferManager::Instance().AllocateDynamic(padded, 16);
				if (alloc.IsValid()) {
					std::memset(static_cast<uint8_t*>(alloc.cpu_addr) + bytes, 0, 1024);
					std::memcpy(alloc.cpu_addr, snap.flattened_srt.data(), bytes);
					// Raw GPU pointer in the argument buffer: make the SRT buffer resident.
					MetalDrawExecutor::Instance().UseResource(alloc.buffer, MTLResourceUsageRead);
					args[160] = alloc.gpu_addr;
				}
			}
			for (size_t i = 0; i < snap.images.size() && (64 + i) < 128; ++i) {
				const auto& desc = snap.images[i];
				ShaderTextureResource tex {};
				for (size_t f = 0; f < 8; ++f) {
					tex.fields[f] = desc.dwords[f];
				}
				const uint64_t addr = tex.Base40();
				const uint32_t w    = static_cast<uint32_t>(tex.Width5()) + 1u;
				const uint32_t h    = static_cast<uint32_t>(tex.Height5()) + 1u;
				if (KYTY_ENV("KYTY_LOG_TEX") != nullptr) {
					static std::atomic<uint32_t> s_logtex {0};
					if (s_logtex.fetch_add(1) % 400 == 0) {
						const double guest_nz = TraceNonZero(addr, 65536);
						std::fprintf(stderr, "[GfxTex] guest_nz=%.1f%% stage=%c idx=%zu addr=0x%llx %ux%u fmt=%u dst_sel=%u%u%u%u tile=%u flip=%llu\n", guest_nz,
						             args == ps_args ? 'P' : 'V', i, (unsigned long long)addr, w, h, (unsigned)tex.Format(),
						             tex.DstSelX(), tex.DstSelY(), tex.DstSelZ(), tex.DstSelW(), (unsigned)tex.TileMode(),
						             (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load());
					}
				}
				const auto* image = stage.program && i < stage.program->info.images.size() ?
				    &stage.program->info.images[i] : nullptr;
				const bool constant_cube = image && image->cube &&
				    image->resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
				    IsConstantUnitCube(tex);
				auto constant_volume=ConstantSampledVolume(image,tex);
                auto prepared_array=PreparedLinearArrayFor(stage,i,tex,s_draw_seq.load(std::memory_order_relaxed),true);
                id<MTLTexture> base_image = prepared_array ? prepared_array : constant_volume ? constant_volume :
                    constant_cube ? NullImageFor(*image,false,true) : GraphicsImageFor(tex,w,h,addr, image && image->resource_class==ShaderRecompiler::IR::ImageResourceClass::Sampled && !image->written && !image->atomic && !image->atomic64);
                // Reflection maps can be sampled as an ordinary array alongside
                // the cube array. Only a declared array can take all slices.
                static const bool reflect_arrays = KYTY_ENV("KYTY_METAL_REFLECTION_ARRAYS") != nullptr;
                if (reflect_arrays && image && tex.Type() == Prospero::ImageType::kColor2DArray &&
                    tex.TileMode() == Prospero::TileMode::kStandard4KB && !tex.BaseArray5() &&
                    tex.Depth() && !tex.BaseLevel() && !tex.LastLevel() && !tex.MaxMip() &&
                    tex.Format() == Prospero::BufferFormat::k11_11_10Float && w == h && w <= 128 &&
                    !prepared_array && base_image.textureType == MTLTextureType2D) {
                    const bool declared = image->dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
                        image->numeric_class == Prospero::TextureNumericClass::Float &&
                        image->resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
                        !image->cube && !image->written && !image->atomic && !image->atomic64 && !image->depth_compare;
                    if (declared) {
                        auto array = GuestTextureCube(tex,addr,w,h,true);
                        if (array && array.arrayLength == tex.Depth()+1u) base_image = array;
                    }
                    static std::set<std::tuple<uint64_t,uint64_t,unsigned>> traced;
                    if (traced.size() < 96 && traced.emplace(addr,stage.program->shader_hash,unsigned(base_image.arrayLength)).second)
                        std::fprintf(stderr,"[ReflectionArray] addr=%llx shader=%016llx dim=%u numeric=%u sampled=%u declared=%u guest=%u host=%lu\n",
                            (unsigned long long)addr,(unsigned long long)stage.program->shader_hash,unsigned(image->dimension),
                            unsigned(image->numeric_class),unsigned(image->resource_class),unsigned(declared),unsigned(tex.Depth()+1),
                            (unsigned long)base_image.arrayLength);
                }
				// KYTY_LOG_TEX_UNIQ=<lo>,<hi>: every distinct sampled image in that flip range, with the non-zero ratio of the
				// bound Metal object (finds images the game samples that nobody filled).
				if (const char* uq = KYTY_ENV("KYTY_LOG_TEX_UNIQ"); uq != nullptr && base_image != nil) {
					unsigned lo = 0, hi = 0;
					std::sscanf(uq, "%u,%u", &lo, &hi);
					const uint64_t fl = Libs::Graphics::TraceWindow::g_flip.load();
					static std::set<std::tuple<uint64_t, uint32_t, uint64_t>> s_seen;
					static std::mutex s_seen_mutex;
					if (fl >= lo && fl <= hi) {
						std::lock_guard<std::mutex> lk(s_seen_mutex);
						if (s_seen.insert({addr, w * 65536u + h, fl / 50}).second) {
							double nzr = -1.0;
							const size_t bpp = BytesPerPixel(base_image.pixelFormat);
							if (bpp != 0 && base_image.storageMode == MTLStorageModeShared && base_image.textureType == MTLTextureType2D &&
							    base_image.width * base_image.height <= 4096u * 4096u) {
								std::vector<uint8_t> b(base_image.width * base_image.height * bpp);
								[base_image getBytes:b.data() bytesPerRow:base_image.width * bpp
								          fromRegion:MTLRegionMake2D(0, 0, base_image.width, base_image.height) mipmapLevel:0];
								size_t nz = 0;
								for (uint8_t v: b) nz += v != 0;
								nzr = 100.0 * nz / b.size();
							}
							{
								std::lock_guard<std::mutex> rl(s_render_target_mutex);
								const auto rit = s_rt_by_addr.find(addr);
								if (rit != s_rt_by_addr.end()) {
									for (const auto& [rf, rt]: rit->second) {
										std::fprintf(stderr, "[TexUniqRt] addr=0x%llx rt=%ux%u fmt=%lu seq=%llu\n", (unsigned long long)addr, rt.width, rt.height,
										             rt.tex ? (unsigned long)rt.tex.pixelFormat : 0ul, (unsigned long long)rt.sequence);
									}
								}
							}
							if (KYTY_ENV("KYTY_DUMP_TEXUNIQ") != nullptr && base_image.pixelFormat == MTLPixelFormatRGBA8Unorm && nzr >= 0.0 &&
							    base_image.width >= 1024) {
								static std::atomic<uint32_t> s_rgba_dumps {0};
								if (s_rgba_dumps.fetch_add(1) < 12) {
									std::vector<uint8_t> pix(base_image.width * base_image.height * 4);
									[base_image getBytes:pix.data() bytesPerRow:base_image.width * 4
									          fromRegion:MTLRegionMake2D(0, 0, base_image.width, base_image.height) mipmapLevel:0];
									char path[160];
									std::snprintf(path, sizeof(path), "/tmp/fix6/texrgba_%llu_%lux%lu_%llx.ppm", (unsigned long long)fl,
									              (unsigned long)base_image.width, (unsigned long)base_image.height, (unsigned long long)addr);
									if (FILE* f = std::fopen(path, "wb")) {
										std::fprintf(f, "P6\n%lu %lu\n255\n", (unsigned long)base_image.width, (unsigned long)base_image.height);
										for (size_t i = 0; i < pix.size(); i += 4) std::fwrite(&pix[i], 1, 3, f);
										std::fclose(f);
									}
								}
							}
							static std::atomic<uint32_t> s_texuniq_dumps {0};
							if (KYTY_ENV("KYTY_DUMP_TEXUNIQ") != nullptr && base_image.pixelFormat == MTLPixelFormatR8Unorm && nzr >= 0.0 &&
							    base_image.width >= 256 && s_texuniq_dumps.fetch_add(1) < 24) {
								// KYTY_DUMP_TEXUNIQ=1 (with KYTY_LOG_TEX_UNIQ): R8 images are written as /tmp/fix6/tex_<flip>_<w>x<h>_<addr>.pgm.
								std::vector<uint8_t> pix(base_image.width * base_image.height);
								[base_image getBytes:pix.data() bytesPerRow:base_image.width
								          fromRegion:MTLRegionMake2D(0, 0, base_image.width, base_image.height) mipmapLevel:0];
								char path[160];
								std::snprintf(path, sizeof(path), "/tmp/fix6/tex_%llu_%lux%lu_%llx.pgm", (unsigned long long)fl,
								              (unsigned long)base_image.width, (unsigned long)base_image.height, (unsigned long long)addr);
								if (FILE* f = std::fopen(path, "wb")) {
									std::fprintf(f, "P5\n%lu %lu\n255\n", (unsigned long)base_image.width, (unsigned long)base_image.height);
									std::fwrite(pix.data(), 1, pix.size(), f);
									std::fclose(f);
								}
							}
							std::fprintf(stderr, "[TexUniq] hash=%016llx flip=%llu stage=%c idx=%zu addr=0x%llx %ux%u tfmt=%u tile=%u dst_sel=%u%u%u%u mtl=%lu nz=%.2f%% guest_nz=%.2f%% d4=%08x d5=%08x\n",
							             (unsigned long long)(stage.program ? stage.program->shader_hash : 0), (unsigned long long)fl,
							             args == ps_args ? 'P' : 'V', i, (unsigned long long)addr, w, h, (unsigned)tex.Format(),
							             (unsigned)tex.TileMode(), tex.DstSelX(), tex.DstSelY(), tex.DstSelZ(), tex.DstSelW(),
							             (unsigned long)base_image.pixelFormat, nzr, TraceNonZero(addr, 8192), tex.fields[4], tex.fields[5]);
						}
					}
				}
				bool storage_image = false;
				if (stage.program) for (const auto& binding : stage.program->bindings.descriptors) {
					const auto kind = static_cast<uint32_t>(binding.kind);
					if (kind >= ShaderRecompiler::IR::FirstStorageImageBinding &&
					    kind < static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers) &&
					    std::find(binding.resources.begin(), binding.resources.end(), i) != binding.resources.end()) storage_image = true;
				}
                id<MTLTexture> sampled_base=base_image;
                if(!storage_image && !constant_volume && !constant_cube)
                    sampled_base=TypedGraphicsArrayView(stage,i,tex,base_image,true);
				if (id<MTLTexture> texture = (storage_image || constant_volume) ? base_image : ApplyDstSel(sampled_base, tex)) {
					static const char* watch = KYTY_ENV("KYTY_LOG_BOUND_IMAGE");
					if (watch && args == ps_args && stage.program && addr == std::strtoull(watch, nullptr, 16)) {
						const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load();
						static const uint64_t first = KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP") ?
						    std::strtoull(KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP"), nullptr, 10) : 0;
						if (flip >= first && flip - first < 4) {
							const auto swizzle = texture.swizzle;
							std::fprintf(stderr, "[BoundPS] hash=%016llx slot=%zu addr=%llx fmt=%u tile=%u target=%lu mtl=%lu dim=%lux%lux%lu layers=%lu writer=%d guest=%03x host=%u,%u,%u,%u\n",
							             (unsigned long long)stage.program->shader_hash, i, (unsigned long long)addr,
							             (unsigned)tex.Format(), (unsigned)tex.TileMode(), (unsigned long)texture.textureType,
							             (unsigned long)texture.pixelFormat, (unsigned long)texture.width, (unsigned long)texture.height,
							             (unsigned long)texture.depth, (unsigned long)texture.arrayLength,
							             base_image == GpuWrittenArrayFor(tex, w, h), tex.DstSelXYZW(), (unsigned)swizzle.red, (unsigned)swizzle.green,
							             (unsigned)swizzle.blue, (unsigned)swizzle.alpha);
						}
					}
					args[64 + i] = [texture gpuResourceID]._impl;
					if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({static_cast<uint32_t>(64 + i), nil, 0, texture, nil});
					if (args == ps_args && PassTraceActive() && s_trace_draw_inputs.size() < 64) s_trace_draw_inputs.push_back({texture, static_cast<uint32_t>(64 + i), addr, w, h, static_cast<uint32_t>(tex.Format()), static_cast<uint32_t>(tex.TileMode())});
					MetalDrawExecutor::Instance().UseResource(texture, storage_image ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead);
					if (storage_image) RecordComputeStorage(addr, base_image, tex.TileMode(), true);
					// Presenter lookup by guest address (the flip buffer is bound as an image by its writer). The image
					// itself, not its DST_SEL view: compute later binds the registered object as a writable storage image.
					if (!prepared_array && !constant_cube && !constant_volume && (base_image.textureType != MTLTextureType2DArray || !GpuWritableArraysEnabled())) {
						RegisterComputeWrittenImage(addr, (__bridge void*)base_image);
					}
				}
			}
		}
		for (uint32_t i = 0; i < 64; ++i) {
			if (args[64 + i] == 0) {
				// Use a compatible zero image for declared slots with no texture.
				if (stage.program != nullptr && i < stage.program->info.images.size()) {
					const auto& image = stage.program->info.images[i];
					if (image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
						if (auto zero = NullImageFor(image, false)) {
							args[64 + i] = [zero gpuResourceID]._impl;
							if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({64u + i, nil, 0, zero, nil});
							MetalDrawExecutor::Instance().UseResource(zero, MTLResourceUsageRead);
						}
					}
                    ShaderTextureResource missing{};
                    const bool descriptor_present=stage.resources && i<stage.resources->images.size();
                    if(descriptor_present)std::copy_n(stage.resources->images[i].dwords.begin(),8,missing.fields);
                    // An actual null sampled descriptor backed by a compatible
                    // zero image is the specified resource result, not a missing
                    // texture. Keep diagnostics/fatal checks for every other case.
                    if(!descriptor_present || !missing.IsNull() || args[64+i]==0)
                        NoteFallback("unbound image slot",static_cast<uint32_t>(stage.program->shader_hash),static_cast<uint32_t>(stage.program->shader_hash>>32),i);
					// KYTY_LOG_UNBOUND=1: what the guest descriptor of such a slot holds (null T#, an unsupported type or format, or an
					// address with nothing behind it), once per shader slot.
					static const bool s_log_unbound = KYTY_ENV("KYTY_LOG_UNBOUND") != nullptr || KYTY_ENV("KYTY_RESOURCE_BIND_DIAG") != nullptr;
					if (s_log_unbound) {
						static std::mutex s_ub_mutex;
						static std::set<std::tuple<uint64_t, uint32_t, bool, bool>> s_ub_seen;
						std::lock_guard<std::mutex> ub_lock(s_ub_mutex);
						ShaderTextureResource tex {};
						const bool has_desc = stage.resources != nullptr && i < stage.resources->images.size();
						if (has_desc) std::copy_n(stage.resources->images[i].dwords.begin(), 8, tex.fields);
						if (s_ub_seen.size()<4096 && s_ub_seen.emplace(stage.program->shader_hash, i, has_desc, tex.IsNull()).second) {
							std::fprintf(stderr, "[Unbound] %c hash=%016llx guest=%016llx slot=%u source=%u pc=0x%x desc=%d null=%d dim=%d addr=0x%llx %ux%u fmt=%u type=%u tile=%u lvls=%u-%u dst_sel=%u%u%u%u d=%08x %08x %08x %08x\n",
							             args == ps_args ? 'P' : 'V', (unsigned long long)stage.program->shader_hash, (unsigned long long)stage.program->guest_hash, i, image.source, image.first_use_pc, has_desc ? 1 : 0,
							             tex.IsNull() ? 1 : 0,
							             static_cast<int>(stage.program->info.images[i].dimension), (unsigned long long)tex.Base40(),
							             static_cast<unsigned>(tex.Width5()) + 1u, static_cast<unsigned>(tex.Height5()) + 1u, (unsigned)tex.Format(),
							             (unsigned)tex.Type(), (unsigned)tex.TileMode(), (unsigned)tex.BaseLevel(), (unsigned)tex.LastLevel(),
							             tex.DstSelX(), tex.DstSelY(), tex.DstSelZ(), tex.DstSelW(), tex.fields[0], tex.fields[1], tex.fields[2], tex.fields[3]);
						}
					}
				}
				if (args[64 + i] == 0) args[64 + i] = def_tex_id;
			}
		}
        if(!capture(args)) {
            // Same 32 IDs; the default and actual samplers have long-lived ownership.
            std::fill_n(args+128,32,def_samp_id);
            const auto count=stage.program && stage.resources?std::min<size_t>(32,stage.program->info.samplers.size()):0;
            for(uint32_t i=0;i<count;++i)
                if(auto sampler=StageSampler(stage,i))args[128+i]=[sampler gpuResourceID]._impl;
        } else for (uint32_t i = 0; i < 32; ++i) {
			id<MTLSamplerState> sampler = StageSampler(stage, i);
			if (sampler == nil) sampler = s_default_sampler;
			args[128 + i] = sampler ? [sampler gpuResourceID]._impl : def_samp_id;
			if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({128u + i, nil, 0, nil, sampler});
		}
	};

	const auto GuestGpuAddress = [](uint64_t vaddr, size_t size) -> uint64_t {
		if (vaddr == 0) {
			return 0;
		}
		auto alloc = MetalBufferManager::Instance().GetBufferForGuestRange(
		    vaddr, size != 0 ? size : 4096);
		if (alloc.IsValid() && alloc.buffer) {
			MetalDrawExecutor::Instance().UseResource(alloc.buffer, MTLResourceUsageRead);
		}
		return alloc.gpu_addr;
	};

	// Image descriptors are declared as arrays at NativeBinding(stage, kind); element
	// ids are binding + position in that array. The snapshot's image list is indexed by
	// resource, so the slot cannot be derived from the resource index alone.
	const auto ImageBindingSlot = [](const ShaderStageRuntime& stage, uint32_t resource,
	                                 uint32_t& slot) -> bool {
		if (stage.program == nullptr) {
			return false;
		}
		for (const auto& binding: stage.program->bindings.descriptors) {
			const auto kind = static_cast<uint32_t>(binding.kind);
			if (kind < ShaderRecompiler::IR::FirstImageBinding ||
			    kind >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) {
				continue;
			}
			const auto it = std::find(binding.resources.begin(), binding.resources.end(), resource);
			if (it == binding.resources.end()) {
				continue;
			}
			static const bool s_spvc_abi_slot = KYTY_ENV("KYTY_SPVC_ABI") != nullptr;
			if (s_spvc_abi_slot || stage.program->stage == ShaderType::Mesh) {
				const auto layout = Libs::Graphics::Metal::ComputeSpvcAbiLayout(stage.program->bindings, stage.program->stage);
				slot = layout.BaseOf(binding.kind) + static_cast<uint32_t>(it - binding.resources.begin());
				return true;
			}
			slot = ShaderRecompiler::IR::NativeBinding(stage.program->stage, binding.kind) +
			       static_cast<uint32_t>(it - binding.resources.begin());
			return true;
		}
		return false;
	};

	const auto BindLegacyStage = [&](uint64_t* args, uint32_t base, uint32_t image_base,
	                                 const ShaderStageRuntime& stage,
	                                 const ShaderVertexInputBuffer* vertex_buffers,
	                                 int vertex_count) {
		// KYTY_SPVC_ABI: resource ids come from the per-shader layout, not the legacy offsets.
		static const bool s_spvc_abi_bind = KYTY_ENV("KYTY_SPVC_ABI") != nullptr;
		const bool abi_on = stage.program != nullptr &&
		                    (s_spvc_abi_bind || stage.program->stage == ShaderType::Mesh);
		const auto abi_layout = abi_on ? Libs::Graphics::Metal::ComputeSpvcAbiLayout(stage.program->bindings, stage.program->stage)
		                               : Libs::Graphics::Metal::SpvcAbiLayout {};
		using DescKind = ShaderRecompiler::IR::DescriptorBindingKind;
		// Kinds the shader does not declare map to 256 (out of range), so every write below is skipped.
		const auto AbiBaseOr256 = [&](DescKind kind) {
			const uint32_t v = abi_layout.BaseOf(kind);
			return v == Libs::Graphics::Metal::SpvcAbiLayout::kNotPresent ? 256u : v;
		};
		const uint32_t abi_buf  = abi_on ? AbiBaseOr256(DescKind::Buffers) : base;
		const uint32_t abi_srt  = abi_on ? AbiBaseOr256(DescKind::FlattenedSrt) : base + 53;
		const uint32_t abi_samp = abi_on ? AbiBaseOr256(DescKind::Samplers) : base + 49;
		const bool mesh_stage = stage.program != nullptr && stage.program->stage == ShaderType::Mesh;
		if (mesh_stage) {
			const uint32_t bda_index = AbiBaseOr256(DescKind::BdaPagetable);
			if (bda_index < 256u) {
				if (auto root = BindGuestAddressSpaceBuffer(true)) {
					s_vs_caps.push_back({bda_index, root, 0, nil, nil});
				}
			}
		}
		for (int i = 0; vertex_buffers != nullptr && i < vertex_count && i < 5; ++i) {
			const auto ga = GuestGpuAllocation(
			    vertex_buffers[i].addr,
			    static_cast<size_t>(vertex_buffers[i].stride) * vertex_buffers[i].num_records);
			if (ga.gpu_addr != 0) {				if (KYTY_ENV("KYTY_TRACE_VB") != nullptr && args == vs_args && ga.buffer != nil &&
				    Libs::Graphics::TraceWindow::Active()) {
					static std::atomic<uint32_t> s_vb_log {0};
					if (s_vb_log.fetch_add(1) < 12) {
						const uint32_t stride = vertex_buffers[i].stride;
						const uint64_t vaddr = vertex_buffers[i].addr;
						const size_t nbytes = static_cast<size_t>(stride) * 4;
						std::vector<uint8_t> gmem(nbytes, 0);
						const bool gok = Libs::LibKernel::Memory::TryReadBacking(vaddr, gmem.data(), nbytes);
						const uint8_t* bptr = static_cast<const uint8_t*>([ga.buffer contents]) + ga.offset;
						size_t diff = 0;
						for (size_t b = 0; b < nbytes; ++b) diff += gmem[b] != bptr[b];
						std::fprintf(stderr, "[VB] vaddr=0x%llx stride=%u num=%u off=%llu backing_ok=%d bytes_diff=%zu/%zu v0=%08x %08x %08x %08x v1=%08x %08x\n",
						             (unsigned long long)vaddr, stride, vertex_buffers[i].num_records,
						             (unsigned long long)ga.offset, gok ? 1 : 0, diff, nbytes,
						             ((const uint32_t*)gmem.data())[0], ((const uint32_t*)gmem.data())[1],
						             ((const uint32_t*)gmem.data())[2], ((const uint32_t*)gmem.data())[3],
						             stride >= 8 ? ((const uint32_t*)gmem.data())[stride / 4] : 0u,
						             stride >= 8 ? ((const uint32_t*)gmem.data())[stride / 4 + 1] : 0u);
					}
				}
				if (abi_buf + i >= 256u) continue;
				args[abi_buf + i] = ga.gpu_addr;
				if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({abi_buf + i, ga.buffer, ga.offset, nil, nil});
			}
		}
		if (stage.resources) {
			const auto& snap = *stage.resources;
			for (size_t b = 0; b < snap.buffers.size() && b < 5; ++b) {
				if (abi_buf + b < 256u && args[abi_buf + b] != 0) {
					continue;
				}
				const auto& desc = snap.buffers[b];
				const uint64_t addr =
				    (static_cast<uint64_t>(desc.dwords[1] & 0xFFFF) << 32) | desc.dwords[0];
				size_t size = 0;
				if (stage.program && b < stage.program->info.buffers.size()) {
					size = stage.program->info.buffers[b].max_byte_extent;
				}
				const size_t descriptor_bytes = mesh_stage ? VsharpBytes(desc.dwords) : 0;
				// Dynamic mesh indices can reach every record described by the V#.
				const size_t view_bytes = std::max(size, std::min<size_t>(descriptor_bytes, 256u << 20));
				auto ga = GuestGpuAllocation(addr, view_bytes);
				if (!ga.IsValid() && view_bytes != size) ga = GuestGpuAllocation(addr, size);
				if (mesh_stage && KYTY_ENV("KYTY_LOG_DESC") != nullptr) {
					static const uint64_t filter = KYTY_ENV("KYTY_PROBE_HASH") ? std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) : 0;
					static uint32_t logged = 0;
					if ((filter == 0 || filter == s_trace_vs_hash || filter == s_trace_ps_hash) && logged < 16) {
						++logged;
						std::fprintf(stderr, "[MeshBuffer] hash=%016llx slot=%zu static=%zu descriptor=%zu bound=%zu\n",
						             (unsigned long long)s_trace_vs_hash, b, size, descriptor_bytes, static_cast<size_t>(ga.size));
					}
				}
				if (KYTY_ENV("KYTY_TRACE_VB") != nullptr && args == vs_args && ga.buffer != nil &&
				    Libs::Graphics::TraceWindow::Active()) {
					static std::atomic<uint32_t> s_vb3 {0};
					if (s_vb3.fetch_add(1) < 12) {
						const size_t nb = std::min<size_t>(size != 0 ? size : 4096, 256);
						std::vector<uint8_t> gm(nb, 0);
						const bool gok = Libs::LibKernel::Memory::TryReadBacking(addr, gm.data(), nb);
						const uint8_t* bp = static_cast<const uint8_t*>([ga.buffer contents]) + ga.offset;
						size_t dif = 0;
						for (size_t q = 0; q < nb; ++q) dif += gm[q] != bp[q];
						const uint32_t* g32 = reinterpret_cast<const uint32_t*>(gm.data());
						const uint32_t* b32 = reinterpret_cast<const uint32_t*>(bp);
						std::fprintf(stderr, "[VB2] slot=%u vaddr=0x%llx size=%zu off=%llu backing_ok=%d diff=%zu/%zu guest=%08x %08x %08x %08x bound=%08x %08x %08x %08x\n",
						             static_cast<uint32_t>(abi_buf + b), (unsigned long long)addr, size, (unsigned long long)ga.offset,
						             gok ? 1 : 0, dif, nb, g32[0], g32[1], g32[2], g32[3], b32[0], b32[1], b32[2], b32[3]);
					}
				}
				if (ga.gpu_addr != 0) {
					if (abi_buf + b < 256u) args[abi_buf + b] = ga.gpu_addr;
					if (abi_buf + b < 256u) {
						const auto offset = mesh_stage ? ga.offset : ga.offset & ~static_cast<NSUInteger>(255);
						if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({static_cast<uint32_t>(abi_buf + b), ga.buffer, offset, nil, nil});
						if (mesh_stage) vs_sizes[b] = static_cast<uint32_t>(std::min<uint64_t>(ga.size, descriptor_bytes));
					}
				}
			}
			{
				static std::atomic<uint32_t> s_legacy_log {0};
				if (s_legacy_log.fetch_add(1) < 8) {
					std::fprintf(stderr,
					             "[Bind] legacy base=%u stage=%u srt=%zu bufs=%zu imgs=%zu buf0=0x%llx\n",
					             base,
					             static_cast<uint32_t>(stage.program ? stage.program->stage
					                                                 : ShaderType::Unknown),
					             snap.flattened_srt.size(), snap.buffers.size(), snap.images.size(),
					             static_cast<unsigned long long>(args[base]));
				}
			}
			if (!snap.flattened_srt.empty()) {
				static std::atomic<uint32_t> s_srt_stats {0};
				if (s_srt_stats.fetch_add(1) < 10) {
					size_t non_zero = 0;
					for (const uint32_t word: snap.flattened_srt) {
						if (word != 0) ++non_zero;
					}
					std::fprintf(stderr, "[SrtData] base=%u words=%zu nz=%zu first=0x%08x 0x%08x\n",
					             base, snap.flattened_srt.size(), non_zero,
					             snap.flattened_srt[0],
					             snap.flattened_srt.size() > 1 ? snap.flattened_srt[1] : 0u);
				}
				// The SPIRV-Cross shaders read the SRT through a device pointer, so it
				// must live in Metal-visible memory. Pad and zero the tail so stray
				// indices stay inside the allocation.
				const size_t bytes = snap.flattened_srt.size() * sizeof(uint32_t);
				const size_t padded = bytes + 1024;
				auto alloc = MetalBufferManager::Instance().AllocateDynamic(padded, 16);
				if (alloc.IsValid()) {
					std::memset(static_cast<uint8_t*>(alloc.cpu_addr) + bytes, 0, 1024);
					std::memcpy(alloc.cpu_addr, snap.flattened_srt.data(), bytes);
					if (abi_srt < 256u) args[abi_srt] = alloc.gpu_addr;
					if (abi_srt < 256u) if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({abi_srt, alloc.buffer, alloc.offset, nil, nil});
					MetalDrawExecutor::Instance().UseResource(alloc.buffer, MTLResourceUsageRead);
				}
			}
			for (size_t i = 0; i < snap.images.size() && (image_base + i) < base + 49; ++i) {
				const auto& desc = snap.images[i];
				ShaderTextureResource tex {};
				for (size_t f = 0; f < 8; ++f) {
					tex.fields[f] = desc.dwords[f];
				}
				const uint64_t addr = tex.Base40();
				const uint32_t w    = static_cast<uint32_t>(tex.Width5()) + 1u;
				const uint32_t h    = static_cast<uint32_t>(tex.Height5()) + 1u;
				{
					static std::mutex s_fmt_mutex;
					static std::set<uint32_t> s_fmt_seen;
					const uint32_t key = (static_cast<uint32_t>(tex.Format()) << 8u) |
					                     static_cast<uint32_t>(tex.TileMode());
					std::lock_guard<std::mutex> lock(s_fmt_mutex);
					if (s_fmt_seen.size() < 24 && s_fmt_seen.insert(key).second) {
						std::fprintf(stderr, "[TexFmt] format=%u tile=%u (%ux%u addr=0x%llx)\n",
						             static_cast<uint32_t>(tex.Format()),
						             static_cast<uint32_t>(tex.TileMode()), w, h,
						             static_cast<unsigned long long>(addr));
					}
				}
				uint32_t image_slot = image_base + static_cast<uint32_t>(i);
				const bool slot_known = ImageBindingSlot(stage, static_cast<uint32_t>(i), image_slot);
				if (abi_on && (!slot_known || image_slot >= 256u)) {
					// Not declared by the shader's layout: encoding it at a legacy slot would miss the argument encoder's range.
					continue;
				}
				if (id<MTLTexture> texture = ApplyDstSel(GraphicsImageFor(tex, w, h, addr), tex)) {
					args[image_slot] = [texture gpuResourceID]._impl;
					if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({image_slot, nil, 0, texture, nil});
					if (image_slot == 58 && stage.program != nullptr && KYTY_ENV("KYTY_READBACK_TEX") != nullptr) {
						static const uint64_t s_rb_hash = [] {
							const char* v = KYTY_ENV("KYTY_PROBE_HASH");
							return v != nullptr ? std::strtoull(v, nullptr, 0) : 0ull;
						}();
						static bool s_rb_done = false;
						if (!s_rb_done && stage.program->shader_hash == s_rb_hash) {
							s_rb_done = true;
							std::fprintf(stderr, "[Readback] slot=58 texture %lux%lu fmt=%lu addr=0x%llx\n",
							             (unsigned long)[texture width], (unsigned long)[texture height],
							             (unsigned long)[texture pixelFormat], (unsigned long long)addr);
							MetalPresenter::Instance().DumpTextureToPpm((__bridge void*)texture, "/tmp/readback_tex58.ppm");
							{
								const uint64_t nbytes = static_cast<uint64_t>([texture width]) * [texture height];
								std::vector<uint8_t> via_backing(nbytes);
								const bool ok = Libs::LibKernel::Memory::TryReadBacking(addr, via_backing.data(), nbytes);
								const auto* direct = reinterpret_cast<const uint8_t*>(addr);
								uint64_t nzb = 0, nzd = 0;
								for (uint64_t i = 0; i < nbytes; ++i) {
									nzb += via_backing[i] != 0;
									nzd += direct[i] != 0;
								}
								std::fprintf(stderr, "[Readback] guest bytes=%llu backing_ok=%d nz_backing=%llu nz_direct=%llu\n",
								             (unsigned long long)nbytes, ok ? 1 : 0, (unsigned long long)nzb, (unsigned long long)nzd);
							}
						}
					}
					MetalDrawExecutor::Instance().UseResource(texture, MTLResourceUsageRead);
					static const bool s_dump_bound = [] {
						const char* value = KYTY_ENV("KYTY_DUMP_BOUND_TEX");
						return value != nullptr && value[0] == '1';
					}();
					static const uint64_t s_dump_bound_after = [] {
						const char* value = KYTY_ENV("KYTY_DUMP_BOUND_TEX_AFTER");
						return value != nullptr ? std::strtoull(value, nullptr, 0) : 100000ull;
					}();
					if (s_dump_bound && base == 55 && MetalDrawSequence() > s_dump_bound_after) {
						static std::atomic<uint32_t> s_dump_tex {0};
						const uint32_t index = s_dump_tex.fetch_add(1);
						if (index < 8) {
							char path[128];
							std::snprintf(path, sizeof(path), "/tmp/tex_%02u_%ux%u.ppm", index, w, h);
							MetalPresenter::Instance().DumpTextureToPpm(
							    (__bridge void*)texture, path);
							std::fprintf(stderr,
							             "[TexDump] %s addr=0x%llx fmt=%u tile=%u is_rt=%d\n",
							             path, static_cast<unsigned long long>(addr),
							             static_cast<uint32_t>(tex.Format()),
							             static_cast<uint32_t>(tex.TileMode()),
							             IsLinearRenderTargetAddress(addr) ? 1 : 0);
						}
					}
					static std::atomic<uint32_t> s_tex_stats {0};
					if (s_tex_stats.fetch_add(1) < 10) {
						const auto* bytes = reinterpret_cast<const uint8_t*>(addr);
						const size_t span = std::min<size_t>(static_cast<size_t>(w) * h * 4, 1u << 20);
						size_t non_zero = 0;
						for (size_t k = 0; k < span; k += 251) {
							if (bytes[k] != 0) ++non_zero;
						}
						std::fprintf(stderr,
						             "[TexData] addr=0x%llx %ux%u fmt=%u tile=%u nz=%zu/%zu first=%02x%02x%02x%02x\n",
						             static_cast<unsigned long long>(addr), w, h,
						             static_cast<uint32_t>(tex.Format()),
						             static_cast<uint32_t>(tex.TileMode()), non_zero,
						             span / 251, bytes[0], bytes[1], bytes[2], bytes[3]);
					}
				}
			}
		}
		if (abi_on) {
			for (const auto& e: abi_layout.entries) {
				const bool is_sampler = e.kind == DescKind::Samplers;
				const bool is_image   = ShaderRecompiler::IR::ImageBindingResourceClass(e.kind) != ShaderRecompiler::IR::ImageResourceClass::None;
				if (!is_sampler && !is_image) continue;
				for (uint32_t j = 0; j < e.count; ++j) {
					const uint32_t id = e.base_id + j;
					if (id >= 256 || args[id] != 0) continue;
					if (is_sampler) {
						args[id] = def_samp_id;
						if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({id, nil, 0, nil, s_default_sampler});
					} else {
						args[id] = def_tex_id;
						if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({id, nil, 0, s_default_tex, nil});
					}
				}
			}
		} else {
		for (uint32_t i = 1; i <= 48; ++i) {
			if (args[base + i] == 0) { args[base + i] = def_tex_id; if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({base + i, nil, 0, s_default_tex, nil}); }
		}
		if (args[abi_samp] == 0) { args[abi_samp] = def_samp_id; if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({abi_samp, nil, 0, nil, s_default_sampler}); }
		for (uint32_t i = 56; i <= 103 && base + i < 256; ++i) {
			if (args[base + i] == 0) { args[base + i] = def_tex_id; if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({base + i, nil, 0, s_default_tex, nil}); }
		}
		if (base + 104 < 256 && args[base + 104] == 0) { args[base + 104] = def_samp_id; if(capture(args)) (args == ps_args ? s_ps_caps : s_vs_caps).push_back({base + 104, nil, 0, nil, s_default_sampler}); }
		}
	};

	const bool vs_msl = vs_info.stage.program != nullptr && vs_info.stage.program->native_msl;
	const bool ps_msl = ps_info.stage.program != nullptr && ps_info.stage.program->native_msl;
	stage_tag = 'V';
	if (!strict_quad_vertex && !vs_msl) {
		BindLegacyStage(vs_args, 0, 1, vs_info.stage, vs_info.buffers, vs_info.buffers_num);
	}
	stage_tag = 'P';
	if (pixel_active && !ps_msl) {
		BindLegacyStage(ps_args, 55, 56, ps_info.stage, nullptr, 0);
	}
	stage_tag = 'V';
	if (!strict_quad_vertex && (vs_info.stage.program == nullptr || vs_msl)) {
		BindMslStage(vs_args, vs_info.stage, vs_msl ? nullptr : vs_info.buffers,
		             vs_msl ? 0 : vs_info.buffers_num);
	}
	stage_tag = 'P';
	if (pixel_active && (ps_info.stage.program == nullptr || ps_msl)) {
		BindMslStage(ps_args, ps_info.stage, nullptr, 0);
	}
	if (s_default_buf != nil) {
		MetalDrawExecutor::Instance().UseResource(s_default_buf, MTLResourceUsageRead);
		for (size_t i = 0; i < 64; ++i) {
			if (vs_args[i] == 0) {
				vs_args[i] = def_buf_addr;
				if (mesh_draw.empty()) vs_sizes[i] = 0;
			}
			if (ps_args[i] == 0) {
				ps_args[i] = def_buf_addr;
				ps_sizes[i] = 0;
			}
		}
	}
	// These ABI control words are not buffer lengths. Populate them after null
	// buffer initialization, which otherwise clears the RECTLIST mode/sentinel
	// and makes the fourth vertex read past the three-record guest descriptor.
	vs_sizes[59] = s_rect_idx[0];
	vs_sizes[60] = s_rect_idx[1];
	vs_sizes[61] = s_rect_idx[2];
	vs_sizes[62] = 0x00FFFFFFu;
	vs_sizes[63] = s_rect_indexed ? 2u : (s_draw_is_indirect_rect_list ? 3u : (s_draw_is_rect_list ? 1u : 0u));
	// Every native VS declares the indirect RECTLIST snapshot. Non-RECTLIST
	// draws take another branch, but still require a valid default binding.
	MetalDrawExecutor::Instance().SetVertexBuffer(s_default_buf, 0, 26);
	// Binding can return a shorter allocation or snapshot than the guest descriptor.
	if(!strict_quad_vertex)MetalDrawExecutor::Instance().SetVertexBytes(vs_sizes, sizeof(vs_sizes), 25);
	MetalDrawExecutor::Instance().SetFragmentBytes(ps_sizes, sizeof(ps_sizes), 25);

	if (bind_trace) {
		auto dwords = [](const auto& snap) {
			std::string out;
			for (size_t i = 0; i < 16 && i < snap.user_data.size(); ++i) {
				char d[16];
				std::snprintf(d, sizeof(d), "%s%08x", i ? "," : "", snap.user_data[i]);
				out += d;
			}
			return out;
		};
		const uint64_t vs_hash = vs_info.stage.program ? vs_info.stage.program->shader_hash : 0;
		const uint64_t ps_hash = (pixel_active && ps_info.stage.program) ? ps_info.stage.program->shader_hash : 0;
		auto udn = [](const auto* snap, const auto* prog) {
			char b[64];
			std::snprintf(b, sizeof(b), "n=%zu,base=%u,regs=%zu", snap ? snap->user_data.size() : 0,
			              prog ? prog->user_data_base : 0u, prog ? prog->bindings.user_data_registers.size() : 0);
			return std::string(b);
		};
		std::fprintf(stderr, "BIND seq=%llu V=%016llx P=%016llx vud=[%s] pud=[%s] vn=[%s] pn=[%s]%s\n",
		             (unsigned long long)TraceWindow::NextDraw(), (unsigned long long)vs_hash,
		             (unsigned long long)ps_hash, (vs_info.stage.resources ? dwords(*vs_info.stage.resources) : std::string()).c_str(),
		             (ps_info.stage.resources ? dwords(*ps_info.stage.resources) : std::string()).c_str(),
		             udn(vs_info.stage.resources, vs_info.stage.program).c_str(),
		             udn(ps_info.stage.resources, ps_info.stage.program).c_str(), bt.c_str());
	}
	if (KYTY_ENV("KYTY_TRACE_SLOTS") != nullptr && pixel_active && ps_info.stage.program != nullptr) {
		static std::unordered_set<uint64_t> s_seen_slots;
		const uint64_t ps_key = ps_info.stage.program->shader_hash;
		static const uint64_t s_slot_hash = [] {
			const char* v = KYTY_ENV("KYTY_PROBE_HASH");
			return v != nullptr ? std::strtoull(v, nullptr, 0) : 0ull;
		}();
		const bool want = s_slot_hash != 0 ? (ps_key == s_slot_hash) : s_seen_slots.size() < 4;
		if (want && s_seen_slots.insert(ps_key).second) {
			std::string desc;
			for (const auto& b: ps_info.stage.program->bindings.descriptors) {
				desc += " kind=" + std::to_string(static_cast<uint32_t>(b.kind)) + " res=[";
				for (size_t i = 0; i < b.resources.size() && i < 4; ++i) {
					desc += std::to_string(b.resources[i]) + (i + 1 < b.resources.size() ? "," : "");
				}
				desc += "]";
			}
			std::fprintf(stderr, "[Slots] PS=%016llx msl=%d count=%u desc:%s\n", (unsigned long long)ps_key,
			             ps_info.stage.program->native_msl ? 1 : 0,
			             static_cast<unsigned>(ShaderRecompiler::IR::DescriptorBindingKind::Count), desc.c_str());
			std::fprintf(stderr, "[Slots] ps_args 55..60:");
			for (int i = 55; i <= 60; ++i) std::fprintf(stderr, " [%d]=%llx", i, (unsigned long long)ps_args[i]);
			std::fprintf(stderr, " | 103..105:");
			for (int i = 103; i <= 105; ++i) std::fprintf(stderr, " [%d]=%llx", i, (unsigned long long)ps_args[i]);
			std::fprintf(stderr, "\n");
		}
	}
	auto build_gfx_argbuf = [&](id<MTLFunction> fn, const std::vector<ArgCapture>& caps, bool is_pixel) -> id<MTLBuffer> {
		static std::unordered_map<uint64_t, id<MTLArgumentEncoder>> s_gfx_argenc;
		id<MTLDevice> gdev = MetalContext::Instance().GetDevice();
		const uint64_t key = (is_pixel ? 1ull << 63 : 0) ^ (uint64_t)(uintptr_t)(__bridge void*)fn;
		id<MTLArgumentEncoder> gae = nil;
		auto git = s_gfx_argenc.find(key);
		if (git != s_gfx_argenc.end()) {
			gae = git->second;
		} else {
			gae = [fn newArgumentEncoderWithBufferIndex:0];
			s_gfx_argenc[key] = gae;
		}
		id<MTLBuffer> gbuf = KytyNewBuffer(gdev, gae.encodedLength, MTLResourceStorageModeShared, __LINE__);
		std::memset([gbuf contents], 0, gae.encodedLength);
		[gae setArgumentBuffer:gbuf offset:0];
		for (const auto& c: caps) {
			if (c.buffer != nil) {
				[gae setBuffer:c.buffer offset:c.offset atIndex:c.index];
			} else if (c.texture != nil) {
				[gae setTexture:c.texture atIndex:c.index];
				if (is_pixel && PassTraceActive() && s_trace_draw_inputs.size() < 64) s_trace_draw_inputs.push_back({c.texture, c.index, 0, 0, 0, 0, 0});
			} else if (c.sampler != nil) {
				[gae setSamplerState:c.sampler atIndex:c.index];
			}
		}
		return gbuf;
	};
	// KYTY_VS_DBG=<hash>: bind the vertex-stage debug buffer (index 27) when the probed shader is bound.
	if (const char* vsdbg = KYTY_ENV("KYTY_VS_DBG"); vsdbg != nullptr && vs_info.stage.program != nullptr &&
	    std::strtoull(vsdbg, nullptr, 0) == vs_info.stage.program->shader_hash) {
		id<MTLDevice> ddev = MetalContext::Instance().GetDevice();
		s_vsdbg_buf = KytyNewBuffer(ddev, 8 * 8 * sizeof(uint32_t), MTLResourceStorageModeShared, __LINE__);
		std::memset([s_vsdbg_buf contents], 0, 8 * 8 * sizeof(uint32_t));
		MetalDrawExecutor::Instance().SetVertexBuffer(s_vsdbg_buf, 0, 27);
	}
	// Vertex stage through the argument encoder (KYTY_ARGENC_GFX=1), with the same per-index check.
    if(strict_quad_vertex) { /* QuadStageBinding::Bind supplies buffer 0. */ }
	else if (!mesh_draw.empty()) {
		auto encoder = MetalContext::Instance().GetActiveRenderEncoder();
		[encoder setMeshBytes:vs_sizes length:sizeof(vs_sizes) atIndex:25];
		if (ShaderHasArgumentBuffer0(vs_info.stage.program->shader_hash)) {
			id<MTLFunction> function = MetalShaderManager::Instance().GetFunction(vs_info.stage.program->shader_hash);
			id<MTLBuffer> args = build_gfx_argbuf(function, s_vs_caps, false);
			[encoder setMeshBuffer:args offset:0 atIndex:0];
		}
	} else if (KYTY_ENV("KYTY_ARGENC_GFX") != nullptr && vs_info.stage.program != nullptr) {
		id<MTLFunction> vfn = MetalShaderManager::Instance().GetFunction(vs_info.stage.program->shader_hash);
		if (vfn != nil && ShaderHasArgumentBuffer0(vs_info.stage.program->shader_hash)) {
			if (KYTY_ENV("KYTY_ARGENC_CHECK") != nullptr) {
				static std::atomic<uint32_t> s_vchk_log {0};
				std::unordered_map<uint32_t, size_t> last_for_index;
				for (size_t ci = 0; ci < s_vs_caps.size(); ++ci) last_for_index[s_vs_caps[ci].index] = ci;
				size_t mism = 0;
				for (const auto& kv: last_for_index) {
					const auto& c = s_vs_caps[kv.second];
					uint64_t expect = 0;
					if (c.buffer != nil) expect = [c.buffer gpuAddress] + c.offset;
					else if (c.texture != nil) expect = [c.texture gpuResourceID]._impl;
					else if (c.sampler != nil) expect = [c.sampler gpuResourceID]._impl;
					if (vs_args[c.index] != expect) {
						mism++;
						if (s_vchk_log.fetch_add(1) < 8) {
							std::fprintf(stderr, "[ArgCheck] VS idx=%u raw=0x%llx object=0x%llx\n", c.index,
							             (unsigned long long)vs_args[c.index], (unsigned long long)expect);
						}
					}
				}
				std::fprintf(stderr, "[ArgCheck] VS entries=%zu mismatches=%zu\n", last_for_index.size(), mism);
			}
			id<MTLBuffer> vbuf = build_gfx_argbuf(vfn, s_vs_caps, false);
			MetalDrawExecutor::Instance().SetVertexBuffer(vbuf, 0, 0);
		} else {
			MetalDrawExecutor::Instance().SetVertexBytes(vs_args, sizeof(vs_args), 0);
		}
	} else {
		MetalDrawExecutor::Instance().SetVertexBytes(vs_args, sizeof(vs_args), 0);
	}
	// KYTY_ARGENC_GFX=1: graphics argument buffers built from the captured legacy bindings through
	// MTLArgumentEncoder (buffers by setBuffer, textures/samplers by index). Legacy raw path otherwise.
	if (KYTY_ENV("KYTY_ARGENC_GFX") != nullptr && pixel_active && ps_info.stage.program != nullptr) {
		id<MTLFunction> pfn = MetalShaderManager::Instance().GetFunction(ps_info.stage.program->shader_hash);
		if (pfn != nil && ShaderHasArgumentBuffer0(ps_info.stage.program->shader_hash)) {
			id<MTLBuffer> pbuf = build_gfx_argbuf(pfn, s_ps_caps, true);
			if (KYTY_ENV("KYTY_ARGENC_CHECK") != nullptr) {
				static std::atomic<uint32_t> s_chk_log {0};
				size_t mism = 0, total = 0;
				// The legacy binders may write an index more than once; the last write is what the raw array holds.
				std::unordered_map<uint32_t, size_t> last_for_index;
				for (size_t ci = 0; ci < s_ps_caps.size(); ++ci) last_for_index[s_ps_caps[ci].index] = ci;
				for (const auto& kv: last_for_index) {
					const auto& c = s_ps_caps[kv.second];
					uint64_t expect = 0;
					if (c.buffer != nil) expect = [c.buffer gpuAddress] + c.offset;
					else if (c.texture != nil) expect = [c.texture gpuResourceID]._impl;
					else if (c.sampler != nil) expect = [c.sampler gpuResourceID]._impl;
					const uint64_t raw = ps_args[c.index];
					total++;
					// Buffers: the raw value is the GPU address; textures/samplers: the resource id.
					if (raw != expect) {
						mism++;
						if (s_chk_log.fetch_add(1) < 8) {
							std::fprintf(stderr, "[ArgCheck] PS idx=%u raw=0x%llx object=0x%llx kind=%s\n", c.index,
							             (unsigned long long)raw, (unsigned long long)expect,
							             c.buffer ? "buffer" : (c.texture ? "texture" : "sampler"));
						}
					}
				}
				std::fprintf(stderr, "[ArgCheck] PS entries=%zu mismatches=%zu\n", total, mism);
			}
			MetalDrawExecutor::Instance().SetFragmentBuffer(pbuf, 0, 0);
		} else {
			MetalDrawExecutor::Instance().SetFragmentBytes(ps_args, sizeof(ps_args), 0);
		}
	} else {
		MetalDrawExecutor::Instance().SetFragmentBytes(ps_args, sizeof(ps_args), 0);
	}

	{
		static std::atomic<uint64_t> s_bind_seq {0};
		const uint64_t seq = s_bind_seq.fetch_add(1);
		if (seq % 500 == 0) {
			const auto& vs_snap = vs_info.stage.resources;
			const auto& ps_snap = ps_info.stage.resources;
			std::fprintf(stderr,
			             "[Bind] seq=%llu ps_msl=%d vs_srt=%zu vs_bufs=%zu ps_srt=%zu "
			             "ps_bufs=%zu ps_imgs=%zu\n",
			             (unsigned long long)seq, ps_msl ? 1 : 0,
			             vs_snap ? vs_snap->flattened_srt.size() : 0,
			             vs_snap ? vs_snap->buffers.size() : 0,
			             ps_snap ? ps_snap->flattened_srt.size() : 0,
			             ps_snap ? ps_snap->buffers.size() : 0,
			             ps_snap ? ps_snap->images.size() : 0);
		}
	}
}


// Surface conversion uses compute/blit encoders and reopens the render pass.
// Resolve every image before setting pipeline, viewport, or resource bindings;
// a newly opened render encoder does not inherit any of that state.
static void PrepareGraphicsImages(const ShaderStageRuntime& stage) {
	if (!stage.resources) return;
	const auto& images = stage.resources->images;
	for (size_t i = 0; i < images.size() && i < 64; ++i) {
		ShaderTextureResource tex {};
		std::copy_n(images[i].dwords.begin(), 8, tex.fields);
		if (tex.Base40() == 0) continue;
        if(stage.program && i<stage.program->info.images.size() && ConstantSampledVolume(&stage.program->info.images[i],tex))continue;
		const auto* image=stage.program && i<stage.program->info.images.size()?&stage.program->info.images[i]:nullptr;
        const bool sampled=image && image->resource_class==ShaderRecompiler::IR::ImageResourceClass::Sampled && !image->written && !image->atomic && !image->atomic64;
        if(sampled && PrepareLinearArray(stage,i,tex))continue;
        if(!GraphicsImageFor(tex,tex.Width5()+1u,tex.Height5()+1u,tex.Base40(),sampled) && stage.program) {
            static std::set<std::tuple<uint64_t,size_t,uint64_t>> seen;
            if(seen.size()<128 && seen.insert({stage.program->shader_hash,i,tex.Base40()}).second)
                std::fprintf(stderr,"[TexUnavailableStage] stage=%u guest=%016llx native=%016llx slot=%zu addr=0x%llx\n",
                    unsigned(stage.program->stage),(unsigned long long)stage.program->guest_hash,
                    (unsigned long long)stage.program->shader_hash,i,(unsigned long long)tex.Base40());
        }
	}
}

// Optional, bounded probe for exact native PS hash:resource-slot pairs
// whose cached source was independently verified to decode packed counts.
// Capture the same swizzled integer view as the pixel shader, before its
// argument allocation; no synchronous CPU readback and no guest mutations.
static void ProbePackedLightLists(const ShaderStageRuntime& stage,uint64_t rt) {
    static const char* spec=KYTY_ENV("KYTY_METAL_LIGHT_LIST_PROBE");
    if(!spec || !stage || !rt || !PrefixCompletionEnabled() || PassTimerEnabled() || PassTraceActive())return;
    static const auto selected=[&] {
        std::map<uint64_t,std::pair<uint32_t,uint32_t>> slots;
        for(const char* p=spec;*p;) {
            char* e=nullptr;const auto hash=std::strtoull(p,&e,16);
            if(e==p || *e!=':')break;
            p=e+1;const auto slot=std::strtoul(p,&e,10);
            if(e==p || slot>=64 || (*e && *e!=',' && *e!=':'))break;
            uint32_t list=0;
            if(*e==':'){
                p=e+1;const auto n=std::strtoul(p,&e,10);
                if(e==p || n>=64 || (*e && *e!=','))break;
                list=uint32_t(n);
            }
            slots.emplace(hash,std::pair{uint32_t(slot),list});if(!*e)break;p=e+1;
        }
        return slots;
    }();
    const auto it=selected.find(stage.program->shader_hash);
    if(it==selected.end())return;
    static unsigned captures=0;
    static uint64_t last_flip=UINT64_MAX;
    const auto flip=TraceWindow::g_flip.load();
    if(captures>=8 || flip==last_flip)return;
    const uint32_t slot=it->second.first,list_slot=it->second.second;
    const auto& snap=*stage.resources;
    static std::array<unsigned,8> rejects{};
    const auto reject=[&](unsigned reason){
        if(rejects[reason]++<4)std::fprintf(stderr,"[LightListProbeReject] ps=%016llx image=%u buffer=%u reason=%u flip=%llu\n",
            (unsigned long long)stage.program->shader_hash,slot,list_slot,reason,(unsigned long long)flip);
    };
    if(slot>=snap.images.size() || slot>=stage.program->info.images.size() || list_slot>=snap.buffers.size() ||
        stage.program->info.images[slot].resource_class!=ShaderRecompiler::IR::ImageResourceClass::Sampled){reject(0);return;}
    auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
    if(!ctx.HasEncodedGuestWorkForCompile()){reject(1);return;}
    ShaderTextureResource desc{};
    std::copy_n(snap.images[slot].dwords.begin(),8,desc.fields);
    if(!desc.Base40()){reject(2);return;}
    const auto& image=stage.program->info.images[slot];
    if(image.written || image.atomic || image.atomic64){reject(0);return;}
    if(PreparedLinearArrayFor(stage,slot,desc,s_draw_seq.load(std::memory_order_relaxed)+1,false))return;
    auto base=GraphicsImageFor(desc,desc.Width5()+1u,desc.Height5()+1u,desc.Base40(),true);
    auto texture=ApplyDstSel(TypedGraphicsArrayView(stage,slot,desc,base,false),desc);
    LightListProbePlan plan{};
    if(!texture || texture.textureType!=MTLTextureType2DArray || !LightListProbeFormat(texture.pixelFormat) ||
        !MakeLightListProbePlan(texture.width,texture.height,texture.arrayLength,plan)){
        if(rejects[3]<4)std::fprintf(stderr,"[LightListProbeView] type=%lu fmt=%lu dim=%lux%lux%lu guest_type=%u guest_fmt=%u\n",
            (unsigned long)texture.textureType,(unsigned long)texture.pixelFormat,(unsigned long)texture.width,(unsigned long)texture.height,(unsigned long)texture.arrayLength,
            unsigned(desc.Type()),unsigned(desc.Format()));
        reject(3);return;
    }
    static auto pipeline=MakeLightListProbePipeline(ctx.GetDevice());
    if(!pipeline){reject(4);return;}
    auto output=[ctx.GetDevice() newBufferWithLength:size_t(plan.count)*sizeof(LightListSample) options:MTLResourceStorageModeShared];
    if(!output){reject(5);return;}
    MetalRenderPassDesc resume{};bool reopen=false;
    // The earlier prefix is submitted with the original ordering/budget.
    // Resume only STORE attachments, with LOAD; pending labels and
    // visibility/discard/memoryless passes are rejected by the helper.
    if(!exec.SubmitBeforeCompile(resume,reopen)){reject(6);return;}
    const uint64_t hash=stage.program->shader_hash,addr=desc.Base40();
    const uint64_t list_words=VsharpBytes(snap.buffers[list_slot].dwords)/4u;
    const uint32_t swizzle=desc.DstSelXYZW(),fmt=uint32_t(texture.pixelFormat);
    const unsigned capture=++captures;last_flip=flip;
    if(exec.BeginComputePass()) {
        auto cb=ctx.GetCurrentCommandBuffer();auto enc=ctx.GetActiveComputeEncoder();
        if(EncodeLightListProbe(enc,pipeline,texture,output,plan)) {
            enc.label=@"Packed light list probe";
            KytyFaultOpSet("packed_light_list_probe");
            MetalContext::Instance().RequireHostCompletionForLabelTail();
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                if(completed.status!=MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr,"[LightListProbe] capture=%u invalid GPU completion\n",capture);return;
                }
                const auto stats=AnalyzeLightList({static_cast<const LightListSample*>(output.contents),plan.count},list_words);
                std::fprintf(stderr,"[LightListProbe] capture=%u flip=%llu ps=%016llx slot=%u addr=%llx fmt=%u swizzle=%03x dim=%ux%ux%u samples=%u/%u list_words=%llu nonempty=%u max_counts=%u/%u/%u max_total=%u sum_counts=%llu/%llu/%llu outside_list=%u above8192=%u worst=%08x:%08x\n",
                    capture,(unsigned long long)flip,(unsigned long long)hash,slot,(unsigned long long)addr,fmt,swizzle,
                    plan.width,plan.height,plan.layers,plan.count,plan.total,(unsigned long long)list_words,stats.nonempty,
                    stats.maximum[0],stats.maximum[1],stats.maximum[2],stats.max_total,
                    (unsigned long long)stats.sum[0],(unsigned long long)stats.sum[1],(unsigned long long)stats.sum[2],
                    stats.outside_list,stats.above_guard,stats.worst.first,stats.worst.packed);
            }];
        }
        exec.EndComputePass();
        ctx.CommitCommandBuffer(false);
    }
    if(reopen)EXIT_IF(!exec.BeginRenderPass(resume));
}

static uint32_t FragmentColorExportMask(const ShaderPixelInputInfo& pixel) {
	uint32_t mask = 0;
	if (pixel.stage.program) {
		for (const auto& output: pixel.stage.program->info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt && output.index < 8)
				mask |= 1u << output.index;
		}
	}
	return mask;
}

static void DumpVolumeColumn(id<MTLTexture> image) {
	std::fprintf(stderr, " center column:");
	for (NSUInteger z = 0; z < image.depth; ++z) {
		uint32_t word = 0;
		[image getBytes:&word bytesPerRow:4 bytesPerImage:4
		     fromRegion:MTLRegionMake3D(image.width / 2, image.height / 2, z, 1, 1, 1) mipmapLevel:0 slice:0];
		std::fprintf(stderr, " %08x", word);
	}
	std::fputc('\n', stderr);
}

// One-shot RT bisection for both indexed and automatic draws. Sample before
// pipeline/viewport setup: waiting closes the encoder, so the caller must reopen it.
static bool DumpRtBeforeDrawImpl(const HW::Context& context, uint64_t ps_hash,
                                 const ShaderPixelInputInfo& pixel_info,unsigned sky) {
    const char* sky_dir=sky==2?KYTY_ENV("KYTY_DUMP_SKY_HDR_DIR"):sky?KYTY_ENV("KYTY_DUMP_SKY_DIR"):nullptr;
    const char* spec=sky?(sky_dir?"auto,3f273b821bf901f4,0,1":nullptr):KYTY_ENV("KYTY_DUMP_RT_DRAW");
    if(spec==nullptr)return false;
    struct CaptureState {
        uint64_t selected_addr=0,flip0=0;
        bool started=false;
        uint32_t count=0;
        unsigned epochs=0;
    };
    static CaptureState states[3];
    auto& state=states[sky];
    auto& [selected_addr,flip0,started,count,epochs]=state;
	char* end = nullptr;
	const bool automatic=std::strncmp(spec,"auto,",5)==0;
    if(automatic)end=const_cast<char*>(spec+4);
    const uint64_t fixed_addr=automatic?0:std::strtoull(spec,&end,16);
	const uint64_t want_ps = (end && *end == ',') ? std::strtoull(end + 1, &end, 16) : 0;
    // Diagnostic only; the default remains a one-shot capture.
    static const uint64_t interval=[] {
        const char* v=KYTY_ENV("KYTY_DUMP_RT_REPEAT");
        return v?std::max<uint64_t>(25,std::strtoull(v,nullptr,10)):0ull;
    }();
    static const unsigned max_epochs=[] {
        const char* v=KYTY_ENV("KYTY_DUMP_RT_MAX_EPOCHS");
        return v?unsigned(std::clamp<uint64_t>(std::strtoull(v,nullptr,10),1,12)):1u;
    }();
    const uint64_t capture_interval=sky?500:interval;
    const unsigned capture_max=sky?8:max_epochs;
	    if (!automatic && fixed_addr==0) return false;
    const auto mask=context.GetRenderTargetMask();
    const uint64_t flip=Libs::Graphics::TraceWindow::g_flip.load();
    const char* min_env=KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP");
    const uint64_t min_flip=min_env?std::strtoull(min_env,nullptr,10):0;
    const auto* program=pixel_info.stage.program;
    const uint64_t guest_hash=program?program->guest_hash:0;
    const bool match=want_ps==0 || ps_hash==want_ps || guest_hash==want_ps;
    const bool due=!started || (capture_interval && flip>flip0 && flip-flip0>=capture_interval);
    const bool begin=due && epochs<capture_max && match && flip>=min_flip;
    if(!begin && (!started || flip!=flip0))return false;
    uint64_t want_addr=automatic?selected_addr:fixed_addr;
    unsigned slot=RENDER_COLOR_ATTACHMENTS_MAX;
    if(automatic && begin) {
        // This known composition writes its atmospheric color to MRT1.
        // Resolve the actual bound address, not an address from an old run.
        const unsigned atmospheric_slot=sky?0:1;
        if(((mask>>(4u*atmospheric_slot))&0xfu)!=0 &&
           context.GetRenderTarget(atmospheric_slot).base.addr!=0) {
            slot=atmospheric_slot;
            want_addr=context.GetRenderTarget(slot).base.addr;
        } else {
            static unsigned rejected=0;
            if(rejected++<4)std::fprintf(stderr,"[%s] matching shader flip=%llu mask=%x but MRT%u unavailable\n",sky?"SkyCapture":"AtmosCapture",(unsigned long long)flip,mask,atmospheric_slot);
            return false;
        }
    } else {
        for(unsigned i=0;i<RENDER_COLOR_ATTACHMENTS_MAX;++i)
            if(((mask>>(4u*i))&0xfu)!=0 && context.GetRenderTarget(i).base.addr==want_addr){slot=i;break;}
    }
    if(slot==RENDER_COLOR_ATTACHMENTS_MAX)return false;
    const auto& rt=context.GetRenderTarget(slot);
    const auto fmt=MetalFormatFromRenderTarget(rt.info.format,rt.info.channel_type,rt.info.channel_order);
    if(sky==2 && fmt!=MTLPixelFormatRG11B10Float)return false;
    if(sky==1 && KYTY_ENV("KYTY_DUMP_SKY_HDR_DIR") && fmt==MTLPixelFormatRG11B10Float)return false;
    if(const char* filter=KYTY_ENV("KYTY_DUMP_RT_FORMAT");
        !sky && filter && uint32_t(fmt)!=std::strtoul(filter,nullptr,10))return false;
    if(begin) {
        selected_addr=want_addr;started=true;count=0;flip0=flip;++epochs;
        if(automatic)std::fprintf(stderr,"[%s] epoch=%u flip=%llu guest=%016llx native=%016llx addr=%llx slot=%u mask=%x fmt=%u\n",
            sky?"SkyCapture":"AtmosCapture",epochs,(unsigned long long)flip,(unsigned long long)guest_hash,(unsigned long long)ps_hash,(unsigned long long)want_addr,slot,mask,unsigned(fmt));
    }
    if(!started || flip!=flip0)return false;
    const uint32_t k = count++;
	bool dumped = false;
	for (const char* q = end; q && *q == ',';) {
		const uint32_t kk = static_cast<uint32_t>(std::strtoul(q + 1, const_cast<char**>(&q), 10));
		if (kk != k) continue;
		MetalRenderer::Instance().WaitIdle();
		void* texture = MetalRenderer::Instance().GetRenderTextureForAddressFormat(want_addr, (uint32_t)fmt);
		char path[1024];
        const char* dir = sky?sky_dir:KYTY_ENV("KYTY_DUMP_RT_DIR");
        if (!dir) dir = "/tmp/fix6";
        std::string epoch_dir;
        if(capture_interval) {
            epoch_dir=(std::filesystem::path(dir)/("flip-"+std::to_string(flip0))).string();
            std::error_code ec;std::filesystem::create_directories(epoch_dir,ec);
            if(ec || epoch_dir.size()>900){std::fprintf(stderr,"[AtmosCapture] output directory unavailable\n");return true;}
            dir=epoch_dir.c_str();
        }
		std::snprintf(path, sizeof(path), "%s/rt_%u.ppm", dir, k);
		if (texture) MetalPresenter::Instance().DumpTextureToPpm(texture, path);
		const auto& bc = context.GetBlendControl(slot);
		std::fprintf(stderr, "[RtDraw] k=%u flip=%llu ps=%016llx slot=%u fmt=%u mask=%x/%x blend=%d/%u/%u -> %s\n", k,
		             (unsigned long long)flip0, (unsigned long long)ps_hash, slot, (unsigned)fmt,
		             mask, context.GetShaderRegisters().m_cbShaderMask,
		             bc.enable ? 1 : 0, (unsigned)bc.color_srcblend, (unsigned)bc.color_destblend, path);
		if (k == 0 && pixel_info.stage.resources) {
			std::fprintf(stderr, "[RtGuestShader] %016llx\n", static_cast<unsigned long long>(guest_hash));
			const auto& snap = *pixel_info.stage.resources;
			if (!snap.buffers.empty()) {
				const auto& desc = snap.buffers.front().dwords;
				const uint64_t address = (static_cast<uint64_t>(desc[1] & 0xffffu) << 32u) | desc[0];
				std::array<uint32_t, 64> words {};
				const size_t bytes = std::min<size_t>(sizeof(words), VsharpBytes(desc));
				if (address != 0 && bytes != 0 && LibKernel::Memory::TryReadBacking(address, words.data(), bytes)) {
					std::fprintf(stderr, "[RtConstants] addr=%llx bytes=%zu words:", (unsigned long long)address, bytes);
					for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) std::fprintf(stderr, " %08x", words[i]);
					std::fputc('\n', stderr);
				}
			}
			for (size_t i = 0; i < snap.images.size(); ++i) {
				ShaderTextureResource t {};
				std::copy_n(snap.images[i].dwords.begin(), 8, t.fields);
				const uint32_t w = t.Width5()+1u, h = t.Height5()+1u;
				id<MTLTexture> image = GraphicsImageFor(t,w,h,t.Base40());
				if(capture_interval) {
                    std::fprintf(stderr,"[%s] flip=%llu native=%016llx slot=%zu addr=%llx guest_dim=%ux%ux%u guest_type=%u fmt=%u tile=%u swz=%03x host_type=%lu host_dim=%lux%lux%lu host_fmt=%lu host_storage=%lu\n",
                        sky?"SkyInput":"AtmosInput",(unsigned long long)flip0,(unsigned long long)ps_hash,i,(unsigned long long)t.Base40(),w,h,unsigned(t.Depth())+1u,
                        unsigned(t.Type()),unsigned(t.Format()),unsigned(t.TileMode()),t.DstSelXYZW(),(unsigned long)(image?image.textureType:0),
                        (unsigned long)(image?image.width:0),(unsigned long)(image?image.height:0),(unsigned long)(image?image.depth:0),
                        (unsigned long)(image?image.pixelFormat:0),(unsigned long)(image?image.storageMode:0));
                }
                if (image == nil) continue;
                // For a selected array, capture the sampled channels on each cube face.
				const char* array_address = KYTY_ENV("KYTY_DUMP_RT_ARRAY_ADDRESS");
				if (image.textureType == MTLTextureType2DArray &&
                    ((sky && i==0 && image.arrayLength>=6 && image.width<=1024 && image.height<=1024) ||
                     (!sky && array_address && t.Base40()==std::strtoull(array_address,nullptr,16)))) {
                    if(sky) {
                        auto writer=GpuWrittenArrayFor(t,w,h);
                        std::fprintf(stderr,"[SkyCube] flip=%llu addr=%llx layers=%lu mips=%lu base=%u last=%u writer=%p bound=%p\n",
                            (unsigned long long)flip0,(unsigned long long)t.Base40(),(unsigned long)image.arrayLength,
                            (unsigned long)image.mipmapLevelCount,unsigned(t.BaseLevel()),unsigned(t.LastLevel()),
                            (__bridge void*)writer,(__bridge void*)image);
                    }
					for (NSUInteger layer = 0; layer < std::min<NSUInteger>(image.arrayLength, 6); ++layer) {
						id<MTLTexture> face = [image newTextureViewWithPixelFormat:image.pixelFormat textureType:MTLTextureType2D
						                                             levels:NSMakeRange(0, 1) slices:NSMakeRange(layer, 1)];
						std::snprintf(path, sizeof(path), "%s/input_%zu_layer_%lu.ppm", dir, i, (unsigned long)layer);
						if (MetalPresenter::Instance().DumpTextureToPpm((__bridge void*)ApplyDstSel(face, t), path)) {
							std::fprintf(stderr, "[RtInputArray] slot=%zu addr=%llx layer=%lu -> %s\n",
							             i, (unsigned long long)t.Base40(), (unsigned long)layer, path);
						}
					}
				}
				const bool packed_float = image.pixelFormat == MTLPixelFormatRG11B10Float;
				if (image.textureType == MTLTextureType3D && image.storageMode == MTLStorageModeShared &&
				    (image.pixelFormat == MTLPixelFormatRGBA16Float || packed_float)) {
					std::array<uint16_t, 4> voxel {};
					const size_t texel_bytes = packed_float ? sizeof(uint32_t) : sizeof(voxel);
					std::fprintf(stderr, "[RtVolume] slot=%zu addr=%llx %lux%lux%lu tile=%u mtl=%lu",
					             i, (unsigned long long)t.Base40(), (unsigned long)image.width,
					             (unsigned long)image.height, (unsigned long)image.depth, (unsigned)t.TileMode(),
					             (unsigned long)image.pixelFormat);
					for (const auto& xyz: std::array<std::array<NSUInteger, 3>, 5> {{
					    {0, 0, 0}, {image.width - 1, 0, 0}, {0, image.height - 1, 0},
					    {0, 0, image.depth - 1}, {image.width / 2, image.height / 2, image.depth / 2},
					}}) {
						[image getBytes:voxel.data() bytesPerRow:texel_bytes bytesPerImage:texel_bytes
						    fromRegion:MTLRegionMake3D(xyz[0], xyz[1], xyz[2], 1, 1, 1) mipmapLevel:0 slice:0];
						if (packed_float) {
							const uint32_t word = uint32_t(voxel[0]) | (uint32_t(voxel[1]) << 16);
							std::fprintf(stderr, " %08x", word);
						} else {
							std::fprintf(stderr, " (%04x,%04x,%04x,%04x)", voxel[0], voxel[1], voxel[2], voxel[3]);
						}
					}
					std::fputc('\n', stderr);
					if(interval && packed_float) {
                        // Fixed stratified raw samples of completed volume data.
                        // Resource observation, not the shader's exact coordinates.
                        for(unsigned z=0;z<=8;++z) {
                            const auto iz=(image.depth-1)*z/8u;
                            std::fprintf(stderr,"[AtmosVolume] flip=%llu slot=%zu z=%lu dim=%lux%lux%lu raw:",
                                (unsigned long long)flip0,i,(unsigned long)iz,(unsigned long)image.width,(unsigned long)image.height,(unsigned long)image.depth);
                            for(unsigned y=0;y<=4;++y)for(unsigned x=0;x<=4;++x) {
                                uint32_t word=0;
                                [image getBytes:&word bytesPerRow:4 bytesPerImage:4 fromRegion:MTLRegionMake3D((image.width-1)*x/4u,(image.height-1)*y/4u,iz,1,1,1) mipmapLevel:0 slice:0];
                                std::fprintf(stderr," %08x",word);
                            }
                            std::fputc('\n',stderr);
                        }
                    }
                    if (packed_float && KYTY_ENV("KYTY_DUMP_VOLUME_PROFILE") != nullptr) {
						std::fprintf(stderr, "[VolumeDepth] slot=%zu", i);
						DumpVolumeColumn(image);
					}
				}
				if (image.textureType != MTLTextureType2D) continue;
				MetalRenderer::Instance().WaitIdle();
				std::snprintf(path,sizeof(path),"%s/input_%zu.ppm",dir,i);
				MetalPresenter::Instance().DumpTextureToPpm((__bridge void*)image,path);
				std::fprintf(stderr,"[RtInput] slot=%zu addr=%llx %ux%u fmt=%u tile=%u mtl=%lu swz=%03x -> %s\n",i,
				             (unsigned long long)t.Base40(),w,h,(unsigned)t.Format(),(unsigned)t.TileMode(),
				             (unsigned long)image.pixelFormat,t.DstSelXYZW(),path);
			}
		}
		dumped = true;
	}
	return dumped;
}

static bool DumpRtBeforeDraw(const HW::Context& context,uint64_t ps_hash,const ShaderPixelInputInfo& pixel_info) {
    const bool atmosphere=DumpRtBeforeDrawImpl(context,ps_hash,pixel_info,0);
    const bool sky=DumpRtBeforeDrawImpl(context,ps_hash,pixel_info,1);
    const bool hdr=DumpRtBeforeDrawImpl(context,ps_hash,pixel_info,2);
    return atmosphere||sky||hdr;
}

// Trace all render-target slots. Some lighting passes put the HDR image in
// MRT1 while color target 0 is disabled.
static void TraceImageProducer(const HW::Context& context, uint64_t shader_hash,
                               const ShaderPixelInputInfo& pixel) {
	static const char* address = KYTY_ENV("KYTY_LOG_IMAGE_PRODUCER");
	if (address == nullptr || shader_hash == 0) return;
	static const uint64_t target = std::strtoull(address, nullptr, 16);
	if (target == 0) return;
	const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load();
	static const uint64_t first = KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP") ?
	    std::strtoull(KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP"), nullptr, 10) : 0;
	if (flip < first || flip - first >= 12) return;
	const auto mask = context.GetRenderTargetMask();
	for (unsigned slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; ++slot) {
		if (((mask >> (4u * slot)) & 0xfu) == 0 || context.GetRenderTarget(slot).base.addr != target) continue;
		const auto& output = context.GetRenderTarget(slot);
		std::fprintf(stderr, "[ImageProducer] flip=%llu ps=%016llx addr=%llx slot=%u fmt=%u mask=%x/%x",
		             (unsigned long long)flip, (unsigned long long)shader_hash, (unsigned long long)target,
		             slot, (unsigned)output.info.format, mask,
		             context.GetShaderRegisters().m_cbShaderMask);
		if (pixel.stage.resources) {
			for (const auto& image: pixel.stage.resources->images) {
				ShaderTextureResource desc {};
				std::copy_n(image.dwords.begin(), 8, desc.fields);
				std::fprintf(stderr, " R@%llx(%ux%u:%u swz=%03x)", (unsigned long long)desc.Base40(),
				             desc.Width5() + 1u, desc.Height5() + 1u, (unsigned)desc.Format(), desc.DstSelXYZW());
			}
		}
		std::fputc('\n', stderr);
	}
}

static bool SkipMeshForDiagnostics(const HW::Context& context) {
	static const bool skip_mesh = KYTY_ENV("KYTY_METAL_SKIP_MESH") != nullptr;
	if (!skip_mesh || (context.GetShaderStages() & 0x20u) == 0) {
		return false;
	}
	static std::atomic_bool reported {false};
	if (!reported.exchange(true, std::memory_order_relaxed)) {
		std::fprintf(stderr, "[Metal] Diagnostic mode: skipping unsupported mesh draws\n");
	}
	return true;
}

static uint32_t MeshThreadCount(const ShaderMeshInputInfo& mesh) {
	const auto logical_threads = mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
	return ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
	       std::min(mesh.host_subgroup_size, mesh.wave_size);
}

static void BindMeshCapture(const ShaderStageRuntime& stage, uint32_t first_vertex, uint32_t first_instance) {
	const uint64_t hash = stage.program->shader_hash;
	static const char* setting = KYTY_ENV("KYTY_MESH_CAPTURE_HASH");
	if (setting == nullptr || std::strtoull(setting, nullptr, 16) != hash) return;
	static const char* min_flip_setting = KYTY_ENV("KYTY_MESH_CAPTURE_FLIP");
	static const uint64_t min_flip = min_flip_setting ? std::strtoull(min_flip_setting, nullptr, 10) : 0;
	const auto flip = TraceWindow::g_flip.load();
	static unsigned int captured = 0;
	const bool capture = flip >= min_flip && captured < 8;
	constexpr size_t bytes = 36 * sizeof(uint32_t);
	static id<MTLBuffer> inactive = [] {
		id<MTLBuffer> buffer = [MetalContext::Instance().GetDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		if (buffer) std::memset(buffer.contents, 0, bytes);
		return buffer;
	}();
	id<MTLBuffer> buffer = inactive;
	if (capture) {
		buffer = [MetalContext::Instance().GetDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		if (buffer) {
			++captured;
			if (stage.resources && captured <= 2) {
				for (const auto& desc: stage.resources->buffers) {
					const uint64_t addr = (uint64_t(desc.dwords[1] & 0xffffu) << 32u) | desc.dwords[0];
					std::array<uint32_t, 64> words {};
					const size_t input_bytes = std::min<size_t>(sizeof(words), VsharpBytes(desc.dwords));
					if (input_bytes && LibKernel::Memory::TryReadBacking(addr, words.data(), input_bytes)) {
						std::fprintf(stderr, "[MeshInput] first_vertex=%u addr=%llx stride=%u words:", first_vertex,
						             (unsigned long long)addr, (desc.dwords[1] >> 16) & 0x3fffu);
						for (size_t w = 0; w < input_bytes / sizeof(uint32_t); ++w) std::fprintf(stderr, " %08x", words[w]);
						std::fputc('\n', stderr);
					}
				}
			}
			std::memset(buffer.contents, 0, bytes);
			static_cast<uint32_t*>(buffer.contents)[0] = 1;
			MetalContext::Instance().RequireHostCompletionForLabelTail();
			[MetalContext::Instance().GetCurrentCommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer> command) {
				if (command.status != MTLCommandBufferStatusCompleted) return;
				const auto* data = static_cast<const uint32_t*>(buffer.contents);
				std::fprintf(stderr, "[MeshCapture] hash=%016llx flip=%llu first_vertex=%u first_instance=%u vertices=%u primitives=%u\n",
				             (unsigned long long)hash, (unsigned long long)flip, first_vertex, first_instance, data[1], data[2]);
				for (uint32_t i = 0; i < std::min(data[1], 4u); ++i) {
					float coord[6] {};
					std::memcpy(coord, data + 4 + i * 8, sizeof(coord));
					std::fprintf(stderr, "[MeshVertex] %u clip=(%g,%g,%g,%g) uv=(%g,%g)\n",
					             i, coord[0], coord[1], coord[2], coord[3], coord[4], coord[5]);
				}
			}];
		} else {
			buffer = inactive;
		}
	}
	[MetalContext::Instance().GetActiveRenderEncoder() setMeshBuffer:buffer offset:0 atIndex:27];
}

static bool DrawMesh(const ShaderVertexInputInfo& front, const ShaderPixelInputInfo& pixel,
                     bool pixel_active, uint32_t count, uint32_t instance_count, uint32_t first_vertex,
                     uint32_t first_instance, uint32_t element_size, uint64_t index_guest_address) {
	const auto& mesh = front.mesh;
	const auto primitives = mesh.InputPrimitiveCount(count);
	if (primitives == 0 || instance_count == 0) {
		return false;
	}
	const auto groups = (primitives - 1u) / mesh.primitives_per_group + 1u;
	const uint32_t draw_data[] {
	    count, first_vertex, first_instance, element_size,
	    static_cast<uint32_t>(index_guest_address), static_cast<uint32_t>(index_guest_address >> 32u),
	};
	static_assert(std::size(draw_data) == ShaderRecompiler::IR::PushData::MeshDrawDwordCount);
	BindMetalShaderResources(front, pixel, pixel_active, draw_data);
	BindMeshCapture(front.stage, first_vertex, first_instance);
	const auto threads = MeshThreadCount(mesh);
	if (!MetalDrawExecutor::Instance().DrawMesh(groups, instance_count, threads)) {
		return false;
	}
	static std::atomic_bool reported {false};
	if (!reported.exchange(true, std::memory_order_relaxed)) {
		std::fprintf(stderr, "[MetalMesh] first draw: groups=%u instances=%u threads=%u indexed=%u\n",
		             groups, instance_count, threads, element_size != 0);
	}
	return true;
}

// The initial native quad path deliberately accepts only the ABI that passed
// the captured LS/HS/TES GPU replay. Unlike the ordinary graphics binder,
// nonempty required resources never fall back to a zero buffer or truncated view.
static thread_local QuadArgumentEncoderCache s_quad_arg_encoders;
struct QuadStageBinding {
    id<MTLFunction> function=nil;
    id<MTLBuffer> arguments=nil, srt=nil, empty_buffer=nil;
    std::vector<MetalBufferAllocation> buffers;
    std::shared_ptr<const GuestAddressSpaceBinding> bda;
    std::vector<id<MTLTexture>> images;
    std::vector<id<MTLSamplerState>> samplers;
    std::array<uint32_t,ShaderRecompiler::Msl::TessStageMetadataWords> sizes{};
    ShaderRecompiler::IR::PushData push{};

    void Prepare(const ShaderVertexInputInfo& input,QuadScratchLease* lease=nullptr) {
        using namespace ShaderRecompiler::IR;
        std::copy(input.metal_fixed_clip_words.begin(), input.metal_fixed_clip_words.end(),
                  sizes.begin() + ShaderRecompiler::Msl::FixedClipPlaneBase);
        const auto& stage=input.stage;
        EXIT_IF(!stage || !stage.program->metal_tessellation);
        const auto& prog=*stage.program;
        const auto& snap=*stage.resources;
        EXIT_IF(snap.buffers.size()!=prog.info.buffers.size() || snap.buffers.size()>64 ||
                snap.images.size()!=prog.info.images.size() || snap.images.size()>64 ||
                prog.info.samplers.size()>32 || prog.has_address_writes ||
                input.resources_num<0 || input.resources_num>ShaderVertexInputInfo::RES_MAX);
        const bool pulls_vertices=std::ranges::any_of(prog.info.vertex_fetch_components,[](uint8_t n){return n!=0;});
        if(pulls_vertices && (prog.stage!=ShaderType::Local || !input.fetch_embedded ||
                             snap.buffers.size()>32 || input.resources_num>27))
            EXIT("unsupported patch vertex pulling layout\n");
        bool has_srt=false,has_buffers=false,has_samplers=false,has_bda=false;
        for(const auto& desc:prog.bindings.descriptors) {
            if(desc.kind==DescriptorBindingKind::Buffers) has_buffers=true;
            else if(desc.kind==DescriptorBindingKind::FlattenedSrt) has_srt=true;
            else if(desc.kind==DescriptorBindingKind::Samplers) has_samplers=true;
            else if(desc.kind==DescriptorBindingKind::BdaPagetable) has_bda=true;
            else if(uint32_t(desc.kind)>=FirstImageBinding &&
                    uint32_t(desc.kind)<FirstStorageImageBinding) {}
            else EXIT("native patch stage has unsupported descriptor kind %u\n",unsigned(desc.kind));
        }
        EXIT_IF(has_buffers!=!snap.buffers.empty() || (has_srt && snap.flattened_srt.empty()));
        function=MetalShaderManager::Instance().GetFunction(prog.shader_hash);
        EXIT_IF(function==nil);
        auto dev=MetalContext::Instance().GetDevice();
        auto encoder=lease?s_quad_arg_encoders.Get(function):[function newArgumentEncoderWithBufferIndex:0];
        EXIT_IF(encoder==nil);
        const auto allocate_owned=[&](size_t size) {
            const auto allocate=[&]{return KytyNewBuffer(dev,size,MTLResourceStorageModeShared,__LINE__);};
            return lease?lease->Acquire(size,allocate):allocate();
        };
        arguments=allocate_owned(encoder.encodedLength);
        EXIT_IF(arguments==nil);
        std::memset(arguments.contents,0,arguments.length);
        [encoder setArgumentBuffer:arguments offset:0];
        // Shared strict binding for storage V# and embedded vertex V#.
        // Empty descriptors keep a zero logical size, and never expose the
        // inert argument as guest storage.
        const auto bind_range=[&](uint32_t slot,const QuadBufferRange& range) {
            if(range.kind==QuadBufferKind::Invalid)
                EXIT("invalid native patch resource: stage=%u slot=%u\n",unsigned(prog.stage),slot);
            if(range.kind==QuadBufferKind::Empty) {
                if(!empty_buffer) {
                    empty_buffer=allocate_owned(4);
                    EXIT_IF(!empty_buffer);
                    std::memset(empty_buffer.contents,0,4);
                }
                [encoder setBuffer:empty_buffer offset:0 atIndex:slot];
                sizes[slot]=0;
                return;
            }
            const uint64_t address=range.address;
            const uint32_t bytes=range.bytes;
            auto view=MetalBufferManager::Instance().GetBufferForGuestRange(address,bytes);
            if(!view.IsValid() || view.offset>view.buffer.length || bytes>view.buffer.length-view.offset)
                EXIT("native patch resource unavailable: stage=%u slot=%u addr=%llx bytes=%u\n",unsigned(prog.stage),slot,(unsigned long long)address,bytes);
            view=SnapshotBytes(view,address,bytes,true);
            if(!view.IsValid() || view.offset>view.buffer.length || bytes>view.buffer.length-view.offset)
                EXIT("native patch resource snapshot incomplete\n");
            [encoder setBuffer:view.buffer offset:view.offset atIndex:slot];
            buffers.push_back(view);
            sizes[slot]=bytes;
        };
        for(size_t i=0;i<snap.buffers.size();++i) {
            const auto& r=prog.info.buffers[i];
            const auto& d=snap.buffers[i].dwords;
            const auto range=PlanQuadBuffer(std::span(d).first<4>(),r.written,r.atomic);
            if(range.kind==QuadBufferKind::Invalid)
                EXIT("native patch resource unsupported: stage=%u slot=%zu V#=%08x %08x %08x %08x written=%u atomic=%u\n",unsigned(prog.stage),i,d[0],d[1],d[2],d[3],r.written,r.atomic);
            bind_range(static_cast<uint32_t>(i),range);
        }
        if(pulls_vertices) {
            for(uint32_t i=0;i<prog.info.vertex_fetch_components.size();++i) {
                if(!prog.info.vertex_fetch_components[i])continue;
                if(i>=static_cast<uint32_t>(input.resources_num) || i>=27u)
                    EXIT("native patch vertex attribute missing: %u\n",i);
                const auto& resource=input.resources[i];
                const auto& dst=input.resources_dst[i];
                if(dst.buffer_index<0 || dst.buffer_index>=input.buffers_num ||
                   input.buffers[dst.buffer_index].stride!=resource.Stride())
                    EXIT("native patch vertex attribute grouping mismatch: %u\n",i);
                auto range=PlanQuadVertexBuffer(std::span(resource.fields),Prospero::NumBytesPerElement(resource.Format()));
                if(range.kind==QuadBufferKind::Invalid)
                    EXIT("native patch vertex descriptor invalid: attr=%u V#=%08x %08x %08x %08x\n",i,resource.fields[0],resource.fields[1],resource.fields[2],resource.fields[3]);
                bind_range(32u+i,range);
            }
        }
        if(has_bda) {
            // Read-only address accesses only: has_address_writes was
            // rejected above. Capture once; never rewrite arguments after
            // LS/HS/TES have been encoded.
            bda=AcquireGuestAddressSpace();
            if(!bda || !bda->root)EXIT("native patch guest address table unavailable: stage=%u\n",unsigned(prog.stage));
            [encoder setBuffer:bda->root offset:0 atIndex:162];
            static std::set<uint64_t> seen_bda;
            if(seen_bda.size()<128 && seen_bda.insert(prog.shader_hash).second)
                std::fprintf(stderr,"[MetalTessBda] stage=%u shader=%016llx resources=%zu\n",unsigned(prog.stage),(unsigned long long)prog.shader_hash,bda->resources.size());
        }
        if(has_srt) {
            const size_t bytes=snap.flattened_srt.size()*4u;
            srt=allocate_owned(bytes);
            EXIT_IF(srt==nil);
            std::memcpy(srt.contents,snap.flattened_srt.data(),bytes);
            [encoder setBuffer:srt offset:0 atIndex:160];
        }
        for(size_t i=0;i<snap.images.size();++i) {
            const auto& r=prog.info.images[i];
            using D=ShaderRecompiler::Decoder::ImageDimension;
            if(r.resource_class!=ImageResourceClass::Sampled || r.numeric_class==Prospero::TextureNumericClass::Unsupported ||
               r.written || r.atomic || r.depth_compare || r.cube ||
               r.indirect_root!=ImageResource::NoIndirectImage ||
               (r.dimension!=D::Dim2D && r.dimension!=D::Dim3D && r.dimension!=D::Dim2DArray))
                EXIT("native patch image type unsupported: stage=%u slot=%zu dim=%u\n",unsigned(prog.stage),i,unsigned(r.dimension));
            ShaderTextureResource tex{};
            std::copy_n(snap.images[i].dwords.begin(),8,tex.fields);
            id<MTLTexture> image=nil;
            if(tex.IsNull()) {
                image=NullImageFor(r,false);
                sizes[ShaderRecompiler::Msl::TessNullImageMaskBase+i/32u]|=1u<<(i%32u);
            } else {
                id<MTLTexture> base=nil;
                if(r.dimension==D::Dim2DArray) {
                    base=GpuWrittenArrayFor(tex,tex.Width5()+1u,tex.Height5()+1u);
                    if(!base)base=GuestTextureCube(tex,tex.Base40(),tex.Width5()+1u,tex.Height5()+1u,true);
                    if(base && (tex.BaseLevel()!=0 || tex.LastLevel()+1u!=base.mipmapLevelCount))
                        base=MipRangeView(base,tex.BaseLevel(),tex.LastLevel()+1u-tex.BaseLevel());
                } else base=GraphicsImageFor(tex,tex.Width5()+1u,tex.Height5()+1u,tex.Base40());
                image=base?ApplyDstSel(base,tex):nil;
            }
            const auto expected=r.dimension==D::Dim2D?MTLTextureType2D:
                r.dimension==D::Dim2DArray?MTLTextureType2DArray:MTLTextureType3D;
            const auto numeric=r.numeric_class==Prospero::TextureNumericClass::Uint?PatchSampleNumeric::Uint:
                r.numeric_class==Prospero::TextureNumericClass::Sint?PatchSampleNumeric::Sint:PatchSampleNumeric::Float;
            if(!image || image.textureType!=expected || PatchTextureNumeric(image.pixelFormat)!=numeric)
                EXIT("native patch texture unavailable or incompatible: stage=%u slot=%zu addr=%llx dim=%u numeric=%u mtl=%lu\n",unsigned(prog.stage),i,(unsigned long long)tex.Base40(),unsigned(r.dimension),unsigned(r.numeric_class),(unsigned long)(image?image.pixelFormat:MTLPixelFormatInvalid));
            [encoder setTexture:image atIndex:64u+i];
            images.push_back(image);
        }
        if(has_samplers) {
            for(size_t i=0;i<prog.info.samplers.size();++i) {
                auto sampler=StageSampler(stage,static_cast<uint32_t>(i));
                if(!sampler) EXIT("native patch sampler unavailable: stage=%u slot=%zu\n",unsigned(prog.stage),i);
                [encoder setSamplerState:sampler atIndex:128u+i];
                samplers.push_back(sampler);
            }
            FillSamplerComparisons(stage,sizes.data()+ShaderRecompiler::Msl::SamplerCompareBase);
        }
        BindNativeUserData(stage,push);
    }
    void Bind(id<MTLComputeCommandEncoder> enc,NSUInteger arg_slot=0,NSUInteger push_slot=1,NSUInteger size_slot=25) const {
        [enc setBuffer:arguments offset:0 atIndex:arg_slot];
        [enc setBytes:&push length:sizeof(push) atIndex:push_slot];
        [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:size_slot];
        for(const auto& view:buffers) [enc useResource:view.buffer usage:MTLResourceUsageRead];
        if(srt) [enc useResource:srt usage:MTLResourceUsageRead];
        if(bda)bda->Declare(enc);
        if(empty_buffer) [enc useResource:empty_buffer usage:MTLResourceUsageRead];
        for(auto image:images) [enc useResource:image usage:MTLResourceUsageRead|MTLResourceUsageSample];
    }
    void Bind(id<MTLRenderCommandEncoder> enc) const {
        [enc setVertexBuffer:arguments offset:0 atIndex:0];
        [enc setVertexBytes:&push length:sizeof(push) atIndex:1];
        [enc setVertexBytes:sizes.data() length:sizeof(sizes) atIndex:25];
        for(const auto& view:buffers) [enc useResource:view.buffer usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if(srt) [enc useResource:srt usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if(bda)bda->Declare(enc,MTLRenderStageVertex);
        if(empty_buffer) [enc useResource:empty_buffer usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        for(auto image:images) [enc useResource:image usage:MTLResourceUsageRead|MTLResourceUsageSample stages:MTLRenderStageVertex];
    }
};

// Bounded, completion-ordered sampling of real patch records. These are
// diagnostic data only: no shader replacement, no extra GPU waits, and no
// reads of live guest backing. Scratch stays leased until both callbacks.
struct NativePatchProbe {
    std::filesystem::path path;
    std::array<id<MTLBuffer>,7> buffers{};
    std::array<size_t,7> patch_bytes{};
    std::array<ShaderRecompiler::IR::PushData,3> pushes{};
    uint32_t patches=0;
    void Save() const {
        if(!patches)return;
        // Capture at most first/middle/last patch, with exact record strides.
        const std::array<uint32_t,3> samples{0,patches/2,patches-1};
        std::error_code ec;std::filesystem::create_directories(path,ec);if(ec)return;
        static constexpr const char* names[]={"invocations","local","control","aux","raw-factors","packed-factors","fault"};
        for(size_t j=0;j<buffers.size();++j){
            const auto b=buffers[j];const auto n=patch_bytes[j];if(!n)continue;
            if(!b || uint64_t(n)*patches>b.length)return;
            auto dst=path/(std::string(names[j])+".bin");
            if(auto* f=std::fopen(dst.c_str(),"wb")){
                for(auto i:samples)std::fwrite(static_cast<const uint8_t*>(b.contents)+size_t(i)*n,1,n,f);
                std::fclose(f);
            }
        }
        if(auto* f=std::fopen((path/"push.bin").c_str(),"wb")){std::fwrite(pushes.data(),1,sizeof(pushes),f);std::fclose(f);}
        if(auto* f=std::fopen((path/"complete.txt").c_str(),"w")){
            std::fprintf(f,"patches=%u samples=%u,%u,%u\n",patches,samples[0],samples[1],samples[2]);
            for(size_t j=0;j<patch_bytes.size();++j)std::fprintf(f,"%s bytes_per_patch=%zu\n",names[j],patch_bytes[j]);
            std::fclose(f);
        }
        std::fprintf(stderr,"[NativePatchProbe] completed %s\n",path.c_str());
    }
};

// Feed already encoded work to the GPU before a required guest shader
// translation. Only the ordered renderer installs this hook, before any
// current-draw resource binds or indirect argument preparation. The native
// shader batch may then compile while the submitted queue prefix executes.
class ShaderCompileFeed {
public:
    ShaderProgramMissHook Hook() {
        static const bool enabled=KYTY_ENV("KYTY_METAL_FEED_BEFORE_COMPILE")!=nullptr;
        if(!enabled || !PrefixCompletionEnabled() || PassTimerEnabled() || PassTraceActive())return {};
        return {this,[](void* self){static_cast<ShaderCompileFeed*>(self)->Pause();}};
    }
    void Resume() {
        if(!submitted)return;
        if(reopen)EXIT_IF(!MetalDrawExecutor::Instance().BeginRenderPass(*pass));
        static uint64_t submits=0;
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        if(++submits<=16 || submits%100==0)
            std::fprintf(stderr,"[CompileFeed] submitted=%llu reopened=%u overlap_window_ms=%.3f\n",
                (unsigned long long)submits,unsigned(reopen),ms);
        submitted=false;pass.reset();
    }
private:
    void Pause() {
        if(submitted)return;
        pass.emplace();
        if(!MetalDrawExecutor::Instance().SubmitBeforeCompile(*pass,reopen)){pass.reset();return;}
        submitted=true;begin=std::chrono::steady_clock::now();
    }
    std::optional<MetalRenderPassDesc> pass;
    bool submitted=false,reopen=false;
    std::chrono::steady_clock::time_point begin{};
};

static void DrawNativeQuadPatches(const HW::Context& context,
        const std::array<ShaderVertexInputInfo,3>& vertex, const ShaderPixelInputInfo& pixel,
        bool pixel_active,uint32_t count,uint32_t instances,int64_t first_vertex,uint32_t first_instance,
        uint32_t index_bytes,const void* index_addr,bool indirect) {
    if(!count) return;
    const auto& t=vertex[0].tess;
    if(indirect || instances>1 || count>MaxQuadInvocations || (index_bytes && !index_addr) ||
        (index_bytes!=0 && index_bytes!=1 && index_bytes!=2 && index_bytes!=4))
        EXIT("native patch draw unsupported: count=%u input_cp=%u instances=%u index_bytes=%u indirect=%d\n",count,t.input_control_points,instances,index_bytes,indirect);
    const bool triangle=t.domain==1;
    EXIT_IF(!NativeTessellationShape(t.input_control_points,t.output_control_points,t.domain,t.partitioning,t.output_topology) || !vertex[1].stage || !vertex[2].stage);
    uint32_t patches=0;
    if(!QuadPatchCount(count,t.input_control_points,patches,t.output_control_points))EXIT("invalid patch vertex count: %u input_cp=%u\n",count,t.input_control_points);
    QuadScratchSizes scratch;
    if(!GetQuadScratchSizes(patches,t.ls_stride,t.hs_stride,vertex[1].stage.program->metal_tess_patch_bytes,scratch,t.input_control_points,t.output_control_points,t.domain))
        EXIT("native patch scratch exceeds budget: vertices=%u patches=%u input_cp=%u\n",count,patches,t.input_control_points);
    const size_t factor_bytes=patches*(triangle?sizeof(MTLTriangleTessellationFactorsHalf):sizeof(MTLQuadTessellationFactorsHalf));
    // Resolve every potentially blocking PSO before materializing current
    // draw buffers, argument encoders, texture views or scratch leases.
    auto& ctx=MetalContext::Instance();
    auto& exec=MetalDrawExecutor::Instance();
    auto dev=ctx.GetDevice();
    auto& pm=MetalPipelineManager::Instance();
    auto& sm=MetalShaderManager::Instance();
    ShaderCompileFeed feed;
    std::array<id<MTLFunction>,3> functions{};
    for(size_t i=0;i<3;++i) {
        EXIT_IF(!vertex[i].stage);
        functions[i]=sm.GetFunction(vertex[i].stage.program->shader_hash);
        EXIT_IF(!functions[i]);
    }

    MetalRenderPipelineKey key{};
    key.primitive_type=static_cast<uint32_t>(Prospero::PrimitiveType::kPatch);
    key.tess_topology=t.output_topology;
    key.tess_partitioning=t.partitioning;
    key.vs_hash=vertex[2].stage.program->shader_hash;
    key.fs_hash=pixel_active && pixel.stage.program?pixel.stage.program->shader_hash:0;
    id<MTLFunction> ps=key.fs_hash?MetalShaderManager::Instance().GetFunction(key.fs_hash):nil;
    if(pixel_active && !ps) EXIT("native patch missing pixel function\n");
    ConfigureNativeColorTargets(key,context,pixel);
    const auto& dt=context.GetDepthRenderTarget();
    if(dt.z_read_base_addr!=0 && dt.z_info.format!=Prospero::DepthFormat::kInvalid) {
        key.depth_format=MetalFormatFromDepthFormat(dt.z_info.format,false);
        if(GuestPassHasStencil(context)) key.stencil_format=MTLPixelFormatStencil8;
    }
    MaskUnwrittenColorAttachments(key,FragmentColorExportMask(pixel));
    const auto pipelines=pm.GetOrCreatePatchPipelines(
        vertex[0].stage.program->shader_hash,functions[0],
        vertex[1].stage.program->shader_hash,functions[1],key,functions[2],ps,feed.Hook());
    auto ls=pipelines.ls,hs=pipelines.hs;
    auto render=pipelines.render;
    EXIT_IF(!ls || !hs || !render || hs.maxTotalThreadsPerThreadgroup<64);

    static const bool batch_enabled=KYTY_ENV("KYTY_METAL_TESS_BATCH_PHASES")!=nullptr;
    const bool batch=batch_enabled && !PassTimerEnabled() && KYTY_ENV("KYTY_SYNC_ENCODERS")==nullptr;
    const bool readback=vertex[1].stage.program->metal_tess_control_readback;
    const bool fused=vertex[1].stage.program->metal_tess_fused_factors;
    id<MTLComputePipelineState> phase_fusion=nil;
    if(batch && fused && vertex[0].stage.program->metal_tess_phase_fusable && vertex[1].stage.program->metal_tess_phase_fusable)
        phase_fusion=sm.LoadFusedPatchPipeline(vertex[0].stage.program->shader_hash,vertex[1].stage.program->shader_hash,vertex[0].stage.program->guest_hash,vertex[1].stage.program->guest_hash,t.input_control_points,readback,feed.Hook());
    static id<MTLComputePipelineState> quad_factors=nil,triangle_factors=nil;
    auto& factor_pipeline=triangle?triangle_factors:quad_factors;
    if(!fused && !factor_pipeline) {
        feed.Hook().Notify();
        NSError* failure=nil;
        factor_pipeline=NewPatchFactorPipeline(dev,&failure,triangle?4:6);
        if(!factor_pipeline)EXIT("Metal patch factor pipeline: %s\n",failure.localizedDescription.UTF8String);
    }
    feed.Resume();
    if(pixel_active)PrepareGraphicsImages(pixel.stage);
    if(pixel_active)ProbePackedLightLists(pixel.stage,context.GetRenderTarget(0).base.addr);
    static const bool binding_pool_enabled=KYTY_ENV("KYTY_METAL_TESS_BINDING_POOL")!=nullptr;
    static auto binding_pool=std::make_shared<QuadScratchPool>(32ull<<20,4096);
    auto binding_lease=binding_pool_enabled?std::make_shared<QuadScratchLease>(binding_pool):nullptr;
    std::array<QuadStageBinding,3> bindings;
    for(size_t i=0;i<3;++i)bindings[i].Prepare(vertex[i],binding_lease.get());

    std::string error;
    std::vector<uint8_t> indices;
    // First implementation handles CPU-clean direct index lists only. Never
    // read a GPU-dirty index list via stale guest CPU backing.
    if(index_bytes) {
        indices.resize(size_t(count)*index_bytes);
        if(!Libs::LibKernel::Memory::TryReadGpuCleanBacking(reinterpret_cast<uint64_t>(index_addr),indices.data(),indices.size()))
            EXIT("native patch indexed draw requires GPU-ordered index gather\n");
    }
    std::vector<QuadInvocation> invocations;
    if(!BuildQuadInvocations(count,first_vertex,first_instance,index_bytes,indices,invocations,error))
        EXIT("native patch invocation plan: %s\n",error.c_str());
    if(count>MaxQuadPatches) {
        static std::unordered_set<uint64_t> large_draws;
        const auto id=(uint64_t(count)<<32u)|t.input_control_points;
        if(large_draws.insert(id).second)
            std::fprintf(stderr,"[MetalTessLarge] vertices=%u patches=%u input_cp=%u index_bytes=%u scratch_bytes=%zu\n",count,patches,t.input_control_points,index_bytes,
                scratch.local+scratch.control+scratch.aux+scratch.raw_factors+scratch.faults+invocations.size()*sizeof(QuadInvocation)+factor_bytes);
    }
    static const bool pool_enabled=KYTY_ENV("KYTY_METAL_TESS_SCRATCH_POOL")!=nullptr;

    // Patch shaders address logical records via the explicit patch count,
    // independent of the backing capacity. Binding buffers remain exact.
    static const bool near_fit=KYTY_ENV("KYTY_METAL_TESS_NEAR_FIT")!=nullptr;
    static const bool replace_old=KYTY_ENV("KYTY_METAL_TESS_POOL_REPLACE_OLD")!=nullptr;
    static auto pool=std::make_shared<QuadScratchPool>(64ull<<20,4096,near_fit,replace_old);
    auto lease=pool_enabled?std::make_shared<QuadScratchLease>(pool):nullptr;
    const auto make=[&](size_t n,const char* name,uint32_t fill=0u) {
        const auto allocate=[&]{return KytyNewBuffer(dev,n,MTLResourceStorageModeShared,__LINE__);};
        auto b=lease?lease->Acquire(n,allocate):allocate();
        if(!b) EXIT("native patch scratch allocation failed: %s\n",name);
        b.label=[NSString stringWithUTF8String:name];
        auto* p=static_cast<uint32_t*>(b.contents);
        std::fill_n(p,n/4u,fill);
        return b;
    };
    auto inv=make(invocations.size()*sizeof(QuadInvocation),"PatchInvocations");
    std::memcpy(inv.contents,invocations.data(),invocations.size()*sizeof(QuadInvocation));
    auto local=make(scratch.local,"PatchLS");
    auto control=make(scratch.control,"PatchHS");
    auto aux=make(scratch.aux,"PatchAux");
    // NaN sentinel detects missing required writes without substituting a
    // valid factor. Guarded attribute writes report explicit bounds faults.
    auto raw=make(scratch.raw_factors,"PatchRawFactors",0x7fc00000u);
    auto fault=make(scratch.faults,"PatchFault");
    auto factors=make(factor_bytes,"PatchFactors");


    exec.EndRenderPass();
    EXIT_IF(!exec.BeginComputePass());
    auto cb=ctx.GetCurrentCommandBuffer();
    auto enc=ctx.GetActiveComputeEncoder();
    EXIT_IF(!enc || !cb);
    const auto note_patch_stage=[&](const char* stage,uint64_t hash) {
        if(!PassTimerEnabled()) return;
        char label[128];
        std::snprintf(label,sizeof(label),"Tess%s shader=%016llx TES=%016llx",stage,
            (unsigned long long)hash,(unsigned long long)key.vs_hash);
        PassTimerNote(label);
        PassTimerItem();
    };
    if(!phase_fusion) {
        enc.label=@"Patch LS";
        note_patch_stage("LS",vertex[0].stage.program->shader_hash);
        [enc setComputePipelineState:ls];bindings[0].Bind(enc);
        [enc setBuffer:inv offset:0 atIndex:2];[enc setBuffer:local offset:0 atIndex:3];
        [enc setBytes:&patches length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(std::min(count,64u),1,1)];
    }
    const auto next_phase=[&]() -> id<MTLComputeCommandEncoder> {
        if(batch) {
            auto current=ctx.GetActiveComputeEncoder();EXIT_IF(!current);
            QuadPhaseBarrier(current);return current;
        }
        exec.EndComputePass();
        EXIT_IF(!exec.BeginComputePass() || cb!=ctx.GetCurrentCommandBuffer());
        auto current=ctx.GetActiveComputeEncoder();EXIT_IF(!current);return current;
    };
    if(!phase_fusion)enc=next_phase();
    // Preserve the original 64-lane entry ABI. On the readback variant,
    // all control records must be complete before CP0 reads them.
    const auto control_phase=[&](id<MTLComputeCommandEncoder> encoder,uint32_t phase) {
        const bool combined=phase_fusion && phase==0;
        encoder.label=combined?@"Patch LS+HS":phase?@"Patch HS readback":@"Patch HS";
        note_patch_stage(combined?"LS_HS":phase?"HS_readback":"HS",vertex[1].stage.program->shader_hash);
        [encoder setComputePipelineState:combined?phase_fusion:hs];bindings[1].Bind(encoder);
        if(combined){bindings[0].Bind(encoder,11,12,26);[encoder setBuffer:inv offset:0 atIndex:2];}
        [encoder setBuffer:local offset:0 atIndex:3];[encoder setBuffer:control offset:0 atIndex:4];
        [encoder setBuffer:aux offset:0 atIndex:5];[encoder setBuffer:raw offset:0 atIndex:6];
        [encoder setBytes:&patches length:4 atIndex:7];[encoder setBuffer:fault offset:0 atIndex:8];
        if(readback)[encoder setBytes:&phase length:4 atIndex:9];
        if(fused)[encoder setBuffer:factors offset:0 atIndex:10];
        [encoder dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    };
    control_phase(enc,0);
    if(readback)control_phase(next_phase(),1);
    if(!fused) {
        auto factor_encoder=next_phase();
        note_patch_stage("Factors",0);
        EncodeQuadFactors(factor_encoder,factor_pipeline,raw,factors,fault,patches);
    }
    exec.EndComputePass();
    // A faulty patch has all factors zero before the tessellator sees it.
    // Capture only immutable scalar draw identity and retained scratch.
    // Never consult mutable guest context from the completion thread.
    const auto fault_ls=vertex[0].stage.program->shader_hash;
    const auto fault_hs=vertex[1].stage.program->shader_hash;
    const auto fault_tes=key.vs_hash;
    const auto fault_input_cp=t.input_control_points,fault_output_cp=t.output_control_points;
    const auto fault_domain=t.domain,fault_partition=t.partitioning,fault_topology=t.output_topology;
    const auto fault_factor_count=NativeTessellationFactorCount(t.domain);
    const auto fault_min=context.GetShaderRegisters().m_vgtHosMinTessLevel;
    const auto fault_max=context.GetShaderRegisters().m_vgtHosMaxTessLevel;
    std::shared_ptr<NativePatchProbe> probe;
    if(const char* root=KYTY_ENV("KYTY_TESS_PROBE_DIR")) {
        static const uint64_t min_flip=[] {const char* v=KYTY_ENV("KYTY_TESS_PROBE_MIN_FLIP");return v?std::strtoull(v,nullptr,10):2225ull;}();
        static std::set<std::pair<uint64_t,uint64_t>> seen;
        const uint64_t flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
        if(flip>=min_flip && seen.size()<32 && seen.emplace(fault_hs,fault_tes).second) {
            const std::array<size_t,7> stride{size_t(t.input_control_points)*sizeof(QuadInvocation),size_t(t.input_control_points)*t.ls_stride,size_t(t.output_control_points)*t.hs_stride,
                vertex[1].stage.program->metal_tess_patch_bytes,size_t(fault_factor_count)*4u,size_t(fault_factor_count)*2u,4u};
            size_t total=0;for(auto n:stride)total+=n;
            if(total*3<=2u*1024u*1024u){
                probe=std::make_shared<NativePatchProbe>();probe->patches=patches;probe->patch_bytes=stride;
                probe->buffers={inv,local,control,aux,raw,factors,fault};for(size_t i=0;i<3;++i)probe->pushes[i]=bindings[i].push;
                char tag[256];std::snprintf(tag,sizeof(tag),"flip-%llu_LS-%016llx_HS-%016llx_TES-%016llx_%u-%u_d%u_p%u_t%u",
                    (unsigned long long)flip,(unsigned long long)fault_ls,(unsigned long long)fault_hs,(unsigned long long)fault_tes,fault_input_cp,fault_output_cp,fault_domain,fault_partition,fault_topology);
                probe->path=std::filesystem::path(root)/tag;
            }
        }
    }
    // Retain its shared status and raw factor buffers until Metal has finished writing them.
    MetalContext::Instance().RequireHostCompletionForLabelTail();
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        if (completed.status!=MTLCommandBufferStatusCompleted) EXIT("native patch GPU command failed\n");
        if(probe)probe->Save();
        const auto* flags=static_cast<const uint32_t*>(fault.contents);
        for (uint32_t i=0; i<patches; ++i) if (flags[i]) {
            const auto bits=flags[i];
            const auto* words=static_cast<const uint32_t*>(raw.contents)+size_t(i)*fault_factor_count;
            uint32_t factor_words[6]{};float values[6]{};
            uint32_t sentinel=0,nonfinite=0,negative=0,overmax=0,underflow=0;
            for(uint32_t f=0;f<fault_factor_count;++f) {
                factor_words[f]=words[f];values[f]=std::bit_cast<float>(words[f]);const uint32_t mask=1u<<f;
                if(words[f]==0x7fc00000u)sentinel|=mask;
                if(!std::isfinite(values[f]))nonfinite|=mask;
                else if(values[f]<0.f)negative|=mask;
                else if(values[f]>64.f)overmax|=mask;
                else if(values[f]>0.f && static_cast<_Float16>(values[f])==0)underflow|=mask;
            }
            std::fprintf(stderr,"[MetalTessFaultDetail] patch=%u/%u count=%u CP=%u/%u domain=%u partition=%u topology=%u flags=%08x LS=%016llx HS=%016llx TES=%016llx factor_fault=%u ls_loop=%u hs_loop=%u attr_faults=%08x readback=%u min=%08x(%g) max=%08x(%g) factors=%u raw=%08x,%08x,%08x,%08x,%08x,%08x values=%g,%g,%g,%g,%g,%g nan_sentinel_match=%02x nonfinite=%02x negative=%02x over64=%02x half_underflow=%02x\n",
                i,patches,count,fault_input_cp,fault_output_cp,fault_domain,fault_partition,fault_topology,bits,
                (unsigned long long)fault_ls,(unsigned long long)fault_hs,(unsigned long long)fault_tes,
                unsigned(bool(bits&NativeTessellationFactorFault)),unsigned(bool(bits&NativeTessellationLocalLoopFault)),unsigned(bool(bits&NativeTessellationControlLoopFault)),bits&0x3fu,unsigned(readback),
                fault_min,double(std::bit_cast<float>(fault_min)),fault_max,double(std::bit_cast<float>(fault_max)),fault_factor_count,
                factor_words[0],factor_words[1],factor_words[2],factor_words[3],factor_words[4],factor_words[5],
                double(values[0]),double(values[1]),double(values[2]),double(values[3]),double(values[4]),double(values[5]),sentinel,nonfinite,negative,overmax,underflow);
            std::fflush(stderr);
            EXIT("native patch validation fault: patch=%u flags=%08x\n",i,bits);
        }
        if(lease)lease->Complete();
        if(binding_lease)binding_lease->Complete();
    }];

    EXIT_IF(!s_last_pass_valid);
    auto reopen=s_last_pass_desc;
    for(uint32_t i=0;i<reopen.color_attachment_count;++i) reopen.color_attachments[i].load_action=MTLLoadActionLoad;
    if(reopen.has_depth) reopen.depth_attachment.load_action=MTLLoadActionLoad;
    if(reopen.has_stencil) reopen.stencil_attachment.load_action=MTLLoadActionLoad;
    EXIT_IF(!exec.BeginRenderPass(reopen));
    exec.SetRenderPipeline(render);
    NoteStencilUse(context,key.vs_hash,key.fs_hash);
    const bool stencil=GuestPassHasStencil(context);
    MetalStencilRefs refs{};
    auto depth=pm.GetOrCreateDepthStencilState(context.GetDepthControl(),context.GetStencilControl(),
        context.GetStencilMask(),stencil,context.GetRenderControl().stencil_clear_enable ||
        context.GetDepthRenderTarget().depth_view.stencil_write_disable,&refs);
    exec.SetDepthStencil(depth);
    if(stencil) exec.SetStencilReferences(refs.front,refs.back);
    auto raster=pm.TranslateRasterizerState(context.GetModeControl(),context.GetClipControl());
    ApplyGuestDepthBiasAndBlendColor(context,raster);
    exec.SetRasterizerState(raster);
    const auto& vp=context.GetScreenViewport().viewports[0];
    exec.SetViewport(vp.xoffset-vp.xscale,vp.yoffset-vp.yscale,vp.xscale*2.0,vp.yscale*2.0,
        vp.zoffset-(context.GetClipControl().dx_clip_space?0.0:vp.zscale),vp.zscale+vp.zoffset);
    const auto& sc=context.GetScreenViewport();
    exec.SetScissor(sc.screen_scissor_left,sc.screen_scissor_top,
        sc.screen_scissor_right>sc.screen_scissor_left?sc.screen_scissor_right-sc.screen_scissor_left:0,
        sc.screen_scissor_bottom>sc.screen_scissor_top?sc.screen_scissor_bottom-sc.screen_scissor_top:0);
    // Reuse the ordinary fragment resource binding, then replace the vertex
    // binding with the strict TES resources validated above.
    static const bool strict_tes_only=KYTY_ENV("KYTY_METAL_TESS_BIND_ONCE")!=nullptr &&
        KYTY_ENV("KYTY_BIND_TRACE")==nullptr && KYTY_ENV("KYTY_TRACE_VB")==nullptr &&
        KYTY_ENV("KYTY_LOG_VBUF")==nullptr && KYTY_ENV("KYTY_LOG_PUSH")==nullptr &&
        KYTY_ENV("KYTY_VS_DBG")==nullptr && KYTY_ENV("KYTY_ARGENC_CHECK")==nullptr &&
        KYTY_ENV("KYTY_UI_RED_PROBE_DIR")==nullptr && KYTY_ENV("KYTY_MTL_FAULT_INFO")==nullptr &&
        KYTY_ENV("KYTY_LOG_TEX")==nullptr && KYTY_ENV("KYTY_LOG_TEX_UNIQ")==nullptr &&
        KYTY_ENV("KYTY_LOG_DESC")==nullptr && KYTY_ENV("KYTY_LOG_UNBOUND")==nullptr;
    const bool bind_once=strict_tes_only && !PassTraceActive();
    BindMetalShaderResources(vertex[2],pixel,pixel_active,{},bind_once);
    auto draw=ctx.GetActiveRenderEncoder();
    EXIT_IF(!draw);
    bindings[2].Bind(draw);
    [draw setVertexBuffer:control offset:0 atIndex:4];
    [draw setVertexBytes:&patches length:4 atIndex:7];
    [draw setTessellationFactorBuffer:factors offset:0 instanceStride:0];
    note_patch_stage("TES",key.vs_hash);
    [draw drawPatches:t.output_control_points patchStart:0 patchCount:patches patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    if(lease || binding_lease) {
        // Binding the fragment stage may have committed the compute CB.
        // Attach to the *actual* render CB, not the earlier compute CB.
        auto render_cb=ctx.GetCurrentCommandBuffer();EXIT_IF(!render_cb);
        MetalContext::Instance().RequireHostCompletionForLabelTail();
        [render_cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if(completed.status!=MTLCommandBufferStatusCompleted)EXIT("native patch render command failed\n");
            if(lease)lease->Complete();
            if(binding_lease)binding_lease->Complete();
        }];
    }
    MslDrawStatExecuted();
    RecordDrawForRT(context.GetRenderTarget(0).base.addr);
    static uint64_t draws=0,phase_fused_draws=0;
    if(phase_fusion)++phase_fused_draws;
    static std::unordered_set<uint64_t> logged_tess_draws;
    const bool new_tess_draw=logged_tess_draws.insert(key.vs_hash).second;
    ++draws;
    if((pool_enabled || batch) && (draws==1 || draws%1000==0)) {
        auto stats=pool->GetStats();
        std::fprintf(stderr,"[TessPerf] draws=%llu batch=%d pool=%d hits=%llu misses=%llu retained=%llu bytes=%llu fused=%u evictions=%llu phase_fused=%llu\n",
            (unsigned long long)draws,int(batch),int(pool_enabled),(unsigned long long)stats.hits,
            (unsigned long long)stats.misses,(unsigned long long)stats.count,(unsigned long long)stats.bytes,unsigned(fused),(unsigned long long)stats.evictions,(unsigned long long)phase_fused_draws);
    }
    if((binding_pool_enabled || bind_once) && (draws==1 || draws%1000==0)) {
        auto stats=binding_pool->GetStats();
        std::fprintf(stderr,"[TessBindingPerf] draws=%llu pool=%d bind_once=%d hits=%llu misses=%llu argenc_hits=%llu argenc_misses=%llu retained=%llu bytes=%llu\n",
            (unsigned long long)draws,int(binding_pool_enabled),int(bind_once),(unsigned long long)stats.hits,
            (unsigned long long)stats.misses,(unsigned long long)s_quad_arg_encoders.Hits(),(unsigned long long)s_quad_arg_encoders.Misses(),
            (unsigned long long)stats.count,(unsigned long long)stats.bytes);
    }
    if(draws<=16 || draws%1000==0 || new_tess_draw)
        std::fprintf(stderr,"[MetalTess] executed patch draw #%llu count=%u indexed=%u first=%lld instance=%u TES=%016llx patches=%u input_cp=%u output_cp=%u winding=%u\n",
            (unsigned long long)draws,count,index_bytes!=0,(long long)first_vertex,first_instance,
            (unsigned long long)key.vs_hash,patches,t.input_control_points,t.output_control_points,t.output_topology);
    // All scratch/binding completion handlers are attached above. The
    // native sequence is indivisible; charge each of its encoded stages
    // before optionally ending the render pass and committing the CB.
    exec.FinishDrawBatch(true,(readback?5u:4u)-uint32_t(fused)-uint32_t(phase_fusion!=nil));
}

// PSO descriptors depend on shader identity and guest registers, not on
// the current draw's materialized images or indirect-argument scratch.
// Resolve before those allocations so a compile-feed commit cannot retire
// any transient current-draw resource. Set the state only after preparation.
static id<MTLRenderPipelineState> PrepareNativeDrawPipeline(
    const HW::Context& context, Prospero::PrimitiveType prim_type,
    const ShaderVertexInputInfo& vertex, const ShaderPixelInputInfo& pixel,
    uint64_t vs_hash,uint64_t ps_hash,id<MTLFunction> vs,id<MTLFunction> ps) {
    if(!vs || (ps_hash && !ps))return nil;
    MetalRenderPipelineKey key{};
    key.primitive_type=static_cast<uint32_t>(prim_type);
    if(vertex.logical_stage==ShaderType::Mesh)key.mesh_threads=MeshThreadCount(vertex.mesh);
    key.vs_hash=vs_hash;key.fs_hash=ps_hash;
    TracePsRt(context.GetRenderTarget(0).base.addr,ps_hash);
    ConfigureNativeColorTargets(key,context,pixel);
    const auto& dt=context.GetDepthRenderTarget();
    if(dt.z_read_base_addr!=0 && dt.z_info.format!=Prospero::DepthFormat::kInvalid) {
        key.depth_format=MetalFormatFromDepthFormat(dt.z_info.format,false);
        if(GuestPassHasStencil(context))key.stencil_format=MTLPixelFormatStencil8;
    }
    MaskUnwrittenColorAttachments(key,FragmentColorExportMask(pixel));
    ShaderCompileFeed feed;
    auto result=MetalPipelineManager::Instance().GetOrCreateRenderPipeline(key,vs,ps,false,feed.Hook());
    feed.Resume();
    return result;
}

// Admit only ordinary native read-only stage programs. The owner still
// resolves every descriptor, upload, conversion and last writer before
// recording. Mesh/patch/indirect and writable shaders take the serial child.
static bool CanPrepareRenderDraw(const ShaderStageRuntime& stage) {
    if(!stage || !stage.program->native_msl || stage.program->metal_tessellation ||
       stage.program->stage==ShaderType::Mesh || stage.program->has_address_writes)return false;
    const auto& info=stage.program->info;
    for(const auto& b:info.buffers)if(b.written)return false;
    for(const auto& i:info.images)if(i.written || i.resource_class!=ShaderRecompiler::IR::ImageResourceClass::Sampled)return false;
    for(const auto& b:stage.program->bindings.descriptors)
        if(b.kind==ShaderRecompiler::IR::DescriptorBindingKind::BdaPagetable)return false;
    return true;
}
static bool PrepareRenderEligible(const ShaderVertexInputInfo& vertex,const ShaderPixelInputInfo& pixel,
                                  bool pixel_active,Prospero::PrimitiveType prim,bool indirect) {
    if(!PreparedRender::Enabled() || indirect || Prospero::UsesTriangleFan(prim) ||
       PassTraceActive() || PassTimerEnabled() || KYTY_ENV("KYTY_ARGENC_GFX") ||
       KYTY_ENV("KYTY_VS_DBG") || KYTY_ENV("KYTY_BIND_TRACE"))return false;
    return CanPrepareRenderDraw(vertex.stage) && (!pixel_active || CanPrepareRenderDraw(pixel.stage));
}

void MetalRenderer::DrawIndex(uint64_t submit_id, const HW::Context& context, const HW::Shader& sh_ctx,
                              const HW::UserConfig& ucfg, PipelineCache& pipeline_cache,
                              Prospero::PrimitiveType prim_type,
                              uint32_t index_count, const void* index_addr, uint32_t instance_count,
                              uint32_t index_type_and_size, int32_t base_vertex,
                              uint32_t first_instance, bool use_draw_state_offsets) {
	DrawHostTimer host_timer;
	DrawPassTrace draw_pass_trace;
    s_profile_target_rt=0;
	const PendingIndirectDraw pending_index = TakePendingIndirectDraw();
	if (SkipMeshForDiagnostics(context)) {
		return;
	}
	s_trace_submit_id = submit_id;
	PassTraceNoteDrawState(context, static_cast<uint32_t>(prim_type), index_count);
	s_trace_instances = instance_count;
	s_trace_indirect_addr = pending_index.args_addr;
	s_trace_count_addr = pending_index.count_addr;
	s_trace_max_count = pending_index.max_count;
	s_trace_stride = pending_index.stride;
	AllocProbe alloc_probe(1);
	UpdateCacheReport();
	MslDrawStatSubmitted();
	if (KYTY_ENV("KYTY_TRACE_EARLY") && TraceWindow::Active()) { std::fprintf(stderr, "[Entry] DrawIndex\n"); }
	(void)submit_id;
	if (!m_active || (index_count == 0 && pending_index.args_addr == 0)) {
		if (KYTY_ENV("KYTY_TRACE_EARLY") && TraceWindow::Active()) {
			std::fprintf(stderr, "[Early] DrawIndex m_active=%d index_count=%u\n", m_active ? 1 : 0, index_count);
		}
		return;
	}
	// Only direct counts describe the actual draw. Indexed multi-draw enters
	// here with index_count=1 as a placeholder; its GPU arguments may draw many triangles.
	if (pending_index.args_addr == 0 && KYTY_ENV("KYTY_SKIP_EMPTY_DRAWS") != nullptr) {
		uint32_t need = 0;
		switch (prim_type) {
			case Prospero::PrimitiveType::kTriList:
			case Prospero::PrimitiveType::kTriStrip: need = 3; break;
			case Prospero::PrimitiveType::kLineList:
			case Prospero::PrimitiveType::kLineStrip: need = 2; break;
			default: break;
		}
		if (need != 0 && index_count < need) {
			static std::atomic<uint32_t> s_skipped {0};
			const uint32_t n = s_skipped.fetch_add(1) + 1;
			if (n <= 20 || n % 1000 == 0) {
				std::fprintf(stderr, "[SkipEmptyDraw] #%u prim=%u idx=%u inst=%u vs/ps hashes not resolved yet\n", n, static_cast<uint32_t>(prim_type), index_count, instance_count);
			}
			return;
		}
	}
	std::lock_guard lock(m_mutex);

	static std::atomic<uint64_t> s_draw_idx_count {0};
	uint64_t didx = s_draw_idx_count.fetch_add(1, std::memory_order_relaxed);
	if (didx < 10 || didx % 500 == 0) {
		const auto& rt0 = context.GetRenderTarget(0);
		std::fprintf(stderr, "[MetalRenderer] DrawIndex #%llu: prim=%u idx_count=%u rt0=0x%llx\n",
		             (unsigned long long)didx, (uint32_t)prim_type, index_count, (unsigned long long)rt0.base.addr);
	}

	EnsureActiveRenderPass(context,prim_type==Prospero::PrimitiveType::kPatch && index_count!=0);
	NoteDepthUse(context);
	// A DEPTH_CLEAR_ENABLE draw only clears depth (done by the pass that EnsureActiveRenderPass just started).
	if (context.GetRenderControl().depth_clear_enable && context.GetDepthRenderTarget().z_read_base_addr != 0) {
		return;
	}

	// 1. Shaders compilation and retrieval
	std::array<ShaderVertexInputInfo, 3> vertex_info {};
	ShaderPixelInputInfo pixel_info {};
	std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX> target_export_mapping {};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		const auto& rt = context.GetRenderTarget(slot);
		if (rt.base.addr != 0) {
			target_export_mapping[slot] = TextureGetRenderTargetFormat(
			    rt.info.format, rt.info.channel_type, rt.info.channel_order).export_mapping;
		}
	}
	const bool pixel_active = sh_ctx.GetPs().ps_regs.data_addr != 0;
    ShaderCompileFeed compile_feed;
	auto programs = pipeline_cache.GetGraphicsPrograms(
	    sh_ctx.GetVs(), sh_ctx.GetPs(), context.GetShaderRegisters(),
	    context, ucfg, target_export_mapping, pixel_active, vertex_info, pixel_info,compile_feed.Hook());
    compile_feed.Resume();

    if(prim_type==Prospero::PrimitiveType::kPatch) {
        PreparedRenderScope serial_patch(false);
        if(index_type_and_size>1u) EXIT("unsupported native patch index type\n");
        int64_t offset=base_vertex;
        if(use_draw_state_offsets) {
            const auto [v,i]=ResolveDrawOffsets(ucfg.GetIndexOffset(),vertex_info[0]);
            offset+=v;first_instance=i;
        }
        DrawNativeQuadPatches(context,vertex_info,pixel_info,pixel_active,index_count,instance_count,
            offset,first_instance,index_type_and_size==0?2u:4u,index_addr,pending_index.args_addr!=0);
        return;
    }
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	uint64_t vs_hash = vertex_info[0].stage.program ? vertex_info[0].stage.program->shader_hash : 0;
	uint64_t ps_hash = (pixel_active && pixel_info.stage.program) ? pixel_info.stage.program->shader_hash : 0;

	id<MTLFunction> vs_func = MetalShaderManager::Instance().GetFunction(vs_hash);
	id<MTLFunction> ps_func = ps_hash ? MetalShaderManager::Instance().GetFunction(ps_hash) : nil;

	{
		const auto& watch_rt = context.GetRenderTarget(0);
		if (watch_rt.base.addr == 0x8240b50000ull) {
			static std::atomic<uint32_t> s_rt_watch {0};
			if (s_rt_watch.fetch_add(1) < 12) {
				std::fprintf(stderr,
				             "[RTWatch] addr=0x8240b50000 vs=0x%016llx ps=0x%016llx "
				             "vs_msl=%d ps_msl=%d fmt=%u\n",
				             static_cast<unsigned long long>(vs_hash),
				             static_cast<unsigned long long>(ps_hash),
				             vertex_info[0].stage.program && vertex_info[0].stage.program->native_msl ? 1 : 0,
				             pixel_info.stage.program && pixel_info.stage.program->native_msl ? 1 : 0,
				             static_cast<uint32_t>(watch_rt.info.format));
			}
		}
	}

	// 2. Render Pipeline State
	if (s_diag_debug_ps && vs_func != nil && ps_hash != 0 && ps_func == nil) {
		ps_func = DiagRedPixelFunction();
	}
    const auto prepared_pipeline=PrepareNativeDrawPipeline(context,prim_type,vertex_info[0],pixel_info,vs_hash,ps_hash,vs_func,ps_func);
	PrepareGraphicsImages(vertex_info[0].stage);
	if (pixel_active) PrepareGraphicsImages(pixel_info.stage);
    if(pixel_active)ProbePackedLightLists(pixel_info.stage,context.GetRenderTarget(0).base.addr);
	TraceImageProducer(context, ps_hash, pixel_info);
	if (DumpRtBeforeDraw(context, ps_hash, pixel_info)) EnsureActiveRenderPass(context);
	if (pending_index.multi && !PrepareMultiDrawArguments(pending_index, vs_hash)) return;
	TraceDrawOp(vertex_info[0], context.GetRenderTarget(0).base.addr, vs_hash);
	const bool msl_draw_ok = vs_func != nil && (ps_hash == 0 || ps_func != nil);
	if (!msl_draw_ok) {
		MslNoteSkippedDraw(vs_hash, ps_hash);
		MslDrawStatDropped(vs_func == nil ? 0 : 1);
		return; // A previous draw's pipeline is not valid for these shaders.
	}
    if(!prepared_pipeline) {
        MslDrawStatDropped(2);
        return;
    }
    if(!mesh_active && !PassTraceActive())ProfileTargetDraw(context.GetRenderTarget(0).base.addr,ps_hash);
    PreparedRenderScope prepared_scope(PrepareRenderEligible(vertex_info[0],pixel_info,pixel_active,prim_type,pending_index.args_addr!=0||pending_index.multi));
    MetalDrawExecutor::Instance().SetRenderPipeline(prepared_pipeline);

	// 3. Depth Stencil State
	NoteStencilUse(context, vs_hash, ps_hash);
	const bool draw_has_stencil = GuestPassHasStencil(context);
	MetalStencilRefs stencil_refs {};
	auto depth_stencil = MetalPipelineManager::Instance().GetOrCreateDepthStencilState(
	    context.GetDepthControl(), context.GetStencilControl(), context.GetStencilMask(), draw_has_stencil,
	    context.GetRenderControl().stencil_clear_enable || context.GetDepthRenderTarget().depth_view.stencil_write_disable, &stencil_refs);
	MetalDrawExecutor::Instance().SetDepthStencil(depth_stencil);
	if (draw_has_stencil) MetalDrawExecutor::Instance().SetStencilReferences(stencil_refs.front, stencil_refs.back);

	// 4. Rasterizer & Viewport State
	MetalRasterizerState rasterizer = MetalPipelineManager::Instance().TranslateRasterizerState(
	    context.GetModeControl(), context.GetClipControl());
	ApplyGuestDepthBiasAndBlendColor(context, rasterizer);
	MetalDrawExecutor::Instance().SetRasterizerState(rasterizer);

	const auto& vp0 = context.GetScreenViewport().viewports[0];
	double x      = vp0.xoffset - vp0.xscale;
	double y      = vp0.yoffset - vp0.yscale;
	double width  = vp0.xscale * 2.0;
	double height = vp0.yscale * 2.0;
	double znear  = vp0.zoffset - (context.GetClipControl().dx_clip_space ? 0.0 : vp0.zscale);
	double zfar   = vp0.zscale + vp0.zoffset;
	MetalDrawExecutor::Instance().SetViewport(x, y, width, height, znear, zfar);

	const auto& sc = context.GetScreenViewport();
	uint32_t sc_x = sc.screen_scissor_left;
	uint32_t sc_y = sc.screen_scissor_top;
	uint32_t sc_w = sc.screen_scissor_right > sc.screen_scissor_left
	                    ? sc.screen_scissor_right - sc.screen_scissor_left : 0;
	uint32_t sc_h = sc.screen_scissor_bottom > sc.screen_scissor_top
	                    ? sc.screen_scissor_bottom - sc.screen_scissor_top : 0;
	MetalDrawExecutor::Instance().SetScissor(sc_x, sc_y, sc_w, sc_h);

	// 5. Index buffer and DrawIndexed
    static const char* index_control=KYTY_ENV("KYTY_METAL_STABLE_INDEX_CONTROL");
    static const bool index_configured=KYTY_ENV("KYTY_METAL_STABLE_INDEX")!=nullptr || index_control;
    static bool stable_index=index_configured && !index_control;
    static uint64_t stable_count=0,index_fallback=0,unused_index=0,index_snapshot_count=0,raw_index=0;
    if(index_configured && (didx%2048==0)){
        std::fprintf(stderr,"[IndexBacking] mode=%u draws=%llu stable=%llu fallback=%llu unused=%llu snapshot=%llu raw=%llu\n",
            unsigned(stable_index),(unsigned long long)didx,(unsigned long long)stable_count,
            (unsigned long long)index_fallback,(unsigned long long)unused_index,
            (unsigned long long)index_snapshot_count,(unsigned long long)raw_index);
        stable_count=index_fallback=unused_index=index_snapshot_count=raw_index=0;
        if(index_control)if(FILE* f=std::fopen(index_control,"r")){
            unsigned n=0;char extra=0;
            if(std::fscanf(f,"%u %c",&n,&extra)==1 && n<=1)stable_index=n!=0;
            std::fclose(f);
        }
    }
    const bool unused=stable_index && (mesh_active || (pending_index.multi && pending_index.indexed));
    if(unused)++unused_index;
	MetalBuffer index_buffer;
    MetalBufferAllocation stable_ib{};
	size_t index_bytes = size_t(index_count) * (index_type_and_size == 0 ? 2 : 4);
	// Small index lists written by the CPU into a recycled ring are copied at encode time (the GPU runs later and
	// would otherwise see indices written for a later draw: missing or garbage triangles).
	MetalBufferAllocation index_snapshot {};
	if (!unused && index_addr != nullptr && index_bytes > 0 && index_bytes <= 16384) {
		index_snapshot = MetalBufferManager::Instance().AllocateDynamic(index_bytes, 4);
		if (index_snapshot.IsValid() && index_snapshot.cpu_addr != nullptr) {
			std::memcpy(index_snapshot.cpu_addr, index_addr, index_bytes);
            if(index_configured)++index_snapshot_count;
		} else {
			index_snapshot = {};
		}
	}
	if (!unused && index_addr != nullptr && !index_snapshot.IsValid()) {
        if(stable_index && index_bytes>16384){
            stable_ib=MetalBufferManager::Instance().GetStableIndexBuffer(
                reinterpret_cast<uint64_t>(index_addr),index_bytes);
            if(stable_ib.IsValid())++stable_count;
            else ++index_fallback;
        }
        if(!stable_ib.IsValid()){
            index_buffer.WrapHostMemory(const_cast<void*>(index_addr), index_bytes, "IndexBuffer");
            if(index_configured)++raw_index;
        }
	}

	MTLIndexType idx_type = (index_type_and_size == 0) ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;

	// An indexed RECTLIST has three indices; the fourth corner is synthesised by the vertex wrapper. Draw it as two
	// triangles (i0,i1,i2,i1,i2,SENT) from a small dynamic index buffer.
	s_rect_indexed = false;
	s_draw_is_rect_list = false;
	s_draw_is_indirect_rect_list = false;
	MetalBufferAllocation rect_ib {};
	// KYTY_LOG_DRAWS_FLIP=<lo>,<hi>: every draw of those presented frames (render target, shaders, primitive, counts).
	if (const char* rng = KYTY_ENV("KYTY_LOG_DRAWS_FLIP")) {
		unsigned lo = 0, hi = 0;
		std::sscanf(rng, "%u,%u", &lo, &hi);
		const uint64_t fl = Libs::Graphics::TraceWindow::g_flip.load();
		if (fl >= lo && fl <= hi) {
			const uint64_t lvs = vertex_info[0].stage.program ? vertex_info[0].stage.program->shader_hash : 0;
			const uint64_t lps = (pixel_active && pixel_info.stage.program) ? pixel_info.stage.program->shader_hash : 0;
			const auto& drt = context.GetRenderTarget(0);
			std::fprintf(stderr, "[DrawF] flip=%llu rt0=0x%llx vs=%016llx ps=%016llx prim=%u idx=%u inst=%u cmask=0x%llx fc=%d dcc=%d dcc_addr=0x%llx clr=%08x:%08x fmt=%u z=%d\n",
			             (unsigned long long)fl, (unsigned long long)drt.base.addr, (unsigned long long)lvs, (unsigned long long)lps,
			             (uint32_t)prim_type, (uint32_t)index_count, (uint32_t)instance_count, (unsigned long long)drt.cmask.addr,
			             drt.info.cmask_fast_clear_enable ? 1 : 0, drt.info.dcc_compression_enable ? 1 : 0,
			             (unsigned long long)drt.dcc_addr.addr, drt.clear_word0.word0, drt.clear_word1.word1,
			             (unsigned)drt.info.format, context.GetDepthControl().z_enable ? 1 : 0);
		}
	}
	if (KYTY_ENV("KYTY_LOG_DRAWS") != nullptr) {
		static std::atomic<uint32_t> s_idx_label {0};
		if (s_idx_label.fetch_add(1) < 4000) {
			const uint64_t lvs = vertex_info[0].stage.program ? vertex_info[0].stage.program->shader_hash : 0;
			const uint64_t lps = (pixel_active && pixel_info.stage.program) ? pixel_info.stage.program->shader_hash : 0;
			std::fprintf(stderr, "[IdxLabel] rt0=0x%llx vs=0x%016llx ps=0x%016llx prim=%u idx=%u inst=%u\n",
			             (unsigned long long)context.GetRenderTarget(0).base.addr, (unsigned long long)lvs,
			             (unsigned long long)lps, (uint32_t)prim_type, (uint32_t)index_count, (uint32_t)instance_count);
		}
	}
	if (Prospero::IsRectList(prim_type) && index_count == 3 && index_addr != nullptr && !(pending_index.multi && pending_index.indexed)) {
		uint32_t ids[3];
		for (int k = 0; k < 3; ++k) {
			ids[k] = index_type_and_size == 0 ? static_cast<const uint16_t*>(index_addr)[k]
			                                  : static_cast<const uint32_t*>(index_addr)[k];
		}
		rect_ib = MetalBufferManager::Instance().AllocateDynamic(6 * sizeof(uint32_t), 4);
		if (rect_ib.IsValid() && rect_ib.cpu_addr != nullptr) {
			uint32_t* dst = static_cast<uint32_t*>(rect_ib.cpu_addr);
			dst[0] = ids[0]; dst[1] = ids[1]; dst[2] = ids[2];
			dst[3] = ids[1]; dst[4] = ids[2]; dst[5] = 0x00FFFFFFu;
			s_rect_idx[0] = ids[0]; s_rect_idx[1] = ids[1]; s_rect_idx[2] = ids[2];
			s_rect_indexed = true;
		}
	}
	{
		char fault_label[512];
		std::snprintf(fault_label, sizeof(fault_label), "draw_idx #%llu rt0=0x%llx vs=0x%016llx ps=0x%016llx prim=%u idx=%u inst=%u fi=%u bv=%d tmask=0x%x smask=0x%x blend=%d/%d/%d gfmt=%u mtl=%u",
		              (unsigned long long)didx, (unsigned long long)context.GetRenderTarget(0).base.addr,
		              (unsigned long long)vs_hash, (unsigned long long)ps_hash, (uint32_t)prim_type, index_count, instance_count, first_instance, base_vertex,
		              context.GetRenderTargetMask() & 0xFu, context.GetShaderRegisters().m_cbShaderMask & 0xFu,
		              context.GetBlendControl(0).enable ? 1 : 0, static_cast<int>(context.GetBlendControl(0).color_srcblend),
		              static_cast<int>(context.GetBlendControl(0).color_destblend),
		              (unsigned)context.GetRenderTarget(0).info.format,
		              (unsigned)MetalFormatFromRenderTarget(context.GetRenderTarget(0).info.format, context.GetRenderTarget(0).info.channel_type, context.GetRenderTarget(0).info.channel_order));
		if (pending_index.multi) {
			const size_t used = std::strlen(fault_label);
			std::snprintf(fault_label + used, sizeof(fault_label) - used,
			              " mdi=1 args=0x%llx max=%u stride=%u count=0x%llx ib=0x%llx bytes=%llu",
			              (unsigned long long)pending_index.args_addr, pending_index.max_count, pending_index.stride,
			              (unsigned long long)pending_index.count_addr, (unsigned long long)pending_index.index_base,
			              (unsigned long long)pending_index.index_bytes);
		}
		KytyFaultOpSet(fault_label);
		if (KYTY_ENV("KYTY_LOG_DRAWS") != nullptr) {
			static std::atomic<uint32_t> s_draw_idx_log {0};
			if (s_draw_idx_log.fetch_add(1) < (KYTY_ENV("KYTY_LOG_DRAWS_N") ? static_cast<uint32_t>(std::atoi(KYTY_ENV("KYTY_LOG_DRAWS_N"))) : 400u)) std::fprintf(stderr, "[DrawIndexLabel] %s\n", fault_label);
		}
	}

	if (mesh_active) {
		if (pending_index.args_addr != 0 || index_addr == nullptr || vertex_info[0].mesh.fast_launch) {
			EXIT("Metal mesh draw: unsupported indexed draw arguments\n");
		}
		const auto element_size = index_type_and_size == 0 ? 2u : 4u;
		DrawMesh(vertex_info[0], pixel_info, pixel_active, index_count, instance_count,
		         static_cast<uint32_t>(base_vertex), first_instance, element_size,
		         reinterpret_cast<uintptr_t>(index_addr));
	} else {
	BindMetalShaderResources(vertex_info[0], pixel_info, pixel_active);
	if (s_rect_indexed) {
		MetalDrawExecutor::Instance().UseResource(rect_ib.buffer, MTLResourceUsageRead);
		MetalDrawExecutor::Instance().DrawIndexed(prim_type, 6, rect_ib.buffer, rect_ib.offset, MTLIndexTypeUInt32,
		                                          instance_count > 0 ? instance_count : 1, base_vertex, first_instance);
	} else if (pending_index.multi && pending_index.indexed) {
		// Indexed multi-draw: one indexed indirect draw per entry from the scratch copy; the index buffer is at
		// index_base and each entry's start index comes from its arguments.
		auto ibuf = MetalBufferManager::Instance().GetBufferForGuestRange(pending_index.index_base, pending_index.index_bytes);
		const MTLIndexType itype = pending_index.index_type == 1u ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
		uint64_t         args_base = 0;
		id<MTLBuffer>    args_buf  = MultiDrawArguments(pending_index, args_base);
		if (args_buf != nil && ibuf.buffer != nil) {
			MetalDrawExecutor::Instance().UseResource(args_buf, MTLResourceUsageRead);
			MetalDrawExecutor::Instance().UseResource(ibuf.buffer, MTLResourceUsageRead);
			for (uint32_t k2 = 0; k2 < pending_index.max_count; ++k2) {
				MslDrawStatExecuted();
				MetalDrawExecutor::Instance().DrawIndexedIndirect(prim_type, itype, ibuf.buffer, ibuf.offset,
				                                                  args_buf,
				                                                  args_base + static_cast<uint64_t>(k2) * MultiDrawArgumentsStride(pending_index),
				                                                  k2 + 1 == pending_index.max_count);
			}
		}
	} else if (index_snapshot.IsValid()) {
		MetalDrawExecutor::Instance().UseResource(index_snapshot.buffer, MTLResourceUsageRead);
		MetalDrawExecutor::Instance().DrawIndexed(
		    prim_type, index_count, index_snapshot.buffer, index_snapshot.offset, idx_type,
		    instance_count > 0 ? instance_count : 1, base_vertex, first_instance);
	} else {
		MetalDrawExecutor::Instance().DrawIndexed(
		    prim_type, index_count,
            stable_ib.IsValid()?stable_ib.buffer:index_buffer.GetHandle(),
            stable_ib.IsValid()?stable_ib.offset:index_buffer.GetOffset(), idx_type,
		    instance_count > 0 ? instance_count : 1, base_vertex, first_instance);
	}
	}
	{
		static std::mutex                            s_exec_mutex;
		static std::unordered_map<uint64_t, uint64_t> s_exec_counts;
		static std::atomic<uint64_t>                  s_exec_total {0};
		const uint64_t total = s_exec_total.fetch_add(1) + 1;
		const uint64_t addr  = context.GetRenderTarget(0).base.addr;
		RecordDrawForRT(addr);
		{
			std::lock_guard<std::mutex> lock(s_exec_mutex);
			++s_exec_counts[addr];
		}
		if (total % 5000 == 0) {
			std::lock_guard<std::mutex> lock(s_exec_mutex);
			std::fprintf(stderr, "[Exec] total=%llu", (unsigned long long)total);
			for (const auto& [a, c]: s_exec_counts) {
				std::fprintf(stderr, " 0x%llx:%llu", (unsigned long long)a,
				             (unsigned long long)c);
			}
			std::fprintf(stderr, "\n");
		}
	}
}

void MetalRenderer::DrawAuto(uint64_t submit_id, const HW::Context& context, const HW::Shader& sh_ctx,
                             const HW::UserConfig& ucfg, PipelineCache& pipeline_cache,
                             Prospero::PrimitiveType prim_type,
                             uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                             uint32_t first_instance, bool use_draw_state_offsets) {
	DrawHostTimer host_timer;
	AllocProbe alloc_probe(1);
	DrawPassTrace draw_pass_trace;
    s_profile_target_rt=0;
	s_trace_submit_id = submit_id;
	PassTraceNoteDrawState(context, static_cast<uint32_t>(prim_type), vertex_count);
	MslDrawStatSubmitted();
	// CB_COLOR_CONTROL.MODE 2 (eliminate fast clear), 5 (FMASK decompress) and 6 (DCC decompress) run colour-buffer
	// metadata passes: the pixel shader is only a vehicle, and its export must not be applied as a draw (the Vulkan
	// path skips these too, ConsumeMetadataColorOperation). The splash overlay (RG-zero export) is one of them.
	{
		const uint8_t cb_mode = context.GetColorControl().mode;
		if (cb_mode == 2u || cb_mode == 5u || cb_mode == 6u) {
			static std::atomic<uint32_t> s_meta_skip {0};
			if (s_meta_skip.fetch_add(1) < 4) {
				std::fprintf(stderr, "[DrawAuto] skip colour-buffer metadata pass (CB_COLOR_CONTROL.MODE=%u)\n", cb_mode);
			}
			return;
		}
	}
	const PendingIndirectDraw pending_indirect = TakePendingIndirectDraw();
	if (SkipMeshForDiagnostics(context)) {
		return;
	}
	const uint64_t indirect_args_addr = pending_indirect.args_addr;
	s_trace_indirect_addr = indirect_args_addr;
	s_trace_instances = instance_count;
	s_trace_count_addr = pending_indirect.count_addr;
	s_trace_max_count = pending_indirect.max_count;
	s_trace_stride = pending_indirect.stride;
	if (KYTY_ENV("KYTY_TRACE_EARLY") && TraceWindow::Active()) { std::fprintf(stderr, "[Entry] DrawAuto prim=%u vtx=%u rt0=0x%llx\n", (unsigned)prim_type, vertex_count, (unsigned long long)context.GetRenderTarget(0).base.addr); }
	(void)submit_id;
	if (!m_active || (vertex_count == 0 && indirect_args_addr == 0)) {
		if (KYTY_ENV("KYTY_TRACE_EARLY") && TraceWindow::Active()) {
			std::fprintf(stderr, "[Early] DrawAuto m_active=%d vertex_count=%u\n", m_active ? 1 : 0, vertex_count);
		}
		return;
	}
	std::lock_guard lock(m_mutex);

	static std::atomic<uint64_t> s_draw_auto_count {0};
	uint64_t dauto = s_draw_auto_count.fetch_add(1, std::memory_order_relaxed);
	if (dauto < 10 || dauto % 500 == 0) {
		const auto& rt0 = context.GetRenderTarget(0);
		std::fprintf(stderr, "[MetalRenderer] DrawAuto #%llu: prim=%u vtx_count=%u rt0=0x%llx\n",
		             (unsigned long long)dauto, (uint32_t)prim_type, vertex_count, (unsigned long long)rt0.base.addr);
	}
	{
		char fault_label[96];
		std::snprintf(fault_label, sizeof(fault_label), "draw #%llu rt0=0x%llx", (unsigned long long)dauto,
		              (unsigned long long)context.GetRenderTarget(0).base.addr);
		KytyFaultOpSet(fault_label);
	}

	EnsureActiveRenderPass(context,prim_type==Prospero::PrimitiveType::kPatch && vertex_count!=0);
	NoteDepthUse(context);
	// A DEPTH_CLEAR_ENABLE draw only clears depth (done by the pass that EnsureActiveRenderPass just started).
	if (context.GetRenderControl().depth_clear_enable && context.GetDepthRenderTarget().z_read_base_addr != 0) {
		return;
	}

	std::array<ShaderVertexInputInfo, 3> vertex_info {};
	ShaderPixelInputInfo pixel_info {};
	std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX> target_export_mapping {};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		const auto& rt = context.GetRenderTarget(slot);
		if (rt.base.addr != 0) {
			target_export_mapping[slot] = TextureGetRenderTargetFormat(
			    rt.info.format, rt.info.channel_type, rt.info.channel_order).export_mapping;
		}
	}
	const bool pixel_active = sh_ctx.GetPs().ps_regs.data_addr != 0;
    ShaderCompileFeed compile_feed;
	auto programs = pipeline_cache.GetGraphicsPrograms(
	    sh_ctx.GetVs(), sh_ctx.GetPs(), context.GetShaderRegisters(),
	    context, ucfg, target_export_mapping, pixel_active, vertex_info, pixel_info,compile_feed.Hook());
    compile_feed.Resume();

    if(prim_type==Prospero::PrimitiveType::kPatch) {
        PreparedRenderScope serial_patch(false);
        int64_t offset=first_vertex;
        if(use_draw_state_offsets) {
            const auto [v,i]=ResolveDrawOffsets(ucfg.GetIndexOffset(),vertex_info[0]);
            offset+=v;first_instance=i;
        }
        DrawNativeQuadPatches(context,vertex_info,pixel_info,pixel_active,vertex_count,instance_count,
            offset,first_instance,0,nullptr,indirect_args_addr!=0);
        return;
    }
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	uint64_t vs_hash = vertex_info[0].stage.program ? vertex_info[0].stage.program->shader_hash : 0;
	uint64_t ps_hash = (pixel_active && pixel_info.stage.program) ? pixel_info.stage.program->shader_hash : 0;

	if (const char* range = KYTY_ENV("KYTY_LOG_DRAWS_FLIP")) {
		unsigned first = 0, last = 0;
		const auto flip = TraceWindow::g_flip.load();
		if (std::sscanf(range, "%u,%u", &first, &last) == 2 && flip >= first && flip <= last) {
			const auto& target = context.GetRenderTarget(0);
			std::fprintf(stderr, "[AutoF] flip=%llu rt0=0x%llx vs=%016llx ps=%016llx prim=%u count=%u mesh=%d fmt=%u",
			             (unsigned long long)flip, (unsigned long long)target.base.addr, (unsigned long long)vs_hash,
			             (unsigned long long)ps_hash, (unsigned)prim_type, vertex_count, mesh_active ? 1 : 0,
			             (unsigned)target.info.format);
			if (pixel_info.stage.resources) {
				for (const auto& image: pixel_info.stage.resources->images) {
					ShaderTextureResource desc {};
					std::copy_n(image.dwords.begin(), 8, desc.fields);
					std::fprintf(stderr, " R@%llx(%ux%u:%u)", (unsigned long long)desc.Base40(),
					             desc.Width5() + 1u, desc.Height5() + 1u, (unsigned)desc.Format());
				}
			}
			std::fputc('\n', stderr);
		}
	}

	id<MTLFunction> vs_func = MetalShaderManager::Instance().GetFunction(vs_hash);
	id<MTLFunction> ps_func = ps_hash ? MetalShaderManager::Instance().GetFunction(ps_hash) : nil;

	{
		const auto& watch_rt = context.GetRenderTarget(0);
		if (watch_rt.base.addr == 0x8240b50000ull) {
			static std::atomic<uint32_t> s_rt_watch {0};
			if (s_rt_watch.fetch_add(1) < 12) {
				std::fprintf(stderr,
				             "[RTWatch] addr=0x8240b50000 vs=0x%016llx ps=0x%016llx "
				             "vs_msl=%d ps_msl=%d fmt=%u\n",
				             static_cast<unsigned long long>(vs_hash),
				             static_cast<unsigned long long>(ps_hash),
				             vertex_info[0].stage.program && vertex_info[0].stage.program->native_msl ? 1 : 0,
				             pixel_info.stage.program && pixel_info.stage.program->native_msl ? 1 : 0,
				             static_cast<uint32_t>(watch_rt.info.format));
			}
		}
	}

	if (s_diag_debug_ps && vs_func != nil && ps_hash != 0 && ps_func == nil) {
		ps_func = DiagRedPixelFunction();
	}
    const auto prepared_pipeline=PrepareNativeDrawPipeline(context,prim_type,vertex_info[0],pixel_info,vs_hash,ps_hash,vs_func,ps_func);
	PrepareGraphicsImages(vertex_info[0].stage);
	if (pixel_active) PrepareGraphicsImages(pixel_info.stage);
    if(pixel_active)ProbePackedLightLists(pixel_info.stage,context.GetRenderTarget(0).base.addr);
	TraceImageProducer(context, ps_hash, pixel_info);
	if (DumpRtBeforeDraw(context, ps_hash, pixel_info)) EnsureActiveRenderPass(context);
	if (pending_indirect.multi && MultiDrawHasPreparedArguments(pending_indirect) &&
	    !PrepareMultiDrawArguments(pending_indirect, vs_hash)) return;
	TraceDrawOp(vertex_info[0], context.GetRenderTarget(0).base.addr, vs_hash);
	const bool msl_draw_ok = vs_func != nil && (ps_hash == 0 || ps_func != nil);
	if (!msl_draw_ok) {
		MslNoteSkippedDraw(vs_hash, ps_hash);
		MslDrawStatDropped(vs_func == nil ? 0 : 1);
		return; // A previous draw's pipeline is not valid for these shaders.
	}
	// Resolve GPU arguments before setting any render state: RECTLIST conversion
	// uses a compute encoder and therefore ends/reopens the current render pass.
	id<MTLBuffer> draw_args = nil;
	uint64_t draw_args_base = 0;
	uint32_t draw_args_stride = pending_indirect.multi ? MultiDrawArgumentsStride(pending_indirect) : 16u;
	const uint32_t draw_args_count = pending_indirect.multi ? pending_indirect.max_count : 1u;
	const bool indirect_rect = indirect_args_addr != 0 && Prospero::IsRectList(prim_type);
	if (pending_indirect.multi) {
		draw_args = MultiDrawArguments(pending_indirect, draw_args_base);
	} else if (indirect_args_addr != 0) {
		const auto alloc = MetalBufferManager::Instance().GetBufferForGuestRange(indirect_args_addr, 16);
		draw_args = alloc.buffer;
		draw_args_base = alloc.offset;
	}
	if (indirect_rect && draw_args) {
		static MetalRectListIndirect rect_arguments;
		MetalDrawExecutor::Instance().EndRenderPass();
		draw_args = rect_arguments.Encode(MetalContext::Instance().GetCurrentCommandBuffer(), draw_args,
		                                 draw_args_base, draw_args_count, draw_args_stride);
		draw_args_base = 0;
		draw_args_stride = MetalRectListIndirect::RecordBytes;
		if (s_last_pass_valid) {
			auto reopen = s_last_pass_desc;
			for (uint32_t i = 0; i < reopen.color_attachment_count; ++i) reopen.color_attachments[i].load_action = MTLLoadActionLoad;
			if (reopen.has_depth) reopen.depth_attachment.load_action = MTLLoadActionLoad;
			if (reopen.has_stencil) reopen.stencil_attachment.load_action = MTLLoadActionLoad;
			MetalDrawExecutor::Instance().BeginRenderPass(reopen);
		}
		if (!draw_args) { MslDrawStatDropped(2); return; }
	}
    if(!prepared_pipeline) {
        MslDrawStatDropped(2);
        return;
    }
    if(!mesh_active && !PassTraceActive())ProfileTargetDraw(context.GetRenderTarget(0).base.addr,ps_hash);
    PreparedRenderScope prepared_scope(PrepareRenderEligible(vertex_info[0],pixel_info,pixel_active,prim_type,indirect_args_addr!=0||pending_indirect.multi));
    MetalDrawExecutor::Instance().SetRenderPipeline(prepared_pipeline);

	NoteStencilUse(context, vs_hash, ps_hash);
	const bool draw_has_stencil = GuestPassHasStencil(context);
	MetalStencilRefs stencil_refs {};
	auto depth_stencil = MetalPipelineManager::Instance().GetOrCreateDepthStencilState(
	    context.GetDepthControl(), context.GetStencilControl(), context.GetStencilMask(), draw_has_stencil,
	    context.GetRenderControl().stencil_clear_enable || context.GetDepthRenderTarget().depth_view.stencil_write_disable, &stencil_refs);
	MetalDrawExecutor::Instance().SetDepthStencil(depth_stencil);
	if (draw_has_stencil) MetalDrawExecutor::Instance().SetStencilReferences(stencil_refs.front, stencil_refs.back);

	MetalRasterizerState rasterizer = MetalPipelineManager::Instance().TranslateRasterizerState(
	    context.GetModeControl(), context.GetClipControl());
	ApplyGuestDepthBiasAndBlendColor(context, rasterizer);
	MetalDrawExecutor::Instance().SetRasterizerState(rasterizer);

	const auto& vp0 = context.GetScreenViewport().viewports[0];
	double x      = vp0.xoffset - vp0.xscale;
	double y      = vp0.yoffset - vp0.yscale;
	double width  = vp0.xscale * 2.0;
	double height = vp0.yscale * 2.0;
	double znear  = vp0.zoffset - (context.GetClipControl().dx_clip_space ? 0.0 : vp0.zscale);
	double zfar   = vp0.zscale + vp0.zoffset;
	if (KYTY_ENV("KYTY_TRACE_ZRANGE") != nullptr) { std::fprintf(stderr, "[ZRange] znear=%g zfar=%g zscale=%g zoffset=%g dx=%d\n", znear, zfar, vp0.zscale, vp0.zoffset, context.GetClipControl().dx_clip_space ? 1 : 0); }
	MetalDrawExecutor::Instance().SetViewport(x, y, width, height, znear, zfar);


	const auto& sc = context.GetScreenViewport();
	uint32_t sc_x = sc.screen_scissor_left;
	uint32_t sc_y = sc.screen_scissor_top;
	uint32_t sc_w = sc.screen_scissor_right > sc.screen_scissor_left
	                    ? sc.screen_scissor_right - sc.screen_scissor_left : 0;
	uint32_t sc_h = sc.screen_scissor_bottom > sc.screen_scissor_top
	                    ? sc.screen_scissor_bottom - sc.screen_scissor_top : 0;
	MetalDrawExecutor::Instance().SetScissor(sc_x, sc_y, sc_w, sc_h);
	{
		static std::atomic<uint32_t> s_vp_log2 {0};
		if (s_vp_log2.fetch_add(1) < 10) {
			std::fprintf(stderr,
			             "[DrawIndex] viewport x=%.1f y=%.1f w=%.1f h=%.1f scissor=%u,%u %ux%u\n",
			             x, y, width, height, sc_x, sc_y, sc_w, sc_h);
		}
	}

	s_rect_indexed = false;
	s_draw_is_indirect_rect_list = indirect_rect;
	s_draw_is_rect_list = !indirect_rect && Prospero::IsRectList(prim_type) && vertex_count == 3;
	if (KYTY_ENV("KYTY_LOG_PRIMS") != nullptr) {
		static std::mutex s_prim_mutex;
		static std::map<std::pair<uint32_t, uint32_t>, uint64_t> s_prim_hist;
		static std::atomic<uint64_t> s_prim_n {0};
		std::lock_guard<std::mutex> lock(s_prim_mutex);
		++s_prim_hist[{static_cast<uint32_t>(prim_type), vertex_count}];
		if (s_prim_n.fetch_add(1) % 3000 == 2999) {
			std::fprintf(stderr, "[PrimHist]");
			for (const auto& [k, v]: s_prim_hist) std::fprintf(stderr, " prim%u/vtx%u=%llu", k.first, k.second, (unsigned long long)v);
			std::fprintf(stderr, "\n");
		}
	}

	if (!mesh_active) BindMetalShaderResources(vertex_info[0], pixel_info, pixel_active);
	{
		char fault_label[288];
		std::snprintf(fault_label, sizeof(fault_label), "draw #%llu rt0=0x%llx vs=0x%016llx ps=0x%016llx prim=%u vtx=%u inst=%u tmask=0x%x smask=0x%x blend=%d/%d/%d gfmt=%u mtl=%u",
		              (unsigned long long)dauto, (unsigned long long)context.GetRenderTarget(0).base.addr,
		              (unsigned long long)vs_hash, (unsigned long long)ps_hash, (uint32_t)prim_type, vertex_count, instance_count,
		              context.GetRenderTargetMask() & 0xFu, context.GetShaderRegisters().m_cbShaderMask & 0xFu,
		              context.GetBlendControl(0).enable ? 1 : 0, static_cast<int>(context.GetBlendControl(0).color_srcblend),
		              static_cast<int>(context.GetBlendControl(0).color_destblend),
		              (unsigned)context.GetRenderTarget(0).info.format,
		              (unsigned)MetalFormatFromRenderTarget(context.GetRenderTarget(0).info.format, context.GetRenderTarget(0).info.channel_type, context.GetRenderTarget(0).info.channel_order));
		KytyFaultOpSet(fault_label);
		if (KYTY_ENV("KYTY_LOG_DRAWS") != nullptr) {
			static std::atomic<uint32_t> s_draw_label_log {0};
			if (s_draw_label_log.fetch_add(1) < (KYTY_ENV("KYTY_LOG_DRAWS_N") ? static_cast<uint32_t>(std::atoi(KYTY_ENV("KYTY_LOG_DRAWS_N"))) : 400u)) std::fprintf(stderr, "[DrawLabel] %s\n", fault_label);
		}
	}

	MslDrawStatExecuted();
	if (mesh_active) {
		if (indirect_args_addr != 0) {
			EXIT("Metal mesh draw: indirect draw arguments are unsupported\n");
		}
		if (use_draw_state_offsets) {
			const auto [vertex_offset, instance_offset] = ResolveDrawOffsets(ucfg.GetIndexOffset(), vertex_info[0]);
			first_vertex += static_cast<uint32_t>(vertex_offset);
			first_instance = instance_offset;
		}
		DrawMesh(vertex_info[0], pixel_info, pixel_active, vertex_count, std::max(instance_count, 1u),
		         first_vertex, first_instance, 0, 0);
	} else if (indirect_args_addr != 0) {
		if (draw_args != nil) {
			MetalDrawExecutor::Instance().UseResource(draw_args, MTLResourceUsageRead);
			for (uint32_t k = 0; k < draw_args_count; ++k) {
				const uint64_t offset = draw_args_base + static_cast<uint64_t>(k) * draw_args_stride;
				if (indirect_rect) MetalDrawExecutor::Instance().SetVertexBuffer(draw_args,
				    offset + MetalRectListIndirect::OriginalArgumentsOffset, 26);
				MetalDrawExecutor::Instance().DrawIndirect(prim_type, draw_args, offset, k + 1 == draw_args_count);
			}
		}
	} else {
	MetalDrawExecutor::Instance().Draw(
	    prim_type, vertex_count,
	    instance_count > 0 ? instance_count : 1, first_vertex, first_instance);
	}
	{
		const auto& rtc = context.GetRenderTarget(0);
		if (rtc.base.addr != 0 && rtc.cmask.addr != 0 && rtc.info.cmask_fast_clear_enable &&
		    !rtc.info.dcc_compression_enable) {
			size_t cmask_bytes = 24576;
			if (void* tex_ptr = MetalRenderer::Instance().GetRenderTextureForAddress(rtc.base.addr)) {
				id<MTLTexture> t = (__bridge id<MTLTexture>)tex_ptr;
				const size_t tiles = ((static_cast<size_t>(t.width) + 7) / 8) * ((static_cast<size_t>(t.height) + 7) / 8);
				// The tile swizzle spreads the metadata over more than tiles/2 bytes (the next buffer starts 24 KiB after it).
				cmask_bytes = std::min<size_t>(std::max<size_t>(((tiles / 2 + 255) / 256) * 256, 24576), 65536);
			}
			static std::atomic<uint32_t> s_cmask_log {0};
			if (s_cmask_log.fetch_add(1) < 4) {
				std::fprintf(stderr, "[Cmask] mark touched rt=0x%llx cmask=0x%llx bytes=%zu\n",
				             (unsigned long long)rtc.base.addr, (unsigned long long)rtc.cmask.addr, cmask_bytes);
			}
			if (KYTY_ENV("KYTY_LOG_CMASK") != nullptr) {
				uint32_t lw = 0, lh = 0;
				if (void* tp = MetalRenderer::Instance().GetRenderTextureForAddress(rtc.base.addr)) {
					id<MTLTexture> lt = (__bridge id<MTLTexture>)tp;
					lw = static_cast<uint32_t>(lt.width);
					lh = static_cast<uint32_t>(lt.height);
				}
				LogCmaskFill(rtc.cmask.addr, cmask_bytes, rtc.base.addr, lw, lh);
			}
			MarkCmaskTouched(rtc.cmask.addr, cmask_bytes);
		}
	}
	if (KYTY_ENV("KYTY_RT_AFTER") != nullptr && ps_hash == std::strtoull(KYTY_ENV("KYTY_RT_AFTER"), nullptr, 0) &&
	    Libs::Graphics::TraceWindow::Active()) {
		static uint64_t s_rt_after_seen = 0;
		static const uint64_t s_rt_after_n = [] {
			const char* v = KYTY_ENV("KYTY_RT_AFTER_N");
			return v != nullptr ? std::strtoull(v, nullptr, 10) : 20000ull;
		}();
		static bool s_rt_after_done = false;
		if (!s_rt_after_done && ++s_rt_after_seen >= s_rt_after_n) {
			s_rt_after_done = true;
			MetalRenderer::Instance().Flush();
			void* rt = MetalRenderer::Instance().GetRenderTextureForAddress(context.GetRenderTarget(0).base.addr);
			const auto& rtinfo = context.GetRenderTarget(0);
			const auto mtlfmt = MetalFormatFromRenderTarget(rtinfo.info.format, rtinfo.info.channel_type, rtinfo.info.channel_order);
			std::fprintf(stderr, "[RtAfter] rt0 fmt=%u channel_type=%u order=%u mtl=%u\n", (unsigned)rtinfo.info.format,
			             (unsigned)rtinfo.info.channel_type, (unsigned)rtinfo.info.channel_order, (unsigned)mtlfmt);
			void* rt_exact = MetalRenderer::Instance().GetRenderTextureForAddressFormat(rtinfo.base.addr, (uint32_t)mtlfmt);
			std::fprintf(stderr, "[RtAfter] exact tex=%p rt=%p\n", rt_exact, rt);
			if (rt_exact != nullptr) MetalPresenter::Instance().DumpTextureToPpm(rt_exact, "/tmp/rt_after_exact.ppm");
			const auto& dc = context.GetDepthControl();
			if (s_vsdbg_buf != nil) {
				// Vertex-stage probe rows for this draw: vertex_id, instance_id, position xyzw (float bits).
				MetalContext::Instance().CommitCommandBuffer(true);
				const uint32_t* vd = static_cast<const uint32_t*>([s_vsdbg_buf contents]);
				for (uint32_t r = 0; r < 8; ++r) {
					const uint32_t* row = vd + r * 8;
					if (row[0] == 0 && row[1] == 0 && row[2] == 0 && r != 0) continue;
					std::fprintf(stderr, "[VsRow] id=%u inst=%u pos=(%g, %g, %g, %g) raw=%08x %08x %08x %08x\n",
					             row[0], row[1], *reinterpret_cast<const float*>(&row[2]), *reinterpret_cast<const float*>(&row[3]),
					             *reinterpret_cast<const float*>(&row[4]), *reinterpret_cast<const float*>(&row[5]),
					             row[2], row[3], row[4], row[5]);
				}
			}
			std::fprintf(stderr, "[RtAfter] prim=%u vtx=%u\n", (unsigned)prim_type, vertex_count);
			std::fprintf(stderr, "[RtAfter] rt0=0x%llx tex=%p z_en=%d z_wr=%d zfunc=%u st_en=%d stfunc=%u\n",
			             (unsigned long long)context.GetRenderTarget(0).base.addr, rt, dc.z_enable ? 1 : 0,
			             dc.z_write_enable ? 1 : 0, (unsigned)dc.zfunc, dc.stencil_enable ? 1 : 0,
			             (unsigned)dc.stencilfunc);
			{
				const auto& scr = context.GetScreenViewport();
				const auto& bcf = context.GetBlendControl(0);
				std::fprintf(stderr, "[RtAfter] blend_src=%d blend_dst=%d comb=%d alpha_src=%d alpha_dst=%d alpha_comb=%d\n",
				             (int)bcf.color_srcblend, (int)bcf.color_destblend, (int)bcf.color_comb_fcn,
				             (int)bcf.alpha_srcblend, (int)bcf.alpha_destblend, (int)bcf.alpha_comb_fcn);
				std::fprintf(stderr, "[RtAfter] mask=0x%x blend=%d scissor=[%u,%u,%u,%u]\n",
				             context.GetRenderTargetMask(), context.GetBlendControl(0).enable ? 1 : 0,
				             scr.screen_scissor_left, scr.screen_scissor_top, scr.screen_scissor_right,
				             scr.screen_scissor_bottom);
			}
			if (rt != nullptr) MetalPresenter::Instance().DumpTextureToPpm(rt, "/tmp/rt_after_draw.ppm");
		}
	}
	{
		static std::mutex                            s_exec_mutex;
		static std::unordered_map<uint64_t, uint64_t> s_exec_counts;
		static std::atomic<uint64_t>                  s_exec_total {0};
		const uint64_t total = s_exec_total.fetch_add(1) + 1;
		const uint64_t addr  = context.GetRenderTarget(0).base.addr;
		RecordDrawForRT(addr);
		{
			std::lock_guard<std::mutex> lock(s_exec_mutex);
			++s_exec_counts[addr];
		}
		if (total % 5000 == 0) {
			std::lock_guard<std::mutex> lock(s_exec_mutex);
			std::fprintf(stderr, "[Exec] total=%llu", (unsigned long long)total);
			for (const auto& [a, c]: s_exec_counts) {
				std::fprintf(stderr, " 0x%llx:%llu", (unsigned long long)a,
				             (unsigned long long)c);
			}
			std::fprintf(stderr, "\n");
		}
	}
}

void MetalRenderer::DispatchDirect(uint64_t submit_id, const HW::Context& context, const HW::Shader& sh_ctx,
                                   PipelineCache& pipeline_cache, uint32_t thread_group_x,
                                   uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode) {
	DispatchCompute(submit_id, context, sh_ctx, pipeline_cache, thread_group_x, thread_group_y, thread_group_z, mode, 0);
}

// Each entry refers to the actual argument-buffer image view, not a new
// lookup of the guest address after the dispatch.
struct AtmosWriterBinding {
    uint32_t slot=0;
    uint64_t address=0;
    ShaderTextureResource descriptor{};
    id<MTLTexture> image=nil;
    bool storage=false,written=false;
    const char* via="direct";
};

// Actual descriptor route, including constant resources and fallback slots,
// and a GPU sample of the cube immediately after the exact producer.
static void TraceSkyWriter(const ShaderStageRuntime& stage,const std::vector<AtmosWriterBinding>& bindings,
    uint32_t gx,uint32_t gy,uint32_t gz,uint32_t tx,uint32_t ty,uint32_t tz,bool indirect) {
    static const bool enabled=KYTY_ENV("KYTY_SKY_WRITER_TRACE")!=nullptr;
    if(!enabled||!stage||stage.program->guest_hash!=0xc8c40d1cbaf23dd8ull||
       !PrefixCompletionEnabled()||PassTraceActive()||PassTimerEnabled())return;
    const uint64_t flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
    const uint64_t native=stage.program->shader_hash;
    static std::set<std::tuple<uint64_t,uint64_t,uint64_t>> seen;
    static unsigned captures=0;
    for(const auto& out:bindings) {
        if(!out.written||!out.storage||out.slot!=17||!out.image||
           out.image.textureType!=MTLTextureType2DArray||out.image.arrayLength!=6||
           !AtmosProbeFormat(out.image.pixelFormat))continue;
        if(captures>=24||!seen.insert({flip/500,native,out.address}).second)continue;
        auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
        static auto pipeline=MakeSkyWriterProbePipeline(ctx.GetDevice());
        auto samples=[ctx.GetDevice() newBufferWithLength:SkyCubeSampleCount*sizeof(AtmosVoxel) options:MTLResourceStorageModeShared];
        if(!pipeline||!samples||!exec.BeginComputePass())continue;
        auto cb=ctx.GetCurrentCommandBuffer();auto enc=ctx.GetActiveComputeEncoder();
        if(!EncodeSkyWriterProbe(enc,pipeline,out.image,samples)){exec.EndComputePass();continue;}
        enc.label=@"Sky cube writer sample";KytyFaultOpSet("sky_cube_writer_sample");
        const unsigned capture_id=++captures;
        const uint64_t address=out.address;
        std::fprintf(stderr,"[SkyWriter] id=%u flip=%llu native=%016llx addr=%llx groups=%ux%ux%u local=%ux%ux%u indirect=%u\n",
            capture_id,(unsigned long long)flip,(unsigned long long)native,(unsigned long long)address,gx,gy,gz,tx,ty,tz,unsigned(indirect));
        for(const auto& b:bindings) {
            auto im=b.image;const auto& d=b.descriptor;
            const auto dim=b.slot<stage.program->info.images.size()?unsigned(stage.program->info.images[b.slot].dimension):0u;
            std::fprintf(stderr,"[SkyWriterBind] id=%u slot=%u declared_dim=%u addr=%llx guest=%ux%ux%u type=%u fmt=%u tile=%u swz=%03x levels=%u..%u route=%s storage=%u written=%u host=%lux%lux%lu type=%lu fmt=%lu layers=%lu mips=%lu obj=%p parent=%p\n",
                capture_id,b.slot,dim,(unsigned long long)b.address,d.Width5()+1u,d.Height5()+1u,unsigned(d.Depth())+1u,
                unsigned(d.Type()),unsigned(d.Format()),unsigned(d.TileMode()),d.DstSelXYZW(),unsigned(d.BaseLevel()),unsigned(d.LastLevel()),
                b.via,unsigned(b.storage),unsigned(b.written),(unsigned long)im.width,(unsigned long)im.height,(unsigned long)im.depth,
                (unsigned long)im.textureType,(unsigned long)im.pixelFormat,(unsigned long)im.arrayLength,(unsigned long)im.mipmapLevelCount,
                (__bridge void*)im,(__bridge void*)im.parentTexture);
        }
        if(stage.resources) {
            const auto& words=stage.resources->flattened_srt;
            std::fprintf(stderr,"[SkyWriterSrt] id=%u total=%zu words:",capture_id,words.size());
            for(size_t i=0;i<std::min<size_t>(words.size(),512);++i)std::fprintf(stderr," %08x",words[i]);
            std::fputc('\n',stderr);
        }
        MetalContext::Instance().RequireHostCompletionForLabelTail();
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
            if(done.status!=MTLCommandBufferStatusCompleted)return;
            const auto* v=static_cast<const AtmosVoxel*>(samples.contents);
            for(unsigned face=0;face<6;++face) {
                const auto stats=AnalyzeAtmosSamples({v+face*SkyFaceSampleCount,SkyFaceSampleCount});
                const double n=std::max<uint32_t>(1,stats.nonzero);
                std::fprintf(stderr,"[SkyWriterSample] id=%u flip=%llu addr=%llx face=%u zero=%u nonfinite=%u nonzero=%u mean_nonzero=%.8g/%.8g/%.8g\n",
                    capture_id,(unsigned long long)flip,(unsigned long long)address,face,stats.zero,stats.nonfinite,stats.nonzero,stats.sum[0]/n,stats.sum[1]/n,stats.sum[2]/n);
            }
        }];
        exec.EndComputePass();
    }
}

static void TraceAtmosWriters(const ShaderStageRuntime& stage,const std::vector<AtmosWriterBinding>& bindings,
    uint32_t gx,uint32_t gy,uint32_t gz,uint32_t tx,uint32_t ty,uint32_t tz,bool indirect) {
    if(!stage || bindings.empty() || !PrefixCompletionEnabled() || PassTraceActive() || PassTimerEnabled())return;
    const uint64_t flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
    static const uint64_t start=KYTY_ENV("KYTY_ATMOS_WRITER_MIN_FLIP")?
        std::strtoull(KYTY_ENV("KYTY_ATMOS_WRITER_MIN_FLIP"),nullptr,10):1200;
    if(flip<start)return;
    const uint64_t epoch=(flip-start)/250;
    const uint64_t native=stage.program->shader_hash,guest=stage.program->guest_hash;
    static std::set<std::tuple<uint64_t,uint64_t,uint64_t,uint32_t>> seen;
    static unsigned capture=0;
    // The exact integration variant reads slot0 at SRT[0x60]. Capture
    // the entire bound mip (not the guest backing) after the dispatch;
    // this input is read-only and does not alias any written binding.
    static uint64_t last_depth_epoch=UINT64_MAX;
    static unsigned depth_captures=0;
    if(native==0xfc3aad6c542c9e76ull && epoch!=last_depth_epoch && depth_captures<24 &&
       stage.resources && stage.resources->flattened_srt.size()>0x60) {
        const auto level=stage.resources->flattened_srt[0x60];
        for(const auto& input:bindings) {
            if(input.slot!=0 || input.storage || !input.image)continue;
            bool alias=false;
            for(const auto& b:bindings)if(b.written && (b.address==input.address||b.image==input.image))alias=true;
            if(alias)break;
            AtmosDepthPlan plan{};
            if(!MakeAtmosDepthPlan(input.image,level,plan)) {
                std::fprintf(stderr,"[AtmosDepthInput] flip=%llu addr=%llx requested=%u available=%lu format=%lu unavailable=1\n",
                    (unsigned long long)flip,(unsigned long long)input.address,level,(unsigned long)input.image.mipmapLevelCount,(unsigned long)input.image.pixelFormat);
                last_depth_epoch=epoch;break;
            }
            auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
            static auto dp=MakeAtmosDepthProbePipeline(ctx.GetDevice());
            auto out=[ctx.GetDevice() newBufferWithLength:size_t(plan.count)*4 options:MTLResourceStorageModeShared];
            if(!dp||!out||!exec.BeginComputePass())break;
            auto cb=ctx.GetCurrentCommandBuffer();auto enc=ctx.GetActiveComputeEncoder();
            if(!EncodeAtmosDepthProbe(enc,dp,input.image,out,plan)){exec.EndComputePass();break;}
            enc.label=@"Atmosphere integration depth input";
            KytyFaultOpSet("atmosphere_depth_input");
            const auto address=input.address;
            const auto levels=input.image.mipmapLevelCount;
            MetalContext::Instance().RequireHostCompletionForLabelTail();
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
                if(done.status!=MTLCommandBufferStatusCompleted)return;
                const auto* data=static_cast<const float*>(out.contents);
                uint32_t zeros=0,bad=0,neg=0,positive=0;
                float lo=INFINITY,hi=-INFINITY;
                for(uint32_t i=0;i<plan.count;++i) {
                    float x=data[i];if(!std::isfinite(x)){++bad;continue;}
                    lo=std::min(lo,x);hi=std::max(hi,x);
                    zeros+=x==0;neg+=x<0;positive+=x>0;
                }
                std::fprintf(stderr,"[AtmosDepthInput] flip=%llu addr=%llx mip=%u/%lu size=%ux%u zero=%u nonfinite=%u negative=%u positive=%u min=%.8g max=%.8g centerline:",
                    (unsigned long long)flip,(unsigned long long)address,plan.level,(unsigned long)levels,plan.w,plan.h,
                    zeros,bad,neg,positive,lo,hi);
                for(unsigned i=0;i<=8;++i)std::fprintf(stderr," %.8g",data[((plan.h-1)*i/8)*plan.w+plan.w/2]);
                std::fputc('\n',stderr);
            }];
            exec.EndComputePass();last_depth_epoch=epoch;++depth_captures;break;
        }
    }
    // Match known volume dimensions, including intermediate volumes at
    // different addresses. Trace each actual writer/address/slot/epoch.
    for(const auto& b:bindings) {
        if(!b.storage||!b.written||!b.image||b.image.textureType!=MTLTextureType3D||
           !AtmosProbeFormat(b.image.pixelFormat)||b.image.width!=120||b.image.height!=67||b.image.depth!=128)continue;
        if(capture>=192 || !seen.insert({epoch,native,b.address,b.slot}).second)continue;
        auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
        static auto pipeline=MakeAtmosWriterProbePipeline(ctx.GetDevice());
        if(!pipeline)return;
        auto output=[ctx.GetDevice() newBufferWithLength:AtmosSampleCount*sizeof(AtmosVoxel) options:MTLResourceStorageModeShared];
        if(!output||!exec.BeginComputePass())continue;
        auto cb=ctx.GetCurrentCommandBuffer();auto enc=ctx.GetActiveComputeEncoder();
        if(!EncodeAtmosWriterProbe(enc,pipeline,b.image,output)){exec.EndComputePass();continue;}
        enc.label=@"Atmospheric volume writer sample";
        KytyFaultOpSet("atmospheric_volume_writer_sample");
        const unsigned capture_id=++capture;const uint32_t slot=b.slot;const uint64_t address=b.address;
        std::fprintf(stderr,"[AtmosWriter] id=%u flip=%llu guest=%016llx native=%016llx output_slot=%u addr=%llx groups=%ux%ux%u local=%ux%ux%u indirect=%u\n",
            capture_id,(unsigned long long)flip,(unsigned long long)guest,(unsigned long long)native,slot,(unsigned long long)address,gx,gy,gz,tx,ty,tz,unsigned(indirect));
        for(const auto& input:bindings) {
            const auto& d=input.descriptor;auto im=input.image;
            std::fprintf(stderr,"[AtmosWriterBind] id=%u slot=%u storage=%u written=%u addr=%llx guest=%ux%ux%u type=%u fmt=%u tile=%u levels=%u..%u swz=%03x host=%lux%lux%lu type=%lu fmt=%lu mips=%lu obj=%p\n",
                capture_id,input.slot,unsigned(input.storage),unsigned(input.written),(unsigned long long)input.address,
                d.Width5()+1u,d.Height5()+1u,unsigned(d.Depth())+1u,unsigned(d.Type()),unsigned(d.Format()),unsigned(d.TileMode()),
                unsigned(d.BaseLevel()),unsigned(d.LastLevel()),d.DstSelXYZW(),
                (unsigned long)im.width,(unsigned long)im.height,(unsigned long)im.depth,(unsigned long)im.textureType,(unsigned long)im.pixelFormat,(unsigned long)im.mipmapLevelCount,(__bridge void*)im);
        }
        if(stage.resources) {
            const auto& words=stage.resources->flattened_srt;
            std::fprintf(stderr,"[AtmosWriterSrt] id=%u words:",capture_id);
            for(size_t i=0;i<std::min<size_t>(words.size(),128);++i)std::fprintf(stderr," %08x",words[i]);
            std::fputc('\n',stderr);
        }
        MetalContext::Instance().RequireHostCompletionForLabelTail();
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if(completed.status!=MTLCommandBufferStatusCompleted){std::fprintf(stderr,"[AtmosWriterSample] id=%u failed status=%lu\n",capture_id,(unsigned long)completed.status);return;}
            const auto* v=static_cast<const AtmosVoxel*>(output.contents);
            const auto stats=AnalyzeAtmosSamples({v,AtmosSampleCount});
            if(guest==0x0f661021226a1915ull) {
                const auto integration=AnalyzeIntegratedAtmos({v,AtmosSampleCount});
                const auto n=std::max<uint32_t>(1,integration.valid);
                std::fprintf(stderr,"[AtmosIntegrated] id=%u flip=%llu slot=%u markers=%u valid=%u nonfinite=%u mean=%.8g/%.8g/%.8g\n",
                    capture_id,(unsigned long long)flip,slot,integration.markers,integration.valid,integration.nonfinite,
                    integration.sum[0]/n,integration.sum[1]/n,integration.sum[2]/n);
            }
            const double denom=std::max<uint32_t>(1,stats.nonzero);
            std::fprintf(stderr,"[AtmosWriterSample] id=%u flip=%llu native=%016llx addr=%llx zero=%u nonfinite=%u nonzero=%u mean_nonzero=%.8g/%.8g/%.8g\n",
                capture_id,(unsigned long long)flip,(unsigned long long)native,(unsigned long long)address,
                stats.zero,stats.nonfinite,stats.nonzero,stats.sum[0]/denom,stats.sum[1]/denom,stats.sum[2]/denom);
        }];
        // End the diagnostic encoder. Normal ordered queue submission
        // will deliver the callback. The sample buffer retains values
        // from this point in the queue, not from a later frame.
        exec.EndComputePass();
    }
}

// Concurrent dispatch is allowed only when ALL GPU-visible guest
// accesses are represented by canonical, contiguous physical buffer
// intervals. Bind the very allocations used for the proof. Images,
// unknown addresses, GDS, atomics, device LDS, indirect dispatch, DMA
// and all other unproved cases keep the old ordered encoder.
struct PreparedComputeRanges {
    std::array<MetalBufferAllocation,64> allocations{};
    std::array<ComputeAccessRange,64> accesses{};
    size_t count=0;
};
static bool PrepareComputeRanges(const ShaderStageRuntime& st,PreparedComputeRanges& out) {
    if(!st || !st.program->native_msl || st.program->stage!=ShaderType::Compute ||
       st.program->has_address_writes || st.program->info.uses_dma ||
       st.program->scratch_dwords || st.program->metal_device_lds_dwords ||
       !st.program->info.images.empty() || !st.program->info.samplers.empty())return false;
    using Kind=ShaderRecompiler::IR::DescriptorBindingKind;
    for(const auto& b:st.program->bindings.descriptors)
        if(b.kind!=Kind::Buffers && b.kind!=Kind::FlattenedSrt)return false;
    const auto& buffers=st.resources->buffers;
    if(buffers.empty() || buffers.size()>64 || buffers.size()!=st.program->info.buffers.size())return false;
    uint64_t alias=0,capacity=0;
    if(!LibKernel::Memory::GetGuestBackingAlias(&alias,&capacity) || !alias)return false;
    for(size_t i=0;i<buffers.size();++i){
        const auto& resource=st.program->info.buffers[i];
        const auto& d=buffers[i];
        if(d.dword_count!=4 || resource.atomic ||
           resource.image_alias!=ShaderRecompiler::IR::BufferResource::NoImageAlias ||
           (!resource.read && !resource.written))return false;
        const uint64_t addr=(uint64_t(d.dwords[1]&0xffffu)<<32)|d.dwords[0];
        const uint64_t bytes=VsharpBytes(d.dwords);
        if(!addr || !bytes || bytes>UINT64_MAX-addr)return false;
        auto allocation=MetalBufferManager::Instance().GetBufferForGuestRange(addr,bytes);
        if(!allocation.IsValid() || !allocation.gpu_addr || allocation.offset>allocation.buffer.length ||
           bytes>allocation.buffer.length-allocation.offset || !allocation.buffer.contents)return false;
        const uint64_t host=reinterpret_cast<uint64_t>(allocation.buffer.contents);
        if(host>UINT64_MAX-allocation.offset)return false;
        const uint64_t mapped=host+allocation.offset;
        uint64_t physical=0;
        if(mapped<alias || !LibKernel::Memory::TryGetGuestBackingOffset(addr,bytes,&physical) ||
           physical!=mapped-alias || physical>capacity || bytes>capacity-physical)return false;
        out.allocations[i]=allocation;
        out.accesses[i]={physical,physical+bytes,resource.written,reinterpret_cast<uintptr_t>((__bridge void*)allocation.buffer)};
    }
    out.count=buffers.size();
    return true;
}
// Unlike descriptor-only lookahead, this path constructs the actual
// native argument table after normal owner-side materialization. Only
// explicitly supported shader ABI resources enter a concurrent packet.
static bool NativePacketEligible(const ShaderStageRuntime& st){
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_NATIVE_PACKET_GRAPH");return v&&v[0]=='1';}();
    if(!enabled || !st || !st.program->native_msl || st.program->stage!=ShaderType::Compute ||
       st.program->has_address_writes || st.program->info.uses_dma ||
       st.program->scratch_dwords || st.program->metal_device_lds_dwords ||
       st.resources->buffers.size()>64 || st.resources->images.size()>64 ||
       st.resources->buffers.size()!=st.program->info.buffers.size() ||
       st.resources->images.size()!=st.program->info.images.size())return false;
    using Kind=ShaderRecompiler::IR::DescriptorBindingKind;
    for(const auto& b:st.program->bindings.descriptors){
        if(b.kind==Kind::Buffers || b.kind==Kind::FlattenedSrt || b.kind==Kind::Samplers ||
           ShaderRecompiler::IR::ImageBindingResourceClass(b.kind)!=ShaderRecompiler::IR::ImageResourceClass::None)continue;
        return false;
    }
    for(const auto& b:st.program->info.buffers)
        if(b.atomic || b.image_alias!=ShaderRecompiler::IR::BufferResource::NoImageAlias)return false;
    for(const auto& i:st.program->info.images)if(i.atomic)return false;
    // Existing explicit capture/diagnostic paths own their encoders.
    static const bool debug=KYTY_ENV("KYTY_MTL_FAULT_INFO") || KYTY_ENV("KYTY_MTL_SYNC_EACH") ||
        KYTY_ENV("KYTY_MTL_SPLIT_OPS") || KYTY_ENV("KYTY_SYNC_ENCODERS") ||
        KYTY_ENV("KYTY_CS_PROBE") || KYTY_ENV("KYTY_MSL_NAN_TRACE") ||
        KYTY_ENV("KYTY_CS_READBACK") || KYTY_ENV("KYTY_PROBE_SKIN_UPLOAD") ||
        KYTY_ENV("KYTY_DUMP_CS_INPUTS") || KYTY_ENV("KYTY_DUMP_CS_IMGS") ||
        KYTY_ENV("KYTY_LOG_COMPOSITE_IN") || KYTY_ENV("KYTY_DUMP_VOLUME_PROFILE");
    return !debug && !PassTraceActive() && !PassTimerEnabled() && !EncoderFencesEnabled();
}
static void PrepareComputeBufferRanges(const ShaderStageRuntime& st) {
    if(!ParallelGuestResourcesEnabled() || !st || !st.program->native_msl)return;
    std::array<MetalBufferManager::GuestRange,64> ranges{};
    size_t count=0;
    for(size_t i=0;i<st.resources->buffers.size() && i<64;++i){
        const auto& d=st.resources->buffers[i].dwords;
        const uint64_t addr=(uint64_t(d[1]&0xffffu)<<32)|d[0];
        const size_t size=VsharpBytes(d);
        if(addr)ranges[count++]={addr,size?size:4096};
    }
    MetalBufferManager::Instance().PrepareStableRanges({ranges.data(),count});
}

void MetalRenderer::DispatchCompute(uint64_t submit_id, const HW::Context& context, const HW::Shader& sh_ctx,
                                    PipelineCache& pipeline_cache, uint32_t thread_group_x,
                                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
                                    uint64_t indirect_args_addr,uint32_t original_z_count,uint32_t fixed_z) {
	AllocProbe alloc_probe(2);
    if(!original_z_count) CountDispatchStat(1);
	// Resources reached only through GPU pointers in arg_ptrs: made resident on the compute encoder below.
	std::vector<id<MTLResource>> cs_residency;
    static const bool atmosphere_trace=KYTY_ENV("KYTY_ATMOS_WRITER_TRACE")!=nullptr;
    std::vector<AtmosWriterBinding> atmosphere_bindings;
	static const uint64_t volume_address = KYTY_ENV("KYTY_DUMP_VOLUME_PROFILE") ?
	    std::strtoull(KYTY_ENV("KYTY_DUMP_VOLUME_PROFILE"), nullptr, 16) : 0;
	static const uint64_t volume_flip = KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP") ?
	    std::strtoull(KYTY_ENV("KYTY_DUMP_RT_MIN_FLIP"), nullptr, 10) : 0;
	static std::unordered_set<uint64_t> profiled_volume_writers;
	id<MTLTexture> volume_output = nil;
	s_trace_submit_id = submit_id;
	(void)mode;
	if (!m_active || sh_ctx.GetCs().cs_regs.data_addr == 0) return;
	static const bool s_no_compute = [] {
		const char* value = KYTY_ENV("KYTY_NO_COMPUTE");
		return value != nullptr && value[0] == '1';
	}();
	if (s_no_compute) return;
	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) return;
	std::lock_guard lock(m_mutex);

	ShaderComputeInputInfo compute_info {};
    const uint32_t logical_z=original_z_count?original_z_count:thread_group_z;
    ShaderCompileFeed compute_feed;
	auto compute_program = pipeline_cache.GetComputeProgram(
	    sh_ctx.GetCs(), context.GetShaderRegisters(), compute_info,indirect_args_addr?0u:logical_z,fixed_z,compute_feed.Hook());
    compute_feed.Resume();
    if(compute_info.fixed_group_z!=UINT32_MAX && fixed_z==UINT32_MAX && thread_group_z>1u) {
        // Preflight translated slab zero; each actual dispatch uses its own
        // specialized resource plan and the ORIGINAL guest Z coordinate.
        // Host group X/Y and local lane geometry stay unchanged.
        EXIT_IF(indirect_args_addr!=0 || thread_group_z>64u);
        for(uint32_t z=0;z<thread_group_z;++z)
            DispatchCompute(submit_id,context,sh_ctx,pipeline_cache,thread_group_x,thread_group_y,1,mode,0,logical_z,z);
        return;
    }
    if(compute_info.fixed_group_z!=UINT32_MAX)
        EXIT_IF(thread_group_z!=1 || indirect_args_addr!=0);

	id<MTLComputePipelineState> pstate = nil;
	uint64_t cs_hash = compute_info.stage.program ? compute_info.stage.program->shader_hash : 0;
	s_alloc_cs_hash = cs_hash;
	if (PassTimerEnabled()) {
		char label[48];
		std::snprintf(label, sizeof(label), "cs=%016llx", static_cast<unsigned long long>(cs_hash));
		PassTimerNote(label);
	}
	TraceComputeOp(compute_info, cs_hash);
	// KYTY_PASS_TRACE_CS: this dispatch is traced on its own (PassTraceForcedKernel); the first dwords of its buffers are printed here.
	struct PassForce {
		explicit PassForce(bool on) { s_pass_force = on; }
		~PassForce() { s_pass_force = false; }
	} pass_force(PassTraceForcedKernel(cs_hash, compute_info.stage.program ? compute_info.stage.program->guest_hash : 0));
	if (s_pass_force && compute_info.stage.resources) {
		const auto& bufs = compute_info.stage.resources->buffers;
		for (size_t b = 0; b < bufs.size() && b < 4; ++b) {
			const uint64_t base = (static_cast<uint64_t>(bufs[b].dwords[1] & 0xFFFF) << 32) | bufs[b].dwords[0];
			uint32_t       dw[64] = {};
			const size_t   n = std::min<size_t>(64, VsharpBytes(bufs[b].dwords) / 4);
			if (base == 0 || n == 0 || !Libs::LibKernel::Memory::TryReadBacking(base, dw, n * 4)) continue;
			std::string text;
			for (size_t k = 0; k < n; ++k) {
				float f;
				std::memcpy(&f, &dw[k], 4);
				char t[48];
				std::snprintf(t, sizeof(t), "%s[%zx]=%08x(%g)", (k % 8) == 0 ? "\n[PassTrace]       " : " ", k, dw[k], f);
				text += t;
			}
			std::fprintf(stderr, "[PassTrace] cs=0x%016llx flip=%llu BUF%zu 0x%llx bytes=%u:%s\n", static_cast<unsigned long long>(cs_hash),
			             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)), b,
			             static_cast<unsigned long long>(base), VsharpBytes(bufs[b].dwords), text.c_str());
		}
	}
	// A recognised uniform fill (memory clear kernel): if it clears a colour target's DCC/CMASK metadata, queue the target's clear.
	if (indirect_args_addr == 0 && compute_info.stage.resources &&
	    compute_info.stage.resources->uniform_fill.kind == ShaderRecompiler::IR::UniformFillKind::Buffer) {
		const auto& fill = compute_info.stage.resources->uniform_fill;
		if (fill.resource < compute_info.stage.resources->buffers.size()) {
			const auto& fd = compute_info.stage.resources->buffers[fill.resource];
			const uint64_t fill_addr = (static_cast<uint64_t>(fd.dwords[1] & 0xFFFF) << 32) | fd.dwords[0];
			NoteUniformMetadataFill(fill_addr, VsharpBytes(fd.dwords), fill.value);
		}
	}
	{
		// KYTY_LOG_CS_WRITES=<lo>,<hi>[,<first flip>]: compute write descriptors that overlap the guest range.
		static uint64_t s_wlo = 0, s_whi = 0, s_wfirst = 2000;
		static std::once_flag s_w_once;
		std::call_once(s_w_once, [] {
			if (const char* v = KYTY_ENV("KYTY_LOG_CS_WRITES")) {
				char* e = nullptr;
				s_wlo = std::strtoull(v, &e, 0);
				if (*e == ',') s_whi = std::strtoull(e + 1, &e, 0);
				if (*e == ',') s_wfirst = std::strtoull(e + 1, nullptr, 0);
			}
		});
		static std::atomic<uint32_t> s_w_n {0};
		const uint64_t wf = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
		if (s_whi > s_wlo && wf >= s_wfirst && compute_info.stage.program && compute_info.stage.resources && s_w_n.load() < 3000) {
			const auto& wp = *compute_info.stage.program;
			const auto& wr = *compute_info.stage.resources;
			for (size_t bi = 0; bi < wp.info.buffers.size() && bi < wr.buffers.size(); ++bi) {
				if (!wp.info.buffers[bi].written) continue;
				const uint64_t base = (static_cast<uint64_t>(wr.buffers[bi].dwords[1] & 0xFFFF) << 32) | wr.buffers[bi].dwords[0];
				const uint64_t bytes = VsharpBytes(wr.buffers[bi].dwords);
				if (base != 0 && bytes != 0 && base < s_whi && s_wlo < base + bytes && s_w_n.fetch_add(1) < 3000) {
					for (size_t ob = 0; ob < wp.info.buffers.size() && ob < wr.buffers.size() && ob < 6 && s_w_n.load() < 40; ++ob) {
						const uint64_t obase = (static_cast<uint64_t>(wr.buffers[ob].dwords[1] & 0xFFFF) << 32) | wr.buffers[ob].dwords[0];
						std::fprintf(stderr, "[CsWrite]    in-b%zu base=0x%llx nrec=%u stride=%u size=%u read=%d written=%d\n", ob, static_cast<unsigned long long>(obase),
						             wr.buffers[ob].dwords[2], (wr.buffers[ob].dwords[1] >> 16) & 0x3fffu, VsharpBytes(wr.buffers[ob].dwords),
						             wp.info.buffers[ob].read ? 1 : 0, wp.info.buffers[ob].written ? 1 : 0);
					}
					std::fprintf(stderr, "[CsWrite] flip=%llu cs=0x%016llx b%zu base=0x%llx nrec=%u stride=%u groups=%ux%ux%u read=%d\n",
					             static_cast<unsigned long long>(wf), static_cast<unsigned long long>(cs_hash), bi, static_cast<unsigned long long>(base),
					             wr.buffers[bi].dwords[2], (wr.buffers[bi].dwords[1] >> 16) & 0x3fffu, thread_group_x, thread_group_y, thread_group_z,
					             wp.info.buffers[bi].read ? 1 : 0);
				}
			}
		}
	}
	// A dispatch that only writes a depth target's HTILE range is its fast clear (the Vulkan TryConsumeComputeMetaClear rule).
	if (indirect_args_addr == 0 && compute_info.stage.program && compute_info.stage.resources &&
	    !compute_info.stage.program->info.has_bitwise_xor) {
		const auto& hprog = *compute_info.stage.program;
		const auto& hres  = *compute_info.stage.resources;
		for (size_t bi = 0; bi < hprog.info.buffers.size() && bi < hres.buffers.size(); ++bi) {
			if (!hprog.info.buffers[bi].written || hprog.info.buffers[bi].read) continue;
			NoteHtileWrite((static_cast<uint64_t>(hres.buffers[bi].dwords[1] & 0xFFFF) << 32) | hres.buffers[bi].dwords[0]);
		}
	}
	{
		// KYTY_LOG_CS=<hash>: which dispatch path runs for the probed compute shader, and its images.
		static const uint64_t s_log_cs = KYTY_ENV("KYTY_LOG_CS") ? std::strtoull(KYTY_ENV("KYTY_LOG_CS"), nullptr, 0) : 0ull;
		static std::atomic<uint32_t> s_log_cs_n {0};
		if (s_log_cs != 0 && cs_hash == s_log_cs && s_log_cs_n.fetch_add(1) < 4) {
			std::fprintf(stderr, "[CsDispatch] hash=0x%016llx native_msl=%d resources=%d images=%zu groups=%ux%ux%u\n",
			             (unsigned long long)cs_hash, compute_info.stage.program && compute_info.stage.program->native_msl ? 1 : 0,
			             compute_info.stage.resources ? 1 : 0,
			             compute_info.stage.resources ? compute_info.stage.resources->images.size() : 0,
			             thread_group_x, thread_group_y, thread_group_z);
			if (compute_info.stage.resources) {
				const auto& cb = compute_info.stage.resources->buffers;
				std::fprintf(stderr, "[CsDispatch]   snapshot buffers=%zu", cb.size());
				for (size_t bi = 0; bi < cb.size() && bi < 4; ++bi) {
					std::fprintf(stderr, " b%zu=0x%llx/%u", bi,
					             (unsigned long long)((static_cast<uint64_t>(cb[bi].dwords[1] & 0xFFFF) << 32) | cb[bi].dwords[0]),
					             cb[bi].dwords[2]);
				}
				std::fprintf(stderr, "\n");
			}
			if (compute_info.stage.program) {
				for (const auto& b: compute_info.stage.program->bindings.descriptors) {
					const auto kd = static_cast<uint32_t>(b.kind);
					if (kd < ShaderRecompiler::IR::FirstImageBinding ||
					    kd >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) {
						continue;
					}
					for (uint32_t res: b.resources) {
						if (compute_info.stage.resources && res < compute_info.stage.resources->images.size()) {
							const auto& d = compute_info.stage.resources->images[res];
							ShaderTextureResource tx {};
							for (size_t f = 0; f < 8; ++f) tx.fields[f] = d.dwords[f];
							std::fprintf(stderr, "[CsDispatch]   image kind=%u class=%d addr=0x%llx %ux%u\n", kd,
							             static_cast<int>(ShaderRecompiler::IR::ImageBindingResourceClass(b.kind)),
							             (unsigned long long)tx.Base40(), tx.Width5() + 1u, tx.Height5() + 1u);
						}
					}
				}
			}
		}
	}
	if (const char* rng = KYTY_ENV("KYTY_LOG_DRAWS_FLIP")) {
		unsigned lo = 0, hi = 0;
		std::sscanf(rng, "%u,%u", &lo, &hi);
		const uint64_t fl = Libs::Graphics::TraceWindow::g_flip.load();
		if (fl >= lo && fl <= hi && compute_info.stage.program != nullptr) {
			std::string imgs;
			if (compute_info.stage.resources) {
				for (const auto& b: compute_info.stage.program->bindings.descriptors) {
					const auto kd = static_cast<uint32_t>(b.kind);
					if (kd < ShaderRecompiler::IR::FirstImageBinding || kd >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) continue;
					for (uint32_t res: b.resources) {
						if (res >= compute_info.stage.resources->images.size()) continue;
						ShaderTextureResource tx {};
						for (size_t f = 0; f < 8; ++f) tx.fields[f] = compute_info.stage.resources->images[res].dwords[f];
						char buf[80];
						std::snprintf(buf, sizeof(buf), " %c@%llx(%ux%u)", kd >= ShaderRecompiler::IR::FirstStorageImageBinding ? 'W' : 'R',
						              (unsigned long long)tx.Base40(), tx.Width5() + 1u, tx.Height5() + 1u);
						imgs += buf;
					}
				}
			}
			std::fprintf(stderr, "[CsF] flip=%llu hash=%016llx groups=%u,%u,%u%s\n", (unsigned long long)fl, (unsigned long long)cs_hash,
			             thread_group_x, thread_group_y, thread_group_z, imgs.c_str());
		}
	}
	uint32_t tg_w = compute_info.threads_num[0] > 0 ? compute_info.threads_num[0] : 64;
	uint32_t tg_h = compute_info.threads_num[1] > 0 ? compute_info.threads_num[1] : 1;
	uint32_t tg_d = compute_info.threads_num[2] > 0 ? compute_info.threads_num[2] : 1;
	// A pair-packed wave64 kernel (MslEmitter.h, Wave64Pair) carries two guest lanes per host thread: half as many host threads per
	// group, in one dimension. The group count is the guest's.
	uint32_t host_w = tg_w, host_h = tg_h, host_d = tg_d;
	if (compute_info.stage.program != nullptr) {
		ShaderStageInputInfo pair_info;
		pair_info.compute = &compute_info;
		const bool dispatch_pair = ShaderRecompiler::Msl::Wave64Pair(compute_info.stage.program->stage, compute_info.stage.program->wave_size, pair_info, compute_info.stage.program->shader_hash);
		bool       compiled_pair = false;
		uint32_t   compiled_threads = 0;
		const bool known = ShaderRecompiler::Msl::Wave64PairCompiled(compute_info.stage.program->shader_hash, &compiled_pair, &compiled_threads);
		static std::atomic<uint32_t> s_pair_mismatch {0};
		if (known && (compiled_pair != dispatch_pair || (compiled_pair && compiled_threads != tg_w * tg_h * tg_d)) && s_pair_mismatch.fetch_add(1) < 20) {
			std::fprintf(stderr, "[PairMismatch] cs=0x%016llx compiled pair=%d threads=%u, dispatch pair=%d threads=%ux%ux%u\n",
			             static_cast<unsigned long long>(compute_info.stage.program->shader_hash), compiled_pair ? 1 : 0, compiled_threads,
			             dispatch_pair ? 1 : 0, tg_w, tg_h, tg_d);
		}
		// The kernel that runs is the one compiled: size the group by what it was built for.
		if (known ? compiled_pair : dispatch_pair) {
			host_w = (known ? compiled_threads : tg_w * tg_h * tg_d) / 2u;
			host_h = 1u;
			host_d = 1u;
		}
	}
	if (cs_hash != 0) {
		id<MTLFunction> cs_func = MetalShaderManager::Instance().GetFunction(cs_hash);
		if (cs_func) {
            ShaderCompileFeed compute_pso_feed;
            static const bool sized_compute=[]{
                const char* v=KYTY_ENV("KYTY_METAL_SIZED_COMPUTE_PSO");
                return v && v[0]=='1';
            }();
            static const uint64_t sized_guest_hash=KYTY_ENV("KYTY_METAL_SIZED_COMPUTE_PSO_HASH")
                ? std::strtoull(KYTY_ENV("KYTY_METAL_SIZED_COMPUTE_PSO_HASH"),nullptr,0):0;
            const uint64_t host_threads=uint64_t(host_w)*host_h*host_d;
            if(sized_compute && compute_info.stage.program && compute_info.stage.program->native_msl &&
                (!sized_guest_hash || sized_guest_hash==compute_info.stage.program->guest_hash) &&
                host_threads>0 && host_threads<=1024) {
                pstate=MetalPipelineManager::Instance().GetOrCreateSizedComputePipeline(
                    cs_hash,cs_func,uint32_t(host_threads),compute_pso_feed.Hook());
            }
            if(!pstate)pstate=MetalPipelineManager::Instance().GetOrCreateComputePipeline(
                cs_hash,cs_func,false,compute_pso_feed.Hook());
            compute_pso_feed.Resume();
		}
		if (pstate == nil) {
			std::lock_guard<std::mutex> cl(s_cs_skip_mutex);
			++s_cs_skip_count[cs_hash];
			++s_cs_skip_total;
		}
		// Skipped dispatch (no Metal function, so no pipeline): log once per hash what it would write.
		if (pstate == nil && compute_info.stage.program != nullptr) {
			static std::mutex s_skip_mutex;
			static std::unordered_set<uint64_t> s_skip_logged;
			std::lock_guard<std::mutex> skip_lock(s_skip_mutex);
			if (s_skip_logged.insert(cs_hash).second) {
				const auto& sprog = *compute_info.stage.program;
				std::fprintf(stderr, "[SKIPPED CS] hash=0x%016llx writes:", (unsigned long long)cs_hash);
				if (compute_info.stage.resources) {
                    const auto& buffers = compute_info.stage.resources->buffers;
                    for (size_t i=0;i<buffers.size() && i<sprog.info.buffers.size();++i) {
                        if (!sprog.info.buffers[i].written) continue;
                        ShaderBufferResource desc {};
                        for (size_t w=0;w<4;++w) desc.fields[w]=buffers[i].dwords[w];
                        std::fprintf(stderr," buf%zu@0x%llx(%llu bytes)",i,
                            (unsigned long long)desc.Base48(),(unsigned long long)desc.GetSize());
                    }
					for (const auto& b: sprog.bindings.descriptors) {
						if (static_cast<uint32_t>(b.kind) < static_cast<uint32_t>(ShaderRecompiler::IR::FirstStorageImageBinding)) continue;
						for (uint32_t res: b.resources) {
							if (res < compute_info.stage.resources->images.size()) {
								ShaderTextureResource wt {};
								for (size_t f = 0; f < 8; ++f) wt.fields[f] = compute_info.stage.resources->images[res].dwords[f];
								std::fprintf(stderr, " img@0x%llx(%ux%u)", (unsigned long long)wt.Base40(),
								             (unsigned)(wt.Width5() + 1u), (unsigned)(wt.Height5() + 1u));
							}
						}
					}
				}
				std::fprintf(stderr, "\n");
			}
		}
		static const uint64_t s_log_pipe = KYTY_ENV("KYTY_LOG_CS") ? std::strtoull(KYTY_ENV("KYTY_LOG_CS"), nullptr, 0) : 0ull;
		static std::atomic<uint32_t> s_log_pipe_n {0};
		if (s_log_pipe != 0 && cs_hash == s_log_pipe && s_log_pipe_n.fetch_add(1) < 4) {
			std::fprintf(stderr, "[CsPipe] hash=0x%016llx cs_func=%p pstate=%p dispatch_group=%ux%ux%u\n",
			             (unsigned long long)cs_hash, (__bridge void*)cs_func, (__bridge void*)pstate, thread_group_x, thread_group_y, thread_group_z);
		}
	}

    static const bool strict_compute = [] {
        const char* value = KYTY_ENV("KYTY_STRICT_COMPUTE");
        return value && value[0]=='1';
    }();
    if (pstate == nil) {
        CountDispatchStat(3);
        if(strict_compute) EXIT("strict compute: missing pipeline for shader 0x%016llx (guest 0x%016llx)\n",
            (unsigned long long)cs_hash,(unsigned long long)(compute_info.stage.program?compute_info.stage.program->guest_hash:0));
        return;
    }
	// COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS: the dispatch dimensions are thread counts, not group counts
	// (the game's memory fill/copy kernels dispatch one thread per dword). The hardware launches ceil(threads / group size)
	// groups; taking the counts as groups would run group-size times too many threads per dimension.
	static const bool s_raw_groups = KYTY_ENV("KYTY_CS_RAW_GROUPS") != nullptr;  // old behaviour, for A/B runs
	if (indirect_args_addr == 0 && (mode & (1u << 5u)) != 0 && !s_raw_groups  /* COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS */) {
		thread_group_x = thread_group_x / tg_w + (thread_group_x % tg_w != 0);
		thread_group_y = thread_group_y / tg_h + (thread_group_y % tg_h != 0);
		thread_group_z = thread_group_z / tg_d + (thread_group_z % tg_d != 0);
	}
	// Guard: clamp group counts to a sane maximum (log when it happens).
	// KYTY_MAX_GROUPS=<n>: cap on a dispatch's group count per dimension (default 0xFFFFFF).
	static const uint32_t kMaxGroups = [] {
	const char* e = KYTY_ENV("KYTY_MAX_GROUPS");
	return e != nullptr ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 0x00FFFFFFu;
	}();
	if (thread_group_x > kMaxGroups || thread_group_y > kMaxGroups || thread_group_z > kMaxGroups) {
		std::fprintf(stderr, "[CsClamp] groups %u,%u,%u clamped to %u\n", thread_group_x, thread_group_y,
		             thread_group_z, kMaxGroups);
		thread_group_x = std::min(thread_group_x, kMaxGroups);
		thread_group_y = std::min(thread_group_y, kMaxGroups);
		thread_group_z = std::min(thread_group_z, kMaxGroups);
	}
	// The argument producer can still be queued. Snapshot, convert and clamp on
	// the GPU before binding the consumer's pipeline or resources.
	id<MTLBuffer> indirect_args = nil;
	if (indirect_args_addr != 0) {
		const auto source = MetalBufferManager::Instance().GetBufferForGuestRange(indirect_args_addr, 12);
		if (!source.IsValid()) return;
		static const uint32_t max_groups = [] {
			const char* value = KYTY_ENV("KYTY_MAX_INDIRECT_GROUPS");
			return value && *value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 0)) : 65535u;
		}();
		const MTLSize guest_threads = MTLSizeMake(compute_info.threads_num[0] > 0 ? compute_info.threads_num[0] : 64u,
		                                        compute_info.threads_num[1] > 0 ? compute_info.threads_num[1] : 1u,
		                                        compute_info.threads_num[2] > 0 ? compute_info.threads_num[2] : 1u);
		MetalContext::Instance().EndCurrentEncoder();
		static MetalComputeIndirect converter;
		indirect_args = converter.Encode(MetalContext::Instance().GetCurrentCommandBuffer(), source.buffer, source.offset,
		                                 guest_threads, (mode & (1u << 5u)) != 0 && KYTY_ENV("KYTY_CS_RAW_GROUPS") == nullptr,
		                                 max_groups);
		if (!indirect_args) return;
		// Diagnostic for a hung indirect dispatch (printed by the GPU watchdog): which GPU-written images lie over these arguments.
		const std::string cover = GpuSurfacesCovering(indirect_args_addr, 12);
		KytyNoteComputeIndirect(cs_hash, indirect_args_addr, cover.c_str());
		if (!cover.empty()) {
			static std::mutex s_cover_mutex;
			static std::set<std::pair<uint64_t, uint64_t>> s_cover_logged;
			std::lock_guard<std::mutex> cover_lock(s_cover_mutex);
			if (s_cover_logged.size() < 200 && s_cover_logged.insert({cs_hash, indirect_args_addr}).second)
				std::fprintf(stderr, "[IndirectArgs] cs=0x%016llx args=0x%llx covered by: %s\n", (unsigned long long)cs_hash,
				             (unsigned long long)indirect_args_addr, cover.c_str());
		}
	}
	const auto word_trace = PrepareComputeWordTrace(cs_hash, compute_info);
	{
		char fault_label[128];
		if (word_trace.id != 0)
			std::snprintf(fault_label, sizeof(fault_label), "cs hash=0x%016llx word_trace=%llu",
			              (unsigned long long)cs_hash, (unsigned long long)word_trace.id);
		else if (indirect_args_addr != 0)
			std::snprintf(fault_label, sizeof(fault_label), "cs hash=0x%016llx indirect args=0x%llx",
			              (unsigned long long)cs_hash, (unsigned long long)indirect_args_addr);
		else std::snprintf(fault_label, sizeof(fault_label), "cs hash=0x%016llx", (unsigned long long)cs_hash);
		KytyFaultOpSet(fault_label);
	}
	id<MTLBuffer> device_lds = nil;
	if (const uint32_t lds_dwords = compute_info.stage.program ? compute_info.stage.program->metal_device_lds_dwords : 0;
	    lds_dwords != 0) {
		std::array<uint32_t, 3> groups {thread_group_x, thread_group_y, thread_group_z};
		if (indirect_args != nil) {
			// Size the backing from the GPU-produced, normalized dispatch arguments.
			MetalContext::Instance().CommitCommandBuffer(true);
			std::memcpy(groups.data(), indirect_args.contents, sizeof(groups));
		}
		if (std::find(groups.begin(), groups.end(), 0u) != groups.end()) {
			CountDispatchStat(5);
			return;
		}
		const auto device = MetalContext::Instance().GetDevice();
		const uint64_t limit = std::min<uint64_t>(device.maxBufferLength, 64u << 20u);
		uint64_t bytes = uint64_t(lds_dwords) * sizeof(uint32_t);
		for (uint32_t dim: groups) {
			if (bytes > limit / dim) {
				std::fprintf(stderr, "[MetalLDS] cs=%016llx skipped: %u bytes/group, %ux%ux%u groups exceed backing budget %llu\n",
				             (unsigned long long)cs_hash, lds_dwords * 4u, groups[0], groups[1], groups[2],
				             (unsigned long long)limit);
				CountDispatchStat(4);
                if(strict_compute) EXIT("strict compute: device LDS exceeds backing budget\n");
				return;
			}
			bytes *= dim;
		}
		device_lds = KytyNewBuffer(device, bytes, MTLResourceStorageModePrivate, __LINE__);
		if (device_lds == nil) {
			std::fprintf(stderr, "[MetalLDS] cs=%016llx failed to allocate %llu bytes\n",
			             (unsigned long long)cs_hash, (unsigned long long)bytes);
			CountDispatchStat(4);
            if(strict_compute) EXIT("strict compute: device LDS allocation failed\n");
			return;
		}
		static std::unordered_set<uint64_t> reported;
		if (reported.insert(cs_hash).second) {
			std::fprintf(stderr, "[MetalLDS] cs=%016llx device backing: %u bytes/group, hardware limit %lu\n",
			             (unsigned long long)cs_hash, lds_dwords * 4u, (unsigned long)device.maxThreadgroupMemoryLength);
		}
	}
    PrepareComputeBufferRanges(compute_info.stage);
    static const bool dependencies_enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_COMPUTE_DEPENDENCIES");return v&&v[0]=='1';}();
    PreparedComputeRanges prepared_ranges;
    const bool dependencies_ok=dependencies_enabled && !indirect_args && !device_lds &&
        fixed_z==UINT32_MAX && !word_trace.id && !atmosphere_trace && !PassTraceActive() && !PassTimerEnabled() &&
        !KYTY_ENV("KYTY_CS_PROBE") && !KYTY_ENV("KYTY_MSL_NAN_TRACE") &&
        !KYTY_ENV("KYTY_CS_READBACK") && !KYTY_ENV("KYTY_PROBE_SKIN_UPLOAD") &&
        PrepareComputeRanges(compute_info.stage,prepared_ranges);
    auto& compute_executor=MetalDrawExecutor::Instance();
    const bool packet_mode=!dependencies_enabled && !indirect_args && !device_lds && pstate &&
        fixed_z==UINT32_MAX && !word_trace.id && !atmosphere_trace &&
        NativePacketEligible(compute_info.stage);
    NativeComputePacket native_packet;
    if(packet_mode){native_packet.pipeline=pstate;compute_executor.PrepareNativePacket();}
    const bool compute_pass_ok = packet_mode || (dependencies_enabled
        ? compute_executor.BeginGuestComputePass(dependencies_ok
            ? std::span<const ComputeAccessRange>(prepared_ranges.accesses.data(),prepared_ranges.count)
            : std::span<const ComputeAccessRange>{})
        : compute_executor.BeginComputePass());
    const auto bind_bytes=[&](const void* data,size_t bytes,uint32_t index){
        if(packet_mode)native_packet.Bytes(data,bytes,index);
        else compute_executor.SetComputeBytes(data,bytes,index);
    };
    const auto bind_resource=[&](id<MTLResource> resource,MTLResourceUsage usage){
        if(packet_mode)native_packet.Use(resource,usage);
        else compute_executor.UseResource(resource,usage);
    };
    if (!compute_pass_ok) {
        CountDispatchStat(4);
        if(strict_compute) EXIT("strict compute: failed to begin encoder for shader 0x%016llx\n",(unsigned long long)cs_hash);
    }
	if (compute_pass_ok) {
		if (pstate && !packet_mode) {
			MetalDrawExecutor::Instance().SetComputePipeline(pstate);
		}
		if (device_lds != nil) {
			MetalDrawExecutor::Instance().SetComputeBuffer(device_lds, 0, ShaderRecompiler::Msl::DeviceLdsBufferIndex);
		}
		if (id<MTLComputeCommandEncoder> cenc = MetalContext::Instance().GetActiveComputeEncoder()) {
			for (id<MTLResource> r: cs_residency) {
				MetalDrawExecutor::Instance().UseResource(r, ResidencyUsage(r));
			}
		}

		// 1. Push constants / user data registers (buffer 1)
		ShaderRecompiler::IR::PushData push_data {};
		if (!BindNativeUserData(compute_info.stage, push_data) && compute_info.stage.program && compute_info.stage.resources) {
			const auto& prog = *compute_info.stage.program;
			const auto& snap = *compute_info.stage.resources;
			for (size_t i = 0; i < prog.bindings.user_data_registers.size(); ++i) {
				uint32_t reg = prog.bindings.user_data_registers[i];
				if (reg >= prog.user_data_base && (reg - prog.user_data_base) < snap.user_data.size()) {
					size_t dst = prog.bindings.push_data_start_dword + i;
					if (dst < push_data.dwords.size()) {
						push_data.dwords[dst] = snap.user_data[reg - prog.user_data_base];
					}
				}
			}
			for (size_t i = 0; i < 32 && i < snap.user_data.size(); ++i) {
				if (push_data.dwords[i] == 0) {
					push_data.dwords[i] = snap.user_data[i];
				}
			}
		}
		bind_bytes(&push_data,sizeof(push_data),1);

		// 2. Buffer 25: spvBufferSizeConstants (real sizes, so bounds checks work)
		uint32_t sizes[ShaderRecompiler::Msl::StageMetadataWords];
		FillSamplerComparisons(compute_info.stage, sizes + ShaderRecompiler::Msl::SamplerCompareBase);
		for (size_t i = 0; i < 64; ++i) {
			sizes[i] = 65536;
		}
		if (compute_info.stage.program) {
			const auto& info = compute_info.stage.program->info.buffers;
			for (size_t b = 0; b < info.size() && b < 64; ++b) {
				if (info[b].max_byte_extent != 0) {
					sizes[b] = info[b].max_byte_extent;
				}
			}
		}
		// The static extent misses dynamically indexed accesses (e.g. a table index in a register). The V#
		// record count is the buffer's real size, as the pixel stage already uses it; take the larger.
		if (compute_info.stage.program && compute_info.stage.resources) {
			const auto& info = compute_info.stage.program->info.buffers;
			const auto& res = *compute_info.stage.resources;
			for (size_t b = 0; b < res.buffers.size() && b < 64; ++b) {
				(void)info;
				const auto& cd = res.buffers[b];
				const uint64_t cbase = (static_cast<uint64_t>(cd.dwords[1] & 0xFFFF) << 32) | cd.dwords[0];
				if (cbase != 0) {
					sizes[b] = VsharpBytes(cd.dwords);
				}
			}
		}
		bind_bytes(sizes,sizeof(sizes),25);

		// 3. Buffer 0: argument buffer with Metal GPU addresses.
		uint64_t arg_ptrs[256] = {0};
		std::array<MetalBufferAllocation, 64> cs_buffers {};
		if (compute_info.stage.resources) {
			const auto& snap = *compute_info.stage.resources;
			for (size_t b = 0; b < snap.buffers.size() && b < 64; ++b) {
				const auto& desc = snap.buffers[b];
				const uint64_t addr =
				    (static_cast<uint64_t>(desc.dwords[1] & 0xFFFF) << 32) | desc.dwords[0];
				if (addr == 0) {
					continue;
				}
				size_t size = b < 64 ? sizes[b] : 65536;
				// KYTY_LOG_BUF_COVER=<hex addr>: which compute dispatches bind a buffer that covers that guest address.
				if (const char* cov = KYTY_ENV("KYTY_LOG_BUF_COVER")) {
					char* comma = nullptr;
					const uint64_t target = std::strtoull(cov, &comma, 16);
					const uint64_t target_hi = (comma != nullptr && *comma == ',') ? std::strtoull(comma + 1, nullptr, 16) : target + 1;
					static std::atomic<uint32_t> s_cov_n {0};
					if (target < addr + size && target_hi > addr && s_cov_n.fetch_add(1) < 20) {
						std::fprintf(stderr, "[BufCover] hash=0x%016llx buf=%zu addr=0x%llx size=%zu written=%d flip=%llu\n",
						             (unsigned long long)(compute_info.stage.program ? compute_info.stage.program->shader_hash : 0), b,
						             (unsigned long long)addr, size,
						             compute_info.stage.program && b < compute_info.stage.program->info.buffers.size() &&
						                 compute_info.stage.program->info.buffers[b].written ? 1 : 0,
						             (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load());
					}
				}
				TraceFlipOverlap("compute_buf", addr, size != 0 ? size : 4096);
					// KYTY_LOG_UMA_BUF=1 (with KYTY_UMA_SURFACES): a raw buffer binding over guest memory that a guest-memory image view covers. Raw
					// address maths in the kernel assumes the guest tiling of that memory, the image views are linear: the two do not meet.
					{
						static const bool s_log_ub = KYTY_ENV("KYTY_LOG_UMA_BUF") != nullptr;
						if (s_log_ub && UmaSurfacesEnabled() && size != 0) {
							static std::mutex s_ub_mutex;
							static std::set<std::tuple<uint64_t, size_t, uint64_t>> s_ub_seen;
							const uint64_t ub_hash = compute_info.stage.program ? compute_info.stage.program->shader_hash : 0;
							const bool     ub_written = compute_info.stage.program && b < compute_info.stage.program->info.buffers.size() &&
							                        compute_info.stage.program->info.buffers[b].written;
							std::lock_guard<std::mutex> lock(s_gpusurf_mutex);
							for (const auto& [key, surf]: s_gpusurf) {
								const uint64_t iaddr  = std::get<0>(key);
								const uint64_t ibytes = static_cast<uint64_t>(std::get<2>(key)) * std::get<4>(key);
								if (iaddr < addr + size && iaddr + ibytes > addr) {
									std::lock_guard<std::mutex> lk(s_ub_mutex);
									if (s_ub_seen.size() < 200 && s_ub_seen.insert({ub_hash, b, iaddr}).second) {
										std::fprintf(stderr, "[UmaBuf] flip=%llu cs=0x%016llx buf=%zu addr=0x%llx size=%zu written=%d over image 0x%llx %ux%u mtlfmt=%u rowbytes=%u\n",
										             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load()),
										             static_cast<unsigned long long>(ub_hash), b, static_cast<unsigned long long>(addr), size, ub_written ? 1 : 0,
										             static_cast<unsigned long long>(iaddr), std::get<1>(key), std::get<2>(key), std::get<3>(key), std::get<4>(key));
									}
								}
							}
						}
					}
									const auto& buffer_program = *compute_info.stage.program;
				if (PassTraceActive() && b < buffer_program.info.buffers.size() && buffer_program.info.buffers[b].written &&
				    addr >= 0x8240000000ull && addr < 0x8250000000ull) {
					std::fprintf(stderr, "[PassTrace] BUFWRITE cs=0x%016llx flip=%llu res=%zu addr=0x%llx size=%zu read=%d\n",
					             (unsigned long long)buffer_program.shader_hash, (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load(), b,
					             (unsigned long long)addr, size, buffer_program.info.buffers[b].read ? 1 : 0);
				}
                auto alloc=dependencies_ok && b<prepared_ranges.count
                    ? prepared_ranges.allocations[b]
                    : MetalBufferManager::Instance().GetBufferForGuestRange(addr,size!=0?size:4096);
                const auto original_gpu=alloc.gpu_addr;
				bool lighting_snapshot = false;
				if (alloc.gpu_addr != 0 && compute_info.stage.program && b < compute_info.stage.program->info.buffers.size() &&
				    !compute_info.stage.program->info.buffers[b].written) {
					// Narrow experiment: FC27's range-copy kernel reads b1 from a recycled 512-KiB CPU
					// upload ring. Its destination and all other GPU-produced inputs must stay live.
					static bool s_skin_snapshot = [] {
						const char* value = KYTY_ENV("KYTY_SNAPSHOT_SKIN_UPLOAD");
						return value != nullptr && value[0] == '1';
					}();
					// Optional live A/B switch, scoped to this process by its configured path.
					static const char* s_skin_switch = KYTY_ENV("KYTY_SNAPSHOT_SKIN_UPLOAD_FILE");
					static uint64_t switch_flip = UINT64_MAX;
					const uint64_t current_flip = Libs::Graphics::TraceWindow::g_flip.load();
					if (cs_hash == 0x0cf7218b746c22e4ull && b == 1 && s_skin_switch != nullptr && switch_flip != current_flip) {
						switch_flip = current_flip;
						if (FILE* f = std::fopen(s_skin_switch, "r")) {
							const int ch = std::fgetc(f);
							std::fclose(f);
							if ((ch == '0' || ch == '1') && s_skin_snapshot != (ch == '1')) {
								s_skin_snapshot = ch == '1';
								std::fprintf(stderr, "[SkinUploadMode] flip=%llu enabled=%d\n", (unsigned long long)current_flip, s_skin_snapshot ? 1 : 0);
							}
						}
					}
					// KYTY_SNAPSHOT_STAGING=1: every read-only compute buffer in the CPU arena (up to 512 KiB) is copied at encode time, not
					// only the range-copy kernel's b1 named by its old Metal key (keys change with the MSL text, so that switch no longer
					// matched). The bone matrix pool is filled from a 512-KiB staging ring the CPU refills while the copy is still queued.
					static const bool s_staging_snapshot = KYTY_ENV("KYTY_SNAPSHOT_STAGING") != nullptr;
					const bool skin_upload = (s_skin_snapshot && cs_hash == 0x0cf7218b746c22e4ull && b == 1) || s_staging_snapshot;
					const uint64_t live_gpu = alloc.gpu_addr;
					alloc = SnapshotBytes(alloc, addr, size != 0 ? size : 4096, skin_upload);
					if (SnapshotGt7LightingConstants(compute_info.stage.program->guest_hash, b, size, compute_info.stage.program->info.buffers[b])) {
						if (auto copy = MetalBufferManager::Instance().SnapshotReadOnly(alloc, size); copy.IsValid()) {
							alloc = copy;
							lighting_snapshot = true;
						}
					}
					if (skin_upload) {
						static uint64_t last_log_flip = UINT64_MAX;
						const uint64_t flip = Libs::Graphics::TraceWindow::g_flip.load();
						if (last_log_flip == UINT64_MAX || flip / 100 != last_log_flip / 100) {
							std::fprintf(stderr, "[SkinUpload] flip=%llu addr=0x%llx bytes=%zu copied=%d\n",
							             (unsigned long long)flip, (unsigned long long)addr, size,
							             alloc.gpu_addr != live_gpu ? 1 : 0);
							last_log_flip = flip;
						}
					}
				}
				if (alloc.gpu_addr != 0) {
					cs_buffers[b] = alloc;
					arg_ptrs[b] = alloc.gpu_addr;
					cs_residency.push_back(alloc.buffer);
					// The shader's bounds check uses sizes[b]; it must not exceed the bytes the Metal
					// allocation actually covers from this offset, or an in-shader access faults on the GPU.
					size_t avail = static_cast<size_t>([alloc.buffer length]) - alloc.offset;
                    if(CanonicalGuestBackingEnabled())avail=std::min<size_t>(avail,alloc.size);
					sizes[b] = static_cast<uint32_t>(std::min<size_t>(sizes[b], avail));
                    if(packet_mode && sizes[b]){
                        const bool written=buffer_program.info.buffers[b].written;
                        ResourceAccess access{};
                        if(!written && original_gpu && alloc.gpu_addr!=original_gpu && sizes[b]<=alloc.size){
                            // SnapshotBytes and the explicit lighting snapshot
                            // return an owner-allocated dynamic ring slice.
                            access=OwnedBufferAccess(alloc.buffer,alloc.offset,sizes[b],false);
                        }else{
                            access=PhysicalBufferAccess(alloc.buffer,alloc.offset,sizes[b],written);
                            uint64_t physical=0;
                            if(!access.Valid() || !LibKernel::Memory::TryGetGuestBackingOffset(addr,sizes[b],&physical) ||
                               physical!=access.begin)access={};
                        }
                        native_packet.Access(access);
                    }
                    if(b<buffer_program.info.buffers.size() && buffer_program.info.buffers[b].written) {
                        RecordPm4WriteCandidate(addr,sizes[b],buffer_program.guest_hash,cs_hash,submit_id,static_cast<uint32_t>(b));
                    }
				}
				if (word_trace.id != 0 && b == word_trace.slot) {
					uint32_t words[4] {};
					bool ok = true;
					if (lighting_snapshot) {
						std::memcpy(words, static_cast<const uint8_t*>(alloc.cpu_addr) + word_trace.offset, sizeof(words));
					} else {
						ok = Libs::LibKernel::Memory::TryReadBacking(addr + word_trace.offset, words, sizeof(words));
					}
					std::fprintf(stderr, "[CsWordBind] id=%llu flip=%llu guest=%llx gpu=%llx size=%u cpu_ok=%d snapshot=%d words=%08x,%08x,%08x,%08x\n",
					             (unsigned long long)word_trace.id,
					             (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load(),
					             (unsigned long long)(addr + word_trace.offset), (unsigned long long)alloc.gpu_addr,
					             sizes[b], ok, lighting_snapshot, words[0], words[1], words[2], words[3]);
				}
				if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr && alloc.gpu_addr == 0) {
					std::fprintf(stderr, "[CsZeroPtr] hash=0x%016llx b=%zu addr=0x%llx size=%zu buffer=%p\n",
					             (unsigned long long)cs_hash, b, (unsigned long long)addr, size, (__bridge void*)alloc.buffer);
				}
				if (KYTY_ENV("KYTY_DUMP_COMPOSITE_CB") != nullptr && b == 0 && alloc.buffer != nil && cs_hash == 0xb3300709113f5521ull) {
					static std::atomic<uint32_t> s_ccb {0};
					const uint32_t ci = s_ccb.fetch_add(1);
					if (ci % 40 == 5 && ci < 400) {
						const uint32_t* cw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([alloc.buffer contents]) + alloc.offset);
						std::fprintf(stderr, "[CompCB] #%u flip=%llu addr=0x%llx:", ci, (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load(), (unsigned long long)addr);
						for (int w = 0; w < 60; ++w) std::fprintf(stderr, " %x", cw[w]);
						std::fprintf(stderr, "\n");
					}
				}
				if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr && alloc.buffer != nil) {
					std::fprintf(stderr, "[CsBuf] hash=0x%016llx b=%zu addr=0x%llx size=%zu buf_len=%zu offset=%zu gpu=0x%llx buf=%p resident_gpu=0x%llx prot=%d\n",
					             (unsigned long long)cs_hash, b, (unsigned long long)addr, size != 0 ? size : (size_t)4096,
					             (size_t)[alloc.buffer length], (size_t)alloc.offset, (unsigned long long)alloc.gpu_addr,
					             (__bridge void*)alloc.buffer, (unsigned long long)[alloc.buffer gpuAddress], HostProtectionAt(addr));
				}
				if (addr >= 0x8170000000ull && addr < 0x8180000000ull) {
					static std::atomic<uint32_t> s_flip_cs {0};
					if (s_flip_cs.fetch_add(1) < 20) {
						std::fprintf(stderr,
						             "[FlipWatch] CS buffer=%zu addr=0x%llx size=%zu gpu=0x%llx\n",
						             b, static_cast<unsigned long long>(addr), size,
						             static_cast<unsigned long long>(alloc.gpu_addr));
					}
				}
			}
			// Re-upload sizes: the loop above clamps them to the real allocation extents.
			bind_bytes(sizes,sizeof(sizes),25);
			if (!snap.flattened_srt.empty()) {
				const size_t bytes  = snap.flattened_srt.size() * sizeof(uint32_t);
				const size_t padded = bytes + 1024;
				auto alloc = MetalBufferManager::Instance().AllocateDynamic(padded, 16);
				if (alloc.IsValid()) {
					std::memset(static_cast<uint8_t*>(alloc.cpu_addr) + bytes, 0, 1024);
					std::memcpy(alloc.cpu_addr, snap.flattened_srt.data(), bytes);
					arg_ptrs[53] = alloc.gpu_addr;
					// Native MSL declares the SRT pointer at kMslSrtBinding (160), the SPIR-V ABI at 53.
					arg_ptrs[160] = alloc.gpu_addr;
					bind_resource(alloc.buffer,MTLResourceUsageRead);
                    if(packet_mode)native_packet.Access(OwnedBufferAccess(alloc.buffer,alloc.offset,padded,false));
				}
			}
		}
		if (compute_info.stage.program != nullptr) {
			for (const auto& gb: compute_info.stage.program->bindings.descriptors) {
				if (gb.kind == ShaderRecompiler::IR::DescriptorBindingKind::Gds) {
					id<MTLBuffer> gds = GdsBuffer();
					arg_ptrs[161] = [gds gpuAddress];
					cs_residency.push_back(gds);
				}
				if (gb.kind == ShaderRecompiler::IR::DescriptorBindingKind::BdaPagetable) {
					arg_ptrs[162] = BindGuestAddressSpace();
				}
			}
		}
		// Compute images (sampled and storage): the dispatch previously bound no textures at all.
		if (compute_info.stage.resources && compute_info.stage.program) {
			const auto& snap = *compute_info.stage.resources;
			const auto& cprog = *compute_info.stage.program;
			static std::atomic<uint32_t> s_cs_img_log {0};
			for (const auto& binding: cprog.bindings.descriptors) {
				const auto kind = static_cast<uint32_t>(binding.kind);
				if (kind < ShaderRecompiler::IR::FirstImageBinding ||
				    kind >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) {
					continue;
				}
				const bool storage = kind >= ShaderRecompiler::IR::FirstStorageImageBinding;
				for (size_t r = 0; r < binding.resources.size(); ++r) {
					const uint32_t res = binding.resources[r];
					if (res >= snap.images.size()) continue;
					const auto& desc = snap.images[res];
					ShaderTextureResource tex {};
					for (size_t f = 0; f < 8; ++f) {
						tex.fields[f] = desc.dwords[f];
					}
                    if(!storage && cprog.native_msl && res<cprog.info.images.size()) {
                        if(auto unit=ConstantSampledVolume(&cprog.info.images[res],tex)) {
                            if(64u+res<std::size(arg_ptrs))arg_ptrs[64u+res]=[unit gpuResourceID]._impl;
                            cs_residency.push_back(unit);
                            if(atmosphere_trace && atmosphere_bindings.size()<64)
                                atmosphere_bindings.push_back({res,tex.Base40(),tex,unit,false,false,"constant-volume"});
                            static std::set<std::pair<uint64_t,uint32_t>> seen;
                            if(seen.size()<64 && seen.insert({cprog.shader_hash,res}).second)
                                std::fprintf(stderr,"[TypedVolume] native=%016llx slot=%u addr=%llx constant=1 swz=%03x host_type=%lu\n",
                                    (unsigned long long)cprog.shader_hash,res,(unsigned long long)tex.Base40(),tex.DstSelXYZW(),(unsigned long)unit.textureType);
                            continue;
                        }
                    }
					if (id<MTLTexture> cube = ConstantComputeCube(cprog, res, tex)) {
						if (64u + res < std::size(arg_ptrs)) arg_ptrs[64u + res] = [cube gpuResourceID]._impl;
						cs_residency.push_back(cube);
                        if(atmosphere_trace && atmosphere_bindings.size()<64)
                            atmosphere_bindings.push_back({res,tex.Base40(),tex,cube,false,false,"constant-cube"});
						continue;
					}
					const uint64_t addr = tex.Base40();
					const uint32_t w = static_cast<uint32_t>(tex.Width5()) + 1u;
					const uint32_t h = static_cast<uint32_t>(tex.Height5()) + 1u;
					if (addr == 0) continue;
					// Aliasing: a sampled image at an address that a render target or an earlier compute
					// write already produced must use that object (same dims), not a fresh copy of guest
					// memory, which would read back as zeros.
					id<MTLTexture> texture = nil;
					const char* via = "";
					const bool declared_array = res < cprog.info.images.size() &&
					    cprog.info.images[res].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
					const bool cube = res < cprog.info.images.size() && cprog.info.images[res].cube;
                    const bool typed_volume=TypedVolumeBindings() && DeclaresVolume(res<cprog.info.images.size()?&cprog.info.images[res]:nullptr);
                    if(typed_volume) {
                        // A 2D RT or registry entry at the same address is
                        // not a valid texture3d argument. Resolve via the
                        // volume factory before any of the generic aliases.
                        texture=ComputeGuestImageFor(cprog,res,tex,w,h,addr,storage);
                        if(!texture || texture.textureType!=MTLTextureType3D) {
                            NoteFallback("declared compute volume unavailable",uint32_t(tex.Format()),res);
                            continue;
                        }
                        via="typed-volume";
                    }
					const bool gpu_arrays = GpuWritableArraysEnabled();
					if (!texture && declared_array && storage && tex.Type() == Prospero::ImageType::kColor2DArray &&
					    tex.BaseArray5() == 0 && tex.BaseLevel() <= tex.LastLevel() && AllocateGpuWritableArray(addr)) {
						const auto fmt = MetalFormatFromBufferFormat(tex.Format());
						const uint32_t layers = uint32_t(tex.Depth()) + 1u;
						const uint32_t levels = std::max(tex.LastLevel(), tex.MaxMip()) + 1u;
						if ((GuestTextureUsage(fmt) & MTLTextureUsageShaderWrite) != 0 && layers <= 2048 &&
						    levels <= std::bit_width(std::max(w, h)) &&
						    uint64_t(w) * h * layers * BytesPerPixel(fmt) <= (128ull << 20)) {
							texture = AliasedImageFor(addr, w, h, fmt, levels, layers);
							via = "array-storage";
						}
					} else if (!texture && !storage && (declared_array || cube)) {
						texture = GpuWrittenArrayFor(tex, w, h);
						if (texture != nil) via = "array-writer";
					}
					if (texture == nil && StrictCubeBindings() && cprog.native_msl && cube && !storage &&
					    tex.Type() == Prospero::ImageType::kCube) {
						texture = ComputeGuestImageFor(cprog, res, tex, w, h, addr);
						if (texture == nil) texture = NullImageFor(cprog.info.images[res], false);
						if (texture == nil) continue;
						via = "cube-layout";
					}
					{
						// GPU-produced images are views over the guest memory (see GpuSurfaceFor): writes and later reads meet in the same bytes.
						// Opt-in until validated (KYTY_UMA_SURFACES=1): with it on, producer/consumer pairs of GPU-produced images meet in the same
						// bytes, but kernels that were fed stale data before now see real data and some of them misbehave (see the handoff).
						static const bool s_uma_off = !UmaSurfacesEnabled();
						// KYTY_UMA_ONLY=<hash prefix,...>: the guest-memory path is used only by those kernels (bisect).
						static const std::vector<std::string> s_uma_only = [] {
							std::vector<std::string> v;
							const char* value = KYTY_ENV("KYTY_UMA_ONLY");
							while (value != nullptr && *value != '\0') {
								const char* end = std::strchr(value, ',');
								v.emplace_back(value, end ? static_cast<size_t>(end - value) : std::strlen(value));
								value = end ? end + 1 : nullptr;
							}
							return v;
						}();
						// KYTY_UMA_SKIP=<hash prefix,...>: those kernels keep the old texture lookups (bisect).
						static const std::vector<std::string> s_uma_skip = [] {
							std::vector<std::string> v;
							const char* value = KYTY_ENV("KYTY_UMA_SKIP");
							while (value != nullptr && *value != '\0') {
								const char* end = std::strchr(value, ',');
								v.emplace_back(value, end ? static_cast<size_t>(end - value) : std::strlen(value));
								value = end ? end + 1 : nullptr;
							}
							return v;
						}();
						bool uma_allowed = s_uma_only.empty();
						if (!s_uma_skip.empty()) {
							char skip_text[32];
							std::snprintf(skip_text, sizeof(skip_text), "0x%016llx", static_cast<unsigned long long>(cprog.shader_hash));
							for (const auto& prefix: s_uma_skip) if (std::strncmp(skip_text, prefix.c_str(), prefix.size()) == 0) uma_allowed = false;
						}
						if (!uma_allowed && s_uma_only.empty() && s_uma_skip.empty()) uma_allowed = true;
						if (!uma_allowed && !s_uma_only.empty()) {
							char hash_text[32];
							std::snprintf(hash_text, sizeof(hash_text), "0x%016llx", static_cast<unsigned long long>(cprog.shader_hash));
							for (const auto& prefix: s_uma_only) if (std::strncmp(hash_text, prefix.c_str(), prefix.size()) == 0) uma_allowed = true;
						}
						const auto uma_fmt = MetalFormatFromBufferFormat(tex.Format());
						const bool plain_2d = res < cprog.info.images.size() &&
						                      cprog.info.images[res].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D &&
						                      tex.Type() != Prospero::ImageType::kCube && tex.Type() != Prospero::ImageType::kColor3D &&
						                      tex.BaseLevel() == 0 && tex.LastLevel() == 0;
						if (texture == nil && !s_uma_off && uma_allowed && plain_2d && uma_fmt != MTLPixelFormatInvalid && !IsCompressedFormat(uma_fmt) &&
						    (!storage || (GuestTextureUsage(uma_fmt) & MTLTextureUsageShaderWrite) != 0)) {
							bool special_writer = false;
							if (!storage) {
								// A depth surface or a mipped image the GPU wrote has no guest-memory form: the existing lookups handle it.
								if (id<MTLTexture> lw = LastGpuWriterTexture(addr)) {
									special_writer = lw.mipmapLevelCount > 1 || lw.pixelFormat == MTLPixelFormatDepth32Float ||
									                 lw.pixelFormat == MTLPixelFormatDepth16Unorm || lw.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
								}
							}
							if (!special_writer) {
								if (id<MTLTexture> uma = GpuSurfaceFor(addr, w, h, uma_fmt, tex.TileMode(), storage)) {
									texture = uma;
									via = "uma";
								}
							}
						}
					}
					if (texture == nil && !storage) {
						Prospero::TileMode writer_tile {};
						if (id<MTLTexture> last = LastGpuWriterTexture(addr, nullptr, &writer_tile)) {
							const MTLPixelFormat want_fmt = MetalFormatFromBufferFormat(tex.Format());
							// A compute-written mip pyramid lives on the GPU. The guest backing can still be empty.
							const bool matching_pyramid = tex.LastLevel() > 0 && tex.Type() == Prospero::ImageType::kColor2D &&
							    last.mipmapLevelCount > tex.LastLevel() && writer_tile == tex.TileMode() && last.pixelFormat == want_fmt;
							if (last.width == w && last.height == h && (matching_pyramid || last.mipmapLevelCount == 1) &&
							    last.textureType == MTLTextureType2D &&
							    (CanSampleDepthAsFloat(last.pixelFormat, want_fmt) || SameTexelSize(last, want_fmt))) {
								texture = CanSampleDepthAsFloat(last.pixelFormat, want_fmt) ? last : ReinterpretFormat(last, want_fmt);
								via = "lastwriter";
							}
						}
					}
					if (texture == nil && !storage) {
						const MTLPixelFormat want_fmt = MetalFormatFromBufferFormat(tex.Format());
						if (id<MTLTexture> rt = NewestRenderTargetFor(addr, w, h, want_fmt)) {
							texture = ReinterpretFormat(rt, want_fmt);
							via = "rt";
						}
					}
					// A storage image over the surface the GPU last wrote at this address with the same size and format is that surface: a
					// kernel that patches some tiles of a render target (the velocity buffer: draws write it, kernel b2874d62 rewrites the
					// tiles of its list) must write into it, as the Vulkan reference's one image per address and layout does. A separate
					// texture held only the patched tiles plus stale inf/65504, and the readers after it lost the draws' velocities.
					// KYTY_STORAGE_NO_LASTWRITER=1 restores the separate texture.
					static const bool s_storage_no_lastwriter = KYTY_ENV("KYTY_STORAGE_NO_LASTWRITER") != nullptr;
					if (texture == nil && storage && !s_storage_no_lastwriter) {
						if (id<MTLTexture> last = LastGpuWriterTexture(addr)) {
							const MTLPixelFormat want_fmt = MetalFormatFromBufferFormat(tex.Format());
							if (last.width == w && last.height == h && last.mipmapLevelCount == 1 && last.textureType == MTLTextureType2D &&
							    last.pixelFormat == want_fmt && (last.usage & MTLTextureUsageShaderWrite) != 0) {
								texture = last;
								via = "lastwriter";
							}
						}
					}
					if (texture == nil) {
						if (void* wr = GetComputeWrittenImageForAddress(addr)) {
							id<MTLTexture> cand = (__bridge id<MTLTexture>)wr;
							// A depth surface that lived at this address is another resource: a storage image declared with a colour format cannot be
							// written through it (the tile classification kernel's R32F output was bound to the scene depth and its writes were lost;
							// the Vulkan reference binds an R32F image there).
							const bool depth_for_storage = storage && IsDepthStencilPixelFormat(cand.pixelFormat);
							if (!depth_for_storage && cand.width == w && cand.height == h && SameTexelSize(cand, MetalFormatFromBufferFormat(tex.Format()))) {
								texture = ReinterpretFormat(cand, MetalFormatFromBufferFormat(tex.Format()));
								via = "csreg";
							}
						}
					}
					if (texture == nil) {
						bool other_size = false;
						{
							std::lock_guard<std::mutex> lock(s_render_target_mutex);
							const auto rit = s_rt_by_addr.find(addr);
							if (rit != s_rt_by_addr.end() && !rit->second.empty()) {
								other_size = true;
								for (const auto& [rf, rt]: rit->second) {
									if (rt.width == w && rt.height == h) other_size = false;
								}
							}
						}
						const bool is3d_img = res < cprog.info.images.size() &&
						                      cprog.info.images[res].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D;
						// A storage image the GPU produces starts empty, as in the Vulkan reference (its image cache uploads guest memory only
						// when the CPU wrote it): a kernel that writes only some tiles (the tile classification's R32F output) must not leave
						// the bytes of whatever resource last lived at this transient address - +-1e38 and NaN - in the rest. Guest memory is
						// decoded only for images the kernel also reads at addresses the GPU never wrote (CPU-provided data).
						bool gpu_image = false;
						if (storage && !is3d_img && res < cprog.info.images.size()) {
							const auto& img_info = cprog.info.images[res];
							const bool  write_only = img_info.written && !img_info.read && !img_info.atomic;
							bool        gpu_owned  = false;
							{
								std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
								gpu_owned = s_cs_storage.find(addr) != s_cs_storage.end();
							}
							if (!gpu_owned) {
								std::lock_guard<std::mutex> lock(s_render_target_mutex);
								gpu_owned = s_rt_by_addr.find(addr) != s_rt_by_addr.end();
							}
							static const bool s_off = KYTY_ENV("KYTY_STORAGE_FROM_GUEST") != nullptr;
							gpu_image = !s_off && (write_only || gpu_owned);
						}
						if ((other_size || gpu_image) && !is3d_img) {
							MTLPixelFormat afmt = MetalFormatFromBufferFormat(tex.Format());
							if (afmt == MTLPixelFormatInvalid) {
								NoteFallback("aliased compute image", static_cast<uint32_t>(tex.Format()));
								afmt = MTLPixelFormatRGBA8Unorm;
							}
							texture = AliasedImageFor(addr, w, h, afmt, static_cast<uint32_t>(tex.LastLevel()) + 1u);
							via = "alias";
						} else {
							texture = ComputeGuestImageFor(cprog, res, tex, w, h, addr, storage);
							via = "guest";
						}
					}
					// A compute-owned image must survive: a graphics bind of the same address would otherwise refresh the
					// still-empty guest copy over it.
					if (storage && texture != nil) MarkGuestTexComputeWritten(addr);
					if (storage && texture != nil) RecordComputeStorage(addr, texture, tex.TileMode(), true);
					{
						// KYTY_DIAG_LUT_IDENTITY=1: for the consumer (KYTY_DIAG_CONSUMER=<hash>), replace its 3D sampled
						// images with an identity 32^3 LUT. KYTY_LOG_CS-style check: log which object is bound.
						static const uint64_t s_consumer = KYTY_ENV("KYTY_DIAG_CONSUMER") ? std::strtoull(KYTY_ENV("KYTY_DIAG_CONSUMER"), nullptr, 0) : 0ull;
						static const bool s_identity = KYTY_ENV("KYTY_DIAG_LUT_IDENTITY") != nullptr;
						static std::atomic<uint32_t> s_consumer_log {0};
						if (s_consumer != 0 && cprog.shader_hash == s_consumer && !storage && texture != nil &&
						    texture.textureType == MTLTextureType3D) {
							void* reg = GetComputeWrittenImageForAddress(addr);
							if (s_consumer_log.fetch_add(1) < 4) {
								std::fprintf(stderr, "[Consumer] hash=0x%016llx addr=0x%llx bound=%p registered=%p match=%d type3d=1\n",
								             (unsigned long long)cprog.shader_hash, (unsigned long long)addr, (__bridge void*)texture, reg,
								             reg == (__bridge void*)texture ? 1 : 0);
							}
							if (s_identity) {
								static id<MTLTexture> s_identity_lut = nil;
								if (s_identity_lut == nil) {
									MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
									d.textureType = MTLTextureType3D;
									d.pixelFormat = MTLPixelFormatRGBA8Unorm;
									d.width = 32;
									d.height = 32;
									d.depth = 32;
									d.usage = MTLTextureUsageShaderRead;
									d.storageMode = MTLStorageModeShared;
									s_identity_lut = KytyNewTexture(MetalContext::Instance().GetDevice(), d, __LINE__);
									std::vector<uint8_t> px(32 * 32 * 32 * 4);
									for (uint32_t z = 0; z < 32; ++z) for (uint32_t y = 0; y < 32; ++y) for (uint32_t x = 0; x < 32; ++x) {
										uint8_t* p = &px[((z * 32 + y) * 32 + x) * 4];
										p[0] = static_cast<uint8_t>(x * 255 / 31); p[1] = static_cast<uint8_t>(y * 255 / 31);
										p[2] = static_cast<uint8_t>(z * 255 / 31); p[3] = 255;
									}
									[s_identity_lut replaceRegion:MTLRegionMake3D(0, 0, 0, 32, 32, 32) mipmapLevel:0 slice:0
									                    withBytes:px.data() bytesPerRow:32 * 4 bytesPerImage:32 * 32 * 4];
								}
								texture = s_identity_lut;
							}
						}
					}
					{
					if (volume_address && addr == volume_address && TraceWindow::g_flip.load() >= volume_flip &&
					    !profiled_volume_writers.contains(cs_hash) && texture.storageMode == MTLStorageModeShared &&
					    ((storage && texture.textureType == MTLTextureType3D && texture.pixelFormat == MTLPixelFormatRG11B10Float) ||
					     (texture.textureType == MTLTextureType2D && texture.pixelFormat == MTLPixelFormatR16Float))) {
						volume_output = texture;
					}
					// KYTY_LOG_CS_ADDR=<guest address>: every compute image bound at that address (which kernels read/write it).
						// KYTY_LOG_CS_STORES=1: once per (kernel, resource, address, size, format) every compute image that is written - names the kernel
						// behind each image of a KYTY_DUMP_IMG dump.
						{
							static const bool s_stores_on = KYTY_ENV("KYTY_LOG_CS_STORES") != nullptr;
							if (s_stores_on && storage) {
								static std::mutex s_stores_mutex;
								static std::unordered_set<std::string> s_stores_seen;
								char key[160];
								std::snprintf(key, sizeof(key), "%llx/%u/%llx/%ux%u/%u", static_cast<unsigned long long>(cprog.shader_hash), res,
								              static_cast<unsigned long long>(addr), w, h, static_cast<unsigned>(tex.Format()));
								std::lock_guard<std::mutex> lock(s_stores_mutex);
								if (s_stores_seen.insert(key).second) {
									std::fprintf(stderr, "[CsStore] flip=%llu cs=0x%016llx res=%u addr=0x%llx %ux%u fmt=%u\n",
									             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)),
									             static_cast<unsigned long long>(cprog.shader_hash), res, static_cast<unsigned long long>(addr), w, h,
									             static_cast<unsigned>(tex.Format()));
								}
							}
						}
						if (AddrLogWanted(addr))
						std::fprintf(stderr, "[AddrLog] flip=%llu cs=0x%016llx %s addr=0x%llx want %ux%u f%u via=%s got=%lux%lu f%lu\n", static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load()),
						             static_cast<unsigned long long>(cprog.shader_hash), storage ? "STORE" : "load ", static_cast<unsigned long long>(addr), w, h, (unsigned)tex.Format(), via,
						             texture != nil ? (unsigned long)texture.width : 0ul, texture != nil ? (unsigned long)texture.height : 0ul, texture != nil ? (unsigned long)texture.pixelFormat : 0ul);
					if (std::strcmp(via, "guest") == 0 && !storage && PassTraceCsFilter()) {
						// Why every writer registry missed: what each one holds at this address.
						char dbg[600];
						int len = 0;
						{
							std::lock_guard<std::mutex> lock(s_render_target_mutex);
							const auto rit = s_rt_by_addr.find(addr);
							if (rit != s_rt_by_addr.end()) for (const auto& [rf, rt]: rit->second)
								len += std::snprintf(dbg + len, sizeof(dbg) - len, " rt[%ux%u f%lu seq=%llu]", rt.width, rt.height, rt.tex ? (unsigned long)rt.tex.pixelFormat : 0ul, (unsigned long long)rt.sequence);
						}
						{
							std::lock_guard<std::mutex> lock(s_cs_storage_mutex);
							const auto cit = s_cs_storage.find(addr);
							if (cit != s_cs_storage.end() && cit->second.tex != nil)
								len += std::snprintf(dbg + len, sizeof(dbg) - len, " cs[%lux%lu f%lu flip=%llu]", (unsigned long)cit->second.tex.width, (unsigned long)cit->second.tex.height, (unsigned long)cit->second.tex.pixelFormat, (unsigned long long)cit->second.flip);
						}
						std::fprintf(stderr, "[PassTrace]   GUESTMISS addr=0x%llx want %ux%u f%u bpp-tile=%u registries:%s\n", (unsigned long long)addr, w, h, (unsigned)tex.Format(), (unsigned)tex.TileMode(), len > 0 ? dbg : " none");
					}
					PassTraceNote(addr, texture, storage, res, via);
						// A list is accepted (comma separated); KYTY_LOG_CS_ADDR_ANY=1 logs at any flip instead of only 3 of every 50 from flip 9000.
						static const std::vector<uint64_t> s_addr_probes = [] {
							std::vector<uint64_t> list;
							const char* value = KYTY_ENV("KYTY_LOG_CS_ADDR");
							while (value != nullptr && *value != '\0') {
								char* end = nullptr;
								const uint64_t a = std::strtoull(value, &end, 0);
								if (end == value) break;
								if (a != 0) list.push_back(a);
								value = *end == ',' ? end + 1 : nullptr;
							}
							return list;
						}();
						static const bool s_addr_any = KYTY_ENV("KYTY_LOG_CS_ADDR_ANY") != nullptr;
						static std::atomic<uint32_t> s_addr_n {0};
						const uint64_t pf = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
						if (!s_addr_probes.empty() && std::find(s_addr_probes.begin(), s_addr_probes.end(), addr) != s_addr_probes.end() &&
						    (s_addr_any || (pf >= 9000 && pf % 50 < 3)) && s_addr_n.fetch_add(1) < 1500) {
							std::fprintf(stderr, "[CsAddr] flip=%llu cs=0x%016llx res=%u %s addr=0x%llx %ux%u fmt=%u -> tex=%p %lux%lu pf=%lu buf=%d\n",
							             static_cast<unsigned long long>(pf), static_cast<unsigned long long>(cprog.shader_hash), res,
							             storage ? "STORE" : "load ", static_cast<unsigned long long>(addr), w, h, static_cast<unsigned>(tex.Format()),
							             texture != nil ? (__bridge void*)texture : nullptr, texture != nil ? (unsigned long)texture.width : 0ul,
							             texture != nil ? (unsigned long)texture.height : 0ul, texture != nil ? (unsigned long)texture.pixelFormat : 0ul,
							             texture != nil && texture.buffer != nil ? 1 : 0);
						}
					}
					{
						// KYTY_LOG_CS_IMAGES=<hash>[,<hash>...]: trace dependent passes in the same run.
						static const std::vector<uint64_t> s_img_hashes = [] {
							std::vector<uint64_t> hashes;
							const char* value = KYTY_ENV("KYTY_LOG_CS_IMAGES");
							while (value != nullptr && *value != '\0') {
								char* end = nullptr;
								const uint64_t hash = std::strtoull(value, &end, 0);
								if (end == value) break;
								if (hash != 0) hashes.push_back(hash);
								value = *end == ',' ? end + 1 : nullptr;
							}
							return hashes;
						}();
						static std::atomic<uint32_t> s_img_log {0};
						static std::atomic<uint64_t> s_img_last_flip {0};
						const uint64_t img_flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
						bool img_late = false;
						if (img_flip >= 3000 && img_flip % 100 < 2 && s_img_last_flip.load() / 100 != img_flip / 100) {
							img_late = true;
						} else if (img_flip >= 3000 && img_flip % 100 < 2) {
							img_late = s_img_last_flip.load() == img_flip;
						}
						if (img_late) s_img_last_flip.store(img_flip);
						if (std::find(s_img_hashes.begin(), s_img_hashes.end(), cprog.shader_hash) != s_img_hashes.end() &&
						    (img_late || s_img_log.fetch_add(1) < 120)) {
							void* rt_same = MetalRenderer::Instance().GetRenderTextureForAddress(addr);
							{
								uint64_t lw_flip = 0;
								id<MTLTexture> lw = LastGpuWriterTexture(addr, &lw_flip);
								std::fprintf(stderr, "[CsImageLW] addr=0x%llx last_writer %lux%lu fmt=%lu flip=%llu depth_fmt=%d\n", (unsigned long long)addr,
								             lw != nil ? (unsigned long)lw.width : 0ul, lw != nil ? (unsigned long)lw.height : 0ul,
								             lw != nil ? (unsigned long)lw.pixelFormat : 0ul, (unsigned long long)lw_flip, 0);
							}
							void* cs_same = GetComputeWrittenImageForAddress(addr);
							std::fprintf(stderr, "[CsImageT#] res=%u T#=%08x %08x %08x %08x %08x %08x %08x %08x levels=%u..%u\n", res, tex.fields[0], tex.fields[1],
							             tex.fields[2], tex.fields[3], tex.fields[4], tex.fields[5], tex.fields[6], tex.fields[7],
							             static_cast<unsigned>(tex.BaseLevel()), static_cast<unsigned>(tex.LastLevel()));
							std::fprintf(stderr, "[CsImage] flip=%llu hash=0x%llx res=%u storage=%d addr=0x%llx %ux%u fmt=%u tile=%u -> tex=%p(%lu buf=%d) rt_at_addr=%p cs_written=%p last_writer=%p\n",
							             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)),
							             static_cast<unsigned long long>(cprog.shader_hash), res, storage ? 1 : 0,
							             static_cast<unsigned long long>(addr), w, h, static_cast<unsigned>(tex.Format()),
							             static_cast<unsigned>(tex.TileMode()), texture != nil ? (__bridge void*)texture : nullptr,
							             texture != nil ? static_cast<unsigned long>(texture.pixelFormat) : 0ul,
							             texture != nil && texture.buffer != nil ? 1 : 0, rt_same, cs_same, (__bridge void*)LastGpuWriterTexture(addr));
						}
					}
					if (!texture) continue;
					const auto declared_format = MetalFormatFromBufferFormat(tex.Format());
					if (declared_format != MTLPixelFormatInvalid && texture.pixelFormat != declared_format &&
					    (storage || !CanSampleDepthAsFloat(texture.pixelFormat, declared_format))) {
						// The surface was found under another format of the same texel size (a kernel packs RG11B10 by hand into an R32Uint
						// image, another reads the same bytes as RG11B10): bind a view of the declared format over the same bytes. Bound
						// as it was, an RG11B10 image read through an R32Uint texture (and back) returned garbage.
						id<MTLTexture> view = nil;
						static const bool s_no_fmt_view = KYTY_ENV("KYTY_CS_NO_FMT_VIEW") != nullptr; // A/B: keep the found object's format
						if (!s_no_fmt_view && !IsDepthStencilPixelFormat(texture.pixelFormat) && !IsCompressedFormat(texture.pixelFormat) &&
						    !IsCompressedFormat(declared_format) && BytesPerPixel(texture.pixelFormat) == BytesPerPixel(declared_format)) {
							view = ReinterpretFormat(texture, declared_format);
						}
						if (view != nil && view.pixelFormat == declared_format) {
							if (storage) cs_residency.push_back(texture);
							PassTraceRebind(texture, view, storage);
							texture = view;
						} else {
							NoteFallback("compute image format differs from descriptor", (uint32_t)tex.Format(),
							             (uint32_t)texture.pixelFormat, (uint32_t)declared_format);
						}
					}
					// T# base/last level: bind a view of that level range (the surface keeps one base address for all levels).
					bool mip_view_bound = false;
					const bool array_texture = gpu_arrays && texture.textureType == MTLTextureType2DArray;
					if ((texture.textureType == MTLTextureType2D || array_texture) &&
					    (tex.BaseLevel() > 0 || tex.LastLevel() > 0)) {
						RequestRtMips(addr, static_cast<uint32_t>(tex.LastLevel()) + 1u);
						const NSUInteger avail_levels = texture.mipmapLevelCount;
						if (avail_levels > 1 && tex.BaseLevel() < avail_levels) {
							const NSUInteger base_l = tex.BaseLevel();
							const NSUInteger cnt_l = std::min<NSUInteger>(
							    static_cast<NSUInteger>(tex.LastLevel() >= tex.BaseLevel() ? tex.LastLevel() - tex.BaseLevel() + 1 : 1),
							    avail_levels - base_l);
							cs_residency.push_back(texture);
							id<MTLTexture> full_tex = texture;
							if (base_l != 0 || cnt_l != avail_levels) texture = MipRangeView(texture, base_l, cnt_l);
							PassTraceRebind(full_tex, texture, storage);
							mip_view_bound = true;
						}
					}
					if (AddrLogWanted(addr) || (PassTraceCsFilter() && (tex.BaseLevel() > 0 || tex.LastLevel() > 0)))
						std::fprintf(stderr, "[CsMip] flip=%llu cs=0x%016llx res=%u %s addr=0x%llx T# levels=%u..%u texture=%lux%lu levels=%lu bound_view=%d\n", static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load()),
						             static_cast<unsigned long long>(cprog.shader_hash), (unsigned)res, storage ? "STORE" : "load ", static_cast<unsigned long long>(addr),
						             (unsigned)tex.BaseLevel(), (unsigned)tex.LastLevel(), (unsigned long)texture.width, (unsigned long)texture.height, (unsigned long)texture.mipmapLevelCount, mip_view_bound ? 1 : 0);
					if (!array_texture && !mip_view_bound && storage) {
						RegisterComputeWrittenImage(addr, (__bridge void*)texture);
					}
					{
						// KYTY_DUMP_CS_INPUTS=<hash>: at the 40th dispatch of that kernel, dump each bound image
						// (sampled and storage) to /tmp/cs_in_<addr>.ppm for non-zero-ratio checks.
						static const uint64_t s_dump_cs = KYTY_ENV("KYTY_DUMP_CS_INPUTS") ? std::strtoull(KYTY_ENV("KYTY_DUMP_CS_INPUTS"), nullptr, 0) : 0ull;
						static std::atomic<uint32_t> s_dump_cs_n {0};
						if (s_dump_cs != 0 && cprog.shader_hash == s_dump_cs && res == binding.resources.front()) {
							static const uint32_t s_dump_at = KYTY_ENV("KYTY_DUMP_CS_AT") ? (uint32_t)std::strtoul(KYTY_ENV("KYTY_DUMP_CS_AT"), nullptr, 10) : 40u;
							const uint32_t n = s_dump_cs_n.fetch_add(1);
							if (n == s_dump_at) {
								MetalContext::Instance().CommitCommandBuffer(true);
								char path[160];
								std::snprintf(path, sizeof(path), "/tmp/cs_in_%llx_%s.ppm", (unsigned long long)addr,
								              ShaderRecompiler::IR::ImageBindingResourceClass(binding.kind) == ShaderRecompiler::IR::ImageResourceClass::Storage ? "st" : "sm");
								MetalPresenter::Instance().DumpTextureToPpm((__bridge void*)texture, path);
								std::fprintf(stderr, "[CsInputs] dumped %s\n", path);
							}
						}
					}
					// Native MSL programs use the direct layout (images at 64 + resource, as the emitter
					// declares them); SPIR-V programs keep the legacy NativeBinding slot.
					const uint32_t slot = cprog.native_msl
					    ? 64u + res
					    : ShaderRecompiler::IR::NativeBinding(cprog.stage, binding.kind) + static_cast<uint32_t>(r);
					texture = ConformToDeclaredArray(texture, declared_array);
					id<MTLTexture> bound_tex = (!storage && (!mip_view_bound || array_texture)) ? ApplyDstSel(texture, tex) : texture;
                    if(atmosphere_trace && bound_tex && atmosphere_bindings.size()<64) {
                        const bool written=res<cprog.info.images.size() && cprog.info.images[res].written;
                        atmosphere_bindings.push_back({res,addr,tex,bound_tex,storage,written,via});
                    }
					if (word_trace.id != 0) {
						std::fprintf(stderr, "[CsWordImage] id=%llu res=%u guest=%llx guest_type=%u depth=%u cube=%d array=%d via=%s metal_type=%lu layers=%lu\n",
						             (unsigned long long)word_trace.id, res, (unsigned long long)addr, (unsigned)tex.Type(),
						             (unsigned)tex.Depth(), cube, declared_array, via, (unsigned long)bound_tex.textureType,
						             (unsigned long)bound_tex.arrayLength);
					}
					if (slot < 256) {
						arg_ptrs[slot] = [bound_tex gpuResourceID]._impl;
					}
					cs_residency.push_back(texture);
					if (bound_tex != texture) cs_residency.push_back(bound_tex);
					if (KYTY_ENV("KYTY_LOG_COMPOSITE_IN") != nullptr && cprog.shader_hash == 0xb3300709113f5521ull &&
					    texture.storageMode == MTLStorageModeShared && texture.textureType == MTLTextureType2D) {
						static std::atomic<uint32_t> s_comp_in {0};
						const uint32_t ci = s_comp_in.fetch_add(1);
						if (ci % 30 < 6 && ci < 6000) {
							MetalContext::Instance().CommitCommandBuffer(true);
							const size_t bpp_c = texture.pixelFormat == MTLPixelFormatRGBA16Float ? 8u : 4u;
							const NSUInteger cw = texture.width, ch = texture.height;
							std::vector<uint8_t> cbytes(static_cast<size_t>(cw) * ch * bpp_c);
							[texture getBytes:cbytes.data() bytesPerRow:cw * bpp_c fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
							size_t cnz = 0;
							for (size_t i = 0; i < cbytes.size(); i += 61) cnz += cbytes[i] != 0;
							double quad[4] = {0, 0, 0, 0};
							{
								size_t qn[4] = {0, 0, 0, 0}, qz[4] = {0, 0, 0, 0};
								for (NSUInteger y = 0; y < ch; y += 8) {
									for (NSUInteger x = 0; x < cw; x += 8) {
										const int q = (y >= ch / 2 ? 2 : 0) + (x >= cw / 2 ? 1 : 0);
										const uint8_t* px = &cbytes[(static_cast<size_t>(y) * cw + x) * bpp_c];
										++qn[q];
										bool nzp = false;
										for (size_t b = 0; b < bpp_c; ++b) nzp = nzp || px[b] != 0;
										qz[q] += nzp ? 1 : 0;
									}
								}
								for (int q = 0; q < 4; ++q) quad[q] = qn[q] ? 100.0 * qz[q] / qn[q] : 0.0;
							}
							std::fprintf(stderr, "[CompQuad] flip=%llu slot=%u addr=0x%llx TL=%.0f TR=%.0f BL=%.0f BR=%.0f\n",
							             (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load(), slot, (unsigned long long)addr,
							             quad[0], quad[1], quad[2], quad[3]);
							void* rt_for_addr = MetalRenderer::Instance().GetRenderTextureForAddress(addr);
							std::fprintf(stderr, "[CompIn] #%u flip=%llu slot=%u addr=0x%llx fmt=%lu bound=%p rt_at_addr=%p same=%d nz=%.1f%%\n",
							             ci, (unsigned long long)Libs::Graphics::TraceWindow::g_flip.load(), slot, (unsigned long long)addr,
							             (unsigned long)texture.pixelFormat, (__bridge void*)texture, rt_for_addr,
							             rt_for_addr == (__bridge void*)texture ? 1 : 0, 100.0 * 61.0 * cnz / static_cast<double>(cbytes.size()));
						}
					}
					// KYTY_DUMP_CS_IMGS=<hash>,<flip lo>,<flip hi>: mean colour of every 2D image the kernel binds (and a PPM of
					// the 4-byte ones) in that flip range, read after the earlier GPU work completed.
					if (const char* dspec = KYTY_ENV("KYTY_DUMP_CS_IMGS")) {
						char* dend = nullptr;
						const uint64_t dh = std::strtoull(dspec, &dend, 16);
						unsigned dlo = 0, dhi = 0;
						if (dend && *dend == ',') std::sscanf(dend + 1, "%u,%u", &dlo, &dhi);
						const uint64_t dfl = Libs::Graphics::TraceWindow::g_flip.load();
						static std::atomic<uint32_t> s_dci {0};
						// Every 10th flip only (each sample synchronises the GPU), so long ranges stay usable.
						if (cprog.shader_hash == dh && dfl >= dlo && dfl <= dhi && (dfl % 10) == 0 && texture != nil &&
						    texture.textureType == MTLTextureType2D && texture.storageMode == MTLStorageModeShared && s_dci.fetch_add(1) < 3000) {
							MetalContext::Instance().CommitCommandBuffer(true);
							const size_t bppd = BytesPerPixel(texture.pixelFormat);
							if (bppd != 0 && texture.width * texture.height <= 4096u * 4096u) {
								std::vector<uint8_t> pix(texture.width * texture.height * bppd);
								[texture getBytes:pix.data() bytesPerRow:texture.width * bppd
								       fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height) mipmapLevel:0];
								double sum[4] = {0, 0, 0, 0};
								const size_t npx = texture.width * texture.height;
								for (size_t i = 0; i < npx; i += 7) for (size_t c = 0; c < std::min<size_t>(bppd, 4); ++c) sum[c] += pix[i * bppd + c];
								const double cnt = static_cast<double>((npx + 6) / 7);
								std::fprintf(stderr, "[CsImgDump] flip=%llu res=%u addr=0x%llx %lux%lu mtl=%lu storage=%d mean=%.1f,%.1f,%.1f,%.1f\n",
								             (unsigned long long)dfl, res, (unsigned long long)addr, (unsigned long)texture.width,
								             (unsigned long)texture.height, (unsigned long)texture.pixelFormat, storage ? 1 : 0,
								             sum[0] / cnt, sum[1] / cnt, sum[2] / cnt, sum[3] / cnt);
								static std::atomic<uint32_t> s_dci_ppm {0};
								if (bppd == 4 && texture.width >= 256 && (sum[0] / cnt > 120.0 && sum[1] / cnt < 60.0) && s_dci_ppm.fetch_add(1) < 12) {
									char dpath[128];
									std::snprintf(dpath, sizeof(dpath), "/tmp/fix6/csimg_%llu_%u_%llx.ppm", (unsigned long long)dfl, res, (unsigned long long)addr);
									if (FILE* f = std::fopen(dpath, "wb")) {
										std::fprintf(f, "P6\n%lu %lu\n255\n", (unsigned long)texture.width, (unsigned long)texture.height);
										for (size_t i = 0; i < pix.size(); i += 4) std::fwrite(&pix[i], 1, 3, f);
										std::fclose(f);
									}
								}
							}
						}
					}
					if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
						std::fprintf(stderr, "[CsImgBind] hash=0x%016llx slot=%u res=%u addr=0x%llx T#=%ux%u tfmt=%u tile=%u base_lvl=%u last_lvl=%u type=%lu fmt=%lu usage=%lu storage=%lu %lux%lu storage_img=%d\n",
						             (unsigned long long)cprog.shader_hash, slot, res, (unsigned long long)addr, w, h,
						             (unsigned)tex.Format(), (unsigned)tex.TileMode(),
						             (unsigned)tex.BaseLevel(), (unsigned)tex.LastLevel(),
						             (unsigned long)texture.textureType, (unsigned long)texture.pixelFormat,
						             (unsigned long)texture.usage, (unsigned long)texture.storageMode,
						             (unsigned long)texture.width, (unsigned long)texture.height,
						             ShaderRecompiler::IR::ImageBindingResourceClass(binding.kind) == ShaderRecompiler::IR::ImageResourceClass::Storage ? 1 : 0);
					}
					if (KYTY_ENV("KYTY_TRACE_CSIMG") != nullptr && s_cs_img_log.fetch_add(1) < 40) {
						std::fprintf(stderr, "[CsImg] slot=%u addr=0x%llx %ux%u fmt=%u storage=%d obj=%p id=%llx\n", slot,
						             (unsigned long long)addr, w, h, (unsigned)tex.Format(), storage ? 1 : 0, (__bridge void*)texture,
						             (unsigned long long)[texture gpuResourceID]._impl);
					}
				}
			}
		}
		// Native MSL: every declared image slot (64 + resource) and sampler slot (128 + i) must hold a valid object.
		// A null handle makes the sampled value garbage or zero (validation: "Null texture access"), so unbound
		// slots get a zero-filled texture of the declared type and a default sampler.
		if (compute_info.stage.program && compute_info.stage.program->native_msl) {
			const auto& cprog_n = *compute_info.stage.program;
			static id<MTLSamplerState> s_native_samp = nil;
			if (s_native_samp == nil) {
				MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
				sd.minFilter = MTLSamplerMinMagFilterLinear;
				sd.magFilter = MTLSamplerMinMagFilterLinear;
				sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
				sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
				sd.supportArgumentBuffers = YES;
				s_native_samp = [MetalContext::Instance().GetDevice() newSamplerStateWithDescriptor:sd];
			}
			for (const auto& binding: cprog_n.bindings.descriptors) {
				const auto kd = static_cast<uint32_t>(binding.kind);
				const bool is_img_n = kd >= ShaderRecompiler::IR::FirstImageBinding &&
				                      kd < static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers);
				if (is_img_n) {
					const bool storage_n = kd >= ShaderRecompiler::IR::FirstStorageImageBinding;
					for (uint32_t res: binding.resources) {
						const uint32_t slot_n = 64u + res;
						if (slot_n < 128 && arg_ptrs[slot_n] == 0 && res < cprog_n.info.images.size()) {
                            if(compute_info.fixed_group_z!=UINT32_MAX && storage_n) {
                                const auto& snap=*compute_info.stage.resources;
                                EXIT_IF(res>=snap.images.size());
                                const auto& d=snap.images[res].dwords;
                                ShaderTextureResource t{};std::copy_n(d.begin(),8,t.fields);
                                if(!t.IsNull())EXIT("specialized Z slab missing non-null output image: z=%u res=%u addr=%llx\n",
                                    compute_info.fixed_group_z,res,(unsigned long long)t.Base40());
                            }
							NoteFallback("unbound compute image slot (zero texture)", static_cast<uint32_t>(cprog_n.shader_hash),
							             static_cast<uint32_t>(cprog_n.shader_hash >> 32), res);
							if (id<MTLTexture> nt = NullImageFor(cprog_n.info.images[res], storage_n)) {
								arg_ptrs[slot_n] = [nt gpuResourceID]._impl;
								cs_residency.push_back(nt);
                                if(atmosphere_trace && atmosphere_bindings.size()<64) {
                                    ShaderTextureResource d{};
                                    if(compute_info.stage.resources && res<compute_info.stage.resources->images.size())
                                        std::copy_n(compute_info.stage.resources->images[res].dwords.begin(),8,d.fields);
                                    atmosphere_bindings.push_back({res,d.Base40(),d,nt,storage_n,cprog_n.info.images[res].written,"fallback"});
                                }
							}
						}
					}
				} else if (binding.kind == ShaderRecompiler::IR::DescriptorBindingKind::Samplers && s_native_samp != nil) {
					for (uint32_t i = 0; i < 32u; ++i) {
						if (arg_ptrs[128u + i] == 0) {
							id<MTLSamplerState> sampler = StageSampler(compute_info.stage, i);
							if (sampler == nil) sampler = s_native_samp;
							arg_ptrs[128u + i] = [sampler gpuResourceID]._impl;
						}
					}
				}
			}
		}
		// Unbound compute slots: same defaults as the graphics path (white texture, linear sampler).
		if (compute_info.stage.program) {
			static dispatch_once_t s_cs_def_once;
			static id<MTLTexture> s_cs_def_tex = nil;
			static id<MTLSamplerState> s_cs_def_samp = nil;
			dispatch_once(&s_cs_def_once, ^{
				id<MTLDevice> dev = MetalContext::Instance().GetDevice();
				if (dev) {
					MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
					                                                                              width:4 height:4 mipmapped:NO];
					td.usage = MTLTextureUsageShaderRead;
					td.storageMode = MTLStorageModeShared;
					s_cs_def_tex = KytyNewTexture(dev, td, __LINE__);
					uint32_t white[16];
					for (int i = 0; i < 16; i++) white[i] = 0xFFFFFFFF;
					[s_cs_def_tex replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:white bytesPerRow:16];
					MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
					sd.minFilter = MTLSamplerMinMagFilterLinear;
					sd.magFilter = MTLSamplerMinMagFilterLinear;
					sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
					sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
					s_cs_def_samp = [dev newSamplerStateWithDescriptor:sd];
				}
			});
			const uint64_t def_tex = s_cs_def_tex ? [s_cs_def_tex gpuResourceID]._impl : 0;
			const uint64_t def_samp = s_cs_def_samp ? [s_cs_def_samp gpuResourceID]._impl : 0;
			for (const auto& binding: compute_info.stage.program->bindings.descriptors) {
				const auto kind = static_cast<uint32_t>(binding.kind);
				const bool is_img = kind >= ShaderRecompiler::IR::FirstImageBinding &&
				                    kind < static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers);
				const bool is_samp = kind == static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers);
				if (!is_img && !is_samp) continue;
				for (size_t r = 0; r < binding.resources.size(); ++r) {
					const uint32_t slot = ShaderRecompiler::IR::NativeBinding(compute_info.stage.program->stage, binding.kind) +
					                      static_cast<uint32_t>(r);
					if (slot < 256 && arg_ptrs[slot] == 0) {
						arg_ptrs[slot] = is_img ? def_tex : def_samp;
					}
				}
			}
		}
		// Native MSL uses the fixed slot table assembled above, including sampler states,
		// mip views, the flattened SRT and GDS. Reconstructing a SPIRV-Cross argument
		// buffer here would discard these bindings and resolve storage images twice.
		const bool cs_argenc_here = compute_info.stage.program != nullptr &&
		                            !compute_info.stage.program->native_msl &&
		                            KYTY_ENV("KYTY_CS_ARGENC_OFF") == nullptr;
		bool cs_encoder_used = false; // buffer 0 must be bound exactly once: by the encoder or by the bytes
		if (cs_argenc_here) {
			id<MTLFunction> fn = MetalShaderManager::Instance().GetFunction(compute_info.stage.program->shader_hash);
			if (fn != nil && ShaderHasArgumentBuffer0(compute_info.stage.program->shader_hash)) {
				static std::unordered_map<uint64_t, id<MTLArgumentEncoder>> s_argenc;
				id<MTLArgumentEncoder> ae = nil;
				auto it = s_argenc.find(compute_info.stage.program->shader_hash);
				if (it != s_argenc.end()) {
					ae = it->second;
				} else {
					ae = [fn newArgumentEncoderWithBufferIndex:0];
					s_argenc[compute_info.stage.program->shader_hash] = ae;
				}
				id<MTLDevice> dev = MetalContext::Instance().GetDevice();
				id<MTLBuffer> argbuf = KytyNewBuffer(dev, ae.encodedLength, MTLResourceStorageModeShared, __LINE__);
				std::memset([argbuf contents], 0, ae.encodedLength);
				[ae setArgumentBuffer:argbuf offset:0];
				// KYTY_SPVC_ABI: compute ids come from the same per-shader layout as the graphics stages.
				static const bool s_spvc_abi_cs = KYTY_ENV("KYTY_SPVC_ABI") != nullptr;
				const bool cs_abi = s_spvc_abi_cs;
				const auto cs_layout = cs_abi ? Libs::Graphics::Metal::ComputeSpvcAbiLayout(compute_info.stage.program->bindings,
				                                                                            compute_info.stage.program->stage)
				                              : Libs::Graphics::Metal::SpvcAbiLayout {};
				const uint32_t cs_buf_base = cs_abi ? cs_layout.BaseOf(ShaderRecompiler::IR::DescriptorBindingKind::Buffers) : 0u;
				if (compute_info.stage.resources) {
					// Buffers: bind by argument index (the buffer index used by the shader's [[id(N)]]).
					const auto& bsnap = *compute_info.stage.resources;
					for (size_t b = 0; b < bsnap.buffers.size() && b < 64; ++b) {
						const auto& balloc = cs_buffers[b];
						if (!balloc.IsValid()) continue;
						const size_t bsize = std::min<size_t>(sizes[b] != 0 ? sizes[b] : 4096, balloc.size);
						if (balloc.gpu_addr != 0 && balloc.buffer != nil) {
							[ae setBuffer:balloc.buffer offset:balloc.offset atIndex:static_cast<NSUInteger>(cs_buf_base + b)];
							if (id<MTLComputeCommandEncoder> uenc = MetalContext::Instance().GetActiveComputeEncoder()) {
								[uenc useResource:balloc.buffer usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
							}
						}
						if (balloc.buffer.contents != nullptr && KYTY_ENV("KYTY_CS_PROBE") != nullptr && KYTY_ENV("KYTY_PROBE_HASH") != nullptr &&
						    std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) == compute_info.stage.program->shader_hash) {
							const uint32_t* w = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([balloc.buffer contents]) + balloc.offset);
							size_t nz = 0;
							const size_t n = bsize / 4;
							for (size_t i = 0; i < n; ++i) nz += w[i] != 0;
							const auto& desc = bsnap.buffers[b];
							const uint64_t baddr = (uint64_t(desc.dwords[1] & 0xffff) << 32) | desc.dwords[0];
							std::fprintf(stderr, "[CsIn] buf%zu guest=0x%llx size=%zu nonzero_dwords=%zu/%zu first:", b,
							             (unsigned long long)baddr, bsize, nz, n);
							for (size_t i = 0; i < 8 && i < n; ++i) std::fprintf(stderr, " %08x", w[i]);
							std::fprintf(stderr, "\n");
						}
					}
					for (const auto& b: compute_info.stage.program->bindings.descriptors) {
						const auto kd = static_cast<uint32_t>(b.kind);
						if (kd < ShaderRecompiler::IR::FirstImageBinding ||
						    kd >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) {
							continue;
						}
						for (size_t r = 0; r < b.resources.size(); ++r) {
							const uint32_t res = b.resources[r];
							if (res >= compute_info.stage.resources->images.size()) continue;
							const auto& d = compute_info.stage.resources->images[res];
							ShaderTextureResource tx {};
							for (size_t f = 0; f < 8; ++f) tx.fields[f] = d.dwords[f];
							const uint32_t w = static_cast<uint32_t>(tx.Width5()) + 1u;
							const uint32_t h = static_cast<uint32_t>(tx.Height5()) + 1u;
							const auto& cprog = *compute_info.stage.program;
							id<MTLTexture> tt=ConstantSampledVolume(res<cprog.info.images.size()?&cprog.info.images[res]:nullptr,tx);
                            if(tt==nil)tt=ConstantComputeCube(cprog,res,tx);
							if (tt == nil) tt = ComputeGuestImageFor(cprog, res, tx, w, h, tx.Base40());
							if (tt == nil && KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
								std::fprintf(stderr, "[CsNullImg] hash=0x%016llx res=%u kind=%u addr=0x%llx %ux%u\n",
								             (unsigned long long)compute_info.stage.program->shader_hash, res,
								             static_cast<uint32_t>(b.kind), (unsigned long long)tx.Base40(), w, h);
							}
							if (tt == nil) continue;
							if (ShaderRecompiler::IR::ImageBindingResourceClass(b.kind) == ShaderRecompiler::IR::ImageResourceClass::Storage) {
								RegisterComputeWrittenImage(tx.Base40(), (__bridge void*)tt);
							}
							const uint32_t slot = cs_abi ? cs_layout.BaseOf(b.kind) + static_cast<uint32_t>(r)
							    : ShaderRecompiler::IR::NativeBinding(compute_info.stage.program->stage, b.kind) +
							          static_cast<uint32_t>(r);
							tt = ConformToDeclaredArray(tt, res < compute_info.stage.program->info.images.size() &&
							    compute_info.stage.program->info.images[res].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray);
							[ae setTexture:tt atIndex:slot];
							if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
								std::fprintf(stderr, "[CsImg] hash=0x%016llx slot=%u res=%u addr=0x%llx type=%lu fmt=%lu usage=%lu storage=%lu %lux%lu tex=%p\n",
								             (unsigned long long)compute_info.stage.program->shader_hash, slot, res,
								             (unsigned long long)tx.Base40(), (unsigned long)tt.textureType, (unsigned long)tt.pixelFormat,
								             (unsigned long)tt.usage, (unsigned long)tt.storageMode, (unsigned long)tt.width,
								             (unsigned long)tt.height, (__bridge void*)tt);
							}
							// The texture encoded here must be resident for this dispatch, whichever factory made it.
							if (id<MTLComputeCommandEncoder> uenc = MetalContext::Instance().GetActiveComputeEncoder()) {
								[uenc useResource:tt usage:ResidencyUsage(tt)];
							}
						}
					}
				}
				MetalDrawExecutor::Instance().SetComputeBuffer(argbuf, 0, 0);
				cs_encoder_used = true;
				std::fprintf(stderr, "[CsArgEnc] encodedLength=%lu slot33 via encoder\n", (unsigned long)ae.encodedLength);
			}
		}
        if(packet_mode){
            // Every actual bound image is retained, including swizzled
            // views, zero textures and parent allocations. Check the final
            // native slot IDs instead of assuming descriptor factories
            // returned the expected resource.
            const auto& prog=*compute_info.stage.program;
            for(size_t r=0;r<prog.info.images.size();++r){
                const uint64_t actual=arg_ptrs[64+r];
                id<MTLTexture> matched=nil;
                for(id<MTLResource> resource:cs_residency)
                    if([resource conformsToProtocol:@protocol(MTLTexture)] &&
                       ((id<MTLTexture>)resource).gpuResourceID._impl==actual){
                        matched=(id<MTLTexture>)resource;break;
                    }
                const bool write=prog.info.images[r].written || prog.info.images[r].resource_class==ShaderRecompiler::IR::ImageResourceClass::Storage;
                native_packet.Access(TextureStorageAccess(matched,write));
            }
            // Buffer pointers are exactly the post-snapshot allocations.
            for(size_t r=0;r<prog.info.buffers.size();++r)
                if(arg_ptrs[r] && (!cs_buffers[r].IsValid() || arg_ptrs[r]!=cs_buffers[r].gpu_addr))
                    native_packet.complete=false;
            if(arg_ptrs[161]||arg_ptrs[162])native_packet.complete=false;
        }
		if (!cs_encoder_used) {
			// Native MSL kernels whose encoder branch did not run still need buffer 0 bound; without
			// it Metal drops the dispatch (validation: missing Buffer binding at index 0 for ab).
			bind_bytes(arg_ptrs,sizeof(arg_ptrs),0);
		}
		if (KYTY_ENV("KYTY_CS_PROBE") != nullptr && compute_info.stage.program != nullptr &&
		    KYTY_ENV("KYTY_PROBE_HASH") != nullptr &&
		    std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) == compute_info.stage.program->shader_hash) {
			std::fprintf(stderr, "[CsArg] slot33=%llu slot49=%llu slot104=%llu\n", (unsigned long long)arg_ptrs[33],
			             (unsigned long long)arg_ptrs[49], (unsigned long long)arg_ptrs[104]);
		}

	// KYTY_CS_PROBE debug: bind a zeroed counter at buffer 26 and report how many threads ran.
		const bool cs_probe_here = KYTY_ENV("KYTY_CS_PROBE") != nullptr && compute_info.stage.program != nullptr &&
		                           KYTY_ENV("KYTY_PROBE_HASH") != nullptr &&
		                           std::strtoull(KYTY_ENV("KYTY_PROBE_HASH"), nullptr, 0) ==
		                               compute_info.stage.program->shader_hash;
		id<MTLBuffer> cs_dbg = nil;
		id<MTLTexture> cs_tex = nil;
		if (cs_probe_here && compute_info.stage.program != nullptr) {
			for (const auto& b: compute_info.stage.program->bindings.descriptors) {
				std::string rs;
				for (size_t r = 0; r < b.resources.size(); ++r) {
					const uint32_t res = b.resources[r];
					uint32_t dims = 0;
					if (compute_info.stage.resources && res < compute_info.stage.resources->images.size()) {
						const auto& dd = compute_info.stage.resources->images[res];
						ShaderTextureResource tt {};
						for (size_t f = 0; f < 8; ++f) tt.fields[f] = dd.dwords[f];
						dims = (static_cast<uint32_t>(tt.Width5()) + 1u) * 1000u + (static_cast<uint32_t>(tt.Height5()) + 1u);
					}
					rs += " res" + std::to_string(res) + "(" + std::to_string(dims) + ")->slot" +
					      std::to_string(ShaderRecompiler::IR::NativeBinding(compute_info.stage.program->stage, b.kind) + static_cast<uint32_t>(r));
				}
				std::fprintf(stderr, "[CsDesc] kind=%u n=%zu%s\n", static_cast<uint32_t>(b.kind), b.resources.size(), rs.c_str());
			}
		}
		if (cs_probe_here && compute_info.stage.program != nullptr) {
			for (const auto& b: compute_info.stage.program->bindings.descriptors) {
				const auto kd = static_cast<uint32_t>(b.kind);
				if (kd < ShaderRecompiler::IR::FirstStorageImageBinding || kd >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers) || b.resources.empty()) continue;
				const uint32_t res0 = b.resources[0];
				if (compute_info.stage.resources && res0 < compute_info.stage.resources->images.size()) {
					const auto& d0 = compute_info.stage.resources->images[res0];
					ShaderTextureResource t0 {};
					for (size_t f = 0; f < 8; ++f) t0.fields[f] = d0.dwords[f];
					cs_tex = ComputeGuestImage(t0, static_cast<uint32_t>(t0.Width5()) + 1u, static_cast<uint32_t>(t0.Height5()) + 1u, t0.Base40());
				}
				break;
			}
		}
		if (cs_probe_here) {
			id<MTLDevice> dev = MetalContext::Instance().GetDevice();
			cs_dbg = KytyNewBuffer(dev, 65536, MTLResourceStorageModeShared, __LINE__);
			{
				uint32_t* init = static_cast<uint32_t*>([cs_dbg contents]);
				for (size_t i = 0; i < 16384; ++i) init[i] = 0xDEADBEEFu;
				init[0] = 0;
			}
			MetalDrawExecutor::Instance().SetComputeBuffer(cs_dbg, 0, 26);
			// Residency test: mark every storage texture of this dispatch resident on the active compute encoder.
			if (id<MTLComputeCommandEncoder> enc = MetalContext::Instance().GetActiveComputeEncoder()) {
				for (const auto& b: compute_info.stage.program->bindings.descriptors) {
					const auto kd = static_cast<uint32_t>(b.kind);
					if (kd < ShaderRecompiler::IR::FirstStorageImageBinding ||
					    kd >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers)) {
						continue;
					}
					for (uint32_t res: b.resources) {
						if (compute_info.stage.resources && res < compute_info.stage.resources->images.size()) {
							const auto& d = compute_info.stage.resources->images[res];
							ShaderTextureResource tx {};
							for (size_t f = 0; f < 8; ++f) tx.fields[f] = d.dwords[f];
							const uint32_t w = static_cast<uint32_t>(tx.Width5()) + 1u;
							const uint32_t h = static_cast<uint32_t>(tx.Height5()) + 1u;
							if (id<MTLTexture> tt = ComputeGuestImage(tx, w, h, tx.Base40())) {
								if (ShaderRecompiler::IR::ImageBindingResourceClass(b.kind) == ShaderRecompiler::IR::ImageResourceClass::Storage) {
									RegisterComputeWrittenImage(tx.Base40(), (__bridge void*)tt);
								}
								[enc useResource:tt usage:ResidencyUsage(tt)];
							}
						}
					}
				}
				std::fprintf(stderr, "[CsDbg] residency marked on active compute encoder %p\n", (__bridge void*)enc);
			} else {
				std::fprintf(stderr, "[CsDbg] NO active compute encoder before dispatch\n");
			}
			std::fprintf(stderr, "[CsDbg] pipeline bound, groups=%u,%u,%u local=%u,%u,%u\n", thread_group_x,
			             thread_group_y, thread_group_z, tg_w, tg_h, tg_d);
		}
	// Residency must be applied after binding: cs_residency is filled while the buffers and images are
	// collected, so the earlier loop (before binding) ran on an empty list and nothing was resident.
	if (compute_pass_ok) {
		if (packet_mode || MetalContext::Instance().GetActiveComputeEncoder()) {
            auto renc=MetalContext::Instance().GetActiveComputeEncoder();
			size_t tex_n = 0;
			for (id<MTLResource> r: cs_residency) {
				bind_resource(r,ResidencyUsage(r));
			}
			if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
				for (id<MTLResource> r: cs_residency) {
					if ([r conformsToProtocol:@protocol(MTLTexture)]) ++tex_n;
				}
			}
			if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr && compute_info.stage.program != nullptr &&
			    compute_info.stage.program->shader_hash == 0xb3300709113f5521ull) {
				static std::atomic<uint32_t> s_res_log {0};
				if (s_res_log.fetch_add(1) < 6) {
					std::fprintf(stderr, "[CsResident] composite: %zu resources, %zu textures made resident on encoder %p\n",
					             cs_residency.size(), tex_n, (__bridge void*)renc);
				}
			}
		}
	}
	// KYTY_MSL_NAN_TRACE=<compute hash>: the kernel was emitted with a debug buffer at index 28 and records the smallest (id * 2 + half) of its
	// NaN float results there (MslEmitter.cpp, [NanId] lines at compile time give the id -> IR instruction map).
	id<MTLBuffer> nan_dbg = nil;
	if (NanTraceCs(cs_hash)) {
		static id<MTLBuffer> s_nan_dbg = nil;
		if (s_nan_dbg == nil) s_nan_dbg = [MetalContext::Instance().GetDevice() newBufferWithLength:16 options:MTLResourceStorageModeShared];
		auto* d = static_cast<uint32_t*>(s_nan_dbg.contents);
		d[0] = 0xffffffffu;
		d[1] = 0u;
		MetalDrawExecutor::Instance().SetComputeBuffer(s_nan_dbg, 0, 28);
		nan_dbg = s_nan_dbg;
	}
	if (word_trace.id != 0 && compute_pass_ok) {
		const uint64_t sequence = word_trace.id;
		id<MTLCommandBuffer> dispatch_command = MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().RequireHostCompletionForLabelTail();
		[dispatch_command addCompletedHandler:^(id<MTLCommandBuffer> done) {
			std::fprintf(stderr, "[CsWordDone] id=%llu status=%lu gpu_ms=%.2f\n",
			             (unsigned long long)sequence, (unsigned long)done.status,
			             1000.0 * (done.GPUEndTime - done.GPUStartTime));
		}];
	}
    if(packet_mode && !compute_executor.EncodeNativePacket(native_packet)){
        // Do not discard the dispatch if the optional admission fails.
        if(!compute_executor.BeginComputePass())EXIT("native packet failed to acquire serial encoder\n");
        auto enc=MetalContext::Instance().GetActiveComputeEncoder();
        EXIT_IF(!enc);native_packet.Encode(enc);compute_executor.SetComputePipeline(pstate);
    }
	if (indirect_args) {
		MetalDrawExecutor::Instance().DispatchIndirect(indirect_args, 0, host_w, host_h, host_d);
	} else {
		MetalDrawExecutor::Instance().Dispatch(thread_group_x, thread_group_y, thread_group_z, host_w, host_h, host_d);
	}
	if (nan_dbg != nil && PassTraceActive()) {
		(void)MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().CommitCommandBuffer(true);
		const uint32_t code = static_cast<const uint32_t*>(nan_dbg.contents)[0];
		if (code == 0xffffffffu) {
			std::fprintf(stderr, "[NanTrace] cs=0x%016llx groups=%ux%ux%u: no NaN float result\n", (unsigned long long)cs_hash,
			             thread_group_x, thread_group_y, thread_group_z);
		} else {
			std::fprintf(stderr, "[NanTrace] cs=0x%016llx groups=%ux%ux%u: first NaN float result v%u%s (see the [NanId] line of this id)\n",
			             (unsigned long long)cs_hash, thread_group_x, thread_group_y, thread_group_z, code >> 1, (code & 1u) != 0 ? "_h" : "");
		}
	}
	if (volume_output && compute_pass_ok) {
		profiled_volume_writers.insert(cs_hash);
		(void)MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().CommitCommandBuffer(true);
		std::fprintf(stderr, "[%s] hash=%016llx groups=%u,%u,%u",
		             volume_output.textureType == MTLTextureType3D ? "VolumeWriter" : "MipSamples", (unsigned long long)cs_hash,
		             thread_group_x, thread_group_y, thread_group_z);
		if (volume_output.textureType == MTLTextureType3D) {
			DumpVolumeColumn(volume_output);
		} else {
			for (NSUInteger level = 0; level < volume_output.mipmapLevelCount; ++level) {
				const NSUInteger w = std::max<NSUInteger>(1, volume_output.width >> level);
				const NSUInteger h = std::max<NSUInteger>(1, volume_output.height >> level);
				std::fprintf(stderr, " mip%lu=", (unsigned long)level);
				for (unsigned row: {1u, 4u, 7u}) {
					uint16_t bits = 0;
					[volume_output getBytes:&bits bytesPerRow:2 fromRegion:MTLRegionMake2D(w / 2, h * row / 8, 1, 1) mipmapLevel:level];
					std::fprintf(stderr, "%g,", DumpHalfToFloat(bits));
				}
			}
			std::fputc('\n', stderr);
		}
		uint32_t functions[ShaderRecompiler::Msl::SamplerCount] {};
		FillSamplerComparisons(compute_info.stage, functions);
		const auto& samplers = compute_info.stage.program->info.samplers;
		for (size_t i = 0; i < std::min<size_t>(samplers.size(), std::size(functions)); ++i) {
			if (samplers[i].depth_compare) std::fprintf(stderr, "[DepthCompare] hash=%016llx sampler=%zu func=%u\n",
			                                           (unsigned long long)cs_hash, i, functions[i]);
		}
		const auto& words = compute_info.stage.resources->flattened_srt;
		std::fprintf(stderr, "[VolumeConstants] hash=%016llx words:", (unsigned long long)cs_hash);
		for (size_t i = 0; i < std::min<size_t>(words.size(), 128); ++i) std::fprintf(stderr, " %08x", words[i]);
		std::fputc('\n', stderr);
	}
	s_trace_gcs_hash = compute_info.stage.program != nullptr ? compute_info.stage.program->guest_hash : 0ull;
	PassTraceReport(compute_info.stage.program != nullptr ? compute_info.stage.program->shader_hash : 0ull,
	                thread_group_x, thread_group_y, thread_group_z, tg_w, tg_h, tg_d, indirect_args);
	// KYTY_PASS_TRACE_CSBUF=1 (with KYTY_PASS_TRACE_CS=<hash>): the first 48 dwords of every buffer the traced kernel reads or writes,
	// read after the dispatch (the exposure the tone mapper uses lives in such a buffer).
	if (PassTraceCsBuffers()) {
		// A buffer-only kernel returns early from PassTraceReport. Split-op mode
		// may also have committed without waiting. Fence the queue explicitly,
		// and inspect the actual bound allocation (possibly an upload snapshot).
		(void)MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().CommitCommandBuffer(true);
		std::fprintf(stderr, "[PassTrace] CSBUF AFTER cs=0x%016llx groups=%ux%ux%u local=%ux%ux%u\n",
		             (unsigned long long)cs_hash, thread_group_x, thread_group_y, thread_group_z, tg_w, tg_h, tg_d);
		for (size_t bi = 0; bi < cs_buffers.size(); ++bi) {
			const auto& a = cs_buffers[bi];
			if (a.buffer == nil || a.buffer.contents == nullptr || a.offset > a.buffer.length) continue;
			const uint32_t* dw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(a.buffer.contents) + a.offset);
			const size_t n = std::min<size_t>(48, std::min<uint64_t>(a.size, a.buffer.length - a.offset) / 4);
			std::string text;
			for (size_t k = 0; k < n; ++k) {
				float f;
				std::memcpy(&f, &dw[k], 4);
				char t[40];
				std::snprintf(t, sizeof(t), " %08x(%g)", dw[k], f);
				text += t;
			}
			std::fprintf(stderr, "[PassTrace]   CSBUF b%zu size=%llu:%s\n", bi, static_cast<unsigned long long>(a.size), text.c_str());
		}
	}
		if (compute_pass_ok && cs_hash == 0x0cf7218b746c22e4ull && !cs_encoder_used) ProbeSkinUpload(cs_buffers);
		if (cs_probe_here) {
			MetalContext::Instance().CommitCommandBuffer(true);
			if (indirect_args) {
				MetalContext::Instance().WaitUntilIdle();
				const auto* groups = static_cast<const uint32_t*>(indirect_args.contents);
				thread_group_x = groups[0]; thread_group_y = groups[1]; thread_group_z = groups[2];
			}
			const uint32_t* dbg = static_cast<const uint32_t*>([cs_dbg contents]);
			const char* trace_flip_env = KYTY_ENV("KYTY_CS_TRACE_FLIP");
			const bool trace_flip_ok = trace_flip_env == nullptr ||
			    Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed) == std::strtoull(trace_flip_env, nullptr, 0);
			if (KYTY_ENV("KYTY_CS_TRACE_FILE") != nullptr && trace_flip_ok) {
				if (FILE* tf = std::fopen(KYTY_ENV("KYTY_CS_TRACE_FILE"), "w")) {
					for (size_t i = 1; i < 16384; ++i) {
						if (dbg[i] != 0xDEADBEEFu) std::fprintf(tf, "%zu 0x%08x\n", i, dbg[i]);
					}
					std::fclose(tf);
				}
			}
			const uint64_t expected = uint64_t(thread_group_x) * thread_group_y * thread_group_z * tg_w * tg_h * tg_d;
			std::fprintf(stderr, "[CsDbg] dbg0=%u expected=%llu dims(shader)=%ux%ux%u texture(obj)=%lux%lux%lu type=%ld fmt=%lu usage=%lu storage=%ld\n", dbg[0], (unsigned long long)expected, dbg[1], dbg[2], dbg[3], (unsigned long)[cs_tex width], (unsigned long)[cs_tex height], (unsigned long)[cs_tex depth], (long)[cs_tex textureType], (unsigned long)[cs_tex pixelFormat], (unsigned long)[cs_tex usage], (long)[cs_tex storageMode]);
		}
		if (KYTY_ENV("KYTY_TRACE_CSIMG") != nullptr) {
			static std::atomic<uint32_t> s_cs_disp_log {0};
			if (s_cs_disp_log.fetch_add(1) < 20) {
				std::fprintf(stderr, "[CsDispatch] groups=%u,%u,%u local=%u,%u,%u\n", thread_group_x,
				             thread_group_y, thread_group_z, tg_w, tg_h, tg_d);
			}
		}
		if (KYTY_ENV("KYTY_CS_READBACK") != nullptr && compute_info.stage.program != nullptr) {
			static bool s_cs_rb_done = false;
			if (!s_cs_rb_done) {
				// First storage image of this dispatch: commit and wait, then dump it.
				id<MTLTexture> storage_tex = nil;
				for (const auto& binding: compute_info.stage.program->bindings.descriptors) {
					const auto kind = static_cast<uint32_t>(binding.kind);
					if (kind < ShaderRecompiler::IR::FirstStorageImageBinding ||
					    kind >= static_cast<uint32_t>(ShaderRecompiler::IR::DescriptorBindingKind::Samplers) ||
					    binding.resources.empty()) {
						continue;
					}
					const uint32_t res = binding.resources[0];
					if (compute_info.stage.resources && res < compute_info.stage.resources->images.size()) {
						const auto& d = compute_info.stage.resources->images[res];
						ShaderTextureResource tex {};
						for (size_t f = 0; f < 8; ++f) tex.fields[f] = d.dwords[f];
						const uint32_t w = static_cast<uint32_t>(tex.Width5()) + 1u;
						const uint32_t h = static_cast<uint32_t>(tex.Height5()) + 1u;
						storage_tex = ComputeGuestImage(tex, w, h, tex.Base40());
					}
					break;
				}
				if (storage_tex != nil) {
					s_cs_rb_done = true;
					MetalContext::Instance().CommitCommandBuffer(true);
					std::fprintf(stderr, "[CsReadbackObj] obj=%p\n", (__bridge void*)storage_tex);
					std::fprintf(stderr, "[CsReadback] hash=0x%016llx tex %lux%lu fmt=%lu\n",
					             (unsigned long long)compute_info.stage.program->shader_hash,
					             (unsigned long)[storage_tex width], (unsigned long)[storage_tex height],
					             (unsigned long)[storage_tex pixelFormat]);
					if (storage_tex.textureType == MTLTextureType3D) {
						const NSUInteger tw = storage_tex.width, th = storage_tex.height, td_ = storage_tex.depth;
						const size_t bpp = BytesPerPixel(storage_tex.pixelFormat) ? BytesPerPixel(storage_tex.pixelFormat) : 4;
						std::vector<uint8_t> buf(tw * th * td_ * bpp, 0);
						[storage_tex getBytes:buf.data() bytesPerRow:tw * bpp bytesPerImage:tw * th * bpp
						           fromRegion:MTLRegionMake3D(0, 0, 0, tw, th, td_) mipmapLevel:0 slice:0];
						size_t nz = 0;
						for (uint8_t v : buf) nz += v != 0;
						std::fprintf(stderr, "[CsReadback3D] %lux%lux%lu bpp=%zu nonzero_bytes=%zu/%zu\n",
						             (unsigned long)tw, (unsigned long)th, (unsigned long)td_, bpp, nz, buf.size());
					} else {
						MetalPresenter::Instance().DumpTextureToPpm((__bridge void*)storage_tex, "/tmp/cs_out.ppm");
					}
				}
			}
		}
        if(atmosphere_trace && compute_pass_ok) {
            TraceAtmosWriters(compute_info.stage,atmosphere_bindings,thread_group_x,thread_group_y,thread_group_z,host_w,host_h,host_d,indirect_args!=nil);
            TraceSkyWriter(compute_info.stage,atmosphere_bindings,thread_group_x,thread_group_y,thread_group_z,host_w,host_h,host_d,indirect_args!=nil);
        }
	}
}

void MetalRenderer::DispatchIndirect(uint64_t submit_id, const HW::Context& context, const HW::Shader& sh_ctx,
                                     PipelineCache& pipeline_cache, uint64_t args_addr,
                                     uint32_t mode) {
	if (args_addr == 0 || (args_addr & 3u) != 0) return;
	DispatchCompute(submit_id, context, sh_ctx, pipeline_cache, 1, 1, 1, mode, args_addr);
}

} // namespace Libs::Graphics::Metal
