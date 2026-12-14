#include "graphics/host_gpu/metal/metalEnv.h"
#include "graphics/host_gpu/metal/metalQuadTessellation.h"
#include "graphics/host_gpu/metal/metalCompileStatus.h"
#include "graphics/host_gpu/metal/metalPipeline.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "graphics/host_gpu/metal/metalRenderer.h"
#include "graphics/host_gpu/metal/metalShaderCache.h"
#include "common/logging/log.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <future>
#include <chrono>

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

namespace Libs::Graphics::Metal {

uint32_t NativeColorTargetMask(const HW::Context& context) {
	static const uint32_t slot_count = [] {
		const char* value = KYTY_ENV("KYTY_MSL_MRT");
		return value && value[0] == '0' ? 1u : 8u; // Diagnostic A/B against the former RT0-only path.
	}();
	const uint32_t write_mask = context.GetRenderTargetMask() & context.GetShaderRegisters().m_cbShaderMask;
	uint32_t slots = 0;
	for (uint32_t i = 0; i < slot_count; ++i) {
		// Preserve RT0 for raster/depth-only draws whose color writes are disabled.
		if (context.GetRenderTarget(i).base.addr != 0 && (i == 0 || ((write_mask >> (i * 4u)) & 0xfu) != 0))
			slots |= 1u << i;
	}
	return slots;
}

void ConfigureNativeColorTarget(MetalRenderPipelineKey& key, const HW::Context& context,
                                uint32_t slot, MTLPixelFormat format) {
	if (slot >= key.color_targets.size()) return;
	auto& color = key.color_targets[slot];
	const auto& rt = context.GetRenderTarget(slot);
	const auto& bc = context.GetBlendControl(slot);
	color.pixel_format = format;
	color.write_mask = TranslateColorWriteMask(
	    ((context.GetRenderTargetMask() & context.GetShaderRegisters().m_cbShaderMask) >> (slot * 4u)) & 0xfu);
	color.blending_enabled = bc.enable && !rt.info.blend_bypass && color.write_mask != MTLColorWriteMaskNone;
	if (color.blending_enabled) {
		color.src_rgb = TranslateBlendFactor(bc.color_srcblend);
		color.dst_rgb = TranslateBlendFactor(bc.color_destblend);
		color.rgb_op = TranslateBlendOperation(bc.color_comb_fcn);
		color.src_alpha = TranslateBlendFactor(bc.separate_alpha_blend ? bc.alpha_srcblend : bc.color_srcblend);
		color.dst_alpha = TranslateBlendFactor(bc.separate_alpha_blend ? bc.alpha_destblend : bc.color_destblend);
		color.alpha_op = TranslateBlendOperation(bc.separate_alpha_blend ? bc.alpha_comb_fcn : bc.color_comb_fcn);
	}
	key.color_target_count = std::max(key.color_target_count, slot + 1u);
}

void MaskUnwrittenColorAttachments(MetalRenderPipelineKey& key, uint32_t color_export_mask) {
	static const bool log_exports = KYTY_ENV("KYTY_LOG_COLOR_EXPORTS") != nullptr;
	static std::atomic<uint32_t> logged {0};
	for (uint32_t i = 0; i < key.color_target_count && i < key.color_targets.size(); ++i) {
		auto& color = key.color_targets[i];
		if ((color_export_mask & (1u << i)) == 0) {
			if (log_exports && color.blending_enabled && logged.fetch_add(1) < 24)
				std::fprintf(stderr, "[ColorExports] ps=0x%016llx slot=%u exports=%x old_mask=%lu blend=%lu/%lu/%lu/%lu fmt=%lu\n",
				             (unsigned long long)key.fs_hash, i, color_export_mask, (unsigned long)color.write_mask,
				             (unsigned long)color.src_rgb, (unsigned long)color.dst_rgb,
				             (unsigned long)color.src_alpha, (unsigned long)color.dst_alpha, (unsigned long)color.pixel_format);
			color.write_mask = MTLColorWriteMaskNone;
		}
		if (color.write_mask == MTLColorWriteMaskNone) color.blending_enabled = false;
	}
}

bool MetalRenderPipelineKey::operator==(const MetalRenderPipelineKey& other) const noexcept {
	if (vs_hash != other.vs_hash || fs_hash != other.fs_hash ||
	    color_target_count != other.color_target_count ||
	    depth_format != other.depth_format || stencil_format != other.stencil_format ||
	    sample_count != other.sample_count || primitive_type != other.primitive_type ||
	    mesh_threads != other.mesh_threads || tess_topology!=other.tess_topology || tess_partitioning!=other.tess_partitioning) {
		return false;
	}
	for (uint32_t i = 0; i < color_target_count; ++i) {
		const auto& a = color_targets[i];
		const auto& b = other.color_targets[i];
		if (a.pixel_format != b.pixel_format || a.blending_enabled != b.blending_enabled ||
		    a.write_mask != b.write_mask || a.src_rgb != b.src_rgb || a.dst_rgb != b.dst_rgb ||
		    a.rgb_op != b.rgb_op || a.src_alpha != b.src_alpha || a.dst_alpha != b.dst_alpha ||
		    a.alpha_op != b.alpha_op) {
			return false;
		}
	}
	return true;
}

size_t MetalRenderPipelineKeyHash::operator()(const MetalRenderPipelineKey& k) const noexcept {
    // Hash every field participating in equality, including sample count
    // and blend/write state. Unused attachments remain irrelevant.
    size_t h=k.vs_hash;
    const auto mix=[&](uint64_t v){h^=v+0x9e3779b97f4a7c15ull+(h<<6)+(h>>2);};
    mix(k.fs_hash);mix(k.primitive_type);mix(k.tess_partitioning);mix(k.tess_topology);mix(k.mesh_threads);
    mix(k.depth_format);mix(k.stencil_format);mix(k.sample_count);mix(k.color_target_count);
    for(uint32_t i=0;i<k.color_target_count;++i){const auto& c=k.color_targets[i];
        mix(c.pixel_format);mix(c.blending_enabled);mix(c.write_mask);mix(c.src_rgb);mix(c.dst_rgb);mix(c.rgb_op);mix(c.src_alpha);mix(c.dst_alpha);mix(c.alpha_op);
    }
    return h;
}

MTLCompareFunction TranslateCompareFunction(uint8_t func) {
	switch (func & 0x7u) {
		case 0: return MTLCompareFunctionNever;
		case 1: return MTLCompareFunctionLess;
		case 2: return MTLCompareFunctionEqual;
		case 3: return MTLCompareFunctionLessEqual;
		case 4: return MTLCompareFunctionGreater;
		case 5: return MTLCompareFunctionNotEqual;
		case 6: return MTLCompareFunctionGreaterEqual;
		case 7: return MTLCompareFunctionAlways;
		default: return MTLCompareFunctionAlways;
	}
}

MTLStencilOperation TranslateStencilOperation(uint8_t op) {
	switch (op & 0x7u) {
		case 0: return MTLStencilOperationKeep;
		case 1: return MTLStencilOperationZero;
		case 2: return MTLStencilOperationReplace;
		case 3: return MTLStencilOperationIncrementClamp;
		case 4: return MTLStencilOperationDecrementClamp;
		case 5: return MTLStencilOperationInvert;
		case 6: return MTLStencilOperationIncrementWrap;
		case 7: return MTLStencilOperationDecrementWrap;
		default: return MTLStencilOperationKeep;
	}
}

MTLBlendFactor TranslateBlendFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return MTLBlendFactorZero;
		case Prospero::BlendFactor::kOne: return MTLBlendFactorOne;
		case Prospero::BlendFactor::kSrcColor: return MTLBlendFactorSourceColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return MTLBlendFactorOneMinusSourceColor;
		case Prospero::BlendFactor::kSrcAlpha: return MTLBlendFactorSourceAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return MTLBlendFactorOneMinusSourceAlpha;
		case Prospero::BlendFactor::kDstColor: return MTLBlendFactorDestinationColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return MTLBlendFactorOneMinusDestinationColor;
		case Prospero::BlendFactor::kDstAlpha: return MTLBlendFactorDestinationAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return MTLBlendFactorOneMinusDestinationAlpha;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return MTLBlendFactorSourceAlphaSaturated;
		case Prospero::BlendFactor::kConstantColor: return MTLBlendFactorBlendColor;
		case Prospero::BlendFactor::kOneMinusConstantColor: return MTLBlendFactorOneMinusBlendColor;
		case Prospero::BlendFactor::kSrc1Color: return MTLBlendFactorSource1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return MTLBlendFactorOneMinusSource1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return MTLBlendFactorSource1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return MTLBlendFactorOneMinusSource1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return MTLBlendFactorBlendAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha: return MTLBlendFactorOneMinusBlendAlpha;
		default: return MTLBlendFactorZero;
	}
}

MTLBlendOperation TranslateBlendOperation(uint8_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return MTLBlendOperationAdd;
		case Prospero::BlendOp::kSubtract: return MTLBlendOperationSubtract;
		case Prospero::BlendOp::kMin: return MTLBlendOperationMin;
		case Prospero::BlendOp::kMax: return MTLBlendOperationMax;
		case Prospero::BlendOp::kReverseSubtract: return MTLBlendOperationReverseSubtract;
		default: return MTLBlendOperationAdd;
	}
}

MTLCullMode TranslateCullMode(const HW::ModeControl& mode) {
	if (mode.cull_front && mode.cull_back) {
		return MTLCullModeFront;
	}
	if (mode.cull_front) {
		return MTLCullModeFront;
	}
	if (mode.cull_back) {
		return MTLCullModeBack;
	}
	return MTLCullModeNone;
}

MTLWinding TranslateWinding(bool face) {
	// face: 0 = CCW, 1 = CW
	return face ? MTLWindingClockwise : MTLWindingCounterClockwise;
}

MTLTriangleFillMode TranslateFillMode(const HW::ModeControl& mode) {
	// poly_mode only enables per-face polygon modes; the mode itself is the ptype
	// (0 = points, 1 = lines, 2 = triangles), as in the Vulkan ResolvePolygonMode.
	if (mode.poly_mode == 0 || (mode.cull_front && mode.cull_back)) {
		return MTLTriangleFillModeFill;
	}
	const auto ptype = mode.cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	return ptype == 1 ? MTLTriangleFillModeLines : MTLTriangleFillModeFill;
}

MTLDepthClipMode TranslateDepthClipMode(const HW::ClipControl& clip) {
	if (clip.clip_disable) {
		return MTLDepthClipModeClamp;
	}
	return clip.IsZClipEnabled() ? MTLDepthClipModeClip : MTLDepthClipModeClamp;
}

MTLColorWriteMask TranslateColorWriteMask(uint8_t mask) {
	MTLColorWriteMask m = MTLColorWriteMaskNone;
	if (mask & 0x1) m |= MTLColorWriteMaskRed;
	if (mask & 0x2) m |= MTLColorWriteMaskGreen;
	if (mask & 0x4) m |= MTLColorWriteMaskBlue;
	if (mask & 0x8) m |= MTLColorWriteMaskAlpha;
	return m;
}

MetalPipelineManager& MetalPipelineManager::Instance() {
	static auto* instance = new MetalPipelineManager();
	return *instance;
}

MetalPipelineManager::MetalPipelineManager() = default;

MetalPipelineManager::~MetalPipelineManager() {
	ClearCaches();
}

void MetalPipelineManager::ClearCaches() {
	std::scoped_lock lock(m_depth_stencil_mutex, m_render_pipeline_mutex, m_compute_pipeline_mutex);
	@autoreleasepool {
		m_depth_stencil_cache.clear();
		m_render_pipeline_cache.clear();
		m_compute_pipeline_cache.clear();
        m_shared_render.clear();m_shared_compute.clear();m_sized_compute.clear();
	}
}

namespace {

struct StencilFace {
	MTLCompareFunction compare    = MTLCompareFunctionAlways;
	MTLStencilOperation fail      = MTLStencilOperationKeep;
	MTLStencilOperation depth_fail = MTLStencilOperationKeep;
	MTLStencilOperation pass      = MTLStencilOperationKeep;
	uint32_t           read_mask  = 0;
	uint32_t           write_mask = 0;
	uint32_t           reference  = 0;
};

void LogStencilOnce(const char* what, uint32_t a, uint32_t b) {
	static std::atomic<uint32_t> s_count {0};
	if (s_count.fetch_add(1) < 16) {
		std::fprintf(stderr, "[Stencil] unsupported/unrepresentable guest state: %s (%u, %u); treated as keep\n", what, a, b);
	}
}

// Guest (DB_STENCIL_CONTROL) operation -> Metal, as the Vulkan backend's ConvertStencilOp.
MTLStencilOperation ConvertGuestStencilOp(uint8_t value, uint8_t write_mask, uint8_t op_value) {
	if (write_mask == 0) {
		return MTLStencilOperationKeep;
	}
	switch (static_cast<Prospero::StencilOp>(value)) {
		case Prospero::StencilOp::kKeep: return MTLStencilOperationKeep;
		case Prospero::StencilOp::kZero: return MTLStencilOperationZero;
		case Prospero::StencilOp::kReplaceTest: return MTLStencilOperationReplace;
		case Prospero::StencilOp::kReplaceOp: return (op_value & write_mask) == 0 ? MTLStencilOperationZero : MTLStencilOperationReplace;
		case Prospero::StencilOp::kAddClamp: return MTLStencilOperationIncrementClamp;
		case Prospero::StencilOp::kSubClamp: return MTLStencilOperationDecrementClamp;
		case Prospero::StencilOp::kInvert: return MTLStencilOperationInvert;
		case Prospero::StencilOp::kAddWrap: return MTLStencilOperationIncrementWrap;
		case Prospero::StencilOp::kSubWrap: return MTLStencilOperationDecrementWrap;
		case Prospero::StencilOp::kXor:
			if ((write_mask & op_value) == 0) return MTLStencilOperationKeep;
			if ((write_mask & ~op_value) != 0) {
				LogStencilOnce("xor operands", write_mask, op_value);
				return MTLStencilOperationKeep;
			}
			return MTLStencilOperationInvert;
		default: LogStencilOnce("operation", value, 0); return MTLStencilOperationKeep;
	}
}

// One face. Metal, like Vulkan, has a single reference value per face that serves the comparison and every REPLACE, so the
// guest's separate test / operation values are folded into it exactly as the Vulkan backend does.
StencilFace ConvertGuestStencilFace(uint8_t compare, uint8_t fail_op, uint8_t zpass_op, uint8_t zfail_op, uint8_t op_value,
                                    uint8_t compare_mask, uint8_t write_mask, uint8_t test_value) {
	const std::array<uint8_t, 3> operations = {fail_op, zpass_op, zfail_op};
	uint8_t reference     = test_value;
	uint8_t required_bits = compare_mask;
	if (compare == 7u /*always*/ || compare == 0u /*never*/) {
		required_bits = 0;
	}
	std::array<MTLStencilOperation, 3> converted {};
	for (size_t i = 0; i < operations.size(); ++i) {
		converted[i] = ConvertGuestStencilOp(operations[i], write_mask, op_value);
		if (converted[i] != MTLStencilOperationReplace) {
			continue;
		}
		uint8_t replacement = test_value;
		if (static_cast<Prospero::StencilOp>(operations[i]) == Prospero::StencilOp::kReplaceOp) {
			replacement = op_value;
		}
		if (((reference ^ replacement) & required_bits & write_mask) != 0) {
			LogStencilOnce("replacement conflicts with the test", compare, write_mask);
			continue;
		}
		reference     = static_cast<uint8_t>((reference & ~write_mask) | (replacement & write_mask));
		required_bits = static_cast<uint8_t>(required_bits | write_mask);
	}
	StencilFace face;
	face.compare    = TranslateCompareFunction(compare);
	face.fail       = converted[0];
	face.pass       = converted[1];
	face.depth_fail = converted[2];
	face.read_mask  = compare_mask;
	face.write_mask = write_mask;
	face.reference  = reference;
	return face;
}

} // namespace

id<MTLDepthStencilState> MetalPipelineManager::GetOrCreateDepthStencilState(
    const HW::DepthControl& depth_ctrl,
    const HW::StencilControl& stencil_ctrl,
    const HW::StencilMask& stencil_mask) {
	return GetOrCreateDepthStencilState(depth_ctrl, stencil_ctrl, stencil_mask, false, false, nullptr);
}

id<MTLDepthStencilState> MetalPipelineManager::GetOrCreateDepthStencilState(
    const HW::DepthControl& depth_ctrl,
    const HW::StencilControl& stencil_ctrl,
    const HW::StencilMask& stencil_mask,
    bool has_stencil_attachment,
    bool stencil_ops_disabled,
    MetalStencilRefs* refs) {
	const bool use_stencil = has_stencil_attachment && depth_ctrl.stencil_enable;
	StencilFace front, back;
	if (use_stencil) {
		front = ConvertGuestStencilFace(depth_ctrl.stencilfunc, stencil_ctrl.stencil_fail, stencil_ctrl.stencil_zpass,
		                                stencil_ctrl.stencil_zfail, stencil_mask.stencil_opval, stencil_mask.stencil_mask,
		                                stencil_ops_disabled ? 0 : stencil_mask.stencil_writemask, stencil_mask.stencil_testval);
		back = depth_ctrl.backface_enable
		           ? ConvertGuestStencilFace(depth_ctrl.stencilfunc_bf, stencil_ctrl.stencil_fail_bf, stencil_ctrl.stencil_zpass_bf,
		                                     stencil_ctrl.stencil_zfail_bf, stencil_mask.stencil_opval_bf, stencil_mask.stencil_mask_bf,
		                                     stencil_ops_disabled ? 0 : stencil_mask.stencil_writemask_bf, stencil_mask.stencil_testval_bf)
		           : front;
	}
	if (refs != nullptr) {
		refs->front = front.reference;
		refs->back  = back.reference;
	}

	MetalDepthStencilKey key {};
	key.depth_control = (depth_ctrl.z_enable ? 1u : 0u) |
	                    ((depth_ctrl.z_write_enable ? 1u : 0u) << 1u) |
	                    ((depth_ctrl.depth_bounds_enable ? 1u : 0u) << 2u) |
	                    ((depth_ctrl.zfunc & 0x7u) << 3u) |
	                    ((depth_ctrl.stencil_enable ? 1u : 0u) << 6u) |
	                    ((depth_ctrl.backface_enable ? 1u : 0u) << 7u) |
	                    ((depth_ctrl.stencilfunc & 0x7u) << 8u) |
	                    ((depth_ctrl.stencilfunc_bf & 0x7u) << 11u);

	key.stencil_control = (stencil_ctrl.stencil_fail & 0xfu) |
	                      ((stencil_ctrl.stencil_zfail & 0xfu) << 4u) |
	                      ((stencil_ctrl.stencil_zpass & 0xfu) << 8u) |
	                      ((stencil_ctrl.stencil_fail_bf & 0xfu) << 12u) |
	                      ((stencil_ctrl.stencil_zfail_bf & 0xfu) << 16u) |
	                      ((stencil_ctrl.stencil_zpass_bf & 0xfu) << 20u);

	key.stencil_mask = stencil_mask.stencil_testval |
	                   (static_cast<uint32_t>(stencil_mask.stencil_mask) << 8u) |
	                   (static_cast<uint32_t>(stencil_mask.stencil_writemask) << 16u) |
	                   (static_cast<uint32_t>(stencil_mask.stencil_mask_bf) << 24u);
	key.stencil_extra = stencil_mask.stencil_testval_bf |
	                    (static_cast<uint32_t>(stencil_mask.stencil_writemask_bf) << 8u) |
	                    (static_cast<uint32_t>(stencil_mask.stencil_opval) << 16u) |
	                    (static_cast<uint32_t>(stencil_mask.stencil_opval_bf) << 24u);
	key.stencil_flags = (has_stencil_attachment ? 1u : 0u) | (stencil_ops_disabled ? 2u : 0u);

	{
		std::shared_lock lock(m_depth_stencil_mutex);
		auto it = m_depth_stencil_cache.find(key);
		if (it != m_depth_stencil_cache.end()) {
			return it->second;
		}
	}

	@autoreleasepool {
		MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
		static const bool s_no_depth = [] {
			const char* value = KYTY_ENV("KYTY_NO_DEPTH");
			return value != nullptr && value[0] == '1';
		}();
		if (depth_ctrl.z_enable && !s_no_depth) {
			desc.depthCompareFunction = TranslateCompareFunction(depth_ctrl.zfunc);
			desc.depthWriteEnabled = depth_ctrl.z_write_enable ? YES : NO;
		} else {
			desc.depthCompareFunction = MTLCompareFunctionAlways;
			desc.depthWriteEnabled = NO;
		}

		// Stencil state is only valid (and only needed) when the pass has a stencil attachment.
		if (use_stencil) {
			const auto make_face = [](const StencilFace& f) {
				MTLStencilDescriptor* d = [[MTLStencilDescriptor alloc] init];
				d.stencilCompareFunction = f.compare;
				d.stencilFailureOperation = f.fail;
				d.depthFailureOperation = f.depth_fail;
				d.depthStencilPassOperation = f.pass;
				d.readMask = f.read_mask;
				d.writeMask = f.write_mask;
				return d;
			};
			desc.frontFaceStencil = make_face(front);
			desc.backFaceStencil = make_face(back);
		}

		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device) {
			return nil;
		}

		id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:desc];
		std::unique_lock lock(m_depth_stencil_mutex);
		auto [it, inserted] = m_depth_stencil_cache.try_emplace(key, state);
		return it->second;
	}
}

MetalRasterizerState MetalPipelineManager::TranslateRasterizerState(
    const HW::ModeControl& mode_ctrl,
    const HW::ClipControl& clip_ctrl) {
	MetalRasterizerState state {};
	static const bool s_no_cull = [] {
		const char* value = KYTY_ENV("KYTY_NO_CULL");
		return value != nullptr && value[0] == '1';
	}();
	state.cull_mode = s_no_cull ? MTLCullModeNone : TranslateCullMode(mode_ctrl);
	state.winding = TranslateWinding(mode_ctrl.face);
	state.fill_mode = TranslateFillMode(mode_ctrl);
	state.depth_clip_mode = TranslateDepthClipMode(clip_ctrl);
	state.depth_bias_enable = mode_ctrl.poly_offset_front_enable || mode_ctrl.poly_offset_back_enable;
	return state;
}

id<MTLRenderPipelineState> MetalPipelineManager::FindRenderPipeline(const MetalRenderPipelineKey& key,bool speculative,bool& found) {
    auto& journal=MetalBinaryCache::Instance();bool note=false;id<MTLRenderPipelineState> state=nil;
    {std::shared_lock lock(m_render_pipeline_mutex);auto it=m_render_pipeline_cache.find(key);found=it!=m_render_pipeline_cache.end();
        if(found){state=it->second.state;if(state && !speculative && journal.DemandTraceEnabled() && !it->second.demanded.load(std::memory_order_relaxed))note=!it->second.demanded.exchange(true,std::memory_order_relaxed);}}
    // Avoid disk or forecast locks while a pipeline cache lock is held.
    if(note)journal.NotePipelineDemand(key);return state;
}
id<MTLComputePipelineState> MetalPipelineManager::FindComputePipeline(uint64_t key,bool speculative,bool& found) {
    auto& journal=MetalBinaryCache::Instance();bool note=false;id<MTLComputePipelineState> state=nil;
    {std::shared_lock lock(m_compute_pipeline_mutex);auto it=m_compute_pipeline_cache.find(key);found=it!=m_compute_pipeline_cache.end();
        if(found){state=it->second.state;if(state && !speculative && journal.DemandTraceEnabled() && !it->second.demanded.load(std::memory_order_relaxed))note=!it->second.demanded.exchange(true,std::memory_order_relaxed);}}
    if(note)journal.NotePipelineDemand(key);return state;
}

#ifdef PROSPERO_OFFLINE_ARCHIVE
// The game binary never links the driver recording calls for render.
void RecordOffline(MTLRenderPipelineDescriptor* desc);
void RecordOffline(MTLComputePipelineDescriptor* desc);
#endif

static bool ShareNativePipelines() {
    const char* enabled=KYTY_ENV("KYTY_METAL_CONTENT_DEDUP");
    const char* only=KYTY_ENV("KYTY_MSL_ONLY");
    return enabled && std::string_view(enabled)=="1" && only && std::string_view(only)=="1" &&
        (KYTY_ENV("KYTY_METAL_NO_BINARY_ARCHIVE") || KYTY_ENV("KYTY_METAL_READONLY_ARCHIVE")) && !KYTY_ENV("KYTY_DEBUG_PS") && !KYTY_ENV("KYTY_DEBUG_QUAD");
}
static uint64_t FunctionToken(id<MTLFunction> fn) {return reinterpret_cast<uintptr_t>((__bridge void*)fn);}
static void NoteSharedPipeline(bool render) {
    static std::atomic<uint64_t> renders{0},computes{0};auto n=render?++renders:++computes;
    if(n<=8 || n%100==0)std::fprintf(stderr,"[PipelineContentAlias] %s hits=%llu\n",render?"render":"compute",(unsigned long long)n);
}

id<MTLRenderPipelineState> MetalPipelineManager::GetOrCreateRenderPipeline(
    const MetalRenderPipelineKey& key,
    id<MTLFunction> vertex_function,
    id<MTLFunction> fragment_function, bool speculative, ShaderProgramMissHook miss_hook) {
	static const bool s_debug_ps_enabled = [] {
		const char* value = KYTY_ENV("KYTY_DEBUG_PS");
		return value != nullptr && value[0] == '1';
	}();
	static const uint64_t s_debug_ps_after = [] {
		const char* value = KYTY_ENV("KYTY_DEBUG_PS_AFTER");
		return value != nullptr ? std::strtoull(value, nullptr, 0) : 0ull;
	}();
	// KYTY_DEBUG_PS_ANY=1 widens the gate from RG11B10Float targets to every color target.
	static const bool s_debug_ps_any = KYTY_ENV("KYTY_DEBUG_PS_ANY") != nullptr;
	const bool quad_patch = key.primitive_type == static_cast<uint32_t>(Prospero::PrimitiveType::kPatch);
	const bool debug_ps_active =
	    !quad_patch && key.mesh_threads == 0 && s_debug_ps_enabled && key.color_target_count > 0 &&
	    (s_debug_ps_any || key.color_targets[0].pixel_format == MTLPixelFormatRG11B10Float) &&
	    MetalDrawSequence() >= s_debug_ps_after;
	// Substitute through a distinct cache key: otherwise a pipeline built before the
	// gate was reached keeps serving the guest pixel shader.
	MetalRenderPipelineKey cache_key = key;
	if (debug_ps_active) {
		cache_key.fs_hash ^= 0x9E3779B97F4A7C15ull;
	}
    bool found=false;
    if(auto cached=FindRenderPipeline(cache_key,speculative,found);found){
        if(!cached){static std::atomic<uint64_t> failures{0};const auto n=++failures;if(n%1000u==0)std::fprintf(stderr,"[MetalPipeline] repeated incompatible pipeline draws=%llu (not recompiled)\n",(unsigned long long)n);}
        return cached;
    }
    ForegroundCompileScope foreground(!speculative);
    // Renderer-owned hook, before gate/driver wait and before current draw bindings.
    if(!speculative)miss_hook.Notify();
    const auto lease=m_render_compile_gate.Acquire(cache_key);
    if(auto cached=FindRenderPipeline(cache_key,speculative,found);found)return cached;
    // Same function objects plus every original descriptor field, including
    // tessellation, samples, attachment formats and blend/write state.
    const bool share=ShareNativePipelines() && !debug_ps_active && vertex_function && (!key.fs_hash || fragment_function);
    MetalRenderPipelineKey shared_key=key;
    std::unique_ptr<PipelineCompileGate<MetalRenderPipelineKey,MetalRenderPipelineKeyHash>::Lease> shared_lease;
    if(share) {
        shared_key.vs_hash=FunctionToken(vertex_function);shared_key.fs_hash=FunctionToken(fragment_function);
        shared_lease=std::make_unique<PipelineCompileGate<MetalRenderPipelineKey,MetalRenderPipelineKeyHash>::Lease>(m_shared_render_gate,shared_key);
        id<MTLRenderPipelineState> state=nil;
        {std::shared_lock lock(m_render_pipeline_mutex);auto it=m_shared_render.find(shared_key);if(it!=m_shared_render.end())state=it->second.state;}
        if(state) {
            MetalBinaryCache::Instance().AddRenderPipeline(nil,cache_key);
            {std::unique_lock lock(m_render_pipeline_mutex);m_render_pipeline_cache.try_emplace(cache_key,state);}
            NoteSharedPipeline(true);return FindRenderPipeline(cache_key,speculative,found);
        }
    }
	@autoreleasepool {
		static const bool s_debug_quad = [] {
			const char* value = KYTY_ENV("KYTY_DEBUG_QUAD");
			return value != nullptr && value[0] == '1';
		}();
		static id<MTLFunction> s_debug_vs = nil;
		static id<MTLFunction> s_debug_ps = nil;
		static id<MTLFunction> s_debug_ps_func = nil;
		if (debug_ps_active) {
			if (s_debug_ps_func == nil) {
				id<MTLDevice> dev = MetalContext::Instance().GetDevice();
				NSString* src = @"#include <metal_stdlib>\n"
				                 "using namespace metal;\n"
				                 "struct VOut { float4 pos [[position]]; };\n"
				                 "fragment float4 kyty_debug_ps(VOut in [[stage_in]]) {\n"
				                 "  return float4(1.0, 0.0, 1.0, 1.0);\n"
				                 "}\n";
				NSError* err = nil;
				id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
				if (lib) {
					s_debug_ps_func = [lib newFunctionWithName:@"kyty_debug_ps"];
				}
			}
			if (s_debug_ps_func != nil) {
				fragment_function = s_debug_ps_func;
			}
		}
		if (s_debug_quad && !quad_patch && key.mesh_threads == 0) {
			dispatch_once_t once = 0;
			(void)once;
			if (s_debug_vs == nil || s_debug_ps == nil) {
				id<MTLDevice> dev = MetalContext::Instance().GetDevice();
				NSString* src = @"#include <metal_stdlib>\n"
				                 "using namespace metal;\n"
				                 "struct VOut { float4 pos [[position]]; };\n"
				                 "vertex VOut kyty_debug_vs(uint vid [[vertex_id]]) {\n"
				                 "  float2 p = float2((vid << 1) & 2, vid & 2);\n"
				                 "  VOut o; o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0, 1);\n"
				                 "  return o;\n"
				                 "}\n"
				                 "fragment float4 kyty_debug_ps(VOut in [[stage_in]]) {\n"
				                 "  return float4(1.0, 0.0, 1.0, 1.0);\n"
				                 "}\n";
				NSError* err = nil;
				id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
				if (lib) {
					s_debug_vs = [lib newFunctionWithName:@"kyty_debug_vs"];
					s_debug_ps = [lib newFunctionWithName:@"kyty_debug_ps"];
				}
			}
			const MTLPixelFormat target_format =
			    key.color_target_count > 0 ? key.color_targets[0].pixel_format
			                               : MTLPixelFormatInvalid;
			const auto is_integer = [](MTLPixelFormat format) {
				switch (format) {
					case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint:
					case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
					case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint:
					case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
					case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint:
					case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint:
					case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint:
					case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint:
					case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint:
					case MTLPixelFormatRGB10A2Uint: return true;
					default: return false;
				}
			};
			if (s_debug_vs && s_debug_ps && !is_integer(target_format) &&
			    target_format == MTLPixelFormatRG11B10Float) {
				vertex_function = s_debug_vs;
				fragment_function = s_debug_ps;
			}
		}
		MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
		desc.vertexFunction = vertex_function;
		desc.fragmentFunction = fragment_function;

		MTLMeshRenderPipelineDescriptor* mesh_desc = nil;
		if (key.mesh_threads != 0) {
			mesh_desc = [MTLMeshRenderPipelineDescriptor new];
			mesh_desc.meshFunction = vertex_function;
			mesh_desc.fragmentFunction = fragment_function;
			mesh_desc.maxTotalThreadsPerMeshThreadgroup = key.mesh_threads;
			mesh_desc.depthAttachmentPixelFormat = key.depth_format;
			mesh_desc.stencilAttachmentPixelFormat = key.stencil_format;
			mesh_desc.rasterSampleCount = std::max(key.sample_count, 1u);
		}
		for (uint32_t i = 0; i < key.color_target_count; ++i) {
			const auto& color_desc = key.color_targets[i];
			if (color_desc.pixel_format == MTLPixelFormatInvalid) {
				continue;
			}
			MTLRenderPipelineColorAttachmentDescriptor* color_att =
			    mesh_desc != nil ? mesh_desc.colorAttachments[i] : desc.colorAttachments[i];
			color_att.pixelFormat = color_desc.pixel_format;
			color_att.writeMask = color_desc.write_mask;
			color_att.blendingEnabled = color_desc.blending_enabled ? YES : NO;

			if (color_desc.blending_enabled) {
				color_att.sourceRGBBlendFactor = color_desc.src_rgb;
				color_att.destinationRGBBlendFactor = color_desc.dst_rgb;
				color_att.rgbBlendOperation = color_desc.rgb_op;
				color_att.sourceAlphaBlendFactor = color_desc.src_alpha;
				color_att.destinationAlphaBlendFactor = color_desc.dst_alpha;
				color_att.alphaBlendOperation = color_desc.alpha_op;
			}
		}

		desc.depthAttachmentPixelFormat = key.depth_format;
		desc.stencilAttachmentPixelFormat = key.stencil_format;
		desc.rasterSampleCount = key.sample_count > 0 ? key.sample_count : 1;
		// Metal rejects pipeline creation when a vertex function writes
		// render_target_array_index unless the primitive topology class is stated.
		switch (static_cast<Prospero::PrimitiveType>(key.primitive_type)) {
			case Prospero::PrimitiveType::kPointList:
				desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
				break;
			case Prospero::PrimitiveType::kLineList:
			case Prospero::PrimitiveType::kLineStrip:
			case Prospero::PrimitiveType::kLineLoop:
				desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassLine;
				break;
			default:
				desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
				break;
		}

		if (quad_patch && (mesh_desc != nil || !ConfigurePatchPipeline(desc, vertex_function,key.tess_topology,key.tess_partitioning))) {
            std::fprintf(stderr,"[MetalTess] rejected incompatible patch function\n");
            return nil;
        }

		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device) {
			return nil;
		}

		NSError* error = nil;
		const auto compile_begin=std::chrono::steady_clock::now();
        CompileActivity compiling(CompileKind::Pipeline);
        id<MTLRenderPipelineState> pipeline=nil;
        if(!mesh_desc && !debug_ps_active && !s_debug_quad &&
           KYTY_ENV("KYTY_METAL_READONLY_ARCHIVE")) {
            MetalBinaryCache::Instance().AttachToRenderDescriptor(desc);
            if(desc.binaryArchives.count) {
                pipeline=[device newRenderPipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
                if(pipeline)++g_archive_hits;else ++g_archive_misses;
                desc.binaryArchives=@[];
                error=nil;
            }
        }
        if(!pipeline) pipeline = mesh_desc != nil
            ? [device newRenderPipelineStateWithMeshDescriptor:mesh_desc options:MTLPipelineOptionNone reflection:nil error:&error]
            : [device newRenderPipelineStateWithDescriptor:desc error:&error];
		compiling.Finish(pipeline != nil);
        if(KYTY_ENV("KYTY_METAL_PSO_TRACE")) {
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-compile_begin).count();
            if(ms>=50)std::fprintf(stderr,"[PipelineBuild] %s render vs=%016llx ps=%016llx ms=%.3f success=%u\n",speculative?"ahead":"demand",(unsigned long long)cache_key.vs_hash,(unsigned long long)cache_key.fs_hash,ms,unsigned(pipeline!=nil));
        }
		if (!pipeline) {
			static std::atomic<uint32_t> s_pipeline_failures {0};
			const uint32_t count = s_pipeline_failures.fetch_add(1);
			if (count < 20) {
				std::fprintf(stderr,
				             "[MetalPipeline] create failed (%u) vs=0x%016llx ps=0x%016llx fmt=%u threadgroup_limit=%lu: %s\n",
				             count, static_cast<unsigned long long>(key.vs_hash),
				             static_cast<unsigned long long>(key.fs_hash),
				             static_cast<uint32_t>(key.color_targets[0].pixel_format),
				             static_cast<unsigned long>(device.maxThreadgroupMemoryLength),
				             error ? [[error localizedDescription] UTF8String] : "Unknown error");
			}
            // Cache only a deterministic interface validation failure for
            // this full shader+attachment key. Never cache transient device,
            // compiler-memory or allocation failures. Dropped draws remain
            // visible in DrawStats; this is not a successful pipeline.
            if(!speculative && !debug_ps_active && !s_debug_quad && error &&
               [error.localizedDescription containsString:@"mismatching vertex shader output type(s) or not written by vertex shader"]) {
                std::unique_lock lock(m_render_pipeline_mutex);
                m_render_pipeline_cache.try_emplace(cache_key,nil);
            }
			LOGF_COLOR(Log::Color::BrightRed, "Metal: Failed to create render pipeline state: %s\n",
			           error ? [[error localizedDescription] UTF8String] : "Unknown error");
			return nil;
		}

		if (!debug_ps_active && !s_debug_quad) {
#ifdef PROSPERO_OFFLINE_ARCHIVE
            RecordOffline(desc);
#else
            MetalBinaryCache::Instance().AddRenderPipeline(desc, cache_key);
#endif
		}
        {std::unique_lock lock(m_render_pipeline_mutex);
            if(share)m_shared_render.try_emplace(shared_key,SharedRender{pipeline,vertex_function,fragment_function});
            m_render_pipeline_cache.try_emplace(cache_key,pipeline);}

        return FindRenderPipeline(cache_key,speculative,found);
	}
}

id<MTLComputePipelineState> MetalPipelineManager::GetOrCreateComputePipeline(
    uint64_t cs_hash,
    id<MTLFunction> compute_function, bool speculative, ShaderProgramMissHook miss_hook) {
    bool found=false;
    if(auto cached=FindComputePipeline(cs_hash,speculative,found);found)return cached;
    ForegroundCompileScope foreground(!speculative);
    // The owner may feed already encoded work before this exact-key gate
    // or driver IPC blocks it. Never invoke from speculative workers.
    if(!speculative)miss_hook.Notify();
    const auto lease=m_compute_compile_gate.Acquire(cs_hash);
    if(auto cached=FindComputePipeline(cs_hash,speculative,found);found)return cached;
    const bool share=ShareNativePipelines() && compute_function;
    const auto token=FunctionToken(compute_function);
    std::unique_ptr<PipelineCompileGate<uint64_t>::Lease> shared_lease;
    if(share) {
        shared_lease=std::make_unique<PipelineCompileGate<uint64_t>::Lease>(m_shared_compute_gate,token);
        id<MTLComputePipelineState> state=nil;
        {std::shared_lock lock(m_compute_pipeline_mutex);auto it=m_shared_compute.find(token);if(it!=m_shared_compute.end())state=it->second.state;}
        if(state) {
            MetalBinaryCache::Instance().AddComputePipeline(nil,cs_hash);
            {std::unique_lock lock(m_compute_pipeline_mutex);m_compute_pipeline_cache.try_emplace(cs_hash,state);}
            NoteSharedPipeline(false);return FindComputePipeline(cs_hash,speculative,found);
        }
    }
	@autoreleasepool {
		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device || !compute_function) {
			return nil;
		}

		NSError* error = nil;
		MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
		desc.computeFunction = compute_function;
		desc.label = [NSString stringWithFormat:@"CS %016llx", (unsigned long long)cs_hash];
		MetalBinaryCache::Instance().AttachToComputeDescriptor(desc);
		const auto compile_begin=std::chrono::steady_clock::now();
        CompileActivity compiling(CompileKind::Pipeline);
        id<MTLComputePipelineState> pipeline=nil;
        if(desc.binaryArchives.count && KYTY_ENV("KYTY_METAL_READONLY_ARCHIVE")) {
            pipeline=[device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
            if(pipeline)++g_archive_hits;else ++g_archive_misses;
            desc.binaryArchives=@[];
            error=nil;
        }
        if(!pipeline) pipeline=[device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
		compiling.Finish(pipeline != nil);
        if(KYTY_ENV("KYTY_METAL_PSO_TRACE")) {
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-compile_begin).count();
            if(ms>=50)std::fprintf(stderr,"[PipelineBuild] %s compute cs=%016llx ms=%.3f success=%u\n",speculative?"ahead":"demand",(unsigned long long)cs_hash,ms,unsigned(pipeline!=nil));
        }
		if (!pipeline) {
			std::fprintf(stderr, "[MetalPipeline] compute creation failed cs=0x%016llx threadgroup_limit=%lu: %s\n",
			             static_cast<unsigned long long>(cs_hash),
			             static_cast<unsigned long>(device.maxThreadgroupMemoryLength),
			             error ? [[error localizedDescription] UTF8String] : "Unknown error");
			LOGF_COLOR(Log::Color::BrightRed, "Metal: Failed to create compute pipeline state: %s\n",
			           error ? [[error localizedDescription] UTF8String] : "Unknown error");
			return nil;
		}

#ifdef PROSPERO_OFFLINE_ARCHIVE
        RecordOffline(desc);
#else
        MetalBinaryCache::Instance().AddComputePipeline(desc, cs_hash);
#endif
        {std::unique_lock lock(m_compute_pipeline_mutex);
            if(share)m_shared_compute.try_emplace(token,SharedCompute{pipeline,compute_function});
            m_compute_pipeline_cache.try_emplace(cs_hash,pipeline);}

        return FindComputePipeline(cs_hash,speculative,found);
	}
}

id<MTLComputePipelineState> MetalPipelineManager::GetOrCreateSizedComputePipeline(
    uint64_t cs_hash,id<MTLFunction> compute_function,uint32_t host_threads,ShaderProgramMissHook miss_hook) {
    if(!compute_function || !host_threads || host_threads>1024)return nil;
    const auto key=std::make_pair(FunctionToken(compute_function),host_threads);
    {
        std::shared_lock lock(m_compute_pipeline_mutex);
        const auto it=m_sized_compute.find(key);
        if(it!=m_sized_compute.end())return it->second.state;
    }
    ForegroundCompileScope foreground;
    miss_hook.Notify();
    // This path is demand-only; speculative workers keep their original
    // generic descriptor. The retained function prevents token reuse.
    std::unique_lock lock(m_compute_pipeline_mutex);
    const auto it=m_sized_compute.find(key);
    if(it!=m_sized_compute.end())return it->second.state;
    @autoreleasepool {
        id<MTLDevice> device=MetalContext::Instance().GetDevice();
        if(!device)return nil;
        MTLComputePipelineDescriptor* desc=[MTLComputePipelineDescriptor new];
        desc.computeFunction=compute_function;
        desc.maxTotalThreadsPerThreadgroup=host_threads;
        desc.label=[NSString stringWithFormat:@"CS %016llx sized %u",(unsigned long long)cs_hash,host_threads];
        NSError* error=nil;
        const auto start=std::chrono::steady_clock::now();
        CompileActivity compiling(CompileKind::Pipeline);
        id<MTLComputePipelineState> state=[device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
        if(state && state.maxTotalThreadsPerThreadgroup<host_threads)state=nil;
        compiling.Finish(state!=nil);
        std::fprintf(stderr,"[SizedCompute] cs=%016llx threads=%u max=%lu ms=%.3f success=%u %s\n",
            (unsigned long long)cs_hash,host_threads,(unsigned long)state.maxTotalThreadsPerThreadgroup,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),
            state!=nil,error?error.localizedDescription.UTF8String:"");
        m_sized_compute.emplace(key,SharedCompute{state,compute_function});
        return state;
    }
}

MetalPipelineManager::PatchPipelines MetalPipelineManager::GetOrCreatePatchPipelines(
    uint64_t ls_hash,id<MTLFunction> ls_function,
    uint64_t hs_hash,id<MTLFunction> hs_function,
    const MetalRenderPipelineKey& key,id<MTLFunction> tes,id<MTLFunction> ps,ShaderProgramMissHook miss_hook) {
    static const bool parallel=[] {
        const char* v=KYTY_ENV("KYTY_METAL_PARALLEL_PATCH_PIPELINES");
        return v && v[0]=='1';
    }();
    PatchPipelines result;
    bool ls_cached=false,hs_cached=false,render_cached=false;
    result.ls=FindComputePipeline(ls_hash,false,ls_cached);
    result.hs=FindComputePipeline(hs_hash,false,hs_cached);
    result.render=FindRenderPipeline(key,false,render_cached);
    const unsigned misses=unsigned(!ls_cached)+unsigned(!hs_cached)+unsigned(!render_cached);
    if(!misses)return result;
    // Only the owning renderer may close/submit its queue prefix. Do it
    // once, before any required compilation or join. Workers receive no
    // hook and never touch the renderer or current-draw resource lifetime.
    ForegroundCompileScope foreground;
    miss_hook.Notify();
    if(parallel && key.primitive_type==static_cast<uint32_t>(Prospero::PrimitiveType::kPatch) &&
       !KYTY_ENV("KYTY_DEBUG_QUAD") && ls_hash!=hs_hash && misses>=2) {
        const auto begin=std::chrono::steady_clock::now();
        auto& pool=MetalCompilePool::Instance();
        std::future<id<MTLComputePipelineState>> lf,hf;
        const auto enqueue=[&](uint64_t hash,id<MTLFunction> fn) {
            auto task=std::make_shared<std::packaged_task<id<MTLComputePipelineState>()>>(
                [this,hash,fn]{return GetOrCreateComputePipeline(hash,fn);});
            auto future=task->get_future();
            pool.Enqueue([task]{(*task)();});
            return future;
        };
        if(!ls_cached)lf=enqueue(ls_hash,ls_function);
        if(!hs_cached)hf=enqueue(hs_hash,hs_function);
        if(!render_cached)result.render=GetOrCreateRenderPipeline(key,tes,ps);
        if(lf.valid())result.ls=lf.get();
        if(hf.valid())result.hs=hf.get();
        std::fprintf(stderr,"[MetalPatchParallel] misses=%u wall_ms=%.3f success=%u\n",
            misses,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count(),
            unsigned(result.ls && result.hs && result.render));
        return result;
    }
    if(!ls_cached)result.ls=GetOrCreateComputePipeline(ls_hash,ls_function);
    if(!hs_cached)result.hs=GetOrCreateComputePipeline(hs_hash,hs_function);
    if(!render_cached)result.render=GetOrCreateRenderPipeline(key,tes,ps);
    return result;
}

id<MTLRenderPipelineState> MetalPipelineManager::GetOrCreateRenderPipeline(
    const MetalRenderPipelineKey& key,
    void* vertex_function,
    void* fragment_function) {
	return GetOrCreateRenderPipeline(
	    key,
	    (__bridge id<MTLFunction>)vertex_function,
	    (__bridge id<MTLFunction>)fragment_function);
}

id<MTLComputePipelineState> MetalPipelineManager::GetOrCreateComputePipeline(
    uint64_t cs_hash,
    void* compute_function) {
	return GetOrCreateComputePipeline(
	    cs_hash,
	    (__bridge id<MTLFunction>)compute_function);
}

} // namespace Libs::Graphics::Metal

