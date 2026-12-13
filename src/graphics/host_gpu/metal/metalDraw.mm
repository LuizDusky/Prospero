#include "graphics/host_gpu/metal/metalPassTimer.h"
#include "graphics/host_gpu/metal/metalOrder.h"
#include "graphics/host_gpu/metal/metalPreparedRender.h"
#include "graphics/host_gpu/metal/metalEnv.h"
#include "graphics/host_gpu/metal/metalDraw.h"
#include "graphics/host_gpu/metal/metalHdrAudit.h"
#include "graphics/host_gpu/metal/metalResidencyMemo.h"
#include <mutex>
#include <chrono>
#include <atomic>
#include <unordered_map>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <string>
#include <algorithm>
#include <limits>
#include <optional>
#include "graphics/host_gpu/metal/metalContext.h"
#include "common/logging/log.h"
#include "graphics/presentation/traceWindow.h"

namespace Libs::Graphics::Metal {

// KYTY_MTL_FAULT_INFO=1: label encoders and insert a signpost per draw/dispatch so a GPU fault can be
// attributed to the encoder op that caused it (see the completion handler in metalContext.mm).
static bool FaultInfoOn() {
	static const bool on = KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr;
	return on;
}
static std::string s_fault_op;
static std::mutex s_cb_ops_mutex;
static std::string s_cb_ops;
static std::string s_last_omitted_op;
static uint64_t s_omitted_ops = 0;
static bool GpuTimeOn() {
	static const bool on = KYTY_ENV("KYTY_MTL_GPU_TIME") != nullptr;
	return on;
}
static bool WatchdogOpsOn() {
    static const bool on=KYTY_ENV("KYTY_MTL_WATCHDOG_OPS")!=nullptr;
    return on;
}
// KYTY_MTL_SYNC_EACH=1 (with KYTY_MTL_SYNC_EACH_FROM=<flip>, default 0): every compute dispatch runs alone from that flip on.
static bool SyncEachActive() {
	static const bool on = KYTY_ENV("KYTY_MTL_SYNC_EACH") != nullptr;
	static const uint64_t from = KYTY_ENV("KYTY_MTL_SYNC_EACH_FROM") != nullptr ? std::strtoull(KYTY_ENV("KYTY_MTL_SYNC_EACH_FROM"), nullptr, 0) : 0ull;
	return on && Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed) >= from;
}
// Bounded, opt-in pass audit. Both copies are inside the original CB,
// before the render encoder and after its STORE, before deferred fills.
// No extra physical submission, no load/store change. Same texture identity.
// Other encoders using distinct physical aliases still require their own proof.
struct HdrPassAuditRecord {
    uint64_t number=0,flip=0,address=0;
    unsigned slot=0,load=0,draws=0,omitted=0;
    HdrAuditPlan plan{};
    id<MTLTexture> tex=nil;
    id<MTLBuffer> before=nil,after=nil;
    bool before_encoded=false;
    std::vector<std::string> labels;
};
static std::shared_ptr<HdrPassAuditRecord> s_hdr_pass;
static std::string s_hdr_label;
static void BeginHdrPassAudit(id<MTLCommandBuffer> cb,const MetalRenderPassDesc& pass){
    static const char* trigger=KYTY_ENV("KYTY_METAL_HDR_AUDIT_TRIGGER");
    if(!trigger || !*trigger || PreparedRender::Enabled())return;
    static const uint64_t target=[]{
        const char* v=KYTY_ENV("KYTY_METAL_HDR_AUDIT_ADDRESS");return v?std::strtoull(v,nullptr,16):0ull;
    }();
    if(!target)return;
    unsigned slot=0;
    for(;slot<pass.color_attachment_count;++slot){
        const auto& a=pass.color_attachments[slot];
        if(a.guest_address==target && a.texture && a.texture.pixelFormat==MTLPixelFormatRG11B10Float &&
            a.texture.textureType==MTLTextureType2D && !a.level && !a.slice && a.texture.sampleCount==1 &&
            a.texture.storageMode!=MTLStorageModeMemoryless && a.store_action==MTLStoreActionStore)break;
    }
    if(slot>=pass.color_attachment_count)return;
    const auto flip=TraceWindow::g_flip.load(std::memory_order_relaxed);
    static uint64_t epoch=UINT64_MAX,polled=UINT64_MAX,number=0;
    static unsigned admitted=0;
    static const unsigned max_passes=[]{
        const char* s=KYTY_ENV("KYTY_METAL_HDR_AUDIT_PASSES");
        return unsigned(std::clamp(s?std::atoi(s):48,1,96));
    }();
    // Consume only when the selected render target is actually present.
    if((epoch==UINT64_MAX || flip<epoch || flip-epoch>=3 || admitted>=max_passes) && polled!=flip){
        polled=flip;
        if(std::remove(trigger)==0){epoch=flip;admitted=0;std::fprintf(stderr,"[HdrAudit] begin flip=%llu addr=%llx limit=%u\n",(unsigned long long)flip,(unsigned long long)target,max_passes);}
    }
    if(epoch==UINT64_MAX || flip<epoch || flip-epoch>=3 || admitted>=max_passes)return;
    const auto& a=pass.color_attachments[slot];
    HdrAuditPlan plan{unsigned(a.texture.width),unsigned(a.texture.height)};
    if(!plan.Valid())return;
    auto dev=cb.device;
    auto rec=std::make_shared<HdrPassAuditRecord>();
    rec->number=++number;rec->flip=flip;rec->address=target;rec->slot=slot;rec->load=unsigned(a.load_action);rec->tex=a.texture;rec->plan=plan;
    rec->before=[dev newBufferWithLength:plan.Bytes options:MTLResourceStorageModeShared];
    rec->after=[dev newBufferWithLength:plan.Bytes options:MTLResourceStorageModeShared];
    if(!rec->before || !rec->after)return;
    rec->before_encoded=EncodePackedHdrAudit(cb,rec->tex,rec->before,plan);
    if(!rec->before_encoded)return;
    ++admitted;s_hdr_pass=rec;s_hdr_label.clear();
}
void AbandonHdrPassAudit(){
    if(s_hdr_pass)std::fprintf(stderr,"[HdrAudit] incomplete pass=%llu reason=encoder-replacement-or-creation-failed\n",(unsigned long long)s_hdr_pass->number);
    s_hdr_pass.reset();s_hdr_label.clear();
}
void EndHdrPassAudit(id<MTLCommandBuffer> cb){
    if(!s_hdr_pass)return;
    auto rec=std::move(s_hdr_pass);
    s_hdr_label.clear();
    if(!EncodePackedHdrAudit(cb,rec->tex,rec->after,rec->plan)){
        std::fprintf(stderr,"[HdrAudit] incomplete pass=%llu reason=post-copy-failed\n",(unsigned long long)rec->number);return;
    }
    MetalContext::Instance().RequireHostCompletionForLabelTail();
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
        if(done.status!=MTLCommandBufferStatusCompleted){
            std::fprintf(stderr,"[HdrAudit] incomplete pass=%llu reason=GPU-completion-failed\n",(unsigned long long)rec->number);return;
        }
        const auto b=AnalyzePackedHdr(rec->before.contents,rec->plan),a=AnalyzePackedHdr(rec->after.contents,rec->plan);
        std::string labels;
        for(const auto& l:rec->labels){labels+=" | ";labels+=l;}
        std::fprintf(stderr,"[HdrAudit] pass=%llu flip=%llu addr=%llx slot=%u load=%u draws=%u omitted=%u samples=%u before_bad=%u after_bad=%u before_nan=%u,%u,%u after_nan=%u,%u,%u before_inf=%u,%u,%u after_inf=%u,%u,%u before_first=%u:%08x after_first=%u:%08x before_zero=%u after_zero=%u before_valid=%u,%u,%u after_valid=%u,%u,%u before_peak=%.8g,%.8g,%.8g after_peak=%.8g,%.8g,%.8g%s\n",
            (unsigned long long)rec->number,(unsigned long long)rec->flip,(unsigned long long)rec->address,rec->slot,rec->load,rec->draws,rec->omitted,rec->plan.Samples,b.bad_pixels,a.bad_pixels,
            b.nan[0],b.nan[1],b.nan[2],a.nan[0],a.nan[1],a.nan[2],b.inf[0],b.inf[1],b.inf[2],a.inf[0],a.inf[1],a.inf[2],b.first_bad,b.first_word,a.first_bad,a.first_word,
            b.zero_pixels,a.zero_pixels,b.valid[0],b.valid[1],b.valid[2],a.valid[0],a.valid[1],a.valid[2],
            b.peak[0],b.peak[1],b.peak[2],a.peak[0],a.peak[1],a.peak[2],labels.c_str());
    }];
}
void KytyFaultOpSet(const char* label) {
    if(s_hdr_pass)s_hdr_label=label?label:"";
	if (FaultInfoOn() || KYTY_ENV("KYTY_MTL_SYNC_EACH") != nullptr || KYTY_ENV("KYTY_MTL_SPLIT_OPS") != nullptr) s_fault_op = label;
	if (GpuTimeOn() || WatchdogOpsOn()) {
		std::lock_guard lock(s_cb_ops_mutex);
		if (s_cb_ops.size() >= 16000) {
			++s_omitted_ops;
			s_last_omitted_op = label;
			return;
		}
		s_cb_ops += label;
		s_cb_ops += "; ";
	}
}
// Op labels recorded since the last commit (KYTY_MTL_GPU_TIME): becomes the command buffer label.
std::string KytyTakeCbOps() {
	std::string out;
	std::lock_guard lock(s_cb_ops_mutex);
	out.swap(s_cb_ops);
	if (s_omitted_ops) {
		out += "[omitted " + std::to_string(s_omitted_ops) + " operations; last recorded: " + s_last_omitted_op + "]";
		s_omitted_ops = 0;
		s_last_omitted_op.clear();
	}
	return out;
}
static void FaultSignpost(id<MTLCommandEncoder> enc) {
	if (FaultInfoOn() && enc) {
		const char* str = s_fault_op.empty() ? "unlabelled_op" : s_fault_op.c_str();
		[enc insertDebugSignpost:[NSString stringWithUTF8String:str]];
	}
}

void CountDispatchStat(int kind);
}

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

namespace Libs::Graphics::Metal {

MTLPrimitiveType TranslatePrimitiveType(Prospero::PrimitiveType type) {
	switch (type) {
		case Prospero::PrimitiveType::kPointList:
			return MTLPrimitiveTypePoint;
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineLoop:
			return MTLPrimitiveTypeLine;
		case Prospero::PrimitiveType::kLineStrip:
			return MTLPrimitiveTypeLineStrip;
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
			return MTLPrimitiveTypeTriangle;
		case Prospero::PrimitiveType::kTriStrip:
			return MTLPrimitiveTypeTriangleStrip;
		default:
			return MTLPrimitiveTypeTriangle;
	}
}

MTLIndexType TranslateIndexType(Prospero::IndexType type) {
	switch (type) {
		case Prospero::IndexType::kIndex16:
			return MTLIndexTypeUInt16;
		case Prospero::IndexType::kIndex32:
			return MTLIndexTypeUInt32;
		default:
			return MTLIndexTypeUInt16;
	}
}

MetalDrawExecutor& MetalDrawExecutor::Instance() {
	static MetalDrawExecutor executor;
	return executor;
}

MetalDrawExecutor::MetalDrawExecutor() = default;

MetalDrawExecutor::~MetalDrawExecutor() {
	EndRenderPass();
	EndComputePass();
}

bool MetalDrawExecutor::BeginRenderPass(const MetalRenderPassDesc& pass_desc) {
	m_last_pass_desc = pass_desc;
	@autoreleasepool {
		NSUInteger width = std::numeric_limits<NSUInteger>::max();
		NSUInteger height = width;
		const auto include_attachment = [&](id<MTLTexture> texture, NSUInteger level) {
			if (texture == nil) return;
			width = std::min(width, std::max<NSUInteger>(1, texture.width >> level));
			height = std::min(height, std::max<NSUInteger>(1, texture.height >> level));
		};
		for (uint32_t i = 0; i < pass_desc.color_attachment_count; ++i)
			include_attachment(pass_desc.color_attachments[i].texture, pass_desc.color_attachments[i].level);
		if (pass_desc.has_depth) include_attachment(pass_desc.depth_attachment.texture, pass_desc.depth_attachment.level);
		if (pass_desc.has_stencil) include_attachment(pass_desc.stencil_attachment.texture, pass_desc.stencil_attachment.level);
		m_render_width = width == std::numeric_limits<NSUInteger>::max() ? 0 : static_cast<uint32_t>(width);
		m_render_height = height == std::numeric_limits<NSUInteger>::max() ? 0 : static_cast<uint32_t>(height);
		m_scissor_empty = false;
		MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
		// Guest vertex shaders may write render_target_array_index; Metal needs a nonzero array length.
		desc.renderTargetArrayLength = 1;
		if (!desc) {
			return false;
		}

		for (uint32_t i = 0; i < pass_desc.color_attachment_count; ++i) {
			const auto& color_cfg = pass_desc.color_attachments[i];
			if (!color_cfg.texture) {
				continue;
			}

			MTLRenderPassColorAttachmentDescriptor* att = desc.colorAttachments[i];
			att.texture = color_cfg.texture;
			att.level = color_cfg.level;
			att.slice = color_cfg.slice;
			att.loadAction = color_cfg.load_action;
			att.storeAction = color_cfg.store_action;
			att.clearColor = MTLClearColorMake(color_cfg.clear_color[0],
			                                   color_cfg.clear_color[1],
			                                   color_cfg.clear_color[2],
			                                   color_cfg.clear_color[3]);
		}

		if (pass_desc.has_depth && pass_desc.depth_attachment.texture) {
			MTLRenderPassDepthAttachmentDescriptor* depth_att = desc.depthAttachment;
			depth_att.texture = pass_desc.depth_attachment.texture;
			depth_att.level = pass_desc.depth_attachment.level;
			depth_att.slice = pass_desc.depth_attachment.slice;
			depth_att.loadAction = pass_desc.depth_attachment.load_action;
			depth_att.storeAction = pass_desc.depth_attachment.store_action;
			depth_att.clearDepth = pass_desc.depth_attachment.clear_depth;
		}

		if (pass_desc.has_stencil && pass_desc.stencil_attachment.texture) {
			MTLRenderPassStencilAttachmentDescriptor* stencil_att = desc.stencilAttachment;
			stencil_att.texture = pass_desc.stencil_attachment.texture;
			stencil_att.level = pass_desc.stencil_attachment.level;
			stencil_att.slice = pass_desc.stencil_attachment.slice;
			stencil_att.loadAction = pass_desc.stencil_attachment.load_action;
			stencil_att.storeAction = pass_desc.stencil_attachment.store_action;
			stencil_att.clearStencil = pass_desc.stencil_attachment.clear_stencil;
		}

		MetalContext::Instance().EndCurrentEncoder();

		id<MTLCommandBuffer> cmd_buf = MetalContext::Instance().GetCurrentCommandBuffer();
		if (!cmd_buf) {
			return false;
		}
        BeginHdrPassAudit(cmd_buf,pass_desc);

		if (m_trace_visibility) {
			if (m_visibility_buffer == nil) m_visibility_buffer = [MetalContext::Instance().GetDevice() newBufferWithLength:4096 options:MTLResourceStorageModeShared];
			std::memset(m_visibility_buffer.contents, 0, 8);
			desc.visibilityResultBuffer = m_visibility_buffer;
		}
		PassTimerAttachRender(cmd_buf, desc);
        id<MTLRenderCommandEncoder> encoder=nil;
        // Parallel child recording shares this very same render pass.
        // Leave visibility, counters, fences and fault split diagnostics
        // on the existing serial encoder path.
        MetalRenderPassDesc safe_resume{};
        if(PreparedRender::Enabled() && CompileResumePass(pass_desc,safe_resume) && !m_trace_visibility && !PassTimerEnabled() &&
           !EncoderFencesEnabled() && !FaultInfoOn() && !KYTY_ENV("KYTY_MTL_SPLIT_DRAWS") &&
           !KYTY_ENV("KYTY_MTL_SYNC_EACH") && !KYTY_ENV("KYTY_MTL_SPLIT_OPS"))
            encoder=PreparedRender::Get().Begin(cmd_buf,desc);
        if(!encoder)encoder=[cmd_buf renderCommandEncoderWithDescriptor:desc];
		if (!encoder) {
            AbandonHdrPassAudit();
			return false;
		}
		OrderBegin(encoder);
		if (m_trace_visibility) [encoder setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
		if (FaultInfoOn()) encoder.label = @"render";

		MetalContext::Instance().SetActiveRenderEncoder(encoder);
		m_has_render_pipeline = false;
		return true;
	}
}

uint64_t MetalDrawExecutor::LastPassVisibleSamples() const {
	return m_visibility_buffer != nil ? *static_cast<const uint64_t*>(m_visibility_buffer.contents) : 0;
}

void MetalDrawExecutor::EndRenderPass() {
	m_has_render_pipeline = false;
	MetalContext::Instance().EndCurrentEncoder();
}

bool MetalDrawExecutor::SplitRenderForProfile() {
    auto& ctx=MetalContext::Instance();
    if(!PassTimerEnabled() || !ctx.GetActiveRenderEncoder() ||
       !m_has_render_pipeline || m_trace_visibility ||
       ctx.HasPendingEncoderFills() || PreparedRender::Enabled() ||
       !ctx.HasEncodedGuestWorkForCompile())return false;
    MetalRenderPassDesc resume{};
    if(!CompileResumePass(m_last_pass_desc,resume))return false;
    auto cb=ctx.GetCurrentCommandBuffer();
    EndRenderPass();
    EXIT_IF(!BeginRenderPass(resume) || cb!=ctx.GetCurrentCommandBuffer());
    return true;
}

bool MetalDrawExecutor::SubmitBeforeCompile(MetalRenderPassDesc& resume,bool& reopen,id<MTLEvent> signal,bool wait_for_completion) {
    auto& ctx=MetalContext::Instance();
    reopen=false;
    if(!ctx.HasEncodedGuestWorkForCompile() || m_trace_visibility)return false;
    if(ctx.GetActiveRenderEncoder()) {
        if(!CompileResumePass(m_last_pass_desc,resume))return false;
        reopen=true;
    }
    EndRenderPass();
    if(signal){
        auto cb=ctx.GetCurrentCommandBuffer();
        EXIT_IF(!cb);
        [cb encodeSignalEvent:signal value:1];
    }
    ctx.CommitCommandBuffer(wait_for_completion);
    return true;
}

// State belongs to a single Metal encoder. Invalidate on the context's
// monotonically increasing serial, including encoders reopened outside this
// executor after compute/blit work. Do not cache resource or inline byte binds.
struct RenderStateCache {
    uint64_t serial = ~uint64_t(0);
    std::optional<uintptr_t> pipeline, depth_stencil;
    std::optional<NSUInteger> cull, winding, fill, depth_clip;
    std::optional<std::array<float, 3>> bias;
    std::optional<std::array<float, 4>> blend;
    std::optional<std::array<double, 6>> viewport;
    std::optional<std::array<NSUInteger, 4>> scissor;
    std::optional<std::array<uint32_t, 2>> stencil;
};
static RenderStateCache& CurrentRenderState() {
    static RenderStateCache cache;
    const auto serial = MetalContext::Instance().EncoderSerial();
    static uint64_t last_replay=0;
    const auto replay=PreparedRender::Enabled()?PreparedRender::Get().ReplayGeneration():0;
    if (cache.serial != serial || replay!=last_replay) {
        cache = {};
        cache.serial = serial;
        last_replay=replay;
    }
    return cache;
}

// Optional diagnostic control file. Sample only once per guest flip; the
// default path does not touch the filesystem. Slots continue to be updated
// while bypassed, so re-enabling the cache does not resurrect stale state.
static bool BypassRenderStateCache() {
    static const bool always_bypass = KYTY_ENV("KYTY_NO_RENDER_STATE_CACHE") != nullptr;
    static const char* control = KYTY_ENV("KYTY_RENDER_STATE_CACHE_CONTROL");
    if (always_bypass || control == nullptr) return always_bypass;
    static uint64_t last_flip = ~uint64_t(0);
    static bool bypass = false;
    const auto flip = Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
    if (flip != last_flip) {
        const bool next = access(control, F_OK) == 0;
        if (next != bypass || last_flip == ~uint64_t(0))
            std::fprintf(stderr, "[RenderStateAB] flip=%llu cache=%s\n", (unsigned long long)flip, next ? "off" : "on");
        last_flip = flip;
        bypass = next;
    }
    return bypass;
}

enum class RenderCacheGroup : unsigned { Pipeline=1, Depth=2, Raster=4, Viewport=8, Scissor=16, Bias=32, Stencil=64, Blend=128 };
static unsigned RenderStateMask() {
    static const char* path=KYTY_ENV("KYTY_RENDER_STATE_MASK_CONTROL");
    if(!path)return 255;
    static uint64_t last=~uint64_t(0);
    static unsigned mask=0;
    const auto flip=Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed);
    if(flip!=last) {
        last=flip;
        unsigned next=0;char extra=0;
        if(FILE* f=std::fopen(path,"r")) {
            if(std::fscanf(f,"%u %c",&next,&extra)!=1 || next>255)next=0;
            std::fclose(f);
        }
        if(next!=mask)std::fprintf(stderr,"[RenderStateMask] flip=%llu mask=%u\n",(unsigned long long)flip,next);
        mask=next;
    }
    return mask;
}
template <class T>
static bool RenderStateChanged(std::optional<T>& slot, const T& value,RenderCacheGroup group) {
    const bool bypass = BypassRenderStateCache() || !(RenderStateMask() & static_cast<unsigned>(group));
    // Compare bit patterns: signed zero and NaN payloads must not be silently
    // replaced by floating-point equality. Slots are scalars or packed arrays.
    const bool changed = bypass || !slot || std::memcmp(&*slot, &value, sizeof(T)) != 0;
    if (changed) slot = value;
    static const bool stats = KYTY_ENV("KYTY_RENDER_STATE_STATS") != nullptr;
    if (stats) {
        static uint64_t calls = 0, skipped = 0;
        ++calls;
        skipped += !changed;
        if (calls % 100000 == 0)
            std::fprintf(stderr, "[RenderState] size=%zu calls=%llu skipped=%llu\n", sizeof(T),
                         (unsigned long long)calls, (unsigned long long)skipped);
    }
    return changed;
}

using PR=PreparedRender;
static PR::Packet* CaptureRenderState() {
    if(!PR::Enabled())return nullptr;
    auto& prep=PR::Get();
    if(auto p=prep.Current())return p;
    prep.BeforeSerialState();
    return nullptr;
}
void MetalDrawExecutor::SetRenderPipeline(id<MTLRenderPipelineState> pipeline) {
    if(auto p=CaptureRenderState()){
        m_has_render_pipeline=pipeline!=nil;
        if(pipeline)p->Add(PR::Op::Pipeline,pipeline);
        return;
    }
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && pipeline) {
		if (RenderStateChanged(CurrentRenderState().pipeline, reinterpret_cast<uintptr_t>((__bridge void*)pipeline),RenderCacheGroup::Pipeline))
			[encoder setRenderPipelineState:pipeline];
		m_has_render_pipeline = true;
	} else {
		m_has_render_pipeline = false;
	}
}

void MetalDrawExecutor::SetDepthStencil(id<MTLDepthStencilState> depth_stencil) {
    if(auto p=CaptureRenderState()){if(depth_stencil)p->Add(PR::Op::Depth,depth_stencil);return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && depth_stencil) {
		if (RenderStateChanged(CurrentRenderState().depth_stencil, reinterpret_cast<uintptr_t>((__bridge void*)depth_stencil),RenderCacheGroup::Depth))
			[encoder setDepthStencilState:depth_stencil];
	}
}

static MTLWinding s_last_winding = MTLWindingClockwise;

void MetalDrawExecutor::SetRasterizerState(const MetalRasterizerState& rasterizer) {
    if(auto p=CaptureRenderState()){
        p->Add(PR::Op::Cull,nil,{rasterizer.cull_mode});
        s_last_winding=rasterizer.winding;
        p->Add(PR::Op::Winding,nil,{rasterizer.winding});
        p->Add(PR::Op::Fill,nil,{rasterizer.fill_mode});
        p->Add(PR::Op::Clip,nil,{rasterizer.depth_clip_mode});
        p->Add(PR::Op::Bias,nil,{PR::Bits(rasterizer.depth_bias_enable?rasterizer.depth_bias_constant:0.f),
            PR::Bits(rasterizer.depth_bias_enable?rasterizer.depth_bias_slope:0.f),
            PR::Bits(rasterizer.depth_bias_enable?rasterizer.depth_bias_clamp:0.f)});
        return;
    }
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder) {
		return;
	}

	static const bool s_log_vp = KYTY_ENV("KYTY_LOG_VP") != nullptr;
	if (s_log_vp) {
		std::fprintf(stderr, "[VpRast] cull=%lu winding=%lu fill=%lu\n", (unsigned long)rasterizer.cull_mode,
		             (unsigned long)rasterizer.winding, (unsigned long)rasterizer.fill_mode);
	}
	auto& state = CurrentRenderState();
	if (RenderStateChanged(state.cull, static_cast<NSUInteger>(rasterizer.cull_mode),RenderCacheGroup::Raster)) [encoder setCullMode:rasterizer.cull_mode];
	s_last_winding = rasterizer.winding;
	if (RenderStateChanged(state.winding, static_cast<NSUInteger>(rasterizer.winding),RenderCacheGroup::Raster)) [encoder setFrontFacingWinding:rasterizer.winding];
	if (RenderStateChanged(state.fill, static_cast<NSUInteger>(rasterizer.fill_mode),RenderCacheGroup::Raster)) [encoder setTriangleFillMode:rasterizer.fill_mode];
	if (RenderStateChanged(state.depth_clip, static_cast<NSUInteger>(rasterizer.depth_clip_mode),RenderCacheGroup::Raster)) [encoder setDepthClipMode:rasterizer.depth_clip_mode];

	// Encoder state outlives the draw: a draw without polygon offset must clear the previous draw's bias.
	const std::array<float, 3> bias = rasterizer.depth_bias_enable ?
	    std::array<float, 3>{rasterizer.depth_bias_constant, rasterizer.depth_bias_slope, rasterizer.depth_bias_clamp} :
	    std::array<float, 3>{0.f, 0.f, 0.f};
	if (RenderStateChanged(state.bias, bias,RenderCacheGroup::Bias)) [encoder setDepthBias:bias[0] slopeScale:bias[1] clamp:bias[2]];
}

void MetalDrawExecutor::SetViewport(double x, double y, double width, double height, double znear, double zfar) {
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder) {
		return;
	}

	// Guest/Vulkan viewports may carry a negative height to flip Y. Metal requires a
	// positive viewport height; translate the flip into the origin instead.
	bool flipped = false;
	if (height < 0.0) {
		y += height;
		height = -height;
		flipped = true;
	}
	// Experimental (KYTY_FLIP_WINDING=1): the Y flip mirrors the image and inverts triangle winding.
	// Not verified to change the output of the black draws; off by default.
	static const bool s_flip_winding = KYTY_ENV("KYTY_FLIP_WINDING") != nullptr;
	const MTLWinding winding = flipped && s_flip_winding ?
	    (s_last_winding == MTLWindingClockwise ? MTLWindingCounterClockwise : MTLWindingClockwise) : s_last_winding;
    if(auto p=CaptureRenderState()){
        p->Add(PR::Op::Winding,nil,{winding});
        p->Add(PR::Op::Viewport,nil,{PR::Bits(x),PR::Bits(y),PR::Bits(width),PR::Bits(height),PR::Bits(znear),PR::Bits(zfar)});
        return;
    }
    encoder=MetalContext::Instance().GetActiveRenderEncoder();
	auto& state = CurrentRenderState();
	if (RenderStateChanged(state.winding, static_cast<NSUInteger>(winding),RenderCacheGroup::Raster)) [encoder setFrontFacingWinding:winding];
	static const bool s_log_vp2 = KYTY_ENV("KYTY_LOG_VP") != nullptr;
	if (s_log_vp2) {
		std::fprintf(stderr, "[VpView] flip=%llu x=%g y=%g w=%g h=%g zn=%g zf=%g flipped=%d\n", static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)), x, y, width, height, znear, zfar, flipped ? 1 : 0);
	}
	MTLViewport vp {x, y, width, height, znear, zfar};
	if (RenderStateChanged(state.viewport, std::array<double, 6>{x,y,width,height,znear,zfar},RenderCacheGroup::Viewport)) [encoder setViewport:vp];
}

void MetalDrawExecutor::SetScissor(uint32_t x, uint32_t y, uint32_t width, uint32_t height) {
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder) {
		return;
	}

	width = x >= m_render_width ? 0 : std::min(width, m_render_width - x);
	height = y >= m_render_height ? 0 : std::min(height, m_render_height - y);
	m_scissor_empty = width == 0 || height == 0;
    if(auto p=CaptureRenderState()){if(!m_scissor_empty)p->Add(PR::Op::Scissor,nil,{x,y,width,height});return;}
    encoder=MetalContext::Instance().GetActiveRenderEncoder();
	if (m_scissor_empty) return;
	static const bool s_log_sc = KYTY_ENV("KYTY_LOG_VP") != nullptr;
	if (s_log_sc) {
		std::fprintf(stderr, "[VpScissor] flip=%llu rt=%ux%u x=%u y=%u w=%u h=%u\n",
		             static_cast<unsigned long long>(Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed)), m_render_width, m_render_height, x, y, width, height);
	}
	MTLScissorRect scissor {static_cast<NSUInteger>(x),
	                        static_cast<NSUInteger>(y),
	                        static_cast<NSUInteger>(width),
	                        static_cast<NSUInteger>(height)};
	if (RenderStateChanged(CurrentRenderState().scissor, std::array<NSUInteger, 4>{x,y,width,height},RenderCacheGroup::Scissor)) [encoder setScissorRect:scissor];
}

void MetalDrawExecutor::SetDepthBias(float depth_bias, float slope_scale, float clamp) {
    if(auto p=CaptureRenderState()){p->Add(PR::Op::Bias,nil,{PR::Bits(depth_bias),PR::Bits(slope_scale),PR::Bits(clamp)});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder) {
		if (RenderStateChanged(CurrentRenderState().bias, std::array<float, 3>{depth_bias,slope_scale,clamp},RenderCacheGroup::Bias))
			[encoder setDepthBias:depth_bias slopeScale:slope_scale clamp:clamp];
	}
}

void MetalDrawExecutor::SetStencilReferences(uint32_t front, uint32_t back) {
    if(auto p=CaptureRenderState()){p->Add(PR::Op::Stencil,nil,{front,back});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder) {
		if (RenderStateChanged(CurrentRenderState().stencil, std::array<uint32_t, 2>{front,back},RenderCacheGroup::Stencil))
			[encoder setStencilFrontReferenceValue:front backReferenceValue:back];
	}
}

void MetalDrawExecutor::SetStencilReference(uint32_t ref) {
    if(auto p=CaptureRenderState()){p->Add(PR::Op::Stencil,nil,{ref,ref});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder) {
		if (RenderStateChanged(CurrentRenderState().stencil, std::array<uint32_t, 2>{ref,ref},RenderCacheGroup::Stencil))
			[encoder setStencilReferenceValue:ref];
	}
}

void MetalDrawExecutor::SetBlendColor(float r, float g, float b, float a) {
    if(auto p=CaptureRenderState()){p->Add(PR::Op::Blend,nil,{PR::Bits(r),PR::Bits(g),PR::Bits(b),PR::Bits(a)});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder) {
		if (RenderStateChanged(CurrentRenderState().blend, std::array<float, 4>{r,g,b,a},RenderCacheGroup::Blend))
			[encoder setBlendColorRed:r green:g blue:b alpha:a];
	}
}

void MetalDrawExecutor::SetVertexBuffer(id<MTLBuffer> buffer, uint64_t offset, uint32_t index) {
    if(auto p=CaptureRenderState()){if(buffer)p->Add(PR::Op::VertexBuffer,buffer,{offset,index});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && buffer) {
		[encoder setVertexBuffer:buffer offset:static_cast<NSUInteger>(offset) atIndex:index];
	}
}

void MetalDrawExecutor::SetFragmentBuffer(id<MTLBuffer> buffer, uint64_t offset, uint32_t index) {
    if(auto p=CaptureRenderState()){if(buffer)p->Add(PR::Op::FragmentBuffer,buffer,{offset,index});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && buffer) {
		[encoder setFragmentBuffer:buffer offset:static_cast<NSUInteger>(offset) atIndex:index];
	}
}

void MetalDrawExecutor::SetFragmentTexture(id<MTLTexture> texture, uint32_t index) {
    if(auto p=CaptureRenderState()){if(texture)p->Add(PR::Op::FragmentTexture,texture,{index});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && texture) {
		[encoder setFragmentTexture:texture atIndex:index];
	}
}

void MetalDrawExecutor::SetFragmentSampler(id<MTLSamplerState> sampler, uint32_t index) {
    if(auto p=CaptureRenderState()){if(sampler)p->Add(PR::Op::FragmentSampler,sampler,{index});return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && sampler) {
		[encoder setFragmentSamplerState:sampler atIndex:index];
	}
}

void MetalDrawExecutor::SetVertexBytes(const void* bytes, size_t length, uint32_t index) {
    if(auto p=CaptureRenderState()){if(bytes&&length)p->Inline(PR::Op::VertexBytes,bytes,length,index);return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && bytes && length > 0) {
		[encoder setVertexBytes:bytes length:length atIndex:index];
	}
}

void MetalDrawExecutor::SetFragmentBytes(const void* bytes, size_t length, uint32_t index) {
    if(auto p=CaptureRenderState()){if(bytes&&length)p->Inline(PR::Op::FragmentBytes,bytes,length,index);return;}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder && bytes && length > 0) {
		[encoder setFragmentBytes:bytes length:length atIndex:index];
	}
}

void MetalDrawExecutor::SetComputeBytes(const void* bytes, size_t length, uint32_t index) {
	id<MTLComputeCommandEncoder> encoder = MetalContext::Instance().GetActiveComputeEncoder();
	if (encoder && bytes && length > 0) {
		[encoder setBytes:bytes length:length atIndex:index];
	}
}

void MetalDrawExecutor::UseResource(id<MTLResource> resource, MTLResourceUsage usage) {
	if (!resource) return;
    if(PR::Enabled())if(auto p=PR::Get().Current()){
        p->Add(PR::Op::Resource,resource,{uint64_t(usage)});
        p->writable|=(usage&MTLResourceUsageWrite)!=0;
        return;
    }
    static const bool memo_enabled=KYTY_ENV("KYTY_METAL_FAST_RESIDENCY")!=nullptr;
    if(memo_enabled) {
        // Cache collisions and thread switches only repeat declarations.
        static thread_local ResidencyMemo<> memo;
        auto& ctx=MetalContext::Instance();const auto serial=ctx.EncoderSerial();
        const auto key=reinterpret_cast<uintptr_t>((__bridge void*)resource);
        if(memo.Contains(serial,key,static_cast<uint32_t>(usage)))return;
        auto render=ctx.GetActiveRenderEncoder();auto compute=ctx.GetActiveComputeEncoder();
        if(render)[render useResource:resource usage:usage stages:MTLRenderStageVertex|MTLRenderStageFragment|MTLRenderStageMesh];
        if(compute)[compute useResource:resource usage:usage];
        if(render || compute)memo.Record(serial,key,static_cast<uint32_t>(usage));
        return;
    }
	// Residency declared on an encoder lasts for the whole encoder, and every draw used to declare all the buffers and textures it
	// binds again (hundreds per draw, the same guest-memory chunks over and over; with the GPU capture layer each call is far dearer).
	// Declare a resource once per encoder per usage.
	{
		static std::mutex                             s_mutex;
		static uint64_t                               s_serial = ~0ull;
		static std::unordered_map<uintptr_t, uint32_t> s_declared;
		std::lock_guard<std::mutex> lock(s_mutex);
		const uint64_t serial = MetalContext::Instance().EncoderSerial();
		if (serial != s_serial) {
			s_declared.clear();
			s_serial = serial;
		}
		uint32_t& mask = s_declared[reinterpret_cast<uintptr_t>((__bridge void*)resource)];
		if ((mask & static_cast<uint32_t>(usage)) == static_cast<uint32_t>(usage)) return;
		mask |= static_cast<uint32_t>(usage);
	}
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (encoder) {
		[encoder useResource:resource usage:usage stages:MTLRenderStageVertex |
		                                            MTLRenderStageFragment | MTLRenderStageMesh];
	}
	id<MTLComputeCommandEncoder> c_encoder = MetalContext::Instance().GetActiveComputeEncoder();
	if (c_encoder) {
		[c_encoder useResource:resource usage:usage];
	}
}


// KYTY_MTL_SPLIT_DRAWS=1 (from flip KYTY_MTL_SYNC_EACH_FROM): every draw ends its render pass and its command buffer (commit without waiting), so the
// buffer a GPU hang names (watchdog, KYTY_MTL_GPU_TIME=1) holds that one draw. Later draws reopen the pass with the loaded contents. Called under the
// renderer mutex (a destructor of the draw function would run after it and race with Flush on the present thread).
void MetalDrawExecutor::FinishDrawBatch(bool last_in_batch,uint32_t units) {
    static const bool on=KYTY_ENV("KYTY_MTL_SPLIT_DRAWS")!=nullptr;
    static const uint64_t from=KYTY_ENV("KYTY_MTL_SYNC_EACH_FROM")?std::strtoull(KYTY_ENV("KYTY_MTL_SYNC_EACH_FROM"),nullptr,0):0ull;
    static const uint32_t limit=[] {
        const char* v=KYTY_ENV("KYTY_METAL_RENDER_BATCH_LIMIT");if(!v)return 0u;
        char* end=nullptr;const unsigned long n=std::strtoul(v,&end,10);
        return end!=v && !*end && n>=1 && n<=256?static_cast<uint32_t>(n):0u;
    }();
    auto& ctx=MetalContext::Instance();
    if(!ctx.GetActiveRenderEncoder())return;
    if(s_hdr_pass){
        ++s_hdr_pass->draws;
        const auto label=s_hdr_label.empty()?std::string("unlabelled"):s_hdr_label;
        if(s_hdr_pass->labels.size()<32)s_hdr_pass->labels.push_back(label);
        else ++s_hdr_pass->omitted;
    }
    const bool full=ctx.GuestRenderBatchFull(limit,units);
    // Keep all draw arguments, bindings and encoder state intact until
    // the last entry of a single guest multi-draw command.
    if(!last_in_batch)return;
    const bool split=on && TraceWindow::g_flip.load(std::memory_order_relaxed)>=from;
    if(!split && !full)return;
    if(full && !split){
        static uint64_t submissions=0;
        if(++submissions<=5 || submissions%1000==0)
            std::fprintf(stderr,"[RenderBatch] limit=%u submissions=%llu\n",limit,(unsigned long long)submissions);
    }
    EndRenderPass();ctx.CommitCommandBuffer(false);
}

void MetalDrawExecutor::Draw(Prospero::PrimitiveType prim_type,
                             uint32_t vertex_count,
                             uint32_t instance_count,
                             uint32_t first_vertex,
                             uint32_t first_instance) {
	FaultSignpost(MetalContext::Instance().GetActiveRenderEncoder());
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	{
		static std::atomic<uint64_t> s_calls {0};
		static std::atomic<uint64_t> s_skipped {0};
		const uint64_t call = s_calls.fetch_add(1);
		if (!encoder || !m_has_render_pipeline || m_scissor_empty || vertex_count == 0 || instance_count == 0) {
			const uint64_t skipped = s_skipped.fetch_add(1) + 1;
			if (call < 10 || call % 2000 == 0) {
				std::fprintf(stderr, "[Draw] skip calls=%llu skipped=%llu enc=%d pipe=%d vtx=%u\n",
				             (unsigned long long)call, (unsigned long long)skipped,
				             encoder ? 1 : 0, m_has_render_pipeline ? 1 : 0, vertex_count);
			}
			return;
		}
		if (call % 2000 == 0) {
			std::fprintf(stderr, "[Draw] ok calls=%llu skipped=%llu\n",
			             (unsigned long long)call, (unsigned long long)s_skipped.load());
		}
	}

	if (Prospero::UsesTriangleFan(prim_type) && vertex_count > 3) {
        if(PR::Enabled() && PR::Get().Current()) {PR::Get().Cancel();encoder=MetalContext::Instance().GetActiveRenderEncoder();}
		// Metal has no triangle fan topology. Index each triangle back to the
		// first guest vertex while preserving the shader's vertex/instance IDs.
		const auto index_count = static_cast<uint64_t>(vertex_count - 2u) * 3u;
		id<MTLBuffer> buffer = nil;
		NSUInteger offset = 0;
		if (vertex_count == 4) {
			static id<MTLBuffer> quad = nil;
			if (!quad || quad.device != encoder.device) {
				const uint32_t corners[] = {0, 1, 2, 0, 2, 3};
				quad = [encoder.device newBufferWithBytes:corners length:sizeof(corners) options:MTLResourceStorageModeShared];
			}
			buffer = quad;
		}
		if (!buffer) {
			const auto indices = MetalBufferManager::Instance().AllocateDynamic(index_count * sizeof(uint32_t), alignof(uint32_t));
			if (!indices.IsValid() || indices.cpu_addr == nullptr) return;
			auto* data = static_cast<uint32_t*>(indices.cpu_addr);
			for (uint32_t i = 1; i < vertex_count - 1u; ++i) {
				*data++ = 0;
				*data++ = i;
				*data++ = i + 1u;
			}
			buffer = indices.buffer;
			offset = indices.offset;
		}
		PassTimerItem();
		[encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
		                    indexCount:index_count
		                     indexType:MTLIndexTypeUInt32
		                   indexBuffer:buffer
		             indexBufferOffset:offset
		                 instanceCount:instance_count
		                     baseVertex:first_vertex
		                   baseInstance:first_instance];
		FinishDrawBatch();
		return;
	}

	MTLPrimitiveType mtl_prim = TranslatePrimitiveType(prim_type);
	// RECTLIST: three corners define a rectangle; the vertex shader wrapper synthesises vertex 3, so a single
	// rectangle is drawn as a four-vertex strip (two triangles).
	if (Prospero::IsRectList(prim_type) && vertex_count == 3) {
		mtl_prim     = MTLPrimitiveTypeTriangleStrip;
		vertex_count = 4;
	}
    if(PR::Enabled())if(auto p=PR::Get().Current()){
        p->Add(PR::Op::Draw,nil,{mtl_prim,first_vertex,vertex_count,instance_count,first_instance});
        PR::Get().Complete();FinishDrawBatch();return;
    }
	PassTimerItem();
	[encoder drawPrimitives:mtl_prim
	            vertexStart:first_vertex
	            vertexCount:vertex_count
	          instanceCount:instance_count
	           baseInstance:first_instance];
	FinishDrawBatch();
}

bool MetalDrawExecutor::DrawMesh(uint32_t groups, uint32_t instances, uint32_t threads) {
	auto encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder || !m_has_render_pipeline || m_scissor_empty || groups == 0 || instances == 0) {
		return false;
	}
	FaultSignpost(encoder);
	PassTimerItem();
	[encoder drawMeshThreadgroups:MTLSizeMake(groups, instances, 1)
	 threadsPerObjectThreadgroup:MTLSizeMake(0, 0, 0)
	   threadsPerMeshThreadgroup:MTLSizeMake(threads, 1, 1)];
	FinishDrawBatch();
	return true;
}

void MetalDrawExecutor::DrawIndirect(Prospero::PrimitiveType prim_type, id<MTLBuffer> args_buffer,
                                     uint64_t args_offset, bool last_in_batch) {
	FaultSignpost(MetalContext::Instance().GetActiveRenderEncoder());
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder || !m_has_render_pipeline || m_scissor_empty || args_buffer == nil) {
		return;
	}
	// Expanded nonindexed RECTLIST arguments contain four vertices, which
	// must form two triangles. The indexed RECTLIST path uses a triangle list.
	const MTLPrimitiveType primitive = Prospero::IsRectList(prim_type) ? MTLPrimitiveTypeTriangleStrip
	                                                                : TranslatePrimitiveType(prim_type);
	PassTimerItem();
	[encoder drawPrimitives:primitive
	         indirectBuffer:args_buffer
	   indirectBufferOffset:args_offset];
	FinishDrawBatch(last_in_batch);
}

void MetalDrawExecutor::DrawIndexedIndirect(Prospero::PrimitiveType prim_type, MTLIndexType index_type,
                                             id<MTLBuffer> index_buffer, uint64_t index_offset,
                                             id<MTLBuffer> args_buffer, uint64_t args_offset, bool last_in_batch) {
	FaultSignpost(MetalContext::Instance().GetActiveRenderEncoder());
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder || !m_has_render_pipeline || m_scissor_empty || index_buffer == nil || args_buffer == nil) {
		return;
	}
	PassTimerItem();
	[encoder drawIndexedPrimitives:TranslatePrimitiveType(prim_type)
	                     indexType:index_type
	                   indexBuffer:index_buffer
	             indexBufferOffset:index_offset
	                indirectBuffer:args_buffer
	          indirectBufferOffset:args_offset];
	FinishDrawBatch(last_in_batch);
}

void MetalDrawExecutor::DrawIndexed(Prospero::PrimitiveType prim_type,
                                    uint32_t index_count,
                                    id<MTLBuffer> index_buffer,
                                    uint64_t index_buffer_offset,
                                    MTLIndexType index_type,
                                    uint32_t instance_count,
                                    int32_t base_vertex,
                                    uint32_t first_instance) {
	FaultSignpost(MetalContext::Instance().GetActiveRenderEncoder());
	id<MTLRenderCommandEncoder> encoder = MetalContext::Instance().GetActiveRenderEncoder();
	if (!encoder || !m_has_render_pipeline || m_scissor_empty || index_count == 0 || instance_count == 0 || !index_buffer) {
		return;
	}

	const MTLPrimitiveType mtl_prim = TranslatePrimitiveType(prim_type);
    if(PR::Enabled())if(auto p=PR::Get().Current()){
        p->Add(PR::Op::Indexed,index_buffer,{mtl_prim,index_count,index_type,index_buffer_offset,instance_count,
            uint64_t(uint32_t(base_vertex))|(uint64_t(first_instance)<<32)});
        PR::Get().Complete();FinishDrawBatch();return;
    }
	PassTimerItem();
	[encoder drawIndexedPrimitives:mtl_prim
	                    indexCount:index_count
	                     indexType:index_type
	                   indexBuffer:index_buffer
	             indexBufferOffset:static_cast<NSUInteger>(index_buffer_offset)
	                 instanceCount:instance_count
	                    baseVertex:base_vertex
	                  baseInstance:first_instance];
	FinishDrawBatch();
}

bool MetalDrawExecutor::BeginComputePass() {
    m_native_serial=UINT64_MAX;m_native_graph.Reset();
    m_compute_dependencies.Reset();
    m_compute_schedule_serial=UINT64_MAX;
	MetalContext::Instance().EndCurrentEncoder();

	id<MTLCommandBuffer> cmd_buf = MetalContext::Instance().GetCurrentCommandBuffer();
	if (!cmd_buf) {
		return false;
	}

	MTLComputePassDescriptor*    timed   = PassTimerComputeDescriptor(cmd_buf);
	id<MTLComputeCommandEncoder> encoder = timed != nil ? [cmd_buf computeCommandEncoderWithDescriptor:timed] : [cmd_buf computeCommandEncoder];
	if (!encoder) {
		return false;
	}
	OrderBegin(encoder);
	if (FaultInfoOn()) encoder.label = @"compute";

	MetalContext::Instance().SetActiveComputeEncoder(encoder);
	m_has_compute_pipeline = false;
	return true;
}

void MetalDrawExecutor::PrepareNativePacket(){
    auto& ctx=MetalContext::Instance();
    if(!ctx.GetActiveComputeEncoder() || ctx.EncoderSerial()!=m_native_serial || ctx.HasPendingEncoderFills())
        ctx.EndCurrentEncoder();
}
static bool NativeBarrierFrontierEnabled(uint64_t packets){
    static const char* control=KYTY_ENV("KYTY_METAL_NATIVE_BARRIER_CONTROL");
    static bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_NATIVE_BARRIER_FRONTIER");return v&&v[0]=='1';}();
    if(control && packets%2048==0){
        if(FILE* f=std::fopen(control,"r")){
            unsigned n=0;char extra=0;
            if(std::fscanf(f,"%u %c",&n,&extra)==1 && n<=1){
                if(enabled!=(n!=0) || !packets)
                    std::fprintf(stderr,"[NativeBarrierMode] mode=%u packets=%llu\n",n,(unsigned long long)packets);
                enabled=n!=0;
            }
            std::fclose(f);
        }
    }
    return enabled;
}

bool MetalDrawExecutor::EncodeNativePacket(const NativeComputePacket& packet){
    using D=ResourceGraph::Decision;
    auto& ctx=MetalContext::Instance();
    if(!packet.pipeline)return false;
    const bool same=ctx.GetActiveComputeEncoder() && ctx.EncoderSerial()==m_native_serial && !ctx.HasPendingEncoderFills();
    if(!same)m_native_graph.Reset();
    const auto previous=m_native_packet_reuses+m_native_packet_epochs+m_native_packet_fallback;
    const bool frontier=NativeBarrierFrontierEnabled(previous);
    bool ordered=false;
    auto decision=packet.complete?m_native_graph.Classify(packet.accesses,frontier,&ordered):D::Unknown;
    if(same && ordered){++m_native_packet_ordered;if(frontier)++m_native_packet_elided;}
    // The earlier distinct-wrapper M4 fixture proved that an encoder
    // barrier alone cannot establish raw alias visibility. Use actual
    // completion before this known alias. Unknown resources take the
    // original serial path, never assert independence.
    if(same && decision==D::Alias){
        ctx.CommitCommandBuffer(true);++m_native_packet_alias;
    }
    if(decision==D::Unknown || decision==D::Full){
        if(decision==D::Full)++m_native_packet_full;
        ++m_native_packet_fallback;
        if(!BeginComputePass())return false;
    }else{
        if(!same||decision==D::Alias){
            ctx.EndCurrentEncoder();m_native_graph.Reset();
            auto cb=ctx.GetCurrentCommandBuffer();
            if(!cb)return false;
            auto enc=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if(!enc)return false;
            OrderBegin(enc);ctx.SetActiveComputeEncoder(enc);
            m_native_serial=ctx.EncoderSerial();++m_native_packet_epochs;
        }else{
            ++m_native_packet_reuses;
            if(decision==D::Barrier){
                [ctx.GetActiveComputeEncoder() memoryBarrierWithScope:MTLBarrierScopeBuffers|MTLBarrierScopeTextures];
                m_native_graph.RecordFullBarrier();
                ++m_native_packet_barriers;
            }
        }
        if(!m_native_graph.Append(packet.accesses))std::abort();
    }
    auto enc=ctx.GetActiveComputeEncoder();
    if(!enc)return false;
    packet.Encode(enc);m_has_compute_pipeline=true;
    const auto total=m_native_packet_reuses+m_native_packet_epochs+m_native_packet_fallback;
    if(total<=4 || total%2048==0)
        std::fprintf(stderr,"[NativePacketGraph] packets=%llu epochs=%llu reused=%llu barriers=%llu alias_waits=%llu fallback=%llu full=%llu frontier=%u ordered=%llu elided=%llu\n",
            (unsigned long long)total,(unsigned long long)m_native_packet_epochs,(unsigned long long)m_native_packet_reuses,
            (unsigned long long)m_native_packet_barriers,(unsigned long long)m_native_packet_alias,
            (unsigned long long)m_native_packet_fallback,(unsigned long long)m_native_packet_full,unsigned(frontier),
            (unsigned long long)m_native_packet_ordered,(unsigned long long)m_native_packet_elided);
    return true;
}

bool MetalDrawExecutor::BeginGuestComputePass(std::span<const ComputeAccessRange> accesses) {
    using A=ComputeDependencyWindow::Admission;
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_COMPUTE_DEPENDENCIES");return v&&v[0]=='1';}();
    auto& ctx=MetalContext::Instance();
    if(!enabled || accesses.empty() || PassTimerEnabled() || EncoderFencesEnabled() ||
       FaultInfoOn() || KYTY_ENV("KYTY_MTL_SYNC_EACH") || KYTY_ENV("KYTY_MTL_SPLIT_OPS") ||
       KYTY_ENV("KYTY_SYNC_ENCODERS")) {
        ++m_compute_serial;return BeginComputePass();
    }
    auto admission=m_compute_dependencies.Classify(accesses);
    if(admission==A::Invalid){++m_compute_serial;return BeginComputePass();}
    auto encoder=ctx.GetActiveComputeEncoder();
    const bool same_epoch=encoder && m_compute_schedule_serial==ctx.EncoderSerial() && !ctx.HasPendingEncoderFills();
    if(same_epoch && admission==A::AliasWait) {
        // Real completion is the only tested cross-wrapper visibility
        // boundary. Never pretend that an encoder transition proves it.
        ctx.CommitCommandBuffer(true);
        ++m_compute_alias_waits;
    }
    if(!same_epoch || admission==A::AliasWait) {
        ctx.EndCurrentEncoder();m_compute_dependencies.Reset();
        auto cb=ctx.GetCurrentCommandBuffer();
        if(!cb)return false;
        encoder=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if(!encoder){++m_compute_serial;return BeginComputePass();}
        OrderBegin(encoder);ctx.SetActiveComputeEncoder(encoder);
        m_compute_schedule_serial=ctx.EncoderSerial();++m_compute_epochs;
        admission=m_compute_dependencies.Classify(accesses);
    } else {
        ++m_compute_reuses;
    }
    if(admission==A::Barrier) {
        // Same-object dependency; do not discard earlier physical history.
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ++m_compute_barriers;
    } else if(admission!=A::Independent)std::abort();
    m_compute_dependencies.Append(accesses);
    m_has_compute_pipeline=false;
    const auto total=m_compute_epochs+m_compute_reuses;
    if(total<=4 || total%4096==0)
        std::fprintf(stderr,"[ComputeDependencies] admitted=%llu encoders=%llu reused=%llu barriers=%llu serial_fallback=%llu alias_waits=%llu\n",
            (unsigned long long)total,(unsigned long long)m_compute_epochs,(unsigned long long)m_compute_reuses,
            (unsigned long long)m_compute_barriers,(unsigned long long)m_compute_serial,(unsigned long long)m_compute_alias_waits);
    return true;
}

void MetalDrawExecutor::EndComputePass() {
	m_has_compute_pipeline = false;
	MetalContext::Instance().EndCurrentEncoder();
}

void MetalDrawExecutor::SetComputePipeline(id<MTLComputePipelineState> pipeline) {
	id<MTLComputeCommandEncoder> encoder = MetalContext::Instance().GetActiveComputeEncoder();
	if (encoder && pipeline) {
		[encoder setComputePipelineState:pipeline];
		m_has_compute_pipeline = true;
	} else {
		m_has_compute_pipeline = false;
	}
}

void MetalDrawExecutor::SetComputeBuffer(id<MTLBuffer> buffer, uint64_t offset, uint32_t index) {
	id<MTLComputeCommandEncoder> encoder = MetalContext::Instance().GetActiveComputeEncoder();
	if (encoder && buffer) {
		[encoder setBuffer:buffer offset:static_cast<NSUInteger>(offset) atIndex:index];
	}
}

void MetalDrawExecutor::SetComputeTexture(id<MTLTexture> texture, uint32_t index) {
	id<MTLComputeCommandEncoder> encoder = MetalContext::Instance().GetActiveComputeEncoder();
	if (encoder && texture) {
		[encoder setTexture:texture atIndex:index];
	}
}

// KYTY_MTL_SPLIT_OPS=1 (with KYTY_MTL_SYNC_EACH_FROM=<flip>): every compute dispatch ends its command buffer (commit without waiting), so the
// buffer the GPU watchdog names holds that one dispatch (label with KYTY_MTL_GPU_TIME=1) and the run stays close to full speed.
static bool SplitOpsActive() {
	static const bool on = KYTY_ENV("KYTY_MTL_SPLIT_OPS") != nullptr;
	static const uint64_t from = KYTY_ENV("KYTY_MTL_SYNC_EACH_FROM") != nullptr ? std::strtoull(KYTY_ENV("KYTY_MTL_SYNC_EACH_FROM"), nullptr, 0) : 0ull;
	return on && Libs::Graphics::TraceWindow::g_flip.load(std::memory_order_relaxed) >= from;
}

// Bounded guest-compute submission avoids a single huge CB without the
// overhead of one CB per dispatch. All physical submissions still use the
// ordinary MetalContext queue prefix, completion and in-flight protection.
static bool ComputeBatchFull() {
    static const uint32_t limit=[] {
        const char* v=KYTY_ENV("KYTY_METAL_COMPUTE_BATCH_LIMIT");
        if(!v)return 0u;
        char* end=nullptr;const unsigned long n=std::strtoul(v,&end,10);
        return end!=v && !*end && n>=1 && n<=128 ? static_cast<uint32_t>(n):0u;
    }();
    if(!MetalContext::Instance().GuestComputeBatchFull(limit))return false;
    static uint64_t submissions=0;
    if(++submissions<=5 || submissions%1000==0)
        std::fprintf(stderr,"[ComputeBatch] limit=%u submissions=%llu\n",limit,(unsigned long long)submissions);
    return true;
}

static void SplitOp(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
	char extra[96];
	std::snprintf(extra, sizeof(extra), "groups=%ux%ux%u threads=%ux%ux%u; ", gx, gy, gz, tx, ty, tz);
	if (GpuTimeOn() || WatchdogOpsOn()) {
		std::lock_guard lock(s_cb_ops_mutex);
		if (s_omitted_ops) s_last_omitted_op += extra;
		else if (s_cb_ops.size() < 16000) s_cb_ops += extra;
	}
	MetalContext::Instance().CommitCommandBuffer(false);
}

// KYTY_MTL_SYNC_EACH: commit and wait for the dispatch just encoded; the begin line is printed first so a hung op is the last begin.
// KYTY_MTL_SYNC_EACH=quiet: only the commit and wait (no lines, no pause), fast enough to reach the menu: tells a race between a
// dispatch and later encode-time CPU work (uploads from guest memory) from a wrong result.
static void SyncEachOp(const char* kind, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
	static const bool s_quiet = KYTY_ENV("KYTY_MTL_SYNC_EACH") != nullptr && std::string_view(KYTY_ENV("KYTY_MTL_SYNC_EACH")) == "quiet";
	if (s_quiet) {
		MetalContext::Instance().CommitCommandBuffer(true);
		return;
	}
	std::fprintf(stderr, "[SyncOp] begin %s %s groups=%ux%ux%u threads=%ux%ux%u\n", kind, s_fault_op.c_str(), gx, gy, gz, tx, ty, tz);
	std::fflush(stderr);
	const auto t0 = std::chrono::steady_clock::now();
	MetalContext::Instance().CommitCommandBuffer(true);
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	usleep(3000);
	std::fprintf(stderr, "[SyncOp] end %s %s ms=%.1f%s\n", kind, s_fault_op.c_str(), ms, ms > 500.0 ? " SLOW" : "");
}

void MetalDrawExecutor::Dispatch(uint32_t group_x, uint32_t group_y, uint32_t group_z,
                                 uint32_t threads_per_group_x, uint32_t threads_per_group_y, uint32_t threads_per_group_z) {
	FaultSignpost(MetalContext::Instance().GetActiveComputeEncoder());
	static std::atomic<uint32_t> s_dispatch_total {0};
	static std::atomic<uint32_t> s_dispatch_dropped {0};
	id<MTLComputeCommandEncoder> encoder = MetalContext::Instance().GetActiveComputeEncoder();
	const uint32_t total = s_dispatch_total.fetch_add(1) + 1;
	if (!encoder || !m_has_compute_pipeline || group_x == 0 || group_y == 0 || group_z == 0) {
		CountDispatchStat(!encoder ? 4 : !m_has_compute_pipeline ? 3 : 5);
		// Dropped dispatch: no encoder, no pipeline, or an empty grid. Must stay 0 on a healthy run.
		const uint32_t dropped = s_dispatch_dropped.fetch_add(1) + 1;
		if (dropped <= 20 || dropped % 500 == 0) {
			std::fprintf(stderr, "[DispatchDrop] dropped=%u of total=%u encoder=%d pipeline=%d groups=%ux%ux%u\n", dropped, total,
			             encoder ? 1 : 0, m_has_compute_pipeline ? 1 : 0, group_x, group_y, group_z);
		}
		return;
	}
	if (total % 2000 == 0) {
		std::fprintf(stderr, "[DispatchStats] total=%u dropped=%u\n", total, s_dispatch_dropped.load());
	}

	MTLSize threadgroups = MTLSizeMake(group_x, group_y, group_z);
	MTLSize threads_per_group = MTLSizeMake(threads_per_group_x, threads_per_group_y, threads_per_group_z);

	CountDispatchStat(2);
	PassTimerItem();
	[encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads_per_group];
	// KYTY_MTL_SYNC_EACH=1: run this dispatch to completion alone, so validation/fault reports printed
	// between the begin/end markers belong to this op (shader hash in the op label). The end line carries the wall time of the
	// op (it also covers draws recorded since the previous commit); an op that never ends is the one a GPU hang is in.
	if (SyncEachActive()) {
		SyncEachOp("dispatch", group_x, group_y, group_z, threads_per_group_x, threads_per_group_y, threads_per_group_z);
	} else if (SplitOpsActive() || ComputeBatchFull()) {
		SplitOp(group_x, group_y, group_z, threads_per_group_x, threads_per_group_y, threads_per_group_z);
	}
}

void MetalDrawExecutor::DispatchIndirect(id<MTLBuffer> indirect_args, uint64_t indirect_offset,
                                         uint32_t threads_per_group_x, uint32_t threads_per_group_y, uint32_t threads_per_group_z) {
	FaultSignpost(MetalContext::Instance().GetActiveComputeEncoder());
	id<MTLComputeCommandEncoder> encoder = MetalContext::Instance().GetActiveComputeEncoder();
	if (!encoder || !m_has_compute_pipeline || !indirect_args) {
		CountDispatchStat(!encoder ? 4 : 3);
		return;
	}
	if (indirect_offset % 4 != 0 || indirect_offset > indirect_args.length ||
	    indirect_args.length - indirect_offset < sizeof(MTLDispatchThreadgroupsIndirectArguments)) return;

	MTLSize threads_per_group = MTLSizeMake(threads_per_group_x, threads_per_group_y, threads_per_group_z);
	// MetalRenderer prepares these counts on the GPU, in order after their
	// producer. Host reads/writes here would race that producer.
	CountDispatchStat(2);
	PassTimerItem();
	[encoder dispatchThreadgroupsWithIndirectBuffer:indirect_args
	                           indirectBufferOffset:static_cast<NSUInteger>(indirect_offset)
	                          threadsPerThreadgroup:threads_per_group];
	if (SyncEachActive()) {
		SyncEachOp("indirect(gpu-counts)", 0, 0, 0, threads_per_group_x, threads_per_group_y, threads_per_group_z);
	} else if (SplitOpsActive() || ComputeBatchFull()) {
		SplitOp(0, 0, 0, threads_per_group_x, threads_per_group_y, threads_per_group_z);
	}
}

} // namespace Libs::Graphics::Metal
