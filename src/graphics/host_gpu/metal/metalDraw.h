#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALDRAW_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALDRAW_H_

#include "common/common.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/metal/metalBuffer.h"
#include "graphics/host_gpu/metal/metalComputeDependencies.h"
#include "graphics/host_gpu/metal/metalResourceGraph.h"
#include "graphics/host_gpu/metal/metalPipeline.h"
#include "graphics/host_gpu/metal/metalTexture.h"

#include <array>
#include <cstdint>
#include <memory>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
typedef void* id;
typedef unsigned long NSUInteger;
enum MTLPrimitiveType : NSUInteger;
enum MTLIndexType : NSUInteger;
enum MTLLoadAction : NSUInteger;
enum MTLStoreAction : NSUInteger;
struct MTLViewport {
	double originX, originY, width, height, znear, zfar;
};
struct MTLScissorRect {
	NSUInteger x, y, width, height;
};
#endif

namespace Libs::Graphics::Metal {

MTLPrimitiveType TranslatePrimitiveType(Prospero::PrimitiveType type);
MTLIndexType     TranslateIndexType(Prospero::IndexType type);

struct MetalColorAttachmentConfig {
#ifdef __OBJC__
	id<MTLTexture>  texture      = nil;
#else
	id              texture      = nullptr;
#endif
	uint32_t        level        = 0;
	uint32_t        slice        = 0;
	MTLLoadAction   load_action  = static_cast<MTLLoadAction>(0); // MTLLoadActionDontCare
	MTLStoreAction  store_action = static_cast<MTLStoreAction>(1); // MTLStoreActionStore
	double          clear_color[4] = {0.0, 0.0, 0.0, 1.0};
    uint64_t        guest_address=0; // diagnostic provenance, not part of pipeline identity
};

struct MetalDepthStencilAttachmentConfig {
#ifdef __OBJC__
	id<MTLTexture>  texture      = nil;
#else
	id              texture      = nullptr;
#endif
	uint32_t        level        = 0;
	uint32_t        slice        = 0;
	MTLLoadAction   load_action  = static_cast<MTLLoadAction>(0); // MTLLoadActionDontCare
	MTLStoreAction  store_action = static_cast<MTLStoreAction>(1); // MTLStoreActionStore
	double          clear_depth  = 1.0;
	uint32_t        clear_stencil = 0;
};

struct MetalRenderPassDesc {
	std::array<MetalColorAttachmentConfig, 8> color_attachments {};
	uint32_t                                 color_attachment_count = 0;
	MetalDepthStencilAttachmentConfig        depth_attachment {};
	MetalDepthStencilAttachmentConfig        stencil_attachment {};
	bool                                     has_depth   = false;
	bool                                     has_stencil = false;
};

#ifdef __OBJC__
// An unopened pass with only load/store attachments has no pixel-side effect.
// The caller must immediately execute the original draw in its later pass;
// clears, resolves, discard actions and memoryless attachments cannot defer.
inline bool CanDeferLoadOnlyRenderPass(const MetalRenderPassDesc& desc) {
    bool any=false;
    const auto safe=[&](const auto& att) {
        if(!att.texture)return true;
        any=true;
        return att.texture.storageMode!=MTLStorageModeMemoryless &&
               att.load_action==MTLLoadActionLoad && att.store_action==MTLStoreActionStore;
    };
    if(desc.color_attachment_count>desc.color_attachments.size())return false;
    for(uint32_t i=0;i<desc.color_attachment_count;++i)if(!safe(desc.color_attachments[i]))return false;
    if(desc.has_depth && !safe(desc.depth_attachment))return false;
    if(desc.has_stencil && !safe(desc.stencil_attachment))return false;
    return any;
}
// End an already encoded pass, preserving every attachment, then resume
// with loads rather than replaying a clear. Do not split memoryless,
// discard, resolve or unknown load/store passes.
inline bool CompileResumePass(const MetalRenderPassDesc& desc,MetalRenderPassDesc& resume) {
    if(desc.color_attachment_count>desc.color_attachments.size())return false;
    bool any=false;
    const auto safe=[&](const auto& att){
        if(!att.texture)return true;
        any=true;
        return att.texture.storageMode!=MTLStorageModeMemoryless &&
            att.store_action==MTLStoreActionStore &&
            (att.load_action==MTLLoadActionLoad || att.load_action==MTLLoadActionClear);
    };
    for(uint32_t i=0;i<desc.color_attachment_count;++i)if(!safe(desc.color_attachments[i]))return false;
    if(desc.has_depth && !safe(desc.depth_attachment))return false;
    if(desc.has_stencil && !safe(desc.stencil_attachment))return false;
    if(!any)return false;
    resume=desc;
    for(uint32_t i=0;i<resume.color_attachment_count;++i)resume.color_attachments[i].load_action=MTLLoadActionLoad;
    if(resume.has_depth)resume.depth_attachment.load_action=MTLLoadActionLoad;
    if(resume.has_stencil)resume.stencil_attachment.load_action=MTLLoadActionLoad;
    return true;
}
#endif

class MetalDrawExecutor {
public:
	static MetalDrawExecutor& Instance();

	MetalDrawExecutor();
	~MetalDrawExecutor();

	KYTY_CLASS_NO_COPY(MetalDrawExecutor);

	// Render pass lifecycle
	bool BeginRenderPass(const MetalRenderPassDesc& pass_desc);
	[[nodiscard]] const MetalRenderPassDesc& LastRenderPassDesc() const { return m_last_pass_desc; }
	// KYTY_PASS_TRACE_SENTINEL: count the samples the next pass writes (occlusion counting); the pass trace reads the count after the draw.
	void     SetTraceVisibility(bool on) { m_trace_visibility = on; }
	uint64_t LastPassVisibleSamples() const;
	void EndRenderPass();
    // Exact compile miss on the ordered renderer lane, before the current
    // draw's resource binds. No CPU/GPU wait or guest tick publication.
    bool SubmitBeforeCompile(MetalRenderPassDesc& resume,bool& reopen
#ifdef __OBJC__
        ,id<MTLEvent> signal=nil
#else
        ,id signal=nullptr
#endif
        ,bool wait_for_completion=false
    );
    // Profiling only: split an already populated STORE-safe render pass
    // without submitting its command buffer or advancing a guest tick.
    bool SplitRenderForProfile();
    // Native patch draws call this after both completion/lease callbacks
    // are attached. Indirect batches must finish before a physical submit.
    void FinishDrawBatch(bool last_in_batch=true,uint32_t units=1);

#ifdef __OBJC__
	void SetRenderPipeline(id<MTLRenderPipelineState> pipeline);
	void SetDepthStencil(id<MTLDepthStencilState> depth_stencil);
#else
	void SetRenderPipeline(id pipeline);
	void SetDepthStencil(id depth_stencil);
#endif

	void SetRasterizerState(const MetalRasterizerState& rasterizer);
	void SetViewport(double x, double y, double width, double height, double znear = 0.0, double zfar = 1.0);
	void SetScissor(uint32_t x, uint32_t y, uint32_t width, uint32_t height);
	void SetDepthBias(float depth_bias, float slope_scale, float clamp);
	void SetStencilReference(uint32_t ref);
	void SetStencilReferences(uint32_t front, uint32_t back);
	void SetBlendColor(float r, float g, float b, float a);

	// Resource binding
#ifdef __OBJC__
	void SetVertexBuffer(id<MTLBuffer> buffer, uint64_t offset, uint32_t index);
	void SetFragmentBuffer(id<MTLBuffer> buffer, uint64_t offset, uint32_t index);
	void SetFragmentTexture(id<MTLTexture> texture, uint32_t index);
	void SetFragmentSampler(id<MTLSamplerState> sampler, uint32_t index);
#else
	void SetVertexBuffer(id buffer, uint64_t offset, uint32_t index);
	void SetFragmentBuffer(id buffer, uint64_t offset, uint32_t index);
	void SetFragmentTexture(id texture, uint32_t index);
	void SetFragmentSampler(id sampler, uint32_t index);
#endif
	void SetVertexBytes(const void* bytes, size_t length, uint32_t index);
	void SetFragmentBytes(const void* bytes, size_t length, uint32_t index);
	void SetComputeBytes(const void* bytes, size_t length, uint32_t index);
#ifdef __OBJC__
	void UseResource(id<MTLResource> resource, MTLResourceUsage usage);
#else
	void UseResource(id resource, NSUInteger usage);
#endif


	// Direct draws
	void Draw(Prospero::PrimitiveType prim_type,
	          uint32_t vertex_count,
	          uint32_t instance_count = 1,
	          uint32_t first_vertex = 0,
	          uint32_t first_instance = 0);

#ifdef __OBJC__
	// Draw with the arguments read from a GPU buffer (DrawPrimitivesIndirectArguments layout).
	// Defer diagnostic pass splitting until the last element of a multi-draw;
	// ending its encoder earlier would discard pipeline/resource state for the rest.
	bool DrawMesh(uint32_t groups, uint32_t instances, uint32_t threads);

	void DrawIndirect(Prospero::PrimitiveType prim_type, id<MTLBuffer> args_buffer, uint64_t args_offset,
	                  bool last_in_batch = true);
	void DrawIndexedIndirect(Prospero::PrimitiveType prim_type, MTLIndexType index_type, id<MTLBuffer> index_buffer,
	                         uint64_t index_offset, id<MTLBuffer> args_buffer, uint64_t args_offset,
	                         bool last_in_batch = true);

	void DrawIndexed(Prospero::PrimitiveType prim_type,
	                 uint32_t index_count,
	                 id<MTLBuffer> index_buffer,
	                 uint64_t index_buffer_offset,
	                 MTLIndexType index_type,
	                 uint32_t instance_count = 1,
	                 int32_t base_vertex = 0,
	                 uint32_t first_instance = 0);
#else
	void DrawIndexed(Prospero::PrimitiveType prim_type,
	                 uint32_t index_count,
	                 id index_buffer,
	                 uint64_t index_buffer_offset,
	                 MTLIndexType index_type,
	                 uint32_t instance_count = 1,
	                 int32_t base_vertex = 0,
	                 uint32_t first_instance = 0);
#endif

	// Compute pass lifecycle
	bool BeginComputePass();
    // A proved, buffer-only native guest dispatch. Non-proved work retains
    // the old one-encoder path; all boundary/commit rules remain unchanged.
    bool BeginGuestComputePass(std::span<const ComputeAccessRange> accesses);
#ifdef __OBJC__
    // Packet preparation may materialize resources through existing owner
    // helpers. Only the final, actual binding packet chooses a batch.
    void PrepareNativePacket();
    bool EncodeNativePacket(const NativeComputePacket& packet);
#endif
    [[nodiscard]] uint64_t NativePacketReuses() const {return m_native_packet_reuses;}
    [[nodiscard]] uint64_t NativePacketBarriers() const {return m_native_packet_barriers;}
    [[nodiscard]] uint64_t NativePacketBarrierElisions() const {return m_native_packet_elided;}
    [[nodiscard]] uint64_t NativePacketAliasWaits() const {return m_native_packet_alias;}
    [[nodiscard]] uint64_t ConcurrentComputeReuses() const {return m_compute_reuses;}
    [[nodiscard]] uint64_t ConcurrentComputeBarriers() const {return m_compute_barriers;}
	void EndComputePass();

#ifdef __OBJC__
	void SetComputePipeline(id<MTLComputePipelineState> pipeline);
	void SetComputeBuffer(id<MTLBuffer> buffer, uint64_t offset, uint32_t index);
	void SetComputeTexture(id<MTLTexture> texture, uint32_t index);
#else
	void SetComputePipeline(id pipeline);
	void SetComputeBuffer(id buffer, uint64_t offset, uint32_t index);
	void SetComputeTexture(id texture, uint32_t index);
#endif

	void Dispatch(uint32_t group_x, uint32_t group_y, uint32_t group_z,
	              uint32_t threads_per_group_x, uint32_t threads_per_group_y, uint32_t threads_per_group_z);

#ifdef __OBJC__
	void DispatchIndirect(id<MTLBuffer> indirect_args, uint64_t indirect_offset,
	                      uint32_t threads_per_group_x, uint32_t threads_per_group_y, uint32_t threads_per_group_z);
#else
	void DispatchIndirect(id indirect_args, uint64_t indirect_offset,
	                      uint32_t threads_per_group_x, uint32_t threads_per_group_y, uint32_t threads_per_group_z);
#endif

private:
	MetalRenderPassDesc m_last_pass_desc {};
	bool                m_trace_visibility = false;
#ifdef __OBJC__
	id<MTLBuffer>       m_visibility_buffer = nil;
#else
	void*               m_visibility_buffer = nullptr;
#endif
	uint32_t m_render_width = 0;
	uint32_t m_render_height = 0;
	bool m_scissor_empty = false;
	bool m_has_render_pipeline = false;
	bool m_has_compute_pipeline = false;
    ResourceGraph m_native_graph;
    uint64_t m_native_serial=UINT64_MAX;
    uint64_t m_native_packet_reuses=0,m_native_packet_barriers=0,m_native_packet_epochs=0,
             m_native_packet_fallback=0,m_native_packet_alias=0,m_native_packet_full=0;
    uint64_t m_native_packet_elided=0,m_native_packet_ordered=0;
    ComputeDependencyWindow m_compute_dependencies;
    uint64_t m_compute_schedule_serial=UINT64_MAX;
    uint64_t m_compute_reuses=0,m_compute_barriers=0,m_compute_epochs=0,m_compute_serial=0,m_compute_alias_waits=0;
};

} // namespace Libs::Graphics::Metal

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALDRAW_H_
