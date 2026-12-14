#include <barrier>
#include <future>
#include <numeric>
// Regression for a depth-only fragment shader with stale guest color/blend registers.
#include "graphics/host_gpu/metal/metalPipeline.h"
#include "graphics/host_gpu/metal/metalCompileStatus.h"
#include "graphics/host_gpu/metal/metalShader.h"
#include "graphics/host_gpu/metal/metalShaderCache.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "graphics/host_gpu/metal/metalPassTimer.h"
#include "graphics/host_gpu/metal/metalLightListProbe.h"
#include "graphics/host_gpu/metal/metalAtmosWriterProbe.h"
#include "graphics/host_gpu/metal/metalVolumeBinding.h"
#include "graphics/presentation/traceWindow.h"
#include "graphics/host_gpu/metal/metalDraw.h"
#include "graphics/host_gpu/metal/metalPreparedRender.h"
#include "graphics/host_gpu/metal/metalIndirect.h"
#include "common/logging/log.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cassert>
#include <unistd.h>
#include <cstdlib>

namespace Common {
int DbgExitIfHandler(const char* expr,const char* file,int line) {
    std::fprintf(stderr,"Fixture assertion: %s (%s:%d)\n",expr,file,line);return 1;
}
void DbgExit(int){std::abort();}
}

// This standalone pipeline fixture uses host allocations outside the guest address space.
namespace Libs::LibKernel::Memory {
static uint64_t fixture_backing=0,fixture_capacity=0,fixture_page=0;
static constexpr uint64_t fixture_guest=0x1234000000ull;
static bool fixture_remap=false;
bool GetGuestBackingAlias(uint64_t* base,uint64_t* size) {
    if(!fixture_backing)return false;*base=fixture_backing;*size=fixture_capacity;return true;
}
bool TryGetGuestBackingOffset(uint64_t address,uint64_t size,uint64_t* offset) {
    if(!fixture_backing || address<fixture_guest || address-fixture_guest>=2*fixture_page)return false;
    auto delta=address-fixture_guest;
    if(size>fixture_page-delta%fixture_page)return false;
    *offset=delta+(fixture_remap && delta<fixture_page?2*fixture_page:0);
    return true;
}
}
namespace Libs::Graphics::Metal {
MetalContext::MetalContext() { m_device = MTLCreateSystemDefaultDevice(); m_command_queue = [m_device newCommandQueue]; }
MetalContext::~MetalContext() = default;
bool MetalContext::Initialize(){return m_device!=nil;}
MetalContext& MetalContext::Instance() { static MetalContext context; return context; }
id<MTLCommandBuffer> MetalContext::GetCurrentCommandBuffer() {
	if (!m_current_command_buffer) {m_guest_compute_dispatches=0;m_guest_render_units=0;m_compute_epoch_event=nil;m_compute_epoch_value=0;m_current_command_buffer = [m_command_queue commandBuffer];}
	return m_current_command_buffer;
}
void MetalContext::SetActiveRenderEncoder(id<MTLRenderCommandEncoder> encoder) noexcept {
    if(encoder && m_active_render_encoder!=encoder) {
        [m_active_render_encoder endEncoding];++m_encoder_serial;
    }
    m_active_render_encoder=encoder;
}
void MetalContext::SetActiveComputeEncoder(id<MTLComputeCommandEncoder> encoder) noexcept { if (encoder != nil && m_active_compute_encoder != encoder) ++m_encoder_serial; m_active_compute_encoder = encoder; }
void MetalContext::EndCurrentEncoder() {
    if(PreparedRender::Enabled())PreparedRender::Get().End();
	[m_active_render_encoder endEncoding]; m_active_render_encoder = nil;
    if(!CloseConcurrentComputeEpoch(m_current_command_buffer,m_active_compute_encoder,m_compute_epoch_event,m_compute_epoch_value))
        [m_active_compute_encoder endEncoding];
    m_active_compute_encoder=nil;
}
void MetalContext::CommitCommandBuffer(bool wait, std::shared_ptr<CompletionTimeline> timeline, uint64_t tick,
                                       QueueCompletionPrefix::Action publication,bool chain_safe) {
    if(publication || chain_safe)std::abort(); // isolated pipeline fixture does not own a scheduler
	// This isolated pipeline fixture does not use the renderer completion timeline.
	assert(!timeline && tick == 0);
	EndCurrentEncoder();
	if (m_current_command_buffer) {
		PassTimerOnCommit(m_current_command_buffer);
		[m_current_command_buffer commit];
		if (wait) [m_current_command_buffer waitUntilCompleted];
		m_current_command_buffer = nil;
	}
}
uint64_t MetalDrawSequence() { return 0; }
void CountDispatchStat(int) {}
}
namespace Log {
bool IsSilent() { return true; }
void Write(std::string_view text) { std::fprintf(stderr, "%.*s", int(text.size()), text.data()); }
void Write(fmt::text_style, std::string_view text) { std::fprintf(stderr, "%.*s", int(text.size()), text.data()); }
}

static unsigned DeferredLoadPass(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    auto dd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:8 height:8 mipmapped:NO];
    dd.storageMode=MTLStorageModePrivate;dd.usage=MTLTextureUsageRenderTarget;
    auto color=[device newTextureWithDescriptor:td],depth=[device newTextureWithDescriptor:dd];
    MetalRenderPassDesc desc{};desc.color_attachment_count=1;desc.color_attachments[0].texture=color;
    desc.color_attachments[0].load_action=MTLLoadActionLoad;desc.color_attachments[0].store_action=MTLStoreActionStore;
    desc.has_depth=true;desc.depth_attachment.texture=depth;desc.depth_attachment.load_action=MTLLoadActionLoad;desc.depth_attachment.store_action=MTLStoreActionStore;
    if(!CanDeferLoadOnlyRenderPass(desc))return 1;
    auto unsafe=desc;unsafe.color_attachments[0].load_action=MTLLoadActionClear;if(CanDeferLoadOnlyRenderPass(unsafe))return 1;
    unsafe=desc;unsafe.depth_attachment.load_action=MTLLoadActionClear;if(CanDeferLoadOnlyRenderPass(unsafe))return 1;
    unsafe=desc;unsafe.color_attachments[0].store_action=MTLStoreActionDontCare;if(CanDeferLoadOnlyRenderPass(unsafe))return 1;
    unsafe=desc;unsafe.depth_attachment.store_action=MTLStoreActionDontCare;if(CanDeferLoadOnlyRenderPass(unsafe))return 1;
    unsafe=desc;unsafe.color_attachments[0].load_action=MTLLoadActionDontCare;if(CanDeferLoadOnlyRenderPass(unsafe))return 1;
    if(CanDeferLoadOnlyRenderPass(MetalRenderPassDesc{}))return 1;
    NSError* error=nil;auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; vertex float4 vs(uint i [[vertex_id]]) { const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[i],0.5,1); } fragment float4 fs(){return float4(1,0,0,1);} kernel void mark(device uint* v [[buffer(0)]]) {v[0]=0x12345678u;}" options:nil error:&error];
    if(!lib){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 1;}
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"vs"];pd.fragmentFunction=[lib newFunctionWithName:@"fs"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;pd.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    auto rp=[device newRenderPipelineStateWithDescriptor:pd error:&error];auto cp=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mark"] error:&error];if(!rp||!cp)return 1;
    auto ds=[MTLDepthStencilDescriptor new];ds.depthCompareFunction=MTLCompareFunctionGreater;ds.depthWriteEnabled=YES;auto state=[device newDepthStencilStateWithDescriptor:ds];
    auto marker=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
    std::array<uint8_t,8*8*4> previous{};
    for(bool defer:{false,true}) {
        auto clear=desc;clear.color_attachments[0].load_action=MTLLoadActionClear;clear.color_attachments[0].clear_color[1]=1;clear.depth_attachment.load_action=MTLLoadActionClear;clear.depth_attachment.clear_depth=0.25;
        if(!exec.BeginRenderPass(clear))return 1;exec.EndRenderPass();
        if(!defer){if(!exec.BeginRenderPass(desc))return 1;exec.EndRenderPass();}else ctx.EndCurrentEncoder();
        auto cb=ctx.GetCurrentCommandBuffer();auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:cp];[enc setBuffer:marker offset:0 atIndex:0];[enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[enc endEncoding];
        if(!exec.BeginRenderPass(desc))return 1;
        auto draw=ctx.GetActiveRenderEncoder();[draw setRenderPipelineState:rp];[draw setDepthStencilState:state];[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        exec.EndRenderPass();ctx.CommitCommandBuffer(true);
        std::array<uint8_t,8*8*4> pixels{};[color getBytes:pixels.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
        if(*static_cast<uint32_t*>(marker.contents)!=0x12345678u)return 1;
        for(size_t i=0;i<pixels.size();i+=4)if(pixels[i]!=255||pixels[i+1]!=0||pixels[i+2]!=0||pixels[i+3]!=255)return 1;
        if(!defer)previous=pixels;else if(previous!=pixels)return 1;
    }
    std::puts("PASS: defer empty load/store pass across ordered compute, exact color/depth-tested output, clear/discard exclusions");return 0;
}

// Use the real draw executor's compile-feed boundary with an asynchronous
// command buffer commit. The next pipeline is constructed after the commit;
// the second draw must see both the prior color and depth values.
static unsigned TestCompileFeed(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    using Libs::Graphics::Prospero::PrimitiveType;
    auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    auto dd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:8 height:8 mipmapped:NO];
    dd.storageMode=MTLStorageModePrivate;dd.usage=MTLTextureUsageRenderTarget;
    auto color=[device newTextureWithDescriptor:td],depth=[device newTextureWithDescriptor:dd];
    MetalRenderPassDesc clear{};clear.color_attachment_count=1;clear.color_attachments[0].texture=color;
    clear.color_attachments[0].load_action=MTLLoadActionClear;clear.color_attachments[0].clear_color[1]=1;
    clear.has_depth=true;clear.depth_attachment.texture=depth;clear.depth_attachment.load_action=MTLLoadActionClear;clear.depth_attachment.clear_depth=0.25;
    MetalRenderPassDesc resume{};
    if(!CompileResumePass(clear,resume) || resume.color_attachments[0].load_action!=MTLLoadActionLoad ||
       resume.depth_attachment.load_action!=MTLLoadActionLoad)return 1;
    auto unsafe=clear;unsafe.color_attachments[0].store_action=MTLStoreActionDontCare;
    if(CompileResumePass(unsafe,resume))return 2;
    unsafe=clear;unsafe.depth_attachment.load_action=MTLLoadActionDontCare;
    if(CompileResumePass(unsafe,resume))return 3;
    if(CompileResumePass({},resume))return 4;
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; vertex float4 v(uint i [[vertex_id]]){const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[i],0.5,1);} fragment float4 red(){return float4(1,0,0,1);} fragment float4 blue(){return float4(0,0,1,1);}" options:nil error:&error];
    if(!lib)return 5;
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"v"];pd.fragmentFunction=[lib newFunctionWithName:@"red"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;pd.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    auto red=[device newRenderPipelineStateWithDescriptor:pd error:&error];if(!red)return 6;
    auto ds=[MTLDepthStencilDescriptor new];ds.depthCompareFunction=MTLCompareFunctionGreater;ds.depthWriteEnabled=YES;auto state=[device newDepthStencilStateWithDescriptor:ds];
    if(!draw.BeginRenderPass(clear))return 7;
    bool reopen=true;
    if(draw.SubmitBeforeCompile(resume,reopen) || reopen || !ctx.GetActiveRenderEncoder())return 8;
    draw.SetRenderPipeline(red);draw.SetDepthStencil(state);draw.SetViewport(0,0,8,8,0,1);draw.SetScissor(0,0,4,8);draw.Draw(PrimitiveType::kTriList,3);
    auto first=ctx.GetCurrentCommandBuffer();
    struct RenderProbe {MetalDrawExecutor* draw;MetalRenderPassDesc* resume;bool* reopen;bool fed=false;unsigned calls=0;} render_probe{&draw,&resume,&reopen};
    Libs::Graphics::ShaderProgramMissHook render_hook{&render_probe,[](void* v){
        auto& p=*static_cast<RenderProbe*>(v);++p.calls;p.fed=p.draw->SubmitBeforeCompile(*p.resume,*p.reopen);
    }};
    MetalPipelineManager render_manager;
    MetalRenderPipelineKey blue_key{};
    blue_key.vs_hash=0xcfe101;blue_key.fs_hash=0xcfe102;
    blue_key.primitive_type=uint32_t(PrimitiveType::kTriList);
    blue_key.color_target_count=1;blue_key.color_targets[0].pixel_format=MTLPixelFormatRGBA8Unorm;
    blue_key.color_targets[0].write_mask=MTLColorWriteMaskAll;blue_key.depth_format=MTLPixelFormatDepth32Float;
    auto v=[lib newFunctionWithName:@"v"],f=[lib newFunctionWithName:@"blue"];
    auto blue=render_manager.GetOrCreateRenderPipeline(blue_key,v,f,false,render_hook);
    if(!blue || render_probe.calls!=1 || !render_probe.fed || !reopen || ctx.GetActiveRenderEncoder()!=nil || ctx.HasEncodedGuestWorkForCompile())return 9;
    if(render_manager.GetOrCreateRenderPipeline(blue_key,v,f,false,render_hook)!=blue || render_probe.calls!=1)return 10;
    auto speculative=blue_key;speculative.fs_hash=0xcfe103;
    if(!render_manager.GetOrCreateRenderPipeline(speculative,v,f,true,render_hook)||render_probe.calls!=1)return 22;
    if(!draw.BeginRenderPass(resume))return 11;
    auto second=ctx.GetCurrentCommandBuffer();if(first==second)return 12;
    draw.SetRenderPipeline(blue);draw.SetDepthStencil(state);draw.SetViewport(0,0,8,8,0,1);draw.SetScissor(0,0,8,8);draw.Draw(PrimitiveType::kTriList,3);
    ctx.CommitCommandBuffer(true);
    if(first.status!=MTLCommandBufferStatusCompleted || second.status!=MTLCommandBufferStatusCompleted)return 13;
    std::array<uint8_t,8*8*4> pixels{};[color getBytes:pixels.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<8;++x){const auto i=(y*8+x)*4;
        if(pixels[i]!=(x<4?255:0) || pixels[i+1]!=0 || pixels[i+2]!=(x<4?0:255) || pixels[i+3]!=255)return 14;
    }
    // A real compute PSO miss must invoke the renderer hook before the
    // exact-key gate; a hit and a speculative miss must never invoke it.
    auto kernels=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void produce(device uint* p [[buffer(0)]]){p[0]=19;} kernel void consume(device uint* p [[buffer(0)]]){p[0]+=23;}" options:nil error:&error];
    if(!kernels)return 15;
    MetalPipelineManager manager;
    auto producer=manager.GetOrCreateComputePipeline(0xcfee01,[kernels newFunctionWithName:@"produce"]);
    auto consumer_fn=[kernels newFunctionWithName:@"consume"];
    auto data=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    if(!producer || !consumer_fn || !data || !draw.BeginComputePass())return 16;
    *static_cast<uint32_t*>(data.contents)=0;
    draw.SetComputePipeline(producer);draw.SetComputeBuffer(data,0,0);draw.Dispatch(1,1,1,1,1,1);
    auto compute_first=ctx.GetCurrentCommandBuffer();
    struct FeedProbe {MetalDrawExecutor* draw;MetalRenderPassDesc desc{};bool reopen=true;bool fed=false;unsigned calls=0;} probe{&draw};
    Libs::Graphics::ShaderProgramMissHook hook{&probe,[](void* v){
        auto& p=*static_cast<FeedProbe*>(v);++p.calls;
        p.fed=p.draw->SubmitBeforeCompile(p.desc,p.reopen);
    }};
    auto consumer=manager.GetOrCreateComputePipeline(0xcfee02,consumer_fn,false,hook);
    if(!consumer || probe.calls!=1 || !probe.fed || probe.reopen || ctx.GetActiveComputeEncoder()!=nil)return 17;
    if(manager.GetOrCreateComputePipeline(0xcfee02,consumer_fn,false,hook)!=consumer || probe.calls!=1)return 18;
    if(!manager.GetOrCreateComputePipeline(0xcfee03,consumer_fn,true,hook) || probe.calls!=1)return 19;
    if(!draw.BeginComputePass())return 20;
    draw.SetComputePipeline(consumer);draw.SetComputeBuffer(data,0,0);draw.Dispatch(1,1,1,1,1,1);
    auto compute_second=ctx.GetCurrentCommandBuffer();
    ctx.CommitCommandBuffer(true);
    if(compute_first==compute_second || compute_first.status!=MTLCommandBufferStatusCompleted ||
       compute_second.status!=MTLCommandBufferStatusCompleted || *static_cast<uint32_t*>(data.contents)!=42)return 21;
    std::puts("PASS: compile-feed async submit before next PSO construction, exact 64 color/depth-tested pixels, empty/discard rejection; compute miss hook exact ordered data=42, no callback on hit/speculation");return 0;
}

static unsigned TestLightListProbe(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    LightListProbePlan plan{};
    if(MakeLightListProbePlan(0,2,3,plan)||MakeLightListProbePlan(UINT32_MAX,2,1,plan)||
       !MakeLightListProbePlan(4,3,2,plan)||plan.count!=24)return 1;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Uint width:4 height:3 mipmapped:NO];
    td.textureType=MTLTextureType2DArray;td.arrayLength=2;td.storageMode=MTLStorageModeShared;
    td.usage=MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
    auto texture=[device newTextureWithDescriptor:td];if(!texture)return 2;
    std::array<LightListSample,24> data{};
    for(uint32_t i=0;i<data.size();++i)data[i]={i*4u,(i%4u)|((i%5u)<<16u)|((i%3u)<<24u)};
    data[23]={20u,0xff01ffffu};
    for(unsigned z=0;z<2;++z)[texture replaceRegion:MTLRegionMake2D(0,0,4,3) mipmapLevel:0 slice:z withBytes:data.data()+z*12 bytesPerRow:32 bytesPerImage:96];
    auto pipeline=MakeLightListProbePipeline(device);
    auto output=[device newBufferWithLength:24*sizeof(LightListSample)+16 options:MTLResourceStorageModeShared];
    auto q=[device newCommandQueue];if(!pipeline||!output||!q)return 3;
    std::memset(output.contents,0x9a,output.length);
    auto cb=[q commandBuffer];auto enc=[cb computeCommandEncoder];
    if(!EncodeLightListProbe(enc,pipeline,texture,output,plan))return 4;
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted||std::memcmp(data.data(),output.contents,data.size()*sizeof(LightListSample)))return 5;
    const auto stats=AnalyzeLightList({static_cast<const LightListSample*>(output.contents),24},128);
    if(stats.maximum!=std::array<uint32_t,3>{65535,4,255}||stats.above_guard!=1||stats.outside_list!=1||stats.worst.first!=20||stats.max_total!=65791)return 6;
    for(size_t i=24*sizeof(LightListSample);i<output.length;++i)if(static_cast<const uint8_t*>(output.contents)[i]!=0x9a)return 7;
    // GPU view swizzle, not CPU backing bytes, is the observed value.
    MTLTextureSwizzleChannels sw={MTLTextureSwizzleGreen,MTLTextureSwizzleRed,MTLTextureSwizzleZero,MTLTextureSwizzleOne};
    auto view=[texture newTextureViewWithPixelFormat:MTLPixelFormatRG32Uint textureType:MTLTextureType2DArray levels:NSMakeRange(0,1) slices:NSMakeRange(0,2) swizzle:sw];
    if(!view)return 8;
    cb=[q commandBuffer];enc=[cb computeCommandEncoder];
    if(!EncodeLightListProbe(enc,pipeline,view,output,plan))return 9;
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    const auto* actual=static_cast<const LightListSample*>(output.contents);
    if(cb.status!=MTLCommandBufferStatusCompleted)return 10;
    for(size_t i=0;i<data.size();++i)if(actual[i].first!=data[i].packed||actual[i].packed!=data[i].first)return 11;
    if(!MakeLightListProbePlan(256,256,2,plan)||plan.count!=65536||plan.total!=131072)return 12;
    std::puts("PASS: GPU packed light-list probe, exact24 array texels and swizzled view, count/extent analysis, guard and bounded sample plan");return 0;
}

static unsigned TestTypedUnitVolume(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    const std::array<uint32_t,4> values{0,1,0,1};
    auto f=MakeConstantVolume(device,MTLPixelFormatRGBA32Float,values);
    auto u=MakeConstantVolume(device,MTLPixelFormatRGBA32Uint,values);
    auto s=MakeConstantVolume(device,MTLPixelFormatRGBA32Sint,values);
    if(!VolumeShapeMatches(f,1,1,1)||!VolumeShapeMatches(u,1,1,1)||!VolumeShapeMatches(s,1,1,1)||
       VolumeShapeMatches(f,1,1,2)||MakeConstantVolume(device,MTLPixelFormatRGBA32Float,{0,4,0,1}))return 1;
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:1 height:1 mipmapped:NO];
    auto wrong=[device newTextureWithDescriptor:d];
    if(VolumeShapeMatches(wrong,1,1,1))return 2;
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void check(texture3d<float> f [[texture(0)]],texture3d<uint,access::read> u [[texture(1)]],texture3d<int,access::read> s [[texture(2)]],device uint4* o [[buffer(0)]]){constexpr sampler samp(coord::normalized,address::clamp_to_edge,filter::linear);o[0]=as_type<uint4>(f.sample(samp,float3(.37,.59,.91),level(0)));o[1]=u.read(uint3(0));o[2]=as_type<uint4>(s.read(uint3(0)));o[3]=uint4(f.get_width(),f.get_height(),f.get_depth(),0);}" options:nil error:&err];
    auto p=lib?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check"] error:&err]:nil;
    auto b=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    auto q=[device newCommandQueue];if(!p||!b||!q)return 3;
    auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];
    [e setComputePipelineState:p];[e setTexture:f atIndex:0];[e setTexture:u atIndex:1];[e setTexture:s atIndex:2];
    [e setBuffer:b offset:0 atIndex:0];[e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [e endEncoding];[cb commit];[cb waitUntilCompleted];
    const std::array<uint32_t,16> expected{0,0x3f800000,0,0x3f800000,0,1,0,1,0,1,0,1,1,1,1,0};
    if(cb.status!=MTLCommandBufferStatusCompleted||std::memcmp(b.contents,expected.data(),64))return 4;
    std::puts("PASS: typed constant 1x1x1 volume exact float/uint/sint channels, rejects 2D alias and wrong shape");return 0;
}
static unsigned TestAtmosDepthProbe(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:16 height:8 mipmapped:YES];
    d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead;
    auto t=[device newTextureWithDescriptor:d];
    AtmosDepthPlan plan{};
    if(!MakeAtmosDepthPlan(t,2,plan)||plan.w!=4||plan.h!=2||plan.count!=8||
       MakeAtmosDepthPlan(t,99,plan)||!MakeAtmosDepthPlan(t,2,plan))return 1;
    const std::array<float,8> expected{-3000,-1000,-1,0,1,100,200,500};
    [t replaceRegion:MTLRegionMake2D(0,0,4,2) mipmapLevel:2 withBytes:expected.data() bytesPerRow:16];
    auto p=MakeAtmosDepthProbePipeline(device);
    auto b=[device newBufferWithLength:48 options:MTLResourceStorageModeShared];auto q=[device newCommandQueue];
    if(!p||!b||!q)return 2;std::memset(b.contents,0x9a,b.length);
    auto cb=[q commandBuffer];auto enc=[cb computeCommandEncoder];
    if(!EncodeAtmosDepthProbe(enc,p,t,b,plan))return 3;
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted||std::memcmp(expected.data(),b.contents,32))return 4;
    for(size_t i=32;i<48;++i)if(static_cast<const uint8_t*>(b.contents)[i]!=0x9a)return 5;
    const std::array<AtmosVoxel,4> samples{{{64512,64512,64512,0},{1,2,3,0},{0,0,0,0},{INFINITY,1,1,0}}};
    auto stats=AnalyzeIntegratedAtmos(samples);
    if(stats.markers!=1||stats.valid!=2||stats.nonfinite!=1||stats.sum!=std::array<double,3>{1,2,3})return 6;
    std::puts("PASS: exact selected depth mip values and integration marker exclusion, bounds intact");return 0;
}
static unsigned TestSkyWriterProbe(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:5 height:5 mipmapped:NO];
    d.textureType=MTLTextureType2DArray;d.arrayLength=6;d.storageMode=MTLStorageModeShared;
    d.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    auto t=[device newTextureWithDescriptor:d];
    auto probe=MakeSkyWriterProbePipeline(device);
    auto b=[device newBufferWithLength:SkyCubeSampleCount*sizeof(AtmosVoxel)+16 options:MTLResourceStorageModeShared];
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void writecube(texture2d_array<float,access::write> t [[texture(0)]],constant uint& tag [[buffer(0)]],uint3 p [[thread_position_in_grid]]) { if(p.x<5&&p.y<5&&p.z<6)t.write(float4(float(p.x+tag),float(p.y),float(p.z),1),p.xy,p.z); }" options:nil error:&err];
    auto writer=lib?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"writecube"] error:&err]:nil;
    auto q=[device newCommandQueue];if(!t||!probe||!b||!writer||!q)return 1;
    std::memset(b.contents,0x9a,b.length);
    auto cb=[q commandBuffer];
    auto write=[&](uint32_t tag){
        auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:writer];[enc setTexture:t atIndex:0];
        [enc setBytes:&tag length:4 atIndex:0];[enc dispatchThreads:MTLSizeMake(5,5,6) threadsPerThreadgroup:MTLSizeMake(5,5,1)];[enc endEncoding];
    };
    write(0);
    auto enc=[cb computeCommandEncoder];if(!EncodeSkyWriterProbe(enc,probe,t,b))return 2;[enc endEncoding];
    write(200);[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted)return 3;
    const auto* actual=static_cast<const AtmosVoxel*>(b.contents);
    for(unsigned i=0;i<SkyCubeSampleCount;++i)
        if(actual[i].r!=float(i%5)||actual[i].g!=float(i/5%5)||actual[i].b!=float(i/25)||actual[i].a!=1)return 4;
    for(size_t i=SkyCubeSampleCount*sizeof(AtmosVoxel);i<b.length;++i)if(static_cast<const uint8_t*>(b.contents)[i]!=0x9a)return 5;
    std::puts("PASS: ordered sky cube sample captures all six faces before overwrite, exact150 voxels and intact bounds");return 0;
}
static unsigned TestAtmosWriterProbe(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:5 height:5 mipmapped:NO];
    desc.textureType=MTLTextureType3D;desc.depth=9;desc.storageMode=MTLStorageModeShared;
    desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    auto texture=[device newTextureWithDescriptor:desc];
    auto sample=MakeAtmosWriterProbePipeline(device);
    auto output=[device newBufferWithLength:AtmosSampleCount*sizeof(AtmosVoxel)+16 options:MTLResourceStorageModeShared];
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void writevol(texture3d<float,access::write> t [[texture(0)]],constant uint& tag [[buffer(0)]],uint3 p [[thread_position_in_grid]]) { if(p.x<5&&p.y<5&&p.z<9)t.write(float4(float(p.x+tag),float(p.y),float(p.z),1),p); }" options:nil error:&err];
    auto writer=lib?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"writevol"] error:&err]:nil;
    auto q=[device newCommandQueue];if(!texture||!sample||!output||!writer||!q)return 1;
    std::memset(output.contents,0x9a,output.length);
    auto cb=[q commandBuffer];
    auto write=[&](uint32_t tag){
        auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:writer];[enc setTexture:texture atIndex:0];
        [enc setBytes:&tag length:4 atIndex:0];[enc dispatchThreads:MTLSizeMake(5,5,9) threadsPerThreadgroup:MTLSizeMake(5,5,1)];[enc endEncoding];
    };
    write(0);
    auto enc=[cb computeCommandEncoder];
    if(!EncodeAtmosWriterProbe(enc,sample,texture,output))return 2;
    [enc endEncoding];
    write(100); // Later write must not contaminate the earlier sample.
    [cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted)return 3;
    const auto* actual=static_cast<const AtmosVoxel*>(output.contents);
    for(unsigned i=0;i<AtmosSampleCount;++i)
        if(actual[i].r!=float(i%5)||actual[i].g!=float(i/5%5)||actual[i].b!=float(i/25)||actual[i].a!=1)return 4;
    auto stats=AnalyzeAtmosSamples({actual,AtmosSampleCount});
    if(stats.zero!=1||stats.nonzero!=224||stats.nonfinite||stats.sum!=std::array<double,3>{450,450,900})return 5;
    for(size_t i=AtmosSampleCount*sizeof(AtmosVoxel);i<output.length;++i)if(static_cast<const uint8_t*>(output.contents)[i]!=0x9a)return 6;
    std::puts("PASS: ordered atmospheric writer probe captures exact225 voxels before subsequent GPU overwrite, intact bounds and stats");return 0;
}

static unsigned ComputeIndirect(id<MTLDevice> device) {
	using namespace Libs::Graphics::Metal;
	NSError* error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
	    "kernel void produce(device uint* a [[buffer(0)]], constant uint* n [[buffer(1)]]) { a[4]=n[0]; a[5]=n[1]; a[6]=n[2]; }\n"
	    "kernel void consume(device atomic_uint* out [[buffer(0)]], constant uint& tag [[buffer(1)]], uint3 tid [[thread_position_in_threadgroup]]) {\n"
	    " atomic_fetch_add_explicit(out,1u,memory_order_relaxed);\n"
	    " atomic_fetch_add_explicit(out+1,tid.x,memory_order_relaxed);\n"
	    " atomic_fetch_add_explicit(out+2,tid.y,memory_order_relaxed);\n"
	    " atomic_fetch_add_explicit(out+3,tid.z,memory_order_relaxed);\n"
	    " atomic_fetch_add_explicit(out+4,tag,memory_order_relaxed); }\n" options:nil error:&error];
	if (!library) return 1;
	id<MTLComputePipelineState> producer = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"produce"] error:&error];
	id<MTLComputePipelineState> consumer = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"consume"] error:&error];
	if (!producer || !consumer) return 1;
	auto& draw = MetalDrawExecutor::Instance();
	auto& context = MetalContext::Instance();
	id<MTLBuffer> source = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
	id<MTLBuffer> legacy = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
	std::memset(legacy.contents,0,legacy.length);
	const uint32_t one[] = {1,1,1};
	if (!draw.BeginComputePass()) return 1;
	draw.SetComputePipeline(producer); draw.SetComputeBuffer(source,0,0);
	draw.SetComputeBytes(one,sizeof(one),1); draw.Dispatch(1,1,1,1,1,1);
	draw.SetComputePipeline(consumer); draw.SetComputeBuffer(legacy,0,0);
	const uint32_t old_tag=7; draw.SetComputeBytes(&old_tag,sizeof(old_tag),1);
	// Reproduce the old renderer: BeginComputePass clears the pipeline, then
	// DispatchIndirect is called without preparing the selected shader/resources.
	if (!draw.BeginComputePass()) return 1;
	draw.DispatchIndirect(source,16,64,1,1);
	context.CommitCommandBuffer(true);
	if (*static_cast<const uint32_t*>(legacy.contents)!=0) return 1;
	std::puts("Legacy indirect renderer sequence: dispatch skipped after pipeline reset");
	struct Case { uint32_t raw[3]; MTLSize guest; bool threads; uint32_t cap; MTLSize host; uint32_t expected[3]; };
	const Case cases[] = {
	    {{3,2,1},{2,3,1},false,8,{2,3,1},{3,2,1}},
	    {{5,4,2},{2,3,2},true,8,{2,3,2},{3,2,1}},
	    {{2,0,1},{4,1,1},false,8,{4,1,1},{2,0,1}},
	    {{17,6,1},{1,1,1},false,4,{1,1,1},{4,4,1}},
	    {{UINT32_MAX,1,1},{8,1,1},true,4,{8,1,1},{4,1,1}},
	    {{64,1,1},{64,1,1},true,8,{32,1,1},{1,1,1}}, // paired wave64 host geometry
	    {{0,0,0},{1,1,1},false,8,{1,1,1},{0,0,0}},
	    // Arguments that are image pixels or stale memory (1.0f bits, 0xFFFFFFFF, 65535^3 after the per-axis clamp) are never a real grid: no groups.
	    {{0x3F800000u,0x3F800000u,0x3F800000u},{1,1,1},false,65535,{1,1,1},{0,0,0}},
	    {{UINT32_MAX,UINT32_MAX,UINT32_MAX},{1,1,1},false,65535,{1,1,1},{0,0,0}},
	    {{2048,1024,1},{1,1,1},false,65535,{1,1,1},{2048,1024,1}} // 2Mi groups is below the default total cap and runs
	};
	constexpr size_t count=sizeof(cases)/sizeof(cases[0]);
	id<MTLBuffer> output = [device newBufferWithLength:count*32 options:MTLResourceStorageModeShared];
	id<MTLBuffer> snapshots = [device newBufferWithLength:count*64 options:MTLResourceStorageModeShared];
	std::memset(output.contents,0,output.length); std::memset(snapshots.contents,0,snapshots.length);
	MetalComputeIndirect prepare;
	id<MTLCommandBuffer> command = context.GetCurrentCommandBuffer();
	if (prepare.Encode(command,source,source.length-8,{1,1,1},false,8) ||
	    prepare.Encode(command,source,1,{1,1,1},false,8) ||
	    prepare.Encode(command,source,16,{0,1,1},false,8)) return 1;
	for (size_t i=0;i<count;++i) {
		const auto& test=cases[i];
		if (!draw.BeginComputePass()) return 1;
		draw.SetComputePipeline(producer); draw.SetComputeBuffer(source,0,0);
		draw.SetComputeBytes(test.raw,sizeof(test.raw),1); draw.Dispatch(1,1,1,1,1,1);
		draw.EndComputePass();
		id<MTLBuffer> arguments = prepare.Encode(command,source,16,test.guest,test.threads,test.cap);
		if (!arguments) return 1;
		id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
		[blit copyFromBuffer:arguments sourceOffset:0 toBuffer:snapshots destinationOffset:i*64 size:32];
		[blit copyFromBuffer:source sourceOffset:16 toBuffer:snapshots destinationOffset:i*64+32 size:12];
		[blit endEncoding];
		if (!draw.BeginComputePass()) return 1;
		draw.SetComputePipeline(consumer); draw.SetComputeBuffer(output,i*32,0);
		const uint32_t tag=uint32_t(i+11); draw.SetComputeBytes(&tag,sizeof(tag),1);
		draw.DispatchIndirect(arguments,0,test.host.width,test.host.height,test.host.depth);
		draw.EndComputePass();
	}
	context.CommitCommandBuffer(true);
	if (command.status!=MTLCommandBufferStatusCompleted) return 1;
	unsigned failures=0;
	for (size_t i=0;i<count;++i) {
		const auto& t=cases[i];
		const auto* args=static_cast<const uint32_t*>(snapshots.contents)+i*16;
		const auto* out=static_cast<const uint32_t*>(output.contents)+i*8;
		const uint32_t threads=t.host.width*t.host.height*t.host.depth;
		const uint32_t groups=t.expected[0]*t.expected[1]*t.expected[2];
		const uint32_t expected[]={groups*threads,groups*threads*uint32_t(t.host.width-1)/2,
		    groups*threads*uint32_t(t.host.height-1)/2,groups*threads*uint32_t(t.host.depth-1)/2,
		    groups*threads*uint32_t(i+11)};
		const bool bad=std::memcmp(args,t.expected,12)!=0 || std::memcmp(args+4,t.raw,12)!=0 ||
		    std::memcmp(args+8,t.raw,12)!=0 || std::memcmp(out,expected,sizeof(expected))!=0;
		failures+=bad;
		std::printf("Compute indirect case %zu: groups=%u,%u,%u threads=%u, %s\n",i,args[0],args[1],args[2],out[0],bad?"FAIL":"pass");
	}
	// The total-groups guard zeroed exactly the two all-ones cases (7 and 8): the counter the watchdog thread polls must say so.
	const std::string guard_line=KytyPollIndirectGuard();
	const bool guard_ok=guard_line.find("2 indirect dispatches zeroed")!=std::string::npos && guard_line.find("raw=4294967295,4294967295,4294967295")!=std::string::npos;
	std::printf("Indirect guard counter: %s (%s)\n",guard_ok?"pass":"FAIL",guard_line.c_str());
	failures+=!guard_ok;
	std::printf("Compute indirect GPU producer/offset/clamp/thread dimensions/zero/reuse: %zu cases, %u failures\n",count,failures);
	return failures;
}

static unsigned DirectPolygonPixels(id<MTLDevice> device, id<MTLLibrary> library) {
	using namespace Libs::Graphics::Metal;
	using Libs::Graphics::Prospero::PrimitiveType;
	auto pipeline = [MTLRenderPipelineDescriptor new];
	pipeline.vertexFunction = [library newFunctionWithName:@"polygon"];
	pipeline.fragmentFunction = [library newFunctionWithName:@"redc"];
	pipeline.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:nil];
	auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                               width:8 height:8 mipmapped:NO];
	desc.storageMode = MTLStorageModeShared;
	desc.usage = MTLTextureUsageRenderTarget;
	auto target = [device newTextureWithDescriptor:desc];
	if (!state || !target) return 1;
	MetalRenderPassDesc pass{};
	pass.color_attachment_count = 1;
	pass.color_attachments[0].texture = target;
	pass.color_attachments[0].load_action = MTLLoadActionClear;
	pass.color_attachments[0].store_action = MTLStoreActionStore;
	auto& draw = MetalDrawExecutor::Instance();
	for (auto topology : {PrimitiveType::kPolygon, PrimitiveType::kTriFan}) {
		if (!draw.BeginRenderPass(pass)) return 1;
		draw.SetRenderPipeline(state);
		draw.SetViewport(0,0,8,8,0,1);
		draw.SetScissor(0,0,8,8);
		draw.Draw(topology, 4, 1, 5, 2);
		draw.EndRenderPass();
		auto& ctx = MetalContext::Instance();
		auto command = ctx.GetCurrentCommandBuffer();
		ctx.CommitCommandBuffer(true);
		if (command.status != MTLCommandBufferStatusCompleted) return 1;
		std::array<uint8_t, 8*8*4> pixels{};
		[target getBytes:pixels.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
		for (size_t i = 0; i < pixels.size(); i += 4)
			if (pixels[i] != 255 || pixels[i+1] || pixels[i+2] || pixels[i+3] != 255) return 1;
	}
	std::puts("PASS: four-vertex polygon and fan cover 64 pixels with nonzero base vertex and instance");
	return 0;
}

static unsigned MultipleTargets(id<MTLDevice> device, Libs::Graphics::Metal::MetalPipelineManager& manager,
                                id<MTLFunction> vertex, id<MTLFunction> fragment) {
	using namespace Libs::Graphics;
	using namespace Libs::Graphics::Metal;
	unsigned failures = 0;
	unsigned legacy_mismatches = 0;
	for (unsigned mode = 0; mode < 4; ++mode) {
		HW::Context context;
		for (uint32_t slot = 0; slot < 8; ++slot) context.SetColorBase(slot, {0x1000u * (slot + 1u)});
		// The third case has holes, partial component masks and an independently blended target5.
		const uint32_t masks = mode == 3 ? 0xf00u : (mode == 2 ? 0x00f0020fu : 0x00ffffffu);
		if (mode == 3) context.SetColorBase(0, {0});
		context.SetRenderTargetMask(masks);
		context.SetShaderMask(0x00ffffffu);
		if (mode == 2) {
			HW::BlendControl blend;
			blend.enable = true;
			blend.color_srcblend = uint8_t(Prospero::BlendFactor::kSrcAlpha);
			blend.color_destblend = uint8_t(Prospero::BlendFactor::kOneMinusSrcAlpha);
			context.SetBlendControl(5, blend);
		}
		MetalRenderPipelineKey key {};
		key.vs_hash = 10; key.fs_hash = 20;
		key.primitive_type = uint32_t(Prospero::PrimitiveType::kTriList);
		MetalRenderPassDesc pass {};
		const uint32_t slots = NativeColorTargetMask(context);
		if (slots != (mode == 3 ? 4u : (mode == 2 ? 0x25u : 0x3fu))) ++failures;
		for (uint32_t slot = 0; slot < 8; ++slot) {
			if ((slots & (1u << slot)) == 0) continue;
			ConfigureNativeColorTarget(key, context, slot, MTLPixelFormatRGBA8Unorm);
			auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
			descriptor.storageMode = MTLStorageModeShared;
			descriptor.usage = MTLTextureUsageRenderTarget;
			auto& target = pass.color_attachments[slot];
			target.texture = [device newTextureWithDescriptor:descriptor];
			uint8_t initial[8 * 8 * 4]; std::memset(initial, 64, sizeof(initial));
			[target.texture replaceRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0 withBytes:initial bytesPerRow:32];
			target.load_action = MTLLoadActionClear; target.store_action = MTLStoreActionStore;
			target.clear_color[0] = target.clear_color[1] = target.clear_color[2] = target.clear_color[3] = 0.25f;
			pass.color_attachment_count = slot + 1u;
		}
		// Reproduce the previous renderer: only RT0 was bound, discarding five exports.
		if (mode == 0) {
			key.color_target_count = 1;
			pass.color_attachment_count = 1;
		}
		MaskUnwrittenColorAttachments(key, 0x3fu);
		auto pipeline = manager.GetOrCreateRenderPipeline(key, vertex, fragment);
		if (!pipeline) return failures + 1;
		auto& draw = MetalDrawExecutor::Instance();
		if (!draw.BeginRenderPass(pass)) return failures + 1;
		draw.SetRenderPipeline(pipeline);
		draw.SetViewport(0,0,8,8,0,1); draw.SetScissor(0,0,8,8);
		draw.Draw(Prospero::PrimitiveType::kTriList, 3, 1, 0, 0);
		draw.EndRenderPass();
		auto command = MetalContext::Instance().GetCurrentCommandBuffer();
		MetalContext::Instance().CommitCommandBuffer(true);
		if (command.status != MTLCommandBufferStatusCompleted) return failures + 1;
		for (uint32_t slot = 0; slot < 6; ++slot) {
			if ((slots & (1u << slot)) == 0) continue;
			uint8_t rgba[8 * 8 * 4] {};
			[pass.color_attachments[slot].texture getBytes:rgba bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
			const uint8_t* pixel = rgba + (4 * 8 + 4) * 4;
			const unsigned nibble = (masks >> (slot * 4u)) & 0xfu;
			const float values[] = {float(slot + 1) / 8.f, 0.5f, 0.75f, 0.5f};
			for (unsigned c = 0; c < 4; ++c) {
				float expected = (nibble & (1u << c)) ? values[c] : 0.25f;
				if (mode == 2 && slot == 5 && c < 3) expected = values[c] * 0.5f + 0.25f * 0.5f;
				if (std::abs(int(pixel[c]) - int(std::lround(expected * 255.f))) > 1) {
					if (mode == 0) ++legacy_mismatches; else ++failures;
				}
			}
		}
	}
	if (legacy_mismatches == 0) ++failures;
	std::printf("Legacy MRT: %u incorrect pixel components with only RT0 attached\n", legacy_mismatches);
	std::printf("Native MRT: 6 attachments, sparse slots0/2/5 and slot2 without RT0, %u failures\n", failures);
	return failures;
}

// The guest stencil state must reach Metal: a NEVER+REPLACE "mask" draw writes the stencil plane and must not touch colour
// (it is what the UI uses to clip), and an EQUAL draw then colours only inside the mask. Without a stencil attachment both
// draws would paint the whole target.
static unsigned StencilMasking(id<MTLDevice> device, Libs::Graphics::Metal::MetalPipelineManager& manager,
                               id<MTLFunction> vertex, id<MTLLibrary> library) {
	using namespace Libs::Graphics;
	using namespace Libs::Graphics::Metal;
	unsigned failures = 0;
	MetalRenderPipelineKey key {};
	key.vs_hash = 100; key.fs_hash = 200;
	key.primitive_type = uint32_t(Prospero::PrimitiveType::kTriList);
	key.color_target_count = 1;
	key.color_targets[0].pixel_format = MTLPixelFormatRGBA8Unorm;
	key.depth_format = MTLPixelFormatDepth32Float;
	key.stencil_format = MTLPixelFormatStencil8;
	auto mask_key = key;
	auto fill_key = key; fill_key.fs_hash = 201;
	id<MTLRenderPipelineState> mask_pso = manager.GetOrCreateRenderPipeline(mask_key, vertex, [library newFunctionWithName:@"redc"]);
	id<MTLRenderPipelineState> fill_pso = manager.GetOrCreateRenderPipeline(fill_key, vertex, [library newFunctionWithName:@"greenc"]);
	if (!mask_pso || !fill_pso) { std::fprintf(stderr, "stencil pipelines failed\n"); return 1; }

	HW::DepthControl dc_mask; dc_mask.stencil_enable = true; dc_mask.stencilfunc = 0; // NEVER
	HW::StencilControl sc_mask; sc_mask.stencil_fail = uint8_t(Prospero::StencilOp::kReplaceTest);
	HW::StencilMask sm_mask; sm_mask.stencil_testval = 1; sm_mask.stencil_mask = 0xff; sm_mask.stencil_writemask = 0x01;
	HW::DepthControl dc_fill; dc_fill.stencil_enable = true; dc_fill.stencilfunc = 2; // EQUAL
	HW::StencilControl sc_fill;
	HW::StencilMask sm_fill; sm_fill.stencil_testval = 1; sm_fill.stencil_mask = 0x01; sm_fill.stencil_writemask = 0;
	MetalStencilRefs mask_refs {}, fill_refs {};
	id<MTLDepthStencilState> mask_ds = manager.GetOrCreateDepthStencilState(dc_mask, sc_mask, sm_mask, true, false, &mask_refs);
	id<MTLDepthStencilState> fill_ds = manager.GetOrCreateDepthStencilState(dc_fill, sc_fill, sm_fill, true, false, &fill_refs);
	if (!mask_ds || !fill_ds || mask_refs.front != 1 || fill_refs.front != 1) { std::fprintf(stderr, "stencil state/ref wrong\n"); return 1; }

	MTLTextureDescriptor* color_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
	color_desc.storageMode = MTLStorageModeShared; color_desc.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> color = [device newTextureWithDescriptor:color_desc];
	MTLTextureDescriptor* depth_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:8 height:8 mipmapped:NO];
	depth_desc.storageMode = MTLStorageModePrivate; depth_desc.usage = MTLTextureUsageRenderTarget;
	MTLTextureDescriptor* stencil_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatStencil8 width:8 height:8 mipmapped:NO];
	stencil_desc.storageMode = MTLStorageModePrivate; stencil_desc.usage = MTLTextureUsageRenderTarget;
	MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = color;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.depthAttachment.texture = [device newTextureWithDescriptor:depth_desc];
	pass.depthAttachment.loadAction = MTLLoadActionClear; pass.depthAttachment.clearDepth = 1;
	pass.depthAttachment.storeAction = MTLStoreActionStore;
	pass.stencilAttachment.texture = [device newTextureWithDescriptor:stencil_desc];
	pass.stencilAttachment.loadAction = MTLLoadActionClear; pass.stencilAttachment.clearStencil = 0;
	pass.stencilAttachment.storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
	id<MTLRenderCommandEncoder> encoder = [command renderCommandEncoderWithDescriptor:pass];
	// Mask draw: left half only (scissor), colour must stay untouched.
	[encoder setRenderPipelineState:mask_pso];
	[encoder setDepthStencilState:mask_ds];
	[encoder setStencilFrontReferenceValue:mask_refs.front backReferenceValue:mask_refs.back];
	[encoder setScissorRect:MTLScissorRect {0, 0, 4, 8}];
	[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	// Masked fill: whole target, but only the stencil==1 half may receive colour.
	[encoder setRenderPipelineState:fill_pso];
	[encoder setDepthStencilState:fill_ds];
	[encoder setStencilFrontReferenceValue:fill_refs.front backReferenceValue:fill_refs.back];
	[encoder setScissorRect:MTLScissorRect {0, 0, 8, 8}];
	[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[encoder endEncoding];
	[command commit]; [command waitUntilCompleted];
	if (command.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "%s\n", command.error.localizedDescription.UTF8String); return 1; }
	uint8_t rgba[8 * 8 * 4];
	[color getBytes:rgba bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
	for (unsigned y = 0; y < 8; ++y) {
		for (unsigned x = 0; x < 8; ++x) {
			const uint8_t* px = rgba + (y * 8 + x) * 4;
			const bool inside = x < 4;
			const uint8_t expected[4] = {0, uint8_t(inside ? 255 : 0), 0, 255}; // never red; green only inside the mask
			if (std::memcmp(px, expected, 4) != 0) ++failures;
		}
	}
	std::printf("Stencil: NEVER+REPLACE mask draw leaves colour untouched, EQUAL fill is clipped to the mask: 64 pixels, %u failures\n", failures);
	return failures;
}

static unsigned MultiDrawIndirect(id<MTLDevice> device) {
	using namespace Libs::Graphics::Metal;
	NSError* error = nil;
	NSString* code = @"#include <metal_stdlib>\nusing namespace metal;\n"
	    "kernel void produce(device uint* args [[buffer(0)]], device uint* count [[buffer(1)]],\n"
	    "                    constant uint* data [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
	    " if (i < 16u) args[i+4u] = data[i]; if (i == 0u) count[2] = data[16]; }\n"
	    "struct V { float4 pos [[position]]; float4 color; };\n"
	    "vertex V vi(uint id [[vertex_id]], uint inst [[instance_id]]) {\n"
	    " float2 p[4] = {float2(-1,-1),float2(0,-1),float2(-1,1),float2(0,1)};\n"
	    " uint side = id/4u; V v; v.pos=float4(p[id%4u]+float2(side,0),0,1);\n"
	    " v.color = (inst == (side ? 9u : 7u)) ? float4(0,1,0,1) : float4(1,0,0,1); return v; }\n"
	    "vertex V vn(uint id [[vertex_id]], uint inst [[instance_id]]) {\n"
	    " uint ids[6]={0,1,2,2,1,3}; float2 p[4]={float2(-1,-1),float2(0,-1),float2(-1,1),float2(0,1)};\n"
	    " uint side=id/6u; V v; v.pos=float4(p[ids[id%6u]]+float2(side,0),0,1);\n"
	    " v.color=(inst == (side ? 9u : 7u)) ? float4(0,1,0,1) : float4(1,0,0,1); return v; }\n"
	    "fragment float4 ps(V v [[stage_in]]) { return v.color; }\n";
	id<MTLLibrary> library = [device newLibraryWithSource:code options:nil error:&error];
	id<MTLComputePipelineState> producer = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"produce"] error:&error];
	if (!producer) { std::fprintf(stderr, "MDI producer: %s\n", error.localizedDescription.UTF8String); return 1; }
	id<MTLRenderPipelineState> pipelines[2];
	for (unsigned i = 0; i < 2; ++i) {
		MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
		desc.vertexFunction = [library newFunctionWithName:i ? @"vi" : @"vn"];
		desc.fragmentFunction = [library newFunctionWithName:@"ps"];
		desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		pipelines[i] = [device newRenderPipelineStateWithDescriptor:desc error:&error];
		if (!pipelines[i]) { std::fprintf(stderr, "MDI render pipeline: %s\n", error.localizedDescription.UTF8String); return 1; }
	}
	// The left indexed draw uses a negative base vertex; both use a nonzero
	// base instance. Input/count offsets and stride intentionally differ from output.
	const uint16_t indices[] = {0,0,0,0,0,0,0,0, 4,5,6,6,5,7, 4,5,6,6,5,7};
	id<MTLBuffer> index_buffer = [device newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
	id<MTLBuffer> source = [device newBufferWithLength:80 options:MTLResourceStorageModePrivate];
	id<MTLBuffer> count = [device newBufferWithLength:16 options:MTLResourceStorageModePrivate];
	id<MTLBuffer> unchanged = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
	MTLTextureDescriptor* texture_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:8 mipmapped:NO];
	texture_desc.storageMode = MTLStorageModeShared;
	texture_desc.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> target = [device newTextureWithDescriptor:texture_desc];
	MetalMultiDrawIndirect prepare;
	MetalRectListIndirect rect_prepare;
	MetalDrawExecutor draw;
	auto& context = MetalContext::Instance();
	unsigned failures = 0;
	for (unsigned test = 0; test < 18; ++test) {
		const bool legacy_split = test == 0;
		const bool rect = test == 13 || test == 14;
		const bool indexed = test != 10 && test != 11 && !rect && test != 16 && test != 17;
		const bool has_count = test != 9 && test != 11 && test < 15;
		const unsigned max_draws = test >= 15 ? 1 : 2;
		uint32_t input[17] = {6,1,0,uint32_t(-4),7,0xfeedabcd,0xfeedabcd,0xfeedabcd,
		                      6,1,6,0,9,0xfeedabcd,0xfeedabcd,0xfeedabcd,2};
		unsigned expected_sides = 3;
		uint32_t index_limit = 12;
		if (test == 2 || test == 10) { input[16] = 1; expected_sides = 1; }
		if (test == 3) { input[16] = 0; expected_sides = 0; }
		if (test == 4) input[16] = UINT32_MAX;
		if (test == 5) input[8] = UINT32_MAX;
		if (test == 6) { input[2] = UINT32_MAX; expected_sides = 2; }
		if (test == 7) { input[10] = 12; expected_sides = 1; }
		if (test == 8) { index_limit = 0; expected_sides = 0; }
		if (test == 12) { input[1] = 0; expected_sides = 2; }
		if (test >= 15) expected_sides = 1;
		if (test == 17) { input[0] = 0; expected_sides = 0; }
		if (!has_count) input[16] = 0; // An unused zero counter must not suppress the immediate draw count.
		if (!indexed) {
			input[3] = 7; input[11] = 9;
			input[4] = input[12] = 0xfeedabcd; // padding must not enter a nonindexed argument
		}
		if (rect) {
			input[0] = input[8] = 3; input[10] = 4;
			if (test == 14) { input[16] = 1; expected_sides = 1; }
		}
		id<MTLCommandBuffer> command = context.GetCurrentCommandBuffer();
		id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
		[encoder setComputePipelineState:producer];
		[encoder setBuffer:source offset:0 atIndex:0];
		[encoder setBuffer:count offset:0 atIndex:1];
		[encoder setBytes:input length:sizeof(input) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
		[encoder endEncoding];
		id<MTLBuffer> arguments = prepare.Encode(command, source, 16, has_count ? count : nil, 8, max_draws, 32, indexed, index_limit);
		if (!arguments) return failures + 1;
		id<MTLBuffer> draw_arguments = rect ? rect_prepare.Encode(command, arguments, 0, 2, MetalMultiDrawIndirect::RecordBytes) : arguments;
		if (!draw_arguments) return failures + 1;
		id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
		[blit copyFromBuffer:source sourceOffset:16 toBuffer:unchanged destinationOffset:0 size:64];
		[blit endEncoding];
		MetalRenderPassDesc pass {};
		pass.color_attachment_count = 1;
		pass.color_attachments[0].texture = target;
		pass.color_attachments[0].load_action = MTLLoadActionClear;
		if (!draw.BeginRenderPass(pass)) return failures + 1;
		draw.SetRenderPipeline(pipelines[indexed || rect]);
		draw.SetViewport(0,0,16,8,0,1);
		draw.SetScissor(0,0,16,8);
		for (unsigned k = 0; k < max_draws; ++k) {
			const bool last = legacy_split || k + 1 == max_draws;
			if (indexed) draw.DrawIndexedIndirect(Libs::Graphics::Prospero::PrimitiveType::kTriList, MTLIndexTypeUInt16,
			                                      index_buffer, 16, arguments, k * MetalMultiDrawIndirect::RecordBytes, last);
			else draw.DrawIndirect(rect ? Libs::Graphics::Prospero::PrimitiveType::kRectList : Libs::Graphics::Prospero::PrimitiveType::kTriList,
			                       draw_arguments, k * (rect ? MetalRectListIndirect::RecordBytes : MetalMultiDrawIndirect::RecordBytes), last);
		}
		context.CommitCommandBuffer(false);
		[command waitUntilCompleted];
		if (command.status == MTLCommandBufferStatusError) {
			std::fprintf(stderr, "MDI GPU error: %s\n", command.error.localizedDescription.UTF8String); return failures + 1;
		}
		unsigned bad = 0;
		if (std::memcmp(unchanged.contents, input, 64) != 0) ++bad;
		const auto* data = static_cast<const uint32_t*>(arguments.contents);
		for (unsigned k = 0; k < max_draws; ++k) {
			const uint32_t* raw = data + k*16 + 8;
			if (std::memcmp(raw,input+k*8,indexed ? 20 : 16) != 0) ++bad;
			if (!indexed && raw[4] != 0) ++bad;
			if (raw[5] != (has_count ? input[16] : max_draws) || raw[6] != index_limit || raw[7] != indexed) ++bad;
			const uint32_t* cooked = data + k*16;
			if (indexed && (cooked[2] > index_limit || cooked[0] > index_limit - cooked[2])) ++bad;
		}
		uint8_t pixels[16*8*4];
		[target getBytes:pixels bytesPerRow:16*4 fromRegion:MTLRegionMake2D(0,0,16,8) mipmapLevel:0];
		unsigned pixel_bad = 0;
		for (unsigned y = 0; y < 8; ++y) for (unsigned x = 0; x < 16; ++x) {
			const uint8_t expected[] = {0, uint8_t((expected_sides & (x < 8 ? 1 : 2)) ? 255 : 0), 0, 255};
			pixel_bad += std::memcmp(pixels+(y*16+x)*4,expected,4) != 0;
		}
		if (legacy_split) { if (bad || pixel_bad != 64) ++failures; }
		else failures += bad + pixel_bad;
		std::printf("MDI case %u%s: indexed=%d GPU count=%u sides=%u metadata_bad=%u pixels_bad=%u\n",
		            test, legacy_split ? " legacy split control" : "", indexed, input[16], expected_sides, bad, pixel_bad);
	}
	// Never submit pathological instance counts to the rasterizer, even in the
	// old-control build. Inspect the bounded GPU preparation result first.
	unsigned instance_failures = 0;
	for (uint32_t instances: {0u,65536u,65537u,3562971914u,UINT32_MAX}) {
		const uint32_t input[] = {6,instances,0,uint32_t(-4),7,0,0,0, 6,instances,6,0,9,0,0,0,2};
		id<MTLCommandBuffer> command = context.GetCurrentCommandBuffer();
		id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
		[encoder setComputePipelineState:producer];
		[encoder setBuffer:source offset:0 atIndex:0];
		[encoder setBuffer:count offset:0 atIndex:1];
		[encoder setBytes:input length:sizeof(input) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
		[encoder endEncoding];
		id<MTLBuffer> args = prepare.Encode(command,source,16,nil,0,2,32,true,12);
		context.CommitCommandBuffer(true);
		if (!args || command.status == MTLCommandBufferStatusError) return failures + 1;
		const auto* data = static_cast<const uint32_t*>(args.contents);
		const uint32_t expected = instances > 65536u ? 1u : instances;
		bool bad = false;
		for (unsigned k = 0; k < 2; ++k) bad |= data[k*16+1] != expected || data[k*16+9] != instances;
		instance_failures += bad;
		std::printf("MDI instance bound: raw=%u cooked=%u expected=%u original=%u %s\n",
		            instances,data[1],expected,data[9],bad ? "FAIL" : "pass");
	}
	failures += instance_failures;
	// Invalid extent/alignment cannot encode a producer that reads beyond inputs.
	id<MTLCommandBuffer> empty = context.GetCurrentCommandBuffer();
	failures += prepare.Encode(empty,source,16,count,8,3,32,true,12) != nil;
	failures += prepare.Encode(empty,source,16,count,8,2,18,true,12) != nil;
	failures += prepare.Encode(empty,source,16,count,14,2,32,true,12) != nil;
	context.CommitCommandBuffer(true);
	std::printf("Multi-draw GPU producer/count/bounds/batch/RECTLIST/single: 17 pixel cases, 5 instance bounds, legacy split and 3 invalid controls, %u failures\n", failures);
	return failures;
}

// Draw into two consecutive encoders with the same state, then change state
// within an encoder and return to its earlier values. Check the actual pixels.
static unsigned RenderStateCachePixels(id<MTLDevice> device, id<MTLLibrary> library) {
    using namespace Libs::Graphics::Metal;
    auto& draw = MetalDrawExecutor::Instance();
    auto& context = MetalContext::Instance();
    MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [library newFunctionWithName:@"vs"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pd.fragmentFunction = [library newFunctionWithName:@"redc"];
    id<MTLRenderPipelineState> red = [device newRenderPipelineStateWithDescriptor:pd error:nil];
    pd.fragmentFunction = [library newFunctionWithName:@"greenc"];
    id<MTLRenderPipelineState> green = [device newRenderPipelineStateWithDescriptor:pd error:nil];
    if (!red || !green) return 1;
    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    unsigned failures = 0;
    for (unsigned i = 0; i < 2; ++i) {
        MetalRenderPassDesc pass {};
        pass.color_attachment_count = 1;
        auto& a = pass.color_attachments[0];
        a.texture = [device newTextureWithDescriptor:td];
        a.load_action = MTLLoadActionClear; a.store_action = MTLStoreActionStore;
        if (!draw.BeginRenderPass(pass)) return 1;
        for (unsigned j = 0; j < 2; ++j) {
            draw.SetRenderPipeline(red);
            draw.SetViewport(0,0,8,8,0,1);
            draw.SetScissor(0,0,8,8);
            draw.Draw(Libs::Graphics::Prospero::PrimitiveType::kTriList,3);
        }
        draw.SetRenderPipeline(green);
        draw.SetScissor(0,0,4,8);
        draw.Draw(Libs::Graphics::Prospero::PrimitiveType::kTriList,3);
        draw.SetScissor(0,0,0,0);
        draw.SetRenderPipeline(red);
        draw.Draw(Libs::Graphics::Prospero::PrimitiveType::kTriList,3);
        draw.SetScissor(0,0,2,8);
        draw.Draw(Libs::Graphics::Prospero::PrimitiveType::kTriList,3);
        // End with the same state the next encoder starts with.
        draw.SetViewport(0,0,8,8,0,1);
        draw.SetScissor(0,0,8,8);
        auto cb = context.GetCurrentCommandBuffer();
        context.CommitCommandBuffer(true);
        if (cb.status != MTLCommandBufferStatusCompleted) return 1;
        uint8_t pixels[8*8*4] {};
        [a.texture getBytes:pixels bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
        for (unsigned y=0; y<8; ++y) for (unsigned x=0; x<8; ++x) {
            const auto* px=pixels+(y*8+x)*4;
            const bool g=x>=2 && x<4;
            failures += px[0] != (g ? 0 : 255) || px[1] != (g ? 255 : 0) || px[2] != 0 || px[3] != 255;
        }
    }
    std::printf("Render state cache: 128 pixel checks across 2 encoders, %u failures\n",failures);
    return failures;
}

// The display slot and the renderer share a queue. The presenter may read a
// committed snapshot while the next frame's encoder is still open.
static bool PreparedFramePixels(id<MTLDevice> device) {
    auto queue = [device newCommandQueue];
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:32 height:16 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    auto source = [device newTextureWithDescriptor:desc];
    auto slot = [device newTextureWithDescriptor:desc];
    auto display = [device newTextureWithDescriptor:desc];
    auto region = MTLRegionMake2D(0,0,32,16);
    const auto copy = [&](id<MTLCommandBuffer> cb,id<MTLTexture> from,id<MTLTexture> to) {
        auto blit = [cb blitCommandEncoder];
        [blit copyFromTexture:from sourceSlice:0 sourceLevel:0 sourceOrigin:region.origin
                   sourceSize:region.size toTexture:to destinationSlice:0 destinationLevel:0 destinationOrigin:region.origin];
        [blit endEncoding];
    };
    uint32_t expected[512], observed[512];
    for (unsigned frame=0; frame<8; ++frame) {
        for (unsigned i=0; i<512; ++i)
            expected[i] = (i/32+frame)%3 ? 0xff000000u : 0xffffffffu;
        [source replaceRegion:region mipmapLevel:0 withBytes:expected bytesPerRow:128];
        auto producer = [queue commandBuffer];
        copy(producer,source,slot);
        [producer commit];
        auto next = [queue commandBuffer];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture=source;
        pass.colorAttachments[0].loadAction=MTLLoadActionClear;
        pass.colorAttachments[0].clearColor=MTLClearColorMake(1,0,0,1);
        pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto nextEncoder = [next renderCommandEncoderWithDescriptor:pass];
        if (!nextEncoder) return false;
        auto present = [queue commandBuffer];
        copy(present,slot,display);
        [present commit]; [present waitUntilCompleted];
        [nextEncoder endEncoding]; [next commit]; [next waitUntilCompleted];
        if (present.status!=MTLCommandBufferStatusCompleted || next.status!=MTLCommandBufferStatusCompleted) return false;
        [display getBytes:observed bytesPerRow:128 fromRegion:region mipmapLevel:0];
        if (std::memcmp(observed,expected,sizeof(expected))!=0) return false;
    }
    std::puts("Prepared frame: 8 snapshots matched all 4096 pixels with the following render pass open");
    return true;
}

// Record in one process and rebuild in another; the warm request must
// hit exact functions and pipeline states without invoking a new compiler.
static int TestForecastWindow() {
    using namespace Libs::Graphics::Metal;
    std::vector<uint64_t> tokens(20);std::iota(tokens.begin(),tokens.end(),100u);
    PipelineForecast f(tokens,4);std::atomic<uint32_t> foreground{1};std::stop_source stop;
    {
        PipelineForecast scene(tokens,2,6);
        std::atomic<uint32_t> active{0};
        std::stop_source cancel;
        auto claim=[&]{return scene.Claim(cancel.get_token(),active);};
        if(claim()!=0 || claim()!=1)return 1;
        auto work=std::async(std::launch::async,claim);
        if(work.wait_for(std::chrono::milliseconds(20))!=std::future_status::timeout){cancel.request_stop();return 1;}
        active=1;
        scene.Observe(100);
        if(work.wait_for(std::chrono::milliseconds(20))!=std::future_status::timeout){cancel.request_stop();return 1;}
        active=0;
        if(work.get()!=2)return 1;
        for(size_t i=3;i<7;++i)if(claim()!=i)return 1;
        scene.Observe(111);scene.Observe(112);
        for(size_t i=11;i<19;++i)if(claim()!=i)return 1;
        for(size_t i=7;i<11;++i)if(claim()!=i)return 1;
        if(scene.GetSnapshot().backfilled!=4)return 1;
    }
    {
        PipelineForecast merged(tokens,2,8,6);
        std::atomic<uint32_t> active{0};
        auto claim=[&]{return merged.Claim(stop.get_token(),active);};
        if(claim()!=0 || claim()!=1)return 1;
        merged.Observe(100);
        merged.Observe(111);merged.Observe(112);
        // Preserve the last route, then use just the ordinary horizon
        // in merged history. Every deferred index remains claimable once.
        for(size_t i:{2,3,4,5,11,12,13,14,6,7,8,9,10})if(claim()!=i)return 1;
        if(merged.GetSnapshot().backfilled!=5 || merged.GetSnapshot().next!=15)return 1;
    }
    auto wait_claim=[&]{return std::async(std::launch::async,[&]{return f.Claim(stop.get_token(),foreground);});};
    auto first=wait_claim();if(first.wait_for(std::chrono::milliseconds(30))!=std::future_status::timeout){stop.request_stop();return 1;}
    foreground=0;if(first.get()!=0)return 1;
    for(size_t i=1;i<4;++i)if(f.Claim(stop.get_token(),foreground)!=i)return 1;
    auto blocked=wait_claim();if(blocked.wait_for(std::chrono::milliseconds(30))!=std::future_status::timeout){stop.request_stop();return 1;}
    f.Observe(999);if(blocked.wait_for(std::chrono::milliseconds(20))!=std::future_status::timeout){stop.request_stop();return 1;}
    f.Observe(111);
    if(blocked.wait_for(std::chrono::milliseconds(20))!=std::future_status::timeout){stop.request_stop();return 1;}
    // A lone far-out historical hit must not drop the prefix. A second
    // nearby forward observation permits a genuine scene jump.
    f.Observe(112);if(blocked.get()!=9)return 1;
    auto st=f.GetSnapshot();if(st.frontier!=13 || st.omitted!=5 || st.next!=10)return 1;
    for(size_t i=10;i<17;++i)if(f.Claim(stop.get_token(),foreground)!=i)return 1;
    // The old prefix is low priority, not discarded. Foreground
    // compilation still gates backfill. Every index is claimed at most once.
    foreground=1;
    auto recover=wait_claim();
    if(recover.wait_for(std::chrono::milliseconds(30))!=std::future_status::timeout){stop.request_stop();return 1;}
    foreground=0;if(recover.get()!=4)return 1;
    for(size_t i=5;i<9;++i)if(f.Claim(stop.get_token(),foreground)!=i)return 1;
    st=f.GetSnapshot();if(st.omitted!=5 || st.backfilled!=5 || st.next!=17)return 1;
    auto cancelled=wait_claim();stop.request_stop();if(cancelled.get())return 1;
    // Consecutive scene changes keep disjoint intervals; last forward
    // index does not terminate workers until the backlog has been drained.
    std::vector<uint64_t> more(50);std::iota(more.begin(),more.end(),1000u);
    PipelineForecast jump(more,4);std::stop_source live;
    std::unordered_set<size_t> seen;
    for(size_t i=0;i<4;++i){auto v=jump.Claim(live.get_token(),foreground);if(v!=i || !seen.insert(*v).second)return 1;}
    jump.Observe(1019);jump.Observe(1020);
    auto mid=jump.Claim(live.get_token(),foreground);if(mid!=17 || !seen.insert(*mid).second)return 1;
    jump.Observe(1048);jump.Observe(1049);
    while(auto v=jump.Claim(live.get_token(),foreground))if(!seen.insert(*v).second)return 1;
    if(seen.size()!=50 || jump.GetSnapshot().omitted!=jump.GetSnapshot().backfilled)return 1;
    std::vector<uint64_t> coverage{100,200,300};
    AppendObservedDemand(coverage,{200,400,100,500,400},5);
    if(coverage!=std::vector<uint64_t>{100,200,300,400,500})return 1;
    AppendObservedDemand(coverage,{600,700},5);
    if(coverage.size()!=5)return 1;
    AppendObservedDemand(coverage,{500,600,700,100},8);
    if(coverage!=std::vector<uint64_t>{100,200,300,400,500,600,700})return 1;
    std::vector<uint64_t> jobs{400,100,500,300,200,600};
    const auto identity=[](uint64_t x){return x;};
    if(OrderForecastJobs(jobs,{100,200,300},identity)!=3 || jobs!=std::vector<uint64_t>{100,200,300})return 1;
    auto original=jobs;
    if(OrderForecastJobs(jobs,{999},identity)!=0 || jobs!=original)return 1;
    if(OrderForecastJobs(jobs,{},identity)!=0 || jobs!=original)return 1;
    const std::vector<uint64_t> observed{100,200,300};
    const std::unordered_map<uint64_t,std::vector<uint64_t>> predicted{
        {100,{101,102,200,0}},{200,{102,201}},{300,{301}},{999,{9999}}};
    if(ExpandPredictedDemand(observed,predicted,3)!=std::vector<uint64_t>{101,102,100,201,200,300})return 1;
    if(ExpandPredictedDemand(observed,predicted,0)!=observed)return 1;
    if(ExpandPredictedDemand(observed,predicted,20)!=std::vector<uint64_t>{101,102,100,201,200,301,300})return 1;
    if(observed!=std::vector<uint64_t>{100,200,300})return 1;
    PipelineForecast trace(jobs,1);
    trace.Observe(600);
    if(trace.GetSnapshot().frontier!=0)return 1;
    trace.Observe(100);
    if(trace.GetSnapshot().frontier!=1)return 1;
    std::puts("PASS: forecast history filtering, single outlier rejection, confirmed scene jump, lossless idle backfill, foreground admission and cancellation");return 0;
}
static int TestPersistentPipelineJournal(id<MTLDevice> device,const char* root,bool warm,bool ahead=false,bool forecast=false) {
    using namespace Libs::Graphics;
    using namespace Libs::Graphics::Metal;
    auto& cache=MetalBinaryCache::Instance();auto& shaders=MetalShaderManager::Instance();auto& manager=MetalPipelineManager::Instance();
    if(!cache.Initialize(device,root,false))return 1;
    const std::string header="#include <metal_stdlib>\nusing namespace metal;\n";
    const std::array<std::string,4> source{
        header+"[[patch(triangle,3)]] vertex float4 main0(float3 uv [[position_in_patch]]) {return float4(uv.xy,0,1);}",
        header+"[[patch(quad,4)]] vertex float4 main0(float2 uv [[position_in_patch]]) {return float4(uv,0,1);}",
        header+"fragment float4 main0(){return float4(0,1,0,1);}",
        header+"kernel void main0(device uint* x [[buffer(0)]],uint i [[thread_position_in_grid]]){x[i]=i+1;}"
    };
    const std::array<uint32_t,4> stages{8,8,2,4};std::array<uint64_t,4> hashes{};std::array<id<MTLFunction>,4> functions{};
    for(unsigned i=0;i<4;++i)hashes[i]=NativeMslFunctionKey(0xabc000u+i,stages[i],source[i]);
    constexpr unsigned expected=18; // 16 distinct domain/partition/winding, depth-only, compute
    const auto start=GetCompileStatus();
    if(warm) {
        auto stats=cache.GetStats();if(stats.journal_entries_loaded!=expected){std::fprintf(stderr,"journal loaded %llu expected %u\n",stats.journal_entries_loaded,expected);return 1;}
        if(forecast) {
            const char* previous=std::getenv("KYTY_TEST_FORECAST_PREVIOUS");
            if(cache.PrewarmJournalAhead(2,3)!=expected)return 1;
            if(previous && cache.PreviousDemandCount()!=std::strtoul(previous,nullptr,10))return 1;
            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(10);
            while(cache.GetAheadStats().ready<3 && std::chrono::steady_clock::now()<until)std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            const auto st=cache.GetAheadStats();
            if(st.attempted!=3||st.ready!=3||cache.DemandCount()!=0){cache.StopPrewarmAhead();return 1;}
        } else if(ahead) {
            if(cache.PrewarmJournalAhead(2)!=expected)return 1;
            if(cache.PrewarmJournalAhead(2)!=0)return 1; // no second plan
        }else if(cache.PrewarmJournalSync()!=expected){std::fprintf(stderr,"pipeline prewarm incomplete\n");return 1;}
    }
    const auto before=GetCompileStatus();
    for(unsigned i=0;i<4;++i){auto r=shaders.CompileMslToFunction(source[i],"main0",stages[i],hashes[i]);if(!r.success){std::fprintf(stderr,"fixture shader failure: %s\n",r.error_log.c_str());return 1;}functions[i]=r.function;}
    if(!manager.GetOrCreateComputePipeline(hashes[3],functions[3]))return 1;
    for(unsigned domain=0;domain<2;++domain)for(unsigned partition=0;partition<4;++partition)for(unsigned winding:{2u,3u}){
        MetalRenderPipelineKey key{};key.vs_hash=hashes[domain];key.fs_hash=hashes[2];key.primitive_type=static_cast<uint32_t>(Prospero::PrimitiveType::kPatch);key.tess_partitioning=partition;key.tess_topology=winding;key.color_target_count=1;key.color_targets[0].pixel_format=MTLPixelFormatRGBA8Unorm;key.color_targets[0].write_mask=MTLColorWriteMaskAll;
        if(!manager.GetOrCreateRenderPipeline(key,functions[domain],functions[2]))return 1;
    }
    MetalRenderPipelineKey depth{};depth.vs_hash=hashes[0];depth.primitive_type=static_cast<uint32_t>(Prospero::PrimitiveType::kPatch);depth.tess_partitioning=3;depth.tess_topology=2;depth.depth_format=MTLPixelFormatDepth32Float;
    if(!manager.GetOrCreateRenderPipeline(depth,functions[0],nil))return 1;
    if(forecast)cache.StopPrewarmAhead();else if(ahead)cache.WaitPrewarmAhead();
    auto after=GetCompileStatus();const auto stats=cache.GetStats();
    if(forecast) {
        const auto st=cache.GetAheadStats();
        if(st.active || st.ready+st.skipped!=st.attempted || st.attempted>expected || cache.DemandCount()!=expected || after.pipelines-start.pipelines!=expected || after.shaders-start.shaders!=4 || stats.journal_entries_written!=0){
            std::fprintf(stderr,"forecast stats attempts=%zu ready=%zu skipped=%zu demand=%zu previous=%zu compiles=%llu/%llu\n",st.attempted,st.ready,st.skipped,cache.DemandCount(),cache.PreviousDemandCount(),after.pipelines-start.pipelines,after.shaders-start.shaders);return 1;
        }
        std::printf("PASS: forecast real GPU 3-key idle horizon, %zu actual demand keys, %zu previous, 18 exact PSOs and 4 functions, no duplicates\n",cache.DemandCount(),cache.PreviousDemandCount());
    }else if(ahead) {
        auto st=cache.GetAheadStats();
        if(st.planned!=expected||st.attempted!=expected||st.ready!=expected||st.skipped||st.active||after.pipelines-start.pipelines!=expected||after.shaders-start.shaders!=4||stats.journal_entries_written!=0){
            std::fprintf(stderr,"ahead stats planned=%zu attempted=%zu ready=%zu skipped=%zu active=%zu shader=%llu pipeline=%llu\n",st.planned,st.attempted,st.ready,st.skipped,st.active,after.shaders-start.shaders,after.pipelines-start.pipelines);return 1;
        }
        // Already-known exact keys in a fresh manager isolate contention on
        // pipeline misses from the native-function and persistent caches.
        MetalPipelineManager contended;
        constexpr unsigned n=12;std::barrier barrier(n);std::array<id<MTLRenderPipelineState>,n> rp{};std::array<id<MTLComputePipelineState>,n> cp{};
        std::vector<std::thread> requesters;const auto before_gate=GetCompileStatus();
        for(unsigned i=0;i<n;++i)requesters.emplace_back([&,i]{@autoreleasepool{barrier.arrive_and_wait();rp[i]=contended.GetOrCreateRenderPipeline(depth,functions[0],nil,i%2==0);cp[i]=contended.GetOrCreateComputePipeline(hashes[3],functions[3],i%2==0);}});
        for(auto& t:requesters)t.join();
        if(!rp[0]||!cp[0]||GetCompileStatus().pipelines-before_gate.pipelines!=2)return 1;
        for(unsigned i=1;i<n;++i)if(rp[i]!=rp[0]||cp[i]!=cp[0])return 1;
        if(cache.PrewarmJournalAhead(2)!=expected)return 1;cache.StopPrewarmAhead();st=cache.GetAheadStats();
        if(st.active||st.attempted>expected||st.ready+st.skipped!=st.attempted)return 1;
        std::printf("PASS: %u exact pipelines in nonblocking journal order, concurrent demand, %u racing requesters and two actual compilations, cancellation drained\n",expected,n);
    }else if(warm){
        if(after.pipelines!=before.pipelines || after.shaders!=before.shaders || stats.journal_entries_written!=0)return 1;
        auto wrong=shaders.CompileMslToFunction(source[0]+"\n// different source", "main0",stages[0],hashes[0]);if(wrong.success || wrong.error_log.find("identity mismatch")==std::string::npos)return 1;
        std::printf("PASS: %u exact pipeline states restored before use (all domain/partition/winding, depth-only, compute); zero first-use shader or pipeline compiles; mismatched native input rejected\n",expected);
    }else{
        if(stats.journal_entries_written!=expected || stats.archive_adds!=0)return 1;
        std::printf("PASS: recorded %u real pipeline keys, no driver archive calls\n",expected);
    }
    cache.Shutdown();return 0;
}

// Test the production dispatch methods across actual physical CB boundaries.
// Mix direct and indirect dispatches, force an external commit midway, and
// verify every dependent GPU write in the final shared buffer.
static int TestBoundedComputeBatch(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
       "kernel void step(device uint* x [[buffer(0)]],constant uint& i [[buffer(1)]]){x[i+1]=x[i]*3u+i+1u;}" options:nil error:&error];
    if(!lib)return 1;auto pipe=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"step"] error:&error];if(!pipe)return 1;
    constexpr uint32_t count=67,limit=8;
    auto data=[device newBufferWithLength:(count+1)*4 options:MTLResourceStorageModeShared];
    std::memset(data.contents,0,data.length);auto* words=static_cast<uint32_t*>(data.contents);words[0]=7;
    const uint32_t grid[]={1,1,1};auto args=[device newBufferWithBytes:grid length:sizeof(grid) options:MTLResourceStorageModeShared];
    std::vector<id<MTLCommandBuffer>> buffers;uint32_t batch=0,automatic=0;
    for(uint32_t i=0;i<count;++i){
        if(i==13){ctx.CommitCommandBuffer(false);batch=0;}
        auto cb=ctx.GetCurrentCommandBuffer();if(buffers.empty() || buffers.back()!=cb)buffers.push_back(cb);
        if(!draw.BeginComputePass())return 1;draw.SetComputePipeline(pipe);draw.SetComputeBuffer(data,0,0);draw.SetComputeBytes(&i,sizeof(i),1);
        if(i%2)draw.DispatchIndirect(args,0,1,1,1);else draw.Dispatch(1,1,1,1,1,1);
        ++batch;
        if(batch==limit){if(ctx.GetActiveComputeEncoder()!=nil)return 2;batch=0;++automatic;}
        else if(ctx.GetActiveComputeEncoder()==nil)return 3;
        draw.EndComputePass();
    }
    ctx.CommitCommandBuffer(true);
    uint32_t expected=7;for(uint32_t i=0;i<count;++i){expected=expected*3u+i+1u;if(words[i+1]!=expected){std::fprintf(stderr,"dependent write failed at %u\n",i);return 4;}}
    for(auto cb:buffers)if(cb.status!=MTLCommandBufferStatusCompleted)return 5;
    std::printf("PASS: %u dependent direct/indirect GPU dispatches in %zu physical CBs, %u bounded commits, external-commit reset, exact ordered data\n",count,buffers.size(),automatic);return 0;
}

// Actual production draw entry points, including a multi-draw that
// crosses the soft limit and native patch work charged at its safe end.
// Each column is written twice with additive blending; load/store across
// command buffers must preserve every pixel, not merely count submits.
static int TestPreparedRenderBatch(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    using Libs::Graphics::Prospero::PrimitiveType;
    auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();auto& prep=PreparedRender::Get();
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; "
       "vertex float4 vs(uint i [[vertex_id]],constant float& z [[buffer(1)]]){const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[i],z,1);} "
       "struct AB { device const float* color [[id(0)]]; }; "
       "fragment float4 fs(constant AB& a [[buffer(0)]],constant float4& c [[buffer(1)]]){return float4(c.rgb*(*a.color),c.a);}" options:nil error:&err];
    if(!lib){std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);return 1;}
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"vs"];pd.fragmentFunction=[lib newFunctionWithName:@"fs"];
    auto color=pd.colorAttachments[0];color.pixelFormat=MTLPixelFormatRGBA8Unorm;color.blendingEnabled=YES;
    color.sourceRGBBlendFactor=MTLBlendFactorSourceAlpha;color.destinationRGBBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
    color.sourceAlphaBlendFactor=MTLBlendFactorOne;color.destinationAlphaBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
    pd.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    auto rp=[device newRenderPipelineStateWithDescriptor:pd error:&err];if(!rp)return 2;
    auto dd=[MTLDepthStencilDescriptor new];dd.depthCompareFunction=MTLCompareFunctionLessEqual;dd.depthWriteEnabled=YES;
    auto ds=[device newDepthStencilStateWithDescriptor:dd];
    constexpr uint32_t cols=64,rows=4;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:cols height:rows mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    auto dtd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:cols height:rows mipmapped:NO];dtd.storageMode=MTLStorageModePrivate;dtd.usage=MTLTextureUsageRenderTarget;
    const uint16_t idx[]={0,1,2};auto ib=[device newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    const float one=1.f,half=.5f;auto a=[device newBufferWithBytes:&one length:4 options:MTLResourceStorageModeShared],b=[device newBufferWithBytes:&half length:4 options:MTLResourceStorageModeShared];
    if(!ib||!a||!b||!ds)return 3;
    std::array<uint8_t,cols*rows*4> reference{},result{};
    const auto initial=prep.SubmittedDraws(),initial_batches=prep.WorkerBatches();
    const bool adaptive=PreparedRender::Adaptive();
    auto shared_target=adaptive?[device newTextureWithDescriptor:td]:nil;
    auto shared_depth=adaptive?[device newTextureWithDescriptor:dtd]:nil;
    for(bool candidate:{false,true}){
        auto target=adaptive?shared_target:[device newTextureWithDescriptor:td];
        auto depth=adaptive?shared_depth:[device newTextureWithDescriptor:dtd];
        MetalRenderPassDesc pass{};pass.color_attachment_count=1;pass.color_attachments[0].texture=target;
        pass.color_attachments[0].load_action=MTLLoadActionClear;pass.color_attachments[0].store_action=MTLStoreActionStore;
        pass.has_depth=true;pass.depth_attachment.texture=depth;pass.depth_attachment.load_action=MTLLoadActionClear;pass.depth_attachment.clear_depth=1;
        pass.depth_attachment.store_action=MTLStoreActionStore;
        if(!draw.BeginRenderPass(pass)||prep.Active()!=(adaptive?candidate:true))return 4;
        auto cb=ctx.GetCurrentCommandBuffer();
        for(unsigned i=0;i<3*cols;++i) {
            // Multiple worker batches and a serial fallback between them,
            // plus repeated overwrite/blending/depth at the same pixel.
            PreparedRenderScope scope((candidate||adaptive) && i!=71);
            draw.SetRenderPipeline(rp);draw.SetDepthStencil(ds);MetalRasterizerState rs{};draw.SetRasterizerState(rs);
            draw.SetViewport(0,0,cols,rows,0,1);draw.SetScissor(i%cols,0,1,rows);draw.SetBlendColor(0,0,0,0);
            float z=.8f-float(i/cols)*.2f;
            float c[4]={float((i*3)%17)/16.f,float((i*7)%19)/18.f,float((i*11)%13)/12.f,.5f};
            auto input=(i&1)?a:b;uint64_t address=input.gpuAddress;
            draw.UseResource(input,MTLResourceUsageRead);
            draw.SetVertexBytes(&z,sizeof(z),1);draw.SetFragmentBytes(c,sizeof(c),1);draw.SetFragmentBytes(&address,sizeof(address),0);
            // Deliberately overwrite the source stack after recording.
            c[0]=c[1]=c[2]=1;z=0;address=0;
            if(i&1)draw.DrawIndexed(PrimitiveType::kTriList,3,ib,0,MTLIndexTypeUInt16);
            else draw.Draw(PrimitiveType::kTriList,3);
        }
        // Do not manually flush the deferred suffix. Commit must close,
        // join and finish the real parallel parent first.
        ctx.CommitCommandBuffer(true);
        if(cb.status!=MTLCommandBufferStatusCompleted || prep.Active())return 5;
        auto& bytes=candidate?result:reference;
        [target getBytes:bytes.data() bytesPerRow:cols*4 fromRegion:MTLRegionMake2D(0,0,cols,rows) mipmapLevel:0];
    }
    if(reference!=result || prep.SubmittedDraws()-initial!=3*cols-1 || prep.WorkerBatches()-initial_batches<5){
        unsigned differences=0;for(size_t i=0;i<reference.size();++i)if(reference[i]!=result[i])++differences;
        std::fprintf(stderr,"prepared render mismatch bytes=%u draws=%llu batches=%llu\n",differences,(unsigned long long)(prep.SubmittedDraws()-initial),(unsigned long long)(prep.WorkerBatches()-initial_batches));return 6;
    }
    if(std::none_of(result.begin(),result.end(),[](uint8_t v){return v!=0;}))return 7;
    if(adaptive && (prep.InlineDraws()<7 || prep.SerialPasses()<1))return 8;
    if(adaptive)std::printf("PASS: adaptive admission learned long pass; %llu short-suffix draws encoded inline, %llu pass(es) serial, exact reference\n",
        (unsigned long long)prep.InlineDraws(),(unsigned long long)prep.SerialPasses());
    std::printf("PASS: 191 deferred direct/indexed draws in %llu worker batches, serial fallback, copied constants, raw argument-buffer residency, exact 256 blended/depth-tested pixels, real parent completion\n",(unsigned long long)(prep.WorkerBatches()-initial_batches));return 0;
}

static int TestNativePacketGraph(id<MTLDevice> device){
    using namespace Libs::Graphics::Metal;
    using D=ResourceGraph::Decision;
    ResourceGraph graph;
    const ResourceAccess a{ResourceAccess::Domain::Physical,1,0,64,10,true};
    const ResourceAccess alias{ResourceAccess::Domain::Physical,1,32,40,11,false};
    const ResourceAccess disjoint{ResourceAccess::Domain::Physical,1,64,100,11,true};
    const ResourceAccess owned{ResourceAccess::Domain::Allocation,1,0,64,10,true};
    if(!graph.Append({&a,1})||graph.Classify({&alias,1})!=D::Alias||
       graph.Classify({&disjoint,1})!=D::Independent||graph.Classify({&owned,1})!=D::Independent||
       graph.Classify({&a,1})!=D::Barrier)return 1;
    bool ordered=false;
    graph.RecordFullBarrier();
    if(graph.Classify({&a,1},true,&ordered)!=D::Independent||!ordered||
       graph.Classify({&a,1},false)!=D::Barrier||
       graph.Classify({&alias,1},true)!=D::Alias)return 20;
    if(!graph.Append({&a,1})||graph.Classify({&a,1},true)!=D::Barrier)return 21;
    graph.RecordFullBarrier();
    if(graph.Classify({&a,1},true)!=D::Independent||
       graph.Classify({&alias,1},true)!=D::Alias)return 22;
    graph.Reset();if(!graph.Append({&a,1}))return 23;
    std::array<ResourceAccess,ResourceGraph::Capacity-1> fill;fill.fill(disjoint);
    if(!graph.Append(fill)||graph.Classify({&alias,1})!=D::Alias||
       graph.Classify({&a,1})!=D::Full)return 2;
    auto& ctx=MetalContext::Instance();auto& exec=MetalDrawExecutor::Instance();
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;"
      "struct AB { texture2d<uint,access::write> dst [[id(0)]]; texture2d<uint,access::read> src [[id(1)]]; device uint* out [[id(2)]]; };"
      "kernel void fill(constant AB& a [[buffer(0)]],constant uint& v [[buffer(1)]]){a.dst.write(uint4(v),uint2(0));}"
      "kernel void read_value(constant AB& a [[buffer(0)]],constant uint& v [[buffer(1)]]){a.out[0]=a.src.read(uint2(0)).r+v;}"
      "kernel void write_buffer(constant AB& a [[buffer(0)]],constant uint& v [[buffer(1)]]){a.out[0]=v;}"
      options:nil error:&error];
    if(!lib){fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 3;}
    auto wp=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fill"] error:&error];
    auto rp=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read_value"] error:&error];
    auto bp=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"write_buffer"] error:&error];
    if(!wp||!rp||!bp)return 4;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:4 height:4 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsagePixelFormatView;
    auto t=[device newTextureWithDescriptor:td],u=[device newTextureWithDescriptor:td],v=[device newTextureWithDescriptor:td];
    auto view=[t newTextureViewWithPixelFormat:MTLPixelFormatR32Uint textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
    auto out=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    auto readback=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if(!t||!u||!v||!view||view==t||!out||!readback)return 5;
    auto ta=TextureStorageAccess(t,true),tv=TextureStorageAccess(view,false);
    if(!ta.Valid()||!tv.Valid()||!ta.Overlaps(tv)||ta.binding==tv.binding||ta.Overlaps(TextureStorageAccess(u,true)))return 6;
    const auto start_reuses=exec.NativePacketReuses(),start_barriers=exec.NativePacketBarriers(),start_aliases=exec.NativePacketAliasWaits();
    const bool view_barrier=ResourceGraph::TextureViewBarrierEnabled();
    const auto issue=[&](id<MTLComputePipelineState> ps,id<MTLTexture> dst,id<MTLTexture> src,id<MTLBuffer> buffer,size_t offset,uint32_t val,bool complete=true,bool physical=false){
        exec.PrepareNativePacket();
        NativeComputePacket p;p.pipeline=ps;p.complete=complete;
        uint64_t args[3]={dst?dst.gpuResourceID._impl:0,src?src.gpuResourceID._impl:0,buffer?buffer.gpuAddress+offset:0};
        p.Bytes(args,sizeof(args),0);p.Bytes(&val,sizeof(val),1);
        if(dst){p.Use(dst,MTLResourceUsageWrite);p.Access(TextureStorageAccess(dst,true));}
        if(src){p.Use(src,MTLResourceUsageRead);p.Access(TextureStorageAccess(src,false));}
        if(buffer){p.Use(buffer,MTLResourceUsageWrite);p.Access(physical?PhysicalBufferAccess(buffer,offset,4,true):OwnedBufferAccess(buffer,offset,4,true));}
        // The packet must hold values, not pointers to these locals.
        memset(args,0,sizeof(args));val=0;
        if(!exec.EncodeNativePacket(p))return false;
        exec.Dispatch(1,1,1,1,1,1);
        return true;
    };
    for(unsigned trial=0;trial<64;++trial){
        // Two independent writes share one real encoder; RAW on the same
        // texture needs a barrier. View aliases cannot silently batch.
        if(!issue(wp,t,nil,nil,0,19+trial)||!issue(wp,u,nil,nil,0,7+trial)||
           !issue(rp,nil,t,out,0,23)||!issue(wp,view,nil,nil,0,9+trial)||
           !issue(rp,nil,u,out,4,5)||!issue(wp,v,nil,nil,0,61+trial,false))return 7;
        // A real blit boundary drains the compute encoder before copy.
        ctx.EndCurrentEncoder();auto cb=ctx.GetCurrentCommandBuffer();
        auto blit=[cb blitCommandEncoder];
        [blit copyFromBuffer:out sourceOffset:0 toBuffer:readback destinationOffset:0 size:8];[blit endEncoding];
        // A new compute epoch must not reuse the previous encoder.
        if(!issue(rp,nil,v,out,8,11))return 8;
        ctx.CommitCommandBuffer(true);
        auto actual=(const uint32_t*)readback.contents;
        uint32_t texel=0;[t getBytes:&texel bytesPerRow:4 fromRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0];
        if(cb.status!=MTLCommandBufferStatusCompleted||actual[0]!=42+trial||actual[1]!=12+trial||
           ((const uint32_t*)out.contents)[2]!=72+trial||texel!=9+trial){
            fprintf(stderr,"native packet trial=%u got %u %u %u %u\n",trial,actual[0],actual[1],((const uint32_t*)out.contents)[2],texel);
            return 9;
        }
    }
    if(exec.NativePacketReuses()-start_reuses<(view_barrier?256:128)||
       exec.NativePacketBarriers()-start_barriers<(view_barrier?128:64) ||
       exec.NativePacketAliasWaits()-start_aliases!=(view_barrier?0:64))return 10;
    if(view_barrier)puts("PASS: 64/64 texture view RAW/WAR sequences with GPU barriers and zero CPU alias waits");
    // Explicit full-scope frontier trial: one RAW barrier also orders an
    // older independent producer. Two later reads of that producer need
    // no barrier, while later WAW/WAR remain ordered.
    const bool frontier=std::getenv("KYTY_METAL_NATIVE_BARRIER_FRONTIER")!=nullptr;
    const auto before_elided=exec.NativePacketBarrierElisions();
    const auto before_barriers=exec.NativePacketBarriers();
    for(unsigned trial=0;trial<64;++trial){
        if(!issue(wp,t,nil,nil,0,41+trial)||!issue(wp,u,nil,nil,0,83+trial)||
           !issue(rp,nil,t,out,0,2)||!issue(rp,nil,u,out,4,3)||
           !issue(rp,nil,u,out,8,4)||!issue(wp,u,nil,nil,0,97+trial)||
           !issue(rp,nil,u,out,12,5))return 24;
        ctx.CommitCommandBuffer(true);
        const auto* got=static_cast<const uint32_t*>(out.contents);
        if(got[0]!=43+trial||got[1]!=86+trial||got[2]!=87+trial||got[3]!=102+trial)return 25;
    }
    const auto eliminated=exec.NativePacketBarrierElisions()-before_elided;
    const auto barriers=exec.NativePacketBarriers()-before_barriers;
    if(frontier?(eliminated!=128||barriers!=192):(eliminated!=0||barriers!=320))return 26;
    std::printf("PASS: 64 actual frontier RAW/WAR/WAW trials, barriers=%llu eliminated=%llu, all 256 outputs exact\n",
        (unsigned long long)barriers,(unsigned long long)eliminated);
    // Direct physical allocation identity includes actual mapped bytes,
    // not the guest virtual pointer, GPU address or wrapper length.
    const auto page=(size_t)getpagesize();void* mem=nullptr;
    if(posix_memalign(&mem,page,2*page))return 11;memset(mem,0,2*page);
    {
        using namespace Libs::LibKernel::Memory;
        fixture_backing=(uint64_t)mem;fixture_capacity=2*page;fixture_page=page;
        auto main=[device newBufferWithBytesNoCopy:mem length:2*page options:MTLResourceStorageModeShared deallocator:nil];
        auto second=[device newBufferWithBytesNoCopy:mem length:page options:MTLResourceStorageModeShared deallocator:nil];
        auto m=PhysicalBufferAccess(main,0,4,true),n=PhysicalBufferAccess(second,0,4,true);
        if(!m.Valid()||!n.Valid()||!m.Hazard(n)||m.binding==n.binding||
           PhysicalBufferAccess(main,2*page,4,true).Valid())return 12;
        for(unsigned trial=0;trial<64;++trial){
            if(!issue(bp,nil,nil,main,0,19+trial,true,true)||
               !issue(bp,nil,nil,second,0,91+trial,true,true))return 13;
            ctx.CommitCommandBuffer(true);
            if(((uint32_t*)mem)[0]!=91+trial)return 14;
        }
        fixture_backing=0;fixture_capacity=0;
    }
    free(mem);
    puts("PASS: native packet graph 64 texture RAW/view alias/blit/fallback trials and 64 physical wrapper alias trials; immutable bytes and actual Metal outputs");
    return 0;
}

static int TestComputeDependencies(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    using A=ComputeDependencyWindow::Admission;
    ComputeDependencyWindow graph;
    const ComputeAccessRange r{0,64,false,1},rr{32,96,false,1},w{32,48,true,1},adj{64,128,true,1},bad{9,8,true,1},alias_write{32,48,true,2};
    graph.Append({&r,1});
    if(graph.Classify({&rr,1})!=A::Independent||graph.Classify({&w,1})!=A::Barrier||
       graph.Classify({&adj,1})!=A::Independent||graph.Classify({&alias_write,1})!=A::AliasWait||graph.Classify({&bad,1})!=A::Invalid)return 1;
    graph.Reset();graph.Append({&w,1});
    if(graph.Classify({&r,1})!=A::Barrier||graph.Classify({&w,1})!=A::Barrier)return 2;

    auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; "
       "struct AB { device uint* dst [[id(0)]]; device const uint* src [[id(1)]]; }; "
       "kernel void write_value(constant AB& a [[buffer(0)]],constant uint& v [[buffer(1)]]){a.dst[0]=v;} "
       "kernel void add_value(constant AB& a [[buffer(0)]],constant uint& v [[buffer(1)]]){a.dst[0]=a.src[0]+v;}" options:nil error:&error];
    if(!lib){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 3;}
    auto writer=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"write_value"] error:&error];
    auto reader=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add_value"] error:&error];
    if(!writer||!reader)return 4;
    const auto page=static_cast<size_t>(getpagesize());
    void* backing=nullptr;if(posix_memalign(&backing,page,4*page))return 5;
    std::memset(backing,0,4*page);
    int failure=0;
    @autoreleasepool {
        auto main=[device newBufferWithBytesNoCopy:backing length:4*page options:MTLResourceStorageModeShared deallocator:nil];
        auto alias=[device newBufferWithBytesNoCopy:backing length:page options:MTLResourceStorageModeShared deallocator:nil];
        if(!main||!alias||main==alias)return 6;
        auto initial=draw.ConcurrentComputeReuses(),barriers=draw.ConcurrentComputeBarriers();
        const auto encode=[&](id<MTLComputePipelineState> ps,id<MTLBuffer> dst,size_t off,id<MTLBuffer> src,size_t from,uint32_t value,std::span<const ComputeAccessRange> uses) {
            if(!draw.BeginGuestComputePass(uses))return false;
            if(!uses.empty() && ctx.GetActiveComputeEncoder().dispatchType!=MTLDispatchTypeConcurrent)return false;
            if(uses.empty() && ctx.GetActiveComputeEncoder().dispatchType!=MTLDispatchTypeSerial)return false;
            draw.SetComputePipeline(ps);draw.UseResource(dst,MTLResourceUsageWrite);
            draw.UseResource(src,MTLResourceUsageRead);
            const uint64_t addresses[2]={dst.gpuAddress+off,src.gpuAddress+from};
            draw.SetComputeBytes(addresses,sizeof(addresses),0);draw.SetComputeBytes(&value,4,1);
            draw.Dispatch(1,1,1,1,1,1);return true;
        };
        auto cb=ctx.GetCurrentCommandBuffer();
        const auto main_id=reinterpret_cast<uintptr_t>((__bridge void*)main), alias_id=reinterpret_cast<uintptr_t>((__bridge void*)alias);
        const ComputeAccessRange a{0,4,true,main_id},b{page,page+4,true,main_id};
        const ComputeAccessRange consume[2]={{0,4,false,alias_id},{2*page,2*page+4,true,main_id}};
        const ComputeAccessRange overwrite{0,4,true,alias_id};
        const ComputeAccessRange overwrite_b{2*page,2*page+4,true,main_id};
        if(!encode(writer,main,0,main,3*page,19,{&a,1}) ||
           !encode(writer,main,page,main,3*page,7,{&b,1}) ||
           !encode(reader,main,2*page,alias,0,23,consume) ||
           !encode(writer,alias,0,main,3*page,9,{&overwrite,1}) ||
           !encode(writer,main,2*page,main,3*page,61,{&overwrite_b,1}) ||
           !encode(reader,main,3*page,main,2*page,5,{}))return 7;
        ctx.CommitCommandBuffer(true);
        auto words=static_cast<uint32_t*>(backing);
        // The first dependent read must observe the write before its alias
        // is overwritten; its result is later overwritten intentionally.
        std::fprintf(stderr,"[DependencyFixture] first status=%ld words=%u,%u,%u,%u reuses=%llu barriers=%llu\n",
            (long)cb.status,words[0],words[page/4],words[2*page/4],words[3*page/4],
            (unsigned long long)(draw.ConcurrentComputeReuses()-initial),(unsigned long long)(draw.ConcurrentComputeBarriers()-barriers));
        if(cb.status!=MTLCommandBufferStatusCompleted ||
           words[0]!=9||words[page/4]!=7||words[2*page/4]!=61||words[3*page/4]!=66||
           draw.ConcurrentComputeReuses()-initial!=3||draw.ConcurrentComputeBarriers()-barriers!=2)failure=8;

        // Exercise repeated actual cross-wrapper RAW/WAR ordering.
        // A single passing run did not suffice for the scope-only design.
        const ComputeAccessRange copy_a[2]={{0,4,false,alias_id},{page,page+4,true,main_id}};
        unsigned bad_alias=0;
        for(unsigned trial=0;trial<64;++trial){
            const uint32_t v=19+trial;
            if(!encode(writer,main,0,main,3*page,v,{&a,1}) ||
               !encode(reader,main,page,alias,0,23,copy_a) ||
               !encode(writer,alias,0,main,3*page,9,{&overwrite,1}))return 9;
            auto second=ctx.GetCurrentCommandBuffer();ctx.CommitCommandBuffer(true);
            if(second.status!=MTLCommandBufferStatusCompleted || words[0]!=9||words[page/4]!=v+23){
                if(bad_alias<4)std::fprintf(stderr,"[DependencyFixture] trial=%u status=%ld alias=%u result=%u expected=%u\n",trial,(long)second.status,words[0],words[page/4],v+23);
                ++bad_alias;
            }
        }
        if(bad_alias)failure=10;
        std::fprintf(stderr,"[DependencyFixture] real-completion cross-wrapper trials=%u/64\n",64-bad_alias);

        // Exact two actual ranges prepared from canonical backing, then
        // a changed virtual mapping must select the newly mapped page.
        using namespace Libs::LibKernel::Memory;
        fixture_backing=reinterpret_cast<uint64_t>(backing);fixture_capacity=4*page;fixture_page=page;
        auto& manager=MetalBufferManager::Instance();
        size_t before=0,after=0;uint64_t bytes=0;manager.CacheStats(&before,&bytes);
        const MetalBufferManager::GuestRange reqs[2]={{fixture_guest,16},{fixture_guest+page,16}};
        manager.PrepareStableRanges(reqs);manager.CacheStats(&after,&bytes);
        auto first=manager.GetBufferForGuestRange(fixture_guest,16);
        auto warm=manager.GetBufferForGuestRange(fixture_guest,16);
        auto other=manager.GetBufferForGuestRange(fixture_guest+page,16);
        fixture_remap=true;auto remapped=manager.GetBufferForGuestRange(fixture_guest,16);
        if(after-before!=2||!first.IsValid()||!other.IsValid()||!remapped.IsValid()||first.buffer!=warm.buffer||
           static_cast<uint8_t*>(first.buffer.contents)+first.offset!=backing||
           static_cast<uint8_t*>(other.buffer.contents)+other.offset!=static_cast<uint8_t*>(backing)+page||
           static_cast<uint8_t*>(remapped.buffer.contents)+remapped.offset!=static_cast<uint8_t*>(backing)+2*page||
           remapped.buffer==first.buffer)failure=11;
        fixture_backing=0;fixture_remap=false;manager.ClearCache();
    }
    std::free(backing);
    if(failure)return failure;
    std::puts("PASS: physical interval RAW/WAR/WAW, independent compute reuse and same-object barriers and real cross-wrapper completion, 64 exact alias trials; two parallel resource wrappers, hot identity and remapped backing validated");
    return 0;
}

static int TestBoundedRenderBatch(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    using Libs::Graphics::Prospero::PrimitiveType;
    auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
       "vertex float4 vs(uint i [[vertex_id]]){const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[i],0,1);}\n"
       "[[patch(quad,4)]] vertex float4 tes(float2 uv [[position_in_patch]]){return float4(uv*2.f-1.f,0,1);}\n"
       "fragment float4 fs(){return float4(32.0f/255.0f,64.0f/255.0f,0,1);}" options:nil error:&err];
    if(!lib)return 1;
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"vs"];pd.fragmentFunction=[lib newFunctionWithName:@"fs"];
    auto a=pd.colorAttachments[0];a.pixelFormat=MTLPixelFormatRGBA8Unorm;a.blendingEnabled=YES;a.sourceRGBBlendFactor=MTLBlendFactorOne;a.destinationRGBBlendFactor=MTLBlendFactorOne;
    auto ordinary=[device newRenderPipelineStateWithDescriptor:pd error:&err];if(!ordinary)return 2;
    pd.vertexFunction=[lib newFunctionWithName:@"tes"];pd.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;pd.maxTessellationFactor=64;pd.tessellationFactorFormat=MTLTessellationFactorFormatHalf;pd.tessellationControlPointIndexType=MTLTessellationControlPointIndexTypeNone;pd.tessellationFactorStepFunction=MTLTessellationFactorStepFunctionPerPatch;pd.tessellationOutputWindingOrder=MTLWindingClockwise;pd.tessellationPartitionMode=MTLTessellationPartitionModeInteger;
    auto tess=[device newRenderPipelineStateWithDescriptor:pd error:&err];if(!tess){std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);return 3;}
    constexpr uint32_t columns=32,limit=8;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:columns height:4 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto target=[device newTextureWithDescriptor:td];
    const uint16_t idx[]={0,1,2};auto ib=[device newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    MTLDrawPrimitivesIndirectArguments indirect{3,1,0,0};auto args=[device newBufferWithBytes:&indirect length:sizeof(indirect) options:MTLResourceStorageModeShared];
    std::array<_Float16,6> half{2,2,2,2,2,2};auto factors=[device newBufferWithBytes:half.data() length:sizeof(half) options:MTLResourceStorageModeShared];
    if(!target||!ib||!args||!factors)return 4;
    MetalRenderPassDesc pass{};pass.color_attachment_count=1;pass.color_attachments[0].texture=target;pass.color_attachments[0].store_action=MTLStoreActionStore;pass.color_attachments[0].load_action=MTLLoadActionClear;
    uint32_t used=0,commits=0,patches=0;std::vector<id<MTLCommandBuffer>> buffers;
    for(uint32_t i=0;i<2*columns;++i){
        if(i==13){ctx.CommitCommandBuffer(false);used=0;}
        auto cb=ctx.GetCurrentCommandBuffer();if(buffers.empty()||buffers.back()!=cb)buffers.push_back(cb);
        if(!ctx.GetActiveRenderEncoder()){if(!draw.BeginRenderPass(pass))return 5;pass.color_attachments[0].load_action=MTLLoadActionLoad;}
        const bool patch=i%11==0,ind=i>=6&&i<=9;
        draw.SetRenderPipeline(patch?tess:ordinary);draw.SetViewport(0,0,columns,4,0,1);draw.SetScissor(i%columns,0,1,4);
        const bool last=!ind||i==9;uint32_t units=1;
        if(patch){
            auto enc=ctx.GetActiveRenderEncoder();[enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];[enc drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];units=4;++patches;draw.FinishDrawBatch(true,units);
        }else if(ind)draw.DrawIndirect(PrimitiveType::kTriList,args,0,last);
        else if(i%2)draw.DrawIndexed(PrimitiveType::kTriList,3,ib,0,MTLIndexTypeUInt16);
        else draw.Draw(PrimitiveType::kTriList,3);
        used+=units;const bool full=used>=limit&&last;
        if(full){if(ctx.GetActiveRenderEncoder()!=nil)return 6;used=0;++commits;}
        else if(ctx.GetActiveRenderEncoder()==nil)return 7;
    }
    ctx.CommitCommandBuffer(true);
    for(auto cb:buffers)if(cb.status!=MTLCommandBufferStatusCompleted)return 8;
    uint8_t pixels[columns*4*4]{};[target getBytes:pixels bytesPerRow:columns*4 fromRegion:MTLRegionMake2D(0,0,columns,4) mipmapLevel:0];
    for(unsigned i=0;i<columns*4;++i)if(pixels[i*4]!=64||pixels[i*4+1]!=128||pixels[i*4+2]!=0){std::fprintf(stderr,"render split pixel %u = %u,%u,%u\n",i,pixels[i*4],pixels[i*4+1],pixels[i*4+2]);return 9;}
    std::printf("PASS: 64 direct/indexed/indirect/native-patch draws (%u patches), %zu physical CBs, %u bounded commits; 128 blended pixels exact across load/store and multi-draw boundary\n",patches,buffers.size(),commits);return 0;
}

// Profiling starts only inside the selected race window and must not
// attribute a mixed compute pass to the first shader's identity.
static int TestProfileAttribution(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    using Libs::Graphics::TraceWindow::g_flip;
    auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();
    g_flip.store(0);if(PassTimerEnabled())return 1;
    g_flip.store(2);if(!PassTimerEnabled())return 2;
    if(![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])return 3;
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void f(device uint* x [[buffer(0)]],constant uint& i [[buffer(1)]]){x[i]=i+7u;}" options:nil error:&error];
    if(!lib)return 4;
    auto pipe=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"f"] error:&error];
    auto data=[device newBufferWithLength:12 options:MTLResourceStorageModeShared];if(!pipe||!data)return 5;
    std::memset(data.contents,0,12);
    if(!draw.BeginComputePass())return 6;
    draw.SetComputePipeline(pipe);draw.SetComputeBuffer(data,0,0);
    for(uint32_t i=0;i<2;++i){PassTimerNote(i==0?"fixture-A":"fixture-B");draw.SetComputeBytes(&i,4,1);draw.Dispatch(1,1,1,1,1,1);}
    draw.EndComputePass();
    if(!draw.BeginComputePass())return 7;
    draw.SetComputePipeline(pipe);draw.SetComputeBuffer(data,0,0);uint32_t i=2;
    PassTimerNote("fixture-C");draw.SetComputeBytes(&i,4,1);draw.Dispatch(1,1,1,1,1,1);
    draw.EndComputePass();auto cb=ctx.GetCurrentCommandBuffer();ctx.CommitCommandBuffer(true);
    auto words=static_cast<const uint32_t*>(data.contents);
    if(cb.status!=MTLCommandBufferStatusCompleted||words[0]!=7||words[1]!=8||words[2]!=9)return 8;
    std::puts("PASS: GPU timestamp profiling window, mixed and homogeneous passes; exact compute data");return 0;
}

static int TestNativeCompileBatch(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    // Four immutable stage sources, one duplicate key, one invalid source.
    // No consumer can see incomplete compilation or silently ignore errors.
    const std::string h="#include <metal_stdlib>\nusing namespace metal;\n";
    const std::array<std::string,4> src{
        h+"kernel void main0(device uint* x [[buffer(0)]],uint i [[thread_position_in_grid]]){x[i]=i*3+1;}",
        h+"kernel void main0(device uint* x [[buffer(0)]],uint i [[thread_position_in_grid]]){x[i]=i*7+2;}",
        h+"[[patch(triangle,3)]] vertex float4 main0(float3 uv [[position_in_patch]]){return float4(uv.xy,0,1);}",
        h+"fragment float4 main0(){return float4(0,1,0,1);}"};
    const std::array<uint32_t,4> stage{4,4,8,2};std::array<uint64_t,4> hashes{};
    NativeMslCompileBatch batch;
    for(unsigned i=0;i<src.size();++i){hashes[i]=NativeMslFunctionKey(0x4abc00u+i,stage[i],src[i]);batch.Submit(src[i],stage[i],hashes[i]);}
    batch.Submit(src[0],stage[0],hashes[0]);
    auto results=batch.Finish();if(results.size()!=5)return 1;
    for(auto& r:results)if(!r.error.empty()){std::fprintf(stderr,"batch failure %s\n",r.error.c_str());return 2;}
    auto& shaders=MetalShaderManager::Instance();for(auto hash:hashes)if(!shaders.GetFunction(hash))return 3;
    if(!batch.Finish().empty())return 4;
    auto q=[device newCommandQueue];auto cb=[q commandBuffer];auto out=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    for(unsigned i=0;i<2;++i){NSError* e=nil;auto p=[device newComputePipelineStateWithFunction:shaders.GetFunction(hashes[i]) error:&e];if(!p)return 5;auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:p];[enc setBuffer:out offset:32*i atIndex:0];[enc dispatchThreads:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];[enc endEncoding];}
    [cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)return 6;auto words=static_cast<const uint32_t*>(out.contents);for(unsigned i=0;i<8;++i)if(words[i]!=i*3+1||words[i+8]!=i*7+2)return 7;
    batch.Submit("this is invalid metal",4,0x44332211);results=batch.Finish();if(results.size()!=1||results[0].error.empty()||shaders.GetFunction(0x44332211))return 8;
    std::puts("PASS: concurrent native stage group, duplicate exact key, actual GPU outputs, explicit compile failure propagated");return 0;
}

// Exercise all six native graphics/compute stage roles, with distinct guest
// keys and cross-stage identical kernel code. Compare actual GPU output and
// preserve incompatible pipeline state as separate objects.
static int TestContentDedup(id<MTLDevice> device,const char* root,bool warm) {
    using namespace Libs::Graphics;
    using namespace Libs::Graphics::Metal;
    auto& cache=MetalBinaryCache::Instance();auto& shaders=MetalShaderManager::Instance();auto& pipes=MetalPipelineManager::Instance();
    if(!cache.Initialize(device,root,false))return 1;
    const std::string h="#include <metal_stdlib>\nusing namespace metal;\n";
    const std::string vs=h+"vertex float4 main0(uint i [[vertex_id]]){const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[i],0,1);}";
    const std::string ps=h+"fragment float4 main0(){return float4(1,0.5,0,1);}";
    const std::string cs=h+"kernel void main0(device uint* x [[buffer(0)]],uint i [[thread_position_in_grid]]){x[i]=i*3+7;}";
    const std::string tes=h+"[[patch(triangle,3)]] vertex float4 main0(float3 uv [[position_in_patch]]) {return float4(uv.xy,0,1);}";
    const std::array<std::string,6> src{vs,ps,cs,cs,cs,tes};
    const std::array<uint32_t,6> stage{1,2,4,6,7,8};
    constexpr unsigned reps=4,count=6*reps;
    std::array<uint64_t,count> hashes{};std::array<id<MTLFunction>,count> fn{};
    for(unsigned i=0;i<count;++i)hashes[i]=NativeMslFunctionKey(0xa0123400u+i,stage[i%6],src[i%6]);
    auto start=GetCompileStatus();
    // All exact-key producers contend on only four final source identities.
    std::barrier barrier(count);std::vector<std::thread> threads;
    for(unsigned i=0;i<count;++i)threads.emplace_back([&,i]{@autoreleasepool{
        barrier.arrive_and_wait();
        if(warm)fn[i]=shaders.LoadNativePrewarmFunction(hashes[i],true);
        else {auto r=shaders.CompileMslToFunction(src[i%6],"main0",stage[i%6],hashes[i]);fn[i]=r.success?r.function:nil;}
    }});
    for(auto& t:threads)t.join();threads.clear();
    if(GetCompileStatus().shaders-start.shaders!=4){std::fprintf(stderr,"content dedup shader creations=%llu\n",GetCompileStatus().shaders-start.shaders);return 2;}
    for(unsigned i=0;i<count;++i){if(!fn[i] || fn[i]!=fn[i%6] || shaders.GetFunction(hashes[i])!=fn[i])return 3;
        if(i%6>=2&&i%6<=4 && (!ShaderHasArgumentBuffer0(hashes[i])||fn[i]!=fn[2]))return 4;
        if(warm){auto r=shaders.CompileMslToFunction(src[i%6],"main0",stage[i%6],hashes[i]);if(!r.success||r.function!=fn[i])return 5;}}
    if(fn[0]==fn[1]||fn[0]==fn[5]||fn[1]==fn[2]||fn[2]==fn[5])return 6;
    if(warm && shaders.CompileMslToFunction(cs+"\n// wrong source","main0",4,hashes[2]).success)return 7;
    std::array<id<MTLRenderPipelineState>,reps> rp{},patch{};std::array<id<MTLComputePipelineState>,reps*3> cp{};
    auto render_key=[&](unsigned i,bool tess){MetalRenderPipelineKey key{};key.vs_hash=hashes[6*i+(tess?5:0)];key.fs_hash=hashes[6*i+1];key.primitive_type=static_cast<uint32_t>(tess?Prospero::PrimitiveType::kPatch:Prospero::PrimitiveType::kTriList);key.color_target_count=1;key.color_targets[0].pixel_format=MTLPixelFormatRGBA8Unorm;key.color_targets[0].write_mask=MTLColorWriteMaskAll;return key;};
    std::barrier pipeline_barrier(reps);
    for(unsigned i=0;i<reps;++i)threads.emplace_back([&,i]{@autoreleasepool{
        pipeline_barrier.arrive_and_wait();rp[i]=pipes.GetOrCreateRenderPipeline(render_key(i,false),fn[6*i],fn[6*i+1],i%2==0);
        patch[i]=pipes.GetOrCreateRenderPipeline(render_key(i,true),fn[6*i+5],fn[6*i+1],i%2==0);
        for(unsigned j=0;j<3;++j)cp[3*i+j]=pipes.GetOrCreateComputePipeline(hashes[6*i+2+j],fn[6*i+2+j],i%2==0);
    }});
    for(auto& t:threads)t.join();
    if(!rp[0]||!patch[0]||!cp[0]||GetCompileStatus().pipelines-start.pipelines!=3)return 8;
    for(unsigned i=0;i<reps;++i){if(rp[i]!=rp[0]||patch[i]!=patch[0])return 9;for(unsigned j=0;j<3;++j)if(cp[3*i+j]!=cp[0])return 10;}
    // Same functions, incompatible descriptors must not alias.
    auto mask=render_key(0,false);mask.color_targets[0].write_mask=MTLColorWriteMaskRed;
    auto masked=pipes.GetOrCreateRenderPipeline(mask,fn[0],fn[1]);
    auto other_format=render_key(0,false);other_format.color_targets[0].pixel_format=MTLPixelFormatBGRA8Unorm;
    auto bgra=pipes.GetOrCreateRenderPipeline(other_format,fn[0],fn[1]);
    auto partition=render_key(0,true);partition.tess_partitioning=3;
    auto other_patch=pipes.GetOrCreateRenderPipeline(partition,fn[5],fn[1]);
    if(!masked||!bgra||!other_patch||masked==rp[0]||bgra==rp[0]||other_patch==patch[0])return 11;
    const auto changed=h+"kernel void main0(device uint* x [[buffer(0)]],uint i [[thread_position_in_grid]]){x[i]=i*5+11;}";
    auto ch=NativeMslFunctionKey(0xabcu,4,changed);auto r=shaders.CompileMslToFunction(changed,"main0",4,ch);
    if(!r.success||r.function==fn[2])return 12;
    auto changed_pipe=pipes.GetOrCreateComputePipeline(ch,r.function);if(!changed_pipe||changed_pipe==cp[0])return 13;
    auto queue=[device newCommandQueue];auto cb=[queue commandBuffer];auto buf=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    for(unsigned i=0;i<2;++i){auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:i?changed_pipe:cp.back()];[enc setBuffer:buf offset:i*32 atIndex:0];[enc dispatchThreads:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];[enc endEncoding];}
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
    std::array<id<MTLTexture>,2> targets{[device newTextureWithDescriptor:td],[device newTextureWithDescriptor:td]};
    for(unsigned i=0;i<2;++i){auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=targets[i];pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,1,1);pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto enc=[cb renderCommandEncoderWithDescriptor:pass];[enc setRenderPipelineState:i?masked:rp.back()];[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[enc endEncoding];}
    [cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)return 14;
    auto words=static_cast<const uint32_t*>(buf.contents);for(unsigned i=0;i<8;++i)if(words[i]!=i*3+7||words[i+8]!=i*5+11)return 15;
    for(unsigned i=0;i<2;++i){std::array<uint8_t,256> bytes{};[targets[i] getBytes:bytes.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];for(unsigned j=0;j<256;j+=4)if(bytes[j]!=255||bytes[j+1]!=(i?0:128)||bytes[j+2]!=(i?255:0)||bytes[j+3]!=255)return 16;}
    auto after=GetCompileStatus();if(after.shaders-start.shaders!=5||after.pipelines-start.pipelines!=7)return 17;
    auto stats=cache.GetStats();if(stats.archive_adds!=0|| (warm?stats.journal_entries_written!=0:stats.journal_entries_written!=24)){
        std::fprintf(stderr,"dedup journal records written=%llu loaded=%llu\n",stats.journal_entries_written,stats.journal_entries_loaded);return 18;}
    std::printf("PASS: content dedup %s, 24 distinct native keys / 4 final functions, 20 guest pipeline keys / 3 actual PSOs, incompatible source/state separate, exact 128 pixels and 16 compute words\n",warm?"warm":"cold");
    cache.Shutdown();return 0;
}

// Optional local captured-library validation. These are real compiled
// stages and real PSOs, not execution with guessed guest resource contents.
static int TestPatchPhaseLibraries(const char* manifest) {
    using namespace Libs::Graphics::Metal;
    auto* f=std::fopen(manifest,"r");if(!f)return 1;
    auto& shaders=MetalShaderManager::Instance();unsigned total=0,ready=0;
    unsigned long long ls,hs,lg,hg;unsigned cp,rb;
    while(std::fscanf(f,"%llx %llx %llx %llx %u %u",&ls,&hs,&lg,&hg,&cp,&rb)==6) {
        ++total;
        auto l=shaders.LoadNativePrewarmFunction(ls,true),h=shaders.LoadNativePrewarmFunction(hs,true);
        if(!l||!h){std::fprintf(stderr,"original phase library missing\n");continue;}
        const bool ahead=std::getenv("KYTY_METAL_TESS_FUSION_AHEAD")!=nullptr;
        const auto wrong_cp=cp==32?31:cp+1;
        if(shaders.LoadFusedPatchPipeline(ls,hs,lg,hg,wrong_cp,rb)) {std::fclose(f);return 2;}
        if(ahead) {
            MetalCompilePool::Instance().WaitIdle();
            if(shaders.LoadFusedPatchPipeline(ls,hs,lg,hg,wrong_cp,rb)){std::fclose(f);return 2;}
        }
        auto state=shaders.LoadFusedPatchPipeline(ls,hs,lg,hg,cp,rb);
        if(ahead) {
            if(state){std::fclose(f);return 4;}
            // No renderer wait in Load; the test explicitly drains the
            // worker pool and verifies the exact asynchronously built PSO.
            MetalCompilePool::Instance().WaitIdle();
            state=shaders.LoadFusedPatchPipeline(ls,hs,lg,hg,cp,rb);
        }
        if(!state || state.maxTotalThreadsPerThreadgroup<64)continue;
        if(shaders.LoadFusedPatchPipeline(ls,hs,lg,hg,cp,rb)!=state){std::fclose(f);return 3;}
        ++ready;
    }
    std::fclose(f);std::printf("PASS: captured phase library loader %u/%u, exact identity, argument ABI and 64-lane PSO, wrong CP rejected, ahead=%u\n",ready,total,unsigned(std::getenv("KYTY_METAL_TESS_FUSION_AHEAD")!=nullptr));
    return ready && ready==total?0:1;
}

static int TestSizedComputePipeline(id<MTLDevice> device) {
    using namespace Libs::Graphics::Metal;
    constexpr uint32_t threads=65536,live=64;
    std::string source="#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void pressure(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],uint i [[thread_position_in_grid]]){\n";
    for(uint32_t j=0;j<live;++j)
        source+="uint v"+std::to_string(j)+"=in[i+"+std::to_string(j*threads)+"u];\n";
    source+="for(uint r=0;r<24;++r){\n";
    for(uint32_t j=0;j<live;++j) {
        auto v="v"+std::to_string(j),w="v"+std::to_string((j+17)%live);
        source+=v+"=rotate("+v+"*1664525u+"+w+"+1013904223u,("+w+"^r)&31u);\n";
    }
    source+="}out[i]=";
    for(uint32_t j=0;j<live;++j)source+=(j?"+v":"v")+std::to_string(j);
    source+=";}\n";
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:nil error:&error];
    if(!lib){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 1;}
    auto fn=[lib newFunctionWithName:@"pressure"];
    MetalPipelineManager manager;
    auto base=manager.GetOrCreateComputePipeline(0xdead1234,fn);
    auto p32=manager.GetOrCreateSizedComputePipeline(0xdead1234,fn,32);
    auto p64=manager.GetOrCreateSizedComputePipeline(0xdead1234,fn,64);
    if(!base || !p32 || !p64 || p32==p64 || base==p32 ||
       p32.maxTotalThreadsPerThreadgroup<32 || p64.maxTotalThreadsPerThreadgroup<64 ||
       manager.GetOrCreateSizedComputePipeline(0xdead1234,fn,32)!=p32 ||
       manager.GetOrCreateSizedComputePipeline(0xdead1234,fn,0) ||
       manager.GetOrCreateSizedComputePipeline(0xdead1234,fn,1025) ||
       manager.GetOrCreateComputePipeline(0xdead1234,fn)!=base)return 2;
    auto input=[device newBufferWithLength:threads*live*4 options:MTLResourceStorageModeShared];
    auto output=[device newBufferWithLength:threads*4 options:MTLResourceStorageModeShared];
    auto data=static_cast<uint32_t*>(input.contents);
    for(uint32_t i=0;i<threads*live;++i)data[i]=(i*2654435761u)^(i>>5);
    auto queue=[device newCommandQueue];
    std::vector<uint32_t> ref(threads);
    auto run=[&](id<MTLComputePipelineState> ps,uint32_t size){
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:ps];[enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:output offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(threads/size,1,1) threadsPerThreadgroup:MTLSizeMake(size,1,1)];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        return cb.status==MTLCommandBufferStatusCompleted?1000.0*(cb.GPUEndTime-cb.GPUStartTime):-1.0;
    };
    if(run(base,32)<0)return 3;
    std::memcpy(ref.data(),output.contents,threads*4);
    std::vector<double> old_ms,new_ms;
    for(unsigned k=0;k<12;++k) {
        const bool sized=(k%2)!=0;
        const auto ms=run(sized?p32:base,32);
        if(ms<0 || std::memcmp(ref.data(),output.contents,threads*4)!=0)return 4;
        (sized?new_ms:old_ms).push_back(ms);
    }
    if(run(p64,64)<0 || std::memcmp(ref.data(),output.contents,threads*4)!=0)return 5;
    std::sort(old_ms.begin(),old_ms.end());std::sort(new_ms.begin(),new_ms.end());
    std::printf("PASS: sized compute exact %u words, 32/64-thread PSOs separated; generic max=%lu, sized max=%lu; 32-lane GPU median generic=%.4fms sized=%.4fms\n",
        threads,(unsigned long)base.maxTotalThreadsPerThreadgroup,(unsigned long)p32.maxTotalThreadsPerThreadgroup,
        (old_ms[2]+old_ms[3])*0.5,(new_ms[2]+new_ms[3])*0.5);
    return 0;
}

int main(int argc, char** argv) {
	@autoreleasepool {
		using namespace Libs::Graphics::Metal;
		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device) { std::fprintf(stderr, "Metal GPU unavailable\n"); return 1; }
		if (argc > 1 && std::strcmp(argv[1], "--multi-draw") == 0) return MultiDrawIndirect(device) ? 1 : 0;
        if(argc==2 && std::strcmp(argv[1],"--sized-compute")==0)return TestSizedComputePipeline(device);
        if(argc==2 && std::strcmp(argv[1],"--bounded-compute")==0)return TestBoundedComputeBatch(device);
        if(argc==2 && std::strcmp(argv[1],"--bounded-render")==0)return TestBoundedRenderBatch(device);
        if(argc==2 && std::strcmp(argv[1],"--prepared-render")==0)return TestPreparedRenderBatch(device);
        if(argc==2 && std::strcmp(argv[1],"--compute-dependencies")==0)return TestComputeDependencies(device);
        if(argc==2 && std::strcmp(argv[1],"--native-packet-graph")==0)return TestNativePacketGraph(device);
        if(argc==2 && std::strcmp(argv[1],"--compile-feed")==0)return TestCompileFeed(device);
        if(argc==2 && std::strcmp(argv[1],"--atmos-writer")==0)return TestAtmosWriterProbe(device);
        if(argc==2 && std::strcmp(argv[1],"--profile-attribution")==0)return TestProfileAttribution(device);
        if(argc==2 && std::strcmp(argv[1],"--native-compile-batch")==0)return TestNativeCompileBatch(device);
        if(argc==3 && std::strcmp(argv[1],"--phase-library-check")==0)return TestPatchPhaseLibraries(argv[2]);
        if(argc==3 && (std::strcmp(argv[1],"--content-record")==0||std::strcmp(argv[1],"--content-warm")==0))return TestContentDedup(device,argv[2],std::strcmp(argv[1],"--content-warm")==0);
        if(argc==2 && std::strcmp(argv[1],"--forecast-window")==0)return TestForecastWindow();
        if(argc==3 && std::strcmp(argv[1],"--journal-forecast")==0)return TestPersistentPipelineJournal(device,argv[2],true,false,true);
        if(argc==3 && std::strcmp(argv[1],"--journal-ahead")==0)return TestPersistentPipelineJournal(device,argv[2],true,true);
        if(argc==3 && (std::strcmp(argv[1],"--journal-record")==0 || std::strcmp(argv[1],"--journal-warm")==0))return TestPersistentPipelineJournal(device,argv[2],std::strcmp(argv[1],"--journal-warm")==0);
		NSError* error = nil;
		NSString* source = @"#include <metal_stdlib>\nusing namespace metal;\n"
		    "vertex float4 vs(uint id [[vertex_id]]) { const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)}; return float4(p[id],0,1); }\n"
		    "vertex float4 polygon(uint id [[vertex_id]], uint instance [[instance_id]]) {"
		    " const float2 p[4]={float2(-1,-1),float2(1,-1),float2(1,1),float2(-1,1)};"
		    " return instance==2 && id>=5 && id<9 ? float4(p[id-5],0,1) : float4(2,2,0,1); }\n"
		    "struct D { float depth [[depth(any)]]; }; fragment D depth_only() { D d; d.depth=0.25f; return d; }\n"
		    "fragment float4 color() { return float4(0.5f,0,0,1); }\n"
		    "fragment float4 redc() { return float4(1,0,0,1); }\n"
		    "fragment float4 greenc() { return float4(0,1,0,1); }\n"
		    "struct MRT { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; float4 c3 [[color(3)]]; float4 c4 [[color(4)]]; float4 c5 [[color(5)]]; };\n"
		    "fragment MRT mrt() { MRT m; m.c0=float4(.125,.5,.75,.5); m.c1=float4(.25,.5,.75,.5); m.c2=float4(.375,.5,.75,.5); m.c3=float4(.5,.5,.75,.5); m.c4=float4(.625,.5,.75,.5); m.c5=float4(.75,.5,.75,.5); return m; }";
		MTLCompileOptions* options = [MTLCompileOptions new];
		options.languageVersion = MTLLanguageVersion3_0; // Match the native shader manager.
		id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
		if (!library) { std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
		if (DirectPolygonPixels(device, library)) return 1;
		if (argc == 2 && std::strcmp(argv[1], "--direct-polygon") == 0) return 0;
		if (!PreparedFramePixels(device)) { std::fprintf(stderr,"prepared frame pixel mismatch\n"); return 1; }
		if (RenderStateCachePixels(device, library)) return 1;
        MetalPipelineManager manager;
        // Independent compute and render pipeline construction, then exact
        // immutable cache-key reuse. All execution still uses the original queue.
        auto patchlib=[device newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal; "
             "kernel void local(device uint* p [[buffer(0)]]) { *p=19u; } "
             "kernel void control(device uint* p [[buffer(0)]]) { *p+=23u; } "
             "[[patch(quad,4)]] vertex float4 eval(float2 uv [[position_in_patch]]) { return float4(uv*2-1,0,1); } "
             "fragment float4 frag() { return float4(1,0,0,1); }"
            options:options error:&error];
        if(!patchlib){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 1;}
        MetalRenderPipelineKey patch_key{};
        patch_key.vs_hash=0xf001;patch_key.fs_hash=0xf002;
        patch_key.primitive_type=uint32_t(Libs::Graphics::Prospero::PrimitiveType::kPatch);
        patch_key.tess_topology=3;patch_key.tess_partitioning=2;
        patch_key.color_target_count=1;patch_key.color_targets[0].pixel_format=MTLPixelFormatRGBA8Unorm;
        auto l=[patchlib newFunctionWithName:@"local"],h=[patchlib newFunctionWithName:@"control"];
        auto v=[patchlib newFunctionWithName:@"eval"],f=[patchlib newFunctionWithName:@"frag"];
        // A live prefix is encoded before the three cold patch PSOs.
        // The owner callback must execute once, on this thread, before
        // the worker batch starts. A hit must not submit another buffer.
        auto& ctx=MetalContext::Instance();auto& draw=MetalDrawExecutor::Instance();
        auto data=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if(!data||!draw.BeginComputePass())return 1;
        auto prefix=manager.GetOrCreateComputePipeline(0xf000,l);
        if(!prefix)return 1;
        draw.SetComputePipeline(prefix);draw.SetComputeBuffer(data,0,0);draw.Dispatch(1,1,1,1,1,1);
        auto first=ctx.GetCurrentCommandBuffer();
        struct PatchFeedProbe {MetalDrawExecutor* draw;std::thread::id owner;MetalRenderPassDesc resume{};bool reopen=false,fed=false,wrong_thread=false;unsigned calls=0;};
        PatchFeedProbe probe{&draw,std::this_thread::get_id()};
        Libs::Graphics::ShaderProgramMissHook hook{&probe,[](void* v){
            auto& p=*static_cast<PatchFeedProbe*>(v);++p.calls;
            if(std::this_thread::get_id()!=p.owner){p.wrong_thread=true;return;}
            p.fed=p.draw->SubmitBeforeCompile(p.resume,p.reopen);
        }};
        auto patch=manager.GetOrCreatePatchPipelines(0xf003,l,0xf004,h,patch_key,v,f,hook);
        if(!patch.ls||!patch.hs||!patch.render||probe.calls!=1||probe.wrong_thread||!probe.fed||probe.reopen||ctx.GetActiveComputeEncoder())return 1;
        auto again=manager.GetOrCreatePatchPipelines(0xf003,l,0xf004,h,patch_key,v,f,hook);
        if(again.ls!=patch.ls||again.hs!=patch.hs||again.render!=patch.render||probe.calls!=1)return 1;
        // Complete the submitted prefix on the original queue, not a fake
        // completion or an independent queue racing the previous write.
        if(!draw.BeginComputePass())return 1;
        draw.SetComputePipeline(patch.hs);draw.SetComputeBuffer(data,0,0);draw.Dispatch(1,1,1,1,1,1);
        auto second=ctx.GetCurrentCommandBuffer();ctx.CommitCommandBuffer(true);
        if(first==second||first.status!=MTLCommandBufferStatusCompleted||second.status!=MTLCommandBufferStatusCompleted||
            *static_cast<uint32_t*>(data.contents)!=42)return 1;
        std::puts("PASS: patch pipeline batch feeds real GPU prefix once on owner before worker join, exact ordered data=42, no submit on hit");

        auto cb=[[device newCommandQueue] commandBuffer];
        for(auto state:{patch.ls,patch.hs}) {
            auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:state];
            [enc setBuffer:data offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc endEncoding];
        }
        [cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||*static_cast<uint32_t*>(data.contents)!=42)return 1;
        std::puts("PASS: LS/HS/TES patch pipelines, cached identities and ordered GPU data=42");

        // Real incompatible Metal varying pair, the same type of driver
        // validation error as the GT7 locn5 failure. Never recompile that
        // immutable pipeline key 7000 times. A new key or clear can retry.
        auto bad_lib=[device newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal; struct In { float4 p [[user(locn5)]]; }; fragment float4 bad(In in [[stage_in]]) { return in.p; }"
            options:options error:&error];
        if(!bad_lib)return 1;
        MetalRenderPipelineKey bad_key{};
        bad_key.vs_hash=0xabcdef;bad_key.fs_hash=0x123456;
        bad_key.primitive_type=uint32_t(Libs::Graphics::Prospero::PrimitiveType::kTriList);
        bad_key.color_target_count=1;bad_key.color_targets[0].pixel_format=MTLPixelFormatRGBA16Float;
        auto bad_vs=[library newFunctionWithName:@"vs"],bad_ps=[bad_lib newFunctionWithName:@"bad"];
        auto before=GetCompileStatus().failures;
        for(unsigned i=0;i<1000;++i)
            if(manager.GetOrCreateRenderPipeline(bad_key,bad_vs,bad_ps)!=nil)return 1;
        if(GetCompileStatus().failures!=before+1) {
            std::fprintf(stderr,"Incompatible pipeline cache retried %llu times\n",(unsigned long long)(GetCompileStatus().failures-before));return 1;
        }
        ++bad_key.fs_hash;
        if(manager.GetOrCreateRenderPipeline(bad_key,bad_vs,[library newFunctionWithName:@"color"])==nil)return 1;
        manager.ClearCaches();--bad_key.fs_hash;
        if(manager.GetOrCreateRenderPipeline(bad_key,bad_vs,bad_ps)!=nil || GetCompileStatus().failures!=before+2)return 1;
        std::puts("PASS: 1000 incompatible draws, one driver compilation failure; new key and cache clear validated");
		MetalRenderPipelineKey base {};
		base.vs_hash = 1; base.fs_hash = 2;
		base.primitive_type = uint32_t(Libs::Graphics::Prospero::PrimitiveType::kTriList);
		base.color_target_count = 1;
		base.color_targets[0].pixel_format = MTLPixelFormatRGBA16Float;
		base.color_targets[0].blending_enabled = true;
		base.color_targets[0].src_rgb = MTLBlendFactorSource1Alpha;
		base.color_targets[0].src_alpha = MTLBlendFactorSource1Alpha;
		base.color_targets[0].dst_rgb = MTLBlendFactorOneMinusSourceAlpha;
		base.color_targets[0].dst_alpha = MTLBlendFactorOneMinusSourceAlpha;
		base.depth_format = MTLPixelFormatDepth32Float;
		id<MTLFunction> vertex = [library newFunctionWithName:@"vs"];
		id<MTLFunction> depth_only = [library newFunctionWithName:@"depth_only"];
		if (manager.GetOrCreateRenderPipeline(base, vertex, depth_only) != nil) {
			std::fprintf(stderr, "Legacy depth-only blend state unexpectedly accepted\n"); return 1;
		}
		id<MTLCommandQueue> queue = [device newCommandQueue];
		unsigned failures = 0;
		for (unsigned mode = 0; mode < 2; ++mode) {
			auto key = base;
			key.fs_hash += mode;
			if (mode == 1) {
				key.color_targets[0].src_rgb = MTLBlendFactorOne;
				key.color_targets[0].src_alpha = MTLBlendFactorOne;
			}
			MaskUnwrittenColorAttachments(key, mode == 0 ? 0u : 1u);
			id<MTLFunction> fragment = mode == 0 ? depth_only : [library newFunctionWithName:@"color"];
			id<MTLRenderPipelineState> pipeline = manager.GetOrCreateRenderPipeline(key, vertex, fragment);
			if (!pipeline) return 1;
			MTLTextureDescriptor* color_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:8 height:8 mipmapped:NO];
			color_desc.storageMode = MTLStorageModeShared;
			color_desc.usage = MTLTextureUsageRenderTarget;
			id<MTLTexture> color = [device newTextureWithDescriptor:color_desc];
			uint16_t initial[8 * 8 * 4];
			const uint16_t rgba[] = {0x3400,0x3800,0x3a00,0x3c00}; // .25, .5, .75, 1
			for (unsigned i = 0; i < 8 * 8; ++i) std::memcpy(initial + i * 4, rgba, sizeof(rgba));
			[color replaceRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0 withBytes:initial bytesPerRow:8 * 8];
			MTLTextureDescriptor* depth_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:8 height:8 mipmapped:NO];
			depth_desc.storageMode = MTLStorageModePrivate;
			depth_desc.usage = MTLTextureUsageRenderTarget;
			id<MTLTexture> depth = [device newTextureWithDescriptor:depth_desc];
			MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = color;
			pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
			pass.colorAttachments[0].storeAction = MTLStoreActionStore;
			pass.depthAttachment.texture = depth;
			pass.depthAttachment.clearDepth = 1;
			pass.depthAttachment.loadAction = MTLLoadActionClear;
			pass.depthAttachment.storeAction = MTLStoreActionStore;
			MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
			ds.depthCompareFunction = MTLCompareFunctionAlways; ds.depthWriteEnabled = YES;
			id<MTLBuffer> readback = [device newBufferWithLength:8 * 256 options:MTLResourceStorageModeShared];
			id<MTLCommandBuffer> command = [queue commandBuffer];
			id<MTLRenderCommandEncoder> encoder = [command renderCommandEncoderWithDescriptor:pass];
			[encoder setRenderPipelineState:pipeline];
			[encoder setDepthStencilState:[device newDepthStencilStateWithDescriptor:ds]];
			[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[encoder endEncoding];
			id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
			[blit copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(8,8,1)
			            toBuffer:readback destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:8 * 256];
			[blit endEncoding]; [command commit]; [command waitUntilCompleted];
			if (command.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "%s\n", command.error.localizedDescription.UTF8String); return 1; }
			uint16_t output[8 * 8 * 4];
			[color getBytes:output bytesPerRow:8 * 8 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
			if (mode == 0) {
				failures += std::memcmp(initial, output, sizeof(initial)) != 0;
				failures += *(reinterpret_cast<const float*>(static_cast<const uint8_t*>(readback.contents) + 4 * 256) + 4) != 0.25f;
			} else {
				const uint16_t expected[] = {0x3800,0,0,0x3c00};
				failures += std::memcmp(output + (4 * 8 + 4) * 4, expected, sizeof(expected)) != 0;
			}
		}
		std::printf("Fragment color exports: legacy depth-only PSO rejected; 2 GPU cases, %u failures (depth written/color preserved, color blend retained)\n", failures);
		failures += MultipleTargets(device, manager, vertex, [library newFunctionWithName:@"mrt"]);
		failures += StencilMasking(device, manager, vertex, library);
		failures += ComputeIndirect(device);
        failures += DeferredLoadPass(device);
        failures += TestCompileFeed(device);
        failures += TestLightListProbe(device);
        failures += TestAtmosWriterProbe(device);
        failures += TestTypedUnitVolume(device);
        failures += TestAtmosDepthProbe(device);
        failures += TestSkyWriterProbe(device);
		return failures ? 1 : 0;
	}
}
