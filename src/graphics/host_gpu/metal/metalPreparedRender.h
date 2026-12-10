#pragma once
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <utility>
#include <unordered_map>
#include "graphics/host_gpu/metal/metalContext.h"

// Ordered owner resolves every real resource and snapshots inline data.
// Workers encode only retained host objects and immutable numeric operands.
// The parent parallel render encoder orders children by CREATION order,
// irrespective of worker completion. No command buffer or guest completion
// is submitted by a worker.
namespace Libs::Graphics::Metal {
class PreparedRender {
public:
    enum class Op:uint8_t {Pipeline,Depth,Cull,Winding,Fill,Clip,Bias,Blend,Viewport,Scissor,Stencil,
        VertexBuffer,FragmentBuffer,VertexBytes,FragmentBytes,FragmentTexture,FragmentSampler,Resource,Draw,Indexed};
    struct Action {
        Op op{};
        __strong id object=nil;
        std::array<uint64_t,6> v{};
    };
    struct Packet {
        std::vector<Action> actions;
        std::vector<uint8_t> bytes;
        bool writable=false;
        Packet(){actions.reserve(32);bytes.reserve(5504);}
        void Add(Op op,id object,std::array<uint64_t,6> v={}){actions.push_back({op,object,v});}
        void Inline(Op op,const void* src,size_t length,uint32_t index) {
            const auto offset=bytes.size();
            auto p=static_cast<const uint8_t*>(src);bytes.insert(bytes.end(),p,p+length);
            Add(op,nil,{offset,length,index});
        }
        static float F(uint64_t v){return std::bit_cast<float>(uint32_t(v));}
        static double D(uint64_t v){return std::bit_cast<double>(v);}
        void Encode(id<MTLRenderCommandEncoder> e,std::unordered_map<uintptr_t,uint32_t>& declared) const {
            for(const auto& a:actions){
                const auto& v=a.v;
                switch(a.op){
                case Op::Pipeline:[e setRenderPipelineState:(id<MTLRenderPipelineState>)a.object];break;
                case Op::Depth:[e setDepthStencilState:(id<MTLDepthStencilState>)a.object];break;
                case Op::Cull:[e setCullMode:MTLCullMode(v[0])];break;
                case Op::Winding:[e setFrontFacingWinding:MTLWinding(v[0])];break;
                case Op::Fill:[e setTriangleFillMode:MTLTriangleFillMode(v[0])];break;
                case Op::Clip:[e setDepthClipMode:MTLDepthClipMode(v[0])];break;
                case Op::Bias:[e setDepthBias:F(v[0]) slopeScale:F(v[1]) clamp:F(v[2])];break;
                case Op::Blend:[e setBlendColorRed:F(v[0]) green:F(v[1]) blue:F(v[2]) alpha:F(v[3])];break;
                case Op::Viewport:[e setViewport:MTLViewport{D(v[0]),D(v[1]),D(v[2]),D(v[3]),D(v[4]),D(v[5])}];break;
                case Op::Scissor:[e setScissorRect:MTLScissorRect{v[0],v[1],v[2],v[3]}];break;
                case Op::Stencil:[e setStencilFrontReferenceValue:v[0] backReferenceValue:v[1]];break;
                case Op::VertexBuffer:[e setVertexBuffer:(id<MTLBuffer>)a.object offset:v[0] atIndex:v[1]];break;
                case Op::FragmentBuffer:[e setFragmentBuffer:(id<MTLBuffer>)a.object offset:v[0] atIndex:v[1]];break;
                case Op::VertexBytes:[e setVertexBytes:bytes.data()+v[0] length:v[1] atIndex:v[2]];break;
                case Op::FragmentBytes:[e setFragmentBytes:bytes.data()+v[0] length:v[1] atIndex:v[2]];break;
                case Op::FragmentTexture:[e setFragmentTexture:(id<MTLTexture>)a.object atIndex:v[0]];break;
                case Op::FragmentSampler:[e setFragmentSamplerState:(id<MTLSamplerState>)a.object atIndex:v[0]];break;
                case Op::Resource:{
                    auto& mask=declared[reinterpret_cast<uintptr_t>((__bridge void*)a.object)];
                    if((mask&v[0])!=v[0]) {
                        [e useResource:(id<MTLResource>)a.object usage:MTLResourceUsage(v[0]) stages:MTLRenderStageVertex|MTLRenderStageFragment];
                        mask|=uint32_t(v[0]);
                    }
                    break;
                }
                case Op::Draw:[e drawPrimitives:MTLPrimitiveType(v[0]) vertexStart:v[1] vertexCount:v[2] instanceCount:v[3] baseInstance:v[4]];break;
                case Op::Indexed:[e drawIndexedPrimitives:MTLPrimitiveType(v[0]) indexCount:v[1] indexType:MTLIndexType(v[2]) indexBuffer:(id<MTLBuffer>)a.object indexBufferOffset:v[3] instanceCount:v[4] baseVertex:int32_t(uint32_t(v[5])) baseInstance:uint32_t(v[5]>>32)];break;
                }
            }
        }
    };
    static PreparedRender& Get(){static auto* self=new PreparedRender;return *self;}
    static uint64_t Bits(float v){return std::bit_cast<uint32_t>(v);}
    static uint64_t Bits(double v){return std::bit_cast<uint64_t>(v);}
    static bool Enabled(){static const bool enabled=[] {const char* v=std::getenv("KYTY_METAL_PARALLEL_RENDER");return v&&v[0]=='1';}();return enabled;}
    bool Active() const{return parent!=nil;}
    Packet* Current(){return current.get();}
    uint64_t SubmittedDraws() const{return submitted;}
    uint64_t WorkerBatches() const{return batches;}
    uint64_t ParallelPasses() const{return passes;}
    uint64_t ReplayGeneration() const{return replay_generation;}
    static bool Adaptive(){static const bool on=std::getenv("KYTY_METAL_PARALLEL_RENDER_ADAPTIVE")!=nullptr;return on;}
    uint64_t InlineDraws()const{return inline_draws;}
    uint64_t SerialPasses()const{return serial_passes;}
    id<MTLRenderCommandEncoder> Begin(id<MTLCommandBuffer> cb,MTLRenderPassDescriptor* desc) {
        if(!Enabled())return nil;
        if(parent||observing)std::abort();
        // Predict admission from actual previous runs of the same pass.
        // This is only a recording policy, not a resource identity or
        // rendering cache. A wrong prediction cannot change guest work.
        if(Adaptive()){
            uint64_t key=1469598103934665603ull;
            const auto mix=[&](uint64_t n){key^=n;key*=1099511628211ull;};
            const auto attachment=[&](MTLRenderPassAttachmentDescriptor* a){
                mix(reinterpret_cast<uintptr_t>((__bridge void*)a.texture));mix(a.level);mix(a.slice);
                mix(a.loadAction);mix(a.storeAction);
            };
            for(unsigned i=0;i<8;++i)attachment(desc.colorAttachments[i]);
            attachment(desc.depthAttachment);attachment(desc.stencilAttachment);
            observed_key=key;observing=true;streak=longest=0;
            const auto& previous=history[key%history.size()];
            if(previous.key!=key || previous.longest<32){
                ++serial_passes;return nil;
            }
        }
        parent=[cb parallelRenderCommandEncoderWithDescriptor:desc];
        if(!parent)return nil;
        auto child=[parent renderCommandEncoder];
        if(!child){[parent endEncoding];parent=nil;return nil;}
        ++passes;return child;
    }
    // Flush preceding deferred draws BEFORE a serial fallback is bound.
    void Start(bool eligible) {
        if(current)std::abort();
        if(observing){
            if(eligible){if(streak<UINT32_MAX)++streak;if(streak>longest)longest=streak;}
            else streak=0;
        }
        if(!parent)return;
        if(!eligible){Flush();return;}
        current=std::make_unique<Packet>();
    }
    // A skipped/aborted draw still made state changes in the old path.
    // Replay them in order on the owner, never fabricate a draw.
    bool Cancel() {
        if(!current)return false;
        auto partial=std::move(current);
        Flush();
        std::unordered_map<uintptr_t,uint32_t> declared;
        if(auto e=MetalContext::Instance().GetActiveRenderEncoder())partial->Encode(e,declared);
        ++replay_generation;
        return true;
    }
    void Complete() {
        if(!current)std::abort();
        if(current->writable) {
            // A late resource write declaration is not eligible for worker
            // recording. Execute its exact packet in original sequence.
            Cancel();return;
        }
        pending.push_back(std::move(*current));current.reset();++submitted;
        if(pending.size()>=32)Flush();
    }
    // Any raw render state call must see all earlier queued draws.
    void BeforeSerialState(){if(!current && !pending.empty())Flush();}
    void Flush() {
        if(pending.empty())return;
        if(!parent)std::abort();
        // Do not create two new Metal child encoders and a dispatch job
        // for a tiny suffix. Record it in the current ordered owner child.
        if(Adaptive() && pending.size()<16){
            auto encoder=MetalContext::Instance().GetActiveRenderEncoder();
            if(!encoder)std::abort();
            std::unordered_map<uintptr_t,uint32_t> declared;
            for(const auto& draw:pending)draw.Encode(encoder,declared);
            inline_draws+=pending.size();pending.clear();++replay_generation;return;
        }
        // Bounded recording backlog, not a draw limit. All batches execute.
        if(inflight.load(std::memory_order_acquire)>=4)dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
        auto& ctx=MetalContext::Instance();
        auto worker=[parent renderCommandEncoder];
        auto owner=[parent renderCommandEncoder];
        if(!worker||!owner)std::abort();
        // Both children are allocated by the owner in guest order, before
        // any asynchronous encoder recording begins.
        ctx.SetActiveRenderEncoder(owner);
        auto batch=std::make_shared<const std::vector<Packet>>(std::move(pending));
        pending.clear();pending.reserve(32);
        ++batches;inflight.fetch_add(1,std::memory_order_relaxed);
        auto* self=this;
        dispatch_group_async(group,queue,^{
            @autoreleasepool {
                std::unordered_map<uintptr_t,uint32_t> declared;
                for(const auto& draw:*batch)draw.Encode(worker,declared);
                [worker endEncoding];
            }
            self->inflight.fetch_sub(1,std::memory_order_release);
        });
        if(batches<=5 || batches%128==0)
            std::fprintf(stderr,"[PreparedRender] batches=%llu draws=%llu passes=%llu pending=%u\n",
                (unsigned long long)batches,(unsigned long long)submitted,(unsigned long long)passes,inflight.load(std::memory_order_relaxed));
    }
    void End() {
        if(observing){
            history[observed_key%history.size()]={observed_key,longest};
            observing=false;
            const auto total=passes+serial_passes;
            if(total && total%4096==0)
                std::fprintf(stderr,"[PreparedRenderAdaptive] passes=%llu serial=%llu worker_batches=%llu inline_draws=%llu\n",
                    (unsigned long long)passes,(unsigned long long)serial_passes,(unsigned long long)batches,(unsigned long long)inline_draws);
        }
        if(!parent)return;
        Cancel();Flush();
        auto& ctx=MetalContext::Instance();
        if(auto e=ctx.GetActiveRenderEncoder())[e endEncoding];
        ctx.SetActiveRenderEncoder(nil);
        // Only the owner ends the parent after every child is encoded.
        dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
        [parent endEncoding];parent=nil;
    }
private:
    PreparedRender():queue(dispatch_queue_create("prospero.render.prepare",DISPATCH_QUEUE_CONCURRENT)),group(dispatch_group_create()){pending.reserve(32);}
    id<MTLParallelRenderCommandEncoder> parent=nil;
    dispatch_queue_t queue;
    dispatch_group_t group;
    std::unique_ptr<Packet> current;
    std::vector<Packet> pending;
    std::atomic<unsigned> inflight{0};
    struct PassHistory{uint64_t key=0;uint32_t longest=0;};
    std::array<PassHistory,512> history{};
    bool observing=false;
    uint64_t observed_key=0;
    uint32_t streak=0,longest=0;
    uint64_t submitted=0,batches=0,passes=0,replay_generation=0,serial_passes=0,inline_draws=0;
};

// RAII scope is entered after PSO/resource conversion, before binding
// current draw state. All live memory inspection remains on the owner.
struct PreparedRenderScope {
    explicit PreparedRenderScope(bool eligible){if(PreparedRender::Enabled())PreparedRender::Get().Start(eligible);}
    ~PreparedRenderScope(){if(PreparedRender::Enabled())PreparedRender::Get().Cancel();}
};
}
