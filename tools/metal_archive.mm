// Process-isolated, serial replay of full journal descriptors. Never link this
// recorder into the emulator. A separate process must verify every PSO hit.
#include "graphics/host_gpu/metal/metalShader.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "graphics/host_gpu/metal/metalShaderCache.h"
#include "graphics/host_gpu/metal/metalCompileStatus.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "common/logging/log.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace Log {
bool IsSilent() { return true; }
void Write(std::string_view text) { std::fprintf(stderr,"%.*s",int(text.size()),text.data()); }
void Write(fmt::text_style, std::string_view text) { std::fprintf(stderr,"%.*s",int(text.size()),text.data()); }
}

namespace Libs::Graphics::Metal {
uint64_t MetalDrawSequence() { return 0; }
MetalContext::MetalContext() { m_device=MTLCreateSystemDefaultDevice(); }
MetalContext::~MetalContext() = default;
MetalContext& MetalContext::Instance() { static MetalContext context;return context; }
bool MetalContext::Initialize() { return m_device!=nil; }

static id<MTLBinaryArchive> output=nil;
static unsigned render=0,compute=0;
void RecordOffline(MTLRenderPipelineDescriptor* desc) {
    if(output) {
        MTLRenderPipelineDescriptor* recording=[desc copy];
        recording.binaryArchives=@[];
        NSError* err=nil;
        if(![output addRenderPipelineFunctionsWithDescriptor:recording error:&err]) {
            NSLog(@"Render archive error %@",err);std::exit(4);
        }
    }
    ++render;
}
void RecordOffline(MTLComputePipelineDescriptor* desc) {
    if(output) {
        MTLComputePipelineDescriptor* recording=[desc copy];
        recording.binaryArchives=@[];
        NSError* err=nil;
        if(![output addComputePipelineFunctionsWithDescriptor:recording error:&err]) {
            NSLog(@"Compute archive error %@",err);std::exit(4);
        }
    }
    ++compute;
}
}

int main(int argc,char** argv) {
    using namespace Libs::Graphics::Metal;
    if(argc!=4)return 2;
    @autoreleasepool {
        auto device=MetalContext::Instance().GetDevice();
        auto& cache=MetalBinaryCache::Instance();
        auto& shaders=MetalShaderManager::Instance();
        auto& pipes=MetalPipelineManager::Instance();
        if(!cache.Initialize(device,{},false) || cache.JournalPath().empty())return 3;
        const std::string_view mode=argv[1];
        if(mode=="path") {
            std::puts((cache.JournalPath().string()+".verified.metallib").c_str());
            return 0;
        }
        const size_t limit=std::strtoul(argv[3],nullptr,10);
        if(!limit || limit>8192)return 2;
        NSError* error=nil;
        if(mode=="record") {
            output=[device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
            if(!output)return 4;
        } else if(mode!="verify" && mode!="replay")return 2;
        const auto jobs=cache.OfflinePlan();
        size_t skipped=0,patches=0,mesh=0;
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        double worst=0;
        for(const auto& job:jobs) @autoreleasepool {
            if(render+compute>=limit)break;
            const auto begin=Clock::now();
            if(auto* cs=std::get_if<uint64_t>(&job)) {
                auto fn=shaders.LoadNativePrewarmFunction(*cs,true);
                if(!fn){++skipped;continue;}
                if(!pipes.GetOrCreateComputePipeline(*cs,fn,true))return 5;
            } else {
                const auto& k=std::get<MetalRenderPipelineKey>(job);
                if(k.mesh_threads){++mesh;continue;}
                if(std::getenv("PROSPERO_COMPUTE_ONLY"))continue;
                auto vs=shaders.LoadNativePrewarmFunction(k.vs_hash,true);
                auto fs=k.fs_hash?shaders.LoadNativePrewarmFunction(k.fs_hash,true):nil;
                if(!vs || (k.fs_hash && !fs)){++skipped;continue;}
                if(!pipes.GetOrCreateRenderPipeline(k,vs,fs,true))return 5;
                if(k.primitive_type==static_cast<uint32_t>(Libs::Graphics::Prospero::PrimitiveType::kPatch))++patches;
            }
            worst=std::max(worst,std::chrono::duration<double,std::milli>(Clock::now()-begin).count());
        }
        std::fprintf(stderr,"[ArchiveTiming] plan=%zu patches=%zu mesh_excluded=%zu total_ms=%.2f worst_ms=%.2f\n",
            jobs.size(),patches,mesh,std::chrono::duration<double,std::milli>(Clock::now()-start).count(),worst);
        std::fprintf(stderr,"[ArchiveReplay] %s render=%u compute=%u skipped=%zu hits=%llu misses=%llu\n",
            argv[1],render,compute,skipped,(unsigned long long)g_archive_hits.load(),
            (unsigned long long)g_archive_misses.load());
        if(!render && !compute)return 6;
        if(output) {
            if(![output serializeToURL:[NSURL fileURLWithPath:@(argv[2])] error:&error]) {
                NSLog(@"Archive export error %@",error);return 7;
            }
        } else if(mode=="verify" && (g_archive_misses.load() || g_archive_hits.load()!=render+compute))return 8;
        cache.Shutdown();
    }
    return 0;
}
