// Exercise the real function cache with two buffer-stride specializations of one guest shader.
#include "graphics/host_gpu/metal/metalShader.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/metal/metalCompileStatus.h"
#include <thread>
#include <filesystem>
#include <array>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace Libs::Graphics::Metal {
MetalContext::MetalContext() { m_device = MTLCreateSystemDefaultDevice(); }
MetalContext::~MetalContext() = default;
MetalContext& MetalContext::Instance() { static MetalContext context; return context; }
bool MetalContext::Initialize() { return m_device != nil; }
}
namespace Log {
bool IsSilent() { return true; }
void Write(fmt::text_style, std::string_view text) { std::fprintf(stderr, "%.*s", int(text.size()), text.data()); }
}

static unsigned Run(bool legacy) {
	using namespace Libs::Graphics::Metal;
	MetalShaderManager manager;
	constexpr uint64_t guest_hash = 0x123456789abcdef0ull;
	constexpr uint32_t stage = 4; // ShaderType::Compute
	const std::string sources[] = {
	    "#include <metal_stdlib>\nusing namespace metal;\n"
	    "kernel void main0(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) { out[0] = in[1]; }",
	    "#include <metal_stdlib>\nusing namespace metal;\n"
	    "kernel void main0(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) { out[0] = in[2]; }",
	};
	const uint64_t keys[] = {
	    legacy ? guest_hash : NativeMslFunctionKey(guest_hash, stage, sources[0]),
	    legacy ? guest_hash : NativeMslFunctionKey(guest_hash, stage, sources[1]),
	};
	for (unsigned i = 0; i < 2; ++i) {
		const auto compiled = manager.CompileMslToFunction(sources[i], "main0", stage, keys[i]);
		if (!compiled.success) {
			std::fprintf(stderr, "Compile failed: %s\n", compiled.error_log.c_str());
			return 100;
		}
	}
	// A rejected emission must not pick up a valid function from the same guest shader.
	const uint64_t failed_key = legacy ? guest_hash : NativeMslFunctionKey(guest_hash, stage, sources[0], false);
	unsigned failures = manager.GetFunction(failed_key) != nil;
	id<MTLDevice> device = MetalContext::Instance().GetDevice();
	id<MTLCommandQueue> queue = [device newCommandQueue];
	const uint32_t input[] = {0xdeadbeefu, 17, 34};
	id<MTLBuffer> in = [device newBufferWithBytes:input length:sizeof(input) options:MTLResourceStorageModeShared];
	id<MTLBuffer> out = [device newBufferWithLength:3 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> command = [queue commandBuffer];
	// Revisit A after compiling B: each cached function must keep its own stride.
	const unsigned variants[] = {0, 1, 0};
	for (unsigned i = 0; i < 3; ++i) {
		NSError* error = nil;
		id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:manager.GetFunction(keys[variants[i]]) error:&error];
		if (!pipeline) {
			std::fprintf(stderr, "Pipeline failed: %s\n", error.localizedDescription.UTF8String);
			return 100;
		}
		id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:out offset:i * sizeof(uint32_t) atIndex:0];
		[encoder setBuffer:in offset:0 atIndex:1];
		[encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[encoder endEncoding];
	}
	[command commit];
	[command waitUntilCompleted];
	if (command.status == MTLCommandBufferStatusError) {
		std::fprintf(stderr, "GPU failed: %s\n", command.error.localizedDescription.UTF8String);
		return 100;
	}
	const auto* values = static_cast<const uint32_t*>(out.contents);
	for (unsigned i = 0; i < 3; ++i) failures += values[i] != input[variants[i] + 1];
	std::printf("%s native function cache: outputs %u/%u/%u, rejected emission %s, %u failures\n",
	            legacy ? "Legacy" : "Specialized", values[0], values[1], values[2],
	            manager.GetFunction(failed_key) == nil ? "unbound" : "reused valid function", failures);
	return failures;
}

// Synthetic kernels only: exercise the production language selector and both
// persistent cache profiles without depending on a guest shader or its assets.
static unsigned DispatchProfiles(Libs::Graphics::Metal::MetalShaderManager& manager,
                                 const std::array<uint64_t,2>& keys) {
    using namespace Libs::Graphics::Metal;
    auto device=MetalContext::Instance().GetDevice();
    auto queue=[device newCommandQueue];
    auto output=[device newBufferWithLength:4*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if(!queue || !output)return 100;
    std::memset(output.contents,0xcd,output.length);
    auto command=[queue commandBuffer];
    constexpr unsigned variants[]{0,1,0};
    std::array<NSUInteger,2> argument_sizes{};
    for(unsigned i=0;i<std::size(variants);++i) {
        auto function=manager.GetFunction(keys[variants[i]]);
        if(!function)return 100;
        NSError* error=nil;
        auto pipeline=[device newComputePipelineStateWithFunction:function error:&error];
        auto arguments=[function newArgumentEncoderWithBufferIndex:0];
        if(!pipeline || !arguments || arguments.encodedLength==0) {
            std::fprintf(stderr,"Profile pipeline/arguments failed: %s\n",
                error?error.localizedDescription.UTF8String:"missing argument encoder");
            return 100;
        }
        argument_sizes[variants[i]]=arguments.encodedLength;
        auto buffer=[device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
        if(!buffer)return 100;
        std::memset(buffer.contents,0,buffer.length);
        [arguments setArgumentBuffer:buffer offset:0];
        [arguments setBuffer:output offset:i*sizeof(uint32_t) atIndex:0];
        auto encoder=[command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder useResource:output usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
    }
    [command commit];[command waitUntilCompleted];
    if(command.status!=MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr,"Profile GPU failed: %s\n",command.error.localizedDescription.UTF8String);
        return 100;
    }
    const auto* words=static_cast<const uint32_t*>(output.contents);
    constexpr uint32_t expected[]{0x30c0ffeeu,0x32c0ffeeu,0x30c0ffeeu,0xcdcdcdcdu};
    unsigned failures=argument_sizes[0]!=argument_sizes[1];
    for(unsigned i=0;i<std::size(expected);++i)failures+=words[i]!=expected[i];
    std::printf("MSL profiles GPU: %08x/%08x/%08x guard=%08x AB=%lu/%lu failures=%u\n",
        words[0],words[1],words[2],words[3],
        (unsigned long)argument_sizes[0],(unsigned long)argument_sizes[1],failures);
    return failures;
}

static unsigned RunProfileSmoke(bool legacy_reload,bool negative) {
    using namespace Libs::Graphics::Metal;
    if(@available(macOS 15.0,*)) {
        // Positive runtime selection is testable here. Older hosts cannot
        // validate a successfully compiled MSL 3.2 library.
    } else {
        std::fprintf(stderr,"MSL 3.2 profile smoke requires macOS 15 or newer\n");
        return 77;
    }
    constexpr uint64_t guest_hash=0x23456789abcdef01ull;
    constexpr uint32_t stage=4;
    constexpr std::string_view marker="// KYTY_MSL_DEVICE_COHERENCE_3_2";
    const std::array<std::string,2> sources{
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct AB { device uint* out [[id(0)]]; };\n"
        "kernel void main0(constant AB& ab [[buffer(0)]]) { ab.out[0]=0x30c0ffeeu; }\n",
        "// KYTY_MSL_DEVICE_COHERENCE_3_2\n"
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct AB { coherent(device) device atomic_uint* out [[id(0)]]; };\n"
        "kernel void main0(constant AB& ab [[buffer(0)]]) {\n"
        " atomic_store_explicit(&ab.out[0],0x32c0ffeeu,memory_order_relaxed);\n"
        " atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);\n}\n"
    };
    const std::array<uint64_t,2> keys{
        NativeMslFunctionKey(guest_hash,stage,sources[0]),
        NativeMslFunctionKey(guest_hash,stage,sources[1])
    };
    if(keys[0]==keys[1])return 100;
    MetalShaderManager manager;
    for(unsigned i=0;i<sources.size();++i) {
        const auto result=manager.CompileMslToFunction(sources[i],"main0",stage,keys[i]);
        if(!result.success) {
            std::fprintf(stderr,"Profile %u compile failed: %s\n",i,result.error_log.c_str());
            return 100;
        }
    }
    if(auto failures=DispatchProfiles(manager,keys))return failures;
    if(negative) {
        // The actual coherent type and fence must require 3.2. With the marker
        // removed, production should select 3.0 and reject this source.
        auto unmarked=sources[1];
        unmarked.erase(0,marker.size());
        const auto key=NativeMslFunctionKey(guest_hash,stage,unmarked);
        if(key==keys[0] || key==keys[1])return 100;
        const auto rejected=manager.CompileMslToFunction(unmarked,"main0",stage,key);
        if(rejected.success || manager.GetFunction(key)!=nil) {
            std::fprintf(stderr,"Unmarked coherent source incorrectly accepted by MSL 3.0\n");
            return 100;
        }
        std::puts("PASS: unmarked coherent source rejected at MSL 3.0");
    }
    if(legacy_reload) {
        manager.ClearCache();
        for(auto key:keys)if(manager.GetFunction(key)==nil) {
            std::fprintf(stderr,"Legacy source reload failed for %016llx\n",(unsigned long long)key);
            return 100;
        }
        if(auto failures=DispatchProfiles(manager,keys))return failures;
        std::puts("PASS: legacy source reload preserved both language profiles");
    }
    std::puts("PASS: MSL 3.0/3.2 profile identity, GPU values and argument-buffer layout");
    return 0;
}

int main(int argc,char** argv) {
    bool profile_smoke=false,legacy_reload=false,negative=false;
    for(int i=1;i<argc;++i) {
        const std::string_view arg=argv[i];
        if(arg=="--profile-smoke")profile_smoke=true;
        else if(arg=="--legacy-reload")legacy_reload=true;
        else if(arg=="--negative")negative=true;
        else {std::fprintf(stderr,"Unknown test argument: %s\n",argv[i]);return 1;}
    }
    if(!profile_smoke && (legacy_reload || negative))return 1;
	@autoreleasepool {
		if (!Libs::Graphics::Metal::MetalContext::Instance().GetDevice()) {
			std::fprintf(stderr, "Metal GPU unavailable\n");
			return 1;
		}
        if(profile_smoke) {
            using namespace Libs::Graphics::Metal;
            if(auto rc=RunProfileSmoke(legacy_reload,negative))return rc;
            if(auto* release=std::getenv("PROSPERO_TEST_RELEASE")) {
                // The test compiler cannot finish until both shaders have
                // executed. A wait on the graphics path would time out.
                auto st=GetCompileStatus();
                if(st.pending!=2 || st.NewShaders()!=2 || st.library_reads)return 110;
                std::filesystem::create_directory(release);
                for(int i=0;i<1000 && g_library_pending.load();++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                if(g_library_pending.load())return 111;
                std::puts("PASS: GPU completion before library persistence");
            }
            if(std::getenv("PROSPERO_TEST_WARM")) {
                auto st=GetCompileStatus();
                if(st.pending || st.library_reads!=2 || st.NewShaders() || st.active_shaders)return 112;
            }
            return 0;
        }
		// Prove that the same test exposes both old failures, then check the corrected identity.
		if (Run(true) != 2) return 1;
		return Run(false) == 0 ? 0 : 1;
	}
}
