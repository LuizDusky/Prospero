#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALSHADER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALSHADER_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/pipeline/compileMissHook.h"
#include "graphics/host_gpu/metal/metalPipelineCompileGate.h"
#include <map>
#include <array>

#include <condition_variable>
#include <future>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
typedef void* id;
#endif

namespace Libs::Graphics::Metal {

struct SpvcAbiLayout;

// Resource specialization changes native MSL even when the guest shader hash is unchanged.
// Failed emissions have a separate identity so they cannot resolve to a valid cached function.
[[nodiscard]] uint64_t NativeMslFunctionKey(uint64_t shader_hash, uint32_t stage,
                                         std::string_view source, bool emitted = true);

struct MetalShaderCompileResult {
#ifdef __OBJC__
	id<MTLFunction> function = nil;
	id<MTLLibrary>  library  = nil;
#else
	id              function = nullptr;
	id              library  = nullptr;
#endif
	std::string     msl_source;
	std::string     error_log;
	bool            success  = false;
};

class MetalShaderManager {
public:
	static MetalShaderManager& Instance();

	MetalShaderManager();
	~MetalShaderManager();

	KYTY_CLASS_NO_COPY(MetalShaderManager);

	// `abi` (optional): KYTY_SPVC_ABI layout from ComputeSpvcAbiLayout; when set and the flag is on,
	// every descriptor gets an explicit SPIRV-Cross argument-buffer id from the layout.
	MetalShaderCompileResult CompileSpirvToFunction(
	    std::span<const uint32_t> spirv,
	    const char* entry_point,
	    uint32_t stage,
	    uint64_t shader_hash,
	    const SpvcAbiLayout* abi = nullptr);

	// Compiles MSL produced directly by the RDNA->MSL backend (no SPIR-V).
	// shader_hash is the specialization key from NativeMslFunctionKey, not the raw guest hash.
	MetalShaderCompileResult CompileMslToFunction(
	    const std::string& msl_source,
	    const char* entry_point,
	    uint32_t stage,
	    uint64_t shader_hash);

#ifdef __OBJC__
	[[nodiscard]] id<MTLFunction> GetFunction(uint64_t hash);
    [[nodiscard]] id<MTLFunction> LoadNativePrewarmFunction(uint64_t hash,bool library_only=false);
    // Optional, already-proven LS/HS pair. Missing or incompatible
    // libraries leave the original two required stages unchanged.
    [[nodiscard]] id<MTLComputePipelineState> LoadFusedPatchPipeline(uint64_t ls_hash,uint64_t hs_hash,uint64_t ls_guest,uint64_t hs_guest,uint32_t input_cp,bool readback,ShaderProgramMissHook miss_hook={});
#else
	[[nodiscard]] id GetFunction(uint64_t hash);
#endif

	void ClearCache();

private:
	bool WaitOrBeginCompile(uint64_t hash);
	void EndCompile(uint64_t hash);

	mutable std::shared_mutex    m_cache_mutex;
	std::mutex                   m_inflight_mutex;
	std::condition_variable      m_inflight_cv;
	std::unordered_set<uint64_t> m_inflight_hashes;

#ifdef __OBJC__
	std::unordered_map<uint64_t, id<MTLFunction>> m_function_cache;
    std::unordered_map<uint64_t,std::string> m_prewarmed_input_digest;
    // Only final content-addressed safe native main0 functions. Guest-facing
    // keys, reflection, bindings and original-source identity stay separate.
    PipelineCompileGate<std::string> m_native_content_gate;
    std::unordered_map<std::string,id<MTLFunction>> m_native_content_cache;
    std::map<std::array<uint64_t,3>,id<MTLComputePipelineState>> m_patch_phase_cache;
    std::map<std::array<uint64_t,3>,uint64_t> m_patch_phase_pending;
    uint64_t m_patch_phase_generation=0;
    size_t m_patch_phase_jobs=0;

#else
	std::unordered_map<uint64_t, id> m_function_cache;
#endif
};

// Collect independent, immutable MSL jobs for one graphics program set.
// The caller must drain this group before using any of its functions.
// Workers never access guest memory, resource snapshots or ProgramCache.
class NativeMslCompileBatch {
public:
    struct Outcome {uint64_t hash;uint32_t stage;std::string error;};
    NativeMslCompileBatch()=default;
    ~NativeMslCompileBatch();
    KYTY_CLASS_NO_COPY(NativeMslCompileBatch);
    void Submit(std::string source,uint32_t stage,uint64_t hash);
    [[nodiscard]] std::vector<Outcome> Finish();
private:
    struct Pending {uint64_t hash;uint32_t stage;std::future<std::string> result;};
    std::vector<Pending> pending;
};

// Shader hashes whose compiled MSL declares the descriptor argument buffer at [[buffer(0)]].
bool ShaderHasArgumentBuffer0(uint64_t hash);

} // namespace Libs::Graphics::Metal

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALSHADER_H_
