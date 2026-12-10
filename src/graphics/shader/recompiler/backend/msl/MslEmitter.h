#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_MSLEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_MSLEMITTER_H_

#include "common/common.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/recompiler/backend/msl/MslStageMetadata.h"

#include <string>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Msl {

inline constexpr uint32_t DeviceLdsBufferIndex = 29;



// Direct RDNA (IR) -> Metal Shading Language translation. Bypasses SPIR-V and
// SPIRV-Cross: the IR already carries typed memory, image and export semantics.
struct EmitResult {
	bool        success = false;
	std::string source;
	// Human-readable list of opcodes/features this emitter does not handle yet.
	std::vector<std::string> unsupported;
	// The kernel runs each wave64 as 32 host lanes that each carry two guest lanes (see Wave64Pair): the dispatch must launch
	// half as many host threads per group, in one dimension.
	bool wave64_pair = false;
	uint32_t device_lds_dwords = 0;
    bool fused_patch_factors=false;
    bool patch_phase_fusable=false;
};

[[nodiscard]] EmitResult EmitProgram(const IR::Program& program,
                                     ShaderStageInputInfo input_info);

// Experimental native quad pipeline ABI. All scratch buffers are distinct
// from guest descriptor buffers and shared by the three stage functions.
// Explicit opt-in: the ordinary renderer must NOT execute these kernels as VS.
struct TessellationLayout {
    uint32_t local_stride=0, control_stride=0;
    uint32_t patch_base=0, patch_bytes=0;
    bool control_readback=false;
    bool replay_dispatch_barriers=false;
    bool subgroup_control_prefix=false;
};
inline constexpr uint32_t TessInvocationBufferIndex=2;
inline constexpr uint32_t TessLocalBufferIndex=3;
inline constexpr uint32_t TessControlBufferIndex=4;
inline constexpr uint32_t TessPatchBufferIndex=5;
inline constexpr uint32_t TessFactorBufferIndex=6;
inline constexpr uint32_t TessCountBufferIndex=7;
inline constexpr uint32_t TessFaultBufferIndex=8;
// Derive patch auxiliary storage from the lowered IR, not game-specific hashes.
[[nodiscard]] bool ReflectTessellationLayout(const IR::Program& program,
    ShaderStageInputInfo input_info,TessellationLayout& layout,std::string& error);
// Check uniform one-time barrier reachability for the two-phase control replay.
[[nodiscard]] bool ValidateTessellationBarrierFlow(const IR::Program& program);
// Prove guest control stores are ordered before every read; permit only a
// separately proved lower-half subgroup prefix in the split replay.
[[nodiscard]] bool ValidateReplayDispatchBarriers(const IR::Program& program);
// Prove real ballot/write-lane sites fit one host SIMD32 and precede replay exits.
[[nodiscard]] bool ValidatePatchSubgroupPrefix(const IR::Program& program);
[[nodiscard]] EmitResult EmitTessellationProgram(const IR::Program& program,
    ShaderStageInputInfo input_info,const TessellationLayout& layout);

// A wave64 compute program on a 32-lane host, with whole waves in each workgroup, is lowered "pair-packed" (the SPIR-V backend's
// lane_count == 2): host thread t of simdgroup s stands for guest lanes 64*s + t and 64*s + 32 + t of a wave, so wave-wide operations
// (ballot, readlane 63, the DPP scans) see all 64 lanes. On by default; KYTY_MSL_WAVE64=0 turns it off (see MslEmitter.cpp); KYTY_MSL_WAVE64_RANGE=<lo>,<hi> keeps it for the shaders whose hash byte ((hash >> 4) & 255) is in [lo,hi), for bisecting. The renderer asks the same question to size
// the workgroup of the dispatch.
[[nodiscard]] bool Wave64Pair(ShaderType stage, uint32_t wave_size, ShaderStageInputInfo input_info, uint64_t shader_hash = 0);

// What EmitProgram decided for a shader hash (and the guest workgroup size it assumed): the kernel Metal runs is the one compiled, whatever a
// later dispatch of the same hash looks like. False when the hash was never emitted.
[[nodiscard]] bool Wave64PairCompiled(uint64_t shader_hash, bool* pair, uint32_t* threads);

} // namespace Libs::Graphics::ShaderRecompiler::Msl

#endif // EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_MSLEMITTER_H_
