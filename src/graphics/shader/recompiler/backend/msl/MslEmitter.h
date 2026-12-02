#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_MSLEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_MSLEMITTER_H_

#include "common/common.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"

#include <string>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Msl {

inline constexpr uint32_t DeviceLdsBufferIndex = 29;
// Stage metadata at buffer 25 starts with 64 buffer lengths and draw controls.
inline constexpr uint32_t SamplerCompareBase = 64;
inline constexpr uint32_t SamplerCount = 32;
inline constexpr uint32_t StageMetadataWords = SamplerCompareBase + SamplerCount;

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
};

[[nodiscard]] EmitResult EmitProgram(const IR::Program& program,
                                     ShaderStageInputInfo input_info);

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
