// Direct RDNA (native IR) -> MSL emitter.
//
// This backend deliberately does not go through SPIR-V/SPIRV-Cross. The IR already
// distinguishes typed memory, image, export and resource operations, so the MSL is
// emitted from the same semantic layer that the SPIR-V backend uses.
//
// Layout of the argument buffer follows IR::NativeBinding exactly; the renderer fills
// one 64-bit slot per resource id (see BindMetalShaderResources).

#include "graphics/shader/recompiler/backend/msl/MslEmitter.h"
#include "graphics/shader/recompiler/backend/msl/MslStructuredLocals.h"

#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/nativeTessellationShape.h"
#include "graphics/shader/nativeTessellationFactorMsl.h"
#include <unordered_set>
#include "graphics/shader/recompiler/frontend/decode/ImageOps.h"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"
#include "graphics/shader/recompiler/ir/passes/MetalDeviceCoherence.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <atomic>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static bool LdsSyncEnabled() {
	static const bool s_on = std::getenv("KYTY_LDS_SYNC") != nullptr;
	return s_on;
}

// KYTY_MSL_GDS=1: DS instructions with the GDS bit use the device GDS buffer (ab.gds, 64 KiB, bound for compute) instead of the
// workgroup LDS array. Without it they keep the old (wrong) LDS lowering and ds_append/ds_consume on GDS stay unsupported.
static bool MslGdsEnabled() {
	static const bool s_on = [] {
		const char* value = std::getenv("KYTY_MSL_GDS");
		return value != nullptr && value[0] == '1';
	}();
	return s_on;
}

// Dwords of the Metal GDS buffer (GdsBuffer() in metalRenderer.mm is 64 KiB).
static constexpr uint32_t kMslGdsDwords = 16384u;

namespace Libs::Graphics::ShaderRecompiler::Msl {
namespace {

using IR::Inst;
using IR::Value;
using IR::ValueOpcode;

std::string U32Literal(uint32_t value) {
	char buffer[32];
	std::snprintf(buffer, sizeof(buffer), "0x%08xu", value);
	return buffer;
}

// Runaway-loop guard (KYTY_LOOP_CAP=<n> overrides): structured code returns once one entry into a loop has run this many
// iterations. The old guard, one counter per invocation that grew on every block, cut legitimate loops short: the BRDF LUT pass
// (PS 0xf77586..., 4096 samples of a ~12-step radical inverse, ~57k steps in all) returned with an empty output and every lit
// surface read a zero LUT, and the forward light loops (one bit per light, ~17k lines per light) returned after a few lights. One
// counter per invocation cannot fit both: 65536 kept the LUT but let the light shaders run past the GPU timeout. The SPIR-V path
// has no guard by default.
uint32_t MslLoopCap() {
	static const uint32_t cap = [] {
		const char* val = std::getenv("KYTY_LOOP_CAP");
		return val != nullptr ? static_cast<uint32_t>(std::strtoul(val, nullptr, 0)) : 8192u;
	}();
	return cap;
}

// The switch(pc) dispatcher counts block transitions, not loop iterations: a few blocks per iteration.
uint32_t MslDispatcherCap() {
	const uint64_t cap = static_cast<uint64_t>(MslLoopCap()) * 16u;
	return static_cast<uint32_t>(std::min<uint64_t>(cap, 0xffffffffu));
}

std::string F32Literal(uint32_t bits) {
	char buffer[48];
	std::snprintf(buffer, sizeof(buffer), "as_type<float>(0x%08xu)", bits);
	return buffer;
}

const char* MslType(IR::Type type) {
	switch (type) {
		case IR::Type::U1: return "bool";
		case IR::Type::U8:
		case IR::Type::U16:
		case IR::Type::U32: return "uint";
		case IR::Type::F16: return "half";
		case IR::Type::F32: return "float";
		case IR::Type::U64: return "ulong";
		case IR::Type::F64: return "ulong"; // Metal has no native double type.
		case IR::Type::U32x2: return "uint2";
		case IR::Type::U32x3: return "uint3";
		case IR::Type::U32x4: return "uint4";
		case IR::Type::F32x2: return "float2";
		default: return nullptr;
	}
}

bool IsResourceType(IR::Type type) {
	switch (type) {
		case IR::Type::SrtResource:
		case IR::Type::BufferResource:
		case IR::Type::AddressResource:
		case IR::Type::ImageResource:
		case IR::Type::SamplerResource:
		case IR::Type::ImageAddress: return true;
		default: return false;
	}
}

// Flat argument-buffer id space used by the direct MSL backend. Slot numbers are
// resource indexes (not descriptor positions), so the renderer can fill them
// directly from its per-resource arrays. See BindMetalShaderResources.
constexpr uint32_t kMslBufferBase  = 0u;    // buffers[64]
constexpr uint32_t kMslImageBase   = 64u;   // image_<resource>[64]
constexpr uint32_t kMslSamplerBase = 128u;  // samplers[32]
constexpr uint32_t kMslSrtBinding  = 160u;
constexpr uint32_t kMslGdsBinding  = 161u;
constexpr uint32_t kMslBdaBinding  = 162u;
constexpr uint32_t kMslFaultBinding = 163u;
constexpr uint32_t kMslShaderDataBinding = 164u;

struct IoField {
	std::string name;
	std::string type;
	std::string attribute;
};

struct Emitter {
	const IR::Program& program;
	ShaderStageInputInfo input_info;
    const TessellationLayout* tess_layout=nullptr;
    bool IsTessLocal() const { return tess_layout && program.stage==ShaderType::Local; }
    bool IsTessControl() const { return tess_layout && program.stage==ShaderType::TessellationControl; }
    std::string TessLoopFaultStatement() const {
        if(!IsTessLocal() && !IsTessControl())return {};
        return "atomic_fetch_or_explicit(tess_fault+tess_patch, "+
            U32Literal(IsTessLocal()?NativeTessellationLocalLoopFault:NativeTessellationControlLoopFault)+
            ", memory_order_relaxed); ";
    }
    bool IsTessEval() const { return tess_layout && program.stage==ShaderType::TessellationEvaluation; }
    bool PatchControlReadback() const {return IsTessControl() && tess_layout->control_readback;}
    uint32_t FixedClipMask() const {
        return (program.stage == ShaderType::Vertex || IsTessEval()) && input_info.vertex
            ? input_info.vertex->metal_fixed_clip_mask : 0u;
    }
    bool RemapClipZ() const {
        return (program.stage == ShaderType::Vertex || IsTessEval()) && input_info.vertex &&
            input_info.vertex->clip_space.remap_z && !position_field.empty();
    }
    std::string FinishPosition(std::string value) const {
        // Guest fixed clip planes operate on the original homogeneous position.
        if (FixedClipMask()) value = "kyty_fixed_clip(" + value + ", sizes)";
        if (RemapClipZ()) value = "kyty_remap_clip_z(" + value + ")";
        return value;
    }
    std::string ReturnSuffix() const {
        if (!HasOutInterface()) return "";
        // VS wrapper applies the transform only after RECTLIST reconstruction.
        if (IsTessEval() || (program.stage==ShaderType::Vertex && HasInInterface()))
            return " " + FinishPosition("out");
        return " out";
    }
    bool early_z_=false;
    bool CanUseEarlyFragmentTests() const {
        const char* mode=std::getenv("KYTY_MSL_EARLY_Z");
        if(!mode || (std::string_view(mode)!="all" && std::string_view(mode)!="large"))return false;
        if(program.stage!=ShaderType::Pixel || !input_info.pixel)return false;
        const auto& ps=*input_info.pixel;
        if(!ps.ps_early_z || ps.ps_pixel_kill_enable || ps.ps_depth_export_enable ||
           ps.ps_sample_mask_export_enable || ps.ps_sample_shading || ps.ps_execute_on_noop)return false;
        for(const auto& output:program.info.outputs)
            if(output.kind==IR::StageOutputKind::Depth || output.kind==IR::StageOutputKind::SampleMask)return false;
        size_t count=0;
        for(const auto* block:program.blocks)for(const auto& inst:*block) {
            ++count;
            if(inst.GetOpcode()==IR::ValueOpcode::SetAttribute) {
                const auto& exp=program.export_info.at(inst.Flags<IR::ExportFlags>().index);
                if(exp.kind==IR::ExportTargetKind::MrtZ)return false;
                if(exp.vm) {
                    auto pred=inst.Arg(1).Resolve();
                    if(!pred.IsImmediate() || pred.GetType()!=IR::Type::U1 || !pred.U1())return false;
                }
            } else if(IR::HasSideEffects(inst.GetOpcode())) {
                // Reference nodes keep values alive in the IR; EmitInst
                // emits no Metal operation for either node. They are NOT
                // externally observable fragment side effects. Keep all
                // actual memory/atomic/barrier/output checks intact.
                const auto op=inst.GetOpcode();
                const char* pure=std::getenv("KYTY_MSL_EARLY_Z_PURE_IR");
                if(!pure || pure[0]!='1' ||
                   (op!=IR::ValueOpcode::Reference && op!=IR::ValueOpcode::ReferenceU32))
                    return false;
            }
        }
        return std::string_view(mode)=="all" || count>=1024;
    }
	std::vector<std::string> unsupported;

	std::ostringstream body;
	std::unordered_map<const Inst*, std::string> names;
	uint32_t next_name = 0;
	uint32_t next_phi_edge = 0;
	uint32_t next_loop = 0; // structured loops emitted so far: each gets its own runaway guard counter

	// Wave64 pair lowering (see Wave64Pair in MslEmitter.h): every instruction is emitted once per emulated half of the wave, with
	// the results of half 1 named "<name>_h"; half_ is the half being emitted.
	bool     pair_ = false;
    bool     device_coherence_ = false;
    bool     vector_raw_reads_=false;
    bool CanVectorRawRead(const Inst& inst) const {
        const auto op=inst.GetOpcode();
        if(op!=ValueOpcode::LoadBufferU32x2 && op!=ValueOpcode::LoadBufferU32x3 && op!=ValueOpcode::LoadBufferU32x4)return false;
        const auto& mem=Mem(inst);
        if(mem.kind!=IR::ResourceKind::Buffer || mem.formatted || mem.typed || mem.resource>=program.info.buffers.size())return false;
        const auto& r=program.info.buffers[mem.resource];
        return !r.written && !r.atomic && r.image_alias==IR::BufferResource::NoImageAlias && BufferAddressable(mem.resource);
    }
	bool     nan_trace_ = false; // KYTY_MSL_NAN_TRACE=<pixel shader hash>[,<hash>...]: remember the first float result that is NaN
	uint32_t half_ = 0;

	// Stage interface: one struct per direction, plus lookup tables used by
	// GetAttribute/SetAttribute/GetBuiltin.
	std::vector<IoField> out_fields;
	std::vector<IoField> in_fields;
	std::unordered_map<uint32_t, std::string> out_param_field;
	std::unordered_map<uint32_t, std::string> in_param_field;
    NativePixelParameterPlan pixel_plan{};
    std::array<uint8_t,32> vertex_aliases{};
	std::unordered_map<uint32_t, std::string> mrt_field;
	// 1 = uint4 attachment, 2 = int4 attachment, 0 = float4.
	std::unordered_map<uint32_t, uint32_t> mrt_integer;
	std::string position_field;
	uint32_t    clip_distance_count = 0;
	std::string depth_field;
	std::string frag_coord_field;
	std::string front_facing_field;
	std::string bary_field;
	std::string prim_id_field;
	uint32_t pixel_location_count = 0;

	explicit Emitter(const IR::Program& program_, ShaderStageInputInfo input_info_)
	    : program(program_), input_info(std::move(input_info_)) {}

	[[nodiscard]] bool HasOutInterface() const {
		return !out_fields.empty();
	}
	[[nodiscard]] bool HasInInterface() const {
		return !in_fields.empty();
	}

	static std::string LocationField(uint32_t location) {
		return "param" + std::to_string(location);
	}

	void BuildInterface() {
		const bool vertex = program.stage == ShaderType::Vertex || IsTessEval();
		const bool pixel  = program.stage == ShaderType::Pixel;

        if (vertex) {
            if(input_info.vertex) {
                vertex_aliases=input_info.vertex->metal_parameter_aliases;
                // Only copy existing real exports. If the hardware did not
                // supply an export and no default was requested, retain a
                // genuine missing interface so the pipeline reports it.
                for(uint32_t i=0;i<32;++i)if(vertex_aliases[i] &&
                    !std::ranges::any_of(program.info.outputs,[&](const auto& o){
                        return o.kind==IR::StageOutputKind::Parameter && o.index==uint32_t(vertex_aliases[i]-1u);
                    }))vertex_aliases[i]=0;
            }
			for (const auto& output: program.info.outputs) {
				switch (output.kind) {
					case IR::StageOutputKind::Position:
						if (output.index == 0 && position_field.empty()) {
							position_field = "position";
							out_fields.push_back({position_field, "float4", "[[position]]"});
						}
						break;
                    case IR::StageOutputKind::Parameter:
                        if(output.index<32u && vertex_aliases[output.index])break;
						out_param_field[output.index] = LocationField(output.index);
						out_fields.push_back(
						    {LocationField(output.index), "float4",
						     "[[user(locn" + std::to_string(output.index) + ")]]"});
						break;
					case IR::StageOutputKind::ClipDistance:
						// User clip planes from the auxiliary position exports (PA_CL_VS_OUT_CNTL.CLIP_DIST_ENA), as gl_ClipDistance in
						// the SPIR-V backend. KYTY_MSL_NO_CLIP_DIST=1 drops them again.
						if (std::getenv("KYTY_MSL_NO_CLIP_DIST") == nullptr) clip_distance_count = std::max(clip_distance_count, output.index + 1u);
						break;
					case IR::StageOutputKind::PointSize:
					case IR::StageOutputKind::CullDistance:
					case IR::StageOutputKind::Layer:
					case IR::StageOutputKind::ViewportIndex:
						// Accepted and dropped: no cull planes, layered rendering or point size yet.
						// Writes to these outputs are ignored (see EmitSetAttribute).
						break;
					default:
						unsupported.push_back("vertex output kind " +
						                      std::to_string(static_cast<uint32_t>(output.kind)));
						break;
				}
			}
            if (FixedClipMask() != 0) {
                if ((FixedClipMask() & ~0x3fu) != 0)
                    unsupported.push_back("fixed user clip plane enable mask");
                if (clip_distance_count != 0 ||
                    (input_info.vertex->pa_cl_vs_out_cntl & 0xffffu) != 0)
                    unsupported.push_back("combined fixed and shader clip/cull distances");
                if (position_field.empty()) unsupported.push_back("fixed user clip planes without position export");
                clip_distance_count = std::popcount(FixedClipMask() & 0x3fu);
            }
            for(uint32_t i=0;i<32;++i)if(vertex_aliases[i])
                out_fields.push_back({LocationField(i),"float4","[[user(locn"+std::to_string(i)+")]]"});
			if (clip_distance_count != 0u) {
				out_fields.push_back({"clip_dist", "float", "[[clip_distance]] [" + std::to_string(clip_distance_count) + "]"});
				static std::atomic<uint32_t> s_clip_shaders {0};
				std::fprintf(stderr, "[MSL-clip] vertex shader #%u writes %u clip distance(s) (PA_CL_VS_OUT_CNTL=0x%08x)\n", s_clip_shaders.fetch_add(1) + 1u,
				             clip_distance_count, input_info.vertex != nullptr ? input_info.vertex->pa_cl_vs_out_cntl : 0u);
			}
			return;
		}

		if (pixel) {
			// PS inputs go through the guest's SPI_PS_INPUT_CNTL OFFSET (same mapping the SPIR-V
			// path uses): attr N reads the VS export at ShaderPixelParameterLocation(N).
            std::vector<uint32_t> active_params;
            uint32_t force_flat=0;
            for(const auto& input:program.info.inputs)if(input.kind==IR::StageInputKind::Parameter) {
                active_params.push_back(input.location);
                if(input.force_flat && input.location<32u)force_flat|=1u<<input.location;
            }
            if(input_info.pixel)pixel_plan=BuildNativePixelParameterPlan(*input_info.pixel,active_params,force_flat);
            std::unordered_set<uint32_t> emitted_locations;
			for (const auto& input: program.info.inputs) {
				switch (input.kind) {
					case IR::StageInputKind::Parameter: {
                        if(input.location<32u && pixel_plan.defaults[input.location])break;
                        const uint32_t mapped=input_info.pixel && input.location<32u && pixel_plan.locations[input.location]?
                            pixel_plan.locations[input.location]-1u:input.location;
						in_param_field[input.location] = LocationField(mapped);
						if (emitted_locations.insert(mapped).second) {
							const bool flat = input.force_flat || (input_info.pixel != nullptr &&
							    ShaderPixelParameterIsFlat(*input_info.pixel, input.location));
							// Packed integer flags also travel through float parameters. Interpolating them
							// changes their bits (subnormal encodings can become zero), so P0/flat reads
							// must take the provoking vertex's value directly.
							const char* interpolation = flat ? ", flat" :
							    input_info.pixel != nullptr && input_info.pixel->ps_no_perspective
							        ? ", center_no_perspective" : "";
							in_fields.push_back(
							    {LocationField(mapped), "float4",
							     "[[user(locn" + std::to_string(mapped) + ")" + interpolation + "]]"});
						}
						break;
					}
					case IR::StageInputKind::FragCoord:
						frag_coord_field = "frag_coord";
						in_fields.push_back({frag_coord_field, "float4", "[[position]]"});
						break;
					case IR::StageInputKind::FrontFacing:
						front_facing_field = "front_facing";
						in_fields.push_back({front_facing_field, "bool", "[[front_facing]]"});
						break;
					case IR::StageInputKind::PrimitiveId:
						prim_id_field = "prim_id";
						in_fields.push_back({prim_id_field, "uint", "[[primitive_id]]"});
						break;
					case IR::StageInputKind::BaryCoordSmooth:
					case IR::StageInputKind::BaryCoordSmoothCentroid:
					case IR::StageInputKind::BaryCoordNoPerspective:
						if (bary_field.empty()) {
							bary_field = "bary";
							in_fields.push_back({bary_field, "float3", "[[barycentric_coord]]"});
						}
						break;
					case IR::StageInputKind::Layer:
						in_fields.push_back({"layer", "uint", "[[render_target_array_index]]"});
						break;
					case IR::StageInputKind::SampleId:
						in_fields.push_back({"sample_id", "uint", "[[sample_id]]"});
						break;
					default: break;
				}
			}
			for (const auto& output: program.info.outputs) {
				switch (output.kind) {
					case IR::StageOutputKind::Mrt: {
						// Metal requires the fragment output type to match the attachment.
						uint32_t integer = 0;
						if (input_info.pixel != nullptr &&
						    output.index < std::size(input_info.pixel->target_integer)) {
							integer = input_info.pixel->target_integer[output.index];
						}
						mrt_integer[output.index] = integer;
						mrt_field[output.index] = "color" + std::to_string(output.index);
						const char* type = integer == 1 ? "uint4" : integer == 2 ? "int4" : "float4";
						const bool secondary = output.index == 1 && input_info.pixel != nullptr &&
						    (input_info.pixel->dual_source_blending || input_info.pixel->alpha_blend_source_remap);
						out_fields.push_back({mrt_field[output.index], type,
						                      secondary ? "[[color(0), index(1)]]"
						                                : "[[color(" + std::to_string(output.index) + ")]]"});
						break;
					}
					case IR::StageOutputKind::Depth:
						depth_field = "depth";
						out_fields.push_back({depth_field, "float", "[[depth(any)]]"});
						break;
					default: break;
				}
			}
			if (input_info.pixel && input_info.pixel->alpha_blend_source_remap && !mrt_field.contains(1)) {
				mrt_field[1] = "color1";
				out_fields.push_back({"color1", "float4", "[[color(0), index(1)]]"});
			}
			pixel_location_count = static_cast<uint32_t>(in_fields.size());
		}
	}

	bool IsSupported(IR::Type type) const {
		return IsResourceType(type) || MslType(type) != nullptr;
	}

	// Immediates in the IR are typed strictly; arguments such as builtin kinds and
	// attribute indexes are normally U32 but may be narrowed. Never abort the emulator
	// on an unexpected immediate type - report it instead.
	static std::optional<uint32_t> ImmU32(Value value) {
		if (!value.IsImmediate()) {
			return std::nullopt;
		}
		switch (value.GetType()) {
			case IR::Type::U1: return value.U1() ? 1u : 0u;
			case IR::Type::U8: return value.U8();
			case IR::Type::U16: return value.U16();
			case IR::Type::U32: return value.U32();
			case IR::Type::U64: return static_cast<uint32_t>(value.U64());
			default: return std::nullopt;
		}
	}

	std::string Name(const Inst& inst) { return HalfName(inst, half_); }

	std::string HalfName(const Inst& inst, uint32_t half) {
		std::string name;
		auto        it = names.find(&inst);
		if (it != names.end()) {
			name = it->second;
		} else {
			name = "v" + std::to_string(next_name++);
			names.emplace(&inst, name);
		}
		return pair_ && half == 1 ? name + "_h" : name;
	}

	// The expression of a value as seen by one emulated half of the wave.
	std::string ExprHalf(Value value, uint32_t half) {
		const auto saved = half_;
		half_            = half;
		auto text        = Expr(value);
		half_            = saved;
		return text;
	}

	// The guest lane id (0..63 when pair-packed, else the host simdgroup lane) of the half being emitted.
	[[nodiscard]] std::string LaneIdExpr() const { return IsTessControl() ? "liid" : pair_ && half_ == 1 ? "(lane + 32u)" : "lane"; }

	std::string Expr(Value value) {
		if (value.IsEmpty()) {
			return "0u";
		}
		if (value.TryInstruction() == nullptr) {
			const auto type = value.GetType();
			switch (type) {
				case IR::Type::U1: return value.U1() ? "true" : "false";
				case IR::Type::U8: return U32Literal(value.U8());
				case IR::Type::U16: return U32Literal(value.U16());
				case IR::Type::U32: return U32Literal(value.U32());
				case IR::Type::F16:
					return "as_type<half>(ushort(" + U32Literal(value.F16Bits() & 0xffffu) + "))";
				case IR::Type::F32:
					return F32Literal(std::bit_cast<uint32_t>(value.F32Value()));
				case IR::Type::U64: return std::to_string(value.U64()) + "ul";
				default: break;
			}
			if (!IsResourceType(type)) {
				unsupported.push_back("register or composite operand");
			}
			return "0u";
		}
		const auto* inst = value.TryInstruction();
		return Name(*inst);
	}

	void Unsupported(const Inst& inst, const char* detail) {
		if (unsupported.size() < 256) {
			unsupported.push_back(std::string(IR::ValueOpcodeName(inst.GetOpcode())) + " (" + detail + ")");
		}
	}

	static const char* ComponentName(uint32_t component) {
		switch (component & 3u) {
			case 0: return "x";
			case 1: return "y";
			case 2: return "z";
			default: return "w";
		}
	}

	// Resolves a guest buffer resource index to the argument-buffer slot the renderer
	// fills with the Metal GPU address of that guest range.
	std::optional<std::string> BufferPtr(uint32_t resource) const {
		const auto* binding = IR::FindBinding(program.bindings, IR::DescriptorBindingKind::Buffers);
		if (binding == nullptr ||
		    std::find(binding->resources.begin(), binding->resources.end(), resource) ==
		        binding->resources.end()) {
			return std::nullopt;
		}
		return "ab.buffers[" + std::to_string(resource) + "]";
	}

    std::string BufferAtomicType(bool signed_word = false) const {
        return std::string(device_coherence_ ? "coherent(device) " : "") +
               (signed_word ? "device atomic_int*" : "device atomic_uint*");
    }
    std::string BufferWordLoad(const std::string& ptr, const std::string& index) const {
        const auto word = ptr + "[" + index + "]";
        return device_coherence_
            ? "atomic_load_explicit((" + BufferAtomicType() + ")&" + word + ", memory_order_relaxed)"
            : word;
    }
    std::string BufferWordStore(const std::string& ptr, const std::string& index,
                                const std::string& value) const {
        const auto word = ptr + "[" + index + "]";
        return device_coherence_
            ? "atomic_store_explicit((" + BufferAtomicType() + ")&" + word + ", " + value +
              ", memory_order_relaxed)"
            : word + " = " + value;
    }

	// Descriptor formats whose raw dwords are stored/loaded unchanged (32-bit channels, any channel count).
	static bool IsRaw32BitFormat(Prospero::BufferFormat f) {
		using F = Prospero::BufferFormat;
		return f == F::k32UInt || f == F::k32SInt || f == F::k32Float || f == F::k32_32UInt || f == F::k32_32SInt ||
		       f == F::k32_32Float || f == F::k32_32_32UInt || f == F::k32_32_32SInt || f == F::k32_32_32Float ||
		       f == F::k32_32_32_32UInt || f == F::k32_32_32_32SInt || f == F::k32_32_32_32Float;
	}

	[[nodiscard]] bool BufferAddressable(uint32_t resource) const {
		if (resource >= program.info.buffers.size()) {
			return false;
		}
		const uint32_t packed = program.info.buffers[resource].packed_stride;
		const uint32_t stride = packed & 0x3fffu;
		// The RDNA2 stride swizzle (bit 14) is not lowered yet.
		return stride == 0 || (packed & (1u << 14u)) == 0;
	}

	const IR::MemoryInfo& Mem(const Inst& inst) const {
		return program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
	}

	// ---- Image support -------------------------------------------------
	static bool IsImageBinding(IR::DescriptorBindingKind kind) {
		const auto value = static_cast<uint32_t>(kind);
		return value >= IR::FirstImageBinding &&
		       value < static_cast<uint32_t>(IR::DescriptorBindingKind::Samplers);
	}

	struct ImageSlot {
		uint32_t                  id   = 0;
		IR::DescriptorBindingKind kind = IR::DescriptorBindingKind::Buffers;
	};

	// Assigns one unique argument-buffer id per image resource. The IR may contain
	// several descriptor entries for the same binding kind, so a per-kind cursor is
	// kept instead of using the position inside a single entry.
	std::unordered_map<uint32_t, ImageSlot> image_slots_;

	void BuildImageSlots() {
		image_slots_.clear();
		for (const auto& binding: program.bindings.descriptors) {
			if (!IsImageBinding(binding.kind)) {
				continue;
			}
			for (const uint32_t resource: binding.resources) {
				image_slots_.emplace(resource,
				                     ImageSlot {kMslImageBase + resource, binding.kind});
			}
		}
	}

	std::optional<ImageSlot> ImageSlotOf(uint32_t resource) const {
		const auto it = image_slots_.find(resource);
		if (it == image_slots_.end()) {
			return std::nullopt;
		}
		return it->second;
	}

	std::optional<uint32_t> SamplerSlotOf(uint32_t resource) const {
		const auto* binding = IR::FindBinding(program.bindings, IR::DescriptorBindingKind::Samplers);
		if (binding == nullptr ||
		    std::find(binding->resources.begin(), binding->resources.end(), resource) ==
		        binding->resources.end()) {
			return std::nullopt;
		}
		return resource;
	}

	bool ImageSupported(const IR::ImageResource& image) const {
		return !image.r128 && image.conversion_format == Prospero::BufferFormat::kInvalid &&
		       !image.atomic;
	}

	static const char* ImageScalar(const IR::ImageResource& image) {
		switch (image.numeric_class) {
			case Prospero::TextureNumericClass::Uint: return "uint";
			case Prospero::TextureNumericClass::Sint: return "int";
			default: return "float";
		}
	}

	static std::string TextureType(const IR::ImageResource& image, bool storage) {
		const char* scalar = ImageScalar(image);
		std::string base;
		switch (image.dimension) {
			case Decoder::ImageDimension::Dim1D: base = "texture1d"; break;
			case Decoder::ImageDimension::Dim1DArray: base = "texture1d_array"; break;
			// Cube images are sampled face by face (the RDNA address already carries face + in-face coordinates), so the host binds
			// them as 6-slice 2D arrays.
			case Decoder::ImageDimension::Dim2D: base = image.cube ? "texture2d_array" : "texture2d"; break;
			case Decoder::ImageDimension::Dim3D: base = "texture3d"; break;
			case Decoder::ImageDimension::Dim2DArray:
				base = "texture2d_array";
				break;
			case Decoder::ImageDimension::Dim2DMsaa: base = "texture2d_ms"; break;
			case Decoder::ImageDimension::Dim2DMsaaArray: base = "texture2d_ms_array"; break;
			default: base = "texture2d"; break;
		}
		return base + "<" + scalar + (storage ? ", access::read_write" : "") + ">";
	}

	struct DimInfo {
		uint32_t spatial    = 2;
		uint32_t components = 2;
		bool     msaa       = false;
	};

	static DimInfo DimensionInfo(Decoder::ImageDimension dimension) {
		switch (dimension) {
			case Decoder::ImageDimension::Dim1D: return {1, 1, false};
			case Decoder::ImageDimension::Dim1DArray: return {1, 2, false};
			case Decoder::ImageDimension::Dim2D: return {2, 2, false};
			case Decoder::ImageDimension::Dim3D: return {3, 3, false};
			case Decoder::ImageDimension::Dim2DArray: return {2, 3, false};
			case Decoder::ImageDimension::Dim2DMsaa: return {2, 2, true};
			case Decoder::ImageDimension::Dim2DMsaaArray: return {2, 3, true};
			default: return {2, 2, false};
		}
	}

	struct SampleLayout {
		int offset = -1;
		int bias   = -1;
		int dref   = -1;
		int grad_x = -1;
		int grad_y = -1;
		int coord  = 0;
		int lod    = -1;
	};

	static SampleLayout LayoutOf(const IR::MemoryInfo& mem) {
		const auto info = DimensionInfo(mem.image_dimension);
		SampleLayout layout;
		int cursor = 0;
		const auto has = [&](uint32_t flag) { return (mem.image_sample_flags & flag) != 0u; };
		if (has(Decoder::ImageSampleFlagOffset)) layout.offset = cursor++;
		if (has(Decoder::ImageSampleFlagBias)) layout.bias = cursor++;
		if (has(Decoder::ImageSampleFlagCompare)) layout.dref = cursor++;
		if (has(Decoder::ImageSampleFlagDerivative)) {
			layout.grad_x = cursor;
			cursor += static_cast<int>(info.spatial);
			layout.grad_y = cursor;
			cursor += static_cast<int>(info.spatial);
		}
		layout.coord = cursor;
		cursor += static_cast<int>(info.components);
		if (has(Decoder::ImageSampleFlagLod)) layout.lod = cursor++;
		return layout;
	}

	std::string AddressU32(const Inst& address, const IR::MemoryInfo& mem, uint32_t component) {
		const auto layout = Decoder::ImageAddressComponentLayout(mem.image_sample_flags, component);
		const uint32_t packed = layout.bit_offset / 32u;
		if (packed >= address.NumArgs()) {
			return "0u";
		}
		std::string value = Expr(address.Arg(packed));
		if (layout.bit_width == 16u) {
			if ((layout.bit_offset & 31u) != 0u) {
				value = "(" + value + " >> 16)";
			}
			value = "(" + value + " & 0xffffu)";
		}
		return value;
	}

	// Metal applies a texel offset at the sampled mip, after LOD selection.
	std::string SampleOffset(const Inst& address, const IR::MemoryInfo& mem,
	                         const SampleLayout& layout, uint32_t spatial) {
		if (layout.offset < 0) return {};
		const auto packed = AddressU32(address, mem, static_cast<uint32_t>(layout.offset));
		const char* channels = spatial == 1 ? ".x" : spatial == 2 ? ".xy" : "";
		return ", kyty_texel_offset(" + packed + ")" + channels;
	}

	std::string AddressF32(const Inst& address, const IR::MemoryInfo& mem, uint32_t component) {
		const auto layout = Decoder::ImageAddressComponentLayout(mem.image_sample_flags, component);
		const std::string raw = AddressU32(address, mem, component);
		if (layout.bit_width == 16u) {
			return "float(as_type<half>((ushort)(" + raw + ")))";
		}
		return "as_type<float>(" + raw + ")";
	}

	std::string SampleArrayIndex(const Inst& address, const IR::MemoryInfo& mem,
	                             uint32_t component, const std::string& texture) {
		// Sample/gather addresses carry a floating-point layer, unlike image load/store.
		// Metal takes an integer slice: round to nearest even, then clamp before conversion.
		return "uint(clamp(rint(" + AddressF32(address, mem, component) + "), 0.0f, float(" +
		       texture + ".get_array_size() - 1u)))";
	}

	std::string CoordF32(const Inst& address, const IR::MemoryInfo& mem, uint32_t first,
	                     uint32_t components, bool cube) {
		std::string x = AddressF32(address, mem, first);
		if (components <= 1u) {
			return "float(" + x + ")";
		}
		std::string y = mem.image_address_components > first + 1u
		                    ? AddressF32(address, mem, first + 1u) : "0.0f";
		if (cube) {
			x = "(" + x + " - 1.0f)";
			y = "(" + y + " - 1.0f)";
		}
		if (components == 2u) {
			return "float2(" + x + ", " + y + ")";
		}
		std::string z = mem.image_address_components > first + 2u
		                    ? AddressF32(address, mem, first + 2u) : "0.0f";
		if (cube) {
			// Guest packs cube layers with padding every 8; the host uses a dense index.
			const std::string guest = "uint(" + z + ")";
			z = "float(" + guest + " - ((" + guest + " >> 3) << 1))";
		}
		return "float3(" + x + ", " + y + ", " + z + ")";
	}

	std::string CoordU32(const Inst& address, const IR::MemoryInfo& mem, uint32_t components) {
		std::string x = AddressU32(address, mem, 0);
		if (components <= 1u) {
			return "uint(" + x + ")";
		}
		std::string y = mem.image_address_components > 1u ? AddressU32(address, mem, 1) : "0u";
		if (components == 2u) {
			return "uint2(" + x + ", " + y + ")";
		}
		std::string z = mem.image_address_components > 2u ? AddressU32(address, mem, 2) : "0u";
		return "uint3(" + x + ", " + y + ", " + z + ")";
	}

	static bool ImageIsFloatClass(const IR::ImageResource& image) {
		return image.numeric_class != Prospero::TextureNumericClass::Uint &&
		       image.numeric_class != Prospero::TextureNumericClass::Sint;
	}

	// D16 image data is packed two 16-bit components per dword (the IR contract; the SPIR-V backend packs and
	// unpacks the same way): loads return packed words, stores receive them.
	std::string TexelBits(const IR::ImageResource& image, const std::string& expr,
	                      const IR::MemoryInfo* mem = nullptr) {
		std::string bits;
		switch (image.numeric_class) {
			case Prospero::TextureNumericClass::Uint: bits = expr; break;
			default: bits = "as_type<uint4>(" + expr + ")"; break;
		}
		if (mem != nullptr && mem->data_bits == 16u) {
			return "kyty_d16_pack(" + bits + ", " + std::to_string(mem->dmask != 0u ? mem->dmask : 1u) + "u, " +
			       (ImageIsFloatClass(image) ? "true" : "false") + ")";
		}
		return bits;
	}

	std::string TexelValue(const IR::ImageResource& image, const std::string& logical,
	                       uint32_t mask) {
		// Metal writes the physical RGBA components. Reverse the descriptor's
		// channel selection so a later sampled view sees the original logical values.
		std::string bits = "uint4(";
		for (uint32_t physical = 0; physical < 4u; ++physical) {
			if (physical != 0) bits += ", ";
			const uint32_t source = IR::ImageStoreSourceChannel(image.shader_swizzle, physical);
			bits += source < 4u && ((mask >> source) & 1u) != 0 ?
			    logical + "." + std::string(1, "xyzw"[source]) : "0u";
		}
		bits += ")";
		switch (image.numeric_class) {
			case Prospero::TextureNumericClass::Uint: return bits;
			case Prospero::TextureNumericClass::Sint: return "as_type<int4>(" + bits + ")";
			default: return "as_type<float4>(" + bits + ")";
		}
	}

	// GDS access that goes to the device GDS buffer (compute only, where the binding exists). The address is the guest
	// address plus the static offset, without the M0 base, as in the SPIR-V path (only ds_append/consume use M0).
	bool GdsMem(const IR::MemoryInfo& mem) const {
		return mem.kind == IR::ResourceKind::Gds && program.stage == ShaderType::Compute && MslGdsEnabled();
	}

	// Byte address of an LDS access: the guest address plus the static offset.
	std::string LdsByte(const Inst& inst, const IR::MemoryInfo& mem) {
		std::string expr = Expr(inst.Arg(0));
		if (mem.offset != 0) {
			expr = "(" + expr + " + " + U32Literal(mem.offset) + ")";
		}
		return expr;
	}

	// New LDS dword for a read-modify-write atomic given the old value and operand. Inc/Dec follow the SPIR-V
	// AtomicIncrement/AtomicDecrement wrap rules (operand is the limit).
	static std::string SharedAtomicNew(IR::ValueOpcode op, const std::string& old, const std::string& v) {
		switch (op) {
			case IR::ValueOpcode::SharedAtomicSwap32: return v;
			case IR::ValueOpcode::SharedAtomicIAdd32: return "(" + old + " + " + v + ")";
			case IR::ValueOpcode::SharedAtomicISub32: return "(" + old + " - " + v + ")";
			case IR::ValueOpcode::SharedAtomicAnd32: return "(" + old + " & " + v + ")";
			case IR::ValueOpcode::SharedAtomicOr32: return "(" + old + " | " + v + ")";
			case IR::ValueOpcode::SharedAtomicXor32: return "(" + old + " ^ " + v + ")";
			case IR::ValueOpcode::SharedAtomicUMin32: return "min(" + old + ", " + v + ")";
			case IR::ValueOpcode::SharedAtomicUMax32: return "max(" + old + ", " + v + ")";
			case IR::ValueOpcode::SharedAtomicSMin32: return "as_type<uint>(min((int)" + old + ", (int)" + v + "))";
			case IR::ValueOpcode::SharedAtomicSMax32: return "as_type<uint>(max((int)" + old + ", (int)" + v + "))";
			case IR::ValueOpcode::SharedAtomicInc32: return "(" + old + " >= " + v + " ? 0u : " + old + " + 1u)";
			case IR::ValueOpcode::SharedAtomicDec32:
				return "((" + old + " == 0u || " + old + " > " + v + ") ? " + v + " : " + old + " - 1u)";
			default: return old;
		}
	}

	// Byte address of an unformatted storage-buffer access. Mirrors
	// CalculateBufferAddress: index*stride + offset + immediate + soffset.
	std::string BufferByte(const Inst& inst, const IR::MemoryInfo& mem, uint32_t packed,
	                       uint32_t extra = 0) {
		const uint32_t stride = packed & 0x3fffu;
		std::string index = Expr(inst.Arg(1));
		if ((packed & (1u << 20u)) != 0u && program.stage != ShaderType::Vertex) {
			index = "(" + index + " + (" + LaneIdExpr() + " & 63u))";
		}
        if (stride != 0 && (packed & (1u << 14u)) != 0) {
            const uint32_t shift = ((packed >> 16u) & 3u) + 3u;
            const uint32_t indices = 1u << shift;
            const std::string offset = "(" + Expr(inst.Arg(2)) + " + " + U32Literal(mem.offset + extra) + ")";
            return "(((((" + index + " >> " + U32Literal(shift) + ") * " + U32Literal(stride) +
                ") + (" + offset + " & ~3u)) * " + U32Literal(indices) + ") + ((" + index +
                " & " + U32Literal(indices-1) + ") << 2u) + (" + offset + " & 3u) + " + Expr(inst.Arg(3)) + ")";
        }
		std::string expr;
		if (stride != 0) {
			expr = "(" + index + " * " + U32Literal(stride) + ") + ";
		}
		expr += Expr(inst.Arg(2));
		if ((mem.offset + extra) != 0) {
			expr += " + " + U32Literal(mem.offset + extra);
		}
		expr += " + " + Expr(inst.Arg(3));
		return "(" + expr + ")";
	}

	std::string BufferDword(const Inst& inst, const IR::MemoryInfo& mem, uint32_t packed) {
		return "(" + BufferByte(inst, mem, packed) + " >> 2)";
	}

	static std::string SignExtendBits(const std::string& raw, uint32_t bits) {
		if (bits == 0u || bits >= 32u) {
			return raw;
		}
		const std::string shift = std::to_string(32u - bits) + "u";
		return "as_type<uint>((int)(" + raw + " << " + shift + ") >> " + shift + ")";
	}

	std::string NormalizeFormatComponent(const Format::BufferFormatInfo& info, uint32_t component,
	                                     const std::string& raw) {
		const uint32_t bits = info.component_bits[component];
		switch (info.type) {
			case Format::ComponentType::Uint:
			case Format::ComponentType::Sint: return raw;
			case Format::ComponentType::Uscaled:
				return "as_type<uint>(float(" + raw + "))";
			case Format::ComponentType::Sscaled:
				return "as_type<uint>(float(int(" + SignExtendBits(raw, bits) + ")))";
			case Format::ComponentType::Unorm: {
				const float max_value = static_cast<float>((1u << bits) - 1u);
				return "as_type<uint>(float(" + raw + ") / " + std::to_string(max_value) + "f)";
			}
			case Format::ComponentType::Snorm: {
				const float max_value = static_cast<float>((1u << (bits - 1u)) - 1u);
				return "as_type<uint>(max(float(int(" + SignExtendBits(raw, bits) + ")) / " +
				       std::to_string(max_value) + "f, -1.0f))";
			}
			case Format::ComponentType::Float:
				if (bits == 16u) {
					return "as_type<uint>(float(as_type<half>(ushort(" + raw + "))))";
				}
				return raw;
			default: return raw;
		}
	}

	// One formatted buffer component as U32 bits, following the SPIR-V backend's
	// FormattedLoad: descriptor swizzle selects the source channel, then the raw
	// subword is extracted and normalized.
	std::string FormattedComponentExpr(const Inst& inst, const IR::MemoryInfo& mem,
	                                   const Format::BufferFormatInfo& info,
	                                   uint32_t output_component, const std::string& ptr,
	                                   uint32_t packed) {
		const auto source = mem.typed
		                        ? (output_component < info.component_count
		                               ? Format::FormattedSource {Format::FormattedSourceKind::Memory,
		                                                          output_component}
		                               : Format::FormattedSource {})
		                        : Format::ResolveFormattedSource(
		                              info, GetDstSel(
		                                        program.info.buffers[mem.resource].descriptor_swizzle,
		                                        output_component));
		if (source.kind != Format::FormattedSourceKind::Memory) {
			return U32Literal(Format::FormattedConstantBits(info, source.kind));
		}
		const uint32_t component = source.component;
		const uint32_t bits      = info.component_bits[component];
		const uint32_t extra     = Format::GetFormatComponentByteOffset(info, component);
		const std::string byte   = BufferByte(inst, mem, packed, extra);
		const std::string dword = "(" + byte + " >> 2)";
		std::string raw;
		if (info.packed_bitfield) {
			const uint32_t mask = (1u << bits) - 1u;
			raw = "((" + ptr + "[" + dword + "] >> " +
			      std::to_string(info.component_bit_offset[component]) + "u) & " +
			      U32Literal(mask) + ")";
		} else if (bits == 32u) {
			raw = ptr + "[" + dword + "]";
		} else {
			const uint32_t mask = (1u << bits) - 1u;
			raw = "((" + ptr + "[" + dword + "] >> ((" + byte + " & 3u) * 8u)) & " +
			      U32Literal(mask) + ")";
		}
		const auto limit = "sizes[" + std::to_string(mem.resource) + "]";
		const auto bytes = std::to_string(info.packed_bitfield ? 4u : bits / 8u) + "u";
		return "(" + Expr(inst.Arg(inst.NumArgs() - 1)) + " && " + byte + " <= " + limit + " && " + bytes +
		    " <= " + limit + " - " + byte + " ? " + NormalizeFormatComponent(info, component, raw) + " : 0u)";
	}

	bool EmitFormattedStore(const Inst& inst, const IR::MemoryInfo& mem, const std::string& ptr,
	                        uint32_t packed) {
		const auto format = mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
		                              : program.info.buffers[mem.resource].descriptor_format;
		const auto info = Format::GetFormatInfo(format);
		if (info.type == Format::ComponentType::Unknown || info.component_count == 0 || info.byte_size == 0) return false;
		for (uint32_t c = 0; c < info.component_count; ++c) {
			const auto bits = info.component_bits[c];
			if (bits == 0 || bits > 32 || (info.type == Format::ComponentType::Float && bits != 16 && bits != 32)) return false;
			if (!info.packed_bitfield && bits != 8 && bits != 16 && bits != 32) return false;
		}
		const uint32_t count = inst.GetOpcode() == ValueOpcode::StoreBufferU32 ? 1u
		                       : inst.GetOpcode() == ValueOpcode::StoreBufferU32x2 ? 2u
		                       : inst.GetOpcode() == ValueOpcode::StoreBufferU32x3 ? 3u : 4u;
		const auto value = Expr(inst.Arg(inst.NumArgs() - 2));
		const auto limit = "sizes[" + std::to_string(mem.resource) + "]";
		body << "\t\t{\n\t\t\tconst uint kyty_byte = " << BufferByte(inst, mem, packed) << ";\n"
		     << "\t\t\tif (" << Expr(inst.Arg(inst.NumArgs() - 1)) << " && kyty_byte <= " << limit
		     << " && " << info.byte_size << "u <= " << limit << " - kyty_byte) {\n"
		     << "\t\t\t\tdevice uchar* kyty_dst = ((device uchar*)" << ptr << ") + kyty_byte;\n";
		if (info.packed_bitfield) body << "\t\t\t\tuint kyty_packed = 0u;\n";
		for (uint32_t c = 0; c < info.component_count; ++c) {
			const uint32_t bits = info.component_bits[c];
			const uint32_t mask = bits == 32 ? UINT32_MAX : (1u << bits) - 1u;
			std::string component = c >= count ? "0u" : count == 1 ? value : value + "." + ComponentName(c);
			const auto f = "as_type<float>(" + component + ")";
			if (info.type == Format::ComponentType::Unorm) {
				component = "uint(rint(clamp(" + f + ", 0.0f, 1.0f) * " + std::to_string(mask) + ".0f))";
			} else if (info.type == Format::ComponentType::Snorm) {
				component = "as_type<uint>(int(rint(clamp(" + f + ", -1.0f, 1.0f) * " +
				            std::to_string((1u << (bits - 1u)) - 1u) + ".0f)))";
			} else if (info.type == Format::ComponentType::Float && bits == 16) {
				component = "uint(as_type<ushort>(half(" + f + ")))";
			} else if (info.type == Format::ComponentType::Uscaled) {
				component = "uint(clamp(" + f + ", 0.0f, " + std::to_string(mask) + ".0f))";
			} else if (info.type == Format::ComponentType::Sscaled) {
				component = "as_type<uint>(int(clamp(" + f + ", -" + std::to_string(1u << (bits - 1u)) +
				            ".0f, " + std::to_string((1u << (bits - 1u)) - 1u) + ".0f)))";
			}
			body << "\t\t\t\tconst uint kyty_c" << c << " = (" << component << ") & " << U32Literal(mask) << ";\n";
			if (info.packed_bitfield) {
				body << "\t\t\t\tkyty_packed |= kyty_c" << c << " << " << info.component_bit_offset[c] << "u;\n";
			} else {
				const uint32_t offset = Format::GetFormatComponentByteOffset(info, c);
				for (uint32_t b = 0; b < bits / 8u; ++b) {
					body << "\t\t\t\tkyty_dst[" << offset + b << "] = uchar(kyty_c" << c << " >> " << b * 8u << "u);\n";
				}
			}
		}
		if (info.packed_bitfield) {
			for (uint32_t b = 0; b < info.byte_size; ++b) body << "\t\t\t\tkyty_dst[" << b << "] = uchar(kyty_packed >> " << b * 8u << "u);\n";
		}
		body << "\t\t\t}\n\t\t}\n";
		return true;
	}

	[[nodiscard]] uint32_t LdsDwords() const {
		if (program.stage != ShaderType::Compute) return 2048u;
		const uint32_t declared = input_info.compute ? input_info.compute->lds_size_dwords : 0u;
		// Preserve the guest bounds. Metal validates the complete pipeline's
		// threadgroup allocation against the selected device.
		return declared != 0 ? declared : 8192u;
	}

	[[nodiscard]] bool UsesDeviceLds() const {
		const auto* cs = input_info.compute;
		return program.stage == ShaderType::Compute && cs != nullptr &&
		       cs->metal_threadgroup_limit_dwords != 0 &&
		       LdsDwords() > cs->metal_threadgroup_limit_dwords && UsesLds();
	}

	[[nodiscard]] bool UsesLds() const {
		for (const auto& info: program.memory_info) {
			if (info.kind == IR::ResourceKind::Lds || (info.kind == IR::ResourceKind::Gds && !GdsMem(info))) {
				return true;
			}
		}
		return false;
	}

	std::string GuestAddress(const Inst& inst, const IR::MemoryInfo& mem) {
		const bool scalar = mem.kind == IR::ResourceKind::ScalarAddress;
		const auto low = "(" + Expr(inst.Arg(1)) + (scalar ? " & ~3u)" : ")");
		std::string address;
		if (mem.address_is_full) {
			address = "((ulong(" + Expr(inst.Arg(2)) + ") << 32u) | ulong(" + low + "))";
		} else {
			const auto* handle = inst.Arg(0).Resolve().TryInstruction();
			if (handle == nullptr || handle->GetOpcode() != ValueOpcode::GetAddressResource || handle->NumArgs() != 2) {
				Unsupported(inst, "missing guest address base");
				return "0ul";
			}
			const auto base_low = "(" + Expr(handle->Arg(0)) + (scalar ? " & ~3u)" : ")");
			address = "(((ulong(" + Expr(handle->Arg(1)) + ") << 32u) | ulong(" + base_low + ")) + ulong(" + low + "))";
		}
		const int32_t offset = static_cast<int32_t>(scalar ? mem.offset & ~3u : mem.offset);
		return "(" + address + " + ulong(" + std::to_string(offset) + "l))";
	}

	[[nodiscard]] bool HasDescriptor(IR::DescriptorBindingKind kind) const {
		for (const auto& binding: program.bindings.descriptors) {
			if (binding.kind == kind) {
				return true;
			}
		}
		return false;
	}

	void EmitBuiltin(const Inst& inst) {
		const auto kind_value = ImmU32(inst.Arg(0));
		const auto comp_value = ImmU32(inst.Arg(1));
		if (!kind_value || !comp_value) {
			Unsupported(inst, "non-immediate builtin index");
			EmitAssignment(inst, "0u");
			return;
		}
		const auto kind = static_cast<IR::StageInputKind>(*kind_value);
		const auto comp = *comp_value;
		switch (kind) {
			case IR::StageInputKind::VertexIndex: if(tess_layout && !IsTessLocal()){Unsupported(inst,"vertex index outside LS");return;} EmitAssignment(inst, "vid"); return;
			case IR::StageInputKind::InstanceIndex: if(tess_layout && !IsTessLocal()){Unsupported(inst,"instance index outside LS");return;} EmitAssignment(inst, "iid"); return;
            case IR::StageInputKind::InvocationId:
                EmitAssignment(inst, IsTessControl()?"liid":"0u"); return;
            case IR::StageInputKind::TessCoord:
                if(!IsTessEval() || comp>(input_info.vertex->tess.domain==1?2u:1u)) { Unsupported(inst,"unsupported tessellation coordinate"); return; }
                EmitAssignment(inst,std::string("as_type<uint>(tess_uv.")+ComponentName(comp)+")");return;
			case IR::StageInputKind::PrimitiveId:
                if(tess_layout) { EmitAssignment(inst,"tess_patch");return; }
				if (!prim_id_field.empty()) {
					EmitAssignment(inst, "in." + prim_id_field);
				} else {
					EmitAssignment(inst, "prim_id_arg");
				}
				return;
			case IR::StageInputKind::FragCoord:
				if (!frag_coord_field.empty()) {
					EmitAssignment(inst, std::string("as_type<uint>(in.") + frag_coord_field + "." +
					                        ComponentName(comp) + ")");
				} else {
					unsupported.push_back("frag coord without pixel stage input");
				}
				return;
			case IR::StageInputKind::FrontFacing:
				if (!front_facing_field.empty()) {
					EmitAssignment(inst, "(in." + front_facing_field + " ? 0x3f800000u : 0u)");
				} else {
					unsupported.push_back("front facing without pixel stage input");
				}
				return;
			case IR::StageInputKind::BaryCoordSmooth:
			case IR::StageInputKind::BaryCoordSmoothCentroid:
			case IR::StageInputKind::BaryCoordNoPerspective:
				if (!bary_field.empty()) {
					EmitAssignment(inst, std::string("as_type<uint>(in.") + bary_field + "." +
					                        ComponentName(comp) + ")");
				} else {
					unsupported.push_back("barycentric builtin without interface");
				}
				return;
			case IR::StageInputKind::Layer: EmitAssignment(inst, "in.layer"); return;
			case IR::StageInputKind::SampleId: EmitAssignment(inst, "in.sample_id"); return;
			case IR::StageInputKind::WorkgroupId:
				EmitAssignment(inst, std::string("tgid.") + ComponentName(comp));
				return;
			case IR::StageInputKind::LocalInvocationId:
				EmitAssignment(inst, pair_ ? PairLocalId(comp) : std::string("tid.") + ComponentName(comp));
				return;
			case IR::StageInputKind::LocalInvocationIndex: EmitAssignment(inst, pair_ ? PairLinearId() : "liid"); return;
			case IR::StageInputKind::GlobalInvocationId:
				EmitAssignment(inst, pair_ ? "(tgid." + std::string(ComponentName(comp)) + " * " + std::to_string(WorkgroupSize(comp)) + "u + " +
				                                 PairLocalId(comp) + ")"
				                           : std::string("gid.") + ComponentName(comp));
				return;
			default:
				Unsupported(inst, "builtin kind");
				EmitAssignment(inst, "0u");
				return;
		}
	}

	// Guest workgroup size along an axis, and the guest thread ids of the half being emitted: a pair-packed kernel runs one-dimensional
	// host groups of half the guest threads, so host thread (simdgroup s, lane l) stands for guest threads 64*s + l and 64*s + 32 + l.
	[[nodiscard]] uint32_t WorkgroupSize(uint32_t axis) const {
		const auto* cs = ShaderWorkgroupInput(program.stage, input_info);
		return cs == nullptr ? 1u : std::max(cs->threads_num[axis < 3u ? axis : 2u], 1u);
	}

	[[nodiscard]] std::string PairLinearId() const { return half_ == 0 ? "kyty_gl0" : "kyty_gl1"; }

	[[nodiscard]] std::string PairLocalId(uint32_t component) const {
		const uint32_t axis    = component < 3u ? component : 2u;
		uint32_t       divisor = 1u;
		for (uint32_t i = 0; i < axis; ++i) divisor *= WorkgroupSize(i);
		return "((" + PairLinearId() + " / " + std::to_string(divisor) + "u) % " + std::to_string(WorkgroupSize(axis)) + "u)";
	}

	void EmitGetAttribute(const Inst& inst) {
		const auto attr_value = ImmU32(inst.Arg(0));
		const auto chan_value = ImmU32(inst.Arg(1));
		if (!attr_value || !chan_value) {
			Unsupported(inst, "non-immediate attribute index");
			EmitAssignment(inst, "0u");
			return;
		}
		const auto attr = *attr_value;
		const auto chan = *chan_value;
		if ((program.stage == ShaderType::Vertex || IsTessLocal()) && input_info.vertex != nullptr &&
		    attr < 27u && attr < static_cast<uint32_t>(input_info.vertex->resources_num) &&
		    program.info.buffers.size() <= 32u) {
			const auto& vertex = *input_info.vertex;
			const auto& resource = vertex.resources[attr];
			const auto format = Format::GetFormatInfo(resource.Format());
			const auto binding = vertex.resources_dst[attr].buffer_index;
			if (!resource.SwizzleEnabled() && binding >= 0 && binding < vertex.buffers_num &&
			    chan < format.component_count && format.component_bits[chan] > 0 &&
			    format.component_bits[chan] <= 32 && format.type != Format::ComponentType::Unknown) {
				const auto slot = std::to_string(32u + attr);
				const auto bits = format.component_bits[chan];
				const auto offset = format.packed_bitfield ? 0u : Format::GetFormatComponentByteOffset(format, chan);
				const auto bytes = format.packed_bitfield ? 4u : (bits + 7u) / 8u;
				const auto id = vertex.buffers[binding].fetch_index != 0 ? "iid" : "vid";
				const auto stride = std::to_string(vertex.buffers[binding].stride);
				const auto pos = "(ulong(" + std::string(id) + ") * " + stride + "u + " + std::to_string(offset) + "u)";
				const auto ptr = "((device uchar*)ab.buffers[" + slot + "])";
				std::string raw = "(";
				for (uint32_t b = 0; b < bytes; ++b) {
					if (b != 0) raw += " | ";
					raw += "(uint(" + ptr + "[" + pos + " + " + std::to_string(b) + "u]) << " + std::to_string(b * 8) + "u)";
				}
				raw += ")";
				if (format.packed_bitfield && bits < 32) {
					raw = "((" + raw + " >> " + std::to_string(format.component_bit_offset[chan]) +
					      "u) & " + U32Literal((1u << bits) - 1u) + ")";
				}
				EmitAssignment(inst, "(" + pos + " + " + std::to_string(bytes) + "u <= sizes[" + slot +
				                        "] ? " + NormalizeFormatComponent(format, chan, raw) + " : 0u)");
				return;
			}
		}
		if (program.stage != ShaderType::Pixel) {
			Unsupported(inst, "vertex-stage attribute fetch");
			EmitAssignment(inst, "0u");
			return;
		}
        if(attr<32u && pixel_plan.defaults[attr]) {
            EmitAssignment(inst,U32Literal(NativePixelDefaultBits(pixel_plan.defaults[attr]-1u,chan)));
            return;
        }
		const auto it = in_param_field.find(attr);
		if (it == in_param_field.end()) {
			unsupported.push_back("pixel parameter input location " + std::to_string(attr));
			EmitAssignment(inst, "0u");
			return;
		}
		EmitAssignment(inst, std::string("as_type<uint>(in.") + it->second + "." +
		                        ComponentName(chan) + ")");
	}

	// Match the SPIR-V backend: a VM export updates whether this pixel survives.
	bool TracksPixelValidMask() const {
		return !early_z_ && program.stage == ShaderType::Pixel &&
		       std::ranges::any_of(program.export_info, [](const auto& exp) { return exp.vm; });
	}

	void EmitPixelDiscard() {
		if (TracksPixelValidMask()) body << "\t\tif (!kyty_pixel_valid) discard_fragment();\n";
	}

	void EmitSetAttribute(const Inst& inst) {
		const auto& exp = program.export_info.at(inst.Flags<IR::ExportFlags>().index);
		if (!early_z_ && program.stage == ShaderType::Pixel && exp.vm) {
			body << "\t\tkyty_pixel_valid = " << Expr(inst.Arg(1)) << ";\n";
		}
		if (exp.kind == IR::ExportTargetKind::Null || exp.en == 0u) {
			return;
		}
		const std::string value = Expr(inst.Arg(0));
		const std::string exec  = Expr(inst.Arg(1));

		std::string field;
		switch (exp.kind) {
			case IR::ExportTargetKind::Position:
				if (exp.index != 0) {
					// Auxiliary position exports carry point size, layer, clip and cull distances: only the clip distances are kept.
					if (clip_distance_count != 0u && input_info.vertex != nullptr && !exp.compr) {
						for (uint32_t component = 0; component < 4; ++component) {
							if ((exp.en & (1u << component)) == 0u) continue;
							const auto decoded = IR::DecodePositionExportComponent(input_info.vertex->pa_cl_vs_out_cntl, exp.index, component);
							if (decoded.clip_distance == UINT32_MAX || decoded.clip_distance >= clip_distance_count) continue;
							body << "\t\tif (" << exec << ") {\n\t\t\tout.clip_dist[" << decoded.clip_distance << "] = as_type<float>(" << value
							     << "." << ComponentName(component) << ");\n\t\t}\n";
						}
					}
					return;
				}
				field = position_field;
				break;
            case IR::ExportTargetKind::Parameter: {
                // This location was reserved as an alias of another export.
                // The PS does not read its original value in this permutation.
                if(exp.index<32u && vertex_aliases[exp.index])return;
				const auto it = out_param_field.find(exp.index);
				if (it != out_param_field.end()) {
					field = it->second;
				}
				break;
			}
			case IR::ExportTargetKind::Mrt: {
				const auto it = mrt_field.find(exp.index);
				if (it != mrt_field.end()) {
					field = it->second;
				}
				break;
			}
			case IR::ExportTargetKind::Primitive:
				// Tessellation/mesh primitive attribute; no export slot in VS/PS.
				return;
			case IR::ExportTargetKind::MrtZ:
				if ((exp.en & 1u) != 0u && !depth_field.empty()) {
					body << "\t\tif (" << exec << ") {\n\t\t\tout." << depth_field
					     << " = as_type<float>(" << value << ".x);\n\t\t}\n";
					return;
				}
				return;
			default: {
				char reason[64];
				std::snprintf(reason, sizeof(reason), "export kind=%u index=%u en=%u",
				              static_cast<uint32_t>(exp.kind), exp.index, exp.en);
				Unsupported(inst, reason);
				return;
			}
		}
		if (field.empty()) {
			Unsupported(inst, "export has no interface field");
			return;
		}

		uint32_t integer = 0;
		if (exp.kind == IR::ExportTargetKind::Mrt) {
			const auto it = mrt_integer.find(exp.index);
			if (it != mrt_integer.end()) {
				integer = it->second;
			}
		}

		const bool pixel_color = program.stage == ShaderType::Pixel &&
		                         exp.kind == IR::ExportTargetKind::Mrt && input_info.pixel != nullptr;
		const bool alpha_remap = pixel_color && input_info.pixel->alpha_blend_source_remap;
		if (alpha_remap && exp.index != 0) return;
		body << "\t\tif (" << exec << ") {\n";
		for (uint32_t component = 0; component < 4; ++component) {
			const bool component_written =
			    (exp.en & (1u << component)) != 0u &&
			    !(exp.compr && (exp.en & (3u << ((component / 2u) * 2u))) == 0u);
			if (!component_written) {
				// Unexported colour components read as (0, 0, 0, 1), as in the SPIR-V backend.
				if (exp.kind == IR::ExportTargetKind::Mrt && component == 3u) {
					body << "\t\t\tout." << field << "." << ComponentName(component) << " = "
					     << (integer == 0u ? "1.0f" : "1") << ";\n";
				}
				continue;
			}
			const std::string bits = value + "." + ComponentName(component);
			body << "\t\t\tout." << field << "." << ComponentName(component) << " = ";
			if (exp.compr) {
				// Compressed export: two 16-bit components per source dword (R,G in the first, B,A in the second).
				const uint32_t pair = component / 2u;
				const uint32_t lane = component % 2u;
				const std::string word = value + "." + ComponentName(pair);
				if (integer == 1u) {
					body << "((" << word << " >> " << lane * 16u << "u) & 0xffffu)";
				} else if (integer == 2u) {
					body << "as_type<int>((" << word << " >> " << lane * 16u << "u) & 0xffffu)";
				} else {
					const bool unorm16 = exp.kind == IR::ExportTargetKind::Mrt && input_info.pixel != nullptr &&
					                     exp.index < std::size(input_info.pixel->target_output_mode) &&
					                     input_info.pixel->target_output_mode[exp.index] == 5u;
					if (unorm16) {
						body << "unpack_unorm2x16_to_float(" << word << ")[" << lane << "]";
					} else {
						body << "float(as_type<half2>(" << word << ")[" << lane << "])";
					}
				}
				body << ";\n";
				continue;
			}
			if (integer == 1u) {
				body << bits;
			} else if (integer == 2u) {
				body << "as_type<int>(" << bits << ")";
			} else {
				body << "as_type<float>(" << bits << ")";
			}
			body << ";\n";
		}
        if(exp.kind==IR::ExportTargetKind::Parameter)
            for(uint32_t i=0;i<32;++i)if(vertex_aliases[i]==exp.index+1u)
                body << "\t\t\tout." << LocationField(i) << " = out." << field << ";\n";
		if (alpha_remap && integer == 0) {
			body << "\t\t\tout.color1 = float4(out." << field << ".w);\n";
		}
		if (pixel_color && exp.index < input_info.pixel->target_export_mapping.size()) {
			const auto mapping = input_info.pixel->target_export_mapping[exp.index];
			if (!mapping.IsIdentity()) {
				body << "\t\t\tout." << field << " = out." << field << ".";
				for (uint32_t i = 0; i < 4; ++i) body << ComponentName(mapping.Map(i));
				body << ";\n";
			}
		}
		body << "\t\t}\n";
	}

	static uint32_t GatherComponent(uint32_t dmask) {
		switch (dmask) {
			case 0x2u: return 1u;
			case 0x4u: return 2u;
			case 0x8u: return 3u;
			default: return 0u;
		}
	}

	// DPP source lane of the lane `g` (a guest lane id when pair-packed, else the host simdgroup lane), and whether this move has a
	// source for it (a row shift leaves the lanes at the row edge without one). RDNA DPP16 only: quad_perm, row_shl/shr/ror,
	// row_mirror/half_mirror, row_share and row_xmask; the wave-wide controls of GFX9 do not exist there.
	struct DppLane {
		std::string target;
		std::string valid;
	};

	static DppLane DppSourceLane(const IR::DppMoveFlags& flags, const std::string& g) {
		const uint32_t    control = flags.control;
		const std::string row     = "(" + g + " & ~15u)";
		const std::string col     = "(" + g + " & 15u)";
		if (flags.dpp8 || control <= 0xffu) {
			const uint32_t    bits = flags.dpp8 ? 3u : 2u;
			const std::string m    = std::to_string((1u << bits) - 1u) + "u";
			return {"((" + g + " & ~" + m + ") | ((" + U32Literal(control) + " >> ((" + g + " & " + m + ") * " +
			            std::to_string(bits) + "u)) & " + m + "))",
			        "true"};
		}
		if (control >= 0x101u && control <= 0x10fu) {
			const uint32_t amount = control & 0xfu;
			return {"(" + row + " | (" + col + " + " + std::to_string(amount) + "u))",
			        "(" + col + " < " + std::to_string(16u - amount) + "u)"};
		}
		if (control >= 0x111u && control <= 0x11fu) {
			const uint32_t amount = control & 0xfu;
			return {"(" + row + " | (" + col + " - " + std::to_string(amount) + "u))",
			        "(" + col + " >= " + std::to_string(amount) + "u)"};
		}
		if (control >= 0x121u && control <= 0x12fu) {
			const std::string a = std::to_string(control & 0xfu) + "u";
			return {"(" + row + " | (" + col + " >= " + a + " ? " + col + " - " + a + " : " + col + " + " +
			            std::to_string(16u - (control & 0xfu)) + "u))",
			        "true"};
		}
		if (control == 0x140u) return {"(" + row + " | (15u - " + col + "))", "true"};
		if (control == 0x141u) return {"((" + g + " & ~7u) | (7u - (" + g + " & 7u)))", "true"};
		if (control >= 0x150u && control <= 0x15fu) return {"(" + row + " | " + std::to_string(control & 0xfu) + "u)", "true"};
		if (control >= 0x160u && control <= 0x16fu) return {"(" + g + " ^ " + std::to_string(control & 0xfu) + "u)", "true"};
		return {g, "true"};
	}

	// ds_swizzle_b32 source lane within the 32-lane group of `lane` (the host simdgroup lane, which is also the lane within its half).
	static std::string SwizzleSourceLane(uint32_t control) {
		if ((control & 0xc000u) == 0xc000u) {
			const uint32_t mask   = control & 0x1fu;
			const uint32_t rotate = (control >> 5u) & 0x1fu;
			const uint32_t delta  = (control & 0x400u) != 0u ? ((32u - rotate) & 0x1fu) : rotate;
			return "((lane & " + std::to_string(mask) + "u) | (((lane + " + std::to_string(delta) + "u) & 31u) & " +
			       std::to_string((~mask) & 31u) + "u))";
		}
		if ((control & 0x8000u) != 0u) {
			return "((lane & ~3u) | ((" + U32Literal(control) + " >> ((lane & 3u) * 2u)) & 3u))";
		}
		return "(((lane & " + std::to_string(control & 0x1fu) + "u) | " + std::to_string((control >> 5u) & 0x1fu) + "u) ^ " +
		       std::to_string((control >> 10u) & 0x1fu) + "u)";
	}

	// Whole-wave operations of a pair-packed program. They see both emulated halves of the wave, so a ballot has all 64 bits, a
	// readlane or DPP move can read a lane of the other half, and a scan reaches lane 63. Returns false for the operations that
	// need no change (they work on one half).
	bool EmitWavePair(const Inst& inst) {
		const auto half_name = [&](uint32_t half) { return HalfName(inst, half); };
		const auto arg       = [&](size_t index, uint32_t half) { return ExprHalf(inst.Arg(index), half); };
		switch (inst.GetOpcode()) {
			case IR::ValueOpcode::LaneId: EmitAssignment(inst, LaneIdExpr()); return true;
			case IR::ValueOpcode::Ballot:
				if (half_ == 0) {
					body << "\t\t" << half_name(0) << " = kyty_ballot2(" << arg(0, 0) << ", " << arg(0, 1) << ");\n"
					     << "\t\t" << half_name(1) << " = " << half_name(0) << ";\n";
				}
				return true;
			case IR::ValueOpcode::ReadFirstLane:
				if (half_ == 0) {
					body << "\t\t{\n"
					     << "\t\t\tconst uint kyty_rl = kyty_first64(kyty_ballot2(" << arg(1, 0) << ", " << arg(1, 1) << "));\n"
					     << "\t\t\t" << half_name(0) << " = kyty_shuffle64(" << arg(0, 0) << ", " << arg(0, 1) << ", kyty_rl);\n"
					     << "\t\t\t" << half_name(1) << " = " << half_name(0) << ";\n\t\t}\n";
				}
				return true;
			case IR::ValueOpcode::ReadLane:
				EmitAssignment(inst, "kyty_shuffle64(" + arg(0, 0) + ", " + arg(0, 1) + ", " + Expr(inst.Arg(1)) + " & 63u)");
				return true;
			case IR::ValueOpcode::WriteLane:
				EmitAssignment(inst, "(" + LaneIdExpr() + " == " + Expr(inst.Arg(2)) + " ? " + Expr(inst.Arg(1)) + " : " +
				                         Expr(inst.Arg(0)) + ")");
				return true;
			case IR::ValueOpcode::DppMoveU32: {
				const auto flags = inst.Flags<IR::DppMoveFlags>();
				const auto src   = DppSourceLane(flags, LaneIdExpr());
				body << "\t\t{\n"
				     << "\t\t\tconst uint kyty_dt = " << src.target << " & 63u;\n"
				     << "\t\t\tuint kyty_dv = kyty_shuffle64(" << arg(0, 0) << ", " << arg(0, 1) << ", kyty_dt);\n";
				if (!flags.fetch_inactive) {
					// The source lane has to be live (in EXEC, the predicate) for the move to deliver its value.
					body << "\t\t\tconst uint4 kyty_db = kyty_ballot2(" << arg(1, 0) << ", " << arg(1, 1) << ");\n"
					     << "\t\t\tconst bool kyty_da = ((((kyty_dt & 32u) != 0u ? kyty_db.y : kyty_db.x) >> (kyty_dt & 31u)) & 1u) != 0u;\n"
					     << "\t\t\tkyty_dv = (" << src.valid << " && kyty_da) ? kyty_dv : 0u;\n";
				}
				body << "\t\t\t" << Name(inst) << " = kyty_dv;\n\t\t}\n";
				return true;
			}
			case IR::ValueOpcode::DppUpdateU32: {
				const auto        flags = inst.Flags<IR::DppMoveFlags>();
				const std::string g     = LaneIdExpr();
				std::string       write = "(" + Expr(inst.Arg(2)) + " && ((" + std::to_string(flags.bank_mask) + "u >> ((" + g +
				                    " >> 2u) & 3u)) & 1u) != 0u && ((" + std::to_string(flags.row_mask) + "u >> ((" + g +
				                    " >> 4u) & 3u)) & 1u) != 0u";
				if (!flags.bound_control) write += " && " + DppSourceLane(flags, g).valid;
				write += ")";
				EmitAssignment(inst, "(" + write + " ? " + Expr(inst.Arg(0)) + " : " + Expr(inst.Arg(1)) + ")");
				return true;
			}
			default: return false;
		}
	}

	void EmitWave(const Inst& inst) {
        if(tess_layout) {
            if(IsTessControl() && tess_layout->subgroup_control_prefix) {
                if(inst.GetOpcode()==ValueOpcode::Ballot) {
                    EmitAssignment(inst,"kyty_ballot("+Expr(inst.Arg(0))+")");return;
                }
                if(inst.GetOpcode()==ValueOpcode::WriteLane) {
                    EmitAssignment(inst,"(liid == "+Expr(inst.Arg(2))+" ? "+Expr(inst.Arg(1))+" : "+Expr(inst.Arg(0))+")");return;
                }
            }
            // The local stage represents one independent input control point.
            // Only the validated register-index waterfall is scalarized: the
            // selected value is the current lane's own index and "any lanes
            // remain" becomes the current lane's predicate.
            if((IsTessLocal() || IsTessControl()) && inst.GetOpcode()==ValueOpcode::ReadFirstLane) {
                EmitAssignment(inst,Expr(inst.Arg(0)));return;
            }
            if((IsTessLocal() || IsTessControl()) && inst.GetOpcode()==ValueOpcode::Ballot) {
                EmitAssignment(inst,"uint4(uint("+Expr(inst.Arg(0))+"),0u,0u,0u)");return;
            }
            Unsupported(inst,"cross-lane operation in experimental patch ABI");return;
        }
		// Vertex functions support ballot/shuffle, but not the lane-index
		// parameter used by the other wave operations below.
		if (program.stage == ShaderType::Vertex &&
		    inst.GetOpcode() != ValueOpcode::Ballot &&
		    inst.GetOpcode() != ValueOpcode::ReadLane &&
		    inst.GetOpcode() != ValueOpcode::ReadFirstLane) {
			Unsupported(inst, "wave operation in a vertex shader");
			if (inst.GetType() != IR::Type::Void) {
				EmitAssignment(inst, "0u");
			}
			return;
		}
		if (pair_ && EmitWavePair(inst)) return;
		switch (inst.GetOpcode()) {
			case IR::ValueOpcode::LaneId:
				EmitAssignment(inst, "lane");
				return;
			case IR::ValueOpcode::Ballot:
				EmitAssignment(inst, "kyty_ballot(" + Expr(inst.Arg(0)) + ")");
				return;
			case IR::ValueOpcode::ReadLane:
				EmitAssignment(inst, "simd_shuffle(" + Expr(inst.Arg(0)) + ", (ushort)(" +
				                        Expr(inst.Arg(1)) + " & 31u))");
				return;
			case IR::ValueOpcode::WriteLane:
				EmitAssignment(inst, "(lane == " + Expr(inst.Arg(2)) + " ? " + Expr(inst.Arg(1)) +
				                        " : " + Expr(inst.Arg(0)) + ")");
				return;
			case IR::ValueOpcode::ReadFirstLane:
				EmitAssignment(inst, "simd_shuffle(" + Expr(inst.Arg(0)) +
				                        ", kyty_first_lane(kyty_ballot(" + Expr(inst.Arg(1)) + ")))");
				return;
			case IR::ValueOpcode::DppMoveU32: {
				const auto flags = inst.Flags<IR::DppMoveFlags>();
				EmitAssignment(inst, "simd_shuffle(" + Expr(inst.Arg(0)) + ", (ushort)((" +
				                        DppSourceLane(flags, "lane").target + ") & 31u))");
				return;
			}
			case IR::ValueOpcode::DppUpdateU32:
				EmitAssignment(inst, "(" + Expr(inst.Arg(2)) + " ? " + Expr(inst.Arg(0)) + " : " +
				                        Expr(inst.Arg(1)) + ")");
				return;
			case IR::ValueOpcode::Permlane16U32: {
				const auto flags = inst.Flags<IR::PermlaneFlags>();
				body << "\t\t{\n"
				     << "\t\t\tconst uint kyty_row = lane & ~15u;\n"
				     << "\t\t\tconst uint kyty_row_value = "
				     << (flags.x16 ? "(kyty_row ^ 16u)" : "kyty_row") << ";\n"
				     << "\t\t\tconst uint kyty_shift = (lane & 7u) * 4u;\n"
				     << "\t\t\tconst uint kyty_selected = ((lane & 15u) >= 8u) ? "
				     << Expr(inst.Arg(2)) << " : " << Expr(inst.Arg(1)) << ";\n"
				     << "\t\t\tconst uint kyty_target = kyty_row_value | ((kyty_selected >> "
				        "kyty_shift) & 15u);\n"
				     << "\t\t\t" << Name(inst) << " = simd_shuffle(" << Expr(inst.Arg(0))
				     << ", (ushort)(kyty_target & 31u));\n";
				if (!flags.fetch_inactive) {
					body << "\t\t\tif (!simd_shuffle(uint(" << Expr(inst.Arg(3))
					     << "), (ushort)(kyty_target & 31u))) " << Name(inst) << " = 0u;\n";
				}
				body << "\t\t}\n";
				return;
			}
			case IR::ValueOpcode::BpermuteU32: {
				const std::string target = "((lane & ~31u) | ((" + Expr(inst.Arg(1)) +
				                           " >> 2) & 31u))";
				EmitAssignment(inst, "(" + Expr(inst.Arg(2)) + " ? simd_shuffle(" +
				                        Expr(inst.Arg(0)) + ", (ushort)(" + target +
				                        " & 31u)) : 0u)");
				return;
			}
			case IR::ValueOpcode::SwizzleU32: {
				// ds_swizzle_b32: reads a lane of the same 32-lane group; a source lane that is not live gives zero.
				const auto control = ImmU32(inst.Arg(1));
				body << "\t\t{\n"
				     << "\t\t\tconst uint kyty_sw = " << SwizzleSourceLane(control ? *control : 0u) << " & 31u;\n"
				     << "\t\t\t" << Name(inst) << " = simd_shuffle(uint(" << Expr(inst.Arg(2)) << "), (ushort)kyty_sw) != 0u ? simd_shuffle("
				     << Expr(inst.Arg(0)) << ", (ushort)kyty_sw) : 0u;\n\t\t}\n";
				return;
			}
			default: Unsupported(inst, "wave operation"); return;
		}
	}

	void EmitImage(const Inst& inst) {
		const auto& image = program.info.images.at(Mem(inst).resource);
		if (image.indirect_root != Mem(inst).resource) {
			EmitImageForResource(inst, Mem(inst).resource);
			return;
		}

		const auto* handle = inst.Arg(0).Resolve().TryInstruction();
		if (inst.GetOpcode() != ValueOpcode::ImageSampleRaw || handle == nullptr ||
		    handle->NumArgs() == 0u || image.indirect_resources.empty() ||
		    !HasDescriptor(IR::DescriptorBindingKind::FlattenedSrt)) {
			Unsupported(inst, "indirect image without a sampled descriptor map");
			return;
		}

		// The resource planner writes sorted key-to-descriptor pairs into SRT.
		// A miss uses candidate zero, the same default as the SPIR-V backend.
		body << "\t\t{\n"
		     << "\t\t\tconst device uint* mapping = ab.flattened_srt + "
		     << image.indirect_mapping_offset << "u;\n"
		     << "\t\t\tconst uint key = " << Expr(handle->Arg(0)) << ";\n"
		     << "\t\t\tuint lo = 0u, hi = mapping[0], selected = 0u;\n"
		     << "\t\t\tfor (uint step = 0u; lo < hi && step < "
		     << image.indirect_search_iterations << "u; ++step) {\n"
		     << "\t\t\t\tconst uint mid = lo + (hi - lo) / 2u;\n"
		     << "\t\t\t\tconst uint entry = 1u + mid * 2u;\n"
		     << "\t\t\t\tconst uint mapped_key = mapping[entry];\n"
		     << "\t\t\t\tif (mapped_key == key) { selected = mapping[entry + 1u]; break; }\n"
		     << "\t\t\t\tif (mapped_key < key) lo = mid + 1u; else hi = mid;\n"
		     << "\t\t\t}\n\t\t\tswitch (selected) {\n";
		for (size_t index = 0; index < image.indirect_resources.size(); ++index) {
			if (index == 0) body << "\t\t\tdefault: {\n";
			else body << "\t\t\tcase " << index << "u: {\n";
			EmitImageForResource(inst, image.indirect_resources[index]);
			body << "\t\t\tbreak; }\n";
		}
		body << "\t\t\t}\n\t\t}\n";
	}

	void EmitImageForResource(const Inst& inst, uint32_t resource) {
		const auto op     = inst.GetOpcode();
		const auto info   = IR::ImageOpcodeInfoOf(op);
		const auto& mem   = Mem(inst);
		const auto& image = program.info.images.at(resource);
		const auto slot   = ImageSlotOf(resource);
		const auto fail   = [&](const char* reason) {
			Unsupported(inst, reason);
			if (inst.GetType() != IR::Type::Void) {
				EmitAssignment(inst, "uint4(0u)");
			}
		};
		if (!slot) {
			fail("image resource is not bound");
			return;
		}
		if (!ImageSupported(image) || resource >= kMslSamplerBase - kMslImageBase) {
			char reason[128];
			std::snprintf(reason, sizeof(reason),
			              "image: r128=%d format=%u convert=%u depth=%d atomic=%d indirect=%u/%u",
			              image.r128 ? 1 : 0, static_cast<uint32_t>(image.numeric_class),
			              static_cast<uint32_t>(image.conversion_format),
			              image.depth_compare ? 1 : 0, image.atomic ? 1 : 0,
			              image.indirect_root, resource);
			fail(reason);
			return;
		}
        // A null guest descriptor is not a missing live texture. The binder
        // supplies a type-compatible inert argument; the result is zero,
        // independent of the sampler's border mode and coordinate.
        const auto assign_read=[&](std::string expr) {
            if(tess_layout) expr="((sizes["+std::to_string(TessNullImageMaskBase+resource/32u)+"] & "+
                U32Literal(1u<<(resource%32u))+") != 0u ? uint4(0u) : "+expr+")";
            EmitAssignment(inst,expr);
        };
		const bool storage = image.resource_class == IR::ImageResourceClass::Storage;
		const std::string tex = "ab.image_" + std::to_string(resource);
		const auto dim = DimensionInfo(image.dimension);
		const Inst* address = inst.Arg(info.needs_sampler ? 2 : 1).TryInstruction();
		if (address == nullptr) {
			fail("image address is not a MakeImageAddress instruction");
			return;
		}

		switch (op) {
			case IR::ValueOpcode::ImageSampleRaw: {
				const auto layout = LayoutOf(mem);
				const auto offset = SampleOffset(*address, mem, layout, dim.spatial);
				if (image.cube) {
					if (dim.components < 2u || dim.components > 3u || dim.spatial != 2u || (mem.image_sample_flags & Decoder::ImageSampleFlagDerivative) != 0u ||
					    layout.dref >= 0) {
						char why[160];
						std::snprintf(why, sizeof(why), "cube sample: components=%u spatial=%u derivative=%d dref=%d dim=%u", dim.components,
						              dim.spatial, (mem.image_sample_flags & Decoder::ImageSampleFlagDerivative) != 0u ? 1 : 0, layout.dref,
						              static_cast<uint32_t>(image.dimension));
						fail(why);
						return;
					}
					const auto cube_sampler = SamplerSlotOf(mem.sampler);
					if (!cube_sampler) {
						fail("sampler resource is not bound");
						return;
					}
					const std::string sampler = "ab.samplers[" + std::to_string(*cube_sampler) + "]";
					const std::string c3 = "(" + CoordF32(*address, mem, static_cast<uint32_t>(layout.coord), 3u, true) + ")";
					const bool lod_flag_c = (mem.image_sample_flags & Decoder::ImageSampleFlagLod) != 0u;
					const bool level_zero_c = (mem.image_sample_flags & Decoder::ImageSampleFlagLevelZero) != 0u;
					const std::string face = "uint(" + c3 + ".z)";
					std::string call;
					if (lod_flag_c || level_zero_c || program.stage != ShaderType::Pixel) {
						const std::string lod = (lod_flag_c && layout.lod >= 0)
						                            ? AddressF32(*address, mem, static_cast<uint32_t>(layout.lod)) : "0.0f";
						call = tex + ".sample(" + sampler + ", " + c3 + ".xy, " + face + ", level(" + lod + ")" + offset + ")";
					} else if (layout.bias >= 0) {
						call = tex + ".sample(" + sampler + ", " + c3 + ".xy, " + face + ", bias(" +
						       AddressF32(*address, mem, static_cast<uint32_t>(layout.bias)) + ")" + offset + ")";
					} else {
						call = tex + ".sample(" + sampler + ", " + c3 + ".xy, " + face + offset + ")";
					}
					assign_read(TexelBits(image, call, &mem));
					return;
				}
				const auto sampler_slot = SamplerSlotOf(mem.sampler);
				if (!sampler_slot) {
					fail("sampler resource is not bound");
					return;
				}
				const std::string sampler = "ab.samplers[" + std::to_string(*sampler_slot) + "]";
				const uint32_t spatial = dim.spatial;
				const bool arrayed     = dim.components > dim.spatial;
				const std::string coord =
				    CoordF32(*address, mem, static_cast<uint32_t>(layout.coord), spatial, false);
				const std::string array_arg =
				    arrayed ? (", " + SampleArrayIndex(*address, mem,
				                                       static_cast<uint32_t>(layout.coord) + spatial, tex))
				            : std::string {};
				const bool derivative =
				    (mem.image_sample_flags & Decoder::ImageSampleFlagDerivative) != 0u;
				const bool lod_flag = (mem.image_sample_flags & Decoder::ImageSampleFlagLod) != 0u;
				const bool level_zero =
				    (mem.image_sample_flags & Decoder::ImageSampleFlagLevelZero) != 0u;
				const bool explicit_lod =
				    derivative || lod_flag || level_zero || program.stage != ShaderType::Pixel;
				std::string call;
				if (derivative) {
					if ((spatial != 2u && spatial != 3u) || dim.msaa) {
						fail("derivatives of a 1D or multisampled image");
						return;
					}
					const std::string dx =
					    CoordF32(*address, mem, static_cast<uint32_t>(layout.grad_x), spatial, false);
					const std::string dy =
					    CoordF32(*address, mem, static_cast<uint32_t>(layout.grad_y), spatial, false);
					const std::string gradient = spatial == 3u ? "gradient3d" : "gradient2d";
					call = tex + ".sample(" + sampler + ", " + coord + array_arg + ", " + gradient +
					       "(" + dx + ", " + dy + ")" + offset + ")";
				} else if (explicit_lod) {
					const std::string lod = (lod_flag && layout.lod >= 0)
					                            ? AddressF32(*address, mem,
					                                         static_cast<uint32_t>(layout.lod))
					                            : "0.0f";
					call = tex + ".sample(" + sampler + ", " + coord + array_arg + ", level(" +
					       lod + ")" + offset + ")";
				} else if (layout.bias >= 0) {
					call = tex + ".sample(" + sampler + ", " + coord + array_arg + ", bias(" +
					       AddressF32(*address, mem, static_cast<uint32_t>(layout.bias)) + ")" + offset + ")";
				} else {
					call = tex + ".sample(" + sampler + ", " + coord + array_arg + offset + ")";
				}
				if (layout.dref >= 0) {
					// Float texture views use the guest comparison function after sampling.
					call = "kyty_depth_compare((" + call + ").xxxx, " + AddressF32(*address, mem, static_cast<uint32_t>(layout.dref)) +
					       ", sizes[" + std::to_string(SamplerCompareBase + *sampler_slot) + "])";
				}
				assign_read(TexelBits(image, call, &mem));
				return;
			}
			case IR::ValueOpcode::ImageGatherRaw: {
				const auto sampler_slot = SamplerSlotOf(mem.sampler);
				if (!sampler_slot) {
					fail("gather sampler is not bound");
					return;
				}
				if (image.cube || dim.spatial != 2u || dim.msaa) {
					fail("gather requires a 2D image or 2D array");
					return;
				}
				const auto layout      = LayoutOf(mem);
				const uint32_t spatial = dim.spatial;
				const bool arrayed     = dim.components > dim.spatial;
				std::string coord =
				    CoordF32(*address, mem, static_cast<uint32_t>(layout.coord), spatial, false);
				if (layout.offset >= 0 && spatial == 2u) {
					// Packed texel offset (6-bit signed x in bits 0..5, y in bits 8..13), applied to the coordinate
					// because Metal's gather offset must be a compile-time constant.
					const std::string packed = AddressU32(*address, mem, static_cast<uint32_t>(layout.offset));
					coord = "(" + coord + " + float2(float(((int)(" + packed + " << 26u)) >> 26), float(((int)((" + packed +
					        " >> 8u) << 26u)) >> 26)) / float2(" + tex + ".get_width(), " + tex + ".get_height()))";
				}
				const std::string array_arg =
				    arrayed ? (", " + SampleArrayIndex(*address, mem,
				                                       static_cast<uint32_t>(layout.coord) + spatial, tex))
				            : std::string {};
				const std::string component(1, "xyzw"[GatherComponent(mem.dmask)]);
				std::string call = tex + ".gather(ab.samplers[" +
				                   std::to_string(*sampler_slot) + "], " + coord + array_arg +
				                   ", int2(0), component::" + component + ")";
				if ((mem.image_sample_flags & Decoder::ImageSampleFlagCompare) != 0u && layout.dref >= 0) {
					// Depth-compare gather: compare the reference with each gathered texel using the guest sampler.
					call = "kyty_depth_compare(" + call + ", " + AddressF32(*address, mem, static_cast<uint32_t>(layout.dref)) +
					       ", sizes[" + std::to_string(SamplerCompareBase + *sampler_slot) + "])";
				}
				assign_read(TexelBits(image, call, &mem));
				return;
			}
			case IR::ValueOpcode::ImageRead: {
				// ImageRead carries the guest EXEC predicate. Match SPIR-V's
                // zero-valued inactive read without accessing its coordinates.
                const auto assign_load = [&](std::string value) {
                    const char* enabled = std::getenv("KYTY_MSL_PREDICATED_IMAGE_READ");
                    if (!tess_layout && enabled && std::strcmp(enabled, "1") == 0) {
                        const auto exec = inst.Arg(2).Resolve();
                        if (!exec.IsImmediate()) value = "(" + Expr(inst.Arg(2)) + " ? " + value + " : uint4(0u))";
                        else if (!exec.U1()) value = "uint4(0u)";
                    }
                    assign_read(value);
                };
                const uint32_t spatial = dim.spatial;
				const bool arrayed     = dim.components > dim.spatial;
				const std::string coord = CoordU32(*address, mem, spatial);
				const std::string array_arg =
				    arrayed ? (", uint(" + AddressU32(*address, mem, spatial) + ")") : std::string {};
				if (dim.msaa) {
					const std::string sample =
					    AddressU32(*address, mem, static_cast<uint32_t>(dim.components));
					assign_load(TexelBits(image, tex + ".read(" + coord + array_arg + ", " +
					                                          sample + ")", &mem));
					return;
				}
				const std::string lod =
				    mem.image_has_mip && mem.image_address_components > dim.components
				        ? AddressU32(*address, mem, static_cast<uint32_t>(dim.components)) : "0u";
				assign_load(TexelBits(image,
				                               tex + ".read(" + coord + array_arg + ", " + lod + ")", &mem));
				return;
			}
			case IR::ValueOpcode::ImageWrite: {
				if (!storage) {
					fail("write to a sampled image");
					return;
				}
				const uint32_t spatial = dim.spatial;
				const bool arrayed     = dim.components > dim.spatial;
				const std::string coord = CoordU32(*address, mem, spatial);
				const std::string array_arg =
				    arrayed ? (", uint(" + AddressU32(*address, mem, spatial) + ")") : std::string {};
				const std::string lod =
				    image.mip_mode == IR::ImageMipMode::Dynamic
				        ? AddressU32(*address, mem, static_cast<uint32_t>(dim.components)) : "0u";
				const uint32_t mask = mem.dmask != 0u ? mem.dmask : 1u;
				const auto bits = Expr(inst.Arg(2));
                // The guest may dispatch a padded final row or slab.
                // A Metal write outside the actual texture view is invalid.
                // Only suppress invalid coordinates, never clamp to an
                // in-range texel or alter the guest EXEC condition.
                const char* volume_bounds=std::getenv("KYTY_MSL_VOLUME_STORE_BOUNDS");
                const bool guard_volume=dim.spatial==3u && !arrayed &&
                    volume_bounds && std::strcmp(volume_bounds,"1")==0;
                body << "\t\tif (" << Expr(inst.Arg(3));
                if(guard_volume) {
                    body << " && (" << lod << ") < " << tex << ".get_num_mip_levels()"
                         << " && all(" << coord << " < uint3(" << tex << ".get_width(" << lod << "), "
                         << tex << ".get_height(" << lod << "), " << tex << ".get_depth(" << lod << ")))";
                }
                body << ") {\n";
				if (mem.data_bits == 16u) {
					body << "\t\t\tconst uint4 kyty_store = kyty_d16_unpack(" << bits << ", " << mask << "u, "
					     << (ImageIsFloatClass(image) ? "true" : "false") << ");\n";
				} else {
					std::array<std::string, 4> channels {"0u", "0u", "0u", "0u"};
					uint32_t packed = 0;
					for (uint32_t logical = 0; logical < 4u; ++logical) {
						if ((mask & (1u << logical)) != 0) {
							channels[logical] = "(" + bits + ")." + std::string(1, "xyzw"[packed++]);
						}
					}
					body << "\t\t\tconst uint4 kyty_store = uint4(" << channels[0] << ", " << channels[1]
					     << ", " << channels[2] << ", " << channels[3] << ");\n";
				}
				body << "\t\t\t" << tex << ".write(" << TexelValue(image, "kyty_store", mask)
				     << ", " << coord << array_arg << ", " << lod << ");\n\t\t}\n";
				return;
			}
            case IR::ValueOpcode::ImageQueryLod: {
                const auto sampler_slot = SamplerSlotOf(mem.sampler);
                // Metal's implicit LOD methods require fragment derivatives. Array layers
                // do not participate in the LOD calculation. Cube faces use the guest's
                // existing face-local coordinates, matching the sampled 2D-array view.
                if (!sampler_slot || program.stage != ShaderType::Pixel || storage ||
                    dim.msaa || dim.spatial < 2u) {
                    fail("LOD query requires a sampled 2D/3D fragment image");
                    return;
                }
                const std::string sampler = "ab.samplers[" + std::to_string(*sampler_slot) + "]";
                const std::string coord = CoordF32(*address, mem, 0u, dim.spatial, image.cube);
                EmitAssignment(inst, "uint4(as_type<uint>(" + tex + ".calculate_clamped_lod(" +
                    sampler + ", " + coord + ")), as_type<uint>(" + tex +
                    ".calculate_unclamped_lod(" + sampler + ", " + coord + ")), 0u, 0u)");
                return;
            }
			case IR::ValueOpcode::ImageQueryDimensions: {
				// Multisample views have no mip argument or mip count. Cube views on
				// Metal have one array slice per face. Follow the guest resource's
				// coordinate count for the components exposed to the shader.
				const std::string mip_levels = dim.msaa ? "0u" : "(uint)" + tex + ".get_num_mip_levels()";
				const std::string lod = dim.msaa ? "" :
				    "min(" + AddressU32(*address, mem, 0) + ", " + mip_levels + " - 1u)";
				const std::string width = "(uint)" + tex + ".get_width(" + lod + ")";
				const std::string height = dim.spatial >= 2u ? "(uint)" + tex + ".get_height(" + lod + ")" : "0u";
				std::string depth_or_layers = "0u";
				if (image.dimension == Decoder::ImageDimension::Dim3D) {
					depth_or_layers = "(uint)" + tex + ".get_depth(" + lod + ")";
				} else if (dim.components > dim.spatial) {
					depth_or_layers = "(uint)" + tex + ".get_array_size()";
				}
				assign_read("uint4(" + width + ", " + height + ", " + depth_or_layers + ", " + mip_levels + ")");
				return;
			}

			default: fail("image operation"); return;
		}
	}

	// Terminators name their successors by block_info id, which is not the block's position in
	// program.blocks (SPIR-V resolves it the same way). The dispatcher's pc is a position, so map
	// the id to its index here; an unknown id maps past the end and is skipped.
	[[nodiscard]] uint32_t BlockIndex(uint32_t id) const {
		for (size_t index = 0; index < program.block_info.size(); ++index) {
			if (program.block_info[index].id == id) {
				return static_cast<uint32_t>(index);
			}
		}
		return static_cast<uint32_t>(program.blocks.size());
	}

	// Copies phi operands that belong to the edge `from -> target`, for both emulated halves of a pair-packed wave.
	void EmitPhiCopies(const IR::Block* from, uint32_t target_id) {
		if (!pair_) {
			EmitPhiCopiesHalf(from, target_id);
			return;
		}
		for (half_ = 0; half_ < 2; ++half_) EmitPhiCopiesHalf(from, target_id);
		half_ = 0;
	}

	void EmitPhiCopiesHalf(const IR::Block* from, uint32_t target_id) {
		const uint32_t target = BlockIndex(target_id);
		if (target >= program.blocks.size()) {
			return;
		}
		const auto edge = next_phi_edge++;
		std::vector<std::pair<std::string, std::string>> copies;
		for (const auto& inst: program.blocks[target]->Instructions()) {
			if (inst.GetOpcode() != IR::ValueOpcode::Phi || MslType(inst.GetType()) == nullptr) {
				continue;
			}
			for (size_t index = 0; index < inst.NumArgs(); ++index) {
				if (inst.PhiBlock(index) == from) {
					// Phi assignments on an edge are simultaneous. A loop may swap
					// two values, so save every RHS before overwriting any result.
					const auto temp = "kyty_phi_" + std::to_string(edge) + "_" + Name(inst);
					body << "\t\t\tconst " << MslType(inst.GetType()) << " " << temp << " = " << Expr(inst.Arg(index)) << ";\n";
					copies.emplace_back(Name(inst), temp);
					break;
				}
			}
		}
		for (const auto& [name, temp]: copies) body << "\t\t\t" << name << " = " << temp << ";\n";
	}

	// Consume the frontend's structured CFG directly. Unsupported control-flow
	// shapes retain the dispatcher; no goto or host API translation is involved.
	bool EmitStructuredRegion(uint32_t index, uint32_t stop,
	                          std::vector<std::pair<uint32_t, uint32_t>>& loops,
	                          std::vector<bool>& seen, uint32_t depth = 0,
	                          uint32_t enter_loop = UINT32_MAX) {
		if (depth > 256) return false;
		while (index != stop) {
			if (index >= program.blocks.size()) return false;
			for (size_t i = 0; i < loops.size(); ++i) {
				if (index == loops[i].first && index != enter_loop) {
					if (i + 1 != loops.size()) return false;
					body << "\t\tcontinue;\n";
					return true;
				}
				if (index == loops[i].second) {
					if (i + 1 != loops.size()) return false;
					body << "\t\tbreak;\n";
					return true;
				}
			}
			const auto& term = program.block_info[index].terminator;
			if (term.loop_header && index != enter_loop) {
				const auto merge = BlockIndex(term.merge_block);
				if (merge >= program.blocks.size() || merge == index) return false;
				loops.emplace_back(index, merge);
				// The guard counts the iterations of this entry into the loop (reset when an enclosing loop enters it again).
				const uint32_t loop_id = next_loop++;
				body << "\tuint kyty_loop" << loop_id << " = 0u;\n";
				body << "\twhile (true) {\n";
				// A compute thread that ran out of iterations leaves the loop rather than the kernel: a `return` here left the
				// rest of the threadgroup waiting at the next threadgroup_barrier for good (a GPU hang the watchdog ends).
				if (program.stage == ShaderType::Compute) {
					body << "\t\tif (++kyty_loop" << loop_id << " > " << MslLoopCap() << "u) { break; }\n";
				} else {
					body << "\t\tif (++kyty_loop" << loop_id << " > " << MslLoopCap() << "u) { "
                        << TessLoopFaultStatement()
                        << "return" << ReturnSuffix() << "; }\n";
				}
				if (!EmitStructuredRegion(index, UINT32_MAX, loops, seen, depth + 1, index)) return false;
				body << "\t}\n";
				loops.pop_back();
				index = merge;
				continue;
			}
			if (seen[index]) return false;
			seen[index] = true;
			enter_loop = UINT32_MAX;
			const auto* block = program.blocks[index];
			for (const auto& inst: block->Instructions()) {
				if (inst.GetOpcode() != ValueOpcode::Phi && !IsResourceType(inst.GetType())) EmitWaveInstruction(inst);
			}
			if (term.kind == CFG::TerminatorKind::Return) {
				EmitPixelDiscard();
				body << "\t\treturn" << ReturnSuffix() << ";\n";
				return true;
			}
			if (term.kind == CFG::TerminatorKind::Branch) {
				EmitPhiCopies(block, term.true_block);
				index = BlockIndex(term.true_block);
				continue;
			}
			if (term.kind != CFG::TerminatorKind::ConditionalBranch) return false;
			const uint32_t merge = term.merge_block == UINT32_MAX ? UINT32_MAX : BlockIndex(term.merge_block);
			if (merge == index || (merge != UINT32_MAX && merge >= program.blocks.size())) return false;
			body << "\t\tif (" << Expr(program.block_info[index].condition) << ") {\n";
			EmitPhiCopies(block, term.true_block);
			if (!EmitStructuredRegion(BlockIndex(term.true_block), merge, loops, seen, depth + 1)) return false;
			body << "\t\t} else {\n";
			EmitPhiCopies(block, term.false_block);
			if (!EmitStructuredRegion(BlockIndex(term.false_block), merge, loops, seen, depth + 1)) return false;
			body << "\t\t}\n";
			if (merge == UINT32_MAX) return true;
			index = merge;
		}
		return true;
	}

	// Emits a pre-declared assignment `vN = <expr>;` for the instruction result.
	void EmitAssignment(const Inst& inst, const std::string& expr) {
		const char* type_name = MslType(inst.GetType());
		if (type_name == nullptr) {
			if (!IsResourceType(inst.GetType())) {
				Unsupported(inst, "result type");
			}
			return;
		}
		body << "\t\t" << Name(inst) << " = " << expr << ";\n";
		if (nan_trace_ && program.stage == ShaderType::Compute && std::strcmp(type_name, "float") == 0) {
			// Compute: the smallest (id * 2 + half) over all threads goes into the debug buffer (buffer 28) with an atomic minimum; the host prints it
			// after the traced dispatch ([NanTrace]). Ids are the numbers of the [NanId] lines printed here at compile time.
			const std::string name  = Name(inst);
			const bool        h1    = name.size() > 2 && name.compare(name.size() - 2, 2, "_h") == 0;
			const std::string digits = name.substr(1, name.size() - 1 - (h1 ? 2 : 0));
			body << "\t\tif (isnan(" << name << ")) atomic_fetch_min_explicit(kyty_nan_dbg, " << digits << "u * 2u + " << (h1 ? 1 : 0) << "u, memory_order_relaxed);\n";
			std::fprintf(stderr, "[NanId] 0x%016llx %s = %s\n", static_cast<unsigned long long>(program.shader_hash), name.c_str(), expr.c_str());
		} else if (nan_trace_ && !pair_ && std::strcmp(type_name, "float") == 0) {
			const std::string name = Name(inst);
			body << "\t\tif (kyty_first_nan == 0u && isnan(" << name << ")) kyty_first_nan = " << name.substr(1) << "u;\n";
			std::fprintf(stderr, "[NanId] 0x%016llx %s = %s\n", static_cast<unsigned long long>(program.shader_hash), name.c_str(), expr.c_str());
		}
	}

	std::string Binary(const Inst& inst, const char* op) {
		return "(" + Expr(inst.Arg(0)) + " " + op + " " + Expr(inst.Arg(1)) + ")";
	}

	std::string Call(const char* fn, const Inst& inst, size_t arg_count) {
		std::string result = std::string(fn) + "(";
		for (size_t i = 0; i < arg_count; ++i) {
			if (i != 0) result += ", ";
			result += Expr(inst.Arg(i));
		}
		result += ")";
		return result;
	}

	// KYTY_MSL_RDNA_FLOAT=<mask> (default 7): 1 = flush denormal inputs of sqrt/rcp/rsq/exp2/log2, 2 = RDNA float->int conversions,
	// 4 = med3 NaN rule (the SPIR-V path's semantics, see the kyty_ftz/kyty_f2u/kyty_f2i/kyty_med3f helpers). A/B switch for comparisons.
	static uint32_t RdnaFloatMask() {
		static const uint32_t mask = [] {
			const char* value = std::getenv("KYTY_MSL_RDNA_FLOAT");
			return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 0)) : 7u;
		}();
		return mask;
	}
	std::string Ftz(const std::string& expr) { return (RdnaFloatMask() & 1u) != 0 ? "kyty_ftz(" + expr + ")" : expr; }

	void EmitAlu(const Inst& inst);

	// One IR instruction for the whole wave: once per emulated half when pair-packed (the barrier once, it is a workgroup-wide
	// operation; the whole-wave operations emit both halves' results while handling half 0).
	void EmitWaveInstruction(const Inst& inst) {
		if (!pair_ || inst.GetOpcode() == IR::ValueOpcode::Barrier ||
            inst.GetOpcode() == IR::ValueOpcode::Waitcnt) {
			EmitInstruction(inst);
			return;
		}
		for (half_ = 0; half_ < 2; ++half_) EmitInstruction(inst);
		half_ = 0;
	}

    void EmitTessAttribute(const Inst& inst) {
        if(!tess_layout || !inst.Arg(0).IsImmediate()) { Unsupported(inst,"tessellation attribute outside explicit patch ABI");return; }
        const auto kind=static_cast<IR::TessellationAttribute>(inst.Arg(0).U32());
        const bool write=inst.GetOpcode()==IR::ValueOpcode::SetTessellationAttribute;
        uint32_t bytes=0,base=0;
        const char* buffer=nullptr;
        switch(kind) {
            case IR::TessellationAttribute::LocalOutput:
                if(write && IsTessLocal()) { buffer="tess_local";bytes=tess_layout->local_stride; }break;
            case IR::TessellationAttribute::ControlInput:
                if(!write && IsTessControl()) { buffer="tess_local";bytes=tess_layout->local_stride*input_info.vertex->tess.input_control_points; }break;
            case IR::TessellationAttribute::ControlOutput:
                if(IsTessControl() && (write || PatchControlReadback())) { buffer="tess_control";bytes=input_info.vertex->tess.output_control_points*tess_layout->control_stride; }break;
            case IR::TessellationAttribute::EvaluationInput:
                if(!write && IsTessEval()) { buffer="tess_control";bytes=input_info.vertex->tess.output_control_points*tess_layout->control_stride; }break;
            case IR::TessellationAttribute::PatchOutput:
                if(write && IsTessControl()) { buffer="tess_aux";bytes=tess_layout->patch_bytes;base=tess_layout->patch_base; }break;
            case IR::TessellationAttribute::Factor:
                if(write && IsTessControl()) { buffer="tess_factors";bytes=input_info.vertex->tess.domain==1?16u:24u; }break;
        }
        if(!buffer || bytes==0u) { Unsupported(inst,"tessellation attribute kind/stage mismatch");return; }
        const auto resolved_address=inst.Arg(1).Resolve();
        if(resolved_address.IsImmediate()) {
            const uint32_t rel=resolved_address.U32()-base;
            if((rel&3u)!=0 || rel>=bytes) { Unsupported(inst,"patch address outside declared storage");return; }
        } else if(IsTessEval()) {
            Unsupported(inst,"dynamic evaluation address requires verified bounds");return;
        }
        const auto addr=Expr(inst.Arg(1));
        const auto offset="("+addr+" - "+U32Literal(base)+")";
        // A control shader that reads the other lanes' output is executed in
        // two GPU-ordered phases. Phase zero runs the original code until
        // its first active output read, producing all control records.
        // Phase one replays the pure prefix, reads those records, and writes
        // only factor/auxiliary results. Never race readers with writers.
        const auto pred=Expr(inst.Arg(write?3u:2u));
        std::string active=pred;
        if(PatchControlReadback()) {
            if(!write && kind==IR::TessellationAttribute::ControlOutput)
                body << "\t\tif (tess_phase == 0u && " << pred << ") return;\n";
            if(write)
                active="("+pred+" && tess_phase == "+std::string(kind==IR::TessellationAttribute::ControlOutput?"0u":"1u")+")";
        }
        std::string bound="(("+offset+" & 3u) == 0u && "+offset+" < "+U32Literal(bytes)+")";
        if(PatchControlReadback() && write) {
            // Prove independent writers at runtime. Other control records
            // belong to other invocations; factor/patch output belongs to CP0.
            if(kind==IR::TessellationAttribute::ControlOutput)
                bound="("+bound+" && "+offset+" / "+U32Literal(tess_layout->control_stride)+" == liid)";
            else bound="("+bound+" && liid == 0u)";
        }
        const auto valid="("+active+" && "+bound+")";
        const auto element=std::string(buffer)+"[ulong("+std::string(IsTessLocal()?"tess_vertex":"tess_patch")+") * "+U32Literal(bytes/4u)+" + ("+offset+" >> 2u)]";
        if(!resolved_address.IsImmediate() || (PatchControlReadback() && write)) {
            body << "\t\tif (" << active << " && !" << bound
                 << ") atomic_fetch_or_explicit(tess_fault+tess_patch, " << U32Literal(1u<<static_cast<uint32_t>(kind)) << ", memory_order_relaxed);\n";
        }
        if(write) body << "\t\tif " << valid << " " << element << " = " << Expr(inst.Arg(2)) << ";\n";
        else EmitAssignment(inst,"("+valid+" ? "+element+" : 0u)");
    }

	void EmitInstruction(const Inst& inst) {
        if(tess_layout && inst.GetOpcode()==IR::ValueOpcode::LaneId) {
            if(IsTessControl()) EmitAssignment(inst,"liid");
            else Unsupported(inst,"wave lane outside patch control stage");
            return;
        }
        if(tess_layout && inst.GetOpcode()==IR::ValueOpcode::Barrier) {
            if(IsTessControl()) {
                if(tess_layout->replay_dispatch_barriers)body << "\t\t// Synchronization lowered to ordered control replay dispatches.\n";
                else body << "\t\tthreadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n";
            }
            else Unsupported(inst,"patch barrier outside control stage");
            return;
        }
        if(inst.GetOpcode()==IR::ValueOpcode::GetTessellationAttribute || inst.GetOpcode()==IR::ValueOpcode::SetTessellationAttribute) {
            EmitTessAttribute(inst);return;
        }
		switch (inst.GetOpcode()) {
			case IR::ValueOpcode::Identity:
				EmitAssignment(inst, Expr(inst.Arg(0)));
				return;
			case IR::ValueOpcode::GetUserData: {
				const uint32_t reg = IR::RegIndex(inst.Arg(0).ScalarRegister());
				if (reg < program.user_data_base || reg - program.user_data_base >= IR::PushData::DwordCount) {
					Unsupported(inst, "user SGPR outside stage user data");
					EmitAssignment(inst, "0u");
				} else {
					EmitAssignment(inst, "pc_data.dwords[" + std::to_string(reg - program.user_data_base) + "u]");
				}
				return;
			}
			case IR::ValueOpcode::GetBuiltin: EmitBuiltin(inst); return;
			case IR::ValueOpcode::GetAttribute: EmitGetAttribute(inst); return;
			case IR::ValueOpcode::SetAttribute: EmitSetAttribute(inst); return;
			case IR::ValueOpcode::ReadConst: {
				const auto slot = ImmU32(inst.Arg(1).Resolve());
				if (!HasDescriptor(IR::DescriptorBindingKind::FlattenedSrt)) {
					Unsupported(inst, "SRT read without flattened SRT binding");
					EmitAssignment(inst, "0u");
				} else if (!slot || *slot >= program.srt_reads.size()) {
					Unsupported(inst, "SRT read outside the flattened read table");
					EmitAssignment(inst, "0u");
				} else {
					EmitAssignment(inst, "ab.flattened_srt[" + U32Literal(*slot) + "]");
				}
				return;
			}
			case IR::ValueOpcode::CompositeConstructU32x2:
				EmitAssignment(inst, "uint2(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
				return;
			case IR::ValueOpcode::CompositeConstructU32x3:
				EmitAssignment(inst, "uint3(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ", " +
				                        Expr(inst.Arg(2)) + ")");
				return;
			case IR::ValueOpcode::CompositeConstructU32x4:
				EmitAssignment(inst, "uint4(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ", " +
				                        Expr(inst.Arg(2)) + ", " + Expr(inst.Arg(3)) + ")");
				return;
			case IR::ValueOpcode::CompositeConstructF32x2:
				EmitAssignment(inst, "float2(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
				return;
			case IR::ValueOpcode::CompositeConstructU64:
				EmitAssignment(inst, "(ulong(" + Expr(inst.Arg(0)) + ") | (ulong(" +
				                        Expr(inst.Arg(1)) + ") << 32))");
				return;
			case IR::ValueOpcode::CompositeExtractU32x2:
			case IR::ValueOpcode::CompositeExtractU32x3:
			case IR::ValueOpcode::CompositeExtractU32x4: {
				const auto component = ImmU32(inst.Arg(1));
				if (!component) {
					Unsupported(inst, "non-immediate component");
					EmitAssignment(inst, "0u");
					return;
				}
				EmitAssignment(inst, Expr(inst.Arg(0)) + "." + ComponentName(*component));
				return;
			}
			case IR::ValueOpcode::LaneId:
			case IR::ValueOpcode::Ballot:
			case IR::ValueOpcode::ReadLane:
			case IR::ValueOpcode::WriteLane:
			case IR::ValueOpcode::ReadFirstLane:
			case IR::ValueOpcode::DppMoveU32:
			case IR::ValueOpcode::DppUpdateU32:
			case IR::ValueOpcode::BpermuteU32:
			case IR::ValueOpcode::Permlane16U32:
			case IR::ValueOpcode::SwizzleU32:
				EmitWave(inst);
				return;
            case IR::ValueOpcode::BvhIntersect: {
                const auto* ray=inst.Arg(1).Resolve().TryInstruction();
                if(const char* off=std::getenv("KYTY_METAL_DISABLE_RAYTRACING");off && std::string_view(off)=="1") {
                    if(!ray || ray->NumArgs()<11){Unsupported(inst,"invalid disabled BVH ray");return;}
                    // Diagnostic RT-off path: valid no-hit sentinels, not a
                    // skipped dispatch or fabricated texture. Inactive lanes
                    // remain zero. Game shaders still run the rest of the pass.
                    EmitAssignment(inst,"("+Expr(inst.Arg(2))+" ? (("+Expr(ray->Arg(0))+
                        " & 7u) < 4u ? uint4(0x7f800000u,0x3f800000u,~0u,0u) : uint4(~0u)) : uint4(0u))");
                    return;
                }
                if(!HasDescriptor(IR::DescriptorBindingKind::BdaPagetable) ||
                   !ray || ray->GetOpcode()!=IR::ValueOpcode::MakeImageAddress || ray->NumArgs()<11) {
                    Unsupported(inst,"BVH intersection requires guest page table and eleven ray components");
                    return;
                }
                const auto vec=[&](uint32_t first) {
                    return "as_type<float3>(uint3("+Expr(ray->Arg(first))+", "+
                        Expr(ray->Arg(first+1))+", "+Expr(ray->Arg(first+2))+"))";
                };
                EmitAssignment(inst,"("+Expr(inst.Arg(2))+" ? kyty_bvh_intersect(ab.bda_root, "+
                    Expr(inst.Arg(0))+", "+Expr(ray->Arg(0))+", as_type<float>("+Expr(ray->Arg(1))+"), "+
                    vec(2)+", "+vec(5)+", "+vec(8)+") : uint4(0u))");
                return;
            }
			case IR::ValueOpcode::ImageSampleRaw:
			case IR::ValueOpcode::ImageGatherRaw:
			case IR::ValueOpcode::ImageRead:
			case IR::ValueOpcode::ImageWrite:
			case IR::ValueOpcode::ImageQueryDimensions:
			case IR::ValueOpcode::ImageQueryLod:
				EmitImage(inst);
				return;
			case IR::ValueOpcode::CompositeExtractU64: {
				const auto component = ImmU32(inst.Arg(1));
				if (!component) {
					Unsupported(inst, "non-immediate component");
					EmitAssignment(inst, "0u");
					return;
				}
				EmitAssignment(inst, "uint(" + Expr(inst.Arg(0)) + " >> " +
				                        std::to_string(*component * 32u) + "u)");
				return;
			}
			case IR::ValueOpcode::Reference:
			case IR::ValueOpcode::ReferenceU32:
				// Translation placeholders, no runtime value.
				return;
			case IR::ValueOpcode::ConditionRef: {
				// A guest EXECZ/VCCZ branch tests the whole wave mask, so it is one decision for both emulated halves: ballot the
				// per-lane bit (set where the lane's condition holds) over the two halves, like the SPIR-V backend does.
				const auto kind = inst.Flags<CFG::BranchCondition>();
				if (pair_ && kind != CFG::BranchCondition::ScalarInstruction) {
					if (half_ == 0) {
						const bool zero = kind == CFG::BranchCondition::ExecZero || kind == CFG::BranchCondition::VccZero ||
						                  kind == CFG::BranchCondition::SccZero;
						body << "\t\t{\n\t\t\tconst uint4 kyty_cb = kyty_ballot2(" << ExprHalf(inst.Arg(0), 0) << ", "
						     << ExprHalf(inst.Arg(0), 1) << ");\n"
						     << "\t\t\t" << HalfName(inst, 0) << " = "
						     << (zero ? "((kyty_cb.x & kyty_cb.y) == 0xffffffffu)" : "((kyty_cb.x | kyty_cb.y) != 0u)") << ";\n"
						     << "\t\t\t" << HalfName(inst, 1) << " = " << HalfName(inst, 0) << ";\n\t\t}\n";
					}
					return;
				}
				EmitAssignment(inst, Expr(inst.Arg(0)));
				return;
			}
			case IR::ValueOpcode::BitFieldUExtract:
				EmitAssignment(inst, "(" + Expr(inst.Arg(2)) + " == 0u ? 0u : ((" +
				                        Expr(inst.Arg(0)) + " >> " + Expr(inst.Arg(1)) +
				                        ") & (0xffffffffu >> (32u - " + Expr(inst.Arg(2)) + "))))");
				return;
			case IR::ValueOpcode::BitFieldSExtract:
				EmitAssignment(inst, "(" + Expr(inst.Arg(2)) + " == 0u ? 0u : as_type<uint>((int)(" +
				                        Expr(inst.Arg(0)) + " << (32u - " + Expr(inst.Arg(1)) +
				                        " - " + Expr(inst.Arg(2)) + ")) >> (32u - " +
				                        Expr(inst.Arg(2)) + ")))");
				return;
			case IR::ValueOpcode::BitFieldInsert: {
				const std::string base   = Expr(inst.Arg(0));
				const std::string insert = Expr(inst.Arg(1));
				const std::string offset = Expr(inst.Arg(2));
				const std::string count  = Expr(inst.Arg(3));
				body << "\t\t{\n\t\t\tconst uint kyty_mask = " << count
				     << " == 0u ? 0u : ((0xffffffffu >> (32u - " << count << ")) << " << offset
				     << ");\n\t\t\t" << Name(inst) << " = (" << base << " & ~kyty_mask) | (("
				     << insert << " << " << offset << ") & kyty_mask);\n\t\t}\n";
				return;
			}
			case IR::ValueOpcode::IAddCarry32: {
				const std::string a = Expr(inst.Arg(0));
				const std::string b = Expr(inst.Arg(1));
				body << "\t\t{\n\t\t\tconst uint kyty_sum = " << a << " + " << b
				     << ";\n\t\t\t" << Name(inst) << " = uint2(kyty_sum, kyty_sum < " << a
				     << " ? 1u : 0u);\n\t\t}\n";
				return;
			}
			// Naming follows the IR/SPIR-V backend: ConvertF16F32 narrows an F32 to F16, ConvertF32F16 widens an
			// F16 to F32. (They were swapped here, which turned float colours into half-bit garbage.)
			case IR::ValueOpcode::ConvertF16F32:
				EmitAssignment(inst, "half(" + Expr(inst.Arg(0)) + ")");
				return;
			case IR::ValueOpcode::ConvertF32F16: {
				// Operands may carry the overlapping U16 type (raw half bits) instead of F16.
				const bool half_input = inst.Arg(0).GetType() == IR::Type::F16;
				EmitAssignment(inst, half_input ? "float(" + Expr(inst.Arg(0)) + ")"
				                                : "float(as_type<half>((ushort)(" +
				                                      Expr(inst.Arg(0)) + ")))");
				return;
			}
			// Convert<Dst><Src> naming (as in the translator): BitCastF16U16 reinterprets raw 16 bits as a half,
			// BitCastU16F16 returns a half's raw bits. These two were swapped, so a numeric uint->half conversion
			// replaced the reinterpretation.
			case IR::ValueOpcode::BitCastF16U16: {
				const bool half_input = inst.Arg(0).GetType() == IR::Type::F16;
				EmitAssignment(inst, half_input
				                        ? Expr(inst.Arg(0))
				                        : "as_type<half>((ushort)(" + Expr(inst.Arg(0)) + "))");
				return;
			}
			case IR::ValueOpcode::BitCastU16F16: {
				const bool half_input = inst.Arg(0).GetType() == IR::Type::F16;
				EmitAssignment(inst, half_input
				                        ? "uint(as_type<ushort>(" + Expr(inst.Arg(0)) + "))"
				                        : "(uint)(" + Expr(inst.Arg(0)) + " & 0xffffu)");
				return;
			}
			case IR::ValueOpcode::PackHalf2x16:
				EmitAssignment(inst, "as_type<uint>(half2(" + Expr(inst.Arg(0)) + ".x, " +
				                        Expr(inst.Arg(0)) + ".y))");
				return;
			case IR::ValueOpcode::PackFloat2x16Rtz:
				// Round toward zero (kyty_f16_rtz), not half(): see the preamble.
				EmitAssignment(inst, "(kyty_f16_rtz(" + Expr(inst.Arg(0)) + ") | (kyty_f16_rtz(" +
				                        Expr(inst.Arg(1)) + ") << 16))");
				return;
			case IR::ValueOpcode::PackUnorm2x16:
				EmitAssignment(inst, "pack_float_to_unorm2x16(float2(" + Expr(inst.Arg(0)) +
				                        ".x, " + Expr(inst.Arg(0)) + ".y))");
				return;
			case IR::ValueOpcode::PackSnorm2x16:
				EmitAssignment(inst, "pack_float_to_snorm2x16(float2(" + Expr(inst.Arg(0)) +
				                        ".x, " + Expr(inst.Arg(0)) + ".y))");
				return;
			case IR::ValueOpcode::ReadConstBuffer: {
				const auto& mem = Mem(inst);
				if (mem.planning_only) return;
                if (mem.kind == IR::ResourceKind::IndirectBuffer) {
                    const auto* handle = inst.Arg(0).ResolveInstruction();
                    if (!handle || handle->NumArgs() != 4 || !HasDescriptor(IR::DescriptorBindingKind::BdaPagetable)) {
                        Unsupported(inst, "indirect scalar buffer has no guest address table");
                        EmitAssignment(inst, "0u");
                        return;
                    }
                    EmitAssignment(inst, "kyty_load_scalar_buffer(ab.bda_root, uint4(" +
                        Expr(handle->Arg(0)) + ", " + Expr(handle->Arg(1)) + ", " +
                        Expr(handle->Arg(2)) + ", " + Expr(handle->Arg(3)) + "), ulong(" +
                        Expr(inst.Arg(1)) + " & ~3u) + " + std::to_string(mem.offset & ~3u) + "ul)");
                    return;
                }
				const auto ptr  = BufferPtr(mem.resource);
				if (!ptr) {
					Unsupported(inst, "SRT buffer resource is not bound");
					EmitAssignment(inst, "0u");
					return;
				}
				// Robust access like LoadBuffer: an out-of-range dword reads 0 instead of touching memory
				// past the bound buffer (the index is data-dependent, e.g. a 16-bit table lookup).
				const std::string idx = "((" + Expr(inst.Arg(1)) + " >> 2) + " + U32Literal(mem.offset >> 2) + ")";
				EmitAssignment(inst, "(" + idx + " < (sizes[" + std::to_string(mem.resource) + "] >> 2) ? " +
                                    BufferWordLoad(*ptr, idx) + " : 0u)");
				return;
			}
			case IR::ValueOpcode::LoadAddressU8:
			case IR::ValueOpcode::LoadAddressU16:
			case IR::ValueOpcode::LoadAddressU32: {
				// ResourceTracking evaluates descriptor-chain reads on the CPU and
				// replaces their shader consumers with materialized argument slots.
				if (Mem(inst).planning_only) return;
				const auto& mem = Mem(inst);
				if (!HasDescriptor(IR::DescriptorBindingKind::BdaPagetable) ||
				    (mem.kind != IR::ResourceKind::ScalarAddress && mem.kind != IR::ResourceKind::Flat &&
				     mem.kind != IR::ResourceKind::Global)) {
					Unsupported(inst, "guest address space is not bound");
					return;
				}
				const uint32_t bytes = inst.GetOpcode() == ValueOpcode::LoadAddressU8 ? 1u
				                       : inst.GetOpcode() == ValueOpcode::LoadAddressU16 ? 2u : 4u;
				const auto load = "kyty_load_guest(ab.bda_root, " + GuestAddress(inst, mem) + ", " + std::to_string(bytes) + "u)";
				EmitAssignment(inst, mem.kind == IR::ResourceKind::ScalarAddress ? load
				    : "(" + Expr(inst.Arg(3)) + " ? " + load + " : 0u)");
				return;
			}
			case IR::ValueOpcode::LoadBufferU8:
			case IR::ValueOpcode::LoadBufferU16: {
				const auto& mem = Mem(inst);
				const auto ptr = BufferPtr(mem.resource);
				if (!ptr || mem.kind != IR::ResourceKind::Buffer || !BufferAddressable(mem.resource) || mem.formatted) {
					Unsupported(inst, "subword buffer load layout");
					EmitAssignment(inst, "0u");
					return;
				}
				const uint32_t bytes = inst.GetOpcode() == IR::ValueOpcode::LoadBufferU8 ? 1u : 2u;
				const auto offset = BufferByte(inst, mem, program.info.buffers[mem.resource].packed_stride);
				const auto limit = "sizes[" + std::to_string(mem.resource) + "]";
				const std::string pointer = "((device const uchar*)" + *ptr + ")";
				// Byte reads also handle unaligned addresses and a final halfword at
				// the buffer boundary, without loading a dword beyond the descriptor.
				std::string value = "uint(" + pointer + "[" + offset + "])";
				if (bytes == 2) value = "(" + value + " | (uint(" + pointer + "[" + offset + " + 1u]) << 8u))";
				EmitAssignment(inst, "(" + offset + " <= " + limit + " && " + U32Literal(bytes) +
				                        " <= " + limit + " - " + offset + " ? " + value + " : 0u)");
				return;
			}
			case IR::ValueOpcode::LoadBufferU32:
			case IR::ValueOpcode::LoadBufferU32x2:
			case IR::ValueOpcode::LoadBufferU32x3:
			case IR::ValueOpcode::LoadBufferU32x4: {
				const auto& mem = Mem(inst);
				const auto  ptr = BufferPtr(mem.resource);
                if (mem.kind == IR::ResourceKind::IndirectBuffer && !mem.formatted && !mem.typed) {
                    const auto* handle = inst.Arg(0).ResolveInstruction();
                    if (!handle || handle->NumArgs() != 4 || !HasDescriptor(IR::DescriptorBindingKind::BdaPagetable)) {
                        Unsupported(inst,"indirect raw buffer has no guest address table");
                        return;
                    }
                    const uint32_t count = IR::BufferComponentCount(inst.GetOpcode());
                    const std::string desc = "uint4(" + Expr(handle->Arg(0)) + ", " + Expr(handle->Arg(1)) + ", " +
                        Expr(handle->Arg(2)) + ", " + Expr(handle->Arg(3)) + ")";
                    const std::string args = desc + ", " + Expr(inst.Arg(1)) + ", " + Expr(inst.Arg(2)) + ", " +
                        Expr(inst.Arg(3)) + ", " + LaneIdExpr() + ", ";
                    std::string result = count == 1 ? "" : "uint" + std::to_string(count) + "(";
                    for (uint32_t i=0; i<count; ++i) {
                        if (i) result += ", ";
                        result += "(" + Expr(inst.Arg(inst.NumArgs()-1)) + " ? kyty_load_indirect_buffer(ab.bda_root, " + args +
                            U32Literal(mem.offset + i*4u) + ") : 0u)";
                    }
                    if (count > 1) result += ")";
                    EmitAssignment(inst,result);
                    return;
                }
                if (!ptr || mem.kind != IR::ResourceKind::Buffer ||
                    (!BufferAddressable(mem.resource) && mem.formatted)) {
                    Unsupported(inst, "unsupported raw/formatted buffer layout");
					EmitAssignment(inst, "0");
					return;
				}
				const uint32_t packed = program.info.buffers[mem.resource].packed_stride;
				if (mem.formatted) {
					const auto format =
					    mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
					              : program.info.buffers[mem.resource].descriptor_format;
					const auto format_info = Format::GetFormatInfo(format);
					if (format_info.type == Format::ComponentType::Unknown) {
						Unsupported(inst, "unknown buffer format");
						EmitAssignment(inst, "0");
						return;
					}
					const uint32_t count =
					    inst.GetOpcode() == IR::ValueOpcode::LoadBufferU32     ? 1u
					    : inst.GetOpcode() == IR::ValueOpcode::LoadBufferU32x2 ? 2u
					    : inst.GetOpcode() == IR::ValueOpcode::LoadBufferU32x3 ? 3u
					                                                           : 4u;
					std::string values[4];
					for (uint32_t index = 0; index < 4; ++index) {
						values[index] =
						    index < count
						        ? FormattedComponentExpr(inst, mem, format_info, index, *ptr, packed)
						        : "0u";
					}
					std::string result;
					switch (count) {
						case 1u: result = values[0]; break;
						case 2u: result = "uint2(" + values[0] + ", " + values[1] + ")"; break;
						case 3u:
							result = "uint3(" + values[0] + ", " + values[1] + ", " + values[2] + ")";
							break;
						default:
							result = "uint4(" + values[0] + ", " + values[1] + ", " + values[2] +
							         ", " + values[3] + ")";
							break;
					}
					EmitAssignment(inst, result);
					return;
				}
				const std::string d = BufferDword(inst, mem, packed);
				const std::string n = "(sizes[" + std::to_string(mem.resource) + "] >> 2)";
				const uint32_t count = inst.GetOpcode() == ValueOpcode::LoadBufferU32 ? 1u
				    : inst.GetOpcode() == ValueOpcode::LoadBufferU32x2 ? 2u
				    : inst.GetOpcode() == ValueOpcode::LoadBufferU32x3 ? 3u : 4u;
                if(vector_raw_reads_ && CanVectorRawRead(inst)) {
                    EmitAssignment(inst,"kyty_read_words"+std::to_string(count)+"("+*ptr+", "+d+", "+n+", "+Expr(inst.Arg(inst.NumArgs()-1))+")");
                    return;
                }
				std::string result = count == 1 ? "" : "uint" + std::to_string(count) + "(";
				for (uint32_t i = 0; i < count; ++i) {
					if (i != 0) result += ", ";
					const auto component = std::to_string(i) + "u";
                    if ((packed & (1u << 14u)) && (packed & 0x3fffu)) {
                        const auto index = "(" + BufferByte(inst,mem,packed,i*4u) + " >> 2u)";
                        result += "(" + Expr(inst.Arg(inst.NumArgs()-1)) + " && " + index + " < " + n +
                            " ? " + BufferWordLoad(*ptr, index) + " : 0u)";
                    } else {
					result += "(" + Expr(inst.Arg(inst.NumArgs() - 1)) + " && " + d + " < " + n + " && " + component + " < " + n + " - " + d +
					          " ? " + BufferWordLoad(*ptr, d + " + " + component) + " : 0u)";
                    }
				}
				if (count > 1) result += ")";
				EmitAssignment(inst, result);
				return;
			}
			case IR::ValueOpcode::BufferAtomicSwap32:
			case IR::ValueOpcode::BufferAtomicCmpSwap32:
			case IR::ValueOpcode::BufferAtomicIAdd32:
			case IR::ValueOpcode::BufferAtomicISub32:
			case IR::ValueOpcode::BufferAtomicAnd32:
			case IR::ValueOpcode::BufferAtomicOr32:
			case IR::ValueOpcode::BufferAtomicXor32:
			case IR::ValueOpcode::BufferAtomicUMin32:
			case IR::ValueOpcode::BufferAtomicUMax32:
			case IR::ValueOpcode::BufferAtomicSMin32:
			case IR::ValueOpcode::BufferAtomicSMax32:
			case IR::ValueOpcode::BufferAtomicFMin32:
			case IR::ValueOpcode::BufferAtomicFMax32: {
				// 32-bit device atomics on a storage buffer: the result is the old value. Lanes whose
				// condition is false or whose index is past the buffer end contribute 0 and do not write.
				// Operands follow the SPIR-V EmitAtomicOperation convention: value at NumArgs-2 (CmpSwap:
				// desired at NumArgs-3, comparator at NumArgs-2), condition last.
				const auto& mem = Mem(inst);
				const auto  ptr = BufferPtr(mem.resource);
                // Raw DWORD atomics use the same per-element stride swizzle as
                // raw loads. BufferDword already computes the exact address;
                // formatted or dynamically selected descriptors still require
                // separate lowering and must not be silently accepted.
                if (!ptr || mem.kind != IR::ResourceKind::Buffer || mem.resource >= program.info.buffers.size() ||
                    mem.formatted || mem.typed) {
                    const auto packed = mem.resource < program.info.buffers.size() ?
                        program.info.buffers[mem.resource].packed_stride : 0u;
                    const auto reason = "buffer atomic kind=" + std::to_string(static_cast<uint32_t>(mem.kind)) +
                        " resource=" + std::to_string(mem.resource) + " stride=" + std::to_string(packed) +
                        " formatted=" + std::to_string(mem.formatted) + " typed=" + std::to_string(mem.typed);
                    Unsupported(inst, reason.c_str());
					return;
				}
				const auto op = inst.GetOpcode();
				const std::string d = BufferDword(inst, mem, program.info.buffers[mem.resource].packed_stride);
				const std::string cond = Expr(inst.Arg(inst.NumArgs() - 1));
				const std::string n    = "(sizes[" + std::to_string(mem.resource) + "] >> 2)";
				const bool signed_op = op == IR::ValueOpcode::BufferAtomicSMin32 || op == IR::ValueOpcode::BufferAtomicSMax32;
				const std::string elem = "&" + *ptr + "[" + d + "]";
				body << "\t\t" << Name(inst) << " = 0u;\n";
				body << "\t\tif (" << cond << " && " << d << " < " << n << ") {\n";
				if (op == IR::ValueOpcode::BufferAtomicCmpSwap32) {
					const std::string desired    = Expr(inst.Arg(inst.NumArgs() - 3));
					const std::string comparator = Expr(inst.Arg(inst.NumArgs() - 2));
					body << "\t\t\t{\n\t\t\t\tuint kyty_exp = " << comparator << ";\n"
                         << "\t\t\t\twhile (!atomic_compare_exchange_weak_explicit((" << BufferAtomicType() << ")" << elem
                         << ", &kyty_exp, " << desired << ", memory_order_relaxed, memory_order_relaxed) && kyty_exp == " << comparator << ") {}\n"
					     << "\t\t\t\t" << Name(inst) << " = kyty_exp;\n\t\t\t}\n";
				} else if (op == IR::ValueOpcode::BufferAtomicFMin32 || op == IR::ValueOpcode::BufferAtomicFMax32) {
					// Compare float encodings as integers to preserve NaNs and signed zero
					// with Metal fast math enabled. Like the SPIR-V path, unordered or
					// equal operands keep the existing value.
					const char comparison = op == IR::ValueOpcode::BufferAtomicFMax32 ? '>' : '<';
					body << "\t\t\t" << BufferAtomicType() << " atomic_word = (" << BufferAtomicType() << ")" << elem << ";\n"
					     << "\t\t\tconst uint operand = " << Expr(inst.Arg(inst.NumArgs() - 2)) << ";\n"
					     << "\t\t\tconst uint operand_key = operand ^ ((operand >> 31u) != 0u ? 0xffffffffu : 0x80000000u);\n"
					     << "\t\t\tuint old = atomic_load_explicit(atomic_word, memory_order_relaxed);\n"
					     << "\t\t\tdo {\n"
					     << "\t\t\t\tconst uint old_key = old ^ ((old >> 31u) != 0u ? 0xffffffffu : 0x80000000u);\n"
					     << "\t\t\t\tconst bool ordered = (operand & 0x7fffffffu) <= 0x7f800000u && (old & 0x7fffffffu) <= 0x7f800000u;\n"
					     << "\t\t\t\tconst bool both_zero = ((operand | old) & 0x7fffffffu) == 0u;\n"
					     << "\t\t\t\tif (!ordered || both_zero || !(operand_key " << comparison << " old_key)) break;\n"
					     << "\t\t\t} while (!atomic_compare_exchange_weak_explicit(atomic_word, &old, operand, memory_order_relaxed, memory_order_relaxed));\n"
					     << "\t\t\t" << Name(inst) << " = old;\n";
				} else {
					const std::string value = Expr(inst.Arg(inst.NumArgs() - 2));
					const char* fn = "atomic_fetch_add_explicit";
					switch (op) {
						case IR::ValueOpcode::BufferAtomicSwap32: fn = "atomic_exchange_explicit"; break;
						case IR::ValueOpcode::BufferAtomicISub32: fn = "atomic_fetch_sub_explicit"; break;
						case IR::ValueOpcode::BufferAtomicAnd32: fn = "atomic_fetch_and_explicit"; break;
						case IR::ValueOpcode::BufferAtomicOr32: fn = "atomic_fetch_or_explicit"; break;
						case IR::ValueOpcode::BufferAtomicXor32: fn = "atomic_fetch_xor_explicit"; break;
						case IR::ValueOpcode::BufferAtomicUMin32:
						case IR::ValueOpcode::BufferAtomicSMin32: fn = "atomic_fetch_min_explicit"; break;
						case IR::ValueOpcode::BufferAtomicUMax32:
						case IR::ValueOpcode::BufferAtomicSMax32: fn = "atomic_fetch_max_explicit"; break;
						default: break;
					}
					const std::string ptr_type = BufferAtomicType(signed_op);
					const std::string arg = signed_op ? "(int)" + value : value;
					body << "\t\t\t" << Name(inst) << " = " << (signed_op ? "as_type<uint>(" : "(") << fn << "((" << ptr_type
					     << ")" << elem << ", " << arg << ", memory_order_relaxed));\n";
				}
				body << "\t\t}\n";
				return;
			}
			case IR::ValueOpcode::StoreBufferU32:
			case IR::ValueOpcode::StoreBufferU32x2:
			case IR::ValueOpcode::StoreBufferU32x3:
			case IR::ValueOpcode::StoreBufferU32x4: {
				const auto& mem = Mem(inst);
				const auto  ptr = BufferPtr(mem.resource);
				if (mem.formatted && ptr && mem.kind == IR::ResourceKind::Buffer && BufferAddressable(mem.resource) &&
				    EmitFormattedStore(inst, mem, *ptr, program.info.buffers[mem.resource].packed_stride)) return;
				// Untyped formatted store with a 32-bit descriptor format (UInt/SInt/Float): no conversion, so
				// it is a plain dword store (same as the SPIR-V path). Other formatted stores stay unsupported.
				const auto store_op = inst.GetOpcode();
				const bool raw_formatted_dword = mem.formatted && !mem.typed &&
				    (store_op == IR::ValueOpcode::StoreBufferU32 || store_op == IR::ValueOpcode::StoreBufferU32x2 ||
				     store_op == IR::ValueOpcode::StoreBufferU32x3 || store_op == IR::ValueOpcode::StoreBufferU32x4) &&
				    mem.resource < program.info.buffers.size() &&
				    IsRaw32BitFormat(program.info.buffers[mem.resource].descriptor_format);
				const bool half4_store = mem.formatted && !mem.typed && store_op == IR::ValueOpcode::StoreBufferU32x4 &&
				    mem.resource < program.info.buffers.size() &&
				    program.info.buffers[mem.resource].descriptor_format == Prospero::BufferFormat::k16_16_16_16Float;
				if (!ptr || mem.kind != IR::ResourceKind::Buffer ||
				    !BufferAddressable(mem.resource) || (mem.formatted && !raw_formatted_dword && !half4_store)) {
					const std::string reason = "formatted/swizzled buffer store (data_format=" + std::to_string(mem.data_format) +
					                           " number_format=" + std::to_string(mem.number_format) + " typed=" + std::to_string(mem.typed) +
					                           " desc_format=" + std::to_string(mem.resource < program.info.buffers.size() ?
					                               static_cast<uint32_t>(program.info.buffers[mem.resource].descriptor_format) : 9999u) + ")";
					Unsupported(inst, reason.c_str());
					return;
				}
				const std::string d = BufferDword(inst, mem, program.info.buffers[mem.resource].packed_stride);
				const std::string n = "(sizes[" + std::to_string(mem.resource) + "] >> 2)";
				const std::string value = Expr(inst.Arg(inst.NumArgs() - 2));
				const uint32_t count = half4_store ? 2u : store_op == ValueOpcode::StoreBufferU32 ? 1u
				    : store_op == ValueOpcode::StoreBufferU32x2 ? 2u : store_op == ValueOpcode::StoreBufferU32x3 ? 3u : 4u;
				body << "\t\tif (" << Expr(inst.Arg(inst.NumArgs() - 1)) << ") {\n";
				for (uint32_t i = 0; i < count; ++i) {
					std::string component = value;
					if (half4_store) {
						component = "as_type<uint>(half2(as_type<float>(" + value + "." + ComponentName(i * 2) +
						    "), as_type<float>(" + value + "." + ComponentName(i * 2 + 1) + ")))";
					} else if (count > 1) component += "." + std::string(ComponentName(i));
					body << "\t\t\tif (" << d << " < " << n << " && " << i << "u < " << n << " - " << d << ") "
					     << BufferWordStore(*ptr, d + " + " + std::to_string(i) + "u", component) << ";\n";
				}
				body << "\t\t}\n";
				return;
			}
            case IR::ValueOpcode::SharedAtomicFMin32:
            case IR::ValueOpcode::SharedAtomicFMax32: {
                const auto& mem = Mem(inst);
                const bool compute = program.stage == ShaderType::Compute;
                const bool gds = GdsMem(mem);
                const std::string d = "(" + LdsByte(inst,mem) + " >> 2)";
                const std::string slot = gds ? "ab.gds[" + d + "]" : "kyty_lds[" + d + "]";
                const std::string space = gds || UsesDeviceLds() ? "device" : "threadgroup";
                const std::string data = Expr(inst.Arg(1)), compare = Expr(inst.Arg(2));
                const std::string limit = std::to_string(gds ? kMslGdsDwords : LdsDwords()) + "u";
                const bool maximum = inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMax32;
                const std::string predicate = maximum ? "kyty_f32_ordered_less(kyty_old, " + compare + ")" :
                    "kyty_f32_ordered_less(" + compare + ", kyty_old)";
                body << "\t\tif (" << Expr(inst.Arg(3)) << " && " << d << " < " << limit << ") {\n";
                if (compute) {
                    body << "\t\t\t" << space << " atomic_uint* kyty_p = (" << space << " atomic_uint*)&" << slot << ";\n"
                         << "\t\t\tuint kyty_old = atomic_load_explicit(kyty_p, memory_order_relaxed);\n"
                         << "\t\t\twhile (" << predicate << " && !atomic_compare_exchange_weak_explicit(kyty_p, &kyty_old, " << data
                         << ", memory_order_relaxed, memory_order_relaxed)) {}\n";
                } else {
                    body << "\t\t\tuint kyty_old = " << slot << ";\n"
                         << "\t\t\tif (" << predicate << ") " << slot << " = " << data << ";\n";
                }
                body << "\t\t}\n";
                return;
            }
			case IR::ValueOpcode::SharedAtomicSwap32:
			case IR::ValueOpcode::SharedAtomicIAdd32:
			case IR::ValueOpcode::SharedAtomicISub32:
			case IR::ValueOpcode::SharedAtomicAnd32:
			case IR::ValueOpcode::SharedAtomicOr32:
			case IR::ValueOpcode::SharedAtomicXor32:
			case IR::ValueOpcode::SharedAtomicUMin32:
			case IR::ValueOpcode::SharedAtomicUMax32:
			case IR::ValueOpcode::SharedAtomicSMin32:
			case IR::ValueOpcode::SharedAtomicSMax32:
			case IR::ValueOpcode::SharedAtomicInc32:
			case IR::ValueOpcode::SharedAtomicDec32: {
				// LDS atomic: the result is the old dword. Lanes with a false condition or an index past the LDS
				// array contribute 0 and do not write (same guard as the SPIR-V EmitAtomicAccess path).
				const auto& mem   = Mem(inst);
				const auto  op    = inst.GetOpcode();
				const bool  compute = program.stage == ShaderType::Compute;
				const bool  gds   = GdsMem(mem);
				const std::string limit = std::to_string(gds ? kMslGdsDwords : LdsDwords()) + "u";
				const std::string d     = "(" + LdsByte(inst, mem) + " >> 2)";
				const std::string value = Expr(inst.Arg(inst.NumArgs() - 2));
				const std::string cond  = Expr(inst.Arg(inst.NumArgs() - 1));
				const std::string space = gds || UsesDeviceLds() ? "device" : "threadgroup";
				const std::string slot  = gds ? "ab.gds[" + d + "]" : "kyty_lds[" + d + "]";
				body << "\t\t" << Name(inst) << " = 0u;\n";
				body << "\t\tif (" << cond << " && " << d << " < " << limit << ") {\n";
				if (!compute) {
					// Non-kernel stages use a per-thread array: plain read-modify-write, no atomics.
					body << "\t\t\t{\n\t\t\t\tconst uint kyty_old = kyty_lds[" << d << "];\n"
					     << "\t\t\t\tkyty_lds[" << d << "] = " << SharedAtomicNew(op, "kyty_old", value) << ";\n"
					     << "\t\t\t\t" << Name(inst) << " = kyty_old;\n\t\t\t}\n";
				} else if (op == IR::ValueOpcode::SharedAtomicInc32 || op == IR::ValueOpcode::SharedAtomicDec32) {
					// No native MSL atomic for the wrapping inc/dec: CAS loop on the threadgroup dword.
					body << "\t\t\t{\n\t\t\t\t" << space << " atomic_uint* kyty_p = (" << space << " atomic_uint*)&" << slot << ";\n"
					     << "\t\t\t\tuint kyty_old = atomic_load_explicit(kyty_p, memory_order_relaxed);\n"
					     << "\t\t\t\twhile (!atomic_compare_exchange_weak_explicit(kyty_p, &kyty_old, "
					     << SharedAtomicNew(op, "kyty_old", value) << ", memory_order_relaxed, memory_order_relaxed)) {}\n"
					     << "\t\t\t\t" << Name(inst) << " = kyty_old;\n\t\t\t}\n";
				} else {
					std::string call;
					const char* fn = "atomic_fetch_add_explicit";
					std::string arg = value;
					std::string ptr_type = space + " atomic_uint*";
					switch (op) {
						case IR::ValueOpcode::SharedAtomicSwap32: fn = "atomic_exchange_explicit"; break;
						case IR::ValueOpcode::SharedAtomicIAdd32: fn = "atomic_fetch_add_explicit"; break;
						case IR::ValueOpcode::SharedAtomicISub32: fn = "atomic_fetch_sub_explicit"; break;
						case IR::ValueOpcode::SharedAtomicAnd32: fn = "atomic_fetch_and_explicit"; break;
						case IR::ValueOpcode::SharedAtomicOr32: fn = "atomic_fetch_or_explicit"; break;
						case IR::ValueOpcode::SharedAtomicXor32: fn = "atomic_fetch_xor_explicit"; break;
						case IR::ValueOpcode::SharedAtomicUMin32: fn = "atomic_fetch_min_explicit"; break;
						case IR::ValueOpcode::SharedAtomicUMax32: fn = "atomic_fetch_max_explicit"; break;
						case IR::ValueOpcode::SharedAtomicSMin32:
							fn = "atomic_fetch_min_explicit"; ptr_type = space + " atomic_int*";
							arg = "(int)" + value;
							break;
						default:
							fn = "atomic_fetch_max_explicit"; ptr_type = space + " atomic_int*";
							arg = "(int)" + value;
							break;
					}
					call = std::string(fn) + "((" + ptr_type + ")&" + slot + ", " + arg + ", memory_order_relaxed)";
					const bool signed_result = ptr_type == space + " atomic_int*";
					body << "\t\t\t" << Name(inst) << " = " << (signed_result ? "as_type<uint>(" : "(")
					     << call << ");\n";
				}
				body << "\t\t}\n";
				return;
			}
			case IR::ValueOpcode::DataAppend:
			case IR::ValueOpcode::DataConsume: {
				// ds_append / ds_consume: one counter update per wave. The lowest active lane adds (or subtracts) the number of
				// active lanes to the counter dword and every lane receives the old value (as in the SPIR-V lowering).
				if (pair_ && half_ == 1) return; // half 0 emits the whole wave's update and both results
				const auto& mem = Mem(inst);
				const bool append = inst.GetOpcode() == IR::ValueOpcode::DataAppend;
				const bool gds = mem.kind == IR::ResourceKind::Gds;
				// Global GDS remains experimental. Local LDS counters do not need a
				// device buffer and must not be disabled by the unrelated GDS gate.
				const bool s_gds_on = MslGdsEnabled();
				if ((gds && !s_gds_on) || program.stage != ShaderType::Compute || (!gds && mem.kind != IR::ResourceKind::Lds)) {
					Unsupported(inst, gds && !s_gds_on ? "GDS counter disabled (KYTY_MSL_GDS=1 opts in)" :
					                                  "DataAppend/Consume outside compute GDS/LDS");
					body << "\t\t" << Name(inst) << " = 0u;\n";
					return;
				}
				const std::string off = U32Literal(mem.offset & 0xfffcu);
				body << "\t\t{\n";
				if (gds) {
					body << "\t\t\tconst uint kyty_m0 = " << Expr(inst.Arg(0)) << ";\n"
					     << "\t\t\tconst uint kyty_base = kyty_m0 >> 16u;\n"
					     << "\t\t\tconst uint kyty_size = kyty_m0 & 0xffffu;\n"
					     << "\t\t\tconst uint kyty_idx = (kyty_base + " << off << ") >> 2;\n"
					     << "\t\t\tconst bool kyty_ok = (" << off << " + 3u) < kyty_size && (kyty_base + kyty_size) <= 0xc000u;\n";
				} else {
					body << "\t\t\tconst uint kyty_idx = " << off << " >> 2;\n"
					     << "\t\t\tconst bool kyty_ok = kyty_idx < " << LdsDwords() << "u;\n";
				}
				const std::string ballot_expr = pair_ ? "kyty_ballot2(" + ExprHalf(inst.Arg(1), 0) + ", " + ExprHalf(inst.Arg(1), 1) + ")"
				                                      : "kyty_ballot(" + Expr(inst.Arg(1)) + ")";
				body << "\t\t\tconst uint4 kyty_b = " << ballot_expr << ";\n"
				     << "\t\t\tconst uint kyty_cnt = popcount(kyty_b.x) + popcount(kyty_b.y);\n"
				     << "\t\t\tconst uint kyty_first = kyty_b.x != 0u ? ctz(kyty_b.x) : 32u + ctz(kyty_b.y);\n"
				     << "\t\t\tuint kyty_old = 0u;\n"
				     << "\t\t\tif ((lane & 31u) == (kyty_first & 31u) && kyty_cnt != 0u && kyty_ok) {\n"
				     << "\t\t\t\tkyty_old = atomic_fetch_" << (append ? "add" : "sub") << "_explicit("
				     << (gds ? "&ab.gds[kyty_idx]" : UsesDeviceLds() ?
			                                      "(device atomic_uint*)&kyty_lds[kyty_idx]" :
			                                      "(threadgroup atomic_uint*)&kyty_lds[kyty_idx]")
				     << ", kyty_cnt, memory_order_relaxed);\n"
				     << "\t\t\t}\n"
				     << "\t\t\t" << Name(inst) << " = simd_shuffle(kyty_old, kyty_first & 31u);\n";
				if (pair_) body << "\t\t\t" << HalfName(inst, 1) << " = " << HalfName(inst, 0) << ";\n";
				body << "\t\t}\n";
				return;
			}
			case IR::ValueOpcode::LoadSharedU8:
			case IR::ValueOpcode::LoadSharedU16:
			case IR::ValueOpcode::LoadSharedU32:
			case IR::ValueOpcode::LoadSharedU32x2:
			case IR::ValueOpcode::LoadSharedU32x3:
			case IR::ValueOpcode::LoadSharedU32x4: {
				const auto& mem  = Mem(inst);
				const auto  byte = LdsByte(inst, mem);
				const auto  d    = "(" + byte + " >> 2)";
				const auto count = IR::SharedComponentCount(inst.GetOpcode());
				const bool gds   = GdsMem(mem);
				const auto n = std::to_string(gds ? kMslGdsDwords : LdsDwords()) + "u";
				std::string result = count == 1 ? "" : "uint" + std::to_string(count) + "(";
				for (uint32_t i=0;i<count;++i) {
					if (i) result += ", ";
					std::string value = gds ? "atomic_load_explicit(&ab.gds[" + d + " + " + std::to_string(i) + "u], memory_order_relaxed)"
					                        : "kyty_lds[" + d + " + " + std::to_string(i) + "u]";
					if (inst.GetOpcode()==ValueOpcode::LoadSharedU8) value="(("+value+" >> (("+byte+" & 3u)*8u)) & 0xffu)";
					if (inst.GetOpcode()==ValueOpcode::LoadSharedU16) value="(("+value+" >> (("+byte+" & 2u)*8u)) & 0xffffu)";
					result += "(" + Expr(inst.Arg(inst.NumArgs()-1)) + " && " + d + " < " + n + " && " + std::to_string(i) +
					    "u < " + n + " - " + d + " ? " + value + " : 0u)";
				}
				if (count>1) result+=")";
				// KYTY_LDS_SYNC=1 (experiment): a wave64 workgroup is two 32-wide host simdgroups that do not run in lockstep, so LDS
				// handed from one half to the other needs a barrier the RDNA code (one wave, no s_barrier) never had.
				if (LdsSyncEnabled() && program.stage == ShaderType::Compute) body << (UsesDeviceLds() ? "\t\tthreadgroup_barrier(mem_flags::mem_device);\n" :
			                          "\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n");
				EmitAssignment(inst,result);
				return;
			}
			case IR::ValueOpcode::WriteSharedU8:
			case IR::ValueOpcode::WriteSharedU16:
			case IR::ValueOpcode::WriteSharedU32:
			case IR::ValueOpcode::WriteSharedU32x2:
			case IR::ValueOpcode::WriteSharedU32x3:
			case IR::ValueOpcode::WriteSharedU32x4: {
				const auto& mem   = Mem(inst);
				const auto  byte  = LdsByte(inst, mem);
				const auto  d     = "(" + byte + " >> 2)";
				const auto  count = IR::SharedComponentCount(inst.GetOpcode());
				if (GdsMem(mem)) {
					// Sub-dword GDS writes clear and then set their bits (two atomics; GDS bytes are not written concurrently).
					const auto op = inst.GetOpcode();
					body << "\t\tif (" << Expr(inst.Arg(inst.NumArgs()-1)) << " && " << d << " < " << kMslGdsDwords << "u) {\n";
					if (op == IR::ValueOpcode::WriteSharedU8 || op == IR::ValueOpcode::WriteSharedU16) {
						const char* mask = op == IR::ValueOpcode::WriteSharedU8 ? "0xffu" : "0xffffu";
						body << "\t\t\tconst uint kyty_shift = (" << byte << " & " << (op == IR::ValueOpcode::WriteSharedU8 ? "3u" : "2u")
						     << ") * 8u;\n"
						     << "\t\t\tatomic_fetch_and_explicit(&ab.gds[" << d << "], ~(" << mask << " << kyty_shift), memory_order_relaxed);\n"
						     << "\t\t\tatomic_fetch_or_explicit(&ab.gds[" << d << "], (" << Expr(inst.Arg(1)) << " & " << mask
						     << ") << kyty_shift, memory_order_relaxed);\n";
					} else {
						for (uint32_t i = 0; i < count; ++i) {
							body << "\t\t\tif (" << i << "u < " << kMslGdsDwords << "u - " << d << ") atomic_store_explicit(&ab.gds[" << d
							     << " + " << i << "u], " << Expr(inst.Arg(1 + i)) << ", memory_order_relaxed);\n";
						}
					}
					body << "\t\t}\n";
					return;
				}
				body << "\t\tif (" << Expr(inst.Arg(inst.NumArgs()-1)) << " && " << d << " < " << LdsDwords() << "u) {\n";
				if (inst.GetOpcode() == IR::ValueOpcode::WriteSharedU8) {
					body << "\t\t\tconst uint kyty_shift = (" << byte << " & 3u) * 8u;\n"
					     << "\t\t\tkyty_lds[" << d << "] = (kyty_lds[" << d
					     << "] & ~(0xffu << kyty_shift)) | ((" << Expr(inst.Arg(1))
					     << " & 0xffu) << kyty_shift);\n";
				} else if (inst.GetOpcode() == IR::ValueOpcode::WriteSharedU16) {
					body << "\t\t\tconst uint kyty_shift = (" << byte << " & 2u) * 8u;\n"
					     << "\t\t\tkyty_lds[" << d << "] = (kyty_lds[" << d
					     << "] & ~(0xffffu << kyty_shift)) | ((" << Expr(inst.Arg(1))
					     << " & 0xffffu) << kyty_shift);\n";
				} else {
					for (uint32_t i = 0; i < count; ++i) {
						body << "\t\t\tif (" << i << "u < " << LdsDwords() << "u - " << d << ") kyty_lds[" << d << " + " << i << "u] = " << Expr(inst.Arg(1 + i))
						     << ";\n";
					}
				}
				body << "\t\t}\n";
				if (LdsSyncEnabled() && program.stage == ShaderType::Compute) body << (UsesDeviceLds() ? "\t\tthreadgroup_barrier(mem_flags::mem_device);\n" :
			                          "\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n");
				return;
			}
			default: EmitAlu(inst); return;
		}
	}

	std::string Emit();
};

void Emitter::EmitAlu(const Inst& inst) {
	switch (inst.GetOpcode()) {
		case IR::ValueOpcode::IAdd32: EmitAssignment(inst, Binary(inst, "+")); return;
		case IR::ValueOpcode::ISub32: EmitAssignment(inst, Binary(inst, "-")); return;
		case IR::ValueOpcode::IMul32: EmitAssignment(inst, Binary(inst, "*")); return;
		case IR::ValueOpcode::UDiv32: EmitAssignment(inst, Binary(inst, "/")); return;
		case IR::ValueOpcode::BitwiseAnd64:
		case IR::ValueOpcode::BitwiseAnd32: EmitAssignment(inst, Binary(inst, "&")); return;
		case IR::ValueOpcode::BitwiseOr32: EmitAssignment(inst, Binary(inst, "|")); return;
		case IR::ValueOpcode::BitwiseXor32: EmitAssignment(inst, Binary(inst, "^")); return;
		case IR::ValueOpcode::ShiftLeftLogical32: EmitAssignment(inst, Binary(inst, "<<")); return;
		case IR::ValueOpcode::ShiftLeftLogical64:
			EmitAssignment(inst, "(" + Expr(inst.Arg(0)) + " << (" + Expr(inst.Arg(1)) + " & 63u))"); return;
		case IR::ValueOpcode::ShiftRightLogical64:
			EmitAssignment(inst, "(" + Expr(inst.Arg(0)) + " >> (" + Expr(inst.Arg(1)) + " & 63u))"); return;
		case IR::ValueOpcode::ShiftRightArithmetic64:
			EmitAssignment(inst, "ulong(long(" + Expr(inst.Arg(0)) + ") >> (" + Expr(inst.Arg(1)) + " & 63u))"); return;
		case IR::ValueOpcode::ShiftRightLogical32: EmitAssignment(inst, Binary(inst, ">>")); return;
		case IR::ValueOpcode::ShiftRightArithmetic32:
			EmitAssignment(inst, "(uint)((int)" + Expr(inst.Arg(0)) + " >> (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::BitwiseNot32: EmitAssignment(inst, "(~" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::IAbs32:
			EmitAssignment(inst, "abs((int)" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::SMin32:
			EmitAssignment(inst, "min((int)" + Expr(inst.Arg(0)) + ", (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::UMin32:
			EmitAssignment(inst, "min(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::SMax32:
			EmitAssignment(inst, "max((int)" + Expr(inst.Arg(0)) + ", (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::UMax32:
			EmitAssignment(inst, "max(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::SelectU32:
			EmitAssignment(inst, "(" + Expr(inst.Arg(0)) + " ? " + Expr(inst.Arg(1)) + " : " +
			                        Expr(inst.Arg(2)) + ")");
			return;
		case IR::ValueOpcode::SelectF32:
			EmitAssignment(inst, "(" + Expr(inst.Arg(0)) + " ? " + Expr(inst.Arg(1)) + " : " +
			                        Expr(inst.Arg(2)) + ")");
			return;
		case IR::ValueOpcode::SelectU1:
			EmitAssignment(inst, "(" + Expr(inst.Arg(0)) + " ? " + Expr(inst.Arg(1)) + " : " +
			                        Expr(inst.Arg(2)) + ")");
			return;
		case IR::ValueOpcode::LogicalOr: EmitAssignment(inst, Binary(inst, "||")); return;
		case IR::ValueOpcode::LogicalAnd: EmitAssignment(inst, Binary(inst, "&&")); return;
		case IR::ValueOpcode::LogicalXor: EmitAssignment(inst, Binary(inst, "!=")); return;
		case IR::ValueOpcode::LogicalNot: EmitAssignment(inst, "(!" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::IEqual32: EmitAssignment(inst, Binary(inst, "==")); return;
		case IR::ValueOpcode::INotEqual32: EmitAssignment(inst, Binary(inst, "!=")); return;
        case IR::ValueOpcode::IEqual64: EmitAssignment(inst, Binary(inst, "==")); return;
        case IR::ValueOpcode::INotEqual64: EmitAssignment(inst, Binary(inst, "!=")); return;
		case IR::ValueOpcode::ULessThan32: EmitAssignment(inst, Binary(inst, "<")); return;
		case IR::ValueOpcode::ULessThanEqual32: EmitAssignment(inst, Binary(inst, "<=")); return;
		case IR::ValueOpcode::UGreaterThan32: EmitAssignment(inst, Binary(inst, ">")); return;
		case IR::ValueOpcode::UGreaterThanEqual32: EmitAssignment(inst, Binary(inst, ">=")); return;
		case IR::ValueOpcode::SLessThan32:
			EmitAssignment(inst, "((int)" + Expr(inst.Arg(0)) + " < (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::SLessThanEqual32:
			EmitAssignment(inst, "((int)" + Expr(inst.Arg(0)) + " <= (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::SGreaterThan32:
			EmitAssignment(inst, "((int)" + Expr(inst.Arg(0)) + " > (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::SGreaterThanEqual32:
			EmitAssignment(inst, "((int)" + Expr(inst.Arg(0)) + " >= (int)" + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPAdd32: EmitAssignment(inst, Binary(inst, "+")); return;
		case IR::ValueOpcode::FPSub32: EmitAssignment(inst, Binary(inst, "-")); return;
		case IR::ValueOpcode::FPMul32: EmitAssignment(inst, Binary(inst, "*")); return;
		case IR::ValueOpcode::FPFma32:
			EmitAssignment(inst, "fma(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ", " +
			                        Expr(inst.Arg(2)) + ")");
			return;
		case IR::ValueOpcode::FPMin32:
			EmitAssignment(inst, "fmin(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPMax32:
			EmitAssignment(inst, "fmax(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPMinTri32:
			EmitAssignment(inst, "fmin(" + Expr(inst.Arg(0)) + ", fmin(" + Expr(inst.Arg(1)) +
			                        ", " + Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::FPMaxTri32:
			EmitAssignment(inst, "fmax(" + Expr(inst.Arg(0)) + ", fmax(" + Expr(inst.Arg(1)) +
			                        ", " + Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::FPMedTri32:
			// Same rule as the SPIR-V path (EmitFPMedTri32): a NaN operand gives the minimum of the three, not the median.
			if ((RdnaFloatMask() & 4u) == 0) {
				EmitAssignment(inst, "max(min(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + "), min(max(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) +
				                        "), " + Expr(inst.Arg(2)) + "))");
				return;
			}
			EmitAssignment(inst, "kyty_med3f(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ", " + Expr(inst.Arg(2)) + ")");
			return;
		case IR::ValueOpcode::UMinTri32:
			EmitAssignment(inst, "min(" + Expr(inst.Arg(0)) + ", min(" + Expr(inst.Arg(1)) + ", " +
			                        Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::UMaxTri32:
			EmitAssignment(inst, "max(" + Expr(inst.Arg(0)) + ", max(" + Expr(inst.Arg(1)) + ", " +
			                        Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::UMedTri32:
			EmitAssignment(inst, "max(min(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) +
			                        "), min(max(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) +
			                        "), " + Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::SMinTri32:
			EmitAssignment(inst, "min((int)" + Expr(inst.Arg(0)) + ", min((int)" + Expr(inst.Arg(1)) +
			                        ", (int)" + Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::SMaxTri32:
			EmitAssignment(inst, "max((int)" + Expr(inst.Arg(0)) + ", max((int)" + Expr(inst.Arg(1)) +
			                        ", (int)" + Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::SMedTri32:
			EmitAssignment(inst, "max(min((int)" + Expr(inst.Arg(0)) + ", (int)" + Expr(inst.Arg(1)) +
			                        "), min(max((int)" + Expr(inst.Arg(0)) + ", (int)" +
			                        Expr(inst.Arg(1)) + "), (int)" + Expr(inst.Arg(2)) + "))");
			return;
		case IR::ValueOpcode::FPUnordNotEqual32:
			EmitAssignment(inst, "(isnan(" + Expr(inst.Arg(0)) + ") || isnan(" + Expr(inst.Arg(1)) +
			                        ") || " + Expr(inst.Arg(0)) + " != " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPUnordEqual32:
            // Unordered equal includes either NaN (RDNA V_CMP_NLG).
            EmitAssignment(inst, "(isnan(" + Expr(inst.Arg(0)) + ") || isnan(" + Expr(inst.Arg(1)) +
                                    ") || " + Expr(inst.Arg(0)) + " == " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPUnordLessThan32:
			EmitAssignment(inst, "(isnan(" + Expr(inst.Arg(0)) + ") || isnan(" + Expr(inst.Arg(1)) +
			                        ") || " + Expr(inst.Arg(0)) + " < " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPUnordGreaterThan32:
			EmitAssignment(inst, "(isnan(" + Expr(inst.Arg(0)) + ") || isnan(" + Expr(inst.Arg(1)) +
			                        ") || " + Expr(inst.Arg(0)) + " > " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPUnordLessThanEqual32:
			EmitAssignment(inst, "(isnan(" + Expr(inst.Arg(0)) + ") || isnan(" + Expr(inst.Arg(1)) +
			                        ") || " + Expr(inst.Arg(0)) + " <= " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPUnordGreaterThanEqual32:
			EmitAssignment(inst, "(isnan(" + Expr(inst.Arg(0)) + ") || isnan(" + Expr(inst.Arg(1)) +
			                        ") || " + Expr(inst.Arg(0)) + " >= " + Expr(inst.Arg(1)) + ")");
			return;
        case IR::ValueOpcode::Waitcnt:
            if (device_coherence_ && inst.Flags<IR::WaitcntFlags>().metal_device_fence) {
                body << "\t\tatomic_thread_fence(mem_flags::mem_device, "
                        "memory_order_seq_cst, thread_scope_device);\n";
            }
            return;
		case IR::ValueOpcode::Barrier:
			if (program.stage == ShaderType::Compute) {
				body << "\t\tthreadgroup_barrier(mem_flags::mem_threadgroup | "
				        "mem_flags::mem_device);\n";
			} else {
				Unsupported(inst, "barrier outside compute");
			}
			return;
		case IR::ValueOpcode::FPOrdEqual32: EmitAssignment(inst, Binary(inst, "==")); return;
		case IR::ValueOpcode::FPOrdNotEqual32:
            // Unlike C/MSL !=, ordered not-equal excludes both NaN operands.
            EmitAssignment(inst, "(!isnan(" + Expr(inst.Arg(0)) + ") && !isnan(" + Expr(inst.Arg(1)) +
                                    ") && " + Expr(inst.Arg(0)) + " != " + Expr(inst.Arg(1)) + ")");
            return;
		case IR::ValueOpcode::FPOrdLessThan32: EmitAssignment(inst, Binary(inst, "<")); return;
		case IR::ValueOpcode::FPOrdGreaterThan32: EmitAssignment(inst, Binary(inst, ">")); return;
		case IR::ValueOpcode::FPOrdLessThanEqual32: EmitAssignment(inst, Binary(inst, "<=")); return;
		case IR::ValueOpcode::FPOrdGreaterThanEqual32: EmitAssignment(inst, Binary(inst, ">=")); return;
		case IR::ValueOpcode::FPIsNan32:
			EmitAssignment(inst, "isnan(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::FPCmpClass32:
			EmitAssignment(inst, "kyty_class_f32(as_type<uint>(" + Expr(inst.Arg(0)) + "), " + Expr(inst.Arg(1)) + ")"); return;
		// RDNA flushes a denormal input of the transcendental unit to a signed zero (EmitFlushF32DenormToSignedZero on the SPIR-V path):
		// rcp/rsq of it is +-inf there, a huge finite number without the flush, and log2/exp2/sqrt differ the same way.
		case IR::ValueOpcode::FPSqrt: EmitAssignment(inst, "sqrt(" + Ftz(Expr(inst.Arg(0))) + ")"); return;
		case IR::ValueOpcode::FPRecip32: EmitAssignment(inst, "(1.0f / " + Ftz(Expr(inst.Arg(0))) + ")"); return;
		case IR::ValueOpcode::FPRecipIFlag32: EmitAssignment(inst, "(1.0 / " + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPRecipSqrt32:
			EmitAssignment(inst, "rsqrt(" + Ftz(Expr(inst.Arg(0))) + ")");
			return;
		case IR::ValueOpcode::FPFloor32: EmitAssignment(inst, "floor(" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPCeil32: EmitAssignment(inst, "ceil(" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPTrunc32: EmitAssignment(inst, "trunc(" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPFract32: EmitAssignment(inst, "fract(" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPRoundEven32:
			EmitAssignment(inst, "rint(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::FPSin:
		case IR::ValueOpcode::FPCos: {
			// RDNA measures angles in turns. Reduce before doubling so large finite
			// inputs remain integral turns and small negative phases keep their precision.
			const auto x = Expr(inst.Arg(0));
			const auto phase = "((" + x + " - trunc(" + x + ")) * 2.0f)";
			if (inst.GetOpcode() == IR::ValueOpcode::FPSin) {
				EmitAssignment(inst, "((as_type<uint>(" + x + ") & 0x7fffffffu) == 0u ? " +
				                     x + " : sinpi(" + phase + "))");
			} else {
				EmitAssignment(inst, "cospi(" + phase + ")");
			}
			return;
		}
		case IR::ValueOpcode::FPExp2: EmitAssignment(inst, "exp2(" + Ftz(Expr(inst.Arg(0))) + ")"); return;
		case IR::ValueOpcode::FPLog2: EmitAssignment(inst, "log2(" + Ftz(Expr(inst.Arg(0))) + ")"); return;
		case IR::ValueOpcode::FPAbs32: EmitAssignment(inst, "fabs(" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPNeg32: EmitAssignment(inst, "(-" + Expr(inst.Arg(0)) + ")"); return;
		case IR::ValueOpcode::FPSaturate32:
			EmitAssignment(inst, "saturate(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::ConvertU32F32:
			// Numeric float -> uint conversion with RDNA's rules (NaN and negatives give 0, large values saturate), as the SPIR-V path
			// (EmitF32ToU32). A plain C cast is undefined in MSL for exactly those inputs.
			EmitAssignment(inst, (RdnaFloatMask() & 2u) != 0 ? "kyty_f2u(" + Expr(inst.Arg(0)) + ")" : "(uint)(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::BitCastU64F64:
		case IR::ValueOpcode::BitCastF64U64:
			EmitAssignment(inst, Expr(inst.Arg(0)));
			return;
		case IR::ValueOpcode::ConvertF64F32:
			EmitAssignment(inst, "kyty_widen_float(as_type<uint>(" + Expr(inst.Arg(0)) + "))");
			return;
		case IR::ValueOpcode::ConvertF32F64:
			EmitAssignment(inst, "as_type<float>(kyty_narrow_double(" + Expr(inst.Arg(0)) + "))");
			return;
		case IR::ValueOpcode::FPMin64:
		case IR::ValueOpcode::FPMax64:
			EmitAssignment(inst, "kyty_double_minmax(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) +
			                         (inst.GetOpcode() == IR::ValueOpcode::FPMax64 ? ", true)" : ", false)"));
			return;
        case IR::ValueOpcode::FPTrunc64:
            EmitAssignment(inst, "kyty_trunc_double(" + Expr(inst.Arg(0)) + ")");
            return;
        case IR::ValueOpcode::FPRecip64:
            EmitAssignment(inst,"kyty_double_reciprocal(" + Expr(inst.Arg(0)) + ")");
            return;
        case IR::ValueOpcode::FPFma64:
            EmitAssignment(inst,"kyty_double_fma(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ", " + Expr(inst.Arg(2)) + ")");
            return;
		case IR::ValueOpcode::FPAdd64:
			EmitAssignment(inst, "kyty_double_add(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::FPMul64:
			EmitAssignment(inst, "kyty_double_multiply(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::BitCastU32F32:
			EmitAssignment(inst, "as_type<uint>(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::BitCastF32U32:
			EmitAssignment(inst, "as_type<float>(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::ConvertF32U32:
			EmitAssignment(inst, "float(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::ConvertF32S32:
			EmitAssignment(inst, "float((int)" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::ConvertS32F32:
			EmitAssignment(inst, (RdnaFloatMask() & 2u) != 0 ? "kyty_f2i(" + Expr(inst.Arg(0)) + ")" : "as_type<uint>((int)" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::ConvertU32U16:
		case IR::ValueOpcode::ConvertU16U32:
			EmitAssignment(inst, "(uint)(ushort)(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::ConvertU8U32:
		case IR::ValueOpcode::ConvertU32U8:
			EmitAssignment(inst, "(uint)(uchar)(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::BitCount32:
			EmitAssignment(inst, "popcount(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::BitCount64:
			// popcount(ulong) returns ulong in MSL; the IR result is U32.
			EmitAssignment(inst, "(uint)popcount(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::BitReverse32:
			EmitAssignment(inst, "reverse_bits(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::FindILsb32:
			EmitAssignment(inst, "ctz(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::FindUMsb32:
			EmitAssignment(inst, "clz(" + Expr(inst.Arg(0)) + ")");
			return;
		case IR::ValueOpcode::GetInterpolationParameter: {
			// Interpolation modes are not distinguished yet; read the varying directly.
			const auto attr = ImmU32(inst.Arg(0));
			const auto chan = ImmU32(inst.Arg(1));
			if (program.stage != ShaderType::Pixel || !attr || !chan) {
				Unsupported(inst, "interpolation parameter");
				EmitAssignment(inst, "0u");
				return;
			}
            if(*attr<32u && pixel_plan.defaults[*attr]) {
                EmitAssignment(inst,U32Literal(NativePixelDefaultBits(pixel_plan.defaults[*attr]-1u,*chan)));
                return;
            }
			const auto it = in_param_field.find(*attr);
			if (it == in_param_field.end()) {
				Unsupported(inst, "interpolation parameter location");
				EmitAssignment(inst, "0u");
				return;
			}
			EmitAssignment(inst, "as_type<uint>(in." + it->second + "." +
			                        ComponentName(*chan) + ")");
			return;
		}
		case IR::ValueOpcode::WqmU64: {
			const auto value = Expr(inst.Arg(0));
			body << "\t\t{\n\t\t\tulong kyty_m = " << value << ";\n"
			     << "\t\t\tkyty_m |= kyty_m >> 1;\n\t\t\tkyty_m |= kyty_m >> 2;\n"
			     << "\t\t\tkyty_m &= 0x1111111111111111ul;\n\t\t\tkyty_m *= 0xFul;\n\t\t\t"
			     << Name(inst) << " = kyty_m;\n\t\t}\n";
			return;
		}
		case IR::ValueOpcode::LaneId:
			if (program.stage == ShaderType::Vertex) {
				Unsupported(inst, "lane id in a vertex shader");
				EmitAssignment(inst, "0u");
			} else {
				EmitAssignment(inst, "lane");
			}
			return;
		case IR::ValueOpcode::UMulHi:
			EmitAssignment(inst, "mulhi(" + Expr(inst.Arg(0)) + ", " + Expr(inst.Arg(1)) + ")");
			return;
		case IR::ValueOpcode::SMulHi:
			EmitAssignment(inst, "as_type<uint>(mulhi((int)" + Expr(inst.Arg(0)) + ", (int)" +
			                        Expr(inst.Arg(1)) + "))");
			return;
		case IR::ValueOpcode::UndefU1: EmitAssignment(inst, "false"); return;
		case IR::ValueOpcode::UndefU32: EmitAssignment(inst, "0u"); return;
		case IR::ValueOpcode::UndefU64: EmitAssignment(inst, "0ul"); return;
		default: break;
	}

	// Result-producing instruction with no MSL lowering yet: record and zero the value so
	// Unsupported() reaches EmitProgram without corrupting the emitted source structure.
	if (inst.GetType() != IR::Type::Void && !IsResourceType(inst.GetType())) {
		Unsupported(inst, "no MSL lowering");
		EmitAssignment(inst, "0");
		return;
	}
	if (inst.MayHaveSideEffects()) {
		Unsupported(inst, "side effect not lowered");
	}
}

// Generated dispatcher value scope reduction. A value may be local only if
// ALL token uses are in one case and the first is a standalone unconditional
// assignment that does not read its old value. Reject unfamiliar syntax.
using DispatcherDecl=StructuredLocalDecl;
static size_t ScopeDispatcherValues(std::string& code,
    const std::vector<std::pair<size_t,size_t>>& ranges,
    const std::vector<DispatcherDecl>& declarations,std::ostringstream& globals) {
    struct Use { size_t owner=SIZE_MAX; bool safe=false; };
    std::unordered_map<std::string_view,size_t> ids;
    for(size_t i=0;i<declarations.size();++i)ids.emplace(declarations[i].name,i);
    std::vector<Use> uses(declarations.size());
    auto ident=[](char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_';};
    const std::string_view source(code);
    bool valid=true;
    for(size_t n=0;n<ranges.size() && valid;++n) {
        const auto [begin,end]=ranges[n];
        if(begin>end || end>source.size()){valid=false;break;}
        int depth=0;
        for(size_t p=begin;p<end;) {
            const char c=source[p];
            if(c=='/' && p+1<end && source[p+1]=='/') {
                const auto nl=source.find('\n',p);p=nl==source.npos?end:std::min(nl,end);continue;
            }
            if(c=='"'||c=='\''||(c=='/'&&p+1<end&&source[p+1]=='*')){valid=false;break;}
            if(c=='{')++depth;
            if(c=='}' && --depth<0){valid=false;break;}
            if(!ident(c)){++p;continue;}
            const size_t first=p++;while(p<end&&ident(source[p]))++p;
            if(c!='v')continue;
            const auto word=source.substr(first,p-first);auto it=ids.find(word);
            if(it==ids.end())continue;
            auto& u=uses[it->second];
            if(u.owner!=SIZE_MAX){if(u.owner!=n)u.safe=false;continue;}
            u.owner=n;
            const auto line=source.rfind('\n',first);
            const auto semi=source.find(';',p),nl=source.find('\n',p);
            if(depth!=0 || line==source.npos || first!=line+3 || source.substr(line+1,2)!="\t\t" ||
               source.substr(p,3)!=" = " || semi==source.npos || semi>=end || (nl!=source.npos&&semi>nl))continue;
            if(line>begin) {
                // A preceding unbraced if/for could make this assignment conditional.
                size_t prev=line;
                while(prev>begin && (source[prev-1]==' ' || source[prev-1]=='\t' || source[prev-1]=='\n' || source[prev-1]=='\r'))--prev;
                if(prev>begin && source[prev-1]!=';' && source[prev-1]!='}')continue;
            }
            bool self=false;
            for(size_t q=p+3;q<semi;) {
                if(!ident(source[q])){++q;continue;}
                size_t a=q++;while(q<semi&&ident(source[q]))++q;
                if(source.substr(a,q-a)==word){self=true;break;}
            }
            u.safe=!self;
        }
        if(depth!=0)valid=false;
    }
    std::vector<std::string> local(ranges.size());size_t count=0;
    for(size_t i=0;i<declarations.size();++i) {
        const auto& d=declarations[i];const auto& u=uses[i];
        if(valid && u.safe && u.owner<local.size()) {local[u.owner]+='\t';local[u.owner]+=d.text;++count;}
        else globals<<d.text;
    }
    // Reverse insertion leaves original byte offsets valid.
    for(size_t i=ranges.size();i>0;--i)if(!local[i-1].empty())code.insert(ranges[i-1].first,local[i-1]);
    return count;
}

std::string Emitter::Emit() {
    early_z_=CanUseEarlyFragmentTests();
    // Only large pixel programs with repeated read-only contiguous vectors
    // are selected in normal performance runs. Keep all other native keys.
    const char* vector_reads=std::getenv("KYTY_MSL_VECTOR_READS");
    if(vector_reads && (std::string_view(vector_reads)=="all" || std::string_view(vector_reads)=="large")) {
        size_t candidates=0;
        for(const auto* block:program.blocks)for(const auto& inst:*block)if(CanVectorRawRead(inst))++candidates;
        vector_raw_reads_=candidates!=0 && !IR::HasMetalDeviceWaits(program) &&
            (std::string_view(vector_reads)=="all" || (program.stage==ShaderType::Pixel && candidates>=16));
    }

	pair_ = Wave64Pair(program.stage, program.wave_size, input_info, program.shader_hash);
    device_coherence_ = IR::HasMetalDeviceWaits(program) &&
        IR::MetalDeviceCoherenceUnsupportedReason(program) == nullptr;
	if (const char* trace = std::getenv("KYTY_MSL_NAN_TRACE"); trace != nullptr && (program.stage == ShaderType::Pixel || program.stage == ShaderType::Compute)) {
		// A comma-separated list of pixel or compute shader hashes (the guest shader hash, not the translated variant hash that traces print).
		for (const char* p = trace; *p != '\0';) {
			char*          end = nullptr;
			const uint64_t hash = std::strtoull(p, &end, 0);
			if (end == p) break;
			nan_trace_ = nan_trace_ || hash == program.shader_hash;
			p = *end == ',' ? end + 1 : end;
		}
	}
	BuildImageSlots();
	std::ostringstream out;
	out << "// generated by Kyty RDNA->MSL backend\n";
    if (device_coherence_) out << "// KYTY_MSL_DEVICE_COHERENCE_3_2\n";
	for (const auto& [resource, slot]: image_slots_) {
		out << "// image_" << resource << " id=" << slot.id
		    << " kind=" << static_cast<uint32_t>(slot.kind) << "\n";
	}
	out << "#include <metal_stdlib>\n";
	out << "#include <simd/simd.h>\n";
	out << "using namespace metal;\n\n";
    // Emit only when used: unchanged shader source keeps its existing cache key.
    if (std::ranges::any_of(program.blocks, [](const IR::Block* block) {
        return std::ranges::any_of(*block, [](const Inst& inst) {
            return inst.GetOpcode() == IR::ValueOpcode::FPTrunc64;
        });
    })) {
        out << R"(
inline ulong kyty_trunc_double(ulong bits) {
    const uint exponent = uint((bits >> 52u) & 0x7fful);
    // Integral values, infinities and NaNs retain their bits; sub-unit values
    // become signed zero. No native Metal FP64 arithmetic is required.
    if (exponent >= 1075u) return bits;
    if (exponent < 1023u) return bits & 0x8000000000000000ul;
    const uint fractional_bits = 1075u - exponent;
    return bits & (~0ul << fractional_bits);
}
)";
    }
	if (std::ranges::any_of(program.blocks, [](const IR::Block* block) {
		    return std::ranges::any_of(*block, [](const Inst& inst) {
			    switch (inst.GetOpcode()) {
				    case IR::ValueOpcode::ConvertF64F32:
				    case IR::ValueOpcode::ConvertF32F64:
				    case IR::ValueOpcode::FPMin64:
				    case IR::ValueOpcode::FPMax64:
				    case IR::ValueOpcode::FPAdd64:
                    case IR::ValueOpcode::FPRecip64:
                    case IR::ValueOpcode::FPFma64:
				    case IR::ValueOpcode::FPMul64: return true;
				    default: return false;
			    }
		    });
	    })) {
		out << R"(
inline ulong kyty_widen_float(uint bits) {
	const ulong sign = ulong(bits & 0x80000000u) << 32u;
	const uint exponent = (bits >> 23u) & 0xffu;
	const uint fraction = bits & 0x007fffffu;
	if (exponent == 0xffu) {
		const ulong quiet = fraction != 0u ? (1ul << 51u) : 0ul;
		return sign | 0x7ff0000000000000ul | quiet | (ulong(fraction) << 29u);
	}
	// The guest conversion flushes single-precision denormals to signed zero.
	if (exponent == 0u) return sign;
	return sign | (ulong(exponent + 896u) << 52u) | (ulong(fraction) << 29u);
}
constant ulong kyty_f64_sign = 0x8000000000000000ul;
constant ulong kyty_f64_inf = 0x7ff0000000000000ul;
constant ulong kyty_f64_fraction = 0x000ffffffffffffful;
constant ulong kyty_f64_quiet = 0x0008000000000000ul;

inline ulong kyty_shift_right_sticky(ulong value, uint shift) {
	if (shift == 0u) return value;
	if (shift >= 64u) return ulong(value != 0ul);
	return (value >> shift) | ulong((value << (64u - shift)) != 0ul);
}

inline uint kyty_narrow_double(ulong bits) {
	const uint sign = uint(bits >> 32u) & 0x80000000u;
	const uint exponent = uint((bits >> 52u) & 0x7fful);
	const ulong fraction = bits & kyty_f64_fraction;
	if (exponent == 0x7ffu) {
		return sign | 0x7f800000u |
		       (fraction != 0ul ? 0x00400000u | uint(fraction >> 29u) : 0u);
	}
	// Mirror the SPIR-V conversion: clamp overflows and flush float denormals.
	if (exponent > 1150u) return sign | 0x7f7fffffu;
	if (exponent < 896u) return sign;
	const uint shift = exponent == 896u ? 30u : 29u;
	const ulong significand = (1ul << 52u) | fraction;
	const uint integral = uint(significand >> shift);
	const ulong halfway = 1ul << (shift - 1u);
	const ulong dropped = significand & ((halfway << 1u) - 1ul);
	const uint rounded = integral + uint(dropped > halfway || (dropped == halfway && (integral & 1u)));
	if (exponent == 896u) return sign | (rounded & 0x00800000u);
	return sign | (((exponent - 897u) << 23u) + rounded);
}

inline ulong kyty_double_minmax(ulong a, ulong b, bool maximum) {
	if ((a & ~kyty_f64_sign) > kyty_f64_inf) return b;
	if ((b & ~kyty_f64_sign) > kyty_f64_inf) return a;
	const ulong a_key = a ^ ((a & kyty_f64_sign) ? ~0ul : kyty_f64_sign);
	const ulong b_key = b ^ ((b & kyty_f64_sign) ? ~0ul : kyty_f64_sign);
	return (maximum ? (a_key > b_key) : (a_key < b_key)) ? a : b;
}

// Round a 53-bit significand with three additional guard/round/sticky bits.
inline ulong kyty_double_round(ulong sign, int exponent, ulong extended) {
	if (exponent < 1) {
		extended = kyty_shift_right_sticky(extended, uint(1 - exponent));
		exponent = 1;
	}
	ulong significant = extended >> 3u;
	const ulong remainder = extended & 7ul;
	significant += ulong(remainder > 4ul || (remainder == 4ul && (significant & 1ul)));
	if (significant >= (1ul << 53u)) {
		significant >>= 1u;
		++exponent;
	}
	if (exponent >= 0x7ff) return sign | kyty_f64_inf;
	if (significant < (1ul << 52u)) exponent = 0;
	return sign | (ulong(exponent) << 52u) | (significant & kyty_f64_fraction);
}

inline ulong kyty_double_add(ulong a, ulong b) {
	ulong a_abs = a & ~kyty_f64_sign, b_abs = b & ~kyty_f64_sign;
	if (a_abs > kyty_f64_inf) return a | kyty_f64_quiet;
	if (b_abs > kyty_f64_inf) return b | kyty_f64_quiet;
	if (a_abs == kyty_f64_inf || b_abs == kyty_f64_inf) {
		if (a_abs == b_abs && a != b) return kyty_f64_inf | kyty_f64_quiet;
		return a_abs == kyty_f64_inf ? a : b;
	}
	if ((a_abs | b_abs) == 0ul) return a & b;
	if (a_abs < b_abs) {
		const ulong swap = a;
		a = b;
		b = swap;
		const ulong swap_abs = a_abs;
		a_abs = b_abs;
		b_abs = swap_abs;
	}
	int exponent = max(int(a_abs >> 52u), 1);
	const int b_exponent = max(int(b_abs >> 52u), 1);
	const ulong a_sig = (a_abs & kyty_f64_fraction) | ((a_abs >> 52u) ? 1ul << 52u : 0ul);
	const ulong b_sig = (b_abs & kyty_f64_fraction) | ((b_abs >> 52u) ? 1ul << 52u : 0ul);
	const ulong b_aligned = kyty_shift_right_sticky(b_sig << 3u, uint(exponent - b_exponent));
	ulong extended = ((a ^ b) & kyty_f64_sign) ? (a_sig << 3u) - b_aligned : (a_sig << 3u) + b_aligned;
	if (extended == 0ul) return 0ul;
	if (extended & (1ul << 56u)) {
		extended = kyty_shift_right_sticky(extended, 1u);
		++exponent;
	} else if (extended < (1ul << 55u)) {
		const int shift = min(int(clz(extended)) - 8, exponent - 1);
		extended <<= uint(shift);
		exponent -= shift;
	}
	return kyty_double_round(a & kyty_f64_sign, exponent, extended);
}

inline ulong kyty_double_multiply(ulong a, ulong b) {
	const ulong sign = (a ^ b) & kyty_f64_sign;
	const ulong a_abs = a & ~kyty_f64_sign, b_abs = b & ~kyty_f64_sign;
	if (a_abs > kyty_f64_inf) return a | kyty_f64_quiet;
	if (b_abs > kyty_f64_inf) return b | kyty_f64_quiet;
	if (a_abs == kyty_f64_inf || b_abs == kyty_f64_inf) {
		return (a_abs == 0ul || b_abs == 0ul) ? kyty_f64_inf | kyty_f64_quiet : sign | kyty_f64_inf;
	}
	if (a_abs == 0ul || b_abs == 0ul) return sign;
	int a_exponent = int(a_abs >> 52u), b_exponent = int(b_abs >> 52u);
	ulong a_sig = a_abs & kyty_f64_fraction, b_sig = b_abs & kyty_f64_fraction;
	if (a_exponent != 0) a_sig |= 1ul << 52u;
	else {
		const uint shift = clz(a_sig) - 11u;
		a_sig <<= shift;
		a_exponent = 1 - int(shift);
	}
	if (b_exponent != 0) b_sig |= 1ul << 52u;
	else {
		const uint shift = clz(b_sig) - 11u;
		b_sig <<= shift;
		b_exponent = 1 - int(shift);
	}

	// The two 53-bit significands produce a 106-bit product.
	const ulong low_product = ulong(uint(a_sig)) * uint(b_sig);
	const ulong middle = (low_product >> 32u) + (a_sig >> 32u) * uint(b_sig) + (b_sig >> 32u) * uint(a_sig);
	const ulong low = (middle << 32u) | uint(low_product);
	const ulong high = (a_sig >> 32u) * (b_sig >> 32u) + (middle >> 32u);
	const bool leading = (high & (1ul << 41u)) != 0ul;
	const uint shift = leading ? 50u : 49u;
	const ulong extended = (high << (64u - shift)) | kyty_shift_right_sticky(low, shift);
	return kyty_double_round(sign, a_exponent + b_exponent - 1023 + int(leading), extended);
}

)";
    }
    if (std::ranges::any_of(program.blocks, [](const IR::Block* block) {
        return std::ranges::any_of(*block, [](const Inst& inst) {
            return inst.GetOpcode() == IR::ValueOpcode::FPRecip64 || inst.GetOpcode() == IR::ValueOpcode::FPFma64;
        });
    })) {
        out << R"(
// Software binary64 on integer Metal hardware. Normalize finite nonzero inputs.
inline ulong kyty_f64_normalize(ulong a, thread int& exponent) {
    exponent = int((a & ~kyty_f64_sign) >> 52u);
    ulong sig = a & kyty_f64_fraction;
    if (exponent != 0) return sig | (1ul<<52u);
    const uint shift = uint(clz(sig))-11u;
    exponent = 1-int(shift);
    return sig<<shift;
}
inline ulong kyty_double_reciprocal(ulong a) {
    const ulong sign = a & kyty_f64_sign, magnitude = a & ~kyty_f64_sign;
    if (magnitude > kyty_f64_inf) return a | kyty_f64_quiet;
    if (magnitude == kyty_f64_inf) return sign;
    if (magnitude == 0ul) return sign | kyty_f64_inf;
    int exponent;
    const ulong sig = kyty_f64_normalize(a,exponent);
    if (sig == (1ul<<52u)) return kyty_double_round(sign,2046-exponent,1ul<<55u);
    // Generate floor(2^108/sig), then jam any remaining fraction into sticky.
    // The remainder stays below a 53-bit divisor throughout.
    ulong remainder = 1ul<<52u, quotient=0ul;
    for (uint i=0u;i<56u;++i) {
        remainder <<= 1u;
        const bool bit = remainder >= sig;
        if (bit) remainder -= sig;
        quotient = (quotient<<1u) | ulong(bit);
    }
    return kyty_double_round(sign,2045-exponent,quotient | ulong(remainder!=0ul));
}
// Two unsigned 64-bit limbs, low first. Keep 127 significant bits until
// after adding/subtracting the exact 106-bit product and the third operand.
inline ulong2 kyty_u128_shl(ulong2 v,uint n) {
    if (n==0u) return v;
    if (n>=128u) return ulong2(0ul);
    if (n>=64u) return ulong2(0ul,v.x<<(n-64u));
    return ulong2(v.x<<n,(v.y<<n)|(v.x>>(64u-n)));
}
inline ulong2 kyty_u128_shr_jam(ulong2 v,uint n) {
    if (n==0u) return v;
    if (n>=128u) return ulong2(ulong((v.x|v.y)!=0ul),0ul);
    if (n>=64u) return ulong2(kyty_shift_right_sticky(v.y,n-64u)|ulong(v.x!=0ul),0ul);
    return ulong2((v.x>>n)|(v.y<<(64u-n))|ulong((v.x<<(64u-n))!=0ul),v.y>>n);
}
inline ulong2 kyty_u128_add(ulong2 a,ulong2 b) {
    const ulong lo=a.x+b.x;
    return ulong2(lo,a.y+b.y+ulong(lo<a.x));
}
inline ulong2 kyty_u128_sub(ulong2 a,ulong2 b) {
    return ulong2(a.x-b.x,a.y-b.y-ulong(a.x<b.x));
}
inline bool kyty_u128_less(ulong2 a,ulong2 b) {
    return a.y<b.y || (a.y==b.y && a.x<b.x);
}
inline ulong kyty_double_fma(ulong a,ulong b,ulong c) {
    const ulong aa=a & ~kyty_f64_sign,bb=b & ~kyty_f64_sign,cc=c & ~kyty_f64_sign;
    ulong sign=(a^b)&kyty_f64_sign, cs=c&kyty_f64_sign;
    if (aa>kyty_f64_inf) return a|kyty_f64_quiet;
    if (bb>kyty_f64_inf) return b|kyty_f64_quiet;
    if (cc>kyty_f64_inf) return c|kyty_f64_quiet;
    if (aa==kyty_f64_inf || bb==kyty_f64_inf) {
        if (aa==0ul || bb==0ul || (cc==kyty_f64_inf && sign!=cs)) return kyty_f64_inf|kyty_f64_quiet;
        return sign|kyty_f64_inf;
    }
    if (cc==kyty_f64_inf) return c;
    if (aa==0ul || bb==0ul) return cc==0ul ? sign&cs : c;
    if (cc==0ul) return kyty_double_multiply(a,b);
    int ae,be,ce;
    const ulong asig=kyty_f64_normalize(a,ae),bsig=kyty_f64_normalize(b,be),csg=kyty_f64_normalize(c,ce);
    const ulong l=ulong(uint(asig))*uint(bsig);
    const ulong mid=(l>>32u)+(asig>>32u)*uint(bsig)+(bsig>>32u)*uint(asig);
    const ulong high=(asig>>32u)*(bsig>>32u)+(mid>>32u);
    const bool leading=(high&(1ul<<41u))!=0ul;
    int exponent=ae+be-1023+int(leading);
    ulong2 product=kyty_u128_shl(ulong2((mid<<32u)|uint(l),high),leading?21u:22u);
    ulong2 addend=kyty_u128_shl(ulong2(csg,0ul),74u);
    // Both magnitudes have their leading bit at bit 126. Align and keep a
    // sticky bit for discarded low-order bits. Close cancellation is exact
    // because the unrounded product has only 106 significant bits.
    if (exponent<ce || (exponent==ce && kyty_u128_less(product,addend))) {
        const ulong2 swap=product; product=addend; addend=swap;
        const int e=exponent; exponent=ce; ce=e;
        const ulong sg=sign; sign=cs; cs=sg;
    }
    addend=kyty_u128_shr_jam(addend,uint(exponent-ce));
    ulong2 sum=sign==cs ? kyty_u128_add(product,addend) : kyty_u128_sub(product,addend);
    if ((sum.x|sum.y)==0ul) return 0ul;
    if ((sum.y>>63u)!=0ul) { sum=kyty_u128_shr_jam(sum,1u); ++exponent; }
    else {
        const uint shift=sum.y!=0ul ? uint(clz(sum.y))-1u : uint(clz(sum.x))+63u;
        sum=kyty_u128_shl(sum,shift); exponent-=int(shift);
    }
    const ulong extended=(sum.y>>7u)|ulong((sum.y&127ul)!=0ul || sum.x!=0ul);
    return kyty_double_round(sign,exponent,extended);
}

)";
	}
    if (std::ranges::any_of(program.blocks, [](const IR::Block* block) {
        return std::ranges::any_of(*block, [](const Inst& inst) {
            return inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMin32 ||
                   inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMax32;
        });
    })) {
        out << R"(
inline bool kyty_f32_ordered_less(uint a, uint b) {
    const uint am = a & 0x7fffffffu, bm = b & 0x7fffffffu;
    if (am > 0x7f800000u || bm > 0x7f800000u || (am | bm) == 0u) return false;
    const uint ak = a ^ ((a >> 31u) ? ~0u : 0x80000000u);
    const uint bk = b ^ ((b >> 31u) ? ~0u : 0x80000000u);
    return ak < bk;
}
)";
    }
    if(vector_raw_reads_) {
        // Packed vectors have DWORD alignment, unlike uint3/4. Check the
        // entire span before issuing a vector read. Preserve partial reads,
        // EXEC=false and overflow/OOB behavior exactly on the slow path.
        for(unsigned count=2;count<=4;++count) {
            out<<"\ninline uint"<<count<<" kyty_read_words"<<count<<"(device const uint* p,uint d,uint n,bool active) {\n"
               <<"    if(!active || d>=n) return uint"<<count<<"(0u);\n"
               <<"    const uint remaining=n-d;\n"
               <<"    if(remaining>="<<count<<"u) return uint"<<count<<"(*reinterpret_cast<device const packed_uint"<<count<<"*>(p+d));\n"
               <<"    return uint"<<count<<"(p[d]";
            for(unsigned i=1;i<count;++i)out<<", remaining>"<<i<<"u ? p[d+"<<i<<"u] : 0u";
            out<<");\n}\n";
        }
    }
	if (HasDescriptor(IR::DescriptorBindingKind::BdaPagetable)) {
		out << R"(
// Two-level native Metal page table: 16 KiB pages, 1024 entries per leaf.
inline device const uchar* kyty_guest_pointer(device const ulong* root, ulong address) {
	if (root == nullptr) return nullptr;
	ulong packed;
	if (address < 0x10000000000ul) packed = address;
	else if (address >= 0x80000000000ul && address < 0x88000000000ul)
		packed = address - 0x80000000000ul + 0x10000000000ul;
	else return nullptr;
	const ulong leaf = root[packed >> 24u];
	if (leaf == 0ul) return nullptr;
	device const ulong* pages = reinterpret_cast<device const ulong*>(leaf);
	const ulong page = pages[(packed >> 14u) & 1023ul];
	return page == 0ul ? nullptr : reinterpret_cast<device const uchar*>(page + (address & 16383ul));
}
inline uint kyty_load_guest(device const ulong* root, ulong address, uint bytes) {
	device const uchar* p = kyty_guest_pointer(root, address);
	if (bytes == 4u && (address & 3ul) == 0ul)
		return p == nullptr ? 0u : *reinterpret_cast<device const uint*>(p);
	uint value = 0u;
	for (uint byte = 0u; byte < bytes; ++byte) {
		p = kyty_guest_pointer(root, address + byte);
		if (p != nullptr) value |= uint(*p) << (byte * 8u);
	}
	return value;
}
// Match LoadIndirectBuffer in the SPIR-V backend, including all four
// OOB_SELECT modes and component-wise stride swizzle.
inline uint kyty_load_indirect_buffer(device const ulong* root, uint4 desc, uint index,
                                     uint offset, uint soffset, uint lane, uint immediate) {
    const uint stride = (desc.y >> 16u) & 0x3fffu;
    const bool swizzle = stride != 0u && (desc.y >> 31u) != 0u;
    if ((desc.w & (1u << 23u)) != 0u) index += lane & 63u;
    offset += immediate;
    uint address = index * stride + offset;
    if (swizzle) {
        const uint shift = ((desc.w >> 21u) & 3u) + 3u;
        const uint indices = 1u << shift;
        address = (((index >> shift)*stride + (offset & ~3u))*indices) +
            ((index & (indices-1u)) << 2u) + (offset & 3u);
    }
    const uint mode = (desc.w >> 28u) & 3u;
    const uint records = desc.z;
    bool valid = false;
    switch(mode) {
        case 0u: valid = index < records && offset < stride; break;
        case 1u: valid = index < records; break;
        case 2u: valid = records != 0u; break;
        default:
            if (soffset <= records) {
                const uint size = records - soffset;
                valid = swizzle ? index < size && stride >= 4u && offset <= stride-4u :
                                  size >= 4u && offset <= size-4u;
            }
            break;
    }
    if (!valid || ((desc.w >> 12u)&127u)==0u) return 0u;
    const ulong base = (ulong(desc.y & 0xffffu) << 32u) | ulong(desc.x);
    return kyty_load_guest(root, base + ulong(address+soffset), 4u);
}
// Scalar buffer loads are byte-addressed, with a 48-bit base and a size
// described by NUM_RECORDS * STRIDE (or bytes when STRIDE is zero).
inline uint kyty_load_scalar_buffer(device const ulong* root, uint4 desc, ulong offset) {
    const ulong stride = (desc.y >> 16u) & 0x3fffu;
    const ulong size = ulong(desc.z) * max(stride, 1ul);
    const ulong base = (ulong(desc.y & 0xffffu) << 32u) | ulong(desc.x & ~3u);
    if ((desc.w >> 30u) != 0u || offset > size || size - offset < 4ul ||
        offset > 0xfffffffffffful - base) return 0u;
    return kyty_load_guest(root, base + offset, 4u);
}

)";
	}

    const char* rt_off=std::getenv("KYTY_METAL_DISABLE_RAYTRACING");
    if(!(rt_off && std::string_view(rt_off)=="1") &&
       HasDescriptor(IR::DescriptorBindingKind::BdaPagetable) &&
       std::ranges::any_of(program.blocks,[](const IR::Block* block) {
           return std::ranges::any_of(*block,[](const Inst& inst){return inst.GetOpcode()==IR::ValueOpcode::BvhIntersect;});
       })) {
        // Match spirvEmitterBvh.cpp. The guest node format is not a Metal
        // acceleration structure; operate directly on its mapped 64-byte
        // records, including the two-block FP32 box representation.
        out << R"(
inline float3 kyty_bvh_rotate(float3 p,uint major) {
    return major==2u?p:(major==1u?p.zxy:p.yzx);
}
inline uint4 kyty_bvh_triangle(device const uint* node,uint kind,bool bary,float3 origin,float3 direction) {
#pragma clang fp contract(off)
    const uint vertices[3]={min(kind,2u),kind==0u?1u:(kind==3u?4u:3u),
                            kind==2u?4u:(kind==3u?0u:2u)};
    const uint flag=node[15];
    const bool y_largest=abs(direction.x)<abs(direction.y);
    const uint major=(y_largest?abs(direction.y):abs(direction.x))<abs(direction.z)?2u:uint(y_largest);
    origin=kyty_bvh_rotate(origin,major);direction=kyty_bvh_rotate(direction,major);
    float3 projected[3];
    for(uint i=0;i<3;++i) {
        const uint first=vertices[i]*3u;
        const float3 p=kyty_bvh_rotate(as_type<float3>(uint3(node[first],node[first+1],node[first+2])),major)-origin;
        projected[i]=float3(p.x*direction.z-direction.x*p.z,p.y*direction.z-direction.y*p.z,p.z);
    }
    float3 edge,weighted;
    for(uint i=0;i<3;++i) {
        const float3 a=projected[(i+1u)%3u],b=projected[(i+2u)%3u];
        edge[i]=b.x*a.y-b.y*a.x;weighted[i]=edge[i]*direction.z;
    }
    const float numerator=(edge.x*projected[0].z+edge.y*projected[1].z)+edge.z*projected[2].z;
    const float denominator=(weighted.x+weighted.y)+weighted.z;
    const bool winding=denominator>0.f;
    bool missed=(any(edge<0.f)&&any(edge>0.f))||denominator==0.f||isnan(numerator)||
                (winding?numerator:-numerator)<0.f;
    for(uint i=0;i<3;++i) {
        const float a=projected[(i+1u)%3u].y,b=projected[(i+2u)%3u].y;
        const bool horizontal=a==0.f&&b==0.f;
        const bool below=a<0.f||(a==0.f&&b>0.f);
        const bool excluded=horizontal?projected[i].y>0.f:below!=winding;
        missed|=edge[i]==0.f&&excluded;
    }
    const uint remap=flag>>(kind*8u);
    const uint x=remap&3u,y=(remap>>2u)&3u;
    return uint4(missed?0x7f800000u:as_type<uint>(numerator),
                 missed?0x3f800000u:as_type<uint>(denominator),
                 bary?as_type<uint>(weighted[x==1u?1u:(x==2u?2u:0u)]):flag+kind,
                 bary?as_type<uint>(weighted[y==1u?1u:(y==2u?2u:0u)]):uint(!missed));
}
inline uint4 kyty_bvh_boxes(device const uint* first,device const uint* second,bool packed,
                           uint grow,bool sort,float extent,float3 origin,float3 inverse) {
#pragma clang fp contract(off)
    uint4 depths,indices;
    for(uint child=0;child<4;++child) {
        float3 lo,hi;
        if(packed) {
            const float2 a=float2(as_type<half2>(first[4+child*3]));
            const float2 b=float2(as_type<half2>(first[5+child*3]));
            const float2 c=float2(as_type<half2>(first[6+child*3]));
            lo=float3(a,b.x);hi=float3(b.y,c);
        } else {
            float words[6];
            for(uint j=0;j<6;++j) {
                const uint k=4+child*6+j;
                words[j]=as_type<float>(k<16u?first[k]:second[k-16u]);
            }
            lo=float3(words[0],words[1],words[2]);hi=float3(words[3],words[4],words[5]);
        }
        const float3 a=(lo-origin)*inverse,b=(hi-origin)*inverse;
        const float3 near=select(b,a,inverse>=0.f),far=select(a,b,inverse>=0.f);
        const float entry=max(max(near.x,near.y),near.z),exit=min(min(far.x,far.y),far.z);
        const uint bits=exit==0.f?0u:as_type<uint>(exit);
        const float grown=as_type<float>(min(bits+grow,0x7f800000u));
        const bool hit=exit>=0.f&&entry<extent&&entry<=grown;
        depths[child]=hit?as_type<uint>(entry>0.f?entry:0.f):0x7f800000u;
        indices[child]=hit?first[child]:~0u;
    }
    if(sort) {
        const uint2 pairs[5]={uint2(0,1),uint2(2,3),uint2(0,2),uint2(1,3),uint2(1,2)};
        for(uint j=0;j<5;++j) {
            const uint a=pairs[j].x,b=pairs[j].y;
            if(depths[a]>depths[b]) {
                const uint d=depths[a],i=indices[a];
                depths[a]=depths[b];depths[b]=d;indices[a]=indices[b];indices[b]=i;
            }
        }
    }
    return indices;
}
inline uint4 kyty_bvh_intersect(device const ulong* root,uint4 desc,uint node,float extent,
                                float3 origin,float3 direction,float3 inverse) {
    const uint kind=node&7u;
    const bool triangle=kind<4u,full=kind==5u;
    const uint4 invalid=triangle?uint4(0x7f800000u,0x3f800000u,~0u,0u):uint4(~0u);
    const ulong base=((ulong(desc.y&0xffu)<<32u)|ulong(desc.x))<<8u;
    const ulong index=ulong(node>>3u),last=index+ulong(full);
    const ulong limit=(ulong(desc.w&0x3ffu)<<32u)|ulong(desc.z);
    const ulong address=base+(index<<6u),last_address=base+(last<<6u);
    if((desc.w>>28u)!=8u||kind>5u||last>limit||last_address>0xffffffffffc0ul||
       isnan(extent)||any(isnan(origin))||any(isnan(direction))||any(isnan(inverse))||any(isinf(origin)))return invalid;
    // Blocks are 64-byte aligned and cannot cross a 16 KiB guest page.
    // Resolve the second block independently; physical pages need not be adjacent.
    device const uint* first=reinterpret_cast<device const uint*>(kyty_guest_pointer(root,address));
    device const uint* second=full?reinterpret_cast<device const uint*>(kyty_guest_pointer(root,last_address)):nullptr;
    if(first==nullptr||(full&&second==nullptr))return invalid;
    if(triangle)return kyty_bvh_triangle(first,kind,(desc.w&0x01000000u)!=0u,origin,direction);
    return kyty_bvh_boxes(first,second,!full,(desc.y>>23u)&0xffu,(desc.y>>31u)!=0u,extent,origin,inverse);
}
)";
    }

	// Wave-wide ballot lowered to the simdgroup builtin, matching the SPIR-V path's
	// uint4 representation (low 32 lanes in .x, high lanes in .y).
	out << "inline uint4 kyty_ballot(bool v) {\n";
	out << "\tsimd_vote vote = simd_ballot(v);\n";
	out << "\treturn uint4(as_type<uint2>((simd_vote::vote_t)vote), 0u, 0u);\n";
	out << "}\n\n";
	// Pair-packed wave64: the ballot of the two emulated halves (low 32 lanes in .x, high lanes in .y), the first set lane of it, and a
	// read of lane `lane64` of a wave whose lanes 0..31 are `lo` and 32..63 are `hi` on this simdgroup.
	out << "inline uint4 kyty_ballot2(bool lo, bool hi) {\n";
	out << "\tsimd_vote a = simd_ballot(lo);\n\tsimd_vote b = simd_ballot(hi);\n";
	out << "\treturn uint4(as_type<uint2>((simd_vote::vote_t)a).x, as_type<uint2>((simd_vote::vote_t)b).x, 0u, 0u);\n";
	out << "}\n\n";
	out << "inline uint kyty_first64(uint4 b) {\n";
	out << "\treturn b.x != 0u ? ctz(b.x) : (b.y != 0u ? 32u + ctz(b.y) : 0u);\n";
	out << "}\n\n";
	out << "inline uint kyty_shuffle64(uint lo, uint hi, uint lane64) {\n";
	out << "\tuint a = simd_shuffle(lo, (ushort)(lane64 & 31u));\n\tuint b = simd_shuffle(hi, (ushort)(lane64 & 31u));\n";
	out << "\treturn (lane64 & 32u) != 0u ? b : a;\n";
	out << "}\n\n";
	out << "inline ushort kyty_first_lane(uint4 ballot) {\n";
	out << "\treturn ballot.x != 0u ? (ushort)ctz(ballot.x) : (ballot.y != 0u ? (ushort)min(ctz(ballot.y) + 32u, 31u) : 0u);\n";
	out << "}\n\n";

	out << R"(
inline bool kyty_class_f32(uint bits, uint mask) {
    uint magnitude = bits & 0x7fffffffu;
    bool negative = (bits >> 31) != 0u;
    uint category;
    if (magnitude > 0x7f800000u) category = (bits & 0x00400000u) != 0u ? 1u : 0u;
    else if (magnitude == 0x7f800000u) category = negative ? 2u : 9u;
    else if (magnitude >= 0x00800000u) category = negative ? 3u : 8u;
    else if (magnitude != 0u) category = negative ? 4u : 7u;
    else category = negative ? 5u : 6u;
    return (mask & (1u << category)) != 0u;
}

// v_cvt_pkrtz_f16_f32 rounds toward zero: a finite value past the half range becomes the largest finite half (65504), not inf. half()
// rounds to nearest, so every HDR colour export above 65504 (16-bit exports are packed this way) turned into inf and later passes made
// NaN of it (inf * 0). Same bit construction as the SPIR-V path (EmitF32ToF16RtzBits).
inline uint kyty_f16_rtz(float f) {
    uint bits = as_type<uint>(f);
    uint sign = (bits >> 16) & 0x8000u;
    uint magnitude = bits & 0x7fffffffu;
    // Common finite normal-half case: subtract the exponent bias and shift
    // once. Clamp finite overflow before truncation. Preserve the original
    // bit-exact handling of subnormals, signed zero, infinity and NaN payloads.
    if (magnitude >= 0x38800000u && magnitude < 0x7f800000u)
        return sign | ((min(magnitude, 0x477fe000u) - 0x38000000u) >> 13);
    uint exponent = (bits >> 23) & 0xffu;
    uint mantissa = bits & 0x007fffffu;
    if (exponent == 255u) return sign | 0x7c00u | (mantissa != 0u ? 0x0200u | (mantissa >> 13) : 0u);
    if (exponent < 103u) return sign;
    return sign | ((mantissa | 0x00800000u) >> (126u - exponent));
}

)";
	out << R"(// RDNA semantics the generic MSL builtins do not give (mirrors the SPIR-V path: EmitFlushF32DenormToSignedZero, EmitF32ToU32, EmitFPMedTri32).
inline float kyty_ftz(float v) {
	uint b = as_type<uint>(v);
	return (b & 0x7f800000u) == 0u ? as_type<float>(b & 0x80000000u) : v;
}
inline uint kyty_f2u(float v) {
	if (isnan(v) || v <= 0.0f) return 0u;
	if (v >= 4294967296.0f) return 0xffffffffu;
	return (uint)trunc(v);
}
inline uint kyty_f2i(float v) {
	if (isnan(v)) return 0u;
	if (v <= -2147483648.0f) return 0x80000000u;
	if (v >= 2147483648.0f) return 0x7fffffffu;
	return as_type<uint>((int)trunc(v));
}
inline float kyty_med3f(float a, float b, float c) {
	float minimum = fmin(fmin(a, b), c);
	float median  = fmax(fmin(a, b), fmin(fmax(a, b), c));
	return (isnan(a) || isnan(b) || isnan(c)) ? minimum : median;
}
)";
	if (std::ranges::any_of(program.memory_info, [](const IR::MemoryInfo& mem) {
		    return (mem.image_sample_flags & Decoder::ImageSampleFlagOffset) != 0u;
	    })) {
		out << R"(inline int3 kyty_texel_offset(uint packed) {
	// Each byte carries a signed six-bit component in its low bits.
	int3 bits = int3(uint3(packed, packed >> 8u, packed >> 16u) & 63u);
	return (bits ^ 32) - 32;
}
)";
	}
	out << R"(inline float4 kyty_depth_compare(float4 samples, float ref, uint func) {
	switch (func) {
		case 0: return float4(0.0f);
		case 1: return float4(ref < samples);
		case 2: return float4(ref == samples);
		case 3: return float4(ref <= samples);
		case 4: return float4(ref > samples);
		case 5: return float4(ref != samples);
		case 6: return float4(ref >= samples);
		default: return float4(1.0f);
	}
}
)";
	// D16 image data: two 16-bit components per dword. `mask` is the dmask (enabled texel components in order).
	out << "inline uint4 kyty_d16_pack(uint4 t, uint mask, bool is_float) {\n";
	out << "\tuint v[4] = {0u, 0u, 0u, 0u};\n\tuint n = 0u;\n";
	out << "\tfor (uint k = 0u; k < 4u; ++k) {\n";
	out << "\t\tif (((mask >> k) & 1u) != 0u) {\n";
	out << "\t\t\tv[n++] = is_float ? (uint)as_type<ushort>(half(as_type<float>(t[k]))) : (t[k] & 0xffffu);\n";
	out << "\t\t}\n\t}\n";
	out << "\treturn uint4(v[0] | (v[1] << 16), v[2] | (v[3] << 16), 0u, 0u);\n}\n\n";
	out << "inline uint4 kyty_d16_unpack(uint4 d, uint mask, bool is_float) {\n";
	out << "\tuint4 r = uint4(0u);\n\tuint n = 0u;\n";
	out << "\tfor (uint k = 0u; k < 4u; ++k) {\n";
	out << "\t\tif (((mask >> k) & 1u) != 0u) {\n";
	out << "\t\t\tuint raw = (d[n >> 1] >> ((n & 1u) * 16u)) & 0xffffu;\n";
	out << "\t\t\tr[k] = is_float ? as_type<uint>(float(as_type<half>((ushort)raw))) : raw;\n";
	out << "\t\t\t++n;\n\t\t}\n\t}\n";
	out << "\treturn r;\n}\n\n";

	out << "struct PushData {\n\tuint dwords[32];\n};\n\n";

	// The MSL argument buffer uses a flat, non-overlapping id space; the historical
	// NativeBinding layout overlaps as soon as a descriptor group has more than one
	// element (Buffers at 0..N-1 vs images starting at 1).
    const bool vertex_pulling=program.stage==ShaderType::Vertex ||
        (IsTessLocal() && std::ranges::any_of(program.info.vertex_fetch_components,[](uint8_t n){return n!=0;}));
	out << "struct KytyArgumentBuffer {\n";
	if (program.bindings.descriptors.empty() && !vertex_pulling) {
		// A struct with no members cannot be bound as an argument buffer.
		out << "\tdevice uint *kyty_padding [[id(0)]];\n";
	}
	{
		// (first id, number of ids the member occupies, declaration)
		std::vector<std::tuple<uint32_t, uint32_t, std::string>> members;
		if (vertex_pulling && !HasDescriptor(IR::DescriptorBindingKind::Buffers)) {
			members.emplace_back(kMslBufferBase, 64u, "device uint *buffers [[id(0)]][64];");
		}
		for (const auto& binding: program.bindings.descriptors) {
			switch (binding.kind) {
				case IR::DescriptorBindingKind::Buffers:
					// Buffers are read/write storage, never const-qualified.
					members.emplace_back(kMslBufferBase, 64u,
					                     std::string(device_coherence_ ? "coherent(device) " : "") +
                                         "device uint *buffers [[id(" +
					                         std::to_string(kMslBufferBase) + ")]][64];");
					break;
				case IR::DescriptorBindingKind::Samplers:
					members.emplace_back(kMslSamplerBase, 32u,
					                     "sampler samplers [[id(" +
					                         std::to_string(kMslSamplerBase) + ")]][32];");
					break;
				case IR::DescriptorBindingKind::Gds:
					members.emplace_back(kMslGdsBinding, 1u,
					                     "device atomic_uint *gds [[id(" +
					                         std::to_string(kMslGdsBinding) + ")]];");
					break;
				case IR::DescriptorBindingKind::BdaPagetable:
					members.emplace_back(kMslBdaBinding, 1u,
					                     "device const ulong *bda_root [[id(" + std::to_string(kMslBdaBinding) + ")]];");
					break;
				case IR::DescriptorBindingKind::FlattenedSrt:
					members.emplace_back(kMslSrtBinding, 1u,
					                     "device const uint *flattened_srt [[id(" +
					                         std::to_string(kMslSrtBinding) + ")]];");
					break;
				default: break;
			}
		}
		// An image can appear repeatedly in a descriptor array (for example one
		// entry per mip). Direct MSL uses one argument per IR image resource.
		for (const auto& [resource, slot]: image_slots_) {
			if (resource >= program.info.images.size()) {
				continue;
			}
			const auto& image = program.info.images[resource];
			const bool storage = image.resource_class == IR::ImageResourceClass::Storage;
			members.emplace_back(slot.id, 1u, TextureType(image, storage) + " image_" +
			                     std::to_string(resource) + " [[id(" + std::to_string(slot.id) + ")]];");
		}
		std::sort(members.begin(), members.end(),
		          [](const auto& lhs, const auto& rhs) { return std::get<0>(lhs) < std::get<0>(rhs); });
		// Metal lays the members of an argument buffer out one after another in declaration order and ignores gaps
		// between the [[id]] values, while the host writes handle N at byte offset N * 8. Filling every gap with an
		// array of dummy pointers keeps the member index equal to its id.
		uint32_t next_id = 0;
		for (const auto& [id, count, decl]: members) {
			if (id > next_id) {
				out << "\tdevice uint *kyty_gap_" << next_id << " [[id(" << next_id << ")]][" << (id - next_id) << "];\n";
			}
			out << "\t" << decl << "\n";
			next_id = id + count;
		}
	}
	out << "};\n\n";

	BuildInterface();

	const char* stage_qualifier = IsTessLocal() || IsTessControl() ? "kernel "
                                  : IsTessEval() ? "vertex "
                                  : program.stage == ShaderType::Vertex    ? "vertex "
	                              : program.stage == ShaderType::Pixel   ? "fragment "
	                              : program.stage == ShaderType::Compute ? "kernel "
	                                                                     : "";
	const bool has_out = HasOutInterface();
	const bool has_in  = HasInInterface();

	if (has_out) {
		out << "struct KytyStageOut {\n";
		for (const auto& field: out_fields) {
			out << "\t" << field.type << " " << field.name << " " << field.attribute << ";\n";
		}
		out << "};\n\n";
	}
    if (FixedClipMask() != 0) {
        out << "inline KytyStageOut kyty_fixed_clip(KytyStageOut value, constant uint* sizes) {\n";
        uint32_t distance = 0;
        for (uint32_t plane = 0; plane < 6; ++plane) {
            if ((FixedClipMask() & (1u << plane)) == 0) continue;
            const uint32_t base = FixedClipPlaneBase + plane * 4;
            out << "\tvalue.clip_dist[" << distance++ << "] = dot(value.position, as_type<float4>(uint4(";
            for (uint32_t component = 0; component < 4; ++component) {
                if (component != 0) out << ", ";
                out << "sizes[" << base + component << "]";
            }
            out << ")));\n";
        }
        out << "\treturn value;\n}\n\n";
    }
    if (RemapClipZ()) {
        // Metal NDC z is [0,1]; guest GL-style clip coordinates are [-W,W].
        out << "inline KytyStageOut kyty_remap_clip_z(KytyStageOut value) {\n"
            << "\tvalue." << position_field << ".z = (value." << position_field << ".z + value." << position_field << ".w) * 0.5f;\n\treturn value;\n}\n\n";
    }
	if (has_in) {
		out << "struct KytyStageIn {\n";
		for (const auto& field: in_fields) {
			out << "\t" << field.type << " " << field.name << " " << field.attribute << ";\n";
		}
		out << "};\n\n";
	}

	// Vertex shaders are emitted as an inline implementation plus a thin main0: RECTLIST draws give only three
	// vertices and the hardware derives the fourth corner (v1 + v2 - v0), which the wrapper reproduces for vid 3.
	const bool vs_wrap = program.stage == ShaderType::Vertex && has_out && !has_in;
	if (vs_wrap) {
		out << "inline KytyStageOut kyty_vs_impl(constant KytyArgumentBuffer& ab, constant PushData& pc_data, "
		       "constant uint* sizes, uint vid, uint iid) {\n";
	} else {
        if(IsTessEval()) out << "[[patch(" << (input_info.vertex->tess.domain==1?"triangle":"quad") << ", " << input_info.vertex->tess.output_control_points << ")]] ";
        if (early_z_) out << "[[early_fragment_tests]] ";
		out << stage_qualifier << (has_out ? "KytyStageOut " : "void ") << "main0(";
		if (has_in) {
			out << "KytyStageIn in [[stage_in]], ";
		}
		out << "constant KytyArgumentBuffer& ab [[buffer(0)]], "
		    << "constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]]";
		if (program.stage != ShaderType::Vertex && !tess_layout) {
			// Vertex functions reject thread_index_in_simdgroup; lane id is unavailable there.
			out << ", uint lane [[thread_index_in_simdgroup]]";
		}
        if(IsTessLocal()) {
            out << ", device const uint2* tess_invocations [[buffer(2)]], device uint* tess_local [[buffer(3)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_vertex [[thread_position_in_grid]]";
        } else if(IsTessControl()) {
            out << ", device const uint* tess_local [[buffer(3)]], device uint* tess_control [[buffer(4)]], device uint* tess_aux [[buffer(5)]], device uint* tess_factors [[buffer(6)]], constant uint& tess_count [[buffer(7)]], device atomic_uint* tess_fault [[buffer(8)]], uint tess_patch [[threadgroup_position_in_grid]], uint liid [[thread_index_in_threadgroup]]";
            if(PatchControlReadback())out << ", constant uint& tess_phase [[buffer(9)]]";
            if(tess_layout->subgroup_control_prefix)out << ", uint tess_simd_width [[threads_per_simdgroup]], uint tess_simd_lane [[thread_index_in_simdgroup]]";
        } else if(IsTessEval()) {
            out << ", device const uint* tess_control [[buffer(4)]], constant uint& tess_count [[buffer(7)]], " << (input_info.vertex->tess.domain==1?"float3":"float2") << " tess_uv [[position_in_patch]], uint tess_patch [[patch_id]]";
        } else if (program.stage == ShaderType::Vertex) {
			out << ", uint vid [[vertex_id]], uint iid [[instance_id]]";
		} else if (program.stage == ShaderType::Pixel) {
			out << ", uint prim_id_arg [[primitive_id]]";
		} else if (program.stage == ShaderType::Compute) {
			out << ", uint3 gid [[thread_position_in_grid]], "
			    << "uint3 tid [[thread_position_in_threadgroup]], "
			    << "uint3 tgid [[threadgroup_position_in_grid]], "
			    << "uint liid [[thread_index_in_threadgroup]]";
			if (UsesDeviceLds()) {
				out << ", uint3 grid_groups [[threadgroups_per_grid]], device uint* lds_backing [[buffer("
				    << DeviceLdsBufferIndex << ")]]";
			}
			if (nan_trace_) out << ", device atomic_uint* kyty_nan_dbg [[buffer(28)]]";
		}
		out << ") {\n";
	}
	if (has_out) {
		out << "\tKytyStageOut out = {};\n";
	}
	out << "\t(void)ab; (void)pc_data; (void)sizes;\n";
    if(IsTessLocal()) {
        const auto cp=input_info.vertex->tess.input_control_points;
        // LS v3 remains the local record index (zero); use the invocation
        // ordinal as its external base, while HS sees all records in a patch.
        out << "\tconst uint tess_patch=tess_vertex/" << cp << "u;\n"
            << "\tif (tess_patch >= tess_count) return;\n\tconst uint vid=tess_invocations[tess_vertex].x, iid=tess_invocations[tess_vertex].y;\n";
    }
    if(IsTessControl()) {
        out << "\tif (tess_patch >= tess_count) return;\n";
        if(tess_layout->subgroup_control_prefix) {
            // Width is uniform across the group. A lane-order mismatch must
            // not return individual lanes before the physical entry barrier.
            out << "\tif (tess_simd_width != 32u) { atomic_fetch_or_explicit(tess_fault+tess_patch, " << U32Literal(NativeTessellationSubgroupFault) << ", memory_order_relaxed); return; }\n"
                << "\tif (tess_simd_lane != (liid & 31u)) atomic_fetch_or_explicit(tess_fault+tess_patch, " << U32Literal(NativeTessellationSubgroupFault) << ", memory_order_relaxed);\n";
        }
    }
    if(IsTessEval()) out << "\tif (tess_patch >= tess_count) { out.position=float4(0,0,0,0); return" << ReturnSuffix() << "; }\n";
	if (TracksPixelValidMask()) out << "\tbool kyty_pixel_valid = true;\n";
	if (UsesLds() && !tess_layout) {
		if (UsesDeviceLds()) {
			out << "\tconst ulong lds_group = (ulong(tgid.z) * grid_groups.y + tgid.y) * grid_groups.x + tgid.x;\n"
			    << "\tdevice uint* kyty_lds = lds_backing + lds_group * " << LdsDwords() << "u;\n";
		} else if (program.stage == ShaderType::Compute) {
			out << "\tthreadgroup uint kyty_lds[" << LdsDwords() << "];\n";
		} else {
			// Non-kernel stages cannot use the threadgroup address space; per-thread
			// scratch is an approximation that keeps the shader compiling.
			out << "\tuint kyty_lds[2048];\n";
		}
	}

	if (nan_trace_ && program.stage != ShaderType::Compute) out << "\tuint kyty_first_nan = 0u;\n";
	if (pair_) {
		// Host thread (simdgroup s, lane l) of a one-dimensional group stands for the guest threads 64*s + l and 64*s + 32 + l.
		out << "\tconst uint kyty_gl0 = ((liid >> 5u) << 6u) | (lane & 31u);\n";
		out << "\tconst uint kyty_gl1 = kyty_gl0 + 32u;\n";
	}
    const char* local_option=std::getenv("KYTY_MSL_DISPATCH_LOCAL");
    const char* local_hash=std::getenv("KYTY_MSL_DISPATCH_LOCAL_HASH");
    const bool scope_locals=program.stage==ShaderType::Compute && local_option && std::string_view(local_option)=="1" &&
        (!local_hash || std::strtoull(local_hash,nullptr,16)==program.shader_hash);
    const char* structured_option=std::getenv("KYTY_MSL_STRUCTURED_LOCALS");
    const char* structured_hash=std::getenv("KYTY_MSL_STRUCTURED_LOCALS_HASH");
    const bool structured_locals=!tess_layout && !nan_trace_ &&
        (program.stage==ShaderType::Pixel || program.stage==ShaderType::Compute || program.stage==ShaderType::Vertex) &&
        structured_option && std::string_view(structured_option)=="1" &&
        (!structured_hash || std::strtoull(structured_hash,nullptr,16)==program.shader_hash);
    std::vector<DispatcherDecl> declarations;
    auto declare=[&](const char* type,std::string name) {
        if(!scope_locals && !structured_locals){out<<"\t"<<type<<" "<<name<<" = ("<<type<<")0;\n";return;}
        auto text=std::string("\t")+type+" "+name+" = ("+type+")0;\n";
        declarations.push_back({std::move(name),std::move(text)});
    };
	for (const auto* block: program.blocks) {
		for (const auto& inst: block->Instructions()) {
			const char* type_name = MslType(inst.GetType());
			if (type_name != nullptr) {
                declare(type_name,Name(inst));
                if(pair_)declare(type_name,HalfName(inst,1));
			}
		}
	}

	body.str("");
	body.clear();
	const auto unsupported_before_flow = unsupported.size();
	std::vector<bool> seen(program.blocks.size(), false);
	std::vector<std::pair<uint32_t, uint32_t>> loops;
	const bool structured = !program.dispatcher_fallback && std::getenv("KYTY_MSL_DISPATCHER") == nullptr &&
	    EmitStructuredRegion(0, UINT32_MAX, loops, seen);
	if (!structured) {
		body.str("");
		body.clear();
		unsupported.resize(unsupported_before_flow);
        if(IsTessControl()) unsupported.push_back("patch control requires structured control flow");
	}
	if (std::getenv("KYTY_LOG_MSL_FLOW") != nullptr) {
		std::fprintf(stderr, "[MslFlow] hash=0x%016llx blocks=%zu structured=%d\n",
		             static_cast<unsigned long long>(program.shader_hash), program.blocks.size(), structured);
	}
	// A dispatcher remains available for irreducible or unsupported regions and A/B checks.
	static const bool use_goto = false;
    // Opt-in: bypass the dispatcher only for an unconditional branch to the
    // lexically next case. Phi copies and the exact per-block cap remain.
    const char* fallthrough_option = std::getenv("KYTY_MSL_DISPATCH_FALLTHROUGH");
    const char* fallthrough_hash = std::getenv("KYTY_MSL_DISPATCH_FALLTHROUGH_HASH");
    // Restrict initial game validation to the measured guest shader. A
    // successful local test does not prove every divergent wave's behavior.
    const bool linear_dispatch = program.stage == ShaderType::Compute &&
        fallthrough_option && std::string_view(fallthrough_option) == "1" &&
        (!fallthrough_hash || std::strtoull(fallthrough_hash,nullptr,16)==program.shader_hash);
    size_t linear_edges = 0;
    std::vector<std::pair<size_t,size_t>> case_ranges;
	if (!structured) for (size_t index = 0; index < program.blocks.size(); ++index) {
		const auto* block = program.blocks[index];
		if (use_goto) {
			body << "L" << index << ": {\n";
			if (program.block_info[index].terminator.loop_header) {
				// Bound runaway loops so one bad guest loop cannot wedge the whole device queue.
				body << "\t\tif (++kyty_iterations > " << MslLoopCap() << "u) { " << TessLoopFaultStatement() << "return" << ReturnSuffix() << "; }\n";
			}
		} else {
			body << "\tcase " << index << ": {\n";
		}
        const size_t case_begin=scope_locals?static_cast<size_t>(body.tellp()):0;
		for (const auto& inst: block->Instructions()) {
			if (inst.GetOpcode() == IR::ValueOpcode::Phi || IsResourceType(inst.GetType())) {
				continue;
			}
			EmitWaveInstruction(inst);
		}

		const auto& term = program.block_info[index].terminator;
        const bool fallthrough = !use_goto && linear_dispatch &&
            term.kind == CFG::TerminatorKind::Branch && index + 1 < program.blocks.size() &&
            BlockIndex(term.true_block) == index + 1;
		switch (term.kind) {
			case CFG::TerminatorKind::Branch:
				EmitPhiCopies(block, term.true_block);
				if (use_goto) {
					body << "\t\tgoto L" << BlockIndex(term.true_block) << ";\n";
				} else if (fallthrough) {
                    // Account for the entry to the next block exactly where
                    // the original loop would check it, before any of its work.
                    body << "\t\tif (++kyty_iterations > " << MslDispatcherCap() << "u) { return; }\n";
                    ++linear_edges;
                } else {
					body << "\t\tpc = " << BlockIndex(term.true_block) << "u; break;\n";
				}
				break;
			case CFG::TerminatorKind::ConditionalBranch:
				body << "\t\tif (" << Expr(program.block_info[index].condition) << ") {\n";
				EmitPhiCopies(block, term.true_block);
				if (use_goto) {
					body << "\t\t\tgoto L" << BlockIndex(term.true_block) << ";\n\t\t} else {\n";
					EmitPhiCopies(block, term.false_block);
					body << "\t\t\tgoto L" << BlockIndex(term.false_block) << ";\n\t\t}\n";
				} else {
					body << "\t\t\tpc = " << BlockIndex(term.true_block) << "u;\n\t\t} else {\n";
					EmitPhiCopies(block, term.false_block);
					body << "\t\t\tpc = " << BlockIndex(term.false_block) << "u;\n\t\t}\n\t\tbreak;\n";
				}
				break;
			default:
				EmitPixelDiscard();
				body << "\t\treturn" << ReturnSuffix() << ";\n";
				break;
		}
        if(scope_locals)case_ranges.emplace_back(case_begin,static_cast<size_t>(body.tellp()));
		body << "\t}\n";
        if (fallthrough) body << "\t[[fallthrough]];\n";
	}
    if (linear_edges && std::getenv("KYTY_LOG_MSL_FLOW")) {
        std::fprintf(stderr,"[MslLinearDispatch] hash=%016llx edges=%zu blocks=%zu\n",
            static_cast<unsigned long long>(program.shader_hash),linear_edges,program.blocks.size());
    }

    std::string dispatcher_body,structured_body;
    if(structured && structured_locals) {
        structured_body=body.str();
        const size_t moved=ScopeStructuredValues(structured_body,declarations,out);
        if(std::getenv("KYTY_LOG_MSL_FLOW"))std::fprintf(stderr,"[MslStructuredLocals] guest=%016llx local=%zu total=%zu\n",(unsigned long long)program.shader_hash,moved,declarations.size());
    } else if(scope_locals && !structured && !use_goto) {
        dispatcher_body=body.str();
        const size_t moved=ScopeDispatcherValues(dispatcher_body,case_ranges,declarations,out);
        if(std::getenv("KYTY_LOG_MSL_FLOW"))std::fprintf(stderr,"[MslLocalDispatch] hash=%016llx local=%zu total=%zu\n",(unsigned long long)program.shader_hash,moved,declarations.size());
    } else for(const auto& decl:declarations)out<<decl.text;
	// Apple GPUs kill the queue when a shader stops making progress. Bound the
	// dispatcher iterations per invocation so a mistranslated guest loop cannot wedge
	// the whole device (mirrors KYTY_LOOP_CAP in the SPIR-V backend).
	if (structured) {
		out << "\tuint kyty_iterations = 0u;\n";
		out << (structured_locals?structured_body:body.str());
		out << "}\n";
	} else if (use_goto) {
		out << "\tuint kyty_iterations = 0u;\n";
		out << body.str();
		out << "\treturn" << ReturnSuffix() << ";\n";
		out << "}\n";
	} else {
	out << "\tuint pc = 0u;\n";
	out << "\tuint kyty_iterations = 0u;\n";
	out << "\twhile (true) {\n";
	out << "\t\tif (++kyty_iterations > " << MslDispatcherCap() << "u) { "
        << TessLoopFaultStatement()
        << "return" << ReturnSuffix()
	    << "; }\n";
	out << "\t\tswitch (pc) {\n";
	out << (scope_locals?dispatcher_body:body.str());
	out << "\t\tdefault: return" << ReturnSuffix() << ";\n";
	out << "\t\t}\n\t}\n";
	out << "}\n";
	}
	if (vs_wrap) {
		// Parameters can carry packed integers as float bits. Identical corner
		// components must survive without FP arithmetic (which flushes small
		// bit patterns to zero or changes a signed zero/NaN payload).
		out << "\nuint kyty_rect_corner_index(float4 p0, float4 p1, float4 p2) {\n";
		out << "\tconst bool c1 = (p1.x == p0.x && p1.y == p2.y) || (p1.y == p0.y && p1.x == p2.x);\n";
		out << "\tconst bool c2 = (p2.x == p1.x && p2.y == p0.y) || (p2.y == p1.y && p2.x == p0.x);\n";
		out << "\treturn c1 ? 1u : (c2 ? 2u : 0u);\n}\n";
		out << "\nfloat4 kyty_rect_corner(float4 a, float4 b, float4 c) {\n";
		out << "\tuint4 ua = as_type<uint4>(a), ub = as_type<uint4>(b), uc = as_type<uint4>(c);\n";
		out << "\treturn as_type<float4>(select(as_type<uint4>(b + c - a), ub, (ua == ub) & (ub == uc)));\n}\n";
		out << "\nvertex KytyStageOut main0(constant KytyArgumentBuffer& ab [[buffer(0)]], "
		    << "constant PushData& pc_data [[buffer(1)]], constant uint* sizes [[buffer(25)]], "
		    << "device const uint* rect_args [[buffer(26)]], "
		    << "uint vid [[vertex_id]], uint iid [[instance_id]]) {\n";
		// Indexed RECTLIST: the renderer draws (i0,i1,i2,i1,i2,SENT) and passes the source vertex ids in sizes[59..61]
		// and the sentinel in sizes[62]; sizes[63] == 2 selects this form.
		out << "\tif (sizes[63] == 2u && vid == sizes[62]) {\n";
		out << "\t\tKytyStageOut a = kyty_vs_impl(ab, pc_data, sizes, sizes[59], iid);\n";
		out << "\t\tKytyStageOut b = kyty_vs_impl(ab, pc_data, sizes, sizes[60], iid);\n";
		out << "\t\tKytyStageOut c = kyty_vs_impl(ab, pc_data, sizes, sizes[61], iid);\n";
		out << "\t\tKytyStageOut r = b;\n";
		for (const auto& field: out_fields) {
			if (field.type == "float4") {
				out << "\t\tr." << field.name << " = kyty_rect_corner(a." << field.name << ", b." << field.name << ", c."
				    << field.name << ");\n";
			}
		}
		out << "\t\treturn " << FinishPosition("r") << ";\n\t}\n";
		// Indirect mode reads the GPU snapshot, including vertexStart. The fourth
		// vertex must never access a fourth record in the three-record guest V#.
		// The right-angle corner of the three guest vertices is not always vertex 0: it is the one sharing x with one neighbour and y
		// with the other (the Vulkan RectListEmitter finds it the same way). It leads the strip, so vertex 3 - the corner opposite to
		// it - closes the rectangle; with a fixed vertex 0 the strip covered only half of every rectangle whose corner came second or
		// third (full-screen passes left half of their target stale).
		out << "\tuint rect_base = 0u; bool rect_mode = sizes[63] == 1u;\n";
		out << "\tif (sizes[63] == 3u) { rect_base = rect_args[2]; rect_mode = rect_args[0] == 3u; }\n";
		out << "\tif (rect_mode && vid >= rect_base && vid < rect_base + 4u) {\n";
		out << "\t\tKytyStageOut v0 = kyty_vs_impl(ab, pc_data, sizes, rect_base, iid);\n";
		out << "\t\tKytyStageOut v1 = kyty_vs_impl(ab, pc_data, sizes, rect_base + 1u, iid);\n";
		out << "\t\tKytyStageOut v2 = kyty_vs_impl(ab, pc_data, sizes, rect_base + 2u, iid);\n";
		if (!position_field.empty()) {
			out << "\t\tconst uint k = kyty_rect_corner_index(v0." << position_field << ", v1." << position_field << ", v2." << position_field
			    << ");\n";
		} else {
			out << "\t\tconst uint k = 0u;\n";
		}
		out << "\t\tKytyStageOut a = k == 1u ? v1 : (k == 2u ? v2 : v0);\n";
		out << "\t\tKytyStageOut b = k == 1u ? v2 : (k == 2u ? v0 : v1);\n";
		out << "\t\tKytyStageOut c = k == 1u ? v0 : (k == 2u ? v1 : v2);\n";
		out << "\t\tconst uint slot = vid - rect_base;\n";
        for (uint32_t slot = 0; slot < 3; ++slot) {
            const char* value = slot == 0 ? "a" : slot == 1 ? "b" : "c";
            out << "\t\tif (slot == " << slot << "u) return ";
            out << FinishPosition(value);
            out << ";\n";
        }
		out << "\t\tKytyStageOut r = b;\n";
		for (const auto& field: out_fields) {
			if (field.type == "float4") {
				out << "\t\tr." << field.name << " = kyty_rect_corner(a." << field.name << ", b." << field.name << ", c."
				    << field.name << ");\n";
			}
		}
		out << "\t\treturn " << FinishPosition("r") << ";\n\t}\n";
        out << "\treturn ";
        out << FinishPosition("kyty_vs_impl(ab, pc_data, sizes, vid, iid)");
        out << ";\n}\n";
	}

	EmitResult result;
	result.source      = out.str();
	result.unsupported = unsupported;
	result.success     = unsupported.empty();
	return result.source;
}

} // namespace

bool Wave64Pair(ShaderType stage, uint32_t wave_size, ShaderStageInputInfo input_info, uint64_t shader_hash) {
	static const bool s_on = [] {
		// On by default (KYTY_MSL_WAVE64=0 turns it off). RDNA compute kernels assume one 64-lane wave (LDS handed between lanes with no
		// barrier, cross-lane operations over 64 lanes); a 64-thread Metal group is two 32-lane simdgroups that do not run in lockstep, so
		// without the pair lowering every reduction / lighting kernel races and the menu is noise and streaks. An earlier note recorded
		// crashes in the loading phase with it on; that did not reproduce in the ~25 launches of 2026-10-27..11-01 (all survived 150-420 s).
		const char* value = std::getenv("KYTY_MSL_WAVE64");
		return value == nullptr || value[0] != '0';
	}();
	if (!s_on || stage != ShaderType::Compute || wave_size != 64u) return false;
	static const std::pair<uint32_t, uint32_t> s_range = [] {
		uint32_t lo = 0, hi = 256;
		if (const char* value = std::getenv("KYTY_MSL_WAVE64_RANGE")) std::sscanf(value, "%u,%u", &lo, &hi);
		return std::pair<uint32_t, uint32_t> {lo, hi};
	}();
	if (shader_hash != 0) {
		const uint32_t bucket = static_cast<uint32_t>((shader_hash >> 4) & 255u);
		if (bucket < s_range.first || bucket >= s_range.second) return false;
		// KYTY_MSL_WAVE64_SKIP=<hash>[,<hash>...]: these kernels keep the plain 32-lane lowering (per-kernel A/B).
		static const std::vector<uint64_t> s_skip = [] {
			std::vector<uint64_t> v;
			for (const char* p = std::getenv("KYTY_MSL_WAVE64_SKIP"); p != nullptr && *p != '\0';) {
				char* end = nullptr;
				v.push_back(std::strtoull(p, &end, 0));
				if (end == p) break;
				p = *end == ',' ? end + 1 : end;
			}
			return v;
		}();
		if (std::find(s_skip.begin(), s_skip.end(), shader_hash) != s_skip.end()) return false;
	}
	const auto* cs = ShaderWorkgroupInput(stage, input_info);
	if (cs == nullptr || cs->host_subgroup_size != 32u) return false;
	const uint32_t total = std::max(cs->threads_num[0], 1u) * std::max(cs->threads_num[1], 1u) * std::max(cs->threads_num[2], 1u);
	// Whole waves only: a partial wave would need the lanes that never launched masked out of EXEC (the frontend does that for the
	// unpaired lowering, not for this one).
	return total >= 64u && total % 64u == 0u;
}

namespace {
std::mutex                                          s_pair_mutex;
std::unordered_map<uint64_t, std::pair<bool, uint32_t>> s_pair_by_hash;
} // namespace

bool Wave64PairCompiled(uint64_t shader_hash, bool* pair, uint32_t* threads) {
	std::lock_guard<std::mutex> lock(s_pair_mutex);
	const auto it = s_pair_by_hash.find(shader_hash);
	if (it == s_pair_by_hash.end()) return false;
	if (pair != nullptr) *pair = it->second.first;
	if (threads != nullptr) *threads = it->second.second;
	return true;
}

EmitResult EmitProgram(const IR::Program& program, ShaderStageInputInfo input_info) {
    if(program.stage==ShaderType::Local || program.stage==ShaderType::TessellationControl || program.stage==ShaderType::TessellationEvaluation)
        return {.unsupported={"native tessellation requires explicit patch ABI"}};
	Emitter emitter(program, std::move(input_info));
	EmitResult result;
	result.source      = emitter.Emit();
	result.wave64_pair = emitter.pair_;
	result.device_lds_dwords = emitter.UsesDeviceLds() ? emitter.LdsDwords() : 0u;
	if (program.stage == ShaderType::Compute) {
		const auto* cs = ShaderWorkgroupInput(program.stage, emitter.input_info);
		std::lock_guard<std::mutex> lock(s_pair_mutex);
		s_pair_by_hash[program.shader_hash] = {emitter.pair_, cs == nullptr ? 0u : std::max(cs->threads_num[0], 1u) * std::max(cs->threads_num[1], 1u) * std::max(cs->threads_num[2], 1u)};
	}
	result.unsupported = emitter.unsupported;
	result.success     = emitter.unsupported.empty();
	return result;
}

bool ReflectTessellationLayout(const IR::Program& program,ShaderStageInputInfo input_info,TessellationLayout& layout,std::string& error) {
    if(!input_info.vertex) { error="missing patch stage metadata";return false; }
    layout={};
    layout.local_stride=input_info.vertex->tess.ls_stride;
    layout.control_stride=input_info.vertex->tess.hs_stride;
    const uint32_t factor_count=NativeTessellationFactorCount(input_info.vertex->tess.domain);
    if(!factor_count){error="unsupported patch domain";return false;}
    uint32_t lo=UINT32_MAX,hi=0, factors=0;
    for(const auto* block:program.blocks) for(const auto& inst:*block) {
        if(program.stage==ShaderType::TessellationControl &&
           inst.GetOpcode()==IR::ValueOpcode::GetTessellationAttribute &&
           inst.Arg(0).U32()==uint32_t(IR::TessellationAttribute::ControlOutput))
            layout.control_readback=true;
        if(inst.GetOpcode()!=IR::ValueOpcode::SetTessellationAttribute)continue;
        const auto kind=static_cast<IR::TessellationAttribute>(inst.Arg(0).U32());
        if(kind!=IR::TessellationAttribute::PatchOutput && kind!=IR::TessellationAttribute::Factor)continue;
        const auto addr=inst.Arg(1).Resolve();
        if(program.stage!=ShaderType::TessellationControl || !addr.IsImmediate() || addr.U32()>32764u || (addr.U32()&3u)) {
            error="dynamic, unaligned or out-of-range patch/factor write";return false;
        }
        if(kind==IR::TessellationAttribute::Factor) {
            if(addr.U32()>=factor_count*4u) {error="unsupported factor slot";return false;}
            factors|=1u<<(addr.U32()/4u);
        } else {lo=std::min(lo,addr.U32());hi=std::max(hi,addr.U32()+4u);}
    }
    if(program.stage==ShaderType::TessellationControl && factors!=((1u<<factor_count)-1u)) {error="patch requires every factor explicitly written";return false;}
    // Round to a 16-byte boundary to keep adjacent patch records separate
    // and preserve the padding of 128-bit guest ring slots.
    if(hi>lo){layout.patch_base=lo&~15u;layout.patch_bytes=((hi+15u)&~15u)-layout.patch_base;}
    return true;
}

// Recognize the RDNA register-index waterfall, not arbitrary subgroup
// communication. A local invocation independently computes its own lane;
// the loop selects all lanes with the same index then removes them from EXEC.
// Each accepted ballot must be used exclusively as an any-active loop test.
static bool ValidatePatchWaterfalls(const IR::Program& program,bool allow_local_loops=false,bool subgroup_prefix=false) {
    using namespace IR;
    std::unordered_set<const Inst*> first_lanes,validated;
    std::unordered_set<const Block*> waterfall_headers;
    for(const auto* block:program.blocks) for(const auto& inst:*block) {
        if(inst.GetOpcode()==ValueOpcode::ReadFirstLane) first_lanes.insert(&inst);
        if(inst.GetOpcode()!=ValueOpcode::Ballot || subgroup_prefix)continue;
        const auto* remaining=inst.Arg(0).Resolve().TryInstruction();
        if(!remaining || remaining->GetOpcode()!=ValueOpcode::LogicalAnd) return false;
        const auto* negate=remaining->Arg(1).Resolve().TryInstruction();
        if(!negate || negate->GetOpcode()!=ValueOpcode::LogicalNot)return false;
        const auto* selected=negate->Arg(0).Resolve().TryInstruction();
        if(!selected || selected->GetOpcode()!=ValueOpcode::LogicalAnd)return false;
        const auto* equal=selected->Arg(1).Resolve().TryInstruction();
        if(!equal || equal->GetOpcode()!=ValueOpcode::IEqual32)return false;
        const auto* first=equal->Arg(0).Resolve().TryInstruction();
        if(!first || first->GetOpcode()!=ValueOpcode::ReadFirstLane ||
           first->Arg(0).Resolve()!=equal->Arg(1).Resolve() ||
           first->Arg(1).Resolve()!=selected->Arg(0).Resolve() ||
           !first->Arg(1).IsPhi() || !remaining->Arg(0).IsPhi() ||
           first->Parent()!=block || remaining->Parent()!=block || first->UseCount()<2u)
            return false;
        // Both phi values represent the saved active set. Their back edges
        // must use precisely the remaining-mask expression for this loop.
        const auto* active=first->Arg(1).Resolve().TryInstruction();
        const auto* saved=remaining->Arg(0).Resolve().TryInstruction();
        if(active->Parent()!=saved->Parent() || active->NumArgs()!=2 || saved->NumArgs()!=2)
            return false;
        bool back=false, entry=false;
        for(size_t i=0;i<2;++i) {
            const auto* pred=active->PhiBlock(i);
            size_t j=saved->PhiBlock(0)==pred ? 0 : 1;
            if(saved->PhiBlock(j)!=pred || active->Arg(i).Resolve()!=saved->Arg(j).Resolve())
                return false;
            if(pred==block) back=active->Arg(i).Resolve().TryInstruction()==remaining;
            else entry=active->Arg(i).Resolve().GetType()==Type::U1;
        }
        if(!back || !entry)return false;
        for(const auto& use:first->Uses()) if(use.user!=equal) {
            const auto* mask=use.user;
            if(mask->GetOpcode()!=ValueOpcode::BitwiseAnd32 || mask->Parent()!=block ||
               !mask->Arg(1).IsImmediate() || mask->Arg(1).U32()!=255u)return false;
        }
        if(inst.UseCount()!=2u)return false;
        const Inst* low=nullptr,*high=nullptr;
        for(const auto& use:inst.Uses()) {
            const auto* extract=use.user;
            if(extract->GetOpcode()!=ValueOpcode::CompositeExtractU32x4 || !extract->Arg(1).IsImmediate() ||
               extract->UseCount()!=1u || extract->Parent()!=block)return false;
            if(extract->Arg(1).U32()==0u)low=extract;
            else if(extract->Arg(1).U32()==1u)high=extract;
            else return false;
        }
        if(!low || !high)return false;
        const auto* combine=low->Uses().front().user;
        if(combine!=high->Uses().front().user || combine->GetOpcode()!=ValueOpcode::BitwiseOr32 ||
           combine->UseCount()!=1u)return false;
        const auto* test=combine->Uses().front().user;
        if(test->GetOpcode()!=ValueOpcode::INotEqual32 || !test->Arg(1).IsImmediate() ||
           test->Arg(1).U32()!=0u || test->UseCount()!=1u)return false;
        const auto* ref=test->Uses().front().user;
        if(ref->GetOpcode()!=ValueOpcode::ConditionRef)return false;
        // No memory side effects are permitted in the waterfall body.
        for(const auto& op:*block) {
            if(op.MayHaveSideEffects() && op.GetOpcode()!=ValueOpcode::Reference &&
               op.GetOpcode()!=ValueOpcode::ReferenceU32)return false;
        }
        if(program.stage==ShaderType::TessellationControl) {
            const auto header=std::ranges::find(program.blocks,active->Parent());
            const auto latch=std::ranges::find(program.blocks,block);
            if(header==program.blocks.end() || latch==program.blocks.end())return false;
            const auto& h=program.block_info[header-program.blocks.begin()];
            const auto& l=program.block_info[latch-program.blocks.begin()];
            if(!h.terminator.loop_header || h.terminator.true_block!=l.id ||
               l.terminator.true_block!=h.id || l.terminator.false_block!=h.terminator.merge_block ||
               (l.condition.Resolve().TryInstruction()!=test && l.condition.Resolve().TryInstruction()!=ref))return false;
            waterfall_headers.insert(active->Parent());
        }
        validated.insert(first);
    }
    if(program.stage==ShaderType::TessellationControl && !allow_local_loops)
        for(size_t i=0;i<program.blocks.size();++i)
            if(program.block_info[i].terminator.loop_header && !waterfall_headers.contains(program.blocks[i]))return false;
    return validated==first_lanes;
}

// Evaluate only integer expressions whose value is provably determined by
// the native control invocation index. Unknown data and phi values remain
// unknown; this deliberately over-approximates possible branch paths.
static std::optional<uint32_t> PatchLaneConstant(IR::Value value,uint32_t lane,
        std::unordered_map<const IR::Inst*,std::optional<uint32_t>>& memo,unsigned depth=0) {
    using namespace IR;
    if(depth>128)return std::nullopt;
    value=value.Resolve();
    if(value.IsImmediate()) {
        if(value.GetType()==Type::U1)return uint32_t(value.U1());
        if(value.GetType()==Type::U32)return value.U32();
        return std::nullopt;
    }
    const auto* inst=value.TryInstruction();if(!inst)return std::nullopt;
    if(auto it=memo.find(inst);it!=memo.end())return it->second;
    memo.emplace(inst,std::nullopt);
    const auto arg=[&](unsigned i){return PatchLaneConstant(inst->Arg(i),lane,memo,depth+1);};
    const auto evaluate=[&]()->std::optional<uint32_t>{
        const auto op=inst->GetOpcode();
        if(op==ValueOpcode::LaneId)return lane;
        if(op==ValueOpcode::GetBuiltin && inst->Arg(0).IsImmediate() && inst->Arg(0).U32()==uint32_t(StageInputKind::InvocationId))return lane;
        if(op==ValueOpcode::Phi || !inst->NumArgs())return std::nullopt;
        const auto a=arg(0);
        if(op==ValueOpcode::Identity || op==ValueOpcode::ConditionRef)return a;
        if(op==ValueOpcode::LogicalNot)return a?std::optional<uint32_t>(!*a):std::nullopt;
        if(op==ValueOpcode::BitCount32)return a?std::optional<uint32_t>(std::popcount(*a)):std::nullopt;
        if(op==ValueOpcode::BitwiseNot32)return a?std::optional<uint32_t>(~*a):std::nullopt;
        if(op==ValueOpcode::SelectU32 || op==ValueOpcode::SelectU1){if(a)return arg(*a?1:2);const auto b=arg(1),c=arg(2);return b && c && b==c?b:std::nullopt;}
        if(inst->NumArgs()<2)return std::nullopt;
        const auto b=arg(1);
        if(op==ValueOpcode::LogicalAnd && ((a && !*a)||(b && !*b)))return 0u;
        if(op==ValueOpcode::LogicalOr && ((a && *a)||(b && *b)))return 1u;
        if(!a || !b)return std::nullopt;
        switch(op){
            case ValueOpcode::IAdd32:return *a+*b;case ValueOpcode::ISub32:return *a-*b;case ValueOpcode::IMul32:return *a**b;
            case ValueOpcode::ShiftLeftLogical32:return *a<<(*b&31u);case ValueOpcode::ShiftRightLogical32:return *a>>(*b&31u);
            case ValueOpcode::BitwiseAnd32:return *a&*b;case ValueOpcode::BitwiseOr32:return *a|*b;case ValueOpcode::BitwiseXor32:return *a^*b;
            case ValueOpcode::ULessThan32:return *a<*b;case ValueOpcode::ULessThanEqual32:return *a<=*b;
            case ValueOpcode::UGreaterThan32:return *a>*b;case ValueOpcode::UGreaterThanEqual32:return *a>=*b;
            case ValueOpcode::IEqual32:return *a==*b;case ValueOpcode::INotEqual32:return *a!=*b;
            case ValueOpcode::LogicalAnd:return bool(*a)&&bool(*b);case ValueOpcode::LogicalOr:return bool(*a)||bool(*b);case ValueOpcode::LogicalXor:return bool(*a)!=bool(*b);
            default:return std::nullopt;
        }
    };
    const auto result=evaluate();memo[inst]=result;return result;
}

// Native ballot is exact only if the entire participating guest mask is in
// lanes 0..31 of this isolated patch's wave64. Permit straight-line ballot
// and scalar write-lane sites before the split replay's first control read.
// A write-lane scalar must be immediate or a same-block ballot component;
// arbitrary cross-half shuffles, collective loops and late collectives
// still require a different lowering. Never pretend a ballot is one bit.
bool ValidatePatchSubgroupPrefix(const IR::Program& program) {
    using namespace IR;
    const size_t n=program.blocks.size();
    if(program.stage!=ShaderType::TessellationControl || program.wave_size!=64 || !n || program.block_info.size()!=n)return false;
    std::unordered_map<uint32_t,size_t> ids;
    for(size_t i=0;i<n;++i)if(!ids.emplace(program.block_info[i].id,i).second)return false;
    std::vector<std::vector<size_t>> edges(n);std::vector<bool> collective(n),read(n);
    bool found=false;
    for(size_t i=0;i<n;++i){
        const auto& term=program.block_info[i].terminator;
        const auto push=[&](uint32_t id){auto it=ids.find(id);if(it==ids.end())return false;edges[i].push_back(it->second);return true;};
        if(term.kind==CFG::TerminatorKind::Branch || term.kind==CFG::TerminatorKind::ConditionalBranch){if(!push(term.true_block) || (term.kind==CFG::TerminatorKind::ConditionalBranch && !push(term.false_block)))return false;}
        else if(term.kind!=CFG::TerminatorKind::Return)return false;
        std::unordered_set<const Inst*> ballots;
        for(const auto& inst:*program.blocks[i]){
            const auto op=inst.GetOpcode();
            if(op==ValueOpcode::GetTessellationAttribute && inst.Arg(0).IsImmediate() && inst.Arg(0).U32()==uint32_t(TessellationAttribute::ControlOutput))read[i]=true;
            if(op!=ValueOpcode::Ballot && op!=ValueOpcode::WriteLane)continue;
            if(read[i] || term.loop_header)return false;
            collective[i]=true;found=true;
            if(op==ValueOpcode::Ballot){ballots.insert(&inst);continue;}
            const auto lane=inst.Arg(2).Resolve(),source=inst.Arg(1).Resolve();
            if(!lane.IsImmediate() || lane.GetType()!=Type::U32 || lane.U32()>=32)return false;
            if(source.IsImmediate() && source.GetType()==Type::U32)continue;
            const auto* extract=source.TryInstruction();
            if(!extract || extract->GetOpcode()!=ValueOpcode::CompositeExtractU32x4 || !extract->Arg(1).IsImmediate() || extract->Arg(1).U32()>=4 || !ballots.contains(extract->Arg(0).Resolve().TryInstruction()))return false;
        }
    }
    if(!found)return false;
    for(size_t i=0;i<n;++i)if(collective[i] || read[i]){
        std::vector<bool> seen(n);auto work=edges[i];
        while(!work.empty()){
            const auto j=work.back();work.pop_back();
            if((collective[i] && j==i) || (read[i] && collective[j]))return false;
            if(seen[j])continue;seen[j]=true;for(auto next:edges[j])work.push_back(next);
        }
    }
    // Explore all possible paths independently for every upper-half lane.
    // Unknown conditions take both edges, never an assumed active mask.
    for(uint32_t lane=32;lane<64;++lane){
        std::unordered_map<const Inst*,std::optional<uint32_t>> memo;
        std::vector<bool> seen(n);std::vector<size_t> work{0};
        while(!work.empty()){
            const auto i=work.back();work.pop_back();if(seen[i])continue;seen[i]=true;
            if(collective[i])return false;
            if(edges[i].size()==2){
                const auto cond=PatchLaneConstant(program.block_info[i].condition,lane,memo);
                if(cond){work.push_back(edges[i][*cond?0:1]);continue;}
            }
            for(auto next:edges[i])work.push_back(next);
        }
    }
    return true;
}

// The replay prefix must be deterministic and externally
// read-only. Reject any path (including a loop back-edge) where a
// ControlOutput read can precede a ControlOutput write. Such a shader
// needs a different synchronization protocol, not a replay.
static bool ValidatePatchControlReadback(const IR::Program& program,bool subgroup_prefix=false) {
    using namespace IR;
    std::unordered_map<uint32_t,size_t> ids;
    for(size_t i=0;i<program.block_info.size();++i)ids.emplace(program.block_info[i].id,i);
    const auto output=[&](const Inst& inst,ValueOpcode op) {
        return inst.GetOpcode()==op && inst.Arg(0).IsImmediate() &&
               inst.Arg(0).U32()==uint32_t(TessellationAttribute::ControlOutput);
    };
    std::vector<bool> after_read(program.blocks.size(),false);
    std::vector<size_t> work;
    const auto propagate=[&](size_t i) {
        const auto& term=program.block_info[i].terminator;
        if(term.kind!=CFG::TerminatorKind::Branch && term.kind!=CFG::TerminatorKind::ConditionalBranch)return;
        const auto push=[&](uint32_t id) {
            auto it=ids.find(id);
            if(it!=ids.end() && !after_read[it->second]){after_read[it->second]=true;work.push_back(it->second);}
        };
        push(term.true_block);
        if(term.kind==CFG::TerminatorKind::ConditionalBranch)push(term.false_block);
    };
    for(size_t i=0;i<program.blocks.size();++i) {
        bool read=false;
        for(const auto& inst:*program.blocks[i]) {
            const auto op=inst.GetOpcode();
            if((!subgroup_prefix && (op==ValueOpcode::Ballot || op==ValueOpcode::WriteLane)) || op==ValueOpcode::ReadFirstLane ||
               op==ValueOpcode::ReadLane ||
               op==ValueOpcode::DppMoveU32 || op==ValueOpcode::DppUpdateU32 ||
               op==ValueOpcode::BpermuteU32 || op==ValueOpcode::Permlane16U32 ||
               op==ValueOpcode::SwizzleU32 || op==ValueOpcode::BvhIntersect)
                return false;
            if(inst.MayHaveSideEffects() && op!=ValueOpcode::SetTessellationAttribute &&
               op!=ValueOpcode::Barrier && op!=ValueOpcode::Reference &&
               op!=ValueOpcode::ReferenceU32)return false;
            if(output(inst,ValueOpcode::GetTessellationAttribute))read=true;
            if(read && output(inst,ValueOpcode::SetTessellationAttribute))return false;
        }
        if(read)propagate(i);
    }
    while(!work.empty()) {
        const auto i=work.back();work.pop_back();
        for(const auto& inst:*program.blocks[i])
            if(output(inst,ValueOpcode::SetTessellationAttribute))return false;
        propagate(i);
    }
    return true;
}

// A reconverged barrier must be reached exactly once by every lane, with
// no replay early exit or bounded loop exit on any path before it.
bool ValidateTessellationBarrierFlow(const IR::Program& program) {
    using namespace IR;
    const size_t n=program.blocks.size();
    if(!n || program.block_info.size()!=n)return false;
    std::unordered_map<uint32_t,size_t> ids;
    for(size_t i=0;i<n;++i)if(!ids.emplace(program.block_info[i].id,i).second)return false;
    std::vector<std::vector<size_t>> edges(n);
    std::vector<bool> has_barrier(n),has_read(n),read_before_barrier(n);
    for(size_t i=0;i<n;++i) {
        const auto& term=program.block_info[i].terminator;
        const auto push=[&](uint32_t id){const auto it=ids.find(id);if(it==ids.end())return false;edges[i].push_back(it->second);return true;};
        if(term.kind==CFG::TerminatorKind::Branch || term.kind==CFG::TerminatorKind::ConditionalBranch) {
            if(!push(term.true_block) || (term.kind==CFG::TerminatorKind::ConditionalBranch && !push(term.false_block)))return false;
        } else if(term.kind!=CFG::TerminatorKind::Return)return false;
        for(const auto& inst:*program.blocks[i]) {
            if(inst.GetOpcode()==ValueOpcode::GetTessellationAttribute && inst.Arg(0).IsImmediate() && inst.Arg(0).U32()==uint32_t(TessellationAttribute::ControlOutput))has_read[i]=true;
            if(inst.GetOpcode()==ValueOpcode::Barrier){has_barrier[i]=true;if(has_read[i])read_before_barrier[i]=true;}
        }
    }
    for(size_t barrier=0;barrier<n;++barrier)if(has_barrier[barrier]) {
        if(read_before_barrier[barrier] || program.block_info[barrier].terminator.loop_header)return false;
        std::vector<uint8_t> state(n);
        const auto all_reach=[&](auto&& self,size_t i,uint32_t depth)->bool {
            if(i==barrier)return true;
            if(depth>256 || state[i]==1 || has_read[i] || edges[i].empty() || program.block_info[i].terminator.loop_header)return false;
            if(state[i]==2)return true;
            state[i]=1;
            for(auto next:edges[i])if(!self(self,next,depth+1))return false;
            state[i]=2;return true;
        };
        if(!all_reach(all_reach,0,0))return false;
        // Disallow back edges to this barrier, not loops strictly after it.
        std::vector<bool> seen(n);auto work=edges[barrier];
        while(!work.empty()){const auto i=work.back();work.pop_back();if(i==barrier)return false;if(seen[i])continue;seen[i]=true;for(auto next:edges[i])work.push_back(next);}
    }
    return true;
}

// For the split readback ABI, the host executes the original prefix on all
// lanes in phase 0 and the read-only replay in phase 1, separated by a full
// buffer barrier (or a distinct ordered compute encoder). Cross-lane output
// reads are permitted only after a guest barrier on every reachable path;
// no control output store may follow a read (ValidatePatchControlReadback).
// This replaces synchronization, not guest arithmetic or output writes.
bool ValidateReplayDispatchBarriers(const IR::Program& program) {
    using namespace IR;
    // A proven lower-half subgroup prefix is replayable too: every
    // collective precedes control reads/exits, executes on the same SIMD32
    // lanes, and has no external writes or remaining LDS. The dispatch
    // boundary, not a divergent threadgroup barrier, orders CP readback.
    const bool subgroup_prefix=ValidatePatchSubgroupPrefix(program);
    if(program.stage!=ShaderType::TessellationControl || !ValidatePatchControlReadback(program,subgroup_prefix) || program.blocks.empty() || program.blocks.size()!=program.block_info.size())return false;
    const auto n=program.blocks.size();std::unordered_map<uint32_t,size_t> ids;
    for(size_t i=0;i<n;++i)if(!ids.emplace(program.block_info[i].id,i).second)return false;
    for(const auto* block:program.blocks)for(const auto& inst:*block) {
        if(SharedAccessOf(inst.GetOpcode())!=SharedAccess::None)return false;
        if(inst.GetOpcode()==ValueOpcode::GetTessellationAttribute) {
            const auto kind=inst.Arg(0).U32();
            if(kind!=uint32_t(TessellationAttribute::ControlInput) && kind!=uint32_t(TessellationAttribute::ControlOutput))return false;
        }
        if(inst.GetOpcode()==ValueOpcode::SetTessellationAttribute) {
            const auto kind=inst.Arg(0).U32();
            if(kind!=uint32_t(TessellationAttribute::ControlOutput) && kind!=uint32_t(TessellationAttribute::PatchOutput) && kind!=uint32_t(TessellationAttribute::Factor))return false;
        }
    }
    // Two-state reachability: a guest barrier must follow the last control
    // store on any path to a cross-lane read. Track both states at merges and
    // loops; do not assume predicates are uniform or silently skip a path.
    std::vector<uint8_t> seen(n);std::vector<std::pair<size_t,bool>> work{{0,false}};bool found_read=false;
    while(!work.empty()) {
        auto [i,ordered]=work.back();work.pop_back();const uint8_t mask=ordered?2:1;if(seen[i]&mask)continue;seen[i]|=mask;
        for(const auto& inst:*program.blocks[i]) {
            if(inst.GetOpcode()==ValueOpcode::Barrier)ordered=true;
            if(inst.GetOpcode()==ValueOpcode::SetTessellationAttribute && inst.Arg(0).U32()==uint32_t(TessellationAttribute::ControlOutput))ordered=false;
            if(inst.GetOpcode()==ValueOpcode::GetTessellationAttribute && inst.Arg(0).U32()==uint32_t(TessellationAttribute::ControlOutput)) {
                if(!ordered)return false;found_read=true;
            }
        }
        const auto& term=program.block_info[i].terminator;
        const auto push=[&](uint32_t id){const auto it=ids.find(id);if(it==ids.end())return false;work.emplace_back(it->second,ordered);return true;};
        if(term.kind==CFG::TerminatorKind::Branch || term.kind==CFG::TerminatorKind::ConditionalBranch) {
            if(!push(term.true_block) || (term.kind==CFG::TerminatorKind::ConditionalBranch && !push(term.false_block)))return false;
        } else if(term.kind!=CFG::TerminatorKind::Return)return false;
    }
    return found_read;
}

EmitResult EmitTessellationProgram(const IR::Program& program,ShaderStageInputInfo input_info,const TessellationLayout& layout) {
    const auto* vertex=input_info.vertex;
    if(!vertex || (program.stage!=ShaderType::Local && program.stage!=ShaderType::TessellationControl && program.stage!=ShaderType::TessellationEvaluation))
        return {.unsupported={"invalid tessellation stage"}};
    const auto& t=vertex->tess;
        if(!NativeTessellationShape(t.input_control_points,t.output_control_points,t.domain,t.partitioning,t.output_topology) ||
        t.ls_stride!=layout.local_stride || t.hs_stride!=layout.control_stride || layout.local_stride==0 || layout.control_stride==0 ||
        layout.local_stride>32768 || layout.control_stride>8192 || layout.patch_bytes>32768 ||
        ((layout.local_stride|layout.control_stride|layout.patch_base|layout.patch_bytes)&3u)!=0 ||
        uint64_t(layout.patch_base)+layout.patch_bytes>UINT32_MAX)
        return {.unsupported={"unsupported patch ABI (requires 1..32 input and output CP, triangle or quad, integer/pow2/fractional-odd/fractional-even CW/CCW and aligned storage)"}};
    if(program.stage==ShaderType::TessellationEvaluation && std::ranges::none_of(program.info.outputs,[](const auto& o){return o.kind==IR::StageOutputKind::Position && o.index==0;}))
        return {.unsupported={"patch evaluation has no position export"}};
    if (program.stage!=ShaderType::TessellationControl && std::ranges::any_of(program.info.buffers,[](const auto& b){return (b.packed_stride & (1u<<20u))!=0u;}))
        return {.unsupported={"patch local/evaluation ADD_TID buffer is not supported"}};
    const bool subgroup_prefix=layout.control_readback && ValidatePatchSubgroupPrefix(program);
    if(layout.control_readback &&
       (program.stage!=ShaderType::TessellationControl || !ValidatePatchControlReadback(program,subgroup_prefix)))
        return {.unsupported={"patch control readback is not a lane-local read-only replay after independent stores"}};
    if((program.stage==ShaderType::Local || program.stage==ShaderType::TessellationControl) && !ValidatePatchWaterfalls(program,layout.control_readback,subgroup_prefix))
        return {.unsupported={"patch wave operations are not a proven register-index waterfall"}};
    // True LDS should have been lowered to inter-stage attributes. Ignore
    // obsolete metadata only; do not accept remaining LDS/GDS instructions.
    for(const auto* block:program.blocks) for(const auto& inst:*block) {
        if(IR::SharedAccessOf(inst.GetOpcode())!=IR::SharedAccess::None)
            return {.unsupported={"unlowered shared memory in patch stage"}};
    }
    // Prototype control dispatch uses one 64-thread group per patch. It
    // supports the captured shader's entry barrier and lane IDs, not arbitrary
    // subgroup communication or divergent barriers.
    if(program.stage==ShaderType::TessellationControl && (program.dispatcher_fallback ||
        std::ranges::any_of(program.block_info,[](const auto& b){return b.terminator.kind==CFG::TerminatorKind::IndirectBranch;})))
        return {.unsupported={"patch control requires structured direct branches"}};
    bool linear_prefix=true, needs_reconvergence_proof=false;
    for(size_t i=0;i<program.blocks.size();++i) {
        for(const auto& inst:*program.blocks[i]) {
            if(inst.GetOpcode()==ValueOpcode::Barrier && !linear_prefix)needs_reconvergence_proof=true;
        }
        const auto& term=program.block_info.at(i).terminator;
        linear_prefix &= term.kind==CFG::TerminatorKind::Branch && !term.loop_header && i+1<program.blocks.size() && term.true_block==program.block_info[i+1].id;
    }
    TessellationLayout emitted_layout=layout;
    emitted_layout.subgroup_control_prefix=subgroup_prefix;
    if((needs_reconvergence_proof && !layout.control_readback) ||
       (layout.control_readback && !ValidateTessellationBarrierFlow(program))) {
        if(!layout.control_readback || !ValidateReplayDispatchBarriers(program))
            return {.unsupported={"patch barrier is not proven uniformly reached once or replaced by ordered replay"}};
        emitted_layout.replay_dispatch_barriers=true;
    }
    Emitter emitter(program,input_info);emitter.tess_layout=&emitted_layout;
    EmitResult result;result.source=emitter.Emit();result.unsupported=std::move(emitter.unsupported);result.success=result.unsupported.empty();
    // A fused LS/HS threadgroup can move one patch ahead of other
    // patches, so external guest writes/atomics and non-local effects
    // must not participate. The accepted native patch ABI already bounds
    // all tessellation attributes to their own patch or invocation and
    // scalarizes validated LS waterfalls. HS barriers are group-local.
    if(result.success && (program.stage==ShaderType::Local || program.stage==ShaderType::TessellationControl) && !program.has_address_writes) {
        bool safe=true;
        for(const auto* block:program.blocks)for(const auto& inst:*block) {
            const auto op=inst.GetOpcode();
            if(!IR::HasSideEffects(op))continue;
            if(op==ValueOpcode::Reference || op==ValueOpcode::ReferenceU32 || op==ValueOpcode::SetTessellationAttribute)continue;
            if(op==ValueOpcode::Barrier && program.stage==ShaderType::TessellationControl)continue;
            safe=false;
        }
        result.patch_phase_fusable=safe;
    }
    if(result.success && program.stage==ShaderType::TessellationControl) {
        const char* fused=std::getenv("KYTY_METAL_TESS_FUSE_FACTORS");
        if(fused && std::string_view(fused)=="1")result.fused_patch_factors=FuseNativePatchFactors(result.source,NativeTessellationFactorCount(t.domain),layout.control_readback,subgroup_prefix);
    }
    return result;
}

} // namespace Libs::Graphics::ShaderRecompiler::Msl
