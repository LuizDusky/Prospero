#include "graphics/shader/recompiler/Tessellation.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <vector>
#include <unordered_map>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler {
namespace {

struct TessellationAddress {
	enum class Kind { Unknown, Affine, PackedControlPoint };
	Kind     kind        = Kind::Unknown;
	uint32_t coefficient = 0;
	uint32_t constant    = 0;
    bool operator==(const TessellationAddress&) const = default;
};

uint32_t ReflectTessellationStride(const Decoder::Program& program, bool local,
                                   uint32_t control_points, uint32_t input_stride) {
	using namespace Decoder;
	using Address = TessellationAddress;
	using Kind    = Address::Kind;
	using RegisterState=std::array<Address, IR::NumVectorRegs>;
    RegisterState registers {};
	registers[local ? 3u : 1u] =
	    local ? Address {Kind::Affine, 1u, 0u} : Address {Kind::PackedControlPoint};
	const auto constant = [](uint32_t value) { return Address {Kind::Affine, 0u, value}; };
	const auto read     = [&](const Operand& operand) -> Address {
		if (operand.absolute || operand.negate || operand.sdwa_sext || operand.op_sel ||
		    operand.op_sel_hi || operand.negate_hi || operand.dpp)
			return {};
		Address value;
		if (operand.kind == OperandKind::IntegerInlineConstant ||
		    operand.kind == OperandKind::LiteralConstant) {
			value = constant(operand.value);
		} else if (operand.kind == OperandKind::Vgpr) {
			value = registers.at(operand.reg);
		}
		// The native packed HS ID's low byte is the patch ordinal. The logical
		// interface addresses one patch, as in the frontend's v1 initialization.
		if (value.kind == Kind::PackedControlPoint && operand.sdwa_sel == 0u) return constant(0u);
		return operand.sdwa_sel == 6u ? value : Address {};
	};
	const auto affine = [](uint64_t coefficient, uint64_t offset) {
		return coefficient <= UINT32_MAX && offset <= UINT32_MAX
		           ? Address {Kind::Affine, static_cast<uint32_t>(coefficient),
		                      static_cast<uint32_t>(offset)}
		           : Address {};
	};
	const auto add = [&](Address lhs, Address rhs) {
		return lhs.kind == Kind::Affine && rhs.kind == Kind::Affine
		           ? affine(uint64_t {lhs.coefficient} + rhs.coefficient,
		                    uint64_t {lhs.constant} + rhs.constant)
		           : Address {};
	};
	const auto multiply = [&](Address lhs, Address rhs) {
		if ((lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant == 0u) ||
		    (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant == 0u))
			return constant(0u);
		if (lhs.kind != Kind::Affine || rhs.kind != Kind::Affine) return Address {};
		if (rhs.coefficient != 0u) std::swap(lhs, rhs);
		return rhs.coefficient == 0u ? affine(uint64_t {lhs.coefficient} * rhs.constant,
		                                      uint64_t {lhs.constant} * rhs.constant)
		                             : Address {};
	};
	const auto low24 = [&](Address value) {
		if (value.kind == Kind::Affine && value.coefficient == 0u)
			return constant(value.constant & 0xffffffu);
		return value.kind == Kind::Affine &&
		               uint64_t {value.coefficient} * (control_points - 1u) + value.constant <=
		                   0xffffffu
		           ? value
		           : Address {};
	};
    // The packed HS register is CP << 8 under the isolated-patch ABI.
    // Evaluate a pure integer bit operation over the entire legal control
    // point domain, retaining it only when every result fits a non-wrapping
    // affine expression. This also recognizes masks of the CP bits, not
    // just the zero patch-ordinal byte. Never invent a stride from a
    // non-affine or unknown operand.
    const auto sample=[&](Address a,uint32_t cp)->uint32_t {
        return a.kind==Kind::PackedControlPoint?cp<<8u:a.coefficient*cp+a.constant;
    };
    const auto fits=[&](Address a) {
        return a.kind==Kind::PackedControlPoint || (a.kind==Kind::Affine &&
            uint64_t(a.coefficient)*(control_points-1u)+a.constant<=UINT32_MAX);
    };
    const auto prove_bits=[&](Address lhs,Address rhs,auto operation)->Address {
        if(!fits(lhs) || !fits(rhs))return {};
        const uint32_t first=operation(sample(lhs,0),sample(rhs,0));
        // For a one-point patch evaluate the conceptual CP=1 as well when
        // safe, to retain the actual storage stride rather than zero.
        if(((lhs.kind==Kind::Affine && uint64_t(lhs.coefficient)+lhs.constant>UINT32_MAX) ||
                                 (rhs.kind==Kind::Affine && uint64_t(rhs.coefficient)+rhs.constant>UINT32_MAX)))return {};
        const uint32_t second=operation(sample(lhs,1),sample(rhs,1));
        if(second<first)return {};
        const uint32_t delta=second-first;
        for(uint32_t cp=2;cp<control_points;++cp) {
            const uint64_t expected=uint64_t(first)+uint64_t(delta)*cp;
            if(expected>UINT32_MAX || operation(sample(lhs,cp),sample(rhs,cp))!=expected)return {};
        }
        return affine(delta,first);
    };
	uint32_t stride = 0;
    // Propagate affine address definitions through every reachable branch,
    // merging only identical expressions at joins. A loop can only lose
    // precision: each input register transitions from unseen to one value
    // to Unknown. Validate memory operations after the fixed point, never
    // from the arbitrary linear ordering of instructions.
    const auto transfer=[&](const Instruction& inst,bool validate) {
        const bool local_store =
            inst.opcode == Opcode::DS_WRITE_B32 || inst.opcode == Opcode::DS_WRITE2_B32 ||
            inst.opcode == Opcode::DS_WRITE_B64 || inst.opcode == Opcode::DS_WRITE_B96 ||
            inst.opcode == Opcode::DS_WRITE_B128 || inst.opcode == Opcode::DS_WRITE2_B64 ||
            inst.opcode == Opcode::DS_WRITE2ST64_B32 || inst.opcode == Opcode::DS_WRITE2ST64_B64;
		const bool buffer_store = inst.opcode == Opcode::BUFFER_STORE_DWORD ||
		                          inst.opcode == Opcode::BUFFER_STORE_DWORDX2 ||
		                          inst.opcode == Opcode::BUFFER_STORE_DWORDX3 ||
		                          inst.opcode == Opcode::BUFFER_STORE_DWORDX4;
		const bool control_store =
		    !local && buffer_store && inst.src2.kind == OperandKind::Sgpr && inst.src2.reg == 2u;
        const bool control_read = !local &&
            (inst.opcode == Opcode::DS_READ_B32 || inst.opcode == Opcode::DS_READ2_B32 ||
             inst.opcode == Opcode::DS_READ_B64 || inst.opcode == Opcode::DS_READ_B96 ||
             inst.opcode == Opcode::DS_READ_B128 || inst.opcode == Opcode::DS_READ2_B64 ||
             inst.opcode == Opcode::DS_READ2ST64_B32 || inst.opcode == Opcode::DS_READ2ST64_B64);
		if (validate && ((local && local_store) || control_store || control_read)) {
			const auto address = read(inst.src0);
			if (!control_read) {
                if(address.kind!=Kind::Affine)
                    EXIT("%s tessellation store address is not affine at pc 0x%08x\n",local?"LS":"HS",inst.pc);
                if(address.coefficient) {
                    EXIT_NOT_IMPLEMENTED((address.coefficient&3u)!=0u ||
                                         (stride && stride!=address.coefficient));
                    stride=address.coefficient;
                }
            } else {
                EXIT_IF(!input_stride);
            }
		}
		// Store vdata is a source, despite occupying the decoder's dst field.
		if (local_store || buffer_store || inst.dst.kind != OperandKind::Vgpr) return;
		const auto lhs   = read(inst.src0);
		const auto rhs   = read(inst.src1);
		const auto third = read(inst.src2);
		Address    value;
		switch (inst.opcode) {
            case Opcode::V_BFE_U32:
                if(rhs.kind==Kind::Affine && rhs.coefficient==0 && third.kind==Kind::Affine && third.coefficient==0) {
                    const auto offset=rhs.constant&31u,width=third.constant&31u;
                    value=prove_bits(lhs,constant(0),[&](uint32_t v,uint32_t){return width?(v>>offset)&((1u<<width)-1u):0u;});
                }
                break;
            case Opcode::V_AND_B32:
                if((lhs.kind==Kind::Affine && !lhs.coefficient && !lhs.constant) || (rhs.kind==Kind::Affine && !rhs.coefficient && !rhs.constant))value=constant(0);
                else value=prove_bits(lhs,rhs,[](uint32_t a,uint32_t b){return a&b;});
                break;
            case Opcode::V_OR_B32: value=prove_bits(lhs,rhs,[](uint32_t a,uint32_t b){return a|b;});break;
            case Opcode::V_XOR_B32: value=prove_bits(lhs,rhs,[](uint32_t a,uint32_t b){return a^b;});break;
            case Opcode::V_LSHRREV_B32:
                if(lhs.kind==Kind::Affine && !lhs.coefficient)value=prove_bits(rhs,lhs,[](uint32_t a,uint32_t b){return a>>(b&31u);});
                break;
            case Opcode::V_LSHR_B32:
                if(rhs.kind==Kind::Affine && !rhs.coefficient)value=prove_bits(lhs,rhs,[](uint32_t a,uint32_t b){return a>>(b&31u);});
                break;
            case Opcode::V_MOV_B32: value = lhs; break;
            case Opcode::V_ADD_NC_U32: value = add(lhs,rhs); break;
            case Opcode::V_ADD3_U32: value=add(add(lhs,rhs),third);break;
            case Opcode::V_MUL_LO_U32: value=multiply(lhs,rhs);break;
			case Opcode::V_MUL_U32_U24: value = multiply(low24(lhs), low24(rhs)); break;
			case Opcode::V_MAD_U32_U24: value = add(multiply(low24(lhs), low24(rhs)), third); break;
			case Opcode::V_LSHL_ADD_U32:
				if (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant < 32u)
					value = add(multiply(lhs, constant(1u << rhs.constant)), third);
				break;
			case Opcode::V_LSHLREV_B32:
				if (lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant < 32u)
					value = multiply(rhs, constant(1u << lhs.constant));
				break;
			case Opcode::V_SUB_NC_U32:
				if (lhs.kind == Kind::Affine && rhs.kind == Kind::Affine &&
				    lhs.coefficient >= rhs.coefficient && lhs.constant >= rhs.constant)
					value = affine(lhs.coefficient - rhs.coefficient, lhs.constant - rhs.constant);
				break;
			default: break;
		}
		if (inst.dst.sdwa_sel != 6u || inst.dst.op_sel || inst.dst.omod || inst.dst.clamp ||
		    inst.dst.dpp)
			value = {};
		for (uint32_t index = 0;
		     index < std::max(inst.data_dwords, 1u) && inst.dst.reg + index < registers.size(); index++) {
			registers[inst.dst.reg + index] = {};
		}
        registers.at(inst.dst.reg) = value;
    };
    const size_t count=program.instructions.size();
    EXIT_IF(count==0 || count>65536u);
    std::unordered_map<uint32_t,size_t> indices;
    for(size_t i=0;i<count;++i) indices.emplace(program.instructions[i].pc,i);
    std::vector<RegisterState> incoming(count);
    std::vector<bool> reached(count,false),queued(count,false);
    std::deque<size_t> work;
    const auto enqueue=[&](size_t i,const RegisterState& state) {
        bool changed=!reached[i];
        if(changed) {incoming[i]=state;reached[i]=true;}
        else for(size_t j=0;j<state.size();++j) {
            if(incoming[i][j].kind!=Kind::Unknown && incoming[i][j]!=state[j]) {
                incoming[i][j]={};changed=true;
            }
        }
        if(changed && !queued[i]){queued[i]=true;work.push_back(i);}
    };
    enqueue(0,registers);
    while(!work.empty()) {
        const size_t i=work.front();work.pop_front();queued[i]=false;
        const auto& inst=program.instructions[i];
        registers=incoming[i];transfer(inst,false);
        if(IsDirectBranch(inst.opcode)) {
            const auto target=indices.find(inst.branch_target);
            if(target==indices.end()) EXIT("tessellation reflection invalid branch at pc %08x\n",inst.pc);
            enqueue(target->second,registers);
            if(!IsConditionalBranch(inst.opcode)) continue;
        }
        if(inst.opcode==Opcode::S_ENDPGM || inst.opcode==Opcode::S_SETPC_B64) continue;
        if(i+1<count) enqueue(i+1,registers);
    }
    for(size_t i=0;i<count;++i) if(reached[i]) {
        registers=incoming[i];
        transfer(program.instructions[i],true);
    }
    if(stride==0u) EXIT("%s tessellation stride could not be reflected from %zu instructions (control_points=%u input_stride=%u); see tessellation capture\n",
        local ? "LS" : "HS",program.instructions.size(),control_points,input_stride);
	return stride;
}

const IR::Inst* TessellationBufferBase(const IR::Inst& inst) {
	if (IR::BufferAccessOf(inst.GetOpcode()) == IR::BufferAccess::None || inst.NumArgs() <= 3u)
		return nullptr;
	const auto* base = inst.Arg(3).Resolve().TryInstruction();
	return base != nullptr && base->GetOpcode() == IR::ValueOpcode::TessellationBase ? base
	                                                                                 : nullptr;
}

// A store guarded by A && B can use the active value of a register
// selected by A (or B). Follow only conjuncts and transparent condition
// references; never infer facts from disjunctions or unknown data.
bool ActivePredicateImplies(IR::Value guard,IR::Value required,unsigned depth=0) {
    using namespace IR;
    if(depth>=64)return false;
    guard=guard.Resolve();required=required.Resolve();
    if(guard==required)return true;
    if(required.IsImmediate() && required.GetType()==Type::U1 && required.U1())return true;
    const auto* g=guard.TryInstruction();if(!g)return false;
    if(g->GetOpcode()==ValueOpcode::ConditionRef)return ActivePredicateImplies(g->Arg(0),required,depth+1);
    if(g->GetOpcode()==ValueOpcode::LogicalAnd)return ActivePredicateImplies(g->Arg(0),required,depth+1)||ActivePredicateImplies(g->Arg(1),required,depth+1);
    return false;
}

IR::Value ActiveAddress(IR::Block& block, IR::Block::iterator before, IR::Value value,
                        IR::Value predicate, std::unordered_map<IR::Inst*, IR::Value>& resolved) {
	using namespace IR;
	value        = value.Resolve();
	auto* source = value.TryInstruction();
	if (source == nullptr) return value;
	if (const auto found = resolved.find(source); found != resolved.end()) return found->second;
	if (source->GetOpcode() == ValueOpcode::SelectU32) {
		return ActivePredicateImplies(predicate,source->Arg(0))
		           ? ActiveAddress(block, before, source->Arg(1), predicate, resolved)
		           : value;
	}
    // Ring addresses may contain copies of data VGPRs whose inactive value
    // is unrelated to the address. Rebuild only pure integer expressions
    // under predicates implied by the store's EXEC; leave phis, memory and other
    // predicates alone. This also exposes the separate per-patch ring region.
    switch (source->GetOpcode()) {
        case ValueOpcode::IAdd32:
        case ValueOpcode::ISub32:
        case ValueOpcode::IMul32:
        case ValueOpcode::ShiftLeftLogical32:
        case ValueOpcode::ShiftRightLogical32:
        case ValueOpcode::BitwiseAnd32:
        case ValueOpcode::BitFieldUExtract: break;
        default: return value;
    }
    std::array<Value,3> args{};
    bool changed=false;
    EXIT_IF(source->NumArgs()<2 || source->NumArgs()>args.size());
    for(uint32_t i=0;i<source->NumArgs();++i) {
        args[i]=ActiveAddress(block,before,source->Arg(i),predicate,resolved);
        changed|=args[i]!=source->Arg(i).Resolve();
    }
    if(changed) {
        auto copy=source->NumArgs()==2
            ? block.PrependNewInst(before,source->GetOpcode(),{args[0],args[1]},source->Flags<uint64_t>())
            : block.PrependNewInst(before,source->GetOpcode(),{args[0],args[1],args[2]},source->Flags<uint64_t>());
        value=Value(&*copy);
    }
	resolved.emplace(source, value);
	return value;
}

} // namespace

void AnalyzeTessellationPrograms(std::span<const uint32_t> local, std::span<const uint32_t> control,
                                 ShaderTessellationInputInfo& info, bool use_cache) {
    // Reflection depends only on the shader bytes and the point counts.
    // Bounded, per-thread cache with exact byte comparisons (not addresses
    // or a lossy hash): shader memory may be recycled by the guest.
    struct Entry {
        std::vector<uint32_t> local, control;
        uint32_t input_cp, output_cp, ls, hs;
    };
    static thread_local std::deque<Entry> cache;
    constexpr size_t max_entries=32, max_bytes=256*1024;
    const auto equal=[](const auto& stored, std::span<const uint32_t> code) {
        return stored.size()==code.size() &&
            (code.empty() || std::memcmp(stored.data(),code.data(),code.size_bytes())==0);
    };
    const bool cacheable=use_cache && local.size_bytes()+control.size_bytes()<=max_bytes;
    if(cacheable) {
        for(auto it=cache.begin();it!=cache.end();++it) {
            if(it->input_cp!=info.input_control_points || it->output_cp!=info.output_control_points ||
               !equal(it->local,local) || !equal(it->control,control))continue;
            info.ls_stride=it->ls;info.hs_stride=it->hs;
            if(it!=cache.begin()) {
                auto entry=std::move(*it);cache.erase(it);cache.push_front(std::move(entry));
            }
            return;
        }
    }
    const auto local_program=Decoder::DecodeFrontProgram(local);
    Decoder::Program control_program;
    Decoder::DecodeProgram(control,control_program);
    info.ls_stride=ReflectTessellationStride(local_program,true,info.input_control_points,0u);
    info.hs_stride=ReflectTessellationStride(control_program,false,info.output_control_points,info.ls_stride);
    if(cacheable) {
        cache.push_front({{local.begin(),local.end()},{control.begin(),control.end()},
                          info.input_control_points,info.output_control_points,info.ls_stride,info.hs_stride});
        if(cache.size()>max_entries)cache.pop_back();
    }
    LOGF("Tessellation interface: input_cp=%u output_cp=%u ls_stride=%u hs_stride=%u\n",
         info.input_control_points,info.output_control_points,info.ls_stride,info.hs_stride);
}

void LowerTessellationMemory(IR::Program& program, const CompileOptions& options) {
	using namespace IR;
	if (options.stage != ShaderType::Local && options.stage != ShaderType::TessellationControl &&
	    options.stage != ShaderType::TessellationEvaluation) {
		return;
	}
	const auto& tess = options.input_info.vertex->tess;
	// Ring addresses can reuse data VGPRs. Their inactive values are irrelevant to
	// a store guarded by the same EXEC predicate, but must remain intact elsewhere.
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			if (TessellationBufferBase(*it) == nullptr) continue;
			std::unordered_map<Inst*, Value> resolved;
			it->SetArg(
			    2, ActiveAddress(*block, it, it->Arg(2), it->Arg(it->NumArgs() - 1u), resolved));
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	uint32_t reads = 0, writes = 0, factors = 0;
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto&      inst   = *it;
			const auto shared = SharedAccessOf(inst.GetOpcode());
			const auto buffer = BufferAccessOf(inst.GetOpcode());
			if (shared == SharedAccess::None && buffer == BufferAccess::None) {
				continue;
			}
			const auto&           memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			bool                  write  = false;
			uint32_t              components = 0;
			TessellationAttribute kind;
			Value                 address, predicate;
			if (shared != SharedAccess::None && memory.kind == ResourceKind::Lds) {
				write = shared == SharedAccess::Write;
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u ||
				                     (options.stage == ShaderType::Local
				                          ? !write
				                          : options.stage != ShaderType::TessellationControl ||
				                                shared != SharedAccess::Read));
				kind       = write ? TessellationAttribute::LocalOutput
				                   : TessellationAttribute::ControlInput;
				components = SharedComponentCount(inst.GetOpcode());
				address    = inst.Arg(0);
				predicate  = inst.Arg(inst.NumArgs() - 1u);
			} else if (buffer != BufferAccess::None && memory.kind == ResourceKind::Buffer) {
				const auto* base = TessellationBufferBase(inst);
				if (base == nullptr) {
					continue;
				}
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u || memory.formatted || memory.idxen ||
				                     !memory.offen || buffer == BufferAccess::Atomic);
				write      = buffer == BufferAccess::Write;
				components = BufferComponentCount(inst.GetOpcode());
				address    = inst.Arg(2).Resolve();
				predicate  = inst.Arg(inst.NumArgs() - 1u);
				if (base->Arg(0).U32() == 1u) {
					EXIT_NOT_IMPLEMENTED(!write ||
					                     options.stage != ShaderType::TessellationControl);
					kind = TessellationAttribute::Factor;
					factors += components;
				} else {
					kind = options.stage==ShaderType::TessellationControl
                        ? TessellationAttribute::ControlOutput
                        : TessellationAttribute::EvaluationInput;
                    EXIT_NOT_IMPLEMENTED(write ? options.stage!=ShaderType::TessellationControl :
                        (options.stage!=ShaderType::TessellationEvaluation && options.stage!=ShaderType::TessellationControl));
					if (address.IsImmediate() &&
					    address.U32() >= tess.hs_stride * tess.output_control_points) {
						EXIT_NOT_IMPLEMENTED(!write);
						kind = TessellationAttribute::PatchOutput;
					}
				}
			} else {
				continue;
			}
			const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
				return Value(&*block->PrependNewInst(it, opcode, args));
			};
			std::array<Value, 4> values;
			for (uint32_t component = 0; component < components; component++) {
				const auto offset = memory.offset + 4u * component;
				const auto byte_address =
				    offset == 0u ? address : emit(ValueOpcode::IAdd32, {address, Value(offset)});
				if (write) {
					Value data = shared != SharedAccess::None ? inst.Arg(component + 1u)
					             : components == 1u
					                 ? inst.Arg(4)
					                 : emit(components == 2u   ? ValueOpcode::CompositeExtractU32x2
					                        : components == 3u ? ValueOpcode::CompositeExtractU32x3
					                                           : ValueOpcode::CompositeExtractU32x4,
					                        {inst.Arg(4), Value(component)});
					emit(ValueOpcode::SetTessellationAttribute,
					     {Value(static_cast<uint32_t>(kind)), byte_address, data, predicate});
					writes++;
				} else {
					values[component] =
					    emit(ValueOpcode::GetTessellationAttribute,
					         {Value(static_cast<uint32_t>(kind)), byte_address, predicate});
					reads++;
				}
			}
			if (!write) {
				Value replacement = values[0];
				if (components == 2u)
					replacement =
					    emit(ValueOpcode::CompositeConstructU32x2, {values[0], values[1]});
				if (components == 3u)
					replacement = emit(ValueOpcode::CompositeConstructU32x3,
					                   {values[0], values[1], values[2]});
				if (components == 4u)
					replacement = emit(ValueOpcode::CompositeConstructU32x4,
					                   {values[0], values[1], values[2], values[3]});
				inst.ReplaceUsesWith(replacement);
			}
			inst.Invalidate();
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	RemoveIdentities(program.blocks);
	EliminateDeadCode(program.blocks);
	LOGF("%s tessellation lowering: reads=%u writes=%u factors=%u\n",
	     options.stage == ShaderType::Local                 ? "LS"
	     : options.stage == ShaderType::TessellationControl ? "HS"
	                                                       : "TES",
	     reads, writes, factors);
}

} // namespace Libs::Graphics::ShaderRecompiler
