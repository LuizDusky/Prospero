#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"

#include <algorithm>

#include <queue>

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct ChainResult {
	Value value;
	Inst* write = nullptr;
};

ChainResult SearchChain(Value value, uint32_t lane, uint32_t wave_size) {
	for (;;) {
		value      = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::WriteLane) {
			return {value};
		}
		const auto selector = inst->Arg(2).Resolve();
		if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
			return {value};
		}
		if (selector.U32() % wave_size == lane) {
			return {value, inst};
		}
		value = inst->Arg(0);
	}
}

// Spill registers: a constant-lane read whose chain reaches a WriteLane of that lane on some path
// reads a spilled scalar. Paths that reach a plain vector value instead never wrote the slot, so
// the value there is undefined and any substitute is valid. Lowering such a read to a cross-lane
// shuffle is wrong on hosts where the writing lane can be inactive or absent (Apple pixel waves).
bool IsPossibleToEliminate(Value source, uint32_t lane, uint32_t wave_size, bool& undefined_paths) {
	std::queue<Value>         queue;
	std::unordered_set<Inst*> visited;
	queue.push(source);
	bool found_write = false;
	bool opaque      = false;

	while (!queue.empty()) {
		const auto chain = SearchChain(queue.front(), lane, wave_size);
		queue.pop();
		if (chain.write != nullptr) {
			found_write = true;
			continue;
		}
		// An immediate (an unwritten register reads as 0 after SSA) is the same in every lane,
		// so reading any lane of it yields the immediate itself.
		if (chain.value.Resolve().IsImmediate()) {
			continue;
		}
		auto* inst = chain.value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->NumArgs() == 0) {
			opaque = true;
			continue;
		}
		if (!visited.insert(inst).second) {
			continue;
		}
		for (size_t index = inst->NumArgs(); index-- > 0;) {
			queue.push(inst->Arg(index));
		}
	}
	undefined_paths = opaque && found_write;
	return !opaque || found_write;
}

using PhiMap = std::unordered_map<Inst*, Inst*>;

Value GetRealValue(PhiMap& phi_map, Value source, uint32_t lane, uint32_t wave_size) {
	const auto chain = SearchChain(source, lane, wave_size);
	if (chain.write != nullptr) {
		return chain.write->Arg(1);
	}
	if (chain.value.Resolve().IsImmediate()) {
		return chain.value.Resolve();
	}

	auto* inst = chain.value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->NumArgs() == 0) {
		// Undefined path (the slot was never written here): keep this lane's own value.
		return chain.value.Resolve();
	}
	const auto [entry, is_new] = phi_map.try_emplace(inst);
	if (!is_new) {
		return Value(entry->second);
	}

	auto* block           = inst->Parent();
	auto  insertion_point = std::find_if(block->begin(), block->end(),
	                                     [&](const Inst& candidate) { return &candidate == inst; });
	EXIT_IF(insertion_point == block->end());
	auto& phi = *block->PrependNewInst(insertion_point, ValueOpcode::Phi);
	phi.SetFlags(Type::U32);
	entry->second = &phi;

	std::vector<Value> arguments;
	arguments.reserve(inst->NumArgs());
	for (size_t index = 0; index < inst->NumArgs(); index++) {
		arguments.push_back(GetRealValue(phi_map, inst->Arg(index), lane, wave_size));
	}
	const auto first = arguments.front().Resolve();
	if (std::ranges::all_of(arguments,
	                        [&](Value argument) { return argument.Resolve() == first; })) {
		phi.ReplaceUsesWith(first);
	} else {
		for (size_t index = 0; index < arguments.size(); index++) {
			phi.AddPhiOperand(inst->PhiBlock(index), arguments[index]);
		}
	}
	return Value(&phi);
}

// Dynamic reads of scalar spill slots need no actual subgroup operation if
// every selectable lane has a definite value. Do not use the permissive
// undefined-path rule of the legacy constant-lane optimization here.
uint64_t PossibleLanes(Value value,uint32_t wave_size,unsigned depth=0) {
    const uint64_t full=wave_size==64?UINT64_MAX:UINT32_MAX;
    if(depth>16)return full;
    value=value.Resolve();
    if(value.IsImmediate() && value.GetType()==Type::U32)return uint64_t{1}<<(value.U32()&(wave_size-1));
    auto* inst=value.TryInstruction();if(!inst)return full;
    if(inst->GetOpcode()==ValueOpcode::SelectU32)return PossibleLanes(inst->Arg(1),wave_size,depth+1)|PossibleLanes(inst->Arg(2),wave_size,depth+1);
    if(inst->GetOpcode()==ValueOpcode::BitwiseAnd32){
        for(unsigned i=0;i<2;++i){auto mask=inst->Arg(i).Resolve();if(!mask.IsImmediate() || mask.GetType()!=Type::U32)continue;
            const uint32_t allowed=mask.U32()&(wave_size-1);uint64_t lanes=0;
            for(uint32_t k=0;k<wave_size;++k)if(!(k&~allowed))lanes|=uint64_t{1}<<k;
            return lanes;
        }
    }
    return full;
}

bool DefiniteSpillLane(Value value,uint32_t lane,uint32_t wave_size) {
    // Bound recursive phi traversal; reject cyclic or opaque inputs instead
    // of inferring a defined value from the presence of some write.
    std::unordered_set<Inst*> active;
    unsigned budget=512;
    const auto check=[&](auto&& self,Value v,unsigned depth)->bool{
        if(!budget-- || depth>64)return false;
        const auto chain=SearchChain(v,lane,wave_size);
        if(chain.write)return true;
        if(chain.value.Resolve().IsImmediate() && chain.value.GetType()==Type::U32)return true;
        auto* inst=chain.value.TryInstruction();
        if(!inst || inst->GetOpcode()!=ValueOpcode::Phi || !inst->NumArgs() || !active.insert(inst).second)return false;
        bool good=true;
        for(size_t i=0;i<inst->NumArgs()&&good;++i)good=self(self,inst->Arg(i),depth+1);
        active.erase(inst);return good;
    };
    return check(check,value,0);
}

bool RewriteDynamicSpillRead(Block& block,Inst& inst,uint32_t wave_size) {
    const auto* producer=inst.Arg(0).Resolve().TryInstruction();
    if(!producer || (producer->GetOpcode()!=ValueOpcode::WriteLane && producer->GetOpcode()!=ValueOpcode::Phi))return false;
    const uint64_t lanes=PossibleLanes(inst.Arg(1),wave_size);
    std::vector<uint32_t> choices;
    for(uint32_t lane=0;lane<wave_size;++lane)if(lanes&(uint64_t{1}<<lane)){
        if(!DefiniteSpillLane(inst.Arg(0),lane,wave_size))return false;
        choices.push_back(lane);
    }
    if(choices.empty())return false;
    // Materialize only after proving all possible reads. Preserve dominance
    // by creating selects immediately before the original read.
    auto at=std::find_if(block.begin(),block.end(),[&](const Inst& x){return &x==&inst;});
    if(at==block.end())return false;
    const auto emit=[&](ValueOpcode op,std::initializer_list<Value> args){return Value(&*block.PrependNewInst(at,op,args));};
    const auto selector=emit(ValueOpcode::BitwiseAnd32,{inst.Arg(1),Value(wave_size-1)});
    Value result;
    for(uint32_t lane:choices){
        PhiMap map;auto v=GetRealValue(map,inst.Arg(0),lane,wave_size);
        if(result.IsEmpty())result=v;
        else result=emit(ValueOpcode::SelectU32,{emit(ValueOpcode::IEqual32,{selector,Value(lane)}),v,result});
    }
    inst.ReplaceUsesWith(result);return true;
}

} // namespace

ReadLaneStats EliminateReadLane(Program& program, uint32_t wave_size) {
	ReadLaneStats stats;
	if (wave_size != 32u && wave_size != 64u) {
		return stats;
	}

	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadLane) {
				continue;
			}
			const auto selector = inst.Arg(1).Resolve();
            if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
                if(program.stage==ShaderType::Vertex && RewriteDynamicSpillRead(*block,inst,wave_size))++stats.rewritten_reads;
                continue;
            }

			const auto lane  = selector.U32() % wave_size;
			const auto chain = SearchChain(inst.Arg(0), lane, wave_size);
			if (chain.write != nullptr) {
				inst.ReplaceUsesWith(chain.write->Arg(1));
				stats.rewritten_reads++;
				continue;
			}
			if (chain.value.Resolve().IsImmediate()) {
				inst.ReplaceUsesWith(chain.value.Resolve());
				stats.rewritten_reads++;
				continue;
			}
			auto* producer = chain.value.TryInstruction();
			bool undefined_paths = false;
			if (producer == nullptr || producer->GetOpcode() != ValueOpcode::Phi ||
			    !IsPossibleToEliminate(chain.value, lane, wave_size, undefined_paths)) {
				stats.remaining_reads++;
				continue;
			}
			stats.undefined_path_reads += undefined_paths ? 1u : 0u;

			PhiMap phi_map;
			inst.ReplaceUsesWith(GetRealValue(phi_map, chain.value, lane, wave_size));
			stats.rewritten_reads++;
		}
	}
	return stats;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
