#pragma once

#include <algorithm>

#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/Waitcnt.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

inline bool IsMetalCoherentWordOpcode(ValueOpcode op) {
    switch (op) {
        case ValueOpcode::ReadConstBuffer:
        case ValueOpcode::LoadBufferU32:
        case ValueOpcode::LoadBufferU32x2:
        case ValueOpcode::LoadBufferU32x3:
        case ValueOpcode::LoadBufferU32x4:
        case ValueOpcode::StoreBufferU32:
        case ValueOpcode::StoreBufferU32x2:
        case ValueOpcode::StoreBufferU32x3:
        case ValueOpcode::StoreBufferU32x4:
        case ValueOpcode::BufferAtomicSwap32:
        case ValueOpcode::BufferAtomicCmpSwap32:
        case ValueOpcode::BufferAtomicIAdd32:
        case ValueOpcode::BufferAtomicISub32:
        case ValueOpcode::BufferAtomicAnd32:
        case ValueOpcode::BufferAtomicOr32:
        case ValueOpcode::BufferAtomicXor32:
        case ValueOpcode::BufferAtomicUMin32:
        case ValueOpcode::BufferAtomicUMax32:
        case ValueOpcode::BufferAtomicSMin32:
        case ValueOpcode::BufferAtomicSMax32:
        case ValueOpcode::BufferAtomicFMin32:
        case ValueOpcode::BufferAtomicFMax32: return true;
        default: return false;
    }
}

// This early gate is independent of descriptor specialization. It is run before
// the first DCE, and again after dead loads have disappeared, before extracting
// uniform-fill/resource plans. Only a loop with both sides of a device protocol
// retains waits. Unrelated shaders keep their historical IR and source keys.
inline bool PreserveMetalDeviceWaits(Program& program, bool requested_loop) {
    bool coherent_read = false, buffer_write = false, read_drain = false, write_drain = false;
    bool dynamic_device_wait = false;
    for (const auto* block : program.blocks) for (const auto& inst : *block) {
        const auto op = inst.GetOpcode();
        if (op == ValueOpcode::Waitcnt) {
            const auto flags = inst.Flags<WaitcntFlags>();
            read_drain |= flags.DeviceDrain() == DeviceWaitDrain::Reads;
            write_drain |= flags.DeviceDrain() == DeviceWaitDrain::Writes;
            dynamic_device_wait |= flags.DynamicDeviceThreshold();
        } else if (BufferAccessOf(op) != BufferAccess::None) {
            const auto& mem = program.memory_info.at(inst.Flags<MemoryFlags>().index);
            if (mem.planning_only || mem.kind != ResourceKind::Buffer) continue;
            coherent_read |= mem.coherent && BufferAccessOf(op) == BufferAccess::Read &&
                             IsMetalCoherentWordOpcode(op) && !mem.formatted && !mem.typed &&
                             mem.data_bits == 32u;
            buffer_write |= BufferAccessOf(op) == BufferAccess::Write ||
                            BufferAccessOf(op) == BufferAccess::Atomic;
        }
    }
    const bool enable = requested_loop && program.stage == ShaderType::Compute &&
                        coherent_read && buffer_write && read_drain && write_drain &&
                        !dynamic_device_wait;
    for (auto* block : program.blocks) for (auto& inst : *block) {
        if (inst.GetOpcode() != ValueOpcode::Waitcnt) continue;
        auto flags = inst.Flags<WaitcntFlags>();
        flags.metal_device_fence = enable && flags.DeviceDrain() != DeviceWaitDrain::None;
        inst.SetFlags(flags);
    }
    return enable;
}

inline bool HasMetalDeviceWaits(const Program& program) {
    for (const auto* block : program.blocks) for (const auto& inst : *block)
        if (inst.GetOpcode() == ValueOpcode::Waitcnt &&
            inst.Flags<WaitcntFlags>().metal_device_fence) return true;
    return false;
}

inline void ClearMetalDeviceWaits(Program& program) {
    for (auto* block : program.blocks) for (auto& inst : *block) {
        if (inst.GetOpcode() != ValueOpcode::Waitcnt) continue;
        auto flags = inst.Flags<WaitcntFlags>();
        flags.metal_device_fence = false;
        inst.SetFlags(flags);
    }
}

// Recheck the actually emitted accesses after specialization and dead descriptor
// dependencies have been removed. Every potentially aliasing buffer word must use
// the same atomic route; subwords, textures and reconstructed BDA pointers are not
// covered by this first implementation.
inline const char* MetalDeviceCoherenceUnsupportedReason(const Program& program) {
    if (program.stage != ShaderType::Compute) return "not-compute";
    bool coherent_read = false, buffer_write = false;
    const auto* binding = FindBinding(program.bindings, DescriptorBindingKind::Buffers);
    for (const auto* block : program.blocks) for (const auto& inst : *block) {
        const auto op = inst.GetOpcode();
        if (op == ValueOpcode::Waitcnt && inst.Flags<WaitcntFlags>().DynamicDeviceThreshold())
            return "dynamic-device-wait";
        if (ImageOpcodeInfoOf(op).access != ImageAccess::None) return "image-access";
        if (op == ValueOpcode::BvhIntersect) return "bvh-access";
        if (AddressOpcodeInfoOf(op).access != AddressAccess::None) {
            const auto& mem = program.memory_info.at(inst.Flags<MemoryFlags>().index);
            if (!mem.planning_only) return "guest-address-access";
        }
        if (SharedAccessOf(op) != SharedAccess::None) {
            const auto& mem = program.memory_info.at(inst.Flags<MemoryFlags>().index);
            if (mem.kind != ResourceKind::Lds) return "non-local-shared-access";
        }
        if (BufferAccessOf(op) == BufferAccess::None) continue;
        const auto& mem = program.memory_info.at(inst.Flags<MemoryFlags>().index);
        if (mem.planning_only) continue;
        const bool direct_scalar = op == ValueOpcode::ReadConstBuffer &&
                                   mem.kind == ResourceKind::ScalarBuffer;
        if ((!direct_scalar && mem.kind != ResourceKind::Buffer) ||
            !IsMetalCoherentWordOpcode(op) || mem.formatted || mem.typed ||
            mem.data_bits != 32u) return "non-raw32-buffer-access";
        if (mem.resource >= program.info.buffers.size()) return "unresolved-buffer";
        const auto& buffer = program.info.buffers[mem.resource];
        if (buffer.image_alias != BufferResource::NoImageAlias) return "buffer-image-alias";
        const uint32_t stride = buffer.packed_stride & 0x3fffu;
        if ((stride & 3u) != 0u || (mem.offset & 3u) != 0u) return "unaligned-buffer-word";
        if ((buffer.packed_stride & (1u << 14u)) != 0u && stride != 0u &&
            BufferAccessOf(op) == BufferAccess::Write) return "swizzled-store";
        if (program.binding_layout_complete &&
            (binding == nullptr ||
             std::find(binding->resources.begin(), binding->resources.end(), mem.resource) ==
                 binding->resources.end())) return "unbound-buffer";
        coherent_read |= mem.kind == ResourceKind::Buffer && mem.coherent &&
                         BufferAccessOf(op) == BufferAccess::Read;
        buffer_write |= BufferAccessOf(op) == BufferAccess::Write ||
                        BufferAccessOf(op) == BufferAccess::Atomic;
    }
    return coherent_read && buffer_write ? nullptr : "no-live-device-protocol";
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
