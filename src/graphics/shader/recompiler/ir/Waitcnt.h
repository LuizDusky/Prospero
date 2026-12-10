#pragma once

#include <cstdint>
#include <type_traits>

namespace Libs::Graphics::ShaderRecompiler::IR {

// Keep the original encoding: SOPK thresholds also depend on the encoded SGPR,
// which the generic S_WAITCNT decoder otherwise normalizes away.
enum class WaitcntKind : uint8_t { Unknown, Compound, Vm, Vs, Exp, Lgkm, Depctr };
enum class DeviceWaitDrain : uint8_t { None, Reads, Writes };

struct WaitcntFlags {
    uint32_t raw = 0;
    WaitcntKind kind = WaitcntKind::Unknown;
    bool metal_device_fence = false;
    uint16_t reserved = 0;

    [[nodiscard]] constexpr bool DynamicDeviceThreshold() const {
        return (kind == WaitcntKind::Vm || kind == WaitcntKind::Vs) &&
               ((raw >> 16u) & 0x7fu) != 0x7du; // SGPR_NULL
    }
    [[nodiscard]] constexpr DeviceWaitDrain DeviceDrain() const {
        const uint32_t imm = raw & 0xffffu;
        if (kind == WaitcntKind::Compound) {
            // GFX10 VM_CNT is split across immediate bits [3:0] and [15:14].
            const uint32_t vm = (imm & 0xfu) | ((imm >> 10u) & 0x30u);
            return vm == 0u ? DeviceWaitDrain::Reads : DeviceWaitDrain::None;
        }
        if (!DynamicDeviceThreshold() && (imm & 0x3fu) == 0u) {
            if (kind == WaitcntKind::Vm) return DeviceWaitDrain::Reads;
            if (kind == WaitcntKind::Vs) return DeviceWaitDrain::Writes;
        }
        return DeviceWaitDrain::None;
    }
};
static_assert(sizeof(WaitcntFlags) == sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<WaitcntFlags>);

} // namespace Libs::Graphics::ShaderRecompiler::IR
