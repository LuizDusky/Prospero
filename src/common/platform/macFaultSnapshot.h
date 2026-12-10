#pragma once
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <cstddef>
#include <cstdint>

namespace Common {
// Fatal diagnostics only: ask the kernel to copy a bounded window instead of
// checking a mapping and then dereferencing it while another thread can unmap.
// Does not acquire emulator memory/linker/cache locks or initiate GPU readback.
inline bool ReadMacFaultSnapshot(uint64_t address, void* output, size_t bytes) {
    if (!address || !output || !bytes || bytes > 512 || address > UINT64_MAX - bytes)
        return false;
    mach_vm_size_t copied = 0;
    const auto result = mach_vm_read_overwrite(mach_task_self(), address, bytes,
        reinterpret_cast<mach_vm_address_t>(output), &copied);
    return result == KERN_SUCCESS && copied == bytes;
}
} // namespace Common
#endif
