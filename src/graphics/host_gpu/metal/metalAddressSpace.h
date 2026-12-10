#pragma once

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include <memory>
#include <vector>
#endif

namespace Libs::Graphics::Metal {
inline constexpr uint32_t GuestAddressLeafBits = 10;
#ifdef __OBJC__
// Immutable mapping version: root, leaves and physical backing retained
// together. Prepare before encoding, then declare the exact version on each
// consuming encoder (including separate LS/HS/readback/TES passes).
struct GuestAddressSpaceBinding {
    id<MTLBuffer> root=nil;
    std::vector<id<MTLResource>> resources;
    void Declare(id<MTLComputeCommandEncoder> encoder) const {
        [encoder useResources:resources.data() count:resources.size() usage:MTLResourceUsageRead];
    }
    void Declare(id<MTLRenderCommandEncoder> encoder,MTLRenderStages stages) const {
        [encoder useResources:resources.data() count:resources.size() usage:MTLResourceUsageRead stages:stages];
    }
};
std::shared_ptr<const GuestAddressSpaceBinding> AcquireGuestAddressSpace();
id<MTLBuffer> BindGuestAddressSpaceBuffer(bool mesh_stage);
#endif

// Native Metal page table for guest scalar/flat addresses. Call while the
// consuming encoder is active; all indirect resources are declared resident.
uint64_t BindGuestAddressSpace();
}
