#ifndef KYTY_METAL_USER_CLIP_H_
#define KYTY_METAL_USER_CLIP_H_

#include "graphics/guest_gpu/hardwareContext.h"

namespace Libs::Graphics::Metal {

// Supported fixed clip-plane contract. Keep uncertain combinations explicit:
// the fixed equations consume the original homogeneous position export.
// PA_CL_VTE_CNTL: XY_FMT/Z_FMT=0, W0_FMT=1 means (x,y,z,w), not (x/w,y/w,z/w,1/w).
inline const char* FixedUserClipUnsupportedReason(const HW::Context& context,
                                                  uint32_t vs_out_cntl, bool mesh) {
    const auto& clip = context.GetClipControl();
    if (clip.user_clip_planes == 0) return nullptr;
    if ((clip.user_clip_planes & ~0x3fu) != 0) return "invalid fixed-plane enable mask";
    if (mesh) return "mesh fixed clip planes";
    if (clip.user_clip_plane_mode != 0) return "point-sprite fixed-plane mode";
    if (clip.user_clip_plane_cull_only) return "fixed-plane cull-only mode";
    if (clip.user_clip_plane_negate_y) return "point-sprite fixed-plane Y negate";
    if (clip.clip_disable) return "fixed planes with clipping disabled";
    if ((context.GetScreenViewport().transform_control & 0x700u) != 0x400u)
        return "non-homogeneous position export format";
    if ((vs_out_cntl & 0xffffu) != 0) return "combined fixed and shader clip/cull distances";
    return nullptr;
}

} // namespace Libs::Graphics::Metal

#endif
