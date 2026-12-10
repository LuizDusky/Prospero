#pragma once
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/shader/shader.h"

namespace Libs::Graphics::Metal {

// Sample interpolation inputs can be requested even at sample count one.
// Never infer guest MSAA from Metal's current single-sample attachment
// implementation. Prove the actual guest raster state as well.
inline bool GuestSingleSampleEarlyZ(const HW::Context& ctx,const ShaderPixelInputInfo& ps) {
    if(!ps.ps_early_z || !ps.ps_sample_shading || ps.ps_pixel_kill_enable ||
       ps.ps_depth_export_enable || ps.ps_sample_mask_export_enable ||
       ps.ps_execute_on_noop || !ctx.GetDepthControl().z_enable)return false;
    const auto& aa=ctx.GetAaConfig();
    const auto& eq=ctx.GetEqaaControl();
    if(aa.msaa_num_samples || aa.msaa_exposed_samples ||
       eq.max_anchor_samples || eq.ps_iter_samples ||
       eq.mask_export_num_samples || eq.alpha_to_mask_num_samples)return false;
    const auto& depth=ctx.GetDepthRenderTarget();
    if(depth.z_info.num_samples || (!depth.z_read_base_addr && !depth.z_write_base_addr))return false;
    for(uint32_t slot=0;slot<8;++slot){
        const auto& rt=ctx.GetRenderTarget(slot);
        if(rt.base.addr && (rt.attrib.num_samples || rt.attrib.num_fragments))return false;
    }
    return true;
}

} // namespace Libs::Graphics::Metal
