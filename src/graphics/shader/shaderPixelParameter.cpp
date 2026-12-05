#include "graphics/shader/shader.h"

#include "common/assert.h"

namespace Libs::Graphics {

namespace {

constexpr uint32_t PsInputOffsetMask = 0x0000001fu;
constexpr uint32_t PsInputFlatShade  = 0x00000400u;

} // namespace

uint32_t ShaderPixelParameterMappedLocation(const ShaderPixelInputInfo& info, uint32_t input) {
	return input < info.input_num ? info.interpolator_settings[input] & PsInputOffsetMask : input;
}

uint32_t ShaderPixelParameterLocation(const ShaderPixelInputInfo& info,
                                      std::span<const uint32_t> active_inputs, uint32_t input) {
	std::array<bool, 32> used_locations {};
	for (const auto active_input: active_inputs) {
		used_locations[ShaderPixelParameterMappedLocation(info, active_input)] = true;
	}
	std::array<uint32_t, 64> group_locations;
	group_locations.fill(UINT32_MAX);
	for (const auto active_input: active_inputs) {
		const auto mapped = ShaderPixelParameterMappedLocation(info, active_input);
		const auto group  = mapped * 2u + ShaderPixelParameterIsFlat(info, active_input);
		auto&      location = group_locations[group];
		if (location == UINT32_MAX) {
			location = mapped;
			// Smooth and custom interpolation read the same vertex output. Only
			// differing flat/smooth rectangle outputs need separate locations.
			if (group_locations[group ^ 1u] != UINT32_MAX) {
				location = 0;
				while (location < used_locations.size() && used_locations[location]) {
					location++;
				}
				EXIT_NOT_IMPLEMENTED(location >= used_locations.size());
			}
			used_locations[location] = true;
		}

		if (active_input == input) {
			return location;
		}
	}
	return ShaderPixelParameterMappedLocation(info, input);
}

bool ShaderPixelParameterIsFlat(const ShaderPixelInputInfo& info, uint32_t input) {
	return input < info.input_num && (info.interpolator_settings[input] & PsInputFlatShade) != 0 &&
	       !ShaderPixelParameterIsCustom(info, input);
}

bool ShaderPixelParameterIsCustom(const ShaderPixelInputInfo& info, uint32_t input) {
	return input < 32u && (info.custom_interpolation_mask & (1u << input)) != 0;
}

NativePixelParameterPlan BuildNativePixelParameterPlan(const ShaderPixelInputInfo& info,
    std::span<const uint32_t> active_inputs,uint32_t force_flat_mask) {
    NativePixelParameterPlan out;
    uint32_t occupied=0;
    // OFFSET[5] with FLAT_SHADE clear selects DEFAULT_VAL. With FLAT_SHADE
    // set it is passthrough interpolation instead, NOT a constant.
    for(auto input:active_inputs) {
        EXIT_IF(input>=32u);
        const uint32_t settings=input<info.input_num?info.interpolator_settings[input]:0u;
        if((settings&0x420u)==0x20u && !(settings&(1u<<17)) &&
           !ShaderPixelParameterIsCustom(info,input)) {
            out.defaults[input]=uint8_t(((settings>>8)&3u)+1u);
        } else {
            occupied|=1u<<ShaderPixelParameterMappedLocation(info,input);
        }
    }
    std::array<uint8_t,64> groups{};
    for(auto input:active_inputs) {
        if(out.defaults[input])continue;
        const uint32_t mapped=ShaderPixelParameterMappedLocation(info,input);
        const bool flat=ShaderPixelParameterIsFlat(info,input)||((force_flat_mask>>input)&1u);
        if(flat)out.flat_mask|=1u<<input;
        const uint32_t group=2u*mapped+uint32_t(flat);
        auto& location=groups[group];
        if(!location) {
            if(!groups[group^1u])location=uint8_t(mapped+1u);
            else {
                uint32_t slot=0;
                while(slot<32u && (occupied&(1u<<slot)))++slot;
                EXIT_IF(slot>=32u);
                occupied|=1u<<slot;
                location=uint8_t(slot+1u);
                out.aliases[slot]=uint8_t(mapped+1u);
            }
        }
        out.locations[input]=location;
    }
    return out;
}

} // namespace Libs::Graphics
