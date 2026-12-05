#pragma once
#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::Msl {
// Stage metadata at buffer 25 starts with 64 buffer lengths and draw controls.
inline constexpr uint32_t SamplerCompareBase = 64;
inline constexpr uint32_t SamplerCount = 32;
// Six fixed user planes, four IEEE float words each. These are dynamic
// values, separate from guest buffer lengths and sampler comparison modes.
inline constexpr uint32_t FixedClipPlaneBase = SamplerCompareBase + SamplerCount;
inline constexpr uint32_t FixedClipPlaneWords = 24;
inline constexpr uint32_t StageMetadataWords = FixedClipPlaneBase + FixedClipPlaneWords;
// Patch-only metadata: two masks for explicit null image descriptors.
inline constexpr uint32_t TessNullImageMaskBase=StageMetadataWords;
inline constexpr uint32_t TessStageMetadataWords=StageMetadataWords+2;
}
