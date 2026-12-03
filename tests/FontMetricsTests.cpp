#include "libs/libFont.cpp"

namespace Loader {
#if KYTY_GUEST_CPU_EMULATED
namespace GuestCpu {
uint64_t GetHostFunctionStub(uint64_t address, const char*) { return address; }
} // namespace GuestCpu
#endif
void SymbolDatabase::Add(const SymbolResolve&, uint64_t, const std::string&) {}
namespace Timer {
double GetTimeMs() { return 0.0; }
} // namespace Timer
} // namespace Loader

int main() {
	using namespace Libs::Font;
	FontState font {};
	if (!ensure_stb_font(&font)) {
		std::fprintf(stderr, "The bundled fallback font could not be loaded.\n");
		return 1;
	}
	FontGlyphMetrics small {}, large {}, space {}, bitmap {};
	FontSetScalePixel(&font, 100.0f, 100.0f);
	FontGetCharGlyphMetrics(&font, 'M', &small);
	FontSetScalePixel(&font, 10000.0f, 7500.0f);
	FontGetCharGlyphMetrics(&font, 'M', &large);
	FontGetCharGlyphMetrics(&font, ' ', &space);
	FontGetRenderCharGlyphMetrics(&font, 'M', &bitmap);
	if (small.width <= 0 || small.height <= 0 ||
	    std::abs(large.width / small.width - 100.0f) > 0.001f ||
	    std::abs(large.horizontal.advance / small.horizontal.advance - 100.0f) > 0.001f ||
	    std::abs(large.height / small.height - 75.0f) > 0.001f ||
	    space.width != 0 || space.horizontal.advance <= 0 ||
	    bitmap.height <= 0 || bitmap.height > FONT_BITMAP_MAX_DIM) {
		std::fprintf(stderr, "Incorrect layout or bitmap metrics at large independent scales.\n");
		return 1;
	}
	FontGlyphMetrics missing = large;
	if (FontGetCharGlyphMetrics(&font, 0x10ffffu, &missing) != SCE_FONT_ERROR_NO_SUPPORT_CODE ||
	    missing.horizontal.advance != 0 || missing.width != 0 ||
	    FontGetCharGlyphMetrics(&font, '?', &missing) != OK || missing.horizontal.advance <= 0) {
		std::fprintf(stderr, "Font coverage must distinguish a missing character from a literal question mark.\n");
		return 1;
	}
	FontKerning kern {1, 2, 3, 4};
	const float expected = stbtt_GetCodepointKernAdvance(&font.font_info, 'A', 'V') *
	                       stbtt_ScaleForPixelHeight(&font.font_info, font.scale_w);
	if (FontGetKerning(&font, 'A', 'V', &kern) != OK || kern.offset_x != expected ||
	    kern.offset_y || kern.position_x || kern.position_y) return 1;
	if (FontGetKerning(&font, 0x10ffffu, 'V', &kern) != OK || kern.offset_x != 0) return 1;
	return 0;
}
