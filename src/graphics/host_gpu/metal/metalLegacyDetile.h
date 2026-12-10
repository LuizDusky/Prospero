#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace Libs::Graphics::Metal {

static const auto StandardOffset = [](uint32_t x, uint32_t y, uint32_t element_bytes) {
	switch (element_bytes) {
		case 1: return ((y << 4) & 0x1f0u) ^ ((y << 5) & 0x400u) ^ (x & 0x00fu) ^
		                ((x << 5) & 0x200u) ^ ((x << 6) & 0x800u);
		case 2: return ((y << 4) & 0x070u) ^ ((y << 5) & 0x100u) ^ ((y << 6) & 0x400u) ^
		                ((x << 1) & 0x00eu) ^ ((x << 4) & 0x080u) ^
		                ((x << 5) & 0x200u) ^ ((x << 6) & 0x800u);
		case 4: return ((y << 4) & 0x070u) ^ ((y << 5) & 0x100u) ^ ((y << 6) & 0x400u) ^
		                ((x << 2) & 0x00cu) ^ ((x << 5) & 0x080u) ^
		                ((x << 6) & 0x200u) ^ ((x << 7) & 0x800u);
		case 8: return ((y << 4) & 0x030u) ^ ((y << 6) & 0x100u) ^ ((y << 7) & 0x400u) ^
		                ((x << 3) & 0x008u) ^ ((x << 5) & 0x0c0u) ^
		                ((x << 6) & 0x200u) ^ ((x << 7) & 0x800u);
		default: return ((y << 4) & 0x030u) ^ ((y << 6) & 0x100u) ^ ((y << 7) & 0x400u) ^
		                 ((x << 6) & 0x0c0u) ^ ((x << 7) & 0x200u) ^ ((x << 8) & 0x800u);
	}
};
static const auto Standard64Offset = [](uint32_t x, uint32_t y, uint32_t element_bytes) {
	uint32_t offset = 0;
	switch (element_bytes) {
		case 1: offset = 0; break;
		default: break;
	}
	// Base 2 KB swizzle first.
	switch (element_bytes) {
		case 1: offset = ((y << 4) & 0x1f0u) ^ ((y << 5) & 0x400u) ^ (x & 0x00fu) ^
		                 ((x << 5) & 0x200u) ^ ((x << 6) & 0x800u); break;
		case 2: offset = ((y << 4) & 0x070u) ^ ((y << 5) & 0x100u) ^ ((y << 6) & 0x400u) ^
		                 ((x << 1) & 0x00eu) ^ ((x << 4) & 0x080u) ^
		                 ((x << 5) & 0x200u) ^ ((x << 6) & 0x800u); break;
		case 4: offset = ((y << 4) & 0x070u) ^ ((y << 5) & 0x100u) ^ ((y << 6) & 0x400u) ^
		                 ((x << 2) & 0x00cu) ^ ((x << 5) & 0x080u) ^
		                 ((x << 6) & 0x200u) ^ ((x << 7) & 0x800u); break;
		case 8: offset = ((y << 4) & 0x030u) ^ ((y << 6) & 0x100u) ^ ((y << 7) & 0x400u) ^
		                 ((x << 3) & 0x008u) ^ ((x << 5) & 0x0c0u) ^
		                 ((x << 6) & 0x200u) ^ ((x << 7) & 0x800u); break;
		default: offset = ((y << 4) & 0x030u) ^ ((y << 6) & 0x100u) ^ ((y << 7) & 0x400u) ^
		                  ((x << 6) & 0x0c0u) ^ ((x << 7) & 0x200u) ^ ((x << 8) & 0x800u); break;
	}
	switch (element_bytes) {
		case 1: return offset ^ ((x << 7) & 0x2000u) ^ ((x << 8) & 0x8000u) ^
		                       ((y << 6) & 0x1000u) ^ ((y << 7) & 0x4000u);
		case 2: return offset ^ ((x << 7) & 0x2000u) ^ ((x << 8) & 0x8000u) ^
		                       ((y << 7) & 0x1000u) ^ ((y << 8) & 0x4000u);
		case 4: return offset ^ ((x << 8) & 0x2000u) ^ ((x << 9) & 0x8000u) ^
		                       ((y << 7) & 0x1000u) ^ ((y << 8) & 0x4000u);
		case 8: return offset ^ ((x << 8) & 0x2000u) ^ ((x << 9) & 0x8000u) ^
		                       ((y << 8) & 0x1000u) ^ ((y << 9) & 0x4000u);
		default: return offset ^ ((x << 9) & 0x2000u) ^ ((x << 10) & 0x8000u) ^
		                        ((y << 8) & 0x1000u) ^ ((y << 9) & 0x4000u);
	}
};

// Bound all CPU texture uploads before reading any guest virtual address.
// ReadBacking performs a complete mapped-range check while holding the
// address-space lock, then copies through its stable physical backing alias.
inline constexpr uint64_t MaxCpuTextureSnapshotBytes=256ull<<20;
template<class ReadBacking>
bool ReadCpuTextureSnapshot(uint64_t address,uint64_t bytes,std::vector<uint8_t>& result,ReadBacking&& read) {
    result.clear();
    if(!address || !bytes || bytes>MaxCpuTextureSnapshotBytes || address>UINT64_MAX-bytes) return false;
    std::vector<uint8_t> snapshot(static_cast<size_t>(bytes));
    if(!read(address,snapshot.data(),bytes)) return false;
    result=std::move(snapshot);
    return true;
}

inline uint64_t LegacyDetileSourceSize(uint32_t width,uint32_t height,uint32_t element_bytes,
                                       uint32_t block_bytes,uint32_t block_width,uint32_t block_height) {
    if(!width || !height || !element_bytes || !block_width || block_width>256 || !block_height ||
       (block_bytes!=4096 && block_bytes!=65536) ||
       uint64_t(block_width)*block_height>block_bytes/element_bytes) return 0;
    const uint64_t columns=(uint64_t(width)+block_width-1u)/block_width;
    const uint64_t rows=(uint64_t(height)+block_height-1u)/block_height;
    // The size cap also prevents overflow in the tile address arithmetic.
    if(columns>MaxCpuTextureSnapshotBytes/block_bytes || rows>MaxCpuTextureSnapshotBytes/(columns*block_bytes))return 0;
    return rows*columns*block_bytes;
}

// Preserve the legacy single-level layout exactly while hoisting the address
// calculations out of the inner texel loop. The swizzle is XOR-separable in X
// and Y; specializing the element size also makes each copy a fixed-size load/store.
template <uint32_t ElementBytes>
inline bool LegacyDetileRows(std::span<const uint8_t> source,std::span<uint8_t> output,
                             uint32_t width, uint32_t height, uint32_t block_bytes,
                             uint32_t block_width, uint32_t block_height, bool standard64) {
    const auto needed=LegacyDetileSourceSize(width,height,ElementBytes,block_bytes,block_width,block_height);
    if(!needed || source.size()<needed || uint64_t(width)*height>output.size()/ElementBytes ||
       standard64!=(block_bytes==65536)) return false;
    std::array<uint32_t, 256> x_offsets {};
    for (uint32_t x = 0; x < block_width; ++x) {
        x_offsets[x] = standard64 ? Standard64Offset(x, 0, ElementBytes) : StandardOffset(x, 0, ElementBytes);
    }
    // Verify the XOR-separable offset range once, before any copy. The
    // union of all X/Y bit positions must fit the block's byte address.
    uint32_t used_bits=0;
    for(uint32_t x=0;x<block_width;++x)used_bits|=x_offsets[x];
    for(uint32_t y=0;y<block_height;++y)used_bits|=standard64?Standard64Offset(0,y,ElementBytes):StandardOffset(0,y,ElementBytes);
    if(used_bits>block_bytes-ElementBytes || (used_bits&(ElementBytes-1u)))return false;
    const uint32_t columns = (width + block_width - 1) / block_width;
    const size_t pitch = size_t(width) * ElementBytes;
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t sy = y % block_height;
        const uint32_t y_offset = standard64 ? Standard64Offset(0, sy, ElementBytes) : StandardOffset(0, sy, ElementBytes);
        const uint8_t* tile = source.data() + size_t(y / block_height) * columns * block_bytes;
        uint8_t* dst = output.data() + size_t(y) * pitch;
        for (uint32_t x = 0; x < width;) {
            const uint32_t count = std::min(block_width, width - x);
            for (uint32_t sx = 0; sx < count; ++sx) {
                std::memcpy(dst, tile + (x_offsets[sx] ^ y_offset), ElementBytes);
                dst += ElementBytes;
            }
            x += count;
            tile += block_bytes;
        }
    }
    return true;
}

} // namespace Libs::Graphics::Metal
