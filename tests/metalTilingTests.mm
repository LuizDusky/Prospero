// Standalone GPU regression test: tools/test_metal_tiling.sh
// Tiled guest memory -> texture -> tiled guest memory must reproduce the reference layout of guest_gpu/tile.cpp exactly.
#include "graphics/host_gpu/metal/metalTiling.h"
#include "graphics/host_gpu/metal/metalCubeRt.h"
#include "graphics/host_gpu/metal/metalCubeAudit.h"
#include "graphics/host_gpu/metal/metalCubeSnapshot.h"
#include "graphics/host_gpu/metal/metalPackedHdr.h"
#include "graphics/host_gpu/metal/metalLegacyDetile.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <random>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Metal;

static int s_failures = 0;
static void Check(bool ok, const char* what, const char* family, uint32_t eb, uint32_t layer = 0) {
	if (!ok) {
		++s_failures;
		std::fprintf(stderr, "FAIL %s (%s eb=%u layer=%u)\n", what, family, eb, layer);
	}
}

static void TestBc4Volume() {
	// Selectors 0 through 7 in each pair of rows. The second slice uses the
	// palette with explicit black and white. Crop both blocks to three rows.
	const std::vector<uint8_t> blocks = {210, 0, 0x88, 0xc6, 0xfa, 0x88, 0xc6, 0xfa,
	                                    10, 110, 0x88, 0xc6, 0xfa, 0x88, 0xc6, 0xfa};
	const std::vector<uint8_t> expected = {210, 0, 180, 120, 90, 60, 210, 0, 180,
	                                      10, 110, 30, 70, 90, 0, 10, 110, 30};
	Check(DecodeBc4Volume(blocks, 3, 3, 2) == expected, "cropped BC4 volume", "BC4", 8);
	const auto full = DecodeBc4Volume(blocks, 4, 4, 2);
	Check(full.size() == 32 && full[23] == 255, "BC4 white endpoint", "BC4", 8);
	Check(DecodeBc4Volume(blocks, 5, 4, 2).empty(), "truncated BC4 blocks", "BC4", 8);
}

template <uint32_t Bytes>
static void TestLegacyDetile() {
    std::mt19937 rng(12345 + Bytes);
    for (bool large : {false, true}) {
        const uint32_t tile_bytes = large ? 65536 : 4096;
        const uint32_t tile_width = large ? (Bytes <= 2 ? 256 : Bytes <= 8 ? 128 : 64)
                                          : (Bytes <= 2 ? 64 : Bytes <= 8 ? 32 : 16);
        const uint32_t tile_height = tile_bytes / (tile_width * Bytes);
        for (uint32_t width : {1u, tile_width - 1, tile_width, tile_width * 2 + 3}) {
            for (uint32_t height : {1u, tile_height - 1, tile_height, tile_height * 2 + 5}) {
                const uint32_t columns = (width + tile_width - 1) / tile_width;
                const uint32_t rows = (height + tile_height - 1) / tile_height;
                std::vector<uint8_t> source(size_t(columns) * rows * tile_bytes);
                for (auto& v : source) v = uint8_t(rng());
                std::vector<uint8_t> actual(size_t(width) * height * Bytes), expected(actual.size());
                for (uint32_t y = 0; y < height; ++y) for (uint32_t x = 0; x < width; ++x) {
                    const uint32_t sx = x % tile_width, sy = y % tile_height;
                    const size_t offset = size_t(y / tile_height * columns + x / tile_width) * tile_bytes +
                        (large ? Standard64Offset(sx, sy, Bytes) : StandardOffset(sx, sy, Bytes));
                    std::memcpy(expected.data() + (size_t(y) * width + x) * Bytes, source.data() + offset, Bytes);
                }
                Check(LegacyDetileRows<Bytes>(source,actual,width,height,tile_bytes,tile_width,tile_height,large),
                    "valid detile rejected",large?"legacy64":"legacy4",Bytes);
                Check(actual == expected, "optimized legacy detile equals scalar", large ? "legacy64" : "legacy4", Bytes);
                std::fill(actual.begin(),actual.end(),0xcd);
                Check(!LegacyDetileRows<Bytes>(std::span(source).first(source.size()-1),actual,width,height,tile_bytes,tile_width,tile_height,large),
                      "truncated source accepted",large?"legacy64":"legacy4",Bytes);
                Check(!LegacyDetileRows<Bytes>(source,std::span(actual).first(actual.size()-1),width,height,tile_bytes,tile_width,tile_height,large),
                      "truncated destination accepted",large?"legacy64":"legacy4",Bytes);
                Check(std::all_of(actual.begin(),actual.end(),[](uint8_t x){return x==0xcd;}),
                      "failed detile modified output",large?"legacy64":"legacy4",Bytes);
            }
        }
    }
}

static void TestGuestTextureSnapshot() {
    constexpr uint64_t invalid=0x2920000000ull,valid=0x9250000000ull;
    std::vector<uint8_t> out={1,2,3};
    unsigned calls=0;
    const auto reader=[&](uint64_t a,void* dst,uint64_t bytes) {
        ++calls;
        if(a!=valid || bytes!=262144)return false;
        std::memset(dst,0x5a,bytes);return true;
    };
    Check(!ReadCpuTextureSnapshot(invalid,262144,out,reader) && out.empty() && calls==1,
        "captured invalid address not rejected","snapshot",2);
    Check(ReadCpuTextureSnapshot(valid,262144,out,reader) && out.size()==262144 && out.back()==0x5a,
        "mapped snapshot not preserved","snapshot",2);
    Check(!ReadCpuTextureSnapshot(valid,262143,out,reader) && out.empty(),"partial mapping accepted","snapshot",2);
    const auto before=calls;
    Check(!ReadCpuTextureSnapshot(UINT64_MAX-2,4,out,reader) && calls==before,"overflow reached backing reader","snapshot",2);
    Check(!ReadCpuTextureSnapshot(valid,MaxCpuTextureSnapshotBytes+1,out,reader) && calls==before,"oversized snapshot allocated","snapshot",2);
    Check(!ReadCpuTextureSnapshot(0,32,out,reader) && calls==before,"null address reached backing reader","snapshot",2);
}
static void TestHdrSelectors(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    static_assert(PackedHdrSelectors(0x32e)==0x3ac);
    static_assert(PackedHdrSelectors(0x3ac)==0x32e);
    for (unsigned pattern=0; pattern<4096; ++pattern) {
        auto mapped=PackedHdrSelectors(pattern);
        for (unsigned shift=0; shift<12; shift+=3) {
            unsigned original=(pattern>>shift)&7;
            unsigned expected=original==4?6:original==6?4:original;
            Check(((mapped>>shift)&7)==expected,"packed HDR selector","volume",4);
        }
    }
    // Inverse channel selection for the two guest layouts. Check through a
    // real 3D shader read so a double swap cannot pass as a round trip.
    auto desc=[[MTLTextureDescriptor alloc] init];
    desc.textureType=MTLTextureType3D;desc.pixelFormat=MTLPixelFormatRG11B10Float;
    desc.width=desc.height=desc.depth=2;
    desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsagePixelFormatView;
    auto tex=[device newTextureWithDescriptor:desc];
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void put(texture3d<float,access::write> t [[texture(0)]], constant uint& swap [[buffer(0)]]) {"
        "float4 c=float4(0.125,0.5,2.0,1.0); t.write(swap ? c.bgra : c,uint3(1));}"
        "kernel void get_tex(texture3d<float,access::read> t [[texture(0)]], device float4* out [[buffer(0)]]) {"
        "out[0]=t.read(uint3(1));}" options:nil error:&err];
    auto put=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"put"] error:&err];
    auto get=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"get_tex"] error:&err];
    auto buffer=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    Check(tex&&put&&get&&buffer,"packed volume setup","volume",4);
    if (!tex||!put||!get||!buffer) return;
    for (auto guest:{0x32eu,0x3acu}) {
        unsigned swap=(PackedHdrSelectors(guest)&7)==6;
        auto view=[tex newTextureViewWithPixelFormat:desc.pixelFormat textureType:desc.textureType
            levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)
            swizzle:MTLTextureSwizzleChannelsMake(guest==0x32e?MTLTextureSwizzleRed:MTLTextureSwizzleBlue,
                MTLTextureSwizzleGreen,guest==0x32e?MTLTextureSwizzleBlue:MTLTextureSwizzleRed,MTLTextureSwizzleOne)];
        auto cb=[queue commandBuffer];
        auto w=[cb computeCommandEncoder];[w setComputePipelineState:put];
        [w setTexture:tex atIndex:0];[w setBytes:&swap length:4 atIndex:0];
        [w dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[w endEncoding];
        auto r=[cb computeCommandEncoder];[r setComputePipelineState:get];
        [r setTexture:view atIndex:0];[r setBuffer:buffer offset:0 atIndex:0];
        [r dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[r endEncoding];
        [cb commit];[cb waitUntilCompleted];
        auto* rgb=static_cast<const float*>(buffer.contents);
        Check(cb.status==MTLCommandBufferStatusCompleted&&rgb[0]==0.125f&&rgb[1]==0.5f&&rgb[2]==2.f&&rgb[3]==1.f,
              "packed HDR round trip","volume",4);
    }
}

static void TestCubeSnapshot() {
    CubeSnapshot snapshot;
    std::vector<uint8_t> scratch;
    std::vector<uint8_t> backing(12 * 4096);
    unsigned reads = 0;
    auto read = [&](uint8_t* dst, size_t size) {
        ++reads;
        std::memcpy(dst, backing.data(), size);
        return true;
    };
    unsigned comparisons = 0;
    auto matches = [&](const uint8_t* expected, size_t size) {
        ++comparisons;
        return size == backing.size() && std::memcmp(expected, backing.data(), size) == 0;
    };
    using R = CubeSnapshot::Result;
    Check(snapshot.Check(0, backing.size(), scratch, read, matches) == R::Replace, "initial empty upload", "cube", 4);
    snapshot = {std::move(scratch), 0};
    backing.back() = 17;
    Check(snapshot.Check(0, backing.size(), scratch, read, matches) == R::Reuse && reads == 1 && comparisons == 0, "same flip", "cube", 4);
    Check(snapshot.Check(1, backing.size(), scratch, [](auto,auto){return false;}, [](auto,auto){return false;}) == R::Unavailable &&
          snapshot.flip == 0, "dirty backing", "cube", 4);
    Check(snapshot.Check(1, backing.size(), scratch, read, matches) == R::Replace && snapshot.bytes.back() == 0,
          "late face upload preserves previous snapshot", "cube", 4);
    snapshot = {std::move(scratch), 1};
    scratch.clear();
    Check(snapshot.Check(2, backing.size(), scratch, read, matches) == R::Reuse &&
          snapshot.Check(2, backing.size(), scratch, read, matches) == R::Reuse && reads == 2 && comparisons == 2 && scratch.empty(), "unchanged cube", "cube", 4);
    backing.back() = 0;
    Check(snapshot.Check(3, backing.size(), scratch, read, matches) == R::Replace, "return to black", "cube", 4);
    backing.back() = 17;
    Check(snapshot.Check(4, backing.size(), scratch, read, [](auto,auto){return false;}) == R::Reuse &&
          reads == 4 && snapshot.flip == 4, "unchanged after retry", "cube", 4);
    backing.resize(backing.size() + 1);
    Check(snapshot.Check(4, backing.size(), scratch, read, matches) == R::Replace &&
          comparisons == 3, "changed size bypasses comparison", "cube", 4);
}

static void TestLayeredReflectionTarget(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                width:64 height:64 mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = 24;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                 MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    auto array = [device newTextureWithDescriptor:desc];
    auto cb = [queue commandBuffer];
    auto clear = [&](unsigned first, unsigned count, MTLClearColor value) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.renderTargetArrayLength = count;
        auto color = pass.colorAttachments[0];
        color.texture = array;
        color.slice = first;
        color.loadAction = MTLLoadActionClear;
        color.storeAction = MTLStoreActionStore;
        color.clearColor = value;
        [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
    };
    clear(0, 24, MTLClearColorMake(0, 0, 0, 1));
    clear(6, 18, MTLClearColorMake(0, 1, 0, 1));
    clear(6, 6, MTLClearColorMake(1, 0, 0, 1));
    auto pipeline = MakeCubeAudit(device);
    auto encoder = [cb computeCommandEncoder];
    auto result = EncodeCubeAudit(encoder, pipeline, array);
    [encoder endEncoding];
    Check(result != nil, "reflection probe encoding", "reflection", 4);
    [cb commit];
    [cb waitUntilCompleted];
    Check(cb.status == MTLCommandBufferStatusCompleted, "layered clear completion", "reflection", 4);
    for (unsigned i = 0; i < 24; ++i) {
        uint32_t word = ~0u;
        [array getBytes:&word bytesPerRow:4 bytesPerImage:4 fromRegion:MTLRegionMake2D(32,32,1,1)
            mipmapLevel:0 slice:i];
        const uint32_t expected = i < 6 ? 0u : i < 12 ? 0x3c0u : (0x3c0u << 11);
        if (result && cb.status == MTLCommandBufferStatusCompleted) {
            auto row = CubeRow(static_cast<const CubeLane*>(result.contents), i);
            Check(!row.invalid && row.nonzero == (i < 6 ? 0u : 4096u) && row.count == 4096 &&
                  row.peak == (i < 6 ? 0.f : 1.f), "reflection probe counts", "reflection", 4, i);
        }
        Check(word == expected, "layered clear isolation", "reflection", 4, i);
    }
}

static void TestCubeArrayTail(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                width:8 height:8 mipmapped:YES];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = 24;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    desc.storageMode = MTLStorageModeShared;
    auto root = [device newTextureWithDescriptor:desc];
    Check(root && CubeArrayTail(root, 0, 23) == root && !CubeArrayTail(root, 24, 23) &&
          !CubeArrayTail(root, 1, 23) && !CubeArrayTail(root, 6, 24) && !CubeArrayTail(root, 6, 17),
          "cube range validation", "cube-tail", 4);
    auto cb = [queue commandBuffer];
    for (unsigned face = 0; face < 24; ++face) {
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        auto color = rp.colorAttachments[0];
        color.texture = root;
        color.slice = face;
        color.level = 3;
        color.loadAction = MTLLoadActionClear;
        color.storeAction = MTLStoreActionStore;
        color.clearColor = MTLClearColorMake(double(face + 1) / 255, 0, 0, 1);
        [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    Check(cb.status == MTLCommandBufferStatusCompleted, "render cube tail", "cube-tail", 4);
    for (unsigned base : {6u, 12u, 18u}) {
        auto view = CubeArrayTail(root, base, 23);
        Check(view.parentTexture == root && view.arrayLength == 24 - base &&
              view.mipmapLevelCount == 4, "cube tail shape", "cube-tail", 4);
        for (unsigned i = 0; i < view.arrayLength; ++i) {
            uint8_t pixel[4]{};
            [view getBytes:pixel bytesPerRow:4 bytesPerImage:4 fromRegion:MTLRegionMake2D(0,0,1,1)
                   mipmapLevel:3 slice:i];
            Check(pixel[0] == base + i + 1, "cube tail physical layer", "cube-tail", 4);
        }
    }
    std::puts("cube-tail: 36 exact mip reads from three overlapping array views");
}

static void TestCubePlanes(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    constexpr unsigned side = 8;
    const auto makePlane = [&](MTLPixelFormat format) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:side height:side mipmapped:NO];
        desc.textureType = MTLTextureType2DArray;
        desc.arrayLength = 6;
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        CubeRtFaces plane;
        Check(plane.Init([device newTextureWithDescriptor:desc]), "plane views", "cube-planes", 4);
        return plane;
    };
    auto depth = makePlane(MTLPixelFormatDepth32Float);
    auto stencil = makePlane(MTLPixelFormatStencil8);
    if (!depth.root || !stencil.root) return;
    auto cb = [queue commandBuffer];
    for (unsigned pass = 0; pass < 3; ++pass) {
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetArrayLength = pass == 0 ? 6 : 1;
        rp.depthAttachment.texture = pass == 0 ? depth.root : depth.Face(3);
        rp.stencilAttachment.texture = pass == 0 ? stencil.root : stencil.Face(3);
        rp.depthAttachment.loadAction = pass == 2 ? MTLLoadActionLoad : MTLLoadActionClear;
        rp.stencilAttachment.loadAction = pass == 1 ? MTLLoadActionLoad : MTLLoadActionClear;
        rp.depthAttachment.clearDepth = pass == 0 ? 0.25 : 0.75;
        rp.stencilAttachment.clearStencil = pass == 0 ? 17 : 53;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.stencilAttachment.storeAction = MTLStoreActionStore;
        auto enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc endEncoding];
    }
    constexpr unsigned pitch = 256, stride = pitch * side;
    auto output = [device newBufferWithLength:12 * stride options:MTLResourceStorageModeShared];
    auto blit = [cb blitCommandEncoder];
    for (unsigned i = 0; i < 12; ++i) {
        [blit copyFromTexture:(i < 6 ? depth.root : stencil.root) sourceSlice:i % 6 sourceLevel:0
              sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(side, side, 1)
              toBuffer:output destinationOffset:i * stride destinationBytesPerRow:pitch destinationBytesPerImage:stride];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    Check(cb.status == MTLCommandBufferStatusCompleted, "plane completion", "cube-planes", 4);
    auto* bytes = static_cast<const uint8_t*>(output.contents);
    for (unsigned i = 0; i < 6; ++i) {
        for (unsigned y = 0; y < side; ++y) {
            const auto* row = bytes + i * stride + y * pitch;
            for (unsigned x = 0; x < side; ++x) {
                Check(reinterpret_cast<const float*>(row)[x] == (i == 3 ? 0.75f : 0.25f), "depth", "cube-planes", 4);
                Check(row[6 * stride + x] == (i == 3 ? 53 : 17), "stencil", "cube-planes", 1);
            }
        }
    }
    std::puts("cube-planes: independent depth and stencil loads across six slices");
}

int main() {
    TestGuestTextureSnapshot();
	TestLegacyDetile<1>(); TestLegacyDetile<2>(); TestLegacyDetile<4>(); TestLegacyDetile<8>(); TestLegacyDetile<16>();
	std::printf("legacy detile: 160 exact-output cases + 320 truncated-buffer rejections + snapshot checks, %d failures\n", s_failures);
	TestBc4Volume();
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (device == nil) { std::fprintf(stderr, "Metal device unavailable\n"); return 1; }
		id<MTLCommandQueue> queue = [device newCommandQueue];
        TestCubePlanes(device,queue);
        TestCubeArrayTail(device,queue);
        TestCubeSnapshot();
        TestHdrSelectors(device,queue);
        TestLayeredReflectionTarget(device,queue);
		const TileBlockFamily families[] = {TileBlockFamily::Standard256B, TileBlockFamily::Standard4KB, TileBlockFamily::Standard64KB,
		                                    TileBlockFamily::Prt64KB, TileBlockFamily::RenderTarget64KB, TileBlockFamily::Depth64KB};
		const char* names[] = {"Std256B", "Std4KB", "Std64KB", "Prt64KB", "RT64KB", "Depth64KB"};
		std::mt19937 rng(12345);
		uint32_t cases = 0;
		for (int f = 0; f < 6; ++f) for (uint32_t eb: {1u, 2u, 4u, 8u, 16u}) for (uint32_t layer: {0u, 5u}) {
			TileBlockLayout block {};
			if (!TileGetBlockLayout(families[f], eb, block)) continue;
			// A surface that spans 2+ block columns/rows with a partial last block in both directions.
			const uint32_t width = block.block_width * 2 + std::max(block.block_width / 3, 1u);
			const uint32_t height = block.block_height * 2 + std::max(block.block_height / 3, 1u);
			const uint32_t pitch = ((width + block.block_width - 1) / block.block_width) * block.block_width;
			TileTables tables;
			Check(BuildTileTables(block, pitch, height, tables), "BuildTileTables", names[f], eb, layer);
			if (!tables.valid) continue;
			const size_t tiled_bytes = size_t(tables.columns) * tables.rows * block.block_size;
			id<MTLBuffer> tiled = [device newBufferWithLength:tiled_bytes options:MTLResourceStorageModeShared];
			uint8_t* tb = static_cast<uint8_t*>(tiled.contents);
			for (size_t i = 0; i < tiled_bytes; ++i) tb[i] = uint8_t(rng());
			MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:TileElementFormat(eb) width:width height:height mipmapped:NO];
			td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
			td.storageMode = MTLStorageModeShared;
			id<MTLTexture> tex = [device newTextureWithDescriptor:td];
			id<MTLCommandBuffer> cmd = [queue commandBuffer];
			Check(EncodeTileImport(device, cmd, tiled, 0, tex, tables, width, height, layer), "import encode", names[f], eb, layer);
			[cmd commit]; [cmd waitUntilCompleted];
			std::vector<uint8_t> pixels(size_t(width) * height * eb);
			[tex getBytes:pixels.data() bytesPerRow:width * eb fromRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0];
			// Reference: the per-element addressing used by the CPU detiler.
			size_t mismatches = 0;
			for (uint32_t y = 0; y < height; ++y) for (uint32_t x = 0; x < width; ++x) {
				uint32_t within = 0, bank = 0;
				const uint32_t bx = x / block.block_width, by = y / block.block_height;
				if (!TileGetBlockOffset(block, x % block.block_width, y % block.block_height, 0, within) || !TileGetBlockXor(block, bx, by, layer, bank)) { ++mismatches; continue; }
				const size_t off = size_t(by * tables.columns + bx) * block.block_size + (within ^ bank);
				if (std::memcmp(pixels.data() + (size_t(y) * width + x) * eb, tb + off, eb) != 0) ++mismatches;
			}
			Check(mismatches == 0, "import matches reference layout", names[f], eb, layer);
			// Export back into a zeroed buffer: every addressed element must round-trip.
			id<MTLBuffer> out = [device newBufferWithLength:tiled_bytes options:MTLResourceStorageModeShared];
			std::memset(out.contents, 0, tiled_bytes);
			cmd = [queue commandBuffer];
			Check(EncodeTileExport(device, cmd, tex, out, 0, tables, width, height, layer), "export encode", names[f], eb, layer);
			[cmd commit]; [cmd waitUntilCompleted];
			size_t round_bad = 0;
			const uint8_t* ob = static_cast<const uint8_t*>(out.contents);
			for (uint32_t y = 0; y < height; ++y) for (uint32_t x = 0; x < width; ++x) {
				uint32_t within = 0, bank = 0;
				const uint32_t bx = x / block.block_width, by = y / block.block_height;
				TileGetBlockOffset(block, x % block.block_width, y % block.block_height, 0, within);
				TileGetBlockXor(block, bx, by, layer, bank);
				const size_t off = size_t(by * tables.columns + bx) * block.block_size + (within ^ bank);
				if (std::memcmp(ob + off, tb + off, eb) != 0) ++round_bad;
			}
			Check(round_bad == 0, "export round-trips", names[f], eb, layer);
			++cases;
		}
		std::printf("tiling: %u cases, %d failures\n", cases, s_failures);
		// The GPU lays out a full reference tile independently of the CPU mip
		// decoder. Sampling a small multi-mip image starts inside this tile's
		// shared tail, including level 0 (the FC27 button-icon regression).
		uint32_t mip_cases = 0;
		for (const auto format : {Prospero::BufferFormat::k8UNorm, Prospero::BufferFormat::k8_8_8_8UNorm,
		                          Prospero::BufferFormat::k32_32_32_32UInt, Prospero::BufferFormat::kBc1UNorm}) {
			for (uint32_t width : {32u, 40u}) {
				TileSurfaceLayout layout {};
				const TileSurfaceDescription desc {format, Prospero::TileMode::kStandard64KB,
				    TileSurfaceDimension::Dim2D, width, 32, 1, static_cast<uint32_t>(std::bit_width(width)), 1};
				if (!TileGetTiledTextureLayout(desc, layout)) continue;
				const auto& block = layout.texture.block;
				Check(layout.first_tail_level < desc.levels, "chain includes mip tail", "mip", block.bytes_per_element);
				const uint32_t bw = block.block_width, bh = block.block_height, eb = block.bytes_per_element;
				std::vector<uint8_t> reference(size_t(bw) * bh * eb);
				for (auto& b : reference) b = uint8_t(rng());
				MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:TileElementFormat(eb)
				    width:bw height:bh mipmapped:NO];
				td.storageMode = MTLStorageModeShared;
				td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
				id<MTLTexture> tile_tex = [device newTextureWithDescriptor:td];
				[tile_tex replaceRegion:MTLRegionMake2D(0,0,bw,bh) mipmapLevel:0
				    withBytes:reference.data() bytesPerRow:bw * eb];
				id<MTLBuffer> tiled = [device newBufferWithLength:layout.total_size options:MTLResourceStorageModeShared];
				TileTables tables;
				Check(BuildTileTables(block,bw,bh,tables), "mip tables", "mip", eb);
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				for (size_t offset = 0; offset < layout.total_size; offset += block.block_size)
					Check(EncodeTileExport(device,cb,tile_tex,tiled,offset,tables,bw,bh), "mip reference export", "mip", eb);
				[cb commit]; [cb waitUntilCompleted];
				Check(cb.status == MTLCommandBufferStatusCompleted, "mip GPU reference completed", "mip", eb);
				const std::span<const uint8_t> source(static_cast<const uint8_t*>(tiled.contents), tiled.length);
				for (uint32_t level = 0; level < desc.levels; ++level) {
					std::vector<uint8_t> decoded;
					uint32_t pitch = 0;
					Check(DecodeTiledTextureLevel(source,layout,level,0,decoded,pitch), "mip decode", "mip", eb, level);
					const auto& mip = layout.mips[level];
					const bool tail = level >= layout.first_tail_level;
					bool equal = decoded.size() == size_t(mip.width) * mip.height * eb && pitch == mip.width * eb;
					for (uint32_t y = 0; equal && y < mip.height; ++y)
						equal = std::memcmp(decoded.data() + y*pitch,
						    reference.data() + (size_t(y+(tail?mip.tail_y:0))*bw+(tail?mip.tail_x:0))*eb, pitch) == 0;
					Check(equal, "mip pixels match independent GPU export", "mip", eb, level);
				}
				std::vector<uint8_t> decoded; uint32_t pitch = 0;
				Check(!DecodeTiledTextureLevel(source.first(1),layout,0,0,decoded,pitch) && decoded.empty(),
				      "truncated source rejected", "mip", eb);
				Check(!DecodeTiledTextureLevel(source,layout,desc.levels,0,decoded,pitch), "invalid mip rejected", "mip", eb);
				Check(!DecodeTiledTextureLevel(source,layout,0,1,decoded,pitch), "invalid layer rejected", "mip", eb);
				++mip_cases;
			}
		}
		std::printf("guest mip decode: %u chains, %d cumulative failures\n", mip_cases, s_failures);
	}
	return s_failures == 0 ? 0 : 1;
}
