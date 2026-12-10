// Focused native IR -> MSL -> Metal GPU tests. No graphics backend is initialized.
#include "graphics/shader/recompiler/backend/msl/MslEmitter.h"
#include "graphics/shader/recompiler/backend/msl/MslStructuredLocals.h"
#include "graphics/host_gpu/metal/metalIndirect.h"
#include "graphics/host_gpu/metal/metalQuadTessellation.h"
#include "graphics/shader/recompiler/ir/passes/MetalDeviceCoherence.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "common/assert.h"

#import <Metal/Metal.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>

using namespace Libs::Graphics;
namespace IR = ShaderRecompiler::IR;
namespace CFG = ShaderRecompiler::CFG;
using IR::Value;
using IR::ValueOpcode;

static void Check(bool value, const char* message) {
	if (!value) throw std::runtime_error(message);
}

struct Fixture {
	IR::Program program;
	uint32_t lds_dwords = 0;
	uint32_t metal_lds_limit_dwords = 0;
	Fixture(uint32_t buffers = 1) {
		program.stage = ShaderType::Compute;
		program.wave_size = 32;
		program.info.buffers.resize(buffers);
		std::vector<uint32_t> resources;
		for (uint32_t i = 0; i < buffers; ++i) resources.push_back(i);
		program.bindings.descriptors.push_back({IR::DescriptorBindingKind::Buffers, resources});
		Block();
	}
	uint32_t Block() {
		program.block_storage.push_back(std::make_unique<IR::Block>());
		program.blocks.push_back(program.block_storage.back().get());
		uint32_t id = static_cast<uint32_t>(program.block_info.size());
		program.block_info.push_back({.id = id});
		return id;
	}
	Value Emit(uint32_t block, ValueOpcode opcode, std::initializer_list<Value> args, uint64_t flags = 0) {
		return Value(&program.blocks[block]->AppendNewInst(opcode, args, flags));
	}
	uint64_t Memory(uint32_t resource, bool formatted = false, bool planning = false) {
		uint64_t index = program.memory_info.size();
		program.memory_info.push_back({.kind = IR::ResourceKind::Buffer, .resource = resource,
		                               .formatted = formatted, .planning_only = planning});
		return index;
	}
	Value Buffer(uint32_t block) { return Emit(block, ValueOpcode::GetBufferResource, {Value(0u),Value(0u),Value(0u),Value(0u)}); }
	void Store(uint32_t block, Value handle, uint32_t offset, Value value, uint64_t memory) {
		Emit(block, ValueOpcode::StoreBufferU32, {handle,Value(0u),Value(offset),Value(0u),value,Value(true)}, memory);
	}
};

static id<MTLDevice> device;

static id<MTLFunction> Compile(Fixture& fixture, const ShaderPixelInputInfo* pixel_options = nullptr,
                               const ShaderComputeInputInfo* compute_options = nullptr,
                               const ShaderVertexInputInfo* vertex_options = nullptr,
                               ShaderRecompiler::Msl::EmitResult* emitted = nullptr, bool safe_math=false) {
	ShaderComputeInputInfo compute = compute_options != nullptr ? *compute_options : ShaderComputeInputInfo {};
	compute.lds_size_dwords = fixture.lds_dwords;
	compute.metal_threadgroup_limit_dwords = fixture.metal_lds_limit_dwords;
	ShaderPixelInputInfo pixel {};
	pixel.dual_source_blending = true;
	ShaderStageInputInfo input {};
	input.compute = &compute;
	if (fixture.program.stage == ShaderType::Pixel) input.pixel = pixel_options ? pixel_options : &pixel;
    ShaderVertexInputInfo vertex{};
    if(fixture.program.stage==ShaderType::Vertex)
        input.vertex=vertex_options?vertex_options:&vertex;

	auto result = ShaderRecompiler::Msl::EmitProgram(fixture.program, input);
	for (const auto& reason: result.unsupported) std::fprintf(stderr, "%s\n", reason.c_str());
	Check(result.success, "native MSL emission failed");
	NSError* error = nil;
	MTLCompileOptions* opts=nil;
    if(safe_math || result.source.find("inline uint4 kyty_bvh_intersect(")!=std::string::npos) {
        opts=[MTLCompileOptions new];
        if(@available(macOS 15.0,*)) {
            opts.mathMode=MTLMathModeSafe;
            opts.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        } else opts.fastMathEnabled=NO;
    }
    if (result.source.find("// KYTY_MSL_DEVICE_COHERENCE_3_2") != std::string::npos) {
        if (!opts) opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else throw std::runtime_error("MSL 3.2 coherence test requires macOS 15");
    }
    if (emitted) *emitted = result;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:result.source.c_str()] options:opts error:&error];
	if (!library) std::fprintf(stderr, "%s\n%s\n", error.localizedDescription.UTF8String, result.source.c_str());
	Check(library != nil, "emitted MSL failed to compile");
	return [library newFunctionWithName:@"main0"];
}

static std::array<uint8_t, 32> Run(Fixture& fixture, uint32_t size0 = 32,
                                   std::span<const uint32_t> srt = {}, IR::PushData push = {},
                                   std::span<const uint32_t> bda_fixture={}, bool separated_pages=false) {
	id<MTLFunction> function = Compile(fixture);
	NSError* error = nil;
	id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
	Check(pipeline != nil, "native MSL pipeline failed");
	id<MTLBuffer> a = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
	id<MTLBuffer> b = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
	std::memset(a.contents, 0xcd, 32);
	std::memset(b.contents, 0xcd, 32);
	static_cast<uint8_t*>(a.contents)[1] = 0x34;
	static_cast<uint8_t*>(a.contents)[2] = 0x12;
	id<MTLArgumentEncoder> arguments = [function newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> argbuf = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
	[arguments setArgumentBuffer:argbuf offset:0];
	[arguments setBuffer:a offset:0 atIndex:0];
	if (fixture.program.info.buffers.size() > 1) [arguments setBuffer:b offset:0 atIndex:1];
	std::vector<id<MTLBuffer>> address_resources;
	for (const auto& binding: fixture.program.bindings.descriptors) {
		if (binding.kind != IR::DescriptorBindingKind::BdaPagetable) continue;
		constexpr uint64_t page = 16384, base = 0x8123400000ull;
		id<MTLBuffer> physical = [device newBufferWithLength:page * 3 options:MTLResourceStorageModeShared];
		id<MTLBuffer> root = [device newBufferWithLength:98304 * 8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> leaves = [device newBufferWithLength:3 * 1024 * 8 options:MTLResourceStorageModeShared];
		std::memset(root.contents, 0, root.length);
		std::memset(leaves.contents, 0, leaves.length);
		std::memset(physical.contents, 0, physical.length);
		auto* bytes = static_cast<uint8_t*>(physical.contents);
		bytes[4] = 0x78; bytes[5] = 0x56; bytes[6] = 0x34; bytes[7] = 0x12;
		bytes[page - 2] = 0xaa; bytes[page - 1] = 0xbb;
		bytes[page] = 0x22; bytes[page + 1] = 0x11;
		bytes[page * 2 + 0x20] = 0x42;
        if(!bda_fixture.empty()) {
            Check(bda_fixture.size_bytes()<=physical.length,"BDA fixture too large");
            std::memcpy(bytes,bda_fixture.data(),bda_fixture.size_bytes());
        }
		auto* roots = static_cast<uint64_t*>(root.contents);
		auto* entries = static_cast<uint64_t*>(leaves.contents);
		roots[base >> 24] = leaves.gpuAddress;
		entries[(base >> 14) & 1023] = physical.gpuAddress;
		entries[((base >> 14) & 1023) + 1] = physical.gpuAddress + (separated_pages?2u:1u)*page;
		roots[0x8100000020ull >> 24] = leaves.gpuAddress + 1024 * 8;
		entries[1024] = physical.gpuAddress + page * 2;
		roots[65536] = leaves.gpuAddress + 2048 * 8; // packed extended memory
		entries[2048] = physical.gpuAddress;
		[arguments setBuffer:root offset:0 atIndex:162];
		address_resources = {root, leaves, physical};
	}
	if (!srt.empty()) {
		id<MTLBuffer> table = [device newBufferWithBytes:srt.data() length:srt.size_bytes()
		                                      options:MTLResourceStorageModeShared];
		[arguments setBuffer:table offset:0 atIndex:160];
		address_resources.push_back(table);
	}
	uint32_t sizes[64] {};
	sizes[0] = size0;
	sizes[1] = 32;
	id<MTLCommandQueue> queue = [device newCommandQueue];
	id<MTLCommandBuffer> command = [queue commandBuffer];
	id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:argbuf offset:0 atIndex:0];
	[encoder setBytes:&push length:sizeof(push) atIndex:1];
	[encoder setBytes:sizes length:sizeof(sizes) atIndex:25];
	[encoder useResource:a usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[encoder useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	for (id<MTLBuffer> resource: address_resources) [encoder useResource:resource usage:MTLResourceUsageRead];
	[encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
	[encoder endEncoding];
	[command commit];
	[command waitUntilCompleted];
	Check(command.status == MTLCommandBufferStatusCompleted, "native MSL GPU dispatch failed");
	std::array<uint8_t, 32> output;
	std::memcpy(output.data(), fixture.program.info.buffers.size() > 1 ? b.contents : a.contents, 32);
	return output;
}

static void StageUserData() {
	Fixture f;
	f.program.user_data_base = 8;
	auto handle = f.Buffer(0);
	auto mem = f.Memory(0);
	auto reg = f.Emit(0, ValueOpcode::GetUserData, {Value(IR::ScalarReg(15))});
	f.Store(0, handle, 0, reg, mem);
	IR::PushData input {};
	input.dwords[7] = 0x01234567;
	input.dwords[15] = 0xfedcba98;
	const auto result = Run(f, 32, {}, input);
	uint32_t actual;
	std::memcpy(&actual, result.data(), sizeof(actual));
	Check(actual == input.dwords[7], "user SGPR must be relative to the stage user-data base");
}

static void FlattenedSrtReads() {
	Fixture fixture;
	std::array<uint32_t, 265> words {};
	fixture.program.srt_reads.resize(words.size());
	fixture.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::FlattenedSrt, {}});
	const auto table = fixture.Emit(0, ValueOpcode::GetSrtResource, {});
	const auto output = fixture.Buffer(0);
	const auto memory = fixture.Memory(0);
	constexpr std::array slots {255u, 256u, 262u, 263u, 264u};
	for (uint32_t i = 0; i < slots.size(); ++i) {
		words[slots[i]] = 0x12340000u + slots[i];
		const auto value = fixture.Emit(0, ValueOpcode::ReadConst, {table, Value(slots[i])});
		fixture.Store(0, output, i * sizeof(uint32_t), value, memory);
	}
	const auto result = Run(fixture, 32, words);
	for (uint32_t i = 0; i < slots.size(); ++i) {
		uint32_t actual;
		std::memcpy(&actual, result.data() + i * sizeof(actual), sizeof(actual));
		Check(actual == words[slots[i]], "flattened SRT slot aliases another word");
	}
}

// Exercise texture address interpretation and overloads on the GPU. Each mip and
// array layer has a distinct RGBA value, so a wrong layer/LOD/channel cannot pass.
static void ImageSampling() {
	using namespace ShaderRecompiler;
	using Dimension = Decoder::ImageDimension;
	struct Case {
		const char* name;
		Dimension dimension;
		float layer;
		bool derivative;
		int gather_component; // -1 = sample
		uint32_t expected_layer;
		bool cube = false;
		bool read_mip = false;
		int compare = -1;
		bool offset = false;
        uint32_t predicated = 0; // 1 active, 2 inactive, 3 inactive invalid coordinates, 4 constant false
	};
	const Case cases[] = {
	    {"2D explicit LOD", Dimension::Dim2D, 0, false, -1, 0},
	    {"2D signed texel offset at mip 2", Dimension::Dim2D, 0, false, -1, 0, false, false, -1, true},
	    {"array signed texel offset at mip 2", Dimension::Dim2DArray, 1, false, -1, 1, false, false, -1, true},
	    {"3D signed texel offset at mip 2", Dimension::Dim3D, 0, false, -1, 0, false, false, -1, true},
	    {"2D integer mip read", Dimension::Dim2D, 0, false, -1, 0, false, true},
	    {"array integer mip read", Dimension::Dim2DArray, 1, false, -1, 1, false, true},
	    {"predicated active array read", Dimension::Dim2DArray, 1, false, -1, 1, false, true, -1, false, 1},
        {"predicated inactive array read", Dimension::Dim2DArray, 1, false, -1, 1, false, true, -1, false, 2},
        {"predicated inactive invalid array coordinates", Dimension::Dim2DArray, 1, false, -1, 1, false, true, -1, false, 3},
        {"predicated constant false array read", Dimension::Dim2DArray, 1, false, -1, 1, false, true, -1, false, 4},
        {"2D gradients", Dimension::Dim2D, 0, true, -1, 0},
	    {"array middle layer", Dimension::Dim2DArray, 1, false, -1, 1},
	    {"array round down", Dimension::Dim2DArray, 0.49f, false, -1, 0},
	    {"array round up", Dimension::Dim2DArray, 0.51f, false, -1, 1},
	    {"array negative layer", Dimension::Dim2DArray, -3, false, -1, 0},
	    {"array large layer", Dimension::Dim2DArray, 9, false, -1, 2},
	    {"array gradients", Dimension::Dim2DArray, 1, true, -1, 1},
	    {"3D gradients", Dimension::Dim3D, 0, true, -1, 0},
	    {"gather red", Dimension::Dim2D, 0, false, 0, 0},
	    {"gather green", Dimension::Dim2D, 0, false, 1, 0},
	    {"array gather blue", Dimension::Dim2DArray, 1, false, 2, 1},
	    {"array gather alpha", Dimension::Dim2DArray, 0.51f, false, 3, 1},
	    {"compute cube face", Dimension::Dim2DArray, 2, false, -1, 2, true},
	    {"depth less (equal texel)", Dimension::Dim2D, 0, false, -1, 0, false, false, 1},
	    {"depth equal", Dimension::Dim2D, 0, false, -1, 0, false, false, 2},
	    {"depth less equal", Dimension::Dim2D, 0, false, -1, 0, false, false, 3},
	    {"depth not equal", Dimension::Dim2D, 0, false, -1, 0, false, false, 5},
	    {"depth always", Dimension::Dim2D, 0, false, -1, 0, false, false, 7},
	    {"depth greater equal", Dimension::Dim2D, 0, false, -1, 0, false, false, 6},
	    {"depth gather greater", Dimension::Dim2D, 0, false, 0, 0, false, false, 4},
	    {"depth gather never", Dimension::Dim2D, 0, false, 0, 0, false, false, 0},
	};
	unsigned failures = 0;
	for (const auto& test: cases) {
		try {
			const bool arrayed = test.dimension == Dimension::Dim2DArray;
			const bool volume = test.dimension == Dimension::Dim3D;
			const bool gather = test.gather_component >= 0;
			const bool compare = test.compare >= 0;
			const uint32_t spatial = volume ? 3 : 2;
			Fixture f;
			IR::ImageResource image {};
			image.resource_class = IR::ImageResourceClass::Sampled;
			image.numeric_class = Prospero::TextureNumericClass::Float;
			image.dimension = test.dimension;
			image.mip_mode = test.read_mip ? IR::ImageMipMode::None : IR::ImageMipMode::Dynamic;
			image.mip_count = 5;
			image.read = true;
			image.cube = test.cube;
			f.program.info.images.push_back(image);
			f.program.info.samplers.emplace_back();
			f.program.bindings.descriptors.push_back({*IR::DescriptorBindingForImage(image), {0}});
			f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::Samplers, {0}});
			const auto output_handle = f.Buffer(0);
			const auto output_memory = f.Memory(0);
			const auto texture_handle = f.Emit(0, ValueOpcode::GetImageResource,
			    {Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
			const auto sampler_handle = f.Emit(0, ValueOpcode::GetSamplerResource,
			    {Value(0u),Value(0u),Value(0u),Value(0u)});
			std::array<Value, 13> address;
			address.fill(Value(0u));
			uint32_t cursor = 0;
			const auto coordinate = [&](float value) { address[cursor++] = Value(std::bit_cast<uint32_t>(value)); };
			if (test.offset) {
				address[cursor++] = f.Emit(0, ValueOpcode::GetUserData, {Value(IR::ScalarReg(0))});
			}
			if (compare) coordinate(21.0f);
			if (test.derivative) {
				for (uint32_t i = 0; i < spatial; ++i) coordinate(i == 0 ? 0.25f : 0.0f);
				for (uint32_t i = 0; i < spatial; ++i) coordinate(i == 1 ? 0.25f : 0.0f);
			}
			if (test.read_mip) {
				for (uint32_t i = 0; i < spatial; ++i) address[cursor++] = Value(test.predicated==3 ? 0xffffffffu : 1u);
				if (arrayed) address[cursor++] = Value(test.expected_layer);
				address[cursor++] = Value(2u);
			} else {
				for (uint32_t i = 0; i < spatial; ++i) coordinate(0.5f);
				if (arrayed) coordinate(test.layer);
				if (!test.derivative && !gather) coordinate(2.0f);
			}
			const auto coords = f.Emit(0, ValueOpcode::MakeImageAddress,
			    {address[0],address[1],address[2],address[3],address[4],address[5],address[6],
			     address[7],address[8],address[9],address[10],address[11],address[12]});
			const uint64_t image_memory = f.program.memory_info.size();
			IR::MemoryInfo memory {};
			memory.kind = IR::ResourceKind::Image;
			memory.dmask = gather ? (1u << test.gather_component) : 0xfu;
			memory.image_sample_flags = test.derivative ? Decoder::ImageSampleFlagDerivative
			    : gather ? 0u : Decoder::ImageSampleFlagLod;
			if (test.offset) memory.image_sample_flags |= Decoder::ImageSampleFlagOffset;
			if (compare) memory.image_sample_flags |= Decoder::ImageSampleFlagCompare;
			memory.image_has_mip = test.read_mip;
			memory.image_dimension = test.dimension;
			memory.image_address_components = cursor;
			f.program.memory_info.push_back(memory);
			const auto exec = test.predicated==4 ? Value(false) : test.predicated ? f.Emit(0, ValueOpcode::INotEqual32, {f.Emit(0, ValueOpcode::GetUserData, {Value(IR::ScalarReg(0))}),Value(0u)}) : Value(true);
            const auto sampled = test.read_mip
			    ? f.Emit(0, ValueOpcode::ImageRead, {texture_handle, coords, exec}, image_memory)
			    : gather
			    ? f.Emit(0, ValueOpcode::ImageGatherRaw, {texture_handle, sampler_handle, coords,
			          Value(0u),Value(0u),Value(0u),Value(0u)}, image_memory)
			    : f.Emit(0, ValueOpcode::ImageSampleRaw, {texture_handle, sampler_handle, coords}, image_memory);
			for (uint32_t i = 0; i < 4; ++i)
				f.Store(0, output_handle, i * 4,
				    f.Emit(0, ValueOpcode::CompositeExtractU32x4, {sampled, Value(i)}), output_memory);

			if(test.predicated)setenv("KYTY_MSL_PREDICATED_IMAGE_READ","1",1);
            id<MTLFunction> function = Compile(f);
            if(test.predicated)unsetenv("KYTY_MSL_PREDICATED_IMAGE_READ");
			NSError* error = nil;
			id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
			Check(pipeline != nil, "image sampling pipeline failed");
			MTLTextureDescriptor* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
			    width:16 height:16 mipmapped:YES];
			descriptor.textureType = arrayed ? MTLTextureType2DArray : volume ? MTLTextureType3D : MTLTextureType2D;
			descriptor.arrayLength = test.cube ? 6 : arrayed ? 3 : 1;
			descriptor.depth = volume ? 16 : 1;
			descriptor.storageMode = MTLStorageModeShared;
			descriptor.usage = MTLTextureUsageShaderRead;
			id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
			Check(texture != nil, "image sampling texture allocation failed");
			for (uint32_t layer = 0; layer < descriptor.arrayLength; ++layer) {
				for (uint32_t mip = 0; mip < 5; ++mip) {
					const uint32_t size = 16 >> mip, depth = volume ? size : 1;
					std::vector<float> pixels(size * size * depth * 4);
					for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = 1 + layer * 100 + mip * 10 + i % 4;
					if (test.offset) {
						for (size_t i = 0; i < pixels.size(); ++i) pixels[i] += (i / 4) * 4;
					}
					[texture replaceRegion:MTLRegionMake3D(0,0,0,size,size,depth) mipmapLevel:mip slice:layer
					    withBytes:pixels.data() bytesPerRow:size * 16 bytesPerImage:size * size * 16];
				}
			}
			MTLSamplerDescriptor* sampler_descriptor = [MTLSamplerDescriptor new];
			sampler_descriptor.minFilter = sampler_descriptor.magFilter = MTLSamplerMinMagFilterNearest;
			sampler_descriptor.mipFilter = MTLSamplerMipFilterNearest;
			sampler_descriptor.supportArgumentBuffers = YES;
			id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sampler_descriptor];
			id<MTLBuffer> output = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
			std::memset(output.contents, 0xcd, 16);
			id<MTLArgumentEncoder> arguments = [function newArgumentEncoderWithBufferIndex:0];
			id<MTLBuffer> argbuf = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
			[arguments setArgumentBuffer:argbuf offset:0];
			[arguments setBuffer:output offset:0 atIndex:0];
			[arguments setTexture:texture atIndex:64];
			[arguments setSamplerState:sampler atIndex:128];
			uint32_t push[32] {}, sizes[Msl::StageMetadataWords] {16};
			if (test.predicated==1) push[0]=1;
            if (test.offset) push[0] = 0x003f013fu; // x = -1, y = +1, z = -1
			if (compare) sizes[Msl::SamplerCompareBase] = static_cast<uint32_t>(test.compare);
			id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
			id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
			[encoder setComputePipelineState:pipeline]; [encoder setBuffer:argbuf offset:0 atIndex:0];
			[encoder setBytes:push length:sizeof(push) atIndex:1]; [encoder setBytes:sizes length:sizeof(sizes) atIndex:25];
			[encoder useResource:texture usage:MTLResourceUsageRead]; [encoder useResource:output usage:MTLResourceUsageWrite];
			[encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
			[encoder endEncoding]; [command commit]; [command waitUntilCompleted];
			Check(command.status == MTLCommandBufferStatusCompleted, "image sampling dispatch failed");
			const auto* actual = static_cast<const float*>(output.contents);
			for (uint32_t i = 0; i < 4; ++i) {
				float expected = 1 + test.expected_layer * 100 + (gather ? test.gather_component : 20 + i);
				if (test.offset) {
					// Mip 2 is 4x4 (or 4x4x4). Shift its center to (1,3) or (1,3,1).
					expected += (1 + 3 * 4 + (volume ? 16 : 0)) * 4;
				}
				if (compare) {
					// The sample equals the reference at mip 2. The gather reads 1 at mip 0.
					const float depth = gather ? 1.0f : 21.0f;
					const bool matches[] = {false, 21 < depth, 21 == depth, 21 <= depth,
					                        21 > depth, 21 != depth, 21 >= depth, true};
					expected = matches[test.compare] ? 1.0f : 0.0f;
				}
				if(test.predicated>=2)expected=0.0f;
                if (actual[i] != expected) {
					std::fprintf(stderr, "%s: component %u expected %g, got %g\n", test.name, i, expected, actual[i]);
					throw std::runtime_error("image sampling result mismatch");
				}
			}
		} catch (const std::exception& error) {
			if(test.predicated)unsetenv("KYTY_MSL_PREDICATED_IMAGE_READ");
            ++failures;
			std::fprintf(stderr, "%s: %s\n", test.name, error.what());
		}
	}
	std::printf("Image sampling: %zu GPU cases / %u failures\n", std::size(cases), failures);
	Check(failures == 0, "image sampling regressions");
}

static void StridedImageSelection() {
    using namespace ShaderRecompiler;
    // Exact runtime map from the direct-record materialization fixture.
    // Root ordinal zero is a typed null texture. Unmapped and UINT_MAX keys
    // must select it, not the first valid descriptor in the table.
    Fixture f;
    f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::FlattenedSrt,{}});
    IR::ImageResource root{};
    root.resource_class=IR::ImageResourceClass::Sampled;
    root.numeric_class=Prospero::TextureNumericClass::Float;
    root.dimension=Decoder::ImageDimension::Dim2D;
    root.read=true;root.indirect_root=0;root.indirect_mapping_offset=0;
    root.indirect_search_iterations=3;root.indirect_resources={0,1,2};
    f.program.info.images.push_back(root);
    auto child=root;child.indirect_resources.clear();child.indirect_search_iterations=0;
    f.program.info.images.push_back(child);f.program.info.images.push_back(child);
    f.program.info.samplers.emplace_back();
    f.program.bindings.descriptors.push_back({*IR::DescriptorBindingForImage(root),{0,1,2}});
    f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::Samplers,{0}});
    const auto key=f.Emit(0,ValueOpcode::GetUserData,{Value(IR::ScalarReg(0))});
    const auto tex=f.Emit(0,ValueOpcode::GetImageResource,
        {key,Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
    const auto sampler=f.Emit(0,ValueOpcode::GetSamplerResource,{Value(0u),Value(0u),Value(0u),Value(0u)});
    const auto half=Value(std::bit_cast<uint32_t>(.5f));
    const auto coords=f.Emit(0,ValueOpcode::MakeImageAddress,
        {half,half,Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
    IR::MemoryInfo m{};m.kind=IR::ResourceKind::Image;m.image_dimension=root.dimension;
    m.image_sample_flags=Decoder::ImageSampleFlagLevelZero;m.image_address_components=2;m.dmask=15;
    const uint64_t mi=f.program.memory_info.size();f.program.memory_info.push_back(m);
    const auto sample=f.Emit(0,ValueOpcode::ImageSampleRaw,{tex,sampler,coords},mi);
    const auto output_handle=f.Buffer(0);const auto mem=f.Memory(0);
    for(uint32_t i=0;i<4;++i)f.Store(0,output_handle,i*4,
        f.Emit(0,ValueOpcode::CompositeExtractU32x4,{sample,Value(i)}),mem);
    auto fn=Compile(f);NSError* error=nil;
    auto pipe=[device newComputePipelineStateWithFunction:fn error:&error];
    Check(pipe!=nil,"strided image GPU pipeline failed");
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
        width:1 height:1 mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;
    std::array<id<MTLTexture>,3> textures{};
    const float colors[3][4]={{0,0,0,0},{.25f,.5f,.75f,1.f},{1.f,.75f,.5f,.25f}};
    for(unsigned i=0;i<3;++i) {
        textures[i]=[device newTextureWithDescriptor:td];
        Check(textures[i]!=nil,"strided image texture allocation failed");
        [textures[i] replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:colors[i] bytesPerRow:16];
    }
    auto sd=[MTLSamplerDescriptor new];sd.supportArgumentBuffers=YES;
    sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterNearest;
    auto samp=[device newSamplerStateWithDescriptor:sd];
    auto args=[fn newArgumentEncoderWithBufferIndex:0];
    auto ab=[device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
    auto output=[device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    auto map=[device newBufferWithLength:44 options:MTLResourceStorageModeShared];
    [args setArgumentBuffer:ab offset:0];[args setBuffer:output offset:0 atIndex:0];
    for(unsigned i=0;i<3;++i)[args setTexture:textures[i] atIndex:64+i];
    [args setSamplerState:samp atIndex:128];[args setBuffer:map offset:0 atIndex:160];
    auto queue=[device newCommandQueue];
    const uint32_t keys[]={0,1,2,3,4,5,UINT32_MAX-1,UINT32_MAX};
    for(bool updated:{false,true}) {
        const uint32_t a=updated?2u:1u,b=updated?1u:2u;
        const uint32_t entries[]={5,0,a,1,b,2,a,3,0,UINT32_MAX,0};
        std::memcpy(map.contents,entries,sizeof(entries));
        for(auto key:keys) {
            IR::PushData push{};push.dwords[0]=key;
            std::array<uint32_t,Msl::StageMetadataWords> sizes{};sizes[0]=16;
            std::memset(output.contents,0xcd,32);
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];[enc setBuffer:ab offset:0 atIndex:0];
            [enc setBytes:&push length:sizeof(push) atIndex:1];
            [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];
            [enc useResource:map usage:MTLResourceUsageRead];[enc useResource:output usage:MTLResourceUsageWrite];
            for(auto t:textures)[enc useResource:t usage:MTLResourceUsageRead];
            [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            Check(cb.status==MTLCommandBufferStatusCompleted,"strided image GPU dispatch failed");
            const auto ordinal=key==0||key==2?a:key==1?b:0;
            Check(std::memcmp(output.contents,colors[ordinal],16)==0,"strided image selected wrong texture");
            auto* guard=static_cast<const uint32_t*>(output.contents);
            for(unsigned i=4;i<8;++i)Check(guard[i]==0xcdcdcdcdu,"strided image output guard modified");
        }
    }
    std::puts("Strided image selection: 16 GPU cases, distinct textures, duplicate keys, null and absent keys, refreshed mapping, guards");
}

static void FormattedStores() {
	Fixture f;
	f.program.info.buffers[0].descriptor_format = Prospero::BufferFormat::k8_8_8_8UNorm;
	const auto buffer = f.Buffer(0);
	const auto rgba = f.Emit(0, ValueOpcode::CompositeConstructU32x4,
	    {Value(std::bit_cast<uint32_t>(0.5f)), Value(std::bit_cast<uint32_t>(-1.0f)),
	     Value(std::bit_cast<uint32_t>(2.0f)), Value(std::bit_cast<uint32_t>(0.25f))});
	const auto memory = f.Memory(0, true);
	f.Emit(0, ValueOpcode::StoreBufferU32x4, {buffer,Value(0u),Value(0u),Value(0u),rgba,Value(true)}, memory);
	f.Store(0, buffer, 4, Value(std::bit_cast<uint32_t>(0.5f)), memory);
	f.Store(0, buffer, 7, Value(0xffffffffu), memory); // complete format is out of bounds
	const auto output = Run(f, 8);
	const uint8_t expected[8] {128,0,255,64,128,0,0,0};
	Check(std::memcmp(output.data(), expected, 8) == 0, "RGBA8 formatted store or missing-component fill incorrect");
	Check(output[8] == 0xcd, "formatted store crossed its descriptor bounds");
}

static void PatchNullResources() {
    using namespace ShaderRecompiler::Msl;
    for(const auto dim:{ShaderRecompiler::Decoder::ImageDimension::Dim2D,ShaderRecompiler::Decoder::ImageDimension::Dim3D}) {
        const bool volume=dim==ShaderRecompiler::Decoder::ImageDimension::Dim3D;
        Fixture f;
        f.program.stage=ShaderType::Local;
        f.program.wave_size=64;
        IR::ImageResource image{};
        image.resource_class=IR::ImageResourceClass::Sampled;
        image.numeric_class=Prospero::TextureNumericClass::Float;
        image.dimension=dim;image.read=true;
        f.program.info.images.push_back(image);f.program.info.samplers.emplace_back();
        f.program.bindings.descriptors.push_back({*IR::DescriptorBindingForImage(image),{0}});
        f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::Samplers,{0}});
        const auto raw=f.Emit(0,ValueOpcode::LoadBufferU32x4,{f.Buffer(0),Value(0u),Value(0u),Value(0u),Value(true)},f.Memory(0));
        const auto tex=f.Emit(0,ValueOpcode::GetImageResource,{Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
        const auto samp=f.Emit(0,ValueOpcode::GetSamplerResource,{Value(0u),Value(0u),Value(0u),Value(0u)});
        const uint64_t m=f.program.memory_info.size();
        IR::MemoryInfo memory{};memory.kind=IR::ResourceKind::Image;memory.dmask=15;
        memory.image_sample_flags=ShaderRecompiler::Decoder::ImageSampleFlagLevelZero;
        memory.image_dimension=dim;memory.image_address_components=volume?3:2;
        f.program.memory_info.push_back(memory);
        const auto half=Value(std::bit_cast<uint32_t>(0.5f));
        const auto coords=f.Emit(0,ValueOpcode::MakeImageAddress,{half,half,half,Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
        const auto sampled=f.Emit(0,ValueOpcode::ImageSampleRaw,{tex,samp,coords},m);
        for(uint32_t i=0;i<8;++i) {
            const auto word=f.Emit(0,ValueOpcode::CompositeExtractU32x4,{i<4?raw:sampled,Value(i%4)});
            f.Emit(0,ValueOpcode::SetTessellationAttribute,{Value(uint32_t(IR::TessellationAttribute::LocalOutput)),Value(i*4),word,Value(true)});
        }
        ShaderVertexInputInfo vertex{};vertex.tess={.input_control_points=1,.output_control_points=4,.ls_stride=32,.hs_stride=48,.domain=2,.partitioning=2,.output_topology=3};
        ShaderStageInputInfo input{};input.vertex=&vertex;
        auto emitted=EmitTessellationProgram(f.program,input,{32,48,0,0});
        Check(emitted.success,"patch null resource emission failed");
        NSError* err=nil;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:emitted.source.c_str()] options:nil error:&err];
        if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
        Check(lib!=nil,"patch null resource shader compilation failed");
        auto fn=[lib newFunctionWithName:@"main0"];auto pipe=[device newComputePipelineStateWithFunction:fn error:&err];
        Check(pipe!=nil,"patch null resource pipeline failed");
        auto td=[MTLTextureDescriptor new];td.textureType=volume?MTLTextureType3D:MTLTextureType2D;td.pixelFormat=MTLPixelFormatRGBA32Float;
        td.width=td.height=1;td.depth=1;td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;
        auto texture=[device newTextureWithDescriptor:td];Check(texture!=nil,"patch null resource texture failed");
        const float rgba[]={0.25f,0.5f,0.75f,1.f};
        [texture replaceRegion:MTLRegionMake3D(0,0,0,1,1,1) mipmapLevel:0 slice:0 withBytes:rgba bytesPerRow:16 bytesPerImage:16];
        auto sd=[MTLSamplerDescriptor new];sd.supportArgumentBuffers=YES;auto sampler=[device newSamplerStateWithDescriptor:sd];
        auto arg=[fn newArgumentEncoderWithBufferIndex:0];
        auto ab=[device newBufferWithLength:arg.encodedLength options:MTLResourceStorageModeShared];
        auto source=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        const uint32_t pattern[]={0xaabbccddu,0x11223344u,0x55667788u,0xdeadbeefu};
        std::memcpy(source.contents,pattern,16);std::memset(ab.contents,0,ab.length);
        [arg setArgumentBuffer:ab offset:0];[arg setBuffer:source offset:0 atIndex:0];[arg setTexture:texture atIndex:64];[arg setSamplerState:sampler atIndex:128];
        auto inv=[device newBufferWithLength:8 options:MTLResourceStorageModeShared];std::memset(inv.contents,0,8);
        auto output=[device newBufferWithLength:48 options:MTLResourceStorageModeShared];
        auto fault=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        IR::PushData pc{};const uint32_t count=1;
        auto queue=[device newCommandQueue];
        for(uint32_t size:{0u,4u,16u})for(uint32_t null:{0u,1u}) {
            std::array<uint32_t,TessStageMetadataWords> sizes{};sizes[0]=size;sizes[TessNullImageMaskBase]=null;
            std::memset(output.contents,0xcd,48);std::memset(fault.contents,0,4);
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];[enc setBuffer:ab offset:0 atIndex:0];[enc setBytes:&pc length:sizeof(pc) atIndex:1];
            [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];[enc useResource:source usage:MTLResourceUsageRead];[enc useResource:texture usage:MTLResourceUsageRead];
            [enc setBuffer:inv offset:0 atIndex:2];[enc setBuffer:output offset:0 atIndex:3];[enc setBytes:&count length:4 atIndex:7];[enc setBuffer:fault offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[enc endEncoding];[cb commit];[cb waitUntilCompleted];
            Check(cb.status==MTLCommandBufferStatusCompleted,"patch null resource GPU dispatch failed");
            auto* words=static_cast<const uint32_t*>(output.contents);
            for(uint32_t i=0;i<4;++i) {
                Check(words[i]==(i<size/4?pattern[i]:0),"patch raw buffer escaped logical V# bounds");
                Check(words[4+i]==(null?0u:std::bit_cast<uint32_t>(rgba[i])),"null T# did not return zero or live T# was changed");
                Check(words[8+i]==0xcdcdcdcdu,"patch scratch guard overwritten");
            }
            Check(*static_cast<const uint32_t*>(fault.contents)==0,"patch null resource fault");
        }
    }
    std::printf("Patch null descriptors: 12 GPU dispatches, exact zero/bounded/live reads and intact guards\n");
}

// Verify 16 input records, four independent output writers and ordered
// cross-control-point reads. Phase one must not overwrite phase zero.
static void PatchControlReadback(uint32_t input_cp) {
    using namespace ShaderRecompiler::Msl;
    using Kind=IR::TessellationAttribute;
    Fixture f(1);
    f.program.stage=ShaderType::TessellationControl;
    f.program.wave_size=64;
    ShaderVertexInputInfo vertex{};
    vertex.tess={.input_control_points=input_cp,.output_control_points=4,.ls_stride=24,.hs_stride=192,
                 .domain=2,.partitioning=2,.output_topology=2};
    ShaderStageInputInfo input{};input.vertex=&vertex;
    auto lane=f.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::InvocationId)),Value(0u)});
    f.Emit(0,ValueOpcode::Barrier,{});
    auto active=f.Emit(0,ValueOpcode::ULessThan32,{lane,Value(4u)});
    auto first=f.Emit(0,ValueOpcode::IEqual32,{lane,Value(0u)});
    auto index=f.Emit(0,ValueOpcode::ISub32,{Value(input_cp-1u),lane});
    auto offset=f.Emit(0,ValueOpcode::IMul32,{index,Value(24u)});
    auto value=f.Emit(0,ValueOpcode::GetTessellationAttribute,{Value(uint32_t(Kind::ControlInput)),offset,active});
    auto own=f.Emit(0,ValueOpcode::IMul32,{lane,Value(192u)});
    f.Emit(0,ValueOpcode::SetTessellationAttribute,{Value(uint32_t(Kind::ControlOutput)),own,value,active});
    auto sum=Value(0u);
    for(uint32_t i=0;i<4;++i) {
        auto read=f.Emit(0,ValueOpcode::GetTessellationAttribute,{Value(uint32_t(Kind::ControlOutput)),Value(192u*i),first});
        sum=f.Emit(0,ValueOpcode::IAdd32,{sum,read});
    }
    f.Emit(0,ValueOpcode::SetTessellationAttribute,{Value(uint32_t(Kind::PatchOutput)),Value(0x7fa0u),sum,first});
    for(uint32_t i=0;i<6;++i)
        f.Emit(0,ValueOpcode::SetTessellationAttribute,{Value(uint32_t(Kind::Factor)),Value(4u*i),Value(std::bit_cast<uint32_t>(2.f)),first});
    TessellationLayout layout;std::string error;
    Check(ReflectTessellationLayout(f.program,input,layout,error),error.c_str());
    Check(layout.control_readback && layout.patch_bytes==16,"control readback reflection");
    const auto msl=EmitTessellationProgram(f.program,input,layout);
    Check(msl.success,"control readback emission");
    Check(msl.fused_patch_factors==(std::getenv("KYTY_METAL_TESS_FUSE_FACTORS")!=nullptr),"fused readback path not exercised");
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:msl.source.c_str()] options:nil error:&err];
    if(!lib)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
    Check(lib!=nil,"control readback Metal library");
    auto fn=[lib newFunctionWithName:@"main0"];
    auto pipe=[device newComputePipelineStateWithFunction:fn error:&err];
    Check(pipe!=nil,"control readback pipeline");
    auto arg=[fn newArgumentEncoderWithBufferIndex:0];
    auto make=[&](size_t bytes,uint32_t fill) {
        auto b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        Check(b!=nil,"control readback buffer");
        std::fill_n(static_cast<uint32_t*>(b.contents),bytes/4,fill);
        return b;
    };
    constexpr uint32_t patches=3;
    auto local=make(patches*input_cp*24,0),control=make(patches*4*192+16,0xcdcdcdcdu);
    auto aux=make(patches*16+16,0xcdcdcdcdu),raw=make(patches*24+16,0x7fc00000u),fault=make(patches*4,0);
    auto packed=make(patches*12+16,0xa7a7a7a7u);
    auto ab=make(arg.encodedLength,0),dummy=make(4,0);
    [arg setArgumentBuffer:ab offset:0];[arg setBuffer:dummy offset:0 atIndex:0];
    for(uint32_t p=0;p<patches;++p)for(uint32_t j=0;j<input_cp;++j)
        static_cast<uint32_t*>(local.contents)[p*input_cp*6+j*6]=100*p+j;
    auto queue=[device newCommandQueue];IR::PushData pc{};
    std::array<uint32_t,TessStageMetadataWords> sizes{};
    for(uint32_t phase=0;phase<2;++phase) {
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];[enc setBuffer:ab offset:0 atIndex:0];
        [enc setBytes:&pc length:sizeof(pc) atIndex:1];[enc setBuffer:local offset:0 atIndex:3];
        [enc setBuffer:control offset:0 atIndex:4];[enc setBuffer:aux offset:0 atIndex:5];
        [enc setBuffer:raw offset:0 atIndex:6];[enc setBytes:&patches length:4 atIndex:7];
        [enc setBuffer:fault offset:0 atIndex:8];[enc setBytes:&phase length:4 atIndex:9];
        if(msl.fused_patch_factors)[enc setBuffer:packed offset:0 atIndex:10];
        [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];[enc useResource:dummy usage:MTLResourceUsageRead];
        [enc dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted,"control readback dispatch");
        const auto* cw=static_cast<const uint32_t*>(control.contents);
        const auto* aw=static_cast<const uint32_t*>(aux.contents);
        const auto* rw=static_cast<const uint32_t*>(raw.contents);
        if(msl.fused_patch_factors) {
            const auto* pw=static_cast<const uint16_t*>(packed.contents);
            for(unsigned i=0;i<patches*6;++i)Check(pw[i]==(phase?0x4000u:0xa7a7u),"fused packed factor or phase zero wrong");
            Check(pw[patches*6]==0xa7a7u,"fused factor tail touched");
        }
        for(uint32_t p=0;p<patches;++p) {
            Check(static_cast<const uint32_t*>(fault.contents)[p]==0,"control readback bounds fault");
            for(uint32_t cp=0;cp<4;++cp) {
                Check(cw[p*192+cp*48]==100*p+input_cp-1-cp,"control point value mismatch");
                for(uint32_t j=1;j<48;++j)Check(cw[p*192+cp*48+j]==0xcdcdcdcdu,"control point padding modified");
            }
            Check(aw[p*4]==(phase?400*p+4*(input_cp-1)-6:0xcdcdcdcdu),"ordered control reduction mismatch");
            for(uint32_t i=0;i<6;++i)Check(rw[p*6+i]==(phase?std::bit_cast<uint32_t>(2.f):0x7fc00000u),"factor written in wrong phase");
        }
        Check(cw[patches*192]==0xcdcdcdcdu && aw[patches*4]==0xcdcdcdcdu &&
              rw[patches*6]==0x7fc00000u,"patch scratch guard changed");
    }
    f.Emit(0,ValueOpcode::SetTessellationAttribute,{Value(uint32_t(Kind::ControlOutput)),own,value,active});
    Check(!EmitTessellationProgram(f.program,input,layout).success,"read-before-control-write accepted");
    std::printf("Patch %u->4 control readback: 3 patches, 2 GPU phases, exact values and guards; unsafe replay rejected\n",input_cp);
}

static void RawBufferBounds() {
	const ValueOpcode loads[] = {ValueOpcode::LoadBufferU32, ValueOpcode::LoadBufferU32x2,
	    ValueOpcode::LoadBufferU32x3, ValueOpcode::LoadBufferU32x4};
	const ValueOpcode stores[] = {ValueOpcode::StoreBufferU32, ValueOpcode::StoreBufferU32x2,
	    ValueOpcode::StoreBufferU32x3, ValueOpcode::StoreBufferU32x4};
	for (uint32_t count = 1; count <= 4; ++count) for (uint32_t size : {0u, 3u, 12u, 32u})
	for (uint32_t offset : {0u, 8u, 28u, 32u, 0xfffffffcu}) {
		Fixture f(2);
		const auto handle = f.Buffer(0);
		const auto read = f.Memory(0), write = f.Memory(1);
		const auto value = f.Emit(0, loads[count-1], {handle,Value(0u),Value(offset),Value(0u),Value(true)}, read);
		f.Emit(0, stores[count-1], {handle,Value(0u),Value(0u),Value(0u),value,Value(true)}, write);
		const auto output = Run(f, size);
		for (uint32_t c=0;c<count;++c) {
			uint32_t actual; std::memcpy(&actual, output.data()+c*4,4);
			const bool valid = offset / 4 < size / 4 && c < size / 4 - offset / 4;
			const uint32_t expected = valid ? (offset==0 && c==0 ? 0xcd1234cdu : 0xcdcdcdcdu) : 0u;
			Check(actual==expected, "raw vector load crossed bounds or aliased the final word");
		}
	}
	for (uint32_t count=1;count<=4;++count) for(uint32_t size:{0u,3u,12u,32u})
	for(uint32_t offset:{8u,28u,32u,0xfffffffcu}) {
		Fixture f;
		const auto h=f.Buffer(0);
		const auto mem=f.Memory(0);
		Value value(0x12345678u);
		if(count>1) {
			const auto op=count==2 ? ValueOpcode::CompositeConstructU32x2 : count==3 ? ValueOpcode::CompositeConstructU32x3 : ValueOpcode::CompositeConstructU32x4;
			value = count==2 ? f.Emit(0,op,{value,value}) : count==3 ? f.Emit(0,op,{value,value,value}) : f.Emit(0,op,{value,value,value,value});
		}
		f.Emit(0,stores[count-1],{h,Value(0u),Value(offset),Value(0u),value,Value(true)},mem);
		const auto output=Run(f,size);
		for(uint32_t c=0;c<8;++c) {
			uint32_t actual; std::memcpy(&actual,output.data()+c*4,4);
			const bool written=c<size/4 && c>=offset/4 && c-offset/4<count;
			Check(actual==(written ? 0x12345678u : c==0 ? 0xcd1234cdu : 0xcdcdcdcdu), "raw vector store crossed bounds or clamped to final word");
		}
	}
}

static void StorageImageChannelMapping() {
	constexpr uint32_t reverse = 7u | (6u << 3u) | (5u << 6u) | (4u << 9u);
	const uint32_t texture_formats[] = {32, 32, 16, 32};
	for (size_t check = 0; check < std::size(texture_formats); ++check) {
		const bool array = check == 3;
		const bool sparse = check == 1 || check == 2;
		const bool packed_16 = texture_formats[check] == 16;
		const uint32_t slice = array ? 5u : 0u;
		Fixture f(0);
		IR::ImageResource image {};
		image.resource_class = IR::ImageResourceClass::Storage;
		image.numeric_class = Prospero::TextureNumericClass::Float;
		using Dimension = ShaderRecompiler::Decoder::ImageDimension;
		image.dimension = array ? Dimension::Dim2DArray : Dimension::Dim3D;
		image.shader_swizzle = reverse;
		image.written = true;
		f.program.info.images.push_back(image);
		f.program.bindings.descriptors.push_back({*IR::DescriptorBindingForImage(image), {0}});
		const auto handle = f.Emit(0, ValueOpcode::GetImageResource,
		    {Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
		const auto address = f.Emit(0, ValueOpcode::MakeImageAddress,
		    {Value(0u),Value(0u),Value(slice),Value(0u),Value(0u),Value(0u),Value(0u),
		     Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
		IR::MemoryInfo memory {};
		memory.kind = IR::ResourceKind::Image;
		memory.dmask = sparse ? 0x5u : 0xfu;
		memory.data_bits = texture_formats[check];
		memory.data_dwords = packed_16 ? 1 : sparse ? 2 : 4;
		memory.image_dimension = image.dimension;
		memory.image_address_components = 3;
		f.program.memory_info.push_back(memory);
		const auto value = f.Emit(0, ValueOpcode::CompositeConstructU32x4, {
		    Value(packed_16 ? 0x38003400u : std::bit_cast<uint32_t>(0.25f)),
		    Value(std::bit_cast<uint32_t>(sparse ? 0.5f : 0.375f)),
		    Value(std::bit_cast<uint32_t>(0.5f)),
		    Value(std::bit_cast<uint32_t>(1.0f)),
		});
		f.Emit(0, ValueOpcode::ImageWrite, {handle, address, value, Value(true)});
		id<MTLFunction> function = Compile(f);
		NSError* error = nil;
		id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
		Check(pipeline != nil, "storage image mapping pipeline failed");
		MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
		    width:array ? 2u : 1u height:array ? 2u : 1u mipmapped:array];
		desc.textureType = array ? MTLTextureType2DArray : MTLTextureType3D;
		desc.arrayLength = array ? 6u : 1u;
		desc.storageMode = MTLStorageModeShared;
		desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
		id<MTLTexture> texture = [device newTextureWithDescriptor:desc];
		id<MTLTexture> target = array ? [texture newTextureViewWithPixelFormat:texture.pixelFormat
		    textureType:MTLTextureType2DArray levels:NSMakeRange(1, 1) slices:NSMakeRange(0, 6)] : texture;
		Check(target != nil, "storage image mapping texture view failed");
		id<MTLArgumentEncoder> args = [function newArgumentEncoderWithBufferIndex:0];
		id<MTLBuffer> argbuf = [device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
		[args setArgumentBuffer:argbuf offset:0];
		[args setTexture:target atIndex:64];
		const uint32_t push[32] {}, sizes[64] {};
		id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
		id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
		[encoder setComputePipelineState:pipeline]; [encoder setBuffer:argbuf offset:0 atIndex:0];
		[encoder setBytes:push length:sizeof(push) atIndex:1]; [encoder setBytes:sizes length:sizeof(sizes) atIndex:25];
		[encoder useResource:target usage:MTLResourceUsageWrite];
		[encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
		[encoder endEncoding]; [command commit]; [command waitUntilCompleted];
		Check(command.status == MTLCommandBufferStatusCompleted, "storage image mapping dispatch failed");
		float result[4] {};
		[texture getBytes:result bytesPerRow:16 bytesPerImage:16 fromRegion:MTLRegionMake3D(0,0,0,1,1,1)
		    mipmapLevel:array ? 1u : 0u slice:slice];
		const float expected[] = {sparse ? 0.0f : 1.0f, 0.5f, sparse ? 0.0f : 0.375f, 0.25f};
		Check(std::equal(std::begin(result), std::end(result), expected),
		      "storage image ignored inverse DST_SEL or compacted DMASK");
	}
	std::printf("Storage image channel mapping: %zu GPU cases passed\n", std::size(texture_formats));
}

static void DeclaredLds() {
	Fixture f;
	f.lds_dwords = 384;
	const auto memory = f.program.memory_info.size();
	f.program.memory_info.push_back({.kind=IR::ResourceKind::Lds});
	f.Emit(0,ValueOpcode::WriteSharedU32,{Value(383u*4),Value(0x12345678u),Value(true)},memory);
	f.Emit(0,ValueOpcode::WriteSharedU32,{Value(383u*4),Value(0u),Value(false)},memory);
	f.Emit(0,ValueOpcode::WriteSharedU32,{Value(384u*4),Value(0u),Value(true)},memory);
	const auto value = f.Emit(0,ValueOpcode::LoadSharedU32,{Value(383u*4),Value(true)},memory);
	const auto oob = f.Emit(0,ValueOpcode::LoadSharedU32,{Value(384u*4),Value(true)},memory);
	const auto inactive = f.Emit(0,ValueOpcode::LoadSharedU32,{Value(383u*4),Value(false)},memory);
	const auto handle=f.Buffer(0);
	const auto output_memory=f.Memory(0);
	f.Store(0,handle,0,value,output_memory);
	f.Store(0,handle,4,oob,output_memory);
	f.Store(0,handle,8,inactive,output_memory);
	const auto output=Run(f);
	uint32_t actual;std::memcpy(&actual,output.data(),4);
	Check(actual==0x12345678u,"declared LDS final dword failed");
	std::memcpy(&actual,output.data()+4,4); Check(actual==0,"LDS out-of-range read did not return zero");
	std::memcpy(&actual,output.data()+8,4); Check(actual==0,"inactive LDS read did not return zero");
}

static void LargeLdsEmission() {
	Fixture f;
	ShaderComputeInputInfo compute {};
	compute.lds_size_dwords = 9000;
	ShaderStageInputInfo input {};
	input.compute = &compute;
	f.program.memory_info.push_back({.kind = IR::ResourceKind::Lds});
	f.Emit(0, ValueOpcode::WriteSharedU32,
	       {Value(8999u * 4), Value(0x12345678u), Value(true)}, 0);
	const auto result = ShaderRecompiler::Msl::EmitProgram(f.program, input);
	Check(result.success && result.source.find("kyty_lds[9000]") != std::string::npos,
	      "MSL silently shortened guest LDS");
	std::printf("Large LDS emission: 36000 guest bytes retained (device limit %lu)\n",
	            static_cast<unsigned long>(device.maxThreadgroupMemoryLength));
}

static void DeviceBackedLds(bool paired = false) {
	Fixture f;
	f.metal_lds_limit_dwords = static_cast<uint32_t>(device.maxThreadgroupMemoryLength / sizeof(uint32_t));
	f.lds_dwords = paired ? 16384u : f.metal_lds_limit_dwords + 1u;
	f.program.wave_size = paired ? 64u : 32u;
	ShaderComputeInputInfo workgroup {};
	workgroup.host_subgroup_size = 32;
	workgroup.threads_num[0] = paired ? 8 : 64;
	workgroup.threads_num[1] = paired ? 8 : 1;
	workgroup.threads_num[2] = paired ? 16 : 1;
	const uint32_t guest_threads = paired ? 1024 : 64;
	const auto input = [&](IR::StageInputKind kind, uint32_t component) {
		return f.Emit(0, ValueOpcode::GetBuiltin, {Value(uint32_t(kind)), Value(component)});
	};
	const auto group_x = input(IR::StageInputKind::WorkgroupId, 0);
	const auto group_y = input(IR::StageInputKind::WorkgroupId, 1);
	const auto group_z = input(IR::StageInputKind::WorkgroupId, 2);
	const auto y = f.Emit(0, ValueOpcode::IMul32, {group_y, Value(2u)});
	const auto z = f.Emit(0, ValueOpcode::IMul32, {group_z, Value(4u)});
	const auto yz = f.Emit(0, ValueOpcode::IAdd32, {y, z});
	const auto index = f.Emit(0, ValueOpcode::IAdd32, {group_x, yz});
	const auto value = f.Emit(0, ValueOpcode::IAdd32, {index, Value(100u)});
	const auto tid = input(IR::StageInputKind::LocalInvocationIndex, 0);
	const auto writer = f.Emit(0, ValueOpcode::IEqual32, {tid, Value(0u)});
	const auto reader = f.Emit(0, ValueOpcode::IEqual32, {tid, Value(guest_threads - 1u)});
	const auto word = Value((f.lds_dwords - 1u) * 4u);
	const uint64_t lds = f.program.memory_info.size();
	f.program.memory_info.push_back({.kind = IR::ResourceKind::Lds});
	f.Emit(0, ValueOpcode::WriteSharedU32, {word, value, writer}, lds);
	f.Emit(0, ValueOpcode::Barrier, {});
	const auto read = f.Emit(0, ValueOpcode::LoadSharedU32, {word, reader}, lds);
	const auto output_offset = f.Emit(0, ValueOpcode::IMul32, {index, Value(4u)});
	const auto handle = f.Buffer(0);
	f.Emit(0, ValueOpcode::StoreBufferU32,
	       {handle, Value(0u), output_offset, Value(0u), read, reader}, f.Memory(0));

	id<MTLFunction> fn = Compile(f, nullptr, &workgroup);
	NSError* error = nil;
	id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
	if (!pipeline) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
	Check(pipeline != nil, "device-backed LDS pipeline failed");
	id<MTLBuffer> scratch = [device newBufferWithLength:8u * f.lds_dwords * sizeof(uint32_t)
	                                           options:MTLResourceStorageModePrivate];
	id<MTLBuffer> output = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
	id<MTLArgumentEncoder> args = [fn newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> argbuf = [device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
	[args setArgumentBuffer:argbuf offset:0];
	[args setBuffer:output offset:0 atIndex:0];
	uint32_t push[32] {};
	uint32_t sizes[64] {32};
	id<MTLCommandQueue> queue = [device newCommandQueue];
	id<MTLCommandBuffer> command = [queue commandBuffer];
	id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:argbuf offset:0 atIndex:0];
	[encoder setBytes:push length:sizeof(push) atIndex:1];
	[encoder setBytes:sizes length:sizeof(sizes) atIndex:25];
	[encoder setBuffer:scratch offset:0 atIndex:ShaderRecompiler::Msl::DeviceLdsBufferIndex];
	[encoder useResource:output usage:MTLResourceUsageWrite];
	const uint32_t metal_threads = paired ? guest_threads / 2u : guest_threads;
	Check(pipeline.maxTotalThreadsPerThreadgroup >= metal_threads, "device-backed LDS workgroup unsupported");
	[encoder dispatchThreadgroups:MTLSizeMake(2, 2, 2) threadsPerThreadgroup:MTLSizeMake(metal_threads, 1, 1)];
	[encoder endEncoding];
	[command commit];
	[command waitUntilCompleted];
	Check(command.status == MTLCommandBufferStatusCompleted, "device-backed LDS command failed");
	const auto* values = static_cast<const uint32_t*>(output.contents);
	for (uint32_t i = 0; i < 8; ++i) {
		Check(values[i] == 100u + i, "device-backed LDS barrier or group isolation failed");
	}
	std::printf("Device-backed LDS: final dword shared across SIMD groups in eight isolated %u-thread workgroups\n", metal_threads);
}

static void SubwordLoads() {
	Fixture f(2);
	const auto buffer = f.Buffer(0);
	const auto read = f.Memory(0);
	const auto write = f.Memory(1);
	const auto a = f.Emit(0, ValueOpcode::LoadBufferU16, {buffer,Value(0u),Value(1u),Value(0u),Value(true)}, read);
	const auto b = f.Emit(0, ValueOpcode::LoadBufferU16, {buffer,Value(0u),Value(4u),Value(0u),Value(true)}, read);
	f.Store(0, buffer, 0, a, write);
	f.Store(0, buffer, 4, b, write);
	const auto output = Run(f, 5);
	const uint32_t expected[2] {0x1234,0};
	Check(std::memcmp(output.data(), expected, 8) == 0, "unaligned/boundary subword loads incorrect");
}

static void BvhIntersections() {
    // Independent analytic geometry cases; actual BvhIntersect IR emission
    // and guest-page translation, not a hand-written alternative shader.
    Fixture f;
    f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::BdaPagetable,{}});
    const auto ud=[&](uint32_t i){return f.Emit(0,ValueOpcode::GetUserData,{Value(IR::ScalarReg(i))});};
    const auto desc=f.Emit(0,ValueOpcode::CompositeConstructU32x4,{ud(0),ud(1),ud(2),ud(3)});
    const auto ray=f.Emit(0,ValueOpcode::MakeImageAddress,{ud(4),ud(5),ud(6),ud(7),ud(8),ud(9),ud(10),ud(11),
        ud(12),ud(13),ud(14),Value(0u),Value(0u)});
    const auto active=f.Emit(0,ValueOpcode::INotEqual32,{ud(15),Value(0u)});
    const auto result=f.Emit(0,ValueOpcode::BvhIntersect,{desc,ray,active});
    auto out=f.Buffer(0);auto mem=f.Memory(0);
    for(uint32_t i=0;i<4;++i)f.Store(0,out,i*4,f.Emit(0,ValueOpcode::CompositeExtractU32x4,{result,Value(i)}),mem);
    const auto wide=f.Emit(0,ValueOpcode::CompositeConstructU64,{ud(16),ud(17)});
    const auto mask=f.Emit(0,ValueOpcode::CompositeConstructU64,{Value(0x00ff00ffu),Value(0xff00ff00u)});
    const auto anded=f.Emit(0,ValueOpcode::BitwiseAnd64,{wide,mask});
    for(uint32_t i=0;i<2;++i)f.Store(0,out,(4+i)*4,f.Emit(0,ValueOpcode::CompositeExtractU64,{anded,Value(i)}),mem);
    constexpr uint32_t page_words=4096;
    constexpr uint64_t base=0x8123400000ull;
    const auto F=[](float x){return std::bit_cast<uint32_t>(x);};
    std::vector<uint32_t> nodes(page_words*3,0xdeadbeefu);
    const float vertices[]={0,0,0,1,0,0,0,1,0,1,1,0,1,2,0};
    for(unsigned j=0;j<15;++j)nodes[j]=F(vertices[j]);
    nodes[15]=0x04040404u;
    const float boxes[4][6]={{-1,-1,5,1,1,6},{-1,-1,1,1,1,2},{3,-1,2,4,1,3},{-1,-1,3,1,1,4}};
    const auto half=[](float x){return std::bit_cast<uint16_t>(static_cast<_Float16>(x));};
    for(unsigned i=0;i<4;++i) {
        nodes[64+i]=10+i; // compressed box at byte 256
        for(unsigned j=0;j<3;++j)nodes[68+i*3+j]=uint32_t(half(boxes[i][2*j]))|(uint32_t(half(boxes[i][2*j+1]))<<16);
        nodes[page_words-16+i]=10+i; // full box spans two nonadjacent physical pages
        for(unsigned j=0;j<6;++j) {
            const unsigned k=4+i*6+j;
            nodes[k<16?page_words-16+k:2*page_words+k-16]=F(boxes[i][j]);
        }
    }
    IR::PushData push{};
    const auto reset=[&] {
        push={};
        push.dwords[0]=uint32_t(base>>8);push.dwords[1]=uint32_t(base>>40);
        push.dwords[2]=512;push.dwords[3]=0x80000000u;
        push.dwords[5]=F(100.f);push.dwords[6]=F(.25f);push.dwords[7]=F(.25f);push.dwords[8]=F(-1.f);
        push.dwords[11]=F(1.f);push.dwords[12]=push.dwords[13]=0x7f800000u;push.dwords[14]=F(1.f);push.dwords[15]=1;
        push.dwords[16]=0x12345678;push.dwords[17]=0xfedcba98;
    };
    unsigned cases=0;
    const auto run=[&] {
        auto bytes=Run(f,32,{},push,nodes,true);
        std::array<uint32_t,8> words;
        std::memcpy(words.data(),bytes.data(),32);
        Check(words[4]==0x00340078u&&words[5]==0xfe00ba00u,"BVH-associated 64-bit AND corrupted bits");
        Check(words[6]==0xcdcdcdcdu&&words[7]==0xcdcdcdcdu,"BVH output guard overwritten");
        ++cases;return std::array<uint32_t,4>{words[0],words[1],words[2],words[3]};
    };
    const std::array<uint32_t,4> bad_triangle{0x7f800000u,F(1.f),~0u,0u},bad_box{~0u,~0u,~0u,~0u};
    for(unsigned kind=0;kind<4;++kind) {
        reset();push.dwords[4]=kind;
        constexpr float xy[4][2]={{.25,.25},{.75,.75},{.75,1.25},{.25,.75}};
        push.dwords[6]=F(xy[kind][0]);push.dwords[7]=F(xy[kind][1]);
        const auto r=run();
        Check(r[0]==r[1]&&std::fabs(std::bit_cast<float>(r[0]))==1.f&&r[2]==0x04040404u+kind&&r[3]==1u,
            "triangle kind or winding result mismatch");
    }
    reset();push.dwords[3]|=0x01000000u;
    Check(run()==std::array<uint32_t,4>{F(-1),F(-1),F(-.5f),F(-.25f)},"barycentric remap mismatch");
    reset();push.dwords[6]=F(2.f);
    auto miss=run();Check(miss[0]==0x7f800000u&&miss[1]==F(1)&&miss[3]==0,"triangle outside ray hit");
    reset();push.dwords[8]=F(1.f);miss=run();Check(miss[0]==0x7f800000u&&miss[3]==0,"backwards triangle ray hit");
    reset();push.dwords[6]=0x7fc00000u;Check(run()==bad_triangle,"NaN ray accepted");
    reset();push.dwords[8]=0x7f800000u;Check(run()==bad_triangle,"infinite origin accepted");
    reset();push.dwords[3]=0;Check(run()==bad_triangle,"invalid descriptor type accepted");
    reset();push.dwords[0]+=0x80u;Check(run()==bad_triangle,"unmapped node accepted");
    reset();push.dwords[15]=0;Check(run()==std::array<uint32_t,4>{},"inactive lane intersected node");
    for(bool full:{false,true})for(bool sorted:{false,true}) {
        reset();push.dwords[4]=full?(255u<<3)|5u:(4u<<3)|4u;
        if(sorted)push.dwords[1]|=0x80000000u;
        push.dwords[6]=push.dwords[7]=push.dwords[8]=0;
        Check(run()==(sorted?std::array<uint32_t,4>{11,13,10,~0u}:std::array<uint32_t,4>{10,11,~0u,13}),"box order/precision mismatch");
        push.dwords[5]=F(4);
        Check(run()==(sorted?std::array<uint32_t,4>{11,13,~0u,~0u}:std::array<uint32_t,4>{~0u,11,~0u,13}),"box extent clip mismatch");
    }
    reset();push.dwords[4]=(255u<<3)|5u;push.dwords[2]=255;
    Check(run()==bad_box,"two-block node exceeded descriptor extent");
    reset();push.dwords[4]=(511u<<3)|5u;Check(run()==bad_box,"unmapped second block accepted");
    reset();push.dwords[4]=6;Check(run()==bad_box,"unsupported node kind accepted");
    reset();push.dwords[0]=~0u;push.dwords[1]=0xffu;push.dwords[4]=(4u<<3)|4u;
    Check(run()==bad_box,"address overflow accepted");
    std::printf("BVH intersection: %u real GPU cases, triangle kinds, barycentrics, FP16/FP32 boxes, sort, clipping, invalid/missing pages, inactive lanes and 64-bit masks\n",cases);
    setenv("KYTY_METAL_DISABLE_RAYTRACING","1",1);
    reset();Check(run()==bad_triangle,"RT-off triangle did not return miss sentinel");
    reset();push.dwords[4]=(4u<<3)|4u;Check(run()==bad_box,"RT-off box did not return miss sentinel");
    reset();push.dwords[15]=0;Check(run()==std::array<uint32_t,4>{},"RT-off inactive lane changed");
    unsetenv("KYTY_METAL_DISABLE_RAYTRACING");
    std::puts("Ray tracing disabled: 3 GPU cases, valid miss results and inactive lane");

}

static void IndirectScalarBufferReads() {
    Fixture f;
    f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::BdaPagetable,{}});
    const auto output = f.Buffer(0);
    const auto store = f.Memory(0);
    const auto load = [&](uint32_t index, uint32_t low, uint32_t high, uint32_t records,
                          uint32_t word3, uint32_t offset, uint32_t immediate) {
        const auto handle = f.Emit(0, ValueOpcode::GetBufferResource,
            {Value(low),Value(high),Value(records),Value(word3)});
        const auto memory = f.program.memory_info.size();
        f.program.memory_info.push_back({.kind=IR::ResourceKind::IndirectBuffer,.offset=immediate});
        const auto value = f.Emit(0, ValueOpcode::ReadConstBuffer, {handle,Value(offset)}, memory);
        f.Store(0,output,index*4,value,store);
    };
    load(0,0x23400000u,0x81u,8u,0u,4u,0u); // zero stride, last full dword
    load(1,0x23400000u,0x81u | (4u<<16),2u,0u,7u,0u); // stride, alignment
    load(2,0x23400000u,0x81u,7u,0u,4u,0u); // incomplete dword
    load(3,0x23400000u,0x81u,8u,0x40000000u,4u,0u); // invalid descriptor type
    load(4,0x23408000u,0x81u,8u,0u,4u,0u); // unmapped page
    load(5,0x23400000u,0x81u,8u,0u,0u,4u); // immediate
    load(6,0x23400000u,0x81u,8u,0u,0xfffffffcu,4u); // no 32-bit wraparound
    load(7,0x23400000u,0x81u | (4u<<16),0xffffffffu,0u,4u,0u); // 64-bit size
    const auto result = Run(f);
    const uint32_t expected[] = {0x12345678u,0x12345678u,0,0,0,0x12345678u,0,0x12345678u};
    Check(std::memcmp(result.data(),expected,sizeof(expected))==0,"indirect scalar descriptor load bounds or data incorrect");
    std::puts("Indirect scalar buffer: 8 GPU cases passed");
}

static void GuestAddressLoads() {
	Fixture f;
	f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::BdaPagetable,{}});
	const auto buffer = f.Buffer(0);
	const auto write = f.Memory(0);
	const auto handle = f.Emit(0, ValueOpcode::GetAddressResource, {Value(0xfffffff0u),Value(0x80u)});
	const auto load = [&](uint32_t destination, uint64_t address, IR::ResourceKind kind,
	                      bool full = true, uint32_t offset = 0, bool active = true,
	                      ValueOpcode opcode = ValueOpcode::LoadAddressU32) {
		const auto memory = f.program.memory_info.size();
		f.program.memory_info.push_back({.kind=kind,.offset=offset,.address_is_full=full});
		const auto value = f.Emit(0, opcode,
		    {handle,Value(uint32_t(address)),Value(uint32_t(address >> 32)),Value(active)}, memory);
		f.Store(0, buffer, destination, value, write);
	};
	load(0, 0x8123400007ull, IR::ResourceKind::ScalarAddress); // scalar alignment
	load(4, 0x8123403ffeull, IR::ResourceKind::Flat); // spans independently mapped pages
	load(8, 0x8123408000ull, IR::ResourceKind::Global); // missing page
	load(12, 0x30, IR::ResourceKind::ScalarAddress, false); // carry from base low word
	load(16, 0x80000000004ull, IR::ResourceKind::ScalarAddress); // extended aperture
	load(20, 0x30000000000ull, IR::ResourceKind::Global); // invalid aperture
	load(24, 0x8123400004ull, IR::ResourceKind::Global, true, 0, false);
	load(28, 0x8123400005ull, IR::ResourceKind::Global, true, 0, true, ValueOpcode::LoadAddressU16);
	const auto output = Run(f);
	const uint32_t expected[8] {0x12345678u,0x1122bbaau,0u,0x42u,0x12345678u,0u,0u,0x3456u};
	Check(std::memcmp(output.data(), expected, sizeof(expected)) == 0, "guest address translation, page crossing, alignment, aperture or predication incorrect");
}

static void LoopPhiSwap() {
	Fixture f;
	const auto h = f.Block(), body = f.Block(), done = f.Block();
	const auto buffer = f.Buffer(0);
	const auto memory = f.Memory(0);
	f.program.block_info[0].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=h};
	auto& a = f.program.blocks[h]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	auto& b = f.program.blocks[h]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	auto& i = f.program.blocks[h]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	a.AddPhiOperand(f.program.blocks[0], Value(1u)); b.AddPhiOperand(f.program.blocks[0], Value(2u)); i.AddPhiOperand(f.program.blocks[0], Value(0u));
	const auto condition = f.Emit(h, ValueOpcode::ULessThan32, {Value(&i),Value(3u)});
	f.program.block_info[h].condition = condition;
	f.program.block_info[h].terminator = {.kind=CFG::TerminatorKind::ConditionalBranch,.true_block=body,.false_block=done,.merge_block=done,.continue_block=body,.loop_header=true};
	const auto next = f.Emit(body, ValueOpcode::IAdd32, {Value(&i),Value(1u)});
	a.AddPhiOperand(f.program.blocks[body], Value(&b)); b.AddPhiOperand(f.program.blocks[body], Value(&a)); i.AddPhiOperand(f.program.blocks[body], next);
	f.program.block_info[body].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=h};
	f.Store(done, buffer, 0, Value(&a), memory); f.Store(done, buffer, 4, Value(&b), memory);
	const auto output = Run(f);
	const uint32_t expected[2] {2,1};
	Check(std::memcmp(output.data(), expected, 8) == 0, "loop or simultaneous phi assignments incorrect");
}

static void DiamondPhi(bool take_true) {
	Fixture f;
	const auto yes = f.Block(), no = f.Block(), done = f.Block();
	const auto buffer = f.Buffer(0);
	const auto memory = f.Memory(0);
	f.program.block_info[0].condition = Value(take_true);
	f.program.block_info[0].terminator = {.kind=CFG::TerminatorKind::ConditionalBranch,.true_block=yes,.false_block=no,.merge_block=done};
	f.program.block_info[yes].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=done};
	f.program.block_info[no].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=done};
	auto& phi = f.program.blocks[done]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	phi.AddPhiOperand(f.program.blocks[yes], Value(17u));
	phi.AddPhiOperand(f.program.blocks[no], Value(29u));
	f.Store(done, buffer, 0, Value(&phi), memory);
	// The frontend uses stable block IDs, which need not match block positions.
	for (auto& info : f.program.block_info) {
		info.id += 10;
		if (info.terminator.true_block != UINT32_MAX) info.terminator.true_block += 10;
		if (info.terminator.false_block != UINT32_MAX) info.terminator.false_block += 10;
		if (info.terminator.merge_block != UINT32_MAX) info.terminator.merge_block += 10;
	}
	const auto output = Run(f);
	uint32_t value;
	std::memcpy(&value, output.data(), sizeof(value));
	Check(value == (take_true ? 17u : 29u), "diamond phi or stable block ID mapping incorrect");
}

static void NestedLoops() {
	Fixture f;
	const auto outer = f.Block(), inner = f.Block(), body = f.Block();
	const auto latch = f.Block(), done = f.Block();
	const auto buffer = f.Buffer(0);
	const auto memory = f.Memory(0);
	f.program.block_info[0].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=outer};
	auto& i = f.program.blocks[outer]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	auto& total = f.program.blocks[outer]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	i.AddPhiOperand(f.program.blocks[0], Value(0u));
	total.AddPhiOperand(f.program.blocks[0], Value(0u));
	f.program.block_info[outer].condition = f.Emit(outer, ValueOpcode::ULessThan32, {Value(&i),Value(3u)});
	f.program.block_info[outer].terminator = {.kind=CFG::TerminatorKind::ConditionalBranch,.true_block=inner,.false_block=done,.merge_block=done,.continue_block=latch,.loop_header=true};
	auto& j = f.program.blocks[inner]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	auto& sum = f.program.blocks[inner]->AppendNewInst(ValueOpcode::Phi, {}, uint64_t(IR::Type::U32));
	j.AddPhiOperand(f.program.blocks[outer], Value(0u));
	sum.AddPhiOperand(f.program.blocks[outer], Value(&total));
	f.program.block_info[inner].condition = f.Emit(inner, ValueOpcode::ULessThan32, {Value(&j),Value(4u)});
	f.program.block_info[inner].terminator = {.kind=CFG::TerminatorKind::ConditionalBranch,.true_block=body,.false_block=latch,.merge_block=latch,.continue_block=body,.loop_header=true};
	const auto next_j = f.Emit(body, ValueOpcode::IAdd32, {Value(&j),Value(1u)});
	const auto next_sum = f.Emit(body, ValueOpcode::IAdd32, {Value(&sum),Value(&i)});
	j.AddPhiOperand(f.program.blocks[body], next_j);
	sum.AddPhiOperand(f.program.blocks[body], next_sum);
	f.program.block_info[body].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=inner};
	const auto next_i = f.Emit(latch, ValueOpcode::IAdd32, {Value(&i),Value(1u)});
	i.AddPhiOperand(f.program.blocks[latch], next_i);
	total.AddPhiOperand(f.program.blocks[latch], Value(&sum));
	f.program.block_info[latch].terminator = {.kind=CFG::TerminatorKind::Branch,.true_block=outer};
	f.Store(done, buffer, 0, Value(&total), memory);
	const auto output = Run(f);
	uint32_t value;
	std::memcpy(&value, output.data(), sizeof(value));
	Check(value == 12u, "nested loops or loop merge phis incorrect");
}

static void DualSourceOutput() {
	Fixture f;
	f.program.stage = ShaderType::Pixel;
	f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Mrt,.index=0});
	f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Mrt,.index=1});
	id<MTLFunction> fragment = Compile(f);
	NSError* error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; vertex float4 vs(uint id [[vertex_id]]) { return float4(0,0,0,1); }" options:nil error:&error];
	MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
	d.vertexFunction = [library newFunctionWithName:@"vs"];
	d.fragmentFunction = fragment;
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.colorAttachments[0].blendingEnabled = YES;
	d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSource1Color;
	id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
	if (!pipeline) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
	Check(pipeline != nil, "dual-source fragment output did not match its blend state");
}

static void VertexReadFirstLane() {
	Fixture f;
	f.program.stage = ShaderType::Vertex;
	f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Position,.index=0});
	const auto buffer = f.Buffer(0);
	const auto memory = f.Memory(0);
	const auto vid = f.Emit(0, ValueOpcode::GetBuiltin, {Value(uint32_t(IR::StageInputKind::VertexIndex)),Value(0u)});
	const auto value = f.Emit(0, ValueOpcode::IAdd32, {vid,Value(10u)});
	const auto first = f.Emit(0, ValueOpcode::ReadFirstLane, {value,Value(true)});
	const auto selected = f.Emit(0, ValueOpcode::IEqual32, {vid,Value(1u)});
	f.Emit(0, ValueOpcode::StoreBufferU32, {buffer,Value(0u),Value(0u),Value(0u),first,selected}, memory);
	id<MTLFunction> function = Compile(f);
	MTLRenderPipelineDescriptor* descriptor = [MTLRenderPipelineDescriptor new];
	descriptor.vertexFunction = function;
	NSError* error = nil;
	id<MTLLibrary> fragment = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; fragment float4 fs() { return float4(1); }" options:nil error:&error];
	descriptor.fragmentFunction = [fragment newFunctionWithName:@"fs"];
	descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
	if (!pipeline) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
	Check(pipeline != nil, "vertex wave pipeline failed");
	id<MTLBuffer> result = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
	std::memset(result.contents, 0, 32);
	id<MTLArgumentEncoder> arguments = [function newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> argbuf = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
	[arguments setArgumentBuffer:argbuf offset:0]; [arguments setBuffer:result offset:0 atIndex:0];
	uint32_t sizes[64] {}; sizes[0] = 32;
	uint32_t push[32] {};
	MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	MTLTextureDescriptor* target = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
	target.usage = MTLTextureUsageRenderTarget;
	pass.colorAttachments[0].texture = [device newTextureWithDescriptor:target];
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandQueue> queue = [device newCommandQueue];
	id<MTLCommandBuffer> command = [queue commandBuffer];
	id<MTLRenderCommandEncoder> encoder = [command renderCommandEncoderWithDescriptor:pass];
	[encoder setRenderPipelineState:pipeline]; [encoder setVertexBuffer:argbuf offset:0 atIndex:0];
	[encoder setVertexBytes:push length:sizeof(push) atIndex:1];
	[encoder setVertexBytes:sizes length:sizeof(sizes) atIndex:25];
	[encoder setVertexBytes:push length:16 atIndex:26];
	[encoder useResource:result usage:MTLResourceUsageWrite stages:MTLRenderStageVertex];
	[encoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:32];
	[encoder endEncoding]; [command commit]; [command waitUntilCompleted];
	if (command.status != MTLCommandBufferStatusCompleted)
		std::fprintf(stderr, "Vertex wave command status=%lu error=%s\n", (unsigned long)command.status, command.error.localizedDescription.UTF8String);
	Check(command.status == MTLCommandBufferStatusCompleted, "vertex wave GPU execution failed");
	Check(*static_cast<uint32_t*>(result.contents) == 10u, "vertex ReadFirstLane did not broadcast the first active vertex");
}

static void NativePixelLinkage() {
    // The same physical export (3) is consumed with two interpolation
    // modes; locn0 is occupied by an unused real VS export. The link
    // plan must replace ONLY that unused location with the real alias.
    ShaderPixelInputInfo ps{};ps.input_num=7;
    const uint32_t settings[]={3u,0x403u,0x120u,0x220u,0x20u,0x320u,0x423u};
    std::copy_n(settings,7,ps.interpolator_settings);
    ps.custom_interpolation_mask=1u<<6;
    const uint32_t active[]={0,1,2,3,4,5,6};
    auto plan=BuildNativePixelParameterPlan(ps,active);
    Check(plan.locations[0]==4 && plan.locations[1]==1 && plan.locations[6]==4 &&
          plan.aliases[0]==4 && plan.defaults[6]==0,"native flat/smooth/passthrough linkage incorrect");
    Check(plan.defaults[2]==2 && plan.defaults[3]==3 && plan.defaults[4]==1 && plan.defaults[5]==4,
          "hardware default selector incorrect");
    auto forced=BuildNativePixelParameterPlan(ps,active,1u);
    Check((forced.flat_mask&1u)!=0 && forced.locations[0]==forced.locations[1],
          "IR force-flat ignored by linkage plan");
    // For the actual raster test, use non-custom inputs. All four hardware
    // constant patterns are consumed in the pixel shader.
    ps.input_num=6;ps.custom_interpolation_mask=0;
    plan=BuildNativePixelParameterPlan(ps,std::span(active).first(6));
    ShaderVertexInputInfo vs{};vs.metal_parameter_aliases=plan.aliases;
    Fixture v;v.program.stage=ShaderType::Vertex;
    v.program.info.outputs.push_back({.kind=IR::StageOutputKind::Position,.index=0});
    v.program.info.outputs.push_back({.kind=IR::StageOutputKind::Parameter,.index=3});
    v.program.info.outputs.push_back({.kind=IR::StageOutputKind::Parameter,.index=0});
    v.program.export_info.push_back({.kind=IR::ExportTargetKind::Position,.index=0,.en=15});
    v.program.export_info.push_back({.kind=IR::ExportTargetKind::Parameter,.index=3,.en=15});
    v.program.export_info.push_back({.kind=IR::ExportTargetKind::Parameter,.index=0,.en=15});
    const auto vid=v.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::VertexIndex)),Value(0u)});
    const auto offset=v.Emit(0,ValueOpcode::IMul32,{vid,Value(16u)});
    const auto pos=v.Emit(0,ValueOpcode::LoadBufferU32x4,
        {v.Buffer(0),Value(0u),offset,Value(0u),Value(true)},v.Memory(0));
    v.Emit(0,ValueOpcode::SetAttribute,{pos,Value(true)},0);
    v.Emit(0,ValueOpcode::SetAttribute,{pos,Value(true)},1);
    const auto wrong=v.Emit(0,ValueOpcode::CompositeConstructU32x4,
        {Value(0x42c60000u),Value(0u),Value(0u),Value(0u)});
    v.Emit(0,ValueOpcode::SetAttribute,{wrong,Value(true)},2);
    Fixture p(0);p.program.stage=ShaderType::Pixel;
    p.program.bindings.descriptors.clear();
    for(uint32_t i=0;i<6;++i)p.program.info.inputs.push_back({IR::StageInputKind::Parameter,i,4,"param"});
    p.program.info.outputs.push_back({.kind=IR::StageOutputKind::Mrt,.index=0});
    p.program.export_info.push_back({.kind=IR::ExportTargetKind::Mrt,.index=0,.en=15});
    const auto read=[&](uint32_t i,uint32_t c){return p.Emit(0,ValueOpcode::GetAttribute,{Value(i),Value(c)});};
    Value valid(true);
    for(uint32_t i=2;i<6;++i)for(uint32_t c=0;c<4;++c) {
        const auto bits=read(i,c);
        const auto expect=NativePixelDefaultBits(plan.defaults[i]-1u,c);
        valid=p.Emit(0,ValueOpcode::LogicalAnd,{valid,p.Emit(0,ValueOpcode::IEqual32,{bits,Value(expect)})});
    }
    const auto default_mov=p.Emit(0,ValueOpcode::GetInterpolationParameter,{Value(5u),Value(3u),Value(2u)});
    valid=p.Emit(0,ValueOpcode::LogicalAnd,{valid,p.Emit(0,ValueOpcode::IEqual32,{default_mov,Value(0x3f800000u)})});
    const auto color=p.Emit(0,ValueOpcode::CompositeConstructU32x4,
        {read(0,0),read(1,0),p.Emit(0,ValueOpcode::SelectU32,{valid,Value(0x3f800000u),Value(0u)}),Value(0x3f800000u)});
    p.Emit(0,ValueOpcode::SetAttribute,{color,Value(true)},0);
    auto vertex=Compile(v,nullptr,nullptr,&vs),pixel=Compile(p,&ps);
    NSError* err=nil;auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=vertex;pd.fragmentFunction=pixel;pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA32Float;
    auto pipe=[device newRenderPipelineStateWithDescriptor:pd error:&err];
    if(!pipe)std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
    Check(pipe!=nil,"native mixed-mode varying pipeline failed");
    const float vertices[3][4]={{-1,-1,0,1},{3,-1,0,1},{-1,3,0,1}};
    auto vb=[device newBufferWithBytes:vertices length:sizeof(vertices) options:MTLResourceStorageModeShared];
    auto ae=[vertex newArgumentEncoderWithBufferIndex:0];
    auto ab=[device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    [ae setArgumentBuffer:ab offset:0];[ae setBuffer:vb offset:0 atIndex:0];
    auto pe=[pixel newArgumentEncoderWithBufferIndex:0];
    auto pb=pe?[device newBufferWithLength:pe.encodedLength options:MTLResourceStorageModeShared]:nil;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:1 height:1 mipmapped:NO];
    td.usage=MTLTextureUsageRenderTarget;td.storageMode=MTLStorageModeShared;
    auto target=[device newTextureWithDescriptor:td];
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;
    pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
    auto cb=[[device newCommandQueue] commandBuffer];auto enc=[cb renderCommandEncoderWithDescriptor:pass];
    uint32_t sizes[96]{};sizes[0]=sizeof(vertices);uint32_t push[32]{};
    [enc setRenderPipelineState:pipe];[enc setVertexBuffer:ab offset:0 atIndex:0];
    [enc setVertexBytes:push length:sizeof(push) atIndex:1];[enc setVertexBytes:sizes length:sizeof(sizes) atIndex:25];
    [enc setVertexBytes:push length:16 atIndex:26];
    if(pb)[enc setFragmentBuffer:pb offset:0 atIndex:0];
    [enc setFragmentBytes:push length:sizeof(push) atIndex:1];[enc setFragmentBytes:sizes length:sizeof(sizes) atIndex:25];
    [enc useResource:vb usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    Check(cb.status==MTLCommandBufferStatusCompleted,"native varying draw failed");
    float result[4];[target getBytes:result bytesPerRow:sizeof(result) fromRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0];
    std::printf("Native linkage GPU sample %g %g %g %g\n",result[0],result[1],result[2],result[3]);
    Check(std::fabs(result[0])<0.001f && (result[1]==-1.f||result[1]==3.f) &&
          result[2]==1.f && result[3]==1.f,"mixed-mode alias or hardware default value incorrect");
    std::puts("PASS: actual native VS+PS pipeline, conflicting unused export, flat/smooth alias, four hardware defaults");
}

static void NativeFixedUserClip() {
    namespace Msl = ShaderRecompiler::Msl;
    NSError* error=nil;
    auto fs_lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nfragment float4 clip_fs(float4 p [[position]]) { return float4(1,p.z,0,1); }" options:nil error:&error];
    Check(fs_lib!=nil,"fixed clip fragment compile failed");
    auto fragment=[fs_lib newFunctionWithName:@"clip_fs"];
    auto queue=[device newCommandQueue];
    // Perspective W differs per vertex; clipping x - 0.25*w must still
    // produce the same screen-space boundary. Dividing clip distances by
    // W before rasterizer clipping gives a visibly wrong boundary.
    const float triangle[3][4]={{-1,-1,0.2f,1},{6,-2,0.4f,2},{-3,9,0.6f,3}};
    const float rectangle[3][4]={{-1,1,0.2f,1},{-1,-1,0.2f,1},{1,1,0.2f,1}};
    const uint32_t indices[6]={0,1,2,2,1,0x00ffffffu};
    const uint32_t args[4]={4,1,0,0}, original_args[4]={3,1,0,0};
    auto ib=[device newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
    auto indirect=[device newBufferWithBytes:args length:sizeof(args) options:MTLResourceStorageModeShared];
    auto original=[device newBufferWithBytes:original_args length:sizeof(original_args) options:MTLResourceStorageModeShared];
    uint32_t cases=0;
    for(bool tess : {false,true}) for(bool dispatcher : {false,true}) for(bool remap : {false,true}) for(uint8_t mask : {0u,1u,0x20u,0x21u,0x3fu}) {
        Fixture v(tess?0:1);
        v.program.stage=tess?ShaderType::TessellationEvaluation:ShaderType::Vertex;
        v.program.dispatcher_fallback=dispatcher;
        v.program.info.outputs.push_back({.kind=IR::StageOutputKind::Position,.index=0});
        v.program.export_info.push_back({.kind=IR::ExportTargetKind::Position,.index=0,.en=15});
        ShaderVertexInputInfo vi{};vi.metal_fixed_clip_mask=mask;vi.clip_space.remap_z=remap;
        const float guest_z=remap?-0.2f:0.2f;
        if(tess) {
            const auto f32=[&](uint32_t bits) { return v.Emit(0,ValueOpcode::BitCastF32U32,{Value(bits)}); };
            const auto coord=[&](uint32_t component) {
                auto raw=v.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::TessCoord)),Value(component)});
                auto value=v.Emit(0,ValueOpcode::BitCastF32U32,{raw});
                auto scaled=v.Emit(0,ValueOpcode::FPMul32,{value,f32(0x40000000u)});
                auto shifted=v.Emit(0,ValueOpcode::FPSub32,{scaled,f32(0x3f800000u)});
                return v.Emit(0,ValueOpcode::BitCastU32F32,{shifted});
            };
            auto pos=v.Emit(0,ValueOpcode::CompositeConstructU32x4,
                {coord(0),coord(1),Value(std::bit_cast<uint32_t>(guest_z)),Value(0x3f800000u)});
            v.Emit(0,ValueOpcode::SetAttribute,{pos,Value(true)},0);
            vi.logical_stage=ShaderType::TessellationEvaluation;
            vi.tess={4,4,16,16,2,2,3};
        } else {
            auto vid=v.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::VertexIndex)),Value(0u)});
            auto offset=v.Emit(0,ValueOpcode::IMul32,{vid,Value(16u)});
            auto pos=v.Emit(0,ValueOpcode::LoadBufferU32x4,
                {v.Buffer(0),Value(0u),offset,Value(0u),Value(true)},v.Memory(0));
            v.Emit(0,ValueOpcode::SetAttribute,{pos,Value(true)},0);
        }
        ShaderStageInputInfo input{};input.vertex=&vi;
        auto emitted=tess ? Msl::EmitTessellationProgram(v.program,input,{16,16,0,0,false})
                          : Msl::EmitProgram(v.program,input);
        for(const auto& reason:emitted.unsupported)std::fprintf(stderr,"%s\n",reason.c_str());
        Check(emitted.success,"fixed clip VS/TES emission failed");
        auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion3_0;
        if(@available(macOS 15.0,*)) {
            opts.mathMode=MTLMathModeSafe;
            opts.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        } else opts.fastMathEnabled=NO;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:emitted.source.c_str()] options:opts error:&error];
        if(!lib)std::fprintf(stderr,"%s\n%s\n",error.localizedDescription.UTF8String,emitted.source.c_str());
        Check(lib!=nil,"fixed clip VS/TES Metal compile failed");
        auto vertex=[lib newFunctionWithName:@"main0"];
        auto pd=[MTLRenderPipelineDescriptor new];
        pd.vertexFunction=vertex;pd.fragmentFunction=fragment;
        pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
        if(tess)Check(Libs::Graphics::Metal::ConfigureQuadPipeline(pd,vertex,3,2),"fixed clip TES pipeline configuration failed");
        auto pipeline=[device newRenderPipelineStateWithDescriptor:pd error:&error];
        if(!pipeline)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
        Check(pipeline!=nil,"fixed clip raster pipeline failed");
        auto ae=[vertex newArgumentEncoderWithBufferIndex:0];
        auto ab=ae?[device newBufferWithLength:std::max<NSUInteger>(ae.encodedLength,8) options:MTLResourceStorageModeShared]:nil;
        if(ae)[ae setArgumentBuffer:ab offset:0];
        auto dummy=[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        const uint16_t one_factors[6]={0x3c00,0x3c00,0x3c00,0x3c00,0x3c00,0x3c00};
        auto factors=[device newBufferWithBytes:one_factors length:sizeof(one_factors) options:MTLResourceStorageModeShared];
        for(uint32_t geometry=0;geometry<(tess?1u:4u);++geometry) {
            float verts[3][4];std::memcpy(verts,geometry?rectangle:triangle,sizeof(verts));
            for(auto& vtx:verts)vtx[2]=guest_z*vtx[3];
            auto vb=[device newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
            if(!tess)[ae setBuffer:vb offset:0 atIndex:0];
            // Both draws use the SAME function/pipeline and CB; setVertexBytes
            // must snapshot distinct coefficient blocks in submission order.
            auto cb=[queue commandBuffer];
            std::array<id<MTLTexture>,2> targets{};
            std::array<std::array<std::array<float,4>,6>,2> planes{};
            for(uint32_t change=0;change<2;++change) {
                auto& eq=planes[change];
                for(auto& plane:eq)plane={0,0,0,1};
                eq[0]={change?-1.f:1.f,0,0,change?0.25f:-0.25f};
                eq[1]={-1,0,0,0.85f};eq[2]={0,-1,0,0.85f};
                eq[3]={0,0,1,0.1f-guest_z};eq[4]={0,0,-1,guest_z+0.1f};
                eq[5]={0,change?-1.f:1.f,0,change?0.125f:-0.125f};
                auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:32 mipmapped:NO];
                td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
                targets[change]=[device newTextureWithDescriptor:td];
                auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture=targets[change];
                pass.colorAttachments[0].loadAction=MTLLoadActionClear;
                pass.colorAttachments[0].storeAction=MTLStoreActionStore;
                pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,0);
                auto enc=[cb renderCommandEncoderWithDescriptor:pass];
                [enc setRenderPipelineState:pipeline];[enc setCullMode:MTLCullModeNone];
                if(ab)[enc setVertexBuffer:ab offset:0 atIndex:0];
                uint32_t push[32]{},patch_count=1;
                std::array<uint32_t,Msl::TessStageMetadataWords> sizes{};
                sizes[0]=sizeof(triangle);sizes[59]=0;sizes[60]=1;sizes[61]=2;sizes[62]=0x00ffffffu;
                sizes[63]=geometry;
                for(uint32_t plane=0;plane<6;++plane)for(uint32_t component=0;component<4;++component)
                    sizes[Msl::FixedClipPlaneBase+plane*4+component]=std::bit_cast<uint32_t>(eq[plane][component]);
                [enc setVertexBytes:push length:sizeof(push) atIndex:1];
                [enc setVertexBytes:sizes.data() length:sizeof(sizes) atIndex:25];
                [enc setVertexBuffer:original offset:0 atIndex:26];
                if(tess) {
                    [enc setVertexBuffer:dummy offset:0 atIndex:4];
                    [enc setVertexBytes:&patch_count length:sizeof(patch_count) atIndex:7];
                    [enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];
                    [enc drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
                } else {
                    [enc useResource:vb usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                    if(geometry==0)[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    if(geometry==1)[enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                    if(geometry==2)[enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt32 indexBuffer:ib indexBufferOffset:0];
                    if(geometry==3)[enc drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:indirect indirectBufferOffset:0];
                }
                [enc endEncoding];
            }
            [cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)std::fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);
            Check(cb.status==MTLCommandBufferStatusCompleted,"fixed clip GPU execution failed");
            for(uint32_t change=0;change<2;++change) {
                std::array<uint8_t,32*32*4> pixels{};
                [targets[change] getBytes:pixels.data() bytesPerRow:32*4 fromRegion:MTLRegionMake2D(0,0,32,32) mipmapLevel:0];
                uint32_t wrong=0,checked=0;
                for(uint32_t y=1;y<31;++y)for(uint32_t x=1;x<31;++x) {
                    const float nx=(float(x)+0.5f)/16.f-1.f,ny=1.f-(float(y)+0.5f)/16.f;
                    bool visible=true,boundary=false;
                    for(uint32_t plane=0;plane<6;++plane)if(mask&(1u<<plane)) {
                        const auto& q=planes[change][plane];
                        const float d=q[0]*nx+q[1]*ny+q[2]*guest_z+q[3];
                        boundary|=std::fabs(d)<0.035f;
                        visible&=d>=0;
                    }
                    if(boundary)continue;
                    ++checked;
                    const auto* pixel=pixels.data()+(y*32+x)*4;
                    wrong+=visible ? pixel[0]!=255 || pixel[3]!=255 ||
                        std::abs(int(pixel[1])-int(std::round((remap?0.4f:0.2f)*255.f)))>1 : pixel[0]!=0 || pixel[3]!=0;
                }
                if(wrong)std::fprintf(stderr,"Fixed clip tess=%u dispatcher=%u mask=%02x geometry=%u change=%u wrong=%u/%u\n",tess,dispatcher,mask,geometry,change,wrong,checked);
                Check(checked>500 && wrong==0,"fixed clip pixel coverage or dynamic coefficient snapshot incorrect");
                ++cases;
            }
        }
    }
    std::printf("PASS: fixed user clip VS/RECTLIST/TES, native depth and [-W,W] remap, unequal W, sparse/six-plane masks, structured/dispatcher: %u raster cases\n",cases);
}

static void IndirectRectList() {
	Fixture f;
	f.program.stage = ShaderType::Vertex;
	f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Position,.index=0});
	f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Parameter,.index=0});
	f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Parameter,.index=1});
	f.program.export_info.push_back({.kind=IR::ExportTargetKind::Position,.index=0,.en=15});
	f.program.export_info.push_back({.kind=IR::ExportTargetKind::Parameter,.index=0,.en=15});
	f.program.export_info.push_back({.kind=IR::ExportTargetKind::Parameter,.index=1,.en=15});
	const auto vid = f.Emit(0, ValueOpcode::GetBuiltin, {Value(uint32_t(IR::StageInputKind::VertexIndex)),Value(0u)});
	const auto offset = f.Emit(0, ValueOpcode::IMul32, {vid,Value(16u)});
	const auto vertex = f.Emit(0, ValueOpcode::LoadBufferU32x4,
	    {f.Buffer(0),Value(0u),offset,Value(0u),Value(true)}, f.Memory(0));
	f.Emit(0, ValueOpcode::SetAttribute, {vertex,Value(true)}, 0);
	f.Emit(0, ValueOpcode::SetAttribute, {vertex,Value(true)}, 1);
	const auto packed = f.Emit(0, ValueOpcode::CompositeConstructU32x4,
	    {Value(5u), Value(0x10003u), Value(0x3f800000u), Value(0x80000000u)});
	f.Emit(0, ValueOpcode::SetAttribute, {packed,Value(true)}, 2);
	id<MTLFunction> function = Compile(f);
	NSError* error = nil;
	id<MTLLibrary> fragment = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nstruct In { float4 p [[position]]; float4 uv [[user(locn0)]]; float4 packed [[user(locn1), flat]]; };\nfragment float4 fs(In v [[stage_in]]) { bool good = all(as_type<uint4>(v.packed) == uint4(5u,0x10003u,0x3f800000u,0x80000000u)); return float4(v.uv.x*.5f+.5f, .5f-v.uv.y*.5f, good ? 0.0f : 1.0f, 1); }" options:nil error:&error];
	MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
	pd.vertexFunction = function; pd.fragmentFunction = [fragment newFunctionWithName:@"fs"];
	pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&error];
	Check(pipeline != nil, "indirect RECTLIST pipeline failed");
	const float vertices[][4] = {{-1,1,0,1},{-1,-1,0,1},{1,1,0,1},{0,0,0,0},{0,0,0,0},
	                            {-1,1,0,1},{-1,-1,0,1},{1,1,0,1},{1,-1,0,1}};
	id<MTLBuffer> vb = [device newBufferWithBytes:vertices length:sizeof(vertices) options:MTLResourceStorageModeShared];
	id<MTLArgumentEncoder> ae = [function newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> ab = [device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
	[ae setArgumentBuffer:ab offset:0]; [ae setBuffer:vb offset:0 atIndex:0];
	// Padding, nonzero byte offset/stride, nonzero vertex/base instance, disabled
	// draws and a non-three count. The source is written by a GPU blit before
	// conversion, so CPU-side argument reads cannot make this test pass.
	const uint32_t records[][8] = {{3,1,0,0}, {3,2,5,7}, {3,0,0,9}, {0,1,5,0}, {4,1,5,11}};
	id<MTLBuffer> upload = [device newBufferWithBytes:records length:sizeof(records) options:MTLResourceStorageModeShared];
	id<MTLBuffer> source = [device newBufferWithLength:16+sizeof(records) options:MTLResourceStorageModePrivate];
	const uint32_t synthetic_first[] = {3,1,2,0x00ffffff,1,2};
	id<MTLBuffer> indices = [device newBufferWithBytes:synthetic_first length:sizeof(synthetic_first) options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit copyFromBuffer:upload sourceOffset:0 toBuffer:source destinationOffset:16 size:sizeof(records)]; [blit endEncoding];
	Libs::Graphics::Metal::MetalRectListIndirect converter;
	Check(converter.Encode(cb, source, source.length-4, 1, 16) == nil, "RECTLIST source bounds accepted");
	id<MTLBuffer> converted = converter.Encode(cb, source, 16, 5, 32);
	Check(converted != nil, "RECTLIST GPU conversion failed");
	id<MTLBuffer> readback = [device newBufferWithLength:5*32 options:MTLResourceStorageModeShared];
	blit = [cb blitCommandEncoder];
	[blit copyFromBuffer:converted sourceOffset:0 toBuffer:readback destinationOffset:0 size:5*32]; [blit endEncoding];
	std::array<id<MTLTexture>, 9> targets;
	for (unsigned test=0; test<targets.size(); ++test) {
		auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:32 height:32 mipmapped:NO];
		td.storageMode = MTLStorageModeShared; td.usage = MTLTextureUsageRenderTarget;
		targets[test] = [device newTextureWithDescriptor:td];
		auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = targets[test]; pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].clearColor = MTLClearColorMake(0,0,0,0);
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass];
		[re setRenderPipelineState:pipeline]; [re setVertexBuffer:ab offset:0 atIndex:0];
		uint32_t sizes[64] {}; sizes[0] = test<=1 || test>=6 ? 48 : test==5 ? sizeof(vertices) : 128;
		sizes[59]=0; sizes[60]=1; sizes[61]=2; sizes[62]=0x00ffffff;
		sizes[63] = test==7 ? 2 : test==8 ? 1 : 3; uint32_t push[32] {};
		[re setVertexBytes:push length:sizeof(push) atIndex:1]; [re setVertexBytes:sizes length:sizeof(sizes) atIndex:25];
		[re setVertexBuffer:converted offset:test && test<6 ? (test-1)*32+16 : 16 atIndex:26];
		[re useResource:vb usage:MTLResourceUsageRead];
		// The first Xcode replay caught Triangle still being selected despite
		// converted count=4. Keep that actual integration failure as a control.
		// Put the synthetic corner first in a separate triangle so flat output
		// observes that vertex's bits, rather than one of the original corners.
		if (test>=6) [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt32 indexBuffer:indices indexBufferOffset:test==7 ? 12 : 0];
		else [re drawPrimitives:test ? MTLPrimitiveTypeTriangleStrip : MTLPrimitiveTypeTriangle
		    indirectBuffer:converted indirectBufferOffset:test ? (test-1)*32 : 0];
		[re endEncoding];
	}
	[cb commit]; [cb waitUntilCompleted];
	Check(cb.status == MTLCommandBufferStatusCompleted, "indirect RECTLIST GPU execution failed");
	const auto* args = static_cast<const uint32_t*>(readback.contents);
	for (unsigned i=0;i<5;++i) for (unsigned w=0;w<4;++w) {
		Check(args[i*8+4+w] == records[i][w], "original RECTLIST arguments changed");
		Check(args[i*8+w] == (w==0 && records[i][0]==3 ? 4u : records[i][w]), "RECTLIST instance/base/count conversion incorrect");
	}
	for (unsigned test=0;test<targets.size();++test) {
		std::array<float,32*32*4> pixels {};
		[targets[test] getBytes:pixels.data() bytesPerRow:32*16 fromRegion:MTLRegionMake2D(0,0,32,32) mipmapLevel:0];
		if (test>=6) {
			unsigned covered=0, wrong=0;
			for (unsigned p=0;p<32*32;++p) if (pixels[p*4+3]!=0) { ++covered; wrong += pixels[p*4+2]!=0; }
			std::printf("RECTLIST packed payload mode %u: %u covered pixels, %u wrong (subnormal/signed-zero bits)\n", test==7 ? 2 : test==8 ? 1 : 3, covered, wrong);
			Check(covered>0 && wrong==0, "RECTLIST synthetic vertex corrupted packed constant attributes");
			continue;
		}
		unsigned wrong=0;
		for (unsigned y=0;y<32;++y) for (unsigned x=0;x<32;++x) {
			const auto* p=&pixels[(y*32+x)*4]; const bool empty=test==3 || test==4;
			wrong += empty ? p[0]!=0 || p[1]!=0 || p[2]!=0 || p[3]!=0 :
			    std::abs(p[0]-(x+.5f)/32)>1e-5 || std::abs(p[1]-(y+.5f)/32)>1e-5 || p[2]!=0 || p[3]!=1;
		}
		std::printf("Indirect RECTLIST case %u: %u/1024 wrong pixels%s\n", test, wrong, test ? "" : " (Triangle topology control)");
		Check(test ? wrong==0 : wrong>0, "indirect RECTLIST coverage/UV regression");
	}
}

// IMAGE_GET_LOD returns clamped and unclamped floating point LOD bits.
static void PixelImageQueryLod() {
    NSError* error = nil;
    NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "struct Out { float4 pos [[position]]; float4 uv [[user(locn0)]]; };\n"
        "vertex Out vs(uint i [[vertex_id]]) { const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)}; Out o; o.pos=float4(p[i],0,1); o.uv=float4(p[i]*0.5f+0.5f,0,0); return o; }";
    id<MTLLibrary> vertex = [device newLibraryWithSource:src options:nil error:&error];
    Check(vertex != nil, "LOD test vertex compile failed");
    using Dim = ShaderRecompiler::Decoder::ImageDimension;
    for (auto dim : {Dim::Dim2D, Dim::Dim2DArray, Dim::Dim3D}) {
        Fixture f(0);
        f.program.stage = ShaderType::Pixel;
        f.program.info.inputs.push_back({.kind=IR::StageInputKind::Parameter,.location=0,.component_count=4});
        f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Mrt,.index=0});
        f.program.export_info.push_back({.kind=IR::ExportTargetKind::Mrt,.index=0,.en=15});
        IR::ImageResource image {};
        image.resource_class = IR::ImageResourceClass::Sampled;
        image.numeric_class = Prospero::TextureNumericClass::Float;
        image.dimension = dim;
        image.mip_mode = IR::ImageMipMode::Dynamic;
        image.mip_count = 7;
        image.read = true;
        f.program.info.images.push_back(image);
        f.program.info.samplers.emplace_back();
        f.program.bindings.descriptors.push_back({*IR::DescriptorBindingForImage(image), {0}});
        f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::Samplers, {0}});
        const auto handle=f.Emit(0,ValueOpcode::GetImageResource,{Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
        const auto sh=f.Emit(0,ValueOpcode::GetSamplerResource,{Value(0u),Value(0u),Value(0u),Value(0u)});
        const auto u=f.Emit(0,ValueOpcode::GetAttribute,{Value(0u),Value(0u)});
        const auto v=f.Emit(0,ValueOpcode::GetAttribute,{Value(0u),Value(1u)});
        const auto coords=f.Emit(0,ValueOpcode::MakeImageAddress,{u,v,Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u),Value(0u)});
        IR::MemoryInfo mem {};
        mem.kind=IR::ResourceKind::Image; mem.image_dimension=dim;
        mem.image_address_components=dim==Dim::Dim3D ? 3u : 2u; mem.dmask=3;
        f.program.memory_info.push_back(mem);
        const auto lod=f.Emit(0,ValueOpcode::ImageQueryLod,{handle,sh,coords});
        f.Emit(0,ValueOpcode::SetAttribute,{lod,Value(true)});
        ShaderPixelInputInfo pixel {}; pixel.input_num=1; pixel.target_integer[0]=1;
        id<MTLFunction> fragment=Compile(f,&pixel);
        MTLRenderPipelineDescriptor* pd=[MTLRenderPipelineDescriptor new];
        pd.vertexFunction=[vertex newFunctionWithName:@"vs"]; pd.fragmentFunction=fragment;
        pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA32Uint;
        id<MTLRenderPipelineState> pipeline=[device newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!pipeline) std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
        Check(pipeline!=nil,"LOD test pipeline failed");
        MTLTextureDescriptor* tex=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:YES];
        tex.textureType=dim==Dim::Dim2DArray ? MTLTextureType2DArray : dim==Dim::Dim3D ? MTLTextureType3D : MTLTextureType2D;
        tex.arrayLength=dim==Dim::Dim2DArray ? 2 : 1; tex.depth=dim==Dim::Dim3D ? 64 : 1;
        tex.storageMode=MTLStorageModeShared; tex.usage=MTLTextureUsageShaderRead;
        id<MTLTexture> texture=[device newTextureWithDescriptor:tex]; Check(texture!=nil,"LOD texture allocation failed");
        MTLSamplerDescriptor* sd=[MTLSamplerDescriptor new]; sd.supportArgumentBuffers=YES;
        sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterLinear; sd.mipFilter=MTLSamplerMipFilterLinear;
        sd.lodMinClamp=0.0f; sd.lodMaxClamp=1.0f;
        id<MTLSamplerState> sampler=[device newSamplerStateWithDescriptor:sd];
        id<MTLArgumentEncoder> args=[fragment newArgumentEncoderWithBufferIndex:0];
        id<MTLBuffer> ab=[device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
        [args setArgumentBuffer:ab offset:0]; [args setTexture:texture atIndex:64]; [args setSamplerState:sampler atIndex:128];
        MTLTextureDescriptor* rt=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint width:8 height:8 mipmapped:NO];
        rt.storageMode=MTLStorageModeShared; rt.usage=MTLTextureUsageRenderTarget;
        id<MTLTexture> target=[device newTextureWithDescriptor:rt];
        MTLRenderPassDescriptor* pass=[MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture=target; pass.colorAttachments[0].loadAction=MTLLoadActionClear; pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        id<MTLCommandBuffer> cb=[[device newCommandQueue] commandBuffer];
        id<MTLRenderCommandEncoder> enc=[cb renderCommandEncoderWithDescriptor:pass];
        [enc setRenderPipelineState:pipeline]; [enc setFragmentBuffer:ab offset:0 atIndex:0];
        const uint32_t push[32] {}, sizes[ShaderRecompiler::Msl::StageMetadataWords] {};
        [enc setFragmentBytes:push length:sizeof(push) atIndex:1]; [enc setFragmentBytes:sizes length:sizeof(sizes) atIndex:25];
        [enc useResource:texture usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted,"LOD GPU execution failed");
        uint32_t words[4] {}; [target getBytes:words bytesPerRow:16 fromRegion:MTLRegionMake2D(4,4,1,1) mipmapLevel:0];
        const float clamped=std::bit_cast<float>(words[0]), unclamped=std::bit_cast<float>(words[1]);
        std::printf("ImageQueryLod dim=%u clamped=%g unclamped=%g\n", (unsigned)dim, clamped, unclamped);
        Check(std::abs(clamped-1.0f)<0.1f && std::abs(unclamped-3.0f)<0.1f && words[2]==0 && words[3]==0,
              "LOD clamp, derivative or result ordering incorrect");
    }
}

static void NativeEarlyZ() {
    namespace Msl=ShaderRecompiler::Msl;
    NSError* error=nil;
    auto vlib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; vertex float4 vs(uint i [[vertex_id]],constant float& z [[buffer(0)]]) { const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[i],z,1); }" options:nil error:&error];
    Check(vlib!=nil,"early-Z vertex compile failed");
    auto queue=[device newCommandQueue];
    std::array<uint8_t,16*16*4> expected{};
    for(unsigned mode:{0u,1u,2u}) {
        const bool early=mode!=0;
        if(early)setenv("KYTY_MSL_EARLY_Z","all",1);else unsetenv("KYTY_MSL_EARLY_Z");
        if(mode==2)setenv("KYTY_MSL_EARLY_Z_PURE_IR","1",1);else unsetenv("KYTY_MSL_EARLY_Z_PURE_IR");
        Fixture f(0);f.program.stage=ShaderType::Pixel;
        f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Mrt,.index=0});
        f.program.export_info.push_back({.kind=IR::ExportTargetKind::Mrt,.index=0,.en=15,.vm=true});
        auto color=f.Emit(0,ValueOpcode::CompositeConstructU32x4,{Value(0x3f800000u),Value(0u),Value(0u),Value(0x3f800000u)});
        f.Emit(0,ValueOpcode::SetAttribute,{color,Value(true)},0);
        if(mode==2){
            // These translation-only anchors emit no Metal operation.
            f.Emit(0,ValueOpcode::Reference,{Value(true)});
            f.Emit(0,ValueOpcode::ReferenceU32,{Value(7u)});
        }
        ShaderPixelInputInfo ps{};ps.ps_early_z=true;Msl::EmitResult emitted;
        if(mode==2){
            ShaderStageInputInfo i{};i.pixel=&ps;
            unsetenv("KYTY_MSL_EARLY_Z_PURE_IR");
            auto original=Msl::EmitProgram(f.program,i);
            Check(original.source.find("[[early_fragment_tests]]")==std::string::npos,"legacy reference gate not isolated");
            setenv("KYTY_MSL_EARLY_Z_PURE_IR","1",1);
        }
        auto fn=Compile(f,&ps,nullptr,nullptr,&emitted);
        Check((emitted.source.find("[[early_fragment_tests]]")!=std::string::npos)==early,"early-Z eligibility mismatch");
        Check((emitted.source.find("discard_fragment()")!=std::string::npos)!=early,"VM discard proof mismatch");
        if(early) {
            auto check_reject=[&](ShaderPixelInputInfo state){ShaderStageInputInfo i{};i.pixel=&state;auto r=Msl::EmitProgram(f.program,i);Check(r.source.find("[[early_fragment_tests]]")==std::string::npos,"unsafe early-Z selected");};
            auto bad=ps;bad.ps_pixel_kill_enable=true;check_reject(bad);bad=ps;bad.ps_depth_export_enable=true;check_reject(bad);bad=ps;bad.ps_sample_mask_export_enable=true;check_reject(bad);bad=ps;bad.ps_execute_on_noop=true;check_reject(bad);bad=ps;bad.ps_sample_shading=true;check_reject(bad);bad=ps;bad.ps_early_z=false;check_reject(bad);
        }
        auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[vlib newFunctionWithName:@"vs"];pd.fragmentFunction=fn;pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;pd.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
        auto pipeline=[device newRenderPipelineStateWithDescriptor:pd error:&error];if(!pipeline)std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);Check(pipeline!=nil,"early-Z pipeline failed");
        auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto target=[device newTextureWithDescriptor:td];
        auto dd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:16 height:16 mipmapped:NO];dd.storageMode=MTLStorageModePrivate;dd.usage=MTLTextureUsageRenderTarget;auto depth=[device newTextureWithDescriptor:dd];
        auto ds=[MTLDepthStencilDescriptor new];ds.depthCompareFunction=MTLCompareFunctionLess;ds.depthWriteEnabled=YES;auto state=[device newDepthStencilStateWithDescriptor:ds];
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;pass.depthAttachment.texture=depth;pass.depthAttachment.clearDepth=1;pass.depthAttachment.loadAction=MTLLoadActionClear;pass.depthAttachment.storeAction=MTLStoreActionStore;
        auto depth_read=[device newBufferWithLength:16*256 options:MTLResourceStorageModeShared];
        auto ae=[fn newArgumentEncoderWithBufferIndex:0];auto ab=[device newBufferWithLength:std::max<NSUInteger>(ae.encodedLength,8) options:MTLResourceStorageModeShared];[ae setArgumentBuffer:ab offset:0];
        uint32_t push[32]{};std::array<uint32_t,Msl::StageMetadataWords> sizes{};
        auto cb=[queue commandBuffer];auto enc=[cb renderCommandEncoderWithDescriptor:pass];[enc setRenderPipelineState:pipeline];[enc setDepthStencilState:state];[enc setFragmentBuffer:ab offset:0 atIndex:0];[enc setFragmentBytes:push length:sizeof(push) atIndex:1];[enc setFragmentBytes:sizes.data() length:sizeof(sizes) atIndex:25];
        for(float z:{0.25f,0.75f}){[enc setVertexBytes:&z length:4 atIndex:0];[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];}
        [enc endEncoding];auto blit=[cb blitCommandEncoder];[blit copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(16,16,1) toBuffer:depth_read destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:16*256];[blit endEncoding];[cb commit];[cb waitUntilCompleted];Check(cb.status==MTLCommandBufferStatusCompleted,"early-Z draw failed");
        for(unsigned y=0;y<16;++y)for(unsigned x=0;x<16;++x)Check(reinterpret_cast<const float*>(static_cast<const uint8_t*>(depth_read.contents)+y*256)[x]==0.25f,"early-Z depth mismatch");
        std::array<uint8_t,16*16*4> actual{};[target getBytes:actual.data() bytesPerRow:64 fromRegion:MTLRegionMake2D(0,0,16,16) mipmapLevel:0];
        if(!early)expected=actual;else Check(actual==expected,"early-Z color mismatch");
        for(size_t i=0;i<actual.size();i+=4)Check(actual[i]==255 && actual[i+1]==0 && actual[i+2]==0 && actual[i+3]==255,"early-Z test output incorrect");
    }
    unsetenv("KYTY_MSL_EARLY_Z");
    unsetenv("KYTY_MSL_EARLY_Z_PURE_IR");
    std::puts("PASS: guest-authorized early fragment tests, exact 256 pixels with reference anchors, six unsafe states rejected");
}

static void PixelInterpolation() {
	NSError* error = nil;
	NSString* source = @"#include <metal_stdlib>\nusing namespace metal;\n"
	    "struct Out { float4 pos [[position]]; float4 param0 [[user(locn0)]]; };\n"
	    "vertex Out vs(uint id [[vertex_id]], constant uint* values [[buffer(2)]]) {\n"
	    " const float2 p[3] = {float2(-1,-1),float2(3,-1),float2(-1,3)};\n"
	    " const float w = id == 1 ? 2.0f : 1.0f;\n"
	    " Out o; o.pos = float4(p[id]*w,0,w); o.param0 = as_type<float4>(uint4(values[id])); return o; }";
	id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
	Check(library != nil, "interpolation test vertex shader failed");
	id<MTLCommandQueue> queue = [device newCommandQueue];
	unsigned failures = 0;
	for (unsigned mode = 0; mode < 6; ++mode) {
		Fixture f(0);
		f.program.stage = ShaderType::Pixel;
		f.program.info.inputs.push_back({.kind=IR::StageInputKind::Parameter,.location=0,
		                                .component_count=4,.force_flat=mode == 2 || mode == 4});
		f.program.info.outputs.push_back({.kind=IR::StageOutputKind::Mrt,.index=0});
		f.program.export_info.push_back({.kind=IR::ExportTargetKind::Mrt,.index=0,.en=15});
		const auto value = f.Emit(0, ValueOpcode::GetAttribute, {Value(0u),Value(0u)});
		const auto rgba = f.Emit(0, ValueOpcode::CompositeConstructU32x4,
		    {value,Value(0x1234u),Value(0u),Value(1u)});
		f.Emit(0, ValueOpcode::SetAttribute, {rgba,Value(true)});
		ShaderPixelInputInfo pixel {};
		pixel.input_num = 1;
		pixel.target_integer[0] = 1;
		pixel.ps_no_perspective = mode == 1;
		if (mode == 3 || mode == 5) pixel.interpolator_settings[0] = 0x400;
		id<MTLFunction> fragment = Compile(f, &pixel);
		MTLRenderPipelineDescriptor* descriptor = [MTLRenderPipelineDescriptor new];
		descriptor.vertexFunction = [library newFunctionWithName:@"vs"];
		descriptor.fragmentFunction = fragment;
		descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
		id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
		if (!pipeline) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
		Check(pipeline != nil, "interpolation render pipeline failed");
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint width:8 height:8 mipmapped:NO];
		td.storageMode = MTLStorageModeShared;
		td.usage = MTLTextureUsageRenderTarget;
		id<MTLTexture> target = [device newTextureWithDescriptor:td];
		MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = target;
		pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		const uint32_t normal[] = {std::bit_cast<uint32_t>(1.0f),std::bit_cast<uint32_t>(5.0f),std::bit_cast<uint32_t>(1.0f)};
		const uint32_t packed[] = {0x00010003u,0x00020005u,0x00030009u};
		id<MTLCommandBuffer> command = [queue commandBuffer];
		id<MTLRenderCommandEncoder> encoder = [command renderCommandEncoderWithDescriptor:pass];
		[encoder setRenderPipelineState:pipeline];
		[encoder setVertexBytes:mode >= 4 ? packed : normal length:sizeof(normal) atIndex:2];
		[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[encoder endEncoding]; [command commit]; [command waitUntilCompleted];
		Check(command.status == MTLCommandBufferStatusCompleted, "interpolation GPU execution failed");
		uint32_t output[8 * 8 * 4] {};
		[target getBytes:output bytesPerRow:8 * 16 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
		const uint32_t actual = output[(4 * 8 + 4) * 4];
		bool ok = output[(4 * 8 + 4) * 4 + 1] == 0x1234u;
		if (mode >= 4) ok &= actual == packed[0];
		else if (mode >= 2) ok &= actual == normal[0];
		else {
			// Only vertex1 has a different W/value, so the expected result is independent of Y orientation.
			const float b = 4.5f / 16.0f;
			const float expected = mode == 1 ? 1.0f + 4.0f * b : (1.0f + 1.5f * b) / (1.0f - 0.5f * b);
			ok &= std::abs(std::bit_cast<float>(actual) - expected) < 0.00001f;
		}
		if (!ok) { ++failures; std::fprintf(stderr, "Interpolation mode%u returned 0x%08x (%g)\n", mode, actual, std::bit_cast<float>(actual)); }
	}
	std::printf("Pixel interpolation: 6 GPU cases, %u failures (perspective, linear, forced/SPI flat, packed flags)\n", failures);
	Check(failures == 0, "pixel interpolation changed flat values or ignored no-perspective mode");
}

static void LocalAppendConsume() {
    // A native wave32, with inactive lane0 in the partial-mask case.
    for (uint32_t mode = 0; mode < 3; ++mode) for (uint32_t initial : {100u, 0xfffffff0u}) {
        Fixture f;
        f.lds_dwords = 4;
        const auto handle = f.Buffer(0); const auto output_memory = f.Memory(0);
        const auto tid = f.Emit(0, ValueOpcode::GetBuiltin, {Value(uint32_t(IR::StageInputKind::LocalInvocationIndex)), Value(0u)});
        const auto first = f.Emit(0, ValueOpcode::IEqual32, {tid, Value(0u)});
        const uint64_t init_memory = f.program.memory_info.size();
        f.program.memory_info.push_back({.kind = IR::ResourceKind::Lds});
        f.Emit(0, ValueOpcode::WriteSharedU32, {Value(4u), Value(initial), first}, init_memory);
        f.Emit(0, ValueOpcode::Barrier, {});
        Value active(mode == 0);
        if (mode == 1) {
            const auto residue = f.Emit(0, ValueOpcode::BitwiseAnd32, {tid, Value(3u)});
            active = f.Emit(0, ValueOpcode::IEqual32, {residue, Value(1u)});
        }
        const uint64_t counter_memory = f.program.memory_info.size();
        f.program.memory_info.push_back({.kind = IR::ResourceKind::Lds, .offset = 4});
        const auto old = f.Emit(0, ValueOpcode::DataAppend, {Value(0u), active}, counter_memory);
        const auto byte = f.Emit(0, ValueOpcode::IMul32, {tid, Value(4u)});
        f.Emit(0, ValueOpcode::StoreBufferU32, {handle, Value(0u), byte, Value(0u), old, active}, output_memory);
        f.Emit(0, ValueOpcode::Barrier, {});
        const auto consumed = f.Emit(0, ValueOpcode::DataConsume, {Value(0u), active}, counter_memory);
        const auto consume_byte = f.Emit(0, ValueOpcode::IAdd32, {byte, Value(128u)});
        f.Emit(0, ValueOpcode::StoreBufferU32, {handle, Value(0u), consume_byte, Value(0u), consumed, active}, output_memory);
        f.Emit(0, ValueOpcode::Barrier, {});
        const auto counter = f.Emit(0, ValueOpcode::LoadSharedU32, {Value(4u), first}, init_memory);
        f.Emit(0, ValueOpcode::StoreBufferU32, {handle, Value(0u), Value(256u), Value(0u), counter, first}, output_memory);
        id<MTLFunction> function = Compile(f);
        NSError* error = nil;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        Check(pipeline != nil, "LDS append pipeline failed");
        id<MTLBuffer> result = [device newBufferWithLength:260 options:MTLResourceStorageModeShared];
        std::memset(result.contents, 0xcd, 260);
        id<MTLArgumentEncoder> args = [function newArgumentEncoderWithBufferIndex:0];
        id<MTLBuffer> argbuf = [device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
        [args setArgumentBuffer:argbuf offset:0]; [args setBuffer:result offset:0 atIndex:0];
        uint32_t sizes[64] {}; sizes[0] = 260; uint32_t push[32] {};
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline]; [encoder setBuffer:argbuf offset:0 atIndex:0];
        [encoder setBytes:push length:sizeof(push) atIndex:1]; [encoder setBytes:sizes length:sizeof(sizes) atIndex:25];
        [encoder useResource:result usage:MTLResourceUsageWrite];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
        Check(command.status == MTLCommandBufferStatusCompleted, "LDS append dispatch failed");
        const auto* values = static_cast<const uint32_t*>(result.contents);
        const uint32_t count = mode == 0 ? 32 : mode == 1 ? 8 : 0;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const bool enabled = mode == 0 || (mode == 1 && (lane & 3) == 1);
            Check(values[lane] == (enabled ? initial : 0xcdcdcdcdu), "LDS append old value/mask incorrect");
            Check(values[32+lane] == (enabled ? initial+count : 0xcdcdcdcdu), "LDS consume old value/mask incorrect");
        }
        Check(values[64] == initial, "LDS append/consume changed counter incorrectly");
    }
    std::puts("LDS append/consume: 6 GPU cases passed (full/partial/empty masks and wraparound)");
}

static void TrigCycles() {
	struct Case { float turns, sine, cosine; };
	const Case cases[] = {
	    {0.25f, 1.0f, 0.0f}, {-0.25f, -1.0f, 0.0f}, {12.5f, 0.0f, -1.0f},
	    {-0.0f, -0.0f, 1.0f}, {-0x1.fffffep127f, 0.0f, 1.0f},
	};
	for (const auto& c: cases) {
		Fixture f;
		auto handle = f.Buffer(0);
		auto mem = f.Memory(0);
		auto reg = f.Emit(0, ValueOpcode::GetUserData, {Value(IR::ScalarReg(0))});
		auto turns = f.Emit(0, ValueOpcode::BitCastF32U32, {reg});
		IR::PushData push {};
		push.dwords[0] = std::bit_cast<uint32_t>(c.turns);
		auto sine = f.Emit(0, ValueOpcode::FPSin, {turns});
		auto cosine = f.Emit(0, ValueOpcode::FPCos, {turns});
		f.Store(0, handle, 0, f.Emit(0, ValueOpcode::BitCastU32F32, {sine}), mem);
		f.Store(0, handle, 4, f.Emit(0, ValueOpcode::BitCastU32F32, {cosine}), mem);
		const auto bytes = Run(f, 32, {}, push);
		std::array<float, 2> actual;
		std::memcpy(actual.data(), bytes.data(), sizeof(actual));
		Check(std::abs(actual[0] - c.sine) < 1e-6f && std::abs(actual[1] - c.cosine) < 1e-6f,
		      "V_SIN_F32 and V_COS_F32 take angles in turns");
		if (c.turns == 0.0f || std::abs(c.turns) >= 0x1p23f)
			Check(std::signbit(actual[0]) == std::signbit(c.sine), "incorrect sign of zero in V_SIN_F32");
	}
}

static void OrderedUnorderedFloatCompare() {
    // Dynamic operands, exact production safe math. IEEE ordered predicates
    // are false for either NaN; unordered predicates are true for either NaN.
    const uint32_t bits[] = {0x00000000u,0x80000000u,0x3f800000u,0xbf800000u,
                             0x7f800000u,0xff800000u,0x7fc12345u,0x7f800001u};
    Fixture f(2);
    const auto h=f.Buffer(0);const auto read=f.Memory(0),write=f.Memory(1);
    const auto tid=f.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::LocalInvocationIndex)),Value(0u)});
    const auto offset=f.Emit(0,ValueOpcode::IMul32,{tid,Value(8u)});
    const auto input=[&](uint32_t word) {
        auto addr=f.Emit(0,ValueOpcode::IAdd32,{offset,Value(word*4)});
        auto v=f.Emit(0,ValueOpcode::LoadBufferU32,{h,Value(0u),addr,Value(0u),Value(true)},read);
        return f.Emit(0,ValueOpcode::BitCastF32U32,{v});
    };
    const auto a=input(0),b=input(1);
    const ValueOpcode ops[]={ValueOpcode::FPOrdNotEqual32,ValueOpcode::FPUnordEqual32,
        ValueOpcode::FPOrdEqual32,ValueOpcode::FPUnordNotEqual32};
    for(uint32_t i=0;i<4;++i) {
        auto v=f.Emit(0,ops[i],{a,b});
        auto addr=f.Emit(0,ValueOpcode::IAdd32,{f.Emit(0,ValueOpcode::IMul32,{tid,Value(16u)}),Value(i*4)});
        f.Emit(0,ValueOpcode::StoreBufferU32,{h,Value(0u),addr,Value(0u),
            f.Emit(0,ValueOpcode::SelectU32,{v,Value(1u),Value(0u)}),Value(true)},write);
    }
    // Two independent wave32 dispatches cover all 64 ordered pairs.
    ShaderComputeInputInfo ci{};ci.wave_size=32;ci.threads_num[0]=32;ci.threads_num[1]=ci.threads_num[2]=1;
    auto fn=Compile(f,nullptr,&ci,nullptr,nullptr,true);NSError* error=nil;
    auto p=[device newComputePipelineStateWithFunction:fn error:&error];Check(p!=nil,"comparison pipeline failed");
    auto in=[device newBufferWithLength:32*8 options:MTLResourceStorageModeShared];
    auto out=[device newBufferWithLength:32*16 options:MTLResourceStorageModeShared];
    auto args=[fn newArgumentEncoderWithBufferIndex:0];
    auto ab=[device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
    [args setArgumentBuffer:ab offset:0];[args setBuffer:in offset:0 atIndex:0];[args setBuffer:out offset:0 atIndex:1];
    auto q=[device newCommandQueue];uint32_t sizes[64]={32*8,32*16};IR::PushData push{};
    uint32_t mismatches=0;
    for(uint32_t pass=0;pass<2;++pass) {
        auto* words=static_cast<uint32_t*>(in.contents);
        for(uint32_t i=0;i<32;++i){uint32_t k=pass*32+i;words[2*i]=bits[k/8];words[2*i+1]=bits[k%8];}
        std::memset(out.contents,0xcd,out.length);
        auto cb=[q commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:p];[enc setBuffer:ab offset:0 atIndex:0];[enc setBytes:&push length:sizeof(push) atIndex:1];
        [enc setBytes:sizes length:sizeof(sizes) atIndex:25];[enc useResource:in usage:MTLResourceUsageRead];[enc useResource:out usage:MTLResourceUsageWrite];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[enc endEncoding];[cb commit];[cb waitUntilCompleted];
        Check(cb.status==MTLCommandBufferStatusCompleted,"comparison GPU dispatch failed");
        auto* actual=static_cast<const uint32_t*>(out.contents);
        for(uint32_t i=0;i<32;++i){
            float a=std::bit_cast<float>(words[2*i]),b=std::bit_cast<float>(words[2*i+1]);
            bool unordered=std::isnan(a)||std::isnan(b);
            const uint32_t expected[]={uint32_t(!unordered&&a!=b),uint32_t(unordered||a==b),uint32_t(!unordered&&a==b),uint32_t(unordered||a!=b)};
            for(uint32_t j=0;j<4;++j)if(actual[4*i+j]!=expected[j])++mismatches;
        }
    }
    std::printf("Ordered/unordered float comparisons: %u mismatches of 256 GPU predicates\n",mismatches);
    Check(mismatches==0,"RDNA ordered/unordered compare semantics mismatch");
}

static void FloatClasses() {
    // sNaN, qNaN, -inf, -normal, -subnormal, -zero, +zero, +subnormal, +normal, +inf.
    const uint32_t bits[] = {0x7f800001u, 0xffc12345u, 0xff800000u, 0xbf800000u, 0x80000001u,
                             0x80000000u, 0u, 1u, 0x3f800000u, 0x7f800000u};
    for (uint32_t category = 0; category < 10; ++category) {
        Fixture f;
        const auto handle = f.Buffer(0); const auto memory = f.Memory(0);
        const auto value = f.Emit(0, ValueOpcode::BitCastF32U32, {Value(bits[category])});
        for (uint32_t i = 0; i < 5; ++i) {
            const uint32_t masks[] = {1u << category, 0x3ffu ^ (1u << category), 0u, 0x3ffu, 0xfffffc00u};
            const auto result = f.Emit(0, ValueOpcode::FPCmpClass32, {value, Value(masks[i])});
            f.Store(0, handle, i * 4, f.Emit(0, ValueOpcode::SelectU32, {result, Value(1u), Value(0u)}), memory);
        }
        const auto output = Run(f);
        const uint32_t expected[] = {1,0,0,1,0};
        Check(std::memcmp(output.data(), expected, sizeof(expected)) == 0, "float class mask incorrect");
    }
}

// v_cvt_pkrtz_f16_f32 rounds toward zero: finite overflow saturates to 65504 (half() would give inf), mantissas truncate.
static void PackFloat2x16Rtz() {
	const uint32_t inputs[8] = {0x49742400u /* 1e6 */, 0xc9742400u /* -1e6 */, 0x7f800000u /* inf */, 0x7fc00000u /* qNaN */,
	                            0x3f8fffffu /* 1.1249999 */, 0x35800000u /* 2^-20 */, 0x477fe000u /* 65504 */, 0x477ff000u /* 65520 */};
	const uint16_t expected[8] = {0x7bffu, 0xfbffu, 0x7c00u, 0x7e00u, 0x3c7fu, 0x0010u, 0x7bffu, 0x7bffu};
	Fixture f;
	const auto handle = f.Buffer(0);
	const auto memory = f.Memory(0);
	for (uint32_t i = 0; i < 4; ++i) {
		const auto lo = f.Emit(0, ValueOpcode::BitCastF32U32, {Value(inputs[i * 2])});
		const auto hi = f.Emit(0, ValueOpcode::BitCastF32U32, {Value(inputs[i * 2 + 1])});
		f.Store(0, handle, i * 4, f.Emit(0, ValueOpcode::PackFloat2x16Rtz, {lo, hi}), memory);
	}
	const auto output = Run(f);
	Check(std::memcmp(output.data(), expected, sizeof(expected)) == 0, "v_cvt_pkrtz_f16_f32 rounding/overflow incorrect");
	std::puts("PackFloat2x16Rtz: 8 GPU values passed (overflow saturates, inf/NaN kept, truncation, subnormal)");
}

// Exercise the optimized normal-half path and the exceptional fallback on
// exact bit patterns, including exponent boundaries.
static void PackFloat2x16RtzBoundaries() {
    const uint32_t inputs[] = {0u, 0x80000000u, 0x32ffffffu, 0x33000000u,
        0x337fffffu, 0x33800000u, 0x387fffffu, 0x38800000u,
        0x38800001u, 0x3f8fffffu, 0x477fdfffu, 0x477fe000u,
        0x477fffffu, 0x7f7fffffu, 0x7f800000u, 0x7f800001u,
        0x7fc12345u, 0xff812345u, 0xb8800000u, 0xc77fe001u};
    auto reference = [](uint32_t b) -> uint32_t {
        const uint32_t s=(b>>16)&0x8000u, e=(b>>23)&255u, m=b&0x7fffffu;
        if (e==255u) return s|0x7c00u|(m ? 0x0200u|(m>>13) : 0u);
        if (e>=143u) return s|0x7bffu;
        if (e>112u) return s|((e-112u)<<10)|(m>>13);
        if (e<103u) return s;
        return s|((m|0x00800000u)>>(126u-e));
    };
    for (size_t start=0; start<std::size(inputs); start+=4) {
        Fixture f;
        const auto h=f.Buffer(0); const auto mem=f.Memory(0);
        for (unsigned j=0;j<4;++j) {
            const auto lo=f.Emit(0,ValueOpcode::BitCastF32U32,{Value(inputs[start+j])});
            const auto hi=f.Emit(0,ValueOpcode::BitCastF32U32,{Value(inputs[start+j]^0x80000000u)});
            f.Store(0,h,j*4,f.Emit(0,ValueOpcode::PackFloat2x16Rtz,{lo,hi}),mem);
        }
        auto output=Run(f);
        for(unsigned j=0;j<4;++j) {
            uint32_t got; std::memcpy(&got,output.data()+j*4,4);
            const uint32_t expected=reference(inputs[start+j])|(reference(inputs[start+j]^0x80000000u)<<16);
            Check(got==expected,"optimized half RTZ boundary mismatch");
        }
    }
    std::puts("PackFloat2x16Rtz boundaries: 40 exact half conversions passed");
}

static void Fp64RaceArithmetic() {
    Fixture f(2);
    const auto h=f.Buffer(0); const auto read=f.Memory(0), write=f.Memory(1);
    const auto group=f.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::WorkgroupId)),Value(0u)});
    const auto tid=f.Emit(0,ValueOpcode::GetBuiltin,{Value(uint32_t(IR::StageInputKind::LocalInvocationIndex)),Value(0u)});
    const auto index=f.Emit(0,ValueOpcode::IAdd32,{f.Emit(0,ValueOpcode::IMul32,{group,Value(32u)}),tid});
    const auto input_byte=f.Emit(0,ValueOpcode::IMul32,{index,Value(24u)});
    const auto output_byte=f.Emit(0,ValueOpcode::IMul32,{index,Value(20u)});
    const auto add=[&](Value a,uint32_t b){return f.Emit(0,ValueOpcode::IAdd32,{a,Value(b)});};
    const auto input_word=[&](uint32_t i){return f.Emit(0,ValueOpcode::LoadBufferU32,{h,Value(0u),add(input_byte,i*4u),Value(0u),Value(true)},read);};
    const auto input_bits=[&](uint32_t i){return f.Emit(0,ValueOpcode::CompositeConstructU64,{input_word(i*2),input_word(i*2+1)});};
    const auto a=input_bits(0),b=input_bits(1),c=input_bits(2);
    const auto fp=[&](Value bits){return f.Emit(0,ValueOpcode::BitCastF64U64,{bits});};
    const auto reciprocal=f.Emit(0,ValueOpcode::FPRecip64,{fp(a)});
    const auto fused=f.Emit(0,ValueOpcode::FPFma64,{fp(a),fp(b),fp(c)});
    const auto put=[&](uint32_t i,Value value){f.Emit(0,ValueOpcode::StoreBufferU32,{h,Value(0u),add(output_byte,i*4u),Value(0u),value,Value(true)},write);};
    for (uint32_t i=0;i<2;++i) {
        const auto bits=f.Emit(0,ValueOpcode::BitCastU64F64,{i==0?reciprocal:fused});
        for (uint32_t j=0;j<2;++j) put(i*2+j,f.Emit(0,ValueOpcode::CompositeExtractU64,{bits,Value(j)}));
    }
    const auto ne=f.Emit(0,ValueOpcode::INotEqual64,{a,b});
    put(4,f.Emit(0,ValueOpcode::SelectU32,{ne,Value(1u),Value(0u)}));
    ShaderComputeInputInfo ci{};ci.wave_size=32;ci.threads_num[0]=32;ci.threads_num[1]=ci.threads_num[2]=1;
    id<MTLFunction> fn=Compile(f,nullptr,&ci);NSError* err=nil;
    id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:fn error:&err];
    if(!pipeline) std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
    Check(pipeline!=nil,"FP64 race pipeline failed");
    constexpr uint32_t n=4096;
    id<MTLBuffer> in=[device newBufferWithLength:n*24 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out=[device newBufferWithLength:n*20 options:MTLResourceStorageModeShared];
    auto* data=static_cast<uint64_t*>(in.contents);
    uint64_t rng=0x123456789abcdef0ull;
    auto random=[&](){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng;};
    for(uint32_t i=0;i<n;++i)for(uint32_t j=0;j<3;++j)data[i*3+j]=random();
    // Balanced exponents exercise actual addition, and nearly cancelling
    // products exercise the exact fused intermediate rather than mul+add.
    for(uint32_t i=n/2;i<n;++i)for(uint32_t j=0;j<3;++j) {
        uint64_t bits=random();data[i*3+j]=(bits&0x800fffffffffffffull)|(uint64_t(1020u+(random()%7u))<<52u);
    }
    const double special[][3]={{1.0+0x1p-27,1.0-0x1p-27,-1.0},{0x1.fffffffffffffp1023,2.0,-0x1.fffffffffffffp1023},
        {0x1p-1022,0.5,0x1p-1074},{0x1p-1074,2.0,-0x1p-1074},{-0.0,1.0,-0.0},{0.0,-1.0,0.0},
        {3.0,3.0,-9.0},{-7.0,2.0,3.0},{0x1.fffffffffffffp1023,1.0,-0x1.ffffffffffffep1023},
        {INFINITY,0.0,1.0},{INFINITY,2.0,-INFINITY},{NAN,2.0,1.0},{0x1p1023,0x1p-1023,-1.0}};
    for(size_t i=0;i<std::size(special);++i)for(size_t j=0;j<3;++j)data[i*3+j]=std::bit_cast<uint64_t>(special[i][j]);
    id<MTLArgumentEncoder> args=[fn newArgumentEncoderWithBufferIndex:0];
    id<MTLBuffer> ab=[device newBufferWithLength:args.encodedLength options:MTLResourceStorageModeShared];
    [args setArgumentBuffer:ab offset:0];[args setBuffer:in offset:0 atIndex:0];[args setBuffer:out offset:0 atIndex:1];
    id<MTLCommandBuffer> cb=[[device newCommandQueue] commandBuffer];id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    uint32_t sizes[64]={n*24,n*20};IR::PushData push{};
    [enc setComputePipelineState:pipeline];[enc setBuffer:ab offset:0 atIndex:0];[enc setBytes:&push length:sizeof(push) atIndex:1];
    [enc setBytes:sizes length:sizeof(sizes) atIndex:25];[enc useResource:in usage:MTLResourceUsageRead];[enc useResource:out usage:MTLResourceUsageWrite];
    [enc dispatchThreadgroups:MTLSizeMake(n/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[enc endEncoding];[cb commit];[cb waitUntilCompleted];
    Check(cb.status==MTLCommandBufferStatusCompleted,"FP64 race dispatch failed");
    auto* result=static_cast<uint32_t*>(out.contents);uint32_t errors=0;
    for(uint32_t i=0;i<n;++i) {
        const double da=std::bit_cast<double>(data[i*3]),db=std::bit_cast<double>(data[i*3+1]),dc=std::bit_cast<double>(data[i*3+2]);
        const double ref[]={1.0/da,std::fma(da,db,dc)};
        for(uint32_t j=0;j<2;++j) {
            const uint64_t got=uint64_t(result[i*5+j*2])|(uint64_t(result[i*5+j*2+1])<<32);
            const uint64_t exp=std::bit_cast<uint64_t>(ref[j]);
            const bool ok=std::isnan(ref[j]) ? std::isnan(std::bit_cast<double>(got)) : got==exp;
            if(!ok && errors++<8)std::fprintf(stderr,"FP64 case %u op %u got %016llx want %016llx inputs %016llx %016llx %016llx\n",i,j,(unsigned long long)got,(unsigned long long)exp,(unsigned long long)data[i*3],(unsigned long long)data[i*3+1],(unsigned long long)data[i*3+2]);
        }
        if(result[i*5+4]!=(data[i*3]!=data[i*3+1]))++errors;
    }
    std::printf("FP64 reciprocal/FMA and INotEqual64: %u GPU comparisons, %u failures\n",n*3,errors);
    Check(errors==0,"FP64 reciprocal, fused arithmetic or 64-bit integer compare mismatch");
}

static void SharedFloatCompareReplace() {
    Fixture f; f.lds_dwords=8;
    const auto lds=f.program.memory_info.size();f.program.memory_info.push_back({.kind=IR::ResourceKind::Lds});
    const auto h=f.Buffer(0);const auto write=f.Memory(0);
    struct Case{ValueOpcode op;uint32_t old,replace,compare,expected;bool active;};
    constexpr uint32_t p1=0x3f800000u,p2=0x40000000u,m1=0xbf800000u,nan=0x7fc00000u,sentinel=0x12345678u;
    const Case cases[]={
        {ValueOpcode::SharedAtomicFMin32,p2,sentinel,p1,sentinel,true},
        {ValueOpcode::SharedAtomicFMax32,m1,sentinel,p1,sentinel,true},
        {ValueOpcode::SharedAtomicFMin32,p1,sentinel,p2,p1,true},
        {ValueOpcode::SharedAtomicFMax32,p1,sentinel,m1,p1,true},
        {ValueOpcode::SharedAtomicFMin32,p1,sentinel,nan,p1,true},
        {ValueOpcode::SharedAtomicFMax32,nan,sentinel,p2,nan,true},
        {ValueOpcode::SharedAtomicFMin32,0u,sentinel,0x80000000u,0u,true},
        {ValueOpcode::SharedAtomicFMin32,p2,sentinel,p1,p2,false}};
    for(uint32_t i=0;i<std::size(cases);++i){const auto& c=cases[i];f.Emit(0,ValueOpcode::WriteSharedU32,{Value(i*4),Value(c.old),Value(true)},lds);f.Emit(0,c.op,{Value(i*4),Value(c.replace),Value(c.compare),Value(c.active)},lds);f.Store(0,h,i*4,f.Emit(0,ValueOpcode::LoadSharedU32,{Value(i*4),Value(true)},lds),write);}
    const auto out=Run(f);for(uint32_t i=0;i<std::size(cases);++i){uint32_t got;std::memcpy(&got,out.data()+i*4,4);Check(got==cases[i].expected,"LDS float compare-and-replace semantics");}
    std::puts("Shared float atomics: 8 GPU cases passed");
}

static void SwizzledBufferAtomics() {
    // stride=8, index stride=8: index 1 offset 0 -> byte 4;
    // index 0 offset 4 -> byte 32 (out of bounds in the fixture).
    Fixture f(2);
    f.program.info.buffers[0].packed_stride=8u|(1u<<14);
    f.program.info.buffers[0].atomic=true;
    const auto handle=f.Buffer(0);const auto mem=f.Memory(0), out=f.Memory(1);
    const auto apply=[&](ValueOpcode op,uint32_t index,uint32_t offset,uint32_t bits,bool active) {
        return f.Emit(0,op,{handle,Value(index),Value(offset),Value(0u),Value(bits),Value(active)},mem);
    };
    f.Store(0,handle,0,apply(ValueOpcode::BufferAtomicOr32,1,0,0x30u,true),out);
    f.Store(0,handle,4,apply(ValueOpcode::BufferAtomicAnd32,1,0,0xfffffff0u,true),out);
    f.Store(0,handle,8,apply(ValueOpcode::BufferAtomicXor32,1,0,0x01000000u,true),out);
    f.Store(0,handle,12,apply(ValueOpcode::BufferAtomicOr32,0,4,0xffffffffu,true),out);
    f.Store(0,handle,16,apply(ValueOpcode::BufferAtomicOr32,1,0,0xffffffffu,false),out);
    const auto cas=f.Emit(0,ValueOpcode::BufferAtomicCmpSwap32,{handle,Value(1u),Value(0u),Value(0u),Value(0x12345678u),Value(0xcccdcdf0u),Value(true)},mem);
    f.Store(0,handle,20,cas,out);
    f.Store(0,handle,24,apply(ValueOpcode::BufferAtomicOr32,1,0,0u,true),out);
    const auto result=Run(f);uint32_t got[7];std::memcpy(got,result.data(),sizeof(got));
    const uint32_t expected[]={0xcdcdcdcdu,0xcdcdcdfdu,0xcdcdcdf0u,0,0,0xcccdcdf0u,0x12345678u};
    Check(std::memcmp(got,expected,sizeof(got))==0,"swizzled buffer atomic old value, addressing, bounds or EXEC mismatch");
    std::puts("Swizzled buffer atomics: 7 GPU cases passed");
}

static void RaceBufferLayouts() {
    // Non-contiguous DWORDs in a stride-swizzled bound buffer.
    {Fixture f(2);f.program.info.buffers[0].packed_stride=8u|(1u<<14);const auto h=f.Buffer(0);const auto read=f.Memory(0),write=f.Memory(1);
    const auto v=f.Emit(0,ValueOpcode::LoadBufferU32x2,{h,Value(1u),Value(0u),Value(0u),Value(true)},read);
    f.Emit(0,ValueOpcode::StoreBufferU32x2,{h,Value(0u),Value(0u),Value(0u),v,Value(true)},write);
    const auto out=Run(f);uint32_t got[2];std::memcpy(got,out.data(),8);Check(got[0]==0xcdcdcdcdu&&got[1]==0,"stride swizzle must rebase each DWORD and check bounds");}
    {Fixture f;f.program.bindings.descriptors.push_back({IR::DescriptorBindingKind::BdaPagetable,{}});
    const auto h=f.Buffer(0);const auto write=f.Memory(0);
    const auto sample=[&](uint32_t offset,uint32_t stride,uint32_t mode,uint32_t records,uint32_t index,bool swizzle,bool active){
        const auto desc=f.Emit(0,ValueOpcode::GetBufferResource,{Value(0x23400000u),Value(0x81u|(stride<<16)|(swizzle?0x80000000u:0u)),Value(records),Value((mode<<28)|(1u<<12))});
        const auto mem=f.program.memory_info.size();f.program.memory_info.push_back({.kind=IR::ResourceKind::IndirectBuffer});
        const auto v=f.Emit(0,ValueOpcode::LoadBufferU32x2,{desc,Value(index),Value(0u),Value(0u),Value(active)},mem);
        f.Emit(0,ValueOpcode::StoreBufferU32x2,{h,Value(0u),Value(offset),Value(0u),v,Value(true)},write);
    };
    sample(0,0,3,8,0,false,true);sample(8,8,0,2,1,true,true);sample(16,0,3,7,0,false,true);sample(24,0,3,8,0,false,false);
    const auto out=Run(f);uint32_t got[8];std::memcpy(got,out.data(),32);const uint32_t expected[]={0,0x12345678u,0x12345678u,0,0,0,0,0};Check(std::memcmp(got,expected,32)==0,"indirect vector swizzle, OOB or EXEC mismatch");}
    std::puts("Race buffer layouts: static/indirect swizzle, bounds and inactive lane passed");
}

static void TruncDouble() {
    // Check bitwise results rather than narrowing the 64-bit values to float.
    constexpr uint64_t input[] = {0,0x8000000000000000ull,1,0x8000000000000001ull,
        0x3fefffffffffffffull,0xbfefffffffffffffull,0x3ff8000000000000ull,0xbff8000000000000ull,
        0x400fffffffffffffull,0xc00fffffffffffffull,0x432fffffffffffffull,0x4330000000000001ull,
        0x7ff0000000000000ull,0xfff0000000000000ull,0x7ff8000000000123ull,0xfff8000000000456ull};
    for (size_t first = 0; first < std::size(input); first += 4) {
        Fixture f;
        const auto handle = f.Buffer(0); const auto memory = f.Memory(0);
        for (size_t i = 0; i < 4; ++i) {
            const auto bits = f.Emit(0,ValueOpcode::CompositeConstructU64,
                {Value(uint32_t(input[first+i])),Value(uint32_t(input[first+i]>>32))});
            const auto source = f.Emit(0,ValueOpcode::BitCastF64U64,{bits});
            const auto rounded = f.Emit(0,ValueOpcode::FPTrunc64,{source});
            const auto result = f.Emit(0,ValueOpcode::BitCastU64F64,{rounded});
            for (unsigned word=0;word<2;++word) f.Store(0,handle,i*8+word*4,
                f.Emit(0,ValueOpcode::CompositeExtractU64,{result,Value(word)}),memory);
        }
        const auto result = Run(f);
        for (size_t i=0;i<4;++i) {
            uint64_t actual; std::memcpy(&actual,result.data()+i*8,8);
            const auto source = input[first+i];
            const double value = std::bit_cast<double>(source);
            const uint64_t expected = std::isfinite(value) ? std::bit_cast<uint64_t>(std::trunc(value)) : source;
            Check(actual==expected,"double truncation bit mismatch");
        }
    }
    std::puts("FPTrunc64: 16 bit-exact GPU cases passed");
}

static void Shifts64() {
	constexpr uint64_t input = 0x8123456789abcdefull;
	for (uint32_t shift : {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, 127u}) {
		Fixture f;
		const auto handle = f.Buffer(0);
		const auto memory = f.Memory(0);
		const auto value = f.Emit(0, ValueOpcode::CompositeConstructU64, {Value(uint32_t(input)), Value(uint32_t(input >> 32))});
		const ValueOpcode ops[] = {ValueOpcode::ShiftLeftLogical64, ValueOpcode::ShiftRightLogical64, ValueOpcode::ShiftRightArithmetic64};
		for (unsigned i = 0; i < 3; ++i) {
			const auto shifted = f.Emit(0, ops[i], {value, Value(shift)});
			for (unsigned word = 0; word < 2; ++word)
				f.Store(0, handle, i * 8 + word * 4, f.Emit(0, ValueOpcode::CompositeExtractU64, {shifted, Value(word)}), memory);
		}
		const auto result = Run(f);
		const uint64_t expected[] = {input << (shift & 63), input >> (shift & 63), uint64_t(int64_t(input) >> (shift & 63))};
		for (unsigned i = 0; i < 3; ++i) {
			uint64_t actual; std::memcpy(&actual, result.data() + i * 8, 8);
			Check(actual == expected[i], "64-bit shift boundary/mask incorrect");
		}
	}
}


// This is the production emitter, with three descriptor slots aliasing the
// same payload. A producer waits for consumer participation, writes the payload,
// drains stores, then publishes ready; consumers drain their poll before reads.
static void BuildDeviceCoherenceFixture(Fixture& f, uint32_t lanes) {
    constexpr uint32_t cap = 4096;
    const uint32_t ready_base = lanes * 64, start_base = ready_base + lanes * 4;
    const uint32_t edge = start_base + lanes * 4;
    f.program.wave_size = lanes;
    f.program.user_data_base = 0;
    f.program.info.buffers[0].written = f.program.info.buffers[0].atomic = true;
    f.program.info.buffers[1].read = true;
    f.program.info.buffers[2].read = f.program.info.buffers[2].scalar = true;
    f.program.info.buffers[3].written = true;
    const auto start=f.Block(), poll=f.Block(), again=f.Block(), after=f.Block();
    const auto publish=f.Block(), verify=f.Block(), done=f.Block();
    const auto h=f.Buffer(0);
    const auto write=f.Memory(0), read=f.Memory(1), polling=f.Memory(1);
    const auto scalar=f.Memory(2), output=f.Memory(3);
    f.program.memory_info[polling].coherent=true;
    f.program.memory_info[scalar].kind=IR::ResourceKind::ScalarBuffer;
    const auto op=[&](uint32_t b,ValueOpcode o,Value x,Value y){return f.Emit(b,o,{x,y});};
    const auto add=[&](uint32_t b,Value x,uint32_t y){return op(b,ValueOpcode::IAdd32,x,Value(y));};
    const auto branch=[&](uint32_t b,uint32_t target) {
        f.program.block_info[b].terminator={.kind=CFG::TerminatorKind::Branch,.true_block=target};
    };
    const auto conditional=[&](uint32_t b,Value c,uint32_t yes,uint32_t no,uint32_t merge) {
        f.program.block_info[b].condition=c;
        f.Emit(b,ValueOpcode::Reference,{c});
        f.program.block_info[b].terminator={.kind=CFG::TerminatorKind::ConditionalBranch,
            .true_block=yes,.false_block=no,.merge_block=merge};
    };
    const auto wait=[&](uint32_t b,IR::WaitcntKind kind,uint32_t raw) {
        const IR::WaitcntFlags flags{.raw=raw,.kind=kind};
        f.Emit(b,ValueOpcode::Waitcnt,{},std::bit_cast<uint64_t>(flags));
    };
    const auto load=[&](uint32_t b,ValueOpcode o,Value offset,uint64_t mem) {
        return f.Emit(b,o,{h,Value(0u),offset,Value(0u),Value(true)},mem);
    };
    const auto store=[&](uint32_t b,ValueOpcode o,Value offset,Value value,uint64_t mem) {
        f.Emit(b,o,{h,Value(0u),offset,Value(0u),value,Value(true)},mem);
    };
    const auto pack=[&](uint32_t b,uint32_t n,Value a,Value c,Value d,Value e) {
        if(n==1)return a;
        if(n==2)return f.Emit(b,ValueOpcode::CompositeConstructU32x2,{a,c});
        if(n==3)return f.Emit(b,ValueOpcode::CompositeConstructU32x3,{a,c,d});
        return f.Emit(b,ValueOpcode::CompositeConstructU32x4,{a,c,d,e});
    };
    const auto extract=[&](uint32_t b,uint32_t n,Value v,uint32_t c) {
        if(n==1)return v;
        const auto o=n==2?ValueOpcode::CompositeExtractU32x2:
                     n==3?ValueOpcode::CompositeExtractU32x3:ValueOpcode::CompositeExtractU32x4;
        return f.Emit(b,o,{v,Value(c)});
    };
    const auto lane=f.Emit(0,ValueOpcode::GetBuiltin,
        {Value(uint32_t(IR::StageInputKind::LocalInvocationIndex)),Value(0u)});
    const auto group=f.Emit(0,ValueOpcode::GetBuiltin,
        {Value(uint32_t(IR::StageInputKind::WorkgroupId)),Value(0u)});
    const auto producer=op(0,ValueOpcode::IEqual32,group,Value(0u));
    const auto epoch=f.Emit(0,ValueOpcode::GetUserData,{Value(IR::ScalarReg(0))});
    const auto base=op(0,ValueOpcode::IMul32,lane,Value(64u));
    const auto lane_byte=op(0,ValueOpcode::IMul32,lane,Value(4u));
    const auto ready_at=add(0,lane_byte,ready_base),start_at=add(0,lane_byte,start_base);
    const auto poll_at=f.Emit(0,ValueOpcode::SelectU32,{producer,start_at,ready_at});
    const auto out_record=f.Emit(0,ValueOpcode::SelectU32,{producer,add(0,lane,lanes),lane});
    const auto out_at=op(0,ValueOpcode::IMul32,out_record,Value(16u));
    std::array<Value,15> expected;
    for(uint32_t c=0;c<expected.size();++c) {
        auto x=op(0,ValueOpcode::IMul32,lane,Value(0x9e3779b9u));
        x=op(0,ValueOpcode::BitwiseXor32,x,Value(c*0x85ebca6bu^0xa53cc35au));
        expected[c]=op(0,ValueOpcode::BitwiseXor32,x,epoch);
    }
    conditional(0,producer,poll,start,poll);
    store(start,ValueOpcode::StoreBufferU32,start_at,epoch,write);
    branch(start,poll);
    auto& spins=f.program.blocks[poll]->AppendNewInst(ValueOpcode::Phi,{},uint64_t(IR::Type::U32));
    spins.AddPhiOperand(f.program.blocks[0],Value(0u));
    spins.AddPhiOperand(f.program.blocks[start],Value(0u));
    const auto seen=load(poll,ValueOpcode::LoadBufferU32,poll_at,polling);
    wait(poll,IR::WaitcntKind::Compound,0xbf8c3f70u);
    const auto missing=op(poll,ValueOpcode::INotEqual32,seen,epoch);
    const auto mask=f.Emit(poll,ValueOpcode::Ballot,{missing});
    const auto bits=op(poll,ValueOpcode::BitwiseOr32,extract(poll,4,mask,0),extract(poll,4,mask,1));
    const auto pending=op(poll,ValueOpcode::INotEqual32,bits,Value(0u));
    const auto under_cap=op(poll,ValueOpcode::ULessThan32,Value(&spins),Value(cap));
    conditional(poll,op(poll,ValueOpcode::LogicalAnd,pending,under_cap),again,after,after);
    f.program.block_info[poll].terminator.loop_header=true;
    f.program.block_info[poll].terminator.continue_block=again;
    spins.AddPhiOperand(f.program.blocks[again],add(again,Value(&spins),1u));
    branch(again,poll);
    conditional(after,producer,publish,verify,done);
    const ValueOpcode loads[]{ValueOpcode::LoadBufferU32,ValueOpcode::LoadBufferU32x2,
        ValueOpcode::LoadBufferU32x3,ValueOpcode::LoadBufferU32x4};
    const ValueOpcode stores[]{ValueOpcode::StoreBufferU32,ValueOpcode::StoreBufferU32x2,
        ValueOpcode::StoreBufferU32x3,ValueOpcode::StoreBufferU32x4};
    uint32_t first=0;
    for(uint32_t n=1;n<=4;++n) {
        const auto v=pack(publish,n,expected[first],expected[first+(n>1)],
            expected[first+(n>2?2:0)],expected[first+(n>3?3:0)]);
        store(publish,stores[n-1],add(publish,base,first*4),v,write);
        first+=n;
    }
    const auto atomic=[&](ValueOpcode o,uint32_t byte,Value value) {
        return f.Emit(publish,o,{h,Value(0u),add(publish,base,byte),Value(0u),value,Value(true)},write);
    };
    const auto old_add=atomic(ValueOpcode::BufferAtomicIAdd32,40,epoch);
    const auto old_min=atomic(ValueOpcode::BufferAtomicSMin32,48,Value(0xfffffffdu));
    const auto old_cas=f.Emit(publish,ValueOpcode::BufferAtomicCmpSwap32,
        {h,Value(0u),add(publish,base,52),Value(0u),Value(0x55667788u),Value(0x11223344u),Value(true)},write);
    auto old_bad=op(publish,ValueOpcode::BitwiseOr32,old_add,
        op(publish,ValueOpcode::BitwiseXor32,old_min,Value(17u)));
    old_bad=op(publish,ValueOpcode::BitwiseOr32,old_bad,
        op(publish,ValueOpcode::BitwiseXor32,old_cas,Value(0x11223344u)));
    store(publish,ValueOpcode::StoreBufferU32,add(publish,base,44),old_bad,write);
    store(publish,ValueOpcode::StoreBufferU32,add(publish,base,56),expected[14],write);
    store(publish,ValueOpcode::StoreBufferU32x4,Value(edge),
        pack(publish,4,Value(0x12345678u),Value(0x11111111u),Value(0x22222222u),Value(0x33333333u)),write);
    wait(publish,IR::WaitcntKind::Vs,0xbbfd0000u);
    store(publish,ValueOpcode::StoreBufferU32,ready_at,epoch,write);
    const auto ps=f.Emit(publish,ValueOpcode::SelectU32,{missing,Value(4u),Value(0u)});
    store(publish,ValueOpcode::StoreBufferU32x4,out_at,pack(publish,4,ps,Value(&spins),lane,old_bad),output);
    branch(publish,done);
    Value bad(0u);
    const auto compare=[&](Value got,Value want) {
        bad=op(verify,ValueOpcode::BitwiseOr32,bad,op(verify,ValueOpcode::BitwiseXor32,got,want));
    };
    first=0;
    for(uint32_t n=1;n<=4;++n) {
        const auto v=load(verify,loads[n-1],add(verify,base,first*4),read);
        for(uint32_t c=0;c<n;++c)compare(extract(verify,n,v,c),expected[first+c]);
        first+=n;
    }
    const auto atomic_results=load(verify,ValueOpcode::LoadBufferU32x4,add(verify,base,40),read);
    const Value atomic_expected[]{epoch,Value(0u),Value(0xfffffffdu),Value(0x55667788u)};
    for(uint32_t c=0;c<4;++c)compare(extract(verify,4,atomic_results,c),atomic_expected[c]);
    compare(f.Emit(verify,ValueOpcode::ReadConstBuffer,{h,add(verify,base,56)},scalar),expected[14]);
    const auto edge_value=load(verify,ValueOpcode::LoadBufferU32x4,Value(edge),read);
    for(uint32_t c=0;c<4;++c)compare(extract(verify,4,edge_value,c),Value(c==0?0x12345678u:0u));
    const auto mismatch=op(verify,ValueOpcode::INotEqual32,bad,Value(0u));
    const auto payload_status=f.Emit(verify,ValueOpcode::SelectU32,{mismatch,Value(2u),Value(0u)});
    const auto cs=f.Emit(verify,ValueOpcode::SelectU32,{missing,Value(1u),payload_status});
    store(verify,ValueOpcode::StoreBufferU32x4,out_at,pack(verify,4,cs,Value(&spins),lane,bad),output);
    branch(verify,done);
    f.program.block_info[done].terminator.kind=CFG::TerminatorKind::Return;
    Check(IR::PreserveMetalDeviceWaits(f.program,true),"coherence fixture did not retain waits");
    IR::EliminateDeadCode(f.program.blocks);
    Check(IR::HasMetalDeviceWaits(f.program) &&
          IR::MetalDeviceCoherenceUnsupportedReason(f.program)==nullptr,"coherence fixture ineligible");
}

static void NativeDeviceCoherence() {
    uint32_t total_records=0;
    for(bool dispatcher:{false,true}) for(uint32_t lanes:{32u,64u}) {
        Fixture f(4);BuildDeviceCoherenceFixture(f,lanes);
        f.program.dispatcher_fallback=dispatcher;
        ShaderComputeInputInfo ci{};ci.wave_size=lanes;ci.host_subgroup_size=32;
        ci.threads_num[0]=lanes;ci.threads_num[1]=ci.threads_num[2]=1;
        ShaderRecompiler::Msl::EmitResult emitted;
        auto fn=Compile(f,nullptr,&ci,nullptr,&emitted);
        Check(emitted.wave64_pair==(lanes==64),"coherence wave64 pair not exercised");
        Check(emitted.source.find("// KYTY_MSL_DEVICE_COHERENCE_3_2")!=std::string::npos,
              "coherence source lacks language marker");
        Check((emitted.source.find("switch (pc)")!=std::string::npos)==dispatcher,
              "coherence fixture did not exercise requested control flow");
        size_t fences=0,at=0;
        while((at=emitted.source.find("atomic_thread_fence(",at))!=std::string::npos){++fences;++at;}
        Check(fences==2,"device fence duplicated or lost across wave halves");
        NSError* error=nil;
        auto pipeline=[device newComputePipelineStateWithFunction:fn error:&error];
        Check(pipeline!=nil,"coherence pipeline creation failed");
        auto ae=[fn newArgumentEncoderWithBufferIndex:0];
        auto ab=[device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
        const uint32_t edge=lanes*72,payload_bytes=edge+4,result_bytes=lanes*2*16;
        auto payload=[device newBufferWithLength:payload_bytes+64 options:MTLResourceStorageModeShared];
        auto output=[device newBufferWithLength:result_bytes+64 options:MTLResourceStorageModeShared];
        std::memset(ab.contents,0,ab.length);[ae setArgumentBuffer:ab offset:0];
        for(uint32_t slot=0;slot<3;++slot)[ae setBuffer:payload offset:0 atIndex:slot];
        [ae setBuffer:output offset:0 atIndex:3];
        std::array<uint32_t,ShaderRecompiler::Msl::StageMetadataWords> sizes{};
        sizes[0]=sizes[1]=sizes[2]=payload_bytes;sizes[3]=result_bytes;
        auto queue=[device newCommandQueue];
        uint32_t producer_caps=0,consumer_caps=0,success=0,high_success=0;
        for(uint32_t epoch:{1u,0x12345678u,0x87654321u,0xffffffffu}) {
            auto* words=static_cast<uint32_t*>(payload.contents);
            std::fill_n(words,payload.length/4,0xdeadbeefu);
            std::fill_n(words,payload_bytes/4,0u);
            for(uint32_t lane=0;lane<lanes;++lane) {
                words[lane*16+12]=17;words[lane*16+13]=0x11223344u;
                words[lane*16+15]=0xdeadbeefu;
            }
            words[edge/4]=0x12345678u;
            std::memset(output.contents,0xcd,output.length);
            IR::PushData push{};push.dwords[0]=epoch;
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline];[enc setBuffer:ab offset:0 atIndex:0];
            [enc setBytes:&push length:sizeof(push) atIndex:1];
            [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:25];
            [enc useResource:payload usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            [enc useResource:output usage:MTLResourceUsageWrite];
            [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)
                std::fprintf(stderr,"Coherence GPU error: %s\n",cb.error.localizedDescription.UTF8String);
            Check(cb.status==MTLCommandBufferStatusCompleted,"coherence GPU execution failed");
            const auto* result=static_cast<const uint32_t*>(output.contents);
            uint32_t epoch_success=0,epoch_high=0;
            for(uint32_t lane=0;lane<lanes;++lane) {
                const auto* c=result+lane*4;const auto* p=result+(lanes+lane)*4;
                Check(c[2]==lane && p[2]==lane,"coherence lane omitted or aliased");
                Check(c[0]==0 || c[0]==1,"coherence ready observed with corrupt payload");
                Check(p[0]==0 || p[0]==4,"coherence producer status invalid");
                Check(p[3]==0,"coherence atomic return mismatch");
                if(c[0]==0){Check(c[3]==0,"coherence payload mismatch");++epoch_success;if(lane>=32)++epoch_high;}
                consumer_caps+=c[0]==1;producer_caps+=p[0]==4;
                Check(words[lane*16+15]==0xdeadbeefu,"coherence record padding overwritten");
            }
            Check(epoch_success>0 && (lanes==32 || epoch_high>0),"coherence handshake not observed in both halves");
            for(uint32_t i=payload_bytes/4;i<payload.length/4;++i)
                Check(words[i]==0xdeadbeefu,"coherence truncated-vector bounds violated");
            for(uint32_t i=result_bytes/4;i<output.length/4;++i)
                Check(result[i]==0xcdcdcdcdu,"coherence output guard overwritten");
            success+=epoch_success;high_success+=epoch_high;total_records+=lanes*2;
        }
        // The two small groups fit together on this device; timeouts are an
        // explicit failure, separate from a ready-with-corrupt-data failure.
        std::printf("NativeDeviceCoherence dispatcher=%u wave=%u success=%u high=%u producer_cap=%u consumer_cap=%u AB=%lu\n",
            dispatcher,lanes,success,high_success,producer_caps,consumer_caps,(unsigned long)ae.encodedLength);
        Check(producer_caps==0 && consumer_caps==0,"coherence fixture reached polling cap");
    }
    std::printf("NativeDeviceCoherence PASS: %u producer/consumer records, aliases, raw vectors, scalar reads, atomics and bounds\n",total_records);
}

static void TestStructuredScopeProof() {
    using namespace ShaderRecompiler::Msl;
    std::vector<StructuredLocalDecl> declarations;
    for(unsigned i=0;i<9;++i){auto n="v"+std::to_string(i);declarations.push_back({n,"\tuint "+n+" = (uint)0;\n"});}
    std::string body="\n\t\tv0 = 1u;\n\t\tif (v0) {\n\t\tv1 = v0+1u;\n\t\tv2 = v1+1u;\n\t\tv3 = v3+1u;\n\t\tif (v0)\n\t\tv4 = 3u;\n\t\t} else {\n\t\tv5 = 4u;\n\t\t}\n\t\tv6 = v2+v5;\n\t\twhile (v7) {\n\t\tv7 = 0u;\n\t\tv8 = v6;\n\t\t}\n";
    std::ostringstream globals;auto n=ScopeStructuredValues(body,declarations,globals);
    Check(n==4,"structured scope proof admitted cross-branch, self-read, or unbraced assignment");
    for(unsigned i:{0u,1u,6u,8u}){auto v="uint v"+std::to_string(i)+" = ";Check(body.find(v)!=body.npos,"legal scope not localized");Check(globals.str().find(v)==body.npos,"duplicate global declaration");}
    for(unsigned i:{2u,3u,4u,5u,7u}){auto v="uint v"+std::to_string(i)+" = ";Check(globals.str().find(v)!=body.npos,"unsafe value lost global storage");}
    std::string malformed="\n\t\tv0 = 1u;\n/* unfamiliar generated text */\n";std::ostringstream rejected;
    Check(ScopeStructuredValues(malformed,declarations,rejected)==0,"unknown source grammar did not fail closed");
    std::puts("PASS: structured local scope proof, cross-branch and loop-carried negatives, conditional/self-write rejection");
}

int main(int argc,char** argv) {
	@autoreleasepool {
		try {
			device = MTLCreateSystemDefaultDevice(); Check(device != nil, "Metal device unavailable");
            if(argc==2 && std::strcmp(argv[1],"--image-read")==0){ImageSampling();return 0;}
            if(argc==2 && std::strcmp(argv[1],"--float-compare")==0){OrderedUnorderedFloatCompare();return 0;}
            OrderedUnorderedFloatCompare();
            TestStructuredScopeProof();
			TrigCycles(); StageUserData(); FlattenedSrtReads(); ImageSampling(); StridedImageSelection(); StorageImageChannelMapping(); PixelInterpolation(); PixelImageQueryLod(); LocalAppendConsume(); FloatClasses(); PackFloat2x16Rtz(); PackFloat2x16RtzBoundaries(); TruncDouble(); Fp64RaceArithmetic(); SharedFloatCompareReplace(); SwizzledBufferAtomics(); RaceBufferLayouts(); Shifts64(); FormattedStores(); RawBufferBounds(); PatchNullResources(); PatchControlReadback(16); PatchControlReadback(22); DeclaredLds(); LargeLdsEmission(); DeviceBackedLds(); DeviceBackedLds(true); SubwordLoads(); GuestAddressLoads(); IndirectScalarBufferReads(); BvhIntersections(); DualSourceOutput(); VertexReadFirstLane();
            NativeEarlyZ();
            setenv("KYTY_METAL_TESS_FUSE_FACTORS","1",1);
            PatchControlReadback(16);PatchControlReadback(22);
            unsetenv("KYTY_METAL_TESS_FUSE_FACTORS");
            std::puts("PASS: fused HS factors after ordered readback, phase-zero sentinel preserved");
            setenv("KYTY_MSL_VECTOR_READS","all",1);
            RawBufferBounds(); RaceBufferLayouts(); NativeDeviceCoherence();
            unsetenv("KYTY_MSL_VECTOR_READS");
            std::puts("PASS: packed read-only DWORD vectors, exact full/partial/OOB and unchanged swizzled/coherent paths");
			NativeDeviceCoherence(); NativePixelLinkage(); NativeFixedUserClip(); IndirectRectList(); LoopPhiSwap(); DiamondPhi(true); DiamondPhi(false); NestedLoops();
            setenv("KYTY_MSL_STRUCTURED_LOCALS","1",1);
            LoopPhiSwap();DiamondPhi(true);DiamondPhi(false);NestedLoops();
            NativeDeviceCoherence();RawBufferBounds();RaceBufferLayouts();PixelInterpolation();PixelImageQueryLod();NativePixelLinkage();
            unsetenv("KYTY_MSL_STRUCTURED_LOCALS");
            std::puts("PASS: scoped locals native GPU branches, nested loops, simultaneous phi copies, coherence/wave64, image and buffer semantics");
			setenv("KYTY_MSL_DISPATCHER", "1", 1);
			LoopPhiSwap(); DiamondPhi(true); DiamondPhi(false); NestedLoops();
            setenv("KYTY_MSL_DISPATCH_FALLTHROUGH", "1", 1);
            setenv("KYTY_MSL_DISPATCH_LOCAL", "1", 1);
            LoopPhiSwap(); DiamondPhi(true); DiamondPhi(false); NestedLoops();
            unsetenv("KYTY_MSL_DISPATCHER");
            NativeDeviceCoherence();
            unsetenv("KYTY_MSL_DISPATCH_LOCAL");
            unsetenv("KYTY_MSL_DISPATCH_FALLTHROUGH");
			unsetenv("KYTY_MSL_DISPATCHER");
			std::puts("Native MSL GPU tests passed (formatted stores, bounds, subword and guest address loads, dual-source blending, phi swaps, diamond, nested loops, dispatcher fallback)");
		} catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
	}
}

// Match the focused typed-IR tests' assertion hooks; keep this test independent
// of the emulator runtime, FEX, and every other graphics backend.
namespace Common {
int DbgExitHandler(const char*, int, std::string_view text) { throw std::runtime_error(std::string(text)); }
int DbgExitHandler(const char*, int, fmt::text_style, std::string_view text) { throw std::runtime_error(std::string(text)); }
int DbgExitIfHandler(const char* expression, const char*, int) { throw std::runtime_error(expression); }
int DbgNotImplementedHandler(const char* expression, const char*, int) { throw std::runtime_error(expression); }
void DbgExit(int) { throw std::runtime_error("typed IR assertion failed"); }
}
