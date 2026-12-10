// Standalone regression: queued GPU reads must survive transient-buffer rollover/reset.
#include "graphics/host_gpu/metal/metalBuffer.h"
#include "graphics/host_gpu/metal/metalAddressSpace.h"
#include "kernel/memory.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "common/logging/log.h"
#include <cstdio>
#include <cstring>

namespace Libs::Graphics::Metal {
MetalContext::MetalContext() { m_device = MTLCreateSystemDefaultDevice(); }
MetalContext::~MetalContext() = default;
MetalContext& MetalContext::Instance() { static MetalContext context; return context; }
}
namespace Log {
bool IsSilent() { return false; }
void Write(fmt::text_style, std::string_view text) { std::fprintf(stderr, "%.*s", int(text.size()), text.data()); }
}

static uint64_t alias_base, guest_page, backing_offset, page;
static uint64_t mapping_pages=1,backing_pages=2;
static uint64_t mapping_generation=1;
static constexpr uint64_t test_guest=0x9004000000ull;
namespace Libs::LibKernel::Memory {
bool GetGuestBackingMappings(uint64_t& generation,std::vector<GuestBackingMapping>& mappings) {
    if(generation==mapping_generation)return false;
    generation=mapping_generation;mappings={{test_guest,page,backing_offset}};return true;
}
bool GetGuestBackingAlias(uint64_t* base, uint64_t* size) {
	*base = alias_base;
	*size = page * backing_pages;
	return alias_base != 0;
}
bool TryGetGuestBackingOffset(uint64_t addr, uint64_t size, uint64_t* offset) {
    // Exact page mapping; exercise aliases at different byte offsets.
    const auto extent=page*mapping_pages;
    if(addr<guest_page || addr-guest_page>=extent || size>extent-(addr-guest_page))return false;
    *offset=backing_offset+addr-guest_page;
	return true;
}
}
// Exercise the production immutable mapping version across remap and every
// consuming encoder. Actual native address-table layout and argument id162.
static bool TestPatchBda(id<MTLDevice> device,id<MTLCommandQueue> queue) {
    using namespace Libs::Graphics::Metal;
    auto backing=[device newBufferWithLength:2*page options:MTLResourceStorageModeShared];if(!backing)return false;
    alias_base=reinterpret_cast<uint64_t>(backing.contents);
    auto* words=static_cast<uint32_t*>(backing.contents);words[0]=43;words[page/4]=171;
    guest_page=test_guest;
    auto& manager=MetalBufferManager::Instance();
    backing_offset=0;++mapping_generation;auto old=AcquireGuestAddressSpace();
    if(!old||!old->root||old!=AcquireGuestAddressSpace())return false;
    auto old_direct=manager.GetBufferForGuestRange(test_guest,4);
    auto offset_direct=manager.GetBufferForGuestRange(test_guest+8,4);
    backing_offset=page;++mapping_generation;auto current=AcquireGuestAddressSpace();
    if(!current||old==current||old->root==current->root)return false;
    auto current_direct=manager.GetBufferForGuestRange(test_guest,4);
    if(CanonicalGuestBackingEnabled()){
        if(!old_direct.IsValid()||!current_direct.IsValid()||!offset_direct.IsValid()||
            old_direct.buffer!=current_direct.buffer||old_direct.buffer!=offset_direct.buffer||
            old_direct.buffer!=old->resources.back()||current_direct.buffer!=current->resources.back()||
            old_direct.offset!=0||current_direct.offset!=page||offset_direct.offset!=8||
            old_direct.size!=4||offset_direct.size!=4||
            old_direct.gpu_addr+page!=current_direct.gpu_addr)return false;
        // Requests outside the backing must not allocate a wrapper.
        if(manager.AcquireCanonicalBackingChunk(alias_base,2*page,1) ||
           manager.AcquireCanonicalBackingChunk(alias_base,2*page,UINT64_MAX))return false;
    }
    const char* msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Args{device const ulong* root [[id(162)]];};
inline uint load(constant Args& a,ulong addr){const ulong leaf=a.root[addr>>24];if(!leaf)return 0;const ulong p=((device const ulong*)leaf)[(addr>>14)&1023ul];return p?*((device const uint*)(p+(addr&16383ul))):0u;}
kernel void read_value(constant Args& a [[buffer(0)]],device uint* out [[buffer(1)]],constant uint& slot [[buffer(2)]]){out[slot]=load(a,0x9004000000ul);out[slot+1]=load(a,0x9004004000ul);}
struct V{float4 position [[position]];float4 color;};
[[patch(quad,4)]] vertex V evaluate(constant Args& a [[buffer(0)]],float2 uv [[position_in_patch]]){V v;v.position=float4(uv*2.f-1.f,0,1);v.color=float4(float(load(a,0x9004000000ul))/255.f,0,0,1);return v;}
fragment float4 color(V v [[stage_in]]){return v.color;}
)MSL";
    NSError* error=nil;auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:msl] options:nil error:&error];if(!lib){fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return false;}
    auto kernel=[lib newFunctionWithName:@"read_value"];auto vertex=[lib newFunctionWithName:@"evaluate"];auto cp=[device newComputePipelineStateWithFunction:kernel error:&error];if(!cp||!vertex)return false;
    auto make_args=[&](id<MTLFunction> fn,const auto& binding){auto ae=[fn newArgumentEncoderWithBufferIndex:0];auto args=[device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];[ae setArgumentBuffer:args offset:0];[ae setBuffer:binding->root offset:0 atIndex:162];return args;};
    auto old_args=make_args(kernel,old),new_args=make_args(kernel,current);auto output=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=vertex;pd.fragmentFunction=[lib newFunctionWithName:@"color"];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;pd.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;pd.maxTessellationFactor=64;pd.tessellationFactorFormat=MTLTessellationFactorFormatHalf;pd.tessellationControlPointIndexType=MTLTessellationControlPointIndexTypeNone;pd.tessellationFactorStepFunction=MTLTessellationFactorStepFunctionPerPatch;pd.tessellationOutputWindingOrder=MTLWindingClockwise;pd.tessellationPartitionMode=MTLTessellationPartitionModeInteger;auto rp=[device newRenderPipelineStateWithDescriptor:pd error:&error];if(!rp){fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return false;}
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;auto target=[device newTextureWithDescriptor:td];
    auto patch_args=make_args(vertex,old);_Float16 levels[6]={2,2,2,2,2,2};auto factors=[device newBufferWithBytes:levels length:sizeof(levels) options:MTLResourceStorageModeShared];
    auto cb=[queue commandBuffer];
    for(uint32_t phase=0;phase<2;++phase){auto enc=[cb computeCommandEncoder];[enc setComputePipelineState:cp];[enc setBuffer:phase?new_args:old_args offset:0 atIndex:0];[enc setBuffer:output offset:0 atIndex:1];uint32_t slot=phase*2;[enc setBytes:&slot length:4 atIndex:2];(phase?current:old)->Declare(enc);[enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[enc endEncoding];}
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto enc=[cb renderCommandEncoderWithDescriptor:pass];[enc setRenderPipelineState:rp];[enc setVertexBuffer:patch_args offset:0 atIndex:0];old->Declare(enc,MTLRenderStageVertex);[enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];[enc drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];[enc endEncoding];
    [cb commit];[cb waitUntilCompleted];uint8_t pixel[4]{};[target getBytes:pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(4,4,1,1) mipmapLevel:0];auto result=static_cast<const uint32_t*>(output.contents);
    if(cb.status!=MTLCommandBufferStatusCompleted||result[0]!=43||result[1]!=0||result[2]!=171||result[3]!=0||pixel[0]!=43){fprintf(stderr,"patch BDA result %u %u %u %u pixel %u\n",result[0],result[1],result[2],result[3],pixel[0]);return false;}
    puts("PASS: actual page-table versions, argument 162, old/new remap, unmapped reads, separate compute encoders and native TES pixel");
    if(CanonicalGuestBackingEnabled()){
        // GPU writes via the exact direct V# wrapper must be seen by the
        // BDA consumer in the same CB. No CPU synchronization between
        // writes, shader reads, and overwrite. Check both mapping versions.
        for(unsigned trial=0;trial<64;++trial){
            uint32_t values[3]={100u+trial,700u+trial,900u+trial};
            auto source=[device newBufferWithBytes:values length:sizeof(values) options:MTLResourceStorageModeShared];
            auto result=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            auto cmd=[queue commandBuffer];
            auto copy=[cmd blitCommandEncoder];
            [copy copyFromBuffer:source sourceOffset:0 toBuffer:old_direct.buffer destinationOffset:old_direct.offset size:4];
            [copy copyFromBuffer:source sourceOffset:4 toBuffer:current_direct.buffer destinationOffset:current_direct.offset size:4];
            [copy endEncoding];
            for(uint32_t i=0;i<2;++i){
                auto c=[cmd computeCommandEncoder];[c setComputePipelineState:cp];
                [c setBuffer:i?new_args:old_args offset:0 atIndex:0];
                [c setBuffer:result offset:0 atIndex:1];
                uint32_t slot=i*2;[c setBytes:&slot length:4 atIndex:2];
                (i?current:old)->Declare(c);
                [c dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[c endEncoding];
            }
            auto overwrite=[cmd blitCommandEncoder];
            [overwrite copyFromBuffer:source sourceOffset:8 toBuffer:old_direct.buffer destinationOffset:old_direct.offset size:4];
            [overwrite endEncoding];[cmd commit];[cmd waitUntilCompleted];
            auto actual=static_cast<const uint32_t*>(result.contents);
            if(cmd.status!=MTLCommandBufferStatusCompleted||actual[0]!=values[0]||actual[1]!=0||
               actual[2]!=values[1]||actual[3]!=0||words[0]!=values[2]||words[page/4]!=values[1]){
                fprintf(stderr,"canonical trial %u got %u %u %u %u; backing %u %u\n",trial,actual[0],actual[1],actual[2],actual[3],words[0],words[page/4]);return false;
            }
        }
        puts("PASS: 64/64 direct-to-BDA GPU RAW/WAR across remapped guest pages, exact same Metal object, no intermediate CPU waits");
    }
    return true;
}

int main() {
	@autoreleasepool {
		using namespace Libs::Graphics::Metal;
		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device) return 1;
		MetalDynamicRingBuffer ring(64);
		if (!ring.Initialize()) return 1;
		id<MTLCommandQueue> queue = [device newCommandQueue];
		{
		page = getpagesize();
		id<MTLBuffer> backing = [device newBufferWithLength:2*page options:MTLResourceStorageModeShared];
		alias_base = reinterpret_cast<uint64_t>(backing.contents);
		guest_page = alias_base;
		auto& cache = MetalBufferManager::Instance();
		auto old = cache.GetBufferForGuestRange(guest_page + 8, 16);
		backing_offset = page;
		auto fresh = cache.GetBufferForGuestRange(guest_page + 8, 16);
		auto hit = cache.GetBufferForGuestRange(guest_page + 8, 16);
        if(!old.IsValid()||!fresh.IsValid()||fresh.buffer!=hit.buffer||
           (CanonicalGuestBackingEnabled()?(old.buffer!=fresh.buffer||old.offset+page!=fresh.offset):old.buffer==fresh.buffer))return 1;
		auto remap_command = [queue commandBuffer];
		auto blit = [remap_command blitCommandEncoder];
		[blit fillBuffer:old.buffer range:NSMakeRange(old.offset,16) value:0x44];
		[blit fillBuffer:fresh.buffer range:NSMakeRange(fresh.offset,16) value:0x55];
		[blit endEncoding];
		[remap_command commit];
		[remap_command waitUntilCompleted];
		auto bytes = static_cast<uint8_t*>(backing.contents);
		if (remap_command.status != MTLCommandBufferStatusCompleted || bytes[8]!=0x44 || bytes[page+8]!=0x55) return 1;
		std::puts("Metal remap: old and new bindings wrote their respective backing pages");
		}
        if(!TestPatchBda(device,queue))return 1;
        if(ContainedGuestBackingEnabled()){
            // A broad allocation followed by its inner page must retain
            // one exact object, not a new aliased bytesNoCopy wrapper.
            auto backing=[device newBufferWithLength:4*page options:MTLResourceStorageModeShared];
            alias_base=(uint64_t)backing.contents;guest_page=0x1234000000ull;
            mapping_pages=3;backing_pages=4;backing_offset=0;
            auto& cache=MetalBufferManager::Instance();
            auto broad=cache.GetBufferForGuestRange(guest_page,3*page);
            auto inner=cache.GetBufferForGuestRange(guest_page+page+8,4);
            if(!broad.IsValid()||!inner.IsValid()||broad.buffer!=inner.buffer||
               inner.offset!=broad.offset+page+8||inner.size!=4||inner.gpu_addr!=broad.gpu_addr+page+8)return 1;
            // A changed mapping maps the same guest byte into another
            // physical page; actual GPU offsets must follow that mapping.
            backing_offset=page;
            auto remap=cache.GetBufferForGuestRange(guest_page+page+8,4);
            auto edge=cache.GetBufferForGuestRange(guest_page+2*page,8);
            if(!remap.IsValid()||remap.buffer!=broad.buffer||remap.offset!=2*page+8||
               !edge.IsValid()||edge.buffer==broad.buffer)return 1;
            // Test the actual GPU read/write relationship and no CPU
            // synchronization in between. The old broad buffer stays
            // retained, and the subrange must resolve correct bytes.
            auto dest=[device newBufferWithLength:8 options:MTLResourceStorageModeShared];
            for(unsigned trial=0;trial<64;++trial){
                auto cb=[queue commandBuffer];auto b1=[cb blitCommandEncoder];
                [b1 fillBuffer:broad.buffer range:NSMakeRange(page+8,4) value:uint8_t(trial)];
                [b1 fillBuffer:broad.buffer range:NSMakeRange(2*page+8,4) value:uint8_t(255-trial)];
                [b1 endEncoding];
                auto b2=[cb blitCommandEncoder];
                [b2 copyFromBuffer:inner.buffer sourceOffset:inner.offset toBuffer:dest destinationOffset:0 size:4];
                [b2 copyFromBuffer:remap.buffer sourceOffset:remap.offset toBuffer:dest destinationOffset:4 size:4];
                [b2 endEncoding];[cb commit];[cb waitUntilCompleted];
                const auto* result=(const uint8_t*)dest.contents;
                for(unsigned i=0;i<4;++i)if(result[i]!=trial||result[i+4]!=255-trial)return 1;
            }
            puts("PASS: contained stable backing, exact physical subrange/remap and 64/64 real GPU copy trials, no large canonical chunk");
            mapping_pages=1;backing_pages=2;alias_base=0;
        }
		id<MTLCommandBuffer> command = [queue commandBuffer];
		id<MTLBuffer> result = [device newBufferWithLength:192 options:MTLResourceStorageModeShared];
		const uint8_t values[] = {0x5a, 0xa5, 0x3c};
		for (unsigned i = 0; i < 3; ++i) {
			if (i == 2) ring.Reset();
			auto allocation = ring.Allocate(64, 16);
			if (!allocation.IsValid()) return 1;
			std::memset(allocation.cpu_addr, values[i], 64);
			id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
			[encoder copyFromBuffer:allocation.buffer sourceOffset:allocation.offset toBuffer:result destinationOffset:i * 64 size:64];
			[encoder endEncoding];
		}
		// Deliberately submit only after all CPU writes and the reset.
		[command commit];
		[command waitUntilCompleted];
		unsigned failures = command.status == MTLCommandBufferStatusError;
		for (unsigned i = 0; i < 3; ++i) {
			const auto* bytes = static_cast<const uint8_t*>(result.contents) + i * 64;
			for (unsigned j = 0; j < 64; ++j) if (bytes[j] != values[i]) { ++failures; break; }
		}
		std::printf("Transient buffer queued reads: 3 cases, %u failures\n", failures);

		// The guest reuses a 512-KiB upload ring before the queued GPU copy executes.
		// Verify the actual production snapshot at a nonzero buffer offset, including
		// survival of transient reset. Keep a live-read control to demonstrate reuse.
		constexpr size_t upload_bytes = 512 * 1024;
		constexpr size_t upload_offset = 256;
		id<MTLBuffer> upload = [device newBufferWithLength:upload_bytes + upload_offset options:MTLResourceStorageModeShared];
		id<MTLBuffer> readback = [device newBufferWithLength:2 * upload_bytes options:MTLResourceStorageModeShared];
		auto* source = static_cast<uint8_t*>(upload.contents) + upload_offset;
		for (size_t i = 0; i < upload_bytes; ++i) source[i] = static_cast<uint8_t>((i * 13 + i / 4096) & 255);
		MetalBufferAllocation input {upload, upload_offset, upload_bytes, source, upload.gpuAddress + upload_offset};
		auto& manager = MetalBufferManager::Instance();
		auto snapshot = manager.SnapshotReadOnly(input, upload_bytes);
		if (!snapshot.IsValid()) return 1;
		unsigned snapshot_failures = 0;
		if (manager.SnapshotReadOnly(input, upload_bytes + 1).IsValid()) ++snapshot_failures;
		if (manager.SnapshotReadOnly(input, 0).IsValid()) ++snapshot_failures;
		if (manager.SnapshotReadOnly({}, 16).IsValid()) ++snapshot_failures;
		auto bad_extent = input;
		bad_extent.offset = upload.length - 16;
		if (manager.SnapshotReadOnly(bad_extent, 32).IsValid()) ++snapshot_failures;
		bad_extent.offset = upload.length + 1;
		if (manager.SnapshotReadOnly(bad_extent, 16).IsValid()) ++snapshot_failures;
		id<MTLCommandBuffer> snapshot_command = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [snapshot_command blitCommandEncoder];
		[blit copyFromBuffer:snapshot.buffer sourceOffset:snapshot.offset toBuffer:readback destinationOffset:0 size:upload_bytes];
		[blit copyFromBuffer:upload sourceOffset:upload_offset toBuffer:readback destinationOffset:upload_bytes size:upload_bytes];
		[blit endEncoding];
		manager.ResetTransientBuffers();
		std::memset(source, 0xa7, upload_bytes);
		[snapshot_command commit];
		[snapshot_command waitUntilCompleted];
		if (snapshot_command.status == MTLCommandBufferStatusError) ++snapshot_failures;
		const auto* actual = static_cast<const uint8_t*>(readback.contents);
		for (size_t i = 0; i < upload_bytes; ++i) {
			if (actual[i] != static_cast<uint8_t>((i * 13 + i / 4096) & 255) || actual[upload_bytes + i] != 0xa7) {
				++snapshot_failures;
				break;
			}
		}
		std::printf("512-KiB CPU upload snapshot + live control, reset, 5 bounds checks: %u failures\n", snapshot_failures);
		failures += snapshot_failures;
		return failures ? 1 : 0;
	}
}
