#include "graphics/host_gpu/metal/metalEnv.h"
#include <chrono>
#include <mach/mach.h>
#include <mach/vm_map.h>
#include <cstdlib>
#include "graphics/host_gpu/metal/metalBuffer.h"
#include "graphics/host_gpu/metal/metalContext.h"
#include "common/logging/log.h"
#include "kernel/memory.h"
#include <limits>
#include <array>
#include <cstdio>
#import <dispatch/dispatch.h>

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <unistd.h>
#include <cstring>

namespace Libs::Graphics::Metal {

MetalBuffer::MetalBuffer() = default;

MetalBuffer::~MetalBuffer() {
	Release();
}

bool MetalBuffer::Allocate(size_t length, const char* label) {
	Release();
	if (length == 0) {
		return false;
	}

	@autoreleasepool {
		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device) {
			return false;
		}

		m_handle = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
		if (!m_handle) {
			LOGF_COLOR(Log::Color::BrightRed, "Metal: Failed to allocate shared UMA buffer of size %zu bytes\n", length);
			return false;
		}

		if (label) {
			m_handle.label = [NSString stringWithUTF8String:label];
		}

		m_contents = [m_handle contents];
		m_length = length;
		m_offset = 0;
		m_is_wrapped = false;

		if (@available(macOS 13.0, *)) {
			if ([device respondsToSelector:@selector(supportsFamily:)] && [device supportsFamily:MTLGPUFamilyMetal3]) {
				m_gpu_address = [m_handle gpuAddress];
			}
		}

		return true;
	}
}

bool MetalBuffer::WrapHostMemory(void* host_ptr, size_t length, const char* label) {
	Release();
	if (!host_ptr || length == 0) {
		return false;
	}

	@autoreleasepool {
		id<MTLDevice> device = MetalContext::Instance().GetDevice();
		if (!device) {
			return false;
		}

		const size_t page_size = static_cast<size_t>(getpagesize());
		const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(host_ptr);
		const uintptr_t page_aligned_addr = raw_addr & ~(page_size - 1);
		const size_t page_offset = raw_addr - page_aligned_addr;
		const size_t total_span = page_offset + length;
		const size_t aligned_length = (total_span + page_size - 1) & ~(page_size - 1);

		m_handle = [device newBufferWithBytesNoCopy:reinterpret_cast<void*>(page_aligned_addr)
		                                     length:aligned_length
		                                    options:MTLResourceStorageModeShared
		                                deallocator:nil];

		if (!m_handle) {
			LOGF_COLOR(Log::Color::BrightRed,
			           "Metal: Failed to wrap host memory at %p (length: %zu, aligned: %zu)\n",
			           host_ptr, length, aligned_length);
			return false;
		}

		// KYTY_MTL_FAULT_INFO=1: report the host protection of the wrapped range (write tracking uses mprotect).
		if (KYTY_ENV("KYTY_MTL_FAULT_INFO") != nullptr) {
			static std::atomic<uint32_t> s_prot_log {0};
			if (s_prot_log.fetch_add(1) < 40) {
				vm_address_t addr = static_cast<vm_address_t>(page_aligned_addr);
				vm_size_t vsize = 0;
				vm_region_basic_info_data_64_t info {};
				mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
				mach_port_t object = 0;
				kern_return_t kr = vm_region_64(mach_task_self(), &addr, &vsize, VM_REGION_BASIC_INFO_64,
				                                reinterpret_cast<vm_region_info_t>(&info), &count, &object);
				std::fprintf(stderr, "[WrapProt] %s page=0x%llx len=%zu kr=%d prot=%d max=%d region=0x%llx+%llu\n",
				             label, (unsigned long long)page_aligned_addr, aligned_length, kr, info.protection,
				             info.max_protection, (unsigned long long)addr, (unsigned long long)vsize);
			}
		}

		if (label) {
			m_handle.label = [NSString stringWithUTF8String:label];
		}

		m_contents = host_ptr;
		m_length = length;
		m_offset = page_offset;
		m_is_wrapped = true;

		if (@available(macOS 13.0, *)) {
			if ([device respondsToSelector:@selector(supportsFamily:)] && [device supportsFamily:MTLGPUFamilyMetal3]) {
				m_gpu_address = [m_handle gpuAddress] + page_offset;
			}
		}

		return true;
	}
}

void MetalBuffer::Release() {
	@autoreleasepool {
		m_handle = nil;
		m_contents = nullptr;
		m_length = 0;
		m_offset = 0;
		m_gpu_address = 0;
		m_is_wrapped = false;
	}
}

void MetalBuffer::Write(const void* data, size_t size, size_t dest_offset) {
	if (!m_contents || !data || size == 0 || (dest_offset + size > m_length)) {
		return;
	}
	uint8_t* dst = static_cast<uint8_t*>(m_contents) + dest_offset;
	std::memcpy(dst, data, size);
}

id<MTLTexture> MetalBuffer::CreateTextureView(MTLTextureDescriptor* desc,
                                              NSUInteger offset,
                                              NSUInteger bytes_per_row) {
	if (!m_handle || !desc) {
		return nil;
	}
	@autoreleasepool {
		return [m_handle newTextureWithDescriptor:desc
		                                   offset:(m_offset + offset)
		                              bytesPerRow:bytes_per_row];
	}
}

MetalDynamicRingBuffer::MetalDynamicRingBuffer(size_t capacity)
    : m_capacity(capacity), m_head(0) {}

MetalDynamicRingBuffer::~MetalDynamicRingBuffer() {
	Shutdown();
}

bool MetalDynamicRingBuffer::Initialize() {
	std::lock_guard lock(m_mutex);
	m_head = 0;
	return m_buffer.Allocate(m_capacity, "DynamicRingBuffer");
}

void MetalDynamicRingBuffer::Shutdown() {
	std::lock_guard lock(m_mutex);
	m_buffer.Release();
	m_head = 0;
}

MetalBufferAllocation MetalDynamicRingBuffer::Allocate(size_t size, size_t alignment) {
	std::lock_guard lock(m_mutex);
	if (!m_buffer.IsValid() || size == 0) {
		return {};
	}

	size_t aligned_head = (m_head + alignment - 1) & ~(alignment - 1);
	if (size > m_capacity) {
		LOGF_COLOR(Log::Color::BrightRed, "Metal: Dynamic ring buffer overflow! Requested %zu bytes\n", size);
		return {};
	}
	if (aligned_head > m_capacity - size) {
		// Encoded commands can still read the old allocation. Never overwrite its
		// beginning: Metal's retained command buffers keep that backing alive until
		// completion, including indirect references declared with useResource.
		if (!m_buffer.Allocate(m_capacity, "DynamicRingBuffer")) return {};
		aligned_head = 0;
	}

	m_head = aligned_head + size;

	MetalBufferAllocation alloc {};
	alloc.buffer = m_buffer.GetHandle();
	alloc.offset = m_buffer.GetOffset() + aligned_head;
	alloc.size = size;
	alloc.cpu_addr = static_cast<uint8_t*>(m_buffer.GetContents()) + aligned_head;
	alloc.gpu_addr = m_buffer.GetGpuAddress() ? (m_buffer.GetGpuAddress() + aligned_head) : 0;
	return alloc;
}

void MetalDynamicRingBuffer::Reset() {
	std::lock_guard lock(m_mutex);
	// Reset does not imply that all previously encoded GPU work has completed.
	m_buffer.Allocate(m_capacity, "DynamicRingBuffer");
	m_head = 0;
}

MetalBufferManager& MetalBufferManager::Instance() {
	static MetalBufferManager manager;
	return manager;
}

MetalBufferManager::MetalBufferManager() {
	m_page_size = static_cast<size_t>(getpagesize());
	m_dynamic_ring = std::make_unique<MetalDynamicRingBuffer>(32 * 1024 * 1024); // 32 MB ring buffer
	m_dynamic_ring->Initialize();
}

MetalBufferManager::~MetalBufferManager() {
	ClearCache();
}

bool CanonicalGuestBackingEnabled(){
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_CANONICAL_BACKING");return v&&v[0]=='1';}();
    return enabled;
}

bool ContainedGuestBackingEnabled(){
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_CONTAINED_BACKING");return v&&v[0]=='1';}();
    return enabled;
}

std::shared_ptr<MetalBuffer> MetalBufferManager::CanonicalChunkLocked(uint64_t base,uint64_t capacity,uint64_t chunk){
    if(!base || !capacity || (base&(m_page_size-1)) || (capacity&(m_page_size-1)) ||
       capacity>UINT64_MAX-base || chunk>=(capacity-1)/CanonicalBackingChunkBytes+1)return {};
    const uint64_t start=chunk*CanonicalBackingChunkBytes;
    const uint64_t bytes=std::min(CanonicalBackingChunkBytes,capacity-start);
    if(m_canonical_base!=base || m_canonical_capacity!=capacity){
        m_canonical_chunks.clear();m_canonical_base=base;m_canonical_capacity=capacity;
    }
    if(auto it=m_canonical_chunks.find(chunk);it!=m_canonical_chunks.end())return it->second;
    if(bytes>MetalContext::Instance().GetDevice().maxBufferLength)return {};
    auto buffer=std::make_shared<MetalBuffer>();
    if(!buffer->WrapHostMemory(reinterpret_cast<void*>(base+start),bytes,"GuestAddressBacking") ||
       !buffer->GetGpuAddress() || buffer->GetOffset()!=0)return {};
    m_canonical_chunks.emplace(chunk,buffer);
    if(m_canonical_chunks.size()<=4 || m_canonical_chunks.size()%32==0)
        std::fprintf(stderr,"[CanonicalBacking] chunks=%zu new=%llu bytes=%llu\n",
            m_canonical_chunks.size(),(unsigned long long)chunk,(unsigned long long)bytes);
    return buffer;
}

id<MTLBuffer> MetalBufferManager::AcquireCanonicalBackingChunk(uint64_t base,uint64_t capacity,uint64_t chunk){
    if(!CanonicalGuestBackingEnabled())return nil;
    std::lock_guard lock(m_cache_mutex);
    const auto buffer=CanonicalChunkLocked(base,capacity,chunk);
    return buffer?buffer->GetHandle():nil;
}

void MetalBufferManager::CacheStats(size_t* count, uint64_t* bytes) {
	std::lock_guard lock(m_cache_mutex);
	*count = m_page_cache.size()+m_canonical_chunks.size();
	uint64_t total = 0;
	for (const auto& [addr, e]: m_page_cache) total += e.buffer->GetLength();
    for(const auto& [chunk,buffer]:m_canonical_chunks)total+=buffer->GetLength();
	*bytes = total;
}

MetalBufferAllocation MetalBufferManager::GetBufferForGuestRange(uint64_t vaddr, size_t size) {
    return GetBufferForGuestRangeInternal(vaddr,size,false);
}
MetalBufferAllocation MetalBufferManager::GetStableIndexBuffer(uint64_t vaddr,size_t size) {
    return GetBufferForGuestRangeInternal(vaddr,size,true);
}
MetalBufferAllocation MetalBufferManager::GetBufferForGuestRangeInternal(uint64_t vaddr,size_t size,bool index_stable) {
	if (vaddr == 0 || size == 0) {
		return {};
	}

	const uint64_t page_aligned = vaddr & ~(static_cast<uint64_t>(m_page_size) - 1);
	const uint64_t offset_in_page = vaddr - page_aligned;
	if (size > std::numeric_limits<uint64_t>::max() - vaddr ||
	    size > std::numeric_limits<uint64_t>::max() - offset_in_page - (m_page_size - 1)) return {};
	const uint64_t total_bytes = offset_in_page + size;
	const uint64_t aligned_size = (total_bytes + m_page_size - 1) & ~(static_cast<uint64_t>(m_page_size) - 1);

	std::lock_guard lock(m_cache_mutex);
	const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
	// Wrappers nobody looked up for KYTY_PAGE_CACHE_EVICT_S seconds (opt-in, e.g. 30; unset or 0 keeps all) are released, swept every 2 s: the cache
	// kept one wrapper per guest page range the game ever bound (26k wrappers, 8+ GB of wired views after a menu tour and a match).
	// A wrapper is rebuilt on the next lookup; textures made from one keep their own reference to it.
	static const int64_t s_evict_ms = [] {
		const char* v = std::getenv("KYTY_PAGE_CACHE_EVICT_S");
		return (v != nullptr ? std::strtoll(v, nullptr, 10) : 0ll) * 1000ll;
	}();
	if (s_evict_ms > 0 && now_ms - m_page_cache_swept_ms >= 2000) {
		m_page_cache_swept_ms = now_ms;
		for (auto e = m_page_cache.begin(); e != m_page_cache.end();) {
			if (now_ms - e->second.used_ms > s_evict_ms) {
                m_page_starts.erase(e->first);e=m_page_cache.erase(e);
            }else ++e;
		}
	}
	// Cache only wrappers of a stable backing alias. Guest virtual pages can be
	// remapped while previously encoded Metal commands still retain their buffer.
	uint64_t base = 0, capacity = 0, offset = 0;
	const bool stable = LibKernel::Memory::GetGuestBackingAlias(&base, &capacity) &&
	                    LibKernel::Memory::TryGetGuestBackingOffset(page_aligned, aligned_size, &offset) &&
	                    offset <= capacity && aligned_size <= capacity - offset;
    if(index_stable && (!stable || base>UINT64_MAX-offset ||
        base+offset>UINT64_MAX-aligned_size))return {};
    if(CanonicalGuestBackingEnabled()){
        if(stable){
            const uint64_t chunk=offset/CanonicalBackingChunkBytes;
            const uint64_t in_chunk=offset%CanonicalBackingChunkBytes+offset_in_page;
            // Never widen the guest descriptor, cross a chunk, or admit an
            // unmapped span just because a larger physical wrapper exists.
            if(in_chunk<CanonicalBackingChunkBytes && size<=CanonicalBackingChunkBytes-in_chunk){
                if(auto cached=CanonicalChunkLocked(base,capacity,chunk)){
                    if(in_chunk<=cached->GetLength() && size<=cached->GetLength()-in_chunk){
                        ++m_canonical_hits;
                        if(m_canonical_hits<=4 || m_canonical_hits%100000==0)
                            std::fprintf(stderr,"[CanonicalBacking] bindings=%llu cross=%llu fallback=%llu chunks=%zu\n",
                              (unsigned long long)m_canonical_hits,(unsigned long long)m_canonical_cross,
                              (unsigned long long)m_canonical_fallback,m_canonical_chunks.size());
                        return {cached->GetHandle(),in_chunk,size,reinterpret_cast<void*>(vaddr),cached->GetGpuAddress()+in_chunk};
                    }
                }
                ++m_canonical_fallback;
            }else ++m_canonical_cross;
        }else ++m_canonical_fallback;
    }
	const uint64_t host_page = stable ? base + offset : page_aligned;
	auto it = stable ? m_page_cache.find(host_page) : m_page_cache.end();
	if (it != m_page_cache.end()) {
		it->second.used_ms = now_ms;
		const auto& cached = it->second.buffer;
		if (cached->GetLength() >= total_bytes) {
			MetalBufferAllocation alloc {};
			alloc.buffer = cached->GetHandle();
			alloc.offset = cached->GetOffset() + offset_in_page;
			alloc.size = size;
			alloc.cpu_addr = reinterpret_cast<void*>(vaddr);
			alloc.gpu_addr = cached->GetGpuAddress() ? (cached->GetGpuAddress() + offset_in_page) : 0;
			return alloc;
		}
	}

    if(stable && ContainedGuestBackingEnabled()){
        // A previous allocation can cover this physical subrange even
        // when it started on a different page. Never widen a guest span,
        // reuse a noncontiguous mapping, or replace a live GPU wrapper.
        // The bounded search is an optimization: a miss keeps legacy behavior.
        auto candidate=m_page_starts.upper_bound(host_page);
        for(unsigned inspected=0;candidate!=m_page_starts.begin() && inspected<16;++inspected){
            --candidate;
            auto found=m_page_cache.find(*candidate);
            if(found==m_page_cache.end())continue;
            const auto& wrapper=found->second.buffer;
            const uint64_t delta=host_page-*candidate;
            if(delta>UINT64_MAX-offset_in_page)continue;
            const auto start=delta+offset_in_page;
            if(start>wrapper->GetLength()||size>wrapper->GetLength()-start)continue;
            // Check the entire logical mapping using the same stable
            // physical store already proved above, plus real object length.
            if(wrapper->GetOffset()>wrapper->GetHandle().length ||
               start>wrapper->GetHandle().length-wrapper->GetOffset() ||
               size>wrapper->GetHandle().length-wrapper->GetOffset()-start)continue;
            found->second.used_ms=now_ms;
            ++m_contained_hits;
            if(m_contained_hits<=5||m_contained_hits%65536==0)
                std::fprintf(stderr,"[ContainedBacking] hits=%llu misses=%llu starts=%zu\n",
                    (unsigned long long)m_contained_hits,(unsigned long long)m_contained_misses,m_page_starts.size());
            return {wrapper->GetHandle(),wrapper->GetOffset()+start,size,reinterpret_cast<void*>(vaddr),
                wrapper->GetGpuAddress()?wrapper->GetGpuAddress()+start:0};
        }
        ++m_contained_misses;
    }
    if(index_stable){
        constexpr uint64_t max_bytes=128ull<<20,max_objects=512;
        // Never grow/replace a common wrapper just for an index binding.
        // Bound additional wired memory; retain original fallback.
        if(it!=m_page_cache.end() || m_index_inserted>=max_objects ||
           aligned_size>max_bytes-m_index_inserted_bytes)return {};
    }
	auto buf = std::make_shared<MetalBuffer>();
	if (!buf->WrapHostMemory(reinterpret_cast<void*>(host_page), aligned_size, "GuestMemoryUMA")) {
		return {};
	}

	if (stable) {
        m_page_cache[host_page] = {buf, now_ms};
        if(ContainedGuestBackingEnabled())m_page_starts.insert(host_page);
        if(index_stable){++m_index_inserted;m_index_inserted_bytes+=aligned_size;}
    }

	MetalBufferAllocation alloc {};
	alloc.buffer = buf->GetHandle();
	alloc.offset = buf->GetOffset() + offset_in_page;
	alloc.size = size;
	alloc.cpu_addr = reinterpret_cast<void*>(vaddr);
	alloc.gpu_addr = buf->GetGpuAddress() ? (buf->GetGpuAddress() + offset_in_page) : 0;
	return alloc;
}

void MetalBufferManager::PrepareStableRanges(std::span<const GuestRange> ranges) {
    static const bool enabled=[] {const char* v=KYTY_ENV("KYTY_METAL_PARALLEL_RESOURCES");return v&&v[0]=='1';}();
    // In canonical mode, avoid manufacturing page wrappers that direct
    // binding won't use. The existing BDA table creates shared chunks.
    if(!enabled || CanonicalGuestBackingEnabled() || ranges.size()<2)return;
    uint64_t base=0,capacity=0;
    if(!LibKernel::Memory::GetGuestBackingAlias(&base,&capacity))return;
    struct Job{uint64_t page=0;size_t length=0;std::shared_ptr<MetalBuffer> buffer;};
    std::array<Job,16> jobs{};
    size_t count=0,total=0;
    constexpr size_t budget=128u<<20;
    // A hint miss is never a correctness failure. Avoid repeating physical
    // lookups for the same hot ranges; actual binding still validates them.
    struct Recent{uint64_t address=0;size_t size=0;};
    static thread_local std::array<Recent,4096> recent{};
    for(const auto& r:ranges){
        if(!r.address||!r.size||r.size>budget || r.size>UINT64_MAX-r.address)continue;
        auto& hint=recent[((r.address>>4)^(r.address>>19)^r.size)%recent.size()];
        if(hint.address==r.address && hint.size==r.size)continue;
        hint={r.address,r.size};
        const uint64_t page=r.address&~(uint64_t(m_page_size)-1);
        const size_t offset=r.address-page;
        const size_t length=(offset+r.size+m_page_size-1)&~(m_page_size-1);
        uint64_t physical=0;
        if(!LibKernel::Memory::TryGetGuestBackingOffset(page,length,&physical) ||
            physical>capacity || length>capacity-physical || base>UINT64_MAX-physical)continue;
        const auto host=base+physical;
        {
            std::lock_guard lock(m_cache_mutex);
            auto it=m_page_cache.find(host);
            if(it!=m_page_cache.end()&&it->second.buffer->GetLength()>=offset+r.size)continue;
        }
        size_t i=0;for(;i<count;++i)if(jobs[i].page==host)break;
        if(i<count){
            if(length>jobs[i].length && length-jobs[i].length<=budget-total){
                total+=length-jobs[i].length;jobs[i].length=length;
            }
            continue;
        }
        if(count==jobs.size()||length>budget-total)continue;
        jobs[count++]={host,length,{}};total+=length;
    }
    // Warm hits and lone misses follow the original path. Dispatching a
    // job for every already-cached buffer is counterproductive.
    if(count<2)return;
    auto* work=jobs.data();
    dispatch_apply(count,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){
        @autoreleasepool {
            auto buffer=std::make_shared<MetalBuffer>();
            if(buffer->WrapHostMemory(reinterpret_cast<void*>(work[i].page),work[i].length,"GuestMemoryUMA"))
                work[i].buffer=std::move(buffer);
        }
    });
    const auto now_ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    size_t inserted=0;
    {
        std::lock_guard lock(m_cache_mutex);
        for(size_t i=0;i<count;++i)if(jobs[i].buffer){
            auto it=m_page_cache.find(jobs[i].page);
            if(it!=m_page_cache.end()&&it->second.buffer->GetLength()>=jobs[i].length)continue;
            m_page_cache[jobs[i].page]={std::move(jobs[i].buffer),now_ms};
            if(ContainedGuestBackingEnabled())m_page_starts.insert(jobs[i].page);
            ++inserted;
        }
    }
    // Actual binding still resolves the live guest mapping with the
    // original GetBufferForGuestRange; a changed mapping cannot use a
    // stale predicted physical key. No CPU guest snapshot in workers.
    static uint64_t batches=0,prepared=0;
    prepared+=inserted;
    if(++batches<=5||batches%512==0)
        std::fprintf(stderr,"[ParallelResources] batches=%llu prepared=%llu last=%zu bytes=%zu\n",
            (unsigned long long)batches,(unsigned long long)prepared,inserted,total);
}

MetalBufferAllocation MetalBufferManager::AllocateDynamic(size_t size, size_t alignment) {
	if (!m_dynamic_ring) {
		return {};
	}
	return m_dynamic_ring->Allocate(size, alignment);
}

void MetalBufferManager::ResetTransientBuffers() {
	if (m_dynamic_ring) {
		m_dynamic_ring->Reset();
	}
}

MetalBufferAllocation MetalBufferManager::SnapshotReadOnly(const MetalBufferAllocation& src, size_t size) {
	if (!src.IsValid() || size == 0 || size > src.size || src.offset > src.buffer.length ||
	    size > src.buffer.length - src.offset || src.buffer.contents == nullptr) {
		return {};
	}
	auto copy = AllocateDynamic(size, 16);
	if (!copy.IsValid() || copy.cpu_addr == nullptr) return {};
	std::memcpy(copy.cpu_addr, static_cast<const uint8_t*>(src.buffer.contents) + src.offset, size);
	return copy;
}

void MetalBufferManager::ClearCache() {
	std::lock_guard lock(m_cache_mutex);
	m_page_cache.clear();
    m_page_starts.clear();
    m_canonical_chunks.clear();m_canonical_base=m_canonical_capacity=0;
	if (m_dynamic_ring) {
		m_dynamic_ring->Shutdown();
	}
}

} // namespace Libs::Graphics::Metal
