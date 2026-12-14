#include "graphics/host_gpu/metal/metalShaderCache.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/metal/metalEnv.h"
#include "graphics/host_gpu/metal/metalShader.h"
#include "graphics/host_gpu/metal/metalCompileStatus.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <type_traits>
#include <fstream>
#include <charconv>
#include <string_view>
#include <pthread.h>
#include <sys/sysctl.h>
#include <xxhash.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace Libs::Graphics::Metal {

namespace {

constexpr uint32_t kJournalMagic   = 0x4A54594Bu; // "KYTJ"
constexpr uint32_t kJournalVersion = 2u;
constexpr size_t kMaxJournalRecords=32768;

enum class JournalRecordKind : uint8_t {
	Compute = 1,
	Render  = 2,
};

struct SerializedColorAttachment {
	uint32_t pixel_format     = 0;
	uint8_t  blending_enabled = 0;
	uint8_t  reserved[3]      = {};
	uint32_t write_mask       = 0;
	uint32_t src_rgb          = 0;
	uint32_t dst_rgb          = 0;
	uint32_t rgb_op           = 0;
	uint32_t src_alpha        = 0;
	uint32_t dst_alpha        = 0;
	uint32_t alpha_op         = 0;
};

struct SerializedRenderRecord {
	uint64_t                  vs_hash            = 0;
	uint64_t                  fs_hash            = 0;
	uint32_t                  color_target_count = 0;
	uint32_t                  depth_format       = 0;
	uint32_t                  stencil_format     = 0;
	uint32_t                  sample_count       = 1;
	uint32_t                  primitive_type     = 0;
	uint32_t                  mesh_threads       = 0;
    uint32_t                  tess_topology       = 3;
    uint32_t                  tess_partitioning   = 2;
    uint32_t                  reserved           = 0;
	SerializedColorAttachment color_targets[8]   = {};
    uint32_t                  tail_reserved      = 0; // Explicitly occupy v2 ABI tail padding.
};
static_assert(sizeof(SerializedColorAttachment)==36);
static_assert(sizeof(SerializedRenderRecord)==344);
static_assert(offsetof(SerializedRenderRecord,tail_reserved)==340);
static_assert(std::has_unique_object_representations_v<SerializedRenderRecord>);

SerializedRenderRecord SerializeRenderKey(const MetalRenderPipelineKey& key) {
	SerializedRenderRecord rec {};
	rec.vs_hash            = key.vs_hash;
	rec.fs_hash            = key.fs_hash;
	rec.color_target_count = key.color_target_count;
	rec.depth_format       = static_cast<uint32_t>(key.depth_format);
	rec.stencil_format     = static_cast<uint32_t>(key.stencil_format);
	rec.sample_count       = key.sample_count;
	rec.primitive_type     = key.primitive_type;
    rec.mesh_threads=key.mesh_threads;rec.tess_topology=key.tess_topology;rec.tess_partitioning=key.tess_partitioning;
	for (uint32_t i = 0; i < 8u; ++i) {
		const auto& src      = key.color_targets[i];
		auto&       dst      = rec.color_targets[i];
		dst.pixel_format     = static_cast<uint32_t>(src.pixel_format);
		dst.blending_enabled = src.blending_enabled ? 1u : 0u;
		dst.write_mask       = static_cast<uint32_t>(src.write_mask);
		dst.src_rgb          = static_cast<uint32_t>(src.src_rgb);
		dst.dst_rgb          = static_cast<uint32_t>(src.dst_rgb);
		dst.rgb_op           = static_cast<uint32_t>(src.rgb_op);
		dst.src_alpha        = static_cast<uint32_t>(src.src_alpha);
		dst.dst_alpha        = static_cast<uint32_t>(src.dst_alpha);
		dst.alpha_op         = static_cast<uint32_t>(src.alpha_op);
	}
    return rec;
}
uint64_t DemandToken(uint64_t cs) {return XXH3_64bits_withSeed(&cs,sizeof(cs),0x43532d44454d414eull);}
uint64_t DemandToken(const MetalRenderPipelineKey& key) {
    auto rec=SerializeRenderKey(key);
    // Equality ignores inactive attachment slots. Canonicalize them here.
    for(size_t i=std::min<size_t>(key.color_target_count,8);i<8;++i)rec.color_targets[i]={};
    return XXH3_64bits_withSeed(&rec,sizeof(rec),0x52502d44454d414eull);
}
// Generated offline from exact native capture replays. Only a prewarm
// hint, never a shader alias or a recorded game demand. Invalid or
// ambiguous files fail closed. Actual CompileMslToFunction still verifies
// the complete emitted input digest and exact native key at use.
std::unordered_map<uint64_t,uint64_t> ReadFragmentPredictions() {
    const char* path=KYTY_ENV("KYTY_METAL_FRAGMENT_PREDICTIONS");
    if(!path || !*path)return {};
    std::error_code ec;const auto bytes=std::filesystem::file_size(path,ec);
    if(ec || bytes>128*1024)return {};
    std::ifstream file(path);std::string line;
    if(!std::getline(file,line) || line!="KYEZ1")return {};
    std::unordered_map<uint64_t,uint64_t> pairs;
    auto parse=[](std::string_view v,uint64_t& value){
        if(v.size()!=16)return false;
        auto r=std::from_chars(v.data(),v.data()+v.size(),value,16);
        return r.ec==std::errc{} && r.ptr==v.data()+v.size() && value;
    };
    while(std::getline(file,line)) {
        uint64_t old=0,updated=0;
        if(line.size()!=33 || line[16]!=' ' ||
           !parse(std::string_view(line).substr(0,16),old) ||
           !parse(std::string_view(line).substr(17),updated) ||
           old==updated || pairs.size()>=2048)return {};
        auto [it,inserted]=pairs.try_emplace(old,updated);
        if(!inserted && it->second!=updated)return {};
    }
    return pairs;
}

constexpr uint64_t kDemandMagic=0x31444e4d444b5954ull; // versioned hints, not pipeline identity
struct DemandRecord {uint64_t token,check;};
uint64_t DemandChecksum(uint64_t token){return XXH3_64bits_withSeed(&token,sizeof(token),kDemandMagic);}
std::vector<uint64_t> ReadDemandTrace(const std::filesystem::path& path) {
    std::vector<uint64_t> result;std::unordered_set<uint64_t> seen;
    auto* f=std::fopen(path.c_str(),"rb");if(!f)return result;
    uint64_t magic=0;if(std::fread(&magic,sizeof(magic),1,f)==1 && magic==kDemandMagic) {
        DemandRecord rec{};size_t records=0;
        while(records++<kMaxJournalRecords && std::fread(&rec,sizeof(rec),1,f)==1) {
            if(rec.check!=DemandChecksum(rec.token))break;
            if(seen.insert(rec.token).second)result.push_back(rec.token);
        }
    }
    std::fclose(f);return result;
}

// Atomic sidecar replacement; existing checksummed trace remains intact
// if disk I/O fails. This file only affects speculative ordering.
bool WriteDemandCoverage(const std::filesystem::path& path,const std::vector<uint64_t>& tokens) {
    auto tmp=path;tmp+=".tmp";
    auto* f=std::fopen(tmp.c_str(),"wb");if(!f)return false;
    bool ok=std::fwrite(&kDemandMagic,sizeof(kDemandMagic),1,f)==1;
    for(const auto token:tokens) {
        if(!ok)break;
        const DemandRecord rec{token,DemandChecksum(token)};
        ok=std::fwrite(&rec,sizeof(rec),1,f)==1;
    }
    if(std::fclose(f)!=0)ok=false;
    std::error_code ec;
    if(ok){std::filesystem::rename(tmp,path,ec);ok=!ec;}
    if(!ok)std::filesystem::remove(tmp,ec);
    return ok;
}

uint64_t ComputeDeviceFingerprint(id<MTLDevice> device) {
	std::string seed = "kyty-fast-metal-v1|";
	if (device != nil && device.name != nil) {
		seed.append(device.name.UTF8String);
	}
	seed.push_back('|');
	char   os_ver[128] = {};
	size_t os_len      = sizeof(os_ver);
	if (sysctlbyname("kern.osversion", os_ver, &os_len, nullptr, 0) == 0 && os_len > 0) {
		seed.append(os_ver, strnlen(os_ver, sizeof(os_ver)));
	}
	return XXH3_64bits(seed.data(), seed.size());
}

size_t DefaultCompileThreadCount() {
	if (const char* env = KYTY_ENV("KYTY_METAL_COMPILE_THREADS")) {
		const int parsed = std::atoi(env);
		if (parsed > 0) {
			return static_cast<size_t>(std::clamp(parsed, 1, 64));
		}
	}
	const unsigned hw = std::thread::hardware_concurrency();
	if (hw == 0) {
		return 2;
	}
	return static_cast<size_t>(std::clamp(hw, 1u, 64u));
}

bool EnsureJournalHeader(std::FILE* file) {
	if (file == nullptr) {
		return false;
	}
	std::fseek(file, 0, SEEK_END);
	if (std::ftell(file) == 0) {
		const uint32_t header[2] = {kJournalMagic, kJournalVersion};
		if (std::fwrite(header, sizeof(uint32_t), 2, file) != 2) {
			return false;
		}
	}
	return true;
}

} // namespace

MetalCompilePool& MetalCompilePool::Instance() {
	static auto* instance = new MetalCompilePool();
	return *instance;
}

MetalCompilePool::~MetalCompilePool() { Stop(); }

void MetalCompilePool::Start(size_t worker_count) {
	std::lock_guard<std::mutex> lock(m_mutex);
	if (!m_workers.empty()) {
		return;
	}
	m_stopping        = false;
	const size_t n    = worker_count > 0 ? worker_count : DefaultCompileThreadCount();
    std::fprintf(stderr,"[MetalCompilePool] workers=%zu\n",n);
	m_workers.reserve(n);
	for (size_t i = 0; i < n; ++i) {
		m_workers.emplace_back([this]() { WorkerLoop(); });
	}
}

void MetalCompilePool::Stop() {
	std::vector<std::thread> to_join;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_workers.empty()) {
			return;
		}
		m_stopping = true;
		m_queue.clear();
		to_join.swap(m_workers);
	}
	m_cv.notify_all();
	for (auto& t: to_join) {
		if (t.joinable()) {
			t.join();
		}
	}
}

void MetalCompilePool::WaitIdle() {
	std::unique_lock<std::mutex> lock(m_mutex);
	m_idle_cv.wait(lock, [this]() { return m_queue.empty() && m_active == 0; });
}

void MetalCompilePool::Enqueue(std::function<void()> task) {
	if (!task) {
		return;
	}
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_workers.empty()) {
			m_stopping     = false;
			const size_t n = DefaultCompileThreadCount();
            std::fprintf(stderr,"[MetalCompilePool] workers=%zu\n",n);
			m_workers.reserve(n);
			for (size_t i = 0; i < n; ++i) {
				m_workers.emplace_back([this]() { WorkerLoop(); });
			}
		}
		if (m_stopping) {
			return;
		}
		m_queue.push_back(std::move(task));
	}
	m_cv.notify_one();
}

void MetalCompilePool::WorkerLoop() {
	for (;;) {
		std::function<void()> task;
		{
			std::unique_lock<std::mutex> lock(m_mutex);
			m_cv.wait(lock, [this]() { return m_stopping || !m_queue.empty(); });
			if (m_stopping && m_queue.empty()) {
				return;
			}
			task = std::move(m_queue.front());
			m_queue.pop_front();
			++m_active;
		}
		@autoreleasepool {
			task();
		}
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			--m_active;
			if (m_queue.empty() && m_active == 0) {
				m_idle_cv.notify_all();
			}
		}
	}
}

MetalBinaryCache& MetalBinaryCache::Instance() {
	static auto* instance = new MetalBinaryCache();
	return *instance;
}

MetalBinaryCache::~MetalBinaryCache() { Shutdown(); }

bool MetalBinaryCache::Initialize(id<MTLDevice> device, const std::string& cache_root, bool enable_archive) {
    enable_archive=enable_archive && KYTY_ENV("KYTY_METAL_NO_BINARY_ARCHIVE")==nullptr;
	if (device == nil) {
		return false;
	}

    StopPrewarmAhead();
    EndDemandTrace();
	std::lock_guard<std::mutex> lock(m_mutex);
	if (m_device == device && m_enabled.load(std::memory_order_relaxed) && cache_root.empty()) {
		return true;
	}
	if (m_archive != nil && m_archive_dirty) {
		SerializeArchiveLocked();
	}

	m_stats.archive_adds.store(0, std::memory_order_relaxed);
	m_stats.msl_disk_hits.store(0, std::memory_order_relaxed);
	m_stats.msl_disk_writes.store(0, std::memory_order_relaxed);
	m_stats.journal_entries_loaded.store(0, std::memory_order_relaxed);
	m_stats.journal_entries_written.store(0, std::memory_order_relaxed);
	m_stats.prewarmed_pipelines.store(0, std::memory_order_relaxed);
	m_loaded_compute_hashes.clear();
    m_loaded_order.clear();
	m_loaded_render_keys.clear();
	m_recorded_compute_hashes.clear();
	m_recorded_render_keys.clear();
	m_archive_dirty        = false;
	m_pending_archive_adds = 0;
	m_last_flush_time      = std::chrono::steady_clock::now();
	m_flush_scheduled.store(false, std::memory_order_relaxed);
	m_archive              = nil;
	m_device               = device;

	std::filesystem::path root_path;
	if (!cache_root.empty()) {
		root_path = cache_root;
	} else if (const char* env_dir = KYTY_ENV("KYTY_METAL_CACHE_DIR");
	           env_dir != nullptr && env_dir[0] != '\0') {
		root_path = env_dir;
	} else {
		root_path = "_PipelineCache/metal_fast";
	}

	const uint64_t fp = ComputeDeviceFingerprint(device);
	char           fp_hex[32];
	std::snprintf(fp_hex, sizeof(fp_hex), "%016llx", static_cast<unsigned long long>(fp));
	m_cache_dir    = root_path / fp_hex;
	m_msl_dir      = m_cache_dir / "msl";
	m_archive_path = m_cache_dir / "archive.metallib";
	// Do not import the v1 records: they lack exact mesh and tessellation state.
    std::string tag="native";
    if(const char* requested=KYTY_ENV("KYTY_METAL_PIPELINE_JOURNAL_TAG")) {
        const std::string v=requested;
        if(!v.empty() && v.size()<=64 && std::all_of(v.begin(),v.end(),[](char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='-'||c=='_';}))tag=v;
    }
    m_journal_path = m_cache_dir / ("pipelines-v2-"+tag+".journal");

	std::error_code ec;
	std::filesystem::create_directories(m_msl_dir, ec);
	if (ec) {
		LOGF("MetalBinaryCache: failed to create %s: %s\n", m_cache_dir.c_str(), ec.message().c_str());
		m_enabled.store(false, std::memory_order_release);
		return false;
	}

	// Read a separately verified artifact only. Never record or serialize
    // this archive from a game process. A missing file is an ordinary miss.
    m_read_only=false;
    const char* verified=KYTY_ENV("KYTY_METAL_READONLY_ARCHIVE");
    if(verified && *verified && !enable_archive && !KYTY_ENV("KYTY_METAL_NO_BINARY_ARCHIVE")) @autoreleasepool {
        auto path=m_journal_path;
        path+=".verified.metallib";
#ifdef PROSPERO_OFFLINE_ARCHIVE
        path=verified; // candidate has not been published yet
#endif
        if(std::filesystem::is_regular_file(path,ec)) {
            auto descriptor=[MTLBinaryArchiveDescriptor new];
            descriptor.url=[NSURL fileURLWithPath:@(path.c_str())];
            NSError* err=nil;
            m_archive=[device newBinaryArchiveWithDescriptor:descriptor error:&err];
            m_read_only=m_archive!=nil;
            std::fprintf(stderr,"[VerifiedArchive] loaded=%u %s\n",unsigned(m_read_only),
                         err?err.localizedDescription.UTF8String:"");
        }
    }
    if(enable_archive) @autoreleasepool {
		MTLBinaryArchiveDescriptor* bin_desc = [[MTLBinaryArchiveDescriptor alloc] init];
		if (std::filesystem::exists(m_archive_path, ec)) {
			NSString* path_ns = [NSString stringWithUTF8String:m_archive_path.c_str()];
			bin_desc.url      = [NSURL fileURLWithPath:path_ns];
			NSError* err      = nil;
			m_archive         = [device newBinaryArchiveWithDescriptor:bin_desc error:&err];
			if (m_archive == nil) {
				LOGF("MetalBinaryCache: ignoring stale archive %s (%s)\n", m_archive_path.c_str(),
				     err ? err.localizedDescription.UTF8String : "unknown");
			}
		}
		if (m_archive == nil) {
			bin_desc.url = nil;
			NSError* err = nil;
			m_archive    = [device newBinaryArchiveWithDescriptor:bin_desc error:&err];
			if (m_archive == nil) {
				LOGF("MetalBinaryCache: failed to create archive (%s)\n",
				     err ? err.localizedDescription.UTF8String : "unknown");
			}
		}
	}

	LoadJournalLocked();
    std::fprintf(stderr,"[PipelineJournal] version=2 archive=%u compute=%zu render=%zu path=%s\n",unsigned(m_archive!=nil),m_loaded_compute_hashes.size(),m_loaded_render_keys.size(),m_journal_path.c_str());
	MetalCompilePool::Instance().Start();
	m_enabled.store(true, std::memory_order_release);
	return true;
}

void MetalBinaryCache::Shutdown() {
    StopPrewarmAhead();
    EndDemandTrace();
	MetalCompilePool::Instance().WaitIdle();
	MetalCompilePool::Instance().Stop();
	std::lock_guard<std::mutex> lock(m_mutex);
	if (m_archive != nil && m_archive_dirty) {
		SerializeArchiveLocked();
	}
	m_archive       = nil;
	m_device        = nil;
	m_archive_dirty = false;
	m_enabled.store(false, std::memory_order_release);
}

void MetalBinaryCache::Flush() {
	std::lock_guard<std::mutex> lock(m_mutex);
	if (m_archive != nil && m_archive_dirty) {
		SerializeArchiveLocked();
	}
}

std::filesystem::path MetalBinaryCache::MslDir() const {
	std::lock_guard<std::mutex> lock(m_mutex);
	return m_msl_dir;
}

std::filesystem::path MetalBinaryCache::ArchivePath() const {
	std::lock_guard<std::mutex> lock(m_mutex);
	return m_archive_path;
}

std::filesystem::path MetalBinaryCache::JournalPath() const {
	std::lock_guard<std::mutex> lock(m_mutex);
	return m_journal_path;
}

void MetalBinaryCache::AttachToRenderDescriptor(MTLRenderPipelineDescriptor* desc) const {
	if (desc == nil || !m_enabled.load(std::memory_order_acquire)) {
		return;
	}
	id<MTLBinaryArchive> archive = nil;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if(m_read_only)archive = m_archive;
	}
	if (archive != nil) {
		desc.binaryArchives = @[archive];
	}
}

void MetalBinaryCache::AttachToComputeDescriptor(MTLComputePipelineDescriptor* desc) const {
	if (desc == nil || !m_enabled.load(std::memory_order_acquire)) {
		return;
	}
	id<MTLBinaryArchive> archive = nil;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		archive = m_archive;
	}
	if (archive != nil) {
		desc.binaryArchives = @[archive];
	}
}

void MetalBinaryCache::AddRenderPipeline(MTLRenderPipelineDescriptor*  desc,
                                         const MetalRenderPipelineKey& key) {
	if (!m_enabled.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard<std::mutex> lock(m_mutex);
	// Recording GT7 render pipelines crashes the M4 driver inside
	// addRenderPipelineFunctionsWithDescriptor. Replay those pipelines from MSL.
	(void)AppendJournalRenderLocked(key);
	MaybeScheduleArchiveFlushLocked();
}

void MetalBinaryCache::AddComputePipeline(MTLComputePipelineDescriptor* desc, uint64_t cs_hash) {
	if (!m_enabled.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard<std::mutex> lock(m_mutex);
	if (!m_read_only && m_archive != nil && desc != nil) {
		@autoreleasepool {
			NSError* err = nil;
			MTLComputePipelineDescriptor* recording = [desc copy];
			// Recording must not look up functions in the destination archive.
			recording.binaryArchives = @[];
			if ([m_archive addComputePipelineFunctionsWithDescriptor:recording error:&err]) {
				m_archive_dirty = true;
				++m_pending_archive_adds;
				m_stats.archive_adds.fetch_add(1, std::memory_order_relaxed);
			}
		}
	}
	(void)AppendJournalComputeLocked(cs_hash);
	MaybeScheduleArchiveFlushLocked();
}

void MetalBinaryCache::MaybeScheduleArchiveFlushLocked() {
	if (!m_archive_dirty || m_archive == nil) {
		return;
	}
	const auto now     = std::chrono::steady_clock::now();
	const auto elapsed = now - m_last_flush_time;
	if (m_pending_archive_adds < 16u && elapsed < std::chrono::seconds(3)) {
		return;
	}
	if (!m_flush_scheduled.exchange(true, std::memory_order_acq_rel)) {
		MetalCompilePool::Instance().Enqueue([this]() {
			Flush();
			m_flush_scheduled.store(false, std::memory_order_release);
		});
	}
}

void MetalBinaryCache::SerializeArchiveLocked() {
	if (m_archive == nil || m_archive_path.empty()) {
		return;
	}
	@autoreleasepool {
		std::filesystem::path tmp_path = m_archive_path;
		tmp_path += ".tmp";
		NSString* tmp_ns = [NSString stringWithUTF8String:tmp_path.c_str()];
		NSURL*    url    = [NSURL fileURLWithPath:tmp_ns];
		NSError*  err    = nil;
		if ([m_archive serializeToURL:url error:&err]) {
			std::error_code ec;
			std::filesystem::rename(tmp_path, m_archive_path, ec);
			if (!ec) {
				m_archive_dirty        = false;
				m_pending_archive_adds = 0;
				m_last_flush_time      = std::chrono::steady_clock::now();
				return;
			}
		} else if (err != nil) {
			LOGF("MetalBinaryCache: failed to serialize archive: %s\n", err.localizedDescription.UTF8String);
		}
		std::error_code ec;
		std::filesystem::remove(tmp_path, ec);
	}
}

void MetalBinaryCache::LoadJournalLocked() {
	std::FILE* file = std::fopen(m_journal_path.c_str(), "rb");
	if (file == nullptr) {
		return;
	}
	uint32_t header[2] = {};
	if (std::fread(header, sizeof(uint32_t), 2, file) != 2 || header[0] != kJournalMagic ||
	    header[1] != kJournalVersion) {
		std::fclose(file);
        m_journal_path.clear(); // incompatible file: do not append behind it
		return;
	}

    long valid_end=std::ftell(file);
    size_t records=0;
	uint8_t kind_raw = 0;
	while (records<kMaxJournalRecords && std::fread(&kind_raw, 1, 1, file) == 1) {
		const auto kind = static_cast<JournalRecordKind>(kind_raw);
		if (kind == JournalRecordKind::Compute) {
			uint64_t cs_hash = 0;
			if (std::fread(&cs_hash, sizeof(cs_hash), 1, file) != 1) {
				break;
			}
            uint64_t checksum=0;
            if(!cs_hash || std::fread(&checksum,sizeof(checksum),1,file)!=1 || checksum!=XXH3_64bits(&cs_hash,sizeof(cs_hash)))break;
			if (m_recorded_compute_hashes.insert(cs_hash).second) {
				m_loaded_compute_hashes.push_back(cs_hash);
                m_loaded_order.emplace_back(cs_hash);
				m_stats.journal_entries_loaded.fetch_add(1, std::memory_order_relaxed);
			}
		} else if (kind == JournalRecordKind::Render) {
			SerializedRenderRecord rec {};
			if (std::fread(&rec, sizeof(rec), 1, file) != 1) {
				break;
			}
            uint64_t checksum=0;
            if(std::fread(&checksum,sizeof(checksum),1,file)!=1 || checksum!=XXH3_64bits(&rec,sizeof(rec)) ||
                !rec.vs_hash || rec.color_target_count>8 || !rec.sample_count || rec.sample_count>16 || rec.mesh_threads>1024 ||
                rec.tess_topology<2 || rec.tess_topology>3 || rec.tess_partitioning>3 || rec.reserved)break;
			MetalRenderPipelineKey key {};
			key.mesh_threads=rec.mesh_threads;
            key.tess_topology=rec.tess_topology;key.tess_partitioning=rec.tess_partitioning;
			key.vs_hash            = rec.vs_hash;
			key.fs_hash            = rec.fs_hash;
			key.color_target_count = std::min<uint32_t>(rec.color_target_count, 8u);
			key.depth_format       = static_cast<MTLPixelFormat>(rec.depth_format);
			key.stencil_format     = static_cast<MTLPixelFormat>(rec.stencil_format);
			key.sample_count       = rec.sample_count;
			key.primitive_type     = rec.primitive_type;
			for (uint32_t i = 0; i < 8u; ++i) {
				const auto& src             = rec.color_targets[i];
				auto&       dst             = key.color_targets[i];
				dst.pixel_format            = static_cast<MTLPixelFormat>(src.pixel_format);
				dst.blending_enabled        = src.blending_enabled != 0;
				dst.write_mask              = static_cast<MTLColorWriteMask>(src.write_mask);
				dst.src_rgb                 = static_cast<MTLBlendFactor>(src.src_rgb);
				dst.dst_rgb                 = static_cast<MTLBlendFactor>(src.dst_rgb);
				dst.rgb_op                  = static_cast<MTLBlendOperation>(src.rgb_op);
				dst.src_alpha               = static_cast<MTLBlendFactor>(src.src_alpha);
				dst.dst_alpha               = static_cast<MTLBlendFactor>(src.dst_alpha);
				dst.alpha_op                = static_cast<MTLBlendOperation>(src.alpha_op);
			}
			if (m_recorded_render_keys.insert(key).second) {
				m_loaded_render_keys.push_back(key);
                m_loaded_order.emplace_back(key);
				m_stats.journal_entries_loaded.fetch_add(1, std::memory_order_relaxed);
			}
		} else {
			break;
		}
        valid_end=std::ftell(file);++records;
	}
    std::fseek(file,0,SEEK_END);const auto total=std::ftell(file);
	std::fclose(file);
    // A killed process may leave only the last record incomplete. Recover
    // the checksummed prefix; never append after an unreadable record.
#ifdef PROSPERO_OFFLINE_ARCHIVE
    if(total!=valid_end)m_journal_path.clear();
#else
    if(valid_end>=8 && total>valid_end && records<kMaxJournalRecords){
        std::error_code ec;std::filesystem::resize_file(m_journal_path,valid_end,ec);
        if(ec)m_journal_path.clear();
        else std::fprintf(stderr,"[PipelineJournal] recovered %zu valid records, removed incomplete tail=%ld bytes\n",records,total-valid_end);
    }
    if(records>=kMaxJournalRecords)m_journal_path.clear();
#endif
}

bool MetalBinaryCache::AppendJournalComputeLocked(uint64_t cs_hash) {
	if (cs_hash == 0 || m_journal_path.empty() || m_recorded_compute_hashes.size()+m_recorded_render_keys.size()>=kMaxJournalRecords) {
		return false;
	}
	if (!m_recorded_compute_hashes.insert(cs_hash).second) {
		return false;
	}
	std::FILE* file = std::fopen(m_journal_path.c_str(), "ab+");
	if (file == nullptr) {
		return false;
	}
	if (!EnsureJournalHeader(file)) {
		std::fclose(file);
		return false;
	}
	const uint8_t kind = static_cast<uint8_t>(JournalRecordKind::Compute);
	const uint64_t checksum=XXH3_64bits(&cs_hash,sizeof(cs_hash));
    const bool ok=std::fwrite(&kind,1,1,file)==1 && std::fwrite(&cs_hash,sizeof(cs_hash),1,file)==1 && std::fwrite(&checksum,sizeof(checksum),1,file)==1;
	std::fclose(file);
	if (ok) {
		m_stats.journal_entries_written.fetch_add(1, std::memory_order_relaxed);
	}
	return ok;
}

bool MetalBinaryCache::AppendJournalRenderLocked(const MetalRenderPipelineKey& key) {
	if (key.vs_hash == 0 || key.color_target_count>8 || m_journal_path.empty() || m_recorded_compute_hashes.size()+m_recorded_render_keys.size()>=kMaxJournalRecords) {
		return false;
	}
	if (!m_recorded_render_keys.insert(key).second) {
		return false;
	}
	std::FILE* file = std::fopen(m_journal_path.c_str(), "ab+");
	if (file == nullptr) {
		return false;
	}
	if (!EnsureJournalHeader(file)) {
		std::fclose(file);
		return false;
	}
    const auto rec=SerializeRenderKey(key);
	const uint8_t kind = static_cast<uint8_t>(JournalRecordKind::Render);
	const uint64_t checksum=XXH3_64bits(&rec,sizeof(rec));
    const bool ok=std::fwrite(&kind,1,1,file)==1 && std::fwrite(&rec,sizeof(rec),1,file)==1 && std::fwrite(&checksum,sizeof(checksum),1,file)==1;
	std::fclose(file);
	if (ok) {
		m_stats.journal_entries_written.fetch_add(1, std::memory_order_relaxed);
	}
	return ok;
}

void MetalBinaryCache::PrewarmJournalAsync() {
	if (!m_enabled.load(std::memory_order_acquire)) {
		return;
	}
	std::vector<uint64_t>               computes;
	std::vector<MetalRenderPipelineKey> renders;
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		computes = m_loaded_compute_hashes;
		renders  = m_loaded_render_keys;
	}
	auto& pool    = MetalCompilePool::Instance();
	auto& shaders = MetalShaderManager::Instance();
	auto& pipes   = MetalPipelineManager::Instance();

    // Limit queued startup work; each batch is complete before enqueueing
    // the next. This prevents a very large journal from monopolizing memory.
    constexpr size_t batch=32;size_t queued=0;
    const auto throttle=[&]{if(++queued%batch==0)pool.WaitIdle();};
	for (uint64_t cs_hash: computes) {
		pool.Enqueue([this, &shaders, &pipes, cs_hash]() {
			id<MTLFunction> fn = shaders.LoadNativePrewarmFunction(cs_hash);
			if (fn != nil && pipes.GetOrCreateComputePipeline(cs_hash, fn,true) != nil) {
				m_stats.prewarmed_pipelines.fetch_add(1, std::memory_order_relaxed);
			}
		});
        throttle();
	}
	for (const auto& key: renders) {
		pool.Enqueue([this, &shaders, &pipes, key]() {
			id<MTLFunction> vs = shaders.LoadNativePrewarmFunction(key.vs_hash);
			id<MTLFunction> fs = key.fs_hash?shaders.LoadNativePrewarmFunction(key.fs_hash):nil;
			if (vs != nil && (!key.fs_hash || fs != nil) && pipes.GetOrCreateRenderPipeline(key, vs, fs,true) != nil) {
				m_stats.prewarmed_pipelines.fetch_add(1, std::memory_order_relaxed);
			}
		});
        throttle();
	}
}

static size_t NextSceneWindow() {
    const char* v=KYTY_ENV("KYTY_METAL_NEXT_SCENE_WINDOW");
    if(!v)return 0;
    char* end=nullptr;
    const auto n=std::strtoul(v,&end,10);
    return end!=v && !*end && n>=16 && n<=4096 ? n : 0;
}

std::vector<uint64_t> MetalBinaryCache::BeginDemandTrace(size_t& latest_count) {
    latest_count=0;
    std::filesystem::path path;{std::lock_guard lock(m_mutex);path=m_journal_path;}
    if(path.empty())return {};
    std::lock_guard lock(m_demand_mutex);
    m_demand_enabled=false;m_demand_count=0;m_demand_seen.clear();m_forecast.reset();
    auto current=path;current+=".demand-v1.current";
    auto previous=path;previous+=".demand-v1.previous";
    auto cur=ReadDemandTrace(current),prev=ReadDemandTrace(previous);
    std::vector<uint64_t> coverage;
    const bool merge=KYTY_ENV("KYTY_METAL_PREWARM_MERGE_HISTORY")!=nullptr;
    if(merge) {
        auto path_coverage=path;path_coverage+=".demand-v1.coverage";
        // Keep the longest trace on disk. Prefer the most recent observed
        // route for scheduling and retain the rest as lower-priority work.
        const bool latest=cur.size()>=prev.size() || (NextSceneWindow() && !cur.empty());
        if(latest)latest_count=cur.size();
        coverage=latest?cur:prev;
        const size_t primary_count=coverage.size();
        AppendObservedDemand(coverage,latest?prev:cur,kMaxJournalRecords);
        AppendObservedDemand(coverage,ReadDemandTrace(path_coverage),kMaxJournalRecords);
        const bool saved=WriteDemandCoverage(path_coverage,coverage);
        std::fprintf(stderr,"[DemandCoverage] primary=%zu union=%zu added=%zu persisted=%u\n",
            primary_count,coverage.size(),coverage.size()-primary_count,unsigned(saved));
        if(!saved) {
            // Preserve both actual traces if the new coverage cannot be
            // persisted; do not truncate the only copy of a branch.
            m_previous_demand_count=coverage.size();m_demand_path.clear();m_demand_enabled=true;return coverage;
        }
    }
    // Keep the longest valid observed path; a short aborted boot must not
    // destroy the only trace which reached the race. Recover checksummed
    // prefixes without touching the actual journal or library cache.
    if(!cur.empty() && cur.size()>=prev.size()) {
        std::error_code ec;std::filesystem::rename(current,previous,ec);
        if(ec){m_previous_demand_count=cur.size();m_demand_path.clear();m_demand_enabled=true;return cur;}
        prev=std::move(cur);
    }
    if(merge)prev=std::move(coverage);
    m_previous_demand_count=prev.size();m_demand_path.clear();
    if(auto* file=std::fopen(current.c_str(),"wb")) {
        const bool written=std::fwrite(&kDemandMagic,sizeof(kDemandMagic),1,file)==1;
        if(std::fclose(file)==0 && written)m_demand_path=current;
    }
    m_demand_enabled=true;
    return prev;
}
void MetalBinaryCache::EndDemandTrace() {
    m_demand_enabled=false;std::lock_guard lock(m_demand_mutex);m_forecast.reset();m_demand_path.clear();m_demand_seen.clear();
}
void MetalBinaryCache::NotePipelineDemand(uint64_t cs_hash){if(DemandTraceEnabled())NoteDemandToken(DemandToken(cs_hash));}
void MetalBinaryCache::NotePipelineDemand(const MetalRenderPipelineKey& key){if(DemandTraceEnabled())NoteDemandToken(DemandToken(key));}
void MetalBinaryCache::NoteDemandToken(uint64_t token) {
    std::lock_guard lock(m_demand_mutex);if(!DemandTraceEnabled())return;
    if(m_forecast)m_forecast->Observe(token);
    if(m_demand_seen.size()>=kMaxJournalRecords || !m_demand_seen.insert(token).second)return;
    ++m_demand_count;
    if(m_demand_path.empty())return;
    auto* f=std::fopen(m_demand_path.c_str(),"ab");if(!f){m_demand_path.clear();return;}
    const DemandRecord rec{token,DemandChecksum(token)};
    const bool ok=std::fwrite(&rec,sizeof(rec),1,f)==1;
    if(std::fclose(f)!=0 || !ok)m_demand_path.clear();
}

#ifdef PROSPERO_OFFLINE_ARCHIVE
std::vector<MetalBinaryCache::JournalJob> MetalBinaryCache::OfflinePlan() const {
    if(m_journal_path.empty())return {};
    auto plan=m_loaded_order;
    auto recent=ReadDemandTrace(m_journal_path.string()+".demand-v1.current");
    const auto token=[](const JournalJob& job){
        return std::visit([](const auto& key){return DemandToken(key);},job);
    };
    if(std::getenv("PROSPERO_RECENT_ONLY")) {
        // OrderForecastJobs deliberately leaves a disjoint journal intact.
        // A measurement of the latest trace must never fall back to that.
        std::unordered_set<uint64_t> wanted(recent.begin(),recent.end());
        std::erase_if(plan,[&](const auto& job){return !wanted.contains(token(job));});
    } else {
        for(const char* suffix:{".demand-v1.previous",".demand-v1.coverage"})
            AppendObservedDemand(recent,ReadDemandTrace(m_journal_path.string()+suffix),kMaxJournalRecords);
    }
    OrderForecastJobs(plan,recent,token);
    return plan;
}
#endif

size_t MetalBinaryCache::PrewarmJournalAhead(size_t worker_count,size_t lookahead) {
    std::lock_guard control(m_ahead_mutex);
    if(!IsEnabled() || !m_ahead_workers.empty())return 0;
    // Snapshot the journal while no compilation locks are held. Only exact
    // persisted libraries are eligible: never start speculative source
    // compilation, never publish guessed functions or change draw order.
    auto plan=std::make_shared<std::vector<JournalJob>>();
    {std::lock_guard lock(m_mutex);*plan=m_loaded_order;}
    std::shared_ptr<PipelineForecast> forecast;
    if(lookahead) {
        size_t latest_count=0;
        const auto actual=BeginDemandTrace(latest_count);
        const auto token=[](const JournalJob& job){return std::visit([](const auto& key){return DemandToken(key);},job);};
        auto prior=actual;
        const auto pairs=ReadFragmentPredictions();
        if(!actual.empty() && !pairs.empty()) {
            std::unordered_set<uint64_t> observed(actual.begin(),actual.end());
            std::unordered_set<MetalRenderPipelineKey,MetalRenderPipelineKeyHash> known;
            for(const auto& job:*plan)if(auto* key=std::get_if<MetalRenderPipelineKey>(&job))known.insert(*key);
            std::unordered_map<uint64_t,std::vector<uint64_t>> predictions;
            std::vector<JournalJob> additional;
            // Use only a full, already checksummed journal key, with
            // singleton depth-enabled pipeline shape and one exact
            // changed fragment identity. No guest state or draw changes.
            for(const auto& job:*plan) {
                if(additional.size()>=2048)break;
                const auto* key=std::get_if<MetalRenderPipelineKey>(&job);
                if(!key || key->sample_count!=1 || !uint32_t(key->depth_format))continue;
                const auto predecessor=DemandToken(*key);
                if(!observed.contains(predecessor))continue;
                const auto it=pairs.find(key->fs_hash);
                if(it==pairs.end())continue;
                auto updated=*key;updated.fs_hash=it->second;
                const auto candidate=DemandToken(updated);
                if(candidate==predecessor || observed.contains(candidate))continue;
                // Also include already journaled but never observed
                // candidates in the ephemeral ordering.
                auto& list=predictions[predecessor];
                if(std::find(list.begin(),list.end(),candidate)==list.end())list.push_back(candidate);
                if(known.insert(updated).second)additional.emplace_back(updated);
            }
            const auto added=additional.size();
            plan->insert(plan->end(),additional.begin(),additional.end());
            prior=ExpandPredictedDemand(actual,predictions,2048);
            std::fprintf(stderr,"[PipelinePredictions] pairs=%zu additional_keys=%zu extra_order=%zu actual=%zu\n",
                pairs.size(),added,prior.size()-actual.size(),actual.size());
        }
        // Only previous actual demand establishes scene ordering. Predictions
        // are ephemeral neighbors of those exact predecessor tokens. Historical
        // journal-only keys remain available to foreground compilation, but
        // cannot cause an arbitrary rank jump past thousands of likely keys.
        const auto excluded=OrderForecastJobs(*plan,prior,token);
        std::vector<uint64_t> tokens;tokens.reserve(plan->size());for(const auto& job:*plan)tokens.push_back(token(job));
        const auto scene=actual.empty()?0:NextSceneWindow();
        // Predictions and a stale journal can change indices. Locate the
        // last surviving token of the recent route in the final job order.
        size_t recent_end=tokens.size();
        if(scene && latest_count && latest_count<=actual.size()) {
            std::unordered_set<uint64_t> recent(actual.begin(),actual.begin()+latest_count);
            while(recent_end && !recent.contains(tokens[recent_end-1]))--recent_end;
        }
        forecast=std::make_shared<PipelineForecast>(tokens,lookahead,scene,recent_end);
        if(scene)std::fprintf(stderr,"[NextScene] window=%zu startup=%zu recent_end=%zu\n",scene,lookahead,recent_end);
        {std::lock_guard lock(m_demand_mutex);m_forecast=forecast;for(auto seen:m_demand_seen)forecast->Observe(seen);}
        std::fprintf(stderr,"[PipelineForecast] previous=%zu window=%zu exact_candidates=%zu historical_excluded=%zu\n",prior.size(),lookahead,plan->size(),excluded);
    }
    m_ahead_planned=plan->size();m_ahead_attempted=0;m_ahead_ready=0;m_ahead_skipped=0;m_ahead_active=0;
    if(plan->empty())return 0;
    auto cursor=std::make_shared<std::atomic<size_t>>(0);
    const size_t workers=std::min(plan->size(),std::clamp(worker_count,size_t(1),size_t(8)));
    std::fprintf(stderr,"[PipelineAhead] start planned=%zu workers=%zu library_only=1\n",plan->size(),workers);
    for(size_t i=0;i<workers;++i)m_ahead_workers.emplace_back([this,plan,cursor,forecast](std::stop_token stop){
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY,0);
        auto& shaders=MetalShaderManager::Instance();auto& pipes=MetalPipelineManager::Instance();
        while(!stop.stop_requested()) {
            const auto claimed=forecast?forecast->Claim(stop,g_foreground_compile_requests):std::optional<size_t>(cursor->fetch_add(1,std::memory_order_relaxed));
            if(!claimed || *claimed>=plan->size())break;const auto index=*claimed;
            if(stop.stop_requested())break;
            ++m_ahead_attempted;++m_ahead_active;
            bool ready=false;
            @autoreleasepool {
                if(auto* cs=std::get_if<uint64_t>(&(*plan)[index])) {
                    auto fn=shaders.LoadNativePrewarmFunction(*cs,true);
                    ready=fn && !stop.stop_requested() && pipes.GetOrCreateComputePipeline(*cs,fn,true)!=nil;
                }else{
                    const auto& key=std::get<MetalRenderPipelineKey>((*plan)[index]);
                    auto vs=shaders.LoadNativePrewarmFunction(key.vs_hash,true);
                    auto fs=key.fs_hash && vs && !stop.stop_requested()?shaders.LoadNativePrewarmFunction(key.fs_hash,true):nil;
                    ready=vs && (!key.fs_hash || fs) && !stop.stop_requested() && pipes.GetOrCreateRenderPipeline(key,vs,fs,true)!=nil;
                }
            }
            if(ready){++m_ahead_ready;m_stats.prewarmed_pipelines.fetch_add(1,std::memory_order_relaxed);}else ++m_ahead_skipped;
            --m_ahead_active;
            const auto done=m_ahead_ready.load()+m_ahead_skipped.load();
            if(done%128==0 || done==plan->size()) {
                std::fprintf(stderr,"[PipelineAhead] completed=%zu/%zu ready=%zu skipped=%zu\n",done,plan->size(),m_ahead_ready.load(),m_ahead_skipped.load());
                const auto status=GetCompileStatus();
                std::fprintf(stderr,"[ShaderStartup] cached=%llu new=%llu pipelines=%llu archive_hits=%llu archive_misses=%llu pending=%u\n",
                    (unsigned long long)status.library_reads,(unsigned long long)status.NewShaders(),
                    (unsigned long long)status.pipelines,(unsigned long long)status.archive_hits,
                    (unsigned long long)g_archive_misses.load(),status.pending);
                if(forecast){auto progress=forecast->GetSnapshot();std::fprintf(stderr,"[PipelineForecast] demand=%zu frontier=%zu claimed_to=%zu deferred_total=%zu backfilled=%zu remaining_deferred=%zu foreground=%u\n",DemandCount(),progress.frontier,progress.next,progress.omitted,progress.backfilled,progress.omitted-progress.backfilled,g_foreground_compile_requests.load());}
            }
        }
    });
    return plan->size();
}
void MetalBinaryCache::WaitPrewarmAhead() {
    std::lock_guard control(m_ahead_mutex);for(auto& t:m_ahead_workers)if(t.joinable())t.join();m_ahead_workers.clear();
}
void MetalBinaryCache::StopPrewarmAhead() {
    std::lock_guard control(m_ahead_mutex);for(auto& t:m_ahead_workers)t.request_stop();for(auto& t:m_ahead_workers)if(t.joinable())t.join();m_ahead_workers.clear();
}
MetalBinaryCache::AheadStats MetalBinaryCache::GetAheadStats() const noexcept {
    return {m_ahead_planned.load(),m_ahead_attempted.load(),m_ahead_ready.load(),m_ahead_skipped.load(),m_ahead_active.load()};
}

size_t MetalBinaryCache::PrewarmJournalSync() {
	const uint64_t before = m_stats.prewarmed_pipelines.load(std::memory_order_relaxed);
	PrewarmJournalAsync();
	MetalCompilePool::Instance().WaitIdle();
	return static_cast<size_t>(m_stats.prewarmed_pipelines.load(std::memory_order_relaxed) - before);
}

MetalBinaryCache::StatsSnapshot MetalBinaryCache::GetStats() const noexcept {
	return {
	    .archive_adds            = m_stats.archive_adds.load(std::memory_order_relaxed),
	    .msl_disk_hits           = m_stats.msl_disk_hits.load(std::memory_order_relaxed),
	    .msl_disk_writes         = m_stats.msl_disk_writes.load(std::memory_order_relaxed),
	    .journal_entries_loaded  = m_stats.journal_entries_loaded.load(std::memory_order_relaxed),
	    .journal_entries_written = m_stats.journal_entries_written.load(std::memory_order_relaxed),
	    .prewarmed_pipelines     = m_stats.prewarmed_pipelines.load(std::memory_order_relaxed),
	};
}

} // namespace Libs::Graphics::Metal
