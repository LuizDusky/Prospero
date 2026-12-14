#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALSHADERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALSHADERCACHE_H_

#include "common/common.h"
#include "graphics/host_gpu/metal/metalPipeline.h"
#include "graphics/host_gpu/metal/metalPipelineForecast.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <variant>
#include <memory>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Metal {

// Bounded worker pool for parallel MSL / MTLPipelineState compilation and journal prewarm.
class MetalCompilePool {
public:
	static MetalCompilePool& Instance();

	MetalCompilePool() = default;
	~MetalCompilePool();

	KYTY_CLASS_NO_COPY(MetalCompilePool);

	void Start(size_t worker_count = 0);
	void Stop();
	void WaitIdle();
	void Enqueue(std::function<void()> task);

	[[nodiscard]] size_t WorkerCount() const noexcept { return m_workers.size(); }

private:
	void WorkerLoop();

	mutable std::mutex             m_mutex;
	std::condition_variable        m_cv;
	std::condition_variable        m_idle_cv;
	std::deque<std::function<void()>> m_queue;
	std::vector<std::thread>       m_workers;
	size_t                         m_active  = 0;
	bool                           m_stopping = false;
};

// Persistent MTLBinaryArchive + disk .metal cache + binary pipelines.journal for Metal GPU pipelines.
class MetalBinaryCache {
public:
	struct StatsSnapshot {
		uint64_t archive_adds            = 0;
		uint64_t msl_disk_hits           = 0;
		uint64_t msl_disk_writes         = 0;
		uint64_t journal_entries_loaded  = 0;
		uint64_t journal_entries_written = 0;
		uint64_t prewarmed_pipelines     = 0;
	};

	static MetalBinaryCache& Instance();

	MetalBinaryCache() = default;
	~MetalBinaryCache();

	KYTY_CLASS_NO_COPY(MetalBinaryCache);

#ifdef __OBJC__
	bool Initialize(id<MTLDevice> device, const std::string& cache_root = {}, bool enable_archive = false);
	void AttachToRenderDescriptor(MTLRenderPipelineDescriptor* desc) const;
	void AttachToComputeDescriptor(MTLComputePipelineDescriptor* desc) const;
	void AddRenderPipeline(MTLRenderPipelineDescriptor* desc, const MetalRenderPipelineKey& key);
	void AddComputePipeline(MTLComputePipelineDescriptor* desc, uint64_t cs_hash);
#else
	bool Initialize(void* device, const std::string& cache_root = {}, bool enable_archive = false);
#endif

	void Shutdown();
	void Flush();

	[[nodiscard]] bool                  IsEnabled() const noexcept { return m_enabled.load(std::memory_order_acquire); }
	[[nodiscard]] std::filesystem::path MslDir() const;
	[[nodiscard]] std::filesystem::path ArchivePath() const;
	[[nodiscard]] std::filesystem::path JournalPath() const;

	size_t PrewarmJournalSync();
	void   PrewarmJournalAsync();
    // Unlike the historical Async method, Ahead returns without a compiler
    // join. Dedicated utility-QoS workers, bounded by worker count, consume
    // exact cached PSOs in their recorded interleaved order.
    struct AheadStats {size_t planned,attempted,ready,skipped,active;};
    size_t PrewarmJournalAhead(size_t worker_count=2,size_t lookahead=0);
    // First successful foreground use, not speculative construction.
    [[nodiscard]] bool DemandTraceEnabled() const noexcept {return m_demand_enabled.load(std::memory_order_acquire);}
    void NotePipelineDemand(uint64_t cs_hash);
    void NotePipelineDemand(const MetalRenderPipelineKey& key);
    [[nodiscard]] size_t DemandCount() const noexcept {return m_demand_count.load();}
    [[nodiscard]] size_t PreviousDemandCount() const noexcept {return m_previous_demand_count.load();}
    void WaitPrewarmAhead();
    void StopPrewarmAhead();
    [[nodiscard]] AheadStats GetAheadStats() const noexcept;

	void RecordMslDiskHit() noexcept { m_stats.msl_disk_hits.fetch_add(1, std::memory_order_relaxed); }
	void RecordMslDiskWrite() noexcept { m_stats.msl_disk_writes.fetch_add(1, std::memory_order_relaxed); }

	[[nodiscard]] StatsSnapshot GetStats() const noexcept;

private:
	struct Stats {
		std::atomic<uint64_t> archive_adds {0};
		std::atomic<uint64_t> msl_disk_hits {0};
		std::atomic<uint64_t> msl_disk_writes {0};
		std::atomic<uint64_t> journal_entries_loaded {0};
		std::atomic<uint64_t> journal_entries_written {0};
		std::atomic<uint64_t> prewarmed_pipelines {0};
	};

	void LoadJournalLocked();
	bool AppendJournalComputeLocked(uint64_t cs_hash);
	bool AppendJournalRenderLocked(const MetalRenderPipelineKey& key);
	void SerializeArchiveLocked();
	void MaybeScheduleArchiveFlushLocked();

	mutable std::mutex                    m_mutex;
	std::atomic<bool>                     m_enabled {false};
	std::atomic<bool>                     m_flush_scheduled {false};
	bool                                  m_read_only = false;
	bool                                  m_archive_dirty        = false;
	uint32_t                              m_pending_archive_adds = 0;
	std::chrono::steady_clock::time_point m_last_flush_time = std::chrono::steady_clock::now();
	std::filesystem::path m_cache_dir;
	std::filesystem::path m_msl_dir;
	std::filesystem::path m_archive_path;
	std::filesystem::path m_journal_path;

#ifdef __OBJC__
	id<MTLDevice>        m_device  = nil;
	id<MTLBinaryArchive> m_archive = nil;
#else
	void* m_device  = nullptr;
	void* m_archive = nullptr;
#endif

    using JournalJob=std::variant<uint64_t,MetalRenderPipelineKey>;
#ifdef PROSPERO_OFFLINE_ARCHIVE
public:
    std::vector<JournalJob> OfflinePlan() const;
private:
#endif
    std::vector<JournalJob> m_loaded_order;
    std::atomic<bool> m_demand_enabled{false};
    std::atomic<size_t> m_demand_count{0},m_previous_demand_count{0};
    mutable std::mutex m_demand_mutex;
    std::filesystem::path m_demand_path;
    std::unordered_set<uint64_t> m_demand_seen;
    std::shared_ptr<PipelineForecast> m_forecast;
    void NoteDemandToken(uint64_t token);
    std::vector<uint64_t> BeginDemandTrace(size_t& latest_count);
    void EndDemandTrace();
    mutable std::mutex m_ahead_mutex;
    std::vector<std::jthread> m_ahead_workers;
    std::atomic<size_t> m_ahead_planned{0},m_ahead_attempted{0},m_ahead_ready{0},m_ahead_skipped{0},m_ahead_active{0};
	std::vector<uint64_t>               m_loaded_compute_hashes;
	std::vector<MetalRenderPipelineKey> m_loaded_render_keys;
	std::unordered_set<uint64_t>        m_recorded_compute_hashes;
	std::unordered_set<MetalRenderPipelineKey, MetalRenderPipelineKeyHash> m_recorded_render_keys;
	Stats m_stats;
};

} // namespace Libs::Graphics::Metal

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_METAL_METALSHADERCACHE_H_
