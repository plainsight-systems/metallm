#ifndef METALLM_SRC_INFERENCE_CACHE_RESOURCE_INTERNAL_HPP_
#define METALLM_SRC_INFERENCE_CACHE_RESOURCE_INTERNAL_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "metallm/inference/session.hpp"
#include "metallm/runtime/execution.hpp"

namespace metallm::inference {

// Internal O(1) unified physical resource ledger shared between
// `SequenceCachePool` and `HostScheduler`. Protected strictly by
// `SequenceCachePool::Lease::State::mutex` (leaf lock below
// `HostScheduler::mutex_`), eliminating admission reclamation sweeps and
// unifying backing slice, multi-group physical page/checkpoint slot, and
// retained-logits lifetimes across shared publications, private commits,
// active turns, sliding-window retirements, and delayed cancellations.
struct SequenceCachePool::ResourcePoolAccess {
  struct GroupPoolGeometry {
    std::uint32_t group_id = 0;
    runtime::CachePhysicalGroupKind kind =
        runtime::CachePhysicalGroupKind::kFullHistoryPages;
    std::uint32_t page_tokens = 16;
    std::uint64_t window_tokens = 0;
    std::size_t capacity =
        0;  // Total physical pages or fixed checkpoint slots.
    bool direct_ane_compatible = false;
  };

  struct PoolGeometry {
    std::size_t backing_slice_count = 0;
    std::size_t logits_slot_count = 0;
    std::size_t total_kv_blocks = 0;
    std::span<const GroupPoolGeometry> groups;
    bool strict_physical_logits_bounds = false;
  };

  struct AcquiredBacking {
    std::uint32_t slice_index = 0;
    std::uint64_t backing_id = 0;
  };

  struct GroupAcquireRequest {
    std::uint32_t group_id = 0;
    std::span<const std::uint32_t> base_pages;
    std::uint64_t base_first_logical_page = 0;
    std::uint64_t base_handle_id = 0;
    std::uint64_t first_logical_page = 0;
    std::size_t full_prefix_pages = 0;
    std::uint32_t tail_rows = 0;
    std::size_t total_needed_pages = 0;
    bool prefer_contiguous_write_run = false;
    std::size_t contiguous_run_pages = 0;
    bool allow_exclusive_tail_in_place = false;
    std::span<std::uint32_t> out_read_pages;
    std::span<std::uint32_t> out_write_pages;
  };

  struct GroupAcquireResult {
    std::size_t read_count = 0;
    std::size_t write_count = 0;
    std::optional<std::uint32_t> cow_source_page;
    bool exclusive_tail_in_place = false;
    bool contiguous_write_run = false;
    std::uint32_t contiguous_run_start_page = 0;
  };

  struct FixedSlotAcquireRequest {
    std::uint32_t group_id = 0;
    std::optional<std::uint32_t> base_checkpoint_slot;
  };

  struct FixedSlotAcquireResult {
    std::uint32_t write_slot = 0;
    std::optional<std::uint32_t> read_slot;
  };

  struct GroupRelease {
    std::uint32_t group_id = 0;
    std::span<const std::uint32_t> read_pages;
    std::span<const std::uint32_t> write_pages;
    std::optional<std::uint32_t> cow_source_page;
    std::optional<std::uint32_t> write_fixed_slot;
    std::optional<std::uint32_t> read_fixed_slot;
    std::optional<std::uint32_t> capture_fixed_slot;
  };

  struct TurnResourceRelease {
    std::optional<std::uint32_t> backing_slice_idx;
    std::uint64_t backing_id = 0;
    std::span<const GroupRelease> groups;
    std::optional<std::uint32_t> private_logits_slot;
    std::optional<std::uint32_t> base_logits_slot;
  };

  // Configures unified O(1) free lists and refcounts once at engine init,
  // retaining any snapshots already live in `pool`.
  static void configure(SequenceCachePool& pool, PoolGeometry geom);

  // Acquires an exclusive free backing slice in O(1) (evicting LRU unpinned
  // idle snapshots only when needed and a reclaimable slice exists).
  static std::optional<AcquiredBacking> acquire_backing_slice(
      SequenceCachePool& pool, std::uint64_t pinned_base_backing_id) noexcept;

  // Atomically acquires one paged physical group's page table: shared complete
  // prefix pages, exclusive tail in-place growth (when private, unshared, and
  // exclusively owned) OR shared partial-tail CoW, and disjoint writable
  // suffix pages (with optional contiguous run reservation for direct ANE
  // output without live defragmentation). Returns std::nullopt with zero
  // partial mutations if full capacity is unavailable.
  static std::optional<GroupAcquireResult> acquire_group_pages(
      SequenceCachePool& pool, const GroupAcquireRequest& req) noexcept;

  // Acquires up to `max_count` additional disjoint writable pages for a
  // sliding-window group (evicting unpinned LRU idle snapshots if needed).
  // Returns the number actually acquired in `[0, max_count]`.
  static std::size_t acquire_up_to_write_pages(
      SequenceCachePool& pool, std::uint32_t group_id, std::size_t max_count,
      std::span<std::uint32_t> out_pages) noexcept;

  // Releases active-turn references on retired sliding-window pages whose
  // logical positions have completely passed out of the active window. Pages
  // still referenced by any pinned reader or live snapshot remain allocated;
  // unreferenced pages return immediately to the group's O(1) free list.
  static void retire_turn_pages(
      SequenceCachePool& pool, std::uint32_t group_id,
      std::span<const std::uint32_t> retired_read_pages,
      std::span<const std::uint32_t> retired_write_pages) noexcept;

  // Acquires a disjoint working slot in a `kFixedCheckpointSlots` group and
  // pins `base_checkpoint_slot` (if provided) for copy-on-resume.
  static std::optional<FixedSlotAcquireResult> acquire_fixed_slot(
      SequenceCachePool& pool, const FixedSlotAcquireRequest& req) noexcept;

  // Acquires an optional fixed checkpoint slot for capturing an explicit known
  // semantic branch point (evicts LRU unpinned idle snapshots if needed; never
  // evicts pinned snapshots).
  static std::optional<std::uint32_t> try_acquire_checkpoint_capture_slot(
      SequenceCachePool& pool, std::uint32_t group_id) noexcept;

  // Acquires an optional independent retained-logits write slot in O(1)
  // guaranteed disjoint from all live retained predictions and active turns,
  // and optionally retains a read reference on `base_logits_slot`.
  static std::optional<std::uint32_t> try_acquire_logits_slot(
      SequenceCachePool& pool,
      std::optional<std::uint32_t> base_logits_slot) noexcept;

  // Retains an active-turn read reference on `base_logits_slot` even if no
  // private destination slot was acquired.
  static void retain_base_logits_read(SequenceCachePool& pool,
                                      std::uint32_t base_logits_slot) noexcept;

  // Releases all active-turn references across backing slice, every physical
  // group, and logits slots in O(1), immediately returning any resource whose
  // last snapshot and active reference retired to its O(1) free list.
  static void release_turn_resources(SequenceCachePool& pool,
                                     const TurnResourceRelease& rel) noexcept;

  // True iff `backing_slice_count == 1` and that sole slice is currently held
  // by `backing_id`.
  static bool is_sole_backing_slice_held_by(const SequenceCachePool& pool,
                                            std::uint64_t backing_id) noexcept;
};

}  // namespace metallm::inference

#endif  // METALLM_SRC_INFERENCE_CACHE_RESOURCE_INTERNAL_HPP_
