#ifndef METALLM_SRC_INFERENCE_CACHE_RESOURCE_INTERNAL_HPP_
#define METALLM_SRC_INFERENCE_CACHE_RESOURCE_INTERNAL_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "metallm/inference/session.hpp"

namespace metallm::inference {

// Internal O(1) unified physical resource ledger shared between
// `SequenceCachePool` and `HostScheduler`. Protected strictly by
// `SequenceCachePool::Lease::State::mutex` (leaf lock below
// `HostScheduler::mutex_`), eliminating admission reclamation sweeps and
// unifying backing slice, KV block, and retained-logits lifetimes across
// shared publications, private commits, active turns, and delayed
// cancellations.
struct SequenceCachePool::ResourcePoolAccess {
  struct PoolGeometry {
    std::size_t backing_slice_count = 0;
    std::size_t logits_slot_count = 0;
    std::size_t total_kv_blocks = 0;
    bool strict_physical_logits_bounds = false;
  };

  struct AcquiredBacking {
    std::uint32_t slice_index = 0;
    std::uint64_t backing_id = 0;
  };

  struct BlockAcquireRequest {
    std::span<const std::uint32_t> base_blocks;
    std::size_t full_prefix_blocks = 0;
    std::uint32_t tail_rows = 0;
    std::size_t total_needed_blocks = 0;
    std::span<std::uint32_t> out_read_blocks;
    std::span<std::uint32_t> out_write_blocks;
  };

  struct BlockAcquireResult {
    std::size_t read_count = 0;
    std::size_t write_count = 0;
    std::optional<std::uint32_t> cow_source_block;
  };

  struct TurnResourceRelease {
    std::optional<std::uint32_t> backing_slice_idx;
    std::uint64_t backing_id = 0;
    std::span<const std::uint32_t> read_blocks;
    std::span<const std::uint32_t> write_blocks;
    std::optional<std::uint32_t> cow_source_block;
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

  // Atomically acquires the complete block table (read-only shared prefix refs,
  // optional partial-tail source ref, and all required disjoint writable suffix
  // blocks), evicting LRU unpinned idle snapshots only if needed. Returns
  // std::nullopt with zero partial mutations if full capacity is unavailable.
  static std::optional<BlockAcquireResult> acquire_turn_blocks(
      SequenceCachePool& pool, const BlockAcquireRequest& req) noexcept;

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

  // Releases all active-turn references (backing slice, read/write/CoW blocks,
  // private/base logits slots) in O(1), immediately returning any resource
  // whose last snapshot and active reference retired to its O(1) free list.
  static void release_turn_resources(SequenceCachePool& pool,
                                     const TurnResourceRelease& rel) noexcept;

  // True iff `backing_slice_count == 1` and that sole slice is currently held
  // by `backing_id`.
  static bool is_sole_backing_slice_held_by(const SequenceCachePool& pool,
                                            std::uint64_t backing_id) noexcept;
};

}  // namespace metallm::inference

#endif  // METALLM_SRC_INFERENCE_CACHE_RESOURCE_INTERNAL_HPP_
