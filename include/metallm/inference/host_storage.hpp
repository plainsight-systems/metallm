#ifndef METALLM_INFERENCE_HOST_STORAGE_HPP_
#define METALLM_INFERENCE_HOST_STORAGE_HPP_

#include <cstddef>
#include <cstdint>

#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::inference {

// Single specification of host storage needs derived from tokenizer
// requirements, context/output limits, output queue bounds and concurrency.
// Shared identically by the execution/resource planner and InferenceEngine
// pool creation so planned host pool sizes match bound runtime pools.
struct HostStorageSpec {
  tokenizer::TokenizerResourceRequirements tokenizer_resources;
  std::uint32_t worker_limit = 1;
  std::size_t scratch_pool_size = 1;
  std::size_t max_in_flight_requests = 4;
  std::uint64_t max_context_tokens = 0;
  std::uint32_t max_output_tokens = 4096;
  std::size_t max_output_text_bytes = 64U << 10U;
  std::size_t max_output_queue_bytes = 64U << 10U;
  std::size_t max_cache_entries = 64;
  std::size_t max_state_owners = 0;
  std::size_t max_checkpoints_per_owner = 8;
  std::size_t max_stop_strings = 16;
  std::size_t max_stop_string_bytes = 256;
  std::size_t max_stop_tokens = 64;
  // Bounded host scheduler tables: max input tokens per Metal batch, max
  // concurrently tracked device submissions, max physical scratch/handoff
  // placements tracked in the coordinator's lease table, KV block granularity
  // for block-table and copy-on-write tracking, and independent retained-logits
  // slot capacity (0 derives `max_cache_entries + worker_limit`).
  std::uint32_t max_batch_tokens = 512;
  std::uint32_t max_in_flight_submissions = 4;
  std::size_t max_scratch_placements = 64;
  std::uint32_t kv_block_tokens = 16;
  std::size_t max_retained_logits_slots = 0;
  // Number of distinct physical state groups (full-history pages, sliding-
  // window pages, fixed checkpoint slots) and explicitly GPU-funded fixed
  // checkpoint slots (working + retained).
  std::uint32_t physical_group_count = 1;
  std::uint32_t max_gpu_checkpoint_slots = 0;
  friend bool operator==(const HostStorageSpec&,
                         const HostStorageSpec&) = default;
};

struct HostStorageRequirements {
  std::uint64_t tokenizer_resident_bytes = 0;
  std::uint64_t tokenizer_runtime_binding_bytes = 0;
  // Includes actual contiguous scratch arena backing overhead (allocator
  // block-header headroom + alignment), not just logical payload limits.
  std::uint64_t scratch_pool_bytes = 0;
  std::uint64_t worker_decoder_bytes = 0;
  std::uint64_t request_slot_bytes = 0;
  std::uint64_t request_pool_bytes = 0;
  // Preallocated sequence-cache host storage: token runs, snapshot slots,
  // published restore summaries, scoped radix nodes & scope partitions,
  // discrete checkpoint list nodes, idle LRU metadata, and retained-logits
  // slot tracking.
  std::uint64_t sequence_cache_bytes = 0;
  // Coordinator-owned waiting/ready queues, bounded request admission
  // candidates, active turn records, block tables, copy-on-write copy lists,
  // retained-logits slot tables, batch row maps, submission/completion
  // records, independent owner-delta buffers, and scratch/handoff lease tables.
  std::uint64_t scheduler_bytes = 0;
  std::uint64_t steady_state_pool_bytes = 0;
  std::uint64_t total_host_bytes = 0;
  friend bool operator==(const HostStorageRequirements&,
                         const HostStorageRequirements&) = default;
};

// Per-session host storage specification and requirements, tracked separately
// from engine worker/slot concurrency so planners scale sessions independently
// of worker_limit. Accounts strictly for session-retained storage (charged
// once per session); caller-owned buffers passed to `Session::messages()` or
// `Session::committed_tokens()` are excluded.
struct SessionStorageSpec {
  std::uint64_t max_context_tokens = 0;
  std::size_t max_history_messages = 0;
  std::size_t max_history_text_bytes = 0;
  // Session-retained tool definitions and sharing scope copied once at
  // `open_session()`.
  std::size_t tool_count = 0;
  std::size_t retained_tool_text_bytes = 0;
  std::size_t shared_prefix_scope_bytes = 0;
  friend bool operator==(const SessionStorageSpec&,
                         const SessionStorageSpec&) = default;
};

struct SessionStorageRequirements {
  std::uint64_t history_text_bytes = 0;
  std::uint64_t message_metadata_bytes = 0;
  std::uint64_t prompt_buffer_bytes = 0;
  std::uint64_t rollback_buffer_bytes = 0;
  // Retained session configuration: tool descriptor view table, copied tool
  // strings, and copied sharing scope (charged once per session).
  std::uint64_t session_config_bytes = 0;
  std::uint64_t total_session_bytes = 0;
  friend bool operator==(const SessionStorageRequirements&,
                         const SessionStorageRequirements&) = default;
};

// Operational capacity metrics are always populated. Diagnostic high-water
// (`*_peak_*`) fields are tracked only when METALLM_DIAGNOSTICS is enabled and
// compile completely out of Release builds (returning 0 with zero hot-path
// instructions or atomics).
struct HostStorageMetrics {
  std::size_t scratch_capacity = 0;
  std::size_t scratch_in_use = 0;
  std::size_t scratch_peak_in_use = 0;
  std::uint64_t scratch_peak_bytes = 0;
  std::size_t request_slot_capacity = 0;
  std::size_t request_slots_in_use = 0;
  std::size_t request_slots_peak_in_use = 0;
  std::size_t output_ring_peak_bytes = 0;
  std::size_t cache_capacity = 0;
  std::size_t cache_live_entries = 0;
  std::size_t cache_peak_entries = 0;
};

HostStorageRequirements compute_host_storage_requirements(
    const HostStorageSpec& spec);

SessionStorageRequirements compute_session_storage_requirements(
    const SessionStorageSpec& spec);

}  // namespace metallm::inference

#endif  // METALLM_INFERENCE_HOST_STORAGE_HPP_
