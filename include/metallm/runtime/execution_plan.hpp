#ifndef METALLM_RUNTIME_EXECUTION_PLAN_HPP_
#define METALLM_RUNTIME_EXECUTION_PLAN_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/inference/host_storage.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::runtime {

// User-facing workload settings. "Worker" means an active request; the cache
// budget covers persistent sequence state only. Defaulted trailing fields keep
// aggregate construction concise while allowing full host/session and ANE
// prefill configuration.
struct WorkloadSettings {
  std::uint64_t cache_budget_bytes = 0;
  std::uint32_t worker_limit = 0;
  std::uint64_t max_context_tokens = 0;
  std::uint32_t max_batch_tokens = 0;
  AnePrefillPolicy ane_prefill = AnePrefillPolicy::kAuto;

  // The effective output limit is capped at max_context_tokens. Zero selects
  // 4096 tokens before applying the cap.
  std::uint32_t max_output_tokens = 4096;
  // Zero selects 32 bytes per effective output token, capped at 4 MiB,
  // then raised to at least max_output_queue_bytes.
  std::uint32_t max_output_text_bytes = 0;
  std::uint32_t max_output_queue_bytes = 64U << 10U;
  // Zero reserves two request slots per effective worker, with a minimum
  // of four. Explicit limits reserve at least one slot per effective worker.
  std::uint32_t max_in_flight_requests = 0;
  // Zero reserves one scratch slot per effective worker. Explicit limits
  // are capped at the effective worker count.
  std::uint32_t scratch_pool_size = 0;
  std::uint32_t max_cache_entries = 64;
  std::uint32_t max_stop_strings = 16;
  std::uint32_t max_stop_string_bytes = 256;
  std::uint32_t max_stop_tokens = 64;

  // Per-session retained storage reserved alongside the engine (0 sessions
  // charges no session storage).
  std::uint32_t reserved_sessions = 0;
  // Zero selects max_context_tokens / 4, clamped to 64–4096 messages.
  std::uint32_t session_max_history_messages = 0;
  // Zero selects eight bytes per context token, clamped to 64 KiB–8 MiB,
  // then raised to at least the effective output text limit plus 64 KiB.
  std::uint32_t session_max_history_text_bytes = 0;
  std::uint32_t session_tool_count = 0;
  std::uint32_t session_retained_tool_text_bytes = 0;
  std::uint64_t session_shared_prefix_scope_bytes = 0;

  // Explicit GPU-funded retained checkpoint slots beyond per-worker active
  // fixed-state working slots (e.g., Qwen4 recurrent/conv/indexer-tail/PLE
  // snapshots). Host `max_cache_entries` bounds metadata records only and
  // NEVER funds GPU checkpoint storage.
  std::uint32_t gpu_retained_checkpoint_slots = 0;
  // Optional extra GPU pages per paged physical group funded beyond the peak
  // per-worker active context/window requirement (for pinned readers and
  // retained prefixes). Charged explicitly inside `cache_budget_bytes`.
  std::uint32_t extra_paged_cache_pages = 0;

  // Diagnostic/profiling runs get a distinct plan identity so diagnostic
  // settings never alias or pollute standard production plans.
  bool diagnostic_mode = false;

  friend bool operator==(const WorkloadSettings&,
                         const WorkloadSettings&) = default;
};

// Byte accounting for one candidate load. Unified categories are disjoint.
// `metal_steady_bytes` and `metal_peak_bytes` track the combined live Metal
// working set independently; shared Metal buffers count once in unified totals
// and once in Metal totals because they represent one physical allocation.
struct MemoryEstimate {
  std::uint64_t source_weight_bytes = 0;   // Page-aligned mapped spans.
  std::uint64_t derived_weight_bytes = 0;  // Transformed Metal weights.
  std::uint64_t state_bytes = 0;           // Persistent sequence state pool.
  std::uint64_t scratch_bytes = 0;         // Metal scratch & handoff arenas.
  std::uint64_t cache_transfer_bytes = 0;  // Dedicated cache transfer staging &
                                           // command metadata buffers.
  std::uint64_t ane_weight_bytes = 0;      // Non-shared ANE weights.
  std::uint64_t ane_scratch_bytes = 0;     // ANE-only scratch & staging.
  std::uint64_t host_overhead_bytes = 0;   // Steady host-side overhead.
  std::uint64_t preparation_peak_bytes = 0;  // Transient unified peak on load.
  std::uint64_t metal_steady_bytes = 0;      // Combined live Metal working set.
  std::uint64_t metal_peak_bytes = 0;        // Transient Metal peak on load.

  std::uint64_t steady_bytes() const;
  std::uint64_t peak_bytes() const;
  std::uint64_t metal_steady() const { return metal_steady_bytes; }
  std::uint64_t metal_peak() const { return metal_peak_bytes; }

  friend bool operator==(const MemoryEstimate&,
                         const MemoryEstimate&) = default;
};

// Canonical logical operation kind in a persisted model graph.
enum class GraphOpKind : std::uint8_t {
  kTokenEmbedding,
  kAttention,
  kLinearAttention,
  kFeedForward,
  kMixtureOfExperts,
  kNorm,
  kPerLayerEmbedding,
  kHyperConnection,
  kOutputProjection,
  kCustom,
  kResidualAdd,
};

struct GraphTensorView {
  std::uint32_t binding_index = 0;
  std::optional<std::string> auxiliary_name;
  std::uint32_t tensor_index = 0;
  std::uint32_t file_index = 0;
  std::uint64_t byte_offset = 0;
  std::uint64_t byte_length = 0;
  Encoding encoding = Encoding::kF16;
  std::vector<std::uint64_t> shape;
  friend bool operator==(const GraphTensorView&,
                         const GraphTensorView&) = default;
};

struct GraphStateOwner {
  std::uint32_t state_id = 0;
  std::uint32_t owner_id = 0;
  std::optional<std::uint32_t> alias_of_state_id;
  std::uint32_t layer = 0;
  models::StateRole role = models::StateRole::kKeyValueCache;
  friend bool operator==(const GraphStateOwner&,
                         const GraphStateOwner&) = default;
};

struct GraphOp {
  std::uint32_t id = 0;
  std::optional<std::uint32_t> layer;
  GraphOpKind kind = GraphOpKind::kCustom;
  std::string name;
  std::vector<std::uint32_t> weight_bindings;
  std::vector<std::uint32_t> state_ids;
  std::vector<std::uint32_t> dependencies;  // Preceding GraphOp::id values.
  friend bool operator==(const GraphOp&, const GraphOp&) = default;
};

// Immutable, persisted logical graph compiled from a ResolvedModel. Contains
// only stable IDs, offsets, tensor views, physical state owners and explicit
// op dependencies; never contains process-local pointers or leases.
struct LogicalGraph {
  std::uint32_t format_version = 1;
  std::string graph_id;
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  std::string family;
  std::vector<GraphTensorView> tensor_views;
  std::vector<GraphStateOwner> state_owners;
  std::vector<GraphOp> ops;
  friend bool operator==(const LogicalGraph&, const LogicalGraph&) = default;
};

// One weight view positioned inside a page-aligned mapped file span.
struct MappedWeightView {
  std::uint32_t binding = 0;
  std::optional<std::string> auxiliary_name;
  std::uint32_t tensor = 0;
  std::uint64_t offset_in_span = 0;
  std::uint64_t byte_length = 0;
  friend bool operator==(const MappedWeightView&,
                         const MappedWeightView&) = default;
};

// One page-aligned no-copy mapped file span honoring device `page_size` and
// `max_buffer_length`. Derived once and consumed by both assessment and Metal
// preparation so byte accounting matches actual mapped buffers exactly.
struct MappedWeightSpan {
  std::uint32_t file_index = 0;
  std::uint64_t map_offset = 0;  // Multiple of page_size.
  std::uint64_t map_length = 0;  // Multiple of page_size, <= max_buffer_length.
  std::vector<MappedWeightView> views;
  friend bool operator==(const MappedWeightSpan&,
                         const MappedWeightSpan&) = default;
};

struct MappedWeightPlan {
  std::vector<MappedWeightSpan> spans;
  // Exact sum of `span.map_length` across `spans` (each page in a file is
  // charged at most once, including gaps wrapped within one span).
  std::uint64_t total_mapped_bytes = 0;
  friend bool operator==(const MappedWeightPlan&,
                         const MappedWeightPlan&) = default;
};

// One preallocated scratch or handoff arena (or dedicated whole-buffer slot).
struct ScratchArenaSpec {
  std::uint32_t arena_id = 0;
  ExecutionTarget target = ExecutionTarget::kMetal;
  bool whole_buffer = false;
  bool cpu_visible = false;
  bool metal_resident = true;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 256;
  friend bool operator==(const ScratchArenaSpec&,
                         const ScratchArenaSpec&) = default;
};

struct ScratchPlacement {
  std::uint32_t buffer_id = 0;
  std::string name;
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  ExecutionTarget target = ExecutionTarget::kMetal;
  std::uint32_t arena_id = 0;
  std::uint64_t offset = 0;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 256;
  std::int32_t first_step = 0;
  std::int32_t last_step = 0;
  bool whole_buffer = false;
  bool cpu_visible = false;
  bool metal_resident = true;
  ScratchBufferRole role = ScratchBufferRole::kGeneral;
  std::uint32_t slot_index = 0;
  friend bool operator==(const ScratchPlacement&,
                         const ScratchPlacement&) = default;
};

struct ScratchLayoutPlan {
  std::vector<ScratchArenaSpec> arenas;
  std::vector<ScratchPlacement> placements;
  std::uint64_t total_metal_bytes = 0;
  std::uint64_t total_ane_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t peak_live_metal_bytes = 0;
  std::uint64_t peak_live_ane_bytes = 0;
  bool prefill_decode_overlap = false;
  std::uint32_t prediction_slots = 1;
  std::uint32_t output_slots = 1;
  std::uint32_t state_slots = 1;
  std::uint32_t staging_slots = 1;
  friend bool operator==(const ScratchLayoutPlan&,
                         const ScratchLayoutPlan&) = default;
};

// Persisted physical allocation range for one non-alias state owner inside the
// model's persistent state pool. Semantic aliases share `owner_id` and are
// recorded in `alias_state_ids`. Driven directly into Metal state pool
// allocation during `prepare()`.
// Invariants:
//  - `offset` is aligned to `alignment`.
//  - `per_sequence_bytes` is the aligned per-sequence stride (including
//    `fixed_metadata_bytes` and rounded up to `alignment`) so every sequence
//    payload `offset + seq * per_sequence_bytes` satisfies `alignment`.
//  - For paged KV / sliding-window KV owners, `block_tokens > 0`,
//    `block_stride_bytes > 0`, and `block_count` gives the total physical
//    blocks across `total_bytes` (`blocks_per_sequence *
//    effective_max_sequences`); each live block ID `b < block_count` maps
//    deterministically inside
//    `[offset, offset + total_bytes)`.
//  - For fixed-size state owners, `block_tokens == 0`,
//    `block_stride_bytes == per_sequence_bytes`, and
//    `block_count == effective_max_sequences`.
//  - Combined physical state pool bytes across all buffers (including inter-
//    owner alignment padding and persistent retained-logits storage) never
//    exceed `settings.cache_budget_bytes`.
struct StateOwnerRange {
  std::uint32_t owner_id = 0;
  std::uint32_t primary_state_id = 0;
  std::vector<std::uint32_t> alias_state_ids;
  std::uint32_t physical_group_id = 0;
  CacheStorageAccess storage_access = CacheStorageAccess::kPrivateGpu;
  std::uint32_t buffer_index = 0;  // 0-based state pool buffer index.
  std::uint64_t offset = 0;        // Aligned byte offset within that buffer.
  std::uint64_t per_sequence_bytes = 0;
  std::uint64_t total_bytes =
      0;  // Total pool bytes allocated for this owner across all pages/slots.
  std::uint64_t alignment = 1;
  Encoding encoding = Encoding::kF16;
  std::uint32_t block_tokens = 0;
  std::uint32_t token_to_row_divisor = 1;  // 1 for KV, compress_ratio for idx.
  std::uint64_t block_stride_bytes = 0;
  std::uint32_t block_count = 0;
  std::uint32_t first_plane_index = 0;
  std::uint32_t plane_count = 0;
  friend bool operator==(const StateOwnerRange&,
                         const StateOwnerRange&) = default;
};

// Physical descriptor for one plane (separate K, separate V, compressed index
// keys, or fixed-size tensor) belonging to one non-alias state owner and one
// PhysicalStateGroup.
// Invariants:
//  - For paged KV planes (`kKey`, `kValue`), layout is token-major
//    `[physical_page, token_in_page, heads, head_dim]` with contiguous
//    channels, `token_to_row_divisor == 1`, `rows_per_page ==
//    logical_page_tokens`, and `row_stride_bytes >= heads * head_dim *
//    elem_bytes`.
//  - For compressed index planes (`kCompressedIndexKey`), `token_to_row_divisor
//    == compress_ratio` (e.g., 4), `rows_per_page == logical_page_tokens /
//    token_to_row_divisor`, and logical page IDs are shared with the full-
//    history KV group.
//  - Physical page/slot ID `p < page_or_slot_count` maps to byte offset
//    `base_offset + p * page_or_slot_stride_bytes` inside state pool buffer
//    `buffer_index`.
//  - `direct_ane_compatible` is true iff `access == kSharedCpuGpu`,
//    `encoding == kF16`, `order == kPageTokenHeadChannel`, and
//    `page_or_slot_stride_bytes == rows_per_page * row_stride_bytes` so a
//    contiguous run of `R` pages forms one dense `[R * rows_per_page, heads,
//    head_dim]` Core ML view without copying.
struct CachePlaneSpec {
  std::uint32_t plane_index = 0;
  std::uint32_t owner_index = 0;
  std::uint32_t owner_id = 0;
  std::uint32_t primary_state_id = 0;
  std::uint32_t physical_group_id = 0;
  CachePlaneKind kind = CachePlaneKind::kKey;
  CachePlaneOrder order = CachePlaneOrder::kPageTokenHeadChannel;
  CacheStorageAccess access = CacheStorageAccess::kPrivateGpu;
  Encoding encoding = Encoding::kF16;
  std::uint32_t buffer_index = 0;
  std::uint64_t base_offset = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t alignment = 1;
  std::uint32_t logical_page_tokens = kDefaultCachePageTokens;
  std::uint32_t token_to_row_divisor = 1;
  std::uint32_t rows_per_page = kDefaultCachePageTokens;
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint64_t row_stride_bytes = 0;
  std::uint64_t page_or_slot_stride_bytes = 0;
  std::uint32_t page_or_slot_count = 0;
  std::uint64_t window_tokens = 0;
  bool direct_ane_compatible = false;
  friend bool operator==(const CachePlaneSpec&,
                         const CachePlaneSpec&) = default;
};

// One physical storage lifetime group sharing group-relative page IDs (for
// full-history or sliding-window paged pools) or checkpoint slot IDs (for
// fixed-size recurrent, convolution, indexer-tail, and n-gram state).
// Independent of `StateProgressGroup`: owners that advance together may reside
// in separate physical groups to retire pages on different lifetimes.
struct PhysicalStateGroup {
  std::uint32_t group_id = 0;
  CachePhysicalGroupKind kind = CachePhysicalGroupKind::kFullHistoryPages;
  CacheStorageAccess access = CacheStorageAccess::kPrivateGpu;
  std::uint32_t logical_page_tokens = kDefaultCachePageTokens;
  std::uint64_t window_tokens = 0;
  std::uint64_t overlap_tokens = 0;
  // Minimum live pages (or working slots = 1) per active sequence at peak
  // context/window + overlap.
  std::uint32_t min_live_per_sequence = 0;
  // Total physical pages or fixed slots allocated for this group.
  std::uint32_t capacity_count = 0;
  // For kFixedCheckpointSlots: active worker slots vs explicitly GPU-funded
  // retained checkpoint slots (`capacity_count == working_slot_count +
  // retained_checkpoint_slot_count`).
  std::uint32_t working_slot_count = 0;
  std::uint32_t retained_checkpoint_slot_count = 0;
  std::uint64_t bytes_per_page_or_slot = 0;
  std::uint64_t total_group_bytes = 0;
  std::vector<std::uint32_t> owner_indices;
  std::vector<std::uint32_t> plane_indices;
  friend bool operator==(const PhysicalStateGroup&,
                         const PhysicalStateGroup&) = default;
};

// Planned GPU cache transfer backing (staging slices, command parameter
// buffers, plane descriptor tables, and device page tables) sized once from
// the assessed plan, charged in `MemoryEstimate` and `ReservationLedger`, and
// allocated once during `prepare()` so `MetalCacheRuntime` binds strictly to
// budgeted `PreparedModel` buffers with zero ad-hoc allocations.
struct CacheTransferResourceSpec {
  std::uint32_t command_slot_count = 2;
  std::uint32_t staging_slot_count = 2;
  std::uint64_t staging_bytes_per_slot = 0;
  std::uint64_t total_staging_bytes = 0;
  std::uint32_t max_dispatches_per_slot = 64;
  std::uint32_t plane_descs_per_slot = 0;
  std::uint32_t page_table_entries_per_slot = 0;
  std::uint64_t command_metadata_bytes_per_slot = 0;
  std::uint64_t total_command_metadata_bytes = 0;
  // True when staging slices bind directly into planned `ScratchBufferRole::
  // kStaging` scratch arenas (charged in `MemoryEstimate::scratch_bytes`).
  bool uses_planned_scratch_staging = false;
  // Additional shared Metal buffer bytes allocated inside `PreparedModel`
  // beyond `scratch_arenas` (command metadata + dedicated staging when
  // `uses_planned_scratch_staging == false`); matches
  // `MemoryEstimate::cache_transfer_bytes` byte-for-byte.
  std::uint64_t dedicated_buffer_bytes = 0;
  friend bool operator==(const CacheTransferResourceSpec&,
                         const CacheTransferResourceSpec&) = default;
};

// Complete persisted physical cache geometry compiled once at configuration,
// validated at reopen/assessment, bound to real Metal buffers at load, and
// consumed directly by admission and execution without re-discovery.
struct CachePoolGeometry {
  std::uint32_t logical_page_tokens = kDefaultCachePageTokens;
  // Independent kernel attention work tile (0 when unspecified); never coupled
  // to `logical_page_tokens`.
  std::uint32_t attention_tile_tokens = 0;
  // Host VM page size kept explicitly separate from logical cache page length.
  std::uint64_t vm_page_size = 0;
  std::vector<PhysicalStateGroup> physical_groups;
  std::vector<CachePlaneSpec> planes;
  CacheTransferResourceSpec transfer_resources;
  std::uint64_t total_page_pool_bytes = 0;
  std::uint64_t total_fixed_working_bytes = 0;
  std::uint64_t total_retained_checkpoint_bytes = 0;
  std::uint64_t total_metadata_bytes = 0;
  std::uint64_t total_pool_bytes = 0;
  bool supports_direct_ane_kv = false;
  bool supports_staged_ane_kv = false;
  std::uint64_t geometry_digest = 0;
  friend bool operator==(const CachePoolGeometry&,
                         const CachePoolGeometry&) = default;
};

// Computes the worst-case distinct `page_tokens`-sized pages required across
// all positions `<= max_context_tokens` for a sliding window of width
// `window_tokens` with `overlap_tokens` concurrent append tokens (accounting
// for partial-page wrap at misaligned positions such as 1,025 -> 65 pages and
// 1,025 + 256 -> 81 pages for W=1024, B=16).
std::optional<std::uint64_t> checked_peak_window_pages(
    std::uint64_t max_context_tokens, std::uint64_t window_tokens,
    std::uint64_t overlap_tokens, std::uint32_t page_tokens) noexcept;

// Persisted physical allocation range for persistent retained-logits rows in
// the model's GPU state pool (independent of reusable projection scratch).
// Budgeted from prepared vocabulary size, encoding, alignment, and remaining
// `cache_budget_bytes`, and charged once across unified and Metal budgets in
// `MemoryEstimate::state_bytes`.
struct RetainedLogitsPoolSpec {
  std::uint32_t buffer_index = 0;  // Dedicated state pool buffer index.
  std::uint64_t offset = 0;        // Aligned byte offset within that buffer.
  std::uint32_t slot_count = 0;    // 0 when unbudgeted / ineligible.
  std::uint64_t vocab_size = 0;
  std::uint64_t row_stride_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t alignment = 256;
  Encoding encoding = Encoding::kF16;
  friend bool operator==(const RetainedLogitsPoolSpec&,
                         const RetainedLogitsPoolSpec&) = default;
};

// Restore eligibility rule compiled once at configuration for each physical
// non-alias state owner in `models::ResolvedModel::state`.
enum class StateRestoreRule : std::uint8_t {
  // Full-history or compressed KV: any prefix position `<= processed_position`
  // is jointly restorable.
  kFullHistory,
  // Sliding-window KV: restorable at `processed_position`, at an explicit saved
  // checkpoint, or at any position `P <= processed_position` whose full window
  // `[max(0, P - window_tokens), P)` remains retained (`earliest_retained <=
  // max(0, P - window_tokens)`).
  kSlidingWindow,
  // Fixed-size recurrent, convolutional, or PLE n-gram state: restorable ONLY
  // at explicit saved checkpoint positions (never arbitrary truncation).
  kSparseCheckpoint,
};

// Prepared direct binding and compiled restore rule for one distinct physical
// (non-alias) state owner. Semantic aliases are resolved once at configuration
// into `alias_state_ids` and never re-discovered during admission or decode.
struct PreparedStateOwner {
  std::uint32_t owner_index = 0;       // Dense 0-based index in `owners`.
  std::uint32_t owner_id = 0;          // Physical owner_id (matches range).
  std::uint32_t primary_state_id = 0;  // Matches `models::StateSpec::id`.
  std::vector<std::uint32_t> alias_state_ids;
  models::StateRole role = models::StateRole::kKeyValueCache;
  StateRestoreRule restore_rule = StateRestoreRule::kFullHistory;
  std::uint64_t window_tokens = 0;  // Positive iff kSlidingWindow.
  std::uint32_t progress_group = 0;
  std::uint32_t physical_group_id = 0;
  std::uint32_t first_plane_index = 0;
  std::uint32_t plane_count = 0;
  // True when a successful row step advances this owner uniformly by
  // `consumed_tokens` (sliding-window earliest updates deterministically as
  // `max(0, pos - window_tokens)` unless overridden by an explicit owner
  // delta). Sparse fixed-state owners still advance their watermark with the
  // row, while saved checkpoints are reported only as independent deltas.
  bool advances_uniformly = true;
  friend bool operator==(const PreparedStateOwner&,
                         const PreparedStateOwner&) = default;
};

// Group of distinct state owners sharing identical restore semantics and
// uniform progress behavior so decode advances them together with one row
// update rather than per-owner loops.
struct StateProgressGroup {
  std::uint32_t group_id = 0;
  StateRestoreRule restore_rule = StateRestoreRule::kFullHistory;
  std::uint64_t window_tokens = 0;
  std::vector<std::uint32_t> owner_indices;
  friend bool operator==(const StateProgressGroup&,
                         const StateProgressGroup&) = default;
};

// Immutable compiled structural state-owner layout, alias map, restore rules,
// progress groups, and physical group/plane topology persisted inside
// `ExecutionPlan` and bound into `SequenceExecutionIdentity` and
// `SequenceCachePool` at load. Independent of pool capacity (`worker_limit` /
// `cache_budget_bytes`) so resizing pools preserves structural layout identity
// while changes to owners, aliases, restore rules, page size, precision, order,
// row transforms, or access change `layout_digest`.
struct PreparedStateLayout {
  std::vector<PreparedStateOwner> owners;
  std::vector<StateProgressGroup> groups;
  std::uint32_t logical_page_tokens = kDefaultCachePageTokens;
  std::uint32_t attention_tile_tokens = 0;
  std::uint32_t full_history_owner_count = 0;
  std::uint32_t sliding_window_owner_count = 0;
  std::uint32_t sparse_checkpoint_owner_count = 0;
  bool all_uniform_full_history = true;
  // Deterministic 64-bit digest over canonical owners, aliases, restore rules,
  // window widths, progress groups, and structural physical cache geometry.
  // Bound into `SequenceExecutionIdentity` so incompatible layouts never match
  // cached snapshots.
  std::uint64_t layout_digest = 0;
  friend bool operator==(const PreparedStateLayout&,
                         const PreparedStateLayout&) = default;
};

// Compiles a canonical `PreparedStateLayout` from `model.state` (and optional
// planned `StateOwnerRange` / `CachePoolGeometry`), resolving aliases, direct
// dense owner indices, restore rules, progress groups, physical groups, and
// `layout_digest` once.
PreparedStateLayout compile_prepared_state_layout(
    const models::ResolvedModel& model,
    std::span<const StateOwnerRange> ranges = {},
    const CachePoolGeometry* cache_geometry = nullptr);

// One ordered scheduled operation inside a compiled prefill or decode phase
// schedule, referencing logical graph op IDs, weight bindings, physical state
// owner reads/writes, per-operation live scratch placements, and explicit step
// dependencies.
struct ScheduledStep {
  std::uint32_t step_index = 0;
  std::uint32_t graph_op_id = 0;
  std::optional<std::uint32_t> layer;
  GraphOpKind op_kind = GraphOpKind::kCustom;
  std::string name;
  ExecutionTarget target = ExecutionTarget::kMetal;
  std::vector<std::uint32_t> weight_bindings;
  std::vector<std::uint32_t> state_owner_reads;
  std::vector<std::uint32_t> state_owner_writes;
  std::vector<std::uint32_t> scratch_buffer_ids;
  std::vector<std::uint32_t> dependencies;  // Preceding step_index values.
  friend bool operator==(const ScheduledStep&, const ScheduledStep&) = default;
};

// Ordered phase schedule (fresh prefill, resumed prefill, retained Metal
// fallback prefill, or decode) compiled from the LogicalGraph and persisted
// inside the immutable ExecutionPlan.
// Invariants:
//  - `program_assets` lists the persisted program asset keys required by this
//    compiled variant; every key is present in
//    `ExecutionPlan::program_assets()`.
//  - Output projection (`kOutputProjection`), sampling, and decode always
//    target `ExecutionTarget::kMetal`.
//  - Each step's `scratch_buffer_ids` contains only backed placements matching
//    that step's execution target, consumer phase, and active `[first_step,
//    last_step]` lifetime.
struct PhaseSchedule {
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  ExecutionTarget default_target = ExecutionTarget::kMetal;
  std::vector<std::string> program_assets;
  std::vector<ScheduledStep> steps;
  friend bool operator==(const PhaseSchedule&, const PhaseSchedule&) = default;
};

// Derived weight asset identity bound into a persisted ExecutionPlan.
struct TransformAssetBinding {
  std::uint32_t transform_id = 0;
  std::string derived_key;
  std::uint64_t output_bytes = 0;
  std::uint64_t alignment = 1;
  Encoding output_encoding = Encoding::kF16;
  bool metal_resident = true;
  friend bool operator==(const TransformAssetBinding&,
                         const TransformAssetBinding&) = default;
};

// Shared library preview for CLI and future server/UI prefill placement
// selectors. Compares the requested policy against Metal-only execution at
// identical workload limits without mutating store state.
struct PrefillPlacementPreview {
  AnePrefillPolicy requested_policy = AnePrefillPolicy::kAuto;
  bool ane_available = false;
  bool ane_fresh_eligible = false;
  bool ane_resumed_eligible = false;
  ExecutionTarget recommended_fresh_target = ExecutionTarget::kMetal;
  ExecutionTarget recommended_resumed_target = ExecutionTarget::kMetal;
  ExecutionTarget selected_fresh_target = ExecutionTarget::kMetal;
  ExecutionTarget selected_resumed_target = ExecutionTarget::kMetal;
  bool policy_accepted = true;
  bool reload_required = false;
  std::uint64_t metal_only_steady_bytes = 0;
  std::uint64_t metal_only_peak_bytes = 0;
  std::uint64_t selected_steady_bytes = 0;
  std::uint64_t selected_peak_bytes = 0;
  std::int64_t steady_delta_bytes = 0;
  std::int64_t peak_delta_bytes = 0;
  std::optional<MeasuredPlacementEvidence> measured_evidence;
  std::vector<std::string> reasons;
  friend bool operator==(const PrefillPlacementPreview&,
                         const PrefillPlacementPreview&) = default;
};

namespace planning_internal {
struct ExecutionPlanAccess;
}  // namespace planning_internal

// Persisted, immutable execution plan compiled during model configuration.
// Distinct from a live `LoadPlan`: an ExecutionPlan contains only immutable
// IDs, offsets, asset keys, state owner ranges, ordered phase schedules, layout
// geometry, and byte requirements. Live eligibility, reservations, mappings,
// leases and device buffers remain process-local.
// Invariants:
//  - Non-default-constructible and read-only after construction; callers cannot
//    mutate settings, requirements, layout, schedules, or plan identity after
//    configuration or load.
//  - `plan_id()` is scoped to every effective schedule, asset, and storage
//    dependency and excludes requested ANE policy choices that resolve to the
//    same effective placement and layout.
//  - Copying is O(1) and shares the immutable payload.
class ExecutionPlan {
 public:
  ExecutionPlan() = delete;
  ExecutionPlan(const ExecutionPlan&) = default;
  ExecutionPlan& operator=(const ExecutionPlan&) = default;
  ~ExecutionPlan() = default;

  std::uint32_t format_version() const;
  std::string_view plan_id() const;
  std::string_view graph_id() const;
  const models::ArtifactId& artifact_id() const;
  const models::ModelSelection& selection() const;
  std::string_view implementation_id() const;
  std::uint32_t implementation_version() const;
  std::string_view backend_compatibility_key() const;
  std::uint64_t device_registry_id() const;
  std::uint64_t device_page_size() const;
  std::uint64_t device_max_buffer_length() const;
  std::string_view os_build() const;
  bool diagnostic_mode() const;
  const WorkloadSettings& settings() const;
  AnePrefillPolicy requested_ane_prefill_policy() const;
  std::uint32_t effective_max_sequences() const;
  const PrefillPlacementPreview& prefill_preview() const;
  const std::optional<AnePrefillCapability>& ane_capability() const;
  const DecodeLookaheadPlan& decode_lookahead() const;
  const MappedWeightPlan& mapped_source_weights() const;
  const std::vector<TransformAssetBinding>& transform_assets() const;
  const std::vector<std::string>& program_assets() const;
  const ExecutionRequirements& requirements() const;
  const std::vector<StateOwnerRange>& state_owner_ranges() const;
  const CachePoolGeometry& cache_geometry() const;
  const RetainedLogitsPoolSpec& retained_logits_pool() const;
  const PreparedStateLayout& state_layout() const;
  const PhaseSchedule& prefill_schedule() const;
  const PhaseSchedule& resumed_prefill_schedule() const;
  // Compiled Metal prefill schedule when Metal is selected for fresh/resumed
  // prefill or retained as a fallback path; nullptr otherwise.
  const PhaseSchedule* fallback_prefill_schedule() const;
  // Selects the compiled prefill schedule matching `prefix_position` (0 for
  // fresh, >0 for resumed) or the retained Metal fallback when requested and
  // available.
  const PhaseSchedule& select_prefill_schedule(
      std::uint64_t prefix_position, bool use_metal_fallback = false) const;
  const PhaseSchedule& decode_schedule() const;
  const ScratchLayoutPlan& scratch_layout() const;
  const std::optional<tokenizer::TokenizerResourceRequirements>&
  tokenizer_resources() const;
  const inference::HostStorageSpec& host_storage_spec() const;
  const inference::HostStorageRequirements& host_storage_requirements() const;
  const inference::SessionStorageSpec& session_storage_spec() const;
  const inference::SessionStorageRequirements& session_storage_requirements()
      const;
  const MemoryEstimate& estimate() const;

  friend bool operator==(const ExecutionPlan& lhs, const ExecutionPlan& rhs);

  struct Data;

 private:
  friend struct planning_internal::ExecutionPlanAccess;
  explicit ExecutionPlan(std::shared_ptr<const Data> data);

  std::shared_ptr<const Data> data_;
};

// Lease-free configuration readiness status reported by catalog and CLI.
// Distinct from artifact download, inspection, tokenizer readiness, and live
// capacity eligibility.
struct ConfigurationReadiness {
  enum class Status : std::uint8_t {
    kReady,         // Compatible persisted plan & assets exist for this host.
    kMissing,       // No active configuration has been published yet.
    kIncompatible,  // Persisted plan does not match device, OS, or assets.
    kIncomplete,    // No runnable backend or complete cost data available.
  };

  Status status = Status::kMissing;
  std::string plan_id;
  std::string implementation_id;
  AnePrefillPolicy ane_prefill_policy = AnePrefillPolicy::kAuto;
  ExecutionTarget recommended_fresh_target = ExecutionTarget::kMetal;
  ExecutionTarget selected_fresh_target = ExecutionTarget::kMetal;
  ExecutionTarget selected_resumed_target = ExecutionTarget::kMetal;
  std::string detail;
  friend bool operator==(const ConfigurationReadiness&,
                         const ConfigurationReadiness&) = default;
};

struct ConfigurationOutcome {
  ConfigurationReadiness readiness;
  std::optional<ExecutionPlan> plan;
  std::optional<PrefillPlacementPreview> preview;
  bool reused_graph = false;
  bool reused_plan = false;
  std::uint32_t transforms_executed = 0;
  std::uint32_t transforms_reused = 0;
  std::uint32_t program_assets_prepared = 0;
  std::uint32_t program_assets_reused = 0;
};

// Derives the canonical Round 1 host and session storage specifications from
// `model`, `WorkloadSettings`, effective concurrent worker count, and optional
// compiled tokenizer resource requirements. Used identically by planning and
// engine creation so planned and bound host storage agree byte-for-byte.
inference::HostStorageSpec derive_host_storage_spec(
    const models::ResolvedModel& model, const WorkloadSettings& settings,
    std::uint32_t effective_max_sequences,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources);

inference::SessionStorageSpec derive_session_storage_spec(
    const WorkloadSettings& settings,
    const inference::HostStorageSpec& host_spec);

// Compiles an immutable LogicalGraph from a ResolvedModel.
Result<LogicalGraph> compile_logical_graph(const models::ResolvedModel& model);

// Loads an existing valid persisted LogicalGraph or compiles and atomically
// publishes it under `derived/graphs/<graph_id>/graph.json`.
Result<LogicalGraph> load_or_compile_logical_graph(
    const models::ModelStore& store, const models::ResolvedModel& model,
    bool* reused_out = nullptr);

// Derives page-aligned, buffer-limit-compliant mapped spans for all
// `kSourceBytes` placements in `requirements`. Each source file page is
// charged once; gaps wrapped inside one span are included in `map_length` and
// `total_mapped_bytes`. Used by both assessment and Metal preparation.
Result<MappedWeightPlan> derive_mapped_weight_spans(
    const models::ResolvedModel& model,
    const ExecutionRequirements& requirements, std::uint64_t page_size,
    std::uint64_t max_buffer_length);

// Plans aligned scratch and handoff arenas from a backend schedule using
// offline interval packing (Greedy-by-Size best-fit). Whole-buffer specs get
// dedicated arena slots; views and async readers extend lifetime through
// `last_step`; reuse occurs strictly after `last_step`.
Result<ScratchLayoutPlan> plan_scratch_layout(
    const ScratchScheduleSpec& schedule, std::uint64_t max_buffer_length);

// Computes the exact prefill handoff contract for `suffix_tokens` > 0 valid
// tokens starting at `prefix_position`. Selects fresh vs resumed placement
// according to `plan.prefill_preview`, computes padded last-chunk counts, and
// sets state position to P+N and final normalized row position to P+N-1.
Result<PrefillHandoffContract> plan_prefill_handoff(
    const ExecutionPlan& plan, std::uint64_t prefix_position,
    std::uint64_t suffix_tokens);

// Persists or loads the installation's fixed hardware/OS profile under
// `derived/installation-profile.json`.
Result<void> record_installation_profile(const models::ModelStore& store,
                                         const InstallationProfile& profile);
Result<std::optional<InstallationProfile>> load_installation_profile(
    const models::ModelStore& store);

// Lease-free readiness inspection for the active persisted configuration of
// `(artifact_id, selection)` on `device`. When `registry` is provided, also
// verifies that a compatible execution implementation is installed.
Result<ConfigurationReadiness> inspect_configuration_readiness(
    const models::ModelStore& store, const models::ArtifactId& artifact_id,
    const models::ModelSelection& selection, const DeviceCapabilities& device,
    const ExecutionRegistry* registry = nullptr);

// Read-only preview of prefill placement, memory impact and reload requirement
// for `settings`. Never mutates the store or active configuration.
Result<PrefillPlacementPreview> preview_configuration(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const DeviceCapabilities& device, const ExecutionRegistry& registry,
    const WorkloadSettings& settings,
    std::optional<tokenizer::TokenizerResourceRequirements>
        tokenizer_resources = std::nullopt);

// Configures one resolved model on the installed device: records the
// installation profile, compiles/reuses the logical graph, plans layout and
// placement, runs/reuses weight transforms and program assets for every
// selected execution target, publishes the immutable ExecutionPlan, and only
// then atomically switches the active configuration pointer. Failure, invalid
// policy override, or cancellation leaves any prior active configuration
// intact.
Result<ConfigurationOutcome> configure_model(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const DeviceCapabilities& device, const ExecutionRegistry& registry,
    const WorkloadSettings& settings, const std::stop_token& stop,
    std::optional<tokenizer::TokenizerResourceRequirements>
        tokenizer_resources = std::nullopt);

// Loads the active persisted ExecutionPlan for `(model, selection)` and
// validates compatibility with `model`, `device`, the installed `registry`
// (implementation id, version, and backend compatibility key), and referenced
// derived assets. When `allow_local_rebuild` is true and a dependency, device,
// or backend version changed, rebuilds or refreshes locally using `registry`
// before returning. When `registry` has no runnable backend, fails with
// `ErrorCode::kIncompleteAssessment`. Never recompiles or transforms on a
// matching healthy load.
Result<ExecutionPlan> load_active_configuration(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const DeviceCapabilities& device, const ExecutionRegistry& registry,
    bool allow_local_rebuild = false, const std::stop_token& stop = {},
    std::optional<tokenizer::TokenizerResourceRequirements>
        tokenizer_resources = std::nullopt);

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_EXECUTION_PLAN_HPP_
