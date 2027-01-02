#ifndef METALLM_INFERENCE_SCHEDULER_HPP_
#define METALLM_INFERENCE_SCHEDULER_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/preparation.hpp"

namespace metallm::inference {

struct SequenceCacheHandle;

// Per-request sampling overrides supplied through `GenerationOptions` or a
// prediction step request. Omitted optional fields inherit from the model
// adapter's `GenerationDefaultsSpec` (falling back to deterministic greedy
// when the model specifies no defaults).
//
// Valid ranges, disabled filters, and override behavior:
//  - `temperature`: finite and `>= 0.0f`. `0.0f` selects deterministic greedy
//    decoding (highest score, lowest token ID on ties) and disables `top_k`
//    and `top_p`.
//  - `top_k`: `0` disables top-k filtering (all eligible vocabulary entries
//    participate). Positive values retain the best `min(top_k, vocab_size)`
//    entries under `(score desc, token_id asc)`.
//  - `top_p`: finite and in `(0.0f, 1.0f]`. `1.0f` disables nucleus filtering.
//    Values in `(0.0f, 1.0f)` retain the shortest descending prefix whose
//    cumulative renormalized probability reaches `top_p` (including the token
//    crossing the cutoff).
//  - `seed`: explicit 64-bit random stream seed for the turn (`0` if omitted).
//  - Override precedence:
//      * Explicit `temperature` overrides `model_defaults.temperature` and
//        `model_defaults.do_sample`.
//      * Omitted `temperature` resolves to `0.0f` when
//        `model_defaults.do_sample == false`, else
//        `model_defaults.temperature.value_or(0.0f)`.
//      * When effective `temperature > 0.0f`: explicit `top_k` overrides
//        `model_defaults.top_k` (default `0`); explicit `top_p` overrides
//        `model_defaults.top_p` (default `1.0f`).
//      * When effective `temperature == 0.0f`: `top_k = 0`, `top_p = 1.0f`.
struct SamplingOptions {
  std::optional<float> temperature;
  std::optional<std::uint32_t> top_k;
  std::optional<float> top_p;
  std::optional<std::uint64_t> seed;
  friend bool operator==(const SamplingOptions&,
                         const SamplingOptions&) = default;
};

// Validated, immutable per-row sampling parameters resolved once at admission
// and carried with the turn's random-stream coordinates.
// Invariants:
//  - `temperature` is finite and `>= 0.0f`.
//  - `top_p` is finite and in `(0.0f, 1.0f]`.
//  - When `is_greedy()` (`temperature == 0.0f`), `top_k == 0` and
//    `top_p == 1.0f`.
//  - `seed` and `generation_index` belong to the turn independently of batch
//    order, worker slot, or padding. `generation_index` advances by 1 per
//    accepted prediction; retrying an uncommitted step reuses its exact
//    `(seed, generation_index)`.
struct ResolvedSamplingPolicy {
  float temperature = 0.0F;
  std::uint32_t top_k = 0;
  float top_p = 1.0F;
  std::uint64_t seed = 0;
  std::uint64_t generation_index = 0;

  bool is_greedy() const noexcept { return temperature == 0.0F; }
  bool is_temperature_only() const noexcept {
    return temperature > 0.0F && top_k == 0U && top_p == 1.0F;
  }
  bool has_top_k() const noexcept { return temperature > 0.0F && top_k > 0U; }
  bool has_top_p() const noexcept { return temperature > 0.0F && top_p < 1.0F; }

  friend bool operator==(const ResolvedSamplingPolicy&,
                         const ResolvedSamplingPolicy&) = default;
};

// Validates and resolves `options` against `model_defaults` once at admission.
// Rejects non-finite values, negative temperature, and `top_p` outside
// `(0.0f, 1.0f]` with `ErrorCode::kInvalidArgument`.
Result<ResolvedSamplingPolicy> resolve_sampling_policy(
    const SamplingOptions& options,
    const models::GenerationDefaultsSpec& model_defaults,
    std::uint64_t generation_index = 0);

// Validates a caller-supplied `ResolvedSamplingPolicy` (zero heap allocation
// on success).
Result<void> validate_sampling_policy(const ResolvedSamplingPolicy& policy);

// Kind of scheduled work performed for one row inside a batch submission.
enum class BatchRowPhase : std::uint8_t {
  // Prefill body chunk: consumes `input_tokens` (length `valid_tokens`,
  // starting at `start_position`) and advances sequence state to
  // `start_position + valid_tokens`. Intermediate chunks (`!is_final_chunk`)
  // never sample or advance history beyond valid inputs. A final chunk
  // produces the final hidden row at `start_position + valid_tokens - 1` into
  // the leased handoff/output destination.
  kPrefillChunk,

  // Metal output projection and token sampling for a turn whose prompt state
  // and final hidden row (or retained exact-hit next-token logits) are ready.
  // Produces one sampled token ID.
  kProjectAndSample,

  // One Metal decode step: consumes 1 input token at `start_position`,
  // advances sequence state to `start_position + 1`, projects and samples 1
  // next token ID.
  kDecodeStep,
};

// Describes one physical scratch, handoff, or projection byte range leased by
// the host scheduler coordinator to a submission (or retained across a prefill
// to projection handoff) through its final reader completion.
struct BatchScratchLease {
  std::uint32_t buffer_id = 0;
  std::uint32_t arena_id = 0;
  std::uint64_t offset = 0;
  std::uint64_t size_bytes = 0;
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
  runtime::ExecutionTarget target = runtime::ExecutionTarget::kMetal;
  runtime::ScratchBufferRole role = runtime::ScratchBufferRole::kGeneral;
  std::uint32_t slot_index = 0;
  friend bool operator==(const BatchScratchLease&,
                         const BatchScratchLease&) = default;
};

// Physical/logical writable storage range for one non-alias state owner leased
// exclusively to one active turn's continuation (distinct from any pinned
// read-only `BatchRow::base_cache`).
// Invariants:
//  - Bound at turn admission and held exclusively through final device
//    completion (including cancellation or failure) before reuse.
//  - Concurrent continuations sharing a base receive disjoint write bindings
//    (`backing_id`, `storage_generation`, and physical byte ranges).
//  - When backed by a `LoadPlan`/`PreparedModel`, `buffer_index`, `offset`,
//    and `size_bytes` lie within that owner's planned `StateOwnerRange` (and
//    `PreparedStateOwnerRange` device buffer) aligned to `alignment`.
struct BatchStateOwnerBinding {
  std::uint32_t owner_id = 0;
  std::uint32_t primary_state_id = 0;
  std::uint32_t buffer_index = 0;
  std::uint64_t offset = 0;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 1;
  Encoding encoding = Encoding::kF16;
  std::uint32_t block_tokens = 0;
  std::uint64_t block_stride_bytes = 0;
  std::uint32_t block_count = 0;
  friend bool operator==(const BatchStateOwnerBinding&,
                         const BatchStateOwnerBinding&) = default;
};

// Resolved physical device range for one persistent retained-logits row
// (disjoint from all reusable projection scratch arenas and all other live
// retained predictions).
struct BatchRetainedLogitsBinding {
  std::uint32_t slot_id = 0;
  std::uint32_t buffer_index = 0;
  std::uint64_t offset = 0;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 256;
  Encoding encoding = Encoding::kF16;
  friend bool operator==(const BatchRetainedLogitsBinding&,
                         const BatchRetainedLogitsBinding&) = default;
};

// Selected physical prefill handoff route chosen at turn admission.
// Under `AnePrefillPolicy::kAuto`:
//  - Resumed GPU prefixes always stay on `kMetal`.
//  - Fresh prompts select `kAneDirect` when measured overlap, active GPU
//    decode, compatible shared FP16 planes, and a contiguous page run fit;
//    else `kAneStaged` when qualified staged transfer capacity fits;
//    else `kMetal` (never compacting live pages).
enum class PrefillHandoffRoute : std::uint8_t {
  kMetal,
  kAneDirect,
  kAneStaged,
};

// Per-physical-group page table or fixed checkpoint slot binding leased
// exclusively to one admitted turn (or shared read-only for complete prefix
// pages).
// Invariants:
//  - For logical token `t` in `[earliest_retained_token, end_token)`, logical
//    page `lp = t / logical_page_tokens` maps to
//    `page_table[lp - page_table_base_logical_page]`.
//  - `read_prefix_pages` are complete shared prefix pages held read-only
//    through final device completion.
//  - `write_pages` are private writable pages owned exclusively by this turn
//    (or an exclusively owned private tail page when `exclusive_tail_in_place`
//    is true, where only rows `[tail_rows, B)` are written, leaving `[0,
//    tail_rows)` untouched for rollback on failure/cancellation).
//  - When `uses_direct_ane_run` is true, `write_pages` begins with the
//    contiguous physical page run `[direct_run_start_page,
//    direct_run_start_page + direct_run_page_count)` covering
//    `direct_run_padded_tokens` for zero-copy Core ML output, followed by
//    independent decode growth pages (which may be non-adjacent).
//  - For `kFixedCheckpointSlots`, `source_checkpoint_slot` (when resuming) is
//    pinned read-only and `private_working_slot` is exclusively owned for this
//    turn's mutable writes.
struct BatchPhysicalGroupBinding {
  std::uint32_t physical_group_id = 0;
  runtime::CachePhysicalGroupKind kind =
      runtime::CachePhysicalGroupKind::kFullHistoryPages;
  runtime::CacheStorageAccess access = runtime::CacheStorageAccess::kPrivateGpu;
  std::uint32_t logical_page_tokens = runtime::kDefaultCachePageTokens;
  std::uint64_t window_tokens = 0;
  std::uint64_t earliest_retained_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
  // Monotonically incremented only when `page_table` contents or
  // `page_table_base_logical_page` change (constant across unchanged decode
  // steps so downstream consumers avoid O(context) table rebuilds).
  std::uint64_t page_table_version = 0;
  std::span<const std::uint32_t> read_prefix_pages;
  std::span<const std::uint32_t> write_pages;
  std::span<const std::uint32_t> page_table;
  bool exclusive_tail_in_place = false;
  bool uses_direct_ane_run = false;
  std::uint32_t direct_run_start_page = 0;
  std::uint32_t direct_run_page_count = 0;
  std::uint32_t direct_run_padded_tokens = 0;
  std::optional<std::uint32_t> source_checkpoint_slot;
  std::optional<std::uint32_t> private_working_slot;
};

// One copy-on-write or staged handoff transfer required before dependent reads
// or writes execute.
// Invariants:
//  - Shared immutable complete pages are read in place and never copied.
//  - `kPartialKvBlock` copies ONLY the `valid_tokens` valid rows of a shared
//    partial tail page (each plane in `physical_group_id` copies
//    `valid_tokens / plane.token_to_row_divisor` rows, e.g. 4 rows on KV and 0
//    completed rows on 4:1 compressed index at position 19, or 4 rows on KV
//    for a 20-token Qwen3 fork = 448 KiB across 56 FP16 planes).
//  - `kFixedCheckpoint` copies mutable fixed-size state from a pinned source
//    checkpoint slot into this turn's private working slot.
//  - `kStagedScatter` scatters `valid_tokens` valid rows from bounded staging
//    into the destination group's page table (converting precision if
//    configured) without overwriting padding or earlier prefix rows.
//  - All pending copies are ordered BEFORE first consumption via GPU barriers
//    and cleared once confirmed by the backend.
struct BatchStateCopy {
  enum class Kind : std::uint8_t {
    kPartialKvBlock,
    kFixedCheckpoint,
    kStagedScatter,
  };

  Kind kind = Kind::kPartialKvBlock;
  std::uint32_t physical_group_id = 0;
  std::uint32_t owner_id = 0;
  std::uint32_t src_block_or_slot = 0;
  std::uint32_t dst_block_or_slot = 0;
  std::uint32_t valid_rows = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t token_to_row_divisor = 1;
  std::uint64_t src_backing_id = 0;
  std::uint64_t dst_backing_id = 0;
  friend bool operator==(const BatchStateCopy&,
                         const BatchStateCopy&) = default;
};

// Exclusive private sequence state destination bound to one admitted turn.
// Distinct from `GenerationRequest` pool slots (which may outlive the turn
// while retained by a caller) and from read-only `BatchRow::base_cache`.
// Invariants:
//  - `read_prefix_blocks` lists immutable prefix block IDs shared read-only
//    from `base_cache` (held pinned and refcounted through final device
//    completion). For planned paged full-history KV execution, resuming at
//    `resume_position > 0` requires valid in-pool source blocks covering all
//    full prefix blocks plus any partial tail block; missing or short source
//    tables fall back to another feasible candidate or cold replay rather than
//    substituting writable blocks for missing history.
//  - `write_blocks` lists a complete set of private writable block IDs owned
//    exclusively by this continuation for suffix/decode writes and any copied
//    partial tail, strictly disjoint from all live shared/private snapshot
//    blocks (including partial tail sources) and all other active turns.
//    Capacity shortage fails reservation atomically and rolls back all
//    provisional acquisitions; a short block table is never dispatched.
//  - `pending_copies` lists only the copy-on-write partial-tail or mutable
//    checkpoint copies needed before the first write; empty once confirmed.
//  - `retained_logits_slot` (and `retained_logits_binding` when backed by a
//    planned GPU pool), when present, names an independent retained GPU logits
//    slot strictly disjoint from all live retained predictions and reusable
//    projection scratch. When optional retention capacity is exhausted, these
//    fields are unset and the turn completes without overwriting live
//    predictions.
struct BatchPrivateStateBinding {
  // Unique non-zero reservation identity for this turn's writable sequence
  // backing. Never reused while any accepted submission referencing it is in
  // flight or while a committed cache entry retains ownership.
  std::uint64_t backing_id = 0;
  // Non-zero storage generation assigned to writes into this private backing
  // (distinct from `base_cache->storage_generation`).
  std::uint64_t storage_generation = 0;
  // Reserved writable token capacity for this turn's sequence state.
  std::uint64_t reserved_tokens = 0;
  std::uint32_t kv_block_tokens = 16;
  PrefillHandoffRoute prefill_route = PrefillHandoffRoute::kMetal;
  // One writable range per non-alias state owner in `ResolvedModel::state`.
  // Points into coordinator-owned preallocated storage valid through
  // submission completion.
  std::span<const BatchStateOwnerBinding> owners;
  // Per-physical-group page tables, direct-run reservations, and fixed
  // checkpoint slots (group 0 mirrors `read_prefix_blocks`/`write_blocks` for
  // single-group callers).
  std::span<const BatchPhysicalGroupBinding> physical_groups;
  // Live prepared cache planes (non-empty when bound to a `PreparedModel`).
  std::span<const runtime::PreparedCachePlane> cache_planes;
  std::span<const std::uint32_t> read_prefix_blocks;
  std::span<const std::uint32_t> write_blocks;
  std::span<const BatchStateCopy> pending_copies;
  std::optional<std::uint32_t> retained_logits_slot;
  std::optional<BatchRetainedLogitsBinding> retained_logits_binding;
};

// Names the preceding in-flight decode submission's GPU-selected ID output
// slot consumed directly as a single-row decode successor's embedding input.
// Invariants:
//  - Valid only on a single-row Metal `BatchRowPhase::kDecodeStep` when both
//    the prepared plan and backend support one-step decode lookahead.
//  - `producer_submission_id` is non-zero and names the preceding submission
//    for the same turn and logical `slot_index`.
//  - `selected_id_lease` names the producer's independently budgeted
//    selected-ID slot and MUST also appear in `BatchSubmission::scratch_leases`
//    so the backing remains leased through the final CPU and GPU reader.
//  - When present on a `BatchRow`, `input_tokens` is empty while
//    `valid_tokens == 1` and `padded_tokens == 1`. The executor binds the
//    leased device address directly to embedding lookup and encodes a same-
//    queue GPU barrier ordering the producer's sampling and KV writes before
//    the successor's reads.
struct DecodeLookaheadInput {
  std::uint64_t producer_submission_id = 0;
  std::uint32_t producer_row_index = 0;
  BatchScratchLease selected_id_lease{};
  friend bool operator==(const DecodeLookaheadInput&,
                         const DecodeLookaheadInput&) = default;
};

// Stable per-row execution descriptor inside a BatchSubmission.
// Invariants:
//  - `turn_id` identifies the owning turn independently of the row's index
//    inside `BatchSubmission::rows`; batch reordering or neighbour
//    cancellation never aliases request identity or sampling state.
//  - `slot_index` is the active execution worker slot (`< worker_limit`), NOT
//    a `GenerationRequest` pool index. Physical sequence state writes target
//    `private_state`, never `slot_index`.
//  - `input_tokens` points into stable preallocated prompt/decode storage held
//    valid until the submission publishes completion.
//  - For ANE padded final chunks, `padded_tokens >= valid_tokens` and
//    `mask_padding_tail` is true; `input_tokens.size() == valid_tokens` and
//    only `valid_tokens` advance sequence state.
struct BatchRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  BatchRowPhase phase = BatchRowPhase::kDecodeStep;

  // Input tokens consumed by this step (empty for `kProjectAndSample`).
  std::span<const std::uint32_t> input_tokens;
  std::uint64_t start_position = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  bool mask_padding_tail = false;
  bool is_final_chunk = false;
  bool sample_next_token = false;
  bool uses_retained_logits = false;
  bool uses_metal_fallback = false;
  PrefillHandoffRoute prefill_route = PrefillHandoffRoute::kMetal;
  // Semantic checkpoint capture requested at a known branch point (never on
  // periodic page boundaries). When present, the backend copies fixed mutable
  // state into `checkpoint_capture_slot` at `start_position + valid_tokens`.
  std::optional<std::uint32_t> checkpoint_capture_slot;
  std::uint64_t checkpoint_capture_position = 0;

  // Pinned read-only base cache handle (if any) held alive across this turn's
  // admission. Continuations never mutate `base_cache` in place.
  const SequenceCacheHandle* base_cache = nullptr;
  // Exclusive writable private sequence state destination for this turn.
  BatchPrivateStateBinding private_state;
  // Handoff/hidden-row lease carried from final prefill to Metal projection
  // (reserved ahead of production and disjoint from projection writes).
  std::optional<BatchScratchLease> handoff_lease;
  // When `uses_retained_logits` is true, identifies the pinned snapshot's
  // independent retained-logits slot (and resolved GPU range when planned),
  // strictly distinct from projection scratch and `private_state`'s slot.
  std::optional<std::uint32_t> base_retained_logits_slot;
  std::optional<BatchRetainedLogitsBinding> base_retained_logits_binding;
  // Validated sampling policy and turn random-stream coordinates for
  // `kProjectAndSample` and `kDecodeStep` rows (ignored for `kPrefillChunk`).
  ResolvedSamplingPolicy sampling{};
  // Distinct stable device page-table view index for this row's logical
  // `slot_index` (`0` for ordinary submissions; `<
  // page_table_views_per_sequence` when two submissions for one logical worker
  // overlap under decode lookahead).
  std::uint32_t page_table_view = 0;
  // Optional direct GPU-selected ID dependency for one-step single-row Metal
  // decode lookahead. Absent for ordinary submissions consuming CPU IDs.
  std::optional<DecodeLookaheadInput> lookahead_input;
};

// Independent state-owner change reported by a backend ONLY when an owner
// diverges from the row's uniform advance (for example, saving a sparse
// recurrent/convolution/PLE checkpoint, overriding a sliding-window earliest
// retained position, or advancing an owner to a distinct confirmed position).
// Normal uniform KV/decode steps report zero owner deltas.
struct BatchStateOwnerDelta {
  // Dense 0-based owner index matching `PreparedStateLayout::owners` (or
  // resolved by `state_id` if `owner_index == UINT32_MAX`).
  std::uint32_t owner_index = UINT32_MAX;
  std::uint32_t owner_id = 0;
  std::uint32_t state_id = 0;
  std::uint64_t processed_position = 0;
  std::uint64_t earliest_retained_position = 0;
  std::span<std::uint64_t> checkpoint_positions;
  std::uint32_t checkpoint_count = 0;
  bool has_explicit_position = false;
  bool has_explicit_earliest = false;
  bool has_checkpoints = false;
};

// Preallocated per-row result destination written by the backend before
// publishing submission completion.
// Invariants:
//  - Backed by preallocated coordinator submission storage; valid until
//    `BatchCompletion::complete()` is called.
//  - Written exclusively by the backend before `complete()` and read by the
//    coordinator only after observing publication (release/acquire handoff).
//  - Progress contract:
//      * `kPrefillChunk`: `consumed_tokens` in `[1, row.valid_tokens]` (0 only
//        when `row.valid_tokens == 0`).
//      * `kProjectAndSample`: fixed input progress is 0 (derived from phase;
//        `consumed_tokens` consistency is audited only in diagnostic builds).
//      * `kDecodeStep`: fixed input progress is 1 (derived from phase;
//        `consumed_tokens` consistency is audited only in diagnostic builds).
//  - When `state_confirmed` is true (and `storage_generation != 0`), all
//    uniform state owners in `PreparedStateLayout` inherit the confirmed row
//    advance (`row.start_position + consumed_tokens`), with ONLY independent
//    changes supplied in `owner_deltas[0 .. owner_delta_count)`.
//  - When `state_confirmed` is false, the turn still completes normally (if
//    `!has_error`), but its state is not published as reusable cache state.
//  - `error_detail`, when non-empty on failure, is copied per-row into bounded
//    coordinator storage inside `complete()` before returning to the backend.
struct BatchRowOutcome {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  // Valid inputs consumed by this step (never counts padding or an unconsumed
  // sampled token ID). Projection alone consumes 0 inputs.
  std::uint32_t consumed_tokens = 0;
  // True iff every required state owner in the prepared layout confirmed the
  // row advance (modulo independent entries in `owner_deltas`).
  bool state_confirmed = false;
  bool produced_token = false;
  std::uint32_t sampled_token_id = 0;
  // True only if `sampled_token_id` was already fed into sequence state;
  // normally false (the sampled token is fed on the next decode step).
  bool sampled_token_processed = false;
  // On failure, indicates whether prior sequence state remains intact at
  // `intact_checkpoint_position` so fallback may resume without recomputing
  // before that checkpoint.
  bool state_intact = true;
  std::uint64_t intact_checkpoint_position = 0;
  bool has_error = false;
  ErrorCode error_code = ErrorCode::kInvalidArgument;
  Retryability error_retryability = Retryability::kPermanent;
  std::string_view error_detail;
  bool has_next_token_logits = false;
  // Independent retained-logits slot holding next-token logits when
  // `has_next_token_logits` is true (outlives reusable projection scratch).
  std::optional<std::uint32_t> retained_logits_slot;
  std::uint64_t storage_generation = 0;
  // Preallocated buffer for independent owner deltas (bound once at scheduler
  // init; zero per-submission initialization). Backends write only changed
  // owners into `owner_deltas[0 .. owner_delta_count)`.
  std::span<BatchStateOwnerDelta> owner_deltas;
  std::uint32_t owner_delta_count = 0;
};

// Terminal status published once for an accepted batch submission.
struct BatchCompletionStatus {
  bool ok = true;
  ErrorCode error_code = ErrorCode::kInvalidArgument;
  Retryability retryability = Retryability::kPermanent;
  std::string_view detail;
  // When `!ok`, true if affected prefill rows whose `state_intact` is true may
  // retry on the plan's retained Metal fallback schedule.
  bool fallback_eligible = false;
};

// One compatible batch submission dispatched by the host scheduler coordinator.
// Invariants:
//  - All views (`rows`, `scratch_leases`, and each row's `input_tokens`) point
//    into coordinator-owned preallocated storage held valid until the backend
//    publishes completion (or refuses `submit_batch`).
//  - While an accepted submission is in flight, the coordinator holds a
//    `PreparedModel::ActiveUse` lease (when `prepared_model != nullptr`) and
//    all listed `scratch_leases` plus any per-row `handoff_lease`.
struct BatchSubmission {
  std::uint64_t submission_id = 0;
  std::uint32_t submission_slot = 0;
  const models::ResolvedModel* model = nullptr;
  const runtime::PreparedModel* prepared_model = nullptr;
  const runtime::PhaseSchedule* schedule = nullptr;
  runtime::ExecutionTarget target = runtime::ExecutionTarget::kMetal;
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kDecode;
  std::uint32_t total_valid_tokens = 0;
  std::uint32_t total_padded_tokens = 0;
  std::span<const BatchRow> rows;
  std::span<const BatchScratchLease> scratch_leases;
};

// Static backend submission capabilities declared once at engine creation.
struct BatchCapabilities {
  // Maximum number of accepted submissions that may be in flight concurrently
  // on this backend (must be >= 1; clamped to the engine's preallocated
  // submission table capacity).
  std::uint32_t max_in_flight_submissions = 1;
  // True only when the backend provides a prepared Metal mixed-phase variant
  // able to execute compatible `kDecodeStep` rows and a `kPrefillChunk` row
  // together inside `max_batch_tokens`. Default false: prefill and decode are
  // dispatched as separate submissions.
  bool supports_mixed_prefill_decode_batch = false;
  // True when the backend can produce and consume persistent retained
  // next-token logits rows across turns. When false, the scheduler keeps
  // retained-logits zero-replay reuse ineligible and replays safely instead.
  bool supports_retained_logits = true;
  // True when the backend consumes paged KV block tables and copy-on-write
  // partial-tail descriptors. When false, block-table sharing/CoW stays
  // ineligible and turns replay safely.
  bool supports_block_table_state = true;
  // Optional compatibility identity distinguishing prepared batch variants.
  std::uint64_t variant_compatibility_key = 0;
  // Maximum compatible rows the backend can accept in a single batch
  // submission (0 means bounded only by `worker_limit` and `max_batch_tokens`).
  std::uint32_t max_rows_per_batch = 0;
  // True when the backend supports one-step single-row Metal decode lookahead
  // (direct GPU-selected ID input binding with same-queue barrier and distinct
  // stable page-table views). Requires `max_in_flight_submissions >= 2` and
  // `page_table_views_per_sequence >= 2`.
  bool supports_decode_lookahead = false;
  // Number of distinct live per-row page-table views reserved per logical
  // worker slot (>= 1; >= 2 when `supports_decode_lookahead` is true).
  std::uint32_t page_table_views_per_sequence = 1;
};

namespace scheduler_internal {
struct BatchCompletionFactory;
}  // namespace scheduler_internal

// Move-only RAII completion handle transferred to `BatchExecutor::submit_batch`
// ONLY when the backend accepts a submission.
// Ownership invariants:
//  - Refusal (`submit_batch` returns an Error): the backend MUST leave
//    `completion` unconsumed (not moved or completed). The coordinator
//    immediately disarms it and reclaims all provisional leases and
//    `PreparedModel::ActiveUse` without waiting for a completion callback.
//  - Acceptance (`submit_batch` returns ok): the backend owns `completion`
//    (either calling `complete()` synchronously before returning or moving it
//    to an asynchronous completion path) and MUST publish exactly once.
//  - Calling `complete()` is zero-allocation and safe both synchronously inside
//    `submit_batch()` and asynchronously from any completion thread.
//  - Destroying a moved/accepted `BatchCompletion` without calling `complete()`
//    publishes a permanent `kInconsistent` failure so the coordinator can never
//    deadlock or leak `ActiveUse` or scratch leases.
// Stable identifier pairing a coordinator submission slot with its monotonic
// submission ID so completion publication cannot transpose the two values.
struct BatchSubmissionKey {
  std::uint32_t slot = 0;
  std::uint64_t id = 0;
};

class BatchCompletion {
 public:
  using PublishFn = void (*)(void* ctx, BatchSubmissionKey key,
                             const BatchCompletionStatus& status) noexcept;

  BatchCompletion() noexcept = default;
  BatchCompletion(BatchCompletion&& other) noexcept;
  BatchCompletion& operator=(BatchCompletion&& other) noexcept;
  BatchCompletion(const BatchCompletion&) = delete;
  BatchCompletion& operator=(const BatchCompletion&) = delete;
  ~BatchCompletion() noexcept;

  explicit operator bool() const noexcept { return publish_ != nullptr; }
  std::uint64_t submission_id() const noexcept { return key_.id; }

  // Writable per-row outcomes preallocated by the coordinator (1:1 with
  // `BatchSubmission::rows`, valid until `complete()` is called).
  std::span<BatchRowOutcome> outcomes() const noexcept { return outcomes_; }

  // Publishes terminal completion once and wakes the coordinator. Zero heap
  // allocations; safe synchronously inside `submit_batch()` or asynchronously
  // on another thread.
  void complete(BatchCompletionStatus status = {}) noexcept;

 private:
  friend struct scheduler_internal::BatchCompletionFactory;
  BatchCompletion(void* ctx, PublishFn publish, BatchSubmissionKey key,
                  std::span<BatchRowOutcome> outcomes,
                  bool policy_prevalidated = false) noexcept;

  void disarm() noexcept;

  void* ctx_ = nullptr;
  PublishFn publish_ = nullptr;
  BatchSubmissionKey key_{};
  std::span<BatchRowOutcome> outcomes_;
  bool policy_prevalidated_ = false;
};

// Narrow asynchronous batch-submission boundary invoked by the host scheduler
// coordinator. Backends execute opaque device work and publish terminal
// outcomes; they never own scheduling policy, admission, or stream delivery.
class BatchExecutor {
 public:
  virtual ~BatchExecutor() = default;

  virtual BatchCapabilities capabilities() const { return {}; }

  // Submits one compatible batch for execution.
  //  - Returning an Error refuses submission: leave `completion` unconsumed so
  //    the coordinator immediately rolls back provisional leases and ActiveUse.
  //  - Returning ok accepts submission: consume `completion` (synchronously via
  //    `completion.complete(...)` or by moving it for asynchronous completion).
  //  - Always invoked outside coordinator locks.
  virtual Result<void> submit_batch(const BatchSubmission& submission,
                                    BatchCompletion&& completion) const = 0;
};

}  // namespace metallm::inference

#endif  // METALLM_INFERENCE_SCHEDULER_HPP_
