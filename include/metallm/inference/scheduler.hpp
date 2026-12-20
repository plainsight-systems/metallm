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
  friend bool operator==(const BatchStateOwnerBinding&,
                         const BatchStateOwnerBinding&) = default;
};

// Exclusive private sequence state destination bound to one admitted turn.
// Distinct from `GenerationRequest` pool slots (which may outlive the turn
// while retained by a caller) and from read-only `BatchRow::base_cache`.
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
  // One writable range per non-alias state owner in `ResolvedModel::state`.
  // Points into coordinator-owned preallocated storage valid through
  // submission completion.
  std::span<const BatchStateOwnerBinding> owners;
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

  // Pinned read-only base cache handle (if any) held alive across this turn's
  // admission. Continuations never mutate `base_cache` in place.
  const SequenceCacheHandle* base_cache = nullptr;
  // Exclusive writable private sequence state destination for this turn.
  BatchPrivateStateBinding private_state;
  // Handoff/hidden-row lease carried from final prefill to Metal projection
  // (reserved ahead of production and disjoint from projection writes).
  std::optional<BatchScratchLease> handoff_lease;
};

// Preallocated per-owner confirmed state progress written by the backend
// before calling `BatchCompletion::complete()`.
// Invariants:
//  - One entry per non-alias state owner in `ResolvedModel::state`, pre-filled
//    with `owner_id`, `state_id`, and a preallocated writable
//    `checkpoint_positions` buffer.
//  - The backend writes exact saved checkpoints into
//    `checkpoint_positions[0 .. checkpoint_count)` and sets `populated = true`.
//  - The runtime publishes ONLY confirmed progress, generations, and
//    checkpoints reported by successful completions (never inventing
//    generations or unsupported checkpoint claims).
struct BatchStateOwnerOutcome {
  std::uint32_t owner_id = 0;
  std::uint32_t state_id = 0;
  std::uint64_t processed_position = 0;
  std::uint64_t earliest_retained_position = 0;
  std::span<std::uint64_t> checkpoint_positions;
  std::uint32_t checkpoint_count = 0;
  bool populated = false;
};

// Preallocated per-row result destination written by the backend before
// publishing submission completion.
// Invariants:
//  - Backed by preallocated coordinator submission storage; valid until
//    `BatchCompletion::complete()` is called.
//  - Written exclusively by the backend before `complete()` and read by the
//    coordinator only after observing publication (release/acquire handoff).
//  - `error_detail`, when non-empty on failure, is copied per-row into bounded
//    coordinator storage inside `complete()` before returning to the backend.
struct BatchRowOutcome {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  // Confirmed valid sequence position reached by this step (never counts
  // padding tokens or unconsumed sampled IDs).
  std::uint64_t processed_position = 0;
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
  std::uint64_t storage_generation = 0;
  // Preallocated per-owner confirmed state progress (1:1 with
  // `BatchRow::private_state.owners`). Valid until `complete()` is called.
  std::span<BatchStateOwnerOutcome> state_owners;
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
  // Optional compatibility identity distinguishing prepared batch variants.
  std::uint64_t variant_compatibility_key = 0;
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
                  std::span<BatchRowOutcome> outcomes) noexcept;

  void disarm() noexcept;

  void* ctx_ = nullptr;
  PublishFn publish_ = nullptr;
  BatchSubmissionKey key_{};
  std::span<BatchRowOutcome> outcomes_;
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
