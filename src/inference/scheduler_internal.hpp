#ifndef METALLM_SRC_INFERENCE_SCHEDULER_INTERNAL_HPP_
#define METALLM_SRC_INFERENCE_SCHEDULER_INTERNAL_HPP_

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "inference/cache_resource_internal.hpp"
#include "metallm/core/error.hpp"
#include "metallm/inference/host_storage.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/runtime/execution_plan.hpp"

namespace metallm::inference::scheduler_internal {

inline constexpr std::size_t kSchedulerErrorDetailCap = 256;
inline constexpr std::size_t kMaxSavedAdmissionCandidates = 8;
inline constexpr std::size_t kMaxPhysicalGroups = 16;

// Computes exact host bytes for the preallocated coordinator tables (waiting
// queue + saved admission candidates, active turn records, KV block pool and
// per-turn block tables, copy-on-write copy lists, retained-logits slot table,
// round-robin tracking, submission/completion records, per-row error buffers,
// independent owner-delta buffers, sequence backing slot tables, and scratch
// lease tables).
std::uint64_t compute_scheduler_host_bytes(
    const HostStorageSpec& spec) noexcept;

// Non-owning descriptor of one queued turn staged by Session::submit() or
// InferenceEngine::generate(). Every pointer/span targets preallocated slot or
// immutable session memory kept alive until the worker publishes completion.
struct QueuedTurnInput {
  void* slot_cookie = nullptr;
  std::uint32_t slot_index = 0;
  std::span<const std::uint32_t> prompt_tokens;
  std::uint32_t max_output_tokens = 0;
  std::uint64_t private_cache_candidate_id = 0;
  // Exact known prefix match against `private_cache_candidate_id` computed by
  // incremental prompt formatting (avoids recomparing unchanged prefix tokens).
  std::optional<std::size_t> private_known_match;
  std::string_view shared_prefix_scope;
  std::optional<std::uint64_t> known_branch_point;
  ResolvedSamplingPolicy sampling_policy{};
  ResumePlan* resume_plan_out = nullptr;
  SequenceCachePool::Lease* base_cache_lease_out = nullptr;
  const std::atomic<std::size_t>* output_ring_used = nullptr;
  std::size_t output_ring_capacity = 0;
};

// One event delivered from the coordinator to the turn's owning worker thread.
struct TurnWorkerEvent {
  std::uint64_t prefill_position = 0;
  std::uint64_t final_processed_position = 0;
  std::uint64_t final_storage_generation = 0;
  std::uint64_t final_backing_id = 0;
  std::optional<std::uint32_t> final_retained_logits_slot;
  std::size_t error_detail_len = 0;

  std::uint32_t token_id = 0;

  bool prefill_complete = false;
  bool token_ready = false;
  bool token_processed_into_state = false;
  bool terminal = false;
  bool cancelled = false;
  bool failed = false;
  bool final_has_next_token_logits = false;
  bool has_confirmed_state_owners = false;
  ErrorCode error_code = ErrorCode::kInvalidArgument;
  Retryability error_retryability = Retryability::kPermanent;
  std::array<char, kSchedulerErrorDetailCap> error_detail_buf{};

  std::string_view error_detail() const noexcept {
    return std::string_view(error_detail_buf.data(), error_detail_len);
  }
};

struct BatchCompletionFactory {
  static BatchCompletion make(void* ctx, BatchCompletion::PublishFn publish,
                              BatchSubmissionKey key,
                              std::span<BatchRowOutcome> outcomes,
                              bool policy_prevalidated = false) noexcept {
    return BatchCompletion(ctx, publish, key, outcomes, policy_prevalidated);
  }
  static bool policy_prevalidated(const BatchCompletion& completion) noexcept {
    return completion.policy_prevalidated_;
  }
  static void disarm(BatchCompletion& completion) noexcept {
    completion.disarm();
  }
};

// Shared zero-allocation schedule-bound physical scratch lease pool used by
// both `HostScheduler` and `AttentionSegmentRunner`. Enforces physical byte
// range disjointness across all live leases and binds strictly to buffers
// referenced by the active `PhaseSchedule`.
struct PhaseLeaseTagFilter {
  std::uint64_t owner_tag = 0;
  std::uint64_t allowed_a = 0;
  std::uint64_t allowed_b = 0;
};

struct TrackedScratchPlacement {
  BatchScratchLease lease;
  std::uint64_t owner_tag = 0;
  std::uint64_t reader_tag = 0;
};

bool scratch_leases_overlap(const BatchScratchLease& a,
                            const BatchScratchLease& b) noexcept;

bool schedule_references_scratch_buffer(const runtime::PhaseSchedule* schedule,
                                        std::uint32_t buffer_id) noexcept;

bool placement_range_is_free(
    std::span<const TrackedScratchPlacement> placements,
    std::uint32_t placement_idx, PhaseLeaseTagFilter filter) noexcept;

void release_scratch_lease_tag(std::span<TrackedScratchPlacement> placements,
                               std::uint64_t owner_tag) noexcept;

bool acquire_phase_scratch_leases(std::span<TrackedScratchPlacement> placements,
                                  runtime::ExecutionPhase phase,
                                  runtime::ExecutionTarget target,
                                  const runtime::PhaseSchedule* schedule,
                                  PhaseLeaseTagFilter filter,
                                  std::vector<std::uint32_t>& out_indices,
                                  std::vector<BatchScratchLease>& out_leases,
                                  bool optional_if_none = false);

// Per-engine host scheduler & admission coordinator.
// - In TurnExecutor mode (`batch_executor == nullptr`), manages the waiting
//   queue, single-operation admission selection/pinning, idle cache
//   reclamation, oldest-fitting + first-claim-after-bypass admission, and
//   queued cancellation without spawning a coordinator thread.
// - In BatchExecutor mode (`batch_executor != nullptr`), also runs one
//   prestarted CPU coordinator thread owning ready queues, round-robin decode/
//   first-token rotation, bounded prompt chunks, physical scratch/handoff
//   range leasing, exclusive writable sequence-state bindings, block tables,
//   copy-on-write copy descriptors, independent retained-logits slots,
//   asynchronous submission dispatch, uniform row-advance completion
//   retirement, fallback, and clean shutdown draining.
class HostScheduler {
 public:
  struct Config {
    const models::ResolvedModel* model = nullptr;
    const runtime::PreparedModel* prepared_model = nullptr;
    const runtime::LoadPlan* load_plan = nullptr;
    const runtime::PreparedStateLayout* state_layout = nullptr;
    SequenceCachePool* cache_pool = nullptr;
    const SequenceExecutionIdentity* execution_identity = nullptr;
    std::shared_ptr<const BatchExecutor> batch_executor;
    HostStorageSpec storage_spec{};
    std::uint64_t max_active_sequence_tokens = 0;
    bool track_idle_cache_tokens = false;
  };

  explicit HostScheduler(Config config);
  ~HostScheduler();

  HostScheduler(const HostScheduler&) = delete;
  HostScheduler& operator=(const HostScheduler&) = delete;

  bool uses_batch_executor() const noexcept {
    return batch_executor_ != nullptr;
  }

  // Enqueues a newly staged turn without holding cache pins or worker capacity.
  void enqueue(const QueuedTurnInput& input);

  // Atomically removes a still-waiting turn from the waiting queue so queued
  // cancellation completes immediately without waiting on busy workers.
  // Returns true iff removed before admission.
  bool cancel_queued(void* slot_cookie) noexcept;

  // Marks an already-admitted turn cancelled (for BatchExecutor mode). Safe to
  // call for any slot; no-op if the slot is not currently active.
  void mark_active_cancelled(void* slot_cookie) noexcept;

  // Stops admitting new work, drains all accepted in-flight device submissions,
  // and joins the coordinator thread (if running). Must be called before
  // destroying workers or releasing `PreparedModel`.
  void shutdown() noexcept;

  // --- Worker interface (TurnExecutor mode) --------------------------------

  // Blocks until a turn is admitted for `worker_idx` or shutdown with empty
  // queue. Returns false on shutdown.
  bool wait_for_turn_executor_work(std::uint32_t worker_idx,
                                   void*& out_slot_cookie) noexcept;

  // --- Worker interface (BatchExecutor mode) -------------------------------

  // Blocks until the coordinator assigns an admitted turn to `worker_idx` or
  // shutdown. Returns false on shutdown.
  bool wait_for_assigned_turn(std::uint32_t worker_idx,
                              void*& out_slot_cookie) noexcept;

  // Signals that `worker_idx` finished decoder reset and sink setup. Returns
  // false if the turn was already cancelled before entering the event loop.
  bool mark_worker_ready(std::uint32_t worker_idx) noexcept;

  // Aborts an assigned turn if decoder reset failed before scheduling began.
  void mark_worker_init_failed(std::uint32_t worker_idx) noexcept;

  // Waits for the next prefill-complete, sampled-token, or terminal event for
  // `worker_idx`.
  void wait_for_turn_event(std::uint32_t worker_idx,
                           TurnWorkerEvent& out_event) noexcept;

  // Reports the worker's `LiveTurnSink::on_token()` decision back to the
  // coordinator. When `continue_decode` is true, marks the turn ready for its
  // next decode step consuming `last_token_id`; when false, finishes the turn.
  void ack_token(std::uint32_t worker_idx, bool continue_decode,
                 std::uint32_t last_token_id) noexcept;

  // Synthesizes per-owner confirmed state snapshots (once at turn commit, NOT
  // per token) from the prepared state layout, confirmed uniform row progress,
  // and any independent owner deltas, plus copies retained prefix/write block
  // IDs and per-group physical pages into caller-owned preallocated buffers
  // (zero heap allocations). Returns true iff every required owner in the
  // prepared layout is confirmed.
  bool copy_confirmed_state_owners(
      std::uint32_t worker_idx, std::vector<StateOwnerCheckpoint>& out_owners,
      std::vector<std::vector<std::uint64_t>>& out_checkpoints,
      std::vector<std::uint32_t>* out_retained_blocks = nullptr,
      std::vector<PhysicalGroupPages>* out_retained_groups = nullptr,
      std::vector<std::vector<std::uint32_t>>* out_retained_group_storage =
          nullptr,
      std::vector<std::vector<PhysicalCheckpointSlot>>*
          out_retained_group_checkpoints = nullptr) const;

  // --- Shared worker release & operational metrics -------------------------

  // Releases `worker_idx`'s active turn slot, sequence token reservation,
  // retained-logits slot, block references, and private backing slot after
  // commit/rollback completes, waking admission for waiting turns.
  void release_turn(std::uint32_t worker_idx, bool committed_to_cache = false,
                    bool committed_retained_logits = false) noexcept;

  std::uint32_t active_workers() const noexcept;

 private:
  enum class TurnStage : std::uint8_t {
    kIdle,
    kWaitingWorkerInit,
    kReadyForPrefill,
    kReadyForProjectAndSample,
    kReadyForDecode,
    kInFlight,
    kWaitingWorkerAck,
    kDrainingProvisional,
    kTerminal,
  };

  enum class ProvisionalState : std::uint8_t {
    kNone = 0,
    kInFlight = 1,
    kCompletedBuffered = 2,
  };

  struct ProvisionalDecode {
    ProvisionalState state = ProvisionalState::kNone;
    std::uint64_t submission_id = 0;
    std::uint64_t start_position = 0;
    std::uint64_t generation_index = 0;
    std::uint32_t page_table_view = 0;
    std::optional<std::uint32_t> selected_id_placement;

    bool completed_ok = true;
    bool row_has_error = false;
    ErrorCode error_code = ErrorCode::kInvalidArgument;
    Retryability error_retryability = Retryability::kPermanent;
    std::size_t error_detail_len = 0;
    std::array<char, kSchedulerErrorDetailCap> error_detail_buf{};
    std::uint32_t consumed_tokens = 0;
    bool state_confirmed = false;
    bool produced_token = false;
    std::uint32_t sampled_token_id = 0;
    bool sampled_token_processed = false;
    std::uint64_t storage_generation = 0;
  };

  using TrackedPlacement = TrackedScratchPlacement;
  using LeaseTagFilter = PhaseLeaseTagFilter;

  struct RowErrorBuffer {
    std::size_t len = 0;
    std::array<char, kSchedulerErrorDetailCap> buf{};

    std::string_view view() const noexcept {
      return std::string_view(buf.data(), len);
    }
  };

  // Per-owner independent override state (only populated when a backend
  // reports an explicit `BatchStateOwnerDelta` or inherited sparse checkpoints
  // on resume; normal uniform KV steps never touch this).
  struct OwnerOverrideState {
    std::uint64_t explicit_position = 0;
    std::uint64_t explicit_earliest = 0;
    std::uint32_t checkpoint_count = 0;
    bool has_explicit_position = false;
    bool has_explicit_earliest = false;
    bool has_checkpoints = false;
  };

  template <typename T>
  struct FixedCapacityList {
    // Mirrored ring storage of size `2 * logical_cap`: `push_back`,
    // `pop_back`, `erase_front`, and contiguous `view()` are strict O(1)
    // worst-case with zero element shifting on sliding-window retirement.
    std::vector<T> storage;
    std::size_t logical_cap = 0;
    std::size_t head = 0;
    std::size_t count = 0;

    void allocate(std::size_t cap) {
      logical_cap = cap;
      storage.resize(cap * 2U);
      head = 0;
      count = 0;
    }
    void clear() noexcept {
      head = 0;
      count = 0;
    }
    bool empty() const noexcept { return count == 0; }
    std::size_t size() const noexcept { return count; }
    std::size_t capacity() const noexcept { return logical_cap; }
    void push_back(const T& v) noexcept {
      if (count < logical_cap && logical_cap > 0) {
        std::size_t idx = head + count;
        if (idx >= logical_cap) {
          idx -= logical_cap;
        }
        storage[idx] = v;
        storage[idx + logical_cap] = v;
        ++count;
      }
    }
    T pop_back() noexcept {
      --count;
      std::size_t idx = head + count;
      if (idx >= logical_cap) {
        idx -= logical_cap;
      }
      return storage[idx];
    }
    void erase_front(std::size_t n) noexcept {
      if (n == 0) {
        return;
      }
      if (n >= count) {
        head = 0;
        count = 0;
        return;
      }
      head += n;
      if (head >= logical_cap) {
        head -= logical_cap;
      }
      count -= n;
    }
    std::span<const T> view() const noexcept {
      return std::span<const T>(storage.data() + head, count);
    }
    const T* begin() const noexcept { return storage.data() + head; }
    const T* end() const noexcept { return storage.data() + head + count; }
  };

  // Preallocated physical/logical sequence state backing slice bindings.
  // Lifetime ownership is managed in O(1) by `SequenceCachePool`.
  struct BackingSlot {
    std::vector<BatchStateOwnerBinding> owners;
  };

  static constexpr std::size_t kMaxRowHandoffLeases = 4;

  struct ReservedRowHandoffs {
    std::array<std::uint32_t, kMaxRowHandoffLeases> placements{};
    std::array<bool, kMaxRowHandoffLeases> retain_for_projection{};
    std::uint32_t count = 0;
    std::optional<std::uint32_t> primary_output_placement;
  };

  struct PhysicalGroupConfig {
    std::uint32_t group_id = 0;
    runtime::CachePhysicalGroupKind kind =
        runtime::CachePhysicalGroupKind::kFullHistoryPages;
    runtime::CacheStorageAccess access =
        runtime::CacheStorageAccess::kPrivateGpu;
    std::uint32_t page_tokens = 16;
    std::uint64_t window_tokens = 0;
    std::uint64_t overlap_tokens = 0;
    std::size_t capacity = 0;
    std::size_t max_pages_per_turn = 1;
    bool direct_ane_compatible = false;
    bool planned_strict_pages = false;
    bool planned_strict_slots = false;
  };

  struct GroupTurnState {
    std::uint32_t group_id = 0;
    runtime::CachePhysicalGroupKind kind =
        runtime::CachePhysicalGroupKind::kFullHistoryPages;
    runtime::CacheStorageAccess access =
        runtime::CacheStorageAccess::kPrivateGpu;
    std::uint32_t page_tokens = 16;
    std::uint64_t window_tokens = 0;
    std::uint64_t first_logical_page = 0;
    std::uint64_t page_table_version = 0;
    FixedCapacityList<std::uint32_t> read_pages;
    FixedCapacityList<std::uint32_t> write_pages;
    FixedCapacityList<std::uint32_t> page_table;
    std::optional<std::uint32_t> cow_source_page;
    bool exclusive_tail_in_place = false;
    bool direct_ane_contiguous = false;
    std::uint32_t direct_ane_start_page = 0;
    std::uint32_t direct_ane_page_count = 0;
    std::uint32_t direct_ane_padded_tokens = 0;
    std::optional<std::uint32_t> read_fixed_slot;
    std::optional<std::uint32_t> write_fixed_slot;
    std::optional<std::uint32_t> capture_fixed_slot;
    std::optional<std::uint64_t> capture_checkpoint_position;
    bool capture_confirmed = false;
  };

  struct ActiveTurn {
    std::uint64_t turn_id = 0;
    void* slot_cookie = nullptr;
    std::uint64_t reserved_seq_tokens = 0;
    std::uint64_t resume_position = 0;
    std::uint64_t processed_position = 0;
    const SequenceCacheHandle* base_cache = nullptr;
    std::uint64_t backing_id = 0;
    std::uint64_t assigned_storage_generation = 0;
    std::uint64_t confirmed_storage_generation = 0;
    std::uint64_t handoff_owner_tag = 0;
    std::uint64_t prefill_completed_position = 0;
    std::size_t error_detail_len = 0;
    std::span<const std::uint32_t> prompt_tokens;
    std::optional<std::uint64_t> known_branch_point;
    ResolvedSamplingPolicy sampling_policy{};
    std::uint64_t generation_index = 0;
    PrefillHandoffRoute prefill_route = PrefillHandoffRoute::kMetal;
    // Independent per-owner overrides + flat preallocated checkpoint buffer.
    std::vector<OwnerOverrideState> owner_overrides;
    std::vector<std::uint64_t> owner_override_checkpoints;
    // Per-physical-group page/checkpoint bindings + copy-on-write copy list.
    std::vector<GroupTurnState> groups;
    std::vector<BatchPhysicalGroupBinding> group_bindings;
    FixedCapacityList<BatchStateCopy> pending_copies;
    std::condition_variable worker_cv;

    std::uint32_t worker_slot = 0;
    std::uint32_t max_output_tokens = 0;
    std::uint32_t delivered_token_count = 0;
    std::uint32_t next_decode_token = 0;
    std::uint32_t pending_token_id = 0;
    const std::atomic<std::size_t>* output_ring_used = nullptr;
    std::size_t output_ring_capacity = 0;
    std::uint64_t current_submission_id = 0;
    std::uint64_t current_start_position = 0;
    std::uint32_t current_page_table_view = 0;
    std::optional<std::uint32_t> current_selected_id_placement;
    bool current_is_lookahead_eligible_decode = false;
    bool lookahead_refused_for_current = false;
    ProvisionalDecode provisional{};
    std::optional<std::uint32_t> backing_slot_idx;
    std::optional<std::uint32_t> private_retained_logits_slot;
    std::optional<std::uint32_t> confirmed_retained_logits_slot;
    std::optional<std::uint32_t> base_retained_logits_slot;
    std::array<std::uint32_t, kMaxRowHandoffLeases> held_handoff_placements{};
    std::uint32_t held_handoff_count = 0;
    std::optional<std::uint32_t> held_output_handoff_placement;

    bool active = false;
    bool uses_retained_logits = false;
    bool using_metal_fallback = false;
    bool has_in_flight = false;
    bool cancelled = false;
    bool prefill_notified = false;
    bool last_has_next_token_logits = false;
    bool has_confirmed_owners = false;
    bool state_poisoned = false;
    bool any_owner_override = false;
    TurnStage stage = TurnStage::kIdle;
    bool worker_assigned = false;
    bool prefill_complete_pending = false;
    bool token_ready_pending = false;
    bool pending_token_processed = false;
    bool terminal_pending = false;
    bool terminal_failed = false;
    ErrorCode error_code = ErrorCode::kInvalidArgument;
    Retryability error_retryability = Retryability::kPermanent;
    std::array<char, kSchedulerErrorDetailCap> error_detail_buf{};
  };

  struct SubmissionRecord {
    std::uint64_t submission_id = 0;
    std::uint64_t lease_owner_tag = 0;
    const runtime::PhaseSchedule* schedule = nullptr;
    std::vector<BatchRow> rows;
    std::vector<std::uint32_t> row_turn_indices;
    std::vector<BatchRowOutcome> outcomes;
    std::vector<RowErrorBuffer> row_error_buffers;
    // Preallocated independent owner-delta buffers (bound once at init; zero
    // per-submission initialization).
    std::vector<BatchStateOwnerDelta> row_owner_deltas;
    std::vector<std::uint64_t> row_owner_delta_checkpoints;
    std::vector<BatchPhysicalGroupBinding> row_group_bindings;
    std::vector<BatchScratchLease> scratch_leases;
    std::vector<std::uint32_t> scratch_lease_indices;
    std::vector<ReservedRowHandoffs> row_reserved_handoffs;
    runtime::PreparedModel::ActiveUse active_use;
    std::size_t error_detail_len = 0;

    std::uint32_t total_valid_tokens = 0;
    std::uint32_t total_padded_tokens = 0;

    runtime::ExecutionTarget target = runtime::ExecutionTarget::kMetal;
    runtime::ExecutionPhase phase = runtime::ExecutionPhase::kDecode;
    bool is_provisional_lookahead = false;
    std::optional<std::uint32_t> selected_id_placement;
    std::optional<std::uint32_t> producer_selected_id_placement;
    bool in_use = false;
    bool completed_ok = true;
    bool fallback_eligible = false;
    ErrorCode completion_error_code = ErrorCode::kInvalidArgument;
    Retryability completion_retryability = Retryability::kPermanent;
    std::array<char, kSchedulerErrorDetailCap> error_detail_buf{};
  };

  struct WaitingEntry {
    QueuedTurnInput input;
    std::uint64_t enqueue_seq = 0;
    // Value-only cached candidates for queued retry (no pins or tree pointers).
    std::array<CacheCandidate, kMaxSavedAdmissionCandidates> saved_candidates{};
    std::size_t saved_candidate_count = 0;
    std::uint64_t saved_scope_epoch = 0;
    bool has_saved_candidates = false;
  };

  struct PreparedGroupState {
    std::uint32_t group_id = 0;
    std::uint64_t first_logical_page = 0;
    std::size_t read_count = 0;
    std::size_t write_count = 0;
    std::optional<std::uint32_t> cow_source_page;
    bool exclusive_tail_in_place = false;
    bool direct_ane_contiguous = false;
    std::uint32_t direct_ane_start_page = 0;
    std::uint32_t direct_ane_page_count = 0;
    std::uint32_t direct_ane_padded_tokens = 0;
    std::optional<std::uint32_t> read_fixed_slot;
    std::optional<std::uint32_t> write_fixed_slot;
    bool acquired = false;
  };

  struct AdmissionPrepared {
    std::uint64_t needed_tokens = 0;
    std::optional<std::uint32_t> backing_slot_idx;
    std::uint64_t backing_id = 0;
    std::array<PreparedGroupState, kMaxPhysicalGroups> groups{};
    std::size_t group_count = 0;
    std::optional<std::uint32_t> private_logits_slot;
    std::optional<std::uint32_t> base_logits_slot;
    PrefillHandoffRoute prefill_route = PrefillHandoffRoute::kMetal;
    bool force_metal_fallback = false;
    bool resources_acquired = false;
  };

  static void publish_completion_trampoline(
      void* ctx, BatchSubmissionKey key,
      const BatchCompletionStatus& status) noexcept;

  void publish_completion(BatchSubmissionKey key,
                          const BatchCompletionStatus& status) noexcept;

  void coordinator_loop();

  void release_prepared_admission_locked(AdmissionPrepared& prep) noexcept;
  std::optional<BatchRetainedLogitsBinding> make_logits_binding(
      std::optional<std::uint32_t> slot_id) const noexcept;

  // Single-operation select-and-pin admission with queued candidate reuse and
  // fallback to earlier feasible candidates, then cold replay at zero.
  bool try_prepare_admission_locked(WaitingEntry& entry,
                                    AdmissionPrepared& out_prepared) noexcept;

  std::uint32_t admit_waiting_locked(bool for_turn_executor,
                                     std::optional<std::uint32_t> target_worker,
                                     void** out_slot_cookie = nullptr) noexcept;

  void drain_completions_locked() noexcept;
  bool try_build_next_submission_locked(std::uint32_t& out_sub_slot);

  bool overlap_permitted_locked(
      runtime::ExecutionPhase cand_phase,
      runtime::ExecutionTarget cand_target) const noexcept;
  bool try_build_decode_or_project_locked(std::uint32_t sub_slot);
  bool try_build_prefill_locked(std::uint32_t sub_slot);
  bool try_build_decode_lookahead_locked(std::uint32_t sub_slot);

  void apply_owner_deltas_locked(ActiveTurn& turn,
                                 const BatchRowOutcome& out) noexcept;
  std::span<BatchStateOwnerDelta> row_deltas_span_locked(
      SubmissionRecord& sub, std::size_t row_idx) noexcept;

  // Physical scratch/handoff lease helpers (zero heap allocation).
  bool placement_range_free_locked(std::uint32_t placement_idx,
                                   LeaseTagFilter filter) const noexcept;
  bool acquire_phase_leases_locked(runtime::ExecutionPhase phase,
                                   runtime::ExecutionTarget target,
                                   const runtime::PhaseSchedule* schedule,
                                   LeaseTagFilter filter,
                                   std::vector<std::uint32_t>& out_indices,
                                   std::vector<BatchScratchLease>& out_leases,
                                   bool optional_if_none = false);
  bool acquire_handoff_leases_locked(runtime::ExecutionTarget producer_target,
                                     bool is_final_chunk,
                                     const runtime::PhaseSchedule* schedule,
                                     LeaseTagFilter filter,
                                     std::vector<std::uint32_t>& out_indices,
                                     std::vector<BatchScratchLease>& out_leases,
                                     ReservedRowHandoffs& out_reserved,
                                     bool& out_missing_required);
  void release_lease_tag_locked(std::uint64_t owner_tag) noexcept;
  void retire_turn_handoff_locked(ActiveTurn& turn) noexcept;

  void set_turn_error_locked(ActiveTurn& turn, ErrorCode code,
                             Retryability retry,
                             std::string_view detail) noexcept;

  void handle_submission_refusal_locked(std::uint32_t sub_slot,
                                        const Error& err) noexcept;

  bool has_ready_decode_or_project_locked() const noexcept;
  bool has_ready_prefill_locked() const noexcept;
  bool has_round_remaining_locked() const noexcept;
  void snapshot_decode_round_locked() noexcept;

  std::uint32_t prefill_chunk_cap(
      runtime::ExecutionTarget target) const noexcept;
  runtime::ExecutionTarget select_prefill_target(
      const ActiveTurn& turn,
      const runtime::PhaseSchedule*& out_schedule) const noexcept;
  std::uint32_t count_active_gpu_decode_turns_locked() const noexcept;
  struct RowBindingQuery {
    std::size_t row_idx = 0;
    BatchRowPhase phase = BatchRowPhase::kDecodeStep;
    std::uint64_t start_position = 0;
    std::uint32_t padded_tokens = 0;
  };
  struct SlidingChunkQuery {
    std::uint64_t start_position = 0;
    std::uint32_t desired_valid = 0;
  };
  std::uint32_t count_active_ane_prefill_turns_locked() const noexcept;
  void rebuild_group_binding_locked(ActiveTurn& turn, std::size_t g) noexcept;
  void refresh_turn_group_bindings_locked(ActiveTurn& turn) noexcept;
  std::span<const BatchPhysicalGroupBinding> bind_row_physical_groups_locked(
      SubmissionRecord& sub, const ActiveTurn& turn,
      RowBindingQuery query) noexcept;
  void retire_passed_sliding_pages_locked(ActiveTurn& turn) noexcept;
  std::uint32_t fit_sliding_group_chunk_locked(
      ActiveTurn& turn, SlidingChunkQuery query) noexcept;

  const models::ResolvedModel* model_ = nullptr;
  const runtime::PreparedModel* prepared_model_ = nullptr;
  const runtime::LoadPlan* load_plan_ = nullptr;
  SequenceCachePool* cache_pool_ = nullptr;
  const SequenceExecutionIdentity* execution_identity_ = nullptr;
  std::shared_ptr<const BatchExecutor> batch_executor_;
  HostStorageSpec spec_{};
  runtime::PreparedStateLayout state_layout_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> state_id_to_owner_idx_;
  std::uint64_t max_active_sequence_tokens_ = 0;
  std::size_t state_owner_count_ = 0;
  std::size_t checkpoints_per_owner_cap_ = 8;
  std::uint32_t kv_block_tokens_ = 16;
  std::size_t max_blocks_per_seq_ = 1;
  // Zero for logical and fixed-state-only executors.
  std::size_t planned_kv_blocks_ = 0;
  std::vector<PhysicalGroupConfig> physical_groups_;
  std::size_t primary_paged_group_idx_ = kMaxPhysicalGroups;
  std::size_t fixed_group_idx_ = kMaxPhysicalGroups;

  mutable std::mutex mutex_;
  std::condition_variable coord_cv_;
  std::condition_variable turn_exec_cv_;
  std::condition_variable ready_cv_;

  // Waiting queue & admission fairness state.
  std::vector<WaitingEntry> waiting_;
  std::uint64_t next_enqueue_seq_ = 1;
  std::uint64_t first_claim_enqueue_seq_ = 0;

  // Active turns (`worker_limit` slots) and precomputed per-slice owner
  // bindings (physical slice/block/logits ownership lives in
  // `SequenceCachePool`).
  std::vector<std::unique_ptr<ActiveTurn>> turns_;
  std::vector<BackingSlot> backing_slots_;
  runtime::RetainedLogitsPoolSpec retained_logits_pool_spec_{};
  std::uint32_t retained_logits_buffer_index_ = 0;
  std::uint64_t reserved_seq_tokens_ = 0;
  std::uint64_t next_turn_id_ = 1;
  std::uint64_t next_submission_id_ = 1;
  std::uint64_t next_lease_tag_ = 1;
  std::uint64_t next_storage_generation_ = 1;

  // Round-robin dispatch state.
  std::vector<std::uint8_t> round_remaining_;

  // Preallocated submission table & completion ring.
  std::vector<SubmissionRecord> submissions_;
  std::vector<std::uint32_t> completed_ring_;
  std::size_t comp_head_ = 0;
  std::size_t comp_tail_ = 0;
  std::size_t comp_count_ = 0;

  // Preallocated physical scratch & handoff lease table.
  std::vector<TrackedPlacement> placements_;

  // Reusable temporary scratch vectors (preallocated once at init).
  std::vector<std::uint32_t> scratch_turn_indices_;
  std::vector<std::uint32_t> scratch_lease_indices_;
  std::vector<BatchScratchLease> scratch_leases_;
  std::vector<std::vector<std::uint32_t>> scratch_group_read_;
  std::vector<std::vector<std::uint32_t>> scratch_group_write_;
  std::vector<SequenceCachePool::ResourcePoolAccess::GroupRelease>
      scratch_group_releases_;
  std::vector<std::uint32_t> scratch_retire_read_;
  std::vector<std::uint32_t> scratch_retire_write_;
  std::vector<std::uint32_t> scratch_replenish_pages_;

  std::thread coordinator_thread_;

  BatchCapabilities capabilities_{};
  std::uint32_t max_batch_tokens_ = 512;
  std::uint32_t max_in_flight_submissions_ = 1;
  std::uint32_t active_workers_ = 0;
  std::uint32_t decode_rr_cursor_ = 0;
  std::uint32_t prefill_rr_cursor_ = 0;
  std::uint32_t in_flight_submissions_ = 0;

  bool retained_logits_pool_backed_ = false;
  bool retained_logits_eligible_ = false;
  bool block_table_eligible_ = true;
  bool decode_lookahead_plan_eligible_ = false;
  bool track_idle_cache_tokens_ = false;
  bool shutting_down_ = false;
  bool coordinator_started_ = false;
  bool has_first_claim_ = false;
  bool prompt_due_before_next_round_ = false;
};

}  // namespace metallm::inference::scheduler_internal

#endif  // METALLM_SRC_INFERENCE_SCHEDULER_INTERNAL_HPP_
