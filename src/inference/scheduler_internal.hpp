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

#include "metallm/core/error.hpp"
#include "metallm/inference/host_storage.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"

namespace metallm::inference::scheduler_internal {

inline constexpr std::size_t kSchedulerErrorDetailCap = 256;

// Computes exact host bytes for the preallocated coordinator tables (waiting
// queue, active turn records, round-robin tracking, submission/completion
// records, per-row error buffers, per-owner outcome/checkpoint storage,
// sequence backing slot tables, and scratch lease tables).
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
  std::string_view shared_prefix_scope;
  ResumeWorkspace* resume_workspace = nullptr;
  ResumePlan* resume_plan_out = nullptr;
  SequenceCachePool::Lease* base_cache_lease_out = nullptr;
};

// One event delivered from the coordinator to the turn's owning worker thread.
struct TurnWorkerEvent {
  std::uint64_t prefill_position = 0;
  std::uint64_t final_processed_position = 0;
  std::uint64_t final_storage_generation = 0;
  std::uint64_t final_backing_id = 0;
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
                              std::span<BatchRowOutcome> outcomes) noexcept {
    return BatchCompletion(ctx, publish, key, outcomes);
  }
  static void disarm(BatchCompletion& completion) noexcept {
    completion.disarm();
  }
};

// Per-engine host scheduler & admission coordinator.
// - In TurnExecutor mode (`batch_executor == nullptr`), manages the waiting
//   queue, admission-time prefix reselection, idle cache reclamation, oldest-
//   fitting + first-claim-after-bypass admission, and queued cancellation
//   without spawning a coordinator thread.
// - In BatchExecutor mode (`batch_executor != nullptr`), also runs one
//   prestarted CPU coordinator thread owning ready queues, round-robin decode/
//   first-token rotation, bounded prompt chunks, physical scratch/handoff
//   range leasing, exclusive writable sequence-state bindings, asynchronous
//   submission dispatch, completion retirement, fallback, and clean shutdown
//   draining.
class HostScheduler {
 public:
  struct Config {
    const models::ResolvedModel* model = nullptr;
    const runtime::PreparedModel* prepared_model = nullptr;
    const runtime::LoadPlan* load_plan = nullptr;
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

  // Copies backend-confirmed per-owner checkpoints from `worker_idx`'s active
  // turn into preallocated slot staging buffers (zero heap allocations). Must
  // be called after receiving `ev.terminal` and before `release_turn()`.
  // Returns true iff every non-alias state owner was confirmed.
  bool copy_confirmed_state_owners(
      std::uint32_t worker_idx, std::vector<StateOwnerCheckpoint>& out_owners,
      std::vector<std::vector<std::uint64_t>>& out_checkpoints) const;

  // --- Shared worker release & operational metrics -------------------------

  // Releases `worker_idx`'s active turn slot, sequence token reservation, and
  // private backing slot after commit/rollback completes, waking admission for
  // waiting turns. When `committed_to_cache` is true, transfers ownership of
  // the backing slot to `SequenceCachePool`; otherwise frees it for reuse.
  void release_turn(std::uint32_t worker_idx,
                    bool committed_to_cache = false) noexcept;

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
    kTerminal,
  };

  enum class BackingState : std::uint8_t {
    kFree,
    kActive,
    kCommittedToCache,
  };

  struct TrackedPlacement {
    BatchScratchLease lease;
    std::uint64_t owner_tag = 0;  // 0 = free; >0 = submission or turn handoff.
  };

  struct LeaseTagFilter {
    std::uint64_t owner_tag = 0;
    std::uint64_t allowed_a = 0;
    std::uint64_t allowed_b = 0;
  };

  struct RowErrorBuffer {
    std::size_t len = 0;
    std::array<char, kSchedulerErrorDetailCap> buf{};

    std::string_view view() const noexcept {
      return std::string_view(buf.data(), len);
    }
  };

  struct ConfirmedOwnerState {
    std::uint64_t processed_position = 0;
    std::uint64_t earliest_retained_position = 0;
    std::uint32_t owner_id = 0;
    std::uint32_t state_id = 0;
    std::uint32_t checkpoint_count = 0;
    bool populated = false;
  };

  // Preallocated physical/logical sequence state backing slice.
  struct BackingSlot {
    std::uint64_t backing_id = 0;
    std::uint64_t owner_turn_id = 0;
    std::vector<BatchStateOwnerBinding> owners;
    BackingState state = BackingState::kFree;
  };

  static constexpr std::size_t kMaxRowHandoffLeases = 4;

  struct ReservedRowHandoffs {
    std::array<std::uint32_t, kMaxRowHandoffLeases> placements{};
    std::array<bool, kMaxRowHandoffLeases> retain_for_projection{};
    std::uint32_t count = 0;
    std::optional<std::uint32_t> primary_output_placement;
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
    std::vector<ConfirmedOwnerState> confirmed_owners;
    // Flat preallocated checkpoint storage: `owner_idx *
    // max_checkpoints_per_owner`.
    std::vector<std::uint64_t> confirmed_checkpoints;
    std::condition_variable worker_cv;

    std::uint32_t worker_slot = 0;
    std::uint32_t max_output_tokens = 0;
    std::uint32_t next_decode_token = 0;
    std::uint32_t pending_token_id = 0;
    std::optional<std::uint32_t> backing_slot_idx;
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
    // Flat preallocated per-row owner outcomes (`workers * owner_count`) and
    // per-owner checkpoint buffers (`workers * owner_count * cp_cap`).
    std::vector<BatchStateOwnerOutcome> row_outcome_owners;
    std::vector<std::uint64_t> row_outcome_checkpoints;
    std::vector<BatchScratchLease> scratch_leases;
    std::vector<std::uint32_t> scratch_lease_indices;
    // Placements reserved for handoff/transfer per row (retained placements
    // transfer to `turn.held_handoff_placements` on final prefill completion,
    // while prefill-only transfer placements release with the submission).
    std::vector<ReservedRowHandoffs> row_reserved_handoffs;
    runtime::PreparedModel::ActiveUse active_use;
    std::size_t error_detail_len = 0;

    std::uint32_t total_valid_tokens = 0;
    std::uint32_t total_padded_tokens = 0;

    runtime::ExecutionTarget target = runtime::ExecutionTarget::kMetal;
    runtime::ExecutionPhase phase = runtime::ExecutionPhase::kDecode;
    bool in_use = false;
    // Completion fields written by `publish_completion()` before pushing to
    // `completed_ring_`.
    bool completed_ok = true;
    bool fallback_eligible = false;
    ErrorCode completion_error_code = ErrorCode::kInvalidArgument;
    Retryability completion_retryability = Retryability::kPermanent;
    std::array<char, kSchedulerErrorDetailCap> error_detail_buf{};
  };

  struct WaitingEntry {
    QueuedTurnInput input;
    std::uint64_t enqueue_seq = 0;
  };

  struct AdmissionPrepared {
    std::uint64_t needed_tokens = 0;
    std::optional<std::uint32_t> backing_slot_idx;
  };

  static void publish_completion_trampoline(
      void* ctx, BatchSubmissionKey key,
      const BatchCompletionStatus& status) noexcept;

  void publish_completion(BatchSubmissionKey key,
                          const BatchCompletionStatus& status) noexcept;

  void coordinator_loop();

  void sweep_reclaimed_backings_locked() noexcept;
  std::optional<std::uint32_t> try_acquire_backing_slot_locked(
      std::uint64_t pinned_base_backing_id = 0) noexcept;

  // Evaluates live prefix candidates, reclaims idle cache entries if needed,
  // and checks worker, sequence token, and writable backing capacity together.
  // Treats prefix reuse as an optimization: if retaining a candidate prevents
  // progress while a feasible resume or cold replay fits, drops provisional
  // claims and selects the feasible path. On true, keeps `base_cache_lease_out`
  // pinned (when reusing a base) and fills `out_prepared`. On false, leaves
  // `base_cache_lease_out` empty so waiters hold no pins or partial
  // reservations.
  bool try_prepare_admission_locked(const WaitingEntry& entry,
                                    AdmissionPrepared& out_prepared) noexcept;

  // Admits waiting turns into free `turns_` slots following oldest-fitting +
  // first-claim-after-bypass rules. Returns number of turns admitted.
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

  void attach_row_outcome_owners_locked(SubmissionRecord& sub,
                                        std::size_t row_idx,
                                        const ActiveTurn& turn) noexcept;
  bool capture_confirmed_owners_locked(ActiveTurn& turn,
                                       const BatchRowOutcome& out) noexcept;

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

  const models::ResolvedModel* model_ = nullptr;
  const runtime::PreparedModel* prepared_model_ = nullptr;
  const runtime::LoadPlan* load_plan_ = nullptr;
  SequenceCachePool* cache_pool_ = nullptr;
  const SequenceExecutionIdentity* execution_identity_ = nullptr;
  std::shared_ptr<const BatchExecutor> batch_executor_;
  HostStorageSpec spec_{};
  std::uint64_t max_active_sequence_tokens_ = 0;
  std::size_t state_owner_count_ = 0;
  std::size_t checkpoints_per_owner_cap_ = 8;

  mutable std::mutex mutex_;
  std::condition_variable coord_cv_;
  std::condition_variable turn_exec_cv_;
  std::condition_variable ready_cv_;

  // Waiting queue & admission fairness state.
  std::vector<WaitingEntry> waiting_;
  std::uint64_t next_enqueue_seq_ = 1;
  std::uint64_t first_claim_enqueue_seq_ = 0;

  // Active turns (`worker_limit` slots) & writable sequence backing pool.
  std::vector<std::unique_ptr<ActiveTurn>> turns_;
  std::vector<BackingSlot> backing_slots_;
  std::uint64_t reserved_seq_tokens_ = 0;
  std::uint64_t next_turn_id_ = 1;
  std::uint64_t next_submission_id_ = 1;
  std::uint64_t next_lease_tag_ = 1;
  std::uint64_t next_backing_id_ = 1;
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

  std::thread coordinator_thread_;

  BatchCapabilities capabilities_{};
  std::uint32_t max_batch_tokens_ = 512;
  std::uint32_t max_in_flight_submissions_ = 1;
  std::uint32_t active_workers_ = 0;
  std::uint32_t decode_rr_cursor_ = 0;
  std::uint32_t prefill_rr_cursor_ = 0;
  std::uint32_t in_flight_submissions_ = 0;

  bool track_idle_cache_tokens_ = false;
  bool shutting_down_ = false;
  bool coordinator_started_ = false;
  bool has_first_claim_ = false;
  bool prompt_due_before_next_round_ = false;
};

}  // namespace metallm::inference::scheduler_internal

#endif  // METALLM_SRC_INFERENCE_SCHEDULER_INTERNAL_HPP_
