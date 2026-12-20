#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "inference/scheduler_internal.hpp"

namespace metallm::inference {

// --- BatchCompletion -------------------------------------------------------

BatchCompletion::BatchCompletion(void* ctx, PublishFn publish,
                                 BatchSubmissionKey key,
                                 std::span<BatchRowOutcome> outcomes) noexcept
    : ctx_(ctx), publish_(publish), key_(key), outcomes_(outcomes) {}

BatchCompletion::BatchCompletion(BatchCompletion&& other) noexcept
    : ctx_(std::exchange(other.ctx_, nullptr)),
      publish_(std::exchange(other.publish_, nullptr)),
      key_(std::exchange(other.key_, BatchSubmissionKey{})),
      outcomes_(std::exchange(other.outcomes_, std::span<BatchRowOutcome>{})) {}

BatchCompletion& BatchCompletion::operator=(BatchCompletion&& other) noexcept {
  if (this != &other) {
    if (publish_ != nullptr) {
      complete(BatchCompletionStatus{
          .ok = false,
          .error_code = ErrorCode::kInconsistent,
          .retryability = Retryability::kPermanent,
          .detail = "accepted BatchCompletion overwritten before completion",
          .fallback_eligible = false});
    }
    ctx_ = std::exchange(other.ctx_, nullptr);
    publish_ = std::exchange(other.publish_, nullptr);
    key_ = std::exchange(other.key_, BatchSubmissionKey{});
    outcomes_ = std::exchange(other.outcomes_, std::span<BatchRowOutcome>{});
  }
  return *this;
}

BatchCompletion::~BatchCompletion() noexcept {
  if (publish_ != nullptr) {
    complete(BatchCompletionStatus{
        .ok = false,
        .error_code = ErrorCode::kInconsistent,
        .retryability = Retryability::kPermanent,
        .detail = "accepted BatchCompletion destroyed without publishing",
        .fallback_eligible = false});
  }
}

void BatchCompletion::complete(BatchCompletionStatus status) noexcept {
  const PublishFn fn = std::exchange(publish_, nullptr);
  void* ctx = std::exchange(ctx_, nullptr);
  const BatchSubmissionKey key = key_;
  outcomes_ = {};
  if (fn != nullptr) {
    fn(ctx, key, status);
  }
}

void BatchCompletion::disarm() noexcept {
  ctx_ = nullptr;
  publish_ = nullptr;
  key_ = BatchSubmissionKey{};
  outcomes_ = {};
}

namespace scheduler_internal {

namespace {

bool ranges_overlap(const BatchScratchLease& a,
                    const BatchScratchLease& b) noexcept {
  if (a.arena_id != b.arena_id) {
    return false;
  }
  return a.offset < b.offset + b.size_bytes &&
         b.offset < a.offset + a.size_bytes;
}

bool schedule_references_buffer(const runtime::PhaseSchedule* schedule,
                                std::uint32_t buffer_id) noexcept {
  if (schedule == nullptr) {
    return true;
  }
  for (const runtime::ScheduledStep& step : schedule->steps) {
    for (const std::uint32_t bid : step.scratch_buffer_ids) {
      if (bid == buffer_id) {
        return true;
      }
    }
  }
  return false;
}

bool placement_consumed_by_projection(const runtime::PhaseSchedule* schedule,
                                      std::uint32_t buffer_id) noexcept {
  if (schedule == nullptr) {
    return true;
  }
  for (const runtime::ScheduledStep& step : schedule->steps) {
    if (step.op_kind != runtime::GraphOpKind::kOutputProjection) {
      continue;
    }
    for (const std::uint32_t bid : step.scratch_buffer_ids) {
      if (bid == buffer_id) {
        return true;
      }
    }
  }
  return false;
}

void copy_detail(std::string_view src,
                 std::array<char, kSchedulerErrorDetailCap>& dst,
                 std::size_t& dst_len) noexcept {
  const std::size_t n = std::min(src.size(), dst.size());
  if (n > 0) {
    std::memcpy(dst.data(), src.data(), n);
  }
  dst_len = n;
}

// Invokes `submit_batch` while allowing the caller to inspect whether a
// refusing backend left `completion` unconsumed (still armed).
Result<void> invoke_submit_batch(const BatchExecutor& exec,
                                 const BatchSubmission& view,
                                 BatchCompletion& completion) {
  return exec.submit_batch(view, std::move(completion));
}

std::size_t count_non_alias_owners(
    const models::ResolvedModel* model) noexcept {
  if (model == nullptr) {
    return 0;
  }
  std::size_t count = 0;
  for (const models::StateSpec& st : model->state) {
    if (!st.alias_of_state.has_value()) {
      ++count;
    }
  }
  return count;
}

}  // namespace

std::uint64_t compute_scheduler_host_bytes(
    const HostStorageSpec& spec) noexcept {
  const std::uint64_t workers = std::max<std::uint32_t>(1U, spec.worker_limit);
  const std::uint64_t in_flight_reqs =
      std::max<std::size_t>(workers, spec.max_in_flight_requests);
  const std::uint64_t sub_slots =
      std::max<std::uint32_t>(1U, spec.max_in_flight_submissions);
  const std::uint64_t placements =
      std::max<std::size_t>(4U + workers, spec.max_scratch_placements);
  const std::uint64_t owners = spec.max_state_owners;
  const std::uint64_t cp_cap =
      std::max<std::size_t>(1U, spec.max_checkpoints_per_owner);
  const std::uint64_t backing_slots =
      workers + std::max<std::size_t>(1U, spec.max_cache_entries);

  const std::uint64_t waiting_bytes =
      in_flight_reqs * (sizeof(QueuedTurnInput) + sizeof(std::uint64_t));
  const std::uint64_t active_turn_bytes =
      workers * (sizeof(TurnWorkerEvent) + sizeof(std::condition_variable) +
                 320ULL + sizeof(void*) + owners * 32ULL +
                 owners * cp_cap * sizeof(std::uint64_t));
  const std::uint64_t backing_table_bytes =
      backing_slots * (48ULL + owners * sizeof(BatchStateOwnerBinding));
  const std::uint64_t rr_bytes = workers * sizeof(std::uint8_t);
  const std::uint64_t per_submission_bytes =
      workers *
          (sizeof(BatchRow) + sizeof(std::uint32_t) + sizeof(BatchRowOutcome) +
           sizeof(std::array<std::uint32_t, 4>) + sizeof(std::array<bool, 4>) +
           sizeof(std::uint32_t) + sizeof(std::optional<std::uint32_t>) +
           kSchedulerErrorDetailCap + sizeof(std::size_t) +
           owners * sizeof(BatchStateOwnerOutcome) +
           owners * cp_cap * sizeof(std::uint64_t)) +
      placements * (sizeof(BatchScratchLease) + sizeof(std::uint32_t)) +
      kSchedulerErrorDetailCap + 128ULL;
  const std::uint64_t submissions_bytes = sub_slots * per_submission_bytes;
  const std::uint64_t completion_ring_bytes =
      (sub_slots + 1ULL) * sizeof(std::uint32_t);
  const std::uint64_t lease_table_bytes =
      placements * (sizeof(BatchScratchLease) + sizeof(std::uint64_t));
  const std::uint64_t scratch_temp_bytes =
      workers * sizeof(std::uint32_t) +
      placements * (sizeof(std::uint32_t) + sizeof(BatchScratchLease));

  return sizeof(HostScheduler) + waiting_bytes + active_turn_bytes +
         backing_table_bytes + rr_bytes + submissions_bytes +
         completion_ring_bytes + lease_table_bytes + scratch_temp_bytes;
}

HostScheduler::HostScheduler(Config config)
    : model_(config.model),
      prepared_model_(config.prepared_model),
      load_plan_(config.prepared_model != nullptr
                     ? &config.prepared_model->plan()
                     : config.load_plan),
      cache_pool_(config.cache_pool),
      execution_identity_(config.execution_identity),
      batch_executor_(std::move(config.batch_executor)),
      spec_(config.storage_spec),
      max_active_sequence_tokens_(
          config.max_active_sequence_tokens > 0
              ? config.max_active_sequence_tokens
              : static_cast<std::uint64_t>(
                    std::max<std::uint32_t>(1U, spec_.worker_limit)) *
                    spec_.max_context_tokens),
      state_owner_count_(std::max(spec_.max_state_owners,
                                  count_non_alias_owners(config.model))),
      checkpoints_per_owner_cap_(
          std::max<std::size_t>(1U, spec_.max_checkpoints_per_owner)),
      capabilities_(batch_executor_ ? batch_executor_->capabilities()
                                    : BatchCapabilities{}),
      max_batch_tokens_(std::max<std::uint32_t>(1U, spec_.max_batch_tokens)),
      max_in_flight_submissions_(std::clamp<std::uint32_t>(
          std::max<std::uint32_t>(1U, capabilities_.max_in_flight_submissions),
          1U, std::max<std::uint32_t>(1U, spec_.max_in_flight_submissions))),
      track_idle_cache_tokens_(config.track_idle_cache_tokens) {
  const std::size_t workers = std::max<std::uint32_t>(1U, spec_.worker_limit);
  const std::size_t max_reqs =
      std::max<std::size_t>(workers, spec_.max_in_flight_requests);

  waiting_.reserve(max_reqs);
  turns_.reserve(workers);
  for (std::size_t i = 0; i < workers; ++i) {
    auto t = std::make_unique<ActiveTurn>();
    t->worker_slot = static_cast<std::uint32_t>(i);
    t->confirmed_owners.resize(state_owner_count_);
    t->confirmed_checkpoints.resize(state_owner_count_ *
                                    checkpoints_per_owner_cap_);
    turns_.push_back(std::move(t));
  }
  round_remaining_.assign(workers, 0);

  // Initialize preallocated writable sequence backing slices.
  if (prepared_model_ != nullptr &&
      !prepared_model_->state_owner_ranges().empty()) {
    const std::size_t slice_count =
        std::max<std::size_t>(1U, prepared_model_->plan().max_sequences());
    const auto& ranges = prepared_model_->state_owner_ranges();
    state_owner_count_ = ranges.size();
    backing_slots_.resize(slice_count);
    for (std::size_t s = 0; s < slice_count; ++s) {
      backing_slots_[s].owners.reserve(ranges.size());
      for (const runtime::PreparedStateOwnerRange& r : ranges) {
        backing_slots_[s].owners.push_back(BatchStateOwnerBinding{
            .owner_id = r.owner_id,
            .primary_state_id = r.primary_state_id,
            .buffer_index = r.buffer,
            .offset =
                r.offset + static_cast<std::uint64_t>(s) * r.per_sequence_bytes,
            .size_bytes = r.per_sequence_bytes,
            .alignment = r.alignment,
            .encoding = r.encoding});
      }
    }
  } else if (load_plan_ != nullptr &&
             !load_plan_->state_owner_ranges().empty()) {
    const std::size_t slice_count =
        std::max<std::size_t>(1U, load_plan_->max_sequences());
    const auto& ranges = load_plan_->state_owner_ranges();
    state_owner_count_ = ranges.size();
    backing_slots_.resize(slice_count);
    for (std::size_t s = 0; s < slice_count; ++s) {
      backing_slots_[s].owners.reserve(ranges.size());
      for (const runtime::StateOwnerRange& r : ranges) {
        backing_slots_[s].owners.push_back(BatchStateOwnerBinding{
            .owner_id = r.owner_id,
            .primary_state_id = r.primary_state_id,
            .buffer_index = r.buffer_index,
            .offset =
                r.offset + static_cast<std::uint64_t>(s) * r.per_sequence_bytes,
            .size_bytes = r.per_sequence_bytes,
            .alignment = r.alignment,
            .encoding = r.encoding});
      }
    }
  } else {
    const std::size_t slice_count =
        workers + std::max<std::size_t>(1U, spec_.max_cache_entries);
    std::vector<const models::StateSpec*> non_alias;
    if (model_ != nullptr) {
      non_alias.reserve(model_->state.size());
      for (const models::StateSpec& st : model_->state) {
        if (!st.alias_of_state.has_value()) {
          non_alias.push_back(&st);
        }
      }
    }
    state_owner_count_ = non_alias.size();
    backing_slots_.resize(slice_count);
    constexpr std::uint64_t kLogicalSliceBytes = 4096ULL;
    for (std::size_t s = 0; s < slice_count; ++s) {
      backing_slots_[s].owners.reserve(non_alias.size());
      for (std::size_t o = 0; o < non_alias.size(); ++o) {
        backing_slots_[s].owners.push_back(BatchStateOwnerBinding{
            .owner_id = non_alias[o]->id,
            .primary_state_id = non_alias[o]->id,
            .buffer_index = static_cast<std::uint32_t>(o),
            .offset = static_cast<std::uint64_t>(s) * kLogicalSliceBytes,
            .size_bytes = kLogicalSliceBytes,
            .alignment = 256ULL,
            .encoding = Encoding::kF16});
      }
    }
  }
  for (auto& t : turns_) {
    t->confirmed_owners.resize(state_owner_count_);
    t->confirmed_checkpoints.resize(state_owner_count_ *
                                    checkpoints_per_owner_cap_);
  }

  // Initialize physical scratch & handoff lease table from the immutable
  // assessed plan, or default disjoint logical ranges when unbound.
  if (load_plan_ != nullptr) {
    const auto& src = load_plan_->scratch_layout().placements;
    const std::size_t cap =
        std::max<std::size_t>(src.size(), spec_.max_scratch_placements);
    placements_.reserve(cap);
    for (const runtime::ScratchPlacement& p : src) {
      placements_.push_back(TrackedPlacement{
          .lease = BatchScratchLease{.buffer_id = p.buffer_id,
                                     .arena_id = p.arena_id,
                                     .offset = p.offset,
                                     .size_bytes = p.size_bytes,
                                     .phase = p.phase,
                                     .target = p.target,
                                     .role = p.role,
                                     .slot_index = p.slot_index},
          .owner_tag = 0});
    }
  } else {
    placements_.reserve(3U + workers);
    placements_.push_back(TrackedPlacement{
        .lease = BatchScratchLease{.buffer_id = 1,
                                   .arena_id = 0,
                                   .offset = 0,
                                   .size_bytes = 4096,
                                   .phase = runtime::ExecutionPhase::kPrefill,
                                   .target = runtime::ExecutionTarget::kMetal,
                                   .role = runtime::ScratchBufferRole::kGeneral,
                                   .slot_index = 0},
        .owner_tag = 0});
    placements_.push_back(TrackedPlacement{
        .lease = BatchScratchLease{.buffer_id = 2,
                                   .arena_id = 0,
                                   .offset = 4096,
                                   .size_bytes = 4096,
                                   .phase = runtime::ExecutionPhase::kDecode,
                                   .target = runtime::ExecutionTarget::kMetal,
                                   .role = runtime::ScratchBufferRole::kGeneral,
                                   .slot_index = 0},
        .owner_tag = 0});
    placements_.push_back(TrackedPlacement{
        .lease =
            BatchScratchLease{
                .buffer_id = 3,
                .arena_id = 0,
                .offset = 8192,
                .size_bytes = 4096,
                .phase = runtime::ExecutionPhase::kProjectAndSample,
                .target = runtime::ExecutionTarget::kMetal,
                .role = runtime::ScratchBufferRole::kGeneral,
                .slot_index = 0},
        .owner_tag = 0});
    for (std::size_t w = 0; w < workers; ++w) {
      placements_.push_back(TrackedPlacement{
          .lease =
              BatchScratchLease{
                  .buffer_id = static_cast<std::uint32_t>(4U + w),
                  .arena_id = 0,
                  .offset = 12288ULL + static_cast<std::uint64_t>(w) * 1024ULL,
                  .size_bytes = 1024ULL,
                  .phase = runtime::ExecutionPhase::kHandoff,
                  .target = runtime::ExecutionTarget::kMetal,
                  .role = runtime::ScratchBufferRole::kOutputHandoff,
                  .slot_index = static_cast<std::uint32_t>(w)},
          .owner_tag = 0});
    }
  }

  const std::size_t placement_cap =
      std::max<std::size_t>(placements_.size(), spec_.max_scratch_placements);

  submissions_.resize(max_in_flight_submissions_);
  for (SubmissionRecord& sub : submissions_) {
    sub.rows.reserve(workers);
    sub.row_turn_indices.reserve(workers);
    sub.outcomes.reserve(workers);
    sub.row_error_buffers.resize(workers);
    sub.row_outcome_owners.resize(workers * state_owner_count_);
    sub.row_outcome_checkpoints.resize(workers * state_owner_count_ *
                                       checkpoints_per_owner_cap_);
    sub.scratch_leases.reserve(placement_cap);
    sub.scratch_lease_indices.reserve(placement_cap);
    sub.row_reserved_handoffs.reserve(workers);
  }
  completed_ring_.assign(
      static_cast<std::size_t>(max_in_flight_submissions_) + 1U, 0);

  scratch_turn_indices_.reserve(workers);
  scratch_lease_indices_.reserve(placement_cap);
  scratch_leases_.reserve(placement_cap);

  if (batch_executor_ != nullptr) {
    coordinator_thread_ = std::thread([this] { coordinator_loop(); });
    std::unique_lock lock(mutex_);
    ready_cv_.wait(lock, [&] { return coordinator_started_; });
  }
}

HostScheduler::~HostScheduler() { shutdown(); }

void HostScheduler::shutdown() noexcept {
  {
    const std::scoped_lock lock(mutex_);
    shutting_down_ = true;
    for (auto& turn_ptr : turns_) {
      turn_ptr->worker_cv.notify_all();
    }
  }
  coord_cv_.notify_all();
  turn_exec_cv_.notify_all();
  if (coordinator_thread_.joinable()) {
    coordinator_thread_.join();
  }
}

void HostScheduler::enqueue(const QueuedTurnInput& input) {
  {
    const std::scoped_lock lock(mutex_);
    const std::uint64_t seq = next_enqueue_seq_++;
    waiting_.push_back(WaitingEntry{.input = input, .enqueue_seq = seq});
  }
  if (batch_executor_ != nullptr) {
    coord_cv_.notify_one();
  } else {
    turn_exec_cv_.notify_all();
  }
}

bool HostScheduler::cancel_queued(void* slot_cookie) noexcept {
  bool removed = false;
  {
    const std::scoped_lock lock(mutex_);
    for (std::size_t i = 0; i < waiting_.size(); ++i) {
      if (waiting_[i].input.slot_cookie == slot_cookie) {
        const std::uint64_t seq = waiting_[i].enqueue_seq;
        waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(i));
        if (has_first_claim_ && first_claim_enqueue_seq_ == seq) {
          has_first_claim_ = false;
          first_claim_enqueue_seq_ = 0;
        }
        removed = true;
        break;
      }
    }
  }
  if (removed) {
    if (batch_executor_ != nullptr) {
      coord_cv_.notify_one();
    } else {
      turn_exec_cv_.notify_all();
    }
  }
  return removed;
}

void HostScheduler::mark_active_cancelled(void* slot_cookie) noexcept {
  if (batch_executor_ == nullptr) {
    return;
  }
  bool woke_coord = false;
  {
    const std::scoped_lock lock(mutex_);
    for (std::size_t i = 0; i < turns_.size(); ++i) {
      ActiveTurn& turn = *turns_[i];
      if (!turn.active || turn.slot_cookie != slot_cookie) {
        continue;
      }
      turn.cancelled = true;
      round_remaining_[i] = 0;
      if (!turn.has_in_flight) {
        retire_turn_handoff_locked(turn);
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
        turn.worker_cv.notify_one();
        woke_coord = true;
      }
      break;
    }
  }
  if (woke_coord) {
    coord_cv_.notify_one();
  }
}

std::uint32_t HostScheduler::active_workers() const noexcept {
  const std::scoped_lock lock(mutex_);
  return active_workers_;
}

// --- Worker Interface (TurnExecutor Mode) ----------------------------------

bool HostScheduler::wait_for_turn_executor_work(
    std::uint32_t worker_idx, void*& out_slot_cookie) noexcept {
  std::unique_lock lock(mutex_);
  for (;;) {
    void* cookie = nullptr;
    if (admit_waiting_locked(/*for_turn_executor=*/true, worker_idx, &cookie) >
        0) {
      out_slot_cookie = cookie;
      return true;
    }
    if (shutting_down_ && waiting_.empty()) {
      return false;
    }
    turn_exec_cv_.wait(lock);
  }
}

// --- Worker Interface (BatchExecutor Mode) ---------------------------------

bool HostScheduler::wait_for_assigned_turn(std::uint32_t worker_idx,
                                           void*& out_slot_cookie) noexcept {
  ActiveTurn& turn = *turns_[worker_idx];
  std::unique_lock lock(mutex_);
  turn.worker_cv.wait(lock,
                      [&] { return turn.worker_assigned || shutting_down_; });
  if (!turn.worker_assigned) {
    return false;
  }
  turn.worker_assigned = false;
  out_slot_cookie = turn.slot_cookie;
  return true;
}

bool HostScheduler::mark_worker_ready(std::uint32_t worker_idx) noexcept {
  bool ready = false;
  {
    const std::scoped_lock lock(mutex_);
    ActiveTurn& turn = *turns_[worker_idx];
    if (turn.cancelled || turn.stage == TurnStage::kTerminal) {
      ready = false;
    } else if (turn.resume_position == turn.prompt_tokens.size() &&
               turn.uses_retained_logits) {
      // Exact prefix hit with usable retained logits: skip prefill completely
      // and proceed straight to Metal projection/sampling.
      turn.prefill_notified = true;
      turn.prefill_complete_pending = true;
      turn.prefill_completed_position = turn.processed_position;
      if (turn.max_output_tokens == 0) {
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
      } else {
        turn.stage = TurnStage::kReadyForProjectAndSample;
      }
      ready = true;
    } else if (turn.processed_position < turn.prompt_tokens.size()) {
      turn.stage = TurnStage::kReadyForPrefill;
      ready = true;
    } else {
      turn.prefill_notified = true;
      turn.prefill_complete_pending = true;
      turn.prefill_completed_position = turn.processed_position;
      turn.stage = (turn.max_output_tokens == 0)
                       ? TurnStage::kTerminal
                       : TurnStage::kReadyForProjectAndSample;
      if (turn.stage == TurnStage::kTerminal) {
        turn.terminal_pending = true;
      }
      ready = true;
    }
  }
  coord_cv_.notify_one();
  return ready;
}

void HostScheduler::mark_worker_init_failed(std::uint32_t worker_idx) noexcept {
  {
    const std::scoped_lock lock(mutex_);
    ActiveTurn& turn = *turns_[worker_idx];
    retire_turn_handoff_locked(turn);
    turn.stage = TurnStage::kTerminal;
    turn.terminal_pending = false;
  }
  coord_cv_.notify_one();
}

void HostScheduler::wait_for_turn_event(std::uint32_t worker_idx,
                                        TurnWorkerEvent& out_event) noexcept {
  ActiveTurn& turn = *turns_[worker_idx];
  std::unique_lock lock(mutex_);
  turn.worker_cv.wait(lock, [&] {
    return turn.prefill_complete_pending || turn.token_ready_pending ||
           turn.terminal_pending || shutting_down_;
  });

  out_event = TurnWorkerEvent{};
  if (turn.prefill_complete_pending) {
    turn.prefill_complete_pending = false;
    out_event.prefill_complete = true;
    out_event.prefill_position = turn.prefill_completed_position;
  }
  if (turn.token_ready_pending) {
    turn.token_ready_pending = false;
    out_event.token_ready = true;
    out_event.token_id = turn.pending_token_id;
    out_event.token_processed_into_state = turn.pending_token_processed;
  }
  if (turn.terminal_pending ||
      (shutting_down_ && !turn.has_in_flight && !out_event.token_ready)) {
    turn.terminal_pending = false;
    out_event.terminal = true;
    out_event.cancelled = turn.cancelled;
    out_event.failed = turn.terminal_failed;
    out_event.error_code = turn.error_code;
    out_event.error_retryability = turn.error_retryability;
    copy_detail(
        std::string_view(turn.error_detail_buf.data(), turn.error_detail_len),
        out_event.error_detail_buf, out_event.error_detail_len);
    out_event.final_processed_position = turn.processed_position;
    out_event.final_has_next_token_logits = turn.last_has_next_token_logits;
    out_event.final_storage_generation = turn.confirmed_storage_generation;
    out_event.final_backing_id = turn.backing_id;
    out_event.has_confirmed_state_owners = turn.has_confirmed_owners;
  }
}

void HostScheduler::ack_token(std::uint32_t worker_idx, bool continue_decode,
                              std::uint32_t last_token_id) noexcept {
  {
    const std::scoped_lock lock(mutex_);
    ActiveTurn& turn = *turns_[worker_idx];
    if (!turn.active) {
      return;
    }
    if (turn.cancelled || turn.terminal_failed || !continue_decode) {
      retire_turn_handoff_locked(turn);
      turn.stage = TurnStage::kTerminal;
      turn.terminal_pending = true;
      turn.worker_cv.notify_one();
    } else {
      turn.next_decode_token = last_token_id;
      turn.stage = TurnStage::kReadyForDecode;
    }
  }
  coord_cv_.notify_one();
}

bool HostScheduler::copy_confirmed_state_owners(
    std::uint32_t worker_idx, std::vector<StateOwnerCheckpoint>& out_owners,
    std::vector<std::vector<std::uint64_t>>& out_checkpoints) const {
  const std::scoped_lock lock(mutex_);
  const ActiveTurn& turn = *turns_[worker_idx];
  out_owners.clear();
  if (state_owner_count_ == 0) {
    return true;
  }
  if (!turn.has_confirmed_owners ||
      out_checkpoints.size() < state_owner_count_ ||
      out_owners.capacity() < state_owner_count_) {
    return false;
  }
  for (std::size_t i = 0; i < state_owner_count_; ++i) {
    const ConfirmedOwnerState& src = turn.confirmed_owners[i];
    if (!src.populated) {
      out_owners.clear();
      return false;
    }
    auto& dst_cps = out_checkpoints[i];
    dst_cps.clear();
    const std::size_t cp_n =
        std::min<std::size_t>(src.checkpoint_count, dst_cps.capacity());
    const std::size_t base = i * checkpoints_per_owner_cap_;
    for (std::size_t c = 0; c < cp_n; ++c) {
      dst_cps.push_back(turn.confirmed_checkpoints[base + c]);
    }
    out_owners.push_back(StateOwnerCheckpoint{
        .state_id = src.state_id,
        .processed_position = src.processed_position,
        .checkpoint_positions = dst_cps,
        .earliest_retained_position = src.earliest_retained_position});
  }
  return true;
}

void HostScheduler::release_turn(std::uint32_t worker_idx,
                                 bool committed_to_cache) noexcept {
  {
    const std::scoped_lock lock(mutex_);
    ActiveTurn& turn = *turns_[worker_idx];
    if (turn.active) {
      retire_turn_handoff_locked(turn);
      if (turn.backing_slot_idx.has_value() &&
          *turn.backing_slot_idx < backing_slots_.size()) {
        BackingSlot& bs = backing_slots_[*turn.backing_slot_idx];
        if (committed_to_cache && turn.backing_id != 0) {
          bs.state = BackingState::kCommittedToCache;
          bs.backing_id = turn.backing_id;
          bs.owner_turn_id = 0;
        } else {
          bs.state = BackingState::kFree;
          bs.backing_id = 0;
          bs.owner_turn_id = 0;
        }
      }
      if (reserved_seq_tokens_ >= turn.reserved_seq_tokens) {
        reserved_seq_tokens_ -= turn.reserved_seq_tokens;
      } else {
        reserved_seq_tokens_ = 0;
      }
      if (active_workers_ > 0) {
        --active_workers_;
      }
      turn.active = false;
      turn.stage = TurnStage::kIdle;
      turn.slot_cookie = nullptr;
      turn.base_cache = nullptr;
      turn.backing_slot_idx.reset();
      turn.backing_id = 0;
      turn.assigned_storage_generation = 0;
      turn.confirmed_storage_generation = 0;
      turn.has_confirmed_owners = false;
      turn.has_in_flight = false;
      turn.cancelled = false;
      turn.worker_assigned = false;
      turn.prefill_complete_pending = false;
      turn.token_ready_pending = false;
      turn.terminal_pending = false;
      turn.terminal_failed = false;
      round_remaining_[worker_idx] = 0;
    }
  }
  if (batch_executor_ != nullptr) {
    coord_cv_.notify_one();
  } else {
    turn_exec_cv_.notify_all();
  }
}

// --- Sequence Backing Pool & Admission -------------------------------------

void HostScheduler::sweep_reclaimed_backings_locked() noexcept {
  if (cache_pool_ == nullptr) {
    for (BackingSlot& bs : backing_slots_) {
      if (bs.state == BackingState::kCommittedToCache) {
        bs.state = BackingState::kFree;
        bs.backing_id = 0;
      }
    }
    return;
  }
  for (BackingSlot& bs : backing_slots_) {
    if (bs.state == BackingState::kCommittedToCache &&
        !cache_pool_->is_backing_live(bs.backing_id)) {
      bs.state = BackingState::kFree;
      bs.backing_id = 0;
    }
  }
}

std::optional<std::uint32_t> HostScheduler::try_acquire_backing_slot_locked(
    std::uint64_t pinned_base_backing_id) noexcept {
  if (backing_slots_.empty()) {
    return std::nullopt;
  }

  for (;;) {
    sweep_reclaimed_backings_locked();
    for (std::uint32_t i = 0; i < backing_slots_.size(); ++i) {
      if (backing_slots_[i].state == BackingState::kFree) {
        return i;
      }
    }
    // Only attempt idle cache reclamation when at least one committed backing
    // slot is not pinned by the candidate's own read-only base. Never alias a
    // pinned read-only base slice for private writes.
    bool any_potentially_evictable = false;
    for (const BackingSlot& bs : backing_slots_) {
      if (bs.state == BackingState::kCommittedToCache &&
          (pinned_base_backing_id == 0 ||
           bs.backing_id != pinned_base_backing_id)) {
        any_potentially_evictable = true;
        break;
      }
    }
    if (!any_potentially_evictable || cache_pool_ == nullptr ||
        cache_pool_->evict_lru_idle() == 0) {
      break;
    }
  }

  return std::nullopt;
}

bool HostScheduler::try_prepare_admission_locked(
    const WaitingEntry& entry, AdmissionPrepared& out_prepared) noexcept {
  out_prepared = AdmissionPrepared{};
  const QueuedTurnInput& in = entry.input;
  const std::span<const std::uint32_t> prompt_tokens = in.prompt_tokens;
  const std::uint64_t cold_needed =
      static_cast<std::uint64_t>(prompt_tokens.size()) +
      static_cast<std::uint64_t>(in.max_output_tokens);

  // Discover up to two distinct live prefix candidates (private session cache
  // and shared prefix scope), ranked by resume position, without leaving
  // multiple provisional pins active simultaneously during admission checks.
  std::uint64_t cand_ids[2] = {0, 0};
  std::uint64_t cand_pos[2] = {0, 0};
  std::size_t cand_count = 0;

  if (cache_pool_ != nullptr && model_ != nullptr &&
      in.resume_workspace != nullptr) {
    std::uint64_t priv_id = 0;
    std::uint64_t priv_pos = 0;
    if (in.private_cache_candidate_id != 0) {
      auto priv_lease = cache_pool_->pin(in.private_cache_candidate_id);
      if (priv_lease) {
        const ResumePlan p = select_resume_position(
            *model_, prompt_tokens, &priv_lease.handle(), *in.resume_workspace);
        if (p.resume_position > 0) {
          priv_id = priv_lease.handle().handle_id;
          priv_pos = p.resume_position;
        }
      }
    }
    std::uint64_t sh_id = 0;
    std::uint64_t sh_pos = 0;
    if (!in.shared_prefix_scope.empty() && execution_identity_ != nullptr) {
      auto shared_lease = cache_pool_->find_shared_prefix(
          *model_, in.shared_prefix_scope, prompt_tokens, *execution_identity_,
          *in.resume_workspace);
      if (shared_lease) {
        const ResumePlan p = select_resume_position(*model_, prompt_tokens,
                                                    &shared_lease.handle(),
                                                    *in.resume_workspace);
        if (p.resume_position > 0) {
          sh_id = shared_lease.handle().handle_id;
          sh_pos = p.resume_position;
        }
      }
    }
    if (priv_id != 0 && sh_id != 0 && priv_id != sh_id) {
      if (sh_pos > priv_pos) {
        cand_ids[0] = sh_id;
        cand_pos[0] = sh_pos;
        cand_ids[1] = priv_id;
        cand_pos[1] = priv_pos;
      } else {
        cand_ids[0] = priv_id;
        cand_pos[0] = priv_pos;
        cand_ids[1] = sh_id;
        cand_pos[1] = sh_pos;
      }
      cand_count = 2;
    } else if (sh_id != 0) {
      cand_ids[0] = sh_id;
      cand_pos[0] = sh_pos;
      cand_count = 1;
    } else if (priv_id != 0) {
      cand_ids[0] = priv_id;
      cand_pos[0] = priv_pos;
      cand_count = 1;
    }
  }
  (void)cand_pos;

  std::uint64_t best_feasible_needed = cold_needed;
  bool found_feasible_needed = false;

  // Evaluates one admission plan (either a pinned prefix candidate or cold
  // full replay). Drops provisional pins cleanly on failure without leaking
  // partial reservations or gratuitously evicting idle cache entries.
  const auto try_plan = [&](SequenceCachePool::Lease lease,
                            const ResumePlan& plan) noexcept -> bool {
    const bool has_pinned_base =
        plan.resume_position > 0 && static_cast<bool>(lease);
    const std::uint64_t needed =
        has_pinned_base ? (plan.replay_tokens +
                           static_cast<std::uint64_t>(in.max_output_tokens))
                        : cold_needed;
    const std::uint64_t pinned_now =
        cache_pool_ != nullptr ? cache_pool_->pinned_tokens() : 0ULL;

    // Record the smallest feasible token requirement for first-claim-after-
    // bypass checks (only for plans that fit within the total budget on their
    // own, e.g. excluding a pinned prefix whose retention alone exceeds the
    // budget and must fall back to cold replay).
    const std::uint64_t self_prefix_tokens =
        has_pinned_base ? lease.handle().cached_tokens.size() : 0ULL;
    const bool single_slice_blocked =
        batch_executor_ != nullptr && has_pinned_base &&
        backing_slots_.size() == 1U && lease.handle().backing_id != 0 &&
        backing_slots_[0].state == BackingState::kCommittedToCache &&
        backing_slots_[0].backing_id == lease.handle().backing_id;
    if (!single_slice_blocked &&
        self_prefix_tokens + needed <= max_active_sequence_tokens_) {
      if (!found_feasible_needed || needed < best_feasible_needed) {
        best_feasible_needed = needed;
        found_feasible_needed = true;
      }
    }

    if (reserved_seq_tokens_ + pinned_now + needed >
        max_active_sequence_tokens_) {
      return false;
    }

    // In BatchExecutor mode, verify a distinct writable sequence backing slot
    // is available BEFORE evicting idle cache entries for token budget, so a
    // pinned candidate on a 1-sequence plan falls back cleanly to cold replay
    // without touching unrelated idle entries.
    std::optional<std::uint32_t> b_slot;
    if (batch_executor_ != nullptr) {
      const std::uint64_t base_bid =
          has_pinned_base ? lease.handle().backing_id : 0ULL;
      b_slot = try_acquire_backing_slot_locked(base_bid);
      if (!b_slot.has_value()) {
        return false;
      }
    }

    if (track_idle_cache_tokens_ && cache_pool_ != nullptr) {
      while (reserved_seq_tokens_ + cache_pool_->live_tokens() + needed >
             max_active_sequence_tokens_) {
        if (cache_pool_->evict_lru_idle() == 0) {
          break;
        }
      }
      if (reserved_seq_tokens_ + cache_pool_->live_tokens() + needed >
          max_active_sequence_tokens_) {
        return false;
      }
    }

    out_prepared.needed_tokens = needed;
    out_prepared.backing_slot_idx = b_slot;
    if (in.resume_plan_out != nullptr) {
      *in.resume_plan_out = plan;
    }
    if (in.base_cache_lease_out != nullptr) {
      *in.base_cache_lease_out = std::move(lease);
    }
    return true;
  };

  // 1. Try live prefix candidates in descending resume-position order.
  for (std::size_t c = 0; c < cand_count; ++c) {
    if (cache_pool_ == nullptr || model_ == nullptr ||
        in.resume_workspace == nullptr) {
      break;
    }
    auto lease = cache_pool_->pin(cand_ids[c]);
    if (!lease) {
      continue;
    }
    const ResumePlan plan = select_resume_position(
        *model_, prompt_tokens, &lease.handle(), *in.resume_workspace);
    if (plan.resume_position > 0 && try_plan(std::move(lease), plan)) {
      return true;
    }
  }

  // 2. Prefix reuse is an optimization: if keeping every prefix candidate
  //    exceeds budget or cannot yield independent writable storage (e.g. a
  //    1-sequence plan whose sole slice holds the session's previous state),
  //    evaluate cold full replay after releasing provisional pins.
  ResumePlan cold_plan{};
  cold_plan.resume_position = 0;
  cold_plan.replay_tokens = prompt_tokens.size();
  cold_plan.full_recompute = true;
  if (try_plan(SequenceCachePool::Lease{}, cold_plan)) {
    return true;
  }

  out_prepared.needed_tokens = best_feasible_needed;
  return false;
}

std::uint32_t HostScheduler::admit_waiting_locked(
    bool for_turn_executor, std::optional<std::uint32_t> target_worker,
    void** out_slot_cookie) noexcept {
  METALLM_DIAG_PHASE(kSchedule);
  std::uint32_t admitted = 0;

  while (!waiting_.empty() && active_workers_ < turns_.size()) {
    std::optional<std::uint32_t> free_worker;
    if (target_worker.has_value()) {
      if (!turns_[*target_worker]->active) {
        free_worker = target_worker;
      }
    } else {
      for (std::uint32_t i = 0; i < turns_.size(); ++i) {
        if (!turns_[i]->active) {
          free_worker = i;
          break;
        }
      }
    }
    if (!free_worker.has_value()) {
      break;
    }

    if (has_first_claim_ &&
        waiting_.front().enqueue_seq != first_claim_enqueue_seq_) {
      has_first_claim_ = false;
      first_claim_enqueue_seq_ = 0;
    }

    AdmissionPrepared oldest_prep{};
    std::optional<std::size_t> chosen_idx;
    AdmissionPrepared chosen_prep{};

    if (try_prepare_admission_locked(waiting_[0], oldest_prep)) {
      chosen_idx = 0;
      chosen_prep = oldest_prep;
      if (has_first_claim_ &&
          waiting_[0].enqueue_seq == first_claim_enqueue_seq_) {
        has_first_claim_ = false;
        first_claim_enqueue_seq_ = 0;
      }
    } else {
      for (std::size_t i = 1; i < waiting_.size(); ++i) {
        AdmissionPrepared cand_prep{};
        if (!try_prepare_admission_locked(waiting_[i], cand_prep)) {
          continue;
        }
        if (has_first_claim_) {
          const std::uint64_t cache_tokens =
              cache_pool_ != nullptr
                  ? (track_idle_cache_tokens_ ? cache_pool_->live_tokens()
                                              : cache_pool_->pinned_tokens())
                  : 0ULL;
          const bool leaves_worker = (active_workers_ + 2U <= turns_.size());
          const bool leaves_tokens =
              (reserved_seq_tokens_ + cache_tokens + cand_prep.needed_tokens +
                   oldest_prep.needed_tokens <=
               max_active_sequence_tokens_);
          if (!leaves_worker || !leaves_tokens) {
            if (waiting_[i].input.base_cache_lease_out != nullptr) {
              *waiting_[i].input.base_cache_lease_out =
                  SequenceCachePool::Lease{};
            }
            continue;
          }
        } else {
          has_first_claim_ = true;
          first_claim_enqueue_seq_ = waiting_[0].enqueue_seq;
        }
        chosen_idx = i;
        chosen_prep = cand_prep;
        break;
      }
    }

    if (!chosen_idx.has_value()) {
      break;
    }

    const WaitingEntry picked = waiting_[*chosen_idx];
    waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(*chosen_idx));

    ActiveTurn& turn = *turns_[*free_worker];
    turn.active = true;
    turn.worker_slot = *free_worker;
    turn.turn_id = next_turn_id_++;
    turn.slot_cookie = picked.input.slot_cookie;
    turn.prompt_tokens = picked.input.prompt_tokens;
    turn.max_output_tokens = picked.input.max_output_tokens;
    turn.reserved_seq_tokens = chosen_prep.needed_tokens;
    turn.resume_position = picked.input.resume_plan_out != nullptr
                               ? picked.input.resume_plan_out->resume_position
                               : 0ULL;
    turn.processed_position = turn.resume_position;
    turn.base_cache = (picked.input.base_cache_lease_out != nullptr &&
                       *picked.input.base_cache_lease_out)
                          ? &picked.input.base_cache_lease_out->handle()
                          : nullptr;
    turn.uses_retained_logits =
        turn.base_cache != nullptr && turn.base_cache->has_next_token_logits &&
        turn.resume_position == turn.prompt_tokens.size() &&
        turn.base_cache->processed_tokens == turn.prompt_tokens.size();
    turn.using_metal_fallback = false;
    turn.has_in_flight = false;
    turn.cancelled = false;
    turn.prefill_notified = false;
    turn.last_has_next_token_logits = turn.uses_retained_logits;
    turn.confirmed_storage_generation = 0;
    turn.has_confirmed_owners = false;
    for (ConfirmedOwnerState& co : turn.confirmed_owners) {
      co = ConfirmedOwnerState{};
    }
    turn.held_handoff_count = 0;
    turn.held_output_handoff_placement.reset();
    turn.handoff_owner_tag = 0;
    turn.prefill_complete_pending = false;
    turn.token_ready_pending = false;
    turn.terminal_pending = false;
    turn.terminal_failed = false;
    turn.error_detail_len = 0;

    // Bind exclusive writable sequence backing slot + distinct non-zero
    // generation.
    turn.backing_slot_idx = chosen_prep.backing_slot_idx;
    if (turn.backing_slot_idx.has_value()) {
      const std::uint64_t bid = next_backing_id_++;
      std::uint64_t gen = next_storage_generation_++;
      if (turn.base_cache != nullptr &&
          gen == turn.base_cache->storage_generation) {
        gen = next_storage_generation_++;
      }
      turn.backing_id = bid;
      turn.assigned_storage_generation = gen;
      BackingSlot& bs = backing_slots_[*turn.backing_slot_idx];
      bs.state = BackingState::kActive;
      bs.backing_id = bid;
      bs.owner_turn_id = turn.turn_id;
    } else {
      turn.backing_id = 0;
      turn.assigned_storage_generation = 0;
    }

    ++active_workers_;
    reserved_seq_tokens_ += chosen_prep.needed_tokens;
    ++admitted;

    if (for_turn_executor) {
      turn.stage = TurnStage::kInFlight;
      if (out_slot_cookie != nullptr) {
        *out_slot_cookie = picked.input.slot_cookie;
      }
      break;
    }

    turn.stage = TurnStage::kWaitingWorkerInit;
    turn.worker_assigned = true;
    turn.worker_cv.notify_one();
  }

  return admitted;
}

// --- Physical Scratch & Handoff Leases -------------------------------------

bool HostScheduler::placement_range_free_locked(
    std::uint32_t placement_idx, LeaseTagFilter filter) const noexcept {
  const TrackedPlacement& cand = placements_[placement_idx];
  for (std::size_t i = 0; i < placements_.size(); ++i) {
    const TrackedPlacement& other = placements_[i];
    if (other.owner_tag == 0 || other.owner_tag == filter.allowed_a ||
        other.owner_tag == filter.allowed_b) {
      continue;
    }
    if (ranges_overlap(cand.lease, other.lease)) {
      return false;
    }
  }
  return true;
}

void HostScheduler::release_lease_tag_locked(std::uint64_t owner_tag) noexcept {
  if (owner_tag == 0) {
    return;
  }
  for (TrackedPlacement& p : placements_) {
    if (p.owner_tag == owner_tag) {
      p.owner_tag = 0;
    }
  }
}

void HostScheduler::retire_turn_handoff_locked(ActiveTurn& turn) noexcept {
  if (turn.handoff_owner_tag != 0) {
    release_lease_tag_locked(turn.handoff_owner_tag);
    turn.handoff_owner_tag = 0;
  }
  turn.held_handoff_count = 0;
  turn.held_output_handoff_placement.reset();
}

bool HostScheduler::acquire_phase_leases_locked(
    runtime::ExecutionPhase phase, runtime::ExecutionTarget target,
    const runtime::PhaseSchedule* schedule, LeaseTagFilter filter,
    std::vector<std::uint32_t>& out_indices,
    std::vector<BatchScratchLease>& out_leases, bool optional_if_none) {
  const std::size_t rollback_mark = out_indices.size();
  auto rollback = [&]() noexcept {
    while (out_indices.size() > rollback_mark) {
      placements_[out_indices.back()].owner_tag = 0;
      out_indices.pop_back();
    }
    while (out_leases.size() > rollback_mark) {
      out_leases.pop_back();
    }
  };

  std::array<bool, 5> role_present{};
  bool any_matching = false;
  for (const TrackedPlacement& p : placements_) {
    if (p.lease.phase == phase && p.lease.target == target &&
        schedule_references_buffer(schedule, p.lease.buffer_id)) {
      const auto r_idx = static_cast<std::size_t>(p.lease.role);
      if (r_idx < role_present.size()) {
        role_present[r_idx] = true;
      }
      any_matching = true;
    }
  }
  if (!any_matching) {
    return optional_if_none;
  }

  for (std::size_t r_idx = 0; r_idx < role_present.size(); ++r_idx) {
    if (!role_present[r_idx]) {
      continue;
    }
    const auto role = static_cast<runtime::ScratchBufferRole>(r_idx);
    std::uint32_t min_slot = 0;
    std::uint32_t max_slot = 0;
    bool first = true;
    for (const TrackedPlacement& p : placements_) {
      if (p.lease.phase == phase && p.lease.target == target &&
          p.lease.role == role &&
          schedule_references_buffer(schedule, p.lease.buffer_id)) {
        if (first) {
          min_slot = p.lease.slot_index;
          max_slot = p.lease.slot_index;
          first = false;
        } else {
          min_slot = std::min(min_slot, p.lease.slot_index);
          max_slot = std::max(max_slot, p.lease.slot_index);
        }
      }
    }

    bool acquired_role = false;
    for (std::uint32_t slot = min_slot; slot <= max_slot; ++slot) {
      bool slot_exists = false;
      bool slot_ok = true;
      for (std::uint32_t i = 0; i < placements_.size(); ++i) {
        const TrackedPlacement& p = placements_[i];
        if (p.lease.phase == phase && p.lease.target == target &&
            p.lease.role == role && p.lease.slot_index == slot &&
            schedule_references_buffer(schedule, p.lease.buffer_id)) {
          slot_exists = true;
          if (!placement_range_free_locked(i, filter)) {
            slot_ok = false;
            break;
          }
        }
      }
      if (!slot_exists || !slot_ok) {
        continue;
      }
      for (std::uint32_t i = 0; i < placements_.size(); ++i) {
        TrackedPlacement& p = placements_[i];
        if (p.lease.phase == phase && p.lease.target == target &&
            p.lease.role == role && p.lease.slot_index == slot &&
            schedule_references_buffer(schedule, p.lease.buffer_id)) {
          p.owner_tag = filter.owner_tag;
          out_indices.push_back(i);
          out_leases.push_back(p.lease);
        }
      }
      acquired_role = true;
      break;
    }
    if (!acquired_role) {
      rollback();
      return false;
    }
  }
  return true;
}

bool HostScheduler::acquire_handoff_leases_locked(
    runtime::ExecutionTarget producer_target, bool is_final_chunk,
    const runtime::PhaseSchedule* schedule, LeaseTagFilter filter,
    std::vector<std::uint32_t>& out_indices,
    std::vector<BatchScratchLease>& out_leases,
    ReservedRowHandoffs& out_reserved, bool& out_missing_required) {
  out_reserved = ReservedRowHandoffs{};
  out_missing_required = false;

  const std::size_t rollback_mark = out_indices.size();
  auto rollback = [&]() noexcept {
    while (out_indices.size() > rollback_mark) {
      placements_[out_indices.back()].owner_tag = 0;
      out_indices.pop_back();
    }
    while (out_leases.size() > rollback_mark) {
      out_leases.pop_back();
    }
    out_reserved = ReservedRowHandoffs{};
  };

  auto acquire_role = [&](runtime::ScratchBufferRole role,
                          bool retain_if_projected, bool& out_role_present,
                          std::optional<std::uint32_t>& out_picked) -> bool {
    out_role_present = false;
    out_picked.reset();
    std::optional<std::uint32_t> best_idx;
    for (std::uint32_t i = 0; i < placements_.size(); ++i) {
      const TrackedPlacement& p = placements_[i];
      if (p.lease.phase != runtime::ExecutionPhase::kHandoff ||
          p.lease.role != role ||
          !schedule_references_buffer(schedule, p.lease.buffer_id)) {
        continue;
      }
      out_role_present = true;
      if (!placement_range_free_locked(i, filter)) {
        continue;
      }
      if (!best_idx.has_value() ||
          p.lease.slot_index < placements_[*best_idx].lease.slot_index) {
        best_idx = i;
      }
    }
    if (!out_role_present) {
      return true;
    }
    if (!best_idx.has_value()) {
      return false;
    }
    const std::uint32_t idx = *best_idx;
    placements_[idx].owner_tag = filter.owner_tag;
    out_indices.push_back(idx);
    out_leases.push_back(placements_[idx].lease);
    if (out_reserved.count < kMaxRowHandoffLeases) {
      const bool retain = retain_if_projected &&
                          placement_consumed_by_projection(
                              schedule, placements_[idx].lease.buffer_id);
      out_reserved.placements[out_reserved.count] = idx;
      out_reserved.retain_for_projection[out_reserved.count] = retain;
      ++out_reserved.count;
    }
    out_picked = idx;
    return true;
  };

  if (producer_target == runtime::ExecutionTarget::kAne) {
    if (is_final_chunk) {
      // Acquire ALL planned ANE handoff/transfer/staging roles together before
      // starting the final ANE prefill chunk so no partial handoff is issued.
      constexpr std::array<runtime::ScratchBufferRole, 4> kAneFinalRoles = {
          runtime::ScratchBufferRole::kOutputHandoff,
          runtime::ScratchBufferRole::kStateTransfer,
          runtime::ScratchBufferRole::kStaging,
          runtime::ScratchBufferRole::kGeneral};
      std::optional<std::uint32_t> output_pick;
      std::optional<std::uint32_t> staging_pick;
      std::optional<std::uint32_t> general_pick;
      for (const runtime::ScratchBufferRole role : kAneFinalRoles) {
        bool present = false;
        std::optional<std::uint32_t> picked;
        if (!acquire_role(role, /*retain_if_projected=*/true, present,
                          picked)) {
          rollback();
          return false;
        }
        if (role == runtime::ScratchBufferRole::kOutputHandoff) {
          output_pick = picked;
        } else if (role == runtime::ScratchBufferRole::kStaging) {
          staging_pick = picked;
        } else if (role == runtime::ScratchBufferRole::kGeneral) {
          general_pick = picked;
        }
      }
      out_reserved.primary_output_placement =
          output_pick.has_value()
              ? output_pick
              : (staging_pick.has_value() ? staging_pick : general_pick);
      if (!out_reserved.primary_output_placement.has_value()) {
        rollback();
        out_missing_required = true;
        return false;
      }
      // Guarantee the primary output handoff always remains live until
      // projection completes.
      for (std::uint32_t k = 0; k < out_reserved.count; ++k) {
        if (out_reserved.placements[k] ==
            *out_reserved.primary_output_placement) {
          out_reserved.retain_for_projection[k] = true;
        }
      }
      return true;
    }

    // Intermediate ANE chunk: acquire required state-transfer / staging roles
    // together and release them upon chunk completion (no projection follows).
    constexpr std::array<runtime::ScratchBufferRole, 2> kAneChunkRoles = {
        runtime::ScratchBufferRole::kStateTransfer,
        runtime::ScratchBufferRole::kStaging};
    for (const runtime::ScratchBufferRole role : kAneChunkRoles) {
      bool present = false;
      std::optional<std::uint32_t> picked;
      if (!acquire_role(role, /*retain_if_projected=*/false, present, picked)) {
        rollback();
        return false;
      }
    }
    return true;
  }

  // Metal prefill: intermediate chunks write directly into sequence state;
  // final chunk reserves a designated output handoff destination disjoint from
  // body and projection writes.
  if (!is_final_chunk) {
    return true;
  }
  constexpr std::array<runtime::ScratchBufferRole, 3> kMetalOutputRoles = {
      runtime::ScratchBufferRole::kOutputHandoff,
      runtime::ScratchBufferRole::kStaging,
      runtime::ScratchBufferRole::kGeneral};
  for (const runtime::ScratchBufferRole role : kMetalOutputRoles) {
    bool present = false;
    std::optional<std::uint32_t> picked;
    if (!acquire_role(role, /*retain_if_projected=*/true, present, picked)) {
      rollback();
      return false;
    }
    if (present && picked.has_value()) {
      out_reserved.primary_output_placement = picked;
      for (std::uint32_t k = 0; k < out_reserved.count; ++k) {
        if (out_reserved.placements[k] == *picked) {
          out_reserved.retain_for_projection[k] = true;
        }
      }
      return true;
    }
  }
  rollback();
  out_missing_required = true;
  return false;
}

// --- Per-Row Outcome & Overlap Helpers -------------------------------------

void HostScheduler::attach_row_outcome_owners_locked(
    SubmissionRecord& sub, std::size_t row_idx,
    const ActiveTurn& turn) noexcept {
  BatchRowOutcome& outcome = sub.outcomes[row_idx];
  if (state_owner_count_ == 0) {
    outcome.state_owners = {};
    return;
  }
  const std::size_t owner_base = row_idx * state_owner_count_;
  const std::span<const BatchStateOwnerBinding> bindings =
      turn.backing_slot_idx.has_value()
          ? std::span<const BatchStateOwnerBinding>(
                backing_slots_[*turn.backing_slot_idx].owners)
          : std::span<const BatchStateOwnerBinding>{};
  for (std::size_t o = 0; o < state_owner_count_; ++o) {
    BatchStateOwnerOutcome& dst = sub.row_outcome_owners[owner_base + o];
    const std::size_t cp_base = (owner_base + o) * checkpoints_per_owner_cap_;
    dst.owner_id = o < bindings.size() ? bindings[o].owner_id
                                       : static_cast<std::uint32_t>(o);
    dst.state_id = o < bindings.size() ? bindings[o].primary_state_id
                                       : static_cast<std::uint32_t>(o);
    dst.processed_position = 0;
    dst.earliest_retained_position = 0;
    dst.checkpoint_positions =
        std::span<std::uint64_t>(sub.row_outcome_checkpoints.data() + cp_base,
                                 checkpoints_per_owner_cap_);
    dst.checkpoint_count = 0;
    dst.populated = false;
  }
  outcome.state_owners = std::span<BatchStateOwnerOutcome>(
      sub.row_outcome_owners.data() + owner_base, state_owner_count_);
}

bool HostScheduler::capture_confirmed_owners_locked(
    ActiveTurn& turn, const BatchRowOutcome& out) noexcept {
  if (state_owner_count_ == 0) {
    return true;
  }
  if (out.state_owners.size() < state_owner_count_) {
    return false;
  }
  bool all_populated = true;
  for (std::size_t o = 0; o < state_owner_count_; ++o) {
    if (!out.state_owners[o].populated) {
      all_populated = false;
      break;
    }
  }
  if (!all_populated) {
    return false;
  }
  for (std::size_t o = 0; o < state_owner_count_; ++o) {
    const BatchStateOwnerOutcome& src = out.state_owners[o];
    ConfirmedOwnerState& dst = turn.confirmed_owners[o];
    dst.owner_id = src.owner_id;
    dst.state_id = src.state_id;
    // Owner confirmed progress can never exceed the turn's valid processed
    // position.
    dst.processed_position =
        std::min(src.processed_position, turn.processed_position);
    dst.earliest_retained_position =
        std::min(src.earliest_retained_position, dst.processed_position);
    const std::size_t cp_n = std::min<std::size_t>(
        {src.checkpoint_count, src.checkpoint_positions.size(),
         checkpoints_per_owner_cap_});
    const std::size_t base = o * checkpoints_per_owner_cap_;
    std::uint32_t kept = 0;
    for (std::size_t c = 0; c < cp_n; ++c) {
      const std::uint64_t cp = src.checkpoint_positions[c];
      if (cp <= dst.processed_position) {
        turn.confirmed_checkpoints[base + kept] = cp;
        ++kept;
      }
    }
    dst.checkpoint_count = kept;
    dst.populated = true;
  }
  turn.has_confirmed_owners = true;
  return true;
}

bool HostScheduler::overlap_permitted_locked(
    runtime::ExecutionPhase cand_phase,
    runtime::ExecutionTarget cand_target) const noexcept {
  if (in_flight_submissions_ == 0) {
    return true;
  }
  if (load_plan_ == nullptr) {
    return true;
  }

  const bool plan_overlap = load_plan_->scratch_layout().prefill_decode_overlap;
  const auto& ane_cap = load_plan_->ane_capability();
  const bool ane_overlap = ane_cap.has_value()
                               ? ane_cap->supports_overlap_with_decode
                               : plan_overlap;

  if (cand_target == runtime::ExecutionTarget::kAne) {
    std::uint32_t in_flight_ane = 0;
    for (const SubmissionRecord& s : submissions_) {
      if (s.in_use && s.target == runtime::ExecutionTarget::kAne) {
        ++in_flight_ane;
      }
    }
    const std::uint32_t cap_preds =
        ane_cap.has_value()
            ? std::max<std::uint32_t>(1U, ane_cap->max_concurrent_predictions)
            : 1U;
    const std::uint32_t layout_preds = std::max<std::uint32_t>(
        1U, load_plan_->scratch_layout().prediction_slots);
    if (in_flight_ane >= std::min(cap_preds, layout_preds)) {
      return false;
    }
  }

  const bool cand_is_prefill =
      (cand_phase == runtime::ExecutionPhase::kPrefill);
  const bool cand_is_decode_side =
      (cand_phase == runtime::ExecutionPhase::kDecode ||
       cand_phase == runtime::ExecutionPhase::kProjectAndSample);

  for (const SubmissionRecord& s : submissions_) {
    if (!s.in_use) {
      continue;
    }
    const bool sub_is_prefill = (s.phase == runtime::ExecutionPhase::kPrefill);
    const bool sub_is_decode_side =
        (s.phase == runtime::ExecutionPhase::kDecode ||
         s.phase == runtime::ExecutionPhase::kProjectAndSample);
    if ((cand_is_prefill && sub_is_decode_side) ||
        (cand_is_decode_side && sub_is_prefill)) {
      if (!plan_overlap) {
        return false;
      }
      if ((cand_target == runtime::ExecutionTarget::kAne ||
           s.target == runtime::ExecutionTarget::kAne) &&
          !ane_overlap) {
        return false;
      }
    }
    if (!ane_overlap &&
        (cand_target == runtime::ExecutionTarget::kAne ||
         s.target == runtime::ExecutionTarget::kAne) &&
        cand_target != s.target) {
      return false;
    }
  }
  return true;
}

// --- Dispatch Policy -------------------------------------------------------

bool HostScheduler::has_ready_decode_or_project_locked() const noexcept {
  for (const auto& t : turns_) {
    if (t->active && !t->cancelled &&
        (t->stage == TurnStage::kReadyForDecode ||
         t->stage == TurnStage::kReadyForProjectAndSample)) {
      return true;
    }
  }
  return false;
}

bool HostScheduler::has_ready_prefill_locked() const noexcept {
  for (const auto& t : turns_) {
    if (t->active && !t->cancelled && t->stage == TurnStage::kReadyForPrefill) {
      return true;
    }
  }
  return false;
}

bool HostScheduler::has_round_remaining_locked() const noexcept {
  for (std::size_t i = 0; i < round_remaining_.size(); ++i) {
    if (round_remaining_[i] != 0) {
      const ActiveTurn& t = *turns_[i];
      if (t.active && !t.cancelled &&
          (t.stage == TurnStage::kReadyForDecode ||
           t.stage == TurnStage::kReadyForProjectAndSample)) {
        return true;
      }
    }
  }
  return false;
}

void HostScheduler::snapshot_decode_round_locked() noexcept {
  bool any = false;
  for (std::size_t i = 0; i < turns_.size(); ++i) {
    const ActiveTurn& t = *turns_[i];
    if (t.active && !t.cancelled &&
        (t.stage == TurnStage::kReadyForDecode ||
         t.stage == TurnStage::kReadyForProjectAndSample)) {
      round_remaining_[i] = 1;
      any = true;
    } else {
      round_remaining_[i] = 0;
    }
  }
  if (any) {
    prompt_due_before_next_round_ = true;
  }
}

std::uint32_t HostScheduler::prefill_chunk_cap(
    runtime::ExecutionTarget target) const noexcept {
  if (target == runtime::ExecutionTarget::kAne && load_plan_ != nullptr &&
      load_plan_->ane_capability().has_value() &&
      load_plan_->ane_capability()->max_chunk_tokens > 0) {
    return load_plan_->ane_capability()->max_chunk_tokens;
  }
  return max_batch_tokens_;
}

runtime::ExecutionTarget HostScheduler::select_prefill_target(
    const ActiveTurn& turn,
    const runtime::PhaseSchedule*& out_schedule) const noexcept {
  if (load_plan_ != nullptr) {
    const runtime::PhaseSchedule& sched = load_plan_->select_prefill_schedule(
        turn.resume_position, turn.using_metal_fallback);
    out_schedule = &sched;
    return sched.default_target;
  }
  out_schedule = nullptr;
  return runtime::ExecutionTarget::kMetal;
}

bool HostScheduler::try_build_decode_or_project_locked(std::uint32_t sub_slot) {
  if (!has_round_remaining_locked()) {
    snapshot_decode_round_locked();
  }
  if (!has_ready_decode_or_project_locked()) {
    return false;
  }

  const std::uint32_t n = static_cast<std::uint32_t>(turns_.size());
  const runtime::PhaseSchedule* schedule =
      load_plan_ != nullptr ? &load_plan_->decode_schedule() : nullptr;

  std::optional<std::uint32_t> lead_idx;
  bool lead_from_round = false;
  std::uint64_t chosen_lease_tag = 0;

  // Pass 0: consider every eligible candidate in the current round (skipping
  // blocked leads without clearing their round opportunity).
  // Pass 1: if all round candidates are currently blocked, allow any runnable
  // post-snapshot decode/projection consumer (e.g. a projection holding a
  // range needed by a blocked decode lead) to run and release its lease!
  for (int pass = 0; pass < 2 && !lead_idx.has_value(); ++pass) {
    const bool want_round = (pass == 0);
    for (std::uint32_t offset = 0; offset < n; ++offset) {
      const std::uint32_t idx = (decode_rr_cursor_ + offset) % n;
      const bool in_round = (round_remaining_[idx] != 0);
      if (in_round != want_round) {
        continue;
      }
      const ActiveTurn& cand = *turns_[idx];
      if (!cand.active || cand.cancelled ||
          (cand.stage != TurnStage::kReadyForDecode &&
           cand.stage != TurnStage::kReadyForProjectAndSample)) {
        if (in_round) {
          round_remaining_[idx] = 0;
        }
        continue;
      }
      const runtime::ExecutionPhase cand_phase =
          (cand.stage == TurnStage::kReadyForDecode)
              ? runtime::ExecutionPhase::kDecode
              : runtime::ExecutionPhase::kProjectAndSample;
      if (cand.stage == TurnStage::kReadyForProjectAndSample &&
          !cand.uses_retained_logits &&
          !cand.held_output_handoff_placement.has_value()) {
        ActiveTurn& broken = *turns_[idx];
        retire_turn_handoff_locked(broken);
        set_turn_error_locked(
            broken, ErrorCode::kInconsistent, Retryability::kPermanent,
            "projection missing required final-row handoff input");
        broken.worker_cv.notify_one();
        if (in_round) {
          round_remaining_[idx] = 0;
        }
        continue;
      }
      if (!overlap_permitted_locked(cand_phase,
                                    runtime::ExecutionTarget::kMetal)) {
        continue;
      }

      const std::uint64_t lease_tag = next_lease_tag_++;
      scratch_lease_indices_.clear();
      scratch_leases_.clear();

      // Acquire phase scratch strictly disjoint from all live handoff inputs
      // (no blanket exemption allowing projection writes to alias a live final
      // hidden row!).
      const LeaseTagFilter filter{
          .owner_tag = lease_tag, .allowed_a = lease_tag, .allowed_b = 0};
      bool leases_ok = false;
      if (cand.stage == TurnStage::kReadyForDecode) {
        leases_ok = acquire_phase_leases_locked(
                        runtime::ExecutionPhase::kDecode,
                        runtime::ExecutionTarget::kMetal, schedule, filter,
                        scratch_lease_indices_, scratch_leases_,
                        /*optional_if_none=*/true) &&
                    acquire_phase_leases_locked(
                        runtime::ExecutionPhase::kProjectAndSample,
                        runtime::ExecutionTarget::kMetal, schedule, filter,
                        scratch_lease_indices_, scratch_leases_,
                        /*optional_if_none=*/true);
      } else {
        leases_ok = acquire_phase_leases_locked(
            runtime::ExecutionPhase::kProjectAndSample,
            runtime::ExecutionTarget::kMetal, schedule, filter,
            scratch_lease_indices_, scratch_leases_,
            /*optional_if_none=*/true);
      }
      if (!leases_ok) {
        release_lease_tag_locked(lease_tag);
        continue;
      }

      lead_idx = idx;
      lead_from_round = in_round;
      chosen_lease_tag = lease_tag;
      break;
    }
  }

  if (!lead_idx.has_value()) {
    return false;
  }

  const ActiveTurn& lead = *turns_[*lead_idx];
  const TurnStage lead_stage = lead.stage;

  // Pack compatible rows up to `max_batch_tokens_`.
  scratch_turn_indices_.clear();
  scratch_turn_indices_.push_back(*lead_idx);
  std::uint32_t last_idx = *lead_idx;
  std::uint32_t batch_tokens = 1;

  for (std::uint32_t offset = 1; offset < n && batch_tokens < max_batch_tokens_;
       ++offset) {
    const std::uint32_t idx = (*lead_idx + offset) % n;
    const bool in_round = (round_remaining_[idx] != 0);
    if (lead_from_round && !in_round) {
      continue;
    }
    if (!lead_from_round && in_round) {
      continue;
    }
    const ActiveTurn& cand = *turns_[idx];
    if (!cand.active || cand.cancelled || cand.stage != lead_stage) {
      continue;
    }
    if (lead_stage == TurnStage::kReadyForProjectAndSample) {
      if (!cand.uses_retained_logits &&
          !cand.held_output_handoff_placement.has_value()) {
        continue;
      }
      bool conflict = false;
      for (std::uint32_t k = 0; k < cand.held_handoff_count && !conflict; ++k) {
        const BatchScratchLease& hl =
            placements_[cand.held_handoff_placements[k]].lease;
        for (const BatchScratchLease& sl : scratch_leases_) {
          if (ranges_overlap(hl, sl)) {
            conflict = true;
            break;
          }
        }
      }
      if (conflict) {
        continue;
      }
    }
    scratch_turn_indices_.push_back(idx);
    last_idx = idx;
    ++batch_tokens;
  }

  SubmissionRecord& sub = submissions_[sub_slot];
  sub.rows.clear();
  sub.row_turn_indices.clear();
  sub.outcomes.clear();
  sub.row_reserved_handoffs.clear();
  sub.scratch_leases.assign(scratch_leases_.begin(), scratch_leases_.end());
  sub.scratch_lease_indices.assign(scratch_lease_indices_.begin(),
                                   scratch_lease_indices_.end());
  sub.schedule = schedule;
  sub.target = runtime::ExecutionTarget::kMetal;
  sub.phase = (lead_stage == TurnStage::kReadyForDecode)
                  ? runtime::ExecutionPhase::kDecode
                  : runtime::ExecutionPhase::kProjectAndSample;
  sub.lease_owner_tag = chosen_lease_tag;
  sub.total_valid_tokens = 0;
  sub.total_padded_tokens = 0;

  for (const std::uint32_t idx : scratch_turn_indices_) {
    ActiveTurn& t = *turns_[idx];
    if (lead_from_round) {
      round_remaining_[idx] = 0;
    }
    t.stage = TurnStage::kInFlight;
    t.has_in_flight = true;

    BatchRow row{};
    row.turn_id = t.turn_id;
    row.slot_index = t.worker_slot;
    row.start_position = t.processed_position;
    row.sample_next_token = true;
    row.uses_metal_fallback = t.using_metal_fallback;
    row.base_cache = t.base_cache;
    row.private_state.backing_id = t.backing_id;
    row.private_state.storage_generation = t.assigned_storage_generation;
    row.private_state.reserved_tokens = t.reserved_seq_tokens;
    if (t.backing_slot_idx.has_value()) {
      row.private_state.owners = backing_slots_[*t.backing_slot_idx].owners;
    }
    if (t.held_output_handoff_placement.has_value()) {
      row.handoff_lease = placements_[*t.held_output_handoff_placement].lease;
    }
    if (lead_stage == TurnStage::kReadyForDecode) {
      row.phase = BatchRowPhase::kDecodeStep;
      row.input_tokens =
          std::span<const std::uint32_t>(&t.next_decode_token, 1);
      row.valid_tokens = 1;
      row.padded_tokens = 1;
      sub.total_valid_tokens += 1;
      sub.total_padded_tokens += 1;
    } else {
      row.phase = BatchRowPhase::kProjectAndSample;
      row.valid_tokens = 0;
      row.padded_tokens = 0;
      row.uses_retained_logits = t.uses_retained_logits;
      // Expose all live held handoff/transfer/staging leases consumed by
      // projection (deduplicated; owned by `t.handoff_owner_tag` and retired
      // on projection completion).
      for (std::uint32_t k = 0; k < t.held_handoff_count; ++k) {
        const BatchScratchLease& hl =
            placements_[t.held_handoff_placements[k]].lease;
        bool already_listed = false;
        for (const BatchScratchLease& existing : sub.scratch_leases) {
          if (existing.buffer_id == hl.buffer_id) {
            already_listed = true;
            break;
          }
        }
        if (!already_listed) {
          sub.scratch_leases.push_back(hl);
        }
      }
    }
    const std::size_t row_idx = sub.rows.size();
    sub.rows.push_back(row);
    sub.row_turn_indices.push_back(idx);
    sub.row_reserved_handoffs.push_back(ReservedRowHandoffs{});
    BatchRowOutcome outcome{};
    outcome.turn_id = t.turn_id;
    outcome.slot_index = t.worker_slot;
    outcome.processed_position = t.processed_position;
    outcome.intact_checkpoint_position = t.processed_position;
    sub.outcomes.push_back(outcome);
    attach_row_outcome_owners_locked(sub, row_idx, t);
  }

  // Optional mixed Metal prefill + decode batch ONLY when explicitly declared
  // supported by the backend, permitted by the prepared plan, spare tokens
  // remain within `max_batch_tokens_`, and physical prefill + handoff ranges
  // do not alias decode/projection ranges.
  const bool plan_permits_mixed =
      (load_plan_ == nullptr ||
       load_plan_->scratch_layout().prefill_decode_overlap);
  if (lead_stage == TurnStage::kReadyForDecode &&
      capabilities_.supports_mixed_prefill_decode_batch && plan_permits_mixed &&
      sub.total_valid_tokens < max_batch_tokens_ &&
      has_ready_prefill_locked()) {
    const std::uint32_t spare = max_batch_tokens_ - sub.total_valid_tokens;
    for (std::uint32_t offset = 0; offset < n; ++offset) {
      const std::uint32_t idx = (prefill_rr_cursor_ + offset) % n;
      ActiveTurn& pt = *turns_[idx];
      if (!pt.active || pt.cancelled ||
          pt.stage != TurnStage::kReadyForPrefill) {
        continue;
      }
      const runtime::PhaseSchedule* psched = nullptr;
      const runtime::ExecutionTarget ptgt = select_prefill_target(pt, psched);
      if (ptgt != runtime::ExecutionTarget::kMetal) {
        continue;
      }
      const std::uint64_t remaining =
          pt.prompt_tokens.size() - pt.processed_position;
      const std::uint32_t take =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(remaining, spare));
      const bool is_final =
          (pt.processed_position + take == pt.prompt_tokens.size());

      const std::size_t lease_idx_mark = sub.scratch_lease_indices.size();
      const std::size_t lease_view_mark = sub.scratch_leases.size();
      auto rollback_mixed = [&]() noexcept {
        while (sub.scratch_lease_indices.size() > lease_idx_mark) {
          placements_[sub.scratch_lease_indices.back()].owner_tag = 0;
          sub.scratch_lease_indices.pop_back();
        }
        while (sub.scratch_leases.size() > lease_view_mark) {
          sub.scratch_leases.pop_back();
        }
      };

      if (!acquire_phase_leases_locked(
              runtime::ExecutionPhase::kPrefill,
              runtime::ExecutionTarget::kMetal, psched,
              LeaseTagFilter{.owner_tag = chosen_lease_tag,
                             .allowed_a = 0,
                             .allowed_b = 0},
              sub.scratch_lease_indices, sub.scratch_leases,
              /*optional_if_none=*/true)) {
        rollback_mixed();
        continue;
      }

      ReservedRowHandoffs reserved_handoffs{};
      bool missing_required_handoff = false;
      if (!acquire_handoff_leases_locked(
              ptgt, is_final, psched,
              LeaseTagFilter{.owner_tag = chosen_lease_tag,
                             .allowed_a = 0,
                             .allowed_b = 0},
              sub.scratch_lease_indices, sub.scratch_leases, reserved_handoffs,
              missing_required_handoff)) {
        rollback_mixed();
        if (missing_required_handoff) {
          retire_turn_handoff_locked(pt);
          set_turn_error_locked(
              pt, ErrorCode::kUnsupported, Retryability::kPermanent,
              "prepared prefill schedule lacks required final-row handoff "
              "binding");
          pt.worker_cv.notify_one();
        }
        continue;
      }
      std::optional<BatchScratchLease> handoff_lease;
      if (reserved_handoffs.primary_output_placement.has_value()) {
        handoff_lease =
            placements_[*reserved_handoffs.primary_output_placement].lease;
      }

      pt.stage = TurnStage::kInFlight;
      pt.has_in_flight = true;
      BatchRow prow{};
      prow.turn_id = pt.turn_id;
      prow.slot_index = pt.worker_slot;
      prow.phase = BatchRowPhase::kPrefillChunk;
      prow.input_tokens = pt.prompt_tokens.subspan(
          static_cast<std::size_t>(pt.processed_position), take);
      prow.start_position = pt.processed_position;
      prow.valid_tokens = take;
      prow.padded_tokens = take;
      prow.is_final_chunk = is_final;
      prow.sample_next_token = false;
      prow.uses_metal_fallback = pt.using_metal_fallback;
      prow.base_cache = pt.base_cache;
      prow.private_state.backing_id = pt.backing_id;
      prow.private_state.storage_generation = pt.assigned_storage_generation;
      prow.private_state.reserved_tokens = pt.reserved_seq_tokens;
      if (pt.backing_slot_idx.has_value()) {
        prow.private_state.owners = backing_slots_[*pt.backing_slot_idx].owners;
      }
      prow.handoff_lease = handoff_lease;

      const std::size_t prow_idx = sub.rows.size();
      sub.rows.push_back(prow);
      sub.row_turn_indices.push_back(idx);
      sub.row_reserved_handoffs.push_back(reserved_handoffs);
      BatchRowOutcome poutcome{};
      poutcome.turn_id = pt.turn_id;
      poutcome.slot_index = pt.worker_slot;
      poutcome.processed_position = pt.processed_position;
      poutcome.intact_checkpoint_position = pt.processed_position;
      sub.outcomes.push_back(poutcome);
      attach_row_outcome_owners_locked(sub, prow_idx, pt);
      sub.total_valid_tokens += take;
      sub.total_padded_tokens += take;
      prefill_rr_cursor_ = (idx + 1) % n;
      prompt_due_before_next_round_ = false;
      break;
    }
  }

  if (lead_from_round) {
    decode_rr_cursor_ = (last_idx + 1) % n;
  }
  return true;
}

bool HostScheduler::try_build_prefill_locked(std::uint32_t sub_slot) {
  if (!has_ready_prefill_locked()) {
    return false;
  }
  const std::uint32_t n = static_cast<std::uint32_t>(turns_.size());
  for (std::uint32_t offset = 0; offset < n; ++offset) {
    const std::uint32_t idx = (prefill_rr_cursor_ + offset) % n;
    ActiveTurn& pt = *turns_[idx];
    if (!pt.active || pt.cancelled || pt.stage != TurnStage::kReadyForPrefill) {
      continue;
    }
    const runtime::PhaseSchedule* psched = nullptr;
    const runtime::ExecutionTarget ptgt = select_prefill_target(pt, psched);
    if (!overlap_permitted_locked(runtime::ExecutionPhase::kPrefill, ptgt)) {
      continue;
    }

    const std::uint32_t chunk_cap = prefill_chunk_cap(ptgt);
    const std::uint64_t remaining =
        pt.prompt_tokens.size() - pt.processed_position;
    const std::uint32_t valid = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(remaining, chunk_cap));
    const bool is_final =
        (pt.processed_position + valid == pt.prompt_tokens.size());
    const std::uint32_t padded =
        (ptgt == runtime::ExecutionTarget::kAne) ? chunk_cap : valid;
    const bool mask_tail =
        (ptgt == runtime::ExecutionTarget::kAne && valid < padded);

    const std::uint64_t lease_tag = next_lease_tag_++;
    scratch_lease_indices_.clear();
    scratch_leases_.clear();

    // Acquire prefill body workspace leases for the selected target/schedule.
    if (!acquire_phase_leases_locked(
            runtime::ExecutionPhase::kPrefill, ptgt, psched,
            LeaseTagFilter{
                .owner_tag = lease_tag, .allowed_a = lease_tag, .allowed_b = 0},
            scratch_lease_indices_, scratch_leases_,
            /*optional_if_none=*/true)) {
      release_lease_tag_locked(lease_tag);
      continue;
    }

    // Reserve ALL required handoff/transfer/staging destinations BEFORE
    // starting production, strictly disjoint from body workspace and from each
    // other. Never promote an ordinary prefill workspace into a handoff lease
    // or silently submit without required bindings.
    ReservedRowHandoffs reserved_handoffs{};
    bool missing_required_handoff = false;
    if (!acquire_handoff_leases_locked(
            ptgt, is_final, psched,
            LeaseTagFilter{
                .owner_tag = lease_tag, .allowed_a = 0, .allowed_b = 0},
            scratch_lease_indices_, scratch_leases_, reserved_handoffs,
            missing_required_handoff)) {
      release_lease_tag_locked(lease_tag);
      if (missing_required_handoff) {
        retire_turn_handoff_locked(pt);
        set_turn_error_locked(
            pt, ErrorCode::kUnsupported, Retryability::kPermanent,
            "prepared prefill schedule lacks required final-row handoff "
            "binding");
        pt.worker_cv.notify_one();
      }
      continue;
    }
    std::optional<BatchScratchLease> handoff_lease;
    if (reserved_handoffs.primary_output_placement.has_value()) {
      handoff_lease =
          placements_[*reserved_handoffs.primary_output_placement].lease;
    }

    SubmissionRecord& sub = submissions_[sub_slot];
    sub.rows.clear();
    sub.row_turn_indices.clear();
    sub.outcomes.clear();
    sub.row_reserved_handoffs.clear();
    sub.scratch_leases.assign(scratch_leases_.begin(), scratch_leases_.end());
    sub.scratch_lease_indices.assign(scratch_lease_indices_.begin(),
                                     scratch_lease_indices_.end());
    sub.schedule = psched;
    sub.target = ptgt;
    sub.phase = runtime::ExecutionPhase::kPrefill;
    sub.lease_owner_tag = lease_tag;
    sub.total_valid_tokens = valid;
    sub.total_padded_tokens = padded;

    pt.stage = TurnStage::kInFlight;
    pt.has_in_flight = true;

    BatchRow prow{};
    prow.turn_id = pt.turn_id;
    prow.slot_index = pt.worker_slot;
    prow.phase = BatchRowPhase::kPrefillChunk;
    prow.input_tokens = pt.prompt_tokens.subspan(
        static_cast<std::size_t>(pt.processed_position), valid);
    prow.start_position = pt.processed_position;
    prow.valid_tokens = valid;
    prow.padded_tokens = padded;
    prow.mask_padding_tail = mask_tail;
    prow.is_final_chunk = is_final;
    prow.sample_next_token = false;
    prow.uses_metal_fallback = pt.using_metal_fallback;
    prow.base_cache = pt.base_cache;
    prow.private_state.backing_id = pt.backing_id;
    prow.private_state.storage_generation = pt.assigned_storage_generation;
    prow.private_state.reserved_tokens = pt.reserved_seq_tokens;
    if (pt.backing_slot_idx.has_value()) {
      prow.private_state.owners = backing_slots_[*pt.backing_slot_idx].owners;
    }
    prow.handoff_lease = handoff_lease;

    sub.rows.push_back(prow);
    sub.row_turn_indices.push_back(idx);
    sub.row_reserved_handoffs.push_back(reserved_handoffs);
    BatchRowOutcome poutcome{};
    poutcome.turn_id = pt.turn_id;
    poutcome.slot_index = pt.worker_slot;
    poutcome.processed_position = pt.processed_position;
    poutcome.intact_checkpoint_position = pt.processed_position;
    sub.outcomes.push_back(poutcome);
    attach_row_outcome_owners_locked(sub, 0, pt);

    prefill_rr_cursor_ = (idx + 1) % n;
    prompt_due_before_next_round_ = false;
    return true;
  }
  return false;
}

bool HostScheduler::try_build_next_submission_locked(
    std::uint32_t& out_sub_slot) {
  if (in_flight_submissions_ >= max_in_flight_submissions_) {
    return false;
  }
  std::optional<std::uint32_t> free_slot;
  for (std::uint32_t i = 0; i < submissions_.size(); ++i) {
    if (!submissions_[i].in_use) {
      free_slot = i;
      break;
    }
  }
  if (!free_slot.has_value()) {
    return false;
  }
  const std::uint32_t sub_slot = *free_slot;

  bool built = false;
  const bool round_remaining = has_round_remaining_locked();
  const bool prefill_ready = has_ready_prefill_locked();
  if (!round_remaining && prompt_due_before_next_round_ && prefill_ready) {
    built = try_build_prefill_locked(sub_slot);
    if (!built) {
      built = try_build_decode_or_project_locked(sub_slot);
    }
  } else if (round_remaining || has_ready_decode_or_project_locked()) {
    built = try_build_decode_or_project_locked(sub_slot);
    if (!built) {
      built = try_build_prefill_locked(sub_slot);
    }
  } else if (prefill_ready) {
    built = try_build_prefill_locked(sub_slot);
  }

  if (!built) {
    return false;
  }

  SubmissionRecord& sub = submissions_[sub_slot];
  sub.in_use = true;
  sub.submission_id = next_submission_id_++;
  sub.completed_ok = true;
  sub.fallback_eligible = false;
  sub.completion_error_code = ErrorCode::kInvalidArgument;
  sub.completion_retryability = Retryability::kPermanent;
  sub.error_detail_len = 0;
  for (std::size_t r = 0;
       r < sub.rows.size() && r < sub.row_error_buffers.size(); ++r) {
    sub.row_error_buffers[r].len = 0;
  }
  if (prepared_model_ != nullptr) {
    sub.active_use = prepared_model_->acquire_active_use();
  }
  ++in_flight_submissions_;
  out_sub_slot = sub_slot;
  return true;
}

// --- Completion Publication & Retirement -----------------------------------

void HostScheduler::publish_completion_trampoline(
    void* ctx, BatchSubmissionKey key,
    const BatchCompletionStatus& status) noexcept {
  if (ctx != nullptr) {
    static_cast<HostScheduler*>(ctx)->publish_completion(key, status);
  }
}

void HostScheduler::publish_completion(
    BatchSubmissionKey key, const BatchCompletionStatus& status) noexcept {
  {
    const std::scoped_lock lock(mutex_);
    if (key.slot >= submissions_.size()) {
      return;
    }
    SubmissionRecord& sub = submissions_[key.slot];
    if (!sub.in_use || sub.submission_id != key.id) {
      return;
    }
    sub.completed_ok = status.ok;
    sub.fallback_eligible = status.fallback_eligible;
    sub.completion_error_code = status.error_code;
    sub.completion_retryability = status.retryability;
    copy_detail(status.detail, sub.error_detail_buf, sub.error_detail_len);

    // Snapshot every failing row's distinct detail into its own preallocated
    // buffer before `complete()` returns so transient backend strings never
    // dangle or overwrite another row's error.
    for (std::size_t r = 0;
         r < sub.outcomes.size() && r < sub.row_error_buffers.size(); ++r) {
      const BatchRowOutcome& o = sub.outcomes[r];
      if (o.has_error && !o.error_detail.empty()) {
        copy_detail(o.error_detail, sub.row_error_buffers[r].buf,
                    sub.row_error_buffers[r].len);
      } else {
        sub.row_error_buffers[r].len = 0;
      }
    }

    if (comp_count_ < completed_ring_.size()) {
      completed_ring_[comp_tail_] = key.slot;
      comp_tail_ = (comp_tail_ + 1) % completed_ring_.size();
      ++comp_count_;
    }
  }
  coord_cv_.notify_one();
}

void HostScheduler::set_turn_error_locked(ActiveTurn& turn, ErrorCode code,
                                          Retryability retry,
                                          std::string_view detail) noexcept {
  turn.terminal_failed = true;
  turn.error_code = code;
  turn.error_retryability = retry;
  copy_detail(detail, turn.error_detail_buf, turn.error_detail_len);
  turn.stage = TurnStage::kTerminal;
  turn.terminal_pending = true;
}

void HostScheduler::handle_submission_refusal_locked(
    std::uint32_t sub_slot, const Error& err) noexcept {
  SubmissionRecord& sub = submissions_[sub_slot];
  release_lease_tag_locked(sub.lease_owner_tag);
  sub.active_use.release();

  for (std::size_t r = 0; r < sub.row_turn_indices.size(); ++r) {
    ActiveTurn& turn = *turns_[sub.row_turn_indices[r]];
    turn.has_in_flight = false;
    retire_turn_handoff_locked(turn);
    if (turn.cancelled) {
      turn.stage = TurnStage::kTerminal;
      turn.terminal_pending = true;
    } else {
      set_turn_error_locked(turn, err.code, err.retryability,
                            err.detail.view());
    }
    turn.worker_cv.notify_one();
  }

  sub.in_use = false;
  if (in_flight_submissions_ > 0) {
    --in_flight_submissions_;
  }
}

void HostScheduler::drain_completions_locked() noexcept {
  while (comp_count_ > 0) {
    const std::uint32_t sub_slot = completed_ring_[comp_head_];
    comp_head_ = (comp_head_ + 1) % completed_ring_.size();
    --comp_count_;

    SubmissionRecord& sub = submissions_[sub_slot];
    if (!sub.in_use) {
      continue;
    }

    const std::string_view sub_detail(sub.error_detail_buf.data(),
                                      sub.error_detail_len);

    // Process each row by stable turn identity BEFORE releasing submission
    // leases so any surviving final-chunk handoff lease can transfer cleanly
    // to `turn.handoff_owner_tag` without a window where another turn could
    // overwrite it.
    for (std::size_t r = 0; r < sub.rows.size(); ++r) {
      const BatchRow& row = sub.rows[r];
      const BatchRowOutcome& out = sub.outcomes[r];
      ActiveTurn& turn = *turns_[sub.row_turn_indices[r]];
      if (!turn.active || turn.turn_id != row.turn_id) {
        continue;
      }
      turn.has_in_flight = false;

      if (turn.cancelled) {
        retire_turn_handoff_locked(turn);
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
        turn.worker_cv.notify_one();
        continue;
      }

      const bool row_failed = !sub.completed_ok || out.has_error;
      if (row_failed) {
        const ErrorCode err_code =
            out.has_error ? out.error_code : sub.completion_error_code;
        const Retryability err_retry = out.has_error
                                           ? out.error_retryability
                                           : sub.completion_retryability;
        const std::string_view row_detail =
            (r < sub.row_error_buffers.size()) ? sub.row_error_buffers[r].view()
                                               : std::string_view{};
        const std::string_view err_msg =
            !row_detail.empty()
                ? row_detail
                : (!sub_detail.empty() ? sub_detail : "batch execution failed");

        const bool can_fallback =
            (row.phase == BatchRowPhase::kPrefillChunk) &&
            (sub.target == runtime::ExecutionTarget::kAne) &&
            !turn.using_metal_fallback && sub.fallback_eligible &&
            out.state_intact &&
            out.intact_checkpoint_position <= turn.processed_position &&
            load_plan_ != nullptr &&
            load_plan_->fallback_prefill_schedule() != nullptr;
        if (can_fallback) {
          retire_turn_handoff_locked(turn);
          turn.processed_position = out.intact_checkpoint_position;
          turn.using_metal_fallback = true;
          turn.stage = TurnStage::kReadyForPrefill;
          continue;
        }

        retire_turn_handoff_locked(turn);
        set_turn_error_locked(turn, err_code, err_retry, err_msg);
        turn.worker_cv.notify_one();
        continue;
      }

      // Row succeeded: validate and apply backend-confirmed progress (never
      // advancing past valid inputs or pending sampled IDs).
      if (row.phase == BatchRowPhase::kPrefillChunk) {
        const std::uint64_t max_valid_pos =
            row.start_position + row.valid_tokens;
        if (out.processed_position < row.start_position ||
            out.processed_position > max_valid_pos ||
            (row.valid_tokens > 0 &&
             out.processed_position == row.start_position)) {
          retire_turn_handoff_locked(turn);
          set_turn_error_locked(
              turn, ErrorCode::kInconsistent, Retryability::kPermanent,
              "prefill outcome reported invalid processed_position");
          turn.worker_cv.notify_one();
          continue;
        }
        turn.processed_position = out.processed_position;
        if (out.storage_generation != 0) {
          turn.confirmed_storage_generation = out.storage_generation;
        }
        (void)capture_confirmed_owners_locked(turn, out);
        turn.last_has_next_token_logits = false;

        const bool reached_prompt_end =
            (turn.processed_position == turn.prompt_tokens.size());
        if (!row.is_final_chunk || !reached_prompt_end) {
          turn.stage = TurnStage::kReadyForPrefill;
        } else {
          if (!turn.prefill_notified) {
            turn.prefill_notified = true;
            turn.prefill_complete_pending = true;
            turn.prefill_completed_position = turn.processed_position;
            turn.worker_cv.notify_one();
          }
          if (turn.max_output_tokens == 0) {
            retire_turn_handoff_locked(turn);
            turn.stage = TurnStage::kTerminal;
            turn.terminal_pending = true;
            turn.worker_cv.notify_one();
          } else {
            if (r < sub.row_reserved_handoffs.size()) {
              const ReservedRowHandoffs& res = sub.row_reserved_handoffs[r];
              const std::uint64_t h_tag = next_lease_tag_++;
              turn.held_handoff_count = 0;
              turn.held_output_handoff_placement = res.primary_output_placement;
              bool any_retained = false;
              for (std::uint32_t k = 0;
                   k < res.count &&
                   turn.held_handoff_count < kMaxRowHandoffLeases;
                   ++k) {
                if (res.retain_for_projection[k]) {
                  const std::uint32_t p_idx = res.placements[k];
                  placements_[p_idx].owner_tag = h_tag;
                  turn.held_handoff_placements[turn.held_handoff_count++] =
                      p_idx;
                  any_retained = true;
                }
              }
              turn.handoff_owner_tag = any_retained ? h_tag : 0ULL;
            }
            turn.stage = TurnStage::kReadyForProjectAndSample;
          }
        }
      } else if (row.phase == BatchRowPhase::kProjectAndSample) {
        retire_turn_handoff_locked(turn);
        if (!turn.prefill_notified) {
          turn.prefill_notified = true;
          turn.prefill_complete_pending = true;
          turn.prefill_completed_position = turn.processed_position;
        }
        if (!out.produced_token) {
          set_turn_error_locked(turn, ErrorCode::kInconsistent,
                                Retryability::kPermanent,
                                "projection step completed without a token");
          turn.worker_cv.notify_one();
          continue;
        }
        const std::uint64_t expected_pos =
            row.start_position + (out.sampled_token_processed ? 1ULL : 0ULL);
        if (out.processed_position != expected_pos) {
          set_turn_error_locked(
              turn, ErrorCode::kInconsistent, Retryability::kPermanent,
              "projection outcome reported invalid processed_position");
          turn.worker_cv.notify_one();
          continue;
        }
        turn.processed_position = out.processed_position;
        if (out.storage_generation != 0) {
          turn.confirmed_storage_generation = out.storage_generation;
        }
        (void)capture_confirmed_owners_locked(turn, out);
        turn.last_has_next_token_logits = out.has_next_token_logits;
        turn.pending_token_id = out.sampled_token_id;
        turn.pending_token_processed = out.sampled_token_processed;
        turn.token_ready_pending = true;
        turn.stage = TurnStage::kWaitingWorkerAck;
        turn.worker_cv.notify_one();
      } else {  // kDecodeStep
        if (!out.produced_token) {
          set_turn_error_locked(turn, ErrorCode::kInconsistent,
                                Retryability::kPermanent,
                                "decode step completed without a token");
          turn.worker_cv.notify_one();
          continue;
        }
        const std::uint64_t expected_pos =
            row.start_position + 1ULL +
            (out.sampled_token_processed ? 1ULL : 0ULL);
        if (out.processed_position != expected_pos) {
          set_turn_error_locked(
              turn, ErrorCode::kInconsistent, Retryability::kPermanent,
              "decode outcome reported invalid processed_position");
          turn.worker_cv.notify_one();
          continue;
        }
        turn.processed_position = out.processed_position;
        if (out.storage_generation != 0) {
          turn.confirmed_storage_generation = out.storage_generation;
        }
        (void)capture_confirmed_owners_locked(turn, out);
        turn.last_has_next_token_logits = out.has_next_token_logits;
        turn.pending_token_id = out.sampled_token_id;
        turn.pending_token_processed = out.sampled_token_processed;
        turn.token_ready_pending = true;
        turn.stage = TurnStage::kWaitingWorkerAck;
        turn.worker_cv.notify_one();
      }
    }

    // Retire all remaining submission scratch leases and release ActiveUse.
    release_lease_tag_locked(sub.lease_owner_tag);
    sub.active_use.release();
    sub.in_use = false;
    if (in_flight_submissions_ > 0) {
      --in_flight_submissions_;
    }
  }
}

void HostScheduler::coordinator_loop() {
#ifdef METALLM_DIAGNOSTICS
  (void)diag::current_context();
#endif
  {
    const std::scoped_lock lock(mutex_);
    coordinator_started_ = true;
  }
  ready_cv_.notify_one();

  std::unique_lock lock(mutex_);
  for (;;) {
    METALLM_DIAG_PHASE(kSchedule);
    drain_completions_locked();

    if (shutting_down_) {
      if (in_flight_submissions_ == 0) {
        return;
      }
      coord_cv_.wait(
          lock, [&] { return comp_count_ > 0 || in_flight_submissions_ == 0; });
      continue;
    }

    (void)admit_waiting_locked(/*for_turn_executor=*/false, std::nullopt);

    std::uint32_t sub_slot = 0;
    if (try_build_next_submission_locked(sub_slot)) {
      SubmissionRecord& sub = submissions_[sub_slot];
      const std::uint64_t sub_id = sub.submission_id;
      const BatchSubmission view{.submission_id = sub_id,
                                 .submission_slot = sub_slot,
                                 .model = model_,
                                 .prepared_model = prepared_model_,
                                 .schedule = sub.schedule,
                                 .target = sub.target,
                                 .phase = sub.phase,
                                 .total_valid_tokens = sub.total_valid_tokens,
                                 .total_padded_tokens = sub.total_padded_tokens,
                                 .rows = sub.rows,
                                 .scratch_leases = sub.scratch_leases};
      BatchCompletion completion = BatchCompletionFactory::make(
          this, &HostScheduler::publish_completion_trampoline,
          BatchSubmissionKey{.slot = sub_slot, .id = sub_id}, sub.outcomes);

      lock.unlock();
      Result<void> res =
          invoke_submit_batch(*batch_executor_, view, completion);
      lock.lock();

      if (!res) {
        if (static_cast<bool>(completion)) {
          BatchCompletionFactory::disarm(completion);
          handle_submission_refusal_locked(sub_slot, res.error());
        }
      } else if (static_cast<bool>(completion)) {
        lock.unlock();
        completion.complete(BatchCompletionStatus{
            .ok = false,
            .error_code = ErrorCode::kInconsistent,
            .retryability = Retryability::kPermanent,
            .detail = "backend returned ok without accepting BatchCompletion",
            .fallback_eligible = false});
        lock.lock();
      }
      continue;
    }

    coord_cv_.wait(lock);
  }
}

}  // namespace scheduler_internal
}  // namespace metallm::inference
