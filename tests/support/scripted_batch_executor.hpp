#ifndef METALLM_TESTS_SUPPORT_SCRIPTED_BATCH_EXECUTOR_HPP_
#define METALLM_TESTS_SUPPORT_SCRIPTED_BATCH_EXECUTOR_HPP_

// TEST-ONLY controlled asynchronous BatchExecutor.
//
// Observes public BatchSubmission views, delays completions via bounded
// condition-variable gates, returns scripted token IDs / per-owner state
// outcomes, and injects submission refusal or per-row/submission failure on
// demand. Never implements scheduling policy or reference inference.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"

namespace metallm::testing {

struct ObservedBatchRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  inference::BatchRowPhase phase = inference::BatchRowPhase::kDecodeStep;
  std::vector<std::uint32_t> input_tokens;
  std::uint64_t start_position = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  bool mask_padding_tail = false;
  bool is_final_chunk = false;
  bool sample_next_token = false;
  bool uses_retained_logits = false;
  bool uses_metal_fallback = false;
  std::uint64_t base_cache_handle_id = 0;
  std::uint64_t base_cache_backing_id = 0;
  std::uint64_t base_cache_generation = 0;
  std::uint64_t private_backing_id = 0;
  std::uint64_t private_storage_generation = 0;
  std::uint64_t private_reserved_tokens = 0;
  std::vector<inference::BatchStateOwnerBinding> private_owners;
  std::optional<inference::BatchScratchLease> handoff_lease;
};

struct ObservedSubmission {
  std::uint64_t submission_id = 0;
  std::uint32_t submission_slot = 0;
  runtime::ExecutionTarget target = runtime::ExecutionTarget::kMetal;
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kDecode;
  std::uint32_t total_valid_tokens = 0;
  std::uint32_t total_padded_tokens = 0;
  std::vector<ObservedBatchRow> rows;
  std::vector<inference::BatchScratchLease> scratch_leases;
  // Snapshot of other accepted submission IDs still in flight at submit time.
  std::vector<std::uint64_t> concurrent_submission_ids;
  bool refused = false;
};

struct FailureScript {
  ErrorCode error_code = ErrorCode::kIo;
  Retryability retryability = Retryability::kTransient;
  std::string detail = "scripted backend failure";
  bool fallback_eligible = false;
  bool state_intact = true;
  std::optional<std::uint64_t> intact_checkpoint_position;
};

struct RowFailureScript {
  ErrorCode error_code = ErrorCode::kIo;
  Retryability retryability = Retryability::kTransient;
  std::string detail = "scripted row failure";
  bool state_intact = true;
  std::optional<std::uint64_t> intact_checkpoint_position;
};

class ScriptedBatchExecutor final : public inference::BatchExecutor {
 public:
  struct Config {
    inference::BatchCapabilities capabilities{};
    // Default token sequence emitted per turn when no per-turn script matches.
    std::vector<std::uint32_t> default_tokens = {11, 12, 2};
    bool report_next_token_logits_on_decode = false;
    // When true, omits populating `BatchRowOutcome::state_owners` and
    // `storage_generation` to verify the host never invents state claims.
    bool omit_state_confirmation = false;
  };

  ScriptedBatchExecutor() : ScriptedBatchExecutor(Config{}) {}
  explicit ScriptedBatchExecutor(Config config) : config_(std::move(config)) {
    completion_thread_ = std::thread([this] { completion_loop(); });
  }

  ~ScriptedBatchExecutor() override { shutdown(); }

  ScriptedBatchExecutor(const ScriptedBatchExecutor&) = delete;
  ScriptedBatchExecutor& operator=(const ScriptedBatchExecutor&) = delete;

  // RAII guard guaranteeing held gates are released on early ASSERT_* exit.
  class ReleaseGuard {
   public:
    explicit ReleaseGuard(ScriptedBatchExecutor& exec) noexcept : exec_(exec) {}
    ReleaseGuard(const ReleaseGuard&) = delete;
    ReleaseGuard& operator=(const ReleaseGuard&) = delete;
    ~ReleaseGuard() { exec_.release_all_holds(); }

   private:
    ScriptedBatchExecutor& exec_;
  };

  // RAII guard guaranteeing registered callbacks/predicates are cleared before
  // any stack-local objects they capture unwind on early ASSERT_* exit.
  class CallbackGuard {
   public:
    explicit CallbackGuard(ScriptedBatchExecutor& exec) noexcept
        : exec_(exec) {}
    CallbackGuard(const CallbackGuard&) = delete;
    CallbackGuard& operator=(const CallbackGuard&) = delete;
    ~CallbackGuard() { exec_.clear_callbacks(); }

   private:
    ScriptedBatchExecutor& exec_;
  };

  void clear_callbacks() {
    {
      const std::scoped_lock lock(mutex_);
      ++hold_epoch_;
      hold_all_ = false;
      hold_predicate_ = nullptr;
      refusal_predicate_ = nullptr;
      failure_predicate_ = nullptr;
      row_failure_predicate_ = nullptr;
      owner_outcome_hook_ = nullptr;
      completion_hook_ = nullptr;
      for (auto& item : pending_) {
        item.released = true;
      }
    }
    cv_.notify_all();
  }

  void shutdown() {
    {
      const std::scoped_lock lock(mutex_);
      shutting_down_ = true;
      ++hold_epoch_;
      hold_all_ = false;
      hold_predicate_ = nullptr;
      for (auto& item : pending_) {
        item.released = true;
      }
    }
    cv_.notify_all();
    obs_cv_.notify_all();
    if (completion_thread_.joinable()) {
      completion_thread_.join();
    }
  }

  inference::BatchCapabilities capabilities() const override {
    return config_.capabilities;
  }

  void set_turn_tokens(std::uint64_t turn_id,
                       std::vector<std::uint32_t> tokens) {
    const std::scoped_lock lock(mutex_);
    turn_tokens_[turn_id] = std::move(tokens);
  }

  void set_hold_all(bool hold) {
    {
      const std::scoped_lock lock(mutex_);
      hold_all_ = hold;
      if (!hold) {
        ++hold_epoch_;
        for (auto& item : pending_) {
          item.released = true;
        }
      }
    }
    cv_.notify_all();
  }

  void set_hold_predicate(std::function<bool(const ObservedSubmission&)> pred) {
    const std::scoped_lock lock(mutex_);
    ++hold_epoch_;
    hold_predicate_ = std::move(pred);
  }

  void set_refusal_predicate(
      std::function<std::optional<Error>(const ObservedSubmission&)> pred) {
    const std::scoped_lock lock(mutex_);
    refusal_predicate_ = std::move(pred);
  }

  void set_failure_predicate(
      std::function<std::optional<FailureScript>(const ObservedSubmission&)>
          pred) {
    const std::scoped_lock lock(mutex_);
    failure_predicate_ = std::move(pred);
  }

  // Optional per-row failure predicate (called at completion time for each row
  // inside a submission, allowing distinct errors per row while surviving
  // neighbours complete normally).
  void set_row_failure_predicate(
      std::function<std::optional<RowFailureScript>(const ObservedSubmission&,
                                                    std::size_t row_idx)>
          pred) {
    const std::scoped_lock lock(mutex_);
    row_failure_predicate_ = std::move(pred);
  }

  // Optional customizer invoked on each successful row's preallocated
  // `BatchStateOwnerOutcome` span right before `complete()`.
  void set_owner_outcome_hook(
      std::function<void(const ObservedSubmission&, std::size_t row_idx,
                         std::uint64_t confirmed_pos,
                         std::span<inference::BatchStateOwnerOutcome>)>
          hook) {
    const std::scoped_lock lock(mutex_);
    owner_outcome_hook_ = std::move(hook);
  }

  // Optional hook invoked right before `complete()` for each accepted
  // submission (e.g., to check or write test markers in backend-owned buffers).
  void set_completion_hook(
      std::function<void(const ObservedSubmission&)> hook) {
    const std::scoped_lock lock(mutex_);
    completion_hook_ = std::move(hook);
  }

  void release_all_holds() {
    {
      const std::scoped_lock lock(mutex_);
      ++hold_epoch_;
      hold_all_ = false;
      hold_predicate_ = nullptr;
      for (auto& item : pending_) {
        item.released = true;
      }
    }
    cv_.notify_all();
  }

  std::optional<std::uint64_t> release_oldest_held() {
    std::optional<std::uint64_t> released_id;
    {
      const std::scoped_lock lock(mutex_);
      for (auto& item : pending_) {
        if (!item.released) {
          item.released = true;
          released_id = item.observed.submission_id;
          break;
        }
      }
    }
    if (released_id.has_value()) {
      cv_.notify_all();
    }
    return released_id;
  }

  bool release_submission(std::uint64_t submission_id) {
    bool found = false;
    {
      const std::scoped_lock lock(mutex_);
      for (auto& item : pending_) {
        if (item.observed.submission_id == submission_id && !item.released) {
          item.released = true;
          found = true;
          break;
        }
      }
    }
    if (found) {
      cv_.notify_all();
    }
    return found;
  }

  bool wait_for_held_count(
      std::size_t count,
      std::chrono::milliseconds timeout = std::chrono::seconds(5)) const {
    std::unique_lock lock(mutex_);
    return obs_cv_.wait_for(lock, timeout, [&] {
      std::size_t held = 0;
      for (const auto& item : pending_) {
        if (!item.released) {
          ++held;
        }
      }
      return held >= count;
    });
  }

  bool wait_for_in_flight_zero(
      std::chrono::milliseconds timeout = std::chrono::seconds(5)) const {
    std::unique_lock lock(mutex_);
    return obs_cv_.wait_for(lock, timeout, [&] {
      return active_submission_ids_.empty() && unretired_completions_ == 0;
    });
  }

  bool wait_for_observed(
      const std::function<bool(const std::vector<ObservedSubmission>&)>& pred,
      std::chrono::milliseconds timeout = std::chrono::seconds(5)) const {
    std::unique_lock lock(mutex_);
    return obs_cv_.wait_for(lock, timeout, [&] { return pred(observed_); });
  }

  std::vector<ObservedSubmission> observed_submissions() const {
    const std::scoped_lock lock(mutex_);
    return observed_;
  }

  std::size_t max_concurrent_in_flight() const {
    return max_concurrent_.load(std::memory_order_acquire);
  }

  std::size_t current_in_flight() const {
    return current_in_flight_.load(std::memory_order_acquire);
  }

  Result<void> submit_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const override {
    ObservedSubmission obs = snapshot(submission);

    // Copy user predicates under lock and evaluate them outside `mutex_` so
    // arbitrary test callbacks can safely reenter or acquire test locks.
    std::function<std::optional<Error>(const ObservedSubmission&)> refusal_pred;
    std::function<std::optional<FailureScript>(const ObservedSubmission&)>
        failure_pred;
    std::function<bool(const ObservedSubmission&)> hold_pred;
    std::uint64_t epoch_before = 0;
    {
      const std::scoped_lock lock(mutex_);
      obs.concurrent_submission_ids = active_submission_ids_;
      refusal_pred = refusal_predicate_;
      failure_pred = failure_predicate_;
      hold_pred = hold_predicate_;
      epoch_before = hold_epoch_;
    }

    if (refusal_pred) {
      if (auto refusal = refusal_pred(obs); refusal.has_value()) {
        {
          const std::scoped_lock lock(mutex_);
          obs.concurrent_submission_ids = active_submission_ids_;
          obs.refused = true;
          observed_.push_back(obs);
        }
        obs_cv_.notify_all();
        // Leave `completion` strictly unconsumed on refusal; refusals never
        // enter the active set.
        return std::unexpected(*refusal);
      }
    }

    std::optional<FailureScript> failure;
    if (failure_pred) {
      failure = failure_pred(obs);
    }
    const bool pred_hold = hold_pred ? hold_pred(obs) : false;

    // Atomically record acceptance, overlap snapshot, active membership,
    // observation, and pending-queue availability under one lock so any
    // observer woken by `obs_cv_` can immediately release a held submission.
    {
      const std::scoped_lock lock(mutex_);
      obs.concurrent_submission_ids = active_submission_ids_;
      const bool hold =
          !shutting_down_ && (hold_all_ || (pred_hold && hold_predicate_ &&
                                            hold_epoch_ == epoch_before));

      active_submission_ids_.push_back(obs.submission_id);
      ++unretired_completions_;
      const std::size_t now = active_submission_ids_.size();
      current_in_flight_.store(now, std::memory_order_release);
      if (now > max_concurrent_.load(std::memory_order_relaxed)) {
        max_concurrent_.store(now, std::memory_order_release);
      }

      observed_.push_back(obs);
      pending_.push_back(PendingItem{.observed = std::move(obs),
                                     .model = submission.model,
                                     .completion = std::move(completion),
                                     .failure = std::move(failure),
                                     .released = !hold});
    }

    cv_.notify_all();
    obs_cv_.notify_all();
    return {};
  }

 private:
  struct PendingItem {
    ObservedSubmission observed;
    const models::ResolvedModel* model = nullptr;
    inference::BatchCompletion completion;
    std::optional<FailureScript> failure;
    bool released = false;
  };

  void erase_active_locked(std::uint64_t sub_id) const {
    const auto it = std::find(active_submission_ids_.begin(),
                              active_submission_ids_.end(), sub_id);
    if (it != active_submission_ids_.end()) {
      active_submission_ids_.erase(it);
    }
  }

  static ObservedSubmission snapshot(const inference::BatchSubmission& sub) {
    ObservedSubmission obs;
    obs.submission_id = sub.submission_id;
    obs.submission_slot = sub.submission_slot;
    obs.target = sub.target;
    obs.phase = sub.phase;
    obs.total_valid_tokens = sub.total_valid_tokens;
    obs.total_padded_tokens = sub.total_padded_tokens;
    obs.rows.reserve(sub.rows.size());
    for (const inference::BatchRow& r : sub.rows) {
      ObservedBatchRow orow;
      orow.turn_id = r.turn_id;
      orow.slot_index = r.slot_index;
      orow.phase = r.phase;
      orow.input_tokens.assign(r.input_tokens.begin(), r.input_tokens.end());
      orow.start_position = r.start_position;
      orow.valid_tokens = r.valid_tokens;
      orow.padded_tokens = r.padded_tokens;
      orow.mask_padding_tail = r.mask_padding_tail;
      orow.is_final_chunk = r.is_final_chunk;
      orow.sample_next_token = r.sample_next_token;
      orow.uses_retained_logits = r.uses_retained_logits;
      orow.uses_metal_fallback = r.uses_metal_fallback;
      if (r.base_cache != nullptr) {
        orow.base_cache_handle_id = r.base_cache->handle_id;
        orow.base_cache_backing_id = r.base_cache->backing_id;
        orow.base_cache_generation = r.base_cache->storage_generation;
      }
      orow.private_backing_id = r.private_state.backing_id;
      orow.private_storage_generation = r.private_state.storage_generation;
      orow.private_reserved_tokens = r.private_state.reserved_tokens;
      orow.private_owners.assign(r.private_state.owners.begin(),
                                 r.private_state.owners.end());
      orow.handoff_lease = r.handoff_lease;
      obs.rows.push_back(std::move(orow));
    }
    obs.scratch_leases.assign(sub.scratch_leases.begin(),
                              sub.scratch_leases.end());
    return obs;
  }

  std::uint32_t next_token_for_turn(std::uint64_t turn_id) const {
    const std::scoped_lock lock(mutex_);
    std::size_t& cursor = turn_token_cursor_[turn_id];
    const auto it = turn_tokens_.find(turn_id);
    const std::vector<std::uint32_t>& seq =
        (it != turn_tokens_.end() && !it->second.empty())
            ? it->second
            : config_.default_tokens;
    if (seq.empty()) {
      return 2;
    }
    const std::size_t idx = std::min(cursor, seq.size() - 1);
    ++cursor;
    return seq[idx];
  }

  static void fill_default_owner_outcomes(
      const models::ResolvedModel* model, std::uint64_t confirmed_pos,
      std::span<inference::BatchStateOwnerOutcome> dst) {
    if (model == nullptr) {
      return;
    }
    std::size_t owner_idx = 0;
    for (const models::StateSpec& st : model->state) {
      if (st.alias_of_state.has_value()) {
        continue;
      }
      if (owner_idx >= dst.size()) {
        break;
      }
      auto& out = dst[owner_idx++];
      out.state_id = st.id;
      out.processed_position = confirmed_pos;
      out.earliest_retained_position = 0;
      out.checkpoint_count = 0;
      if (const auto* win =
              std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
        if (confirmed_pos > win->window_tokens) {
          out.earliest_retained_position = confirmed_pos - win->window_tokens;
        }
      } else if (std::holds_alternative<models::FixedTensorState>(
                     st.geometry)) {
        if (!out.checkpoint_positions.empty()) {
          out.checkpoint_positions[0] = confirmed_pos;
          out.checkpoint_count = 1;
        }
      }
      out.populated = true;
    }
  }

  void publish_completion(
      std::uint64_t sub_id, inference::BatchCompletion& completion,
      const inference::BatchCompletionStatus& status) const {
    // Retire active interval right at completion publication (after all hooks
    // and outcome writes finish) so any successor submitted after `complete()`
    // wakes the coordinator never observes a false overlap, even if post-
    // completion bookkeeping on this thread is delayed.
    {
      const std::scoped_lock lock(mutex_);
      erase_active_locked(sub_id);
      current_in_flight_.store(active_submission_ids_.size(),
                               std::memory_order_release);
    }
    completion.complete(status);
    {
      const std::scoped_lock lock(mutex_);
      if (unretired_completions_ > 0) {
        --unretired_completions_;
      }
    }
    obs_cv_.notify_all();
  }

  void finish_submission(const ObservedSubmission& obs,
                         const models::ResolvedModel* model,
                         inference::BatchCompletion& completion,
                         const std::optional<FailureScript>& failure) const {
    std::function<std::optional<RowFailureScript>(const ObservedSubmission&,
                                                  std::size_t)>
        row_fail_pred;
    std::function<void(const ObservedSubmission&, std::size_t, std::uint64_t,
                       std::span<inference::BatchStateOwnerOutcome>)>
        owner_hook;
    std::function<void(const ObservedSubmission&)> comp_hook;
    {
      const std::scoped_lock lock(mutex_);
      row_fail_pred = row_failure_predicate_;
      owner_hook = owner_outcome_hook_;
      comp_hook = completion_hook_;
    }

    if (comp_hook) {
      comp_hook(obs);
    }

    auto outcomes = completion.outcomes();
    if (failure.has_value()) {
      for (std::size_t i = 0; i < obs.rows.size() && i < outcomes.size(); ++i) {
        const ObservedBatchRow& r = obs.rows[i];
        outcomes[i].turn_id = r.turn_id;
        outcomes[i].slot_index = r.slot_index;
        outcomes[i].state_intact = failure->state_intact;
        outcomes[i].intact_checkpoint_position =
            failure->intact_checkpoint_position.value_or(r.start_position);
        outcomes[i].has_error = true;
        outcomes[i].error_code = failure->error_code;
        outcomes[i].error_retryability = failure->retryability;
        outcomes[i].error_detail = failure->detail;
      }
      publish_completion(obs.submission_id, completion,
                         inference::BatchCompletionStatus{
                             .ok = false,
                             .error_code = failure->error_code,
                             .retryability = failure->retryability,
                             .detail = failure->detail,
                             .fallback_eligible = failure->fallback_eligible});
      return;
    }

    // Keep temporary per-row error strings alive ONLY through `complete()` to
    // exercise immediate per-row snapshotting in the coordinator.
    std::vector<std::string> transient_row_errors(obs.rows.size());
    for (std::size_t i = 0; i < obs.rows.size() && i < outcomes.size(); ++i) {
      const ObservedBatchRow& r = obs.rows[i];
      outcomes[i].turn_id = r.turn_id;
      outcomes[i].slot_index = r.slot_index;
      if (row_fail_pred) {
        if (auto rf = row_fail_pred(obs, i); rf.has_value()) {
          transient_row_errors[i] = std::move(rf->detail);
          outcomes[i].has_error = true;
          outcomes[i].error_code = rf->error_code;
          outcomes[i].error_retryability = rf->retryability;
          outcomes[i].error_detail = transient_row_errors[i];
          outcomes[i].state_intact = rf->state_intact;
          outcomes[i].intact_checkpoint_position =
              rf->intact_checkpoint_position.value_or(r.start_position);
          continue;
        }
      }

      const std::uint64_t confirmed_pos =
          (r.phase == inference::BatchRowPhase::kPrefillChunk)
              ? (r.start_position + r.valid_tokens)
          : (r.phase == inference::BatchRowPhase::kProjectAndSample)
              ? r.start_position
              : (r.start_position + 1);
      outcomes[i].processed_position = confirmed_pos;
      if (r.phase == inference::BatchRowPhase::kPrefillChunk) {
        outcomes[i].produced_token = false;
        outcomes[i].has_next_token_logits = false;
      } else {  // kProjectAndSample or kDecodeStep
        outcomes[i].produced_token = true;
        outcomes[i].sampled_token_id = next_token_for_turn(r.turn_id);
        outcomes[i].sampled_token_processed = false;
        outcomes[i].has_next_token_logits =
            config_.report_next_token_logits_on_decode;
      }

      if (!config_.omit_state_confirmation) {
        outcomes[i].storage_generation = r.private_storage_generation;
        fill_default_owner_outcomes(model, confirmed_pos,
                                    outcomes[i].state_owners);
        if (owner_hook) {
          owner_hook(obs, i, confirmed_pos, outcomes[i].state_owners);
        }
      }
    }
    publish_completion(obs.submission_id, completion,
                       inference::BatchCompletionStatus{});
  }

  void completion_loop() {
    for (;;) {
      std::optional<PendingItem> item;
      {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] {
          if (shutting_down_) {
            return true;
          }
          for (const auto& p : pending_) {
            if (p.released) {
              return true;
            }
          }
          return false;
        });
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
          if (it->released || shutting_down_) {
            item = std::move(*it);
            pending_.erase(it);
            break;
          }
        }
        if (!item.has_value() && shutting_down_) {
          return;
        }
      }
      if (item.has_value()) {
        finish_submission(item->observed, item->model, item->completion,
                          item->failure);
      }
    }
  }

  Config config_;
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable std::condition_variable obs_cv_;
  bool shutting_down_ = false;
  bool hold_all_ = false;
  std::uint64_t hold_epoch_ = 0;
  std::function<bool(const ObservedSubmission&)> hold_predicate_;
  std::function<std::optional<Error>(const ObservedSubmission&)>
      refusal_predicate_;
  std::function<std::optional<FailureScript>(const ObservedSubmission&)>
      failure_predicate_;
  std::function<std::optional<RowFailureScript>(const ObservedSubmission&,
                                                std::size_t)>
      row_failure_predicate_;
  std::function<void(const ObservedSubmission&, std::size_t, std::uint64_t,
                     std::span<inference::BatchStateOwnerOutcome>)>
      owner_outcome_hook_;
  std::function<void(const ObservedSubmission&)> completion_hook_;
  mutable std::deque<PendingItem> pending_;
  mutable std::vector<std::uint64_t> active_submission_ids_;
  mutable std::size_t unretired_completions_ = 0;
  mutable std::vector<ObservedSubmission> observed_;
  mutable std::map<std::uint64_t, std::vector<std::uint32_t>> turn_tokens_;
  mutable std::map<std::uint64_t, std::size_t> turn_token_cursor_;
  mutable std::atomic<std::size_t> current_in_flight_{0};
  mutable std::atomic<std::size_t> max_concurrent_{0};
  std::thread completion_thread_;
};

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_SCRIPTED_BATCH_EXECUTOR_HPP_
