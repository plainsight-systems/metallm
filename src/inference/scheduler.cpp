#include <algorithm>
#include <array>
#include <cmath>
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
#include "core/errors.hpp"
#include "inference/cache_resource_internal.hpp"
#include "inference/scheduler_internal.hpp"

namespace metallm::inference {

// --- Sampling Policy Resolution --------------------------------------------

Result<void> validate_sampling_policy(const ResolvedSamplingPolicy& policy) {
  if (!std::isfinite(policy.temperature) || policy.temperature < 0.0F) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "sampling temperature must be finite and >= 0");
  }
  if (!std::isfinite(policy.top_p) || !(policy.top_p > 0.0F) ||
      policy.top_p > 1.0F) {
    return internal::fail_static(Stage::kInference, ErrorCode::kInvalidArgument,
                                 "sampling top_p must be finite and in (0, 1]");
  }
  if (policy.temperature == 0.0F &&
      (policy.top_k != 0U || policy.top_p != 1.0F)) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "greedy sampling (temperature == 0) requires top_k == 0 and "
        "top_p == 1.0");
  }
  return {};
}

Result<ResolvedSamplingPolicy> resolve_sampling_policy(
    const SamplingOptions& options,
    const models::GenerationDefaultsSpec& model_defaults,
    std::uint64_t generation_index) {
  if (options.temperature.has_value() &&
      (!std::isfinite(*options.temperature) || *options.temperature < 0.0F)) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "sampling temperature override must be finite and >= 0");
  }
  if (options.top_p.has_value() &&
      (!std::isfinite(*options.top_p) || !(*options.top_p > 0.0F) ||
       *options.top_p > 1.0F)) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "sampling top_p override must be finite and in (0, 1]");
  }
  if (model_defaults.temperature.has_value() &&
      (!std::isfinite(*model_defaults.temperature) ||
       *model_defaults.temperature < 0.0F)) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "model default sampling temperature must be finite and >= 0");
  }
  if (model_defaults.top_p.has_value() &&
      (!std::isfinite(*model_defaults.top_p) ||
       !(*model_defaults.top_p > 0.0F) || *model_defaults.top_p > 1.0F)) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "model default sampling top_p must be finite and in (0, 1]");
  }

  float eff_temp = 0.0F;
  if (options.temperature.has_value()) {
    eff_temp = *options.temperature;
  } else if (!(model_defaults.do_sample.has_value() &&
               !*model_defaults.do_sample) &&
             model_defaults.temperature.has_value()) {
    eff_temp = *model_defaults.temperature;
  }

  ResolvedSamplingPolicy resolved{};
  resolved.temperature = eff_temp;
  resolved.seed = options.seed.value_or(0ULL);
  resolved.generation_index = generation_index;
  if (eff_temp == 0.0F) {
    resolved.top_k = 0U;
    resolved.top_p = 1.0F;
  } else {
    resolved.top_k = options.top_k.has_value()
                         ? *options.top_k
                         : model_defaults.top_k.value_or(0U);
    resolved.top_p = options.top_p.has_value()
                         ? *options.top_p
                         : model_defaults.top_p.value_or(1.0F);
  }
  return resolved;
}

// --- BatchCompletion -------------------------------------------------------

BatchCompletion::BatchCompletion(void* ctx, PublishFn publish,
                                 BatchSubmissionKey key,
                                 std::span<BatchRowOutcome> outcomes,
                                 bool policy_prevalidated) noexcept
    : ctx_(ctx),
      publish_(publish),
      key_(key),
      outcomes_(outcomes),
      policy_prevalidated_(policy_prevalidated) {}

BatchCompletion::BatchCompletion(BatchCompletion&& other) noexcept
    : ctx_(std::exchange(other.ctx_, nullptr)),
      publish_(std::exchange(other.publish_, nullptr)),
      key_(std::exchange(other.key_, BatchSubmissionKey{})),
      outcomes_(std::exchange(other.outcomes_, std::span<BatchRowOutcome>{})),
      policy_prevalidated_(std::exchange(other.policy_prevalidated_, false)) {}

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
    policy_prevalidated_ = std::exchange(other.policy_prevalidated_, false);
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

// Projection scratch may hold logits even when the backend did not persist
// them. Only a confirmed write to this turn's destination survives the row.
std::optional<std::uint32_t> confirmed_prediction(
    const BatchRow& row, const BatchRowOutcome& out) noexcept {
  if (out.state_confirmed && out.has_next_token_logits &&
      out.retained_logits_slot == row.private_state.retained_logits_slot) {
    return out.retained_logits_slot;
  }
  return std::nullopt;
}

bool ranges_overlap(const BatchScratchLease& a,
                    const BatchScratchLease& b) noexcept {
  return scratch_leases_overlap(a, b);
}

bool schedule_references_buffer(const runtime::PhaseSchedule* schedule,
                                std::uint32_t buffer_id) noexcept {
  return schedule_references_scratch_buffer(schedule, buffer_id);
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
  const std::uint64_t placements = std::max<std::size_t>(
      4U + workers + sub_slots * 3ULL + 1ULL, spec.max_scratch_placements);
  const std::uint64_t owners = spec.max_state_owners;
  const std::uint64_t cp_cap =
      std::max<std::size_t>(1U, spec.max_checkpoints_per_owner);
  const std::uint64_t cache_entries =
      std::max<std::size_t>(1U, spec.max_cache_entries);
  const std::uint64_t backing_slots = workers + cache_entries;
  const std::uint64_t logits_slots = spec.max_retained_logits_slots > 0
                                         ? spec.max_retained_logits_slots
                                         : (cache_entries + workers);
  const std::uint64_t kv_block_tokens =
      std::max<std::uint32_t>(1U, spec.kv_block_tokens);
  const std::uint64_t blocks_per_seq = std::max<std::uint64_t>(
      1ULL,
      (spec.max_context_tokens + kv_block_tokens - 1ULL) / kv_block_tokens);
  const std::uint64_t phys_groups =
      std::max<std::uint32_t>(1U, spec.physical_group_count);
  const std::uint64_t gpu_ckpt_slots = spec.max_gpu_checkpoint_slots;
  const std::uint64_t total_pool_blocks = std::max<std::uint64_t>(
      1ULL, backing_slots * blocks_per_seq * phys_groups + gpu_ckpt_slots);

  const std::uint64_t waiting_bytes =
      in_flight_reqs *
      (sizeof(QueuedTurnInput) + sizeof(std::uint64_t) * 2ULL +
       kMaxSavedAdmissionCandidates * sizeof(CacheCandidate) + 16ULL);
  const std::uint64_t active_turn_bytes =
      workers * (sizeof(TurnWorkerEvent) + sizeof(std::condition_variable) +
                 384ULL + kSchedulerErrorDetailCap + 128ULL + sizeof(void*) +
                 owners * 32ULL + owners * cp_cap * sizeof(std::uint64_t) +
                 phys_groups * (sizeof(BatchPhysicalGroupBinding) + 128ULL +
                                blocks_per_seq * sizeof(std::uint32_t) * 2ULL) +
                 (owners + phys_groups + 2ULL) * sizeof(BatchStateCopy));
  const std::uint64_t backing_table_bytes =
      backing_slots * (32ULL + owners * sizeof(BatchStateOwnerBinding)) +
      logits_slots * 24ULL + total_pool_blocks * 24ULL +
      phys_groups * blocks_per_seq * sizeof(std::uint32_t) * 2ULL;
  const std::uint64_t rr_bytes = workers * sizeof(std::uint8_t);
  const std::uint64_t per_submission_bytes =
      workers *
          (sizeof(BatchRow) + sizeof(std::uint32_t) + sizeof(BatchRowOutcome) +
           sizeof(std::array<std::uint32_t, 4>) + sizeof(std::array<bool, 4>) +
           sizeof(std::uint32_t) + sizeof(std::optional<std::uint32_t>) +
           kSchedulerErrorDetailCap + sizeof(std::size_t) +
           owners * sizeof(BatchStateOwnerDelta) +
           owners * cp_cap * sizeof(std::uint64_t) +
           phys_groups * sizeof(BatchPhysicalGroupBinding)) +
      placements * (sizeof(BatchScratchLease) + sizeof(std::uint32_t)) +
      kSchedulerErrorDetailCap + 128ULL;
  const std::uint64_t submissions_bytes = sub_slots * per_submission_bytes;
  const std::uint64_t completion_ring_bytes =
      (sub_slots + 1ULL) * sizeof(std::uint32_t);
  const std::uint64_t lease_table_bytes =
      placements * (sizeof(BatchScratchLease) + sizeof(std::uint64_t) * 2ULL);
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
      kv_block_tokens_(std::max<std::uint32_t>(1U, spec_.kv_block_tokens)),
      max_blocks_per_seq_(std::max<std::size_t>(
          1U, static_cast<std::size_t>(
                  (spec_.max_context_tokens + kv_block_tokens_ - 1ULL) /
                  kv_block_tokens_))),
      capabilities_(batch_executor_ ? batch_executor_->capabilities()
                                    : BatchCapabilities{}),
      max_batch_tokens_(std::max<std::uint32_t>(1U, spec_.max_batch_tokens)),
      max_in_flight_submissions_(std::clamp<std::uint32_t>(
          std::max<std::uint32_t>(1U, capabilities_.max_in_flight_submissions),
          1U, std::max<std::uint32_t>(1U, spec_.max_in_flight_submissions))),
      track_idle_cache_tokens_(config.track_idle_cache_tokens) {
  if (config.state_layout != nullptr) {
    state_layout_ = *config.state_layout;
  } else if (load_plan_ != nullptr &&
             !load_plan_->state_layout().owners.empty()) {
    state_layout_ = load_plan_->state_layout();
  } else if (model_ != nullptr) {
    state_layout_ = runtime::compile_prepared_state_layout(*model_);
  }
  state_id_to_owner_idx_.reserve(state_layout_.owners.size());
  for (const auto& o : state_layout_.owners) {
    state_id_to_owner_idx_.emplace_back(o.primary_state_id, o.owner_index);
  }
  std::sort(state_id_to_owner_idx_.begin(), state_id_to_owner_idx_.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  const std::size_t workers = std::max<std::uint32_t>(1U, spec_.worker_limit);
  const std::size_t max_reqs =
      std::max<std::size_t>(workers, spec_.max_in_flight_requests);

  waiting_.reserve(max_reqs);
  turns_.reserve(workers);
  for (std::size_t i = 0; i < workers; ++i) {
    auto t = std::make_unique<ActiveTurn>();
    t->worker_slot = static_cast<std::uint32_t>(i);
    turns_.push_back(std::move(t));
  }
  round_remaining_.assign(workers, 0);

  // Resolve honest capability & planned retained-logits backing eligibility.
  block_table_eligible_ = capabilities_.supports_block_table_state;
  if (prepared_model_ != nullptr) {
    const auto& p = prepared_model_->retained_logits_pool();
    retained_logits_pool_spec_ =
        runtime::RetainedLogitsPoolSpec{.buffer_index = p.buffer,
                                        .offset = p.offset,
                                        .slot_count = p.slot_count,
                                        .vocab_size = p.vocab_size,
                                        .row_stride_bytes = p.row_stride_bytes,
                                        .total_bytes = p.total_bytes,
                                        .alignment = p.alignment,
                                        .encoding = p.encoding};
    retained_logits_buffer_index_ = p.buffer;
    retained_logits_pool_backed_ = (p.slot_count > 0);
  } else if (load_plan_ != nullptr) {
    retained_logits_pool_spec_ = load_plan_->retained_logits_pool();
    retained_logits_buffer_index_ = retained_logits_pool_spec_.buffer_index;
    retained_logits_pool_backed_ = (retained_logits_pool_spec_.slot_count > 0);
  }
  retained_logits_eligible_ =
      capabilities_.supports_retained_logits &&
      (load_plan_ == nullptr || retained_logits_pool_backed_);

  // Initialize preallocated writable sequence backing slices and derive KV
  // block geometry from the immutable planned/prepared state owner ranges.
  std::uint32_t planned_block_tokens = 0;
  std::size_t planned_full_kv_blocks = 0;
  std::size_t planned_any_kv_blocks = 0;
  struct PlannedBlockGeom {
    std::uint32_t owner_id = 0;
    std::uint32_t block_tokens = 0;
    std::uint64_t block_count = 0;
  };
  auto record_planned_block_geom = [&](PlannedBlockGeom g) noexcept {
    if (g.block_tokens == 0 || g.block_count == 0) {
      return;
    }
    bool is_full_history = false;
    for (const auto& o : state_layout_.owners) {
      if (o.owner_id == g.owner_id &&
          o.restore_rule == runtime::StateRestoreRule::kFullHistory) {
        is_full_history = true;
        break;
      }
    }
    if (planned_block_tokens == 0 || is_full_history) {
      planned_block_tokens = g.block_tokens;
    }
    const auto bc = static_cast<std::size_t>(g.block_count);
    if (is_full_history) {
      planned_full_kv_blocks = (planned_full_kv_blocks == 0)
                                   ? bc
                                   : std::min(planned_full_kv_blocks, bc);
    }
    planned_any_kv_blocks =
        (planned_any_kv_blocks == 0) ? bc : std::min(planned_any_kv_blocks, bc);
  };

  if (prepared_model_ != nullptr &&
      !prepared_model_->state_owner_ranges().empty()) {
    const std::size_t slice_count =
        std::max<std::size_t>(1U, prepared_model_->plan().max_sequences());
    const auto& ranges = prepared_model_->state_owner_ranges();
    state_owner_count_ = ranges.size();
    backing_slots_.resize(slice_count);
    for (const runtime::PreparedStateOwnerRange& r : ranges) {
      record_planned_block_geom({.owner_id = r.owner_id,
                                 .block_tokens = r.block_tokens,
                                 .block_count = r.block_count});
    }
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
            .encoding = r.encoding,
            .block_tokens = r.block_tokens,
            .block_stride_bytes = r.block_stride_bytes,
            .block_count = r.block_count});
      }
    }
  } else if (load_plan_ != nullptr &&
             !load_plan_->state_owner_ranges().empty()) {
    const std::size_t slice_count =
        std::max<std::size_t>(1U, load_plan_->max_sequences());
    const auto& ranges = load_plan_->state_owner_ranges();
    state_owner_count_ = ranges.size();
    backing_slots_.resize(slice_count);
    for (const runtime::StateOwnerRange& r : ranges) {
      record_planned_block_geom({.owner_id = r.owner_id,
                                 .block_tokens = r.block_tokens,
                                 .block_count = r.block_count});
    }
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
            .encoding = r.encoding,
            .block_tokens = r.block_tokens,
            .block_stride_bytes = r.block_stride_bytes,
            .block_count = r.block_count});
      }
    }
  } else {
    const std::size_t slice_count =
        workers + std::max<std::size_t>(1U, spec_.max_cache_entries);
    state_owner_count_ = state_layout_.owners.size();
    backing_slots_.resize(slice_count);
    constexpr std::uint64_t kLogicalSliceBytes = 4096ULL;
    const std::uint64_t logical_blocks =
        static_cast<std::uint64_t>(slice_count) *
        static_cast<std::uint64_t>(max_blocks_per_seq_);
    for (std::size_t s = 0; s < slice_count; ++s) {
      backing_slots_[s].owners.reserve(state_layout_.owners.size());
      for (std::size_t o = 0; o < state_layout_.owners.size(); ++o) {
        const auto& owner = state_layout_.owners[o];
        backing_slots_[s].owners.push_back(BatchStateOwnerBinding{
            .owner_id = owner.owner_id,
            .primary_state_id = owner.primary_state_id,
            .buffer_index = static_cast<std::uint32_t>(o),
            .offset = static_cast<std::uint64_t>(s) * kLogicalSliceBytes,
            .size_bytes = kLogicalSliceBytes,
            .alignment = 256ULL,
            .encoding = Encoding::kF16,
            .block_tokens = kv_block_tokens_,
            .block_stride_bytes = std::max<std::uint64_t>(
                1ULL, kLogicalSliceBytes / max_blocks_per_seq_),
            .block_count = static_cast<std::uint32_t>(logical_blocks)});
      }
    }
  }

  if (planned_block_tokens > 0) {
    kv_block_tokens_ = planned_block_tokens;
    max_blocks_per_seq_ = std::max<std::size_t>(
        1U, static_cast<std::size_t>(
                (spec_.max_context_tokens + kv_block_tokens_ - 1ULL) /
                kv_block_tokens_));
  }

  const std::size_t logits_cap =
      load_plan_ != nullptr
          ? static_cast<std::size_t>(retained_logits_pool_spec_.slot_count)
          : (spec_.max_retained_logits_slots > 0
                 ? spec_.max_retained_logits_slots
                 : (std::max<std::size_t>(1U, spec_.max_cache_entries) +
                    workers));

  const std::size_t total_blocks =
      planned_full_kv_blocks > 0
          ? planned_full_kv_blocks
          : (planned_any_kv_blocks > 0
                 ? planned_any_kv_blocks
                 : std::max<std::size_t>(
                       1U, backing_slots_.size() * max_blocks_per_seq_));
  planned_kv_blocks_ = planned_full_kv_blocks > 0 ? planned_full_kv_blocks
                                                  : planned_any_kv_blocks;

  // Build physical state group table from the immutable plan's cache geometry
  // (or synthesize matching logical groups when unbound).
  physical_groups_.clear();
  primary_paged_group_idx_ = kMaxPhysicalGroups;
  fixed_group_idx_ = kMaxPhysicalGroups;
  if (load_plan_ != nullptr &&
      !load_plan_->cache_geometry().physical_groups.empty()) {
    const auto& src_groups = load_plan_->cache_geometry().physical_groups;
    const std::size_t n_groups =
        std::min(src_groups.size(), kMaxPhysicalGroups);
    physical_groups_.reserve(n_groups);
    for (std::size_t i = 0; i < n_groups; ++i) {
      const runtime::PhysicalStateGroup& g = src_groups[i];
      PhysicalGroupConfig cfg{};
      cfg.group_id = g.group_id;
      cfg.kind = g.kind;
      cfg.access = g.access;
      cfg.page_tokens =
          g.logical_page_tokens > 0 ? g.logical_page_tokens : kv_block_tokens_;
      cfg.window_tokens = g.window_tokens;
      cfg.overlap_tokens = g.overlap_tokens;
      cfg.capacity = static_cast<std::size_t>(g.capacity_count);
      bool all_planes_direct = !g.plane_indices.empty();
      const auto& all_planes = load_plan_->cache_geometry().planes;
      for (const std::uint32_t pi : g.plane_indices) {
        if (pi >= all_planes.size() || !all_planes[pi].direct_ane_compatible) {
          all_planes_direct = false;
          break;
        }
      }
      cfg.direct_ane_compatible =
          all_planes_direct &&
          g.kind != runtime::CachePhysicalGroupKind::kFixedCheckpointSlots;
      cfg.planned_strict_pages =
          (g.kind != runtime::CachePhysicalGroupKind::kFixedCheckpointSlots &&
           g.capacity_count > 0);
      cfg.planned_strict_slots =
          (g.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots &&
           g.capacity_count > 0);
      if (g.kind == runtime::CachePhysicalGroupKind::kFullHistoryPages) {
        const std::size_t by_ctx = static_cast<std::size_t>(
            (spec_.max_context_tokens + cfg.page_tokens - 1ULL) /
            cfg.page_tokens);
        cfg.max_pages_per_turn = std::max<std::size_t>(1U, by_ctx);
        if (primary_paged_group_idx_ >= kMaxPhysicalGroups) {
          primary_paged_group_idx_ = i;
        }
      } else if (g.kind ==
                 runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
        const std::uint64_t overlap = std::min<std::uint64_t>(
            spec_.max_context_tokens,
            std::max<std::uint64_t>(cfg.overlap_tokens, max_batch_tokens_));
        const auto peak = runtime::checked_peak_window_pages(
            spec_.max_context_tokens, cfg.window_tokens, overlap,
            cfg.page_tokens);
        const std::size_t by_ctx = static_cast<std::size_t>(
            (spec_.max_context_tokens + cfg.page_tokens - 1ULL) /
            cfg.page_tokens);
        const std::size_t peak_pages =
            static_cast<std::size_t>(peak.value_or(by_ctx));
        cfg.max_pages_per_turn = std::max<std::size_t>(
            1U, std::min<std::size_t>(by_ctx, peak_pages));
        if (primary_paged_group_idx_ >= kMaxPhysicalGroups) {
          primary_paged_group_idx_ = i;
        }
      } else {
        cfg.max_pages_per_turn =
            std::max<std::size_t>(checkpoints_per_owner_cap_, 2U);
        if (fixed_group_idx_ >= kMaxPhysicalGroups) {
          fixed_group_idx_ = i;
        }
      }
      physical_groups_.push_back(cfg);
    }
    // Keep `kv_block_tokens_` aligned with the primary paged group.
    if (primary_paged_group_idx_ < physical_groups_.size()) {
      kv_block_tokens_ = physical_groups_[primary_paged_group_idx_].page_tokens;
      max_blocks_per_seq_ =
          physical_groups_[primary_paged_group_idx_].max_pages_per_turn;
    }
  } else {
    // Synthesize logical physical groups from `state_layout_` when unbound.
    bool has_full = false;
    bool has_fixed = false;
    std::vector<std::uint64_t> sliding_windows;
    for (const auto& o : state_layout_.owners) {
      if (o.restore_rule == runtime::StateRestoreRule::kFullHistory) {
        has_full = true;
      } else if (o.restore_rule == runtime::StateRestoreRule::kSlidingWindow) {
        if (std::find(sliding_windows.begin(), sliding_windows.end(),
                      o.window_tokens) == sliding_windows.end()) {
          sliding_windows.push_back(o.window_tokens);
        }
      } else if (o.restore_rule ==
                 runtime::StateRestoreRule::kSparseCheckpoint) {
        has_fixed = true;
      }
    }
    std::uint32_t next_gid = 0;
    if (has_full || (sliding_windows.empty() && !has_fixed)) {
      primary_paged_group_idx_ = physical_groups_.size();
      physical_groups_.push_back(PhysicalGroupConfig{
          .group_id = next_gid++,
          .kind = runtime::CachePhysicalGroupKind::kFullHistoryPages,
          .page_tokens = kv_block_tokens_,
          .window_tokens = 0,
          .capacity = total_blocks,
          .max_pages_per_turn = max_blocks_per_seq_,
          .direct_ane_compatible = false,
          .planned_strict_pages = (planned_kv_blocks_ > 0)});
    }
    for (const std::uint64_t win : sliding_windows) {
      if (physical_groups_.size() >= kMaxPhysicalGroups) {
        break;
      }
      if (primary_paged_group_idx_ >= kMaxPhysicalGroups) {
        primary_paged_group_idx_ = physical_groups_.size();
      }
      const auto peak = runtime::checked_peak_window_pages(
          spec_.max_context_tokens, win, 0ULL, kv_block_tokens_);
      const std::size_t per_turn = std::max<std::size_t>(
          1U, static_cast<std::size_t>(peak.value_or(max_blocks_per_seq_)));
      physical_groups_.push_back(PhysicalGroupConfig{
          .group_id = next_gid++,
          .kind = runtime::CachePhysicalGroupKind::kSlidingWindowPages,
          .page_tokens = kv_block_tokens_,
          .window_tokens = win,
          .capacity = std::max(total_blocks, backing_slots_.size() * per_turn),
          .max_pages_per_turn = std::max(per_turn, max_blocks_per_seq_),
          .direct_ane_compatible = false,
          .planned_strict_pages = (planned_kv_blocks_ > 0)});
    }
    if (has_fixed && physical_groups_.size() < kMaxPhysicalGroups) {
      fixed_group_idx_ = physical_groups_.size();
      physical_groups_.push_back(PhysicalGroupConfig{
          .group_id = next_gid++,
          .kind = runtime::CachePhysicalGroupKind::kFixedCheckpointSlots,
          .page_tokens = 1U,
          .window_tokens = 0,
          .capacity = backing_slots_.size() + workers,
          .max_pages_per_turn =
              std::max<std::size_t>(checkpoints_per_owner_cap_, 2U),
          .direct_ane_compatible = false,
          .planned_strict_pages = false});
    }
  }

  std::array<SequenceCachePool::ResourcePoolAccess::GroupPoolGeometry,
             kMaxPhysicalGroups>
      pool_group_geoms{};
  for (std::size_t g = 0; g < physical_groups_.size(); ++g) {
    const PhysicalGroupConfig& gc = physical_groups_[g];
    pool_group_geoms[g] =
        SequenceCachePool::ResourcePoolAccess::GroupPoolGeometry{
            .group_id = gc.group_id,
            .kind = gc.kind,
            .page_tokens = gc.page_tokens,
            .window_tokens = gc.window_tokens,
            .capacity = gc.capacity,
            .direct_ane_compatible = gc.direct_ane_compatible};
  }

  if (cache_pool_ != nullptr) {
    SequenceCachePool::ResourcePoolAccess::configure(
        *cache_pool_,
        SequenceCachePool::ResourcePoolAccess::PoolGeometry{
            .backing_slice_count = backing_slots_.size(),
            .logits_slot_count = logits_cap,
            .total_kv_blocks = total_blocks,
            .groups = std::span<
                const SequenceCachePool::ResourcePoolAccess::GroupPoolGeometry>(
                pool_group_geoms.data(), physical_groups_.size()),
            .strict_physical_logits_bounds = retained_logits_pool_backed_});
  }

  scratch_group_read_.resize(physical_groups_.size());
  scratch_group_write_.resize(physical_groups_.size());
  const std::uint32_t ane_chunk_pad =
      prefill_chunk_cap(runtime::ExecutionTarget::kAne);
  std::size_t max_group_pages = max_blocks_per_seq_;
  auto group_turn_storage_cap = [&](const PhysicalGroupConfig& gc) noexcept {
    if (gc.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
      return std::max<std::size_t>(gc.max_pages_per_turn,
                                   checkpoints_per_owner_cap_);
    }
    const std::uint32_t pt = std::max<std::uint32_t>(1U, gc.page_tokens);
    const std::size_t by_ctx =
        static_cast<std::size_t>((spec_.max_context_tokens + pt - 1ULL) / pt);
    const std::size_t direct_pad =
        gc.direct_ane_compatible
            ? static_cast<std::size_t>(
                  (spec_.max_context_tokens + ane_chunk_pad + pt - 1ULL) / pt)
            : 0U;
    return std::max<std::size_t>(
        {gc.max_pages_per_turn, max_blocks_per_seq_, by_ctx, direct_pad});
  };
  for (std::size_t g = 0; g < physical_groups_.size(); ++g) {
    const std::size_t cap = group_turn_storage_cap(physical_groups_[g]);
    scratch_group_read_[g].assign(cap, 0U);
    scratch_group_write_[g].assign(cap, 0U);
    max_group_pages = std::max(max_group_pages, cap);
  }
  scratch_group_releases_.reserve(physical_groups_.size());
  scratch_retire_read_.assign(max_group_pages, 0U);
  scratch_retire_write_.assign(max_group_pages, 0U);
  scratch_replenish_pages_.assign(max_group_pages, 0U);

  for (auto& t : turns_) {
    t->owner_overrides.resize(state_owner_count_);
    t->owner_override_checkpoints.resize(state_owner_count_ *
                                         checkpoints_per_owner_cap_);
    t->groups.resize(physical_groups_.size());
    t->group_bindings.resize(physical_groups_.size());
    for (std::size_t g = 0; g < physical_groups_.size(); ++g) {
      const PhysicalGroupConfig& gc = physical_groups_[g];
      GroupTurnState& gs = t->groups[g];
      gs.group_id = gc.group_id;
      gs.kind = gc.kind;
      gs.access = gc.access;
      gs.page_tokens = gc.page_tokens;
      gs.window_tokens = gc.window_tokens;
      const std::size_t cap = group_turn_storage_cap(gc);
      gs.read_pages.allocate(cap);
      gs.write_pages.allocate(cap);
      gs.page_table.allocate(cap * 2U);
    }
    t->pending_copies.allocate(physical_groups_.size() +
                               state_layout_.sparse_checkpoint_owner_count +
                               2U);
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
  } else if (capabilities_.supports_decode_lookahead &&
             max_in_flight_submissions_ >= 2U) {
    const std::uint32_t m = max_in_flight_submissions_;
    const std::uint32_t sid_slots = m + 1U;
    placements_.reserve(1U + m * 2U + sid_slots + workers);
    std::uint32_t next_bid = 1U;
    std::uint64_t next_off = 0ULL;
    placements_.push_back(TrackedPlacement{
        .lease = BatchScratchLease{.buffer_id = next_bid++,
                                   .arena_id = 0,
                                   .offset = next_off,
                                   .size_bytes = 4096,
                                   .phase = runtime::ExecutionPhase::kPrefill,
                                   .target = runtime::ExecutionTarget::kMetal,
                                   .role = runtime::ScratchBufferRole::kGeneral,
                                   .slot_index = 0},
        .owner_tag = 0});
    next_off += 4096ULL;
    for (std::uint32_t s = 0; s < m; ++s) {
      placements_.push_back(TrackedPlacement{
          .lease =
              BatchScratchLease{
                  .buffer_id = next_bid++,
                  .arena_id = 0,
                  .offset = next_off,
                  .size_bytes = 4096,
                  .phase = runtime::ExecutionPhase::kDecode,
                  .target = runtime::ExecutionTarget::kMetal,
                  .role = runtime::ScratchBufferRole::kOutputHandoff,
                  .slot_index = s},
          .owner_tag = 0});
      next_off += 4096ULL;
    }
    for (std::uint32_t s = 0; s < m; ++s) {
      placements_.push_back(TrackedPlacement{
          .lease =
              BatchScratchLease{
                  .buffer_id = next_bid++,
                  .arena_id = 0,
                  .offset = next_off,
                  .size_bytes = 4096,
                  .phase = runtime::ExecutionPhase::kProjectAndSample,
                  .target = runtime::ExecutionTarget::kMetal,
                  .role = runtime::ScratchBufferRole::kOutputHandoff,
                  .slot_index = s},
          .owner_tag = 0});
      next_off += 4096ULL;
    }
    for (std::uint32_t s = 0; s < sid_slots; ++s) {
      placements_.push_back(TrackedPlacement{
          .lease =
              BatchScratchLease{
                  .buffer_id = next_bid++,
                  .arena_id = 0,
                  .offset = next_off,
                  .size_bytes = 256,
                  .phase = runtime::ExecutionPhase::kProjectAndSample,
                  .target = runtime::ExecutionTarget::kMetal,
                  .role = runtime::ScratchBufferRole::kPrediction,
                  .slot_index = s},
          .owner_tag = 0});
      next_off += 256ULL;
    }
    for (std::size_t w = 0; w < workers; ++w) {
      placements_.push_back(TrackedPlacement{
          .lease =
              BatchScratchLease{
                  .buffer_id = next_bid++,
                  .arena_id = 0,
                  .offset = next_off,
                  .size_bytes = 1024ULL,
                  .phase = runtime::ExecutionPhase::kHandoff,
                  .target = runtime::ExecutionTarget::kMetal,
                  .role = runtime::ScratchBufferRole::kOutputHandoff,
                  .slot_index = static_cast<std::uint32_t>(w)},
          .owner_tag = 0});
      next_off += 1024ULL;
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

  // Resolve one-step single-row Metal decode lookahead eligibility once from
  // executor capabilities, state layout, and immutable plan.
  {
    bool all_full_history_groups = true;
    for (const PhysicalGroupConfig& gc : physical_groups_) {
      if (gc.kind != runtime::CachePhysicalGroupKind::kFullHistoryPages) {
        all_full_history_groups = false;
        break;
      }
    }
    const runtime::PhaseSchedule* dec_sched =
        load_plan_ != nullptr ? &load_plan_->decode_schedule() : nullptr;
    std::uint32_t pred_slots = 0;
    for (const TrackedPlacement& tp : placements_) {
      if (tp.lease.phase == runtime::ExecutionPhase::kProjectAndSample &&
          tp.lease.target == runtime::ExecutionTarget::kMetal &&
          tp.lease.role == runtime::ScratchBufferRole::kPrediction &&
          schedule_references_buffer(dec_sched, tp.lease.buffer_id)) {
        ++pred_slots;
      }
    }
    const bool plan_ok =
        (load_plan_ == nullptr) ||
        (load_plan_->decode_lookahead().enabled &&
         load_plan_->decode_lookahead().max_lead_steps == 1U &&
         load_plan_->decode_lookahead().page_table_views_per_sequence >= 2U &&
         load_plan_->decode_lookahead().selected_id_slots >= 3U);
    decode_lookahead_plan_eligible_ =
        capabilities_.supports_decode_lookahead &&
        max_in_flight_submissions_ >= 2U &&
        capabilities_.page_table_views_per_sequence >= 2U &&
        state_layout_.all_uniform_full_history && all_full_history_groups &&
        plan_ok && pred_slots >= 3U;
  }

  const std::size_t placement_cap =
      std::max<std::size_t>(placements_.size(), spec_.max_scratch_placements);

  submissions_.resize(max_in_flight_submissions_);
  for (SubmissionRecord& sub : submissions_) {
    sub.rows.reserve(workers);
    sub.row_turn_indices.reserve(workers);
    sub.outcomes.reserve(workers);
    sub.row_error_buffers.resize(workers);
    sub.row_owner_deltas.resize(workers * state_owner_count_);
    sub.row_owner_delta_checkpoints.resize(workers * state_owner_count_ *
                                           checkpoints_per_owner_cap_);
    sub.row_group_bindings.resize(workers * physical_groups_.size());
    // Pre-bind every delta slot's checkpoint buffer ONCE at initialization so
    // per-token submission setup touches zero owner arrays.
    for (std::size_t i = 0; i < sub.row_owner_deltas.size(); ++i) {
      sub.row_owner_deltas[i].checkpoint_positions =
          std::span<std::uint64_t>(sub.row_owner_delta_checkpoints.data() +
                                       i * checkpoints_per_owner_cap_,
                                   checkpoints_per_owner_cap_);
    }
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
      const bool prov_in_flight =
          (turn.provisional.state == ProvisionalState::kInFlight);
      if (!turn.has_in_flight && !prov_in_flight) {
        turn.provisional = ProvisionalDecode{};
        turn.token_ready_pending = false;
        retire_turn_handoff_locked(turn);
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
        turn.worker_cv.notify_one();
        woke_coord = true;
      } else if (!turn.has_in_flight && prov_in_flight) {
        turn.token_ready_pending = false;
        retire_turn_handoff_locked(turn);
        turn.stage = TurnStage::kDrainingProvisional;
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
      (shutting_down_ && !turn.has_in_flight &&
       turn.provisional.state != ProvisionalState::kInFlight &&
       !out_event.token_ready)) {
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
    out_event.final_retained_logits_slot = turn.confirmed_retained_logits_slot;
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
      round_remaining_[worker_idx] = 0;
      if (turn.provisional.state == ProvisionalState::kInFlight) {
        turn.stage = TurnStage::kDrainingProvisional;
      } else {
        turn.provisional = ProvisionalDecode{};
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
        turn.worker_cv.notify_one();
      }
    } else {
      turn.next_decode_token = last_token_id;
      ++turn.generation_index;
      if (turn.provisional.state == ProvisionalState::kInFlight) {
        // Promote the already-queued provisional step to current and charge it
        // to this turn's next decode opportunity.
        round_remaining_[worker_idx] = 0;
        prompt_due_before_next_round_ = true;
        turn.current_submission_id = turn.provisional.submission_id;
        turn.current_start_position = turn.provisional.start_position;
        turn.current_page_table_view = turn.provisional.page_table_view;
        turn.current_selected_id_placement =
            turn.provisional.selected_id_placement;
        turn.current_is_lookahead_eligible_decode =
            decode_lookahead_plan_eligible_ &&
            turn.current_selected_id_placement.has_value() &&
            turn.pending_copies.empty();
        turn.lookahead_refused_for_current = false;
        turn.provisional = ProvisionalDecode{};
        turn.has_in_flight = true;
        turn.stage = TurnStage::kInFlight;
      } else if (turn.provisional.state ==
                 ProvisionalState::kCompletedBuffered) {
        // Promote and retire the buffered completion immediately in order.
        round_remaining_[worker_idx] = 0;
        prompt_due_before_next_round_ = true;
        const ProvisionalDecode pd = turn.provisional;
        turn.provisional = ProvisionalDecode{};
        if (!pd.completed_ok || pd.row_has_error) {
          retire_turn_handoff_locked(turn);
          set_turn_error_locked(turn, pd.error_code, pd.error_retryability,
                                std::string_view(pd.error_detail_buf.data(),
                                                 pd.error_detail_len));
          turn.worker_cv.notify_one();
        } else if (!pd.produced_token) {
          retire_turn_handoff_locked(turn);
          set_turn_error_locked(turn, ErrorCode::kInconsistent,
                                Retryability::kPermanent,
                                "decode step completed without a token");
          turn.worker_cv.notify_one();
        } else {
#ifdef METALLM_DIAGNOSTICS
          if (pd.consumed_tokens != 1U) {
            retire_turn_handoff_locked(turn);
            set_turn_error_locked(
                turn, ErrorCode::kInconsistent, Retryability::kPermanent,
                "decode step must consume exactly one input token");
            turn.worker_cv.notify_one();
            coord_cv_.notify_one();
            return;
          }
#endif
          turn.processed_position = pd.start_position + 1ULL +
                                    (pd.sampled_token_processed ? 1ULL : 0ULL);
          turn.pending_copies.clear();
          if (pd.state_confirmed && !turn.state_poisoned) {
            if (pd.storage_generation != 0) {
              turn.confirmed_storage_generation = pd.storage_generation;
            }
            turn.has_confirmed_owners = true;
          } else {
            turn.state_poisoned = true;
            turn.has_confirmed_owners = false;
            turn.confirmed_storage_generation = 0;
          }
          // Provisional steps do not write retained logits; clear any slot
          // belonging to the prior position.
          turn.confirmed_retained_logits_slot.reset();
          turn.last_has_next_token_logits = false;
          ++turn.delivered_token_count;
          turn.pending_token_id = pd.sampled_token_id;
          turn.pending_token_processed = pd.sampled_token_processed;
          turn.token_ready_pending = true;
          turn.stage = TurnStage::kWaitingWorkerAck;
          turn.worker_cv.notify_one();
        }
      } else {
        turn.stage = TurnStage::kReadyForDecode;
      }
    }
  }
  coord_cv_.notify_one();
}

bool HostScheduler::copy_confirmed_state_owners(
    std::uint32_t worker_idx, std::vector<StateOwnerCheckpoint>& out_owners,
    std::vector<std::vector<std::uint64_t>>& out_checkpoints,
    std::vector<std::uint32_t>* out_retained_blocks,
    std::vector<PhysicalGroupPages>* out_retained_groups,
    std::vector<std::vector<std::uint32_t>>* out_retained_group_storage,
    std::vector<std::vector<PhysicalCheckpointSlot>>*
        out_retained_group_checkpoints) const {
  const std::scoped_lock lock(mutex_);
  const ActiveTurn& turn = *turns_[worker_idx];
  out_owners.clear();

  if (out_retained_blocks != nullptr) {
    out_retained_blocks->clear();
    if (primary_paged_group_idx_ < turn.groups.size()) {
      const GroupTurnState& grp = turn.groups[primary_paged_group_idx_];
      const std::uint32_t pt = std::max<std::uint32_t>(1U, grp.page_tokens);
      const std::size_t total_pages =
          static_cast<std::size_t>((turn.processed_position + pt - 1ULL) / pt);
      const std::size_t active_pages =
          total_pages > grp.first_logical_page
              ? (total_pages - static_cast<std::size_t>(grp.first_logical_page))
              : 0U;
      const std::size_t cap = out_retained_blocks->capacity();
      for (const std::uint32_t b : grp.read_pages) {
        if (out_retained_blocks->size() >= active_pages ||
            out_retained_blocks->size() >= cap) {
          break;
        }
        out_retained_blocks->push_back(b);
      }
      for (const std::uint32_t b : grp.write_pages) {
        if (out_retained_blocks->size() >= active_pages ||
            out_retained_blocks->size() >= cap) {
          break;
        }
        out_retained_blocks->push_back(b);
      }
    }
  }

  if (out_retained_groups != nullptr && out_retained_group_storage != nullptr &&
      out_retained_group_storage->size() >= turn.groups.size() &&
      out_retained_groups->capacity() >= turn.groups.size()) {
    out_retained_groups->clear();
    for (std::size_t g = 0; g < turn.groups.size(); ++g) {
      const GroupTurnState& grp = turn.groups[g];
      auto& dst = (*out_retained_group_storage)[g];
      dst.clear();
      std::span<const PhysicalCheckpointSlot> ckpt_span{};
      if (out_retained_group_checkpoints != nullptr &&
          g < out_retained_group_checkpoints->size()) {
        (*out_retained_group_checkpoints)[g].clear();
      }
      if (grp.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
        auto* dst_cps = (out_retained_group_checkpoints != nullptr &&
                         g < out_retained_group_checkpoints->size())
                            ? &(*out_retained_group_checkpoints)[g]
                            : nullptr;
        auto append_ckpt = [&](std::uint64_t pos, std::uint32_t slot_id) {
          if (pos == 0 || pos > turn.processed_position) {
            return;
          }
          if (dst_cps != nullptr) {
            for (const PhysicalCheckpointSlot& existing : *dst_cps) {
              if (existing.position == pos) {
                return;
              }
            }
            if (dst_cps->size() < dst_cps->capacity()) {
              dst_cps->push_back(
                  PhysicalCheckpointSlot{.position = pos, .slot_id = slot_id});
            }
          }
          if (dst.size() < dst.capacity()) {
            dst.push_back(slot_id);
          }
        };
        if (grp.capture_confirmed && grp.capture_fixed_slot.has_value() &&
            grp.capture_checkpoint_position.has_value()) {
          append_ckpt(*grp.capture_checkpoint_position,
                      *grp.capture_fixed_slot);
        }
        if (grp.write_fixed_slot.has_value()) {
          append_ckpt(turn.processed_position, *grp.write_fixed_slot);
          if (g < physical_groups_.size() &&
              !physical_groups_[g].planned_strict_slots) {
            // Unbound logical executor without a prepared GPU checkpoint pool:
            // preserve backend-confirmed logical checkpoints from owner deltas.
            for (std::size_t o = 0;
                 o < state_owner_count_ && o < state_layout_.owners.size();
                 ++o) {
              if (state_layout_.owners[o].restore_rule !=
                      runtime::StateRestoreRule::kSparseCheckpoint ||
                  !turn.owner_overrides[o].has_checkpoints) {
                continue;
              }
              const std::size_t base = o * checkpoints_per_owner_cap_;
              for (std::uint32_t c = 0;
                   c < turn.owner_overrides[o].checkpoint_count; ++c) {
                append_ckpt(turn.owner_override_checkpoints[base + c],
                            *grp.write_fixed_slot);
              }
              break;
            }
          }
        }
        if (dst_cps != nullptr) {
          ckpt_span = *dst_cps;
        }
        out_retained_groups->push_back(
            PhysicalGroupPages{.physical_group_id = grp.group_id,
                               .base_logical_page = 0,
                               .page_ids = dst,
                               .fixed_checkpoint_slot = grp.write_fixed_slot,
                               .checkpoint_position = turn.processed_position,
                               .checkpoint_slots = ckpt_span});
      } else {
        const std::uint32_t pt = std::max<std::uint32_t>(1U, grp.page_tokens);
        const std::size_t total_pages = static_cast<std::size_t>(
            (turn.processed_position + pt - 1ULL) / pt);
        const std::size_t active_pages =
            total_pages > grp.first_logical_page
                ? (total_pages -
                   static_cast<std::size_t>(grp.first_logical_page))
                : 0U;
        const std::size_t cap = dst.capacity();
        for (const std::uint32_t b : grp.read_pages) {
          if (dst.size() >= active_pages || dst.size() >= cap) {
            break;
          }
          dst.push_back(b);
        }
        for (const std::uint32_t b : grp.write_pages) {
          if (dst.size() >= active_pages || dst.size() >= cap) {
            break;
          }
          dst.push_back(b);
        }
        out_retained_groups->push_back(
            PhysicalGroupPages{.physical_group_id = grp.group_id,
                               .base_logical_page = grp.first_logical_page,
                               .page_ids = dst,
                               .fixed_checkpoint_slot = std::nullopt,
                               .checkpoint_position = 0,
                               .checkpoint_slots = {}});
      }
    }
  }
  if (state_owner_count_ == 0) {
    return true;
  }
  if (!turn.has_confirmed_owners ||
      out_checkpoints.size() < state_owner_count_ ||
      out_owners.capacity() < state_owner_count_) {
    return false;
  }
  for (std::size_t i = 0; i < state_owner_count_; ++i) {
    const std::uint32_t state_id =
        i < state_layout_.owners.size()
            ? state_layout_.owners[i].primary_state_id
            : static_cast<std::uint32_t>(i);
    const auto rule = i < state_layout_.owners.size()
                          ? state_layout_.owners[i].restore_rule
                          : runtime::StateRestoreRule::kFullHistory;
    const std::uint64_t win = i < state_layout_.owners.size()
                                  ? state_layout_.owners[i].window_tokens
                                  : 0ULL;

    const OwnerOverrideState& ov = turn.owner_overrides[i];
    const std::uint64_t pos =
        ov.has_explicit_position
            ? std::min(ov.explicit_position, turn.processed_position)
            : turn.processed_position;
    std::uint64_t earliest = 0;
    if (ov.has_explicit_earliest) {
      earliest = std::min(ov.explicit_earliest, pos);
    } else if (rule == runtime::StateRestoreRule::kSlidingWindow && win > 0 &&
               pos > win) {
      earliest = pos - win;
    }

    auto& dst_cps = out_checkpoints[i];
    dst_cps.clear();
    if (ov.has_checkpoints) {
      const std::size_t cp_n =
          std::min<std::size_t>(ov.checkpoint_count, dst_cps.capacity());
      const std::size_t base = i * checkpoints_per_owner_cap_;
      for (std::size_t c = 0; c < cp_n; ++c) {
        const std::uint64_t cp = turn.owner_override_checkpoints[base + c];
        if (cp <= pos) {
          dst_cps.push_back(cp);
        }
      }
    }
    const bool strict_fixed_pool =
        (fixed_group_idx_ < physical_groups_.size() &&
         physical_groups_[fixed_group_idx_].planned_strict_slots);
    if (rule == runtime::StateRestoreRule::kSparseCheckpoint &&
        fixed_group_idx_ < turn.groups.size() &&
        (strict_fixed_pool || !ov.has_checkpoints)) {
      const GroupTurnState& fg = turn.groups[fixed_group_idx_];
      auto append_sorted_unique = [&](std::uint64_t cp) {
        if (cp == 0 || cp > pos || dst_cps.size() >= dst_cps.capacity()) {
          return;
        }
        if (std::find(dst_cps.begin(), dst_cps.end(), cp) != dst_cps.end()) {
          return;
        }
        dst_cps.push_back(cp);
        if (dst_cps.size() >= 2U && dst_cps[dst_cps.size() - 2U] > cp) {
          std::sort(dst_cps.begin(), dst_cps.end());
        }
      };
      if (fg.capture_confirmed && fg.capture_checkpoint_position.has_value()) {
        append_sorted_unique(*fg.capture_checkpoint_position);
      }
      if (fg.write_fixed_slot.has_value()) {
        append_sorted_unique(pos);
      }
    }
    out_owners.push_back(
        StateOwnerCheckpoint{.state_id = state_id,
                             .processed_position = pos,
                             .checkpoint_positions = dst_cps,
                             .earliest_retained_position = earliest});
  }
  return true;
}

void HostScheduler::release_turn(std::uint32_t worker_idx,
                                 bool /*committed_to_cache*/,
                                 bool /*committed_retained_logits*/) noexcept {
  {
    const std::scoped_lock lock(mutex_);
    ActiveTurn& turn = *turns_[worker_idx];
    if (turn.active) {
      retire_turn_handoff_locked(turn);
      if (cache_pool_ != nullptr) {
        std::array<SequenceCachePool::ResourcePoolAccess::GroupRelease, 16>
            releases{};
        std::size_t rel_n = 0;
        for (const GroupTurnState& grp : turn.groups) {
          if (rel_n >= releases.size()) {
            break;
          }
          releases[rel_n++] =
              SequenceCachePool::ResourcePoolAccess::GroupRelease{
                  .group_id = grp.group_id,
                  .read_pages = grp.read_pages.view(),
                  .write_pages = grp.write_pages.view(),
                  .cow_source_page = grp.cow_source_page,
                  .write_fixed_slot = grp.write_fixed_slot,
                  .read_fixed_slot = grp.read_fixed_slot,
                  .capture_fixed_slot = grp.capture_fixed_slot};
        }
        SequenceCachePool::ResourcePoolAccess::release_turn_resources(
            *cache_pool_,
            SequenceCachePool::ResourcePoolAccess::TurnResourceRelease{
                .backing_slice_idx = turn.backing_slot_idx,
                .backing_id = turn.backing_id,
                .groups = std::span(releases.data(), rel_n),
                .private_logits_slot = turn.private_retained_logits_slot,
                .base_logits_slot = turn.base_retained_logits_slot});
      }
      for (GroupTurnState& grp : turn.groups) {
        grp.first_logical_page = 0;
        grp.page_table_version = 0;
        grp.read_pages.clear();
        grp.write_pages.clear();
        grp.page_table.clear();
        grp.cow_source_page.reset();
        grp.exclusive_tail_in_place = false;
        grp.direct_ane_contiguous = false;
        grp.direct_ane_start_page = 0;
        grp.direct_ane_page_count = 0;
        grp.direct_ane_padded_tokens = 0;
        grp.read_fixed_slot.reset();
        grp.write_fixed_slot.reset();
        grp.capture_fixed_slot.reset();
        grp.capture_checkpoint_position.reset();
        grp.capture_confirmed = false;
      }
      turn.pending_copies.clear();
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
      turn.known_branch_point.reset();
      turn.sampling_policy = ResolvedSamplingPolicy{};
      turn.generation_index = 0;
      turn.prefill_route = PrefillHandoffRoute::kMetal;
      turn.backing_slot_idx.reset();
      turn.private_retained_logits_slot.reset();
      turn.confirmed_retained_logits_slot.reset();
      turn.base_retained_logits_slot.reset();
      turn.backing_id = 0;
      turn.assigned_storage_generation = 0;
      turn.confirmed_storage_generation = 0;
      turn.has_confirmed_owners = false;
      turn.state_poisoned = false;
      turn.any_owner_override = false;
      turn.has_in_flight = false;
      turn.cancelled = false;
      turn.delivered_token_count = 0;
      turn.output_ring_used = nullptr;
      turn.output_ring_capacity = 0;
      turn.current_submission_id = 0;
      turn.current_start_position = 0;
      turn.current_page_table_view = 0;
      turn.current_selected_id_placement.reset();
      turn.current_is_lookahead_eligible_decode = false;
      turn.lookahead_refused_for_current = false;
      turn.provisional = ProvisionalDecode{};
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

// --- Sequence Backing Pool, Block Table & Admission ------------------------

std::optional<BatchRetainedLogitsBinding> HostScheduler::make_logits_binding(
    std::optional<std::uint32_t> slot_id) const noexcept {
  if (!retained_logits_pool_backed_ || !slot_id.has_value() ||
      *slot_id >= retained_logits_pool_spec_.slot_count) {
    return std::nullopt;
  }
  return BatchRetainedLogitsBinding{
      .slot_id = *slot_id,
      .buffer_index = retained_logits_buffer_index_,
      .offset = retained_logits_pool_spec_.offset +
                static_cast<std::uint64_t>(*slot_id) *
                    retained_logits_pool_spec_.row_stride_bytes,
      .size_bytes = retained_logits_pool_spec_.row_stride_bytes,
      .alignment = retained_logits_pool_spec_.alignment,
      .encoding = retained_logits_pool_spec_.encoding};
}

void HostScheduler::release_prepared_admission_locked(
    AdmissionPrepared& prep) noexcept {
  if (!prep.resources_acquired || cache_pool_ == nullptr) {
    prep.resources_acquired = false;
    return;
  }
  std::array<SequenceCachePool::ResourcePoolAccess::GroupRelease, 16>
      releases{};
  std::size_t rel_n = 0;
  for (std::size_t g = 0; g < prep.group_count; ++g) {
    const PreparedGroupState& pg = prep.groups[g];
    if (!pg.acquired || rel_n >= releases.size()) {
      continue;
    }
    releases[rel_n++] = SequenceCachePool::ResourcePoolAccess::GroupRelease{
        .group_id = pg.group_id,
        .read_pages = std::span<const std::uint32_t>(
            scratch_group_read_[g].data(), pg.read_count),
        .write_pages = std::span<const std::uint32_t>(
            scratch_group_write_[g].data(), pg.write_count),
        .cow_source_page = pg.cow_source_page,
        .write_fixed_slot = pg.write_fixed_slot,
        .read_fixed_slot = pg.read_fixed_slot,
        .capture_fixed_slot = std::nullopt};
  }
  SequenceCachePool::ResourcePoolAccess::release_turn_resources(
      *cache_pool_, SequenceCachePool::ResourcePoolAccess::TurnResourceRelease{
                        .backing_slice_idx = prep.backing_slot_idx,
                        .backing_id = prep.backing_id,
                        .groups = std::span(releases.data(), rel_n),
                        .private_logits_slot = prep.private_logits_slot,
                        .base_logits_slot = prep.base_logits_slot});
  prep.backing_slot_idx.reset();
  prep.backing_id = 0;
  prep.group_count = 0;
  prep.private_logits_slot.reset();
  prep.base_logits_slot.reset();
  prep.prefill_route = PrefillHandoffRoute::kMetal;
  prep.force_metal_fallback = false;
  prep.resources_acquired = false;
}

std::uint32_t HostScheduler::count_active_gpu_decode_turns_locked()
    const noexcept {
  std::uint32_t count = 0;
  for (const auto& t : turns_) {
    if (t->active && !t->cancelled && t->stage != TurnStage::kTerminal &&
        (t->prefill_notified || t->uses_retained_logits)) {
      ++count;
    }
  }
  return count;
}

std::uint32_t HostScheduler::count_active_ane_prefill_turns_locked()
    const noexcept {
  std::uint32_t count = 0;
  for (const auto& t : turns_) {
    if (t->active && !t->cancelled && t->stage != TurnStage::kTerminal &&
        !t->prefill_notified &&
        (t->prefill_route == PrefillHandoffRoute::kAneDirect ||
         t->prefill_route == PrefillHandoffRoute::kAneStaged)) {
      ++count;
    }
  }
  return count;
}

void HostScheduler::rebuild_group_binding_locked(ActiveTurn& turn,
                                                 std::size_t g) noexcept {
  GroupTurnState& gs = turn.groups[g];
  gs.page_table.clear();
  for (const std::uint32_t p : gs.read_pages) {
    gs.page_table.push_back(p);
  }
  for (const std::uint32_t p : gs.write_pages) {
    gs.page_table.push_back(p);
  }
  ++gs.page_table_version;
  const std::uint64_t earliest =
      (gs.kind == runtime::CachePhysicalGroupKind::kSlidingWindowPages &&
       gs.window_tokens > 0 && turn.processed_position > gs.window_tokens)
          ? (turn.processed_position - gs.window_tokens)
          : 0ULL;
  turn.group_bindings[g] = BatchPhysicalGroupBinding{
      .physical_group_id = gs.group_id,
      .kind = gs.kind,
      .access = gs.access,
      .logical_page_tokens = gs.page_tokens,
      .window_tokens = gs.window_tokens,
      .earliest_retained_token = earliest,
      .page_table_base_logical_page = gs.first_logical_page,
      .page_table_version = gs.page_table_version,
      .read_prefix_pages = gs.read_pages.view(),
      .write_pages = gs.write_pages.view(),
      .page_table = gs.page_table.view(),
      .exclusive_tail_in_place = gs.exclusive_tail_in_place,
      .uses_direct_ane_run = gs.direct_ane_contiguous,
      .direct_run_start_page = gs.direct_ane_start_page,
      .direct_run_page_count = gs.direct_ane_page_count,
      .direct_run_padded_tokens = gs.direct_ane_padded_tokens,
      .source_checkpoint_slot = gs.read_fixed_slot,
      .private_working_slot = gs.write_fixed_slot};
}

void HostScheduler::refresh_turn_group_bindings_locked(
    ActiveTurn& turn) noexcept {
  for (std::size_t g = 0; g < turn.groups.size(); ++g) {
    rebuild_group_binding_locked(turn, g);
  }
}

std::span<const BatchPhysicalGroupBinding>
HostScheduler::bind_row_physical_groups_locked(SubmissionRecord& sub,
                                               const ActiveTurn& turn,
                                               RowBindingQuery query) noexcept {
  const std::size_t g_count = turn.group_bindings.size();
  if (g_count == 0) {
    return {};
  }
  const std::size_t base = query.row_idx * g_count;
  if (base + g_count > sub.row_group_bindings.size()) {
    return turn.group_bindings;
  }
  for (std::size_t g = 0; g < g_count; ++g) {
    BatchPhysicalGroupBinding b = turn.group_bindings[g];
    const GroupTurnState& gs = turn.groups[g];
    if (query.phase == BatchRowPhase::kPrefillChunk &&
        turn.prefill_route == PrefillHandoffRoute::kAneDirect &&
        gs.direct_ane_contiguous && query.padded_tokens > 0 &&
        gs.kind != runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
      const std::uint32_t pt = std::max<std::uint32_t>(1U, gs.page_tokens);
      const std::uint64_t start_lp = query.start_position / pt;
      const std::uint32_t chunk_pages = (query.padded_tokens + pt - 1U) / pt;
      bool valid_chunk_run = (query.start_position % pt == 0) &&
                             (start_lp >= gs.first_logical_page);
      std::uint32_t run_start = 0;
      std::size_t write_offset = 0;
      if (valid_chunk_run) {
        const std::size_t pt_idx =
            static_cast<std::size_t>(start_lp - gs.first_logical_page);
        const std::size_t read_n = gs.read_pages.size();
        const auto pt_view = gs.page_table.view();
        const auto w_view = gs.write_pages.view();
        if (pt_idx >= read_n && pt_idx + chunk_pages <= pt_view.size() &&
            (pt_idx - read_n) + chunk_pages <= w_view.size() &&
            chunk_pages > 0) {
          write_offset = pt_idx - read_n;
          run_start = pt_view[pt_idx];
          if (w_view[write_offset] != run_start) {
            valid_chunk_run = false;
          }
          for (std::uint32_t k = 1; valid_chunk_run && k < chunk_pages; ++k) {
            if (pt_view[pt_idx + k] != run_start + k ||
                w_view[write_offset + k] != run_start + k) {
              valid_chunk_run = false;
              break;
            }
          }
        } else {
          valid_chunk_run = false;
        }
      }
      if (valid_chunk_run) {
        b.uses_direct_ane_run = true;
        b.direct_run_start_page = run_start;
        b.direct_run_page_count = chunk_pages;
        b.direct_run_padded_tokens = query.padded_tokens;
        b.write_pages = gs.write_pages.view().subspan(write_offset);
      } else {
        b.uses_direct_ane_run = false;
        b.direct_run_start_page = 0;
        b.direct_run_page_count = 0;
        b.direct_run_padded_tokens = 0;
      }
    } else {
      b.uses_direct_ane_run = false;
      b.direct_run_start_page = 0;
      b.direct_run_page_count = 0;
      b.direct_run_padded_tokens = 0;
    }
    sub.row_group_bindings[base + g] = b;
  }
  return std::span<const BatchPhysicalGroupBinding>(
      sub.row_group_bindings.data() + base, g_count);
}

void HostScheduler::retire_passed_sliding_pages_locked(
    ActiveTurn& turn) noexcept {
  if (cache_pool_ == nullptr || turn.processed_position == 0) {
    return;
  }
  for (std::size_t g = 0; g < turn.groups.size(); ++g) {
    GroupTurnState& grp = turn.groups[g];
    if (grp.kind != runtime::CachePhysicalGroupKind::kSlidingWindowPages ||
        grp.window_tokens == 0) {
      continue;
    }
    const std::uint32_t pt = std::max<std::uint32_t>(1U, grp.page_tokens);
    const std::uint64_t win_start =
        turn.processed_position > grp.window_tokens
            ? (turn.processed_position - grp.window_tokens)
            : 0ULL;
    // Always keep `earliest_retained_token` current in O(1) without touching
    // the page table or bumping `page_table_version` when no page retires.
    turn.group_bindings[g].earliest_retained_token = win_start;
    const std::uint64_t new_first_page = win_start / pt;
    if (new_first_page <= grp.first_logical_page) {
      continue;
    }
    std::size_t retire_n =
        static_cast<std::size_t>(new_first_page - grp.first_logical_page);
    std::size_t rr_n = 0;
    std::size_t rw_n = 0;

    const std::size_t from_read = std::min(
        {retire_n, grp.read_pages.size(), scratch_retire_read_.size()});
    for (std::size_t i = 0; i < from_read; ++i) {
      scratch_retire_read_[rr_n++] = grp.read_pages.view()[i];
    }
    grp.read_pages.erase_front(from_read);
    retire_n -= from_read;

    const std::size_t from_write = std::min(
        {retire_n, grp.write_pages.size(), scratch_retire_write_.size()});
    for (std::size_t i = 0; i < from_write; ++i) {
      scratch_retire_write_[rw_n++] = grp.write_pages.view()[i];
    }
    grp.write_pages.erase_front(from_write);
    const std::size_t retired_total = from_read + from_write;
    if (retired_total == 0) {
      continue;
    }
    grp.first_logical_page += retired_total;
    grp.page_table.erase_front(retired_total);
    ++grp.page_table_version;

    SequenceCachePool::ResourcePoolAccess::retire_turn_pages(
        *cache_pool_, grp.group_id,
        std::span<const std::uint32_t>(scratch_retire_read_.data(), rr_n),
        std::span<const std::uint32_t>(scratch_retire_write_.data(), rw_n));

    BatchPhysicalGroupBinding& b = turn.group_bindings[g];
    b.page_table_base_logical_page = grp.first_logical_page;
    b.page_table_version = grp.page_table_version;
    b.read_prefix_pages = grp.read_pages.view();
    b.write_pages = grp.write_pages.view();
    b.page_table = grp.page_table.view();
  }
}

std::uint32_t HostScheduler::fit_sliding_group_chunk_locked(
    ActiveTurn& turn, SlidingChunkQuery query) noexcept {
  if (cache_pool_ == nullptr || query.desired_valid == 0) {
    return query.desired_valid;
  }
  std::uint32_t allowed_valid = query.desired_valid;
  for (std::size_t g = 0; g < turn.groups.size(); ++g) {
    GroupTurnState& grp = turn.groups[g];
    if (grp.kind != runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
      continue;
    }
    const std::uint32_t pt = std::max<std::uint32_t>(1U, grp.page_tokens);
    const std::uint64_t target_end_pos = query.start_position + allowed_valid;
    const std::uint64_t needed_end_page = (target_end_pos + pt - 1ULL) / pt;
    const std::uint64_t have_end_page =
        grp.first_logical_page + grp.read_pages.size() + grp.write_pages.size();
    if (needed_end_page > have_end_page) {
      const std::size_t extra_wanted =
          static_cast<std::size_t>(needed_end_page - have_end_page);
      const std::size_t write_room =
          grp.write_pages.capacity() > grp.write_pages.size()
              ? (grp.write_pages.capacity() - grp.write_pages.size())
              : 0U;
      const std::size_t pt_room =
          grp.page_table.capacity() > grp.page_table.size()
              ? (grp.page_table.capacity() - grp.page_table.size())
              : 0U;
      const std::size_t max_add = std::min(
          {extra_wanted, write_room, pt_room, scratch_replenish_pages_.size()});
      if (max_add > 0) {
        const std::size_t got =
            SequenceCachePool::ResourcePoolAccess::acquire_up_to_write_pages(
                *cache_pool_, grp.group_id, max_add, scratch_replenish_pages_);
        if (got > 0) {
          for (std::size_t k = 0; k < got; ++k) {
            const std::uint32_t p = scratch_replenish_pages_[k];
            grp.write_pages.push_back(p);
            grp.page_table.push_back(p);
          }
          ++grp.page_table_version;
          BatchPhysicalGroupBinding& b = turn.group_bindings[g];
          b.page_table_version = grp.page_table_version;
          b.write_pages = grp.write_pages.view();
          b.page_table = grp.page_table.view();
        }
      }
    }
    const std::uint64_t avail_end_page =
        grp.first_logical_page + grp.read_pages.size() + grp.write_pages.size();
    const std::uint64_t avail_end_token = avail_end_page * pt;
    if (avail_end_token <= query.start_position) {
      return 0;
    }
    const std::uint64_t group_cap_valid =
        avail_end_token - query.start_position;
    if (group_cap_valid < allowed_valid) {
      allowed_valid = static_cast<std::uint32_t>(group_cap_valid);
    }
  }
  return allowed_valid;
}

bool HostScheduler::try_prepare_admission_locked(
    WaitingEntry& entry, AdmissionPrepared& out_prepared) noexcept {
  out_prepared = AdmissionPrepared{};
  const QueuedTurnInput& in = entry.input;
  const std::span<const std::uint32_t> prompt_tokens = in.prompt_tokens;
  const std::uint64_t cold_needed =
      static_cast<std::uint64_t>(prompt_tokens.size()) +
      static_cast<std::uint64_t>(in.max_output_tokens);

  std::uint64_t best_feasible_needed = cold_needed;
  bool found_feasible_needed = false;

  const auto make_plan_from_candidate =
      [prompt_len = prompt_tokens.size()](
          const CacheCandidate& cand) noexcept -> ResumePlan {
    ResumePlan plan{};
    plan.common_prefix_tokens = cand.common_prefix_tokens;
    plan.resume_position = cand.resume_position;
    plan.replay_tokens = prompt_len - cand.resume_position;
    plan.full_recompute = (cand.resume_position == 0);
    plan.shared_prefix_hit =
        (cand.resume_position > 0 && cand.shared_prefix_hit);
    plan.uses_retained_logits =
        (cand.resume_position > 0 && cand.uses_retained_logits &&
         cand.retained_logits_slot.has_value());
    if (plan.uses_retained_logits) {
      plan.retained_logits_slot = cand.retained_logits_slot;
    }
    plan.source_handle_id = cand.resume_position > 0 ? cand.handle_id : 0ULL;
    return plan;
  };

  struct RouteIntent {
    bool want_ane = false;
    bool allow_direct = false;
    bool allow_staged = false;
    bool fallback_to_metal = false;
    std::uint32_t direct_tokens = 0;
  };

  const auto compute_route_intent =
      [&](std::uint64_t resume_pos) noexcept -> RouteIntent {
    RouteIntent intent{};
    if (load_plan_ == nullptr || prompt_tokens.empty()) {
      return intent;
    }
    const auto policy = load_plan_->settings().ane_prefill;
    if (policy == runtime::AnePrefillPolicy::kDisabled) {
      return intent;
    }
    const auto& geom = load_plan_->cache_geometry();
    const auto& ane_cap = load_plan_->ane_capability();
    const std::uint32_t chunk_cap =
        prefill_chunk_cap(runtime::ExecutionTarget::kAne);
    const std::uint32_t max_ane_conc = std::min<std::uint32_t>(
        ane_cap.has_value()
            ? std::max<std::uint32_t>(1U, ane_cap->max_concurrent_predictions)
            : 1U,
        std::max<std::uint32_t>(1U,
                                load_plan_->scratch_layout().prediction_slots));

    if (policy == runtime::AnePrefillPolicy::kAuto) {
      // Auto retains existing GPU prefixes on Metal and only selects ANE for
      // fresh prompts when another turn is actively in GPU decode, prompt
      // length sits in the measured overlap range, and ANE is not saturated.
      if (resume_pos > 0) {
        return intent;
      }
      const auto& pl = load_plan_->prefill_preview();
      if (pl.selected_fresh_target != runtime::ExecutionTarget::kAne) {
        return intent;
      }
      if (count_active_gpu_decode_turns_locked() == 0) {
        intent.fallback_to_metal = true;
        return intent;
      }
      if (pl.measured_evidence.has_value()) {
        if (pl.measured_evidence->min_overlap_prompt_tokens > 0 &&
            prompt_tokens.size() <
                pl.measured_evidence->min_overlap_prompt_tokens) {
          intent.fallback_to_metal = true;
          return intent;
        }
        if (pl.measured_evidence->max_overlap_prompt_tokens > 0 &&
            prompt_tokens.size() >
                pl.measured_evidence->max_overlap_prompt_tokens) {
          intent.fallback_to_metal = true;
          return intent;
        }
      }
      if (count_active_ane_prefill_turns_locked() >= max_ane_conc) {
        intent.fallback_to_metal = true;
        return intent;
      }
      const bool bp_breaks_direct =
          in.known_branch_point.has_value() &&
          *in.known_branch_point < prompt_tokens.size() &&
          (*in.known_branch_point % chunk_cap) != 0;
      const std::uint64_t num_chunks =
          (prompt_tokens.size() + chunk_cap - 1U) / chunk_cap;
      intent.want_ane = true;
      intent.allow_direct = geom.supports_direct_ane_kv && !bp_breaks_direct;
      intent.allow_staged =
          geom.supports_staged_ane_kv ||
          (ane_cap.has_value() && ane_cap->supports_staged_transfer);
      intent.fallback_to_metal = true;
      intent.direct_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          num_chunks * chunk_cap, std::numeric_limits<std::uint32_t>::max()));
      return intent;
    }

    // kEnabled: honor the plan's ANE schedule selection.
    const runtime::PhaseSchedule& sched =
        load_plan_->select_prefill_schedule(resume_pos, false);
    if (sched.default_target == runtime::ExecutionTarget::kAne) {
      const bool bp_breaks_direct =
          in.known_branch_point.has_value() &&
          *in.known_branch_point < prompt_tokens.size() &&
          (*in.known_branch_point % chunk_cap) != 0;
      const std::uint64_t num_chunks =
          (prompt_tokens.size() + chunk_cap - 1U) / chunk_cap;
      intent.want_ane = true;
      intent.allow_direct =
          (resume_pos == 0 && geom.supports_direct_ane_kv && !bp_breaks_direct);
      intent.allow_staged =
          geom.supports_staged_ane_kv ||
          (ane_cap.has_value() && ane_cap->supports_staged_transfer);
      intent.fallback_to_metal =
          (load_plan_->fallback_prefill_schedule() != nullptr);
      intent.direct_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          num_chunks * chunk_cap, std::numeric_limits<std::uint32_t>::max()));
    }
    return intent;
  };

  // Evaluates one admission plan (either a pinned prefix candidate or cold
  // full replay). Atomically acquires backing slice, all physical groups' page
  // tables / fixed checkpoint slots, and optional retained-logits slot; rolls
  // back all provisional resources via RAII on any failure without leaking pins
  // or dispatching partial tables.
  const auto try_plan = [&](SequenceCachePool::Lease lease,
                            const ResumePlan& plan) noexcept -> bool {
    const bool has_pinned_base =
        plan.resume_position > 0 && static_cast<bool>(lease);

    const auto find_base_group =
        [&](std::uint32_t gid) noexcept -> const PhysicalGroupPages* {
      if (!has_pinned_base) {
        return nullptr;
      }
      for (const PhysicalGroupPages& gp : lease.handle().retained_group_pages) {
        if (gp.physical_group_id == gid) {
          return &gp;
        }
      }
      return nullptr;
    };

    const auto resolve_base_fixed_slot =
        [&](const PhysicalGroupConfig& gcfg) noexcept
        -> std::pair<bool, std::optional<std::uint32_t>> {
      if (!has_pinned_base) {
        return {true, std::nullopt};
      }
      const PhysicalGroupPages* bg = find_base_group(gcfg.group_id);
      if (bg == nullptr) {
        // Legacy snapshot without `retained_group_pages`: valid only when
        // backed by an explicit external `backing_id`.
        return {lease.handle().backing_id != 0, std::nullopt};
      }
      // Require an exact position-to-slot match; never substitute a slot from
      // another position when backing for `plan.resume_position` is absent.
      if (!bg->checkpoint_slots.empty()) {
        for (const PhysicalCheckpointSlot cs : bg->checkpoint_slots) {
          if (cs.position == plan.resume_position) {
            if (cs.slot_id < gcfg.capacity) {
              return {true, cs.slot_id};
            }
            return {false, std::nullopt};
          }
        }
        return {false, std::nullopt};
      }
      if (bg->fixed_checkpoint_slot.has_value() &&
          bg->checkpoint_position == plan.resume_position &&
          *bg->fixed_checkpoint_slot < gcfg.capacity) {
        return {true, bg->fixed_checkpoint_slot};
      }
      return {false, std::nullopt};
    };

    // Validate strict source page/slot backing across all physical groups
    // before acquiring any writable destination.
    if (has_pinned_base) {
      for (std::size_t g = 0; g < physical_groups_.size(); ++g) {
        const PhysicalGroupConfig& gcfg = physical_groups_[g];
        if (gcfg.kind ==
            runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
          const auto [ok_fixed, _slot] = resolve_base_fixed_slot(gcfg);
          if (!ok_fixed) {
            return false;
          }
          continue;
        }
        if (!gcfg.planned_strict_pages) {
          continue;
        }
        const std::uint32_t pt = std::max<std::uint32_t>(1U, gcfg.page_tokens);
        const std::uint64_t first_page =
            (gcfg.kind ==
                 runtime::CachePhysicalGroupKind::kSlidingWindowPages &&
             gcfg.window_tokens > 0 &&
             plan.resume_position > gcfg.window_tokens)
                ? ((plan.resume_position - gcfg.window_tokens) / pt)
                : 0ULL;
        const std::uint64_t end_full_page = plan.resume_position / pt;
        const std::uint32_t tail_rows =
            static_cast<std::uint32_t>(plan.resume_position % pt);
        const std::size_t required_pages = static_cast<std::size_t>(
            (end_full_page > first_page ? (end_full_page - first_page) : 0ULL) +
            (tail_rows > 0 ? 1ULL : 0ULL));

        const PhysicalGroupPages* bg = find_base_group(gcfg.group_id);
        std::span<const std::uint32_t> src_pages{};
        std::uint64_t src_first_page = 0;
        if (bg != nullptr) {
          src_pages = bg->page_ids;
          src_first_page = bg->base_logical_page;
        } else if (g == primary_paged_group_idx_ &&
                   lease.handle().retained_group_pages.empty()) {
          src_pages = lease.handle().retained_block_ids;
          src_first_page = 0;
        }
        if (first_page < src_first_page) {
          return false;
        }
        const std::size_t shift =
            static_cast<std::size_t>(first_page - src_first_page);
        if (shift > src_pages.size() ||
            (src_pages.size() - shift) < required_pages) {
          return false;
        }
        for (std::size_t b = 0; b < required_pages; ++b) {
          if (src_pages[shift + b] >= gcfg.capacity) {
            return false;
          }
        }
      }
    }

    const std::uint64_t needed =
        has_pinned_base ? (plan.replay_tokens +
                           static_cast<std::uint64_t>(in.max_output_tokens))
                        : cold_needed;
    const std::uint64_t pinned_now =
        cache_pool_ != nullptr ? cache_pool_->pinned_tokens() : 0ULL;

    const std::uint64_t self_prefix_tokens =
        has_pinned_base ? lease.handle().cached_tokens.size() : 0ULL;
    const bool single_slice_blocked =
        batch_executor_ != nullptr && has_pinned_base &&
        cache_pool_ != nullptr &&
        SequenceCachePool::ResourcePoolAccess::is_sole_backing_slice_held_by(
            *cache_pool_, lease.handle().backing_id);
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

    const RouteIntent intent =
        compute_route_intent(has_pinned_base ? plan.resume_position : 0ULL);

    AdmissionPrepared prov{};
    prov.needed_tokens = needed;
    prov.group_count = physical_groups_.size();
    struct ProvisionalRollback {
      HostScheduler* self = nullptr;
      AdmissionPrepared* prep = nullptr;
      ~ProvisionalRollback() noexcept {
        if (self != nullptr && prep != nullptr) {
          self->release_prepared_admission_locked(*prep);
        }
      }
      void commit() noexcept { self = nullptr; }
    } rollback_guard{this, &prov};

    bool all_direct_groups_contiguous = intent.want_ane && intent.allow_direct;
    bool any_direct_group = false;

    if (batch_executor_ != nullptr && cache_pool_ != nullptr) {
      const std::uint64_t base_bid =
          has_pinned_base ? lease.handle().backing_id : 0ULL;
      const auto acq_backing =
          SequenceCachePool::ResourcePoolAccess::acquire_backing_slice(
              *cache_pool_, base_bid);
      if (!acq_backing.has_value()) {
        return false;
      }
      prov.backing_slot_idx = acq_backing->slice_index;
      prov.backing_id = acq_backing->backing_id;
      prov.resources_acquired = true;

      auto release_prov_groups = [&]() noexcept {
        std::array<SequenceCachePool::ResourcePoolAccess::GroupRelease, 16>
            releases{};
        std::size_t rel_n = 0;
        for (std::size_t g = 0; g < prov.group_count; ++g) {
          PreparedGroupState& pg = prov.groups[g];
          if (!pg.acquired || rel_n >= releases.size()) {
            continue;
          }
          releases[rel_n++] =
              SequenceCachePool::ResourcePoolAccess::GroupRelease{
                  .group_id = pg.group_id,
                  .read_pages = std::span<const std::uint32_t>(
                      scratch_group_read_[g].data(), pg.read_count),
                  .write_pages = std::span<const std::uint32_t>(
                      scratch_group_write_[g].data(), pg.write_count),
                  .cow_source_page = pg.cow_source_page,
                  .write_fixed_slot = pg.write_fixed_slot,
                  .read_fixed_slot = pg.read_fixed_slot,
                  .capture_fixed_slot = std::nullopt};
          pg = PreparedGroupState{};
        }
        if (rel_n > 0) {
          SequenceCachePool::ResourcePoolAccess::release_turn_resources(
              *cache_pool_,
              SequenceCachePool::ResourcePoolAccess::TurnResourceRelease{
                  .backing_slice_idx = std::nullopt,
                  .backing_id = 0,
                  .groups = std::span(releases.data(), rel_n),
                  .private_logits_slot = std::nullopt,
                  .base_logits_slot = std::nullopt});
        }
      };

      auto try_acquire_all_groups = [&](bool attempt_direct) noexcept -> bool {
        all_direct_groups_contiguous = attempt_direct;
        any_direct_group = false;
        for (std::size_t g = 0; g < physical_groups_.size(); ++g) {
          const PhysicalGroupConfig& gcfg = physical_groups_[g];
          PreparedGroupState& pg = prov.groups[g];
          pg = PreparedGroupState{};
          pg.group_id = gcfg.group_id;

          if (gcfg.kind ==
              runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
            const auto [ok_fixed, base_slot] = resolve_base_fixed_slot(gcfg);
            if (!ok_fixed) {
              return false;
            }
            const auto acq_fixed =
                SequenceCachePool::ResourcePoolAccess::acquire_fixed_slot(
                    *cache_pool_, SequenceCachePool::ResourcePoolAccess::
                                      FixedSlotAcquireRequest{
                                          .group_id = gcfg.group_id,
                                          .base_checkpoint_slot = base_slot});
            if (!acq_fixed.has_value()) {
              return false;
            }
            pg.read_fixed_slot = acq_fixed->read_slot;
            pg.write_fixed_slot = acq_fixed->write_slot;
            pg.acquired = true;
            continue;
          }

          const std::uint32_t pt =
              std::max<std::uint32_t>(1U, gcfg.page_tokens);
          const std::uint64_t first_page =
              (has_pinned_base &&
               gcfg.kind ==
                   runtime::CachePhysicalGroupKind::kSlidingWindowPages &&
               gcfg.window_tokens > 0 &&
               plan.resume_position > gcfg.window_tokens)
                  ? ((plan.resume_position - gcfg.window_tokens) / pt)
                  : 0ULL;
          const std::uint64_t end_full_page =
              has_pinned_base ? (plan.resume_position / pt) : 0ULL;
          const std::size_t full_prefix_pages =
              (has_pinned_base && end_full_page > first_page)
                  ? static_cast<std::size_t>(end_full_page - first_page)
                  : 0U;
          const std::uint32_t tail_rows =
              has_pinned_base
                  ? static_cast<std::uint32_t>(plan.resume_position % pt)
                  : 0U;

          const std::uint64_t logical_end_page = (cold_needed + pt - 1ULL) / pt;
          const std::size_t logical_span =
              logical_end_page > first_page
                  ? static_cast<std::size_t>(logical_end_page - first_page)
                  : 0U;
          std::size_t group_needed =
              std::min(gcfg.max_pages_per_turn, logical_span);
          std::size_t fallback_group_needed = group_needed;
          if (gcfg.kind ==
                  runtime::CachePhysicalGroupKind::kSlidingWindowPages &&
              gcfg.window_tokens > 0) {
            const auto peak_ov = runtime::checked_peak_window_pages(
                cold_needed, gcfg.window_tokens, gcfg.overlap_tokens, pt);
            const auto peak_min = runtime::checked_peak_window_pages(
                cold_needed, gcfg.window_tokens, 0ULL, pt);
            const std::size_t peak_ov_sz =
                peak_ov.has_value() ? static_cast<std::size_t>(*peak_ov)
                                    : gcfg.max_pages_per_turn;
            const std::size_t peak_min_sz =
                peak_min.has_value() ? static_cast<std::size_t>(*peak_min)
                                     : gcfg.max_pages_per_turn;
            const std::size_t min_start =
                full_prefix_pages +
                ((tail_rows > 0 ||
                  (has_pinned_base ? plan.resume_position : 0ULL) < cold_needed)
                     ? 1U
                     : 0U);
            group_needed = std::min(
                gcfg.max_pages_per_turn,
                std::max(min_start, std::min(logical_span, peak_ov_sz)));
            fallback_group_needed = std::min(
                gcfg.max_pages_per_turn,
                std::max(min_start, std::min(logical_span, peak_min_sz)));
          }

          const PhysicalGroupPages* bg = find_base_group(gcfg.group_id);
          std::span<const std::uint32_t> base_pages{};
          std::uint64_t base_first = 0;
          if (bg != nullptr) {
            base_pages = bg->page_ids;
            base_first = bg->base_logical_page;
          } else if (has_pinned_base && g == primary_paged_group_idx_ &&
                     lease.handle().retained_group_pages.empty()) {
            base_pages = lease.handle().retained_block_ids;
            base_first = 0;
          }

          const bool try_direct = attempt_direct &&
                                  gcfg.direct_ane_compatible &&
                                  !has_pinned_base && intent.direct_tokens > 0;
          const std::size_t direct_run_pages =
              try_direct ? static_cast<std::size_t>(
                               (intent.direct_tokens + pt - 1U) / pt)
                         : 0U;
          if (try_direct) {
            any_direct_group = true;
            if (direct_run_pages == 0 ||
                direct_run_pages > scratch_group_write_[g].size() ||
                direct_run_pages > gcfg.capacity) {
              all_direct_groups_contiguous = false;
              return false;
            }
          }

          const std::size_t req_total_pages =
              try_direct ? std::max(group_needed, direct_run_pages)
                         : group_needed;

          auto run_acq = [&](std::size_t total_pages, bool prefer_contig,
                             std::size_t contig_pages) noexcept {
            return SequenceCachePool::ResourcePoolAccess::acquire_group_pages(
                *cache_pool_,
                SequenceCachePool::ResourcePoolAccess::GroupAcquireRequest{
                    .group_id = gcfg.group_id,
                    .base_pages = base_pages,
                    .base_first_logical_page = base_first,
                    .base_handle_id =
                        has_pinned_base ? lease.handle().handle_id : 0ULL,
                    .first_logical_page = first_page,
                    .full_prefix_pages = full_prefix_pages,
                    .tail_rows = tail_rows,
                    .total_needed_pages = total_pages,
                    .prefer_contiguous_write_run = prefer_contig,
                    .contiguous_run_pages = contig_pages,
                    .allow_exclusive_tail_in_place =
                        has_pinned_base && !lease.handle().immutable_shared,
                    .out_read_pages = scratch_group_read_[g],
                    .out_write_pages = scratch_group_write_[g]});
          };

          auto acq_pages =
              run_acq(req_total_pages, try_direct, direct_run_pages);
          if (!acq_pages.has_value() && !try_direct &&
              fallback_group_needed < group_needed) {
            acq_pages = run_acq(fallback_group_needed, false, 0U);
          }
          if (!acq_pages.has_value()) {
            return false;
          }
          pg.first_logical_page = first_page;
          pg.read_count = acq_pages->read_count;
          pg.write_count = acq_pages->write_count;
          pg.cow_source_page = acq_pages->cow_source_page;
          pg.exclusive_tail_in_place = acq_pages->exclusive_tail_in_place;
          pg.direct_ane_contiguous = acq_pages->contiguous_write_run;
          pg.direct_ane_start_page = acq_pages->contiguous_run_start_page;
          pg.direct_ane_page_count =
              acq_pages->contiguous_write_run
                  ? static_cast<std::uint32_t>(direct_run_pages)
                  : 0U;
          pg.direct_ane_padded_tokens =
              acq_pages->contiguous_write_run ? intent.direct_tokens : 0U;
          pg.acquired = true;
          if (try_direct && !acq_pages->contiguous_write_run) {
            all_direct_groups_contiguous = false;
            return false;
          }
        }
        return true;
      };

      const bool want_direct_attempt = intent.want_ane && intent.allow_direct;
      if (!try_acquire_all_groups(want_direct_attempt)) {
        release_prov_groups();
        if (!want_direct_attempt) {
          return false;
        }
        // Direct ANE contiguous run could not fit: degrade cleanly before
        // submission to an eligible budgeted alternative (staged ANE or Metal).
        if (!intent.allow_staged && !intent.fallback_to_metal) {
          return false;
        }
        if (!try_acquire_all_groups(/*attempt_direct=*/false)) {
          release_prov_groups();
          return false;
        }
      }

      const std::optional<std::uint32_t> base_logits =
          (has_pinned_base && plan.uses_retained_logits)
              ? plan.retained_logits_slot
              : std::nullopt;
      prov.base_logits_slot = base_logits;
      if (retained_logits_eligible_) {
        prov.private_logits_slot =
            SequenceCachePool::ResourcePoolAccess::try_acquire_logits_slot(
                *cache_pool_, base_logits);
      } else if (base_logits.has_value()) {
        SequenceCachePool::ResourcePoolAccess::retain_base_logits_read(
            *cache_pool_, *base_logits);
      }
    }

    // Finalize prefill handoff route based on policy and acquired backing.
    if (intent.want_ane) {
      if (any_direct_group && all_direct_groups_contiguous) {
        prov.prefill_route = PrefillHandoffRoute::kAneDirect;
        prov.force_metal_fallback = false;
      } else if (intent.allow_staged) {
        prov.prefill_route = PrefillHandoffRoute::kAneStaged;
        prov.force_metal_fallback = false;
      } else {
        prov.prefill_route = PrefillHandoffRoute::kMetal;
        prov.force_metal_fallback = true;
      }
    } else {
      prov.prefill_route = PrefillHandoffRoute::kMetal;
      prov.force_metal_fallback = intent.fallback_to_metal;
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

    rollback_guard.commit();
    out_prepared = prov;
    if (in.resume_plan_out != nullptr) {
      *in.resume_plan_out = plan;
    }
    if (in.base_cache_lease_out != nullptr) {
      *in.base_cache_lease_out = std::move(lease);
    }
    return true;
  };

  if (cache_pool_ != nullptr && !prompt_tokens.empty() &&
      block_table_eligible_) {
    const bool has_shared_scope =
        !in.shared_prefix_scope.empty() && execution_identity_ != nullptr;
    const std::uint64_t cur_epoch =
        has_shared_scope ? cache_pool_->scope_epoch(in.shared_prefix_scope,
                                                    *execution_identity_)
                         : 0ULL;
    const bool need_fresh_search =
        !entry.has_saved_candidates ||
        (has_shared_scope && cur_epoch != entry.saved_scope_epoch);

    if (need_fresh_search) {
      // Single atomic select-and-pin operation returning the winning plan with
      // its lease plus bounded runner-up candidates for fallback / queued
      // retry. Zero repeated selections on the fast path.
      SequenceCachePool::SelectOptions sel;
      sel.prompt_tokens = prompt_tokens;
      sel.expected_identity = execution_identity_;
      sel.private_handle_id = in.private_cache_candidate_id;
      sel.private_known_match = in.private_known_match;
      sel.sharing_scope = in.shared_prefix_scope;
      sel.allow_retained_logits = retained_logits_eligible_;
      sel.out_candidates = entry.saved_candidates;
      sel.out_candidate_count = &entry.saved_candidate_count;
      sel.out_scope_epoch = &entry.saved_scope_epoch;

      auto winner = cache_pool_->select_and_pin(sel);
      entry.has_saved_candidates = true;

      if (winner.plan.resume_position > 0 && winner.lease) {
        const std::uint64_t failed_winner_id = winner.plan.source_handle_id;
        const bool was_full_private_exact =
            !winner.plan.shared_prefix_hit &&
            winner.plan.resume_position == prompt_tokens.size() &&
            winner.plan.uses_retained_logits;
        if (try_plan(std::move(winner.lease), winner.plan)) {
          return true;
        }
        const auto try_saved_candidate =
            [&](const CacheCandidate& cand) noexcept -> bool {
          SequenceCachePool::Lease cand_lease =
              cache_pool_->pin(cand.handle_id);
          if (!cand_lease) {
            return false;
          }
          return try_plan(std::move(cand_lease),
                          make_plan_from_candidate(cand));
        };
        // Winner failed reservation (provisional lease released): if a full
        // private exact hit had skipped the shared radix walk, run one shared
        // search excluding that private handle to uncover shared fallbacks,
        // preserving the private exact candidate at index 0 for queued retry.
        if (was_full_private_exact && has_shared_scope) {
          const bool had_priv_cand = (entry.saved_candidate_count > 0);
          const CacheCandidate saved_priv_cand =
              had_priv_cand ? entry.saved_candidates[0] : CacheCandidate{};
          const std::array<std::uint64_t, 1> excluded{failed_winner_id};
          sel.excluded_handle_ids = excluded;
          auto shared_fb = cache_pool_->select_and_pin(sel);
          const std::size_t shared_count = entry.saved_candidate_count;
          if (had_priv_cand) {
            const std::size_t shift_n =
                std::min(shared_count, kMaxSavedAdmissionCandidates - 1U);
            for (std::size_t k = shift_n; k > 0; --k) {
              entry.saved_candidates[k] = entry.saved_candidates[k - 1U];
            }
            entry.saved_candidates[0] = saved_priv_cand;
            entry.saved_candidate_count = shift_n + 1U;
          }
          if (shared_fb.plan.resume_position > 0 && shared_fb.lease &&
              try_plan(std::move(shared_fb.lease), shared_fb.plan)) {
            return true;
          }
          const std::size_t start_c = had_priv_cand ? 2U : 1U;
          for (std::size_t c = start_c; c < entry.saved_candidate_count; ++c) {
            if (try_saved_candidate(entry.saved_candidates[c])) {
              return true;
            }
          }
        } else {
          // Try earlier feasible candidates already returned from the same
          // search in O(1) direct pin without recomputing prefix/restore pos.
          for (std::size_t c = 1; c < entry.saved_candidate_count; ++c) {
            if (try_saved_candidate(entry.saved_candidates[c])) {
              return true;
            }
          }
        }
      }
    } else {
      // Queued retry with unchanged scope epoch: reacquire live generational
      // pins in O(1) and consume saved decisions directly without recomputing
      // prefix length or restore positions; prune stale/evicted handles.
      std::size_t live_kept = 0;
      for (std::size_t c = 0; c < entry.saved_candidate_count; ++c) {
        const CacheCandidate cand = entry.saved_candidates[c];
        auto lease = cache_pool_->pin(cand.handle_id);
        if (!lease || cand.resume_position == 0) {
          continue;  // Drop stale or evicted handle.
        }
        entry.saved_candidates[live_kept++] = cand;
        if (try_plan(std::move(lease), make_plan_from_candidate(cand))) {
          entry.saved_candidate_count = live_kept;
          return true;
        }
      }
      entry.saved_candidate_count = live_kept;
    }
  }

  // Prefix reuse is an optimization: if every prefix candidate cannot fit or
  // yield independent writable storage, evaluate cold replay at zero.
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
            release_prepared_admission_locked(cand_prep);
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
    turn.delivered_token_count = 0;
    turn.output_ring_used = picked.input.output_ring_used;
    turn.output_ring_capacity = picked.input.output_ring_capacity;
    turn.current_submission_id = 0;
    turn.current_start_position = 0;
    turn.current_page_table_view = 0;
    turn.current_selected_id_placement.reset();
    turn.current_is_lookahead_eligible_decode = false;
    turn.lookahead_refused_for_current = false;
    turn.provisional = ProvisionalDecode{};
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
        picked.input.resume_plan_out != nullptr
            ? picked.input.resume_plan_out->uses_retained_logits
            : false;
    turn.base_retained_logits_slot = chosen_prep.base_logits_slot;
    turn.known_branch_point = picked.input.known_branch_point;
    turn.sampling_policy = picked.input.sampling_policy;
    turn.generation_index = 0;
    turn.prefill_route = chosen_prep.prefill_route;
    turn.using_metal_fallback = chosen_prep.force_metal_fallback;
    turn.has_in_flight = false;
    turn.cancelled = false;
    turn.prefill_notified = false;
    turn.last_has_next_token_logits = false;
    turn.confirmed_storage_generation = 0;
    turn.confirmed_retained_logits_slot.reset();
    turn.has_confirmed_owners = false;
    turn.state_poisoned = false;
    if (turn.any_owner_override) {
      for (OwnerOverrideState& ov : turn.owner_overrides) {
        ov = OwnerOverrideState{};
      }
      turn.any_owner_override = false;
    }
    // If resuming on an unbound logical non-uniform layout (no prepared fixed
    // GPU checkpoint pool), seed inherited checkpoints <= resume_position once
    // at admission. Planned GPU pools pair live checkpoints directly from
    // `capture_confirmed` and `write_fixed_slot` at commit time.
    const bool strict_fixed_pool =
        (fixed_group_idx_ < physical_groups_.size() &&
         physical_groups_[fixed_group_idx_].planned_strict_slots);
    if (turn.base_cache != nullptr && turn.resume_position > 0 &&
        !state_layout_.all_uniform_full_history && !strict_fixed_pool) {
      for (const StateOwnerCheckpoint& src : turn.base_cache->state_owners) {
        const auto it = std::lower_bound(
            state_id_to_owner_idx_.begin(), state_id_to_owner_idx_.end(),
            src.state_id, [](const auto& entry, std::uint32_t id) {
              return entry.first < id;
            });
        if (it == state_id_to_owner_idx_.end() || it->first != src.state_id) {
          continue;
        }
        const std::size_t o = it->second;
        if (o >= turn.owner_overrides.size() ||
            src.checkpoint_positions.empty()) {
          continue;
        }
        OwnerOverrideState& ov = turn.owner_overrides[o];
        const std::size_t base = o * checkpoints_per_owner_cap_;
        std::uint32_t kept = 0;
        for (const std::uint64_t cp : src.checkpoint_positions) {
          if (cp <= turn.resume_position && kept < checkpoints_per_owner_cap_) {
            turn.owner_override_checkpoints[base + kept] = cp;
            ++kept;
          }
        }
        if (kept > 0) {
          ov.checkpoint_count = kept;
          ov.has_checkpoints = true;
          turn.any_owner_override = true;
        }
      }
    }
    turn.held_handoff_count = 0;
    turn.held_output_handoff_placement.reset();
    turn.handoff_owner_tag = 0;
    turn.prefill_complete_pending = false;
    turn.token_ready_pending = false;
    turn.terminal_pending = false;
    turn.terminal_failed = false;
    turn.error_detail_len = 0;

    // Bind pre-acquired exclusive writable sequence backing slice, per-group
    // page tables / fixed checkpoint slots, copy-on-write descriptors, and
    // optional retained-logits slot.
    turn.backing_slot_idx = chosen_prep.backing_slot_idx;
    turn.private_retained_logits_slot = chosen_prep.private_logits_slot;
    turn.pending_copies.clear();
    for (GroupTurnState& grp : turn.groups) {
      grp.first_logical_page = 0;
      grp.page_table_version = 0;
      grp.read_pages.clear();
      grp.write_pages.clear();
      grp.page_table.clear();
      grp.cow_source_page.reset();
      grp.exclusive_tail_in_place = false;
      grp.direct_ane_contiguous = false;
      grp.direct_ane_start_page = 0;
      grp.direct_ane_page_count = 0;
      grp.direct_ane_padded_tokens = 0;
      grp.read_fixed_slot.reset();
      grp.write_fixed_slot.reset();
      grp.capture_fixed_slot.reset();
      grp.capture_checkpoint_position.reset();
      grp.capture_confirmed = false;
    }
    if (turn.backing_slot_idx.has_value()) {
      std::uint64_t gen = next_storage_generation_++;
      if (turn.base_cache != nullptr &&
          gen == turn.base_cache->storage_generation) {
        gen = next_storage_generation_++;
      }
      turn.backing_id = chosen_prep.backing_id;
      turn.assigned_storage_generation = gen;
      bool emitted_group_fixed_copy = false;
      for (std::size_t g = 0;
           g < turn.groups.size() && g < chosen_prep.group_count; ++g) {
        const PreparedGroupState& pg = chosen_prep.groups[g];
        GroupTurnState& grp = turn.groups[g];
        grp.first_logical_page = pg.first_logical_page;
        grp.cow_source_page = pg.cow_source_page;
        grp.exclusive_tail_in_place = pg.exclusive_tail_in_place;
        grp.direct_ane_contiguous = pg.direct_ane_contiguous;
        grp.direct_ane_start_page = pg.direct_ane_start_page;
        grp.direct_ane_page_count = pg.direct_ane_page_count;
        grp.direct_ane_padded_tokens = pg.direct_ane_padded_tokens;
        grp.read_fixed_slot = pg.read_fixed_slot;
        grp.write_fixed_slot = pg.write_fixed_slot;
        for (std::size_t b = 0; b < pg.read_count; ++b) {
          grp.read_pages.push_back(scratch_group_read_[g][b]);
        }
        for (std::size_t b = 0; b < pg.write_count; ++b) {
          grp.write_pages.push_back(scratch_group_write_[g][b]);
        }
        if (grp.kind !=
            runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
          if (grp.cow_source_page.has_value() && !grp.write_pages.empty() &&
              turn.base_cache != nullptr &&
              turn.pending_copies.size() < turn.pending_copies.capacity()) {
            const std::uint32_t pt =
                std::max<std::uint32_t>(1U, grp.page_tokens);
            const std::uint32_t tail_rows =
                static_cast<std::uint32_t>(turn.resume_position % pt);
            turn.pending_copies.push_back(
                BatchStateCopy{.kind = BatchStateCopy::Kind::kPartialKvBlock,
                               .physical_group_id = grp.group_id,
                               .owner_id = 0,
                               .src_block_or_slot = *grp.cow_source_page,
                               .dst_block_or_slot = grp.write_pages.view()[0],
                               .valid_rows = tail_rows,
                               .valid_tokens = tail_rows,
                               .token_to_row_divisor = 1U,
                               .src_backing_id = turn.base_cache->backing_id,
                               .dst_backing_id = turn.backing_id});
          }
        } else if (turn.base_cache != nullptr && turn.resume_position > 0 &&
                   grp.read_fixed_slot.has_value() &&
                   grp.write_fixed_slot.has_value() &&
                   turn.pending_copies.size() <
                       turn.pending_copies.capacity()) {
          turn.pending_copies.push_back(
              BatchStateCopy{.kind = BatchStateCopy::Kind::kFixedCheckpoint,
                             .physical_group_id = grp.group_id,
                             .owner_id = 0,
                             .src_block_or_slot = *grp.read_fixed_slot,
                             .dst_block_or_slot = *grp.write_fixed_slot,
                             .valid_rows = 1U,
                             .valid_tokens = 1U,
                             .token_to_row_divisor = 1U,
                             .src_backing_id = turn.base_cache->backing_id,
                             .dst_backing_id = turn.backing_id});
          emitted_group_fixed_copy = true;
        }
      }
      if (!emitted_group_fixed_copy && turn.base_cache != nullptr &&
          turn.resume_position > 0) {
        for (const auto& owner : state_layout_.owners) {
          if (owner.restore_rule ==
                  runtime::StateRestoreRule::kSparseCheckpoint &&
              turn.pending_copies.size() < turn.pending_copies.capacity()) {
            turn.pending_copies.push_back(
                BatchStateCopy{.kind = BatchStateCopy::Kind::kFixedCheckpoint,
                               .physical_group_id = owner.physical_group_id,
                               .owner_id = owner.owner_id,
                               .src_block_or_slot = owner.owner_index,
                               .dst_block_or_slot = owner.owner_index,
                               .valid_rows = 1U,
                               .valid_tokens = 1U,
                               .token_to_row_divisor = 1U,
                               .src_backing_id = turn.base_cache->backing_id,
                               .dst_backing_id = turn.backing_id});
          }
        }
      }
      refresh_turn_group_bindings_locked(turn);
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

// --- Shared Production Schedule-Bound Scratch Lease Pool -------------------

bool scratch_leases_overlap(const BatchScratchLease& a,
                            const BatchScratchLease& b) noexcept {
  if (a.arena_id != b.arena_id) {
    return false;
  }
  return a.offset < b.offset + b.size_bytes &&
         b.offset < a.offset + a.size_bytes;
}

bool schedule_references_scratch_buffer(const runtime::PhaseSchedule* schedule,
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

bool placement_range_is_free(
    std::span<const TrackedScratchPlacement> placements,
    std::uint32_t placement_idx, PhaseLeaseTagFilter filter) noexcept {
  const TrackedScratchPlacement& cand = placements[placement_idx];
  for (std::size_t i = 0; i < placements.size(); ++i) {
    const TrackedScratchPlacement& other = placements[i];
    const bool owner_busy = other.owner_tag != 0 &&
                            other.owner_tag != filter.allowed_a &&
                            other.owner_tag != filter.allowed_b;
    const bool reader_busy = other.reader_tag != 0 &&
                             other.reader_tag != filter.allowed_a &&
                             other.reader_tag != filter.allowed_b;
    if (!owner_busy && !reader_busy) {
      continue;
    }
    if (scratch_leases_overlap(cand.lease, other.lease)) {
      return false;
    }
  }
  return true;
}

void release_scratch_lease_tag(std::span<TrackedScratchPlacement> placements,
                               std::uint64_t owner_tag) noexcept {
  if (owner_tag == 0) {
    return;
  }
  for (TrackedScratchPlacement& p : placements) {
    if (p.owner_tag == owner_tag) {
      p.owner_tag = 0;
    }
    if (p.reader_tag == owner_tag) {
      p.reader_tag = 0;
    }
  }
}

bool acquire_phase_scratch_leases(std::span<TrackedScratchPlacement> placements,
                                  runtime::ExecutionPhase phase,
                                  runtime::ExecutionTarget target,
                                  const runtime::PhaseSchedule* schedule,
                                  PhaseLeaseTagFilter filter,
                                  std::vector<std::uint32_t>& out_indices,
                                  std::vector<BatchScratchLease>& out_leases,
                                  bool optional_if_none) {
  // Each phase appends to the submission's existing leases. Initialization
  // reserves one entry per placement, including handoff and projection.
  const std::size_t rollback_idx = out_indices.size();
  const std::size_t rollback_lease = out_leases.size();
  auto rollback = [&]() {
    while (out_indices.size() > rollback_idx) {
      placements[out_indices.back()].owner_tag = 0;
      out_indices.pop_back();
    }
    while (out_leases.size() > rollback_lease) {
      out_leases.pop_back();
    }
  };

  std::array<bool, 5> role_present{};
  bool any_matching = false;
  for (const TrackedScratchPlacement& p : placements) {
    if (p.lease.phase == phase && p.lease.target == target &&
        schedule_references_scratch_buffer(schedule, p.lease.buffer_id)) {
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
    for (const TrackedScratchPlacement& p : placements) {
      if (p.lease.phase == phase && p.lease.target == target &&
          p.lease.role == role &&
          schedule_references_scratch_buffer(schedule, p.lease.buffer_id)) {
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
      std::size_t slot_count = 0;
      for (std::uint32_t i = 0; i < placements.size(); ++i) {
        const TrackedScratchPlacement& p = placements[i];
        if (p.lease.phase == phase && p.lease.target == target &&
            p.lease.role == role && p.lease.slot_index == slot &&
            schedule_references_scratch_buffer(schedule, p.lease.buffer_id)) {
          slot_exists = true;
          ++slot_count;
          if (!placement_range_is_free(placements, i, filter)) {
            slot_ok = false;
            break;
          }
        }
      }
      if (!slot_exists || !slot_ok) {
        continue;
      }
      if (slot_count > out_indices.capacity() - out_indices.size() ||
          slot_count > out_leases.capacity() - out_leases.size()) {
        rollback();
        return false;
      }
      for (std::uint32_t i = 0; i < placements.size(); ++i) {
        TrackedScratchPlacement& p = placements[i];
        if (p.lease.phase == phase && p.lease.target == target &&
            p.lease.role == role && p.lease.slot_index == slot &&
            schedule_references_scratch_buffer(schedule, p.lease.buffer_id)) {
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

// --- Physical Scratch & Handoff Leases -------------------------------------

bool HostScheduler::placement_range_free_locked(
    std::uint32_t placement_idx, LeaseTagFilter filter) const noexcept {
  return placement_range_is_free(placements_, placement_idx, filter);
}

void HostScheduler::release_lease_tag_locked(std::uint64_t owner_tag) noexcept {
  release_scratch_lease_tag(placements_, owner_tag);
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
  return acquire_phase_scratch_leases(placements_, phase, target, schedule,
                                      filter, out_indices, out_leases,
                                      optional_if_none);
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

// --- Per-Row Independent Owner Deltas & Overlap Helpers --------------------

std::span<BatchStateOwnerDelta> HostScheduler::row_deltas_span_locked(
    SubmissionRecord& sub, std::size_t row_idx) noexcept {
  if (state_owner_count_ == 0) {
    return {};
  }
  return std::span<BatchStateOwnerDelta>(
      sub.row_owner_deltas.data() + row_idx * state_owner_count_,
      state_owner_count_);
}

void HostScheduler::apply_owner_deltas_locked(
    ActiveTurn& turn, const BatchRowOutcome& out) noexcept {
  if (out.owner_delta_count == 0 || state_owner_count_ == 0) {
    return;
  }
  const std::size_t n =
      std::min<std::size_t>(out.owner_delta_count, out.owner_deltas.size());
  for (std::size_t i = 0; i < n; ++i) {
    const BatchStateOwnerDelta& d = out.owner_deltas[i];
    std::size_t o = d.owner_index;
    if (o >= state_owner_count_) {
      const auto it = std::lower_bound(
          state_id_to_owner_idx_.begin(), state_id_to_owner_idx_.end(),
          d.state_id,
          [](const auto& entry, std::uint32_t id) { return entry.first < id; });
      if (it == state_id_to_owner_idx_.end() || it->first != d.state_id) {
        continue;
      }
      o = it->second;
    }
    OwnerOverrideState& dst = turn.owner_overrides[o];
    if (d.has_explicit_position) {
      dst.explicit_position =
          std::min(d.processed_position, turn.processed_position);
      dst.has_explicit_position = true;
    }
    if (d.has_explicit_earliest) {
      const std::uint64_t pos_cap = dst.has_explicit_position
                                        ? dst.explicit_position
                                        : turn.processed_position;
      dst.explicit_earliest = std::min(d.earliest_retained_position, pos_cap);
      dst.has_explicit_earliest = true;
    }
    if (d.has_checkpoints || d.checkpoint_count > 0) {
      const std::uint64_t pos_cap = dst.has_explicit_position
                                        ? dst.explicit_position
                                        : turn.processed_position;
      const std::size_t cp_n = std::min<std::size_t>(
          {d.checkpoint_count, d.checkpoint_positions.size(),
           checkpoints_per_owner_cap_});
      const std::size_t base = o * checkpoints_per_owner_cap_;
      std::uint32_t kept = 0;
      for (std::size_t c = 0; c < cp_n; ++c) {
        const std::uint64_t cp = d.checkpoint_positions[c];
        if (cp <= pos_cap) {
          turn.owner_override_checkpoints[base + kept] = cp;
          ++kept;
        }
      }
      dst.checkpoint_count = kept;
      dst.has_checkpoints = true;
      // Preserve an earlier confirmed semantic capture checkpoint on sparse
      // checkpoint owners across subsequent projection or decode owner deltas.
      if (o < state_layout_.owners.size() &&
          state_layout_.owners[o].restore_rule ==
              runtime::StateRestoreRule::kSparseCheckpoint &&
          fixed_group_idx_ < turn.groups.size() &&
          turn.groups[fixed_group_idx_].capture_confirmed &&
          turn.groups[fixed_group_idx_]
              .capture_checkpoint_position.has_value()) {
        const std::uint64_t cap_pos =
            *turn.groups[fixed_group_idx_].capture_checkpoint_position;
        if (cap_pos > 0 && cap_pos <= pos_cap) {
          bool present = false;
          for (std::uint32_t c = 0; c < dst.checkpoint_count; ++c) {
            if (turn.owner_override_checkpoints[base + c] == cap_pos) {
              present = true;
              break;
            }
          }
          if (!present && dst.checkpoint_count < checkpoints_per_owner_cap_) {
            turn.owner_override_checkpoints[base + dst.checkpoint_count++] =
                cap_pos;
            std::sort(
                turn.owner_override_checkpoints.begin() +
                    static_cast<std::ptrdiff_t>(base),
                turn.owner_override_checkpoints.begin() +
                    static_cast<std::ptrdiff_t>(base + dst.checkpoint_count));
          }
        }
      }
    }
    turn.any_owner_override = true;
  }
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
      if (cand.stage == TurnStage::kReadyForDecode &&
          fit_sliding_group_chunk_locked(
              *turns_[idx],
              SlidingChunkQuery{.start_position = cand.processed_position,
                                .desired_valid = 1U}) < 1U) {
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

  // Pack compatible rows up to `max_batch_tokens_` and the backend's actual
  // per-batch row limit.
  const std::uint32_t max_rows =
      capabilities_.max_rows_per_batch > 0
          ? std::min(max_batch_tokens_, capabilities_.max_rows_per_batch)
          : max_batch_tokens_;
  scratch_turn_indices_.clear();
  scratch_turn_indices_.push_back(*lead_idx);
  std::uint32_t last_idx = *lead_idx;
  std::uint32_t batch_tokens = 1;

  for (std::uint32_t offset = 1;
       offset < n && batch_tokens < max_batch_tokens_ &&
       scratch_turn_indices_.size() < max_rows;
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
    if (lead_stage == TurnStage::kReadyForDecode &&
        fit_sliding_group_chunk_locked(
            *turns_[idx],
            SlidingChunkQuery{.start_position = cand.processed_position,
                              .desired_valid = 1U}) < 1U) {
      continue;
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
  sub.is_provisional_lookahead = false;
  sub.selected_id_placement.reset();
  sub.producer_selected_id_placement.reset();
  for (const std::uint32_t p_idx : sub.scratch_lease_indices) {
    const BatchScratchLease& l = placements_[p_idx].lease;
    if (l.phase == runtime::ExecutionPhase::kProjectAndSample &&
        l.role == runtime::ScratchBufferRole::kPrediction) {
      sub.selected_id_placement = p_idx;
      break;
    }
  }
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
    row.sampling = t.sampling_policy;
    row.sampling.generation_index = t.generation_index;
    row.uses_metal_fallback = t.using_metal_fallback;
    row.prefill_route = t.prefill_route;
    row.base_cache = t.base_cache;
    row.base_retained_logits_slot = t.base_retained_logits_slot;
    row.base_retained_logits_binding =
        make_logits_binding(t.base_retained_logits_slot);
    row.private_state.backing_id = t.backing_id;
    row.private_state.storage_generation = t.assigned_storage_generation;
    row.private_state.reserved_tokens = t.reserved_seq_tokens;
    row.private_state.kv_block_tokens = kv_block_tokens_;
    row.private_state.prefill_route = t.prefill_route;
    if (t.backing_slot_idx.has_value()) {
      row.private_state.owners = backing_slots_[*t.backing_slot_idx].owners;
    }
    if (primary_paged_group_idx_ < t.groups.size()) {
      row.private_state.read_prefix_blocks =
          t.groups[primary_paged_group_idx_].read_pages.view();
      row.private_state.write_blocks =
          t.groups[primary_paged_group_idx_].write_pages.view();
    }
    const std::size_t row_idx = sub.rows.size();
    const BatchRowPhase row_phase = (lead_stage == TurnStage::kReadyForDecode)
                                        ? BatchRowPhase::kDecodeStep
                                        : BatchRowPhase::kProjectAndSample;
    const std::uint32_t row_padded =
        (lead_stage == TurnStage::kReadyForDecode) ? 1U : 0U;
    row.private_state.physical_groups = bind_row_physical_groups_locked(
        sub, t,
        RowBindingQuery{.row_idx = row_idx,
                        .phase = row_phase,
                        .start_position = t.processed_position,
                        .padded_tokens = row_padded});
    if (prepared_model_ != nullptr) {
      row.private_state.cache_planes = prepared_model_->cache_planes();
    }
    row.private_state.pending_copies = t.pending_copies.view();
    row.private_state.retained_logits_slot = t.private_retained_logits_slot;
    row.private_state.retained_logits_binding =
        make_logits_binding(t.private_retained_logits_slot);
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
    sub.rows.push_back(row);
    sub.row_turn_indices.push_back(idx);
    sub.row_reserved_handoffs.push_back(ReservedRowHandoffs{});
    BatchRowOutcome outcome{};
    outcome.turn_id = t.turn_id;
    outcome.slot_index = t.worker_slot;
    outcome.intact_checkpoint_position = t.processed_position;
    outcome.owner_deltas = row_deltas_span_locked(sub, row_idx);
    outcome.owner_delta_count = 0;
    sub.outcomes.push_back(outcome);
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
      sub.rows.size() < max_rows && has_ready_prefill_locked()) {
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
      std::uint32_t take =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(remaining, spare));
      if (pt.known_branch_point.has_value() &&
          *pt.known_branch_point > pt.processed_position &&
          *pt.known_branch_point < pt.prompt_tokens.size()) {
        const std::uint64_t to_bp =
            *pt.known_branch_point - pt.processed_position;
        take = static_cast<std::uint32_t>(std::min<std::uint64_t>(take, to_bp));
      }
      take = fit_sliding_group_chunk_locked(
          pt, SlidingChunkQuery{.start_position = pt.processed_position,
                                .desired_valid = take});
      if (take == 0) {
        continue;
      }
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
      prow.prefill_route = pt.prefill_route;
      if (pt.known_branch_point.has_value() &&
          pt.processed_position + take == *pt.known_branch_point &&
          fixed_group_idx_ < pt.groups.size() &&
          !pt.groups[fixed_group_idx_].capture_fixed_slot.has_value() &&
          cache_pool_ != nullptr) {
        if (auto cap_slot = SequenceCachePool::ResourcePoolAccess::
                try_acquire_checkpoint_capture_slot(
                    *cache_pool_, pt.groups[fixed_group_idx_].group_id);
            cap_slot.has_value()) {
          pt.groups[fixed_group_idx_].capture_fixed_slot = cap_slot;
          pt.groups[fixed_group_idx_].capture_checkpoint_position =
              pt.known_branch_point;
          prow.checkpoint_capture_slot = cap_slot;
          prow.checkpoint_capture_position = *pt.known_branch_point;
        }
      }
      prow.base_cache = pt.base_cache;
      prow.base_retained_logits_slot = pt.base_retained_logits_slot;
      prow.base_retained_logits_binding =
          make_logits_binding(pt.base_retained_logits_slot);
      prow.private_state.backing_id = pt.backing_id;
      prow.private_state.storage_generation = pt.assigned_storage_generation;
      prow.private_state.reserved_tokens = pt.reserved_seq_tokens;
      prow.private_state.kv_block_tokens = kv_block_tokens_;
      prow.private_state.prefill_route = pt.prefill_route;
      if (pt.backing_slot_idx.has_value()) {
        prow.private_state.owners = backing_slots_[*pt.backing_slot_idx].owners;
      }
      if (primary_paged_group_idx_ < pt.groups.size()) {
        prow.private_state.read_prefix_blocks =
            pt.groups[primary_paged_group_idx_].read_pages.view();
        prow.private_state.write_blocks =
            pt.groups[primary_paged_group_idx_].write_pages.view();
      }
      const std::size_t prow_idx = sub.rows.size();
      prow.private_state.physical_groups = bind_row_physical_groups_locked(
          sub, pt,
          RowBindingQuery{.row_idx = prow_idx,
                          .phase = BatchRowPhase::kPrefillChunk,
                          .start_position = pt.processed_position,
                          .padded_tokens = take});
      if (prepared_model_ != nullptr) {
        prow.private_state.cache_planes = prepared_model_->cache_planes();
      }
      prow.private_state.pending_copies = pt.pending_copies.view();
      prow.private_state.retained_logits_slot = pt.private_retained_logits_slot;
      prow.private_state.retained_logits_binding =
          make_logits_binding(pt.private_retained_logits_slot);
      prow.handoff_lease = handoff_lease;

      sub.rows.push_back(prow);
      sub.row_turn_indices.push_back(idx);
      sub.row_reserved_handoffs.push_back(reserved_handoffs);
      BatchRowOutcome poutcome{};
      poutcome.turn_id = pt.turn_id;
      poutcome.slot_index = pt.worker_slot;
      poutcome.intact_checkpoint_position = pt.processed_position;
      poutcome.owner_deltas = row_deltas_span_locked(sub, prow_idx);
      poutcome.owner_delta_count = 0;
      sub.outcomes.push_back(poutcome);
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
    std::uint32_t valid = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(remaining, chunk_cap));
    if (pt.known_branch_point.has_value() &&
        *pt.known_branch_point > pt.processed_position &&
        *pt.known_branch_point < pt.prompt_tokens.size()) {
      const std::uint64_t to_bp =
          *pt.known_branch_point - pt.processed_position;
      valid = static_cast<std::uint32_t>(std::min<std::uint64_t>(valid, to_bp));
    }
    valid = fit_sliding_group_chunk_locked(
        pt, SlidingChunkQuery{.start_position = pt.processed_position,
                              .desired_valid = valid});
    if (valid == 0) {
      continue;
    }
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
    sub.is_provisional_lookahead = false;
    sub.selected_id_placement.reset();
    sub.producer_selected_id_placement.reset();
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
    prow.prefill_route = pt.prefill_route;
    if (pt.known_branch_point.has_value() &&
        pt.processed_position + valid == *pt.known_branch_point &&
        fixed_group_idx_ < pt.groups.size() &&
        !pt.groups[fixed_group_idx_].capture_fixed_slot.has_value() &&
        cache_pool_ != nullptr) {
      if (auto cap_slot = SequenceCachePool::ResourcePoolAccess::
              try_acquire_checkpoint_capture_slot(
                  *cache_pool_, pt.groups[fixed_group_idx_].group_id);
          cap_slot.has_value()) {
        pt.groups[fixed_group_idx_].capture_fixed_slot = cap_slot;
        pt.groups[fixed_group_idx_].capture_checkpoint_position =
            pt.known_branch_point;
        prow.checkpoint_capture_slot = cap_slot;
        prow.checkpoint_capture_position = *pt.known_branch_point;
      }
    }
    prow.base_cache = pt.base_cache;
    prow.base_retained_logits_slot = pt.base_retained_logits_slot;
    prow.base_retained_logits_binding =
        make_logits_binding(pt.base_retained_logits_slot);
    prow.private_state.backing_id = pt.backing_id;
    prow.private_state.storage_generation = pt.assigned_storage_generation;
    prow.private_state.reserved_tokens = pt.reserved_seq_tokens;
    prow.private_state.kv_block_tokens = kv_block_tokens_;
    prow.private_state.prefill_route = pt.prefill_route;
    if (pt.backing_slot_idx.has_value()) {
      prow.private_state.owners = backing_slots_[*pt.backing_slot_idx].owners;
    }
    if (primary_paged_group_idx_ < pt.groups.size()) {
      prow.private_state.read_prefix_blocks =
          pt.groups[primary_paged_group_idx_].read_pages.view();
      prow.private_state.write_blocks =
          pt.groups[primary_paged_group_idx_].write_pages.view();
    }
    prow.private_state.physical_groups = bind_row_physical_groups_locked(
        sub, pt,
        RowBindingQuery{.row_idx = 0,
                        .phase = BatchRowPhase::kPrefillChunk,
                        .start_position = pt.processed_position,
                        .padded_tokens = padded});
    if (prepared_model_ != nullptr) {
      prow.private_state.cache_planes = prepared_model_->cache_planes();
    }
    prow.private_state.pending_copies = pt.pending_copies.view();
    prow.private_state.retained_logits_slot = pt.private_retained_logits_slot;
    prow.private_state.retained_logits_binding =
        make_logits_binding(pt.private_retained_logits_slot);
    prow.handoff_lease = handoff_lease;

    sub.rows.push_back(prow);
    sub.row_turn_indices.push_back(idx);
    sub.row_reserved_handoffs.push_back(reserved_handoffs);
    BatchRowOutcome poutcome{};
    poutcome.turn_id = pt.turn_id;
    poutcome.slot_index = pt.worker_slot;
    poutcome.intact_checkpoint_position = pt.processed_position;
    poutcome.owner_deltas = row_deltas_span_locked(sub, 0);
    poutcome.owner_delta_count = 0;
    sub.outcomes.push_back(poutcome);

    prefill_rr_cursor_ = (idx + 1) % n;
    prompt_due_before_next_round_ = false;
    return true;
  }
  return false;
}

bool HostScheduler::try_build_decode_lookahead_locked(std::uint32_t sub_slot) {
  if (!decode_lookahead_plan_eligible_ || !waiting_.empty()) {
    return false;
  }

  // Only offer the extra lookahead slot during a single-request decode run
  // with no competing active turns.
  std::optional<std::uint32_t> cand_idx;
  for (std::uint32_t i = 0; i < turns_.size(); ++i) {
    const ActiveTurn& t = *turns_[i];
    if (!t.active || t.cancelled || t.stage == TurnStage::kTerminal) {
      continue;
    }
    if (cand_idx.has_value()) {
      return false;
    }
    cand_idx = i;
  }
  if (!cand_idx.has_value()) {
    return false;
  }

  ActiveTurn& turn = *turns_[*cand_idx];
  if (turn.stage != TurnStage::kInFlight || !turn.has_in_flight ||
      !turn.current_is_lookahead_eligible_decode ||
      turn.lookahead_refused_for_current ||
      turn.provisional.state != ProvisionalState::kNone ||
      !turn.current_selected_id_placement.has_value()) {
    return false;
  }

  // Ensure another prediction fits the request's output allowance and model/
  // storage context limits (`delivered + 1` is the in-flight producer;
  // `delivered + 2` is this provisional successor).
  if (static_cast<std::uint64_t>(turn.delivered_token_count) + 2ULL >
      static_cast<std::uint64_t>(turn.max_output_tokens)) {
    return false;
  }
  const std::uint64_t next_pos = turn.current_start_position + 1ULL;
  if (next_pos + 1ULL > spec_.max_context_tokens) {
    return false;
  }
  if (model_ != nullptr && model_->max_context > 0 &&
      next_pos + 1ULL > model_->max_context) {
    return false;
  }

  // Backpressure: do not extend the provisional chain when the output queue
  // has no free capacity.
  if (turn.output_ring_used != nullptr && turn.output_ring_capacity > 0 &&
      turn.output_ring_used->load(std::memory_order_acquire) >=
          turn.output_ring_capacity) {
    return false;
  }

  // Verify the turn's private page tables already cover `next_pos` without
  // requiring any runtime allocation. Full-history group eligibility was
  // established once in `decode_lookahead_plan_eligible_`.
  for (const GroupTurnState& grp : turn.groups) {
    const std::uint32_t pt = std::max<std::uint32_t>(1U, grp.page_tokens);
    const std::uint64_t req_pages = (next_pos + 1ULL + pt - 1ULL) / pt;
    const std::uint64_t avail_pages =
        grp.first_logical_page + grp.page_table.size();
    if (req_pages > avail_pages) {
      return false;
    }
  }

  if (!overlap_permitted_locked(runtime::ExecutionPhase::kDecode,
                                runtime::ExecutionTarget::kMetal)) {
    return false;
  }

  const std::uint32_t producer_sid = *turn.current_selected_id_placement;
  if (producer_sid >= placements_.size() ||
      placements_[producer_sid].reader_tag != 0) {
    return false;
  }

  const runtime::PhaseSchedule* schedule =
      load_plan_ != nullptr ? &load_plan_->decode_schedule() : nullptr;
  const std::uint64_t lease_tag = next_lease_tag_++;
  scratch_lease_indices_.clear();
  scratch_leases_.clear();
  const LeaseTagFilter filter{
      .owner_tag = lease_tag, .allowed_a = lease_tag, .allowed_b = 0};
  if (!acquire_phase_leases_locked(
          runtime::ExecutionPhase::kDecode, runtime::ExecutionTarget::kMetal,
          schedule, filter, scratch_lease_indices_, scratch_leases_,
          /*optional_if_none=*/false) ||
      !acquire_phase_leases_locked(runtime::ExecutionPhase::kProjectAndSample,
                                   runtime::ExecutionTarget::kMetal, schedule,
                                   filter, scratch_lease_indices_,
                                   scratch_leases_,
                                   /*optional_if_none=*/false)) {
    release_lease_tag_locked(lease_tag);
    return false;
  }

  std::optional<std::uint32_t> succ_sid;
  for (const std::uint32_t p_idx : scratch_lease_indices_) {
    const BatchScratchLease& l = placements_[p_idx].lease;
    if (l.phase == runtime::ExecutionPhase::kProjectAndSample &&
        l.role == runtime::ScratchBufferRole::kPrediction) {
      succ_sid = p_idx;
      break;
    }
  }
  if (!succ_sid.has_value() || *succ_sid == producer_sid ||
      scratch_leases_.size() >= scratch_leases_.capacity()) {
    release_lease_tag_locked(lease_tag);
    return false;
  }

  // Attach the reader lease on the producer's selected-ID placement and expose
  // it in `scratch_leases` so the executor validates and reads it through the
  // successor's completion.
  placements_[producer_sid].reader_tag = lease_tag;
  scratch_leases_.push_back(placements_[producer_sid].lease);

  const std::uint32_t next_view = 1U - turn.current_page_table_view;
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
  sub.phase = runtime::ExecutionPhase::kDecode;
  sub.is_provisional_lookahead = true;
  sub.selected_id_placement = succ_sid;
  sub.producer_selected_id_placement = producer_sid;
  sub.lease_owner_tag = lease_tag;
  sub.total_valid_tokens = 1;
  sub.total_padded_tokens = 1;

  BatchRow row{};
  row.turn_id = turn.turn_id;
  row.slot_index = turn.worker_slot;
  row.page_table_view = next_view;
  row.phase = BatchRowPhase::kDecodeStep;
  row.input_tokens = {};
  row.start_position = next_pos;
  row.valid_tokens = 1;
  row.padded_tokens = 1;
  row.sample_next_token = true;
  row.sampling = turn.sampling_policy;
  row.sampling.generation_index = turn.generation_index + 1ULL;
  row.uses_metal_fallback = turn.using_metal_fallback;
  row.prefill_route = turn.prefill_route;
  row.base_cache = turn.base_cache;
  row.base_retained_logits_slot = turn.base_retained_logits_slot;
  row.base_retained_logits_binding =
      make_logits_binding(turn.base_retained_logits_slot);
  row.lookahead_input = DecodeLookaheadInput{
      .producer_submission_id = turn.current_submission_id,
      .producer_row_index = 0U,
      .selected_id_lease = placements_[producer_sid].lease,
  };
  row.private_state.backing_id = turn.backing_id;
  row.private_state.storage_generation = turn.assigned_storage_generation;
  row.private_state.reserved_tokens = turn.reserved_seq_tokens;
  row.private_state.kv_block_tokens = kv_block_tokens_;
  row.private_state.prefill_route = turn.prefill_route;
  if (turn.backing_slot_idx.has_value()) {
    row.private_state.owners = backing_slots_[*turn.backing_slot_idx].owners;
  }
  if (primary_paged_group_idx_ < turn.groups.size()) {
    row.private_state.read_prefix_blocks =
        turn.groups[primary_paged_group_idx_].read_pages.view();
    row.private_state.write_blocks =
        turn.groups[primary_paged_group_idx_].write_pages.view();
  }
  row.private_state.physical_groups = bind_row_physical_groups_locked(
      sub, turn,
      RowBindingQuery{.row_idx = 0,
                      .phase = BatchRowPhase::kDecodeStep,
                      .start_position = next_pos,
                      .padded_tokens = 1U});
  if (prepared_model_ != nullptr) {
    row.private_state.cache_planes = prepared_model_->cache_planes();
  }
  row.private_state.pending_copies = {};
  // Provisional steps must not overwrite the producer's retained logits slot.
  row.private_state.retained_logits_slot.reset();
  row.private_state.retained_logits_binding.reset();

  sub.rows.push_back(row);
  sub.row_turn_indices.push_back(*cand_idx);
  sub.row_reserved_handoffs.push_back(ReservedRowHandoffs{});
  BatchRowOutcome outcome{};
  outcome.turn_id = turn.turn_id;
  outcome.slot_index = turn.worker_slot;
  outcome.intact_checkpoint_position = next_pos;
  outcome.owner_deltas = row_deltas_span_locked(sub, 0);
  outcome.owner_delta_count = 0;
  sub.outcomes.push_back(outcome);
  return true;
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
  if (!built && decode_lookahead_plan_eligible_) {
    built = try_build_decode_lookahead_locked(sub_slot);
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
  if (sub.is_provisional_lookahead) {
    ActiveTurn& t = *turns_[sub.row_turn_indices[0]];
    t.provisional = ProvisionalDecode{};
    t.provisional.state = ProvisionalState::kInFlight;
    t.provisional.submission_id = sub.submission_id;
    t.provisional.start_position = sub.rows[0].start_position;
    t.provisional.generation_index = sub.rows[0].sampling.generation_index;
    t.provisional.page_table_view = sub.rows[0].page_table_view;
    t.provisional.selected_id_placement = sub.selected_id_placement;
  } else if (sub.phase == runtime::ExecutionPhase::kDecode &&
             sub.target == runtime::ExecutionTarget::kMetal &&
             sub.rows.size() == 1U &&
             sub.rows[0].phase == BatchRowPhase::kDecodeStep) {
    ActiveTurn& t = *turns_[sub.row_turn_indices[0]];
    t.current_submission_id = sub.submission_id;
    t.current_start_position = sub.rows[0].start_position;
    t.current_page_table_view = sub.rows[0].page_table_view;
    t.current_selected_id_placement = sub.selected_id_placement;
    t.current_is_lookahead_eligible_decode =
        decode_lookahead_plan_eligible_ &&
        sub.selected_id_placement.has_value() && t.pending_copies.empty() &&
        t.provisional.state == ProvisionalState::kNone;
    t.lookahead_refused_for_current = false;
  } else {
    for (const std::uint32_t idx : sub.row_turn_indices) {
      ActiveTurn& t = *turns_[idx];
      t.current_is_lookahead_eligible_decode = false;
      t.current_selected_id_placement.reset();
    }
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

  if (sub.is_provisional_lookahead) {
    if (!sub.row_turn_indices.empty()) {
      ActiveTurn& turn = *turns_[sub.row_turn_indices[0]];
      if (turn.provisional.state == ProvisionalState::kInFlight &&
          turn.provisional.submission_id == sub.submission_id) {
        turn.provisional = ProvisionalDecode{};
        turn.lookahead_refused_for_current = true;
        if (turn.stage == TurnStage::kDrainingProvisional) {
          turn.stage = TurnStage::kTerminal;
          turn.terminal_pending = true;
          turn.worker_cv.notify_one();
        }
      }
    }
    sub.is_provisional_lookahead = false;
    sub.in_use = false;
    if (in_flight_submissions_ > 0) {
      --in_flight_submissions_;
    }
    return;
  }

  for (std::size_t r = 0; r < sub.row_turn_indices.size(); ++r) {
    ActiveTurn& turn = *turns_[sub.row_turn_indices[r]];
    turn.has_in_flight = false;
    turn.current_is_lookahead_eligible_decode = false;
    turn.current_selected_id_placement.reset();
    retire_turn_handoff_locked(turn);
    if (turn.cancelled) {
      if (turn.provisional.state == ProvisionalState::kInFlight) {
        turn.stage = TurnStage::kDrainingProvisional;
      } else {
        turn.provisional = ProvisionalDecode{};
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
        turn.worker_cv.notify_one();
      }
    } else {
      turn.terminal_failed = true;
      turn.error_code = err.code;
      turn.error_retryability = err.retryability;
      copy_detail(err.detail.view(), turn.error_detail_buf,
                  turn.error_detail_len);
      if (turn.provisional.state == ProvisionalState::kInFlight) {
        turn.stage = TurnStage::kDrainingProvisional;
      } else {
        turn.provisional = ProvisionalDecode{};
        turn.stage = TurnStage::kTerminal;
        turn.terminal_pending = true;
        turn.worker_cv.notify_one();
      }
    }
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

      // If this submission is still the turn's unpromoted provisional
      // successor, never deliver or advance state directly: discard if
      // draining/cancelled, otherwise buffer for ordered retirement on
      // producer completion + worker continue.
      if (turn.provisional.state == ProvisionalState::kInFlight &&
          turn.provisional.submission_id == sub.submission_id) {
        if (turn.stage == TurnStage::kDrainingProvisional) {
          turn.provisional = ProvisionalDecode{};
          turn.stage = TurnStage::kTerminal;
          turn.terminal_pending = true;
          turn.worker_cv.notify_one();
        } else if (turn.cancelled) {
          turn.provisional = ProvisionalDecode{};
        } else {
          ProvisionalDecode& pd = turn.provisional;
          pd.state = ProvisionalState::kCompletedBuffered;
          pd.completed_ok = sub.completed_ok;
          pd.row_has_error = out.has_error;
          pd.error_code =
              out.has_error ? out.error_code : sub.completion_error_code;
          pd.error_retryability = out.has_error ? out.error_retryability
                                                : sub.completion_retryability;
          const std::string_view row_detail =
              (r < sub.row_error_buffers.size())
                  ? sub.row_error_buffers[r].view()
                  : std::string_view{};
          const std::string_view err_msg =
              !row_detail.empty()
                  ? row_detail
                  : (!sub_detail.empty() ? sub_detail
                                         : "batch execution failed");
          copy_detail(err_msg, pd.error_detail_buf, pd.error_detail_len);
          pd.consumed_tokens = out.consumed_tokens;
          pd.state_confirmed = out.state_confirmed;
          pd.produced_token = out.produced_token;
          pd.sampled_token_id = out.sampled_token_id;
          pd.sampled_token_processed = out.sampled_token_processed;
          pd.storage_generation = out.storage_generation;
        }
        continue;
      }

      turn.has_in_flight = false;
      turn.current_is_lookahead_eligible_decode = false;
      turn.current_selected_id_placement.reset();

      if (turn.cancelled) {
        retire_turn_handoff_locked(turn);
        if (turn.provisional.state == ProvisionalState::kInFlight) {
          turn.stage = TurnStage::kDrainingProvisional;
        } else {
          turn.provisional = ProvisionalDecode{};
          turn.stage = TurnStage::kTerminal;
          turn.terminal_pending = true;
          turn.worker_cv.notify_one();
        }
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
          turn.prefill_route = PrefillHandoffRoute::kMetal;
          turn.stage = TurnStage::kReadyForPrefill;
          continue;
        }

        retire_turn_handoff_locked(turn);
        turn.terminal_failed = true;
        turn.error_code = err_code;
        turn.error_retryability = err_retry;
        copy_detail(err_msg, turn.error_detail_buf, turn.error_detail_len);
        if (turn.provisional.state == ProvisionalState::kInFlight) {
          turn.stage = TurnStage::kDrainingProvisional;
        } else {
          turn.provisional = ProvisionalDecode{};
          turn.stage = TurnStage::kTerminal;
          turn.terminal_pending = true;
          turn.worker_cv.notify_one();
        }
        continue;
      }

      // Row succeeded: advance once by backend-confirmed consumed inputs and
      // apply independent owner deltas only (zero per-token owner loops).
      if (row.phase == BatchRowPhase::kPrefillChunk) {
        if (out.consumed_tokens > row.valid_tokens ||
            (row.valid_tokens > 0 && out.consumed_tokens == 0)) {
          retire_turn_handoff_locked(turn);
          set_turn_error_locked(
              turn, ErrorCode::kInconsistent, Retryability::kPermanent,
              "prefill outcome reported invalid consumed_tokens");
          turn.worker_cv.notify_one();
          continue;
        }
        turn.processed_position = row.start_position + out.consumed_tokens;
        turn.pending_copies.clear();
        retire_passed_sliding_pages_locked(turn);
        if (out.state_confirmed && !turn.state_poisoned) {
          if (out.storage_generation != 0) {
            turn.confirmed_storage_generation = out.storage_generation;
          }
          turn.has_confirmed_owners = true;
          if (row.checkpoint_capture_slot.has_value() &&
              row.checkpoint_capture_position > 0 &&
              fixed_group_idx_ < turn.groups.size()) {
            turn.groups[fixed_group_idx_].capture_confirmed = true;
          }
          if (out.owner_delta_count > 0) {
            apply_owner_deltas_locked(turn, out);
          }
        } else {
          turn.state_poisoned = true;
          turn.has_confirmed_owners = false;
          turn.confirmed_storage_generation = 0;
          if (fixed_group_idx_ < turn.groups.size()) {
            turn.groups[fixed_group_idx_].capture_confirmed = false;
          }
        }
        turn.last_has_next_token_logits = false;
        turn.confirmed_retained_logits_slot.reset();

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
#ifdef METALLM_DIAGNOSTICS
        if (out.consumed_tokens != 0) {
          set_turn_error_locked(
              turn, ErrorCode::kInconsistent, Retryability::kPermanent,
              "projection step must consume zero input tokens");
          turn.worker_cv.notify_one();
          continue;
        }
#endif
        if (out.sampled_token_processed) {
          turn.processed_position = row.start_position + 1ULL;
          if (!out.state_confirmed) {
            turn.state_poisoned = true;
          }
        }
        if (turn.state_poisoned) {
          turn.has_confirmed_owners = false;
          turn.confirmed_storage_generation = 0;
          turn.confirmed_retained_logits_slot.reset();
          turn.last_has_next_token_logits = false;
          if (fixed_group_idx_ < turn.groups.size()) {
            turn.groups[fixed_group_idx_].capture_confirmed = false;
          }
        } else {
          if (out.storage_generation != 0) {
            turn.confirmed_storage_generation = out.storage_generation;
          }
          if (out.state_confirmed) {
            turn.has_confirmed_owners = true;
            if (out.owner_delta_count > 0) {
              apply_owner_deltas_locked(turn, out);
            }
          }
          turn.confirmed_retained_logits_slot = confirmed_prediction(row, out);
          turn.last_has_next_token_logits =
              turn.confirmed_retained_logits_slot.has_value();
        }
        ++turn.delivered_token_count;
        turn.pending_token_id = out.sampled_token_id;
        turn.pending_token_processed = out.sampled_token_processed;
        turn.token_ready_pending = true;
        turn.stage = TurnStage::kWaitingWorkerAck;
        turn.worker_cv.notify_one();
      } else {  // kDecodeStep
        if (!out.produced_token) {
          turn.terminal_failed = true;
          turn.error_code = ErrorCode::kInconsistent;
          turn.error_retryability = Retryability::kPermanent;
          copy_detail("decode step completed without a token",
                      turn.error_detail_buf, turn.error_detail_len);
          if (turn.provisional.state == ProvisionalState::kInFlight) {
            turn.stage = TurnStage::kDrainingProvisional;
          } else {
            turn.provisional = ProvisionalDecode{};
            turn.stage = TurnStage::kTerminal;
            turn.terminal_pending = true;
            turn.worker_cv.notify_one();
          }
          continue;
        }
#ifdef METALLM_DIAGNOSTICS
        if (out.consumed_tokens != 1U) {
          turn.terminal_failed = true;
          turn.error_code = ErrorCode::kInconsistent;
          turn.error_retryability = Retryability::kPermanent;
          copy_detail("decode step must consume exactly one input token",
                      turn.error_detail_buf, turn.error_detail_len);
          if (turn.provisional.state == ProvisionalState::kInFlight) {
            turn.stage = TurnStage::kDrainingProvisional;
          } else {
            turn.provisional = ProvisionalDecode{};
            turn.stage = TurnStage::kTerminal;
            turn.terminal_pending = true;
            turn.worker_cv.notify_one();
          }
          continue;
        }
#endif
        turn.processed_position = row.start_position + 1ULL +
                                  (out.sampled_token_processed ? 1ULL : 0ULL);
        turn.pending_copies.clear();
        retire_passed_sliding_pages_locked(turn);
        if (out.state_confirmed && !turn.state_poisoned) {
          if (out.storage_generation != 0) {
            turn.confirmed_storage_generation = out.storage_generation;
          }
          turn.has_confirmed_owners = true;
          if (out.owner_delta_count > 0) {
            apply_owner_deltas_locked(turn, out);
          }
        } else {
          turn.state_poisoned = true;
          turn.has_confirmed_owners = false;
          turn.confirmed_storage_generation = 0;
          if (fixed_group_idx_ < turn.groups.size()) {
            turn.groups[fixed_group_idx_].capture_confirmed = false;
          }
        }
        turn.confirmed_retained_logits_slot =
            turn.state_poisoned ? std::nullopt : confirmed_prediction(row, out);
        turn.last_has_next_token_logits =
            turn.confirmed_retained_logits_slot.has_value();
        ++turn.delivered_token_count;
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
    sub.is_provisional_lookahead = false;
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
          BatchSubmissionKey{.slot = sub_slot, .id = sub_id}, sub.outcomes,
          /*policy_prevalidated=*/true);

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
