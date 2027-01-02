#include "metallm/runtime/planner.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "metallm/inference/host_storage.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "runtime/planning/planning_internal.hpp"

namespace metallm::runtime {

using internal::align_up;
using internal::checked_add;
using internal::checked_mul;
using internal::JsonValue;

struct LoadPlan::Data {
  models::ArtifactId artifact;
  models::ModelSelection selection;
  WorkloadSettings settings;
  std::string execution_plan_id;
  std::string implementation_id;
  std::uint32_t implementation_version = 0;
  std::string backend_compatibility_key;
  std::uint64_t device_registry_id = 0;
  ExecutionRequirements requirements;
  std::vector<StateOwnerRange> state_owner_ranges;
  CachePoolGeometry cache_geometry;
  RetainedLogitsPoolSpec retained_logits_pool;
  PreparedStateLayout state_layout;
  std::shared_ptr<const PhaseSchedule> prefill_schedule;
  std::shared_ptr<const PhaseSchedule> resumed_prefill_schedule;
  std::shared_ptr<const PhaseSchedule> fallback_prefill_schedule;
  std::shared_ptr<const PhaseSchedule> decode_schedule;
  MappedWeightPlan mapped_source_weights;
  ScratchLayoutPlan scratch_layout;
  std::vector<TransformAssetBinding> transform_assets;
  std::vector<std::string> program_assets;
  PrefillPlacementPreview prefill_preview;
  std::optional<AnePrefillCapability> ane_capability;
  DecodeLookaheadPlan decode_lookahead;
  MemoryEstimate estimate;
  std::optional<tokenizer::TokenizerResourceRequirements> tokenizer_resources;
  inference::HostStorageSpec host_storage_spec;
  inference::HostStorageRequirements host_storage_requirements;
  inference::SessionStorageSpec session_storage_spec;
  inference::SessionStorageRequirements session_storage_requirements;
  std::uint32_t max_sequences = 0;
  std::uint64_t max_context_tokens = 0;
};

namespace {

bool is_power_of_two(std::uint64_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

std::optional<std::uint64_t> checked_ceil_div(std::uint64_t numerator,
                                              std::uint64_t denominator) {
  if (denominator == 0) {
    return std::nullopt;
  }
  if (numerator == 0) {
    return 0;
  }
  return (numerator - 1) / denominator + 1;
}

std::optional<std::uint64_t> checked_steady(const MemoryEstimate& estimate) {
  auto steady =
      checked_add(estimate.source_weight_bytes, estimate.derived_weight_bytes);
  steady = steady ? checked_add(*steady, estimate.state_bytes) : std::nullopt;
  steady = steady ? checked_add(*steady, estimate.scratch_bytes) : std::nullopt;
  steady = steady ? checked_add(*steady, estimate.cache_transfer_bytes)
                  : std::nullopt;
  steady =
      steady ? checked_add(*steady, estimate.ane_weight_bytes) : std::nullopt;
  steady =
      steady ? checked_add(*steady, estimate.ane_scratch_bytes) : std::nullopt;
  steady = steady ? checked_add(*steady, estimate.host_overhead_bytes)
                  : std::nullopt;
  return steady;
}

std::int64_t saturating_signed_delta(std::uint64_t selected,
                                     std::uint64_t baseline) {
  if (selected >= baseline) {
    const std::uint64_t diff = selected - baseline;
    return diff > static_cast<std::uint64_t>(
                      std::numeric_limits<std::int64_t>::max())
               ? std::numeric_limits<std::int64_t>::max()
               : static_cast<std::int64_t>(diff);
  }
  const std::uint64_t diff = baseline - selected;
  return diff > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max())
             ? std::numeric_limits<std::int64_t>::min()
             : -static_cast<std::int64_t>(diff);
}

bool retention_matches_spec(const models::StateSpec& spec,
                            const StateRequirement& req) {
  if (std::holds_alternative<models::FullHistoryKvState>(spec.geometry)) {
    const auto* full = std::get_if<FullHistoryStateAllocation>(&req.retention);
    return full != nullptr && full->block_tokens > 0 &&
           full->bytes_per_block > 0;
  }
  if (const auto* comp =
          std::get_if<models::CompressedHistoryState>(&spec.geometry)) {
    const auto* full = std::get_if<FullHistoryStateAllocation>(&req.retention);
    const std::uint32_t ratio =
        std::max<std::uint32_t>(1U, comp->compress_ratio);
    return full != nullptr && full->block_tokens >= ratio &&
           (full->block_tokens % ratio) == 0U && full->bytes_per_block > 0;
  }
  if (const auto* win_spec =
          std::get_if<models::SlidingWindowKvState>(&spec.geometry)) {
    const auto* win_req =
        std::get_if<WindowBoundedStateAllocation>(&req.retention);
    return win_req != nullptr && win_req->block_tokens > 0 &&
           win_req->bytes_per_block > 0 &&
           win_req->window_tokens >= win_spec->window_tokens &&
           win_req->window_tokens > 0;
  }
  if (const auto* fixed_spec =
          std::get_if<models::FixedTensorState>(&spec.geometry)) {
    const auto* fixed_req =
        std::get_if<FixedSizeStateAllocation>(&req.retention);
    if (fixed_req == nullptr) {
      return false;
    }
    const bool has_zero_dim =
        std::any_of(fixed_spec->shape.begin(), fixed_spec->shape.end(),
                    [](std::uint64_t dim) { return dim == 0; });
    return has_zero_dim || fixed_req->bytes > 0;
  }
  return false;
}

std::optional<std::uint64_t> compute_state_owner_bytes(
    const StateRequirement& req, std::uint64_t context_tokens) {
  std::optional<std::uint64_t> payload;
  if (const auto* full =
          std::get_if<FullHistoryStateAllocation>(&req.retention)) {
    const auto blocks = checked_ceil_div(context_tokens, full->block_tokens);
    payload =
        blocks ? checked_mul(*blocks, full->bytes_per_block) : std::nullopt;
  } else if (const auto* win =
                 std::get_if<WindowBoundedStateAllocation>(&req.retention)) {
    const auto blocks =
        checked_peak_window_pages(context_tokens, win->window_tokens,
                                  win->overlap_tokens, win->block_tokens);
    payload =
        blocks ? checked_mul(*blocks, win->bytes_per_block) : std::nullopt;
  } else if (const auto* fixed =
                 std::get_if<FixedSizeStateAllocation>(&req.retention)) {
    payload = fixed->bytes;
  }
  if (!payload) {
    return std::nullopt;
  }
  const auto aligned_payload = align_up(*payload, req.alignment);
  if (!aligned_payload) {
    return std::nullopt;
  }
  const auto with_metadata =
      checked_add(*aligned_payload, req.fixed_metadata_bytes);
  if (!with_metadata) {
    return std::nullopt;
  }
  // Round per-sequence stride up to `req.alignment` so every sequence's
  // payload at `offset + seq * per_sequence_bytes` satisfies `req.alignment`.
  return align_up(*with_metadata, req.alignment);
}

bool validate_tensor_view(const models::TensorBinding& binding,
                          const TensorDescriptor& desc) {
  if (!binding.view.has_value()) {
    return true;
  }
  if (const auto* slice =
          std::get_if<models::ContiguousSliceView>(&*binding.view)) {
    if (slice->offsets.size() != desc.dims.size() ||
        slice->extents.size() != desc.dims.size()) {
      return false;
    }
    if (!binding.logical_shape.empty() &&
        binding.logical_shape != slice->extents) {
      return false;
    }
    for (std::size_t i = 0; i < desc.dims.size(); ++i) {
      if (slice->extents[i] == 0 ||
          !internal::range_within(slice->offsets[i], slice->extents[i],
                                  desc.dims[i])) {
        return false;
      }
    }
    return true;
  }
  if (const auto* interleaved =
          std::get_if<models::InterleavedBlockView>(&*binding.view)) {
    if (interleaved->axis >= desc.dims.size() ||
        interleaved->block_count == 0 || interleaved->block_extent == 0 ||
        interleaved->block_stride == 0) {
      return false;
    }
    const auto block_end =
        checked_add(interleaved->initial_offset, interleaved->block_extent);
    if (!block_end || *block_end > interleaved->block_stride) {
      return false;
    }
    const auto last_offset =
        checked_mul(interleaved->block_count - 1, interleaved->block_stride);
    const auto max_end =
        last_offset ? checked_add(*last_offset, *block_end) : std::nullopt;
    if (!max_end || *max_end > desc.dims[interleaved->axis]) {
      return false;
    }
    const auto logical_axis =
        checked_mul(interleaved->block_count, interleaved->block_extent);
    if (!logical_axis) {
      return false;
    }
    if (!binding.logical_shape.empty()) {
      if (binding.logical_shape.size() != desc.dims.size()) {
        return false;
      }
      for (std::size_t d = 0; d < desc.dims.size(); ++d) {
        const std::uint64_t expected =
            (d == interleaved->axis) ? *logical_axis : desc.dims[d];
        if (binding.logical_shape[d] != expected) {
          return false;
        }
      }
    }
    return true;
  }
  return false;
}

Assessment reject(
    Assessment::Status status, std::vector<AssessmentReason> reasons,
    std::optional<MemoryEstimate> estimate = std::nullopt,
    std::optional<PrefillPlacementPreview> prefill_preview = std::nullopt) {
  return Assessment{.status = status,
                    .reasons = std::move(reasons),
                    .estimate = estimate,
                    .prefill_preview = std::move(prefill_preview),
                    .plan = std::nullopt};
}

std::vector<AssessmentReason> validate_settings(
    const models::ResolvedModel& model, const WorkloadSettings& settings) {
  std::vector<AssessmentReason> reasons;
  const auto add = [&](std::string message) {
    reasons.push_back({ErrorCode::kInvalidArgument, std::move(message)});
  };
  if (settings.worker_limit == 0) {
    add("worker limit must be at least 1");
  }
  if (settings.max_batch_tokens == 0) {
    add("batch token limit must be at least 1");
  }
  if (settings.max_context_tokens == 0) {
    add("context length must be at least 1");
  } else if (settings.max_context_tokens > model.max_context) {
    add("context length " + std::to_string(settings.max_context_tokens) +
        " exceeds the model's declared maximum " +
        std::to_string(model.max_context));
  }
  return reasons;
}

bool ane_fresh_qualifies(const AnePrefillCapability& cap,
                         std::vector<std::string>& reasons) {
  bool ok = true;
  if (!cap.full_graph_coverage) {
    ok = false;
    reasons.push_back(
        "ANE prefill does not cover the full graph for this model");
  }
  if (!cap.exports_all_state_to_metal) {
    ok = false;
    reasons.push_back(
        "ANE prefill does not export all physical sequence states to Metal");
  }
  if (!cap.exports_final_normalized_row) {
    ok = false;
    reasons.push_back(
        "ANE prefill does not export the final normalized hidden row to Metal");
  }
  if (!cap.masks_last_chunk_padding) {
    ok = false;
    reasons.push_back(
        "ANE prefill does not mask padding tokens in the final prefill chunk");
  }
  if (cap.max_chunk_tokens == 0) {
    ok = false;
    reasons.push_back("ANE prefill max_chunk_tokens must be positive");
  }
  if (!ok && !cap.ineligibility_reason.empty()) {
    reasons.push_back(cap.ineligibility_reason);
  }
  return ok;
}

struct EstimateInputs {
  std::uint64_t source_weight_bytes = 0;
  std::uint64_t derived_weight_bytes = 0;
  std::uint64_t state_bytes = 0;
  std::uint64_t cache_transfer_bytes = 0;
  std::uint64_t host_overhead_bytes = 0;
  std::uint64_t metal_overhead_bytes = 0;
  std::uint64_t transient_metal_prep_bytes = 0;
};

Result<CacheTransferResourceSpec> plan_cache_transfer_resources(
    const CachePoolGeometry& geometry, const ScratchLayoutPlan& scratch_layout,
    const WorkloadSettings& settings, std::uint32_t effective_sequences,
    const std::optional<AnePrefillCapability>& ane_cap,
    std::uint64_t max_buffer_length) {
  CacheTransferResourceSpec spec{};
  if (geometry.planes.empty() || geometry.physical_groups.empty()) {
    spec.command_slot_count = 0;
    spec.staging_slot_count = 0;
    return spec;
  }

  auto reqs = planning_internal::compute_batch_transfer_requirements(
      geometry, settings, effective_sequences, ane_cap);
  if (!reqs) {
    return std::unexpected(reqs.error());
  }

  spec.command_slot_count = std::clamp<std::uint32_t>(
      std::max<std::uint32_t>(2U, effective_sequences), 2U, 8U);
  spec.max_dispatches_per_slot = reqs->max_dispatches_per_slot;
  spec.plane_descs_per_slot = reqs->plane_descs_per_slot;
  spec.page_table_entries_per_slot = reqs->page_table_entries_per_slot;

  // Sizes match CacheTransferParams (64 B), CachePlaneGpuDesc (48 B), and
  // uint32_t page-table entries (4 B), each 256-byte aligned.
  constexpr std::uint64_t kAlign = 256ULL;
  const auto params_b = align_up(
      static_cast<std::uint64_t>(spec.max_dispatches_per_slot) * 64ULL, kAlign);
  const auto descs_b = align_up(
      static_cast<std::uint64_t>(spec.plane_descs_per_slot) * 48ULL, kAlign);
  const auto pt_b = align_up(
      static_cast<std::uint64_t>(spec.page_table_entries_per_slot) * 4ULL,
      kAlign);
  auto meta_per_slot =
      (params_b && descs_b) ? checked_add(*params_b, *descs_b) : std::nullopt;
  meta_per_slot = (meta_per_slot && pt_b) ? checked_add(*meta_per_slot, *pt_b)
                                          : std::nullopt;
  const auto total_meta =
      meta_per_slot ? checked_mul(*meta_per_slot, spec.command_slot_count)
                    : std::nullopt;
  if (!meta_per_slot || !total_meta) {
    return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                          "cache transfer command metadata overflows");
  }
  spec.command_metadata_bytes_per_slot = *meta_per_slot;
  spec.total_command_metadata_bytes = *total_meta;

  // Inspect planned `ScratchBufferRole::kStaging` arenas (e.g., an ANE staged
  // plan declaring 32 MiB of handoff staging). Reuse them ONLY when every
  // planned staging slot can hold a full legal batch submission (simultaneous
  // paged + fixed + alignment) as well as one padded ANE staged chunk; never
  // accept undersized split slots for a staged ANE route.
  std::uint32_t planned_staging_slots = 0;
  std::uint64_t min_planned_slot_bytes = UINT64_MAX;
  std::uint64_t sum_planned_slot_bytes = 0;
  for (const ScratchPlacement& pl : scratch_layout.placements) {
    if (pl.role == ScratchBufferRole::kStaging && pl.cpu_visible &&
        pl.metal_resident && pl.size_bytes > 0) {
      ++planned_staging_slots;
      min_planned_slot_bytes = std::min(min_planned_slot_bytes, pl.size_bytes);
      const auto next_sum = checked_add(sum_planned_slot_bytes, pl.size_bytes);
      if (!next_sum) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "planned staging total overflows");
      }
      sum_planned_slot_bytes = *next_sum;
    }
  }

  const bool requires_ane_staged_slots =
      geometry.supports_staged_ane_kv && ane_cap.has_value() &&
      !ane_cap->direct_shared_backing && ane_cap->handoff_staging_bytes > 0;
  if (requires_ane_staged_slots &&
      (planned_staging_slots == 0 ||
       min_planned_slot_bytes < reqs->ane_staged_chunk_bytes)) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kResourceExhausted,
        "planned ANE staging slot capacity is smaller than one staged prefill "
        "chunk");
  }

  const std::uint64_t required_slot_bytes = std::max<std::uint64_t>(
      {kAlign, reqs->batch_staging_bytes,
       geometry.supports_staged_ane_kv ? reqs->ane_staged_chunk_bytes : 0ULL});
  const auto aligned_required = align_up(required_slot_bytes, kAlign);
  if (!aligned_required) {
    return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                          "cache staging slot bytes overflow");
  }

  if (planned_staging_slots > 0 &&
      min_planned_slot_bytes >= *aligned_required) {
    spec.uses_planned_scratch_staging = true;
    spec.staging_slot_count = planned_staging_slots;
    spec.staging_bytes_per_slot = min_planned_slot_bytes;
    spec.total_staging_bytes = sum_planned_slot_bytes;
    spec.dedicated_buffer_bytes = spec.total_command_metadata_bytes;
  } else {
    spec.uses_planned_scratch_staging = false;
    spec.staging_slot_count = spec.command_slot_count;
    const auto total_stg =
        checked_mul(*aligned_required, spec.staging_slot_count);
    const auto dedicated =
        total_stg ? checked_add(*total_stg, spec.total_command_metadata_bytes)
                  : std::nullopt;
    if (!total_stg || !dedicated) {
      return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                            "cache transfer buffer bytes overflow");
    }
    spec.staging_bytes_per_slot = *aligned_required;
    spec.total_staging_bytes = *total_stg;
    spec.dedicated_buffer_bytes = *dedicated;
  }

  if (max_buffer_length > 0 &&
      spec.dedicated_buffer_bytes > max_buffer_length) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kResourceExhausted,
        "planned cache transfer buffer exceeds device max_buffer_length");
  }
  return spec;
}

Result<MemoryEstimate> compute_target_estimate(
    const EstimateInputs& base, const ScratchLayoutPlan& scratch_layout,
    const std::optional<AnePrefillCapability>& ane_cap,
    ExecutionTarget selected_fresh, ExecutionTarget selected_resumed) {
  const auto overflow = []() {
    return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                          "byte accounting overflows");
  };

  const bool uses_ane = selected_fresh == ExecutionTarget::kAne ||
                        selected_resumed == ExecutionTarget::kAne;

  // Scratch bytes come directly from the reconciled ScratchLayoutPlan arenas so
  // estimated bytes, layout arenas, and Metal preparation agree byte-for-byte.
  const std::uint64_t metal_scratch = scratch_layout.total_metal_bytes;
  std::uint64_t ane_weight = 0;
  const std::uint64_t ane_scratch =
      uses_ane ? scratch_layout.total_ane_bytes : 0;
  std::uint64_t ane_prep_peak = 0;

  if (uses_ane && ane_cap.has_value()) {
    if (!ane_cap->shares_resident_weights_with_metal) {
      ane_weight = ane_cap->ane_weight_bytes;
    }
    ane_prep_peak = ane_cap->ane_preparation_peak_bytes;
  }

  const auto prep_peak =
      checked_add(base.transient_metal_prep_bytes, ane_prep_peak);
  if (!prep_peak) {
    return overflow();
  }

  auto metal_steady =
      checked_add(base.source_weight_bytes, base.derived_weight_bytes);
  metal_steady = metal_steady ? checked_add(*metal_steady, base.state_bytes)
                              : std::nullopt;
  metal_steady =
      metal_steady ? checked_add(*metal_steady, metal_scratch) : std::nullopt;
  metal_steady = metal_steady
                     ? checked_add(*metal_steady, base.cache_transfer_bytes)
                     : std::nullopt;
  metal_steady = metal_steady
                     ? checked_add(*metal_steady, base.metal_overhead_bytes)
                     : std::nullopt;
  const auto metal_peak =
      metal_steady ? checked_add(*metal_steady, base.transient_metal_prep_bytes)
                   : std::nullopt;
  if (!metal_steady || !metal_peak) {
    return overflow();
  }

  MemoryEstimate est;
  est.source_weight_bytes = base.source_weight_bytes;
  est.derived_weight_bytes = base.derived_weight_bytes;
  est.state_bytes = base.state_bytes;
  est.scratch_bytes = metal_scratch;
  est.cache_transfer_bytes = base.cache_transfer_bytes;
  est.ane_weight_bytes = ane_weight;
  est.ane_scratch_bytes = ane_scratch;
  est.host_overhead_bytes = base.host_overhead_bytes;
  est.preparation_peak_bytes = *prep_peak;
  est.metal_steady_bytes = *metal_steady;
  est.metal_peak_bytes = *metal_peak;

  const auto steady = checked_steady(est);
  const auto peak =
      steady ? checked_add(*steady, est.preparation_peak_bytes) : std::nullopt;
  if (!steady || !peak) {
    return overflow();
  }
  return est;
}

struct PlannedCacheLayout {
  std::vector<StateOwnerRange> ranges;
  CachePoolGeometry geometry;
  std::uint64_t total_state_pool_bytes = 0;
};

// Single checked physical cache capacity & layout calculation used across
// configuration, assessment, load, and turn admission.
// - Resolves aliases once (shared owners are charged once).
// - Separates physical lifetime groups (`PhysicalStateGroup`) from progress
//   groups so global KV, sliding windows, and fixed checkpoints allocate and
//   retire independently.
// - Emits separate token-major K and V planes (`[page, token, head, channel]`)
//   for KV owners, 4:1 (or `compress_ratio`:1) compressed index planes sharing
//   the full-history KV page group, and fixed-size checkpoint planes sized by
//   `effective_sequences + settings.gpu_retained_checkpoint_slots` (never
//   funded by host `max_cache_entries`).
// - Packs `kPrivateGpu` and `kSharedCpuGpu` planes into distinct state pool
//   buffers honoring `alignment` and `device.max_buffer_length`, keeping host
//   VM page alignment separate from logical page length.
Result<PlannedCacheLayout> plan_cache_memory_layout(
    const models::ResolvedModel& model,
    const ExecutionRequirements& requirements, const ShapeEnvelope& shape,
    const DeviceCapabilities& device, const WorkloadSettings& settings,
    bool promote_direct_ane_shared_fp16 = false,
    bool ane_staged_supported = false) {
  const std::uint64_t max_context_tokens = shape.max_context_tokens;
  const std::uint32_t effective_sequences = shape.max_sequences;
  const std::uint64_t max_buffer_length = device.max_buffer_length;

  std::map<std::uint32_t, const models::StateSpec*> specs_by_id;
  for (const models::StateSpec& spec : model.state) {
    specs_by_id[spec.id] = &spec;
  }

  std::map<std::uint32_t, std::vector<std::uint32_t>> aliases_by_owner;
  for (const StateRequirement& req : requirements.state) {
    if (req.alias_of_state_id.has_value()) {
      aliases_by_owner[req.owner_id].push_back(req.state_id);
    }
  }
  for (auto& [owner_id, aliases] : aliases_by_owner) {
    std::sort(aliases.begin(), aliases.end());
  }

  PlannedCacheLayout out;
  out.geometry.logical_page_tokens = kDefaultCachePageTokens;
  out.geometry.vm_page_size = device.page_size;

  // Separate buffer cursors for private GPU vs shared CPU/GPU pools so each
  // Metal buffer is created with one clean storage mode.
  struct BufferCursor {
    std::vector<std::pair<std::uint32_t, std::uint64_t>> finalized_buffers;
    std::uint32_t cur_buffer = 0;
    std::uint64_t cur_offset = 0;
    bool active = false;
  };
  BufferCursor private_cursor;
  BufferCursor shared_cursor;
  std::uint32_t next_buffer_index = 0;

  auto alloc_in_pool =
      [&](CacheStorageAccess access,
          // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
          std::uint64_t bytes, std::uint64_t alignment, std::uint32_t& out_buf,
          std::uint64_t& out_off) -> Result<void> {
    if (bytes == 0) {
      out_buf = 0;
      out_off = 0;
      return {};
    }
    if (max_buffer_length > 0 && bytes > max_buffer_length) {
      return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                            "cache plane exceeds device max_buffer_length");
    }
    BufferCursor& cur = (access == CacheStorageAccess::kSharedCpuGpu)
                            ? shared_cursor
                            : private_cursor;
    if (!cur.active) {
      cur.active = true;
      cur.cur_buffer = next_buffer_index++;
      cur.cur_offset = 0;
    }
    const auto aligned = align_up(cur.cur_offset, alignment);
    const auto end_off = aligned ? checked_add(*aligned, bytes) : std::nullopt;
    if (!aligned || !end_off) {
      return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                            "state pool offset overflows");
    }
    if (max_buffer_length > 0 && *end_off > max_buffer_length &&
        cur.cur_offset > 0) {
      cur.finalized_buffers.emplace_back(cur.cur_buffer, cur.cur_offset);
      cur.cur_buffer = next_buffer_index++;
      cur.cur_offset = bytes;
      out_buf = cur.cur_buffer;
      out_off = 0;
    } else {
      out_buf = cur.cur_buffer;
      out_off = *aligned;
      cur.cur_offset = *end_off;
    }
    return {};
  };

  using GroupKey = std::tuple<CachePhysicalGroupKind, CacheStorageAccess,
                              std::uint32_t, std::uint64_t, std::uint64_t>;
  std::map<GroupKey, std::uint32_t> group_id_by_key;
  bool set_logical_page_tokens = false;
  std::uint32_t owner_idx = 0;

  // Identify the model's full-history KV logical page size first so compressed
  // history index planes (e.g. Qwen4 4:1) co-locate inside the same
  // kFullHistoryPages physical group with `rows_per_page = B / divisor`.
  std::uint32_t full_kv_page_tokens = 0;
  for (const StateRequirement& req : requirements.state) {
    if (req.alias_of_state_id.has_value()) {
      continue;
    }
    const models::StateSpec* spec = specs_by_id.contains(req.state_id)
                                        ? specs_by_id.at(req.state_id)
                                        : nullptr;
    if (spec != nullptr &&
        std::holds_alternative<models::FullHistoryKvState>(spec->geometry)) {
      if (const auto* full =
              std::get_if<FullHistoryStateAllocation>(&req.retention)) {
        if (full->block_tokens > 0) {
          full_kv_page_tokens = full->block_tokens;
          break;
        }
      }
    }
  }

  for (const StateRequirement& req : requirements.state) {
    if (req.alias_of_state_id.has_value()) {
      continue;
    }
    const models::StateSpec* spec = specs_by_id.contains(req.state_id)
                                        ? specs_by_id.at(req.state_id)
                                        : nullptr;
    if (req.attention_tile_tokens > 0 &&
        out.geometry.attention_tile_tokens == 0) {
      out.geometry.attention_tile_tokens = req.attention_tile_tokens;
    }

    const auto per_seq = compute_state_owner_bytes(req, max_context_tokens);
    if (!per_seq) {
      return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                            "state owner byte accounting overflows");
    }

    CachePhysicalGroupKind gkind = CachePhysicalGroupKind::kFullHistoryPages;
    std::uint32_t block_tokens = 0;
    std::uint64_t win_tokens = 0;
    std::uint64_t ovl_tokens = 0;
    std::uint64_t min_live_per_seq = 0;
    std::uint64_t capacity_count = 0;
    std::uint32_t working_slots = 0;
    std::uint32_t retained_slots = 0;
    std::uint64_t block_stride = 0;
    std::uint32_t divisor = 1;

    if (const auto* full =
            std::get_if<FullHistoryStateAllocation>(&req.retention)) {
      gkind = CachePhysicalGroupKind::kFullHistoryPages;
      block_tokens = full->block_tokens;
      block_stride = full->bytes_per_block;
      if (spec != nullptr) {
        if (const auto* comp =
                std::get_if<models::CompressedHistoryState>(&spec->geometry)) {
          divisor = std::max<std::uint32_t>(1U, comp->compress_ratio);
          if (full_kv_page_tokens > block_tokens && block_tokens > 0 &&
              (full_kv_page_tokens % block_tokens) == 0U) {
            const std::uint64_t scale = full_kv_page_tokens / block_tokens;
            const auto scaled = checked_mul(block_stride, scale);
            if (!scaled) {
              return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                    "compressed history page stride overflows");
            }
            block_stride = *scaled;
            block_tokens = full_kv_page_tokens;
          }
        }
      }
      const auto per_seq_blocks =
          checked_ceil_div(max_context_tokens, block_tokens);
      const auto active_blocks =
          per_seq_blocks ? checked_mul(*per_seq_blocks, effective_sequences)
                         : std::nullopt;
      const auto total_blocks =
          active_blocks
              ? checked_add(*active_blocks, settings.extra_paged_cache_pages)
              : std::nullopt;
      if (!per_seq_blocks || !total_blocks ||
          *total_blocks > std::numeric_limits<std::uint32_t>::max()) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "state owner block count overflows");
      }
      min_live_per_seq = *per_seq_blocks;
      capacity_count = *total_blocks;
      if (!set_logical_page_tokens) {
        out.geometry.logical_page_tokens = block_tokens;
        set_logical_page_tokens = true;
      }
    } else if (const auto* win =
                   std::get_if<WindowBoundedStateAllocation>(&req.retention)) {
      gkind = CachePhysicalGroupKind::kSlidingWindowPages;
      block_tokens = win->block_tokens;
      win_tokens = win->window_tokens;
      ovl_tokens = win->overlap_tokens;
      block_stride = win->bytes_per_block;
      const auto per_seq_blocks = checked_peak_window_pages(
          max_context_tokens, win_tokens, ovl_tokens, block_tokens);
      const auto active_blocks =
          per_seq_blocks ? checked_mul(*per_seq_blocks, effective_sequences)
                         : std::nullopt;
      const auto total_blocks =
          active_blocks
              ? checked_add(*active_blocks, settings.extra_paged_cache_pages)
              : std::nullopt;
      if (!per_seq_blocks || !total_blocks ||
          *total_blocks > std::numeric_limits<std::uint32_t>::max()) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "window state owner block count overflows");
      }
      min_live_per_seq = *per_seq_blocks;
      capacity_count = *total_blocks;
      if (!set_logical_page_tokens) {
        out.geometry.logical_page_tokens = block_tokens;
        set_logical_page_tokens = true;
      }
    } else {
      gkind = CachePhysicalGroupKind::kFixedCheckpointSlots;
      block_tokens = 0;
      divisor = 0;
      block_stride = *per_seq;
      min_live_per_seq = 1ULL;
      working_slots = effective_sequences;
      retained_slots = settings.gpu_retained_checkpoint_slots;
      const auto total_slots =
          checked_add(static_cast<std::uint64_t>(working_slots),
                      static_cast<std::uint64_t>(retained_slots));
      if (!total_slots ||
          *total_slots > std::numeric_limits<std::uint32_t>::max()) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "fixed state checkpoint slot count overflows");
      }
      capacity_count = *total_slots;
    }

    const bool is_paged_kv_owner =
        (gkind == CachePhysicalGroupKind::kFullHistoryPages ||
         gkind == CachePhysicalGroupKind::kSlidingWindowPages) &&
        (spec == nullptr ||
         std::holds_alternative<models::FullHistoryKvState>(spec->geometry) ||
         std::holds_alternative<models::SlidingWindowKvState>(spec->geometry));
    const CacheStorageAccess effective_access =
        (promote_direct_ane_shared_fp16 && is_paged_kv_owner &&
         req.encoding == Encoding::kF16)
            ? CacheStorageAccess::kSharedCpuGpu
            : req.storage_access;

    const GroupKey gkey{gkind, effective_access, block_tokens, win_tokens,
                        ovl_tokens};
    auto [git, g_inserted] = group_id_by_key.emplace(
        gkey, static_cast<std::uint32_t>(out.geometry.physical_groups.size()));
    if (g_inserted) {
      PhysicalStateGroup grp{};
      grp.group_id = git->second;
      grp.kind = gkind;
      grp.access = effective_access;
      grp.logical_page_tokens = block_tokens;
      grp.window_tokens = win_tokens;
      grp.overlap_tokens = ovl_tokens;
      grp.min_live_per_sequence = static_cast<std::uint32_t>(min_live_per_seq);
      grp.capacity_count = static_cast<std::uint32_t>(capacity_count);
      grp.working_slot_count = working_slots;
      grp.retained_checkpoint_slot_count = retained_slots;
      grp.bytes_per_page_or_slot = 0;
      grp.total_group_bytes = 0;
      out.geometry.physical_groups.push_back(std::move(grp));
    }
    const std::uint32_t pgroup_id = git->second;
    PhysicalStateGroup& pgroup = out.geometry.physical_groups[pgroup_id];
    pgroup.owner_indices.push_back(owner_idx);

    const std::uint32_t first_plane =
        static_cast<std::uint32_t>(out.geometry.planes.size());
    std::uint32_t owner_buf = 0;
    std::uint64_t owner_off = 0;
    std::uint64_t owner_total_bytes = 0;

    auto emit_plane = [&](CachePlaneSpec plane,
                          std::uint64_t alloc_align) -> Result<void> {
      const auto ptotal =
          checked_mul(plane.page_or_slot_stride_bytes,
                      static_cast<std::uint64_t>(plane.page_or_slot_count));
      if (!ptotal) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "cache plane total bytes overflow");
      }
      plane.total_bytes = *ptotal;
      if (auto ok = alloc_in_pool(plane.access, plane.total_bytes, alloc_align,
                                  plane.buffer_index, plane.base_offset);
          !ok) {
        return std::unexpected(ok.error());
      }
      plane.plane_index =
          static_cast<std::uint32_t>(out.geometry.planes.size());
      if (plane.plane_index == first_plane) {
        owner_buf = plane.buffer_index;
        owner_off = plane.base_offset;
      }
      const auto next_owner = checked_add(owner_total_bytes, plane.total_bytes);
      const auto next_bpg = checked_add(pgroup.bytes_per_page_or_slot,
                                        plane.page_or_slot_stride_bytes);
      const auto next_gtot =
          checked_add(pgroup.total_group_bytes, plane.total_bytes);
      if (!next_owner || !next_bpg || !next_gtot) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "cache group byte total overflows");
      }
      owner_total_bytes = *next_owner;
      pgroup.bytes_per_page_or_slot = *next_bpg;
      pgroup.total_group_bytes = *next_gtot;
      pgroup.plane_indices.push_back(plane.plane_index);
      out.geometry.planes.push_back(plane);
      return {};
    };

    if (gkind == CachePhysicalGroupKind::kFixedCheckpointSlots) {
      const auto* fixed_alloc =
          std::get_if<FixedSizeStateAllocation>(&req.retention);
      const std::uint64_t raw_bytes =
          fixed_alloc != nullptr ? fixed_alloc->bytes : 0ULL;
      CachePlaneSpec plane{};
      plane.owner_index = owner_idx;
      plane.owner_id = req.owner_id;
      plane.primary_state_id = req.state_id;
      plane.physical_group_id = pgroup_id;
      plane.kind = CachePlaneKind::kFixedTensor;
      plane.order = CachePlaneOrder::kFixedTensor;
      plane.access = req.storage_access;
      plane.encoding = req.encoding;
      plane.alignment = req.alignment;
      plane.logical_page_tokens = 0;
      plane.token_to_row_divisor = 0;
      plane.rows_per_page = 1;
      plane.heads = 1;
      plane.head_dim = 0;
      plane.row_stride_bytes = raw_bytes;
      plane.page_or_slot_stride_bytes = *per_seq;
      plane.page_or_slot_count = static_cast<std::uint32_t>(capacity_count);
      plane.window_tokens = 0;
      plane.direct_ane_compatible = false;
      if (auto ok = emit_plane(plane, req.alignment); !ok) {
        return std::unexpected(ok.error());
      }
      const auto work_b = checked_mul(*per_seq, working_slots);
      const auto ret_b = checked_mul(*per_seq, retained_slots);
      const auto meta_b = checked_mul(req.fixed_metadata_bytes, capacity_count);
      if (!work_b || !ret_b || !meta_b) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "fixed state breakdown overflows");
      }
      out.geometry.total_fixed_working_bytes += *work_b;
      out.geometry.total_retained_checkpoint_bytes += *ret_b;
      out.geometry.total_metadata_bytes += *meta_b;
    } else if (spec != nullptr &&
               std::holds_alternative<models::CompressedHistoryState>(
                   spec->geometry)) {
      const auto& comp =
          std::get<models::CompressedHistoryState>(spec->geometry);
      const std::uint32_t rows_per_page =
          std::max<std::uint32_t>(1U, block_tokens / divisor);
      CachePlaneSpec plane{};
      plane.owner_index = owner_idx;
      plane.owner_id = req.owner_id;
      plane.primary_state_id = req.state_id;
      plane.physical_group_id = pgroup_id;
      plane.kind = CachePlaneKind::kCompressedIndexKey;
      plane.order = CachePlaneOrder::kPageTokenHeadChannel;
      plane.access = effective_access;
      plane.encoding = req.encoding;
      plane.alignment = req.alignment;
      plane.logical_page_tokens = block_tokens;
      plane.token_to_row_divisor = divisor;
      plane.rows_per_page = rows_per_page;
      plane.heads = comp.heads;
      plane.head_dim = comp.dimension;
      plane.row_stride_bytes = block_stride / rows_per_page;
      plane.page_or_slot_stride_bytes = block_stride;
      plane.page_or_slot_count = static_cast<std::uint32_t>(capacity_count);
      plane.window_tokens = 0;
      plane.direct_ane_compatible = false;
      if (auto ok = emit_plane(plane, req.alignment); !ok) {
        return std::unexpected(ok.error());
      }
      out.geometry.total_page_pool_bytes += owner_total_bytes;
    } else {
      // Full-history or sliding-window KV: emit separate token-major K and V
      // planes (`[physical_page, token_in_page, kv_head, channel]`).
      std::uint32_t kv_heads = 1;
      std::uint32_t k_dim = 0;
      std::uint32_t v_dim = 0;
      bool distinct_kv = true;
      if (spec != nullptr) {
        if (const auto* fkv =
                std::get_if<models::FullHistoryKvState>(&spec->geometry)) {
          kv_heads = fkv->key_value_heads;
          k_dim = fkv->key_dimension;
          v_dim = fkv->value_dimension;
          distinct_kv = fkv->distinct_k_and_v;
        } else if (const auto* skv = std::get_if<models::SlidingWindowKvState>(
                       &spec->geometry)) {
          kv_heads = skv->key_value_heads;
          k_dim = skv->key_dimension;
          v_dim = skv->value_dimension;
          distinct_kv = skv->distinct_k_and_v;
        }
      }
      if (distinct_kv && block_stride >= 2ULL) {
        const std::uint64_t dim_sum = static_cast<std::uint64_t>(k_dim) +
                                      static_cast<std::uint64_t>(v_dim);
        const std::uint64_t k_page_stride =
            (dim_sum > 0ULL) ? ((block_stride * k_dim) / dim_sum)
                             : (block_stride / 2ULL);
        const std::uint64_t v_page_stride = block_stride - k_page_stride;
        const std::uint64_t k_row_stride =
            block_tokens > 0 ? (k_page_stride / block_tokens) : 0ULL;
        const std::uint64_t v_row_stride =
            block_tokens > 0 ? (v_page_stride / block_tokens) : 0ULL;

        CachePlaneSpec k_plane{};
        k_plane.owner_index = owner_idx;
        k_plane.owner_id = req.owner_id;
        k_plane.primary_state_id = req.state_id;
        k_plane.physical_group_id = pgroup_id;
        k_plane.kind = CachePlaneKind::kKey;
        k_plane.order = CachePlaneOrder::kPageTokenHeadChannel;
        k_plane.access = effective_access;
        k_plane.encoding = req.encoding;
        k_plane.alignment = req.alignment;
        k_plane.logical_page_tokens = block_tokens;
        k_plane.token_to_row_divisor = 1;
        k_plane.rows_per_page = block_tokens;
        k_plane.heads = kv_heads;
        k_plane.head_dim = k_dim;
        k_plane.row_stride_bytes = k_row_stride;
        k_plane.page_or_slot_stride_bytes = k_page_stride;
        k_plane.page_or_slot_count = static_cast<std::uint32_t>(capacity_count);
        k_plane.window_tokens = win_tokens;
        k_plane.direct_ane_compatible =
            (k_plane.access == CacheStorageAccess::kSharedCpuGpu &&
             k_plane.encoding == Encoding::kF16 &&
             k_plane.page_or_slot_stride_bytes ==
                 static_cast<std::uint64_t>(k_plane.rows_per_page) *
                     k_plane.row_stride_bytes);
        if (auto ok = emit_plane(k_plane, req.alignment); !ok) {
          return std::unexpected(ok.error());
        }

        // For large real KV planes (`k_total >= req.alignment`) or shared ANE
        // planes, align V to `req.alignment`; for tiny synthetic planes where
        // `k_total < req.alignment`, pack V immediately after K inside the
        // owner's `req.alignment`-aligned reservation.
        const std::uint64_t k_total = k_page_stride * capacity_count;
        const std::uint64_t v_align =
            (effective_access == CacheStorageAccess::kSharedCpuGpu ||
             k_total >= req.alignment)
                ? req.alignment
                : 1ULL;

        CachePlaneSpec v_plane{};
        v_plane.owner_index = owner_idx;
        v_plane.owner_id = req.owner_id;
        v_plane.primary_state_id = req.state_id;
        v_plane.physical_group_id = pgroup_id;
        v_plane.kind = CachePlaneKind::kValue;
        v_plane.order = CachePlaneOrder::kPageTokenHeadChannel;
        v_plane.access = effective_access;
        v_plane.encoding = req.encoding;
        v_plane.alignment = v_align;
        v_plane.logical_page_tokens = block_tokens;
        v_plane.token_to_row_divisor = 1;
        v_plane.rows_per_page = block_tokens;
        v_plane.heads = kv_heads;
        v_plane.head_dim = v_dim;
        v_plane.row_stride_bytes = v_row_stride;
        v_plane.page_or_slot_stride_bytes = v_page_stride;
        v_plane.page_or_slot_count = static_cast<std::uint32_t>(capacity_count);
        v_plane.window_tokens = win_tokens;
        v_plane.direct_ane_compatible =
            (v_plane.access == CacheStorageAccess::kSharedCpuGpu &&
             v_plane.encoding == Encoding::kF16 &&
             v_plane.page_or_slot_stride_bytes ==
                 static_cast<std::uint64_t>(v_plane.rows_per_page) *
                     v_plane.row_stride_bytes);
        if (auto ok = emit_plane(v_plane, v_align); !ok) {
          return std::unexpected(ok.error());
        }
      } else {
        CachePlaneSpec kv_plane{};
        kv_plane.owner_index = owner_idx;
        kv_plane.owner_id = req.owner_id;
        kv_plane.primary_state_id = req.state_id;
        kv_plane.physical_group_id = pgroup_id;
        kv_plane.kind = CachePlaneKind::kKey;
        kv_plane.order = CachePlaneOrder::kPageTokenHeadChannel;
        kv_plane.access = effective_access;
        kv_plane.encoding = req.encoding;
        kv_plane.alignment = req.alignment;
        kv_plane.logical_page_tokens = block_tokens;
        kv_plane.token_to_row_divisor = 1;
        kv_plane.rows_per_page = block_tokens;
        kv_plane.heads = kv_heads;
        kv_plane.head_dim = k_dim;
        kv_plane.row_stride_bytes =
            block_tokens > 0 ? (block_stride / block_tokens) : 0ULL;
        kv_plane.page_or_slot_stride_bytes = block_stride;
        kv_plane.page_or_slot_count =
            static_cast<std::uint32_t>(capacity_count);
        kv_plane.window_tokens = win_tokens;
        kv_plane.direct_ane_compatible = false;
        if (auto ok = emit_plane(kv_plane, req.alignment); !ok) {
          return std::unexpected(ok.error());
        }
      }
      if (req.fixed_metadata_bytes > 0) {
        const auto per_seq_meta =
            align_up(req.fixed_metadata_bytes, req.alignment);
        const auto meta_b =
            per_seq_meta ? checked_mul(*per_seq_meta, effective_sequences)
                         : std::nullopt;
        if (!meta_b) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "state metadata bytes overflow");
        }
        std::uint32_t mbuf = 0;
        std::uint64_t moff = 0;
        if (auto ok = alloc_in_pool(req.storage_access, *meta_b, req.alignment,
                                    mbuf, moff);
            !ok) {
          return std::unexpected(ok.error());
        }
        const auto next_owner = checked_add(owner_total_bytes, *meta_b);
        if (!next_owner) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "state owner total bytes overflow");
        }
        owner_total_bytes = *next_owner;
        out.geometry.total_metadata_bytes += *meta_b;
      }
      out.geometry.total_page_pool_bytes +=
          owner_total_bytes -
          (req.fixed_metadata_bytes > 0
               ? align_up(req.fixed_metadata_bytes, req.alignment)
                         .value_or(0ULL) *
                     effective_sequences
               : 0ULL);
    }

    const std::uint32_t plane_cnt =
        static_cast<std::uint32_t>(out.geometry.planes.size()) - first_plane;

    StateOwnerRange range;
    range.owner_id = req.owner_id;
    range.primary_state_id = req.state_id;
    if (const auto it = aliases_by_owner.find(req.owner_id);
        it != aliases_by_owner.end()) {
      range.alias_state_ids = it->second;
    }
    range.physical_group_id = pgroup_id;
    range.storage_access = effective_access;
    range.buffer_index = owner_buf;
    range.offset = owner_off;
    range.per_sequence_bytes = *per_seq;
    range.total_bytes = owner_total_bytes;
    range.alignment = req.alignment;
    range.encoding = req.encoding;
    range.block_tokens = block_tokens;
    range.token_to_row_divisor = divisor;
    range.block_stride_bytes = block_stride;
    range.block_count = static_cast<std::uint32_t>(capacity_count);
    range.first_plane_index = first_plane;
    range.plane_count = plane_cnt;
    out.ranges.push_back(std::move(range));
    ++owner_idx;
  }

  auto finish_cursor = [&](BufferCursor& cur) -> Result<void> {
    if (cur.active && cur.cur_offset > 0) {
      cur.finalized_buffers.emplace_back(cur.cur_buffer, cur.cur_offset);
    }
    for (const auto& [bidx, sz] : cur.finalized_buffers) {
      (void)bidx;
      const auto sum = checked_add(out.total_state_pool_bytes, sz);
      if (!sum) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "state pool byte total overflows");
      }
      out.total_state_pool_bytes = *sum;
    }
    return {};
  };
  if (auto ok = finish_cursor(private_cursor); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = finish_cursor(shared_cursor); !ok) {
    return std::unexpected(ok.error());
  }
  out.geometry.total_pool_bytes = out.total_state_pool_bytes;
  bool any_kv_plane = false;
  bool all_kv_direct = true;
  for (const CachePlaneSpec& p : out.geometry.planes) {
    if (p.kind == CachePlaneKind::kKey || p.kind == CachePlaneKind::kValue) {
      any_kv_plane = true;
      if (!p.direct_ane_compatible) {
        all_kv_direct = false;
      }
    }
  }
  out.geometry.supports_direct_ane_kv = (any_kv_plane && all_kv_direct);
  out.geometry.supports_staged_ane_kv = ane_staged_supported;
  return out;
}

struct GraphStepBounds {
  std::int32_t first_step = 0;
  std::int32_t last_step = 0;
  std::int32_t first_body_step = 0;
  std::int32_t last_body_step = 0;
  bool has_projection = false;
  bool step_zero_is_projection = false;
  std::int32_t first_projection_step = 0;
  std::int32_t last_projection_step = 0;
  std::int32_t handoff_producer_step = 0;
};

GraphStepBounds compute_graph_step_bounds(const LogicalGraph& graph) {
  GraphStepBounds b;
  if (graph.ops.empty()) {
    return b;
  }
  std::map<std::uint32_t, std::int32_t> op_to_step;
  for (std::size_t i = 0; i < graph.ops.size(); ++i) {
    op_to_step[graph.ops[i].id] = static_cast<std::int32_t>(i);
  }
  b.first_step = 0;
  b.last_step = static_cast<std::int32_t>(graph.ops.size() - 1);
  bool saw_body = false;
  bool saw_handoff_dep = false;
  for (std::size_t i = 0; i < graph.ops.size(); ++i) {
    const auto step_idx = static_cast<std::int32_t>(i);
    const GraphOp& op = graph.ops[i];
    if (op.kind == GraphOpKind::kOutputProjection) {
      if (i == 0) {
        b.step_zero_is_projection = true;
      }
      if (!b.has_projection) {
        b.has_projection = true;
        b.first_projection_step = step_idx;
        b.last_projection_step = step_idx;
      } else {
        b.last_projection_step = step_idx;
      }
      for (const std::uint32_t dep_id : op.dependencies) {
        if (const auto it = op_to_step.find(dep_id); it != op_to_step.end()) {
          if (!saw_handoff_dep) {
            b.handoff_producer_step = it->second;
            saw_handoff_dep = true;
          } else {
            b.handoff_producer_step =
                std::min(b.handoff_producer_step, it->second);
          }
        }
      }
    } else {
      if (!saw_body) {
        saw_body = true;
        b.first_body_step = step_idx;
        b.last_body_step = step_idx;
      } else {
        b.last_body_step = step_idx;
      }
    }
  }
  if (!saw_body) {
    b.first_body_step = b.first_step;
    b.last_body_step = b.last_step;
  }
  if (!saw_handoff_dep) {
    b.handoff_producer_step = b.last_body_step;
  }
  return b;
}

// Resolves generic [0, 0] projection/handoff consumer lifetimes against the
// compiled logical graph BEFORE scratch packing so interval packing, byte
// accounting, step binding, persistence, and preparation all observe the exact
// same [first_step, last_step] intervals.
void normalize_scratch_schedule_lifetimes(ScratchScheduleSpec& schedule,
                                          const LogicalGraph& graph) {
  const GraphStepBounds bounds = compute_graph_step_bounds(graph);
  if (!bounds.has_projection || bounds.step_zero_is_projection) {
    return;
  }
  bool has_explicit_prefill_steps = false;
  bool has_explicit_decode_steps = false;
  for (const ScratchBufferSpec& buf : schedule.buffers) {
    if (buf.phase == ExecutionPhase::kPrefill && buf.last_step > 0) {
      has_explicit_prefill_steps = true;
    } else if (buf.phase == ExecutionPhase::kDecode && buf.last_step > 0) {
      has_explicit_decode_steps = true;
    }
  }
  for (ScratchBufferSpec& buf : schedule.buffers) {
    if (buf.phase == ExecutionPhase::kProjectAndSample && buf.first_step == 0 &&
        buf.last_step == 0) {
      buf.first_step = bounds.first_projection_step;
      buf.last_step = bounds.last_projection_step;
    } else if (buf.phase == ExecutionPhase::kHandoff &&
               buf.target == ExecutionTarget::kMetal && buf.first_step == 0 &&
               buf.last_step == 0) {
      buf.first_step = bounds.handoff_producer_step;
      buf.last_step = bounds.last_projection_step;
    } else if (((!has_explicit_prefill_steps &&
                 buf.phase == ExecutionPhase::kPrefill) ||
                (!has_explicit_decode_steps &&
                 buf.phase == ExecutionPhase::kDecode)) &&
               buf.first_step == 0 && buf.last_step == 0) {
      buf.first_step = bounds.first_body_step;
      buf.last_step = bounds.handoff_producer_step;
    }
  }
}

// Computes aligned storage bytes for one final normalized hidden row handed
// off from prefill to output projection.
std::uint64_t final_row_handoff_bytes(const models::ResolvedModel& model) {
  const std::uint64_t hidden = std::max<std::uint64_t>(1, model.hidden_size);
  const std::uint64_t raw = checked_mul(hidden, 4ULL).value_or(256ULL);
  return align_up(std::max<std::uint64_t>(256ULL, raw), 256ULL)
      .value_or(256ULL);
}

// Ensures any schedule whose graph feeds a separate output projection from
// prefill has a designated Metal `kHandoff` destination spanning
// `[handoff_producer_step, last_projection_step]`, even when the backend
// declares only body scratch. Keeps the final hidden row disjoint from
// conflicting body and projection writes while allowing ordinary prefill
// scratch to temporally reuse memory with projection after
// `handoff_producer_step`.
void ensure_final_row_handoff_buffers(ScratchScheduleSpec& schedule,
                                      const LogicalGraph& graph,
                                      const models::ResolvedModel& model) {
  const GraphStepBounds bounds = compute_graph_step_bounds(graph);
  if (!bounds.has_projection || bounds.step_zero_is_projection) {
    return;
  }
  bool has_metal_handoff = false;
  std::uint32_t max_id = 0;
  for (const ScratchBufferSpec& buf : schedule.buffers) {
    max_id = std::max(max_id, buf.id);
    if (buf.phase == ExecutionPhase::kHandoff &&
        buf.target == ExecutionTarget::kMetal &&
        buf.role != ScratchBufferRole::kStateTransfer &&
        buf.first_step <= bounds.handoff_producer_step &&
        bounds.last_projection_step <= buf.last_step) {
      has_metal_handoff = true;
    }
  }
  if (has_metal_handoff) {
    return;
  }
  const std::uint32_t slots = std::max<std::uint32_t>(1, schedule.output_slots);
  const std::uint64_t row_bytes = final_row_handoff_bytes(model);
  std::uint32_t next_id = max_id + 1U;
  for (std::uint32_t s = 0; s < slots; ++s) {
    schedule.buffers.push_back(ScratchBufferSpec{
        .id = next_id++,
        .name = slots == 1 ? "final_row_handoff"
                           : ("final_row_handoff_slot_" + std::to_string(s)),
        .phase = ExecutionPhase::kHandoff,
        .target = ExecutionTarget::kMetal,
        .size_bytes = row_bytes,
        .alignment = 256,
        .first_step = bounds.handoff_producer_step,
        .last_step = bounds.last_projection_step,
        .whole_buffer_required = false,
        .cpu_visible = false,
        .metal_resident = true,
        .role = ScratchBufferRole::kOutputHandoff,
        .slot_index = s,
    });
  }
}

PhaseSchedule build_phase_schedule(const LogicalGraph& graph,
                                   const ExecutionRequirements& requirements,
                                   const ScratchLayoutPlan& scratch_layout,
                                   ExecutionPhase phase,
                                   ExecutionTarget default_target) {
  std::map<std::uint32_t, const StateRequirement*> state_reqs;
  for (const StateRequirement& req : requirements.state) {
    state_reqs[req.state_id] = &req;
  }
  std::map<std::uint32_t, std::uint32_t> graph_op_to_step;
  for (std::size_t i = 0; i < graph.ops.size(); ++i) {
    graph_op_to_step[graph.ops[i].id] = static_cast<std::uint32_t>(i);
  }

  PhaseSchedule sched;
  sched.phase = phase;
  sched.default_target = default_target;
  sched.steps.reserve(graph.ops.size());

  for (std::size_t i = 0; i < graph.ops.size(); ++i) {
    const auto step_idx = static_cast<std::int32_t>(i);
    const GraphOp& op = graph.ops[i];
    ScheduledStep step;
    step.step_index = static_cast<std::uint32_t>(i);
    step.graph_op_id = op.id;
    step.layer = op.layer;
    step.op_kind = op.kind;
    step.name = op.name;
    // Output projection always stays on Metal even during ANE prefill.
    step.target = (op.kind == GraphOpKind::kOutputProjection)
                      ? ExecutionTarget::kMetal
                      : default_target;
    step.weight_bindings = op.weight_bindings;

    // Bind scratch strictly by consumer operation, target, and declared live
    // interval [first_step, last_step]. Never bind outside a placement's live
    // interval.
    for (const ScratchPlacement& p : scratch_layout.placements) {
      if (step_idx < p.first_step || step_idx > p.last_step) {
        continue;
      }
      bool bind = false;
      if (p.phase == ExecutionPhase::kProjectAndSample) {
        bind = (op.kind == GraphOpKind::kOutputProjection &&
                p.target == step.target);
      } else if (p.phase == ExecutionPhase::kHandoff) {
        const bool is_ane_only_transfer =
            default_target == ExecutionTarget::kMetal &&
            p.role == ScratchBufferRole::kStateTransfer;
        bind = (phase == ExecutionPhase::kPrefill && p.target == step.target &&
                !is_ane_only_transfer);
      } else if (p.phase == phase) {
        // ANE prefill's Metal output-projection step consumes projection and
        // handoff buffers, not Metal prefill body/fallback buffers.
        const bool is_ane_prefill_proj =
            phase == ExecutionPhase::kPrefill &&
            default_target == ExecutionTarget::kAne &&
            op.kind == GraphOpKind::kOutputProjection;
        bind = (!is_ane_prefill_proj && p.target == step.target);
      }
      if (bind) {
        step.scratch_buffer_ids.push_back(p.buffer_id);
      }
    }

    for (const std::uint32_t dep_op_id : op.dependencies) {
      if (const auto it = graph_op_to_step.find(dep_op_id);
          it != graph_op_to_step.end()) {
        step.dependencies.push_back(it->second);
      }
    }

    for (const std::uint32_t sid : op.state_ids) {
      if (const auto it = state_reqs.find(sid); it != state_reqs.end()) {
        const StateRequirement& req = *it->second;
        if (std::find(step.state_owner_reads.begin(),
                      step.state_owner_reads.end(),
                      req.owner_id) == step.state_owner_reads.end()) {
          step.state_owner_reads.push_back(req.owner_id);
        }
        if (!req.alias_of_state_id.has_value() &&
            std::find(step.state_owner_writes.begin(),
                      step.state_owner_writes.end(),
                      req.owner_id) == step.state_owner_writes.end()) {
          step.state_owner_writes.push_back(req.owner_id);
        }
      }
    }
    sched.steps.push_back(std::move(step));
  }
  return sched;
}

// Combines the scratch schedules for every selected target (fresh, resumed,
// and Metal decode/fallback) and materializes explicit backing buffers for
// ANE workspaces, handoff staging, retained Metal fallback, and concurrent
// slots using true logical-graph consumer intervals so `ScratchLayoutPlan`,
// `PhaseSchedule`, and `MemoryEstimate` agree byte-for-byte and step-for-step.
ScratchScheduleSpec build_combined_scratch_schedule(
    const ScratchScheduleSpec& metal_schedule,
    const std::optional<ScratchScheduleSpec>& ane_schedule,
    const std::optional<AnePrefillCapability>& ane_cap,
    ExecutionTarget selected_fresh, ExecutionTarget selected_resumed,
    const LogicalGraph& graph) {
  const bool uses_metal_prefill = selected_fresh == ExecutionTarget::kMetal ||
                                  selected_resumed == ExecutionTarget::kMetal;
  const bool uses_ane_prefill = selected_fresh == ExecutionTarget::kAne ||
                                selected_resumed == ExecutionTarget::kAne;

  ScratchScheduleSpec combined;
  std::uint32_t next_id = 1;
  auto append_unique = [&](const ScratchBufferSpec& raw) {
    const auto dup = std::find_if(
        combined.buffers.begin(), combined.buffers.end(),
        [&](const ScratchBufferSpec& existing) {
          return existing.name == raw.name && existing.phase == raw.phase &&
                 existing.target == raw.target &&
                 existing.size_bytes == raw.size_bytes &&
                 existing.alignment == raw.alignment &&
                 existing.first_step == raw.first_step &&
                 existing.last_step == raw.last_step &&
                 existing.whole_buffer_required == raw.whole_buffer_required &&
                 existing.cpu_visible == raw.cpu_visible &&
                 existing.metal_resident == raw.metal_resident &&
                 existing.role == raw.role &&
                 existing.slot_index == raw.slot_index;
        });
    if (dup != combined.buffers.end()) {
      return;
    }
    ScratchBufferSpec copy = raw;
    copy.id = next_id++;
    combined.buffers.push_back(std::move(copy));
  };

  if (!uses_ane_prefill) {
    combined = metal_schedule;
    return combined;
  }

  // Include Metal prefill/decode buffers when Metal is used for fresh or
  // resumed prefill, and always preserve Metal decode buffers.
  for (const ScratchBufferSpec& buf : metal_schedule.buffers) {
    if (uses_metal_prefill || buf.phase == ExecutionPhase::kDecode ||
        buf.phase == ExecutionPhase::kProjectAndSample) {
      append_unique(buf);
    }
  }
  if (ane_schedule.has_value()) {
    for (const ScratchBufferSpec& buf : ane_schedule->buffers) {
      append_unique(buf);
    }
  }

  const GraphStepBounds bounds = compute_graph_step_bounds(graph);
  const std::int32_t handoff_first =
      bounds.has_projection ? bounds.handoff_producer_step : bounds.first_step;
  const std::int32_t handoff_last =
      bounds.has_projection ? bounds.last_projection_step : bounds.last_step;

  combined.allow_prefill_decode_overlap =
      metal_schedule.allow_prefill_decode_overlap ||
      (ane_schedule.has_value() &&
       ane_schedule->allow_prefill_decode_overlap) ||
      (ane_cap.has_value() && ane_cap->supports_overlap_with_decode);

  combined.prediction_slots =
      ane_cap.has_value()
          ? std::max<std::uint32_t>(1, ane_cap->max_concurrent_predictions)
          : 1U;
  combined.output_slots =
      ane_cap.has_value()
          ? std::max<std::uint32_t>(1, ane_cap->output_handoff_slots)
          : 1U;
  combined.state_slots =
      ane_cap.has_value()
          ? std::max<std::uint32_t>(1, ane_cap->state_transfer_slots)
          : 1U;
  combined.staging_slots =
      ane_cap.has_value() ? std::max<std::uint32_t>(1, ane_cap->staging_slots)
                          : 1U;

  if (ane_cap.has_value()) {
    // 1. Ensure ANE workspace is explicitly backed in the scratch layout.
    bool has_ane_buf = false;
    for (const ScratchBufferSpec& buf : combined.buffers) {
      if (!buf.metal_resident) {
        has_ane_buf = true;
        break;
      }
    }
    if (!has_ane_buf && ane_cap->ane_scratch_bytes > 0) {
      const std::uint32_t slots = combined.prediction_slots;
      const std::uint64_t base_sz = ane_cap->ane_scratch_bytes / slots;
      const std::uint64_t rem = ane_cap->ane_scratch_bytes % slots;
      for (std::uint32_t s = 0; s < slots; ++s) {
        const std::uint64_t sz = base_sz + (s == 0 ? rem : 0ULL);
        if (sz == 0) {
          continue;
        }
        append_unique(ScratchBufferSpec{
            .id = 0,
            .name = slots == 1 ? "ane_workspace"
                               : ("ane_prediction_slot_" + std::to_string(s)),
            .phase = ExecutionPhase::kPrefill,
            .target = ExecutionTarget::kAne,
            .size_bytes = sz,
            .alignment = 256,
            .first_step = bounds.first_body_step,
            .last_step = bounds.last_body_step,
            .whole_buffer_required = false,
            .cpu_visible = false,
            .metal_resident = false,
            .role = ScratchBufferRole::kPrediction,
            .slot_index = s,
        });
      }
    }

    // 2. Ensure handoff staging is explicitly backed as Metal CPU-visible
    // buffers when direct shared backing is unavailable, spanning from the
    // final prefill producer through Metal output projection.
    if (!ane_cap->direct_shared_backing && ane_cap->handoff_staging_bytes > 0) {
      const std::uint32_t slots = combined.staging_slots;
      const std::uint64_t base_sz = ane_cap->handoff_staging_bytes / slots;
      const std::uint64_t rem = ane_cap->handoff_staging_bytes % slots;
      for (std::uint32_t s = 0; s < slots; ++s) {
        const std::uint64_t sz = base_sz + (s == 0 ? rem : 0ULL);
        if (sz == 0) {
          continue;
        }
        append_unique(ScratchBufferSpec{
            .id = 0,
            .name = slots == 1 ? "handoff_staging"
                               : ("handoff_staging_slot_" + std::to_string(s)),
            .phase = ExecutionPhase::kHandoff,
            .target = ExecutionTarget::kMetal,
            .size_bytes = sz,
            .alignment = 256,
            .first_step = handoff_first,
            .last_step = handoff_last,
            .whole_buffer_required = false,
            .cpu_visible = true,
            .metal_resident = true,
            .role = ScratchBufferRole::kStaging,
            .slot_index = s,
        });
      }
    }

    // 3. Ensure retained Metal fallback workspace is explicitly backed.
    if (ane_cap->retained_metal_fallback_bytes > 0) {
      append_unique(ScratchBufferSpec{
          .id = 0,
          .name = "metal_prefill_fallback",
          .phase = ExecutionPhase::kPrefill,
          .target = ExecutionTarget::kMetal,
          .size_bytes = ane_cap->retained_metal_fallback_bytes,
          .alignment = 256,
          .first_step = bounds.first_step,
          .last_step = bounds.last_step,
          .whole_buffer_required = false,
          .cpu_visible = false,
          .metal_resident = true,
          .role = ScratchBufferRole::kGeneral,
          .slot_index = 0,
      });
    }
  }

  return combined;
}

Result<ExecutionPlan> build_plan_for_implementation(
    const ExecutionImplementation& implementation,
    const models::ResolvedModel& model, const DeviceCapabilities& device,
    const WorkloadSettings& settings,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources,
    const LogicalGraph& graph,
    const ExecutionPlan* active_plan_for_reload_check, bool* is_incomplete_out,
    const ReservationLedger* live_ledger = nullptr) {
  if (is_incomplete_out != nullptr) {
    *is_incomplete_out = false;
  }
  const auto fail = [](ErrorCode code, ErrorDetail message) {
    return internal::fail(Stage::kPlanning, code, std::move(message));
  };

  auto requirements = implementation.requirements(model, device);
  if (!requirements) {
    return std::unexpected(requirements.error());
  }
  if (!requirements->costs_complete) {
    if (is_incomplete_out != nullptr) {
      *is_incomplete_out = true;
    }
    return fail(ErrorCode::kIncompleteAssessment,
                requirements->missing_cost_reason.empty()
                    ? "execution implementation is missing required cost data"
                    : requirements->missing_cost_reason);
  }

  const models::TensorSet* tensors =
      (model.artifact.tensors ? &*model.artifact.tensors : nullptr);
  if (tensors == nullptr) {
    return fail(ErrorCode::kUnsupported, "artifact has no tensor set");
  }

  // 1. Validate bindings, TensorView bounds, and auxiliary descriptors.
  for (std::size_t b = 0; b < model.bindings.size(); ++b) {
    const models::TensorBinding& binding = model.bindings[b];
    if (binding.tensor >= tensors->tensors.size()) {
      return fail(ErrorCode::kInvalidArgument,
                  "binding refers to an unknown tensor");
    }
    if (!validate_tensor_view(binding, tensors->tensors[binding.tensor])) {
      return fail(ErrorCode::kInconsistent,
                  "binding " + std::to_string(b) +
                      " has a tensor view outside tensor dimensions");
    }
    std::set<std::string_view> aux_names;
    for (const models::AuxiliaryTensorRef& aux : binding.auxiliaries) {
      if (aux.name.empty() || !aux_names.insert(aux.name).second) {
        return fail(ErrorCode::kInconsistent,
                    "binding " + std::to_string(b) +
                        " has duplicate or empty auxiliary tensor name");
      }
      if (aux.tensor >= tensors->tensors.size()) {
        return fail(ErrorCode::kInconsistent,
                    "binding " + std::to_string(b) +
                        " auxiliary refers to an unknown tensor");
      }
    }
  }

  // 2. Validate declared TransformOutputSpecs and compute derived keys.
  std::map<std::uint32_t, const TransformOutputSpec*> transforms_by_id;
  std::vector<TransformAssetBinding> transform_assets;
  transform_assets.reserve(requirements->transforms.size());
  for (const TransformOutputSpec& spec : requirements->transforms) {
    if (!transforms_by_id.emplace(spec.id, &spec).second) {
      return fail(ErrorCode::kInvalidArgument,
                  "duplicate transform output id " + std::to_string(spec.id));
    }
    if (!is_power_of_two(spec.alignment)) {
      return fail(ErrorCode::kInvalidArgument,
                  "transform output alignment must be a power of two");
    }
    if (spec.output_bytes == 0) {
      return fail(ErrorCode::kInvalidArgument,
                  "transform output byte size must be positive");
    }
    if (spec.output_bytes > device.max_buffer_length) {
      return fail(ErrorCode::kResourceExhausted,
                  "a transformed weight exceeds the device buffer limit");
    }
    if (spec.inputs.empty()) {
      return fail(ErrorCode::kInvalidArgument,
                  "transform output has no declared inputs");
    }
    std::set<std::string_view> input_names;
    std::vector<planning_internal::TensorLocation> input_locations;
    input_locations.reserve(spec.inputs.size());
    for (const TransformInput& in : spec.inputs) {
      if (in.name.empty() || !input_names.insert(in.name).second) {
        return fail(ErrorCode::kInvalidArgument,
                    "transform input names must be non-empty and unique");
      }
      auto loc = planning_internal::locate_tensor_slice(
          model,
          planning_internal::TensorSliceRef{.tensor = in.tensor,
                                            .byte_offset = in.byte_offset,
                                            .byte_length = in.byte_length},
          Stage::kPlanning);
      if (!loc) {
        return std::unexpected(loc.error());
      }
      input_locations.push_back(*loc);
    }
    transform_assets.push_back(TransformAssetBinding{
        .transform_id = spec.id,
        .derived_key = planning_internal::compute_transform_derived_key(
            model, *tensors, model.selection, implementation.id(),
            implementation.version(), device.registry_id, spec,
            input_locations),
        .output_bytes = spec.output_bytes,
        .alignment = spec.alignment,
        .output_encoding = spec.output_encoding,
        .metal_resident = true,
    });
  }

  // 3. Validate weight placements and auxiliary completeness.
  std::optional<std::uint64_t> derived = 0;
  std::set<std::pair<std::uint32_t, std::optional<std::string>>>
      covered_placements;
  std::set<std::uint32_t> covered_primary_bindings;
  std::set<std::pair<std::uint32_t, std::string>> placed_auxiliaries;
  std::map<std::uint32_t, const TransformOutputSpec*>
      primary_transform_by_binding;
  std::set<std::uint32_t> counted_transforms;

  for (const WeightPlacement& placement : requirements->weights) {
    if (placement.binding >= model.bindings.size()) {
      return fail(ErrorCode::kInvalidArgument,
                  "placement refers to an unknown binding");
    }
    if (!covered_placements.emplace(placement.binding, placement.auxiliary_name)
             .second) {
      return fail(ErrorCode::kInvalidArgument,
                  "duplicate placement for binding " +
                      std::to_string(placement.binding));
    }
    const models::TensorBinding& binding = model.bindings[placement.binding];
    if (placement.auxiliary_name.has_value()) {
      const auto aux_it =
          std::find_if(binding.auxiliaries.begin(), binding.auxiliaries.end(),
                       [&](const models::AuxiliaryTensorRef& aux) {
                         return aux.name == *placement.auxiliary_name;
                       });
      if (aux_it == binding.auxiliaries.end()) {
        return fail(ErrorCode::kInvalidArgument,
                    "placement refers to unknown auxiliary '" +
                        *placement.auxiliary_name + "' on binding " +
                        std::to_string(placement.binding));
      }
      placed_auxiliaries.emplace(placement.binding, *placement.auxiliary_name);
    } else {
      covered_primary_bindings.insert(placement.binding);
    }

    if (placement.kind == WeightPlacement::Kind::kTransformed) {
      const auto it = transforms_by_id.find(placement.transform_output);
      if (it == transforms_by_id.end()) {
        return fail(ErrorCode::kInvalidArgument,
                    "placement refers to unknown transform output " +
                        std::to_string(placement.transform_output));
      }
      const TransformOutputSpec& spec = *it->second;
      const std::uint64_t view_len =
          (placement.view_length == 0 && placement.view_offset == 0)
              ? spec.output_bytes
              : placement.view_length;
      if (view_len == 0 ||
          !internal::range_within(placement.view_offset, view_len,
                                  spec.output_bytes)) {
        return fail(ErrorCode::kInvalidArgument,
                    "transformed weight view lies outside transform output");
      }
      if (!placement.auxiliary_name.has_value()) {
        primary_transform_by_binding[placement.binding] = &spec;
      }
      if (counted_transforms.insert(spec.id).second) {
        const auto aligned = align_up(spec.output_bytes, spec.alignment);
        derived =
            derived && aligned ? checked_add(*derived, *aligned) : std::nullopt;
      }
    }
  }
  if (covered_primary_bindings.size() != model.bindings.size()) {
    return fail(ErrorCode::kInvalidArgument,
                "weight placements do not cover every resolved model binding");
  }
  if (counted_transforms.size() != transforms_by_id.size()) {
    return fail(ErrorCode::kInvalidArgument,
                "unreferenced transform output in execution requirements");
  }
  for (std::uint32_t b = 0; b < model.bindings.size(); ++b) {
    const models::TensorBinding& binding = model.bindings[b];
    for (const models::AuxiliaryTensorRef& aux : binding.auxiliaries) {
      if (placed_auxiliaries.contains({b, aux.name})) {
        continue;
      }
      bool consumed_by_transform = false;
      if (const auto tx_it = primary_transform_by_binding.find(b);
          tx_it != primary_transform_by_binding.end()) {
        consumed_by_transform = std::any_of(
            tx_it->second->inputs.begin(), tx_it->second->inputs.end(),
            [&](const TransformInput& in) { return in.tensor == aux.tensor; });
      }
      if (!consumed_by_transform) {
        return fail(ErrorCode::kInvalidArgument,
                    "auxiliary tensor '" + aux.name + "' on binding " +
                        std::to_string(b) +
                        " is neither placed nor consumed by a transform");
      }
    }
  }

  // 4. Derive mapped source weight spans ONCE for both planner and preparation.
  auto mapped_weights = derive_mapped_weight_spans(
      model, *requirements, device.page_size, device.max_buffer_length);
  if (!mapped_weights) {
    return std::unexpected(mapped_weights.error());
  }

  // 5. Validate state requirements, owner uniqueness, and semantic aliasing.
  std::map<std::uint32_t, const models::StateSpec*> specs_by_id;
  for (const models::StateSpec& spec : model.state) {
    if (!specs_by_id.emplace(spec.id, &spec).second) {
      return fail(
          ErrorCode::kInconsistent,
          "model contains duplicate state id " + std::to_string(spec.id));
    }
  }
  std::map<std::uint32_t, const StateRequirement*> reqs_by_id;
  for (const StateRequirement& req : requirements->state) {
    if (!specs_by_id.contains(req.state_id)) {
      return fail(ErrorCode::kInvalidArgument,
                  "state requirement refers to unknown state id " +
                      std::to_string(req.state_id));
    }
    if (!reqs_by_id.emplace(req.state_id, &req).second) {
      return fail(ErrorCode::kInvalidArgument,
                  "duplicate state requirement for state id " +
                      std::to_string(req.state_id));
    }
    if (!is_power_of_two(req.alignment)) {
      return fail(ErrorCode::kInvalidArgument,
                  "state requirement alignment must be a power of two");
    }
    if (!retention_matches_spec(*specs_by_id.at(req.state_id), req)) {
      return fail(ErrorCode::kInvalidArgument,
                  "state requirement retention does not match model state " +
                      std::to_string(req.state_id));
    }
  }
  if (reqs_by_id.size() != specs_by_id.size()) {
    return fail(ErrorCode::kInvalidArgument,
                "state requirements do not cover every model state");
  }

  std::set<std::uint32_t> primary_owners;
  for (const StateRequirement& req : requirements->state) {
    if (!req.alias_of_state_id) {
      if (!primary_owners.insert(req.owner_id).second) {
        return fail(ErrorCode::kInvalidArgument,
                    "distinct non-alias states cannot share physical owner " +
                        std::to_string(req.owner_id));
      }
    }
  }
  std::optional<std::uint64_t> per_sequence = 0;
  for (const StateRequirement& req : requirements->state) {
    if (req.alias_of_state_id) {
      const models::StateSpec& spec = *specs_by_id.at(req.state_id);
      if (!spec.alias_of_state.has_value() ||
          *spec.alias_of_state != *req.alias_of_state_id) {
        return fail(ErrorCode::kInvalidArgument,
                    "state requirement aliases state " +
                        std::to_string(req.state_id) +
                        " without a matching semantic alias in the model");
      }
      const auto it = reqs_by_id.find(*req.alias_of_state_id);
      const auto spec_it = specs_by_id.find(*req.alias_of_state_id);
      if (it == reqs_by_id.end() || spec_it == specs_by_id.end() ||
          *req.alias_of_state_id == req.state_id) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias refers to an invalid state id");
      }
      const StateRequirement& target = *it->second;
      const models::StateSpec& target_spec = *spec_it->second;
      if (target.alias_of_state_id.has_value() ||
          target_spec.alias_of_state.has_value()) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias must refer to a primary state owner");
      }
      if (spec.role != target_spec.role ||
          spec.geometry != target_spec.geometry ||
          spec.reset != target_spec.reset ||
          spec.reset_token_id != target_spec.reset_token_id) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias is semantically incompatible with its target");
      }
      if (req.owner_id != target.owner_id || req.encoding != target.encoding ||
          req.alignment != target.alignment ||
          req.fixed_metadata_bytes != target.fixed_metadata_bytes ||
          req.storage_access != target.storage_access ||
          req.retention != target.retention) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias is incompatible with its target owner");
      }
      continue;
    }
    const auto owner_bytes =
        compute_state_owner_bytes(req, settings.max_context_tokens);
    per_sequence = per_sequence && owner_bytes
                       ? checked_add(*per_sequence, *owner_bytes)
                       : std::nullopt;
  }

  if (!derived || !per_sequence) {
    return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
  }

  // Select the largest whole sequence count in [1, worker_limit] whose actual
  // aligned physical cache layout (including separate K/V planes, window wrap
  // overhead, explicitly GPU-funded retained checkpoints, extra paged headroom,
  // inter-plane alignment padding, and device buffer splits) fits within
  // `settings.cache_budget_bytes`.
  std::uint32_t effective_sequences = 0;
  std::vector<StateOwnerRange> state_owner_ranges;
  CachePoolGeometry cache_geometry;
  std::uint64_t planned_state_bytes = 0;

  const auto try_layout = [&](std::uint32_t candidate_seqs) {
    const ShapeEnvelope cand_shape{
        .max_sequences = candidate_seqs,
        .max_batch_tokens = settings.max_batch_tokens,
        .max_context_tokens = settings.max_context_tokens};
    return plan_cache_memory_layout(model, *requirements, cand_shape, device,
                                    settings);
  };

  if (*per_sequence == 0) {
    effective_sequences = settings.worker_limit;
    auto zero_layout = try_layout(effective_sequences);
    if (!zero_layout) {
      return std::unexpected(zero_layout.error());
    }
    state_owner_ranges = std::move(zero_layout->ranges);
    cache_geometry = std::move(zero_layout->geometry);
    planned_state_bytes = zero_layout->total_state_pool_bytes;
  } else {
    const std::uint64_t upper_bound = std::min<std::uint64_t>(
        settings.worker_limit, settings.cache_budget_bytes / *per_sequence);
    if (upper_bound == 0) {
      auto one = try_layout(1);
      if (!one) {
        return std::unexpected(one.error());
      }
      return fail(
          ErrorCode::kResourceExhausted,
          "cache budget " + std::to_string(settings.cache_budget_bytes) +
              " bytes is below one sequence at the requested context (" +
              std::to_string(one->total_state_pool_bytes) +
              " aligned layout bytes)");
    }

    // Fast path: try `upper_bound` first (succeeds directly when no extra
    // retained checkpoints or alignment padding pushes past budget).
    const auto hi_u32 = static_cast<std::uint32_t>(upper_bound);
    auto hi_layout = try_layout(hi_u32);
    if (hi_layout &&
        hi_layout->total_state_pool_bytes <= settings.cache_budget_bytes) {
      effective_sequences = hi_u32;
      state_owner_ranges = std::move(hi_layout->ranges);
      cache_geometry = std::move(hi_layout->geometry);
      planned_state_bytes = hi_layout->total_state_pool_bytes;
    } else {
      // Binary search [1, hi_u32 - 1] using the exact same layout function.
      std::uint32_t lo = 1;
      std::uint32_t hi = hi_u32 > 1 ? hi_u32 - 1 : 0;
      std::optional<PlannedCacheLayout> best_layout;
      while (lo <= hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2U;
        auto cand = try_layout(mid);
        if (cand &&
            cand->total_state_pool_bytes <= settings.cache_budget_bytes) {
          effective_sequences = mid;
          best_layout = std::move(*cand);
          lo = mid + 1;
        } else {
          if (mid == 1) {
            break;
          }
          hi = mid - 1;
        }
      }
      if (!best_layout.has_value()) {
        auto one = try_layout(1);
        if (!one) {
          return std::unexpected(one.error());
        }
        return fail(
            ErrorCode::kResourceExhausted,
            "cache budget " + std::to_string(settings.cache_budget_bytes) +
                " bytes is below one sequence at the requested context (" +
                std::to_string(one->total_state_pool_bytes) +
                " aligned layout bytes)");
      }
      state_owner_ranges = std::move(best_layout->ranges);
      cache_geometry = std::move(best_layout->geometry);
      planned_state_bytes = best_layout->total_state_pool_bytes;
    }
  }

  // Budget optional persistent retained-logits pool inside the remaining
  // `cache_budget_bytes` when the backend declares support. Each physical
  // allocation is charged once in `planned_state_bytes` (covering unified
  // steady/peak and Metal steady/peak) and lives independently of reusable
  // projection scratch.
  RetainedLogitsPoolSpec retained_logits_pool{};
  if (requirements->retained_logits.has_value()) {
    const RetainedLogitsRequirement& rl_req = *requirements->retained_logits;
    if (!is_power_of_two(rl_req.alignment)) {
      return fail(ErrorCode::kInvalidArgument,
                  "retained logits alignment must be a power of two");
    }
    std::uint64_t elem_bytes = 0;
    switch (rl_req.encoding) {
      case Encoding::kF16:
      case Encoding::kBF16:
        elem_bytes = 2ULL;
        break;
      case Encoding::kF32:
        elem_bytes = 4ULL;
        break;
      default:
        return fail(ErrorCode::kInvalidArgument,
                    "retained logits encoding must be F16, BF16, or F32");
    }
    if (model.vocabulary_size > 0) {
      const auto raw_row = checked_mul(model.vocabulary_size, elem_bytes);
      const auto row_stride =
          raw_row ? align_up(*raw_row, rl_req.alignment) : std::nullopt;
      if (!row_stride || *row_stride == 0) {
        return fail(ErrorCode::kLimitExceeded,
                    "retained logits row byte accounting overflows");
      }
      retained_logits_pool.vocab_size = model.vocabulary_size;
      retained_logits_pool.row_stride_bytes = *row_stride;
      retained_logits_pool.alignment = rl_req.alignment;
      retained_logits_pool.encoding = rl_req.encoding;

      const std::uint64_t remaining_cache =
          settings.cache_budget_bytes > planned_state_bytes
              ? (settings.cache_budget_bytes - planned_state_bytes)
              : 0ULL;
      const std::uint64_t max_by_budget = remaining_cache / *row_stride;
      const std::uint64_t max_by_buf =
          device.max_buffer_length > 0
              ? (device.max_buffer_length / *row_stride)
              : max_by_budget;
      const std::uint64_t default_slots =
          std::max<std::uint64_t>(1ULL, settings.max_cache_entries) +
          static_cast<std::uint64_t>(effective_sequences);
      const std::uint64_t requested_slots =
          rl_req.max_slots > 0 ? static_cast<std::uint64_t>(rl_req.max_slots)
                               : default_slots;
      const std::uint64_t budgeted_slots =
          std::min({requested_slots, max_by_budget, max_by_buf,
                    static_cast<std::uint64_t>(
                        std::numeric_limits<std::uint32_t>::max())});
      if (budgeted_slots > 0) {
        const auto total_logits = checked_mul(budgeted_slots, *row_stride);
        const auto next_state =
            total_logits ? checked_add(planned_state_bytes, *total_logits)
                         : std::nullopt;
        if (!total_logits || !next_state) {
          return fail(ErrorCode::kLimitExceeded,
                      "retained logits pool byte accounting overflows");
        }
        std::uint32_t next_pool_buf = 0;
        for (const StateOwnerRange& r : state_owner_ranges) {
          if (r.total_bytes > 0) {
            next_pool_buf = std::max(next_pool_buf, r.buffer_index + 1U);
          }
        }
        retained_logits_pool.buffer_index = next_pool_buf;
        retained_logits_pool.offset = 0;
        retained_logits_pool.slot_count =
            static_cast<std::uint32_t>(budgeted_slots);
        retained_logits_pool.total_bytes = *total_logits;
        planned_state_bytes = *next_state;
      }
    }
  }

  std::uint64_t metal_ws_cap = device.recommended_max_working_set;
  std::uint64_t unified_cap = device.unified_memory_bytes;
  if (live_ledger != nullptr) {
    const std::uint64_t ledger_metal_rem =
        live_ledger->metal_working_set_capacity() -
        live_ledger->metal_working_set_reserved();
    const std::uint64_t ledger_uni_rem =
        live_ledger->unified_capacity() - live_ledger->unified_reserved();
    metal_ws_cap = (metal_ws_cap == 0)
                       ? ledger_metal_rem
                       : std::min(metal_ws_cap, ledger_metal_rem);
    unified_cap = (unified_cap == 0) ? ledger_uni_rem
                                     : std::min(unified_cap, ledger_uni_rem);
  }
  const std::uint64_t non_scratch_metal =
      mapped_weights->total_mapped_bytes + *derived + planned_state_bytes;
  std::uint64_t initial_scratch_budget = 0;
  if (metal_ws_cap > 0) {
    initial_scratch_budget = (metal_ws_cap > non_scratch_metal)
                                 ? (metal_ws_cap - non_scratch_metal)
                                 : 1ULL;
  }
  if (unified_cap > 0) {
    const std::uint64_t uni_rem = (unified_cap > non_scratch_metal)
                                      ? (unified_cap - non_scratch_metal)
                                      : 1ULL;
    initial_scratch_budget = (initial_scratch_budget == 0)
                                 ? uni_rem
                                 : std::min(initial_scratch_budget, uni_rem);
  }

  ShapeEnvelope shape{.max_sequences = effective_sequences,
                      .max_batch_tokens = settings.max_batch_tokens,
                      .max_context_tokens = settings.max_context_tokens,
                      .metal_scratch_budget_bytes = initial_scratch_budget};

  // 6 & 7. Query shape costs and Metal baseline scratch schedule. If the full
  // working-set estimate (weights + state + cache transfers + overhead +
  // multi-slot scratch) exceeds device or live ledger working set, tighten
  // `metal_scratch_budget_bytes` by the exact excess and retry once so default
  // split-KV falls back cleanly to single-pass decode wherever single-pass
  // fits.
  auto shape_cost =
      implementation.shape_costs(model, device, shape, ExecutionTarget::kMetal);
  if (!shape_cost) {
    return std::unexpected(shape_cost.error());
  }
  std::optional<std::uint64_t> unified_metal_overhead;
  std::optional<std::uint64_t> transient_metal_prep;
  inference::HostStorageSpec host_spec = derive_host_storage_spec(
      model, settings, effective_sequences, tokenizer_resources);
  for (const StateOwnerRange& r : state_owner_ranges) {
    if (r.block_tokens > 0) {
      host_spec.kv_block_tokens = r.block_tokens;
      break;
    }
  }
  host_spec.max_retained_logits_slots = retained_logits_pool.slot_count;
  host_spec.physical_group_count = std::max<std::uint32_t>(
      1U, static_cast<std::uint32_t>(cache_geometry.physical_groups.size()));
  for (const PhysicalStateGroup& g : cache_geometry.physical_groups) {
    if (g.kind == CachePhysicalGroupKind::kFixedCheckpointSlots) {
      host_spec.max_gpu_checkpoint_slots =
          std::max(host_spec.max_gpu_checkpoint_slots, g.capacity_count);
    }
  }
  inference::HostStorageRequirements host_req =
      inference::compute_host_storage_requirements(host_spec);
  const inference::SessionStorageSpec session_spec =
      derive_session_storage_spec(settings, host_spec);
  const inference::SessionStorageRequirements session_req =
      inference::compute_session_storage_requirements(session_spec);

  std::optional<std::uint64_t> total_session_bytes = 0;
  if (settings.reserved_sessions > 0) {
    total_session_bytes = checked_mul(session_req.total_session_bytes,
                                      settings.reserved_sessions);
  }
  auto compute_host_overhead = [&](const inference::HostStorageRequirements& hr)
      -> std::optional<std::uint64_t> {
    auto sum = checked_add(*unified_metal_overhead, hr.total_host_bytes);
    return sum && total_session_bytes ? checked_add(*sum, *total_session_bytes)
                                      : std::nullopt;
  };

  EstimateInputs base_inputs{};
  Result<ScratchScheduleSpec> metal_schedule =
      fail(ErrorCode::kInconsistent, "uninitialized metal schedule");
  Result<ScratchLayoutPlan> metal_scratch_layout =
      fail(ErrorCode::kInconsistent, "uninitialized metal scratch layout");
  Result<CacheTransferResourceSpec> metal_transfer_spec =
      fail(ErrorCode::kInconsistent, "uninitialized metal transfer spec");
  Result<MemoryEstimate> metal_baseline_est =
      fail(ErrorCode::kInconsistent, "uninitialized metal estimate");

  for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt > 0) {
      shape_cost = implementation.shape_costs(model, device, shape,
                                              ExecutionTarget::kMetal);
      if (!shape_cost) {
        return std::unexpected(shape_cost.error());
      }
    }
    const auto backend_host_overhead = checked_add(
        requirements->host_overhead_bytes, shape_cost->host_overhead_bytes);
    unified_metal_overhead = backend_host_overhead
                                 ? checked_add(*backend_host_overhead,
                                               shape_cost->metal_overhead_bytes)
                                 : std::nullopt;
    transient_metal_prep =
        checked_add(requirements->transient_preparation_bytes,
                    shape_cost->transient_preparation_bytes);
    if (!unified_metal_overhead || !transient_metal_prep) {
      return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
    }
    std::optional<std::uint64_t> host_overhead =
        compute_host_overhead(host_req);
    if (!host_overhead) {
      return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
    }
    base_inputs = EstimateInputs{
        .source_weight_bytes = mapped_weights->total_mapped_bytes,
        .derived_weight_bytes = *derived,
        .state_bytes = planned_state_bytes,
        .host_overhead_bytes = *host_overhead,
        .metal_overhead_bytes = shape_cost->metal_overhead_bytes,
        .transient_metal_prep_bytes = *transient_metal_prep,
    };

    metal_schedule = implementation.scratch_schedule(model, device, shape,
                                                     ExecutionTarget::kMetal);
    if (!metal_schedule) {
      return std::unexpected(metal_schedule.error());
    }
    normalize_scratch_schedule_lifetimes(*metal_schedule, graph);
    ScratchScheduleSpec metal_baseline_schedule = *metal_schedule;
    ensure_final_row_handoff_buffers(metal_baseline_schedule, graph, model);
    metal_scratch_layout =
        plan_scratch_layout(metal_baseline_schedule, device.max_buffer_length);
    if (!metal_scratch_layout) {
      return std::unexpected(metal_scratch_layout.error());
    }
    metal_transfer_spec = plan_cache_transfer_resources(
        cache_geometry, *metal_scratch_layout, settings, effective_sequences,
        std::nullopt, device.max_buffer_length);
    if (!metal_transfer_spec) {
      return std::unexpected(metal_transfer_spec.error());
    }
    base_inputs.cache_transfer_bytes =
        metal_transfer_spec->dedicated_buffer_bytes;
    metal_baseline_est = compute_target_estimate(
        base_inputs, *metal_scratch_layout, std::nullopt,
        ExecutionTarget::kMetal, ExecutionTarget::kMetal);
    if (!metal_baseline_est) {
      return std::unexpected(metal_baseline_est.error());
    }

    if (attempt == 0) {
      std::uint64_t excess = 0;
      if (metal_ws_cap > 0 &&
          metal_baseline_est->metal_peak_bytes > metal_ws_cap) {
        excess = std::max(excess,
                          metal_baseline_est->metal_peak_bytes - metal_ws_cap);
      }
      if (unified_cap > 0 && metal_baseline_est->peak_bytes() > unified_cap) {
        excess =
            std::max(excess, metal_baseline_est->peak_bytes() - unified_cap);
      }
      if (excess > 0 && metal_scratch_layout->total_metal_bytes > 0) {
        const std::uint64_t tight_budget =
            metal_scratch_layout->total_metal_bytes > excess
                ? (metal_scratch_layout->total_metal_bytes - excess)
                : 1ULL;
        if (shape.metal_scratch_budget_bytes == 0 ||
            tight_budget < shape.metal_scratch_budget_bytes) {
          shape.metal_scratch_budget_bytes = tight_budget;
          continue;
        }
      }
    }
    break;
  }

  // 8. Evaluate ANE prefill policy, recommendations, and eligibility.
  const std::optional<AnePrefillCapability> ane_cap =
      implementation.ane_prefill_capability(model, device, shape);

  PrefillPlacementPreview preview;
  preview.requested_policy = settings.ane_prefill;
  preview.ane_available = ane_cap.has_value();
  preview.metal_only_steady_bytes = metal_baseline_est->steady_bytes();
  preview.metal_only_peak_bytes = metal_baseline_est->peak_bytes();

  bool ane_staged_slot_feasible = false;
  if (ane_cap.has_value()) {
    preview.ane_fresh_eligible = ane_fresh_qualifies(*ane_cap, preview.reasons);
    auto ane_reqs = planning_internal::compute_batch_transfer_requirements(
        cache_geometry, settings, effective_sequences, ane_cap);
    if (!ane_reqs) {
      return std::unexpected(ane_reqs.error());
    }
    const bool direct_possible = ane_cap->direct_shared_backing &&
                                 ane_cap->kv_output_encoding == Encoding::kF16;
    const bool declares_staged_kv =
        ane_cap->supports_staged_transfer || ane_cap->handoff_staging_bytes > 0;
    bool staged_slot_undersized = false;
    if (declares_staged_kv) {
      if (ane_cap->handoff_staging_bytes > 0) {
        const std::uint32_t slots =
            std::max<std::uint32_t>(1U, ane_cap->staging_slots);
        const std::uint64_t per_slot_bytes =
            ane_cap->handoff_staging_bytes / slots;
        ane_staged_slot_feasible =
            (per_slot_bytes >= ane_reqs->ane_staged_chunk_bytes);
        staged_slot_undersized = !ane_staged_slot_feasible;
      } else {
        ane_staged_slot_feasible = ane_cap->supports_staged_transfer;
      }
    }
    if (preview.ane_fresh_eligible && !direct_possible &&
        staged_slot_undersized) {
      preview.ane_fresh_eligible = false;
      preview.reasons.push_back(
          "ANE staged handoff per-slot capacity is smaller than one padded "
          "prefill chunk");
    }
    preview.ane_resumed_eligible =
        preview.ane_fresh_eligible && ane_cap->imports_prefix_from_metal;
    if (preview.ane_fresh_eligible && !preview.ane_resumed_eligible) {
      preview.reasons.push_back(
          "ANE prefill supports fresh prompts only; resumed prompts use Metal "
          "because prefix import from Metal is unavailable");
    }
    preview.measured_evidence = ane_cap->measured_evidence;
    // Under Auto, ANE prefill is recommended ONLY for fresh prompts when
    // measured overlap evidence favors ANE AND concurrency/overlap capacity
    // actually permits overlapping ANE prefill with active GPU decode. Auto
    // always retains existing Metal prefixes on the GPU.
    const bool overlap_capable =
        (effective_sequences >= 2U && ane_cap->supports_overlap_with_decode);
    if (ane_cap->measured_evidence.has_value()) {
      if (preview.ane_fresh_eligible && overlap_capable &&
          ane_cap->measured_evidence->prefers_ane_fresh) {
        preview.recommended_fresh_target = ExecutionTarget::kAne;
      } else if (preview.ane_fresh_eligible &&
                 ane_cap->measured_evidence->prefers_ane_fresh &&
                 !overlap_capable) {
        preview.reasons.push_back(
            "auto defaults to Metal because ANE overlap with active GPU decode "
            "requires at least 2 workers and decode-overlap support");
      }
      // Auto retains existing GPU prefixes on Metal even when
      // `prefers_ane_resumed` is set; Enabled may still choose ANE resumed
      // when `imports_prefix_from_metal` is true.
      preview.recommended_resumed_target = ExecutionTarget::kMetal;
      if (!ane_cap->measured_evidence->rationale.empty()) {
        preview.reasons.push_back(ane_cap->measured_evidence->rationale);
      }
    } else if (preview.ane_fresh_eligible) {
      preview.reasons.push_back(
          "no measured placement evidence favors ANE for this shape; auto "
          "defaults to Metal");
    }
  } else {
    preview.reasons.push_back(
        "execution implementation does not provide an ANE prefill path");
  }

  switch (settings.ane_prefill) {
    case AnePrefillPolicy::kDisabled:
      preview.selected_fresh_target = ExecutionTarget::kMetal;
      preview.selected_resumed_target = ExecutionTarget::kMetal;
      preview.policy_accepted = true;
      preview.reasons.push_back(
          "ANE prefill disabled by policy; using Metal exclusively with zero "
          "ANE memory reserved");
      break;
    case AnePrefillPolicy::kAuto:
      preview.selected_fresh_target = preview.recommended_fresh_target;
      preview.selected_resumed_target = ExecutionTarget::kMetal;
      preview.policy_accepted = true;
      break;
    case AnePrefillPolicy::kEnabled:
      if (!preview.ane_fresh_eligible) {
        preview.selected_fresh_target = ExecutionTarget::kMetal;
        preview.selected_resumed_target = ExecutionTarget::kMetal;
        preview.policy_accepted = false;
        preview.reasons.push_back(
            "ANE prefill policy 'enabled' rejected because no full ANE prefill "
            "path qualifies");
      } else {
        preview.selected_fresh_target = ExecutionTarget::kAne;
        preview.selected_resumed_target = preview.ane_resumed_eligible
                                              ? ExecutionTarget::kAne
                                              : ExecutionTarget::kMetal;
        preview.policy_accepted = true;
        if (preview.recommended_fresh_target == ExecutionTarget::kMetal) {
          preview.reasons.push_back(
              "ANE prefill forced by 'enabled' policy even though Metal is "
              "recommended");
        }
      }
      break;
  }

  // 9. Compute selected scratch layout across the union of EVERY selected
  // execution target (fresh, resumed, and Metal decode/fallback) and compute
  // the final reconciled MemoryEstimate.
  const bool uses_ane =
      preview.selected_fresh_target == ExecutionTarget::kAne ||
      preview.selected_resumed_target == ExecutionTarget::kAne;
  if (uses_ane && ane_cap.has_value()) {
    const bool want_direct = ane_cap->direct_shared_backing &&
                             ane_cap->kv_output_encoding == Encoding::kF16;
    const bool want_staged = ane_staged_slot_feasible;
    bool direct_promoted = false;
    if (want_direct) {
      auto shared_layout = plan_cache_memory_layout(
          model, *requirements, shape, device, settings,
          /*promote_direct_ane_shared_fp16=*/true, want_staged);
      if (shared_layout && shared_layout->total_state_pool_bytes +
                                   retained_logits_pool.total_bytes <=
                               settings.cache_budget_bytes) {
        state_owner_ranges = std::move(shared_layout->ranges);
        cache_geometry = std::move(shared_layout->geometry);
        if (retained_logits_pool.slot_count > 0) {
          std::uint32_t next_pool_buf = 0;
          for (const StateOwnerRange& r : state_owner_ranges) {
            if (r.total_bytes > 0) {
              next_pool_buf = std::max(next_pool_buf, r.buffer_index + 1U);
            }
          }
          retained_logits_pool.buffer_index = next_pool_buf;
        }
        planned_state_bytes = shared_layout->total_state_pool_bytes +
                              retained_logits_pool.total_bytes;
        base_inputs.state_bytes = planned_state_bytes;
        direct_promoted = true;
      } else {
        cache_geometry.supports_staged_ane_kv = want_staged;
      }
    } else {
      cache_geometry.supports_staged_ane_kv = want_staged;
    }
    if (!direct_promoted && !want_staged &&
        (ane_cap->direct_shared_backing || ane_cap->supports_staged_transfer ||
         ane_cap->handoff_staging_bytes > 0)) {
      return fail(ErrorCode::kResourceExhausted,
                  "neither direct shared FP16 nor feasible staged ANE KV "
                  "transfer fits the cache and staging budgets");
    }
  }
  ScratchLayoutPlan selected_scratch_layout = *metal_scratch_layout;
  if (uses_ane) {
    auto ane_schedule = implementation.scratch_schedule(model, device, shape,
                                                        ExecutionTarget::kAne);
    if (!ane_schedule) {
      return std::unexpected(ane_schedule.error());
    }
    normalize_scratch_schedule_lifetimes(*ane_schedule, graph);
    ScratchScheduleSpec combined_schedule = build_combined_scratch_schedule(
        *metal_schedule, *ane_schedule, ane_cap, preview.selected_fresh_target,
        preview.selected_resumed_target, graph);
    normalize_scratch_schedule_lifetimes(combined_schedule, graph);
    ensure_final_row_handoff_buffers(combined_schedule, graph, model);
    auto planned =
        plan_scratch_layout(combined_schedule, device.max_buffer_length);
    if (!planned) {
      return std::unexpected(planned.error());
    }
    selected_scratch_layout = std::move(*planned);
  }

  auto selected_transfer_spec = plan_cache_transfer_resources(
      cache_geometry, selected_scratch_layout, settings, effective_sequences,
      uses_ane ? ane_cap : std::nullopt, device.max_buffer_length);
  if (!selected_transfer_spec) {
    return std::unexpected(selected_transfer_spec.error());
  }
  cache_geometry.transfer_resources = *selected_transfer_spec;

  if (selected_scratch_layout.placements.size() >
      host_spec.max_scratch_placements) {
    host_spec.max_scratch_placements =
        selected_scratch_layout.placements.size();
    host_req = inference::compute_host_storage_requirements(host_spec);
    auto updated_overhead = compute_host_overhead(host_req);
    if (!updated_overhead) {
      return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
    }
    base_inputs.host_overhead_bytes = *updated_overhead;
    auto refreshed_metal = compute_target_estimate(
        base_inputs, *metal_scratch_layout, std::nullopt,
        ExecutionTarget::kMetal, ExecutionTarget::kMetal);
    if (!refreshed_metal) {
      return std::unexpected(refreshed_metal.error());
    }
    preview.metal_only_steady_bytes = refreshed_metal->steady_bytes();
    preview.metal_only_peak_bytes = refreshed_metal->peak_bytes();
  }

  EstimateInputs selected_inputs = base_inputs;
  selected_inputs.cache_transfer_bytes =
      selected_transfer_spec->dedicated_buffer_bytes;
  auto selected_est = compute_target_estimate(
      selected_inputs, selected_scratch_layout, ane_cap,
      preview.selected_fresh_target, preview.selected_resumed_target);
  if (!selected_est) {
    return std::unexpected(selected_est.error());
  }

  preview.selected_steady_bytes = selected_est->steady_bytes();
  preview.selected_peak_bytes = selected_est->peak_bytes();
  preview.steady_delta_bytes = saturating_signed_delta(
      preview.selected_steady_bytes, preview.metal_only_steady_bytes);
  preview.peak_delta_bytes = saturating_signed_delta(
      preview.selected_peak_bytes, preview.metal_only_peak_bytes);

  auto fresh_prefill_schedule =
      std::make_shared<const PhaseSchedule>(build_phase_schedule(
          graph, *requirements, selected_scratch_layout,
          ExecutionPhase::kPrefill, preview.selected_fresh_target));
  std::shared_ptr<const PhaseSchedule> resumed_prefill_schedule;
  if (preview.selected_resumed_target == preview.selected_fresh_target) {
    // Share the identical compiled schedule when fresh and resumed targets
    // match.
    resumed_prefill_schedule = fresh_prefill_schedule;
  } else {
    resumed_prefill_schedule =
        std::make_shared<const PhaseSchedule>(build_phase_schedule(
            graph, *requirements, selected_scratch_layout,
            ExecutionPhase::kPrefill, preview.selected_resumed_target));
  }
  std::shared_ptr<const PhaseSchedule> fallback_prefill_schedule;
  if (preview.selected_fresh_target == ExecutionTarget::kMetal) {
    fallback_prefill_schedule = fresh_prefill_schedule;
  } else if (preview.selected_resumed_target == ExecutionTarget::kMetal) {
    fallback_prefill_schedule = resumed_prefill_schedule;
  } else if (ane_cap.has_value() &&
             ane_cap->retained_metal_fallback_bytes > 0) {
    fallback_prefill_schedule =
        std::make_shared<const PhaseSchedule>(build_phase_schedule(
            graph, *requirements, selected_scratch_layout,
            ExecutionPhase::kPrefill, ExecutionTarget::kMetal));
  }
  auto decode_schedule = std::make_shared<const PhaseSchedule>(
      build_phase_schedule(graph, *requirements, selected_scratch_layout,
                           ExecutionPhase::kDecode, ExecutionTarget::kMetal));

  ExecutionPlan::Data plan_data;
  plan_data.format_version = planning_internal::kExecutionPlanFormatVersion;
  plan_data.graph_id = graph.graph_id;
  plan_data.artifact_id = model.artifact.manifest.id;
  plan_data.selection = model.selection;
  plan_data.implementation_id = std::string(implementation.id());
  plan_data.implementation_version = implementation.version();
  plan_data.backend_compatibility_key =
      implementation.backend_compatibility_key(device);
  plan_data.device_registry_id = device.registry_id;
  plan_data.device_page_size = device.page_size;
  plan_data.device_max_buffer_length = device.max_buffer_length;
  plan_data.os_build = device.os_build;
  plan_data.diagnostic_mode = settings.diagnostic_mode;
  plan_data.settings = settings;
  plan_data.requested_ane_prefill_policy = settings.ane_prefill;
  plan_data.effective_max_sequences = effective_sequences;
  plan_data.ane_capability = ane_cap;
  plan_data.mapped_source_weights = std::move(*mapped_weights);
  plan_data.transform_assets = std::move(transform_assets);
  plan_data.requirements = std::move(*requirements);
  // Qualify direct shared FP16 and staged ANE KV handoff on the compiled
  // physical planes.
  if (uses_ane && ane_cap.has_value()) {
    bool all_kv_direct = false;
    bool saw_kv_plane = false;
    const std::uint64_t req_align =
        std::max<std::uint64_t>(1ULL, ane_cap->kv_output_alignment);
    for (CachePlaneSpec& p : cache_geometry.planes) {
      if (p.kind == CachePlaneKind::kKey || p.kind == CachePlaneKind::kValue) {
        saw_kv_plane = true;
        const bool plane_ok =
            ane_cap->direct_shared_backing &&
            p.access == CacheStorageAccess::kSharedCpuGpu &&
            p.encoding == Encoding::kF16 &&
            ane_cap->kv_output_encoding == Encoding::kF16 &&
            p.order == CachePlaneOrder::kPageTokenHeadChannel &&
            (p.base_offset % req_align) == 0ULL &&
            (p.page_or_slot_stride_bytes % req_align == 0ULL ||
             req_align <= 256ULL) &&
            p.page_or_slot_stride_bytes ==
                static_cast<std::uint64_t>(p.rows_per_page) *
                    p.row_stride_bytes;
        p.direct_ane_compatible = plane_ok;
        all_kv_direct = saw_kv_plane ? (all_kv_direct || plane_ok) : false;
      } else {
        p.direct_ane_compatible = false;
      }
    }
    if (saw_kv_plane) {
      all_kv_direct = true;
      for (const CachePlaneSpec& p : cache_geometry.planes) {
        if ((p.kind == CachePlaneKind::kKey ||
             p.kind == CachePlaneKind::kValue) &&
            !p.direct_ane_compatible) {
          all_kv_direct = false;
          break;
        }
      }
    }
    cache_geometry.supports_direct_ane_kv =
        ane_cap->direct_shared_backing && all_kv_direct;
    cache_geometry.supports_staged_ane_kv = ane_staged_slot_feasible;
  }

  // Compute full capacity-inclusive digest for `CachePoolGeometry`.
  {
    std::vector<JsonValue> pg_j;
    pg_j.reserve(cache_geometry.physical_groups.size());
    for (const PhysicalStateGroup& g : cache_geometry.physical_groups) {
      pg_j.push_back(JsonValue::make_object({
          {"gid", JsonValue::make_unsigned(g.group_id)},
          {"kind",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(g.kind))},
          {"acc",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(g.access))},
          {"ptok", JsonValue::make_unsigned(g.logical_page_tokens)},
          {"win", JsonValue::make_unsigned(g.window_tokens)},
          {"ovl", JsonValue::make_unsigned(g.overlap_tokens)},
          {"cap", JsonValue::make_unsigned(g.capacity_count)},
          {"wrk", JsonValue::make_unsigned(g.working_slot_count)},
          {"ret", JsonValue::make_unsigned(g.retained_checkpoint_slot_count)},
          {"bpg", JsonValue::make_unsigned(g.bytes_per_page_or_slot)},
          {"tot", JsonValue::make_unsigned(g.total_group_bytes)},
      }));
    }
    std::vector<JsonValue> pl_j;
    pl_j.reserve(cache_geometry.planes.size());
    for (const CachePlaneSpec& p : cache_geometry.planes) {
      pl_j.push_back(JsonValue::make_object({
          {"pi", JsonValue::make_unsigned(p.plane_index)},
          {"pg", JsonValue::make_unsigned(p.physical_group_id)},
          {"kind",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.kind))},
          {"acc",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.access))},
          {"enc",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.encoding))},
          {"buf", JsonValue::make_unsigned(p.buffer_index)},
          {"off", JsonValue::make_unsigned(p.base_offset)},
          {"tot", JsonValue::make_unsigned(p.total_bytes)},
          {"cnt", JsonValue::make_unsigned(p.page_or_slot_count)},
          {"dane", JsonValue::make_bool(p.direct_ane_compatible)},
      }));
    }
    const std::string gtxt = internal::write_json(JsonValue::make_object({
        {"ptok", JsonValue::make_unsigned(cache_geometry.logical_page_tokens)},
        {"tile",
         JsonValue::make_unsigned(cache_geometry.attention_tile_tokens)},
        {"vmpg", JsonValue::make_unsigned(cache_geometry.vm_page_size)},
        {"dane", JsonValue::make_bool(cache_geometry.supports_direct_ane_kv)},
        {"sane", JsonValue::make_bool(cache_geometry.supports_staged_ane_kv)},
        {"pgs", JsonValue::make_array(std::move(pg_j))},
        {"pls", JsonValue::make_array(std::move(pl_j))},
    }));
    const auto ghash = internal::sha256(internal::as_bytes(gtxt));
    std::uint64_t gd = 0;
    for (std::size_t i = 0; i < 8; ++i) {
      gd = (gd << 8U) | static_cast<std::uint64_t>(ghash[i]);
    }
    cache_geometry.geometry_digest = (gd == 0) ? 1ULL : gd;
  }

  plan_data.state_owner_ranges = std::move(state_owner_ranges);
  plan_data.cache_geometry = std::move(cache_geometry);
  plan_data.retained_logits_pool = retained_logits_pool;
  plan_data.state_layout = compile_prepared_state_layout(
      model, plan_data.state_owner_ranges, &plan_data.cache_geometry);
  {
    const DecodeLookaheadPlan cand_dla =
        implementation.decode_lookahead_plan(model, device, shape);
    const bool state_supports_private_append =
        plan_data.state_layout.all_uniform_full_history &&
        std::all_of(plan_data.cache_geometry.physical_groups.begin(),
                    plan_data.cache_geometry.physical_groups.end(),
                    [](const PhysicalStateGroup& g) noexcept {
                      return g.kind ==
                             CachePhysicalGroupKind::kFullHistoryPages;
                    });
    if (cand_dla.enabled && state_supports_private_append &&
        cand_dla.max_lead_steps == 1U && cand_dla.selected_id_slots >= 3U &&
        cand_dla.page_table_views_per_sequence >= 2U &&
        selected_scratch_layout.output_slots >= 2U &&
        selected_scratch_layout.staging_slots >= 2U) {
      plan_data.decode_lookahead = cand_dla;
    } else {
      plan_data.decode_lookahead = DecodeLookaheadPlan{};
    }
  }
  plan_data.prefill_schedule = std::move(fresh_prefill_schedule);
  plan_data.resumed_prefill_schedule = std::move(resumed_prefill_schedule);
  plan_data.fallback_prefill_schedule = std::move(fallback_prefill_schedule);
  plan_data.decode_schedule = std::move(decode_schedule);
  plan_data.scratch_layout = std::move(selected_scratch_layout);
  plan_data.tokenizer_resources = tokenizer_resources;
  plan_data.host_storage_spec = host_spec;
  plan_data.host_storage_requirements = host_req;
  plan_data.session_storage_spec = session_spec;
  plan_data.session_storage_requirements = session_req;
  plan_data.estimate = *selected_est;
  plan_data.prefill_preview = std::move(preview);
  plan_data.plan_id =
      planning_internal::compute_execution_plan_id(model, plan_data);

  if (active_plan_for_reload_check != nullptr) {
    plan_data.prefill_preview.reload_required =
        (active_plan_for_reload_check->plan_id() != plan_data.plan_id);
  } else {
    plan_data.prefill_preview.reload_required = false;
  }

  return planning_internal::ExecutionPlanAccess::make(std::move(plan_data));
}

std::vector<AssessmentReason> check_live_budgets(
    const MemoryEstimate& estimate, const DeviceCapabilities& device,
    const ReservationLedger& ledger, std::string_view label_prefix) {
  std::vector<AssessmentReason> reasons;
  const std::uint64_t unified_peak = estimate.peak_bytes();
  const std::uint64_t metal_peak = estimate.metal_peak_bytes;

  if (device.unified_memory_bytes > 0 &&
      unified_peak > device.unified_memory_bytes) {
    reasons.push_back({ErrorCode::kResourceExhausted,
                       std::string(label_prefix) + "unified load peak " +
                           std::to_string(unified_peak) +
                           " bytes exceeds device unified memory " +
                           std::to_string(device.unified_memory_bytes)});
  }
  if (metal_peak > device.recommended_max_working_set) {
    reasons.push_back(
        {ErrorCode::kResourceExhausted,
         std::string(label_prefix) + "Metal peak " +
             std::to_string(metal_peak) +
             " bytes exceeds the device's recommended working set " +
             std::to_string(device.recommended_max_working_set)});
  }
  const std::uint64_t unified_remaining =
      ledger.unified_capacity() - ledger.unified_reserved();
  if (unified_peak > unified_remaining) {
    reasons.push_back({ErrorCode::kResourceExhausted,
                       std::string(label_prefix) + "unified peak " +
                           std::to_string(unified_peak) +
                           " bytes exceeds the " +
                           std::to_string(unified_remaining) +
                           " unified bytes not currently reserved"});
  }
  const std::uint64_t metal_remaining =
      ledger.metal_working_set_capacity() - ledger.metal_working_set_reserved();
  if (metal_peak > metal_remaining) {
    reasons.push_back({ErrorCode::kResourceExhausted,
                       std::string(label_prefix) + "Metal working set peak " +
                           std::to_string(metal_peak) + " bytes exceeds the " +
                           std::to_string(metal_remaining) +
                           " Metal working set bytes not currently reserved"});
  }
  return reasons;
}

std::shared_ptr<const LoadPlan::Data> make_load_plan_data(
    const ExecutionPlan& plan, bool clear_execution_plan_id = false) {
  const ExecutionPlan::Data& d =
      planning_internal::ExecutionPlanAccess::data(plan);
  return std::make_shared<const LoadPlan::Data>(LoadPlan::Data{
      .artifact = d.artifact_id,
      .selection = d.selection,
      .settings = d.settings,
      .execution_plan_id = clear_execution_plan_id ? std::string{} : d.plan_id,
      .implementation_id = d.implementation_id,
      .implementation_version = d.implementation_version,
      .backend_compatibility_key = d.backend_compatibility_key,
      .device_registry_id = d.device_registry_id,
      .requirements = d.requirements,
      .state_owner_ranges = d.state_owner_ranges,
      .cache_geometry = d.cache_geometry,
      .retained_logits_pool = d.retained_logits_pool,
      .state_layout = d.state_layout,
      .prefill_schedule = d.prefill_schedule,
      .resumed_prefill_schedule = d.resumed_prefill_schedule,
      .fallback_prefill_schedule = d.fallback_prefill_schedule,
      .decode_schedule = d.decode_schedule,
      .mapped_source_weights = d.mapped_source_weights,
      .scratch_layout = d.scratch_layout,
      .transform_assets = d.transform_assets,
      .program_assets = d.program_assets,
      .prefill_preview = d.prefill_preview,
      .ane_capability = d.ane_capability,
      .decode_lookahead = d.decode_lookahead,
      .estimate = d.estimate,
      .tokenizer_resources = d.tokenizer_resources,
      .host_storage_spec = d.host_storage_spec,
      .host_storage_requirements = d.host_storage_requirements,
      .session_storage_spec = d.session_storage_spec,
      .session_storage_requirements = d.session_storage_requirements,
      .max_sequences = d.effective_max_sequences,
      .max_context_tokens = d.settings.max_context_tokens,
  });
}

}  // namespace

namespace planning_internal {

std::string compute_execution_plan_id(const models::ResolvedModel& model,
                                      const ExecutionPlan::Data& plan) {
  std::vector<JsonValue> extra_components;
  extra_components.reserve(plan.selection.extra_components.size());
  for (const models::ComponentKind comp : plan.selection.extra_components) {
    extra_components.push_back(
        JsonValue::make_unsigned(static_cast<std::uint64_t>(comp)));
  }

  std::vector<JsonValue> transform_keys;
  transform_keys.reserve(plan.transform_assets.size());
  for (const TransformAssetBinding& tx : plan.transform_assets) {
    transform_keys.push_back(JsonValue::make_object({
        {"id", JsonValue::make_unsigned(tx.transform_id)},
        {"key", JsonValue::make_string(tx.derived_key)},
        {"bytes", JsonValue::make_unsigned(tx.output_bytes)},
        {"align", JsonValue::make_unsigned(tx.alignment)},
        {"enc", JsonValue::make_unsigned(
                    static_cast<std::uint64_t>(tx.output_encoding))},
    }));
  }

  std::vector<JsonValue> span_summary;
  span_summary.reserve(plan.mapped_source_weights.spans.size());
  for (const MappedWeightSpan& span : plan.mapped_source_weights.spans) {
    span_summary.push_back(JsonValue::make_object({
        {"file", JsonValue::make_unsigned(span.file_index)},
        {"off", JsonValue::make_unsigned(span.map_offset)},
        {"len", JsonValue::make_unsigned(span.map_length)},
    }));
  }

  std::vector<JsonValue> state_summary;
  state_summary.reserve(plan.state_owner_ranges.size());
  for (const StateOwnerRange& range : plan.state_owner_ranges) {
    std::vector<JsonValue> aliases;
    aliases.reserve(range.alias_state_ids.size());
    for (const std::uint32_t aid : range.alias_state_ids) {
      aliases.push_back(JsonValue::make_unsigned(aid));
    }
    state_summary.push_back(JsonValue::make_object({
        {"owner", JsonValue::make_unsigned(range.owner_id)},
        {"primary", JsonValue::make_unsigned(range.primary_state_id)},
        {"aliases", JsonValue::make_array(std::move(aliases))},
        {"pgrp", JsonValue::make_unsigned(range.physical_group_id)},
        {"acc", JsonValue::make_unsigned(
                    static_cast<std::uint64_t>(range.storage_access))},
        {"buf", JsonValue::make_unsigned(range.buffer_index)},
        {"off", JsonValue::make_unsigned(range.offset)},
        {"per_seq", JsonValue::make_unsigned(range.per_sequence_bytes)},
        {"total", JsonValue::make_unsigned(range.total_bytes)},
        {"align", JsonValue::make_unsigned(range.alignment)},
        {"enc",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(range.encoding))},
        {"blk_tok", JsonValue::make_unsigned(range.block_tokens)},
        {"div", JsonValue::make_unsigned(range.token_to_row_divisor)},
        {"blk_stride", JsonValue::make_unsigned(range.block_stride_bytes)},
        {"blk_cnt", JsonValue::make_unsigned(range.block_count)},
        {"p0", JsonValue::make_unsigned(range.first_plane_index)},
        {"pc", JsonValue::make_unsigned(range.plane_count)},
    }));
  }

  std::vector<JsonValue> scratch_arenas_summary;
  scratch_arenas_summary.reserve(plan.scratch_layout.arenas.size());
  for (const ScratchArenaSpec& arena : plan.scratch_layout.arenas) {
    scratch_arenas_summary.push_back(JsonValue::make_object({
        {"id", JsonValue::make_unsigned(arena.arena_id)},
        {"target",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(arena.target))},
        {"whole", JsonValue::make_bool(arena.whole_buffer)},
        {"cpu", JsonValue::make_bool(arena.cpu_visible)},
        {"metal", JsonValue::make_bool(arena.metal_resident)},
        {"bytes", JsonValue::make_unsigned(arena.size_bytes)},
        {"align", JsonValue::make_unsigned(arena.alignment)},
    }));
  }

  std::vector<JsonValue> scratch_placements_summary;
  scratch_placements_summary.reserve(plan.scratch_layout.placements.size());
  for (const ScratchPlacement& p : plan.scratch_layout.placements) {
    scratch_placements_summary.push_back(JsonValue::make_object({
        {"id", JsonValue::make_unsigned(p.buffer_id)},
        {"arena", JsonValue::make_unsigned(p.arena_id)},
        {"off", JsonValue::make_unsigned(p.offset)},
        {"sz", JsonValue::make_unsigned(p.size_bytes)},
        {"phase",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.phase))},
        {"target",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.target))},
        {"role", JsonValue::make_unsigned(static_cast<std::uint64_t>(p.role))},
        {"slot", JsonValue::make_unsigned(p.slot_index)},
    }));
  }

  const auto summarize_schedule = [](const PhaseSchedule* sched) {
    if (sched == nullptr) {
      return JsonValue::make_object({{"present", JsonValue::make_bool(false)}});
    }
    std::vector<JsonValue> steps;
    steps.reserve(sched->steps.size());
    for (const ScheduledStep& s : sched->steps) {
      std::vector<JsonValue> scratch_ids;
      scratch_ids.reserve(s.scratch_buffer_ids.size());
      for (const std::uint32_t bid : s.scratch_buffer_ids) {
        scratch_ids.push_back(JsonValue::make_unsigned(bid));
      }
      steps.push_back(JsonValue::make_object({
          {"idx", JsonValue::make_unsigned(s.step_index)},
          {"op", JsonValue::make_unsigned(s.graph_op_id)},
          {"tgt",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(s.target))},
          {"scratch", JsonValue::make_array(std::move(scratch_ids))},
      }));
    }
    return JsonValue::make_object({
        {"present", JsonValue::make_bool(true)},
        {"phase",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(sched->phase))},
        {"default_target", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                               sched->default_target))},
        {"steps", JsonValue::make_array(std::move(steps))},
    });
  };

  // Note: requested `settings.ane_prefill` policy is intentionally EXCLUDED
  // from `plan_id` so switching policies that resolve to the identical
  // effective targets and layout (e.g. Auto -> Disabled on Metal) reuses the
  // exact immutable plan without triggering reload.
  std::vector<JsonValue::Member> members = {
      {"format_version", JsonValue::make_unsigned(plan.format_version)},
      {"graph_id", JsonValue::make_string(plan.graph_id)},
      {"artifact_id", JsonValue::make_string(plan.artifact_id.hex)},
      {"family", JsonValue::make_string(model.family)},
      {"architecture", JsonValue::make_string(model.architecture)},
      {"entry_point", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                          plan.selection.entry_point))},
      {"extra_components", JsonValue::make_array(std::move(extra_components))},
      {"implementation_id", JsonValue::make_string(plan.implementation_id)},
      {"implementation_version",
       JsonValue::make_unsigned(plan.implementation_version)},
      {"backend_compatibility_key",
       JsonValue::make_string(plan.backend_compatibility_key)},
      {"device_registry_id", JsonValue::make_unsigned(plan.device_registry_id)},
      {"device_page_size", JsonValue::make_unsigned(plan.device_page_size)},
      {"device_max_buffer_length",
       JsonValue::make_unsigned(plan.device_max_buffer_length)},
      {"os_build", JsonValue::make_string(plan.os_build)},
      {"diagnostic_mode", JsonValue::make_bool(plan.diagnostic_mode)},
      {"selected_fresh_target",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(
           plan.prefill_preview.selected_fresh_target))},
      {"selected_resumed_target",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(
           plan.prefill_preview.selected_resumed_target))},
      {"ane_fresh_eligible",
       JsonValue::make_bool(plan.prefill_preview.ane_fresh_eligible)},
      {"ane_resumed_eligible",
       JsonValue::make_bool(plan.prefill_preview.ane_resumed_eligible)},
      {"cache_budget_bytes",
       JsonValue::make_unsigned(plan.settings.cache_budget_bytes)},
      {"worker_limit", JsonValue::make_unsigned(plan.settings.worker_limit)},
      {"effective_max_sequences",
       JsonValue::make_unsigned(plan.effective_max_sequences)},
      {"max_context_tokens",
       JsonValue::make_unsigned(plan.settings.max_context_tokens)},
      {"max_batch_tokens",
       JsonValue::make_unsigned(plan.settings.max_batch_tokens)},
      {"max_output_tokens",
       JsonValue::make_unsigned(plan.host_storage_spec.max_output_tokens)},
      {"max_output_text_bytes",
       JsonValue::make_unsigned(plan.host_storage_spec.max_output_text_bytes)},
      {"max_output_queue_bytes",
       JsonValue::make_unsigned(plan.host_storage_spec.max_output_queue_bytes)},
      {"max_in_flight_requests",
       JsonValue::make_unsigned(plan.host_storage_spec.max_in_flight_requests)},
      {"scratch_pool_size",
       JsonValue::make_unsigned(plan.host_storage_spec.scratch_pool_size)},
      {"max_cache_entries",
       JsonValue::make_unsigned(plan.host_storage_spec.max_cache_entries)},
      {"max_state_owners",
       JsonValue::make_unsigned(plan.host_storage_spec.max_state_owners)},
      {"max_checkpoints_per_owner",
       JsonValue::make_unsigned(
           plan.host_storage_spec.max_checkpoints_per_owner)},
      {"max_stop_strings",
       JsonValue::make_unsigned(plan.host_storage_spec.max_stop_strings)},
      {"max_stop_string_bytes",
       JsonValue::make_unsigned(plan.host_storage_spec.max_stop_string_bytes)},
      {"max_stop_tokens",
       JsonValue::make_unsigned(plan.host_storage_spec.max_stop_tokens)},
      {"max_in_flight_submissions",
       JsonValue::make_unsigned(
           plan.host_storage_spec.max_in_flight_submissions)},
      {"max_scratch_placements",
       JsonValue::make_unsigned(plan.host_storage_spec.max_scratch_placements)},
      {"kv_block_tokens",
       JsonValue::make_unsigned(plan.host_storage_spec.kv_block_tokens)},
      {"max_retained_logits_slots",
       JsonValue::make_unsigned(
           plan.host_storage_spec.max_retained_logits_slots)},
      {"gpu_retained_checkpoint_slots",
       JsonValue::make_unsigned(plan.settings.gpu_retained_checkpoint_slots)},
      {"extra_paged_cache_pages",
       JsonValue::make_unsigned(plan.settings.extra_paged_cache_pages)},
      {"cache_geometry_digest",
       JsonValue::make_unsigned(plan.cache_geometry.geometry_digest)},
      {"state_layout_digest",
       JsonValue::make_unsigned(plan.state_layout.layout_digest)},
      {"reserved_sessions",
       JsonValue::make_unsigned(plan.settings.reserved_sessions)},
      {"session_max_history_messages",
       JsonValue::make_unsigned(
           plan.session_storage_spec.max_history_messages)},
      {"session_max_history_text_bytes",
       JsonValue::make_unsigned(
           plan.session_storage_spec.max_history_text_bytes)},
      {"session_tool_count",
       JsonValue::make_unsigned(plan.session_storage_spec.tool_count)},
      {"session_retained_tool_text_bytes",
       JsonValue::make_unsigned(
           plan.session_storage_spec.retained_tool_text_bytes)},
      {"session_shared_prefix_scope_bytes",
       JsonValue::make_unsigned(
           plan.session_storage_spec.shared_prefix_scope_bytes)},
      {"tokenizer_resident_bytes",
       JsonValue::make_unsigned(
           plan.host_storage_spec.tokenizer_resources.resident_mapped_bytes)},
      {"tokenizer_binding_bytes",
       JsonValue::make_unsigned(
           plan.host_storage_spec.tokenizer_resources.runtime_binding_bytes)},
      {"tokenizer_encode_scratch_bytes",
       JsonValue::make_unsigned(plan.host_storage_spec.tokenizer_resources
                                    .scratch_bytes_per_encode)},
      {"tokenizer_decode_state_bytes",
       JsonValue::make_unsigned(plan.host_storage_spec.tokenizer_resources
                                    .decoder_bytes_per_stream)},
      {"prefill_decode_overlap",
       JsonValue::make_bool(plan.scratch_layout.prefill_decode_overlap)},
      {"prediction_slots",
       JsonValue::make_unsigned(plan.scratch_layout.prediction_slots)},
      {"output_slots",
       JsonValue::make_unsigned(plan.scratch_layout.output_slots)},
      {"state_slots",
       JsonValue::make_unsigned(plan.scratch_layout.state_slots)},
      {"staging_slots",
       JsonValue::make_unsigned(plan.scratch_layout.staging_slots)},
      {"decode_lookahead",
       JsonValue::make_object({
           {"enabled", JsonValue::make_bool(plan.decode_lookahead.enabled)},
           {"max_lead_steps",
            JsonValue::make_unsigned(plan.decode_lookahead.max_lead_steps)},
           {"selected_id_slots",
            JsonValue::make_unsigned(plan.decode_lookahead.selected_id_slots)},
           {"page_table_views_per_sequence",
            JsonValue::make_unsigned(
                plan.decode_lookahead.page_table_views_per_sequence)},
       })},
      {"prefill_schedule", summarize_schedule(plan.prefill_schedule.get())},
      {"resumed_prefill_schedule",
       summarize_schedule(plan.resumed_prefill_schedule.get())},
      {"fallback_prefill_schedule",
       summarize_schedule(plan.fallback_prefill_schedule.get())},
      {"decode_schedule", summarize_schedule(plan.decode_schedule.get())},
      {"mapped_spans", JsonValue::make_array(std::move(span_summary))},
      {"transforms", JsonValue::make_array(std::move(transform_keys))},
      {"state_ranges", JsonValue::make_array(std::move(state_summary))},
      {"retained_logits_pool",
       JsonValue::make_object({
           {"buf",
            JsonValue::make_unsigned(plan.retained_logits_pool.buffer_index)},
           {"off", JsonValue::make_unsigned(plan.retained_logits_pool.offset)},
           {"slots",
            JsonValue::make_unsigned(plan.retained_logits_pool.slot_count)},
           {"vocab",
            JsonValue::make_unsigned(plan.retained_logits_pool.vocab_size)},
           {"stride", JsonValue::make_unsigned(
                          plan.retained_logits_pool.row_stride_bytes)},
           {"total",
            JsonValue::make_unsigned(plan.retained_logits_pool.total_bytes)},
           {"align",
            JsonValue::make_unsigned(plan.retained_logits_pool.alignment)},
           {"enc", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                       plan.retained_logits_pool.encoding))},
       })},
      {"scratch_arenas",
       JsonValue::make_array(std::move(scratch_arenas_summary))},
      {"scratch_placements",
       JsonValue::make_array(std::move(scratch_placements_summary))},
  };
  if (plan.ane_capability.has_value() &&
      (plan.prefill_preview.selected_fresh_target == ExecutionTarget::kAne ||
       plan.prefill_preview.selected_resumed_target == ExecutionTarget::kAne)) {
    const AnePrefillCapability& c = *plan.ane_capability;
    members.emplace_back(
        "ane_effective_cap",
        JsonValue::make_object({
            {"max_chunk_tokens", JsonValue::make_unsigned(c.max_chunk_tokens)},
            {"direct_shared", JsonValue::make_bool(c.direct_shared_backing)},
            {"shares_weights",
             JsonValue::make_bool(c.shares_resident_weights_with_metal)},
            {"ane_weight_bytes", JsonValue::make_unsigned(c.ane_weight_bytes)},
            {"ane_prep_peak",
             JsonValue::make_unsigned(c.ane_preparation_peak_bytes)},
            {"supports_overlap",
             JsonValue::make_bool(c.supports_overlap_with_decode)},
        }));
  }
  const std::string canonical =
      internal::write_json(JsonValue::make_object(std::move(members)));
  return internal::to_hex(internal::sha256(internal::as_bytes(canonical)));
}

Result<BatchTransferRequirements> compute_batch_transfer_requirements(
    const CachePoolGeometry& geometry, const WorkloadSettings& settings,
    std::uint32_t effective_sequences,
    const std::optional<AnePrefillCapability>& ane_cap) {
  BatchTransferRequirements out{};
  if (geometry.planes.empty() || geometry.physical_groups.empty()) {
    return out;
  }

  constexpr std::uint64_t kAlign = 256ULL;
  const std::uint32_t max_rows = std::max<std::uint32_t>(
      1U, std::min<std::uint32_t>(
              std::max<std::uint32_t>(1U, effective_sequences),
              std::max<std::uint32_t>(1U, settings.max_batch_tokens)));
  const std::uint64_t ane_chunk_tokens =
      ane_cap.has_value()
          ? std::max<std::uint64_t>(1ULL, ane_cap->max_chunk_tokens)
          : 0ULL;
  const std::uint64_t batch_tokens = std::max<std::uint64_t>(
      std::max<std::uint64_t>(1ULL, settings.max_batch_tokens),
      ane_chunk_tokens);

  std::uint64_t total_batch_staging = 0;
  std::uint64_t total_ane_chunk_staging = 0;
  std::uint64_t dispatches_per_row = 0;
  std::uint64_t plane_descs_per_row = 0;
  std::uint64_t batch_pt_entries = 0;
  std::uint32_t max_pages_per_turn = 64U;

  for (const PhysicalStateGroup& g : geometry.physical_groups) {
    const bool is_fixed =
        (g.kind == CachePhysicalGroupKind::kFixedCheckpointSlots);
    std::uint64_t group_planes = 0;
    std::vector<std::uint32_t> distinct_bufs;
    std::uint64_t group_fixed_bytes = 0;
    std::uint64_t group_paged_batch_bytes = 0;
    std::uint64_t group_ane_chunk_bytes = 0;

    for (const CachePlaneSpec& p : geometry.planes) {
      if (p.physical_group_id != g.group_id) {
        continue;
      }
      ++group_planes;
      if (std::find(distinct_bufs.begin(), distinct_bufs.end(),
                    p.buffer_index) == distinct_bufs.end()) {
        distinct_bufs.push_back(p.buffer_index);
      }
      if (is_fixed) {
        const auto s = checked_add(group_fixed_bytes, p.row_stride_bytes);
        if (!s) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "fixed staging sum overflows");
        }
        group_fixed_bytes = *s;
      } else {
        const std::uint32_t div =
            std::max<std::uint32_t>(1U, p.token_to_row_divisor);
        const std::uint64_t max_rows_for_plane =
            (div == 1U)
                ? batch_tokens
                : ((batch_tokens / div) + static_cast<std::uint64_t>(max_rows));
        const auto b_plane =
            checked_mul(max_rows_for_plane, p.row_stride_bytes);
        const auto next_b = b_plane
                                ? checked_add(group_paged_batch_bytes, *b_plane)
                                : std::nullopt;
        if (!b_plane || !next_b) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "paged batch staging bytes overflow");
        }
        group_paged_batch_bytes = *next_b;

        if (ane_chunk_tokens > 0) {
          const auto chunk_rows = checked_ceil_div(ane_chunk_tokens, div);
          const auto c_plane =
              chunk_rows ? checked_mul(*chunk_rows, p.row_stride_bytes)
                         : std::nullopt;
          const auto next_c = c_plane
                                  ? checked_add(group_ane_chunk_bytes, *c_plane)
                                  : std::nullopt;
          if (!chunk_rows || !c_plane || !next_c) {
            return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                  "ANE staged chunk bytes overflow");
          }
          group_ane_chunk_bytes = *next_c;
        }
      }
    }

    const std::uint64_t bufs =
        std::max<std::uint64_t>(1ULL, distinct_bufs.size());
    const std::uint64_t xfers_per_row = is_fixed ? 3ULL : 2ULL;
    const auto d_add = checked_mul(xfers_per_row, bufs);
    const auto p_add = checked_mul(xfers_per_row, group_planes);
    const auto next_d =
        d_add ? checked_add(dispatches_per_row, *d_add) : std::nullopt;
    const auto next_p =
        p_add ? checked_add(plane_descs_per_row, *p_add) : std::nullopt;
    if (!d_add || !p_add || !next_d || !next_p) {
      return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                            "command metadata requirements overflow");
    }
    dispatches_per_row = *next_d;
    plane_descs_per_row = *next_p;

    if (is_fixed) {
      const auto per_row_aligned = align_up(group_fixed_bytes, kAlign);
      const auto all_rows_fixed = per_row_aligned
                                      ? checked_mul(*per_row_aligned, max_rows)
                                      : std::nullopt;
      const auto next_tot =
          all_rows_fixed ? checked_add(total_batch_staging, *all_rows_fixed)
                         : std::nullopt;
      if (!per_row_aligned || !all_rows_fixed || !next_tot) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "multi-row fixed staging bytes overflow");
      }
      total_batch_staging = *next_tot;
    } else {
      const std::uint32_t pt =
          std::max<std::uint32_t>(1U, g.logical_page_tokens);
      const auto turn_pages = checked_ceil_div(settings.max_context_tokens, pt);
      if (turn_pages && *turn_pages > max_pages_per_turn) {
        max_pages_per_turn = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(*turn_pages, 8192ULL));
      }
      const auto chunk_pt = checked_ceil_div(batch_tokens, pt);
      const auto pt_add =
          chunk_pt ? checked_add(*chunk_pt, 2ULL * max_rows) : std::nullopt;
      const auto next_pt =
          pt_add ? checked_add(batch_pt_entries, *pt_add) : std::nullopt;
      if (!chunk_pt || !pt_add || !next_pt) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "page table entries requirement overflows");
      }
      batch_pt_entries = *next_pt;

      const auto align_slack =
          checked_mul(static_cast<std::uint64_t>(max_rows), kAlign);
      const auto grp_with_align =
          align_slack ? checked_add(group_paged_batch_bytes, *align_slack)
                      : std::nullopt;
      const auto next_tot =
          grp_with_align ? checked_add(total_batch_staging, *grp_with_align)
                         : std::nullopt;
      if (!align_slack || !grp_with_align || !next_tot) {
        return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                              "paged group staging total overflows");
      }
      total_batch_staging = *next_tot;

      if (ane_chunk_tokens > 0 && group_ane_chunk_bytes > 0) {
        const auto aligned_c = align_up(group_ane_chunk_bytes, kAlign);
        const auto next_ac =
            aligned_c ? checked_add(total_ane_chunk_staging, *aligned_c)
                      : std::nullopt;
        if (!aligned_c || !next_ac) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "ANE staged chunk total overflows");
        }
        total_ane_chunk_staging = *next_ac;
      }
    }
  }

  const auto tot_disp = checked_mul(dispatches_per_row, max_rows);
  const auto tot_pdesc = checked_mul(plane_descs_per_row, max_rows);
  const auto aligned_batch =
      align_up(std::max<std::uint64_t>(kAlign, total_batch_staging), kAlign);
  if (!tot_disp || !tot_pdesc || !aligned_batch || *tot_disp > UINT32_MAX ||
      *tot_pdesc > UINT32_MAX) {
    return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                          "batch transfer requirements exceed 32-bit limits");
  }

  out.ane_staged_chunk_bytes = total_ane_chunk_staging;
  out.batch_staging_bytes = *aligned_batch;
  out.max_dispatches_per_slot =
      std::max<std::uint32_t>(64U, static_cast<std::uint32_t>(*tot_disp));
  out.plane_descs_per_slot =
      std::max<std::uint32_t>(64U, static_cast<std::uint32_t>(*tot_pdesc));
  const std::uint32_t base_pt =
      std::clamp<std::uint32_t>(max_pages_per_turn * 4U, 256U, 16384U);
  out.page_table_entries_per_slot =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(
          UINT32_MAX, std::max<std::uint64_t>(base_pt, batch_pt_entries)));
  return out;
}

Result<void> validate_cache_transfer_feasibility(
    const CachePoolGeometry& geometry, const ScratchLayoutPlan& scratch_layout,
    const WorkloadSettings& settings, std::uint32_t effective_sequences,
    const std::optional<AnePrefillCapability>& ane_cap) {
  if (geometry.planes.empty() || geometry.physical_groups.empty()) {
    return {};
  }
  auto reqs = compute_batch_transfer_requirements(geometry, settings,
                                                  effective_sequences, ane_cap);
  if (!reqs) {
    return std::unexpected(reqs.error());
  }
  const CacheTransferResourceSpec& tr = geometry.transfer_resources;
  if (tr.command_slot_count == 0 || tr.staging_slot_count == 0) {
    return internal::fail(Stage::kPlanning, ErrorCode::kInconsistent,
                          "plan cache transfer resources have zero slots");
  }
  if (tr.max_dispatches_per_slot < reqs->max_dispatches_per_slot ||
      tr.plane_descs_per_slot < reqs->plane_descs_per_slot ||
      tr.page_table_entries_per_slot < reqs->page_table_entries_per_slot) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kInconsistent,
        "plan cache transfer command metadata is undersized for a legal batch");
  }
  if (tr.staging_bytes_per_slot < reqs->batch_staging_bytes) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kInconsistent,
        "plan cache staging slot capacity is smaller than a legal batch");
  }
  if (geometry.supports_staged_ane_kv) {
    if (tr.staging_bytes_per_slot < reqs->ane_staged_chunk_bytes) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInconsistent,
          "plan advertises staged ANE KV with undersized staging slots");
    }
    if (tr.uses_planned_scratch_staging) {
      std::uint32_t scratch_slots = 0;
      for (const ScratchPlacement& pl : scratch_layout.placements) {
        if (pl.role == ScratchBufferRole::kStaging && pl.cpu_visible &&
            pl.metal_resident && pl.size_bytes > 0) {
          ++scratch_slots;
          if (pl.size_bytes < reqs->ane_staged_chunk_bytes ||
              pl.size_bytes < reqs->batch_staging_bytes) {
            return internal::fail(
                Stage::kPlanning, ErrorCode::kInconsistent,
                "planned scratch staging slot cannot fit required staged "
                "chunk or batch payload");
          }
        }
      }
      if (scratch_slots < tr.staging_slot_count) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kInconsistent,
            "planned scratch staging slots are fewer than declared transfer "
            "staging_slot_count");
      }
    }
  }
  return {};
}

CompiledCandidatePlan compile_candidate_plan(
    const models::ResolvedModel& model, const DeviceCapabilities& device,
    const ExecutionRegistry& registry, const WorkloadSettings& settings,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources,
    const LogicalGraph& graph,
    const ExecutionPlan* active_plan_for_reload_check) {
  CompiledCandidatePlan out;
  if (auto setting_reasons = validate_settings(model, settings);
      !setting_reasons.empty()) {
    out.outcome = CompiledCandidatePlan::Outcome::kIneligible;
    out.reasons = std::move(setting_reasons);
    return out;
  }
  if (registry.implementations().empty()) {
    out.outcome = CompiledCandidatePlan::Outcome::kIncomplete;
    out.reasons.push_back(
        {ErrorCode::kIncompleteAssessment,
         "no execution implementation is registered for family " +
             model.family +
             "; Metal kernels do not exist yet, so memory requirements cannot "
             "be determined"});
    return out;
  }

  bool saw_incomplete = false;
  for (const auto& implementation : registry.implementations()) {
    const std::string label = std::string(implementation->id()) + " v" +
                              std::to_string(implementation->version());
    bool impl_incomplete = false;
    auto built = build_plan_for_implementation(
        *implementation, model, device, settings, tokenizer_resources, graph,
        active_plan_for_reload_check, &impl_incomplete);
    if (!built) {
      if (impl_incomplete ||
          built.error().code == ErrorCode::kIncompleteAssessment) {
        saw_incomplete = true;
      }
      out.reasons.push_back(
          {built.error().code, label + ": " + built.error().detail});
      continue;
    }
    if (!built->prefill_preview().policy_accepted) {
      out.preview = built->prefill_preview();
      out.plan = std::move(*built);
      out.reasons.push_back({ErrorCode::kUnsupported,
                             label + ": " +
                                 (out.preview->reasons.empty()
                                      ? "ANE prefill policy 'enabled' rejected"
                                      : out.preview->reasons.back())});
      continue;
    }
    out.outcome = CompiledCandidatePlan::Outcome::kValid;
    out.preview = built->prefill_preview();
    out.plan = std::move(*built);
    out.implementation = implementation;
    out.reasons.clear();
    return out;
  }

  out.outcome = saw_incomplete ? CompiledCandidatePlan::Outcome::kIncomplete
                               : CompiledCandidatePlan::Outcome::kIneligible;
  return out;
}

}  // namespace planning_internal

// --- ExecutionPlan immutable handle ----------------------------------------

ExecutionPlan::ExecutionPlan(std::shared_ptr<const Data> data)
    : data_(std::move(data)) {}

std::uint32_t ExecutionPlan::format_version() const {
  return data_->format_version;
}
std::string_view ExecutionPlan::plan_id() const { return data_->plan_id; }
std::string_view ExecutionPlan::graph_id() const { return data_->graph_id; }
const models::ArtifactId& ExecutionPlan::artifact_id() const {
  return data_->artifact_id;
}
const models::ModelSelection& ExecutionPlan::selection() const {
  return data_->selection;
}
std::string_view ExecutionPlan::implementation_id() const {
  return data_->implementation_id;
}
std::uint32_t ExecutionPlan::implementation_version() const {
  return data_->implementation_version;
}
std::string_view ExecutionPlan::backend_compatibility_key() const {
  return data_->backend_compatibility_key;
}
std::uint64_t ExecutionPlan::device_registry_id() const {
  return data_->device_registry_id;
}
std::uint64_t ExecutionPlan::device_page_size() const {
  return data_->device_page_size;
}
std::uint64_t ExecutionPlan::device_max_buffer_length() const {
  return data_->device_max_buffer_length;
}
std::string_view ExecutionPlan::os_build() const { return data_->os_build; }
bool ExecutionPlan::diagnostic_mode() const { return data_->diagnostic_mode; }
const WorkloadSettings& ExecutionPlan::settings() const {
  return data_->settings;
}
AnePrefillPolicy ExecutionPlan::requested_ane_prefill_policy() const {
  return data_->requested_ane_prefill_policy;
}
std::uint32_t ExecutionPlan::effective_max_sequences() const {
  return data_->effective_max_sequences;
}
const PrefillPlacementPreview& ExecutionPlan::prefill_preview() const {
  return data_->prefill_preview;
}
const std::optional<AnePrefillCapability>& ExecutionPlan::ane_capability()
    const {
  return data_->ane_capability;
}
const DecodeLookaheadPlan& ExecutionPlan::decode_lookahead() const {
  return data_->decode_lookahead;
}
const MappedWeightPlan& ExecutionPlan::mapped_source_weights() const {
  return data_->mapped_source_weights;
}
const std::vector<TransformAssetBinding>& ExecutionPlan::transform_assets()
    const {
  return data_->transform_assets;
}
const std::vector<std::string>& ExecutionPlan::program_assets() const {
  return data_->program_assets;
}
const ExecutionRequirements& ExecutionPlan::requirements() const {
  return data_->requirements;
}
const std::vector<StateOwnerRange>& ExecutionPlan::state_owner_ranges() const {
  return data_->state_owner_ranges;
}
const CachePoolGeometry& ExecutionPlan::cache_geometry() const {
  return data_->cache_geometry;
}
const RetainedLogitsPoolSpec& ExecutionPlan::retained_logits_pool() const {
  return data_->retained_logits_pool;
}
const PreparedStateLayout& ExecutionPlan::state_layout() const {
  return data_->state_layout;
}
const PhaseSchedule& ExecutionPlan::prefill_schedule() const {
  return *data_->prefill_schedule;
}
const PhaseSchedule& ExecutionPlan::resumed_prefill_schedule() const {
  return *data_->resumed_prefill_schedule;
}
const PhaseSchedule* ExecutionPlan::fallback_prefill_schedule() const {
  return data_->fallback_prefill_schedule.get();
}
const PhaseSchedule& ExecutionPlan::select_prefill_schedule(
    std::uint64_t prefix_position, bool use_metal_fallback) const {
  if (use_metal_fallback && data_->fallback_prefill_schedule != nullptr) {
    return *data_->fallback_prefill_schedule;
  }
  return prefix_position == 0 ? *data_->prefill_schedule
                              : *data_->resumed_prefill_schedule;
}
const PhaseSchedule& ExecutionPlan::decode_schedule() const {
  return *data_->decode_schedule;
}
const ScratchLayoutPlan& ExecutionPlan::scratch_layout() const {
  return data_->scratch_layout;
}
const std::optional<tokenizer::TokenizerResourceRequirements>&
ExecutionPlan::tokenizer_resources() const {
  return data_->tokenizer_resources;
}
const inference::HostStorageSpec& ExecutionPlan::host_storage_spec() const {
  return data_->host_storage_spec;
}
const inference::HostStorageRequirements&
ExecutionPlan::host_storage_requirements() const {
  return data_->host_storage_requirements;
}
const inference::SessionStorageSpec& ExecutionPlan::session_storage_spec()
    const {
  return data_->session_storage_spec;
}
const inference::SessionStorageRequirements&
ExecutionPlan::session_storage_requirements() const {
  return data_->session_storage_requirements;
}
const MemoryEstimate& ExecutionPlan::estimate() const {
  return data_->estimate;
}

bool operator==(const ExecutionPlan& lhs, const ExecutionPlan& rhs) {
  if (lhs.data_ == rhs.data_) {
    return true;
  }
  return lhs.plan_id() == rhs.plan_id() &&
         lhs.requested_ane_prefill_policy() ==
             rhs.requested_ane_prefill_policy() &&
         lhs.program_assets() == rhs.program_assets();
}

// --- Prefill handoff contract ----------------------------------------------

Result<PrefillHandoffContract> plan_prefill_handoff(
    const ExecutionPlan& plan, std::uint64_t prefix_position,
    std::uint64_t suffix_tokens) {
  constexpr Stage kStage = Stage::kPlanning;
  if (suffix_tokens == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "prefill suffix_tokens must be positive");
  }
  const auto end_pos = checked_add(prefix_position, suffix_tokens);
  if (!end_pos || *end_pos > plan.settings().max_context_tokens) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "prefill prefix_position + suffix_tokens exceeds max_context_tokens");
  }

  const bool is_resumed = prefix_position > 0;
  const ExecutionTarget target =
      is_resumed ? plan.prefill_preview().selected_resumed_target
                 : plan.prefill_preview().selected_fresh_target;

  std::uint32_t chunk_tokens =
      std::max<std::uint32_t>(1, plan.settings().max_batch_tokens);
  bool direct_shared = false;
  bool masks_padding = true;
  bool independent_decode = plan.scratch_layout().prefill_decode_overlap;
  if (target == ExecutionTarget::kAne && plan.ane_capability().has_value()) {
    chunk_tokens =
        std::max<std::uint32_t>(1, plan.ane_capability()->max_chunk_tokens);
    direct_shared = plan.ane_capability()->direct_shared_backing;
    masks_padding = plan.ane_capability()->masks_last_chunk_padding;
    independent_decode = plan.ane_capability()->supports_overlap_with_decode &&
                         plan.scratch_layout().prefill_decode_overlap;
  }

  const std::uint64_t chunks = (suffix_tokens - 1) / chunk_tokens + 1;
  const std::uint32_t rem = static_cast<std::uint32_t>(
      suffix_tokens % static_cast<std::uint64_t>(chunk_tokens));
  const std::uint32_t last_valid = (rem == 0) ? chunk_tokens : rem;
  const std::uint32_t last_pad =
      (target == ExecutionTarget::kAne) ? (chunk_tokens - last_valid) : 0U;

  return PrefillHandoffContract{
      .prefix_position = prefix_position,
      .suffix_tokens = suffix_tokens,
      .chunk_tokens = chunk_tokens,
      .chunk_count = static_cast<std::uint32_t>(chunks),
      .last_chunk_valid_tokens = last_valid,
      .last_chunk_padding_tokens = last_pad,
      .state_position_after = *end_pos,
      .final_normalized_row_position = *end_pos - 1,
      .prefill_target = target,
      .projection_and_decode_target = ExecutionTarget::kMetal,
      .imports_retained_prefix =
          is_resumed && (target == ExecutionTarget::kAne),
      .direct_shared_backing = direct_shared,
      .masks_last_chunk_padding = masks_padding,
      .independent_decode_runnable_during_handoff = independent_decode,
  };
}

// --- MemoryEstimate --------------------------------------------------------

std::uint64_t MemoryEstimate::steady_bytes() const {
  return source_weight_bytes + derived_weight_bytes + state_bytes +
         scratch_bytes + cache_transfer_bytes + ane_weight_bytes +
         ane_scratch_bytes + host_overhead_bytes;
}

std::uint64_t MemoryEstimate::peak_bytes() const {
  return steady_bytes() + preparation_peak_bytes;
}

// --- LoadPlan --------------------------------------------------------------

LoadPlan::LoadPlan(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

const models::ArtifactId& LoadPlan::artifact() const { return data_->artifact; }
const models::ModelSelection& LoadPlan::selection() const {
  return data_->selection;
}
const WorkloadSettings& LoadPlan::settings() const { return data_->settings; }
std::string_view LoadPlan::execution_plan_id() const {
  return data_->execution_plan_id;
}
std::string_view LoadPlan::implementation_id() const {
  return data_->implementation_id;
}
std::uint32_t LoadPlan::implementation_version() const {
  return data_->implementation_version;
}
std::string_view LoadPlan::backend_compatibility_key() const {
  return data_->backend_compatibility_key;
}
std::uint64_t LoadPlan::device_registry_id() const {
  return data_->device_registry_id;
}
const ExecutionRequirements& LoadPlan::requirements() const {
  return data_->requirements;
}
const std::vector<StateOwnerRange>& LoadPlan::state_owner_ranges() const {
  return data_->state_owner_ranges;
}
const CachePoolGeometry& LoadPlan::cache_geometry() const {
  return data_->cache_geometry;
}
const RetainedLogitsPoolSpec& LoadPlan::retained_logits_pool() const {
  return data_->retained_logits_pool;
}
const PreparedStateLayout& LoadPlan::state_layout() const {
  return data_->state_layout;
}
const PhaseSchedule& LoadPlan::prefill_schedule() const {
  return *data_->prefill_schedule;
}
const PhaseSchedule& LoadPlan::resumed_prefill_schedule() const {
  return *data_->resumed_prefill_schedule;
}
const PhaseSchedule* LoadPlan::fallback_prefill_schedule() const {
  return data_->fallback_prefill_schedule.get();
}
const PhaseSchedule& LoadPlan::select_prefill_schedule(
    std::uint64_t prefix_position, bool use_metal_fallback) const {
  if (use_metal_fallback && data_->fallback_prefill_schedule != nullptr) {
    return *data_->fallback_prefill_schedule;
  }
  return prefix_position == 0 ? *data_->prefill_schedule
                              : *data_->resumed_prefill_schedule;
}
const PhaseSchedule& LoadPlan::decode_schedule() const {
  return *data_->decode_schedule;
}
const MappedWeightPlan& LoadPlan::mapped_source_weights() const {
  return data_->mapped_source_weights;
}
const ScratchLayoutPlan& LoadPlan::scratch_layout() const {
  return data_->scratch_layout;
}
const std::vector<TransformAssetBinding>& LoadPlan::transform_assets() const {
  return data_->transform_assets;
}
const std::vector<std::string>& LoadPlan::program_assets() const {
  return data_->program_assets;
}
const PrefillPlacementPreview& LoadPlan::prefill_preview() const {
  return data_->prefill_preview;
}
const std::optional<AnePrefillCapability>& LoadPlan::ane_capability() const {
  return data_->ane_capability;
}
const DecodeLookaheadPlan& LoadPlan::decode_lookahead() const {
  return data_->decode_lookahead;
}
const MemoryEstimate& LoadPlan::estimate() const { return data_->estimate; }
const std::optional<tokenizer::TokenizerResourceRequirements>&
LoadPlan::tokenizer_resources() const {
  return data_->tokenizer_resources;
}
const inference::HostStorageSpec& LoadPlan::host_storage_spec() const {
  return data_->host_storage_spec;
}
const inference::HostStorageRequirements& LoadPlan::host_storage_requirements()
    const {
  return data_->host_storage_requirements;
}
const inference::SessionStorageSpec& LoadPlan::session_storage_spec() const {
  return data_->session_storage_spec;
}
const inference::SessionStorageRequirements&
LoadPlan::session_storage_requirements() const {
  return data_->session_storage_requirements;
}
std::uint32_t LoadPlan::max_sequences() const { return data_->max_sequences; }
std::uint64_t LoadPlan::max_context_tokens() const {
  return data_->max_context_tokens;
}

// --- Reservations (Dual-Budget: Unified + Metal Working Set) ---------------

struct Reservation::LedgerState {
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  LedgerState(std::uint64_t unified_cap, std::uint64_t metal_cap)
      : unified_capacity(unified_cap), metal_working_set_capacity(metal_cap) {}
  const std::uint64_t unified_capacity;
  const std::uint64_t metal_working_set_capacity;
  mutable std::mutex mutex;
  std::uint64_t unified_reserved = 0;            // Guarded by mutex.
  std::uint64_t metal_working_set_reserved = 0;  // Guarded by mutex.
};

Reservation::Reservation(std::shared_ptr<LedgerState> ledger, Charge charge)
    : ledger_(std::move(ledger)),
      steady_bytes_(charge.steady),
      held_bytes_(charge.peak),
      metal_steady_bytes_(charge.metal_steady),
      metal_held_bytes_(charge.metal_peak),
      plan_(std::move(charge.plan)),
      phase_(Phase::kPreparing) {}

Reservation::Reservation(Reservation&& other) noexcept
    : ledger_(std::move(other.ledger_)),
      steady_bytes_(std::exchange(other.steady_bytes_, 0)),
      held_bytes_(std::exchange(other.held_bytes_, 0)),
      metal_steady_bytes_(std::exchange(other.metal_steady_bytes_, 0)),
      metal_held_bytes_(std::exchange(other.metal_held_bytes_, 0)),
      plan_(std::move(other.plan_)),
      phase_(std::exchange(other.phase_, Phase::kEmpty)) {}

Reservation& Reservation::operator=(Reservation&& other) noexcept {
  if (this != &other) {
    const Reservation released(std::move(*this));
    ledger_ = std::move(other.ledger_);
    steady_bytes_ = std::exchange(other.steady_bytes_, 0);
    held_bytes_ = std::exchange(other.held_bytes_, 0);
    metal_steady_bytes_ = std::exchange(other.metal_steady_bytes_, 0);
    metal_held_bytes_ = std::exchange(other.metal_held_bytes_, 0);
    plan_ = std::move(other.plan_);
    phase_ = std::exchange(other.phase_, Phase::kEmpty);
  }
  return *this;
}

bool Reservation::matches_plan(const LoadPlan& plan) const {
  return phase_ != Phase::kEmpty && plan_ != nullptr && plan_ == plan.data_;
}

void Reservation::complete_preparation() noexcept {
  if (phase_ != Phase::kPreparing || ledger_ == nullptr) {
    return;
  }
  const std::uint64_t unified_release = held_bytes_ - steady_bytes_;
  const std::uint64_t metal_release = metal_held_bytes_ - metal_steady_bytes_;
  if (unified_release > 0 || metal_release > 0) {
    const std::scoped_lock lock(ledger_->mutex);
    ledger_->unified_reserved -= unified_release;
    ledger_->metal_working_set_reserved -= metal_release;
  }
  held_bytes_ = steady_bytes_;
  metal_held_bytes_ = metal_steady_bytes_;
  phase_ = Phase::kSteady;
}

bool Reservation::try_charge_additional_unified(std::uint64_t bytes) noexcept {
  if (bytes == 0) {
    return true;
  }
  if (ledger_ == nullptr || phase_ == Phase::kEmpty) {
    return false;
  }
  const std::scoped_lock lock(ledger_->mutex);
  const std::uint64_t remaining =
      ledger_->unified_capacity - ledger_->unified_reserved;
  if (bytes > remaining) {
    return false;
  }
  ledger_->unified_reserved += bytes;
  held_bytes_ += bytes;
  return true;
}

void Reservation::release_additional_unified(std::uint64_t bytes) noexcept {
  if (bytes == 0 || ledger_ == nullptr || phase_ == Phase::kEmpty) {
    return;
  }
  const std::scoped_lock lock(ledger_->mutex);
  const std::uint64_t extra_held =
      held_bytes_ >= steady_bytes_ ? (held_bytes_ - steady_bytes_) : 0;
  const std::uint64_t release = std::min<std::uint64_t>(bytes, extra_held);
  ledger_->unified_reserved -= release;
  held_bytes_ -= release;
}

Reservation::~Reservation() {
  if (ledger_ != nullptr) {
    const std::scoped_lock lock(ledger_->mutex);
    ledger_->unified_reserved -= held_bytes_;
    ledger_->metal_working_set_reserved -= metal_held_bytes_;
  }
}

ReservationLedger::ReservationLedger(std::uint64_t capacity)
    : ReservationLedger(capacity, capacity) {}

ReservationLedger::ReservationLedger(std::uint64_t unified_capacity,
                                     std::uint64_t metal_working_set_capacity)
    : state_(std::make_shared<Reservation::LedgerState>(
          unified_capacity, metal_working_set_capacity)) {}

std::uint64_t ReservationLedger::capacity() const {
  return state_->unified_capacity;
}

std::uint64_t ReservationLedger::reserved() const { return unified_reserved(); }

std::uint64_t ReservationLedger::unified_capacity() const {
  return state_->unified_capacity;
}

std::uint64_t ReservationLedger::unified_reserved() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->unified_reserved;
}

std::uint64_t ReservationLedger::metal_working_set_capacity() const {
  return state_->metal_working_set_capacity;
}

std::uint64_t ReservationLedger::metal_working_set_reserved() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->metal_working_set_reserved;
}

Result<Reservation> ReservationLedger::reserve(const LoadPlan& plan) const {
  const MemoryEstimate& est = plan.estimate();
  const auto steady = checked_steady(est);
  const auto peak =
      steady ? checked_add(*steady, est.preparation_peak_bytes) : std::nullopt;
  if (!peak || est.metal_steady_bytes > est.metal_peak_bytes) {
    return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                          "plan memory estimate overflows or is inconsistent");
  }
  const std::scoped_lock lock(state_->mutex);
  const std::uint64_t unified_remaining =
      state_->unified_capacity - state_->unified_reserved;
  if (*peak > unified_remaining) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kResourceExhausted,
        "plan needs " + std::to_string(*peak) + " unified bytes at peak but " +
            std::to_string(unified_remaining) + " remain unreserved",
        {}, Retryability::kTransient);
  }
  const std::uint64_t metal_remaining =
      state_->metal_working_set_capacity - state_->metal_working_set_reserved;
  if (est.metal_peak_bytes > metal_remaining) {
    return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                          "plan needs " + std::to_string(est.metal_peak_bytes) +
                              " Metal working set bytes at peak but " +
                              std::to_string(metal_remaining) +
                              " remain unreserved",
                          {}, Retryability::kTransient);
  }
  state_->unified_reserved += *peak;
  state_->metal_working_set_reserved += est.metal_peak_bytes;
  return Reservation(state_,
                     Reservation::Charge{.steady = *steady,
                                         .peak = *peak,
                                         .metal_steady = est.metal_steady_bytes,
                                         .metal_peak = est.metal_peak_bytes,
                                         .plan = plan.data_});
}

// --- assess (ad-hoc & from persisted ExecutionPlan) ------------------------

Assessment assess(const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const WorkloadSettings& settings,
                  const ReservationLedger& ledger,
                  std::optional<tokenizer::TokenizerResourceRequirements>
                      tokenizer_resources) {
  if (auto reasons = validate_settings(model, settings); !reasons.empty()) {
    return reject(Assessment::Status::kIneligible, std::move(reasons));
  }
  if (registry.implementations().empty()) {
    return reject(Assessment::Status::kIncomplete,
                  {{ErrorCode::kIncompleteAssessment,
                    "no execution implementation is registered for family " +
                        model.family +
                        "; Metal kernels do not exist yet, so memory "
                        "requirements cannot be determined"}});
  }

  auto compiled_graph = compile_logical_graph(model);
  if (!compiled_graph) {
    return reject(Assessment::Status::kIneligible,
                  {{compiled_graph.error().code,
                    std::string(compiled_graph.error().detail.view())}});
  }

  std::vector<AssessmentReason> reasons;
  std::optional<MemoryEstimate> estimate;
  std::optional<PrefillPlacementPreview> preview;
  bool saw_incomplete = false;

  for (const auto& implementation : registry.implementations()) {
    const std::string label = std::string(implementation->id()) + " v" +
                              std::to_string(implementation->version());
    bool impl_incomplete = false;
    auto built = build_plan_for_implementation(
        *implementation, model, device, settings, tokenizer_resources,
        *compiled_graph, nullptr, &impl_incomplete, &ledger);
    if (!built) {
      if (impl_incomplete ||
          built.error().code == ErrorCode::kIncompleteAssessment) {
        saw_incomplete = true;
      }
      reasons.push_back(
          {built.error().code, label + ": " + built.error().detail});
      continue;
    }

    if (!estimate) {
      estimate = built->estimate();
    }
    if (!preview) {
      preview = built->prefill_preview();
    }

    if (!built->prefill_preview().policy_accepted) {
      reasons.push_back({ErrorCode::kUnsupported,
                         label + ": " +
                             (built->prefill_preview().reasons.empty()
                                  ? "ANE prefill policy 'enabled' rejected"
                                  : built->prefill_preview().reasons.back())});
      continue;
    }

    auto budget_reasons =
        check_live_budgets(built->estimate(), device, ledger, label + ": ");
    if (!budget_reasons.empty()) {
      reasons.insert(reasons.end(), budget_reasons.begin(),
                     budget_reasons.end());
      continue;
    }

    // Ad-hoc assess() does not come from a persisted plan file; clear plan_id
    // so callers can distinguish persisted-plan admission from ad-hoc plans.
    const MemoryEstimate final_est = built->estimate();
    const PrefillPlacementPreview final_preview = built->prefill_preview();
    return Assessment{
        .status = Assessment::Status::kEligible,
        .reasons = {},
        .estimate = final_est,
        .prefill_preview = final_preview,
        .plan = LoadPlan(make_load_plan_data(*built,
                                             /*clear_execution_plan_id=*/true)),
    };
  }

  return reject(saw_incomplete ? Assessment::Status::kIncomplete
                               : Assessment::Status::kIneligible,
                std::move(reasons), estimate, std::move(preview));
}

Assessment assess(const ExecutionPlan& saved_plan,
                  const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const ReservationLedger& ledger) {
  if (registry.implementations().empty()) {
    return reject(Assessment::Status::kIncomplete,
                  {{ErrorCode::kIncompleteAssessment,
                    "no execution implementation is registered for family " +
                        model.family +
                        "; persisted plan cannot be admitted without an "
                        "installed compatible backend"}});
  }

  bool has_matching_backend = false;
  for (const auto& impl : registry.implementations()) {
    if (impl->id() == saved_plan.implementation_id() &&
        impl->version() == saved_plan.implementation_version() &&
        impl->backend_compatibility_key(device) ==
            saved_plan.backend_compatibility_key()) {
      has_matching_backend = true;
      break;
    }
  }
  if (!has_matching_backend) {
    return reject(
        Assessment::Status::kIneligible,
        {{ErrorCode::kInconsistent,
          "installed execution registry does not provide compatible backend '" +
              std::string(saved_plan.implementation_id()) + "' v" +
              std::to_string(saved_plan.implementation_version()) + " (" +
              std::string(saved_plan.backend_compatibility_key()) + ")"}},
        saved_plan.estimate(), saved_plan.prefill_preview());
  }

  std::vector<AssessmentReason> reasons;
  if (saved_plan.format_version() !=
      planning_internal::kExecutionPlanFormatVersion) {
    reasons.push_back(
        {ErrorCode::kInconsistent,
         "persisted execution plan format version is stale or unsupported"});
  }
  if (saved_plan.plan_id().empty()) {
    reasons.push_back({ErrorCode::kInvalidArgument,
                       "persisted execution plan has an empty plan_id"});
  }
  if (!(saved_plan.artifact_id() == model.artifact.manifest.id)) {
    reasons.push_back({ErrorCode::kInconsistent,
                       "persisted execution plan was built for a different "
                       "artifact"});
  }
  if (!(saved_plan.selection() == model.selection)) {
    reasons.push_back({ErrorCode::kInconsistent,
                       "persisted execution plan was built for a different "
                       "model selection"});
  }
  const PreparedStateLayout expected_state_layout =
      compile_prepared_state_layout(model, saved_plan.state_owner_ranges(),
                                    &saved_plan.cache_geometry());
  if (!(saved_plan.state_layout() == expected_state_layout)) {
    reasons.push_back({ErrorCode::kInconsistent,
                       "persisted prepared state layout does not match the "
                       "resolved model state topology"});
  }
  for (const CachePlaneSpec& p : saved_plan.cache_geometry().planes) {
    if (p.total_bytes > 0 && device.max_buffer_length > 0) {
      const auto end = checked_add(p.base_offset, p.total_bytes);
      if (!end || *end > device.max_buffer_length) {
        reasons.push_back({ErrorCode::kInconsistent,
                           "persisted cache plane exceeds device "
                           "max_buffer_length"});
        break;
      }
    }
  }
  if (saved_plan.device_registry_id() != device.registry_id ||
      saved_plan.device_page_size() != device.page_size ||
      saved_plan.device_max_buffer_length() != device.max_buffer_length ||
      saved_plan.os_build() != device.os_build) {
    reasons.push_back({ErrorCode::kInconsistent,
                       "persisted execution plan does not match the installed "
                       "device capabilities or OS build"});
  }
  if (!saved_plan.prefill_preview().policy_accepted) {
    reasons.push_back({ErrorCode::kUnsupported,
                       "persisted execution plan has an unaccepted prefill "
                       "placement policy"});
  }
  if (const DecodeLookaheadPlan& dla = saved_plan.decode_lookahead();
      dla.enabled) {
    const bool state_ok =
        saved_plan.state_layout().all_uniform_full_history &&
        std::all_of(saved_plan.cache_geometry().physical_groups.begin(),
                    saved_plan.cache_geometry().physical_groups.end(),
                    [](const PhysicalStateGroup& g) noexcept {
                      return g.kind ==
                             CachePhysicalGroupKind::kFullHistoryPages;
                    });
    if (!state_ok || dla.max_lead_steps != 1U || dla.selected_id_slots < 3U ||
        dla.page_table_views_per_sequence < 2U ||
        saved_plan.scratch_layout().output_slots < 2U ||
        saved_plan.scratch_layout().staging_slots < 2U) {
      reasons.push_back(
          {ErrorCode::kInconsistent,
           "persisted decode lookahead plan violates state or capacity "
           "invariants"});
    }
  }
  if (auto setting_reasons = validate_settings(model, saved_plan.settings());
      !setting_reasons.empty()) {
    reasons.insert(reasons.end(), setting_reasons.begin(),
                   setting_reasons.end());
  }
  const bool saved_uses_ane =
      saved_plan.prefill_preview().selected_fresh_target ==
          ExecutionTarget::kAne ||
      saved_plan.prefill_preview().selected_resumed_target ==
          ExecutionTarget::kAne;
  if (auto xfer_ok = planning_internal::validate_cache_transfer_feasibility(
          saved_plan.cache_geometry(), saved_plan.scratch_layout(),
          saved_plan.settings(), saved_plan.effective_max_sequences(),
          saved_uses_ane ? saved_plan.ane_capability() : std::nullopt);
      !xfer_ok) {
    reasons.push_back({xfer_ok.error().code, xfer_ok.error().detail.str()});
  }
  // Verify compiled schedule variants, target consistency, Metal projection/
  // decode invariants, scratch placement references, and program references.
  const auto validate_schedule = [&](const PhaseSchedule& sched,
                                     ExecutionTarget expected_target,
                                     std::string_view name) {
    if (sched.steps.empty()) {
      reasons.push_back(
          {ErrorCode::kInconsistent, "persisted execution plan has an empty " +
                                         std::string(name) + " schedule"});
      return;
    }
    if (sched.default_target != expected_target) {
      reasons.push_back({ErrorCode::kInconsistent,
                         "persisted " + std::string(name) +
                             " schedule target disagrees with selected "
                             "placement"});
    }
    for (const std::string& prog : sched.program_assets) {
      if (std::find(saved_plan.program_assets().begin(),
                    saved_plan.program_assets().end(),
                    prog) == saved_plan.program_assets().end()) {
        reasons.push_back({ErrorCode::kInconsistent,
                           "persisted " + std::string(name) +
                               " schedule references unbound program asset " +
                               prog});
      }
    }
    for (const ScheduledStep& step : sched.steps) {
      if (step.op_kind == GraphOpKind::kOutputProjection &&
          step.target != ExecutionTarget::kMetal) {
        reasons.push_back({ErrorCode::kInconsistent,
                           "persisted " + std::string(name) +
                               " schedule places output projection off Metal"});
      }
      for (const std::uint32_t bid : step.scratch_buffer_ids) {
        const auto it = std::find_if(
            saved_plan.scratch_layout().placements.begin(),
            saved_plan.scratch_layout().placements.end(),
            [bid](const ScratchPlacement& p) { return p.buffer_id == bid; });
        if (it == saved_plan.scratch_layout().placements.end()) {
          reasons.push_back(
              {ErrorCode::kInconsistent,
               "persisted " + std::string(name) +
                   " schedule references unknown scratch buffer " +
                   std::to_string(bid)});
        } else {
          const auto s_idx = static_cast<std::int32_t>(step.step_index);
          if (s_idx < it->first_step || s_idx > it->last_step) {
            reasons.push_back({ErrorCode::kInconsistent,
                               "persisted " + std::string(name) +
                                   " schedule binds scratch " +
                                   std::to_string(bid) + " at step " +
                                   std::to_string(step.step_index) +
                                   " outside its declared lifetime [" +
                                   std::to_string(it->first_step) + ", " +
                                   std::to_string(it->last_step) + "]"});
          }
        }
      }
    }
  };
  validate_schedule(saved_plan.prefill_schedule(),
                    saved_plan.prefill_preview().selected_fresh_target,
                    "fresh prefill");
  validate_schedule(saved_plan.resumed_prefill_schedule(),
                    saved_plan.prefill_preview().selected_resumed_target,
                    "resumed prefill");
  if (const PhaseSchedule* fb = saved_plan.fallback_prefill_schedule();
      fb != nullptr) {
    validate_schedule(*fb, ExecutionTarget::kMetal, "fallback prefill");
  }
  validate_schedule(saved_plan.decode_schedule(), ExecutionTarget::kMetal,
                    "decode");
  {
    const ScratchLayoutPlan& layout = saved_plan.scratch_layout();
    std::set<std::uint32_t> prefill_bound_ids;
    std::set<std::uint32_t> decode_bound_ids;
    const auto collect_ids = [](const PhaseSchedule& sched,
                                std::set<std::uint32_t>& out) {
      for (const ScheduledStep& step : sched.steps) {
        out.insert(step.scratch_buffer_ids.begin(),
                   step.scratch_buffer_ids.end());
      }
    };
    collect_ids(saved_plan.prefill_schedule(), prefill_bound_ids);
    collect_ids(saved_plan.resumed_prefill_schedule(), prefill_bound_ids);
    if (const PhaseSchedule* fb = saved_plan.fallback_prefill_schedule();
        fb != nullptr) {
      collect_ids(*fb, prefill_bound_ids);
    }
    collect_ids(saved_plan.decode_schedule(), decode_bound_ids);

    for (std::size_t i = 0; i < layout.placements.size(); ++i) {
      const ScratchPlacement& a = layout.placements[i];
      if (a.first_step > a.last_step) {
        reasons.push_back(
            {ErrorCode::kInconsistent,
             "persisted scratch placement has inverted lifetime interval"});
      }
      if (a.arena_id >= layout.arenas.size() ||
          a.size_bytes > layout.arenas[a.arena_id].size_bytes ||
          a.offset > layout.arenas[a.arena_id].size_bytes - a.size_bytes) {
        reasons.push_back(
            {ErrorCode::kInconsistent,
             "persisted scratch placement exceeds its arena bounds"});
      }
      for (std::size_t j = i + 1; j < layout.placements.size(); ++j) {
        const ScratchPlacement& b = layout.placements[j];
        if (a.arena_id != b.arena_id) {
          continue;
        }
        const bool bytes_overlap = a.offset < b.offset + b.size_bytes &&
                                   b.offset < a.offset + a.size_bytes;
        if (!bytes_overlap) {
          continue;
        }
        const bool cross_schedule_overlap =
            layout.prefill_decode_overlap &&
            ((prefill_bound_ids.contains(a.buffer_id) &&
              decode_bound_ids.contains(b.buffer_id)) ||
             (decode_bound_ids.contains(a.buffer_id) &&
              prefill_bound_ids.contains(b.buffer_id)));
        if (cross_schedule_overlap ||
            planning_internal::make_scratch_use_interval(a).conflicts_with(
                planning_internal::make_scratch_use_interval(b),
                layout.prefill_decode_overlap)) {
          reasons.push_back(
              {ErrorCode::kInconsistent,
               "persisted scratch layout aliases conflicting buffers " +
                   std::to_string(a.buffer_id) + " and " +
                   std::to_string(b.buffer_id)});
        }
      }
    }
  }
  if (saved_plan.estimate().state_bytes >
      saved_plan.settings().cache_budget_bytes) {
    reasons.push_back({ErrorCode::kInconsistent,
                       "persisted execution plan state bytes exceed its "
                       "cache budget"});
  }
  if (!reasons.empty()) {
    return reject(Assessment::Status::kIneligible, std::move(reasons),
                  saved_plan.estimate(), saved_plan.prefill_preview());
  }

  const std::string prefix =
      std::string(saved_plan.implementation_id()) + " v" +
      std::to_string(saved_plan.implementation_version()) + ": ";
  auto budget_reasons =
      check_live_budgets(saved_plan.estimate(), device, ledger, prefix);
  if (!budget_reasons.empty()) {
    return reject(Assessment::Status::kIneligible, std::move(budget_reasons),
                  saved_plan.estimate(), saved_plan.prefill_preview());
  }

  return Assessment{.status = Assessment::Status::kEligible,
                    .reasons = {},
                    .estimate = saved_plan.estimate(),
                    .prefill_preview = saved_plan.prefill_preview(),
                    .plan = LoadPlan(make_load_plan_data(saved_plan))};
}

}  // namespace metallm::runtime
