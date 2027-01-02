#ifndef METALLM_SRC_RUNTIME_PLANNING_PLANNING_INTERNAL_HPP_
#define METALLM_SRC_RUNTIME_PLANNING_PLANNING_INTERNAL_HPP_

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::runtime {

namespace planning_internal {

inline constexpr std::uint32_t kExecutionPlanFormatVersion = 10;

// Schedule-class membership matching `build_phase_schedule`:
//  - Prefill-side schedules (fresh, resumed, fallback) consume `kPrefill`,
//    `kHandoff`, and `kProjectAndSample`.
//  - Decode schedules consume `kDecode` and `kProjectAndSample`.
constexpr bool consumed_by_prefill_schedule(ExecutionPhase phase) noexcept {
  return phase == ExecutionPhase::kPrefill ||
         phase == ExecutionPhase::kHandoff ||
         phase == ExecutionPhase::kProjectAndSample;
}

constexpr bool consumed_by_decode_schedule(ExecutionPhase phase) noexcept {
  return phase == ExecutionPhase::kDecode ||
         phase == ExecutionPhase::kProjectAndSample;
}

struct ScratchUseInterval {
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  ScratchBufferRole role = ScratchBufferRole::kGeneral;
  std::uint32_t slot_index = 0;
  std::int32_t first_step = 0;
  std::int32_t last_step = 0;

  // Two scratch uses may reuse bytes only when execution ordering guarantees
  // the earlier use is complete before the next writer begins:
  //  - Overlapping step intervals [first_step, last_step] always conflict.
  //  - Distinct simultaneous slots of the same non-general role always
  //    conflict.
  //  - When prefill/decode overlap is allowed, independent requests can occupy
  //    any step of a prefill-side schedule simultaneously with any step of a
  //    decode schedule, so any prefill-schedule consumer conflicts with any
  //    decode-schedule consumer (including `kProjectAndSample`, which runs in
  //    both schedules).
  constexpr bool conflicts_with(
      const ScratchUseInterval& other,
      bool allow_prefill_decode_overlap) const noexcept {
    if (first_step <= other.last_step && other.first_step <= last_step) {
      return true;
    }
    if (role != ScratchBufferRole::kGeneral && role == other.role &&
        slot_index != other.slot_index) {
      return true;
    }
    if (allow_prefill_decode_overlap) {
      if ((consumed_by_prefill_schedule(phase) &&
           consumed_by_decode_schedule(other.phase)) ||
          (consumed_by_decode_schedule(phase) &&
           consumed_by_prefill_schedule(other.phase))) {
        return true;
      }
    }
    return false;
  }
};

template <typename SpecOrPlacement>
constexpr ScratchUseInterval make_scratch_use_interval(
    const SpecOrPlacement& item) noexcept {
  return ScratchUseInterval{
      .phase = item.phase,
      .role = item.role,
      .slot_index = item.slot_index,
      .first_step = item.first_step,
      .last_step = item.last_step,
  };
}

}  // namespace planning_internal

struct ExecutionPlan::Data {
  std::uint32_t format_version = planning_internal::kExecutionPlanFormatVersion;
  std::string plan_id;
  std::string graph_id;
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  std::string implementation_id;
  std::uint32_t implementation_version = 0;
  std::string backend_compatibility_key;
  std::uint64_t device_registry_id = 0;
  std::uint64_t device_page_size = 0;
  std::uint64_t device_max_buffer_length = 0;
  std::string os_build;
  bool diagnostic_mode = false;
  WorkloadSettings settings;
  AnePrefillPolicy requested_ane_prefill_policy = AnePrefillPolicy::kAuto;
  std::uint32_t effective_max_sequences = 0;
  PrefillPlacementPreview prefill_preview;
  std::optional<AnePrefillCapability> ane_capability;
  DecodeLookaheadPlan decode_lookahead;
  MappedWeightPlan mapped_source_weights;
  std::vector<TransformAssetBinding> transform_assets;
  std::vector<std::string> program_assets;
  ExecutionRequirements requirements;
  std::vector<StateOwnerRange> state_owner_ranges;
  CachePoolGeometry cache_geometry;
  RetainedLogitsPoolSpec retained_logits_pool;
  PreparedStateLayout state_layout;
  std::shared_ptr<const PhaseSchedule> prefill_schedule;
  std::shared_ptr<const PhaseSchedule> resumed_prefill_schedule;
  std::shared_ptr<const PhaseSchedule> fallback_prefill_schedule;
  std::shared_ptr<const PhaseSchedule> decode_schedule;
  ScratchLayoutPlan scratch_layout;
  std::optional<tokenizer::TokenizerResourceRequirements> tokenizer_resources;
  inference::HostStorageSpec host_storage_spec;
  inference::HostStorageRequirements host_storage_requirements;
  inference::SessionStorageSpec session_storage_spec;
  inference::SessionStorageRequirements session_storage_requirements;
  MemoryEstimate estimate;
};

namespace planning_internal {

struct ProgramAssetsByTarget {
  std::vector<std::string> all_assets;
  std::vector<std::string> metal_assets;
  std::vector<std::string> ane_assets;
};

struct ExecutionPlanAccess {
  static ExecutionPlan make(ExecutionPlan::Data data) {
    return ExecutionPlan(
        std::make_shared<const ExecutionPlan::Data>(std::move(data)));
  }
  static ExecutionPlan with_policy(const ExecutionPlan& plan,
                                   AnePrefillPolicy policy) {
    ExecutionPlan::Data copy = *plan.data_;
    copy.requested_ane_prefill_policy = policy;
    copy.settings.ane_prefill = policy;
    copy.prefill_preview.requested_policy = policy;
    return make(std::move(copy));
  }
  static ExecutionPlan with_program_assets(const ExecutionPlan& plan,
                                           ProgramAssetsByTarget assets) {
    ExecutionPlan::Data copy = *plan.data_;
    copy.program_assets = std::move(assets.all_assets);

    auto attach = [&](const std::shared_ptr<const PhaseSchedule>& sched)
        -> std::shared_ptr<const PhaseSchedule> {
      if (!sched) {
        return nullptr;
      }
      auto updated = std::make_shared<PhaseSchedule>(*sched);
      updated->program_assets.clear();
      if (updated->default_target == ExecutionTarget::kAne) {
        updated->program_assets = assets.ane_assets;
        for (const std::string& m : assets.metal_assets) {
          if (std::find(updated->program_assets.begin(),
                        updated->program_assets.end(),
                        m) == updated->program_assets.end()) {
            updated->program_assets.push_back(m);
          }
        }
      } else {
        updated->program_assets = assets.metal_assets;
      }
      return updated;
    };

    const bool resumed_shared =
        copy.resumed_prefill_schedule == copy.prefill_schedule;
    const bool fallback_is_fresh =
        copy.fallback_prefill_schedule == copy.prefill_schedule;
    const bool fallback_is_resumed =
        !fallback_is_fresh &&
        copy.fallback_prefill_schedule == copy.resumed_prefill_schedule;

    copy.prefill_schedule = attach(copy.prefill_schedule);
    copy.resumed_prefill_schedule = resumed_shared
                                        ? copy.prefill_schedule
                                        : attach(copy.resumed_prefill_schedule);
    if (fallback_is_fresh) {
      copy.fallback_prefill_schedule = copy.prefill_schedule;
    } else if (fallback_is_resumed) {
      copy.fallback_prefill_schedule = copy.resumed_prefill_schedule;
    } else {
      copy.fallback_prefill_schedule = attach(copy.fallback_prefill_schedule);
    }
    copy.decode_schedule = attach(copy.decode_schedule);
    return make(std::move(copy));
  }
  static const ExecutionPlan::Data& data(const ExecutionPlan& plan) {
    return *plan.data_;
  }
};

struct TensorSliceRef {
  std::uint32_t tensor = 0;
  std::uint64_t byte_offset = 0;
  std::uint64_t byte_length = 0;
};

struct TensorLocation {
  std::uint32_t file_index = 0;
  std::uint64_t start = 0;
  std::uint64_t length = 0;
};

inline bool is_power_of_two(std::uint64_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

// Locates one tensor slice inside its artifact file using checked arithmetic.
Result<TensorLocation> locate_tensor_slice(const models::ResolvedModel& model,
                                           TensorSliceRef slice, Stage stage);

// Canonical derived-asset cache key for one TransformOutputSpec. Shared by
// configuration and preparation so precomputed derived weights are always
// found and reused without recomputation on matching loads.
std::string compute_transform_derived_key(
    const models::ResolvedModel& model, const models::TensorSet& set,
    const models::ModelSelection& selection, std::string_view implementation_id,
    std::uint32_t implementation_version, std::uint64_t device_registry_id,
    const TransformOutputSpec& output,
    const std::vector<TensorLocation>& input_locations);

// Deterministic filesystem-safe key for a ModelSelection under derived/configs.
std::string selection_storage_key(const models::ModelSelection& selection);

// Computes the scoped immutable plan_id covering all effective dependencies of
// `plan` (excluding requested `ane_prefill` policy when effective targets and
// layout are identical).
std::string compute_execution_plan_id(const models::ResolvedModel& model,
                                      const ExecutionPlan::Data& plan);

struct CompiledCandidatePlan {
  enum class Outcome : std::uint8_t {
    kValid,
    kIneligible,
    kIncomplete,
  };
  Outcome outcome = Outcome::kIncomplete;
  std::vector<AssessmentReason> reasons;
  std::optional<ExecutionPlan> plan;
  std::optional<PrefillPlacementPreview> preview;
  std::shared_ptr<const ExecutionImplementation> implementation;
};

// Shared planning core used by `assess()`, `preview_configuration()`, and
// `configure_model()`. Validates weights, auxiliaries, transforms, state
// owners/aliases, mapped weight spans, ordered phase schedules, scratch
// schedule, ANE prefill policy and host/session storage without mutating store
// state.
CompiledCandidatePlan compile_candidate_plan(
    const models::ResolvedModel& model, const DeviceCapabilities& device,
    const ExecutionRegistry& registry, const WorkloadSettings& settings,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources,
    const LogicalGraph& graph,
    const ExecutionPlan* active_plan_for_reload_check);

// Shared JSON serialization/deserialization helpers for persisted artifacts.
std::string serialize_execution_plan(const ExecutionPlan& plan);
Result<ExecutionPlan> parse_execution_plan(std::string_view text);

// Exact worst-case per-submission cache transfer resource requirements for a
// legal live batch (simultaneous paged + fixed + 256-byte slice alignment,
// plus worst-case dispatch, plane-descriptor, and active page-table counts).
struct BatchTransferRequirements {
  std::uint64_t ane_staged_chunk_bytes = 0;
  std::uint64_t batch_staging_bytes = 0;
  std::uint32_t max_dispatches_per_slot = 0;
  std::uint32_t plane_descs_per_slot = 0;
  std::uint32_t page_table_entries_per_slot = 0;
};

Result<BatchTransferRequirements> compute_batch_transfer_requirements(
    const CachePoolGeometry& geometry, const WorkloadSettings& settings,
    std::uint32_t effective_sequences,
    const std::optional<AnePrefillCapability>& ane_cap);

Result<void> validate_cache_transfer_feasibility(
    const CachePoolGeometry& geometry, const ScratchLayoutPlan& scratch_layout,
    const WorkloadSettings& settings, std::uint32_t effective_sequences,
    const std::optional<AnePrefillCapability>& ane_cap);

}  // namespace planning_internal
}  // namespace metallm::runtime

#endif  // METALLM_SRC_RUNTIME_PLANNING_PLANNING_INTERNAL_HPP_
