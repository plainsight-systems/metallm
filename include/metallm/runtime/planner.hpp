#ifndef METALLM_RUNTIME_PLANNER_HPP_
#define METALLM_RUNTIME_PLANNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/inference/host_storage.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::runtime {

struct Assessment;

class Reservation;
class ReservationLedger;

// An immutable, reservation-ready live load plan produced exclusively by
// `assess()`. Distinct from a persisted `ExecutionPlan`: only eligible
// assessments issue a `LoadPlan`, and its invariants (complete primary and
// auxiliary weight placement or transform consumption, valid tensor views,
// semantic and physical state aliasing, positive payload sizes for non-empty
// states, derived mapped spans and scratch layout, checked byte accounting,
// prefill placement policy, and dual-budget limits) are established at
// assessment time and cannot be altered afterwards. Copying is O(1) and shares
// the immutable payload; there is no empty or unassessed LoadPlan state.
class LoadPlan {
 public:
  LoadPlan() = delete;
  LoadPlan(const LoadPlan&) = default;
  LoadPlan& operator=(const LoadPlan&) = default;
  ~LoadPlan() = default;

  const models::ArtifactId& artifact() const;
  const models::ModelSelection& selection() const;
  const WorkloadSettings& settings() const;
  std::string_view execution_plan_id() const;
  std::string_view implementation_id() const;
  std::uint32_t implementation_version() const;
  std::string_view backend_compatibility_key() const;
  std::uint64_t device_registry_id() const;
  const ExecutionRequirements& requirements() const;
  const std::vector<StateOwnerRange>& state_owner_ranges() const;
  const CachePoolGeometry& cache_geometry() const;
  const RetainedLogitsPoolSpec& retained_logits_pool() const;
  const PreparedStateLayout& state_layout() const;
  const PhaseSchedule& prefill_schedule() const;
  const PhaseSchedule& resumed_prefill_schedule() const;
  const PhaseSchedule* fallback_prefill_schedule() const;
  const PhaseSchedule& select_prefill_schedule(
      std::uint64_t prefix_position, bool use_metal_fallback = false) const;
  const PhaseSchedule& decode_schedule() const;
  const MappedWeightPlan& mapped_source_weights() const;
  const ScratchLayoutPlan& scratch_layout() const;
  const std::vector<TransformAssetBinding>& transform_assets() const;
  const std::vector<std::string>& program_assets() const;
  const PrefillPlacementPreview& prefill_preview() const;
  const std::optional<AnePrefillCapability>& ane_capability() const;
  const DecodeLookaheadPlan& decode_lookahead() const;
  const MemoryEstimate& estimate() const;
  const std::optional<tokenizer::TokenizerResourceRequirements>&
  tokenizer_resources() const;
  const inference::HostStorageSpec& host_storage_spec() const;
  const inference::HostStorageRequirements& host_storage_requirements() const;
  const inference::SessionStorageSpec& session_storage_spec() const;
  const inference::SessionStorageRequirements& session_storage_requirements()
      const;
  std::uint32_t max_sequences() const;  // Effective concurrent sequences.
  std::uint64_t max_context_tokens() const;

  // True when both handles refer to the same assessed plan.
  friend bool operator==(const LoadPlan& lhs, const LoadPlan& rhs) {
    return lhs.data_ == rhs.data_;
  }

  struct Data;

 private:
  friend class Reservation;
  friend class ReservationLedger;
  friend Assessment assess(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ExecutionRegistry& registry, const WorkloadSettings& settings,
      const ReservationLedger& ledger,
      std::optional<tokenizer::TokenizerResourceRequirements>
          tokenizer_resources);
  friend Assessment assess(const ExecutionPlan& saved_plan,
                           const models::ResolvedModel& model,
                           const DeviceCapabilities& device,
                           const ExecutionRegistry& registry,
                           const ReservationLedger& ledger);
  explicit LoadPlan(std::shared_ptr<const Data> data);

  std::shared_ptr<const Data> data_;
};

struct AssessmentReason {
  ErrorCode code;
  std::string message;
};

// Separate results per question: a complete assessment either accepts with
// an immutable LoadPlan or rejects with reasons; an incomplete one names what
// is missing.
struct Assessment {
  enum class Status : std::uint8_t { kEligible, kIneligible, kIncomplete };
  Status status;
  std::vector<AssessmentReason> reasons;
  std::optional<MemoryEstimate> estimate;
  std::optional<PrefillPlacementPreview> prefill_preview;
  std::optional<LoadPlan> plan;  // Present only when eligible.
};

// Budget held for a model's preparation and prepared lifetime across both
// unified memory and the combined live Metal working set. Move-only.
// Starts in Phase::kPreparing holding unified peak_bytes() and Metal
// metal_peak_bytes(), bound to the assessed LoadPlan that created it.
// complete_preparation() transitions once to Phase::kSteady, releasing the
// transient preparation bytes on both budgets and retaining steady charges.
// Destruction returns the currently held capacities to the originating ledger,
// even if the ledger handle was destroyed first.
class Reservation {
 public:
  enum class Phase : std::uint8_t {
    kEmpty,      // Moved-from; holds no capacity.
    kPreparing,  // Holds peak bytes on unified and Metal budgets.
    kSteady,     // Holds steady bytes after preparation completed.
  };

  Reservation(Reservation&& other) noexcept;
  Reservation& operator=(Reservation&& other) noexcept;
  Reservation(const Reservation&) = delete;
  Reservation& operator=(const Reservation&) = delete;
  ~Reservation();

  Phase phase() const { return phase_; }
  // Unified capacity currently charged to the ledger.
  std::uint64_t held_bytes() const { return held_bytes_; }
  // Unified steady capacity retained after preparation completes.
  std::uint64_t steady_bytes() const { return steady_bytes_; }
  // Metal working set capacity currently charged to the ledger.
  std::uint64_t metal_held_bytes() const { return metal_held_bytes_; }
  // Metal working set steady capacity retained after preparation completes.
  std::uint64_t metal_steady_bytes() const { return metal_steady_bytes_; }

  // True when this reservation is active and was issued for `plan` (false when
  // moved-from or issued for a different assessed plan).
  bool matches_plan(const LoadPlan& plan) const;

  // Transitions a kPreparing reservation to kSteady and releases transient
  // preparation bytes on both unified and Metal budgets back to the ledger.
  // Idempotent: calling again or on a kEmpty reservation releases nothing.
  void complete_preparation() noexcept;

  struct LedgerState;

 private:
  friend class ReservationLedger;
  friend class PreparedModel;
  bool try_charge_additional_unified(std::uint64_t bytes) noexcept;
  void release_additional_unified(std::uint64_t bytes) noexcept;
  struct Charge {
    std::uint64_t steady = 0;
    std::uint64_t peak = 0;
    std::uint64_t metal_steady = 0;
    std::uint64_t metal_peak = 0;
    std::shared_ptr<const LoadPlan::Data> plan;
  };
  Reservation(std::shared_ptr<LedgerState> ledger, Charge charge);

  std::shared_ptr<LedgerState> ledger_;
  std::uint64_t steady_bytes_ = 0;
  std::uint64_t held_bytes_ = 0;
  std::uint64_t metal_steady_bytes_ = 0;
  std::uint64_t metal_held_bytes_ = 0;
  std::shared_ptr<const LoadPlan::Data> plan_;
  Phase phase_ = Phase::kEmpty;
};

// Tracks reserved bytes independently against unified memory capacity and the
// combined live Metal working set capacity. Copies share one ledger.
// Thread-safe. A shared Metal buffer counts once in unified capacity and once
// in Metal working set capacity because it represents one physical allocation.
class ReservationLedger {
 public:
  explicit ReservationLedger(std::uint64_t capacity);
  ReservationLedger(std::uint64_t unified_capacity,
                    std::uint64_t metal_working_set_capacity);

  std::uint64_t capacity() const;
  std::uint64_t reserved() const;
  std::uint64_t unified_capacity() const;
  std::uint64_t unified_reserved() const;
  std::uint64_t metal_working_set_capacity() const;
  std::uint64_t metal_working_set_reserved() const;

  // Atomically revalidates the assessed plan's unified load peak and combined
  // live Metal working set peak against remaining capacities and charges both.
  // Returns a Phase::kPreparing reservation bound to `plan`, or
  // kResourceExhausted when either budget no longer fits.
  Result<Reservation> reserve(const LoadPlan& plan) const;

 private:
  std::shared_ptr<Reservation::LedgerState> state_;
};

// Combines a resolved model, device facts, registered implementations, user
// settings, current reservations and optional compiled tokenizer resource
// requirements into an assessment. Host overhead is computed through Round 1's
// `compute_host_storage_requirements()` and
// `compute_session_storage_requirements()`. Source weight bytes equal the
// exact page-aligned mapped span union derived by
// `derive_mapped_weight_spans()`. Deterministic: identical inputs produce the
// same assessment.
Assessment assess(const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const WorkloadSettings& settings,
                  const ReservationLedger& ledger,
                  std::optional<tokenizer::TokenizerResourceRequirements>
                      tokenizer_resources = std::nullopt);

// Live admission assessment against an already persisted, immutable
// `ExecutionPlan`. Validates plan compatibility with `model`, `device`, and
// the installed `registry` (implementation id, version, and backend
// compatibility key), checks unified peak and combined live Metal working set
// budgets against `ledger`, and issues a live `LoadPlan` without recompiling
// graphs, transforming weights, or recomputing scratch layout. Reports
// `Status::kIncomplete` with no `LoadPlan` when `registry` has no registered
// implementations.
Assessment assess(const ExecutionPlan& saved_plan,
                  const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const ReservationLedger& ledger);

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_PLANNER_HPP_
