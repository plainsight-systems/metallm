#ifndef METALLM_RUNTIME_PLANNER_HPP_
#define METALLM_RUNTIME_PLANNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::runtime {

struct Assessment;

// User-facing workload settings. "Worker" means an active request; the cache
// budget covers persistent sequence state only.
struct WorkloadSettings {
  std::uint64_t cache_budget_bytes;
  std::uint32_t worker_limit;
  std::uint64_t max_context_tokens;
  std::uint32_t max_batch_tokens;
};

// Byte accounting for one candidate load. Categories are disjoint.
struct MemoryEstimate {
  std::uint64_t source_weight_bytes = 0;   // Mapped artifact bytes used.
  std::uint64_t derived_weight_bytes = 0;  // Transformed weights.
  std::uint64_t state_bytes = 0;           // Persistent sequence state pool.
  std::uint64_t scratch_bytes = 0;
  std::uint64_t host_overhead_bytes = 0;     // Steady host-side overhead.
  std::uint64_t preparation_peak_bytes = 0;  // Transient during load.
  std::uint64_t steady_bytes() const;
  std::uint64_t peak_bytes() const;
};

class Reservation;
class ReservationLedger;

// An immutable, reservation-ready plan produced exclusively by `assess()`.
// Every invariant (complete primary and auxiliary weight placement or transform
// consumption, valid tensor views, semantic and physical state aliasing,
// positive payload sizes for non-empty states, checked byte accounting and
// workload limits) is established at assessment time and cannot be altered
// afterwards. Copying is O(1) and shares the immutable payload; there is no
// empty or unassessed LoadPlan state.
class LoadPlan {
 public:
  LoadPlan() = delete;
  LoadPlan(const LoadPlan&) = default;
  LoadPlan& operator=(const LoadPlan&) = default;
  ~LoadPlan() = default;

  const models::ArtifactId& artifact() const;
  const models::ModelSelection& selection() const;
  const WorkloadSettings& settings() const;
  std::string_view implementation_id() const;
  std::uint32_t implementation_version() const;
  std::uint64_t device_registry_id() const;
  const ExecutionRequirements& requirements() const;
  const MemoryEstimate& estimate() const;
  const std::optional<tokenizer::TokenizerResourceRequirements>&
  tokenizer_resources() const;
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
  std::optional<LoadPlan> plan;  // Present only when eligible.
};

// Budget held for a model's preparation and prepared lifetime. Move-only.
// Starts in Phase::kPreparing holding peak_bytes() (steady_bytes() plus
// preparation_peak_bytes) and bound to the assessed LoadPlan that created it.
// complete_preparation() transitions once to Phase::kSteady, releasing the
// transient preparation bytes and retaining steady_bytes(). Destruction returns
// the currently held capacity to the originating ledger, even if the ledger
// handle was destroyed first.
class Reservation {
 public:
  enum class Phase : std::uint8_t {
    kEmpty,      // Moved-from; holds no capacity.
    kPreparing,  // Holds steady_bytes() + preparation_peak_bytes.
    kSteady,     // Holds steady_bytes() after preparation completed.
  };

  Reservation(Reservation&& other) noexcept;
  Reservation& operator=(Reservation&& other) noexcept;
  Reservation(const Reservation&) = delete;
  Reservation& operator=(const Reservation&) = delete;
  ~Reservation();

  Phase phase() const { return phase_; }
  // Capacity currently charged to the ledger: peak_bytes() while kPreparing,
  // steady_bytes() while kSteady, and 0 when kEmpty.
  std::uint64_t held_bytes() const { return held_bytes_; }
  // Steady capacity retained after preparation completes (0 when kEmpty).
  std::uint64_t steady_bytes() const { return steady_bytes_; }

  // True when this reservation is active and was issued for `plan` (false when
  // moved-from or issued for a different assessed plan).
  bool matches_plan(const LoadPlan& plan) const;

  // Transitions a kPreparing reservation to kSteady and releases its transient
  // preparation bytes (held_bytes() - steady_bytes()) back to the ledger.
  // Idempotent: calling again or on a kEmpty reservation releases nothing.
  void complete_preparation() noexcept;

  struct LedgerState;

 private:
  friend class ReservationLedger;
  struct Charge {
    std::uint64_t steady;
    std::uint64_t peak;
    std::shared_ptr<const LoadPlan::Data> plan;
  };
  Reservation(std::shared_ptr<LedgerState> ledger, Charge charge);

  std::shared_ptr<LedgerState> ledger_;
  std::uint64_t steady_bytes_ = 0;
  std::uint64_t held_bytes_ = 0;
  std::shared_ptr<const LoadPlan::Data> plan_;
  Phase phase_ = Phase::kEmpty;
};

// Tracks reserved bytes against a capacity. Copies share one ledger.
// Thread-safe. A reservation accounts for budget; the runtime acquires
// physical backing separately.
class ReservationLedger {
 public:
  explicit ReservationLedger(std::uint64_t capacity);

  std::uint64_t capacity() const;
  std::uint64_t reserved() const;

  // Revalidates the assessed plan's peak against the remaining capacity and
  // atomically charges peak_bytes() (steady_bytes() + preparation_peak_bytes).
  // Returns a Phase::kPreparing reservation bound to `plan`, or
  // kResourceExhausted when it no longer fits.
  Result<Reservation> reserve(const LoadPlan& plan) const;

 private:
  std::shared_ptr<Reservation::LedgerState> state_;
};

// Combines a resolved model, device facts, registered implementations, user
// settings, current reservations and optional compiled tokenizer resource
// requirements into an assessment. When `tokenizer_resources` is supplied,
// `MemoryEstimate::host_overhead_bytes` includes resident mapped tokenizer
// tables and runtime bindings (once per model), bounded encode scratch,
// per-active-worker decode state and session host token history before mapping.
// Deterministic: the same inputs give the same assessment.
Assessment assess(const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const WorkloadSettings& settings,
                  const ReservationLedger& ledger,
                  std::optional<tokenizer::TokenizerResourceRequirements>
                      tokenizer_resources = std::nullopt);

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_PLANNER_HPP_
