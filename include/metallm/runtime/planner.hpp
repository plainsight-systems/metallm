#ifndef METALLM_RUNTIME_PLANNER_HPP_
#define METALLM_RUNTIME_PLANNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution.hpp"

namespace metallm::runtime {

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
  std::uint64_t state_bytes = 0;           // Sequence cache pool.
  std::uint64_t scratch_bytes = 0;
  std::uint64_t preparation_peak_bytes = 0;  // Transient during load.
  std::uint64_t steady_bytes() const;
  std::uint64_t peak_bytes() const;
};

// A reservation-ready plan. Every plan identifies its source artifact,
// settings, implementation and device.
struct LoadPlan {
  models::ArtifactId artifact;
  WorkloadSettings settings;
  std::string implementation_id;
  std::uint32_t implementation_version;
  std::uint64_t device_registry_id;
  ExecutionRequirements requirements;
  MemoryEstimate estimate;
  std::uint32_t max_sequences;  // Effective concurrent sequences.
  std::uint64_t max_context_tokens;
};

struct AssessmentReason {
  ErrorCode code;
  std::string message;
};

// Separate results per question: a complete assessment either accepts with
// a plan or rejects with reasons; an incomplete one names what is missing.
struct Assessment {
  enum class Status : std::uint8_t { kEligible, kIneligible, kIncomplete };
  Status status;
  std::vector<AssessmentReason> reasons;
  std::optional<MemoryEstimate> estimate;
  std::optional<LoadPlan> plan;  // Present only when eligible.
};

// Budget held for a prepared model. Destruction returns it to the ledger it
// came from, even if the ledger handle was destroyed first. Move-only.
class Reservation {
 public:
  Reservation(Reservation&&) noexcept = default;
  Reservation& operator=(Reservation&&) noexcept;
  Reservation(const Reservation&) = delete;
  Reservation& operator=(const Reservation&) = delete;
  ~Reservation();

  std::uint64_t bytes() const { return bytes_; }

  struct LedgerState;
  Reservation(std::shared_ptr<LedgerState> ledger, std::uint64_t bytes);

 private:
  std::shared_ptr<LedgerState> ledger_;
  std::uint64_t bytes_ = 0;
};

// Tracks reserved bytes against a capacity. Copies share one ledger.
// Thread-safe. A reservation accounts for budget; the runtime acquires
// physical backing separately.
class ReservationLedger {
 public:
  explicit ReservationLedger(std::uint64_t capacity);

  std::uint64_t capacity() const;
  std::uint64_t reserved() const;

  // Revalidates the plan's peak against the remaining capacity and reserves
  // its steady bytes. kResourceExhausted when it no longer fits.
  Result<Reservation> reserve(const LoadPlan& plan) const;

 private:
  std::shared_ptr<Reservation::LedgerState> state_;
};

// Combines a resolved model, device facts, registered implementations, user
// settings and current reservations into an assessment. Deterministic: the
// same inputs give the same assessment.
Assessment assess(const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const WorkloadSettings& settings,
                  const ReservationLedger& ledger);

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_PLANNER_HPP_
