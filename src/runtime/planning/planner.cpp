#include "metallm/runtime/planner.hpp"

#include <algorithm>
#include <mutex>
#include <set>
#include <string>
#include <utility>

#include "core/checked.hpp"
#include "core/errors.hpp"

namespace metallm::runtime {

using internal::checked_add;
using internal::checked_mul;

// --- MemoryEstimate --------------------------------------------------------

// Estimates are built with checked arithmetic (see assess), so these sums
// cannot overflow for an estimate the planner produced.
std::uint64_t MemoryEstimate::steady_bytes() const {
  return source_weight_bytes + derived_weight_bytes + state_bytes +
         scratch_bytes;
}

std::uint64_t MemoryEstimate::peak_bytes() const {
  return steady_bytes() + preparation_peak_bytes;
}

// --- Reservations ----------------------------------------------------------

struct Reservation::LedgerState {
  explicit LedgerState(std::uint64_t total) : capacity(total) {}
  const std::uint64_t capacity;
  mutable std::mutex mutex;
  std::uint64_t reserved = 0;  // Guarded by mutex.
};

Reservation::Reservation(std::shared_ptr<LedgerState> ledger, Charge charge)
    : ledger_(std::move(ledger)),
      steady_bytes_(charge.steady),
      held_bytes_(charge.peak),
      phase_(Phase::kPreparing) {}

Reservation::Reservation(Reservation&& other) noexcept
    : ledger_(std::move(other.ledger_)),
      steady_bytes_(std::exchange(other.steady_bytes_, 0)),
      held_bytes_(std::exchange(other.held_bytes_, 0)),
      phase_(std::exchange(other.phase_, Phase::kEmpty)) {}

Reservation& Reservation::operator=(Reservation&& other) noexcept {
  if (this != &other) {
    const Reservation released(std::move(*this));
    ledger_ = std::move(other.ledger_);
    steady_bytes_ = std::exchange(other.steady_bytes_, 0);
    held_bytes_ = std::exchange(other.held_bytes_, 0);
    phase_ = std::exchange(other.phase_, Phase::kEmpty);
  }
  return *this;
}

void Reservation::complete_preparation() noexcept {
  if (phase_ != Phase::kPreparing || ledger_ == nullptr) {
    return;
  }
  const std::uint64_t release = held_bytes_ - steady_bytes_;
  if (release > 0) {
    const std::scoped_lock lock(ledger_->mutex);
    ledger_->reserved -= release;
  }
  held_bytes_ = steady_bytes_;
  phase_ = Phase::kSteady;
}

Reservation::~Reservation() {
  if (ledger_ != nullptr) {
    const std::scoped_lock lock(ledger_->mutex);
    ledger_->reserved -= held_bytes_;
  }
}

ReservationLedger::ReservationLedger(std::uint64_t capacity)
    : state_(std::make_shared<Reservation::LedgerState>(capacity)) {}

std::uint64_t ReservationLedger::capacity() const { return state_->capacity; }

std::uint64_t ReservationLedger::reserved() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->reserved;
}

Result<Reservation> ReservationLedger::reserve(const LoadPlan& plan) const {
  auto steady = checked_add(plan.estimate.source_weight_bytes,
                            plan.estimate.derived_weight_bytes);
  steady =
      steady ? checked_add(*steady, plan.estimate.state_bytes) : std::nullopt;
  steady =
      steady ? checked_add(*steady, plan.estimate.scratch_bytes) : std::nullopt;
  const auto peak =
      steady ? checked_add(*steady, plan.estimate.preparation_peak_bytes)
             : std::nullopt;
  if (!peak) {
    return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                          "plan memory estimate overflows");
  }
  const std::scoped_lock lock(state_->mutex);
  const std::uint64_t remaining = state_->capacity - state_->reserved;
  if (*peak > remaining) {
    return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                          "plan needs " + std::to_string(*peak) +
                              " bytes at peak but " +
                              std::to_string(remaining) + " remain unreserved",
                          {}, Retryability::kTransient);
  }
  state_->reserved += *peak;
  return Reservation(state_,
                     Reservation::Charge{.steady = *steady, .peak = *peak});
}

// --- assess ----------------------------------------------------------------

namespace {

Assessment reject(Assessment::Status status,
                  std::vector<AssessmentReason> reasons,
                  std::optional<MemoryEstimate> estimate = std::nullopt) {
  return Assessment{.status = status,
                    .reasons = std::move(reasons),
                    .estimate = estimate,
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

struct Candidate {
  std::optional<LoadPlan> plan;
  std::optional<MemoryEstimate> estimate;
  std::vector<AssessmentReason> reasons;  // Why this implementation fails.
};

Candidate evaluate(const ExecutionImplementation& implementation,
                   const models::ResolvedModel& model,
                   const DeviceCapabilities& device,
                   const WorkloadSettings& settings,
                   const ReservationLedger& ledger) {
  Candidate candidate;
  const std::string label = std::string(implementation.id()) + " v" +
                            std::to_string(implementation.version());
  const auto fail = [&](ErrorCode code, const std::string& message) {
    candidate.reasons.push_back({code, label + ": " + message});
    return std::move(candidate);
  };
  auto requirements = implementation.requirements(model, device);
  if (!requirements) {
    return fail(requirements.error().code, requirements.error().detail);
  }
  const models::TensorSet* tensors =
      (model.artifact.tensors ? &*model.artifact.tensors : nullptr);
  if (tensors == nullptr) {
    return fail(ErrorCode::kUnsupported, "artifact has no tensor set");
  }

  MemoryEstimate estimate;
  // Source bytes are counted once per tensor: a tied output head shares the
  // embedding's mapped bytes.
  std::optional<std::uint64_t> source = 0;
  std::set<std::uint32_t> counted;
  std::optional<std::uint64_t> derived = 0;
  for (const WeightPlacement& placement : requirements->weights) {
    if (placement.binding >= model.bindings.size() ||
        model.bindings[placement.binding].tensor >= tensors->tensors.size()) {
      return fail(ErrorCode::kInvalidArgument,
                  "placement refers to an unknown binding");
    }
    if (placement.kind == WeightPlacement::Kind::kSourceBytes) {
      const auto& tensor =
          tensors->tensors[model.bindings[placement.binding].tensor];
      if (counted.insert(model.bindings[placement.binding].tensor).second) {
        source = source ? checked_add(*source, tensor.byte_extent) : source;
      }
    } else {
      if (placement.output_bytes > device.max_buffer_length) {
        return fail(ErrorCode::kResourceExhausted,
                    "a transformed weight exceeds the device buffer limit");
      }
      derived =
          derived ? checked_add(*derived, placement.output_bytes) : derived;
    }
  }

  // Persistent state for one sequence at the full context, rounded up to
  // each layer's allocation block.
  std::optional<std::uint64_t> per_sequence = 0;
  for (const StateEncoding& layer : requirements->state) {
    if (layer.block_tokens == 0) {
      return fail(ErrorCode::kInvalidArgument, "state block size is zero");
    }
    const std::uint64_t blocks =
        (settings.max_context_tokens + layer.block_tokens - 1) /
        layer.block_tokens;
    const auto tokens = checked_mul(blocks, layer.block_tokens);
    const auto bytes =
        tokens ? checked_mul(*tokens, layer.bytes_per_token) : std::nullopt;
    per_sequence = per_sequence && bytes ? checked_add(*per_sequence, *bytes)
                                         : std::nullopt;
  }
  if (!source || !derived || !per_sequence) {
    return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
  }
  std::uint64_t sequences = settings.worker_limit;
  if (*per_sequence > 0) {
    sequences = std::min<std::uint64_t>(
        sequences, settings.cache_budget_bytes / *per_sequence);
  }
  if (sequences == 0) {
    return fail(ErrorCode::kResourceExhausted,
                "cache budget " + std::to_string(settings.cache_budget_bytes) +
                    " bytes is below one sequence at the requested context (" +
                    std::to_string(*per_sequence) + " bytes)");
  }
  const auto state = checked_mul(sequences, *per_sequence);
  auto scratch = implementation.scratch_bytes(
      model,
      ShapeEnvelope{.max_sequences = static_cast<std::uint32_t>(sequences),
                    .max_batch_tokens = settings.max_batch_tokens,
                    .max_context_tokens = settings.max_context_tokens});
  if (!scratch) {
    return fail(scratch.error().code, scratch.error().detail);
  }
  estimate.source_weight_bytes = *source;
  estimate.derived_weight_bytes = *derived;
  estimate.state_bytes = state.value_or(0);
  estimate.scratch_bytes = *scratch;
  estimate.preparation_peak_bytes = requirements->transient_preparation_bytes;
  auto steady = state ? checked_add(*source, *derived) : std::nullopt;
  steady = steady ? checked_add(*steady, *state) : steady;
  steady = steady ? checked_add(*steady, *scratch) : steady;
  const auto peak =
      steady ? checked_add(*steady, estimate.preparation_peak_bytes) : steady;
  if (!peak) {
    return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
  }
  candidate.estimate = estimate;

  if (*peak > device.recommended_max_working_set) {
    return fail(ErrorCode::kResourceExhausted,
                "peak " + std::to_string(*peak) +
                    " bytes exceeds the device's recommended working set " +
                    std::to_string(device.recommended_max_working_set));
  }
  const std::uint64_t unreserved = ledger.capacity() - ledger.reserved();
  if (*peak > unreserved) {
    return fail(ErrorCode::kResourceExhausted,
                "peak " + std::to_string(*peak) + " bytes exceeds the " +
                    std::to_string(unreserved) +
                    " bytes not currently reserved");
  }
  candidate.plan =
      LoadPlan{.artifact = model.artifact.manifest.id,
               .settings = settings,
               .implementation_id = std::string(implementation.id()),
               .implementation_version = implementation.version(),
               .device_registry_id = device.registry_id,
               .requirements = std::move(*requirements),
               .estimate = estimate,
               .max_sequences = static_cast<std::uint32_t>(sequences),
               .max_context_tokens = settings.max_context_tokens};
  return candidate;
}

}  // namespace

Assessment assess(const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const WorkloadSettings& settings,
                  const ReservationLedger& ledger) {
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
  // The first implementation, in registration order, that accepts wins; the
  // reasons of every rejecting implementation are reported otherwise.
  std::vector<AssessmentReason> reasons;
  std::optional<MemoryEstimate> estimate;
  for (const auto& implementation : registry.implementations()) {
    Candidate candidate =
        evaluate(*implementation, model, device, settings, ledger);
    if (candidate.plan) {
      return Assessment{.status = Assessment::Status::kEligible,
                        .reasons = {},
                        .estimate = candidate.estimate,
                        .plan = std::move(candidate.plan)};
    }
    if (!estimate) {
      estimate = candidate.estimate;
    }
    reasons.insert(reasons.end(), candidate.reasons.begin(),
                   candidate.reasons.end());
  }
  return reject(Assessment::Status::kIneligible, std::move(reasons), estimate);
}

}  // namespace metallm::runtime
