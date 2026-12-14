#ifndef METALLM_RUNTIME_PREPARATION_HPP_
#define METALLM_RUNTIME_PREPARATION_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stop_token>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/planner.hpp"

namespace metallm::runtime {

// Where one bound weight lives after preparation. `buffer` indexes the
// prepared model's device buffers; the range is within that buffer.
struct PreparedWeight {
  std::uint32_t binding;  // Index into ResolvedModel::bindings.
  WeightPlacement::Kind kind;
  std::uint32_t buffer;
  std::uint64_t offset;
  std::uint64_t length;
};

// A model ready for admission. Owns, for its whole lifetime: the artifact
// lease, every file mapping backing a no-copy buffer, derived assets and the
// device buffers. Consumers that submit GPU work retain the shared pointer
// until that work completes. Destruction releases buffers, mappings and the
// artifact lease before releasing the steady reservation.
class PreparedModel {
 public:
  const models::ResolvedModel& model() const;
  const LoadPlan& plan() const;
  const std::vector<PreparedWeight>& weights() const;
  std::uint32_t buffer_count() const;

  struct State;
  explicit PreparedModel(std::unique_ptr<State> state);
  ~PreparedModel();
  PreparedModel(const PreparedModel&) = delete;
  PreparedModel& operator=(const PreparedModel&) = delete;

 private:
  std::unique_ptr<State> state_;
};

// Maps or materializes weights per the plan, runs implementation transforms
// (reusing a matching derived asset when present), and creates device
// buffers. `plan` must come from an Eligible assessment of `model` with
// `implementation`, and `reservation` must be an active Phase::kPreparing
// reservation covering `plan`'s steady and peak byte counts; completed,
// moved-from or mismatched reservations and plans are kInvalidArgument. Source
// weights use no-copy shared buffers over page-aligned mapped ranges, split at
// the device's buffer length limit. On success, once temporary preparation
// work finishes, `prepare()` transitions the reservation to Phase::kSteady so
// transient preparation bytes are released and steady capacity is retained by
// the PreparedModel. Failure or cancellation unwinds every partial resource
// before releasing the entire reservation.
Result<std::shared_ptr<const PreparedModel>> prepare(
    const models::ResolvedModel& model, const LoadPlan& plan,
    Reservation reservation, const ExecutionImplementation& implementation,
    const models::ModelStore& store, const std::stop_token& stop);

// A Core ML program compiled into the store's derived assets. The compiled
// package is keyed by source content digests and the OS build; an existing
// compatible package is reused. Holds the artifact lease.
struct CompiledFrameworkProgram {
  models::ArtifactHandle source;           // Lease on the source artifact.
  std::filesystem::path compiled_package;  // Under derived/.
  std::vector<models::FeatureBinding> inputs;
  std::vector<models::FeatureBinding> outputs;
  std::vector<models::FeatureBinding> states;
};

// Compiles a source Core ML specification or package, or validates and loads
// the description of a compiled package. kInvalidArgument when the artifact
// has no Core ML FrameworkProgram.
// The artifact is leased from `store` for as long as the result exists.
Result<CompiledFrameworkProgram> prepare_framework_program(
    const models::ArtifactDescription& artifact,
    const models::ModelStore& store, const std::stop_token& stop);

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_PREPARATION_HPP_
