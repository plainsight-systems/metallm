#ifndef METALLM_RUNTIME_EXECUTION_HPP_
#define METALLM_RUNTIME_EXECUTION_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/models/adapter.hpp"

namespace metallm::runtime {

// Facts about the Metal device reported by the system. These are reported
// ceilings and budgets, not guaranteed allocation capacity.
struct DeviceCapabilities {
  std::string name;
  std::uint64_t registry_id = 0;
  std::vector<int> apple_families;  // e.g. {7, 8, 9}.
  bool unified_memory = false;
  std::uint64_t max_buffer_length = 0;
  std::uint64_t recommended_max_working_set = 0;
  std::uint64_t page_size = 0;  // Host VM page size.
};

// Queries the system default Metal device. kNotFound without a device.
Result<DeviceCapabilities> query_default_device();

// How preparation must provide one bound weight to the execution
// implementation.
struct WeightPlacement {
  enum class Kind : std::uint8_t {
    kSourceBytes,  // Use the artifact bytes unchanged (mapped, no copy).
    kTransformed,  // Produce `output_bytes` via the implementation transform.
  };
  std::uint32_t binding;  // Index into ResolvedModel::bindings.
  Kind kind;
  std::uint64_t output_bytes = 0;  // For kTransformed.
};

// Bytes one sequence needs per token for one layer's state, and the
// allocation granularity in tokens.
struct StateEncoding {
  std::uint32_t layer;
  std::uint64_t bytes_per_token;
  std::uint32_t block_tokens;
};

// The workload envelope scratch requirements are computed for.
struct ShapeEnvelope {
  std::uint32_t max_sequences;
  std::uint32_t max_batch_tokens;
  std::uint64_t max_context_tokens;
};

struct ExecutionRequirements {
  std::vector<WeightPlacement> weights;
  std::vector<StateEncoding> state;
  std::uint64_t transient_preparation_bytes = 0;  // Peak during transforms.
};

// A set of kernels (or a framework runtime) able to execute resolved models.
// Implementations are registered explicitly; their transforms and scratch
// requirements define the representation preparation produces.
class ExecutionImplementation {
 public:
  virtual ~ExecutionImplementation() = default;
  virtual std::string_view id() const = 0;
  virtual std::uint32_t version() const = 0;

  // kUnsupported, with the reason, when this implementation cannot run the
  // model on the device.
  virtual Result<ExecutionRequirements> requirements(
      const models::ResolvedModel& model,
      const DeviceCapabilities& device) const = 0;

  // Scratch and staging bytes for the envelope.
  virtual Result<std::uint64_t> scratch_bytes(
      const models::ResolvedModel& model, const ShapeEnvelope& shape) const = 0;

  // Writes the transformed representation of one weight. Called only for
  // kTransformed placements; `destination.size()` equals `output_bytes`.
  virtual Result<void> transform(const models::ResolvedModel& model,
                                 const WeightPlacement& placement,
                                 std::span<const std::byte> source,
                                 std::span<std::byte> destination) const = 0;
};

// Registered execution implementations. The production registry is empty
// until Metal kernels exist; with it, every assessment is incomplete and
// names the missing execution implementation.
class ExecutionRegistry {
 public:
  static ExecutionRegistry production();
  void add(std::shared_ptr<const ExecutionImplementation> implementation);
  std::span<const std::shared_ptr<const ExecutionImplementation>>
  implementations() const;

 private:
  std::vector<std::shared_ptr<const ExecutionImplementation>> implementations_;
};

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_EXECUTION_HPP_
