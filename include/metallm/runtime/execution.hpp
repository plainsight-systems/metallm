#ifndef METALLM_RUNTIME_EXECUTION_HPP_
#define METALLM_RUNTIME_EXECUTION_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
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

// One named source tensor input consumed by a weight transformation (e.g.,
// primary weight plus quantization scale and zero-point tensors).
struct TransformInput {
  std::string name;          // Stable input role, e.g. "weight", "scale".
  std::uint32_t tensor = 0;  // Index into ArtifactDescription::tensors.
  std::uint64_t byte_offset = 0;
  std::uint64_t byte_length = 0;  // 0 means the tensor's full byte range.
  friend bool operator==(const TransformInput&,
                         const TransformInput&) = default;
};

// One physical transformed output allocation produced by
// ExecutionImplementation::transform. Multiple WeightPlacement bindings may
// reference views within the same TransformOutputSpec.
struct TransformOutputSpec {
  std::uint32_t id = 0;  // Unique within ExecutionRequirements::transforms.
  Encoding output_encoding = Encoding::kF16;
  std::uint64_t output_bytes = 0;
  std::uint64_t alignment = 1;  // Power of two >= 1.
  std::vector<TransformInput> inputs;
  // Deterministic implementation parameters affecting the transformed output
  // bytes (included in derived-asset identity).
  std::string parameters;
  friend bool operator==(const TransformOutputSpec&,
                         const TransformOutputSpec&) = default;
};

// Borrowed source bytes for one TransformInput passed to transform().
struct NamedInputView {
  std::string_view name;
  std::uint32_t tensor = 0;
  std::span<const std::byte> bytes;
};

// How preparation must provide one bound weight (or one of its named
// auxiliaries) to the execution implementation.
// Invariants:
//  - Every ResolvedModel::bindings entry must have exactly one primary
//    placement (auxiliary_name == std::nullopt).
//  - Every AuxiliaryTensorRef on a binding must either have an explicit
//    placement with matching (binding, auxiliary_name) or be consumed as a
//    TransformInput of that binding's TransformOutputSpec.
struct WeightPlacement {
  enum class Kind : std::uint8_t {
    kSourceBytes,  // Use the artifact bytes unchanged (mapped, no copy).
    kTransformed,  // View into a TransformOutputSpec allocation.
  };
  std::uint32_t binding = 0;  // Index into ResolvedModel::bindings.
  // Absent for the binding's primary weight; otherwise matches an
  // AuxiliaryTensorRef::name on ResolvedModel::bindings[binding].
  std::optional<std::string> auxiliary_name;
  Kind kind = Kind::kSourceBytes;
  // For kTransformed: TransformOutputSpec::id and byte range within it.
  std::uint32_t transform_output = 0;
  std::uint64_t view_offset = 0;
  std::uint64_t view_length = 0;  // 0 means the entire transform output.
  friend bool operator==(const WeightPlacement&,
                         const WeightPlacement&) = default;
};

// Per-sequence full-history token-block state: bytes_per_block * ceil(T / B).
// Non-empty states require bytes_per_block > 0 and block_tokens > 0.
struct FullHistoryStateAllocation {
  std::uint64_t bytes_per_block = 0;
  std::uint32_t block_tokens = 0;  // Must be > 0.
  friend bool operator==(const FullHistoryStateAllocation&,
                         const FullHistoryStateAllocation&) = default;
};

// Per-sequence window-bounded token-block state:
// bytes_per_block * ceil(min(T, window_tokens + overlap_tokens) / B).
// Non-empty states require bytes_per_block > 0 and block_tokens > 0.
struct WindowBoundedStateAllocation {
  std::uint64_t bytes_per_block = 0;
  std::uint32_t block_tokens = 0;    // Must be > 0.
  std::uint64_t window_tokens = 0;   // Must be >= semantic window.
  std::uint64_t overlap_tokens = 0;  // Implementation-required extra overlap.
  friend bool operator==(const WindowBoundedStateAllocation&,
                         const WindowBoundedStateAllocation&) = default;
};

// Per-sequence fixed-size state independent of context length.
// Non-empty FixedTensorState descriptors require bytes > 0.
struct FixedSizeStateAllocation {
  std::uint64_t bytes = 0;
  friend bool operator==(const FixedSizeStateAllocation&,
                         const FixedSizeStateAllocation&) = default;
};

using StateRetentionRequirement =
    std::variant<FullHistoryStateAllocation, WindowBoundedStateAllocation,
                 FixedSizeStateAllocation>;

// Physical storage requirement for one models::StateSpec entry.
// Non-alias states must carry distinct `owner_id` values. An alias requires a
// matching semantic `models::StateSpec::alias_of_state` declaration, compatible
// geometry/reset semantics, and identical physical owner, encoding, alignment,
// fixed_metadata_bytes and retention so independent mutable state can never be
// silently erased.
struct StateRequirement {
  std::uint32_t state_id = 0;  // Matches models::StateSpec::id.
  std::uint32_t owner_id = 0;  // Physical allocation owner identity.
  Encoding encoding = Encoding::kF16;
  std::uint64_t alignment = 1;             // Power of two >= 1.
  std::uint64_t fixed_metadata_bytes = 0;  // Per-sequence metadata cost.
  StateRetentionRequirement retention;
  std::optional<std::uint32_t> alias_of_state_id;
  friend bool operator==(const StateRequirement&,
                         const StateRequirement&) = default;
};

// The workload envelope scratch requirements are computed for.
struct ShapeEnvelope {
  std::uint32_t max_sequences;
  std::uint32_t max_batch_tokens;
  std::uint64_t max_context_tokens;
};

struct ExecutionRequirements {
  std::vector<WeightPlacement> weights;
  std::vector<TransformOutputSpec> transforms;
  std::vector<StateRequirement> state;
  std::uint64_t host_overhead_bytes = 0;          // Steady host overhead.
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

  // Writes the transformed representation for one TransformOutputSpec. Called
  // once per unique TransformOutputSpec; `inputs` matches `output.inputs` in
  // order and `destination.size()` equals `output.output_bytes`.
  virtual Result<void> transform(const models::ResolvedModel& model,
                                 const TransformOutputSpec& output,
                                 std::span<const NamedInputView> inputs,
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
