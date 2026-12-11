#ifndef METALLM_TESTS_SUPPORT_TEST_EXECUTION_HPP_
#define METALLM_TESTS_SUPPORT_TEST_EXECUTION_HPP_

// TEST-ONLY execution implementation. It has no kernels and cannot run a
// model; it declares requirements so planning and preparation contracts can
// be exercised. It is never linked into the library or applications, and the
// production ExecutionRegistry stays empty.

#include <algorithm>
#include <cstring>
#include <string_view>

#include "metallm/runtime/execution.hpp"

namespace metallm::testing {

class TestOnlyExecution final : public runtime::ExecutionImplementation {
 public:
  struct Options {
    // Weights listed here are transformed (an identity copy); the rest use
    // source bytes.
    std::vector<models::TensorRole> transformed_roles;
    std::uint64_t scratch_bytes = 4096;
    std::uint64_t transient_bytes = 0;
    std::uint32_t block_tokens = 16;
    std::uint32_t version = 1;
  };

  TestOnlyExecution() = default;
  explicit TestOnlyExecution(Options options) : options_(std::move(options)) {}

  std::string_view id() const override { return "test-only"; }
  std::uint32_t version() const override { return options_.version; }

  Result<runtime::ExecutionRequirements> requirements(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& /*device*/) const override {
    runtime::ExecutionRequirements requirements;
    if (!model.artifact.tensors) {
      return std::unexpected(
          Error{.stage = Stage::kPlanning,
                .code = ErrorCode::kUnsupported,
                .retryability = Retryability::kPermanent,
                .artifact = model.artifact.manifest.id.hex,
                .file = {},
                .detail = "test-only execution needs tensors"});
    }
    const auto& tensors = model.artifact.tensors->tensors;
    for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
      const auto& binding = model.bindings[i];
      const bool transformed =
          std::find(options_.transformed_roles.begin(),
                    options_.transformed_roles.end(),
                    binding.role) != options_.transformed_roles.end();
      requirements.weights.push_back(runtime::WeightPlacement{
          .binding = i,
          .kind = transformed ? runtime::WeightPlacement::Kind::kTransformed
                              : runtime::WeightPlacement::Kind::kSourceBytes,
          .output_bytes =
              transformed ? tensors[binding.tensor].byte_extent : 0});
    }
    // F16 keys and values.
    for (const auto& layer : model.state) {
      requirements.state.push_back(runtime::StateEncoding{
          .layer = layer.layer,
          .bytes_per_token = 2ULL * layer.key_value_heads *
                             (layer.key_dimension + layer.value_dimension),
          .block_tokens = options_.block_tokens});
    }
    requirements.transient_preparation_bytes = options_.transient_bytes;
    return requirements;
  }

  Result<std::uint64_t> scratch_bytes(
      const models::ResolvedModel& /*model*/,
      const runtime::ShapeEnvelope& /*shape*/) const override {
    return options_.scratch_bytes;
  }

  Result<void> transform(const models::ResolvedModel& /*model*/,
                         const runtime::WeightPlacement& /*placement*/,
                         std::span<const std::byte> source,
                         std::span<std::byte> destination) const override {
    ++transform_calls_;
    std::memcpy(destination.data(), source.data(),
                std::min(source.size(), destination.size()));
    return {};
  }

  int transform_calls() const { return transform_calls_; }

 private:
  Options options_;
  mutable int transform_calls_ = 0;
};

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_TEST_EXECUTION_HPP_
