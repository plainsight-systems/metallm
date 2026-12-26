#ifndef METALLM_TESTS_SUPPORT_TEST_EXECUTION_HPP_
#define METALLM_TESTS_SUPPORT_TEST_EXECUTION_HPP_

// TEST-ONLY execution implementation. It has no kernels and cannot run a
// model; it declares requirements so planning and preparation contracts can
// be exercised. It is never linked into the library or applications, and the
// production ExecutionRegistry stays empty.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "metallm/runtime/execution.hpp"

namespace metallm::testing {

class TestOnlyExecution final : public runtime::ExecutionImplementation {
 public:
  struct Options {
    // Weights listed here are transformed; the rest use source bytes.
    std::vector<models::TensorRole> transformed_roles;
    // Optional second role combined with the first transformed role into one
    // shared TransformOutputSpec with two disjoint views.
    std::optional<models::TensorRole> shared_with_role;
    std::string transform_parameters;
    std::uint64_t scratch_bytes = 4096;
    std::uint64_t host_overhead_bytes = 0;
    std::uint64_t transient_bytes = 0;
    std::uint32_t block_tokens = 16;
    std::uint32_t version = 1;
    // Negative-test toggle: omit explicit placements for auxiliaries on
    // kSourceBytes bindings so planner rejection can be verified.
    bool omit_auxiliaries_on_source = false;
    // Optional custom state requirement builder for deterministic planner
    // tests.
    std::function<std::vector<runtime::StateRequirement>(
        const models::ResolvedModel&)>
        state_builder;
    // Negative-test toggle: refuse transform() invocations so tests can prove
    // a healthy load reuses cached derived assets without asserting call
    // counts.
    bool refuse_transforms = false;
    // Toggle missing cost reporting (surfaces as kIncomplete).
    bool costs_complete = true;
    std::string missing_cost_reason;
    // Optional ANE prefill capability declaration.
    std::optional<runtime::AnePrefillCapability> ane_capability;
    // Optional persistent retained-logits pool requirement.
    std::optional<runtime::RetainedLogitsRequirement> retained_logits;
    // Optional custom scratch schedule builder.
    std::function<Result<runtime::ScratchScheduleSpec>(
        const models::ResolvedModel&, const runtime::ShapeEnvelope&,
        runtime::ExecutionTarget)>
        scratch_schedule_builder;
    // Optional program asset preparation builder invoked during configuration.
    std::function<Result<std::vector<std::string>>(
        const models::ResolvedModel&, const runtime::DeviceCapabilities&,
        const runtime::ShapeEnvelope&, runtime::ExecutionTarget,
        const std::filesystem::path&, const std::stop_token&)>
        program_asset_builder;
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
    std::uint32_t next_transform_id = 0;

    // Optional shared-output pairing between the first matching binding of
    // transformed_roles[0] and the first matching binding of shared_with_role.
    std::optional<std::uint32_t> shared_primary;
    std::optional<std::uint32_t> shared_secondary;
    if (options_.shared_with_role && !options_.transformed_roles.empty()) {
      for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
        if (!shared_primary &&
            model.bindings[i].role == options_.transformed_roles.front()) {
          shared_primary = i;
        } else if (!shared_secondary &&
                   model.bindings[i].role == *options_.shared_with_role) {
          shared_secondary = i;
        }
      }
    }

    std::optional<std::uint32_t> shared_transform_id;
    std::uint64_t shared_primary_len = 0;
    std::uint64_t shared_secondary_len = 0;
    if (shared_primary && shared_secondary) {
      const auto& b0 = model.bindings[*shared_primary];
      const auto& b1 = model.bindings[*shared_secondary];
      shared_primary_len = tensors[b0.tensor].byte_extent;
      shared_secondary_len = tensors[b1.tensor].byte_extent;
      shared_transform_id = next_transform_id++;
      std::vector<runtime::TransformInput> inputs;
      inputs.push_back(runtime::TransformInput{.name = "primary",
                                               .tensor = b0.tensor,
                                               .byte_offset = 0,
                                               .byte_length = 0});
      inputs.push_back(runtime::TransformInput{.name = "secondary",
                                               .tensor = b1.tensor,
                                               .byte_offset = 0,
                                               .byte_length = 0});
      requirements.transforms.push_back(runtime::TransformOutputSpec{
          .id = *shared_transform_id,
          .output_encoding = tensors[b0.tensor].encoding,
          .output_bytes = shared_primary_len + shared_secondary_len,
          .alignment = 1,
          .inputs = std::move(inputs),
          .parameters = options_.transform_parameters});
    }

    for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
      if (shared_transform_id && shared_primary && i == *shared_primary) {
        requirements.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = std::nullopt,
            .kind = runtime::WeightPlacement::Kind::kTransformed,
            .transform_output = *shared_transform_id,
            .view_offset = 0,
            .view_length = shared_primary_len});
        continue;
      }
      if (shared_transform_id && shared_secondary && i == *shared_secondary) {
        requirements.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = std::nullopt,
            .kind = runtime::WeightPlacement::Kind::kTransformed,
            .transform_output = *shared_transform_id,
            .view_offset = shared_primary_len,
            .view_length = shared_secondary_len});
        continue;
      }
      const auto& binding = model.bindings[i];
      const bool transformed =
          std::find(options_.transformed_roles.begin(),
                    options_.transformed_roles.end(),
                    binding.role) != options_.transformed_roles.end();
      if (transformed) {
        const std::uint32_t tid = next_transform_id++;
        std::vector<runtime::TransformInput> inputs;
        inputs.push_back(runtime::TransformInput{.name = "weight",
                                                 .tensor = binding.tensor,
                                                 .byte_offset = 0,
                                                 .byte_length = 0});
        for (const auto& aux : binding.auxiliaries) {
          inputs.push_back(runtime::TransformInput{.name = aux.name,
                                                   .tensor = aux.tensor,
                                                   .byte_offset = 0,
                                                   .byte_length = 0});
        }
        requirements.transforms.push_back(runtime::TransformOutputSpec{
            .id = tid,
            .output_encoding = tensors[binding.tensor].encoding,
            .output_bytes = tensors[binding.tensor].byte_extent,
            .alignment = 1,
            .inputs = std::move(inputs),
            .parameters = options_.transform_parameters});
        requirements.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = std::nullopt,
            .kind = runtime::WeightPlacement::Kind::kTransformed,
            .transform_output = tid,
            .view_offset = 0,
            .view_length = 0});
      } else {
        requirements.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = std::nullopt,
            .kind = runtime::WeightPlacement::Kind::kSourceBytes,
            .transform_output = 0,
            .view_offset = 0,
            .view_length = 0});
        if (!options_.omit_auxiliaries_on_source) {
          for (const auto& aux : binding.auxiliaries) {
            requirements.weights.push_back(runtime::WeightPlacement{
                .binding = i,
                .auxiliary_name = aux.name,
                .kind = runtime::WeightPlacement::Kind::kSourceBytes,
                .transform_output = 0,
                .view_offset = 0,
                .view_length = 0});
          }
        }
      }
    }

    if (options_.state_builder) {
      requirements.state = options_.state_builder(model);
    } else {
      for (const auto& spec : model.state) {
        runtime::StateRequirement req;
        req.state_id = spec.id;
        req.owner_id = spec.alias_of_state.value_or(spec.id);
        req.encoding = Encoding::kF16;
        req.alignment = 1;
        req.fixed_metadata_bytes = 0;
        req.alias_of_state_id = spec.alias_of_state;
        if (const auto* full =
                std::get_if<models::FullHistoryKvState>(&spec.geometry)) {
          const std::uint64_t per_tok =
              2ULL * full->key_value_heads *
              (full->key_dimension + full->value_dimension);
          req.retention = runtime::FullHistoryStateAllocation{
              .bytes_per_block = per_tok * options_.block_tokens,
              .block_tokens = options_.block_tokens};
        } else if (const auto* win = std::get_if<models::SlidingWindowKvState>(
                       &spec.geometry)) {
          const std::uint64_t per_tok =
              2ULL * win->key_value_heads *
              (win->key_dimension + win->value_dimension);
          req.retention = runtime::WindowBoundedStateAllocation{
              .bytes_per_block = per_tok * options_.block_tokens,
              .block_tokens = options_.block_tokens,
              .window_tokens = win->window_tokens,
              .overlap_tokens = 0};
        } else if (const auto* comp =
                       std::get_if<models::CompressedHistoryState>(
                           &spec.geometry)) {
          const std::uint64_t per_block = 2ULL * comp->heads * comp->dimension;
          req.retention = runtime::FullHistoryStateAllocation{
              .bytes_per_block = per_block,
              .block_tokens =
                  std::max<std::uint32_t>(comp->compress_ratio, 1U)};
        } else if (const auto* fixed =
                       std::get_if<models::FixedTensorState>(&spec.geometry)) {
          std::uint64_t elems = 1;
          for (const std::uint64_t d : fixed->shape) {
            elems *= d;
          }
          const Encoding enc =
              fixed->preferred_encoding.value_or(Encoding::kF16);
          req.encoding = enc;
          const std::uint64_t elem_bytes =
              (enc == Encoding::kF32) ? 4ULL
                                      : (enc == Encoding::kI64 ? 8ULL : 2ULL);
          req.retention =
              runtime::FixedSizeStateAllocation{.bytes = elems * elem_bytes};
        }
        requirements.state.push_back(req);
      }
    }

    requirements.retained_logits = options_.retained_logits;
    requirements.host_overhead_bytes = options_.host_overhead_bytes;
    requirements.transient_preparation_bytes = options_.transient_bytes;
    requirements.costs_complete = options_.costs_complete;
    requirements.missing_cost_reason = options_.missing_cost_reason;
    return requirements;
  }

  Result<std::uint64_t> scratch_bytes(
      const models::ResolvedModel& /*model*/,
      const runtime::ShapeEnvelope& /*shape*/) const override {
    return options_.scratch_bytes;
  }

  Result<runtime::ScratchScheduleSpec> scratch_schedule(
      const models::ResolvedModel& model, const runtime::ShapeEnvelope& shape,
      runtime::ExecutionTarget prefill_target) const override {
    if (options_.scratch_schedule_builder) {
      return options_.scratch_schedule_builder(model, shape, prefill_target);
    }
    return runtime::ExecutionImplementation::scratch_schedule(model, shape,
                                                              prefill_target);
  }

  std::optional<runtime::AnePrefillCapability> ane_prefill_capability(
      const models::ResolvedModel& /*model*/,
      const runtime::DeviceCapabilities& /*device*/,
      const runtime::ShapeEnvelope& /*shape*/) const override {
    return options_.ane_capability;
  }

  Result<std::vector<std::string>> prepare_program_assets(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      runtime::ExecutionTarget prefill_target,
      const std::filesystem::path& derived_root,
      const std::stop_token& stop) const override {
    if (options_.program_asset_builder) {
      return options_.program_asset_builder(model, device, shape,
                                            prefill_target, derived_root, stop);
    }
    return std::vector<std::string>{};
  }

  Result<void> transform(const models::ResolvedModel& /*model*/,
                         const runtime::TransformOutputSpec& output,
                         std::span<const runtime::NamedInputView> inputs,
                         std::span<std::byte> destination) const override {
    if (options_.refuse_transforms) {
      return std::unexpected(
          Error{.stage = Stage::kPreparation,
                .code = ErrorCode::kInconsistent,
                .retryability = Retryability::kPermanent,
                .artifact = {},
                .file = {},
                .detail = "unexpected transform invocation on healthy reuse"});
    }
    if (inputs.empty()) {
      return {};
    }
    // Shared multi-view test transform concatenates "primary" and "secondary".
    if (inputs.size() == 2 && inputs[0].name == "primary" &&
        inputs[1].name == "secondary") {
      const std::size_t n0 =
          std::min(inputs[0].bytes.size(), destination.size());
      std::memcpy(destination.data(), inputs[0].bytes.data(), n0);
      const std::size_t n1 =
          std::min(inputs[1].bytes.size(), destination.size() - n0);
      std::memcpy(destination.data() + n0, inputs[1].bytes.data(), n1);
      return {};
    }
    // Primary weight copy followed by deterministic rolling-hash folding of any
    // auxiliary inputs (e.g. scales) and transform parameters so tests can
    // directly observe dependency sensitivity through
    // PreparedModel::weight_bytes.
    const auto primary = inputs[0].bytes;
    const std::size_t n = std::min(primary.size(), destination.size());
    std::memcpy(destination.data(), primary.data(), n);
    if (inputs.size() > 1 || !output.parameters.empty()) {
      std::uint32_t acc = 2166136261U;
      for (std::size_t idx = 1; idx < inputs.size(); ++idx) {
        for (const std::byte b : inputs[idx].bytes) {
          acc = (acc ^ static_cast<std::uint8_t>(b)) * 16777619U;
        }
      }
      for (const char c : output.parameters) {
        acc = (acc ^ static_cast<std::uint8_t>(c)) * 16777619U;
      }
      const std::uint8_t mix = static_cast<std::uint8_t>(
          (acc ^ (acc >> 8U) ^ (acc >> 16U) ^ (acc >> 24U)) & 0xFFU);
      for (std::size_t i = 0; i < n; ++i) {
        destination[i] = static_cast<std::byte>(
            static_cast<std::uint8_t>(destination[i]) ^ mix);
      }
    }
    return {};
  }

 private:
  Options options_;
};

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_TEST_EXECUTION_HPP_
