#include "metallm/runtime/planner.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"

namespace metallm::runtime {

using internal::align_up;
using internal::checked_add;
using internal::checked_mul;

struct LoadPlan::Data {
  models::ArtifactId artifact;
  models::ModelSelection selection;
  WorkloadSettings settings;
  std::string implementation_id;
  std::uint32_t implementation_version = 0;
  std::uint64_t device_registry_id = 0;
  ExecutionRequirements requirements;
  MemoryEstimate estimate;
  std::optional<tokenizer::TokenizerResourceRequirements> tokenizer_resources;
  std::uint32_t max_sequences = 0;
  std::uint64_t max_context_tokens = 0;
};

namespace {

bool is_power_of_two(std::uint64_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

std::optional<std::uint64_t> checked_ceil_div(std::uint64_t numerator,
                                              std::uint64_t denominator) {
  if (denominator == 0) {
    return std::nullopt;
  }
  if (numerator == 0) {
    return 0;
  }
  return (numerator - 1) / denominator + 1;
}

std::optional<std::uint64_t> checked_steady(const MemoryEstimate& estimate) {
  auto steady =
      checked_add(estimate.source_weight_bytes, estimate.derived_weight_bytes);
  steady = steady ? checked_add(*steady, estimate.state_bytes) : std::nullopt;
  steady = steady ? checked_add(*steady, estimate.scratch_bytes) : std::nullopt;
  steady = steady ? checked_add(*steady, estimate.host_overhead_bytes)
                  : std::nullopt;
  return steady;
}

bool retention_matches_spec(const models::StateSpec& spec,
                            const StateRequirement& req) {
  if (std::holds_alternative<models::FullHistoryKvState>(spec.geometry) ||
      std::holds_alternative<models::CompressedHistoryState>(spec.geometry)) {
    const auto* full = std::get_if<FullHistoryStateAllocation>(&req.retention);
    return full != nullptr && full->block_tokens > 0 &&
           full->bytes_per_block > 0;
  }
  if (const auto* win_spec =
          std::get_if<models::SlidingWindowKvState>(&spec.geometry)) {
    const auto* win_req =
        std::get_if<WindowBoundedStateAllocation>(&req.retention);
    return win_req != nullptr && win_req->block_tokens > 0 &&
           win_req->bytes_per_block > 0 &&
           win_req->window_tokens >= win_spec->window_tokens &&
           win_req->window_tokens > 0;
  }
  if (const auto* fixed_spec =
          std::get_if<models::FixedTensorState>(&spec.geometry)) {
    const auto* fixed_req =
        std::get_if<FixedSizeStateAllocation>(&req.retention);
    if (fixed_req == nullptr) {
      return false;
    }
    const bool has_zero_dim =
        std::any_of(fixed_spec->shape.begin(), fixed_spec->shape.end(),
                    [](std::uint64_t dim) { return dim == 0; });
    return has_zero_dim || fixed_req->bytes > 0;
  }
  return false;
}

std::optional<std::uint64_t> compute_state_owner_bytes(
    const StateRequirement& req, std::uint64_t context_tokens) {
  std::optional<std::uint64_t> payload;
  if (const auto* full =
          std::get_if<FullHistoryStateAllocation>(&req.retention)) {
    const auto blocks = checked_ceil_div(context_tokens, full->block_tokens);
    payload =
        blocks ? checked_mul(*blocks, full->bytes_per_block) : std::nullopt;
  } else if (const auto* win =
                 std::get_if<WindowBoundedStateAllocation>(&req.retention)) {
    const auto cap = checked_add(win->window_tokens, win->overlap_tokens);
    if (!cap) {
      return std::nullopt;
    }
    const std::uint64_t effective_tokens = std::min(context_tokens, *cap);
    const auto blocks = checked_ceil_div(effective_tokens, win->block_tokens);
    payload =
        blocks ? checked_mul(*blocks, win->bytes_per_block) : std::nullopt;
  } else if (const auto* fixed =
                 std::get_if<FixedSizeStateAllocation>(&req.retention)) {
    payload = fixed->bytes;
  }
  if (!payload) {
    return std::nullopt;
  }
  const auto aligned = align_up(*payload, req.alignment);
  if (!aligned) {
    return std::nullopt;
  }
  return checked_add(*aligned, req.fixed_metadata_bytes);
}

bool validate_tensor_view(const models::TensorBinding& binding,
                          const TensorDescriptor& desc) {
  if (!binding.view.has_value()) {
    return true;
  }
  if (const auto* slice =
          std::get_if<models::ContiguousSliceView>(&*binding.view)) {
    if (slice->offsets.size() != desc.dims.size() ||
        slice->extents.size() != desc.dims.size()) {
      return false;
    }
    if (!binding.logical_shape.empty() &&
        binding.logical_shape != slice->extents) {
      return false;
    }
    for (std::size_t i = 0; i < desc.dims.size(); ++i) {
      if (slice->extents[i] == 0 ||
          !internal::range_within(slice->offsets[i], slice->extents[i],
                                  desc.dims[i])) {
        return false;
      }
    }
    return true;
  }
  if (const auto* interleaved =
          std::get_if<models::InterleavedBlockView>(&*binding.view)) {
    if (interleaved->axis >= desc.dims.size() ||
        interleaved->block_count == 0 || interleaved->block_extent == 0 ||
        interleaved->block_stride == 0) {
      return false;
    }
    const auto block_end =
        checked_add(interleaved->initial_offset, interleaved->block_extent);
    if (!block_end || *block_end > interleaved->block_stride) {
      return false;
    }
    const auto last_offset =
        checked_mul(interleaved->block_count - 1, interleaved->block_stride);
    const auto max_end =
        last_offset ? checked_add(*last_offset, *block_end) : std::nullopt;
    if (!max_end || *max_end > desc.dims[interleaved->axis]) {
      return false;
    }
    const auto logical_axis =
        checked_mul(interleaved->block_count, interleaved->block_extent);
    if (!logical_axis) {
      return false;
    }
    if (!binding.logical_shape.empty()) {
      if (binding.logical_shape.size() != desc.dims.size()) {
        return false;
      }
      for (std::size_t d = 0; d < desc.dims.size(); ++d) {
        const std::uint64_t expected =
            (d == interleaved->axis) ? *logical_axis : desc.dims[d];
        if (binding.logical_shape[d] != expected) {
          return false;
        }
      }
    }
    return true;
  }
  return false;
}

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

struct ValidatedEstimate {
  MemoryEstimate estimate;
  std::uint32_t max_sequences = 0;
};

Result<ValidatedEstimate> validate_and_estimate(
    const models::ResolvedModel& model, const DeviceCapabilities& device,
    const ExecutionImplementation& implementation,
    const WorkloadSettings& settings, const ExecutionRequirements& requirements,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources) {
  const auto fail = [](ErrorCode code, ErrorDetail message) {
    return internal::fail(Stage::kPlanning, code, std::move(message));
  };
  const models::TensorSet* tensors =
      (model.artifact.tensors ? &*model.artifact.tensors : nullptr);
  if (tensors == nullptr) {
    return fail(ErrorCode::kUnsupported, "artifact has no tensor set");
  }

  // Validate model bindings, TensorView bounds, and auxiliary descriptors.
  for (std::size_t b = 0; b < model.bindings.size(); ++b) {
    const models::TensorBinding& binding = model.bindings[b];
    if (binding.tensor >= tensors->tensors.size()) {
      return fail(ErrorCode::kInvalidArgument,
                  "binding refers to an unknown tensor");
    }
    if (!validate_tensor_view(binding, tensors->tensors[binding.tensor])) {
      return fail(ErrorCode::kInconsistent,
                  "binding " + std::to_string(b) +
                      " has a tensor view outside tensor dimensions");
    }
    std::set<std::string_view> aux_names;
    for (const models::AuxiliaryTensorRef& aux : binding.auxiliaries) {
      if (aux.name.empty() || !aux_names.insert(aux.name).second) {
        return fail(ErrorCode::kInconsistent,
                    "binding " + std::to_string(b) +
                        " has duplicate or empty auxiliary tensor name");
      }
      if (aux.tensor >= tensors->tensors.size()) {
        return fail(ErrorCode::kInconsistent,
                    "binding " + std::to_string(b) +
                        " auxiliary refers to an unknown tensor");
      }
    }
  }

  // Validate declared TransformOutputSpecs.
  std::map<std::uint32_t, const TransformOutputSpec*> transforms_by_id;
  for (const TransformOutputSpec& spec : requirements.transforms) {
    if (!transforms_by_id.emplace(spec.id, &spec).second) {
      return fail(ErrorCode::kInvalidArgument,
                  "duplicate transform output id " + std::to_string(spec.id));
    }
    if (!is_power_of_two(spec.alignment)) {
      return fail(ErrorCode::kInvalidArgument,
                  "transform output alignment must be a power of two");
    }
    if (spec.output_bytes == 0) {
      return fail(ErrorCode::kInvalidArgument,
                  "transform output byte size must be positive");
    }
    if (spec.output_bytes > device.max_buffer_length) {
      return fail(ErrorCode::kResourceExhausted,
                  "a transformed weight exceeds the device buffer limit");
    }
    if (spec.inputs.empty()) {
      return fail(ErrorCode::kInvalidArgument,
                  "transform output has no declared inputs");
    }
    std::set<std::string_view> input_names;
    for (const TransformInput& in : spec.inputs) {
      if (in.name.empty() || !input_names.insert(in.name).second) {
        return fail(ErrorCode::kInvalidArgument,
                    "transform input names must be non-empty and unique");
      }
      if (in.tensor >= tensors->tensors.size()) {
        return fail(ErrorCode::kInvalidArgument,
                    "transform input refers to an unknown tensor");
      }
      const TensorDescriptor& desc = tensors->tensors[in.tensor];
      const std::uint64_t effective_len =
          (in.byte_length == 0 && in.byte_offset == 0) ? desc.byte_extent
                                                       : in.byte_length;
      if (!internal::range_within(in.byte_offset, effective_len,
                                  desc.byte_extent)) {
        return fail(ErrorCode::kInvalidArgument,
                    "transform input byte range exceeds tensor extent");
      }
    }
  }

  // Validate weight placements: every model binding must be covered exactly
  // once as a primary placement, every auxiliary on a binding must either be
  // explicitly placed or consumed as a TransformInput of that binding's
  // transform, and physical source extents / shared transform outputs are
  // counted once.
  std::optional<std::uint64_t> source = 0;
  std::optional<std::uint64_t> derived = 0;
  std::set<std::pair<std::uint32_t, std::optional<std::string>>>
      covered_placements;
  std::set<std::uint32_t> covered_primary_bindings;
  std::set<std::pair<std::uint32_t, std::string>> placed_auxiliaries;
  std::map<std::uint32_t, const TransformOutputSpec*>
      primary_transform_by_binding;
  std::set<std::tuple<std::uint32_t, std::uint64_t, std::uint64_t>>
      counted_source_ranges;
  std::set<std::uint32_t> counted_transforms;

  for (const WeightPlacement& placement : requirements.weights) {
    if (placement.binding >= model.bindings.size()) {
      return fail(ErrorCode::kInvalidArgument,
                  "placement refers to an unknown binding");
    }
    if (!covered_placements.emplace(placement.binding, placement.auxiliary_name)
             .second) {
      return fail(ErrorCode::kInvalidArgument,
                  "duplicate placement for binding " +
                      std::to_string(placement.binding));
    }
    const models::TensorBinding& binding = model.bindings[placement.binding];
    std::uint32_t target_tensor = binding.tensor;
    if (placement.auxiliary_name.has_value()) {
      const auto aux_it =
          std::find_if(binding.auxiliaries.begin(), binding.auxiliaries.end(),
                       [&](const models::AuxiliaryTensorRef& aux) {
                         return aux.name == *placement.auxiliary_name;
                       });
      if (aux_it == binding.auxiliaries.end()) {
        return fail(ErrorCode::kInvalidArgument,
                    "placement refers to unknown auxiliary '" +
                        *placement.auxiliary_name + "' on binding " +
                        std::to_string(placement.binding));
      }
      target_tensor = aux_it->tensor;
      placed_auxiliaries.emplace(placement.binding, *placement.auxiliary_name);
    } else {
      covered_primary_bindings.insert(placement.binding);
    }

    if (placement.kind == WeightPlacement::Kind::kSourceBytes) {
      const TensorDescriptor& tensor = tensors->tensors[target_tensor];
      if (tensor.storage >= tensors->storages.size()) {
        return fail(ErrorCode::kInvalidArgument,
                    "tensor refers to an unknown storage");
      }
      const StorageRange& storage = tensors->storages[tensor.storage];
      const auto abs_offset = checked_add(storage.offset, tensor.byte_offset);
      if (!abs_offset) {
        return fail(ErrorCode::kLimitExceeded,
                    "source weight offset overflows");
      }
      if (counted_source_ranges
              .emplace(storage.file_index, *abs_offset, tensor.byte_extent)
              .second) {
        source = source ? checked_add(*source, tensor.byte_extent) : source;
      }
    } else {
      const auto it = transforms_by_id.find(placement.transform_output);
      if (it == transforms_by_id.end()) {
        return fail(ErrorCode::kInvalidArgument,
                    "placement refers to unknown transform output " +
                        std::to_string(placement.transform_output));
      }
      const TransformOutputSpec& spec = *it->second;
      const std::uint64_t view_len =
          (placement.view_length == 0 && placement.view_offset == 0)
              ? spec.output_bytes
              : placement.view_length;
      if (view_len == 0 ||
          !internal::range_within(placement.view_offset, view_len,
                                  spec.output_bytes)) {
        return fail(ErrorCode::kInvalidArgument,
                    "transformed weight view lies outside transform output");
      }
      if (!placement.auxiliary_name.has_value()) {
        primary_transform_by_binding[placement.binding] = &spec;
      }
      if (counted_transforms.insert(spec.id).second) {
        const auto aligned = align_up(spec.output_bytes, spec.alignment);
        derived =
            derived && aligned ? checked_add(*derived, *aligned) : std::nullopt;
      }
    }
  }
  if (covered_primary_bindings.size() != model.bindings.size()) {
    return fail(ErrorCode::kInvalidArgument,
                "weight placements do not cover every resolved model binding");
  }
  if (counted_transforms.size() != transforms_by_id.size()) {
    return fail(ErrorCode::kInvalidArgument,
                "unreferenced transform output in execution requirements");
  }
  for (std::uint32_t b = 0; b < model.bindings.size(); ++b) {
    const models::TensorBinding& binding = model.bindings[b];
    for (const models::AuxiliaryTensorRef& aux : binding.auxiliaries) {
      if (placed_auxiliaries.contains({b, aux.name})) {
        continue;
      }
      bool consumed_by_transform = false;
      if (const auto tx_it = primary_transform_by_binding.find(b);
          tx_it != primary_transform_by_binding.end()) {
        consumed_by_transform = std::any_of(
            tx_it->second->inputs.begin(), tx_it->second->inputs.end(),
            [&](const TransformInput& in) { return in.tensor == aux.tensor; });
      }
      if (!consumed_by_transform) {
        return fail(ErrorCode::kInvalidArgument,
                    "auxiliary tensor '" + aux.name + "' on binding " +
                        std::to_string(b) +
                        " is neither placed nor consumed by a transform");
      }
    }
  }

  // Validate state requirements against model.state.
  std::map<std::uint32_t, const models::StateSpec*> specs_by_id;
  for (const models::StateSpec& spec : model.state) {
    if (!specs_by_id.emplace(spec.id, &spec).second) {
      return fail(
          ErrorCode::kInconsistent,
          "model contains duplicate state id " + std::to_string(spec.id));
    }
  }
  std::map<std::uint32_t, const StateRequirement*> reqs_by_id;
  for (const StateRequirement& req : requirements.state) {
    if (!specs_by_id.contains(req.state_id)) {
      return fail(ErrorCode::kInvalidArgument,
                  "state requirement refers to unknown state id " +
                      std::to_string(req.state_id));
    }
    if (!reqs_by_id.emplace(req.state_id, &req).second) {
      return fail(ErrorCode::kInvalidArgument,
                  "duplicate state requirement for state id " +
                      std::to_string(req.state_id));
    }
    if (!is_power_of_two(req.alignment)) {
      return fail(ErrorCode::kInvalidArgument,
                  "state requirement alignment must be a power of two");
    }
    if (!retention_matches_spec(*specs_by_id.at(req.state_id), req)) {
      return fail(ErrorCode::kInvalidArgument,
                  "state requirement retention does not match model state " +
                      std::to_string(req.state_id));
    }
  }
  if (reqs_by_id.size() != specs_by_id.size()) {
    return fail(ErrorCode::kInvalidArgument,
                "state requirements do not cover every model state");
  }

  // Validate owner uniqueness for non-aliases and semantic + physical target
  // validity for aliases, then sum distinct physical owners once per sequence.
  std::set<std::uint32_t> primary_owners;
  for (const StateRequirement& req : requirements.state) {
    if (!req.alias_of_state_id) {
      if (!primary_owners.insert(req.owner_id).second) {
        return fail(ErrorCode::kInvalidArgument,
                    "distinct non-alias states cannot share physical owner " +
                        std::to_string(req.owner_id));
      }
    }
  }
  std::optional<std::uint64_t> per_sequence = 0;
  for (const StateRequirement& req : requirements.state) {
    if (req.alias_of_state_id) {
      const models::StateSpec& spec = *specs_by_id.at(req.state_id);
      if (!spec.alias_of_state.has_value() ||
          *spec.alias_of_state != *req.alias_of_state_id) {
        return fail(ErrorCode::kInvalidArgument,
                    "state requirement aliases state " +
                        std::to_string(req.state_id) +
                        " without a matching semantic alias in the model");
      }
      const auto it = reqs_by_id.find(*req.alias_of_state_id);
      const auto spec_it = specs_by_id.find(*req.alias_of_state_id);
      if (it == reqs_by_id.end() || spec_it == specs_by_id.end() ||
          *req.alias_of_state_id == req.state_id) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias refers to an invalid state id");
      }
      const StateRequirement& target = *it->second;
      const models::StateSpec& target_spec = *spec_it->second;
      if (target.alias_of_state_id.has_value() ||
          target_spec.alias_of_state.has_value()) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias must refer to a primary state owner");
      }
      if (spec.role != target_spec.role ||
          spec.geometry != target_spec.geometry ||
          spec.reset != target_spec.reset ||
          spec.reset_token_id != target_spec.reset_token_id) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias is semantically incompatible with its target");
      }
      if (req.owner_id != target.owner_id || req.encoding != target.encoding ||
          req.alignment != target.alignment ||
          req.fixed_metadata_bytes != target.fixed_metadata_bytes ||
          req.retention != target.retention) {
        return fail(ErrorCode::kInvalidArgument,
                    "state alias is incompatible with its target owner");
      }
      continue;  // Counted once on the primary owner.
    }
    const auto owner_bytes =
        compute_state_owner_bytes(req, settings.max_context_tokens);
    per_sequence = per_sequence && owner_bytes
                       ? checked_add(*per_sequence, *owner_bytes)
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

  std::optional<std::uint64_t> host_overhead = requirements.host_overhead_bytes;
  if (tokenizer_resources) {
    const auto shared = checked_add(tokenizer_resources->resident_mapped_bytes,
                                    tokenizer_resources->runtime_binding_bytes);
    const auto encode_scratch =
        checked_mul(tokenizer_resources->scratch_bytes_per_encode, sequences);
    const auto decode_streams =
        checked_mul(tokenizer_resources->decoder_bytes_per_stream, sequences);
    const auto per_seq_history =
        checked_mul(settings.max_context_tokens, sizeof(std::uint32_t));
    const auto history_bytes = per_seq_history
                                   ? checked_mul(*per_seq_history, sequences)
                                   : std::nullopt;
    auto tok_total = shared && encode_scratch
                         ? checked_add(*shared, *encode_scratch)
                         : std::nullopt;
    tok_total = tok_total && decode_streams
                    ? checked_add(*tok_total, *decode_streams)
                    : std::nullopt;
    tok_total = tok_total && history_bytes
                    ? checked_add(*tok_total, *history_bytes)
                    : std::nullopt;
    host_overhead = host_overhead && tok_total
                        ? checked_add(*host_overhead, *tok_total)
                        : std::nullopt;
  }
  if (!host_overhead) {
    return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
  }

  MemoryEstimate estimate;
  estimate.source_weight_bytes = *source;
  estimate.derived_weight_bytes = *derived;
  estimate.state_bytes = state.value_or(0);
  estimate.scratch_bytes = *scratch;
  estimate.host_overhead_bytes = *host_overhead;
  estimate.preparation_peak_bytes = requirements.transient_preparation_bytes;

  const auto steady = state ? checked_steady(estimate) : std::nullopt;
  const auto peak = steady
                        ? checked_add(*steady, estimate.preparation_peak_bytes)
                        : std::nullopt;
  if (!peak) {
    return fail(ErrorCode::kLimitExceeded, "byte accounting overflows");
  }

  return ValidatedEstimate{
      .estimate = estimate,
      .max_sequences = static_cast<std::uint32_t>(sequences)};
}

struct Candidate {
  std::shared_ptr<const LoadPlan::Data> data;
  std::optional<MemoryEstimate> estimate;
  std::vector<AssessmentReason> reasons;
};

Candidate evaluate(
    const ExecutionImplementation& implementation,
    const models::ResolvedModel& model, const DeviceCapabilities& device,
    const WorkloadSettings& settings, const ReservationLedger& ledger,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources) {
  Candidate candidate;
  const std::string label = std::string(implementation.id()) + " v" +
                            std::to_string(implementation.version());
  const auto fail = [&](ErrorCode code, const ErrorDetail& message) {
    candidate.reasons.push_back({code, label + ": " + message});
    return std::move(candidate);
  };
  auto requirements = implementation.requirements(model, device);
  if (!requirements) {
    return fail(requirements.error().code, requirements.error().detail);
  }
  auto validated =
      validate_and_estimate(model, device, implementation, settings,
                            *requirements, tokenizer_resources);
  if (!validated) {
    return fail(validated.error().code, validated.error().detail);
  }
  const MemoryEstimate& estimate = validated->estimate;
  const std::uint64_t peak = estimate.peak_bytes();
  candidate.estimate = estimate;

  if (peak > device.recommended_max_working_set) {
    return fail(ErrorCode::kResourceExhausted,
                "peak " + std::to_string(peak) +
                    " bytes exceeds the device's recommended working set " +
                    std::to_string(device.recommended_max_working_set));
  }
  const std::uint64_t unreserved = ledger.capacity() - ledger.reserved();
  if (peak > unreserved) {
    return fail(ErrorCode::kResourceExhausted,
                "peak " + std::to_string(peak) + " bytes exceeds the " +
                    std::to_string(unreserved) +
                    " bytes not currently reserved");
  }
  candidate.data = std::make_shared<const LoadPlan::Data>(
      LoadPlan::Data{.artifact = model.artifact.manifest.id,
                     .selection = model.selection,
                     .settings = settings,
                     .implementation_id = std::string(implementation.id()),
                     .implementation_version = implementation.version(),
                     .device_registry_id = device.registry_id,
                     .requirements = std::move(*requirements),
                     .estimate = estimate,
                     .tokenizer_resources = tokenizer_resources,
                     .max_sequences = validated->max_sequences,
                     .max_context_tokens = settings.max_context_tokens});
  return candidate;
}

}  // namespace

// --- MemoryEstimate --------------------------------------------------------

// Estimates are built with checked arithmetic (see assess), so these sums
// cannot overflow for an estimate the planner produced.
std::uint64_t MemoryEstimate::steady_bytes() const {
  return source_weight_bytes + derived_weight_bytes + state_bytes +
         scratch_bytes + host_overhead_bytes;
}

std::uint64_t MemoryEstimate::peak_bytes() const {
  return steady_bytes() + preparation_peak_bytes;
}

// --- LoadPlan --------------------------------------------------------------

LoadPlan::LoadPlan(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

const models::ArtifactId& LoadPlan::artifact() const { return data_->artifact; }
const models::ModelSelection& LoadPlan::selection() const {
  return data_->selection;
}
const WorkloadSettings& LoadPlan::settings() const { return data_->settings; }
std::string_view LoadPlan::implementation_id() const {
  return data_->implementation_id;
}
std::uint32_t LoadPlan::implementation_version() const {
  return data_->implementation_version;
}
std::uint64_t LoadPlan::device_registry_id() const {
  return data_->device_registry_id;
}
const ExecutionRequirements& LoadPlan::requirements() const {
  return data_->requirements;
}
const MemoryEstimate& LoadPlan::estimate() const { return data_->estimate; }
const std::optional<tokenizer::TokenizerResourceRequirements>&
LoadPlan::tokenizer_resources() const {
  return data_->tokenizer_resources;
}
std::uint32_t LoadPlan::max_sequences() const { return data_->max_sequences; }
std::uint64_t LoadPlan::max_context_tokens() const {
  return data_->max_context_tokens;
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
      plan_(std::move(charge.plan)),
      phase_(Phase::kPreparing) {}

Reservation::Reservation(Reservation&& other) noexcept
    : ledger_(std::move(other.ledger_)),
      steady_bytes_(std::exchange(other.steady_bytes_, 0)),
      held_bytes_(std::exchange(other.held_bytes_, 0)),
      plan_(std::move(other.plan_)),
      phase_(std::exchange(other.phase_, Phase::kEmpty)) {}

Reservation& Reservation::operator=(Reservation&& other) noexcept {
  if (this != &other) {
    const Reservation released(std::move(*this));
    ledger_ = std::move(other.ledger_);
    steady_bytes_ = std::exchange(other.steady_bytes_, 0);
    held_bytes_ = std::exchange(other.held_bytes_, 0);
    plan_ = std::move(other.plan_);
    phase_ = std::exchange(other.phase_, Phase::kEmpty);
  }
  return *this;
}

bool Reservation::matches_plan(const LoadPlan& plan) const {
  return phase_ != Phase::kEmpty && plan_ != nullptr && plan_ == plan.data_;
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
  const auto steady = checked_steady(plan.estimate());
  const auto peak =
      steady ? checked_add(*steady, plan.estimate().preparation_peak_bytes)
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
                     Reservation::Charge{
                         .steady = *steady, .peak = *peak, .plan = plan.data_});
}

// --- assess ----------------------------------------------------------------

Assessment assess(const models::ResolvedModel& model,
                  const DeviceCapabilities& device,
                  const ExecutionRegistry& registry,
                  const WorkloadSettings& settings,
                  const ReservationLedger& ledger,
                  std::optional<tokenizer::TokenizerResourceRequirements>
                      tokenizer_resources) {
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
  std::vector<AssessmentReason> reasons;
  std::optional<MemoryEstimate> estimate;
  for (const auto& implementation : registry.implementations()) {
    Candidate candidate = evaluate(*implementation, model, device, settings,
                                   ledger, tokenizer_resources);
    if (candidate.data != nullptr) {
      return Assessment{.status = Assessment::Status::kEligible,
                        .reasons = {},
                        .estimate = candidate.estimate,
                        .plan = LoadPlan(std::move(candidate.data))};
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
