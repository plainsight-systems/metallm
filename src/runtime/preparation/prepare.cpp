#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "metallm/runtime/preparation.hpp"
#include "models/store/store_internal.hpp"
#include "runtime/preparation/prepared_internal.hpp"

namespace metallm::runtime {

using internal::fail;

namespace {

constexpr Stage kStage = Stage::kPreparation;

std::unexpected<Error> cancelled() {
  return fail(kStage, ErrorCode::kCancelled, "preparation was cancelled");
}

// One source-byte weight (or resident auxiliary) located in its file.
struct SourceRange {
  std::uint32_t binding;
  std::optional<std::string> auxiliary_name;
  std::uint64_t start;  // Absolute file offset.
  std::uint64_t length;
};

struct TensorSlice {
  std::uint32_t tensor = 0;
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
};

struct TensorLocation {
  std::uint32_t file_index = 0;
  std::uint64_t start = 0;
  std::uint64_t length = 0;
};

Result<TensorLocation> locate_tensor(const models::ResolvedModel& model,
                                     const TensorSlice& slice) {
  if (!model.artifact.tensors) {
    return fail(kStage, ErrorCode::kInvalidArgument, "model has no tensor set");
  }
  const models::TensorSet& set = *model.artifact.tensors;
  if (slice.tensor >= set.tensors.size()) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "tensor index out of range");
  }
  const TensorDescriptor& tensor = set.tensors[slice.tensor];
  if (tensor.storage >= set.storages.size()) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "tensor refers to an unknown storage", tensor.name);
  }
  const StorageRange& storage = set.storages[tensor.storage];
  if (storage.form != StorageRange::Form::kRaw) {
    return fail(kStage, ErrorCode::kUnsupported,
                "weight storage needs materialization and cannot be mapped "
                "without a copy",
                tensor.name);
  }
  const std::uint64_t effective_length =
      (slice.length == 0 && slice.offset == 0) ? tensor.byte_extent
                                               : slice.length;
  if (!internal::range_within(slice.offset, effective_length,
                              tensor.byte_extent)) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "input byte range lies outside tensor extent", tensor.name);
  }
  const auto base = internal::checked_add(storage.offset, tensor.byte_offset);
  const auto start =
      base ? internal::checked_add(*base, slice.offset) : std::nullopt;
  if (!start) {
    return fail(kStage, ErrorCode::kIntegrity, "tensor offset overflows",
                tensor.name);
  }
  return TensorLocation{.file_index = storage.file_index,
                        .start = *start,
                        .length = effective_length};
}

// Cache key for one TransformOutputSpec: covers all input file content digests,
// exact byte ranges and tensor descriptors, selection, output encoding, size,
// alignment, transform parameters, implementation and device identity.
std::string derived_key(const models::ResolvedModel& model,
                        const models::TensorSet& set, const LoadPlan& plan,
                        const TransformOutputSpec& output,
                        const std::vector<TensorLocation>& input_locations) {
  using internal::JsonValue;

  std::vector<JsonValue> extra_components;
  extra_components.reserve(plan.selection().extra_components.size());
  for (const models::ComponentKind comp : plan.selection().extra_components) {
    extra_components.push_back(
        JsonValue::make_unsigned(static_cast<std::uint64_t>(comp)));
  }

  std::vector<JsonValue> inputs_json;
  inputs_json.reserve(output.inputs.size());
  for (std::size_t i = 0; i < output.inputs.size(); ++i) {
    const TransformInput& in = output.inputs[i];
    const TensorLocation& loc = input_locations[i];
    const auto& file = model.artifact.manifest.files[loc.file_index];
    const TensorDescriptor& desc = set.tensors[in.tensor];
    std::vector<JsonValue> dims_json;
    dims_json.reserve(desc.dims.size());
    for (const std::uint64_t d : desc.dims) {
      dims_json.push_back(JsonValue::make_unsigned(d));
    }
    inputs_json.push_back(JsonValue::make_object({
        {"name", JsonValue::make_string(in.name)},
        {"source_sha256",
         JsonValue::make_string(internal::to_hex(file.content_digest))},
        {"offset", JsonValue::make_unsigned(loc.start)},
        {"length", JsonValue::make_unsigned(loc.length)},
        {"encoding",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(desc.encoding))},
        {"order",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(desc.order))},
        {"byte_order",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(desc.byte_order))},
        {"dims", JsonValue::make_array(std::move(dims_json))},
    }));
  }

  const std::string text = internal::write_json(JsonValue::make_object({
      {"metallm_derived", JsonValue::make_unsigned(2)},
      {"entry_point", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                          plan.selection().entry_point))},
      {"extra_components", JsonValue::make_array(std::move(extra_components))},
      {"implementation",
       JsonValue::make_string(std::string(plan.implementation_id()))},
      {"version", JsonValue::make_unsigned(plan.implementation_version())},
      {"device", JsonValue::make_unsigned(plan.device_registry_id())},
      {"output_encoding", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                              output.output_encoding))},
      {"output_bytes", JsonValue::make_unsigned(output.output_bytes)},
      {"alignment", JsonValue::make_unsigned(output.alignment)},
      {"parameters", JsonValue::make_string(output.parameters)},
      {"inputs", JsonValue::make_array(std::move(inputs_json))},
  }));
  return internal::to_hex(internal::sha256(internal::as_bytes(text)));
}

Result<void> validate(const models::ResolvedModel& model, const LoadPlan& plan,
                      const Reservation& reservation,
                      const ExecutionImplementation& implementation,
                      const MTL::Device& device) {
  const auto invalid = [](std::string detail) {
    return fail(kStage, ErrorCode::kInvalidArgument, std::move(detail));
  };
  if (!(plan.artifact() == model.artifact.manifest.id)) {
    return invalid("plan was made for a different artifact");
  }
  if (!(plan.selection() == model.selection)) {
    return invalid("plan was made for a different model selection");
  }
  if (plan.implementation_id() != implementation.id() ||
      plan.implementation_version() != implementation.version()) {
    return invalid("plan was made for a different execution implementation");
  }
  if (plan.device_registry_id() != device.registryID()) {
    return invalid("plan was made for a different device");
  }
  if (reservation.phase() != Reservation::Phase::kPreparing) {
    return invalid("reservation is not active for preparation");
  }
  if (!reservation.matches_plan(plan)) {
    return invalid("reservation was not issued for this plan");
  }
  const MemoryEstimate& estimate = plan.estimate();
  if (reservation.steady_bytes() != estimate.steady_bytes() ||
      reservation.held_bytes() != estimate.peak_bytes()) {
    return invalid("reservation does not cover this plan");
  }
  if (estimate.peak_bytes() > device.recommendedMaxWorkingSetSize()) {
    return invalid("plan peak bytes exceed the device working set limit");
  }
  if (!model.artifact.tensors) {
    return invalid("model has no tensor set");
  }
  for (const TransformOutputSpec& spec : plan.requirements().transforms) {
    if (spec.output_bytes > device.maxBufferLength()) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "transformed weight exceeds device buffer length limit");
    }
  }
  for (const WeightPlacement& placement : plan.requirements().weights) {
    if (placement.binding >= model.bindings.size()) {
      return invalid("model bindings do not match the assessed plan");
    }
  }
  return {};
}

// Wraps page-aligned spans of mapped files in no-copy shared buffers. Each
// buffer covers whole pages and at most `max_length` bytes; every weight lies
// inside exactly one buffer.
Result<void> map_source_weights(PreparedModel::State& state,
                                MTL::Device& device, std::uint64_t page_size,
                                const std::stop_token& stop) {
  const models::ResolvedModel& model = state.model;
  std::map<std::uint32_t, std::vector<SourceRange>> by_file;
  for (const auto& placement : state.plan.requirements().weights) {
    if (placement.kind != WeightPlacement::Kind::kSourceBytes) {
      continue;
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
        return fail(kStage, ErrorCode::kInvalidArgument,
                    "placement refers to unknown auxiliary tensor");
      }
      target_tensor = aux_it->tensor;
    }
    auto loc = locate_tensor(model, TensorSlice{.tensor = target_tensor});
    if (!loc) {
      return std::unexpected(loc.error());
    }
    by_file[loc->file_index].push_back(
        SourceRange{.binding = placement.binding,
                    .auxiliary_name = placement.auxiliary_name,
                    .start = loc->start,
                    .length = loc->length});
  }
  const std::uint64_t max_length =
      device.maxBufferLength() / page_size * page_size;
  for (auto& [file_index, ranges] : by_file) {
    if (stop.stop_requested()) {
      return cancelled();
    }
    auto mapping = state.lease.map_file(file_index);
    if (!mapping) {
      return std::unexpected(internal::restage(mapping.error(), kStage));
    }
    // Own the mapping before any no-copy buffer references it, so an error
    // on a later range never unmaps memory a live buffer still wraps.
    state.mappings.push_back(std::move(*mapping));
    const std::span<const std::byte> bytes = state.mappings.back().bytes();
    const std::uint64_t mapped_end =
        internal::align_up(bytes.size(), page_size).value_or(0);
    std::sort(ranges.begin(), ranges.end(),
              [](const SourceRange& a, const SourceRange& b) {
                return a.start < b.start;
              });
    std::size_t next = 0;
    while (next < ranges.size()) {
      const std::uint64_t begin = ranges[next].start / page_size * page_size;
      std::uint64_t end = begin;
      std::size_t last = next;
      for (; last < ranges.size(); ++last) {
        const SourceRange& r = ranges[last];
        if (!internal::range_within(r.start, r.length, bytes.size())) {
          return fail(kStage, ErrorCode::kIntegrity,
                      "weight lies outside its file");
        }
        const std::uint64_t r_end =
            internal::align_up(r.start + r.length, page_size).value_or(0);
        if (r_end - begin > max_length) {
          break;
        }
        end = std::max(end, std::min(r_end, mapped_end));
      }
      if (last == next) {
        return fail(kStage, ErrorCode::kResourceExhausted,
                    "a weight exceeds the device buffer length limit");
      }
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      void* base = const_cast<std::byte*>(bytes.data() + begin);
      MTL::Buffer* buffer = device.newBuffer(
          base, end - begin, MTL::ResourceStorageModeShared, nullptr);
      if (buffer == nullptr) {
        return fail(kStage, ErrorCode::kResourceExhausted,
                    "Metal could not wrap mapped weights in a buffer");
      }
      const auto buffer_index =
          static_cast<std::uint32_t>(state.buffers.size());
      state.buffers.push_back(buffer);
      for (std::size_t i = next; i < last; ++i) {
        state.weights.push_back(
            PreparedWeight{.binding = ranges[i].binding,
                           .auxiliary_name = ranges[i].auxiliary_name,
                           .kind = WeightPlacement::Kind::kSourceBytes,
                           .buffer = buffer_index,
                           .offset = ranges[i].start - begin,
                           .length = ranges[i].length});
      }
      next = last;
    }
  }
  return {};
}

// Publishes one derived weight: assemble in staging, then rename into place.
// Losing the rename to a concurrent preparation of the same key is not an
// error; any other failure is reported.
Result<void> publish_derived(const models::ModelStore::State& store_state,
                             const std::string& key,
                             std::span<const std::byte> bytes) {
  auto assembly = models::store_internal::create_staging_directory(
      store_state, "derived-", kStage);
  if (!assembly) {
    return std::unexpected(assembly.error());
  }
  auto written = internal::write_file_atomic(assembly->path() / "weight.bin",
                                             internal::as_chars(bytes), kStage);
  if (!written) {
    return std::unexpected(written.error());
  }
  ::chmod(assembly->path().c_str(), 0755);
  if (::rename(assembly->path().c_str(), (store_state.derived / key).c_str()) !=
      0) {
    const int code = errno;
    if (code != EEXIST && code != ENOTEMPTY) {
      return fail(
          kStage, ErrorCode::kIo,
          "cannot publish derived weight " + key + ": " + std::strerror(code));
    }
    return {};
  }
  assembly->release();
  return internal::sync_directory(store_state.derived, kStage);
}

// Produces each unique TransformOutputSpec in one shared buffer, reusing a
// matching derived asset when present, otherwise running the multi-input
// transform and publishing the result atomically. Attaches all referencing
// WeightPlacement views to that buffer.
Result<void> transform_weights(PreparedModel::State& state,
                               const ExecutionImplementation& implementation,
                               MTL::Device& device,
                               const models::ModelStore& store,
                               const std::stop_token& stop) {
  const models::ResolvedModel& model = state.model;
  if (!model.artifact.tensors) {
    return fail(kStage, ErrorCode::kInvalidArgument, "model has no tensor set");
  }
  const models::TensorSet& tensor_set = *model.artifact.tensors;
  const auto& store_state = *store.state();

  std::map<std::uint32_t, std::vector<const WeightPlacement*>> placements_by_id;
  for (const auto& placement : state.plan.requirements().weights) {
    if (placement.kind == WeightPlacement::Kind::kTransformed) {
      placements_by_id[placement.transform_output].push_back(&placement);
    }
  }

  for (const TransformOutputSpec& output :
       state.plan.requirements().transforms) {
    const auto it = placements_by_id.find(output.id);
    if (it == placements_by_id.end() || it->second.empty()) {
      continue;
    }
    if (stop.stop_requested()) {
      return cancelled();
    }
    if (output.output_bytes > device.maxBufferLength()) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "transformed weight exceeds device buffer length limit");
    }

    std::vector<TensorLocation> locations;
    locations.reserve(output.inputs.size());
    for (const TransformInput& in : output.inputs) {
      auto loc = locate_tensor(model, TensorSlice{.tensor = in.tensor,
                                                  .offset = in.byte_offset,
                                                  .length = in.byte_length});
      if (!loc) {
        return std::unexpected(loc.error());
      }
      locations.push_back(*loc);
    }

    MTL::Buffer* buffer =
        device.newBuffer(std::max<std::uint64_t>(output.output_bytes, 1),
                         MTL::ResourceStorageModeShared);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not allocate a transformed weight buffer");
    }
    const auto buffer_index = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);
    const std::span<std::byte> destination(
        static_cast<std::byte*>(buffer->contents()), output.output_bytes);

    const std::string key =
        derived_key(model, tensor_set, state.plan, output, locations);
    const auto cached = store_state.derived / key / "weight.bin";
    auto existing = internal::read_file(cached, output.output_bytes, kStage);
    if (!existing && existing.error().code != ErrorCode::kNotFound) {
      return std::unexpected(existing.error());
    }
    if (existing && existing->size() != output.output_bytes) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "derived weight " + key + " has the wrong length");
    }
    if (existing) {
      std::copy(existing->begin(), existing->end(),
                reinterpret_cast<char*>(destination.data()));
    } else {
      // Map each distinct input file once for this transform invocation.
      std::map<std::uint32_t, models::FileMapping> temp_mappings;
      std::vector<NamedInputView> input_views;
      input_views.reserve(output.inputs.size());
      for (std::size_t i = 0; i < output.inputs.size(); ++i) {
        const TensorLocation& loc = locations[i];
        auto map_it = temp_mappings.find(loc.file_index);
        if (map_it == temp_mappings.end()) {
          auto mapping = state.lease.map_file(loc.file_index);
          if (!mapping) {
            return std::unexpected(internal::restage(mapping.error(), kStage));
          }
          map_it =
              temp_mappings.emplace(loc.file_index, std::move(*mapping)).first;
        }
        const std::span<const std::byte> file_bytes = map_it->second.bytes();
        if (!internal::range_within(loc.start, loc.length, file_bytes.size())) {
          return fail(kStage, ErrorCode::kIntegrity,
                      "transform input lies outside its file");
        }
        input_views.push_back(
            NamedInputView{.name = output.inputs[i].name,
                           .tensor = output.inputs[i].tensor,
                           .bytes = file_bytes.subspan(loc.start, loc.length)});
      }
      auto transformed =
          implementation.transform(model, output, input_views, destination);
      if (!transformed) {
        return std::unexpected(internal::restage(transformed.error(), kStage));
      }
      if (auto published = publish_derived(store_state, key, destination);
          !published) {
        return std::unexpected(published.error());
      }
    }

    for (const WeightPlacement* placement : it->second) {
      const std::uint64_t view_len =
          (placement->view_length == 0 && placement->view_offset == 0)
              ? output.output_bytes
              : placement->view_length;
      state.weights.push_back(
          PreparedWeight{.binding = placement->binding,
                         .auxiliary_name = placement->auxiliary_name,
                         .kind = WeightPlacement::Kind::kTransformed,
                         .buffer = buffer_index,
                         .offset = placement->view_offset,
                         .length = view_len});
    }
  }
  return {};
}

}  // namespace

// --- PreparedModel ---------------------------------------------------------

PreparedModel::PreparedModel(std::unique_ptr<State> state)
    : state_(std::move(state)) {}
PreparedModel::~PreparedModel() = default;
const models::ResolvedModel& PreparedModel::model() const {
  return state_->model;
}
const LoadPlan& PreparedModel::plan() const { return state_->plan; }
const std::vector<PreparedWeight>& PreparedModel::weights() const {
  return state_->weights;
}
std::uint32_t PreparedModel::buffer_count() const {
  return static_cast<std::uint32_t>(state_->buffers.size());
}
std::span<const std::byte> PreparedModel::weight_bytes(
    const PreparedWeight& weight) const {
  if (weight.buffer >= state_->buffers.size()) {
    return {};
  }
  MTL::Buffer* buffer = state_->buffers[weight.buffer];
  if (buffer == nullptr || buffer->contents() == nullptr ||
      !internal::range_within(weight.offset, weight.length, buffer->length())) {
    return {};
  }
  return {static_cast<const std::byte*>(buffer->contents()) + weight.offset,
          weight.length};
}

// --- prepare ---------------------------------------------------------------

Result<std::shared_ptr<const PreparedModel>> prepare(
    const models::ResolvedModel& model, const LoadPlan& plan,
    Reservation reservation, const ExecutionImplementation& implementation,
    const models::ModelStore& store, const std::stop_token& stop) {
  MTL::Device* device = MTL::CreateSystemDefaultDevice();
  if (device == nullptr) {
    return fail(kStage, ErrorCode::kNotFound, "no Metal device is available");
  }
  const std::unique_ptr<MTL::Device, void (*)(MTL::Device*)> device_owner(
      device, [](MTL::Device* d) { d->release(); });
  if (auto ok = validate(model, plan, reservation, implementation, *device);
      !ok) {
    return std::unexpected(ok.error());
  }
  const auto page = ::sysconf(_SC_PAGESIZE);
  if (page <= 0) {
    return fail(kStage, ErrorCode::kIo, "cannot determine the VM page size");
  }
  auto lease = store.open_artifact(model.artifact.manifest.id);
  if (!lease) {
    return std::unexpected(internal::restage(lease.error(), kStage));
  }
  auto state = std::make_unique<PreparedModel::State>(
      model, plan, std::move(reservation), std::move(*lease));
  if (auto ok = map_source_weights(*state, *device,
                                   static_cast<std::uint64_t>(page), stop);
      !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = transform_weights(*state, implementation, *device, store, stop);
      !ok) {
    return std::unexpected(ok.error());
  }
  std::sort(state->weights.begin(), state->weights.end(),
            [](const PreparedWeight& a, const PreparedWeight& b) {
              return std::tie(a.binding, a.auxiliary_name) <
                     std::tie(b.binding, b.auxiliary_name);
            });
  // All temporary preparation work and resources have finished; release
  // transient preparation capacity while retaining steady capacity.
  state->reservation.complete_preparation();
  return std::make_shared<const PreparedModel>(std::move(state));
}

}  // namespace metallm::runtime
