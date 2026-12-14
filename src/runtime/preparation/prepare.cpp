#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>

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

// One source-byte weight located in its file.
struct SourceRange {
  std::uint32_t binding;
  std::uint64_t start;  // Absolute file offset.
  std::uint64_t length;
};

Result<SourceRange> locate(const models::ResolvedModel& model,
                           std::uint32_t binding, std::uint32_t& file_index) {
  if (!model.artifact.tensors) {
    return fail(kStage, ErrorCode::kInvalidArgument, "model has no tensor set");
  }
  const models::TensorSet& set = *model.artifact.tensors;
  const TensorDescriptor& tensor = set.tensors[model.bindings[binding].tensor];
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
  const auto start = internal::checked_add(storage.offset, tensor.byte_offset);
  if (!start) {
    return fail(kStage, ErrorCode::kIntegrity, "tensor offset overflows",
                tensor.name);
  }
  file_index = storage.file_index;
  return SourceRange{
      .binding = binding, .start = *start, .length = tensor.byte_extent};
}

// Cache key for one transformed weight: the source bytes' content digest and
// range, the implementation and its version, the binding and the device.
std::string derived_key(const models::ResolvedModel& model,
                        const LoadPlan& plan, const WeightPlacement& placement,
                        std::uint32_t file_index, const SourceRange& range) {
  const auto& file = model.artifact.manifest.files[file_index];
  using internal::JsonValue;
  const std::string text = internal::write_json(JsonValue::make_object({
      {"metallm_derived", JsonValue::make_unsigned(1)},
      {"source_sha256",
       JsonValue::make_string(internal::to_hex(file.content_digest))},
      {"offset", JsonValue::make_unsigned(range.start)},
      {"length", JsonValue::make_unsigned(range.length)},
      {"implementation", JsonValue::make_string(plan.implementation_id)},
      {"version", JsonValue::make_unsigned(plan.implementation_version)},
      {"binding", JsonValue::make_unsigned(placement.binding)},
      {"output_bytes", JsonValue::make_unsigned(placement.output_bytes)},
      {"device", JsonValue::make_unsigned(plan.device_registry_id)},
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
  if (!(plan.artifact == model.artifact.manifest.id)) {
    return invalid("plan was made for a different artifact");
  }
  if (plan.implementation_id != implementation.id() ||
      plan.implementation_version != implementation.version()) {
    return invalid("plan was made for a different execution implementation");
  }
  if (plan.device_registry_id != device.registryID()) {
    return invalid("plan was made for a different device");
  }
  if (reservation.phase() != Reservation::Phase::kPreparing) {
    return invalid("reservation is not active for preparation");
  }
  auto steady = internal::checked_add(plan.estimate.source_weight_bytes,
                                      plan.estimate.derived_weight_bytes);
  steady = steady ? internal::checked_add(*steady, plan.estimate.state_bytes)
                  : std::nullopt;
  steady = steady ? internal::checked_add(*steady, plan.estimate.scratch_bytes)
                  : std::nullopt;
  const auto peak = steady ? internal::checked_add(
                                 *steady, plan.estimate.preparation_peak_bytes)
                           : std::nullopt;
  if (!peak || reservation.steady_bytes() != *steady ||
      reservation.held_bytes() != *peak) {
    return invalid("reservation does not cover this plan");
  }
  if (!model.artifact.tensors) {
    return invalid("model has no tensor set");
  }
  for (const auto& placement : plan.requirements.weights) {
    if (placement.binding >= model.bindings.size() ||
        model.bindings[placement.binding].tensor >=
            model.artifact.tensors->tensors.size()) {
      return invalid("plan refers to an unknown binding");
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
  for (const auto& placement : state.plan.requirements.weights) {
    if (placement.kind != WeightPlacement::Kind::kSourceBytes) {
      continue;
    }
    std::uint32_t file_index = 0;
    auto range = locate(model, placement.binding, file_index);
    if (!range) {
      return std::unexpected(range.error());
    }
    by_file[file_index].push_back(*range);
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

// Produces each transformed weight in a shared buffer, from the derived
// cache when a matching asset exists, otherwise by running the transform and
// publishing the result to the cache.
Result<void> transform_weights(PreparedModel::State& state,
                               const ExecutionImplementation& implementation,
                               MTL::Device& device,
                               const models::ModelStore& store,
                               const std::stop_token& stop) {
  const models::ResolvedModel& model = state.model;
  const auto& store_state = *store.state();
  for (const auto& placement : state.plan.requirements.weights) {
    if (placement.kind != WeightPlacement::Kind::kTransformed) {
      continue;
    }
    if (stop.stop_requested()) {
      return cancelled();
    }
    std::uint32_t file_index = 0;
    auto range = locate(model, placement.binding, file_index);
    if (!range) {
      return std::unexpected(range.error());
    }
    MTL::Buffer* buffer =
        device.newBuffer(std::max<std::uint64_t>(placement.output_bytes, 1),
                         MTL::ResourceStorageModeShared);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not allocate a transformed weight buffer");
    }
    const auto buffer_index = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);
    const std::span<std::byte> destination(
        static_cast<std::byte*>(buffer->contents()), placement.output_bytes);

    const std::string key =
        derived_key(model, state.plan, placement, file_index, *range);
    const auto cached = store_state.derived / key / "weight.bin";
    auto existing = internal::read_file(cached, placement.output_bytes, kStage);
    if (!existing && existing.error().code != ErrorCode::kNotFound) {
      return std::unexpected(existing.error());
    }
    if (existing && existing->size() != placement.output_bytes) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "derived weight " + key + " has the wrong length");
    }
    if (existing) {
      std::copy(existing->begin(), existing->end(),
                reinterpret_cast<char*>(destination.data()));
    } else {
      auto mapping = state.lease.map_file(file_index);
      if (!mapping) {
        return std::unexpected(internal::restage(mapping.error(), kStage));
      }
      if (!internal::range_within(range->start, range->length,
                                  mapping->bytes().size())) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "weight lies outside its file");
      }
      auto transformed = implementation.transform(
          model, placement,
          mapping->bytes().subspan(range->start, range->length), destination);
      if (!transformed) {
        return std::unexpected(internal::restage(transformed.error(), kStage));
      }
      if (auto published = publish_derived(store_state, key, destination);
          !published) {
        return std::unexpected(published.error());
      }
    }
    state.weights.push_back(
        PreparedWeight{.binding = placement.binding,
                       .kind = WeightPlacement::Kind::kTransformed,
                       .buffer = buffer_index,
                       .offset = 0,
                       .length = placement.output_bytes});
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
  // Loading starts from the lease-free description: the artifact is leased
  // here, for as long as the prepared model exists, and its weights are
  // mapped from the described ranges without re-parsing. The ID covers every
  // file's content, so the leased manifest is the described one.
  auto lease = store.open_artifact(model.artifact.manifest.id);
  if (!lease) {
    return std::unexpected(internal::restage(lease.error(), kStage));
  }
  // On any failure below, `state` unwinds: buffers, mappings, the lease and
  // the reservation are released.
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
              return a.binding < b.binding;
            });
  // All temporary preparation work and resources have finished; release
  // transient preparation capacity while retaining steady capacity.
  state->reservation.complete_preparation();
  return std::make_shared<const PreparedModel>(std::move(state));
}

}  // namespace metallm::runtime
