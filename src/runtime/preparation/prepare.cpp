#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "metallm/runtime/preparation.hpp"
#include "models/store/store_internal.hpp"
#include "runtime/planning/planning_internal.hpp"
#include "runtime/preparation/prepared_internal.hpp"

namespace metallm::runtime {

using internal::fail;

namespace {

constexpr Stage kStage = Stage::kPreparation;

std::unexpected<Error> cancelled() {
  return fail(kStage, ErrorCode::kCancelled, "preparation was cancelled");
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
      reservation.held_bytes() != estimate.peak_bytes() ||
      reservation.metal_steady_bytes() != estimate.metal_steady_bytes ||
      reservation.metal_held_bytes() != estimate.metal_peak_bytes) {
    return invalid("reservation does not cover this plan");
  }
  if (estimate.metal_peak_bytes > device.recommendedMaxWorkingSetSize()) {
    return invalid("plan Metal peak bytes exceed the device working set limit");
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

// Binds source weights directly from the precomputed page-aligned spans in
// `plan.mapped_source_weights()`, guaranteeing exact agreement between
// assessed `source_weight_bytes` and live Metal no-copy buffers.
Result<void> map_source_weights(PreparedModel::State& state,
                                MTL::Device& device, std::uint64_t page_size,
                                const std::stop_token& stop) {
  const MappedWeightPlan& mapped_plan = state.plan.mapped_source_weights();
  if (mapped_plan.spans.empty()) {
    return {};
  }

  std::map<std::uint32_t, std::size_t> mapping_index_by_file;
  for (const MappedWeightSpan& span : mapped_plan.spans) {
    if (stop.stop_requested()) {
      return cancelled();
    }
    if (span.map_offset % page_size != 0 || span.map_length % page_size != 0) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "planned mapped weight span is not aligned to host VM page "
                  "size");
    }
    if (span.map_length > device.maxBufferLength()) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "planned mapped weight span exceeds device buffer length "
                  "limit");
    }

    auto map_it = mapping_index_by_file.find(span.file_index);
    if (map_it == mapping_index_by_file.end()) {
      auto mapping = state.lease.map_file(span.file_index);
      if (!mapping) {
        return std::unexpected(internal::restage(mapping.error(), kStage));
      }
      // Own the mapping before any no-copy buffer references it.
      const std::size_t idx = state.mappings.size();
      state.mappings.push_back(std::move(*mapping));
      map_it = mapping_index_by_file.emplace(span.file_index, idx).first;
    }

    const std::span<const std::byte> bytes =
        state.mappings[map_it->second].bytes();
    const auto mapped_end = internal::align_up(bytes.size(), page_size);
    if (!mapped_end || !internal::range_within(span.map_offset, span.map_length,
                                               *mapped_end)) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "planned mapped weight span lies outside its mapped file");
    }
    if (span.map_length == 0) {
      continue;
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    void* base = const_cast<std::byte*>(bytes.data() + span.map_offset);
    METALLM_DIAG_DEVICE_ALLOC(span.map_length);
    MTL::Buffer* buffer = device.newBuffer(
        base, span.map_length, MTL::ResourceStorageModeShared, nullptr);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not wrap mapped weights in a buffer");
    }
    const auto buffer_index = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);

    for (const MappedWeightView& view : span.views) {
      if (!internal::range_within(view.offset_in_span, view.byte_length,
                                  span.map_length) ||
          !internal::range_within(span.map_offset + view.offset_in_span,
                                  view.byte_length, bytes.size())) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "planned weight view lies outside its file or span");
      }
      state.weights.push_back(PreparedWeight{
          .binding = view.binding,
          .auxiliary_name = view.auxiliary_name,
          .kind = WeightPlacement::Kind::kSourceBytes,
          .buffer = buffer_index,
          .offset = view.offset_in_span,
          .length = view.byte_length,
      });
    }
  }
  return {};
}

// Streams a cached derived weight file directly into `destination` (e.g.
// `MTL::Buffer::contents()`) with zero intermediate host heap allocation.
// Returns kNotFound if the file does not exist, kIntegrity if the length does
// not match `destination.size()`.
Result<void> read_file_exact_into(const std::filesystem::path& path,
                                  std::span<std::byte> destination,
                                  const std::string& key) {
  struct UniqueFd {
    explicit UniqueFd(int f) noexcept : fd(f) {}
    int fd = -1;
    ~UniqueFd() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
  };

  const UniqueFd handle{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
  if (handle.fd < 0) {
    const int err = errno;
    if (err == ENOENT || err == ENOTDIR) {
      return fail(kStage, ErrorCode::kNotFound,
                  "derived weight " + key + " is not cached", path.string());
    }
    return fail(kStage, ErrorCode::kIo,
                "cannot open derived weight " + key + ": " + std::strerror(err),
                path.string());
  }
  struct stat st{};
  if (::fstat(handle.fd, &st) != 0) {
    const int err = errno;
    return fail(kStage, ErrorCode::kIo,
                "cannot stat derived weight " + key + ": " + std::strerror(err),
                path.string());
  }
  if (!S_ISREG(st.st_mode) || st.st_size < 0 ||
      static_cast<std::uint64_t>(st.st_size) != destination.size()) {
    return fail(kStage, ErrorCode::kIntegrity,
                "derived weight " + key + " has the wrong length",
                path.string());
  }

  std::size_t done = 0;
  while (done < destination.size()) {
    const ssize_t n =
        ::read(handle.fd, destination.data() + done, destination.size() - done);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return fail(
          kStage, ErrorCode::kIo,
          "error reading derived weight " + key + ": " + std::strerror(errno),
          path.string());
    }
    if (n == 0) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "derived weight " + key + " ended unexpectedly before EOF",
                  path.string());
    }
    done += static_cast<std::size_t>(n);
  }
  return {};
}

// Publishes one derived weight: assemble in staging, then rename into place.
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

// Binds each unique TransformOutputSpec into one shared Metal buffer, reusing
// precomputed derived assets published during configuration (zero `transform()`
// calls on matching configured loads). Falls back to computing and publishing
// only when the derived asset is absent (e.g. ad-hoc assess + prepare).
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

  std::map<std::uint32_t, std::string> planned_keys_by_id;
  for (const TransformAssetBinding& binding : state.plan.transform_assets()) {
    planned_keys_by_id[binding.transform_id] = binding.derived_key;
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

    std::string key;
    if (const auto key_it = planned_keys_by_id.find(output.id);
        key_it != planned_keys_by_id.end() && !key_it->second.empty()) {
      key = key_it->second;
    } else {
      std::vector<planning_internal::TensorLocation> locations;
      locations.reserve(output.inputs.size());
      for (const TransformInput& in : output.inputs) {
        auto loc = planning_internal::locate_tensor_slice(
            model,
            planning_internal::TensorSliceRef{.tensor = in.tensor,
                                              .byte_offset = in.byte_offset,
                                              .byte_length = in.byte_length},
            kStage);
        if (!loc) {
          return std::unexpected(loc.error());
        }
        locations.push_back(*loc);
      }
      key = planning_internal::compute_transform_derived_key(
          model, tensor_set, state.plan.selection(),
          state.plan.implementation_id(), state.plan.implementation_version(),
          state.plan.device_registry_id(), output, locations);
    }

    const std::uint64_t alloc_bytes =
        std::max<std::uint64_t>(output.output_bytes, 1);
    METALLM_DIAG_DEVICE_ALLOC(alloc_bytes);
    MTL::Buffer* buffer =
        device.newBuffer(alloc_bytes, MTL::ResourceStorageModeShared);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not allocate a transformed weight buffer");
    }
    const auto buffer_index = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);
    const std::span<std::byte> destination(
        static_cast<std::byte*>(buffer->contents()), output.output_bytes);

    const auto cached = store_state.derived / key / "weight.bin";
    auto direct_read = read_file_exact_into(cached, destination, key);
    if (!direct_read && direct_read.error().code != ErrorCode::kNotFound) {
      return std::unexpected(direct_read.error());
    }
    if (!direct_read) {
      std::map<std::uint32_t, models::FileMapping> temp_mappings;
      std::vector<NamedInputView> input_views;
      input_views.reserve(output.inputs.size());
      for (const TransformInput& in : output.inputs) {
        auto loc = planning_internal::locate_tensor_slice(
            model,
            planning_internal::TensorSliceRef{.tensor = in.tensor,
                                              .byte_offset = in.byte_offset,
                                              .byte_length = in.byte_length},
            kStage);
        if (!loc) {
          return std::unexpected(loc.error());
        }
        auto map_it = temp_mappings.find(loc->file_index);
        if (map_it == temp_mappings.end()) {
          auto mapping = state.lease.map_file(loc->file_index);
          if (!mapping) {
            return std::unexpected(internal::restage(mapping.error(), kStage));
          }
          map_it =
              temp_mappings.emplace(loc->file_index, std::move(*mapping)).first;
        }
        const std::span<const std::byte> file_bytes = map_it->second.bytes();
        if (!internal::range_within(loc->start, loc->length,
                                    file_bytes.size())) {
          return fail(kStage, ErrorCode::kIntegrity,
                      "transform input lies outside its file");
        }
        input_views.push_back(NamedInputView{
            .name = in.name,
            .tensor = in.tensor,
            .bytes = file_bytes.subspan(loc->start, loc->length),
        });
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
      state.weights.push_back(PreparedWeight{
          .binding = placement->binding,
          .auxiliary_name = placement->auxiliary_name,
          .kind = WeightPlacement::Kind::kTransformed,
          .buffer = buffer_index,
          .offset = placement->view_offset,
          .length = view_len,
      });
    }
  }
  return {};
}

// Allocates the planned persistent sequence state pool once on load directly
// from `plan.state_owner_ranges()`, mapping every physical owner (and its
// semantic aliases) to an actual Metal buffer and offset.
Result<void> allocate_state_pool(PreparedModel::State& state,
                                 MTL::Device& device,
                                 const std::stop_token& stop) {
  const std::vector<StateOwnerRange>& planned_ranges =
      state.plan.state_owner_ranges();
  const RetainedLogitsPoolSpec& logits_spec = state.plan.retained_logits_pool();
  const std::uint64_t max_buf = device.maxBufferLength();

  auto allocate_retained_logits = [&]() -> Result<void> {
    if (logits_spec.total_bytes == 0 || logits_spec.slot_count == 0) {
      return {};
    }
    if (stop.stop_requested()) {
      return cancelled();
    }
    if (max_buf == 0 || logits_spec.total_bytes > max_buf) {
      return fail(
          kStage, ErrorCode::kResourceExhausted,
          "planned retained-logits pool exceeds device maxBufferLength");
    }
    METALLM_DIAG_DEVICE_ALLOC(logits_spec.total_bytes);
    MTL::Buffer* buffer = device.newBuffer(logits_spec.total_bytes,
                                           MTL::ResourceStorageModePrivate);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not allocate persistent retained-logits pool");
    }
    const auto dev_idx = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);
    ++state.state_pool_buffer_count;
    state.state_pool_bytes += logits_spec.total_bytes;
    state.retained_logits_pool = PreparedRetainedLogitsPool{
        .buffer = dev_idx,
        .offset = logits_spec.offset,
        .slot_count = logits_spec.slot_count,
        .vocab_size = logits_spec.vocab_size,
        .row_stride_bytes = logits_spec.row_stride_bytes,
        .total_bytes = logits_spec.total_bytes,
        .alignment = logits_spec.alignment,
        .encoding = logits_spec.encoding,
    };
    return {};
  };

  if (planned_ranges.empty()) {
    const std::uint64_t remaining =
        state.plan.estimate().state_bytes > logits_spec.total_bytes
            ? (state.plan.estimate().state_bytes - logits_spec.total_bytes)
            : 0ULL;
    if (remaining > 0) {
      if (max_buf == 0) {
        return fail(kStage, ErrorCode::kResourceExhausted,
                    "Metal device maxBufferLength is zero");
      }
      std::uint64_t left = remaining;
      while (left > 0) {
        if (stop.stop_requested()) {
          return cancelled();
        }
        const std::uint64_t chunk = std::min(left, max_buf);
        METALLM_DIAG_DEVICE_ALLOC(chunk);
        MTL::Buffer* buffer =
            device.newBuffer(chunk, MTL::ResourceStorageModePrivate);
        if (buffer == nullptr) {
          return fail(kStage, ErrorCode::kResourceExhausted,
                      "Metal could not allocate persistent state pool buffer");
        }
        state.buffers.push_back(buffer);
        ++state.state_pool_buffer_count;
        state.state_pool_bytes += chunk;
        left -= chunk;
      }
    }
    return allocate_retained_logits();
  }

  // Determine the exact required byte size and storage access mode of each
  // state pool buffer from the persisted CachePoolGeometry planes (or
  // StateOwnerRanges when planes are absent).
  struct PoolBufSpec {
    std::uint64_t size = 0;
    CacheStorageAccess access = CacheStorageAccess::kPrivateGpu;
    bool has_access = false;
  };
  std::map<std::uint32_t, PoolBufSpec> buffer_specs;
  const CachePoolGeometry& cache_geom = state.plan.cache_geometry();
  for (const StateOwnerRange& range : planned_ranges) {
    if (range.total_bytes == 0) {
      continue;
    }
    const auto end = internal::checked_add(range.offset, range.total_bytes);
    if (!end) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "planned state owner range overflows");
    }
    PoolBufSpec& bs = buffer_specs[range.buffer_index];
    bs.size = std::max(bs.size, *end);
    if (!bs.has_access) {
      bs.access = range.storage_access;
      bs.has_access = true;
    } else if (range.storage_access == CacheStorageAccess::kSharedCpuGpu) {
      bs.access = CacheStorageAccess::kSharedCpuGpu;
    }
  }
  for (const CachePlaneSpec& plane : cache_geom.planes) {
    if (plane.total_bytes == 0) {
      continue;
    }
    const auto end =
        internal::checked_add(plane.base_offset, plane.total_bytes);
    if (!end) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "planned cache plane range overflows");
    }
    PoolBufSpec& bs = buffer_specs[plane.buffer_index];
    bs.size = std::max(bs.size, *end);
    if (!bs.has_access) {
      bs.access = plane.access;
      bs.has_access = true;
    } else if (plane.access == CacheStorageAccess::kSharedCpuGpu) {
      bs.access = CacheStorageAccess::kSharedCpuGpu;
    }
  }

  if (max_buf == 0 && !buffer_specs.empty()) {
    return fail(kStage, ErrorCode::kResourceExhausted,
                "Metal device maxBufferLength is zero");
  }

  std::map<std::uint32_t, std::uint32_t> device_buffer_by_pool_index;
  for (const auto& [pool_idx, bs] : buffer_specs) {
    if (stop.stop_requested()) {
      return cancelled();
    }
    if (bs.size > max_buf) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "planned state pool buffer exceeds device maxBufferLength");
    }
    const MTL::ResourceOptions opts =
        (bs.access == CacheStorageAccess::kSharedCpuGpu)
            ? MTL::ResourceStorageModeShared
            : MTL::ResourceStorageModePrivate;
    METALLM_DIAG_DEVICE_ALLOC(bs.size);
    MTL::Buffer* buffer = device.newBuffer(bs.size, opts);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not allocate persistent state pool buffer");
    }
    const auto dev_idx = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);
    device_buffer_by_pool_index[pool_idx] = dev_idx;
    ++state.state_pool_buffer_count;
    state.state_pool_bytes += bs.size;
  }

  state.state_owner_ranges.reserve(planned_ranges.size());
  for (const StateOwnerRange& range : planned_ranges) {
    std::uint32_t dev_buf = 0;
    if (range.total_bytes > 0) {
      dev_buf = device_buffer_by_pool_index.at(range.buffer_index);
    }
    state.state_owner_ranges.push_back(PreparedStateOwnerRange{
        .owner_id = range.owner_id,
        .primary_state_id = range.primary_state_id,
        .alias_state_ids = range.alias_state_ids,
        .physical_group_id = range.physical_group_id,
        .storage_access = range.storage_access,
        .buffer = dev_buf,
        .offset = range.offset,
        .per_sequence_bytes = range.per_sequence_bytes,
        .total_bytes = range.total_bytes,
        .alignment = range.alignment,
        .encoding = range.encoding,
        .block_tokens = range.block_tokens,
        .token_to_row_divisor = range.token_to_row_divisor,
        .block_stride_bytes = range.block_stride_bytes,
        .block_count = range.block_count,
        .first_plane_index = range.first_plane_index,
        .plane_count = range.plane_count,
    });
  }

  state.cache_planes.reserve(cache_geom.planes.size());
  for (const CachePlaneSpec& plane : cache_geom.planes) {
    std::uint32_t dev_buf = 0;
    std::uint64_t gpu_addr = 0;
    bool cpu_vis = false;
    if (plane.total_bytes > 0) {
      dev_buf = device_buffer_by_pool_index.at(plane.buffer_index);
      MTL::Buffer* mbuf = state.buffers[dev_buf];
      gpu_addr = mbuf->gpuAddress() + plane.base_offset;
      cpu_vis = (mbuf->storageMode() == MTL::StorageModeShared &&
                 mbuf->contents() != nullptr);
    }
    state.cache_planes.push_back(PreparedCachePlane{
        .plane_index = plane.plane_index,
        .owner_index = plane.owner_index,
        .owner_id = plane.owner_id,
        .primary_state_id = plane.primary_state_id,
        .physical_group_id = plane.physical_group_id,
        .kind = plane.kind,
        .order = plane.order,
        .access = plane.access,
        .encoding = plane.encoding,
        .buffer = dev_buf,
        .base_offset = plane.base_offset,
        .gpu_address = gpu_addr,
        .total_bytes = plane.total_bytes,
        .alignment = plane.alignment,
        .logical_page_tokens = plane.logical_page_tokens,
        .token_to_row_divisor = plane.token_to_row_divisor,
        .rows_per_page = plane.rows_per_page,
        .heads = plane.heads,
        .head_dim = plane.head_dim,
        .row_stride_bytes = plane.row_stride_bytes,
        .page_or_slot_stride_bytes = plane.page_or_slot_stride_bytes,
        .page_or_slot_count = plane.page_or_slot_count,
        .window_tokens = plane.window_tokens,
        .cpu_visible = cpu_vis,
        .direct_ane_compatible = plane.direct_ane_compatible && cpu_vis,
    });
  }
  return allocate_retained_logits();
}

// Binds every persisted program asset referenced by `plan.program_assets()` via
// `implementation.bind_program_asset()` and retains the handles inside
// `PreparedModel::State`. Failure unwinds preparation and releases both ledger
// budgets.
Result<void> bind_program_assets(PreparedModel::State& state,
                                 const ExecutionImplementation& implementation,
                                 const models::ModelStore& store,
                                 const std::stop_token& stop) {
  const std::vector<std::string>& keys = state.plan.program_assets();
  if (keys.empty()) {
    return {};
  }
  state.bound_programs.reserve(keys.size());
  const std::filesystem::path& derived_root = store.state()->derived;
  for (const std::string& key : keys) {
    if (stop.stop_requested()) {
      return cancelled();
    }
    auto bound =
        implementation.bind_program_asset(state.model, derived_root, key, stop);
    if (!bound) {
      return std::unexpected(internal::restage(bound.error(), kStage));
    }
    if (*bound == nullptr) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "backend returned null handle when binding program asset",
                  key);
    }
    state.bound_programs.push_back(std::move(*bound));
  }
  return {};
}

// Allocates the planned Metal scratch and handoff arenas once on load.
Result<void> allocate_scratch_arenas(PreparedModel::State& state,
                                     MTL::Device& device,
                                     const std::stop_token& stop) {
  const ScratchLayoutPlan& layout = state.plan.scratch_layout();
  state.scratch_arenas.reserve(layout.arenas.size());
  for (const ScratchArenaSpec& arena : layout.arenas) {
    if (stop.stop_requested()) {
      return cancelled();
    }
    if (!arena.metal_resident) {
      state.scratch_arenas.push_back(PreparedScratchArena{
          .arena_id = arena.arena_id,
          .target = arena.target,
          .whole_buffer = arena.whole_buffer,
          .cpu_visible = arena.cpu_visible,
          .metal_resident = false,
          .buffer = 0,
          .size_bytes = arena.size_bytes,
      });
      continue;
    }
    if (arena.size_bytes == 0) {
      continue;
    }
    if (arena.size_bytes > device.maxBufferLength()) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "planned scratch arena exceeds device buffer length limit");
    }
    const MTL::ResourceOptions opts = arena.cpu_visible
                                          ? MTL::ResourceStorageModeShared
                                          : MTL::ResourceStorageModePrivate;
    METALLM_DIAG_DEVICE_ALLOC(arena.size_bytes);
    MTL::Buffer* buffer = device.newBuffer(arena.size_bytes, opts);
    if (buffer == nullptr) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "Metal could not allocate preallocated scratch arena");
    }
    const auto buffer_index = static_cast<std::uint32_t>(state.buffers.size());
    state.buffers.push_back(buffer);
    state.scratch_arenas.push_back(PreparedScratchArena{
        .arena_id = arena.arena_id,
        .target = arena.target,
        .whole_buffer = arena.whole_buffer,
        .cpu_visible = arena.cpu_visible,
        .metal_resident = true,
        .buffer = buffer_index,
        .size_bytes = arena.size_bytes,
    });
  }
  return {};
}

// Allocates the planned shared cache transfer buffer once during preparation
// and binds staging slices either into planned `ScratchBufferRole::kStaging`
// scratch arenas or into the budgeted dedicated transfer buffer.
Result<void> allocate_cache_transfer_resources(PreparedModel::State& state,
                                               MTL::Device& device,
                                               const std::stop_token& stop) {
  if (stop.stop_requested()) {
    return cancelled();
  }
  const CacheTransferResourceSpec& spec =
      state.plan.cache_geometry().transfer_resources;
  state.cache_transfer_resources.spec = spec;
  if (spec.command_slot_count == 0 || spec.dedicated_buffer_bytes == 0) {
    return {};
  }
  const bool plan_uses_ane =
      state.plan.prefill_preview().selected_fresh_target ==
          ExecutionTarget::kAne ||
      state.plan.prefill_preview().selected_resumed_target ==
          ExecutionTarget::kAne;
  if (auto feasible = planning_internal::validate_cache_transfer_feasibility(
          state.plan.cache_geometry(), state.plan.scratch_layout(),
          state.plan.settings(), state.plan.max_sequences(),
          plan_uses_ane ? state.plan.ane_capability() : std::nullopt);
      !feasible) {
    return std::unexpected(internal::restage(feasible.error(), kStage));
  }
  if (spec.dedicated_buffer_bytes > device.maxBufferLength()) {
    return fail(
        kStage, ErrorCode::kResourceExhausted,
        "planned cache transfer buffer exceeds device buffer length limit");
  }
  METALLM_DIAG_DEVICE_ALLOC(spec.dedicated_buffer_bytes);
  MTL::Buffer* xfer_buf = device.newBuffer(spec.dedicated_buffer_bytes,
                                           MTL::ResourceStorageModeShared);
  if (xfer_buf == nullptr || xfer_buf->contents() == nullptr) {
    if (xfer_buf != nullptr) {
      xfer_buf->release();
    }
    return fail(kStage, ErrorCode::kResourceExhausted,
                "Metal could not allocate planned cache transfer buffer");
  }
  const auto xfer_buf_idx = static_cast<std::uint32_t>(state.buffers.size());
  state.buffers.push_back(xfer_buf);

  constexpr std::uint64_t kAlign = 256ULL;
  const auto align_up = [](std::uint64_t v) noexcept -> std::uint64_t {
    return (v + kAlign - 1ULL) & ~(kAlign - 1ULL);
  };
  const std::uint64_t params_b = align_up(
      static_cast<std::uint64_t>(spec.max_dispatches_per_slot) * 64ULL);
  const std::uint64_t descs_b =
      align_up(static_cast<std::uint64_t>(spec.plane_descs_per_slot) * 48ULL);
  const std::uint64_t pt_b = align_up(
      static_cast<std::uint64_t>(spec.page_table_entries_per_slot) * 4ULL);

  std::uint64_t cursor = 0;
  state.cache_transfer_resources.command_metadata_slices.reserve(
      spec.command_slot_count);
  for (std::uint32_t i = 0; i < spec.command_slot_count; ++i) {
    PreparedCacheCommandMetadataSlice slice{};
    slice.buffer = xfer_buf_idx;
    slice.params_offset = cursor;
    slice.params_bytes = params_b;
    cursor += params_b;
    slice.plane_descs_offset = cursor;
    slice.plane_descs_bytes = descs_b;
    cursor += descs_b;
    slice.page_table_offset = cursor;
    slice.page_table_bytes = pt_b;
    cursor += pt_b;
    state.cache_transfer_resources.command_metadata_slices.push_back(slice);
  }

  if (spec.uses_planned_scratch_staging) {
    const ScratchLayoutPlan& scratch = state.plan.scratch_layout();
    for (const ScratchPlacement& pl : scratch.placements) {
      if (pl.role != ScratchBufferRole::kStaging || !pl.cpu_visible ||
          !pl.metal_resident || pl.size_bytes == 0) {
        continue;
      }
      const PreparedScratchArena* matched_arena = nullptr;
      for (const PreparedScratchArena& arena : state.scratch_arenas) {
        if (arena.arena_id == pl.arena_id && arena.metal_resident &&
            arena.cpu_visible) {
          matched_arena = &arena;
          break;
        }
      }
      if (matched_arena == nullptr ||
          !internal::range_within(pl.offset, pl.size_bytes,
                                  matched_arena->size_bytes)) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "planned cache staging slice lacks matching shared scratch "
                    "arena");
      }
      state.cache_transfer_resources.staging_slices.push_back(
          PreparedCacheStagingSlice{.buffer = matched_arena->buffer,
                                    .offset = pl.offset,
                                    .size_bytes = pl.size_bytes});
    }
  } else {
    state.cache_transfer_resources.staging_slices.reserve(
        spec.staging_slot_count);
    for (std::uint32_t s = 0; s < spec.staging_slot_count; ++s) {
      state.cache_transfer_resources.staging_slices.push_back(
          PreparedCacheStagingSlice{.buffer = xfer_buf_idx,
                                    .offset = cursor,
                                    .size_bytes = spec.staging_bytes_per_slot});
      cursor += spec.staging_bytes_per_slot;
    }
  }
  if (cursor > spec.dedicated_buffer_bytes) {
    return fail(kStage, ErrorCode::kIntegrity,
                "planned cache transfer slices exceed dedicated buffer size");
  }
  return {};
}

}  // namespace

// --- PreparedModel::ActiveUse ----------------------------------------------

PreparedModel::ActiveUse::ActiveUse(
    std::shared_ptr<const PreparedModel> model) noexcept
    : model_(std::move(model)) {}

PreparedModel::ActiveUse::ActiveUse(ActiveUse&& other) noexcept
    : model_(std::move(other.model_)) {}

PreparedModel::ActiveUse& PreparedModel::ActiveUse::operator=(
    ActiveUse&& other) noexcept {
  if (this != &other) {
    release();
    model_ = std::move(other.model_);
  }
  return *this;
}

PreparedModel::ActiveUse::~ActiveUse() { release(); }

void PreparedModel::ActiveUse::release() noexcept {
  if (model_ != nullptr) {
    auto model = std::move(model_);
    model->on_active_use_released();
  }
}

// --- PreparedModel ---------------------------------------------------------

PreparedModel::PreparedModel(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

PreparedModel::~PreparedModel() = default;

const models::ResolvedModel& PreparedModel::model() const {
  return state_->model;
}

const LoadPlan& PreparedModel::plan() const { return state_->plan; }

std::string_view PreparedModel::execution_plan_id() const {
  return state_->plan.execution_plan_id();
}

const std::vector<PreparedWeight>& PreparedModel::weights() const {
  return state_->weights;
}

const std::vector<PreparedScratchArena>& PreparedModel::scratch_arenas() const {
  return state_->scratch_arenas;
}

const std::vector<PreparedStateOwnerRange>& PreparedModel::state_owner_ranges()
    const {
  return state_->state_owner_ranges;
}

const std::vector<PreparedCachePlane>& PreparedModel::cache_planes() const {
  return state_->cache_planes;
}

const CachePoolGeometry& PreparedModel::cache_geometry() const {
  return state_->plan.cache_geometry();
}

const PreparedCacheTransferResources& PreparedModel::cache_transfer_resources()
    const {
  return state_->cache_transfer_resources;
}

const PreparedRetainedLogitsPool& PreparedModel::retained_logits_pool() const {
  return state_->retained_logits_pool;
}

const std::vector<std::shared_ptr<const PreparedProgramAsset>>&
PreparedModel::bound_programs() const {
  return state_->bound_programs;
}

std::uint32_t PreparedModel::state_pool_buffer_count() const {
  return state_->state_pool_buffer_count;
}

std::uint64_t PreparedModel::state_pool_bytes() const {
  return state_->state_pool_bytes;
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

PreparedModel::ActiveUse PreparedModel::acquire_active_use() const {
  state_->active_uses.fetch_add(1, std::memory_order_acq_rel);
  return ActiveUse(shared_from_this());
}

std::uint64_t PreparedModel::active_use_count() const noexcept {
  return state_->active_uses.load(std::memory_order_acquire);
}

void PreparedModel::drain_active_uses() const noexcept {
  if (state_->active_uses.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::unique_lock lock(state_->drain_mutex);
  state_->drain_cv.wait(lock, [this]() {
    return state_->active_uses.load(std::memory_order_acquire) == 0;
  });
}

void PreparedModel::on_active_use_released() const noexcept {
  if (state_->active_uses.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    const std::scoped_lock lock(state_->drain_mutex);
    state_->drain_cv.notify_all();
  }
}

bool PreparedModel::try_bind_engine() const noexcept {
  std::uint64_t expected = 0ULL;
  return state_->owner_state.compare_exchange_strong(
      expected, State::kEngineBoundBit, std::memory_order_acq_rel,
      std::memory_order_acquire);
}

void PreparedModel::unbind_engine() const noexcept {
  state_->owner_state.fetch_and(~State::kEngineBoundBit,
                                std::memory_order_release);
}

bool PreparedModel::is_engine_bound() const noexcept {
  return (state_->owner_state.load(std::memory_order_acquire) &
          State::kEngineBoundBit) != 0ULL;
}

bool PreparedModel::try_acquire_direct_runner_use() const noexcept {
  std::uint64_t cur = state_->owner_state.load(std::memory_order_acquire);
  while (true) {
    if ((cur & State::kEngineBoundBit) != 0ULL) {
      return false;
    }
    if ((cur & State::kRunnerUseMask) == State::kRunnerUseMask) {
      return false;
    }
    if (state_->owner_state.compare_exchange_weak(cur, cur + 1ULL,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
      return true;
    }
  }
}

void PreparedModel::acquire_additional_direct_runner_use() const noexcept {
  state_->owner_state.fetch_add(1ULL, std::memory_order_acq_rel);
}

void PreparedModel::release_direct_runner_use() const noexcept {
  state_->owner_state.fetch_sub(1ULL, std::memory_order_acq_rel);
}

bool PreparedModel::try_charge_overlapping_host_bytes(
    std::uint64_t bytes) const noexcept {
  return state_->reservation.try_charge_additional_unified(bytes);
}

void PreparedModel::release_overlapping_host_bytes(
    std::uint64_t bytes) const noexcept {
  state_->reservation.release_additional_unified(bytes);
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
  if (auto ok = allocate_state_pool(*state, *device, stop); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = allocate_scratch_arenas(*state, *device, stop); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = allocate_cache_transfer_resources(*state, *device, stop); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = bind_program_assets(*state, implementation, store, stop); !ok) {
    return std::unexpected(ok.error());
  }
  std::sort(state->weights.begin(), state->weights.end(),
            [](const PreparedWeight& a, const PreparedWeight& b) {
              return std::tie(a.binding, a.auxiliary_name) <
                     std::tie(b.binding, b.auxiliary_name);
            });
  // All temporary preparation work and pool initialization have finished;
  // release transient preparation capacity on both unified and Metal budgets
  // while retaining steady capacity in the PreparedModel.
  state->reservation.complete_preparation();
  return std::make_shared<const PreparedModel>(std::move(state));
}

}  // namespace metallm::runtime
