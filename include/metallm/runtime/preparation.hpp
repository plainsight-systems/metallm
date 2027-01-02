#ifndef METALLM_RUNTIME_PREPARATION_HPP_
#define METALLM_RUNTIME_PREPARATION_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/planner.hpp"

namespace metallm::inference {
class InferenceEngine;
}  // namespace metallm::inference

namespace metallm::runtime {

namespace preparation_internal {
struct PreparedModelAccess;
}  // namespace preparation_internal

// Where one bound weight (or one of its resident auxiliaries) lives after
// preparation. `buffer` indexes the prepared model's device buffers; the range
// is within that buffer.
struct PreparedWeight {
  std::uint32_t binding;  // Index into ResolvedModel::bindings.
  // Absent for primary weight; matches AuxiliaryTensorRef::name for
  // auxiliaries.
  std::optional<std::string> auxiliary_name;
  WeightPlacement::Kind kind;
  std::uint32_t buffer;
  std::uint64_t offset;
  std::uint64_t length;
};

// One preallocated scratch or handoff arena bound during model preparation.
struct PreparedScratchArena {
  std::uint32_t arena_id = 0;
  ExecutionTarget target = ExecutionTarget::kMetal;
  bool whole_buffer = false;
  bool cpu_visible = false;
  bool metal_resident = true;
  std::uint32_t buffer = 0;  // Device buffer index when `metal_resident`.
  std::uint64_t size_bytes = 0;
};

// One persistent state owner realized inside the prepared model's Metal state
// pool buffers, driven directly from `LoadPlan::state_owner_ranges()`.
struct PreparedStateOwnerRange {
  std::uint32_t owner_id = 0;
  std::uint32_t primary_state_id = 0;
  std::vector<std::uint32_t> alias_state_ids;
  std::uint32_t physical_group_id = 0;
  CacheStorageAccess storage_access = CacheStorageAccess::kPrivateGpu;
  std::uint32_t buffer = 0;  // Device buffer index in this PreparedModel.
  std::uint64_t offset = 0;  // Aligned byte offset within `buffer`.
  std::uint64_t per_sequence_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t alignment = 1;
  Encoding encoding = Encoding::kF16;
  std::uint32_t block_tokens = 0;
  std::uint32_t token_to_row_divisor = 1;
  std::uint64_t block_stride_bytes = 0;
  std::uint32_t block_count = 0;
  std::uint32_t first_plane_index = 0;
  std::uint32_t plane_count = 0;
};

// One realized physical cache plane bound at load to a real Metal buffer and
// GPU address. For `access == kSharedCpuGpu`, the underlying Metal buffer is
// allocated with `MTL::ResourceStorageModeShared` so interior views can be
// bound directly by Core ML without copying.
struct PreparedCachePlane {
  std::uint32_t plane_index = 0;
  std::uint32_t owner_index = 0;
  std::uint32_t owner_id = 0;
  std::uint32_t primary_state_id = 0;
  std::uint32_t physical_group_id = 0;
  CachePlaneKind kind = CachePlaneKind::kKey;
  CachePlaneOrder order = CachePlaneOrder::kPageTokenHeadChannel;
  CacheStorageAccess access = CacheStorageAccess::kPrivateGpu;
  Encoding encoding = Encoding::kF16;
  std::uint32_t buffer = 0;       // Live device buffer index in PreparedModel.
  std::uint64_t base_offset = 0;  // Aligned byte offset within `buffer`.
  std::uint64_t gpu_address = 0;  // Live MTL::Buffer::gpuAddress() + offset.
  std::uint64_t total_bytes = 0;
  std::uint64_t alignment = 1;
  std::uint32_t logical_page_tokens = kDefaultCachePageTokens;
  std::uint32_t token_to_row_divisor = 1;
  std::uint32_t rows_per_page = kDefaultCachePageTokens;
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint64_t row_stride_bytes = 0;
  std::uint64_t page_or_slot_stride_bytes = 0;
  std::uint32_t page_or_slot_count = 0;
  std::uint64_t window_tokens = 0;
  bool cpu_visible = false;
  bool direct_ane_compatible = false;
};

// Preallocated shared Metal buffer slice for one cache transfer staging slot
// (either bound into a planned `ScratchBufferRole::kStaging` scratch arena or
// into the dedicated budgeted `cache_transfer_bytes` shared buffer).
struct PreparedCacheStagingSlice {
  std::uint32_t buffer = 0;  // Live Metal buffer index in PreparedModel.
  std::uint64_t offset = 0;
  std::uint64_t size_bytes = 0;
};

// Preallocated shared Metal buffer slices for one cache transfer command slot's
// parameter buffer, plane descriptor table, and device page table.
struct PreparedCacheCommandMetadataSlice {
  std::uint32_t buffer = 0;  // Live Metal buffer index in PreparedModel.
  std::uint64_t params_offset = 0;
  std::uint64_t params_bytes = 0;
  std::uint64_t plane_descs_offset = 0;
  std::uint64_t plane_descs_bytes = 0;
  std::uint64_t page_table_offset = 0;
  std::uint64_t page_table_bytes = 0;
};

struct PreparedCacheTransferResources {
  CacheTransferResourceSpec spec;
  std::vector<PreparedCacheStagingSlice> staging_slices;
  std::vector<PreparedCacheCommandMetadataSlice> command_metadata_slices;
};

// Persistent Metal device buffer range holding independent retained next-token
// logits rows across turns (disjoint from reusable projection scratch arenas
// and retained through the PreparedModel's final ActiveUse).
struct PreparedRetainedLogitsPool {
  std::uint32_t buffer = 0;  // Real Metal device buffer index in PreparedModel.
  std::uint64_t offset = 0;  // Aligned byte offset within `buffer`.
  std::uint32_t slot_count = 0;
  std::uint64_t vocab_size = 0;
  std::uint64_t row_stride_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t alignment = 256;
  Encoding encoding = Encoding::kF16;
};

// A model ready for admission. Owns, for its whole lifetime: the artifact
// lease, every file mapping backing a no-copy buffer, derived assets, device
// buffers (weights, state pool, and preallocated scratch arenas) and the
// steady reservation.
// Consumers submitting asynchronous GPU or ANE work acquire an `ActiveUse`
// token, which keeps the `PreparedModel` (and thus its buffers, mappings,
// artifact lease and steady reservation) alive until the last async use
// completes, and allows unload/cancellation paths to wait via
// `drain_active_uses()` before recycling storage.
class PreparedModel : public std::enable_shared_from_this<PreparedModel> {
 public:
  // Move-only RAII token representing one in-flight asynchronous use of this
  // prepared model. Destroying the last ActiveUse notifies waiters in
  // `drain_active_uses()` and releases the retaining reference.
  class ActiveUse {
   public:
    ActiveUse() = default;
    ActiveUse(ActiveUse&& other) noexcept;
    ActiveUse& operator=(ActiveUse&& other) noexcept;
    ActiveUse(const ActiveUse&) = delete;
    ActiveUse& operator=(const ActiveUse&) = delete;
    ~ActiveUse();

    explicit operator bool() const noexcept { return model_ != nullptr; }
    void release() noexcept;

   private:
    friend class PreparedModel;
    explicit ActiveUse(std::shared_ptr<const PreparedModel> model) noexcept;
    std::shared_ptr<const PreparedModel> model_;
  };

  const models::ResolvedModel& model() const;
  const LoadPlan& plan() const;
  std::string_view execution_plan_id() const;
  const std::vector<PreparedWeight>& weights() const;
  const std::vector<PreparedScratchArena>& scratch_arenas() const;
  const std::vector<PreparedStateOwnerRange>& state_owner_ranges() const;
  const std::vector<PreparedCachePlane>& cache_planes() const;
  const CachePoolGeometry& cache_geometry() const;
  const PreparedCacheTransferResources& cache_transfer_resources() const;
  const PreparedRetainedLogitsPool& retained_logits_pool() const;
  const std::vector<std::shared_ptr<const PreparedProgramAsset>>&
  bound_programs() const;
  std::uint32_t state_pool_buffer_count() const;
  std::uint64_t state_pool_bytes() const;
  std::uint32_t buffer_count() const;
  // Read-only view of the prepared bytes for a weight owned by this model.
  // Empty when `weight` does not lie within a shared buffer of this model.
  std::span<const std::byte> weight_bytes(const PreparedWeight& weight) const;

  // Acquires an asynchronous-use token retaining this prepared model until the
  // token is released or destroyed.
  ActiveUse acquire_active_use() const;
  std::uint64_t active_use_count() const noexcept;
  // Blocks until all outstanding ActiveUse tokens have been released.
  void drain_active_uses() const noexcept;

  struct State;
  explicit PreparedModel(std::unique_ptr<State> state);
  ~PreparedModel();
  PreparedModel(const PreparedModel&) = delete;
  PreparedModel& operator=(const PreparedModel&) = delete;

 private:
  friend class metallm::inference::InferenceEngine;
  friend struct preparation_internal::PreparedModelAccess;
  bool try_bind_engine() const noexcept;
  void unbind_engine() const noexcept;
  bool is_engine_bound() const noexcept;
  bool try_acquire_direct_runner_use() const noexcept;
  void acquire_additional_direct_runner_use() const noexcept;
  void release_direct_runner_use() const noexcept;
  bool try_charge_overlapping_host_bytes(std::uint64_t bytes) const noexcept;
  void release_overlapping_host_bytes(std::uint64_t bytes) const noexcept;
  void on_active_use_released() const noexcept;

  std::unique_ptr<State> state_;
};

// Maps or materializes weights per the immutable assessed `plan`, binds
// precomputed derived transform assets directly into device buffers without a
// full-size temporary host heap copy (falling back to running transforms only
// when absent), binds every referenced `plan.program_assets()` via
// `implementation.bind_program_asset()`, allocates the planned state pool
// realizing `plan.state_owner_ranges()` and scratch arenas once, and validates
// live device limits. `plan` must match `model` (artifact and selection),
// `implementation` and the live Metal device, and `reservation` must be an
// active Phase::kPreparing reservation issued for `plan`; completed, moved-from
// or mismatched reservations and plans are kInvalidArgument. Source weights
// bind the exact page-aligned mapped spans stored in
// `plan.mapped_source_weights()`. On success, once temporary preparation work
// finishes, `prepare()` transitions the reservation to Phase::kSteady so
// transient preparation bytes are released on both unified and Metal budgets
// while steady capacity is retained by the PreparedModel. Failure or
// cancellation unwinds every partial resource before releasing the entire
// reservation.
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
