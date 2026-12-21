#ifndef METALLM_SRC_METAL_METAL_INTERNAL_HPP_
#define METALLM_SRC_METAL_METAL_INTERNAL_HPP_

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/alloc_diag.hpp"
#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"

namespace metallm::metal {

namespace detail {

// Embedded compiled Metal 4 kernel library generated at build time (empty on
// host-only CI runners without the Xcode Metal shader compiler).
std::span<const std::byte> embedded_metallib_bytes() noexcept;
std::string_view embedded_metallib_sha256();

// RAII owner for retained metal-cpp objects (`new*`, `alloc()->init()`).
struct MtlRelease {
  template <class T>
  void operator()(T* object) const noexcept {
    object->release();
  }
};

template <class T>
using OwnedMtl = std::unique_ptr<T, MtlRelease>;

template <class T>
OwnedMtl<T> own_mtl(T* object) noexcept {
  return OwnedMtl<T>(object);
}

// Counted Metal buffer allocation helper. In diagnostic builds, records the
// device backing request immediately before invoking Metal so short-lived
// allocate-and-free requests are always caught; in Release builds compiles to
// a direct `device.newBuffer(...)` call.
inline OwnedMtl<MTL::Buffer> alloc_mtl_buffer(
    MTL::Device& device, std::uint64_t bytes,
    MTL::ResourceOptions options) noexcept {
  METALLM_DIAG_DEVICE_ALLOC(bytes);
  return own_mtl(device.newBuffer(bytes, options));
}

inline constexpr std::uint32_t kBindingAbiVersion = 2;
inline constexpr std::uint32_t kDispatchProgramFormatVersion = 2;

// Bump when persisted plan costs or admission rules change, even if the
// shader ABI and dispatch program format stay compatible.
inline constexpr std::uint32_t kImplementationVersion = 3;

// Function constant indices shared with `src/metal/kernels/*.metal`.
inline constexpr std::uint32_t kFcHiddenSize = 0;
inline constexpr std::uint32_t kFcThreadsPerGroup = 2;

// Argument-table buffer binding indices shared with
// `src/metal/kernels/*.metal`.
inline constexpr std::uint32_t kBindingParams = 0;
inline constexpr std::uint32_t kBindingTokenIds = 1;
inline constexpr std::uint32_t kBindingEmbedWeight = 2;
inline constexpr std::uint32_t kBindingNormWeight = 3;
inline constexpr std::uint32_t kBindingResidualOut = 4;
inline constexpr std::uint32_t kBindingNormOut = 5;
inline constexpr std::uint32_t kMaxBufferBindings = 8;

// Documented per-object Metal 4 driver/host memory allowances derived from
// planned concurrency, dispatch count, and unique specialized pipeline count.
//  - Each command slot owns one MTL4CommandAllocator (which allocates a 512 KiB
//    internal encoding heap chunk on first command encode plus base allocator
//    and argument-table metadata; internal heap capacity is distinct from
//    physical page residency), MTL4CommandBuffer, MTL4ArgumentTable, and host
//    slot state. Additional dispatches add per-dispatch encoding headroom.
//  - Each unique specialized pipeline owns compiled GPU shader binary storage
//    (128 KiB Metal allowance) and host archive/descriptor state.
//  - Executor creation primes every slot's command allocator with an
//    uncommitted encode+reset matching the program's dispatch count and checks
//    that actual command-heap capacity fits within the planned slot budget.
inline constexpr std::uint64_t kPerCommandSlotMetalBytes = 576ULL << 10U;
inline constexpr std::uint64_t kPerDispatchCommandHeapBytes = 16ULL << 10U;
inline constexpr std::uint64_t kPerCommandSlotHostBytes = 8ULL << 10U;
inline constexpr std::uint64_t kPerPipelineMetalBytes = 128ULL << 10U;
inline constexpr std::uint64_t kPerPipelineHostBytes = 16ULL << 10U;
inline constexpr std::uint64_t kPerPipelineCompileTransientBytes = 1ULL << 20U;
inline constexpr std::uint64_t kExecutorBaseHostBytes = 32ULL << 10U;
inline constexpr std::uint64_t kExecutorBaseMetalBytes = 256ULL << 10U;

inline std::uint64_t planned_command_slot_metal_bytes(
    std::size_t dispatch_count) noexcept {
  const std::uint64_t extra_dispatches =
      dispatch_count > 1U ? static_cast<std::uint64_t>(dispatch_count - 1U)
                          : 0ULL;
  return kPerCommandSlotMetalBytes +
         extra_dispatches * kPerDispatchCommandHeapBytes;
}

// Exact host mirror of `SegmentDispatchParams` in `embedding_rmsnorm.metal`.
struct alignas(16) SegmentDispatchParams {
  std::uint32_t token_count = 0;
  float epsilon = 0.0F;
  std::uint32_t hidden_stride = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(SegmentDispatchParams) == 16);

enum class SegmentExecutionMode : std::uint8_t {
  kProduction = 0,
  kDiagnosticSegment = 1,
  kBenchmarkSegment = 2,
};

enum class KernelOpPattern : std::uint8_t {
  kTokenEmbeddingGather,
  kPreAttentionRmsNorm,
  kFusedTokenEmbeddingAndPreAttentionRmsNorm,
};

struct KernelEntry {
  std::string_view entry_point;
  KernelOpPattern pattern = KernelOpPattern::kTokenEmbeddingGather;
  Encoding weight_encoding = Encoding::kBF16;
  Encoding output_encoding = Encoding::kBF16;
  Encoding accumulation_encoding = Encoding::kF32;
  std::uint32_t min_hidden_size = 1;
  std::uint32_t max_hidden_size = 65536;
  std::uint32_t hidden_alignment = 1;
  std::uint32_t default_threads_per_group = 256;
  std::uint64_t required_threadgroup_memory_bytes = 0;
  bool preserves_residual_output = true;
};

struct Qwen3SegmentModelFacts {
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
  float epsilon = 0.0F;
  std::uint32_t embed_binding_index = 0;
  std::uint32_t norm_binding_index = 0;
  Encoding embed_encoding = Encoding::kBF16;
  Encoding norm_encoding = Encoding::kBF16;
  std::uint32_t embed_op_id = 0;
  std::uint32_t norm0_op_id = 0;
};

// Private registry describing compiled entry points in `metallm_kernels`.
std::span<const KernelEntry> kernel_registry() noexcept;

const KernelEntry* find_matching_kernel(
    KernelOpPattern pattern, Encoding weight_encoding, Encoding output_encoding,
    std::uint64_t hidden_size,
    const runtime::DeviceCapabilities& device) noexcept;

std::uint32_t choose_threads_per_group(
    const KernelEntry& entry, std::uint64_t hidden_size,
    const runtime::DeviceCapabilities& device) noexcept;

// Validates hardware support, Qwen3 BF16 model facts, logical graph op
// provenance, and production full-coverage honesty WITHOUT fabricating any
// shape envelope. Used by `requirements()` and `bind_program_asset()`.
Result<Qwen3SegmentModelFacts> validate_qwen3_segment_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    SegmentExecutionMode segment_mode);

// One physical buffer declared by a selected MetalDispatchProgram.
struct ProgramBufferSpec {
  std::uint32_t buffer_id = 0;
  std::string name;
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
  runtime::ScratchBufferRole role = runtime::ScratchBufferRole::kGeneral;
  std::uint32_t slot_index = 0;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 256;
  // Physical dispatch lifetime inside this program `[first_dispatch,
  // last_dispatch]` used for interval packing and hazard derivation.
  std::int32_t first_dispatch = 0;
  std::int32_t last_dispatch = 0;
  bool cpu_visible = false;
  bool is_live_output = false;
  // Final physical arena placement (populated from `plan.scratch_layout()`).
  std::uint32_t arena_id = 0;
  std::uint64_t offset = 0;
};

struct PipelineSpec {
  std::uint32_t pipeline_id = 0;
  std::string pipeline_key;
  std::string entry_point;
  std::uint32_t hidden_size = 0;
  std::uint32_t threads_per_group = 256;
  std::uint64_t required_threadgroup_memory_bytes = 0;
  bool multiple_of_execution_width = true;
};

struct DispatchStepSpec {
  std::uint32_t dispatch_index = 0;
  std::uint32_t pipeline_id = 0;
  // Logical graph operation IDs satisfied by this physical dispatch.
  std::vector<std::uint32_t> source_op_ids;
  // Template buffer IDs for output pair 0 (disjoint pairs share identical
  // dispatch hazard topology across slots).
  std::vector<std::uint32_t> read_buffer_ids;
  std::vector<std::uint32_t> write_buffer_ids;
  std::uint32_t threads_per_group = 256;
  // Derived from final physical range overlaps between preceding writes and
  // this dispatch's reads/writes.
  bool barrier_before = false;
};

struct MetalDispatchProgram {
  std::uint32_t format_version = kDispatchProgramFormatVersion;
  // Model- and layout-specific dispatch manifest identity (includes epsilon
  // bits, weight binding indices, shapes, concurrency, final placements, and
  // dispatch hazards).
  std::string program_key;
  // Reusable compiled Metal 4 binary archive identity (depends ONLY on
  // compiled pipeline descriptors, shader digest, ABI, and target OS/device —
  // shared across epsilon and batch-size changes).
  std::string archive_key;
  std::string archive_relpath;
  std::string shader_library_sha256;
  std::uint32_t binding_abi_version = kBindingAbiVersion;
  KernelSelectionMode resolved_mode = KernelSelectionMode::kStandalone;
  SegmentExecutionMode segment_mode = SegmentExecutionMode::kProduction;
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t max_batch_tokens = 0;
  std::uint32_t max_in_flight_submissions = 1;
  std::uint32_t command_slots = 2;
  float epsilon = 0.0F;
  std::uint32_t embed_binding_index = 0;
  std::uint32_t norm_binding_index = 0;
  // Disjoint planned output pairs (length == `max_in_flight_submissions`).
  std::vector<std::uint32_t> residual_buffer_ids;
  std::vector<std::uint32_t> norm_out_buffer_ids;
  // Preallocated shared slot parameter and token-ID buffers (length ==
  // `command_slots`).
  std::vector<std::uint32_t> params_buffer_ids;
  std::vector<std::uint32_t> token_ids_buffer_ids;
  std::vector<ProgramBufferSpec> buffers;
  std::vector<PipelineSpec> pipelines;
  std::vector<DispatchStepSpec> dispatches;
};

// Selects kernels ONCE for `(model, device, shape, options, segment_mode)`
// and builds physical buffers with physical dispatch lifetimes and reusable
// archive identity. Final arena placements and inter-dispatch barriers are
// applied later via `finalize_dispatch_program_layout()` without re-selecting.
Result<MetalDispatchProgram> select_metal_dispatch_program(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const MetalExecutionOptions& options,
    SegmentExecutionMode segment_mode);

// Applies final physical arena placements from the planner's reconciled
// `scratch_layout` onto an already-selected `MetalDispatchProgram`, derives
// inter-dispatch barriers strictly from overlapping final physical byte ranges,
// and computes the model- and layout-specific `program_key`. Performs ZERO
// kernel selection.
Result<MetalDispatchProgram> finalize_dispatch_program_layout(
    MetalDispatchProgram program, const runtime::DeviceCapabilities& device,
    const runtime::ScratchLayoutPlan& scratch_layout);

// Validates a persisted `MetalDispatchProgram` directly against the live
// `ResolvedModel`, `DeviceCapabilities`, `ShapeEnvelope`, reconciled
// `ScratchLayoutPlan`, `MetalExecutionOptions`, bundled shader digest, and
// physical hazard barriers WITHOUT running kernel selection (used on healthy
// strict reopen).
Result<void> validate_persisted_dispatch_program(
    const MetalDispatchProgram& persisted, const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape,
    const runtime::ScratchLayoutPlan& scratch_layout,
    const MetalExecutionOptions& options, SegmentExecutionMode segment_mode);

// Builds the planner's `ScratchScheduleSpec` directly from a selected
// `MetalDispatchProgram` (using physical dispatch lifetimes).
runtime::ScratchScheduleSpec build_scratch_schedule_from_program(
    const MetalDispatchProgram& program);

// Computes shape- and concurrency-derived steady host, steady Metal, and
// transient preparation costs from a selected `MetalDispatchProgram`.
Result<runtime::ExecutionShapeCosts> compute_shape_costs_from_program(
    const MetalDispatchProgram& program);

std::string serialize_dispatch_program(const MetalDispatchProgram& program);
Result<MetalDispatchProgram> parse_dispatch_program(std::string_view text,
                                                    std::string_view file);

// Bound Metal 4 program asset retained by `PreparedModel` across its lifetime
// (and kept alive through every `PreparedModel::ActiveUse`).
class PreparedMetalProgramAsset final : public runtime::PreparedProgramAsset {
 public:
  PreparedMetalProgramAsset(
      std::string key, MetalDispatchProgram program,
      OwnedMtl<MTL4::Archive> archive,
      std::vector<OwnedMtl<MTL::ComputePipelineState>> pipelines)
      : key_(std::move(key)),
        program_(std::move(program)),
        archive_(std::move(archive)),
        pipelines_(std::move(pipelines)) {}

  std::string_view asset_key() const override { return key_; }
  const MetalDispatchProgram& program() const noexcept { return program_; }
  MTL::ComputePipelineState* pipeline(std::uint32_t id) const noexcept {
    return id < pipelines_.size() ? pipelines_[id].get() : nullptr;
  }

 private:
  std::string key_;
  MetalDispatchProgram program_;
  OwnedMtl<MTL4::Archive> archive_;
  std::vector<OwnedMtl<MTL::ComputePipelineState>> pipelines_;
};

// Helper to build a Metal 4 specialized compute pipeline descriptor from one
// portable PipelineSpec and loaded MTL::Library.
Result<OwnedMtl<MTL4::ComputePipelineDescriptor>> make_compute_pipeline_desc(
    const PipelineSpec& spec, MTL::Library* library);

// Loads the bundled metallib from embedded memory into `device` without
// invoking Xcode tools or touching the build directory.
Result<OwnedMtl<MTL::Library>> load_bundled_metallib(MTL::Device& device);

#ifdef METALLM_DIAGNOSTICS
// Diagnostic-only inspection of live per-slot `MTL4CommandAllocator` internal
// encoding heap capacities (`allocatedSize()`). Compiled out of Release and
// benchmark builds.
std::vector<std::uint64_t> query_metal_executor_allocator_sizes(
    const inference::BatchExecutor& executor);

// Diagnostic-only record of the exact planned buffer IDs bound into a command
// slot's argument table for each accepted submission. Compiled out of Release
// and benchmark builds.
struct BoundLeaseTraceEntry {
  std::uint64_t submission_id = 0;
  std::uint32_t command_slot = 0;
  std::uint32_t output_pair = 0;
  std::uint32_t staging_pair = 0;
  std::uint32_t residual_buffer_id = 0;
  std::uint32_t norm_out_buffer_id = 0;
  std::uint32_t params_buffer_id = 0;
  std::uint32_t token_ids_buffer_id = 0;
};

std::vector<BoundLeaseTraceEntry> query_metal_executor_bound_leases(
    const inference::BatchExecutor& executor);
#endif

}  // namespace detail

}  // namespace metallm::metal

#endif  // METALLM_SRC_METAL_METAL_INTERNAL_HPP_
