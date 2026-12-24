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
#include "metal/segment_benchmark.hpp"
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

// Bumped to v4 for scheduler-shaped vocabulary projection handoff leases.
inline constexpr std::uint32_t kBindingAbiVersion = 3;
inline constexpr std::uint32_t kDispatchProgramFormatVersion = 4;
inline constexpr std::uint32_t kImplementationVersion = 4;
inline constexpr std::uint32_t kMaxHandoffBatchRows = 1024;

// Function constant indices shared with `src/metal/kernels/*.metal`.
inline constexpr std::uint32_t kFcHiddenSize = 0;
inline constexpr std::uint32_t kFcInputDim = 0;
inline constexpr std::uint32_t kFcOutputDim = 1;
inline constexpr std::uint32_t kFcThreadsPerGroup = 2;
inline constexpr std::uint32_t kFcOutputF32 = 3;
inline constexpr std::uint32_t kFcRoundGateUpBf16 = 4;
inline constexpr std::uint32_t kFcUseRowIndices = 5;

// Argument-table buffer binding indices for `embedding_rmsnorm.metal`.
inline constexpr std::uint32_t kBindingParams = 0;
inline constexpr std::uint32_t kBindingTokenIds = 1;
inline constexpr std::uint32_t kBindingEmbedWeight = 2;
inline constexpr std::uint32_t kBindingNormWeight = 3;
inline constexpr std::uint32_t kBindingResidualOut = 4;
inline constexpr std::uint32_t kBindingNormOut = 5;

// Argument-table buffer binding indices for `linear_bf16.metal`.
inline constexpr std::uint32_t kLinearBindingInput = 0;
inline constexpr std::uint32_t kLinearBindingWeight = 1;
inline constexpr std::uint32_t kLinearBindingOutput = 2;
inline constexpr std::uint32_t kLinearBindingParams = 3;
inline constexpr std::uint32_t kLinearBindingRowIndices = 4;

inline constexpr std::uint32_t kMaxBufferBindings = 8;
inline constexpr std::uint32_t kParamsSliceBytes = 256;
inline constexpr std::uint32_t kMaxDispatchesPerSubmission = 4;
inline constexpr std::uint32_t kCommandSlotParamsBytes =
    kParamsSliceBytes * kMaxDispatchesPerSubmission;

// Documented per-object Metal 4 driver/host memory allowances derived from
// planned concurrency, dispatch count, and unique specialized pipeline count.
inline constexpr std::uint64_t kPerCommandSlotMetalBytes = 576ULL << 10U;
inline constexpr std::uint64_t kPerDispatchCommandHeapBytes = 16ULL << 10U;
inline constexpr std::uint64_t kPerHandoffCopyCommandHeapBytes = 1024ULL;
inline constexpr std::uint64_t kPerCommandSlotHostBytes = 8ULL << 10U;
inline constexpr std::uint64_t kPerPipelineMetalBytes = 128ULL << 10U;
inline constexpr std::uint64_t kPerPipelineHostBytes = 16ULL << 10U;
inline constexpr std::uint64_t kPerPipelineCompileTransientBytes = 1ULL << 20U;
inline constexpr std::uint64_t kExecutorBaseHostBytes = 32ULL << 10U;
inline constexpr std::uint64_t kExecutorBaseMetalBytes = 256ULL << 10U;

struct CommandSlotBudgetInput {
  std::size_t dispatch_count = 0;
  std::uint32_t handoff_copy_rows = 0;
};

inline std::uint64_t planned_command_slot_metal_bytes(
    CommandSlotBudgetInput input) noexcept {
  const std::uint64_t extra_dispatches =
      input.dispatch_count > 1U
          ? static_cast<std::uint64_t>(input.dispatch_count - 1U)
          : 0ULL;
  const std::uint64_t handoff_bytes =
      input.handoff_copy_rows > 1U
          ? (static_cast<std::uint64_t>(input.handoff_copy_rows) *
             kPerHandoffCopyCommandHeapBytes)
          : 0ULL;
  return kPerCommandSlotMetalBytes +
         extra_dispatches * kPerDispatchCommandHeapBytes + handoff_bytes;
}

// Exact host mirror of `SegmentDispatchParams` in `embedding_rmsnorm.metal`.
struct alignas(16) SegmentDispatchParams {
  std::uint32_t token_count = 0;
  float epsilon = 0.0F;
  std::uint32_t hidden_stride = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(SegmentDispatchParams) == 16);

// Exact host mirror of `LinearDispatchParams` in `linear_bf16.metal`.
struct alignas(16) LinearDispatchParams {
  std::uint32_t rows = 0;
  std::uint32_t input_stride = 0;
  std::uint32_t output_stride = 0;
  std::uint32_t flags = 0;
};
static_assert(sizeof(LinearDispatchParams) == 16);

enum class SegmentExecutionMode : std::uint8_t {
  kProduction = 0,
  kDiagnosticSegment = 1,
  kBenchmarkSegment = 2,
};

enum class SegmentWorkloadKind : std::uint8_t {
  kNone = 0,
  kQwen3EmbeddingAndLayer0InputNorm = 1,
  kQwen3EmbeddingToLayer0Qkv = 2,
  kQwen3Layer0Qkv = 3,
  kQwen3Layer0AttentionOutput = 4,
  kQwen3Layer0GateUp = 5,
  kQwen3Layer0GateUpSeparateSwiGlu = 6,
  kQwen3Layer0GateUpFusedSwiGlu = 7,
  kQwen3Layer0FusedSwiGluToDown = 8,
  kQwen3Layer0Down = 9,
  kQwen3TiedVocabulary = 10,
};

inline bool workload_uses_external_input(SegmentWorkloadKind kind) noexcept {
  switch (kind) {
    case SegmentWorkloadKind::kQwen3Layer0Qkv:
    case SegmentWorkloadKind::kQwen3Layer0AttentionOutput:
    case SegmentWorkloadKind::kQwen3Layer0GateUp:
    case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu:
    case SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu:
    case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown:
    case SegmentWorkloadKind::kQwen3Layer0Down:
    case SegmentWorkloadKind::kQwen3TiedVocabulary:
      return true;
    case SegmentWorkloadKind::kNone:
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      return false;
  }
  return false;
}

inline bool workload_produces_embed_norm(SegmentWorkloadKind kind) noexcept {
  return kind == SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm ||
         kind == SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv;
}

struct SegmentConfigOptions {
  MetalExecutionOptions base{};
  SegmentExecutionMode segment_mode = SegmentExecutionMode::kProduction;
  SegmentWorkloadKind workload = SegmentWorkloadKind::kNone;
  benchmark_internal::BenchmarkLinearVariant linear_variant =
      benchmark_internal::BenchmarkLinearVariant::kPolicy;
  std::uint32_t external_input_rows = 0;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  bool minimal_legal_backing = false;
};

enum class KernelOpPattern : std::uint8_t {
  kTokenEmbeddingGather,
  kPreAttentionRmsNorm,
  kFusedTokenEmbeddingAndPreAttentionRmsNorm,
  kDenseLinearVector,
  kDenseLinearSplitKVector,
  kDenseLinearTensorOps,
  kFusedGateUpSwiGluVector,
  kFusedGateUpSwiGluTensorOps,
  kSwiGluActivation,
  kGatherRows,
};

enum class ProjectionRole : std::uint8_t {
  kQkv = 0,
  kAttentionOutput = 1,
  kGateUp = 2,
  kGateUpSwiGlu = 3,
  kDown = 4,
  kVocabulary = 5,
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
  std::uint32_t tile_m = 1;
  std::uint32_t tile_n = 1;
  std::uint32_t default_threads_per_group = 256;
  std::uint64_t required_threadgroup_memory_bytes = 0;
  bool preserves_residual_output = true;
  bool supports_f32_output = false;
  bool supports_row_indices = false;
  bool uses_tensor_ops = false;
};

struct Qwen3ModelFacts {
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t q_dim = 0;
  std::uint32_t k_dim = 0;
  std::uint32_t v_dim = 0;
  std::uint32_t ffn_dim = 0;
  float epsilon = 0.0F;
  std::uint32_t embed_binding_index = 0;
  std::uint32_t norm_binding_index = 0;
  std::uint32_t q_binding_index = 0;
  std::uint32_t k_binding_index = 0;
  std::uint32_t v_binding_index = 0;
  std::uint32_t o_binding_index = 0;
  std::uint32_t gate_binding_index = 0;
  std::uint32_t up_binding_index = 0;
  std::uint32_t down_binding_index = 0;
  std::uint32_t output_head_binding_index = 0;
  bool output_head_tied_to_embed = false;
  Encoding embed_encoding = Encoding::kBF16;
  Encoding norm_encoding = Encoding::kBF16;
  std::uint32_t embed_op_id = 0;
  std::uint32_t norm0_op_id = 0;
  std::uint32_t attn0_op_id = 0;
  std::uint32_t ffn0_op_id = 0;
  std::uint32_t output_head_op_id = 0;
};

// Private registry describing compiled entry points in `metallm_kernels`.
std::span<const KernelEntry> kernel_registry() noexcept;

struct KernelMatchQuery {
  KernelOpPattern pattern = KernelOpPattern::kTokenEmbeddingGather;
  Encoding weight_encoding = Encoding::kBF16;
  Encoding output_encoding = Encoding::kBF16;
  std::uint64_t hidden_size = 0;
};

const KernelEntry* find_matching_kernel(
    const KernelMatchQuery& query,
    const runtime::DeviceCapabilities& device) noexcept;

const KernelEntry* find_linear_kernel_by_name(
    std::string_view entry_point, std::uint32_t k_dim, std::uint32_t n_dim,
    Encoding output_encoding, bool use_row_indices,
    const runtime::DeviceCapabilities& device) noexcept;

std::uint32_t choose_threads_per_group(
    const KernelEntry& entry, std::uint64_t hidden_size,
    const runtime::DeviceCapabilities& device) noexcept;

struct SelectedLinearRange {
  std::uint32_t min_rows = 1;
  std::uint32_t max_rows = 1;
  const KernelEntry* kernel = nullptr;
  bool uses_row_indices = false;
};

// Selects contiguous, non-overlapping row ranges covering `[1, max_rows]` for
// one dense BF16 projection on `device`. Applies measured M3 Max crossover
// choices ONLY when target device, geometry, layout, arithmetic, and fusion
// match; uses compatible registry defaults elsewhere.
Result<std::vector<SelectedLinearRange>> select_linear_row_ranges(
    ProjectionRole role, std::uint32_t k_dim, std::uint32_t n_dim,
    std::uint32_t max_rows, Encoding output_encoding, bool use_row_indices,
    const runtime::DeviceCapabilities& device,
    benchmark_internal::BenchmarkLinearVariant variant_override);

// Validates hardware support, Qwen3 BF16 model facts, logical graph op
// provenance, and production full-coverage honesty WITHOUT fabricating any
// shape envelope. Used by `requirements()` and `bind_program_asset()`.
Result<Qwen3ModelFacts> validate_qwen3_segment_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    const SegmentConfigOptions& config);

// Checks whether a sequence of weight bindings lies contiguously in one source
// file in exact binding order with at least 8-byte alignment (safe for direct
// zero-copy `bfloat4` and BF16 TensorOps loads).
bool bindings_are_contiguous_aligned_source(
    const models::ResolvedModel& model,
    std::span<const std::uint32_t> binding_indices,
    std::uint64_t max_buffer_length);

// One physical buffer declared by a selected MetalDispatchProgram.
struct ProgramBufferSpec {
  std::uint32_t buffer_id = 0;
  std::string name;
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
  runtime::ScratchBufferRole role = runtime::ScratchBufferRole::kGeneral;
  std::uint32_t slot_index = 0;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 256;
  std::int32_t first_dispatch = 0;
  std::int32_t last_dispatch = 0;
  bool whole_buffer_required = false;
  bool cpu_visible = false;
  bool is_live_output = false;
  std::uint32_t arena_id = 0;
  std::uint64_t offset = 0;
};

struct PipelineSpec {
  std::uint32_t pipeline_id = 0;
  std::string pipeline_key;
  std::string entry_point;
  // Typed configuration-time function constants:
  //  - `input_dim` -> FC 0 (`kHiddenSize` / `kInputDim`)
  //  - `output_dim` -> FC 1 (`kOutputDim`, used by linear/SwiGLU kernels)
  //  - `threads_per_group` -> FC 2 (`kThreadsPerGroup`)
  //  - `output_f32` -> FC 3 (`kOutputF32`, linear/SwiGLU kernels)
  //  - `round_gate_up_bf16` -> FC 4 (`kRoundGateUpBf16`, linear/SwiGLU kernels)
  //  - `use_row_indices` -> FC 5 (`kUseRowIndices`, linear vector kernels)
  std::uint32_t input_dim = 0;
  std::uint32_t output_dim = 0;
  std::uint32_t threads_per_group = 256;
  bool has_linear_constants = false;
  bool output_f32 = false;
  bool round_gate_up_bf16 = true;
  bool use_row_indices = false;
  std::uint64_t required_threadgroup_memory_bytes = 0;
  bool multiple_of_execution_width = true;
};

enum class DispatchStepKind : std::uint8_t {
  kEmbeddingGather = 0,
  kRmsNorm = 1,
  kFusedEmbeddingRmsNorm = 2,
  kDenseLinear = 3,
  kSwiGluActivation = 4,
};

enum class StepBufferSlot : std::uint8_t {
  kNone = 0,
  kResidualOut = 1,
  kNormOut = 2,
  kPrimaryOut = 3,
  kSecondaryOut = 4,
  kExternalInput = 5,
  kGatheredInput = 6,
};

struct RowRangeVariant {
  std::uint32_t min_rows = 1;
  std::uint32_t max_rows = 1;
  std::uint32_t pipeline_id = 0;
  std::uint32_t tile_m = 1;
  std::uint32_t tile_n = 1;
  std::uint32_t threads_per_group = 128;
  bool uses_tensor_ops = false;
  bool uses_row_indices = false;
};

struct DispatchStepSpec {
  std::uint32_t dispatch_index = 0;
  DispatchStepKind kind = DispatchStepKind::kEmbeddingGather;
  std::uint32_t pipeline_id = 0;
  std::vector<std::uint32_t> source_op_ids;
  std::vector<std::uint32_t> read_buffer_ids;
  std::vector<std::uint32_t> write_buffer_ids;
  std::uint32_t threads_per_group = 256;
  bool barrier_before = false;

  // Dense linear & activation step metadata:
  ProjectionRole projection_role = ProjectionRole::kQkv;
  std::uint32_t input_dim = 0;
  std::uint32_t output_dim = 0;
  Encoding output_encoding = Encoding::kBF16;
  bool fused_swiglu = false;
  bool round_gate_up_bf16 = true;
  bool supports_row_indices = false;
  std::vector<std::uint32_t> weight_binding_indices;
  StepBufferSlot input_slot = StepBufferSlot::kNone;
  StepBufferSlot output_slot = StepBufferSlot::kNone;
  std::vector<RowRangeVariant> row_ranges;
  // Optional gather pipeline used before TensorOps when `supports_row_indices`
  // is true (`UINT32_MAX` when unused).
  std::uint32_t gather_pipeline_id = UINT32_MAX;
};

struct MetalDispatchProgram {
  std::uint32_t format_version = kDispatchProgramFormatVersion;
  std::string program_key;
  std::string archive_key;
  std::string archive_relpath;
  std::string shader_library_sha256;
  std::uint32_t binding_abi_version = kBindingAbiVersion;
  KernelSelectionMode resolved_mode = KernelSelectionMode::kStandalone;
  SegmentExecutionMode segment_mode = SegmentExecutionMode::kProduction;
  SegmentWorkloadKind workload =
      SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm;
  benchmark_internal::BenchmarkLinearVariant linear_variant =
      benchmark_internal::BenchmarkLinearVariant::kPolicy;
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t max_batch_tokens = 0;
  std::uint32_t external_input_rows = 0;
  std::uint32_t external_input_dim = 0;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  bool minimal_legal_backing = false;
  std::uint32_t max_in_flight_submissions = 1;
  std::uint32_t command_slots = 2;
  float epsilon = 0.0F;
  std::uint32_t embed_binding_index = 0;
  std::uint32_t norm_binding_index = 0;
  std::uint32_t primary_output_cols = 0;
  Encoding primary_output_encoding = Encoding::kBF16;
  std::uint32_t secondary_output_cols = 0;
  Encoding secondary_output_encoding = Encoding::kBF16;

  // Disjoint planned per-in-flight output buffers (each vector is either empty
  // or length == `max_in_flight_submissions`).
  std::vector<std::uint32_t> residual_buffer_ids;
  std::vector<std::uint32_t> norm_out_buffer_ids;
  std::vector<std::uint32_t> primary_out_buffer_ids;
  std::vector<std::uint32_t> secondary_out_buffer_ids;

  // Optional planned read-only external activation buffer (`0` when unused).
  std::uint32_t external_input_buffer_id = 0;

  // Planned per-turn `ExecutionPhase::kHandoff` final hidden row buffers
  // (populated when `use_handoff_leases` is true; empty otherwise).
  std::vector<std::uint32_t> handoff_input_buffer_ids;

  // Preallocated per-command-slot shared staging buffers (length ==
  // `command_slots`; `gathered_input_buffer_ids` empty unless needed).
  std::vector<std::uint32_t> params_buffer_ids;
  std::vector<std::uint32_t> token_ids_buffer_ids;
  std::vector<std::uint32_t> gathered_input_buffer_ids;

  std::vector<ProgramBufferSpec> buffers;
  std::vector<PipelineSpec> pipelines;
  std::vector<DispatchStepSpec> dispatches;
};

// Selects kernels ONCE for `(model, device, shape, config)` and builds physical
// buffers with physical dispatch lifetimes and reusable archive identity.
Result<MetalDispatchProgram> select_metal_dispatch_program(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const SegmentConfigOptions& config);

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
// `ScratchLayoutPlan`, `SegmentConfigOptions`, bundled shader digest, and
// physical hazard barriers WITHOUT running kernel selection.
Result<void> validate_persisted_dispatch_program(
    const MetalDispatchProgram& persisted, const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape,
    const runtime::ScratchLayoutPlan& scratch_layout,
    const SegmentConfigOptions& config);

runtime::ScratchScheduleSpec build_scratch_schedule_from_program(
    const MetalDispatchProgram& program);

Result<runtime::ExecutionShapeCosts> compute_shape_costs_from_program(
    const MetalDispatchProgram& program);

std::string serialize_dispatch_program(const MetalDispatchProgram& program);
Result<MetalDispatchProgram> parse_dispatch_program(std::string_view text,
                                                    std::string_view file);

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

Result<OwnedMtl<MTL4::ComputePipelineDescriptor>> make_compute_pipeline_desc(
    const PipelineSpec& spec, MTL::Library* library);

Result<OwnedMtl<MTL::Library>> load_bundled_metallib(MTL::Device& device);

#ifdef METALLM_DIAGNOSTICS
std::vector<std::uint64_t> query_metal_executor_allocator_sizes(
    const inference::BatchExecutor& executor);

struct BoundLeaseTraceEntry {
  std::uint64_t submission_id = 0;
  std::uint32_t command_slot = 0;
  std::uint32_t output_pair = 0;
  std::uint32_t staging_pair = 0;
  std::uint32_t residual_buffer_id = 0;
  std::uint32_t norm_out_buffer_id = 0;
  std::uint32_t primary_buffer_id = 0;
  std::uint32_t secondary_buffer_id = 0;
  std::uint32_t params_buffer_id = 0;
  std::uint32_t token_ids_buffer_id = 0;
};

std::vector<BoundLeaseTraceEntry> query_metal_executor_bound_leases(
    const inference::BatchExecutor& executor);
#endif

}  // namespace detail

}  // namespace metallm::metal

#endif  // METALLM_SRC_METAL_METAL_INTERNAL_HPP_
