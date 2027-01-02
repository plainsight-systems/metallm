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

// Bumped to v11 for one-step Metal decode lookahead (distinct page-table views
// per sequence and independently budgeted selected-ID slots).
inline constexpr std::uint32_t kBindingAbiVersion = 8;
inline constexpr std::uint32_t kDispatchProgramFormatVersion = 11;
inline constexpr std::uint32_t kImplementationVersion = 11;
inline constexpr std::uint32_t kMaxHandoffBatchRows = 1024;
inline constexpr std::uint32_t kMaxAttentionBatchRows = 256;
inline constexpr std::uint32_t kMaxCowCopiesPerSubmission = 64;

// Function constant indices shared with `src/metal/kernels/*.metal`.
inline constexpr std::uint32_t kFcHiddenSize = 0;
inline constexpr std::uint32_t kFcInputDim = 0;
inline constexpr std::uint32_t kFcOutputDim = 1;
inline constexpr std::uint32_t kFcThreadsPerGroup = 2;
inline constexpr std::uint32_t kFcOutputF32 = 3;
inline constexpr std::uint32_t kFcRoundGateUpBf16 = 4;
inline constexpr std::uint32_t kFcUseRowIndices = 5;
inline constexpr std::uint32_t kFcAddResidual = 6;

// Function constant indices for `src/metal/kernels/attention.metal`.
inline constexpr std::uint32_t kFcAttnNumQHeads = 0;
inline constexpr std::uint32_t kFcAttnNumKvHeads = 1;
inline constexpr std::uint32_t kFcAttnHeadDim = 2;
inline constexpr std::uint32_t kFcAttnRopeDim = 3;
inline constexpr std::uint32_t kFcAttnRopeFreqDim = 4;
inline constexpr std::uint32_t kFcAttnQNormKind = 5;
inline constexpr std::uint32_t kFcAttnKNormKind = 6;
inline constexpr std::uint32_t kFcAttnVNormKind = 7;
inline constexpr std::uint32_t kFcAttnKvEncoding = 8;
inline constexpr std::uint32_t kFcAttnPageTokens = 9;
inline constexpr std::uint32_t kFcAttnThreadsPerGroup = 10;
inline constexpr std::uint32_t kFcAttnQueriesPerSimd = 11;

// Function constant indices for `src/metal/kernels/output_sampling.metal`.
inline constexpr std::uint32_t kFcOutputDim0 = 0;
inline constexpr std::uint32_t kFcOutputBlockWidth = 1;
inline constexpr std::uint32_t kFcOutputThreadsPerGroup = 2;
inline constexpr std::uint32_t kFcOutputTopKCap = 3;

// Argument-table buffer binding indices for `embedding_rmsnorm.metal` and
// `decoder_residual.metal`.
inline constexpr std::uint32_t kBindingParams = 0;
inline constexpr std::uint32_t kBindingTokenIds = 1;
inline constexpr std::uint32_t kBindingSkipIn = 1;
inline constexpr std::uint32_t kBindingEmbedWeight = 2;
inline constexpr std::uint32_t kBindingBranchIn = 2;
inline constexpr std::uint32_t kBindingNormWeight = 3;
inline constexpr std::uint32_t kBindingResidualOut = 4;
inline constexpr std::uint32_t kBindingNormOut = 5;

// Argument-table buffer binding indices for `linear_bf16.metal`.
inline constexpr std::uint32_t kLinearBindingInput = 0;
inline constexpr std::uint32_t kLinearBindingWeight = 1;
inline constexpr std::uint32_t kLinearBindingOutput = 2;
inline constexpr std::uint32_t kLinearBindingParams = 3;
inline constexpr std::uint32_t kLinearBindingRowIndices = 4;
inline constexpr std::uint32_t kLinearBindingResidual = 5;

inline constexpr std::uint32_t kMaxBufferBindings = 12;
inline constexpr std::uint32_t kParamsSliceBytes = 256;

// Documented per-object Metal 4 driver/host memory allowances derived from
// planned concurrency, dispatch count, command buffer count, and unique
// specialized pipeline count.
inline constexpr std::uint64_t kPerCommandSlotMetalBytes = 576ULL << 10U;
inline constexpr std::uint64_t kPerDispatchCommandHeapBytes = 16ULL << 10U;
inline constexpr std::uint64_t kPerExtraCommandBufferMetalBytes = 384ULL << 10U;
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
  std::uint32_t command_buffers_per_slot = 1;
};

inline std::uint64_t planned_command_slot_metal_bytes(
    CommandSlotBudgetInput input) noexcept {
  const std::uint64_t extra_dispatches =
      input.dispatch_count > 1U
          ? static_cast<std::uint64_t>(input.dispatch_count - 1U)
          : 0ULL;
  const std::uint64_t extra_cbs =
      input.command_buffers_per_slot > 1U
          ? static_cast<std::uint64_t>(input.command_buffers_per_slot - 1U)
          : 0ULL;
  const std::uint64_t handoff_bytes =
      input.handoff_copy_rows > 1U
          ? (static_cast<std::uint64_t>(input.handoff_copy_rows) *
             kPerHandoffCopyCommandHeapBytes)
          : 0ULL;
  return kPerCommandSlotMetalBytes +
         extra_dispatches * kPerDispatchCommandHeapBytes +
         extra_cbs * kPerExtraCommandBufferMetalBytes + handoff_bytes;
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

// Exact host mirrors of structs in `attention.metal`.
struct alignas(8) AttentionRowMeta {
  std::uint32_t token_offset = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t start_position = 0;
  std::uint32_t kv_length = 0;
  std::uint32_t visible_start = 0;
  std::uint32_t page_table_offset = 0;
  std::uint32_t page_table_base_page = 0;
  std::uint32_t page_table_length = 0;
};
static_assert(sizeof(AttentionRowMeta) == 32);

struct alignas(8) AttentionTokenMeta {
  std::uint32_t row_index = 0;
  std::uint32_t abs_position = 0;
};
static_assert(sizeof(AttentionTokenMeta) == 8);

struct alignas(16) AttentionDispatchParams {
  std::uint32_t total_tokens = 0;
  std::uint32_t num_rows = 0;
  std::uint32_t qkv_stride = 0;
  std::uint32_t k_offset_in_qkv = 0;
  std::uint32_t v_offset_in_qkv = 0;
  std::uint32_t q_stride = 0;
  std::uint32_t out_stride = 0;
  std::uint32_t num_splits = 1;
  float scale = 0.0F;
  float q_norm_eps = 0.0F;
  float k_norm_eps = 0.0F;
  float v_norm_eps = 0.0F;
  float rope_theta = 0.0F;
  std::uint32_t sliding_window = 0;
  std::uint32_t write_kv = 1;
  std::uint32_t max_row_tokens = 0;
  std::uint64_t k_page_stride_bytes = 0;
  std::uint64_t k_row_stride_bytes = 0;
  std::uint64_t v_page_stride_bytes = 0;
  std::uint64_t v_row_stride_bytes = 0;
};
static_assert(sizeof(AttentionDispatchParams) == 96);

inline constexpr std::uint32_t kAttnNormNone = 0U;
inline constexpr std::uint32_t kAttnNormRms = 1U;
inline constexpr std::uint32_t kAttnNormUnscaled = 2U;

inline constexpr std::uint32_t kAttnKvEncF16 = 1U;
inline constexpr std::uint32_t kAttnKvEncBF16 = 2U;

// Exact host mirrors of structs in `output_sampling.metal`.
struct alignas(8) OutputNormRowTarget {
  std::uint32_t src_row_index = 0;
  std::uint32_t reserved = 0;
  std::uint64_t dst_gpu_addr = 0;
};
static_assert(sizeof(OutputNormRowTarget) == 16);

struct alignas(16) OutputNormSelectedParams {
  std::uint32_t row_count = 0;
  float epsilon = 0.0F;
  std::uint32_t hidden_stride = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(OutputNormSelectedParams) == 16);

struct alignas(8) HandoffGatherRowSource {
  std::uint64_t src_gpu_addr = 0;
};
static_assert(sizeof(HandoffGatherRowSource) == 8);

struct alignas(8) LogitsCopyPair {
  std::uint64_t src_gpu_addr = 0;
  std::uint64_t dst_gpu_addr = 0;
};
static_assert(sizeof(LogitsCopyPair) == 16);

struct alignas(8) ScorePair {
  float v = 0.0F;
  std::uint32_t id = 0;
};
static_assert(sizeof(ScorePair) == 8);

struct alignas(8) SamplingRowDesc {
  std::uint64_t logits_gpu_addr = 0;
  std::uint64_t seed = 0;
  std::uint64_t generation_index = 0;
  float temperature = 0.0F;
  std::uint32_t top_k = 0;
  float top_p = 1.0F;
  std::uint32_t orig_row_index = 0;
  std::uint32_t reserved0 = 0;
  std::uint32_t reserved1 = 0;
};
static_assert(sizeof(SamplingRowDesc) == 48);

struct alignas(16) SamplingDispatchParams {
  std::uint32_t row_count = 0;
  std::uint32_t item_count = 0;
  std::uint32_t out_chunks = 0;
  std::uint32_t kept_blocks = 0;
  std::uint32_t out_stride = 0;
  std::uint32_t in_stride = 0;
  std::uint32_t flags = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(SamplingDispatchParams) == 32);

enum class SegmentExecutionMode : std::uint8_t {
  kProduction = 0,
  kDiagnosticSegment = 1,
  kBenchmarkSegment = 2,
  kScopedAttentionSegment = 3,
  kScopedDecoderStack = 4,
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
  kLayerAttention = 11,
  kEmbeddingToLayerAttention = 12,
  kDecoderStack = 13,
  kFullModel = 14,
};

inline bool workload_is_attention(SegmentWorkloadKind kind) noexcept {
  return kind == SegmentWorkloadKind::kLayerAttention ||
         kind == SegmentWorkloadKind::kEmbeddingToLayerAttention;
}

inline bool workload_is_full_model(SegmentWorkloadKind kind) noexcept {
  return kind == SegmentWorkloadKind::kFullModel;
}

inline bool workload_is_decoder(SegmentWorkloadKind kind) noexcept {
  return kind == SegmentWorkloadKind::kDecoderStack ||
         kind == SegmentWorkloadKind::kFullModel;
}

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
    case SegmentWorkloadKind::kLayerAttention:
      return true;
    case SegmentWorkloadKind::kNone:
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
    case SegmentWorkloadKind::kEmbeddingToLayerAttention:
    case SegmentWorkloadKind::kDecoderStack:
    case SegmentWorkloadKind::kFullModel:
      return false;
  }
  return false;
}

inline bool workload_produces_embed_norm(SegmentWorkloadKind kind) noexcept {
  return kind == SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm ||
         kind == SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv ||
         kind == SegmentWorkloadKind::kEmbeddingToLayerAttention ||
         kind == SegmentWorkloadKind::kDecoderStack ||
         kind == SegmentWorkloadKind::kFullModel;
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
  std::uint32_t attention_queries_per_simd_override = 0;
  std::uint32_t attention_prefill_variant_override = 0;
  std::uint32_t split_kv_min_context_override = 0;
};

enum class KernelOpPattern : std::uint8_t {
  kTokenEmbeddingGather,
  kPreAttentionRmsNorm,
  kFusedTokenEmbeddingAndPreAttentionRmsNorm,
  kDenseLinearGeneral,
  kDenseLinearVector,
  kDenseLinearSplitKVector,
  kDenseLinearTensorOps,
  kFusedGateUpSwiGluVector,
  kFusedGateUpSwiGluTensorOps,
  kSwiGluActivation,
  kGatherRows,
  kAttentionHeadRmsNorm,
  kAttentionRope,
  kAttentionKvWritePaged,
  kAttentionPrepFused,
  kAttentionPrefillGeneral,
  kAttentionPrefillTiled,
  kAttentionDecodeSinglePassGeneral,
  kAttentionDecodeSinglePassGrouped,
  kAttentionDecodeSplitKvGeneral,
  kAttentionDecodeSplitKvGrouped,
  kAttentionDecodeSplitMerge,
  kAttentionDecodeSplitMerge16,
  kCachePartialPageCopy,
  kDecoderResidualAdd,
  kFusedResidualRmsNorm,
  kOutputRmsNormSelected,
  kOutputFusedResidualRmsNormSelected,
  kOutputGatherHandoffRows,
  kOutputCopyRetainedLogits,
  kSampleArgmaxTile,
  kSampleArgmaxFinal,
  kSampleTopkTile,
  kSampleBlockMax,
  kSampleTopkMerge,
  kSampleBlockGatherSelect,
  kSampleTopkNucleusDraw,
  kSampleGeneralRow,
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

struct AttentionLayerFacts {
  std::uint32_t layer_index = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t num_q_heads = 0;
  std::uint32_t num_kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t q_dim = 0;
  std::uint32_t kv_dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t rope_freq_dim = 0;
  std::uint32_t q_norm_kind = kAttnNormNone;
  std::uint32_t k_norm_kind = kAttnNormNone;
  std::uint32_t v_norm_kind = kAttnNormNone;
  float attention_scale = 0.0F;
  float q_norm_eps = 0.0F;
  float k_norm_eps = 0.0F;
  float v_norm_eps = 0.0F;
  float rope_theta = 0.0F;
  std::uint32_t sliding_window = 0;
  bool value_reuses_key_projection = false;
  bool is_kv_producer = true;
  std::uint32_t kv_state_id = 0;
  std::uint32_t kv_owner_id = 0;

  // Optional embedding + layer-0 input norm facts (populated for
  // kEmbeddingToLayerAttention).
  bool has_embed_norm = false;
  float input_norm_eps = 0.0F;
  std::uint32_t embed_binding_index = UINT32_MAX;
  std::uint32_t input_norm_binding_index = UINT32_MAX;
  std::uint32_t embed_op_id = 0;
  std::uint32_t input_norm_op_id = 0;

  std::uint32_t q_binding_index = UINT32_MAX;
  std::uint32_t k_binding_index = UINT32_MAX;
  std::uint32_t v_binding_index = UINT32_MAX;
  std::uint32_t o_binding_index = UINT32_MAX;
  std::uint32_t q_norm_binding_index = UINT32_MAX;
  std::uint32_t k_norm_binding_index = UINT32_MAX;
  std::uint32_t attn_op_id = 0;
};

// Family-agnostic validation of an attention layer from resolved model
// semantics (norms, RoPE, mask, state layout, and BF16 projection weights).
Result<AttentionLayerFacts> validate_attention_layer_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    const SegmentConfigOptions& config);

// Chooses attention kernel policies (decode query grouping, split-KV
// threshold, prefill tiling) from geometry, device, and options.
struct AttentionKernelChoice {
  const KernelEntry* prep_fused = nullptr;
  const KernelEntry* prep_norm = nullptr;
  const KernelEntry* prep_rope = nullptr;
  const KernelEntry* prep_kv_write = nullptr;
  const KernelEntry* prefill_kernel = nullptr;
  std::uint32_t prefill_tile_q = 4;
  const KernelEntry* decode_single_kernel = nullptr;
  const KernelEntry* decode_split_kernel = nullptr;
  const KernelEntry* decode_merge_kernel = nullptr;
  const KernelEntry* cow_copy_kernel = nullptr;
  bool use_fused_prep = false;
  std::uint32_t decode_queries_per_simd = 1;
  std::uint32_t decode_threads_per_group = 128;
  std::uint32_t max_split_partitions = 1;
  std::uint32_t split_min_context = 0;
  std::uint32_t split_max_active_rows = 0;
};

Result<AttentionKernelChoice> select_attention_kernels(
    const AttentionLayerFacts& facts, const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const SegmentConfigOptions& config);

// Configuration-time output-head and GPU sampling kernel selection resolved
// once from device capabilities, head geometry, and requested policy.
// Untuned compatible heads and `SamplingKernelMode::kGeneralOnly` select
// general GPU sampling without requiring or compiling specialized top-k
// pipelines.
struct OutputSamplingSelection {
  SamplingKernelMode requested_mode = SamplingKernelMode::kDefault;
  SamplingKernelMode resolved_mode = SamplingKernelMode::kGeneralOnly;
  bool use_specialized_topk = false;
  std::uint32_t topk_small_cap = 0;
  std::uint32_t topk_small_block_width = 0;
  std::uint32_t topk_large_cap = 0;
  std::uint32_t topk_large_block_width = 0;
  const KernelEntry* out_norm_sel = nullptr;
  const KernelEntry* out_fused_sel = nullptr;
  const KernelEntry* handoff_gather = nullptr;
  const KernelEntry* copy_retained = nullptr;
  const KernelEntry* argmax_tile = nullptr;
  const KernelEntry* argmax_final = nullptr;
  const KernelEntry* topk_tile = nullptr;
  const KernelEntry* block_max = nullptr;
  const KernelEntry* topk_merge = nullptr;
  const KernelEntry* block_gather = nullptr;
  const KernelEntry* topk_draw = nullptr;
  const KernelEntry* general_row = nullptr;
};

Result<OutputSamplingSelection> select_output_sampling_profile(
    std::uint32_t hidden_size, std::uint32_t vocab_size, bool tied_output_head,
    const runtime::DeviceCapabilities& device,
    SamplingKernelMode requested_mode);

struct DecoderLayerFacts {
  AttentionLayerFacts attention;
  float input_norm_eps = 0.0F;
  std::uint32_t input_norm_binding_index = UINT32_MAX;
  std::uint32_t input_norm_op_id = 0;
  std::uint32_t attn_residual_add_op_id = 0;
  float ffn_norm_eps = 0.0F;
  std::uint32_t ffn_norm_binding_index = UINT32_MAX;
  std::uint32_t ffn_norm_op_id = 0;
  std::uint32_t ffn_dim = 0;
  std::uint32_t gate_binding_index = UINT32_MAX;
  std::uint32_t up_binding_index = UINT32_MAX;
  std::uint32_t down_binding_index = UINT32_MAX;
  std::uint32_t ffn_op_id = 0;
  std::uint32_t ffn_residual_add_op_id = 0;
};

struct DecoderStackFacts {
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t layer_count = 0;
  std::uint32_t embed_binding_index = UINT32_MAX;
  std::uint32_t embed_op_id = 0;
  std::vector<DecoderLayerFacts> layers;
  // Output head facts (populated when `workload_is_full_model`).
  bool has_output_head = false;
  float output_norm_eps = 0.0F;
  std::uint32_t output_norm_binding_index = UINT32_MAX;
  std::uint32_t output_head_binding_index = UINT32_MAX;
  bool output_head_tied_to_embed = false;
  std::uint32_t output_norm_op_id = 0;
  std::uint32_t output_head_op_id = 0;
  std::uint32_t graph_op_count = 0;
};

// Family-agnostic validation of a dense BF16 Metal 4 decoder stack prefix
// `[0, layer_count)` from resolved model semantics (refusing unsupported
// residual topologies, post-norms, unit-offset norms, layer scalars, embedding
// scaling, PLE, DeltaNet, MoE, non-SiLU gated FFN, or quantized weights).
Result<DecoderStackFacts> validate_decoder_stack_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    const SegmentConfigOptions& config);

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
  //  - When `has_no_constants`: kernel has no function constants (e.g. cache
  //    partial-page copy).
  //  - When `has_attention_constants`: FC 0..11 from `attention.metal`.
  //  - Otherwise: `input_dim` -> FC 0, `threads_per_group` -> FC 2, plus
  //    `output_dim` / `output_f32` / `round_gate_up_bf16` / `use_row_indices`
  //    when `has_linear_constants` is true.
  std::uint32_t input_dim = 0;
  std::uint32_t output_dim = 0;
  std::uint32_t threads_per_group = 256;
  bool has_linear_constants = false;
  bool has_attention_constants = false;
  bool has_output_sampling_constants = false;
  bool has_no_constants = false;
  bool output_f32 = false;
  bool round_gate_up_bf16 = true;
  bool use_row_indices = false;
  bool add_residual = false;
  // Output/sampling specialization constants (when
  // `has_output_sampling_constants` is true):
  std::uint32_t output_block_width = 0;
  std::uint32_t output_topk_cap = 0;
  // Attention specialization constants (when `has_attention_constants` is
  // true):
  std::uint32_t attn_num_q_heads = 0;
  std::uint32_t attn_num_kv_heads = 0;
  std::uint32_t attn_head_dim = 0;
  std::uint32_t attn_rope_dim = 0;
  std::uint32_t attn_rope_freq_dim = 0;
  std::uint32_t attn_q_norm_kind = 0;
  std::uint32_t attn_k_norm_kind = 0;
  std::uint32_t attn_v_norm_kind = 0;
  std::uint32_t attn_kv_encoding = kAttnKvEncBF16;
  std::uint32_t attn_page_tokens = 16;
  std::uint32_t attn_queries_per_simd = 1;
  std::uint64_t required_threadgroup_memory_bytes = 0;
  bool multiple_of_execution_width = true;
};

enum class DispatchStepKind : std::uint8_t {
  kEmbeddingGather = 0,
  kRmsNorm = 1,
  kFusedEmbeddingRmsNorm = 2,
  kDenseLinear = 3,
  kSwiGluActivation = 4,
  kAttentionPrep = 5,
  kAttentionCore = 6,
  kResidualAdd = 7,
  kFusedResidualRmsNorm = 8,
};

enum class StepBufferSlot : std::uint8_t {
  kNone = 0,
  kResidualOut = 1,
  kNormOut = 2,
  kPrimaryOut = 3,
  kSecondaryOut = 4,
  kExternalInput = 5,
  kGatheredInput = 6,
  kAttnQkvScratch = 7,
  kAttnQScratch = 8,
  kAttnOutScratch = 9,
  kResidualA = 10,
  kResidualB = 11,
  kAttnBranchOut = 12,
  kFfnBranchOut = 13,
  kGateUpScratch = 14,
  kFfnActScratch = 15,
};

struct AttentionProgramMeta {
  bool enabled = false;
  std::uint32_t layer_index = 0;
  std::uint32_t num_q_heads = 0;
  std::uint32_t num_kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t rope_freq_dim = 0;
  std::uint32_t q_norm_kind = kAttnNormNone;
  std::uint32_t k_norm_kind = kAttnNormNone;
  std::uint32_t v_norm_kind = kAttnNormNone;
  float attention_scale = 0.0F;
  float q_norm_eps = 0.0F;
  float k_norm_eps = 0.0F;
  float v_norm_eps = 0.0F;
  float rope_theta = 0.0F;
  std::uint32_t sliding_window = 0;
  std::uint32_t page_tokens = 16;
  Encoding kv_encoding = Encoding::kBF16;
  runtime::CacheStorageAccess kv_access =
      runtime::CacheStorageAccess::kPrivateGpu;
  bool value_reuses_key_projection = false;
  bool is_kv_producer = true;
  std::uint32_t kv_state_id = 0;
  std::uint32_t kv_owner_id = 0;
  std::uint32_t q_norm_binding_index = UINT32_MAX;
  std::uint32_t k_norm_binding_index = UINT32_MAX;
  std::uint32_t max_sequences = 1;
  std::uint32_t max_decode_tokens = 1;
  std::uint32_t max_context_tokens = 0;
  std::uint32_t max_pages_per_seq = 0;
  AttentionDecodeMode decode_mode = AttentionDecodeMode::kDefault;
  std::uint32_t decode_queries_per_simd = 1;
  std::uint32_t max_split_kv_partitions = 1;
  std::uint32_t split_kv_min_context = 0;
  std::uint32_t split_kv_max_active_rows = 0;
  bool share_output_buffer = false;

  std::uint32_t cow_copy_pipeline_id = UINT32_MAX;
  std::uint32_t prep_fused_pipeline_id = UINT32_MAX;
  std::uint32_t prep_norm_pipeline_id = UINT32_MAX;
  std::uint32_t prep_rope_pipeline_id = UINT32_MAX;
  std::uint32_t prep_kv_write_pipeline_id = UINT32_MAX;
  std::uint32_t prefill_pipeline_id = UINT32_MAX;
  std::uint32_t prefill_tile_q = 4;
  std::uint32_t decode_single_pipeline_id = UINT32_MAX;
  std::uint32_t decode_split_pipeline_id = UINT32_MAX;
  std::uint32_t decode_merge_pipeline_id = UINT32_MAX;

  // Prefill-phase working and staging buffers (bound by `prefill_schedule`).
  std::vector<std::uint32_t> qkv_scratch_buffer_ids;
  std::vector<std::uint32_t> q_scratch_buffer_ids;
  std::vector<std::uint32_t> k_tmp_buffer_ids;
  std::vector<std::uint32_t> v_tmp_buffer_ids;
  std::vector<std::uint32_t> attn_out_buffer_ids;
  std::vector<std::uint32_t> attn_meta_buffer_ids;

  // Decode-phase working, split-KV, and staging buffers (bound by
  // `decode_schedule`). Split-KV buffers exist ONLY in decode.
  std::vector<std::uint32_t> decode_residual_buffer_ids;
  std::vector<std::uint32_t> decode_norm_out_buffer_ids;
  std::vector<std::uint32_t> decode_primary_out_buffer_ids;
  std::vector<std::uint32_t> decode_qkv_scratch_buffer_ids;
  std::vector<std::uint32_t> decode_q_scratch_buffer_ids;
  std::vector<std::uint32_t> decode_k_tmp_buffer_ids;
  std::vector<std::uint32_t> decode_v_tmp_buffer_ids;
  std::vector<std::uint32_t> decode_attn_out_buffer_ids;
  std::vector<std::uint32_t> split_ms_buffer_ids;
  std::vector<std::uint32_t> split_v_buffer_ids;
  std::vector<std::uint32_t> decode_params_buffer_ids;
  std::vector<std::uint32_t> decode_token_ids_buffer_ids;
  std::vector<std::uint32_t> decode_gathered_input_buffer_ids;
  std::vector<std::uint32_t> decode_attn_meta_buffer_ids;

  std::uint32_t page_table_buffer_id = 0;
};

struct DecoderLayerProgramMeta {
  std::uint32_t layer_index = 0;
  std::uint32_t num_q_heads = 0;
  std::uint32_t num_kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t rope_freq_dim = 0;
  std::uint32_t q_norm_kind = kAttnNormNone;
  std::uint32_t k_norm_kind = kAttnNormNone;
  std::uint32_t v_norm_kind = kAttnNormNone;
  float attention_scale = 0.0F;
  float q_norm_eps = 0.0F;
  float k_norm_eps = 0.0F;
  float v_norm_eps = 0.0F;
  float rope_theta = 0.0F;
  std::uint32_t sliding_window = 0;
  bool value_reuses_key_projection = false;
  bool is_kv_producer = true;
  std::uint32_t kv_state_id = 0;
  std::uint32_t kv_owner_id = 0;
  std::uint32_t q_norm_binding_index = UINT32_MAX;
  std::uint32_t k_norm_binding_index = UINT32_MAX;
  std::uint32_t input_norm_binding_index = UINT32_MAX;
  float input_norm_eps = 0.0F;
  std::uint32_t ffn_norm_binding_index = UINT32_MAX;
  float ffn_norm_eps = 0.0F;
  std::uint32_t ffn_dim = 0;
  std::uint32_t decode_queries_per_simd = 1;
  std::uint32_t max_split_kv_partitions = 1;
  std::uint32_t split_kv_min_context = 0;
  std::uint32_t split_kv_max_active_rows = 0;
  std::uint32_t prep_fused_pipeline_id = UINT32_MAX;
  std::uint32_t prep_norm_pipeline_id = UINT32_MAX;
  std::uint32_t prep_rope_pipeline_id = UINT32_MAX;
  std::uint32_t prep_kv_write_pipeline_id = UINT32_MAX;
  std::uint32_t prefill_pipeline_id = UINT32_MAX;
  std::uint32_t prefill_tile_q = 4;
  std::uint32_t decode_single_pipeline_id = UINT32_MAX;
  std::uint32_t decode_split_pipeline_id = UINT32_MAX;
  std::uint32_t decode_merge_pipeline_id = UINT32_MAX;
};

struct DecoderProgramMeta {
  bool enabled = false;
  std::uint32_t layer_count = 0;
  DecoderResidualMode requested_residual_mode = DecoderResidualMode::kDefault;
  DecoderResidualMode resolved_residual_mode = DecoderResidualMode::kStandalone;
  std::uint32_t layers_per_command_buffer = 0;
  std::uint32_t command_buffers_per_slot = 1;
  std::uint32_t page_tokens = 16;
  Encoding kv_encoding = Encoding::kBF16;
  runtime::CacheStorageAccess kv_access =
      runtime::CacheStorageAccess::kPrivateGpu;
  std::uint32_t max_sequences = 1;
  std::uint32_t max_decode_tokens = 1;
  std::uint32_t max_context_tokens = 0;
  std::uint32_t max_pages_per_seq = 0;
  std::uint32_t page_table_views_per_sequence = 1;
  std::uint32_t physical_group_count = 1;
  AttentionDecodeMode decode_mode = AttentionDecodeMode::kDefault;
  bool share_output_buffer = false;
  bool separate_primary_output_buffer = false;
  std::uint32_t cow_copy_pipeline_id = UINT32_MAX;
  std::uint32_t max_qkv_dim = 0;
  std::uint32_t max_q_dim = 0;
  std::uint32_t max_kv_dim = 0;
  std::uint32_t max_ffn_dim = 0;
  std::uint32_t diagnostic_capture_layer = UINT32_MAX;

  std::vector<DecoderLayerProgramMeta> layers;

  // Reusable per-slot prefill working buffers (shared across all layers;
  // `residual_a` = `program.residual_buffer_ids`, `norm_out` =
  // `program.norm_out_buffer_ids`, `primary_out` =
  // `program.primary_out_buffer_ids`).
  std::vector<std::uint32_t> residual_b_buffer_ids;
  std::vector<std::uint32_t> qkv_scratch_buffer_ids;
  std::vector<std::uint32_t> q_scratch_buffer_ids;
  std::vector<std::uint32_t> k_tmp_buffer_ids;
  std::vector<std::uint32_t> v_tmp_buffer_ids;
  std::vector<std::uint32_t> attn_out_buffer_ids;
  std::vector<std::uint32_t> attn_branch_out_buffer_ids;
  std::vector<std::uint32_t> gate_up_scratch_buffer_ids;
  std::vector<std::uint32_t> ffn_act_scratch_buffer_ids;
  std::vector<std::uint32_t> ffn_branch_out_buffer_ids;
  std::vector<std::uint32_t> attn_meta_buffer_ids;

  // Reusable per-slot decode working, split-KV, and staging buffers.
  std::vector<std::uint32_t> decode_residual_a_buffer_ids;
  std::vector<std::uint32_t> decode_residual_b_buffer_ids;
  std::vector<std::uint32_t> decode_norm_out_buffer_ids;
  std::vector<std::uint32_t> decode_primary_out_buffer_ids;
  std::vector<std::uint32_t> decode_qkv_scratch_buffer_ids;
  std::vector<std::uint32_t> decode_q_scratch_buffer_ids;
  std::vector<std::uint32_t> decode_k_tmp_buffer_ids;
  std::vector<std::uint32_t> decode_v_tmp_buffer_ids;
  std::vector<std::uint32_t> decode_attn_out_buffer_ids;
  std::vector<std::uint32_t> decode_attn_branch_out_buffer_ids;
  std::vector<std::uint32_t> decode_gate_up_scratch_buffer_ids;
  std::vector<std::uint32_t> decode_ffn_act_scratch_buffer_ids;
  std::vector<std::uint32_t> decode_ffn_branch_out_buffer_ids;
  std::vector<std::uint32_t> split_ms_buffer_ids;
  std::vector<std::uint32_t> split_v_buffer_ids;
  std::vector<std::uint32_t> decode_params_buffer_ids;
  std::vector<std::uint32_t> decode_token_ids_buffer_ids;
  std::vector<std::uint32_t> decode_attn_meta_buffer_ids;

  // Optional diagnostic-only per-slot probe capture buffers (CPU-visible,
  // budgeted in `ScratchLayoutPlan`, populated ONLY when
  // `diagnostic_capture_layer < layer_count` in `METALLM_DIAGNOSTICS` builds).
  std::vector<std::uint32_t> diag_layer_in_buffer_ids;
  std::vector<std::uint32_t> diag_layer_in_norm_buffer_ids;
  std::vector<std::uint32_t> diag_layer_post_attn_res_buffer_ids;
  std::vector<std::uint32_t> diag_layer_ffn_norm_buffer_ids;
  std::vector<std::uint32_t> diag_layer_out_buffer_ids;
  std::vector<std::uint32_t> diag_next_in_norm_buffer_ids;
  std::vector<std::uint32_t> decode_diag_layer_in_buffer_ids;
  std::vector<std::uint32_t> decode_diag_layer_in_norm_buffer_ids;
  std::vector<std::uint32_t> decode_diag_layer_post_attn_res_buffer_ids;
  std::vector<std::uint32_t> decode_diag_layer_ffn_norm_buffer_ids;
  std::vector<std::uint32_t> decode_diag_layer_out_buffer_ids;
  std::vector<std::uint32_t> decode_diag_next_in_norm_buffer_ids;

  std::uint32_t page_table_buffer_id = 0;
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

struct OutputHeadProgramMeta {
  bool enabled = false;
  OutputNormMode requested_norm_mode = OutputNormMode::kDefault;
  OutputNormMode resolved_norm_mode = OutputNormMode::kStandalone;
  SamplingKernelMode requested_sampling_mode = SamplingKernelMode::kDefault;
  SamplingKernelMode resolved_sampling_mode = SamplingKernelMode::kGeneralOnly;
  std::uint32_t topk_small_cap = 0;
  std::uint32_t topk_small_block_width = 0;
  std::uint32_t topk_large_cap = 0;
  std::uint32_t topk_large_block_width = 0;
  std::uint32_t output_norm_binding_index = UINT32_MAX;
  std::uint32_t output_head_binding_index = UINT32_MAX;
  bool output_head_tied_to_embed = false;
  float output_norm_eps = 0.0F;
  std::uint32_t output_norm_op_id = 0;
  std::uint32_t output_head_op_id = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t max_prediction_rows = 1;
  std::uint32_t handoff_slot_count = 1;
  std::uint32_t logits_stride_elems = 0;
  std::uint32_t pair_scratch_stride_pairs = 0;
  std::uint64_t pair_scratch_total_pairs = 0;
  bool enable_retained_logits = true;
  bool capture_logits = false;
  bool decode_lookahead_enabled = false;
  std::uint32_t selected_id_slot_count = 0;

  // Specialized output/sampling pipeline IDs:
  std::uint32_t final_rmsnorm_decode_pipeline_id = UINT32_MAX;
  std::uint32_t final_fused_res_norm_decode_pipeline_id = UINT32_MAX;
  std::uint32_t final_rmsnorm_selected_pipeline_id = UINT32_MAX;
  std::uint32_t final_fused_res_norm_selected_pipeline_id = UINT32_MAX;
  std::uint32_t handoff_gather_pipeline_id = UINT32_MAX;
  std::uint32_t copy_retained_logits_pipeline_id = UINT32_MAX;
  std::uint32_t sample_argmax_tile_pipeline_id = UINT32_MAX;
  std::uint32_t sample_argmax_final_pipeline_id = UINT32_MAX;
  std::uint32_t sample_topk20_tile_pipeline_id = UINT32_MAX;
  std::uint32_t sample_topk20_merge_pipeline_id = UINT32_MAX;
  std::uint32_t sample_block_max_128_pipeline_id = UINT32_MAX;
  std::uint32_t sample_block_gather_20_128_pipeline_id = UINT32_MAX;
  std::uint32_t sample_topk20_draw_pipeline_id = UINT32_MAX;
  std::uint32_t sample_topk64_tile_pipeline_id = UINT32_MAX;
  std::uint32_t sample_topk64_merge_pipeline_id = UINT32_MAX;
  std::uint32_t sample_block_max_256_pipeline_id = UINT32_MAX;
  std::uint32_t sample_block_gather_64_256_pipeline_id = UINT32_MAX;
  std::uint32_t sample_topk64_draw_pipeline_id = UINT32_MAX;
  std::uint32_t sample_general_pipeline_id = UINT32_MAX;

  std::vector<RowRangeVariant> vocab_row_ranges;

  // Planned `ExecutionPhase::kHandoff` / `kOutputHandoff` final normalized row
  // buffers (`handoff_slot_count`).
  std::vector<std::uint32_t> handoff_row_buffer_ids;

  // Planned `ExecutionPhase::kProjectAndSample` per-in-flight working/result
  // buffers (`max_in_flight_submissions`).
  std::vector<std::uint32_t> compact_input_buffer_ids;
  std::vector<std::uint32_t> logits_buffer_ids;
  std::vector<std::uint32_t> pair_scratch_a_buffer_ids;
  std::vector<std::uint32_t> pair_scratch_b_buffer_ids;
  std::vector<std::uint32_t> result_tokens_buffer_ids;

  // Planned `ExecutionPhase::kProjectAndSample` per-command-slot shared staging
  // buffers (`command_slots`).
  std::vector<std::uint32_t> sample_params_buffer_ids;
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

  // Multi-layer decoder step metadata:
  std::uint32_t layer_index = 0;
  std::uint32_t norm_binding_index = UINT32_MAX;
  float norm_epsilon = 0.0F;
  StepBufferSlot residual_slot = StepBufferSlot::kNone;
  StepBufferSlot secondary_output_slot = StepBufferSlot::kNone;
  bool add_residual = false;
  std::uint32_t command_buffer_group = 0;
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
  AttentionProgramMeta attention;
  DecoderProgramMeta decoder;
  OutputHeadProgramMeta output_head;
};

// Exact dispatch, parameter-slice, command-buffer, and CoW metadata capacities
// derived from a prepared `MetalDispatchProgram` (replaces any fixed magic
// dispatch cap).
struct ProgramDispatchCapacities {
  std::uint32_t max_encoded_dispatches = 1;
  std::uint32_t max_params_slices = 1;
  std::uint64_t params_buffer_bytes = kParamsSliceBytes;
  std::uint32_t command_buffers_per_slot = 1;
  std::uint32_t max_cow_copies = 0;
  std::uint32_t cow_planes_per_copy = 0;
  std::uint64_t cow_meta_bytes = 0;
  // Output head & GPU sampling staging/dispatch bounds (0 unless
  // `output_head.enabled`).
  std::uint32_t max_output_dispatches = 0;
  std::uint32_t max_sample_params_slices = 0;
  std::uint64_t sample_params_buffer_bytes = 0;
  std::uint64_t sample_norm_targets_offset = 0;
  std::uint64_t sample_gather_sources_offset = 0;
  std::uint64_t sample_copy_pairs_offset = 0;
  std::uint64_t sample_row_descs_offset = 0;
  std::uint64_t sample_dispatch_params_offset = 0;
};

Result<ProgramDispatchCapacities> compute_program_dispatch_capacities(
    const MetalDispatchProgram& program);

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

std::vector<std::uint64_t> query_attention_runner_allocator_sizes(
    const AttentionSegmentRunner& runner);

std::vector<std::uint64_t> query_decoder_runner_allocator_sizes(
    const DecoderStackRunner& runner);

std::vector<std::uint64_t> query_prediction_runner_allocator_sizes(
    const MetalPredictionRunner& runner);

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
