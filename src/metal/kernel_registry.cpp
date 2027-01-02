#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/errors.hpp"
#include "core/sha256.hpp"
#include "metal/metal_internal.hpp"

namespace metallm::metal {

std::string_view kernel_selection_mode_name(KernelSelectionMode mode) noexcept {
  switch (mode) {
    case KernelSelectionMode::kDefault:
      return "default";
    case KernelSelectionMode::kFused:
      return "fused";
    case KernelSelectionMode::kStandalone:
      return "standalone";
  }
  return "default";
}

std::string_view execution_scope_name(ExecutionScope scope) noexcept {
  switch (scope) {
    case ExecutionScope::kFullModel:
      return "full-model";
    case ExecutionScope::kAttentionLayer:
      return "attention-layer";
    case ExecutionScope::kEmbeddingToAttentionLayer:
      return "embedding-to-attention-layer";
    case ExecutionScope::kDecoderStack:
      return "decoder-stack";
  }
  return "full-model";
}

std::string_view decoder_residual_mode_name(DecoderResidualMode mode) noexcept {
  switch (mode) {
    case DecoderResidualMode::kDefault:
      return "default";
    case DecoderResidualMode::kStandalone:
      return "standalone";
    case DecoderResidualMode::kFusedResidualRmsNorm:
      return "fused-residual-rmsnorm";
    case DecoderResidualMode::kFusedProjectionResidual:
      return "fused-projection-residual";
  }
  return "default";
}

std::string_view attention_decode_mode_name(AttentionDecodeMode mode) noexcept {
  switch (mode) {
    case AttentionDecodeMode::kDefault:
      return "default";
    case AttentionDecodeMode::kSinglePass:
      return "single-pass";
    case AttentionDecodeMode::kSplitKv:
      return "split-kv";
  }
  return "default";
}

std::string_view output_norm_mode_name(OutputNormMode mode) noexcept {
  switch (mode) {
    case OutputNormMode::kDefault:
      return "default";
    case OutputNormMode::kStandalone:
      return "standalone";
    case OutputNormMode::kFusedFinalResidualRmsNorm:
      return "fused-final-residual-rmsnorm";
  }
  return "default";
}

std::string_view sampling_kernel_mode_name(SamplingKernelMode mode) noexcept {
  switch (mode) {
    case SamplingKernelMode::kDefault:
      return "default";
    case SamplingKernelMode::kGeneralOnly:
      return "general-only";
  }
  return "default";
}

Result<void> check_metal4_device_support(
    const runtime::DeviceCapabilities& device) {
  if (device.os_major_version < 26U ||
      (device.os_major_version == 26U && device.os_minor_version < 1U)) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "Metal 4 inference requires macOS 26.1 or later (reported " +
            std::to_string(device.os_major_version) + "." +
            std::to_string(device.os_minor_version) + ")");
  }
  if (!device.supports_metal4) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "Metal 4 inference requires a device reporting Metal4 GPU family "
        "support");
  }
  int highest_apple_family = 0;
  for (const int fam : device.apple_families) {
    highest_apple_family = std::max(highest_apple_family, fam);
  }
  if (highest_apple_family < 9) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "Metal 4 inference requires Apple9 (M3/M4) or newer GPU family "
        "(highest reported Apple family: " +
            std::to_string(highest_apple_family) + ")");
  }
  if (device.max_threadgroup_memory_length < 256U ||
      device.max_threads_per_threadgroup_x < 128U) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "Metal device compute threadgroup limits are below kernel minimums");
  }
  return {};
}

namespace detail {

namespace {

constexpr std::uint64_t kRmsNormThreadgroupMemoryBytes =
    32ULL * sizeof(float) + sizeof(float);
constexpr std::uint64_t kAttnPrepFusedTgBytes =
    512ULL * sizeof(float) + 32ULL * sizeof(float);
constexpr std::uint64_t kAttnPrefillTiledD128TgBytes =
    16ULL * 128ULL * 2ULL * 2ULL + 16ULL * sizeof(std::uint64_t) * 2ULL;
constexpr std::uint64_t kAttnDecodeGeneralTgBytes =
    4ULL * 512ULL * sizeof(float) + 16ULL * sizeof(float);
constexpr std::uint64_t kAttnDecodeD128TgBytes =
    8ULL * 128ULL * sizeof(float) + 16ULL * sizeof(float);
constexpr std::uint64_t kAttnSplitD128TgBytes =
    4ULL * 128ULL * sizeof(float) + 16ULL * sizeof(float);
constexpr std::uint64_t kSampleArgmaxFinalTgBytes =
    32ULL * (sizeof(float) + sizeof(std::uint32_t));
constexpr std::uint64_t kSampleGeneralTgBytes =
    256ULL * 2ULL * sizeof(std::uint32_t) +
    32ULL * (sizeof(float) + sizeof(std::uint32_t)) +
    8ULL * sizeof(std::uint32_t) + 4ULL * sizeof(float);

constexpr auto kRegistryEntries = std::to_array<KernelEntry>({
    // Embedding & pre-attention RMSNorm kernels.
    KernelEntry{
        .entry_point = "qwen3_embedding_gather_bf16",
        .pattern = KernelOpPattern::kTokenEmbeddingGather,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "qwen3_rmsnorm_bf16",
        .pattern = KernelOpPattern::kPreAttentionRmsNorm,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "qwen3_fused_embedding_rmsnorm_bf16",
        .pattern = KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 4096,
        .hidden_alignment = 4,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },

    // General tail-safe BF16 dense projection covering any `kInputDim >= 1`.
    KernelEntry{
        .entry_point = "linear_bf16_general",
        .pattern = KernelOpPattern::kDenseLinearGeneral,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },

    // Reusable dense BF16 linear vector reductions (4 SIMD groups = 4 cols/TG).
    KernelEntry{
        .entry_point = "linear_bf16_vec1",
        .pattern = KernelOpPattern::kDenseLinearVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 1,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "linear_bf16_vec4",
        .pattern = KernelOpPattern::kDenseLinearVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 4,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "linear_bf16_vec8",
        .pattern = KernelOpPattern::kDenseLinearVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 8,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },

    // Reusable dense BF16 split-K vector reductions (4 SIMD groups = 1 col/TG).
    KernelEntry{
        .entry_point = "linear_bf16_splitk_vec1",
        .pattern = KernelOpPattern::kDenseLinearSplitKVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 4ULL * sizeof(float),
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "linear_bf16_splitk_vec4",
        .pattern = KernelOpPattern::kDenseLinearSplitKVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 4,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 16ULL * sizeof(float),
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "linear_bf16_splitk_vec8",
        .pattern = KernelOpPattern::kDenseLinearSplitKVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 8,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 32ULL * sizeof(float),
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },

    // Fused Gate/Up + SwiGLU vector reductions.
    KernelEntry{
        .entry_point = "linear_bf16_fused_swiglu_vec1",
        .pattern = KernelOpPattern::kFusedGateUpSwiGluVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 1,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "linear_bf16_fused_swiglu_vec4",
        .pattern = KernelOpPattern::kFusedGateUpSwiGluVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 4,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "linear_bf16_fused_swiglu_vec8",
        .pattern = KernelOpPattern::kFusedGateUpSwiGluVector,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 4,
        .max_hidden_size = 65536,
        .hidden_alignment = 4,
        .tile_m = 8,
        .tile_n = 4,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },

    // Reusable Metal 4 BF16 TensorOps GEMM kernels (FP32 accumulation).
    KernelEntry{
        .entry_point = "linear_bf16_to_8x32",
        .pattern = KernelOpPattern::kDenseLinearTensorOps,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 16,
        .max_hidden_size = 65536,
        .hidden_alignment = 8,
        .tile_m = 8,
        .tile_n = 32,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = true,
    },
    KernelEntry{
        .entry_point = "linear_bf16_to_16x32",
        .pattern = KernelOpPattern::kDenseLinearTensorOps,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 16,
        .max_hidden_size = 65536,
        .hidden_alignment = 8,
        .tile_m = 16,
        .tile_n = 32,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = true,
    },
    KernelEntry{
        .entry_point = "linear_bf16_to_32x32",
        .pattern = KernelOpPattern::kDenseLinearTensorOps,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 16,
        .max_hidden_size = 65536,
        .hidden_alignment = 8,
        .tile_m = 32,
        .tile_n = 32,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = true,
    },
    KernelEntry{
        .entry_point = "linear_bf16_to_64x64",
        .pattern = KernelOpPattern::kDenseLinearTensorOps,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 16,
        .max_hidden_size = 65536,
        .hidden_alignment = 8,
        .tile_m = 64,
        .tile_n = 64,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = true,
    },

    // Fused Gate/Up + SwiGLU TensorOps kernels.
    KernelEntry{
        .entry_point = "linear_bf16_fused_swiglu_to_16x32",
        .pattern = KernelOpPattern::kFusedGateUpSwiGluTensorOps,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 16,
        .max_hidden_size = 65536,
        .hidden_alignment = 8,
        .tile_m = 16,
        .tile_n = 32,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = true,
    },
    KernelEntry{
        .entry_point = "linear_bf16_fused_swiglu_to_32x32",
        .pattern = KernelOpPattern::kFusedGateUpSwiGluTensorOps,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 16,
        .max_hidden_size = 65536,
        .hidden_alignment = 8,
        .tile_m = 32,
        .tile_n = 32,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = true,
    },

    // Standalone SwiGLU activation and selected-row gather.
    KernelEntry{
        .entry_point = "swiglu_bf16_act",
        .pattern = KernelOpPattern::kSwiGluActivation,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 256,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "gather_rows_bf16",
        .pattern = KernelOpPattern::kGatherRows,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = true,
        .uses_tensor_ops = false,
    },

    // Shared Metal 4 paged attention kernels (standalone preparation, fused
    // preparation, general and tiled prefill, single-pass and split-KV decode,
    // stable GPU split merge, and CoW partial-page tail copy).
    KernelEntry{
        .entry_point = "attn_head_rmsnorm_bf16",
        .pattern = KernelOpPattern::kAttentionHeadRmsNorm,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 4096,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_rope_bf16",
        .pattern = KernelOpPattern::kAttentionRope,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 4096,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 64,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_kv_write_paged",
        .pattern = KernelOpPattern::kAttentionKvWritePaged,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 4096,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_prep_fused",
        .pattern = KernelOpPattern::kAttentionPrepFused,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 512,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = kAttnPrepFusedTgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_prefill_paged_general",
        .pattern = KernelOpPattern::kAttentionPrefillGeneral,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 512,
        .hidden_alignment = 2,
        .tile_m = 4,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_prefill_paged_tiled_d128",
        .pattern = KernelOpPattern::kAttentionPrefillTiled,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 128,
        .hidden_alignment = 2,
        .tile_m = 8,
        .tile_n = 16,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kAttnPrefillTiledD128TgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_decode_single_pass_general",
        .pattern = KernelOpPattern::kAttentionDecodeSinglePassGeneral,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 512,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = kAttnDecodeGeneralTgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_decode_single_pass_d128",
        .pattern = KernelOpPattern::kAttentionDecodeSinglePassGrouped,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 128,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kAttnDecodeD128TgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_decode_split_kv_general",
        .pattern = KernelOpPattern::kAttentionDecodeSplitKvGeneral,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 512,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = kAttnDecodeGeneralTgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_decode_split_kv_d128",
        .pattern = KernelOpPattern::kAttentionDecodeSplitKvGrouped,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 128,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = kAttnSplitD128TgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "attn_decode_split_merge_16_d128",
        .pattern = KernelOpPattern::kAttentionDecodeSplitMerge16,
        .min_hidden_size = 128,
        .max_hidden_size = 128,
        .default_threads_per_group = 128,
    },
    KernelEntry{
        .entry_point = "attn_decode_split_merge",
        .pattern = KernelOpPattern::kAttentionDecodeSplitMerge,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 2,
        .max_hidden_size = 512,
        .hidden_alignment = 2,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "cache_copy_partial_page_rows",
        .pattern = KernelOpPattern::kCachePartialPageCopy,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },

    // Dense decoder residual addition and fused residual + RMSNorm kernels.
    KernelEntry{
        .entry_point = "decoder_residual_add_bf16",
        .pattern = KernelOpPattern::kDecoderResidualAdd,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "decoder_fused_residual_rmsnorm_bf16",
        .pattern = KernelOpPattern::kFusedResidualRmsNorm,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 4096,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },

    // Full-model output normalization, handoff compaction, retained logits
    // copy, and GPU token selection kernels (`output_sampling.metal`).
    KernelEntry{
        .entry_point = "output_rmsnorm_selected_rows_bf16",
        .pattern = KernelOpPattern::kOutputRmsNormSelected,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "output_fused_residual_rmsnorm_selected_rows_bf16",
        .pattern = KernelOpPattern::kOutputFusedResidualRmsNormSelected,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 4096,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "output_gather_handoff_rows_bf16",
        .pattern = KernelOpPattern::kOutputGatherHandoffRows,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = false,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "output_copy_retained_logits_f32",
        .pattern = KernelOpPattern::kOutputCopyRetainedLogits,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 256,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_argmax_tile_256",
        .pattern = KernelOpPattern::kSampleArgmaxTile,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 256,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_argmax_final",
        .pattern = KernelOpPattern::kSampleArgmaxFinal,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kSampleArgmaxFinalTgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_topk_tile_256",
        .pattern = KernelOpPattern::kSampleTopkTile,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 256,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_block_max",
        .pattern = KernelOpPattern::kSampleBlockMax,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 128,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_topk_merge_256",
        .pattern = KernelOpPattern::kSampleTopkMerge,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 256,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_block_gather_select",
        .pattern = KernelOpPattern::kSampleBlockGatherSelect,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 256,
        .default_threads_per_group = 128,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_topk_nucleus_draw",
        .pattern = KernelOpPattern::kSampleTopkNucleusDraw,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 32,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
    KernelEntry{
        .entry_point = "sample_general_row",
        .pattern = KernelOpPattern::kSampleGeneralRow,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kF32,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 16777216,
        .hidden_alignment = 1,
        .tile_m = 1,
        .tile_n = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kSampleGeneralTgBytes,
        .preserves_residual_output = true,
        .supports_f32_output = true,
        .supports_row_indices = false,
        .uses_tensor_ops = false,
    },
});

struct PolicyBand {
  std::uint32_t min_rows = 1;
  std::uint32_t max_rows = UINT32_MAX;
  std::string_view entry_point;
};

bool is_m3_max_device(const runtime::DeviceCapabilities& device) noexcept {
  return device.supports_metal4 &&
         device.name.find("M3 Max") != std::string::npos;
}

Result<std::vector<SelectedLinearRange>> materialize_bands(
    std::span<const PolicyBand> bands, std::uint32_t k_dim, std::uint32_t n_dim,
    std::uint32_t max_rows, Encoding output_encoding, bool use_row_indices,
    const runtime::DeviceCapabilities& device) {
  std::vector<SelectedLinearRange> out;
  for (const PolicyBand& b : bands) {
    if (b.min_rows > max_rows) {
      break;
    }
    const std::uint32_t hi = std::min(b.max_rows, max_rows);
    if (hi < b.min_rows) {
      continue;
    }
    const KernelEntry* entry = find_linear_kernel_by_name(
        b.entry_point, k_dim, n_dim, output_encoding, false, device);
    if (entry == nullptr) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kUnsupported,
          "selected Metal 4 linear kernel '" + std::string(b.entry_point) +
              "' does not satisfy device or geometry limits for K=" +
              std::to_string(k_dim) + ", N=" + std::to_string(n_dim));
    }
    const bool direct_row_indices =
        use_row_indices && entry->supports_row_indices;
    if (!out.empty() && out.back().kernel == entry &&
        out.back().uses_row_indices == direct_row_indices &&
        out.back().max_rows + 1U == b.min_rows) {
      out.back().max_rows = hi;
    } else {
      out.push_back(SelectedLinearRange{
          .min_rows = b.min_rows,
          .max_rows = hi,
          .kernel = entry,
          .uses_row_indices = direct_row_indices,
      });
    }
  }
  if (out.empty() || out.front().min_rows != 1U ||
      out.back().max_rows != max_rows) {
    return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                          "selected Metal 4 linear row ranges do not cover "
                          "[1, " +
                              std::to_string(max_rows) + "]");
  }
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (out[i].min_rows != out[i - 1].max_rows + 1U) {
      return internal::fail(Stage::kPlanning, ErrorCode::kInconsistent,
                            "selected Metal 4 linear row ranges have gaps or "
                            "overlaps");
    }
  }
  return out;
}

}  // namespace

std::string_view embedded_metallib_sha256() {
  static const std::string kDigest = [] {
    const auto bytes = embedded_metallib_bytes();
    return internal::to_hex(internal::sha256(bytes));
  }();
  return kDigest;
}

std::span<const KernelEntry> kernel_registry() noexcept {
  return kRegistryEntries;
}

std::uint32_t choose_threads_per_group(
    const KernelEntry& entry, std::uint64_t hidden_size,
    const runtime::DeviceCapabilities& device) noexcept {
  std::uint32_t tg = entry.default_threads_per_group;
  if (device.max_threads_per_threadgroup_x > 0 &&
      tg > device.max_threads_per_threadgroup_x) {
    tg = device.max_threads_per_threadgroup_x;
  }
  if (tg > 32U) {
    tg = (tg / 32U) * 32U;
  }
  if (tg < 32U) {
    tg = 32U;
  }
  if ((entry.pattern ==
           KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm ||
       entry.pattern == KernelOpPattern::kFusedResidualRmsNorm ||
       entry.pattern == KernelOpPattern::kOutputFusedResidualRmsNormSelected) &&
      hidden_size > static_cast<std::uint64_t>(tg) * 16ULL) {
    return 0;
  }
  // Linear vector, TensorOps, attention, and 4-SIMD sampling kernels require
  // at least 128 threads/TG.
  if ((entry.pattern == KernelOpPattern::kDenseLinearGeneral ||
       entry.pattern == KernelOpPattern::kDenseLinearVector ||
       entry.pattern == KernelOpPattern::kDenseLinearSplitKVector ||
       entry.pattern == KernelOpPattern::kDenseLinearTensorOps ||
       entry.pattern == KernelOpPattern::kFusedGateUpSwiGluVector ||
       entry.pattern == KernelOpPattern::kFusedGateUpSwiGluTensorOps ||
       entry.pattern == KernelOpPattern::kAttentionPrefillGeneral ||
       entry.pattern == KernelOpPattern::kAttentionDecodeSinglePassGeneral ||
       entry.pattern == KernelOpPattern::kAttentionDecodeSplitKvGeneral ||
       entry.pattern == KernelOpPattern::kAttentionDecodeSplitKvGrouped ||
       entry.pattern == KernelOpPattern::kAttentionDecodeSplitMerge16 ||
       entry.pattern == KernelOpPattern::kSampleArgmaxTile ||
       entry.pattern == KernelOpPattern::kSampleTopkTile ||
       entry.pattern == KernelOpPattern::kSampleBlockMax ||
       entry.pattern == KernelOpPattern::kSampleTopkMerge ||
       entry.pattern == KernelOpPattern::kSampleBlockGatherSelect) &&
      tg < 128U) {
    return 0;
  }
  if (entry.pattern == KernelOpPattern::kAttentionPrefillTiled && tg < 256U) {
    return 0;
  }
  return tg;
}

const KernelEntry* find_matching_kernel(
    const KernelMatchQuery& query,
    const runtime::DeviceCapabilities& device) noexcept {
  for (const KernelEntry& entry : kRegistryEntries) {
    if (entry.pattern != query.pattern) {
      continue;
    }
    if (entry.weight_encoding != query.weight_encoding) {
      continue;
    }
    const bool out_ok =
        (query.output_encoding == entry.output_encoding) ||
        (query.output_encoding == Encoding::kF32 && entry.supports_f32_output);
    if (!out_ok) {
      continue;
    }
    if (query.hidden_size < entry.min_hidden_size ||
        query.hidden_size > entry.max_hidden_size ||
        (query.hidden_size % entry.hidden_alignment) != 0) {
      continue;
    }
    if (device.max_threadgroup_memory_length > 0 &&
        entry.required_threadgroup_memory_bytes >
            device.max_threadgroup_memory_length) {
      continue;
    }
    if (choose_threads_per_group(entry, query.hidden_size, device) == 0) {
      continue;
    }
    return &entry;
  }
  return nullptr;
}

const KernelEntry* find_linear_kernel_by_name(
    std::string_view entry_point, std::uint32_t k_dim, std::uint32_t n_dim,
    Encoding output_encoding, bool use_row_indices,
    const runtime::DeviceCapabilities& device) noexcept {
  if (k_dim == 0 || n_dim == 0) {
    return nullptr;
  }
  for (const KernelEntry& entry : kRegistryEntries) {
    if (entry.entry_point != entry_point) {
      continue;
    }
    const bool out_ok =
        (output_encoding == entry.output_encoding) ||
        (output_encoding == Encoding::kF32 && entry.supports_f32_output);
    if (!out_ok) {
      return nullptr;
    }
    if (use_row_indices && !entry.supports_row_indices) {
      return nullptr;
    }
    if (k_dim < entry.min_hidden_size || k_dim > entry.max_hidden_size ||
        (k_dim % entry.hidden_alignment) != 0) {
      return nullptr;
    }
    if (entry.uses_tensor_ops &&
        (static_cast<std::uint64_t>(k_dim) * static_cast<std::uint64_t>(n_dim) >
         static_cast<std::uint64_t>(INT32_MAX))) {
      return nullptr;
    }
    if (device.max_threadgroup_memory_length > 0 &&
        entry.required_threadgroup_memory_bytes >
            device.max_threadgroup_memory_length) {
      return nullptr;
    }
    if (choose_threads_per_group(entry, k_dim, device) == 0) {
      return nullptr;
    }
    return &entry;
  }
  return nullptr;
}

Result<std::vector<SelectedLinearRange>> select_linear_row_ranges(
    ProjectionRole role, std::uint32_t k_dim, std::uint32_t n_dim,
    std::uint32_t max_rows, Encoding output_encoding, bool use_row_indices,
    const runtime::DeviceCapabilities& device,
    benchmark_internal::BenchmarkLinearVariant variant_override) {
  if (max_rows == 0) {
    return internal::fail(Stage::kPlanning, ErrorCode::kInvalidArgument,
                          "linear max_rows must be >= 1");
  }
  if (auto ok = check_metal4_device_support(device); !ok) {
    return std::unexpected(ok.error());
  }

  const bool fused_sw = (role == ProjectionRole::kGateUpSwiGlu);

  // Explicit benchmark override paths for direct vector vs TensorOps crossover
  // measurement on identical weights and shapes.
  if (variant_override ==
      benchmark_internal::BenchmarkLinearVariant::kForceVector) {
    if (fused_sw) {
      static constexpr std::array<PolicyBand, 3> kFusedVec = {{
          {1, 1, "linear_bf16_fused_swiglu_vec1"},
          {2, 12, "linear_bf16_fused_swiglu_vec4"},
          {13, UINT32_MAX, "linear_bf16_fused_swiglu_vec8"},
      }};
      return materialize_bands(kFusedVec, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
    if (role == ProjectionRole::kAttentionOutput ||
        role == ProjectionRole::kDown) {
      static constexpr std::array<PolicyBand, 4> kSplitKVec = {{
          {1, 1, "linear_bf16_splitk_vec1"},
          {2, 16, "linear_bf16_splitk_vec4"},
          {17, 24, "linear_bf16_vec4"},
          {25, UINT32_MAX, "linear_bf16_vec8"},
      }};
      return materialize_bands(kSplitKVec, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
    static constexpr std::array<PolicyBand, 3> kPlainVec = {{
        {1, 1, "linear_bf16_vec1"},
        {2, 4, "linear_bf16_vec4"},
        {5, UINT32_MAX, "linear_bf16_vec8"},
    }};
    return materialize_bands(kPlainVec, k_dim, n_dim, max_rows, output_encoding,
                             use_row_indices, device);
  }

  if (variant_override ==
      benchmark_internal::BenchmarkLinearVariant::kForceTensorOps) {
    if (fused_sw) {
      static constexpr std::array<PolicyBand, 2> kFusedTo = {{
          {1, 64, "linear_bf16_fused_swiglu_to_16x32"},
          {65, UINT32_MAX, "linear_bf16_fused_swiglu_to_32x32"},
      }};
      return materialize_bands(kFusedTo, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
    if (role == ProjectionRole::kVocabulary) {
      static constexpr std::array<PolicyBand, 4> kVocabTo = {{
          {1, 8, "linear_bf16_to_8x32"},
          {9, 16, "linear_bf16_to_16x32"},
          {17, 48, "linear_bf16_to_32x32"},
          {49, UINT32_MAX, "linear_bf16_to_64x64"},
      }};
      return materialize_bands(kVocabTo, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
    if (role == ProjectionRole::kAttentionOutput ||
        role == ProjectionRole::kDown) {
      static constexpr std::array<PolicyBand, 3> kLongKTo = {{
          {1, 40, "linear_bf16_to_8x32"},
          {41, 128, "linear_bf16_to_16x32"},
          {129, UINT32_MAX, "linear_bf16_to_32x32"},
      }};
      return materialize_bands(kLongKTo, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
    static constexpr std::array<PolicyBand, 2> kStdTo = {{
        {1, 64, "linear_bf16_to_16x32"},
        {65, UINT32_MAX, "linear_bf16_to_32x32"},
    }};
    return materialize_bands(kStdTo, k_dim, n_dim, max_rows, output_encoding,
                             use_row_indices, device);
  }

  // Measured Apple M3 Max BF16 crossover schedules (scoped strictly to M3 Max
  // + exact measured Qwen3-0.6B projection geometry, BF16 layout, FP32
  // accumulation, and fusion choice, refined from live Metal 4 M3 Max sweeps).
  if (is_m3_max_device(device)) {
    if (role == ProjectionRole::kQkv && k_dim == 1024U && n_dim == 4096U) {
      static constexpr std::array<PolicyBand, 4> kM3Qkv = {{
          {1, 1, "linear_bf16_vec1"},
          {2, 4, "linear_bf16_vec4"},
          {5, 64, "linear_bf16_to_16x32"},
          {65, UINT32_MAX, "linear_bf16_to_32x32"},
      }};
      return materialize_bands(kM3Qkv, k_dim, n_dim, max_rows, output_encoding,
                               use_row_indices, device);
    }
    if (role == ProjectionRole::kAttentionOutput && k_dim == 2048U &&
        n_dim == 1024U) {
      static constexpr std::array<PolicyBand, 5> kM3Out = {{
          {1, 1, "linear_bf16_splitk_vec1"},
          {2, 15, "linear_bf16_splitk_vec4"},
          {16, 64, "linear_bf16_to_8x32"},
          {65, 128, "linear_bf16_to_16x32"},
          {129, UINT32_MAX, "linear_bf16_to_32x32"},
      }};
      return materialize_bands(kM3Out, k_dim, n_dim, max_rows, output_encoding,
                               use_row_indices, device);
    }
    if (role == ProjectionRole::kGateUp && k_dim == 1024U && n_dim == 6144U) {
      static constexpr std::array<PolicyBand, 4> kM3Gu = {{
          {1, 1, "linear_bf16_vec1"},
          {2, 4, "linear_bf16_vec4"},
          {5, 64, "linear_bf16_to_16x32"},
          {65, UINT32_MAX, "linear_bf16_to_32x32"},
      }};
      return materialize_bands(kM3Gu, k_dim, n_dim, max_rows, output_encoding,
                               use_row_indices, device);
    }
    if (role == ProjectionRole::kGateUpSwiGlu && k_dim == 1024U &&
        n_dim == 3072U) {
      static constexpr std::array<PolicyBand, 4> kM3Sw = {{
          {1, 1, "linear_bf16_fused_swiglu_vec1"},
          {2, 10, "linear_bf16_fused_swiglu_vec4"},
          {11, 64, "linear_bf16_fused_swiglu_to_16x32"},
          {65, UINT32_MAX, "linear_bf16_fused_swiglu_to_32x32"},
      }};
      return materialize_bands(kM3Sw, k_dim, n_dim, max_rows, output_encoding,
                               use_row_indices, device);
    }
    if (role == ProjectionRole::kDown && k_dim == 3072U && n_dim == 1024U) {
      static constexpr std::array<PolicyBand, 6> kM3Down = {{
          {1, 1, "linear_bf16_splitk_vec1"},
          {2, 16, "linear_bf16_splitk_vec4"},
          {17, 21, "linear_bf16_vec4"},
          {22, 40, "linear_bf16_to_8x32"},
          {41, 128, "linear_bf16_to_16x32"},
          {129, UINT32_MAX, "linear_bf16_to_32x32"},
      }};
      return materialize_bands(kM3Down, k_dim, n_dim, max_rows, output_encoding,
                               use_row_indices, device);
    }
    if (role == ProjectionRole::kVocabulary && k_dim == 1024U &&
        n_dim == 151936U) {
      static constexpr std::array<PolicyBand, 6> kM3Vocab = {{
          {1, 1, "linear_bf16_vec1"},
          {2, 4, "linear_bf16_vec4"},
          {5, 8, "linear_bf16_to_8x32"},
          {9, 16, "linear_bf16_to_16x32"},
          {17, 48, "linear_bf16_to_32x32"},
          {49, UINT32_MAX, "linear_bf16_to_64x64"},
      }};
      return materialize_bands(kM3Vocab, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
  }

  // Compatible registry defaults for other devices or shapes (no global model
  // thresholds; falls back cleanly to vector kernels if TensorOps alignment
  // does not match).
  const bool to_ok =
      (find_linear_kernel_by_name(fused_sw ? "linear_bf16_fused_swiglu_to_16x32"
                                           : "linear_bf16_to_16x32",
                                  k_dim, n_dim, output_encoding, false,
                                  device) != nullptr);
  if (fused_sw) {
    if (to_ok) {
      static constexpr std::array<PolicyBand, 4> kDefaultFused = {{
          {1, 1, "linear_bf16_fused_swiglu_vec1"},
          {2, 16, "linear_bf16_fused_swiglu_vec4"},
          {17, 64, "linear_bf16_fused_swiglu_to_16x32"},
          {65, UINT32_MAX, "linear_bf16_fused_swiglu_to_32x32"},
      }};
      return materialize_bands(kDefaultFused, k_dim, n_dim, max_rows,
                               output_encoding, use_row_indices, device);
    }
    static constexpr std::array<PolicyBand, 3> kDefaultFusedVec = {{
        {1, 1, "linear_bf16_fused_swiglu_vec1"},
        {2, 8, "linear_bf16_fused_swiglu_vec4"},
        {9, UINT32_MAX, "linear_bf16_fused_swiglu_vec8"},
    }};
    return materialize_bands(kDefaultFusedVec, k_dim, n_dim, max_rows,
                             output_encoding, use_row_indices, device);
  }
  if (to_ok) {
    static constexpr std::array<PolicyBand, 4> kDefaultDense = {{
        {1, 1, "linear_bf16_vec1"},
        {2, 16, "linear_bf16_vec4"},
        {17, 64, "linear_bf16_to_16x32"},
        {65, UINT32_MAX, "linear_bf16_to_32x32"},
    }};
    return materialize_bands(kDefaultDense, k_dim, n_dim, max_rows,
                             output_encoding, use_row_indices, device);
  }
  const bool vec_ok =
      (find_linear_kernel_by_name("linear_bf16_vec1", k_dim, n_dim,
                                  output_encoding, false, device) != nullptr);
  if (vec_ok) {
    static constexpr std::array<PolicyBand, 3> kDefaultDenseVec = {{
        {1, 1, "linear_bf16_vec1"},
        {2, 8, "linear_bf16_vec4"},
        {9, UINT32_MAX, "linear_bf16_vec8"},
    }};
    return materialize_bands(kDefaultDenseVec, k_dim, n_dim, max_rows,
                             output_encoding, use_row_indices, device);
  }
  static constexpr std::array<PolicyBand, 1> kDefaultGeneral = {{
      {1, UINT32_MAX, "linear_bf16_general"},
  }};
  return materialize_bands(kDefaultGeneral, k_dim, n_dim, max_rows,
                           output_encoding, use_row_indices, device);
}

Result<AttentionKernelChoice> select_attention_kernels(
    const AttentionLayerFacts& facts, const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const SegmentConfigOptions& config) {
  if (auto ok = check_metal4_device_support(device); !ok) {
    return std::unexpected(ok.error());
  }

  AttentionKernelChoice choice;
  choice.cow_copy_kernel =
      find_matching_kernel({KernelOpPattern::kCachePartialPageCopy,
                            Encoding::kBF16, Encoding::kBF16, 1U},
                           device);
  if (choice.cow_copy_kernel == nullptr) {
    return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                          "missing cache_copy_partial_page_rows kernel");
  }

  // 1. Standalone preparation kernels (always resolved first as the general
  //    baseline).
  choice.prep_norm =
      find_matching_kernel({KernelOpPattern::kAttentionHeadRmsNorm,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  choice.prep_rope =
      find_matching_kernel({KernelOpPattern::kAttentionRope, Encoding::kBF16,
                            Encoding::kBF16, facts.head_dim},
                           device);
  choice.prep_kv_write =
      find_matching_kernel({KernelOpPattern::kAttentionKvWritePaged,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  choice.prep_fused =
      find_matching_kernel({KernelOpPattern::kAttentionPrepFused,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);

  // Measured Apple M3 Max Qwen3-0.6B BF16 private-cache causal profile.
  // Automatic fusion, grouped decode, and split-KV are restricted strictly to
  // this measured hardware, precision, storage, geometry, and semantic profile;
  // all unmeasured cases use general standalone kernels and single-pass decode.
  const bool is_measured_m3max_qwen3_attn =
      is_m3_max_device(device) &&
      config.base.kv_cache_encoding == Encoding::kBF16 &&
      config.base.kv_cache_access == runtime::CacheStorageAccess::kPrivateGpu &&
      facts.head_dim == 128U && facts.num_q_heads == 16U &&
      facts.num_kv_heads == 8U && facts.rope_dim == 128U &&
      facts.rope_freq_dim == 128U && facts.sliding_window == 0U &&
      !facts.value_reuses_key_projection && facts.is_kv_producer &&
      facts.q_norm_kind == kAttnNormRms && facts.k_norm_kind == kAttnNormRms &&
      facts.v_norm_kind == kAttnNormNone;

  switch (config.base.selection_mode) {
    case KernelSelectionMode::kDefault:
      if (is_measured_m3max_qwen3_attn && choice.prep_fused != nullptr) {
        choice.use_fused_prep = true;
      } else if (choice.prep_norm != nullptr && choice.prep_rope != nullptr &&
                 choice.prep_kv_write != nullptr) {
        choice.use_fused_prep = false;
      } else {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kUnsupported,
            "no compatible Metal 4 attention preparation kernel covers "
            "head_dim=" +
                std::to_string(facts.head_dim));
      }
      break;
    case KernelSelectionMode::kFused:
      if (choice.prep_fused == nullptr) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kUnsupported,
            "fused Metal 4 attention preparation kernel does not cover "
            "head_dim=" +
                std::to_string(facts.head_dim) +
                " or device threadgroup memory limits");
      }
      choice.use_fused_prep = true;
      break;
    case KernelSelectionMode::kStandalone:
      if (choice.prep_norm == nullptr || choice.prep_rope == nullptr ||
          choice.prep_kv_write == nullptr) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kUnsupported,
            "standalone Metal 4 attention preparation kernels do not cover "
            "head_dim=" +
                std::to_string(facts.head_dim));
      }
      choice.use_fused_prep = false;
      break;
  }

  // 2. Prefill attention: general online-softmax prefill is default across all
  //    shapes (higher occupancy and zero threadgroup-barrier overhead on
  //    M3 Max); allow explicit tiled override only in benchmark/diagnostic
  //    configs.
  const KernelEntry* prefill_general =
      find_matching_kernel({KernelOpPattern::kAttentionPrefillGeneral,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  const KernelEntry* prefill_tiled =
      find_matching_kernel({KernelOpPattern::kAttentionPrefillTiled,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);

  if (config.attention_prefill_variant_override == 2U ||
      prefill_general == nullptr) {
    choice.prefill_kernel = prefill_tiled;
    choice.prefill_tile_q = 8U;
  } else {
    choice.prefill_kernel = prefill_general;
    choice.prefill_tile_q = 4U;
  }
  if (choice.prefill_kernel == nullptr) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "no compatible Metal 4 paged prefill kernel covers head_dim=" +
            std::to_string(facts.head_dim));
  }

  // 3. Decode attention: general single-pass default for unmeasured cases;
  //    grouped D<=128 and split-KV + GPU merge enabled automatically only on
  //    measured M3 Max Qwen3 profile or explicit forced/override modes.
  const std::uint32_t gqa_ratio = facts.num_q_heads / facts.num_kv_heads;
  const KernelEntry* dec_general =
      find_matching_kernel({KernelOpPattern::kAttentionDecodeSinglePassGeneral,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  const KernelEntry* dec_grouped =
      find_matching_kernel({KernelOpPattern::kAttentionDecodeSinglePassGrouped,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  const KernelEntry* split_general =
      find_matching_kernel({KernelOpPattern::kAttentionDecodeSplitKvGeneral,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  const KernelEntry* split_grouped =
      find_matching_kernel({KernelOpPattern::kAttentionDecodeSplitKvGrouped,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);
  const KernelEntry* split_merge =
      find_matching_kernel({KernelOpPattern::kAttentionDecodeSplitMerge,
                            Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                           device);

  const bool allow_grouped_decode =
      dec_grouped != nullptr &&
      (is_measured_m3max_qwen3_attn ||
       config.attention_queries_per_simd_override > 0U);
  if (allow_grouped_decode) {
    choice.decode_single_kernel = dec_grouped;
    choice.decode_threads_per_group =
        choose_threads_per_group(*dec_grouped, facts.head_dim, device);
    std::uint32_t q_per_simd =
        (is_measured_m3max_qwen3_attn && gqa_ratio >= 2U) ? 2U : 1U;
    if (config.attention_queries_per_simd_override > 0U) {
      q_per_simd = std::min<std::uint32_t>(
          std::min<std::uint32_t>(config.attention_queries_per_simd_override,
                                  4U),
          gqa_ratio);
      if (q_per_simd != 1U && q_per_simd != 2U && q_per_simd != 4U) {
        q_per_simd = 1U;
      }
    }
    choice.decode_queries_per_simd = std::max<std::uint32_t>(1U, q_per_simd);
  } else if (dec_general != nullptr) {
    choice.decode_single_kernel = dec_general;
    choice.decode_threads_per_group =
        choose_threads_per_group(*dec_general, facts.head_dim, device);
    choice.decode_queries_per_simd = 1U;
  } else {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "no compatible Metal 4 single-pass paged decode kernel covers "
        "head_dim=" +
            std::to_string(facts.head_dim));
  }

  // Split-KV policy:
  //  - `kSinglePass`: never allocate split-KV partition scratch.
  //  - `kSplitKv`: require split-KV + merge kernels and preplan partition
  //    scratch (min context = 1 so explicit split-KV runs on every decode).
  //  - `kDefault`: single-pass default for unmeasured geometries/devices/
  //    precisions/semantics. For the measured Apple M3 Max Qwen3 BF16 private
  //    causal profile (D=128, Hq=16, Hkv=8), enables split-KV at context >= 512
  //    and active_rows <= 4, falling back cleanly to single-pass if complete
  //    multi-slot split scratch would exceed buffer or working-set budgets.
  const bool use_measured_m3max_split =
      (config.base.attention_decode_mode == AttentionDecodeMode::kDefault) &&
      is_measured_m3max_qwen3_attn && shape.max_context_tokens >= 512ULL;
  const bool want_split =
      (config.base.attention_decode_mode == AttentionDecodeMode::kSplitKv) ||
      (config.base.attention_decode_mode == AttentionDecodeMode::kDefault &&
       (config.split_kv_min_context_override > 0U || use_measured_m3max_split));
  if (want_split) {
    const KernelEntry* sk =
        (split_grouped != nullptr && choice.decode_single_kernel == dec_grouped)
            ? split_grouped
            : split_general;
    if (sk == nullptr || split_merge == nullptr) {
      if (config.base.attention_decode_mode == AttentionDecodeMode::kSplitKv) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kUnsupported,
            "no compatible Metal 4 split-KV decode kernel covers head_dim=" +
                std::to_string(facts.head_dim));
      }
    } else {
      const std::uint32_t max_rows_env = std::max<std::uint32_t>(
          1U, std::min(shape.max_sequences, shape.max_batch_tokens));
      const std::uint32_t max_rows =
          (config.base.attention_decode_mode == AttentionDecodeMode::kDefault &&
           use_measured_m3max_split &&
           config.split_kv_min_context_override == 0U)
              ? std::min<std::uint32_t>(max_rows_env, 4U)
              : max_rows_env;
      std::uint32_t default_splits = std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>((shape.max_context_tokens + 255ULL) /
                                     256ULL),
          2U, 16U);
      if (use_measured_m3max_split &&
          config.split_kv_min_context_override == 0U) {
        default_splits =
            (max_rows == 1U && shape.max_context_tokens >= 1024ULL) ? 16U : 8U;
      }
      const std::uint32_t req_splits = config.base.split_kv_partitions > 0U
                                           ? config.base.split_kv_partitions
                                           : default_splits;
      const std::uint64_t entries =
          static_cast<std::uint64_t>(max_rows) *
          static_cast<std::uint64_t>(facts.num_q_heads) *
          static_cast<std::uint64_t>(req_splits);
      const std::uint64_t per_slot_ms =
          ((std::max<std::uint64_t>(256ULL, entries * 8ULL)) + 255ULL) &
          ~255ULL;
      const std::uint64_t per_slot_v =
          ((std::max<std::uint64_t>(
               256ULL, entries * static_cast<std::uint64_t>(facts.head_dim) *
                           sizeof(float))) +
           255ULL) &
          ~255ULL;
      const std::uint64_t total_split_bytes =
          static_cast<std::uint64_t>(std::max<std::uint32_t>(
              1U, config.base.max_in_flight_submissions)) *
          (per_slot_ms + per_slot_v);
      const bool fits_buffer =
          (device.max_buffer_length == 0 ||
           (per_slot_ms <= device.max_buffer_length &&
            per_slot_v <= device.max_buffer_length &&
            total_split_bytes <= device.max_buffer_length));
      const bool fits_ws =
          (device.recommended_max_working_set == 0 ||
           total_split_bytes <= device.recommended_max_working_set) &&
          (shape.metal_scratch_budget_bytes == 0 ||
           total_split_bytes <= shape.metal_scratch_budget_bytes);
      if (fits_buffer && fits_ws && req_splits >= 2U) {
        choice.decode_split_kernel = sk;
        choice.decode_merge_kernel = split_merge;
        if (req_splits == 16U) {
          if (const auto* merge16 = find_matching_kernel(
                  {KernelOpPattern::kAttentionDecodeSplitMerge16,
                   Encoding::kBF16, Encoding::kBF16, facts.head_dim},
                  device)) {
            choice.decode_merge_kernel = merge16;
          }
        }
        choice.max_split_partitions = req_splits;
        choice.split_max_active_rows = max_rows;
        if (config.base.attention_decode_mode ==
            AttentionDecodeMode::kSplitKv) {
          choice.split_min_context = 1U;
        } else if (config.split_kv_min_context_override > 0U) {
          choice.split_min_context = config.split_kv_min_context_override;
        } else {
          choice.split_min_context = 512U;
        }
      } else if (config.base.attention_decode_mode ==
                 AttentionDecodeMode::kSplitKv) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kResourceExhausted,
            "split-KV FP32 partition scratch exceeds device buffer or "
            "working-set budget");
      }
    }
  }
  return choice;
}

Result<OutputSamplingSelection> select_output_sampling_profile(
    std::uint32_t hidden_size, std::uint32_t vocab_size, bool tied_output_head,
    const runtime::DeviceCapabilities& device,
    SamplingKernelMode requested_mode) {
  if (auto ok = check_metal4_device_support(device); !ok) {
    return std::unexpected(ok.error());
  }

  OutputSamplingSelection sel{};
  sel.requested_mode = requested_mode;
  sel.resolved_mode = SamplingKernelMode::kGeneralOnly;
  sel.use_specialized_topk = false;

  sel.out_norm_sel = find_matching_kernel(
      KernelMatchQuery{.pattern = KernelOpPattern::kOutputRmsNormSelected,
                       .weight_encoding = Encoding::kBF16,
                       .output_encoding = Encoding::kBF16,
                       .hidden_size = hidden_size},
      device);
  sel.out_fused_sel = find_matching_kernel(
      KernelMatchQuery{
          .pattern = KernelOpPattern::kOutputFusedResidualRmsNormSelected,
          .weight_encoding = Encoding::kBF16,
          .output_encoding = Encoding::kBF16,
          .hidden_size = hidden_size},
      device);
  sel.handoff_gather = find_matching_kernel(
      KernelMatchQuery{.pattern = KernelOpPattern::kOutputGatherHandoffRows,
                       .weight_encoding = Encoding::kBF16,
                       .output_encoding = Encoding::kBF16,
                       .hidden_size = hidden_size},
      device);
  sel.copy_retained = find_matching_kernel(
      KernelMatchQuery{.pattern = KernelOpPattern::kOutputCopyRetainedLogits,
                       .weight_encoding = Encoding::kBF16,
                       .output_encoding = Encoding::kF32,
                       .hidden_size = vocab_size},
      device);
  sel.argmax_tile = find_matching_kernel(
      KernelMatchQuery{.pattern = KernelOpPattern::kSampleArgmaxTile,
                       .weight_encoding = Encoding::kBF16,
                       .output_encoding = Encoding::kF32,
                       .hidden_size = vocab_size},
      device);
  sel.argmax_final = find_matching_kernel(
      KernelMatchQuery{.pattern = KernelOpPattern::kSampleArgmaxFinal,
                       .weight_encoding = Encoding::kBF16,
                       .output_encoding = Encoding::kF32,
                       .hidden_size = vocab_size},
      device);
  sel.general_row = find_matching_kernel(
      KernelMatchQuery{.pattern = KernelOpPattern::kSampleGeneralRow,
                       .weight_encoding = Encoding::kBF16,
                       .output_encoding = Encoding::kF32,
                       .hidden_size = vocab_size},
      device);

  if (sel.out_norm_sel == nullptr || sel.handoff_gather == nullptr ||
      sel.copy_retained == nullptr || sel.argmax_tile == nullptr ||
      sel.argmax_final == nullptr || sel.general_row == nullptr) {
    return internal::fail(
        Stage::kPlanning, ErrorCode::kUnsupported,
        "device or geometry does not satisfy baseline Metal 4 output/sampling "
        "kernel requirements");
  }

  // Measured Apple M3 Max BF16 profile for the 1,024 x 151,936 tied head:
  // direct reduction for greedy and single-row top-k, 128-column blocks for
  // batched k <= 20, and 256-column blocks for batched 21 <= k <= 64.
  // All unprofiled heads/devices and explicit `kGeneralOnly` automatically use
  // general GPU sampling without requiring or compiling specialized top-k
  // kernels.
  const bool is_measured_m3max_qwen3_head =
      is_m3_max_device(device) && hidden_size == 1024U &&
      vocab_size == 151936U && tied_output_head;

  if (requested_mode == SamplingKernelMode::kDefault &&
      is_measured_m3max_qwen3_head) {
    const KernelEntry* topk_tile = find_matching_kernel(
        KernelMatchQuery{.pattern = KernelOpPattern::kSampleTopkTile,
                         .weight_encoding = Encoding::kBF16,
                         .output_encoding = Encoding::kF32,
                         .hidden_size = vocab_size},
        device);
    const KernelEntry* block_max = find_matching_kernel(
        KernelMatchQuery{.pattern = KernelOpPattern::kSampleBlockMax,
                         .weight_encoding = Encoding::kBF16,
                         .output_encoding = Encoding::kF32,
                         .hidden_size = vocab_size},
        device);
    const KernelEntry* topk_merge = find_matching_kernel(
        KernelMatchQuery{.pattern = KernelOpPattern::kSampleTopkMerge,
                         .weight_encoding = Encoding::kBF16,
                         .output_encoding = Encoding::kF32,
                         .hidden_size = vocab_size},
        device);
    const KernelEntry* block_gather = find_matching_kernel(
        KernelMatchQuery{.pattern = KernelOpPattern::kSampleBlockGatherSelect,
                         .weight_encoding = Encoding::kBF16,
                         .output_encoding = Encoding::kF32,
                         .hidden_size = vocab_size},
        device);
    const KernelEntry* topk_draw = find_matching_kernel(
        KernelMatchQuery{.pattern = KernelOpPattern::kSampleTopkNucleusDraw,
                         .weight_encoding = Encoding::kBF16,
                         .output_encoding = Encoding::kF32,
                         .hidden_size = vocab_size},
        device);
    if (topk_tile != nullptr && block_max != nullptr && topk_merge != nullptr &&
        block_gather != nullptr && topk_draw != nullptr) {
      sel.resolved_mode = SamplingKernelMode::kDefault;
      sel.use_specialized_topk = true;
      sel.topk_small_cap = 20U;
      sel.topk_small_block_width = 128U;
      sel.topk_large_cap = 64U;
      sel.topk_large_block_width = 256U;
      sel.topk_tile = topk_tile;
      sel.block_max = block_max;
      sel.topk_merge = topk_merge;
      sel.block_gather = block_gather;
      sel.topk_draw = topk_draw;
    }
  }
  return sel;
}

}  // namespace detail

}  // namespace metallm::metal
