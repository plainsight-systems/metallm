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

constexpr std::array<KernelEntry, 20> kRegistryEntries = {{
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
}};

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
  if (entry.pattern ==
          KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm &&
      hidden_size > static_cast<std::uint64_t>(tg) * 16ULL) {
    return 0;
  }
  // Linear vector and TensorOps kernels require exactly 4 SIMD groups (128).
  if ((entry.pattern == KernelOpPattern::kDenseLinearVector ||
       entry.pattern == KernelOpPattern::kDenseLinearSplitKVector ||
       entry.pattern == KernelOpPattern::kDenseLinearTensorOps ||
       entry.pattern == KernelOpPattern::kFusedGateUpSwiGluVector ||
       entry.pattern == KernelOpPattern::kFusedGateUpSwiGluTensorOps) &&
      tg < 128U) {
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
  static constexpr std::array<PolicyBand, 3> kDefaultDenseVec = {{
      {1, 1, "linear_bf16_vec1"},
      {2, 8, "linear_bf16_vec4"},
      {9, UINT32_MAX, "linear_bf16_vec8"},
  }};
  return materialize_bands(kDefaultDenseVec, k_dim, n_dim, max_rows,
                           output_encoding, use_row_indices, device);
}

}  // namespace detail

}  // namespace metallm::metal
