#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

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
      device.max_threads_per_threadgroup_x < 64U) {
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

constexpr std::array<KernelEntry, 3> kRegistryEntries = {{
    KernelEntry{
        .entry_point = "qwen3_embedding_gather_bf16",
        .pattern = KernelOpPattern::kTokenEmbeddingGather,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        .min_hidden_size = 1,
        .max_hidden_size = 65536,
        .hidden_alignment = 1,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = 0,
        .preserves_residual_output = true,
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
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
    },
    KernelEntry{
        .entry_point = "qwen3_fused_embedding_rmsnorm_bf16",
        .pattern = KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm,
        .weight_encoding = Encoding::kBF16,
        .output_encoding = Encoding::kBF16,
        .accumulation_encoding = Encoding::kF32,
        // Fused kernel caches up to 16 elements per thread in registers
        // (16 * 256 = 4096) while preserving both BF16 outputs. Larger hidden
        // sizes fall back cleanly to the standalone 2-dispatch kernels.
        .min_hidden_size = 4,
        .max_hidden_size = 4096,
        .hidden_alignment = 4,
        .default_threads_per_group = 256,
        .required_threadgroup_memory_bytes = kRmsNormThreadgroupMemoryBytes,
        .preserves_residual_output = true,
    },
}};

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
  // Keep threadgroup size a multiple of Apple9 SIMD width (32) and at least 32.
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
  return tg;
}

const KernelEntry* find_matching_kernel(
    KernelOpPattern pattern, Encoding weight_encoding, Encoding output_encoding,
    std::uint64_t hidden_size,
    const runtime::DeviceCapabilities& device) noexcept {
  for (const KernelEntry& entry : kRegistryEntries) {
    if (entry.pattern != pattern) {
      continue;
    }
    if (entry.weight_encoding != weight_encoding ||
        entry.output_encoding != output_encoding) {
      continue;
    }
    if (hidden_size < entry.min_hidden_size ||
        hidden_size > entry.max_hidden_size ||
        (hidden_size % entry.hidden_alignment) != 0) {
      continue;
    }
    if (device.max_threadgroup_memory_length > 0 &&
        entry.required_threadgroup_memory_bytes >
            device.max_threadgroup_memory_length) {
      continue;
    }
    if (choose_threads_per_group(entry, hidden_size, device) == 0) {
      continue;
    }
    return &entry;
  }
  return nullptr;
}

}  // namespace detail

}  // namespace metallm::metal
