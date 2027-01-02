// Uninstrumented local Release benchmark for Metal 4 Qwen3-0.6B segments and
// dense BF16 linear projections.
//
// Supports:
//  - `segment == "embedding_and_layer0_input_rmsnorm"`: matched standalone vs
//    fused comparison for token embedding lookup through layer 0 input RMSNorm.
//  - `segment == "linear_suite"`: projection families (`embed-qkv`, `qkv`,
//    `out`, `gu`, `sw-sep`, `sw-fused`, `sw-down`, `down`, `vocab`, row-indexed
//    subsets) and matched alternating-block comparisons (separate vs fused
//    SwiGLU, vector vs TensorOps crossovers).
//
// Records BOTH host submission-through-completion time (`steady_clock`) AND
// GPU execution time (`MTL4CommitFeedback::GPUEndTime - GPUStartTime`)
// separately. Keeps all outputs on device (private backing, no capture or
// readback) and refuses to run with diagnostics, sanitizers, or Metal
// validation layers active.

#ifdef METALLM_DIAGNOSTICS
#error "metallm_metal_segment_bench must not be built with METALLM_DIAGNOSTICS"
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
#error "metallm_metal_segment_bench must not be built with sanitizers"
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || \
    __has_feature(undefined_behavior_sanitizer)
#error "metallm_metal_segment_bench must not be built with sanitizers"
#endif
#endif

#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/json.hpp"
#include "core/sha256.hpp"
#include "inference/scheduler_internal.hpp"
#include "metal/segment_benchmark.hpp"
#include "metallm/core/error.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/acquisition.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/catalog.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"

namespace {

using metallm::ErrorCode;
using metallm::Result;
using metallm::Stage;
using metallm::internal::JsonLimits;
using metallm::internal::JsonValue;
using metallm::metal::KernelSelectionMode;
using metallm::metal::MetalExecutionOptions;
using metallm::metal::benchmark_internal::BenchmarkExecutionOptions;
using metallm::metal::benchmark_internal::BenchmarkExecutorOptions;
using metallm::metal::benchmark_internal::BenchmarkLinearVariant;
using metallm::metal::benchmark_internal::BenchmarkSegment;
using metallm::metal::benchmark_internal::create_decoder_benchmark_runner;
using metallm::metal::benchmark_internal::create_prediction_benchmark_runner;
using metallm::metal::benchmark_internal::create_segment_benchmark_executor;
using metallm::metal::benchmark_internal::create_segment_benchmark_runner;
using metallm::metal::benchmark_internal::make_segment_benchmark_execution;
using metallm::metal::benchmark_internal::write_benchmark_handoff_row;

struct CliOptions {
  std::filesystem::path model_dir;
  std::filesystem::path store_dir;
  std::filesystem::path config_path;
  std::filesystem::path input_dir;
  std::filesystem::path output_path;
  bool allow_debug_build = false;
};

struct LinearCaseSpec {
  std::string name;
  std::string workload;
  BenchmarkSegment segment = BenchmarkSegment::kQwen3Layer0Qkv;
  KernelSelectionMode selection_mode = KernelSelectionMode::kFused;
  BenchmarkLinearVariant linear_variant = BenchmarkLinearVariant::kPolicy;
  std::filesystem::path x_file;
  std::uint32_t ext_rows = 0;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  std::vector<std::uint32_t> row_counts;
};

struct LinearComparisonSpec {
  std::string name;
  LinearCaseSpec a;
  LinearCaseSpec b;
  std::vector<std::uint32_t> row_counts;
};

struct AttentionBenchCaseSpec {
  std::string name;
  std::string kind = "decode";  // "prefill" | "resumed_prefill" | "decode"
  metallm::metal::ExecutionScope execution_scope =
      metallm::metal::ExecutionScope::kEmbeddingToAttentionLayer;
  KernelSelectionMode selection_mode = KernelSelectionMode::kFused;
  metallm::metal::AttentionDecodeMode decode_mode =
      metallm::metal::AttentionDecodeMode::kSinglePass;
  metallm::Encoding kv_encoding = metallm::Encoding::kBF16;
  metallm::runtime::CacheStorageAccess kv_access =
      metallm::runtime::CacheStorageAccess::kPrivateGpu;
  std::uint32_t split_kv_partitions = 0;
  std::uint32_t queries_per_simd = 0;
  std::uint32_t prefill_variant = 0;  // 0=default, 1=general, 2=tiled
  std::uint32_t max_context = 16384;
  std::uint32_t max_sequences = 8;
  std::uint32_t max_batch_tokens = 512;
  std::vector<std::uint32_t> active_rows = {1};
  std::vector<std::uint32_t> token_counts = {1};
  std::vector<std::uint32_t> history_lengths = {0};
};

struct DecoderBenchCaseSpec {
  std::string name;
  std::string kind = "decode";  // "prefill" | "resumed_prefill" | "decode"
  std::uint32_t layers = 0;     // 0 = all resolved layers
  metallm::metal::DecoderResidualMode residual_mode =
      metallm::metal::DecoderResidualMode::kDefault;
  std::uint32_t layers_per_cb = 0;
  KernelSelectionMode selection_mode = KernelSelectionMode::kDefault;
  metallm::metal::AttentionDecodeMode decode_mode =
      metallm::metal::AttentionDecodeMode::kDefault;
  std::uint32_t split_kv_partitions = 0;
  std::uint32_t max_context = 8192;
  std::uint32_t max_sequences = 8;
  std::uint32_t max_batch_tokens = 512;
  std::vector<std::uint32_t> active_rows = {1};
  std::vector<std::uint32_t> token_counts = {1};
  std::vector<std::uint32_t> history_lengths = {0};
};

struct FullModelBenchConfig {
  std::vector<std::uint32_t> project_batch_sizes = {1, 4, 5, 8, 16};
  std::vector<std::uint32_t> norm_compare_batch_sizes = {1, 4, 8, 16};
  std::vector<std::uint32_t> decode_batch_sizes = {1, 4};
  std::vector<std::uint32_t> decode_histories = {128, 2048, 4096};
  std::uint32_t max_context = 4608;
  std::uint32_t max_batch_tokens = 128;
  std::uint32_t split_kv_partitions = 16;
};

struct WorkloadConfig {
  std::string name;
  std::string model_family;
  std::string segment;
  std::uint64_t seed = 0;
  std::vector<std::uint32_t> token_counts;
  std::uint32_t sequences_per_size = 16;
  std::uint32_t warmup_submissions = 50;
  std::uint32_t blocks = 5;
  std::uint32_t submissions_per_block = 200;
  bool alternate_variant_order_by_block = true;
  std::uint32_t max_in_flight = 1;
  std::uint32_t command_slots = 2;
  std::vector<LinearCaseSpec> cases;
  std::vector<LinearComparisonSpec> comparisons;
  std::vector<AttentionBenchCaseSpec> attention_cases;
  std::vector<DecoderBenchCaseSpec> decoder_cases;
  FullModelBenchConfig full_model;
};

bool parse_benchmark_segment(std::string_view name, BenchmarkSegment& out) {
  if (name == "embed-norm0") {
    out = BenchmarkSegment::kQwen3EmbeddingAndLayer0InputNorm;
    return true;
  }
  if (name == "embed-qkv") {
    out = BenchmarkSegment::kQwen3EmbeddingToLayer0Qkv;
    return true;
  }
  if (name == "qkv") {
    out = BenchmarkSegment::kQwen3Layer0Qkv;
    return true;
  }
  if (name == "out") {
    out = BenchmarkSegment::kQwen3Layer0AttentionOutput;
    return true;
  }
  if (name == "gu") {
    out = BenchmarkSegment::kQwen3Layer0GateUp;
    return true;
  }
  if (name == "sw-sep") {
    out = BenchmarkSegment::kQwen3Layer0GateUpSeparateSwiGlu;
    return true;
  }
  if (name == "sw-fused") {
    out = BenchmarkSegment::kQwen3Layer0GateUpFusedSwiGlu;
    return true;
  }
  if (name == "sw-down") {
    out = BenchmarkSegment::kQwen3Layer0FusedSwiGluToDown;
    return true;
  }
  if (name == "down") {
    out = BenchmarkSegment::kQwen3Layer0Down;
    return true;
  }
  if (name == "vocab" || name == "vocab-handoff") {
    out = BenchmarkSegment::kQwen3TiedVocabulary;
    return true;
  }
  return false;
}

std::string_view linear_variant_name(BenchmarkLinearVariant v) noexcept {
  switch (v) {
    case BenchmarkLinearVariant::kPolicy:
      return "policy";
    case BenchmarkLinearVariant::kForceVector:
      return "vector";
    case BenchmarkLinearVariant::kForceTensorOps:
      return "tensor_ops";
  }
  return "policy";
}

bool parse_linear_variant(std::string_view name, BenchmarkLinearVariant& out) {
  if (name == "policy" || name.empty()) {
    out = BenchmarkLinearVariant::kPolicy;
    return true;
  }
  if (name == "vector") {
    out = BenchmarkLinearVariant::kForceVector;
    return true;
  }
  if (name == "tensor_ops") {
    out = BenchmarkLinearVariant::kForceTensorOps;
    return true;
  }
  return false;
}

bool segment_uses_external_input(BenchmarkSegment seg) noexcept {
  return seg != BenchmarkSegment::kQwen3EmbeddingAndLayer0InputNorm &&
         seg != BenchmarkSegment::kQwen3EmbeddingToLayer0Qkv;
}

std::uint32_t external_input_k_dim(BenchmarkSegment seg,
                                   std::uint64_t hidden_size) noexcept {
  if (seg == BenchmarkSegment::kQwen3Layer0AttentionOutput) {
    return 2048U;
  }
  if (seg == BenchmarkSegment::kQwen3Layer0Down) {
    return 3072U;
  }
  return static_cast<std::uint32_t>(hidden_size);
}

// Synchronizes a single-in-flight submission completion and holds the atomic
// GPU commit-feedback duration written before completion publication. Owned by
// `PreparedVariant` and declared BEFORE `executor` so executor teardown always
// drains every callback before this latch is destroyed.
struct CompletionLatch {
  std::mutex mutex;
  std::condition_variable cv;
  std::uint64_t completed_id = 0;
  metallm::inference::BatchCompletionStatus status{};
  std::array<metallm::inference::BatchRowOutcome, 512> outcomes{};
  std::atomic<double> last_gpu_us{-1.0};

  static void on_complete(
      void* ctx, metallm::inference::BatchSubmissionKey key,
      const metallm::inference::BatchCompletionStatus& completion) noexcept {
    auto* self = static_cast<CompletionLatch*>(ctx);
    const std::scoped_lock lock(self->mutex);
    self->status = completion;
    self->completed_id = key.id;
    self->cv.notify_one();
  }
};

struct PreparedVariant {
  std::string name;
  BenchmarkSegment segment =
      BenchmarkSegment::kQwen3EmbeddingAndLayer0InputNorm;
  KernelSelectionMode mode = KernelSelectionMode::kStandalone;
  BenchmarkLinearVariant linear_variant = BenchmarkLinearVariant::kPolicy;
  bool uses_external_x = false;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  std::uint32_t ext_rows = 0;
  std::string x_file_resolved;
  std::string x_file_sha256;
  std::shared_ptr<const metallm::runtime::ExecutionImplementation> impl;
  std::unique_ptr<metallm::runtime::ReservationLedger> ledger;
  std::shared_ptr<const metallm::runtime::PreparedModel> prepared;
  std::vector<metallm::inference::BatchScratchLease> leases;
  std::vector<metallm::inference::BatchScratchLease> handoff_leases;
  std::vector<metallm::inference::BatchScratchLease> handoff_submit_leases;
  std::vector<metallm::inference::BatchRow> handoff_rows_buf;
  // Declared BEFORE `executor` so `~BatchExecutor()` drains every callback
  // before `latch` can ever be destroyed.
  std::unique_ptr<CompletionLatch> latch;
  std::shared_ptr<const metallm::inference::BatchExecutor> executor;
  std::string backing_mode;
  std::uint64_t steady_bytes = 0;
  std::uint64_t metal_steady_bytes = 0;
  std::uint64_t scratch_bytes = 0;
  std::size_t transform_asset_count = 0;
};

struct BlockStats {
  std::uint32_t block_index = 0;
  std::uint32_t order_in_block = 0;
  double p50_us = 0.0;
  double p95_us = 0.0;
  double mean_us = 0.0;
  double total_elapsed_us = 0.0;
  double input_rows_per_sec = 0.0;
  double gpu_p50_us = 0.0;
  double gpu_p95_us = 0.0;
  double gpu_mean_us = 0.0;
  std::uint64_t gpu_samples_missing_count = 0;
  std::vector<double> samples_us;
  std::vector<double> gpu_samples_us;
};

struct VariantSizeResult {
  std::uint32_t token_count = 0;
  std::string variant;
  std::uint64_t sample_count = 0;
  std::uint64_t gpu_sample_count = 0;
  std::uint64_t gpu_samples_missing_count = 0;
  double p50_us = 0.0;
  double p95_us = 0.0;
  double min_us = 0.0;
  double max_us = 0.0;
  double total_elapsed_us = 0.0;
  double input_rows_per_sec = 0.0;
  double block_p50_min_us = 0.0;
  double block_p50_max_us = 0.0;
  double block_p50_spread_pct = 0.0;
  double block_p50_cv_pct = 0.0;
  double gpu_p50_us = 0.0;
  double gpu_p95_us = 0.0;
  double gpu_min_us = 0.0;
  double gpu_max_us = 0.0;
  double gpu_block_p50_min_us = 0.0;
  double gpu_block_p50_max_us = 0.0;
  double gpu_block_p50_spread_pct = 0.0;
  std::vector<BlockStats> blocks;
};

struct SizeComparison {
  std::uint32_t token_count = 0;
  VariantSizeResult a;
  VariantSizeResult b;
  double a_p50_over_b_p50 = 0.0;
  double a_gpu_p50_over_b_gpu_p50 = 0.0;
  bool block_p50_ranges_overlap = false;
  bool gpu_block_p50_ranges_overlap = false;
  bool inconclusive = false;
};

struct LinearCaseResult {
  std::string name;
  std::string workload;
  std::string linear_variant;
  std::string selection_mode;
  std::string backing_mode;
  std::string x_file;
  std::string x_file_sha256;
  std::uint64_t steady_bytes = 0;
  std::uint64_t metal_steady_bytes = 0;
  std::uint64_t scratch_bytes = 0;
  std::size_t transform_asset_count = 0;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  std::uint32_t ext_rows = 0;
  std::vector<VariantSizeResult> sizes;
};

struct LinearComparisonResult {
  std::string name;
  std::string a_name;
  std::string b_name;
  std::string a_workload;
  std::string b_workload;
  std::string a_variant;
  std::string b_variant;
  std::string a_x_file;
  std::string a_x_file_sha256;
  std::string b_x_file;
  std::string b_x_file_sha256;
  std::uint64_t a_scratch_bytes = 0;
  std::uint64_t b_scratch_bytes = 0;
  std::vector<SizeComparison> sizes;
};

std::string json_escape(std::string_view input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (const char ch : input) {
    switch (ch) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += ch;
        break;
    }
  }
  return out;
}

std::string query_sysctl_string(const char* name) {
  std::size_t len = 0;
  if (::sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) {
    return "unknown";
  }
  std::string buf(len, '\0');
  if (::sysctlbyname(name, buf.data(), &len, nullptr, 0) != 0) {
    return "unknown";
  }
  while (!buf.empty() && buf.back() == '\0') {
    buf.pop_back();
  }
  return buf;
}

std::uint64_t query_sysctl_u64(const char* name) {
  std::uint64_t val = 0;
  std::size_t len = sizeof(val);
  if (::sysctlbyname(name, &val, &len, nullptr, 0) != 0) {
    return 0;
  }
  return val;
}

std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
  state += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = state;
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  const double idx = p * static_cast<double>(sorted.size() - 1U);
  const auto lo = static_cast<std::size_t>(std::floor(idx));
  const auto hi = static_cast<std::size_t>(std::ceil(idx));
  if (lo == hi) {
    return sorted[lo];
  }
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

bool check_clean_environment(std::string& reason) {
  const std::array<const char*, 5> forbidden_vars = {
      "DYLD_INSERT_LIBRARIES", "MTL_DEBUG_LAYER",
      "MTL_SHADER_VALIDATION", "METAL_DEVICE_WRAPPER_TYPE",
      "METAL_CAPTURE_ENABLED",
  };
  for (const char* name : forbidden_vars) {
    const char* val = std::getenv(name);
    if (val != nullptr && val[0] != '\0' && std::string_view(val) != "0") {
      reason = std::string("environment variable ") + name + " is set ('" +
               val +
               "'); uninstrumented benchmark refuses to run with "
               "instrumentation, interposers, or validation layers active";
      return false;
    }
  }
  return true;
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  const std::span<char*> args(argv, static_cast<std::size_t>(argc));
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg(args[i]);
    const auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= args.size()) {
        err = std::string("missing value for ") + flag;
        return nullptr;
      }
      return args[++i];
    };
    if (arg == "--model-dir") {
      const char* v = need_val("--model-dir");
      if (v == nullptr) return false;
      opts.model_dir = v;
    } else if (arg == "--store") {
      const char* v = need_val("--store");
      if (v == nullptr) return false;
      opts.store_dir = v;
    } else if (arg == "--config") {
      const char* v = need_val("--config");
      if (v == nullptr) return false;
      opts.config_path = v;
    } else if (arg == "--input-dir") {
      const char* v = need_val("--input-dir");
      if (v == nullptr) return false;
      opts.input_dir = v;
    } else if (arg == "--output") {
      const char* v = need_val("--output");
      if (v == nullptr) return false;
      opts.output_path = v;
    } else if (arg == "--allow-debug-build") {
      opts.allow_debug_build = true;
    } else {
      err = "unknown argument: " + std::string(arg);
      return false;
    }
  }
  if (opts.model_dir.empty() || opts.store_dir.empty() ||
      opts.config_path.empty() || opts.output_path.empty()) {
    err =
        "usage: metallm_metal_segment_bench --model-dir <dir> --store <dir> "
        "--config <json> --output <json>";
    return false;
  }
  return true;
}

bool parse_u32_array(const JsonValue* v, std::string_view field,
                     std::vector<std::uint32_t>& out, std::string& err) {
  if (v == nullptr || !v->is_array() || v->items.empty()) {
    err = "workload config missing non-empty array: " + std::string(field);
    return false;
  }
  out.clear();
  for (const JsonValue& item : v->items) {
    const auto n = item.as_uint64();
    if (!n.has_value() || *n == 0 || *n > UINT32_MAX) {
      err = std::string(field) + " entry must be a positive integer";
      return false;
    }
    out.push_back(static_cast<std::uint32_t>(*n));
  }
  return true;
}

bool parse_case_spec(const JsonValue& obj, bool require_row_counts,
                     LinearCaseSpec& out, std::string& err) {
  if (!obj.is_object()) {
    err = "case entry must be a JSON object";
    return false;
  }
  const auto* name_v = obj.find("name");
  const auto* wl_v = obj.find("workload");
  if (name_v == nullptr || name_v->as_string() == nullptr || wl_v == nullptr ||
      wl_v->as_string() == nullptr) {
    err = "case entry requires 'name' and 'workload'";
    return false;
  }
  out.name = *name_v->as_string();
  out.workload = *wl_v->as_string();
  if (!parse_benchmark_segment(out.workload, out.segment)) {
    err = "unknown benchmark workload: " + out.workload;
    return false;
  }
  out.use_handoff_leases = (out.workload == "vocab-handoff");
  if (const auto* sm_v = obj.find("selection_mode");
      sm_v != nullptr && sm_v->as_string() != nullptr) {
    if (*sm_v->as_string() == "standalone") {
      out.selection_mode = KernelSelectionMode::kStandalone;
    } else if (*sm_v->as_string() == "fused") {
      out.selection_mode = KernelSelectionMode::kFused;
    } else {
      out.selection_mode = KernelSelectionMode::kDefault;
    }
  }
  if (const auto* lv_v = obj.find("linear_variant");
      lv_v != nullptr && lv_v->as_string() != nullptr) {
    if (!parse_linear_variant(*lv_v->as_string(), out.linear_variant)) {
      err = "invalid linear_variant: " + *lv_v->as_string();
      return false;
    }
  }
  if (const auto* xf_v = obj.find("x_file");
      xf_v != nullptr && xf_v->as_string() != nullptr) {
    out.x_file = *xf_v->as_string();
  }
  if (const auto* er_v = obj.find("ext_rows"); er_v != nullptr) {
    if (const auto n = er_v->as_uint64(); n.has_value() && *n <= UINT32_MAX) {
      out.ext_rows = static_cast<std::uint32_t>(*n);
    }
  }
  if (const auto* ri_v = obj.find("use_row_indices"); ri_v != nullptr) {
    if (const auto b = ri_v->as_bool(); b.has_value()) {
      out.use_row_indices = *b;
    }
  }
  if (require_row_counts) {
    if (!parse_u32_array(obj.find("row_counts"), "row_counts", out.row_counts,
                         err)) {
      return false;
    }
  }
  return true;
}

bool load_workload_config(const std::filesystem::path& path,
                          WorkloadConfig& out, std::string& err) {
  std::ifstream in(path);
  if (!in) {
    err = "failed to open workload config: " + path.string();
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  auto parsed = metallm::internal::parse_json(
      ss.str(), JsonLimits{}, Stage::kConfiguration, path.string());
  if (!parsed) {
    err = "failed to parse workload config: " +
          std::string(parsed.error().detail.view());
    return false;
  }
  if (!parsed->is_object()) {
    err = "workload config root must be a JSON object";
    return false;
  }
  const auto req_str = [&](std::string_view key, std::string& dst) -> bool {
    const JsonValue* v = parsed->find(key);
    if (v == nullptr || v->as_string() == nullptr || v->as_string()->empty()) {
      err = "workload config missing string field: " + std::string(key);
      return false;
    }
    dst = *v->as_string();
    return true;
  };
  const auto req_u32 = [&](std::string_view key, std::uint32_t& dst) -> bool {
    const JsonValue* v = parsed->find(key);
    const auto num = (v != nullptr) ? v->as_uint64() : std::nullopt;
    if (!num.has_value() || *num == 0 || *num > UINT32_MAX) {
      err = "workload config missing positive u32 field: " + std::string(key);
      return false;
    }
    dst = static_cast<std::uint32_t>(*num);
    return true;
  };
  if (!req_str("name", out.name) ||
      !req_str("model_family", out.model_family) ||
      !req_str("segment", out.segment)) {
    return false;
  }
  const JsonValue* seed_v = parsed->find("seed");
  const auto seed_num =
      (seed_v != nullptr) ? seed_v->as_uint64() : std::nullopt;
  if (!seed_num.has_value()) {
    err = "workload config missing integer field: seed";
    return false;
  }
  out.seed = *seed_num;

  if (!req_u32("warmup_submissions", out.warmup_submissions) ||
      !req_u32("blocks", out.blocks) ||
      !req_u32("submissions_per_block", out.submissions_per_block) ||
      !req_u32("max_in_flight", out.max_in_flight) ||
      !req_u32("command_slots", out.command_slots)) {
    return false;
  }
  if (out.max_in_flight != 1U) {
    err = "benchmark requires max_in_flight == 1 for single-in-flight timing";
    return false;
  }
  const JsonValue* alt_v = parsed->find("alternate_variant_order_by_block");
  const auto alt_b = (alt_v != nullptr) ? alt_v->as_bool() : std::nullopt;
  if (!alt_b.has_value()) {
    err =
        "workload config missing boolean field: "
        "alternate_variant_order_by_block";
    return false;
  }
  out.alternate_variant_order_by_block = *alt_b;

  if (out.segment == "attention_suite") {
    const auto* cases_v = parsed->find("attention_cases");
    if (cases_v == nullptr || !cases_v->is_array() || cases_v->items.empty()) {
      err = "attention_suite config requires non-empty attention_cases array";
      return false;
    }
    auto parse_u32_vec_allow_zero =
        [](const JsonValue* v, std::vector<std::uint32_t>& dst) -> bool {
      if (v == nullptr || !v->is_array() || v->items.empty()) return false;
      dst.clear();
      for (const JsonValue& it : v->items) {
        const auto n = it.as_uint64();
        if (!n.has_value() || *n > UINT32_MAX) return false;
        dst.push_back(static_cast<std::uint32_t>(*n));
      }
      return true;
    };
    for (const JsonValue& item : cases_v->items) {
      if (!item.is_object()) {
        err = "attention_cases item must be an object";
        return false;
      }
      AttentionBenchCaseSpec ac;
      const auto* nv = item.find("name");
      if (nv == nullptr || nv->as_string() == nullptr) {
        err = "attention_cases item missing name";
        return false;
      }
      ac.name = *nv->as_string();
      if (const auto* kv = item.find("kind");
          kv != nullptr && kv->as_string() != nullptr) {
        ac.kind = *kv->as_string();
      }
      if (const auto* scv = item.find("execution_scope");
          scv != nullptr && scv->as_string() != nullptr) {
        if (*scv->as_string() == "layer-attn") {
          ac.execution_scope = metallm::metal::ExecutionScope::kAttentionLayer;
        } else if (*scv->as_string() == "embed-layer-attn") {
          ac.execution_scope =
              metallm::metal::ExecutionScope::kEmbeddingToAttentionLayer;
        } else {
          err = "invalid attention execution_scope: " + *scv->as_string();
          return false;
        }
      }
      if (const auto* sv = item.find("selection_mode");
          sv != nullptr && sv->as_string() != nullptr) {
        if (*sv->as_string() == "standalone") {
          ac.selection_mode = KernelSelectionMode::kStandalone;
        } else if (*sv->as_string() == "fused") {
          ac.selection_mode = KernelSelectionMode::kFused;
        } else {
          ac.selection_mode = KernelSelectionMode::kDefault;
        }
      }
      if (const auto* dv = item.find("decode_mode");
          dv != nullptr && dv->as_string() != nullptr) {
        if (*dv->as_string() == "split-kv") {
          ac.decode_mode = metallm::metal::AttentionDecodeMode::kSplitKv;
        } else if (*dv->as_string() == "single-pass") {
          ac.decode_mode = metallm::metal::AttentionDecodeMode::kSinglePass;
        } else {
          ac.decode_mode = metallm::metal::AttentionDecodeMode::kDefault;
        }
      }
      if (const auto* ev = item.find("kv_encoding");
          ev != nullptr && ev->as_string() != nullptr &&
          *ev->as_string() == "f16") {
        ac.kv_encoding = metallm::Encoding::kF16;
        ac.kv_access = metallm::runtime::CacheStorageAccess::kSharedCpuGpu;
      }
      if (const auto* sp = item.find("split_kv_partitions"); sp != nullptr) {
        if (const auto v = sp->as_uint64(); v.has_value()) {
          ac.split_kv_partitions = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* qp = item.find("queries_per_simd"); qp != nullptr) {
        if (const auto v = qp->as_uint64(); v.has_value()) {
          ac.queries_per_simd = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* pv = item.find("prefill_variant");
          pv != nullptr && pv->as_string() != nullptr) {
        if (*pv->as_string() == "general") {
          ac.prefill_variant = 1U;
        } else if (*pv->as_string() == "tiled") {
          ac.prefill_variant = 2U;
        }
      }
      if (const auto* mc = item.find("max_context"); mc != nullptr) {
        if (const auto v = mc->as_uint64(); v.has_value()) {
          ac.max_context = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* ms = item.find("max_sequences"); ms != nullptr) {
        if (const auto v = ms->as_uint64(); v.has_value()) {
          ac.max_sequences = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* mb = item.find("max_batch_tokens"); mb != nullptr) {
        if (const auto v = mb->as_uint64(); v.has_value()) {
          ac.max_batch_tokens = static_cast<std::uint32_t>(*v);
        }
      }
      (void)parse_u32_vec_allow_zero(item.find("active_rows"), ac.active_rows);
      (void)parse_u32_vec_allow_zero(item.find("token_counts"),
                                     ac.token_counts);
      (void)parse_u32_vec_allow_zero(item.find("history_lengths"),
                                     ac.history_lengths);
      out.attention_cases.push_back(std::move(ac));
    }
    return true;
  }

  if (out.segment == "decoder_suite") {
    const auto* cases_v = parsed->find("decoder_cases");
    if (cases_v == nullptr || !cases_v->is_array() || cases_v->items.empty()) {
      err = "decoder_suite config requires non-empty decoder_cases array";
      return false;
    }
    auto parse_u32_vec_allow_zero =
        [](const JsonValue* v, std::vector<std::uint32_t>& dst) -> bool {
      if (v == nullptr || !v->is_array() || v->items.empty()) return false;
      dst.clear();
      for (const JsonValue& it : v->items) {
        const auto n = it.as_uint64();
        if (!n.has_value() || *n > UINT32_MAX) return false;
        dst.push_back(static_cast<std::uint32_t>(*n));
      }
      return true;
    };
    for (const JsonValue& item : cases_v->items) {
      if (!item.is_object()) {
        err = "decoder_cases item must be an object";
        return false;
      }
      DecoderBenchCaseSpec dc;
      const auto* nv = item.find("name");
      if (nv == nullptr || nv->as_string() == nullptr) {
        err = "decoder_cases item missing name";
        return false;
      }
      dc.name = *nv->as_string();
      if (const auto* kv = item.find("kind");
          kv != nullptr && kv->as_string() != nullptr) {
        dc.kind = *kv->as_string();
      }
      if (const auto* lv = item.find("layers"); lv != nullptr) {
        if (const auto v = lv->as_uint64(); v.has_value()) {
          dc.layers = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* rv = item.find("residual_mode");
          rv != nullptr && rv->as_string() != nullptr) {
        if (*rv->as_string() == "standalone") {
          dc.residual_mode = metallm::metal::DecoderResidualMode::kStandalone;
        } else if (*rv->as_string() == "fused-residual-rmsnorm") {
          dc.residual_mode =
              metallm::metal::DecoderResidualMode::kFusedResidualRmsNorm;
        } else if (*rv->as_string() == "fused-projection-residual") {
          dc.residual_mode =
              metallm::metal::DecoderResidualMode::kFusedProjectionResidual;
        } else if (*rv->as_string() == "default") {
          dc.residual_mode = metallm::metal::DecoderResidualMode::kDefault;
        } else {
          err = "invalid decoder residual_mode: " + *rv->as_string();
          return false;
        }
      }
      if (const auto* lcb = item.find("layers_per_cb"); lcb != nullptr) {
        if (const auto v = lcb->as_uint64(); v.has_value()) {
          dc.layers_per_cb = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* sv = item.find("selection_mode");
          sv != nullptr && sv->as_string() != nullptr) {
        if (*sv->as_string() == "standalone") {
          dc.selection_mode = KernelSelectionMode::kStandalone;
        } else if (*sv->as_string() == "fused") {
          dc.selection_mode = KernelSelectionMode::kFused;
        } else {
          dc.selection_mode = KernelSelectionMode::kDefault;
        }
      }
      if (const auto* dv = item.find("decode_mode");
          dv != nullptr && dv->as_string() != nullptr) {
        if (*dv->as_string() == "split-kv") {
          dc.decode_mode = metallm::metal::AttentionDecodeMode::kSplitKv;
        } else if (*dv->as_string() == "single-pass") {
          dc.decode_mode = metallm::metal::AttentionDecodeMode::kSinglePass;
        } else {
          dc.decode_mode = metallm::metal::AttentionDecodeMode::kDefault;
        }
      }
      if (const auto* sp = item.find("split_kv_partitions"); sp != nullptr) {
        if (const auto v = sp->as_uint64(); v.has_value()) {
          dc.split_kv_partitions = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* mc = item.find("max_context"); mc != nullptr) {
        if (const auto v = mc->as_uint64(); v.has_value()) {
          dc.max_context = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* ms = item.find("max_sequences"); ms != nullptr) {
        if (const auto v = ms->as_uint64(); v.has_value()) {
          dc.max_sequences = static_cast<std::uint32_t>(*v);
        }
      }
      if (const auto* mb = item.find("max_batch_tokens"); mb != nullptr) {
        if (const auto v = mb->as_uint64(); v.has_value()) {
          dc.max_batch_tokens = static_cast<std::uint32_t>(*v);
        }
      }
      (void)parse_u32_vec_allow_zero(item.find("active_rows"), dc.active_rows);
      (void)parse_u32_vec_allow_zero(item.find("token_counts"),
                                     dc.token_counts);
      (void)parse_u32_vec_allow_zero(item.find("history_lengths"),
                                     dc.history_lengths);
      out.decoder_cases.push_back(std::move(dc));
    }
    return true;
  }

  if (out.segment == "full_model_suite") {
    auto parse_u32_vec = [](const JsonValue* v,
                            std::vector<std::uint32_t>& dst) {
      if (v == nullptr || !v->is_array() || v->items.empty()) return;
      dst.clear();
      for (const JsonValue& it : v->items) {
        if (const auto n = it.as_uint64(); n.has_value() && *n <= UINT32_MAX) {
          dst.push_back(static_cast<std::uint32_t>(*n));
        }
      }
    };
    parse_u32_vec(parsed->find("project_batch_sizes"),
                  out.full_model.project_batch_sizes);
    parse_u32_vec(parsed->find("norm_compare_batch_sizes"),
                  out.full_model.norm_compare_batch_sizes);
    parse_u32_vec(parsed->find("decode_batch_sizes"),
                  out.full_model.decode_batch_sizes);
    parse_u32_vec(parsed->find("decode_histories"),
                  out.full_model.decode_histories);
    if (const auto* mc = parsed->find("max_context"); mc != nullptr) {
      if (const auto v = mc->as_uint64(); v.has_value()) {
        out.full_model.max_context = static_cast<std::uint32_t>(*v);
      }
    }
    if (const auto* mb = parsed->find("max_batch_tokens"); mb != nullptr) {
      if (const auto v = mb->as_uint64(); v.has_value()) {
        out.full_model.max_batch_tokens = static_cast<std::uint32_t>(*v);
      }
    }
    if (const auto* sp = parsed->find("split_kv_partitions"); sp != nullptr) {
      if (const auto v = sp->as_uint64(); v.has_value()) {
        out.full_model.split_kv_partitions = static_cast<std::uint32_t>(*v);
      }
    }
    return true;
  }

  if (out.segment == "linear_suite") {
    if (const auto* cases_v = parsed->find("cases");
        cases_v != nullptr && cases_v->is_array()) {
      for (const JsonValue& item : cases_v->items) {
        LinearCaseSpec c;
        if (!parse_case_spec(item, true, c, err)) {
          return false;
        }
        out.cases.push_back(std::move(c));
      }
    }
    if (const auto* comps_v = parsed->find("comparisons");
        comps_v != nullptr && comps_v->is_array()) {
      for (const JsonValue& item : comps_v->items) {
        if (!item.is_object()) {
          err = "comparison entry must be an object";
          return false;
        }
        LinearComparisonSpec cmp;
        const auto* nv = item.find("name");
        const auto* av = item.find("a");
        const auto* bv = item.find("b");
        if (nv == nullptr || nv->as_string() == nullptr || av == nullptr ||
            bv == nullptr) {
          err = "comparison entry requires name, a, b, and row_counts";
          return false;
        }
        cmp.name = *nv->as_string();
        if (!parse_case_spec(*av, false, cmp.a, err) ||
            !parse_case_spec(*bv, false, cmp.b, err) ||
            !parse_u32_array(item.find("row_counts"), "row_counts",
                             cmp.row_counts, err)) {
          return false;
        }
        out.comparisons.push_back(std::move(cmp));
      }
    }
    if (out.cases.empty() && out.comparisons.empty()) {
      err = "linear_suite config requires non-empty cases or comparisons";
      return false;
    }
  } else {
    if (!parse_u32_array(parsed->find("token_counts"), "token_counts",
                         out.token_counts, err) ||
        !req_u32("sequences_per_size", out.sequences_per_size)) {
      return false;
    }
  }
  return true;
}

std::string describe_backing_mode(const metallm::runtime::LoadPlan& plan) {
  const bool mapped = !plan.mapped_source_weights().spans.empty();
  const bool has_tx = !plan.transform_assets().empty();
  bool any_cpu_visible_output = false;
  for (const auto& pl : plan.scratch_layout().placements) {
    if (pl.role == metallm::runtime::ScratchBufferRole::kOutputHandoff &&
        pl.cpu_visible) {
      any_cpu_visible_output = true;
    }
  }
  return std::string(mapped ? "zero_copy_mapped" : "copied") +
         (has_tx ? "+derived_concat" : "+zero_derived_copy") +
         (any_cpu_visible_output ? "+shared_outputs"
                                 : "+private_device_outputs");
}

std::vector<metallm::inference::BatchScratchLease> build_slot0_leases(
    const metallm::runtime::LoadPlan& plan,
    metallm::runtime::ExecutionPhase phase) {
  std::vector<metallm::inference::BatchScratchLease> leases;
  for (const auto& p : plan.scratch_layout().placements) {
    if (p.target != metallm::runtime::ExecutionTarget::kMetal ||
        p.phase != phase || p.slot_index != 0U) {
      continue;
    }
    if (p.role == metallm::runtime::ScratchBufferRole::kOutputHandoff ||
        p.role == metallm::runtime::ScratchBufferRole::kStaging) {
      leases.push_back(metallm::inference::BatchScratchLease{
          .buffer_id = p.buffer_id,
          .arena_id = p.arena_id,
          .offset = p.offset,
          .size_bytes = p.size_bytes,
          .phase = p.phase,
          .target = p.target,
          .role = p.role,
          .slot_index = p.slot_index,
      });
    }
  }
  return leases;
}

std::vector<metallm::inference::BatchScratchLease> build_handoff_leases(
    const metallm::runtime::LoadPlan& plan) {
  std::vector<metallm::inference::BatchScratchLease> leases;
  for (const auto& p : plan.scratch_layout().placements) {
    if (p.target != metallm::runtime::ExecutionTarget::kMetal ||
        p.phase != metallm::runtime::ExecutionPhase::kHandoff ||
        p.role != metallm::runtime::ScratchBufferRole::kOutputHandoff) {
      continue;
    }
    leases.push_back(metallm::inference::BatchScratchLease{
        .buffer_id = p.buffer_id,
        .arena_id = p.arena_id,
        .offset = p.offset,
        .size_bytes = p.size_bytes,
        .phase = p.phase,
        .target = p.target,
        .role = p.role,
        .slot_index = p.slot_index,
    });
  }
  std::sort(leases.begin(), leases.end(), [](const auto& a, const auto& b) {
    return a.slot_index < b.slot_index;
  });
  return leases;
}

std::filesystem::path resolve_x_file_path(
    const std::filesystem::path& configured,
    const std::filesystem::path& input_dir) {
  if (configured.empty()) {
    return configured;
  }
  if (configured.is_absolute() || input_dir.empty()) {
    return configured;
  }
  std::filesystem::path under_input = input_dir / configured;
  if (std::filesystem::exists(under_input)) {
    return under_input;
  }
  return configured;
}

std::string sha256_file_if_exists(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    return {};
  }
  const auto sz = in.tellg();
  if (sz < 0) {
    return {};
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::byte> bytes(static_cast<std::size_t>(sz));
  if (sz > 0) {
    in.read(reinterpret_cast<char*>(bytes.data()), sz);
    if (!in) {
      return {};
    }
  }
  return metallm::internal::to_hex(metallm::internal::sha256(bytes));
}

struct XFileLoadSpec {
  std::filesystem::path x_file;
  std::uint32_t k_dim = 0;
  std::uint32_t requested_ext_rows = 0;
};

bool load_x_file_bytes(const XFileLoadSpec& spec,
                       std::vector<std::byte>& out_bytes,
                       std::uint32_t& out_ext_rows, std::string& err) {
  std::ifstream in(spec.x_file, std::ios::binary | std::ios::ate);
  if (!in) {
    err = "failed to open x_file: " + spec.x_file.string();
    return false;
  }
  const auto sz = in.tellg();
  if (sz <= 0) {
    err = "x_file is empty: " + spec.x_file.string();
    return false;
  }
  in.seekg(0, std::ios::beg);
  out_bytes.resize(static_cast<std::size_t>(sz));
  in.read(reinterpret_cast<char*>(out_bytes.data()), sz);
  if (!in) {
    err = "failed to read x_file: " + spec.x_file.string();
    return false;
  }
  const std::uint64_t row_bytes = static_cast<std::uint64_t>(spec.k_dim) * 2ULL;
  if (out_bytes.size() % row_bytes != 0ULL) {
    err = "x_file byte length not divisible by K*2: " + spec.x_file.string();
    return false;
  }
  const auto file_rows =
      static_cast<std::uint32_t>(out_bytes.size() / row_bytes);
  if (spec.requested_ext_rows == 0U) {
    out_ext_rows = file_rows;
  } else if (spec.requested_ext_rows <= file_rows) {
    out_ext_rows = spec.requested_ext_rows;
    out_bytes.resize(static_cast<std::size_t>(spec.requested_ext_rows) *
                     row_bytes);
  } else {
    err = "ext_rows exceeds x_file row count: " + spec.x_file.string();
    return false;
  }
  return true;
}

bool prepare_benchmark_variant(
    const metallm::models::ModelStore& store,
    const metallm::models::ResolvedModel& model,
    const metallm::runtime::DeviceCapabilities& device,
    std::uint32_t max_batch_tokens, const WorkloadConfig& cfg,
    const std::filesystem::path& input_dir, const LinearCaseSpec& spec,
    PreparedVariant& out, std::string& err) {
  const bool uses_ext = segment_uses_external_input(spec.segment);
  std::vector<std::byte> ext_bytes;
  std::uint32_t effective_ext_rows = spec.ext_rows;
  std::string resolved_x_path;
  std::string x_sha256;
  if (uses_ext) {
    const std::uint32_t k_dim =
        external_input_k_dim(spec.segment, model.hidden_size);
    const std::filesystem::path x_path =
        resolve_x_file_path(spec.x_file, input_dir);
    if (!x_path.empty()) {
      resolved_x_path = x_path.string();
      if (!load_x_file_bytes(XFileLoadSpec{.x_file = x_path,
                                           .k_dim = k_dim,
                                           .requested_ext_rows = spec.ext_rows},
                             ext_bytes, effective_ext_rows, err)) {
        return false;
      }
      x_sha256 =
          metallm::internal::to_hex(metallm::internal::sha256(ext_bytes));
    } else if (effective_ext_rows == 0U) {
      effective_ext_rows = max_batch_tokens;
    }
  }

  BenchmarkExecutionOptions bench_opts;
  bench_opts.base.selection_mode = spec.selection_mode;
  bench_opts.base.max_in_flight_submissions = cfg.max_in_flight;
  bench_opts.base.command_slots = cfg.command_slots;
  bench_opts.segment = spec.segment;
  bench_opts.linear_variant = spec.linear_variant;
  bench_opts.external_input_rows =
      spec.use_handoff_leases ? 0U : effective_ext_rows;
  bench_opts.use_row_indices = spec.use_row_indices;
  bench_opts.use_handoff_leases = spec.use_handoff_leases;

  auto impl = make_segment_benchmark_execution(bench_opts);
  metallm::runtime::ExecutionRegistry registry;
  registry.add(impl);

  metallm::runtime::WorkloadSettings ws;
  ws.cache_budget_bytes = 512ULL << 20U;
  ws.worker_limit = 1;
  ws.max_context_tokens = std::max<std::uint32_t>(512U, max_batch_tokens);
  ws.max_batch_tokens = max_batch_tokens;

  auto configured = metallm::runtime::configure_model(
      store, model, device, registry, ws, std::stop_token{});
  if (!configured) {
    err = "configure_model failed for " + spec.name + ": " +
          std::string(configured.error().detail.view());
    return false;
  }

  auto loaded = metallm::runtime::load_active_configuration(store, model,
                                                            device, registry);
  if (!loaded) {
    err = "load_active_configuration failed for " + spec.name + ": " +
          std::string(loaded.error().detail.view());
    return false;
  }

  auto ledger = std::make_unique<metallm::runtime::ReservationLedger>(
      device.recommended_max_working_set, device.recommended_max_working_set);
  const metallm::runtime::Assessment assessment =
      metallm::runtime::assess(*loaded, model, device, registry, *ledger);
  if (assessment.status != metallm::runtime::Assessment::Status::kEligible ||
      !assessment.plan.has_value()) {
    err = "assess failed for " + spec.name +
          (assessment.reasons.empty() ? ""
                                      : (": " + assessment.reasons[0].message));
    return false;
  }

  const metallm::runtime::LoadPlan& plan = *assessment.plan;
  auto reservation = ledger->reserve(plan);
  if (!reservation) {
    err = "reserve failed for " + spec.name + ": " +
          std::string(reservation.error().detail.view());
    return false;
  }

  auto prepared = metallm::runtime::prepare(
      model, plan, std::move(*reservation), *impl, store, std::stop_token{});
  if (!prepared) {
    err = "prepare failed for " + spec.name + ": " +
          std::string(prepared.error().detail.view());
    return false;
  }

  auto latch = std::make_unique<CompletionLatch>();
  BenchmarkExecutorOptions exec_opts;
  exec_opts.max_in_flight_submissions = cfg.max_in_flight;
  exec_opts.slot_count = cfg.command_slots;
  if (!spec.use_handoff_leases) {
    exec_opts.external_input_bf16 = ext_bytes;
  }
  exec_opts.last_gpu_us = &latch->last_gpu_us;

  auto executor = create_segment_benchmark_executor(*prepared, exec_opts);
  if (!executor) {
    err = "create_segment_benchmark_executor failed for " + spec.name + ": " +
          std::string(executor.error().detail.view());
    return false;
  }

  const metallm::runtime::ExecutionPhase work_phase =
      spec.use_handoff_leases
          ? metallm::runtime::ExecutionPhase::kProjectAndSample
          : metallm::runtime::ExecutionPhase::kPrefill;
  out.leases = build_slot0_leases(plan, work_phase);

  if (spec.use_handoff_leases) {
    out.handoff_leases = build_handoff_leases(plan);
    if (out.handoff_leases.size() < max_batch_tokens) {
      err = "handoff plan has fewer handoff slots than max_batch_tokens";
      return false;
    }
    const std::uint64_t row_bytes = model.hidden_size * 2ULL;
    const std::size_t avail_rows =
        ext_bytes.empty() ? 0U : (ext_bytes.size() / row_bytes);
    if (avail_rows < max_batch_tokens) {
      err = "vocab-handoff x_file has fewer rows than max_batch_tokens";
      return false;
    }
    for (std::uint32_t h = 0; h < max_batch_tokens; ++h) {
      auto w = write_benchmark_handoff_row(
          **prepared, out.handoff_leases[h],
          std::span<const std::byte>(ext_bytes.data() + h * row_bytes,
                                     row_bytes));
      if (!w) {
        err = "write_benchmark_handoff_row failed: " +
              std::string(w.error().detail.view());
        return false;
      }
    }
    out.handoff_submit_leases = out.leases;
    out.handoff_submit_leases.insert(out.handoff_submit_leases.end(),
                                     out.handoff_leases.begin(),
                                     out.handoff_leases.end());
    out.handoff_rows_buf.resize(max_batch_tokens);
    for (std::uint32_t h = 0; h < max_batch_tokens; ++h) {
      metallm::inference::BatchRow r{};
      r.turn_id = 1000ULL + h;
      r.slot_index = h;
      r.phase = metallm::inference::BatchRowPhase::kProjectAndSample;
      r.valid_tokens = 0;
      r.padded_tokens = 0;
      r.sample_next_token = true;
      r.uses_retained_logits = false;
      r.handoff_lease = out.handoff_leases[h];
      out.handoff_rows_buf[h] = r;
    }
  }

  out.name = spec.name;
  out.segment = spec.segment;
  out.mode = spec.selection_mode;
  out.linear_variant = spec.linear_variant;
  out.uses_external_x = uses_ext;
  out.use_row_indices = spec.use_row_indices;
  out.use_handoff_leases = spec.use_handoff_leases;
  out.ext_rows = effective_ext_rows;
  out.x_file_resolved = std::move(resolved_x_path);
  out.x_file_sha256 = std::move(x_sha256);
  out.impl = std::move(impl);
  out.ledger = std::move(ledger);
  out.prepared = std::move(*prepared);
  out.latch = std::move(latch);
  out.executor = std::move(*executor);
  out.backing_mode = describe_backing_mode(plan);
  out.steady_bytes = plan.estimate().steady_bytes();
  out.metal_steady_bytes = plan.estimate().metal_steady_bytes;
  out.scratch_bytes = plan.estimate().scratch_bytes;
  out.transform_asset_count = plan.transform_assets().size();
  return true;
}

struct SubmissionRequest {
  std::span<const std::uint32_t> tokens;
  std::uint32_t row_count = 0;
  std::uint64_t submission_id = 0;
};

struct SubmissionTiming {
  double wall_us = 0.0;
  double gpu_us = 0.0;
};

bool execute_timed_submission(const PreparedVariant& variant,
                              const SubmissionRequest& req,
                              SubmissionTiming& timing, std::string& err) {
  CompletionLatch& latch = *variant.latch;
  latch.last_gpu_us.store(-1.0, std::memory_order_relaxed);

  metallm::inference::BatchRow single_row{};
  metallm::inference::BatchSubmission submission{};
  submission.submission_id = req.submission_id;
  submission.submission_slot = 0;
  submission.model = &variant.prepared->model();
  submission.prepared_model = variant.prepared.get();
  submission.target = metallm::runtime::ExecutionTarget::kMetal;

  std::size_t outcome_count = 1;
  if (variant.use_handoff_leases) {
    if (req.row_count > variant.handoff_rows_buf.size() ||
        req.row_count > latch.outcomes.size()) {
      err = "handoff row_count exceeds preallocated benchmark buffer";
      return false;
    }
    submission.phase = metallm::runtime::ExecutionPhase::kProjectAndSample;
    submission.total_valid_tokens = 0;
    submission.total_padded_tokens = 0;
    submission.rows = std::span<const metallm::inference::BatchRow>(
        variant.handoff_rows_buf.data(), req.row_count);
    submission.scratch_leases =
        std::span<const metallm::inference::BatchScratchLease>(
            variant.handoff_submit_leases.data(),
            variant.leases.size() + req.row_count);
    outcome_count = req.row_count;
  } else {
    single_row.turn_id = req.submission_id;
    single_row.slot_index = 0;
    single_row.phase = metallm::inference::BatchRowPhase::kPrefillChunk;
    single_row.input_tokens = req.tokens;
    single_row.start_position = 0;
    single_row.valid_tokens = req.row_count;
    single_row.padded_tokens = req.row_count;
    single_row.is_final_chunk = true;
    submission.phase = metallm::runtime::ExecutionPhase::kPrefill;
    submission.total_valid_tokens = req.row_count;
    submission.total_padded_tokens = req.row_count;
    submission.rows =
        std::span<const metallm::inference::BatchRow>(&single_row, 1U);
    submission.scratch_leases = variant.leases;
  }

  auto completion =
      metallm::inference::scheduler_internal::BatchCompletionFactory::make(
          &latch, &CompletionLatch::on_complete,
          metallm::inference::BatchSubmissionKey{.slot = 0,
                                                 .id = req.submission_id},
          std::span<metallm::inference::BatchRowOutcome>(latch.outcomes.data(),
                                                         outcome_count));

  const auto t0 = std::chrono::steady_clock::now();
  const auto submitted =
      variant.executor->submit_batch(submission, std::move(completion));
  if (!submitted) {
    // NOLINTNEXTLINE(bugprone-use-after-move)
    if (!completion) {
      err = "submit_batch refused submission but consumed BatchCompletion";
      return false;
    }
    // NOLINTNEXTLINE(bugprone-use-after-move)
    metallm::inference::scheduler_internal::BatchCompletionFactory::disarm(
        completion);
    err =
        "submit_batch failed: " + std::string(submitted.error().detail.view());
    return false;
  }
  metallm::inference::BatchCompletionStatus status{};
  {
    std::unique_lock lock(latch.mutex);
    const bool finished = latch.cv.wait_for(
        lock, std::chrono::seconds(10),
        [&] { return latch.completed_id == req.submission_id; });
    if (!finished) {
      err = "timed out waiting for Metal 4 completion on submission " +
            std::to_string(req.submission_id) + " (" + variant.name + ")";
      return false;
    }
    status = latch.status;
  }
  const auto t1 = std::chrono::steady_clock::now();

  if (!status.ok) {
    err = "segment completion failed (status.ok=false, status.error_code=" +
          std::to_string(static_cast<int>(status.error_code)) +
          ", detail=" + std::string(status.detail) + ")";
    return false;
  }
  timing.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  timing.gpu_us = latch.last_gpu_us.load(std::memory_order_acquire);
  return true;
}

struct BlockRunParams {
  std::uint32_t token_count = 0;
  std::uint32_t count = 0;
  std::uint32_t block_index = 0;
  std::uint32_t order_in_block = 0;
};

bool run_block(const PreparedVariant& variant,
               const std::vector<std::vector<std::uint32_t>>& sequences,
               const BlockRunParams& params, std::uint64_t& next_submission_id,
               BlockStats& out, std::string& err) {
  out.block_index = params.block_index;
  out.order_in_block = params.order_in_block;
  out.samples_us.clear();
  out.gpu_samples_us.clear();
  out.gpu_samples_missing_count = 0;
  out.samples_us.reserve(params.count);
  out.gpu_samples_us.reserve(params.count);

  double total_us = 0.0;
  double total_gpu_us = 0.0;
  std::uint64_t valid_gpu_count = 0;
  for (std::uint32_t i = 0; i < params.count; ++i) {
    std::span<const std::uint32_t> tok_span{};
    if (!sequences.empty()) {
      tok_span = sequences[i % sequences.size()];
    }
    SubmissionTiming timing{};
    const std::uint64_t sub_id = next_submission_id++;
    if (!execute_timed_submission(
            variant,
            SubmissionRequest{.tokens = tok_span,
                              .row_count = params.token_count,
                              .submission_id = sub_id},
            timing, err)) {
      return false;
    }
    out.samples_us.push_back(timing.wall_us);
    out.gpu_samples_us.push_back(timing.gpu_us);
    total_us += timing.wall_us;
    if (timing.gpu_us >= 0.0) {
      total_gpu_us += timing.gpu_us;
      ++valid_gpu_count;
    } else {
      ++out.gpu_samples_missing_count;
    }
  }

  std::vector<double> sorted = out.samples_us;
  std::sort(sorted.begin(), sorted.end());
  out.p50_us = percentile_sorted(sorted, 0.50);
  out.p95_us = percentile_sorted(sorted, 0.95);
  out.mean_us = total_us / static_cast<double>(params.count);
  out.total_elapsed_us = total_us;
  const double total_rows = static_cast<double>(params.count) *
                            static_cast<double>(params.token_count);
  out.input_rows_per_sec =
      total_us > 0.0 ? (total_rows / (total_us * 1e-6)) : 0.0;

  std::vector<double> gpu_sorted;
  gpu_sorted.reserve(out.gpu_samples_us.size());
  for (const double g : out.gpu_samples_us) {
    if (g >= 0.0) {
      gpu_sorted.push_back(g);
    }
  }
  std::sort(gpu_sorted.begin(), gpu_sorted.end());
  out.gpu_p50_us = percentile_sorted(gpu_sorted, 0.50);
  out.gpu_p95_us = percentile_sorted(gpu_sorted, 0.95);
  out.gpu_mean_us = valid_gpu_count > 0
                        ? (total_gpu_us / static_cast<double>(valid_gpu_count))
                        : 0.0;
  return true;
}

void summarize_variant_size(std::uint32_t token_count,
                            const std::string& variant_name,
                            std::vector<BlockStats> blocks,
                            VariantSizeResult& out) {
  out.token_count = token_count;
  out.variant = variant_name;
  out.blocks = std::move(blocks);

  std::vector<double> all_samples;
  std::vector<double> all_gpu;
  std::vector<double> block_p50s;
  std::vector<double> gpu_block_p50s;
  double total_us = 0.0;
  std::uint64_t total_submissions = 0;
  std::uint64_t missing_gpu = 0;
  for (const BlockStats& b : out.blocks) {
    all_samples.insert(all_samples.end(), b.samples_us.begin(),
                       b.samples_us.end());
    for (const double g : b.gpu_samples_us) {
      if (g >= 0.0) {
        all_gpu.push_back(g);
      }
    }
    missing_gpu += b.gpu_samples_missing_count;
    block_p50s.push_back(b.p50_us);
    gpu_block_p50s.push_back(b.gpu_p50_us);
    total_us += b.total_elapsed_us;
    total_submissions += b.samples_us.size();
  }
  out.sample_count = all_samples.size();
  out.gpu_sample_count = all_gpu.size();
  out.gpu_samples_missing_count = missing_gpu;
  std::sort(all_samples.begin(), all_samples.end());
  out.p50_us = percentile_sorted(all_samples, 0.50);
  out.p95_us = percentile_sorted(all_samples, 0.95);
  out.min_us = all_samples.empty() ? 0.0 : all_samples.front();
  out.max_us = all_samples.empty() ? 0.0 : all_samples.back();
  out.total_elapsed_us = total_us;
  const double total_rows =
      static_cast<double>(total_submissions) * static_cast<double>(token_count);
  out.input_rows_per_sec =
      total_us > 0.0 ? (total_rows / (total_us * 1e-6)) : 0.0;

  std::sort(all_gpu.begin(), all_gpu.end());
  out.gpu_p50_us = percentile_sorted(all_gpu, 0.50);
  out.gpu_p95_us = percentile_sorted(all_gpu, 0.95);
  out.gpu_min_us = all_gpu.empty() ? 0.0 : all_gpu.front();
  out.gpu_max_us = all_gpu.empty() ? 0.0 : all_gpu.back();

  if (!block_p50s.empty()) {
    const auto [mn, mx] =
        std::minmax_element(block_p50s.begin(), block_p50s.end());
    out.block_p50_min_us = *mn;
    out.block_p50_max_us = *mx;
    out.block_p50_spread_pct =
        out.p50_us > 0.0 ? ((*mx - *mn) / out.p50_us) * 100.0 : 0.0;
    const double mean =
        std::accumulate(block_p50s.begin(), block_p50s.end(), 0.0) /
        static_cast<double>(block_p50s.size());
    double var = 0.0;
    for (const double v : block_p50s) {
      const double d = v - mean;
      var += d * d;
    }
    const double stddev =
        std::sqrt(var / static_cast<double>(block_p50s.size()));
    out.block_p50_cv_pct = mean > 0.0 ? (stddev / mean) * 100.0 : 0.0;
  }
  if (!gpu_block_p50s.empty()) {
    const auto [gmn, gmx] =
        std::minmax_element(gpu_block_p50s.begin(), gpu_block_p50s.end());
    out.gpu_block_p50_min_us = *gmn;
    out.gpu_block_p50_max_us = *gmx;
    out.gpu_block_p50_spread_pct =
        out.gpu_p50_us > 0.0 ? ((*gmx - *gmn) / out.gpu_p50_us) * 100.0 : 0.0;
  }
}

void write_variant_summary_json(std::ostringstream& os,
                                const VariantSizeResult& v) {
  os << "{"
     << "\"sample_count\":" << v.sample_count << ","
     << "\"gpu_sample_count\":" << v.gpu_sample_count << ","
     << "\"gpu_samples_missing_count\":" << v.gpu_samples_missing_count << ","
     << "\"p50_us\":" << std::fixed << std::setprecision(3) << v.p50_us << ","
     << "\"p95_us\":" << v.p95_us << ","
     << "\"min_us\":" << v.min_us << ","
     << "\"max_us\":" << v.max_us << ","
     << "\"gpu_p50_us\":" << v.gpu_p50_us << ","
     << "\"gpu_p95_us\":" << v.gpu_p95_us << ","
     << "\"gpu_min_us\":" << v.gpu_min_us << ","
     << "\"gpu_max_us\":" << v.gpu_max_us << ","
     << "\"total_elapsed_us\":" << v.total_elapsed_us << ","
     << "\"input_rows_per_sec\":" << std::setprecision(1)
     << v.input_rows_per_sec << ","
     << "\"block_p50_min_us\":" << std::setprecision(3) << v.block_p50_min_us
     << ","
     << "\"block_p50_max_us\":" << v.block_p50_max_us << ","
     << "\"block_p50_spread_pct\":" << std::setprecision(2)
     << v.block_p50_spread_pct << ","
     << "\"block_p50_cv_pct\":" << v.block_p50_cv_pct << ","
     << "\"gpu_block_p50_min_us\":" << std::setprecision(3)
     << v.gpu_block_p50_min_us << ","
     << "\"gpu_block_p50_max_us\":" << v.gpu_block_p50_max_us << ","
     << "\"gpu_block_p50_spread_pct\":" << std::setprecision(2)
     << v.gpu_block_p50_spread_pct << ","
     << "\"block_p50s_us\":[";
  for (std::size_t i = 0; i < v.blocks.size(); ++i) {
    if (i > 0) os << ",";
    os << std::setprecision(3) << v.blocks[i].p50_us;
  }
  os << "],\"gpu_block_p50s_us\":[";
  for (std::size_t i = 0; i < v.blocks.size(); ++i) {
    if (i > 0) os << ",";
    os << std::setprecision(3) << v.blocks[i].gpu_p50_us;
  }
  os << "]}";
}

void write_environment_json(
    std::ostringstream& os,
    const metallm::runtime::DeviceCapabilities& device) {
  struct utsname uts{};
  const bool have_uts = (::uname(&uts) == 0);
  const std::string chip_brand =
      query_sysctl_string("machdep.cpu.brand_string");
  const std::uint64_t mem_bytes = query_sysctl_u64("hw.memsize");
  os << "  \"environment\": {\n";
  os << "    \"chip\": \"" << json_escape(chip_brand) << "\",\n";
  os << "    \"physical_memory_bytes\": " << mem_bytes << ",\n";
  os << "    \"metal_device_name\": \"" << json_escape(device.name) << "\",\n";
  os << "    \"metal_registry_id\": " << device.registry_id << ",\n";
  os << "    \"recommended_max_working_set_bytes\": "
     << device.recommended_max_working_set << ",\n";
  os << "    \"supports_metal4\": "
     << (device.supports_metal4 ? "true" : "false") << ",\n";
  os << "    \"apple_families\": [";
  for (std::size_t i = 0; i < device.apple_families.size(); ++i) {
    if (i > 0) os << ", ";
    os << device.apple_families[i];
  }
  os << "],\n";
  os << "    \"os_major_version\": " << device.os_major_version << ",\n";
  os << "    \"os_minor_version\": " << device.os_minor_version << ",\n";
  os << "    \"os_build\": \"" << json_escape(device.os_build) << "\",\n";
  os << "    \"kernel_release\": \""
     << json_escape(have_uts ? uts.release : "unknown") << "\",\n";
  os << "    \"compiler\": \"" << json_escape(__clang_version__) << "\",\n";
  os << "    \"build_type\": \"" << json_escape(METALLM_BENCH_BUILD_TYPE)
     << "\",\n";
  os << "    \"cxx_flags\": \"" << json_escape(METALLM_BENCH_CXX_FLAGS)
     << "\",\n";
  os << "    \"metallm_diagnostics\": false,\n";
  os << "    \"metallm_sanitizers\": false,\n";
  os << "    \"mtl_debug_layer\": false,\n";
  os << "    \"dyld_insert_libraries\": \"\"\n";
  os << "  },\n";
}

bool write_atomic_file(const std::filesystem::path& output_path,
                       const std::string& body, std::string& err) {
  std::error_code ec;
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path(), ec);
    if (ec) {
      err = "failed to create output directory: " + ec.message();
      return false;
    }
  }
  const std::filesystem::path tmp_path =
      output_path.string() + ".tmp." +
      std::to_string(static_cast<std::uint64_t>(::getpid()));
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      err = "failed to write benchmark results: " + tmp_path.string();
      return false;
    }
    out.write(body.data(), static_cast<std::streamsize>(body.size()));
    out.flush();
    if (!out.good()) {
      std::filesystem::remove(tmp_path, ec);
      err = "I/O error writing benchmark results: " + tmp_path.string();
      return false;
    }
  }
  std::filesystem::rename(tmp_path, output_path, ec);
  if (ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    err = "failed to publish benchmark results: " + ec.message();
    return false;
  }
  return true;
}

bool write_embed_results_json(
    const std::filesystem::path& output_path, const CliOptions& cli,
    const WorkloadConfig& cfg,
    const metallm::runtime::DeviceCapabilities& device,
    const metallm::models::ResolvedModel& model,
    const PreparedVariant& standalone, const PreparedVariant& fused,
    const std::vector<SizeComparison>& results, std::string& err) {
  float rms_norm_eps = 0.0F;
  if (!model.layers.empty()) {
    if (const auto* res = std::get_if<metallm::models::StandardResidualSpec>(
            &model.layers[0].residual)) {
      rms_norm_eps = static_cast<float>(res->pre_mixer_norm.epsilon);
    }
  }

  std::ostringstream os;
  os << "{\n";
  os << "  \"schema_version\": 2,\n";
  os << "  \"workload\": {\n";
  os << "    \"name\": \"" << json_escape(cfg.name) << "\",\n";
  os << "    \"config_path\": \"" << json_escape(cli.config_path.string())
     << "\",\n";
  os << "    \"model_family\": \"" << json_escape(cfg.model_family) << "\",\n";
  os << "    \"segment\": \"" << json_escape(cfg.segment) << "\",\n";
  os << "    \"seed\": " << cfg.seed << ",\n";
  os << "    \"token_counts\": [";
  for (std::size_t i = 0; i < cfg.token_counts.size(); ++i) {
    if (i > 0) os << ", ";
    os << cfg.token_counts[i];
  }
  os << "],\n";
  os << "    \"sequences_per_size\": " << cfg.sequences_per_size << ",\n";
  os << "    \"warmup_submissions\": " << cfg.warmup_submissions << ",\n";
  os << "    \"blocks\": " << cfg.blocks << ",\n";
  os << "    \"submissions_per_block\": " << cfg.submissions_per_block << ",\n";
  os << "    \"alternate_variant_order_by_block\": "
     << (cfg.alternate_variant_order_by_block ? "true" : "false") << ",\n";
  os << "    \"max_in_flight\": " << cfg.max_in_flight << ",\n";
  os << "    \"command_slots\": " << cfg.command_slots << "\n";
  os << "  },\n";

  write_environment_json(os, device);

  os << "  \"model\": {\n";
  os << "    \"source_dir\": \"" << json_escape(cli.model_dir.string())
     << "\",\n";
  os << "    \"artifact_id\": \"" << json_escape(model.artifact.manifest.id.hex)
     << "\",\n";
  os << "    \"family\": \"" << json_escape(model.family) << "\",\n";
  os << "    \"hidden_size\": " << model.hidden_size << ",\n";
  os << "    \"vocabulary_size\": " << model.vocabulary_size << ",\n";
  os << "    \"layer_count\": " << model.layers.size() << ",\n";
  os << "    \"rms_norm_eps\": " << std::scientific << std::setprecision(6)
     << rms_norm_eps << ",\n";
  os << "    \"weight_encoding\": \"BF16\",\n";
  os << "    \"output_storage\": \"private_device_bf16\",\n";
  os << "    \"standalone_backing_mode\": \""
     << json_escape(standalone.backing_mode) << "\",\n";
  os << "    \"fused_backing_mode\": \"" << json_escape(fused.backing_mode)
     << "\",\n";
  os << "    \"standalone_steady_bytes\": " << standalone.steady_bytes << ",\n";
  os << "    \"fused_steady_bytes\": " << fused.steady_bytes << "\n";
  os << "  },\n";

  os << "  \"measurement\": {\n";
  os << "    \"host_metric\": \"host_observed_segment_latency_us\",\n";
  os << "    \"gpu_metric\": \"mtl4_commit_feedback_gpu_duration_us\",\n";
  os << "    \"synchronization\": \"single_in_flight_completion_cv\"\n";
  os << "  },\n";

  os << "  \"summary\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const SizeComparison& c = results[i];
    os << "    {\n";
    os << "      \"token_count\": " << c.token_count << ",\n";
    os << "      \"standalone\": ";
    write_variant_summary_json(os, c.a);
    os << ",\n";
    os << "      \"fused\": ";
    write_variant_summary_json(os, c.b);
    os << ",\n";
    os << "      \"standalone_p50_over_fused_p50\": " << std::fixed
       << std::setprecision(4) << c.a_p50_over_b_p50 << ",\n";
    os << "      \"standalone_gpu_p50_over_fused_gpu_p50\": "
       << c.a_gpu_p50_over_b_gpu_p50 << ",\n";
    os << "      \"block_p50_ranges_overlap\": "
       << (c.block_p50_ranges_overlap ? "true" : "false") << ",\n";
    os << "      \"inconclusive\": " << (c.inconclusive ? "true" : "false")
       << "\n";
    os << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  os << "  ],\n";

  os << "  \"raw_samples_us\": {\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const SizeComparison& c = results[i];
    os << "    \"" << c.token_count << "\": {\n";
    const auto write_blocks = [&](const VariantSizeResult& v,
                                  bool trailing_comma) {
      os << "      \"" << v.variant << "\": [\n";
      for (std::size_t bi = 0; bi < v.blocks.size(); ++bi) {
        const BlockStats& b = v.blocks[bi];
        os << "        {\"block\": " << b.block_index
           << ", \"order_in_block\": " << b.order_in_block
           << ", \"samples_us\": [";
        for (std::size_t si = 0; si < b.samples_us.size(); ++si) {
          if (si > 0) os << ",";
          os << std::fixed << std::setprecision(3) << b.samples_us[si];
        }
        os << "], \"gpu_samples_us\": [";
        for (std::size_t si = 0; si < b.gpu_samples_us.size(); ++si) {
          if (si > 0) os << ",";
          os << std::fixed << std::setprecision(3) << b.gpu_samples_us[si];
        }
        os << "]}" << (bi + 1 < v.blocks.size() ? "," : "") << "\n";
      }
      os << "      ]" << (trailing_comma ? "," : "") << "\n";
    };
    write_blocks(c.a, true);
    write_blocks(c.b, false);
    os << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  os << "  }\n";
  os << "}\n";
  return write_atomic_file(output_path, os.str(), err);
}

void write_raw_blocks_json(std::ostringstream& os,
                           const std::vector<BlockStats>& blocks) {
  os << "[";
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const BlockStats& b = blocks[bi];
    if (bi > 0) os << ",";
    os << "{\"block\":" << b.block_index
       << ",\"order_in_block\":" << b.order_in_block
       << ",\"gpu_samples_missing_count\":" << b.gpu_samples_missing_count
       << ",\"samples_us\":[";
    for (std::size_t si = 0; si < b.samples_us.size(); ++si) {
      if (si > 0) os << ",";
      os << std::fixed << std::setprecision(3) << b.samples_us[si];
    }
    os << "],\"gpu_samples_us\":[";
    for (std::size_t si = 0; si < b.gpu_samples_us.size(); ++si) {
      if (si > 0) os << ",";
      if (b.gpu_samples_us[si] < 0.0) {
        os << "null";
      } else {
        os << std::fixed << std::setprecision(3) << b.gpu_samples_us[si];
      }
    }
    os << "]}";
  }
  os << "]";
}

bool write_linear_suite_json(
    const std::filesystem::path& output_path, const CliOptions& cli,
    const WorkloadConfig& cfg,
    const metallm::runtime::DeviceCapabilities& device,
    const metallm::models::ResolvedModel& model,
    const std::vector<LinearCaseResult>& case_results,
    const std::vector<LinearComparisonResult>& comp_results, std::string& err) {
  const std::string manifest_sha =
      cli.input_dir.empty()
          ? std::string{}
          : sha256_file_if_exists(cli.input_dir / "manifest.json");
  std::ostringstream os;
  os << "{\n";
  os << "  \"schema_version\": 3,\n";
  os << "  \"workload\": {\n";
  os << "    \"name\": \"" << json_escape(cfg.name) << "\",\n";
  os << "    \"config_path\": \"" << json_escape(cli.config_path.string())
     << "\",\n";
  os << "    \"input_dir\": \"" << json_escape(cli.input_dir.string())
     << "\",\n";
  os << "    \"input_manifest_sha256\": \"" << json_escape(manifest_sha)
     << "\",\n";
  os << "    \"model_family\": \"" << json_escape(cfg.model_family) << "\",\n";
  os << "    \"segment\": \"linear_suite\",\n";
  os << "    \"seed\": " << cfg.seed << ",\n";
  os << "    \"warmup_submissions\": " << cfg.warmup_submissions << ",\n";
  os << "    \"blocks\": " << cfg.blocks << ",\n";
  os << "    \"submissions_per_block\": " << cfg.submissions_per_block << ",\n";
  os << "    \"alternate_variant_order_by_block\": "
     << (cfg.alternate_variant_order_by_block ? "true" : "false") << ",\n";
  os << "    \"max_in_flight\": " << cfg.max_in_flight << ",\n";
  os << "    \"command_slots\": " << cfg.command_slots << "\n";
  os << "  },\n";

  write_environment_json(os, device);

  os << "  \"model\": {\n";
  os << "    \"source_dir\": \"" << json_escape(cli.model_dir.string())
     << "\",\n";
  os << "    \"artifact_id\": \"" << json_escape(model.artifact.manifest.id.hex)
     << "\",\n";
  os << "    \"family\": \"" << json_escape(model.family) << "\",\n";
  os << "    \"hidden_size\": " << model.hidden_size << ",\n";
  os << "    \"vocabulary_size\": " << model.vocabulary_size << ",\n";
  os << "    \"layer_count\": " << model.layers.size() << ",\n";
  os << "    \"weight_encoding\": \"BF16\",\n";
  os << "    \"accumulation_encoding\": \"FP32\",\n";
  os << "    \"output_storage\": \"private_device\"\n";
  os << "  },\n";

  os << "  \"measurement\": {\n";
  os << "    \"host_metric\": \"host_submission_through_completion_us\",\n";
  os << "    \"gpu_metric\": \"mtl4_commit_feedback_gpu_duration_us\",\n";
  os << "    \"synchronization\": \"single_in_flight_completion_cv\",\n";
  os << "    \"bounded_wait_timeout_ms\": 10000,\n";
  os << "    \"note\": \"GPU execution time (GPUEndTime - GPUStartTime) and "
        "host submission-through-completion latency are reported separately; "
        "projection timings are not full-model token rates.\"\n";
  os << "  },\n";

  os << "  \"cases\": [\n";
  for (std::size_t ci = 0; ci < case_results.size(); ++ci) {
    const LinearCaseResult& cr = case_results[ci];
    os << "    {\n";
    os << "      \"name\": \"" << json_escape(cr.name) << "\",\n";
    os << "      \"workload\": \"" << json_escape(cr.workload) << "\",\n";
    os << "      \"variant\": \"" << json_escape(cr.linear_variant) << "\",\n";
    os << "      \"selection_mode\": \"" << json_escape(cr.selection_mode)
       << "\",\n";
    os << "      \"backing_mode\": \"" << json_escape(cr.backing_mode)
       << "\",\n";
    os << "      \"x_file\": \"" << json_escape(cr.x_file) << "\",\n";
    os << "      \"x_file_sha256\": \"" << json_escape(cr.x_file_sha256)
       << "\",\n";
    os << "      \"steady_bytes\": " << cr.steady_bytes << ",\n";
    os << "      \"metal_steady_bytes\": " << cr.metal_steady_bytes << ",\n";
    os << "      \"scratch_bytes\": " << cr.scratch_bytes << ",\n";
    os << "      \"transform_asset_count\": " << cr.transform_asset_count
       << ",\n";
    os << "      \"use_row_indices\": "
       << (cr.use_row_indices ? "true" : "false") << ",\n";
    os << "      \"use_handoff_leases\": "
       << (cr.use_handoff_leases ? "true" : "false") << ",\n";
    os << "      \"ext_rows\": " << cr.ext_rows << ",\n";
    os << "      \"sizes\": [\n";
    for (std::size_t si = 0; si < cr.sizes.size(); ++si) {
      const VariantSizeResult& sr = cr.sizes[si];
      os << "        {\"rows\": " << sr.token_count << ", \"stats\": ";
      write_variant_summary_json(os, sr);
      os << ", \"blocks\": ";
      write_raw_blocks_json(os, sr.blocks);
      os << "}" << (si + 1 < cr.sizes.size() ? "," : "") << "\n";
    }
    os << "      ]\n";
    os << "    }" << (ci + 1 < case_results.size() ? "," : "") << "\n";
  }
  os << "  ],\n";

  os << "  \"comparisons\": [\n";
  for (std::size_t ci = 0; ci < comp_results.size(); ++ci) {
    const LinearComparisonResult& cr = comp_results[ci];
    os << "    {\n";
    os << "      \"name\": \"" << json_escape(cr.name) << "\",\n";
    os << "      \"a_name\": \"" << json_escape(cr.a_name) << "\",\n";
    os << "      \"b_name\": \"" << json_escape(cr.b_name) << "\",\n";
    os << "      \"a_workload\": \"" << json_escape(cr.a_workload) << "\",\n";
    os << "      \"b_workload\": \"" << json_escape(cr.b_workload) << "\",\n";
    os << "      \"a_variant\": \"" << json_escape(cr.a_variant) << "\",\n";
    os << "      \"b_variant\": \"" << json_escape(cr.b_variant) << "\",\n";
    os << "      \"a_x_file\": \"" << json_escape(cr.a_x_file) << "\",\n";
    os << "      \"a_x_file_sha256\": \"" << json_escape(cr.a_x_file_sha256)
       << "\",\n";
    os << "      \"b_x_file\": \"" << json_escape(cr.b_x_file) << "\",\n";
    os << "      \"b_x_file_sha256\": \"" << json_escape(cr.b_x_file_sha256)
       << "\",\n";
    os << "      \"a_scratch_bytes\": " << cr.a_scratch_bytes << ",\n";
    os << "      \"b_scratch_bytes\": " << cr.b_scratch_bytes << ",\n";
    os << "      \"sizes\": [\n";
    for (std::size_t si = 0; si < cr.sizes.size(); ++si) {
      const SizeComparison& sc = cr.sizes[si];
      os << "        {\n";
      os << "          \"rows\": " << sc.token_count << ",\n";
      os << "          \"a\": ";
      write_variant_summary_json(os, sc.a);
      os << ",\n";
      os << "          \"b\": ";
      write_variant_summary_json(os, sc.b);
      os << ",\n";
      os << "          \"a_wall_p50_over_b_wall_p50\": " << std::fixed
         << std::setprecision(4) << sc.a_p50_over_b_p50 << ",\n";
      os << "          \"a_gpu_p50_over_b_gpu_p50\": "
         << sc.a_gpu_p50_over_b_gpu_p50 << ",\n";
      os << "          \"gpu_block_p50_ranges_overlap\": "
         << (sc.gpu_block_p50_ranges_overlap ? "true" : "false") << ",\n";
      os << "          \"wall_block_p50_ranges_overlap\": "
         << (sc.block_p50_ranges_overlap ? "true" : "false") << ",\n";
      os << "          \"a_blocks\": ";
      write_raw_blocks_json(os, sc.a.blocks);
      os << ",\n";
      os << "          \"b_blocks\": ";
      write_raw_blocks_json(os, sc.b.blocks);
      os << "\n";
      os << "        }" << (si + 1 < cr.sizes.size() ? "," : "") << "\n";
    }
    os << "      ]\n";
    os << "    }" << (ci + 1 < comp_results.size() ? "," : "") << "\n";
  }
  os << "  ]\n";
  os << "}\n";
  return write_atomic_file(output_path, os.str(), err);
}

struct SequenceGenSpec {
  std::uint32_t rows = 0;
  std::uint32_t count = 0;
  std::uint64_t vocab = 0;
};

std::vector<std::vector<std::uint32_t>> make_sequences_for_variant(
    const PreparedVariant& v, const SequenceGenSpec& spec,
    std::uint64_t& rng_state) {
  std::vector<std::vector<std::uint32_t>> seqs;
  if (v.uses_external_x && !v.use_row_indices) {
    return seqs;
  }
  const std::uint64_t mod = v.use_row_indices ? v.ext_rows : spec.vocab;
  seqs.resize(spec.count);
  for (std::uint32_t q = 0; q < spec.count; ++q) {
    seqs[q].resize(spec.rows);
    for (std::uint32_t t = 0; t < spec.rows; ++t) {
      seqs[q][t] = static_cast<std::uint32_t>(splitmix64_next(rng_state) % mod);
    }
  }
  return seqs;
}

int run_decoder_suite_benchmark(
    const CliOptions& cli, const WorkloadConfig& cfg,
    metallm::models::ModelStore& store,
    const metallm::models::ResolvedModel& resolved_model,
    const metallm::runtime::DeviceCapabilities& live_dev, std::uint64_t vocab) {
  struct PreparedDecoderBench {
    DecoderBenchCaseSpec spec;
    std::uint32_t resolved_layers = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t kv_state_bytes = 0;
    std::uint64_t derived_weight_bytes = 0;
    std::uint64_t source_weight_bytes = 0;
    std::uint64_t metal_steady_bytes = 0;
    std::uint64_t host_overhead_bytes = 0;
    std::unique_ptr<metallm::runtime::ReservationLedger> ledger;
    std::shared_ptr<const metallm::runtime::PreparedModel> prepared;
    std::unique_ptr<std::atomic<double>> last_gpu_us;
    std::shared_ptr<metallm::metal::DecoderStackRunner> runner;
  };

  struct DecoderPointKey {
    std::uint32_t active_rows = 1;
    std::uint32_t token_count = 1;
    std::uint32_t history_len = 0;
    bool operator==(const DecoderPointKey&) const = default;
  };

  struct DecoderSamplePoint {
    std::string case_name;
    std::string kind;
    std::uint32_t layers = 0;
    std::string residual_mode;
    std::uint32_t layers_per_cb = 0;
    std::string selection_mode;
    std::string decode_mode;
    std::uint32_t active_rows = 1;
    std::uint32_t token_count = 1;
    std::uint32_t history_len = 0;
    std::uint32_t samples = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t kv_state_bytes = 0;
    std::uint64_t derived_weight_bytes = 0;
    std::uint64_t source_weight_bytes = 0;
    std::uint64_t metal_steady_bytes = 0;
    std::uint64_t host_overhead_bytes = 0;
    double cold_submit_us = 0.0;
    double cold_gpu_us = 0.0;
    double cold_wall_us = 0.0;
    double submit_p50_us = 0.0;
    double submit_p95_us = 0.0;
    double gpu_p50_us = 0.0;
    double gpu_p95_us = 0.0;
    double wall_p50_us = 0.0;
    double wall_p95_us = 0.0;
    std::vector<double> sub_s;
    std::vector<double> gpu_s;
    std::vector<double> wall_s;
  };

  struct DecoderTimingSample {
    double sub_us = 0.0;
    double gpu_us = 0.0;
    double wall_us = 0.0;
  };

  auto pct = [](std::vector<double> v, double p) -> double {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1U);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = std::min(v.size() - 1U, lo + 1U);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
  };

  const std::stop_source stop;
  std::vector<PreparedDecoderBench> prepped;
  prepped.reserve(cfg.decoder_cases.size());

  for (const DecoderBenchCaseSpec& dc : cfg.decoder_cases) {
    BenchmarkExecutionOptions beo{};
    beo.base.execution_scope = metallm::metal::ExecutionScope::kDecoderStack;
    beo.base.decoder_layer_count = dc.layers;
    beo.base.decoder_residual_mode = dc.residual_mode;
    beo.base.decoder_layers_per_command_buffer = dc.layers_per_cb;
    beo.base.selection_mode = dc.selection_mode;
    beo.base.attention_decode_mode = dc.decode_mode;
    beo.base.split_kv_partitions = dc.split_kv_partitions;
    beo.base.kv_cache_encoding = metallm::Encoding::kBF16;
    beo.base.kv_cache_access =
        metallm::runtime::CacheStorageAccess::kPrivateGpu;
    beo.base.share_decoder_output_buffer = false;
    beo.base.max_in_flight_submissions = cfg.max_in_flight;
    beo.base.command_slots = cfg.command_slots;
    beo.segment = BenchmarkSegment::kDecoderStack;

    auto impl = make_segment_benchmark_execution(beo);
    metallm::runtime::ExecutionRegistry reg;
    reg.add(impl);

    metallm::runtime::WorkloadSettings ws{};
    ws.worker_limit = dc.max_sequences;
    ws.reserved_sessions = dc.max_sequences;
    ws.max_batch_tokens = dc.max_batch_tokens;
    ws.max_context_tokens = dc.max_context;
    ws.cache_budget_bytes = 10ULL << 30U;
    ws.ane_prefill = metallm::runtime::AnePrefillPolicy::kDisabled;

    auto conf = metallm::runtime::configure_model(
        store, resolved_model, live_dev, reg, ws, stop.get_token());
    if (!conf || !conf->plan.has_value()) {
      std::cerr << "configure failed for " << dc.name << ": "
                << (conf ? conf->readiness.detail
                         : std::string(conf.error().detail.view()))
                << "\n";
      return 1;
    }
    auto ledger = std::make_unique<metallm::runtime::ReservationLedger>(
        live_dev.unified_memory_bytes, live_dev.recommended_max_working_set);
    const auto a = metallm::runtime::assess(*conf->plan, resolved_model,
                                            live_dev, reg, *ledger);
    if (a.status != metallm::runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      std::cerr << "assess failed for " << dc.name << "\n";
      return 1;
    }
    auto rsv = ledger->reserve(*a.plan);
    if (!rsv) {
      std::cerr << "reserve failed for " << dc.name << "\n";
      return 1;
    }
    auto prep =
        metallm::runtime::prepare(resolved_model, *a.plan, std::move(*rsv),
                                  *impl, store, stop.get_token());
    if (!prep) {
      std::cerr << "prepare failed for " << dc.name << ": "
                << prep.error().detail.view() << "\n";
      return 1;
    }
    auto last_gpu = std::make_unique<std::atomic<double>>(-1.0);
    BenchmarkExecutorOptions bopts{};
    bopts.max_in_flight_submissions = cfg.max_in_flight;
    bopts.slot_count = cfg.command_slots;
    bopts.last_gpu_us = last_gpu.get();
    auto runner = create_decoder_benchmark_runner(*prep, bopts);
    if (!runner) {
      std::cerr << "create_decoder_benchmark_runner failed for " << dc.name
                << ": " << runner.error().detail.view() << "\n";
      return 1;
    }
    const auto& est = a.plan->estimate();
    prepped.push_back(PreparedDecoderBench{
        .spec = dc,
        .resolved_layers = (*runner)->layer_count(),
        .scratch_bytes = a.plan->scratch_layout().total_metal_bytes,
        .kv_state_bytes = (*prep)->state_pool_bytes(),
        .derived_weight_bytes = est.derived_weight_bytes,
        .source_weight_bytes = est.source_weight_bytes,
        .metal_steady_bytes = est.metal_steady_bytes,
        .host_overhead_bytes = est.host_overhead_bytes,
        .ledger = std::move(ledger),
        .prepared = std::move(*prep),
        .last_gpu_us = std::move(last_gpu),
        .runner = std::move(*runner),
    });
  }

  std::vector<DecoderPointKey> shapes;
  for (const auto& pb : prepped) {
    for (const std::uint32_t nr : pb.spec.active_rows) {
      for (const std::uint32_t tc : pb.spec.token_counts) {
        for (const std::uint32_t hl : pb.spec.history_lengths) {
          const DecoderPointKey k{nr, tc, hl};
          if (std::find(shapes.begin(), shapes.end(), k) == shapes.end()) {
            shapes.push_back(k);
          }
        }
      }
    }
  }

  struct SyncDone {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    ErrorCode err_code = ErrorCode::kIo;
    static void on_done(void* ctx, const metallm::Result<void>& st) noexcept {
      auto* self = static_cast<SyncDone*>(ctx);
      const std::scoped_lock lock(self->mu);
      self->ok = st.has_value();
      if (!st.has_value()) self->err_code = st.error().code;
      self->done = true;
      self->cv.notify_one();
    }
    void wait() {
      std::unique_lock lock(mu);
      cv.wait(lock, [&] { return done; });
    }
  };

  std::cout << "Metal 4 Decoder Suite (" << cfg.name << ", " << live_dev.name
            << ", " << cfg.blocks << "x" << cfg.submissions_per_block
            << " samples, " << cfg.warmup_submissions
            << " warmups, counterbalanced="
            << (cfg.alternate_variant_order_by_block ? "true" : "false")
            << "):\n";
  std::cout << std::left << std::setw(32) << "Case" << std::right
            << std::setw(4) << "L" << std::setw(5) << "Rows" << std::setw(5)
            << "Toks" << std::setw(6) << "Hist" << std::setw(10) << "Sub p50"
            << std::setw(10) << "GPU p50" << std::setw(10) << "GPU p95"
            << std::setw(10) << "Wall p50" << std::setw(10) << "Cold GPU"
            << "\n";

  std::vector<DecoderSamplePoint> all_points;
  for (const DecoderPointKey& sk : shapes) {
    std::vector<std::size_t> active_indices;
    for (std::size_t ci = 0; ci < prepped.size(); ++ci) {
      const auto& s = prepped[ci].spec;
      const bool has_r = std::find(s.active_rows.begin(), s.active_rows.end(),
                                   sk.active_rows) != s.active_rows.end();
      const bool has_t = std::find(s.token_counts.begin(), s.token_counts.end(),
                                   sk.token_count) != s.token_counts.end();
      const bool has_h =
          std::find(s.history_lengths.begin(), s.history_lengths.end(),
                    sk.history_len) != s.history_lengths.end();
      if (has_r && has_t && has_h) {
        active_indices.push_back(ci);
      }
    }
    if (active_indices.empty()) continue;

    const std::uint32_t pages_per_row =
        (sk.history_len + sk.token_count + 15U) / 16U;
    std::vector<std::vector<std::uint32_t>> row_tokens(sk.active_rows);
    std::vector<std::vector<std::uint32_t>> row_pages(sk.active_rows);
    std::uint32_t next_pg = 0;
    for (std::uint32_t r = 0; r < sk.active_rows; ++r) {
      row_tokens[r].resize(sk.token_count);
      for (std::uint32_t t = 0; t < sk.token_count; ++t) {
        row_tokens[r][t] = static_cast<std::uint32_t>(
            (100U + r * 997U + (sk.history_len + t) * 131U) % vocab);
      }
      row_pages[r].resize(pages_per_row);
      for (std::uint32_t p = 0; p < pages_per_row; ++p) {
        row_pages[r][p] = next_pg++;
      }
    }

    std::vector<DecoderSamplePoint> shape_pts(active_indices.size());
    std::vector<std::vector<metallm::metal::DecoderStackRow>> cand_rows(
        active_indices.size());

    auto run_one = [&](PreparedDecoderBench& pb,
                       metallm::runtime::ExecutionPhase phase,
                       std::span<const metallm::metal::DecoderStackRow> rows,
                       DecoderTimingSample& sample) -> bool {
      SyncDone done;
      pb.last_gpu_us->store(-1.0, std::memory_order_release);
      metallm::metal::DecoderStackRequest req{};
      req.phase = phase;
      req.rows = rows;
      const auto t0 = std::chrono::steady_clock::now();
      auto sr = pb.runner->submit(req, &SyncDone::on_done, &done);
      const auto t_sub = std::chrono::steady_clock::now();
      if (!sr) {
        std::cerr << "decoder submit failed (" << pb.spec.name
                  << "): " << sr.error().detail.view() << "\n";
        return false;
      }
      done.wait();
      const auto t1 = std::chrono::steady_clock::now();
      if (!done.ok) {
        std::cerr << "decoder GPU failed (" << pb.spec.name
                  << "), code=" << static_cast<int>(done.err_code) << "\n";
        return false;
      }
      sample.sub_us =
          std::chrono::duration<double, std::micro>(t_sub - t0).count();
      sample.wall_us =
          std::chrono::duration<double, std::micro>(t1 - t0).count();
      sample.gpu_us = pb.last_gpu_us->load(std::memory_order_acquire);
      return true;
    };

    for (std::size_t idx = 0; idx < active_indices.size(); ++idx) {
      PreparedDecoderBench& pb = prepped[active_indices[idx]];
      const std::uint32_t avail_pages =
          pb.prepared->cache_planes().empty()
              ? 0U
              : pb.prepared->cache_planes().front().page_or_slot_count;
      if (static_cast<std::uint64_t>(sk.active_rows) * pages_per_row >
          avail_pages) {
        std::cerr << "ERROR: insufficient KV pages for " << pb.spec.name
                  << " (needs "
                  << static_cast<std::uint64_t>(sk.active_rows) * pages_per_row
                  << ", avail=" << avail_pages << ")\n";
        return 1;
      }
      if (sk.history_len > 0U) {
        std::vector<std::uint32_t> chunk_toks;
        chunk_toks.reserve(pb.spec.max_batch_tokens);
        for (std::uint32_t r = 0; r < sk.active_rows; ++r) {
          std::uint64_t pt_ver = 1;
          for (std::uint32_t pos = 0; pos < sk.history_len;
               pos += pb.spec.max_batch_tokens) {
            const std::uint32_t take = std::min<std::uint32_t>(
                pb.spec.max_batch_tokens, sk.history_len - pos);
            const std::uint32_t need_pages = (pos + take + 15U) / 16U;
            chunk_toks.resize(take);
            for (std::uint32_t k = 0; k < take; ++k) {
              chunk_toks[k] = static_cast<std::uint32_t>(
                  (100U + r * 997U + (pos + k) * 131U) % vocab);
            }
            metallm::metal::DecoderStackRow pr{};
            pr.turn_id = 1000ULL + r;
            pr.slot_index = r;
            pr.backing_id = 5000ULL + r;
            pr.start_position = pos;
            pr.valid_tokens = take;
            pr.padded_tokens = take;
            pr.page_table_version = pt_ver++;
            pr.input_tokens = chunk_toks;
            pr.page_table = std::span(row_pages[r].data(), need_pages);
            metallm::metal::DecoderStackRequest preq{};
            preq.phase = metallm::runtime::ExecutionPhase::kPrefill;
            preq.rows = std::span(&pr, 1);
            if (auto pres = pb.runner->execute(preq); !pres) {
              std::cerr << "decoder prefix fill failed (" << pb.spec.name
                        << "): " << pres.error().detail.view() << "\n";
              return 1;
            }
          }
        }
      }

      cand_rows[idx].resize(sk.active_rows);
      for (std::uint32_t r = 0; r < sk.active_rows; ++r) {
        cand_rows[idx][r].turn_id = 1000ULL + r;
        cand_rows[idx][r].slot_index = r;
        cand_rows[idx][r].backing_id = 5000ULL + r;
        cand_rows[idx][r].start_position = sk.history_len;
        cand_rows[idx][r].valid_tokens = sk.token_count;
        cand_rows[idx][r].padded_tokens = sk.token_count;
        cand_rows[idx][r].page_table_version = 100000ULL;
        cand_rows[idx][r].input_tokens = row_tokens[r];
        cand_rows[idx][r].page_table = row_pages[r];
      }

      const metallm::runtime::ExecutionPhase phase =
          (pb.spec.kind == "decode")
              ? metallm::runtime::ExecutionPhase::kDecode
              : metallm::runtime::ExecutionPhase::kPrefill;
      DecoderSamplePoint& pt = shape_pts[idx];
      pt.case_name = pb.spec.name;
      pt.kind = pb.spec.kind;
      pt.layers = pb.resolved_layers;
      pt.residual_mode = std::string(
          metallm::metal::decoder_residual_mode_name(pb.spec.residual_mode));
      pt.layers_per_cb = pb.spec.layers_per_cb;
      pt.selection_mode = std::string(
          metallm::metal::kernel_selection_mode_name(pb.spec.selection_mode));
      pt.decode_mode = std::string(
          metallm::metal::attention_decode_mode_name(pb.spec.decode_mode));
      pt.active_rows = sk.active_rows;
      pt.token_count = sk.token_count;
      pt.history_len = sk.history_len;
      pt.scratch_bytes = pb.scratch_bytes;
      pt.kv_state_bytes = pb.kv_state_bytes;
      pt.derived_weight_bytes = pb.derived_weight_bytes;
      pt.source_weight_bytes = pb.source_weight_bytes;
      pt.metal_steady_bytes = pb.metal_steady_bytes;
      pt.host_overhead_bytes = pb.host_overhead_bytes;

      DecoderTimingSample cold{};
      if (!run_one(pb, phase, cand_rows[idx], cold)) {
        return 1;
      }
      pt.cold_submit_us = cold.sub_us;
      pt.cold_gpu_us = cold.gpu_us;
      pt.cold_wall_us = cold.wall_us;
      for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
        DecoderTimingSample ignored{};
        if (!run_one(pb, phase, cand_rows[idx], ignored)) return 1;
      }
      const std::uint32_t total_samples =
          cfg.blocks * cfg.submissions_per_block;
      pt.sub_s.reserve(total_samples);
      pt.gpu_s.reserve(total_samples);
      pt.wall_s.reserve(total_samples);
    }

    for (std::uint32_t blk = 0; blk < cfg.blocks; ++blk) {
      const bool rev =
          cfg.alternate_variant_order_by_block && ((blk % 2U) == 1U);
      for (std::size_t step = 0; step < active_indices.size(); ++step) {
        const std::size_t idx =
            rev ? (active_indices.size() - 1U - step) : step;
        PreparedDecoderBench& pb = prepped[active_indices[idx]];
        const metallm::runtime::ExecutionPhase phase =
            (pb.spec.kind == "decode")
                ? metallm::runtime::ExecutionPhase::kDecode
                : metallm::runtime::ExecutionPhase::kPrefill;
        DecoderSamplePoint& pt = shape_pts[idx];
        for (std::uint32_t s = 0; s < cfg.submissions_per_block; ++s) {
          DecoderTimingSample sample{};
          if (!run_one(pb, phase, cand_rows[idx], sample)) {
            return 1;
          }
          pt.sub_s.push_back(sample.sub_us);
          pt.gpu_s.push_back(sample.gpu_us);
          pt.wall_s.push_back(sample.wall_us);
        }
      }
    }

    for (DecoderSamplePoint& pt : shape_pts) {
      pt.samples = static_cast<std::uint32_t>(pt.gpu_s.size());
      pt.submit_p50_us = pct(pt.sub_s, 0.50);
      pt.submit_p95_us = pct(pt.sub_s, 0.95);
      pt.gpu_p50_us = pct(pt.gpu_s, 0.50);
      pt.gpu_p95_us = pct(pt.gpu_s, 0.95);
      pt.wall_p50_us = pct(pt.wall_s, 0.50);
      pt.wall_p95_us = pct(pt.wall_s, 0.95);
      std::cout << std::left << std::setw(32) << pt.case_name << std::right
                << std::setw(4) << pt.layers << std::setw(5) << pt.active_rows
                << std::setw(5) << pt.token_count << std::setw(6)
                << pt.history_len << std::fixed << std::setprecision(1)
                << std::setw(10) << pt.submit_p50_us << std::setw(10)
                << pt.gpu_p50_us << std::setw(10) << pt.gpu_p95_us
                << std::setw(10) << pt.wall_p50_us << std::setw(10)
                << pt.cold_gpu_us << "\n";
      all_points.push_back(std::move(pt));
    }
  }

  std::filesystem::create_directories(cli.output_path.parent_path());
  std::ofstream out(cli.output_path, std::ios::trunc);
  if (!out) {
    std::cerr << "failed to open output: " << cli.output_path << "\n";
    return 1;
  }
  out << "{\n"
      << "  \"workload\": \"" << cfg.name << "\",\n"
      << "  \"model_family\": \"" << cfg.model_family << "\",\n"
      << "  \"device\": \"" << live_dev.name << "\",\n"
      << "  \"os_build\": \"" << live_dev.os_build << "\",\n"
      << "  \"build_type\": \"Release\",\n"
      << "  \"precision\": "
         "\"bf16_weights_bf16_activations_bf16_kv_fp32_accum\",\n"
      << "  \"synchronization\": \"single_in_flight_MTL4CommitFeedback\",\n"
      << "  \"counterbalanced_blocks\": "
      << (cfg.alternate_variant_order_by_block ? "true" : "false") << ",\n"
      << "  \"prefix_materialized\": true,\n"
      << "  \"warmup_submissions\": " << cfg.warmup_submissions << ",\n"
      << "  \"blocks\": " << cfg.blocks << ",\n"
      << "  \"submissions_per_block\": " << cfg.submissions_per_block << ",\n"
      << "  \"points\": [\n";
  for (std::size_t i = 0; i < all_points.size(); ++i) {
    const DecoderSamplePoint& p = all_points[i];
    out << "    {"
        << "\"case\":\"" << p.case_name << "\","
        << "\"kind\":\"" << p.kind << "\","
        << "\"layers\":" << p.layers << ","
        << "\"residual_mode\":\"" << p.residual_mode << "\","
        << "\"layers_per_cb\":" << p.layers_per_cb << ","
        << "\"selection_mode\":\"" << p.selection_mode << "\","
        << "\"decode_mode\":\"" << p.decode_mode << "\","
        << "\"active_rows\":" << p.active_rows << ","
        << "\"token_count\":" << p.token_count << ","
        << "\"history_len\":" << p.history_len << ","
        << "\"samples\":" << p.samples << ","
        << "\"scratch_bytes\":" << p.scratch_bytes << ","
        << "\"kv_state_bytes\":" << p.kv_state_bytes << ","
        << "\"derived_weight_bytes\":" << p.derived_weight_bytes << ","
        << "\"source_weight_bytes\":" << p.source_weight_bytes << ","
        << "\"metal_steady_bytes\":" << p.metal_steady_bytes << ","
        << "\"host_overhead_bytes\":" << p.host_overhead_bytes << ","
        << std::fixed << std::setprecision(3)
        << "\"cold_submit_us\":" << p.cold_submit_us << ","
        << "\"cold_gpu_us\":" << p.cold_gpu_us << ","
        << "\"cold_wall_us\":" << p.cold_wall_us << ","
        << "\"submit_p50_us\":" << p.submit_p50_us << ","
        << "\"submit_p95_us\":" << p.submit_p95_us << ","
        << "\"gpu_p50_us\":" << p.gpu_p50_us << ","
        << "\"gpu_p95_us\":" << p.gpu_p95_us << ","
        << "\"wall_p50_us\":" << p.wall_p50_us << ","
        << "\"wall_p95_us\":" << p.wall_p95_us << "}"
        << (i + 1 < all_points.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
  std::cout << "Saved decoder benchmark JSON to " << cli.output_path.string()
            << "\n";
  return 0;
}

int run_full_model_suite_benchmark(
    const CliOptions& cli, const WorkloadConfig& cfg,
    metallm::models::ModelStore& store,
    const metallm::models::ResolvedModel& resolved_model,
    const metallm::runtime::DeviceCapabilities& live_dev, std::uint64_t vocab) {
  struct PreparedFullBench {
    std::string label;
    std::string norm_mode;
    std::string decode_mode;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t kv_state_bytes = 0;
    std::uint64_t retained_pool_bytes = 0;
    std::uint64_t source_weight_bytes = 0;
    std::uint64_t derived_weight_bytes = 0;
    std::uint64_t metal_steady_bytes = 0;
    std::uint64_t host_overhead_bytes = 0;
    std::unique_ptr<metallm::runtime::ReservationLedger> ledger;
    std::shared_ptr<const metallm::runtime::PreparedModel> prepared;
    std::unique_ptr<std::atomic<double>> last_gpu_us;
    std::shared_ptr<metallm::metal::MetalPredictionRunner> runner;
  };

  struct TimingSample {
    double sub_us = 0.0;
    double gpu_us = 0.0;
    double wall_us = 0.0;
  };

  struct FullBenchPoint {
    std::string section;
    std::string case_name;
    std::string norm_mode;
    std::string decode_mode;
    std::string policy_label;
    std::uint32_t batch_size = 1;
    std::uint32_t token_count = 1;
    std::uint32_t history_len = 0;
    std::uint32_t samples = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t kv_state_bytes = 0;
    std::uint64_t retained_pool_bytes = 0;
    std::uint64_t metal_steady_bytes = 0;
    double cold_submit_us = 0.0;
    double cold_gpu_us = 0.0;
    double cold_wall_us = 0.0;
    double submit_p50_us = 0.0;
    double submit_p95_us = 0.0;
    double gpu_p50_us = 0.0;
    double gpu_p95_us = 0.0;
    double wall_p50_us = 0.0;
    double wall_p95_us = 0.0;
    std::vector<double> sub_s;
    std::vector<double> gpu_s;
    std::vector<double> wall_s;
  };

  struct SyncDone {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    ErrorCode err_code = ErrorCode::kIo;
    static void on_done(void* ctx, const metallm::Result<void>& st) noexcept {
      auto* self = static_cast<SyncDone*>(ctx);
      const std::scoped_lock lock(self->mu);
      self->ok = st.has_value();
      if (!st.has_value()) self->err_code = st.error().code;
      self->done = true;
      self->cv.notify_one();
    }
    void wait() {
      std::unique_lock lock(mu);
      cv.wait(lock, [&] { return done; });
    }
  };

  auto pct = [](std::vector<double> v, double p) -> double {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1U);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = std::min(v.size() - 1U, lo + 1U);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
  };

  struct PrepareOneSpec {
    std::string label;
    metallm::metal::DecoderResidualMode residual_mode =
        metallm::metal::DecoderResidualMode::kDefault;
    metallm::metal::OutputNormMode norm_mode =
        metallm::metal::OutputNormMode::kDefault;
    metallm::metal::AttentionDecodeMode dec_mode =
        metallm::metal::AttentionDecodeMode::kSinglePass;
    std::uint32_t split_parts = 0;
    std::uint32_t max_seqs = 1;
    std::uint32_t max_ctx = 512;
    bool enable_retained = false;
    std::uint32_t retained_slots = 0;
  };

  const std::stop_source stop;
  auto prepare_one =
      [&](const PrepareOneSpec& spec) -> metallm::Result<PreparedFullBench> {
    MetalExecutionOptions opts{};
    opts.execution_scope = metallm::metal::ExecutionScope::kFullModel;
    opts.decoder_residual_mode = spec.residual_mode;
    opts.output_norm_mode = spec.norm_mode;
    opts.sampling_kernel_mode = metallm::metal::SamplingKernelMode::kDefault;
    opts.attention_decode_mode = spec.dec_mode;
    opts.split_kv_partitions = spec.split_parts;
    opts.kv_cache_encoding = metallm::Encoding::kBF16;
    opts.kv_cache_access = metallm::runtime::CacheStorageAccess::kPrivateGpu;
    opts.enable_retained_logits = spec.enable_retained;
    opts.max_retained_logits_slots = spec.retained_slots;
    opts.max_in_flight_submissions = cfg.max_in_flight;
    opts.command_slots = cfg.command_slots;

    auto impl = metallm::metal::make_metal_execution(opts);
    metallm::runtime::ExecutionRegistry reg;
    reg.add(impl);

    metallm::runtime::WorkloadSettings ws{};
    ws.worker_limit = spec.max_seqs;
    ws.reserved_sessions = spec.max_seqs;
    ws.max_batch_tokens = cfg.full_model.max_batch_tokens;
    ws.max_context_tokens = spec.max_ctx;
    ws.cache_budget_bytes = 10ULL << 30U;
    ws.ane_prefill = metallm::runtime::AnePrefillPolicy::kDisabled;

    auto conf = metallm::runtime::configure_model(
        store, resolved_model, live_dev, reg, ws, stop.get_token());
    if (!conf || !conf->plan.has_value()) {
      metallm::Error e{};
      e.stage = Stage::kPlanning;
      e.code = ErrorCode::kInconsistent;
      e.detail = conf ? conf->readiness.detail
                      : std::string(conf.error().detail.view());
      return std::unexpected(std::move(e));
    }
    auto ledger = std::make_unique<metallm::runtime::ReservationLedger>(
        live_dev.unified_memory_bytes, live_dev.recommended_max_working_set);
    const auto a = metallm::runtime::assess(*conf->plan, resolved_model,
                                            live_dev, reg, *ledger);
    if (a.status != metallm::runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      metallm::Error e{};
      e.stage = Stage::kPlanning;
      e.code = ErrorCode::kInconsistent;
      e.detail = "assess failed for " + spec.label;
      return std::unexpected(std::move(e));
    }
    auto rsv = ledger->reserve(*a.plan);
    if (!rsv) return std::unexpected(rsv.error());
    auto prep =
        metallm::runtime::prepare(resolved_model, *a.plan, std::move(*rsv),
                                  *impl, store, stop.get_token());
    if (!prep) return std::unexpected(prep.error());

    auto last_gpu = std::make_unique<std::atomic<double>>(-1.0);
    BenchmarkExecutorOptions bopts{};
    bopts.max_in_flight_submissions = cfg.max_in_flight;
    bopts.slot_count = cfg.command_slots;
    bopts.last_gpu_us = last_gpu.get();
    auto runner = create_prediction_benchmark_runner(*prep, bopts);
    if (!runner) return std::unexpected(runner.error());

    const auto& est = a.plan->estimate();
    const auto& rpool = a.plan->retained_logits_pool();
    return PreparedFullBench{
        .label = spec.label,
        .norm_mode =
            std::string(metallm::metal::output_norm_mode_name(spec.norm_mode)),
        .decode_mode = std::string(
            metallm::metal::attention_decode_mode_name(spec.dec_mode)),
        .scratch_bytes = a.plan->scratch_layout().total_metal_bytes,
        .kv_state_bytes = (*prep)->state_pool_bytes(),
        .retained_pool_bytes = rpool.total_bytes,
        .source_weight_bytes = est.source_weight_bytes,
        .derived_weight_bytes = est.derived_weight_bytes,
        .metal_steady_bytes = est.metal_steady_bytes,
        .host_overhead_bytes = est.host_overhead_bytes,
        .ledger = std::move(ledger),
        .prepared = std::move(*prep),
        .last_gpu_us = std::move(last_gpu),
        .runner = std::move(*runner),
    };
  };

  auto finalize_point = [&](FullBenchPoint& pt) {
    pt.samples = static_cast<std::uint32_t>(pt.gpu_s.size());
    pt.submit_p50_us = pct(pt.sub_s, 0.50);
    pt.submit_p95_us = pct(pt.sub_s, 0.95);
    pt.gpu_p50_us = pct(pt.gpu_s, 0.50);
    pt.gpu_p95_us = pct(pt.gpu_s, 0.95);
    pt.wall_p50_us = pct(pt.wall_s, 0.50);
    pt.wall_p95_us = pct(pt.wall_s, 0.95);
    std::cout << std::left << std::setw(34) << pt.case_name << std::right
              << std::setw(4) << pt.batch_size << std::setw(6) << pt.history_len
              << std::fixed << std::setprecision(1) << std::setw(10)
              << pt.submit_p50_us << std::setw(10) << pt.gpu_p50_us
              << std::setw(10) << pt.gpu_p95_us << std::setw(10)
              << pt.wall_p50_us << std::setw(10) << pt.wall_p95_us << "\n";
  };

  std::cout << "Metal 4 Full-Model Production Suite (" << cfg.name << ", "
            << live_dev.name << ", V=" << resolved_model.vocabulary_size
            << ", H=" << resolved_model.hidden_size
            << ", L=" << resolved_model.layers.size() << ", " << cfg.blocks
            << "x" << cfg.submissions_per_block << " samples, "
            << cfg.warmup_submissions << " warmups):\n";
  std::cout << std::left << std::setw(34) << "Case" << std::right
            << std::setw(4) << "M" << std::setw(6) << "Hist" << std::setw(10)
            << "Sub p50" << std::setw(10) << "GPU p50" << std::setw(10)
            << "GPU p95" << std::setw(10) << "Wall p50" << std::setw(10)
            << "Wall p95\n";

  std::vector<FullBenchPoint> all_points;
  const std::uint32_t max_m = std::max<std::uint32_t>(
      16U, *std::max_element(cfg.full_model.project_batch_sizes.begin(),
                             cfg.full_model.project_batch_sizes.end()));

  // -------------------------------------------------------------------------
  // Section 1: Matched counterbalanced comparison of standalone vs fused final
  // residual + final RMSNorm (under DecoderResidualMode::kFusedResidualRmsNorm)
  // alongside the M3 Max production default (kFusedProjectionResidual +
  // standalone final RMSNorm) with real production bindings.
  // -------------------------------------------------------------------------
  {
    auto pb_stand = prepare_one(PrepareOneSpec{
        .label = "resnorm_standalone_final",
        .residual_mode =
            metallm::metal::DecoderResidualMode::kFusedResidualRmsNorm,
        .norm_mode = metallm::metal::OutputNormMode::kStandalone,
        .dec_mode = metallm::metal::AttentionDecodeMode::kSinglePass,
        .max_seqs = max_m,
        .max_ctx = 512U,
    });
    auto pb_fused = prepare_one(PrepareOneSpec{
        .label = "resnorm_fused_final",
        .residual_mode =
            metallm::metal::DecoderResidualMode::kFusedResidualRmsNorm,
        .norm_mode = metallm::metal::OutputNormMode::kFusedFinalResidualRmsNorm,
        .dec_mode = metallm::metal::AttentionDecodeMode::kSinglePass,
        .max_seqs = max_m,
        .max_ctx = 512U,
    });
    auto pb_def = prepare_one(PrepareOneSpec{
        .label = "default_projres_standalone_final",
        .residual_mode = metallm::metal::DecoderResidualMode::kDefault,
        .norm_mode = metallm::metal::OutputNormMode::kDefault,
        .dec_mode = metallm::metal::AttentionDecodeMode::kSinglePass,
        .max_seqs = max_m,
        .max_ctx = 512U,
    });
    if (!pb_stand || !pb_fused || !pb_def) {
      std::cerr << "final_norm comparison prepare failed: "
                << (!pb_stand ? pb_stand.error().detail.view()
                              : (!pb_fused ? pb_fused.error().detail.view()
                                           : pb_def.error().detail.view()))
                << "\n";
      return 1;
    }

    const std::uint32_t hist = 128U;
    const std::uint32_t pages_per_row = (hist + 16U) / 16U;
    std::vector<std::vector<std::uint32_t>> row_pages(max_m);
    std::vector<std::uint32_t> prefix_toks(hist);
    for (std::uint32_t t = 0; t < hist; ++t) {
      prefix_toks[t] = static_cast<std::uint32_t>((100U + t * 131U) % vocab);
    }
    std::array<PreparedFullBench*, 3> cmp_pbs = {&*pb_stand, &*pb_fused,
                                                 &*pb_def};
    for (std::uint32_t r = 0; r < max_m; ++r) {
      row_pages[r].resize(pages_per_row);
      for (std::uint32_t p = 0; p < pages_per_row; ++p) {
        row_pages[r][p] = r * pages_per_row + p;
      }
      for (PreparedFullBench* pb : cmp_pbs) {
        metallm::metal::PredictionPrefillRow pr{};
        pr.turn_id = 100U + r;
        pr.slot_index = r;
        pr.backing_id = 100U + r;
        pr.start_position = 0;
        pr.valid_tokens = hist;
        pr.padded_tokens = hist;
        pr.is_final_chunk = false;
        pr.page_table = row_pages[r];
        pr.page_table_version = 1;
        pr.input_tokens = prefix_toks;
        metallm::metal::PredictionRowResult pr_out{};
        if (auto res = pb->runner->prefill_chunk(std::span(&pr, 1),
                                                 std::span(&pr_out, 1));
            !res) {
          std::cerr << "final_norm prefix fill failed: "
                    << res.error().detail.view() << "\n";
          return 1;
        }
      }
    }

    auto run_dec = [&](PreparedFullBench& pb,
                       std::span<const metallm::metal::PredictionDecodeRow> rws,
                       std::span<metallm::metal::PredictionRowResult> outs,
                       TimingSample& smp) -> bool {
      SyncDone done;
      pb.last_gpu_us->store(-1.0, std::memory_order_release);
      const auto t0 = std::chrono::steady_clock::now();
      auto sr =
          pb.runner->submit_decode_step(rws, outs, &SyncDone::on_done, &done);
      const auto t_sub = std::chrono::steady_clock::now();
      if (!sr) {
        std::cerr << "submit_decode_step failed: " << sr.error().detail.view()
                  << "\n";
        return false;
      }
      done.wait();
      const auto t1 = std::chrono::steady_clock::now();
      if (!done.ok) return false;
      smp.sub_us =
          std::chrono::duration<double, std::micro>(t_sub - t0).count();
      smp.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      smp.gpu_us = pb.last_gpu_us->load(std::memory_order_acquire);
      return true;
    };

    const std::array<std::string, 3> dec_names = {
        "norm_cmp_dec_resnorm_standalone",
        "norm_cmp_dec_resnorm_fused_final",
        "norm_cmp_dec_default_projres",
    };
    for (const std::uint32_t m : cfg.full_model.norm_compare_batch_sizes) {
      std::vector<metallm::metal::PredictionDecodeRow> rows(m);
      std::vector<metallm::metal::PredictionRowResult> outs(m);
      for (std::uint32_t r = 0; r < m; ++r) {
        rows[r].turn_id = 100U + r;
        rows[r].slot_index = r;
        rows[r].backing_id = 100U + r;
        rows[r].start_position = hist;
        rows[r].input_token =
            static_cast<std::uint32_t>((500U + r * 17U) % vocab);
        rows[r].page_table = row_pages[r];
        rows[r].page_table_version = 2;
        rows[r].sampling.temperature = 0.0F;
      }

      std::array<FullBenchPoint, 3> pts{};
      for (std::size_t ci = 0; ci < 3; ++ci) {
        const PreparedFullBench& pb = *cmp_pbs[ci];
        pts[ci].section = "final_norm_comparison";
        pts[ci].case_name = dec_names[ci];
        pts[ci].norm_mode = pb.norm_mode;
        pts[ci].decode_mode = pb.decode_mode;
        pts[ci].policy_label = "greedy";
        pts[ci].batch_size = m;
        pts[ci].token_count = 1;
        pts[ci].history_len = hist;
        pts[ci].scratch_bytes = pb.scratch_bytes;
        pts[ci].kv_state_bytes = pb.kv_state_bytes;
        pts[ci].retained_pool_bytes = pb.retained_pool_bytes;
        pts[ci].metal_steady_bytes = pb.metal_steady_bytes;

        TimingSample cold{};
        if (!run_dec(*cmp_pbs[ci], rows, outs, cold)) return 1;
        pts[ci].cold_submit_us = cold.sub_us;
        pts[ci].cold_gpu_us = cold.gpu_us;
        pts[ci].cold_wall_us = cold.wall_us;
        for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
          TimingSample ign{};
          if (!run_dec(*cmp_pbs[ci], rows, outs, ign)) return 1;
        }
      }
      for (std::uint32_t blk = 0; blk < cfg.blocks; ++blk) {
        const bool rev =
            cfg.alternate_variant_order_by_block && ((blk % 2U) == 1U);
        for (std::size_t step = 0; step < 3; ++step) {
          const std::size_t ci = rev ? (2U - step) : step;
          for (std::uint32_t s = 0; s < cfg.submissions_per_block; ++s) {
            TimingSample smp{};
            if (!run_dec(*cmp_pbs[ci], rows, outs, smp)) return 1;
            pts[ci].sub_s.push_back(smp.sub_us);
            pts[ci].gpu_s.push_back(smp.gpu_us);
            pts[ci].wall_s.push_back(smp.wall_us);
          }
        }
      }
      for (auto& pt : pts) {
        finalize_point(pt);
        all_points.push_back(std::move(pt));
      }
    }

    // Also compare prefill final chunk (128 tokens, M=1, selected-row norm).
    {
      auto run_pre = [&](PreparedFullBench& pb, TimingSample& smp) -> bool {
        metallm::metal::HandoffRowLease hl;
        metallm::metal::PredictionPrefillRow pr{};
        pr.turn_id = 100U;
        pr.slot_index = 0;
        pr.backing_id = 100U;
        pr.start_position = 0;
        pr.valid_tokens = hist;
        pr.padded_tokens = hist;
        pr.is_final_chunk = true;
        pr.page_table = row_pages[0];
        pr.page_table_version = 3;
        pr.input_tokens = prefix_toks;
        pr.handoff_out = &hl;
        metallm::metal::PredictionRowResult out{};
        SyncDone done;
        pb.last_gpu_us->store(-1.0, std::memory_order_release);
        const auto t0 = std::chrono::steady_clock::now();
        auto sr = pb.runner->submit_prefill_chunk(
            std::span(&pr, 1), std::span(&out, 1), &SyncDone::on_done, &done);
        const auto t_sub = std::chrono::steady_clock::now();
        if (!sr) return false;
        done.wait();
        const auto t1 = std::chrono::steady_clock::now();
        if (!done.ok) return false;
        smp.sub_us =
            std::chrono::duration<double, std::micro>(t_sub - t0).count();
        smp.wall_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        smp.gpu_us = pb.last_gpu_us->load(std::memory_order_acquire);
        hl.release();
        return true;
      };
      const std::array<std::string, 3> pre_names = {
          "norm_cmp_pre128_resnorm_stand",
          "norm_cmp_pre128_resnorm_fused",
          "norm_cmp_pre128_default_projres",
      };
      std::array<FullBenchPoint, 3> pts{};
      for (std::size_t ci = 0; ci < 3; ++ci) {
        const PreparedFullBench& pb = *cmp_pbs[ci];
        pts[ci].section = "final_norm_comparison";
        pts[ci].case_name = pre_names[ci];
        pts[ci].norm_mode = pb.norm_mode;
        pts[ci].decode_mode = pb.decode_mode;
        pts[ci].policy_label = "handoff_only";
        pts[ci].batch_size = 1;
        pts[ci].token_count = hist;
        pts[ci].history_len = 0;
        pts[ci].scratch_bytes = pb.scratch_bytes;
        pts[ci].kv_state_bytes = pb.kv_state_bytes;
        pts[ci].metal_steady_bytes = pb.metal_steady_bytes;

        TimingSample cold{};
        if (!run_pre(*cmp_pbs[ci], cold)) return 1;
        pts[ci].cold_submit_us = cold.sub_us;
        pts[ci].cold_gpu_us = cold.gpu_us;
        pts[ci].cold_wall_us = cold.wall_us;
        for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
          TimingSample ign{};
          if (!run_pre(*cmp_pbs[ci], ign)) return 1;
        }
      }
      for (std::uint32_t blk = 0; blk < cfg.blocks; ++blk) {
        const bool rev =
            cfg.alternate_variant_order_by_block && ((blk % 2U) == 1U);
        for (std::size_t step = 0; step < 3; ++step) {
          const std::size_t ci = rev ? (2U - step) : step;
          for (std::uint32_t s = 0; s < cfg.submissions_per_block; ++s) {
            TimingSample smp{};
            if (!run_pre(*cmp_pbs[ci], smp)) return 1;
            pts[ci].sub_s.push_back(smp.sub_us);
            pts[ci].gpu_s.push_back(smp.gpu_us);
            pts[ci].wall_s.push_back(smp.wall_us);
          }
        }
      }
      for (auto& pt : pts) {
        finalize_point(pt);
        all_points.push_back(std::move(pt));
      }
    }
  }

  // -------------------------------------------------------------------------
  // Section 2: Projection and selection (`project_and_sample`) across greedy,
  // k=20, k=64, general sampling, and retained logits at M = 1, 4, 5, 8, 16.
  // -------------------------------------------------------------------------
  {
    auto pb = prepare_one(PrepareOneSpec{
        .label = "project_sample",
        .residual_mode = metallm::metal::DecoderResidualMode::kDefault,
        .norm_mode = metallm::metal::OutputNormMode::kDefault,
        .dec_mode = metallm::metal::AttentionDecodeMode::kSinglePass,
        .max_seqs = max_m,
        .max_ctx = 256U,
        .enable_retained = true,
        .retained_slots = max_m,
    });
    if (!pb) {
      std::cerr << "project_sample prepare failed: " << pb.error().detail.view()
                << "\n";
      return 1;
    }

    // Prepare `max_m` real HandoffRowLeases and `max_m` real
    // RetainedLogitsLeases ONCE completely outside timed loops.
    std::vector<metallm::metal::HandoffRowLease> handoffs(max_m);
    std::vector<metallm::metal::RetainedLogitsLease> retained(max_m);
    std::vector<std::uint32_t> prompt_toks(32);
    for (std::uint32_t r = 0; r < max_m; ++r) {
      for (std::uint32_t t = 0; t < 32U; ++t) {
        prompt_toks[t] =
            static_cast<std::uint32_t>((200U + r * 313U + t * 73U) % vocab);
      }
      std::array<std::uint32_t, 2> pgs = {r * 2U, r * 2U + 1U};
      metallm::metal::PredictionPrefillRow pr{};
      pr.turn_id = 1000U + r;
      pr.slot_index = r;
      pr.backing_id = 1000U + r;
      pr.start_position = 0;
      pr.valid_tokens = 32;
      pr.padded_tokens = 32;
      pr.is_final_chunk = true;
      pr.page_table = pgs;
      pr.page_table_version = 1;
      pr.input_tokens = prompt_toks;
      pr.handoff_out = &handoffs[r];
      metallm::metal::PredictionRowResult pr_out{};
      if (auto res = pb->runner->prefill_chunk(std::span(&pr, 1),
                                               std::span(&pr_out, 1));
          !res || !handoffs[r]) {
        std::cerr << "project_sample prefill setup failed\n";
        return 1;
      }

      metallm::metal::PredictionSampleRow sr{};
      sr.turn_id = 1000U + r;
      sr.slot_index = r;
      sr.handoff_row = &handoffs[r];
      sr.sampling.temperature = 0.0F;
      sr.retain_logits_out = &retained[r];
      metallm::metal::PredictionRowResult sr_out{};
      if (auto res = pb->runner->project_and_sample(std::span(&sr, 1),
                                                    std::span(&sr_out, 1));
          !res || !retained[r]) {
        std::cerr << "project_sample retain setup failed\n";
        return 1;
      }
    }

    struct SampleModeSpec {
      std::string name;
      std::string policy_label;
      bool use_retained = false;
      float temperature = 0.0F;
      std::uint32_t top_k = 0;
      float top_p = 1.0F;
    };
    const std::vector<SampleModeSpec> sample_modes = {
        {"proj_sample_greedy", "greedy", false, 0.0F, 0U, 1.0F},
        {"proj_sample_topk20_topp095", "T=0.6,k=20,p=0.95", false, 0.6F, 20U,
         0.95F},
        {"proj_sample_topk64_topp092", "T=0.8,k=64,p=0.92", false, 0.8F, 64U,
         0.92F},
        {"proj_sample_general_topp090", "T=0.8,k=0,p=0.90", false, 0.8F, 0U,
         0.90F},
        {"retained_sample_greedy", "retained_greedy", true, 0.0F, 0U, 1.0F},
        {"retained_sample_topk20_topp095", "retained_T=0.6,k=20,p=0.95", true,
         0.6F, 20U, 0.95F},
        {"retained_sample_general_topp090", "retained_T=0.8,k=0,p=0.90", true,
         0.8F, 0U, 0.90F},
    };

    auto run_ps = [&](std::span<const metallm::metal::PredictionSampleRow> rws,
                      std::span<metallm::metal::PredictionRowResult> outs,
                      TimingSample& smp) -> bool {
      SyncDone done;
      pb->last_gpu_us->store(-1.0, std::memory_order_release);
      const auto t0 = std::chrono::steady_clock::now();
      auto sr = pb->runner->submit_project_and_sample(
          rws, outs, &SyncDone::on_done, &done);
      const auto t_sub = std::chrono::steady_clock::now();
      if (!sr) {
        std::cerr << "submit_project_and_sample failed: "
                  << sr.error().detail.view() << "\n";
        return false;
      }
      done.wait();
      const auto t1 = std::chrono::steady_clock::now();
      if (!done.ok) return false;
      smp.sub_us =
          std::chrono::duration<double, std::micro>(t_sub - t0).count();
      smp.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      smp.gpu_us = pb->last_gpu_us->load(std::memory_order_acquire);
      return true;
    };

    for (const std::uint32_t m : cfg.full_model.project_batch_sizes) {
      std::vector<std::vector<metallm::metal::PredictionSampleRow>> mode_rows(
          sample_modes.size(),
          std::vector<metallm::metal::PredictionSampleRow>(m));
      std::vector<metallm::metal::PredictionRowResult> outs(m);
      std::vector<FullBenchPoint> pts(sample_modes.size());
      for (std::size_t mi = 0; mi < sample_modes.size(); ++mi) {
        const auto& sm = sample_modes[mi];
        for (std::uint32_t r = 0; r < m; ++r) {
          auto& row = mode_rows[mi][r];
          row.turn_id = 2000U + r;
          row.slot_index = r;
          row.handoff_row = sm.use_retained ? nullptr : &handoffs[r];
          row.retained_logits = sm.use_retained ? &retained[r] : nullptr;
          row.sampling.temperature = sm.temperature;
          row.sampling.top_k = sm.top_k;
          row.sampling.top_p = sm.top_p;
          row.sampling.seed = 42000ULL + r;
          row.sampling.generation_index = 1ULL;
        }
        pts[mi].section = "project_and_sample";
        pts[mi].case_name = sm.name;
        pts[mi].norm_mode = pb->norm_mode;
        pts[mi].decode_mode = pb->decode_mode;
        pts[mi].policy_label = sm.policy_label;
        pts[mi].batch_size = m;
        pts[mi].token_count = 1;
        pts[mi].history_len = 0;
        pts[mi].scratch_bytes = pb->scratch_bytes;
        pts[mi].kv_state_bytes = pb->kv_state_bytes;
        pts[mi].retained_pool_bytes = pb->retained_pool_bytes;
        pts[mi].metal_steady_bytes = pb->metal_steady_bytes;

        TimingSample cold{};
        if (!run_ps(mode_rows[mi], outs, cold)) return 1;
        pts[mi].cold_submit_us = cold.sub_us;
        pts[mi].cold_gpu_us = cold.gpu_us;
        pts[mi].cold_wall_us = cold.wall_us;
        for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
          TimingSample ign{};
          if (!run_ps(mode_rows[mi], outs, ign)) return 1;
        }
      }

      for (std::uint32_t blk = 0; blk < cfg.blocks; ++blk) {
        const bool rev =
            cfg.alternate_variant_order_by_block && ((blk % 2U) == 1U);
        for (std::size_t step = 0; step < sample_modes.size(); ++step) {
          const std::size_t mi = rev ? (sample_modes.size() - 1U - step) : step;
          for (std::uint32_t s = 0; s < cfg.submissions_per_block; ++s) {
            TimingSample smp{};
            if (!run_ps(mode_rows[mi], outs, smp)) return 1;
            pts[mi].sub_s.push_back(smp.sub_us);
            pts[mi].gpu_s.push_back(smp.gpu_us);
            pts[mi].wall_s.push_back(smp.wall_us);
          }
        }
      }
      for (auto& pt : pts) {
        finalize_point(pt);
        all_points.push_back(std::move(pt));
      }
    }
  }

  // -------------------------------------------------------------------------
  // Section 3: Single prediction from decode (`decode_step`, all 28 layers +
  // final RMSNorm + vocab projection + GPU sampling in 1 CB) with populated
  // short (128) and long (2048, 4096) contexts.
  // -------------------------------------------------------------------------
  {
    const std::uint32_t max_dec_m =
        *std::max_element(cfg.full_model.decode_batch_sizes.begin(),
                          cfg.full_model.decode_batch_sizes.end());
    struct DecodePathSpec {
      std::string name;
      metallm::metal::AttentionDecodeMode mode;
      std::uint32_t split_parts;
    };
    const std::vector<DecodePathSpec> dec_paths = {
        {"single", metallm::metal::AttentionDecodeMode::kSinglePass, 0U},
        {"split_kv", metallm::metal::AttentionDecodeMode::kSplitKv,
         cfg.full_model.split_kv_partitions},
    };

    for (const DecodePathSpec& dp : dec_paths) {
      auto pb = prepare_one(PrepareOneSpec{
          .label = "decode_" + dp.name,
          .residual_mode = metallm::metal::DecoderResidualMode::kDefault,
          .norm_mode = metallm::metal::OutputNormMode::kDefault,
          .dec_mode = dp.mode,
          .split_parts = dp.split_parts,
          .max_seqs = max_dec_m,
          .max_ctx = cfg.full_model.max_context,
      });
      if (!pb) {
        std::cerr << "decode_single_prediction prepare failed (" << dp.name
                  << "): " << pb.error().detail.view() << "\n";
        return 1;
      }

      for (const std::uint32_t hist : cfg.full_model.decode_histories) {
        // Populate KV cache ONCE up to `hist` for `max_dec_m` rows outside
        // timing.
        const std::uint32_t pages_per_row = (hist + 16U) / 16U;
        std::vector<std::vector<std::uint32_t>> row_pages(max_dec_m);
        for (std::uint32_t r = 0; r < max_dec_m; ++r) {
          row_pages[r].resize(pages_per_row);
          for (std::uint32_t p = 0; p < pages_per_row; ++p) {
            row_pages[r][p] = r * pages_per_row + p;
          }
          std::uint64_t pt_ver = 1;
          for (std::uint32_t pos = 0; pos < hist;
               pos += cfg.full_model.max_batch_tokens) {
            const std::uint32_t take = std::min<std::uint32_t>(
                cfg.full_model.max_batch_tokens, hist - pos);
            const std::uint32_t need_pages = (pos + take + 15U) / 16U;
            std::vector<std::uint32_t> chunk(take);
            for (std::uint32_t k = 0; k < take; ++k) {
              chunk[k] = static_cast<std::uint32_t>(
                  (100U + r * 997U + (pos + k) * 131U) % vocab);
            }
            metallm::metal::PredictionPrefillRow pr{};
            pr.turn_id = 3000U + r;
            pr.slot_index = r;
            pr.backing_id = 3000U + r;
            pr.start_position = pos;
            pr.valid_tokens = take;
            pr.padded_tokens = take;
            pr.is_final_chunk = false;
            pr.page_table = std::span(row_pages[r].data(), need_pages);
            pr.page_table_version = pt_ver++;
            pr.input_tokens = chunk;
            metallm::metal::PredictionRowResult pr_out{};
            if (auto res = pb->runner->prefill_chunk(std::span(&pr, 1),
                                                     std::span(&pr_out, 1));
                !res) {
              std::cerr << "decode prefix fill failed at hist=" << hist << ": "
                        << res.error().detail.view() << "\n";
              return 1;
            }
          }
        }

        for (const std::uint32_t m : cfg.full_model.decode_batch_sizes) {
          struct PolSpec {
            std::string suffix;
            std::string label;
            float temp;
            std::uint32_t k;
            float p;
          };
          const std::array<PolSpec, 2> pols = {{
              {"greedy", "greedy", 0.0F, 0U, 1.0F},
              {"topk20", "T=0.6,k=20,p=0.95", 0.6F, 20U, 0.95F},
          }};
          for (const auto& pol : pols) {
            std::vector<metallm::metal::PredictionDecodeRow> rows(m);
            std::vector<metallm::metal::PredictionRowResult> outs(m);
            for (std::uint32_t r = 0; r < m; ++r) {
              rows[r].turn_id = 3000U + r;
              rows[r].slot_index = r;
              rows[r].backing_id = 3000U + r;
              rows[r].start_position = hist;
              rows[r].input_token =
                  static_cast<std::uint32_t>((777U + r * 31U + hist) % vocab);
              rows[r].page_table = row_pages[r];
              rows[r].page_table_version = 100000ULL;
              rows[r].sampling.temperature = pol.temp;
              rows[r].sampling.top_k = pol.k;
              rows[r].sampling.top_p = pol.p;
              rows[r].sampling.seed = 90000ULL + r;
              rows[r].sampling.generation_index = 1ULL;
            }

            auto run_one = [&](TimingSample& smp) -> bool {
              SyncDone done;
              pb->last_gpu_us->store(-1.0, std::memory_order_release);
              const auto t0 = std::chrono::steady_clock::now();
              auto sr = pb->runner->submit_decode_step(
                  rows, outs, &SyncDone::on_done, &done);
              const auto t_sub = std::chrono::steady_clock::now();
              if (!sr) return false;
              done.wait();
              const auto t1 = std::chrono::steady_clock::now();
              if (!done.ok) return false;
              smp.sub_us =
                  std::chrono::duration<double, std::micro>(t_sub - t0).count();
              smp.wall_us =
                  std::chrono::duration<double, std::micro>(t1 - t0).count();
              smp.gpu_us = pb->last_gpu_us->load(std::memory_order_acquire);
              return true;
            };

            FullBenchPoint pt{};
            pt.section = "decode_single_prediction";
            pt.case_name = "decode_" + dp.name + "_" + pol.suffix;
            pt.norm_mode = pb->norm_mode;
            pt.decode_mode = pb->decode_mode;
            pt.policy_label = pol.label;
            pt.batch_size = m;
            pt.token_count = 1;
            pt.history_len = hist;
            pt.scratch_bytes = pb->scratch_bytes;
            pt.kv_state_bytes = pb->kv_state_bytes;
            pt.retained_pool_bytes = pb->retained_pool_bytes;
            pt.metal_steady_bytes = pb->metal_steady_bytes;

            TimingSample cold{};
            if (!run_one(cold)) return 1;
            pt.cold_submit_us = cold.sub_us;
            pt.cold_gpu_us = cold.gpu_us;
            pt.cold_wall_us = cold.wall_us;
            for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
              TimingSample ign{};
              if (!run_one(ign)) return 1;
            }
            for (std::uint32_t blk = 0; blk < cfg.blocks; ++blk) {
              for (std::uint32_t s = 0; s < cfg.submissions_per_block; ++s) {
                TimingSample smp{};
                if (!run_one(smp)) return 1;
                pt.sub_s.push_back(smp.sub_us);
                pt.gpu_s.push_back(smp.gpu_us);
                pt.wall_s.push_back(smp.wall_us);
              }
            }
            finalize_point(pt);
            all_points.push_back(std::move(pt));
          }
        }
      }
    }
  }

  std::ostringstream os;
  os << "{\n";
  os << "  \"workload\": \"" << json_escape(cfg.name) << "\",\n";
  os << "  \"segment\": \"full_model_suite\",\n";
  os << "  \"model_family\": \"" << json_escape(cfg.model_family) << "\",\n";
  os << "  \"model_shape\": {\n";
  os << "    \"layers\": " << resolved_model.layers.size() << ",\n";
  os << "    \"hidden_size\": " << resolved_model.hidden_size << ",\n";
  os << "    \"vocabulary_size\": " << resolved_model.vocabulary_size << ",\n";
  os << "    \"tied_output_head\": "
     << (resolved_model.output.tied_embedding ? "true" : "false") << "\n";
  os << "  },\n";
  write_environment_json(os, live_dev);
  os << "  \"precision\": "
        "\"bf16_weights_bf16_activations_bf16_kv_fp32_logits_fp32_accum\",\n";
  os << "  \"synchronization\": \"single_in_flight_MTL4CommitFeedback\",\n";
  os << "  \"counterbalanced_blocks\": "
     << (cfg.alternate_variant_order_by_block ? "true" : "false") << ",\n";
  os << "  \"setup_outside_timing\": true,\n";
  os << "  \"warmup_submissions\": " << cfg.warmup_submissions << ",\n";
  os << "  \"blocks\": " << cfg.blocks << ",\n";
  os << "  \"submissions_per_block\": " << cfg.submissions_per_block << ",\n";
  os << "  \"points\": [\n";
  for (std::size_t i = 0; i < all_points.size(); ++i) {
    const FullBenchPoint& p = all_points[i];
    os << "    {"
       << "\"section\":\"" << json_escape(p.section) << "\","
       << "\"case\":\"" << json_escape(p.case_name) << "\","
       << "\"norm_mode\":\"" << json_escape(p.norm_mode) << "\","
       << "\"decode_mode\":\"" << json_escape(p.decode_mode) << "\","
       << "\"policy\":\"" << json_escape(p.policy_label) << "\","
       << "\"batch_size\":" << p.batch_size << ","
       << "\"token_count\":" << p.token_count << ","
       << "\"history_len\":" << p.history_len << ","
       << "\"samples\":" << p.samples << ","
       << "\"scratch_bytes\":" << p.scratch_bytes << ","
       << "\"kv_state_bytes\":" << p.kv_state_bytes << ","
       << "\"retained_pool_bytes\":" << p.retained_pool_bytes << ","
       << "\"metal_steady_bytes\":" << p.metal_steady_bytes << "," << std::fixed
       << std::setprecision(3) << "\"cold_submit_us\":" << p.cold_submit_us
       << ","
       << "\"cold_gpu_us\":" << p.cold_gpu_us << ","
       << "\"cold_wall_us\":" << p.cold_wall_us << ","
       << "\"submit_p50_us\":" << p.submit_p50_us << ","
       << "\"submit_p95_us\":" << p.submit_p95_us << ","
       << "\"gpu_p50_us\":" << p.gpu_p50_us << ","
       << "\"gpu_p95_us\":" << p.gpu_p95_us << ","
       << "\"wall_p50_us\":" << p.wall_p50_us << ","
       << "\"wall_p95_us\":" << p.wall_p95_us << "}"
       << (i + 1 < all_points.size() ? "," : "") << "\n";
  }
  os << "  ]\n}\n";

  std::string write_err;
  if (!write_atomic_file(cli.output_path, os.str(), write_err)) {
    std::cerr << write_err << "\n";
    return 1;
  }
  std::cout << "Saved full-model benchmark JSON to " << cli.output_path.string()
            << "\n";
  return 0;
}

int run_main(int argc, char** argv) {
  CliOptions cli;
  std::string err;
  if (!parse_cli(argc, argv, cli, err)) {
    std::cerr << err << "\n";
    return 2;
  }

#ifndef NDEBUG
  if (!cli.allow_debug_build) {
    std::cerr
        << "refusing to collect benchmark measurements from a non-Release "
           "build (pass --allow-debug-build only for smoke testing)\n";
    return 2;
  }
#endif

  if (!check_clean_environment(err)) {
    std::cerr << err << "\n";
    return 2;
  }

  WorkloadConfig cfg;
  if (!load_workload_config(cli.config_path, cfg, err)) {
    std::cerr << err << "\n";
    return 2;
  }

  auto live_dev = metallm::runtime::query_default_device();
  if (!live_dev) {
    std::cerr << "query_default_device failed: "
              << live_dev.error().detail.view() << "\n";
    return 1;
  }
  if (auto ok = metallm::metal::check_metal4_device_support(*live_dev); !ok) {
    std::cerr << "Metal 4 device check failed: " << ok.error().detail.view()
              << "\n";
    return 1;
  }

  metallm::models::ModelStoreConfig store_cfg;
  store_cfg.model_directory = cli.store_dir;
  auto store = metallm::models::ModelStore::open(store_cfg);
  if (!store) {
    std::cerr << "ModelStore::open failed: " << store.error().detail.view()
              << "\n";
    return 1;
  }

  metallm::models::AcquisitionService acq(*store, nullptr,
                                          metallm::models::Credentials{},
                                          metallm::models::AcquisitionLimits{});
  metallm::models::ArtifactRequest acq_req;
  acq_req.source =
      metallm::models::LocalSource{.root = cli.model_dir, .paths = {}};
  const std::stop_source acq_stop;
  auto acq_plan = acq.resolve(acq_req, nullptr, acq_stop.get_token());
  if (!acq_plan) {
    std::cerr << "failed to resolve requested model '" << cli.model_dir.string()
              << "': " << acq_plan.error().detail.view() << "\n";
    return 1;
  }
  auto acquired = acq.acquire(*acq_plan, nullptr, acq_stop.get_token());
  if (!acquired) {
    std::cerr << "failed to acquire requested model '" << cli.model_dir.string()
              << "': " << acquired.error().detail.view() << "\n";
    return 1;
  }
  const metallm::models::ArtifactId requested_art_id = acquired->manifest().id;
  auto desc = metallm::models::describe(*store, requested_art_id,
                                        metallm::models::ParseLimits{});
  if (!desc || !desc->inspection.has_value()) {
    std::cerr << "failed to inspect acquired model\n";
    return 1;
  }
  auto resolved_model =
      metallm::models::AdapterRegistry::default_adapters().resolve(
          *desc->inspection);
  if (!resolved_model) {
    std::cerr << "failed to resolve model adapter: "
              << resolved_model.error().detail.view() << "\n";
    return 1;
  }

  const std::uint64_t vocab = resolved_model->vocabulary_size;
  std::uint64_t rng_state = cfg.seed;
  std::uint64_t next_submission_id = 1;

  if (cfg.segment == "attention_suite") {
    struct AttnSamplePoint {
      std::string case_name;
      std::string kind;
      std::string execution_scope;
      std::string selection_mode;
      std::string decode_mode;
      std::string kv_encoding;
      std::uint32_t split_kv_partitions = 0;
      std::uint32_t queries_per_simd = 0;
      std::uint32_t prefill_variant = 0;
      std::uint32_t active_rows = 1;
      std::uint32_t token_count = 1;
      std::uint32_t history_len = 0;
      std::uint32_t samples = 0;
      double cold_submit_us = 0.0;
      double cold_gpu_us = 0.0;
      double cold_wall_us = 0.0;
      double submit_p50_us = 0.0;
      double submit_p95_us = 0.0;
      double gpu_p50_us = 0.0;
      double gpu_p95_us = 0.0;
      double wall_p50_us = 0.0;
      double wall_p95_us = 0.0;
    };

    auto pct = [](std::vector<double> v, double p) -> double {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      const double idx = p * static_cast<double>(v.size() - 1U);
      const auto lo = static_cast<std::size_t>(std::floor(idx));
      const auto hi = std::min(v.size() - 1U, lo + 1U);
      const double frac = idx - static_cast<double>(lo);
      return v[lo] * (1.0 - frac) + v[hi] * frac;
    };

    std::vector<AttnSamplePoint> points;
    const std::stop_source stop;

    std::cout << "Metal 4 Attention Suite (" << cfg.name << ", "
              << live_dev->name << ", " << cfg.blocks << "x"
              << cfg.submissions_per_block << " samples, "
              << cfg.warmup_submissions << " warmups):\n";
    std::cout << std::left << std::setw(28) << "Case" << std::right
              << std::setw(5) << "Rows" << std::setw(6) << "Toks"
              << std::setw(7) << "Hist" << std::setw(11) << "Sub p50"
              << std::setw(11) << "GPU p50" << std::setw(11) << "GPU p95"
              << std::setw(11) << "Wall p50" << std::setw(11) << "Cold GPU"
              << "\n";

    for (const AttentionBenchCaseSpec& ac : cfg.attention_cases) {
      const bool layer_only = (ac.execution_scope ==
                               metallm::metal::ExecutionScope::kAttentionLayer);
      BenchmarkExecutionOptions beo{};
      beo.base.execution_scope = ac.execution_scope;
      beo.base.attention_layer_index = 0;
      beo.base.selection_mode = ac.selection_mode;
      beo.base.attention_decode_mode = ac.decode_mode;
      beo.base.kv_cache_encoding = ac.kv_encoding;
      beo.base.kv_cache_access = ac.kv_access;
      beo.base.split_kv_partitions = ac.split_kv_partitions;
      beo.base.max_in_flight_submissions = cfg.max_in_flight;
      beo.base.command_slots = cfg.command_slots;
      if (layer_only) {
        beo.base.attention_input_rows = ac.max_batch_tokens;
        beo.segment = BenchmarkSegment::kLayerAttention;
      } else {
        beo.segment = BenchmarkSegment::kEmbeddingToLayerAttention;
      }
      beo.attention_queries_per_simd = ac.queries_per_simd;
      beo.attention_prefill_variant = ac.prefill_variant;
      if (ac.decode_mode == metallm::metal::AttentionDecodeMode::kSplitKv) {
        beo.split_kv_min_context = 1U;
      }

      auto impl = make_segment_benchmark_execution(beo);
      metallm::runtime::ExecutionRegistry reg;
      reg.add(impl);

      metallm::runtime::WorkloadSettings ws{};
      ws.worker_limit = ac.max_sequences;
      ws.reserved_sessions = ac.max_sequences;
      ws.max_batch_tokens = ac.max_batch_tokens;
      ws.max_context_tokens = ac.max_context;
      ws.cache_budget_bytes = 10ULL << 30U;
      ws.ane_prefill = metallm::runtime::AnePrefillPolicy::kDisabled;

      auto conf = metallm::runtime::configure_model(
          *store, *resolved_model, *live_dev, reg, ws, stop.get_token());
      if (!conf || !conf->plan.has_value()) {
        std::cerr << "configure failed for " << ac.name << ": "
                  << (conf ? conf->readiness.detail
                           : std::string(conf.error().detail.view()))
                  << "\n";
        return 1;
      }
      metallm::runtime::ReservationLedger ledger(
          live_dev->unified_memory_bytes,
          live_dev->recommended_max_working_set);
      const auto a = metallm::runtime::assess(*conf->plan, *resolved_model,
                                              *live_dev, reg, ledger);
      if (a.status != metallm::runtime::Assessment::Status::kEligible ||
          !a.plan.has_value()) {
        std::cerr << "assess failed for " << ac.name << "\n";
        return 1;
      }
      auto rsv = ledger.reserve(*a.plan);
      if (!rsv) {
        std::cerr << "reserve failed for " << ac.name << "\n";
        return 1;
      }
      auto prep =
          metallm::runtime::prepare(*resolved_model, *a.plan, std::move(*rsv),
                                    *impl, *store, stop.get_token());
      if (!prep) {
        std::cerr << "prepare failed for " << ac.name << ": "
                  << prep.error().detail.view() << "\n";
        return 1;
      }
      std::atomic<double> last_gpu_us{-1.0};
      BenchmarkExecutorOptions bopts{};
      bopts.max_in_flight_submissions = cfg.max_in_flight;
      bopts.slot_count = cfg.command_slots;
      bopts.last_gpu_us = &last_gpu_us;
      auto runner = create_segment_benchmark_runner(*prep, bopts);
      if (!runner) {
        std::cerr << "create benchmark runner failed for " << ac.name << ": "
                  << runner.error().detail.view() << "\n";
        return 1;
      }
      if (layer_only) {
        const std::size_t h_dim =
            static_cast<std::size_t>(resolved_model->hidden_size);
        std::vector<std::byte> x_rows(
            static_cast<std::size_t>(ac.max_batch_tokens) * h_dim * 2U);
        std::uint64_t x_rng = cfg.seed ^ 0xA5A5A5A55A5A5A5AULL;
        for (std::size_t i = 0; i < x_rows.size() / 2U; ++i) {
          const std::uint64_t u = splitmix64_next(x_rng);
          const float val = (static_cast<float>(u >> 40U) /
                                 static_cast<float>(1U << 24U) * 2.0F -
                             1.0F) *
                            0.75F;
          const std::uint32_t fbits = std::bit_cast<std::uint32_t>(val);
          const std::uint16_t bf = static_cast<std::uint16_t>(
              (fbits + 0x7FFFU + ((fbits >> 16U) & 1U)) >> 16U);
          std::memcpy(x_rows.data() + i * 2U, &bf, sizeof(bf));
        }
        if (auto wr = (*runner)->write_input_rows(0, x_rows); !wr) {
          std::cerr << "write_input_rows failed for " << ac.name << ": "
                    << wr.error().detail.view() << "\n";
          return 1;
        }
      }

      const std::uint32_t avail_pages =
          (*prep)->cache_planes().empty()
              ? 0U
              : (*prep)->cache_planes().front().page_or_slot_count;

      for (const std::uint32_t n_rows : ac.active_rows) {
        for (const std::uint32_t tok_cnt : ac.token_counts) {
          for (const std::uint32_t hist : ac.history_lengths) {
            const std::uint32_t pages_per_row = (hist + tok_cnt + 15U) / 16U;
            if (static_cast<std::uint64_t>(n_rows) * pages_per_row >
                avail_pages) {
              std::cerr << "ERROR: insufficient KV pages for " << ac.name
                        << " rows=" << n_rows << " hist=" << hist
                        << " toks=" << tok_cnt << " (needs "
                        << static_cast<std::uint64_t>(n_rows) * pages_per_row
                        << " pages, avail=" << avail_pages
                        << "); refusing silent skip\n";
              return 1;
            }
            if (hist + tok_cnt > ac.max_context) {
              std::cerr << "ERROR: hist + tok_cnt (" << (hist + tok_cnt)
                        << ") exceeds max_context (" << ac.max_context
                        << ") for " << ac.name << "\n";
              return 1;
            }

            std::vector<std::vector<std::uint32_t>> row_tokens(n_rows);
            std::vector<std::vector<std::uint32_t>> row_pages(n_rows);
            std::uint32_t next_pg = 0;
            for (std::uint32_t r = 0; r < n_rows; ++r) {
              row_tokens[r].resize(tok_cnt);
              for (std::uint32_t t = 0; t < tok_cnt; ++t) {
                row_tokens[r][t] = static_cast<std::uint32_t>(
                    (100U + r * 997U + (hist + t) * 131U) % vocab);
              }
              row_pages[r].resize(pages_per_row);
              for (std::uint32_t p = 0; p < pages_per_row; ++p) {
                row_pages[r][p] = next_pg++;
              }
            }

            // Materialize real KV cache prefixes [0..hist) on GPU via
            // ExecutionPhase::kPrefill OUTSIDE timing so every decode and
            // resumed-prefill sample reads real populated K/V cache state.
            if (hist > 0U) {
              std::vector<std::uint32_t> chunk_toks;
              chunk_toks.reserve(ac.max_batch_tokens);
              for (std::uint32_t r = 0; r < n_rows; ++r) {
                std::uint64_t pt_ver = 1;
                for (std::uint32_t pos = 0; pos < hist;
                     pos += ac.max_batch_tokens) {
                  const std::uint32_t take =
                      std::min<std::uint32_t>(ac.max_batch_tokens, hist - pos);
                  const std::uint32_t need_pages = (pos + take + 15U) / 16U;
                  chunk_toks.resize(take);
                  for (std::uint32_t k = 0; k < take; ++k) {
                    chunk_toks[k] = static_cast<std::uint32_t>(
                        (100U + r * 997U + (pos + k) * 131U) % vocab);
                  }
                  metallm::metal::AttentionSegmentRow pr{};
                  pr.turn_id = 1000ULL + r;
                  pr.slot_index = r;
                  pr.backing_id = 5000ULL + r;
                  pr.start_position = pos;
                  pr.valid_tokens = take;
                  pr.padded_tokens = take;
                  pr.page_table_version = pt_ver++;
                  if (!layer_only) {
                    pr.input_tokens = chunk_toks;
                  }
                  pr.page_table = std::span(row_pages[r].data(), need_pages);
                  metallm::metal::AttentionSegmentRequest preq{};
                  preq.phase = metallm::runtime::ExecutionPhase::kPrefill;
                  preq.rows = std::span(&pr, 1);
                  if (auto pres = (*runner)->execute(preq); !pres) {
                    std::cerr << "prefix materialization failed (" << ac.name
                              << " row=" << r << " pos=" << pos
                              << "): " << pres.error().detail.view() << "\n";
                    return 1;
                  }
                }
              }
            }

            const bool is_decode = (ac.kind == "decode");
            const metallm::runtime::ExecutionPhase run_phase =
                is_decode ? metallm::runtime::ExecutionPhase::kDecode
                          : metallm::runtime::ExecutionPhase::kPrefill;
            std::vector<metallm::metal::AttentionSegmentRow> rows(n_rows);
            for (std::uint32_t r = 0; r < n_rows; ++r) {
              rows[r].turn_id = 1000ULL + r;
              rows[r].slot_index = r;
              rows[r].backing_id = 5000ULL + r;
              rows[r].start_position = hist;
              rows[r].valid_tokens = tok_cnt;
              rows[r].padded_tokens = tok_cnt;
              rows[r].page_table_version = 100000ULL;
              if (!layer_only) {
                rows[r].input_tokens = row_tokens[r];
              }
              rows[r].page_table = row_pages[r];
            }

            struct TimingSample {
              double submit_us = 0.0;
              double gpu_us = 0.0;
              double wall_us = 0.0;
            };
            struct SyncDone {
              std::mutex mu;
              std::condition_variable cv;
              bool done = false;
              bool ok = false;
              ErrorCode err_code = ErrorCode::kIo;
              static void on_done(void* ctx,
                                  const metallm::Result<void>& st) noexcept {
                auto* self = static_cast<SyncDone*>(ctx);
                {
                  const std::scoped_lock lock(self->mu);
                  self->ok = st.has_value();
                  if (!st.has_value()) {
                    self->err_code = st.error().code;
                  }
                  self->done = true;
                  self->cv.notify_one();
                }
              }
              void wait() {
                std::unique_lock lock(mu);
                cv.wait(lock, [&] { return done; });
              }
            };
            auto run_one = [&](TimingSample& out_sample) -> bool {
              SyncDone done;
              last_gpu_us.store(-1.0, std::memory_order_release);
              metallm::metal::AttentionSegmentRequest req{};
              req.phase = run_phase;
              req.rows = rows;

              const auto t0 = std::chrono::steady_clock::now();
              auto sr = (*runner)->submit(req, &SyncDone::on_done, &done);
              const auto t_sub = std::chrono::steady_clock::now();
              if (!sr) {
                std::cerr << "submit failed (" << ac.name
                          << "): " << sr.error().detail.view() << "\n";
                return false;
              }
              done.wait();
              const auto t1 = std::chrono::steady_clock::now();
              if (!done.ok) {
                std::cerr << "GPU execution failed (" << ac.name
                          << "), code=" << static_cast<int>(done.err_code)
                          << "\n";
                return false;
              }
              out_sample.submit_us =
                  std::chrono::duration<double, std::micro>(t_sub - t0).count();
              out_sample.wall_us =
                  std::chrono::duration<double, std::micro>(t1 - t0).count();
              out_sample.gpu_us = last_gpu_us.load(std::memory_order_acquire);
              return true;
            };

            AttnSamplePoint pt;
            pt.case_name = ac.name;
            pt.kind = ac.kind;
            pt.execution_scope = layer_only ? "layer-attn" : "embed-layer-attn";
            pt.selection_mode = std::string(
                metallm::metal::kernel_selection_mode_name(ac.selection_mode));
            pt.decode_mode = std::string(
                metallm::metal::attention_decode_mode_name(ac.decode_mode));
            pt.kv_encoding =
                (ac.kv_encoding == metallm::Encoding::kF16) ? "f16" : "bf16";
            pt.split_kv_partitions = ac.split_kv_partitions;
            pt.queries_per_simd = ac.queries_per_simd;
            pt.prefill_variant = ac.prefill_variant;
            pt.active_rows = n_rows;
            pt.token_count = tok_cnt;
            pt.history_len = hist;

            // Measure first submission after real prefix materialization.
            TimingSample cold{};
            if (!run_one(cold)) {
              return 1;
            }
            pt.cold_submit_us = cold.submit_us;
            pt.cold_gpu_us = cold.gpu_us;
            pt.cold_wall_us = cold.wall_us;
            for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
              TimingSample ignored{};
              if (!run_one(ignored)) return 1;
            }
            const std::uint32_t total_samples =
                cfg.blocks * cfg.submissions_per_block;
            std::vector<double> sub_s;
            std::vector<double> gpu_s;
            std::vector<double> wall_s;
            sub_s.reserve(total_samples);
            gpu_s.reserve(total_samples);
            wall_s.reserve(total_samples);
            for (std::uint32_t i = 0; i < total_samples; ++i) {
              TimingSample ts{};
              if (!run_one(ts)) return 1;
              sub_s.push_back(ts.submit_us);
              gpu_s.push_back(ts.gpu_us);
              wall_s.push_back(ts.wall_us);
            }
            pt.samples = total_samples;
            pt.submit_p50_us = pct(sub_s, 0.50);
            pt.submit_p95_us = pct(sub_s, 0.95);
            pt.gpu_p50_us = pct(gpu_s, 0.50);
            pt.gpu_p95_us = pct(gpu_s, 0.95);
            pt.wall_p50_us = pct(wall_s, 0.50);
            pt.wall_p95_us = pct(wall_s, 0.95);

            std::cout << std::left << std::setw(28) << pt.case_name
                      << std::right << std::setw(5) << pt.active_rows
                      << std::setw(6) << pt.token_count << std::setw(7)
                      << pt.history_len << std::fixed << std::setprecision(2)
                      << std::setw(11) << pt.submit_p50_us << std::setw(11)
                      << pt.gpu_p50_us << std::setw(11) << pt.gpu_p95_us
                      << std::setw(11) << pt.wall_p50_us << std::setw(11)
                      << pt.cold_gpu_us << "\n";
            points.push_back(std::move(pt));
          }
        }
      }
    }

    std::filesystem::create_directories(cli.output_path.parent_path());
    std::ofstream out(cli.output_path, std::ios::trunc);
    if (!out) {
      std::cerr << "failed to open output: " << cli.output_path << "\n";
      return 1;
    }
    out << "{\n"
        << "  \"workload\": \"" << cfg.name << "\",\n"
        << "  \"model_family\": \"" << cfg.model_family << "\",\n"
        << "  \"device\": \"" << live_dev->name << "\",\n"
        << "  \"os_build\": \"" << live_dev->os_build << "\",\n"
        << "  \"build_type\": \"Release\",\n"
        << "  \"synchronization\": \"single_in_flight_MTL4CommitFeedback\",\n"
        << "  \"prefix_materialized\": true,\n"
        << "  \"decode_phase_used\": true,\n"
        << "  \"warmup_submissions\": " << cfg.warmup_submissions << ",\n"
        << "  \"blocks\": " << cfg.blocks << ",\n"
        << "  \"submissions_per_block\": " << cfg.submissions_per_block << ",\n"
        << "  \"points\": [\n";
    for (std::size_t i = 0; i < points.size(); ++i) {
      const AttnSamplePoint& p = points[i];
      out << "    {"
          << "\"case\":\"" << p.case_name << "\","
          << "\"kind\":\"" << p.kind << "\","
          << "\"execution_scope\":\"" << p.execution_scope << "\","
          << "\"selection_mode\":\"" << p.selection_mode << "\","
          << "\"decode_mode\":\"" << p.decode_mode << "\","
          << "\"kv_encoding\":\"" << p.kv_encoding << "\","
          << "\"split_kv_partitions\":" << p.split_kv_partitions << ","
          << "\"queries_per_simd\":" << p.queries_per_simd << ","
          << "\"prefill_variant\":" << p.prefill_variant << ","
          << "\"active_rows\":" << p.active_rows << ","
          << "\"token_count\":" << p.token_count << ","
          << "\"history_len\":" << p.history_len << ","
          << "\"samples\":" << p.samples << "," << std::fixed
          << std::setprecision(3) << "\"cold_submit_us\":" << p.cold_submit_us
          << ","
          << "\"cold_gpu_us\":" << p.cold_gpu_us << ","
          << "\"cold_wall_us\":" << p.cold_wall_us << ","
          << "\"submit_p50_us\":" << p.submit_p50_us << ","
          << "\"submit_p95_us\":" << p.submit_p95_us << ","
          << "\"gpu_p50_us\":" << p.gpu_p50_us << ","
          << "\"gpu_p95_us\":" << p.gpu_p95_us << ","
          << "\"wall_p50_us\":" << p.wall_p50_us << ","
          << "\"wall_p95_us\":" << p.wall_p95_us << "}"
          << (i + 1 < points.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    std::cout << "Saved attention benchmark JSON to "
              << cli.output_path.string() << "\n";
    return 0;
  }

  if (cfg.segment == "decoder_suite") {
    return run_decoder_suite_benchmark(cli, cfg, *store, *resolved_model,
                                       *live_dev, vocab);
  }
  if (cfg.segment == "full_model_suite") {
    return run_full_model_suite_benchmark(cli, cfg, *store, *resolved_model,
                                          *live_dev, vocab);
  }

  if (cfg.segment == "linear_suite") {
    std::vector<LinearCaseResult> case_results;
    case_results.reserve(cfg.cases.size());

    for (const LinearCaseSpec& spec : cfg.cases) {
      const std::uint32_t max_rows =
          *std::max_element(spec.row_counts.begin(), spec.row_counts.end());
      PreparedVariant pv;
      if (!prepare_benchmark_variant(*store, *resolved_model, *live_dev,
                                     max_rows, cfg, cli.input_dir, spec, pv,
                                     err)) {
        std::cerr << err << "\n";
        return 1;
      }

      LinearCaseResult cr;
      cr.name = spec.name;
      cr.workload = spec.workload;
      cr.linear_variant = std::string(linear_variant_name(spec.linear_variant));
      cr.selection_mode = std::string(
          metallm::metal::kernel_selection_mode_name(spec.selection_mode));
      cr.backing_mode = pv.backing_mode;
      cr.x_file = pv.x_file_resolved;
      cr.x_file_sha256 = pv.x_file_sha256;
      cr.steady_bytes = pv.steady_bytes;
      cr.metal_steady_bytes = pv.metal_steady_bytes;
      cr.scratch_bytes = pv.scratch_bytes;
      cr.transform_asset_count = pv.transform_asset_count;
      cr.use_row_indices = pv.use_row_indices;
      cr.use_handoff_leases = pv.use_handoff_leases;
      cr.ext_rows = pv.ext_rows;

      for (const std::uint32_t rows : spec.row_counts) {
        const auto seqs = make_sequences_for_variant(
            pv, SequenceGenSpec{.rows = rows, .count = 8U, .vocab = vocab},
            rng_state);
        for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
          SubmissionTiming ignored{};
          std::span<const std::uint32_t> sp =
              seqs.empty()
                  ? std::span<const std::uint32_t>{}
                  : std::span<const std::uint32_t>(seqs[w % seqs.size()]);
          const std::uint64_t sub_id = next_submission_id++;
          if (!execute_timed_submission(
                  pv,
                  SubmissionRequest{
                      .tokens = sp, .row_count = rows, .submission_id = sub_id},
                  ignored, err)) {
            std::cerr << "warmup failed (" << spec.name << " M=" << rows
                      << "): " << err << "\n";
            return 1;
          }
        }
        std::vector<BlockStats> blocks(cfg.blocks);
        for (std::uint32_t b = 0; b < cfg.blocks; ++b) {
          const BlockRunParams bp{
              .token_count = rows,
              .count = cfg.submissions_per_block,
              .block_index = b,
              .order_in_block = 0,
          };
          if (!run_block(pv, seqs, bp, next_submission_id, blocks[b], err)) {
            std::cerr << "block failed (" << spec.name << " M=" << rows
                      << "): " << err << "\n";
            return 1;
          }
        }
        VariantSizeResult vsr;
        summarize_variant_size(rows, spec.name, std::move(blocks), vsr);
        cr.sizes.push_back(std::move(vsr));
      }
      case_results.push_back(std::move(cr));
    }

    std::vector<LinearComparisonResult> comp_results;
    comp_results.reserve(cfg.comparisons.size());
    for (const LinearComparisonSpec& cmp : cfg.comparisons) {
      const std::uint32_t max_rows =
          *std::max_element(cmp.row_counts.begin(), cmp.row_counts.end());
      PreparedVariant pv_a;
      PreparedVariant pv_b;
      if (!prepare_benchmark_variant(*store, *resolved_model, *live_dev,
                                     max_rows, cfg, cli.input_dir, cmp.a, pv_a,
                                     err) ||
          !prepare_benchmark_variant(*store, *resolved_model, *live_dev,
                                     max_rows, cfg, cli.input_dir, cmp.b, pv_b,
                                     err)) {
        std::cerr << err << "\n";
        return 1;
      }

      LinearComparisonResult lcr;
      lcr.name = cmp.name;
      lcr.a_name = cmp.a.name;
      lcr.b_name = cmp.b.name;
      lcr.a_workload = cmp.a.workload;
      lcr.b_workload = cmp.b.workload;
      lcr.a_variant = std::string(linear_variant_name(cmp.a.linear_variant));
      lcr.b_variant = std::string(linear_variant_name(cmp.b.linear_variant));
      lcr.a_x_file = pv_a.x_file_resolved;
      lcr.a_x_file_sha256 = pv_a.x_file_sha256;
      lcr.b_x_file = pv_b.x_file_resolved;
      lcr.b_x_file_sha256 = pv_b.x_file_sha256;
      lcr.a_scratch_bytes = pv_a.scratch_bytes;
      lcr.b_scratch_bytes = pv_b.scratch_bytes;

      for (const std::uint32_t rows : cmp.row_counts) {
        const auto seqs = make_sequences_for_variant(
            pv_a, SequenceGenSpec{.rows = rows, .count = 8U, .vocab = vocab},
            rng_state);
        for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
          SubmissionTiming ignored{};
          std::span<const std::uint32_t> sp =
              seqs.empty()
                  ? std::span<const std::uint32_t>{}
                  : std::span<const std::uint32_t>(seqs[w % seqs.size()]);
          const std::uint64_t id_a = next_submission_id++;
          const std::uint64_t id_b = next_submission_id++;
          if (!execute_timed_submission(
                  pv_a,
                  SubmissionRequest{
                      .tokens = sp, .row_count = rows, .submission_id = id_a},
                  ignored, err) ||
              !execute_timed_submission(
                  pv_b,
                  SubmissionRequest{
                      .tokens = sp, .row_count = rows, .submission_id = id_b},
                  ignored, err)) {
            std::cerr << "comparison warmup failed (" << cmp.name
                      << " M=" << rows << "): " << err << "\n";
            return 1;
          }
        }
        std::vector<BlockStats> blocks_a(cfg.blocks);
        std::vector<BlockStats> blocks_b(cfg.blocks);
        for (std::uint32_t b = 0; b < cfg.blocks; ++b) {
          const bool b_first =
              cfg.alternate_variant_order_by_block && ((b % 2U) == 1U);
          const BlockRunParams p0{.token_count = rows,
                                  .count = cfg.submissions_per_block,
                                  .block_index = b,
                                  .order_in_block = 0};
          const BlockRunParams p1{.token_count = rows,
                                  .count = cfg.submissions_per_block,
                                  .block_index = b,
                                  .order_in_block = 1};
          if (!b_first) {
            if (!run_block(pv_a, seqs, p0, next_submission_id, blocks_a[b],
                           err) ||
                !run_block(pv_b, seqs, p1, next_submission_id, blocks_b[b],
                           err)) {
              std::cerr << "comparison block failed: " << err << "\n";
              return 1;
            }
          } else {
            if (!run_block(pv_b, seqs, p0, next_submission_id, blocks_b[b],
                           err) ||
                !run_block(pv_a, seqs, p1, next_submission_id, blocks_a[b],
                           err)) {
              std::cerr << "comparison block failed: " << err << "\n";
              return 1;
            }
          }
        }
        SizeComparison sc;
        sc.token_count = rows;
        summarize_variant_size(rows, cmp.a.name, std::move(blocks_a), sc.a);
        summarize_variant_size(rows, cmp.b.name, std::move(blocks_b), sc.b);
        sc.a_p50_over_b_p50 =
            sc.b.p50_us > 0.0 ? (sc.a.p50_us / sc.b.p50_us) : 0.0;
        sc.a_gpu_p50_over_b_gpu_p50 =
            sc.b.gpu_p50_us > 0.0 ? (sc.a.gpu_p50_us / sc.b.gpu_p50_us) : 0.0;
        sc.block_p50_ranges_overlap =
            sc.a.block_p50_min_us <= sc.b.block_p50_max_us &&
            sc.b.block_p50_min_us <= sc.a.block_p50_max_us;
        sc.gpu_block_p50_ranges_overlap =
            sc.a.gpu_block_p50_min_us <= sc.b.gpu_block_p50_max_us &&
            sc.b.gpu_block_p50_min_us <= sc.a.gpu_block_p50_max_us;
        lcr.sizes.push_back(std::move(sc));
      }
      comp_results.push_back(std::move(lcr));
    }

    if (!write_linear_suite_json(cli.output_path, cli, cfg, *live_dev,
                                 *resolved_model, case_results, comp_results,
                                 err)) {
      std::cerr << err << "\n";
      return 1;
    }

    std::cout << "Metal 4 Linear Suite (" << cfg.name << ", " << live_dev->name
              << ", " << cfg.blocks << "x" << cfg.submissions_per_block
              << " submissions, " << cfg.warmup_submissions << " warmups):\n";
    std::cout << std::left << std::setw(24) << "Case" << std::right
              << std::setw(6) << "M" << std::setw(13) << "GPU p50(us)"
              << std::setw(13) << "GPU p95(us)" << std::setw(13)
              << "Wall p50(us)" << std::setw(13) << "Wall p95(us)"
              << "  Backing\n";
    for (const LinearCaseResult& cr : case_results) {
      for (const VariantSizeResult& sr : cr.sizes) {
        std::cout << std::left << std::setw(24) << cr.name << std::right
                  << std::setw(6) << sr.token_count << std::fixed
                  << std::setprecision(2) << std::setw(13) << sr.gpu_p50_us
                  << std::setw(13) << sr.gpu_p95_us << std::setw(13)
                  << sr.p50_us << std::setw(13) << sr.p95_us << "  "
                  << cr.backing_mode << "\n";
      }
    }
    if (!comp_results.empty()) {
      std::cout << "\nMatched Interleaved Comparisons:\n";
      std::cout << std::left << std::setw(28) << "Comparison" << std::right
                << std::setw(6) << "M" << std::setw(12) << "A GPU(us)"
                << std::setw(12) << "B GPU(us)" << std::setw(10) << "A/B GPU"
                << std::setw(12) << "A Wall(us)" << std::setw(12)
                << "B Wall(us)" << std::setw(10) << "A/B Wall\n";
      for (const LinearComparisonResult& cr : comp_results) {
        for (const SizeComparison& sc : cr.sizes) {
          std::cout << std::left << std::setw(28) << cr.name << std::right
                    << std::setw(6) << sc.token_count << std::fixed
                    << std::setprecision(2) << std::setw(12) << sc.a.gpu_p50_us
                    << std::setw(12) << sc.b.gpu_p50_us << std::setprecision(3)
                    << std::setw(10) << sc.a_gpu_p50_over_b_gpu_p50
                    << std::setprecision(2) << std::setw(12) << sc.a.p50_us
                    << std::setw(12) << sc.b.p50_us << std::setprecision(3)
                    << std::setw(10) << sc.a_p50_over_b_p50 << "\n";
        }
      }
    }
    std::cout << "Saved raw samples and metadata to "
              << cli.output_path.string() << "\n";
    return 0;
  }

  // Legacy pairwise embed_norm0 mode (preserving exact schema compatibility).
  const std::uint32_t max_batch_tokens =
      *std::max_element(cfg.token_counts.begin(), cfg.token_counts.end());

  LinearCaseSpec stand_spec;
  stand_spec.name = "standalone";
  stand_spec.workload = "embed-norm0";
  stand_spec.segment = BenchmarkSegment::kQwen3EmbeddingAndLayer0InputNorm;
  stand_spec.selection_mode = KernelSelectionMode::kStandalone;

  LinearCaseSpec fused_spec = stand_spec;
  fused_spec.name = "fused";
  fused_spec.selection_mode = KernelSelectionMode::kFused;

  PreparedVariant standalone;
  PreparedVariant fused;
  if (!prepare_benchmark_variant(*store, *resolved_model, *live_dev,
                                 max_batch_tokens, cfg, cli.input_dir,
                                 stand_spec, standalone, err) ||
      !prepare_benchmark_variant(*store, *resolved_model, *live_dev,
                                 max_batch_tokens, cfg, cli.input_dir,
                                 fused_spec, fused, err)) {
    std::cerr << err << "\n";
    return 1;
  }

  std::vector<std::vector<std::vector<std::uint32_t>>> all_sequences(
      cfg.token_counts.size());
  for (std::size_t si = 0; si < cfg.token_counts.size(); ++si) {
    all_sequences[si] = make_sequences_for_variant(
        standalone,
        SequenceGenSpec{.rows = cfg.token_counts[si],
                        .count = cfg.sequences_per_size,
                        .vocab = vocab},
        rng_state);
  }

  std::vector<SizeComparison> comparisons;
  comparisons.reserve(cfg.token_counts.size());
  for (std::size_t si = 0; si < cfg.token_counts.size(); ++si) {
    const std::uint32_t tc = cfg.token_counts[si];
    const auto& seqs = all_sequences[si];
    for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
      SubmissionTiming ignored{};
      const std::uint64_t id_s = next_submission_id++;
      const std::uint64_t id_f = next_submission_id++;
      if (!execute_timed_submission(
              standalone,
              SubmissionRequest{.tokens = seqs[w % seqs.size()],
                                .row_count = tc,
                                .submission_id = id_s},
              ignored, err) ||
          !execute_timed_submission(
              fused,
              SubmissionRequest{.tokens = seqs[w % seqs.size()],
                                .row_count = tc,
                                .submission_id = id_f},
              ignored, err)) {
        std::cerr << "warmup failed at token_count=" << tc << ": " << err
                  << "\n";
        return 1;
      }
    }

    std::vector<BlockStats> standalone_blocks(cfg.blocks);
    std::vector<BlockStats> fused_blocks(cfg.blocks);
    for (std::uint32_t b = 0; b < cfg.blocks; ++b) {
      const bool fused_first =
          cfg.alternate_variant_order_by_block && ((b % 2U) == 1U);
      const BlockRunParams first_params{.token_count = tc,
                                        .count = cfg.submissions_per_block,
                                        .block_index = b,
                                        .order_in_block = 0};
      const BlockRunParams second_params{.token_count = tc,
                                         .count = cfg.submissions_per_block,
                                         .block_index = b,
                                         .order_in_block = 1};
      if (!fused_first) {
        if (!run_block(standalone, seqs, first_params, next_submission_id,
                       standalone_blocks[b], err) ||
            !run_block(fused, seqs, second_params, next_submission_id,
                       fused_blocks[b], err)) {
          std::cerr << "benchmark block failed: " << err << "\n";
          return 1;
        }
      } else {
        if (!run_block(fused, seqs, first_params, next_submission_id,
                       fused_blocks[b], err) ||
            !run_block(standalone, seqs, second_params, next_submission_id,
                       standalone_blocks[b], err)) {
          std::cerr << "benchmark block failed: " << err << "\n";
          return 1;
        }
      }
    }

    SizeComparison comp;
    comp.token_count = tc;
    summarize_variant_size(tc, "standalone", std::move(standalone_blocks),
                           comp.a);
    summarize_variant_size(tc, "fused", std::move(fused_blocks), comp.b);
    comp.a_p50_over_b_p50 =
        comp.b.p50_us > 0.0 ? (comp.a.p50_us / comp.b.p50_us) : 0.0;
    comp.a_gpu_p50_over_b_gpu_p50 =
        comp.b.gpu_p50_us > 0.0 ? (comp.a.gpu_p50_us / comp.b.gpu_p50_us) : 0.0;
    comp.block_p50_ranges_overlap =
        comp.a.block_p50_min_us <= comp.b.block_p50_max_us &&
        comp.b.block_p50_min_us <= comp.a.block_p50_max_us;
    const double abs_diff = std::abs(comp.a.p50_us - comp.b.p50_us);
    const double max_block_spread =
        std::max(comp.a.block_p50_max_us - comp.a.block_p50_min_us,
                 comp.b.block_p50_max_us - comp.b.block_p50_min_us);
    comp.inconclusive =
        comp.block_p50_ranges_overlap || (abs_diff <= max_block_spread);
    comparisons.push_back(std::move(comp));
  }

  if (!write_embed_results_json(cli.output_path, cli, cfg, *live_dev,
                                *resolved_model, standalone, fused, comparisons,
                                err)) {
    std::cerr << err << "\n";
    return 1;
  }

  std::cout << "Host-observed & GPU Metal 4 segment latency (" << cfg.name
            << ", " << live_dev->name << ", " << cfg.blocks << "x"
            << cfg.submissions_per_block << " submissions, "
            << cfg.warmup_submissions << " warmups):\n";
  std::cout << std::left << std::setw(8) << "Tokens" << std::right
            << std::setw(13) << "Stand GPU" << std::setw(13) << "Fused GPU"
            << std::setw(13) << "Stand Wall" << std::setw(13) << "Fused Wall"
            << std::setw(10) << "S/F Wall" << std::setw(14) << "Inconclusive\n";
  for (const SizeComparison& c : comparisons) {
    std::cout << std::left << std::setw(8) << c.token_count << std::right
              << std::fixed << std::setprecision(2) << std::setw(13)
              << c.a.gpu_p50_us << std::setw(13) << c.b.gpu_p50_us
              << std::setw(13) << c.a.p50_us << std::setw(13) << c.b.p50_us
              << std::setprecision(3) << std::setw(10) << c.a_p50_over_b_p50
              << std::setw(14) << (c.inconclusive ? "yes" : "no") << "\n";
  }
  std::cout << "Saved raw samples and metadata to " << cli.output_path.string()
            << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run_main(argc, argv);
  } catch (const std::exception& ex) {
    std::cerr << "unhandled exception: " << ex.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "unhandled unknown exception\n";
    return 1;
  }
}
