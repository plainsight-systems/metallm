// Uninstrumented local Release benchmark for the Metal 4 Qwen3-0.6B BF16
// token embedding lookup through layer 0 input RMSNorm segment.
//
// Compares standalone (2-dispatch gather + RMSNorm) vs fused (1-dispatch)
// execution on identical deterministic token-ID sequences using the common
// planner, archive binding, queue, allocator, encoding, and asynchronous
// retirement path. Keeps both BF16 outputs on device (private backing, no
// capture or readback).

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
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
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
using metallm::metal::MetalExecutorOptions;
using metallm::metal::benchmark_internal::make_segment_benchmark_execution;

struct CliOptions {
  std::filesystem::path model_dir;
  std::filesystem::path store_dir;
  std::filesystem::path config_path;
  std::filesystem::path output_path;
  bool allow_debug_build = false;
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
};

// Synchronizes a single-in-flight submission completion. Owned by
// `PreparedVariant` and declared BEFORE `executor` so executor teardown always
// drains every in-flight callback before this latch or its outcome storage is
// destroyed (zero per-submission heap allocation, notify strictly under lock).
struct CompletionLatch {
  std::mutex mutex;
  std::condition_variable cv;
  std::uint64_t completed_id = 0;
  metallm::inference::BatchCompletionStatus status{};
  std::array<metallm::inference::BatchRowOutcome, 1> outcomes{};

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
  KernelSelectionMode mode = KernelSelectionMode::kStandalone;
  std::shared_ptr<const metallm::runtime::ExecutionImplementation> impl;
  std::unique_ptr<metallm::runtime::ReservationLedger> ledger;
  std::shared_ptr<const metallm::runtime::PreparedModel> prepared;
  // Precomputed authoritative scratch leases for slot 0 (output pair + staging
  // pair) held valid for the entire benchmark run.
  std::vector<metallm::inference::BatchScratchLease> leases;
  // Declared BEFORE `executor` so `~BatchExecutor()` drains every callback
  // before `latch` (and its `outcomes` buffer) can ever be destroyed.
  std::unique_ptr<CompletionLatch> latch;
  std::shared_ptr<const metallm::inference::BatchExecutor> executor;
  std::string backing_mode;
  std::uint64_t steady_bytes = 0;
  std::uint64_t metal_steady_bytes = 0;
};

struct BlockStats {
  std::uint32_t block_index = 0;
  std::uint32_t order_in_block = 0;  // 0 = first in block, 1 = second in block.
  double p50_us = 0.0;
  double p95_us = 0.0;
  double mean_us = 0.0;
  double total_elapsed_us = 0.0;
  double input_rows_per_sec = 0.0;
  std::vector<double> samples_us;
};

struct VariantSizeResult {
  std::uint32_t token_count = 0;
  std::string variant;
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
  std::vector<BlockStats> blocks;
};

struct SizeComparison {
  std::uint32_t token_count = 0;
  VariantSizeResult standalone;
  VariantSizeResult fused;
  double standalone_p50_over_fused_p50 = 0.0;
  bool block_p50_ranges_overlap = false;
  bool inconclusive = false;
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

// SplitMix64 deterministic PRNG so input token-ID sequences are reproducible
// across runs and independent of standard-library distribution implementations.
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
  const std::array<const char*, 4> forbidden_vars = {
      "DYLD_INSERT_LIBRARIES",
      "MTL_DEBUG_LAYER",
      "METAL_DEVICE_WRAPPER_TYPE",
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

  const JsonValue* tc_v = parsed->find("token_counts");
  if (tc_v == nullptr || !tc_v->is_array() || tc_v->items.empty()) {
    err = "workload config missing non-empty token_counts array";
    return false;
  }
  out.token_counts.clear();
  for (const JsonValue& item : tc_v->items) {
    const auto n = item.as_uint64();
    if (!n.has_value() || *n == 0 || *n > UINT32_MAX) {
      err = "token_counts entry must be a positive integer";
      return false;
    }
    out.token_counts.push_back(static_cast<std::uint32_t>(*n));
  }
  if (!req_u32("sequences_per_size", out.sequences_per_size) ||
      !req_u32("warmup_submissions", out.warmup_submissions) ||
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
  return true;
}

std::string describe_backing_mode(const metallm::runtime::LoadPlan& plan) {
  const bool mapped = !plan.mapped_source_weights().spans.empty();
  bool any_cpu_visible_output = false;
  for (const auto& arena : plan.scratch_layout().arenas) {
    if (!arena.metal_resident) continue;
    // Output buffers are private in benchmark mode; params/token IDs are
    // shared.
    for (const auto& pl : plan.scratch_layout().placements) {
      if (pl.arena_id == arena.arena_id &&
          (pl.name.find("residual") != std::string::npos ||
           pl.name.find("norm") != std::string::npos) &&
          pl.cpu_visible) {
        any_cpu_visible_output = true;
      }
    }
  }
  return std::string(mapped ? "zero_copy_mapped_weights" : "copied_weights") +
         (any_cpu_visible_output ? "+shared_outputs"
                                 : "+private_device_outputs");
}

std::vector<metallm::inference::BatchScratchLease> build_slot0_leases(
    const metallm::runtime::LoadPlan& plan) {
  std::vector<metallm::inference::BatchScratchLease> leases;
  for (const auto& p : plan.scratch_layout().placements) {
    if (p.target != metallm::runtime::ExecutionTarget::kMetal ||
        p.phase != metallm::runtime::ExecutionPhase::kPrefill ||
        p.slot_index != 0U) {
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

bool prepare_variant(const metallm::models::ModelStore& store,
                     const metallm::models::ResolvedModel& model,
                     const metallm::runtime::DeviceCapabilities& device,
                     std::uint32_t max_batch_tokens, const WorkloadConfig& cfg,
                     std::string name, KernelSelectionMode mode,
                     PreparedVariant& out, std::string& err) {
  MetalExecutionOptions exec_opts;
  exec_opts.selection_mode = mode;
  exec_opts.max_in_flight_submissions = cfg.max_in_flight;
  exec_opts.command_slots = cfg.command_slots;
  auto impl = make_segment_benchmark_execution(exec_opts);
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
    err = "configure_model failed for " + name + ": " +
          std::string(configured.error().detail.view());
    return false;
  }

  auto loaded = metallm::runtime::load_active_configuration(store, model,
                                                            device, registry);
  if (!loaded) {
    err = "load_active_configuration failed for " + name + ": " +
          std::string(loaded.error().detail.view());
    return false;
  }

  auto ledger = std::make_unique<metallm::runtime::ReservationLedger>(
      device.recommended_max_working_set, device.recommended_max_working_set);
  const metallm::runtime::Assessment assessment =
      metallm::runtime::assess(*loaded, model, device, registry, *ledger);
  if (assessment.status != metallm::runtime::Assessment::Status::kEligible ||
      !assessment.plan.has_value()) {
    err = "assess failed for " + name +
          (assessment.reasons.empty() ? ""
                                      : (": " + assessment.reasons[0].message));
    return false;
  }

  const metallm::runtime::LoadPlan& plan = *assessment.plan;
  auto reservation = ledger->reserve(plan);
  if (!reservation) {
    err = "reserve failed for " + name + ": " +
          std::string(reservation.error().detail.view());
    return false;
  }

  auto prepared = metallm::runtime::prepare(
      model, plan, std::move(*reservation), *impl, store, std::stop_token{});
  if (!prepared) {
    err = "prepare failed for " + name + ": " +
          std::string(prepared.error().detail.view());
    return false;
  }

  MetalExecutorOptions runtime_opts;
  runtime_opts.max_in_flight_submissions = cfg.max_in_flight;
  runtime_opts.slot_count = cfg.command_slots;
  auto executor =
      metallm::metal::create_metal_batch_executor(*prepared, runtime_opts);
  if (!executor) {
    err = "create_metal_batch_executor failed for " + name + ": " +
          std::string(executor.error().detail.view());
    return false;
  }

  out.name = std::move(name);
  out.mode = mode;
  out.impl = std::move(impl);
  out.ledger = std::move(ledger);
  out.prepared = std::move(*prepared);
  out.leases = build_slot0_leases(plan);
  out.latch = std::make_unique<CompletionLatch>();
  out.executor = std::move(*executor);
  out.backing_mode = describe_backing_mode(plan);
  out.steady_bytes = plan.estimate().steady_bytes();
  out.metal_steady_bytes = plan.estimate().metal_steady_bytes;
  return true;
}

bool execute_timed_submission(const PreparedVariant& variant,
                              std::span<const std::uint32_t> tokens,
                              std::uint64_t submission_id, double& elapsed_us,
                              std::string& err) {
  CompletionLatch& latch = *variant.latch;
  metallm::inference::BatchRow row{};
  row.turn_id = submission_id;
  row.slot_index = 0;
  row.phase = metallm::inference::BatchRowPhase::kPrefillChunk;
  row.input_tokens = tokens;
  row.start_position = 0;
  row.valid_tokens = static_cast<std::uint32_t>(tokens.size());
  row.padded_tokens = row.valid_tokens;
  row.is_final_chunk = true;

  const metallm::inference::BatchRow rows_arr[1] = {row};
  metallm::inference::BatchSubmission submission{};
  submission.submission_id = submission_id;
  submission.submission_slot = 0;
  submission.model = &variant.prepared->model();
  submission.prepared_model = variant.prepared.get();
  submission.target = metallm::runtime::ExecutionTarget::kMetal;
  submission.phase = metallm::runtime::ExecutionPhase::kPrefill;
  submission.total_valid_tokens = static_cast<std::uint32_t>(tokens.size());
  submission.total_padded_tokens = submission.total_valid_tokens;
  submission.rows = rows_arr;
  submission.scratch_leases = variant.leases;

  auto completion =
      metallm::inference::scheduler_internal::BatchCompletionFactory::make(
          &latch, &CompletionLatch::on_complete,
          metallm::inference::BatchSubmissionKey{.slot = 0,
                                                 .id = submission_id},
          latch.outcomes);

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
    const bool finished =
        latch.cv.wait_for(lock, std::chrono::seconds(10),
                          [&] { return latch.completed_id == submission_id; });
    if (!finished) {
      err = "timed out waiting for Metal 4 completion on submission " +
            std::to_string(submission_id) + " (" + variant.name + ")";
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
  elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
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
  out.samples_us.reserve(params.count);

  double total_us = 0.0;
  for (std::uint32_t i = 0; i < params.count; ++i) {
    const auto& seq = sequences[i % sequences.size()];
    double sample_us = 0.0;
    const std::uint64_t sub_id = next_submission_id++;
    if (!execute_timed_submission(variant, seq, sub_id, sample_us, err)) {
      return false;
    }
    out.samples_us.push_back(sample_us);
    total_us += sample_us;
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
  std::vector<double> block_p50s;
  double total_us = 0.0;
  std::uint64_t total_submissions = 0;
  for (const BlockStats& b : out.blocks) {
    all_samples.insert(all_samples.end(), b.samples_us.begin(),
                       b.samples_us.end());
    block_p50s.push_back(b.p50_us);
    total_us += b.total_elapsed_us;
    total_submissions += b.samples_us.size();
  }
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
}

void write_variant_summary_json(std::ostringstream& os,
                                const VariantSizeResult& v) {
  os << "{"
     << "\"p50_us\":" << std::fixed << std::setprecision(3) << v.p50_us << ","
     << "\"p95_us\":" << v.p95_us << ","
     << "\"min_us\":" << v.min_us << ","
     << "\"max_us\":" << v.max_us << ","
     << "\"total_elapsed_us\":" << v.total_elapsed_us << ","
     << "\"input_rows_per_sec\":" << std::setprecision(1)
     << v.input_rows_per_sec << ","
     << "\"block_p50_min_us\":" << std::setprecision(3) << v.block_p50_min_us
     << ","
     << "\"block_p50_max_us\":" << v.block_p50_max_us << ","
     << "\"block_p50_spread_pct\":" << std::setprecision(2)
     << v.block_p50_spread_pct << ","
     << "\"block_p50_cv_pct\":" << v.block_p50_cv_pct << ","
     << "\"block_p50s_us\":[";
  for (std::size_t i = 0; i < v.blocks.size(); ++i) {
    if (i > 0) os << ",";
    os << std::setprecision(3) << v.blocks[i].p50_us;
  }
  os << "]}";
}

bool write_results_json(const std::filesystem::path& output_path,
                        const CliOptions& cli, const WorkloadConfig& cfg,
                        const metallm::runtime::DeviceCapabilities& device,
                        const metallm::models::ResolvedModel& model,
                        const PreparedVariant& standalone,
                        const PreparedVariant& fused,
                        const std::vector<SizeComparison>& results,
                        std::string& err) {
  std::error_code ec;
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path(), ec);
    if (ec) {
      err = "failed to create output directory: " + ec.message();
      return false;
    }
  }

  struct utsname uts{};
  const bool have_uts = (::uname(&uts) == 0);
  const std::string chip_brand =
      query_sysctl_string("machdep.cpu.brand_string");
  const std::uint64_t mem_bytes = query_sysctl_u64("hw.memsize");
  float rms_norm_eps = 0.0F;
  if (!model.layers.empty()) {
    if (const auto* res = std::get_if<metallm::models::StandardResidualSpec>(
            &model.layers[0].residual)) {
      rms_norm_eps = static_cast<float>(res->pre_mixer_norm.epsilon);
    }
  }

  std::ostringstream os;
  os << "{\n";
  os << "  \"schema_version\": 1,\n";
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
  os << "    \"metric\": \"host_observed_segment_latency_us\",\n";
  os << "    \"scope\": \"Host monotonic steady_clock around single-in-flight "
        "Metal 4 submission through GPU completion callback (includes "
        "encoding, queueing, GPU execution, and completion callback wakeup; "
        "excludes setup, model IO, shader compilation, preparation, input "
        "generation, and reporting; not GPU-only time, generated tokens/sec, "
        "or full-model prefill).\",\n";
  os << "    \"synchronization\": \"single_in_flight_completion_cv\"\n";
  os << "  },\n";

  os << "  \"summary\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const SizeComparison& c = results[i];
    os << "    {\n";
    os << "      \"token_count\": " << c.token_count << ",\n";
    os << "      \"standalone\": ";
    write_variant_summary_json(os, c.standalone);
    os << ",\n";
    os << "      \"fused\": ";
    write_variant_summary_json(os, c.fused);
    os << ",\n";
    os << "      \"standalone_p50_over_fused_p50\": " << std::fixed
       << std::setprecision(4) << c.standalone_p50_over_fused_p50 << ",\n";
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
        os << "]}" << (bi + 1 < v.blocks.size() ? "," : "") << "\n";
      }
      os << "      ]" << (trailing_comma ? "," : "") << "\n";
    };
    write_blocks(c.standalone, true);
    write_blocks(c.fused, false);
    os << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  os << "  }\n";
  os << "}\n";

  // Write atomically via a process-unique temp file + rename so a failed or
  // interrupted run never publishes a partial or stale output file.
  const std::filesystem::path tmp_path =
      output_path.string() + ".tmp." +
      std::to_string(static_cast<std::uint64_t>(::getpid()));
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      err = "failed to write benchmark results: " + tmp_path.string();
      return false;
    }
    const std::string body = os.str();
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

  // Resolve and acquire the exact requested `--model-dir` ONCE into a single
  // disposable store so both variants ALWAYS share the same immutable artifact
  // identity (even when the store already holds other artifacts).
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
    std::cerr << "failed to inspect acquired model: "
              << (desc ? "missing inspection payload"
                       : std::string(desc.error().detail.view()))
              << "\n";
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

  const std::uint32_t max_batch_tokens =
      *std::max_element(cfg.token_counts.begin(), cfg.token_counts.end());

  PreparedVariant standalone;
  if (!prepare_variant(*store, *resolved_model, *live_dev, max_batch_tokens,
                       cfg, "standalone", KernelSelectionMode::kStandalone,
                       standalone, err)) {
    std::cerr << err << "\n";
    return 1;
  }
  PreparedVariant fused;
  if (!prepare_variant(*store, *resolved_model, *live_dev, max_batch_tokens,
                       cfg, "fused", KernelSelectionMode::kFused, fused, err)) {
    std::cerr << err << "\n";
    return 1;
  }

  // Precompute all deterministic valid token-ID sequences BEFORE any timing.
  const std::uint64_t vocab = resolved_model->vocabulary_size;
  std::uint64_t rng_state = cfg.seed;
  std::vector<std::vector<std::vector<std::uint32_t>>> all_sequences(
      cfg.token_counts.size());
  for (std::size_t si = 0; si < cfg.token_counts.size(); ++si) {
    const std::uint32_t tc = cfg.token_counts[si];
    all_sequences[si].resize(cfg.sequences_per_size);
    for (std::uint32_t q = 0; q < cfg.sequences_per_size; ++q) {
      auto& seq = all_sequences[si][q];
      seq.resize(tc);
      for (std::uint32_t t = 0; t < tc; ++t) {
        seq[t] = static_cast<std::uint32_t>(splitmix64_next(rng_state) % vocab);
      }
    }
  }

  std::uint64_t next_submission_id = 1;
  std::vector<SizeComparison> comparisons;
  comparisons.reserve(cfg.token_counts.size());

  for (std::size_t si = 0; si < cfg.token_counts.size(); ++si) {
    const std::uint32_t tc = cfg.token_counts[si];
    const auto& seqs = all_sequences[si];

    // Warmup both variants outside timed blocks.
    for (std::uint32_t w = 0; w < cfg.warmup_submissions; ++w) {
      double ignored = 0.0;
      const std::uint64_t stand_id = next_submission_id++;
      if (!execute_timed_submission(standalone, seqs[w % seqs.size()], stand_id,
                                    ignored, err)) {
        std::cerr << "warmup (standalone) failed at token_count=" << tc << ": "
                  << err << "\n";
        return 1;
      }
      const std::uint64_t fused_id = next_submission_id++;
      if (!execute_timed_submission(fused, seqs[w % seqs.size()], fused_id,
                                    ignored, err)) {
        std::cerr << "warmup (fused) failed at token_count=" << tc << ": "
                  << err << "\n";
        return 1;
      }
    }

    std::vector<BlockStats> standalone_blocks(cfg.blocks);
    std::vector<BlockStats> fused_blocks(cfg.blocks);
    for (std::uint32_t b = 0; b < cfg.blocks; ++b) {
      const bool fused_first =
          cfg.alternate_variant_order_by_block && ((b % 2U) == 1U);
      const BlockRunParams first_params{
          .token_count = tc,
          .count = cfg.submissions_per_block,
          .block_index = b,
          .order_in_block = 0,
      };
      const BlockRunParams second_params{
          .token_count = tc,
          .count = cfg.submissions_per_block,
          .block_index = b,
          .order_in_block = 1,
      };
      if (!fused_first) {
        if (!run_block(standalone, seqs, first_params, next_submission_id,
                       standalone_blocks[b], err) ||
            !run_block(fused, seqs, second_params, next_submission_id,
                       fused_blocks[b], err)) {
          std::cerr << "benchmark block " << b
                    << " failed at token_count=" << tc << ": " << err << "\n";
          return 1;
        }
      } else {
        if (!run_block(fused, seqs, first_params, next_submission_id,
                       fused_blocks[b], err) ||
            !run_block(standalone, seqs, second_params, next_submission_id,
                       standalone_blocks[b], err)) {
          std::cerr << "benchmark block " << b
                    << " failed at token_count=" << tc << ": " << err << "\n";
          return 1;
        }
      }
    }

    SizeComparison comp;
    comp.token_count = tc;
    summarize_variant_size(tc, "standalone", std::move(standalone_blocks),
                           comp.standalone);
    summarize_variant_size(tc, "fused", std::move(fused_blocks), comp.fused);
    comp.standalone_p50_over_fused_p50 =
        comp.fused.p50_us > 0.0 ? (comp.standalone.p50_us / comp.fused.p50_us)
                                : 0.0;
    comp.block_p50_ranges_overlap =
        comp.standalone.block_p50_min_us <= comp.fused.block_p50_max_us &&
        comp.fused.block_p50_min_us <= comp.standalone.block_p50_max_us;
    const double abs_diff =
        std::abs(comp.standalone.p50_us - comp.fused.p50_us);
    const double max_block_spread = std::max(
        comp.standalone.block_p50_max_us - comp.standalone.block_p50_min_us,
        comp.fused.block_p50_max_us - comp.fused.block_p50_min_us);
    comp.inconclusive =
        comp.block_p50_ranges_overlap || (abs_diff <= max_block_spread);
    comparisons.push_back(std::move(comp));
  }

  if (!write_results_json(cli.output_path, cli, cfg, *live_dev, *resolved_model,
                          standalone, fused, comparisons, err)) {
    std::cerr << err << "\n";
    return 1;
  }

  std::cout << "Host-observed Metal 4 segment latency (" << cfg.name << ", "
            << live_dev->name << ", " << cfg.blocks << "x"
            << cfg.submissions_per_block << " submissions, "
            << cfg.warmup_submissions << " warmups):\n";
  std::cout << std::left << std::setw(8) << "Tokens" << std::right
            << std::setw(14) << "Stand p50(us)" << std::setw(14)
            << "Stand p95(us)" << std::setw(14) << "Stand rows/s"
            << std::setw(14) << "Fused p50(us)" << std::setw(14)
            << "Fused p95(us)" << std::setw(14) << "Fused rows/s"
            << std::setw(12) << "S/F p50" << std::setw(14) << "Inconclusive"
            << "\n";
  for (const SizeComparison& c : comparisons) {
    std::cout << std::left << std::setw(8) << c.token_count << std::right
              << std::fixed << std::setprecision(2) << std::setw(14)
              << c.standalone.p50_us << std::setw(14) << c.standalone.p95_us
              << std::setprecision(0) << std::setw(14)
              << c.standalone.input_rows_per_sec << std::setprecision(2)
              << std::setw(14) << c.fused.p50_us << std::setw(14)
              << c.fused.p95_us << std::setprecision(0) << std::setw(14)
              << c.fused.input_rows_per_sec << std::setprecision(3)
              << std::setw(12) << c.standalone_p50_over_fused_p50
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
