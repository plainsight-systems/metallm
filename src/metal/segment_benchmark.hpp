#ifndef METALLM_SRC_METAL_SEGMENT_BENCHMARK_HPP_
#define METALLM_SRC_METAL_SEGMENT_BENCHMARK_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "metallm/core/error.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/preparation.hpp"

namespace metallm::metal::benchmark_internal {

// Explicitly scoped local benchmark workloads on uninstrumented Release builds.
// Isolated from production model admission (`ExecutionRegistry::production()`
// stays empty and `make_metal_execution()` rejects incomplete models).
// Produces private on-device outputs with zero readback, capture, logging,
// counter heaps, or validation overhead, and propagates real GPU completion.
enum class BenchmarkSegment : std::uint8_t {
  kQwen3EmbeddingAndLayer0InputNorm = 0,
  kQwen3EmbeddingToLayer0Qkv = 1,
  kQwen3Layer0Qkv = 2,
  kQwen3Layer0AttentionOutput = 3,
  kQwen3Layer0GateUp = 4,
  kQwen3Layer0GateUpSeparateSwiGlu = 5,
  kQwen3Layer0GateUpFusedSwiGlu = 6,
  kQwen3Layer0FusedSwiGluToDown = 7,
  kQwen3Layer0Down = 8,
  kQwen3TiedVocabulary = 9,
  kLayerAttention = 10,
  kEmbeddingToLayerAttention = 11,
  kDecoderStack = 12,
};

// Optional kernel family override for comparing vector vs TensorOps around
// measured crossovers in local benchmarks (default `kPolicy` uses the
// configuration-time selection policy).
enum class BenchmarkLinearVariant : std::uint8_t {
  kPolicy = 0,
  kForceVector = 1,
  kForceTensorOps = 2,
};

struct BenchmarkExecutionOptions {
  MetalExecutionOptions base{};
  BenchmarkSegment segment =
      BenchmarkSegment::kQwen3EmbeddingAndLayer0InputNorm;
  BenchmarkLinearVariant linear_variant = BenchmarkLinearVariant::kPolicy;
  std::uint32_t external_input_rows = 0;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  // Optional benchmark-only override for GQA queries-per-SIMD-group in decode
  // (`0` lets configuration choose the planned default/tuned grouping).
  std::uint32_t attention_queries_per_simd = 0;
  // Optional benchmark-only override to force prefill tiled vs general kernel
  // (`0` = default policy, `1` = force general, `2` = force tiled).
  std::uint32_t attention_prefill_variant = 0;
  // Optional benchmark-only override for split-KV minimum visible history
  // threshold (`0` = use planned threshold / mode default).
  std::uint32_t split_kv_min_context = 0;
};

struct BenchmarkExecutorOptions {
  std::uint32_t max_in_flight_submissions = 0;
  std::uint32_t slot_count = 0;
  // Initial BF16 activations copied once into the plan's budgeted
  // `external_input_x` buffer during executor creation (outside timed loops).
  std::span<const std::byte> external_input_bf16;
  // Optional destination written with `(GPUEndTime - GPUStartTime) * 1e6` from
  // `MTL4::CommitFeedback` on each completed commit so benchmarks report
  // clean GPU interval separately from host submission-through-completion time.
  // Production `create_metal_batch_executor()` never instantiates this path.
  std::atomic<double>* last_gpu_us = nullptr;
};

std::shared_ptr<const runtime::ExecutionImplementation>
make_segment_benchmark_execution(MetalExecutionOptions options = {});

std::shared_ptr<const runtime::ExecutionImplementation>
make_segment_benchmark_execution(BenchmarkExecutionOptions options);

Result<std::shared_ptr<const inference::BatchExecutor>>
create_segment_benchmark_executor(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options = {});

// Creates an `AttentionSegmentRunner` backed by the benchmark executor (with
// GPU timing feedback) using real planned prefill/decode schedules and scratch
// leases.
Result<std::shared_ptr<AttentionSegmentRunner>> create_segment_benchmark_runner(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options = {});

// Creates a `DecoderStackRunner` backed by the benchmark executor (with GPU
// timing feedback) using real planned prefill/decode schedules and scratch
// leases.
Result<std::shared_ptr<DecoderStackRunner>> create_decoder_benchmark_runner(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options = {});

// Creates a `MetalPredictionRunner` backed by the benchmark executor (with GPU
// timing feedback) for uninstrumented Release timing of the production full-
// model output head and GPU sampling path.
Result<std::shared_ptr<MetalPredictionRunner>>
create_prediction_benchmark_runner(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options = {});

// Stages one BF16 final hidden row (`hidden_size * 2` bytes) into a planned
// CPU-visible Metal `kHandoff` lease outside timed loops.
Result<void> write_benchmark_handoff_row(
    const runtime::PreparedModel& prepared_model,
    const inference::BatchScratchLease& lease,
    std::span<const std::byte> row_bf16) noexcept;

}  // namespace metallm::metal::benchmark_internal

#endif  // METALLM_SRC_METAL_SEGMENT_BENCHMARK_HPP_
