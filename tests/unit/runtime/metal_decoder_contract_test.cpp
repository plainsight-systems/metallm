#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <string>

#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/planner.hpp"
#include "support/attention_fixture.hpp"

namespace metallm::metal {
namespace {

using runtime::Assessment;
using runtime::DeviceCapabilities;
using runtime::ExecutionRegistry;
using runtime::ReservationLedger;
using runtime::WorkloadSettings;
using testing::build_synthetic_attention_fixture;
using testing::synthetic_m3_max_device;
using testing::SyntheticAttentionModelSpec;

constexpr std::uint64_t kMiB = 1ULL << 20U;
constexpr std::uint64_t kGiB = 1ULL << 30U;

struct SettingsSpec {
  std::uint32_t workers = 2;
  std::uint32_t batch_tokens = 64;
  std::uint64_t context_tokens = 512;
  std::uint64_t cache_budget_bytes = 2ULL * kGiB;
};

WorkloadSettings make_settings(const SettingsSpec& spec = {}) {
  WorkloadSettings s{};
  s.worker_limit = spec.workers;
  s.max_batch_tokens = spec.batch_tokens;
  s.max_context_tokens = spec.context_tokens;
  s.cache_budget_bytes = spec.cache_budget_bytes;
  return s;
}

TEST(MetalDecoderContractTest,
     AssessesMultiLayerFamilyAgnosticStacksUnderBoundedWorkingSetBudget) {
  const DeviceCapabilities dev = synthetic_m3_max_device();

  struct DepthCase {
    std::uint32_t requested_layers = 0;
    DecoderResidualMode res_mode = DecoderResidualMode::kStandalone;
    std::uint32_t layers_per_cb = 0;
    std::uint32_t max_in_flight = 1;
  };
  auto build_fixture = [](std::uint32_t total_layers) {
    SyntheticAttentionModelSpec spec{};
    spec.family = "custom-dense-decoder";
    spec.layers = total_layers;
    spec.hidden = 128;
    spec.query_heads = 4;
    spec.kv_heads = 2;
    spec.head_dim = 32;
    spec.ffn = 256;
    return build_synthetic_attention_fixture(spec);
  };
  auto assess_depth = [&](const testing::SyntheticAttentionFixture& fx,
                          const DepthCase& dc, const DeviceCapabilities& d,
                          const ReservationLedger& ledger) {
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kDecoderStack;
    opts.decoder_layer_count = dc.requested_layers;
    opts.decoder_residual_mode = dc.res_mode;
    opts.decoder_layers_per_command_buffer = dc.layers_per_cb;
    opts.max_in_flight_submissions = dc.max_in_flight;
    opts.share_decoder_output_buffer = false;

    ExecutionRegistry reg;
    reg.add(make_metal_execution(opts));
    return runtime::assess(
        fx.model, d, reg,
        make_settings(
            {.workers = 2, .batch_tokens = 64, .context_tokens = 512}),
        ledger);
  };

  const auto fx8 = build_fixture(8);
  const ReservationLedger generous_ledger(8 * kGiB, 8 * kGiB);

  const Assessment a1 =
      assess_depth(fx8,
                   {.requested_layers = 1,
                    .res_mode = DecoderResidualMode::kStandalone,
                    .layers_per_cb = 0,
                    .max_in_flight = 1},
                   dev, generous_ledger);
  ASSERT_EQ(a1.status, Assessment::Status::kEligible)
      << (a1.reasons.empty() ? "" : a1.reasons.front().message);
  if (!a1.plan.has_value()) {
    GTEST_FAIL() << "missing plan for a1";
  }

  const Assessment a2 =
      assess_depth(fx8,
                   {.requested_layers = 2,
                    .res_mode = DecoderResidualMode::kFusedResidualRmsNorm,
                    .layers_per_cb = 1,
                    .max_in_flight = 1},
                   dev, generous_ledger);
  ASSERT_EQ(a2.status, Assessment::Status::kEligible)
      << (a2.reasons.empty() ? "" : a2.reasons.front().message);
  if (!a2.plan.has_value()) {
    GTEST_FAIL() << "missing plan for a2";
  }

  const Assessment a8_standalone =
      assess_depth(fx8,
                   {.requested_layers = 0,
                    .res_mode = DecoderResidualMode::kStandalone,
                    .layers_per_cb = 4,
                    .max_in_flight = 1},
                   dev, generous_ledger);
  ASSERT_EQ(a8_standalone.status, Assessment::Status::kEligible)
      << (a8_standalone.reasons.empty()
              ? ""
              : a8_standalone.reasons.front().message);
  if (!a8_standalone.plan.has_value()) {
    GTEST_FAIL() << "missing plan for a8_standalone";
  }

  const Assessment a8_proj =
      assess_depth(fx8,
                   {.requested_layers = 0,
                    .res_mode = DecoderResidualMode::kFusedProjectionResidual,
                    .layers_per_cb = 2,
                    .max_in_flight = 2},
                   dev, generous_ledger);
  ASSERT_EQ(a8_proj.status, Assessment::Status::kEligible)
      << (a8_proj.reasons.empty() ? "" : a8_proj.reasons.front().message);
  if (!a8_proj.plan.has_value()) {
    GTEST_FAIL() << "missing plan for a8_proj";
  }

  // The published peak is sufficient for admission. A smaller budget must
  // refuse.
  const std::uint64_t bounded_ws = a8_standalone.plan->estimate().metal_peak();
  ASSERT_GT(bounded_ws, 0ULL);
  {
    DeviceCapabilities bounded_dev = dev;
    bounded_dev.recommended_max_working_set = bounded_ws;
    ReservationLedger tight_ledger(8 * kGiB, bounded_ws);
    const Assessment fits =
        assess_depth(fx8,
                     {.requested_layers = 0,
                      .res_mode = DecoderResidualMode::kStandalone,
                      .layers_per_cb = 4,
                      .max_in_flight = 1},
                     bounded_dev, tight_ledger);
    EXPECT_EQ(fits.status, Assessment::Status::kEligible)
        << (fits.reasons.empty() ? "" : fits.reasons.front().message);

    DeviceCapabilities too_tight_dev = dev;
    too_tight_dev.recommended_max_working_set = bounded_ws - 1ULL;
    ReservationLedger too_tight_ledger(8 * kGiB, bounded_ws - 1ULL);
    const Assessment refused =
        assess_depth(fx8,
                     {.requested_layers = 0,
                      .res_mode = DecoderResidualMode::kStandalone,
                      .layers_per_cb = 4,
                      .max_in_flight = 1},
                     too_tight_dev, too_tight_ledger);
    EXPECT_EQ(refused.status, Assessment::Status::kIneligible);
    EXPECT_FALSE(refused.plan.has_value());
  }

  // Two overlapping submissions also fit the advertised budget.
  {
    const std::uint64_t ws_2 = a8_proj.plan->estimate().metal_peak();
    DeviceCapabilities dev_2 = dev;
    dev_2.recommended_max_working_set = ws_2;
    ReservationLedger ledger_2(8 * kGiB, ws_2);
    const Assessment ok_2 =
        assess_depth(fx8,
                     {.requested_layers = 0,
                      .res_mode = DecoderResidualMode::kFusedProjectionResidual,
                      .layers_per_cb = 2,
                      .max_in_flight = 2},
                     dev_2, ledger_2);
    EXPECT_EQ(ok_2.status, Assessment::Status::kEligible)
        << (ok_2.reasons.empty() ? "" : ok_2.reasons.front().message);
  }

  // Untuned non-power-of-two / odd geometry works cleanly on the general path.
  {
    SyntheticAttentionModelSpec odd{};
    odd.family = "custom-odd-decoder";
    odd.layers = 2;
    odd.hidden = 130;
    odd.query_heads = 6;
    odd.kv_heads = 2;
    odd.head_dim = 20;
    odd.rope_dim = 16;
    odd.ffn = 257;
    odd.sliding_window = 64;
    auto fx = build_synthetic_attention_fixture(odd);
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kDecoderStack;
    opts.decoder_residual_mode = DecoderResidualMode::kDefault;
    opts.kv_cache_encoding = Encoding::kF16;
    opts.kv_cache_access = runtime::CacheStorageAccess::kSharedCpuGpu;
    ExecutionRegistry reg;
    reg.add(make_metal_execution(opts));
    const Assessment a = runtime::assess(
        fx.model, dev, reg,
        make_settings(
            {.workers = 2, .batch_tokens = 32, .context_tokens = 256}),
        generous_ledger);
    EXPECT_EQ(a.status, Assessment::Status::kEligible)
        << (a.reasons.empty() ? "" : a.reasons.front().message);
  }
}

TEST(MetalDecoderContractTest, AccountsForTheAdmittedWorkerBudget) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-cow-admission";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 264;
  spec.context = 256;
  auto fx = build_synthetic_attention_fixture(spec);

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kDecoderStack;
  opts.decoder_layer_count = 2;
  opts.decoder_residual_mode = DecoderResidualMode::kFusedProjectionResidual;
  opts.max_in_flight_submissions = 2;

  ExecutionRegistry reg;
  reg.add(make_metal_execution(opts));
  ReservationLedger ledger(8 * kGiB, 8 * kGiB);

  const Assessment small_a = runtime::assess(
      fx.model, dev, reg,
      make_settings({.workers = 2, .batch_tokens = 65, .context_tokens = 256}),
      ledger);
  ASSERT_EQ(small_a.status, Assessment::Status::kEligible)
      << (small_a.reasons.empty() ? "" : small_a.reasons.front().message);
  if (!small_a.plan.has_value()) {
    GTEST_FAIL() << "missing plan for small_a";
  }

  const Assessment wide_a = runtime::assess(
      fx.model, dev, reg,
      make_settings({.workers = 65, .batch_tokens = 65, .context_tokens = 256}),
      ledger);
  ASSERT_EQ(wide_a.status, Assessment::Status::kEligible)
      << (wide_a.reasons.empty() ? "" : wide_a.reasons.front().message);
  if (!wide_a.plan.has_value()) {
    GTEST_FAIL() << "missing plan for wide_a";
  }

  // Compare admission for the two workloads through their public memory
  // estimates.
  EXPECT_GT(wide_a.plan->estimate().metal_peak(),
            small_a.plan->estimate().metal_peak());
  {
    const std::uint64_t tight_ws = wide_a.plan->estimate().metal_peak() - 1ULL;
    DeviceCapabilities tight_dev = dev;
    tight_dev.recommended_max_working_set = tight_ws;
    ReservationLedger tight_ledger(8 * kGiB, tight_ws);
    const Assessment tight_a = runtime::assess(
        fx.model, tight_dev, reg,
        make_settings(
            {.workers = 65, .batch_tokens = 65, .context_tokens = 256}),
        tight_ledger);
    EXPECT_EQ(tight_a.status, Assessment::Status::kIneligible);
    EXPECT_FALSE(tight_a.plan.has_value());
  }
}

TEST(MetalDecoderContractTest,
     RefusesUnsupportedTopologiesNormsFfnAndKeepsFullModelHonest) {
  const DeviceCapabilities dev = synthetic_m3_max_device();

  auto expect_rejected = [&](const SyntheticAttentionModelSpec& spec,
                             const MetalExecutionOptions& opts,
                             ErrorCode expected_code, const char* label) {
    auto fx = build_synthetic_attention_fixture(spec);
    ExecutionRegistry reg;
    reg.add(make_metal_execution(opts));
    ReservationLedger ledger(8 * kGiB, 8 * kGiB);
    const Assessment a = runtime::assess(
        fx.model, dev, reg,
        make_settings(
            {.workers = 1, .batch_tokens = 32, .context_tokens = 256}),
        ledger);
    EXPECT_EQ(a.status, Assessment::Status::kIneligible) << label;
    EXPECT_FALSE(a.plan.has_value()) << label;
    ASSERT_FALSE(a.reasons.empty()) << label;
    EXPECT_EQ(a.reasons.front().code, expected_code)
        << label << ": " << a.reasons.front().message;
  };

  MetalExecutionOptions dec_opts{};
  dec_opts.execution_scope = ExecutionScope::kDecoderStack;

  auto small_spec = []() {
    SyntheticAttentionModelSpec s{};
    s.layers = 1;
    s.hidden = 32;
    s.query_heads = 2;
    s.kv_heads = 1;
    s.head_dim = 16;
    s.rope_dim = 16;
    s.ffn = 64;
    s.vocab = 32;
    return s;
  };

  // Honest full-model refusal.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kFullModel;
    expect_rejected(spec, opts, ErrorCode::kUnsupported, "kFullModel");
  }
  // Out-of-range decoder_layer_count.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.layers = 2;
    MetalExecutionOptions opts = dec_opts;
    opts.decoder_layer_count = 3;
    expect_rejected(spec, opts, ErrorCode::kInvalidArgument,
                    "decoder_layer_count > layers");
  }
  // Gemma embedding scale != 1.0.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.embedding_scale = 32.0;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "embedding_scale != 1.0");
  }
  // Gemma post-attention norm.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.post_mixer_norm = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "post_mixer_norm");
  }
  // Gemma post-FFN norm.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.post_feed_forward_norm = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "post_feed_forward_norm");
  }
  // Gemma per-layer scalar.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.has_layer_scalar = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "has_layer_scalar");
  }
  // Gemma unit-offset (1 + w) RMSNorm on input or FFN norm.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.input_norm_kind = models::NormSpec::Kind::kRmsNormUnitOffset;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "unit-offset input norm");
  }
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.ffn_norm_kind = models::NormSpec::Kind::kRmsNormUnitOffset;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "unit-offset ffn norm");
  }
  // Gemma GELU / non-gated FFN.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.ffn_activation = models::ActivationKind::kGeluPytorchTanh;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "GELU FFN");
  }
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.ffn_gated = false;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "ungated FFN");
  }
  // Qwen4 multi-stream hyper-connections.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.hyper_connection_residual = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "hyper_connection_residual");
  }
  // Qwen4 / Gemma per-layer auxiliary embedding (PLE).
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.auxiliary_embedding = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "auxiliary_embedding PLE");
  }
  // Qwen4 Gated DeltaNet linear attention.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.gated_deltanet = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "gated_deltanet");
  }
  // Qwen4 MoE FFN.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.moe_ffn = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "moe_ffn");
  }
  // Sparse indexer, output gate, quantized, and F32 weights.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.sparse_indexer = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "sparse_indexer");
  }
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.output_gate = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "output_gate");
  }
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.quantized_q_weight = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported,
                    "quantized_q_weight");
  }
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.f32_weights = true;
    expect_rejected(spec, dec_opts, ErrorCode::kUnsupported, "f32_weights");
  }
  // Fused residual+RMSNorm refuses hidden_size > 4096.
  {
    SyntheticAttentionModelSpec spec = small_spec();
    spec.layers = 1;
    spec.hidden = 4160;
    spec.query_heads = 2;
    spec.kv_heads = 1;
    spec.head_dim = 16;
    spec.rope_dim = 16;
    spec.ffn = 32;
    spec.vocab = 16;
    MetalExecutionOptions opts = dec_opts;
    opts.decoder_residual_mode = DecoderResidualMode::kFusedResidualRmsNorm;
    expect_rejected(spec, opts, ErrorCode::kUnsupported,
                    "fused residual+rmsnorm hidden>4096");
  }
}

TEST(MetalDecoderContractTest, CompatibilityKeyInvalidatesOnDecoderConfig) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  auto key_for = [&](MetalExecutionOptions opts) {
    opts.execution_scope = ExecutionScope::kDecoderStack;
    return make_metal_execution(opts)->backend_compatibility_key(dev);
  };

  std::set<std::string> keys;
  auto expect_distinct = [&](const MetalExecutionOptions& opts) {
    EXPECT_TRUE(keys.insert(key_for(opts)).second);
  };
  MetalExecutionOptions base{};
  expect_distinct(base);

  {
    MetalExecutionOptions o = base;
    o.decoder_layer_count = 1;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.decoder_layer_count = 2;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.decoder_residual_mode = DecoderResidualMode::kFusedResidualRmsNorm;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.decoder_residual_mode = DecoderResidualMode::kFusedProjectionResidual;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.decoder_layers_per_command_buffer = 4;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.share_decoder_output_buffer = true;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.kv_cache_encoding = Encoding::kF16;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.selection_mode = KernelSelectionMode::kStandalone;
    expect_distinct(o);
  }
  {
    MetalExecutionOptions o = base;
    o.attention_decode_mode = AttentionDecodeMode::kSplitKv;
    expect_distinct(o);
  }
}

TEST(MetalDecoderContractTest, SplitKvRespectsWorkingSetBudget) {
  // Measured M3 Max Qwen3 geometry with large context triggers automatic
  // split-KV under kDefault, but must fall back cleanly to single-pass when a
  // working-set budget derived from single-pass requirements excludes split
  // buffers, whereas explicit kSplitKv must refuse.
  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-dense-decoder";
  spec.layers = 2;
  spec.hidden = 1024;
  spec.query_heads = 16;
  spec.kv_heads = 8;
  spec.head_dim = 128;
  spec.rope_dim = 128;
  spec.ffn = 3072;
  spec.vocab = 128;
  spec.context = 4096;
  auto fx = build_synthetic_attention_fixture(spec);

  const WorkloadSettings ws = make_settings({
      .workers = 4,
      .batch_tokens = 64,
      .context_tokens = 2048,
      .cache_budget_bytes = 32ULL * kMiB,
  });

  auto assess_mode = [&](AttentionDecodeMode mode, const DeviceCapabilities& d,
                         const ReservationLedger& ledger) {
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kDecoderStack;
    opts.attention_decode_mode = mode;
    opts.split_kv_partitions = 8;
    opts.max_in_flight_submissions = 2;
    ExecutionRegistry reg;
    reg.add(make_metal_execution(opts));
    return runtime::assess(fx.model, d, reg, ws, ledger);
  };

  // Measure single-pass and forced-split footprints on an unconstrained device.
  DeviceCapabilities base_dev = synthetic_m3_max_device();
  base_dev.unified_memory_bytes = 512ULL * kMiB;
  base_dev.recommended_max_working_set = 512ULL * kMiB;
  const ReservationLedger base_ledger(512ULL * kMiB, 512ULL * kMiB);

  const Assessment single_ref =
      assess_mode(AttentionDecodeMode::kSinglePass, base_dev, base_ledger);
  ASSERT_EQ(single_ref.status, Assessment::Status::kEligible)
      << (single_ref.reasons.empty() ? "" : single_ref.reasons.front().message);
  if (!single_ref.plan.has_value()) {
    GTEST_FAIL() << "missing plan for single_ref";
  }

  const Assessment split_ref =
      assess_mode(AttentionDecodeMode::kSplitKv, base_dev, base_ledger);
  ASSERT_EQ(split_ref.status, Assessment::Status::kEligible)
      << (split_ref.reasons.empty() ? "" : split_ref.reasons.front().message);
  if (!split_ref.plan.has_value()) {
    GTEST_FAIL() << "missing plan for split_ref";
  }

  const std::uint64_t single_peak = single_ref.plan->estimate().metal_peak();
  const std::uint64_t split_peak = split_ref.plan->estimate().metal_peak();
  ASSERT_GT(split_peak, single_peak);

  // Set working set strictly between single-pass and forced-split peaks:
  // single-pass and automatic kDefault must both admit while forced kSplitKv
  // refuses cleanly.
  const std::uint64_t mid_ws = single_peak + (split_peak - single_peak) / 2ULL;
  DeviceCapabilities tight_dev = base_dev;
  tight_dev.recommended_max_working_set = mid_ws;
  const ReservationLedger tight_ledger(512ULL * kMiB, 512ULL * kMiB);

  const Assessment single_tight =
      assess_mode(AttentionDecodeMode::kSinglePass, tight_dev, tight_ledger);
  EXPECT_EQ(single_tight.status, Assessment::Status::kEligible)
      << (single_tight.reasons.empty() ? ""
                                       : single_tight.reasons.front().message);

  const Assessment default_tight =
      assess_mode(AttentionDecodeMode::kDefault, tight_dev, tight_ledger);
  EXPECT_EQ(default_tight.status, Assessment::Status::kEligible)
      << (default_tight.reasons.empty()
              ? ""
              : default_tight.reasons.front().message);

  const Assessment split_tight =
      assess_mode(AttentionDecodeMode::kSplitKv, tight_dev, tight_ledger);
  EXPECT_EQ(split_tight.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(split_tight.plan.has_value());
}

}  // namespace
}  // namespace metallm::metal
