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

  // Full-model scope covers valid dense BF16 models and honestly refuses
  // uncovered output-head operations and invalid full-model options.
  {
    const ReservationLedger full_ledger(8 * kGiB, 8 * kGiB);
    SyntheticAttentionModelSpec spec = small_spec();
    auto fx = build_synthetic_attention_fixture(spec);
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kFullModel;
    ExecutionRegistry reg;
    reg.add(make_metal_execution(opts));
    const Assessment ok_a =
        runtime::assess(fx.model, dev, reg, make_settings(), full_ledger);
    EXPECT_EQ(ok_a.status, Assessment::Status::kEligible)
        << (ok_a.reasons.empty() ? "" : ok_a.reasons.front().message);

    // Logit softcapping refused.
    models::ResolvedModel softcap = fx.model;
    softcap.output.logit_softcapping = 30.0;
    const Assessment sc_a =
        runtime::assess(softcap, dev, reg, make_settings(), full_ledger);
    EXPECT_EQ(sc_a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(sc_a.reasons.empty());
    EXPECT_EQ(sc_a.reasons.front().code, ErrorCode::kUnsupported);

    // Final hyper-connection mixer refused.
    models::ResolvedModel hyper = fx.model;
    hyper.output.final_hyper_connection_mixer =
        models::HyperConnectionResidualSpec{};
    const Assessment hc_a =
        runtime::assess(hyper, dev, reg, make_settings(), full_ledger);
    EXPECT_EQ(hc_a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(hc_a.reasons.empty());
    EXPECT_EQ(hc_a.reasons.front().code, ErrorCode::kUnsupported);

    // Unit-offset final norm refused.
    models::ResolvedModel uo_final = fx.model;
    if (!uo_final.output.final_norm.has_value()) {
      FAIL() << "expected final_norm on synthetic fixture";
    }
    uo_final.output.final_norm.value().kind =
        models::NormSpec::Kind::kRmsNormUnitOffset;
    const Assessment uo_a =
        runtime::assess(uo_final, dev, reg, make_settings(), full_ledger);
    EXPECT_EQ(uo_a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(uo_a.reasons.empty());
    EXPECT_EQ(uo_a.reasons.front().code, ErrorCode::kUnsupported);

    // Partial decoder_layer_count refused in kFullModel.
    SyntheticAttentionModelSpec spec2 = small_spec();
    spec2.layers = 2;
    MetalExecutionOptions bad_layers{};
    bad_layers.execution_scope = ExecutionScope::kFullModel;
    bad_layers.decoder_layer_count = 1;
    expect_rejected(spec2, bad_layers, ErrorCode::kInvalidArgument,
                    "kFullModel partial decoder_layer_count");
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

// Contract: full-model planning supports both tied and untied output heads
// (charging zero duplicate weight bytes for tied heads), budgets persistent
// FP32 retained-logits slots cleanly inside cache_budget_bytes (and omits the
// pool when disabled), and distinguishes OutputNormMode and SamplingKernelMode
// in compatibility keys and plans.
TEST(MetalDecoderContractTest,
     FullModelTiedVsUntiedRetainedLogitsAndModeContracts) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  const ReservationLedger ledger(8 * kGiB, 8 * kGiB);
  const WorkloadSettings ws =
      make_settings({.workers = 4, .batch_tokens = 32, .context_tokens = 256});

  auto build_fx = [](bool tied, std::uint32_t vocab) {
    SyntheticAttentionModelSpec spec{};
    spec.family = "custom-full-model";
    spec.layers = 2;
    spec.hidden = 96;
    spec.query_heads = 4;
    spec.kv_heads = 2;
    spec.head_dim = 24;
    spec.rope_dim = 24;
    spec.ffn = 192;
    spec.vocab = vocab;
    spec.tied_output_head = tied;
    return build_synthetic_attention_fixture(spec);
  };

  // Non-tile-aligned vocabulary (259) with tied vs untied head.
  const auto fx_tied = build_fx(true, 259);
  const auto fx_untied = build_fx(false, 259);

  auto assess_full = [&](const models::ResolvedModel& m,
                         MetalExecutionOptions opts) {
    opts.execution_scope = ExecutionScope::kFullModel;
    ExecutionRegistry reg;
    reg.add(make_metal_execution(opts));
    return runtime::assess(m, dev, reg, ws, ledger);
  };

  const Assessment a_tied = assess_full(fx_tied.model, {});
  ASSERT_EQ(a_tied.status, Assessment::Status::kEligible)
      << (a_tied.reasons.empty() ? "" : a_tied.reasons.front().message);
  if (!a_tied.plan.has_value()) {
    FAIL() << "expected eligible tied plan";
  }
  const auto& p_tied = a_tied.plan.value();
  EXPECT_GT(p_tied.retained_logits_pool().slot_count, 0U);
  EXPECT_EQ(p_tied.retained_logits_pool().encoding, Encoding::kF32);
  EXPECT_EQ(p_tied.retained_logits_pool().vocab_size, 259ULL);

  const Assessment a_untied = assess_full(fx_untied.model, {});
  ASSERT_EQ(a_untied.status, Assessment::Status::kEligible)
      << (a_untied.reasons.empty() ? "" : a_untied.reasons.front().message);
  if (!a_untied.plan.has_value()) {
    FAIL() << "expected eligible untied plan";
  }
  const auto& p_untied = a_untied.plan.value();
  // Untied head must budget additional weight storage compared to tied head.
  const std::uint64_t untied_weights = p_untied.estimate().source_weight_bytes +
                                       p_untied.estimate().derived_weight_bytes;
  const std::uint64_t tied_weights = p_tied.estimate().source_weight_bytes +
                                     p_tied.estimate().derived_weight_bytes;
  EXPECT_GT(untied_weights, tied_weights);

  // Disabling retained logits omits the pool and reduces retained-logits cost.
  MetalExecutionOptions no_ret{};
  no_ret.enable_retained_logits = false;
  const Assessment a_no_ret = assess_full(fx_tied.model, no_ret);
  ASSERT_EQ(a_no_ret.status, Assessment::Status::kEligible);
  if (!a_no_ret.plan.has_value()) {
    FAIL() << "expected eligible no-ret plan";
  }
  EXPECT_EQ(a_no_ret.plan.value().retained_logits_pool().slot_count, 0U);

  // Explicit max_retained_logits_slots caps budgeted slot count.
  MetalExecutionOptions cap_ret{};
  cap_ret.enable_retained_logits = true;
  cap_ret.max_retained_logits_slots = 3;
  const Assessment a_cap_ret = assess_full(fx_tied.model, cap_ret);
  ASSERT_EQ(a_cap_ret.status, Assessment::Status::kEligible);
  if (!a_cap_ret.plan.has_value()) {
    FAIL() << "expected eligible cap-ret plan";
  }
  EXPECT_GT(a_cap_ret.plan.value().retained_logits_pool().slot_count, 0U);
  EXPECT_LE(a_cap_ret.plan.value().retained_logits_pool().slot_count, 3U);

  // OutputNormMode and SamplingKernelMode are reflected distinctly in backend
  // compatibility keys so persisted programs never silently alias across modes.
  MetalExecutionOptions standalone_opts{};
  standalone_opts.execution_scope = ExecutionScope::kFullModel;
  standalone_opts.output_norm_mode = OutputNormMode::kStandalone;
  MetalExecutionOptions fused_opts = standalone_opts;
  fused_opts.output_norm_mode = OutputNormMode::kFusedFinalResidualRmsNorm;
  MetalExecutionOptions general_opts = standalone_opts;
  general_opts.sampling_kernel_mode = SamplingKernelMode::kGeneralOnly;

  const auto k_standalone =
      make_metal_execution(standalone_opts)->backend_compatibility_key(dev);
  const auto k_fused =
      make_metal_execution(fused_opts)->backend_compatibility_key(dev);
  const auto k_general =
      make_metal_execution(general_opts)->backend_compatibility_key(dev);
  EXPECT_NE(k_standalone, k_fused);
  EXPECT_NE(k_standalone, k_general);
  EXPECT_NE(k_fused, k_general);

  // Incompatible fusion combination (kFusedProjectionResidual +
  // kFusedFinalResidualRmsNorm) is rejected cleanly.
  MetalExecutionOptions bad_combo = fused_opts;
  bad_combo.decoder_residual_mode =
      DecoderResidualMode::kFusedProjectionResidual;
  const Assessment a_bad = assess_full(fx_tied.model, bad_combo);
  EXPECT_EQ(a_bad.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(a_bad.reasons.empty());
  EXPECT_EQ(a_bad.reasons.front().code, ErrorCode::kUnsupported);

  // Untuned compatible heads succeed under both kDefault (automatically
  // selecting general sampling) and explicit kGeneralOnly, including on
  // non-M3 Apple9 devices without requiring measured M3 tuning.
  DeviceCapabilities non_m3_dev = dev;
  non_m3_dev.name = "Apple M4";
  {
    MetalExecutionOptions def_opts{};
    def_opts.execution_scope = ExecutionScope::kFullModel;
    def_opts.sampling_kernel_mode = SamplingKernelMode::kDefault;
    ExecutionRegistry reg_def;
    reg_def.add(make_metal_execution(def_opts));
    const Assessment a_non_m3 =
        runtime::assess(fx_untied.model, non_m3_dev, reg_def, ws, ledger);
    ASSERT_EQ(a_non_m3.status, Assessment::Status::kEligible)
        << (a_non_m3.reasons.empty() ? "" : a_non_m3.reasons.front().message);
  }
  {
    const Assessment a_gen = assess_full(fx_untied.model, general_opts);
    ASSERT_EQ(a_gen.status, Assessment::Status::kEligible)
        << (a_gen.reasons.empty() ? "" : a_gen.reasons.front().message);
  }
}

// Contract: One-step Metal decode lookahead plans bounded extra page-table
// views and selected-ID slots without increasing worker count or KV cache
// capacity, separates compatibility identity from ordinary single-submit plans,
// round-trips through ExecutionPlan persistence, and falls back cleanly to
// ordinary execution on ineligible sliding-window models.
TEST(MetalDecoderContractTest,
     DecodeLookaheadPlanPersistenceCompatibilityAndIneligibleFallback) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  const ReservationLedger ledger(16 * kGiB, 16 * kGiB);
  const WorkloadSettings ws = make_settings({.workers = 2,
                                             .batch_tokens = 32,
                                             .context_tokens = 256,
                                             .cache_budget_bytes = 64 * kMiB});

  SyntheticAttentionModelSpec spec{};
  spec.family = "qwen3-lookahead-contract";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 256;
  spec.tied_output_head = true;
  auto fx = build_synthetic_attention_fixture(spec);

  MetalExecutionOptions serial_opts{};
  serial_opts.execution_scope = ExecutionScope::kFullModel;
  serial_opts.enable_decode_lookahead = false;
  serial_opts.max_in_flight_submissions = 1;

  MetalExecutionOptions lookahead_opts = serial_opts;
  lookahead_opts.enable_decode_lookahead = true;

  ExecutionRegistry reg_serial;
  reg_serial.add(make_metal_execution(serial_opts));
  ExecutionRegistry reg_lookahead;
  reg_lookahead.add(make_metal_execution(lookahead_opts));

  const Assessment a_serial =
      runtime::assess(fx.model, dev, reg_serial, ws, ledger);
  ASSERT_EQ(a_serial.status, Assessment::Status::kEligible)
      << (a_serial.reasons.empty() ? "" : a_serial.reasons.front().message);
  if (!a_serial.plan.has_value()) {
    FAIL() << "expected eligible serial plan";
    return;
  }
  const runtime::LoadPlan& p_serial = *a_serial.plan;
  EXPECT_FALSE(p_serial.decode_lookahead().enabled);
  EXPECT_EQ(p_serial.decode_lookahead().max_lead_steps, 0U);

  const Assessment a_la =
      runtime::assess(fx.model, dev, reg_lookahead, ws, ledger);
  ASSERT_EQ(a_la.status, Assessment::Status::kEligible)
      << (a_la.reasons.empty() ? "" : a_la.reasons.front().message);
  if (!a_la.plan.has_value()) {
    FAIL() << "expected eligible lookahead plan";
    return;
  }
  const runtime::LoadPlan& p_la = *a_la.plan;
  EXPECT_TRUE(p_la.decode_lookahead().enabled);
  EXPECT_EQ(p_la.decode_lookahead().max_lead_steps, 1U);
  EXPECT_GE(p_la.decode_lookahead().selected_id_slots, 3U);
  EXPECT_GE(p_la.decode_lookahead().page_table_views_per_sequence, 2U);

  // Lookahead must not silently increase worker count or KV cache state bytes,
  // while accounting for its extra in-flight scratch/ID/page-table overhead.
  EXPECT_EQ(p_la.max_sequences(), p_serial.max_sequences());
  EXPECT_EQ(p_la.estimate().state_bytes, p_serial.estimate().state_bytes);
  EXPECT_GT(p_la.estimate().metal_peak(), p_serial.estimate().metal_peak());

  // Budget boundary: re-assessing at the lookahead plan's advertised working
  // set preserves lookahead within budget, while 1 byte less falls back cleanly
  // to ordinary execution within the tightened budget.
  {
    const std::uint64_t exact_ws = p_la.estimate().metal_peak();
    DeviceCapabilities exact_dev = dev;
    exact_dev.recommended_max_working_set = exact_ws;
    ReservationLedger exact_ledger(16 * kGiB, exact_ws);
    const Assessment a_exact =
        runtime::assess(fx.model, exact_dev, reg_lookahead, ws, exact_ledger);
    ASSERT_EQ(a_exact.status, Assessment::Status::kEligible)
        << (a_exact.reasons.empty() ? "" : a_exact.reasons.front().message);
    if (!a_exact.plan.has_value()) {
      FAIL() << "expected eligible exact-budget lookahead plan";
      return;
    }
    EXPECT_TRUE(a_exact.plan->decode_lookahead().enabled);
    EXPECT_LE(a_exact.plan->estimate().metal_peak(), exact_ws);

    const std::uint64_t tight_ws = exact_ws - 1ULL;
    DeviceCapabilities tight_dev = dev;
    tight_dev.recommended_max_working_set = tight_ws;
    ReservationLedger tight_ledger(16 * kGiB, tight_ws);
    const Assessment a_tight =
        runtime::assess(fx.model, tight_dev, reg_lookahead, ws, tight_ledger);
    ASSERT_EQ(a_tight.status, Assessment::Status::kEligible)
        << (a_tight.reasons.empty() ? "" : a_tight.reasons.front().message);
    if (!a_tight.plan.has_value()) {
      FAIL() << "expected eligible tight-budget fallback plan";
      return;
    }
    EXPECT_FALSE(a_tight.plan->decode_lookahead().enabled);
    EXPECT_LE(a_tight.plan->estimate().metal_peak(), tight_ws);
  }

  // Explicit 16-way split-KV fallback: when serial explicit split-KV fits the
  // working set but extra lookahead scratch does not, requesting lookahead
  // must fall back to ordinary explicit split-KV instead of failing with
  // resource exhaustion, while still rejecting budgets where even serial
  // explicit split-KV cannot fit.
  {
    MetalExecutionOptions split_serial_opts = serial_opts;
    split_serial_opts.attention_decode_mode = AttentionDecodeMode::kSplitKv;
    split_serial_opts.split_kv_partitions = 16U;
    MetalExecutionOptions split_la_opts = split_serial_opts;
    split_la_opts.enable_decode_lookahead = true;

    ExecutionRegistry reg_split_serial;
    reg_split_serial.add(make_metal_execution(split_serial_opts));
    ExecutionRegistry reg_split_la;
    reg_split_la.add(make_metal_execution(split_la_opts));

    const Assessment a_ss =
        runtime::assess(fx.model, dev, reg_split_serial, ws, ledger);
    ASSERT_EQ(a_ss.status, Assessment::Status::kEligible)
        << (a_ss.reasons.empty() ? "" : a_ss.reasons.front().message);
    if (!a_ss.plan.has_value()) {
      FAIL() << "expected eligible serial explicit split-KV plan";
      return;
    }
    const Assessment a_sl =
        runtime::assess(fx.model, dev, reg_split_la, ws, ledger);
    ASSERT_EQ(a_sl.status, Assessment::Status::kEligible)
        << (a_sl.reasons.empty() ? "" : a_sl.reasons.front().message);
    if (!a_sl.plan.has_value()) {
      FAIL() << "expected eligible lookahead explicit split-KV plan";
      return;
    }
    ASSERT_TRUE(a_sl.plan->decode_lookahead().enabled);
    const std::uint64_t serial_peak = a_ss.plan->estimate().metal_peak();
    const std::uint64_t la_peak = a_sl.plan->estimate().metal_peak();
    ASSERT_GT(la_peak, serial_peak);

    auto assess_split_la_at = [&](std::uint64_t budget) {
      DeviceCapabilities d = dev;
      d.recommended_max_working_set = budget;
      ReservationLedger l(16 * kGiB, budget);
      return runtime::assess(fx.model, d, reg_split_la, ws, l);
    };

    // Exact serial split-KV budget and serial + 64 KiB (when still below
    // lookahead peak) both fall back cleanly to serial explicit split-KV.
    for (const std::uint64_t budget :
         {serial_peak, std::min(serial_peak + 65536ULL, la_peak - 1ULL),
          la_peak - 1ULL}) {
      const Assessment a_fb = assess_split_la_at(budget);
      ASSERT_EQ(a_fb.status, Assessment::Status::kEligible)
          << "budget=" << budget << " reason="
          << (a_fb.reasons.empty() ? "" : a_fb.reasons.front().message);
      if (!a_fb.plan.has_value()) {
        FAIL() << "expected eligible fallback plan at budget=" << budget;
        return;
      }
      EXPECT_FALSE(a_fb.plan->decode_lookahead().enabled);
      EXPECT_LE(a_fb.plan->estimate().metal_peak(), budget);
    }

    // Exact lookahead explicit split-KV budget keeps lookahead enabled.
    {
      const Assessment a_ok = assess_split_la_at(la_peak);
      ASSERT_EQ(a_ok.status, Assessment::Status::kEligible)
          << (a_ok.reasons.empty() ? "" : a_ok.reasons.front().message);
      if (!a_ok.plan.has_value()) {
        FAIL() << "expected eligible lookahead split-KV plan at la_peak";
        return;
      }
      EXPECT_TRUE(a_ok.plan->decode_lookahead().enabled);
      EXPECT_LE(a_ok.plan->estimate().metal_peak(), la_peak);
    }

    // Below serial explicit split-KV budget legitimately fails admission.
    {
      const Assessment a_fail = assess_split_la_at(serial_peak - 1ULL);
      EXPECT_EQ(a_fail.status, Assessment::Status::kIneligible);
      EXPECT_FALSE(a_fail.plan.has_value());
    }
  }

  // Compatibility identity separates serial vs lookahead plans.
  EXPECT_NE(
      make_metal_execution(serial_opts)->backend_compatibility_key(dev),
      make_metal_execution(lookahead_opts)->backend_compatibility_key(dev));

  // Ineligible sliding-window model falls back cleanly to ordinary execution.
  SyntheticAttentionModelSpec sw_spec = spec;
  sw_spec.family = "qwen3-sw-lookahead-fallback";
  sw_spec.sliding_window = 64;
  auto fx_sw = build_synthetic_attention_fixture(sw_spec);
  const Assessment a_sw =
      runtime::assess(fx_sw.model, dev, reg_lookahead, ws, ledger);
  ASSERT_EQ(a_sw.status, Assessment::Status::kEligible)
      << (a_sw.reasons.empty() ? "" : a_sw.reasons.front().message);
  if (!a_sw.plan.has_value()) {
    FAIL() << "expected eligible sliding-window fallback plan";
    return;
  }
  EXPECT_FALSE(a_sw.plan->decode_lookahead().enabled);
}

}  // namespace
}  // namespace metallm::metal
