// Public contract unit tests for family-agnostic Metal 4 attention planning,
// semantic eligibility/refusal, ANE policy preservation, and compatibility-key
// invalidation across option changes. 100% device-free (runs in ci-unit).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "metallm/core/error.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "support/attention_fixture.hpp"

namespace metallm::metal {
namespace {

using runtime::AnePrefillPolicy;
using runtime::Assessment;
using runtime::DeviceCapabilities;
using runtime::ExecutionRegistry;
using runtime::ReservationLedger;
using runtime::WorkloadSettings;
using testing::build_synthetic_attention_fixture;
using testing::synthetic_m3_max_device;
using testing::SyntheticAttentionModelSpec;

WorkloadSettings make_settings(
    AnePrefillPolicy ane_policy = AnePrefillPolicy::kAuto) {
  WorkloadSettings s{};
  s.cache_budget_bytes = 64ULL << 20U;
  s.worker_limit = 4;
  s.max_context_tokens = 256;
  s.max_batch_tokens = 32;
  s.ane_prefill = ane_policy;
  return s;
}

ExecutionRegistry make_registry(const MetalExecutionOptions& opts) {
  ExecutionRegistry reg;
  reg.add(make_metal_execution(opts));
  return reg;
}

void verify_phase_scratch_schedules(const runtime::LoadPlan& plan) {
  const auto& placements = plan.scratch_layout().placements;
  const auto verify = [&](const runtime::PhaseSchedule& schedule,
                          runtime::ExecutionPhase phase) {
    bool has_workspace = false;
    for (const auto& step : schedule.steps) {
      for (const auto id : step.scratch_buffer_ids) {
        const auto bound = std::ranges::any_of(placements, [&](const auto& p) {
          return p.buffer_id == id &&
                 p.target == runtime::ExecutionTarget::kMetal &&
                 (p.phase == phase ||
                  p.phase == runtime::ExecutionPhase::kHandoff);
        });
        EXPECT_TRUE(bound) << "missing phase-compatible scratch for buffer "
                           << id;
        has_workspace |= std::ranges::any_of(placements, [&](const auto& p) {
          return p.buffer_id == id && p.phase == phase &&
                 p.target == runtime::ExecutionTarget::kMetal;
        });
      }
    }
    EXPECT_TRUE(has_workspace);
  };
  verify(plan.select_prefill_schedule(0), runtime::ExecutionPhase::kPrefill);
  verify(plan.decode_schedule(), runtime::ExecutionPhase::kDecode);
}

TEST(MetalAttentionContractTest,
     AssessesFamilyAgnosticGeometriesAndEncodingsWithoutDevice) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  const ReservationLedger ledger(dev.recommended_max_working_set);

  // 1. Standard Qwen3-like geometry under arbitrary family name, both scopes.
  {
    SyntheticAttentionModelSpec spec{};
    spec.family = "arbitrary-family-alpha";
    spec.hidden = 256;
    spec.query_heads = 8;
    spec.kv_heads = 4;
    spec.head_dim = 32;
    spec.rope_dim = 32;
    auto fx = build_synthetic_attention_fixture(spec);

    for (const ExecutionScope scope :
         {ExecutionScope::kAttentionLayer,
          ExecutionScope::kEmbeddingToAttentionLayer}) {
      for (const KernelSelectionMode sel :
           {KernelSelectionMode::kDefault, KernelSelectionMode::kStandalone,
            KernelSelectionMode::kFused}) {
        for (const AttentionDecodeMode dec :
             {AttentionDecodeMode::kDefault, AttentionDecodeMode::kSinglePass,
              AttentionDecodeMode::kSplitKv}) {
          MetalExecutionOptions opts{};
          opts.execution_scope = scope;
          opts.attention_layer_index = 0;
          opts.selection_mode = sel;
          opts.attention_decode_mode = dec;
          opts.kv_cache_encoding = (dec == AttentionDecodeMode::kSplitKv)
                                       ? Encoding::kF16
                                       : Encoding::kBF16;
          opts.kv_cache_access =
              (dec == AttentionDecodeMode::kSplitKv)
                  ? runtime::CacheStorageAccess::kSharedCpuGpu
                  : runtime::CacheStorageAccess::kPrivateGpu;
          auto reg = make_registry(opts);
          const Assessment a =
              runtime::assess(fx.model, dev, reg, make_settings(), ledger);
          ASSERT_EQ(a.status, Assessment::Status::kEligible)
              << (a.reasons.empty() ? "" : a.reasons.front().message);
          if (!a.plan.has_value()) {
            FAIL() << "assessment missing plan";
            return;
          }
          EXPECT_FALSE(a.plan->cache_geometry().planes.empty());
          verify_phase_scratch_schedules(*a.plan);
        }
      }
    }
  }

  // 2. Untuned non-power-of-two head_dim + sliding window + shared K/V
  //    projection + partial RoPE + unscaled V norm.
  {
    SyntheticAttentionModelSpec spec{};
    spec.family = "untuned-sliding-kv-eq";
    spec.hidden = 192;
    spec.query_heads = 6;
    spec.kv_heads = 2;
    spec.head_dim = 96;
    spec.rope_dim = 48;
    spec.sliding_window = 32;
    spec.k_norm_kind = models::NormSpec::Kind::kRmsNorm;
    spec.v_norm_kind = models::NormSpec::Kind::kRmsNormUnscaled;
    spec.value_reuses_key_projection = true;
    auto fx = build_synthetic_attention_fixture(spec);

    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    opts.attention_layer_index = 0;
    opts.attention_decode_mode = AttentionDecodeMode::kSplitKv;
    auto reg = make_registry(opts);
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(), ledger);
    ASSERT_EQ(a.status, Assessment::Status::kEligible)
        << (a.reasons.empty() ? "" : a.reasons.front().message);
    ASSERT_TRUE(a.plan.has_value());
  }

  // 3. General tail-safe linear & attention fallback for non-multiple-of-4
  //    hidden width.
  {
    SyntheticAttentionModelSpec spec{};
    spec.family = "odd-hidden-general";
    spec.hidden = 18;
    spec.query_heads = 2;
    spec.kv_heads = 1;
    spec.head_dim = 16;
    spec.rope_dim = 16;
    auto fx = build_synthetic_attention_fixture(spec);

    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    opts.attention_layer_index = 0;
    auto reg = make_registry(opts);
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(), ledger);
    ASSERT_EQ(a.status, Assessment::Status::kEligible)
        << (a.reasons.empty() ? "" : a.reasons.front().message);
    ASSERT_TRUE(a.plan.has_value());
  }
}

TEST(MetalAttentionContractTest,
     RefusesUnsupportedSemanticsAndIncompleteFullModelWithClearReasons) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  const ReservationLedger ledger(dev.recommended_max_working_set);

  auto expect_rejected = [&](const SyntheticAttentionModelSpec& spec,
                             const MetalExecutionOptions& opts,
                             ErrorCode expected_code) {
    auto fx = build_synthetic_attention_fixture(spec);
    auto reg = make_registry(opts);
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(), ledger);
    EXPECT_EQ(a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(a.reasons.empty());
    EXPECT_EQ(a.reasons.front().code, expected_code)
        << a.reasons.front().message;
  };

  // Full-model scope still refuses models with uncovered output/norm semantics.
  {
    SyntheticAttentionModelSpec spec{};
    spec.q_norm_kind = models::NormSpec::Kind::kRmsNormUnitOffset;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kFullModel;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Sparse attention indexer refused.
  {
    SyntheticAttentionModelSpec spec{};
    spec.sparse_indexer = true;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Gated DeltaNet layer refused.
  {
    SyntheticAttentionModelSpec spec{};
    spec.gated_deltanet = true;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Gemma unit-offset (1 + w) RMSNorm refused.
  {
    SyntheticAttentionModelSpec spec{};
    spec.q_norm_kind = models::NormSpec::Kind::kRmsNormUnitOffset;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Gated head norm refused.
  {
    SyntheticAttentionModelSpec spec{};
    spec.k_norm_kind = models::NormSpec::Kind::kRmsNormGated;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Attention output gate refused.
  {
    SyntheticAttentionModelSpec spec{};
    spec.output_gate = true;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Unsupported RoPE scaling refused.
  for (const models::RopeSpec::ScalingKind scaling :
       {models::RopeSpec::ScalingKind::kLinear,
        models::RopeSpec::ScalingKind::kYarn,
        models::RopeSpec::ScalingKind::kMultiDimensional}) {
    SyntheticAttentionModelSpec spec{};
    spec.rope_scaling = scaling;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Quantized and non-BF16 weights refused.
  {
    SyntheticAttentionModelSpec spec{};
    spec.quantized_q_weight = true;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }
  {
    SyntheticAttentionModelSpec spec{};
    spec.f32_weights = true;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }

  // Out-of-range attention_layer_index refused cleanly.
  {
    SyntheticAttentionModelSpec spec{};
    spec.layers = 2;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    opts.attention_layer_index = 5;
    expect_rejected(spec, opts, ErrorCode::kInvalidArgument);
  }

  // Scaled embeddings (e.g. Gemma sqrt(hidden)) must be refused for
  // embedding-through-layer execution, while attention-only remains
  // independent and accepts the model.
  {
    SyntheticAttentionModelSpec spec{};
    auto fx = build_synthetic_attention_fixture(spec);
    fx.model.output.embedding_scale =
        std::sqrt(static_cast<double>(spec.hidden));

    MetalExecutionOptions embed_opts{};
    embed_opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
    auto reg_embed = make_registry(embed_opts);
    const Assessment a_embed =
        runtime::assess(fx.model, dev, reg_embed, make_settings(), ledger);
    EXPECT_EQ(a_embed.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(a_embed.reasons.empty());
    EXPECT_EQ(a_embed.reasons.front().code, ErrorCode::kUnsupported);

    MetalExecutionOptions attn_opts{};
    attn_opts.execution_scope = ExecutionScope::kAttentionLayer;
    auto reg_attn = make_registry(attn_opts);
    const Assessment a_attn =
        runtime::assess(fx.model, dev, reg_attn, make_settings(), ledger);
    EXPECT_EQ(a_attn.status, Assessment::Status::kEligible)
        << (a_attn.reasons.empty() ? "" : a_attn.reasons.front().message);
  }

  // Unsupported embedding/layer-input semantics refused for
  // kEmbeddingToAttentionLayer: auxiliary per-layer embedding, grouped
  // pre-mixer norm, unit-offset pre-mixer norm, and hyper-connection residual.
  {
    SyntheticAttentionModelSpec spec{};
    auto fx = build_synthetic_attention_fixture(spec);
    fx.model.layers[0].auxiliary_embedding = models::NgramPleLayerSpec{
        .ngram_size = 2,
        .heads_per_ngram = 2,
        .num_heads = 2,
        .head_dimension = 16,
        .embed_dimension = 32,
        .num_shards = 1,
        .conv_kernel_size = 3,
        .conv_dilation = 1,
        .reset_eos_token_id = 0,
        .key_norm = models::NormSpec{},
        .query_norm = models::NormSpec{},
        .conv_norm = models::NormSpec{},
    };
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
    auto reg = make_registry(opts);
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(), ledger);
    EXPECT_EQ(a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(a.reasons.empty());
    EXPECT_EQ(a.reasons.front().code, ErrorCode::kUnsupported);
  }
  {
    SyntheticAttentionModelSpec spec{};
    auto fx = build_synthetic_attention_fixture(spec);
    auto& res =
        std::get<models::StandardResidualSpec>(fx.model.layers[0].residual);
    res.pre_mixer_norm.group_size = 32;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
    auto reg = make_registry(opts);
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(), ledger);
    EXPECT_EQ(a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(a.reasons.empty());
    EXPECT_EQ(a.reasons.front().code, ErrorCode::kUnsupported);
  }
  {
    SyntheticAttentionModelSpec spec{};
    spec.input_norm_kind = models::NormSpec::Kind::kRmsNormUnitOffset;
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
    expect_rejected(spec, opts, ErrorCode::kUnsupported);
  }
  {
    SyntheticAttentionModelSpec spec{};
    auto fx = build_synthetic_attention_fixture(spec);
    fx.model.layers[0].residual = models::HyperConnectionResidualSpec{
        .stream_count = 2,
        .low_rank = 16,
        .expanded_hidden_size = 256,
        .stream_norm = models::NormSpec{},
    };
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
    auto reg = make_registry(opts);
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(), ledger);
    EXPECT_EQ(a.status, Assessment::Status::kIneligible);
    ASSERT_FALSE(a.reasons.empty());
    EXPECT_EQ(a.reasons.front().code, ErrorCode::kUnsupported);
  }
}

TEST(MetalAttentionContractTest,
     CompatibilityIdentityInvalidatesOnDecodeEncodingOrSelectionChange) {
  const DeviceCapabilities dev = synthetic_m3_max_device();

  MetalExecutionOptions base{};
  base.execution_scope = ExecutionScope::kAttentionLayer;
  base.attention_layer_index = 0;
  base.selection_mode = KernelSelectionMode::kStandalone;
  base.attention_decode_mode = AttentionDecodeMode::kSinglePass;
  base.kv_cache_encoding = Encoding::kBF16;
  base.kv_cache_access = runtime::CacheStorageAccess::kPrivateGpu;

  auto impl_base = make_metal_execution(base);
  const std::string key_base = impl_base->backend_compatibility_key(dev);

  // Identical options produce identical compatibility identity.
  auto impl_same = make_metal_execution(base);
  EXPECT_EQ(impl_same->id(), impl_base->id());
  EXPECT_EQ(impl_same->backend_compatibility_key(dev), key_base);

  // Changing decode mode, KV encoding, KV access, or selection mode changes
  // implementation or compatibility identity so stale persisted plans are
  // never silently reused.
  MetalExecutionOptions split = base;
  split.attention_decode_mode = AttentionDecodeMode::kSplitKv;
  auto impl_split = make_metal_execution(split);
  EXPECT_TRUE(impl_split->id() != impl_base->id() ||
              impl_split->backend_compatibility_key(dev) != key_base);

  MetalExecutionOptions f16 = base;
  f16.kv_cache_encoding = Encoding::kF16;
  auto impl_f16 = make_metal_execution(f16);
  EXPECT_NE(impl_f16->backend_compatibility_key(dev), key_base);

  MetalExecutionOptions shared = base;
  shared.kv_cache_access = runtime::CacheStorageAccess::kSharedCpuGpu;
  auto impl_shared = make_metal_execution(shared);
  EXPECT_NE(impl_shared->backend_compatibility_key(dev), key_base);

  MetalExecutionOptions fused = base;
  fused.selection_mode = KernelSelectionMode::kFused;
  auto impl_fused = make_metal_execution(fused);
  EXPECT_TRUE(impl_fused->id() != impl_base->id() ||
              impl_fused->backend_compatibility_key(dev) != key_base);
}

TEST(MetalAttentionContractTest, PreservesAnePolicyContracts) {
  const DeviceCapabilities dev = synthetic_m3_max_device();
  const ReservationLedger ledger(dev.recommended_max_working_set);
  SyntheticAttentionModelSpec spec{};
  auto fx = build_synthetic_attention_fixture(spec);

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kAttentionLayer;
  opts.kv_cache_encoding = Encoding::kF16;
  opts.kv_cache_access = runtime::CacheStorageAccess::kSharedCpuGpu;
  auto reg = make_registry(opts);

  for (const AnePrefillPolicy pol :
       {AnePrefillPolicy::kAuto, AnePrefillPolicy::kDisabled}) {
    const Assessment a =
        runtime::assess(fx.model, dev, reg, make_settings(pol), ledger);
    ASSERT_EQ(a.status, Assessment::Status::kEligible)
        << (a.reasons.empty() ? "" : a.reasons.front().message);
    ASSERT_TRUE(a.plan.has_value());
  }

  // `kEnabled` requires explicit ANE compilation support, which this
  // Metal-only execution implementation does not claim.
  const Assessment a_enabled = runtime::assess(
      fx.model, dev, reg, make_settings(AnePrefillPolicy::kEnabled), ledger);
  EXPECT_EQ(a_enabled.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(a_enabled.reasons.empty());
  EXPECT_EQ(a_enabled.reasons.front().code, ErrorCode::kUnsupported);
}

TEST(MetalAttentionContractTest,
     AdmitsGeneralAttentionAndFitsAutomaticDecodeWithinTheWorkingSet) {
  // Build a measured M3 Max Qwen3-like geometry:
  // hidden=1024, Hq=16, Hkv=8, head_dim=128, rope_dim=128, BF16 private KV.
  SyntheticAttentionModelSpec measured_spec{};
  measured_spec.family = "measured-qwen3-geom";
  measured_spec.layers = 1;
  measured_spec.hidden = 1024;
  measured_spec.query_heads = 16;
  measured_spec.kv_heads = 8;
  measured_spec.head_dim = 128;
  measured_spec.rope_dim = 128;
  measured_spec.ffn = 256;
  measured_spec.vocab = 64;
  measured_spec.context = 4096;
  auto measured_fx = build_synthetic_attention_fixture(measured_spec);

  const DeviceCapabilities m3_max = synthetic_m3_max_device();
  const ReservationLedger ample_ledger(m3_max.recommended_max_working_set);

  WorkloadSettings long_ctx{};
  long_ctx.cache_budget_bytes = 256ULL << 20U;
  long_ctx.worker_limit = 4;
  long_ctx.reserved_sessions = 4;
  long_ctx.max_context_tokens = 4096;
  long_ctx.max_batch_tokens = 64;
  long_ctx.ane_prefill = AnePrefillPolicy::kDisabled;

  auto assess_with =
      [&](const models::ResolvedModel& model, const DeviceCapabilities& device,
          const MetalExecutionOptions& opts, const WorkloadSettings& ws,
          const ReservationLedger& ledger) {
        auto reg = make_registry(opts);
        return runtime::assess(model, device, reg, ws, ledger);
      };

  MetalExecutionOptions base_opts{};
  base_opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
  base_opts.attention_layer_index = 0;
  base_opts.kv_cache_encoding = Encoding::kBF16;
  base_opts.kv_cache_access = runtime::CacheStorageAccess::kPrivateGpu;
  base_opts.max_in_flight_submissions = 4;
  base_opts.command_slots = 4;

  // General attention remains available outside the measured profile.
  DeviceCapabilities other_dev = m3_max;
  other_dev.name = "Apple M4";
  MetalExecutionOptions fp16 = base_opts;
  fp16.kv_cache_encoding = Encoding::kF16;
  fp16.kv_cache_access = runtime::CacheStorageAccess::kSharedCpuGpu;
  SyntheticAttentionModelSpec sw_spec = measured_spec;
  sw_spec.sliding_window = 512;
  auto sw_fx = build_synthetic_attention_fixture(sw_spec);
  EXPECT_EQ(assess_with(measured_fx.model, other_dev, base_opts, long_ctx,
                        ample_ledger)
                .status,
            Assessment::Status::kEligible);
  EXPECT_EQ(assess_with(measured_fx.model, m3_max, fp16, long_ctx, ample_ledger)
                .status,
            Assessment::Status::kEligible);
  EXPECT_EQ(assess_with(sw_fx.model, m3_max, base_opts, long_ctx, ample_ledger)
                .status,
            Assessment::Status::kEligible);

  MetalExecutionOptions opt_single = base_opts;
  opt_single.selection_mode = KernelSelectionMode::kDefault;
  opt_single.attention_decode_mode = AttentionDecodeMode::kSinglePass;

  MetalExecutionOptions opt_split = base_opts;
  opt_split.selection_mode = KernelSelectionMode::kDefault;
  opt_split.attention_decode_mode = AttentionDecodeMode::kSplitKv;
  opt_split.split_kv_partitions = 8;

  MetalExecutionOptions opt_default = base_opts;
  opt_default.selection_mode = KernelSelectionMode::kDefault;
  opt_default.attention_decode_mode = AttentionDecodeMode::kDefault;

  const Assessment a_single = assess_with(measured_fx.model, m3_max, opt_single,
                                          long_ctx, ample_ledger);
  const Assessment a_split =
      assess_with(measured_fx.model, m3_max, opt_split, long_ctx, ample_ledger);
  const Assessment a_default_ample = assess_with(
      measured_fx.model, m3_max, opt_default, long_ctx, ample_ledger);

  ASSERT_EQ(a_single.status, Assessment::Status::kEligible);
  ASSERT_EQ(a_split.status, Assessment::Status::kEligible);
  ASSERT_EQ(a_default_ample.status, Assessment::Status::kEligible);
  if (!a_single.plan.has_value() || !a_split.plan.has_value() ||
      !a_default_ample.plan.has_value()) {
    FAIL() << "eligible assessment missing plan";
    return;
  }

  const std::uint64_t single_peak = a_single.plan->estimate().metal_peak_bytes;
  const std::uint64_t split_peak = a_split.plan->estimate().metal_peak_bytes;
  ASSERT_GT(split_peak, single_peak);
  verify_phase_scratch_schedules(*a_default_ample.plan);

  // Set Metal working-set cap strictly between single-pass peak and split-KV
  // peak (all 4 in-flight slots accounted for) while keeping unified host
  // memory ample.
  const std::uint64_t tight_budget =
      single_peak + (split_peak - single_peak) / 2ULL;
  DeviceCapabilities tight_dev = m3_max;
  tight_dev.recommended_max_working_set = tight_budget;
  const ReservationLedger tight_ledger(m3_max.unified_memory_bytes,
                                       tight_budget);

  const Assessment a_default_tight = assess_with(
      measured_fx.model, tight_dev, opt_default, long_ctx, tight_ledger);
  ASSERT_EQ(a_default_tight.status, Assessment::Status::kEligible)
      << (a_default_tight.reasons.empty()
              ? ""
              : a_default_tight.reasons.front().message);
  if (!a_default_tight.plan.has_value()) {
    FAIL() << "eligible tight assessment missing plan";
    return;
  }
  EXPECT_LE(a_default_tight.plan->estimate().metal_peak_bytes, tight_budget);
  verify_phase_scratch_schedules(*a_default_tight.plan);

  const Assessment a_split_tight = assess_with(
      measured_fx.model, tight_dev, opt_split, long_ctx, tight_ledger);
  EXPECT_EQ(a_split_tight.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(a_split_tight.reasons.empty());
  EXPECT_EQ(a_split_tight.reasons.front().code, ErrorCode::kResourceExhausted);
}

}  // namespace
}  // namespace metallm::metal
