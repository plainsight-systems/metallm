#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/attention_fixture.hpp"

namespace metallm::metal {
namespace {

using inference::ResolvedSamplingPolicy;
using runtime::ExecutionRegistry;
using runtime::PreparedModel;
using runtime::WorkloadSettings;
using testing::build_synthetic_attention_fixture;
using testing::SyntheticAttentionFixture;
using testing::SyntheticAttentionModelSpec;

constexpr std::uint64_t kGiB = 1ULL << 30U;

struct PreparedPredictionModel {
  std::shared_ptr<const PreparedModel> prepared;
  std::shared_ptr<MetalPredictionRunner> runner;
  std::string plan_id;
};

struct PreparePredParams {
  std::uint32_t workers = 4;
  std::uint32_t batch_tokens = 64;
  std::uint64_t context_tokens = 256;
  std::uint32_t extra_paged_cache_pages = 0;
  bool reopen_existing = false;
  bool create_runner = true;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
};

PreparedPredictionModel prepare_full_model(
    SyntheticAttentionFixture& fx, const MetalExecutionOptions& opts_in,
    const PreparePredParams& params = {}, MetalExecutorOptions exec_opts = {}) {
  auto dev = runtime::query_default_device();
  if (!dev) {
    throw std::runtime_error("query_default_device failed: " +
                             dev.error().detail);
  }
  MetalExecutionOptions opts = opts_in;
  opts.execution_scope = ExecutionScope::kFullModel;

  auto exec_impl = make_metal_execution(opts);
  ExecutionRegistry reg;
  reg.add(exec_impl);

  WorkloadSettings ws{};
  ws.worker_limit = params.workers;
  ws.reserved_sessions = params.workers;
  ws.max_batch_tokens = params.batch_tokens;
  ws.max_context_tokens = params.context_tokens;
  ws.extra_paged_cache_pages = params.extra_paged_cache_pages;
  ws.cache_budget_bytes = 2ULL * kGiB;

  using TokRes = std::decay_t<decltype(params.tokenizer->resources())>;
  const auto tok_res =
      params.tokenizer ? std::optional<TokRes>(params.tokenizer->resources())
                       : std::nullopt;

  std::stop_source stop;
  std::optional<runtime::ExecutionPlan> saved_plan;
  if (params.reopen_existing) {
    auto loaded = runtime::load_active_configuration(
        fx.store, fx.model, *dev, reg, /*allow_local_rebuild=*/false,
        stop.get_token());
    if (!loaded) {
      throw std::runtime_error("load_active_configuration failed: " +
                               loaded.error().detail);
    }
    saved_plan = std::move(*loaded);
  } else {
    auto cfg = runtime::configure_model(fx.store, fx.model, *dev, reg, ws,
                                        stop.get_token(), tok_res);
    if (!cfg || !cfg->plan.has_value()) {
      throw std::runtime_error("configure_model failed: " +
                               (cfg ? "no plan" : cfg.error().detail));
    }
    saved_plan = std::move(*cfg->plan);
  }

  const runtime::ReservationLedger ledger(dev->recommended_max_working_set);
  const runtime::Assessment assessed =
      runtime::assess(*saved_plan, fx.model, *dev, reg, ledger);
  if (assessed.status != runtime::Assessment::Status::kEligible ||
      !assessed.plan.has_value()) {
    throw std::runtime_error("assess failed: " +
                             (assessed.reasons.empty()
                                  ? "unknown"
                                  : assessed.reasons.front().message));
  }
  auto reservation = ledger.reserve(*assessed.plan);
  if (!reservation) {
    throw std::runtime_error("reserve failed: " + reservation.error().detail);
  }
  auto prep =
      runtime::prepare(fx.model, *assessed.plan, std::move(*reservation),
                       *exec_impl, fx.store, stop.get_token());
  if (!prep) {
    throw std::runtime_error("prepare failed: " + prep.error().detail);
  }
  std::shared_ptr<MetalPredictionRunner> runner;
  if (params.create_runner) {
    if (exec_opts.max_in_flight_submissions == 0U) {
      exec_opts.max_in_flight_submissions = opts.max_in_flight_submissions;
    }
    if (exec_opts.slot_count == 0U) {
      exec_opts.slot_count = opts.command_slots;
    }
    auto created = MetalPredictionRunner::create(*prep, exec_opts);
    if (!created) {
      throw std::runtime_error("MetalPredictionRunner::create failed: " +
                               created.error().detail);
    }
    runner = std::move(*created);
  }
  return PreparedPredictionModel{
      .prepared = std::move(*prep),
      .runner = std::move(runner),
      .plan_id = std::string(saved_plan->plan_id()),
  };
}

ResolvedSamplingPolicy make_greedy() {
  ResolvedSamplingPolicy p{};
  p.temperature = 0.0F;
  p.top_k = 0U;
  p.top_p = 1.0F;
  return p;
}

ResolvedSamplingPolicy make_policy(ResolvedSamplingPolicy p) { return p; }

SyntheticAttentionModelSpec make_untied_small_spec(
    bool zero_output_head = false) {
  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-untied-small";
  spec.layers = 2;
  spec.hidden = 96;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 24;
  spec.rope_dim = 24;
  spec.ffn = 192;
  spec.vocab = 259;  // Non-multiple of 16/64/128/256.
  spec.tied_output_head = false;
  spec.zero_output_head = zero_output_head;
  spec.seed = 4242;
  return spec;
}

SyntheticAttentionModelSpec make_tied_tokenizer_spec() {
  SyntheticAttentionModelSpec spec{};
  spec.family = "qwen3-engine-e2e";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 262;
  spec.tied_output_head = true;
  spec.include_tokenizer = true;
  spec.seed = 2026;
  return spec;
}

// Contract: Non-tile-aligned vocabulary (V=259) with untied output head
// executes prefill chunking (intermediate chunk produces no token, final chunk
// produces HandoffRowLease), separate project_and_sample, and single-submission
// decode_step; chunked prefill + project_and_sample + decode matches contiguous
// prefill identically, keeping consumed_tokens distinct from pending token IDs.
TEST(MetalOutputSamplingGpuTest,
     UntiedNonTileAlignedPrefillChunkingProjectAndDecode) {
  auto fx = build_synthetic_attention_fixture(make_untied_small_spec());

  MetalExecutionOptions opts{};
  opts.enable_retained_logits = true;
  auto pm = prepare_full_model(
      fx, opts, {.workers = 4, .batch_tokens = 32, .tokenizer = nullptr});
  ASSERT_EQ(pm.runner->layer_count(), 2U);
  ASSERT_EQ(pm.runner->vocab_size(), 259U);
  ASSERT_GT(pm.runner->retained_logits_capacity(), 0U);

  const std::vector<std::uint32_t> prompt = {5,  17,  42,  100, 258, 0,
                                             13, 200, 128, 77,  3,   99};
  const std::vector<std::uint32_t> pages_a = {0, 1};
  const std::vector<std::uint32_t> pages_b = {2, 3};

  // Run A: single final prefill chunk -> project_and_sample -> 4 decode steps.
  HandoffRowLease handoff_a;
  PredictionPrefillRow pre_a{};
  pre_a.turn_id = 10;
  pre_a.slot_index = 0;
  pre_a.backing_id = 100;
  pre_a.start_position = 0;
  pre_a.valid_tokens = static_cast<std::uint32_t>(prompt.size());
  pre_a.is_final_chunk = true;
  pre_a.input_tokens = prompt;
  pre_a.page_table = pages_a;
  pre_a.page_table_version = 1;
  pre_a.handoff_out = &handoff_a;

  PredictionRowResult pre_res_a{};
  ASSERT_TRUE(
      pm.runner->prefill_chunk(std::span(&pre_a, 1), std::span(&pre_res_a, 1)));
  EXPECT_EQ(pre_res_a.turn_id, 10ULL);
  EXPECT_EQ(pre_res_a.consumed_tokens, prompt.size());
  EXPECT_FALSE(pre_res_a.produced_token);
  EXPECT_TRUE(pre_res_a.state_confirmed);
  ASSERT_TRUE(static_cast<bool>(handoff_a));

  std::vector<std::uint32_t> seq_a;
  PredictionSampleRow samp_a{};
  samp_a.turn_id = 10;
  samp_a.slot_index = 0;
  samp_a.handoff_row = &handoff_a;
  samp_a.sampling = make_greedy();
  PredictionRowResult samp_res_a{};
  ASSERT_TRUE(pm.runner->project_and_sample(std::span(&samp_a, 1),
                                            std::span(&samp_res_a, 1)));
  EXPECT_EQ(samp_res_a.consumed_tokens, 0U);
  EXPECT_TRUE(samp_res_a.produced_token);
  EXPECT_FALSE(samp_res_a.sampled_token_processed);
  EXPECT_LT(samp_res_a.selected_token_id, 259U);
  seq_a.push_back(samp_res_a.selected_token_id);
  handoff_a.release();

  for (std::uint32_t step = 0; step < 4U; ++step) {
    PredictionDecodeRow dec{};
    dec.turn_id = 10;
    dec.slot_index = 0;
    dec.backing_id = 100;
    dec.start_position = prompt.size() + step;
    dec.input_token = seq_a.back();
    dec.page_table = pages_a;
    dec.page_table_version = 1;
    dec.sampling = make_greedy();
    PredictionRowResult dres{};
    ASSERT_TRUE(
        pm.runner->decode_step(std::span(&dec, 1), std::span(&dres, 1)));
    EXPECT_EQ(dres.consumed_tokens, 1U);
    EXPECT_TRUE(dres.produced_token);
    EXPECT_FALSE(dres.sampled_token_processed);
    EXPECT_TRUE(dres.state_confirmed);
    EXPECT_LT(dres.selected_token_id, 259U);
    seq_a.push_back(dres.selected_token_id);
  }

  // Run B: intermediate chunk (7 tokens, no handoff) + final chunk (5 tokens,
  // handoff) -> project_and_sample -> 4 decode steps.
  PredictionPrefillRow pre_b0{};
  pre_b0.turn_id = 20;
  pre_b0.slot_index = 1;
  pre_b0.backing_id = 200;
  pre_b0.start_position = 0;
  pre_b0.valid_tokens = 7;
  pre_b0.is_final_chunk = false;
  pre_b0.input_tokens = std::span(prompt.data(), 7);
  pre_b0.page_table = pages_b;
  pre_b0.page_table_version = 1;
  PredictionRowResult res_b0{};
  ASSERT_TRUE(
      pm.runner->prefill_chunk(std::span(&pre_b0, 1), std::span(&res_b0, 1)));
  EXPECT_EQ(res_b0.consumed_tokens, 7U);
  EXPECT_FALSE(res_b0.produced_token);
  EXPECT_TRUE(res_b0.state_confirmed);

  HandoffRowLease handoff_b;
  PredictionPrefillRow pre_b1{};
  pre_b1.turn_id = 20;
  pre_b1.slot_index = 1;
  pre_b1.backing_id = 200;
  pre_b1.start_position = 7;
  pre_b1.valid_tokens = 5;
  pre_b1.is_final_chunk = true;
  pre_b1.input_tokens = std::span(prompt.data() + 7, 5);
  pre_b1.page_table = pages_b;
  pre_b1.page_table_version = 1;
  pre_b1.handoff_out = &handoff_b;
  PredictionRowResult res_b1{};
  ASSERT_TRUE(
      pm.runner->prefill_chunk(std::span(&pre_b1, 1), std::span(&res_b1, 1)));
  EXPECT_EQ(res_b1.consumed_tokens, 5U);
  EXPECT_FALSE(res_b1.produced_token);
  ASSERT_TRUE(static_cast<bool>(handoff_b));

  std::vector<std::uint32_t> seq_b;
  PredictionSampleRow samp_b{};
  samp_b.turn_id = 20;
  samp_b.slot_index = 1;
  samp_b.handoff_row = &handoff_b;
  samp_b.sampling = make_greedy();
  PredictionRowResult samp_res_b{};
  ASSERT_TRUE(pm.runner->project_and_sample(std::span(&samp_b, 1),
                                            std::span(&samp_res_b, 1)));
  seq_b.push_back(samp_res_b.selected_token_id);
  handoff_b.release();

  for (std::uint32_t step = 0; step < 4U; ++step) {
    PredictionDecodeRow dec{};
    dec.turn_id = 20;
    dec.slot_index = 1;
    dec.backing_id = 200;
    dec.start_position = prompt.size() + step;
    dec.input_token = seq_b.back();
    dec.page_table = pages_b;
    dec.page_table_version = 1;
    dec.sampling = make_greedy();
    PredictionRowResult dres{};
    ASSERT_TRUE(
        pm.runner->decode_step(std::span(&dec, 1), std::span(&dres, 1)));
    seq_b.push_back(dres.selected_token_id);
  }

  EXPECT_EQ(seq_a, seq_b);
}

// Contract: All-equal raw scores obey lowest-ID tie breaking (greedy -> 0,
// top_k=1 -> 0), exact requested top_k support (k=7 -> [0, 7), k=33 ->
// [0, 33)), nucleus cutoff inclusion (top_p=0.001 < 1/259 -> 0), and seeded
// batch-permutation invariance without relying on RNG diversity statistics.
TEST(MetalOutputSamplingGpuTest, ExactTieBreakingTopKSupportAndCutoff) {
  // Zero output head produces identically 0.0f raw logits for every token ID
  // across V=259.
  auto zero_fx = build_synthetic_attention_fixture(
      make_untied_small_spec(/*zero_output_head=*/true));

  MetalExecutionOptions opts{};
  opts.enable_retained_logits = true;
  auto pm = prepare_full_model(
      zero_fx, opts, {.workers = 4, .batch_tokens = 32, .tokenizer = nullptr});

  const std::vector<std::uint32_t> prompt = {1, 2, 3};
  const std::vector<std::uint32_t> pages0 = {0};

  HandoffRowLease h0;
  PredictionPrefillRow pre{};
  pre.turn_id = 1;
  pre.slot_index = 0;
  pre.backing_id = 1;
  pre.valid_tokens = 3;
  pre.is_final_chunk = true;
  pre.input_tokens = prompt;
  pre.page_table = pages0;
  pre.handoff_out = &h0;
  PredictionRowResult pre_res{};
  ASSERT_TRUE(
      pm.runner->prefill_chunk(std::span(&pre, 1), std::span(&pre_res, 1)));

  RetainedLogitsLease ret0;
  PredictionSampleRow init_s{};
  init_s.turn_id = 1;
  init_s.slot_index = 0;
  init_s.handoff_row = &h0;
  init_s.sampling = make_greedy();
  init_s.retain_logits_out = &ret0;
  PredictionRowResult init_res{};
  ASSERT_TRUE(pm.runner->project_and_sample(std::span(&init_s, 1),
                                            std::span(&init_res, 1)));
  // Greedy all-equal tie MUST pick token 0.
  EXPECT_EQ(init_res.selected_token_id, 0U);
  ASSERT_TRUE(static_cast<bool>(ret0));

  for (std::uint64_t seed = 1; seed <= 12; ++seed) {
    std::array<PredictionSampleRow, 4> batch{};
    batch[0] = {.turn_id = 10,
                .slot_index = 0,
                .retained_logits = &ret0,
                .sampling = make_policy({.temperature = 1.0F,
                                         .top_k = 7U,
                                         .top_p = 1.0F,
                                         .seed = seed,
                                         .generation_index = 0})};
    batch[1] = {.turn_id = 11,
                .slot_index = 1,
                .retained_logits = &ret0,
                .sampling = make_policy({.temperature = 1.0F,
                                         .top_k = 33U,
                                         .top_p = 1.0F,
                                         .seed = seed,
                                         .generation_index = 0})};
    batch[2] = {.turn_id = 12,
                .slot_index = 2,
                .retained_logits = &ret0,
                .sampling = make_policy({.temperature = 0.7F,
                                         .top_k = 1U,
                                         .top_p = 1.0F,
                                         .seed = seed,
                                         .generation_index = 0})};
    batch[3] = {.turn_id = 13,
                .slot_index = 3,
                .retained_logits = &ret0,
                .sampling = make_policy({.temperature = 1.0F,
                                         .top_k = 0U,
                                         .top_p = 0.001F,
                                         .seed = seed,
                                         .generation_index = 0})};
    std::array<PredictionRowResult, 4> res{};
    ASSERT_TRUE(pm.runner->project_and_sample(batch, res));
    EXPECT_LT(res[0].selected_token_id, 7U);
    EXPECT_LT(res[1].selected_token_id, 33U);
    EXPECT_EQ(res[2].selected_token_id, 0U);
    EXPECT_EQ(res[3].selected_token_id, 0U);

    // Reordering the same seeded rows produces identical per-turn selections.
    std::array<PredictionSampleRow, 4> rev = {batch[3], batch[2], batch[1],
                                              batch[0]};
    std::array<PredictionRowResult, 4> rev_res{};
    ASSERT_TRUE(pm.runner->project_and_sample(rev, rev_res));
    for (std::size_t i = 0; i < 4U; ++i) {
      EXPECT_EQ(rev_res[i].turn_id, res[3U - i].turn_id);
      EXPECT_EQ(rev_res[i].selected_token_id, res[3U - i].selected_token_id);
    }
  }
}

// Contract: Mixed policies in one batch, seeded permutation invariance and
// retry with unchanged (seed, generation_index), changed-policy replay matching
// fresh projection, real partial refusal rollback (for both retained-logits and
// handoff pools), compatible prediction parity after reopen without rebuild,
// refusal on incompatible mode change, and independent async completions.
TEST(MetalOutputSamplingGpuTest,
     MixedPoliciesReplayPartialRefusalReopenAndAsyncIsolation) {
  SyntheticAttentionModelSpec spec{};
  spec.family = "qwen3-like-small";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 317;
  spec.tied_output_head = true;
  spec.seed = 9001;
  auto fx = build_synthetic_attention_fixture(spec);

  MetalExecutionOptions opts{};
  opts.output_norm_mode = OutputNormMode::kStandalone;
  opts.sampling_kernel_mode = SamplingKernelMode::kDefault;
  opts.enable_retained_logits = true;
  opts.max_retained_logits_slots = 2;
  opts.max_in_flight_submissions = 2;
  opts.command_slots = 3;
  auto pm = prepare_full_model(
      fx, opts, {.workers = 4, .batch_tokens = 64, .tokenizer = nullptr});
  ASSERT_EQ(pm.runner->retained_logits_capacity(), 2U);

  const std::array<std::vector<std::uint32_t>, 4> prompts = {{
      {1, 12, 34, 56},
      {7, 88, 99, 123, 210},
      {300, 15, 29, 45, 67, 89},
      {42, 42, 43, 44},
  }};
  const std::array<std::vector<std::uint32_t>, 4> pages = {{
      {0, 1},
      {2, 3},
      {4, 5},
      {6, 7},
  }};

  const std::array<ResolvedSamplingPolicy, 4> pols = {
      make_greedy(),
      make_policy({.temperature = 0.75F,
                   .top_k = 0U,
                   .top_p = 1.0F,
                   .seed = 0xAAAA1111ULL,
                   .generation_index = 0ULL}),
      make_policy({.temperature = 0.60F,
                   .top_k = 15U,
                   .top_p = 0.92F,
                   .seed = 0xBBBB2222ULL,
                   .generation_index = 0ULL}),
      make_policy({.temperature = 0.85F,
                   .top_k = 0U,
                   .top_p = 0.88F,
                   .seed = 0xCCCC3333ULL,
                   .generation_index = 0ULL}),
  };

  // Prefill 4 sequences into 4 handoff leases.
  std::array<HandoffRowLease, 4> handoffs;
  std::array<PredictionPrefillRow, 4> pre_rows{};
  for (std::uint32_t i = 0; i < 4U; ++i) {
    pre_rows[i].turn_id = 100ULL + i;
    pre_rows[i].slot_index = i;
    pre_rows[i].backing_id = 1000ULL + i;
    pre_rows[i].valid_tokens = static_cast<std::uint32_t>(prompts[i].size());
    pre_rows[i].is_final_chunk = true;
    pre_rows[i].input_tokens = prompts[i];
    pre_rows[i].page_table = pages[i];
    pre_rows[i].handoff_out = &handoffs[i];
  }
  std::array<PredictionRowResult, 4> pre_res{};
  ASSERT_TRUE(pm.runner->prefill_chunk(pre_rows, pre_res));

  // 4 distinct policies in ONE batch, retaining logits for rows 0 and 2 (fills
  // all 2 retained-logits slots).
  RetainedLogitsLease ret0;
  RetainedLogitsLease ret2;
  std::array<PredictionSampleRow, 4> fwd_rows{};
  for (std::uint32_t i = 0; i < 4U; ++i) {
    fwd_rows[i] = {
        .turn_id = 100ULL + i,
        .slot_index = i,
        .handoff_row = &handoffs[i],
        .sampling = pols[i],
        .retain_logits_out = (i == 0U ? &ret0 : (i == 2U ? &ret2 : nullptr)),
    };
  }
  std::array<PredictionRowResult, 4> fwd_res{};
  ASSERT_TRUE(pm.runner->project_and_sample(fwd_rows, fwd_res));
  ASSERT_TRUE(static_cast<bool>(ret0));
  ASSERT_TRUE(static_cast<bool>(ret2));
  EXPECT_TRUE(fwd_res[0].retained_logits_written);
  EXPECT_FALSE(fwd_res[1].retained_logits_written);
  EXPECT_TRUE(fwd_res[2].retained_logits_written);
  EXPECT_FALSE(fwd_res[3].retained_logits_written);

  // Batch permutation invariance + retry with unchanged (seed, gen_idx) +
  // mixed retained-only (rows 0 & 2) and fresh (rows 1 & 3) mapping.
  const std::array<std::uint32_t, 4> perm = {3, 2, 1, 0};
  std::array<PredictionSampleRow, 4> mixed_rows{};
  for (std::uint32_t k = 0; k < 4U; ++k) {
    const std::uint32_t orig = perm[k];
    mixed_rows[k].turn_id = 100ULL + orig;
    mixed_rows[k].slot_index = orig;
    mixed_rows[k].sampling = pols[orig];
    if (orig == 0U) {
      mixed_rows[k].retained_logits = &ret0;
    } else if (orig == 2U) {
      mixed_rows[k].retained_logits = &ret2;
    } else {
      mixed_rows[k].handoff_row = &handoffs[orig];
    }
  }
  std::array<PredictionRowResult, 4> mixed_res{};
  ASSERT_TRUE(pm.runner->project_and_sample(mixed_rows, mixed_res));
  for (std::uint32_t k = 0; k < 4U; ++k) {
    const std::uint32_t orig = perm[k];
    EXPECT_EQ(mixed_res[k].turn_id, 100ULL + orig);
    EXPECT_EQ(mixed_res[k].selected_token_id, fwd_res[orig].selected_token_id);
  }

  // Changed-policy replay vs fresh projection: replaying immutable retained
  // logits under new policies MUST match fresh projection from the held handoff
  // under the exact same new policy.
  for (std::uint64_t seed = 0; seed < 8; ++seed) {
    const ResolvedSamplingPolicy changed_pol =
        (seed == 0ULL) ? make_greedy()
                       : make_policy({.temperature = 0.9F,
                                      .top_k = 20U,
                                      .top_p = 0.95F,
                                      .seed = 0xDDDD0000ULL + seed,
                                      .generation_index = 2ULL + seed});
    PredictionSampleRow fresh_r{.turn_id = 500,
                                .slot_index = 0,
                                .handoff_row = &handoffs[0],
                                .sampling = changed_pol};
    PredictionSampleRow replay_r{.turn_id = 501,
                                 .slot_index = 1,
                                 .retained_logits = &ret0,
                                 .sampling = changed_pol};
    PredictionRowResult fresh_out{};
    PredictionRowResult replay_out{};
    ASSERT_TRUE(pm.runner->project_and_sample(std::span(&fresh_r, 1),
                                              std::span(&fresh_out, 1)));
    ASSERT_TRUE(pm.runner->project_and_sample(std::span(&replay_r, 1),
                                              std::span(&replay_out, 1)));
    EXPECT_EQ(replay_out.selected_token_id, fresh_out.selected_token_id)
        << "changed-policy replay diverged from fresh projection on seed "
        << seed;
  }

  // Real partial refusal cleanup (retained-logits pool): release ret2 so
  // exactly 1 of 2 retained slots is free, submit a 2-row request both asking
  // for retained slots (row 0 acquires provisionally, row 1 exhausts), verify
  // atomic rollback leaves both outputs empty and an immediate 1-row retry
  // succeeds.
  ret2.release();
  {
    RetainedLogitsLease prov_a;
    RetainedLogitsLease prov_b;
    std::array<PredictionSampleRow, 2> compete = {{
        {.turn_id = 600,
         .slot_index = 0,
         .handoff_row = &handoffs[1],
         .sampling = pols[1],
         .retain_logits_out = &prov_a},
        {.turn_id = 601,
         .slot_index = 1,
         .handoff_row = &handoffs[3],
         .sampling = pols[3],
         .retain_logits_out = &prov_b},
    }};
    std::array<PredictionRowResult, 2> comp_res{};
    auto refused = pm.runner->project_and_sample(compete, comp_res);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::kResourceExhausted);
    EXPECT_FALSE(static_cast<bool>(prov_a));
    EXPECT_FALSE(static_cast<bool>(prov_b));

    auto retry = pm.runner->project_and_sample(std::span(&compete[0], 1),
                                               std::span(&comp_res[0], 1));
    ASSERT_TRUE(retry) << retry.error().detail;
    ASSERT_TRUE(static_cast<bool>(prov_a));
    prov_a.release();
  }

  // Real partial refusal cleanup (handoff pool): release handoffs[3] so
  // exactly 1 of 4 handoff slots is free, submit a 2-row final prefill chunk
  // competing for 2 handoff slots, verify atomic rollback and immediate 1-row
  // retry success.
  handoffs[3].release();
  {
    HandoffRowLease prov_h0;
    HandoffRowLease prov_h1;
    std::array<PredictionPrefillRow, 2> compete_pre = {pre_rows[2],
                                                       pre_rows[3]};
    compete_pre[0].handoff_out = &prov_h0;
    compete_pre[1].handoff_out = &prov_h1;
    std::array<PredictionRowResult, 2> comp_pre_res{};
    auto refused = pm.runner->prefill_chunk(compete_pre, comp_pre_res);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::kBusy);
    EXPECT_FALSE(static_cast<bool>(prov_h0));
    EXPECT_FALSE(static_cast<bool>(prov_h1));

    auto retry = pm.runner->prefill_chunk(std::span(&compete_pre[1], 1),
                                          std::span(&comp_pre_res[1], 1));
    ASSERT_TRUE(retry) << retry.error().detail;
    ASSERT_TRUE(static_cast<bool>(prov_h1));
    handoffs[3] = std::move(prov_h1);
  }

  // Trust-boundary invalid-argument refusal leaves live leases intact.
  {
    PredictionSampleRow bad_both{};
    bad_both.handoff_row = &handoffs[0];
    bad_both.retained_logits = &ret0;
    bad_both.sampling = make_greedy();
    PredictionRowResult br{};
    auto r = pm.runner->project_and_sample(std::span(&bad_both, 1),
                                           std::span(&br, 1));
    EXPECT_FALSE(r);
    EXPECT_EQ(r.error().code, ErrorCode::kInvalidArgument);

    PredictionSampleRow bad_pol{};
    bad_pol.retained_logits = &ret0;
    bad_pol.sampling = make_policy({.temperature = 0.5F,
                                    .top_k = 0U,
                                    .top_p = 0.0F,
                                    .seed = 1ULL,
                                    .generation_index = 0ULL});
    auto r2 = pm.runner->project_and_sample(std::span(&bad_pol, 1),
                                            std::span(&br, 1));
    EXPECT_FALSE(r2);
    EXPECT_EQ(r2.error().code, ErrorCode::kInvalidArgument);
  }

  // Each accepted submission publishes its own result and completion.
  {
    struct Waiter {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      bool ok = false;
      static void on_done(void* raw, const Result<void>& st) noexcept {
        auto* w = static_cast<Waiter*>(raw);
        const std::scoped_lock lk(w->mu);
        w->ok = st.has_value();
        w->done = true;
        w->cv.notify_one();
      }
      bool wait() {
        std::unique_lock lk(mu);
        cv.wait(lk, [this] { return done; });
        return ok;
      }
    };
    Waiter first;
    Waiter second;
    PredictionSampleRow async_a{.turn_id = 100,
                                .slot_index = 0,
                                .retained_logits = &ret0,
                                .sampling = pols[0]};
    PredictionSampleRow async_b{.turn_id = 102,
                                .slot_index = 2,
                                .handoff_row = &handoffs[2],
                                .sampling = pols[2]};
    PredictionRowResult out_a{};
    PredictionRowResult out_b{};
    ASSERT_TRUE(pm.runner->submit_project_and_sample(std::span(&async_a, 1),
                                                     std::span(&out_a, 1),
                                                     &Waiter::on_done, &first));
    auto accepted = pm.runner->submit_project_and_sample(
        std::span(&async_b, 1), std::span(&out_b, 1), &Waiter::on_done,
        &second);
    // Drain the first submission even if the second was refused.
    EXPECT_TRUE(first.wait());
    ASSERT_TRUE(accepted) << accepted.error().detail;
    EXPECT_TRUE(second.wait());
    EXPECT_EQ(out_a.selected_token_id, fwd_res[0].selected_token_id);
    EXPECT_EQ(out_b.selected_token_id, fwd_res[2].selected_token_id);
  }

  // Capture a baseline decode prediction before teardown for reopen parity.
  PredictionDecodeRow dec0{};
  dec0.turn_id = 100;
  dec0.slot_index = 0;
  dec0.backing_id = 1000;
  dec0.start_position = prompts[0].size();
  dec0.input_token = fwd_res[0].selected_token_id;
  dec0.page_table = pages[0];
  dec0.sampling = make_greedy();
  PredictionRowResult dec0_res{};
  ASSERT_TRUE(
      pm.runner->decode_step(std::span(&dec0, 1), std::span(&dec0_res, 1)));
  const std::uint32_t expected_first = fwd_res[0].selected_token_id;
  const std::uint32_t expected_decode = dec0_res.selected_token_id;
  const std::string orig_plan_id = pm.plan_id;

  // Release all leases and teardown before testing compatible & incompatible
  // reopen with local rebuild disabled.
  ret0.release();
  for (auto& h : handoffs) {
    h.release();
  }
  pm.runner.reset();
  pm.prepared.reset();

  // Compatible reopen without rebuild produces identical first and decode
  // predictions.
  auto pm_reopen = prepare_full_model(fx, opts,
                                      {.workers = 4,
                                       .batch_tokens = 64,
                                       .reopen_existing = true,
                                       .tokenizer = nullptr});
  EXPECT_EQ(pm_reopen.plan_id, orig_plan_id);
  HandoffRowLease reopen_h;
  PredictionPrefillRow reopen_pre = pre_rows[0];
  reopen_pre.handoff_out = &reopen_h;
  PredictionRowResult reopen_pre_res{};
  ASSERT_TRUE(pm_reopen.runner->prefill_chunk(std::span(&reopen_pre, 1),
                                              std::span(&reopen_pre_res, 1)));
  PredictionSampleRow reopen_samp{.turn_id = 100,
                                  .slot_index = 0,
                                  .handoff_row = &reopen_h,
                                  .sampling = make_greedy()};
  PredictionRowResult reopen_samp_res{};
  ASSERT_TRUE(pm_reopen.runner->project_and_sample(
      std::span(&reopen_samp, 1), std::span(&reopen_samp_res, 1)));
  EXPECT_EQ(reopen_samp_res.selected_token_id, expected_first);
  PredictionRowResult reopen_dec_res{};
  ASSERT_TRUE(pm_reopen.runner->decode_step(std::span(&dec0, 1),
                                            std::span(&reopen_dec_res, 1)));
  EXPECT_EQ(reopen_dec_res.selected_token_id, expected_decode);
  reopen_h.release();
  pm_reopen.runner.reset();
  pm_reopen.prepared.reset();

  // Actual incompatible reopen refusals when changing sampling or output norm
  // mode with rebuild disabled.
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  {
    MetalExecutionOptions incompat_samp = opts;
    incompat_samp.execution_scope = ExecutionScope::kFullModel;
    incompat_samp.sampling_kernel_mode = SamplingKernelMode::kGeneralOnly;
    ExecutionRegistry reg;
    reg.add(make_metal_execution(incompat_samp));
    auto loaded = runtime::load_active_configuration(
        fx.store, fx.model, *dev, reg, /*allow_local_rebuild=*/false);
    EXPECT_FALSE(loaded);
  }
  {
    MetalExecutionOptions incompat_norm = opts;
    incompat_norm.execution_scope = ExecutionScope::kFullModel;
    incompat_norm.output_norm_mode = OutputNormMode::kFusedFinalResidualRmsNorm;
    ExecutionRegistry reg;
    reg.add(make_metal_execution(incompat_norm));
    auto loaded = runtime::load_active_configuration(
        fx.store, fx.model, *dev, reg, /*allow_local_rebuild=*/false);
    EXPECT_FALSE(loaded);
  }
}

// Contract: Model-wide lease authority stays alive through the last RAII lease
// and GPU reader even after the producing MetalPredictionRunner is destroyed;
// releasing a held HandoffRowLease or RetainedLogitsLease restores capacity
// under both destruction orders without leaking slots.
TEST(MetalOutputSamplingGpuTest, ShutdownOrderingAndLeaseOutlivesRunner) {
  auto fx = build_synthetic_attention_fixture(make_untied_small_spec());

  MetalExecutionOptions opts{};
  opts.enable_retained_logits = true;
  opts.max_retained_logits_slots = 1;
  auto pm = prepare_full_model(
      fx, opts, {.workers = 1, .batch_tokens = 32, .tokenizer = nullptr});
  ASSERT_EQ(pm.runner->retained_logits_capacity(), 1U);

  const std::array<std::uint32_t, 4> toks = {5, 17, 42, 13};
  const std::array<std::uint32_t, 2> pages = {0, 1};
  auto run_prefill = [&](MetalPredictionRunner& runner, HandoffRowLease& h) {
    PredictionPrefillRow row{};
    row.turn_id = 1;
    row.backing_id = 100;
    row.valid_tokens = 4;
    row.is_final_chunk = true;
    row.input_tokens = toks;
    row.page_table = pages;
    row.page_table_version = 1;
    row.handoff_out = &h;
    PredictionRowResult out{};
    return runner.prefill_chunk(std::span(&row, 1), std::span(&out, 1));
  };
  auto run_sample = [&](MetalPredictionRunner& runner, const HandoffRowLease& h,
                        RetainedLogitsLease& r,
                        std::uint32_t* out_id = nullptr) {
    PredictionSampleRow row{};
    row.turn_id = 1;
    row.handoff_row = &h;
    row.sampling = make_greedy();
    row.retain_logits_out = &r;
    PredictionRowResult out{};
    auto st = runner.project_and_sample(std::span(&row, 1), std::span(&out, 1));
    if (st && out_id != nullptr) {
      *out_id = out.selected_token_id;
    }
    return st;
  };
  auto replace_runner = [&]() {
    pm.runner.reset();
    auto created = MetalPredictionRunner::create(pm.prepared);
    ASSERT_TRUE(created) << created.error().detail;
    pm.runner = std::move(*created);
  };

  // 1. Release before runner destruction restores capacity cleanly.
  {
    HandoffRowLease h;
    RetainedLogitsLease r;
    ASSERT_TRUE(run_prefill(*pm.runner, h));
    ASSERT_TRUE(run_sample(*pm.runner, h, r));
    h.release();
    r.release();
    replace_runner();
    ASSERT_TRUE(run_prefill(*pm.runner, h));
    ASSERT_TRUE(run_sample(*pm.runner, h, r));
  }

  // 2. RetainedLogitsLease outlives runner destruction: slot remains occupied
  //    while held, can be replayed on the replacement runner, and frees on
  //    release so a new retention succeeds.
  {
    HandoffRowLease h;
    RetainedLogitsLease r;
    std::uint32_t expected_id = 0;
    ASSERT_TRUE(run_prefill(*pm.runner, h));
    ASSERT_TRUE(run_sample(*pm.runner, h, r, &expected_id));
    h.release();

    replace_runner();
    ASSERT_TRUE(run_prefill(*pm.runner, h));

    // Sole retained slot is still owned by `r` -> must refuse.
    RetainedLogitsLease r2;
    auto blocked = run_sample(*pm.runner, h, r2);
    ASSERT_FALSE(blocked);
    EXPECT_EQ(blocked.error().code, ErrorCode::kResourceExhausted);
    EXPECT_FALSE(static_cast<bool>(r2));

    // Replay `r` on the replacement runner -> matches original token ID.
    PredictionSampleRow replay{};
    replay.turn_id = 1;
    replay.retained_logits = &r;
    replay.sampling = make_greedy();
    PredictionRowResult replay_res{};
    ASSERT_TRUE(pm.runner->project_and_sample(std::span(&replay, 1),
                                              std::span(&replay_res, 1)));
    EXPECT_EQ(replay_res.selected_token_id, expected_id);

    // Release `r` -> replacement runner immediately acquires the freed slot.
    r.release();
    ASSERT_TRUE(run_sample(*pm.runner, h, r2));
    ASSERT_TRUE(static_cast<bool>(r2));
  }

  // 3. HandoffRowLease outlives runner destruction: slot remains occupied while
  //    held and frees on release so a new prefill succeeds.
  {
    HandoffRowLease h;
    ASSERT_TRUE(run_prefill(*pm.runner, h));
    replace_runner();

    HandoffRowLease h2;
    auto blocked = run_prefill(*pm.runner, h2);
    ASSERT_FALSE(blocked);
    EXPECT_EQ(blocked.error().code, ErrorCode::kBusy);
    EXPECT_FALSE(static_cast<bool>(h2));

    h.release();
    ASSERT_TRUE(run_prefill(*pm.runner, h2));
    ASSERT_TRUE(static_cast<bool>(h2));
  }

  // 4. Leases outliving both the runner and caller's PreparedModel reference
  //    release cleanly on destruction.
  {
    HandoffRowLease h;
    RetainedLogitsLease r;
    ASSERT_TRUE(run_prefill(*pm.runner, h));
    ASSERT_TRUE(run_sample(*pm.runner, h, r));
    pm.runner.reset();
    pm.prepared.reset();
    // `r` and `h` destruct here after both runner and caller's PreparedModel
    // shared_ptr have been dropped.
  }
}

// Contract: Shared PreparedModel ownership prevents cross-client overwrites
// between MetalPredictionRunner and InferenceEngine in both acquisition orders
// before any conflicting write occurs, while preserving single-client
// isolation where live reader leases survive an unrelated request.
TEST(MetalOutputSamplingGpuTest,
     OwnershipIsolationAcrossRunnerAndEngineBothOrders) {
  auto fx = build_synthetic_attention_fixture(make_tied_tokenizer_spec());
  fx.model.generation_defaults.do_sample = true;
  fx.model.generation_defaults.temperature = 0.6;
  fx.model.generation_defaults.top_k = 20;
  fx.model.generation_defaults.top_p = 0.95;

  auto tok = tokenizer::PreparedTokenizer::load(fx.store, fx.model);
  ASSERT_TRUE(tok) << tok.error().detail;

  MetalExecutionOptions mopts{};
  mopts.execution_scope = ExecutionScope::kFullModel;
  mopts.enable_retained_logits = true;
  mopts.max_retained_logits_slots = 1;
  auto pm = prepare_full_model(fx, mopts,
                               {.workers = 2,
                                .batch_tokens = 32,
                                .context_tokens = 256,
                                .reopen_existing = false,
                                .create_runner = true,
                                .tokenizer = *tok});
  ASSERT_EQ(pm.runner->retained_logits_capacity(), 1U);

  auto make_engine = [&]() {
    auto exec = create_metal_batch_executor(pm.prepared);
    if (!exec) {
      return Result<std::shared_ptr<inference::InferenceEngine>>(
          std::unexpected(exec.error()));
    }
    auto cache_pool = std::make_shared<inference::SequenceCachePool>(8);
    inference::EngineConfig ecfg{};
    ecfg.model = fx.model;
    ecfg.tokenizer = *tok;
    ecfg.prepared_model = pm.prepared;
    ecfg.cache_pool = cache_pool;
    ecfg.batch_executor = *exec;
    return inference::InferenceEngine::create(std::move(ecfg));
  };

  // Hold both a handoff lease and a retained-logits lease on prompt 1.
  HandoffRowLease h1;
  RetainedLogitsLease l1;
  const std::array<std::uint32_t, 4> ids1 = {17, 18, 19, 20};
  const std::array<std::uint32_t, 2> pages1 = {3, 4};
  PredictionPrefillRow pre1{};
  pre1.turn_id = 42;
  pre1.slot_index = 0;
  pre1.backing_id = 456;
  pre1.valid_tokens = 4;
  pre1.is_final_chunk = true;
  pre1.input_tokens = ids1;
  pre1.page_table = pages1;
  pre1.page_table_version = 1;
  pre1.handoff_out = &h1;
  PredictionRowResult out{};
  ASSERT_TRUE(
      pm.runner->prefill_chunk(std::span(&pre1, 1), std::span(&out, 1)));

  PredictionSampleRow orig1{};
  orig1.turn_id = 42;
  orig1.slot_index = 0;
  orig1.handoff_row = &h1;
  orig1.sampling = make_greedy();
  orig1.retain_logits_out = &l1;
  ASSERT_TRUE(
      pm.runner->project_and_sample(std::span(&orig1, 1), std::span(&out, 1)));
  ASSERT_TRUE(static_cast<bool>(l1));
  const std::uint32_t expected1 = out.selected_token_id;

  // Single-client isolation: run an unrelated prompt 2 on the same runner while
  // h1 and l1 stay live; prompt 1's held retained logits and handoff remain
  // immutable.
  {
    HandoffRowLease h2;
    const std::array<std::uint32_t, 4> ids2 = {90, 91, 92, 93};
    const std::array<std::uint32_t, 2> pages2 = {5, 6};
    PredictionPrefillRow pre2{};
    pre2.turn_id = 99;
    pre2.slot_index = 1;
    pre2.backing_id = 789;
    pre2.valid_tokens = 4;
    pre2.is_final_chunk = true;
    pre2.input_tokens = ids2;
    pre2.page_table = pages2;
    pre2.page_table_version = 1;
    pre2.handoff_out = &h2;
    PredictionRowResult out2{};
    ASSERT_TRUE(
        pm.runner->prefill_chunk(std::span(&pre2, 1), std::span(&out2, 1)));
    PredictionSampleRow s2{};
    s2.turn_id = 99;
    s2.slot_index = 1;
    s2.handoff_row = &h2;
    s2.sampling = make_greedy();
    ASSERT_TRUE(
        pm.runner->project_and_sample(std::span(&s2, 1), std::span(&out2, 1)));
    h2.release();
  }

  // Acquisition Order 1: Runner holds live leases -> InferenceEngine::create
  // MUST refuse with kBusy before writing (including after runner destruction
  // while leases remain live).
  {
    auto blocked_engine = make_engine();
    ASSERT_FALSE(blocked_engine);
    EXPECT_EQ(blocked_engine.error().code, ErrorCode::kBusy);

    pm.runner.reset();
    auto blocked_after_runner_destroy = make_engine();
    ASSERT_FALSE(blocked_after_runner_destroy);
    EXPECT_EQ(blocked_after_runner_destroy.error().code, ErrorCode::kBusy);

    auto recreated = MetalPredictionRunner::create(pm.prepared);
    ASSERT_TRUE(recreated) << recreated.error().detail;
    pm.runner = std::move(*recreated);
  }

  // Verify held retained logits and handoff remained untouched.
  PredictionSampleRow replay1{};
  replay1.turn_id = 42;
  replay1.retained_logits = &l1;
  replay1.sampling = make_greedy();
  ASSERT_TRUE(pm.runner->project_and_sample(std::span(&replay1, 1),
                                            std::span(&out, 1)));
  EXPECT_EQ(out.selected_token_id, expected1);

  orig1.retain_logits_out = nullptr;
  ASSERT_TRUE(
      pm.runner->project_and_sample(std::span(&orig1, 1), std::span(&out, 1)));
  EXPECT_EQ(out.selected_token_id, expected1);

  // Release runner leases -> keep `pm.runner` idle; InferenceEngine now binds!
  h1.release();
  l1.release();
  auto engine = make_engine();
  ASSERT_TRUE(engine) << engine.error().detail;

  // Acquisition Order 2: InferenceEngine is bound -> creating a new runner OR
  // submitting through an existing idle runner MUST refuse with kBusy before
  // touching GPU backing.
  {
    auto blocked_runner = MetalPredictionRunner::create(pm.prepared);
    ASSERT_FALSE(blocked_runner);
    EXPECT_EQ(blocked_runner.error().code, ErrorCode::kBusy);

    HandoffRowLease blocked_h;
    pre1.handoff_out = &blocked_h;
    auto blocked_sub =
        pm.runner->prefill_chunk(std::span(&pre1, 1), std::span(&out, 1));
    ASSERT_FALSE(blocked_sub);
    EXPECT_EQ(blocked_sub.error().code, ErrorCode::kBusy);
    EXPECT_FALSE(static_cast<bool>(blocked_h));
  }

  // Engine continues serving cleanly while runner is blocked.
  {
    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    tokenizer::PromptMessage msg{};
    msg.role = tokenizer::MessageRole::kUser;
    msg.content = "hello";
    inference::GenerationOptions g{};
    g.max_output_tokens = 3;
    g.sampling.temperature = 0.0F;
    auto req = (*sess)->submit(msg, g);
    ASSERT_TRUE(req) << req.error().detail;
    const auto& fin = req->wait();
    EXPECT_TRUE(fin.finish_reason == inference::FinishReason::kTokenLimit ||
                fin.finish_reason == inference::FinishReason::kEosToken);
    EXPECT_GE(fin.generated_token_ids.size(), 1U);
  }

  // Destroy engine -> runner can immediately execute again on the same model.
  engine->reset();
  HandoffRowLease after_h;
  pre1.handoff_out = &after_h;
  ASSERT_TRUE(
      pm.runner->prefill_chunk(std::span(&pre1, 1), std::span(&out, 1)));
  ASSERT_TRUE(static_cast<bool>(after_h));
}

// Contract: Real InferenceEngine + HostScheduler + MetalBatchExecutor
// (`ExecutionScope::kFullModel`) executes multi-turn generation on the GPU
// with sampling overrides, resumes Turn 2 from Turn 1's committed private KV
// cache, and leaves Turn 1's processed position unchanged by the final stopped
// sampled token ID.
TEST(MetalOutputSamplingGpuTest,
     RealInferenceEngineMultiTurnContinuationAndProcessedPosition) {
  auto fx = build_synthetic_attention_fixture(make_tied_tokenizer_spec());
  fx.model.generation_defaults.do_sample = true;
  fx.model.generation_defaults.temperature = 0.6;
  fx.model.generation_defaults.top_k = 20;
  fx.model.generation_defaults.top_p = 0.95;

  auto tok = tokenizer::PreparedTokenizer::load(fx.store, fx.model);
  ASSERT_TRUE(tok) << tok.error().detail;

  MetalExecutionOptions mopts{};
  mopts.execution_scope = ExecutionScope::kFullModel;
  mopts.enable_retained_logits = true;
  auto pm = prepare_full_model(fx, mopts,
                               {.workers = 2,
                                .batch_tokens = 32,
                                .context_tokens = 256,
                                .reopen_existing = false,
                                .create_runner = false,
                                .tokenizer = *tok});

  auto exec = create_metal_batch_executor(pm.prepared);
  ASSERT_TRUE(exec) << exec.error().detail;

  auto cache_pool = std::make_shared<inference::SequenceCachePool>(8);
  inference::EngineConfig ecfg{};
  ecfg.model = fx.model;
  ecfg.tokenizer = *tok;
  ecfg.prepared_model = pm.prepared;
  ecfg.cache_pool = cache_pool;
  ecfg.batch_executor = *exec;
  auto engine = inference::InferenceEngine::create(std::move(ecfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess) << sess.error().detail;

  // Turn 1: greedy, up to 4 output tokens.
  tokenizer::PromptMessage msg1{};
  msg1.role = tokenizer::MessageRole::kUser;
  msg1.content = "hello";
  inference::GenerationOptions g1{};
  g1.max_output_tokens = 4;
  g1.sampling.temperature = 0.0F;
  auto r1 = (*sess)->submit(msg1, g1);
  ASSERT_TRUE(r1) << r1.error().detail;
  const auto& fin1 = r1->wait();
  EXPECT_TRUE(fin1.finish_reason == inference::FinishReason::kTokenLimit ||
              fin1.finish_reason == inference::FinishReason::kEosToken);
  EXPECT_TRUE(fin1.turn_committed);
  ASSERT_GE(fin1.generated_token_ids.size(), 1U);
  EXPECT_TRUE(fin1.resume_plan.full_recompute);
  EXPECT_EQ(cache_pool->live_count(), 1U);

  const std::uint64_t expected_processed_after_turn1 =
      static_cast<std::uint64_t>(fin1.prompt_tokens) +
      static_cast<std::uint64_t>(fin1.generated_token_ids.size() - 1U);
  // Stopping after selection must leave Turn 1's committed processed position
  // unchanged by the final unconsumed sampled token ID.
  EXPECT_EQ(cache_pool->live_tokens(), expected_processed_after_turn1);

  // Turn 2 on the same session: seeded sampling overrides must resume from
  // Turn 1's committed private KV state across the shared prompt prefix and
  // commit Turn 2's own processed position excluding its final sampled token.
  tokenizer::PromptMessage msg2{};
  msg2.role = tokenizer::MessageRole::kUser;
  msg2.content = "continue";
  inference::GenerationOptions g2{};
  g2.max_output_tokens = 4;
  g2.sampling.temperature = 0.6F;
  g2.sampling.top_k = 20U;
  g2.sampling.top_p = 0.95F;
  g2.sampling.seed = 0xCAFEBABEULL;
  auto r2 = (*sess)->submit(msg2, g2);
  ASSERT_TRUE(r2) << r2.error().detail;
  const auto& fin2 = r2->wait();
  EXPECT_TRUE(fin2.finish_reason == inference::FinishReason::kTokenLimit ||
              fin2.finish_reason == inference::FinishReason::kEosToken);
  EXPECT_TRUE(fin2.turn_committed);
  ASSERT_GE(fin2.generated_token_ids.size(), 1U);
  EXPECT_FALSE(fin2.resume_plan.full_recompute);
  EXPECT_GE(fin2.resume_plan.resume_position,
            static_cast<std::uint64_t>(fin1.prompt_tokens));
  EXPECT_LE(fin2.resume_plan.resume_position, expected_processed_after_turn1);
  EXPECT_EQ(cache_pool->live_count(), 1U);
  const std::uint64_t expected_processed_after_turn2 =
      static_cast<std::uint64_t>(fin2.prompt_tokens) +
      static_cast<std::uint64_t>(fin2.generated_token_ids.size() - 1U);
  EXPECT_EQ(cache_pool->live_tokens(), expected_processed_after_turn2);
}

// Contract: On the real Metal 4 GPU path (`InferenceEngine` + `HostScheduler`
// + `MetalBatchExecutor` on a single-worker `PreparedModel`), one-step decode
// lookahead actually accepts and completes dependent Metal submissions with
// distinct live page-table views, full producer selected-ID lease retention,
// disjoint writable scratch leases, monotonic generation coordinates, exact
// serial parity across greedy and seeded stochastic sampling, committed KV
// cache reuse, survival across concurrent creation of a second executor on the
// same `PreparedModel`, explicit 16-way split-KV budget fallback + reopen, and
// clean `kUnsupported` refusal on non-lookahead plans.
TEST(MetalOutputSamplingGpuTest,
     DecodeLookaheadSerialParityStopReuseAndExecutorContracts) {
  auto spec = make_tied_tokenizer_spec();
  spec.vocab = 261;  // Match minimal_qwen3_tokenizer_json defined token count.
  auto fx = build_synthetic_attention_fixture(spec);
  auto tok = tokenizer::PreparedTokenizer::load(fx.store, fx.model);
  ASSERT_TRUE(tok) << tok.error().detail;

  MetalExecutionOptions mopts{};
  mopts.execution_scope = ExecutionScope::kFullModel;
  mopts.enable_retained_logits = true;
  mopts.enable_decode_lookahead = true;
  // Single logical worker: lookahead must overlap two submissions without
  // increasing worker count.
  auto pm = prepare_full_model(fx, mopts,
                               {.workers = 1,
                                .batch_tokens = 32,
                                .context_tokens = 256,
                                .reopen_existing = false,
                                .create_runner = false,
                                .tokenizer = *tok});
  ASSERT_TRUE(pm.prepared->plan().decode_lookahead().enabled);
  EXPECT_EQ(pm.prepared->plan().max_sequences(), 1U);
  EXPECT_EQ(pm.prepared->plan().decode_lookahead().max_lead_steps, 1U);
  EXPECT_GE(pm.prepared->plan().decode_lookahead().selected_id_slots, 3U);
  EXPECT_GE(
      pm.prepared->plan().decode_lookahead().page_table_views_per_sequence, 2U);

  // Reopening the persisted active configuration from disk must preserve the
  // DecodeLookaheadPlan and plan ID without rebuilding.
  auto pm_reopened = prepare_full_model(fx, mopts,
                                        {.workers = 1,
                                         .batch_tokens = 32,
                                         .context_tokens = 256,
                                         .reopen_existing = true,
                                         .create_runner = false,
                                         .tokenizer = *tok});
  EXPECT_EQ(pm_reopened.plan_id, pm.plan_id);
  EXPECT_EQ(pm_reopened.prepared->plan().decode_lookahead(),
            pm.prepared->plan().decode_lookahead());

  // Public forwarding adapter around the real MetalBatchExecutor that observes
  // actual accepted lookahead dependencies, distinct live views, complete
  // producer lease membership, writable disjointness, and optional
  // non-blocking deferral of one lookahead successor.
  struct ProbeState {
    struct DecodeRecord {
      std::uint32_t slot_index = 0;
      std::uint32_t page_table_view = 0;
      std::vector<inference::BatchScratchLease> leases;
    };
    struct PendingSubmission {
      inference::BatchSubmission submission{};
      inference::BatchCompletion completion;
      std::uint64_t producer_gen_index = 0;
      bool present = false;
      bool forwarding = false;
    };
    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::uint64_t, DecodeRecord> seen_decodes;
    std::uint32_t lookahead_submitted = 0;
    bool all_producer_leases_listed = true;
    bool all_views_distinct = true;
    bool all_writable_leases_disjoint = true;
    std::vector<std::uint64_t> decode_gen_indices;

    // Optional non-blocking deferral: when enabled, accepts one matching
    // lookahead successor locally so the coordinator stays free to publish the
    // producer's output before the test forwards the deferred submission.
    bool defer_matching_lookahead = false;
    std::vector<bool> defer_eligible_producer_gen;
    PendingSubmission deferred;
  };

  class ObservingForwardExecutor final : public inference::BatchExecutor {
   public:
    ObservingForwardExecutor(
        std::shared_ptr<const inference::BatchExecutor> inner,
        std::shared_ptr<ProbeState> state)
        : inner_(std::move(inner)), state_(std::move(state)) {}

    inference::BatchCapabilities capabilities() const override {
      return inner_->capabilities();
    }

    Result<void> submit_batch(
        const inference::BatchSubmission& submission,
        inference::BatchCompletion&& completion) const override {
      const bool is_decode =
          (submission.phase == runtime::ExecutionPhase::kDecode &&
           submission.rows.size() == 1U);
      const bool is_lookahead =
          is_decode && submission.rows[0].lookahead_input.has_value();

      auto leases_overlap = [](const inference::BatchScratchLease& a,
                               const inference::BatchScratchLease& b) {
        if (a.target != b.target || a.arena_id != b.arena_id) {
          return false;
        }
        const std::uint64_t a_end = a.offset + a.size_bytes;
        const std::uint64_t b_end = b.offset + b.size_bytes;
        return a.offset < b_end && b.offset < a_end;
      };

      if (is_decode) {
        const inference::BatchRow& row = submission.rows[0];
        std::unique_lock lock(state_->mutex);
        // Do not let a subsequent lookahead overtake a still-deferred
        // predecessor; transient refusal keeps the deferred predecessor intact.
        if (state_->deferred.present && is_lookahead) {
          Error err{};
          err.stage = Stage::kInference;
          err.code = ErrorCode::kBusy;
          err.retryability = Retryability::kTransient;
          err.detail = "deferred lookahead predecessor pending";
          return std::unexpected(std::move(err));
        }

        state_->decode_gen_indices.push_back(row.sampling.generation_index);
        if (row.lookahead_input.has_value()) {
          const inference::DecodeLookaheadInput& li = *row.lookahead_input;
          bool found_exact_lease = false;
          for (const auto& s : submission.scratch_leases) {
            if (s == li.selected_id_lease) {
              found_exact_lease = true;
              break;
            }
          }
          if (!found_exact_lease) {
            state_->all_producer_leases_listed = false;
          }
          if (const auto it =
                  state_->seen_decodes.find(li.producer_submission_id);
              it != state_->seen_decodes.end()) {
            if (row.page_table_view == it->second.page_table_view) {
              state_->all_views_distinct = false;
            }
            for (const auto& sl : submission.scratch_leases) {
              if (sl == li.selected_id_lease) {
                continue;  // Exempt only the exact producer read lease.
              }
              for (const auto& pl : it->second.leases) {
                if (leases_overlap(sl, pl)) {
                  state_->all_writable_leases_disjoint = false;
                }
              }
            }
          }
        }

        state_->seen_decodes[submission.submission_id] =
            ProbeState::DecodeRecord{
                .slot_index = row.slot_index,
                .page_table_view = row.page_table_view,
                .leases = {submission.scratch_leases.begin(),
                           submission.scratch_leases.end()},
            };

        if (is_lookahead && state_->defer_matching_lookahead &&
            !state_->deferred.present &&
            row.sampling.generation_index >= 2ULL) {
          const std::size_t prod_gen =
              static_cast<std::size_t>(row.sampling.generation_index - 1ULL);
          if (prod_gen < state_->defer_eligible_producer_gen.size() &&
              state_->defer_eligible_producer_gen[prod_gen]) {
            state_->defer_matching_lookahead = false;
            state_->deferred.submission = submission;
            state_->deferred.completion = std::move(completion);
            state_->deferred.producer_gen_index = prod_gen;
            state_->deferred.present = true;
            state_->cv.notify_all();
            return {};
          }
        }
      }

      auto ok = inner_->submit_batch(submission, std::move(completion));
      if (ok && is_lookahead) {
        const std::scoped_lock lk(state_->mutex);
        ++state_->lookahead_submitted;
      }
      return ok;
    }

    Result<void> forward_deferred() const {
      inference::BatchSubmission sub{};
      inference::BatchCompletion comp;
      {
        const std::scoped_lock lk(state_->mutex);
        if (!state_->deferred.present || state_->deferred.forwarding) {
          Error err{};
          err.stage = Stage::kInference;
          err.code = ErrorCode::kInconsistent;
          err.detail = "no deferred lookahead submission present";
          return std::unexpected(std::move(err));
        }
        sub = state_->deferred.submission;
        comp = std::move(state_->deferred.completion);
        state_->deferred.forwarding = true;
      }
      auto ok = inner_->submit_batch(sub, std::move(comp));
      {
        const std::scoped_lock lk(state_->mutex);
        state_->deferred.present = false;
        state_->deferred.forwarding = false;
        if (ok) {
          ++state_->lookahead_submitted;
        }
      }
      return ok;
    }

    void abort_deferred() const noexcept {
      inference::BatchCompletion comp;
      {
        const std::scoped_lock lk(state_->mutex);
        state_->defer_matching_lookahead = false;
        if (!state_->deferred.present || state_->deferred.forwarding) {
          return;
        }
        comp = std::move(state_->deferred.completion);
        state_->deferred.present = false;
      }
      if (static_cast<bool>(comp)) {
        comp.complete(inference::BatchCompletionStatus{
            .ok = false,
            .error_code = ErrorCode::kCancelled,
            .retryability = Retryability::kTransient,
            .detail = "test unwind aborted deferred submission",
            .fallback_eligible = false});
      }
    }

   private:
    std::shared_ptr<const inference::BatchExecutor> inner_;
    std::shared_ptr<ProbeState> state_;
  };

  struct TwoTurnRequest {
    const models::ResolvedModel* model = nullptr;
    std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
    std::shared_ptr<const PreparedModel> prepared;
    bool enable_lookahead = false;
    inference::SamplingOptions sampling{};
    std::uint32_t turn1_tokens = 0;
    std::uint32_t turn2_tokens = 0;
    bool expect_turn2_kv_reuse = false;
  };
  struct TwoTurnResult {
    std::vector<std::uint32_t> t1;
    std::vector<std::uint32_t> t2;
    std::uint64_t live_t1 = 0;
    std::uint64_t live_t2 = 0;
    std::uint64_t resume_pos_t2 = 0;
    std::shared_ptr<ProbeState> probe;
  };
  auto run_two_turns = [&](const TwoTurnRequest& spec_req) {
    TwoTurnResult out{};
    out.probe = std::make_shared<ProbeState>();
    MetalExecutorOptions ex_opts{};
    ex_opts.enable_decode_lookahead = spec_req.enable_lookahead;
    auto real_exec = create_metal_batch_executor(spec_req.prepared, ex_opts);
    EXPECT_TRUE(real_exec) << (real_exec ? "" : real_exec.error().detail);
    if (!real_exec) {
      return out;
    }
    EXPECT_EQ((*real_exec)->capabilities().supports_decode_lookahead,
              spec_req.enable_lookahead);
    EXPECT_GE((*real_exec)->capabilities().page_table_views_per_sequence, 2U);

    auto adapter =
        std::make_shared<ObservingForwardExecutor>(*real_exec, out.probe);

    auto pool = std::make_shared<inference::SequenceCachePool>(8);
    inference::EngineConfig ecfg{};
    ecfg.model = spec_req.model != nullptr ? *spec_req.model : fx.model;
    ecfg.tokenizer = spec_req.tokenizer ? spec_req.tokenizer : *tok;
    ecfg.prepared_model = spec_req.prepared;
    ecfg.cache_pool = pool;
    ecfg.batch_executor = adapter;
    auto engine = inference::InferenceEngine::create(std::move(ecfg));
    EXPECT_TRUE(engine) << (engine ? "" : engine.error().detail);
    if (!engine) {
      return out;
    }

    auto sess = (*engine)->open_session({});
    EXPECT_TRUE(sess) << (sess ? "" : sess.error().detail);
    if (!sess) {
      return out;
    }

    tokenizer::PromptMessage msg1{};
    msg1.role = tokenizer::MessageRole::kUser;
    msg1.content = "hello world";
    inference::GenerationOptions g1{};
    g1.max_output_tokens = spec_req.turn1_tokens;
    g1.sampling = spec_req.sampling;
    auto r1 = (*sess)->submit(msg1, g1);
    EXPECT_TRUE(r1) << (r1 ? "" : r1.error().detail);
    if (!r1) {
      return out;
    }
    const auto& fin1 = r1->wait();
    EXPECT_TRUE(fin1.finish_reason == inference::FinishReason::kTokenLimit ||
                fin1.finish_reason == inference::FinishReason::kEosToken)
        << "turn1 err=" << fin1.error_detail;
    EXPECT_TRUE(fin1.turn_committed);
    out.t1.assign(fin1.generated_token_ids.begin(),
                  fin1.generated_token_ids.end());
    out.live_t1 = pool->live_tokens();

    tokenizer::PromptMessage msg2{};
    msg2.role = tokenizer::MessageRole::kUser;
    msg2.content = "follow up";
    inference::GenerationOptions g2{};
    g2.max_output_tokens = spec_req.turn2_tokens;
    g2.sampling = spec_req.sampling;
    auto r2 = (*sess)->submit(msg2, g2);
    EXPECT_TRUE(r2) << (r2 ? "" : r2.error().detail);
    if (!r2) {
      return out;
    }
    const auto& fin2 = r2->wait();
    EXPECT_TRUE(fin2.finish_reason == inference::FinishReason::kTokenLimit ||
                fin2.finish_reason == inference::FinishReason::kEosToken)
        << "turn2 err=" << fin2.error_detail;
    EXPECT_TRUE(fin2.turn_committed);
    if (spec_req.expect_turn2_kv_reuse) {
      EXPECT_FALSE(fin2.resume_plan.full_recompute);
      EXPECT_GT(fin2.resume_plan.resume_position, 0U);
    }
    out.resume_pos_t2 = fin2.resume_plan.resume_position;
    out.t2.assign(fin2.generated_token_ids.begin(),
                  fin2.generated_token_ids.end());
    out.live_t2 = pool->live_tokens();
    return out;
  };

  // 1. Greedy parity crossing KV page boundaries (24 tokens > 16-token page)
  //    on a single logical worker, proving actual Metal lookahead acceptance,
  //    distinct live views, exact producer lease retention, disjoint writable
  //    leases, and monotonic generation indices.
  std::vector<std::uint32_t> greedy_serial_t1;
  {
    inference::SamplingOptions greedy{};
    greedy.temperature = 0.0F;
    const auto ser = run_two_turns({.model = &fx.model,
                                    .tokenizer = *tok,
                                    .prepared = pm.prepared,
                                    .enable_lookahead = false,
                                    .sampling = greedy,
                                    .turn1_tokens = 24U,
                                    .turn2_tokens = 12U,
                                    .expect_turn2_kv_reuse = false});
    const auto la = run_two_turns({.model = &fx.model,
                                   .tokenizer = *tok,
                                   .prepared = pm.prepared,
                                   .enable_lookahead = true,
                                   .sampling = greedy,
                                   .turn1_tokens = 24U,
                                   .turn2_tokens = 12U,
                                   .expect_turn2_kv_reuse = false});
    EXPECT_EQ(la.t1, ser.t1);
    EXPECT_EQ(la.t2, ser.t2);
    EXPECT_EQ(la.live_t1, ser.live_t1);
    EXPECT_EQ(la.live_t2, ser.live_t2);
    EXPECT_EQ(ser.probe->lookahead_submitted, 0U);
    EXPECT_GT(la.probe->lookahead_submitted, 0U);
    EXPECT_TRUE(la.probe->all_producer_leases_listed);
    EXPECT_TRUE(la.probe->all_views_distinct);
    EXPECT_TRUE(la.probe->all_writable_leases_disjoint);
    EXPECT_GE(la.probe->decode_gen_indices.size(),
              (la.t1.size() - 1U) + (la.t2.size() - 1U));
    EXPECT_EQ(la.probe->decode_gen_indices.front(), 1U);
    greedy_serial_t1 = ser.t1;
  }

  // 2. Seeded stochastic sampling parity on the same single-worker plan, plus
  //    committed multi-turn KV cache reuse on a two-backing-slice plan running
  //    one active session.
  {
    inference::SamplingOptions sto{};
    sto.temperature = 0.7F;
    sto.top_k = 20U;
    sto.top_p = 0.95F;
    sto.seed = 0x12345678ULL;
    const auto ser = run_two_turns({.model = &fx.model,
                                    .tokenizer = *tok,
                                    .prepared = pm.prepared,
                                    .enable_lookahead = false,
                                    .sampling = sto,
                                    .turn1_tokens = 20U,
                                    .turn2_tokens = 10U,
                                    .expect_turn2_kv_reuse = false});
    const auto la = run_two_turns({.model = &fx.model,
                                   .tokenizer = *tok,
                                   .prepared = pm.prepared,
                                   .enable_lookahead = true,
                                   .sampling = sto,
                                   .turn1_tokens = 20U,
                                   .turn2_tokens = 10U,
                                   .expect_turn2_kv_reuse = false});
    EXPECT_EQ(la.t1, ser.t1);
    EXPECT_EQ(la.t2, ser.t2);
    EXPECT_EQ(la.live_t1, ser.live_t1);
    EXPECT_EQ(la.live_t2, ser.live_t2);
    EXPECT_GT(la.probe->lookahead_submitted, 0U);
    EXPECT_TRUE(la.probe->all_producer_leases_listed);
    EXPECT_TRUE(la.probe->all_views_distinct);
    EXPECT_TRUE(la.probe->all_writable_leases_disjoint);

    // Committed KV cache reuse across Turn 1 -> Turn 2 with lookahead active.
    auto fx_reuse = build_synthetic_attention_fixture(spec);
    auto tok_reuse =
        tokenizer::PreparedTokenizer::load(fx_reuse.store, fx_reuse.model);
    ASSERT_TRUE(tok_reuse) << tok_reuse.error().detail;
    auto pm_reuse = prepare_full_model(fx_reuse, mopts,
                                       {.workers = 2,
                                        .batch_tokens = 32,
                                        .context_tokens = 256,
                                        .reopen_existing = false,
                                        .create_runner = false,
                                        .tokenizer = *tok_reuse});
    inference::SamplingOptions greedy{};
    greedy.temperature = 0.0F;
    const auto ser_r = run_two_turns({.model = &fx_reuse.model,
                                      .tokenizer = *tok_reuse,
                                      .prepared = pm_reuse.prepared,
                                      .enable_lookahead = false,
                                      .sampling = greedy,
                                      .turn1_tokens = 24U,
                                      .turn2_tokens = 12U,
                                      .expect_turn2_kv_reuse = true});
    const auto la_r = run_two_turns({.model = &fx_reuse.model,
                                     .tokenizer = *tok_reuse,
                                     .prepared = pm_reuse.prepared,
                                     .enable_lookahead = true,
                                     .sampling = greedy,
                                     .turn1_tokens = 24U,
                                     .turn2_tokens = 12U,
                                     .expect_turn2_kv_reuse = true});
    EXPECT_EQ(la_r.t1, ser_r.t1);
    EXPECT_EQ(la_r.t2, ser_r.t2);
    EXPECT_EQ(la_r.live_t1, ser_r.live_t1);
    EXPECT_EQ(la_r.live_t2, ser_r.live_t2);
    EXPECT_EQ(la_r.resume_pos_t2, ser_r.resume_pos_t2);
    EXPECT_GT(la_r.probe->lookahead_submitted, 0U);
  }

  // 3. Regression: creating a second MetalBatchExecutor on the same one-worker
  //    PreparedModel AFTER the producer has written its selected ID on GPU and
  //    BEFORE its lookahead successor reads that ID must preserve the selected
  //    ID and match serial output identically.
  {
    // Mark every decode producer step (gen_idx >= 1) whose selected token is
    // non-zero and emits visible UTF-8 bytes so draining `next_output()` proves
    // the producer completed on GPU before creating the second executor.
    std::vector<bool> eligible_producers(greedy_serial_t1.size(), false);
    std::vector<std::size_t> prefix_bytes_by_idx(greedy_serial_t1.size(), 0);
    bool has_eligible_producer = false;
    std::string dec_buf(512, '\0');
    for (std::size_t idx = 1; idx + 1 < greedy_serial_t1.size(); ++idx) {
      if (greedy_serial_t1[idx] == 0U) {
        continue;
      }
      auto prev_len = (*tok)->decode_all(
          std::span(greedy_serial_t1.data(), idx), dec_buf, false);
      auto cur_len = (*tok)->decode_all(
          std::span(greedy_serial_t1.data(), idx + 1U), dec_buf, false);
      if (prev_len && cur_len && *cur_len > *prev_len) {
        eligible_producers[idx] = true;
        prefix_bytes_by_idx[idx] = *cur_len;
        has_eligible_producer = true;
      }
    }
    ASSERT_TRUE(has_eligible_producer);

    auto probe = std::make_shared<ProbeState>();
    probe->defer_matching_lookahead = true;
    probe->defer_eligible_producer_gen = std::move(eligible_producers);

    MetalExecutorOptions ex_opts{};
    ex_opts.enable_decode_lookahead = true;
    auto real_exec = create_metal_batch_executor(pm.prepared, ex_opts);
    ASSERT_TRUE(real_exec) << real_exec.error().detail;
    auto adapter =
        std::make_shared<ObservingForwardExecutor>(*real_exec, probe);

    auto pool = std::make_shared<inference::SequenceCachePool>(8);
    inference::EngineConfig ecfg{};
    ecfg.model = fx.model;
    ecfg.tokenizer = *tok;
    ecfg.prepared_model = pm.prepared;
    ecfg.cache_pool = pool;
    ecfg.batch_executor = adapter;
    auto engine = inference::InferenceEngine::create(std::move(ecfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;

    tokenizer::PromptMessage msg1{};
    msg1.role = tokenizer::MessageRole::kUser;
    msg1.content = "hello world";
    inference::GenerationOptions g1{};
    g1.max_output_tokens = 24U;
    g1.skip_special_tokens = false;
    g1.sampling.temperature = 0.0F;
    auto r1 = (*sess)->submit(msg1, g1);
    ASSERT_TRUE(r1) << r1.error().detail;

    // Declare unwind guard AFTER `r1` so any early exit aborts a pending
    // deferred submission BEFORE `~GenerationRequest` waits on drain.
    struct DeferredGuard {
      std::shared_ptr<ObservingForwardExecutor> exec;
      ~DeferredGuard() { exec->abort_deferred(); }
    } guard{adapter};

    // 1) Wait for one eligible lookahead successor to be accepted and deferred
    //    locally (coordinator stays free to publish the producer's completion).
    std::size_t prod_gen = 0;
    {
      std::unique_lock lk(probe->mutex);
      ASSERT_TRUE(probe->cv.wait_for(lk, std::chrono::seconds(5), [&] {
        return probe->deferred.present;
      })) << "timed out waiting for deferred lookahead successor";
      prod_gen = static_cast<std::size_t>(probe->deferred.producer_gen_index);
    }
    ASSERT_LT(prod_gen, prefix_bytes_by_idx.size());
    const std::size_t required_prefix_bytes = prefix_bytes_by_idx[prod_gen];
    ASSERT_GT(required_prefix_bytes, 0U);

    // 2) Drain `next_output()` through the producer's bytes while the successor
    //    remains deferred, proving the producer already wrote its selected ID.
    std::size_t received_bytes = 0;
    std::array<char, 64> chunk{};
    while (received_bytes < required_prefix_bytes) {
      auto n = r1->next_output(chunk);
      if (!n.has_value()) {
        FAIL() << "unexpected EOF before producer output arrived";
        return;
      }
      received_bytes += *n;
    }

    // 3) Construct a second executor on the same PreparedModel in the live
    //    window between producer GPU write and successor GPU submission.
    auto second_exec = create_metal_batch_executor(pm.prepared, ex_opts);
    ASSERT_TRUE(second_exec) << second_exec.error().detail;

    // 4) Forward the deferred successor with its own completion to the real
    //    Metal backend, verify acceptance, and check exact serial parity.
    auto fwd = adapter->forward_deferred();
    ASSERT_TRUE(fwd) << fwd.error().detail;

    const auto& fin1 = r1->wait();
    ASSERT_TRUE(fin1.turn_committed) << fin1.error_detail;
    const std::vector<std::uint32_t> actual(fin1.generated_token_ids.begin(),
                                            fin1.generated_token_ids.end());
    EXPECT_EQ(actual, greedy_serial_t1);
    EXPECT_GT(probe->lookahead_submitted, 0U);
  }

  // 4. Explicit 16-way split-KV configuration and reopening under a serial
  //    working-set budget falls back cleanly to ordinary explicit split-KV
  //    and reopens unchanged without rebuilding.
  {
    auto dev = runtime::query_default_device();
    ASSERT_TRUE(dev) << dev.error().detail;

    auto fx_split = build_synthetic_attention_fixture(spec);
    auto tok_split =
        tokenizer::PreparedTokenizer::load(fx_split.store, fx_split.model);
    ASSERT_TRUE(tok_split) << tok_split.error().detail;

    WorkloadSettings ws{};
    ws.worker_limit = 1;
    ws.reserved_sessions = 1;
    ws.max_batch_tokens = 32;
    ws.max_context_tokens = 256;
    ws.cache_budget_bytes = 64ULL << 20U;

    MetalExecutionOptions split_serial{};
    split_serial.execution_scope = ExecutionScope::kFullModel;
    split_serial.attention_decode_mode = AttentionDecodeMode::kSplitKv;
    split_serial.split_kv_partitions = 16U;
    split_serial.enable_decode_lookahead = false;
    MetalExecutionOptions split_la = split_serial;
    split_la.enable_decode_lookahead = true;

    ExecutionRegistry reg_ss;
    reg_ss.add(make_metal_execution(split_serial));
    ExecutionRegistry reg_sl;
    reg_sl.add(make_metal_execution(split_la));

    const runtime::ReservationLedger wide_ledger(
        dev->recommended_max_working_set);
    const runtime::Assessment a_ss =
        runtime::assess(fx_split.model, *dev, reg_ss, ws, wide_ledger,
                        (*tok_split)->resources());
    ASSERT_EQ(a_ss.status, runtime::Assessment::Status::kEligible)
        << (a_ss.reasons.empty() ? "" : a_ss.reasons.front().message);
    if (!a_ss.plan.has_value()) {
      FAIL() << "expected eligible serial explicit split-KV plan";
      return;
    }
    const std::uint64_t serial_peak = a_ss.plan->estimate().metal_peak();

    runtime::DeviceCapabilities tight_dev = *dev;
    tight_dev.recommended_max_working_set = serial_peak;
    std::stop_source stop;
    auto cfg_fb = runtime::configure_model(
        fx_split.store, fx_split.model, tight_dev, reg_sl, ws, stop.get_token(),
        (*tok_split)->resources());
    ASSERT_TRUE(cfg_fb) << cfg_fb.error().detail;
    if (!cfg_fb->plan.has_value()) {
      FAIL() << "expected fallback plan from configure_model";
      return;
    }
    const runtime::ExecutionPlan& fb_plan = *cfg_fb->plan;
    EXPECT_FALSE(fb_plan.decode_lookahead().enabled);
    EXPECT_LE(fb_plan.estimate().metal_peak(), serial_peak);

    auto reopened_fb = runtime::load_active_configuration(
        fx_split.store, fx_split.model, tight_dev, reg_sl,
        /*allow_local_rebuild=*/false, stop.get_token());
    ASSERT_TRUE(reopened_fb) << reopened_fb.error().detail;
    EXPECT_EQ(reopened_fb->plan_id(), fb_plan.plan_id());
    EXPECT_FALSE(reopened_fb->decode_lookahead().enabled);
  }

  // 5. Requesting lookahead on a plan prepared without lookahead fails cleanly
  //    with kUnsupported.
  {
    auto fx_serial =
        build_synthetic_attention_fixture(make_tied_tokenizer_spec());
    auto tok_s =
        tokenizer::PreparedTokenizer::load(fx_serial.store, fx_serial.model);
    ASSERT_TRUE(tok_s) << tok_s.error().detail;
    MetalExecutionOptions s_mopts{};
    s_mopts.execution_scope = ExecutionScope::kFullModel;
    s_mopts.enable_decode_lookahead = false;
    auto pm_s = prepare_full_model(fx_serial, s_mopts,
                                   {.workers = 1,
                                    .batch_tokens = 32,
                                    .context_tokens = 256,
                                    .reopen_existing = false,
                                    .create_runner = false,
                                    .tokenizer = *tok_s});
    MetalExecutorOptions want_la{};
    want_la.enable_decode_lookahead = true;
    auto bad_exec = create_metal_batch_executor(pm_s.prepared, want_la);
    EXPECT_FALSE(bad_exec);
    EXPECT_EQ(bad_exec.error().code, ErrorCode::kUnsupported);
  }
}

}  // namespace
}  // namespace metallm::metal
