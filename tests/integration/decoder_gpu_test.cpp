#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stop_token>
#include <vector>

#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "support/attention_fixture.hpp"

namespace metallm::metal {
namespace {

using runtime::ExecutionRegistry;
using runtime::PreparedModel;
using runtime::WorkloadSettings;
using testing::bf16_bits_to_float;
using testing::build_synthetic_attention_fixture;
using testing::SyntheticAttentionFixture;
using testing::SyntheticAttentionModelSpec;

constexpr std::uint64_t kGiB = 1ULL << 30U;

struct PreparedDecoderStack {
  std::shared_ptr<const PreparedModel> prepared;
  std::shared_ptr<DecoderStackRunner> runner;
  std::string execution_plan_id;
};

struct PrepareDecoderParams {
  std::uint32_t workers = 2;
  std::uint32_t batch_tokens = 64;
  std::uint64_t context_tokens = 256;
  bool reopen_existing = false;
};

PreparedDecoderStack prepare_decoder(SyntheticAttentionFixture& fx,
                                     const MetalExecutionOptions& opts_in,
                                     const PrepareDecoderParams& params = {}) {
  const std::uint32_t workers = params.workers;
  const std::uint32_t batch_tokens = params.batch_tokens;
  const std::uint64_t context_tokens = params.context_tokens;
  const bool reopen_existing = params.reopen_existing;
  auto dev = runtime::query_default_device();
  if (!dev) {
    throw std::runtime_error("query_default_device failed: " +
                             dev.error().detail);
  }
  MetalExecutionOptions opts = opts_in;
  opts.execution_scope = ExecutionScope::kDecoderStack;
  opts.share_decoder_output_buffer = true;

  auto exec_impl = make_metal_execution(opts);
  ExecutionRegistry reg;
  reg.add(exec_impl);

  WorkloadSettings ws{};
  ws.worker_limit = workers;
  ws.max_batch_tokens = batch_tokens;
  ws.max_context_tokens = context_tokens;
  ws.cache_budget_bytes = 2ULL * kGiB;

  std::stop_source stop;
  std::optional<runtime::ExecutionPlan> saved_plan;
  if (reopen_existing) {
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
                                        stop.get_token());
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
  MetalExecutorOptions eopts{};
  eopts.max_in_flight_submissions = opts.max_in_flight_submissions;
  eopts.slot_count = opts.command_slots;
  auto runner = DecoderStackRunner::create(*prep, eopts);
  if (!runner) {
    throw std::runtime_error("DecoderStackRunner::create failed: " +
                             runner.error().detail);
  }
  return PreparedDecoderStack{
      .prepared = std::move(*prep),
      .runner = std::move(*runner),
      .execution_plan_id = std::string(saved_plan->plan_id()),
  };
}

// Tracks accepted async submissions and guarantees draining before stack
// buffers/context unwind even when a later submit or assertion fails.
struct AsyncWaitContext {
  std::mutex mu;
  std::condition_variable cv;
  int accepted = 0;
  int done = 0;
  bool ok = true;

  static void cb(void* raw, const Result<void>& st) noexcept {
    auto* self = static_cast<AsyncWaitContext*>(raw);
    const std::scoped_lock lk(self->mu);
    if (!st) {
      self->ok = false;
    }
    ++self->done;
    self->cv.notify_all();
  }

  void note_accepted() {
    const std::scoped_lock lk(mu);
    ++accepted;
  }

  bool wait_all_for(std::chrono::milliseconds timeout) {
    std::unique_lock lk(mu);
    return cv.wait_for(lk, timeout, [&]() { return done >= accepted; });
  }
};

struct AsyncDrainGuard {
  AsyncWaitContext& ctx;
  ~AsyncDrainGuard() { (void)ctx.wait_all_for(std::chrono::seconds(10)); }
};

std::vector<float> decode_bf16_bytes(const std::vector<std::byte>& bytes) {
  const std::size_t n = bytes.size() / 2U;
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + i * 2U, 2U);
    out[i] = bf16_bits_to_float(bits);
  }
  return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  float mx = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(a[i])) << "non-finite a[" << i << "]";
    EXPECT_TRUE(std::isfinite(b[i])) << "non-finite b[" << i << "]";
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

TEST(MetalDecoderGpuTest, ModeAndGroupingParityAcrossOneTwoAndFourLayers) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  if (!check_metal4_device_support(*dev)) {
    GTEST_SKIP() << "Metal 4 Apple9+ GPU unavailable";
  }

  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-gpu";
  spec.layers = 4;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 264;
  spec.context = 256;
  auto fx = build_synthetic_attention_fixture(spec);

  const std::vector<std::uint32_t> prompt = {11,  22,  33,  44,  55,  66,  77,
                                             88,  99,  101, 111, 121, 131, 141,
                                             151, 161, 171, 181, 191, 201};
  const std::vector<std::uint32_t> dec_toks = {211, 221, 231};
  const std::vector<std::uint32_t> pages = {0U, 1U, 2U};

  for (const std::uint32_t layer_count : {1U, 2U, 4U}) {
    auto run_config = [&](DecoderResidualMode mode,
                          std::uint32_t layers_per_cb) {
      MetalExecutionOptions opts{};
      opts.decoder_layer_count = layer_count;
      opts.decoder_residual_mode = mode;
      opts.decoder_layers_per_command_buffer = layers_per_cb;
      auto stack = prepare_decoder(
          fx, opts, {.workers = 2, .batch_tokens = 64, .context_tokens = 256});
      EXPECT_EQ(stack.runner->layer_count(), layer_count);

      std::vector<std::byte> prefill_out(prompt.size() * spec.hidden * 2U);
      DecoderStackRow prow{};
      prow.turn_id = 1;
      prow.slot_index = 0;
      prow.backing_id = 100;
      prow.start_position = 0;
      prow.valid_tokens = static_cast<std::uint32_t>(prompt.size());
      prow.padded_tokens = prow.valid_tokens;
      prow.page_table = pages;
      prow.page_table_version = 1;
      prow.input_tokens = prompt;

      DecoderStackRequest preq{};
      preq.phase = runtime::ExecutionPhase::kPrefill;
      preq.rows = std::span(&prow, 1);
      preq.output_bf16 = prefill_out;
      auto pr = stack.runner->execute(preq);
      EXPECT_TRUE(pr) << (pr ? "" : pr.error().detail);

      std::vector<std::byte> last_dec_out(
          static_cast<std::size_t>(spec.hidden) * 2U);
      for (std::size_t s = 0; s < dec_toks.size(); ++s) {
        std::uint32_t tok = dec_toks[s];
        DecoderStackRow drow{};
        drow.turn_id = 1;
        drow.slot_index = 0;
        drow.backing_id = 100;
        drow.start_position = prompt.size() + s;
        drow.valid_tokens = 1;
        drow.padded_tokens = 1;
        drow.page_table = pages;
        drow.page_table_version = 1;
        drow.input_tokens = std::span(&tok, 1);
        DecoderStackRequest dreq{};
        dreq.phase = runtime::ExecutionPhase::kDecode;
        dreq.rows = std::span(&drow, 1);
        dreq.output_bf16 = last_dec_out;
        auto dr = stack.runner->execute(dreq);
        EXPECT_TRUE(dr) << (dr ? "" : dr.error().detail);
      }
      return std::make_pair(decode_bf16_bytes(prefill_out),
                            decode_bf16_bytes(last_dec_out));
    };

    const auto [ref_pre, ref_dec] =
        run_config(DecoderResidualMode::kStandalone, 0);
    const auto [frms_pre, frms_dec] =
        run_config(DecoderResidualMode::kFusedResidualRmsNorm, 0);
    const auto [fproj_pre, fproj_dec] =
        run_config(DecoderResidualMode::kFusedProjectionResidual, 0);

    // Every residual fusion preserves exact BF16 boundary rounding and FP32
    // reduction order, so prefill and decode outputs match standalone tightly.
    EXPECT_LE(max_abs_diff(ref_pre, frms_pre), 1e-4F) << "K=" << layer_count;
    EXPECT_LE(max_abs_diff(ref_dec, frms_dec), 1e-4F) << "K=" << layer_count;
    EXPECT_LE(max_abs_diff(ref_pre, fproj_pre), 1e-4F) << "K=" << layer_count;
    EXPECT_LE(max_abs_diff(ref_dec, fproj_dec), 1e-4F) << "K=" << layer_count;

    if (layer_count >= 2U) {
      const auto [cb1_pre, cb1_dec] =
          run_config(DecoderResidualMode::kFusedResidualRmsNorm, 1);
      const auto [cb2_pre, cb2_dec] =
          run_config(DecoderResidualMode::kFusedProjectionResidual, 2);
      EXPECT_EQ(frms_pre, cb1_pre) << "grouped CB=1 must be bit-identical";
      EXPECT_EQ(frms_dec, cb1_dec)
          << "grouped CB=1 decode must be bit-identical";
      EXPECT_EQ(fproj_pre, cb2_pre) << "grouped CB=2 must be bit-identical";
      EXPECT_EQ(fproj_dec, cb2_dec)
          << "grouped CB=2 decode must be bit-identical";
    }
  }
}

TEST(MetalDecoderGpuTest,
     ChunkedResumedPrefillMixedLengthReorderedDecodeAndCowForkMatchIsolated) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  if (!check_metal4_device_support(*dev)) {
    GTEST_SKIP() << "Metal 4 Apple9+ GPU unavailable";
  }

  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-cow";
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
  opts.decoder_layer_count = 2;
  opts.decoder_residual_mode = DecoderResidualMode::kFusedResidualRmsNorm;
  opts.attention_decode_mode = AttentionDecodeMode::kSplitKv;
  opts.split_kv_partitions = 4;
  auto stack = prepare_decoder(
      fx, opts, {.workers = 4, .batch_tokens = 64, .context_tokens = 256});

  const std::vector<std::uint32_t> full_prompt = {
      5,   15,  25,  35,  45,  55,  65,  75,  85,  95,  105, 115,
      125, 135, 145, 155, 165, 175, 185, 195, 205, 215, 225, 235};

  // 1. Contiguous prefill on pages {0, 1}.
  const std::vector<std::uint32_t> pages_a = {0U, 1U};
  std::vector<std::byte> contig_out(full_prompt.size() * spec.hidden * 2U);
  {
    DecoderStackRow r{};
    r.turn_id = 1;
    r.slot_index = 0;
    r.backing_id = 1;
    r.start_position = 0;
    r.valid_tokens = static_cast<std::uint32_t>(full_prompt.size());
    r.padded_tokens = r.valid_tokens;
    r.page_table = pages_a;
    r.page_table_version = 1;
    r.input_tokens = full_prompt;
    DecoderStackRequest req{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r, 1),
                            .output_bf16 = contig_out};
    ASSERT_TRUE(stack.runner->execute(req));
  }

  // 2. Non-aligned chunked prefill (7 + 12 + 5 = 24) on pages {2, 3}.
  const std::vector<std::uint32_t> pages_b = {2U, 3U};
  std::vector<std::byte> chunked_out(full_prompt.size() * spec.hidden * 2U);
  std::size_t off = 0;
  for (const std::size_t len : {7U, 12U, 5U}) {
    DecoderStackRow r{};
    r.turn_id = 2;
    r.slot_index = 1;
    r.backing_id = 2;
    r.start_position = off;
    r.valid_tokens = static_cast<std::uint32_t>(len);
    r.padded_tokens = r.valid_tokens;
    r.page_table = pages_b;
    r.page_table_version = 1;
    r.input_tokens = std::span(full_prompt.data() + off, len);
    DecoderStackRequest req{
        .phase = runtime::ExecutionPhase::kPrefill,
        .rows = std::span(&r, 1),
        .output_bf16 = std::span(chunked_out.data() + off * spec.hidden * 2U,
                                 len * spec.hidden * 2U),
    };
    ASSERT_TRUE(stack.runner->execute(req));
    off += len;
  }
  EXPECT_LE(max_abs_diff(decode_bf16_bytes(contig_out),
                         decode_bf16_bytes(chunked_out)),
            1e-3F);

  // 3. Mixed-length reordered decode + mid-page CoW fork:
  //    - Sequence F (fork): 21-token prefix in pages {4, 5}, forked onto {4, 6}
  //      with partial-tail CoW copy (valid_tokens = 5), decoding at pos 21.
  //    - Sequence S (short): 9-token prefix in page {7}, decoding at pos 9.
  //    - Sequence L (long): 27-token prefix in pages {8, 9}, decoding at pos
  //      27.
  //    Submit all three in ONE decode batch with reversed slot indices and
  //    unequal history lengths (slot 3 pos 9, slot 2 pos 21 with CoW, slot 0
  //    pos 27), then compare every row against isolated single-row decode.
  const std::vector<std::uint32_t> prefix21(full_prompt.begin(),
                                            full_prompt.begin() + 21);
  const std::vector<std::uint32_t> prefix9 = {13, 27, 41, 53, 67,
                                              79, 89, 97, 109};
  const std::vector<std::uint32_t> prefix27 = {
      3,   17,  29,  43,  59,  71,  83,  103, 113, 127, 137, 149, 163, 173,
      181, 193, 199, 211, 223, 227, 229, 233, 239, 241, 251, 19,  31};

  const std::vector<std::uint32_t> parent_pages = {4U, 5U};
  const std::vector<std::uint32_t> fork_pages = {4U, 6U};
  const std::vector<std::uint32_t> short_pages = {7U};
  const std::vector<std::uint32_t> long_pages = {8U, 9U};

  struct PrefillSpec {
    std::uint32_t slot = 0;
    std::uint64_t id = 0;
    std::span<const std::uint32_t> toks;
    std::span<const std::uint32_t> pgs;
  };
  auto prefill_seq = [&](const PrefillSpec& p) {
    std::vector<std::byte> tmp(p.toks.size() * spec.hidden * 2U);
    DecoderStackRow r{};
    r.turn_id = p.id;
    r.slot_index = p.slot;
    r.backing_id = p.id;
    r.start_position = 0;
    r.valid_tokens = static_cast<std::uint32_t>(p.toks.size());
    r.padded_tokens = r.valid_tokens;
    r.page_table = p.pgs;
    r.page_table_version = 1;
    r.input_tokens = p.toks;
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r, 1),
                            .output_bf16 = tmp}));
  };

  prefill_seq({.slot = 0, .id = 10, .toks = prefix21, .pgs = parent_pages});
  prefill_seq({.slot = 3, .id = 12, .toks = prefix9, .pgs = short_pages});
  prefill_seq({.slot = 1, .id = 13, .toks = prefix27, .pgs = long_pages});

  const std::uint32_t short_tok = 93U;
  const std::uint32_t fork_tok = 91U;
  const std::uint32_t long_tok = 95U;

  inference::BatchStateCopy cow_copy{};
  cow_copy.kind = inference::BatchStateCopy::Kind::kPartialKvBlock;
  cow_copy.physical_group_id = 0;
  cow_copy.src_block_or_slot = 5U;
  cow_copy.dst_block_or_slot = 6U;
  cow_copy.valid_tokens = 5U;
  cow_copy.valid_rows = 5U;

  const std::size_t row_bytes = static_cast<std::size_t>(spec.hidden) * 2U;
  std::vector<std::byte> batched_dec(3U * row_bytes);
  {
    DecoderStackRow rows[3]{};
    // Row 0: slot 3, length 9 (shortest, highest slot index).
    rows[0].turn_id = 12;
    rows[0].slot_index = 3;
    rows[0].backing_id = 12;
    rows[0].start_position = prefix9.size();
    rows[0].valid_tokens = 1;
    rows[0].padded_tokens = 1;
    rows[0].page_table = short_pages;
    rows[0].page_table_version = 1;
    rows[0].input_tokens = std::span(&short_tok, 1);

    // Row 1: slot 2, length 21 (CoW fork onto {4, 6}).
    rows[1].turn_id = 11;
    rows[1].slot_index = 2;
    rows[1].backing_id = 11;
    rows[1].start_position = prefix21.size();
    rows[1].valid_tokens = 1;
    rows[1].padded_tokens = 1;
    rows[1].page_table = fork_pages;
    rows[1].page_table_version = 1;
    rows[1].input_tokens = std::span(&fork_tok, 1);
    rows[1].pending_copies = std::span(&cow_copy, 1);

    // Row 2: slot 0, length 27 (longest, lowest slot index).
    rows[2].turn_id = 13;
    rows[2].slot_index = 0;
    rows[2].backing_id = 13;
    rows[2].start_position = prefix27.size();
    rows[2].valid_tokens = 1;
    rows[2].padded_tokens = 1;
    rows[2].page_table = long_pages;
    rows[2].page_table_version = 1;
    rows[2].input_tokens = std::span(&long_tok, 1);

    DecoderStackRequest req{.phase = runtime::ExecutionPhase::kDecode,
                            .rows = rows,
                            .output_bf16 = batched_dec};
    ASSERT_TRUE(stack.runner->execute(req));
  }

  // Isolated single-row decode references on disjoint pages.
  auto run_isolated_decode =
      [&](const std::vector<std::uint32_t>& prefix, std::uint32_t next_tok,
          const std::vector<std::uint32_t>& pgs, std::uint64_t id) {
        prefill_seq({.slot = 1, .id = id, .toks = prefix, .pgs = pgs});
        std::vector<std::byte> dec_out(row_bytes);
        DecoderStackRow drow{};
        drow.turn_id = id;
        drow.slot_index = 1;
        drow.backing_id = id;
        drow.start_position = prefix.size();
        drow.valid_tokens = 1;
        drow.padded_tokens = 1;
        drow.page_table = pgs;
        drow.page_table_version = 1;
        drow.input_tokens = std::span(&next_tok, 1);
        EXPECT_TRUE(stack.runner->execute(
            DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                                .rows = std::span(&drow, 1),
                                .output_bf16 = dec_out}));
        return dec_out;
      };

  const std::vector<std::byte> ref_short =
      run_isolated_decode(prefix9, short_tok, {10U}, 101);
  const std::vector<std::byte> ref_fork =
      run_isolated_decode(prefix21, fork_tok, {11U, 12U}, 102);
  const std::vector<std::byte> ref_long =
      run_isolated_decode(prefix27, long_tok, {13U, 14U}, 103);

  const auto diff = static_cast<std::ptrdiff_t>(row_bytes);
  const std::vector<std::byte> got_short(batched_dec.begin(),
                                         batched_dec.begin() + diff);
  const std::vector<std::byte> got_fork(batched_dec.begin() + diff,
                                        batched_dec.begin() + 2 * diff);
  const std::vector<std::byte> got_long(batched_dec.begin() + 2 * diff,
                                        batched_dec.end());

  EXPECT_EQ(got_short, ref_short);
  EXPECT_EQ(got_fork, ref_fork);
  EXPECT_EQ(got_long, ref_long);

  // Continuing the original prefix after a fork must preserve the parent's KV.
  const std::uint32_t parent_token = 92U;
  const auto expected_parent =
      run_isolated_decode(prefix21, parent_token, {15U, 16U}, 104);
  DecoderStackRow parent{};
  parent.turn_id = 10;
  parent.slot_index = 0;
  parent.backing_id = 10;
  parent.start_position = prefix21.size();
  parent.valid_tokens = 1;
  parent.padded_tokens = 1;
  parent.page_table = parent_pages;
  parent.page_table_version = 1;
  parent.input_tokens = std::span(&parent_token, 1);
  std::vector<std::byte> parent_output(row_bytes);
  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                          .rows = std::span(&parent, 1),
                          .output_bf16 = parent_output}));
  EXPECT_EQ(parent_output, expected_parent);
}

TEST(MetalDecoderGpuTest,
     SlidingHistoryValidBaseConcurrentOutputsRecoveryAndPlanReopen) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  if (!check_metal4_device_support(*dev)) {
    GTEST_SKIP() << "Metal 4 Apple9+ GPU unavailable";
  }

  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-sw";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.sliding_window = 24;
  spec.ffn = 256;
  spec.vocab = 264;
  spec.context = 256;
  auto fx = build_synthetic_attention_fixture(spec);

  MetalExecutionOptions opts{};
  opts.decoder_layer_count = 2;
  opts.decoder_residual_mode = DecoderResidualMode::kFusedProjectionResidual;
  opts.max_in_flight_submissions = 2;
  auto stack = prepare_decoder(
      fx, opts, {.workers = 2, .batch_tokens = 48, .context_tokens = 256});
  EXPECT_EQ(stack.runner->max_in_flight_submissions(), 2U);

  // 1. Concurrent overlapping submissions on disjoint worker slots and KV
  //    pages: drain accepted work even on failure paths and compare BOTH
  //    asynchronous outputs against isolated executions.
  const std::vector<std::uint32_t> tok0 = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                                           10, 11, 12, 13, 14, 15, 16, 17, 18};
  const std::vector<std::uint32_t> tok1 = {21, 22, 23, 24, 25, 26, 27, 28, 29,
                                           30, 31, 32, 33, 34, 35, 36, 37, 38};
  const std::vector<std::uint32_t> p0 = {0U, 1U};
  const std::vector<std::uint32_t> p1 = {2U, 3U};
  std::vector<std::byte> out0(tok0.size() * spec.hidden * 2U);
  std::vector<std::byte> out1(tok1.size() * spec.hidden * 2U);
  std::vector<std::byte> iso0(out0.size());
  std::vector<std::byte> iso1(out1.size());

  DecoderStackRow r0{};
  r0.turn_id = 1;
  r0.slot_index = 0;
  r0.backing_id = 1;
  r0.start_position = 0;
  r0.valid_tokens = static_cast<std::uint32_t>(tok0.size());
  r0.padded_tokens = r0.valid_tokens;
  r0.page_table = p0;
  r0.page_table_version = 1;
  r0.input_tokens = tok0;

  DecoderStackRow r1{};
  r1.turn_id = 2;
  r1.slot_index = 1;
  r1.backing_id = 2;
  r1.start_position = 0;
  r1.valid_tokens = static_cast<std::uint32_t>(tok1.size());
  r1.padded_tokens = r1.valid_tokens;
  r1.page_table = p1;
  r1.page_table_version = 1;
  r1.input_tokens = tok1;

  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&r0, 1),
                          .output_bf16 = iso0}));
  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&r1, 1),
                          .output_bf16 = iso1}));

  {
    AsyncWaitContext wctx;
    const AsyncDrainGuard drain{wctx};
    auto s0 = stack.runner->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r0, 1),
                            .output_bf16 = out0},
        &AsyncWaitContext::cb, &wctx);
    ASSERT_TRUE(s0) << s0.error().detail;
    wctx.note_accepted();

    auto s1 = stack.runner->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r1, 1),
                            .output_bf16 = out1},
        &AsyncWaitContext::cb, &wctx);
    ASSERT_TRUE(s1) << s1.error().detail;
    wctx.note_accepted();

    ASSERT_TRUE(wctx.wait_all_for(std::chrono::seconds(10)));
    EXPECT_TRUE(wctx.ok);
  }
  EXPECT_EQ(out0, iso0);
  EXPECT_EQ(out1, iso1);

  // 2. Sliding-window logical base advancement with a VALID retained base:
  //    With sliding_window = 24 and page_tokens = 16, prefill 42 tokens
  //    [0, 42) across 3 pages. At position 42, visible history is [18, 42), so
  //    page 0 ([0, 16)) is outside the window. Advance retained base to
  //    page_table_base_logical_page = 1, earliest_retained_token = 16 (keeping
  //    pages 1 and 2) and compare against full-table execution on the same
  //    42-token history!
  {
    std::vector<std::uint32_t> long_prefix(42);
    for (std::size_t i = 0; i < long_prefix.size(); ++i) {
      long_prefix[i] = static_cast<std::uint32_t>((i * 7U + 3U) % spec.vocab);
    }
    const std::vector<std::uint32_t> slid_full_pages = {0U, 1U, 2U};
    const std::vector<std::uint32_t> ref_full_pages = {3U, 4U, 5U};
    const std::vector<std::uint32_t> slid_trimmed_pages = {1U, 2U};

    std::vector<std::byte> pre_tmp(long_prefix.size() * spec.hidden * 2U);
    struct Prefill42Spec {
      std::uint32_t slot = 0;
      std::uint64_t id = 0;
      std::span<const std::uint32_t> pgs;
    };
    auto prefill_42 = [&](const Prefill42Spec& p) {
      DecoderStackRow pr{};
      pr.turn_id = p.id;
      pr.slot_index = p.slot;
      pr.backing_id = p.id;
      pr.start_position = 0;
      pr.valid_tokens = static_cast<std::uint32_t>(long_prefix.size());
      pr.padded_tokens = pr.valid_tokens;
      pr.page_table = p.pgs;
      pr.page_table_version = 1;
      pr.input_tokens = long_prefix;
      auto pre_res = stack.runner->execute(
          DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                              .rows = std::span(&pr, 1),
                              .output_bf16 = pre_tmp});
      ASSERT_TRUE(pre_res) << pre_res.error().detail;
    };
    prefill_42({.slot = 0, .id = 30, .pgs = slid_full_pages});
    prefill_42({.slot = 1, .id = 31, .pgs = ref_full_pages});

    const std::uint32_t next_tok = 77U;
    std::vector<std::byte> slid_dec_out(static_cast<std::size_t>(spec.hidden) *
                                        2U);
    std::vector<std::byte> full_dec_out(slid_dec_out.size());
    {
      DecoderStackRow slid_row{};
      slid_row.turn_id = 30;
      slid_row.slot_index = 0;
      slid_row.backing_id = 30;
      slid_row.start_position = 42;
      slid_row.valid_tokens = 1;
      slid_row.padded_tokens = 1;
      slid_row.earliest_retained_token = 16;
      slid_row.page_table_base_logical_page = 1;
      slid_row.page_table = slid_trimmed_pages;
      slid_row.page_table_version = 2;
      slid_row.input_tokens = std::span(&next_tok, 1);
      auto res = stack.runner->execute(
          DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                              .rows = std::span(&slid_row, 1),
                              .output_bf16 = slid_dec_out});
      ASSERT_TRUE(res) << res.error().detail;
    }
    {
      DecoderStackRow full_row{};
      full_row.turn_id = 31;
      full_row.slot_index = 1;
      full_row.backing_id = 31;
      full_row.start_position = 42;
      full_row.valid_tokens = 1;
      full_row.padded_tokens = 1;
      full_row.earliest_retained_token = 0;
      full_row.page_table_base_logical_page = 0;
      full_row.page_table = ref_full_pages;
      full_row.page_table_version = 1;
      full_row.input_tokens = std::span(&next_tok, 1);
      auto res = stack.runner->execute(
          DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                              .rows = std::span(&full_row, 1),
                              .output_bf16 = full_dec_out});
      ASSERT_TRUE(res) << res.error().detail;
    }
    EXPECT_EQ(slid_dec_out, full_dec_out);
  }

  // 3. Refusal safety and same-runner recovery: invalid token ID refuses
  //    cleanly and the SAME runner executes a subsequent valid request with
  //    exact parity.
  {
    const std::uint32_t bad_tok = spec.vocab + 5U;
    std::vector<std::byte> bad_out(static_cast<std::size_t>(spec.hidden) * 2U);
    DecoderStackRow bad_row{};
    bad_row.turn_id = 99;
    bad_row.slot_index = 0;
    bad_row.backing_id = 99;
    bad_row.start_position = 0;
    bad_row.valid_tokens = 1;
    bad_row.padded_tokens = 1;
    bad_row.page_table = p0;
    bad_row.page_table_version = 3;
    bad_row.input_tokens = std::span(&bad_tok, 1);
    auto refused = stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&bad_row, 1),
                            .output_bf16 = bad_out});
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::kInvalidArgument);

    std::vector<std::byte> recovered_out0(out0.size());
    auto recovered = stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r0, 1),
                            .output_bf16 = recovered_out0});
    ASSERT_TRUE(recovered) << recovered.error().detail;
    EXPECT_EQ(recovered_out0, iso0);
  }

  // 4. Reopen persisted plan with `allow_local_rebuild = false` and verify
  //    identical plan ID and byte-identical outputs with zero recompilation.
  auto reopened = prepare_decoder(fx, opts,
                                  {.workers = 2,
                                   .batch_tokens = 48,
                                   .context_tokens = 256,
                                   .reopen_existing = true});
  EXPECT_EQ(reopened.execution_plan_id, stack.execution_plan_id);

  std::vector<std::byte> reopen_out0(tok0.size() * spec.hidden * 2U);
  ASSERT_TRUE(reopened.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&r0, 1),
                          .output_bf16 = reopen_out0}));
  EXPECT_EQ(iso0, reopen_out0);
}

TEST(MetalDecoderGpuTest,
     SharedPreparedModelRunnersCoherentKvMappingAndConcurrentSlots) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  if (!check_metal4_device_support(*dev)) {
    GTEST_SKIP() << "Metal 4 Apple9+ GPU unavailable";
  }

  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-ownership";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.sliding_window = 24;
  spec.ffn = 256;
  spec.vocab = 264;
  spec.context = 256;
  auto fx = build_synthetic_attention_fixture(spec);

  MetalExecutionOptions opts{};
  opts.decoder_layer_count = 2;
  opts.decoder_residual_mode = DecoderResidualMode::kFusedProjectionResidual;
  opts.max_in_flight_submissions = 2;
  auto stack = prepare_decoder(
      fx, opts, {.workers = 2, .batch_tokens = 48, .context_tokens = 256});

  MetalExecutorOptions eopts{};
  eopts.max_in_flight_submissions = opts.max_in_flight_submissions;
  auto second_res = DecoderStackRunner::create(stack.prepared, eopts);
  ASSERT_TRUE(second_res) << second_res.error().detail;
  std::shared_ptr<DecoderStackRunner> runner_b = std::move(*second_res);

  const std::vector<std::uint32_t> tok0 = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                                           10, 11, 12, 13, 14, 15, 16, 17, 18};
  const std::vector<std::uint32_t> tok1 = {21, 22, 23, 24, 25, 26, 27, 28, 29,
                                           30, 31, 32, 33, 34, 35, 36, 37, 38};
  const std::vector<std::uint32_t> p0 = {0U, 1U};
  const std::vector<std::uint32_t> p1 = {2U, 3U};
  const std::vector<std::uint32_t> p_ref = {4U, 5U};

  const std::size_t row_bytes = static_cast<std::size_t>(spec.hidden) * 2U;
  std::vector<std::byte> pre_out(tok0.size() * row_bytes);

  // Establish isolated reference for A (prefill tok0, decode tok0[0] at pos
  // 18, then decode tok0[1] at pos 19) on slot 1 / pages {4, 5}.
  std::vector<std::byte> ref_dec18(row_bytes);
  std::vector<std::byte> ref_dec19(row_bytes);
  {
    DecoderStackRow ref_row{};
    ref_row.turn_id = 3;
    ref_row.slot_index = 1;
    ref_row.backing_id = 3;
    ref_row.start_position = 0;
    ref_row.valid_tokens = static_cast<std::uint32_t>(tok0.size());
    ref_row.padded_tokens = ref_row.valid_tokens;
    ref_row.page_table = p_ref;
    ref_row.page_table_version = 1;
    ref_row.input_tokens = tok0;
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&ref_row, 1),
                            .output_bf16 = pre_out}));
    ref_row.start_position = 18;
    ref_row.valid_tokens = 1;
    ref_row.padded_tokens = 1;
    ref_row.input_tokens = std::span(&tok0[0], 1);
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                            .rows = std::span(&ref_row, 1),
                            .output_bf16 = ref_dec18}));
    ref_row.start_position = 19;
    ref_row.input_tokens = std::span(&tok0[1], 1);
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                            .rows = std::span(&ref_row, 1),
                            .output_bf16 = ref_dec19}));
  }

  // Interleave runner A and runner B on the SAME slot 0 with distinct backing
  // IDs and page tables, then decode on runner A with UNCHANGED version = 1.
  DecoderStackRow r0{};
  r0.turn_id = 1;
  r0.slot_index = 0;
  r0.backing_id = 1;
  r0.start_position = 0;
  r0.valid_tokens = static_cast<std::uint32_t>(tok0.size());
  r0.padded_tokens = r0.valid_tokens;
  r0.page_table = p0;
  r0.page_table_version = 1;
  r0.input_tokens = tok0;
  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&r0, 1),
                          .output_bf16 = pre_out}));

  DecoderStackRow r1 = r0;
  r1.turn_id = 2;
  r1.backing_id = 2;
  r1.page_table = p1;
  r1.input_tokens = tok1;
  ASSERT_TRUE(runner_b->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&r1, 1),
                          .output_bf16 = pre_out}));

  std::vector<std::byte> got_dec18(row_bytes);
  DecoderStackRow next = r0;
  next.start_position = 18;
  next.valid_tokens = 1;
  next.padded_tokens = 1;
  next.input_tokens = std::span(&tok0[0], 1);
  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                          .rows = std::span(&next, 1),
                          .output_bf16 = got_dec18}));
  EXPECT_EQ(got_dec18, ref_dec18);

  // Subsequent decode on runner A with unchanged version hits the coherent
  // version fast path and matches pos-19 reference.
  std::vector<std::byte> got_dec19(row_bytes);
  next.start_position = 19;
  next.input_tokens = std::span(&tok0[1], 1);
  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                          .rows = std::span(&next, 1),
                          .output_bf16 = got_dec19}));
  EXPECT_EQ(got_dec19, ref_dec19);

  // Concurrent overlapping submissions across BOTH live handles on disjoint
  // slots and KV pages must both succeed and match isolated outputs.
  DecoderStackRow conc_a = r0;
  DecoderStackRow conc_b = r1;
  conc_b.slot_index = 1;
  std::vector<std::byte> iso_a(tok0.size() * row_bytes);
  std::vector<std::byte> iso_b(tok1.size() * row_bytes);
  ASSERT_TRUE(stack.runner->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&conc_a, 1),
                          .output_bf16 = iso_a}));
  ASSERT_TRUE(runner_b->execute(
      DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                          .rows = std::span(&conc_b, 1),
                          .output_bf16 = iso_b}));

  std::vector<std::byte> async_a(iso_a.size());
  std::vector<std::byte> async_b(iso_b.size());
  {
    AsyncWaitContext wctx;
    const AsyncDrainGuard drain{wctx};
    auto sa = stack.runner->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&conc_a, 1),
                            .output_bf16 = async_a},
        &AsyncWaitContext::cb, &wctx);
    ASSERT_TRUE(sa) << sa.error().detail;
    wctx.note_accepted();

    auto sb = runner_b->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&conc_b, 1),
                            .output_bf16 = async_b},
        &AsyncWaitContext::cb, &wctx);
    ASSERT_TRUE(sb) << sb.error().detail;
    wctx.note_accepted();

    ASSERT_TRUE(wctx.wait_all_for(std::chrono::seconds(10)));
    EXPECT_TRUE(wctx.ok);
  }
  EXPECT_EQ(async_a, iso_a);
  EXPECT_EQ(async_b, iso_b);
}

TEST(MetalDecoderGpuTest,
     LastRunnerReleaseInCompletionCallbackDoesNotDeadlockOrLoseWork) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  if (!check_metal4_device_support(*dev)) {
    GTEST_SKIP() << "Metal 4 Apple9+ GPU unavailable";
  }

  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-lifetime";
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

  const std::vector<std::uint32_t> tok0 = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                                           10, 11, 12, 13, 14, 15, 16, 17, 18};
  const std::vector<std::uint32_t> tok1 = {21, 22, 23, 24, 25, 26, 27, 28, 29,
                                           30, 31, 32, 33, 34, 35, 36, 37, 38};
  const std::vector<std::uint32_t> p0 = {0U, 1U};
  const std::vector<std::uint32_t> p1 = {2U, 3U};
  const std::size_t bytes = tok0.size() * spec.hidden * 2U;

  MetalExecutionOptions opts{};
  opts.decoder_layer_count = 2;
  opts.decoder_residual_mode = DecoderResidualMode::kFusedProjectionResidual;
  opts.max_in_flight_submissions = 2;

  DecoderStackRow r0{};
  r0.turn_id = 1;
  r0.slot_index = 0;
  r0.backing_id = 1;
  r0.start_position = 0;
  r0.valid_tokens = static_cast<std::uint32_t>(tok0.size());
  r0.padded_tokens = r0.valid_tokens;
  r0.page_table = p0;
  r0.page_table_version = 1;
  r0.input_tokens = tok0;

  DecoderStackRow r1 = r0;
  r1.turn_id = 2;
  r1.slot_index = 1;
  r1.backing_id = 2;
  r1.page_table = p1;
  r1.input_tokens = tok1;

  // Subcase A: single submission releasing the very last runner shared_ptr
  // inside its own completion callback.
  {
    auto stack = prepare_decoder(
        fx, opts, {.workers = 2, .batch_tokens = 48, .context_tokens = 256});
    std::vector<std::byte> ref0(bytes);
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r0, 1),
                            .output_bf16 = ref0}));

    struct SelfReleaseCtx {
      std::mutex mu;
      std::condition_variable cv;
      std::shared_ptr<DecoderStackRunner> runner;
      bool caller_released = false;
      bool done = false;
      bool ok = false;
    } ctx;
    ctx.runner = stack.runner;

    std::vector<std::byte> out0(bytes);
    auto sr = stack.runner->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r0, 1),
                            .output_bf16 = out0},
        [](void* raw, const Result<void>& st) noexcept {
          auto* c = static_cast<SelfReleaseCtx*>(raw);
          {
            std::unique_lock lk(c->mu);
            c->cv.wait(lk, [&]() { return c->caller_released; });
          }
          c->runner.reset();
          {
            const std::scoped_lock lk(c->mu);
            c->ok = st.has_value();
            c->done = true;
            c->cv.notify_all();
          }
        },
        &ctx);
    ASSERT_TRUE(sr) << sr.error().detail;

    stack.runner.reset();
    {
      const std::scoped_lock lk(ctx.mu);
      ctx.caller_released = true;
    }
    ctx.cv.notify_all();

    {
      std::unique_lock lk(ctx.mu);
      ASSERT_TRUE(ctx.cv.wait_for(lk, std::chrono::seconds(5), [&]() {
        return ctx.done;
      })) << "self-release inside completion callback timed out";
    }
    EXPECT_TRUE(ctx.ok);
    EXPECT_EQ(out0, ref0);
    stack.prepared->drain_active_uses();
    EXPECT_EQ(stack.prepared->active_use_count(), 0ULL);
  }

  // Subcase B: two overlapping submissions in flight; the first callback to
  // complete releases the last runner handle while the second submission is
  // still in flight. Both callbacks must complete and produce exact outputs.
  {
    auto stack = prepare_decoder(fx, opts,
                                 {.workers = 2,
                                  .batch_tokens = 48,
                                  .context_tokens = 256,
                                  .reopen_existing = true});
    std::vector<std::byte> ref0(bytes);
    std::vector<std::byte> ref1(bytes);
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r0, 1),
                            .output_bf16 = ref0}));
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r1, 1),
                            .output_bf16 = ref1}));

    struct OverlapReleaseCtx {
      std::mutex mu;
      std::condition_variable cv;
      std::shared_ptr<DecoderStackRunner> runner;
      bool caller_released = false;
      int accepted = 0;
      int done = 0;
      bool ok = true;
    } ctx;
    ctx.runner = stack.runner;

    auto on_cb = [](void* raw, const Result<void>& st) noexcept {
      auto* c = static_cast<OverlapReleaseCtx*>(raw);
      std::shared_ptr<DecoderStackRunner> drop_here;
      {
        std::unique_lock lk(c->mu);
        c->cv.wait(lk, [&]() { return c->caller_released; });
        drop_here = std::move(c->runner);
      }
      drop_here.reset();
      {
        const std::scoped_lock lk(c->mu);
        if (!st) {
          c->ok = false;
        }
        ++c->done;
        c->cv.notify_all();
      }
    };

    std::vector<std::byte> out0(bytes);
    std::vector<std::byte> out1(bytes);
    auto s0 = stack.runner->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r0, 1),
                            .output_bf16 = out0},
        on_cb, &ctx);
    ASSERT_TRUE(s0) << s0.error().detail;
    {
      const std::scoped_lock lk(ctx.mu);
      ++ctx.accepted;
    }
    auto s1 = stack.runner->submit(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&r1, 1),
                            .output_bf16 = out1},
        on_cb, &ctx);
    if (s1) {
      const std::scoped_lock lk(ctx.mu);
      ++ctx.accepted;
    }

    stack.runner.reset();
    {
      const std::scoped_lock lk(ctx.mu);
      ctx.caller_released = true;
    }
    ctx.cv.notify_all();

    {
      std::unique_lock lk(ctx.mu);
      ASSERT_TRUE(ctx.cv.wait_for(lk, std::chrono::seconds(10), [&]() {
        return ctx.done >= ctx.accepted;
      })) << "overlapping callback self-release timed out";
    }
    ASSERT_TRUE(s1) << s1.error().detail;
    EXPECT_TRUE(ctx.ok);
    EXPECT_EQ(out0, ref0);
    EXPECT_EQ(out1, ref1);
    stack.prepared->drain_active_uses();
    EXPECT_EQ(stack.prepared->active_use_count(), 0ULL);
  }
}

TEST(MetalDecoderGpuTest,
     AdmittedSixtyFiveWorkerPartialPageCowForkSucceedsAndReopens) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  if (!check_metal4_device_support(*dev)) {
    GTEST_SKIP() << "Metal 4 Apple9+ GPU unavailable";
  }

  SyntheticAttentionModelSpec spec{};
  spec.family = "custom-decoder-cow65";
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
  opts.decoder_layer_count = 2;
  opts.decoder_residual_mode = DecoderResidualMode::kFusedProjectionResidual;
  opts.max_in_flight_submissions = 2;

  constexpr std::uint32_t kWorkers = 65U;
  auto stack = prepare_decoder(
      fx, opts,
      {.workers = kWorkers, .batch_tokens = kWorkers, .context_tokens = 256});

  const std::vector<std::uint32_t> prefix18 = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  const std::vector<std::uint32_t> prefix_pages = {0U, 1U};
  const std::size_t row_bytes = static_cast<std::size_t>(spec.hidden) * 2U;

  auto run_cow65_fork = [&](DecoderStackRunner& runner,
                            std::vector<std::byte>& out_batch) {
    std::vector<std::byte> pre_out(prefix18.size() * row_bytes);
    DecoderStackRow pre{};
    pre.turn_id = 1;
    pre.slot_index = 0;
    pre.backing_id = 1;
    pre.start_position = 0;
    pre.valid_tokens = static_cast<std::uint32_t>(prefix18.size());
    pre.padded_tokens = pre.valid_tokens;
    pre.page_table = prefix_pages;
    pre.page_table_version = 1;
    pre.input_tokens = prefix18;
    ASSERT_TRUE(runner.execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&pre, 1),
                            .output_bf16 = pre_out}));

    std::vector<DecoderStackRow> rows(kWorkers);
    std::vector<inference::BatchStateCopy> copies(kWorkers);
    std::vector<std::array<std::uint32_t, 2>> pages(kWorkers);
    std::vector<std::uint32_t> next_toks(kWorkers);
    for (std::uint32_t i = 0; i < kWorkers; ++i) {
      copies[i].kind = inference::BatchStateCopy::Kind::kPartialKvBlock;
      copies[i].physical_group_id = 0;
      copies[i].src_block_or_slot = 1U;
      copies[i].dst_block_or_slot = 2U + i;
      copies[i].valid_tokens = 2U;
      copies[i].valid_rows = 2U;
      pages[i] = {0U, 2U + i};
      next_toks[i] = static_cast<std::uint32_t>(30U + i);

      rows[i].turn_id = 2U + i;
      rows[i].slot_index = i;
      rows[i].backing_id = 2U + i;
      rows[i].start_position = prefix18.size();
      rows[i].valid_tokens = 1U;
      rows[i].padded_tokens = 1U;
      rows[i].page_table = pages[i];
      rows[i].page_table_version = 1U;
      rows[i].input_tokens = std::span(&next_toks[i], 1);
      rows[i].pending_copies = std::span(&copies[i], 1);
    }

    out_batch.resize(static_cast<std::size_t>(kWorkers) * row_bytes);
    auto res = runner.execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                            .rows = rows,
                            .output_bf16 = out_batch});
    ASSERT_TRUE(res) << res.error().detail;
  };

  std::vector<std::byte> batch_out;
  run_cow65_fork(*stack.runner, batch_out);

  // Verify representative forked rows (first, middle, last = index 64) match
  // isolated un-forked decode runs.
  for (const std::uint32_t idx : {0U, 32U, 64U}) {
    const std::uint32_t next_tok = 30U + idx;
    const std::vector<std::uint32_t> iso_pages = {100U + idx * 2U,
                                                  101U + idx * 2U};
    std::vector<std::byte> pre_tmp(prefix18.size() * row_bytes);
    DecoderStackRow pr{};
    pr.turn_id = 500U + idx;
    pr.slot_index = 0;
    pr.backing_id = 500U + idx;
    pr.start_position = 0;
    pr.valid_tokens = static_cast<std::uint32_t>(prefix18.size());
    pr.padded_tokens = pr.valid_tokens;
    pr.page_table = iso_pages;
    pr.page_table_version = 1;
    pr.input_tokens = prefix18;
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kPrefill,
                            .rows = std::span(&pr, 1),
                            .output_bf16 = pre_tmp}));

    std::vector<std::byte> iso_dec(row_bytes);
    DecoderStackRow dr = pr;
    dr.start_position = prefix18.size();
    dr.valid_tokens = 1;
    dr.padded_tokens = 1;
    dr.input_tokens = std::span(&next_tok, 1);
    ASSERT_TRUE(stack.runner->execute(
        DecoderStackRequest{.phase = runtime::ExecutionPhase::kDecode,
                            .rows = std::span(&dr, 1),
                            .output_bf16 = iso_dec}));

    const auto off = static_cast<std::ptrdiff_t>(idx * row_bytes);
    const std::vector<std::byte> got(
        batch_out.begin() + off,
        batch_out.begin() + off + static_cast<std::ptrdiff_t>(row_bytes));
    EXPECT_EQ(got, iso_dec) << "forked worker row " << idx;
  }

  // Reopen the persisted 65-worker plan with `allow_local_rebuild = false` and
  // verify sizing, reopening, and execution agree identically.
  auto reopened = prepare_decoder(fx, opts,
                                  {.workers = kWorkers,
                                   .batch_tokens = kWorkers,
                                   .context_tokens = 256,
                                   .reopen_existing = true});
  EXPECT_EQ(reopened.execution_plan_id, stack.execution_plan_id);
  std::vector<std::byte> reopened_out;
  run_cow65_fork(*reopened.runner, reopened_out);
  EXPECT_EQ(reopened_out, batch_out);
}

}  // namespace
}  // namespace metallm::metal
