// Live Metal 4 GPU integration contract tests for family-agnostic Metal
// attention execution, direct paged KV state updates, inline CoW partial-tail
// copies, sliding-window wrap and page reuse, standalone/fused preparation,
// single-pass and split-KV decode, BF16/F16 cache representations, untuned
// geometries, shared K/V projection with distinct transforms, failure
// isolation, and real InferenceEngine scheduler bindings.
//
// External numerical accuracy is validated against an external oracle; these
// contract tests verify public invariants, cross-mode equivalence, state
// isolation, and scheduler/runtime integration.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/attention_fixture.hpp"
#include "support/minimal_tokenizer_fixture.hpp"

namespace metallm::metal {
namespace {

using inference::BatchCapabilities;
using inference::BatchCompletion;
using inference::BatchExecutor;
using inference::BatchStateCopy;
using inference::BatchSubmission;
using inference::EngineConfig;
using inference::FinishReason;
using inference::GenerationOptions;
using inference::InferenceEngine;
using inference::SequenceCachePool;
using inference::SessionOptions;
using runtime::Assessment;
using runtime::CachePlaneKind;
using runtime::configure_model;
using runtime::ExecutionPhase;
using runtime::ExecutionRegistry;
using runtime::ExecutionTarget;
using runtime::PreparedCachePlane;
using runtime::PreparedModel;
using runtime::ReservationLedger;
using runtime::WorkloadSettings;
using testing::bf16_bits_to_float;
using testing::build_synthetic_attention_fixture;
using testing::float_to_bf16_bits;
using testing::SyntheticAttentionFixture;
using testing::SyntheticAttentionModelSpec;

struct PreparedAttentionEnv {
  SyntheticAttentionFixture fx;
  std::shared_ptr<const PreparedModel> prepared;
  std::shared_ptr<AttentionSegmentRunner> runner;
  std::shared_ptr<MetalCacheRuntime> cache_rt;
  std::uint32_t page_tokens = 16;
  std::uint32_t hidden_size = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
};

PreparedAttentionEnv prepare_attention_env(
    const SyntheticAttentionModelSpec& spec, const MetalExecutionOptions& opts,
    WorkloadSettings settings,
    std::shared_ptr<const tokenizer::PreparedTokenizer>* out_tokenizer =
        nullptr) {
  auto dev = runtime::query_default_device();
  if (!dev) {
    throw std::runtime_error("no Metal device available: " +
                             dev.error().detail);
  }
  auto fx = build_synthetic_attention_fixture(spec);
  std::optional<tokenizer::TokenizerResourceRequirements> tok_req;
  if (out_tokenizer != nullptr) {
    auto tok_res = tokenizer::PreparedTokenizer::load(fx.store, fx.model);
    if (!tok_res) {
      throw std::runtime_error("PreparedTokenizer::load failed: " +
                               tok_res.error().detail);
    }
    tok_req = (*tok_res)->resources();
    *out_tokenizer = std::move(*tok_res);
  }
  MetalExecutionOptions effective_opts = opts;
  effective_opts.share_attention_output_buffer = true;

  auto exec_impl = make_metal_execution(effective_opts);
  ExecutionRegistry reg;
  reg.add(exec_impl);

  std::stop_source stop;
  auto outcome = configure_model(fx.store, fx.model, *dev, reg, settings,
                                 stop.get_token(), tok_req);
  if (!outcome || !outcome->plan.has_value()) {
    throw std::runtime_error("configure_model failed: " +
                             (outcome ? "no plan" : outcome.error().detail));
  }
  const ReservationLedger ledger(dev->recommended_max_working_set);
  const Assessment assessed =
      runtime::assess(*outcome->plan, fx.model, *dev, reg, ledger);
  if (assessed.status != Assessment::Status::kEligible ||
      !assessed.plan.has_value()) {
    throw std::runtime_error("assess failed");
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
  eopts.max_in_flight_submissions = effective_opts.max_in_flight_submissions;
  eopts.slot_count = effective_opts.command_slots;
  auto runner = AttentionSegmentRunner::create(*prep, eopts);
  if (!runner) {
    throw std::runtime_error("AttentionSegmentRunner::create failed: " +
                             runner.error().detail);
  }
  auto cache_rt = MetalCacheRuntime::create(*prep);
  if (!cache_rt) {
    throw std::runtime_error("MetalCacheRuntime::create failed: " +
                             cache_rt.error().detail);
  }

  return PreparedAttentionEnv{
      .fx = std::move(fx),
      .prepared = std::move(*prep),
      .runner = std::move(*runner),
      .cache_rt = std::move(*cache_rt),
      .page_tokens = 16,
      .hidden_size = spec.hidden,
      .kv_heads = spec.kv_heads,
      .head_dim = spec.head_dim,
  };
}

struct DeterministicRowsSpec {
  std::uint32_t rows = 0;
  std::uint32_t hidden = 0;
  std::uint32_t seed = 0;
};

std::vector<std::byte> make_deterministic_x_rows(DeterministicRowsSpec spec) {
  std::vector<std::byte> out(static_cast<std::size_t>(spec.rows) * spec.hidden *
                             2U);
  std::uint64_t rng = std::uint64_t{spec.seed} * 0x517CC1B727220A95ULL + 7ULL;
  for (std::uint32_t r = 0; r < spec.rows; ++r) {
    for (std::uint32_t c = 0; c < spec.hidden; ++c) {
      rng ^= rng >> 12U;
      rng ^= rng << 25U;
      rng ^= rng >> 27U;
      const std::uint32_t u =
          static_cast<std::uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40U);
      const float val =
          (static_cast<float>(u) / static_cast<float>(1U << 24U) * 2.0F -
           1.0F) *
          0.9F;
      const std::uint16_t bf = float_to_bf16_bits(val);
      const std::size_t off = (static_cast<std::size_t>(r) * spec.hidden + c) *
                              sizeof(std::uint16_t);
      std::memcpy(out.data() + off, &bf, sizeof(bf));
    }
  }
  return out;
}

std::vector<float> bf16_bytes_to_floats(std::span<const std::byte> bytes) {
  std::vector<float> out(bytes.size() / 2U);
  for (std::size_t i = 0; i < out.size(); ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + i * 2U, 2U);
    out[i] = bf16_bits_to_float(bits);
  }
  return out;
}

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
  EXPECT_EQ(a.size(), b.size());
  float m = 0.0F;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_TRUE(std::isfinite(a[i])) << "a[" << i << "] is non-finite";
    EXPECT_TRUE(std::isfinite(b[i])) << "b[" << i << "] is non-finite";
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

struct RowSubmitSpec {
  std::uint64_t turn_id = 1;
  std::uint32_t slot_index = 0;
  std::uint64_t backing_id = 1;
  std::uint64_t start_position = 0;
  std::uint32_t valid_tokens = 1;
  std::uint32_t padded_tokens = 1;
  std::uint64_t earliest_retained = 0;
  std::uint64_t page_table_base = 0;
  std::uint64_t page_table_version = 1;
  std::vector<std::uint32_t> tokens_or_rows;
  std::vector<std::uint32_t> page_table;
  std::vector<BatchStateCopy> pending_copies;
};

std::vector<AttentionSegmentRow> to_segment_rows(
    std::span<const RowSubmitSpec> specs, std::uint32_t& out_total_valid) {
  out_total_valid = 0;
  std::vector<AttentionSegmentRow> rows;
  rows.reserve(specs.size());
  for (const RowSubmitSpec& s : specs) {
    AttentionSegmentRow r{};
    r.turn_id = s.turn_id;
    r.slot_index = s.slot_index;
    r.backing_id = s.backing_id;
    r.start_position = s.start_position;
    r.valid_tokens = s.valid_tokens;
    r.padded_tokens = std::max(s.padded_tokens, s.valid_tokens);
    r.earliest_retained_token = s.earliest_retained;
    r.page_table_base_logical_page = s.page_table_base;
    r.page_table_version = s.page_table_version;
    r.input_tokens = s.tokens_or_rows;
    r.page_table = s.page_table;
    r.pending_copies = s.pending_copies;
    out_total_valid += s.valid_tokens;
    rows.push_back(r);
  }
  return rows;
}

std::vector<std::byte> run_attention_phase(
    const PreparedAttentionEnv& env, ExecutionPhase phase,
    std::span<const RowSubmitSpec> specs) {
  std::uint32_t total_valid = 0;
  auto rows = to_segment_rows(specs, total_valid);
  std::vector<std::byte> out(static_cast<std::size_t>(total_valid) *
                             env.hidden_size * 2U);
  AttentionSegmentRequest req{};
  req.phase = phase;
  req.rows = rows;
  req.output_bf16 = out;
  auto res = env.runner->execute(req);
  if (!res) {
    throw std::runtime_error("AttentionSegmentRunner::execute failed: " +
                             res.error().detail);
  }
  return out;
}

struct GatherKvSpec {
  std::uint64_t start_token = 0;
  std::uint32_t count = 0;
  std::uint64_t base_lp = 0;
  std::span<const std::uint32_t> page_table;
};

std::uint64_t group0_total_row_bytes(const PreparedAttentionEnv& env) {
  std::uint64_t sum = 0;
  for (const PreparedCachePlane& pl : env.prepared->cache_planes()) {
    if (pl.physical_group_id == 0U) {
      sum += pl.row_stride_bytes;
    }
  }
  return sum;
}

// Seeds deterministic non-zero sentinel bytes across every plane in physical
// group 0 for [start_token, start_token + count) using `kPagedAppend`.
std::vector<std::byte> seed_kv_sentinel_rows(const PreparedAttentionEnv& env,
                                             GatherKvSpec req,
                                             std::uint8_t tag) {
  const std::uint64_t total_bytes = group0_total_row_bytes(env) * req.count;
  auto lease = env.cache_rt->acquire_staging_lease(total_bytes);
  if (!lease) {
    throw std::runtime_error("acquire_staging_lease failed: " +
                             lease.error().detail);
  }
  std::vector<std::byte> pattern(static_cast<std::size_t>(total_bytes));
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    // Non-zero BF16/F16-safe non-NaN bit pattern varying by byte offset & tag.
    const std::uint8_t lo = static_cast<std::uint8_t>(
        0x11U + ((i / 2U + static_cast<std::size_t>(tag) * 13U) % 0x60U));
    const std::uint8_t hi = static_cast<std::uint8_t>(
        0x3CU + ((i / 2U + static_cast<std::size_t>(tag) * 7U) % 0x04U));
    pattern[i] = std::byte{(i % 2U == 0U) ? lo : hi};
  }
  std::memcpy(lease->bytes().data(), pattern.data(), pattern.size());

  CacheTransferDescriptor td{};
  td.op = CacheTransferDescriptor::Op::kPagedAppend;
  td.physical_group_id = 0U;
  td.source_encoding = env.prepared->cache_planes().front().encoding;
  td.start_token = req.start_token;
  td.valid_tokens = req.count;
  td.page_table_base_logical_page = req.base_lp;
  td.page_table = req.page_table;
  td.staging_slot = lease->slot_index();
  td.staging_byte_length = total_bytes;
  auto res = env.cache_rt->execute_transfers(std::span(&td, 1));
  if (!res) {
    throw std::runtime_error("kPagedAppend sentinel seed failed: " +
                             res.error().detail);
  }
  return pattern;
}

// Gathers all K/V planes in physical_group 0 for [start_token, start_token +
// count) into host bytes using `MetalCacheRuntime::execute_transfers`.
std::vector<std::byte> gather_kv_planes(const PreparedAttentionEnv& env,
                                        GatherKvSpec req) {
  const std::uint64_t total_bytes = group0_total_row_bytes(env) * req.count;
  auto lease = env.cache_rt->acquire_staging_lease(total_bytes);
  if (!lease) {
    throw std::runtime_error("acquire_staging_lease failed: " +
                             lease.error().detail);
  }
  CacheTransferDescriptor td{};
  td.op = CacheTransferDescriptor::Op::kPagedGather;
  td.physical_group_id = 0U;
  td.start_token = req.start_token;
  td.valid_tokens = req.count;
  td.page_table_base_logical_page = req.base_lp;
  td.page_table = req.page_table;
  td.staging_slot = lease->slot_index();
  td.staging_byte_length = total_bytes;
  auto res = env.cache_rt->execute_transfers(std::span(&td, 1));
  if (!res) {
    throw std::runtime_error("kPagedGather failed: " + res.error().detail);
  }
  return std::vector<std::byte>(
      lease->bytes().begin(),
      lease->bytes().begin() + static_cast<std::ptrdiff_t>(total_bytes));
}

// Finds the KV state owner ID for layer `layer_index` via public model metadata
// (never assuming plane order or plane count).
std::uint32_t find_layer_kv_owner_id(const models::ResolvedModel& model,
                                     std::uint32_t layer_index) {
  for (const models::StateSpec& st : model.state) {
    if (st.role == models::StateRole::kKeyValueCache &&
        st.layer == std::optional<std::uint32_t>{layer_index}) {
      return st.id;
    }
  }
  throw std::runtime_error("missing KV state owner for layer");
}

TEST(MetalAttentionGpuTest,
     FreshResumedChunkedAndPaddedPrefillMatchContiguous) {
  SyntheticAttentionModelSpec spec{};
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = KernelSelectionMode::kFused;
  opts.attention_decode_mode = AttentionDecodeMode::kSinglePass;
  opts.kv_cache_encoding = Encoding::kBF16;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 4;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 64;
  auto env = prepare_attention_env(spec, opts, shape);

  const std::uint32_t layer0_owner_id = find_layer_kv_owner_id(env.fx.model, 0);

  // 37 tokens span 3 pages (16 + 16 + 5 partial tail), leaving 11 padding
  // slots [37..47] on the third page.
  std::vector<std::uint32_t> tokens(37);
  for (std::uint32_t i = 0; i < 37; ++i) {
    tokens[i] = (i * 7U + 3U) % spec.vocab;
  }

  const std::vector<std::uint32_t> pages_a = {0, 1, 2};
  const std::vector<std::uint32_t> pages_b = {3, 4, 5};

  // Seed non-zero sentinel bytes across all 48 slots of BOTH page sets and ALL
  // cache planes (including padding rows [37..47] and unrelated layer 1).
  const auto sentinel_a = seed_kv_sentinel_rows(env, {0, 48, 0, pages_a}, 1);
  const auto sentinel_b = seed_kv_sentinel_rows(env, {0, 48, 0, pages_b}, 2);
  ASSERT_EQ(gather_kv_planes(env, {0, 48, 0, pages_a}), sentinel_a);
  ASSERT_EQ(gather_kv_planes(env, {0, 48, 0, pages_b}), sentinel_b);

  // Run A: single contiguous prefill of 37 valid tokens padded to 48 tokens.
  RowSubmitSpec contig{};
  contig.turn_id = 10;
  contig.slot_index = 0;
  contig.backing_id = 100;
  contig.start_position = 0;
  contig.valid_tokens = 37;
  contig.padded_tokens = 48;
  contig.tokens_or_rows = tokens;
  contig.page_table = pages_a;
  const auto out_contig = bf16_bytes_to_floats(run_attention_phase(
      env, ExecutionPhase::kPrefill, std::span(&contig, 1)));
  const auto kv_contig_48 = gather_kv_planes(env, {0, 48, 0, pages_a});

  // Run B: chunked prefill (11 + 17 + 8 = 36) via kPrefill + 1 decode step
  // (pos 36) via real kDecode into disjoint pages [3, 4, 5].
  std::vector<float> out_chunked;
  struct ChunkSpec {
    ExecutionPhase phase = ExecutionPhase::kPrefill;
    std::uint32_t start = 0;
    std::uint32_t len = 0;
    std::uint32_t padded = 0;
    std::uint64_t pt_ver = 1;
    std::vector<std::uint32_t> pages;
  };
  auto append_chunk = [&](ChunkSpec c) {
    RowSubmitSpec r{};
    r.turn_id = 20;
    r.slot_index = 1;
    r.backing_id = 200;
    r.start_position = c.start;
    r.valid_tokens = c.len;
    r.padded_tokens = c.padded;
    r.page_table_version = c.pt_ver;
    r.tokens_or_rows.assign(tokens.begin() + c.start,
                            tokens.begin() + c.start + c.len);
    r.page_table = std::move(c.pages);
    const auto f = bf16_bytes_to_floats(
        run_attention_phase(env, c.phase, std::span(&r, 1)));
    out_chunked.insert(out_chunked.end(), f.begin(), f.end());
  };

  append_chunk({ExecutionPhase::kPrefill, 0, 11, 16, 1, {3}});
  append_chunk({ExecutionPhase::kPrefill, 11, 17, 32, 2, {3, 4}});
  append_chunk({ExecutionPhase::kPrefill, 28, 8, 16, 3, {3, 4, 5}});
  append_chunk({ExecutionPhase::kDecode, 36, 1, 1, 3, {3, 4, 5}});

  const auto kv_chunked_48 = gather_kv_planes(env, {0, 48, 0, pages_b});

  EXPECT_LT(max_abs_diff(out_contig, out_chunked), 2e-2F);

  // Inspect each plane by owner identity:
  // - Layer 0 valid rows [0..36]: contiguous and chunked+decode match bitwise
  //   and differ from the pre-run sentinel pattern.
  // - Layer 0 padding rows [37..47]: MUST match pre-run non-zero sentinels
  //   bitwise on both runs (proving masked padding tails are never written).
  // - Every unrelated owner plane: MUST match pre-run non-zero sentinels
  //   bitwise across all 48 rows.
  std::size_t plane_off = 0;
  bool saw_key = false;
  bool saw_value = false;
  std::size_t unrelated_planes_seen = 0;
  for (const PreparedCachePlane& pl : env.prepared->cache_planes()) {
    if (pl.physical_group_id != 0U) {
      continue;
    }
    const auto rb = static_cast<std::size_t>(pl.row_stride_bytes);
    const std::size_t plane_bytes = rb * 48U;
    if (pl.owner_id == layer0_owner_id) {
      saw_key |= pl.kind == CachePlaneKind::kKey;
      saw_value |= pl.kind == CachePlaneKind::kValue;
      const std::size_t valid_bytes = rb * 37U;
      const std::size_t pad_bytes = rb * 11U;
      EXPECT_EQ(std::memcmp(kv_contig_48.data() + plane_off,
                            kv_chunked_48.data() + plane_off, valid_bytes),
                0)
          << "layer 0 valid KV diverged between contiguous and chunked+decode";
      EXPECT_NE(std::memcmp(kv_contig_48.data() + plane_off,
                            sentinel_a.data() + plane_off, valid_bytes),
                0)
          << "layer 0 valid KV did not overwrite sentinel bytes";
      EXPECT_EQ(
          std::memcmp(kv_contig_48.data() + plane_off + valid_bytes,
                      sentinel_a.data() + plane_off + valid_bytes, pad_bytes),
          0)
          << "contiguous padded prefill clobbered padding tail [37..47]";
      EXPECT_EQ(
          std::memcmp(kv_chunked_48.data() + plane_off + valid_bytes,
                      sentinel_b.data() + plane_off + valid_bytes, pad_bytes),
          0)
          << "chunked prefill + decode clobbered padding tail [37..47]";
    } else {
      ++unrelated_planes_seen;
      EXPECT_EQ(std::memcmp(kv_contig_48.data() + plane_off,
                            sentinel_a.data() + plane_off, plane_bytes),
                0)
          << "unrelated owner plane " << pl.owner_id << " modified in run A";
      EXPECT_EQ(std::memcmp(kv_chunked_48.data() + plane_off,
                            sentinel_b.data() + plane_off, plane_bytes),
                0)
          << "unrelated owner plane " << pl.owner_id << " modified in run B";
    }
    plane_off += plane_bytes;
  }
  EXPECT_TRUE(saw_key);
  EXPECT_TRUE(saw_value);
  EXPECT_GT(unrelated_planes_seen, 0U);
}

TEST(MetalAttentionGpuTest,
     ConcurrentRowsMixedLengthsReorderingAndInFlightOverlap) {
  SyntheticAttentionModelSpec spec{};
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = KernelSelectionMode::kFused;
  opts.attention_decode_mode = AttentionDecodeMode::kSinglePass;
  opts.max_in_flight_submissions = 2;
  opts.command_slots = 2;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 4;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 64;
  auto env = prepare_attention_env(spec, opts, shape);
  ASSERT_EQ(env.runner->max_in_flight_submissions(), 2U);

  // Populate 3 sequences of different lengths: 5, 21, and 53 tokens.
  const std::array<std::uint32_t, 3> lens = {5, 21, 53};
  std::array<std::vector<std::uint32_t>, 3> prompts;
  std::array<std::vector<std::uint32_t>, 3> pages = {
      std::vector<std::uint32_t>{0},
      std::vector<std::uint32_t>{1, 2},
      std::vector<std::uint32_t>{3, 4, 5, 6},
  };
  for (std::size_t s = 0; s < 3; ++s) {
    prompts[s].resize(lens[s]);
    for (std::uint32_t i = 0; i < lens[s]; ++i) {
      prompts[s][i] = static_cast<std::uint32_t>(
          (s * 19U + static_cast<std::size_t>(i) * 5U + 1U) % spec.vocab);
    }
    RowSubmitSpec r{};
    r.turn_id = 100 + s;
    r.slot_index = static_cast<std::uint32_t>(s);
    r.backing_id = 500 + s;
    r.start_position = 0;
    r.valid_tokens = lens[s];
    r.tokens_or_rows = prompts[s];
    r.page_table = pages[s];
    (void)run_attention_phase(env, ExecutionPhase::kPrefill, std::span(&r, 1));
  }

  // Run one concurrent multi-row decode batch in reordered order [2, 0, 1].
  const std::array<std::uint32_t, 3> next_tok = {11, 29, 43};
  std::vector<RowSubmitSpec> batch;
  for (const std::size_t s : {std::size_t{2}, std::size_t{0}, std::size_t{1}}) {
    RowSubmitSpec r{};
    r.turn_id = 100 + s;
    r.slot_index = static_cast<std::uint32_t>(s);
    r.backing_id = 500 + s;
    r.start_position = lens[s];
    r.valid_tokens = 1;
    r.page_table_version = 1;
    r.tokens_or_rows = {next_tok[s]};
    r.page_table = pages[s];
    batch.push_back(std::move(r));
  }
  const auto batch_out =
      run_attention_phase(env, ExecutionPhase::kDecode, batch);

  // Compare each row against an isolated single-row decode.
  const std::size_t row_bytes = static_cast<std::size_t>(spec.hidden) * 2U;
  std::array<std::vector<std::byte>, 3> isolated_outs;
  for (std::size_t idx = 0; idx < 3; ++idx) {
    const std::size_t s = (idx == 0) ? 2U : (idx == 1 ? 0U : 1U);
    RowSubmitSpec single = batch[idx];
    single.slot_index = 3;
    single.backing_id = 900 + s;
    isolated_outs[idx] = run_attention_phase(env, ExecutionPhase::kDecode,
                                             std::span(&single, 1));
    EXPECT_EQ(std::memcmp(batch_out.data() + idx * row_bytes,
                          isolated_outs[idx].data(), row_bytes),
              0)
        << "concurrent row " << idx << " (seq " << s
        << ") diverged from isolated decode";
  }

  // Submit TWO overlapping concurrent in-flight kDecode submissions on
  // disjoint slots/pages simultaneously before waiting on either.
  struct AsyncLatch {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    ErrorCode code = ErrorCode::kIo;
    static void on_done(void* ctx, const Result<void>& st) noexcept {
      auto* self = static_cast<AsyncLatch*>(ctx);
      const std::scoped_lock lock(self->mu);
      self->ok = st.has_value();
      if (!st.has_value()) {
        self->code = st.error().code;
      }
      self->done = true;
      self->cv.notify_all();
    }
    void wait() {
      std::unique_lock lock(mu);
      cv.wait(lock, [&] { return done; });
    }
  };

  std::uint32_t tv0 = 0;
  std::uint32_t tv1 = 0;
  auto rows_a = to_segment_rows(std::span(&batch[0], 1), tv0);  // slot 2
  auto rows_b = to_segment_rows(std::span(&batch[1], 1), tv1);  // slot 0
  std::vector<std::byte> ov_out_a(row_bytes);
  std::vector<std::byte> ov_out_b(row_bytes);
  AttentionSegmentRequest req_a{};
  req_a.phase = ExecutionPhase::kDecode;
  req_a.rows = rows_a;
  req_a.output_bf16 = ov_out_a;
  AttentionSegmentRequest req_b{};
  req_b.phase = ExecutionPhase::kDecode;
  req_b.rows = rows_b;
  req_b.output_bf16 = ov_out_b;

  AsyncLatch latch_a;
  AsyncLatch latch_b;
  ASSERT_TRUE(
      env.runner->submit(req_a, &AsyncLatch::on_done, &latch_a).has_value());
  const auto second = env.runner->submit(req_b, &AsyncLatch::on_done, &latch_b);
  latch_a.wait();
  ASSERT_TRUE(second.has_value()) << second.error().detail;
  latch_b.wait();
  ASSERT_TRUE(latch_a.ok) << static_cast<int>(latch_a.code);
  ASSERT_TRUE(latch_b.ok) << static_cast<int>(latch_b.code);
  EXPECT_EQ(ov_out_a, isolated_outs[0]);
  EXPECT_EQ(ov_out_b, isolated_outs[1]);
}

TEST(MetalAttentionGpuTest,
     MidPageNonzeroSharedPrefixForkCowPreservesOriginalAndMatchesContiguous) {
  SyntheticAttentionModelSpec spec{};
  spec.layers = 1;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = KernelSelectionMode::kFused;
  opts.attention_decode_mode = AttentionDecodeMode::kSinglePass;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 4;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 64;
  auto env = prepare_attention_env(spec, opts, shape);

  // Prefix length 20 -> page 0 full [0..15], page 1 partial [16..19] (4 rows).
  std::vector<std::uint32_t> prefix(20);
  for (std::uint32_t i = 0; i < 20; ++i) {
    prefix[i] = (i * 3U + 5U) % spec.vocab;
  }
  const std::vector<std::uint32_t> tail_a = {7, 8, 9, 10, 11, 12, 13, 14};
  const std::vector<std::uint32_t> tail_b = {51, 52, 53, 54, 55, 56, 57, 58};

  // Sequence A prefill 20 + continue 8 into pages [0, 1].
  RowSubmitSpec a0{};
  a0.turn_id = 1;
  a0.slot_index = 0;
  a0.backing_id = 10;
  a0.start_position = 0;
  a0.valid_tokens = 20;
  a0.tokens_or_rows = prefix;
  a0.page_table = {0, 1};
  (void)run_attention_phase(env, ExecutionPhase::kPrefill, std::span(&a0, 1));

  RowSubmitSpec a1 = a0;
  a1.start_position = 20;
  a1.valid_tokens = 8;
  a1.tokens_or_rows = tail_a;
  (void)run_attention_phase(env, ExecutionPhase::kPrefill, std::span(&a1, 1));

  const auto a_kv_before = gather_kv_planes(env, {0, 28, 0, a1.page_table});

  // Sequence B forks at pos 20: shares page 0 read-only, gets private page 2
  // with inline CoW partial-tail copy of 4 rows from page 1 -> page 2.
  RowSubmitSpec b_fork{};
  b_fork.turn_id = 2;
  b_fork.slot_index = 1;
  b_fork.backing_id = 20;
  b_fork.start_position = 20;
  b_fork.valid_tokens = 8;
  b_fork.tokens_or_rows = tail_b;
  b_fork.page_table = {0, 2};
  b_fork.pending_copies = {BatchStateCopy{
      .kind = BatchStateCopy::Kind::kPartialKvBlock,
      .physical_group_id = 0,
      .src_block_or_slot = 1,
      .dst_block_or_slot = 2,
      .valid_rows = 4,
  }};
  const auto b_fork_out = bf16_bytes_to_floats(run_attention_phase(
      env, ExecutionPhase::kPrefill, std::span(&b_fork, 1)));

  // 1. Original sequence A KV bytes (both shared page 0 and private page 1)
  //    MUST be bitwise unchanged.
  const auto a_kv_after = gather_kv_planes(env, {0, 28, 0, a1.page_table});
  EXPECT_EQ(a_kv_before, a_kv_after);

  // 2. Fresh contiguous replay of [prefix + tail_b] into fresh pages [3, 4]
  //    must match forked tail outputs and forked K/V cache bytes, and a
  //    subsequent real kDecode step at pos 28 must also match.
  std::vector<std::uint32_t> full_b = prefix;
  full_b.insert(full_b.end(), tail_b.begin(), tail_b.end());
  RowSubmitSpec b_ref{};
  b_ref.turn_id = 3;
  b_ref.slot_index = 2;
  b_ref.backing_id = 30;
  b_ref.start_position = 0;
  b_ref.valid_tokens = 28;
  b_ref.tokens_or_rows = full_b;
  b_ref.page_table = {3, 4};
  const auto b_ref_full = bf16_bytes_to_floats(
      run_attention_phase(env, ExecutionPhase::kPrefill, std::span(&b_ref, 1)));
  const std::span<const float> b_ref_tail(
      b_ref_full.data() + static_cast<std::size_t>(20) * spec.hidden,
      static_cast<std::size_t>(8) * spec.hidden);
  EXPECT_LT(max_abs_diff(b_fork_out, b_ref_tail), 2e-2F);

  const auto b_kv_fork = gather_kv_planes(env, {0, 28, 0, b_fork.page_table});
  const auto b_kv_ref = gather_kv_planes(env, {0, 28, 0, b_ref.page_table});
  EXPECT_EQ(b_kv_fork, b_kv_ref);

  RowSubmitSpec b_dec_fork{};
  b_dec_fork.turn_id = 2;
  b_dec_fork.slot_index = 1;
  b_dec_fork.backing_id = 20;
  b_dec_fork.start_position = 28;
  b_dec_fork.valid_tokens = 1;
  b_dec_fork.tokens_or_rows = {77};
  b_dec_fork.page_table = {0, 2};

  RowSubmitSpec b_dec_ref = b_dec_fork;
  b_dec_ref.turn_id = 3;
  b_dec_ref.slot_index = 2;
  b_dec_ref.backing_id = 30;
  b_dec_ref.page_table = {3, 4};

  const auto dec_fork_out = run_attention_phase(env, ExecutionPhase::kDecode,
                                                std::span(&b_dec_fork, 1));
  const auto dec_ref_out = run_attention_phase(env, ExecutionPhase::kDecode,
                                               std::span(&b_dec_ref, 1));
  EXPECT_EQ(dec_fork_out, dec_ref_out);
}

TEST(MetalAttentionGpuTest, SlidingWindowWrapAndPhysicalPageReuse) {
  SyntheticAttentionModelSpec spec{};
  spec.layers = 1;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.sliding_window = 24;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = KernelSelectionMode::kFused;
  opts.attention_decode_mode = AttentionDecodeMode::kSinglePass;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 4;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 64;
  auto env = prepare_attention_env(spec, opts, shape);

  // At decode position 41 with sliding_window = 24, visible keys are [18..41]
  // and excluded keys are [0..17].
  // - seq_b differs from seq_a on ALL excluded positions [0..17] (including
  //   positions 16 and 17 on logical page 1!).
  // - seq_c differs from seq_a ONLY at position 18 (first in-window token).
  std::vector<std::uint32_t> seq_a(42);
  std::vector<std::uint32_t> seq_b(42);
  std::vector<std::uint32_t> seq_c(42);
  for (std::uint32_t i = 0; i < 42; ++i) {
    seq_a[i] = (i * 5U + 1U) % spec.vocab;
    seq_b[i] = (i < 18U) ? ((i * 11U + 27U) % spec.vocab) : seq_a[i];
    seq_c[i] = (i == 18U) ? ((seq_a[i] + 53U) % spec.vocab) : seq_a[i];
  }

  struct Prefill41Spec {
    std::uint64_t id = 0;
    std::uint32_t slot = 0;
    std::span<const std::uint32_t> seq;
    std::vector<std::uint32_t> pages;
  };
  auto prefill_41 = [&](Prefill41Spec ps) {
    RowSubmitSpec p{};
    p.turn_id = ps.id;
    p.slot_index = ps.slot;
    p.backing_id = ps.id;
    p.start_position = 0;
    p.valid_tokens = 41;
    p.tokens_or_rows.assign(ps.seq.begin(), ps.seq.begin() + 41);
    p.page_table = std::move(ps.pages);
    (void)run_attention_phase(env, ExecutionPhase::kPrefill, std::span(&p, 1));
  };
  prefill_41({1, 0, seq_a, {0, 1, 2}});
  prefill_41({2, 1, seq_b, {3, 4, 5}});
  prefill_41({3, 2, seq_c, {6, 7, 8}});

  // (a) Decode A and B with excluded keys [0..17] STILL RESIDENT in the page
  //     table (base=0, earliest_retained=0): sliding_window=24 alone must
  //     exclude [0..17], producing bitwise identical outputs.
  RowSubmitSpec da_full{};
  da_full.turn_id = 1;
  da_full.slot_index = 0;
  da_full.backing_id = 1;
  da_full.start_position = 41;
  da_full.valid_tokens = 1;
  da_full.earliest_retained = 0;
  da_full.page_table_base = 0;
  da_full.page_table_version = 1;
  da_full.tokens_or_rows = {seq_a[41]};
  da_full.page_table = {0, 1, 2};

  RowSubmitSpec db_full = da_full;
  db_full.turn_id = 2;
  db_full.slot_index = 1;
  db_full.backing_id = 2;
  db_full.tokens_or_rows = {seq_b[41]};
  db_full.page_table = {3, 4, 5};

  RowSubmitSpec dc_full = da_full;
  dc_full.turn_id = 3;
  dc_full.slot_index = 2;
  dc_full.backing_id = 3;
  dc_full.tokens_or_rows = {seq_c[41]};
  dc_full.page_table = {6, 7, 8};

  const auto out_a_full =
      run_attention_phase(env, ExecutionPhase::kDecode, std::span(&da_full, 1));
  const auto out_b_full =
      run_attention_phase(env, ExecutionPhase::kDecode, std::span(&db_full, 1));
  const auto out_c_full =
      run_attention_phase(env, ExecutionPhase::kDecode, std::span(&dc_full, 1));

  EXPECT_EQ(out_a_full, out_b_full)
      << "out-of-window resident tokens [0..17] affected sliding-window output";
  EXPECT_NE(out_a_full, out_c_full)
      << "in-window boundary token pos=18 did not affect sliding-window output";

  // (b) Retire logical page 0 from sequence A, RECYCLE physical page 0 by
  //     overwriting it with an unrelated sequence D, then decode A at pos=41
  //     with shifted page_table_base=1, earliest_retained=18, pages={1, 2}.
  RowSubmitSpec overwrite_p0{};
  overwrite_p0.turn_id = 4;
  overwrite_p0.slot_index = 3;
  overwrite_p0.backing_id = 4;
  overwrite_p0.start_position = 0;
  overwrite_p0.valid_tokens = 16;
  overwrite_p0.tokens_or_rows.resize(16);
  for (std::uint32_t i = 0; i < 16; ++i) {
    overwrite_p0.tokens_or_rows[i] = (200U + i * 3U) % spec.vocab;
  }
  overwrite_p0.page_table = {0};
  (void)run_attention_phase(env, ExecutionPhase::kPrefill,
                            std::span(&overwrite_p0, 1));

  RowSubmitSpec da_shifted = da_full;
  da_shifted.earliest_retained = 18;
  da_shifted.page_table_base = 1;
  da_shifted.page_table_version = 2;
  da_shifted.page_table = {1, 2};
  const auto out_a_shifted = run_attention_phase(env, ExecutionPhase::kDecode,
                                                 std::span(&da_shifted, 1));
  EXPECT_EQ(out_a_full, out_a_shifted)
      << "shifted page_table_base after physical page 0 reuse diverged";
}

TEST(MetalAttentionGpuTest, DefaultDecodePreservesShortRowWithLongNeighbour) {
  SyntheticAttentionModelSpec spec{};
  constexpr std::uint32_t kSteps = 32;
  spec.context = 512 + kSteps;
  spec.layers = 1;
  spec.hidden = 1024;
  spec.query_heads = 16;
  spec.kv_heads = 8;
  spec.head_dim = 128;
  spec.rope_dim = 128;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kAttentionLayer;
  opts.attention_input_rows = spec.context;
  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 2;
  shape.max_context_tokens = spec.context;
  shape.max_batch_tokens = 512;
  auto env = prepare_attention_env(spec, opts, shape);
  const auto inputs =
      make_deterministic_x_rows({spec.context, spec.hidden, 777});
  ASSERT_TRUE(env.runner->write_input_rows(0, inputs).has_value());

  // Keep the short request's input, positions and KV pages identical.
  // Only the presence of a second row with a longer history changes.
  std::array<RowSubmitSpec, 2> rows{};
  std::uint32_t next_page = 0;
  for (std::uint32_t i = 0; i < rows.size(); ++i) {
    auto& row = rows[i];
    row.turn_id = i + 1U;
    row.slot_index = i;
    row.backing_id = i + 1U;
    row.valid_tokens = i == 0 ? 128U : 512U;
    row.tokens_or_rows.resize(row.valid_tokens);
    std::iota(row.tokens_or_rows.begin(), row.tokens_or_rows.end(), 0U);
    row.page_table.resize((row.valid_tokens + kSteps) / env.page_tokens);
    std::iota(row.page_table.begin(), row.page_table.end(), next_page);
    next_page += static_cast<std::uint32_t>(row.page_table.size());
    (void)run_attention_phase(env, ExecutionPhase::kPrefill,
                              std::span(&row, 1));
    row.start_position = row.valid_tokens;
    row.valid_tokens = 1U;
  }
  for (std::uint32_t step = 0; step < kSteps; ++step) {
    for (auto& row : rows) {
      row.tokens_or_rows = {static_cast<std::uint32_t>(row.start_position)};
    }
    const auto solo = run_attention_phase(env, ExecutionPhase::kDecode,
                                          std::span(rows).first(1));
    const auto mixed = run_attention_phase(env, ExecutionPhase::kDecode, rows);
    ASSERT_EQ(mixed.size(), 2U * solo.size());
    ASSERT_TRUE(std::equal(solo.begin(), solo.end(), mixed.begin())) << step;
    for (auto& row : rows) {
      ++row.start_position;
    }
  }
}

TEST(MetalAttentionGpuTest,
     StandaloneFusedSinglePassSplitKvAndF16Bf16Agreement) {
  // Exercise head_dim=128 general prefill, grouped/general decode, split-KV
  // decode with inactive partitions, and BF16/FP16 standalone-vs-fused KV
  // representation equivalence (including BF16 rotary rounding before FP16
  // cache storage).
  SyntheticAttentionModelSpec spec{};
  spec.layers = 1;
  spec.hidden = 256;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 128;
  spec.rope_dim = 128;
  spec.rope_theta = 1000000.0;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 4;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 96;
  const auto x_rows = make_deterministic_x_rows({80, spec.hidden, 777});

  struct VariantRun {
    std::vector<std::byte> pre_raw;
    std::vector<std::byte> dec_raw;
    std::vector<float> pre_f32;
    std::vector<float> dec_f32;
    std::vector<std::byte> kv_long;
  };

  auto run_variant = [&](KernelSelectionMode sel, AttentionDecodeMode dec,
                         Encoding kv_enc, runtime::CacheStorageAccess access,
                         std::uint32_t partitions = 0) -> VariantRun {
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    opts.attention_layer_index = 0;
    opts.selection_mode = sel;
    opts.attention_decode_mode = dec;
    opts.kv_cache_encoding = kv_enc;
    opts.kv_cache_access = access;
    opts.attention_input_rows = 96;
    opts.split_kv_partitions = partitions;

    auto env = prepare_attention_env(spec, opts, shape);
    EXPECT_TRUE(env.runner->write_input_rows(0, x_rows).has_value());

    // The short row leaves empty partitions. The long row spans five pages.
    RowSubmitSpec r_short{};
    r_short.turn_id = 1;
    r_short.slot_index = 0;
    r_short.backing_id = 1;
    r_short.start_position = 0;
    r_short.valid_tokens = 3;
    r_short.page_table = {0};

    RowSubmitSpec r_long{};
    r_long.turn_id = 2;
    r_long.slot_index = 1;
    r_long.backing_id = 2;
    r_long.start_position = 0;
    r_long.valid_tokens = 75;
    r_long.page_table = {1, 2, 3, 4, 5};

    std::array<RowSubmitSpec, 2> prefill_rows = {r_short, r_long};
    auto pre_raw = run_attention_phase(env, ExecutionPhase::kPrefill,
                                       std::span(prefill_rows));

    // Concurrent decode of both rows via real ExecutionPhase::kDecode.
    r_short.start_position = 3;
    r_short.valid_tokens = 1;
    r_long.start_position = 75;
    r_long.valid_tokens = 1;
    std::array<RowSubmitSpec, 2> dec_rows = {r_short, r_long};
    auto dec_raw =
        run_attention_phase(env, ExecutionPhase::kDecode, std::span(dec_rows));

    const std::vector<std::uint32_t> long_pages = {1, 2, 3, 4, 5};
    auto kv_long = gather_kv_planes(env, {0, 76, 0, long_pages});

    VariantRun out;
    out.pre_f32 = bf16_bytes_to_floats(pre_raw);
    out.dec_f32 = bf16_bytes_to_floats(dec_raw);
    out.pre_raw = std::move(pre_raw);
    out.dec_raw = std::move(dec_raw);
    out.kv_long = std::move(kv_long);
    return out;
  };

  const auto bf_st = run_variant(
      KernelSelectionMode::kStandalone, AttentionDecodeMode::kSinglePass,
      Encoding::kBF16, runtime::CacheStorageAccess::kPrivateGpu);
  const auto bf_fu =
      run_variant(KernelSelectionMode::kFused, AttentionDecodeMode::kSinglePass,
                  Encoding::kBF16, runtime::CacheStorageAccess::kPrivateGpu);
  const auto bf_sp =
      run_variant(KernelSelectionMode::kFused, AttentionDecodeMode::kSplitKv,
                  Encoding::kBF16, runtime::CacheStorageAccess::kPrivateGpu, 8);
  const auto bf_sp16 = run_variant(
      KernelSelectionMode::kFused, AttentionDecodeMode::kSplitKv,
      Encoding::kBF16, runtime::CacheStorageAccess::kPrivateGpu, 16);
  const auto f16_st = run_variant(
      KernelSelectionMode::kStandalone, AttentionDecodeMode::kSinglePass,
      Encoding::kF16, runtime::CacheStorageAccess::kSharedCpuGpu);
  const auto f16_fu =
      run_variant(KernelSelectionMode::kFused, AttentionDecodeMode::kSinglePass,
                  Encoding::kF16, runtime::CacheStorageAccess::kSharedCpuGpu);
  const auto f16_sp = run_variant(
      KernelSelectionMode::kFused, AttentionDecodeMode::kSplitKv,
      Encoding::kF16, runtime::CacheStorageAccess::kSharedCpuGpu, 8);

  // Standalone and fused preparation MUST store bitwise-identical FP16 K/V
  // bytes (preserving BF16 rotary rounding before FP16 storage) and produce
  // bitwise-identical outputs.
  EXPECT_EQ(f16_st.kv_long, f16_fu.kv_long);
  EXPECT_EQ(f16_st.pre_raw, f16_fu.pre_raw);
  EXPECT_EQ(f16_st.dec_raw, f16_fu.dec_raw);
  EXPECT_EQ(bf_st.kv_long, bf_fu.kv_long);

  EXPECT_LT(max_abs_diff(bf_st.pre_f32, bf_fu.pre_f32), 1e-2F);
  EXPECT_LT(max_abs_diff(bf_st.dec_f32, bf_fu.dec_f32), 1e-2F);
  EXPECT_LT(max_abs_diff(bf_fu.pre_f32, bf_sp.pre_f32), 1e-2F);
  EXPECT_LT(max_abs_diff(bf_fu.dec_f32, bf_sp.dec_f32), 1e-2F);
  EXPECT_LT(max_abs_diff(bf_fu.dec_f32, bf_sp16.dec_f32), 1e-2F);
  EXPECT_LT(max_abs_diff(f16_fu.dec_f32, f16_sp.dec_f32), 1e-2F);
  // BF16 vs F16 KV cache quantization introduces up to ~1 BF16 ULP (~0.03125
  // at magnitude ~4.0) after O projection.
  EXPECT_LE(max_abs_diff(bf_sp.pre_f32, f16_sp.pre_f32), 0.04F);
  EXPECT_LE(max_abs_diff(bf_sp.dec_f32, f16_sp.dec_f32), 0.04F);
}

TEST(MetalAttentionGpuTest,
     UntunedGeometryAndSharedKvProjectionDistinctTransforms) {
  // Non-Qwen3 untuned geometry: head_dim=96, partial RoPE (48),
  // value_reuses_key_projection=true with distinct K norm+RoPE vs V unscaled
  // norm.
  SyntheticAttentionModelSpec spec{};
  spec.family = "untuned-shared-kv";
  spec.layers = 1;
  spec.hidden = 192;
  spec.query_heads = 6;
  spec.kv_heads = 2;
  spec.head_dim = 96;
  spec.rope_dim = 48;
  spec.sliding_window = 32;
  spec.q_norm_kind = models::NormSpec::Kind::kRmsNorm;
  spec.k_norm_kind = models::NormSpec::Kind::kRmsNorm;
  spec.v_norm_kind = models::NormSpec::Kind::kRmsNormUnscaled;
  spec.value_reuses_key_projection = true;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 2;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 32;
  shape.reserved_sessions = 2;
  const auto x_rows = make_deterministic_x_rows({24, spec.hidden, 999});

  auto run_mode = [&](KernelSelectionMode sel, AttentionDecodeMode dec,
                      std::vector<std::byte>& out_kv) {
    MetalExecutionOptions opts{};
    opts.execution_scope = ExecutionScope::kAttentionLayer;
    opts.attention_layer_index = 0;
    opts.selection_mode = sel;
    opts.attention_decode_mode = dec;
    opts.attention_input_rows = 32;
    opts.split_kv_partitions = (dec == AttentionDecodeMode::kSplitKv) ? 4U : 0U;
    auto env = prepare_attention_env(spec, opts, shape);
    EXPECT_TRUE(env.runner->write_input_rows(0, x_rows).has_value());

    RowSubmitSpec pre{};
    pre.turn_id = 1;
    pre.slot_index = 0;
    pre.backing_id = 1;
    pre.start_position = 0;
    pre.valid_tokens = 23;
    pre.page_table = {0, 1};
    const auto pre_out = bf16_bytes_to_floats(
        run_attention_phase(env, ExecutionPhase::kPrefill, std::span(&pre, 1)));

    RowSubmitSpec dec_r = pre;
    dec_r.start_position = 23;
    dec_r.valid_tokens = 1;
    const auto dec_out = bf16_bytes_to_floats(run_attention_phase(
        env, ExecutionPhase::kDecode, std::span(&dec_r, 1)));
    out_kv = gather_kv_planes(env, {0, 24, 0, pre.page_table});
    // Shared weights still produce distinct key and value transforms.
    std::span<const std::byte> keys, values;
    std::span<const std::byte> remaining(out_kv);
    for (const auto& plane : env.prepared->cache_planes()) {
      if (plane.physical_group_id != 0U) {
        continue;
      }
      const auto bytes = 24U * plane.row_stride_bytes;
      if (plane.kind == CachePlaneKind::kKey) {
        keys = remaining.first(bytes);
      } else if (plane.kind == CachePlaneKind::kValue) {
        values = remaining.first(bytes);
      }
      remaining = remaining.subspan(bytes);
    }
    EXPECT_FALSE(keys.empty());
    EXPECT_FALSE(values.empty());
    EXPECT_FALSE(std::ranges::equal(keys, values));
    return std::pair{pre_out, dec_out};
  };

  std::vector<std::byte> kv_st;
  std::vector<std::byte> kv_fu;
  std::vector<std::byte> kv_sp;
  const auto [pre_st, dec_st] =
      run_mode(KernelSelectionMode::kStandalone,
               AttentionDecodeMode::kSinglePass, kv_st);
  const auto [pre_fu, dec_fu] = run_mode(
      KernelSelectionMode::kFused, AttentionDecodeMode::kSinglePass, kv_fu);
  const auto [pre_sp, dec_sp] = run_mode(KernelSelectionMode::kFused,
                                         AttentionDecodeMode::kSplitKv, kv_sp);

  EXPECT_EQ(kv_st, kv_fu);
  EXPECT_LT(max_abs_diff(pre_st, pre_fu), 1e-2F);
  EXPECT_LT(max_abs_diff(dec_st, dec_fu), 1e-2F);
  EXPECT_LT(max_abs_diff(dec_fu, dec_sp), 1e-2F);
}

TEST(MetalAttentionGpuTest,
     InferenceEngineSchedulerBindingsHonestBoundaryAndFailureIsolation) {
  SyntheticAttentionModelSpec spec{};
  spec.layers = 1;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.vocab = 300;
  spec.rope_dim = 32;
  spec.include_tokenizer = true;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kEmbeddingToAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = KernelSelectionMode::kFused;
  opts.attention_decode_mode = AttentionDecodeMode::kSinglePass;

  WorkloadSettings shape{};
  shape.cache_budget_bytes = 64ULL << 20U;
  shape.worker_limit = 2;
  shape.max_context_tokens = 128;
  shape.max_batch_tokens = 32;
  shape.reserved_sessions = 2;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tok;
  auto env = prepare_attention_env(spec, opts, shape, &tok);
  ASSERT_NE(tok, nullptr);

  // Observe the public binding for the first token so the check works with
  // any physical allocation order. The delegate performs the real submission.
  class ObservingBatchExecutor final : public BatchExecutor {
   public:
    explicit ObservingBatchExecutor(std::shared_ptr<const BatchExecutor> inner)
        : inner_(std::move(inner)) {}
    BatchCapabilities capabilities() const noexcept override {
      return inner_->capabilities();
    }
    Result<void> submit_batch(
        const BatchSubmission& submission,
        BatchCompletion&& completion) const noexcept override {
      if (submission.phase == ExecutionPhase::kPrefill) {
        for (const auto& row : submission.rows) {
          if (row.start_position != 0 || row.input_tokens.empty()) {
            continue;
          }
          for (const auto& group : row.private_state.physical_groups) {
            if (group.physical_group_id == 0 && !group.page_table.empty()) {
              token.store(row.input_tokens.front());
              page.store(group.page_table.front());
            }
          }
        }
      }
      return inner_->submit_batch(submission, std::move(completion));
    }
    mutable std::atomic<std::uint32_t> token{UINT32_MAX};
    mutable std::atomic<std::uint32_t> page{UINT32_MAX};

   private:
    std::shared_ptr<const BatchExecutor> inner_;
  };
  auto raw_exec = create_metal_batch_executor(env.prepared);
  ASSERT_TRUE(raw_exec.has_value()) << raw_exec.error().detail;
  auto observer = std::make_shared<ObservingBatchExecutor>(*raw_exec);

  auto pool = std::make_shared<SequenceCachePool>(4);
  EngineConfig ecfg{};
  ecfg.model = env.fx.model;
  ecfg.tokenizer = tok;
  ecfg.prepared_model = env.prepared;
  ecfg.cache_pool = pool;
  ecfg.batch_executor = observer;
  auto engine = InferenceEngine::create(std::move(ecfg));
  ASSERT_TRUE(engine.has_value()) << engine.error().detail;

  auto session = (*engine)->open_session(SessionOptions{});
  ASSERT_TRUE(session.has_value()) << session.error().detail;

  tokenizer::PromptMessage msg{};
  msg.role = tokenizer::MessageRole::kUser;
  msg.content = "hello";
  GenerationOptions gopts{};
  gopts.max_output_tokens = 4;

  auto req = (*session)->submit(msg, gopts);
  ASSERT_TRUE(req.has_value()) << req.error().detail;
  std::array<char, 64> buf{};
  std::string emitted;
  while (const auto n = req->next_output(buf)) {
    emitted.append(buf.data(), *n);
  }
  const auto& result = req->wait();

  // Check the scheduled GPU write against a scoped prefill of the same
  // first token. Snapshot before replay so an early refusal cannot pass.
  ASSERT_NE(observer->page.load(), UINT32_MAX);
  RowSubmitSpec replay{};
  replay.turn_id = 69;
  replay.backing_id = 699;
  replay.valid_tokens = 1;
  replay.tokens_or_rows = {observer->token.load()};
  replay.page_table = {observer->page.load()};
  const auto scheduled = gather_kv_planes(env, {0, 1, 0, replay.page_table});
  (void)run_attention_phase(env, ExecutionPhase::kPrefill,
                            std::span(&replay, 1));
  EXPECT_EQ(scheduled, gather_kv_planes(env, {0, 1, 0, replay.page_table}));
  EXPECT_TRUE(std::ranges::any_of(
      scheduled, [](std::byte b) { return b != std::byte{}; }));

  // 2. Partial attention segment MUST stop honestly with an error and NEVER
  //    fabricate tokens, progress, committed state, or a completed generation.
  EXPECT_TRUE(emitted.empty());
  EXPECT_EQ(result.finish_reason, FinishReason::kError);
  EXPECT_TRUE(result.has_error);
  EXPECT_EQ(result.error_code, ErrorCode::kUnsupported);
  EXPECT_TRUE(result.generated_token_ids.empty());
  EXPECT_FALSE((*session)->cache_handle_id().has_value());

  // 3. Failure isolation after actual attention writes: prefill sequence A,
  //    snapshot its KV bytes, submit invalid requests, verify A's KV is
  //    bitwise intact and a subsequent valid kDecode on A succeeds cleanly.
  std::vector<std::uint32_t> seq_a(20);
  for (std::uint32_t i = 0; i < 20; ++i) {
    seq_a[i] = (i * 9U + 4U) % spec.vocab;
  }
  RowSubmitSpec pre_a{};
  pre_a.turn_id = 70;
  pre_a.slot_index = 0;
  pre_a.backing_id = 700;
  pre_a.start_position = 0;
  pre_a.valid_tokens = 20;
  pre_a.tokens_or_rows = seq_a;
  pre_a.page_table = {2, 3};
  (void)run_attention_phase(env, ExecutionPhase::kPrefill,
                            std::span(&pre_a, 1));
  const auto a_kv_before = gather_kv_planes(env, {0, 20, 0, pre_a.page_table});

  // Invalid request 1: decode phase with valid_tokens == 2.
  {
    std::vector<std::uint32_t> two_toks = {5, 6};
    AttentionSegmentRow bad_row{};
    bad_row.turn_id = 71;
    bad_row.slot_index = 1;
    bad_row.backing_id = 701;
    bad_row.start_position = 20;
    bad_row.valid_tokens = 2;
    bad_row.padded_tokens = 2;
    bad_row.input_tokens = two_toks;
    bad_row.page_table = pre_a.page_table;
    AttentionSegmentRequest bad_req{};
    bad_req.phase = ExecutionPhase::kDecode;
    bad_req.rows = std::span(&bad_row, 1);
    const auto r = env.runner->execute(bad_req);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().code, ErrorCode::kInvalidArgument);
  }

  // Each malformed input must be refused on its own before any KV write.
  {
    std::vector<std::uint32_t> one_tok = {9};
    std::vector<std::uint32_t> bad_pages = {2, 999999U};
    BatchStateCopy bad_cow{};
    bad_cow.kind = BatchStateCopy::Kind::kPartialKvBlock;
    bad_cow.physical_group_id = 0;
    bad_cow.src_block_or_slot = 2;
    bad_cow.dst_block_or_slot = 3;
    bad_cow.valid_rows = 32;  // > page_tokens (16)
    AttentionSegmentRow bad_row{};
    bad_row.turn_id = 72;
    bad_row.slot_index = 1;
    bad_row.backing_id = 702;
    bad_row.start_position = 20;
    bad_row.valid_tokens = 1;
    bad_row.padded_tokens = 1;
    bad_row.input_tokens = one_tok;
    bad_row.page_table = bad_pages;
    AttentionSegmentRequest bad_req{};
    bad_req.phase = ExecutionPhase::kDecode;
    bad_req.rows = std::span(&bad_row, 1);
    const auto expect_refusal = [&] {
      const auto r = env.runner->execute(bad_req);
      ASSERT_FALSE(r.has_value());
      EXPECT_EQ(r.error().code, ErrorCode::kInvalidArgument);
    };
    expect_refusal();
    bad_row.page_table = pre_a.page_table;
    one_tok.front() = spec.vocab;
    expect_refusal();
    one_tok.front() = 9;
    bad_row.pending_copies = std::span(&bad_cow, 1);
    expect_refusal();
  }

  // Sequence A's KV bytes MUST be untouched and follow-up kDecode MUST work.
  const auto a_kv_after = gather_kv_planes(env, {0, 20, 0, pre_a.page_table});
  EXPECT_EQ(a_kv_before, a_kv_after);

  RowSubmitSpec dec_a = pre_a;
  dec_a.start_position = 20;
  dec_a.valid_tokens = 1;
  dec_a.tokens_or_rows = {17};
  const auto dec_a_out = bf16_bytes_to_floats(
      run_attention_phase(env, ExecutionPhase::kDecode, std::span(&dec_a, 1)));
  ASSERT_EQ(dec_a_out.size(), spec.hidden);
  for (const float v : dec_a_out) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST(MetalAttentionGpuTest,
     PersistedArchiveReopensUnchangedAndInvalidatesOnOptionChange) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev.has_value());
  const ReservationLedger ledger(dev->recommended_max_working_set);
  std::stop_source stop;

  SyntheticAttentionModelSpec spec{};
  auto fx = build_synthetic_attention_fixture(spec);

  WorkloadSettings settings{};
  settings.cache_budget_bytes = 64ULL << 20U;
  settings.worker_limit = 2;
  settings.max_context_tokens = 128;
  settings.max_batch_tokens = 32;

  MetalExecutionOptions opts{};
  opts.execution_scope = ExecutionScope::kAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = KernelSelectionMode::kStandalone;
  opts.attention_decode_mode = AttentionDecodeMode::kSinglePass;
  opts.kv_cache_encoding = Encoding::kBF16;

  ExecutionRegistry reg_same;
  reg_same.add(make_metal_execution(opts));
  auto out = configure_model(fx.store, fx.model, *dev, reg_same, settings,
                             stop.get_token());
  ASSERT_TRUE(out.has_value()) << out.error().detail;
  if (!out->plan.has_value()) {
    FAIL() << "configure_model did not produce a plan";
    return;
  }

  // Reopen with identical options: reuses persisted plan without recompiling
  // and preserves both prefill and decode scratch schedules.
  auto reopened = runtime::load_active_configuration(fx.store, fx.model, *dev,
                                                     reg_same, false);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().detail;
  EXPECT_EQ(reopened->plan_id(), out->plan->plan_id());
  const Assessment a_same =
      runtime::assess(*reopened, fx.model, *dev, reg_same, ledger);
  EXPECT_EQ(a_same.status, Assessment::Status::kEligible);

  bool has_decode_step_ref = false;
  for (const runtime::ScheduledStep& st : reopened->decode_schedule().steps) {
    if (!st.scratch_buffer_ids.empty()) {
      has_decode_step_ref = true;
    }
  }
  EXPECT_TRUE(has_decode_step_ref);

  // Changing decode mode, KV encoding, or selection mode invalidates the old
  // plan cleanly.
  MetalExecutionOptions opts_split = opts;
  opts_split.attention_decode_mode = AttentionDecodeMode::kSplitKv;
  ExecutionRegistry reg_split;
  reg_split.add(make_metal_execution(opts_split));
  EXPECT_NE(
      runtime::assess(*reopened, fx.model, *dev, reg_split, ledger).status,
      Assessment::Status::kEligible);

  MetalExecutionOptions opts_f16 = opts;
  opts_f16.kv_cache_encoding = Encoding::kF16;
  ExecutionRegistry reg_f16;
  reg_f16.add(make_metal_execution(opts_f16));
  EXPECT_NE(runtime::assess(*reopened, fx.model, *dev, reg_f16, ledger).status,
            Assessment::Status::kEligible);

  MetalExecutionOptions opts_fused = opts;
  opts_fused.selection_mode = KernelSelectionMode::kFused;
  ExecutionRegistry reg_fused;
  reg_fused.add(make_metal_execution(opts_fused));
  EXPECT_NE(
      runtime::assess(*reopened, fx.model, *dev, reg_fused, ledger).status,
      Assessment::Status::kEligible);
}

}  // namespace
}  // namespace metallm::metal
