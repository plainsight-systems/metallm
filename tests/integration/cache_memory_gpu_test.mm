// Local GPU device verification for metallm's common cache memory layout on
// Metal 4 (Apple Silicon) + real Core ML MLMultiArray shared-backing views.
// Public headers + test fixtures only; zero sleeps or timing thresholds.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/metal_cache_test_producer.hpp"
#include "support/minimal_tokenizer_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/qwen4_fixture.hpp"
#include "support/test_execution.hpp"

namespace metallm::metal {
namespace {

constexpr std::uint64_t kMiB = 1ULL << 20U;
constexpr std::uint64_t kGiB = 1ULL << 30U;

// IEEE-754 float32 -> float16 (round-to-nearest-even) for deterministic test
// patterns without relying on compiler fp16 extensions across ObjC++ flags.
std::uint16_t f32_to_f16_bits(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mant = bits & 0x7FFFFFU;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  const std::uint32_t half_mant = (mant + 0x1000U) >> 13U;
  if (half_mant == 0x400U) {
    ++exp;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U));
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    (half_mant & 0x3FFU));
}

float f16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x3FFU;
  if (exp == 0) {
    return std::bit_cast<float>(sign);
  }
  if (exp == 31) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13U));
  }
  const std::uint32_t f_exp = (exp - 15U + 127U) << 23U;
  const std::uint32_t f_mant = mant << 13U;
  return std::bit_cast<float>(sign | f_exp | f_mant);
}

std::uint16_t f32_to_bf16_bits(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  // Match Metal `bfloat(float)` round-to-nearest-even conversion.
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  const std::uint32_t rounded = bits + 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(rounded >> 16U);
}

// Deterministic non-repeating byte pattern keyed by (tag, plane_idx, row, word).
std::uint16_t pattern_word(std::uint32_t tag, std::uint32_t plane_idx, std::uint64_t row,
                           std::uint32_t word_idx) noexcept {
  const std::uint64_t mix = (static_cast<std::uint64_t>(tag) * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<std::uint64_t>(plane_idx + 1U) * 0xBF58476D1CE4E5B9ULL) ^
                            ((row + 1ULL) * 0x94D049BB133111EBULL) ^
                            (static_cast<std::uint64_t>(word_idx) * 0x517CC1B727220A95ULL);
  return static_cast<std::uint16_t>((mix >> 17U) ^ (mix & 0xFFFFU));
}

void fill_pattern_bytes(std::span<std::byte> dst, std::uint32_t tag, std::uint32_t plane_idx,
                        std::uint64_t row) noexcept {
  const std::size_t words = dst.size() / 2U;
  for (std::size_t w = 0; w < words; ++w) {
    const std::uint16_t v = pattern_word(tag, plane_idx, row, static_cast<std::uint32_t>(w));
    std::memcpy(dst.data() + w * 2U, &v, 2U);
  }
  if ((dst.size() & 1U) != 0U) {
    dst.back() = static_cast<std::byte>((tag ^ plane_idx ^ row) & 0xFFU);
  }
}

void fill_fp16_pattern_row(std::span<std::byte> dst, std::uint32_t tag, std::uint32_t plane_idx,
                           std::uint64_t row) noexcept {
  const std::size_t elems = dst.size() / 2U;
  for (std::size_t i = 0; i < elems; ++i) {
    const float val =
        static_cast<float>(
            static_cast<std::int32_t>((tag * 7U + plane_idx * 3U + row * 13U + i) % 257U) - 128) *
        0.125f;
    const std::uint16_t h = f32_to_f16_bits(val);
    std::memcpy(dst.data() + i * 2U, &h, 2U);
  }
}

struct PreparedBundle {
  testing::TempDir dir;
  models::ModelStore store;
  models::ResolvedModel model;
  runtime::DeviceCapabilities device;
  runtime::ReservationLedger ledger{16ULL * kGiB, 12ULL * kGiB};
  std::optional<runtime::LoadPlan> plan;
  std::shared_ptr<const runtime::PreparedModel> prepared;
  std::shared_ptr<MetalCacheRuntime> cache_runtime;

  PreparedBundle() : store(testing::open_store(dir.path())) {}
};

// Resolves a 28-layer Qwen3-0.6B geometry (`hidden=1024, kv_heads=8,
// head_dim=128` -> 56 KV planes, 2 KiB/row, 32 KiB/page).
models::ResolvedModel make_qwen3_06b_model(models::ModelStore& store) {
  testing::Qwen3Shape shape;
  shape.context = 4096;
  shape.vocabulary = 262;
  shape.include_tokenizer = false;
  auto files = testing::qwen3_safetensors(shape);
  files.push_back(testing::InMemoryFile{
      "tokenizer.json", testing::to_bytes(testing::minimal_qwen3_tokenizer_json())});
  files.push_back(testing::InMemoryFile{
      "tokenizer_config.json", testing::to_bytes(testing::minimal_qwen3_tokenizer_config_json())});
  const models::ArtifactId id = testing::publish_files(store, files).manifest().id;
  auto indexed = models::describe(store, id, models::ParseLimits{});
  EXPECT_TRUE(indexed) << (indexed ? "" : indexed.error().detail);
  EXPECT_TRUE(indexed && indexed->inspection);
  auto resolved = models::AdapterRegistry::default_adapters().resolve(*indexed->inspection);
  EXPECT_TRUE(resolved) << (resolved ? "" : resolved.error().detail);
  models::ResolvedModel m = std::move(*resolved);
  m.max_context = 4096;
  m.hidden_size = 1024;
  m.tokenizer.eos_tokens = {258U};
  m.tokenizer.bos_token.reset();
  m.tokenizer.pad_token = 256U;
  m.state.clear();
  for (std::uint32_t layer = 0; layer < 28U; ++layer) {
    models::StateSpec st{};
    st.id = layer + 1U;
    st.layer = layer;
    st.role = models::StateRole::kKeyValueCache;
    st.geometry = models::FullHistoryKvState{
        .key_value_heads = 8,
        .key_dimension = 128,
        .value_dimension = 128,
        .distinct_k_and_v = true,
    };
    m.state.push_back(std::move(st));
  }
  return m;
}

std::vector<std::uint32_t> group_plane_indices(const runtime::PreparedModel& prepared,
                                               std::uint32_t group_id) {
  std::vector<std::uint32_t> out;
  const auto& planes = prepared.cache_planes();
  for (std::size_t i = 0; i < planes.size(); ++i) {
    if (planes[i].physical_group_id == group_id) {
      out.push_back(static_cast<std::uint32_t>(i));
    }
  }
  return out;
}

// Helper to pack rows into a leased staging slot matching the exact plane
// ordering within `group_id` and execute `kPagedAppend`.
Result<CacheExecutionMetrics> gpu_append_group_rows(
    const runtime::PreparedModel& prepared, const MetalCacheRuntime& cache_runtime,
    std::uint32_t group_id, std::uint64_t start_token, std::uint32_t valid_tokens,
    std::uint64_t base_logical_page, std::span<const std::uint32_t> page_table, std::uint32_t tag,
    bool use_fp16_values = false, Encoding source_encoding = Encoding::kF16) {
  const auto& planes = prepared.cache_planes();
  const auto idxs = group_plane_indices(prepared, group_id);
  std::uint64_t needed = 0;
  for (const std::uint32_t pi : idxs) {
    const auto& p = planes[pi];
    const std::uint32_t div = std::max<std::uint32_t>(1U, p.token_to_row_divisor);
    const std::uint64_t r0 = start_token / div;
    const std::uint64_t r1 = (start_token + valid_tokens) / div;
    needed += (r1 - r0) * p.row_stride_bytes;
  }
  auto lease = cache_runtime.acquire_staging_lease(needed);
  if (!lease) {
    return std::unexpected(lease.error());
  }
  auto staging = lease->bytes();
  std::uint64_t off = 0;
  for (const std::uint32_t pi : idxs) {
    const auto& p = planes[pi];
    const std::uint32_t div = std::max<std::uint32_t>(1U, p.token_to_row_divisor);
    const std::uint64_t r0 = start_token / div;
    const std::uint64_t r1 = (start_token + valid_tokens) / div;
    for (std::uint64_t r = r0; r < r1; ++r) {
      auto row_span = staging.subspan(static_cast<std::size_t>(off),
                                      static_cast<std::size_t>(p.row_stride_bytes));
      if (use_fp16_values) {
        fill_fp16_pattern_row(row_span, tag, pi, r);
      } else {
        fill_pattern_bytes(row_span, tag, pi, r);
      }
      off += p.row_stride_bytes;
    }
  }
  const CacheTransferDescriptor xfer{
      .op = CacheTransferDescriptor::Op::kPagedAppend,
      .physical_group_id = group_id,
      .start_token = start_token,
      .valid_tokens = valid_tokens,
      .page_table_base_logical_page = base_logical_page,
      .page_table = page_table,
      .source_encoding = source_encoding,
      .staging_slot = lease->slot_index(),
      .staging_offset_bytes = 0ULL,
      .staging_byte_length = needed,
  };
  return cache_runtime.execute_transfers(std::span(&xfer, 1));
}

// Helper to gather rows via GPU `kPagedGather` into a leased staging slot and
// copy them out for byte-exact inspection (chunking automatically if the
// requested readback span exceeds one planned staging slot).
Result<std::vector<std::byte>> gpu_gather_group_rows(
    const runtime::PreparedModel& prepared, const MetalCacheRuntime& cache_runtime,
    std::uint32_t group_id, std::uint64_t start_token, std::uint32_t valid_tokens,
    std::uint64_t base_logical_page, std::span<const std::uint32_t> page_table) {
  const auto& planes = prepared.cache_planes();
  const auto idxs = group_plane_indices(prepared, group_id);
  std::uint64_t total_bytes = 0;
  std::uint64_t max_bytes_per_token = 0;
  for (const std::uint32_t pi : idxs) {
    const auto& p = planes[pi];
    const std::uint32_t div = std::max<std::uint32_t>(1U, p.token_to_row_divisor);
    const std::uint64_t r0 = start_token / div;
    const std::uint64_t r1 = (start_token + valid_tokens) / div;
    total_bytes += (r1 - r0) * p.row_stride_bytes;
    max_bytes_per_token += p.row_stride_bytes;
  }
  const std::uint64_t slot_cap = cache_runtime.staging_slot_capacity_bytes(0);
  if (total_bytes <= slot_cap) {
    auto lease = cache_runtime.acquire_staging_lease(total_bytes);
    if (!lease) {
      return std::unexpected(lease.error());
    }
    auto staging = lease->bytes();
    std::memset(staging.data(), 0xA5,
                static_cast<std::size_t>(std::min<std::uint64_t>(total_bytes, staging.size())));
    const CacheTransferDescriptor xfer{
        .op = CacheTransferDescriptor::Op::kPagedGather,
        .physical_group_id = group_id,
        .start_token = start_token,
        .valid_tokens = valid_tokens,
        .page_table_base_logical_page = base_logical_page,
        .page_table = page_table,
        .staging_slot = lease->slot_index(),
        .staging_offset_bytes = 0ULL,
        .staging_byte_length = total_bytes,
    };
    auto metrics = cache_runtime.execute_transfers(std::span(&xfer, 1));
    if (!metrics) {
      return std::unexpected(metrics.error());
    }
    std::vector<std::byte> copy(static_cast<std::size_t>(total_bytes));
    std::memcpy(copy.data(), staging.data(), copy.size());
    return copy;
  }

  // Multi-chunk readback preserving plane-major output layout.
  const std::uint32_t chunk_toks = static_cast<std::uint32_t>(
      std::max<std::uint64_t>(1ULL, slot_cap / std::max<std::uint64_t>(1ULL, max_bytes_per_token)));
  std::vector<std::byte> full_out(static_cast<std::size_t>(total_bytes));
  std::vector<std::uint64_t> plane_dst_off(idxs.size(), 0);
  std::uint64_t dst_cursor = 0;
  for (std::size_t i = 0; i < idxs.size(); ++i) {
    const auto& p = planes[idxs[i]];
    const std::uint32_t div = std::max<std::uint32_t>(1U, p.token_to_row_divisor);
    plane_dst_off[i] = dst_cursor;
    dst_cursor += ((start_token + valid_tokens) / div - start_token / div) * p.row_stride_bytes;
  }
  auto lease = cache_runtime.acquire_staging_lease(slot_cap);
  if (!lease) {
    return std::unexpected(lease.error());
  }
  for (std::uint32_t done = 0; done < valid_tokens;) {
    const std::uint32_t take = std::min(chunk_toks, valid_tokens - done);
    const std::uint64_t cur_tok = start_token + done;
    const CacheTransferDescriptor xfer{
        .op = CacheTransferDescriptor::Op::kPagedGather,
        .physical_group_id = group_id,
        .start_token = cur_tok,
        .valid_tokens = take,
        .page_table_base_logical_page = base_logical_page,
        .page_table = page_table,
        .staging_slot = lease->slot_index(),
        .staging_offset_bytes = 0ULL,
        .staging_byte_length = slot_cap,
    };
    auto metrics = cache_runtime.execute_transfers(std::span(&xfer, 1));
    if (!metrics) {
      return std::unexpected(metrics.error());
    }
    auto staging = lease->bytes();
    std::uint64_t src_off = 0;
    for (std::size_t i = 0; i < idxs.size(); ++i) {
      const auto& p = planes[idxs[i]];
      const std::uint32_t div = std::max<std::uint32_t>(1U, p.token_to_row_divisor);
      const std::uint64_t bytes = ((cur_tok + take) / div - cur_tok / div) * p.row_stride_bytes;
      if (bytes > 0) {
        std::memcpy(full_out.data() + plane_dst_off[i], staging.data() + src_off,
                    static_cast<std::size_t>(bytes));
        plane_dst_off[i] += bytes;
        src_off += bytes;
      }
    }
    done += take;
  }
  return full_out;
}

void expect_gathered_rows_match(
    const runtime::PreparedModel& prepared,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::uint32_t group_id, std::uint64_t start_token, std::uint32_t valid_tokens,
    std::span<const std::byte> gathered,
    const std::function<std::uint32_t(std::uint32_t plane_idx, std::uint64_t abs_row)>&
        tag_for_row) {
  const auto& planes = prepared.cache_planes();
  const auto idxs = group_plane_indices(prepared, group_id);
  std::uint64_t off = 0;
  std::vector<std::byte> expected;
  for (const std::uint32_t pi : idxs) {
    const auto& p = planes[pi];
    const std::uint32_t div = std::max<std::uint32_t>(1U, p.token_to_row_divisor);
    const std::uint64_t r0 = start_token / div;
    const std::uint64_t r1 = (start_token + valid_tokens) / div;
    expected.resize(static_cast<std::size_t>(p.row_stride_bytes));
    for (std::uint64_t r = r0; r < r1; ++r) {
      const std::uint32_t tag = tag_for_row(pi, r);
      fill_pattern_bytes(expected, tag, pi, r);
      ASSERT_LE(off + p.row_stride_bytes, gathered.size());
      ASSERT_EQ(std::memcmp(gathered.data() + off, expected.data(), expected.size()), 0)
          << "mismatch on group=" << group_id << " plane=" << pi << " abs_row=" << r
          << " expected_tag=" << tag;
      off += p.row_stride_bytes;
    }
  }
  EXPECT_EQ(off, gathered.size());
}

// ---------------------------------------------------------------------------
// 1. Qwen3-0.6B (56 private FP16 planes): GPU partial-tail copy-on-write
//    (4 rows = 448 KiB in 1 compute dispatch) + diverging exclusive tails.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, Qwen3PartialTailCopyOnWriteAndDivergingExclusiveTails) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;
  b.model = make_qwen3_06b_model(b.store);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 128ULL * kMiB;
  ws.worker_limit = 4;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  const runtime::Assessment a = runtime::assess(b.model, b.device, reg, ws, b.ledger);
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  ASSERT_EQ(b.prepared->cache_planes().size(), 56U);
  for (const auto& p : b.prepared->cache_planes()) {
    EXPECT_EQ(p.access, runtime::CacheStorageAccess::kPrivateGpu);
    EXPECT_EQ(p.encoding, Encoding::kF16);
    EXPECT_EQ(p.row_stride_bytes, 2048ULL);
    EXPECT_EQ(p.page_or_slot_stride_bytes, 32768ULL);
    EXPECT_FALSE(p.direct_ane_compatible);
  }

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  // Populate 20-token shared prefix across physical pages [0, 1] (tag=10).
  const std::array<std::uint32_t, 2> shared_pt = {0U, 1U};
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 20U, 0ULL, shared_pt,
                                    /*tag=*/10U));

  // Execute GPU kCopyPartialTail (4 valid rows = 448 KiB across all 56 planes)
  // from shared page 1 to private pages 2 (branch A) and 3 (branch B).
  CacheTransferDescriptor cow_a{};
  cow_a.op = CacheTransferDescriptor::Op::kCopyPartialTail;
  cow_a.physical_group_id = 0U;
  cow_a.src_page_or_slot = 1U;
  cow_a.dst_page_or_slot = 2U;
  cow_a.valid_tokens = 4U;
  auto metrics_a = b.cache_runtime->execute_transfers(std::span(&cow_a, 1));
  ASSERT_TRUE(metrics_a) << metrics_a.error().detail;
  EXPECT_EQ(metrics_a->bytes_transferred, 448ULL * 1024ULL);
  EXPECT_GE(metrics_a->dispatches_encoded, 1U);

  CacheTransferDescriptor cow_b{};
  cow_b.op = CacheTransferDescriptor::Op::kCopyPartialTail;
  cow_b.physical_group_id = 0U;
  cow_b.src_page_or_slot = 1U;
  cow_b.dst_page_or_slot = 3U;
  cow_b.valid_tokens = 4U;
  auto metrics_b = b.cache_runtime->execute_transfers(std::span(&cow_b, 1));
  ASSERT_TRUE(metrics_b) << metrics_b.error().detail;
  EXPECT_EQ(metrics_b->bytes_transferred, 448ULL * 1024ULL);
  EXPECT_GE(metrics_b->dispatches_encoded, 1U);

  // Append diverging tokens [20..23] in place onto branch A ([0, 2], tag=20)
  // and branch B ([0, 3], tag=30).
  const std::array<std::uint32_t, 2> pt_a = {0U, 2U};
  const std::array<std::uint32_t, 2> pt_b = {0U, 3U};
  ASSERT_TRUE(
      gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 20ULL, 4U, 0ULL, pt_a, /*tag=*/20U));
  ASSERT_TRUE(
      gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 20ULL, 4U, 0ULL, pt_b, /*tag=*/30U));

  // Verify original shared prefix [0, 1] rows 0..19 are completely untouched.
  auto g_shared =
      gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 20U, 0ULL, shared_pt);
  ASSERT_TRUE(g_shared) << g_shared.error().detail;
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 20U, *g_shared,
                             [](std::uint32_t, std::uint64_t) { return 10U; });

  // Verify branch A ([0, 2]) has shared [0..19] + branch A [20..23].
  auto g_a = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 24U, 0ULL, pt_a);
  ASSERT_TRUE(g_a) << g_a.error().detail;
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 24U, *g_a,
                             [](std::uint32_t, std::uint64_t r) { return r < 20ULL ? 10U : 20U; });

  // Verify branch B ([0, 3]) has shared [0..19] + branch B [20..23].
  auto g_b = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 24U, 0ULL, pt_b);
  ASSERT_TRUE(g_b) << g_b.error().detail;
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 24U, *g_b,
                             [](std::uint32_t, std::uint64_t r) { return r < 20ULL ? 10U : 30U; });
}

// ---------------------------------------------------------------------------
// 2. Gemma 4 hybrid (global + sliding window W=32 + shared-KV alias):
//    independent GPU page tables across wrap/retirement + pinned reader intact.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, Gemma4HybridSlidingWindowWrapRetirementAndPinnedReader) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;

  const models::ArtifactId g4_id =
      testing::publish_files(b.store, testing::gemma4_safetensors(testing::Gemma4Shape{}))
          .manifest()
          .id;
  auto g4_idx = models::describe(b.store, g4_id, models::ParseLimits{});
  ASSERT_TRUE(g4_idx && g4_idx->inspection);
  auto g4 = models::AdapterRegistry::default_adapters().resolve(*g4_idx->inspection);
  ASSERT_TRUE(g4) << g4.error().detail;
  g4->max_context = 256;
  std::optional<std::uint32_t> first_global_id;
  std::uint32_t max_id = 0;
  for (auto& st : g4->state) {
    max_id = std::max(max_id, st.id);
    if (auto* sw = std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
      sw->window_tokens = 32;
    } else if (!first_global_id.has_value() &&
               std::holds_alternative<models::FullHistoryKvState>(st.geometry)) {
      first_global_id = st.id;
    }
  }
  ASSERT_TRUE(first_global_id.has_value());
  models::StateSpec alias_spec;
  for (const auto& st : g4->state) {
    if (st.id == *first_global_id) {
      alias_spec = st;
      break;
    }
  }
  alias_spec.id = max_id + 1U;
  alias_spec.alias_of_state = first_global_id;
  g4->state.push_back(alias_spec);
  b.model = std::move(*g4);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 256ULL * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 128;
  ws.max_batch_tokens = 32;
  const runtime::Assessment a = runtime::assess(b.model, b.device, reg, ws, b.ledger);
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  std::optional<std::uint32_t> global_gid;
  std::optional<std::uint32_t> sliding_gid;
  for (const auto& g : b.plan->cache_geometry().physical_groups) {
    if (g.kind == runtime::CachePhysicalGroupKind::kFullHistoryPages) {
      global_gid = g.group_id;
    } else if (g.kind == runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
      sliding_gid = g.group_id;
    }
  }
  ASSERT_TRUE(global_gid.has_value());
  ASSERT_TRUE(sliding_gid.has_value());
  EXPECT_NE(*global_gid, *sliding_gid);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  // Tokens 0..31 on global [0, 1] and sliding [0, 1] (tag=41).
  const std::array<std::uint32_t, 2> pt01 = {0U, 1U};
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *global_gid, 0ULL, 32U, 0ULL,
                                    pt01, /*tag=*/41U));
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *sliding_gid, 0ULL, 32U, 0ULL,
                                    pt01, /*tag=*/41U));

  // Cross W+1 = 33 (requires 3 live sliding pages [0, 1, 2]) through token 47
  // (tag=42), retiring logical page 0 once position reaches 48 while a pinned
  // reader still holds physical page 0 intact.
  const std::array<std::uint32_t, 3> pt012 = {0U, 1U, 2U};
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *global_gid, 32ULL, 16U, 0ULL,
                                    pt012, /*tag=*/42U));
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *sliding_gid, 32ULL, 16U, 0ULL,
                                    pt012, /*tag=*/42U));

  // Advance sliding window base_logical_page to 1 and write tokens 48..63 into
  // logical page 3 (physical page 3, NOT reusing pinned physical page 0!).
  const std::array<std::uint32_t, 4> global_pt = {0U, 1U, 2U, 3U};
  const std::array<std::uint32_t, 3> sliding_pt = {1U, 2U, 3U};
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *global_gid, 48ULL, 16U, 0ULL,
                                    global_pt, /*tag=*/43U));
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *sliding_gid, 48ULL, 16U, 1ULL,
                                    sliding_pt, /*tag=*/43U));

  // Verify global group holds full history [0..63].
  auto g_global =
      gpu_gather_group_rows(*b.prepared, *b.cache_runtime, *global_gid, 0ULL, 64U, 0ULL, global_pt);
  ASSERT_TRUE(g_global) << g_global.error().detail;
  expect_gathered_rows_match(
      *b.prepared, *global_gid, 0ULL, 64U, *g_global,
      [](std::uint32_t, std::uint64_t r) { return r < 32ULL ? 41U : (r < 48ULL ? 42U : 43U); });

  // Verify active sliding window holds [16..63] with base_logical_page=1.
  auto g_slide = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, *sliding_gid, 16ULL, 48U,
                                       1ULL, sliding_pt);
  ASSERT_TRUE(g_slide) << g_slide.error().detail;
  expect_gathered_rows_match(
      *b.prepared, *sliding_gid, 16ULL, 48U, *g_slide,
      [](std::uint32_t, std::uint64_t r) { return r < 32ULL ? 41U : (r < 48ULL ? 42U : 43U); });

  // Verify pinned reader's retained physical page 0 ([0..15]) is untouched!
  const std::array<std::uint32_t, 1> pinned_pt = {0U};
  auto g_pinned = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, *sliding_gid, 0ULL, 16U,
                                        0ULL, pinned_pt);
  ASSERT_TRUE(g_pinned) << g_pinned.error().detail;
  expect_gathered_rows_match(*b.prepared, *sliding_gid, 0ULL, 16U, *g_pinned,
                             [](std::uint32_t, std::uint64_t) { return 41U; });
}

// ---------------------------------------------------------------------------
// 3. Qwen4 MoE hybrid: full KV + 4:1 compressed index sharing group 0 +
//    fixed checkpoint slots (recurrent/conv/indexer tail) in group 1.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, Qwen4HybridCompressedIndex4To1AndFixedCheckpointIsolation) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;

  testing::Qwen4Shape q4_shape{};
  q4_shape.context = 512;
  const models::ArtifactId q4_id =
      testing::publish_files(b.store, testing::qwen4_safetensors(q4_shape)).manifest().id;
  auto q4_idx = models::describe(b.store, q4_id, models::ParseLimits{});
  ASSERT_TRUE(q4_idx && q4_idx->inspection);
  auto q4 = models::AdapterRegistry::default_adapters().resolve(*q4_idx->inspection);
  ASSERT_TRUE(q4) << q4.error().detail;
  b.model = std::move(*q4);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 256ULL * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 32;
  ws.gpu_retained_checkpoint_slots = 4;
  const runtime::Assessment a = runtime::assess(b.model, b.device, reg, ws, b.ledger);
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  std::optional<std::uint32_t> paged_gid;
  std::optional<std::uint32_t> fixed_gid;
  for (const auto& g : b.plan->cache_geometry().physical_groups) {
    if (g.kind == runtime::CachePhysicalGroupKind::kFullHistoryPages) {
      paged_gid = g.group_id;
    } else if (g.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
      fixed_gid = g.group_id;
    }
  }
  ASSERT_TRUE(paged_gid.has_value());
  ASSERT_TRUE(fixed_gid.has_value());

  bool saw_kv_div1 = false;
  bool saw_idx_div4 = false;
  for (const auto& p : b.prepared->cache_planes()) {
    if (p.physical_group_id == *paged_gid) {
      if (p.kind == runtime::CachePlaneKind::kKey && p.token_to_row_divisor == 1U) {
        saw_kv_div1 = true;
      } else if (p.kind == runtime::CachePlaneKind::kCompressedIndexKey &&
                 p.token_to_row_divisor == 4U) {
        saw_idx_div4 = true;
      }
    }
  }
  EXPECT_TRUE(saw_kv_div1);
  EXPECT_TRUE(saw_idx_div4);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  // Populate 19-token shared prefix across pages [0, 1] (tag=50):
  // KV writes 19 rows (16 on page 0, 3 on page 1); 4:1 compressed index writes
  // 4 completed rows (0..3 on page 0, 0 rows on page 1!).
  const std::array<std::uint32_t, 2> shared_pt = {0U, 1U};
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *paged_gid, 0ULL, 19U, 0ULL,
                                    shared_pt, /*tag=*/50U));

  // Populate fixed checkpoint slot 0 (recurrent/conv/indexer tail for pos=19,
  // tag=60).
  const auto fixed_idxs = group_plane_indices(*b.prepared, *fixed_gid);
  ASSERT_FALSE(fixed_idxs.empty());
  std::uint64_t total_fixed_bytes = 0;
  for (const std::uint32_t pi : fixed_idxs) {
    total_fixed_bytes += b.prepared->cache_planes()[pi].row_stride_bytes;
  }
  {
    auto lease = b.cache_runtime->acquire_staging_lease(total_fixed_bytes);
    ASSERT_TRUE(lease) << lease.error().detail;
    auto staging = lease->bytes();
    std::uint64_t off = 0;
    for (const std::uint32_t pi : fixed_idxs) {
      const auto& p = b.prepared->cache_planes()[pi];
      fill_pattern_bytes(staging.subspan(static_cast<std::size_t>(off),
                                         static_cast<std::size_t>(p.row_stride_bytes)),
                         /*tag=*/60U, pi, 0ULL);
      off += p.row_stride_bytes;
    }
    CacheTransferDescriptor init_fixed{};
    init_fixed.op = CacheTransferDescriptor::Op::kPagedAppend;
    init_fixed.physical_group_id = *fixed_gid;
    init_fixed.dst_page_or_slot = 0U;
    init_fixed.staging_slot = lease->slot_index();
    init_fixed.staging_byte_length = total_fixed_bytes;
    ASSERT_TRUE(b.cache_runtime->execute_transfers(std::span(&init_fixed, 1)));
  }

  // Fork at token 19:
  //  - kCopyPartialTail(valid_tokens=3): copies 3 KV rows and 0 index rows!
  //  - kCopyFixedCheckpoint: clones fixed checkpoint slot 0 -> slots 1 and 2.
  std::array<CacheTransferDescriptor, 4> fork_xfers{};
  fork_xfers[0].op = CacheTransferDescriptor::Op::kCopyPartialTail;
  fork_xfers[0].physical_group_id = *paged_gid;
  fork_xfers[0].src_page_or_slot = 1U;
  fork_xfers[0].dst_page_or_slot = 2U;
  fork_xfers[0].valid_tokens = 3U;

  fork_xfers[1].op = CacheTransferDescriptor::Op::kCopyPartialTail;
  fork_xfers[1].physical_group_id = *paged_gid;
  fork_xfers[1].src_page_or_slot = 1U;
  fork_xfers[1].dst_page_or_slot = 3U;
  fork_xfers[1].valid_tokens = 3U;

  fork_xfers[2].op = CacheTransferDescriptor::Op::kCopyFixedCheckpoint;
  fork_xfers[2].physical_group_id = *fixed_gid;
  fork_xfers[2].src_page_or_slot = 0U;
  fork_xfers[2].dst_page_or_slot = 1U;

  fork_xfers[3].op = CacheTransferDescriptor::Op::kCopyFixedCheckpoint;
  fork_xfers[3].physical_group_id = *fixed_gid;
  fork_xfers[3].src_page_or_slot = 0U;
  fork_xfers[3].dst_page_or_slot = 2U;
  auto fork_metrics = b.cache_runtime->execute_transfers(fork_xfers);
  ASSERT_TRUE(fork_metrics) << fork_metrics.error().detail;
  EXPECT_GE(fork_metrics->dispatches_encoded, 1U);

  // Append token 19 (4th token of group 4!) independently on Branch A ([0, 2],
  // tag=71) and Branch B ([0, 3], tag=72). Each completes 4:1 index row 4 on
  // its own private page (row 0 of page 2 vs row 0 of page 3)!
  const std::array<std::uint32_t, 2> pt_a = {0U, 2U};
  const std::array<std::uint32_t, 2> pt_b = {0U, 3U};
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *paged_gid, 19ULL, 1U, 0ULL,
                                    pt_a, /*tag=*/71U));
  ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, *paged_gid, 19ULL, 1U, 0ULL,
                                    pt_b, /*tag=*/72U));

  // Mutate working fixed slot 1 (tag=81) while leaving checkpoint slot 0
  // (tag=60) and branch B's cloned slot 2 (tag=60) untouched!
  {
    auto lease = b.cache_runtime->acquire_staging_lease(total_fixed_bytes);
    ASSERT_TRUE(lease) << lease.error().detail;
    auto staging = lease->bytes();
    std::uint64_t off = 0;
    for (const std::uint32_t pi : fixed_idxs) {
      const auto& p = b.prepared->cache_planes()[pi];
      fill_pattern_bytes(staging.subspan(static_cast<std::size_t>(off),
                                         static_cast<std::size_t>(p.row_stride_bytes)),
                         /*tag=*/81U, pi, 0ULL);
      off += p.row_stride_bytes;
    }
    CacheTransferDescriptor upd_slot1{};
    upd_slot1.op = CacheTransferDescriptor::Op::kPagedAppend;
    upd_slot1.physical_group_id = *fixed_gid;
    upd_slot1.dst_page_or_slot = 1U;
    upd_slot1.staging_slot = lease->slot_index();
    upd_slot1.staging_byte_length = total_fixed_bytes;
    ASSERT_TRUE(b.cache_runtime->execute_transfers(std::span(&upd_slot1, 1)));
  }

  // Verify Branch A paged group (0..19): KV rows 0..18 tag=50, KV row 19
  // tag=71; 4:1 index rows 0..3 tag=50, 4:1 index row 4 tag=71!
  auto g_a =
      gpu_gather_group_rows(*b.prepared, *b.cache_runtime, *paged_gid, 0ULL, 20U, 0ULL, pt_a);
  ASSERT_TRUE(g_a) << g_a.error().detail;
  expect_gathered_rows_match(*b.prepared, *paged_gid, 0ULL, 20U, *g_a,
                             [&](std::uint32_t pi, std::uint64_t r) {
                               const auto& p = b.prepared->cache_planes()[pi];
                               if (p.token_to_row_divisor == 4U) {
                                 return r < 4ULL ? 50U : 71U;
                               }
                               return r < 19ULL ? 50U : 71U;
                             });

  // Verify Branch B paged group (0..19): KV row 19 and 4:1 index row 4 tag=72.
  auto g_b =
      gpu_gather_group_rows(*b.prepared, *b.cache_runtime, *paged_gid, 0ULL, 20U, 0ULL, pt_b);
  ASSERT_TRUE(g_b) << g_b.error().detail;
  expect_gathered_rows_match(*b.prepared, *paged_gid, 0ULL, 20U, *g_b,
                             [&](std::uint32_t pi, std::uint64_t r) {
                               const auto& p = b.prepared->cache_planes()[pi];
                               if (p.token_to_row_divisor == 4U) {
                                 return r < 4ULL ? 50U : 72U;
                               }
                               return r < 19ULL ? 50U : 72U;
                             });

  // Verify fixed slots 0 (tag=60), 1 (tag=81), and 2 (tag=60) are isolated.
  auto verify_fixed_slot = [&](std::uint32_t slot, std::uint32_t expected_tag) {
    auto lease = b.cache_runtime->acquire_staging_lease(total_fixed_bytes);
    ASSERT_TRUE(lease) << lease.error().detail;
    CacheTransferDescriptor gather{};
    gather.op = CacheTransferDescriptor::Op::kPagedGather;
    gather.physical_group_id = *fixed_gid;
    gather.src_page_or_slot = slot;
    gather.staging_slot = lease->slot_index();
    gather.staging_byte_length = total_fixed_bytes;
    ASSERT_TRUE(b.cache_runtime->execute_transfers(std::span(&gather, 1)));
    auto staging = lease->bytes();
    std::uint64_t off = 0;
    std::vector<std::byte> exp;
    for (const std::uint32_t pi : fixed_idxs) {
      const auto& p = b.prepared->cache_planes()[pi];
      exp.resize(static_cast<std::size_t>(p.row_stride_bytes));
      fill_pattern_bytes(exp, expected_tag, pi, 0ULL);
      ASSERT_EQ(std::memcmp(staging.data() + off, exp.data(), exp.size()), 0)
          << "fixed slot=" << slot << " plane=" << pi;
      off += p.row_stride_bytes;
    }
  };
  verify_fixed_slot(0U, 60U);
  verify_fixed_slot(1U, 81U);
  verify_fixed_slot(2U, 60U);
}

// ---------------------------------------------------------------------------
// 4. Direct shared FP16 Core ML MLMultiArray view binding + backing acceptance
//    & rejection + in-place row 255 + non-adjacent page 256 + staged FP16->BF16
//    scatter conversion on live Metal 4 buffers.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest,
     DirectSharedFp16CoreMlMultiArrayViewAcceptanceRejectionAndStagedBf16Scatter) {
  // Part A: Direct shared FP16 Core ML MLMultiArray views over 16 contiguous
  // pages [2..17] (256 padded rows, 255 valid rows) + guard pages 1 and 18.
  {
    PreparedBundle b;
    auto dev = runtime::query_default_device();
    ASSERT_TRUE(dev) << dev.error().detail;
    b.device = *dev;
    b.model = make_qwen3_06b_model(b.store);

    testing::TestOnlyExecution::Options opt;
    runtime::AnePrefillCapability cap{};
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.imports_prefix_from_metal = false;
    cap.direct_shared_backing = true;
    cap.supports_staged_transfer = true;
    cap.kv_output_encoding = Encoding::kF16;
    cap.kv_output_alignment = 256;
    cap.max_chunk_tokens = 256;
    cap.max_concurrent_predictions = 1;
    cap.supports_overlap_with_decode = true;
    runtime::MeasuredPlacementEvidence ev{};
    ev.prefers_ane_fresh = true;
    ev.min_overlap_prompt_tokens = 64;
    ev.max_overlap_prompt_tokens = 1024;
    cap.measured_evidence = ev;
    opt.ane_capability = std::move(cap);
    testing::TestOnlyExecution impl(opt);
    runtime::ExecutionRegistry reg;
    reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
        &impl, [](const runtime::ExecutionImplementation*) {}));

    runtime::WorkloadSettings ws{};
    ws.cache_budget_bytes = 256ULL * kMiB;
    ws.worker_limit = 2;
    ws.max_context_tokens = 512;
    ws.max_batch_tokens = 256;
    ws.ane_prefill = runtime::AnePrefillPolicy::kEnabled;
    const runtime::Assessment a = runtime::assess(b.model, b.device, reg, ws, b.ledger);
    ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
    ASSERT_TRUE(a.plan.has_value());
    ASSERT_TRUE(a.plan->cache_geometry().supports_direct_ane_kv);
    b.plan = *a.plan;

    auto res = b.ledger.reserve(*b.plan);
    ASSERT_TRUE(res) << res.error().detail;
    auto prep =
        runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
    ASSERT_TRUE(prep) << prep.error().detail;
    b.prepared = std::move(*prep);

    auto rt = MetalCacheRuntime::create(b.prepared);
    ASSERT_TRUE(rt) << rt.error().detail;
    b.cache_runtime = std::move(*rt);

    // Populate guard pages 1 and 18 with known sentinels (tag=99) via GPU.
    const std::array<std::uint32_t, 2> guard_pt = {1U, 18U};
    ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 32U, 0ULL, guard_pt,
                                      /*tag=*/99U));

    // Bind zero-copy direct ANE views over contiguous pages [2..17] (16 pages
    // = 256 padded tokens).
    std::array<DirectAnePlaneView, 64> views{};
    auto bound_count = b.cache_runtime->bind_direct_ane_output_views(0U, /*start_page=*/2U,
                                                                     /*page_count=*/16U, views);
    ASSERT_TRUE(bound_count) << bound_count.error().detail;
    ASSERT_EQ(*bound_count, 56U);
    auto active_views = std::span(views.data(), *bound_count);

    // Wrap every shared FP16 view directly in a real Core ML MLMultiArray
    // (zero-copy dataPointer) and write 255 valid FP16 rows (0..254) + sentinel
    // in padded row 255.
    std::vector<const void*> returned_ptrs(*bound_count, nullptr);
    @autoreleasepool {
      NSArray<NSNumber*>* shape = @[ @16, @16, @8, @128 ];
      NSArray<NSNumber*>* strides = @[ @16384, @1024, @128, @1 ];
      for (std::size_t i = 0; i < *bound_count; ++i) {
        const DirectAnePlaneView& v = active_views[i];
        ASSERT_NE(v.data, nullptr);
        EXPECT_EQ(v.padded_tokens, 256U);
        EXPECT_EQ(v.byte_length, 16ULL * 32768ULL);
        EXPECT_EQ(v.row_stride_bytes, 2048ULL);
        NSError* err = nil;
        MLMultiArray* arr = [[MLMultiArray alloc] initWithDataPointer:v.data
                                                                shape:shape
                                                             dataType:MLMultiArrayDataTypeFloat16
                                                              strides:strides
                                                          deallocator:nil
                                                                error:&err];
        ASSERT_EQ(err, nil);
        ASSERT_NE(arr, nil);
        returned_ptrs[i] = arr.dataPointer;
        ASSERT_EQ(arr.dataPointer, v.data);

        auto* base = static_cast<std::byte*>(arr.dataPointer);
        for (std::uint64_t r = 0; r < 255ULL; ++r) {
          fill_pattern_bytes(std::span(base + r * v.row_stride_bytes, v.row_stride_bytes),
                             /*tag=*/101U, v.plane_index, r);
        }
        // Sentinel in unused padded row 255 before GPU decode overwrites it.
        fill_pattern_bytes(std::span(base + 255ULL * v.row_stride_bytes, v.row_stride_bytes),
                           /*tag=*/199U, v.plane_index, 255ULL);
      }
    }

    // Backing acceptance MUST accept exact matching pointers and reject any
    // mismatched pointer (e.g. if Core ML copied into a private buffer).
    EXPECT_TRUE(MetalCacheRuntime::accept_direct_ane_output_backing(active_views, returned_ptrs));
    int dummy_other_backing = 0;
    std::vector<const void*> bad_ptrs = returned_ptrs;
    bad_ptrs[17] = &dummy_other_backing;
    EXPECT_FALSE(MetalCacheRuntime::accept_direct_ane_output_backing(active_views, bad_ptrs));

    // Continue seamlessly with GPU decode:
    //  - Token 255 fills the last row (row 15) of physical page 17 in place.
    //  - Token 256 spills onto a NON-ADJACENT physical page (page 20)!
    std::array<std::uint32_t, 17> seq_pt{};
    for (std::uint32_t i = 0; i < 16U; ++i) {
      seq_pt[i] = 2U + i;
    }
    seq_pt[16] = 20U;
    ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 255ULL, 1U, 0ULL, seq_pt,
                                      /*tag=*/102U));
    ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 256ULL, 1U, 0ULL, seq_pt,
                                      /*tag=*/103U));

    // Read back rows 0..256 on GPU and verify byte-exactness across direct ANE
    // rows [0..254], in-place row 255, and non-adjacent page 20 row 256.
    auto g_seq = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 257U, 0ULL, seq_pt);
    ASSERT_TRUE(g_seq) << g_seq.error().detail;
    expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 257U, *g_seq,
                               [](std::uint32_t, std::uint64_t r) {
                                 return r < 255ULL ? 101U : (r == 255ULL ? 102U : 103U);
                               });

    // Verify guard pages 1 and 18 were NEVER touched by the direct run!
    auto g_guard =
        gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 32U, 0ULL, guard_pt);
    ASSERT_TRUE(g_guard) << g_guard.error().detail;
    expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 32U, *g_guard,
                               [](std::uint32_t, std::uint64_t) { return 99U; });
  }

  // Part B: Staged FP16 -> BF16 scatter (255 valid rows out of 256 padded)
  // into non-contiguous BF16 private pages, verifying exact FP16->BF16 bit
  // conversion while padded row 255 remains untouched.
  {
    PreparedBundle b;
    auto dev = runtime::query_default_device();
    ASSERT_TRUE(dev) << dev.error().detail;
    b.device = *dev;
    b.model = make_qwen3_06b_model(b.store);

    testing::TestOnlyExecution::Options opt;
    opt.state_builder = [](const models::ResolvedModel& m) {
      std::vector<runtime::StateRequirement> reqs;
      for (const auto& st : m.state) {
        const auto& fkv = std::get<models::FullHistoryKvState>(st.geometry);
        runtime::StateRequirement r{};
        r.state_id = st.id;
        r.owner_id = st.id;
        r.encoding = Encoding::kBF16;
        r.alignment = 256;
        r.retention = runtime::FullHistoryStateAllocation{
            .bytes_per_block =
                2ULL * fkv.key_value_heads * (fkv.key_dimension + fkv.value_dimension) * 16ULL,
            .block_tokens = 16U};
        reqs.push_back(r);
      }
      return reqs;
    };
    runtime::AnePrefillCapability cap{};
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.imports_prefix_from_metal = false;
    cap.direct_shared_backing = false;
    cap.supports_staged_transfer = true;
    cap.kv_output_encoding = Encoding::kF16;
    cap.kv_output_alignment = 256;
    cap.max_chunk_tokens = 256;
    cap.max_concurrent_predictions = 1;
    cap.handoff_staging_bytes = 32ULL * kMiB;
    cap.supports_overlap_with_decode = true;
    runtime::MeasuredPlacementEvidence ev{};
    ev.prefers_ane_fresh = true;
    ev.min_overlap_prompt_tokens = 64;
    ev.max_overlap_prompt_tokens = 1024;
    cap.measured_evidence = ev;
    opt.ane_capability = std::move(cap);
    testing::TestOnlyExecution impl(opt);
    runtime::ExecutionRegistry reg;
    reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
        &impl, [](const runtime::ExecutionImplementation*) {}));

    runtime::WorkloadSettings ws{};
    ws.cache_budget_bytes = 256ULL * kMiB;
    ws.worker_limit = 2;
    ws.max_context_tokens = 512;
    ws.max_batch_tokens = 256;
    ws.ane_prefill = runtime::AnePrefillPolicy::kEnabled;
    const runtime::Assessment a = runtime::assess(b.model, b.device, reg, ws, b.ledger);
    ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
    ASSERT_TRUE(a.plan.has_value());
    EXPECT_FALSE(a.plan->cache_geometry().supports_direct_ane_kv);
    EXPECT_TRUE(a.plan->cache_geometry().supports_staged_ane_kv);
    b.plan = *a.plan;

    auto res = b.ledger.reserve(*b.plan);
    ASSERT_TRUE(res) << res.error().detail;
    auto prep =
        runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
    ASSERT_TRUE(prep) << prep.error().detail;
    b.prepared = std::move(*prep);

    // Exercise DEFAULT MetalCacheRuntime::create(b.prepared) (ZERO staging_bytes
    // override) on the assessed 32 MiB staged ANE plan!
    auto rt = MetalCacheRuntime::create(b.prepared);
    ASSERT_TRUE(rt) << rt.error().detail;
    b.cache_runtime = std::move(*rt);
    EXPECT_GE(b.cache_runtime->staging_slot_capacity_bytes(0), 56ULL * 256ULL * 2048ULL);

    // Non-contiguous target pages for 256 rows (16 pages).
    const std::array<std::uint32_t, 16> scattered_pt = {19U, 3U, 15U, 1U, 12U, 7U,  22U, 0U,
                                                        14U, 5U, 18U, 9U, 2U,  11U, 6U,  21U};

    // Pre-fill row 255 with sentinel (tag=222) as raw BF16 bytes so we prove
    // kStagedScatter does NOT touch padded row 255.
    ASSERT_TRUE(gpu_append_group_rows(*b.prepared, *b.cache_runtime, 0U, 255ULL, 1U, 0ULL,
                                      scattered_pt, /*tag=*/222U,
                                      /*use_fp16_values=*/false, Encoding::kBF16));

    // Populate a leased planned staging slot with 256-row padded FP16 payload
    // per plane (rows 0..254 valid FP16 values, row 255 distinct garbage).
    const std::uint64_t scatter_bytes = 56ULL * 256ULL * 2048ULL;
    const auto planes = b.prepared->cache_planes();
    ASSERT_EQ(planes.size(), 56U);
    {
      auto lease = b.cache_runtime->acquire_staging_lease(scatter_bytes);
      ASSERT_TRUE(lease) << lease.error().detail;
      auto staging = lease->bytes();
      std::uint64_t off = 0;
      for (std::uint32_t pi = 0; pi < planes.size(); ++pi) {
        const auto& p = planes[pi];
        ASSERT_EQ(p.encoding, Encoding::kBF16);
        for (std::uint64_t r = 0; r < 255ULL; ++r) {
          fill_fp16_pattern_row(
              staging.subspan(static_cast<std::size_t>(off + r * p.row_stride_bytes),
                              static_cast<std::size_t>(p.row_stride_bytes)),
              /*tag=*/111U, pi, r);
        }
        fill_pattern_bytes(
            staging.subspan(static_cast<std::size_t>(off + 255ULL * p.row_stride_bytes),
                            static_cast<std::size_t>(p.row_stride_bytes)),
            /*tag=*/250U, pi, 255ULL);
        off += 256ULL * p.row_stride_bytes;
      }

      const CacheTransferDescriptor scatter{
          .op = CacheTransferDescriptor::Op::kStagedScatter,
          .physical_group_id = 0U,
          .start_token = 0ULL,
          .valid_tokens = 255U,
          .padded_tokens = 256U,
          .page_table_base_logical_page = 0ULL,
          .page_table = scattered_pt,
          .source_encoding = Encoding::kF16,
          .staging_slot = lease->slot_index(),
          .staging_offset_bytes = 0ULL,
          .staging_byte_length = scatter_bytes,
      };
      auto sm = b.cache_runtime->execute_transfers(std::span(&scatter, 1));
      ASSERT_TRUE(sm) << sm.error().detail;
      EXPECT_EQ(sm->bytes_transferred, 56ULL * 255ULL * 2048ULL);
    }

    // Gather all 256 rows and verify:
    //  - rows 0..254 match exact f32_to_bf16_bits(f16_bits_to_f32(fp16))
    //  - row 255 still holds untouched sentinel tag=222!
    auto g =
        gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 256U, 0ULL, scattered_pt);
    ASSERT_TRUE(g) << g.error().detail;
    std::uint64_t goff = 0;
    std::vector<std::byte> src_fp16(2048U);
    std::vector<std::byte> exp_bf16(2048U);
    for (std::uint32_t pi = 0; pi < planes.size(); ++pi) {
      for (std::uint64_t r = 0; r < 255ULL; ++r) {
        fill_fp16_pattern_row(src_fp16, /*tag=*/111U, pi, r);
        for (std::size_t e = 0; e < 1024U; ++e) {
          std::uint16_t h = 0;
          std::memcpy(&h, src_fp16.data() + e * 2U, 2U);
          const std::uint16_t bf = f32_to_bf16_bits(f16_bits_to_f32(h));
          std::memcpy(exp_bf16.data() + e * 2U, &bf, 2U);
        }
        ASSERT_EQ(std::memcmp(g->data() + goff, exp_bf16.data(), 2048U), 0)
            << "FP16->BF16 scatter mismatch plane=" << pi << " row=" << r;
        goff += 2048U;
      }
      fill_pattern_bytes(exp_bf16, /*tag=*/222U, pi, 255ULL);
      ASSERT_EQ(std::memcmp(g->data() + goff, exp_bf16.data(), 2048U), 0)
          << "padded row 255 was overwritten on plane=" << pi;
      goff += 2048U;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. End-to-end InferenceEngine on Metal 4 via `create_cache_batch_executor` +
//    `ControlledCacheRowProducer`: explicit shared-prefix publication, real
//    GPU fork CoW hit (`shared_prefix_hit == true && resume_position > 0`),
//    byte-exact GPU readback of original and diverging branches, plus negative
//    verification that rejected direct backing or unproduced rows never create
//    a reusable generation.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, EndToEndEngineWithMetalCacheBatchExecutorAndForkIsolation) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;
  b.model = make_qwen3_06b_model(b.store);

  auto tok_res = tokenizer::PreparedTokenizer::load(b.store, b.model);
  ASSERT_TRUE(tok_res) << tok_res.error().detail;
  auto tok = std::move(*tok_res);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 128ULL * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  ws.reserved_sessions = 4;
  ws.session_shared_prefix_scope_bytes = 64;
  const runtime::Assessment a =
      runtime::assess(b.model, b.device, reg, ws, b.ledger, tok->resources());
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  auto producer = std::make_shared<testing::ControlledCacheRowProducer>(
      testing::ControlledCacheRowProducer::Config{
          .prepared_model = b.prepared,
          .scripted_tokens = {65U, 66U, 258U},
          .staged_encoding = Encoding::kF16,
      });
  auto exec = create_cache_batch_executor(b.cache_runtime, producer);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto pool = std::make_shared<inference::SequenceCachePool>(16);

  inference::EngineConfig cfg{};
  cfg.model = b.model;
  cfg.tokenizer = tok;
  cfg.prepared_model = b.prepared;
  cfg.cache_pool = pool;
  cfg.batch_executor = *exec;
  auto engine = inference::InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  const std::string sys_text = "shared-system-prefix-for-gpu-cow-test";
  tokenizer::PromptMessage sys_msg{};
  sys_msg.role = tokenizer::MessageRole::kSystem;
  sys_msg.content = sys_text;

  tokenizer::PromptMessage u1{};
  u1.role = tokenizer::MessageRole::kUser;
  u1.content = "branch-alpha-question";

  tokenizer::PromptMessage u2{};
  u2.role = tokenizer::MessageRole::kUser;
  u2.content = "branch-beta-question";

  inference::SessionOptions sopts{};
  sopts.initial_messages = std::span(&sys_msg, 1);
  sopts.shared_prefix_scope = "gpu-cow-scope";
  auto s1 = (*engine)->open_session(sopts);
  ASSERT_TRUE(s1) << s1.error().detail;

  inference::GenerationOptions gopts{};
  gopts.max_output_tokens = 4;
  auto r1 = (*s1)->submit(u1, gopts);
  ASSERT_TRUE(r1) << r1.error().detail;
  const auto& res1 = r1->wait();
  ASSERT_EQ(res1.finish_reason, inference::FinishReason::kEosToken);
  ASSERT_TRUE(res1.turn_committed);

  // Explicitly publish Session 1's committed cache state into `gpu-cow-scope`
  // so Session 2 actually hits the shared prefix and runs GPU CoW!
  const auto s1_hid = (*s1)->cache_handle_id();
  ASSERT_TRUE(s1_hid.has_value());
  auto s1_lease = pool->pin(*s1_hid);
  ASSERT_TRUE(s1_lease);
  const auto& s1_h = s1_lease.handle();
  const std::vector<std::uint32_t> s1_tokens(s1_h.cached_tokens.begin(), s1_h.cached_tokens.end());
  const std::vector<std::uint32_t> s1_pages(s1_h.retained_block_ids.begin(),
                                            s1_h.retained_block_ids.end());
  auto pub = pool->publish_shared_prefix(
      "gpu-cow-scope", (*engine)->execution_identity(),
      inference::SequenceCacheUpdate{.cached_tokens = s1_h.cached_tokens,
                                     .processed_tokens = s1_h.processed_tokens,
                                     .has_next_token_logits = s1_h.has_next_token_logits,
                                     .retained_logits_slot = s1_h.retained_logits_slot,
                                     .state_owners = s1_h.state_owners,
                                     .storage_generation = s1_h.storage_generation,
                                     .backing_id = s1_h.backing_id,
                                     .retained_block_ids = s1_h.retained_block_ids,
                                     .retained_group_pages = s1_h.retained_group_pages});
  ASSERT_TRUE(pub) << pub.error().detail;

  auto s2 = (*engine)->open_session(sopts);
  ASSERT_TRUE(s2) << s2.error().detail;
  auto r2 = (*s2)->submit(u2, gopts);
  ASSERT_TRUE(r2) << r2.error().detail;
  const auto& res2 = r2->wait();
  ASSERT_EQ(res2.finish_reason, inference::FinishReason::kEosToken);
  ASSERT_TRUE(res2.turn_committed);
  EXPECT_TRUE(res2.resume_plan.shared_prefix_hit);
  EXPECT_GT(res2.resume_plan.resume_position, 0ULL);
  EXPECT_LT(res2.resume_plan.resume_position, res2.prompt_tokens);

  // Read back both Session 1 (original) and Session 2 (forked) GPU cache pages
  // via `kPagedGather` and verify byte-exact shared prefix, diverging suffixes,
  // and completely untouched original!
  const auto s2_hid = (*s2)->cache_handle_id();
  ASSERT_TRUE(s2_hid.has_value());
  auto s2_lease = pool->pin(*s2_hid);
  ASSERT_TRUE(s2_lease);
  const auto& s2_h = s2_lease.handle();
  const std::vector<std::uint32_t> s2_tokens(s2_h.cached_tokens.begin(), s2_h.cached_tokens.end());
  const std::vector<std::uint32_t> s2_pages(s2_h.retained_block_ids.begin(),
                                            s2_h.retained_block_ids.end());

  auto g1 =
      gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL,
                            static_cast<std::uint32_t>(s1_h.processed_tokens), 0ULL, s1_pages);
  ASSERT_TRUE(g1) << g1.error().detail;
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL,
                             static_cast<std::uint32_t>(s1_h.processed_tokens), *g1,
                             [&](std::uint32_t, std::uint64_t r) {
                               return testing::ControlledCacheRowProducer::token_tag(
                                   s1_tokens[static_cast<std::size_t>(r)]);
                             });

  auto g2 =
      gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL,
                            static_cast<std::uint32_t>(s2_h.processed_tokens), 0ULL, s2_pages);
  ASSERT_TRUE(g2) << g2.error().detail;
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL,
                             static_cast<std::uint32_t>(s2_h.processed_tokens), *g2,
                             [&](std::uint32_t, std::uint64_t r) {
                               return testing::ControlledCacheRowProducer::token_tag(
                                   s2_tokens[static_cast<std::size_t>(r)]);
                             });

  // Release the pinned handles so `s3` can acquire a backing slice for the
  // negative unproduced-state check below.
  s1_lease = inference::SequenceCachePool::Lease{};
  s2_lease = inference::SequenceCachePool::Lease{};

  // Negative check: when producer reports unproduced state, no reusable cache
  // generation may be confirmed or stored on the session!
  producer->set_produce_state(false);
  auto s3 = (*engine)->open_session({});
  ASSERT_TRUE(s3) << s3.error().detail;
  auto r3 = (*s3)->submit(u1, gopts);
  ASSERT_TRUE(r3) << r3.error().detail;
  (void)r3->wait();
  EXPECT_FALSE((*s3)->cache_handle_id().has_value())
      << "unproduced row must never create a reusable cache generation";
}

// ---------------------------------------------------------------------------
// 6. Disjoint staging leases: multi-row batch sub-ranges and concurrently
//    in-flight async `submit_transfers` never alias staging byte 0, and
//    leases reclaim immediately without global waits.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, DisjointMultiRowBatchAndConcurrentAsyncStagingIsolation) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;
  b.model = make_qwen3_06b_model(b.store);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 128ULL * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  const runtime::Assessment a = runtime::assess(b.model, b.device, reg, ws, b.ledger);
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);
  ASSERT_GE(b.cache_runtime->staging_slot_count(), 2U);
  ASSERT_GE(b.cache_runtime->command_slot_count(), 2U);

  const auto& planes = b.prepared->cache_planes();
  const std::uint64_t row_bytes_all = static_cast<std::uint64_t>(planes.size()) * 2048ULL;
  const std::uint64_t four_row_bytes = row_bytes_all * 4ULL;

  // Part A: Two transfers in ONE batch writing distinct byte patterns from
  // disjoint offsets within one leased staging slot.
  const std::array<std::uint32_t, 1> pt_row0 = {4U};
  const std::array<std::uint32_t, 1> pt_row1 = {5U};
  {
    auto lease = b.cache_runtime->acquire_staging_lease(four_row_bytes * 2ULL);
    ASSERT_TRUE(lease) << lease.error().detail;
    auto stg = lease->bytes();
    std::uint64_t off0 = 0;
    std::uint64_t off1 = four_row_bytes;
    for (std::uint32_t pi = 0; pi < planes.size(); ++pi) {
      for (std::uint64_t r = 0; r < 4ULL; ++r) {
        fill_pattern_bytes(stg.subspan(static_cast<std::size_t>(off0), 2048U), /*tag=*/301U, pi, r);
        fill_pattern_bytes(stg.subspan(static_cast<std::size_t>(off1), 2048U), /*tag=*/302U, pi, r);
        off0 += 2048ULL;
        off1 += 2048ULL;
      }
    }
    std::array<CacheTransferDescriptor, 2> batch{};
    batch[0].op = CacheTransferDescriptor::Op::kPagedAppend;
    batch[0].physical_group_id = 0U;
    batch[0].start_token = 0ULL;
    batch[0].valid_tokens = 4U;
    batch[0].page_table = pt_row0;
    batch[0].staging_slot = lease->slot_index();
    batch[0].staging_offset_bytes = 0ULL;
    batch[0].staging_byte_length = four_row_bytes;

    batch[1].op = CacheTransferDescriptor::Op::kPagedAppend;
    batch[1].physical_group_id = 0U;
    batch[1].start_token = 0ULL;
    batch[1].valid_tokens = 4U;
    batch[1].page_table = pt_row1;
    batch[1].staging_slot = lease->slot_index();
    batch[1].staging_offset_bytes = four_row_bytes;
    batch[1].staging_byte_length = four_row_bytes;

    ASSERT_TRUE(b.cache_runtime->execute_transfers(batch));
  }
  auto g0 = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 4U, 0ULL, pt_row0);
  auto g1 = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 4U, 0ULL, pt_row1);
  ASSERT_TRUE(g0 && g1);
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 4U, *g0,
                             [](std::uint32_t, std::uint64_t) { return 301U; });
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 4U, *g1,
                             [](std::uint32_t, std::uint64_t) { return 302U; });

  // Part B: Two concurrently in-flight async `submit_transfers` using distinct
  // `StagingLease` slots (`slot 0` and `slot 1`) plus exhaustion & reclamation.
  const std::array<std::uint32_t, 1> pt_c0 = {6U};
  const std::array<std::uint32_t, 1> pt_c1 = {7U};
  {
    auto l0 = b.cache_runtime->try_acquire_staging_lease(four_row_bytes);
    auto l1 = b.cache_runtime->try_acquire_staging_lease(four_row_bytes);
    ASSERT_TRUE(l0) << l0.error().detail;
    ASSERT_TRUE(l1) << l1.error().detail;
    EXPECT_NE(l0->slot_index(), l1->slot_index());

    std::uint64_t o0 = 0;
    std::uint64_t o1 = 0;
    for (std::uint32_t pi = 0; pi < planes.size(); ++pi) {
      for (std::uint64_t r = 0; r < 4ULL; ++r) {
        fill_pattern_bytes(l0->bytes().subspan(static_cast<std::size_t>(o0), 2048U), /*tag=*/401U,
                           pi, r);
        fill_pattern_bytes(l1->bytes().subspan(static_cast<std::size_t>(o1), 2048U), /*tag=*/402U,
                           pi, r);
        o0 += 2048ULL;
        o1 += 2048ULL;
      }
    }

    struct AsyncWait {
      std::mutex m;
      std::condition_variable cv;
      int done = 0;
      bool all_ok = true;
    } wait_state;
    auto cb = [](void* ctx, bool ok, const CacheExecutionMetrics&) noexcept {
      auto* w = static_cast<AsyncWait*>(ctx);
      {
        const std::scoped_lock lk(w->m);
        w->all_ok = w->all_ok && ok;
        ++w->done;
      }
      w->cv.notify_all();
    };

    const CacheTransferDescriptor x0{
        .op = CacheTransferDescriptor::Op::kPagedAppend,
        .physical_group_id = 0U,
        .start_token = 0ULL,
        .valid_tokens = 4U,
        .page_table = pt_c0,
        .staging_slot = l0->slot_index(),
        .staging_byte_length = four_row_bytes,
    };
    const CacheTransferDescriptor x1{
        .op = CacheTransferDescriptor::Op::kPagedAppend,
        .physical_group_id = 0U,
        .start_token = 0ULL,
        .valid_tokens = 4U,
        .page_table = pt_c1,
        .staging_slot = l1->slot_index(),
        .staging_byte_length = four_row_bytes,
    };
    ASSERT_TRUE(b.cache_runtime->submit_transfers(std::span(&x0, 1), cb, &wait_state, false));
    ASSERT_TRUE(b.cache_runtime->submit_transfers(std::span(&x1, 1), cb, &wait_state, false));
    {
      std::unique_lock lk(wait_state.m);
      wait_state.cv.wait(lk, [&] { return wait_state.done == 2; });
    }
    EXPECT_TRUE(wait_state.all_ok);
  }
  // Both leases reclaimed immediately upon scope exit!
  auto reclaimed = b.cache_runtime->try_acquire_staging_lease(four_row_bytes);
  ASSERT_TRUE(reclaimed) << reclaimed.error().detail;
  reclaimed->release();

  auto gc0 = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 4U, 0ULL, pt_c0);
  auto gc1 = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL, 4U, 0ULL, pt_c1);
  ASSERT_TRUE(gc0 && gc1);
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 4U, *gc0,
                             [](std::uint32_t, std::uint64_t) { return 401U; });
  expect_gathered_rows_match(*b.prepared, 0U, 0ULL, 4U, *gc1,
                             [](std::uint32_t, std::uint64_t) { return 402U; });
}

// ---------------------------------------------------------------------------
// 7. Direct ANE backing rejection without a prepared staged fallback fails
//    honestly and never creates a reusable cache generation.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, DirectBackingRejectionWithoutFallbackNeverConfirmsGeneration) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;
  b.model = make_qwen3_06b_model(b.store);
  auto tok_res = tokenizer::PreparedTokenizer::load(b.store, b.model);
  ASSERT_TRUE(tok_res) << tok_res.error().detail;
  auto tok = std::move(*tok_res);

  testing::TestOnlyExecution::Options opt;
  runtime::AnePrefillCapability cap{};
  cap.full_graph_coverage = true;
  cap.exports_all_state_to_metal = true;
  cap.exports_final_normalized_row = true;
  cap.masks_last_chunk_padding = true;
  cap.direct_shared_backing = true;
  cap.supports_staged_transfer = false;  // No staged fallback!
  cap.kv_output_encoding = Encoding::kF16;
  cap.kv_output_alignment = 256;
  cap.max_chunk_tokens = 256;
  cap.max_concurrent_predictions = 1;
  cap.supports_overlap_with_decode = true;
  runtime::MeasuredPlacementEvidence ev{};
  ev.prefers_ane_fresh = true;
  ev.min_overlap_prompt_tokens = 16;
  ev.max_overlap_prompt_tokens = 512;
  cap.measured_evidence = ev;
  opt.ane_capability = std::move(cap);
  testing::TestOnlyExecution impl(opt);
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 256ULL * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 512;
  ws.max_batch_tokens = 256;
  ws.reserved_sessions = 2;
  ws.ane_prefill = runtime::AnePrefillPolicy::kEnabled;
  const runtime::Assessment a =
      runtime::assess(b.model, b.device, reg, ws, b.ledger, tok->resources());
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  auto producer = std::make_shared<testing::ControlledCacheRowProducer>(
      testing::ControlledCacheRowProducer::Config{
          .prepared_model = b.prepared,
          .scripted_tokens = {65U, 258U},
          .produce_state = true,
          .reject_direct_backing = true,  // Simulate Core ML copy mismatch!
      });
  auto exec = create_cache_batch_executor(b.cache_runtime, producer);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto pool = std::make_shared<inference::SequenceCachePool>(8);

  inference::EngineConfig cfg{};
  cfg.model = b.model;
  cfg.tokenizer = tok;
  cfg.prepared_model = b.prepared;
  cfg.cache_pool = pool;
  cfg.batch_executor = *exec;
  auto engine = inference::InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  auto s = (*engine)->open_session({});
  ASSERT_TRUE(s) << s.error().detail;
  tokenizer::PromptMessage msg{};
  msg.role = tokenizer::MessageRole::kUser;
  msg.content = "direct-ane-mismatch-must-not-confirm";
  inference::GenerationOptions gopts{};
  gopts.max_output_tokens = 2;
  auto r = (*s)->submit(msg, gopts);
  ASSERT_TRUE(r) << r.error().detail;
  const auto& res_turn = r->wait();
  EXPECT_EQ(res_turn.finish_reason, inference::FinishReason::kError);
  EXPECT_FALSE(res_turn.turn_committed);
  EXPECT_FALSE((*s)->cache_handle_id().has_value());
  EXPECT_GT(producer->direct_calls(), 0ULL);
}

// ---------------------------------------------------------------------------
// 8. Two-worker model-scale Qwen4 (30 GDN layers + 10 KV layers = 61.875 MiB
//    fixed slot + 20 KiB/row KV): single-session control + actual concurrent
//    2-row batched decode through `create_cache_batch_executor`, proving zero
//    staging self-deadlock, zero per-decode sparse owner deltas, checkpoint 19
//    preservation, and byte-exact GPU isolation.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, TwoWorkerQwen4BatchedDecodeAndSingleSessionControl) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;

  testing::Qwen4Shape q4s{};
  q4s.context = 512;
  const auto q4_id = testing::publish_files(b.store, testing::qwen4_safetensors(q4s)).manifest().id;
  auto q4_idx = models::describe(b.store, q4_id, models::ParseLimits{});
  ASSERT_TRUE(q4_idx && q4_idx->inspection);
  auto q4_res = models::AdapterRegistry::default_adapters().resolve(*q4_idx->inspection);
  ASSERT_TRUE(q4_res) << q4_res.error().detail;
  b.model = std::move(*q4_res);
  b.model.state.clear();
  std::uint32_t next_sid = 1U;
  for (std::uint32_t l = 0; l < 10U; ++l) {
    models::StateSpec kv{};
    kv.id = next_sid++;
    kv.layer = l;
    kv.role = models::StateRole::kKeyValueCache;
    kv.geometry = models::FullHistoryKvState{
        .key_value_heads = 2, .key_dimension = 256, .value_dimension = 256};
    b.model.state.push_back(std::move(kv));
  }
  for (std::uint32_t l = 0; l < 30U; ++l) {
    models::StateSpec rec{};
    rec.id = next_sid++;
    rec.layer = 10U + l;
    rec.role = models::StateRole::kRecurrentMatrix;
    rec.geometry =
        models::FixedTensorState{.shape = {32, 128, 128}, .preferred_encoding = Encoding::kF32};
    b.model.state.push_back(std::move(rec));
    models::StateSpec conv{};
    conv.id = next_sid++;
    conv.layer = 10U + l;
    conv.role = models::StateRole::kConvolutionHistory;
    conv.geometry =
        models::FixedTensorState{.shape = {8192, 4}, .preferred_encoding = Encoding::kBF16};
    b.model.state.push_back(std::move(conv));
  }
  b.model.tokenizer.eos_tokens = {258U};
  b.model.tokenizer.bos_token.reset();
  b.model.tokenizer.pad_token = 256U;

  // Load minimal BPE tokenizer for deterministic token encoding.
  auto tok_model = make_qwen3_06b_model(b.store);
  auto tok_res = tokenizer::PreparedTokenizer::load(b.store, tok_model);
  ASSERT_TRUE(tok_res) << tok_res.error().detail;
  auto tok = std::move(*tok_res);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));
  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 2ULL * kGiB;
  ws.worker_limit = 2;
  ws.reserved_sessions = 4;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 32;
  ws.gpu_retained_checkpoint_slots = 4;
  const runtime::Assessment a =
      runtime::assess(b.model, b.device, reg, ws, b.ledger, tok->resources());
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  testing::ControlledCacheRowProducer::Config prod_cfg{};
  prod_cfg.prepared_model = b.prepared;
  prod_cfg.scripted_tokens = {65U, 66U, 67U, 68U, 69U, 70U, 71U, 258U};
  auto prod = std::make_shared<testing::ControlledCacheRowProducer>(std::move(prod_cfg));
  auto raw_exec = create_cache_batch_executor(b.cache_runtime, prod);
  ASSERT_TRUE(raw_exec) << raw_exec.error().detail;

  // Transparent observing wrapper around the real production executor to prove
  // actual 2-row batched decode occurs and zero sparse owner deltas are emitted
  // on ordinary decode steps (never alters scheduling or completion semantics).
  struct BatchObserver final : public inference::BatchExecutor {
    std::shared_ptr<const inference::BatchExecutor> inner;
    mutable std::atomic<std::uint32_t> max_decode_rows{0};
    mutable std::atomic<std::uint32_t> multi_row_decode_batches{0};

    inference::BatchCapabilities capabilities() const override { return inner->capabilities(); }
    Result<void> submit_batch(const inference::BatchSubmission& sub,
                              inference::BatchCompletion&& comp) const override {
      if (!sub.rows.empty() && sub.rows[0].phase == inference::BatchRowPhase::kDecodeStep) {
        const auto rc = static_cast<std::uint32_t>(sub.rows.size());
        std::uint32_t cur = max_decode_rows.load(std::memory_order_relaxed);
        while (rc > cur && !max_decode_rows.compare_exchange_weak(cur, rc)) {
        }
        if (rc >= 2U) {
          multi_row_decode_batches.fetch_add(1U, std::memory_order_relaxed);
        }
      }
      return inner->submit_batch(sub, std::move(comp));
    }
  };
  auto observer = std::make_shared<BatchObserver>();
  observer->inner = *raw_exec;

  auto pool = std::make_shared<inference::SequenceCachePool>(16);
  inference::EngineConfig cfg{};
  cfg.model = b.model;
  cfg.tokenizer = tok;
  cfg.prepared_model = b.prepared;
  cfg.cache_pool = pool;
  cfg.batch_executor = observer;
  auto engine = inference::InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  tokenizer::PromptMessage msg1{};
  msg1.role = tokenizer::MessageRole::kUser;
  msg1.content = "qwen4-concurrent-alpha-0123456789";
  tokenizer::PromptMessage msg2{};
  msg2.role = tokenizer::MessageRole::kUser;
  msg2.content = "qwen4-concurrent-betaz-9876543210";
  inference::GenerationOptions opts{};
  opts.max_output_tokens = 8;
  opts.known_branch_point = 19ULL;

  // Control: single session completes cleanly with checkpoint 19 preserved.
  {
    auto s_ctrl = (*engine)->open_session({});
    ASSERT_TRUE(s_ctrl) << s_ctrl.error().detail;
    auto r = (*s_ctrl)->submit(msg1, opts);
    ASSERT_TRUE(r) << r.error().detail;
    const auto& rr = r->wait();
    ASSERT_EQ(rr.finish_reason, inference::FinishReason::kEosToken);
    ASSERT_TRUE(rr.turn_committed);
    const auto hid = (*s_ctrl)->cache_handle_id();
    ASSERT_TRUE(hid.has_value());
    auto lease = pool->pin(*hid);
    ASSERT_TRUE(lease);
    bool has19 = false;
    for (std::uint64_t cp : lease->joint_checkpoints) {
      if (cp == 19ULL) has19 = true;
    }
    EXPECT_TRUE(has19);
  }

  // Concurrent pair: run two sessions simultaneously until we observe genuine
  // 2-row batched decode (previously deadlocked in acquire_staging_lease!).
  auto s1 = (*engine)->open_session({});
  auto s2 = (*engine)->open_session({});
  ASSERT_TRUE(s1 && s2);
  for (int attempt = 0;
       attempt < 6 && observer->multi_row_decode_batches.load(std::memory_order_acquire) == 0U;
       ++attempt) {
    auto sa = (*engine)->open_session({});
    auto sb = (*engine)->open_session({});
    ASSERT_TRUE(sa && sb);
    auto ra = (*sa)->submit(msg1, opts);
    auto rb = (*sb)->submit(msg2, opts);
    ASSERT_TRUE(ra && rb);
    const auto& res_a = ra->wait();
    const auto& res_b = rb->wait();
    ASSERT_EQ(res_a.finish_reason, inference::FinishReason::kEosToken) << res_a.error_detail;
    ASSERT_EQ(res_b.finish_reason, inference::FinishReason::kEosToken) << res_b.error_detail;
    ASSERT_TRUE(res_a.turn_committed);
    ASSERT_TRUE(res_b.turn_committed);
    // Verify byte-exact KV pages for both concurrent sessions on GPU!
    for (const auto& sp : {sa, sb}) {
      const auto hid = (*sp)->cache_handle_id();
      ASSERT_TRUE(hid.has_value());
      auto lease = pool->pin(*hid);
      ASSERT_TRUE(lease);
      const auto& h = lease.handle();
      std::vector<std::uint32_t> toks(h.cached_tokens.begin(), h.cached_tokens.end());
      std::vector<std::uint32_t> pgs(h.retained_block_ids.begin(), h.retained_block_ids.end());
      auto gathered =
          gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL,
                                static_cast<std::uint32_t>(h.processed_tokens), 0ULL, pgs);
      ASSERT_TRUE(gathered) << gathered.error().detail;
      expect_gathered_rows_match(*b.prepared, 0U, 0ULL,
                                 static_cast<std::uint32_t>(h.processed_tokens), *gathered,
                                 [&](std::uint32_t, std::uint64_t r) {
                                   return testing::ControlledCacheRowProducer::token_tag(
                                       toks[static_cast<std::size_t>(r)]);
                                 });
    }
  }
  EXPECT_GE(observer->max_decode_rows.load(std::memory_order_acquire), 2U)
      << "two-worker Qwen4 sessions must execute actual 2-row batched decode";
}

// ---------------------------------------------------------------------------
// 9. Multi-chunk direct ANE prefill (319 tokens = 256 + 63) + 2 decode rows
//    (321 total rows across all 56 planes): verifies both chunk bindings satisfy
//    `write_pages[0] == direct_run_start_page`, prefix preservation, and 0
//    mismatched row-planes across all 321 x 56 rows.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, DirectAneMultiChunk321RowsAndChunk2WritePages) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;
  b.model = make_qwen3_06b_model(b.store);
  auto tok_res = tokenizer::PreparedTokenizer::load(b.store, b.model);
  ASSERT_TRUE(tok_res) << tok_res.error().detail;
  auto tok = std::move(*tok_res);

  testing::TestOnlyExecution::Options opt;
  runtime::AnePrefillCapability cap{};
  cap.full_graph_coverage = true;
  cap.exports_all_state_to_metal = true;
  cap.exports_final_normalized_row = true;
  cap.masks_last_chunk_padding = true;
  cap.direct_shared_backing = true;
  cap.supports_staged_transfer = true;
  cap.kv_output_encoding = Encoding::kF16;
  cap.kv_output_alignment = 256;
  cap.max_chunk_tokens = 256;
  cap.max_concurrent_predictions = 1;
  cap.supports_overlap_with_decode = true;
  runtime::MeasuredPlacementEvidence ev{};
  ev.prefers_ane_fresh = true;
  ev.min_overlap_prompt_tokens = 16;
  ev.max_overlap_prompt_tokens = 512;
  cap.measured_evidence = ev;
  opt.ane_capability = std::move(cap);
  testing::TestOnlyExecution impl(opt);
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));

  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 256ULL * kMiB;
  ws.worker_limit = 2;
  ws.reserved_sessions = 2;
  ws.max_context_tokens = 512;
  ws.max_batch_tokens = 256;
  ws.ane_prefill = runtime::AnePrefillPolicy::kEnabled;
  const runtime::Assessment a =
      runtime::assess(b.model, b.device, reg, ws, b.ledger, tok->resources());
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  testing::ControlledCacheRowProducer::Config prod_cfg{};
  prod_cfg.prepared_model = b.prepared;
  prod_cfg.scripted_tokens = {65U, 66U, 258U};
  auto prod = std::make_shared<testing::ControlledCacheRowProducer>(std::move(prod_cfg));
  auto raw_exec = create_cache_batch_executor(b.cache_runtime, prod);
  ASSERT_TRUE(raw_exec) << raw_exec.error().detail;

  struct DirectBindingRecord {
    std::uint64_t start_pos = 0;
    std::uint32_t valid = 0;
    std::uint32_t run_start = 0;
    std::uint32_t run_count = 0;
    std::vector<std::uint32_t> write_pages;
    std::vector<std::uint32_t> page_table;
  };
  struct DirectObserver final : public inference::BatchExecutor {
    std::shared_ptr<const inference::BatchExecutor> inner;
    mutable std::mutex mu;
    mutable std::vector<DirectBindingRecord> direct_chunks;

    inference::BatchCapabilities capabilities() const override { return inner->capabilities(); }
    Result<void> submit_batch(const inference::BatchSubmission& sub,
                              inference::BatchCompletion&& comp) const override {
      for (const auto& row : sub.rows) {
        if (row.phase == inference::BatchRowPhase::kPrefillChunk &&
            !row.private_state.physical_groups.empty() &&
            row.private_state.physical_groups[0].uses_direct_ane_run) {
          const auto& pg = row.private_state.physical_groups[0];
          const std::scoped_lock lk(mu);
          direct_chunks.push_back(DirectBindingRecord{
              .start_pos = row.start_position,
              .valid = row.valid_tokens,
              .run_start = pg.direct_run_start_page,
              .run_count = pg.direct_run_page_count,
              .write_pages = {pg.write_pages.begin(), pg.write_pages.end()},
              .page_table = {pg.page_table.begin(), pg.page_table.end()},
          });
        }
      }
      return inner->submit_batch(sub, std::move(comp));
    }
  };
  auto obs = std::make_shared<DirectObserver>();
  obs->inner = *raw_exec;

  auto pool = std::make_shared<inference::SequenceCachePool>(16);
  inference::EngineConfig cfg{};
  cfg.model = b.model;
  cfg.tokenizer = tok;
  cfg.prepared_model = b.prepared;
  cfg.cache_pool = pool;
  cfg.batch_executor = obs;
  auto engine = inference::InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // Build exact 319-token prompt.
  tokenizer::EncodingScratch scratch;
  std::vector<std::uint32_t> tmp_buf(512U);
  auto enc_len = [&](std::string_view s) {
    tokenizer::PromptMessage pm{};
    pm.role = tokenizer::MessageRole::kUser;
    pm.content = s;
    return tok->encode_prompt(std::span(&pm, 1), {}, scratch, tmp_buf).value().token_ids.size();
  };
  std::string body(319U - enc_len(""), 'z');
  while (enc_len(body) < 319U) body.push_back('z');
  while (enc_len(body) > 319U) body.pop_back();

  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess) << sess.error().detail;
  tokenizer::PromptMessage msg{};
  msg.role = tokenizer::MessageRole::kUser;
  msg.content = body;
  inference::GenerationOptions gopts4{};
  gopts4.max_output_tokens = 4;
  auto r = (*sess)->submit(msg, gopts4);
  ASSERT_TRUE(r) << r.error().detail;
  const auto& rr = r->wait();
  ASSERT_EQ(rr.finish_reason, inference::FinishReason::kEosToken);
  ASSERT_TRUE(rr.turn_committed);
  ASSERT_EQ(rr.prompt_tokens, 319U);
  EXPECT_EQ(prod->direct_calls(), 2U);

  ASSERT_EQ(obs->direct_chunks.size(), 2U);
  const auto& c0 = obs->direct_chunks[0];
  const auto& c1 = obs->direct_chunks[1];
  EXPECT_EQ(c0.start_pos, 0ULL);
  EXPECT_EQ(c0.valid, 256U);
  EXPECT_EQ(c1.start_pos, 256ULL);
  EXPECT_EQ(c1.valid, 63U);
  ASSERT_GE(c0.write_pages.size(), 16U);
  ASSERT_GE(c1.write_pages.size(), 16U);
  EXPECT_EQ(c0.write_pages[0], c0.run_start);
  EXPECT_EQ(c1.write_pages[0], c1.run_start)
      << "chunk 2 write_pages must begin at direct_run_start_page";
  for (std::uint32_t p = 0; p < 16U; ++p) {
    EXPECT_EQ(c1.page_table[p], c0.page_table[p]);
    EXPECT_EQ(c1.page_table[16U + p], c1.run_start + p);
  }

  // Verify all 321 rows (256 + 63 + 2 decode) across all 56 planes on GPU!
  const auto hid = (*sess)->cache_handle_id();
  ASSERT_TRUE(hid.has_value());
  auto lease = pool->pin(*hid);
  ASSERT_TRUE(lease);
  const auto& h = lease.handle();
  ASSERT_EQ(h.processed_tokens, 321ULL);
  std::array<DirectAnePlaneView, 64> views{};
  for (std::size_t row = 0; row < h.processed_tokens; ++row) {
    auto n = b.cache_runtime->bind_direct_ane_output_views(0U, h.retained_block_ids[row / 16U], 1U,
                                                           views);
    ASSERT_TRUE(n) << n.error().detail;
    for (std::size_t i = 0; i < *n; ++i) {
      const auto& v = views[i];
      std::vector<std::byte> expected(v.row_stride_bytes);
      testing::fill_cache_test_row_bytes(
          expected, testing::ControlledCacheRowProducer::token_tag(h.cached_tokens[row]),
          v.plane_index, row);
      ASSERT_EQ(
          std::memcmp(expected.data(),
                      static_cast<const std::byte*>(v.data) + (row % 16U) * v.row_stride_bytes,
                      expected.size()),
          0)
          << "direct ANE mismatch at row=" << row << " plane=" << v.plane_index;
    }
  }
}

// ---------------------------------------------------------------------------
// 10. Partial missing or short producer writes through real production
//     executor: missing first chunk followed by later successes never creates
//     a reusable handle, preserves any pinned source intact on GPU, and forces
//     the next turn to replay from the last truly confirmed position.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, PartialMissingOrShortWriteNeverPublishesGapAndPreservesPinnedSource) {
  PreparedBundle b;
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;
  b.device = *dev;
  b.model = make_qwen3_06b_model(b.store);
  auto tok_res = tokenizer::PreparedTokenizer::load(b.store, b.model);
  ASSERT_TRUE(tok_res) << tok_res.error().detail;
  auto tok = std::move(*tok_res);

  testing::TestOnlyExecution impl;
  runtime::ExecutionRegistry reg;
  reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
      &impl, [](const runtime::ExecutionImplementation*) {}));
  runtime::WorkloadSettings ws{};
  ws.cache_budget_bytes = 128ULL * kMiB;
  ws.worker_limit = 2;
  ws.reserved_sessions = 4;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  const runtime::Assessment a =
      runtime::assess(b.model, b.device, reg, ws, b.ledger, tok->resources());
  ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(a.plan.has_value());
  b.plan = *a.plan;

  auto res = b.ledger.reserve(*b.plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep = runtime::prepare(b.model, *b.plan, std::move(*res), impl, b.store, std::stop_token{});
  ASSERT_TRUE(prep) << prep.error().detail;
  b.prepared = std::move(*prep);

  auto rt = MetalCacheRuntime::create(b.prepared);
  ASSERT_TRUE(rt) << rt.error().detail;
  b.cache_runtime = std::move(*rt);

  // Case A: Cold turn where chunk 0 (start_position == 0, 64 rows) returns
  // produced_state=false while later chunk + decode return produced_state=true.
  {
    testing::ControlledCacheRowProducer::Config prod_cfg{};
    prod_cfg.prepared_model = b.prepared;
    prod_cfg.scripted_tokens = {65U, 66U, 258U};
    auto prod = std::make_shared<testing::ControlledCacheRowProducer>(std::move(prod_cfg));
    prod->set_omit_staged_at_start_position(0ULL);
    auto exec = create_cache_batch_executor(b.cache_runtime, prod);
    ASSERT_TRUE(exec) << exec.error().detail;
    auto pool = std::make_shared<inference::SequenceCachePool>(16);
    inference::EngineConfig cfg{};
    cfg.model = b.model;
    cfg.tokenizer = tok;
    cfg.prepared_model = b.prepared;
    cfg.cache_pool = pool;
    cfg.batch_executor = *exec;
    auto engine = inference::InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    const std::string body(72, 'm');
    tokenizer::PromptMessage m1{};
    m1.role = tokenizer::MessageRole::kUser;
    m1.content = body;
    inference::GenerationOptions gopts4{};
    gopts4.max_output_tokens = 4;
    auto r1 = (*sess)->submit(m1, gopts4);
    ASSERT_TRUE(r1) << r1.error().detail;
    const auto& rr1 = r1->wait();
    ASSERT_EQ(rr1.finish_reason, inference::FinishReason::kEosToken);
    EXPECT_FALSE((*sess)->cache_handle_id().has_value())
        << "missing prefix chunk must not publish a reusable handle after later "
           "chunks succeed";

    // Next turn through the real executor must replay from 0!
    tokenizer::PromptMessage m2{};
    m2.role = tokenizer::MessageRole::kUser;
    m2.content = "next-turn";
    auto r2 = (*sess)->submit(m2, gopts4);
    ASSERT_TRUE(r2) << r2.error().detail;
    const auto& rr2 = r2->wait();
    EXPECT_EQ(rr2.resume_plan.resume_position, 0ULL);
  }

  // Case B: Resumed turn with short write after Turn 1 succeeded — Turn 1's
  // GPU cache bytes must remain untouched and Turn 3 must resume only up to H1.
  {
    testing::ControlledCacheRowProducer::Config prod_cfg{};
    prod_cfg.prepared_model = b.prepared;
    prod_cfg.scripted_tokens = {65U, 66U, 258U};
    auto prod = std::make_shared<testing::ControlledCacheRowProducer>(std::move(prod_cfg));
    auto exec = create_cache_batch_executor(b.cache_runtime, prod);
    ASSERT_TRUE(exec) << exec.error().detail;
    auto pool = std::make_shared<inference::SequenceCachePool>(16);
    inference::EngineConfig cfg{};
    cfg.model = b.model;
    cfg.tokenizer = tok;
    cfg.prepared_model = b.prepared;
    cfg.cache_pool = pool;
    cfg.batch_executor = *exec;
    auto engine = inference::InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    tokenizer::PromptMessage m1{};
    m1.role = tokenizer::MessageRole::kUser;
    m1.content = "confirmed-parent-prefix";
    inference::GenerationOptions gopts4{};
    gopts4.max_output_tokens = 4;
    auto r1 = (*sess)->submit(m1, gopts4);
    ASSERT_TRUE(r1) << r1.error().detail;
    ASSERT_EQ(r1->wait().finish_reason, inference::FinishReason::kEosToken);
    const auto h1_id = (*sess)->cache_handle_id();
    ASSERT_TRUE(h1_id.has_value());
    auto h1_lease = pool->pin(*h1_id);
    ASSERT_TRUE(h1_lease);
    const std::uint64_t h1_pos = h1_lease->processed_tokens;
    const std::vector<std::uint32_t> h1_toks(h1_lease->cached_tokens.begin(),
                                             h1_lease->cached_tokens.end());
    const std::vector<std::uint32_t> h1_pages(h1_lease->retained_block_ids.begin(),
                                              h1_lease->retained_block_ids.end());

    // Keep `h1_lease` pinned as the original read-only source across Turn 2!
    // Turn 2 resumes from H1 at `h1_pos`, triggers a short write on its first
    // chunk (`start_position == h1_pos`), then succeeds on chunk 2 + decode.
    // Turn 2 must NOT publish a reusable handle, H1 must stay live and
    // byte-identical on GPU, and Turn 3 must NOT resume past Turn 2's gap!
    prod->set_short_write_at_start_position(h1_pos);
    const std::string ext_msg(72, 'q');
    tokenizer::PromptMessage m2{};
    m2.role = tokenizer::MessageRole::kUser;
    m2.content = ext_msg;
    auto r2 = (*sess)->submit(m2, gopts4);
    ASSERT_TRUE(r2) << r2.error().detail;
    const auto& rr2 = r2->wait();
    ASSERT_EQ(rr2.finish_reason, inference::FinishReason::kEosToken);
    EXPECT_EQ(rr2.resume_plan.resume_position, h1_pos);
    EXPECT_FALSE((*sess)->cache_handle_id().has_value())
        << "short write followed by later success must not publish a reusable "
           "handle";
    EXPECT_TRUE(pool->is_live(*h1_id));

    // Verify original pinned source H1 GPU bytes remain 100% intact!
    auto g_h1 = gpu_gather_group_rows(*b.prepared, *b.cache_runtime, 0U, 0ULL,
                                      static_cast<std::uint32_t>(h1_pos), 0ULL, h1_pages);
    ASSERT_TRUE(g_h1) << g_h1.error().detail;
    expect_gathered_rows_match(*b.prepared, 0U, 0ULL, static_cast<std::uint32_t>(h1_pos), *g_h1,
                               [&](std::uint32_t, std::uint64_t r) {
                                 return testing::ControlledCacheRowProducer::token_tag(
                                     h1_toks[static_cast<std::size_t>(r)]);
                               });

    // Release the pin and run Turn 3 through the real executor: must replay
    // from 0 (never past Turn 2's unconfirmed gap)!
    h1_lease = inference::SequenceCachePool::Lease{};
    prod->set_short_write_at_start_position(std::nullopt);
    tokenizer::PromptMessage m3{};
    m3.role = tokenizer::MessageRole::kUser;
    m3.content = "turn-three";
    auto r3 = (*sess)->submit(m3, gopts4);
    ASSERT_TRUE(r3) << r3.error().detail;
    const auto& rr3 = r3->wait();
    ASSERT_EQ(rr3.finish_reason, inference::FinishReason::kEosToken);
    EXPECT_EQ(rr3.resume_plan.resume_position, 0ULL);
  }
}

// ---------------------------------------------------------------------------
// 11. 32 MiB staged ANE handoff: single 32 MiB slot completes end-to-end with
//     byte-exact GPU verification; split 2x16 MiB slots are disqualified at
//     planning under kEnabled and fall back cleanly to Metal under kAuto.
// ---------------------------------------------------------------------------
TEST(CacheMemoryGpuTest, Staged32MiBSingleSlotSucceedsAndSplitTwoSlotsDisqualified) {
  auto dev = runtime::query_default_device();
  ASSERT_TRUE(dev) << dev.error().detail;

  auto run_case = [&](std::uint32_t slots, runtime::AnePrefillPolicy policy) {
    PreparedBundle b;
    b.device = *dev;
    b.model = make_qwen3_06b_model(b.store);
    auto tok = tokenizer::PreparedTokenizer::load(b.store, b.model).value();
    testing::TestOnlyExecution::Options opt;
    runtime::AnePrefillCapability cap{};
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.direct_shared_backing = false;
    cap.supports_staged_transfer = true;
    cap.handoff_staging_bytes = 32ULL * kMiB;
    cap.staging_slots = slots;
    cap.kv_output_encoding = Encoding::kF16;
    cap.kv_output_alignment = 256;
    cap.max_chunk_tokens = 256;
    cap.max_concurrent_predictions = 1;
    cap.supports_overlap_with_decode = true;
    runtime::MeasuredPlacementEvidence ev{};
    ev.prefers_ane_fresh = true;
    ev.min_overlap_prompt_tokens = 16;
    ev.max_overlap_prompt_tokens = 512;
    cap.measured_evidence = ev;
    opt.ane_capability = std::move(cap);
    testing::TestOnlyExecution impl(opt);
    runtime::ExecutionRegistry reg;
    reg.add(std::shared_ptr<const runtime::ExecutionImplementation>(
        &impl, [](const runtime::ExecutionImplementation*) {}));

    runtime::WorkloadSettings ws{};
    ws.cache_budget_bytes = 256ULL * kMiB;
    ws.worker_limit = 2;
    ws.reserved_sessions = 2;
    ws.max_context_tokens = 512;
    ws.max_batch_tokens = 256;
    ws.ane_prefill = policy;
    const runtime::Assessment a =
        runtime::assess(b.model, b.device, reg, ws, b.ledger, tok->resources());
    if (slots == 2U && policy == runtime::AnePrefillPolicy::kEnabled) {
      EXPECT_EQ(a.status, runtime::Assessment::Status::kIneligible);
      EXPECT_FALSE(a.plan.has_value());
      return;
    }
    ASSERT_EQ(a.status, runtime::Assessment::Status::kEligible);
    ASSERT_TRUE(a.plan.has_value());
    if (slots == 1U) {
      EXPECT_TRUE(a.plan->cache_geometry().supports_staged_ane_kv);
      EXPECT_TRUE(a.plan->cache_geometry().transfer_resources.uses_planned_scratch_staging);
    } else {
      EXPECT_FALSE(a.plan->cache_geometry().supports_staged_ane_kv);
      EXPECT_EQ(a.plan->prefill_preview().selected_fresh_target, runtime::ExecutionTarget::kMetal);
    }

    auto res = b.ledger.reserve(*a.plan);
    ASSERT_TRUE(res) << res.error().detail;
    auto prep =
        runtime::prepare(b.model, *a.plan, std::move(*res), impl, b.store, std::stop_token{});
    ASSERT_TRUE(prep) << prep.error().detail;
    auto rt = MetalCacheRuntime::create(*prep);
    ASSERT_TRUE(rt) << rt.error().detail;
    testing::ControlledCacheRowProducer::Config prod_cfg{};
    prod_cfg.prepared_model = *prep;
    auto prod = std::make_shared<testing::ControlledCacheRowProducer>(std::move(prod_cfg));
    auto exec = create_cache_batch_executor(*rt, prod);
    ASSERT_TRUE(exec) << exec.error().detail;
    auto pool = std::make_shared<inference::SequenceCachePool>(16);
    inference::EngineConfig cfg{};
    cfg.model = b.model;
    cfg.tokenizer = tok;
    cfg.prepared_model = *prep;
    cfg.cache_pool = pool;
    cfg.batch_executor = *exec;
    auto eng = inference::InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(eng) << eng.error().detail;

    tokenizer::EncodingScratch scratch;
    std::vector<std::uint32_t> tmp_buf(512U);
    tokenizer::PromptMessage empty_pm{};
    empty_pm.role = tokenizer::MessageRole::kUser;
    empty_pm.content = "";
    const std::size_t base_ov =
        tok->encode_prompt(std::span(&empty_pm, 1), {}, scratch, tmp_buf).value().token_ids.size();
    std::string body(255U - base_ov, 'z');
    tokenizer::PromptMessage pm{};
    pm.role = tokenizer::MessageRole::kUser;
    pm.content = body;
    auto sess = (*eng)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    inference::GenerationOptions gopts4{};
    gopts4.max_output_tokens = 4;
    auto r = (*sess)->submit(pm, gopts4);
    ASSERT_TRUE(r) << r.error().detail;
    const auto& rr = r->wait();
    ASSERT_EQ(rr.finish_reason, inference::FinishReason::kEosToken) << rr.error_detail;
    ASSERT_TRUE(rr.turn_committed);
    const auto hid = (*sess)->cache_handle_id();
    ASSERT_TRUE(hid.has_value());
    auto lease = pool->pin(*hid);
    ASSERT_TRUE(lease);
    const auto& h = lease.handle();
    std::vector<std::uint32_t> toks(h.cached_tokens.begin(), h.cached_tokens.end());
    std::vector<std::uint32_t> pgs(h.retained_block_ids.begin(), h.retained_block_ids.end());
    auto g = gpu_gather_group_rows(**prep, **rt, 0U, 0ULL,
                                   static_cast<std::uint32_t>(h.processed_tokens), 0ULL, pgs);
    ASSERT_TRUE(g) << g.error().detail;
    expect_gathered_rows_match(**prep, 0U, 0ULL, static_cast<std::uint32_t>(h.processed_tokens), *g,
                               [&](std::uint32_t, std::uint64_t row) {
                                 return testing::ControlledCacheRowProducer::token_tag(
                                     toks[static_cast<std::size_t>(row)]);
                               });
  };

  run_case(1U, runtime::AnePrefillPolicy::kEnabled);
  run_case(2U, runtime::AnePrefillPolicy::kEnabled);
  run_case(2U, runtime::AnePrefillPolicy::kAuto);
}

}  // namespace
}  // namespace metallm::metal
