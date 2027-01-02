#include "metallm/inference/scheduler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "metallm/inference/session.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/catalog.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/minimal_tokenizer_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/qwen4_fixture.hpp"
#include "support/scripted_batch_executor.hpp"
#include "support/test_execution.hpp"

namespace metallm::inference {
namespace {

using models::ModelStore;
using models::ResolvedModel;
using runtime::AnePrefillCapability;
using runtime::AnePrefillPolicy;
using runtime::DeviceCapabilities;
using runtime::ExecutionPhase;
using runtime::ExecutionRegistry;
using runtime::ExecutionTarget;
using runtime::GraphOpKind;
using runtime::LoadPlan;
using runtime::MeasuredPlacementEvidence;
using runtime::ReservationLedger;
using runtime::ScratchBufferRole;
using runtime::ScratchBufferSpec;
using runtime::ScratchScheduleSpec;
using runtime::WorkloadSettings;
using testing::FailureScript;
using testing::ObservedBatchRow;
using testing::ObservedSubmission;
using testing::RowFailureScript;
using testing::ScriptedBatchExecutor;
using testing::TestOnlyExecution;
using tokenizer::MessageRole;
using tokenizer::PreparedTokenizer;
using tokenizer::PromptMessage;

constexpr std::uint64_t kKiB = 1ULL << 10U;
constexpr std::uint64_t kMiB = 1ULL << 20U;
constexpr std::uint64_t kGiB = 1ULL << 30U;

struct SchedulerTestFixture {
  testing::TempDir store_dir;
  ModelStore store;
  ResolvedModel model;
  std::shared_ptr<const PreparedTokenizer> tokenizer;
  DeviceCapabilities device;

  explicit SchedulerTestFixture(std::uint32_t max_context = 512)
      : store(testing::open_store(store_dir.path())) {
    testing::Qwen3Shape shape;
    shape.context = max_context;
    shape.vocabulary = 262;
    shape.include_tokenizer = false;
    auto files = testing::qwen3_safetensors(shape);
    files.push_back(testing::InMemoryFile{
        "tokenizer.json",
        testing::to_bytes(testing::minimal_qwen3_tokenizer_json())});
    files.push_back(testing::InMemoryFile{
        "tokenizer_config.json",
        testing::to_bytes(testing::minimal_qwen3_tokenizer_config_json())});

    const models::ArtifactId id =
        testing::publish_files(store, files).manifest().id;
    auto indexed = models::describe(store, id, models::ParseLimits{});
    EXPECT_TRUE(indexed) << indexed.error().detail;
    EXPECT_TRUE(indexed->inspection) << indexed->inspection.error().detail;

    auto resolved = models::AdapterRegistry::default_adapters().resolve(
        *indexed->inspection);
    EXPECT_TRUE(resolved) << resolved.error().detail;
    model = std::move(*resolved);
    model.tokenizer.eos_tokens = {258, 256};

    auto loaded = PreparedTokenizer::load(store, model);
    EXPECT_TRUE(loaded) << loaded.error().detail;
    tokenizer = std::move(*loaded);

    device.name = "Synthetic Apple M-Series";
    device.registry_id = 0x51500001ULL;
    device.apple_families = {9};
    device.unified_memory = true;
    device.page_size = 16 * kKiB;
    device.max_buffer_length = 256 * kMiB;
    device.recommended_max_working_set = 16 * kGiB;
    device.unified_memory_bytes = 32 * kGiB;
    device.os_build = "24D70";
  }

  std::vector<std::uint32_t> encode_single_user(std::string_view text) const {
    tokenizer::EncodingScratch scratch;
    PromptMessage pm;
    pm.role = MessageRole::kUser;
    pm.content = text;
    std::vector<std::uint32_t> buf(
        std::max<std::size_t>(512U, text.size() + 128U));
    auto enc = tokenizer->encode_prompt(std::span(&pm, 1), {}, scratch,
                                        std::span<std::uint32_t>(buf));
    EXPECT_TRUE(enc) << enc.error().detail;
    if (!enc) {
      return {};
    }
    buf.resize(enc->token_ids.size());
    return buf;
  }

  std::int32_t output_projection_step() const {
    auto graph = runtime::compile_logical_graph(model);
    EXPECT_TRUE(graph) << graph.error().detail;
    if (!graph) {
      return -1;
    }
    for (std::size_t i = 0; i < graph->ops.size(); ++i) {
      if (graph->ops[i].kind == GraphOpKind::kOutputProjection) {
        return static_cast<std::int32_t>(i);
      }
    }
    return -1;
  }
};

PromptMessage make_user_msg(std::string_view text) {
  PromptMessage msg;
  msg.role = MessageRole::kUser;
  msg.content = text;
  return msg;
}

std::string drain_stream(GenerationRequest& req) {
  std::string out;
  std::array<char, 64> buf{};
  while (auto n = req.next_output(buf)) {
    out.append(buf.data(), *n);
  }
  return out;
}

bool scratch_disjoint(const BatchScratchLease& a,
                      const BatchScratchLease& b) noexcept {
  return a.arena_id != b.arena_id || a.offset + a.size_bytes <= b.offset ||
         b.offset + b.size_bytes <= a.offset;
}

bool owner_binding_disjoint(const BatchStateOwnerBinding& a,
                            const BatchStateOwnerBinding& b) noexcept {
  return a.buffer_index != b.buffer_index ||
         a.offset + a.size_bytes <= b.offset ||
         b.offset + b.size_bytes <= a.offset;
}

struct OwnerBindingPair {
  std::span<const BatchStateOwnerBinding> first;
  std::span<const BatchStateOwnerBinding> second;
};

void expect_owners_disjoint_by_id(OwnerBindingPair pair) {
  std::map<std::uint32_t, BatchStateOwnerBinding> map_a;
  for (const auto& x : pair.first) {
    ASSERT_TRUE(map_a.emplace(x.owner_id, x).second)
        << "duplicate owner_id " << x.owner_id;
  }
  std::map<std::uint32_t, BatchStateOwnerBinding> map_b;
  for (const auto& y : pair.second) {
    ASSERT_TRUE(map_b.emplace(y.owner_id, y).second)
        << "duplicate owner_id " << y.owner_id;
  }
  ASSERT_EQ(map_a.size(), map_b.size());
  for (const auto& [oid, x] : map_a) {
    const auto it = map_b.find(oid);
    ASSERT_NE(it, map_b.end()) << "missing owner_id " << oid;
    EXPECT_TRUE(owner_binding_disjoint(x, it->second))
        << "owner " << oid << " ranges alias across bindings";
  }
  // Also verify every owner pair across both sets is physically disjoint.
  for (const auto& x : pair.first) {
    for (const auto& y : pair.second) {
      EXPECT_TRUE(owner_binding_disjoint(x, y))
          << "owner " << x.owner_id << " aliases owner " << y.owner_id;
    }
  }
}

void expect_owners_within_plan(
    const std::vector<BatchStateOwnerBinding>& bindings,
    const std::vector<runtime::StateOwnerRange>& plan_ranges) {
  std::map<std::uint32_t, const runtime::StateOwnerRange*> by_owner;
  for (const auto& r : plan_ranges) {
    ASSERT_TRUE(by_owner.emplace(r.owner_id, &r).second);
  }
  std::set<std::uint32_t> seen;
  for (const auto& b : bindings) {
    ASSERT_TRUE(seen.insert(b.owner_id).second);
    const auto it = by_owner.find(b.owner_id);
    ASSERT_NE(it, by_owner.end()) << "unexpected owner_id " << b.owner_id;
    const runtime::StateOwnerRange& pr = *it->second;
    EXPECT_EQ(b.primary_state_id, pr.primary_state_id);
    EXPECT_EQ(b.buffer_index, pr.buffer_index);
    EXPECT_EQ(b.size_bytes, pr.per_sequence_bytes);
    EXPECT_GE(b.offset, pr.offset);
    EXPECT_LE(b.offset + b.size_bytes, pr.offset + pr.total_bytes);
  }
  EXPECT_EQ(seen.size(), by_owner.size());
}

StateOwnerCheckpoint make_owner_checkpoint(const models::StateSpec& st,
                                           std::uint64_t processed_position) {
  StateOwnerCheckpoint cp{};
  cp.state_id = st.id;
  cp.processed_position = processed_position;
  return cp;
}

std::vector<std::uint32_t> make_source_blocks(std::size_t token_count) {
  constexpr std::size_t kTokensPerBlock = 16;
  const std::size_t count =
      (token_count + kTokensPerBlock - 1U) / kTokensPerBlock;
  std::vector<std::uint32_t> blocks;
  blocks.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    blocks.push_back(static_cast<std::uint32_t>(i));
  }
  return blocks;
}

// Reconstructs each turn's observed prefill input token sequence starting from
// submission index `start_idx` so callers can identify turns strictly by their
// unique encoded input span in the current workload.
std::map<std::uint64_t, std::vector<std::uint32_t>> collect_prefill_tokens_from(
    const std::vector<ObservedSubmission>& obs, std::size_t start_idx = 0) {
  std::map<std::uint64_t, std::vector<std::uint32_t>> by_turn;
  for (std::size_t i = start_idx; i < obs.size(); ++i) {
    for (const ObservedBatchRow& r : obs[i].rows) {
      if (r.phase == BatchRowPhase::kPrefillChunk) {
        auto& vec = by_turn[r.turn_id];
        if (vec.size() == r.start_position) {
          vec.insert(vec.end(), r.input_tokens.begin(), r.input_tokens.end());
        }
      }
    }
  }
  return by_turn;
}

std::optional<std::uint64_t> find_turn_by_tokens(
    const std::map<std::uint64_t, std::vector<std::uint32_t>>& by_turn,
    const std::vector<std::uint32_t>& expected_tokens) {
  for (const auto& [tid, toks] : by_turn) {
    if (toks == expected_tokens) {
      return tid;
    }
  }
  return std::nullopt;
}

AnePrefillCapability make_ane_fresh_capability(bool supports_overlap) {
  AnePrefillCapability cap{};
  cap.full_graph_coverage = true;
  cap.exports_all_state_to_metal = true;
  cap.exports_final_normalized_row = true;
  cap.masks_last_chunk_padding = true;
  cap.imports_prefix_from_metal = false;
  cap.direct_shared_backing = false;
  cap.max_chunk_tokens = 8;
  cap.ane_weight_bytes = 64 * kKiB;
  cap.shares_resident_weights_with_metal = false;
  cap.ane_scratch_bytes = 16 * kKiB;
  cap.handoff_staging_bytes = 8 * kKiB;
  cap.retained_metal_fallback_bytes = 16 * kKiB;
  cap.ane_preparation_peak_bytes = 16 * kKiB;
  cap.max_concurrent_predictions = 1;
  cap.output_handoff_slots = 1;
  cap.state_transfer_slots = 1;
  cap.staging_slots = 1;
  cap.supports_overlap_with_decode = supports_overlap;
  MeasuredPlacementEvidence ev{};
  ev.prefers_ane_fresh = true;
  ev.prefers_ane_resumed = false;
  ev.rationale = "test ANE fresh prefill";
  cap.measured_evidence = std::move(ev);
  return cap;
}

// ---------------------------------------------------------------------------
// 1. Admission: queued waiter re-evaluates live cache at admission, holds no
// cache pins while waiting, and survives caller input/scope drop.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     QueuedWaiterReevaluatesLiveCacheAtAdmissionAndSurvivesInputDrop) {
  SchedulerTestFixture f(256);

  auto exec = std::make_shared<ScriptedBatchExecutor>(
      ScriptedBatchExecutor::Config{.default_tokens = {79, 75, 258}});
  ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

  auto pool = std::make_shared<SequenceCachePool>(8);
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 256;
  cfg.max_in_flight_requests = 4;
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  const std::vector<std::uint32_t> waiter_prompt_ids =
      f.encode_single_user("shared-prefix-waiter-prompt");
  const std::size_t waiter_prompt_len = waiter_prompt_ids.size();
  ASSERT_GT(waiter_prompt_len, 8U);

  std::vector<StateOwnerCheckpoint> initial_owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      initial_owners.push_back(make_owner_checkpoint(st, 4));
    }
  }
  auto stale_id = pool->publish_shared_prefix(
      "scope-evict", (*engine)->execution_identity(),
      SequenceCacheUpdate{
          .cached_tokens = std::span(waiter_prompt_ids.data(), 4),
          .processed_tokens = 4,
          .has_next_token_logits = false,
          .state_owners = initial_owners,
          .storage_generation = 1});
  ASSERT_TRUE(stale_id);

  exec->set_hold_all(true);
  GenerationOptions gopts;
  gopts.max_output_tokens = 8;

  const PromptMessage blocker_msg = make_user_msg("blocker");
  auto req1 = (*engine)->generate(std::span(&blocker_msg, 1), {}, gopts);
  ASSERT_TRUE(req1) << req1.error().detail;
  ScriptedBatchExecutor::ReleaseGuard guard_req1(*exec);
  ASSERT_TRUE(exec->wait_for_held_count(1));

  GenerationRequest req2;
  GenerationRequest req3;
  {
    std::string temp_prompt = "shared-prefix-waiter-prompt";
    std::string temp_scope_evict = "scope-evict";
    std::string temp_scope_late = "scope-late";
    PromptMessage m2 = make_user_msg(temp_prompt);
    PromptMessage m3 = make_user_msg(temp_prompt);

    auto r2 =
        (*engine)->generate(std::span(&m2, 1), {}, gopts, temp_scope_evict);
    ASSERT_TRUE(r2) << r2.error().detail;
    req2 = std::move(*r2);

    auto r3 =
        (*engine)->generate(std::span(&m3, 1), {}, gopts, temp_scope_late);
    ASSERT_TRUE(r3) << r3.error().detail;
    req3 = std::move(*r3);

    temp_prompt.assign(temp_prompt.size(), 'X');
    temp_scope_evict.assign(temp_scope_evict.size(), 'Y');
    temp_scope_late.assign(temp_scope_late.size(), 'Z');
  }
  ScriptedBatchExecutor::ReleaseGuard guard_waiters(*exec);

  EXPECT_TRUE(pool->evict_handle(*stale_id));
  EXPECT_FALSE(pool->is_live(*stale_id));

  const std::size_t shared_len = waiter_prompt_len - 3;
  std::vector<StateOwnerCheckpoint> late_owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      late_owners.push_back(make_owner_checkpoint(st, shared_len));
    }
  }
  auto late_id = pool->publish_shared_prefix(
      "scope-late", (*engine)->execution_identity(),
      SequenceCacheUpdate{
          .cached_tokens = std::span(waiter_prompt_ids.data(), shared_len),
          .processed_tokens = shared_len,
          .has_next_token_logits = false,
          .state_owners = late_owners,
          .storage_generation = 2});
  ASSERT_TRUE(late_id);

  exec->release_all_holds();

  EXPECT_EQ(req1->wait().assistant_text, "OK");
  const auto& res2 = req2.wait();
  EXPECT_EQ(res2.finish_reason, FinishReason::kEosToken);
  EXPECT_TRUE(res2.resume_plan.full_recompute);
  EXPECT_EQ(res2.resume_plan.resume_position, 0U);

  const auto& res3 = req3.wait();
  EXPECT_EQ(res3.finish_reason, FinishReason::kEosToken);
  EXPECT_TRUE(res3.resume_plan.shared_prefix_hit);
  EXPECT_EQ(res3.resume_plan.resume_position, shared_len);
  EXPECT_EQ(res3.resume_plan.replay_tokens, waiter_prompt_len - shared_len);
  EXPECT_EQ(res3.assistant_text, "OK");
}

// ---------------------------------------------------------------------------
// 2. Admission fairness: oldest-fitting bypass, first-claim-after-bypass, and
// idle unpinned cache reclamation.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     OldestFittingBypassFirstClaimAndIdleCacheReclamation) {
  SchedulerTestFixture f(256);

  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 4},
          .default_tokens = {65, 258}});
  ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

  auto pool = std::make_shared<SequenceCachePool>(8);
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 200;
  cfg.max_active_sequence_tokens = 260;
  cfg.max_in_flight_requests = 8;
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  std::vector<std::uint32_t> idle_toks(100, 65);
  std::vector<StateOwnerCheckpoint> owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      owners.push_back(make_owner_checkpoint(st, 100));
    }
  }
  auto idle_handle = pool->publish_shared_prefix(
      "idle-reclaim-scope", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = idle_toks,
                          .processed_tokens = 100,
                          .has_next_token_logits = false,
                          .state_owners = owners,
                          .storage_generation = 1});
  ASSERT_TRUE(idle_handle);
  ASSERT_TRUE(pool->is_live(*idle_handle));

  exec->set_hold_predicate([](const ObservedSubmission& s) {
    return s.phase == ExecutionPhase::kProjectAndSample;
  });

  const PromptMessage msg_a = make_user_msg("turn-A");
  GenerationOptions opt_a;
  opt_a.max_output_tokens = 135;
  auto req_a = (*engine)->generate(std::span(&msg_a, 1), {}, opt_a);
  ASSERT_TRUE(req_a) << req_a.error().detail;
  ScriptedBatchExecutor::ReleaseGuard guard_a(*exec);
  ASSERT_TRUE(exec->wait_for_held_count(1));

  const PromptMessage msg_b = make_user_msg("turn-B-large");
  GenerationOptions opt_b;
  opt_b.max_output_tokens = 150;
  auto req_b = (*engine)->generate(std::span(&msg_b, 1), {}, opt_b);
  ScriptedBatchExecutor::ReleaseGuard guard_b(*exec);
  ASSERT_TRUE(req_b) << req_b.error().detail;

  const PromptMessage msg_c = make_user_msg("turn-C-small");
  GenerationOptions opt_c;
  opt_c.max_output_tokens = 0;
  auto req_c = (*engine)->generate(std::span(&msg_c, 1), {}, opt_c);
  ScriptedBatchExecutor::ReleaseGuard guard_c(*exec);
  ASSERT_TRUE(req_c) << req_c.error().detail;

  const auto& res_c = req_c->wait();
  EXPECT_EQ(res_c.finish_reason, FinishReason::kTokenLimit);
  EXPECT_FALSE(pool->is_live(*idle_handle))
      << "idle unpinned cache entry should have been reclaimed at admission";

  const PromptMessage msg_d = make_user_msg("turn-D-tiny");
  GenerationOptions opt_d;
  opt_d.max_output_tokens = 60;
  auto req_d = (*engine)->generate(std::span(&msg_d, 1), {}, opt_d);
  ASSERT_TRUE(req_d) << req_d.error().detail;
  ScriptedBatchExecutor::ReleaseGuard guard_d(*exec);

  {
    std::set<std::uint64_t> turns_before_a_done;
    for (const auto& s : exec->observed_submissions()) {
      for (const auto& r : s.rows) {
        turns_before_a_done.insert(r.turn_id);
      }
    }
    EXPECT_EQ(turns_before_a_done.size(), 2U);
  }

  exec->release_all_holds();

  const auto& res_a = req_a->wait();
  const auto& res_b = req_b->wait();
  const auto& res_d = req_d->wait();
  EXPECT_EQ(res_a.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(res_b.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(res_d.finish_reason, FinishReason::kEosToken);

  const auto tokens_b = f.encode_single_user("turn-B-large");
  const auto tokens_d = f.encode_single_user("turn-D-tiny");
  const auto obs = exec->observed_submissions();
  const auto by_turn = collect_prefill_tokens_from(obs);
  const auto tid_b = find_turn_by_tokens(by_turn, tokens_b);
  const auto tid_d = find_turn_by_tokens(by_turn, tokens_d);
  ASSERT_TRUE(tid_b.has_value());
  ASSERT_TRUE(tid_d.has_value());

  std::optional<std::size_t> first_b_sub;
  std::optional<std::size_t> first_d_sub;
  for (std::size_t i = 0; i < obs.size(); ++i) {
    for (const auto& r : obs[i].rows) {
      if (r.turn_id == *tid_b && !first_b_sub.has_value()) {
        first_b_sub = i;
      }
      if (r.turn_id == *tid_d && !first_d_sub.has_value()) {
        first_d_sub = i;
      }
    }
  }
  ASSERT_TRUE(first_b_sub.has_value() && first_d_sub.has_value());
  EXPECT_LT(*first_b_sub, *first_d_sub);
}

// ---------------------------------------------------------------------------
// 3. Fix 4: Shared prefix storage is charged exactly once across idle, pinned,
// and shared concurrent use, plus each continuation's private growth.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     SharedPrefixChargedOnceAcrossIdlePinnedAndConcurrentContinuations) {
  SchedulerTestFixture f(256);

  const std::string prompt_text =
      "an actual common prompt plus a suffix to process";
  const std::vector<std::uint32_t> full_ids = f.encode_single_user(prompt_text);
  ASSERT_GT(full_ids.size(), 10U);
  const std::size_t shared_len = full_ids.size() - 1;
  constexpr std::uint32_t kMaxOut = 8;
  const std::uint64_t growth_each = 1ULL + kMaxOut;
  const std::uint64_t one_fits_budget = shared_len + growth_each;
  const std::uint64_t two_fit_budget = shared_len + 2ULL * growth_each;

  std::vector<StateOwnerCheckpoint> owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      owners.push_back(make_owner_checkpoint(st, shared_len));
    }
  }

  auto run_budget_case = [&](std::uint64_t budget, bool expect_concurrent) {
    SCOPED_TRACE(expect_concurrent ? "two_fit_budget" : "one_fits_budget");
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 2},
            .default_tokens = {65, 66, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 2;
    cfg.max_context_tokens = 256;
    cfg.max_active_sequence_tokens = budget;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    ASSERT_TRUE(pool->publish_shared_prefix(
        "shared-budget-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{
            .cached_tokens = std::span(full_ids.data(), shared_len),
            .processed_tokens = shared_len,
            .has_next_token_logits = false,
            .state_owners = owners,
            .storage_generation = 7}));

    // Hold Turn A's first kDecode so Turn A occupies its worker + shared pin +
    // private growth while Turn B arrives.
    std::atomic<bool> held_first_decode{false};
    exec->set_hold_predicate([&](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kDecode &&
             !held_first_decode.exchange(true);
    });

    GenerationOptions gopts;
    gopts.max_output_tokens = kMaxOut;
    const PromptMessage msg = make_user_msg(prompt_text);

    auto req_a = (*engine)->generate(std::span(&msg, 1), {}, gopts,
                                     "shared-budget-scope");
    ASSERT_TRUE(req_a) << req_a.error().detail;
    ScriptedBatchExecutor::ReleaseGuard guard_a(*exec);
    ASSERT_TRUE(exec->wait_for_held_count(1));

    const std::uint64_t turn_a =
        exec->observed_submissions().front().rows.front().turn_id;

    auto req_b = (*engine)->generate(std::span(&msg, 1), {}, gopts,
                                     "shared-budget-scope");
    ASSERT_TRUE(req_b) << req_b.error().detail;
    ScriptedBatchExecutor::ReleaseGuard guard_b(*exec);

    if (expect_concurrent) {
      // Positive concurrency check (bounded wait only bounds failure): Turn B
      // must start executing while Turn A is still held in flight!
      ASSERT_TRUE(exec->wait_for_observed(
          [turn_a](const std::vector<ObservedSubmission>& obs) {
            for (const auto& s : obs) {
              for (const auto& r : s.rows) {
                if (r.turn_id != turn_a) {
                  return true;
                }
              }
            }
            return false;
          }));
      EXPECT_EQ((*engine)->active_workers(), 2U);
    }

    exec->release_all_holds();
    const auto& res_a = req_a->wait();
    const auto& res_b = req_b->wait();
    EXPECT_EQ(res_a.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res_b.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(res_a.resume_plan.shared_prefix_hit);
    EXPECT_TRUE(res_b.resume_plan.shared_prefix_hit);
    EXPECT_EQ(res_a.resume_plan.resume_position, shared_len);
    EXPECT_EQ(res_b.resume_plan.resume_position, shared_len);
    EXPECT_EQ(res_a.assistant_text, "AB");
    EXPECT_EQ(res_b.assistant_text, "AB");

    // Verify exclusion or overlap strictly from recorded live intervals (no
    // negative timing windows!).
    const auto obs = exec->observed_submissions();
    std::map<std::uint64_t, ObservedSubmission> by_id;
    std::optional<std::uint64_t> turn_b;
    std::size_t last_a = 0;
    std::size_t first_b = obs.size();
    for (std::size_t i = 0; i < obs.size(); ++i) {
      by_id[obs[i].submission_id] = obs[i];
      for (const auto& r : obs[i].rows) {
        if (r.turn_id == turn_a) {
          last_a = i;
        } else {
          turn_b = r.turn_id;
          first_b = std::min(first_b, i);
        }
      }
    }
    ASSERT_TRUE(turn_b.has_value());
    bool saw_live_overlap = false;
    for (const auto& s : obs) {
      bool s_has_a = false;
      bool s_has_b = false;
      for (const auto& r : s.rows) {
        if (r.turn_id == turn_a) s_has_a = true;
        if (r.turn_id == *turn_b) s_has_b = true;
      }
      if (s_has_a && s_has_b) {
        saw_live_overlap = true;
      }
      for (const std::uint64_t oid : s.concurrent_submission_ids) {
        const auto& other = by_id.at(oid);
        for (const auto& r : other.rows) {
          if ((s_has_a && r.turn_id == *turn_b) ||
              (s_has_b && r.turn_id == turn_a)) {
            saw_live_overlap = true;
          }
        }
      }
    }
    EXPECT_EQ(saw_live_overlap, expect_concurrent);
    if (!expect_concurrent) {
      EXPECT_GT(first_b, last_a)
          << "at one-fits budget, Turn B must wait until Turn A completes";
    }
  };

  run_budget_case(one_fits_budget, /*expect_concurrent=*/false);
  run_budget_case(two_fit_budget, /*expect_concurrent=*/true);

  // Exact-hit without usable logits whose pinned prefix + 1 replay + output
  // allowance exceeds budget (`N + 1 + kMaxOut > N + kMaxOut`), while cold
  // replay fits (`N + kMaxOut <= N + kMaxOut`): admission must drop the
  // provisional prefix pin, reclaim the idle prefix, and complete cold without
  // stalling or requiring another arrival/cancellation.
  {
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 1;
    cfg.max_context_tokens = 256;
    cfg.max_active_sequence_tokens = full_ids.size() + kMaxOut;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    std::vector<StateOwnerCheckpoint> exact_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        exact_owners.push_back(make_owner_checkpoint(st, full_ids.size()));
      }
    }
    ASSERT_TRUE(pool->publish_shared_prefix(
        "exact-no-logits-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = full_ids,
                            .processed_tokens = full_ids.size(),
                            .has_next_token_logits = false,
                            .state_owners = exact_owners,
                            .storage_generation = 1}));

    GenerationOptions gopts;
    gopts.max_output_tokens = kMaxOut;
    const PromptMessage msg = make_user_msg(prompt_text);
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts,
                                   "exact-no-logits-scope");
    ASSERT_TRUE(req) << req.error().detail;
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res.assistant_text, "A");
    EXPECT_TRUE(res.resume_plan.full_recompute);
    EXPECT_EQ(res.resume_plan.resume_position, 0U);
    EXPECT_EQ(res.resume_plan.replay_tokens, full_ids.size());

    // Confirm the backend actually received the full cold prompt suffix
    // starting from position 0 matching `res.resume_plan`.
    const auto by_turn =
        collect_prefill_tokens_from(exec->observed_submissions());
    EXPECT_TRUE(find_turn_by_tokens(by_turn, full_ids).has_value());
  }
}

// Deliver several independent prompt results together. BatchCompletion permits
// publication before submit_batch returns. The next scheduling opportunity
// sees all the final rows, regardless of when workers process sampled IDs.
class GroupedPrefills final : public BatchExecutor {
 public:
  explicit GroupedPrefills(std::shared_ptr<ScriptedBatchExecutor> device)
      : device_(std::move(device)) {
    device_->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kPrefill &&
             std::ranges::any_of(
                 s.rows, [](const auto& r) { return r.is_final_chunk; });
    });
  }

  BatchCapabilities capabilities() const override {
    return device_->capabilities();
  }

  Result<void> submit_batch(const BatchSubmission& batch,
                            BatchCompletion&& completion) const override {
    auto result = device_->submit_batch(batch, std::move(completion));
    if (!result) return result;
    if (!published_) {
      if (!device_->wait_for_held_count(
              capabilities().max_in_flight_submissions,
              std::chrono::milliseconds::zero())) {
        return result;
      }
      device_->release_all_holds();
      published_ = true;
    }
    // Finish subsequent chunks before accepting more work. Both unfinished
    // prompts are then eligible at every chunk boundary.
    EXPECT_TRUE(device_->wait_for_in_flight_zero());
    return result;
  }

 private:
  std::shared_ptr<ScriptedBatchExecutor> device_;
  mutable bool published_ = false;
};

runtime::Assessment assess_grouped_prefills(const SchedulerTestFixture& f,
                                            WorkloadSettings ws) {
  const auto workers = ws.worker_limit;
  TestOnlyExecution::Options opt;
  opt.scratch_schedule_builder =
      [workers](const ResolvedModel&, const runtime::ShapeEnvelope&,
                ExecutionTarget) -> Result<ScratchScheduleSpec> {
    ScratchScheduleSpec sc;
    sc.output_slots = workers;
    // Independent prompt workspaces and final rows can all be in flight.
    for (std::uint32_t i = 0; i < workers; ++i) {
      sc.buffers.push_back(
          ScratchBufferSpec{.id = i + 1,
                            .name = "prefill_" + std::to_string(i),
                            .phase = ExecutionPhase::kPrefill,
                            .size_bytes = 4096,
                            .slot_index = i});
    }
    return sc;
  };
  ExecutionRegistry reg;
  reg.add(std::make_shared<TestOnlyExecution>(opt));
  ws.cache_budget_bytes = 64 * kMiB;
  ws.max_context_tokens = 256;
  ws.reserved_sessions = workers;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  return runtime::assess(f.model, f.device, reg, ws, ledger,
                         f.tokenizer->resources());
}

TEST(SchedulerContractTest,
     RoundRobinAcrossBatchBoundariesAndBoundedLongPromptProgress) {
  SchedulerTestFixture f(256);
  constexpr std::uint32_t kWorkers = 5;
  constexpr std::uint32_t kBudget = 2;
  const auto assessed = assess_grouped_prefills(
      f, {.worker_limit = kWorkers, .max_batch_tokens = kBudget});
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "expected a plan with independent prefill slots";
  }
  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = kWorkers},
          .default_tokens = {65, 66, 67, 68, 258}});
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.batch_executor = std::make_shared<GroupedPrefills>(exec);
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  GenerationOptions opts;
  opts.max_output_tokens = 5;
  auto submit = [&](std::string_view text) {
    const auto msg = make_user_msg(text);
    return (*engine)->generate(std::span(&msg, 1), {}, opts);
  };
  auto a = submit("s1");
  auto b = submit("s2");
  auto c = submit("s3");
  ScriptedBatchExecutor::ReleaseGuard streams(*exec);
  ASSERT_TRUE(a && b && c);
  ASSERT_TRUE(exec->wait_for_held_count(3));
  const auto inputs = collect_prefill_tokens_from(exec->observed_submissions());
  std::set<std::uint64_t> pending;
  for (const auto* text : {"s1", "s2", "s3"}) {
    const auto tid = find_turn_by_tokens(inputs, f.encode_single_user(text));
    ASSERT_TRUE(tid.has_value());
    ASSERT_TRUE(pending.insert(*tid).second);
  }

  // Complete the three final chunks together with the first non-final
  // chunk of each long prompt. Projection participates in the decode
  // rotation and requires no worker acknowledgement before its first turn.
  const auto start = exec->observed_submissions().size();
  exec->set_hold_all(true);
  auto p = submit("long-prompt-alpha-with-many-tokens-for-chunking");
  auto q = submit("long-prompt-bravo-with-many-tokens-for-chunking");
  ScriptedBatchExecutor::ReleaseGuard prompts(*exec);
  ASSERT_TRUE(p && q);
  ASSERT_TRUE(exec->wait_for_observed([](const auto& history) {
    return std::ranges::any_of(history, [](const auto& s) {
      return s.phase == ExecutionPhase::kProjectAndSample;
    });
  }));
  for (auto* r : {&*a, &*b, &*c, &*p, &*q}) {
    const auto& result = r->wait();
    EXPECT_EQ(result.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(result.assistant_text, "ABCD");
  }

  const auto obs = exec->observed_submissions();
  ASSERT_GE(obs.size(), start + 2);
  std::set<std::uint64_t> runnable;
  for (std::size_t i = start; i < start + 2; ++i) {
    ASSERT_EQ(obs[i].rows.size(), 1U);
    const auto& r = obs[i].rows.front();
    ASSERT_EQ(r.phase, BatchRowPhase::kPrefillChunk);
    ASSERT_FALSE(r.is_final_chunk);
    runnable.insert(r.turn_id);
  }
  ASSERT_EQ(runnable.size(), 2U);
  const auto streams_by_id = pending;
  std::optional<std::uint64_t> last_prompt;
  std::size_t competing_chunks = 0;
  std::size_t projected_batches = 0;
  bool packed = false;
  std::set<std::uint64_t> served_since_chunk;
  bool saw_repeat = false;
  for (std::size_t i = 0; i < obs.size(); ++i) {
    const auto& s = obs[i];
    std::size_t tokens = 0;
    std::set<std::uint64_t> unique;
    for (const auto& r : s.rows) {
      tokens += r.input_tokens.size();
      EXPECT_EQ(r.valid_tokens, r.input_tokens.size());
      EXPECT_TRUE(unique.insert(r.turn_id).second);
    }
    EXPECT_EQ(tokens, s.total_valid_tokens);
    EXPECT_LE(tokens, kBudget);
    if (i < start + 2) continue;
    std::size_t projected = 0;
    bool decode = false;
    for (const auto& r : s.rows) {
      if (streams_by_id.contains(r.turn_id)) {
        if (r.phase == BatchRowPhase::kProjectAndSample) {
          EXPECT_EQ(pending.erase(r.turn_id), 1U);
          ++projected;
        } else if (r.phase == BatchRowPhase::kDecodeStep) {
          decode = true;
        }
      } else if (r.phase == BatchRowPhase::kPrefillChunk) {
        if (runnable.size() == 2) {
          EXPECT_NE(last_prompt, r.turn_id) << "runnable prompts must rotate";
          last_prompt = r.turn_id;
          ++competing_chunks;
        }
        if (r.is_final_chunk) runnable.erase(r.turn_id);
        served_since_chunk.clear();
      }
    }
    if (!runnable.empty()) {
      for (const auto& r : s.rows) {
        if (streams_by_id.contains(r.turn_id)) {
          EXPECT_TRUE(served_since_chunk.insert(r.turn_id).second)
              << "a runnable prompt must advance before a stream repeats";
        }
      }
    }
    if (projected > 0) {
      ++projected_batches;
      packed = packed || projected == kBudget;
    }
    if (decode) {
      EXPECT_TRUE(pending.empty()) << "a ready first projection was skipped";
      saw_repeat = true;
    }
  }
  EXPECT_TRUE(pending.empty());
  EXPECT_TRUE(packed);
  EXPECT_GE(projected_batches, 2U);
  EXPECT_TRUE(saw_repeat);
  EXPECT_GE(competing_chunks, 8U);
  EXPECT_TRUE(runnable.empty());
}

TEST(SchedulerContractTest,
     ExplicitMixedMetalBatchRequiresCapabilityAndCombinedTokenBudget) {
  SchedulerTestFixture f(256);
  const std::string long_text(192, 'p');
  const auto long_msg = make_user_msg(long_text);
  const auto short_msg = make_user_msg("stream");
  const auto long_ids = f.encode_single_user(long_text);
  const auto short_ids = f.encode_single_user("stream");
  GenerationOptions opts;
  opts.max_output_tokens = 5;
  constexpr std::uint32_t kBudget = 4;

  for (const bool mixing : {false, true}) {
    SCOPED_TRACE(mixing ? "mixing enabled" : "mixing disabled");
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 1,
                             .supports_mixed_prefill_decode_batch = mixing},
            .default_tokens = {88, 89, 90, 258}});
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 2;
    cfg.max_context_tokens = 256;
    cfg.max_batch_tokens = kBudget;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    // A worker may deliver its token after the prompt finishes. Supply work
    // until a decode actually competes with an unfinished prompt. Check every
    // such opportunity, including the first one, for both capability settings.
    bool competed = false;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
      const auto start = exec->observed_submissions().size();
      exec->set_hold_all(true);
      auto prompt = (*engine)->generate(std::span(&long_msg, 1), {}, opts);
      ScriptedBatchExecutor::ReleaseGuard guard_prompt(*exec);
      ASSERT_TRUE(prompt);
      ASSERT_TRUE(exec->wait_for_held_count(1));
      auto stream = (*engine)->generate(std::span(&short_msg, 1), {}, opts);
      ScriptedBatchExecutor::ReleaseGuard guard_stream(*exec);
      ASSERT_TRUE(stream);
      exec->release_all_holds();
      ASSERT_EQ(stream->wait().assistant_text, "XYZ");
      ASSERT_EQ(prompt->wait().assistant_text, "XYZ");

      const auto obs = exec->observed_submissions();
      const auto inputs = collect_prefill_tokens_from(obs, start);
      const auto prompt_id = find_turn_by_tokens(inputs, long_ids);
      const auto stream_id = find_turn_by_tokens(inputs, short_ids);
      ASSERT_TRUE(prompt_id && stream_id && *prompt_id != *stream_id);
      bool pending = false;
      for (std::size_t i = start; i < obs.size(); ++i) {
        const auto& s = obs[i];
        std::size_t tokens = 0;
        bool decode = false;
        bool prefill = false;
        bool next_pending = pending;
        bool advances_prompt = false;
        for (const auto& row : s.rows) {
          tokens += row.input_tokens.size();
          EXPECT_EQ(row.input_tokens.size(), row.valid_tokens);
          if (row.phase == BatchRowPhase::kDecodeStep) {
            decode = true;
            if (pending) EXPECT_EQ(row.turn_id, *stream_id);
          }
          if (row.phase == BatchRowPhase::kPrefillChunk) {
            prefill = true;
            if (row.turn_id == *prompt_id) {
              advances_prompt = row.valid_tokens > 0;
              next_pending = !row.is_final_chunk;
            }
          }
        }
        EXPECT_EQ(tokens, s.total_valid_tokens);
        EXPECT_LE(tokens, kBudget);
        if (decode && prefill) EXPECT_TRUE(mixing);
        // A single submission slot means the previous prompt chunk has
        // completed. Its remaining IDs are eligible for the spare budget.
        if (decode && pending) {
          competed = true;
          EXPECT_EQ(advances_prompt, mixing);
        }
        pending = next_pending;
      }
      EXPECT_FALSE(pending);
    } while (!competed && std::chrono::steady_clock::now() < deadline);
    ASSERT_TRUE(competed) << "no decode observed during prompt prefill";
  }
}

// ---------------------------------------------------------------------------
// 6. Fix 1: A blocked round lead must not stall runnable independent work,
// including a projection consumer that became ready after the round snapshot.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     BlockedDecodeLeadSkipsToRunnableProjectionConsumerWithoutStalling) {
  SchedulerTestFixture f(256);
  const std::int32_t proj = f.output_projection_step();
  ASSERT_GT(proj, 1);

  // Legal overlap-capable plan with 1 shared `decode_ws` and 2 distinct
  // `kProjectAndSample` slots (`proj_0`, `proj_1`) + 2 `kOutputHandoff` slots.
  // While Turn C holds `decode_ws` + `proj_0`, Turn A (in `round_remaining_`
  // waiting for `decode_ws`) is blocked, while Turn B (becoming ready for
  // projection after the round snapshot) can run immediately on `proj_1`!
  TestOnlyExecution::Options opt;
  opt.scratch_schedule_builder =
      [proj](const ResolvedModel&, const runtime::ShapeEnvelope&,
             ExecutionTarget) -> Result<ScratchScheduleSpec> {
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = true;
    sc.output_slots = 2;
    sc.buffers = {
        ScratchBufferSpec{.id = 1,
                          .name = "prefill_ws",
                          .phase = ExecutionPhase::kPrefill,
                          .size_bytes = 8 * kKiB,
                          .alignment = 256,
                          .first_step = 0,
                          .last_step = proj - 1},
        ScratchBufferSpec{.id = 2,
                          .name = "decode_ws",
                          .phase = ExecutionPhase::kDecode,
                          .size_bytes = 8 * kKiB,
                          .alignment = 256,
                          .first_step = 0,
                          .last_step = proj - 1},
        ScratchBufferSpec{.id = 3,
                          .name = "proj_0",
                          .phase = ExecutionPhase::kProjectAndSample,
                          .size_bytes = 8 * kKiB,
                          .alignment = 256,
                          .first_step = proj,
                          .last_step = proj,
                          .slot_index = 0},
        ScratchBufferSpec{.id = 4,
                          .name = "proj_1",
                          .phase = ExecutionPhase::kProjectAndSample,
                          .size_bytes = 8 * kKiB,
                          .alignment = 256,
                          .first_step = proj,
                          .last_step = proj,
                          .slot_index = 1},
        ScratchBufferSpec{.id = 5,
                          .name = "handoff_0",
                          .phase = ExecutionPhase::kHandoff,
                          .size_bytes = 256,
                          .alignment = 256,
                          .first_step = proj - 1,
                          .last_step = proj,
                          .role = ScratchBufferRole::kOutputHandoff,
                          .slot_index = 0},
        ScratchBufferSpec{.id = 6,
                          .name = "handoff_1",
                          .phase = ExecutionPhase::kHandoff,
                          .size_bytes = 256,
                          .alignment = 256,
                          .first_step = proj - 1,
                          .last_step = proj,
                          .role = ScratchBufferRole::kOutputHandoff,
                          .slot_index = 1},
    };
    return sc;
  };
  opt.retained_logits = runtime::RetainedLogitsRequirement{
      .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};

  ExecutionRegistry reg;
  reg.add(std::make_shared<TestOnlyExecution>(opt));
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 3;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens =
      1;  // Forces Turn C and Turn A into separate decode batches.
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                  f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "expected assessed LoadPlan";
  }

  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 4},
          .default_tokens = {65, 66, 258}});
  ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

  auto pool = std::make_shared<SequenceCachePool>(8);
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // Publish shared prompt with retained logits so C and A skip prefill and
  // enter decode together, then hold C's first kDecode (holding `decode_ws` +
  // `proj_0`) while A stays blocked in `round_remaining_` waiting on
  // `decode_ws`!
  const auto existing_ids = f.encode_single_user("existing");
  std::vector<StateOwnerCheckpoint> owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      owners.push_back(make_owner_checkpoint(st, existing_ids.size()));
    }
  }
  const auto existing_blocks = make_source_blocks(existing_ids.size());
  ASSERT_TRUE(pool->publish_shared_prefix(
      "blocked-lead-scope", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = existing_ids,
                          .processed_tokens = existing_ids.size(),
                          .has_next_token_logits = true,
                          .retained_logits_slot = 0U,
                          .state_owners = owners,
                          .storage_generation = 1,
                          .retained_block_ids = existing_blocks}));

  std::atomic<bool> held_first_decode{false};
  exec->set_hold_predicate([&](const ObservedSubmission& s) {
    if (s.phase == ExecutionPhase::kDecode &&
        !held_first_decode.exchange(true)) {
      return true;
    }
    return false;
  });

  GenerationOptions gopts;
  gopts.max_output_tokens = 4;
  const PromptMessage m_cached = make_user_msg("existing");
  const PromptMessage m_fresh = make_user_msg("fresh-unblocker");

  auto req_c = (*engine)->generate(std::span(&m_cached, 1), {}, gopts,
                                   "blocked-lead-scope");
  auto req_a = (*engine)->generate(std::span(&m_cached, 1), {}, gopts,
                                   "blocked-lead-scope");
  ScriptedBatchExecutor::ReleaseGuard guard_ca(*exec);
  ASSERT_TRUE(req_c && req_a);

  // Wait until C holds `decode_ws` + `proj_0` in flight and A has already
  // delivered its first token (so A is kReadyForDecode and blocked on
  // `decode_ws`!).
  ASSERT_TRUE(exec->wait_for_held_count(1));
  std::array<char, 4> byte_buf{};
  ASSERT_TRUE(req_a->next_output(byte_buf).has_value());

  // Now submit Turn B (uncached): B runs prefill on `prefill_ws`, finishes
  // prefill holding `handoff_0`, and becomes `kReadyForProjectAndSample` AFTER
  // A's decode round was snapshotted! B MUST NOT be stalled behind blocked
  // decode lead A: B MUST run its projection on `proj_1` while C is STILL held!
  const std::size_t mark_b = exec->observed_submissions().size();
  auto req_b = (*engine)->generate(std::span(&m_fresh, 1), {}, gopts);
  ASSERT_TRUE(req_b) << req_b.error().detail;
  ScriptedBatchExecutor::ReleaseGuard guard_b(*exec);

  const bool b_projected_while_c_held = exec->wait_for_observed(
      [mark_b](const std::vector<ObservedSubmission>& obs) {
        for (std::size_t i = mark_b; i < obs.size(); ++i) {
          if (obs[i].phase == ExecutionPhase::kProjectAndSample) {
            return true;
          }
        }
        return false;
      });
  EXPECT_TRUE(b_projected_while_c_held)
      << "runnable post-snapshot projection must bypass a blocked decode lead";

  // Release C's held decode -> C, A (preserving its round opportunity), and B
  // all complete cleanly without cancellation or any third arrival!
  exec->release_all_holds();
  EXPECT_EQ(req_c->wait().assistant_text, "AB");
  EXPECT_EQ(req_a->wait().assistant_text, "AB");
  EXPECT_EQ(req_b->wait().assistant_text, "AB");
}

// ---------------------------------------------------------------------------
// 7. Fix 2 & Projection audit: final hidden row is planned and reserved before
// production, stays disjoint from projection writes even when ordinary prefill
// scratch legally reuses memory with projection logits, survives held sampling
// reads while another prompt advances, and permits overlap on distinct ranges.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     FinalRowHandoffStaysDisjointFromProjectionWritesWithTemporalScratchReuse) {
  SchedulerTestFixture f(256);
  const std::int32_t proj = f.output_projection_step();
  ASSERT_GT(proj, 1);

  // Part A: Legal temporal reuse (exclusive schedule: prefill [0, proj-1] and
  // logits [proj, proj] reuse 8 KiB) while the planned final-row handoff stays
  // strictly disjoint and preserves per-turn marker bytes through projection!
  {
    TestOnlyExecution::Options opt;
    opt.scratch_schedule_builder =
        [proj](const ResolvedModel&, const runtime::ShapeEnvelope&,
               ExecutionTarget) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec sc;
      sc.allow_prefill_decode_overlap = false;
      sc.buffers = {
          ScratchBufferSpec{.id = 1,
                            .name = "prefill",
                            .phase = ExecutionPhase::kPrefill,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1},
          ScratchBufferSpec{.id = 2,
                            .name = "decode",
                            .phase = ExecutionPhase::kDecode,
                            .size_bytes = 4 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1},
          ScratchBufferSpec{.id = 3,
                            .name = "logits",
                            .phase = ExecutionPhase::kProjectAndSample,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = proj,
                            .last_step = proj},
      };
      return sc;
    };

    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 2;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ws.max_in_flight_requests = 6;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }
    const LoadPlan& plan = *assessed.plan;

    // Confirm ordinary prefill (8 KiB) and logits (8 KiB) legally reuse space
    // (< 16 KiB total) while still planning the disjoint final-row handoff.
    EXPECT_LT(plan.scratch_layout().total_metal_bytes, 16 * kKiB);

    // Backend-owned arena memory verifying producer-to-consumer marker survival
    // across prefill -> projection writes.
    std::mutex arena_mu;
    std::map<std::uint32_t, std::vector<std::byte>> arenas;
    for (const auto& a : plan.scratch_layout().arenas) {
      arenas.emplace(a.arena_id,
                     std::vector<std::byte>(a.size_bytes, std::byte{0}));
    }
    std::atomic<bool> marker_intact{true};
    std::atomic<bool> saw_projection{false};
    std::map<std::uint64_t, BatchScratchLease> produced_handoff_by_turn;

    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    exec->set_completion_hook([&](const ObservedSubmission& obs) {
      const std::scoped_lock lock(arena_mu);
      if (obs.phase == ExecutionPhase::kPrefill) {
        for (const auto& r : obs.rows) {
          if (r.is_final_chunk && r.handoff_lease.has_value()) {
            const auto& h = *r.handoff_lease;
            produced_handoff_by_turn[r.turn_id] = h;
            auto& buf = arenas.at(h.arena_id);
            const auto tag =
                static_cast<std::byte>((r.turn_id & 0x7FU) | 0x80U);
            std::fill_n(buf.data() + h.offset, h.size_bytes, tag);
          }
        }
      } else if (obs.phase == ExecutionPhase::kProjectAndSample) {
        saw_projection.store(true);
        // Simulate projection writing logits into every kProjectAndSample lease
        // and verify each row's handoff marker survives BOTH before and after!
        for (const auto& r : obs.rows) {
          if (!r.handoff_lease.has_value()) {
            marker_intact.store(false);
            continue;
          }
          const auto& h = *r.handoff_lease;
          const auto prod_it = produced_handoff_by_turn.find(r.turn_id);
          if (prod_it == produced_handoff_by_turn.end() ||
              !(prod_it->second == h)) {
            marker_intact.store(false);
          }
          for (const auto& s : obs.scratch_leases) {
            if (s.phase == ExecutionPhase::kProjectAndSample) {
              if (!scratch_disjoint(h, s)) {
                marker_intact.store(false);
              }
              auto& sbuf = arenas.at(s.arena_id);
              std::fill_n(sbuf.data() + s.offset, s.size_bytes,
                          std::byte{0x55});
            }
          }
          auto& hbuf = arenas.at(h.arena_id);
          const auto expected_tag =
              static_cast<std::byte>((r.turn_id & 0x7FU) | 0x80U);
          for (std::uint64_t off = 0; off < h.size_bytes; ++off) {
            if (hbuf[h.offset + off] != expected_tag) {
              marker_intact.store(false);
              break;
            }
          }
        }
      }
    });

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const PromptMessage msg = make_user_msg("ordered-scratch-stream");
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ASSERT_TRUE(req) << req.error().detail;
    EXPECT_EQ(req->wait().assistant_text, "A");
    EXPECT_TRUE(saw_projection.load());
    EXPECT_TRUE(marker_intact.load())
        << "producer final row marker must survive projection writes untouched";
  }

  // Part B: Shared projection vs distinct projection ranges under overlap.
  auto run_overlap_case = [&](bool distinct_projection_ranges) {
    SCOPED_TRACE(distinct_projection_ranges ? "distinct_proj" : "shared_proj");
    TestOnlyExecution::Options opt;
    opt.scratch_schedule_builder =
        [proj, distinct_projection_ranges](
            const ResolvedModel&, const runtime::ShapeEnvelope&,
            ExecutionTarget) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec sc;
      sc.allow_prefill_decode_overlap = true;
      sc.output_slots = 2;
      sc.buffers = {
          ScratchBufferSpec{.id = 1,
                            .name = "prefill_ws",
                            .phase = ExecutionPhase::kPrefill,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1},
          ScratchBufferSpec{.id = 2,
                            .name = "decode_ws",
                            .phase = ExecutionPhase::kDecode,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1},
          ScratchBufferSpec{.id = 3,
                            .name = "proj_0",
                            .phase = ExecutionPhase::kProjectAndSample,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = proj,
                            .last_step = proj,
                            .slot_index = 0},
          ScratchBufferSpec{.id = 4,
                            .name = "handoff_0",
                            .phase = ExecutionPhase::kHandoff,
                            .size_bytes = 256,
                            .alignment = 256,
                            .first_step = proj - 1,
                            .last_step = proj,
                            .role = ScratchBufferRole::kOutputHandoff,
                            .slot_index = 0},
          ScratchBufferSpec{.id = 5,
                            .name = "handoff_1",
                            .phase = ExecutionPhase::kHandoff,
                            .size_bytes = 256,
                            .alignment = 256,
                            .first_step = proj - 1,
                            .last_step = proj,
                            .role = ScratchBufferRole::kOutputHandoff,
                            .slot_index = 1},
      };
      if (distinct_projection_ranges) {
        sc.buffers.push_back(
            ScratchBufferSpec{.id = 6,
                              .name = "proj_1",
                              .phase = ExecutionPhase::kProjectAndSample,
                              .size_bytes = 8 * kKiB,
                              .alignment = 256,
                              .first_step = proj,
                              .last_step = proj,
                              .slot_index = 1});
      }
      return sc;
    };

    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 3;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }
    const LoadPlan& plan = *assessed.plan;

    std::mutex arena_mu;
    std::map<std::uint32_t, std::vector<std::byte>> arenas;
    for (const auto& a : plan.scratch_layout().arenas) {
      arenas.emplace(a.arena_id,
                     std::vector<std::byte>(a.size_bytes, std::byte{0}));
    }
    std::map<std::uint64_t, BatchScratchLease> handoff_by_turn;
    std::atomic<bool> all_markers_intact{true};

    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 4},
            .default_tokens = {71, 258}});
    ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

    exec->set_completion_hook([&](const ObservedSubmission& obs) {
      const std::scoped_lock lock(arena_mu);
      if (obs.phase == ExecutionPhase::kPrefill) {
        for (const auto& r : obs.rows) {
          if (r.is_final_chunk && r.handoff_lease.has_value()) {
            const auto& h = *r.handoff_lease;
            handoff_by_turn[r.turn_id] = h;
            auto& buf = arenas.at(h.arena_id);
            const auto tag =
                static_cast<std::byte>((r.turn_id & 0x7FU) | 0x80U);
            std::fill_n(buf.data() + h.offset, h.size_bytes, tag);
          }
        }
      } else if (obs.phase == ExecutionPhase::kProjectAndSample) {
        for (const auto& r : obs.rows) {
          if (!r.handoff_lease.has_value()) {
            all_markers_intact.store(false);
            continue;
          }
          const auto& h = *r.handoff_lease;
          const auto it = handoff_by_turn.find(r.turn_id);
          if (it == handoff_by_turn.end() || !(it->second == h)) {
            all_markers_intact.store(false);
          }
          for (const auto& s : obs.scratch_leases) {
            if (s.phase == ExecutionPhase::kProjectAndSample &&
                !scratch_disjoint(h, s)) {
              all_markers_intact.store(false);
            }
          }
          auto& buf = arenas.at(h.arena_id);
          const auto expected =
              static_cast<std::byte>((r.turn_id & 0x7FU) | 0x80U);
          for (std::uint64_t off = 0; off < h.size_bytes; ++off) {
            if (buf[h.offset + off] != expected) {
              all_markers_intact.store(false);
              break;
            }
          }
        }
      }
    });

    if (distinct_projection_ranges) {
      exec->set_hold_predicate([](const ObservedSubmission& s) {
        return s.phase == ExecutionPhase::kProjectAndSample;
      });
    } else {
      exec->set_hold_predicate([](const ObservedSubmission& s) {
        return s.phase == ExecutionPhase::kDecode;
      });
    }

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const std::string t1 = "req-one-unique-input";
    const std::string t2 = "req-two-unique-input";
    const std::string t3 = "req-three-unique-input";
    const auto ids1 = f.encode_single_user(t1);
    const auto ids2 = f.encode_single_user(t2);
    const auto ids3 = f.encode_single_user(t3);
    const PromptMessage m1 = make_user_msg(t1);
    const PromptMessage m2 = make_user_msg(t2);
    const PromptMessage m3 = make_user_msg(t3);

    auto r1 = (*engine)->generate(std::span(&m1, 1), {}, gopts);
    ASSERT_TRUE(r1) << r1.error().detail;
    ScriptedBatchExecutor::ReleaseGuard guard_r1(*exec);
    ASSERT_TRUE(exec->wait_for_held_count(1));

    auto r2 = (*engine)->generate(std::span(&m2, 1), {}, gopts);
    ASSERT_TRUE(r2) << r2.error().detail;
    ScriptedBatchExecutor::ReleaseGuard guard_r2(*exec);

    ASSERT_TRUE(
        exec->wait_for_observed([&](const std::vector<ObservedSubmission>& o) {
          const auto by_t = collect_prefill_tokens_from(o);
          return find_turn_by_tokens(by_t, ids1).has_value() &&
                 find_turn_by_tokens(by_t, ids2).has_value();
        }));

    if (distinct_projection_ranges) {
      ASSERT_TRUE(exec->wait_for_held_count(2));
      exec->release_all_holds();
      EXPECT_EQ(r1->wait().assistant_text, "G");
      EXPECT_EQ(r2->wait().assistant_text, "G");

      const auto obs = exec->observed_submissions();
      const auto by_t = collect_prefill_tokens_from(obs);
      const auto tid1 = find_turn_by_tokens(by_t, ids1);
      const auto tid2 = find_turn_by_tokens(by_t, ids2);
      if (!tid1.has_value() || !tid2.has_value()) {
        GTEST_FAIL() << "missing observed prefill turns";
      }
      const ObservedSubmission* proj1 = nullptr;
      const ObservedSubmission* proj2 = nullptr;
      for (const auto& s : obs) {
        if (s.phase != ExecutionPhase::kProjectAndSample) {
          continue;
        }
        for (const auto& r : s.rows) {
          if (r.turn_id == *tid1) proj1 = &s;
          if (r.turn_id == *tid2) proj2 = &s;
        }
      }
      ASSERT_NE(proj1, nullptr);
      ASSERT_NE(proj2, nullptr);
      // Verify live overlap between the two turns' projections and physical
      // disjointness of their projection write leases (independent of vector
      // ordering or counts).
      const bool overlapped =
          std::find(proj1->concurrent_submission_ids.begin(),
                    proj1->concurrent_submission_ids.end(),
                    proj2->submission_id) !=
              proj1->concurrent_submission_ids.end() ||
          std::find(proj2->concurrent_submission_ids.begin(),
                    proj2->concurrent_submission_ids.end(),
                    proj1->submission_id) !=
              proj2->concurrent_submission_ids.end();
      EXPECT_TRUE(overlapped);
      for (const auto& a : proj1->scratch_leases) {
        if (a.phase != ExecutionPhase::kProjectAndSample) continue;
        for (const auto& b : proj2->scratch_leases) {
          if (b.phase != ExecutionPhase::kProjectAndSample) continue;
          EXPECT_TRUE(scratch_disjoint(a, b));
        }
      }
    } else {
      // Request 3 must advance prefill independently while Request 1 holds the
      // shared projection workspace and Request 2 retains its handoff row!
      auto r3 = (*engine)->generate(std::span(&m3, 1), {}, gopts);
      ASSERT_TRUE(r3) << r3.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_r3(*exec);
      ASSERT_TRUE(exec->wait_for_observed(
          [&](const std::vector<ObservedSubmission>& o) {
            const auto by_t = collect_prefill_tokens_from(o);
            return find_turn_by_tokens(by_t, ids3).has_value();
          }));

      exec->release_all_holds();
      EXPECT_EQ(r1->wait().assistant_text, "G");
      EXPECT_EQ(r2->wait().assistant_text, "G");
      EXPECT_EQ(r3->wait().assistant_text, "G");

      const auto obs = exec->observed_submissions();
      const auto by_t = collect_prefill_tokens_from(obs);
      const auto tid1 = find_turn_by_tokens(by_t, ids1);
      const auto tid2 = find_turn_by_tokens(by_t, ids2);
      const auto tid3 = find_turn_by_tokens(by_t, ids3);
      if (!tid1.has_value() || !tid2.has_value() || !tid3.has_value()) {
        GTEST_FAIL() << "missing observed turns in shared-projection workload";
      }

      // Trace each turn's final-prefill handoff lease through its projection
      // submission and verify exclusive projection access + disjoint live
      // handoffs for turns 2 and 3.
      std::map<std::uint64_t, BatchScratchLease> prefill_handoff;
      std::map<std::uint64_t, BatchScratchLease> proj_handoff;
      std::map<std::uint64_t, const ObservedSubmission*> by_id;
      for (const auto& s : obs) {
        by_id[s.submission_id] = &s;
        for (const auto& r : s.rows) {
          if (r.phase == BatchRowPhase::kPrefillChunk && r.is_final_chunk &&
              r.handoff_lease.has_value()) {
            prefill_handoff[r.turn_id] = *r.handoff_lease;
          }
          if (r.phase == BatchRowPhase::kProjectAndSample &&
              r.handoff_lease.has_value()) {
            proj_handoff[r.turn_id] = *r.handoff_lease;
          }
        }
      }
      for (const std::uint64_t tid : {*tid1, *tid2, *tid3}) {
        ASSERT_TRUE(prefill_handoff.contains(tid));
        ASSERT_TRUE(proj_handoff.contains(tid));
        EXPECT_EQ(prefill_handoff.at(tid).buffer_id,
                  proj_handoff.at(tid).buffer_id);
        EXPECT_EQ(prefill_handoff.at(tid).offset, proj_handoff.at(tid).offset);
        EXPECT_EQ(prefill_handoff.at(tid).size_bytes,
                  proj_handoff.at(tid).size_bytes);
      }
      // Turns 2 and 3 held concurrent live handoffs while Turn 1 held decode ->
      // their handoff destinations must be physically disjoint!
      EXPECT_TRUE(scratch_disjoint(prefill_handoff.at(*tid2),
                                   prefill_handoff.at(*tid3)));
      // Shared projection workspace must never run concurrently with Turn 1's
      // decode (or another projection).
      for (const auto& s : obs) {
        if (s.phase != ExecutionPhase::kProjectAndSample) continue;
        for (const std::uint64_t oid : s.concurrent_submission_ids) {
          const auto* other = by_id.at(oid);
          EXPECT_NE(other->phase, ExecutionPhase::kProjectAndSample);
          EXPECT_NE(other->phase, ExecutionPhase::kDecode);
        }
      }
    }
    EXPECT_TRUE(all_markers_intact.load())
        << "pending final hidden rows must survive untouched through "
           "projection";
  };

  run_overlap_case(/*distinct_projection_ranges=*/false);
  run_overlap_case(/*distinct_projection_ranges=*/true);

  // Part 2 (Fix 3): Default Metal (body scratch only) and Indirect ANE transfer
  // (output + state transfer + staging), carried through configuration,
  // persisted reopen, assessment, held projection reads, reuse, refusal
  // rollback, and busy-range independence.
  {
    // 2a. Default Metal: backend declares only body scratch, yet persisted &
    // reopened plan backs a disjoint final-row handoff destination bound across
    // prefill -> projection, reused across turns, while exact-hit with retained
    // logits still skips prefill without requiring a handoff lease.
    ExecutionRegistry reg;
    TestOnlyExecution::Options dm_opt;
    dm_opt.retained_logits = runtime::RetainedLogitsRequirement{
        .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
    reg.add(std::make_shared<TestOnlyExecution>(dm_opt));
    WorkloadSettings ws;
    ws.worker_limit = 2;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;

    auto configured =
        runtime::configure_model(f.store, f.model, f.device, reg, ws,
                                 std::stop_token{}, f.tokenizer->resources());
    ASSERT_TRUE(configured) << configured.error().detail;
    ModelStore reopened_store = testing::open_store(f.store_dir.path());
    auto loaded_plan = runtime::load_active_configuration(
        reopened_store, f.model, f.device, reg, /*allow_local_rebuild=*/false,
        std::stop_token{}, f.tokenizer->resources());
    ASSERT_TRUE(loaded_plan) << loaded_plan.error().detail;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed =
        runtime::assess(*loaded_plan, f.model, f.device, reg, ledger);
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "missing default-Metal LoadPlan";
    }

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    ScriptedBatchExecutor::ReleaseGuard guard_dm(*exec);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = assessed.plan.value();
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const std::string dm1 = "default-metal-turn-one";
    const std::string dm2 = "default-metal-turn-two";
    const auto ids_dm1 = f.encode_single_user(dm1);
    const auto ids_dm2 = f.encode_single_user(dm2);
    const PromptMessage pm1 = make_user_msg(dm1);
    const PromptMessage pm2 = make_user_msg(dm2);

    // Hold Turn 1's projection to verify handoff stays live through the last
    // sampling read, then release and verify Turn 2 reuses it cleanly.
    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kProjectAndSample;
    });
    auto req1 = (*engine)->generate(std::span(&pm1, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_req1(*exec);
    ASSERT_TRUE(req1) << req1.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));
    exec->release_all_holds();
    EXPECT_EQ(req1->wait().assistant_text, "A");

    exec->set_hold_predicate(nullptr);
    auto req2 = (*engine)->generate(std::span(&pm2, 1), {}, gopts);
    ASSERT_TRUE(req2) << req2.error().detail;
    EXPECT_EQ(req2->wait().assistant_text, "A");

    // Exact-hit with retained logits still skips prefill cleanly without
    // requiring a handoff lease.
    const std::string exact_txt = "default-metal-exact-logits";
    const auto exact_ids = f.encode_single_user(exact_txt);
    std::vector<StateOwnerCheckpoint> exact_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        exact_owners.push_back(make_owner_checkpoint(st, exact_ids.size()));
      }
    }
    const auto exact_blocks = make_source_blocks(exact_ids.size());
    ASSERT_TRUE(pool->publish_shared_prefix(
        "dm-exact", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = exact_ids,
                            .processed_tokens = exact_ids.size(),
                            .has_next_token_logits = true,
                            .retained_logits_slot = 0U,
                            .state_owners = exact_owners,
                            .storage_generation = 1,
                            .retained_block_ids = exact_blocks}));
    const PromptMessage pm_exact = make_user_msg(exact_txt);
    const std::size_t mark_exact = exec->observed_submissions().size();
    auto req_exact =
        (*engine)->generate(std::span(&pm_exact, 1), {}, gopts, "dm-exact");
    ASSERT_TRUE(req_exact) << req_exact.error().detail;
    EXPECT_EQ(req_exact->wait().assistant_text, "A");

    const auto obs = exec->observed_submissions();
    const auto by_t = collect_prefill_tokens_from(obs);
    const auto tid_dm1 = find_turn_by_tokens(by_t, ids_dm1);
    const auto tid_dm2 = find_turn_by_tokens(by_t, ids_dm2);
    if (!tid_dm1.has_value() || !tid_dm2.has_value()) {
      GTEST_FAIL() << "missing default-Metal prefill turns";
    }
    for (const std::uint64_t tid : {*tid_dm1, *tid_dm2}) {
      std::optional<BatchScratchLease> pf_h;
      std::optional<BatchScratchLease> pr_h;
      for (const auto& s : obs) {
        for (const auto& r : s.rows) {
          if (r.turn_id != tid) continue;
          if (r.phase == BatchRowPhase::kPrefillChunk && r.is_final_chunk) {
            ASSERT_TRUE(r.handoff_lease.has_value());
            pf_h = *r.handoff_lease;
            // Disjoint from body prefill scratch!
            for (const auto& sl : s.scratch_leases) {
              if (sl.phase == ExecutionPhase::kPrefill) {
                EXPECT_TRUE(scratch_disjoint(*pf_h, sl));
              }
            }
          }
          if (r.phase == BatchRowPhase::kProjectAndSample) {
            ASSERT_TRUE(r.handoff_lease.has_value());
            pr_h = *r.handoff_lease;
          }
        }
      }
      ASSERT_TRUE(pf_h.has_value() && pr_h.has_value());
      EXPECT_EQ(pf_h->buffer_id, pr_h->buffer_id);
      EXPECT_EQ(pf_h->offset, pr_h->offset);
      EXPECT_EQ(pf_h->size_bytes, pr_h->size_bytes);
    }
    bool saw_exact_proj_no_handoff = false;
    for (std::size_t i = mark_exact; i < obs.size(); ++i) {
      if (obs[i].phase == ExecutionPhase::kProjectAndSample &&
          !obs[i].rows.empty()) {
        EXPECT_TRUE(obs[i].rows[0].uses_retained_logits);
        EXPECT_FALSE(obs[i].rows[0].handoff_lease.has_value());
        saw_exact_proj_no_handoff = true;
      }
    }
    EXPECT_TRUE(saw_exact_proj_no_handoff);
  }

  {
    // 2b. Indirect ANE transfer (output + state transfer + staging): verify
    // all three roles are acquired together before starting ANE prefill,
    // retained through projection, reused after release/refusal/cancel, and a
    // busy ANE transfer range leaves independent Metal work runnable!
    TestOnlyExecution::Options ane_opt;
    ane_opt.ane_capability =
        make_ane_fresh_capability(/*supports_overlap=*/true);
    ane_opt.retained_logits = runtime::RetainedLogitsRequirement{
        .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
    ane_opt.scratch_schedule_builder =
        [](const models::ResolvedModel&, const runtime::ShapeEnvelope&,
           ExecutionTarget target) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec sc;
      if (target == ExecutionTarget::kAne) {
        sc.buffers.push_back(
            ScratchBufferSpec{.id = 1,
                              .name = "final_output",
                              .phase = ExecutionPhase::kHandoff,
                              .target = ExecutionTarget::kMetal,
                              .size_bytes = 1024,
                              .alignment = 256,
                              .cpu_visible = true,
                              .metal_resident = true,
                              .role = ScratchBufferRole::kOutputHandoff});
        sc.buffers.push_back(
            ScratchBufferSpec{.id = 2,
                              .name = "state_transfer",
                              .phase = ExecutionPhase::kHandoff,
                              .target = ExecutionTarget::kMetal,
                              .size_bytes = 8192,
                              .alignment = 256,
                              .cpu_visible = true,
                              .metal_resident = true,
                              .role = ScratchBufferRole::kStateTransfer});
      }
      return sc;
    };
    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(ane_opt));
    WorkloadSettings ws;
    ws.worker_limit = 3;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ws.ane_prefill = AnePrefillPolicy::kEnabled;

    const testing::TempDir ane_dir;
    ModelStore ane_store = testing::open_store(ane_dir.path());
    testing::Qwen3Shape shape;
    shape.context = 256;
    shape.vocabulary = 262;
    shape.include_tokenizer = false;
    auto files = testing::qwen3_safetensors(shape);
    files.push_back(testing::InMemoryFile{
        "tokenizer.json",
        testing::to_bytes(testing::minimal_qwen3_tokenizer_json())});
    files.push_back(testing::InMemoryFile{
        "tokenizer_config.json",
        testing::to_bytes(testing::minimal_qwen3_tokenizer_config_json())});
    const models::ArtifactId art_id =
        testing::publish_files(ane_store, files).manifest().id;
    auto ane_indexed =
        models::describe(ane_store, art_id, models::ParseLimits{});
    ASSERT_TRUE(ane_indexed && ane_indexed->inspection);
    auto ane_resolved = models::AdapterRegistry::default_adapters().resolve(
        *ane_indexed->inspection);
    ASSERT_TRUE(ane_resolved) << ane_resolved.error().detail;
    ane_resolved->tokenizer.eos_tokens = {258, 256};
    auto ane_tok = PreparedTokenizer::load(ane_store, *ane_resolved);
    ASSERT_TRUE(ane_tok) << ane_tok.error().detail;

    auto configured =
        runtime::configure_model(ane_store, *ane_resolved, f.device, reg, ws,
                                 std::stop_token{}, (*ane_tok)->resources());
    ASSERT_TRUE(configured) << configured.error().detail;
    ModelStore reopened = testing::open_store(ane_dir.path());
    auto loaded_plan = runtime::load_active_configuration(
        reopened, *ane_resolved, f.device, reg, /*allow_local_rebuild=*/false,
        std::stop_token{}, (*ane_tok)->resources());
    ASSERT_TRUE(loaded_plan) << loaded_plan.error().detail;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed =
        runtime::assess(*loaded_plan, *ane_resolved, f.device, reg, ledger);
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "missing indirect-ANE LoadPlan";
    }
    ASSERT_EQ(assessed.plan->prefill_preview().selected_fresh_target,
              ExecutionTarget::kAne);

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 2},
            .default_tokens = {65, 258}});
    ScriptedBatchExecutor::ReleaseGuard guard_ane(*exec);
    EngineConfig cfg;
    cfg.model = *ane_resolved;
    cfg.tokenizer = *ane_tok;
    cfg.load_plan = assessed.plan.value();
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    // Publish an exact-hit cached prompt with logits so an independent Metal
    // turn can run while ANE transfer slots are held!
    const std::string ind_txt = "independent-metal-turn-during-ane-hold";
    const auto ind_ids = f.encode_single_user(ind_txt);
    std::vector<StateOwnerCheckpoint> ind_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        ind_owners.push_back(make_owner_checkpoint(st, ind_ids.size()));
      }
    }
    const auto ind_blocks = make_source_blocks(ind_ids.size());
    ASSERT_TRUE(pool->publish_shared_prefix(
        "ane-indep-metal", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = ind_ids,
                            .processed_tokens = ind_ids.size(),
                            .has_next_token_logits = true,
                            .retained_logits_slot = 0U,
                            .state_owners = ind_owners,
                            .storage_generation = 1,
                            .retained_block_ids = ind_blocks}));

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const PromptMessage pm_ane1 = make_user_msg("ane-transfer-turn-one");
    const PromptMessage pm_ane2 = make_user_msg("ane-transfer-turn-two");
    const PromptMessage pm_ind = make_user_msg(ind_txt);

    // Hold Turn 1's projection so all 3 transfer roles stay busy; verify an
    // independent Metal turn still runs concurrently while Turn 2 waits for
    // Turn 1 to release the transfer roles, then Turn 2 acquires and completes!
    std::atomic<bool> held_first_proj{false};
    ScriptedBatchExecutor::CallbackGuard ane_cb_guard(*exec);
    exec->set_hold_predicate([&](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kProjectAndSample && !s.rows.empty() &&
             !s.rows[0].uses_retained_logits && !held_first_proj.exchange(true);
    });
    auto r_ane1 = (*engine)->generate(std::span(&pm_ane1, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_ane1(*exec);
    ASSERT_TRUE(r_ane1) << r_ane1.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));

    // Independent Metal turn completes while ANE transfer roles are held!
    auto r_ind = (*engine)->generate(std::span(&pm_ind, 1), {}, gopts,
                                     "ane-indep-metal");
    ScriptedBatchExecutor::ReleaseGuard guard_ind(*exec);
    ASSERT_TRUE(r_ind) << r_ind.error().detail;
    EXPECT_EQ(r_ind->wait().assistant_text, "A");

    // Submit Turn 2 while Turn 1 holds the single transfer slots; release Turn
    // 1 and verify Turn 2 reuses all 3 transfer roles cleanly!
    auto r_ane2 = (*engine)->generate(std::span(&pm_ane2, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_ane2(*exec);
    ASSERT_TRUE(r_ane2) << r_ane2.error().detail;
    exec->release_all_holds();
    EXPECT_EQ(r_ane1->wait().assistant_text, "A");
    EXPECT_EQ(r_ane2->wait().assistant_text, "A");

    // Also verify refusal rollback & held cancellation release all 3 transfer
    // roles cleanly for subsequent reuse.
    exec->set_hold_predicate(nullptr);
    {
      std::atomic<bool> refuse_once{true};
      ScriptedBatchExecutor::CallbackGuard refuse_cb_guard(*exec);
      exec->set_refusal_predicate(
          [&](const ObservedSubmission& s) -> std::optional<Error> {
            if (s.target == ExecutionTarget::kAne &&
                refuse_once.exchange(false)) {
              return Error{.stage = Stage::kInference,
                           .code = ErrorCode::kResourceExhausted,
                           .retryability = Retryability::kTransient,
                           .artifact = {},
                           .file = {},
                           .detail = "refuse ANE transfer"};
            }
            return std::nullopt;
          });
      auto r_ref = (*engine)->generate(std::span(&pm_ane1, 1), {}, gopts);
      ASSERT_TRUE(r_ref);
      EXPECT_EQ(r_ref->wait().finish_reason, FinishReason::kError);
    }

    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.target == ExecutionTarget::kAne &&
             s.phase == ExecutionPhase::kPrefill;
    });
    auto r_can = (*engine)->generate(std::span(&pm_ane1, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_can(*exec);
    ASSERT_TRUE(r_can);
    ASSERT_TRUE(exec->wait_for_held_count(1));
    r_can->cancel();
    exec->release_all_holds();
    EXPECT_EQ(r_can->wait().finish_reason, FinishReason::kCancelled);

    exec->set_hold_predicate(nullptr);
    auto r_after = (*engine)->generate(std::span(&pm_ane2, 1), {}, gopts);
    ASSERT_TRUE(r_after);
    EXPECT_EQ(r_after->wait().assistant_text, "A");

    // Verify every ANE final prefill and non-cached projection bound all 3
    // transfer roles (kOutputHandoff, kStateTransfer, kStaging) disjointly!
    bool saw_ane_full_final = false;
    bool saw_proj_full_handoff = false;
    for (const auto& s : exec->observed_submissions()) {
      if (s.rows.empty()) continue;
      const auto& r = s.rows[0];
      const bool is_ane_final =
          (s.target == ExecutionTarget::kAne &&
           r.phase == BatchRowPhase::kPrefillChunk && r.is_final_chunk);
      const bool is_ane_proj = (s.phase == ExecutionPhase::kProjectAndSample &&
                                !r.uses_retained_logits);
      if (is_ane_final || is_ane_proj) {
        ASSERT_TRUE(r.handoff_lease.has_value());
        bool has_out = false;
        bool has_transfer = false;
        bool has_staging = false;
        for (const auto& sl : s.scratch_leases) {
          if (sl.role == ScratchBufferRole::kOutputHandoff) has_out = true;
          if (sl.role == ScratchBufferRole::kStateTransfer) has_transfer = true;
          if (sl.role == ScratchBufferRole::kStaging) has_staging = true;
        }
        EXPECT_TRUE(has_out);
        EXPECT_TRUE(has_transfer);
        EXPECT_TRUE(has_staging);
        for (std::size_t a = 0; a < s.scratch_leases.size(); ++a) {
          for (std::size_t b = a + 1; b < s.scratch_leases.size(); ++b) {
            EXPECT_TRUE(
                scratch_disjoint(s.scratch_leases[a], s.scratch_leases[b]));
          }
        }
        if (is_ane_final) saw_ane_full_final = true;
        if (is_ane_proj) saw_proj_full_handoff = true;
      }
    }
    EXPECT_TRUE(saw_ane_full_final);
    EXPECT_TRUE(saw_proj_full_handoff);
  }
}

// ---------------------------------------------------------------------------
// 8. Fix 3: Enforce the prepared overlap decision in BOTH dispatch directions
// (exclusive ANE serializes Metal decode <-> ANE prefill; overlap-enabled ANE
// permits concurrent Metal decode <-> ANE prefill).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     OverlapPolicyEnforcedInBothDirectionsForExclusiveAndOverlapAnePlans) {
  SchedulerTestFixture f(256);

  auto run_overlap_policy_case = [&](bool allow_overlap) {
    SCOPED_TRACE(allow_overlap ? "ane_overlap_enabled"
                               : "ane_overlap_exclusive");
    TestOnlyExecution::Options opt;
    opt.ane_capability = make_ane_fresh_capability(allow_overlap);
    opt.retained_logits = runtime::RetainedLogitsRequirement{
        .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};

    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 2;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 8;
    ws.ane_prefill = AnePrefillPolicy::kEnabled;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }
    const LoadPlan& plan = *assessed.plan;
    ASSERT_EQ(plan.prefill_preview().selected_fresh_target,
              ExecutionTarget::kAne);
    ASSERT_EQ(plan.scratch_layout().prefill_decode_overlap, allow_overlap);

    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 2},
            .default_tokens = {65, 258}});
    ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const PromptMessage msg = make_user_msg("overlap-prompt");

    // Direction 1: Hold Metal kDecode (Turn A), submit ANE kPrefill (Turn B).
    {
      exec->set_hold_predicate([](const ObservedSubmission& s) {
        return s.phase == ExecutionPhase::kDecode;
      });
      auto a = (*engine)->generate(std::span(&msg, 1), {}, gopts);
      ASSERT_TRUE(a) << a.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_a(*exec);
      ASSERT_TRUE(exec->wait_for_held_count(1));

      const std::size_t mark = exec->observed_submissions().size();
      auto b = (*engine)->generate(std::span(&msg, 1), {}, gopts);
      ASSERT_TRUE(b) << b.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_b(*exec);

      if (allow_overlap) {
        ASSERT_TRUE(exec->wait_for_observed(
            [mark](const std::vector<ObservedSubmission>& obs) {
              for (std::size_t i = mark; i < obs.size(); ++i) {
                if (obs[i].target == ExecutionTarget::kAne &&
                    obs[i].phase == ExecutionPhase::kPrefill) {
                  return true;
                }
              }
              return false;
            }));
      } else {
        // Wait until Turn B is admitted and competing while Turn A holds Metal
        // decode (no negative timing window!).
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while ((*engine)->active_workers() < 2U &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_EQ((*engine)->active_workers(), 2U);
      }
      exec->release_all_holds();
      EXPECT_EQ(a->wait().assistant_text, "A");
      EXPECT_EQ(b->wait().assistant_text, "A");
    }

    // Direction 2 (reversed): Hold ANE kPrefill (Turn B), submit cached Turn A
    // whose exact prefix hit with retained logits is immediately ready for
    // Metal kProjectAndSample!
    {
      const auto cached_ids = f.encode_single_user("cached-metal-consumer");
      std::vector<StateOwnerCheckpoint> owners;
      for (const auto& st : f.model.state) {
        if (!st.alias_of_state.has_value()) {
          owners.push_back(make_owner_checkpoint(st, cached_ids.size()));
        }
      }
      const auto cached_blocks = make_source_blocks(cached_ids.size());
      ASSERT_TRUE(pool->publish_shared_prefix(
          "reverse-overlap-scope", (*engine)->execution_identity(),
          SequenceCacheUpdate{.cached_tokens = cached_ids,
                              .processed_tokens = cached_ids.size(),
                              .has_next_token_logits = true,
                              .retained_logits_slot = 0U,
                              .state_owners = owners,
                              .storage_generation = 11,
                              .retained_block_ids = cached_blocks}));

      exec->set_hold_predicate([](const ObservedSubmission& s) {
        return s.target == ExecutionTarget::kAne &&
               s.phase == ExecutionPhase::kPrefill;
      });
      auto b = (*engine)->generate(std::span(&msg, 1), {}, gopts);
      ASSERT_TRUE(b) << b.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_b(*exec);
      ASSERT_TRUE(exec->wait_for_held_count(1));

      const std::size_t mark = exec->observed_submissions().size();
      const PromptMessage cached_msg = make_user_msg("cached-metal-consumer");
      auto a = (*engine)->generate(std::span(&cached_msg, 1), {}, gopts,
                                   "reverse-overlap-scope");
      ASSERT_TRUE(a) << a.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_a(*exec);

      if (allow_overlap) {
        ASSERT_TRUE(exec->wait_for_observed(
            [mark](const std::vector<ObservedSubmission>& obs) {
              for (std::size_t i = mark; i < obs.size(); ++i) {
                if (obs[i].target == ExecutionTarget::kMetal) {
                  return true;
                }
              }
              return false;
            }));
      } else {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while ((*engine)->active_workers() < 2U &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_EQ((*engine)->active_workers(), 2U);
      }
      exec->release_all_holds();
      EXPECT_EQ(b->wait().assistant_text, "A");
      EXPECT_EQ(a->wait().assistant_text, "A");
    }

    // Verify accepted submissions' recorded live intervals match policy in both
    // directions (positive overlap when allowed; zero overlap when exclusive).
    const auto all_obs = exec->observed_submissions();
    std::map<std::uint64_t, ObservedSubmission> by_id;
    bool saw_ane_sub = false;
    bool saw_metal_sub = false;
    bool saw_ane_during_metal = false;
    bool saw_metal_during_ane = false;
    for (const auto& s : all_obs) {
      by_id[s.submission_id] = s;
      if (s.target == ExecutionTarget::kAne) saw_ane_sub = true;
      if (s.target == ExecutionTarget::kMetal) saw_metal_sub = true;
    }
    EXPECT_TRUE(saw_ane_sub);
    EXPECT_TRUE(saw_metal_sub);
    for (const auto& s : all_obs) {
      for (const std::uint64_t other_id : s.concurrent_submission_ids) {
        const auto& other = by_id.at(other_id);
        if (s.target == ExecutionTarget::kAne &&
            other.target == ExecutionTarget::kMetal) {
          saw_ane_during_metal = true;
        }
        if (s.target == ExecutionTarget::kMetal &&
            other.target == ExecutionTarget::kAne) {
          saw_metal_during_ane = true;
        }
      }
    }
    EXPECT_EQ(saw_ane_during_metal, allow_overlap);
    EXPECT_EQ(saw_metal_during_ane, allow_overlap);
  };

  run_overlap_policy_case(/*allow_overlap=*/false);
  run_overlap_policy_case(/*allow_overlap=*/true);
}

// ---------------------------------------------------------------------------
// 9. Slow reader backpressure, positively-identified shared batch cancellation,
// and immediate single-slot reuse (including queued cancellation).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     SlowReaderBackpressureSharedBatchCancellationAndSingleSlotReuse) {
  SchedulerTestFixture f(256);

  // Part A: Slow reader + cancellation of an exact identified turn in a shared
  // decode batch.
  {
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 1},
            .default_tokens = {65, 66, 67, 68, 69, 70, 258}});
    ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 3;
    cfg.max_context_tokens = 256;
    cfg.max_batch_tokens = 64;
    cfg.max_output_queue_bytes = 64 * kKiB;
    cfg.max_in_flight_requests = 6;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    SessionOptions slow_opts;
    slow_opts.max_output_queue_bytes = 2;
    auto sess_slow = (*engine)->open_session(slow_opts).value();
    auto sess_cancel = (*engine)->open_session({}).value();
    auto sess_live = (*engine)->open_session({}).value();
    auto sess_peer = (*engine)->open_session({}).value();

    GenerationOptions gopts;
    gopts.max_output_tokens = 8;

    auto req_slow = sess_slow->submit(make_user_msg("slow"), gopts);
    auto req_live = sess_live->submit(make_user_msg("live"), gopts);
    ASSERT_TRUE(req_slow && req_live);

    const std::string live_streamed = drain_stream(*req_live);
    const auto& live_res = req_live->wait();
    EXPECT_EQ(live_res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(live_res.turn_committed);
    EXPECT_EQ(live_streamed, "ABCDEF");
    EXPECT_EQ(sess_live->message_count(), 2U);

    const std::string slow_streamed = drain_stream(*req_slow);
    const auto& slow_res = req_slow->wait();
    EXPECT_EQ(slow_res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(slow_res.turn_committed);
    EXPECT_EQ(slow_streamed, "ABCDEF");

    // Workload 2: fresh shared-batch cancellation, strictly recording from
    // `sub_mark` and identifying each turn by its unique encoded input span!
    const std::size_t sub_mark = exec->observed_submissions().size();
    const std::string cancel_text = "unique-cancel-target-prompt";
    const std::string peer_text = "unique-peer-neighbour-prompt";
    const auto cancel_ids = f.encode_single_user(cancel_text);
    const auto peer_ids = f.encode_single_user(peer_text);

    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kPrefill;
    });
    auto r_cancel = sess_cancel->submit(make_user_msg(cancel_text), gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_cancel(*exec);
    ASSERT_TRUE(r_cancel) << r_cancel.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));

    auto r_peer = sess_peer->submit(make_user_msg(peer_text), gopts);
    auto r_keep = sess_live->submit(make_user_msg("keep-me"), gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_shared(*exec);
    ASSERT_TRUE(r_peer && r_keep);

    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kDecode && s.rows.size() >= 2;
    });
    exec->release_oldest_held();
    ASSERT_TRUE(exec->wait_for_held_count(1));

    const auto held_obs = exec->observed_submissions();
    const auto by_turn = collect_prefill_tokens_from(held_obs, sub_mark);
    const auto tid_cancel = find_turn_by_tokens(by_turn, cancel_ids);
    const auto tid_peer = find_turn_by_tokens(by_turn, peer_ids);
    if (!tid_cancel.has_value() || !tid_peer.has_value()) {
      GTEST_FAIL() << "expected both turns to be observed in prefill";
    }
    const std::uint64_t cancel_turn_id = *tid_cancel;
    const std::uint64_t peer_turn_id = *tid_peer;

    std::set<std::uint64_t> held_batch_turns;
    for (auto it = held_obs.rbegin(); it != held_obs.rend(); ++it) {
      if (it->phase == ExecutionPhase::kDecode && it->rows.size() >= 2) {
        for (const auto& r : it->rows) {
          held_batch_turns.insert(r.turn_id);
        }
        break;
      }
    }
    ASSERT_GE(held_batch_turns.size(), 2U);

    // Positively select a turn whose exact ID is inside the held shared batch.
    ASSERT_TRUE(held_batch_turns.contains(cancel_turn_id) ||
                held_batch_turns.contains(peer_turn_id));
    const bool cancel_first = held_batch_turns.contains(cancel_turn_id);
    GenerationRequest& to_cancel = cancel_first ? *r_cancel : *r_peer;
    GenerationRequest& live_other = cancel_first ? *r_peer : *r_cancel;
    const auto& cancelled_sess = cancel_first ? sess_cancel : sess_peer;
    const auto& live_other_sess = cancel_first ? sess_peer : sess_cancel;

    to_cancel.cancel();
    exec->release_all_holds();

    EXPECT_EQ(drain_stream(live_other), "ABCDEF");
    const auto& other_res = live_other.wait();
    EXPECT_EQ(other_res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(other_res.turn_committed);
    EXPECT_EQ(live_other_sess->message_count(), 2U);

    EXPECT_EQ(drain_stream(*r_keep), "ABCDEF");
    const auto& keep_res = r_keep->wait();
    EXPECT_EQ(keep_res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(keep_res.turn_committed);
    EXPECT_EQ(sess_live->message_count(), 4U);

    const auto& cancel_res = to_cancel.wait();
    EXPECT_EQ(cancel_res.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(cancel_res.turn_committed);
    EXPECT_TRUE(cancel_res.assistant_text.empty());
    std::array<char, 16> late_buf{};
    EXPECT_FALSE(to_cancel.next_output(late_buf).has_value())
        << "cancelled row must suppress late output from the held batch";
    EXPECT_EQ(cancelled_sess->message_count(), 0U);
  }

  // Part B: Single-slot immediate reuse (normal, active cancel, queued cancel).
  {
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {79, 75, 258}});
    ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 1;
    cfg.max_context_tokens = 256;
    cfg.max_in_flight_requests = 2;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const PromptMessage msg = make_user_msg("reuse");

    // Queued cancellation: hold Turn 1, queue Turn 2, cancel Turn 2 while
    // Turn 1 is still held -> Turn 2 completes immediately without waiting on
    // Turn 1, and its request slot is immediately reusable!
    exec->set_hold_all(true);
    auto r_busy = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_busy(*exec);
    ASSERT_TRUE(r_busy) << r_busy.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));

    {
      auto r_queued = (*engine)->generate(std::span(&msg, 1), {}, gopts);
      ASSERT_TRUE(r_queued) << r_queued.error().detail;
      r_queued->cancel();
      const auto& q_res = r_queued->wait();
      EXPECT_EQ(q_res.finish_reason, FinishReason::kCancelled);
    }
    // Only the outer guard owns the hold. The queued handle has returned
    // its slot, and the busy request must still be waiting on the device.
    auto r_reused = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_reused(*exec);
    ASSERT_TRUE(r_reused) << r_reused.error().detail;
    EXPECT_TRUE(
        exec->wait_for_held_count(1, std::chrono::milliseconds::zero()));
    EXPECT_FALSE(r_busy->done());

    exec->release_all_holds();
    EXPECT_EQ(r_busy->wait().assistant_text, "OK");
    EXPECT_EQ(r_reused->wait().assistant_text, "OK");
  }
}

// ---------------------------------------------------------------------------
// 10. Fix 5: Distinct per-row error codes, retryability, and details stay
// isolated after transient backend strings expire, while a surviving neighbour
// in the same accepted batch completes and commits normally.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     PerRowErrorDetailsStayIsolatedWithSurvivingNeighbour) {
  SchedulerTestFixture f(256);
  constexpr std::uint32_t kWorkers = 3;
  const auto assessed = assess_grouped_prefills(
      f, {.worker_limit = kWorkers, .max_batch_tokens = 64});
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "expected a plan with independent prefill slots";
  }
  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = kWorkers},
          .default_tokens = {65, 66, 67, 68, 69, 70, 71, 72, 258}});
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.batch_executor = std::make_shared<GroupedPrefills>(exec);
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;
  auto sess_fail_a = (*engine)->open_session({}).value();
  auto sess_fail_b = (*engine)->open_session({}).value();
  auto sess_ok = (*engine)->open_session({}).value();

  GenerationOptions gopts;
  gopts.max_output_tokens = 9;
  const std::string text_a = "row-error-alpha-unique";
  const std::string text_b = "row-error-bravo-unique";
  auto req_a = sess_fail_a->submit(make_user_msg(text_a), gopts);
  auto req_b = sess_fail_b->submit(make_user_msg(text_b), gopts);
  ScriptedBatchExecutor::ReleaseGuard guard_ab(*exec);
  ASSERT_TRUE(req_a && req_b);
  ASSERT_TRUE(exec->wait_for_held_count(2));
  const auto by_turn =
      collect_prefill_tokens_from(exec->observed_submissions());
  const auto a = find_turn_by_tokens(by_turn, f.encode_single_user(text_a));
  const auto b = find_turn_by_tokens(by_turn, f.encode_single_user(text_b));
  if (!a.has_value() || !b.has_value()) {
    GTEST_FAIL() << "expected both prompts in the accepted prefills";
  }
  ASSERT_NE(*a, *b);
  // The third final prefill makes three compatible first projections ready
  // together. Inject only into a shared submission containing all three.
  const auto fail_a_id = *a;
  const auto fail_b_id = *b;
  exec->set_row_failure_predicate(
      [fail_a_id, fail_b_id](
          const ObservedSubmission& s,
          std::size_t row_idx) -> std::optional<RowFailureScript> {
        if (s.phase != ExecutionPhase::kProjectAndSample ||
            s.rows.size() != 3U) {
          return std::nullopt;
        }
        const std::uint64_t tid = s.rows[row_idx].turn_id;
        if (tid == fail_a_id) {
          RowFailureScript fail{};
          fail.error_code = ErrorCode::kIo;
          fail.retryability = Retryability::kTransient;
          fail.detail = "alpha distinct transient error";
          return fail;
        }
        if (tid == fail_b_id) {
          RowFailureScript fail{};
          fail.error_code = ErrorCode::kResourceExhausted;
          fail.retryability = Retryability::kPermanent;
          fail.detail = "bravo distinct permanent error";
          return fail;
        }
        return std::nullopt;
      });

  auto req_ok =
      sess_ok->submit(make_user_msg("row-survivor-charlie-unique"), gopts);
  ScriptedBatchExecutor::ReleaseGuard guard_ok(*exec);
  ASSERT_TRUE(req_ok);
  ASSERT_TRUE(exec->wait_for_observed([](const auto& history) {
    return std::ranges::any_of(history, [](const auto& s) {
      return s.phase == ExecutionPhase::kProjectAndSample &&
             s.rows.size() == 3U;
    });
  }));

  const auto& res_a = req_a->wait();
  const auto& res_b = req_b->wait();
  const auto& res_ok = req_ok->wait();

  EXPECT_EQ(res_a.finish_reason, FinishReason::kError);
  EXPECT_TRUE(res_a.has_error);
  EXPECT_EQ(res_a.error_code, ErrorCode::kIo);
  EXPECT_EQ(res_a.error_retryability, Retryability::kTransient);
  EXPECT_EQ(res_a.error_detail, "alpha distinct transient error");
  EXPECT_FALSE(res_a.turn_committed);
  EXPECT_EQ(sess_fail_a->message_count(), 0U);

  EXPECT_EQ(res_b.finish_reason, FinishReason::kError);
  EXPECT_TRUE(res_b.has_error);
  EXPECT_EQ(res_b.error_code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(res_b.error_retryability, Retryability::kPermanent);
  EXPECT_EQ(res_b.error_detail, "bravo distinct permanent error");
  EXPECT_FALSE(res_b.turn_committed);
  EXPECT_EQ(sess_fail_b->message_count(), 0U);

  EXPECT_EQ(res_ok.finish_reason, FinishReason::kEosToken);
  EXPECT_FALSE(res_ok.has_error);
  EXPECT_TRUE(res_ok.turn_committed);
  EXPECT_EQ(res_ok.assistant_text, "ABCDEFGH");
  EXPECT_EQ(sess_ok->message_count(), 2U);
}

// ---------------------------------------------------------------------------
// 11. Fix 6: Real private sequence state bindings distinct from base cache,
// held cancelled writes never reused early, retained completed handles do not
// pin sequence state, failed/unconfirmed writes stay invisible, and per-owner
// retention across Qwen3, Gemma 4, and Qwen4 MoE topologies.
// ---------------------------------------------------------------------------
TEST(
    SchedulerContractTest,
    PrivateSequenceStateBindingsRetentionAcrossCancelRetainedHandlesAndModelTopologies) {
  SchedulerTestFixture f(256);

  // Part A: Two concurrent continuations sharing a base receive disjoint
  // writable `private_state` bindings; held cancelled row blocks early reuse of
  // its backing until completion; retained completed handles outlive workers
  // while later turns reuse sequence state cleanly.
  {
    const std::int32_t proj = f.output_projection_step();
    ASSERT_GT(proj, 1);
    TestOnlyExecution::Options opt;
    opt.scratch_schedule_builder =
        [proj](const ResolvedModel&, const runtime::ShapeEnvelope&,
               ExecutionTarget) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec sc;
      sc.allow_prefill_decode_overlap = true;
      sc.output_slots = 2;
      sc.buffers = {
          ScratchBufferSpec{.id = 1,
                            .name = "prefill_ws_0",
                            .phase = ExecutionPhase::kPrefill,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1,
                            .slot_index = 0},
          ScratchBufferSpec{.id = 2,
                            .name = "prefill_ws_1",
                            .phase = ExecutionPhase::kPrefill,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1,
                            .slot_index = 1},
          ScratchBufferSpec{.id = 3,
                            .name = "decode_ws",
                            .phase = ExecutionPhase::kDecode,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = 0,
                            .last_step = proj - 1},
          ScratchBufferSpec{.id = 4,
                            .name = "proj_ws",
                            .phase = ExecutionPhase::kProjectAndSample,
                            .size_bytes = 8 * kKiB,
                            .alignment = 256,
                            .first_step = proj,
                            .last_step = proj},
          ScratchBufferSpec{.id = 5,
                            .name = "handoff_0",
                            .phase = ExecutionPhase::kHandoff,
                            .size_bytes = 256,
                            .alignment = 256,
                            .first_step = proj - 1,
                            .last_step = proj,
                            .role = ScratchBufferRole::kOutputHandoff,
                            .slot_index = 0},
          ScratchBufferSpec{.id = 6,
                            .name = "handoff_1",
                            .phase = ExecutionPhase::kHandoff,
                            .size_bytes = 256,
                            .alignment = 256,
                            .first_step = proj - 1,
                            .last_step = proj,
                            .role = ScratchBufferRole::kOutputHandoff,
                            .slot_index = 1},
      };
      return sc;
    };
    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 2;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ws.max_in_flight_requests = 6;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }
    const LoadPlan& plan = *assessed.plan;

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 2},
            .default_tokens = {79, 75, 258}});
    ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.cache_pool = pool;
    cfg.max_in_flight_requests = 6;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    const std::string base_text = "shared-base-context-for-continuations";
    const auto base_ids = f.encode_single_user(base_text);
    const std::size_t shared_len = base_ids.size() - 2;
    std::vector<StateOwnerCheckpoint> base_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        base_owners.push_back(make_owner_checkpoint(st, shared_len));
      }
    }
    const auto base_blocks = make_source_blocks(shared_len);
    ASSERT_TRUE(pool->publish_shared_prefix(
        "cow-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{
            .cached_tokens = std::span(base_ids.data(), shared_len),
            .processed_tokens = shared_len,
            .has_next_token_logits = false,
            .state_owners = base_owners,
            .storage_generation = 42,
            .backing_id = 999,
            .retained_block_ids = base_blocks}));

    // Hold kDecode so both continuations are admitted and observed
    // concurrently.
    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kDecode;
    });

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    const PromptMessage msg = make_user_msg(base_text);
    SessionOptions cow_sopts{};
    cow_sopts.shared_prefix_scope = "cow-scope";
    auto s1 = (*engine)->open_session(cow_sopts).value();
    auto s2 = (*engine)->open_session(cow_sopts).value();

    auto r1 = s1->submit(msg, gopts);
    auto r2 = s2->submit(msg, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_r12(*exec);
    ASSERT_TRUE(r1 && r2);
    ASSERT_TRUE(exec->wait_for_held_count(1));

    // Wait until both continuations have submitted prefill so we observe both
    // writable `private_state` bindings side by side.
    ASSERT_TRUE(
        exec->wait_for_observed([](const std::vector<ObservedSubmission>& obs) {
          std::set<std::uint64_t> turns;
          for (const auto& s : obs) {
            if (s.phase == ExecutionPhase::kPrefill) {
              for (const auto& r : s.rows) turns.insert(r.turn_id);
            }
          }
          return turns.size() >= 2U;
        }));

    std::map<std::uint64_t, ObservedBatchRow> prefill_by_turn;
    for (const auto& s : exec->observed_submissions()) {
      if (s.phase == ExecutionPhase::kPrefill) {
        for (const auto& r : s.rows) {
          prefill_by_turn[r.turn_id] = r;
        }
      }
    }
    ASSERT_EQ(prefill_by_turn.size(), 2U);
    auto it = prefill_by_turn.begin();
    const ObservedBatchRow& row1 = it->second;
    const ObservedBatchRow& row2 = (++it)->second;

    // Both share base (backing_id=999, gen=42) yet own strictly disjoint
    // writable backings, generations, and physical per-owner byte ranges!
    EXPECT_EQ(row1.base_cache_backing_id, 999U);
    EXPECT_EQ(row2.base_cache_backing_id, 999U);
    EXPECT_NE(row1.private_backing_id, 0U);
    EXPECT_NE(row2.private_backing_id, 0U);
    EXPECT_NE(row1.private_backing_id, row2.private_backing_id);
    EXPECT_NE(row1.private_backing_id, row1.base_cache_backing_id);
    EXPECT_NE(row2.private_backing_id, row2.base_cache_backing_id);
    EXPECT_NE(row1.private_storage_generation, 0U);
    EXPECT_NE(row2.private_storage_generation, 0U);
    EXPECT_NE(row1.private_storage_generation, row2.private_storage_generation);
    EXPECT_NE(row1.private_storage_generation, row1.base_cache_generation);
    EXPECT_NE(row2.private_storage_generation, row2.base_cache_generation);
    expect_owners_within_plan(row1.private_owners, plan.state_owner_ranges());
    expect_owners_within_plan(row2.private_owners, plan.state_owner_ranges());
    expect_owners_disjoint_by_id({row1.private_owners, row2.private_owners});

    exec->release_all_holds();
    // Retain completed handles `r1` and `r2` while later turns run!
    EXPECT_TRUE(r1->wait().turn_committed);
    EXPECT_TRUE(r2->wait().turn_committed);

    // Follow-up turn on s1 MUST resume from s1's committed private state
    // (confirming committed writes are usable on resume while r1/r2 stay held).
    {
      auto r1_t2 = s1->submit(make_user_msg("follow-up"), gopts);
      ASSERT_TRUE(r1_t2) << r1_t2.error().detail;
      const auto& res_t2 = r1_t2->wait();
      EXPECT_TRUE(res_t2.turn_committed);
      EXPECT_FALSE(res_t2.resume_plan.full_recompute);
      EXPECT_GT(res_t2.resume_plan.resume_position, shared_len);
    }

    // Hold a cancelled row in flight on s2, verify no early backing reuse while
    // held, and verify cancelled writes stay invisible on s2's next turn!
    auto s3 = (*engine)->open_session({}).value();
    {
      exec->set_hold_predicate([](const ObservedSubmission& s) {
        return s.phase == ExecutionPhase::kPrefill;
      });
      const std::size_t mark_cancel = exec->observed_submissions().size();
      auto r_cancel = s2->submit(make_user_msg("cancelled-write"), gopts);
      ASSERT_TRUE(r_cancel) << r_cancel.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_c(*exec);
      ASSERT_TRUE(exec->wait_for_held_count(1));

      const auto held_cancel_row =
          exec->observed_submissions().back().rows.front();
      const auto held_cancel_owners = held_cancel_row.private_owners;
      const std::uint64_t held_cancel_backing =
          held_cancel_row.private_backing_id;
      r_cancel->cancel();

      // Submit a concurrent turn on a 3rd session while cancelled row is STILL
      // held in flight -> its writable range MUST NOT reuse
      // `held_cancel_owners`!
      exec->set_hold_predicate(nullptr);
      auto r3 =
          s3->submit(make_user_msg("concurrent-while-cancel-held"), gopts);
      ScriptedBatchExecutor::ReleaseGuard guard_r3(*exec);
      ASSERT_TRUE(r3) << r3.error().detail;
      EXPECT_TRUE(r3->wait().turn_committed);

      const auto obs_after_cancel = exec->observed_submissions();
      for (std::size_t i = mark_cancel + 1; i < obs_after_cancel.size(); ++i) {
        for (const auto& r : obs_after_cancel[i].rows) {
          if (r.turn_id != held_cancel_row.turn_id) {
            EXPECT_NE(r.private_backing_id, held_cancel_backing);
            expect_owners_disjoint_by_id(
                {r.private_owners, held_cancel_owners});
          }
        }
      }

      exec->release_all_holds();
      EXPECT_EQ(r_cancel->wait().finish_reason, FinishReason::kCancelled);
      EXPECT_EQ(s2->message_count(),
                2U);  // Only Turn 1 committed; cancelled turn invisible!
    }

    // Failed writes also stay invisible: fail a turn on s3 and verify its
    // subsequent turn resumes only from s3's previously committed state.
    std::vector<std::uint32_t> s3_tok_buf(256);
    const std::size_t s3_committed_tokens_before =
        s3->committed_tokens(s3_tok_buf).value();
    {
      exec->set_failure_predicate(
          [](const ObservedSubmission&) -> std::optional<FailureScript> {
            FailureScript fail{};
            fail.error_code = ErrorCode::kIo;
            fail.retryability = Retryability::kTransient;
            fail.detail = "write fault";
            return fail;
          });
      auto r3_fail = s3->submit(make_user_msg("failed-write-invisible"), gopts);
      ASSERT_TRUE(r3_fail) << r3_fail.error().detail;
      EXPECT_EQ(r3_fail->wait().finish_reason, FinishReason::kError);
      exec->set_failure_predicate(nullptr);
    }

    auto r3_after = s3->submit(make_user_msg("after-failure"), gopts);
    ASSERT_TRUE(r3_after) << r3_after.error().detail;
    const auto& r3_after_res = r3_after->wait();
    EXPECT_TRUE(r3_after_res.turn_committed);
    EXPECT_LE(r3_after_res.resume_plan.resume_position,
              s3_committed_tokens_before);
  }

  // Part B: Backend omitting state confirmation MUST NOT trigger invented
  // generation 1 or fabricated checkpoints!
  {
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .default_tokens = {79, 75, 258}, .omit_state_confirmation = true});
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 1;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({}).value();
    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    auto t1 = sess->submit(make_user_msg("unconfirmed-turn-1"), gopts);
    ASSERT_TRUE(t1);
    EXPECT_TRUE(t1->wait().turn_committed);

    auto t2 = sess->submit(make_user_msg("unconfirmed-turn-2"), gopts);
    ASSERT_TRUE(t2);
    const auto& r2 = t2->wait();
    EXPECT_TRUE(r2.turn_committed);
    EXPECT_TRUE(r2.resume_plan.full_recompute)
        << "unconfirmed state must not be published with invented generations";
    EXPECT_EQ(r2.resume_plan.resume_position, 0U);
  }

  // Part C: Per-owner retention across differing model topologies (Gemma 4
  // sliding-window + global + aliased KV, and Qwen4 MoE fixed
  // recurrent/conv/PLE checkpoints) where backend-confirmed owner checkpoints
  // govern resume!
  {
    // 1. Gemma 4: confirm real sliding-window + global KV owners, aliased KV
    // deduplication in `private_state.owners`, and sliding-window
    // `earliest_retained_position` governing resume!
    auto g4_res = models::AdapterRegistry::default_adapters().resolve(
        testing::gemma4_full_schedule_description());
    ASSERT_TRUE(g4_res) << g4_res.error().detail;
    g4_res->tokenizer.eos_tokens = {258, 256};

    std::size_t sliding_count = 0;
    std::size_t global_count = 0;
    std::optional<std::uint32_t> first_global_id;
    std::size_t last_global_idx = 0;
    for (std::size_t idx = 0; idx < g4_res->state.size(); ++idx) {
      const auto& st = g4_res->state[idx];
      if (std::holds_alternative<models::SlidingWindowKvState>(st.geometry)) {
        ++sliding_count;
      } else if (std::holds_alternative<models::FullHistoryKvState>(
                     st.geometry)) {
        ++global_count;
        if (!first_global_id.has_value()) first_global_id = st.id;
        last_global_idx = idx;
      }
    }
    ASSERT_GT(sliding_count, 0U);
    ASSERT_GE(global_count, 2U);
    // Exercise KV aliasing (e.g. Gemma 4 shared-KV variants): alias the final
    // global KV layer to the first global KV layer and verify private_owners
    // deduplicates it.
    g4_res->state[last_global_idx].alias_of_state = first_global_id;

    std::size_t g4_non_alias = 0;
    for (const auto& st : g4_res->state) {
      if (!st.alias_of_state.has_value()) ++g4_non_alias;
    }
    ASSERT_EQ(g4_non_alias + 1U, g4_res->state.size());

    auto g4_exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    EngineConfig g4_cfg;
    g4_cfg.model = *g4_res;
    g4_cfg.tokenizer = f.tokenizer;
    g4_cfg.worker_limit = 2;
    g4_cfg.max_context_tokens = 256;
    g4_cfg.batch_executor = g4_exec;
    auto g4_eng = InferenceEngine::create(std::move(g4_cfg));
    ASSERT_TRUE(g4_eng) << g4_eng.error().detail;

    auto g4_sess = (*g4_eng)->open_session({}).value();
    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    auto gt1 = g4_sess->submit(make_user_msg("gemma4-window-turn-1"), gopts);
    ASSERT_TRUE(gt1);
    EXPECT_TRUE(gt1->wait().turn_committed);
    ASSERT_FALSE(g4_exec->observed_submissions().empty());
    EXPECT_EQ(g4_exec->observed_submissions()
                  .front()
                  .rows.front()
                  .private_owners.size(),
              g4_non_alias);

    auto gt2 = g4_sess->submit(make_user_msg("gemma4-window-turn-2"), gopts);
    ASSERT_TRUE(gt2);
    const auto& gr2 = gt2->wait();
    EXPECT_TRUE(gr2.turn_committed);
    EXPECT_FALSE(gr2.resume_plan.full_recompute);
    EXPECT_GT(gr2.resume_plan.resume_position, 0U);

    // 2. Qwen4 MoE (fixed recurrent/conv/PLE state): when the backend confirms
    //    an explicit checkpoint ONLY at position 8 (not at prompt end), Turn 2
    //    MUST resume strictly at position 8 — proving the host publishes
    //    backend-confirmed checkpoints rather than fabricating one at end!
    auto q4_res = models::AdapterRegistry::default_adapters().resolve(
        testing::qwen4_full_schedule_description());
    ASSERT_TRUE(q4_res) << q4_res.error().detail;
    q4_res->tokenizer.eos_tokens = {258, 256};

    auto q4_exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    const auto q4_layout = runtime::compile_prepared_state_layout(*q4_res);
    q4_exec->set_owner_delta_hook(
        [&q4_layout](const ObservedSubmission&, std::size_t,
                     std::uint64_t confirmed_pos,
                     std::span<BatchStateOwnerDelta> deltas) -> std::size_t {
          std::size_t n = 0;
          for (const auto& owner : q4_layout.owners) {
            if (owner.restore_rule !=
                runtime::StateRestoreRule::kSparseCheckpoint) {
              continue;
            }
            if (n >= deltas.size()) {
              break;
            }
            auto& d = deltas[n++];
            d.owner_index = owner.owner_index;
            d.state_id = owner.primary_state_id;
            d.processed_position = confirmed_pos;
            d.has_explicit_position = false;
            d.has_explicit_earliest = false;
            d.has_checkpoints = true;
            d.checkpoint_count = 0;
            if (confirmed_pos >= 8U && !d.checkpoint_positions.empty()) {
              // Report explicit saved checkpoint ONLY at position 8!
              d.checkpoint_positions[0] = 8U;
              d.checkpoint_count = 1U;
            }
          }
          return n;
        });
    EngineConfig q4_cfg;
    q4_cfg.model = *q4_res;
    q4_cfg.tokenizer = f.tokenizer;
    q4_cfg.worker_limit = 2;
    q4_cfg.max_context_tokens = 256;
    q4_cfg.batch_executor = q4_exec;
    auto q4_eng = InferenceEngine::create(std::move(q4_cfg));
    ASSERT_TRUE(q4_eng) << q4_eng.error().detail;

    auto q4_sess = (*q4_eng)->open_session({}).value();
    auto qt1 =
        q4_sess->submit(make_user_msg("qwen4-fixed-checkpoint-turn-1"), gopts);
    ASSERT_TRUE(qt1);
    const auto& qr1 = qt1->wait();
    EXPECT_TRUE(qr1.turn_committed);
    ASSERT_GT(qr1.prompt_tokens, 12U);

    auto qt2 =
        q4_sess->submit(make_user_msg("qwen4-fixed-checkpoint-turn-2"), gopts);
    ASSERT_TRUE(qt2);
    const auto& qr2 = qt2->wait();
    EXPECT_TRUE(qr2.turn_committed);
    EXPECT_EQ(qr2.resume_plan.resume_position, 8U)
        << "fixed-state model must resume only at backend-confirmed checkpoint "
           "8, never a host-fabricated checkpoint";
  }

  // Part D (Fix 2): Real 1-sequence assessed plan (`max_sequences == 1`):
  // retaining the first completed handle across Turn 2 must NEVER alias a
  // pinned read-only base with private writes! Instead the unpinned base is
  // retired, no stale base is advertised, committed history replays coherently,
  // and cancelled/failed continuations keep the committed history recoverable!
  {
    ExecutionRegistry reg;
    TestOnlyExecution::Options dm_opt;
    dm_opt.retained_logits = runtime::RetainedLogitsRequirement{
        .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
    reg.add(std::make_shared<TestOnlyExecution>(dm_opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 1;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "missing 1-sequence assessed LoadPlan";
    }
    const LoadPlan& plan = *assessed.plan;
    ASSERT_EQ(plan.max_sequences(), 1U);

    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    ScriptedBatchExecutor::ReleaseGuard guard_1seq(*exec);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({}).value();
    GenerationOptions gopts;
    gopts.max_output_tokens = 4;

    // Turn 1 commits and its completed handle `a` stays retained across Turn 2!
    auto a = sess->submit(make_user_msg("one-seq-turn-one"), gopts);
    ASSERT_TRUE(a) << a.error().detail;
    const auto& res_a = a->wait();
    ASSERT_TRUE(res_a.turn_committed);
    EXPECT_EQ(res_a.assistant_text, "A");

    std::vector<std::uint32_t> tok_buf(256);
    const std::size_t t1_committed_len =
        sess->committed_tokens(tok_buf).value();
    const std::vector<std::uint32_t> t1_committed(
        tok_buf.begin(),
        tok_buf.begin() + static_cast<std::ptrdiff_t>(t1_committed_len));
    ASSERT_GT(t1_committed.size(), 0U);

    const auto obs_before_b = exec->observed_submissions();
    ASSERT_FALSE(obs_before_b.empty());
    const auto first_row = obs_before_b.back().rows.front();
    expect_owners_within_plan(first_row.private_owners,
                              plan.state_owner_ranges());

    // Turn 2 on the 1-sequence plan while handle `a` is still retained:
    // must retire the unpinned base, advertise NO stale base (`base == 0`),
    // and coherently replay Turn 1's committed history + Turn 2's prompt!
    auto b = sess->submit(make_user_msg("one-seq-turn-two"), gopts);
    ASSERT_TRUE(b) << b.error().detail;
    const auto& res_b = b->wait();
    ASSERT_TRUE(res_b.turn_committed);
    EXPECT_EQ(res_b.assistant_text, "A");
    EXPECT_TRUE(res_b.resume_plan.full_recompute);
    EXPECT_EQ(res_b.resume_plan.resume_position, 0U);

    const auto obs_after_b = exec->observed_submissions();
    ASSERT_GT(obs_after_b.size(), obs_before_b.size());
    const auto next_row = obs_after_b[obs_before_b.size()].rows.front();
    expect_owners_within_plan(next_row.private_owners,
                              plan.state_owner_ranges());
    // Must NEVER alias a pinned base with private writes!
    EXPECT_EQ(next_row.base_cache_backing_id, 0U);
    EXPECT_NE(next_row.private_backing_id, 0U);
    EXPECT_NE(next_row.private_backing_id, first_row.private_backing_id);
    EXPECT_EQ(next_row.start_position, 0U);
    // Verify coherent replay of Turn 1's committed tokens as a prefix of Turn
    // 2's replayed prefill tokens!
    const auto b_prefill_by_turn =
        collect_prefill_tokens_from(obs_after_b, obs_before_b.size());
    ASSERT_TRUE(b_prefill_by_turn.contains(next_row.turn_id));
    const auto& b_replayed = b_prefill_by_turn.at(next_row.turn_id);
    ASSERT_GT(b_replayed.size(), t1_committed.size());
    EXPECT_TRUE(std::equal(t1_committed.begin(), t1_committed.end(),
                           b_replayed.begin()));
    // Retained handle `a` still exposes Turn 1's result intact!
    EXPECT_EQ(a->wait().assistant_text, "A");

    // Capture Turn 1+2 committed history, then verify both a cancelled
    // continuation and a failed continuation leave committed history intact and
    // provisional writes invisible, followed by a clean retry!
    const std::size_t t2_committed_len =
        sess->committed_tokens(tok_buf).value();
    const std::vector<std::uint32_t> t2_committed(
        tok_buf.begin(),
        tok_buf.begin() + static_cast<std::ptrdiff_t>(t2_committed_len));
    ASSERT_EQ(sess->message_count(), 4U);

    {
      exec->set_hold_predicate([](const ObservedSubmission& s) {
        return s.phase == ExecutionPhase::kPrefill;
      });
      auto c = sess->submit(make_user_msg("one-seq-cancelled"), gopts);
      ASSERT_TRUE(c) << c.error().detail;
      ScriptedBatchExecutor::ReleaseGuard guard_c(*exec);
      ASSERT_TRUE(exec->wait_for_held_count(1));
      c->cancel();
      exec->release_all_holds();
      EXPECT_EQ(c->wait().finish_reason, FinishReason::kCancelled);
      exec->set_hold_predicate(nullptr);
    }
    EXPECT_EQ(sess->message_count(), 4U);

    {
      exec->set_failure_predicate(
          [](const ObservedSubmission&) -> std::optional<FailureScript> {
            FailureScript fail{};
            fail.error_code = ErrorCode::kIo;
            fail.retryability = Retryability::kTransient;
            fail.detail = "one-seq write failure";
            return fail;
          });
      auto f_req = sess->submit(make_user_msg("one-seq-failed"), gopts);
      ASSERT_TRUE(f_req) << f_req.error().detail;
      EXPECT_EQ(f_req->wait().finish_reason, FinishReason::kError);
      exec->set_failure_predicate(nullptr);
    }
    EXPECT_EQ(sess->message_count(), 4U);

    // Retry succeeds and replays Turn 1+2 committed history without any
    // cancelled/failed text!
    const std::size_t mark_retry = exec->observed_submissions().size();
    auto retry = sess->submit(make_user_msg("one-seq-retry"), gopts);
    ASSERT_TRUE(retry) << retry.error().detail;
    const auto& res_retry = retry->wait();
    ASSERT_TRUE(res_retry.turn_committed);
    EXPECT_EQ(res_retry.assistant_text, "A");
    EXPECT_EQ(sess->message_count(), 6U);

    const auto obs_retry = exec->observed_submissions();
    const auto retry_by_turn =
        collect_prefill_tokens_from(obs_retry, mark_retry);
    ASSERT_EQ(retry_by_turn.size(), 1U);
    const auto& retry_toks = retry_by_turn.begin()->second;
    ASSERT_GT(retry_toks.size(), t2_committed.size());
    EXPECT_TRUE(std::equal(t2_committed.begin(), t2_committed.end(),
                           retry_toks.begin()));
  }
}

// ---------------------------------------------------------------------------
// 12. Exact prefix hit (with/without logits), partial replay, multi-chunk ANE
// prefill, and masked padded tail (padding never advances state).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     ExactPrefixHitReplayChunkingAndMaskedAnePaddedTail) {
  SchedulerTestFixture f(256);

  TestOnlyExecution::Options opt;
  opt.ane_capability = make_ane_fresh_capability(/*supports_overlap=*/true);
  opt.retained_logits = runtime::RetainedLogitsRequirement{
      .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};

  ExecutionRegistry reg;
  reg.add(std::make_shared<TestOnlyExecution>(opt));
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 8;
  ws.ane_prefill = AnePrefillPolicy::kEnabled;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                  f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "expected assessed LoadPlan";
  }
  const LoadPlan& plan = *assessed.plan;
  ASSERT_EQ(plan.prefill_preview().selected_fresh_target,
            ExecutionTarget::kAne);
  ASSERT_EQ(plan.prefill_preview().selected_resumed_target,
            ExecutionTarget::kMetal);

  auto pool = std::make_shared<SequenceCachePool>(8);
  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 2},
          .default_tokens = {72, 73, 258}});
  ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = plan;
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  std::string prompt_text = "ane-fresh-prompt-abc";
  std::vector<std::uint32_t> prompt_ids;
  for (int pad_chars = 0; pad_chars < 8; ++pad_chars) {
    prompt_ids = f.encode_single_user(prompt_text);
    if (prompt_ids.size() > 8 && (prompt_ids.size() % 8) != 0) {
      break;
    }
    prompt_text.push_back('x');
  }
  const std::size_t prompt_len = prompt_ids.size();
  ASSERT_GT(prompt_len, 8U);
  ASSERT_NE(prompt_len % 8, 0U);

  GenerationOptions gopts;
  gopts.max_output_tokens = 4;

  // 1. Fresh prompt -> ANE multi-chunk prefill with masked padded final tail.
  const PromptMessage fresh_msg = make_user_msg(prompt_text);
  auto fresh_req = (*engine)->generate(std::span(&fresh_msg, 1), {}, gopts);
  ASSERT_TRUE(fresh_req) << fresh_req.error().detail;
  const auto& fresh_res = fresh_req->wait();
  EXPECT_EQ(fresh_res.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(fresh_res.assistant_text, "HI");
  EXPECT_TRUE(fresh_res.resume_plan.full_recompute);

  const auto obs_after_fresh = exec->observed_submissions();
  std::vector<std::uint32_t> observed_fresh_inputs;
  std::size_t ane_chunks = 0;
  bool saw_masked_tail = false;
  bool saw_handoff_reserved_before_ane_final = false;
  bool saw_proj_at_exact_valid_end = false;
  for (const auto& s : obs_after_fresh) {
    if (s.phase == ExecutionPhase::kPrefill) {
      EXPECT_EQ(s.target, ExecutionTarget::kAne);
      ASSERT_EQ(s.rows.size(), 1U);
      const auto& r = s.rows[0];
      EXPECT_EQ(r.padded_tokens, 8U);
      EXPECT_EQ(r.input_tokens.size(), r.valid_tokens);
      EXPECT_EQ(r.start_position, observed_fresh_inputs.size());
      EXPECT_FALSE(r.sample_next_token);
      observed_fresh_inputs.insert(observed_fresh_inputs.end(),
                                   r.input_tokens.begin(),
                                   r.input_tokens.end());
      ++ane_chunks;
      if (r.is_final_chunk) {
        EXPECT_TRUE(r.mask_padding_tail);
        EXPECT_LT(r.valid_tokens, r.padded_tokens);
        saw_masked_tail = true;
        saw_handoff_reserved_before_ane_final = r.handoff_lease.has_value();
      } else {
        EXPECT_FALSE(r.mask_padding_tail);
      }
    } else if (s.phase == ExecutionPhase::kProjectAndSample) {
      EXPECT_EQ(s.target, ExecutionTarget::kMetal);
      ASSERT_EQ(s.rows.size(), 1U);
      EXPECT_EQ(s.rows[0].start_position, prompt_len);
      EXPECT_FALSE(s.rows[0].uses_retained_logits);
      saw_proj_at_exact_valid_end = true;
    }
  }
  EXPECT_EQ(observed_fresh_inputs, prompt_ids);
  EXPECT_GE(ane_chunks, 2U);
  EXPECT_TRUE(saw_masked_tail);
  EXPECT_TRUE(saw_handoff_reserved_before_ane_final);
  EXPECT_TRUE(saw_proj_at_exact_valid_end);

  // 2. Exact prefix hit WITH usable logits -> skips prefill straight to Metal
  //    kProjectAndSample.
  std::vector<StateOwnerCheckpoint> full_owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      full_owners.push_back(make_owner_checkpoint(st, prompt_len));
    }
  }
  const auto exact_prefix_blocks = make_source_blocks(prompt_len);
  ASSERT_TRUE(pool->publish_shared_prefix(
      "exact-with-logits", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = prompt_ids,
                          .processed_tokens = prompt_len,
                          .has_next_token_logits = true,
                          .retained_logits_slot = 0U,
                          .state_owners = full_owners,
                          .storage_generation = 1,
                          .retained_block_ids = exact_prefix_blocks}));

  const std::size_t obs_mark_1 = exec->observed_submissions().size();
  auto exact_logits_req = (*engine)->generate(std::span(&fresh_msg, 1), {},
                                              gopts, "exact-with-logits");
  ASSERT_TRUE(exact_logits_req);
  const auto& exact_logits_res = exact_logits_req->wait();
  EXPECT_EQ(exact_logits_res.resume_plan.resume_position, prompt_len);
  EXPECT_EQ(exact_logits_res.resume_plan.replay_tokens, 0U);
  EXPECT_EQ(exact_logits_res.assistant_text, "HI");

  const auto obs_after_logits = exec->observed_submissions();
  bool saw_prefill_on_exact_logits = false;
  bool saw_retained_logits_proj = false;
  for (std::size_t i = obs_mark_1; i < obs_after_logits.size(); ++i) {
    const auto& s = obs_after_logits[i];
    if (s.phase == ExecutionPhase::kPrefill) {
      saw_prefill_on_exact_logits = true;
    } else if (s.phase == ExecutionPhase::kProjectAndSample) {
      ASSERT_EQ(s.rows.size(), 1U);
      EXPECT_TRUE(s.rows[0].uses_retained_logits);
      EXPECT_EQ(s.rows[0].start_position, prompt_len);
      saw_retained_logits_proj = true;
    }
  }
  EXPECT_FALSE(saw_prefill_on_exact_logits);
  EXPECT_TRUE(saw_retained_logits_proj);

  // 3. Exact prefix hit WITHOUT usable logits -> replays final token on Metal.
  ASSERT_TRUE(pool->publish_shared_prefix(
      "exact-no-logits", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = prompt_ids,
                          .processed_tokens = prompt_len,
                          .has_next_token_logits = false,
                          .state_owners = full_owners,
                          .storage_generation = 2,
                          .retained_block_ids = exact_prefix_blocks}));

  const std::size_t obs_mark_2 = exec->observed_submissions().size();
  auto exact_nologits_req = (*engine)->generate(std::span(&fresh_msg, 1), {},
                                                gopts, "exact-no-logits");
  ASSERT_TRUE(exact_nologits_req);
  const auto& exact_nologits_res = exact_nologits_req->wait();
  EXPECT_EQ(exact_nologits_res.resume_plan.resume_position, prompt_len - 1);
  EXPECT_EQ(exact_nologits_res.resume_plan.replay_tokens, 1U);
  EXPECT_EQ(exact_nologits_res.assistant_text, "HI");

  bool saw_resumed_metal_replay = false;
  const auto obs_after_nologits = exec->observed_submissions();
  for (std::size_t i = obs_mark_2; i < obs_after_nologits.size(); ++i) {
    const auto& s = obs_after_nologits[i];
    if (s.phase == ExecutionPhase::kPrefill) {
      EXPECT_EQ(s.target, ExecutionTarget::kMetal);
      ASSERT_EQ(s.rows.size(), 1U);
      EXPECT_EQ(s.rows[0].start_position, prompt_len - 1);
      EXPECT_EQ(s.rows[0].valid_tokens, 1U);
      EXPECT_EQ(s.rows[0].padded_tokens, 1U);
      EXPECT_FALSE(s.rows[0].mask_padding_tail);
      EXPECT_EQ(s.rows[0].input_tokens[0], prompt_ids.back());
      saw_resumed_metal_replay = true;
    }
  }
  EXPECT_TRUE(saw_resumed_metal_replay);
}

// ---------------------------------------------------------------------------
// 13. Refusal, async ANE fallback, incompatible persisted plan reject/rebuild,
// and held-submission cancellation, drain, and safe reuse (final Metal
// PreparedModel::ActiveUse teardown and rebind is covered in
// PreparationGpuTest.BatchSchedulerPinsPreparedModelActiveUseThroughCompletionAndRebinds).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     RefusalFallbackIncompatiblePlanRebuildAndCancelledDrainReuse) {
  SchedulerTestFixture f(256);

  TestOnlyExecution::Options opt;
  opt.version = 1;
  opt.ane_capability = make_ane_fresh_capability(/*supports_overlap=*/true);

  ExecutionRegistry reg_v1;
  reg_v1.add(std::make_shared<TestOnlyExecution>(opt));
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 8;
  ws.ane_prefill = AnePrefillPolicy::kEnabled;

  // 1. Persisted configuration round-trip + genuinely incompatible stored
  //    configuration reject (`allow_local_rebuild=false`) and refresh
  //    (`allow_local_rebuild=true`) using only public APIs.
  auto configured = runtime::configure_model(f.store, f.model, f.device, reg_v1,
                                             ws, {}, f.tokenizer->resources());
  ASSERT_TRUE(configured) << configured.error().detail;
  if (!configured->plan.has_value()) {
    GTEST_FAIL() << "expected configured plan";
  }
  const auto& cfg_plan = *configured->plan;
  EXPECT_GT(cfg_plan.host_storage_requirements().scheduler_bytes, 0U);

  auto reloaded = runtime::load_active_configuration(
      f.store, f.model, f.device, reg_v1, /*allow_local_rebuild=*/false, {},
      f.tokenizer->resources());
  ASSERT_TRUE(reloaded) << reloaded.error().detail;
  EXPECT_EQ(reloaded->host_storage_requirements(),
            cfg_plan.host_storage_requirements());

  // Incompatible backend version rejects stored configuration without rebuild,
  // and cleanly refreshes when local rebuild is enabled.
  TestOnlyExecution::Options opt_v2 = opt;
  opt_v2.version = 2;
  ExecutionRegistry reg_v2;
  reg_v2.add(std::make_shared<TestOnlyExecution>(opt_v2));

  auto rejected = runtime::load_active_configuration(
      f.store, f.model, f.device, reg_v2, /*allow_local_rebuild=*/false, {},
      f.tokenizer->resources());
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInconsistent);

  auto rebuilt = runtime::load_active_configuration(
      f.store, f.model, f.device, reg_v2, /*allow_local_rebuild=*/true, {},
      f.tokenizer->resources());
  ASSERT_TRUE(rebuilt) << rebuilt.error().detail;
  EXPECT_GT(rebuilt->host_storage_requirements().scheduler_bytes, 0U);

  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed = runtime::assess(*rebuilt, f.model, f.device, reg_v2, ledger);
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "expected assessed LoadPlan";
  }
  const LoadPlan& plan = *assessed.plan;
  ASSERT_NE(plan.fallback_prefill_schedule(), nullptr);

  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 2},
          .default_tokens = {79, 75, 258}});
  ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);

  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = plan;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  GenerationOptions gopts;
  gopts.max_output_tokens = 4;

  // 2. Refusal before submission releases provisional leases immediately.
  const PromptMessage short_msg = make_user_msg("retry");
  {
    std::atomic<bool> refuse_once{true};
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);
    exec->set_refusal_predicate(
        [&refuse_once](const ObservedSubmission&) -> std::optional<Error> {
          if (refuse_once.exchange(false)) {
            return Error{.stage = Stage::kInference,
                         .code = ErrorCode::kResourceExhausted,
                         .retryability = Retryability::kTransient,
                         .artifact = {},
                         .file = {},
                         .detail = "backend queue refused submission"};
          }
          return std::nullopt;
        });

    auto refused_req = (*engine)->generate(std::span(&short_msg, 1), {}, gopts);
    ASSERT_TRUE(refused_req);
    const auto& refused_res = refused_req->wait();
    EXPECT_EQ(refused_res.finish_reason, FinishReason::kError);
    EXPECT_EQ(refused_res.error_code, ErrorCode::kResourceExhausted);
    EXPECT_EQ(exec->current_in_flight(), 0U);
  }

  {
    auto retry_req = (*engine)->generate(std::span(&short_msg, 1), {}, gopts);
    ASSERT_TRUE(retry_req);
    EXPECT_EQ(retry_req->wait().assistant_text, "OK");
  }

  // 3. Asynchronous ANE failure on chunk 2 with intact checkpoint 8 resumes on
  //    Metal fallback from position 8.
  const std::size_t obs_before_fb = exec->observed_submissions().size();
  const PromptMessage fb_msg =
      make_user_msg("long-prompt-triggering-ane-chunk-2-fallback");
  {
    std::atomic<bool> fail_second_ane_chunk{true};
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);
    exec->set_failure_predicate(
        [&fail_second_ane_chunk](
            const ObservedSubmission& s) -> std::optional<FailureScript> {
          if (s.phase == ExecutionPhase::kPrefill &&
              s.target == ExecutionTarget::kAne && !s.rows.empty() &&
              s.rows[0].start_position == 8 &&
              fail_second_ane_chunk.exchange(false)) {
            return FailureScript{.error_code = ErrorCode::kIo,
                                 .retryability = Retryability::kTransient,
                                 .detail = "transient ANE fault on chunk 2",
                                 .fallback_eligible = true,
                                 .state_intact = true,
                                 .intact_checkpoint_position = 8};
          }
          return std::nullopt;
        });

    auto fb_req = (*engine)->generate(std::span(&fb_msg, 1), {}, gopts);
    ASSERT_TRUE(fb_req);
    EXPECT_EQ(fb_req->wait().assistant_text, "OK");
  }

  bool saw_ane_chunk_0 = false;
  bool saw_ane_chunk_8_failed = false;
  bool saw_metal_fallback_from_8 = false;
  const auto obs_after_fb = exec->observed_submissions();
  for (std::size_t i = obs_before_fb; i < obs_after_fb.size(); ++i) {
    const auto& s = obs_after_fb[i];
    if (s.phase == ExecutionPhase::kPrefill && !s.rows.empty()) {
      const auto& r = s.rows[0];
      if (s.target == ExecutionTarget::kAne && r.start_position == 0) {
        saw_ane_chunk_0 = true;
      } else if (s.target == ExecutionTarget::kAne && r.start_position == 8) {
        saw_ane_chunk_8_failed = true;
      } else if (s.target == ExecutionTarget::kMetal && r.uses_metal_fallback &&
                 r.start_position == 8) {
        saw_metal_fallback_from_8 = true;
      }
    }
  }
  EXPECT_TRUE(saw_ane_chunk_0);
  EXPECT_TRUE(saw_ane_chunk_8_failed);
  EXPECT_TRUE(saw_metal_fallback_from_8);

  // 4. Observable held cancellation, drain, and safe reuse: hold an accepted
  //    submission, explicitly cancel the request while held, observe that
  //    in-flight execution and worker ownership stay protected until the held
  //    completion is released, verify cancellation and full drain, then verify
  //    a subsequent request succeeds cleanly on the same engine before
  //    teardown.
  {
    exec->set_hold_all(true);
    auto drain_req = (*engine)->generate(std::span(&short_msg, 1), {}, gopts);
    ScriptedBatchExecutor::ReleaseGuard guard_drain(*exec);
    ASSERT_TRUE(drain_req) << drain_req.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));

    drain_req->cancel();
    EXPECT_EQ(exec->current_in_flight(), 1U);
    EXPECT_EQ((*engine)->active_workers(), 1U);

    exec->release_all_holds();
    const auto& drain_res = drain_req->wait();
    EXPECT_EQ(drain_res.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(drain_res.turn_committed);
    ASSERT_TRUE(exec->wait_for_in_flight_zero());
  }

  // After the cancelled submission drains, worker ownership is released and
  // the engine safely accepts and completes a fresh turn.
  {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((*engine)->active_workers() != 0U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ((*engine)->active_workers(), 0U);

    auto reuse_req = (*engine)->generate(std::span(&short_msg, 1), {}, gopts);
    ASSERT_TRUE(reuse_req) << reuse_req.error().detail;
    const auto& reuse_res = reuse_req->wait();
    EXPECT_EQ(reuse_res.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(reuse_res.assistant_text, "OK");
  }

  engine->reset();
  EXPECT_EQ(exec->current_in_flight(), 0U);
}

// Contract: forked continuations bind read-only shared full prefix blocks
// disjoint from private writable blocks and emit a single copy-on-write
// descriptor for a non-block-aligned partial tail; exact hits with retained
// logits skip prefill directly to projection with an independent retained
// logits slot; queued waiters refresh when their scope epoch changes; and a
// cancelled forked turn protects its pinned base and blocks through delayed
// completion while surviving turns finish and freed capacity becomes usable.
TEST(SchedulerContractTest,
     ForkCopyOnWritePartialTailRetainedLogitsQueuedRefreshAndDelayedCancel) {
  SchedulerTestFixture f(256);

  auto pool = std::make_shared<SequenceCachePool>(16);
  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 4,
                           .supports_mixed_prefill_decode_batch = false},
          .default_tokens = {65, 258},
          .report_next_token_logits_on_decode = true});
  ScriptedBatchExecutor::ReleaseGuard guard(*exec);
  ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 256;
  cfg.max_batch_tokens = 64;
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // Encode a 20-token system prefix (1 full 16-token block + 4-token partial
  // tail) and publish it as an immutable shared prefix with retained blocks
  // [10, 11] and retained logits slot 7.
  tokenizer::EncodingScratch scratch;
  const std::string sys_text = "shared-prefix-content-for-cow-tail";
  PromptMessage sys_msg{};
  sys_msg.role = MessageRole::kSystem;
  sys_msg.content = sys_text;
  const std::array<PromptMessage, 1> sys_msgs = {sys_msg};
  tokenizer::PromptOptions no_gen_opts;
  no_gen_opts.add_generation_prompt = false;
  std::vector<std::uint32_t> sys_buf(256);
  auto sys_enc =
      f.tokenizer->encode_prompt(sys_msgs, no_gen_opts, scratch, sys_buf);
  ASSERT_TRUE(sys_enc);
  ASSERT_GT(sys_enc->token_ids.size(), 20U);

  const auto prefix20 = sys_enc->token_ids.first(20);
  const std::array<std::uint32_t, 2> retained_blocks = {10U, 11U};
  const std::array<StateOwnerCheckpoint, 2> owners = {
      StateOwnerCheckpoint{.state_id = 0, .processed_position = 20},
      StateOwnerCheckpoint{.state_id = 1, .processed_position = 20}};
  auto pub20 = pool->publish_shared_prefix(
      "cow-scope", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = prefix20,
                          .processed_tokens = 20,
                          .has_next_token_logits = false,
                          .state_owners = owners,
                          .storage_generation = 10,
                          .backing_id = 500,
                          .retained_block_ids = retained_blocks});
  ASSERT_TRUE(pub20) << pub20.error().detail;

  // 1. Forked turn at non-block-aligned resume_position = 20: verify disjoint
  //    read/write blocks, single kKvPartialBlock copy (src=11 -> dst=write[0],
  //    4 tokens), and cleared pending_copies on subsequent decode step.
  SessionOptions s_opts;
  s_opts.initial_messages = sys_msgs;
  s_opts.shared_prefix_scope = "cow-scope";
  auto s_fork = (*engine)->open_session(s_opts);
  ASSERT_TRUE(s_fork);
  GenerationOptions gopts;
  gopts.max_output_tokens = 4;

  {
    auto r = (*s_fork)->submit(make_user_msg("fork-tail-test"), gopts);
    ASSERT_TRUE(r) << r.error().detail;
    const auto& res = r->wait();
    ASSERT_TRUE(res.turn_committed);
    EXPECT_TRUE(res.resume_plan.shared_prefix_hit);
    EXPECT_EQ(res.resume_plan.resume_position, 20U);
  }

  bool saw_cow_prefill = false;
  bool saw_clean_decode = false;
  for (const auto& sub : exec->observed_submissions()) {
    for (const auto& row : sub.rows) {
      if (row.phase == BatchRowPhase::kPrefillChunk &&
          row.base_cache_handle_id == *pub20) {
        saw_cow_prefill = true;
        ASSERT_EQ(row.read_prefix_blocks.size(), 1U);
        EXPECT_EQ(row.read_prefix_blocks[0], 10U);
        ASSERT_FALSE(row.write_blocks.empty());
        for (const std::uint32_t wb : row.write_blocks) {
          EXPECT_NE(wb, 10U);
          EXPECT_NE(wb, 11U);
        }
        ASSERT_EQ(row.pending_copies.size(), 1U);
        EXPECT_EQ(row.pending_copies[0].kind,
                  BatchStateCopy::Kind::kPartialKvBlock);
        EXPECT_EQ(row.pending_copies[0].src_block_or_slot, 11U);
        EXPECT_EQ(row.pending_copies[0].dst_block_or_slot, row.write_blocks[0]);
        EXPECT_EQ(row.pending_copies[0].valid_rows, 4U);
      } else if (row.phase == BatchRowPhase::kDecodeStep &&
                 row.base_cache_handle_id == *pub20) {
        saw_clean_decode = true;
        EXPECT_TRUE(row.pending_copies.empty());
      }
    }
  }
  EXPECT_TRUE(saw_cow_prefill);
  EXPECT_TRUE(saw_clean_decode);

  // 2. Exact hit with retained logits skips prefill directly to
  //    kProjectAndSample with base_retained_logits_slot and distinct private
  //    retained logits slot.
  const std::array<PromptMessage, 1> exact_msgs = {make_user_msg("exact-hit")};
  std::vector<std::uint32_t> exact_buf(256);
  auto exact_enc = f.tokenizer->encode_prompt(
      exact_msgs, tokenizer::PromptOptions{}, scratch, exact_buf);
  ASSERT_TRUE(exact_enc);
  const std::size_t exact_len = exact_enc->token_ids.size();
  const std::array<StateOwnerCheckpoint, 2> exact_owners = {
      StateOwnerCheckpoint{.state_id = 0, .processed_position = exact_len},
      StateOwnerCheckpoint{.state_id = 1, .processed_position = exact_len}};
  auto pub_exact = pool->publish_shared_prefix(
      "logits-scope", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = exact_enc->token_ids,
                          .processed_tokens = exact_len,
                          .has_next_token_logits = true,
                          .retained_logits_slot = 42U,
                          .state_owners = exact_owners,
                          .storage_generation = 20,
                          .backing_id = 600});
  ASSERT_TRUE(pub_exact) << pub_exact.error().detail;

  const std::size_t obs_before_exact = exec->observed_submissions().size();
  {
    auto r = (*engine)->generate(exact_msgs, tokenizer::PromptOptions{}, gopts,
                                 "logits-scope");
    ASSERT_TRUE(r) << r.error().detail;
    const auto& res = r->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(res.resume_plan.uses_retained_logits);
    EXPECT_EQ(res.resume_plan.resume_position, exact_len);
    EXPECT_EQ(res.resume_plan.replay_tokens, 0U);
    EXPECT_EQ(res.resume_plan.retained_logits_slot,
              std::optional<std::uint32_t>(42U));
  }
  bool saw_direct_proj = false;
  bool saw_unexpected_prefill = false;
  const auto obs_after_exact = exec->observed_submissions();
  for (std::size_t i = obs_before_exact; i < obs_after_exact.size(); ++i) {
    for (const auto& row : obs_after_exact[i].rows) {
      if (row.phase == BatchRowPhase::kPrefillChunk) {
        saw_unexpected_prefill = true;
      } else if (row.phase == BatchRowPhase::kProjectAndSample) {
        saw_direct_proj = true;
        EXPECT_TRUE(row.uses_retained_logits);
        EXPECT_EQ(row.base_retained_logits_slot,
                  std::optional<std::uint32_t>(42U));
        EXPECT_EQ(row.valid_tokens, 0U);
        if (row.private_retained_logits_slot.has_value()) {
          EXPECT_NE(*row.private_retained_logits_slot, 42U);
        }
      }
    }
  }
  EXPECT_TRUE(saw_direct_proj);
  EXPECT_FALSE(saw_unexpected_prefill);

  // 3. Fork + delayed cancel while a concurrent surviving turn runs, plus a
  //    queued third turn whose scope mutates while queued (refreshing on
  //    scope_epoch change).
  //    - Worker 0 runs `r_cancel` (held in kPrefillChunk, pinning `*pub20`).
  //    - Worker 1 runs `r_surv` on `logits-scope` (skips prefill so it runs
  //      kProjectAndSample concurrently with `r_cancel` held in prefill, then
  //      holds on its kDecodeStep so both workers are deterministically busy).
  //    - `r_queued` enqueues while both workers are busy, then `pub_late` is
  //      published into `"late-scope"` (bumping `scope_epoch`).
  //    - Releasing `r_surv`'s decode lets `r_surv` finish while `r_cancel` is
  //      still held, and admits `r_queued` which refreshes and hits `pub_late`.
  std::optional<std::uint64_t> surv_decode_sub_id;
  std::mutex hold_id_mu;
  exec->set_hold_predicate([&](const ObservedSubmission& s) {
    for (const auto& r : s.rows) {
      if (r.base_cache_handle_id == *pub20 &&
          r.phase == BatchRowPhase::kPrefillChunk) {
        return true;
      }
      if (r.base_cache_handle_id == *pub_exact &&
          r.phase == BatchRowPhase::kDecodeStep) {
        const std::scoped_lock lk(hold_id_mu);
        surv_decode_sub_id = s.submission_id;
        return true;
      }
    }
    return false;
  });

  const std::array<PromptMessage, 2> forked_msgs = {
      sys_msg, make_user_msg("cancel-while-held")};
  auto r_cancel = (*engine)->generate(forked_msgs, tokenizer::PromptOptions{},
                                      gopts, "cow-scope");
  ASSERT_TRUE(r_cancel);
  ASSERT_TRUE(exec->wait_for_held_count(1));
  // Shared prefix must be pinned while held in flight.
  EXPECT_GE(pool->pin_count(*pub20), 1U);

  // Concurrent surviving turn runs on worker 1 while r_cancel is held in
  // prefill, executing kProjectAndSample concurrently and then holding on its
  // decode step so both workers are deterministically occupied.
  auto r_surv = (*engine)->generate(exact_msgs, tokenizer::PromptOptions{},
                                    gopts, "logits-scope");
  ASSERT_TRUE(r_surv);
  ASSERT_TRUE(exec->wait_for_held_count(2));

  // Queue a 3rd turn on an initially empty scope while both workers are busy,
  // then publish a matching prefix into that scope while it waits (bumping
  // scope_epoch).
  const std::array<PromptMessage, 1> q_msgs = {make_user_msg("queued-refresh")};
  std::vector<std::uint32_t> q_buf(256);
  auto q_enc = f.tokenizer->encode_prompt(q_msgs, tokenizer::PromptOptions{},
                                          scratch, q_buf);
  ASSERT_TRUE(q_enc);
  auto r_queued = (*engine)->generate(q_msgs, tokenizer::PromptOptions{}, gopts,
                                      "late-scope");
  ASSERT_TRUE(r_queued);

  const std::size_t q_len = q_enc->token_ids.size();
  const std::array<StateOwnerCheckpoint, 2> q_owners = {
      StateOwnerCheckpoint{.state_id = 0, .processed_position = q_len},
      StateOwnerCheckpoint{.state_id = 1, .processed_position = q_len}};
  auto pub_late = pool->publish_shared_prefix(
      "late-scope", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = q_enc->token_ids,
                          .processed_tokens = q_len,
                          .has_next_token_logits = true,
                          .retained_logits_slot = 55U,
                          .state_owners = q_owners,
                          .storage_generation = 30,
                          .backing_id = 700});
  ASSERT_TRUE(pub_late);

  // Release ONLY r_surv's decode submission; r_surv completes and r_queued
  // refreshes & completes on worker 1 while r_cancel is still held!
  std::uint64_t surv_sub = 0;
  {
    const std::scoped_lock lk(hold_id_mu);
    ASSERT_TRUE(surv_decode_sub_id.has_value());
    surv_sub = *surv_decode_sub_id;
  }
  ASSERT_TRUE(exec->release_submission(surv_sub));
  const auto& surv_res = r_surv->wait();
  EXPECT_EQ(surv_res.finish_reason, FinishReason::kEosToken);

  // Queued turn observes the newly published shared prefix after scope refresh
  // (using retained logits so it executes concurrently while r_cancel holds
  // prefill scratch).
  const auto& q_res = r_queued->wait();
  EXPECT_EQ(q_res.finish_reason, FinishReason::kEosToken);
  EXPECT_TRUE(q_res.resume_plan.shared_prefix_hit);
  EXPECT_EQ(q_res.resume_plan.source_handle_id, *pub_late);
  EXPECT_TRUE(q_res.resume_plan.uses_retained_logits);
  EXPECT_EQ(q_res.resume_plan.replay_tokens, 0U);

  // Cancel held forked turn; pin must stay live until delayed completion fires.
  r_cancel->cancel();
  EXPECT_GE(pool->pin_count(*pub20), 1U);
  exec->release_all_holds();

  const auto& cancel_res = r_cancel->wait();
  EXPECT_EQ(cancel_res.finish_reason, FinishReason::kCancelled);
  EXPECT_EQ(pool->pin_count(*pub20), 0U);

  // Freed capacity becomes usable for a subsequent turn.
  auto r_after = (*engine)->generate(forked_msgs, tokenizer::PromptOptions{},
                                     gopts, "cow-scope");
  ASSERT_TRUE(r_after);
  const auto& after_res = r_after->wait();
  EXPECT_EQ(after_res.finish_reason, FinishReason::kEosToken);
  EXPECT_TRUE(after_res.resume_plan.shared_prefix_hit);
  EXPECT_EQ(after_res.resume_plan.resume_position, 20U);
}

// ---------------------------------------------------------------------------
// 15. Table-driven shared KV block & retained-logits protection across
// collisions, duplicate refs, concurrent forks, active-writer publication
// rejection, atomic block-table completeness, and optional logits exhaustion.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     SharedBlockAndRetainedLogitsProtectionAcrossCollisionsForksAndExhaustion) {
  SchedulerTestFixture f(256);

  struct CollisionCase {
    const char* name;
    std::array<std::uint32_t, 2> shared_blocks;
    std::uint32_t shared_logits_slot;
  };
  constexpr std::array<CollisionCase, 4> kCases = {{
      {.name = "original_ids",
       .shared_blocks = {10U, 11U},
       .shared_logits_slot = 42U},
      {.name = "tail_collides_block_1_logits_slot_0",
       .shared_blocks = {10U, 1U},
       .shared_logits_slot = 0U},
      {.name = "tail_collides_block_0_logits_slot_1",
       .shared_blocks = {2U, 0U},
       .shared_logits_slot = 1U},
      {.name = "duplicate_block_refs_logits_slot_2",
       .shared_blocks = {5U, 5U},
       .shared_logits_slot = 2U},
  }};

  PromptMessage sys_msg;
  sys_msg.role = MessageRole::kSystem;
  sys_msg.content =
      "shared-system-prefix-for-collision-and-concurrent-fork-validation-abc";
  tokenizer::EncodingScratch scratch;
  std::vector<std::uint32_t> sys_buf(256);
  const std::array<PromptMessage, 1> sys_only = {sys_msg};
  auto sys_enc = f.tokenizer->encode_prompt(
      sys_only, tokenizer::PromptOptions{}, scratch, sys_buf);
  ASSERT_TRUE(sys_enc);
  ASSERT_GT(sys_enc->token_ids.size(), 20U);
  const auto prefix20 = sys_enc->token_ids.first(20);

  const std::array<PromptMessage, 1> exact_msgs = {
      make_user_msg("exact-logits-collision-probe")};
  std::vector<std::uint32_t> exact_buf(256);
  auto exact_enc = f.tokenizer->encode_prompt(
      exact_msgs, tokenizer::PromptOptions{}, scratch, exact_buf);
  ASSERT_TRUE(exact_enc);
  const std::size_t exact_len = exact_enc->token_ids.size();

  for (const CollisionCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 4},
            .default_tokens = {65, 66, 258}});
    ScriptedBatchExecutor::ReleaseGuard rg(*exec);
    auto pool = std::make_shared<SequenceCachePool>(16);

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 2;
    cfg.max_context_tokens = 256;
    cfg.max_in_flight_requests = 4;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    std::vector<StateOwnerCheckpoint> owners20;
    std::vector<StateOwnerCheckpoint> owners_exact;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        owners20.push_back(make_owner_checkpoint(st, 20));
        owners_exact.push_back(make_owner_checkpoint(st, exact_len));
      }
    }

    auto pub20 = pool->publish_shared_prefix(
        "fork-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = prefix20,
                            .processed_tokens = 20,
                            .has_next_token_logits = false,
                            .state_owners = owners20,
                            .storage_generation = 10,
                            .backing_id = 500,
                            .retained_block_ids = tc.shared_blocks});
    ASSERT_TRUE(pub20) << pub20.error().detail;

    auto pub_exact = pool->publish_shared_prefix(
        "logits-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = exact_enc->token_ids,
                            .processed_tokens = exact_len,
                            .has_next_token_logits = true,
                            .retained_logits_slot = tc.shared_logits_slot,
                            .state_owners = owners_exact,
                            .storage_generation = 20,
                            .backing_id = 600});
    ASSERT_TRUE(pub_exact) << pub_exact.error().detail;

    // Two concurrent forks from the SAME partial tail (20 = 16 + 4 rows):
    // hold fork A in kDecode first (retaining its pin and full write block
    // table), then submit fork B and hold its kPrefillChunk simultaneously so
    // both forks are live in flight at once without prefill scratch contention.
    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kDecode;
    });
    GenerationOptions gopts;
    gopts.max_output_tokens = 8;
    const std::array<PromptMessage, 2> fork_a = {
        sys_msg, make_user_msg("branch-alpha-longer-suffix")};
    const std::array<PromptMessage, 2> fork_b = {
        sys_msg, make_user_msg("branch-beta-longer-suffix")};

    auto ra = (*engine)->generate(fork_a, tokenizer::PromptOptions{}, gopts,
                                  "fork-scope");
    ASSERT_TRUE(ra);
    ASSERT_TRUE(exec->wait_for_held_count(1));

    exec->set_hold_predicate([](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kPrefill;
    });
    auto rb = (*engine)->generate(fork_b, tokenizer::PromptOptions{}, gopts,
                                  "fork-scope");
    ASSERT_TRUE(rb);
    ASSERT_TRUE(exec->wait_for_held_count(2));

    const auto held_obs = exec->observed_submissions();
    std::vector<ObservedBatchRow> fork_rows;
    for (const auto& s : held_obs) {
      for (const auto& r : s.rows) {
        if (r.phase == BatchRowPhase::kPrefillChunk &&
            r.base_cache_handle_id == *pub20) {
          fork_rows.push_back(r);
        }
      }
    }
    ASSERT_EQ(fork_rows.size(), 2U);
    std::set<std::uint32_t> all_writes;
    for (const auto& row : fork_rows) {
      ASSERT_EQ(row.read_prefix_blocks.size(), 1U);
      EXPECT_EQ(row.read_prefix_blocks[0], tc.shared_blocks[0]);
      // Complete block table (never short).
      const std::size_t expected_blocks =
          (row.start_position + row.valid_tokens + gopts.max_output_tokens +
           row.kv_block_tokens - 1U) /
          row.kv_block_tokens;
      EXPECT_GE(row.read_prefix_blocks.size() + row.write_blocks.size(),
                expected_blocks);
      ASSERT_FALSE(row.write_blocks.empty());
      for (const std::uint32_t wb : row.write_blocks) {
        EXPECT_NE(wb, tc.shared_blocks[0]);
        EXPECT_NE(wb, tc.shared_blocks[1]);
        EXPECT_TRUE(all_writes.insert(wb).second)
            << "concurrent forks aliased writable block " << wb;
      }
      ASSERT_EQ(row.pending_copies.size(), 1U);
      EXPECT_EQ(row.pending_copies[0].kind,
                BatchStateCopy::Kind::kPartialKvBlock);
      EXPECT_EQ(row.pending_copies[0].src_block_or_slot, tc.shared_blocks[1]);
      EXPECT_EQ(row.pending_copies[0].dst_block_or_slot, row.write_blocks[0]);
      EXPECT_EQ(row.pending_copies[0].valid_rows, 4U);
    }

    // External shared publication colliding with an active writer's block
    // MUST be rejected with kBusy rather than aliasing live writes.
    const std::array<std::uint32_t, 1> busy_blk = {*all_writes.begin()};
    auto busy_pub = pool->publish_shared_prefix(
        "collide-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = prefix20.first(16),
                            .processed_tokens = 16,
                            .has_next_token_logits = false,
                            .state_owners = owners20,
                            .storage_generation = 99,
                            .backing_id = 999,
                            .retained_block_ids = busy_blk});
    ASSERT_FALSE(busy_pub.has_value());
    EXPECT_EQ(busy_pub.error().code, ErrorCode::kBusy);

    // Delayed cancel of fork_a keeps shared blocks pinned until release.
    ra->cancel();
    EXPECT_GE(pool->pin_count(*pub20), 2U);
    exec->release_all_holds();
    EXPECT_EQ(ra->wait().finish_reason, FinishReason::kCancelled);
    EXPECT_EQ(rb->wait().finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(pool->pin_count(*pub20), 0U);

    // Exact hit with retained logits: private destination must NEVER alias the
    // live shared retained-logits slot (including slots 0, 1, 2, 42).
    exec->set_hold_predicate(nullptr);
    const std::size_t mark = exec->observed_submissions().size();
    auto r_logits = (*engine)->generate(exact_msgs, tokenizer::PromptOptions{},
                                        gopts, "logits-scope");
    ASSERT_TRUE(r_logits);
    const auto& lres = r_logits->wait();
    EXPECT_EQ(lres.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(lres.resume_plan.uses_retained_logits);
    EXPECT_EQ(lres.resume_plan.replay_tokens, 0U);
    EXPECT_EQ(lres.resume_plan.retained_logits_slot,
              std::optional<std::uint32_t>(tc.shared_logits_slot));

    bool saw_proj = false;
    const auto obs = exec->observed_submissions();
    for (std::size_t i = mark; i < obs.size(); ++i) {
      for (const auto& row : obs[i].rows) {
        if (row.phase == BatchRowPhase::kProjectAndSample) {
          saw_proj = true;
          EXPECT_TRUE(row.uses_retained_logits);
          EXPECT_EQ(row.base_retained_logits_slot,
                    std::optional<std::uint32_t>(tc.shared_logits_slot));
          if (row.private_retained_logits_slot.has_value()) {
            EXPECT_NE(*row.private_retained_logits_slot, tc.shared_logits_slot);
          }
        }
      }
    }
    EXPECT_TRUE(saw_proj);

    // Evict shared prefix and verify storage recycles cleanly under pressure.
    EXPECT_TRUE(pool->evict_handle(*pub20));
    auto r_after = (*engine)->generate(fork_a, tokenizer::PromptOptions{},
                                       gopts, "fork-scope");
    ASSERT_TRUE(r_after);
    EXPECT_EQ(r_after->wait().finish_reason, FinishReason::kEosToken);
  }

  // Optional retained-logits exhaustion with a planned 1-slot pool: turn
  // completes without overwriting the live prediction, preserves the shared
  // snapshot for the next turn, and recycles slot 0 after eviction.
  {
    TestOnlyExecution::Options opt;
    opt.retained_logits = runtime::RetainedLogitsRequirement{
        .encoding = Encoding::kF16, .alignment = 256, .max_slots = 1};
    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 2;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }
    ASSERT_EQ(assessed.plan->retained_logits_pool().slot_count, 1U);

    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {79, 75, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = assessed.plan.value();
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    std::vector<StateOwnerCheckpoint> exact_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        exact_owners.push_back(make_owner_checkpoint(st, exact_len));
      }
    }
    const auto one_slot_blocks = make_source_blocks(exact_len);
    auto pub0 = pool->publish_shared_prefix(
        "one-slot-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = exact_enc->token_ids,
                            .processed_tokens = exact_len,
                            .has_next_token_logits = true,
                            .retained_logits_slot = 0U,
                            .state_owners = exact_owners,
                            .storage_generation = 1,
                            .retained_block_ids = one_slot_blocks});
    ASSERT_TRUE(pub0);

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    auto r1 = (*engine)->generate(exact_msgs, tokenizer::PromptOptions{}, gopts,
                                  "one-slot-scope");
    ASSERT_TRUE(r1);
    const auto& res1 = r1->wait();
    EXPECT_EQ(res1.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(res1.resume_plan.uses_retained_logits);
    EXPECT_EQ(res1.resume_plan.replay_tokens, 0U);

    // Every dispatched row of Turn 1 must have left
    // private_retained_logits_slot unset (optional exhaustion) while binding
    // physical base slot 0.
    bool saw_base_binding = false;
    for (const auto& s : exec->observed_submissions()) {
      for (const auto& row : s.rows) {
        EXPECT_FALSE(row.private_retained_logits_slot.has_value());
        EXPECT_FALSE(row.private_retained_logits_binding.has_value());
        if (row.phase == BatchRowPhase::kProjectAndSample) {
          ASSERT_TRUE(row.base_retained_logits_binding.has_value());
          EXPECT_EQ(row.base_retained_logits_binding->slot_id, 0U);
          EXPECT_EQ(row.base_retained_logits_binding->buffer_index,
                    assessed.plan->retained_logits_pool().buffer_index);
          EXPECT_EQ(row.base_retained_logits_binding->offset,
                    assessed.plan->retained_logits_pool().offset);
          saw_base_binding = true;
        }
      }
    }
    EXPECT_TRUE(saw_base_binding);

    // Shared snapshot survived intact for Turn 2.
    auto r2 = (*engine)->generate(exact_msgs, tokenizer::PromptOptions{}, gopts,
                                  "one-slot-scope");
    ASSERT_TRUE(r2);
    EXPECT_TRUE(r2->wait().resume_plan.uses_retained_logits);

    // After eviction, slot 0 is recycled to a fresh turn!
    EXPECT_TRUE(pool->evict_handle(*pub0));
    const std::size_t after_evict_mark = exec->observed_submissions().size();
    auto r3 = (*engine)->generate(exact_msgs, tokenizer::PromptOptions{}, gopts,
                                  "one-slot-scope");
    ASSERT_TRUE(r3);
    EXPECT_EQ(r3->wait().finish_reason, FinishReason::kEosToken);
    bool recycled_slot_0 = false;
    const auto obs_after = exec->observed_submissions();
    for (std::size_t i = after_evict_mark; i < obs_after.size(); ++i) {
      for (const auto& row : obs_after[i].rows) {
        if (row.private_retained_logits_slot ==
                std::optional<std::uint32_t>(0U) &&
            row.private_retained_logits_binding.has_value() &&
            row.private_retained_logits_binding->slot_id == 0U) {
          recycled_slot_0 = true;
        }
      }
    }
    EXPECT_TRUE(recycled_slot_0);
  }
}

// ---------------------------------------------------------------------------
// 16. Missing retained-logits slot, sparse-checkpoint backup, and honest
// capability/plan gating never yield zero replay without backed predictions.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     MissingRetainedLogitsSlotAndCapabilityGatingNeverSkipRequiredReplay) {
  SchedulerTestFixture f(256);

  const PromptMessage msg = make_user_msg("missing-slot-and-capability-prompt");
  const auto prompt_ids =
      f.encode_single_user("missing-slot-and-capability-prompt");
  const std::size_t prompt_len = prompt_ids.size();
  ASSERT_GT(prompt_len, 8U);

  std::vector<StateOwnerCheckpoint> full_owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      full_owners.push_back(make_owner_checkpoint(st, prompt_len));
    }
  }

  // Case 1: shared snapshot with has_next_token_logits=true but NO slot ->
  // must back up strictly before prompt_len and dispatch actual prefill.
  {
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 1;
    cfg.max_context_tokens = 256;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    ASSERT_TRUE(pool->publish_shared_prefix(
        "no-slot-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = prompt_ids,
                            .processed_tokens = prompt_len,
                            .has_next_token_logits = true,
                            .retained_logits_slot = std::nullopt,
                            .state_owners = full_owners,
                            .storage_generation = 1}));

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    auto req =
        (*engine)->generate(std::span(&msg, 1), {}, gopts, "no-slot-scope");
    ASSERT_TRUE(req);
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_FALSE(res.resume_plan.uses_retained_logits);
    EXPECT_FALSE(res.resume_plan.retained_logits_slot.has_value());
    EXPECT_EQ(res.resume_plan.resume_position, prompt_len - 1U);
    EXPECT_EQ(res.resume_plan.replay_tokens, 1U);

    bool saw_prefill = false;
    for (const auto& s : exec->observed_submissions()) {
      for (const auto& r : s.rows) {
        if (r.phase == BatchRowPhase::kPrefillChunk) {
          saw_prefill = true;
          EXPECT_EQ(r.start_position, prompt_len - 1U);
          EXPECT_EQ(r.valid_tokens, 1U);
        }
        EXPECT_FALSE(r.uses_retained_logits);
      }
    }
    EXPECT_TRUE(saw_prefill);

    // Also verify private handle without retained_logits_slot backs up cleanly.
    const auto h_priv = pool->store_private(
        (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = prompt_ids,
                            .processed_tokens = prompt_len,
                            .has_next_token_logits = true,
                            .retained_logits_slot = std::nullopt,
                            .state_owners = full_owners,
                            .storage_generation = 2});
    if (!h_priv.has_value()) {
      GTEST_FAIL() << "expected private handle";
    }
    const auto sel = pool->select_and_pin(SequenceCachePool::SelectOptions{
        .prompt_tokens = prompt_ids,
        .expected_identity = &(*engine)->execution_identity(),
        .private_handle_id = *h_priv,
        .allow_retained_logits = true});
    EXPECT_FALSE(sel.plan.uses_retained_logits);
    EXPECT_FALSE(sel.plan.retained_logits_slot.has_value());
    EXPECT_EQ(sel.plan.resume_position, prompt_len - 1U);
    EXPECT_EQ(sel.plan.replay_tokens, 1U);
  }

  // Case 2: Sparse checkpoint model (Qwen4) with missing retained_logits_slot
  // must back up to the latest joint sparse checkpoint strictly < prompt_len
  // (replaying multiple tokens!).
  {
    auto q4 = models::AdapterRegistry::default_adapters().resolve(
        testing::qwen4_full_schedule_description());
    ASSERT_TRUE(q4);
    const auto q4_layout = runtime::compile_prepared_state_layout(*q4);
    SequenceCachePool q4_pool(
        SequenceCachePool::Config{.max_entries = 8,
                                  .max_tokens_per_entry = 64,
                                  .max_state_owners = q4_layout.owners.size(),
                                  .max_checkpoints_per_owner = 8,
                                  .state_layout = q4_layout});
    SequenceExecutionIdentity q4_id;
    q4_id.artifact_id.hex = "q4-art";

    const std::vector<std::uint32_t> toks(20, 42U);
    const std::array<std::uint64_t, 2> sparse_cps = {12ULL, 20ULL};
    std::vector<StateOwnerCheckpoint> q4_owners;
    q4_owners.reserve(q4_layout.owners.size());
    for (const auto& o : q4_layout.owners) {
      q4_owners.push_back(StateOwnerCheckpoint{
          .state_id = o.primary_state_id,
          .processed_position = 20ULL,
          .checkpoint_positions =
              (o.restore_rule == runtime::StateRestoreRule::kSparseCheckpoint)
                  ? std::span<const std::uint64_t>(sparse_cps)
                  : std::span<const std::uint64_t>{}});
    }
    ASSERT_TRUE(q4_pool.publish_shared_prefix(
        "q4-sparse", q4_id,
        SequenceCacheUpdate{.cached_tokens = toks,
                            .processed_tokens = 20ULL,
                            .has_next_token_logits = true,
                            .retained_logits_slot = std::nullopt,
                            .state_owners = q4_owners,
                            .storage_generation = 1}));
    const auto sel = q4_pool.select_and_pin(
        SequenceCachePool::SelectOptions{.prompt_tokens = toks,
                                         .expected_identity = &q4_id,
                                         .sharing_scope = "q4-sparse",
                                         .allow_retained_logits = true});
    EXPECT_FALSE(sel.plan.uses_retained_logits);
    EXPECT_EQ(sel.plan.resume_position, 12U);
    EXPECT_EQ(sel.plan.replay_tokens, 8U);
  }

  // Case 3: Honest backend capability & unbudgeted-plan gating (table-driven).
  struct CapCase {
    const char* name;
    bool supports_retained_logits;
    bool supports_block_table_state;
    bool plan_has_logits_pool;
    bool expect_uses_logits;
    std::size_t expect_resume_pos;
  };
  const std::array<CapCase, 4> kCapCases = {{
      {.name = "backed_and_supported_exact_hit",
       .supports_retained_logits = true,
       .supports_block_table_state = true,
       .plan_has_logits_pool = true,
       .expect_uses_logits = true,
       .expect_resume_pos = prompt_len},
      {.name = "backend_disables_retained_logits",
       .supports_retained_logits = false,
       .supports_block_table_state = true,
       .plan_has_logits_pool = true,
       .expect_uses_logits = false,
       .expect_resume_pos = prompt_len - 1U},
      {.name = "plan_omits_retained_logits_pool",
       .supports_retained_logits = true,
       .supports_block_table_state = true,
       .plan_has_logits_pool = false,
       .expect_uses_logits = false,
       .expect_resume_pos = prompt_len - 1U},
      {.name = "backend_disables_block_table_state",
       .supports_retained_logits = false,
       .supports_block_table_state = false,
       .plan_has_logits_pool = false,
       .expect_uses_logits = false,
       .expect_resume_pos = 0U},
  }};

  for (const CapCase& cc : kCapCases) {
    SCOPED_TRACE(cc.name);
    TestOnlyExecution::Options opt;
    if (cc.plan_has_logits_pool) {
      opt.retained_logits = runtime::RetainedLogitsRequirement{
          .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
    }
    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 1;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }

    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.supports_retained_logits =
                                 cc.supports_retained_logits,
                             .supports_block_table_state =
                                 cc.supports_block_table_state},
            .default_tokens = {65, 66, 67, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = assessed.plan.value();
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    const auto cap_source_blocks = make_source_blocks(prompt_len);
    ASSERT_TRUE(pool->publish_shared_prefix(
        "cap-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = prompt_ids,
                            .processed_tokens = prompt_len,
                            .has_next_token_logits = true,
                            .retained_logits_slot = 0U,
                            .state_owners = full_owners,
                            .storage_generation = 7,
                            .retained_block_ids = cap_source_blocks}));

    // Verify new turn's own stop/max_output_tokens limit applies even on
    // zero-replay exact hits!
    GenerationOptions gopts;
    gopts.max_output_tokens = 2;
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts, "cap-scope");
    ASSERT_TRUE(req);
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kTokenLimit);
    EXPECT_EQ(res.assistant_text, "AB");
    EXPECT_EQ(res.resume_plan.uses_retained_logits, cc.expect_uses_logits);
    EXPECT_EQ(res.resume_plan.resume_position, cc.expect_resume_pos);
    EXPECT_EQ(res.resume_plan.replay_tokens, prompt_len - cc.expect_resume_pos);

    if (cc.expect_resume_pos > 0) {
      const std::size_t expected_full_blocks = cc.expect_resume_pos / 16U;
      const std::uint32_t expected_tail_rows =
          static_cast<std::uint32_t>(cc.expect_resume_pos % 16U);
      const std::size_t expected_source_blocks =
          expected_full_blocks + (expected_tail_rows > 0 ? 1U : 0U);
      bool saw_first_row = false;
      for (const auto& s : exec->observed_submissions()) {
        if (s.rows.empty()) continue;
        const auto& row = s.rows[0];
        if ((cc.expect_uses_logits &&
             row.phase == BatchRowPhase::kProjectAndSample) ||
            (!cc.expect_uses_logits &&
             row.phase == BatchRowPhase::kPrefillChunk)) {
          saw_first_row = true;
          ASSERT_EQ(row.read_prefix_blocks.size(), expected_full_blocks);
          for (std::size_t b = 0; b < expected_full_blocks; ++b) {
            EXPECT_EQ(row.read_prefix_blocks[b], cap_source_blocks[b]);
          }
          for (const std::uint32_t wb : row.write_blocks) {
            for (std::size_t b = 0; b < expected_source_blocks; ++b) {
              EXPECT_NE(wb, cap_source_blocks[b]);
            }
          }
          if (expected_tail_rows > 0) {
            ASSERT_FALSE(row.write_blocks.empty());
            ASSERT_EQ(row.pending_copies.size(), 1U);
            EXPECT_EQ(row.pending_copies[0].kind,
                      BatchStateCopy::Kind::kPartialKvBlock);
            EXPECT_EQ(row.pending_copies[0].src_block_or_slot,
                      cap_source_blocks[expected_full_blocks]);
            EXPECT_EQ(row.pending_copies[0].dst_block_or_slot,
                      row.write_blocks[0]);
            EXPECT_EQ(row.pending_copies[0].valid_rows, expected_tail_rows);
          } else {
            EXPECT_TRUE(row.pending_copies.empty());
          }
          break;
        }
      }
      EXPECT_TRUE(saw_first_row);
    }
  }

  // Case 4: Planned paged executor with full-history KV must reject missing,
  // short (missing partial tail), or out-of-range source blocks before resume:
  // fall back to another feasible candidate or cold replay (never substitute
  // writable blocks for missing history or queue permanently), while
  // respecting non-full-history (sliding-window / fixed-state) planned owners.
  {
    ASSERT_NE(prompt_len % 16U, 0U)
        << "prompt must have a non-empty partial tail block";
    const std::size_t full_blocks = prompt_len / 16U;

    TestOnlyExecution::Options opt;
    opt.retained_logits = runtime::RetainedLogitsRequirement{
        .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
    ExecutionRegistry reg;
    reg.add(std::make_shared<TestOnlyExecution>(opt));
    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = 1;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 64;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "expected assessed LoadPlan";
    }

    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
    auto pool = std::make_shared<SequenceCachePool>(16);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = assessed.plan.value();
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 2;

    const auto short_no_tail = make_source_blocks(full_blocks * 16U);
    auto out_of_range = make_source_blocks(prompt_len);
    out_of_range.back() = 9999U;
    struct InvalidSource {
      std::string_view scope;
      std::span<const std::uint32_t> blocks;
      std::optional<std::uint32_t> logits;
    };
    const std::array<InvalidSource, 3> sources{{
        {"missing-blocks", {}, 0U},
        {"missing-tail", short_no_tail, 1U},
        {"out-of-range", out_of_range, std::nullopt},
    }};
    for (const auto& source : sources) {
      SCOPED_TRACE(std::string(source.scope));
      ASSERT_TRUE(pool->publish_shared_prefix(
          source.scope, (*engine)->execution_identity(),
          SequenceCacheUpdate{
              .cached_tokens = prompt_ids,
              .processed_tokens = prompt_len,
              .has_next_token_logits = source.logits.has_value(),
              .retained_logits_slot = source.logits,
              .state_owners = full_owners,
              .storage_generation = 10,
              .retained_block_ids = source.blocks}));
      const auto mark = exec->observed_submissions().size();
      auto req =
          (*engine)->generate(std::span(&msg, 1), {}, gopts, source.scope);
      ASSERT_TRUE(req);
      const auto& res = req->wait();
      EXPECT_EQ(res.finish_reason, FinishReason::kTokenLimit);
      EXPECT_TRUE(res.resume_plan.full_recompute);
      EXPECT_FALSE(res.resume_plan.uses_retained_logits);
      EXPECT_EQ(res.resume_plan.resume_position, 0U);
      EXPECT_EQ(res.resume_plan.replay_tokens, prompt_len);
      const auto obs = exec->observed_submissions();
      const auto by_turn = collect_prefill_tokens_from(obs, mark);
      EXPECT_TRUE(find_turn_by_tokens(by_turn, prompt_ids).has_value());
      for (std::size_t i = mark; i < obs.size(); ++i) {
        for (const auto& row : obs[i].rows) {
          EXPECT_TRUE(row.read_prefix_blocks.empty());
          EXPECT_TRUE(row.pending_copies.empty());
        }
      }
    }

    // Short winning candidate + feasible shorter candidate in same scope ->
    // falls back to the feasible candidate with verified read bindings & CoW.
    constexpr std::size_t kFeasibleLen = 20U;
    std::vector<StateOwnerCheckpoint> feasible_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        feasible_owners.push_back(make_owner_checkpoint(st, kFeasibleLen));
      }
    }
    const std::array<std::uint32_t, 2> feasible_blocks = {4U, 5U};
    auto pub_feasible = pool->publish_shared_prefix(
        "planned-fallback-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{
            .cached_tokens = std::span(prompt_ids.data(), kFeasibleLen),
            .processed_tokens = kFeasibleLen,
            .has_next_token_logits = false,
            .state_owners = feasible_owners,
            .storage_generation = 13,
            .backing_id = 300,
            .retained_block_ids = feasible_blocks});
    ASSERT_TRUE(pub_feasible);
    ASSERT_TRUE(pool->publish_shared_prefix(
        "planned-fallback-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = prompt_ids,
                            .processed_tokens = prompt_len,
                            .has_next_token_logits = true,
                            .retained_logits_slot = 2U,
                            .state_owners = full_owners,
                            .storage_generation = 14,
                            .retained_block_ids = short_no_tail}));
    {
      const std::size_t mark = exec->observed_submissions().size();
      auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts,
                                     "planned-fallback-scope");
      ASSERT_TRUE(req);
      const auto& res = req->wait();
      EXPECT_EQ(res.finish_reason, FinishReason::kTokenLimit);
      EXPECT_FALSE(res.resume_plan.full_recompute);
      EXPECT_TRUE(res.resume_plan.shared_prefix_hit);
      EXPECT_EQ(res.resume_plan.source_handle_id, *pub_feasible);
      EXPECT_EQ(res.resume_plan.resume_position, kFeasibleLen);
      EXPECT_EQ(res.resume_plan.replay_tokens, prompt_len - kFeasibleLen);

      bool saw_fallback_prefill = false;
      const auto obs = exec->observed_submissions();
      for (std::size_t i = mark; i < obs.size(); ++i) {
        for (const auto& r : obs[i].rows) {
          if (r.phase == BatchRowPhase::kPrefillChunk &&
              r.start_position == kFeasibleLen) {
            saw_fallback_prefill = true;
            ASSERT_EQ(r.read_prefix_blocks.size(), 1U);
            EXPECT_EQ(r.read_prefix_blocks[0], 4U);
            ASSERT_FALSE(r.write_blocks.empty());
            for (const std::uint32_t wb : r.write_blocks) {
              EXPECT_NE(wb, 4U);
              EXPECT_NE(wb, 5U);
            }
            ASSERT_EQ(r.pending_copies.size(), 1U);
            EXPECT_EQ(r.pending_copies[0].kind,
                      BatchStateCopy::Kind::kPartialKvBlock);
            EXPECT_EQ(r.pending_copies[0].src_block_or_slot, 5U);
            EXPECT_EQ(r.pending_copies[0].dst_block_or_slot, r.write_blocks[0]);
            EXPECT_EQ(r.pending_copies[0].valid_rows, 4U);
          }
        }
      }
      EXPECT_TRUE(saw_fallback_prefill);
    }

    // Planned fixed-only owners (no full-history KV) still resume cleanly
    // at saved sparse checkpoints without requiring KV source blocks.
    {
      ResolvedModel fixed_model = f.model;
      for (auto& st : fixed_model.state) {
        st.role = models::StateRole::kRecurrentMatrix;
        st.geometry = models::FixedTensorState{
            .shape = {4, 4}, .preferred_encoding = Encoding::kF16};
        st.alias_of_state = std::nullopt;
      }
      auto fixed_assessed = runtime::assess(fixed_model, f.device, reg, ws,
                                            ledger, f.tokenizer->resources());
      ASSERT_EQ(fixed_assessed.status, runtime::Assessment::Status::kEligible);
      if (!fixed_assessed.plan.has_value()) {
        GTEST_FAIL() << "expected assessed fixed-only LoadPlan";
      }

      auto fixed_exec = std::make_shared<ScriptedBatchExecutor>(
          ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
      auto fixed_pool = std::make_shared<SequenceCachePool>(8);
      EngineConfig fcfg;
      fcfg.model = fixed_model;
      fcfg.tokenizer = f.tokenizer;
      fcfg.load_plan = *fixed_assessed.plan;
      fcfg.cache_pool = fixed_pool;
      fcfg.batch_executor = fixed_exec;
      auto fixed_eng = InferenceEngine::create(std::move(fcfg));
      ASSERT_TRUE(fixed_eng) << fixed_eng.error().detail;

      const std::array<std::uint64_t, 1> cps = {20ULL};
      std::vector<StateOwnerCheckpoint> fixed_owners;
      fixed_owners.reserve(fixed_model.state.size());
      for (const auto& st : fixed_model.state) {
        fixed_owners.push_back(
            StateOwnerCheckpoint{.state_id = st.id,
                                 .processed_position = prompt_len,
                                 .checkpoint_positions = cps});
      }
      ASSERT_TRUE(fixed_pool->publish_shared_prefix(
          "fixed-only-scope", (*fixed_eng)->execution_identity(),
          SequenceCacheUpdate{.cached_tokens = prompt_ids,
                              .processed_tokens = prompt_len,
                              .has_next_token_logits = false,
                              .state_owners = fixed_owners,
                              .storage_generation = 1,
                              .backing_id = 400}));
      auto freq =
          (*fixed_eng)
              ->generate(std::span(&msg, 1), {}, gopts, "fixed-only-scope");
      ASSERT_TRUE(freq);
      const auto& fres = freq->wait();
      EXPECT_EQ(fres.finish_reason, FinishReason::kEosToken);
      EXPECT_FALSE(fres.resume_plan.full_recompute);
      EXPECT_EQ(fres.resume_plan.resume_position, 20U);
      bool saw_fixed_copy = false;
      for (const auto& s : fixed_exec->observed_submissions()) {
        for (const auto& r : s.rows) {
          for (const auto& c : r.pending_copies) {
            if (c.kind == BatchStateCopy::Kind::kFixedCheckpoint) {
              saw_fixed_copy = true;
            }
          }
        }
      }
      EXPECT_TRUE(saw_fixed_copy);
    }

    // Planned sliding-window KV still needs a source for the retained window.
    {
      ResolvedModel sliding_model = f.model;
      for (auto& st : sliding_model.state) {
        st.geometry = models::SlidingWindowKvState{.key_value_heads = 2,
                                                   .key_dimension = 16,
                                                   .value_dimension = 16,
                                                   .window_tokens = 48};
        st.alias_of_state = std::nullopt;
      }
      WorkloadSettings sws = ws;
      sws.worker_limit = 2;
      auto slide_assessed = runtime::assess(sliding_model, f.device, reg, sws,
                                            ledger, f.tokenizer->resources());
      ASSERT_EQ(slide_assessed.status, runtime::Assessment::Status::kEligible);
      if (!slide_assessed.plan.has_value()) {
        GTEST_FAIL() << "expected assessed sliding-only LoadPlan";
      }

      auto slide_exec = std::make_shared<ScriptedBatchExecutor>(
          ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
      auto slide_pool = std::make_shared<SequenceCachePool>(8);
      EngineConfig scfg;
      scfg.model = sliding_model;
      scfg.tokenizer = f.tokenizer;
      scfg.load_plan = *slide_assessed.plan;
      scfg.cache_pool = slide_pool;
      scfg.batch_executor = slide_exec;
      auto slide_eng = InferenceEngine::create(std::move(scfg));
      ASSERT_TRUE(slide_eng) << slide_eng.error().detail;

      const std::uint64_t earliest =
          prompt_len > 49U ? (prompt_len - 49U) : 0ULL;
      std::vector<StateOwnerCheckpoint> slide_owners;
      slide_owners.reserve(sliding_model.state.size());
      for (const auto& st : sliding_model.state) {
        slide_owners.push_back(
            StateOwnerCheckpoint{.state_id = st.id,
                                 .processed_position = prompt_len,
                                 .earliest_retained_position = earliest});
      }
      for (const bool backed : {false, true}) {
        const std::string scope = backed ? "window" : "missing-window";
        SCOPED_TRACE(scope);
        const auto blocks = make_source_blocks(backed ? prompt_len : 0U);
        ASSERT_TRUE(slide_pool->publish_shared_prefix(
            scope, (*slide_eng)->execution_identity(),
            SequenceCacheUpdate{.cached_tokens = prompt_ids,
                                .processed_tokens = prompt_len,
                                .has_next_token_logits = false,
                                .state_owners = slide_owners,
                                .storage_generation = 1,
                                .retained_block_ids = blocks}));
        auto sreq =
            (*slide_eng)->generate(std::span(&msg, 1), {}, gopts, scope);
        ASSERT_TRUE(sreq);
        const auto& sres = sreq->wait();
        EXPECT_EQ(sres.finish_reason, FinishReason::kEosToken);
        EXPECT_EQ(sres.resume_plan.full_recompute, !backed);
        EXPECT_EQ(sres.resume_plan.resume_position,
                  backed ? prompt_len - 1U : 0U);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 16b. Retained-logits confirmation on projection and decode requires both
// reserved and explicitly returned slots equal with state_confirmed and
// has_next_token_logits; optional retention failures never fail the turn or
// keep an earlier row's prediction, while valid matching reuse is preserved.
// ---------------------------------------------------------------------------
TEST(
    SchedulerContractTest,
    RetainedLogitsConfirmationRequiresMatchingExplicitSlotOnProjectionAndDecode) {
  SchedulerTestFixture f(256);

  enum class ReturnMode : std::uint8_t {
    kMatching,
    kMissing,
    kMismatched,
    kUnconfirmedState,
  };
  struct Case {
    const char* name;
    BatchRowPhase target_phase;
    ReturnMode mode;
    bool expect_retained_logits;
    bool expect_private_handle;
  };
  constexpr std::array<Case, 8> kCases = {{
      {.name = "projection_matching_slot",
       .target_phase = BatchRowPhase::kProjectAndSample,
       .mode = ReturnMode::kMatching,
       .expect_retained_logits = true,
       .expect_private_handle = true},
      {.name = "projection_missing_slot",
       .target_phase = BatchRowPhase::kProjectAndSample,
       .mode = ReturnMode::kMissing,
       .expect_retained_logits = false,
       .expect_private_handle = true},
      {.name = "projection_mismatched_slot",
       .target_phase = BatchRowPhase::kProjectAndSample,
       .mode = ReturnMode::kMismatched,
       .expect_retained_logits = false,
       .expect_private_handle = true},
      {.name = "projection_unconfirmed_state",
       .target_phase = BatchRowPhase::kProjectAndSample,
       .mode = ReturnMode::kUnconfirmedState,
       .expect_retained_logits = false,
       .expect_private_handle = true},
      {.name = "decode_matching_slot",
       .target_phase = BatchRowPhase::kDecodeStep,
       .mode = ReturnMode::kMatching,
       .expect_retained_logits = true,
       .expect_private_handle = true},
      {.name = "decode_missing_slot_clears_earlier_projection",
       .target_phase = BatchRowPhase::kDecodeStep,
       .mode = ReturnMode::kMissing,
       .expect_retained_logits = false,
       .expect_private_handle = true},
      {.name = "decode_mismatched_slot_clears_earlier_projection",
       .target_phase = BatchRowPhase::kDecodeStep,
       .mode = ReturnMode::kMismatched,
       .expect_retained_logits = false,
       .expect_private_handle = true},
      {.name = "decode_unconfirmed_state_clears_earlier_projection",
       .target_phase = BatchRowPhase::kDecodeStep,
       .mode = ReturnMode::kUnconfirmedState,
       .expect_retained_logits = false,
       .expect_private_handle = false},
  }};

  TestOnlyExecution::Options plan_opt;
  plan_opt.retained_logits = runtime::RetainedLogitsRequirement{
      .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
  ExecutionRegistry reg;
  reg.add(std::make_shared<TestOnlyExecution>(plan_opt));
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                  f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "expected a load plan with persistent predictions";
  }

  for (const Case& tc : kCases) {
    SCOPED_TRACE(tc.name);
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .default_tokens = {65, 66, 258},
            .report_next_token_logits_on_decode = true});
    std::atomic<bool> saw_target_phase{false};
    std::optional<std::uint32_t> observed_reserved_slot;
    std::mutex slot_mu;
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);
    exec->set_outcome_hook([&](const ObservedSubmission& obs,
                               std::size_t row_idx, BatchRowOutcome& out) {
      const ObservedBatchRow& r = obs.rows[row_idx];
      if (r.phase != tc.target_phase) {
        return;
      }
      saw_target_phase.store(true, std::memory_order_release);
      {
        const std::scoped_lock lk(slot_mu);
        observed_reserved_slot = r.private_retained_logits_slot;
      }
      out.has_next_token_logits = true;
      switch (tc.mode) {
        case ReturnMode::kMatching:
          out.retained_logits_slot = r.private_retained_logits_slot;
          break;
        case ReturnMode::kMissing:
          out.retained_logits_slot = std::nullopt;
          break;
        case ReturnMode::kMismatched:
          out.retained_logits_slot =
              r.private_retained_logits_slot.value_or(0U) + 1U;
          break;
        case ReturnMode::kUnconfirmedState:
          out.state_confirmed = false;
          out.retained_logits_slot = r.private_retained_logits_slot;
          break;
      }
    });

    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = assessed.plan.value();
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto opened = (*engine)->open_session({});
    ASSERT_TRUE(opened) << opened.error().detail;
    auto sess = *opened;
    GenerationOptions gopts;
    gopts.max_output_tokens =
        (tc.target_phase == BatchRowPhase::kProjectAndSample) ? 1U : 4U;

    auto r1 = sess->submit(make_user_msg("retained-logits-turn-one"), gopts);
    ASSERT_TRUE(r1) << r1.error().detail;
    const auto& res1 = r1->wait();
    EXPECT_TRUE(saw_target_phase.load(std::memory_order_acquire));
    EXPECT_FALSE(res1.has_error);
    EXPECT_TRUE(res1.turn_committed);
    if (tc.target_phase == BatchRowPhase::kProjectAndSample) {
      EXPECT_EQ(res1.finish_reason, FinishReason::kTokenLimit);
      EXPECT_EQ(res1.assistant_text, "A");
    } else {
      EXPECT_EQ(res1.finish_reason, FinishReason::kEosToken);
      EXPECT_EQ(res1.assistant_text, "AB");
    }

    const auto hid = sess->cache_handle_id();
    ASSERT_EQ(hid.has_value(), tc.expect_private_handle);
    if (hid.has_value()) {
      auto lease = pool->pin(*hid);
      ASSERT_TRUE(lease);
      std::optional<std::uint32_t> reserved_slot;
      {
        const std::scoped_lock lk(slot_mu);
        reserved_slot = observed_reserved_slot;
      }
      ASSERT_TRUE(reserved_slot.has_value());
      EXPECT_EQ(lease->has_next_token_logits, tc.expect_retained_logits);
      if (tc.expect_retained_logits) {
        EXPECT_EQ(lease->retained_logits_slot, reserved_slot);
      } else {
        EXPECT_FALSE(lease->retained_logits_slot.has_value());
      }

      const auto cached_len = static_cast<std::size_t>(lease->processed_tokens);
      ASSERT_GT(cached_len, 1U);
      const auto exact_sel =
          pool->select_and_pin(SequenceCachePool::SelectOptions{
              .prompt_tokens = lease->cached_tokens.first(cached_len),
              .expected_identity = &(*engine)->execution_identity(),
              .private_handle_id = *hid,
              .allow_retained_logits = true});
      EXPECT_EQ(exact_sel.plan.uses_retained_logits, tc.expect_retained_logits);
      if (tc.expect_retained_logits) {
        EXPECT_EQ(exact_sel.plan.retained_logits_slot, reserved_slot);
        EXPECT_EQ(exact_sel.plan.resume_position, cached_len);
        EXPECT_EQ(exact_sel.plan.replay_tokens, 0U);
      } else {
        EXPECT_FALSE(exact_sel.plan.retained_logits_slot.has_value());
        EXPECT_EQ(exact_sel.plan.resume_position, cached_len - 1U);
        EXPECT_EQ(exact_sel.plan.replay_tokens, 1U);
      }
    }

    // Preserve valid private KV reuse on follow-up Turn 2 whenever Turn 1
    // committed confirmed private state (even when optional retained-logits
    // confirmation did not succeed), and replay cleanly when state was
    // unconfirmed.
    exec->set_outcome_hook(nullptr);
    auto r2 = sess->submit(make_user_msg("retained-logits-turn-two"), gopts);
    ASSERT_TRUE(r2) << r2.error().detail;
    const auto& res2 = r2->wait();
    EXPECT_TRUE(res2.turn_committed);
    EXPECT_EQ(res2.resume_plan.full_recompute, !tc.expect_private_handle);
    if (tc.expect_private_handle) {
      EXPECT_GT(res2.resume_plan.resume_position, 0U);
    } else {
      EXPECT_EQ(res2.resume_plan.resume_position, 0U);
    }
  }
}

// ---------------------------------------------------------------------------
// 17. Actual queued retry after failed sequence-capacity reservation with a
// free worker available: oldest candidate fails post-selection reservation,
// smaller later turn bypasses it (barrier), old candidate is unpinned/evicted
// and replaced by a better authorized match, and unchanged-scope retry reuses
// the saved live generation directly.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     ActualQueuedRetryAfterFailedReservationBypassEvictionAndStableScope) {
  SchedulerTestFixture f(256);

  const std::string wait_text = "queued-retry-shared-prefix-prompt-long";
  const auto wait_ids = f.encode_single_user(wait_text);
  const std::size_t wait_len = wait_ids.size();
  ASSERT_GT(wait_len, 16U);

  const PromptMessage hold_msg = make_user_msg("hold-worker-0");
  const PromptMessage wait_msg = make_user_msg(wait_text);
  const PromptMessage bypass_msg = make_user_msg("tiny-bypass");
  const PromptMessage cancel_msg = make_user_msg("cancel-queued");

  const std::size_t hold_len = f.encode_single_user("hold-worker-0").size();
  const std::size_t bypass_len = f.encode_single_user("tiny-bypass").size();

  auto run_retry_case = [&](bool mutate_scope) {
    SCOPED_TRACE(mutate_scope ? "changed_scope_evict_republish"
                              : "unchanged_scope_direct_retry");
    auto exec =
        std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
            .capabilities = {.max_in_flight_submissions = 4},
            .default_tokens = {79, 75, 258}});
    ScriptedBatchExecutor::ReleaseGuard rg(*exec);
    auto pool = std::make_shared<SequenceCachePool>(8);

    // Budget chosen so:
    //  - Worker 0 holds `hold_len + 120` tokens.
    //  - Worker 1 is FREE!
    //  - Oldest waiter (`wait_msg`, max_output_tokens=100) runs selection
    //    against `pub_old` (8 tokens), needs `8 + (wait_len - 8) + 100 >
    //    remaining`, so it FAILS reservation AFTER selection and stays queued.
    //  - Smaller `bypass_msg` (max_output_tokens=0) fits in remaining budget,
    //    bypasses onto FREE worker 1, and completes — deterministic barrier
    //    proving `wait_msg` already ran selection and dropped its pin!
    constexpr std::uint32_t kHoldOut = 120;
    constexpr std::uint32_t kWaitOut = 100;
    const std::uint64_t hold_need = hold_len + kHoldOut;
    const std::uint64_t budget = hold_need + bypass_len + 16ULL;
    ASSERT_GT(hold_need + wait_len + kWaitOut, budget);
    ASSERT_LE(wait_len + kWaitOut, budget);

    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.worker_limit = 2;
    cfg.max_context_tokens = 256;
    cfg.max_active_sequence_tokens = budget;
    cfg.max_in_flight_requests = 6;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    std::vector<StateOwnerCheckpoint> old_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        old_owners.push_back(make_owner_checkpoint(st, 8));
      }
    }
    auto pub_old = pool->publish_shared_prefix(
        "retry-scope", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = std::span(wait_ids.data(), 8),
                            .processed_tokens = 8,
                            .has_next_token_logits = false,
                            .state_owners = old_owners,
                            .storage_generation = 10,
                            .backing_id = 100});
    ASSERT_TRUE(pub_old);

    // Hold ONLY Turn A's projection on worker 0; worker 1 stays free!
    std::atomic<bool> held_a{false};
    exec->set_hold_predicate([&](const ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kProjectAndSample &&
             !held_a.exchange(true);
    });

    GenerationOptions hold_opts;
    hold_opts.max_output_tokens = kHoldOut;
    auto req_a = (*engine)->generate(std::span(&hold_msg, 1), {}, hold_opts);
    ASSERT_TRUE(req_a) << req_a.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));
    EXPECT_EQ((*engine)->active_workers(), 1U);

    // Enqueue Turn B (oldest waiter): worker 1 is free, so admission runs
    // selection on `retry-scope` (finding `pub_old`), fails token reservation,
    // releases its provisional pin, and leaves Turn B queued.
    GenerationOptions wait_opts;
    wait_opts.max_output_tokens = kWaitOut;
    auto req_b = (*engine)->generate(std::span(&wait_msg, 1), {}, wait_opts,
                                     "retry-scope");
    ASSERT_TRUE(req_b) << req_b.error().detail;

    // Enqueue smaller Turn C: bypasses Turn B onto FREE worker 1 and completes
    // cleanly while Turn A is still held — proving Turn B already attempted
    // admission and failed reservation!
    GenerationOptions bypass_opts;
    bypass_opts.max_output_tokens = 0;
    auto req_c =
        (*engine)->generate(std::span(&bypass_msg, 1), {}, bypass_opts);
    ASSERT_TRUE(req_c) << req_c.error().detail;
    EXPECT_EQ(req_c->wait().finish_reason, FinishReason::kTokenLimit);

    // Also enqueue and immediately cancel a queued request while waiting.
    auto req_canc = (*engine)->generate(std::span(&cancel_msg, 1), {},
                                        wait_opts, "retry-scope");
    ASSERT_TRUE(req_canc);
    req_canc->cancel();
    EXPECT_EQ(req_canc->wait().finish_reason, FinishReason::kCancelled);

    std::uint64_t expected_handle = *pub_old;
    std::size_t expected_resume = 8U;
    bool expected_logits = false;
    if (mutate_scope) {
      // Prove Turn B holds NO cache pin while queued by evicting `pub_old`,
      // then reuse storage to publish a better authorized match in the same
      // scope!
      EXPECT_TRUE(pool->evict_handle(*pub_old));
      EXPECT_FALSE(pool->is_live(*pub_old));

      std::vector<StateOwnerCheckpoint> new_owners;
      for (const auto& st : f.model.state) {
        if (!st.alias_of_state.has_value()) {
          new_owners.push_back(make_owner_checkpoint(st, wait_len));
        }
      }
      auto pub_new = pool->publish_shared_prefix(
          "retry-scope", (*engine)->execution_identity(),
          SequenceCacheUpdate{.cached_tokens = wait_ids,
                              .processed_tokens = wait_len,
                              .has_next_token_logits = true,
                              .retained_logits_slot = 3U,
                              .state_owners = new_owners,
                              .storage_generation = 20,
                              .backing_id = 200});
      ASSERT_TRUE(pub_new);
      expected_handle = *pub_new;
      expected_resume = wait_len;
      expected_logits = true;
    } else {
      // Unchanged scope: `pub_old` stays live and unpinned while waiting.
      EXPECT_TRUE(pool->is_live(*pub_old));
      EXPECT_EQ(pool->pin_count(*pub_old), 0U);
    }

    // Restore capacity by releasing Turn A; Turn B retries and completes!
    exec->release_all_holds();
    EXPECT_EQ(req_a->wait().finish_reason, FinishReason::kEosToken);

    const auto& res_b = req_b->wait();
    EXPECT_EQ(res_b.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res_b.assistant_text, "OK");
    EXPECT_TRUE(res_b.resume_plan.shared_prefix_hit);
    EXPECT_EQ(res_b.resume_plan.source_handle_id, expected_handle);
    EXPECT_EQ(res_b.resume_plan.resume_position, expected_resume);
    EXPECT_EQ(res_b.resume_plan.replay_tokens, wait_len - expected_resume);
    EXPECT_EQ(res_b.resume_plan.uses_retained_logits, expected_logits);
  };

  run_retry_case(/*mutate_scope=*/true);
  run_retry_case(/*mutate_scope=*/false);
}

// ---------------------------------------------------------------------------
// 18. Qwen3 exclusive tail in-place growth on an unshared private handle vs
// shared partial-tail copy-on-write (4 valid rows copied, disjoint pages).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     Qwen3ExclusiveTailInPlaceGrowthVsSharedForkCopyOnWrite) {
  SchedulerTestFixture f(256);

  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>());
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  ws.extra_paged_cache_pages = 32;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                  f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    FAIL() << "expected eligible assessment plan";
    return;
  }

  auto exec = std::make_shared<ScriptedBatchExecutor>(
      ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
  auto pool = std::make_shared<SequenceCachePool>(8);
  if (!assessed.plan.has_value()) {
    FAIL() << "expected eligible assessed plan";
  }
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // Turn 1: private session produces a non-page-aligned token length.
  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess) << sess.error().detail;
  GenerationOptions gopts;
  gopts.max_output_tokens = 4;
  auto r1 = (*sess)->submit(make_user_msg("hello-tail-012345"), gopts);
  ASSERT_TRUE(r1) << r1.error().detail;
  const auto& res1 = r1->wait();
  ASSERT_TRUE(res1.turn_committed);
  const std::optional<std::uint64_t> h1_opt = (*sess)->cache_handle_id();
  if (!h1_opt.has_value()) {
    FAIL() << "expected session cache handle id";
    return;
  }
  const std::uint64_t h1 = *h1_opt;
  auto lease1 = pool->pin(h1);
  ASSERT_TRUE(lease1);
  const std::size_t pos1 =
      static_cast<std::size_t>(lease1.handle().processed_tokens);
  const std::vector<std::uint32_t> pages1(
      lease1.handle().retained_block_ids.begin(),
      lease1.handle().retained_block_ids.end());
  ASSERT_GT(pos1, 16U);
  ASSERT_NE(pos1 % 16U, 0U);
  ASSERT_GE(pages1.size(), 2U);
  const std::uint32_t tail_page_1 = pages1.back();
  lease1 = SequenceCachePool::Lease{};

  // Turn 2 on the SAME unshared private session: must grow into `tail_page_1`
  // IN PLACE (`exclusive_tail_in_place == true`, zero `kPartialKvBlock` copy!).
  const std::size_t mark2 = exec->observed_submissions().size();
  auto r2 = (*sess)->submit(make_user_msg("follow-up-exclusive"), gopts);
  ASSERT_TRUE(r2) << r2.error().detail;
  const auto& res2 = r2->wait();
  ASSERT_TRUE(res2.turn_committed);
  EXPECT_EQ(res2.resume_plan.resume_position, pos1);

  bool saw_exclusive_in_place = false;
  const auto obs2 = exec->observed_submissions();
  for (std::size_t i = mark2; i < obs2.size(); ++i) {
    for (const auto& row : obs2[i].rows) {
      if (row.phase == BatchRowPhase::kPrefillChunk) {
        saw_exclusive_in_place = true;
        ASSERT_FALSE(row.physical_groups.empty());
        EXPECT_TRUE(row.physical_groups[0].exclusive_tail_in_place);
        ASSERT_FALSE(row.write_blocks.empty());
        EXPECT_EQ(row.write_blocks[0], tail_page_1);
        EXPECT_TRUE(row.pending_copies.empty());
      }
    }
  }
  EXPECT_TRUE(saw_exclusive_in_place);

  // Now publish a shared 20-token prefix (1 full page + 4-row partial tail)
  // and verify two concurrent forks BOTH copy ONLY 4 valid rows via CoW
  // (`exclusive_tail_in_place == false`) onto disjoint physical pages.
  std::vector<std::uint32_t> p20_toks =
      f.encode_single_user("shared-20-prefix-0123456789");
  ASSERT_GE(p20_toks.size(), 20U);
  p20_toks.resize(20U);
  std::vector<StateOwnerCheckpoint> owners20;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      owners20.push_back(make_owner_checkpoint(st, 20U));
    }
  }
  const std::array<std::uint32_t, 2> shared_pages = {20U, 21U};
  const std::array<PhysicalGroupPages, 1> shared_groups = {
      PhysicalGroupPages{.physical_group_id = 0U,
                         .base_logical_page = 0ULL,
                         .page_ids = shared_pages}};
  auto pub20 = pool->publish_shared_prefix(
      "q3-shared-20", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = p20_toks,
                          .processed_tokens = 20U,
                          .has_next_token_logits = false,
                          .state_owners = owners20,
                          .storage_generation = 99U,
                          .backing_id = 777U,
                          .retained_block_ids = shared_pages,
                          .retained_group_pages = shared_groups});
  ASSERT_TRUE(pub20) << pub20.error().detail;

  const std::size_t mark3 = exec->observed_submissions().size();
  const auto fork_msg_a = make_user_msg("shared-20-prefix-0123456789-alpha");
  const auto fork_msg_b = make_user_msg("shared-20-prefix-0123456789-beta");
  auto ra =
      (*engine)->generate(std::span(&fork_msg_a, 1), {}, gopts, "q3-shared-20");
  auto rb =
      (*engine)->generate(std::span(&fork_msg_b, 1), {}, gopts, "q3-shared-20");
  ASSERT_TRUE(ra && rb);
  EXPECT_EQ(ra->wait().finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(rb->wait().finish_reason, FinishReason::kEosToken);

  std::size_t cow_forks_seen = 0;
  const auto obs3 = exec->observed_submissions();
  for (std::size_t i = mark3; i < obs3.size(); ++i) {
    for (const auto& row : obs3[i].rows) {
      if (row.phase == BatchRowPhase::kPrefillChunk &&
          row.base_cache_handle_id == *pub20) {
        ++cow_forks_seen;
        ASSERT_FALSE(row.physical_groups.empty());
        EXPECT_FALSE(row.physical_groups[0].exclusive_tail_in_place);
        EXPECT_EQ(row.read_prefix_blocks, (std::vector<std::uint32_t>{20U}));
        ASSERT_FALSE(row.write_blocks.empty());
        EXPECT_NE(row.write_blocks[0], 21U);
        ASSERT_EQ(row.pending_copies.size(), 1U);
        EXPECT_EQ(row.pending_copies[0].kind,
                  BatchStateCopy::Kind::kPartialKvBlock);
        EXPECT_EQ(row.pending_copies[0].src_block_or_slot, 21U);
        EXPECT_EQ(row.pending_copies[0].dst_block_or_slot, row.write_blocks[0]);
        EXPECT_EQ(row.pending_copies[0].valid_tokens, 4U);
        EXPECT_EQ(row.pending_copies[0].valid_rows, 4U);
      }
    }
  }
  EXPECT_EQ(cow_forks_seen, 2U);
}

// ---------------------------------------------------------------------------
// 19. Gemma 4 hybrid independent global vs sliding-window retirement, wrap
// page accounting (W + 1 spans W/B + 1 pages; W + B retires page 0), and
// preservation of a concurrently pinned reader's window pages.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     Gemma4SlidingWindowIndependentRetirementWrapAndPinnedReader) {
  SchedulerTestFixture f(256);

  // Build Gemma 4 hybrid model with both full-history global KV and W=32
  // sliding-window KV (B=16 -> W=32 spans 2 pages, W+1=33 spans 3 pages,
  // W+16=48 retires logical page 0!).
  auto g4 = models::AdapterRegistry::default_adapters().resolve(
      testing::gemma4_full_schedule_description());
  ASSERT_TRUE(g4) << g4.error().detail;
  g4->max_context = 256;
  for (auto& st : g4->state) {
    if (auto* sw = std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
      sw->window_tokens = 32;
    }
  }

  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>());
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 16;  // 16-token prefill chunks observe wrap progression
  ws.extra_paged_cache_pages = 32;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed =
      runtime::assess(*g4, f.device, reg, ws, ledger, f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(assessed.plan.has_value());

  std::optional<std::uint32_t> global_gid;
  std::optional<std::uint32_t> sliding_gid;
  for (const auto& pg : assessed.plan->cache_geometry().physical_groups) {
    if (pg.kind == runtime::CachePhysicalGroupKind::kFullHistoryPages) {
      global_gid = pg.group_id;
    } else if (pg.kind ==
               runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
      sliding_gid = pg.group_id;
    }
  }
  ASSERT_TRUE(global_gid.has_value());
  ASSERT_TRUE(sliding_gid.has_value());

  auto exec = std::make_shared<ScriptedBatchExecutor>(
      ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 67, 258}});
  auto pool = std::make_shared<SequenceCachePool>(8);
  EngineConfig cfg;
  cfg.model = *g4;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // Publish an earlier 32-token shared prefix and pin it to simulate an active
  // reader holding sliding-window logical pages [0, 1] (`phys = {10, 11}`).
  std::string long_text(64, 'a');
  const auto full_prompt = f.encode_single_user(long_text);
  ASSERT_GE(full_prompt.size(), 64U);
  const std::vector<std::uint32_t> p32(full_prompt.begin(),
                                       full_prompt.begin() + 32);
  std::vector<StateOwnerCheckpoint> owners32;
  for (const auto& st : g4->state) {
    if (!st.alias_of_state.has_value()) {
      owners32.push_back(make_owner_checkpoint(st, 32U));
    }
  }
  const std::array<std::uint32_t, 2> g_pages32 = {4U, 5U};
  const std::array<std::uint32_t, 2> s_pages32 = {10U, 11U};
  const std::array<PhysicalGroupPages, 2> groups32 = {
      PhysicalGroupPages{.physical_group_id = *global_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = g_pages32},
      PhysicalGroupPages{.physical_group_id = *sliding_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = s_pages32}};
  auto pub32 = pool->publish_shared_prefix(
      "g4-scope", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = p32,
                          .processed_tokens = 32U,
                          .state_owners = owners32,
                          .storage_generation = 10U,
                          .backing_id = 300U,
                          .retained_block_ids = g_pages32,
                          .retained_group_pages = groups32});
  ASSERT_TRUE(pub32) << pub32.error().detail;

  // Pin the 32-token snapshot while a writer resumes from 32 and advances past
  // 48 -> 64+ tokens (retiring logical sliding pages 0 and 1!).
  auto pinned_reader = pool->pin(*pub32);
  ASSERT_TRUE(pinned_reader);

  SessionOptions g4_sopts{};
  g4_sopts.shared_prefix_scope = "g4-scope";
  auto sess = (*engine)->open_session(g4_sopts);
  ASSERT_TRUE(sess) << sess.error().detail;
  GenerationOptions gopts;
  gopts.max_output_tokens = 4;
  auto req = (*sess)->submit(make_user_msg(long_text), gopts);
  ASSERT_TRUE(req) << req.error().detail;
  const auto& res = req->wait();
  ASSERT_TRUE(res.turn_committed);
  EXPECT_EQ(res.resume_plan.resume_position, 32U);

  bool saw_sliding_retired_while_global_kept_zero = false;
  for (const auto& sub : exec->observed_submissions()) {
    for (const auto& row : sub.rows) {
      if (row.phase != BatchRowPhase::kDecodeStep) {
        continue;
      }
      std::optional<std::uint64_t> g_base;
      std::optional<std::uint64_t> s_base;
      for (const auto& pg : row.physical_groups) {
        if (pg.physical_group_id == *global_gid) {
          g_base = pg.page_table_base_logical_page;
        } else if (pg.physical_group_id == *sliding_gid) {
          s_base = pg.page_table_base_logical_page;
          // Physical pages 10 and 11 are held by `pinned_reader`: the writer
          // must NEVER reuse 10 or 11 as writable sliding pages!
          for (const std::uint32_t wp : pg.write_pages) {
            EXPECT_NE(wp, 10U);
            EXPECT_NE(wp, 11U);
          }
        }
      }
      if (g_base.has_value() && s_base.has_value() && *g_base == 0ULL &&
          *s_base >= 2ULL) {
        saw_sliding_retired_while_global_kept_zero = true;
      }
    }
  }
  EXPECT_TRUE(saw_sliding_retired_while_global_kept_zero);

  // Pinned reader remains completely intact; releasing it allows clean
  // reclamation on eviction.
  EXPECT_TRUE(pool->is_live(*pub32));
  EXPECT_EQ(pool->pin_count(*pub32), 1U);
  pinned_reader = SequenceCachePool::Lease{};
  EXPECT_TRUE(pool->evict_handle(*pub32));
}

// ---------------------------------------------------------------------------
// 20. Qwen4 MoE hybrid: 19-token fork (4 completed compressed index rows +
// 3 raw rows in fixed checkpoint), aligned 16-token fork, explicit semantic
// branch-point capture (`known_branch_point`) without periodic page-boundary
// snapshots, and missing GPU checkpoint slot fallback.
// ---------------------------------------------------------------------------
TEST(
    SchedulerContractTest,
    Qwen4HybridCompressedIndexSemanticBranchCaptureAndMissingCheckpointFallback) {
  SchedulerTestFixture f(256);

  auto q4 = models::AdapterRegistry::default_adapters().resolve(
      testing::qwen4_full_schedule_description());
  ASSERT_TRUE(q4) << q4.error().detail;
  q4->max_context = 256;

  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>());
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens = 64;
  ws.gpu_retained_checkpoint_slots = 4;
  ws.extra_paged_cache_pages = 32;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed =
      runtime::assess(*q4, f.device, reg, ws, ledger, f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(assessed.plan.has_value());

  std::optional<std::uint32_t> full_gid;
  std::optional<std::uint32_t> fixed_gid;
  for (const auto& pg : assessed.plan->cache_geometry().physical_groups) {
    if (pg.kind == runtime::CachePhysicalGroupKind::kFullHistoryPages) {
      full_gid = pg.group_id;
    } else if (pg.kind ==
               runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
      fixed_gid = pg.group_id;
    }
  }
  ASSERT_TRUE(full_gid.has_value());
  ASSERT_TRUE(fixed_gid.has_value());

  auto exec = std::make_shared<ScriptedBatchExecutor>(
      ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
  auto pool = std::make_shared<SequenceCachePool>(8);
  EngineConfig cfg;
  cfg.model = *q4;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // 1. Semantic branch-point capture on BOTH 1-token and 3-token responses:
  //    prefill splits at `known_branch_point = 19` (NOT periodic page
  //    boundaries), retains checkpoint 19 paired with its exact physical slot
  //    through final projection and commit, and republishing + forking that
  //    exact completed generation resumes at 19 using `*captured_slot`!
  for (const std::uint32_t max_out : {1U, 3U}) {
    SCOPED_TRACE(max_out == 1U ? "single_token_response"
                               : "three_token_response");
    const std::size_t mark_bp = exec->observed_submissions().size();
    auto sess_bp = (*engine)->open_session({});
    ASSERT_TRUE(sess_bp) << sess_bp.error().detail;
    GenerationOptions bp_opts;
    bp_opts.max_output_tokens = max_out;
    bp_opts.known_branch_point = 19ULL;
    const std::string base_text = "qwen4-semantic-branch-prompt-0123456789";
    auto r_bp = (*sess_bp)->submit(make_user_msg(base_text), bp_opts);
    ASSERT_TRUE(r_bp) << r_bp.error().detail;
    const auto& res_bp = r_bp->wait();
    ASSERT_TRUE(res_bp.turn_committed);

    std::size_t capture_chunks = 0;
    std::optional<std::uint32_t> captured_slot;
    const auto obs_bp = exec->observed_submissions();
    for (std::size_t i = mark_bp; i < obs_bp.size(); ++i) {
      for (const auto& row : obs_bp[i].rows) {
        if (row.checkpoint_capture_slot.has_value()) {
          ++capture_chunks;
          captured_slot = row.checkpoint_capture_slot;
          EXPECT_EQ(row.checkpoint_capture_position, 19ULL);
          EXPECT_EQ(row.start_position + row.valid_tokens, 19ULL);
        }
      }
    }
    EXPECT_EQ(capture_chunks, 1U);
    ASSERT_TRUE(captured_slot.has_value());

    // Republish that EXACT completed generation into a shared scope and verify
    // it retained position 19 paired with `*captured_slot`.
    const auto priv_id = (*sess_bp)->cache_handle_id();
    ASSERT_TRUE(priv_id.has_value());
    auto priv_lease = pool->pin(*priv_id);
    ASSERT_TRUE(priv_lease);
    const SequenceCacheHandle& priv_h = priv_lease.handle();
    bool has_cp_19 = false;
    for (const std::uint64_t cp : priv_h.joint_checkpoints) {
      if (cp == 19ULL) {
        has_cp_19 = true;
      }
    }
    EXPECT_TRUE(has_cp_19) << "captured checkpoint 19 must survive commit";

    const std::string scope =
        max_out == 1U ? "q4-exact-gen-1tok" : "q4-exact-gen-3tok";
    auto pub_exact = pool->publish_shared_prefix(
        scope, (*engine)->execution_identity(),
        SequenceCacheUpdate{
            .cached_tokens = priv_h.cached_tokens,
            .processed_tokens = priv_h.processed_tokens,
            .has_next_token_logits = priv_h.has_next_token_logits,
            .retained_logits_slot = priv_h.retained_logits_slot,
            .state_owners = priv_h.state_owners,
            .storage_generation = priv_h.storage_generation,
            .backing_id = priv_h.backing_id,
            .retained_block_ids = priv_h.retained_block_ids,
            .retained_group_pages = priv_h.retained_group_pages});
    ASSERT_TRUE(pub_exact) << pub_exact.error().detail;
    priv_lease = SequenceCachePool::Lease{};

    // Build a diverging prompt sharing the first 19 tokens of the completed
    // generation and diverging right after token 19.
    const auto base_ids = f.encode_single_user(base_text);
    ASSERT_GT(base_ids.size(), 24U);
    std::string fork_text = base_text;
    for (std::size_t cut = 0; cut < fork_text.size(); ++cut) {
      const std::string cand = fork_text.substr(0, cut) + "ZZZZZZZZ";
      const auto cids = f.encode_single_user(cand);
      std::size_t lcp = 0;
      while (lcp < cids.size() && lcp < base_ids.size() &&
             cids[lcp] == base_ids[lcp]) {
        ++lcp;
      }
      if (lcp >= 19U && lcp < base_ids.size()) {
        fork_text = cand;
        break;
      }
    }
    const std::size_t mark_fork = exec->observed_submissions().size();
    const auto fork_msg = make_user_msg(fork_text);
    GenerationOptions fork_opts;
    fork_opts.max_output_tokens = 2;
    auto r_fork =
        (*engine)->generate(std::span(&fork_msg, 1), {}, fork_opts, scope);
    ASSERT_TRUE(r_fork) << r_fork.error().detail;
    const auto& res_fork = r_fork->wait();
    EXPECT_TRUE(res_fork.resume_plan.shared_prefix_hit);
    EXPECT_EQ(res_fork.resume_plan.resume_position, 19U);

    bool saw_exact_captured_slot_copy = false;
    const auto obs_fork = exec->observed_submissions();
    for (std::size_t i = mark_fork; i < obs_fork.size(); ++i) {
      for (const auto& row : obs_fork[i].rows) {
        if (row.phase == BatchRowPhase::kPrefillChunk &&
            row.base_cache_handle_id == *pub_exact) {
          for (const auto& cp : row.pending_copies) {
            if (cp.kind == BatchStateCopy::Kind::kFixedCheckpoint) {
              EXPECT_EQ(cp.src_block_or_slot, *captured_slot);
              EXPECT_NE(cp.dst_block_or_slot, *captured_slot);
              saw_exact_captured_slot_copy = true;
            }
          }
        }
      }
    }
    EXPECT_TRUE(saw_exact_captured_slot_copy);
  }

  // 2. 19-token shared fork (KV tail = 3 rows, compressed 4:1 index tail = 0
  //    completed rows + 3 raw rows in fixed checkpoint) and aligned 16-token
  //    fork (zero partial-page KV copy, only fixed checkpoint copy).
  const auto full_ids =
      f.encode_single_user("qwen4-fork-prefix-0123456789-abcdef");
  ASSERT_GE(full_ids.size(), 24U);
  const std::vector<std::uint32_t> p19(full_ids.begin(), full_ids.begin() + 19);
  const std::vector<std::uint32_t> p16(full_ids.begin(), full_ids.begin() + 16);
  const std::array<std::uint64_t, 1> cp19 = {19ULL};
  const std::array<std::uint64_t, 1> cp16 = {16ULL};

  auto make_q4_owners = [&](std::uint64_t pos,
                            std::span<const std::uint64_t> cps) {
    std::vector<StateOwnerCheckpoint> out;
    for (const auto& o : assessed.plan->state_layout().owners) {
      out.push_back(StateOwnerCheckpoint{
          .state_id = o.primary_state_id,
          .processed_position = pos,
          .checkpoint_positions =
              (o.restore_rule == runtime::StateRestoreRule::kSparseCheckpoint)
                  ? cps
                  : std::span<const std::uint64_t>{}});
    }
    return out;
  };

  const std::array<std::uint32_t, 2> q4_pages19 = {2U, 3U};
  const std::array<std::uint32_t, 1> q4_slot19 = {4U};
  const std::array<PhysicalGroupPages, 2> q4_groups19 = {
      PhysicalGroupPages{.physical_group_id = *full_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_pages19},
      PhysicalGroupPages{.physical_group_id = *fixed_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_slot19,
                         .fixed_checkpoint_slot = 4U,
                         .checkpoint_position = 19ULL}};
  auto pub19 = pool->publish_shared_prefix(
      "q4-19", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = p19,
                          .processed_tokens = 19U,
                          .state_owners = make_q4_owners(19U, cp19),
                          .storage_generation = 11U,
                          .backing_id = 401U,
                          .retained_block_ids = q4_pages19,
                          .retained_group_pages = q4_groups19});
  ASSERT_TRUE(pub19) << pub19.error().detail;

  const std::size_t mark19 = exec->observed_submissions().size();
  const auto msg_q4 = make_user_msg("qwen4-fork-prefix-0123456789-abcdef");
  GenerationOptions gopts;
  gopts.max_output_tokens = 2;
  auto r19 = (*engine)->generate(std::span(&msg_q4, 1), {}, gopts, "q4-19");
  ASSERT_TRUE(r19);
  const auto& res19 = r19->wait();
  EXPECT_EQ(res19.resume_plan.resume_position, 19U);

  bool saw_19_partial_and_fixed = false;
  const auto obs19 = exec->observed_submissions();
  for (std::size_t i = mark19; i < obs19.size(); ++i) {
    for (const auto& row : obs19[i].rows) {
      if (row.phase == BatchRowPhase::kPrefillChunk &&
          row.base_cache_handle_id == *pub19) {
        bool has_kv_copy = false;
        bool has_fixed_copy = false;
        for (const auto& cp : row.pending_copies) {
          if (cp.kind == BatchStateCopy::Kind::kPartialKvBlock) {
            has_kv_copy = true;
            EXPECT_EQ(cp.valid_tokens, 3U);
            EXPECT_EQ(cp.src_block_or_slot, 3U);
          } else if (cp.kind == BatchStateCopy::Kind::kFixedCheckpoint) {
            has_fixed_copy = true;
            EXPECT_EQ(cp.src_block_or_slot, 4U);
            EXPECT_NE(cp.dst_block_or_slot, 4U);
          }
        }
        saw_19_partial_and_fixed = (has_kv_copy && has_fixed_copy);
      }
    }
  }
  EXPECT_TRUE(saw_19_partial_and_fixed);

  // Aligned 16-token fork: ZERO partial-page KV copy, ONLY fixed checkpoint!
  const std::array<std::uint32_t, 1> q4_pages16 = {6U};
  const std::array<std::uint32_t, 1> q4_slot16 = {5U};
  const std::array<PhysicalGroupPages, 2> q4_groups16 = {
      PhysicalGroupPages{.physical_group_id = *full_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_pages16},
      PhysicalGroupPages{.physical_group_id = *fixed_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_slot16,
                         .fixed_checkpoint_slot = 5U,
                         .checkpoint_position = 16ULL}};
  auto pub16 = pool->publish_shared_prefix(
      "q4-16", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = p16,
                          .processed_tokens = 16U,
                          .state_owners = make_q4_owners(16U, cp16),
                          .storage_generation = 12U,
                          .backing_id = 402U,
                          .retained_block_ids = q4_pages16,
                          .retained_group_pages = q4_groups16});
  ASSERT_TRUE(pub16) << pub16.error().detail;

  const std::size_t mark16 = exec->observed_submissions().size();
  auto r16 = (*engine)->generate(std::span(&msg_q4, 1), {}, gopts, "q4-16");
  ASSERT_TRUE(r16);
  EXPECT_EQ(r16->wait().resume_plan.resume_position, 16U);
  bool saw_16_fixed_only = false;
  const auto obs16 = exec->observed_submissions();
  for (std::size_t i = mark16; i < obs16.size(); ++i) {
    for (const auto& row : obs16[i].rows) {
      if (row.phase == BatchRowPhase::kPrefillChunk &&
          row.base_cache_handle_id == *pub16) {
        bool has_kv = false;
        bool has_fixed = false;
        for (const auto& cp : row.pending_copies) {
          if (cp.kind == BatchStateCopy::Kind::kPartialKvBlock) {
            has_kv = true;
          }
          if (cp.kind == BatchStateCopy::Kind::kFixedCheckpoint) {
            has_fixed = true;
          }
        }
        EXPECT_FALSE(has_kv);
        EXPECT_TRUE(has_fixed);
        saw_16_fixed_only = (!has_kv && has_fixed);
      }
    }
  }
  EXPECT_TRUE(saw_16_fixed_only);

  // 3. Missing or mismatched GPU checkpoint slot: snapshot claiming checkpoint
  //    at 19 without a matching physical slot at position 19 (including when a
  //    different position's slot exists!) must NEVER substitute a mismatched
  //    slot; falls back cleanly to cold replay at position 0.
  const std::array<PhysicalGroupPages, 2> q4_missing_fixed = {
      PhysicalGroupPages{.physical_group_id = *full_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_pages19},
      PhysicalGroupPages{.physical_group_id = *fixed_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = {},
                         .fixed_checkpoint_slot = std::nullopt}};
  auto pub_missing = pool->publish_shared_prefix(
      "q4-missing-ckpt", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = p19,
                          .processed_tokens = 19U,
                          .state_owners = make_q4_owners(19U, cp19),
                          .storage_generation = 13U,
                          .backing_id = 403U,
                          .retained_block_ids = q4_pages19,
                          .retained_group_pages = q4_missing_fixed});
  ASSERT_TRUE(pub_missing) << pub_missing.error().detail;
  auto r_miss =
      (*engine)->generate(std::span(&msg_q4, 1), {}, gopts, "q4-missing-ckpt");
  ASSERT_TRUE(r_miss);
  const auto& res_miss = r_miss->wait();
  EXPECT_TRUE(res_miss.resume_plan.full_recompute);
  EXPECT_EQ(res_miss.resume_plan.resume_position, 0U);

  const std::array<PhysicalCheckpointSlot, 1> mismatched_slots = {
      PhysicalCheckpointSlot{.position = 24ULL, .slot_id = 4U}};
  const std::array<PhysicalGroupPages, 2> q4_mismatched_fixed = {
      PhysicalGroupPages{.physical_group_id = *full_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_pages19},
      PhysicalGroupPages{.physical_group_id = *fixed_gid,
                         .base_logical_page = 0ULL,
                         .page_ids = q4_slot19,
                         .fixed_checkpoint_slot = 4U,
                         .checkpoint_position = 24ULL,
                         .checkpoint_slots = mismatched_slots}};
  auto pub_mismatch = pool->publish_shared_prefix(
      "q4-mismatch-ckpt", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = p19,
                          .processed_tokens = 19U,
                          .state_owners = make_q4_owners(19U, cp19),
                          .storage_generation = 14U,
                          .backing_id = 404U,
                          .retained_block_ids = q4_pages19,
                          .retained_group_pages = q4_mismatched_fixed});
  ASSERT_TRUE(pub_mismatch) << pub_mismatch.error().detail;
  auto r_mismatch =
      (*engine)->generate(std::span(&msg_q4, 1), {}, gopts, "q4-mismatch-ckpt");
  ASSERT_TRUE(r_mismatch);
  const auto& res_mismatch = r_mismatch->wait();
  EXPECT_TRUE(res_mismatch.resume_plan.full_recompute);
  EXPECT_EQ(res_mismatch.resume_plan.resume_position, 0U);
}

// ---------------------------------------------------------------------------
// 21. Honest Auto / Enabled / Disabled ANE placement, direct contiguous run
// vs staged degradation under fragmentation (without live defragmentation),
// 255/256 padded ANE direct run with non-adjacent next page, and cancellation
// leaving surviving concurrent GPU decode runnable.
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     AneDirectStagedFragmentationAndHonestAutoPlacementContracts) {
  SchedulerTestFixture f(512);

  TestOnlyExecution::Options opt;
  AnePrefillCapability cap =
      make_ane_fresh_capability(/*supports_overlap=*/true);
  cap.direct_shared_backing = true;
  cap.supports_staged_transfer = true;
  cap.kv_output_encoding = Encoding::kF16;
  cap.kv_output_alignment = 256;
  cap.max_chunk_tokens = 256;
  cap.measured_evidence->min_overlap_prompt_tokens = 16;
  cap.measured_evidence->max_overlap_prompt_tokens = 512;
  opt.ane_capability = std::move(cap);
  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>(opt));

  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 512;
  ws.max_batch_tokens = 64;
  ws.ane_prefill = AnePrefillPolicy::kAuto;
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                  f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(assessed.plan.has_value());
  ASSERT_TRUE(assessed.plan->cache_geometry().supports_direct_ane_kv);

  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 2},
          .default_tokens = {65, 66, 258}});
  ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);
  ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);
  auto pool = std::make_shared<SequenceCachePool>(16);

  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // 1. Auto with NO active GPU decode: isolated fresh turn runs on Metal!
  const auto isolated_msg =
      make_user_msg("isolated-auto-prompt-longer-than-16-tokens");
  GenerationOptions gopts;
  gopts.max_output_tokens = 4;
  {
    const std::size_t m0 = exec->observed_submissions().size();
    auto r = (*engine)->generate(std::span(&isolated_msg, 1), {}, gopts);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->wait().finish_reason, FinishReason::kEosToken);
    bool saw_metal_prefill = false;
    const auto obs = exec->observed_submissions();
    for (std::size_t i = m0; i < obs.size(); ++i) {
      if (obs[i].phase == ExecutionPhase::kPrefill) {
        saw_metal_prefill = true;
        EXPECT_EQ(obs[i].target, ExecutionTarget::kMetal);
        EXPECT_EQ(obs[i].rows[0].prefill_route, PrefillHandoffRoute::kMetal);
      }
    }
    EXPECT_TRUE(saw_metal_prefill);
  }

  // 2. Hold Turn A in GPU decode (`kDecode`), then submit fresh Turn B of
  //    255 tokens (max_output=16 -> 17 pages: 16 contiguous pages for the
  //    256-row ANE direct run + 1 page for tokens 256+): Auto routes Turn B to
  //    `kAneDirect` with `valid_tokens=255, padded_tokens=256,
  //    mask_padding_tail=true`!
  exec->set_hold_predicate([](const ObservedSubmission& s) {
    return s.phase == ExecutionPhase::kDecode;
  });
  auto r_dec = (*engine)->generate(std::span(&isolated_msg, 1), {}, gopts);
  ASSERT_TRUE(r_dec);
  ASSERT_TRUE(exec->wait_for_held_count(1));

  // Build a prompt that encodes to exactly 255 tokens (bounded loop).
  const std::size_t base_overhead = f.encode_single_user("").size();
  ASSERT_LT(base_overhead, 255U);
  std::string body_255(255U - base_overhead, 'x');
  for (int guard = 0; guard < 64; ++guard) {
    const std::size_t len = f.encode_single_user(body_255).size();
    if (len == 255U) break;
    if (len < 255U) {
      body_255.push_back('x');
    } else if (!body_255.empty()) {
      body_255.pop_back();
    }
  }
  ASSERT_EQ(f.encode_single_user(body_255).size(), 255U);
  const auto msg_255 = make_user_msg(body_255);
  GenerationOptions gopts_255;
  gopts_255.max_output_tokens = 16;

  const std::size_t m_direct = exec->observed_submissions().size();
  // Release decode after Turn B completes prefill on ANE.
  exec->set_hold_predicate([](const ObservedSubmission& s) {
    return s.phase == ExecutionPhase::kDecode ||
           (s.phase == ExecutionPhase::kPrefill &&
            s.target == ExecutionTarget::kAne);
  });
  auto r_direct = (*engine)->generate(std::span(&msg_255, 1), {}, gopts_255);
  ASSERT_TRUE(r_direct);
  ASSERT_TRUE(exec->wait_for_held_count(2));

  bool saw_ane_direct_255 = false;
  const auto obs_direct = exec->observed_submissions();
  for (std::size_t i = m_direct; i < obs_direct.size(); ++i) {
    const auto& s = obs_direct[i];
    if (s.phase == ExecutionPhase::kPrefill &&
        s.target == ExecutionTarget::kAne) {
      saw_ane_direct_255 = true;
      ASSERT_EQ(s.rows.size(), 1U);
      const auto& r = s.rows[0];
      EXPECT_EQ(r.prefill_route, PrefillHandoffRoute::kAneDirect);
      EXPECT_EQ(r.valid_tokens, 255U);
      EXPECT_EQ(r.padded_tokens, 256U);
      EXPECT_TRUE(r.mask_padding_tail);
      ASSERT_FALSE(r.physical_groups.empty());
      EXPECT_TRUE(r.physical_groups[0].uses_direct_ane_run);
      EXPECT_EQ(r.physical_groups[0].direct_run_page_count, 16U);
      EXPECT_EQ(r.physical_groups[0].direct_run_padded_tokens, 256U);
      EXPECT_GE(r.write_blocks.size(), 17U);
      for (std::size_t k = 1; k < 16U; ++k) {
        EXPECT_EQ(r.write_blocks[k], r.write_blocks[0] + k);
      }
    }
  }
  EXPECT_TRUE(saw_ane_direct_255);

  // Cancel Turn B before publication; release holds and verify Turn A's
  // surviving GPU decode still completes cleanly!
  r_direct->cancel();
  exec->clear_callbacks();
  EXPECT_EQ(r_direct->wait().finish_reason, FinishReason::kCancelled);
  EXPECT_EQ(r_dec->wait().finish_reason, FinishReason::kEosToken);

  // 3. Fragment the paged pool with pinned 1-page snapshots spaced every 8
  //    pages so no 16-page contiguous free run exists (no live
  //    defragmentation): while Turn A is in GPU decode, fresh Turn C degrades
  //    cleanly to `kAneStaged`!
  const std::size_t cap_pages =
      assessed.plan->cache_geometry().physical_groups[0].capacity_count;
  std::vector<std::uint32_t> frag_pages;
  for (std::uint32_t p = 7U; p < cap_pages; p += 8U) {
    frag_pages.push_back(p);
  }
  const std::vector<std::uint32_t> frag_toks(
      std::min<std::size_t>(frag_pages.size() * 16U, 512U), 7U);
  std::vector<StateOwnerCheckpoint> frag_owners;
  for (const auto& st : f.model.state) {
    if (!st.alias_of_state.has_value()) {
      frag_owners.push_back(make_owner_checkpoint(st, frag_toks.size()));
    }
  }
  const std::array<PhysicalGroupPages, 1> frag_groups = {
      PhysicalGroupPages{.physical_group_id = 0U,
                         .base_logical_page = 0ULL,
                         .page_ids = frag_pages}};
  auto frag_pub = pool->publish_shared_prefix(
      "frag-pins", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = frag_toks,
                          .processed_tokens = frag_toks.size(),
                          .state_owners = frag_owners,
                          .storage_generation = 55U,
                          .backing_id = 888U,
                          .retained_block_ids = frag_pages,
                          .retained_group_pages = frag_groups});
  ASSERT_TRUE(frag_pub) << frag_pub.error().detail;
  auto frag_lease = pool->pin(*frag_pub);
  ASSERT_TRUE(frag_lease);

  exec->set_hold_predicate([](const ObservedSubmission& s) {
    return s.phase == ExecutionPhase::kDecode;
  });
  auto r_dec2 = (*engine)->generate(std::span(&isolated_msg, 1), {}, gopts);
  ASSERT_TRUE(r_dec2);
  ASSERT_TRUE(exec->wait_for_held_count(1));

  const std::size_t m_staged = exec->observed_submissions().size();
  exec->set_hold_predicate([](const ObservedSubmission& s) {
    return s.phase == ExecutionPhase::kDecode ||
           (s.phase == ExecutionPhase::kPrefill &&
            s.target == ExecutionTarget::kAne);
  });
  auto r_staged = (*engine)->generate(std::span(&msg_255, 1), {}, gopts);
  ASSERT_TRUE(r_staged);
  ASSERT_TRUE(exec->wait_for_held_count(2));
  exec->clear_callbacks();
  EXPECT_EQ(r_staged->wait().finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(r_dec2->wait().finish_reason, FinishReason::kEosToken);

  bool saw_ane_staged = false;
  const auto obs_st = exec->observed_submissions();
  for (std::size_t i = m_staged; i < obs_st.size(); ++i) {
    if (obs_st[i].phase == ExecutionPhase::kPrefill &&
        obs_st[i].target == ExecutionTarget::kAne) {
      saw_ane_staged = true;
      EXPECT_EQ(obs_st[i].rows[0].prefill_route,
                PrefillHandoffRoute::kAneStaged);
      ASSERT_FALSE(obs_st[i].rows[0].physical_groups.empty());
      EXPECT_FALSE(obs_st[i].rows[0].physical_groups[0].uses_direct_ane_run);
    }
  }
  EXPECT_TRUE(saw_ane_staged);
  frag_lease = SequenceCachePool::Lease{};
}

// ---------------------------------------------------------------------------
// 22. Gemma 4 single-worker forward progress with ZERO extra pages across
// aligned and unaligned sliding-window wraps (max_context=2048, window=1024,
// max_batch_tokens=256, extra_paged_cache_pages=0, 1400-token prompt).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     Gemma4SingleWorkerZeroExtraPagesForwardProgressAndUnalignedWrap) {
  SchedulerTestFixture f(2048);

  auto g4 = models::AdapterRegistry::default_adapters().resolve(
      testing::gemma4_full_schedule_description());
  ASSERT_TRUE(g4) << g4.error().detail;
  g4->max_context = 2048;
  for (auto& st : g4->state) {
    if (auto* sw = std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
      sw->window_tokens = 1024;
    }
  }

  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>());
  WorkloadSettings ws;
  ws.cache_budget_bytes = 256 * kMiB;
  ws.worker_limit = 1;
  ws.max_context_tokens = 2048;
  ws.max_batch_tokens = 256;
  ws.extra_paged_cache_pages = 0;  // Zero extra pages!
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  auto assessed =
      runtime::assess(*g4, f.device, reg, ws, ledger, f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "missing Gemma 4 LoadPlan";
  }
  const runtime::LoadPlan& g4_plan = *assessed.plan;

  std::optional<std::uint32_t> sliding_gid;
  std::uint32_t sliding_cap = 0;
  for (const auto& pg : g4_plan.cache_geometry().physical_groups) {
    if (pg.kind == runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
      sliding_gid = pg.group_id;
      sliding_cap = pg.capacity_count;
    }
  }
  if (!sliding_gid.has_value()) {
    GTEST_FAIL() << "missing sliding physical group";
  }
  const std::uint32_t expected_sliding_gid = *sliding_gid;
  // Zero extra pages: ring stays strictly smaller than full 2048-token history.
  EXPECT_GT(sliding_cap, 0U);
  EXPECT_LT(sliding_cap, 2048U / 16U);

  auto exec = std::make_shared<ScriptedBatchExecutor>(
      ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 67, 258}});
  auto pool = std::make_shared<SequenceCachePool>(4);
  EngineConfig cfg;
  cfg.model = *g4;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = g4_plan;
  cfg.cache_pool = pool;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // Aligned 1400-token prompt completes cleanly without stalling.
  const std::string long_body(1390, 'a');
  const auto msg1400 = make_user_msg(long_body);
  ASSERT_GE(f.encode_single_user(long_body).size(), 1400U);
  GenerationOptions gopts;
  gopts.max_output_tokens = 4;
  auto r1 = (*engine)->generate(std::span(&msg1400, 1), {}, gopts);
  ASSERT_TRUE(r1) << r1.error().detail;
  const auto& res1 = r1->wait();
  EXPECT_EQ(res1.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(res1.assistant_text, "ABC");

  bool saw_wrapped_base = false;
  for (const auto& sub : exec->observed_submissions()) {
    for (const auto& row : sub.rows) {
      for (const auto& pg : row.physical_groups) {
        if (pg.physical_group_id == expected_sliding_gid &&
            pg.page_table_base_logical_page >= 20ULL) {
          saw_wrapped_base = true;
          EXPECT_LE(pg.page_table.size(), sliding_cap);
        }
      }
    }
  }
  EXPECT_TRUE(saw_wrapped_base);

  // Unaligned boundary wrap (known_branch_point=1029 splits across page 64's
  // interior, then continues past 1400 tokens without stalling).
  GenerationOptions unaligned_opts = gopts;
  unaligned_opts.known_branch_point = 1029ULL;
  auto r2 = (*engine)->generate(std::span(&msg1400, 1), {}, unaligned_opts);
  ASSERT_TRUE(r2) << r2.error().detail;
  const auto& res2 = r2->wait();
  EXPECT_EQ(res2.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(res2.assistant_text, "ABC");
}

// ---------------------------------------------------------------------------
// 23. Multi-chunk direct ANE prefill (319 tokens in 256-row chunks):
// disjoint direct output runs [S..S+15] and [S+16..S+31], total page table
// >= 32 pages, only 319 rows advance, decode appends at 319 with
// uses_direct_ane_run == false; plus insufficient contiguous space degrades
// cleanly before submission.
// ---------------------------------------------------------------------------
TEST(
    SchedulerContractTest,
    AneMultiChunk319TokensDisjointDirectRunsAndInsufficientContiguousFallback) {
  SchedulerTestFixture f(512);

  auto make_ane_plan = [&](std::uint32_t workers,
                           bool allow_staged) -> runtime::LoadPlan {
    TestOnlyExecution::Options opt;
    AnePrefillCapability cap =
        make_ane_fresh_capability(/*supports_overlap=*/true);
    cap.direct_shared_backing = true;
    cap.supports_staged_transfer = allow_staged;
    cap.kv_output_encoding = Encoding::kF16;
    cap.kv_output_alignment = 256;
    cap.max_chunk_tokens = 256;
    cap.measured_evidence->min_overlap_prompt_tokens = 16;
    cap.measured_evidence->max_overlap_prompt_tokens = 512;
    opt.ane_capability = std::move(cap);
    ExecutionRegistry reg;
    reg.add(std::make_shared<testing::TestOnlyExecution>(opt));

    WorkloadSettings ws;
    ws.cache_budget_bytes = 64 * kMiB;
    ws.worker_limit = workers;
    ws.max_context_tokens = 512;
    ws.max_batch_tokens = 256;
    ws.ane_prefill = AnePrefillPolicy::kEnabled;
    ReservationLedger ledger(16 * kGiB, 8 * kGiB);
    auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                    f.tokenizer->resources());
    EXPECT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
    return assessed.plan.value();
  };

  // Build exact 319-token prompt.
  const std::size_t base_overhead = f.encode_single_user("").size();
  std::string body_319(319U - base_overhead, 'm');
  for (int guard = 0; guard < 64; ++guard) {
    const std::size_t len = f.encode_single_user(body_319).size();
    if (len == 319U) break;
    if (len < 319U) {
      body_319.push_back('m');
    } else if (!body_319.empty()) {
      body_319.pop_back();
    }
  }
  ASSERT_EQ(f.encode_single_user(body_319).size(), 319U);
  const auto msg_319 = make_user_msg(body_319);

  // Part A: Ample contiguous space -> 2 disjoint direct ANE chunks + decode at
  // 319.
  {
    const auto plan = make_ane_plan(/*workers=*/2, /*allow_staged=*/true);
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    auto r = (*engine)->generate(std::span(&msg_319, 1), {}, gopts);
    ASSERT_TRUE(r) << r.error().detail;
    const auto& res = r->wait();
    ASSERT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res.assistant_text, "AB");

    std::vector<ObservedBatchRow> prefill_rows;
    std::optional<ObservedBatchRow> first_decode_row;
    for (const auto& sub : exec->observed_submissions()) {
      for (const auto& row : sub.rows) {
        if (row.phase == BatchRowPhase::kPrefillChunk) {
          prefill_rows.push_back(row);
        } else if (row.phase == BatchRowPhase::kDecodeStep &&
                   !first_decode_row.has_value()) {
          first_decode_row = row;
        }
      }
    }
    ASSERT_EQ(prefill_rows.size(), 2U);
    const auto& c0 = prefill_rows[0];
    const auto& c1 = prefill_rows[1];
    EXPECT_EQ(c0.prefill_route, PrefillHandoffRoute::kAneDirect);
    EXPECT_EQ(c1.prefill_route, PrefillHandoffRoute::kAneDirect);
    EXPECT_EQ(c0.start_position, 0ULL);
    EXPECT_EQ(c0.valid_tokens, 256U);
    EXPECT_EQ(c0.padded_tokens, 256U);
    EXPECT_EQ(c1.start_position, 256ULL);
    EXPECT_EQ(c1.valid_tokens, 63U);
    EXPECT_EQ(c1.padded_tokens, 256U);
    ASSERT_FALSE(c0.physical_groups.empty());
    ASSERT_FALSE(c1.physical_groups.empty());
    const auto& g0 = c0.physical_groups[0];
    const auto& g1 = c1.physical_groups[0];
    EXPECT_TRUE(g0.uses_direct_ane_run);
    EXPECT_TRUE(g1.uses_direct_ane_run);
    EXPECT_EQ(g0.direct_run_page_count, 16U);
    EXPECT_EQ(g1.direct_run_page_count, 16U);
    // Disjoint contiguous runs (no overlap between chunk 1 and chunk 2).
    const bool disjoint =
        (g0.direct_run_start_page + g0.direct_run_page_count <=
         g1.direct_run_start_page) ||
        (g1.direct_run_start_page + g1.direct_run_page_count <=
         g0.direct_run_start_page);
    EXPECT_TRUE(disjoint) << "chunk 1 and chunk 2 direct runs must be disjoint";
    // Reconciled public contract: write_pages begins at the direct run for
    // every direct prefill chunk, and page_table matches both runs while
    // preserving chunk 1's prefix pages on chunk 2.
    ASSERT_GE(g0.write_pages.size(), 16U);
    ASSERT_GE(g1.write_pages.size(), 16U);
    EXPECT_EQ(g0.write_pages[0], g0.direct_run_start_page);
    EXPECT_EQ(g1.write_pages[0], g1.direct_run_start_page);
    ASSERT_GE(g0.page_table.size(), 32U);
    ASSERT_GE(g1.page_table.size(), 32U);
    for (std::uint32_t p = 0; p < 16U; ++p) {
      EXPECT_EQ(g0.write_pages[p], g0.direct_run_start_page + p);
      EXPECT_EQ(g0.page_table[p], g0.direct_run_start_page + p);
      EXPECT_EQ(g1.page_table[p], g0.page_table[p])
          << "chunk 2 page_table must preserve chunk 1 prefix page " << p;
      EXPECT_EQ(g1.write_pages[p], g1.direct_run_start_page + p);
      EXPECT_EQ(g1.page_table[16U + p], g1.direct_run_start_page + p);
    }

    if (!first_decode_row.has_value()) {
      GTEST_FAIL() << "missing first decode row after 319-token ANE prefill";
    }
    const ObservedBatchRow& dec_row = *first_decode_row;
    EXPECT_EQ(dec_row.start_position, 319ULL);
    ASSERT_FALSE(dec_row.physical_groups.empty());
    EXPECT_FALSE(dec_row.physical_groups[0].uses_direct_ane_run);
  }

  // Part B: Fragment pool so 32 contiguous pages CANNOT fit (pins every 20
  // pages), while 21 non-contiguous pages fit -> degrades cleanly to kAneStaged
  // BEFORE submission without aliasing chunks!
  {
    const auto plan = make_ane_plan(/*workers=*/2, /*allow_staged=*/true);
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 258}});
    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = plan;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    const std::size_t cap_pages =
        plan.cache_geometry().physical_groups[0].capacity_count;
    std::vector<std::uint32_t> frag_pages;
    for (std::uint32_t p = 19U; p < cap_pages; p += 20U) {
      frag_pages.push_back(p);
    }
    const std::vector<std::uint32_t> frag_toks(frag_pages.size() * 16U, 9U);
    std::vector<StateOwnerCheckpoint> frag_owners;
    for (const auto& st : f.model.state) {
      if (!st.alias_of_state.has_value()) {
        frag_owners.push_back(make_owner_checkpoint(st, frag_toks.size()));
      }
    }
    const std::array<PhysicalGroupPages, 1> frag_groups = {
        PhysicalGroupPages{.physical_group_id = 0U,
                           .base_logical_page = 0ULL,
                           .page_ids = frag_pages}};
    auto frag_pub = pool->publish_shared_prefix(
        "frag-32", (*engine)->execution_identity(),
        SequenceCacheUpdate{.cached_tokens = frag_toks,
                            .processed_tokens = frag_toks.size(),
                            .state_owners = frag_owners,
                            .storage_generation = 77U,
                            .backing_id = 777U,
                            .retained_block_ids = frag_pages,
                            .retained_group_pages = frag_groups});
    ASSERT_TRUE(frag_pub) << frag_pub.error().detail;
    auto frag_pin = pool->pin(*frag_pub);
    ASSERT_TRUE(frag_pin);

    GenerationOptions gopts;
    gopts.max_output_tokens = 2;
    auto r = (*engine)->generate(std::span(&msg_319, 1), {}, gopts);
    ASSERT_TRUE(r) << r.error().detail;
    EXPECT_EQ(r->wait().finish_reason, FinishReason::kEosToken);

    bool saw_degraded = false;
    for (const auto& sub : exec->observed_submissions()) {
      for (const auto& row : sub.rows) {
        if (row.phase == BatchRowPhase::kPrefillChunk) {
          saw_degraded = true;
          EXPECT_EQ(row.prefill_route, PrefillHandoffRoute::kAneStaged);
          ASSERT_FALSE(row.physical_groups.empty());
          EXPECT_FALSE(row.physical_groups[0].uses_direct_ane_run);
        }
      }
    }
    EXPECT_TRUE(saw_degraded);
    frag_pin = SequenceCachePool::Lease{};
  }
}

// ---------------------------------------------------------------------------
// 24. Steady-state decode does NOT rebuild unchanged page tables on every
// token (`page_table_version` stays constant across decode steps when no page
// retires or is acquired).
// ---------------------------------------------------------------------------
TEST(SchedulerContractTest,
     DecodeStepsKeepPageTableVersionConstantWhenUnchanged) {
  SchedulerTestFixture f(256);
  auto exec =
      std::make_shared<ScriptedBatchExecutor>(ScriptedBatchExecutor::Config{
          .default_tokens = {65, 66, 67, 68, 69, 70, 258}});
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 256;
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  const auto msg = make_user_msg("decode-version-check");
  GenerationOptions gopts;
  gopts.max_output_tokens = 8;
  auto r = (*engine)->generate(std::span(&msg, 1), {}, gopts);
  ASSERT_TRUE(r) << r.error().detail;
  ASSERT_EQ(r->wait().finish_reason, FinishReason::kEosToken);

  std::optional<std::uint64_t> first_ver;
  std::size_t decode_rows = 0;
  for (const auto& sub : exec->observed_submissions()) {
    for (const auto& row : sub.rows) {
      if (row.phase != BatchRowPhase::kDecodeStep) continue;
      ASSERT_FALSE(row.physical_groups.empty());
      const std::uint64_t ver = row.physical_groups[0].page_table_version;
      if (!first_ver.has_value()) {
        first_ver = ver;
      } else {
        EXPECT_EQ(ver, *first_ver)
            << "unchanged full-history page table must not rebuild per decode";
      }
      ++decode_rows;
    }
  }
  EXPECT_GE(decode_rows, 5U);

  // Part B: Gemma 4 sliding-window decode MUST hold `page_table_version`
  // constant while no page retires/replenishes and strictly increment it when
  // the sliding window advances across page boundaries.
  {
    auto g4 = models::AdapterRegistry::default_adapters().resolve(
        testing::gemma4_full_schedule_description());
    ASSERT_TRUE(g4) << g4.error().detail;
    g4->max_context = 512;
    for (auto& st : g4->state) {
      if (auto* sw = std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
        sw->window_tokens = 32;  // 2 pages -> retires every 16 decode tokens!
      }
    }
    ExecutionRegistry greg;
    greg.add(std::make_shared<TestOnlyExecution>());
    ReservationLedger gledger(16 * kGiB, 8 * kGiB);
    WorkloadSettings gws;
    gws.cache_budget_bytes = 64 * kMiB;
    gws.worker_limit = 1;
    gws.max_context_tokens = 512;
    gws.max_batch_tokens = 32;
    gws.extra_paged_cache_pages = 0;
    const runtime::Assessment ga = runtime::assess(
        *g4, f.device, greg, gws, gledger, f.tokenizer->resources());
    ASSERT_EQ(ga.status, runtime::Assessment::Status::kEligible);
    if (!ga.plan.has_value()) {
      GTEST_FAIL() << "missing Gemma 4 plan";
    }
    std::optional<std::uint32_t> sliding_gid;
    for (const auto& pg : ga.plan->cache_geometry().physical_groups) {
      if (pg.kind == runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
        sliding_gid = pg.group_id;
      }
    }
    ASSERT_TRUE(sliding_gid.has_value());

    std::vector<std::uint32_t> long_toks(44U, 65U);
    long_toks.push_back(258U);
    auto gexec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = long_toks});
    EngineConfig gcfg;
    gcfg.model = *g4;
    gcfg.tokenizer = f.tokenizer;
    gcfg.load_plan = *ga.plan;
    gcfg.cache_pool = std::make_shared<SequenceCachePool>(4);
    gcfg.batch_executor = gexec;
    auto geng = InferenceEngine::create(std::move(gcfg));
    ASSERT_TRUE(geng) << geng.error().detail;

    const auto gmsg = make_user_msg("sliding-window-version-transitions");
    GenerationOptions ggopts;
    ggopts.max_output_tokens = 45;
    auto gr = (*geng)->generate(std::span(&gmsg, 1), {}, ggopts);
    ASSERT_TRUE(gr) << gr.error().detail;
    ASSERT_EQ(gr->wait().finish_reason, FinishReason::kEosToken);

    std::optional<std::uint64_t> prev_ver;
    std::optional<std::uint64_t> prev_base;
    std::size_t unchanged_steps = 0;
    std::size_t version_bumps = 0;
    for (const auto& sub : gexec->observed_submissions()) {
      for (const auto& row : sub.rows) {
        if (row.phase != BatchRowPhase::kDecodeStep) continue;
        for (const auto& pg : row.physical_groups) {
          if (pg.physical_group_id != *sliding_gid) continue;
          if (prev_ver.has_value()) {
            EXPECT_GE(pg.page_table_version, *prev_ver);
            if (pg.page_table_base_logical_page > *prev_base) {
              EXPECT_GT(pg.page_table_version, *prev_ver)
                  << "sliding page retirement must advance page_table_version";
              ++version_bumps;
            } else if (pg.page_table_version == *prev_ver) {
              ++unchanged_steps;
            }
          }
          prev_ver = pg.page_table_version;
          prev_base = pg.page_table_base_logical_page;
        }
      }
    }
    EXPECT_GT(unchanged_steps, 0U)
        << "in-page sliding decode steps must keep page_table_version stable";
    EXPECT_GT(version_bumps, 0U)
        << "sliding window boundary advances must bump page_table_version";
  }
}

TEST(SchedulerContractTest,
     PartialProducerFailureNeverPublishesReusableGapAndPreservesPinnedSource) {
  SchedulerTestFixture f;
  ExecutionRegistry reg;
  reg.add(std::make_shared<TestOnlyExecution>());
  WorkloadSettings ws;
  ws.cache_budget_bytes = 64 * kMiB;
  ws.worker_limit = 2;
  ws.max_context_tokens = 256;
  ws.max_batch_tokens =
      32;  // Forces multi-chunk prefill on a ~60-token prompt.
  ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  const runtime::Assessment assessed = runtime::assess(
      f.model, f.device, reg, ws, ledger, f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }

  // Case A: Cold turn where chunk 0 returns state_confirmed=false, followed by
  // chunk 1 + projection + decode returning state_confirmed=true -> must NEVER
  // publish a reusable handle, and the next turn must replay from 0.
  {
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
    std::atomic<bool> saw_unconfirmed_chunk{false};
    ScriptedBatchExecutor::CallbackGuard guard(*exec);
    exec->set_outcome_hook([&](const ObservedSubmission& obs,
                               std::size_t row_idx, BatchRowOutcome& out) {
      const ObservedBatchRow& r = obs.rows[row_idx];
      if (r.phase == BatchRowPhase::kPrefillChunk && r.start_position == 0ULL &&
          !saw_unconfirmed_chunk.exchange(true, std::memory_order_acq_rel)) {
        out.state_confirmed = false;
        out.storage_generation = 0;
      }
    });

    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = *assessed.plan;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    GenerationOptions gopts4;
    gopts4.max_output_tokens = 4;
    const std::string long_msg(60, 'x');
    auto r1 = (*sess)->submit(make_user_msg(long_msg), gopts4);
    ASSERT_TRUE(r1) << r1.error().detail;
    const auto& res1 = r1->wait();
    EXPECT_TRUE(saw_unconfirmed_chunk.load(std::memory_order_acquire));
    EXPECT_EQ(res1.finish_reason, FinishReason::kEosToken);
    EXPECT_FALSE((*sess)->cache_handle_id().has_value())
        << "missing prefix chunk followed by later success must not publish a "
           "reusable cache handle";

    // Next turn on the same session must replay from 0 (never past the gap).
    auto r2 = (*sess)->submit(make_user_msg("follow-up"), gopts4);
    ASSERT_TRUE(r2) << r2.error().detail;
    const auto& res2 = r2->wait();
    EXPECT_EQ(res2.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res2.resume_plan.resume_position, 0ULL);
  }

  // Case B: Resumed turn where Turn 1 committed handle H1 (pinned as source),
  // Turn 2 resumes from H1 and fails to confirm its first new chunk then
  // confirms later chunks -> Turn 2 publishes no handle, the pinned source H1
  // remains live and intact, and Turn 3 cannot resume past Turn 2's gap.
  {
    auto exec = std::make_shared<ScriptedBatchExecutor>(
        ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 258}});
    std::atomic<bool> fail_next_first_prefill{false};
    std::atomic<bool> injected{false};
    ScriptedBatchExecutor::CallbackGuard guard(*exec);
    exec->set_outcome_hook([&](const ObservedSubmission& obs,
                               std::size_t row_idx, BatchRowOutcome& out) {
      const ObservedBatchRow& r = obs.rows[row_idx];
      if (r.phase == BatchRowPhase::kPrefillChunk &&
          fail_next_first_prefill.load(std::memory_order_acquire) &&
          !injected.exchange(true, std::memory_order_acq_rel)) {
        out.state_confirmed = false;
        out.storage_generation = 0;
      }
    });

    auto pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig cfg;
    cfg.model = f.model;
    cfg.tokenizer = f.tokenizer;
    cfg.load_plan = *assessed.plan;
    cfg.cache_pool = pool;
    cfg.batch_executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    GenerationOptions gopts4;
    gopts4.max_output_tokens = 4;
    auto r1 =
        (*sess)->submit(make_user_msg("turn-one-confirmed-prefix"), gopts4);
    ASSERT_TRUE(r1) << r1.error().detail;
    ASSERT_EQ(r1->wait().finish_reason, FinishReason::kEosToken);
    const auto h1 = (*sess)->cache_handle_id();
    if (!h1.has_value()) {
      GTEST_FAIL() << "expected committed handle for Turn 1";
    }
    const std::uint64_t h1_id = *h1;
    auto h1_pin = pool->pin(h1_id);
    ASSERT_TRUE(h1_pin);
    const std::uint64_t h1_pos = h1_pin->processed_tokens;

    fail_next_first_prefill.store(true, std::memory_order_release);
    const std::string t2_msg(55, 'y');
    auto r2 = (*sess)->submit(make_user_msg(t2_msg), gopts4);
    ASSERT_TRUE(r2) << r2.error().detail;
    const auto& res2 = r2->wait();
    EXPECT_TRUE(injected.load(std::memory_order_acquire));
    EXPECT_EQ(res2.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res2.resume_plan.resume_position, h1_pos);
    // Poisoned Turn 2 must NOT publish a reusable handle, while the pinned
    // source H1 remains live and intact.
    EXPECT_FALSE((*sess)->cache_handle_id().has_value());
    EXPECT_TRUE(pool->is_live(h1_id));
    EXPECT_EQ(h1_pin->processed_tokens, h1_pos);

    // Turn 3 must not resume past Turn 2's gap (replays from 0 since no
    // unpoisoned private handle was published).
    fail_next_first_prefill.store(false, std::memory_order_release);
    auto r3 = (*sess)->submit(make_user_msg("turn-three"), gopts4);
    ASSERT_TRUE(r3) << r3.error().detail;
    const auto& res3 = r3->wait();
    EXPECT_EQ(res3.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res3.resume_plan.resume_position, 0ULL);
  }
}

// Contract: resolve_sampling_policy and validate_sampling_policy honor model
// generation_defaults, apply caller overrides with exact precedence (greedy,
// disabled filters top_k=0 / top_p=1.0, temperature=0), reject malformed
// options at admission, and HostScheduler binds per-turn sampling policies and
// generation_index onto BatchRow::sampling, advancing generation_index strictly
// on committed predictions and stopping without advancing past a terminally
// refused decode step.
TEST(SchedulerContractTest,
     SamplingPolicyResolutionValidationAndGenerationIndexProgress) {
  // 1. Resolution from model defaults and caller override precedence.
  models::GenerationDefaultsSpec qwen_defaults{};
  qwen_defaults.do_sample = true;
  qwen_defaults.temperature = 0.6;
  qwen_defaults.top_k = 20;
  qwen_defaults.top_p = 0.95;

  {
    auto p = resolve_sampling_policy({}, qwen_defaults);
    ASSERT_TRUE(p) << p.error().detail;
    EXPECT_FLOAT_EQ(p->temperature, 0.6F);
    EXPECT_EQ(p->top_k, 20U);
    EXPECT_FLOAT_EQ(p->top_p, 0.95F);
    EXPECT_EQ(p->generation_index, 0ULL);
    EXPECT_TRUE(validate_sampling_policy(*p));
  }
  {
    SamplingOptions opt{};
    opt.temperature = 0.0F;
    auto p = resolve_sampling_policy(opt, qwen_defaults);
    ASSERT_TRUE(p) << p.error().detail;
    EXPECT_FLOAT_EQ(p->temperature, 0.0F);
    EXPECT_EQ(p->top_k, 0U);
    EXPECT_FLOAT_EQ(p->top_p, 1.0F);
    EXPECT_TRUE(p->is_greedy());
  }
  {
    // Explicit top_k = 0 and top_p = 1.0 disable filters from model defaults.
    SamplingOptions opt{};
    opt.temperature = 0.8F;
    opt.top_k = 0U;
    opt.top_p = 1.0F;
    opt.seed = 42ULL;
    auto p = resolve_sampling_policy(opt, qwen_defaults);
    ASSERT_TRUE(p) << p.error().detail;
    EXPECT_FLOAT_EQ(p->temperature, 0.8F);
    EXPECT_EQ(p->top_k, 0U);
    EXPECT_FLOAT_EQ(p->top_p, 1.0F);
    EXPECT_EQ(p->seed, 42ULL);
    EXPECT_TRUE(p->is_temperature_only());
  }
  {
    // Model defaults with do_sample = false yield greedy unless caller sets
    // positive temperature.
    models::GenerationDefaultsSpec greedy_defaults{};
    greedy_defaults.do_sample = false;
    greedy_defaults.temperature = 0.7;
    greedy_defaults.top_k = 20;
    auto p = resolve_sampling_policy({}, greedy_defaults);
    ASSERT_TRUE(p) << p.error().detail;
    EXPECT_FLOAT_EQ(p->temperature, 0.0F);
    EXPECT_TRUE(p->is_greedy());
  }
  // Invalid options rejected.
  {
    SamplingOptions bad{};
    bad.temperature = -0.5F;
    EXPECT_FALSE(resolve_sampling_policy(bad, qwen_defaults));
  }
  {
    SamplingOptions bad{};
    bad.top_p = 0.0F;
    EXPECT_FALSE(resolve_sampling_policy(bad, qwen_defaults));
  }
  {
    SamplingOptions bad{};
    bad.top_p = 1.05F;
    EXPECT_FALSE(resolve_sampling_policy(bad, qwen_defaults));
  }
  {
    ResolvedSamplingPolicy bad{};
    bad.temperature = 0.0F;
    bad.top_k = 5U;
    EXPECT_FALSE(validate_sampling_policy(bad));
  }

  // 2. HostScheduler + Session admission rejects invalid sampling options,
  //    binds resolved per-turn policy onto BatchRow::sampling, advances
  //    generation_index on committed predictions, and terminates without
  //    advancing past a refused decode step.
  SchedulerTestFixture f;
  f.model.generation_defaults = qwen_defaults;

  ExecutionRegistry reg;
  reg.add(std::make_shared<TestOnlyExecution>());
  ReservationLedger ledger(8 * kGiB, 8 * kGiB);
  WorkloadSettings ws;
  ws.worker_limit = 2;
  ws.max_batch_tokens = 32;
  ws.max_context_tokens = 256;
  ws.cache_budget_bytes = 64 * kMiB;
  const auto assessed = runtime::assess(f.model, f.device, reg, ws, ledger,
                                        f.tokenizer->resources());
  ASSERT_EQ(assessed.status, runtime::Assessment::Status::kEligible);
  ASSERT_TRUE(assessed.plan.has_value());

  auto exec = std::make_shared<ScriptedBatchExecutor>(
      ScriptedBatchExecutor::Config{.default_tokens = {65, 66, 67, 258}});
  std::atomic<bool> refuse_next_decode{false};
  ScriptedBatchExecutor::CallbackGuard guard(*exec);
  exec->set_refusal_predicate(
      [&](const ObservedSubmission& obs) -> std::optional<Error> {
        if (obs.phase == ExecutionPhase::kDecode &&
            refuse_next_decode.exchange(false, std::memory_order_acq_rel)) {
          Error err{};
          err.stage = Stage::kInference;
          err.code = ErrorCode::kBusy;
          err.retryability = Retryability::kTransient;
          err.detail = "injected transient decode refusal";
          return err;
        }
        return std::nullopt;
      });

  if (!assessed.plan.has_value()) {
    FAIL() << "expected eligible assessed plan";
  }
  EngineConfig cfg;
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.load_plan = assessed.plan.value();
  cfg.cache_pool = std::make_shared<SequenceCachePool>(4);
  cfg.batch_executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess) << sess.error().detail;

  // Invalid sampling options rejected at admission without dispatching GPU
  // work.
  GenerationOptions bad_opts;
  bad_opts.max_output_tokens = 2;
  bad_opts.sampling.top_p = 0.0F;
  auto rejected = (*sess)->submit(make_user_msg("bad"), bad_opts);
  EXPECT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_TRUE(exec->observed_submissions().empty());

  // Valid request with explicit seed + overrides observes generation_index
  // 0, 1, 2, 3 across first prediction + 3 decode steps.
  GenerationOptions good_opts;
  good_opts.max_output_tokens = 4;
  good_opts.sampling.temperature = 0.75F;
  good_opts.sampling.top_k = 12U;
  good_opts.sampling.top_p = 0.9F;
  good_opts.sampling.seed = 0x123456789ABCDEF0ULL;
  auto req = (*sess)->submit(make_user_msg("hello"), good_opts);
  ASSERT_TRUE(req) << req.error().detail;
  const auto& fin = req->wait();
  EXPECT_EQ(fin.finish_reason, FinishReason::kEosToken);

  std::vector<std::uint64_t> observed_gen_indices;
  for (const ObservedSubmission& s : exec->observed_submissions()) {
    for (const ObservedBatchRow& r : s.rows) {
      if (r.phase == BatchRowPhase::kProjectAndSample ||
          r.phase == BatchRowPhase::kDecodeStep) {
        EXPECT_FLOAT_EQ(r.sampling.temperature, 0.75F);
        EXPECT_EQ(r.sampling.top_k, 12U);
        EXPECT_FLOAT_EQ(r.sampling.top_p, 0.9F);
        EXPECT_EQ(r.sampling.seed, 0x123456789ABCDEF0ULL);
        observed_gen_indices.push_back(r.sampling.generation_index);
      }
    }
  }
  EXPECT_EQ(observed_gen_indices, (std::vector<std::uint64_t>{0, 1, 2, 3}));

  // Refused decode step leaves generation_index uncommitted (stops at 1, does
  // not advance past the refused prediction).
  const std::size_t before_refusal = exec->observed_submissions().size();
  refuse_next_decode.store(true, std::memory_order_release);
  auto sess2 = (*engine)->open_session({});
  ASSERT_TRUE(sess2) << sess2.error().detail;
  auto req2 = (*sess2)->submit(make_user_msg("retry-check"), good_opts);
  ASSERT_TRUE(req2) << req2.error().detail;
  EXPECT_EQ(req2->wait().finish_reason, FinishReason::kError);

  std::vector<std::uint64_t> refused_gen_indices;
  const auto all_obs = exec->observed_submissions();
  for (std::size_t i = before_refusal; i < all_obs.size(); ++i) {
    for (const ObservedBatchRow& r : all_obs[i].rows) {
      if (r.phase == BatchRowPhase::kProjectAndSample ||
          r.phase == BatchRowPhase::kDecodeStep) {
        refused_gen_indices.push_back(r.sampling.generation_index);
      }
    }
  }
  EXPECT_EQ(refused_gen_indices, (std::vector<std::uint64_t>{0, 1}));
}

namespace {

std::vector<std::uint32_t> to_vec(std::span<const std::uint32_t> s) {
  return std::vector<std::uint32_t>(s.begin(), s.end());
}

BatchCapabilities make_lookahead_capabilities(
    std::uint32_t max_in_flight = 2U) {
  BatchCapabilities caps{};
  caps.supports_decode_lookahead = true;
  caps.page_table_views_per_sequence = 2U;
  caps.max_in_flight_submissions = max_in_flight;
  caps.max_rows_per_batch = 8U;
  return caps;
}

EngineConfig make_lookahead_engine_config(
    const SchedulerTestFixture& f, std::shared_ptr<BatchExecutor> exec,
    std::shared_ptr<SequenceCachePool> pool, std::uint32_t worker_limit = 1U,
    std::optional<std::size_t> max_output_queue_bytes = std::nullopt) {
  EngineConfig cfg{};
  cfg.model = f.model;
  cfg.tokenizer = f.tokenizer;
  cfg.worker_limit = worker_limit;
  cfg.max_context_tokens = 256;
  cfg.max_in_flight_requests = 4;
  cfg.max_output_queue_bytes = max_output_queue_bytes;
  cfg.cache_pool = std::move(pool);
  cfg.batch_executor = std::move(exec);
  return cfg;
}

struct PairHoldState {
  std::atomic<std::uint64_t> prod_id{0};
  std::atomic<std::uint64_t> prov_id{0};
  std::vector<std::uint32_t> scripted_seq;
};

void install_first_pair_hold(ScriptedBatchExecutor& exec,
                             const std::shared_ptr<PairHoldState>& st) {
  exec.set_hold_predicate([st](const ObservedSubmission& obs) {
    if (obs.phase != ExecutionPhase::kDecode || obs.rows.size() != 1U) {
      return false;
    }
    const ObservedBatchRow& r = obs.rows[0];
    if (!r.lookahead_input.has_value()) {
      std::uint64_t expected = 0ULL;
      return st->prod_id.compare_exchange_strong(expected, obs.submission_id,
                                                 std::memory_order_acq_rel);
    }
    std::uint64_t expected = 0ULL;
    return st->prov_id.compare_exchange_strong(expected, obs.submission_id,
                                               std::memory_order_acq_rel);
  });
}

void install_gen_index_script(ScriptedBatchExecutor& exec,
                              const std::shared_ptr<PairHoldState>& st) {
  exec.set_outcome_hook([st](const ObservedSubmission& obs, std::size_t row_idx,
                             BatchRowOutcome& out) {
    if (out.produced_token && !st->scripted_seq.empty()) {
      const std::uint64_t gidx = obs.rows[row_idx].sampling.generation_index;
      out.sampled_token_id = st->scripted_seq[std::min<std::size_t>(
          gidx, st->scripted_seq.size() - 1U)];
    }
  });
}

}  // namespace

// Contract: Single-row Metal decode lookahead queues at most one provisional
// successor at P+1 using the producer's complete device selected-ID lease and
// a distinct page-table view while the producer is in flight; out-of-order
// completion (successor finishing before producer) buffers the provisional
// result and retires tokens in exact generation order with exact
// `(seed, generation_index)` draw coordinates.
TEST(SchedulerContractTest,
     DecodeLookaheadOverlapReversedCompletionAndDrawCoordinates) {
  SchedulerTestFixture f(256);

  ScriptedBatchExecutor::Config ecfg{};
  ecfg.capabilities = make_lookahead_capabilities(2U);
  ecfg.default_tokens = {65, 66, 67, 68, 258};  // "ABCD" + EOS
  ecfg.report_next_token_logits_on_decode = true;
  auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
  ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

  auto st = std::make_shared<PairHoldState>();
  st->scripted_seq = {65, 66, 67, 68, 258};
  install_gen_index_script(*exec, st);
  install_first_pair_hold(*exec, st);

  auto pool = std::make_shared<SequenceCachePool>(8);
  auto engine = InferenceEngine::create(
      make_lookahead_engine_config(f, exec, pool, /*worker_limit=*/2U));
  ASSERT_TRUE(engine) << engine.error().detail;

  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess) << sess.error().detail;

  GenerationOptions gopts{};
  gopts.max_output_tokens = 8;
  gopts.sampling.temperature = 0.7F;
  gopts.sampling.top_k = 16U;
  gopts.sampling.top_p = 0.9F;
  gopts.sampling.seed = 0x55AAULL;

  auto req = (*sess)->submit(make_user_msg("hello"), gopts);
  ASSERT_TRUE(req) << req.error().detail;
  // Unwind holds BEFORE `~GenerationRequest` waits on turn drain.
  ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

  // Both producer and provisional successor must overlap in flight.
  ASSERT_TRUE(exec->wait_for_held_count(2U));
  const std::uint64_t prod_id = st->prod_id.load(std::memory_order_acquire);
  const std::uint64_t prov_id = st->prov_id.load(std::memory_order_acquire);
  ASSERT_NE(prod_id, 0ULL);
  ASSERT_NE(prov_id, 0ULL);

  // Verify structural lookahead contract on the overlapping pair.
  {
    const auto obs = exec->observed_submissions();
    const ObservedSubmission* prod_sub = nullptr;
    const ObservedSubmission* prov_sub = nullptr;
    for (const auto& s : obs) {
      if (s.submission_id == prod_id) prod_sub = &s;
      if (s.submission_id == prov_id) prov_sub = &s;
    }
    ASSERT_NE(prod_sub, nullptr);
    ASSERT_NE(prov_sub, nullptr);
    ASSERT_EQ(prod_sub->rows.size(), 1U);
    ASSERT_EQ(prov_sub->rows.size(), 1U);
    const auto& pr = prod_sub->rows[0];
    const auto& vr = prov_sub->rows[0];

    // Overlapping submission & distinct page-table views.
    EXPECT_NE(std::find(prov_sub->concurrent_submission_ids.begin(),
                        prov_sub->concurrent_submission_ids.end(), prod_id),
              prov_sub->concurrent_submission_ids.end());
    EXPECT_NE(pr.page_table_view, vr.page_table_view);
    EXPECT_EQ(vr.start_position, pr.start_position + 1ULL);
    EXPECT_TRUE(vr.input_tokens.empty());
    EXPECT_EQ(vr.valid_tokens, 1U);
    if (!vr.lookahead_input.has_value()) {
      FAIL() << "expected lookahead_input on provisional row";
      return;
    }
    const DecodeLookaheadInput& li = *vr.lookahead_input;
    EXPECT_EQ(li.producer_submission_id, prod_id);
    EXPECT_EQ(li.producer_row_index, 0U);
    EXPECT_EQ(vr.sampling.seed, 0x55AAULL);
    EXPECT_EQ(vr.sampling.generation_index,
              pr.sampling.generation_index + 1ULL);
    // Provisional step must NOT target the turn's retained logits slot.
    EXPECT_FALSE(vr.private_retained_logits_slot.has_value());
    EXPECT_FALSE(vr.private_retained_logits_binding.has_value());

    // Producer's complete writable selected-ID lease must equal the
    // successor's read lease AND appear verbatim in `prov_sub->scratch_leases`.
    // Only that exact lease is exempt from writable disjointness checks.
    std::optional<BatchScratchLease> prod_pred_lease;
    for (const auto& l : prod_sub->scratch_leases) {
      if (l.phase == ExecutionPhase::kProjectAndSample &&
          l.role == ScratchBufferRole::kPrediction) {
        prod_pred_lease = l;
      }
    }
    if (!prod_pred_lease.has_value()) {
      FAIL() << "expected producer kPrediction selected-ID lease";
      return;
    }
    const BatchScratchLease& prod_sid = *prod_pred_lease;
    EXPECT_EQ(li.selected_id_lease, prod_sid);
    EXPECT_NE(std::find(prov_sub->scratch_leases.begin(),
                        prov_sub->scratch_leases.end(), prod_sid),
              prov_sub->scratch_leases.end())
        << "successor submission must retain the complete producer "
           "selected-ID lease";
    for (const auto& vl : prov_sub->scratch_leases) {
      if (vl == prod_sid) {
        continue;  // Exempt only the exact producer read lease.
      }
      for (const auto& pl : prod_sub->scratch_leases) {
        EXPECT_TRUE(scratch_disjoint(vl, pl))
            << "provisional writable lease overlaps producer lease";
      }
    }
  }

  // Release PROVISIONAL FIRST (reversed completion!), wait until only producer
  // remains in flight, verify turn is still not finished, then release
  // producer and verify exact-once ordered delivery.
  ASSERT_TRUE(exec->release_submission(prov_id));
  ASSERT_TRUE(exec->wait_for_observed(
      [&](const auto&) { return exec->current_in_flight() == 1U; }));
  EXPECT_FALSE(req->done());

  ASSERT_TRUE(exec->release_submission(prod_id));
  const auto& fin = req->wait();
  EXPECT_EQ(fin.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(to_vec(fin.generated_token_ids),
            (std::vector<std::uint32_t>{65, 66, 67, 68, 258}));
  EXPECT_TRUE(fin.turn_committed);

  // Verify draw coordinates across all observed predictions: committed
  // predictions 0..4 appear in exact monotonic order, plus at most one
  // speculative lookahead submission at generation_index 5 (queued while the
  // EOS-producing step 4 was in flight and discarded upon EOS).
  std::vector<std::uint64_t> gen_indices;
  std::vector<bool> is_lookahead;
  for (const auto& s : exec->observed_submissions()) {
    for (const auto& r : s.rows) {
      if (r.phase == BatchRowPhase::kProjectAndSample ||
          r.phase == BatchRowPhase::kDecodeStep) {
        gen_indices.push_back(r.sampling.generation_index);
        is_lookahead.push_back(r.lookahead_input.has_value());
      }
    }
  }
  ASSERT_GE(gen_indices.size(), 5U);
  ASSERT_LE(gen_indices.size(), 6U);
  EXPECT_EQ(
      std::vector<std::uint64_t>(gen_indices.begin(), gen_indices.begin() + 5),
      (std::vector<std::uint64_t>{0, 1, 2, 3, 4}));
  if (gen_indices.size() == 6U) {
    EXPECT_EQ(gen_indices[5], 5U);
    EXPECT_TRUE(is_lookahead[5]);
  }
  EXPECT_TRUE(exec->wait_for_in_flight_zero());
}

// Contract: Stopping on the producer's selected token (EOS) while a
// provisional successor at P+1 crosses a KV page boundary discards its token
// and extra KV tail page, commits exact processed length P+1, and returns the
// unused tail page to the pool for reuse — both when the provisional is still
// in flight on EOS (drain path) AND when the provisional already completed
// BEFORE the producer returns EOS (pre-completed tail discard path).
TEST(SchedulerContractTest,
     DecodeLookaheadStopDiscardPageBoundaryTailReleaseAndReuse) {
  SchedulerTestFixture f(256);

  // Choose a prompt whose encoded length is 31 so P = 31: producer consumes
  // token at P = 31 (filling page 1 of 16 tokens -> P+1 = 32, exactly 2 full
  // pages) while provisional consumes at P+1 = 32 (first slot of page 2!).
  std::string prompt_text = "x";
  std::vector<std::uint32_t> prompt_ids = f.encode_single_user(prompt_text);
  while (prompt_ids.size() < 31U) {
    prompt_text.push_back('a');
    prompt_ids = f.encode_single_user(prompt_text);
  }
  ASSERT_EQ(prompt_ids.size(), 31U);

  auto run_page_boundary_eos_case = [&](bool complete_provisional_first) {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    // gen_idx 0 -> 65 ('A'); gen_idx 1 (producer at pos 31) -> 258 (EOS, stops
    // at processed=32!); gen_idx 2 (provisional at pos 32 on page 2) -> 90
    // ('Z', MUST be discarded!).
    ecfg.default_tokens = {65, 258, 90};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    auto st = std::make_shared<PairHoldState>();
    st->scripted_seq = {65, 258, 90};
    install_gen_index_script(*exec, st);
    install_first_pair_hold(*exec, st);

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto engine = InferenceEngine::create(
        make_lookahead_engine_config(f, exec, pool, /*worker_limit=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 8;
    auto req = (*sess)->submit(make_user_msg(prompt_text), gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    ASSERT_TRUE(exec->wait_for_held_count(2U));
    const std::uint64_t prod_id = st->prod_id.load(std::memory_order_acquire);
    const std::uint64_t prov_id = st->prov_id.load(std::memory_order_acquire);
    ASSERT_NE(prod_id, 0ULL);
    ASSERT_NE(prov_id, 0ULL);

    if (complete_provisional_first) {
      // Complete provisional successor BEFORE producer returns EOS.
      ASSERT_TRUE(exec->release_submission(prov_id));
      ASSERT_TRUE(exec->wait_for_observed(
          [&](const auto&) { return exec->current_in_flight() == 1U; }));
      EXPECT_FALSE(req->done());

      // Now release producer -> EOS suppresses buffered provisional token 90
      // and discards the page-2 tail.
      ASSERT_TRUE(exec->release_submission(prod_id));
    } else {
      // Release producer (EOS) first while provisional is still in flight.
      ASSERT_TRUE(exec->release_submission(prod_id));
      ASSERT_TRUE(exec->wait_for_observed(
          [&](const auto&) { return exec->current_in_flight() == 1U; }));
      // Turn MUST wait for provisional to drain before publishing terminal.
      EXPECT_FALSE(req->done());

      ASSERT_TRUE(exec->release_submission(prov_id));
    }

    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(to_vec(fin.generated_token_ids),
              (std::vector<std::uint32_t>{65, 258}));
    EXPECT_TRUE(fin.turn_committed);
    EXPECT_EQ(pool->live_count(), 1U);
    EXPECT_EQ(pool->live_tokens(), 32U);  // 31 prompt + 1 consumed decode.
    EXPECT_EQ(pool->pinned_tokens(), 0U);
    EXPECT_TRUE(exec->wait_for_in_flight_zero());

    // Turn 2 on the same session resumes from the 32-token two-page cache
    // cleanly without leaking the discarded page-2 tail.
    exec->clear_callbacks();
    exec->set_turn_tokens(2ULL, {66, 258});
    auto req2 = (*sess)->submit(make_user_msg("next"), gopts);
    ASSERT_TRUE(req2) << req2.error().detail;
    const auto& fin2 = req2->wait();
    EXPECT_EQ(fin2.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(to_vec(fin2.generated_token_ids),
              (std::vector<std::uint32_t>{66, 258}));
    EXPECT_FALSE(fin2.resume_plan.full_recompute);
    EXPECT_EQ(fin2.resume_plan.resume_position, 32U);
    EXPECT_EQ(pool->pinned_tokens(), 0U);
  };

  run_page_boundary_eos_case(/*complete_provisional_first=*/false);
  run_page_boundary_eos_case(/*complete_provisional_first=*/true);
}

// Contract: Cancellation suppresses both producer and provisional results and
// drains device work before finalizing; producer failure discards both results
// and drains provisional work; promoted successor failure follows ordinary
// failure handling without advancing state past the producer's position.
TEST(SchedulerContractTest,
     DecodeLookaheadCancelDrainProducerFailureAndPromotedFailure) {
  SchedulerTestFixture f(256);

  // 1. Cancellation while both producer and provisional are in flight.
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    ecfg.default_tokens = {65, 66, 67, 68, 258};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    auto st = std::make_shared<PairHoldState>();
    install_first_pair_hold(*exec, st);

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto engine = InferenceEngine::create(
        make_lookahead_engine_config(f, exec, pool, /*worker_limit=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    auto sess = (*engine)->open_session({});
    ASSERT_TRUE(sess) << sess.error().detail;
    GenerationOptions gopts{};
    gopts.max_output_tokens = 8;
    auto req = (*sess)->submit(make_user_msg("cancel-me"), gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    ASSERT_TRUE(exec->wait_for_held_count(2U));
    req->cancel();
    // Release producer first -> still waiting for provisional to drain.
    ASSERT_TRUE(
        exec->release_submission(st->prod_id.load(std::memory_order_acquire)));
    ASSERT_TRUE(exec->wait_for_observed(
        [&](const auto&) { return exec->current_in_flight() == 1U; }));
    EXPECT_FALSE(req->done());

    ASSERT_TRUE(
        exec->release_submission(st->prov_id.load(std::memory_order_acquire)));
    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(fin.turn_committed);
    EXPECT_EQ(pool->pinned_tokens(), 0U);
    EXPECT_EQ(pool->live_count(), 0U);
    EXPECT_TRUE(exec->wait_for_in_flight_zero());
  }

  // 2. Producer failure while provisional is in flight -> drains provisional
  //    and discards both results cleanly.
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    ecfg.default_tokens = {65, 66, 67, 258};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    auto st = std::make_shared<PairHoldState>();
    install_first_pair_hold(*exec, st);
    exec->set_failure_predicate(
        [](const ObservedSubmission& obs) -> std::optional<FailureScript> {
          if (obs.phase == ExecutionPhase::kDecode && obs.rows.size() == 1U &&
              !obs.rows[0].lookahead_input.has_value()) {
            FailureScript fs{};
            fs.error_code = ErrorCode::kIo;
            fs.retryability = Retryability::kTransient;
            fs.detail = "producer gpu fault";
            return fs;
          }
          return std::nullopt;
        });

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto engine = InferenceEngine::create(
        make_lookahead_engine_config(f, exec, pool, /*worker_limit=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 8;
    const PromptMessage msg = make_user_msg("fail-producer");
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    ASSERT_TRUE(exec->wait_for_held_count(2U));
    ASSERT_TRUE(
        exec->release_submission(st->prod_id.load(std::memory_order_acquire)));
    ASSERT_TRUE(exec->wait_for_observed(
        [&](const auto&) { return exec->current_in_flight() == 1U; }));
    EXPECT_FALSE(req->done());

    ASSERT_TRUE(
        exec->release_submission(st->prov_id.load(std::memory_order_acquire)));
    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kError);
    EXPECT_TRUE(fin.has_error);
    EXPECT_EQ(fin.error_code, ErrorCode::kIo);
    EXPECT_EQ(pool->pinned_tokens(), 0U);
    EXPECT_TRUE(exec->wait_for_in_flight_zero());
  }

  // 3. Promoted successor failure (buffered before promotion) reports ordinary
  //    turn error after producer's token is delivered and worker continues.
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    ecfg.default_tokens = {65, 66, 67, 258};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    auto st = std::make_shared<PairHoldState>();
    install_first_pair_hold(*exec, st);
    exec->set_failure_predicate(
        [](const ObservedSubmission& obs) -> std::optional<FailureScript> {
          if (obs.phase == ExecutionPhase::kDecode && obs.rows.size() == 1U &&
              obs.rows[0].lookahead_input.has_value()) {
            FailureScript fs{};
            fs.error_code = ErrorCode::kIo;
            fs.retryability = Retryability::kTransient;
            fs.detail = "promoted successor fault";
            return fs;
          }
          return std::nullopt;
        });

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto engine = InferenceEngine::create(
        make_lookahead_engine_config(f, exec, pool, /*worker_limit=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 8;
    const PromptMessage msg = make_user_msg("fail-successor");
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    ASSERT_TRUE(exec->wait_for_held_count(2U));
    // Release failing provisional first (buffered), then succeeding producer.
    ASSERT_TRUE(
        exec->release_submission(st->prov_id.load(std::memory_order_acquire)));
    ASSERT_TRUE(exec->wait_for_observed(
        [&](const auto&) { return exec->current_in_flight() == 1U; }));
    ASSERT_TRUE(
        exec->release_submission(st->prod_id.load(std::memory_order_acquire)));

    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kError);
    ASSERT_TRUE(fin.has_error);
    EXPECT_EQ(fin.error_detail, "promoted successor fault");
    EXPECT_EQ(to_vec(fin.generated_token_ids),
              (std::vector<std::uint32_t>{65, 66}));
    EXPECT_TRUE(exec->wait_for_in_flight_zero());
  }
}

// Contract: Immediate refusal of a provisional lookahead step preserves the
// producer and falls back to ordinary decode without duplicate tokens; output
// limits and full-ring backpressure suppress extra lookahead until the ring
// drains; and competing work makes progress while yielding further lookahead.
TEST(SchedulerContractTest,
     DecodeLookaheadRefusalFallbackLimitsBackpressureAndFairnessYield) {
  SchedulerTestFixture f(256);

  // 1. Immediate refusal of provisional lookahead keeps producer intact and
  //    falls back cleanly to ordinary scheduling without duplicate tokens.
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    ecfg.default_tokens = {65, 66, 67, 258};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    struct RefusalState {
      std::atomic<bool> refuse_first_provisional{true};
      std::atomic<bool> held_producer{false};
    };
    auto rst = std::make_shared<RefusalState>();
    exec->set_hold_predicate([rst](const ObservedSubmission& obs) {
      if (obs.phase == ExecutionPhase::kDecode && obs.rows.size() == 1U &&
          !obs.rows[0].lookahead_input.has_value() &&
          !rst->held_producer.exchange(true, std::memory_order_acq_rel)) {
        return true;
      }
      return false;
    });
    exec->set_refusal_predicate(
        [rst](const ObservedSubmission& obs) -> std::optional<Error> {
          if (obs.phase == ExecutionPhase::kDecode && obs.rows.size() == 1U &&
              obs.rows[0].lookahead_input.has_value() &&
              rst->refuse_first_provisional.exchange(
                  false, std::memory_order_acq_rel)) {
            Error err{};
            err.stage = Stage::kInference;
            err.code = ErrorCode::kBusy;
            err.retryability = Retryability::kTransient;
            err.detail = "provisional busy refusal";
            return err;
          }
          return std::nullopt;
        });

    auto pool = std::make_shared<SequenceCachePool>(8);
    auto engine = InferenceEngine::create(
        make_lookahead_engine_config(f, exec, pool, /*worker_limit=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 6;
    const PromptMessage msg = make_user_msg("refuse-prov");
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    ASSERT_TRUE(exec->wait_for_observed([](const auto& obs) {
      for (const auto& s : obs) {
        if (s.refused && s.rows.size() == 1U &&
            s.rows[0].lookahead_input.has_value()) {
          return true;
        }
      }
      return false;
    }));
    exec->release_all_holds();

    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(to_vec(fin.generated_token_ids),
              (std::vector<std::uint32_t>{65, 66, 67, 258}));
  }

  // 2. Output limit (`max_output_tokens == 2`): decode #1 produces token #2
  //    (the final allowed token), so NO provisional lookahead is issued.
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    ecfg.default_tokens = {65, 66, 67, 68};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    exec->set_hold_predicate([](const ObservedSubmission& obs) {
      return obs.phase == ExecutionPhase::kDecode;
    });

    auto engine = InferenceEngine::create(make_lookahead_engine_config(
        f, exec, std::make_shared<SequenceCachePool>(4), /*worker_limit=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 2;
    const PromptMessage msg = make_user_msg("limit-two");
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    ASSERT_TRUE(exec->wait_for_held_count(1U));
    exec->release_all_holds();
    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kTokenLimit);
    EXPECT_EQ(to_vec(fin.generated_token_ids),
              (std::vector<std::uint32_t>{65, 66}));

    for (const auto& s : exec->observed_submissions()) {
      for (const auto& r : s.rows) {
        EXPECT_FALSE(r.lookahead_input.has_value());
      }
    }
  }

  // 3. Output-ring backpressure with a held producer while the ring is full:
  //    - With ring capacity 1 byte, each visible single-byte token ('A', 'B',
  //      'C') fills the ring to 1/1 BEFORE `ack_token` triggers the next held
  //      decode producer (`gidx = 1, 2, 3`), guaranteeing happens-before
  //      ring-full state while each producer is held in flight.
  //    - Backpressure MUST suppress lookahead (`gidx = 2, 3`) while the ring
  //      is full.
  //    - Once the ring is drained to 0/1 and `gidx = 3` emits a skipped
  //      special token (leaving ring at 0/1), `gidx = 4` resumes issuing
  //      lookahead (`gidx = 5`).
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(2U);
    // 'A', 'B', 'C', <|im_start|> (skipped special, 0 bytes), 'D', 'E', EOS.
    const std::vector<std::uint32_t> bp_seq = {65, 66, 67, 257, 68, 69, 258};
    ecfg.default_tokens = bp_seq;
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    struct BpState {
      std::vector<std::uint32_t> seq;
      std::array<std::atomic<std::uint64_t>, 8> sub_by_gidx{};
    };
    auto bp = std::make_shared<BpState>();
    bp->seq = bp_seq;
    exec->set_outcome_hook([bp](const ObservedSubmission& obs,
                                std::size_t row_idx, BatchRowOutcome& out) {
      if (out.produced_token) {
        const std::uint64_t gidx = obs.rows[row_idx].sampling.generation_index;
        out.sampled_token_id =
            bp->seq[std::min<std::size_t>(gidx, bp->seq.size() - 1U)];
      }
    });
    exec->set_hold_predicate([bp](const ObservedSubmission& obs) {
      if (obs.phase != ExecutionPhase::kDecode || obs.rows.size() != 1U) {
        return false;
      }
      const std::uint64_t gidx = obs.rows[0].sampling.generation_index;
      if (gidx < bp->sub_by_gidx.size()) {
        bp->sub_by_gidx[gidx].store(obs.submission_id,
                                    std::memory_order_release);
      }
      return gidx >= 1ULL && gidx <= 4ULL;
    });

    auto engine = InferenceEngine::create(make_lookahead_engine_config(
        f, exec, std::make_shared<SequenceCachePool>(4), /*worker_limit=*/1U,
        /*max_output_queue_bytes=*/1U));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 10;
    gopts.skip_special_tokens = true;
    const PromptMessage msg = make_user_msg("backpressure");
    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    ASSERT_TRUE(req) << req.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard(*exec);

    auto has_decode_gidx = [](const std::vector<ObservedSubmission>& obs,
                              std::uint64_t gidx, bool require_lookahead) {
      for (const auto& s : obs) {
        if (s.phase == ExecutionPhase::kDecode && s.rows.size() == 1U &&
            s.rows[0].sampling.generation_index == gidx &&
            (!require_lookahead || s.rows[0].lookahead_input.has_value())) {
          return true;
        }
      }
      return false;
    };

    std::array<char, 1> one_byte{};
    std::string streamed;

    // Step 1: 'A' filled the 1-byte ring BEFORE gidx=1 was submitted and held.
    ASSERT_TRUE(exec->wait_for_observed(
        [&](const auto& obs) { return has_decode_gidx(obs, 1ULL, false); }));
    EXPECT_EQ(req->queued_output_bytes(), 1U);
    ASSERT_TRUE(exec->release_submission(
        bp->sub_by_gidx[1].load(std::memory_order_acquire)));
    ASSERT_TRUE(exec->wait_for_observed([&](const auto& obs) {
      return exec->current_in_flight() == 0U ||
             has_decode_gidx(obs, 2ULL, true);
    }));

    // Drain 'A' -> worker writes 'B' (ring 1/1 full) BEFORE gidx=2 submits.
    auto n1 = req->next_output(one_byte);
    if (!n1.has_value()) {
      FAIL() << "expected 'A' output byte";
      return;
    }
    ASSERT_EQ(*n1, 1U);
    streamed.push_back(one_byte[0]);

    ASSERT_TRUE(exec->wait_for_observed(
        [&](const auto& obs) { return has_decode_gidx(obs, 2ULL, false); }));
    ASSERT_TRUE(exec->release_submission(
        bp->sub_by_gidx[2].load(std::memory_order_acquire)));
    ASSERT_TRUE(exec->wait_for_observed([&](const auto& obs) {
      return exec->current_in_flight() == 0U ||
             has_decode_gidx(obs, 3ULL, true);
    }));

    // Drain 'B' -> worker writes 'C' (ring 1/1 full) BEFORE gidx=3 submits.
    auto n2 = req->next_output(one_byte);
    if (!n2.has_value()) {
      FAIL() << "expected 'B' output byte";
      return;
    }
    ASSERT_EQ(*n2, 1U);
    streamed.push_back(one_byte[0]);

    ASSERT_TRUE(exec->wait_for_observed(
        [&](const auto& obs) { return has_decode_gidx(obs, 3ULL, false); }));

    // Verify ZERO lookahead was issued for gidx=2 or gidx=3 while ring was 1/1.
    {
      const auto obs = exec->observed_submissions();
      EXPECT_FALSE(has_decode_gidx(obs, 2ULL, true))
          << "backpressure must suppress lookahead while output ring is full";
      EXPECT_FALSE(has_decode_gidx(obs, 3ULL, true))
          << "backpressure must suppress lookahead while output ring is full";
    }

    // Drain 'C' so ring is 0/1 empty, then release gidx=3 (skipped special
    // token -> 0 bytes emitted, ring stays 0/1 empty). gidx=4 (held) MUST
    // resume issuing lookahead gidx=5!
    auto n3 = req->next_output(one_byte);
    if (!n3.has_value()) {
      FAIL() << "expected 'C' output byte";
      return;
    }
    ASSERT_EQ(*n3, 1U);
    streamed.push_back(one_byte[0]);
    EXPECT_EQ(streamed, "ABC");
    EXPECT_EQ(req->queued_output_bytes(), 0U);

    ASSERT_TRUE(exec->release_submission(
        bp->sub_by_gidx[3].load(std::memory_order_acquire)));

    ASSERT_TRUE(exec->wait_for_observed([&](const auto& obs) {
      return has_decode_gidx(obs, 5ULL, true);
    })) << "lookahead should resume after output ring drains";

    exec->release_all_holds();
    streamed += drain_stream(*req);
    const auto& fin = req->wait();
    EXPECT_EQ(fin.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(streamed, "ABCDE");
    EXPECT_EQ(to_vec(fin.generated_token_ids), bp->seq);
  }

  // 4. Competing work fairness: with max_in_flight=3 (leaving a free slot
  //    even while B is held active and A has a decode in flight), hold B
  //    active while A advances through multiple decode steps; B must make
  //    progress and A must yield ALL further lookahead while B is active.
  {
    ScriptedBatchExecutor::Config ecfg{};
    ecfg.capabilities = make_lookahead_capabilities(/*max_in_flight=*/3U);
    ecfg.default_tokens = {65, 66, 67, 68, 69, 258};
    auto exec = std::make_shared<ScriptedBatchExecutor>(ecfg);
    ScriptedBatchExecutor::CallbackGuard cb_guard(*exec);

    struct FairnessState {
      std::vector<std::uint32_t> seq = {65, 66, 67, 68, 69, 258};
      std::atomic<std::uint64_t> turn_a_id{0};
      std::atomic<std::uint64_t> turn_b_id{0};
      std::atomic<std::uint64_t> a_dec1_sub{0};
      std::atomic<std::uint64_t> a_dec3_sub{0};
      std::atomic<std::uint64_t> a_dec4_sub{0};
      std::atomic<std::uint64_t> b_proj_sub{0};
    };
    auto fst = std::make_shared<FairnessState>();
    exec->set_outcome_hook([fst](const ObservedSubmission& obs,
                                 std::size_t row_idx, BatchRowOutcome& out) {
      if (out.produced_token) {
        const std::uint64_t gidx = obs.rows[row_idx].sampling.generation_index;
        out.sampled_token_id =
            fst->seq[std::min<std::size_t>(gidx, fst->seq.size() - 1U)];
      }
    });
    exec->set_hold_predicate([fst](const ObservedSubmission& obs) {
      for (const auto& r : obs.rows) {
        if (r.phase == BatchRowPhase::kPrefillChunk) {
          std::uint64_t expected = 0ULL;
          if (!fst->turn_a_id.compare_exchange_strong(
                  expected, r.turn_id, std::memory_order_acq_rel) &&
              r.turn_id != fst->turn_a_id.load(std::memory_order_acquire)) {
            std::uint64_t exp_b = 0ULL;
            fst->turn_b_id.compare_exchange_strong(exp_b, r.turn_id,
                                                   std::memory_order_acq_rel);
          }
        }
      }
      const std::uint64_t a_id = fst->turn_a_id.load(std::memory_order_acquire);
      const std::uint64_t b_id = fst->turn_b_id.load(std::memory_order_acquire);
      // Hold competing turn B at its first prediction (kProjectAndSample) so B
      // has made progress through prefill and remains actively contending while
      // leaving a free submission slot for turn A.
      if (obs.phase == ExecutionPhase::kProjectAndSample &&
          obs.rows.size() == 1U && b_id != 0ULL &&
          obs.rows[0].turn_id == b_id) {
        fst->b_proj_sub.store(obs.submission_id, std::memory_order_release);
        return true;
      }
      if (obs.phase != ExecutionPhase::kDecode || obs.rows.size() != 1U) {
        return false;
      }
      const ObservedBatchRow& r = obs.rows[0];
      if (r.turn_id == a_id) {
        if (!r.lookahead_input.has_value() &&
            r.sampling.generation_index == 1ULL) {
          fst->a_dec1_sub.store(obs.submission_id, std::memory_order_release);
          return true;
        }
        if (r.sampling.generation_index == 3ULL) {
          fst->a_dec3_sub.store(obs.submission_id, std::memory_order_release);
          return true;
        }
        if (r.sampling.generation_index == 4ULL) {
          fst->a_dec4_sub.store(obs.submission_id, std::memory_order_release);
          return true;
        }
      }
      return false;
    });

    auto engine = InferenceEngine::create(make_lookahead_engine_config(
        f, exec, std::make_shared<SequenceCachePool>(8), /*worker_limit=*/2U));
    ASSERT_TRUE(engine) << engine.error().detail;

    GenerationOptions gopts{};
    gopts.max_output_tokens = 8;
    const PromptMessage msg_a = make_user_msg("turn-a-fairness");
    auto req_a = (*engine)->generate(std::span(&msg_a, 1), {}, gopts);
    ASSERT_TRUE(req_a) << req_a.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard_a(*exec);

    // Wait for solo turn A to hold decode #1 and submit its lookahead #2.
    ASSERT_TRUE(exec->wait_for_observed([](const auto& obs) {
      for (const auto& s : obs) {
        if (s.phase == ExecutionPhase::kDecode && s.rows.size() == 1U &&
            s.rows[0].lookahead_input.has_value()) {
          return true;
        }
      }
      return false;
    }));

    // Submit competing turn B; B's prefill must run and reach held
    // kProjectAndSample while A's decode #1 is held, proving B gets priority.
    const PromptMessage msg_b = make_user_msg("turn-b-competing");
    auto req_b = (*engine)->generate(std::span(&msg_b, 1), {}, gopts);
    ASSERT_TRUE(req_b) << req_b.error().detail;
    ScriptedBatchExecutor::ReleaseGuard rel_guard_b(*exec);

    ASSERT_TRUE(exec->wait_for_observed([&](const auto&) {
      return fst->b_proj_sub.load(std::memory_order_acquire) != 0ULL;
    }));

    // Release A's decode #1 so A advances through decode #3, #4, #5 to
    // completion while B remains actively held at kProjectAndSample (with 1 of
    // 3 submission slots still free!).
    const std::uint64_t a1 = fst->a_dec1_sub.load(std::memory_order_acquire);
    ASSERT_NE(a1, 0ULL);
    ASSERT_TRUE(exec->release_submission(a1));

    ASSERT_TRUE(exec->wait_for_observed([&](const auto&) {
      return fst->a_dec3_sub.load(std::memory_order_acquire) != 0ULL;
    }));
    ASSERT_TRUE(exec->release_submission(
        fst->a_dec3_sub.load(std::memory_order_acquire)));

    ASSERT_TRUE(exec->wait_for_observed([&](const auto&) {
      return fst->a_dec4_sub.load(std::memory_order_acquire) != 0ULL;
    }));
    ASSERT_TRUE(exec->release_submission(
        fst->a_dec4_sub.load(std::memory_order_acquire)));

    // Turn A finishes completely while Turn B is STILL held at first predict.
    const auto& fin_a = req_a->wait();
    EXPECT_EQ(fin_a.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(to_vec(fin_a.generated_token_ids), fst->seq);

    // Now release Turn B and verify it completes identically.
    ASSERT_TRUE(exec->release_submission(
        fst->b_proj_sub.load(std::memory_order_acquire)));
    const auto& fin_b = req_b->wait();
    EXPECT_EQ(fin_b.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(to_vec(fin_b.generated_token_ids), fst->seq);

    // Inspect observed submissions: lookahead occurred while A was solo,
    // B made progress through prefill + first prediction, and ZERO lookahead
    // submissions were issued for either turn while both turns were active.
    const auto obs = exec->observed_submissions();
    const std::uint64_t a_id = fst->turn_a_id.load(std::memory_order_acquire);
    const std::uint64_t b_id = fst->turn_b_id.load(std::memory_order_acquire);
    ASSERT_NE(a_id, 0ULL);
    ASSERT_NE(b_id, 0ULL);

    std::size_t first_b_idx = obs.size();
    std::size_t last_a_idx = 0;
    for (std::size_t i = 0; i < obs.size(); ++i) {
      for (const auto& r : obs[i].rows) {
        if (r.turn_id == b_id) {
          first_b_idx = std::min(first_b_idx, i);
        }
        if (r.turn_id == a_id) {
          last_a_idx = std::max(last_a_idx, i);
        }
      }
    }
    ASSERT_LT(first_b_idx, obs.size());
    ASSERT_GT(last_a_idx, first_b_idx);
    bool saw_la_before_b = false;
    bool saw_any_la_during_contention = false;
    for (std::size_t i = 0; i < obs.size(); ++i) {
      if (obs[i].rows.size() != 1U ||
          !obs[i].rows[0].lookahead_input.has_value()) {
        continue;
      }
      if (i < first_b_idx && obs[i].rows[0].turn_id == a_id) {
        saw_la_before_b = true;
      }
      if (i >= first_b_idx && i <= last_a_idx) {
        saw_any_la_during_contention = true;
      }
    }
    EXPECT_TRUE(saw_la_before_b);
    EXPECT_FALSE(saw_any_la_during_contention)
        << "coordinator must yield further lookahead while competing work is "
           "active";
  }
}

}  // namespace
}  // namespace metallm::inference
