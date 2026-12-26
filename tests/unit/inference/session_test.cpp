#include "metallm/inference/session.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/files.hpp"
#include "core/sha256.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "models/store/store_internal.hpp"
#include "support/fixtures.hpp"
#include "support/minimal_tokenizer_fixture.hpp"

namespace metallm::inference {
namespace {

using models::ContainerFormat;
using models::FileRole;
using models::ManifestFile;
using models::ModelStore;
using models::ResolvedModel;
using models::SourceIdentity;
using models::StateResetPolicy;
using models::StateRole;
using models::StateSpec;
using models::TokenizerSpec;
using tokenizer::MessageRole;
using tokenizer::PreparedTokenizer;
using tokenizer::PromptMessage;
using tokenizer::PromptOptions;

// Builds a self-contained byte-level Qwen3 tokenizer for session tests.
std::pair<ResolvedModel, std::shared_ptr<const PreparedTokenizer>>
make_session_test_model(const ModelStore& store,
                        std::vector<StateSpec> states = {},
                        std::uint64_t max_context = 512) {
  const std::array<std::pair<std::string_view, bool>, 1> extra_tokens{{
      {"      🤘  ", false},
  }};
  const std::string tok_json =
      testing::minimal_qwen3_tokenizer_json(extra_tokens);
  const std::string cfg_json = testing::minimal_qwen3_tokenizer_config_json();

  std::vector<models::store_internal::StagedFile> staged;
  for (const auto& [name, content] :
       std::vector<std::pair<std::string, std::string>>{
           {"tokenizer.json", tok_json}, {"tokenizer_config.json", cfg_json}}) {
    auto tmp = models::store_internal::create_staging_file(
        *store.state(), "sess-", Stage::kTransfer);
    EXPECT_TRUE(tmp.has_value());
    const auto bytes = internal::as_bytes(content);
    EXPECT_TRUE(internal::write_all(tmp->fd(), bytes, Stage::kTransfer, name)
                    .has_value());
    tmp->close();
    staged.push_back(models::store_internal::StagedFile{
        .entry = ManifestFile{.path = name,
                              .role = FileRole::kTokenizer,
                              .source = 0,
                              .length = bytes.size(),
                              .content_digest = internal::sha256(bytes),
                              .source_digest = std::nullopt,
                              .validator = std::nullopt},
        .location = tmp->path()});
    tmp->release();
  }
  auto handle = models::store_internal::publish(
      store,
      {SourceIdentity{.kind = SourceIdentity::Kind::kLocal,
                      .locator = "/test/session-model",
                      .requested_revision = "",
                      .resolved_revision = ""}},
      "session-test", staged);
  EXPECT_TRUE(handle.has_value());

  ResolvedModel model;
  model.artifact.manifest = handle->manifest();
  model.artifact.format = ContainerFormat::kSafetensors;
  model.family = "qwen3";
  model.architecture = "Qwen3ForCausalLM";
  model.hidden_size = 64;
  model.vocabulary_size = 262;
  model.max_context = max_context;
  model.state = std::move(states);
  model.tokenizer =
      TokenizerSpec{.source = TokenizerSpec::Source::kTokenizerJson,
                    .model = "qwen3",
                    .vocabulary_size = 262,
                    .file_indices = {0, 1},
                    .compat_file_indices = {},
                    .bos_token = std::nullopt,
                    .pad_token = 256,
                    .eos_tokens = {258, 256},
                    .chat_template_file = 1,
                    .chat_template_key = "tokenizer_config.json:chat_template"};

  auto tok = PreparedTokenizer::load(store, model);
  EXPECT_TRUE(tok.has_value()) << tok.error().detail;
  return {std::move(model), std::move(*tok)};
}

// Deterministic test-only TurnExecutor that yields programmed token sequences,
// optional pacing/gating and explicit state updates.
class ScriptedTurnExecutor final : public TurnExecutor {
 public:
  struct TurnScript {
    std::vector<std::uint32_t> tokens;
    bool emit_eos = true;
    bool fail_with_error = false;
    bool pause_after_first = false;
    bool last_token_unprocessed = false;
  };

  void enqueue(TurnScript script) {
    const std::scoped_lock lock(mutex_);
    scripts_.push_back(std::move(script));
  }

  void release_gate() {
    {
      const std::scoped_lock lock(mutex_);
      gate_open_ = true;
    }
    cv_.notify_all();
  }

  void wait_until_paused() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return paused_count_ > 0; });
  }

  int max_observed_concurrent() const { return max_concurrent_.load(); }
  int call_count() const { return total_calls_.load(); }

  std::vector<ResumePlan> observed_resume_plans() const {
    const std::scoped_lock lock(mutex_);
    return resume_plans_;
  }

  std::vector<std::vector<std::uint32_t>> observed_prompts() const {
    const std::scoped_lock lock(mutex_);
    return prompts_;
  }

  void reset_gate() {
    const std::scoped_lock lock(mutex_);
    gate_open_ = false;
  }

  Result<void> run_turn(const TurnExecutionInput& input,
                        TurnExecutionSink& sink,
                        const TurnCancellation& cancel) const override {
    total_calls_.fetch_add(1, std::memory_order_relaxed);
    const int cur = ++in_flight_;
    int prev_max = max_concurrent_.load();
    while (cur > prev_max &&
           !max_concurrent_.compare_exchange_weak(prev_max, cur)) {
    }
    struct Decrement {
      std::atomic<int>& counter;
      ~Decrement() { --counter; }
    } dec{in_flight_};

    TurnScript script;
    {
      const std::scoped_lock lock(mutex_);
      resume_plans_.push_back(input.resume_plan);
      prompts_.emplace_back(input.prompt_tokens.begin(),
                            input.prompt_tokens.end());
      if (!scripts_.empty()) {
        script = std::move(scripts_.front());
        scripts_.erase(scripts_.begin());
      } else {
        script.tokens = {'o', 'k'};
      }
    }

    if (script.fail_with_error) {
      return std::unexpected(Error{.stage = Stage::kInference,
                                   .code = ErrorCode::kIo,
                                   .retryability = Retryability::kTransient,
                                   .artifact = {},
                                   .file = {},
                                   .detail = "simulated device fault"});
    }

    sink.on_prefill_complete(input.prompt_tokens.size());

    std::vector<std::uint32_t> all_tokens(input.prompt_tokens.begin(),
                                          input.prompt_tokens.end());
    std::uint64_t processed = input.prompt_tokens.size();

    for (std::size_t i = 0; i < script.tokens.size(); ++i) {
      if (cancel.stop_requested()) {
        return {};
      }
      const bool is_last = (i + 1 == script.tokens.size());
      const bool processed_into = !(is_last && script.last_token_unprocessed);
      const bool cont = sink.on_token(script.tokens[i], processed_into);
      all_tokens.push_back(script.tokens[i]);
      if (processed_into) {
        ++processed;
      }
      if (!cont) {
        break;
      }
      if (script.pause_after_first && i == 0) {
        std::unique_lock lock(mutex_);
        ++paused_count_;
        cv_.notify_all();
        (void)cancel.wait(cv_, lock, [&] { return gate_open_; });
        --paused_count_;
        if (cancel.stop_requested()) {
          return {};
        }
      }
    }
    if (script.emit_eos && !cancel.stop_requested()) {
      (void)sink.on_token(258, true);  // <|im_end|>
    }

    // Build updated private state matching every non-alias state owner in
    // model.state.
    std::vector<std::uint64_t> cp_single = {processed};
    std::vector<StateOwnerCheckpoint> owners;
    for (const auto& st : input.model->state) {
      if (!st.alias_of_state.has_value()) {
        owners.push_back(StateOwnerCheckpoint{.state_id = st.id,
                                              .processed_position = processed,
                                              .checkpoint_positions = cp_single,
                                              .earliest_retained_position = 0});
      }
    }
    const SequenceCacheUpdate update{.cached_tokens = all_tokens,
                                     .processed_tokens = processed,
                                     .has_next_token_logits = false,
                                     .state_owners = owners,
                                     .storage_generation = 1};
    sink.on_state_update(update);
    return {};
  }

 private:
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable std::vector<TurnScript> scripts_;
  mutable std::vector<ResumePlan> resume_plans_;
  mutable std::vector<std::vector<std::uint32_t>> prompts_;
  mutable int paused_count_ = 0;
  bool gate_open_ = false;
  mutable std::atomic<int> in_flight_{0};
  mutable std::atomic<int> max_concurrent_{0};
  mutable std::atomic<int> total_calls_{0};
};

PromptMessage make_msg(MessageRole role, std::string_view content) {
  PromptMessage msg;
  msg.role = role;
  msg.content = content;
  return msg;
}

GenerationOptions make_gen_opts(std::uint32_t max_tokens,
                                std::span<const std::string_view> stops = {}) {
  GenerationOptions opts;
  opts.max_output_tokens = max_tokens;
  opts.stop_strings = stops;
  return opts;
}

std::vector<PromptMessage> session_messages(const Session& sess) {
  std::vector<PromptMessage> buf(
      std::max<std::size_t>(sess.message_count(), 1));
  const std::size_t n = sess.messages(buf).value();
  buf.resize(n);
  return buf;
}

std::vector<std::uint32_t> session_tokens(const Session& sess) {
  std::vector<std::uint32_t> buf(
      std::max<std::size_t>(sess.committed_token_count(), 1));
  const std::size_t n = sess.committed_tokens(buf).value();
  buf.resize(n);
  return buf;
}

std::optional<std::string> next_chunk_str(GenerationRequest& req,
                                          std::size_t cap = 4096) {
  std::vector<char> buf(cap);
  auto n = req.next_output(buf);
  if (!n) return std::nullopt;
  return std::string(buf.data(), *n);
}

TEST(SessionContractTest, ProductionDefaultExecutorReportsUnavailableHonestly) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] = make_session_test_model(*store);

  // Default executor (nullptr) uses unavailable_turn_executor().
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  auto session = (*engine)->open_session();
  ASSERT_TRUE(session);
  auto req = (*session)->submit(make_msg(MessageRole::kUser, "hi"));
  ASSERT_TRUE(req);
  const auto& res = req->wait();
  EXPECT_EQ(res.finish_reason, FinishReason::kError);
  EXPECT_TRUE(res.has_error);
  EXPECT_EQ(res.error_code, ErrorCode::kUnsupported);
  EXPECT_FALSE(res.turn_committed);
  EXPECT_EQ((*session)->message_count(), 0U);
}

TEST(SessionContractTest,
     EnforcesSingleOutstandingTurnAtomicCommitCancelRetryAndClose) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  std::vector<StateSpec> qwen3_kv = {
      StateSpec{.id = 0,
                .component = models::ComponentKind::kTextDecoder,
                .layer = 0,
                .role = StateRole::kKeyValueCache,
                .reset = StateResetPolicy::kZeroFill,
                .reset_token_id = std::nullopt,
                .geometry = models::FullHistoryKvState{4, 64, 64, true},
                .alias_of_state = std::nullopt}};
  auto [model, tok] = make_session_test_model(*store, std::move(qwen3_kv));
  auto exec = std::make_shared<ScriptedTurnExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 2;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  auto session = (*engine)->open_session();
  ASSERT_TRUE(session);
  // Idle session holds zero worker slots.
  EXPECT_EQ((*engine)->active_workers(), 0U);

  // Turn 1: pauses mid-stream; overlapping submit returns kBusy; cancel
  // discards partial streamed output and preserves empty history.
  exec->enqueue({.tokens = {'p', 'a', 'r', 't'}, .pause_after_first = true});
  auto r1 = (*session)->submit(make_msg(MessageRole::kUser, "first"));
  ASSERT_TRUE(r1) << r1.error().detail;
  exec->wait_until_paused();
  EXPECT_TRUE((*session)->has_active_turn());
  EXPECT_EQ((*engine)->active_workers(), 1U);

  auto overlap = (*session)->submit(make_msg(MessageRole::kUser, "overlap"));
  ASSERT_FALSE(overlap.has_value());
  EXPECT_EQ(overlap.error().code, ErrorCode::kBusy);

  auto first_chunk = next_chunk_str(*r1);
  ASSERT_TRUE(first_chunk.has_value());
  EXPECT_EQ(first_chunk.value_or(""), "p");

  r1->cancel();
  const auto& res1 = r1->wait();
  EXPECT_EQ(res1.finish_reason, FinishReason::kCancelled);
  EXPECT_FALSE(res1.turn_committed);
  EXPECT_EQ((*session)->message_count(), 0U);
  EXPECT_EQ((*engine)->active_workers(), 0U);
  *r1 = GenerationRequest{};

  // Retry cleanly after cancel: stops by text stop string, suppressing the stop
  // string and any trailing characters.
  exec->enqueue({.tokens = {'o', 'k', 'E', 'N', 'D', 'x'}, .emit_eos = false});
  const std::array<std::string_view, 1> stops{"END"};
  auto r2 = (*session)->submit(make_msg(MessageRole::kUser, "retry"),
                               make_gen_opts(256, stops));
  ASSERT_TRUE(r2);
  std::string streamed;
  while (auto chunk = next_chunk_str(*r2)) {
    streamed.append(*chunk);
  }
  const auto& res2 = r2->wait();
  EXPECT_EQ(res2.finish_reason, FinishReason::kStopString);
  EXPECT_EQ(res2.matched_stop_string, std::optional<std::string_view>("END"));
  EXPECT_EQ(res2.assistant_text, "ok");
  EXPECT_EQ(streamed, "ok");
  EXPECT_TRUE(res2.turn_committed);
  *r2 = GenerationRequest{};
  const auto msgs_after_r2 = session_messages(**session);
  ASSERT_EQ(msgs_after_r2.size(), 2U);
  EXPECT_EQ(msgs_after_r2[1].content, "ok");

  // Token limit commits cleanly; earlier views into session arena stay valid!
  exec->enqueue({.tokens = {'1', '2', '3', '4'}, .emit_eos = false});
  auto r3 = (*session)->submit(make_msg(MessageRole::kUser, "limit"),
                               make_gen_opts(2));
  ASSERT_TRUE(r3);
  const auto& res3 = r3->wait();
  EXPECT_EQ(res3.finish_reason, FinishReason::kTokenLimit);
  EXPECT_EQ(res3.assistant_text, "12");
  EXPECT_TRUE(res3.turn_committed);
  *r3 = GenerationRequest{};
  EXPECT_EQ((*session)->message_count(), 4U);
  EXPECT_EQ(msgs_after_r2[0].content, "retry");
  EXPECT_EQ(msgs_after_r2[1].content, "ok");

  const auto prior_tokens = session_tokens(**session);
  EXPECT_FALSE(prior_tokens.empty());
  exec->enqueue({.tokens = {'a', 'b'}, .pause_after_first = true});
  auto paused = (*session)->submit(make_msg(MessageRole::kUser, "interrupted"));
  ASSERT_TRUE(paused);
  exec->wait_until_paused();
  EXPECT_EQ(session_tokens(**session), prior_tokens);
  paused->cancel();
  EXPECT_FALSE(paused->wait().turn_committed);
  *paused = GenerationRequest{};
  EXPECT_EQ(session_tokens(**session), prior_tokens);

  // Execution error discards staged turn without mutating prior 4 messages.
  ScriptedTurnExecutor::TurnScript fail_script;
  fail_script.fail_with_error = true;
  exec->enqueue(std::move(fail_script));
  auto r4 = (*session)->submit(make_msg(MessageRole::kUser, "boom"));
  ASSERT_TRUE(r4);
  const auto& res4 = r4->wait();
  EXPECT_EQ(res4.finish_reason, FinishReason::kError);
  EXPECT_FALSE(res4.turn_committed);
  EXPECT_EQ(session_tokens(**session), prior_tokens);
  EXPECT_EQ((*session)->message_count(), 4U);

  // Undersized caller buffers for messages() / committed_tokens() return
  // kLimitExceeded cleanly.
  std::array<PromptMessage, 1> small_msgs{};
  EXPECT_EQ((*session)->messages(small_msgs).error().code,
            ErrorCode::kLimitExceeded);
  std::array<std::uint32_t, 1> small_toks{};
  EXPECT_EQ((*session)->committed_tokens(small_toks).error().code,
            ErrorCode::kLimitExceeded);

  // Close refuses subsequent turns while previously retrieved views stay valid
  // for the lifetime of the Session handle.
  (*session)->close();
  EXPECT_TRUE((*session)->is_closed());
  EXPECT_EQ(msgs_after_r2[1].content, "ok");
  auto after_close = (*session)->submit(make_msg(MessageRole::kUser, "after"));
  ASSERT_FALSE(after_close.has_value());
  EXPECT_EQ(after_close.error().code, ErrorCode::kInvalidArgument);
}

TEST(SessionContractTest,
     IndependentSessionsRunConcurrentlyAndStatelessGenerateDoesNotPersist) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] = make_session_test_model(*store);
  auto exec = std::make_shared<ScriptedTurnExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 2;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  // Open 4 sessions: idle sessions hold 0 workers.
  auto s1 = (*engine)->open_session();
  auto s2 = (*engine)->open_session();
  auto s3 = (*engine)->open_session();
  auto s4 = (*engine)->open_session();
  ASSERT_TRUE(s1 && s2 && s3 && s4);
  EXPECT_EQ((*engine)->active_workers(), 0U);

  exec->enqueue({.tokens = {'A', 'B'}, .pause_after_first = true});
  exec->enqueue({.tokens = {'C', 'D'}, .pause_after_first = true});
  auto r1 = (*s1)->submit(make_msg(MessageRole::kUser, "one"));
  auto r2 = (*s2)->submit(make_msg(MessageRole::kUser, "two"));
  ASSERT_TRUE(r1 && r2);
  exec->wait_until_paused();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(exec->max_observed_concurrent(), 2);
  exec->release_gate();
  const std::set<std::string> replies{std::string(r1->wait().assistant_text),
                                      std::string(r2->wait().assistant_text)};
  EXPECT_EQ(replies, (std::set<std::string>{"AB", "CD"}));
  EXPECT_EQ((*engine)->active_workers(), 0U);

  // Stateless generate() works through the same path without persisting state.
  exec->enqueue({.tokens = {'S', 'L'}});
  const std::array<PromptMessage, 1> one_shot = {
      make_msg(MessageRole::kUser, "stateless")};
  auto gen = (*engine)->generate(one_shot);
  ASSERT_TRUE(gen);
  const auto& gres = gen->wait();
  EXPECT_EQ(gres.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(gres.assistant_text, "SL");
  EXPECT_FALSE(gres.turn_committed);
}

TEST(ResumeSelectionTest,
     EnforcesModelSpecificStateRulesLogitReplayAndUnprocessedFinalToken) {
  // 1. Qwen3 full-history KV: truncates freely to common prefix, respects
  // processed_tokens < cached_tokens.size() and final-token logit replay rule.
  {
    ResolvedModel qwen3;
    qwen3.family = "qwen3";
    qwen3.state = {
        StateSpec{.id = 0,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 0,
                  .role = StateRole::kKeyValueCache,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FullHistoryKvState{8, 128, 128, true},
                  .alias_of_state = std::nullopt}};
    SequenceCachePool pool(
        SequenceCachePool::Config{.max_entries = 8,
                                  .max_tokens_per_entry = 64,
                                  .max_state_owners = 4,
                                  .max_checkpoints_per_owner = 8});
    pool.bind_state_layout(runtime::compile_prepared_state_layout(qwen3));
    const SequenceExecutionIdentity id = make_execution_identity(qwen3);

    const std::array<std::uint32_t, 5> cached_toks = {10, 20, 30, 40, 50};
    const std::array<StateOwnerCheckpoint, 1> owners = {StateOwnerCheckpoint{
        .state_id = 0, .processed_position = 4, .checkpoint_positions = {}}};
    SequenceCacheUpdate upd{.cached_tokens = cached_toks,
                            .processed_tokens = 4,
                            .has_next_token_logits = false,
                            .state_owners = owners,
                            .storage_generation = 1};
    const auto h_no_logits = pool.store_private(id, upd);
    ASSERT_TRUE(h_no_logits.has_value());
    const std::uint64_t h_no_logits_id = h_no_logits.value_or(0);

    // Unprocessed 5th token cannot be treated as cached state.
    const std::array<std::uint32_t, 6> p1 = {10, 20, 30, 40, 50, 60};
    const auto rp1 = pool.select_and_pin({.prompt_tokens = p1,
                                          .expected_identity = &id,
                                          .private_handle_id = h_no_logits_id});
    EXPECT_TRUE(rp1.lease);
    EXPECT_EQ(rp1.plan.common_prefix_tokens, 4U);
    EXPECT_EQ(rp1.plan.resume_position, 4U);
    EXPECT_EQ(rp1.plan.replay_tokens, 2U);
    EXPECT_FALSE(rp1.plan.uses_retained_logits);

    // Exact full hit without retained logits must replay at least the final
    // token!
    const std::array<std::uint32_t, 4> p2 = {10, 20, 30, 40};
    const auto rp2 = pool.select_and_pin({.prompt_tokens = p2,
                                          .expected_identity = &id,
                                          .private_handle_id = h_no_logits_id});
    EXPECT_TRUE(rp2.lease);
    EXPECT_EQ(rp2.plan.common_prefix_tokens, 4U);
    EXPECT_EQ(rp2.plan.resume_position, 3U);
    EXPECT_EQ(rp2.plan.replay_tokens, 1U);
    EXPECT_FALSE(rp2.plan.uses_retained_logits);

    // With retained logits (and independent slot ID), full hit resumes at 4
    // with 0 replay.
    upd.has_next_token_logits = true;
    upd.retained_logits_slot = 3U;
    const auto h_with_logits = pool.store_private(id, upd);
    ASSERT_TRUE(h_with_logits.has_value());
    const auto rp3 =
        pool.select_and_pin({.prompt_tokens = p2,
                             .expected_identity = &id,
                             .private_handle_id = h_with_logits.value_or(0)});
    EXPECT_TRUE(rp3.lease);
    EXPECT_EQ(rp3.plan.resume_position, 4U);
    EXPECT_EQ(rp3.plan.replay_tokens, 0U);
    EXPECT_TRUE(rp3.plan.uses_retained_logits);
    EXPECT_EQ(rp3.plan.retained_logits_slot, std::optional<std::uint32_t>(3U));
  }

  // 2. Gemma 4 sliding-window + global KV + alias: truncating back past the
  // retained ring buffer window is rejected unless a checkpoint exists at that
  // position; alias layers inherit their primary owner without requiring a
  // separate owner record.
  {
    ResolvedModel gemma4;
    gemma4.family = "gemma4";
    gemma4.state = {
        StateSpec{
            .id = 0,
            .component = models::ComponentKind::kTextDecoder,
            .layer = 0,
            .role = StateRole::kKeyValueCache,
            .reset = StateResetPolicy::kZeroFill,
            .reset_token_id = std::nullopt,
            .geometry = models::SlidingWindowKvState{8, 128, 128, 4, true},
            .alias_of_state = std::nullopt},
        StateSpec{.id = 1,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 1,
                  .role = StateRole::kKeyValueCache,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FullHistoryKvState{4, 256, 256, false},
                  .alias_of_state = std::nullopt},
        StateSpec{.id = 2,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 2,
                  .role = StateRole::kKeyValueCache,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FullHistoryKvState{4, 256, 256, false},
                  .alias_of_state = 1U}};
    SequenceCachePool pool(
        SequenceCachePool::Config{.max_entries = 8,
                                  .max_tokens_per_entry = 64,
                                  .max_state_owners = 4,
                                  .max_checkpoints_per_owner = 8});
    pool.bind_state_layout(runtime::compile_prepared_state_layout(gemma4));
    const SequenceExecutionIdentity id = make_execution_identity(gemma4);

    const std::array<std::uint32_t, 8> cached_toks = {1, 2, 3, 4, 5, 6, 7, 8};
    std::array<StateOwnerCheckpoint, 2> owners = {
        StateOwnerCheckpoint{.state_id = 0,
                             .processed_position = 8,
                             .checkpoint_positions = {},
                             .earliest_retained_position = 4},
        StateOwnerCheckpoint{.state_id = 1,
                             .processed_position = 8,
                             .checkpoint_positions = {}}};
    SequenceCacheUpdate upd{.cached_tokens = cached_toks,
                            .processed_tokens = 8,
                            .has_next_token_logits = false,
                            .state_owners = owners,
                            .storage_generation = 1};
    const auto h_no_cp = pool.store_private(id, upd);
    ASSERT_TRUE(h_no_cp.has_value());
    const std::uint64_t h_no_cp_id = h_no_cp.value_or(0);

    // Prompt diverges at token 6 (common prefix 6): sliding window at 6 needs
    // [2, 6), but earliest_retained_position is 4 -> cannot truncate!
    const std::array<std::uint32_t, 7> diverged = {1, 2, 3, 4, 5, 6, 99};
    const auto rp_no_cp =
        pool.select_and_pin({.prompt_tokens = diverged,
                             .expected_identity = &id,
                             .private_handle_id = h_no_cp_id});
    EXPECT_FALSE(rp_no_cp.lease);
    EXPECT_TRUE(rp_no_cp.plan.full_recompute);
    EXPECT_EQ(rp_no_cp.plan.resume_position, 0U);

    // Prompt extending past 8 (match 8): sliding window at 8 needs [4, 8),
    // which is retained -> resumes at 8 cleanly!
    const std::array<std::uint32_t, 9> extended = {1, 2, 3, 4, 5, 6, 7, 8, 99};
    const auto rp_win_ok =
        pool.select_and_pin({.prompt_tokens = extended,
                             .expected_identity = &id,
                             .private_handle_id = h_no_cp_id});
    EXPECT_TRUE(rp_win_ok.lease);
    EXPECT_EQ(rp_win_ok.plan.resume_position, 8U);
    EXPECT_EQ(rp_win_ok.plan.replay_tokens, 1U);

    // If an explicit checkpoint was saved at 5, resumes cleanly at 5!
    const std::array<std::uint64_t, 1> cp5 = {5};
    owners[0].checkpoint_positions = cp5;
    const auto h_cp = pool.store_private(id, upd);
    ASSERT_TRUE(h_cp.has_value());
    const auto rp_cp =
        pool.select_and_pin({.prompt_tokens = diverged,
                             .expected_identity = &id,
                             .private_handle_id = h_cp.value_or(0)});
    EXPECT_TRUE(rp_cp.lease);
    EXPECT_FALSE(rp_cp.plan.full_recompute);
    EXPECT_EQ(rp_cp.plan.resume_position, 5U);
    EXPECT_EQ(rp_cp.plan.replay_tokens, 2U);
  }

  // 3. Qwen4 hybrid linear recurrent/conv/PLE + QSA KV: fixed-size states
  // NEVER truncate arbitrarily and resume only at mutually-agreed checkpoints.
  {
    ResolvedModel qwen4;
    qwen4.family = "qwen4";
    qwen4.state = {
        StateSpec{.id = 0,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 0,
                  .role = StateRole::kRecurrentMatrix,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FixedTensorState{{32, 128, 128}, {}},
                  .alias_of_state = std::nullopt},
        StateSpec{.id = 1,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 0,
                  .role = StateRole::kNgramTokenHistory,
                  .reset = StateResetPolicy::kEosTokenFill,
                  .reset_token_id = 248044,
                  .geometry = models::FixedTensorState{{2}, {}},
                  .alias_of_state = std::nullopt},
        StateSpec{.id = 2,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 3,
                  .role = StateRole::kKeyValueCache,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FullHistoryKvState{4, 128, 128, true},
                  .alias_of_state = std::nullopt}};
    SequenceCachePool pool(
        SequenceCachePool::Config{.max_entries = 8,
                                  .max_tokens_per_entry = 64,
                                  .max_state_owners = 4,
                                  .max_checkpoints_per_owner = 8});
    pool.bind_state_layout(runtime::compile_prepared_state_layout(qwen4));
    const SequenceExecutionIdentity id = make_execution_identity(qwen4);

    const std::array<std::uint32_t, 10> cached_toks = {1, 2, 3, 4, 5,
                                                       6, 7, 8, 9, 10};
    const std::array<std::uint64_t, 2> cp0 = {4, 10};
    const std::array<std::uint64_t, 3> cp1 = {4, 7, 10};
    const std::array<StateOwnerCheckpoint, 3> owners = {
        StateOwnerCheckpoint{.state_id = 0,
                             .processed_position = 10,
                             .checkpoint_positions = cp0},
        StateOwnerCheckpoint{.state_id = 1,
                             .processed_position = 10,
                             .checkpoint_positions = cp1},
        StateOwnerCheckpoint{.state_id = 2,
                             .processed_position = 10,
                             .checkpoint_positions = {}}};
    const auto h = pool.store_private(
        id, SequenceCacheUpdate{.cached_tokens = cached_toks,
                                .processed_tokens = 10,
                                .has_next_token_logits = false,
                                .state_owners = owners,
                                .storage_generation = 1});
    ASSERT_TRUE(h.has_value());

    // Common prefix is 8: owner 1 has checkpoint at 7, owner 0 only has 4 and
    // 10 -> mutually agreed resume position MUST be 4!
    const std::array<std::uint32_t, 9> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 99};
    const auto rp = pool.select_and_pin({.prompt_tokens = prompt,
                                         .expected_identity = &id,
                                         .private_handle_id = h.value_or(0)});
    EXPECT_TRUE(rp.lease);
    EXPECT_EQ(rp.plan.common_prefix_tokens, 8U);
    EXPECT_EQ(rp.plan.resume_position, 4U);
    EXPECT_EQ(rp.plan.replay_tokens, 5U);
  }
}

TEST(SessionCacheHandoffTest,
     EnforcesContextLimitOnHitsEvictionReplayAndSharedPrefixIsolation) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  std::vector<StateSpec> kv = {
      StateSpec{.id = 0,
                .component = models::ComponentKind::kTextDecoder,
                .layer = 0,
                .role = StateRole::kKeyValueCache,
                .reset = StateResetPolicy::kZeroFill,
                .reset_token_id = std::nullopt,
                .geometry = models::FullHistoryKvState{4, 64, 64, true},
                .alias_of_state = std::nullopt}};
  auto [model, tok] = make_session_test_model(*store, std::move(kv), 96);
  auto exec = std::make_shared<ScriptedTurnExecutor>();
  auto pool = std::make_shared<SequenceCachePool>(16);
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 96;
  cfg.cache_pool = pool;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  // Publish an immutable shared prefix for scope "team-a".
  tokenizer::EncodingScratch scratch;
  const std::array<PromptMessage, 1> sys_only = {
      make_msg(MessageRole::kSystem, "shared-system")};
  PromptOptions no_gen_opts;
  no_gen_opts.add_generation_prompt = false;
  std::vector<std::uint32_t> sys_tok_buf(128);
  auto sys_enc =
      tok->encode_prompt(sys_only, no_gen_opts, scratch, sys_tok_buf);
  ASSERT_TRUE(sys_enc);

  const std::array<StateOwnerCheckpoint, 1> owners = {
      StateOwnerCheckpoint{.state_id = 0,
                           .processed_position = sys_enc->token_ids.size(),
                           .checkpoint_positions = {}}};
  const SequenceCacheUpdate shared_upd{
      .cached_tokens = sys_enc->token_ids,
      .processed_tokens = sys_enc->token_ids.size(),
      .has_next_token_logits = false,
      .state_owners = owners,
      .storage_generation = 1};
  auto shared_pub = pool->publish_shared_prefix(
      "team-a", (*engine)->execution_identity(), shared_upd);
  ASSERT_TRUE(shared_pub);

  // 1. Default session (no shared_prefix_scope) MUST NOT hit "team-a".
  SessionOptions priv_opts;
  priv_opts.initial_messages = sys_only;
  auto priv_sess = (*engine)->open_session(priv_opts);
  ASSERT_TRUE(priv_sess);
  exec->enqueue({.tokens = {'o', 'k'}});
  auto r_priv =
      (*priv_sess)
          ->submit(make_msg(MessageRole::kUser, "q1"), make_gen_opts(8));
  ASSERT_TRUE(r_priv);
  const auto& priv_res = r_priv->wait();
  EXPECT_TRUE(priv_res.resume_plan.full_recompute);
  EXPECT_FALSE(priv_res.resume_plan.shared_prefix_hit);

  // 2. Authorized session in scope "team-a" hits shared immutable prefix and
  // writes its own private continuation handle (distinct handle_id).
  SessionOptions sh_opts;
  sh_opts.initial_messages = sys_only;
  sh_opts.shared_prefix_scope = "team-a";
  auto sh_sess = (*engine)->open_session(sh_opts);
  ASSERT_TRUE(sh_sess);
  exec->enqueue({.tokens = {'y', 'e', 's'}});
  auto r_sh =
      (*sh_sess)->submit(make_msg(MessageRole::kUser, "q1"), make_gen_opts(8));
  ASSERT_TRUE(r_sh);
  const auto& sh_res = r_sh->wait();
  EXPECT_FALSE(sh_res.resume_plan.full_recompute);
  EXPECT_TRUE(sh_res.resume_plan.shared_prefix_hit);
  EXPECT_EQ(sh_res.resume_plan.resume_position, sys_enc->token_ids.size());
  EXPECT_NE((*sh_sess)->cache_handle_id(), *shared_pub);

  // 3. Context + max_output_tokens limit is enforced EVEN on cache hit!
  auto over =
      (*sh_sess)->submit(make_msg(MessageRole::kUser, "q2"), make_gen_opts(80));
  ASSERT_FALSE(over.has_value());
  EXPECT_EQ(over.error().code, ErrorCode::kLimitExceeded);

  // 4. Evicting idle state forces clean replay from retained token history.
  const std::size_t evicted = pool->evict_idle();
  EXPECT_GT(evicted, 0U);
  exec->enqueue({.tokens = {'r', 'e'}});
  auto r_ev =
      (*sh_sess)->submit(make_msg(MessageRole::kUser, "q2"), make_gen_opts(8));
  ASSERT_TRUE(r_ev);
  const auto& ev_res = r_ev->wait();
  EXPECT_TRUE(ev_res.turn_committed);
  EXPECT_TRUE(ev_res.resume_plan.full_recompute);
  EXPECT_EQ(ev_res.assistant_text, "re");
}

TEST(ResumeSelectionTest,
     ShorterPromptDoesNotReuseLogitsFromLongerPositionAndEnforcesIdentity) {
  ResolvedModel qwen3;
  qwen3.artifact.manifest.id.hex = std::string(64, 'a');
  qwen3.family = "qwen3";
  qwen3.state = {
      StateSpec{.id = 0,
                .component = models::ComponentKind::kTextDecoder,
                .layer = 0,
                .role = StateRole::kKeyValueCache,
                .reset = StateResetPolicy::kZeroFill,
                .reset_token_id = std::nullopt,
                .geometry = models::FullHistoryKvState{8, 128, 128, true},
                .alias_of_state = std::nullopt}};

  const std::array<std::uint32_t, 7> cached_toks = {10, 20, 30, 40, 50, 60, 70};
  const std::array<StateOwnerCheckpoint, 1> owners = {StateOwnerCheckpoint{
      .state_id = 0, .processed_position = 7, .checkpoint_positions = {}}};
  const auto layout = runtime::compile_prepared_state_layout(qwen3);

  SequenceCachePool pool(
      SequenceCachePool::Config{.max_entries = 16,
                                .max_tokens_per_entry = 64,
                                .max_state_owners = 4,
                                .max_checkpoints_per_owner = 8});
  pool.bind_state_layout(layout);

  const SequenceExecutionIdentity id_a{
      .artifact_id = qwen3.artifact.manifest.id,
      .selection = qwen3.selection,
      .family = qwen3.family,
      .tokenizer_derived_id = "tok-v1",
      .implementation_id = "metal.qwen3",
      .implementation_version = 1,
      .device_registry_id = 42,
      .state_layout_digest = layout.layout_digest};
  const SequenceCacheUpdate upd{.cached_tokens = cached_toks,
                                .processed_tokens = 7,
                                .has_next_token_logits = true,
                                .retained_logits_slot = 0U,
                                .state_owners = owners,
                                .storage_generation = 1};
  auto pub_bound = pool.publish_shared_prefix("project", id_a, upd);
  ASSERT_TRUE(pub_bound);

  // Shorter 6-token prompt matches cached prefix, but retained logits belong to
  // position 7, NOT position 6 -> must back up to 5 and replay 1 token.
  const std::array<std::uint32_t, 6> shorter = {10, 20, 30, 40, 50, 60};
  const auto rp_short = pool.select_and_pin({.prompt_tokens = shorter,
                                             .expected_identity = &id_a,
                                             .sharing_scope = "project"});
  ASSERT_TRUE(rp_short.lease);
  EXPECT_EQ(rp_short.lease.handle_id(), *pub_bound);
  EXPECT_EQ(rp_short.plan.common_prefix_tokens, 6U);
  EXPECT_EQ(rp_short.plan.resume_position, 5U);
  EXPECT_EQ(rp_short.plan.replay_tokens, 1U);
  EXPECT_FALSE(rp_short.plan.full_recompute);
  EXPECT_FALSE(rp_short.plan.uses_retained_logits);

  // Exact 7-token match at processed_tokens retains zero-replay hit.
  const auto rp_exact = pool.select_and_pin({.prompt_tokens = cached_toks,
                                             .expected_identity = &id_a,
                                             .sharing_scope = "project"});
  ASSERT_TRUE(rp_exact.lease);
  EXPECT_EQ(rp_exact.plan.resume_position, 7U);
  EXPECT_EQ(rp_exact.plan.replay_tokens, 0U);
  EXPECT_TRUE(rp_exact.plan.uses_retained_logits);
  EXPECT_EQ(rp_exact.plan.retained_logits_slot,
            std::optional<std::uint32_t>(0U));

  // Unbound entry (empty execution identity) must never satisfy shared lookups.
  const SequenceExecutionIdentity empty_id{};
  auto pub_unbound = pool.publish_shared_prefix("unbound-scope", empty_id, upd);
  ASSERT_TRUE(pub_unbound);
  EXPECT_FALSE(pool.select_and_pin({.prompt_tokens = shorter,
                                    .expected_identity = &id_a,
                                    .sharing_scope = "unbound-scope"})
                   .lease);

  // Different artifact ID with identical state topology misses.
  SequenceExecutionIdentity other_id = id_a;
  other_id.artifact_id.hex = std::string(64, 'b');
  EXPECT_FALSE(pool.select_and_pin({.prompt_tokens = shorter,
                                    .expected_identity = &other_id,
                                    .sharing_scope = "project"})
                   .lease);

  // Different tokenizer derived ID, implementation, device, or state layout
  // digest misses.
  SequenceExecutionIdentity diff_tok = id_a;
  diff_tok.tokenizer_derived_id = "tok-v2";
  EXPECT_FALSE(pool.select_and_pin({.prompt_tokens = shorter,
                                    .expected_identity = &diff_tok,
                                    .sharing_scope = "project"})
                   .lease);

  SequenceExecutionIdentity diff_impl = id_a;
  diff_impl.implementation_version = 2;
  EXPECT_FALSE(pool.select_and_pin({.prompt_tokens = shorter,
                                    .expected_identity = &diff_impl,
                                    .sharing_scope = "project"})
                   .lease);

  SequenceExecutionIdentity diff_dev = id_a;
  diff_dev.device_registry_id = 99;
  EXPECT_FALSE(pool.select_and_pin({.prompt_tokens = shorter,
                                    .expected_identity = &diff_dev,
                                    .sharing_scope = "project"})
                   .lease);

  SequenceExecutionIdentity diff_layout = id_a;
  diff_layout.state_layout_digest ^= 1ULL;
  EXPECT_FALSE(pool.select_and_pin({.prompt_tokens = shorter,
                                    .expected_identity = &diff_layout,
                                    .sharing_scope = "project"})
                   .lease);
}

TEST(SessionContractTest,
     EnforcesBoundedOutputQueueBackpressureCancelCloseAndWaitWithoutDrain) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] = make_session_test_model(*store, {}, 512);

  auto exec = std::make_shared<ScriptedTurnExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 512;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  EngineConfig oversized;
  oversized.model = model;
  oversized.tokenizer = tok;
  oversized.scratch_pool_size = 4;
  EXPECT_FALSE(InferenceEngine::create(std::move(oversized)));

  SessionOptions cap8_opts;
  cap8_opts.max_output_queue_bytes = 8;

  // A decoded token can span several queue chunks.
  {
    auto sess = (*engine)->open_session(cap8_opts);
    ASSERT_TRUE(sess);
    ScriptedTurnExecutor::TurnScript script;
    script.tokens = {261};
    exec->enqueue(std::move(script));
    auto req = (*sess)->submit(make_msg(MessageRole::kUser, "indent"),
                               make_gen_opts(8));
    ASSERT_TRUE(req);
    std::string output;
    bool complete_emoji = false;
    while (auto chunk = next_chunk_str(*req, 8)) {
      EXPECT_LE(chunk->size(), 8U);
      complete_emoji |= chunk->contains("🤘");
      output += *chunk;
    }
    EXPECT_TRUE(req->wait().turn_committed);
    EXPECT_TRUE(complete_emoji);
    EXPECT_EQ(output, "      🤘  ");
  }

  // 1. Slow reader with cap=8: producer blocks under backpressure before
  // completing; draining delivers all 64 bytes and commits cleanly.
  {
    auto sess = (*engine)->open_session(cap8_opts);
    ASSERT_TRUE(sess);
    ScriptedTurnExecutor::TurnScript script;
    script.tokens.assign(64, static_cast<std::uint32_t>('a'));
    exec->enqueue(std::move(script));
    auto req = (*sess)->submit(make_msg(MessageRole::kUser, "slow"),
                               make_gen_opts(80));
    ASSERT_TRUE(req);

    // Wait briefly for the producer to fill the 8-byte cap.
    for (int i = 0; i < 50 && req->queued_output_bytes() < 8U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_FALSE(req->done());
    EXPECT_LE(req->queued_output_bytes(), 8U);

    std::string drained;
    while (auto chunk = next_chunk_str(*req)) {
      drained.append(*chunk);
    }
    const auto& res = req->wait();
    EXPECT_EQ(drained.size(), 64U);
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(res.turn_committed);
    EXPECT_EQ(res.assistant_text.size(), 64U);
  }

  // 2. Cancellation while queue is full wakes blocked producer, discards
  // pending unread bytes and leaves committed history untouched.
  {
    auto sess = (*engine)->open_session(cap8_opts);
    ASSERT_TRUE(sess);
    ScriptedTurnExecutor::TurnScript script;
    script.tokens.assign(64, static_cast<std::uint32_t>('b'));
    exec->enqueue(std::move(script));
    auto req = (*sess)->submit(make_msg(MessageRole::kUser, "cancel-full"),
                               make_gen_opts(80));
    ASSERT_TRUE(req);
    for (int i = 0; i < 50 && req->queued_output_bytes() < 8U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_FALSE(req->done());
    req->cancel();
    EXPECT_FALSE(next_chunk_str(*req).has_value());
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(res.turn_committed);
    EXPECT_EQ((*sess)->message_count(), 0U);
  }

  // 3. Session::close() while queue is full wakes producer and discards output.
  {
    auto sess = (*engine)->open_session(cap8_opts);
    ASSERT_TRUE(sess);
    ScriptedTurnExecutor::TurnScript script;
    script.tokens.assign(64, static_cast<std::uint32_t>('c'));
    exec->enqueue(std::move(script));
    auto req = (*sess)->submit(make_msg(MessageRole::kUser, "close-full"),
                               make_gen_opts(80));
    ASSERT_TRUE(req);
    for (int i = 0; i < 50 && req->queued_output_bytes() < 8U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    (*sess)->close();
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(res.turn_committed);
    EXPECT_TRUE((*sess)->is_closed());
  }

  // 4. Calling wait() directly without draining next_output() does not
  // deadlock even when output exceeds max_output_queue_bytes.
  {
    auto sess = (*engine)->open_session(cap8_opts);
    ASSERT_TRUE(sess);
    ScriptedTurnExecutor::TurnScript script;
    script.tokens.assign(64, static_cast<std::uint32_t>('d'));
    exec->enqueue(std::move(script));
    auto req = (*sess)->submit(make_msg(MessageRole::kUser, "wait-no-drain"),
                               make_gen_opts(80));
    ASSERT_TRUE(req);
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(res.turn_committed);
    EXPECT_EQ(res.assistant_text, std::string(64, 'd'));
  }
}

namespace {

std::vector<std::uint32_t> bytes_as_tokens(std::string_view s) {
  std::vector<std::uint32_t> out;
  out.reserve(s.size());
  for (const char ch : s) {
    out.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(ch)));
  }
  return out;
}

bool is_valid_utf8_text(std::string_view s) {
  std::size_t i = 0;
  while (i < s.size()) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80U) {
      ++i;
    } else if (c0 >= 0xC2U && c0 <= 0xDFU) {
      if (i + 1 >= s.size() ||
          (static_cast<unsigned char>(s[i + 1]) & 0xC0U) != 0x80U) {
        return false;
      }
      i += 2;
    } else if (c0 >= 0xE0U && c0 <= 0xEFU) {
      if (i + 2 >= s.size()) return false;
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U) return false;
      i += 3;
    } else if (c0 >= 0xF0U && c0 <= 0xF4U) {
      if (i + 3 >= s.size()) return false;
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U ||
          (c3 & 0xC0U) != 0x80U) {
        return false;
      }
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST(SessionContractTest,
     RetainedGenerationRequestResultSurvivesWorkerReuseAndPoolExhaustion) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] = make_session_test_model(*store, {}, 512);
  auto exec = std::make_shared<ScriptedTurnExecutor>();

  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_in_flight_requests = 2;
  cfg.max_context_tokens = 512;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess);

  // Turn 1: complete and retain GenerationRequest h1 while worker serves
  // turn 2.
  const std::string reply1 =
      "First long reply exceeding short-string storage 1234567890!";
  const std::string reply2 =
      "Second different reply on the same worker 9876543210!";
  exec->enqueue({.tokens = bytes_as_tokens(reply1)});
  auto h1 =
      (*sess)->submit(make_msg(MessageRole::kUser, "t1"), make_gen_opts(128));
  ASSERT_TRUE(h1) << h1.error().detail;
  const GenerationResult& res1 = h1->wait();
  EXPECT_EQ(res1.finish_reason, FinishReason::kEosToken);
  EXPECT_TRUE(res1.turn_committed);
  EXPECT_EQ(res1.assistant_text, reply1);
  EXPECT_EQ((*engine)->active_workers(), 0U);
  const std::vector<std::uint32_t> saved_ids1(res1.generated_token_ids.begin(),
                                              res1.generated_token_ids.end());

  // Turn 2 runs on the same single worker while h1 is still retained.
  exec->enqueue({.tokens = bytes_as_tokens(reply2)});
  auto h2 =
      (*sess)->submit(make_msg(MessageRole::kUser, "t2"), make_gen_opts(128));
  ASSERT_TRUE(h2) << h2.error().detail;
  const GenerationResult& res2 = h2->wait();
  EXPECT_EQ(res2.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(res2.assistant_text, reply2);

  // h1's borrowed view must remain completely untouched after worker reuse!
  EXPECT_EQ(res1.assistant_text, reply1);
  EXPECT_EQ(std::vector<std::uint32_t>(res1.generated_token_ids.begin(),
                                       res1.generated_token_ids.end()),
            saved_ids1);

  // Both engine slots (max_in_flight_requests = 2) are now retained by h1 & h2.
  // A third submit must return kBusy without mutating committed history.
  const auto msgs_before = session_messages(**sess);
  const auto toks_before = session_tokens(**sess);
  auto h3_busy =
      (*sess)->submit(make_msg(MessageRole::kUser, "t3"), make_gen_opts(64));
  ASSERT_FALSE(h3_busy.has_value());
  EXPECT_EQ(h3_busy.error().code, ErrorCode::kBusy);
  EXPECT_EQ(session_messages(**sess), msgs_before);
  EXPECT_EQ(session_tokens(**sess), toks_before);

  // Releasing h1 returns its slot; turn 3 now succeeds.
  *h1 = GenerationRequest{};
  exec->enqueue({.tokens = bytes_as_tokens("third")});
  auto h3 =
      (*sess)->submit(make_msg(MessageRole::kUser, "t3"), make_gen_opts(64));
  ASSERT_TRUE(h3) << h3.error().detail;
  EXPECT_EQ(h3->wait().assistant_text, "third");
}

TEST(SessionContractTest,
     OutputRingWrapPreservesMultiByteUtf8AndSplitStopStringPrefix) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] = make_session_test_model(*store, {}, 512);
  auto exec = std::make_shared<ScriptedTurnExecutor>();

  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 512;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  // Tiny prime ring capacity (7 bytes) forces multiple wrap-arounds across
  // 3-byte (€) and 4-byte (🚀) UTF-8 scalars AND a split stop-string prefix.
  SessionOptions sopts;
  sopts.max_output_queue_bytes = 7;
  auto sess = (*engine)->open_session(sopts);
  ASSERT_TRUE(sess);

  const std::string full_stream = "ab€cd🚀ef<STX>gh🚀€<STOP>SHOULD_NOT_APPEAR";
  exec->enqueue({.tokens = bytes_as_tokens(full_stream)});
  const std::array<std::string_view, 1> stops{"<STOP>"};
  auto h = (*sess)->submit(make_msg(MessageRole::kUser, "go"),
                           make_gen_opts(128, stops));
  ASSERT_TRUE(h) << h.error().detail;

  // Read with a small 5-byte caller buffer (forces both ring wrap AND partial
  // read UTF-8 scalar boundary preservation).
  std::array<char, 5> small_buf{};
  std::string streamed;
  while (auto n = h->next_output(small_buf)) {
    ASSERT_GT(*n, 0U);
    const std::string_view chunk(small_buf.data(), *n);
    EXPECT_TRUE(is_valid_utf8_text(chunk)) << "split UTF-8 in chunk";
    streamed.append(chunk);
  }
  const GenerationResult& res = h->wait();
  EXPECT_EQ(res.finish_reason, FinishReason::kStopString);
  ASSERT_TRUE(res.matched_stop_string.has_value());
  EXPECT_EQ(res.matched_stop_string.value_or(std::string_view{}), "<STOP>");
  EXPECT_EQ(streamed, "ab€cd🚀ef<STX>gh🚀€");
  EXPECT_EQ(res.assistant_text, streamed);
  EXPECT_TRUE(res.turn_committed);
}

TEST(SessionContractTest,
     BlockedSlowReaderDoesNotStallAnotherAdmittedRequestAndWaitDiscards) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] = make_session_test_model(*store, {}, 512);
  auto exec = std::make_shared<ScriptedTurnExecutor>();

  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 512;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  SessionOptions cap8;
  cap8.max_output_queue_bytes = 8;
  auto s_blocked = (*engine)->open_session(cap8);
  auto s_fast = (*engine)->open_session({});
  ASSERT_TRUE(s_blocked && s_fast);

  // Worker 1 fills Session A's 8-byte ring and blocks in backpressure.
  exec->enqueue({.tokens = bytes_as_tokens(std::string(64, 'A'))});
  auto h_blocked =
      (*s_blocked)
          ->submit(make_msg(MessageRole::kUser, "a"), make_gen_opts(80));
  ASSERT_TRUE(h_blocked) << h_blocked.error().detail;
  for (int i = 0; i < 100 && h_blocked->queued_output_bytes() < 8U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  EXPECT_EQ(h_blocked->queued_output_bytes(), 8U);
  EXPECT_FALSE(h_blocked->done());

  // While Session A is blocked on worker 1, Session B must run to completion on
  // worker 2 without stalling.
  exec->enqueue({.tokens = bytes_as_tokens("fast-ok")});
  auto h_fast =
      (*s_fast)->submit(make_msg(MessageRole::kUser, "b"), make_gen_opts(32));
  ASSERT_TRUE(h_fast) << h_fast.error().detail;
  std::array<char, 64> buf{};
  std::string fast_out;
  while (auto n = h_fast->next_output(buf)) {
    fast_out.append(buf.data(), *n);
  }
  EXPECT_EQ(fast_out, "fast-ok");
  EXPECT_EQ(h_fast->wait().finish_reason, FinishReason::kEosToken);

  // Calling wait() on blocked Session A without draining next_output() must
  // discard unread ring bytes and finish cleanly without deadlocking.
  const GenerationResult& blocked_res = h_blocked->wait();
  EXPECT_EQ(blocked_res.finish_reason, FinishReason::kEosToken);
  EXPECT_TRUE(blocked_res.turn_committed);
  EXPECT_EQ(blocked_res.assistant_text, std::string(64, 'A'));
}

TEST(SessionContractTest,
     HistoryExhaustionAndHostStorageMetricsLeavePreviousTurnIntact) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  std::vector<StateSpec> kv = {
      StateSpec{.id = 0,
                .component = models::ComponentKind::kTextDecoder,
                .layer = 0,
                .role = StateRole::kKeyValueCache,
                .reset = StateResetPolicy::kZeroFill,
                .reset_token_id = std::nullopt,
                .geometry = models::FullHistoryKvState{4, 64, 64, true},
                .alias_of_state = std::nullopt}};
  auto [model, tok] = make_session_test_model(*store, std::move(kv), 512);
  auto exec = std::make_shared<ScriptedTurnExecutor>();

  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 512;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  // Single host storage requirements description includes scratch arena backing
  // overhead, and per-session storage requirements are tracked separately.
  const auto& reqs = (*engine)->host_storage_requirements();
  const std::size_t expected_scratch_backing =
      tokenizer::scratch_arena_backing_bytes(
          tok->resources().scratch_bytes_per_encode > 0
              ? static_cast<std::size_t>(
                    tok->resources().scratch_bytes_per_encode)
              : tokenizer::EncodingScratch::kDefaultMaxScratchBytes);
  EXPECT_GE(reqs.scratch_pool_bytes, expected_scratch_backing);
  EXPECT_GT(reqs.worker_decoder_bytes, 0U);
  EXPECT_GT(reqs.request_pool_bytes, 0U);
  EXPECT_GT(reqs.sequence_cache_bytes, 0U);
  EXPECT_GT(reqs.scheduler_bytes, 0U);
  EXPECT_EQ(reqs.steady_state_pool_bytes,
            reqs.scratch_pool_bytes + reqs.worker_decoder_bytes +
                reqs.request_pool_bytes + reqs.sequence_cache_bytes +
                reqs.scheduler_bytes);

  const auto default_sess_reqs =
      (*engine)->default_session_storage_requirements();
  EXPECT_GT(default_sess_reqs.history_text_bytes, 0U);
  EXPECT_GT(default_sess_reqs.message_metadata_bytes, 0U);
  EXPECT_GT(default_sess_reqs.prompt_buffer_bytes, 0U);
  EXPECT_GT(default_sess_reqs.rollback_buffer_bytes, 0U);
  EXPECT_EQ(default_sess_reqs.total_session_bytes,
            default_sess_reqs.history_text_bytes +
                default_sess_reqs.message_metadata_bytes +
                default_sess_reqs.prompt_buffer_bytes +
                default_sess_reqs.rollback_buffer_bytes);

  // Tight history text arena: admission reserves worst-case commit text
  // capacity up front (using tokenizer's exact max_decoded_bytes_per_token,
  // which is 12B in this vocab because of token 261) so an oversized reply
  // bound is rejected BEFORE execution rather than failing at commit.
  const std::size_t per_tok_bytes = tok->max_decoded_bytes_per_token(true);
  ASSERT_GE(per_tok_bytes, 1U);
  SessionOptions tight;
  tight.max_history_messages = 6;
  tight.max_history_text_bytes = per_tok_bytes * 10 + 16;
  auto sess = (*engine)->open_session(tight);
  ASSERT_TRUE(sess);
  EXPECT_EQ((*sess)->storage_requirements().history_text_bytes,
            tight.max_history_text_bytes);
  EXPECT_GT((*sess)->storage_requirements().rollback_buffer_bytes, 0U);

  // Turn 1: user "msg1" (4B) + max_output_tokens=8 (8*per_tok_bytes reserved)
  // admits, streams "reply-01" (8B), and commits (12B used).
  exec->enqueue({.tokens = bytes_as_tokens("reply-01")});
  auto h1 =
      (*sess)->submit(make_msg(MessageRole::kUser, "msg1"), make_gen_opts(8));
  ASSERT_TRUE(h1) << h1.error().detail;
  ASSERT_TRUE(h1->wait().turn_committed);
  const auto msgs_after_t1 = session_messages(**sess);
  const auto toks_after_t1 = session_tokens(**sess);
  ASSERT_EQ(msgs_after_t1.size(), 2U);
  const int calls_after_t1 = exec->call_count();

  // Turn 2a: user input alone exceeds remaining arena -> rejected on admission.
  const std::string huge_user(tight.max_history_text_bytes + 8, 'x');
  auto fail_submit = (*sess)->submit(make_msg(MessageRole::kUser, huge_user),
                                     make_gen_opts(4));
  ASSERT_FALSE(fail_submit.has_value());
  EXPECT_EQ(fail_submit.error().code, ErrorCode::kLimitExceeded);
  EXPECT_EQ(exec->call_count(), calls_after_t1);
  EXPECT_EQ(session_messages(**sess), msgs_after_t1);
  EXPECT_EQ(session_tokens(**sess), toks_after_t1);

  // Turn 2b: user input fits (4B), but max_output_tokens=12 requires
  // 12*per_tok_bytes commit capacity > remaining arena -> rejected at
  // admission BEFORE streaming!
  auto fail_reserve =
      (*sess)->submit(make_msg(MessageRole::kUser, "msg2"), make_gen_opts(12));
  ASSERT_FALSE(fail_reserve.has_value());
  EXPECT_EQ(fail_reserve.error().code, ErrorCode::kLimitExceeded);
  EXPECT_EQ(exec->call_count(), calls_after_t1);
  EXPECT_EQ(session_messages(**sess), msgs_after_t1);
  EXPECT_EQ(session_tokens(**sess), toks_after_t1);

  // Turn 3: small user (2B) + max_output_tokens=8 fits remaining arena on the
  // SAME session -> admits, streams, and commits cleanly!
  exec->enqueue({.tokens = bytes_as_tokens("ok-3")});
  auto h3 =
      (*sess)->submit(make_msg(MessageRole::kUser, "m3"), make_gen_opts(8));
  ASSERT_TRUE(h3) << h3.error().detail;
  std::array<char, 16> out3{};
  std::string text3;
  while (auto n = h3->next_output(out3)) {
    text3.append(out3.data(), *n);
  }
  EXPECT_EQ(text3, "ok-3");
  EXPECT_TRUE(h3->wait().turn_committed);
  EXPECT_EQ((*sess)->message_count(), 4U);

  const auto metrics = (*engine)->host_storage_metrics();
  EXPECT_GE(metrics.scratch_capacity, 1U);
  EXPECT_GE(metrics.request_slot_capacity, 1U);
  EXPECT_GE(metrics.cache_capacity, 1U);
#ifdef METALLM_DIAGNOSTICS
  EXPECT_GE(metrics.scratch_peak_in_use, 1U);
  EXPECT_GE(metrics.request_slots_peak_in_use, 1U);
  EXPECT_GT(metrics.output_ring_peak_bytes, 0U);
#else
  EXPECT_EQ(metrics.scratch_peak_in_use, 0U);
  EXPECT_EQ(metrics.scratch_peak_bytes, 0U);
  EXPECT_EQ(metrics.request_slots_peak_in_use, 0U);
  EXPECT_EQ(metrics.output_ring_peak_bytes, 0U);
  EXPECT_EQ(metrics.cache_peak_entries, 0U);
#endif
}

std::vector<StateSpec> make_single_kv_state() {
  return {StateSpec{.id = 0,
                    .component = models::ComponentKind::kTextDecoder,
                    .layer = 0,
                    .role = StateRole::kKeyValueCache,
                    .reset = StateResetPolicy::kZeroFill,
                    .reset_token_id = std::nullopt,
                    .geometry = models::FullHistoryKvState{4, 64, 64, true},
                    .alias_of_state = std::nullopt}};
}

TEST(SessionContractTest,
     StatelessTurnAndEarlyDropOutliveInferenceEngineHandle) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  // Case 1: Caller submits stateless GenerationRequest, drops InferenceEngine,
  // waits, then destroys GenerationRequest (regression for worker self-join).
  for (int iter = 0; iter < 5; ++iter) {
    auto exec = std::make_shared<ScriptedTurnExecutor>();
    exec->enqueue(
        {.tokens = bytes_as_tokens("stateless-ok"), .pause_after_first = true});
    EngineConfig cfg;
    cfg.model = model;
    cfg.tokenizer = tok;
    cfg.worker_limit = 1;
    cfg.max_context_tokens = 256;
    cfg.executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine);

    const std::array<PromptMessage, 1> msgs{
        make_msg(MessageRole::kUser, "hello")};
    auto h = (*engine)->generate(msgs, {}, make_gen_opts(32));
    ASSERT_TRUE(h);
    exec->wait_until_paused();
    engine->reset();
    exec->release_gate();
    const GenerationResult& res = h->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(res.assistant_text, "stateless-ok");
  }

  // Case 2: Caller drops InferenceEngine AND drops GenerationRequest mid-turn
  // while worker is still running -> cancels, drains worker, joins cleanly on
  // caller thread.
  {
    auto exec = std::make_shared<ScriptedTurnExecutor>();
    exec->enqueue(
        {.tokens = bytes_as_tokens("drop-early"), .pause_after_first = true});
    EngineConfig cfg;
    cfg.model = model;
    cfg.tokenizer = tok;
    cfg.worker_limit = 1;
    cfg.max_context_tokens = 256;
    cfg.executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg));
    ASSERT_TRUE(engine);

    const std::array<PromptMessage, 1> msgs{
        make_msg(MessageRole::kUser, "hello")};
    auto h = (*engine)->generate(msgs, {}, make_gen_opts(32));
    ASSERT_TRUE(h);
    exec->wait_until_paused();
    engine->reset();
    h = GenerationRequest{};  // Cancels, drains worker, joins on caller thread.
  }
}

TEST(SessionContractTest,
     ConcurrentGenerationRequestAccessAndSessionCommittedTokensAreSafe) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 1024);

  auto exec = std::make_shared<ScriptedTurnExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 1024;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  // 1. Concurrent wait(), next_output(), cancel(), queued_output_bytes() on one
  //    canonical GenerationRequest across multiple iterations.
  for (int i = 0; i < 20; ++i) {
    exec->enqueue({.tokens = bytes_as_tokens("concurrent-stream-payload")});
    const std::array<PromptMessage, 1> msgs{
        make_msg(MessageRole::kUser, "ping")};
    auto req = (*engine)->generate(msgs, {}, make_gen_opts(64));
    ASSERT_TRUE(req);
    std::thread reader([&] {
      std::array<char, 16> rbuf{};
      while (req->next_output(rbuf).has_value()) {
      }
    });
    std::thread observer([&] {
      for (int k = 0; k < 16; ++k) {
        (void)req->queued_output_bytes();
        (void)req->done();
      }
      if (i % 3 == 0) {
        req->cancel();
      }
    });
    std::thread waiter([&] { (void)req->wait(); });
    const auto& main_res = req->wait();
    reader.join();
    observer.join();
    waiter.join();
    EXPECT_TRUE(req->done());
    if (i % 3 != 0) {
      EXPECT_EQ(main_res.finish_reason, FinishReason::kEosToken);
    }
  }

  // 2. Concurrent Session::committed_tokens() and Session::messages() while
  //    Session::submit() performs in-place prompt exchange and commit/rollback.
  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess);
  std::atomic<bool> stop_reader{false};
  std::thread tok_reader([&] {
    std::vector<std::uint32_t> tok_buf(1024);
    std::vector<PromptMessage> msg_buf(64);
    while (!stop_reader.load(std::memory_order_acquire)) {
      const auto tn = (*sess)->committed_tokens(tok_buf);
      const auto mn = (*sess)->messages(msg_buf);
      EXPECT_TRUE(tn.has_value());
      EXPECT_TRUE(mn.has_value());
    }
  });
  for (int t = 0; t < 15; ++t) {
    exec->enqueue({.tokens = bytes_as_tokens("ok")});
    auto h =
        (*sess)->submit(make_msg(MessageRole::kUser, "hi"), make_gen_opts(16));
    ASSERT_TRUE(h) << h.error().detail;
    if (t % 4 == 3) {
      h->cancel();
    }
    (void)h->wait();
  }
  stop_reader.store(true, std::memory_order_release);
  tok_reader.join();
  EXPECT_GT((*sess)->message_count(), 0U);
}

TEST(SessionContractTest,
     ToolSchemaAndCallHistoryInGenerateMatchEncodePromptExactly) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 1024);

  auto exec = std::make_shared<ScriptedTurnExecutor>();
  exec->enqueue({.tokens = bytes_as_tokens("sunny")});
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 1024;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  const std::array<tokenizer::ToolDefinition, 1> tools{tokenizer::ToolDefinition{
      .name = "get_weather",
      .description = "Look up weather",
      .parameters_json =
          R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]})",
      .raw_json = {}}};
  PromptOptions opts;
  opts.tools = tools;

  const std::array<tokenizer::ToolCall, 1> tc_views{
      {{.id = "c1",
        .name = "get_weather",
        .arguments_json = R"({"city":"Rome","days":2})"}}};
  const std::array<PromptMessage, 3> msgs{
      {{.role = MessageRole::kUser,
        .content = "Weather in Rome?",
        .reasoning_content = std::nullopt,
        .tool_calls = {},
        .tool_call_id = std::nullopt,
        .name = std::nullopt},
       {.role = MessageRole::kAssistant,
        .content = "",
        .reasoning_content = std::nullopt,
        .tool_calls = tc_views,
        .tool_call_id = std::nullopt,
        .name = std::nullopt},
       {.role = MessageRole::kTool,
        .content = R"({"temp":24.5})",
        .reasoning_content = std::nullopt,
        .tool_calls = {},
        .tool_call_id = std::string_view("c1"),
        .name = std::string_view("get_weather")}}};

  auto scratch = tok->create_scratch();
  std::vector<std::uint32_t> expected_buf(1024);
  auto expected = tok->encode_prompt(msgs, opts, scratch, expected_buf);
  ASSERT_TRUE(expected) << expected.error().detail;

  auto h = (*engine)->generate(msgs, opts, make_gen_opts(32));
  ASSERT_TRUE(h) << h.error().detail;
  const auto& res = h->wait();
  EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(res.assistant_text, "sunny");
  const auto observed = exec->observed_prompts();
  ASSERT_EQ(observed.size(), 1U);
  EXPECT_TRUE(std::ranges::equal(observed[0], expected->token_ids));
}

TEST(SessionContractTest,
     SequenceCachePressureReusesIdleAndPreservesActivePinsAcrossSessions) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  class DirectStateExecutor final : public TurnExecutor {
   public:
    Result<void> run_turn(const TurnExecutionInput& input,
                          TurnExecutionSink& sink,
                          const TurnCancellation& /*cancel*/) const override {
      sink.on_prefill_complete(input.prompt_tokens.size());
      (void)sink.on_token('o', true);
      (void)sink.on_token('k', true);
      (void)sink.on_token(258, true);
      const std::array<StateOwnerCheckpoint, 1> owners{
          {{.state_id = 0,
            .processed_position = input.prompt_tokens.size(),
            .checkpoint_positions = {},
            .earliest_retained_position = 0}}};
      const SequenceCacheUpdate upd{
          .cached_tokens = input.prompt_tokens,
          .processed_tokens = input.prompt_tokens.size(),
          .has_next_token_logits = false,
          .state_owners = owners,
          .storage_generation = 1};
      sink.on_state_update(upd);
      return {};
    }
  };

  auto pool = std::make_shared<SequenceCachePool>(2);
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 256;
  cfg.cache_pool = pool;
  cfg.executor = std::make_shared<DirectStateExecutor>();
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  auto s1 = (*engine)->open_session({}).value();
  auto s2 = (*engine)->open_session({}).value();
  auto s3 = (*engine)->open_session({}).value();

  // Fill both slots with s1 (handle 1) and s2 (handle 2).
  auto h1 = s1->submit(make_msg(MessageRole::kUser, "a"), make_gen_opts(16));
  ASSERT_TRUE(h1);
  ASSERT_TRUE(h1->wait().turn_committed);
  const auto opt_id1 = s1->cache_handle_id();
  ASSERT_TRUE(opt_id1.has_value());
  const std::uint64_t id1 = opt_id1.value_or(0);

  auto h2 = s2->submit(make_msg(MessageRole::kUser, "b"), make_gen_opts(16));
  ASSERT_TRUE(h2);
  ASSERT_TRUE(h2->wait().turn_committed);
  const auto opt_id2 = s2->cache_handle_id();
  ASSERT_TRUE(opt_id2.has_value());
  const std::uint64_t id2 = opt_id2.value_or(0);
  EXPECT_NE(id1, id2);

  // Follow-up turn on s1 replaces s1's own superseded private slot while
  // keeping s2's slot live!
  auto h3 = s1->submit(make_msg(MessageRole::kUser, "c"), make_gen_opts(16));
  ASSERT_TRUE(h3);
  ASSERT_TRUE(h3->wait().turn_committed);
  const auto opt_id3 = s1->cache_handle_id();
  ASSERT_TRUE(opt_id3.has_value());
  const std::uint64_t id3 = opt_id3.value_or(0);
  EXPECT_GT(id3, id2);
  EXPECT_TRUE(pool->is_live(id3));
  EXPECT_TRUE(pool->is_live(id2));

  // Pin s1's slot; s3 must evict idle s2 without disturbing pinned s1.
  {
    auto pin_s1 = pool->pin(id3);
    ASSERT_TRUE(pin_s1);
    EXPECT_EQ(pin_s1.handle_id(), id3);
    auto h4 = s3->submit(make_msg(MessageRole::kUser, "d"), make_gen_opts(16));
    ASSERT_TRUE(h4);
    ASSERT_TRUE(h4->wait().turn_committed);
    const auto opt_id4 = s3->cache_handle_id();
    ASSERT_TRUE(opt_id4.has_value());
    const std::uint64_t id4 = opt_id4.value_or(0);
    EXPECT_TRUE(pool->is_live(id3));
    EXPECT_TRUE(pool->is_live(id4));
    EXPECT_FALSE(pool->is_live(id2));
  }

  // s2 cleanly falls back to replay after eviction and commits a new handle.
  auto h5 = s2->submit(make_msg(MessageRole::kUser, "e"), make_gen_opts(16));
  ASSERT_TRUE(h5);
  const auto& r5 = h5->wait();
  EXPECT_TRUE(r5.turn_committed);
  EXPECT_TRUE(r5.resume_plan.full_recompute);
  const auto opt_id5 = s2->cache_handle_id();
  ASSERT_TRUE(opt_id5.has_value());
  EXPECT_NE(opt_id5.value_or(0), id2);
}

TEST(SessionContractTest, RepeatedCancellationSupportsSustainedReuse) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  // Sustained repeated cancellations (> 8x slot count) with live
  // TurnCancellation::wait gate and committing retry.
  auto exec = std::make_shared<ScriptedTurnExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_in_flight_requests = 2;
  cfg.max_context_tokens = 256;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);
  auto sess = (*engine)->open_session({}).value();

  for (int i = 0; i < 16; ++i) {
    exec->reset_gate();
    exec->enqueue(
        {.tokens = bytes_as_tokens("abcdef"), .pause_after_first = true});
    auto h = sess->submit(make_msg(MessageRole::kUser, "cancel-me"),
                          make_gen_opts(16));
    ASSERT_TRUE(h) << h.error().detail;
    exec->wait_until_paused();
    h->cancel();
    const auto& r = h->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(r.turn_committed);
  }

  exec->enqueue({.tokens = bytes_as_tokens("recovered")});
  auto ok_h =
      sess->submit(make_msg(MessageRole::kUser, "retry"), make_gen_opts(16));
  ASSERT_TRUE(ok_h) << ok_h.error().detail;
  const auto& ok_r = ok_h->wait();
  EXPECT_EQ(ok_r.finish_reason, FinishReason::kEosToken);
  EXPECT_EQ(ok_r.assistant_text, "recovered");
  EXPECT_TRUE(ok_r.turn_committed);
}

TEST(SessionContractTest,
     TurnCancellationWaitSafeAcrossEntryStopNormalWakeupAndWorkerReuse) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  // Bounded CV synchronization at the executor boundary: makes zero
  // assumptions about predicate evaluation counts, callback strategy, or
  // wall-clock sleeps.
  class GateSyncExecutor final : public TurnExecutor {
   public:
    enum class Mode : std::uint8_t {
      kAlreadyStopped,
      kCancelRacingWait,
      kNormalWakeup,
      kNormalReply
    };

    mutable std::atomic<Mode> mode{Mode::kAlreadyStopped};
    mutable std::mutex gate_mu;
    mutable std::condition_variable gate_cv;
    mutable bool entered_executor = false;
    mutable bool allow_entry_wait = false;
    mutable bool ready_for_signal = false;
    mutable bool producer_signalled = false;
    mutable std::atomic<bool> lock_held_on_return{false};
    mutable std::atomic<bool> wait_returned_value{false};

    void reset_gates() const {
      const std::scoped_lock lk(gate_mu);
      entered_executor = false;
      allow_entry_wait = false;
      ready_for_signal = false;
      producer_signalled = false;
      lock_held_on_return.store(false, std::memory_order_release);
      wait_returned_value.store(false, std::memory_order_release);
    }

    Result<void> run_turn(const TurnExecutionInput& input,
                          TurnExecutionSink& sink,
                          const TurnCancellation& stop) const override {
      sink.on_prefill_complete(input.prompt_tokens.size());
      const Mode m = mode.load(std::memory_order_acquire);

      if (m == Mode::kAlreadyStopped) {
        {
          std::unique_lock lk(gate_mu);
          entered_executor = true;
          gate_cv.notify_all();
          gate_cv.wait_for(lk, std::chrono::seconds(5),
                           [&] { return allow_entry_wait; });
        }
        std::mutex mtx;
        std::condition_variable cv;
        std::unique_lock lock(mtx);
        const bool res = stop.wait(cv, lock, [] { return false; });
        lock_held_on_return.store(lock.owns_lock(), std::memory_order_release);
        wait_returned_value.store(res, std::memory_order_release);
        return {};
      }

      if (m == Mode::kCancelRacingWait) {
        std::mutex mtx;
        std::condition_variable cv;
        std::unique_lock lock(mtx);
        {
          const std::scoped_lock lk(gate_mu);
          entered_executor = true;
        }
        gate_cv.notify_all();
        const bool res = stop.wait(cv, lock, [] { return false; });
        lock_held_on_return.store(lock.owns_lock(), std::memory_order_release);
        wait_returned_value.store(res, std::memory_order_release);
        return {};
      }

      if (m == Mode::kNormalWakeup) {
        std::mutex mtx;
        std::condition_variable cv;
        bool ready = false;
        struct ProducerGuard {
          std::mutex* gmu = nullptr;
          std::condition_variable* gcv = nullptr;
          bool* gflag = nullptr;
          std::thread th;
          ~ProducerGuard() {
            if (gmu != nullptr && gflag != nullptr) {
              {
                const std::scoped_lock lk(*gmu);
                *gflag = true;
              }
              gcv->notify_all();
            }
            if (th.joinable()) {
              th.join();
            }
          }
        } prod_guard{&gate_mu, &gate_cv, &ready_for_signal, {}};

        prod_guard.th = std::thread([&] {
          {
            std::unique_lock lk(gate_mu);
            gate_cv.wait_for(lk, std::chrono::seconds(5),
                             [&] { return ready_for_signal; });
          }
          {
            const std::scoped_lock lk(mtx);
            ready = true;
          }
          cv.notify_one();
          {
            const std::scoped_lock lk(gate_mu);
            producer_signalled = true;
          }
          gate_cv.notify_all();
        });

        std::unique_lock lock(mtx);
        {
          const std::scoped_lock lk(gate_mu);
          ready_for_signal = true;
        }
        gate_cv.notify_all();
        const bool res = stop.wait(cv, lock, [&] { return ready; });
        lock_held_on_return.store(lock.owns_lock(), std::memory_order_release);
        wait_returned_value.store(res, std::memory_order_release);
        lock.unlock();
        prod_guard.th.join();
        for (const std::uint32_t id : bytes_as_tokens("woke")) {
          if (!sink.on_token(id, true)) break;
        }
        return {};
      }

      for (const std::uint32_t id : bytes_as_tokens("reused")) {
        if (!sink.on_token(id, true)) break;
      }
      return {};
    }
  };

  auto exec = std::make_shared<GateSyncExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_in_flight_requests = 1;
  cfg.max_context_tokens = 256;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);
  auto sess = (*engine)->open_session({}).value();

  // Declare `active_req` BEFORE `gate_guard` so on any ASSERT_* failure
  // `~GateReleaseGuard()` wakes the executor BEFORE `~GenerationRequest()`
  // cancels and waits for the worker to finish.
  std::optional<GenerationRequest> active_req;
  struct GateReleaseGuard {
    std::shared_ptr<GateSyncExecutor> ex;
    ~GateReleaseGuard() {
      if (ex) {
        {
          const std::scoped_lock lk(ex->gate_mu);
          ex->allow_entry_wait = true;
          ex->ready_for_signal = true;
        }
        ex->gate_cv.notify_all();
      }
    }
  } gate_guard{exec};

  // 1. Already-requested stop before TurnCancellation::wait() returns false
  // immediately while keeping caller's lock owned and rolling back session.
  {
    exec->reset_gates();
    exec->mode.store(GateSyncExecutor::Mode::kAlreadyStopped,
                     std::memory_order_release);
    auto h =
        sess->submit(make_msg(MessageRole::kUser, "pre"), make_gen_opts(16));
    ASSERT_TRUE(h) << h.error().detail;
    active_req.emplace(std::move(*h));
    {
      std::unique_lock lk(exec->gate_mu);
      ASSERT_TRUE(exec->gate_cv.wait_for(
          lk, std::chrono::seconds(5), [&] { return exec->entered_executor; }));
    }
    active_req->cancel();
    {
      const std::scoped_lock lk(exec->gate_mu);
      exec->allow_entry_wait = true;
    }
    exec->gate_cv.notify_all();
    const auto& r = active_req->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(r.turn_committed);
    EXPECT_TRUE(exec->lock_held_on_return.load(std::memory_order_acquire));
    EXPECT_FALSE(exec->wait_returned_value.load(std::memory_order_acquire));
    active_req.reset();
    std::array<PromptMessage, 4> msgs{};
    auto count = sess->messages(msgs);
    ASSERT_TRUE(count);
    EXPECT_EQ(*count, 0U);
  }

  // 2. Cancellation racing entry into or pending inside TurnCancellation::wait
  // completes without deadlock, preserves lock ownership, and rolls back.
  for (int iter = 0; iter < 8; ++iter) {
    exec->reset_gates();
    exec->mode.store(GateSyncExecutor::Mode::kCancelRacingWait,
                     std::memory_order_release);
    auto h =
        sess->submit(make_msg(MessageRole::kUser, "gate"), make_gen_opts(16));
    ASSERT_TRUE(h) << h.error().detail;
    active_req.emplace(std::move(*h));
    {
      std::unique_lock lk(exec->gate_mu);
      ASSERT_TRUE(exec->gate_cv.wait_for(
          lk, std::chrono::seconds(5), [&] { return exec->entered_executor; }));
    }
    active_req->cancel();
    const auto& r = active_req->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(r.turn_committed);
    EXPECT_TRUE(exec->lock_held_on_return.load(std::memory_order_acquire));
    EXPECT_FALSE(exec->wait_returned_value.load(std::memory_order_acquire));
    active_req.reset();
    std::array<PromptMessage, 4> msgs{};
    auto count = sess->messages(msgs);
    ASSERT_TRUE(count);
    EXPECT_EQ(*count, 0U);
  }

  // 3. Normal predicate wakeup without cancellation preserves lock & commits.
  {
    exec->reset_gates();
    exec->mode.store(GateSyncExecutor::Mode::kNormalWakeup,
                     std::memory_order_release);
    auto h =
        sess->submit(make_msg(MessageRole::kUser, "wake"), make_gen_opts(16));
    ASSERT_TRUE(h) << h.error().detail;
    active_req.emplace(std::move(*h));
    const auto& r = active_req->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.assistant_text, "woke");
    EXPECT_TRUE(r.turn_committed);
    EXPECT_TRUE(exec->lock_held_on_return.load(std::memory_order_acquire));
    EXPECT_TRUE(exec->wait_returned_value.load(std::memory_order_acquire));
    active_req.reset();
  }

  // 4. Subsequent worker reuse on the same single-slot engine succeeds cleanly.
  {
    exec->reset_gates();
    exec->mode.store(GateSyncExecutor::Mode::kNormalReply,
                     std::memory_order_release);
    auto h =
        sess->submit(make_msg(MessageRole::kUser, "after"), make_gen_opts(16));
    ASSERT_TRUE(h) << h.error().detail;
    active_req.emplace(std::move(*h));
    const auto& r = active_req->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.assistant_text, "reused");
    EXPECT_TRUE(r.turn_committed);
    active_req.reset();
  }
}

// Contract: on a single-worker, single-slot engine, retaining a completed
// GenerationRequest keeps its result views readable and legitimately refuses
// concurrent submission with kBusy; releasing the completed request makes the
// single slot immediately reusable on the next submit across both cancelled
// (leaving history unchanged) and successful turns without sleeps or retries.
TEST(SessionContractTest,
     SingleSlotImmediatelyReusableAfterReleaseAndHonorsRetainedHandle) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 1024);

  class SwitchableExecutor final : public TurnExecutor {
   public:
    mutable std::atomic<bool> fail_cancelled{false};
    Result<void> run_turn(const TurnExecutionInput& input,
                          TurnExecutionSink& sink,
                          const TurnCancellation&) const override {
      if (fail_cancelled.load(std::memory_order_acquire)) {
        return std::unexpected(Error{.stage = Stage::kInference,
                                     .code = ErrorCode::kCancelled,
                                     .retryability = Retryability::kTransient,
                                     .artifact = {},
                                     .file = {},
                                     .detail = "cancelled"});
      }
      sink.on_prefill_complete(input.prompt_tokens.size());
      for (const std::uint32_t id : bytes_as_tokens("ok")) {
        if (!sink.on_token(id, true)) break;
      }
      return {};
    }
  };

  auto exec = std::make_shared<SwitchableExecutor>();
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_in_flight_requests = 1;
  cfg.max_context_tokens = 1024;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine) << engine.error().detail;
  auto sess = (*engine)->open_session({}).value();

  // 1. Retaining a completed GenerationRequest keeps its slot pinned (genuine
  // exhaustion returns kBusy) and result views readable until released.
  {
    auto held =
        sess->submit(make_msg(MessageRole::kUser, "first"), make_gen_opts(16));
    ASSERT_TRUE(held) << held.error().detail;
    const GenerationResult& r = held->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.assistant_text, "ok");
    EXPECT_TRUE(r.turn_committed);

    auto busy = sess->submit(make_msg(MessageRole::kUser, "blocked"),
                             make_gen_opts(16));
    ASSERT_FALSE(busy);
    EXPECT_EQ(busy.error().code, ErrorCode::kBusy);
    EXPECT_EQ(r.assistant_text, "ok");
  }

  // Immediately after `held` is destroyed, the single slot is reusable.
  {
    auto next =
        sess->submit(make_msg(MessageRole::kUser, "second"), make_gen_opts(16));
    ASSERT_TRUE(next) << next.error().detail;
    const GenerationResult& r = next->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.assistant_text, "ok");
    EXPECT_TRUE(r.turn_committed);
  }

  std::array<PromptMessage, 16> hist_buf{};
  auto before_cancel_msgs = sess->messages(hist_buf);
  ASSERT_TRUE(before_cancel_msgs);
  EXPECT_EQ(*before_cancel_msgs, 4U);

  // 2. Repeated immediate reuse after cancelled turns: zero kBusy refusals,
  // history unchanged across all cancellations.
  exec->fail_cancelled.store(true, std::memory_order_release);
  for (int i = 0; i < 200; ++i) {
    auto req =
        sess->submit(make_msg(MessageRole::kUser, "c"), make_gen_opts(16));
    ASSERT_TRUE(req) << "unexpected refusal on cancelled turn " << i << ": "
                     << req.error().detail;
    const GenerationResult& r = req->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(r.turn_committed);
  }
  auto after_cancel_msgs = sess->messages(hist_buf);
  ASSERT_TRUE(after_cancel_msgs);
  EXPECT_EQ(*after_cancel_msgs, 4U);

  // 3. Repeated immediate reuse after successful turns on a fresh session.
  exec->fail_cancelled.store(false, std::memory_order_release);
  auto sess2 = (*engine)->open_session({}).value();
  for (int i = 0; i < 20; ++i) {
    auto req =
        sess2->submit(make_msg(MessageRole::kUser, "s"), make_gen_opts(8));
    ASSERT_TRUE(req) << "unexpected refusal on successful turn " << i << ": "
                     << req.error().detail;
    const GenerationResult& r = req->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.assistant_text, "ok");
    EXPECT_TRUE(r.turn_committed);
  }
}

TEST(SessionContractTest,
     SessionSizingAccountsForRetainedToolsAndScopeOnceAndMatchesCreation) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 256;
  cfg.executor = std::make_shared<ScriptedTurnExecutor>();
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  // Default sizing matches session_storage_requirements({}) and an opened
  // default session.
  const auto def_est = (*engine)->default_session_storage_requirements();
  EXPECT_EQ(def_est, (*engine)->session_storage_requirements({}));
  auto def_sess = (*engine)->open_session({});
  ASSERT_TRUE(def_sess);
  EXPECT_EQ((*def_sess)->storage_requirements(), def_est);
  EXPECT_EQ(def_est.session_config_bytes, 0U);

  // Compare an empty session and a tool-heavy + scoped session with identical
  // history bounds.
  SessionOptions plain_opts;
  plain_opts.max_history_messages = 64;
  plain_opts.max_history_text_bytes = 32768;
  const auto plain_est = (*engine)->session_storage_requirements(plain_opts);
  auto plain_sess = (*engine)->open_session(plain_opts);
  ASSERT_TRUE(plain_sess);
  EXPECT_EQ((*plain_sess)->storage_requirements(), plain_est);
  EXPECT_EQ(plain_est.session_config_bytes, 0U);

  const std::string big_desc(65536, 'x');
  const std::array<tokenizer::ToolDefinition, 1> tools{{
      tokenizer::ToolDefinition{.name = "find",
                                .description = big_desc,
                                .parameters_json = "{}",
                                .raw_json = {}},
  }};
  const std::string_view scope = "team-tools-scope";
  SessionOptions tool_opts = plain_opts;
  tool_opts.prompt_options.tools = tools;
  tool_opts.shared_prefix_scope = scope;

  const auto tool_est = (*engine)->session_storage_requirements(tool_opts);
  auto tool_sess = (*engine)->open_session(tool_opts);
  ASSERT_TRUE(tool_sess);
  EXPECT_EQ((*tool_sess)->storage_requirements(), tool_est);

  const std::uint64_t expected_retained =
      static_cast<std::uint64_t>(sizeof(tokenizer::ToolDefinition)) +
      tools[0].name.size() + tools[0].description.size() +
      tools[0].parameters_json.size() + scope.size();
  EXPECT_EQ(tool_est.session_config_bytes, expected_retained);
  EXPECT_EQ(tool_est.history_text_bytes, plain_est.history_text_bytes);
  EXPECT_EQ(tool_est.message_metadata_bytes, plain_est.message_metadata_bytes);
  EXPECT_EQ(tool_est.prompt_buffer_bytes, plain_est.prompt_buffer_bytes);
  EXPECT_EQ(tool_est.rollback_buffer_bytes, plain_est.rollback_buffer_bytes);
  EXPECT_EQ(tool_est.total_session_bytes - plain_est.total_session_bytes,
            expected_retained);
}

TEST(SessionContractTest,
     StatelessGenerateTracksPrefixLengthAcrossLongShortFailureAndReuse) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  class RecordingExecutor final : public TurnExecutor {
   public:
    mutable std::mutex mutex;
    mutable std::vector<std::vector<std::uint32_t>> seen_prompts;

    Result<void> run_turn(const TurnExecutionInput& input,
                          TurnExecutionSink& sink,
                          const TurnCancellation& /*stop*/) const override {
      {
        const std::scoped_lock lk(mutex);
        seen_prompts.emplace_back(input.prompt_tokens.begin(),
                                  input.prompt_tokens.end());
      }
      sink.on_prefill_complete(input.prompt_tokens.size());
      (void)sink.on_token(static_cast<std::uint32_t>('o'), true);
      (void)sink.on_token(static_cast<std::uint32_t>('k'), true);
      return {};
    }
  };

  auto exec = std::make_shared<RecordingExecutor>();
  auto pool = std::make_shared<SequenceCachePool>(4);
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_in_flight_requests = 1;  // Force every generate() onto the same slot.
  cfg.max_context_tokens = 256;
  cfg.cache_pool = pool;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  tokenizer::EncodingScratch scratch;
  std::vector<std::uint32_t> expected_long(256);
  std::vector<std::uint32_t> expected_short(256);

  const std::string long_text(96, 'L');
  const std::array<PromptMessage, 1> long_msgs = {
      make_msg(MessageRole::kUser, long_text)};
  const std::array<PromptMessage, 1> short_msgs = {
      make_msg(MessageRole::kUser, "hi")};

  auto enc_long =
      tok->encode_prompt(long_msgs, PromptOptions{}, scratch, expected_long);
  ASSERT_TRUE(enc_long);
  auto enc_short =
      tok->encode_prompt(short_msgs, PromptOptions{}, scratch, expected_short);
  ASSERT_TRUE(enc_short);
  ASSERT_GT(enc_long->token_ids.size(), enc_short->token_ids.size() + 40U);

  // 1. Long prompt fills prefix of slot 0.
  {
    auto h = (*engine)->generate(long_msgs, PromptOptions{}, make_gen_opts(8));
    ASSERT_TRUE(h) << h.error().detail;
    const auto& r = h->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.prompt_tokens, enc_long->token_ids.size());
  }

  // 2. Short prompt on the exact same slot must expose ONLY its own prefix.
  {
    auto h = (*engine)->generate(short_msgs, PromptOptions{}, make_gen_opts(8));
    ASSERT_TRUE(h) << h.error().detail;
    const auto& r = h->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.prompt_tokens, enc_short->token_ids.size());
  }

  // 3. Failing admission (prompt + max_output_tokens > 256) returns slot
  // cleanly without corrupting subsequent reuse.
  {
    auto fail =
        (*engine)->generate(long_msgs, PromptOptions{}, make_gen_opts(250));
    ASSERT_FALSE(fail.has_value());
    EXPECT_EQ(fail.error().code, ErrorCode::kLimitExceeded);
  }

  // 4. Subsequent short prompt reuse succeeds with exact short prefix.
  {
    auto h = (*engine)->generate(short_msgs, PromptOptions{}, make_gen_opts(8));
    ASSERT_TRUE(h) << h.error().detail;
    const auto& r = h->wait();
    EXPECT_EQ(r.finish_reason, FinishReason::kEosToken);
    EXPECT_EQ(r.prompt_tokens, enc_short->token_ids.size());
  }

  ASSERT_EQ(exec->seen_prompts.size(), 3U);
  EXPECT_TRUE(std::ranges::equal(exec->seen_prompts[0], enc_long->token_ids));
  EXPECT_TRUE(std::ranges::equal(exec->seen_prompts[1], enc_short->token_ids));
  EXPECT_TRUE(std::ranges::equal(exec->seen_prompts[2], enc_short->token_ids));
}

TEST(
    ResumeSelectionTest,
    SharedRadixSelectsBestSparseCheckpointAndHandlesMixedDuplicateNestedAndLargePools) {
  // 1. 4,096-token prompt with sparse-checkpoint matches at 3,584 (cp=2,048)
  //    and 3,200 (cp=3,072): must choose 3,072 (replay 1,024); removing that
  //    snapshot must fall back to 2,048 (replay 2,048).
  {
    ResolvedModel hybrid;
    hybrid.artifact.manifest.id.hex = std::string(64, 'c');
    hybrid.family = "qwen4";
    hybrid.state = {
        StateSpec{.id = 0,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 0,
                  .role = StateRole::kRecurrentMatrix,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FixedTensorState{{16, 64, 64}, {}},
                  .alias_of_state = std::nullopt},
        StateSpec{.id = 1,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 3,
                  .role = StateRole::kKeyValueCache,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FullHistoryKvState{4, 128, 128, true},
                  .alias_of_state = std::nullopt}};
    const auto layout = runtime::compile_prepared_state_layout(hybrid);
    SequenceCachePool pool(
        SequenceCachePool::Config{.max_entries = 16,
                                  .max_tokens_per_entry = 4096,
                                  .max_state_owners = 4,
                                  .max_checkpoints_per_owner = 8});
    pool.bind_state_layout(layout);
    const SequenceExecutionIdentity id = make_execution_identity(hybrid);

    std::vector<std::uint32_t> prompt(4096);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      prompt[i] = static_cast<std::uint32_t>(100U + i);
    }

    // Snapshot A: matches 3,584 tokens, checkpoint at 2,048 (and 3,800 beyond
    // mismatch).
    std::vector<std::uint32_t> toks_a = prompt;
    for (std::size_t i = 3584; i < 3800; ++i) {
      toks_a[i] = static_cast<std::uint32_t>(90000U + i);
    }
    toks_a.resize(3800);
    const std::array<std::uint64_t, 2> cp_a = {2048U, 3800U};
    const std::array<StateOwnerCheckpoint, 2> owners_a = {
        StateOwnerCheckpoint{.state_id = 0,
                             .processed_position = 3800U,
                             .checkpoint_positions = cp_a},
        StateOwnerCheckpoint{.state_id = 1,
                             .processed_position = 3800U,
                             .checkpoint_positions = {}}};
    auto ha = pool.publish_shared_prefix(
        "hybrid-scope", id,
        SequenceCacheUpdate{.cached_tokens = toks_a,
                            .processed_tokens = 3800U,
                            .has_next_token_logits = false,
                            .state_owners = owners_a,
                            .storage_generation = 1});
    ASSERT_TRUE(ha);

    // Snapshot B: matches 3,200 tokens, checkpoint at 3,072.
    std::vector<std::uint32_t> toks_b = prompt;
    for (std::size_t i = 3200; i < 3400; ++i) {
      toks_b[i] = static_cast<std::uint32_t>(70000U + i);
    }
    toks_b.resize(3400);
    const std::array<std::uint64_t, 2> cp_b = {3072U, 3400U};
    const std::array<StateOwnerCheckpoint, 2> owners_b = {
        StateOwnerCheckpoint{.state_id = 0,
                             .processed_position = 3400U,
                             .checkpoint_positions = cp_b},
        StateOwnerCheckpoint{.state_id = 1,
                             .processed_position = 3400U,
                             .checkpoint_positions = {}}};
    auto hb = pool.publish_shared_prefix(
        "hybrid-scope", id,
        SequenceCacheUpdate{.cached_tokens = toks_b,
                            .processed_tokens = 3400U,
                            .has_next_token_logits = false,
                            .state_owners = owners_b,
                            .storage_generation = 2});
    ASSERT_TRUE(hb);

    {
      const auto pick1 = pool.select_and_pin({.prompt_tokens = prompt,
                                              .expected_identity = &id,
                                              .sharing_scope = "hybrid-scope"});
      ASSERT_TRUE(pick1.lease);
      EXPECT_EQ(pick1.lease.handle_id(), *hb);
      EXPECT_EQ(pick1.plan.resume_position, 3072U);
      EXPECT_EQ(pick1.plan.replay_tokens, 1024U);
      EXPECT_TRUE(pick1.plan.shared_prefix_hit);
    }

    // Evicting B leaves A selectable at 2,048.
    ASSERT_TRUE(pool.evict_handle(*hb));
    {
      const auto pick2 = pool.select_and_pin({.prompt_tokens = prompt,
                                              .expected_identity = &id,
                                              .sharing_scope = "hybrid-scope"});
      ASSERT_TRUE(pick2.lease);
      EXPECT_EQ(pick2.lease.handle_id(), *ha);
      EXPECT_EQ(pick2.plan.resume_position, 2048U);
      EXPECT_EQ(pick2.plan.replay_tokens, 2048U);
    }
  }

  // 2. Private vs shared competition, duplicate keys, nested prefixes, and
  //    >64-entry pools with mixed lengths (no 64-bit mask limit).
  {
    ResolvedModel kv_model;
    kv_model.artifact.manifest.id.hex = std::string(64, 'd');
    kv_model.family = "qwen3";
    kv_model.state = make_single_kv_state();
    const auto layout = runtime::compile_prepared_state_layout(kv_model);

    constexpr std::size_t kPoolCap = 96;
    SequenceCachePool pool(
        SequenceCachePool::Config{.max_entries = kPoolCap,
                                  .max_tokens_per_entry = 512,
                                  .max_state_owners = 2,
                                  .max_checkpoints_per_owner = 8});
    pool.bind_state_layout(layout);
    const SequenceExecutionIdentity id = make_execution_identity(kv_model);

    std::vector<std::uint32_t> base(256);
    for (std::size_t i = 0; i < base.size(); ++i) {
      base[i] = static_cast<std::uint32_t>(1000U + i);
    }
    auto publish_shared_len = [&](std::span<const std::uint32_t> toks,
                                  bool with_logits,
                                  std::optional<std::uint32_t> logits_slot,
                                  std::uint64_t gen) {
      const std::array<StateOwnerCheckpoint, 1> owners = {StateOwnerCheckpoint{
          .state_id = 0, .processed_position = toks.size()}};
      return pool.publish_shared_prefix(
          "multi", id,
          SequenceCacheUpdate{.cached_tokens = toks,
                              .processed_tokens = toks.size(),
                              .has_next_token_logits = with_logits,
                              .retained_logits_slot = logits_slot,
                              .state_owners = owners,
                              .storage_generation = gen});
    };

    // Nested prefixes on the same branch: 32, 96, 160, plus duplicate key
    // at 96.
    auto h32 =
        publish_shared_len(std::span(base).first(32), false, std::nullopt, 1);
    auto h96_a =
        publish_shared_len(std::span(base).first(96), false, std::nullopt, 2);
    auto h96_b = publish_shared_len(std::span(base).first(96), true, 1U, 3);
    auto h160 =
        publish_shared_len(std::span(base).first(160), false, std::nullopt, 4);
    ASSERT_TRUE(h32 && h96_a && h96_b && h160);

    // Fill >64 additional mixed-length entries to exceed any 64-entry bitset.
    std::vector<std::uint32_t> scratch_toks;
    for (std::size_t idx = 0; idx < 72; ++idx) {
      const std::size_t len = 16U + (idx % 12U) * 16U;
      scratch_toks.resize(len);
      for (std::size_t t = 0; t < len; ++t) {
        scratch_toks[t] =
            (t < 8U) ? base[t]
                     : static_cast<std::uint32_t>(50000U + idx * 512U + t);
      }
      auto h =
          publish_shared_len(scratch_toks, false, std::nullopt, 100U + idx);
      ASSERT_TRUE(h) << h.error().detail;
    }
    EXPECT_EQ(pool.live_count(), 76U);

    // Query at exact 96: h96_b (has logits) gives 96/0-replay; removing h96_b
    // preserves h96_a and h160 (giving 95/1-replay).
    {
      const auto r =
          pool.select_and_pin({.prompt_tokens = std::span(base).first(96),
                               .expected_identity = &id,
                               .sharing_scope = "multi"});
      ASSERT_TRUE(r.lease);
      EXPECT_EQ(r.lease.handle_id(), *h96_b);
      EXPECT_EQ(r.plan.resume_position, 96U);
      EXPECT_EQ(r.plan.replay_tokens, 0U);
      EXPECT_TRUE(r.plan.uses_retained_logits);
    }
    ASSERT_TRUE(pool.evict_handle(*h96_b));
    {
      const auto r =
          pool.select_and_pin({.prompt_tokens = std::span(base).first(120),
                               .expected_identity = &id,
                               .sharing_scope = "multi"});
      ASSERT_TRUE(r.lease);
      EXPECT_EQ(r.plan.resume_position, 120U - 1U);
    }
    ASSERT_TRUE(pool.evict_handle(*h160));
    {
      // With h160 and h96_b removed, duplicate h96_a still serves 96!
      const auto r =
          pool.select_and_pin({.prompt_tokens = std::span(base).first(120),
                               .expected_identity = &id,
                               .sharing_scope = "multi"});
      ASSERT_TRUE(r.lease);
      EXPECT_EQ(r.lease.handle_id(), *h96_a);
      EXPECT_EQ(r.plan.resume_position, 96U);
    }
    ASSERT_TRUE(pool.evict_handle(*h96_a));
    {
      // With both 96 duplicates removed, nested shorter prefix h32 still serves
      // 32!
      const auto r =
          pool.select_and_pin({.prompt_tokens = std::span(base).first(120),
                               .expected_identity = &id,
                               .sharing_scope = "multi"});
      ASSERT_TRUE(r.lease);
      EXPECT_EQ(r.lease.handle_id(), *h32);
      EXPECT_EQ(r.plan.resume_position, 32U);
    }

    // Private vs shared competition: on a tie (both match 32), private wins;
    // when private is a full exact hit with usable logits, private wins with
    // zero replay even if a longer shared entry also exists.
    const std::array<StateOwnerCheckpoint, 1> priv_owners_32 = {
        StateOwnerCheckpoint{.state_id = 0, .processed_position = 32}};
    const auto h_priv32 = pool.store_private(
        id, SequenceCacheUpdate{.cached_tokens = std::span(base).first(32),
                                .processed_tokens = 32,
                                .has_next_token_logits = true,
                                .retained_logits_slot = 2U,
                                .state_owners = priv_owners_32,
                                .storage_generation = 900});
    ASSERT_TRUE(h_priv32.has_value());
    const std::uint64_t h_priv32_id = h_priv32.value_or(0);
    {
      // Tie at 32 against h32 -> private wins!
      const auto r =
          pool.select_and_pin({.prompt_tokens = std::span(base).first(48),
                               .expected_identity = &id,
                               .private_handle_id = h_priv32_id,
                               .private_known_match = 32U,
                               .sharing_scope = "multi"});
      ASSERT_TRUE(r.lease);
      EXPECT_EQ(r.lease.handle_id(), h_priv32_id);
      EXPECT_FALSE(r.plan.shared_prefix_hit);
      EXPECT_EQ(r.plan.resume_position, 32U);
    }
    {
      // Exact private hit with usable logits -> 32/0-replay wins directly.
      const auto r =
          pool.select_and_pin({.prompt_tokens = std::span(base).first(32),
                               .expected_identity = &id,
                               .private_handle_id = h_priv32_id,
                               .private_known_match = 32U,
                               .sharing_scope = "multi"});
      ASSERT_TRUE(r.lease);
      EXPECT_EQ(r.lease.handle_id(), h_priv32_id);
      EXPECT_EQ(r.plan.resume_position, 32U);
      EXPECT_EQ(r.plan.replay_tokens, 0U);
      EXPECT_TRUE(r.plan.uses_retained_logits);
      EXPECT_EQ(r.plan.retained_logits_slot, std::optional<std::uint32_t>(2U));
    }
  }
}

TEST(
    SessionCacheHandoffTest,
    FailedRetentionAfterCommitClearsSupersededHandleAndAllPinnedPressurePreservesHistory) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto [model, tok] =
      make_session_test_model(*store, make_single_kv_state(), 256);

  // Pool of size 1 so pinning the single slot forces Turn 2's private retention
  // to fail at commit while Turn 2 still commits its conversation history.
  auto exec = std::make_shared<ScriptedTurnExecutor>();
  auto pool = std::make_shared<SequenceCachePool>(1);
  EngineConfig cfg;
  cfg.model = model;
  cfg.tokenizer = tok;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 256;
  cfg.cache_pool = pool;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg));
  ASSERT_TRUE(engine);

  auto sess = (*engine)->open_session({});
  ASSERT_TRUE(sess);

  // Turn 1 commits and stores a private cache entry in the single pool slot.
  exec->enqueue({.tokens = {'o', 'n', 'e'}});
  auto r1 = (*sess)->submit(make_msg(MessageRole::kUser, "turn-one"),
                            make_gen_opts(8));
  ASSERT_TRUE(r1);
  ASSERT_TRUE(r1->wait().turn_committed);
  const auto h1 = (*sess)->cache_handle_id();
  ASSERT_TRUE(h1.has_value());

  // Pin Turn 1's slot externally so every slot in the pool is pinned.
  auto external_pin = pool->pin(h1.value_or(0));
  ASSERT_TRUE(external_pin);

  // Explicit shared publication under all-pinned pressure MUST report capacity
  // failure without evicting the pinned entry.
  const std::array<std::uint32_t, 4> dummy_toks = {1, 2, 3, 4};
  const std::array<StateOwnerCheckpoint, 1> dummy_owners = {
      StateOwnerCheckpoint{.state_id = 0, .processed_position = 4}};
  auto pub_fail = pool->publish_shared_prefix(
      "team", (*engine)->execution_identity(),
      SequenceCacheUpdate{.cached_tokens = dummy_toks,
                          .processed_tokens = 4,
                          .has_next_token_logits = false,
                          .state_owners = dummy_owners,
                          .storage_generation = 99});
  ASSERT_FALSE(pub_fail.has_value());
  EXPECT_EQ(pub_fail.error().code, ErrorCode::kLimitExceeded);

  // Turn 2 commits its history cleanly even though private retention cannot
  // allocate a cache slot; the superseded Turn 1 private handle MUST be
  // cleared from the session instead of staying attached!
  exec->enqueue({.tokens = {'t', 'w', 'o'}});
  auto r2 = (*sess)->submit(make_msg(MessageRole::kUser, "turn-two"),
                            make_gen_opts(8));
  ASSERT_TRUE(r2);
  const auto& res2 = r2->wait();
  EXPECT_TRUE(res2.turn_committed);
  EXPECT_EQ(res2.assistant_text, "two");
  EXPECT_EQ((*sess)->message_count(), 4U);
  EXPECT_FALSE((*sess)->cache_handle_id().has_value())
      << "superseded private handle must be cleared when commit skips "
         "retention";

  // Turn 3 replays safely from committed token history rather than reusing the
  // stale externally-pinned Turn 1 handle.
  exec->enqueue({.tokens = {'t', 'h', 'r', 'e', 'e'}});
  auto r3 = (*sess)->submit(make_msg(MessageRole::kUser, "turn-three"),
                            make_gen_opts(8));
  ASSERT_TRUE(r3);
  const auto& res3 = r3->wait();
  EXPECT_TRUE(res3.turn_committed);
  EXPECT_TRUE(res3.resume_plan.full_recompute);
  EXPECT_EQ(res3.resume_plan.resume_position, 0U);
  EXPECT_EQ((*sess)->message_count(), 6U);

  external_pin = SequenceCachePool::Lease{};
}

}  // namespace
}  // namespace metallm::inference
