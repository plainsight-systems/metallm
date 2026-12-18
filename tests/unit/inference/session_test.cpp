#include "metallm/inference/session.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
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
  static constexpr auto kByteToCp = [] {
    std::array<std::uint32_t, 256> t{};
    std::array<bool, 256> direct{};
    for (std::uint32_t b = 0x21; b <= 0x7E; ++b) {
      direct[b] = true;
      t[b] = b;
    }
    for (std::uint32_t b = 0xA1; b <= 0xAC; ++b) {
      direct[b] = true;
      t[b] = b;
    }
    for (std::uint32_t b = 0xAE; b <= 0xFF; ++b) {
      direct[b] = true;
      t[b] = b;
    }
    std::uint32_t next = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
      if (!direct[b]) t[b] = next++;
    }
    return t;
  }();
  auto esc = [](std::uint32_t cp) -> std::string {
    if (cp == '"') return "\\\"";
    if (cp == '\\') return "\\\\";
    std::string out;
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  std::string tok_json = R"({
    "normalizer": {"type": "NFC"},
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "decoder": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "added_tokens": [
      {"id": 256, "content": "<|endoftext|>", "special": true},
      {"id": 257, "content": "<|im_start|>", "special": true},
      {"id": 258, "content": "<|im_end|>", "special": true},
      {"id": 259, "content": "<think>", "special": false},
      {"id": 260, "content": "</think>", "special": false},
      {"id": 261, "content": "      🤘  ", "special": false}
    ],
    "model": {"type": "BPE", "vocab": {)";
  for (std::uint32_t b = 0; b < 256; ++b) {
    if (b > 0) tok_json.push_back(',');
    tok_json.append("\"" + esc(kByteToCp[b]) + "\":" + std::to_string(b));
  }
  tok_json.append(R"(}, "merges": []}})");

  const std::string cfg_json = R"({
    "chat_template": "{% include 'metallm/qwen3' %}"
  })";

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

  std::vector<ResumePlan> observed_resume_plans() const {
    const std::scoped_lock lock(mutex_);
    return resume_plans_;
  }

  Result<void> run_turn(const TurnExecutionInput& input,
                        TurnExecutionSink& sink,
                        const std::stop_token& stop) const override {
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
      if (stop.stop_requested()) {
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
        cv_.wait(lock, stop, [&] { return gate_open_; });
        --paused_count_;
        if (stop.stop_requested()) {
          return {};
        }
      }
    }
    if (script.emit_eos && !stop.stop_requested()) {
      (void)sink.on_token(258, true);  // <|im_end|>
    }

    // Build updated private state matching every non-alias state owner in
    // model.state.
    SequenceCacheHandle updated;
    updated.cached_tokens = std::move(all_tokens);
    updated.processed_tokens = processed;
    updated.has_next_token_logits = false;
    for (const auto& st : input.model->state) {
      if (!st.alias_of_state.has_value()) {
        updated.state_owners.push_back(
            StateOwnerCheckpoint{.state_id = st.id,
                                 .processed_position = processed,
                                 .checkpoint_positions = {processed},
                                 .earliest_retained_position = 0});
      }
    }
    sink.on_state_update(std::move(updated));
    return {};
  }

 private:
  mutable std::mutex mutex_;
  mutable std::condition_variable_any cv_;
  mutable std::vector<TurnScript> scripts_;
  mutable std::vector<ResumePlan> resume_plans_;
  mutable int paused_count_ = 0;
  bool gate_open_ = false;
  mutable std::atomic<int> in_flight_{0};
  mutable std::atomic<int> max_concurrent_{0};
};

PromptMessage make_msg(MessageRole role, std::string content) {
  PromptMessage msg;
  msg.role = role;
  msg.content = std::move(content);
  return msg;
}

GenerationOptions make_gen_opts(std::uint32_t max_tokens) {
  GenerationOptions opts;
  opts.max_output_tokens = max_tokens;
  return opts;
}

struct OwnerSpec {
  std::uint32_t state_id = 0;
  std::uint64_t pos = 0;
  std::vector<std::uint64_t> checkpoints;
  std::uint64_t earliest = 0;
};

StateOwnerCheckpoint make_owner(OwnerSpec spec) {
  return StateOwnerCheckpoint{
      .state_id = spec.state_id,
      .processed_position = spec.pos,
      .checkpoint_positions = std::move(spec.checkpoints),
      .earliest_retained_position = spec.earliest};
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
  const auto& res = (*req)->wait();
  EXPECT_EQ(res.finish_reason, FinishReason::kError);
  if (!res.error) {
    FAIL() << "expected unsupported error";
    return;
  }
  EXPECT_EQ(res.error->code, ErrorCode::kUnsupported);
  EXPECT_FALSE(res.turn_committed);
  EXPECT_TRUE((*session)->messages().empty());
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

  auto first_chunk = (*r1)->next_output();
  if (!first_chunk) {
    FAIL() << "expected first streamed chunk";
    return;
  }
  EXPECT_EQ(*first_chunk, "p");

  (*r1)->cancel();
  const auto& res1 = (*r1)->wait();
  EXPECT_EQ(res1.finish_reason, FinishReason::kCancelled);
  EXPECT_FALSE(res1.turn_committed);
  EXPECT_TRUE((*session)->messages().empty());
  EXPECT_EQ((*engine)->active_workers(), 0U);

  // Retry cleanly after cancel: stops by text stop string, suppressing the stop
  // string and any trailing characters.
  exec->enqueue({.tokens = {'o', 'k', 'E', 'N', 'D', 'x'}, .emit_eos = false});
  GenerationOptions stop_opts;
  stop_opts.stop_strings = {"END"};
  auto r2 =
      (*session)->submit(make_msg(MessageRole::kUser, "retry"), stop_opts);
  ASSERT_TRUE(r2);
  std::string streamed;
  while (auto chunk = (*r2)->next_output()) {
    streamed.append(*chunk);
  }
  const auto& res2 = (*r2)->wait();
  EXPECT_EQ(res2.finish_reason, FinishReason::kStopString);
  EXPECT_EQ(res2.matched_stop_string, "END");
  EXPECT_EQ(res2.assistant_text, "ok");
  EXPECT_EQ(streamed, "ok");
  EXPECT_TRUE(res2.turn_committed);
  EXPECT_EQ((*session)->messages().size(), 2U);
  EXPECT_EQ((*session)->messages()[1].content, "ok");

  // Token limit commits cleanly.
  exec->enqueue({.tokens = {'1', '2', '3', '4'}, .emit_eos = false});
  auto r3 = (*session)->submit(make_msg(MessageRole::kUser, "limit"),
                               make_gen_opts(2));
  ASSERT_TRUE(r3);
  const auto& res3 = (*r3)->wait();
  EXPECT_EQ(res3.finish_reason, FinishReason::kTokenLimit);
  EXPECT_EQ(res3.assistant_text, "12");
  EXPECT_TRUE(res3.turn_committed);
  EXPECT_EQ((*session)->messages().size(), 4U);

  const auto prior_tokens = (*session)->committed_tokens();
  EXPECT_FALSE(prior_tokens.empty());
  exec->enqueue({.tokens = {'a', 'b'}, .pause_after_first = true});
  auto paused = (*session)->submit(make_msg(MessageRole::kUser, "interrupted"));
  ASSERT_TRUE(paused);
  exec->wait_until_paused();
  EXPECT_EQ((*session)->committed_tokens(), prior_tokens);
  (*paused)->cancel();
  EXPECT_FALSE((*paused)->wait().turn_committed);
  EXPECT_EQ((*session)->committed_tokens(), prior_tokens);

  // Execution error discards staged turn without mutating prior 4 messages.
  ScriptedTurnExecutor::TurnScript fail_script;
  fail_script.fail_with_error = true;
  exec->enqueue(std::move(fail_script));
  auto r4 = (*session)->submit(make_msg(MessageRole::kUser, "boom"));
  ASSERT_TRUE(r4);
  const auto& res4 = (*r4)->wait();
  EXPECT_EQ(res4.finish_reason, FinishReason::kError);
  EXPECT_FALSE(res4.turn_committed);
  EXPECT_EQ((*session)->committed_tokens(), prior_tokens);
  EXPECT_EQ((*session)->messages().size(), 4U);

  // Close refuses subsequent turns.
  (*session)->close();
  EXPECT_TRUE((*session)->is_closed());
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
  const std::set<std::string> replies{(*r1)->wait().assistant_text,
                                      (*r2)->wait().assistant_text};
  EXPECT_EQ(replies, (std::set<std::string>{"AB", "CD"}));
  EXPECT_EQ((*engine)->active_workers(), 0U);

  // Stateless generate() works through the same path without persisting state.
  exec->enqueue({.tokens = {'S', 'L'}});
  const std::vector<PromptMessage> one_shot = {
      make_msg(MessageRole::kUser, "stateless")};
  auto gen = (*engine)->generate(one_shot);
  ASSERT_TRUE(gen);
  const auto& gres = (*gen)->wait();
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
    qwen3.state = {
        StateSpec{.id = 0,
                  .component = models::ComponentKind::kTextDecoder,
                  .layer = 0,
                  .role = StateRole::kKeyValueCache,
                  .reset = StateResetPolicy::kZeroFill,
                  .reset_token_id = std::nullopt,
                  .geometry = models::FullHistoryKvState{8, 128, 128, true},
                  .alias_of_state = std::nullopt}};
    SequenceCacheHandle cache;
    cache.handle_id = 1;
    cache.cached_tokens = {10, 20, 30, 40,
                           50};  // 50 is unprocessed sampled ID!
    cache.processed_tokens = 4;
    cache.has_next_token_logits = false;
    cache.state_owners = {make_owner({0, 4, {}, 0})};

    // Unprocessed 5th token cannot be treated as cached state.
    const std::vector<std::uint32_t> p1 = {10, 20, 30, 40, 50, 60};
    const ResumePlan rp1 = select_resume_position(qwen3, p1, &cache);
    EXPECT_EQ(rp1.common_prefix_tokens, 4U);
    EXPECT_EQ(rp1.resume_position, 4U);
    EXPECT_EQ(rp1.replay_tokens, 2U);

    // Exact full hit without retained logits must replay at least the final
    // token!
    const std::vector<std::uint32_t> p2 = {10, 20, 30, 40};
    const ResumePlan rp2 = select_resume_position(qwen3, p2, &cache);
    EXPECT_EQ(rp2.common_prefix_tokens, 4U);
    EXPECT_EQ(rp2.resume_position, 3U);
    EXPECT_EQ(rp2.replay_tokens, 1U);

    // With retained logits, full hit resumes at 4 with 0 replay.
    cache.has_next_token_logits = true;
    const ResumePlan rp3 = select_resume_position(qwen3, p2, &cache);
    EXPECT_EQ(rp3.resume_position, 4U);
    EXPECT_EQ(rp3.replay_tokens, 0U);
  }

  // 2. Gemma 4 sliding-window + global KV: truncating back past the retained
  // ring buffer window is rejected unless a checkpoint exists at that position.
  {
    ResolvedModel gemma4;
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
                  .alias_of_state = std::nullopt}};

    SequenceCacheHandle cache;
    cache.handle_id = 2;
    cache.cached_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    cache.processed_tokens = 8;
    // Window of 4 at pos 8 retains [4, 8): earliest_retained_position = 4.
    cache.state_owners = {make_owner({0, 8, {}, 4}), make_owner({1, 8, {}, 0})};

    // Prompt diverges at token 6 (common prefix 6): sliding window at 6 needs
    // [2, 6), but earliest_retained_position is 4 -> cannot truncate!
    const std::vector<std::uint32_t> diverged = {1, 2, 3, 4, 5, 6, 99};
    const ResumePlan rp_no_cp =
        select_resume_position(gemma4, diverged, &cache);
    EXPECT_TRUE(rp_no_cp.full_recompute);
    EXPECT_EQ(rp_no_cp.resume_position, 0U);

    // If an explicit checkpoint was saved at 5, resumes cleanly at 5!
    cache.state_owners[0].checkpoint_positions = {5};
    const ResumePlan rp_cp = select_resume_position(gemma4, diverged, &cache);
    EXPECT_FALSE(rp_cp.full_recompute);
    EXPECT_EQ(rp_cp.resume_position, 5U);
    EXPECT_EQ(rp_cp.replay_tokens, 2U);
  }

  // 3. Qwen4 hybrid linear recurrent/conv/PLE + QSA KV: fixed-size states
  // NEVER truncate arbitrarily and resume only at mutually-agreed checkpoints.
  {
    ResolvedModel qwen4;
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

    SequenceCacheHandle cache;
    cache.handle_id = 3;
    cache.cached_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    cache.processed_tokens = 10;
    cache.state_owners = {make_owner({0, 10, {4, 10}, 0}),
                          make_owner({1, 10, {4, 7, 10}, 0}),
                          make_owner({2, 10, {}, 0})};

    // Common prefix is 8: owner 1 has checkpoint at 7, owner 0 only has 4 and
    // 10 -> mutually agreed resume position MUST be 4!
    const std::vector<std::uint32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 99};
    const ResumePlan rp = select_resume_position(qwen4, prompt, &cache);
    EXPECT_EQ(rp.common_prefix_tokens, 8U);
    EXPECT_EQ(rp.resume_position, 4U);
    EXPECT_EQ(rp.replay_tokens, 5U);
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
  const std::vector<PromptMessage> sys_only = {
      make_msg(MessageRole::kSystem, "shared-system")};
  PromptOptions no_gen_opts;
  no_gen_opts.add_generation_prompt = false;
  auto sys_enc = tok->encode_prompt(sys_only, no_gen_opts, scratch);
  ASSERT_TRUE(sys_enc);

  SequenceCacheHandle shared_h;
  shared_h.cached_tokens = sys_enc->token_ids;
  shared_h.processed_tokens = sys_enc->token_ids.size();
  shared_h.state_owners = {make_owner({0, sys_enc->token_ids.size(), {}, 0})};
  auto shared_pub = pool->publish_shared_prefix(
      "team-a", (*engine)->execution_identity(), std::move(shared_h));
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
  const auto& priv_res = (*r_priv)->wait();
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
  const auto& sh_res = (*r_sh)->wait();
  EXPECT_FALSE(sh_res.resume_plan.full_recompute);
  EXPECT_TRUE(sh_res.resume_plan.shared_prefix_hit);
  EXPECT_EQ(sh_res.resume_plan.resume_position, sys_enc->token_ids.size());
  EXPECT_NE((*sh_sess)->cache_handle_id(), (*shared_pub)->handle_id);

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
  const auto& ev_res = (*r_ev)->wait();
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

  SequenceCacheHandle cache;
  cache.handle_id = 10;
  cache.cached_tokens = {10, 20, 30, 40, 50, 60, 70};
  cache.processed_tokens = 7;
  cache.has_next_token_logits = true;
  cache.state_owners = {make_owner({0, 7, {}, 0})};

  // Shorter 6-token prompt matches cached prefix, but retained logits belong to
  // position 7, NOT position 6 -> must back up to 5 and replay 1 token.
  const std::vector<std::uint32_t> shorter = {10, 20, 30, 40, 50, 60};
  const ResumePlan rp_short = select_resume_position(qwen3, shorter, &cache);
  EXPECT_EQ(rp_short.common_prefix_tokens, 6U);
  EXPECT_EQ(rp_short.resume_position, 5U);
  EXPECT_EQ(rp_short.replay_tokens, 1U);
  EXPECT_FALSE(rp_short.full_recompute);

  // Exact 7-token match at processed_tokens retains zero-replay hit.
  const ResumePlan rp_exact =
      select_resume_position(qwen3, cache.cached_tokens, &cache);
  EXPECT_EQ(rp_exact.resume_position, 7U);
  EXPECT_EQ(rp_exact.replay_tokens, 0U);

  // Pool shared prefix matching enforces compatible execution identity.
  SequenceCachePool pool;
  const SequenceExecutionIdentity id_a{
      .artifact_id = qwen3.artifact.manifest.id,
      .selection = qwen3.selection,
      .family = qwen3.family,
      .tokenizer_derived_id = "tok-v1",
      .implementation_id = "metal.qwen3",
      .implementation_version = 1,
      .device_registry_id = 42};
  auto pub_bound = pool.publish_shared_prefix("project", id_a, cache);
  ASSERT_TRUE(pub_bound);
  // Unbound entry (empty execution identity) must never satisfy shared lookups.
  SequenceCacheHandle unbound = cache;
  unbound.execution_identity = {};
  auto pub_unbound = pool.publish_shared_prefix("unbound-scope", unbound);
  ASSERT_TRUE(pub_unbound);
  EXPECT_EQ(pool.find_shared_prefix(qwen3, "unbound-scope", shorter), nullptr);

  // Exact compatible model & identity hits.
  EXPECT_NE(pool.find_shared_prefix(qwen3, "project", shorter), nullptr);
  EXPECT_NE(pool.find_shared_prefix(qwen3, "project", shorter, id_a), nullptr);

  // Different artifact ID with identical state topology misses.
  ResolvedModel other_artifact = qwen3;
  other_artifact.artifact.manifest.id.hex = std::string(64, 'b');
  EXPECT_EQ(pool.find_shared_prefix(other_artifact, "project", shorter),
            nullptr);

  // Different tokenizer derived ID, implementation or device misses.
  SequenceExecutionIdentity diff_tok = id_a;
  diff_tok.tokenizer_derived_id = "tok-v2";
  EXPECT_EQ(pool.find_shared_prefix(qwen3, "project", shorter, diff_tok),
            nullptr);

  SequenceExecutionIdentity diff_impl = id_a;
  diff_impl.implementation_version = 2;
  EXPECT_EQ(pool.find_shared_prefix(qwen3, "project", shorter, diff_impl),
            nullptr);

  SequenceExecutionIdentity diff_dev = id_a;
  diff_dev.device_registry_id = 99;
  EXPECT_EQ(pool.find_shared_prefix(qwen3, "project", shorter, diff_dev),
            nullptr);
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
    while (auto chunk = (*req)->next_output()) {
      EXPECT_LE(chunk->size(), 8U);
      complete_emoji |= chunk->contains("🤘");
      output += *chunk;
    }
    EXPECT_TRUE((*req)->wait().turn_committed);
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
    for (int i = 0; i < 50 && (*req)->queued_output_bytes() < 8U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_FALSE((*req)->done());
    EXPECT_LE((*req)->queued_output_bytes(), 8U);

    std::string drained;
    while (auto chunk = (*req)->next_output()) {
      drained.append(*chunk);
    }
    const auto& res = (*req)->wait();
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
    for (int i = 0; i < 50 && (*req)->queued_output_bytes() < 8U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_FALSE((*req)->done());
    (*req)->cancel();
    EXPECT_FALSE((*req)->next_output().has_value());
    const auto& res = (*req)->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kCancelled);
    EXPECT_FALSE(res.turn_committed);
    EXPECT_TRUE((*sess)->messages().empty());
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
    for (int i = 0; i < 50 && (*req)->queued_output_bytes() < 8U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    (*sess)->close();
    const auto& res = (*req)->wait();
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
    const auto& res = (*req)->wait();
    EXPECT_EQ(res.finish_reason, FinishReason::kEosToken);
    EXPECT_TRUE(res.turn_committed);
    EXPECT_EQ(res.assistant_text, std::string(64, 'd'));
  }
}

}  // namespace
}  // namespace metallm::inference
