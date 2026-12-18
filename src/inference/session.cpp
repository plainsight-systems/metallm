#include "metallm/inference/session.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "tokenizer/prompt_append.hpp"

namespace metallm::inference {

namespace {

constexpr Stage kStage = Stage::kInference;

class UnavailableTurnExecutor final : public TurnExecutor {
 public:
  Result<void> run_turn(const TurnExecutionInput& /*input*/,
                        TurnExecutionSink& /*sink*/,
                        const std::stop_token& /*stop*/) const override {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "no production execution implementation is available; Metal inference "
        "kernels do not exist yet");
  }
};

}  // namespace

std::shared_ptr<const TurnExecutor> unavailable_turn_executor() {
  static const auto kInstance = std::make_shared<UnavailableTurnExecutor>();
  return kInstance;
}

// --- Engine, Session, Request shared states --------------------------------

struct InferenceEngine::State {
  models::ResolvedModel model;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  SequenceExecutionIdentity execution_identity;
  std::uint32_t worker_limit = 1;
  std::uint64_t max_context_tokens = 0;
  tokenizer::EncodingScratchPool scratch_pool;
  std::shared_ptr<SequenceCachePool> cache_pool;
  std::shared_ptr<const TurnExecutor> executor;

  // Worker admission: idle sessions hold zero slots; slots are held only while
  // a turn executes.
  mutable std::mutex worker_mutex;
  std::condition_variable_any worker_cv;
  std::uint32_t active_workers = 0;  // Guarded by worker_mutex.

  struct Init {
    std::uint64_t effective_context = 0;
    std::size_t scratch_slots = 1;
    std::size_t max_scratch_bytes =
        tokenizer::EncodingScratch::kDefaultMaxScratchBytes;
  };

  State(EngineConfig cfg, Init init)
      : model(std::move(cfg.model)),
        tokenizer(std::move(cfg.tokenizer)),
        prepared_model(std::move(cfg.prepared_model)),
        execution_identity(make_execution_identity(model, tokenizer.get(),
                                                   prepared_model.get())),
        worker_limit(cfg.worker_limit),
        max_context_tokens(init.effective_context),
        scratch_pool(tokenizer::EncodingScratchPool::Config{
            .max_concurrent = init.scratch_slots,
            .max_input_bytes =
                tokenizer::EncodingScratch::kDefaultMaxInputBytes,
            .max_scratch_bytes = init.max_scratch_bytes}),
        cache_pool(cfg.cache_pool ? std::move(cfg.cache_pool)
                                  : std::make_shared<SequenceCachePool>()),
        executor(cfg.executor ? std::move(cfg.executor)
                              : unavailable_turn_executor()) {}
};

class WorkerSlotGuard {
 public:
  WorkerSlotGuard() = default;
  explicit WorkerSlotGuard(std::shared_ptr<InferenceEngine::State> engine)
      : engine_(std::move(engine)) {}
  WorkerSlotGuard(WorkerSlotGuard&&) noexcept = default;
  WorkerSlotGuard& operator=(WorkerSlotGuard&& other) noexcept {
    if (this != &other) {
      release();
      engine_ = std::move(other.engine_);
    }
    return *this;
  }
  WorkerSlotGuard(const WorkerSlotGuard&) = delete;
  WorkerSlotGuard& operator=(const WorkerSlotGuard&) = delete;
  ~WorkerSlotGuard() { release(); }

  void release() noexcept {
    if (engine_) {
      {
        const std::scoped_lock lock(engine_->worker_mutex);
        if (engine_->active_workers > 0) {
          --engine_->active_workers;
        }
      }
      engine_->worker_cv.notify_one();
      engine_.reset();
    }
  }

 private:
  std::shared_ptr<InferenceEngine::State> engine_;
};

namespace {

// Return a complete UTF-8 prefix, or zero when the first scalar cannot fit.
std::size_t utf8_chunk_len(std::string_view s, std::size_t limit) noexcept {
  if (s.size() <= limit) return s.size();
  std::size_t cut = limit;
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0U) == 0x80U) {
    --cut;
  }
  return cut;
}

}  // namespace

struct GenerationRequest::State {
  explicit State(std::size_t queue_cap = 64U << 10U)
      : max_queue_bytes(queue_cap) {}

  std::stop_source stop_source;
  std::size_t max_queue_bytes = 64U << 10U;
  mutable std::mutex mutex;
  std::condition_variable data_cv;
  std::condition_variable_any space_cv;
  std::deque<std::string> output_queue;  // Guarded by mutex.
  std::size_t queued_bytes = 0;          // Guarded by mutex.
  bool stream_discarded = false;         // Guarded by mutex.
  bool finished = false;                 // Guarded by mutex.
  GenerationResult result;               // Finalized once when finished=true.
  std::jthread worker_thread;

  // Enqueues `chunk` respecting `max_queue_bytes` with backpressure. Returns
  // a cancellation or size error if delivery cannot complete.
  Result<void> push_output(std::string_view chunk,
                           const std::stop_token& stop) {
    std::size_t offset = 0;
    while (offset < chunk.size()) {
      const std::string_view rem = chunk.substr(offset);
      const std::size_t piece_len = utf8_chunk_len(rem, max_queue_bytes);
      if (piece_len == 0) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "output queue cannot fit one UTF-8 character");
      }
      const std::string_view piece = rem.substr(0, piece_len);
      {
        std::unique_lock lock(mutex);
        const bool ready = space_cv.wait(lock, stop, [&] {
          return finished || stream_discarded ||
                 piece.size() <= max_queue_bytes - queued_bytes;
        });
        if (!ready || stop.stop_requested()) {
          return internal::fail(kStage, ErrorCode::kCancelled,
                                "stream cancelled");
        }
        if (finished || stream_discarded) {
          return {};
        }
        output_queue.emplace_back(piece);
        queued_bytes += piece.size();
      }
      data_cv.notify_all();
      offset += piece_len;
    }
    return {};
  }

  void discard_pending_output() {
    {
      const std::scoped_lock lock(mutex);
      stream_discarded = true;
      output_queue.clear();
      queued_bytes = 0;
    }
    space_cv.notify_all();
    data_cv.notify_all();
  }

  void complete(GenerationResult final_result) {
    {
      const std::scoped_lock lock(mutex);
      if (finished) {
        return;
      }
      result = std::move(final_result);
      finished = true;
    }
    space_cv.notify_all();
    data_cv.notify_all();
  }
};

struct Session::State {
  std::shared_ptr<InferenceEngine::State> engine;
  SessionOptions options;
  mutable std::mutex mutex;
  bool closed = false;                                       // Guarded.
  std::vector<tokenizer::PromptMessage> committed_messages;  // Guarded.
  // The active turn exclusively owns the staged prompt. Readers see the
  // last commit by combining its stable prefix and the displaced tail.
  tokenizer::EncodedPrompt prompt;
  std::optional<tokenizer::detail::PromptAppend> undo;
  std::shared_ptr<const SequenceCacheHandle> cache_handle;  // Guarded.
  std::shared_ptr<GenerationRequest> active_request;        // Guarded.

  State(std::shared_ptr<InferenceEngine::State> eng, SessionOptions opts)
      : engine(std::move(eng)),
        options(std::move(opts)),
        committed_messages(options.initial_messages) {}
};

// --- GenerationRequest -----------------------------------------------------

GenerationRequest::GenerationRequest(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

GenerationRequest::~GenerationRequest() {
  if (state_) {
    cancel();
    if (state_->worker_thread.joinable()) {
      if (state_->worker_thread.get_id() != std::this_thread::get_id()) {
        state_->worker_thread.join();
      } else {
        state_->worker_thread.detach();
      }
    }
  }
}

std::optional<std::string> GenerationRequest::next_output() {
  std::string chunk;
  {
    std::unique_lock lock(state_->mutex);
    state_->data_cv.wait(lock, [&] {
      return !state_->output_queue.empty() || state_->finished ||
             state_->stream_discarded;
    });
    if (state_->output_queue.empty()) {
      return std::nullopt;
    }
    chunk = std::move(state_->output_queue.front());
    state_->output_queue.pop_front();
    state_->queued_bytes -= chunk.size();
  }
  state_->space_cv.notify_all();
  return chunk;
}

void GenerationRequest::cancel() {
  state_->stop_source.request_stop();
  state_->discard_pending_output();
}

const GenerationResult& GenerationRequest::wait() {
  std::unique_lock lock(state_->mutex);
  if (!state_->finished) {
    // Callers waiting for the terminal result without draining `next_output()`
    // must not deadlock a producer blocked on `max_output_queue_bytes`.
    state_->stream_discarded = true;
    state_->output_queue.clear();
    state_->queued_bytes = 0;
    lock.unlock();
    state_->space_cv.notify_all();
    state_->data_cv.notify_all();
    lock.lock();
  }
  state_->data_cv.wait(lock, [&] { return state_->finished; });
  return state_->result;
}

std::size_t GenerationRequest::queued_output_bytes() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->queued_bytes;
}

bool GenerationRequest::done() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->finished;
}

// --- Turn Execution Orchestrator -------------------------------------------

namespace {

struct TurnLaunchContext {
  std::shared_ptr<InferenceEngine::State> engine;
  std::shared_ptr<Session::State> session;  // Null for stateless generate().
  std::shared_ptr<GenerationRequest::State> request;
  tokenizer::PromptMessage staged_user_message;  // Valid when session != null.
  tokenizer::EncodedPrompt stateless_prompt;
  ResumePlan resume_plan;
  std::shared_ptr<const SequenceCacheHandle> base_cache;
  SequenceCachePool::Pin base_pin;
  GenerationOptions gen_options;
  std::vector<std::uint32_t> stop_token_ids;

  std::span<const std::uint32_t> prompt_tokens() const {
    return session ? session->prompt.token_ids : stateless_prompt.token_ids;
  }
};

class LiveTurnSink final : public TurnExecutionSink {
 public:
  LiveTurnSink(TurnLaunchContext& ctx,
               std::unique_ptr<tokenizer::DecodeStream> decoder,
               const std::stop_token& stop)
      : ctx_(ctx),
        decoder_(std::move(decoder)),
        stop_(stop),
        stop_set_(ctx.stop_token_ids.begin(), ctx.stop_token_ids.end()) {}

  void on_prefill_complete(std::uint64_t processed_tokens) override {
    prefill_processed_ = processed_tokens;
    processed_tokens_ = processed_tokens;
  }

  bool on_token(std::uint32_t token_id, bool processed_into_state) override {
    if (stopped_) {
      return false;
    }
    if (stop_.stop_requested()) {
      finish_reason_ = FinishReason::kCancelled;
      stopped_ = true;
      return false;
    }
    if (generated_tokens_.size() >= ctx_.gen_options.max_output_tokens) {
      finish_reason_ = FinishReason::kTokenLimit;
      stopped_ = true;
      return false;
    }

    if (stop_set_.contains(token_id)) {
      generated_tokens_.push_back(token_id);
      if (processed_into_state) {
        ++processed_tokens_;
      }
      finish_reason_ = FinishReason::kEosToken;
      stopped_ = true;
      return false;
    }

    auto step = decoder_->advance(token_id);
    if (!step) {
      error_ = step.error();
      finish_reason_ = FinishReason::kError;
      stopped_ = true;
      return false;
    }
    (void)decoder_->drain_output();
    generated_tokens_.push_back(token_id);
    if (processed_into_state) {
      ++processed_tokens_;
    }

    if (!step->emitted_text.empty()) {
      if (!deliver(step->emitted_text)) {
        stopped_ = true;
        return false;
      }
    }
    if (step->stopped_by_text) {
      matched_stop_string_ = step->matched_stop_string;
      finish_reason_ = FinishReason::kStopString;
      stopped_ = true;
      return false;
    }
    if (generated_tokens_.size() >= ctx_.gen_options.max_output_tokens) {
      finish_reason_ = FinishReason::kTokenLimit;
      stopped_ = true;
      return false;
    }
    return true;
  }

  void on_state_update(SequenceCacheHandle updated_state) override {
    updated_state_ = std::move(updated_state);
  }

  // Completes stream finalization and returns final outcome.
  GenerationResult finalize(const Result<void>& exec_status) {
    GenerationResult res;
    res.prompt_tokens = ctx_.prompt_tokens().size();
    res.resume_plan = ctx_.resume_plan;
    res.generated_token_ids = generated_tokens_;
    res.matched_stop_string = matched_stop_string_;

    if (stop_.stop_requested() && finish_reason_ != FinishReason::kEosToken &&
        finish_reason_ != FinishReason::kStopString &&
        finish_reason_ != FinishReason::kTokenLimit) {
      finish_reason_ = FinishReason::kCancelled;
    } else if (!exec_status && !error_.has_value() &&
               finish_reason_ != FinishReason::kEosToken &&
               finish_reason_ != FinishReason::kStopString &&
               finish_reason_ != FinishReason::kTokenLimit) {
      error_ = exec_status.error();
      finish_reason_ = (exec_status.error().code == ErrorCode::kCancelled)
                           ? FinishReason::kCancelled
                           : FinishReason::kError;
    } else if (!stopped_) {
      // Executor returned normally after exhausting its tokens or limit.
      if (generated_tokens_.size() >= ctx_.gen_options.max_output_tokens) {
        finish_reason_ = FinishReason::kTokenLimit;
      } else {
        finish_reason_ = FinishReason::kEosToken;
      }
    }

    tokenizer::TerminationReason term = tokenizer::TerminationReason::kError;
    switch (finish_reason_) {
      case FinishReason::kEosToken:
        term = tokenizer::TerminationReason::kEosToken;
        break;
      case FinishReason::kStopString:
        term = tokenizer::TerminationReason::kStopString;
        break;
      case FinishReason::kTokenLimit:
        term = tokenizer::TerminationReason::kTokenLimit;
        break;
      case FinishReason::kCancelled:
        term = tokenizer::TerminationReason::kCancelled;
        break;
      case FinishReason::kError:
        term = tokenizer::TerminationReason::kError;
        break;
    }

    auto tail = decoder_->finalize(term);
    if (!tail && finish_reason_ != FinishReason::kCancelled &&
        finish_reason_ != FinishReason::kError) {
      error_ = tail.error();
      finish_reason_ = FinishReason::kError;
    } else if (tail && !tail->empty()) {
      deliver(*tail);
    }

    res.finish_reason = finish_reason_;
    if (finish_reason_ == FinishReason::kCancelled) {
      ctx_.request->discard_pending_output();
      res.error =
          error_.value_or(Error{.stage = kStage,
                                .code = ErrorCode::kCancelled,
                                .retryability = Retryability::kTransient,
                                .artifact = {},
                                .file = {},
                                .detail = "generation turn cancelled"});
      res.assistant_text.clear();
    } else if (finish_reason_ == FinishReason::kError) {
      ctx_.request->discard_pending_output();
      res.error =
          error_.value_or(Error{.stage = kStage,
                                .code = ErrorCode::kInconsistent,
                                .retryability = Retryability::kPermanent,
                                .artifact = {},
                                .file = {},
                                .detail = "generation failed"});
      res.assistant_text.clear();
    } else {
      res.assistant_text = assistant_text_;
    }
    return res;
  }

  std::optional<SequenceCacheHandle> take_updated_state() {
    return std::move(updated_state_);
  }

 private:
  bool deliver(std::string_view text) {
    if (auto ok = ctx_.request->push_output(text, stop_); !ok) {
      error_ = std::move(ok.error());
      finish_reason_ = error_->code == ErrorCode::kCancelled
                           ? FinishReason::kCancelled
                           : FinishReason::kError;
      return false;
    }
    assistant_text_.append(text);
    return true;
  }

  TurnLaunchContext& ctx_;
  std::unique_ptr<tokenizer::DecodeStream> decoder_;
  std::stop_token stop_;
  std::set<std::uint32_t> stop_set_;
  std::uint64_t prefill_processed_ = 0;
  std::uint64_t processed_tokens_ = 0;
  std::vector<std::uint32_t> generated_tokens_;
  std::string assistant_text_;
  std::optional<std::string> matched_stop_string_;
  std::optional<Error> error_;
  std::optional<SequenceCacheHandle> updated_state_;
  FinishReason finish_reason_ = FinishReason::kError;
  bool stopped_ = false;
};

void run_turn_worker(std::unique_ptr<TurnLaunchContext> ctx_ptr) {
  auto& ctx = *ctx_ptr;
  const std::stop_token stop = ctx.request->stop_source.get_token();

  auto release_session_slot = [&](bool commit, const GenerationResult& result,
                                  std::optional<SequenceCacheHandle> updated) {
    if (!ctx.session) {
      return false;
    }
    std::shared_ptr<const SequenceCacheHandle> new_private;
    if (commit && updated.has_value()) {
      updated->execution_identity = ctx.engine->execution_identity;
      new_private = ctx.engine->cache_pool->store_private(std::move(*updated));
    }
    const std::scoped_lock lock(ctx.session->mutex);
    const bool did_commit = commit && !ctx.session->closed;
    if (did_commit) {
      ctx.session->committed_messages.push_back(ctx.staged_user_message);
      tokenizer::PromptMessage asst_msg;
      asst_msg.role = tokenizer::MessageRole::kAssistant;
      asst_msg.content = result.assistant_text;
      ctx.session->committed_messages.push_back(std::move(asst_msg));
      // Record committed prompt tokens + generated tokens for segment/prefix
      // tracking on the next turn.
      auto& ids = ctx.session->prompt.token_ids;
      ids.insert(ids.end(), result.generated_token_ids.begin(),
                 result.generated_token_ids.end());
      if (new_private) {
        ctx.session->cache_handle = std::move(new_private);
      }
    } else {
      std::move(*ctx.session->undo).apply(ctx.session->prompt);
    }
    ctx.session->undo.reset();
    ctx.session->active_request.reset();
    return did_commit;
  };

  // Acquire one worker slot from the engine (bounded by worker_limit).
  WorkerSlotGuard slot_guard;
  {
    std::unique_lock lock(ctx.engine->worker_mutex);
    const bool acquired = ctx.engine->worker_cv.wait(lock, stop, [&] {
      return ctx.engine->active_workers < ctx.engine->worker_limit;
    });
    if (!acquired) {
      GenerationResult res;
      res.finish_reason = FinishReason::kCancelled;
      res.prompt_tokens = ctx.prompt_tokens().size();
      res.resume_plan = ctx.resume_plan;
      res.error = Error{.stage = kStage,
                        .code = ErrorCode::kCancelled,
                        .retryability = Retryability::kTransient,
                        .artifact = {},
                        .file = {},
                        .detail = "turn cancelled while waiting for a worker"};
      release_session_slot(false, res, std::nullopt);
      ctx.request->complete(std::move(res));
      return;
    }
    ++ctx.engine->active_workers;
    slot_guard = WorkerSlotGuard(ctx.engine);
  }

  tokenizer::DecodeStreamOptions dec_opts;
  dec_opts.skip_special_tokens = ctx.gen_options.skip_special_tokens;
  dec_opts.stop_strings = ctx.gen_options.stop_strings;
  // Drain every step. Backpressure applies to unread UTF-8 chunks, not
  // to the width of a single token or a released stop-string prefix.
  dec_opts.max_buffered_output_bytes = 0;
  auto decoder =
      ctx.engine->tokenizer->create_decode_stream(std::move(dec_opts));

  LiveTurnSink sink(ctx, std::move(decoder), stop);
  TurnExecutionInput exec_input{
      .model = &ctx.engine->model,
      .tokenizer = ctx.engine->tokenizer,
      .prepared_model = ctx.engine->prepared_model,
      .prompt_tokens = ctx.prompt_tokens(),
      .resume_plan = ctx.resume_plan,
      .base_cache = ctx.base_cache,
      .max_output_tokens = ctx.gen_options.max_output_tokens,
      .stop_token_ids = ctx.stop_token_ids};

  const Result<void> exec_status =
      ctx.engine->executor->run_turn(exec_input, sink, stop);

  GenerationResult final_result = sink.finalize(exec_status);
  const bool should_commit =
      final_result.finish_reason == FinishReason::kEosToken ||
      final_result.finish_reason == FinishReason::kStopString ||
      final_result.finish_reason == FinishReason::kTokenLimit;
  final_result.turn_committed = release_session_slot(
      should_commit, final_result, sink.take_updated_state());

  // Release cache pin and worker slot before publishing completion so callers
  // observing wait() immediately see the freed worker slot.
  ctx.base_pin = SequenceCachePool::Pin{};
  slot_guard.release();
  ctx.request->complete(std::move(final_result));
}

std::vector<std::uint32_t> collect_stop_tokens(
    const tokenizer::PreparedTokenizer& tok, const GenerationOptions& opts) {
  std::set<std::uint32_t> unique;
  for (const std::uint32_t id : tok.eos_tokens()) {
    unique.insert(id);
  }
  for (const std::uint32_t id : opts.extra_stop_token_ids) {
    unique.insert(id);
  }
  return {unique.begin(), unique.end()};
}

Result<void> check_context_admission(std::size_t prompt_tokens,
                                     std::uint32_t max_output_tokens,
                                     std::uint64_t max_context_tokens) {
  const auto total =
      internal::checked_add(static_cast<std::uint64_t>(prompt_tokens),
                            static_cast<std::uint64_t>(max_output_tokens));
  if (!total || *total > max_context_tokens) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "prompt tokens (" + std::to_string(prompt_tokens) +
                              ") plus max_output_tokens (" +
                              std::to_string(max_output_tokens) +
                              ") exceeds context limit (" +
                              std::to_string(max_context_tokens) + ")");
  }
  return {};
}

}  // namespace

// --- Session ---------------------------------------------------------------

Session::Session(std::shared_ptr<State> state) : state_(std::move(state)) {}

Session::~Session() { close(); }

Result<std::shared_ptr<GenerationRequest>> Session::submit(
    tokenizer::PromptMessage user_message, GenerationOptions options) {
  std::shared_ptr<const SequenceCacheHandle> private_cache;
  tokenizer::PromptOptions prompt_options;
  std::optional<std::string> shared_scope;
  std::size_t max_queue_bytes = 64U << 10U;

  std::shared_ptr<GenerationRequest::State> req_state;
  std::shared_ptr<GenerationRequest> request;

  {
    const std::scoped_lock lock(state_->mutex);
    if (state_->closed) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "cannot submit turn to a closed session");
    }
    if (state_->active_request != nullptr) {
      return internal::fail(kStage, ErrorCode::kBusy,
                            "session already has an outstanding turn", {},
                            Retryability::kTransient);
    }
    max_queue_bytes = state_->options.max_output_queue_bytes;
    req_state = std::make_shared<GenerationRequest::State>(max_queue_bytes);
    request = std::make_shared<GenerationRequest>(req_state);
    state_->active_request = request;
    // The active request excludes other writers while the suffix is encoded.
    private_cache = state_->cache_handle;
    prompt_options = state_->options.prompt_options;
    shared_scope = state_->options.shared_prefix_scope;
  }

  auto clear_active_on_error = [&] {
    const std::scoped_lock lock(state_->mutex);
    if (state_->active_request == request) {
      state_->active_request.reset();
    }
  };

  auto scratch_lease = state_->engine->scratch_pool.acquire();
  if (!scratch_lease) {
    clear_active_on_error();
    return std::unexpected(scratch_lease.error());
  }

  auto edit = tokenizer::detail::PromptAppend::prepare(
      *state_->engine->tokenizer, state_->prompt, state_->committed_messages,
      std::span(&user_message, 1), prompt_options, **scratch_lease);
  if (!edit) {
    clear_active_on_error();
    return std::unexpected(edit.error());
  }
  if (auto ok = check_context_admission(
          edit->keep_tokens + edit->tail.token_ids.size(),
          options.max_output_tokens, state_->engine->max_context_tokens);
      !ok) {
    clear_active_on_error();
    return std::unexpected(ok.error());
  }
  {
    const std::scoped_lock lock(state_->mutex);
    state_->undo = std::move(*edit).exchange(state_->prompt);
  }
  const auto& prompt_ids = state_->prompt.token_ids;

  // Select best resume candidate from live private handle or authorized shared
  // prefix scope (strictly isolated when shared_scope is absent).
  std::shared_ptr<const SequenceCacheHandle> chosen_cache;
  SequenceCachePool::Pin chosen_pin;
  ResumePlan resume_plan;
  resume_plan.replay_tokens = prompt_ids.size();
  resume_plan.full_recompute = true;

  if (private_cache &&
      state_->engine->cache_pool->is_live(private_cache->handle_id)) {
    auto pin = state_->engine->cache_pool->pin(private_cache->handle_id);
    const ResumePlan priv_plan = select_resume_position(
        state_->engine->model, prompt_ids, private_cache.get());
    if (priv_plan.resume_position > 0) {
      resume_plan = priv_plan;
      chosen_cache = private_cache;
      chosen_pin = std::move(pin);
    }
  }
  if (shared_scope && !shared_scope->empty()) {
    auto shared = state_->engine->cache_pool->find_shared_prefix(
        state_->engine->model, *shared_scope, prompt_ids,
        state_->engine->execution_identity);
    if (shared) {
      auto pin = state_->engine->cache_pool->pin(shared->handle_id);
      const ResumePlan sh_plan = select_resume_position(
          state_->engine->model, prompt_ids, shared.get());
      if (sh_plan.resume_position > resume_plan.resume_position) {
        resume_plan = sh_plan;
        chosen_cache = std::move(shared);
        chosen_pin = std::move(pin);
      }
    }
  }

  std::vector<std::uint32_t> stop_ids =
      collect_stop_tokens(*state_->engine->tokenizer, options);
  auto ctx = std::make_unique<TurnLaunchContext>(
      TurnLaunchContext{.engine = state_->engine,
                        .session = state_,
                        .request = req_state,
                        .staged_user_message = std::move(user_message),
                        .stateless_prompt = {},
                        .resume_plan = resume_plan,
                        .base_cache = std::move(chosen_cache),
                        .base_pin = std::move(chosen_pin),
                        .gen_options = std::move(options),
                        .stop_token_ids = std::move(stop_ids)});

  req_state->worker_thread = std::jthread(
      [c = std::move(ctx)]() mutable { run_turn_worker(std::move(c)); });
  return request;
}

void Session::close() {
  if (!state_) {
    return;
  }
  std::shared_ptr<GenerationRequest> active;
  {
    const std::scoped_lock lock(state_->mutex);
    state_->closed = true;
    active = state_->active_request;
    state_->cache_handle.reset();
  }
  if (active) {
    active->cancel();
  }
}

std::vector<tokenizer::PromptMessage> Session::messages() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->committed_messages;
}

std::vector<std::uint32_t> Session::committed_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->undo) return state_->prompt.token_ids;
  const auto prefix =
      std::span(state_->prompt.token_ids).first(state_->undo->keep_tokens);
  const auto& tail = state_->undo->tail.token_ids;
  std::vector<std::uint32_t> ids;
  ids.reserve(prefix.size() + tail.size());
  ids.insert(ids.end(), prefix.begin(), prefix.end());
  ids.insert(ids.end(), tail.begin(), tail.end());
  return ids;
}

std::optional<std::uint64_t> Session::cache_handle_id() const {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->cache_handle) {
    return std::nullopt;
  }
  return state_->cache_handle->handle_id;
}

bool Session::has_active_turn() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->active_request != nullptr;
}

bool Session::is_closed() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->closed;
}

// --- InferenceEngine -------------------------------------------------------

InferenceEngine::InferenceEngine(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

InferenceEngine::~InferenceEngine() = default;

Result<std::shared_ptr<InferenceEngine>> InferenceEngine::create(
    EngineConfig config) {
  if (!config.tokenizer) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "InferenceEngine requires a non-null tokenizer");
  }
  if (config.worker_limit == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "worker_limit must be at least 1");
  }
  const std::uint64_t eff_context = config.max_context_tokens == 0
                                        ? config.model.max_context
                                        : config.max_context_tokens;
  if (eff_context == 0 || eff_context > config.model.max_context) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "max_context_tokens must be in 1..model.max_context");
  }
  const std::size_t scratch_slots = config.scratch_pool_size == 0
                                        ? config.worker_limit
                                        : config.scratch_pool_size;
  if (scratch_slots > config.worker_limit ||
      (config.prepared_model &&
       config.worker_limit > config.prepared_model->plan().max_sequences())) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "encode slots must fit the worker limit and workers "
                          "must fit the prepared plan");
  }
  const std::size_t scratch_budget =
      config.tokenizer->resources().scratch_bytes_per_encode > 0
          ? static_cast<std::size_t>(
                config.tokenizer->resources().scratch_bytes_per_encode)
          : tokenizer::EncodingScratch::kDefaultMaxScratchBytes;
  auto st = std::make_shared<State>(
      std::move(config), State::Init{.effective_context = eff_context,
                                     .scratch_slots = scratch_slots,
                                     .max_scratch_bytes = scratch_budget});
  return std::make_shared<InferenceEngine>(std::move(st));
}

Result<std::shared_ptr<Session>> InferenceEngine::open_session(
    SessionOptions options) {
  if (options.max_output_queue_bytes == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "output queue must have nonzero capacity");
  }
  auto st = std::make_shared<Session::State>(state_, std::move(options));
  return std::make_shared<Session>(std::move(st));
}

Result<std::shared_ptr<GenerationRequest>> InferenceEngine::generate(
    std::span<const tokenizer::PromptMessage> messages,
    const tokenizer::PromptOptions& prompt_options,
    GenerationOptions gen_options,
    std::optional<std::string> shared_prefix_scope) {
  auto scratch_lease = state_->scratch_pool.acquire();
  if (!scratch_lease) {
    return std::unexpected(scratch_lease.error());
  }
  auto encoded = state_->tokenizer->encode_prompt(messages, prompt_options,
                                                  **scratch_lease);
  if (!encoded) {
    return std::unexpected(encoded.error());
  }
  if (auto ok = check_context_admission(encoded->token_ids.size(),
                                        gen_options.max_output_tokens,
                                        state_->max_context_tokens);
      !ok) {
    return std::unexpected(ok.error());
  }

  std::shared_ptr<const SequenceCacheHandle> chosen_cache;
  SequenceCachePool::Pin chosen_pin;
  ResumePlan resume_plan;
  resume_plan.replay_tokens = encoded->token_ids.size();
  resume_plan.full_recompute = true;

  if (shared_prefix_scope && !shared_prefix_scope->empty()) {
    auto shared = state_->cache_pool->find_shared_prefix(
        state_->model, *shared_prefix_scope, encoded->token_ids,
        state_->execution_identity);
    if (shared) {
      auto pin = state_->cache_pool->pin(shared->handle_id);
      const ResumePlan sh_plan = select_resume_position(
          state_->model, encoded->token_ids, shared.get());
      if (sh_plan.resume_position > 0) {
        resume_plan = sh_plan;
        chosen_cache = std::move(shared);
        chosen_pin = std::move(pin);
      }
    }
  }

  auto req_state = std::make_shared<GenerationRequest::State>(64U << 10U);
  auto request = std::make_shared<GenerationRequest>(req_state);
  std::vector<std::uint32_t> stop_ids =
      collect_stop_tokens(*state_->tokenizer, gen_options);
  auto ctx = std::make_unique<TurnLaunchContext>(
      TurnLaunchContext{.engine = state_,
                        .session = nullptr,
                        .request = req_state,
                        .staged_user_message = {},
                        .stateless_prompt = std::move(*encoded),
                        .resume_plan = resume_plan,
                        .base_cache = std::move(chosen_cache),
                        .base_pin = std::move(chosen_pin),
                        .gen_options = std::move(gen_options),
                        .stop_token_ids = std::move(stop_ids)});

  req_state->worker_thread = std::jthread(
      [c = std::move(ctx)]() mutable { run_turn_worker(std::move(c)); });
  return request;
}

std::uint32_t InferenceEngine::worker_limit() const {
  return state_->worker_limit;
}

std::uint32_t InferenceEngine::active_workers() const {
  const std::scoped_lock lock(state_->worker_mutex);
  return state_->active_workers;
}

std::uint64_t InferenceEngine::max_context_tokens() const {
  return state_->max_context_tokens;
}

const models::ResolvedModel& InferenceEngine::model() const {
  return state_->model;
}

const std::shared_ptr<const tokenizer::PreparedTokenizer>&
InferenceEngine::tokenizer() const {
  return state_->tokenizer;
}

const std::shared_ptr<SequenceCachePool>& InferenceEngine::cache_pool() const {
  return state_->cache_pool;
}

const SequenceExecutionIdentity& InferenceEngine::execution_identity() const {
  return state_->execution_identity;
}

}  // namespace metallm::inference
