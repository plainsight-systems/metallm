#ifndef METALLM_INFERENCE_SESSION_HPP_
#define METALLM_INFERENCE_SESSION_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::inference {

// ---------------------------------------------------------------------------
// Sequence state checkpoints, resume selection and cache isolation.

// Retained resumability metadata for one non-alias physical state owner in
// models::ResolvedModel::state.
struct StateOwnerCheckpoint {
  std::uint32_t state_id = 0;  // Matches models::StateSpec::id.
  // Highest token position represented in this owner's retained state.
  std::uint64_t processed_position = 0;
  // Exact saved checkpoint positions. Required for fixed-size recurrent,
  // convolutional and PLE n-gram states that cannot be arbitrarily truncated.
  // Optional for KV states (allows restoring earlier sliding-window states).
  std::vector<std::uint64_t> checkpoint_positions;
  // For sliding-window KV: the earliest token position whose KV entry is still
  // retained in the ring buffer (typically max(0, processed_position -
  // window)).
  std::uint64_t earliest_retained_position = 0;
  friend bool operator==(const StateOwnerCheckpoint&,
                         const StateOwnerCheckpoint&) = default;
};

// Compatible execution identity binding retained sequence cache state to the
// model artifact, selected variant, tokenizer and prepared execution binding
// that produced it. Shared cache entries match only when execution identities
// are compatible.
struct SequenceExecutionIdentity {
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  std::string family;
  std::string tokenizer_derived_id;
  std::string implementation_id;
  std::uint32_t implementation_version = 0;
  std::uint64_t device_registry_id = 0;
  friend bool operator==(const SequenceExecutionIdentity&,
                         const SequenceExecutionIdentity&) = default;
};

// Constructs a SequenceExecutionIdentity from existing resolved model,
// compiled tokenizer and optional prepared device model identities.
SequenceExecutionIdentity make_execution_identity(
    const models::ResolvedModel& model,
    const tokenizer::PreparedTokenizer* tokenizer = nullptr,
    const runtime::PreparedModel* prepared_model = nullptr);

// Runtime handle to retained sequence state (either session-private or an
// immutable shared prefix within an explicitly authorized scope).
// Invariants:
//  - `processed_tokens <= cached_tokens.size()`: processed execution position
//    is strictly separated from any last-sampled token ID not yet ingested.
//  - `has_next_token_logits` applies strictly to `processed_tokens`; a shorter
//    prompt ending at `k < processed_tokens` cannot reuse logits from
//    `processed_tokens` and must replay at least its final token.
//  - `evicted == true` marks reclaimed idle state; callers must replay from
//    retained session token history without error.
struct SequenceCacheHandle {
  std::uint64_t handle_id = 0;
  // Empty means session-local private state (never shared across sessions).
  // Non-empty identifies an explicitly authorized shared prefix scope.
  std::string sharing_scope;
  SequenceExecutionIdentity execution_identity;
  bool immutable_shared = false;
  bool evicted = false;
  std::vector<std::uint32_t> cached_tokens;
  std::uint64_t processed_tokens = 0;
  // True only when next-token logits at `processed_tokens` are also retained.
  // When false, or when a prompt ends before `processed_tokens`, a full
  // token-prefix hit must replay at least the final token.
  bool has_next_token_logits = false;
  std::vector<StateOwnerCheckpoint> state_owners;
  // Opaque caller/runtime payload (e.g., private device buffer token). Shared
  // immutable prefixes are never mutated in place; continuations copy-on-write
  // into a new private handle.
  std::uint64_t storage_generation = 0;
};

// Result of comparing a new prompt's exact token IDs against a candidate
// SequenceCacheHandle under `model`'s declared state topology.
struct ResumePlan {
  std::size_t common_prefix_tokens = 0;
  std::size_t resume_position = 0;
  std::size_t replay_tokens = 0;
  bool full_recompute = true;
  bool shared_prefix_hit = false;
  std::uint64_t source_handle_id = 0;
  friend bool operator==(const ResumePlan&, const ResumePlan&) = default;
};

// Selects the highest safe execution resume position for `prompt_tokens` from
// `cache` (may be null) according to `model.state`:
//  - Only exact matching token prefixes within `cache->processed_tokens` are
//    eligible.
//  - Every non-alias state owner in `model.state` must be present and agree on
//    the chosen position:
//      * FullHistoryKvState / CompressedHistoryState: any position <=
//        processed_position.
//      * SlidingWindowKvState: exact processed_position, an explicit saved
//        checkpoint position, or a position <= processed_position whose full
//        required sliding window [max(0, pos - window), pos) is still retained
//        (i.e. earliest_retained_position == 0 or
//        earliest_retained_position <= max(0, pos - window)).
//      * FixedTensorState (recurrent/conv/PLE): only exact positions listed in
//        `checkpoint_positions` (never arbitrary truncation).
//  - If `resume_position == prompt_tokens.size()` (and `prompt_tokens` is
//    non-empty), zero-replay resume is valid only when `has_next_token_logits`
//    is true AND `prompt_tokens.size() == cache->processed_tokens` (retained
//    logits belong strictly to `processed_tokens`). Otherwise backs up to the
//    highest mutually agreed position strictly less than `prompt_tokens.size()`
//    so at least the final prompt token is replayed to produce next-token
//    logits.
//  - If `cache->execution_identity.artifact_id.hex` is non-empty and does not
//    match `model`'s artifact identity, selection and family, returns full
//    recompute.
ResumePlan select_resume_position(const models::ResolvedModel& model,
                                  std::span<const std::uint32_t> prompt_tokens,
                                  const SequenceCacheHandle* cache);

// Thread-safe pool tracking private and authorized shared sequence cache
// entries, copy-on-write continuations and idle reclamation under pressure.
class SequenceCachePool {
 public:
  explicit SequenceCachePool(std::size_t max_entries = 64);

  // Registers an immutable shared prefix for an explicitly authorized
  // `sharing_scope` (must be non-empty). Callers should populate
  // `handle.execution_identity` (or use the identity overload below) so
  // shared lookups can verify model and execution compatibility.
  Result<std::shared_ptr<const SequenceCacheHandle>> publish_shared_prefix(
      std::string sharing_scope, SequenceCacheHandle handle);

  // Registers an immutable shared prefix explicitly bound to `identity`.
  Result<std::shared_ptr<const SequenceCacheHandle>> publish_shared_prefix(
      std::string sharing_scope, SequenceExecutionIdentity identity,
      SequenceCacheHandle handle);

  // Stores or updates a private session handle, returning a new handle with a
  // unique `handle_id` (copy-on-write: never mutates any shared handle).
  std::shared_ptr<const SequenceCacheHandle> store_private(
      SequenceCacheHandle handle);

  // Finds the best non-evicted shared prefix in `sharing_scope` matching
  // `prompt_tokens` and compatible with `model`'s identity (non-empty matching
  // artifact ID, model selection and family). Returns nullptr when
  // `sharing_scope` is empty or no compatible authorized entry matches.
  std::shared_ptr<const SequenceCacheHandle> find_shared_prefix(
      const models::ResolvedModel& model, std::string_view sharing_scope,
      std::span<const std::uint32_t> prompt_tokens) const;

  // Finds the best non-evicted shared prefix in `sharing_scope` matching
  // `prompt_tokens` and matching `expected_identity` exactly (artifact ID,
  // selection, family, tokenizer derived ID, execution implementation and
  // device).
  std::shared_ptr<const SequenceCacheHandle> find_shared_prefix(
      const models::ResolvedModel& model, std::string_view sharing_scope,
      std::span<const std::uint32_t> prompt_tokens,
      const SequenceExecutionIdentity& expected_identity) const;

  // Marks all currently unpinned idle entries as evicted (simulating or
  // executing memory-pressure reclamation). Active pinned entries are
  // untouched.
  std::size_t evict_idle();

  // Marks a specific handle evicted if not pinned. Returns true if evicted.
  bool evict_handle(std::uint64_t handle_id);

  // True when `handle_id` is still live (not evicted) in this pool.
  bool is_live(std::uint64_t handle_id) const;

  // RAII pin preventing eviction while a turn executes against `handle_id`.
  class Pin {
   public:
    Pin() = default;
    Pin(Pin&&) noexcept;
    Pin& operator=(Pin&&) noexcept;
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
    ~Pin();

   private:
    friend class SequenceCachePool;
    struct State;
    Pin(std::shared_ptr<State> pool, std::uint64_t id);
    std::shared_ptr<State> pool_;
    std::uint64_t id_ = 0;
  };

  Pin pin(std::uint64_t handle_id) const;
  std::size_t live_count() const;

 private:
  std::shared_ptr<Pin::State> state_;
};

// ---------------------------------------------------------------------------
// Runtime execution handoff boundary.

struct TurnExecutionInput {
  const models::ResolvedModel* model = nullptr;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  std::span<const std::uint32_t> prompt_tokens;
  ResumePlan resume_plan;
  // Candidate retained cache handle chosen by the scheduler (null on full
  // recompute). If `base_cache->immutable_shared` is true, execution must treat
  // it as read-only and produce a private continuation handle.
  std::shared_ptr<const SequenceCacheHandle> base_cache;
  std::uint32_t max_output_tokens = 0;
  std::span<const std::uint32_t> stop_token_ids;
};

// Callback sink fed by a TurnExecutor as prefill and decode steps complete.
class TurnExecutionSink {
 public:
  virtual ~TurnExecutionSink() = default;

  // Reports that prefill completed through `processed_tokens`.
  virtual void on_prefill_complete(std::uint64_t processed_tokens) = 0;

  // Delivers one sampled token ID. `processed_into_state` indicates whether
  // the token has already been folded into the runtime sequence state (false
  // for a last-sampled token whose forward step has not yet executed).
  // Returns true to continue decoding, false when the turn must stop (EOS
  // token, text stop string, token limit, cancellation or error).
  virtual bool on_token(std::uint32_t token_id, bool processed_into_state) = 0;

  // Delivers the updated private sequence state handle produced by execution.
  virtual void on_state_update(SequenceCacheHandle updated_state) = 0;
};

// Runtime execution contract consumed by InferenceEngine. Production builds
// have no Metal inference kernels yet and use unavailable_turn_executor(),
// which fails honestly with ErrorCode::kUnsupported. Tests supply a
// deterministic TurnExecutor to exercise session, streaming and cache-handoff
// contracts without building a CPU inference backend.
class TurnExecutor {
 public:
  virtual ~TurnExecutor() = default;
  virtual Result<void> run_turn(const TurnExecutionInput& input,
                                TurnExecutionSink& sink,
                                const std::stop_token& stop) const = 0;
};

// Default production executor while ExecutionRegistry::production() is empty.
// Always returns Stage::kInference / ErrorCode::kUnsupported.
std::shared_ptr<const TurnExecutor> unavailable_turn_executor();

// ---------------------------------------------------------------------------
// Engine, sessions, stateless requests and generation results.

enum class FinishReason : std::uint8_t {
  kEosToken,
  kStopString,
  kTokenLimit,
  kCancelled,
  kError,
};

struct GenerationOptions {
  std::uint32_t max_output_tokens = 256;
  std::vector<std::string> stop_strings;
  std::vector<std::uint32_t> extra_stop_token_ids;
  bool skip_special_tokens = true;
};

struct GenerationResult {
  FinishReason finish_reason = FinishReason::kError;
  std::optional<Error> error;  // Present when kError or kCancelled.
  std::string assistant_text;
  std::vector<std::uint32_t> generated_token_ids;
  std::optional<std::string> matched_stop_string;
  ResumePlan resume_plan;
  std::size_t prompt_tokens = 0;
  bool turn_committed = false;
};

struct SessionOptions {
  tokenizer::PromptOptions prompt_options;
  // Absent (default): strictly session-local state; never shares KV/state
  // across sessions. Present: explicitly authorized shared prefix scope.
  std::optional<std::string> shared_prefix_scope;
  // Positive byte limit. Four bytes accommodate any single UTF-8 scalar.
  std::size_t max_output_queue_bytes = 64U << 10U;
  std::vector<tokenizer::PromptMessage> initial_messages;
};

struct EngineConfig {
  models::ResolvedModel model;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
  // Optional prepared device model; when provided, retained across every
  // active request until completion.
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  std::uint32_t worker_limit = 1;
  // Effective context limit; 0 uses `model.max_context`. Must not exceed
  // `model.max_context`.
  std::uint64_t max_context_tokens = 0;
  // Encode slots cannot exceed worker_limit. Zero uses the worker limit.
  std::size_t scratch_pool_size = 0;
  std::shared_ptr<SequenceCachePool> cache_pool;
  // Null defaults to unavailable_turn_executor().
  std::shared_ptr<const TurnExecutor> executor;
};

// Handle to one submitted turn or stateless generation request. Thread-safe.
// Guarantees exactly one terminal GenerationResult and retains all resources
// required by in-flight execution until completion.
// Unread chunks queued for `next_output()` are strictly bounded by the
// configured `max_output_queue_bytes`:
//  - Producers block under backpressure when the queue reaches its byte limit.
//  - `cancel()` and `Session::close()` wake blocked producers/consumers and
//    discard pending unread output.
//  - `wait()` discards unread queued stream chunks when callers wait for the
//    terminal result without consuming `next_output()`, preventing deadlock.
class GenerationRequest {
 public:
  ~GenerationRequest();
  GenerationRequest(const GenerationRequest&) = delete;
  GenerationRequest& operator=(const GenerationRequest&) = delete;

  // Blocks until the next visible UTF-8 output chunk is available, or returns
  // std::nullopt once output has ended or been cancelled/discarded.
  std::optional<std::string> next_output();

  // Requests cancellation of this turn, wakes blocked stream waiters and
  // discards pending unread output. Safe to call from any thread and
  // idempotent.
  void cancel();

  // Blocks until the request reaches its single terminal state and returns it.
  // If unread chunks remain in the stream queue, they are discarded so the
  // worker is not blocked waiting for a consumer.
  const GenerationResult& wait();

  std::size_t queued_output_bytes() const;
  bool done() const;

  struct State;
  explicit GenerationRequest(std::shared_ptr<State> state);

 private:
  std::shared_ptr<State> state_;
};

// Stateful multi-turn conversation bound to one InferenceEngine.
// Invariants:
//  - At most one turn may be active at a time; overlapping submit() returns
//    ErrorCode::kBusy without mutating committed history.
//  - Idle sessions hold no worker slot.
//  - Committed messages, token segments and sequence cache references advance
//    atomically only on normal stop (kEosToken, kStopString) or kTokenLimit.
//    Rejected, cancelled or failed turns leave committed history unchanged.
//  - close() cancels any active turn and prevents future submits.
class Session {
 public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  Result<std::shared_ptr<GenerationRequest>> submit(
      tokenizer::PromptMessage user_message, GenerationOptions options = {});

  // Cancels any in-flight turn, marks the session closed so future submits are
  // rejected, and drops idle session cache references.
  void close();

  std::vector<tokenizer::PromptMessage> messages() const;
  std::vector<std::uint32_t> committed_tokens() const;
  std::optional<std::uint64_t> cache_handle_id() const;
  bool has_active_turn() const;
  bool is_closed() const;

  struct State;
  explicit Session(std::shared_ptr<State> state);

 private:
  std::shared_ptr<State> state_;
};

// Owns worker admission, bounded encoding scratch, sequence cache pool and
// execution handoff for one loaded model + tokenizer.
class InferenceEngine : public std::enable_shared_from_this<InferenceEngine> {
 public:
  static Result<std::shared_ptr<InferenceEngine>> create(EngineConfig config);

  ~InferenceEngine();
  InferenceEngine(const InferenceEngine&) = delete;
  InferenceEngine& operator=(const InferenceEngine&) = delete;

  Result<std::shared_ptr<Session>> open_session(SessionOptions options = {});

  // Stateless one-shot generation sharing the same admission, worker pool,
  // tokenizer and runtime handoff without retaining session state.
  Result<std::shared_ptr<GenerationRequest>> generate(
      std::span<const tokenizer::PromptMessage> messages,
      const tokenizer::PromptOptions& prompt_options = {},
      GenerationOptions gen_options = {},
      std::optional<std::string> shared_prefix_scope = std::nullopt);

  std::uint32_t worker_limit() const;
  std::uint32_t active_workers() const;
  std::uint64_t max_context_tokens() const;
  const models::ResolvedModel& model() const;
  const std::shared_ptr<const tokenizer::PreparedTokenizer>& tokenizer() const;
  const std::shared_ptr<SequenceCachePool>& cache_pool() const;
  const SequenceExecutionIdentity& execution_identity() const;

  struct State;
  explicit InferenceEngine(std::shared_ptr<State> state);

 private:
  std::shared_ptr<State> state_;
};

}  // namespace metallm::inference

#endif  // METALLM_INFERENCE_SESSION_HPP_
