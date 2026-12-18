#ifndef METALLM_TOKENIZER_TOKENIZER_HPP_
#define METALLM_TOKENIZER_TOKENIZER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"

namespace metallm::tokenizer {
namespace detail {
struct PromptAppend;
}

// ---------------------------------------------------------------------------
// Compilation, identity, readiness and resource requirements.

// Selects which tokenizer asset set declared on models::TokenizerSpec to
// compile or load. Selecting kCompatibility requires compat_file_indices to be
// non-empty and produces a distinct derived identity from kPrimary.
enum class TokenizerSelection : std::uint8_t {
  kPrimary,
  kCompatibility,
};

struct CompileTokenizerOptions {
  TokenizerSelection selection = TokenizerSelection::kPrimary;
  // Optional explicit chat template text replacing the artifact's template.
  // A standalone {% include 'metallm/qwen3' %} selects the built-in format
  // directly. Other built-ins are metallm/gemma4 and metallm/qwen4_compat.
  // Included in the derived identity so template changes produce distinct
  // compiled assets.
  std::optional<std::string> chat_template_override;
};

// Host memory requirements exported for planner accounting before mapping.
// Categories separate once-per-model shared footprint from bounded concurrent
// encode scratch and per-active-worker streaming decode state.
struct TokenizerResourceRequirements {
  std::uint64_t resident_mapped_bytes = 0;  // Read-only mapped tokenizer.bin.
  std::uint64_t runtime_binding_bytes = 0;  // Process-local regex & tables.
  std::uint64_t scratch_bytes_per_encode = 0;  // Bounded per-encode scratch.
  std::uint64_t decoder_bytes_per_stream = 0;  // Per-active-worker stream.
  friend bool operator==(const TokenizerResourceRequirements&,
                         const TokenizerResourceRequirements&) = default;
};

// Metadata describing a published compiled tokenizer binary under
// `<store>/derived/<derived_id>/tokenizer.bin`.
struct CompiledTokenizerAsset {
  std::string derived_id;
  std::filesystem::path path;
  TokenizerResourceRequirements resources;
  std::uint32_t defined_vocab_size = 0;  // Tokens defined by tokenizer tables.
  std::uint64_t model_vocab_size = 0;    // Model embedding table row count.
  friend bool operator==(const CompiledTokenizerAsset&,
                         const CompiledTokenizerAsset&) = default;
};

// Lease-free readiness report for catalog inspection and planning.
struct TokenizerReadiness {
  enum class Status : std::uint8_t {
    kReady,         // Valid compatible tokenizer.bin is published.
    kMissing,       // No compiled binary exists for this derived identity.
    kIncompatible,  // Existing binary is corrupt, truncated or
                    // version-mismatched.
  };
  Status status = Status::kMissing;
  std::string derived_id;
  std::optional<CompiledTokenizerAsset> asset;  // Present iff kReady.
  std::string detail;
  friend bool operator==(const TokenizerReadiness&,
                         const TokenizerReadiness&) = default;
};

// Computes the deterministic SHA-256 derived identity for `model`'s selected
// tokenizer inputs, effective configuration, template source and
// compiler/format versions. Does not touch disk or acquire a lease.
std::string compute_tokenizer_derived_id(
    const models::ResolvedModel& model,
    const CompileTokenizerOptions& options = {});

// Checks whether a valid compiled tokenizer already exists in `store` for
// `model` and `options`. Reads only the derived header; never acquires an
// artifact lease and never compiles.
TokenizerReadiness inspect_compiled_tokenizer(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const CompileTokenizerOptions& options = {});

// Compiles `model`'s tokenizer assets into `<store>/derived/<id>/tokenizer.bin`
// using single-writer locking and atomic publication. Reuses an already-valid
// published binary without rewriting. Failure or cancellation removes temporary
// staging output and never modifies or removes the published source artifact.
Result<CompiledTokenizerAsset> compile_tokenizer(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const CompileTokenizerOptions& options = {},
    const std::stop_token& stop = {});

// Same as above when the caller already holds a lease on `model`'s artifact.
Result<CompiledTokenizerAsset> compile_tokenizer(
    const models::ModelStore& store, const models::ArtifactHandle& lease,
    const models::ResolvedModel& model,
    const CompileTokenizerOptions& options = {},
    const std::stop_token& stop = {});

// ---------------------------------------------------------------------------
// Bounded encoding scratch and concurrency pool.

// Reusable mutable scratch buffers for one encoding call. Not thread-safe;
// each concurrent encode holds its own instance (typically via
// EncodingScratchPool). Capacity is bounded: inputs exceeding
// `max_input_bytes` or scratch allocations exceeding `max_scratch_bytes`
// return ErrorCode::kLimitExceeded rather than growing without bound.
class EncodingScratch {
 public:
  static constexpr std::size_t kDefaultMaxInputBytes = 4U << 20U;    // 4 MiB.
  static constexpr std::size_t kDefaultMaxScratchBytes = 8U << 20U;  // 8 MiB.

  struct Config {
    std::size_t max_input_bytes = kDefaultMaxInputBytes;
    std::size_t max_scratch_bytes = kDefaultMaxScratchBytes;
  };

  explicit EncodingScratch(std::size_t max_input_bytes = kDefaultMaxInputBytes);
  explicit EncodingScratch(Config config);
  EncodingScratch(EncodingScratch&&) noexcept;
  EncodingScratch& operator=(EncodingScratch&&) noexcept;
  EncodingScratch(const EncodingScratch&) = delete;
  EncodingScratch& operator=(const EncodingScratch&) = delete;
  ~EncodingScratch();

  std::size_t max_input_bytes() const;
  std::size_t max_scratch_bytes() const;
  std::uint64_t allocated_bytes() const;
  void clear() noexcept;

  struct State;
  State& state() noexcept { return *state_; }
  const State& state() const noexcept { return *state_; }

 private:
  std::unique_ptr<State> state_;
};

// Thread-safe bounded pool of EncodingScratch instances. Limits simultaneous
// encoding memory to `max_concurrent` scratch allocations, each bounded by
// `max_scratch_bytes`.
class EncodingScratchPool {
 public:
  struct Config {
    std::size_t max_concurrent = 1;
    std::size_t max_input_bytes = EncodingScratch::kDefaultMaxInputBytes;
    std::size_t max_scratch_bytes = EncodingScratch::kDefaultMaxScratchBytes;
  };

  class Lease {
   public:
    Lease() = default;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease();

    explicit operator bool() const noexcept { return scratch_ != nullptr; }
    EncodingScratch& operator*() noexcept { return *scratch_; }
    EncodingScratch* operator->() noexcept { return scratch_.get(); }

   private:
    friend class EncodingScratchPool;
    struct PoolState;
    Lease(std::shared_ptr<PoolState> pool,
          std::unique_ptr<EncodingScratch> scratch);
    std::shared_ptr<PoolState> pool_;
    std::unique_ptr<EncodingScratch> scratch_;
  };

  explicit EncodingScratchPool(Config config);

  std::size_t max_concurrent() const;
  std::size_t available() const;

  // Blocks until a scratch slot is available or `stop` is requested.
  Result<Lease> acquire(const std::stop_token& stop = {}) const;
  // Non-blocking checkout; returns ErrorCode::kBusy when all slots are in use.
  Result<Lease> try_acquire() const;

 private:
  std::shared_ptr<Lease::PoolState> state_;
};

// ---------------------------------------------------------------------------
// Prompt messages, tool definitions and multi-turn encoded segments.

enum class MessageRole : std::uint8_t {
  kSystem,
  kDeveloper,
  kUser,
  kAssistant,
  kTool,
};

struct ToolDefinition {
  std::string name;
  std::string description;
  // JSON object string describing tool parameters schema (may be empty).
  std::string parameters_json;
  // Optional complete JSON tool object; when non-empty, used verbatim for
  // schemas that carry custom fields beyond name/description/parameters.
  std::string raw_json;
  friend bool operator==(const ToolDefinition&,
                         const ToolDefinition&) = default;
};

struct ToolCall {
  std::string id;
  std::string name;
  // JSON object string for arguments (or empty for no arguments).
  std::string arguments_json;
  friend bool operator==(const ToolCall&, const ToolCall&) = default;
};

struct PromptMessage {
  MessageRole role = MessageRole::kUser;
  std::string content;
  std::optional<std::string> reasoning_content;
  std::vector<ToolCall> tool_calls;
  std::optional<std::string> tool_call_id;
  std::optional<std::string> name;
  friend bool operator==(const PromptMessage&, const PromptMessage&) = default;
};

enum class ReasoningEffort : std::uint8_t {
  kDefault,  // Model default (e.g. high for Qwen4 when thinking not disabled).
  kOff,
  kLow,
  kHigh,
  kXHigh,
};

struct PromptOptions {
  bool add_generation_prompt = true;
  // Optional explicit thinking toggle. Absent uses the model template's
  // default (e.g. true for Qwen3, high for Qwen4, false for Gemma 4).
  std::optional<bool> enable_thinking;
  ReasoningEffort reasoning_effort = ReasoningEffort::kDefault;
  // Optional explicit preservation of prior assistant reasoning turns.
  std::optional<bool> preserve_thinking;
  std::vector<ToolDefinition> tools;
  friend bool operator==(const PromptOptions&, const PromptOptions&) = default;
};

// One contiguous token segment emitted by prompt formatting. Segments record
// their source message range and formatting dependency fingerprint so
// multi-turn sessions can reuse unchanged prefix segments without re-encoding
// and detect template-dependent rewrites (such as Qwen3 thinking omission).
struct PromptSegment {
  static constexpr std::size_t kSyntheticIndex = static_cast<std::size_t>(-1);

  std::size_t message_start = kSyntheticIndex;
  std::size_t message_end = kSyntheticIndex;
  std::uint64_t dependency_fingerprint = 0;
  std::size_t token_offset = 0;
  std::size_t token_count = 0;
  friend bool operator==(const PromptSegment&, const PromptSegment&) = default;
};

// Exact encoded prompt token sequence plus reusable segment boundaries.
struct EncodedPrompt {
  std::vector<std::uint32_t> token_ids;
  std::vector<PromptSegment> segments;
  // Exact common token prefix length shared with the previous EncodedPrompt
  // passed to encode_prompt() (0 when encoded fresh).
  std::size_t reused_prefix_tokens = 0;
  // True when at least one prefix segment was reused without re-encoding.
  bool reused_segments = false;
  friend bool operator==(const EncodedPrompt&, const EncodedPrompt&) = default;
};

// ---------------------------------------------------------------------------
// Incremental per-request streaming decoder.

enum class InvalidUtf8Policy : std::uint8_t {
  kReplace,  // Emit U+FFFD on invalid or truncated trailing UTF-8 at finalize.
  kError,    // Return ErrorCode::kMalformed on invalid trailing UTF-8.
};

enum class TerminationReason : std::uint8_t {
  kEosToken,
  kStopString,
  kTokenLimit,
  kCancelled,
  kError,
};

struct DecodeStreamOptions {
  bool skip_special_tokens = false;
  std::vector<std::string> stop_strings;
  // Upper bound on buffered pending output bytes inside the stream.
  std::size_t max_buffered_output_bytes = 64U << 10U;
  InvalidUtf8Policy incomplete_tail_policy = InvalidUtf8Policy::kReplace;
};

struct DecodeStep {
  // Newly committed valid UTF-8 safe to emit immediately (no incomplete UTF-8
  // tail and no held stop-string prefix). Also appended to the stream's bounded
  // output queue if caller drains separately; `advance()` returns the delta.
  std::string emitted_text;
  bool stopped_by_text = false;
  std::optional<std::string> matched_stop_string;
};

// Per-request contextual incremental decoder. Holds only the active request's
// pending UTF-8 bytes, stop-string prefix holdback and bounded output queue;
// never shared across requests and never re-decodes full history.
class DecodeStream {
 public:
  DecodeStream(DecodeStream&&) noexcept;
  DecodeStream& operator=(DecodeStream&&) noexcept;
  DecodeStream(const DecodeStream&) = delete;
  DecodeStream& operator=(const DecodeStream&) = delete;
  ~DecodeStream();

  // Feeds one generated token ID. Rejects out-of-range IDs (>=
  // defined_vocab_size) or calls after finalize() with kInvalidArgument.
  // Returns kLimitExceeded if the bounded internal output queue would overflow.
  Result<DecodeStep> advance(std::uint32_t token_id);

  // Ends the stream. On kEosToken, kStopString or kTokenLimit, flushes held
  // non-matching stop prefixes and resolves any incomplete trailing UTF-8 bytes
  // according to `incomplete_tail_policy`. On kCancelled or kError, discards
  // held tail bytes and returns an empty string.
  Result<std::string> finalize(TerminationReason reason);

  // Drains buffered emitted bytes from the bounded output queue.
  std::string drain_output();
  std::size_t buffered_output_bytes() const;
  bool finalized() const;

  struct State;
  explicit DecodeStream(std::unique_ptr<State> state);

 private:
  std::unique_ptr<State> state_;
};

// ---------------------------------------------------------------------------
// Immutable shared runtime tokenizer.

// Shared, thread-safe read-only runtime binding to a compiled `tokenizer.bin`.
// Owns the read-only file mapping and process-local compiled regex state
// initialized once on load. Safe to share via `std::shared_ptr<const
// PreparedTokenizer>` across concurrent sessions and requests.
class PreparedTokenizer
    : public std::enable_shared_from_this<PreparedTokenizer> {
 public:
  // Maps an existing valid compiled tokenizer for `model`, or compiles and
  // publishes it locally if missing, incompatible or corrupt.
  static Result<std::shared_ptr<const PreparedTokenizer>> load(
      const models::ModelStore& store, const models::ResolvedModel& model,
      const CompileTokenizerOptions& options = {},
      const std::stop_token& stop = {});

  // Maps and validates an already-compiled `tokenizer.bin` file directly.
  static Result<std::shared_ptr<const PreparedTokenizer>> load_compiled(
      const std::filesystem::path& compiled_path);

  ~PreparedTokenizer();
  PreparedTokenizer(const PreparedTokenizer&) = delete;
  PreparedTokenizer& operator=(const PreparedTokenizer&) = delete;

  std::string_view derived_id() const;
  const TokenizerResourceRequirements& resources() const;
  std::uint32_t defined_vocab_size() const;
  std::uint64_t model_vocab_size() const;
  std::optional<std::uint32_t> bos_token() const;
  std::optional<std::uint32_t> pad_token() const;
  // Generation stop token IDs (distinct from model state reset tokens).
  std::span<const std::uint32_t> eos_tokens() const;
  bool is_special_token(std::uint32_t id) const;
  std::optional<std::uint32_t> token_id(std::string_view token) const;

  // Encodes ordinary text without matching special/control token strings
  // (anti-injection). Optionally prepends `bos_token()` when `add_bos` is true
  // and a BOS token is configured.
  Result<std::vector<std::uint32_t>> encode_ordinary(
      std::string_view text, EncodingScratch& scratch,
      bool add_bos = false) const;

  // Encodes text while recognizing registered special/control token strings.
  Result<std::vector<std::uint32_t>> encode_with_specials(
      std::string_view text, EncodingScratch& scratch,
      bool add_bos = false) const;

  // Formats and encodes a conversation into exact model token IDs and reusable
  // PromptSegments. When `previous`, `previous_messages` and `previous_options`
  // are supplied, unchanged segments with matching formatting dependencies are
  // reused without re-encoding, and `reused_prefix_tokens` reports the exact
  // common token prefix with `previous->token_ids`. The resulting token IDs are
  // guaranteed to match a fresh full encode identically.
  Result<EncodedPrompt> encode_prompt(
      std::span<const PromptMessage> messages, const PromptOptions& options,
      EncodingScratch& scratch, const EncodedPrompt* previous = nullptr,
      std::span<const PromptMessage> previous_messages = {},
      const PromptOptions* previous_options = nullptr) const;

  // Incrementally formats and encodes `appended_messages` onto an immutable
  // prior prompt `previous` covering `committed_messages` under the same
  // `options`. Reuses unaffected prefix segments directly without reading,
  // formatting or hashing their message text, revisiting only the suffix
  // affected by template dependencies. Produces token IDs identical to a fresh
  // encode_prompt() over `committed_messages` followed by `appended_messages`.
  Result<EncodedPrompt> encode_prompt_append(
      const EncodedPrompt& previous,
      std::span<const PromptMessage> committed_messages,
      std::span<const PromptMessage> appended_messages,
      const PromptOptions& options, EncodingScratch& scratch) const;

  // Creates an EncodingScratch bounded to this tokenizer's advertised
  // `resources().scratch_bytes_per_encode`.
  EncodingScratch create_scratch() const;

  // Creates a fresh independent incremental decode stream for one request.
  std::unique_ptr<DecodeStream> create_decode_stream(
      DecodeStreamOptions options = {}) const;

  // Convenience batch decode implemented on top of DecodeStream.
  Result<std::string> decode_all(std::span<const std::uint32_t> token_ids,
                                 bool skip_special_tokens = false) const;

  struct State;
  explicit PreparedTokenizer(std::unique_ptr<State> state);

 private:
  friend struct detail::PromptAppend;
  std::unique_ptr<State> state_;
};

}  // namespace metallm::tokenizer

#endif  // METALLM_TOKENIZER_TOKENIZER_HPP_
