#ifndef METALLM_TOKENIZER_TOKENIZER_HPP_
#define METALLM_TOKENIZER_TOKENIZER_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"

namespace metallm::tokenizer {
namespace detail {
struct PromptAppend;
}

// ---------------------------------------------------------------------------
// Compilation, identity, readiness and resource requirements.
// (Initialization / configuration boundary.)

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

// Returns the actual contiguous backing buffer size (including arena allocator
// metadata headroom and alignment) allocated for one EncodingScratch with
// `logical_scratch_bytes` logical limit. Used by both ScratchBudget and host
// storage accounting so estimates match actual allocations.
std::size_t scratch_arena_backing_bytes(
    std::size_t logical_scratch_bytes) noexcept;

// Reusable mutable scratch buffers for one encoding call. Not thread-safe;
// each concurrent encode holds its own instance (typically via
// EncodingScratchPool). Backing storage is allocated once at construction.
// Inputs exceeding `max_input_bytes` or scratch usage exceeding
// `max_scratch_bytes` return ErrorCode::kLimitExceeded without heap fallback.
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
  std::size_t backing_bytes() const;
  std::uint64_t allocated_bytes() const;
  // Diagnostic high-water mark; populated only when METALLM_DIAGNOSTICS is
  // enabled (0 with zero tracking overhead in Release builds).
  std::uint64_t peak_allocated_bytes() const;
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
  // Diagnostic high-water marks; populated only when METALLM_DIAGNOSTICS is
  // enabled (0 with zero tracking overhead in Release builds).
  std::size_t peak_in_use() const;
  std::uint64_t peak_scratch_bytes() const;

  // Blocks until a scratch slot is available or `stop` is requested.
  Result<Lease> acquire(const std::stop_token& stop = {}) const;
  // Non-blocking checkout; returns ErrorCode::kBusy when all slots are in use.
  Result<Lease> try_acquire() const;

 private:
  std::shared_ptr<Lease::PoolState> state_;
};

// ---------------------------------------------------------------------------
// Non-owning prompt messages, tool definitions and encoded prompt views.

enum class MessageRole : std::uint8_t {
  kSystem,
  kDeveloper,
  kUser,
  kAssistant,
  kTool,
};

// Non-owning tool schema descriptor. Referenced character data must remain
// valid for the duration of the formatting/submission call (or until
// `InferenceEngine::open_session()` returns).
struct ToolDefinition {
  std::string_view name;
  std::string_view description;
  // JSON object string describing tool parameters schema (may be empty).
  std::string_view parameters_json;
  // Optional complete JSON tool object; when non-empty, used verbatim for
  // schemas that carry custom fields beyond name/description/parameters.
  std::string_view raw_json;
  friend bool operator==(const ToolDefinition&,
                         const ToolDefinition&) = default;
};

// Non-owning assistant tool invocation descriptor.
struct ToolCall {
  std::string_view id;
  std::string_view name;
  // JSON object string for arguments (or empty for no arguments).
  std::string_view arguments_json;
  friend bool operator==(const ToolCall&, const ToolCall&) = default;
};

// Non-owning conversation message. When passed to `encode_prompt()`,
// `Session::submit()`, `InferenceEngine::generate()`, or `open_session()`,
// referenced bytes and `tool_calls` spans must stay valid until that call
// returns. When returned by `Session::messages()`, views reference immutable
// committed storage inside the Session and remain valid for the Session's
// lifetime.
struct PromptMessage {
  MessageRole role = MessageRole::kUser;
  std::string_view content;
  std::optional<std::string_view> reasoning_content;
  std::span<const ToolCall> tool_calls;
  std::optional<std::string_view> tool_call_id;
  std::optional<std::string_view> name;

  friend bool operator==(const PromptMessage& a,
                         const PromptMessage& b) noexcept {
    return a.role == b.role && a.content == b.content &&
           a.reasoning_content == b.reasoning_content &&
           a.tool_call_id == b.tool_call_id && a.name == b.name &&
           std::ranges::equal(a.tool_calls, b.tool_calls);
  }
};

enum class ReasoningEffort : std::uint8_t {
  kDefault,  // Model default (e.g. high for Qwen4 when thinking not disabled).
  kOff,
  kLow,
  kHigh,
  kXHigh,
};

// Non-owning prompt formatting options. `tools` must remain valid for the
// duration of the call (copied into session storage during `open_session()`).
struct PromptOptions {
  bool add_generation_prompt = true;
  // Optional explicit thinking toggle. Absent uses the model template's
  // default (e.g. true for Qwen3, high for Qwen4, false for Gemma 4).
  std::optional<bool> enable_thinking;
  ReasoningEffort reasoning_effort = ReasoningEffort::kDefault;
  // Optional explicit preservation of prior assistant reasoning turns.
  std::optional<bool> preserve_thinking;
  std::span<const ToolDefinition> tools;

  friend bool operator==(const PromptOptions& a,
                         const PromptOptions& b) noexcept {
    return a.add_generation_prompt == b.add_generation_prompt &&
           a.enable_thinking == b.enable_thinking &&
           a.reasoning_effort == b.reasoning_effort &&
           a.preserve_thinking == b.preserve_thinking &&
           std::ranges::equal(a.tools, b.tools);
  }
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

// Non-owning view over caller-supplied token and segment buffers populated by
// `PreparedTokenizer::encode_prompt()` or `encode_prompt_append()`.
// `token_ids` and `segments` view prefixes of the caller's output spans and
// remain valid while those caller buffers remain alive and unmodified.
struct EncodedPrompt {
  std::span<const std::uint32_t> token_ids;
  std::span<const PromptSegment> segments;
  // Exact common token prefix length shared with the prior prompt passed to
  // encode_prompt() / encode_prompt_append() (0 when encoded fresh).
  std::size_t reused_prefix_tokens = 0;
  // True when at least one prefix segment was reused without re-encoding.
  bool reused_segments = false;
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

// Preallocation limits for `PreparedTokenizer::create_decode_stream()`.
struct DecodeStreamConfig {
  std::size_t max_stop_strings = 16;
  std::size_t max_stop_string_bytes = 256;
};

// Non-owning per-request decode options passed to `DecodeStream::reset()`.
struct DecodeStreamOptions {
  bool skip_special_tokens = false;
  std::span<const std::string_view> stop_strings;
  InvalidUtf8Policy incomplete_tail_policy = InvalidUtf8Policy::kReplace;
};

// Non-owning result of `DecodeStream::advance()`.
//  - `emitted_text` views the valid UTF-8 prefix written into the caller's
//    `out_buf` and remains valid while `out_buf` is unchanged.
//  - `matched_stop_string` views the stream's preallocated stop-string storage
//    and remains valid until the next `reset()` or stream destruction.
struct DecodeStep {
  std::string_view emitted_text;
  bool stopped_by_text = false;
  std::optional<std::size_t> matched_stop_index;
  std::string_view matched_stop_string;
};

// Preallocated, reusable per-request incremental decoder. Holds only the active
// request's pending UTF-8 bytes and stop-string holdback in fixed-capacity
// buffers allocated once in `PreparedTokenizer::create_decode_stream()`.
// `reset()`, `advance()`, and `finalize()` perform zero heap allocations;
// exceeding configured bounds or caller output capacity returns
// ErrorCode::kLimitExceeded without heap fallback.
class DecodeStream {
 public:
  DecodeStream(DecodeStream&&) noexcept;
  DecodeStream& operator=(DecodeStream&&) noexcept;
  DecodeStream(const DecodeStream&) = delete;
  DecodeStream& operator=(const DecodeStream&) = delete;
  ~DecodeStream();

  // Resets stream state in place for a new request without heap allocation
  // within configured stop-string bounds. Returns ErrorCode::kLimitExceeded if
  // `options.stop_strings` exceeds configured count or byte limits.
  Result<void> reset(DecodeStreamOptions options = {});

  // Decodes one generated token ID, writing newly committed valid UTF-8
  // directly into caller-supplied `out_buf`. Rejects out-of-range IDs
  // (>= defined_vocab_size) or calls after finalize() with kInvalidArgument.
  // Returns kLimitExceeded (without heap allocation) if `out_buf` is too small
  // for the emitted delta; on kLimitExceeded, stream state (pending UTF-8
  // bytes, stop-string holdback, leading-space state, and stop status) is
  // preserved unchanged so retrying the same `token_id` with a larger `out_buf`
  // yields the exact result of one successful call.
  Result<DecodeStep> advance(std::uint32_t token_id, std::span<char> out_buf);

  // Ends the stream, writing flushed valid UTF-8 directly into `out_buf` and
  // returning the byte count written. On kEosToken, kStopString, or
  // kTokenLimit, flushes held non-matching stop prefixes and resolves any
  // incomplete trailing UTF-8 bytes according to `incomplete_tail_policy`.
  // On kCancelled or kError, discards held tail bytes and returns 0.
  // Returns kLimitExceeded (without heap allocation) if `out_buf` is too small
  // for the flushed tail, leaving `finalized()` false and all held bytes
  // preserved so finalize() can be retried with a larger `out_buf`.
  Result<std::size_t> finalize(TerminationReason reason,
                               std::span<char> out_buf);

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
  // Upper bound on valid UTF-8 bytes a single decoded token can emit (including
  // U+FFFD replacement when a byte-fallback token decodes an incomplete byte).
  // Used by session admission to reserve worst-case commit text capacity.
  std::size_t max_decoded_bytes_per_token(
      bool skip_special_tokens = true) const noexcept;

  // Encodes ordinary text without matching special/control token strings
  // (anti-injection) into caller-supplied `out_ids`. Optionally prepends
  // `bos_token()` when `add_bos` is true and a BOS token is configured.
  // Returns the token count written, or ErrorCode::kLimitExceeded if `out_ids`
  // or `scratch` capacity is exceeded. Performs zero metallm heap allocations.
  Result<std::size_t> encode_ordinary(std::string_view text,
                                      EncodingScratch& scratch,
                                      std::span<std::uint32_t> out_ids,
                                      bool add_bos = false) const;

  // Encodes text while recognizing registered special/control token strings
  // into caller-supplied `out_ids`. Returns the token count written, or
  // ErrorCode::kLimitExceeded if `out_ids` or `scratch` capacity is exceeded.
  // Performs zero metallm heap allocations.
  Result<std::size_t> encode_with_specials(std::string_view text,
                                           EncodingScratch& scratch,
                                           std::span<std::uint32_t> out_ids,
                                           bool add_bos = false) const;

  // Formats and encodes a conversation into caller-supplied `out_tokens` and
  // optional `out_segments`, returning non-owning spans into those buffers.
  // When `out_segments` is empty, segment metadata is omitted; when non-empty,
  // returns ErrorCode::kLimitExceeded if insufficient for the emitted segments.
  // When `previous` is supplied, unchanged prefix segments with matching
  // formatting dependencies are reused without re-encoding, and
  // `reused_prefix_tokens` reports the exact common token prefix with
  // `previous->token_ids`. Performs zero metallm heap allocations.
  Result<EncodedPrompt> encode_prompt(
      std::span<const PromptMessage> messages, const PromptOptions& options,
      EncodingScratch& scratch, std::span<std::uint32_t> out_tokens,
      std::span<PromptSegment> out_segments = {},
      const EncodedPrompt* previous = nullptr,
      std::span<const PromptMessage> previous_messages = {},
      const PromptOptions* previous_options = nullptr) const;

  // Incrementally formats and encodes `appended_messages` onto a prior encoded
  // prompt `previous` covering `committed_messages` under the same `options`,
  // writing the resulting prompt into caller-supplied `out_tokens` and
  // `out_segments`. `out_tokens` and `out_segments` may safely alias
  // `previous`'s underlying buffers for in-place suffix updates without copying
  // the reused prefix. Revisits only the affected suffix and performs zero
  // metallm heap allocations.
  Result<EncodedPrompt> encode_prompt_append(
      const EncodedPrompt& previous,
      std::span<const PromptMessage> committed_messages,
      std::span<const PromptMessage> appended_messages,
      const PromptOptions& options, EncodingScratch& scratch,
      std::span<std::uint32_t> out_tokens,
      std::span<PromptSegment> out_segments) const;

  // Creates an EncodingScratch bounded to this tokenizer's advertised
  // `resources().scratch_bytes_per_encode` (initialization boundary).
  EncodingScratch create_scratch() const;

  // Creates a preallocated reusable incremental DecodeStream bounded by
  // `config` (initialization boundary). Subsequent `reset()`, `advance()`, and
  // `finalize()` perform zero heap allocations.
  std::unique_ptr<DecodeStream> create_decode_stream(
      DecodeStreamConfig config = {}) const;

  // Batch-decodes `token_ids` directly into caller-supplied `out_text`,
  // returning the UTF-8 byte count written or ErrorCode::kLimitExceeded if
  // `out_text` is too small. Performs zero heap allocations.
  Result<std::size_t> decode_all(std::span<const std::uint32_t> token_ids,
                                 std::span<char> out_text,
                                 bool skip_special_tokens = false) const;

  struct State;
  explicit PreparedTokenizer(std::unique_ptr<State> state);

 private:
  friend struct detail::PromptAppend;
  std::unique_ptr<State> state_;
};

}  // namespace metallm::tokenizer

#endif  // METALLM_TOKENIZER_TOKENIZER_HPP_
