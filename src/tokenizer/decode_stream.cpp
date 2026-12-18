#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/errors.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "tokenizer/binary_format.hpp"
#include "tokenizer/byte_level.hpp"
#include "tokenizer/tokenizer_internal.hpp"

namespace metallm::tokenizer {

namespace {

constexpr Stage kStage = Stage::kTokenization;
constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";  // U+FFFD

// Returns true if `bytes` (length 1..3) is a valid prefix of a multi-byte
// UTF-8 code point that may complete once more bytes arrive.
bool is_valid_utf8_prefix(std::string_view bytes) noexcept {
  if (bytes.empty() || bytes.size() > 3) {
    return false;
  }
  const unsigned char c0 = static_cast<unsigned char>(bytes[0]);
  if (c0 >= 0xC2U && c0 <= 0xDFU) {
    return bytes.size() == 1;
  }
  if (c0 >= 0xE0U && c0 <= 0xEFU) {
    if (bytes.size() == 1) {
      return true;
    }
    if (bytes.size() == 2) {
      const unsigned char c1 = static_cast<unsigned char>(bytes[1]);
      if ((c1 & 0xC0U) != 0x80U) {
        return false;
      }
      if (c0 == 0xE0U && c1 < 0xA0U) {
        return false;
      }
      if (c0 == 0xEDU && c1 >= 0xA0U) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (c0 >= 0xF0U && c0 <= 0xF4U) {
    if (bytes.size() == 1) {
      return true;
    }
    const unsigned char c1 = static_cast<unsigned char>(bytes[1]);
    if ((c1 & 0xC0U) != 0x80U) {
      return false;
    }
    if (c0 == 0xF0U && c1 < 0x90U) {
      return false;
    }
    if (c0 == 0xF4U && c1 >= 0x90U) {
      return false;
    }
    if (bytes.size() == 2) {
      return true;
    }
    const unsigned char c2 = static_cast<unsigned char>(bytes[2]);
    return (c2 & 0xC0U) == 0x80U;
  }
  return false;
}

// Consumes complete UTF-8 code points from `raw` into `out_text`, leaving any
// valid incomplete multi-byte trailing sequence in `raw`. Invalid interior
// bytes are replaced with U+FFFD or reported as kMalformed depending on
// `policy`.
Result<void> consume_utf8(std::string& raw, std::string& out_text,
                          InvalidUtf8Policy policy) {
  std::size_t pos = 0;
  while (pos < raw.size()) {
    const std::size_t len = detail::utf8_char_len(raw, pos);
    if (len > 0) {
      out_text.append(raw.data() + pos, len);
      pos += len;
      continue;
    }
    const std::string_view tail(raw.data() + pos, raw.size() - pos);
    if (is_valid_utf8_prefix(tail)) {
      break;  // Hold incomplete trailing UTF-8 sequence for next token.
    }
    if (policy == InvalidUtf8Policy::kError) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "invalid UTF-8 byte sequence in decoded stream");
    }
    out_text.append(kReplacementChar);
    ++pos;
  }
  if (pos > 0) {
    raw.erase(0, pos);
  }
  return {};
}

// Computes the longest suffix length of `text` that is a strict prefix of any
// non-empty string in `stops[0..active_count)`.
std::size_t longest_stop_prefix_holdback(std::string_view text,
                                         const std::vector<std::string>& stops,
                                         std::size_t active_count) noexcept {
  std::size_t hold = 0;
  for (std::size_t i = 0; i < active_count; ++i) {
    const std::string& stop = stops[i];
    if (stop.size() <= 1) {
      continue;
    }
    const std::size_t max_len = std::min(text.size(), stop.size() - 1);
    for (std::size_t len = max_len; len > hold; --len) {
      if (std::memcmp(text.data() + (text.size() - len), stop.data(), len) ==
          0) {
        hold = len;
        break;
      }
    }
  }
  return hold;
}

// Stack-only UTF-8 decoder sink for zero-allocation `decode_all()`.
// Buffers at most 3 incomplete trailing bytes and writes valid UTF-8 (or
// U+FFFD on invalid bytes) directly into the caller's span.
struct BatchUtf8Sink {
  std::span<char> out;
  std::size_t written = 0;
  bool overflow = false;
  std::array<char, 4> pending{};
  std::size_t pending_len = 0;

  void emit_out(std::string_view s) noexcept {
    if (overflow) return;
    if (s.size() > out.size() - written) {
      overflow = true;
      return;
    }
    if (!s.empty()) {
      std::memcpy(out.data() + written, s.data(), s.size());
      written += s.size();
    }
  }

  void flush_pending() noexcept {
    std::size_t pos = 0;
    while (pos < pending_len) {
      const std::string_view view(pending.data() + pos, pending_len - pos);
      const std::size_t len = detail::utf8_char_len(view, 0);
      if (len > 0) {
        emit_out(std::string_view(pending.data() + pos, len));
        pos += len;
        continue;
      }
      if (is_valid_utf8_prefix(view)) {
        break;
      }
      emit_out(kReplacementChar);
      ++pos;
    }
    if (pos > 0) {
      const std::size_t rem = pending_len - pos;
      for (std::size_t i = 0; i < rem; ++i) {
        pending[i] = pending[pos + i];
      }
      pending_len = rem;
    }
  }

  void push_back(char ch) noexcept {
    if (overflow) return;
    pending[pending_len++] = ch;
    flush_pending();
  }

  void append(std::string_view s) noexcept {
    for (const char ch : s) {
      push_back(ch);
      if (overflow) return;
    }
  }

  void append(const char* data, std::size_t len) noexcept {
    append(std::string_view(data, len));
  }

  void finalize() noexcept {
    if (pending_len > 0) {
      emit_out(kReplacementChar);
      pending_len = 0;
    }
  }
};

}  // namespace

struct DecodeStream::State {
  std::shared_ptr<const PreparedTokenizer> owner;
  const PreparedTokenizer::State* tok = nullptr;
  bool skip_special_tokens = false;
  InvalidUtf8Policy incomplete_tail_policy = InvalidUtf8Policy::kReplace;
  std::vector<std::string> non_empty_stops;
  std::size_t active_stop_count = 0;
  std::size_t max_stop_strings = 0;
  std::size_t max_stop_string_bytes = 0;
  std::string pending_raw_bytes;
  std::string pending_stop_text;
  bool emitted_any_non_special = false;
  bool stopped = false;
  bool finalized = false;

  struct CoreStep {
    std::size_t emit_len = 0;
    bool stopped_by_text = false;
    std::optional<std::size_t> matched_stop_index;
    bool skipped_special = false;
    bool already_stopped = false;
  };

  Result<CoreStep> decode_token_core(std::uint32_t token_id) {
    if (tok == nullptr) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "decode stream is empty");
    }
    if (finalized) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "cannot advance a finalized decode stream");
    }
    if (stopped) {
      CoreStep s;
      s.stopped_by_text = true;
      s.already_stopped = true;
      return s;
    }
    if (token_id >= tok->tokens.size()) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "token ID " + std::to_string(token_id) +
                                " exceeds defined vocabulary size " +
                                std::to_string(tok->tokens.size()));
    }
    const auto& entry = tok->tokens[token_id];
    if ((entry.flags & detail::token_flags::kUnused) != 0) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "token ID " + std::to_string(token_id) +
                                " is undefined in vocabulary");
    }
    const bool is_special = (entry.flags & detail::token_flags::kSpecial) != 0;
    if (skip_special_tokens && is_special) {
      CoreStep s;
      s.skipped_special = true;
      return s;
    }

    const std::string_view piece = tok->token_string(token_id);
    const std::uint32_t dflags = tok->header.decode_flags;

    const bool raw_append = is_special ||
                            (entry.flags & detail::token_flags::kAdded) != 0 ||
                            (dflags & detail::decode_flags::kRawBytes) != 0;
    if (!raw_append && (dflags & detail::decode_flags::kByteLevel) != 0) {
      detail::byte_level_decode(piece, pending_raw_bytes);
    } else if (!raw_append &&
               (dflags & detail::decode_flags::kByteFallback) != 0 &&
               (entry.flags & detail::token_flags::kByteFallback) != 0) {
      if (const auto b = detail::parse_byte_fallback_token(piece)) {
        pending_raw_bytes.push_back(static_cast<char>(*b));
      } else {
        pending_raw_bytes.append(piece.data(), piece.size());
      }
    } else if (!raw_append &&
               (dflags & detail::decode_flags::kReplaceMetaspace) != 0) {
      std::size_t pos = 0;
      const std::size_t start_size = pending_raw_bytes.size();
      while (pos < piece.size()) {
        const std::size_t found = piece.find(detail::kMetaspace, pos);
        if (found == std::string_view::npos) {
          const auto rem = piece.substr(pos);
          pending_raw_bytes.append(rem.data(), rem.size());
          break;
        }
        pending_raw_bytes.append(piece.data() + pos, found - pos);
        pending_raw_bytes.push_back(' ');
        pos = found + detail::kMetaspace.size();
      }
      if (!emitted_any_non_special &&
          (dflags & detail::decode_flags::kStripLeadingSpace) != 0 &&
          pending_raw_bytes.size() > start_size &&
          pending_raw_bytes[start_size] == ' ') {
        pending_raw_bytes.erase(start_size, 1);
      }
    } else {
      pending_raw_bytes.append(piece.data(), piece.size());
    }
    if (!is_special) {
      emitted_any_non_special = true;
    }

    if (auto ok = consume_utf8(pending_raw_bytes, pending_stop_text,
                               incomplete_tail_policy);
        !ok) {
      return std::unexpected(ok.error());
    }

    CoreStep core;
    if (active_stop_count > 0 && !pending_stop_text.empty()) {
      std::size_t best_pos = std::string::npos;
      std::size_t best_len = 0;
      std::optional<std::size_t> matched_idx;
      for (std::size_t i = 0; i < active_stop_count; ++i) {
        const std::string& stop = non_empty_stops[i];
        const std::size_t found = pending_stop_text.find(stop);
        if (found != std::string::npos) {
          if (found < best_pos ||
              (found == best_pos && stop.size() > best_len)) {
            best_pos = found;
            best_len = stop.size();
            matched_idx = i;
          }
        }
      }
      if (matched_idx.has_value()) {
        core.emit_len = best_pos;
        core.stopped_by_text = true;
        core.matched_stop_index = matched_idx;
      } else {
        const std::size_t hold = longest_stop_prefix_holdback(
            pending_stop_text, non_empty_stops, active_stop_count);
        core.emit_len = pending_stop_text.size() - hold;
      }
    } else if (!pending_stop_text.empty()) {
      core.emit_len = pending_stop_text.size();
    }
    return core;
  }

  void commit_core_step(const CoreStep& core) {
    if (core.stopped_by_text) {
      pending_stop_text.clear();
      pending_raw_bytes.clear();
      stopped = true;
    } else if (core.emit_len > 0) {
      if (core.emit_len == pending_stop_text.size()) {
        pending_stop_text.clear();
      } else {
        pending_stop_text.erase(0, core.emit_len);
      }
    }
  }
};

DecodeStream::DecodeStream(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

DecodeStream::DecodeStream(DecodeStream&&) noexcept = default;
DecodeStream& DecodeStream::operator=(DecodeStream&&) noexcept = default;
DecodeStream::~DecodeStream() = default;

Result<void> DecodeStream::reset(DecodeStreamOptions options) {
  if (state_ == nullptr || state_->tok == nullptr) {
    return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                 "decode stream is empty");
  }
  std::size_t non_empty_count = 0;
  for (const std::string_view s : options.stop_strings) {
    if (s.empty()) continue;
    if (s.size() > state_->max_stop_string_bytes) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "stop string length exceeds preallocated decode stream bound");
    }
    ++non_empty_count;
  }
  if (non_empty_count > state_->max_stop_strings) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "stop string count exceeds preallocated decode stream bound");
  }
  std::size_t idx = 0;
  for (const std::string_view s : options.stop_strings) {
    if (s.empty()) continue;
    state_->non_empty_stops[idx++].assign(s.data(), s.size());
  }
  state_->active_stop_count = idx;
  state_->skip_special_tokens = options.skip_special_tokens;
  state_->incomplete_tail_policy = options.incomplete_tail_policy;
  state_->pending_raw_bytes.clear();
  state_->pending_stop_text.clear();
  state_->emitted_any_non_special = false;
  state_->stopped = false;
  state_->finalized = false;
  return {};
}

Result<DecodeStep> DecodeStream::advance(std::uint32_t token_id,
                                         std::span<char> out_buf) {
  METALLM_DIAG_PHASE(kDecode);
  if (state_ == nullptr) {
    return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                 "decode stream is empty");
  }
  // O(1) rollback snapshot before decoding: `pending_raw_bytes` holds at most
  // 3 incomplete trailing UTF-8 bytes, and `decode_token_core` only appends to
  // `pending_stop_text` without erasing.
  std::array<char, 4> saved_raw{};
  const std::size_t saved_raw_len =
      std::min(state_->pending_raw_bytes.size(), saved_raw.size());
  if (saved_raw_len > 0) {
    std::memcpy(saved_raw.data(), state_->pending_raw_bytes.data(),
                saved_raw_len);
  }
  const std::size_t saved_stop_len = state_->pending_stop_text.size();
  const bool saved_emitted = state_->emitted_any_non_special;
  auto restore_state = [&]() {
    state_->pending_raw_bytes.assign(saved_raw.data(), saved_raw_len);
    state_->pending_stop_text.resize(saved_stop_len);
    state_->emitted_any_non_special = saved_emitted;
  };

  auto core = state_->decode_token_core(token_id);
  if (!core) {
    restore_state();
    return std::unexpected(core.error());
  }
  if (core->already_stopped) {
    return DecodeStep{.emitted_text = {},
                      .stopped_by_text = true,
                      .matched_stop_index = std::nullopt,
                      .matched_stop_string = {}};
  }
  if (core->skipped_special) {
    return DecodeStep{};
  }
  if (core->emit_len > out_buf.size()) {
    restore_state();
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "decoded output delta exceeds caller buffer capacity");
  }
  if (core->emit_len > 0) {
    std::memcpy(out_buf.data(), state_->pending_stop_text.data(),
                core->emit_len);
  }
  DecodeStep step;
  step.emitted_text = std::string_view(out_buf.data(), core->emit_len);
  step.stopped_by_text = core->stopped_by_text;
  step.matched_stop_index = core->matched_stop_index;
  if (core->matched_stop_index.has_value()) {
    step.matched_stop_string =
        state_->non_empty_stops[*core->matched_stop_index];
  }
  state_->commit_core_step(*core);
  return step;
}

Result<std::size_t> DecodeStream::finalize(TerminationReason reason,
                                           std::span<char> out_buf) {
  METALLM_DIAG_PHASE(kDecode);
  if (state_ == nullptr) {
    return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                 "decode stream is empty");
  }
  if (state_->finalized) {
    return std::size_t{0};
  }

  if (reason == TerminationReason::kCancelled ||
      reason == TerminationReason::kError) {
    state_->pending_raw_bytes.clear();
    state_->pending_stop_text.clear();
    state_->finalized = true;
    return std::size_t{0};
  }

  const bool has_incomplete_utf8 = !state_->pending_raw_bytes.empty();
  if (has_incomplete_utf8 &&
      state_->incomplete_tail_policy == InvalidUtf8Policy::kError) {
    state_->pending_raw_bytes.clear();
    state_->finalized = true;
    return internal::fail_static(
        kStage, ErrorCode::kMalformed,
        "incomplete trailing UTF-8 sequence at stream end");
  }

  const std::size_t stop_len = state_->pending_stop_text.size();
  const std::size_t tail_len =
      stop_len + (has_incomplete_utf8 ? kReplacementChar.size() : 0);
  // Check capacity before mutating stream state or setting `finalized` so a
  // kLimitExceeded flush remains retryable with a larger buffer.
  if (tail_len > out_buf.size()) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "finalized decode tail exceeds caller buffer capacity");
  }
  if (stop_len > 0) {
    std::memcpy(out_buf.data(), state_->pending_stop_text.data(), stop_len);
  }
  if (has_incomplete_utf8) {
    std::memcpy(out_buf.data() + stop_len, kReplacementChar.data(),
                kReplacementChar.size());
  }
  state_->pending_raw_bytes.clear();
  state_->pending_stop_text.clear();
  state_->finalized = true;
  return tail_len;
}

bool DecodeStream::finalized() const {
  return state_ == nullptr || state_->finalized;
}

std::unique_ptr<DecodeStream> PreparedTokenizer::create_decode_stream(
    DecodeStreamConfig config) const {
  auto st = std::make_unique<DecodeStream::State>();
  st->owner = shared_from_this();
  st->tok = state_.get();
  st->max_stop_strings = config.max_stop_strings;
  st->max_stop_string_bytes = config.max_stop_string_bytes;
  st->non_empty_stops.resize(config.max_stop_strings);
  for (std::string& s : st->non_empty_stops) {
    s.reserve(config.max_stop_string_bytes);
  }
  st->active_stop_count = 0;
  st->pending_raw_bytes.reserve(1024);
  st->pending_stop_text.reserve(config.max_stop_string_bytes + 1024);
  return std::make_unique<DecodeStream>(std::move(st));
}

Result<std::size_t> PreparedTokenizer::decode_all(
    std::span<const std::uint32_t> token_ids, std::span<char> out_text,
    bool skip_special_tokens) const {
  METALLM_DIAG_PHASE(kDecode);
  const auto& tok = *state_;
  const std::uint32_t dflags = tok.header.decode_flags;
  BatchUtf8Sink sink{.out = out_text};
  bool emitted_any_non_special = false;

  for (const std::uint32_t token_id : token_ids) {
    if (token_id >= tok.tokens.size()) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "token ID " + std::to_string(token_id) +
                                " exceeds defined vocabulary size " +
                                std::to_string(tok.tokens.size()));
    }
    const auto& entry = tok.tokens[token_id];
    if ((entry.flags & detail::token_flags::kUnused) != 0) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "token ID " + std::to_string(token_id) +
                                " is undefined in vocabulary");
    }
    const bool is_special = (entry.flags & detail::token_flags::kSpecial) != 0;
    if (skip_special_tokens && is_special) {
      continue;
    }

    const std::string_view piece = tok.token_string(token_id);
    const bool raw_append = is_special ||
                            (entry.flags & detail::token_flags::kAdded) != 0 ||
                            (dflags & detail::decode_flags::kRawBytes) != 0;
    if (!raw_append && (dflags & detail::decode_flags::kByteLevel) != 0) {
      detail::byte_level_decode(piece, sink);
    } else if (!raw_append &&
               (dflags & detail::decode_flags::kByteFallback) != 0 &&
               (entry.flags & detail::token_flags::kByteFallback) != 0) {
      if (const auto b = detail::parse_byte_fallback_token(piece)) {
        sink.push_back(static_cast<char>(*b));
      } else {
        sink.append(piece);
      }
    } else if (!raw_append &&
               (dflags & detail::decode_flags::kReplaceMetaspace) != 0) {
      bool strip_first_space =
          !emitted_any_non_special &&
          (dflags & detail::decode_flags::kStripLeadingSpace) != 0;
      std::size_t pos = 0;
      while (pos < piece.size()) {
        const std::size_t found = piece.find(detail::kMetaspace, pos);
        if (found == std::string_view::npos) {
          std::string_view rem = piece.substr(pos);
          if (strip_first_space && !rem.empty() && rem.front() == ' ') {
            rem.remove_prefix(1);
          }
          sink.append(rem);
          break;
        }
        std::string_view seg = piece.substr(pos, found - pos);
        if (strip_first_space && !seg.empty()) {
          if (seg.front() == ' ') seg.remove_prefix(1);
          strip_first_space = false;
        }
        sink.append(seg);
        if (strip_first_space) {
          strip_first_space = false;  // Leading metaspace becomes stripped ' '.
        } else {
          sink.push_back(' ');
        }
        pos = found + detail::kMetaspace.size();
      }
    } else {
      sink.append(piece);
    }
    if (!is_special) {
      emitted_any_non_special = true;
    }
    if (sink.overflow) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "decoded text exceeds caller buffer capacity");
    }
  }

  sink.finalize();
  if (sink.overflow) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "decoded text exceeds caller buffer capacity");
  }
  return sink.written;
}

}  // namespace metallm::tokenizer
