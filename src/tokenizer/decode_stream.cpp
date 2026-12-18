#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
// non-empty string in `stops`.
std::size_t longest_stop_prefix_holdback(
    std::string_view text, const std::vector<std::string>& stops) noexcept {
  std::size_t hold = 0;
  for (const std::string& stop : stops) {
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

}  // namespace

struct DecodeStream::State {
  std::shared_ptr<const PreparedTokenizer> owner;
  const PreparedTokenizer::State* tok = nullptr;
  DecodeStreamOptions options;
  std::vector<std::string> non_empty_stops;
  std::string pending_raw_bytes;
  std::string pending_stop_text;
  std::string output_queue;
  bool emitted_any_non_special = false;
  bool stopped = false;
  bool finalized = false;
};

DecodeStream::DecodeStream(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

DecodeStream::DecodeStream(DecodeStream&&) noexcept = default;
DecodeStream& DecodeStream::operator=(DecodeStream&&) noexcept = default;
DecodeStream::~DecodeStream() = default;

Result<DecodeStep> DecodeStream::advance(std::uint32_t token_id) {
  if (state_ == nullptr || state_->tok == nullptr) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "decode stream is empty");
  }
  if (state_->finalized) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "cannot advance a finalized decode stream");
  }
  if (state_->stopped) {
    return DecodeStep{.emitted_text = {},
                      .stopped_by_text = true,
                      .matched_stop_string = std::nullopt};
  }
  const auto& tok = *state_->tok;
  if (token_id >= tok.tokens.size()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "token ID " + std::to_string(token_id) +
                              " exceeds defined vocabulary size " +
                              std::to_string(tok.tokens.size()));
  }
  const auto& entry = tok.tokens[token_id];
  if ((entry.flags & detail::token_flags::kUnused) != 0) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "token ID " + std::to_string(token_id) + " is undefined in vocabulary");
  }
  const bool is_special = (entry.flags & detail::token_flags::kSpecial) != 0;
  if (state_->options.skip_special_tokens && is_special) {
    return DecodeStep{};
  }

  const std::string_view piece = tok.token_string(token_id);
  const std::uint32_t dflags = tok.header.decode_flags;

  // Append token's decoded raw bytes into pending_raw_bytes.
  if (is_special || (entry.flags & detail::token_flags::kAdded) != 0 ||
      (dflags & detail::decode_flags::kRawBytes) != 0) {
    state_->pending_raw_bytes.append(piece);
  } else if ((dflags & detail::decode_flags::kByteLevel) != 0) {
    detail::byte_level_decode(piece, state_->pending_raw_bytes);
  } else if ((dflags & detail::decode_flags::kByteFallback) != 0 &&
             (entry.flags & detail::token_flags::kByteFallback) != 0) {
    if (const auto b = detail::parse_byte_fallback_token(piece)) {
      state_->pending_raw_bytes.push_back(static_cast<char>(*b));
    } else {
      state_->pending_raw_bytes.append(piece);
    }
  } else if ((dflags & detail::decode_flags::kReplaceMetaspace) != 0) {
    std::size_t pos = 0;
    const std::size_t start_size = state_->pending_raw_bytes.size();
    while (pos < piece.size()) {
      const std::size_t found = piece.find(detail::kMetaspace, pos);
      if (found == std::string_view::npos) {
        state_->pending_raw_bytes.append(piece.substr(pos));
        break;
      }
      state_->pending_raw_bytes.append(piece.substr(pos, found - pos));
      state_->pending_raw_bytes.push_back(' ');
      pos = found + detail::kMetaspace.size();
    }
    if (!state_->emitted_any_non_special &&
        (dflags & detail::decode_flags::kStripLeadingSpace) != 0 &&
        state_->pending_raw_bytes.size() > start_size &&
        state_->pending_raw_bytes[start_size] == ' ') {
      state_->pending_raw_bytes.erase(start_size, 1);
    }
  } else {
    state_->pending_raw_bytes.append(piece.data(), piece.size());
  }
  if (!is_special) {
    state_->emitted_any_non_special = true;
  }

  // Resolve complete UTF-8 sequences into pending_stop_text.
  if (auto ok =
          consume_utf8(state_->pending_raw_bytes, state_->pending_stop_text,
                       state_->options.incomplete_tail_policy);
      !ok) {
    return std::unexpected(ok.error());
  }

  DecodeStep step;
  if (!state_->non_empty_stops.empty() && !state_->pending_stop_text.empty()) {
    // Search for earliest matching stop string (longest on tie).
    std::size_t best_pos = std::string::npos;
    std::size_t best_len = 0;
    const std::string* matched = nullptr;
    for (const std::string& stop : state_->non_empty_stops) {
      const std::size_t found = state_->pending_stop_text.find(stop);
      if (found != std::string::npos) {
        if (found < best_pos || (found == best_pos && stop.size() > best_len)) {
          best_pos = found;
          best_len = stop.size();
          matched = &stop;
        }
      }
    }
    if (matched != nullptr) {
      step.emitted_text = state_->pending_stop_text.substr(0, best_pos);
      step.stopped_by_text = true;
      step.matched_stop_string = *matched;
      state_->pending_stop_text.clear();
      state_->pending_raw_bytes.clear();
      state_->stopped = true;
    } else {
      const std::size_t hold = longest_stop_prefix_holdback(
          state_->pending_stop_text, state_->non_empty_stops);
      const std::size_t emit_len = state_->pending_stop_text.size() - hold;
      if (emit_len > 0) {
        step.emitted_text = state_->pending_stop_text.substr(0, emit_len);
        state_->pending_stop_text.erase(0, emit_len);
      }
    }
  } else if (!state_->pending_stop_text.empty()) {
    step.emitted_text = std::move(state_->pending_stop_text);
    state_->pending_stop_text.clear();
  }

  if (!step.emitted_text.empty()) {
    if (state_->options.max_buffered_output_bytes > 0 &&
        state_->output_queue.size() + step.emitted_text.size() >
            state_->options.max_buffered_output_bytes) {
      return internal::fail(
          kStage, ErrorCode::kLimitExceeded,
          "decode stream output buffer limit (" +
              std::to_string(state_->options.max_buffered_output_bytes) +
              " bytes) exceeded");
    }
    state_->output_queue.append(step.emitted_text);
  }
  return step;
}

Result<std::string> DecodeStream::finalize(TerminationReason reason) {
  if (state_ == nullptr) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "decode stream is empty");
  }
  if (state_->finalized) {
    return std::string{};
  }
  state_->finalized = true;

  if (reason == TerminationReason::kCancelled ||
      reason == TerminationReason::kError) {
    state_->pending_raw_bytes.clear();
    state_->pending_stop_text.clear();
    return std::string{};
  }

  std::string flushed;
  if (!state_->pending_raw_bytes.empty()) {
    if (state_->options.incomplete_tail_policy == InvalidUtf8Policy::kError) {
      state_->pending_raw_bytes.clear();
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "incomplete trailing UTF-8 sequence at stream end");
    }
    // Emit one U+FFFD replacement per incomplete trailing UTF-8 sequence.
    state_->pending_stop_text.append(kReplacementChar);
    state_->pending_raw_bytes.clear();
  }
  if (!state_->pending_stop_text.empty()) {
    flushed = std::move(state_->pending_stop_text);
    state_->pending_stop_text.clear();
  }
  if (!flushed.empty()) {
    if (state_->options.max_buffered_output_bytes > 0 &&
        state_->output_queue.size() + flushed.size() >
            state_->options.max_buffered_output_bytes) {
      return internal::fail(kStage, ErrorCode::kLimitExceeded,
                            "decode stream output buffer limit exceeded");
    }
    state_->output_queue.append(flushed);
  }
  return flushed;
}

std::string DecodeStream::drain_output() {
  if (state_ == nullptr) {
    return {};
  }
  std::string out = std::move(state_->output_queue);
  state_->output_queue.clear();
  return out;
}

std::size_t DecodeStream::buffered_output_bytes() const {
  return state_ == nullptr ? 0 : state_->output_queue.size();
}

bool DecodeStream::finalized() const {
  return state_ == nullptr || state_->finalized;
}

std::unique_ptr<DecodeStream> PreparedTokenizer::create_decode_stream(
    DecodeStreamOptions options) const {
  auto st = std::make_unique<DecodeStream::State>();
  st->owner = shared_from_this();
  st->tok = state_.get();
  for (const std::string& s : options.stop_strings) {
    if (!s.empty()) {
      st->non_empty_stops.push_back(s);
    }
  }
  st->options = std::move(options);
  return std::make_unique<DecodeStream>(std::move(st));
}

Result<std::string> PreparedTokenizer::decode_all(
    std::span<const std::uint32_t> token_ids, bool skip_special_tokens) const {
  DecodeStreamOptions opts;
  opts.skip_special_tokens = skip_special_tokens;
  opts.max_buffered_output_bytes = 0;  // Batch decode drains incrementally.
  auto stream = create_decode_stream(std::move(opts));
  std::string out;
  out.reserve(token_ids.size() * 4);
  for (const std::uint32_t id : token_ids) {
    auto step = stream->advance(id);
    if (!step) {
      return std::unexpected(step.error());
    }
    out.append(step->emitted_text);
  }
  auto tail = stream->finalize(TerminationReason::kEosToken);
  if (!tail) {
    return std::unexpected(tail.error());
  }
  out.append(*tail);
  return out;
}

}  // namespace metallm::tokenizer
