#include <xlocale.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "tokenizer/binary_format.hpp"
#include "tokenizer/prompt_append.hpp"
#include "tokenizer/tokenizer_internal.hpp"

namespace metallm::tokenizer {

namespace {

constexpr Stage kStage = Stage::kTokenization;

struct TextPiece {
  explicit TextPiece(std::pmr::memory_resource* mr) : text(mr) {}
  TextPiece(std::pmr::string t, bool special)
      : text(std::move(t)), allow_special(special) {}
  std::pmr::string text;
  bool allow_special = false;
};

struct PlannedSegment {
  explicit PlannedSegment(std::pmr::memory_resource* mr) : pieces(mr) {}
  std::size_t message_start = PromptSegment::kSyntheticIndex;
  std::size_t message_end = PromptSegment::kSyntheticIndex;
  std::uint64_t fingerprint = 0;
  std::pmr::vector<TextPiece> pieces;
};

// Zero-copy logical concatenation of committed + appended messages.
struct MessageView {
  std::span<const PromptMessage> head;
  std::span<const PromptMessage> tail;

  std::size_t size() const noexcept { return head.size() + tail.size(); }
  bool empty() const noexcept { return size() == 0; }
  const PromptMessage& operator[](std::size_t idx) const noexcept {
    return idx < head.size() ? head[idx] : tail[idx - head.size()];
  }
};

void hash_mix(std::uint64_t& h, std::uint64_t v) noexcept {
  h ^= detail::mix64(v + 0x9e3779b97f4a7c15ULL);
  h *= 1099511628211ULL;
}

void hash_str(std::uint64_t& h, std::string_view s) noexcept {
  hash_mix(h, s.size());
  hash_mix(h, detail::hash_bytes(s));
}

std::string_view trim_ws(std::string_view s) noexcept {
  auto is_ws = [](char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
  };
  while (!s.empty() && is_ws(s.front())) {
    s.remove_prefix(1);
  }
  while (!s.empty() && is_ws(s.back())) {
    s.remove_suffix(1);
  }
  return s;
}

std::pmr::string to_upper_ascii(std::string_view s,
                                std::pmr::memory_resource* mr) {
  std::pmr::string out(s.data(), s.size(), mr);
  for (char& c : out) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string_view role_name(MessageRole role) noexcept {
  switch (role) {
    case MessageRole::kSystem:
      return "system";
    case MessageRole::kDeveloper:
      return "developer";
    case MessageRole::kUser:
      return "user";
    case MessageRole::kAssistant:
      return "assistant";
    case MessageRole::kTool:
      return "tool";
  }
  return "user";
}

void add_piece(std::pmr::vector<TextPiece>& pieces, std::string_view text,
               bool allow_special) {
  if (text.empty()) {
    return;
  }
  if (!pieces.empty() && pieces.back().allow_special == allow_special) {
    pieces.back().text.append(text.data(), text.size());
  } else {
    auto* mr = pieces.get_allocator().resource();
    std::pmr::string copy(text.data(), text.size(), mr);
    pieces.emplace_back(std::move(copy), allow_special);
  }
}

void add_control(std::pmr::vector<TextPiece>& pieces, std::string_view token) {
  add_piece(pieces, token, true);
}

void add_ordinary(std::pmr::vector<TextPiece>& pieces, std::string_view text) {
  add_piece(pieces, text, false);
}

// Emits a static template literal by isolating registered special tokens with
// allow_special=true while keeping all adjacent ordinary text coalesced under
// allow_special=false.
void add_template_literal(const PreparedTokenizer::State& state,
                          std::pmr::vector<TextPiece>& pieces,
                          std::string_view text) {
  if (text.empty()) {
    return;
  }
  std::size_t pos = 0;
  std::size_t ord_start = 0;
  while (pos < text.size()) {
    const unsigned char first = static_cast<unsigned char>(text[pos]);
    bool matched = false;
    if (state.added_first_byte[first]) {
      const std::string_view rem = text.substr(pos);
      for (const auto& entry : state.all_added_sorted) {
        if ((entry.flags & detail::token_flags::kSpecial) == 0) {
          continue;
        }
        if (rem.starts_with(entry.text)) {
          if (pos > ord_start) {
            add_ordinary(pieces, text.substr(ord_start, pos - ord_start));
          }
          add_control(pieces, entry.text);
          pos += entry.text.size();
          ord_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      ++pos;
    }
  }
  if (pos > ord_start) {
    add_ordinary(pieces, text.substr(ord_start, pos - ord_start));
  }
}

std::uint64_t fingerprint_pieces(
    std::uint64_t seed, const std::pmr::vector<TextPiece>& pieces) noexcept {
  std::uint64_t h = seed;
  for (const auto& p : pieces) {
    hash_mix(h, p.allow_special ? 1ULL : 0ULL);
    hash_str(h, p.text);
  }
  return h;
}

// --- Scratch-backed (PMR) RFC 8259 JSON parser & compact serializer --------
// Allocates exclusively from the caller's ScratchBudget memory_resource (zero
// general-purpose heap allocations during tool schema and argument formatting).

struct PmrJsonValue {
  enum class Kind : std::uint8_t {
    kNull,
    kBool,
    kInteger,
    kUnsigned,
    kDouble,
    kString,
    kArray,
    kObject,
  };
  using Member = std::pair<std::pmr::string, PmrJsonValue>;

  explicit PmrJsonValue(std::pmr::memory_resource* mr)
      : string(mr), items(mr), members(mr) {}

  Kind kind = Kind::kNull;
  bool boolean = false;
  std::int64_t integer = 0;
  std::uint64_t unsigned_integer = 0;
  double number = 0.0;
  std::pmr::string string;
  std::pmr::vector<PmrJsonValue> items;
  std::pmr::vector<Member> members;

  bool is_object() const noexcept { return kind == Kind::kObject; }
  bool is_array() const noexcept { return kind == Kind::kArray; }
  bool is_string() const noexcept { return kind == Kind::kString; }

  const PmrJsonValue* find(std::string_view key) const noexcept {
    if (kind != Kind::kObject) {
      return nullptr;
    }
    for (const auto& [name, value] : members) {
      if (name == key) {
        return &value;
      }
    }
    return nullptr;
  }

  std::string_view as_string_view() const noexcept { return string; }
};

class PmrJsonParser {
 public:
  PmrJsonParser(std::string_view text, std::pmr::memory_resource* mr,
                std::string_view file)
      : text_(text), mr_(mr), file_(file) {}

  Result<PmrJsonValue> parse() {
    constexpr std::uint32_t kMaxDepth = 64;
    constexpr std::uint64_t kMaxValues = 1U << 20U;
    PmrJsonValue root(mr_);
    std::pmr::vector<PmrJsonValue*> frames(mr_);
    PmrJsonValue* target = &root;
    std::uint64_t values = 0;

    while (true) {
      skip_ws();
      if (at_end()) {
        return error("unexpected end of input");
      }
      if (++values > kMaxValues) {
        return limit("value count exceeds limit");
      }
      const char c = peek();
      bool opened = false;
      if (c == '{' || c == '[') {
        if (frames.size() >= kMaxDepth) {
          return limit("nesting exceeds depth limit");
        }
        ++pos_;
        target->kind =
            c == '{' ? PmrJsonValue::Kind::kObject : PmrJsonValue::Kind::kArray;
        frames.push_back(target);
        skip_ws();
        const char close = c == '{' ? '}' : ']';
        if (!at_end() && peek() == close) {
          ++pos_;
          frames.pop_back();
        } else if (c == '{') {
          auto member = open_member(*frames.back());
          if (!member) {
            return std::unexpected(member.error());
          }
          target = *member;
          opened = true;
        } else {
          target = &target->items.emplace_back(mr_);
          opened = true;
        }
      } else if (c == '"') {
        if (auto ok = parse_string_into(target->string); !ok) {
          return std::unexpected(ok.error());
        }
        target->kind = PmrJsonValue::Kind::kString;
      } else if (c == 't' || c == 'f') {
        const bool flag = (c == 't');
        if (auto ok = parse_literal(flag ? "true" : "false"); !ok) {
          return std::unexpected(ok.error());
        }
        target->kind = PmrJsonValue::Kind::kBool;
        target->boolean = flag;
      } else if (c == 'n') {
        if (auto ok = parse_literal("null"); !ok) {
          return std::unexpected(ok.error());
        }
        target->kind = PmrJsonValue::Kind::kNull;
      } else {
        if (auto ok = parse_number(*target); !ok) {
          return std::unexpected(ok.error());
        }
      }
      if (opened) {
        continue;
      }

      bool next_value = false;
      while (!next_value) {
        skip_ws();
        if (frames.empty()) {
          if (!at_end()) {
            return error("trailing characters");
          }
          return root;
        }
        if (at_end()) {
          return error("unexpected end of input");
        }
        PmrJsonValue* container = frames.back();
        const bool object = container->is_object();
        const char d = peek();
        if (d == ',') {
          ++pos_;
          if (object) {
            auto member = open_member(*container);
            if (!member) {
              return std::unexpected(member.error());
            }
            target = *member;
          } else {
            target = &container->items.emplace_back(mr_);
          }
          next_value = true;
        } else if (d == (object ? '}' : ']')) {
          ++pos_;
          frames.pop_back();
        } else {
          return error(object ? "expected ',' or '}'" : "expected ',' or ']'");
        }
      }
    }
  }

 private:
  std::unexpected<Error> error(std::string detail) const {
    return internal::fail(
        kStage, ErrorCode::kMalformed,
        "JSON " + std::move(detail) + " at byte " + std::to_string(pos_),
        std::string(file_));
  }
  std::unexpected<Error> limit(std::string detail) const {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "JSON " + std::move(detail), std::string(file_));
  }

  void skip_ws() noexcept {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
        return;
      }
      ++pos_;
    }
  }
  bool at_end() const noexcept { return pos_ >= text_.size(); }
  char peek() const noexcept { return text_[pos_]; }

  Result<void> parse_literal(std::string_view word) {
    if (text_.substr(pos_, word.size()) != word) {
      return error("invalid literal");
    }
    pos_ += word.size();
    return {};
  }

  Result<std::uint32_t> parse_hex4() {
    if (text_.size() - pos_ < 4) {
      return error("truncated \\u escape");
    }
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_++];
      value <<= 4U;
      if (c >= '0' && c <= '9') {
        value |= static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<std::uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<std::uint32_t>(c - 'A' + 10);
      } else {
        return error("invalid \\u escape");
      }
    }
    return value;
  }

  Result<void> append_utf8(std::pmr::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      return error("code point out of range");
    }
    return {};
  }

  static std::size_t utf8_sequence(std::string_view text,
                                   std::size_t p) noexcept {
    const auto byte = [&](std::size_t i) {
      return static_cast<unsigned char>(text[i]);
    };
    const unsigned char lead = byte(p);
    std::size_t length = 0;
    std::uint32_t min = 0;
    std::uint32_t cp = 0;
    if (lead >= 0xC2 && lead <= 0xDF) {
      length = 2;
      min = 0x80;
      cp = lead & 0x1FU;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      length = 3;
      min = 0x800;
      cp = lead & 0x0FU;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      length = 4;
      min = 0x10000;
      cp = lead & 0x07U;
    } else {
      return 0;
    }
    if (text.size() - p < length) {
      return 0;
    }
    for (std::size_t i = 1; i < length; ++i) {
      const unsigned char next = byte(p + i);
      if ((next & 0xC0U) != 0x80U) {
        return 0;
      }
      cp = (cp << 6U) | (next & 0x3FU);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      return 0;
    }
    return length;
  }

  Result<void> parse_string_into(std::pmr::string& out) {
    if (at_end() || peek() != '"') {
      return error("expected string");
    }
    ++pos_;
    out.clear();
    while (true) {
      if (at_end()) {
        return error("unterminated string");
      }
      const auto c = static_cast<unsigned char>(text_[pos_]);
      if (c == '"') {
        ++pos_;
        return {};
      }
      if (c < 0x20) {
        return error("control character in string");
      }
      if (c == '\\') {
        ++pos_;
        if (at_end()) {
          return error("unterminated escape");
        }
        const char e = text_[pos_++];
        switch (e) {
          case '"':
            out.push_back('"');
            break;
          case '\\':
            out.push_back('\\');
            break;
          case '/':
            out.push_back('/');
            break;
          case 'b':
            out.push_back('\b');
            break;
          case 'f':
            out.push_back('\f');
            break;
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
          case 'u': {
            auto high = parse_hex4();
            if (!high) {
              return std::unexpected(high.error());
            }
            std::uint32_t cp = *high;
            if (cp >= 0xDC00 && cp <= 0xDFFF) {
              return error("unpaired low surrogate");
            }
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              if (text_.substr(pos_, 2) != "\\u") {
                return error("unpaired high surrogate");
              }
              pos_ += 2;
              auto low = parse_hex4();
              if (!low) {
                return std::unexpected(low.error());
              }
              if (*low < 0xDC00 || *low > 0xDFFF) {
                return error("invalid low surrogate");
              }
              cp = 0x10000 + ((cp - 0xD800) << 10U) + (*low - 0xDC00);
            }
            if (auto appended = append_utf8(out, cp); !appended) {
              return std::unexpected(appended.error());
            }
            break;
          }
          default:
            return error("invalid escape");
        }
        continue;
      }
      if (c < 0x80) {
        out.push_back(static_cast<char>(c));
        ++pos_;
        continue;
      }
      const std::size_t length = utf8_sequence(text_, pos_);
      if (length == 0) {
        return error("invalid UTF-8");
      }
      out.append(text_.data() + pos_, length);
      pos_ += length;
    }
  }

  Result<void> parse_number(PmrJsonValue& target) {
    const std::size_t start = pos_;
    const auto digit = [&] {
      return !at_end() && peek() >= '0' && peek() <= '9';
    };
    bool negative = false;
    if (!at_end() && peek() == '-') {
      negative = true;
      ++pos_;
    }
    if (!digit()) {
      return error("invalid number");
    }
    if (peek() == '0') {
      ++pos_;
      if (digit()) {
        return error("leading zero in number");
      }
    } else {
      while (digit()) {
        ++pos_;
      }
    }
    bool integral = true;
    if (!at_end() && peek() == '.') {
      integral = false;
      ++pos_;
      if (!digit()) {
        return error("invalid fraction");
      }
      while (digit()) {
        ++pos_;
      }
    }
    if (!at_end() && (peek() == 'e' || peek() == 'E')) {
      integral = false;
      ++pos_;
      if (!at_end() && (peek() == '+' || peek() == '-')) {
        ++pos_;
      }
      if (!digit()) {
        return error("invalid exponent");
      }
      while (digit()) {
        ++pos_;
      }
    }
    const char* first = text_.data() + start;
    const char* last = text_.data() + pos_;
    if (integral) {
      if (negative) {
        std::int64_t value = 0;
        const auto [ptr, ec] = std::from_chars(first, last, value);
        if (ec == std::errc() && ptr == last) {
          target.kind = PmrJsonValue::Kind::kInteger;
          target.integer = value;
          return {};
        }
      } else {
        std::uint64_t value = 0;
        const auto [ptr, ec] = std::from_chars(first, last, value);
        if (ec == std::errc() && ptr == last) {
          target.kind = PmrJsonValue::Kind::kUnsigned;
          target.unsigned_integer = value;
          return {};
        }
      }
    }
    // macOS xlocale(3): passing nullptr to strtod_l uses the built-in static
    // C locale with zero heap allocation.
    const std::size_t len = static_cast<std::size_t>(last - first);
    char stack_buf[128];
    std::pmr::string scratch_buf(mr_);
    const char* cstr = nullptr;
    if (len < sizeof(stack_buf)) {
      std::memcpy(stack_buf, first, len);
      stack_buf[len] = '\0';
      cstr = stack_buf;
    } else {
      scratch_buf.assign(first, len);
      cstr = scratch_buf.c_str();
    }
    char* end = nullptr;
    const double value = strtod_l(cstr, &end, nullptr);
    if (end != cstr + len || !std::isfinite(value)) {
      return error("number out of range");
    }
    target.kind = PmrJsonValue::Kind::kDouble;
    target.number = value;
    return {};
  }

  Result<PmrJsonValue*> open_member(PmrJsonValue& obj) {
    skip_ws();
    std::pmr::string key(mr_);
    if (auto ok = parse_string_into(key); !ok) {
      return std::unexpected(ok.error());
    }
    for (const auto& [existing, _] : obj.members) {
      if (existing == key) {
        return error("duplicate object key");
      }
    }
    skip_ws();
    if (at_end() || peek() != ':') {
      return error("expected ':'");
    }
    ++pos_;
    auto& member = obj.members.emplace_back(std::move(key), PmrJsonValue(mr_));
    return &member.second;
  }

  std::string_view text_;
  std::pmr::memory_resource* mr_;
  std::string_view file_;
  std::size_t pos_ = 0;
};

Result<PmrJsonValue> parse_pmr_json(std::string_view text,
                                    std::pmr::memory_resource* mr,
                                    std::string_view file) {
  return PmrJsonParser(text, mr, file).parse();
}

void write_pmr_json_string(std::pmr::string& out, std::string_view text) {
  out.push_back('"');
  for (const char c : text) {
    const auto u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (u < 0x20) {
      static constexpr char kDigits[] = "0123456789abcdef";
      out.append("\\u00", 4);
      out.push_back(kDigits[u >> 4U]);
      out.push_back(kDigits[u & 0x0FU]);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
}

void write_pmr_json_value(std::pmr::string& out, const PmrJsonValue& value) {
  switch (value.kind) {
    case PmrJsonValue::Kind::kNull:
      out.append("null", 4);
      break;
    case PmrJsonValue::Kind::kBool:
      if (value.boolean) {
        out.append("true", 4);
      } else {
        out.append("false", 5);
      }
      break;
    case PmrJsonValue::Kind::kInteger: {
      char buf[32];
      const auto [ptr, ec] =
          std::to_chars(buf, buf + sizeof(buf), value.integer);
      if (ec == std::errc()) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
      }
      break;
    }
    case PmrJsonValue::Kind::kUnsigned: {
      char buf[32];
      const auto [ptr, ec] =
          std::to_chars(buf, buf + sizeof(buf), value.unsigned_integer);
      if (ec == std::errc()) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
      }
      break;
    }
    case PmrJsonValue::Kind::kDouble: {
      char buf[64];
      const auto [ptr, ec] =
          std::to_chars(buf, buf + sizeof(buf), value.number);
      if (ec == std::errc()) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
      }
      break;
    }
    case PmrJsonValue::Kind::kString:
      write_pmr_json_string(out, value.string);
      break;
    case PmrJsonValue::Kind::kArray: {
      out.push_back('[');
      for (std::size_t k = 0; k < value.items.size(); ++k) {
        if (k > 0) {
          out.push_back(',');
        }
        write_pmr_json_value(out, value.items[k]);
      }
      out.push_back(']');
      break;
    }
    case PmrJsonValue::Kind::kObject: {
      out.push_back('{');
      for (std::size_t k = 0; k < value.members.size(); ++k) {
        if (k > 0) {
          out.push_back(',');
        }
        write_pmr_json_string(out, value.members[k].first);
        out.push_back(':');
        write_pmr_json_value(out, value.members[k].second);
      }
      out.push_back('}');
      break;
    }
  }
}

void append_tool_json(std::pmr::vector<TextPiece>& pieces,
                      const ToolDefinition& tool,
                      std::pmr::memory_resource* mr) {
  if (!tool.raw_json.empty()) {
    add_ordinary(pieces, tool.raw_json);
    return;
  }
  std::pmr::string out(mr);
  out.reserve(tool.name.size() + tool.description.size() +
              tool.parameters_json.size() + 64);
  out.append("{\"type\":\"function\",\"function\":{\"name\":");
  write_pmr_json_string(out, tool.name);
  if (!tool.description.empty()) {
    out.append(",\"description\":");
    write_pmr_json_string(out, tool.description);
  }
  if (!tool.parameters_json.empty()) {
    if (auto parsed = parse_pmr_json(tool.parameters_json, mr, "tool_schema")) {
      out.append(",\"parameters\":");
      write_pmr_json_value(out, *parsed);
    }
  }
  out.append("}}");
  add_ordinary(pieces, out);
}

bool is_qwen3_tool_response_user(const PromptMessage& msg) noexcept {
  return msg.role == MessageRole::kUser &&
         msg.content.starts_with("<tool_response>") &&
         msg.content.ends_with("</tool_response>");
}

// --- Qwen3 ChatML Formatter ------------------------------------------------

Result<void> plan_qwen3_range(const MessageView& messages, std::size_t from_msg,
                              bool emit_head, const PromptOptions& options,
                              bool default_thinking,
                              std::pmr::memory_resource* mr,
                              std::pmr::vector<PlannedSegment>& segs) {
  const bool enable_thinking =
      options.enable_thinking.value_or(default_thinking);

  const bool first_is_system =
      !messages.empty() && (messages[0].role == MessageRole::kSystem ||
                            messages[0].role == MessageRole::kDeveloper);
  std::size_t start_idx = from_msg;

  if (emit_head && (!options.tools.empty() || first_is_system)) {
    PlannedSegment sys(mr);
    sys.message_start = first_is_system ? 0 : PromptSegment::kSyntheticIndex;
    sys.message_end = first_is_system ? 1 : PromptSegment::kSyntheticIndex;
    add_control(sys.pieces, "<|im_start|>");
    add_ordinary(sys.pieces, "system\n");
    if (first_is_system) {
      add_ordinary(sys.pieces, messages[0].content);
      start_idx = std::max<std::size_t>(start_idx, 1);
    }
    if (!options.tools.empty()) {
      if (first_is_system) {
        add_ordinary(sys.pieces, "\n\n");
      }
      add_ordinary(
          sys.pieces,
          "# Tools\n\nYou may call one or more functions to assist with the "
          "user query.\n\nYou are provided with function signatures within "
          "<tools></tools> XML tags:\n<tools>");
      for (const auto& t : options.tools) {
        add_ordinary(sys.pieces, "\n");
        append_tool_json(sys.pieces, t, mr);
      }
      add_ordinary(
          sys.pieces,
          "\n</tools>\n\nFor each function call, return a json object with "
          "function name and arguments within <tool_call></tool_call> XML "
          "tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
          "<args-json-object>}\n</tool_call>");
    }
    add_control(sys.pieces, "<|im_end|>");
    add_ordinary(sys.pieces, "\n");
    sys.fingerprint = fingerprint_pieces(0x51330001ULL, sys.pieces);
    segs.push_back(std::move(sys));
  }

  // Find last non-tool-response user query index by scanning backwards from the
  // tail. When from_msg > 0 we know every message before from_msg is unaffected
  // and only need the last query index at or after (from_msg - 1).
  std::int64_t last_query_index =
      static_cast<std::int64_t>(messages.size()) - 1;
  bool found_multi_step_tool = false;
  const std::size_t scan_floor = from_msg > 0 ? from_msg - 1 : 0;
  for (std::size_t r = messages.size(); r > scan_floor; --r) {
    const std::size_t idx = r - 1;
    const auto& msg = messages[idx];
    if (msg.role == MessageRole::kUser && !is_qwen3_tool_response_user(msg)) {
      last_query_index = static_cast<std::int64_t>(idx);
      found_multi_step_tool = true;
      break;
    }
  }
  if (!found_multi_step_tool) {
    if (from_msg > 0) {
      // No non-tool-response user message in the suffix; the previous user
      // query lies strictly before from_msg, so every suffix assistant is > it.
      last_query_index = static_cast<std::int64_t>(from_msg) - 1;
    } else {
      last_query_index = static_cast<std::int64_t>(messages.size()) - 1;
    }
  }

  std::size_t i = start_idx;
  while (i < messages.size()) {
    const auto& msg = messages[i];
    if (msg.role == MessageRole::kTool) {
      const std::size_t group_start = i;
      PlannedSegment seg(mr);
      add_control(seg.pieces, "<|im_start|>");
      add_ordinary(seg.pieces, "user");
      while (i < messages.size() && messages[i].role == MessageRole::kTool) {
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "<tool_response>");
        add_ordinary(seg.pieces, "\n");
        add_ordinary(seg.pieces, messages[i].content);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "</tool_response>");
        ++i;
      }
      add_control(seg.pieces, "<|im_end|>");
      add_ordinary(seg.pieces, "\n");
      seg.message_start = group_start;
      seg.message_end = i;
      seg.fingerprint = fingerprint_pieces(0x51330002ULL, seg.pieces);
      segs.push_back(std::move(seg));
      continue;
    }

    PlannedSegment seg(mr);
    seg.message_start = i;
    seg.message_end = i + 1;
    if (msg.role == MessageRole::kUser || msg.role == MessageRole::kSystem ||
        msg.role == MessageRole::kDeveloper) {
      const std::string_view r = (msg.role == MessageRole::kDeveloper)
                                     ? "system"
                                     : role_name(msg.role);
      add_control(seg.pieces, "<|im_start|>");
      add_ordinary(seg.pieces, r);
      add_ordinary(seg.pieces, "\n");
      add_ordinary(seg.pieces, msg.content);
      add_control(seg.pieces, "<|im_end|>");
      add_ordinary(seg.pieces, "\n");
    } else if (msg.role == MessageRole::kAssistant) {
      std::string_view reasoning;
      std::string_view content = msg.content;
      if (msg.reasoning_content && !msg.reasoning_content->empty()) {
        reasoning = trim_ws(*msg.reasoning_content);
      } else if (const std::size_t close = content.find("</think>");
                 close != std::string_view::npos) {
        const std::string_view before = content.substr(0, close);
        if (const std::size_t open = before.find("<think>");
            open != std::string_view::npos) {
          reasoning = trim_ws(before.substr(open + 7));
        }
        content = trim_ws(content.substr(close + 8));
      }
      const bool keep_thinking =
          static_cast<std::int64_t>(i) > last_query_index ||
          (i + 1 == messages.size() && !options.add_generation_prompt);
      add_control(seg.pieces, "<|im_start|>");
      add_ordinary(seg.pieces, "assistant\n");
      if (keep_thinking && !reasoning.empty()) {
        add_control(seg.pieces, "<think>");
        add_ordinary(seg.pieces, "\n");
        add_ordinary(seg.pieces, reasoning);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "</think>");
        add_ordinary(seg.pieces, "\n\n");
        content = trim_ws(content);
      }
      add_ordinary(seg.pieces, content);
      for (std::size_t tc_i = 0; tc_i < msg.tool_calls.size(); ++tc_i) {
        const auto& tc = msg.tool_calls[tc_i];
        if ((tc_i == 0 && !content.empty()) || tc_i > 0) {
          add_ordinary(seg.pieces, "\n");
        }
        add_control(seg.pieces, "<tool_call>");
        add_ordinary(seg.pieces, "\n");
        add_ordinary(seg.pieces, "{\"name\": ");
        std::pmr::string escaped_name(mr);
        write_pmr_json_string(escaped_name, tc.name);
        add_ordinary(seg.pieces, escaped_name);
        add_ordinary(seg.pieces, ", \"arguments\": ");
        add_ordinary(seg.pieces,
                     tc.arguments_json.empty() ? "{}" : tc.arguments_json);
        add_ordinary(seg.pieces, "}\n");
        add_control(seg.pieces, "</tool_call>");
      }
      add_control(seg.pieces, "<|im_end|>");
      add_ordinary(seg.pieces, "\n");
    }
    seg.fingerprint = fingerprint_pieces(0x51330003ULL, seg.pieces);
    segs.push_back(std::move(seg));
    ++i;
  }

  if (options.add_generation_prompt) {
    PlannedSegment gen(mr);
    gen.message_start = PromptSegment::kSyntheticIndex;
    gen.message_end = PromptSegment::kSyntheticIndex;
    add_control(gen.pieces, "<|im_start|>");
    add_ordinary(gen.pieces, "assistant\n");
    if (!enable_thinking) {
      add_control(gen.pieces, "<think>");
      add_ordinary(gen.pieces, "\n\n");
      add_control(gen.pieces, "</think>");
      add_ordinary(gen.pieces, "\n\n");
    }
    gen.fingerprint = fingerprint_pieces(0x51330004ULL, gen.pieces);
    segs.push_back(std::move(gen));
  }
  return {};
}

// --- Qwen4 Protocol Formatter (native encoding_qwen4.py + compat Jinja) ----

Result<ReasoningEffort> normalize_qwen4_effort(
    std::optional<bool> enable_thinking, ReasoningEffort effort) {
  if (!enable_thinking.has_value()) {
    return effort == ReasoningEffort::kDefault ? ReasoningEffort::kHigh
                                               : effort;
  }
  if (*enable_thinking == false) {
    if (effort == ReasoningEffort::kDefault ||
        effort == ReasoningEffort::kOff) {
      return ReasoningEffort::kOff;
    }
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "conflicting Qwen4 thinking settings: enable_thinking=false with "
        "non-off reasoning_effort");
  }
  if (effort == ReasoningEffort::kOff) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "conflicting Qwen4 thinking settings: enable_thinking=true with "
        "reasoning_effort=off");
  }
  return effort == ReasoningEffort::kDefault ? ReasoningEffort::kHigh : effort;
}

std::string_view qwen4_effort_label(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::kOff:
      return "off";
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kXHigh:
      return "xhigh";
    case ReasoningEffort::kDefault:
    case ReasoningEffort::kHigh:
      return "high";
  }
  return "high";
}

Result<void> append_qwen4_message_pieces(std::pmr::vector<TextPiece>& pieces,
                                         const PromptMessage& m,
                                         bool strip_reasoning,
                                         ReasoningEffort effort,
                                         bool flat_boundary) {
  const MessageRole role =
      (m.role == MessageRole::kDeveloper) ? MessageRole::kSystem : m.role;
  auto emit_header = [&](std::string_view rname) {
    if (flat_boundary) {
      add_control(pieces, "<|im_start|>");
      add_ordinary(pieces, rname);
      add_ordinary(pieces, "\n");
    } else {
      add_piece(pieces, "<|im_start|>", true);
      add_piece(pieces, rname, true);
      add_piece(pieces, "\n", true);
    }
  };
  auto emit_end = [&]() {
    if (flat_boundary) {
      add_control(pieces, "<|im_end|>");
      add_ordinary(pieces, "\n");
    } else {
      add_piece(pieces, "<|im_end|>\n", true);
    }
  };

  if (role == MessageRole::kSystem || role == MessageRole::kUser) {
    emit_header(role_name(role));
    add_ordinary(pieces, m.content);
    emit_end();
    return {};
  }
  if (role == MessageRole::kTool) {
    emit_header("tool");
    add_ordinary(pieces, m.content);
    if (flat_boundary) {
      add_ordinary(pieces, "\n");
      add_control(pieces, "<|im_end|>");
      add_ordinary(pieces, "\n");
    } else {
      add_piece(pieces, "\n<|im_end|>\n", true);
    }
    return {};
  }
  if (role == MessageRole::kAssistant) {
    emit_header("assistant");
    const std::string_view r_trimmed = (!strip_reasoning && m.reasoning_content)
                                           ? trim_ws(*m.reasoning_content)
                                           : std::string_view{};
    add_control(pieces, "<think>");
    if (!(effort == ReasoningEffort::kOff && r_trimmed.empty())) {
      if (!r_trimmed.empty()) {
        add_ordinary(pieces, r_trimmed);
      }
    }
    add_control(pieces, "</think>");
    const std::string_view c_trimmed = trim_ws(m.content);
    if (!c_trimmed.empty()) {
      add_ordinary(pieces, c_trimmed);
    }
    for (const auto& tc : m.tool_calls) {
      if (flat_boundary) {
        add_control(pieces, "<tool_call>");
        add_ordinary(pieces, "\n");
      } else {
        add_piece(pieces, "<tool_call>\n", true);
      }
      add_ordinary(pieces, "<function=");
      add_ordinary(pieces, tc.name);
      add_ordinary(pieces, ">\n");
      if (!tc.arguments_json.empty()) {
        auto* mr = pieces.get_allocator().resource();
        auto parsed =
            parse_pmr_json(tc.arguments_json, mr, "tool_call.arguments");
        if (!parsed || !parsed->is_object()) {
          return internal::fail(
              kStage, ErrorCode::kInvalidArgument,
              "Qwen4 tool_call arguments must be a valid JSON object");
        }
        std::pmr::string serialized(mr);
        for (const auto& [k, v] : parsed->members) {
          add_ordinary(pieces, "<parameter=");
          add_ordinary(pieces, k);
          add_ordinary(pieces, ">\n");
          if (v.is_string()) {
            add_ordinary(pieces, v.as_string_view());
          } else {
            serialized.clear();
            write_pmr_json_value(serialized, v);
            add_ordinary(pieces, serialized);
          }
          add_ordinary(pieces, "\n</parameter>\n");
        }
      }
      add_ordinary(pieces, "</function>\n");
      add_control(pieces, "</tool_call>");
    }
    emit_end();
    return {};
  }
  return {};
}

Result<void> plan_qwen4_range(const MessageView& messages, std::size_t from_msg,
                              bool emit_head, const PromptOptions& options,
                              bool flat_boundary, std::pmr::memory_resource* mr,
                              std::pmr::vector<PlannedSegment>& segs) {
  auto effort =
      normalize_qwen4_effort(options.enable_thinking, options.reasoning_effort);
  if (!effort) {
    return std::unexpected(effort.error());
  }
  const bool preserve_thinking = options.preserve_thinking.value_or(true);

  segs.reserve((messages.size() - from_msg) + 2);

  if (emit_head) {
    PlannedSegment sys(mr);
    if (flat_boundary) {
      add_control(sys.pieces, "<|im_start|>");
      add_ordinary(sys.pieces, "system\n");
    } else {
      add_piece(sys.pieces, "<|im_start|>system\n", true);
    }
    add_ordinary(sys.pieces, "Reasoning effort is set to ");
    add_ordinary(sys.pieces, qwen4_effort_label(*effort));
    add_ordinary(sys.pieces, ".");
    if (!options.tools.empty()) {
      if (flat_boundary) {
        add_ordinary(
            sys.pieces,
            "\n\n# Tools\n\nYou may call one or more functions to assist with "
            "the user query.\n\nYou are provided with function signatures "
            "within <tools></tools> XML tags:\n<tools>\n");
        for (const auto& t : options.tools) {
          append_tool_json(sys.pieces, t, mr);
          add_ordinary(sys.pieces, "\n");
        }
        add_ordinary(
            sys.pieces,
            "</tools>\n\nIf you choose to call a function, use exactly this "
            "format:\n");
        add_control(sys.pieces, "<tool_call>");
        add_ordinary(
            sys.pieces,
            "\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n");
        add_control(sys.pieces, "</tool_call>");
      } else {
        add_piece(sys.pieces, "\n\n", true);
        add_piece(
            sys.pieces,
            "# Tools\n\nYou may call one or more functions to assist with the "
            "user query.\n\nYou are provided with function signatures within "
            "<tools></tools> XML tags:\n<tools>\n",
            true);
        for (const auto& t : options.tools) {
          append_tool_json(sys.pieces, t, mr);
          add_piece(sys.pieces, "\n", true);
        }
        add_piece(
            sys.pieces,
            "</tools>\n\nIf you choose to call a function, use exactly this "
            "format:\n<tool_call>\n",
            true);
        add_ordinary(
            sys.pieces,
            "<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n");
        add_piece(sys.pieces, "</tool_call>", true);
      }
    }
    if (flat_boundary) {
      add_control(sys.pieces, "<|im_end|>");
      add_ordinary(sys.pieces, "\n");
    } else {
      add_piece(sys.pieces, "<|im_end|>\n", true);
    }
    sys.fingerprint = fingerprint_pieces(0x51340001ULL, sys.pieces);
    segs.push_back(std::move(sys));
  }

  // Only needed when preserve_thinking == false: find the last user message at
  // or after from_msg.
  std::int64_t last_user_idx = -1;
  if (!preserve_thinking) {
    for (std::size_t r = messages.size(); r > from_msg; --r) {
      if (messages[r - 1].role == MessageRole::kUser) {
        last_user_idx = static_cast<std::int64_t>(r - 1);
        break;
      }
    }
  }

  // Flat scratch-backed lookup for the nearest preceding assistant message's
  // tool_call IDs (zero map node or string allocations).
  std::pmr::vector<std::pair<std::string_view, std::size_t>> call_pos(mr);
  auto find_call_pos = [&](std::string_view id) -> std::optional<std::size_t> {
    for (const auto& [k, v] : call_pos) {
      if (k == id) return v;
    }
    return std::nullopt;
  };
  auto put_call_pos = [&](std::string_view id, std::size_t pos) {
    for (const auto& [k, v] : call_pos) {
      if (k == id) return;
    }
    call_pos.emplace_back(id, pos);
  };

  if (from_msg < messages.size() &&
      messages[from_msg].role == MessageRole::kTool) {
    for (std::size_t r = from_msg; r > 0; --r) {
      if (messages[r - 1].role == MessageRole::kAssistant) {
        const auto& tcs = messages[r - 1].tool_calls;
        for (std::size_t k = 0; k < tcs.size(); ++k) {
          if (!tcs[k].id.empty()) {
            put_call_pos(tcs[k].id, k);
          }
        }
        break;
      }
    }
  }

  std::size_t i = from_msg;
  while (i < messages.size()) {
    const auto& m = messages[i];
    if (m.role == MessageRole::kAssistant) {
      call_pos.clear();
      for (std::size_t k = 0; k < m.tool_calls.size(); ++k) {
        if (!m.tool_calls[k].id.empty()) {
          put_call_pos(m.tool_calls[k].id, k);
        }
      }
      PlannedSegment seg(mr);
      seg.message_start = i;
      seg.message_end = i + 1;
      const bool strip_reasoning = !preserve_thinking && last_user_idx >= 0 &&
                                   static_cast<std::int64_t>(i) < last_user_idx;
      if (auto ok = append_qwen4_message_pieces(seg.pieces, m, strip_reasoning,
                                                *effort, flat_boundary);
          !ok) {
        return std::unexpected(ok.error());
      }
      seg.fingerprint = fingerprint_pieces(0x51340001ULL, seg.pieces);
      segs.push_back(std::move(seg));
      ++i;
      continue;
    }

    if (m.role == MessageRole::kTool) {
      const std::size_t run_start = i;
      bool all_resolved = true;
      std::pmr::vector<std::size_t> order(mr);
      while (i < messages.size() && messages[i].role == MessageRole::kTool) {
        order.push_back(i);
        const auto& tid = messages[i].tool_call_id;
        if (!tid.has_value() || !find_call_pos(*tid).has_value()) {
          all_resolved = false;
        }
        ++i;
      }
      if (all_resolved && order.size() > 1) {
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) {
                           return *find_call_pos(*messages[a].tool_call_id) <
                                  *find_call_pos(*messages[b].tool_call_id);
                         });
      }
      // Emit the tool run as one segment [run_start, i) so segment boundaries
      // remain strictly monotonic with respect to input message indices.
      PlannedSegment seg(mr);
      seg.message_start = run_start;
      seg.message_end = i;
      for (const std::size_t idx : order) {
        if (auto ok = append_qwen4_message_pieces(seg.pieces, messages[idx],
                                                  /*strip_reasoning=*/false,
                                                  *effort, flat_boundary);
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      seg.fingerprint = fingerprint_pieces(0x51340003ULL, seg.pieces);
      segs.push_back(std::move(seg));
      continue;
    }

    PlannedSegment seg(mr);
    seg.message_start = i;
    seg.message_end = i + 1;
    if (auto ok = append_qwen4_message_pieces(
            seg.pieces, m, /*strip_reasoning=*/false, *effort, flat_boundary);
        !ok) {
      return std::unexpected(ok.error());
    }
    seg.fingerprint = fingerprint_pieces(0x51340001ULL, seg.pieces);
    segs.push_back(std::move(seg));
    ++i;
  }

  if (options.add_generation_prompt) {
    PlannedSegment gen(mr);
    if (flat_boundary) {
      add_control(gen.pieces, "<|im_start|>");
      add_ordinary(gen.pieces, "assistant\n");
    } else {
      add_piece(gen.pieces, "<|im_start|>assistant\n", true);
    }
    add_control(gen.pieces, "<think>");
    if (*effort == ReasoningEffort::kOff) {
      add_control(gen.pieces, "</think>");
    }
    gen.fingerprint = fingerprint_pieces(0x51340002ULL, gen.pieces);
    segs.push_back(std::move(gen));
  }
  return {};
}

// --- Gemma 4 Turn Formatter (chat_template.jinja) --------------------------

std::string_view gemma4_strip_thinking_into(std::string_view text,
                                            std::pmr::string& scratch_out) {
  if (text.find("<|channel>") == std::string_view::npos &&
      text.find("<channel|>") == std::string_view::npos) {
    return trim_ws(text);
  }
  scratch_out.clear();
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t close = text.find("<channel|>", pos);
    const std::string_view part = close == std::string_view::npos
                                      ? text.substr(pos)
                                      : text.substr(pos, close - pos);
    if (const std::size_t open = part.find("<|channel>");
        open != std::string_view::npos) {
      scratch_out.append(part.substr(0, open));
    } else {
      scratch_out.append(part);
    }
    if (close == std::string_view::npos) {
      break;
    }
    pos = close + 10;
  }
  return trim_ws(scratch_out);
}

void gemma4_emit_quoted_string(std::pmr::vector<TextPiece>& pieces,
                               std::string_view s) {
  add_control(pieces, "<|\"|>");
  add_ordinary(pieces, s);
  add_control(pieces, "<|\"|>");
}

std::pmr::vector<std::size_t> sorted_member_indices(
    const PmrJsonValue& obj, std::pmr::memory_resource* mr) {
  std::pmr::vector<std::size_t> indices(obj.members.size(), mr);
  for (std::size_t k = 0; k < indices.size(); ++k) {
    indices[k] = k;
  }
  std::sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
    return obj.members[a].first < obj.members[b].first;
  });
  return indices;
}

void gemma4_format_argument(std::pmr::vector<TextPiece>& pieces,
                            const PmrJsonValue& val, bool escape_keys) {
  auto* mr = pieces.get_allocator().resource();
  switch (val.kind) {
    case PmrJsonValue::Kind::kNull:
      add_ordinary(pieces, "null");
      return;
    case PmrJsonValue::Kind::kBool:
      add_ordinary(pieces, val.boolean ? "true" : "false");
      return;
    case PmrJsonValue::Kind::kString:
      gemma4_emit_quoted_string(pieces, val.string);
      return;
    case PmrJsonValue::Kind::kObject: {
      add_ordinary(pieces, "{");
      const auto sorted = sorted_member_indices(val, mr);
      for (std::size_t k = 0; k < sorted.size(); ++k) {
        const auto& m = val.members[sorted[k]];
        if (k > 0) {
          add_ordinary(pieces, ",");
        }
        if (escape_keys) {
          gemma4_emit_quoted_string(pieces, m.first);
        } else {
          add_ordinary(pieces, m.first);
        }
        add_ordinary(pieces, ":");
        gemma4_format_argument(pieces, m.second, escape_keys);
      }
      add_ordinary(pieces, "}");
      return;
    }
    case PmrJsonValue::Kind::kArray: {
      add_ordinary(pieces, "[");
      for (std::size_t k = 0; k < val.items.size(); ++k) {
        if (k > 0) {
          add_ordinary(pieces, ",");
        }
        gemma4_format_argument(pieces, val.items[k], escape_keys);
      }
      add_ordinary(pieces, "]");
      return;
    }
    case PmrJsonValue::Kind::kInteger:
    case PmrJsonValue::Kind::kUnsigned:
    case PmrJsonValue::Kind::kDouble: {
      std::pmr::string num(mr);
      write_pmr_json_value(num, val);
      add_ordinary(pieces, num);
      return;
    }
  }
}

bool json_is_truthy(const PmrJsonValue* v) noexcept {
  if (v == nullptr) {
    return false;
  }
  switch (v->kind) {
    case PmrJsonValue::Kind::kNull:
      return false;
    case PmrJsonValue::Kind::kBool:
      return v->boolean;
    case PmrJsonValue::Kind::kString:
      return !v->string.empty();
    case PmrJsonValue::Kind::kArray:
      return !v->items.empty();
    case PmrJsonValue::Kind::kObject:
      return !v->members.empty();
    case PmrJsonValue::Kind::kInteger:
      return v->integer != 0;
    case PmrJsonValue::Kind::kUnsigned:
      return v->unsigned_integer != 0;
    case PmrJsonValue::Kind::kDouble:
      return v->number != 0.0;
  }
  return false;
}

void gemma4_format_parameters(std::pmr::vector<TextPiece>& pieces,
                              const PmrJsonValue& properties,
                              bool filter_keys) {
  if (!properties.is_object()) {
    return;
  }
  auto* mr = pieces.get_allocator().resource();
  const auto sorted = sorted_member_indices(properties, mr);
  auto is_standard_key = [](std::string_view k) noexcept {
    return k == "description" || k == "type" || k == "properties" ||
           k == "required" || k == "nullable";
  };

  bool found_first = false;
  for (const std::size_t idx : sorted) {
    const std::string_view key = properties.members[idx].first;
    const PmrJsonValue& val = properties.members[idx].second;
    if (filter_keys && is_standard_key(key)) {
      continue;
    }
    if (found_first) {
      add_ordinary(pieces, ",");
    }
    found_first = true;
    add_ordinary(pieces, key);
    add_ordinary(pieces, ":{");
    bool add_comma = false;
    auto maybe_comma = [&]() {
      if (add_comma) {
        add_ordinary(pieces, ",");
      } else {
        add_comma = true;
      }
    };

    const auto* desc = val.is_object() ? val.find("description") : nullptr;
    if (json_is_truthy(desc) && desc->is_string()) {
      add_ordinary(pieces, "description:");
      gemma4_emit_quoted_string(pieces, desc->as_string_view());
      add_comma = true;
    }
    const auto* type_v = val.is_object() ? val.find("type") : nullptr;
    const std::pmr::string type_upper =
        (type_v != nullptr && type_v->is_string())
            ? to_upper_ascii(type_v->as_string_view(), mr)
            : std::pmr::string(mr);

    if (type_upper == "STRING") {
      if (const auto* en = val.find("enum"); json_is_truthy(en)) {
        maybe_comma();
        add_ordinary(pieces, "enum:");
        gemma4_format_argument(pieces, *en, /*escape_keys=*/true);
      }
    } else if (type_upper == "ARRAY") {
      const auto* items = val.find("items");
      if (items != nullptr && items->is_object() && !items->members.empty()) {
        maybe_comma();
        add_ordinary(pieces, "items:{");
        const auto isorted = sorted_member_indices(*items, mr);
        bool items_first = false;
        for (const std::size_t idx : isorted) {
          const auto& im = items->members[idx];
          if (im.second.kind == PmrJsonValue::Kind::kNull) {
            continue;
          }
          if (items_first) {
            add_ordinary(pieces, ",");
          }
          items_first = true;
          if (im.first == "properties") {
            add_ordinary(pieces, "properties:{");
            if (im.second.is_object()) {
              gemma4_format_parameters(pieces, im.second, false);
            }
            add_ordinary(pieces, "}");
          } else if (im.first == "required" && im.second.is_array()) {
            add_ordinary(pieces, "required:[");
            for (std::size_t r = 0; r < im.second.items.size(); ++r) {
              if (r > 0) {
                add_ordinary(pieces, ",");
              }
              if (im.second.items[r].is_string()) {
                gemma4_emit_quoted_string(pieces,
                                          im.second.items[r].as_string_view());
              }
            }
            add_ordinary(pieces, "]");
          } else if (im.first == "type") {
            add_ordinary(pieces, "type:");
            if (im.second.is_string()) {
              gemma4_emit_quoted_string(
                  pieces, to_upper_ascii(im.second.as_string_view(), mr));
            } else if (im.second.is_array()) {
              add_ordinary(pieces, "[");
              for (std::size_t r = 0; r < im.second.items.size(); ++r) {
                if (r > 0) {
                  add_ordinary(pieces, ",");
                }
                if (im.second.items[r].is_string()) {
                  gemma4_emit_quoted_string(
                      pieces,
                      to_upper_ascii(im.second.items[r].as_string_view(), mr));
                }
              }
              add_ordinary(pieces, "]");
            }
          } else {
            add_ordinary(pieces, im.first);
            add_ordinary(pieces, ":");
            gemma4_format_argument(pieces, im.second, /*escape_keys=*/true);
          }
        }
        add_ordinary(pieces, "}");
      }
    }

    if (const auto* nullable = val.is_object() ? val.find("nullable") : nullptr;
        json_is_truthy(nullable)) {
      maybe_comma();
      add_ordinary(pieces, "nullable:true");
    }

    if (type_upper == "OBJECT") {
      const auto* props = val.find("properties");
      if (props != nullptr && props->is_object()) {
        maybe_comma();
        add_ordinary(pieces, "properties:{");
        gemma4_format_parameters(pieces, *props, false);
        add_ordinary(pieces, "}");
      } else if (val.is_object()) {
        maybe_comma();
        add_ordinary(pieces, "properties:{");
        gemma4_format_parameters(pieces, val, true);
        add_ordinary(pieces, "}");
      }
      if (const auto* req = val.find("required");
          json_is_truthy(req) && req->is_array()) {
        maybe_comma();
        add_ordinary(pieces, "required:[");
        for (std::size_t r = 0; r < req->items.size(); ++r) {
          if (r > 0) {
            add_ordinary(pieces, ",");
          }
          if (req->items[r].is_string()) {
            gemma4_emit_quoted_string(pieces, req->items[r].as_string_view());
          }
        }
        add_ordinary(pieces, "]");
      }
    }

    maybe_comma();
    add_ordinary(pieces, "type:");
    gemma4_emit_quoted_string(pieces, type_upper);
    add_ordinary(pieces, "}");
  }
}

Result<void> gemma4_emit_tool_declaration(std::pmr::vector<TextPiece>& pieces,
                                          const ToolDefinition& tool) {
  auto* mr = pieces.get_allocator().resource();
  std::string_view name = tool.name;
  std::string_view desc = tool.description;
  std::optional<PmrJsonValue> parsed_raw;
  std::optional<PmrJsonValue> params_obj;
  const PmrJsonValue* params_ptr = nullptr;
  const PmrJsonValue* response_ptr = nullptr;

  if (!tool.raw_json.empty()) {
    auto parsed = parse_pmr_json(tool.raw_json, mr, "tool.raw_json");
    if (!parsed || !parsed->is_object()) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "Gemma 4 tool raw_json must be a JSON object");
    }
    parsed_raw.emplace(std::move(*parsed));
    const PmrJsonValue* fn = parsed_raw->find("function");
    if (fn == nullptr || !fn->is_object()) {
      fn = &*parsed_raw;
    }
    if (const auto* n = fn->find("name"); n != nullptr && n->is_string()) {
      name = n->as_string_view();
    }
    if (const auto* d = fn->find("description");
        d != nullptr && d->is_string()) {
      desc = d->as_string_view();
    }
    if (const auto* p = fn->find("parameters");
        p != nullptr && p->is_object()) {
      params_ptr = p;
    }
    if (const auto* r = fn->find("response"); r != nullptr && r->is_object()) {
      response_ptr = r;
    }
  } else if (!tool.parameters_json.empty()) {
    auto parsed =
        parse_pmr_json(tool.parameters_json, mr, "tool.parameters_json");
    if (!parsed || !parsed->is_object()) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "Gemma 4 tool parameters_json must be a JSON object");
    }
    params_obj.emplace(std::move(*parsed));
    params_ptr = &*params_obj;
  }

  add_control(pieces, "<|tool>");
  add_ordinary(pieces, "declaration:");
  add_ordinary(pieces, name);
  add_ordinary(pieces, "{description:");
  gemma4_emit_quoted_string(pieces, desc);
  if (params_ptr != nullptr && !params_ptr->members.empty()) {
    add_ordinary(pieces, ",parameters:{");
    if (const auto* props = params_ptr->find("properties");
        json_is_truthy(props) && props->is_object()) {
      add_ordinary(pieces, "properties:{");
      gemma4_format_parameters(pieces, *props, false);
      add_ordinary(pieces, "},");
    }
    if (const auto* req = params_ptr->find("required");
        json_is_truthy(req) && req->is_array()) {
      add_ordinary(pieces, "required:[");
      for (std::size_t r = 0; r < req->items.size(); ++r) {
        if (r > 0) {
          add_ordinary(pieces, ",");
        }
        if (req->items[r].is_string()) {
          gemma4_emit_quoted_string(pieces, req->items[r].as_string_view());
        }
      }
      add_ordinary(pieces, "],");
    }
    if (const auto* tp = params_ptr->find("type");
        json_is_truthy(tp) && tp->is_string()) {
      add_ordinary(pieces, "type:");
      gemma4_emit_quoted_string(pieces,
                                to_upper_ascii(tp->as_string_view(), mr));
      add_ordinary(pieces, "}");
    }
  }
  if (response_ptr != nullptr) {
    add_ordinary(pieces, ",response:{");
    if (const auto* rdesc = response_ptr->find("description");
        json_is_truthy(rdesc) && rdesc->is_string()) {
      add_ordinary(pieces, "description:");
      gemma4_emit_quoted_string(pieces, rdesc->as_string_view());
      add_ordinary(pieces, ",");
    }
    if (const auto* rtp = response_ptr->find("type");
        rtp != nullptr && rtp->is_string() &&
        to_upper_ascii(rtp->as_string_view(), mr) == "OBJECT") {
      add_ordinary(pieces, "type:");
      gemma4_emit_quoted_string(pieces, "OBJECT");
      add_ordinary(pieces, "}");
    }
  }
  add_ordinary(pieces, "}");
  add_control(pieces, "<tool|>");
  return {};
}

Result<void> plan_gemma4_range(const PreparedTokenizer::State& state,
                               const MessageView& messages,
                               std::size_t from_msg, bool emit_head,
                               const PromptOptions& options,
                               std::pmr::memory_resource* mr,
                               std::pmr::vector<PlannedSegment>& segs) {
  const bool enable_thinking = options.enable_thinking.value_or(false);
  const bool preserve_thinking = options.preserve_thinking.value_or(false);
  const std::string_view bos_str =
      (state.header.bos_token != detail::kNoToken)
          ? state.token_string(state.header.bos_token)
          : std::string_view("<bos>");

  const bool first_is_system =
      !messages.empty() && (messages[0].role == MessageRole::kSystem ||
                            messages[0].role == MessageRole::kDeveloper);
  std::size_t start_idx = from_msg;

  if (emit_head) {
    PlannedSegment head(mr);
    add_control(head.pieces, bos_str);
    if (enable_thinking || !options.tools.empty() || first_is_system) {
      head.message_start = first_is_system ? 0 : PromptSegment::kSyntheticIndex;
      head.message_end = first_is_system ? 1 : PromptSegment::kSyntheticIndex;
      add_control(head.pieces, "<|turn>");
      add_ordinary(head.pieces, "system\n");
      if (enable_thinking) {
        add_control(head.pieces, "<|think|>");
        add_ordinary(head.pieces, "\n");
      }
      if (first_is_system) {
        add_ordinary(head.pieces, trim_ws(messages[0].content));
        start_idx = std::max<std::size_t>(start_idx, 1);
      }
      for (const auto& t : options.tools) {
        if (auto ok = gemma4_emit_tool_declaration(head.pieces, t); !ok) {
          return std::unexpected(ok.error());
        }
      }
      add_control(head.pieces, "<turn|>");
      add_ordinary(head.pieces, "\n");
    }
    head.fingerprint = fingerprint_pieces(0x47340001ULL, head.pieces);
    segs.push_back(std::move(head));
  }

  // Backward scan to find last_user_idx without scanning unaffected prefix.
  std::int64_t last_user_idx = -1;
  const std::size_t scan_floor = from_msg > 0 ? from_msg - 1 : 0;
  for (std::size_t r = messages.size(); r > scan_floor; --r) {
    if (messages[r - 1].role == MessageRole::kUser) {
      last_user_idx = static_cast<std::int64_t>(r - 1);
      break;
    }
  }
  if (last_user_idx < 0 && from_msg > 0) {
    last_user_idx = static_cast<std::int64_t>(from_msg) - 1;
  }

  // Recover prev_non_tool_role right before start_idx (O(1) backward scan).
  std::optional<MessageRole> prev_non_tool_role;
  for (std::size_t r = start_idx; r > (first_is_system ? 1U : 0U); --r) {
    if (messages[r - 1].role != MessageRole::kTool) {
      prev_non_tool_role = messages[r - 1].role;
      break;
    }
  }

  enum class PrevMsgType : std::uint8_t { kNone, kToolCall, kToolResponse };
  PrevMsgType prev_message_type = PrevMsgType::kNone;
  std::pmr::string stripped_buf(mr);

  std::size_t i = start_idx;
  while (i < messages.size()) {
    const auto& msg = messages[i];
    if (msg.role == MessageRole::kTool) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "Gemma 4 tool response message must immediately follow an assistant "
          "message with tool_calls");
    }

    PlannedSegment seg(mr);
    seg.message_start = i;
    const bool is_model = (msg.role == MessageRole::kAssistant);
    const std::string_view role = is_model ? "model" : role_name(msg.role);
    const bool continue_same_model_turn =
        is_model && prev_non_tool_role == MessageRole::kAssistant;
    if (!continue_same_model_turn) {
      add_control(seg.pieces, "<|turn>");
      add_ordinary(seg.pieces, role);
      add_ordinary(seg.pieces, "\n");
    }

    if (is_model) {
      const bool thinking_gate =
          (static_cast<std::int64_t>(i) > last_user_idx) ||
          (preserve_thinking && !msg.tool_calls.empty());
      if (thinking_gate && msg.reasoning_content &&
          !msg.reasoning_content->empty()) {
        add_control(seg.pieces, "<|channel>");
        add_ordinary(seg.pieces, "thought\n");
        add_ordinary(seg.pieces, *msg.reasoning_content);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "<channel|>");
      }

      if (!msg.tool_calls.empty()) {
        for (const auto& tc : msg.tool_calls) {
          add_control(seg.pieces, "<|tool_call>");
          add_ordinary(seg.pieces, "call:");
          add_ordinary(seg.pieces, tc.name);
          add_ordinary(seg.pieces, "{");
          if (!tc.arguments_json.empty()) {
            auto parsed =
                parse_pmr_json(tc.arguments_json, mr, "tool_call.arguments");
            if (!parsed || !parsed->is_object()) {
              return internal::fail(
                  kStage, ErrorCode::kInvalidArgument,
                  "Gemma 4 tool_calls[].arguments must be a valid JSON object");
            }
            const auto sorted = sorted_member_indices(*parsed, mr);
            for (std::size_t k = 0; k < sorted.size(); ++k) {
              const auto& m = parsed->members[sorted[k]];
              if (k > 0) {
                add_ordinary(seg.pieces, ",");
              }
              add_ordinary(seg.pieces, m.first);
              add_ordinary(seg.pieces, ":");
              gemma4_format_argument(seg.pieces, m.second,
                                     /*escape_keys=*/false);
            }
          }
          add_ordinary(seg.pieces, "}");
          add_control(seg.pieces, "<tool_call|>");
        }
        prev_message_type = PrevMsgType::kToolCall;
      }

      // Forward-scan consecutive role:tool messages following assistant
      // tool_calls and include them in the same segment [i, end_after_tools).
      bool tr_out = false;
      std::size_t next_i = i + 1;
      if (!msg.tool_calls.empty()) {
        while (next_i < messages.size() &&
               messages[next_i].role == MessageRole::kTool) {
          const auto& follow = messages[next_i];
          std::string_view tname = follow.name.value_or("unknown");
          if (follow.tool_call_id) {
            for (const auto& tc : msg.tool_calls) {
              if (!tc.id.empty() && tc.id == *follow.tool_call_id) {
                tname = tc.name;
              }
            }
          }
          add_control(seg.pieces, "<|tool_response>");
          add_ordinary(seg.pieces, "response:");
          add_ordinary(seg.pieces, tname);
          add_ordinary(seg.pieces, "{value:");
          gemma4_emit_quoted_string(seg.pieces, follow.content);
          add_ordinary(seg.pieces, "}");
          add_control(seg.pieces, "<tool_response|>");
          tr_out = true;
          prev_message_type = PrevMsgType::kToolResponse;
          ++next_i;
        }
      }

      const std::string_view stripped =
          gemma4_strip_thinking_into(msg.content, stripped_buf);
      const bool has_content = !trim_ws(stripped).empty();
      if (!stripped.empty()) {
        add_ordinary(seg.pieces, stripped);
      }

      // Find next non-tool message for turn continuation/closure rules.
      std::optional<MessageRole> next_nt_role;
      for (std::size_t j = next_i; j < messages.size(); ++j) {
        if (messages[j].role != MessageRole::kTool) {
          next_nt_role = messages[j].role;
          break;
        }
      }
      const bool continues_into_next =
          next_nt_role == MessageRole::kAssistant &&
          (msg.tool_calls.empty() || tr_out);

      if (prev_message_type == PrevMsgType::kToolCall && !tr_out) {
        add_control(seg.pieces, "<|tool_response>");
      } else if (continues_into_next) {
        // Turn continues directly into the next assistant message.
      } else if (!(tr_out && !has_content && !next_nt_role.has_value())) {
        add_control(seg.pieces, "<turn|>");
        add_ordinary(seg.pieces, "\n");
      }

      seg.message_end = next_i;
      seg.fingerprint = fingerprint_pieces(0x47340002ULL, seg.pieces);
      segs.push_back(std::move(seg));
      prev_non_tool_role = msg.role;
      i = next_i;
      continue;
    }

    // Non-model (user/system/developer) message.
    add_ordinary(seg.pieces, trim_ws(msg.content));
    add_control(seg.pieces, "<turn|>");
    add_ordinary(seg.pieces, "\n");
    seg.message_end = i + 1;
    seg.fingerprint = fingerprint_pieces(0x47340002ULL, seg.pieces);
    segs.push_back(std::move(seg));
    prev_non_tool_role = msg.role;
    prev_message_type = PrevMsgType::kNone;
    ++i;
  }

  if (options.add_generation_prompt) {
    if (prev_message_type != PrevMsgType::kToolResponse &&
        prev_message_type != PrevMsgType::kToolCall) {
      PlannedSegment gen(mr);
      add_control(gen.pieces, "<|turn>");
      add_ordinary(gen.pieces, "model\n");
      if (!enable_thinking) {
        add_control(gen.pieces, "<|channel>");
        add_ordinary(gen.pieces, "thought\n");
        add_control(gen.pieces, "<channel|>");
      }
      gen.fingerprint = fingerprint_pieces(0x47340003ULL, gen.pieces);
      segs.push_back(std::move(gen));
    } else if (prev_message_type == PrevMsgType::kToolResponse &&
               enable_thinking) {
      PlannedSegment gen(mr);
      add_control(gen.pieces, "<|channel>");
      add_ordinary(gen.pieces, "thought\n");
      gen.fingerprint = fingerprint_pieces(0x47340003ULL, gen.pieces);
      segs.push_back(std::move(gen));
    }
  }
  return {};
}

// --- Custom Compiled ChatML Formatter --------------------------------------

Result<void> plan_generic_chatml_range(const PreparedTokenizer::State& state,
                                       const MessageView& messages,
                                       std::size_t from_msg, bool emit_head,
                                       const PromptOptions& options,
                                       std::pmr::memory_resource* mr,
                                       std::pmr::vector<PlannedSegment>& segs) {
  const CompiledChatMLMeta& meta = state.chatml_meta;
  segs.reserve((messages.size() - from_msg) + 2);

  if (emit_head && !meta.prefix.empty()) {
    PlannedSegment head(mr);
    add_template_literal(state, head.pieces, meta.prefix);
    head.fingerprint = fingerprint_pieces(0x434D0000ULL, head.pieces);
    segs.push_back(std::move(head));
  }

  for (std::size_t i = from_msg; i < messages.size(); ++i) {
    PlannedSegment seg(mr);
    seg.message_start = i;
    seg.message_end = i + 1;
    const std::string_view r = messages[i].role == MessageRole::kDeveloper
                                   ? "system"
                                   : role_name(messages[i].role);
    add_template_literal(state, seg.pieces, meta.role_prefix);
    add_ordinary(seg.pieces, r);
    add_template_literal(state, seg.pieces, meta.mid);
    add_ordinary(seg.pieces, messages[i].content);
    add_template_literal(state, seg.pieces, meta.suffix);
    seg.fingerprint = fingerprint_pieces(0x434D0001ULL, seg.pieces);
    segs.push_back(std::move(seg));
  }
  if (options.add_generation_prompt && !meta.gen_prompt.empty()) {
    PlannedSegment gen(mr);
    add_template_literal(state, gen.pieces, meta.gen_prompt);
    gen.fingerprint = fingerprint_pieces(0x434D0002ULL, gen.pieces);
    segs.push_back(std::move(gen));
  }
  return {};
}

// --- Incremental Suffix Boundary Computation -------------------------------

std::size_t compute_stable_message_boundary(
    detail::PromptProtocol protocol, const PreparedTokenizer::State& state,
    std::span<const PromptMessage> committed,
    std::span<const PromptMessage> appended, const PromptOptions& options) {
  const std::size_t c = committed.size();
  if (c == 0) {
    return 0;
  }
  switch (protocol) {
    case detail::PromptProtocol::kGenericChatML:
      return c;

    case detail::PromptProtocol::kQwen3ChatML: {
      bool appended_has_query = false;
      for (const auto& m : appended) {
        if (m.role == MessageRole::kUser && !is_qwen3_tool_response_user(m)) {
          appended_has_query = true;
          break;
        }
      }
      std::size_t bound = c;
      if (appended_has_query) {
        bool found = false;
        for (std::size_t r = c; r > 0; --r) {
          if (committed[r - 1].role == MessageRole::kUser &&
              !is_qwen3_tool_response_user(committed[r - 1])) {
            bound = r;
            found = true;
            break;
          }
        }
        if (!found) {
          bound = 0;
        }
      } else if (!options.add_generation_prompt && bound > 0 &&
                 committed[bound - 1].role == MessageRole::kAssistant) {
        --bound;
      }
      if (!appended.empty() && appended[0].role == MessageRole::kTool) {
        while (bound > 0 && committed[bound - 1].role == MessageRole::kTool) {
          --bound;
        }
      }
      return bound;
    }

    case detail::PromptProtocol::kQwen4Protocol: {
      const bool preserve_thinking = options.preserve_thinking.value_or(true);
      std::size_t bound = c;
      if (!preserve_thinking) {
        bool appended_has_user = false;
        for (const auto& m : appended) {
          if (m.role == MessageRole::kUser) {
            appended_has_user = true;
            break;
          }
        }
        if (appended_has_user) {
          bool found = false;
          for (std::size_t r = c; r > 0; --r) {
            if (committed[r - 1].role == MessageRole::kUser) {
              bound = r;
              found = true;
              break;
            }
          }
          if (!found) {
            bound = 0;
          }
        }
      }
      if (!appended.empty() && appended[0].role == MessageRole::kTool) {
        while (bound > 0 && committed[bound - 1].role == MessageRole::kTool) {
          --bound;
        }
      }
      return bound;
    }

    case detail::PromptProtocol::kGemma4Turn: {
      bool appended_has_user = false;
      for (const auto& m : appended) {
        if (m.role == MessageRole::kUser) {
          appended_has_user = true;
          break;
        }
      }
      std::size_t bound = c;
      if (appended_has_user) {
        bool found = false;
        for (std::size_t r = c; r > 0; --r) {
          if (committed[r - 1].role == MessageRole::kUser) {
            bound = r;
            found = true;
            break;
          }
        }
        if (!found) {
          bound = 0;
        }
      }
      if (bound > 0) {
        std::size_t p = bound;
        while (p > 0 && committed[p - 1].role == MessageRole::kTool) {
          --p;
        }
        if (p > 0 && committed[p - 1].role == MessageRole::kAssistant) {
          const bool needs_revisit =
              (p < bound) || !committed[p - 1].tool_calls.empty() ||
              (!appended.empty() &&
               (appended[0].role == MessageRole::kAssistant ||
                appended[0].role == MessageRole::kTool));
          if (needs_revisit) {
            bound = p - 1;
          }
        }
      }
      (void)state;
      return bound;
    }

    case detail::PromptProtocol::kNone:
      return 0;
  }
  return 0;
}

bool protocol_has_leading_synthetic_head(detail::PromptProtocol protocol,
                                         const PreparedTokenizer::State& state,
                                         const MessageView& messages,
                                         const PromptOptions& options) {
  const bool first_is_system =
      !messages.empty() && (messages[0].role == MessageRole::kSystem ||
                            messages[0].role == MessageRole::kDeveloper);
  switch (protocol) {
    case detail::PromptProtocol::kQwen4Protocol:
      return true;
    case detail::PromptProtocol::kGemma4Turn:
      return !first_is_system;
    case detail::PromptProtocol::kQwen3ChatML:
      return !options.tools.empty() && !first_is_system;
    case detail::PromptProtocol::kGenericChatML:
      return !state.chatml_meta.prefix.empty();
    case detail::PromptProtocol::kNone:
      return false;
  }
  return false;
}

Result<void> plan_range(detail::PromptProtocol protocol,
                        const PreparedTokenizer::State& state,
                        const MessageView& messages, std::size_t from_msg,
                        bool emit_head, const PromptOptions& options,
                        std::pmr::memory_resource* mr,
                        std::pmr::vector<PlannedSegment>& segs) {
  switch (protocol) {
    case detail::PromptProtocol::kQwen3ChatML:
      return plan_qwen3_range(
          messages, from_msg, emit_head, options,
          (state.header.model_flags &
           detail::model_flags::kPromptDefaultThinking) != 0,
          mr, segs);
    case detail::PromptProtocol::kQwen4Protocol:
      return plan_qwen4_range(
          messages, from_msg, emit_head, options,
          (state.header.model_flags &
           detail::model_flags::kPromptFlatTemplateBoundary) != 0,
          mr, segs);
    case detail::PromptProtocol::kGemma4Turn:
      return plan_gemma4_range(state, messages, from_msg, emit_head, options,
                               mr, segs);
    case detail::PromptProtocol::kGenericChatML:
      return plan_generic_chatml_range(state, messages, from_msg, emit_head,
                                       options, mr, segs);
    case detail::PromptProtocol::kNone:
      break;
  }
  return internal::fail_static(
      kStage, ErrorCode::kUnsupported,
      "tokenizer has no compiled chat template or prompt protocol");
}

std::size_t common_prefix_length(std::span<const std::uint32_t> a,
                                 std::span<const std::uint32_t> b,
                                 std::size_t start_offset = 0) noexcept {
  const std::size_t limit = std::min(a.size(), b.size());
  std::size_t i = std::min(start_offset, limit);
  while (i < limit && a[i] == b[i]) {
    ++i;
  }
  return i;
}

}  // namespace

Result<void> detail::PromptAppend::prepare_and_exchange_in_place(
    const PreparedTokenizer& tokenizer, PromptBuffer& target,
    std::span<const PromptMessage> committed_messages,
    std::span<const PromptMessage> appended_messages,
    const PromptOptions& options, EncodingScratch& scratch,
    PromptCapacityBounds bounds, PromptUndoBuffer& undo,
    std::mutex* exchange_mutex, bool* has_active_undo_out) {
  const auto& state_ = tokenizer.state_;
  const auto protocol =
      static_cast<detail::PromptProtocol>(state_->header.prompt_protocol);
  if (protocol == detail::PromptProtocol::kNone) {
    return internal::fail_static(
        kStage, ErrorCode::kUnsupported,
        "tokenizer has no compiled chat template or prompt protocol");
  }

  auto* mr = &scratch.state().budget;
  try {
    const MessageView view{.head = committed_messages,
                           .tail = appended_messages};
    const std::size_t stable_bound = compute_stable_message_boundary(
        protocol, *state_, committed_messages, appended_messages, options);

    std::size_t reused_seg_count = 0;
    std::size_t reused_msg_end = 0;
    std::size_t reused_tok_end = 0;
    bool reused_head = false;
    const bool leading_synthetic_head =
        protocol_has_leading_synthetic_head(protocol, *state_, view, options);

    if (stable_bound > 0) {
      for (std::size_t k = target.segments.size(); k > 0; --k) {
        const auto& seg = target.segments[k - 1];
        if (seg.message_start == PromptSegment::kSyntheticIndex) {
          if (k != 1 || !leading_synthetic_head) continue;
        } else {
          if (seg.message_end > stable_bound) continue;
          reused_msg_end = seg.message_end;
        }
        reused_seg_count = k;
        reused_tok_end = seg.token_offset + seg.token_count;
        reused_head = true;
        break;
      }
    }

    std::pmr::vector<PlannedSegment> suffix(mr);
    if (auto ok = plan_range(protocol, *state_, view, reused_msg_end,
                             !reused_head, options, mr, suffix);
        !ok) {
      return ok;
    }

    if (reused_seg_count + suffix.size() > bounds.max_segments) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "prompt segment count exceeds session bound");
    }

    std::pmr::vector<std::uint32_t> tail_tokens(mr);
    std::pmr::vector<PromptSegment> tail_segments(mr);
    tail_segments.reserve(suffix.size());
    auto sink = detail::TokenSink::from_pmr_vector(tail_tokens);

    for (const auto& seg : suffix) {
      const std::size_t tok_start = tail_tokens.size();
      for (const auto& piece : seg.pieces) {
        if (auto ok = detail::encode_segment_into(*state_, piece.text,
                                                  piece.allow_special,
                                                  scratch.state(), sink);
            !ok) {
          return ok;
        }
        if (reused_tok_end + tail_tokens.size() > bounds.max_tokens) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "encoded prompt exceeds context token limit");
        }
      }
      tail_segments.push_back(
          PromptSegment{.message_start = seg.message_start,
                        .message_end = seg.message_end,
                        .dependency_fingerprint = seg.fingerprint,
                        .token_offset = reused_tok_end + tok_start,
                        .token_count = tail_tokens.size() - tok_start});
    }

    const std::size_t displaced_tok_count =
        target.token_ids.size() - reused_tok_end;
    const std::size_t displaced_seg_count =
        target.segments.size() - reused_seg_count;
    if (reused_tok_end + tail_tokens.size() > target.token_ids.capacity() ||
        reused_seg_count + tail_segments.size() > target.segments.capacity() ||
        displaced_tok_count > undo.displaced_tokens.capacity() ||
        displaced_seg_count > undo.displaced_segments.capacity()) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "prompt exceeds preallocated session capacity");
    }

    const std::size_t reused_prefix_tokens =
        reused_tok_end +
        common_prefix_length(
            std::span(target.token_ids).subspan(reused_tok_end), tail_tokens);

    // Lock around the in-memory undo save + tail exchange + flag update so
    // concurrent Session::committed_tokens() readers never observe a torn
    // prompt or unsynchronized undo state.
    std::unique_lock<std::mutex> exchange_lock;
    if (exchange_mutex != nullptr) {
      exchange_lock = std::unique_lock<std::mutex>(*exchange_mutex);
    }

    // Save displaced tail into pre-reserved undo buffer (zero allocation).
    undo.keep_tokens = reused_tok_end;
    undo.keep_segments = reused_seg_count;
    undo.prev_reused_prefix_tokens = target.reused_prefix_tokens;
    undo.prev_reused_segments = target.reused_segments;
    undo.displaced_tokens.assign(
        target.token_ids.begin() + static_cast<std::ptrdiff_t>(reused_tok_end),
        target.token_ids.end());
    undo.displaced_segments.assign(
        target.segments.begin() + static_cast<std::ptrdiff_t>(reused_seg_count),
        target.segments.end());

    // Exchange tail in place within pre-reserved capacity (zero allocation).
    target.token_ids.resize(reused_tok_end);
    target.token_ids.insert(target.token_ids.end(), tail_tokens.begin(),
                            tail_tokens.end());
    target.segments.resize(reused_seg_count);
    target.segments.insert(target.segments.end(), tail_segments.begin(),
                           tail_segments.end());
    target.reused_prefix_tokens = reused_prefix_tokens;
    target.reused_segments = reused_seg_count > 0;
    if (has_active_undo_out != nullptr) {
      *has_active_undo_out = true;
    }
    return {};
  } catch (const ScratchBudget::Exhausted&) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "encoding scratch budget exceeded");
  }
}

Result<EncodedPrompt> PreparedTokenizer::encode_prompt_append(
    const EncodedPrompt& previous,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::span<const PromptMessage> committed_messages,
    std::span<const PromptMessage> appended_messages,
    const PromptOptions& options, EncodingScratch& scratch,
    std::span<std::uint32_t> out_tokens,
    std::span<PromptSegment> out_segments) const {
  const auto protocol =
      static_cast<detail::PromptProtocol>(state_->header.prompt_protocol);
  if (protocol == detail::PromptProtocol::kNone) {
    return internal::fail_static(
        kStage, ErrorCode::kUnsupported,
        "tokenizer has no compiled chat template or prompt protocol");
  }

  auto* mr = &scratch.state().budget;
  try {
    const MessageView view{.head = committed_messages,
                           .tail = appended_messages};
    const std::size_t stable_bound = compute_stable_message_boundary(
        protocol, *state_, committed_messages, appended_messages, options);

    std::size_t reused_seg_count = 0;
    std::size_t reused_msg_end = 0;
    std::size_t reused_tok_end = 0;
    bool reused_head = false;
    const bool leading_synthetic_head =
        protocol_has_leading_synthetic_head(protocol, *state_, view, options);

    if (stable_bound > 0) {
      for (std::size_t k = previous.segments.size(); k > 0; --k) {
        const auto& seg = previous.segments[k - 1];
        if (seg.message_start == PromptSegment::kSyntheticIndex) {
          if (k != 1 || !leading_synthetic_head) continue;
        } else {
          if (seg.message_end > stable_bound) continue;
          reused_msg_end = seg.message_end;
        }
        if (seg.token_offset + seg.token_count > previous.token_ids.size()) {
          continue;
        }
        reused_seg_count = k;
        reused_tok_end = seg.token_offset + seg.token_count;
        reused_head = true;
        break;
      }
    }

    std::pmr::vector<PlannedSegment> suffix(mr);
    if (auto ok = plan_range(protocol, *state_, view, reused_msg_end,
                             !reused_head, options, mr, suffix);
        !ok) {
      return std::unexpected(ok.error());
    }

    const std::size_t total_segments = reused_seg_count + suffix.size();
    if (!out_segments.empty() && total_segments > out_segments.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "encoded prompt segments exceed caller buffer capacity");
    }

    std::pmr::vector<std::uint32_t> tail_tokens(mr);
    std::pmr::vector<PromptSegment> tail_segments(mr);
    tail_segments.reserve(suffix.size());
    auto sink = detail::TokenSink::from_pmr_vector(tail_tokens);

    for (const auto& seg : suffix) {
      const std::size_t tok_start = tail_tokens.size();
      for (const auto& piece : seg.pieces) {
        if (auto ok = detail::encode_segment_into(*state_, piece.text,
                                                  piece.allow_special,
                                                  scratch.state(), sink);
            !ok) {
          return std::unexpected(ok.error());
        }
        if (reused_tok_end + tail_tokens.size() > out_tokens.size()) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "encoded prompt tokens exceed caller buffer capacity");
        }
      }
      tail_segments.push_back(
          PromptSegment{.message_start = seg.message_start,
                        .message_end = seg.message_end,
                        .dependency_fingerprint = seg.fingerprint,
                        .token_offset = reused_tok_end + tok_start,
                        .token_count = tail_tokens.size() - tok_start});
    }

    const std::size_t total_tokens = reused_tok_end + tail_tokens.size();
    if (total_tokens > out_tokens.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "encoded prompt tokens exceed caller buffer capacity");
    }

    // Compute exact common prefix before overwriting `out_tokens` (which may
    // alias `previous.token_ids` in place).
    const std::size_t reused_prefix_tokens =
        reused_tok_end +
        common_prefix_length(previous.token_ids.subspan(reused_tok_end),
                             tail_tokens);

    if (reused_tok_end > 0 && out_tokens.data() != previous.token_ids.data()) {
      std::memmove(out_tokens.data(), previous.token_ids.data(),
                   reused_tok_end * sizeof(std::uint32_t));
    }
    if (!tail_tokens.empty()) {
      std::memcpy(out_tokens.data() + reused_tok_end, tail_tokens.data(),
                  tail_tokens.size() * sizeof(std::uint32_t));
    }

    std::span<const PromptSegment> out_seg_view;
    if (!out_segments.empty()) {
      if (reused_seg_count > 0 &&
          out_segments.data() != previous.segments.data()) {
        std::memmove(out_segments.data(), previous.segments.data(),
                     reused_seg_count * sizeof(PromptSegment));
      }
      if (!tail_segments.empty()) {
        std::memcpy(out_segments.data() + reused_seg_count,
                    tail_segments.data(),
                    tail_segments.size() * sizeof(PromptSegment));
      }
      out_seg_view = out_segments.first(total_segments);
    }

    return EncodedPrompt{.token_ids = out_tokens.first(total_tokens),
                         .segments = out_seg_view,
                         .reused_prefix_tokens = reused_prefix_tokens,
                         .reused_segments = reused_seg_count > 0};
  } catch (const ScratchBudget::Exhausted&) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "encoding scratch budget exceeded");
  }
}

Result<EncodedPrompt> PreparedTokenizer::encode_prompt(
    std::span<const PromptMessage> messages, const PromptOptions& options,
    EncodingScratch& scratch, std::span<std::uint32_t> out_tokens,
    std::span<PromptSegment> out_segments, const EncodedPrompt* previous,
    std::span<const PromptMessage> previous_messages,
    const PromptOptions* previous_options) const {
  if (previous != nullptr && previous_options != nullptr &&
      *previous_options == options && !previous_messages.empty() &&
      previous_messages.size() <= messages.size() &&
      previous_messages.data() == messages.data()) {
    return encode_prompt_append(*previous,
                                messages.subspan(0, previous_messages.size()),
                                messages.subspan(previous_messages.size()),
                                options, scratch, out_tokens, out_segments);
  }

  const auto protocol =
      static_cast<detail::PromptProtocol>(state_->header.prompt_protocol);
  if (protocol == detail::PromptProtocol::kNone) {
    return internal::fail_static(
        kStage, ErrorCode::kUnsupported,
        "tokenizer has no compiled chat template or prompt protocol");
  }

  auto* mr = &scratch.state().budget;
  try {
    const MessageView view{.head = messages, .tail = {}};
    std::pmr::vector<PlannedSegment> planned(mr);
    if (auto ok = plan_range(protocol, *state_, view, /*from_msg=*/0,
                             /*emit_head=*/true, options, mr, planned);
        !ok) {
      return std::unexpected(ok.error());
    }

    if (!out_segments.empty() && planned.size() > out_segments.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "encoded prompt segments exceed caller buffer capacity");
    }

    // Fast path when no prior prompt is provided: encode directly into
    // `out_tokens` without staging in scratch.
    if (previous == nullptr) {
      auto sink = detail::TokenSink::from_span(out_tokens);
      for (std::size_t k = 0; k < planned.size(); ++k) {
        const auto& seg = planned[k];
        const std::size_t tok_start = sink.count;
        for (const auto& piece : seg.pieces) {
          if (auto ok = detail::encode_segment_into(*state_, piece.text,
                                                    piece.allow_special,
                                                    scratch.state(), sink);
              !ok) {
            return std::unexpected(ok.error());
          }
        }
        if (!out_segments.empty()) {
          out_segments[k] =
              PromptSegment{.message_start = seg.message_start,
                            .message_end = seg.message_end,
                            .dependency_fingerprint = seg.fingerprint,
                            .token_offset = tok_start,
                            .token_count = sink.count - tok_start};
        }
      }
      return EncodedPrompt{.token_ids = out_tokens.first(sink.count),
                           .segments = out_segments.empty()
                                           ? std::span<const PromptSegment>{}
                                           : out_segments.first(planned.size()),
                           .reused_prefix_tokens = 0,
                           .reused_segments = false};
    }

    // Prior prompt supplied: match reusable prefix segments and stage newly
    // encoded tail in scratch so aliasing `out_tokens` with `previous` is safe.
    std::size_t reused_tok_count = 0;
    std::size_t reused_seg_count = 0;
    std::pmr::vector<PromptSegment> built_segments(mr);
    built_segments.reserve(planned.size());

    bool reusing = true;
    std::pmr::vector<std::uint32_t> tail_tokens(mr);
    auto tail_sink = detail::TokenSink::from_pmr_vector(tail_tokens);

    for (std::size_t k = 0; k < planned.size(); ++k) {
      const auto& seg = planned[k];
      if (reusing && k < previous->segments.size()) {
        const auto& prev_seg = previous->segments[k];
        if (prev_seg.message_start == seg.message_start &&
            prev_seg.message_end == seg.message_end &&
            prev_seg.dependency_fingerprint == seg.fingerprint &&
            prev_seg.token_offset == reused_tok_count &&
            prev_seg.token_offset + prev_seg.token_count <=
                previous->token_ids.size()) {
          built_segments.push_back(
              PromptSegment{.message_start = seg.message_start,
                            .message_end = seg.message_end,
                            .dependency_fingerprint = seg.fingerprint,
                            .token_offset = reused_tok_count,
                            .token_count = prev_seg.token_count});
          reused_tok_count += prev_seg.token_count;
          ++reused_seg_count;
          continue;
        }
        reusing = false;
      }
      const std::size_t tok_start = reused_tok_count + tail_tokens.size();
      for (const auto& piece : seg.pieces) {
        if (auto ok = detail::encode_segment_into(*state_, piece.text,
                                                  piece.allow_special,
                                                  scratch.state(), tail_sink);
            !ok) {
          return std::unexpected(ok.error());
        }
        if (reused_tok_count + tail_tokens.size() > out_tokens.size()) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "encoded prompt tokens exceed caller buffer capacity");
        }
      }
      built_segments.push_back(PromptSegment{
          .message_start = seg.message_start,
          .message_end = seg.message_end,
          .dependency_fingerprint = seg.fingerprint,
          .token_offset = tok_start,
          .token_count = (reused_tok_count + tail_tokens.size()) - tok_start});
    }

    const std::size_t total_tokens = reused_tok_count + tail_tokens.size();
    if (total_tokens > out_tokens.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "encoded prompt tokens exceed caller buffer capacity");
    }

    const std::size_t reused_prefix_tokens =
        reused_tok_count +
        common_prefix_length(previous->token_ids.subspan(reused_tok_count),
                             tail_tokens);

    if (reused_tok_count > 0 &&
        out_tokens.data() != previous->token_ids.data()) {
      std::memmove(out_tokens.data(), previous->token_ids.data(),
                   reused_tok_count * sizeof(std::uint32_t));
    }
    if (!tail_tokens.empty()) {
      std::memcpy(out_tokens.data() + reused_tok_count, tail_tokens.data(),
                  tail_tokens.size() * sizeof(std::uint32_t));
    }
    if (!out_segments.empty() && !built_segments.empty()) {
      std::memcpy(out_segments.data(), built_segments.data(),
                  built_segments.size() * sizeof(PromptSegment));
    }

    return EncodedPrompt{
        .token_ids = out_tokens.first(total_tokens),
        .segments = out_segments.empty()
                        ? std::span<const PromptSegment>{}
                        : out_segments.first(built_segments.size()),
        .reused_prefix_tokens = reused_prefix_tokens,
        .reused_segments = reused_seg_count > 0};
  } catch (const ScratchBudget::Exhausted&) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "encoding scratch budget exceeded");
  }
}

}  // namespace metallm::tokenizer
