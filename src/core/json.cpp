#include "core/json.hpp"

#include <xlocale.h>

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <system_error>
#include <unordered_set>

#include "core/errors.hpp"

namespace metallm::internal {

const JsonValue* JsonValue::find(std::string_view key) const {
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

std::optional<std::uint64_t> JsonValue::as_uint64() const {
  if (kind == Kind::kUnsigned) {
    return unsigned_integer;
  }
  return std::nullopt;
}

std::optional<std::int64_t> JsonValue::as_int64() const {
  if (kind == Kind::kInteger) {
    return integer;
  }
  if (kind == Kind::kUnsigned &&
      unsigned_integer <= static_cast<std::uint64_t>(INT64_MAX)) {
    return static_cast<std::int64_t>(unsigned_integer);
  }
  return std::nullopt;
}

std::optional<double> JsonValue::as_double() const {
  switch (kind) {
    case Kind::kInteger:
      return static_cast<double>(integer);
    case Kind::kUnsigned:
      return static_cast<double>(unsigned_integer);
    case Kind::kDouble:
      return number;
    default:
      return std::nullopt;
  }
}

std::optional<bool> JsonValue::as_bool() const {
  if (kind == Kind::kBool) {
    return boolean;
  }
  return std::nullopt;
}

const std::string* JsonValue::as_string() const {
  return kind == Kind::kString ? &string : nullptr;
}

JsonValue JsonValue::make_string(std::string text) {
  JsonValue value;
  value.kind = Kind::kString;
  value.string = std::move(text);
  return value;
}

JsonValue JsonValue::make_unsigned(std::uint64_t number) {
  JsonValue value;
  value.kind = Kind::kUnsigned;
  value.unsigned_integer = number;
  return value;
}

JsonValue JsonValue::make_integer(std::int64_t number) {
  if (number >= 0) {
    return make_unsigned(static_cast<std::uint64_t>(number));
  }
  JsonValue value;
  value.kind = Kind::kInteger;
  value.integer = number;
  return value;
}

JsonValue JsonValue::make_bool(bool flag) {
  JsonValue value;
  value.kind = Kind::kBool;
  value.boolean = flag;
  return value;
}

JsonValue JsonValue::make_array(std::vector<JsonValue> elements) {
  JsonValue value;
  value.kind = Kind::kArray;
  value.items = std::move(elements);
  return value;
}

JsonValue JsonValue::make_object(std::vector<Member> entries) {
  JsonValue value;
  value.kind = Kind::kObject;
  value.members = std::move(entries);
  return value;
}

namespace {

class Parser {
 public:
  Parser(std::string_view text, const JsonLimits& limits, Stage stage,
         std::string_view file)
      : text_(text), limits_(limits), stage_(stage), file_(file) {}

  Result<JsonValue> parse();

 private:
  struct Frame {
    JsonValue* container;
    std::unordered_set<std::string> keys;  // Objects only.
  };

  std::unexpected<Error> error(std::string detail) const {
    return fail(
        stage_, ErrorCode::kMalformed,
        "JSON " + std::move(detail) + " at byte " + std::to_string(position_),
        std::string(file_));
  }
  std::unexpected<Error> limit(std::string detail) const {
    return fail(stage_, ErrorCode::kLimitExceeded, "JSON " + std::move(detail),
                std::string(file_));
  }

  void skip_whitespace() {
    while (position_ < text_.size()) {
      const char c = text_[position_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
        return;
      }
      ++position_;
    }
  }
  bool at_end() const { return position_ >= text_.size(); }
  char peek() const { return text_[position_]; }

  Result<void> count_value() {
    if (++values_ > limits_.max_values) {
      return limit("value count exceeds limit");
    }
    return {};
  }

  Result<void> parse_literal(std::string_view word);
  Result<std::string> parse_string();
  Result<void> parse_number(JsonValue& target);
  Result<void> append_utf8(std::string& out, std::uint32_t code_point);
  Result<std::uint32_t> parse_hex4();
  Result<JsonValue*> open_member(Frame& frame);

  std::string_view text_;
  const JsonLimits& limits_;
  Stage stage_;
  std::string_view file_;
  std::size_t position_ = 0;
  std::uint64_t values_ = 0;
};

Result<void> Parser::parse_literal(std::string_view word) {
  if (text_.substr(position_, word.size()) != word) {
    return error("invalid literal");
  }
  position_ += word.size();
  return {};
}

Result<std::uint32_t> Parser::parse_hex4() {
  if (text_.size() - position_ < 4) {
    return error("truncated \\u escape");
  }
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) {
    const char c = text_[position_++];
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

Result<void> Parser::append_utf8(std::string& out, std::uint32_t cp) {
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

// Length of a valid UTF-8 sequence starting at `p`, or 0 if invalid.
std::size_t utf8_sequence(std::string_view text, std::size_t p) {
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

Result<std::string> Parser::parse_string() {
  if (at_end() || peek() != '"') {
    return error("expected string");
  }
  ++position_;
  std::string out;
  while (true) {
    if (at_end()) {
      return error("unterminated string");
    }
    if (out.size() > limits_.max_string_bytes) {
      return limit("string exceeds limit");
    }
    const auto c = static_cast<unsigned char>(text_[position_]);
    if (c == '"') {
      ++position_;
      return out;
    }
    if (c < 0x20) {
      return error("control character in string");
    }
    if (c == '\\') {
      ++position_;
      if (at_end()) {
        return error("unterminated escape");
      }
      const char e = text_[position_++];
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
            if (text_.substr(position_, 2) != "\\u") {
              return error("unpaired high surrogate");
            }
            position_ += 2;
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
      ++position_;
      continue;
    }
    const std::size_t length = utf8_sequence(text_, position_);
    if (length == 0) {
      return error("invalid UTF-8");
    }
    out.append(text_.substr(position_, length));
    position_ += length;
  }
}

Result<void> Parser::parse_number(JsonValue& target) {
  const std::size_t start = position_;
  const auto digit = [&] {
    return !at_end() && peek() >= '0' && peek() <= '9';
  };
  bool negative = false;
  if (!at_end() && peek() == '-') {
    negative = true;
    ++position_;
  }
  if (!digit()) {
    return error("invalid number");
  }
  if (peek() == '0') {
    ++position_;
    if (digit()) {
      return error("leading zero in number");
    }
  } else {
    while (digit()) {
      ++position_;
    }
  }
  bool integral = true;
  if (!at_end() && peek() == '.') {
    integral = false;
    ++position_;
    if (!digit()) {
      return error("invalid fraction");
    }
    while (digit()) {
      ++position_;
    }
  }
  if (!at_end() && (peek() == 'e' || peek() == 'E')) {
    integral = false;
    ++position_;
    if (!at_end() && (peek() == '+' || peek() == '-')) {
      ++position_;
    }
    if (!digit()) {
      return error("invalid exponent");
    }
    while (digit()) {
      ++position_;
    }
  }
  const char* first = text_.data() + start;
  const char* last = text_.data() + position_;
  if (integral) {
    if (negative) {
      std::int64_t value = 0;
      const auto [ptr, ec] = std::from_chars(first, last, value);
      if (ec == std::errc() && ptr == last) {
        target.kind = JsonValue::Kind::kInteger;
        target.integer = value;
        return {};
      }
    } else {
      std::uint64_t value = 0;
      const auto [ptr, ec] = std::from_chars(first, last, value);
      if (ec == std::errc() && ptr == last) {
        target.kind = JsonValue::Kind::kUnsigned;
        target.unsigned_integer = value;
        return {};
      }
    }
  }
  // Floating-point from_chars needs macOS 26; strtod_l with the C locale
  // gives locale-independent parsing on the deployment target.
  static const locale_t c_locale = newlocale(LC_ALL_MASK, "C", nullptr);
  const std::string digits(first, last);
  char* end = nullptr;
  const double value = strtod_l(digits.c_str(), &end, c_locale);
  if (end != digits.c_str() + digits.size() || !std::isfinite(value)) {
    return error("number out of range");
  }
  target.kind = JsonValue::Kind::kDouble;
  target.number = value;
  return {};
}

// Parses `"key":` inside an open object and returns the new member's value.
Result<JsonValue*> Parser::open_member(Frame& frame) {
  skip_whitespace();
  auto key = parse_string();
  if (!key) {
    return std::unexpected(key.error());
  }
  if (!frame.keys.insert(*key).second) {
    return error("duplicate object key \"" + *key + "\"");
  }
  skip_whitespace();
  if (at_end() || peek() != ':') {
    return error("expected ':'");
  }
  ++position_;
  auto& member =
      frame.container->members.emplace_back(std::move(*key), JsonValue{});
  return &member.second;
}

Result<JsonValue> Parser::parse() {
  if (text_.size() > limits_.max_bytes) {
    return limit("document exceeds size limit");
  }
  JsonValue root;
  std::vector<Frame> frames;
  JsonValue* target = &root;

  while (true) {
    // Parse one value into *target.
    skip_whitespace();
    if (at_end()) {
      return error("unexpected end of input");
    }
    if (auto counted = count_value(); !counted) {
      return std::unexpected(counted.error());
    }
    const char c = peek();
    bool opened = false;
    if (c == '{' || c == '[') {
      if (frames.size() >= limits_.max_depth) {
        return limit("nesting exceeds depth limit");
      }
      ++position_;
      target->kind =
          c == '{' ? JsonValue::Kind::kObject : JsonValue::Kind::kArray;
      frames.push_back(Frame{.container = target, .keys = {}});
      skip_whitespace();
      const char close = c == '{' ? '}' : ']';
      if (!at_end() && peek() == close) {
        ++position_;
        frames.pop_back();
      } else if (c == '{') {
        auto member = open_member(frames.back());
        if (!member) {
          return std::unexpected(member.error());
        }
        target = *member;
        opened = true;
      } else {
        target = &target->items.emplace_back();
        opened = true;
      }
    } else if (c == '"') {
      auto text = parse_string();
      if (!text) {
        return std::unexpected(text.error());
      }
      target->kind = JsonValue::Kind::kString;
      target->string = std::move(*text);
    } else if (c == 't' || c == 'f') {
      const bool flag = c == 't';
      if (auto ok = parse_literal(flag ? "true" : "false"); !ok) {
        return std::unexpected(ok.error());
      }
      target->kind = JsonValue::Kind::kBool;
      target->boolean = flag;
    } else if (c == 'n') {
      if (auto ok = parse_literal("null"); !ok) {
        return std::unexpected(ok.error());
      }
      target->kind = JsonValue::Kind::kNull;
    } else {
      if (auto ok = parse_number(*target); !ok) {
        return std::unexpected(ok.error());
      }
    }
    if (opened) {
      continue;
    }

    // A value is complete; continue the enclosing container.
    bool next_value = false;
    while (!next_value) {
      skip_whitespace();
      if (frames.empty()) {
        if (!at_end()) {
          return error("trailing characters");
        }
        return root;
      }
      if (at_end()) {
        return error("unexpected end of input");
      }
      Frame& frame = frames.back();
      const bool object = frame.container->is_object();
      const char d = peek();
      if (d == ',') {
        ++position_;
        if (object) {
          auto member = open_member(frame);
          if (!member) {
            return std::unexpected(member.error());
          }
          target = *member;
        } else {
          target = &frame.container->items.emplace_back();
        }
        next_value = true;
      } else if (d == (object ? '}' : ']')) {
        ++position_;
        frames.pop_back();
      } else {
        return error(object ? "expected ',' or '}'" : "expected ',' or ']'");
      }
    }
  }
}

void write_string(std::string& out, std::string_view text) {
  out.push_back('"');
  for (const char c : text) {
    const auto u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (u < 0x20) {
      static constexpr char kDigits[] = "0123456789abcdef";
      out += "\\u00";
      out.push_back(kDigits[u >> 4U]);
      out.push_back(kDigits[u & 0x0FU]);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
}

void write_value(std::string& out, const JsonValue& value) {
  switch (value.kind) {
    case JsonValue::Kind::kNull:
      out += "null";
      break;
    case JsonValue::Kind::kBool:
      out += value.boolean ? "true" : "false";
      break;
    case JsonValue::Kind::kInteger:
      out += std::to_string(value.integer);
      break;
    case JsonValue::Kind::kUnsigned:
      out += std::to_string(value.unsigned_integer);
      break;
    case JsonValue::Kind::kDouble: {
      char buffer[64];
      const auto [ptr, ec] =
          std::to_chars(buffer, buffer + sizeof(buffer), value.number);
      out.append(buffer, ec == std::errc() ? ptr : buffer);
      break;
    }
    case JsonValue::Kind::kString:
      write_string(out, value.string);
      break;
    case JsonValue::Kind::kArray: {
      out.push_back('[');
      bool first = true;
      for (const auto& item : value.items) {
        if (!first) {
          out.push_back(',');
        }
        first = false;
        write_value(out, item);
      }
      out.push_back(']');
      break;
    }
    case JsonValue::Kind::kObject: {
      out.push_back('{');
      bool first = true;
      for (const auto& [key, member] : value.members) {
        if (!first) {
          out.push_back(',');
        }
        first = false;
        write_string(out, key);
        out.push_back(':');
        write_value(out, member);
      }
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

Result<JsonValue> parse_json(std::string_view text, const JsonLimits& limits,
                             Stage stage, std::string_view file) {
  return Parser(text, limits, stage, file).parse();
}

std::string write_json(const JsonValue& value) {
  std::string out;
  write_value(out, value);
  return out;
}

}  // namespace metallm::internal
