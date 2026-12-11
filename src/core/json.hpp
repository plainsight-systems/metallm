#ifndef METALLM_SRC_CORE_JSON_HPP_
#define METALLM_SRC_CORE_JSON_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "metallm/core/error.hpp"

namespace metallm::internal {

// A parsed RFC 8259 value. Objects keep member order and never contain
// duplicate keys (the parser rejects them). Integers that fit are kept
// exactly; other numbers are doubles.
struct JsonValue {
  enum class Kind : std::uint8_t {
    kNull,
    kBool,
    kInteger,   // Negative integer in int64 range.
    kUnsigned,  // Non-negative integer in uint64 range.
    kDouble,
    kString,
    kArray,
    kObject,
  };
  using Member = std::pair<std::string, JsonValue>;

  Kind kind = Kind::kNull;
  bool boolean = false;
  std::int64_t integer = 0;
  std::uint64_t unsigned_integer = 0;
  double number = 0.0;
  std::string string;
  std::vector<JsonValue> items;
  std::vector<Member> members;

  bool is_object() const { return kind == Kind::kObject; }
  bool is_array() const { return kind == Kind::kArray; }
  bool is_string() const { return kind == Kind::kString; }
  bool is_number() const {
    return kind == Kind::kInteger || kind == Kind::kUnsigned ||
           kind == Kind::kDouble;
  }

  // Member lookup; null when absent or when this is not an object.
  const JsonValue* find(std::string_view key) const;

  std::optional<std::uint64_t> as_uint64() const;
  std::optional<std::int64_t> as_int64() const;
  std::optional<double> as_double() const;
  std::optional<bool> as_bool() const;
  const std::string* as_string() const;

  static JsonValue make_string(std::string text);
  static JsonValue make_unsigned(std::uint64_t value);
  static JsonValue make_integer(std::int64_t value);
  static JsonValue make_bool(bool value);
  static JsonValue make_array(std::vector<JsonValue> items);
  static JsonValue make_object(std::vector<Member> members);
};

struct JsonLimits {
  std::uint64_t max_bytes = 64U << 20U;
  std::uint32_t max_depth = 64;
  std::uint64_t max_values = 1U << 24U;
  std::uint64_t max_string_bytes = 16U << 20U;
};

// Parses exactly one JSON value surrounded by optional whitespace. The input
// must be valid UTF-8. Iterative: nesting depth is bounded by
// `limits.max_depth`, never by the call stack. Errors are kMalformed or
// kLimitExceeded, reported for `stage` and `file`.
Result<JsonValue> parse_json(std::string_view text, const JsonLimits& limits,
                             Stage stage, std::string_view file);

// Compact serialization in member order. Intended for values this library
// constructs (manifests); depth is that of the value.
std::string write_json(const JsonValue& value);

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_JSON_HPP_
