#ifndef METALLM_TESTS_SUPPORT_MINIMAL_TOKENIZER_FIXTURE_HPP_
#define METALLM_TESTS_SUPPORT_MINIMAL_TOKENIZER_FIXTURE_HPP_

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace metallm::testing {

// Shared minimal byte-level Qwen3 `tokenizer.json` generator used across
// planner, session, and GPU integration tests so tokenizer fixtures are not
// duplicated across suites.
// Base tokens: 0..255 = GPT-2 byte-level symbols; 256..260 = Qwen3 specials
// (<|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>). Optional
// `extra_added_tokens` appends additional added tokens starting at id 261.
inline std::string minimal_qwen3_tokenizer_json(
    std::span<const std::pair<std::string_view, bool>> extra_added_tokens =
        {}) {
  static constexpr auto kByteToCp = [] {
    std::array<std::uint32_t, 256> table{};
    std::array<bool, 256> direct{};
    for (std::uint32_t b = 0x21; b <= 0x7E; ++b) {
      direct[b] = true;
      table[b] = b;
    }
    for (std::uint32_t b = 0xA1; b <= 0xAC; ++b) {
      direct[b] = true;
      table[b] = b;
    }
    for (std::uint32_t b = 0xAE; b <= 0xFF; ++b) {
      direct[b] = true;
      table[b] = b;
    }
    std::uint32_t next = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
      if (!direct[b]) {
        table[b] = next++;
      }
    }
    return table;
  }();

  const auto escape_cp = [](std::uint32_t cp) -> std::string {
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

  std::string json = R"({
    "normalizer": {"type": "NFC"},
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "decoder": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "added_tokens": [
      {"id": 256, "content": "<|endoftext|>", "special": true},
      {"id": 257, "content": "<|im_start|>", "special": true},
      {"id": 258, "content": "<|im_end|>", "special": true},
      {"id": 259, "content": "<think>", "special": false},
      {"id": 260, "content": "</think>", "special": false})";
  std::uint32_t next_id = 261;
  for (const auto& [content, is_special] : extra_added_tokens) {
    json.append(",\n      {\"id\": ");
    json.append(std::to_string(next_id++));
    json.append(", \"content\": \"");
    for (const char ch : content) {
      if (ch == '"' || ch == '\\') {
        json.push_back('\\');
      }
      json.push_back(ch);
    }
    json.append("\", \"special\": ");
    json.append(is_special ? "true" : "false");
    json.push_back('}');
  }
  json.append(R"(
    ],
    "model": {"type": "BPE", "vocab": {)");
  for (std::uint32_t b = 0; b < 256; ++b) {
    if (b > 0) {
      json.push_back(',');
    }
    json.append("\"" + escape_cp(kByteToCp[b]) + "\":" + std::to_string(b));
  }
  json.append(R"(}, "merges": []}})");
  return json;
}

inline std::string minimal_qwen3_tokenizer_config_json() {
  return R"({"chat_template": "{% include 'metallm/qwen3' %}"})";
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_MINIMAL_TOKENIZER_FIXTURE_HPP_
