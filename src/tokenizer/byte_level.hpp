#ifndef METALLM_SRC_TOKENIZER_BYTE_LEVEL_HPP_
#define METALLM_SRC_TOKENIZER_BYTE_LEVEL_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace metallm::tokenizer::detail {

// Encodes one Unicode code point (<= U+10FFFF) into UTF-8.
inline void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

// GPT-2 ByteLevel reversible byte <-> Unicode code point mapping.
struct ByteLevelTables {
  std::array<std::uint32_t, 256> byte_to_cp{};
  std::array<std::string, 256> byte_to_utf8{};
  // All mapped code points are <= 323 (0x143).
  std::array<std::int16_t, 512> cp_to_byte{};

  ByteLevelTables() {
    cp_to_byte.fill(-1);
    std::array<bool, 256> direct{};
    auto mark = [&](std::uint32_t first, std::uint32_t last) {
      for (std::uint32_t b = first; b <= last; ++b) {
        direct[b] = true;
        byte_to_cp[b] = b;
      }
    };
    mark(0x21U, 0x7EU);  // '!' .. '~'
    mark(0xA1U, 0xACU);  // '¡' .. '¬'
    mark(0xAEU, 0xFFU);  // '®' .. 'ÿ'
    std::uint32_t next_cp = 256U;
    for (std::uint32_t b = 0; b < 256U; ++b) {
      if (!direct[b]) {
        byte_to_cp[b] = next_cp++;
      }
      append_utf8(byte_to_utf8[b], byte_to_cp[b]);
      cp_to_byte[byte_to_cp[b]] = static_cast<std::int16_t>(b);
    }
  }
};

inline const ByteLevelTables& byte_level_tables() {
  static const ByteLevelTables tables;
  return tables;
}

inline void byte_level_encode(std::string_view raw, auto& out) {
  const auto& t = byte_level_tables();
  out.clear();
  out.reserve(raw.size() * 2);
  for (const char ch : raw) {
    out.append(t.byte_to_utf8[static_cast<unsigned char>(ch)]);
  }
}

// Decodes a GPT-2 ByteLevel token string back to raw bytes. Any code point not
// in the GPT-2 map is passed through as UTF-8 verbatim.
inline void byte_level_decode(std::string_view token, std::string& out) {
  const auto& t = byte_level_tables();
  std::size_t i = 0;
  while (i < token.size()) {
    const unsigned char c0 = static_cast<unsigned char>(token[i]);
    std::uint32_t cp = 0;
    std::size_t len = 1;
    if (c0 < 0x80U) {
      cp = c0;
    } else if ((c0 & 0xE0U) == 0xC0U && i + 1 < token.size()) {
      cp = ((c0 & 0x1FU) << 6U) |
           (static_cast<unsigned char>(token[i + 1]) & 0x3FU);
      len = 2;
    } else if ((c0 & 0xF0U) == 0xE0U && i + 2 < token.size()) {
      cp = ((c0 & 0x0FU) << 12U) |
           ((static_cast<unsigned char>(token[i + 1]) & 0x3FU) << 6U) |
           (static_cast<unsigned char>(token[i + 2]) & 0x3FU);
      len = 3;
    } else if ((c0 & 0xF8U) == 0xF0U && i + 3 < token.size()) {
      cp = ((c0 & 0x07U) << 18U) |
           ((static_cast<unsigned char>(token[i + 1]) & 0x3FU) << 12U) |
           ((static_cast<unsigned char>(token[i + 2]) & 0x3FU) << 6U) |
           (static_cast<unsigned char>(token[i + 3]) & 0x3FU);
      len = 4;
    } else {
      out.push_back(static_cast<char>(c0));
      ++i;
      continue;
    }
    if (cp < t.cp_to_byte.size() && t.cp_to_byte[cp] >= 0) {
      out.push_back(static_cast<char>(t.cp_to_byte[cp]));
    } else {
      out.append(token.substr(i, len));
    }
    i += len;
  }
}

// Parses `<0xXX>` (exact 6-byte uppercase or lowercase hex byte token).
inline std::optional<std::uint8_t> parse_byte_fallback_token(
    std::string_view token) noexcept {
  if (token.size() != 6 || !token.starts_with("<0x") || token[5] != '>') {
    return std::nullopt;
  }
  auto hex = [](char ch) -> int {
    if (ch >= '0' && ch <= '9') {
      return ch - '0';
    }
    if (ch >= 'A' && ch <= 'F') {
      return 10 + (ch - 'A');
    }
    if (ch >= 'a' && ch <= 'f') {
      return 10 + (ch - 'a');
    }
    return -1;
  };
  const int hi = hex(token[3]);
  const int lo = hex(token[4]);
  if (hi < 0 || lo < 0) {
    return std::nullopt;
  }
  return static_cast<std::uint8_t>((hi << 4) | lo);
}

// Returns the byte length of the next UTF-8 code point starting at `s[pos]`,
// or 0 if invalid UTF-8.
inline std::size_t utf8_char_len(std::string_view s, std::size_t pos) noexcept {
  if (pos >= s.size()) {
    return 0;
  }
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (c0 < 0x80U) {
    return 1;
  }
  if (c0 >= 0xC2U && c0 <= 0xDFU) {
    if (pos + 1 < s.size() &&
        (static_cast<unsigned char>(s[pos + 1]) & 0xC0U) == 0x80U) {
      return 2;
    }
    return 0;
  }
  if (c0 >= 0xE0U && c0 <= 0xEFU) {
    if (pos + 2 < s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
      if ((c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U) {
        if (c0 == 0xE0U && c1 < 0xA0U) {
          return 0;  // Overlong.
        }
        if (c0 == 0xEDU && c1 >= 0xA0U) {
          return 0;  // Surrogate.
        }
        return 3;
      }
    }
    return 0;
  }
  if (c0 >= 0xF0U && c0 <= 0xF4U) {
    if (pos + 3 < s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
      const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
      if ((c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U &&
          (c3 & 0xC0U) == 0x80U) {
        if (c0 == 0xF0U && c1 < 0x90U) {
          return 0;  // Overlong.
        }
        if (c0 == 0xF4U && c1 >= 0x90U) {
          return 0;  // > U+10FFFF.
        }
        return 4;
      }
    }
    return 0;
  }
  return 0;
}

inline bool is_valid_utf8(std::string_view s) noexcept {
  std::size_t pos = 0;
  while (pos < s.size()) {
    const std::size_t len = utf8_char_len(s, pos);
    if (len == 0) {
      return false;
    }
    pos += len;
  }
  return true;
}

inline constexpr std::string_view kMetaspace = "\xE2\x96\x81";  // U+2581 '▁'

}  // namespace metallm::tokenizer::detail

#endif  // METALLM_SRC_TOKENIZER_BYTE_LEVEL_HPP_
