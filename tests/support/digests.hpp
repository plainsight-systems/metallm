#ifndef METALLM_TESTS_SUPPORT_DIGESTS_HPP_
#define METALLM_TESTS_SUPPORT_DIGESTS_HPP_

// Test-only digest oracle. Computes SHA-256 and git blob SHA-1 with the
// platform's CommonCrypto, independently of the library's own hashing, so
// tests compare library digests against an external implementation. Never
// linked into the library.

#include <CommonCrypto/CommonDigest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace metallm::testing {

template <std::size_t N>
std::string hex_of(const std::array<std::uint8_t, N>& digest) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(2 * N);
  for (const std::uint8_t byte : digest) {
    out.push_back(kDigits[byte >> 4U]);
    out.push_back(kDigits[byte & 0xFU]);
  }
  return out;
}

inline std::array<std::uint8_t, CC_SHA256_DIGEST_LENGTH> sha256_of(
    std::string_view text) {
  std::array<std::uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256(text.data(), static_cast<CC_LONG>(text.size()), digest.data());
  return digest;
}

inline std::string sha256_hex(std::string_view text) {
  return hex_of(sha256_of(text));
}

// The object ID git assigns a file: SHA-1 of "blob <size>\0<content>".
inline std::string git_blob_sha1_hex(std::string_view text) {
  const std::string object =
      "blob " + std::to_string(text.size()) + '\0' + std::string(text);
  std::array<std::uint8_t, CC_SHA1_DIGEST_LENGTH> digest{};
  // Git object IDs are SHA-1 by definition; this is not a security use.
  CC_SHA1(object.data(), static_cast<CC_LONG>(object.size()), digest.data());
  return hex_of(digest);
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_DIGESTS_HPP_
