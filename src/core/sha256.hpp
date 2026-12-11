#ifndef METALLM_SRC_CORE_SHA256_HPP_
#define METALLM_SRC_CORE_SHA256_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace metallm::internal {

using Digest256 = std::array<std::uint8_t, 32>;

// Incremental SHA-256 (CommonCrypto). Feeding the same bytes in any chunking
// yields the same digest.
class Sha256Hasher {
 public:
  Sha256Hasher();
  ~Sha256Hasher();
  Sha256Hasher(const Sha256Hasher&) = delete;
  Sha256Hasher& operator=(const Sha256Hasher&) = delete;

  void update(std::span<const std::byte> bytes);
  Digest256 finish();

 private:
  struct Context;
  std::unique_ptr<Context> context_;
};

// Incremental git blob SHA-1 ("blob <length>\0" prefix), used to verify Hugging
// Face object IDs for non-LFS files.
class GitBlobSha1Hasher {
 public:
  explicit GitBlobSha1Hasher(std::uint64_t length);
  ~GitBlobSha1Hasher();
  GitBlobSha1Hasher(const GitBlobSha1Hasher&) = delete;
  GitBlobSha1Hasher& operator=(const GitBlobSha1Hasher&) = delete;

  void update(std::span<const std::byte> bytes);
  std::array<std::uint8_t, 20> finish();

 private:
  struct Context;
  std::unique_ptr<Context> context_;
};

Digest256 sha256(std::span<const std::byte> bytes);

std::string to_hex(std::span<const std::uint8_t> bytes);

// Parses exactly 2 * N lowercase or uppercase hex characters.
template <std::size_t N>
std::optional<std::array<std::uint8_t, N>> from_hex(std::string_view hex);

extern template std::optional<std::array<std::uint8_t, 32>> from_hex<32>(
    std::string_view);
extern template std::optional<std::array<std::uint8_t, 20>> from_hex<20>(
    std::string_view);

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_SHA256_HPP_
