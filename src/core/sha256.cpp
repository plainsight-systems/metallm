#include "core/sha256.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <limits>
#include <string>

namespace metallm::internal {

namespace {

// CommonCrypto takes CC_LONG (32-bit) lengths; feed large spans in pieces.
template <class Update>
void feed(std::span<const std::byte> bytes, Update update) {
  constexpr std::size_t kMaxChunk = std::numeric_limits<CC_LONG>::max();
  while (!bytes.empty()) {
    const std::size_t chunk =
        bytes.size() < kMaxChunk ? bytes.size() : kMaxChunk;
    update(bytes.data(), static_cast<CC_LONG>(chunk));
    bytes = bytes.subspan(chunk);
  }
}

int hex_value(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

}  // namespace

struct Sha256Hasher::Context {
  CC_SHA256_CTX ctx;
};

Sha256Hasher::Sha256Hasher() : context_(std::make_unique<Context>()) {
  CC_SHA256_Init(&context_->ctx);
}

Sha256Hasher::~Sha256Hasher() = default;

void Sha256Hasher::update(std::span<const std::byte> bytes) {
  feed(bytes, [this](const void* data, CC_LONG length) {
    CC_SHA256_Update(&context_->ctx, data, length);
  });
}

Digest256 Sha256Hasher::finish() {
  Digest256 digest{};
  CC_SHA256_Final(digest.data(), &context_->ctx);
  return digest;
}

struct GitBlobSha1Hasher::Context {
  CC_SHA1_CTX ctx;
};

GitBlobSha1Hasher::GitBlobSha1Hasher(std::uint64_t length)
    : context_(std::make_unique<Context>()) {
  // SHA-1 is required here only to match git object IDs published by the
  // source; it is never used as the artifact's own content digest.
  CC_SHA1_Init(
      &context_->ctx);  // NOLINT(clang-diagnostic-deprecated-declarations)
  const std::string header = "blob " + std::to_string(length) + '\0';
  CC_SHA1_Update(
      &context_->ctx,
      header.data(),  // NOLINT(clang-diagnostic-deprecated-declarations)
      static_cast<CC_LONG>(header.size()));
}

GitBlobSha1Hasher::~GitBlobSha1Hasher() = default;

void GitBlobSha1Hasher::update(std::span<const std::byte> bytes) {
  feed(bytes, [this](const void* data, CC_LONG length) {
    CC_SHA1_Update(&context_->ctx, data,
                   length);  // NOLINT(clang-diagnostic-deprecated-declarations)
  });
}

std::array<std::uint8_t, 20> GitBlobSha1Hasher::finish() {
  std::array<std::uint8_t, 20> digest{};
  CC_SHA1_Final(
      digest.data(),
      &context_->ctx);  // NOLINT(clang-diagnostic-deprecated-declarations)
  return digest;
}

Digest256 sha256(std::span<const std::byte> bytes) {
  Sha256Hasher hasher;
  hasher.update(bytes);
  return hasher.finish();
}

std::string to_hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string hex;
  hex.reserve(bytes.size() * 2);
  for (const std::uint8_t byte : bytes) {
    hex.push_back(kDigits[byte >> 4U]);
    hex.push_back(kDigits[byte & 0x0FU]);
  }
  return hex;
}

template <std::size_t N>
std::optional<std::array<std::uint8_t, N>> from_hex(std::string_view hex) {
  if (hex.size() != 2 * N) {
    return std::nullopt;
  }
  std::array<std::uint8_t, N> bytes{};
  for (std::size_t i = 0; i < N; ++i) {
    const int high = hex_value(hex[2 * i]);
    const int low = hex_value(hex[2 * i + 1]);
    if (high < 0 || low < 0) {
      return std::nullopt;
    }
    bytes[i] = static_cast<std::uint8_t>((high << 4) | low);
  }
  return bytes;
}

template std::optional<std::array<std::uint8_t, 32>> from_hex<32>(
    std::string_view);
template std::optional<std::array<std::uint8_t, 20>> from_hex<20>(
    std::string_view);

}  // namespace metallm::internal
