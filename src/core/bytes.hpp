#ifndef METALLM_SRC_CORE_BYTES_HPP_
#define METALLM_SRC_CORE_BYTES_HPP_

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "core/errors.hpp"
#include "metallm/core/error.hpp"

namespace metallm::internal {

// Bounds-checked little-endian reads over borrowed bytes. Every read either
// succeeds completely or returns kMalformed naming the offset; the position
// does not advance on failure.
class ByteReader {
 public:
  ByteReader(std::span<const std::byte> bytes, Stage stage, std::string file)
      : bytes_(bytes), stage_(stage), file_(std::move(file)) {}

  std::uint64_t position() const { return position_; }
  std::uint64_t remaining() const { return bytes_.size() - position_; }
  std::span<const std::byte> bytes() const { return bytes_; }

  template <class T>
    requires std::is_integral_v<T> || std::is_floating_point_v<T>
  Result<T> read() {
    if (remaining() < sizeof(T)) {
      return truncated(sizeof(T));
    }
    T value{};
    std::memcpy(&value, bytes_.data() + position_, sizeof(T));
    static_assert(std::endian::native == std::endian::little);
    position_ += sizeof(T);
    return value;
  }

  Result<std::span<const std::byte>> take(std::uint64_t count) {
    if (remaining() < count) {
      return truncated(count);
    }
    auto result = bytes_.subspan(position_, count);
    position_ += count;
    return result;
  }

  Result<std::string_view> take_string(std::uint64_t count) {
    auto bytes = take(count);
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    return std::string_view(reinterpret_cast<const char*>(bytes->data()),
                            bytes->size());
  }

  Result<void> seek(std::uint64_t position) {
    if (position > bytes_.size()) {
      return fail(stage_, ErrorCode::kMalformed,
                  "seek past end to offset " + std::to_string(position), file_);
    }
    position_ = position;
    return {};
  }

  std::unexpected<Error> malformed(std::string detail) const {
    return fail(stage_, ErrorCode::kMalformed,
                std::move(detail) + " at offset " + std::to_string(position_),
                file_);
  }

 private:
  std::unexpected<Error> truncated(std::uint64_t wanted) const {
    return malformed("truncated: needed " + std::to_string(wanted) +
                     " bytes, " + std::to_string(remaining()) + " remain");
  }

  std::span<const std::byte> bytes_;
  std::uint64_t position_ = 0;
  Stage stage_;
  std::string file_;
};

inline std::string_view as_chars(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

inline std::span<const std::byte> as_bytes(std::string_view text) {
  return {reinterpret_cast<const std::byte*>(text.data()), text.size()};
}

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_BYTES_HPP_
