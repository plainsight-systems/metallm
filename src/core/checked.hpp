#ifndef METALLM_SRC_CORE_CHECKED_HPP_
#define METALLM_SRC_CORE_CHECKED_HPP_

#include <cstdint>
#include <optional>

namespace metallm::internal {

// Overflow-checked unsigned arithmetic. Every size and offset computed from
// untrusted input goes through these.
inline std::optional<std::uint64_t> checked_add(std::uint64_t a,
                                                std::uint64_t b) {
  std::uint64_t result = 0;
  if (__builtin_add_overflow(a, b, &result)) {
    return std::nullopt;
  }
  return result;
}

inline std::optional<std::uint64_t> checked_mul(std::uint64_t a,
                                                std::uint64_t b) {
  std::uint64_t result = 0;
  if (__builtin_mul_overflow(a, b, &result)) {
    return std::nullopt;
  }
  return result;
}

// True when [offset, offset + length) lies within [0, size). Parameter order
// follows the (offset, length) convention used for every range in the code.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline bool range_within(std::uint64_t offset, std::uint64_t length,
                         std::uint64_t size) {
  const auto end = checked_add(offset, length);
  return end.has_value() && *end <= size;
}

inline std::optional<std::uint64_t> align_up(std::uint64_t value,
                                             std::uint64_t alignment) {
  if (alignment == 0) {
    return std::nullopt;
  }
  const std::uint64_t remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  return checked_add(value, alignment - remainder);
}

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_CHECKED_HPP_
