#ifndef METALLM_TESTS_SUPPORT_SAFETENSORS_BUILDER_HPP_
#define METALLM_TESTS_SUPPORT_SAFETENSORS_BUILDER_HPP_

// Test-only safetensors writer (safetensors README, "Format"): 8-byte
// little-endian header length, JSON header, data region.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "support/fixtures.hpp"

namespace metallm::testing {

// `header` is written verbatim, followed by `data_bytes` patterned bytes.
inline std::vector<std::byte> safetensors_file(std::string_view header,
                                               std::size_t data_bytes) {
  Bytes b;
  b.put<std::uint64_t>(header.size()).raw(header);
  for (std::size_t i = 0; i < data_bytes; ++i) {
    b.put(static_cast<std::uint8_t>(i & 0xFFU));
  }
  return b.take();
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_SAFETENSORS_BUILDER_HPP_
