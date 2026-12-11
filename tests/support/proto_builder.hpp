#ifndef METALLM_TESTS_SUPPORT_PROTO_BUILDER_HPP_
#define METALLM_TESTS_SUPPORT_PROTO_BUILDER_HPP_

// Test-only protobuf wire-format writer for building ONNX and Core ML
// fixtures in tests. Field numbers are supplied by each test, citing the
// .proto definition they come from.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

namespace metallm::testing {

// Methods take (field number, value) in wire-format order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
class ProtoWriter {
 public:
  ProtoWriter& varint(std::uint32_t field, std::uint64_t value) {
    key(field, 0);
    raw_varint(value);
    return *this;
  }
  ProtoWriter& sint(std::uint32_t field, std::int64_t value) {
    return varint(field, std::bit_cast<std::uint64_t>(value));
  }
  ProtoWriter& fixed32(std::uint32_t field, std::uint32_t bits) {
    key(field, 5);
    for (int i = 0; i < 4; ++i) {
      out_.push_back(static_cast<std::byte>((bits >> (8 * i)) & 0xFFU));
    }
    return *this;
  }
  ProtoWriter& f32(std::uint32_t field, float value) {
    return fixed32(field, std::bit_cast<std::uint32_t>(value));
  }
  ProtoWriter& bytes(std::uint32_t field, std::span<const std::byte> data) {
    key(field, 2);
    raw_varint(data.size());
    out_.insert(out_.end(), data.begin(), data.end());
    return *this;
  }
  ProtoWriter& str(std::uint32_t field, std::string_view text) {
    return bytes(
        field, {reinterpret_cast<const std::byte*>(text.data()), text.size()});
  }
  ProtoWriter& message(std::uint32_t field, const ProtoWriter& inner) {
    return bytes(field, inner.data());
  }
  ProtoWriter& packed_varints(std::uint32_t field,
                              std::initializer_list<std::int64_t> values) {
    ProtoWriter payload;
    for (const std::int64_t v : values) {
      payload.raw_varint(std::bit_cast<std::uint64_t>(v));
    }
    return bytes(field, payload.data());
  }
  ProtoWriter& packed_floats(std::uint32_t field,
                             std::initializer_list<float> values) {
    std::vector<std::byte> payload;
    for (const float v : values) {
      const auto bits = std::bit_cast<std::uint32_t>(v);
      for (int i = 0; i < 4; ++i) {
        payload.push_back(static_cast<std::byte>((bits >> (8 * i)) & 0xFFU));
      }
    }
    return bytes(field, payload);
  }
  // Appends already-encoded bytes (used to build malformed input).
  ProtoWriter& append(std::span<const std::byte> data) {
    out_.insert(out_.end(), data.begin(), data.end());
    return *this;
  }

  const std::vector<std::byte>& data() const { return out_; }
  std::size_t size() const { return out_.size(); }

 private:
  void key(std::uint32_t field, unsigned wire) {
    raw_varint((static_cast<std::uint64_t>(field) << 3U) | wire);
  }
  void raw_varint(std::uint64_t value) {
    while (value >= 0x80U) {
      out_.push_back(static_cast<std::byte>((value & 0x7FU) | 0x80U));
      value >>= 7U;
    }
    out_.push_back(static_cast<std::byte>(value));
  }

  std::vector<std::byte> out_;
};
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_PROTO_BUILDER_HPP_
