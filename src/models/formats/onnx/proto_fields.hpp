#ifndef METALLM_SRC_MODELS_FORMATS_ONNX_PROTO_FIELDS_HPP_
#define METALLM_SRC_MODELS_FORMATS_ONNX_PROTO_FIELDS_HPP_

// Field-level helpers shared by the protobuf-based readers (ONNX and Core
// ML). They interpret one decoded ProtoField according to the declared proto
// type and accept both the packed and the unpacked encoding of repeated
// scalars, as every conforming protobuf parser must.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/errors.hpp"
#include "core/protobuf.hpp"

namespace metallm::models::formats::proto {

using internal::ProtoField;
using internal::ProtoReader;
using WireType = internal::ProtoField::WireType;

inline Result<void> expect_wire(const ProtoReader& reader,
                                const ProtoField& field, WireType wire) {
  if (field.wire_type != wire) {
    return reader.malformed("field " + std::to_string(field.number) +
                            " has an unexpected wire type");
  }
  return {};
}

// A length-delimited UTF-8 string or bytes field, bounded by `max_bytes`.
inline Result<std::string> string_field(const ProtoReader& reader,
                                        const ProtoField& field,
                                        std::uint64_t max_bytes) {
  if (auto ok = expect_wire(reader, field, WireType::kLengthDelimited); !ok) {
    return std::unexpected(ok.error());
  }
  if (field.bytes.size() > max_bytes) {
    return internal::fail(reader.stage(), ErrorCode::kLimitExceeded,
                          "string field exceeds the string limit",
                          reader.file());
  }
  return std::string(field.text());
}

inline Result<std::uint64_t> varint_field(const ProtoReader& reader,
                                          const ProtoField& field) {
  if (auto ok = expect_wire(reader, field, WireType::kVarint); !ok) {
    return std::unexpected(ok.error());
  }
  return field.varint;
}

// Counts the varints of a packed payload; nullopt when the last one is not
// terminated or one is longer than ten bytes.
inline std::optional<std::uint64_t> count_varints(
    std::span<const std::byte> payload) {
  std::uint64_t count = 0;
  unsigned length = 0;
  for (const std::byte byte : payload) {
    ++length;
    if (length > 10) {
      return std::nullopt;
    }
    if ((static_cast<std::uint8_t>(byte) & 0x80U) == 0) {
      ++count;
      length = 0;
    }
  }
  if (length != 0) {
    return std::nullopt;
  }
  return count;
}

// Appends the values of a repeated varint-typed field (int32, int64, uint64,
// bool, enum) given as one unpacked value or one packed run.
inline Result<void> append_varints(const ProtoReader& reader,
                                   const ProtoField& field,
                                   std::uint64_t max_count,
                                   std::vector<std::uint64_t>& out) {
  if (field.wire_type == WireType::kVarint) {
    if (out.size() >= max_count) {
      return internal::fail(reader.stage(), ErrorCode::kLimitExceeded,
                            "repeated field exceeds the array limit",
                            reader.file());
    }
    out.push_back(field.varint);
    return {};
  }
  if (field.wire_type != WireType::kLengthDelimited) {
    return reader.malformed(
        "repeated varint field has an unexpected wire type");
  }
  const std::uint64_t remaining =
      max_count > out.size() ? max_count - out.size() : 0;
  auto values = internal::decode_packed_varints(field, remaining,
                                                reader.stage(), reader.file());
  if (!values) {
    return std::unexpected(values.error());
  }
  out.insert(out.end(), values->begin(), values->end());
  return {};
}

// Appends the values of a repeated fixed-width field (float, double, fixed32,
// fixed64): `width` is 4 or 8 bytes. Values are returned as raw bits.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
inline Result<void> append_fixed(const ProtoReader& reader,
                                 const ProtoField& field, unsigned width,
                                 std::uint64_t max_count,
                                 std::vector<std::uint64_t>& out) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const WireType single = width == 4 ? WireType::kFixed32 : WireType::kFixed64;
  if (field.wire_type == single) {
    if (out.size() >= max_count) {
      return internal::fail(reader.stage(), ErrorCode::kLimitExceeded,
                            "repeated field exceeds the array limit",
                            reader.file());
    }
    out.push_back(field.varint);
    return {};
  }
  if (field.wire_type != WireType::kLengthDelimited ||
      field.bytes.size() % width != 0) {
    return reader.malformed("repeated fixed-width field is malformed");
  }
  const std::uint64_t count = field.bytes.size() / width;
  if (count > max_count || out.size() > max_count - count) {
    return internal::fail(reader.stage(), ErrorCode::kLimitExceeded,
                          "repeated field exceeds the array limit",
                          reader.file());
  }
  for (std::uint64_t i = 0; i < count; ++i) {
    std::uint64_t value = 0;
    for (unsigned b = 0; b < width; ++b) {
      value |= static_cast<std::uint64_t>(
                   static_cast<std::uint8_t>(field.bytes[i * width + b]))
               << (8 * b);
    }
    out.push_back(value);
  }
  return {};
}

inline double float_from_bits(std::uint64_t bits) {
  return static_cast<double>(
      std::bit_cast<float>(static_cast<std::uint32_t>(bits)));
}

inline double double_from_bits(std::uint64_t bits) {
  return std::bit_cast<double>(bits);
}

// Two's-complement reinterpretation of a varint carrying an int32 or int64.
inline std::int64_t signed_from_varint(std::uint64_t value) {
  return std::bit_cast<std::int64_t>(value);
}

}  // namespace metallm::models::formats::proto

#endif  // METALLM_SRC_MODELS_FORMATS_ONNX_PROTO_FIELDS_HPP_
