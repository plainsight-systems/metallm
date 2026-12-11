#include "core/protobuf.hpp"

#include <cstring>
#include <vector>

#include "core/errors.hpp"

namespace metallm::internal {

std::unexpected<Error> ProtoReader::malformed(std::string detail) const {
  return fail(stage_, ErrorCode::kMalformed,
              "protobuf " + std::move(detail) + " at offset " +
                  std::to_string(base_offset_ + position_),
              file_);
}

Result<std::uint64_t> ProtoReader::read_varint() {
  std::uint64_t value = 0;
  for (unsigned shift = 0; shift < 64; shift += 7) {
    if (position_ >= message_.size()) {
      return malformed("truncated varint");
    }
    const auto byte = static_cast<std::uint8_t>(message_[position_++]);
    if (shift == 63 && byte > 1) {
      return malformed("varint overflow");
    }
    value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
    if ((byte & 0x80U) == 0) {
      return value;
    }
  }
  return malformed("varint too long");
}

Result<ProtoField> ProtoReader::next() {
  auto key = read_varint();
  if (!key) {
    return std::unexpected(key.error());
  }
  const std::uint64_t number = *key >> 3U;
  const auto wire = static_cast<std::uint8_t>(*key & 0x7U);
  if (number == 0 || number > 0x1FFFFFFFU) {
    return malformed("invalid field number");
  }
  ProtoField field{.number = static_cast<std::uint32_t>(number),
                   .wire_type = ProtoField::WireType::kVarint,
                   .varint = 0,
                   .bytes = {},
                   .offset = 0};
  switch (wire) {
    case 0: {
      auto value = read_varint();
      if (!value) {
        return std::unexpected(value.error());
      }
      field.varint = *value;
      return field;
    }
    case 1:
    case 5: {
      const std::size_t width = wire == 1 ? 8 : 4;
      if (message_.size() - position_ < width) {
        return malformed("truncated fixed field");
      }
      std::uint64_t value = 0;
      std::memcpy(&value, message_.data() + position_, width);
      position_ += width;
      field.wire_type = wire == 1 ? ProtoField::WireType::kFixed64
                                  : ProtoField::WireType::kFixed32;
      field.varint = value;
      return field;
    }
    case 2: {
      auto length = read_varint();
      if (!length) {
        return std::unexpected(length.error());
      }
      if (*length > message_.size() - position_) {
        return malformed("length-delimited field exceeds message");
      }
      field.wire_type = ProtoField::WireType::kLengthDelimited;
      field.offset = base_offset_ + position_;
      field.bytes = message_.subspan(position_, *length);
      position_ += *length;
      return field;
    }
    case 3:
    case 4:
      return fail(stage_, ErrorCode::kUnsupported,
                  "protobuf groups are not supported", file_);
    default:
      return malformed("invalid wire type");
  }
}

Result<std::vector<std::uint64_t>> decode_packed_varints(
    const ProtoField& field, std::uint64_t max_count, Stage stage,
    const std::string& file) {
  std::vector<std::uint64_t> values;
  ProtoReader reader(field.bytes, field.offset, stage, file);
  // Reuse the varint decoder by framing each value as field 1.
  std::size_t position = 0;
  while (position < field.bytes.size()) {
    if (values.size() >= max_count) {
      return fail(stage, ErrorCode::kLimitExceeded,
                  "packed field exceeds element limit", file);
    }
    std::uint64_t value = 0;
    bool complete = false;
    for (unsigned shift = 0; shift < 64 && position < field.bytes.size();
         shift += 7) {
      const auto byte = static_cast<std::uint8_t>(field.bytes[position++]);
      value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
      if ((byte & 0x80U) == 0) {
        complete = true;
        break;
      }
    }
    if (!complete) {
      return reader.malformed("truncated packed varint");
    }
    values.push_back(value);
  }
  return values;
}

}  // namespace metallm::internal
