#ifndef METALLM_SRC_CORE_PROTOBUF_HPP_
#define METALLM_SRC_CORE_PROTOBUF_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "metallm/core/error.hpp"

namespace metallm::internal {

// One decoded protobuf field. For length-delimited fields `bytes` borrows the
// payload and `offset` is its absolute position in the outermost buffer, so
// readers can record file ranges for embedded tensor data.
struct ProtoField {
  enum class WireType : std::uint8_t {
    kVarint = 0,
    kFixed64 = 1,
    kLengthDelimited = 2,
    kFixed32 = 5,
  };
  std::uint32_t number;
  WireType wire_type;
  std::uint64_t varint = 0;  // kVarint, kFixed64 and kFixed32 values.
  std::span<const std::byte> bytes;
  std::uint64_t offset = 0;

  std::string_view text() const {
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
  }
};

// Sequential wire-format decoder over one message. Groups (wire types 3 and
// 4) are rejected as unsupported. Callers bound nesting by passing depth.
class ProtoReader {
 public:
  ProtoReader(std::span<const std::byte> message, std::uint64_t base_offset,
              Stage stage, std::string file)
      : message_(message),
        base_offset_(base_offset),
        stage_(stage),
        file_(std::move(file)) {}

  bool done() const { return position_ >= message_.size(); }

  // Decodes the next field. Precondition: !done().
  Result<ProtoField> next();

  // A reader over a length-delimited field's payload.
  ProtoReader nested(const ProtoField& field) const {
    return ProtoReader(field.bytes, field.offset, stage_, file_);
  }

  std::unexpected<Error> malformed(std::string detail) const;

  const std::string& file() const { return file_; }
  Stage stage() const { return stage_; }

 private:
  Result<std::uint64_t> read_varint();

  std::span<const std::byte> message_;
  std::uint64_t base_offset_;
  std::size_t position_ = 0;
  Stage stage_;
  std::string file_;
};

// Decodes the varints of a packed repeated field.
Result<std::vector<std::uint64_t>> decode_packed_varints(
    const ProtoField& field, std::uint64_t max_count, Stage stage,
    const std::string& file);

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_PROTOBUF_HPP_
