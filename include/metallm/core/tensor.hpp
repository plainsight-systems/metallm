#ifndef METALLM_CORE_TENSOR_HPP_
#define METALLM_CORE_TENSOR_HPP_

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"

namespace metallm {

// Source element encodings across the supported containers. Readers record
// the encoding found in the file; they never convert. Block-quantized
// encodings carry scales and other auxiliary fields inside each block.
enum class Encoding : std::uint8_t {
  // Plain scalar encodings.
  kBool,
  kU4,
  kI4,
  kU8,
  kI8,
  kU16,
  kI16,
  kU32,
  kI32,
  kU64,
  kI64,
  kF16,
  kBF16,
  kF32,
  kF64,
  kF4E2M1,
  kF6E2M3,
  kF6E3M2,
  kF8E4M3,
  kF8E4M3Fnuz,
  kF8E5M2,
  kF8E5M2Fnuz,
  kF8E8M0,
  kComplex64,
  kComplex128,
  // GGML block encodings, as defined by ggml's type registry.
  kGgmlQ4_0,
  kGgmlQ4_1,
  kGgmlQ5_0,
  kGgmlQ5_1,
  kGgmlQ8_0,
  kGgmlQ8_1,
  kGgmlQ2K,
  kGgmlQ3K,
  kGgmlQ4K,
  kGgmlQ5K,
  kGgmlQ6K,
  kGgmlQ8K,
  kGgmlIq2Xxs,
  kGgmlIq2Xs,
  kGgmlIq3Xxs,
  kGgmlIq1S,
  kGgmlIq4Nl,
  kGgmlIq3S,
  kGgmlIq2S,
  kGgmlIq4Xs,
  kGgmlIq1M,
  kGgmlTq1_0,
  kGgmlTq2_0,
  kGgmlMxfp4,
  kGgmlNvfp4,
  kGgmlQ1_0,
  kGgmlQ2_0,
};

// Storage geometry of one encoding. A block holds `block_elements`
// consecutive elements of the innermost dimension in `block_bits` bits.
// Scalar encodings have block_elements == 1.
struct EncodingLayout {
  std::uint32_t block_elements;
  std::uint32_t block_bits;
};

EncodingLayout encoding_layout(Encoding encoding);
std::string_view encoding_name(Encoding encoding);

// Byte size of a densely packed tensor. Fails with kMalformed when the
// innermost dimension is not a multiple of the block size or the size is not
// a whole number of bytes, and kLimitExceeded on arithmetic overflow.
// `innermost` is the length of the dimension that blocks run along.
Result<std::uint64_t> packed_bytes(Encoding encoding, std::uint64_t innermost,
                                   std::uint64_t outer_elements);

// The order in which a container lists dimensions. Readers preserve it.
enum class DimensionOrder : std::uint8_t {
  kOutermostFirst,  // Row-major listing (safetensors, PyTorch, ONNX).
  kInnermostFirst,  // GGML `ne` listing (GGUF).
};

enum class ByteOrder : std::uint8_t { kLittle, kBig };

// A storage object: a contiguous byte range of one artifact file. Storages
// are the unit of sharing; tensors that refer to the same storage alias it
// explicitly.
struct StorageRange {
  std::uint32_t file_index;  // Index into the artifact manifest's files.
  std::uint64_t offset;      // Byte offset in that file.
  std::uint64_t length;      // Validated against the file's length.
  // kRaw bytes are the elements in the tensor's encoding and can be borrowed.
  // kPackedVarint bytes are a protobuf packed run of base-128 varints that
  // must be materialized: each varint becomes `varint_element_bytes` (1, 2, 4
  // or 8) little-endian bytes holding its low bits. A value that is neither
  // an unsigned value nor a sign-extended negative value of that width is
  // rejected. Packed fixed-width fields (float, double, fixed32, fixed64) are
  // already little-endian elements and are described as kRaw.
  // Materialization is bounded by the reader's decoded-storage limit.
  enum class Form : std::uint8_t { kRaw, kPackedVarint } form = Form::kRaw;
  std::uint8_t varint_element_bytes = 0;  // Set only for kPackedVarint.
  friend bool operator==(const StorageRange&, const StorageRange&) = default;
};

// One named tensor. Invariants established by the reader that produced it:
//  - `dims.size() <= kMaxTensorRank` and every product used below is checked.
//  - `byte_offset + byte_extent <= storages[storage].length`.
//  - Empty `strides` means densely packed in `order`; otherwise `strides`
//    has one element stride per dimension, in the same order as `dims`, and
//    every addressed element lies inside the extent.
//  - Block encodings are always densely packed.
struct TensorDescriptor {
  static constexpr std::size_t kMaxTensorRank = 8;

  std::string name;
  Encoding encoding;
  DimensionOrder order;
  ByteOrder byte_order = ByteOrder::kLittle;
  std::vector<std::uint64_t> dims;
  std::vector<std::int64_t> strides;  // Elements; empty when packed.
  std::uint32_t storage;              // Index into the owning set's storages.
  std::uint64_t byte_offset;          // Within the storage.
  std::uint64_t byte_extent;          // Bytes the tensor may address.
  friend bool operator==(const TensorDescriptor&,
                         const TensorDescriptor&) = default;
};

// Shape listed outermost-first regardless of the source order.
std::vector<std::uint64_t> outermost_first(const TensorDescriptor& tensor);

}  // namespace metallm

#endif  // METALLM_CORE_TENSOR_HPP_
