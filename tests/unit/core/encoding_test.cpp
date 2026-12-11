// Contract of the public encoding geometry (metallm/core/tensor.hpp):
// packed_bytes derives a tensor's byte size from its encoding's block
// geometry with checked arithmetic, and rejects rows that do not fill whole
// blocks or bytes and sizes that overflow. Readers and the planner size
// tensors through it, so a wrong block size misplaces every quantized weight.

#include <gtest/gtest.h>

#include <cstdint>

#include "metallm/core/tensor.hpp"

namespace metallm {
namespace {

TEST(EncodingTest, PackedBytesFollowBlockGeometry) {
  struct Row {
    const char* name;
    Encoding encoding;
    std::uint64_t row_elements;
    std::uint64_t rows;
    std::uint64_t bytes;
  };
  // Block geometry per ggml (llama.cpp de96f03, ggml.c type_traits).
  const Row rows[] = {
      {"Q4_K: 256 elements per 144 bytes", Encoding::kGgmlQ4K, 4096, 11008,
       4096ULL / 256 * 144 * 11008},
      {"Q8_0: 32 elements per 34 bytes", Encoding::kGgmlQ8_0, 64, 3,
       2ULL * 34 * 3},
      {"BF16: 2 bytes per element", Encoding::kBF16, 7, 3, 42},
      {"U4: two elements per byte", Encoding::kU4, 4, 1, 2},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto bytes = packed_bytes(row.encoding, row.row_elements, row.rows);
    ASSERT_TRUE(bytes) << bytes.error().detail;
    EXPECT_EQ(*bytes, row.bytes);
  }
}

TEST(EncodingTest, RejectsPartialBlocksFractionalBytesAndOverflow) {
  struct Row {
    const char* name;
    Encoding encoding;
    std::uint64_t row_elements;
    std::uint64_t rows;
    ErrorCode code;
  };
  const Row rows[] = {
      {"partial Q8_0 block", Encoding::kGgmlQ8_0, 33, 1, ErrorCode::kMalformed},
      {"half a U4 byte", Encoding::kU4, 3, 1, ErrorCode::kMalformed},
      {"overflow", Encoding::kF64, UINT64_MAX / 2, 4,
       ErrorCode::kLimitExceeded},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto bytes = packed_bytes(row.encoding, row.row_elements, row.rows);
    ASSERT_FALSE(bytes);
    EXPECT_EQ(bytes.error().code, row.code);
  }
}

}  // namespace
}  // namespace metallm
