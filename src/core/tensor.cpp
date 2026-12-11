#include "metallm/core/tensor.hpp"

#include <algorithm>

#include "core/checked.hpp"
#include "core/errors.hpp"

namespace metallm {

namespace {

struct EncodingInfo {
  std::string_view name;
  std::uint32_t block_elements;
  std::uint32_t block_bits;
};

// GGML geometry from the type registry (gguf-py GGML_QUANT_SIZES at
// llama.cpp de96f03): (elements per block, bytes per block).
constexpr std::uint32_t kBytes = 8;

EncodingInfo info(Encoding encoding) {
  switch (encoding) {
    case Encoding::kBool:
      return {"BOOL", 1, 8};
    case Encoding::kU4:
      return {"U4", 1, 4};
    case Encoding::kI4:
      return {"I4", 1, 4};
    case Encoding::kU8:
      return {"U8", 1, 8};
    case Encoding::kI8:
      return {"I8", 1, 8};
    case Encoding::kU16:
      return {"U16", 1, 16};
    case Encoding::kI16:
      return {"I16", 1, 16};
    case Encoding::kU32:
      return {"U32", 1, 32};
    case Encoding::kI32:
      return {"I32", 1, 32};
    case Encoding::kU64:
      return {"U64", 1, 64};
    case Encoding::kI64:
      return {"I64", 1, 64};
    case Encoding::kF16:
      return {"F16", 1, 16};
    case Encoding::kBF16:
      return {"BF16", 1, 16};
    case Encoding::kF32:
      return {"F32", 1, 32};
    case Encoding::kF64:
      return {"F64", 1, 64};
    case Encoding::kF4E2M1:
      return {"F4_E2M1", 1, 4};
    case Encoding::kF6E2M3:
      return {"F6_E2M3", 1, 6};
    case Encoding::kF6E3M2:
      return {"F6_E3M2", 1, 6};
    case Encoding::kF8E4M3:
      return {"F8_E4M3", 1, 8};
    case Encoding::kF8E4M3Fnuz:
      return {"F8_E4M3_FNUZ", 1, 8};
    case Encoding::kF8E5M2:
      return {"F8_E5M2", 1, 8};
    case Encoding::kF8E5M2Fnuz:
      return {"F8_E5M2_FNUZ", 1, 8};
    case Encoding::kF8E8M0:
      return {"F8_E8M0", 1, 8};
    case Encoding::kComplex64:
      return {"COMPLEX64", 1, 64};
    case Encoding::kComplex128:
      return {"COMPLEX128", 1, 128};
    case Encoding::kGgmlQ4_0:
      return {"Q4_0", 32, 18 * kBytes};
    case Encoding::kGgmlQ4_1:
      return {"Q4_1", 32, 20 * kBytes};
    case Encoding::kGgmlQ5_0:
      return {"Q5_0", 32, 22 * kBytes};
    case Encoding::kGgmlQ5_1:
      return {"Q5_1", 32, 24 * kBytes};
    case Encoding::kGgmlQ8_0:
      return {"Q8_0", 32, 34 * kBytes};
    case Encoding::kGgmlQ8_1:
      return {"Q8_1", 32, 36 * kBytes};
    case Encoding::kGgmlQ2K:
      return {"Q2_K", 256, 84 * kBytes};
    case Encoding::kGgmlQ3K:
      return {"Q3_K", 256, 110 * kBytes};
    case Encoding::kGgmlQ4K:
      return {"Q4_K", 256, 144 * kBytes};
    case Encoding::kGgmlQ5K:
      return {"Q5_K", 256, 176 * kBytes};
    case Encoding::kGgmlQ6K:
      return {"Q6_K", 256, 210 * kBytes};
    case Encoding::kGgmlQ8K:
      return {"Q8_K", 256, 292 * kBytes};
    case Encoding::kGgmlIq2Xxs:
      return {"IQ2_XXS", 256, 66 * kBytes};
    case Encoding::kGgmlIq2Xs:
      return {"IQ2_XS", 256, 74 * kBytes};
    case Encoding::kGgmlIq3Xxs:
      return {"IQ3_XXS", 256, 98 * kBytes};
    case Encoding::kGgmlIq1S:
      return {"IQ1_S", 256, 50 * kBytes};
    case Encoding::kGgmlIq4Nl:
      return {"IQ4_NL", 32, 18 * kBytes};
    case Encoding::kGgmlIq3S:
      return {"IQ3_S", 256, 110 * kBytes};
    case Encoding::kGgmlIq2S:
      return {"IQ2_S", 256, 82 * kBytes};
    case Encoding::kGgmlIq4Xs:
      return {"IQ4_XS", 256, 136 * kBytes};
    case Encoding::kGgmlIq1M:
      return {"IQ1_M", 256, 56 * kBytes};
    case Encoding::kGgmlTq1_0:
      return {"TQ1_0", 256, 54 * kBytes};
    case Encoding::kGgmlTq2_0:
      return {"TQ2_0", 256, 66 * kBytes};
    case Encoding::kGgmlMxfp4:
      return {"MXFP4", 32, 17 * kBytes};
    case Encoding::kGgmlNvfp4:
      return {"NVFP4", 64, 36 * kBytes};
    case Encoding::kGgmlQ1_0:
      return {"Q1_0", 128, 18 * kBytes};
    case Encoding::kGgmlQ2_0:
      return {"Q2_0", 64, 18 * kBytes};
  }
  return {"UNKNOWN", 1, 8};
}

}  // namespace

EncodingLayout encoding_layout(Encoding encoding) {
  const EncodingInfo i = info(encoding);
  return {.block_elements = i.block_elements, .block_bits = i.block_bits};
}

std::string_view encoding_name(Encoding encoding) {
  return info(encoding).name;
}

Result<std::uint64_t> packed_bytes(Encoding encoding, std::uint64_t innermost,
                                   std::uint64_t outer_elements) {
  const EncodingInfo i = info(encoding);
  if (innermost % i.block_elements != 0) {
    return internal::fail(Stage::kInspection, ErrorCode::kMalformed,
                          std::string(i.name) + " row length " +
                              std::to_string(innermost) +
                              " is not a multiple of block size " +
                              std::to_string(i.block_elements));
  }
  const auto blocks =
      internal::checked_mul(innermost / i.block_elements, outer_elements);
  const auto bits =
      blocks ? internal::checked_mul(*blocks, i.block_bits) : std::nullopt;
  if (!bits) {
    return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                          "tensor size overflows 64 bits");
  }
  if (*bits % 8 != 0) {
    return internal::fail(
        Stage::kInspection, ErrorCode::kMalformed,
        std::string(i.name) + " tensor is not a whole number of bytes");
  }
  return *bits / 8;
}

std::vector<std::uint64_t> outermost_first(const TensorDescriptor& tensor) {
  std::vector<std::uint64_t> dims = tensor.dims;
  if (tensor.order == DimensionOrder::kInnermostFirst) {
    std::reverse(dims.begin(), dims.end());
  }
  return dims;
}

}  // namespace metallm
