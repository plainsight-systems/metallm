#include <string>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "models/formats/onnx/onnx_internal.hpp"

namespace metallm::models::formats::onnx {

std::optional<Encoding> encoding_of(std::uint64_t data_type) {
  switch (data_type) {
    case 1:
      return Encoding::kF32;
    case 2:
      return Encoding::kU8;
    case 3:
      return Encoding::kI8;
    case 4:
      return Encoding::kU16;
    case 5:
      return Encoding::kI16;
    case 6:
      return Encoding::kI32;
    case 7:
      return Encoding::kI64;
    case 9:
      return Encoding::kBool;
    case 10:
      return Encoding::kF16;
    case 11:
      return Encoding::kF64;
    case 12:
      return Encoding::kU32;
    case 13:
      return Encoding::kU64;
    case 14:
      return Encoding::kComplex64;
    case 15:
      return Encoding::kComplex128;
    case 16:
      return Encoding::kBF16;
    case 17:  // FLOAT8E4M3FN
      return Encoding::kF8E4M3;
    case 18:
      return Encoding::kF8E4M3Fnuz;
    case 19:
      return Encoding::kF8E5M2;
    case 20:
      return Encoding::kF8E5M2Fnuz;
    case 21:
      return Encoding::kU4;
    case 22:
      return Encoding::kI4;
    case 23:
      return Encoding::kF4E2M1;
    case 24:
      return Encoding::kF8E8M0;
    case 27:
      return Encoding::kF6E2M3;
    case 28:
      return Encoding::kF6E3M2;
    default:
      return std::nullopt;
  }
}

Result<std::uint64_t> dense_bytes(Encoding encoding, std::uint64_t elements,
                                  Stage stage, const std::string& file) {
  const EncodingLayout layout = encoding_layout(encoding);
  // ONNX encodings are all scalar (block_elements == 1).
  const auto bits = internal::checked_mul(elements, layout.block_bits);
  const auto rounded = bits ? internal::checked_add(*bits, 7) : std::nullopt;
  if (!rounded) {
    return internal::fail(stage, ErrorCode::kLimitExceeded,
                          "tensor size overflows 64 bits", file);
  }
  return *rounded / 8;
}

std::optional<std::string> resolve_location(std::string_view model_path,
                                            std::string_view location) {
  while (location.starts_with("./")) {
    location.remove_prefix(2);
  }
  if (!internal::is_safe_relative_path(location)) {
    return std::nullopt;
  }
  const std::size_t slash = model_path.rfind('/');
  std::string path = slash == std::string_view::npos
                         ? std::string(location)
                         : std::string(model_path.substr(0, slash + 1)) +
                               std::string(location);
  if (!internal::is_safe_relative_path(path)) {
    return std::nullopt;
  }
  return path;
}

}  // namespace metallm::models::formats::onnx
