// GGUF reader. Layout (GGUF specification, ggml docs/gguf.md at
// bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4, "File Structure"):
//   magic "GGUF", uint32 version, uint64 tensor_count, uint64 kv_count,
//   kv_count key/value pairs, tensor_count tensor infos, padding to
//   general.alignment, then the tensor data section. Strings are a uint64
//   length followed by bytes. Tensor info: name, uint32 n_dims, n_dims
//   uint64 extents (innermost first), uint32 ggml_type, uint64 offset into
//   the data section (a multiple of the alignment).
// Split series follow llama.cpp's "<base>-%05d-of-%05d.gguf" naming with
// split.no (0-based), split.count and split.tensors.count metadata.

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats {

namespace {

constexpr std::uint32_t kMagic = 0x46554747U;  // "GGUF" read little-endian.
constexpr std::uint64_t kDefaultAlignment = 32;
constexpr std::uint32_t kMaxDims = 4;        // GGML_MAX_DIMS.
constexpr std::uint64_t kMaxNameBytes = 64;  // Spec: names <= 64 bytes.
constexpr std::size_t kMaxListedVariants = 20;

// gguf_metadata_value_type.
enum class ValueType : std::uint8_t {
  kU8 = 0,
  kI8 = 1,
  kU16 = 2,
  kI16 = 3,
  kU32 = 4,
  kI32 = 5,
  kF32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kU64 = 10,
  kI64 = 11,
  kF64 = 12,
};

// ggml_type codes from the pinned type registry (gguf-py GGML_QUANT_SIZES
// at llama.cpp de96f03). Retired codes (4, 5, 31-33, 36-38) are absent.
std::optional<Encoding> ggml_encoding(std::uint32_t code) {
  switch (code) {
    case 0:
      return Encoding::kF32;
    case 1:
      return Encoding::kF16;
    case 2:
      return Encoding::kGgmlQ4_0;
    case 3:
      return Encoding::kGgmlQ4_1;
    case 6:
      return Encoding::kGgmlQ5_0;
    case 7:
      return Encoding::kGgmlQ5_1;
    case 8:
      return Encoding::kGgmlQ8_0;
    case 9:
      return Encoding::kGgmlQ8_1;
    case 10:
      return Encoding::kGgmlQ2K;
    case 11:
      return Encoding::kGgmlQ3K;
    case 12:
      return Encoding::kGgmlQ4K;
    case 13:
      return Encoding::kGgmlQ5K;
    case 14:
      return Encoding::kGgmlQ6K;
    case 15:
      return Encoding::kGgmlQ8K;
    case 16:
      return Encoding::kGgmlIq2Xxs;
    case 17:
      return Encoding::kGgmlIq2Xs;
    case 18:
      return Encoding::kGgmlIq3Xxs;
    case 19:
      return Encoding::kGgmlIq1S;
    case 20:
      return Encoding::kGgmlIq4Nl;
    case 21:
      return Encoding::kGgmlIq3S;
    case 22:
      return Encoding::kGgmlIq2S;
    case 23:
      return Encoding::kGgmlIq4Xs;
    case 24:
      return Encoding::kI8;
    case 25:
      return Encoding::kI16;
    case 26:
      return Encoding::kI32;
    case 27:
      return Encoding::kI64;
    case 28:
      return Encoding::kF64;
    case 29:
      return Encoding::kGgmlIq1M;
    case 30:
      return Encoding::kBF16;
    case 34:
      return Encoding::kGgmlTq1_0;
    case 35:
      return Encoding::kGgmlTq2_0;
    case 39:
      return Encoding::kGgmlMxfp4;
    case 40:
      return Encoding::kGgmlNvfp4;
    case 41:
      return Encoding::kGgmlQ1_0;
    case 42:
      return Encoding::kGgmlQ2_0;
    case 43:
      return Encoding::kF8E4M3;
    default:
      return std::nullopt;
  }
}

std::uint64_t scalar_size(ValueType type) {
  switch (type) {
    case ValueType::kU8:
    case ValueType::kI8:
    case ValueType::kBool:
      return 1;
    case ValueType::kU16:
    case ValueType::kI16:
      return 2;
    case ValueType::kU32:
    case ValueType::kI32:
    case ValueType::kF32:
      return 4;
    case ValueType::kU64:
    case ValueType::kI64:
    case ValueType::kF64:
    case ValueType::kString:  // Minimum: the length prefix.
      return 8;
    case ValueType::kArray:
      return 12;  // Minimum: element type and count.
  }
  return 1;
}

bool is_known_type(std::uint32_t type) { return type <= 12; }

// ---------------------------------------------------------------------------
// Split naming.

struct SplitName {
  std::string base;  // Path without "-NNNNN-of-MMMMM.gguf".
  std::uint32_t number;
  std::uint32_t count;
};

std::optional<std::uint32_t> parse_digits(std::string_view text) {
  if (text.size() != 5) {
    return std::nullopt;
  }
  std::uint32_t value = 0;
  for (const char c : text) {
    if (c < '0' || c > '9') {
      return std::nullopt;
    }
    value = value * 10 + static_cast<std::uint32_t>(c - '0');
  }
  return value;
}

bool has_gguf_suffix(std::string_view path) {
  return ascii_lower(path).ends_with(".gguf");
}

std::optional<SplitName> parse_split_name(std::string_view path) {
  if (!has_gguf_suffix(path)) {
    return std::nullopt;
  }
  const std::string_view stem = path.substr(0, path.size() - 5);
  // "-NNNNN-of-MMMMM" is 15 characters.
  if (stem.size() <= 15) {
    return std::nullopt;
  }
  const std::string_view tail = stem.substr(stem.size() - 15);
  if (tail[0] != '-' || tail.substr(6, 4) != "-of-") {
    return std::nullopt;
  }
  const auto number = parse_digits(tail.substr(1, 5));
  const auto count = parse_digits(tail.substr(10, 5));
  if (!number || !count || *number == 0 || *count == 0 || *number > *count) {
    return std::nullopt;
  }
  return SplitName{.base = std::string(stem.substr(0, stem.size() - 15)),
                   .number = *number,
                   .count = *count};
}

// ---------------------------------------------------------------------------
// Discovery.

struct Variant {
  std::string name;                // For messages and selection labels.
  std::string match_text;          // Lowercase path text used for matching.
  std::vector<std::string> paths;  // Ordered split parts, or one file.
};

bool is_boundary(char c) {
  return c == '-' || c == '.' || c == '_' || c == '/';
}

// True when `label` occurs in `text` as a token: preceded by the start or a
// separator, and followed by the end, '-', '.' or '/'.
bool matches_label(std::string_view text, std::string_view label) {
  std::size_t at = text.find(label);
  while (at != std::string_view::npos) {
    const std::size_t end = at + label.size();
    const bool start_ok = at == 0 || is_boundary(text[at - 1]);
    const bool end_ok = end == text.size() || text[end] == '-' ||
                        text[end] == '.' || text[end] == '/';
    if (start_ok && end_ok) {
      return true;
    }
    at = text.find(label, at + 1);
  }
  return false;
}

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

std::unexpected<Error> discovery_error(ErrorCode code, std::string detail,
                                       std::string file = {}) {
  return internal::fail(Stage::kDiscovery, code, std::move(detail),
                        std::move(file));
}

Result<std::vector<Variant>> collect_variants(
    std::span<const ListedFile> listing) {
  std::vector<Variant> variants;
  struct Series {
    std::uint32_t count = 0;
    std::map<std::uint32_t, std::string> parts;
  };
  std::map<std::string, Series> series;
  for (const auto& file : listing) {
    if (!has_gguf_suffix(file.path)) {
      continue;
    }
    if (const auto split = parse_split_name(file.path)) {
      Series& s = series[split->base];
      if (s.count != 0 && s.count != split->count) {
        return discovery_error(ErrorCode::kInconsistent,
                               "split parts disagree on the part count",
                               file.path);
      }
      s.count = split->count;
      s.parts.emplace(split->number, file.path);
      continue;
    }
    const std::string stem(file.path.substr(0, file.path.size() - 5));
    variants.push_back(Variant{.name = file.path,
                               .match_text = ascii_lower(stem),
                               .paths = {file.path}});
  }
  for (auto& [base, s] : series) {
    if (s.parts.size() != s.count) {
      return discovery_error(
          ErrorCode::kInconsistent,
          "split series is incomplete: " + std::to_string(s.parts.size()) +
              " of " + std::to_string(s.count) + " parts listed",
          s.parts.begin()->second);
    }
    Variant variant{.name = base + " (" + std::to_string(s.count) + " parts)",
                    .match_text = ascii_lower(base),
                    .paths = {}};
    for (auto& [number, path] : s.parts) {
      variant.paths.push_back(std::move(path));
    }
    variants.push_back(std::move(variant));
  }
  std::sort(variants.begin(), variants.end(),
            [](const Variant& a, const Variant& b) { return a.name < b.name; });
  return variants;
}

std::string list_variants(const std::vector<const Variant*>& variants) {
  std::string text;
  for (std::size_t i = 0; i < variants.size() && i < kMaxListedVariants; ++i) {
    text += (i == 0 ? "" : ", ") + variants[i]->name;
  }
  if (variants.size() > kMaxListedVariants) {
    text += ", ...";
  }
  return text;
}

// ---------------------------------------------------------------------------
// Inspection of one file.

struct ParsedFile {
  std::uint32_t file_index;
  std::vector<MetadataEntry> metadata;
  std::vector<TensorDescriptor> tensors;  // storage index is a placeholder.
  StorageRange storage;
  std::optional<std::uint64_t> split_no;
  std::optional<std::uint64_t> split_count;
  std::optional<std::uint64_t> split_tensors_count;
};

class FileParser {
 public:
  FileParser(InspectionContext& context, std::uint32_t file_index,
             std::span<const std::byte> bytes)
      : context_(context),
        file_index_(file_index),
        reader_(bytes, Stage::kInspection,
                context.manifest().files[file_index].path) {}

  Result<ParsedFile> parse();

 private:
  std::unexpected<Error> fail(ErrorCode code, std::string detail) const {
    return context_.error(code, std::move(detail), file_index_);
  }
  std::unexpected<Error> truncated(std::string_view what) const {
    return fail(ErrorCode::kMalformed, "truncated " + std::string(what) +
                                           " at offset " +
                                           std::to_string(reader_.position()));
  }

  Result<std::string> read_string(std::string_view what);
  Result<MetadataValue> read_scalar(ValueType type, std::string_view key);
  Result<MetadataValue> read_value(ValueType type, std::string_view key);
  // Fails unless `count` items of at least `min_size` bytes can remain.
  Result<void> require_room(std::uint64_t count, std::uint64_t min_size,
                            std::string_view what) const;

  InspectionContext& context_;
  std::uint32_t file_index_;
  internal::ByteReader reader_;
};

Result<void> FileParser::require_room(std::uint64_t count,
                                      std::uint64_t min_size,
                                      std::string_view what) const {
  const auto needed = internal::checked_mul(count, min_size);
  if (!needed || *needed > reader_.remaining()) {
    return fail(ErrorCode::kMalformed, std::string(what) + " count " +
                                           std::to_string(count) +
                                           " exceeds the file");
  }
  return {};
}

Result<std::string> FileParser::read_string(std::string_view what) {
  auto length = reader_.read<std::uint64_t>();
  if (!length) {
    return truncated(what);
  }
  if (*length > context_.limits().max_string_bytes) {
    return fail(ErrorCode::kLimitExceeded,
                std::string(what) + " exceeds the string limit");
  }
  auto text = reader_.take_string(*length);
  if (!text) {
    return truncated(what);
  }
  return std::string(*text);
}

Result<MetadataValue> FileParser::read_scalar(ValueType type,
                                              std::string_view key) {
  const auto read_int = [&]<class T>() -> Result<MetadataValue> {
    auto value = reader_.read<T>();
    if (!value) {
      return truncated("value of " + std::string(key));
    }
    if constexpr (std::is_signed_v<T>) {
      return MetadataValue{.value = static_cast<std::int64_t>(*value)};
    } else {
      return MetadataValue{.value = static_cast<std::uint64_t>(*value)};
    }
  };
  switch (type) {
    case ValueType::kU8:
      return read_int.operator()<std::uint8_t>();
    case ValueType::kI8:
      return read_int.operator()<std::int8_t>();
    case ValueType::kU16:
      return read_int.operator()<std::uint16_t>();
    case ValueType::kI16:
      return read_int.operator()<std::int16_t>();
    case ValueType::kU32:
      return read_int.operator()<std::uint32_t>();
    case ValueType::kI32:
      return read_int.operator()<std::int32_t>();
    case ValueType::kU64:
      return read_int.operator()<std::uint64_t>();
    case ValueType::kI64:
      return read_int.operator()<std::int64_t>();
    case ValueType::kF32: {
      auto value = reader_.read<float>();
      if (!value) {
        return truncated("value of " + std::string(key));
      }
      return MetadataValue{.value = static_cast<double>(*value)};
    }
    case ValueType::kF64: {
      auto value = reader_.read<double>();
      if (!value) {
        return truncated("value of " + std::string(key));
      }
      return MetadataValue{.value = *value};
    }
    case ValueType::kBool: {
      auto value = reader_.read<std::uint8_t>();
      if (!value) {
        return truncated("value of " + std::string(key));
      }
      if (*value > 1) {
        return fail(ErrorCode::kMalformed,
                    "boolean " + std::string(key) + " is neither 0 nor 1");
      }
      return MetadataValue{.value = *value == 1};
    }
    case ValueType::kString: {
      auto text = read_string("string value of " + std::string(key));
      if (!text) {
        return std::unexpected(text.error());
      }
      return MetadataValue{.value = std::move(*text)};
    }
    case ValueType::kArray:
      break;
  }
  return fail(ErrorCode::kUnsupported,
              "nested arrays are not supported (" + std::string(key) + ")");
}

Result<MetadataValue> FileParser::read_value(ValueType type,
                                             std::string_view key) {
  if (type != ValueType::kArray) {
    return read_scalar(type, key);
  }
  auto element_type = reader_.read<std::uint32_t>();
  auto count = element_type ? reader_.read<std::uint64_t>()
                            : Result<std::uint64_t>(std::unexpected(Error{}));
  if (!element_type || !count) {
    return truncated("array header of " + std::string(key));
  }
  if (!is_known_type(*element_type)) {
    return fail(ErrorCode::kMalformed, "array " + std::string(key) +
                                           " has unknown element type " +
                                           std::to_string(*element_type));
  }
  const auto element = static_cast<ValueType>(*element_type);
  if (element == ValueType::kArray) {
    return fail(ErrorCode::kUnsupported,
                "nested arrays are not supported (" + std::string(key) + ")");
  }
  if (*count > context_.limits().max_array_elements) {
    return fail(ErrorCode::kLimitExceeded,
                "array " + std::string(key) + " exceeds the element limit");
  }
  if (auto ok = require_room(*count, scalar_size(element), "array"); !ok) {
    return std::unexpected(ok.error());
  }
  MetadataValue::Array items;
  items.reserve(static_cast<std::size_t>(*count));
  for (std::uint64_t i = 0; i < *count; ++i) {
    auto item = read_scalar(element, key);
    if (!item) {
      return std::unexpected(item.error());
    }
    items.push_back(std::move(*item));
  }
  return MetadataValue{.value = std::move(items)};
}

std::optional<std::uint64_t> unsigned_value(const MetadataValue& value) {
  if (const auto* u = std::get_if<std::uint64_t>(&value.value)) {
    return *u;
  }
  if (const auto* i = std::get_if<std::int64_t>(&value.value)) {
    if (*i >= 0) {
      return static_cast<std::uint64_t>(*i);
    }
  }
  return std::nullopt;
}

Result<ParsedFile> FileParser::parse() {
  auto magic = reader_.read<std::uint32_t>();
  if (!magic || *magic != kMagic) {
    return fail(ErrorCode::kMalformed, "missing GGUF magic");
  }
  auto version = reader_.read<std::uint32_t>();
  if (!version) {
    return truncated("version");
  }
  if (*version != 2 && *version != 3) {
    const std::uint32_t swapped = __builtin_bswap32(*version);
    if (*version > 0xFFFFU && swapped >= 1 && swapped <= 3) {
      return fail(ErrorCode::kUnsupported, "big-endian GGUF is not supported");
    }
    return fail(ErrorCode::kUnsupported, "GGUF version " +
                                             std::to_string(*version) +
                                             " is not supported (2 and 3 are)");
  }
  auto tensor_count = reader_.read<std::uint64_t>();
  auto kv_count = tensor_count
                      ? reader_.read<std::uint64_t>()
                      : Result<std::uint64_t>(std::unexpected(Error{}));
  if (!tensor_count || !kv_count) {
    return truncated("header");
  }
  if (*kv_count > context_.limits().max_metadata_entries) {
    return fail(ErrorCode::kLimitExceeded, "too many metadata entries");
  }
  if (*tensor_count > context_.limits().max_tensors) {
    return fail(ErrorCode::kLimitExceeded, "too many tensors");
  }
  // Minimum sizes: key length + type + one byte; name length + n_dims +
  // type + offset.
  if (auto ok = require_room(*kv_count, 13, "metadata"); !ok) {
    return std::unexpected(ok.error());
  }

  ParsedFile parsed{.file_index = file_index_,
                    .metadata = {},
                    .tensors = {},
                    .storage = {},
                    .split_no = std::nullopt,
                    .split_count = std::nullopt,
                    .split_tensors_count = std::nullopt};
  parsed.metadata.reserve(static_cast<std::size_t>(*kv_count));
  std::unordered_set<std::string> keys;
  std::uint64_t alignment = kDefaultAlignment;
  for (std::uint64_t i = 0; i < *kv_count; ++i) {
    auto key = read_string("metadata key");
    if (!key) {
      return std::unexpected(key.error());
    }
    if (key->empty()) {
      return fail(ErrorCode::kMalformed, "empty metadata key");
    }
    if (!keys.insert(*key).second) {
      return fail(ErrorCode::kMalformed, "duplicate metadata key " + *key);
    }
    auto type = reader_.read<std::uint32_t>();
    if (!type) {
      return truncated("type of " + *key);
    }
    if (!is_known_type(*type)) {
      return fail(
          ErrorCode::kMalformed,
          "metadata " + *key + " has unknown type " + std::to_string(*type));
    }
    auto value = read_value(static_cast<ValueType>(*type), *key);
    if (!value) {
      return std::unexpected(value.error());
    }
    if (*key == "general.alignment") {
      const auto* align = std::get_if<std::uint64_t>(&value->value);
      if (static_cast<ValueType>(*type) != ValueType::kU32 ||
          align == nullptr || *align == 0 || (*align & (*align - 1)) != 0) {
        return fail(ErrorCode::kMalformed,
                    "general.alignment must be a power-of-two uint32");
      }
      alignment = *align;
    } else if (*key == "split.no") {
      parsed.split_no = unsigned_value(*value);
    } else if (*key == "split.count") {
      parsed.split_count = unsigned_value(*value);
    } else if (*key == "split.tensors.count") {
      parsed.split_tensors_count = unsigned_value(*value);
    }
    parsed.metadata.push_back(
        MetadataEntry{.key = std::move(*key),
                      .value = std::move(*value),
                      .origin = MetadataEntry::Origin::kGgufKeyValue,
                      .file_index = file_index_});
  }

  if (auto ok = require_room(*tensor_count, 24, "tensor"); !ok) {
    return std::unexpected(ok.error());
  }
  struct Info {
    std::uint64_t offset;
    std::uint64_t size;
  };
  std::vector<Info> infos;
  infos.reserve(static_cast<std::size_t>(*tensor_count));
  parsed.tensors.reserve(static_cast<std::size_t>(*tensor_count));
  std::unordered_set<std::string> names;
  for (std::uint64_t i = 0; i < *tensor_count; ++i) {
    auto name = read_string("tensor name");
    if (!name) {
      return std::unexpected(name.error());
    }
    if (name->size() > kMaxNameBytes) {
      return fail(ErrorCode::kMalformed,
                  "tensor name exceeds 64 bytes: " + name->substr(0, 64));
    }
    if (!names.insert(*name).second) {
      return fail(ErrorCode::kMalformed, "duplicate tensor " + *name);
    }
    auto n_dims = reader_.read<std::uint32_t>();
    if (!n_dims) {
      return truncated("tensor " + *name);
    }
    if (*n_dims > kMaxDims) {
      return fail(ErrorCode::kMalformed, "tensor " + *name + " has " +
                                             std::to_string(*n_dims) +
                                             " dimensions (at most 4)");
    }
    std::vector<std::uint64_t> dims;
    dims.reserve(*n_dims);
    for (std::uint32_t d = 0; d < *n_dims; ++d) {
      auto extent = reader_.read<std::uint64_t>();
      if (!extent) {
        return truncated("tensor " + *name);
      }
      dims.push_back(*extent);
    }
    auto type = reader_.read<std::uint32_t>();
    auto offset = type ? reader_.read<std::uint64_t>()
                       : Result<std::uint64_t>(std::unexpected(Error{}));
    if (!type || !offset) {
      return truncated("tensor " + *name);
    }
    const auto encoding = ggml_encoding(*type);
    if (!encoding) {
      return fail(ErrorCode::kUnsupported, "tensor " + *name +
                                               " has unknown ggml type " +
                                               std::to_string(*type));
    }
    if (*offset % alignment != 0) {
      return fail(ErrorCode::kMalformed, "tensor " + *name +
                                             " offset is not aligned to " +
                                             std::to_string(alignment));
    }
    // Innermost first: dims[0] is the row length.
    std::uint64_t outer = 1;
    for (std::size_t d = 1; d < dims.size(); ++d) {
      const auto product = internal::checked_mul(outer, dims[d]);
      if (!product) {
        return fail(ErrorCode::kLimitExceeded,
                    "tensor " + *name + " size overflows");
      }
      outer = *product;
    }
    const std::uint64_t innermost = dims.empty() ? 1 : dims[0];
    auto size = packed_bytes(*encoding, innermost, outer);
    if (!size) {
      return fail(size.error().code,
                  "tensor " + *name + ": " + size.error().detail);
    }
    infos.push_back(Info{.offset = *offset, .size = *size});
    parsed.tensors.push_back(
        TensorDescriptor{.name = std::move(*name),
                         .encoding = *encoding,
                         .order = DimensionOrder::kInnermostFirst,
                         .byte_order = ByteOrder::kLittle,
                         .dims = std::move(dims),
                         .strides = {},
                         .storage = 0,
                         .byte_offset = *offset,
                         .byte_extent = *size});
  }

  const auto data_start = internal::align_up(reader_.position(), alignment);
  const std::uint64_t file_size = reader_.bytes().size();
  if (!data_start || (*data_start > file_size && !parsed.tensors.empty())) {
    return fail(ErrorCode::kMalformed, "tensor data section is missing");
  }
  const std::uint64_t data_length =
      *data_start <= file_size ? file_size - *data_start : 0;
  parsed.storage = StorageRange{.file_index = file_index_,
                                .offset = std::min(*data_start, file_size),
                                .length = data_length};

  std::vector<std::size_t> order(infos.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return infos[a].offset < infos[b].offset;
  });
  std::uint64_t previous_end = 0;
  for (const std::size_t i : order) {
    const std::string& name = parsed.tensors[i].name;
    if (!internal::range_within(infos[i].offset, infos[i].size, data_length)) {
      return fail(ErrorCode::kMalformed,
                  "tensor " + name + " extends past the data section");
    }
    if (infos[i].offset < previous_end) {
      return fail(ErrorCode::kMalformed,
                  "tensor " + name + " overlaps another tensor");
    }
    previous_end = infos[i].offset + infos[i].size;
  }
  return parsed;
}

}  // namespace

Result<DiscoveryResult> discover_gguf(std::span<const ListedFile> listing,
                                      const VariantSelection& selection,
                                      PackageReader& /*reader*/,
                                      const DiscoveryLimits& limits) {
  auto variants = collect_variants(listing);
  if (!variants) {
    return std::unexpected(variants.error());
  }
  std::vector<const Variant*> all;
  all.reserve(variants->size());
  for (const auto& variant : *variants) {
    all.push_back(&variant);
  }
  if (all.empty()) {
    return discovery_error(ErrorCode::kNotFound, "package has no GGUF files");
  }
  const Variant* chosen = nullptr;
  std::string label;
  if (selection.filename) {
    for (const Variant* variant : all) {
      if (std::find(variant->paths.begin(), variant->paths.end(),
                    *selection.filename) != variant->paths.end()) {
        chosen = variant;
      }
    }
    if (chosen == nullptr) {
      return discovery_error(ErrorCode::kNotFound,
                             "selected file is not a GGUF file in the package",
                             *selection.filename);
    }
    label = chosen->paths.front();
  } else if (selection.quantization) {
    const std::string wanted = ascii_lower(*selection.quantization);
    std::vector<const Variant*> matches;
    for (const Variant* variant : all) {
      if (matches_label(variant->match_text, wanted)) {
        matches.push_back(variant);
      }
    }
    if (matches.empty()) {
      return discovery_error(ErrorCode::kNotFound,
                             "no GGUF variant matches " +
                                 *selection.quantization +
                                 "; available: " + list_variants(all));
    }
    if (matches.size() > 1) {
      return discovery_error(
          ErrorCode::kInvalidArgument,
          "quantization " + *selection.quantization +
              " matches several variants: " + list_variants(matches));
    }
    chosen = matches.front();
    label = *selection.quantization;
    std::transform(label.begin(), label.end(), label.begin(), [](char c) {
      return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
    });
  } else {
    if (all.size() > 1) {
      return discovery_error(
          ErrorCode::kInvalidArgument,
          "package offers several GGUF variants; select one: " +
              list_variants(all));
    }
    chosen = all.front();
    label = chosen->paths.front();
  }

  DiscoveryResult result{
      .format = ContainerFormat::kGguf, .selection = label, .files = {}};
  for (const auto& path : chosen->paths) {
    result.files.push_back(
        RequiredFile{.path = path, .role = FileRole::kWeights});
  }
  for (auto& sidecar :
       repository_sidecars(listing, directory_of(chosen->paths.front()))) {
    result.files.push_back(std::move(sidecar));
  }
  if (result.files.size() > limits.max_files) {
    return discovery_error(ErrorCode::kLimitExceeded,
                           "package needs more files than the limit allows");
  }
  return result;
}

Result<ReaderOutput> inspect_gguf(InspectionContext& context) {
  std::vector<std::uint32_t> files;
  for (const std::uint32_t file : context.files_with_role(FileRole::kWeights)) {
    if (has_gguf_suffix(context.manifest().files[file].path)) {
      files.push_back(file);
    }
  }
  if (files.empty()) {
    return internal::fail(Stage::kInspection, ErrorCode::kInconsistent,
                          "artifact has no GGUF weight file");
  }
  // Several files must form exactly one complete split series, ordered by
  // part number.
  std::uint64_t expected_count = 1;
  if (files.size() > 1) {
    std::optional<std::string> base;
    std::map<std::uint32_t, std::uint32_t> by_number;
    for (const std::uint32_t file : files) {
      const auto split = parse_split_name(context.manifest().files[file].path);
      if (!split || (base && *base != split->base) ||
          split->count != files.size()) {
        return context.error(ErrorCode::kInconsistent,
                             "GGUF files are not one complete split series",
                             file);
      }
      base = split->base;
      by_number.emplace(split->number, file);
    }
    files.clear();
    for (const auto& [number, file] : by_number) {
      files.push_back(file);
    }
    expected_count = files.size();
  }

  ReaderOutput output{.format = ContainerFormat::kGguf,
                      .metadata = {},
                      .tensors = TensorSet{},
                      .graph = std::nullopt,
                      .framework = std::nullopt};
  TensorSet& set = *output.tensors;
  std::unordered_set<std::string> names;
  std::set<std::string> keys;
  std::optional<std::uint64_t> total_tensors;
  for (std::size_t part = 0; part < files.size(); ++part) {
    const std::uint32_t file = files[part];
    auto bytes = context.bytes(file);
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    auto parsed = FileParser(context, file, *bytes).parse();
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    const std::uint64_t count = parsed->split_count.value_or(1);
    if (count != expected_count) {
      return context.error(
          ErrorCode::kInconsistent,
          "split.count " + std::to_string(count) + " does not match the " +
              std::to_string(expected_count) + " file(s) in the artifact",
          file);
    }
    if (parsed->split_no.value_or(0) != part) {
      return context.error(ErrorCode::kInconsistent,
                           "split.no does not match the part's position", file);
    }
    if (part == 0) {
      total_tensors = parsed->split_tensors_count;
    }
    // The first part carries the model metadata; later parts contribute
    // only keys the first part lacks.
    for (auto& entry : parsed->metadata) {
      if (keys.insert(entry.key).second) {
        output.metadata.push_back(std::move(entry));
      }
    }
    const auto storage = static_cast<std::uint32_t>(set.storages.size());
    set.storages.push_back(parsed->storage);
    for (auto& tensor : parsed->tensors) {
      if (!names.insert(tensor.name).second) {
        return context.error(
            ErrorCode::kInconsistent,
            "tensor " + tensor.name + " appears in more than one split", file);
      }
      if (set.tensors.size() >= context.limits().max_tensors) {
        return context.error(ErrorCode::kLimitExceeded, "too many tensors",
                             file);
      }
      tensor.storage = storage;
      set.tensors.push_back(std::move(tensor));
    }
  }
  if (total_tensors && *total_tensors != set.tensors.size()) {
    return context.error(
        ErrorCode::kInconsistent,
        "split.tensors.count " + std::to_string(*total_tensors) +
            " differs from the " + std::to_string(set.tensors.size()) +
            " tensors found",
        files.front());
  }
  if (auto ok = append_repository_assets(context, output.metadata); !ok) {
    return std::unexpected(ok.error());
  }
  return output;
}

}  // namespace metallm::models::formats
