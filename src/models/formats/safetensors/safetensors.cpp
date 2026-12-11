// Safetensors reader. Format: an 8-byte little-endian header length N, N
// bytes of UTF-8 JSON beginning with '{' (optionally padded with spaces),
// then the data region. Each tensor entry gives dtype, shape and
// data_offsets [begin, end) relative to the data region; "__metadata__" is a
// string-to-string map. Reference: safetensors README "Format" at
// 4d5192420099720383d9447b165348b0328ec8fc.

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/reader.hpp"
#include "models/formats/safetensors/sharded.hpp"

namespace metallm::models::formats {

using internal::JsonValue;

namespace {

// Joins message parts without temporary strings.
template <class... Parts>
std::string concat(const Parts&... parts) {
  std::string out;
  ((out += parts), ...);
  return out;
}

constexpr std::string_view kIndexSuffix = ".safetensors.index.json";

std::optional<Encoding> dtype_encoding(std::string_view dtype) {
  struct Entry {
    std::string_view name;
    Encoding encoding;
  };
  // The safetensors Dtype enumeration.
  static constexpr Entry kTable[] = {
      {"BOOL", Encoding::kBool},      {"U8", Encoding::kU8},
      {"I8", Encoding::kI8},          {"U16", Encoding::kU16},
      {"I16", Encoding::kI16},        {"U32", Encoding::kU32},
      {"I32", Encoding::kI32},        {"U64", Encoding::kU64},
      {"I64", Encoding::kI64},        {"F16", Encoding::kF16},
      {"BF16", Encoding::kBF16},      {"F32", Encoding::kF32},
      {"F64", Encoding::kF64},        {"C64", Encoding::kComplex64},
      {"F4", Encoding::kF4E2M1},      {"F6_E2M3", Encoding::kF6E2M3},
      {"F6_E3M2", Encoding::kF6E3M2}, {"F8_E4M3", Encoding::kF8E4M3},
      {"F8_E5M2", Encoding::kF8E5M2}, {"F8_E8M0", Encoding::kF8E8M0},
  };
  for (const auto& entry : kTable) {
    if (entry.name == dtype) {
      return entry.encoding;
    }
  }
  return std::nullopt;
}

bool is_safetensors_weight(std::string_view path) {
  return ascii_lower(path).ends_with(".safetensors");
}

struct ParsedFile {
  std::uint32_t file_index;
  std::vector<TensorDescriptor> tensors;  // storage index is a placeholder.
  StorageRange storage;
};

// Parses one file's header and validates its data region.
Result<ParsedFile> parse_file(InspectionContext& context,
                              std::uint32_t file_index,
                              std::vector<MetadataEntry>& metadata) {
  auto bytes = context.bytes(file_index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  const auto fail = [&](ErrorCode code, std::string detail) {
    return context.error(code, std::move(detail), file_index);
  };
  const std::string& path = context.manifest().files[file_index].path;
  internal::ByteReader reader(*bytes, Stage::kInspection, path);
  auto header_length = reader.read<std::uint64_t>();
  if (!header_length) {
    return fail(ErrorCode::kMalformed, "file is shorter than its header size");
  }
  if (*header_length > context.limits().max_header_bytes) {
    return fail(ErrorCode::kLimitExceeded, "header exceeds the size limit");
  }
  auto header = reader.take_string(*header_length);
  if (!header) {
    return fail(ErrorCode::kMalformed, "header extends past end of file");
  }
  if (header->empty() || header->front() != '{') {
    return fail(ErrorCode::kMalformed, "header does not begin with '{'");
  }
  internal::JsonLimits limits;
  limits.max_bytes = context.limits().max_header_bytes;
  limits.max_depth = 4;
  limits.max_string_bytes = context.limits().max_string_bytes;
  auto root = internal::parse_json(*header, limits, Stage::kInspection, path);
  if (!root) {
    Error error = root.error();
    error.artifact = context.manifest().id.hex;
    return std::unexpected(std::move(error));
  }
  if (!root->is_object()) {
    return fail(ErrorCode::kMalformed, "header is not a JSON object");
  }
  const std::uint64_t data_start = 8 + *header_length;
  const std::uint64_t data_length = reader.remaining();

  ParsedFile parsed{.file_index = file_index,
                    .tensors = {},
                    .storage = StorageRange{.file_index = file_index,
                                            .offset = data_start,
                                            .length = data_length}};
  struct Extent {
    std::uint64_t begin;
    std::uint64_t end;
    std::size_t tensor;
  };
  std::vector<Extent> extents;
  for (const auto& [name, entry] : root->members) {
    if (name == "__metadata__") {
      if (!entry.is_object()) {
        return fail(ErrorCode::kMalformed, "__metadata__ is not an object");
      }
      for (const auto& [key, value] : entry.members) {
        if (!value.is_string()) {
          return fail(ErrorCode::kMalformed,
                      "__metadata__ value for " + key + " is not a string");
        }
        metadata.push_back(
            MetadataEntry{.key = concat(path, ":__metadata__.", key),
                          .value = MetadataValue{.value = value.string},
                          .origin = MetadataEntry::Origin::kSafetensorsHeader,
                          .file_index = file_index});
      }
      continue;
    }
    if (parsed.tensors.size() >= context.limits().max_tensors) {
      return fail(ErrorCode::kLimitExceeded, "too many tensors");
    }
    const auto bad = [&](std::string_view what) {
      return fail(ErrorCode::kMalformed,
                  "tensor " + name + ": " + std::string(what));
    };
    if (!entry.is_object()) {
      return bad("entry is not an object");
    }
    const JsonValue* dtype = entry.find("dtype");
    const JsonValue* shape = entry.find("shape");
    const JsonValue* offsets = entry.find("data_offsets");
    if (dtype == nullptr || !dtype->is_string() || shape == nullptr ||
        !shape->is_array() || offsets == nullptr || !offsets->is_array() ||
        offsets->items.size() != 2) {
      return bad("needs dtype, shape and two data_offsets");
    }
    const auto encoding = dtype_encoding(dtype->string);
    if (!encoding) {
      return fail(ErrorCode::kUnsupported,
                  "tensor " + name + ": unsupported dtype " + dtype->string);
    }
    if (shape->items.size() > TensorDescriptor::kMaxTensorRank) {
      return fail(ErrorCode::kUnsupported,
                  "tensor " + name + ": rank exceeds " +
                      std::to_string(TensorDescriptor::kMaxTensorRank));
    }
    std::vector<std::uint64_t> dims;
    dims.reserve(shape->items.size());
    for (const auto& dim : shape->items) {
      const auto extent = dim.as_uint64();
      if (!extent) {
        return bad("shape entries must be non-negative integers");
      }
      dims.push_back(*extent);
    }
    const auto begin = offsets->items[0].as_uint64();
    const auto end = offsets->items[1].as_uint64();
    if (!begin || !end || *begin > *end) {
      return bad("invalid data_offsets");
    }
    std::uint64_t outer = 1;
    for (std::size_t i = 0; i + 1 < dims.size(); ++i) {
      const auto product = internal::checked_mul(outer, dims[i]);
      if (!product) {
        return fail(ErrorCode::kLimitExceeded,
                    "tensor " + name + ": size overflows");
      }
      outer = *product;
    }
    const std::uint64_t innermost = dims.empty() ? 1 : dims.back();
    auto size = packed_bytes(*encoding, innermost, outer);
    if (!size) {
      return fail(size.error().code,
                  "tensor " + name + ": " + size.error().detail);
    }
    if (*end - *begin != *size) {
      return bad("data_offsets span " + std::to_string(*end - *begin) +
                 " bytes but dtype and shape need " + std::to_string(*size));
    }
    extents.push_back(
        Extent{.begin = *begin, .end = *end, .tensor = parsed.tensors.size()});
    parsed.tensors.push_back(
        TensorDescriptor{.name = name,
                         .encoding = *encoding,
                         .order = DimensionOrder::kOutermostFirst,
                         .byte_order = ByteOrder::kLittle,
                         .dims = std::move(dims),
                         .strides = {},
                         .storage = 0,
                         .byte_offset = *begin,
                         .byte_extent = *size});
  }
  // The tensors must tile the data region exactly.
  std::sort(extents.begin(), extents.end(),
            [](const Extent& a, const Extent& b) {
              return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
            });
  std::uint64_t covered = 0;
  for (const auto& extent : extents) {
    if (extent.begin != covered) {
      const std::string& name = parsed.tensors[extent.tensor].name;
      return fail(ErrorCode::kMalformed,
                  extent.begin < covered
                      ? "tensor " + name + " overlaps another tensor"
                      : "data region has a hole before tensor " + name);
    }
    covered = extent.end;
  }
  if (covered != data_length) {
    return fail(ErrorCode::kMalformed, "tensors cover " +
                                           std::to_string(covered) +
                                           " bytes of a data region of " +
                                           std::to_string(data_length));
  }
  return parsed;
}

}  // namespace

Result<DiscoveryResult> discover_safetensors(
    std::span<const ListedFile> listing, const VariantSelection& selection,
    PackageReader& reader, const DiscoveryLimits& limits) {
  return sharded::discover(
      listing, selection, reader, limits,
      sharded::PackageNames{.format = ContainerFormat::kSafetensors,
                            .single = "model.safetensors",
                            .index = "model.safetensors.index.json",
                            .index_suffix = kIndexSuffix,
                            .is_weight_file = is_safetensors_weight});
}

Result<ReaderOutput> inspect_safetensors(InspectionContext& context) {
  ReaderOutput output{.format = ContainerFormat::kSafetensors,
                      .metadata = {},
                      .tensors = TensorSet{},
                      .graph = std::nullopt,
                      .framework = std::nullopt};
  std::vector<std::uint32_t> weight_files;
  for (const std::uint32_t file : context.files_with_role(FileRole::kWeights)) {
    if (is_safetensors_weight(context.manifest().files[file].path)) {
      weight_files.push_back(file);
    }
  }
  if (weight_files.empty()) {
    return internal::fail(Stage::kInspection, ErrorCode::kInconsistent,
                          "artifact has no safetensors weight file");
  }
  TensorSet& set = *output.tensors;
  std::unordered_set<std::string> names;
  std::vector<std::pair<std::string, std::string>> tensor_files;
  for (const std::uint32_t file : weight_files) {
    auto parsed = parse_file(context, file, output.metadata);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    const auto storage = static_cast<std::uint32_t>(set.storages.size());
    set.storages.push_back(parsed->storage);
    for (auto& tensor : parsed->tensors) {
      if (!names.insert(tensor.name).second) {
        return context.error(
            ErrorCode::kInconsistent,
            "tensor " + tensor.name + " appears in more than one shard", file);
      }
      if (set.tensors.size() >= context.limits().max_tensors) {
        return context.error(ErrorCode::kLimitExceeded, "too many tensors",
                             file);
      }
      tensor.storage = storage;
      tensor_files.emplace_back(tensor.name,
                                context.manifest().files[file].path);
      set.tensors.push_back(std::move(tensor));
    }
  }
  auto index_file = sharded::find_index(context, kIndexSuffix);
  if (!index_file) {
    return std::unexpected(index_file.error());
  }
  if (*index_file) {
    auto index = sharded::load_index(context, **index_file, output.metadata,
                                     MetadataEntry::Origin::kJsonAsset);
    if (!index) {
      return std::unexpected(index.error());
    }
    if (auto ok = sharded::reconcile(context, **index_file, *index,
                                     tensor_files, weight_files);
        !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (auto ok = append_repository_assets(context, output.metadata); !ok) {
    return std::unexpected(ok.error());
  }
  return output;
}

}  // namespace metallm::models::formats
