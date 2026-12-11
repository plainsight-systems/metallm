// PyTorch checkpoint reader for the torch.save ZIP serialization: an archive
// "<prefix>/data.pkl" record whose tensors reference storages stored as
// "<prefix>/data/<key>" members, optionally with "<prefix>/byteorder".
// Reference: PyTorch serialization notes (docs 2.15, "Saving and loading
// tensors preserves views") and torch/serialization.py _save.

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/pytorch/pickle.hpp"
#include "models/formats/pytorch/zip.hpp"
#include "models/formats/reader.hpp"
#include "models/formats/safetensors/sharded.hpp"

namespace metallm::models::formats {

namespace {

constexpr std::string_view kIndexSuffix = ".bin.index.json";
constexpr std::uint64_t kMaxMembers = 1U << 22U;

bool is_pytorch_weight(std::string_view path) {
  if (format_of_path(path) != ContainerFormat::kPytorch) {
    return false;
  }
  return !ascii_lower(path).ends_with(".index.json");
}

struct ParsedFile {
  std::vector<StorageRange> storages;
  std::vector<TensorDescriptor> tensors;  // storage indices are local.
};

Result<ParsedFile> parse_file(InspectionContext& context,
                              std::uint32_t file_index) {
  auto bytes = context.bytes(file_index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  const auto fail = [&](ErrorCode code, std::string detail) {
    return context.error(code, std::move(detail), file_index);
  };
  const auto tag = [&](Error error) {
    error.artifact = context.manifest().id.hex;
    return std::unexpected(std::move(error));
  };
  const std::string& path = context.manifest().files[file_index].path;
  if (!zip::looks_like_zip(*bytes)) {
    // torch.save before 1.6 wrote a bare pickle stream (first byte PROTO).
    if (!bytes->empty() && static_cast<std::uint8_t>((*bytes)[0]) == 0x80U) {
      return fail(ErrorCode::kUnsupported,
                  "legacy non-ZIP torch serialization is not supported");
    }
    return fail(ErrorCode::kMalformed, "file is not a ZIP archive");
  }
  auto members = zip::read_directory(*bytes, kMaxMembers, path);
  if (!members) {
    return tag(members.error());
  }
  std::unordered_map<std::string, const zip::Member*> by_name;
  const zip::Member* record = nullptr;
  std::string prefix;
  for (const auto& member : *members) {
    by_name.emplace(member.name, &member);
    const std::size_t slash = member.name.find('/');
    if (slash != std::string::npos && slash > 0 &&
        member.name.substr(slash) == "/data.pkl") {
      if (record != nullptr) {
        return fail(ErrorCode::kMalformed, "archive has several data.pkl");
      }
      record = &member;
      prefix = member.name.substr(0, slash + 1);
    }
  }
  if (record == nullptr) {
    return fail(ErrorCode::kMalformed, "archive has no data.pkl record");
  }
  if (const auto it = by_name.find(prefix + "byteorder"); it != by_name.end()) {
    const auto order = internal::as_chars(
        bytes->subspan(it->second->data_offset, it->second->length));
    if (order != "little") {
      return fail(ErrorCode::kUnsupported,
                  "byte order " + std::string(order) + " is not supported");
    }
  }
  const auto& limits = context.limits();
  auto state = pickle::read_state_dict(
      bytes->subspan(record->data_offset, record->length),
      pickle::Limits{.max_objects = limits.max_array_elements,
                     .max_string_bytes = limits.max_string_bytes,
                     .max_marks = limits.max_nesting_depth},
      path);
  if (!state) {
    return tag(state.error());
  }
  if (state->tensors.size() > limits.max_tensors) {
    return fail(ErrorCode::kLimitExceeded, "too many tensors");
  }

  ParsedFile parsed;
  std::vector<std::uint64_t> element_bytes;
  parsed.storages.reserve(state->storages.size());
  for (const auto& storage : state->storages) {
    const auto it = by_name.find(prefix + "data/" + storage.key);
    if (it == by_name.end()) {
      return fail(ErrorCode::kInconsistent,
                  "storage " + storage.key + " has no archive member");
    }
    const std::uint64_t width =
        encoding_layout(storage.encoding).block_bits / 8;
    const auto expected = internal::checked_mul(storage.elements, width);
    if (!expected || *expected != it->second->length) {
      return fail(ErrorCode::kInconsistent,
                  "storage " + storage.key + " member holds " +
                      std::to_string(it->second->length) +
                      " bytes, not the recorded size");
    }
    element_bytes.push_back(width);
    parsed.storages.push_back(StorageRange{.file_index = file_index,
                                           .offset = it->second->data_offset,
                                           .length = it->second->length});
  }
  parsed.tensors.reserve(state->tensors.size());
  for (auto& record_tensor : state->tensors) {
    const std::string& name = record_tensor.name;
    const pickle::StorageRecord& storage =
        state->storages[record_tensor.storage];
    const std::uint64_t width = element_bytes[record_tensor.storage];
    // Highest addressed element: offset + sum((size - 1) * stride).
    bool empty = false;
    bool contiguous = true;
    std::uint64_t span_elements = 1;
    std::uint64_t expected_stride = 1;
    for (std::size_t d = record_tensor.size.size(); d-- > 0;) {
      const std::uint64_t extent = record_tensor.size[d];
      const auto stride = static_cast<std::uint64_t>(record_tensor.stride[d]);
      if (extent == 0) {
        empty = true;
        continue;
      }
      if (extent != 1 && stride != expected_stride) {
        contiguous = false;
      }
      const auto step = internal::checked_mul(extent - 1, stride);
      const auto sum =
          step ? internal::checked_add(span_elements, *step) : std::nullopt;
      const auto next = internal::checked_mul(expected_stride, extent);
      if (!sum || !next) {
        return fail(ErrorCode::kLimitExceeded,
                    "tensor " + name + " extent overflows");
      }
      span_elements = *sum;
      expected_stride = *next;
    }
    const auto offset_bytes =
        internal::checked_mul(record_tensor.storage_offset, width);
    const auto extent_bytes = empty
                                  ? std::optional<std::uint64_t>(0)
                                  : internal::checked_mul(span_elements, width);
    if (!offset_bytes || !extent_bytes ||
        !internal::range_within(
            *offset_bytes, *extent_bytes,
            parsed.storages[record_tensor.storage].length)) {
      return fail(
          ErrorCode::kInconsistent,
          "tensor " + name + " addresses bytes outside storage " + storage.key);
    }
    std::vector<std::int64_t> strides;
    if (!contiguous && !empty) {
      strides = std::move(record_tensor.stride);
    }
    parsed.tensors.push_back(
        TensorDescriptor{.name = std::move(record_tensor.name),
                         .encoding = storage.encoding,
                         .order = DimensionOrder::kOutermostFirst,
                         .byte_order = ByteOrder::kLittle,
                         .dims = std::move(record_tensor.size),
                         .strides = std::move(strides),
                         .storage = record_tensor.storage,
                         .byte_offset = *offset_bytes,
                         .byte_extent = *extent_bytes});
  }
  return parsed;
}

}  // namespace

Result<DiscoveryResult> discover_pytorch(std::span<const ListedFile> listing,
                                         const VariantSelection& selection,
                                         PackageReader& reader,
                                         const DiscoveryLimits& limits) {
  return sharded::discover(
      listing, selection, reader, limits,
      sharded::PackageNames{.format = ContainerFormat::kPytorch,
                            .single = "pytorch_model.bin",
                            .index = "pytorch_model.bin.index.json",
                            .index_suffix = kIndexSuffix,
                            .is_weight_file = [listing](std::string_view p) {
                              return is_pytorch_weight(p) &&
                                     is_pytorch_candidate(p, listing);
                            }});
}

Result<ReaderOutput> inspect_pytorch(InspectionContext& context) {
  ReaderOutput output{.format = ContainerFormat::kPytorch,
                      .metadata = {},
                      .tensors = TensorSet{},
                      .graph = std::nullopt,
                      .framework = std::nullopt};
  std::vector<std::uint32_t> weight_files;
  for (const std::uint32_t file : context.files_with_role(FileRole::kWeights)) {
    if (is_pytorch_weight(context.manifest().files[file].path)) {
      weight_files.push_back(file);
    }
  }
  if (weight_files.empty()) {
    return internal::fail(Stage::kInspection, ErrorCode::kInconsistent,
                          "artifact has no PyTorch checkpoint file");
  }
  TensorSet& set = *output.tensors;
  std::unordered_set<std::string> names;
  std::vector<std::pair<std::string, std::string>> tensor_files;
  for (const std::uint32_t file : weight_files) {
    auto parsed = parse_file(context, file);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    const auto base = static_cast<std::uint32_t>(set.storages.size());
    set.storages.insert(set.storages.end(), parsed->storages.begin(),
                        parsed->storages.end());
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
      tensor.storage += base;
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
