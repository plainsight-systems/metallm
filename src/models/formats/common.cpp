#include <algorithm>
#include <array>
#include <string>
#include <utility>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats {

using internal::JsonValue;

namespace {

bool ends_with_ci(std::string_view text, std::string_view suffix) {
  return ascii_lower(text).ends_with(ascii_lower(suffix));
}

std::string_view basename(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

bool has_file(std::span<const ListedFile> listing, std::string_view path) {
  return std::any_of(listing.begin(), listing.end(),
                     [&](const ListedFile& f) { return f.path == path; });
}

// Flattens one JSON value into entries. Iterative; depth is bounded by the
// parser's depth limit.
void flatten(const JsonValue& root, const std::string& prefix,
             std::uint32_t file_index, std::vector<MetadataEntry>& out) {
  struct Item {
    const JsonValue* value;
    std::string key;
  };
  std::vector<Item> stack{{&root, prefix}};
  while (!stack.empty()) {
    Item item = std::move(stack.back());
    stack.pop_back();
    const JsonValue& value = *item.value;
    if (value.is_object()) {
      // Reverse push keeps source member order in the output.
      for (auto it = value.members.rbegin(); it != value.members.rend(); ++it) {
        const char* separator = item.key.ends_with(':') ? "" : ".";
        stack.push_back({&it->second, item.key + separator + it->first});
      }
      continue;
    }
    MetadataValue converted;
    bool representable = true;
    const auto scalar = [](const JsonValue& v, MetadataValue& m) -> bool {
      switch (v.kind) {
        case JsonValue::Kind::kNull:
          m.value = MetadataValue::Null{};
          return true;
        case JsonValue::Kind::kBool:
          m.value = v.boolean;
          return true;
        case JsonValue::Kind::kInteger:
          m.value = v.integer;
          return true;
        case JsonValue::Kind::kUnsigned:
          m.value = v.unsigned_integer;
          return true;
        case JsonValue::Kind::kDouble:
          m.value = v.number;
          return true;
        case JsonValue::Kind::kString:
          m.value = v.string;
          return true;
        default:
          return false;
      }
    };
    if (value.is_array()) {
      MetadataValue::Array array;
      for (const auto& element : value.items) {
        MetadataValue m;
        if (!scalar(element, m)) {
          representable = false;
          break;
        }
        array.push_back(std::move(m));
      }
      if (representable) {
        converted.value = std::move(array);
      } else {
        converted.value = internal::write_json(value);
      }
    } else {
      scalar(value, converted);
    }
    out.push_back(MetadataEntry{.key = std::move(item.key),
                                .value = std::move(converted),
                                .origin = MetadataEntry::Origin::kJsonAsset,
                                .file_index = file_index});
  }
}

}  // namespace

std::vector<RequiredFile> repository_sidecars(
    std::span<const ListedFile> listing, std::string_view directory) {
  static constexpr std::array<std::pair<std::string_view, FileRole>, 17>
      kSidecars{{
          {"config.json", FileRole::kConfig},
          {"generation_config.json", FileRole::kGenerationConfig},
          {"quantization_config.json", FileRole::kQuantizationConfig},
          {"quant_config.json", FileRole::kQuantizationConfig},
          {"tokenizer.json", FileRole::kTokenizer},
          {"tokenizer_config.json", FileRole::kTokenizer},
          {"special_tokens_map.json", FileRole::kTokenizer},
          {"added_tokens.json", FileRole::kTokenizer},
          {"vocab.json", FileRole::kTokenizer},
          {"merges.txt", FileRole::kTokenizer},
          {"tokenizer.model", FileRole::kTokenizer},
          {"tiktoken.model", FileRole::kTokenizer},
          {"chat_template.jinja", FileRole::kPromptTemplate},
          {"chat_template.json", FileRole::kPromptTemplate},
          {"processor_config.json", FileRole::kConfig},
          {"preprocessor_config.json", FileRole::kConfig},
          {"video_preprocessor_config.json", FileRole::kConfig},
      }};
  std::vector<RequiredFile> files;
  for (const auto& [name, role] : kSidecars) {
    std::string path = directory.empty()
                           ? std::string(name)
                           : std::string(directory) + "/" + std::string(name);
    if (has_file(listing, path)) {
      files.push_back(RequiredFile{.path = std::move(path), .role = role});
    } else if (!directory.empty() && has_file(listing, name)) {
      // Repository-root sidecars apply to packages in subdirectories.
      files.push_back(RequiredFile{.path = std::string(name), .role = role});
    }
  }
  return files;
}

// --- InspectionContext -----------------------------------------------------

InspectionContext::InspectionContext(const ArtifactHandle& artifact,
                                     const ParseLimits& limits)
    : artifact_(artifact),
      limits_(limits),
      mappings_(artifact.manifest().files.size()) {}

std::optional<std::uint32_t> InspectionContext::find(
    std::string_view path) const {
  const auto& files = manifest().files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (files[i].path == path) {
      return static_cast<std::uint32_t>(i);
    }
  }
  return std::nullopt;
}

std::vector<std::uint32_t> InspectionContext::files_with_role(
    FileRole role) const {
  std::vector<std::uint32_t> result;
  const auto& files = manifest().files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (files[i].role == role) {
      result.push_back(static_cast<std::uint32_t>(i));
    }
  }
  return result;
}

std::vector<std::uint32_t> InspectionContext::files_with_suffix(
    std::string_view suffix) const {
  std::vector<std::uint32_t> result;
  const auto& files = manifest().files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (ends_with_ci(files[i].path, suffix)) {
      result.push_back(static_cast<std::uint32_t>(i));
    }
  }
  return result;
}

Result<std::span<const std::byte>> InspectionContext::bytes(
    std::uint32_t file_index) {
  if (file_index >= mappings_.size()) {
    return error(ErrorCode::kNotFound, "file index out of range", file_index);
  }
  if (!mappings_[file_index]) {
    auto mapping = artifact_.map_file(file_index);
    if (!mapping) {
      Error e = internal::restage(mapping.error(), Stage::kInspection);
      e.artifact = manifest().id.hex;
      return std::unexpected(std::move(e));
    }
    mappings_[file_index] = std::move(*mapping);
  }
  const std::optional<FileMapping>& mapping = mappings_[file_index];
  return mapping ? mapping->bytes() : std::span<const std::byte>{};
}

std::unexpected<Error> InspectionContext::error(
    ErrorCode code, std::string detail, std::uint32_t file_index) const {
  const auto& files = manifest().files;
  return std::unexpected(
      Error{.stage = Stage::kInspection,
            .code = code,
            .retryability = Retryability::kPermanent,
            .artifact = manifest().id.hex,
            .file = file_index < files.size() ? files[file_index].path : "",
            .detail = std::move(detail)});
}

Result<void> append_json_asset(InspectionContext& context,
                               std::uint32_t file_index,
                               std::vector<MetadataEntry>& metadata) {
  auto bytes = context.bytes(file_index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  internal::JsonLimits limits;
  limits.max_bytes = context.limits().max_header_bytes;
  limits.max_depth = context.limits().max_nesting_depth;
  limits.max_string_bytes = context.limits().max_string_bytes;
  const std::string& path = context.manifest().files[file_index].path;
  auto root = internal::parse_json(internal::as_chars(*bytes), limits,
                                   Stage::kInspection, path);
  if (!root) {
    Error e = root.error();
    e.artifact = context.manifest().id.hex;
    return std::unexpected(std::move(e));
  }
  if (!root->is_object()) {
    return context.error(ErrorCode::kMalformed, "JSON asset is not an object",
                         file_index);
  }
  const std::size_t before = metadata.size();
  flatten(*root, path + ":", file_index, metadata);
  if (metadata.size() - before > context.limits().max_metadata_entries) {
    return context.error(ErrorCode::kLimitExceeded,
                         "JSON asset has too many entries", file_index);
  }
  return {};
}

Result<void> append_repository_assets(InspectionContext& context,
                                      std::vector<MetadataEntry>& metadata) {
  const auto& files = context.manifest().files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string_view name = basename(files[i].path);
    const bool flattened =
        name == "config.json" || name == "generation_config.json" ||
        name == "tokenizer_config.json" || name == "quantization_config.json" ||
        name == "quant_config.json" || name == "processor_config.json" ||
        name == "preprocessor_config.json" ||
        name == "video_preprocessor_config.json";
    if (!flattened) {
      continue;
    }
    if (auto ok =
            append_json_asset(context, static_cast<std::uint32_t>(i), metadata);
        !ok) {
      return ok;
    }
  }
  return {};
}

}  // namespace metallm::models::formats
