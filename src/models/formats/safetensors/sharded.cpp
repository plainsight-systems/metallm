#include "models/formats/safetensors/sharded.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "models/adapters/component_classifier.hpp"
#include "models/formats/format_paths.hpp"

namespace metallm::models::formats::sharded {

using internal::JsonValue;

namespace {

// Joins message parts without temporary strings.
template <class... Parts>
std::string concat(const Parts&... parts) {
  std::string out;
  ((out += parts), ...);
  return out;
}

constexpr std::size_t kMaxListedVariants = 20;

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

std::string join(std::string_view directory, std::string_view name) {
  if (directory.empty()) {
    return std::string(name);
  }
  return std::string(directory) + "/" + std::string(name);
}

const ListedFile* find_listed(std::span<const ListedFile> listing,
                              std::string_view path) {
  for (const auto& file : listing) {
    if (file.path == path) {
      return &file;
    }
  }
  return nullptr;
}

std::unexpected<Error> discovery_error(ErrorCode code, std::string detail,
                                       std::string file = {}) {
  return internal::fail(Stage::kDiscovery, code, std::move(detail),
                        std::move(file));
}

// Reads a whole listed metadata file within the discovery limit.
Result<std::vector<std::byte>> read_whole(PackageReader& reader,
                                          const ListedFile& file,
                                          std::uint64_t max_bytes) {
  if (file.length && *file.length > max_bytes) {
    return discovery_error(ErrorCode::kLimitExceeded,
                           "metadata file exceeds the discovery limit",
                           file.path);
  }
  const std::uint64_t wanted = file.length.value_or(max_bytes);
  auto bytes = reader.read(file.path, 0, wanted);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  if (!file.length && bytes->size() == max_bytes) {
    auto more = reader.read(file.path, max_bytes, 1);
    if (!more) {
      return std::unexpected(more.error());
    }
    if (!more->empty()) {
      return discovery_error(ErrorCode::kLimitExceeded,
                             "metadata file exceeds the discovery limit",
                             file.path);
    }
  }
  return bytes;
}

std::string list_names(const std::vector<std::string>& names) {
  std::string text;
  for (std::size_t i = 0; i < names.size() && i < kMaxListedVariants; ++i) {
    text += (i == 0 ? "" : ", ") + names[i];
  }
  if (names.size() > kMaxListedVariants) {
    text += ", ...";
  }
  return text;
}

std::optional<MetadataValue> scalar_value(const JsonValue& value) {
  MetadataValue out;
  switch (value.kind) {
    case JsonValue::Kind::kBool:
      out.value = value.boolean;
      return out;
    case JsonValue::Kind::kInteger:
      out.value = value.integer;
      return out;
    case JsonValue::Kind::kUnsigned:
      out.value = value.unsigned_integer;
      return out;
    case JsonValue::Kind::kDouble:
      out.value = value.number;
      return out;
    case JsonValue::Kind::kString:
      out.value = value.string;
      return out;
    default:
      return std::nullopt;
  }
}

Result<components::FamilyConfig> load_discovery_family_config(
    std::span<const ListedFile> listing, std::string_view directory,
    PackageReader& reader, const DiscoveryLimits& limits) {
  const std::string local = join(directory, "config.json");
  const ListedFile* cfg_file = find_listed(listing, local);
  if (cfg_file == nullptr && !directory.empty()) {
    cfg_file = find_listed(listing, "config.json");
  }
  if (cfg_file == nullptr) {
    return components::FamilyConfig{};
  }
  auto bytes = read_whole(reader, *cfg_file, limits.max_metadata_bytes);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  internal::JsonLimits json_limits;
  json_limits.max_bytes = limits.max_metadata_bytes;
  auto parsed = internal::parse_json(internal::as_chars(*bytes), json_limits,
                                     Stage::kDiscovery, cfg_file->path);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  return components::parse_family_config_json(*parsed);
}

Result<components::FamilyConfig> load_inspection_family_config(
    InspectionContext& context, std::string_view directory) {
  const std::string local = join(directory, "config.json");
  std::optional<std::uint32_t> cfg_index;
  const auto& files = context.manifest().files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (files[i].path == local) {
      cfg_index = static_cast<std::uint32_t>(i);
      break;
    }
  }
  if (!cfg_index.has_value() && !directory.empty()) {
    for (std::size_t i = 0; i < files.size(); ++i) {
      if (files[i].path == "config.json") {
        cfg_index = static_cast<std::uint32_t>(i);
        break;
      }
    }
  }
  if (!cfg_index.has_value()) {
    return components::FamilyConfig{};
  }
  auto bytes = context.bytes(*cfg_index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  internal::JsonLimits json_limits;
  json_limits.max_bytes = context.limits().max_header_bytes;
  auto parsed =
      internal::parse_json(internal::as_chars(*bytes), json_limits,
                           Stage::kInspection, files[*cfg_index].path);
  if (!parsed) {
    Error error = parsed.error();
    error.artifact = context.manifest().id.hex;
    return std::unexpected(std::move(error));
  }
  return components::parse_family_config_json(*parsed);
}

}  // namespace

Result<ShardIndex> parse_index(std::string_view text,
                               std::string_view index_path,
                               std::uint64_t max_bytes, Stage stage) {
  internal::JsonLimits limits;
  limits.max_bytes = max_bytes;
  limits.max_depth = 8;
  auto root = internal::parse_json(text, limits, stage, index_path);
  if (!root) {
    return std::unexpected(root.error());
  }
  const auto invalid = [&](std::string detail) {
    return internal::fail(stage, ErrorCode::kMalformed,
                          "shard index: " + std::move(detail),
                          std::string(index_path));
  };
  if (!root->is_object()) {
    return invalid("root is not an object");
  }
  const JsonValue* weight_map = root->find("weight_map");
  if (weight_map == nullptr || !weight_map->is_object()) {
    return invalid("missing weight_map object");
  }
  const std::string_view directory = directory_of(index_path);
  ShardIndex index;
  index.weight_map.reserve(weight_map->members.size());
  std::set<std::string> seen;
  for (const auto& [tensor, shard] : weight_map->members) {
    if (!shard.is_string()) {
      return invalid("shard of " + tensor + " is not a string");
    }
    if (!internal::is_safe_relative_path(shard.string)) {
      return invalid("unsafe shard path " + shard.string);
    }
    std::string path = join(directory, shard.string);
    if (seen.insert(path).second) {
      index.shards.push_back(path);
    }
    index.weight_map.emplace_back(tensor, std::move(path));
  }
  if (index.weight_map.empty()) {
    return invalid("weight_map is empty");
  }
  if (const JsonValue* metadata = root->find("metadata")) {
    if (!metadata->is_object()) {
      return invalid("metadata is not an object");
    }
    for (const auto& [key, value] : metadata->members) {
      if (auto scalar = scalar_value(value)) {
        index.metadata.emplace_back(key, std::move(*scalar));
      }
    }
  }
  return index;
}

Result<DiscoveryResult> discover(std::span<const ListedFile> listing,
                                 const VariantSelection& selection,
                                 PackageReader& reader,
                                 const DiscoveryLimits& limits,
                                 const PackageNames& names) {
  if (selection.quantization) {
    return discovery_error(ErrorCode::kInvalidArgument,
                           "quantization selection applies to GGUF packages");
  }
  const auto is_index = [&](std::string_view path) {
    return ascii_lower(path).ends_with(names.index_suffix);
  };
  std::optional<std::string> index_path;
  std::optional<std::string> single_path;
  if (selection.filename) {
    const std::string& name = *selection.filename;
    if (find_listed(listing, name) == nullptr) {
      return discovery_error(ErrorCode::kNotFound,
                             "selected file is not in the package", name);
    }
    if (is_index(name)) {
      index_path = name;
    } else if (names.is_weight_file(name)) {
      single_path = name;
    } else {
      return discovery_error(ErrorCode::kUnsupported,
                             "selected file is not a weight file", name);
    }
  } else if (find_listed(listing, names.index) != nullptr) {
    index_path = std::string(names.index);
  } else if (find_listed(listing, names.single) != nullptr) {
    single_path = std::string(names.single);
  } else {
    std::vector<std::string> indices;
    std::vector<std::string> weights;
    for (const auto& file : listing) {
      if (is_index(file.path)) {
        indices.push_back(file.path);
      } else if (names.is_weight_file(file.path)) {
        weights.push_back(file.path);
      }
    }
    if (indices.size() == 1) {
      index_path = indices.front();
    } else if (indices.empty() && weights.size() == 1) {
      single_path = weights.front();
    } else if (indices.empty() && weights.empty()) {
      return discovery_error(ErrorCode::kNotFound,
                             "package has no weight files of this format");
    } else {
      std::vector<std::string> candidates = indices.empty() ? weights : indices;
      std::sort(candidates.begin(), candidates.end());
      return discovery_error(
          ErrorCode::kInvalidArgument,
          "package offers several variants; select a filename: " +
              list_names(candidates));
    }
  }

  DiscoveryResult result{.format = names.format, .selection = {}, .files = {}};
  std::string_view directory;
  if (index_path) {
    const ListedFile* listed = find_listed(listing, *index_path);
    auto bytes = read_whole(reader, *listed, limits.max_metadata_bytes);
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    auto index = parse_index(internal::as_chars(*bytes), *index_path,
                             limits.max_metadata_bytes, Stage::kDiscovery);
    if (!index) {
      return std::unexpected(index.error());
    }
    result.files.push_back(
        RequiredFile{.path = *index_path, .role = FileRole::kWeightIndex});
    directory = directory_of(*index_path);
    std::optional<std::set<std::string>> needed_shards;
    if (selection.components.has_value()) {
      auto family_cfg =
          load_discovery_family_config(listing, directory, reader, limits);
      if (!family_cfg) {
        return std::unexpected(family_cfg.error());
      }
      if (family_cfg->family != components::Family::kUnknown) {
        // Keep every shard that contains at least one tensor NOT positively
        // identified as an unselected optional component. Shared shards and
        // shards containing unknown or out-of-bounds tensors are kept whole.
        std::set<std::string> selected_shards;
        for (const auto& [tensor, shard] : index->weight_map) {
          if (!components::is_omittable_optional_tensor(
                  *family_cfg, *selection.components, tensor)) {
            selected_shards.insert(shard);
          }
        }
        if (selected_shards.empty()) {
          return discovery_error(
              ErrorCode::kInconsistent,
              "component selection left no weight shards to acquire",
              *index_path);
        }
        needed_shards = std::move(selected_shards);
      }
    }
    for (const auto& shard : index->shards) {
      if (needed_shards.has_value() && !needed_shards->contains(shard)) {
        continue;
      }
      if (find_listed(listing, shard) == nullptr) {
        return discovery_error(
            ErrorCode::kInconsistent,
            "index names a shard absent from the package: " + shard,
            *index_path);
      }
      result.files.push_back(
          RequiredFile{.path = shard, .role = FileRole::kWeights});
    }
    result.selection = *index_path;
    if (selection.components.has_value()) {
      result.selection +=
          components::format_selection_suffix(*selection.components);
    }
  } else {
    result.files.push_back(
        RequiredFile{.path = *single_path, .role = FileRole::kWeights});
    result.selection = *single_path;
    if (selection.components.has_value()) {
      result.selection +=
          components::format_selection_suffix(*selection.components);
    }
    directory = directory_of(*single_path);
  }
  for (auto& sidecar : repository_sidecars(listing, directory)) {
    result.files.push_back(std::move(sidecar));
  }
  if (result.files.size() > limits.max_files) {
    return discovery_error(ErrorCode::kLimitExceeded,
                           "package needs more files than the limit allows");
  }
  return result;
}

Result<std::optional<std::uint32_t>> find_index(InspectionContext& context,
                                                std::string_view suffix) {
  std::optional<std::uint32_t> found;
  for (const std::uint32_t file : context.files_with_suffix(suffix)) {
    if (found) {
      return context.error(ErrorCode::kInconsistent,
                           "artifact contains more than one shard index", file);
    }
    found = file;
  }
  return found;
}

Result<ShardIndex> load_index(InspectionContext& context,
                              std::uint32_t file_index,
                              std::vector<MetadataEntry>& metadata,
                              MetadataEntry::Origin origin) {
  auto bytes = context.bytes(file_index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  const std::string& path = context.manifest().files[file_index].path;
  auto index =
      parse_index(internal::as_chars(*bytes), path,
                  context.limits().max_header_bytes, Stage::kInspection);
  if (!index) {
    Error error = index.error();
    error.artifact = context.manifest().id.hex;
    return std::unexpected(std::move(error));
  }
  for (const auto& [key, value] : index->metadata) {
    metadata.push_back(MetadataEntry{.key = concat(path, ":metadata.", key),
                                     .value = value,
                                     .origin = origin,
                                     .file_index = file_index});
  }
  return index;
}

Result<void> reconcile(
    InspectionContext& context, std::uint32_t index_file,
    const ShardIndex& index,
    std::span<const std::pair<std::string, std::string>> tensor_files,
    std::span<const std::uint32_t> weight_files) {
  const std::set<std::string> shards(index.shards.begin(), index.shards.end());
  std::set<std::string> present_shards;
  for (const std::uint32_t file : weight_files) {
    const std::string& path = context.manifest().files[file].path;
    if (!shards.contains(path)) {
      return context.error(ErrorCode::kInconsistent,
                           "weight file is not named by the shard index", file);
    }
    present_shards.insert(path);
  }
  auto parsed_selection = components::parse_selection_suffix(
      context.manifest().selection, Stage::kInspection);
  if (!parsed_selection) {
    return context.error(parsed_selection.error().code,
                         parsed_selection.error().detail.str(), index_file);
  }
  std::set<std::string> allowed_omitted_shards;
  if (present_shards.size() < shards.size() && parsed_selection->has_value()) {
    const std::string_view index_dir =
        directory_of(context.manifest().files[index_file].path);
    auto family_cfg = load_inspection_family_config(context, index_dir);
    if (!family_cfg) {
      return std::unexpected(family_cfg.error());
    }
    if (family_cfg->family != components::Family::kUnknown) {
      std::set<std::string> disallowed_omissions;
      for (const auto& [tensor, shard] : index.weight_map) {
        if (present_shards.contains(shard)) {
          continue;
        }
        if (!components::is_omittable_optional_tensor(
                *family_cfg, **parsed_selection, tensor)) {
          disallowed_omissions.insert(shard);
        }
      }
      for (const std::string& shard : shards) {
        if (!present_shards.contains(shard) &&
            !disallowed_omissions.contains(shard)) {
          allowed_omitted_shards.insert(shard);
        }
      }
    }
  }

  std::unordered_map<std::string, std::string> actual;
  actual.reserve(tensor_files.size());
  for (const auto& [tensor, file] : tensor_files) {
    actual.emplace(tensor, file);
  }
  std::size_t expected_present_count = 0;
  for (const auto& [tensor, shard] : index.weight_map) {
    const auto it = actual.find(tensor);
    if (allowed_omitted_shards.contains(shard)) {
      if (it != actual.end()) {
        return context.error(ErrorCode::kInconsistent,
                             concat("indexed tensor ", tensor, " is in ",
                                    it->second, ", not ", shard),
                             index_file);
      }
      continue;
    }
    ++expected_present_count;
    if (it == actual.end()) {
      return context.error(
          ErrorCode::kInconsistent,
          concat("indexed tensor ", tensor, " is missing from ", shard),
          index_file);
    }
    if (it->second != shard) {
      return context.error(ErrorCode::kInconsistent,
                           concat("indexed tensor ", tensor, " is in ",
                                  it->second, ", not ", shard),
                           index_file);
    }
  }
  if (actual.size() != expected_present_count) {
    std::set<std::string> indexed;
    for (const auto& entry : index.weight_map) {
      indexed.insert(entry.first);
    }
    for (const auto& [tensor, file] : tensor_files) {
      if (!indexed.contains(tensor)) {
        return context.error(ErrorCode::kInconsistent,
                             concat("tensor ", tensor, " in ", file,
                                    " is not named by the shard index"),
                             index_file);
      }
    }
  }
  return {};
}

}  // namespace metallm::models::formats::sharded
