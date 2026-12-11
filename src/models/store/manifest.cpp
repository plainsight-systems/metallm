#include <algorithm>
#include <string>
#include <utility>

#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "models/store/store_internal.hpp"

namespace metallm::models::store_internal {

using internal::JsonValue;

namespace {

constexpr Stage kStage = Stage::kStore;

std::string kind_name(SourceIdentity::Kind kind) {
  switch (kind) {
    case SourceIdentity::Kind::kHuggingFace:
      return "huggingface";
    case SourceIdentity::Kind::kHttps:
      return "https";
    case SourceIdentity::Kind::kLocal:
      return "local";
  }
  return "unknown";
}

std::optional<SourceIdentity::Kind> kind_from_name(std::string_view name) {
  if (name == "huggingface") {
    return SourceIdentity::Kind::kHuggingFace;
  }
  if (name == "https") {
    return SourceIdentity::Kind::kHttps;
  }
  if (name == "local") {
    return SourceIdentity::Kind::kLocal;
  }
  return std::nullopt;
}

JsonValue source_json(const SourceIdentity& source) {
  return JsonValue::make_object({
      {"kind", JsonValue::make_string(kind_name(source.kind))},
      {"locator", JsonValue::make_string(source.locator)},
      {"requested_revision", JsonValue::make_string(source.requested_revision)},
      {"resolved_revision", JsonValue::make_string(source.resolved_revision)},
  });
}

std::string digest_hex(const Sha256& digest) {
  return internal::to_hex(digest);
}

std::unexpected<Error> invalid(std::string detail) {
  return internal::fail(kStage, ErrorCode::kMalformed,
                        "manifest: " + std::move(detail));
}

Result<std::string> get_string(const JsonValue& object, std::string_view key) {
  const JsonValue* value = object.find(key);
  if (value == nullptr || !value->is_string()) {
    return invalid("missing string field " + std::string(key));
  }
  return value->string;
}

Result<std::uint64_t> get_uint(const JsonValue& object, std::string_view key) {
  const JsonValue* value = object.find(key);
  const std::optional<std::uint64_t> number =
      value != nullptr ? value->as_uint64() : std::nullopt;
  if (!number) {
    return invalid("missing unsigned field " + std::string(key));
  }
  return *number;
}

}  // namespace

bool is_valid_package_path(std::string_view path) {
  if (!internal::is_safe_relative_path(path)) {
    return false;
  }
  // No component may use the reserved prefix.
  std::size_t start = 0;
  while (start < path.size()) {
    if (path.substr(start).starts_with(kReservedPrefix)) {
      return false;
    }
    const std::size_t slash = path.find('/', start);
    if (slash == std::string_view::npos) {
      break;
    }
    start = slash + 1;
  }
  return true;
}

std::string role_name(FileRole role) {
  switch (role) {
    case FileRole::kWeights:
      return "weights";
    case FileRole::kWeightIndex:
      return "weight_index";
    case FileRole::kConfig:
      return "config";
    case FileRole::kQuantizationConfig:
      return "quantization_config";
    case FileRole::kGenerationConfig:
      return "generation_config";
    case FileRole::kTokenizer:
      return "tokenizer";
    case FileRole::kPromptTemplate:
      return "prompt_template";
    case FileRole::kGraph:
      return "graph";
    case FileRole::kExternalData:
      return "external_data";
    case FileRole::kFrameworkPackage:
      return "framework_package";
    case FileRole::kOther:
      return "other";
  }
  return "other";
}

std::optional<FileRole> role_from_name(std::string_view name) {
  for (const FileRole role :
       {FileRole::kWeights, FileRole::kWeightIndex, FileRole::kConfig,
        FileRole::kQuantizationConfig, FileRole::kGenerationConfig,
        FileRole::kTokenizer, FileRole::kPromptTemplate, FileRole::kGraph,
        FileRole::kExternalData, FileRole::kFrameworkPackage,
        FileRole::kOther}) {
    if (role_name(role) == name) {
      return role;
    }
  }
  return std::nullopt;
}

bool is_artifact_id(std::string_view text) {
  return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

ArtifactId compute_artifact_id(const std::vector<SourceIdentity>& sources,
                               std::string_view selection,
                               const std::vector<ManifestFile>& files) {
  // Files are ordered by path (unique within an artifact).
  std::vector<std::size_t> order(files.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return files[a].path < files[b].path;
  });
  // Identity covers what was obtained, not how it was asked for: the
  // requested revision ("main" or its commit) does not enter the ID.
  std::vector<JsonValue> source_values;
  source_values.reserve(sources.size());
  for (const auto& source : sources) {
    source_values.push_back(JsonValue::make_object({
        {"kind", JsonValue::make_string(kind_name(source.kind))},
        {"locator", JsonValue::make_string(source.locator)},
        {"resolved_revision", JsonValue::make_string(source.resolved_revision)},
    }));
  }
  std::vector<JsonValue> file_values;
  file_values.reserve(order.size());
  for (const std::size_t index : order) {
    const ManifestFile* file = &files[index];
    file_values.push_back(JsonValue::make_object({
        {"path", JsonValue::make_string(file->path)},
        {"length", JsonValue::make_unsigned(file->length)},
        {"sha256", JsonValue::make_string(digest_hex(file->content_digest))},
    }));
  }
  const JsonValue canonical = JsonValue::make_object({
      {"metallm_artifact_id", JsonValue::make_unsigned(1)},
      {"sources", JsonValue::make_array(std::move(source_values))},
      {"selection", JsonValue::make_string(std::string(selection))},
      {"files", JsonValue::make_array(std::move(file_values))},
  });
  const std::string text = internal::write_json(canonical);
  const auto digest = internal::sha256(
      {reinterpret_cast<const std::byte*>(text.data()), text.size()});
  return ArtifactId{internal::to_hex(digest)};
}

std::string serialize_manifest(const ArtifactManifest& manifest) {
  std::vector<JsonValue> sources;
  sources.reserve(manifest.sources.size());
  for (const auto& source : manifest.sources) {
    sources.push_back(source_json(source));
  }
  std::vector<JsonValue> files;
  files.reserve(manifest.files.size());
  for (const auto& file : manifest.files) {
    std::vector<JsonValue::Member> members = {
        {"path", JsonValue::make_string(file.path)},
        {"role", JsonValue::make_string(role_name(file.role))},
        {"source", JsonValue::make_unsigned(file.source)},
        {"length", JsonValue::make_unsigned(file.length)},
        {"sha256", JsonValue::make_string(digest_hex(file.content_digest))},
    };
    if (file.source_digest) {
      members.emplace_back(
          "source_digest",
          JsonValue::make_object({
              {"algorithm",
               JsonValue::make_string(file.source_digest->algorithm ==
                                              SourceDigest::Algorithm::kSha256
                                          ? "sha256"
                                          : "git-blob-sha1")},
              {"hex", JsonValue::make_string(file.source_digest->hex)},
          }));
    }
    if (file.validator) {
      members.emplace_back("validator",
                           JsonValue::make_string(*file.validator));
    }
    files.push_back(JsonValue::make_object(std::move(members)));
  }
  return internal::write_json(JsonValue::make_object({
      {"format_version",
       JsonValue::make_unsigned(ArtifactManifest::kFormatVersion)},
      {"id", JsonValue::make_string(manifest.id.hex)},
      {"selection", JsonValue::make_string(manifest.selection)},
      {"sources", JsonValue::make_array(std::move(sources))},
      {"files", JsonValue::make_array(std::move(files))},
  }));
}

Result<ArtifactManifest> parse_manifest(std::string_view text,
                                        const StoreLimits& limits) {
  internal::JsonLimits json_limits;
  json_limits.max_bytes = limits.max_manifest_bytes;
  json_limits.max_depth = 8;
  auto root = internal::parse_json(text, json_limits, kStage, kManifestName);
  if (!root) {
    return std::unexpected(root.error());
  }
  if (!root->is_object()) {
    return invalid("root is not an object");
  }
  auto version = get_uint(*root, "format_version");
  if (!version) {
    return std::unexpected(version.error());
  }
  if (*version != ArtifactManifest::kFormatVersion) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "manifest format version " + std::to_string(*version));
  }
  ArtifactManifest manifest;
  auto id = get_string(*root, "id");
  auto selection = get_string(*root, "selection");
  if (!id || !selection) {
    return std::unexpected(!id ? id.error() : selection.error());
  }
  if (!is_artifact_id(*id)) {
    return invalid("invalid artifact id");
  }
  manifest.id = ArtifactId{*id};
  manifest.selection = *selection;

  const JsonValue* sources = root->find("sources");
  if (sources == nullptr || !sources->is_array()) {
    return invalid("missing sources");
  }
  for (const auto& value : sources->items) {
    auto kind = get_string(value, "kind");
    auto locator = get_string(value, "locator");
    auto requested = get_string(value, "requested_revision");
    auto resolved = get_string(value, "resolved_revision");
    if (!kind || !locator || !requested || !resolved) {
      return invalid("incomplete source");
    }
    const auto parsed_kind = kind_from_name(*kind);
    if (!parsed_kind) {
      return invalid("unknown source kind " + *kind);
    }
    manifest.sources.push_back(SourceIdentity{.kind = *parsed_kind,
                                              .locator = *locator,
                                              .requested_revision = *requested,
                                              .resolved_revision = *resolved});
  }

  const JsonValue* files = root->find("files");
  if (files == nullptr || !files->is_array()) {
    return invalid("missing files");
  }
  if (files->items.size() > limits.max_files_per_artifact) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "manifest lists too many files");
  }
  for (const auto& value : files->items) {
    auto path = get_string(value, "path");
    auto role = get_string(value, "role");
    auto source = get_uint(value, "source");
    auto length = get_uint(value, "length");
    auto sha = get_string(value, "sha256");
    if (!path || !role || !source || !length || !sha) {
      return invalid("incomplete file entry");
    }
    if (!is_valid_package_path(*path)) {
      return invalid("unsafe file path " + *path);
    }
    const auto parsed_role = role_from_name(*role);
    const auto digest = internal::from_hex<32>(*sha);
    if (!parsed_role || !digest || *source >= manifest.sources.size()) {
      return invalid("invalid file entry " + *path);
    }
    ManifestFile file{.path = *path,
                      .role = *parsed_role,
                      .source = static_cast<std::uint32_t>(*source),
                      .length = *length,
                      .content_digest = *digest,
                      .source_digest = std::nullopt,
                      .validator = std::nullopt};
    if (const JsonValue* sd = value.find("source_digest")) {
      auto algorithm = get_string(*sd, "algorithm");
      auto hex = get_string(*sd, "hex");
      if (!algorithm || !hex ||
          (*algorithm != "sha256" && *algorithm != "git-blob-sha1")) {
        return invalid("invalid source digest for " + *path);
      }
      file.source_digest =
          SourceDigest{.algorithm = *algorithm == "sha256"
                                        ? SourceDigest::Algorithm::kSha256
                                        : SourceDigest::Algorithm::kGitBlobSha1,
                       .hex = *hex};
    }
    if (const JsonValue* validator = value.find("validator")) {
      if (!validator->is_string()) {
        return invalid("invalid validator for " + *path);
      }
      file.validator = validator->string;
    }
    manifest.files.push_back(std::move(file));
  }

  const ArtifactId expected =
      compute_artifact_id(manifest.sources, manifest.selection, manifest.files);
  if (!(expected == manifest.id)) {
    return internal::fail(kStage, ErrorCode::kIntegrity,
                          "manifest id does not match its contents");
  }
  return manifest;
}

}  // namespace metallm::models::store_internal
