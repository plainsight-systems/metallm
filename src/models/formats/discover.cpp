#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats {

using internal::JsonValue;

namespace {

bool has_file(std::span<const ListedFile> listing, std::string_view path) {
  return std::any_of(listing.begin(), listing.end(),
                     [&](const ListedFile& f) { return f.path == path; });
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

bool any_of_format(std::span<const ListedFile> listing,
                   ContainerFormat format) {
  return std::any_of(listing.begin(), listing.end(), [&](const ListedFile& f) {
    return format == ContainerFormat::kPytorch
               ? is_pytorch_candidate(f.path, listing)
               : format_of_path(f.path) == format;
  });
}

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

std::string join_path(std::string_view directory, std::string_view name) {
  if (directory.empty()) {
    return std::string(name);
  }
  std::string out;
  out.reserve(directory.size() + 1 + name.size());
  out.append(directory);
  out.push_back('/');
  out.append(name);
  return out;
}

const ListedFile* resolve_sidecar(std::span<const ListedFile> listing,
                                  std::string_view directory,
                                  std::string_view name) {
  const std::string local = join_path(directory, name);
  if (const ListedFile* file = find_listed(listing, local)) {
    return file;
  }
  if (!directory.empty()) {
    return find_listed(listing, name);
  }
  return nullptr;
}

Result<std::optional<JsonValue>> read_json_metadata(
    PackageReader& reader, const ListedFile& file,
    const DiscoveryLimits& limits) {
  if (file.length && *file.length > limits.max_metadata_bytes) {
    return internal::fail(Stage::kDiscovery, ErrorCode::kLimitExceeded,
                          "metadata file exceeds the discovery limit",
                          file.path);
  }
  const std::uint64_t wanted = file.length.value_or(limits.max_metadata_bytes);
  auto bytes = reader.read(file.path, 0, wanted);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  if (!file.length && bytes->size() == limits.max_metadata_bytes) {
    auto more = reader.read(file.path, limits.max_metadata_bytes, 1);
    if (!more) {
      return std::unexpected(more.error());
    }
    if (!more->empty()) {
      return internal::fail(Stage::kDiscovery, ErrorCode::kLimitExceeded,
                            "metadata file exceeds the discovery limit",
                            file.path);
    }
  }
  internal::JsonLimits json_limits;
  json_limits.max_bytes = limits.max_metadata_bytes;
  auto parsed = internal::parse_json(internal::as_chars(*bytes), json_limits,
                                     Stage::kDiscovery, file.path);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (!parsed->is_object()) {
    return std::optional<JsonValue>{};
  }
  return std::optional<JsonValue>{std::move(*parsed)};
}

void add_if_listed(std::span<const ListedFile> listing,
                   std::string_view directory, std::string_view relative_path,
                   FileRole role, std::set<std::string>& seen,
                   std::vector<RequiredFile>& out) {
  const ListedFile* listed = resolve_sidecar(listing, directory, relative_path);
  if (listed == nullptr) {
    return;
  }
  if (seen.insert(listed->path).second) {
    out.push_back(RequiredFile{.path = listed->path, .role = role});
  }
}

void collect_auto_map_scripts(const JsonValue& object,
                              std::span<const ListedFile> listing,
                              std::string_view directory, FileRole role,
                              std::set<std::string>& seen,
                              std::vector<RequiredFile>& out) {
  const JsonValue* auto_map = object.find("auto_map");
  if (auto_map == nullptr || !auto_map->is_object()) {
    return;
  }
  const auto handle_target = [&](std::string_view target) {
    // Targets have the form "module_name.ClassName"; ignore external repo refs.
    if (target.find("--") != std::string_view::npos ||
        target.find('/') != std::string_view::npos) {
      return;
    }
    const std::size_t dot = target.find('.');
    if (dot == std::string_view::npos || dot == 0) {
      return;
    }
    std::string script(target.substr(0, dot));
    script.append(".py");
    add_if_listed(listing, directory, script, role, seen, out);
  };
  for (const auto& [key, val] : auto_map->members) {
    (void)key;
    if (val.kind == JsonValue::Kind::kString) {
      handle_target(val.string);
    } else if (val.is_array()) {
      for (const auto& item : val.items) {
        if (item.kind == JsonValue::Kind::kString) {
          handle_target(item.string);
        }
      }
    }
  }
}

struct FamilyPattern {
  std::string_view model_type;
  std::string_view arch_prefix;
};

bool config_matches_family(const JsonValue& config, FamilyPattern pattern) {
  if (const JsonValue* mt = config.find("model_type");
      mt != nullptr && mt->kind == JsonValue::Kind::kString &&
      mt->string == pattern.model_type) {
    return true;
  }
  if (const JsonValue* archs = config.find("architectures");
      archs != nullptr && archs->is_array()) {
    for (const auto& item : archs->items) {
      if (item.kind == JsonValue::Kind::kString &&
          item.string.starts_with(pattern.arch_prefix)) {
        return true;
      }
    }
  }
  return false;
}

std::string_view package_directory(const DiscoveryResult& result) {
  for (const auto& f : result.files) {
    if (f.role == FileRole::kWeightIndex || f.role == FileRole::kWeights) {
      return directory_of(f.path);
    }
  }
  return {};
}

}  // namespace

bool is_pytorch_candidate(std::string_view path,
                          std::span<const ListedFile> listing) {
  if (format_of_path(path) != ContainerFormat::kPytorch) {
    return false;
  }
  if (!ascii_lower(path).ends_with(".bin")) {
    return true;
  }
  const std::string_view directory = directory_of(path);
  return std::none_of(listing.begin(), listing.end(), [&](const ListedFile& f) {
    return format_of_path(f.path) == ContainerFormat::kOnnx &&
           directory_of(f.path) == directory;
  });
}

Result<std::vector<RequiredFile>> discover_model_profile_assets(
    std::span<const ListedFile> listing, std::string_view directory,
    PackageReader& reader, const DiscoveryLimits& limits) {
  std::vector<RequiredFile> discovered;
  std::set<std::string> seen;

  bool is_qwen4 = false;
  bool is_gemma4 = false;

  if (const ListedFile* cfg_file =
          resolve_sidecar(listing, directory, "config.json")) {
    auto cfg = read_json_metadata(reader, *cfg_file, limits);
    if (!cfg) {
      return std::unexpected(cfg.error());
    }
    if (cfg->has_value()) {
      const JsonValue& root = **cfg;
      is_qwen4 = config_matches_family(
          root,
          FamilyPattern{.model_type = "qwen4_moe", .arch_prefix = "Qwen4Moe"});
      is_gemma4 = config_matches_family(
          root, FamilyPattern{.model_type = "gemma4", .arch_prefix = "Gemma4"});
      collect_auto_map_scripts(root, listing, directory, FileRole::kConfig,
                               seen, discovered);
    }
  }

  if (const ListedFile* tok_file =
          resolve_sidecar(listing, directory, "tokenizer_config.json")) {
    auto tok = read_json_metadata(reader, *tok_file, limits);
    if (!tok) {
      return std::unexpected(tok.error());
    }
    if (tok->has_value()) {
      const JsonValue& root = **tok;
      collect_auto_map_scripts(root, listing, directory, FileRole::kTokenizer,
                               seen, discovered);
      if (const JsonValue* cls = root.find("tokenizer_class");
          cls != nullptr && cls->kind == JsonValue::Kind::kString &&
          cls->string == "Qwen4Tokenizer") {
        is_qwen4 = true;
      }
      for (const char* field : {"vocab_file", "tokenizer_file"}) {
        if (const JsonValue* v = root.find(field);
            v != nullptr && v->kind == JsonValue::Kind::kString &&
            !v->string.empty() && v->string.find("..") == std::string::npos) {
          add_if_listed(listing, directory, v->string, FileRole::kTokenizer,
                        seen, discovered);
        }
      }
    }
  }

  if (is_qwen4) {
    // Qwen4 checkpoints carry tiktoken.model, custom tokenizer/encoding scripts
    // (collected via auto_map and explicit profile assets), and a
    // tokenizer-compat/ directory.
    static constexpr std::array<std::pair<std::string_view, FileRole>, 10>
        kQwen4Assets{{
            {"tiktoken.model", FileRole::kTokenizer},
            {"encoding_qwen4.py", FileRole::kTokenizer},
            {"tokenizer-compat/tokenizer.json", FileRole::kTokenizer},
            {"tokenizer-compat/tokenizer_config.json", FileRole::kTokenizer},
            {"tokenizer-compat/vocab.json", FileRole::kTokenizer},
            {"tokenizer-compat/merges.txt", FileRole::kTokenizer},
            {"tokenizer-compat/chat_template.jinja", FileRole::kPromptTemplate},
            {"processor_config.json", FileRole::kConfig},
            {"preprocessor_config.json", FileRole::kConfig},
            {"video_preprocessor_config.json", FileRole::kConfig},
        }};
    for (const auto& [path, role] : kQwen4Assets) {
      add_if_listed(listing, directory, path, role, seen, discovered);
    }
  }

  if (is_gemma4) {
    static constexpr std::array<std::pair<std::string_view, FileRole>, 3>
        kGemma4Assets{{
            {"processor_config.json", FileRole::kConfig},
            {"preprocessor_config.json", FileRole::kConfig},
            {"chat_template.jinja", FileRole::kPromptTemplate},
        }};
    for (const auto& [path, role] : kGemma4Assets) {
      add_if_listed(listing, directory, path, role, seen, discovered);
    }
  }

  return discovered;
}

Result<DiscoveryResult> discover(std::span<const ListedFile> listing,
                                 const VariantSelection& selection,
                                 PackageReader& reader,
                                 const DiscoveryLimits& limits) {
  if (selection.filename && selection.quantization) {
    return internal::fail(Stage::kDiscovery, ErrorCode::kInvalidArgument,
                          "select either a filename or a quantization");
  }
  std::optional<ContainerFormat> format;
  if (selection.filename) {
    format = format_of_path(*selection.filename);
    if (!format) {
      return internal::fail(Stage::kDiscovery, ErrorCode::kUnsupported,
                            "no reader for selected file", *selection.filename);
    }
  } else if (selection.quantization) {
    format = ContainerFormat::kGguf;
  } else if (has_file(listing, "model.safetensors") ||
             has_file(listing, "model.safetensors.index.json")) {
    format = ContainerFormat::kSafetensors;
  } else {
    // Without a selection, prefer formats in this order; a repository that
    // offers several GGUF variants still needs a quantization selection,
    // which discover_gguf reports.
    for (const ContainerFormat candidate :
         {ContainerFormat::kGguf, ContainerFormat::kSafetensors,
          ContainerFormat::kPytorch, ContainerFormat::kOnnx,
          ContainerFormat::kCoreMl}) {
      if (any_of_format(listing, candidate)) {
        format = candidate;
        break;
      }
    }
  }
  if (!format) {
    return internal::fail(Stage::kDiscovery, ErrorCode::kUnsupported,
                          "no supported model files in the package");
  }
  Result<DiscoveryResult> result = internal::fail(
      Stage::kDiscovery, ErrorCode::kUnsupported, "unknown format");
  switch (*format) {
    case ContainerFormat::kGguf:
      result = discover_gguf(listing, selection, reader, limits);
      break;
    case ContainerFormat::kSafetensors:
      result = discover_safetensors(listing, selection, reader, limits);
      break;
    case ContainerFormat::kPytorch:
      result = discover_pytorch(listing, selection, reader, limits);
      break;
    case ContainerFormat::kOnnx:
      result = discover_onnx(listing, selection, reader, limits);
      break;
    case ContainerFormat::kCoreMl:
      result = discover_coreml(listing, selection, reader, limits);
      break;
  }
  if (!result) {
    return result;
  }
  if (*format == ContainerFormat::kSafetensors ||
      *format == ContainerFormat::kPytorch) {
    const std::string_view dir = package_directory(*result);
    auto profile_assets =
        discover_model_profile_assets(listing, dir, reader, limits);
    if (!profile_assets) {
      return std::unexpected(profile_assets.error());
    }
    std::set<std::string> present;
    for (const auto& f : result->files) {
      present.insert(f.path);
    }
    for (auto& asset : *profile_assets) {
      if (present.insert(asset.path).second) {
        if (result->files.size() >= limits.max_files) {
          return internal::fail(Stage::kDiscovery, ErrorCode::kLimitExceeded,
                                "package exceeds maximum file count");
        }
        result->files.push_back(std::move(asset));
      }
    }
  }
  return result;
}

}  // namespace metallm::models::formats
