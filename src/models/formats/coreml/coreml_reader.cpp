// Core ML inspection: .mlmodel specifications, .mlpackage packages and
// .mlmodelc compiled packages → FrameworkProgram, plus a MIL GraphProgram for
// ML programs in source form.
//
// Compiled packages are framework-internal: their bindings are filled in by
// Core ML at preparation, so the reader exposes the package's files and
// leaves bindings, version and model type unset.

#include <array>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "models/formats/coreml/coreml_internal.hpp"

namespace metallm::models::formats {

namespace {

using coreml::ProgramLocation;

// "major[.minor[.patch]]" with decimal components.
std::optional<std::array<std::uint64_t, 3>> parse_version(
    std::string_view text) {
  std::array<std::uint64_t, 3> parts{};
  std::size_t part = 0;
  bool has_digit = false;
  for (const char c : text) {
    if (c == '.') {
      if (!has_digit || ++part == parts.size()) {
        return std::nullopt;
      }
      has_digit = false;
    } else if (c >= '0' && c <= '9') {
      if (parts[part] > (UINT64_MAX - 9) / 10) {
        return std::nullopt;
      }
      parts[part] = parts[part] * 10 + static_cast<std::uint64_t>(c - '0');
      has_digit = true;
    } else {
      return std::nullopt;
    }
  }
  if (!has_digit) {
    return std::nullopt;
  }
  return parts;
}

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

std::unexpected<Error> artifact_error(const InspectionContext& context,
                                      ErrorCode code, std::string detail) {
  return std::unexpected(Error{.stage = Stage::kInspection,
                               .code = code,
                               .retryability = Retryability::kPermanent,
                               .artifact = context.manifest().id.hex,
                               .file = {},
                               .detail = std::move(detail)});
}

// The specification path named by a package's Manifest.json.
Result<std::string> package_specification(InspectionContext& context,
                                          const std::string& root) {
  const std::string manifest_path = root + "/Manifest.json";
  const auto index = context.find(manifest_path);
  if (!index) {
    return artifact_error(context, ErrorCode::kInconsistent,
                          "Core ML package " + root + " has no Manifest.json");
  }
  auto bytes = context.bytes(*index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  internal::JsonLimits limits;
  limits.max_bytes = context.limits().max_header_bytes;
  limits.max_depth = context.limits().max_nesting_depth;
  limits.max_string_bytes = context.limits().max_string_bytes;
  auto root_value = internal::parse_json(internal::as_chars(*bytes), limits,
                                         Stage::kInspection, manifest_path);
  if (!root_value) {
    Error e = root_value.error();
    e.artifact = context.manifest().id.hex;
    return std::unexpected(std::move(e));
  }
  const auto invalid = [&](const std::string& detail) {
    return context.error(ErrorCode::kMalformed, "package manifest " + detail,
                         *index);
  };
  const internal::JsonValue* version = root_value->find("fileFormatVersion");
  if (version == nullptr || !version->is_string()) {
    return invalid("has no fileFormatVersion");
  }
  // ModelPackage.cpp rejects versions newer than 1.0.0.
  const auto parsed = parse_version(version->string);
  if (!parsed) {
    return invalid("has an invalid fileFormatVersion");
  }
  if (*parsed > std::array<std::uint64_t, 3>{1, 0, 0}) {
    return context.error(ErrorCode::kUnsupported,
                         "package format version " + version->string, *index);
  }
  const internal::JsonValue* root_id = root_value->find("rootModelIdentifier");
  const internal::JsonValue* entries = root_value->find("itemInfoEntries");
  if (root_id == nullptr || !root_id->is_string() || entries == nullptr ||
      !entries->is_object()) {
    return invalid("has no root model");
  }
  const internal::JsonValue* item = entries->find(root_id->string);
  const internal::JsonValue* path =
      item != nullptr ? item->find("path") : nullptr;
  if (path == nullptr || !path->is_string()) {
    return invalid("root model entry has no path");
  }
  if (!internal::is_safe_relative_path(path->string)) {
    return invalid("root model path is not a safe relative path");
  }
  return root + "/Data/" + path->string;
}

}  // namespace

Result<ReaderOutput> inspect_coreml(InspectionContext& context) {
  const auto& files = context.manifest().files;
  std::set<std::pair<ProgramLocation::Kind, std::string>> programs;
  for (const ManifestFile& file : files) {
    if (const auto location = coreml::program_location(file.path)) {
      programs.emplace(location->kind, location->root);
    }
  }
  if (programs.size() != 1) {
    return artifact_error(context, ErrorCode::kInconsistent,
                          programs.empty()
                              ? "artifact has no Core ML model"
                              : "artifact has several Core ML models");
  }
  const auto [kind, root] = *programs.begin();

  FrameworkProgram framework{.framework = FrameworkProgram::Framework::kCoreMl,
                             .form = FrameworkProgram::Form::kSpecification,
                             .specification_version = 0,
                             .model_type = {},
                             .files = {},
                             .inputs = std::nullopt,
                             .outputs = std::nullopt,
                             .states = std::nullopt};
  for (std::size_t i = 0; i < files.size(); ++i) {
    const auto location = coreml::program_location(files[i].path);
    if (location && location->root == root) {
      framework.files.push_back(static_cast<std::uint32_t>(i));
    }
  }
  ReaderOutput output{.format = ContainerFormat::kCoreMl,
                      .metadata = {},
                      .tensors = std::nullopt,
                      .graph = std::nullopt,
                      .framework = std::nullopt};

  if (kind == ProgramLocation::Kind::kCompiled) {
    framework.form = FrameworkProgram::Form::kCompiled;
  } else {
    std::string spec_path = root;
    if (kind == ProgramLocation::Kind::kPackage) {
      framework.form = FrameworkProgram::Form::kPackage;
      auto path = package_specification(context, root);
      if (!path) {
        return std::unexpected(path.error());
      }
      spec_path = std::move(*path);
    }
    const auto spec_index = context.find(spec_path);
    if (!spec_index) {
      return artifact_error(
          context, ErrorCode::kInconsistent,
          "model specification " + spec_path + " is not in the artifact");
    }
    auto bytes = context.bytes(*spec_index);
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    auto spec = coreml::parse_specification(context, *spec_index, *bytes,
                                            output.metadata);
    if (!spec) {
      return std::unexpected(spec.error());
    }
    framework.specification_version = spec->specification_version;
    framework.model_type = spec->model_type;
    framework.inputs = std::move(spec->inputs);
    framework.outputs = std::move(spec->outputs);
    framework.states = std::move(spec->states);
    if (spec->ml_program) {
      auto graph = coreml::parse_mil_program(
          context, *spec_index, *spec->ml_program,
          std::string(directory_of(spec_path)), spec->default_function);
      if (!graph) {
        return std::unexpected(graph.error());
      }
      output.graph = std::move(*graph);
    }
  }
  if (auto ok = append_repository_assets(context, output.metadata); !ok) {
    return std::unexpected(ok.error());
  }
  output.framework = std::move(framework);
  return output;
}

}  // namespace metallm::models::formats
