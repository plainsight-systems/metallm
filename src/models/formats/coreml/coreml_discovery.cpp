// Core ML discovery: a package directory (.mlpackage or .mlmodelc) with every
// listed file under it, or a standalone .mlmodel, plus repository sidecars.
// Packages are self-contained, so the listing alone closes the file set.

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "models/formats/coreml/coreml_internal.hpp"

namespace metallm::models::formats {

namespace {

constexpr Stage kStage = Stage::kDiscovery;

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

}  // namespace

Result<DiscoveryResult> discover_coreml(std::span<const ListedFile> listing,
                                        const VariantSelection& selection,
                                        PackageReader& /*reader*/,
                                        const DiscoveryLimits& limits) {
  using coreml::ProgramLocation;
  std::map<std::string, ProgramLocation::Kind> programs;
  for (const ListedFile& file : listing) {
    if (const auto location = coreml::program_location(file.path)) {
      programs.emplace(location->root, location->kind);
    }
  }
  std::string root;
  if (selection.filename) {
    const auto location = coreml::program_location(*selection.filename);
    if (!location || !programs.contains(location->root)) {
      return internal::fail(kStage, ErrorCode::kNotFound,
                            "selected Core ML model is not in the package",
                            *selection.filename);
    }
    root = location->root;
  } else if (programs.empty()) {
    return internal::fail(kStage, ErrorCode::kNotFound,
                          "package has no Core ML model");
  } else if (programs.size() > 1) {
    std::string names;
    for (const auto& [name, kind] : programs) {
      names += (names.empty() ? "" : ", ") + name;
    }
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "several Core ML models; select one of: " + names);
  } else {
    root = programs.begin()->first;
  }
  const ProgramLocation::Kind kind = programs.at(root);

  DiscoveryResult result{
      .format = ContainerFormat::kCoreMl, .selection = root, .files = {}};
  bool has_manifest = false;
  for (const ListedFile& file : listing) {
    const auto location = coreml::program_location(file.path);
    if (!location || location->root != root) {
      continue;
    }
    if (file.path == root + "/Manifest.json") {
      has_manifest = true;
    }
    result.files.push_back(
        RequiredFile{.path = file.path, .role = FileRole::kFrameworkPackage});
  }
  if (kind == ProgramLocation::Kind::kPackage && !has_manifest) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "Core ML package has no Manifest.json", root);
  }
  for (RequiredFile& sidecar :
       repository_sidecars(listing, directory_of(root))) {
    result.files.push_back(std::move(sidecar));
  }
  if (result.files.size() > limits.max_files) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "package needs more files than the limit", root);
  }
  return result;
}

}  // namespace metallm::models::formats
