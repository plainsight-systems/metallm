#ifndef METALLM_SRC_MODELS_FORMATS_FORMAT_PATHS_HPP_
#define METALLM_SRC_MODELS_FORMATS_FORMAT_PATHS_HPP_

#include <optional>
#include <string>
#include <string_view>

#include "metallm/models/artifact.hpp"

namespace metallm::models::formats {

// The container format a package path belongs to, or nullopt for sidecar
// assets. Paths inside a Core ML package directory (`x.mlpackage/...`,
// `x.mlmodelc/...`) belong to Core ML whatever their own suffix, and the
// package directory path itself is Core ML. Matching is case-insensitive.
std::optional<ContainerFormat> format_of_path(std::string_view path);

std::string ascii_lower(std::string_view text);

}  // namespace metallm::models::formats

#endif  // METALLM_SRC_MODELS_FORMATS_FORMAT_PATHS_HPP_
