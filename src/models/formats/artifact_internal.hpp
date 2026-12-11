#ifndef METALLM_SRC_MODELS_FORMATS_ARTIFACT_INTERNAL_HPP_
#define METALLM_SRC_MODELS_FORMATS_ARTIFACT_INTERNAL_HPP_

#include <optional>
#include <vector>

#include "metallm/models/artifact.hpp"

namespace metallm::models {

struct ModelArtifact::State {
  ArtifactHandle lease;
  ParseLimits limits;
  ArtifactDescription description;
  // Indexed by manifest file; holds every mapping a storage refers to.
  std::vector<std::optional<FileMapping>> mappings;
};

}  // namespace metallm::models

#endif  // METALLM_SRC_MODELS_FORMATS_ARTIFACT_INTERNAL_HPP_
