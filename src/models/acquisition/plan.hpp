#ifndef METALLM_SRC_MODELS_ACQUISITION_PLAN_HPP_
#define METALLM_SRC_MODELS_ACQUISITION_PLAN_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "models/acquisition/sources.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::acquisition {

struct DependencySnapshot {
  SourceSnapshot snapshot;
  std::vector<std::string> paths;
  FileRole role;
};

// Closes a plan over the files the readers required from the main source and
// the explicitly requested dependency files. Every required file must exist
// in its source snapshot (kNotFound otherwise); artifact paths must be unique
// across sources (kInvalidArgument).
Result<DownloadPlan> build_plan(const SourceSnapshot& main,
                                const formats::DiscoveryResult& discovered,
                                const std::vector<DependencySnapshot>& deps,
                                std::uint32_t max_files);

}  // namespace metallm::models::acquisition

#endif  // METALLM_SRC_MODELS_ACQUISITION_PLAN_HPP_
