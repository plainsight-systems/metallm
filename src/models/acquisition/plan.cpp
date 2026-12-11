#include "models/acquisition/plan.hpp"

#include <set>
#include <string>
#include <utility>

#include "core/errors.hpp"

namespace metallm::models::acquisition {

using internal::fail;

namespace {

constexpr Stage kStage = Stage::kDiscovery;

Result<PlannedFile> plan_file(const SourceSnapshot& snapshot,
                              std::uint32_t source, const std::string& path,
                              FileRole role) {
  const auto it = snapshot.files.find(path);
  if (it == snapshot.files.end()) {
    return fail(kStage, ErrorCode::kNotFound,
                "required file is not in source " + snapshot.identity.locator,
                path);
  }
  const SourceFile& file = it->second;
  return PlannedFile{.source = source,
                     .path = path,
                     .role = role,
                     .origin = file.origin,
                     .expected_length = file.length,
                     .source_digest = file.digest,
                     .validator = file.validator};
}

}  // namespace

Result<DownloadPlan> build_plan(const SourceSnapshot& main,
                                const formats::DiscoveryResult& discovered,
                                const std::vector<DependencySnapshot>& deps,
                                std::uint32_t max_files) {
  DownloadPlan plan;
  plan.selection = discovered.selection;
  plan.sources.push_back(main.identity);
  std::set<std::string> paths;
  const auto add = [&](PlannedFile file) -> Result<void> {
    if (!paths.insert(file.path).second) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "two sources provide the same artifact path", file.path);
    }
    if (plan.files.size() >= max_files) {
      return fail(kStage, ErrorCode::kLimitExceeded,
                  "plan exceeds " + std::to_string(max_files) + " files");
    }
    plan.files.push_back(std::move(file));
    return {};
  };
  if (discovered.files.empty()) {
    return fail(kStage, ErrorCode::kInconsistent,
                "discovery selected no files");
  }
  for (const auto& required : discovered.files) {
    auto file = plan_file(main, 0, required.path, required.role);
    if (!file) {
      return std::unexpected(file.error());
    }
    if (auto ok = add(std::move(*file)); !ok) {
      return std::unexpected(ok.error());
    }
  }
  for (const auto& dependency : deps) {
    if (dependency.paths.empty()) {
      return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                  "dependency names no files");
    }
    const auto source = static_cast<std::uint32_t>(plan.sources.size());
    plan.sources.push_back(dependency.snapshot.identity);
    for (const auto& path : dependency.paths) {
      auto file = plan_file(dependency.snapshot, source, path, dependency.role);
      if (!file) {
        return std::unexpected(file.error());
      }
      if (auto ok = add(std::move(*file)); !ok) {
        return std::unexpected(ok.error());
      }
    }
  }
  return plan;
}

}  // namespace metallm::models::acquisition
