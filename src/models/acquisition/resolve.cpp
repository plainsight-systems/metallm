// AcquisitionService::resolve. Kept apart from acquire() because it is the
// only acquisition code that calls into the format readers' discovery.

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "core/errors.hpp"
#include "models/acquisition/acquisition_internal.hpp"
#include "models/acquisition/plan.hpp"
#include "models/acquisition/sources.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models {

namespace {

// Bound on repository listings; independent of the selected artifact's size.
constexpr std::uint32_t kMaxListedFiles = 1U << 20U;

}  // namespace

Result<DownloadPlan> AcquisitionService::resolve(const ArtifactRequest& request,
                                                 ProgressSink* progress,
                                                 const std::stop_token& stop) {
  const State& state = *state_;
  const auto report = [&](ProgressEvent::Phase phase) {
    if (progress != nullptr) {
      progress->on_progress(ProgressEvent{.phase = phase,
                                          .path = {},
                                          .bytes_done = 0,
                                          .bytes_total = std::nullopt});
    }
  };
  if (!request.dependencies.empty() && state.limits.max_dependency_depth == 0) {
    return internal::fail(Stage::kResolution, ErrorCode::kLimitExceeded,
                          "dependencies exceed max_dependency_depth");
  }
  const acquisition::SourceContext context{.transport = state.transport.get(),
                                           .credentials = state.credentials,
                                           .limits = state.limits,
                                           .max_listed_files = kMaxListedFiles};

  report(ProgressEvent::Phase::kResolving);
  auto main = acquisition::snapshot_source(request.source, context, stop);
  if (!main) {
    return std::unexpected(main.error());
  }
  std::vector<acquisition::DependencySnapshot> dependencies;
  for (const auto& dependency : request.dependencies) {
    auto snapshot =
        acquisition::snapshot_source(dependency.source, context, stop);
    if (!snapshot) {
      return std::unexpected(snapshot.error());
    }
    dependencies.push_back(
        acquisition::DependencySnapshot{.snapshot = std::move(*snapshot),
                                        .paths = dependency.paths,
                                        .role = dependency.role});
  }

  report(ProgressEvent::Phase::kDiscovering);
  VariantSelection selection = request.selection;
  if (const auto* https = std::get_if<HttpsSource>(&request.source);
      https != nullptr && !selection.filename && !selection.quantization) {
    selection.filename = https->path;  // The single file is the selection.
  }
  const auto listing = main->listing();
  const auto reader = acquisition::make_package_reader(*main, context, stop);
  const std::uint32_t max_files = state.store.limits().max_files_per_artifact;
  auto discovered = formats::discover(
      listing, selection, *reader,
      formats::DiscoveryLimits{
          .max_metadata_bytes = state.limits.max_metadata_bytes,
          .max_files = max_files});
  if (!discovered) {
    return std::unexpected(discovered.error());
  }
  return acquisition::build_plan(*main, *discovered, dependencies, max_files);
}

}  // namespace metallm::models
