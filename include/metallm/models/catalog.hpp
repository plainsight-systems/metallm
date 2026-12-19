#ifndef METALLM_MODELS_CATALOG_HPP_
#define METALLM_MODELS_CATALOG_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/acquisition.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::models {

// The application-facing view of one published artifact. Each question has
// its own result so a complete download with a parse error, a valid file of
// an unsupported family, tokenizer readiness, execution configuration
// readiness and live eligibility stay distinguishable. Plain data: it holds no
// lease and never compiles derived assets.
struct CatalogEntry {
  ArtifactManifest manifest;
  Result<ArtifactDescription> inspection;
  std::optional<Result<ResolvedModel>> resolution;  // Absent if not inspected.
  // Absent if not resolved; lease-free status of the primary compiled
  // tokenizer binary.
  std::optional<tokenizer::TokenizerReadiness> tokenizer;
  // Absent if not resolved or no device capabilities were supplied; lease-free
  // status of the active persisted execution configuration.
  std::optional<runtime::ConfigurationReadiness> configuration;
};

// Optional execution configuration parameters passed to
// `prepare_acquired_artifact()`. Acquisition and publication succeed even when
// no runnable backend or workload settings are supplied.
struct PostAcquisitionConfigOptions {
  runtime::DeviceCapabilities device;
  const runtime::ExecutionRegistry* registry = nullptr;
  runtime::WorkloadSettings settings;
};

// Result of post-acquisition indexing, resolution, ahead-of-time tokenizer
// compilation and optional execution configuration for one already-published
// artifact. Publication is independent: compilation or configuration failure
// or cancellation removes temporary output, preserves the published artifact
// and is reported in `tokenizer` or `configuration`.
struct PostAcquisitionOutcome {
  ArtifactId artifact_id;
  Result<ArtifactDescription> inspection;
  std::optional<Result<ResolvedModel>> resolution;
  std::optional<Result<tokenizer::CompiledTokenizerAsset>> tokenizer;
  std::optional<Result<runtime::ConfigurationOutcome>> configuration;
};

// Progress and terminal result of one acquisition, observable from any
// thread. Exactly one terminal result is recorded.
class TrackedOperation : public ProgressSink {
 public:
  struct Snapshot {
    std::uint64_t id;
    std::string description;
    std::optional<ProgressEvent> latest;
    std::optional<Result<ArtifactId>> result;  // Set once terminal.
  };

  void on_progress(const ProgressEvent& event) override;
  // Records the terminal result; later calls are ignored.
  void finish(const Result<ArtifactHandle>& result);
  Snapshot snapshot() const;

  struct State;
  explicit TrackedOperation(std::unique_ptr<State> state);
  ~TrackedOperation() override;

 private:
  std::unique_ptr<State> state_;
};

class ModelCatalog {
 public:
  ModelCatalog(ModelStore store, AdapterRegistry adapters,
               ParseLimits parse_limits);

  // Every published artifact, from the model index (see describe()): an
  // artifact is inspected once per inspector version and parse limits, and
  // its recorded outcome is read afterwards. Entries hold no lease; deleting
  // an artifact never waits for a catalog entry. Overloads without
  // ModelSelection use the default text-generation selection. Overloads with
  // DeviceCapabilities also report lease-free execution configuration
  // readiness.
  Result<std::vector<CatalogEntry>> entries(const std::stop_token& stop) const;
  Result<std::vector<CatalogEntry>> entries(
      const std::stop_token& stop, const ModelSelection& selection) const;
  Result<std::vector<CatalogEntry>> entries(
      const std::stop_token& stop, const ModelSelection& selection,
      const runtime::DeviceCapabilities& device) const;
  Result<CatalogEntry> entry(const ArtifactId& id) const;
  Result<CatalogEntry> entry(const ArtifactId& id,
                             const ModelSelection& selection) const;
  Result<CatalogEntry> entry(const ArtifactId& id,
                             const ModelSelection& selection,
                             const runtime::DeviceCapabilities& device) const;

  // Read-only prefill placement and memory preview for one published artifact.
  // Never mutates the store or active configuration.
  Result<runtime::PrefillPlacementPreview> preview_configuration(
      const ArtifactId& id, const ModelSelection& selection,
      const runtime::DeviceCapabilities& device,
      const runtime::ExecutionRegistry& registry,
      const runtime::WorkloadSettings& settings) const;

  // Compiles and atomically publishes the immutable ExecutionPlan and derived
  // assets for one published artifact. Retains any prior active configuration
  // on failure, invalid override, or cancellation.
  Result<runtime::ConfigurationOutcome> configure(
      const ArtifactId& id, const ModelSelection& selection,
      const runtime::DeviceCapabilities& device,
      const runtime::ExecutionRegistry& registry,
      const runtime::WorkloadSettings& settings,
      const std::stop_token& stop) const;

  // Loads the active persisted ExecutionPlan for one artifact, validating
  // installed backend compatibility against `registry` and optionally
  // rebuilding missing or incompatible local dependencies when
  // `allow_local_rebuild` is true.
  Result<runtime::ExecutionPlan> load_configuration(
      const ArtifactId& id, const ModelSelection& selection,
      const runtime::DeviceCapabilities& device,
      const runtime::ExecutionRegistry& registry,
      bool allow_local_rebuild = false, const std::stop_token& stop = {}) const;

  // Live eligibility assessment against the active persisted ExecutionPlan for
  // one artifact. Validates installed backend compatibility against `registry`
  // and checks current ledger capacities without recompiling healthy plans;
  // reports `Assessment::Status::kIncomplete` with no `LoadPlan` when
  // `registry` has no registered implementations. Rebuilds missing/incompatible
  // dependencies only when `allow_local_rebuild` is true.
  Result<runtime::Assessment> assess_configured(
      const ArtifactId& id, const ModelSelection& selection,
      const runtime::DeviceCapabilities& device,
      const runtime::ExecutionRegistry& registry,
      const runtime::ReservationLedger& ledger,
      bool allow_local_rebuild = false, const std::stop_token& stop = {}) const;

  // Ad-hoc eligibility for one artifact under the given settings and current
  // reservations. kNotFound when the artifact is absent; an inspection or
  // resolution failure is returned as that error.
  Result<runtime::Assessment> assess(
      const ArtifactId& id, const runtime::DeviceCapabilities& device,
      const runtime::ExecutionRegistry& registry,
      const runtime::WorkloadSettings& settings,
      const runtime::ReservationLedger& ledger) const;
  Result<runtime::Assessment> assess(
      const ArtifactId& id, const ModelSelection& selection,
      const runtime::DeviceCapabilities& device,
      const runtime::ExecutionRegistry& registry,
      const runtime::WorkloadSettings& settings,
      const runtime::ReservationLedger& ledger) const;

  // Registers a new operation for progress reporting.
  std::shared_ptr<TrackedOperation> begin_operation(std::string description);
  std::vector<TrackedOperation::Snapshot> operations() const;

 private:
  struct State;
  std::shared_ptr<State> state_;
};

// Shared library orchestration invoked after artifact publication (download or
// local import): records the model index entry, resolves the model, compiles
// its primary tokenizer asset, and optionally configures the active execution
// plan while holding `handle`'s lease. Publication is already complete before
// this call; compilation or configuration failure or cancellation cleans up
// temporary output and preserves the published artifact.
Result<PostAcquisitionOutcome> prepare_acquired_artifact(
    const ModelStore& store, const ModelCatalog& catalog,
    const ArtifactHandle& handle, const std::stop_token& stop = {},
    const ModelSelection& selection = {},
    std::optional<PostAcquisitionConfigOptions> config_options = std::nullopt);

}  // namespace metallm::models

#endif  // METALLM_MODELS_CATALOG_HPP_
