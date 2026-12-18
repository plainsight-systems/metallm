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
#include "metallm/runtime/planner.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::models {

// The application-facing view of one published artifact. Each question has
// its own result so a complete download with a parse error, a valid file of
// an unsupported family, tokenizer readiness and an ineligible model stay
// distinguishable. Plain data: it holds no lease and never compiles derived
// assets.
struct CatalogEntry {
  ArtifactManifest manifest;
  Result<ArtifactDescription> inspection;
  std::optional<Result<ResolvedModel>> resolution;  // Absent if not inspected.
  // Absent if not resolved; lease-free status of the primary compiled
  // tokenizer binary.
  std::optional<tokenizer::TokenizerReadiness> tokenizer;
};

// Result of post-acquisition indexing, resolution and ahead-of-time tokenizer
// compilation for one already-published artifact. Publication is independent:
// compilation failure or cancellation removes temporary output, preserves the
// published artifact and is reported in `tokenizer`.
struct PostAcquisitionOutcome {
  ArtifactId artifact_id;
  Result<ArtifactDescription> inspection;
  std::optional<Result<ResolvedModel>> resolution;
  std::optional<Result<tokenizer::CompiledTokenizerAsset>> tokenizer;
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
  // ModelSelection use the default text-generation selection.
  Result<std::vector<CatalogEntry>> entries(const std::stop_token& stop) const;
  Result<std::vector<CatalogEntry>> entries(
      const std::stop_token& stop, const ModelSelection& selection) const;
  Result<CatalogEntry> entry(const ArtifactId& id) const;
  Result<CatalogEntry> entry(const ArtifactId& id,
                             const ModelSelection& selection) const;

  // Eligibility for one artifact under the given settings and current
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
// local import): records the model index entry, resolves the model, and
// compiles its primary tokenizer asset while holding `handle`'s lease.
// Publication is already complete before this call; tokenizer compilation
// failure or cancellation cleans up temporary output and preserves the
// published artifact.
Result<PostAcquisitionOutcome> prepare_acquired_artifact(
    const ModelStore& store, const ModelCatalog& catalog,
    const ArtifactHandle& handle, const std::stop_token& stop = {},
    const ModelSelection& selection = {});

}  // namespace metallm::models

#endif  // METALLM_MODELS_CATALOG_HPP_
