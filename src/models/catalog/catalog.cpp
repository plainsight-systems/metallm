#include "metallm/models/catalog.hpp"

#include <mutex>
#include <string>
#include <utility>

#include "core/errors.hpp"

namespace metallm::models {

// --- TrackedOperation ------------------------------------------------------

struct TrackedOperation::State {
  std::uint64_t id;
  std::string description;
  mutable std::mutex mutex;
  std::optional<ProgressEvent> latest;       // Guarded by mutex.
  std::optional<Result<ArtifactId>> result;  // Guarded by mutex.
};

TrackedOperation::TrackedOperation(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

TrackedOperation::~TrackedOperation() = default;

void TrackedOperation::on_progress(const ProgressEvent& event) {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->result) {
    state_->latest = event;
  }
}

void TrackedOperation::finish(const Result<ArtifactHandle>& result) {
  const std::scoped_lock lock(state_->mutex);
  if (state_->result) {
    return;
  }
  // The snapshot keeps only the ID; holding the handle would hold a lease.
  if (result) {
    state_->result = Result<ArtifactId>(result->manifest().id);
  } else {
    state_->result = Result<ArtifactId>(std::unexpected(result.error()));
  }
}

TrackedOperation::Snapshot TrackedOperation::snapshot() const {
  const std::scoped_lock lock(state_->mutex);
  return Snapshot{.id = state_->id,
                  .description = state_->description,
                  .latest = state_->latest,
                  .result = state_->result};
}

// --- ModelCatalog ----------------------------------------------------------

struct ModelCatalog::State {
  State(ModelStore s, AdapterRegistry a, ParseLimits limits)
      : store(std::move(s)), adapters(std::move(a)), parse_limits(limits) {}

  ModelStore store;
  AdapterRegistry adapters;
  ParseLimits parse_limits;
  mutable std::mutex mutex;
  std::uint64_t next_operation = 1;                           // Guarded.
  std::vector<std::shared_ptr<TrackedOperation>> operations;  // Guarded.

  // The entry from the model index. Resolution runs on the recorded
  // description in memory; it reads no files and takes no lease.
  Result<CatalogEntry> describe_entry(const ArtifactId& id,
                                      const ModelSelection& selection) const {
    auto indexed = describe(store, id, parse_limits);
    if (!indexed) {
      return std::unexpected(indexed.error());
    }
    CatalogEntry entry{.manifest = std::move(indexed->manifest),
                       .inspection = std::move(indexed->inspection),
                       .resolution = std::nullopt,
                       .tokenizer = std::nullopt};
    if (entry.inspection) {
      entry.resolution = adapters.resolve(*entry.inspection, selection);
      if (entry.resolution && *entry.resolution) {
        entry.tokenizer =
            tokenizer::inspect_compiled_tokenizer(store, **entry.resolution);
      }
    }
    return entry;
  }
};

ModelCatalog::ModelCatalog(ModelStore store, AdapterRegistry adapters,
                           ParseLimits parse_limits)
    : state_(std::make_shared<State>(std::move(store), std::move(adapters),
                                     parse_limits)) {}

Result<std::vector<CatalogEntry>> ModelCatalog::entries(
    const std::stop_token& stop) const {
  return entries(stop, ModelSelection{});
}

Result<std::vector<CatalogEntry>> ModelCatalog::entries(
    const std::stop_token& stop, const ModelSelection& selection) const {
  auto ids = state_->store.list();
  if (!ids) {
    return std::unexpected(ids.error());
  }
  std::vector<CatalogEntry> result;
  result.reserve(ids->size());
  for (const ArtifactId& id : *ids) {
    if (stop.stop_requested()) {
      return internal::fail(Stage::kInspection, ErrorCode::kCancelled,
                            "catalog listing was cancelled");
    }
    auto entry = state_->describe_entry(id, selection);
    if (!entry) {
      if (entry.error().code == ErrorCode::kNotFound) {
        continue;  // Removed since it was listed.
      }
      return std::unexpected(entry.error());
    }
    result.push_back(std::move(*entry));
  }
  return result;
}

Result<CatalogEntry> ModelCatalog::entry(const ArtifactId& id) const {
  return entry(id, ModelSelection{});
}

Result<CatalogEntry> ModelCatalog::entry(
    const ArtifactId& id, const ModelSelection& selection) const {
  return state_->describe_entry(id, selection);
}

Result<runtime::Assessment> ModelCatalog::assess(
    const ArtifactId& id, const runtime::DeviceCapabilities& device,
    const runtime::ExecutionRegistry& registry,
    const runtime::WorkloadSettings& settings,
    const runtime::ReservationLedger& ledger) const {
  return assess(id, ModelSelection{}, device, registry, settings, ledger);
}

Result<runtime::Assessment> ModelCatalog::assess(
    const ArtifactId& id, const ModelSelection& selection,
    const runtime::DeviceCapabilities& device,
    const runtime::ExecutionRegistry& registry,
    const runtime::WorkloadSettings& settings,
    const runtime::ReservationLedger& ledger) const {
  auto described = entry(id, selection);
  if (!described) {
    return std::unexpected(described.error());
  }
  if (!described->inspection) {
    return std::unexpected(described->inspection.error());
  }
  // An inspected entry always carries a resolution result.
  const auto& resolution = described->resolution;
  if (!resolution.has_value()) {
    return internal::fail(Stage::kAdaptation, ErrorCode::kInconsistent,
                          "inspected artifact has no resolution result");
  }
  if (!resolution->has_value()) {
    return std::unexpected(resolution->error());
  }
  std::optional<tokenizer::TokenizerResourceRequirements> tok_resources;
  if (described->tokenizer && described->tokenizer->asset) {
    tok_resources = described->tokenizer->asset->resources;
  }
  return runtime::assess(resolution->value(), device, registry, settings,
                         ledger, tok_resources);
}

Result<PostAcquisitionOutcome> prepare_acquired_artifact(
    const ModelStore& store, const ModelCatalog& catalog,
    const ArtifactHandle& handle, const std::stop_token& stop,
    const ModelSelection& selection) {
  const ArtifactId id = handle.manifest().id;
  auto described = catalog.entry(id, selection);
  if (!described) {
    return std::unexpected(described.error());
  }
  PostAcquisitionOutcome outcome{.artifact_id = id,
                                 .inspection = std::move(described->inspection),
                                 .resolution = std::move(described->resolution),
                                 .tokenizer = std::nullopt};
  if (outcome.resolution && outcome.resolution->has_value()) {
    outcome.tokenizer = tokenizer::compile_tokenizer(
        store, handle, outcome.resolution->value(),
        tokenizer::CompileTokenizerOptions{}, stop);
  }
  return outcome;
}

std::shared_ptr<TrackedOperation> ModelCatalog::begin_operation(
    std::string description) {
  const std::scoped_lock lock(state_->mutex);
  auto state = std::make_unique<TrackedOperation::State>();
  state->id = state_->next_operation++;
  state->description = std::move(description);
  auto operation = std::make_shared<TrackedOperation>(std::move(state));
  state_->operations.push_back(operation);
  return operation;
}

std::vector<TrackedOperation::Snapshot> ModelCatalog::operations() const {
  const std::scoped_lock lock(state_->mutex);
  std::vector<TrackedOperation::Snapshot> snapshots;
  snapshots.reserve(state_->operations.size());
  for (const auto& operation : state_->operations) {
    snapshots.push_back(operation->snapshot());
  }
  return snapshots;
}

}  // namespace metallm::models
