#include <string>
#include <utility>
#include <variant>

#include "core/errors.hpp"
#include "models/adapters/adapters_internal.hpp"

namespace metallm::models {

namespace {

// The architecture an artifact declares, for error messages.
std::string declared_architecture(const ArtifactDescription& artifact) {
  for (const auto& entry : artifact.metadata) {
    const bool gguf = entry.key == "general.architecture";
    const bool hf = entry.origin == MetadataEntry::Origin::kJsonAsset &&
                    entry.key.ends_with("config.json:architectures");
    if (!gguf && !hf) {
      continue;
    }
    if (const auto* s = std::get_if<std::string>(&entry.value.value)) {
      return *s;
    }
    if (const auto* a = std::get_if<MetadataValue::Array>(&entry.value.value);
        a != nullptr && !a->empty()) {
      if (const auto* s = std::get_if<std::string>(&a->front().value)) {
        return *s;
      }
    }
  }
  return "an undeclared architecture";
}

}  // namespace

AdapterRegistry AdapterRegistry::default_adapters() {
  AdapterRegistry registry;
  registry.add(make_qwen3_adapter());
  registry.add(make_qwen4_moe_adapter());
  registry.add(make_gemma4_adapter());
  return registry;
}

void AdapterRegistry::add(std::shared_ptr<const ModelAdapter> adapter) {
  adapters_.push_back(std::move(adapter));
}

Result<ResolvedModel> AdapterRegistry::resolve(
    const ArtifactDescription& artifact) const {
  return resolve(artifact, ModelSelection{});
}

Result<ResolvedModel> AdapterRegistry::resolve(
    const ArtifactDescription& artifact,
    const ModelSelection& selection) const {
  const ModelAdapter* chosen = nullptr;
  for (const auto& adapter : adapters_) {
    if (!adapter->claims(artifact)) {
      continue;
    }
    if (chosen != nullptr) {
      return std::unexpected(
          Error{.stage = Stage::kAdaptation,
                .code = ErrorCode::kInconsistent,
                .retryability = Retryability::kPermanent,
                .artifact = artifact.manifest.id.hex,
                .file = {},
                .detail = "adapters " + std::string(chosen->family()) +
                          " and " + std::string(adapter->family()) +
                          " both claim the artifact"});
    }
    chosen = adapter.get();
  }
  if (chosen == nullptr) {
    return std::unexpected(Error{
        .stage = Stage::kAdaptation,
        .code = ErrorCode::kUnsupported,
        .retryability = Retryability::kPermanent,
        .artifact = artifact.manifest.id.hex,
        .file = {},
        .detail = "no adapter supports " + declared_architecture(artifact)});
  }
  return chosen->resolve(artifact, selection);
}

}  // namespace metallm::models
