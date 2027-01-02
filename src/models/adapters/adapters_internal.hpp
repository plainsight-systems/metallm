#ifndef METALLM_SRC_MODELS_ADAPTERS_ADAPTERS_INTERNAL_HPP_
#define METALLM_SRC_MODELS_ADAPTERS_ADAPTERS_INTERNAL_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/models/adapter.hpp"

namespace metallm::models {

// Shared read-only view over an ArtifactDescription's flattened metadata.
class AdapterMetadata {
 public:
  explicit AdapterMetadata(const ArtifactDescription& artifact);

  const MetadataEntry* entry(std::string_view key) const;

  // First JSON-asset entry for `key` in a file whose basename matches
  // `file_name` (excluding files inside subdirectories when `root_only` is
  // true, so e.g. root "tokenizer_config.json" is distinct from
  // "tokenizer-compat/tokenizer_config.json").
  const MetadataEntry* json(std::string_view file_name, std::string_view key,
                            bool root_only = false) const;

  // Exact manifest path match, e.g. ("tokenizer-compat/tokenizer_config.json",
  // "tokenizer_class").
  const MetadataEntry* json_path(std::string_view manifest_path,
                                 std::string_view key) const;

  static bool is_null(const MetadataEntry* e);
  static std::optional<std::uint64_t> as_uint(const MetadataEntry* e);
  static std::optional<std::int64_t> as_int(const MetadataEntry* e);
  static std::optional<double> as_double(const MetadataEntry* e);
  static std::optional<std::string> as_string(const MetadataEntry* e);
  static std::optional<bool> as_bool(const MetadataEntry* e);
  static std::optional<std::vector<std::string>> as_string_array(
      const MetadataEntry* e);
  static std::optional<std::vector<std::uint64_t>> as_uint_array(
      const MetadataEntry* e);
  // Deduplicated token IDs preserving source order.
  static std::vector<std::uint32_t> as_token_ids(const MetadataEntry* e);

 private:
  const ArtifactDescription& artifact_;
};

std::unexpected<Error> adaptation_error(const ArtifactDescription& artifact,
                                        ErrorCode code, std::string detail);

std::string shape_text(std::span<const std::uint64_t> shape);

std::optional<ActivationKind> parse_activation(std::string_view name);

std::optional<RopeSpec::ScalingKind> parse_rope_scaling(std::string_view name);

// Collects sorted, unique manifest file indices referenced by `tensor_indices`.
std::vector<std::uint32_t> collect_tensor_files(
    const TensorSet& tensors, std::span<const std::uint32_t> tensor_indices);

// Validates that an artifact declares one of `expected` architectures in
// config.json:architectures. Returns the matched architecture name if found.
std::optional<std::string> match_hf_architecture(
    const AdapterMetadata& m, std::span<const std::string_view> expected);

// Parses a non-negative decimal layer index immediately following `prefix` and
// terminated by '.'. On success sets `index` and `rest` (the suffix after '.').
bool parse_indexed_suffix(std::string_view name, std::string_view prefix,
                          std::uint64_t& index, std::string_view& rest);

// Resolves EOS tokens following ordered candidate metadata entries, recording
// provenance for the winning entry.
std::vector<std::uint32_t> resolve_eos_tokens(
    std::span<const std::pair<const MetadataEntry*, std::string_view>> sources,
    std::vector<ConfigProvenance>& provenance);

// Resolves generation defaults (`do_sample`, `temperature`, `top_k`, `top_p`)
// from checkpoint metadata (such as `generation_config.json`), recording
// provenance for each declared field and rejecting malformed values.
Result<GenerationDefaultsSpec> resolve_generation_defaults(
    const ArtifactDescription& artifact, const AdapterMetadata& m,
    std::vector<ConfigProvenance>& provenance);

std::shared_ptr<const ModelAdapter> make_qwen3_adapter();
std::shared_ptr<const ModelAdapter> make_qwen4_moe_adapter();
std::shared_ptr<const ModelAdapter> make_gemma4_adapter();

}  // namespace metallm::models

#endif  // METALLM_SRC_MODELS_ADAPTERS_ADAPTERS_INTERNAL_HPP_
