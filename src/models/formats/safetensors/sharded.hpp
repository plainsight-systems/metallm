#ifndef METALLM_SRC_MODELS_FORMATS_SAFETENSORS_SHARDED_HPP_
#define METALLM_SRC_MODELS_FORMATS_SAFETENSORS_SHARDED_HPP_

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "metallm/core/error.hpp"
#include "models/formats/reader.hpp"

// Repository packaging shared by safetensors and PyTorch checkpoints: one
// weight file, or shards named by a Hugging Face index file
// (`*.index.json` with a "weight_map" from tensor name to shard file).
namespace metallm::models::formats::sharded {

struct ShardIndex {
  // Tensor name to package-relative shard path, in index order. Tensor names
  // are unique (the JSON parser rejects duplicate keys).
  std::vector<std::pair<std::string, std::string>> weight_map;
  // Distinct shard paths in order of first appearance.
  std::vector<std::string> shards;
  // Scalar members of the index's "metadata" object, such as total_size.
  std::vector<std::pair<std::string, MetadataValue>> metadata;
};

// Parses an index file located at `index_path`. Shard names are resolved
// against the index's directory and must be safe relative paths.
Result<ShardIndex> parse_index(std::string_view text,
                               std::string_view index_path,
                               std::uint64_t max_bytes, Stage stage);

struct PackageNames {
  ContainerFormat format;
  std::string_view single;        // e.g. "model.safetensors"
  std::string_view index;         // e.g. "model.safetensors.index.json"
  std::string_view index_suffix;  // e.g. ".safetensors.index.json"
  // True for listed files that are weight files of this format.
  std::function<bool(std::string_view)> is_weight_file;
};

// Discovery for single-file or index-sharded repository packages.
Result<DiscoveryResult> discover(std::span<const ListedFile> listing,
                                 const VariantSelection& selection,
                                 PackageReader& reader,
                                 const DiscoveryLimits& limits,
                                 const PackageNames& names);

// Checks that the index and the inspected shards agree exactly: every
// indexed tensor is present in the named shard, every shard tensor is
// indexed, and every weight file of the artifact is an indexed shard.
// `tensor_files` pairs each inspected tensor name with its manifest path.
Result<void> reconcile(
    InspectionContext& context, std::uint32_t index_file,
    const ShardIndex& index,
    std::span<const std::pair<std::string, std::string>> tensor_files,
    std::span<const std::uint32_t> weight_files);

// Locates the artifact's index file with `suffix`, if any; more than one is
// inconsistent.
Result<std::optional<std::uint32_t>> find_index(InspectionContext& context,
                                                std::string_view suffix);

// Reads and parses the index at `file_index` and appends its metadata.
Result<ShardIndex> load_index(InspectionContext& context,
                              std::uint32_t file_index,
                              std::vector<MetadataEntry>& metadata,
                              MetadataEntry::Origin origin);

}  // namespace metallm::models::formats::sharded

#endif  // METALLM_SRC_MODELS_FORMATS_SAFETENSORS_SHARDED_HPP_
