#ifndef METALLM_SRC_MODELS_FORMATS_READER_HPP_
#define METALLM_SRC_MODELS_FORMATS_READER_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/acquisition.hpp"
#include "metallm/models/artifact.hpp"
#include "metallm/models/store.hpp"

// Internal contract between acquisition, inspection and the format readers.
// Each reader lives in formats/<format>/ and provides one discovery function
// and one inspection function with the signatures below.
namespace metallm::models::formats {

// ---------------------------------------------------------------------------
// Discovery: identify the complete file set of a selected package from a
// listing plus bounded reads of package metadata.

struct ListedFile {
  std::string path;  // Package-relative.
  std::optional<std::uint64_t> length;
};

// True when `path` is a PyTorch checkpoint candidate within `listing`: it has
// a PyTorch suffix and, for ".bin", no ONNX graph lies in the same directory.
// ONNX writes external data beside its graph, often with a ".bin" suffix, so
// such files belong to the graph's package.
bool is_pytorch_candidate(std::string_view path,
                          std::span<const ListedFile> listing);

// Bounded reads of listed files during discovery. For remote sources this
// fetches byte ranges into staging; for local sources it reads the file.
class PackageReader {
 public:
  virtual ~PackageReader() = default;
  // Reads up to `length` bytes at `offset`; returns fewer only at end of
  // file. kLimitExceeded when `length` exceeds the discovery limit.
  virtual Result<std::vector<std::byte>> read(std::string_view path,
                                              std::uint64_t offset,
                                              std::uint64_t length) = 0;
};

struct RequiredFile {
  std::string path;
  FileRole role;
};

struct DiscoveryResult {
  ContainerFormat format;
  std::string selection;  // Canonical label, e.g. "Q4_K_M" or a filename.
  std::vector<RequiredFile> files;
};

struct DiscoveryLimits {
  std::uint64_t max_metadata_bytes;
  std::uint32_t max_files;
};

// Chooses the reader from the listing and selection and returns the closed
// file set. kInvalidArgument when the selection is ambiguous (the detail lists
// the available variants), kNotFound when it matches nothing.
Result<DiscoveryResult> discover(std::span<const ListedFile> listing,
                                 const VariantSelection& selection,
                                 PackageReader& reader,
                                 const DiscoveryLimits& limits);

// Sidecar assets shared by repository-style packages (config, tokenizer,
// generation and template files) that are present in the listing.
std::vector<RequiredFile> repository_sidecars(
    std::span<const ListedFile> listing, std::string_view directory);

// Discovers model-profile-specific auxiliary assets (such as custom tokenizer
// scripts, compat tokenizer directories, or processor configs) using bounded
// reads of package metadata files in `listing`.
Result<std::vector<RequiredFile>> discover_model_profile_assets(
    std::span<const ListedFile> listing, std::string_view directory,
    PackageReader& reader, const DiscoveryLimits& limits);

// ---------------------------------------------------------------------------
// Inspection.

// Access to a published artifact's files during inspection. Each file is
// mapped at most once; mappings are retained by the resulting ModelArtifact.
class InspectionContext {
 public:
  InspectionContext(const ArtifactHandle& artifact, const ParseLimits& limits);

  const ArtifactHandle& artifact() const { return artifact_; }
  const ArtifactManifest& manifest() const { return artifact_.manifest(); }
  const ParseLimits& limits() const { return limits_; }

  std::optional<std::uint32_t> find(std::string_view path) const;
  std::vector<std::uint32_t> files_with_role(FileRole role) const;
  std::vector<std::uint32_t> files_with_suffix(std::string_view suffix) const;

  Result<std::span<const std::byte>> bytes(std::uint32_t file_index);

  std::vector<std::optional<FileMapping>> take_mappings() {
    return std::move(mappings_);
  }

  // An inspection error tagged with this artifact and the given file.
  std::unexpected<Error> error(ErrorCode code, std::string detail,
                               std::uint32_t file_index) const;

 private:
  ArtifactHandle artifact_;
  ParseLimits limits_;
  std::vector<std::optional<FileMapping>> mappings_;
};

struct ReaderOutput {
  ContainerFormat format;
  std::vector<MetadataEntry> metadata;
  std::optional<TensorSet> tensors;
  std::optional<GraphProgram> graph;
  std::optional<FrameworkProgram> framework;
};

// Appends flattened metadata from a JSON asset (config.json and similar).
// Nested object keys join with '.', arrays become MetadataValue arrays.
Result<void> append_json_asset(InspectionContext& context,
                               std::uint32_t file_index,
                               std::vector<MetadataEntry>& metadata);

// Appends metadata from every config, generation and tokenizer JSON asset in
// the manifest.
Result<void> append_repository_assets(InspectionContext& context,
                                      std::vector<MetadataEntry>& metadata);

// ---------------------------------------------------------------------------
// Per-format entry points.

Result<DiscoveryResult> discover_gguf(std::span<const ListedFile> listing,
                                      const VariantSelection& selection,
                                      PackageReader& reader,
                                      const DiscoveryLimits& limits);
Result<ReaderOutput> inspect_gguf(InspectionContext& context);

Result<DiscoveryResult> discover_safetensors(
    std::span<const ListedFile> listing, const VariantSelection& selection,
    PackageReader& reader, const DiscoveryLimits& limits);
Result<ReaderOutput> inspect_safetensors(InspectionContext& context);

Result<DiscoveryResult> discover_pytorch(std::span<const ListedFile> listing,
                                         const VariantSelection& selection,
                                         PackageReader& reader,
                                         const DiscoveryLimits& limits);
Result<ReaderOutput> inspect_pytorch(InspectionContext& context);

Result<DiscoveryResult> discover_onnx(std::span<const ListedFile> listing,
                                      const VariantSelection& selection,
                                      PackageReader& reader,
                                      const DiscoveryLimits& limits);
Result<ReaderOutput> inspect_onnx(InspectionContext& context);

Result<DiscoveryResult> discover_coreml(std::span<const ListedFile> listing,
                                        const VariantSelection& selection,
                                        PackageReader& reader,
                                        const DiscoveryLimits& limits);
Result<ReaderOutput> inspect_coreml(InspectionContext& context);

}  // namespace metallm::models::formats

#endif  // METALLM_SRC_MODELS_FORMATS_READER_HPP_
