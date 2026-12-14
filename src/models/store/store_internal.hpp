#ifndef METALLM_SRC_MODELS_STORE_STORE_INTERNAL_HPP_
#define METALLM_SRC_MODELS_STORE_STORE_INTERNAL_HPP_

#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/files.hpp"
#include "metallm/models/store.hpp"

// Store layout under the configured root:
//
//   staging/locks/<key>.lock       writer locks, one per download plan
//   staging/work/<key>/            resumable transfers for one plan
//   staging/publish-*/             directories being assembled
//   artifacts/<id>/                published files, plus:
//     .metallm-manifest.json       the manifest
//     .metallm-lease               lease lock file (shared flock per lease)
//   artifacts/<id>.deleting        marker: new leases are refused
//   derived/<key>/                 derived execution assets
//   index/<id>                     model index record (inspection outcome)
//
// Package paths beginning with ".metallm-" are rejected so they never collide
// with store files.
namespace metallm::models {

struct ModelStore::State {
  std::filesystem::path root;
  std::filesystem::path staging;
  std::filesystem::path artifacts;
  std::filesystem::path derived;
  std::filesystem::path index;
  StoreLimits limits;
};

struct ArtifactHandle::State {
  std::shared_ptr<const ModelStore::State> store;
  ArtifactManifest manifest;
  std::filesystem::path directory;
  internal::FileLock lease;
};

struct FileMapping::State {
  std::shared_ptr<const ArtifactHandle::State> artifact;
  std::shared_ptr<const internal::MappedFile> mapping;
  ManifestFile file;
};

namespace store_internal {

inline constexpr std::string_view kManifestName = ".metallm-manifest.json";
inline constexpr std::string_view kLeaseName = ".metallm-lease";
inline constexpr std::string_view kReservedPrefix = ".metallm-";

// True for package paths acceptable inside an artifact directory.
bool is_valid_package_path(std::string_view path);

std::string role_name(FileRole role);
std::optional<FileRole> role_from_name(std::string_view name);

// Canonical ID over sources, selection and (path, length, digest) of files.
ArtifactId compute_artifact_id(const std::vector<SourceIdentity>& sources,
                               std::string_view selection,
                               const std::vector<ManifestFile>& files);

std::string serialize_manifest(const ArtifactManifest& manifest);
Result<ArtifactManifest> parse_manifest(std::string_view text,
                                        const StoreLimits& limits);

bool is_artifact_id(std::string_view text);

// A fully written and digested file in staging, ready to publish.
struct StagedFile {
  ManifestFile entry;
  std::filesystem::path location;  // Inside the store's staging directory.
};

// Publishes the staged files as one artifact: moves them into a fresh
// directory with the manifest and lease file, then renames that directory
// into artifacts/<id>. If the artifact is already published (by this or
// another process), the staged files are discarded and the existing artifact
// is leased. Precondition: each StagedFile's digest and length were computed
// over the bytes at `location`.
Result<ArtifactHandle> publish(const ModelStore& store,
                               std::vector<SourceIdentity> sources,
                               std::string selection,
                               const std::vector<StagedFile>& files);

// Atomically creates an exclusively owned temporary file under staging/.
Result<internal::TempFile> create_staging_file(const ModelStore::State& store,
                                               std::string_view prefix,
                                               Stage stage);

// Atomically creates an exclusively owned temporary directory under staging/.
Result<internal::TempDirectory> create_staging_directory(
    const ModelStore::State& store, std::string_view prefix, Stage stage);

}  // namespace store_internal
}  // namespace metallm::models

#endif  // METALLM_SRC_MODELS_STORE_STORE_INTERNAL_HPP_
