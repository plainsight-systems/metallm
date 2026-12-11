#ifndef METALLM_MODELS_STORE_HPP_
#define METALLM_MODELS_STORE_HPP_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "metallm/core/error.hpp"

namespace metallm::models {

using Sha256 = std::array<std::uint8_t, 32>;

// Identifies a published artifact: lowercase hex SHA-256 of the canonical
// encoding of its source identities, selection and file set (path, length,
// content digest). The same pinned selection with the same bytes yields the
// same ID, so re-acquisition finds the existing artifact.
struct ArtifactId {
  std::string hex;  // Exactly 64 lowercase hex characters.
  friend bool operator==(const ArtifactId&, const ArtifactId&) = default;
};

// Where a constituent of an artifact came from. Credentials never appear here.
struct SourceIdentity {
  enum class Kind : std::uint8_t { kHuggingFace, kHttps, kLocal };
  Kind kind;
  std::string locator;             // Repo ID, credential-free URL, or path.
  std::string requested_revision;  // Branch, tag or commit as requested.
  std::string resolved_revision;   // Commit SHA; empty for HTTPS and local.
  friend bool operator==(const SourceIdentity&,
                         const SourceIdentity&) = default;
};

enum class FileRole : std::uint8_t {
  kWeights,
  kWeightIndex,
  kConfig,
  kQuantizationConfig,
  kGenerationConfig,
  kTokenizer,
  kPromptTemplate,
  kGraph,
  kExternalData,
  kFrameworkPackage,
  kOther,
};

// A digest published by the source (for example a Hugging Face LFS SHA-256
// or a git blob SHA-1). Distinct from the locally computed content digest.
struct SourceDigest {
  enum class Algorithm : std::uint8_t { kSha256, kGitBlobSha1 };
  Algorithm algorithm;
  std::string hex;
  friend bool operator==(const SourceDigest&, const SourceDigest&) = default;
};

struct ManifestFile {
  std::string path;  // Artifact-relative, normalized, no "..", no symlinks.
  FileRole role;
  std::uint32_t source;  // Index into ArtifactManifest::sources.
  std::uint64_t length;
  Sha256 content_digest;                      // Computed locally.
  std::optional<SourceDigest> source_digest;  // Verified when present.
  std::optional<std::string> validator;       // Source ETag, when known.
  friend bool operator==(const ManifestFile&, const ManifestFile&) = default;
};

// The immutable record of a published artifact. Invariant: every file it
// lists exists in the artifact directory with exactly `length` bytes whose
// SHA-256 is `content_digest`, and no other model file is part of it.
struct ArtifactManifest {
  static constexpr std::uint32_t kFormatVersion = 1;

  ArtifactId id;
  std::vector<SourceIdentity> sources;
  std::string selection;  // Canonical variant selection, e.g. "Q4_K_M".
  std::vector<ManifestFile> files;
  friend bool operator==(const ArtifactManifest&,
                         const ArtifactManifest&) = default;
};

// Bounds for store operations. Defaults suit development; callers set them
// explicitly for production use.
struct StoreLimits {
  std::uint64_t max_manifest_bytes = 16U << 20U;
  std::uint32_t max_files_per_artifact = 4096;
  // How often a blocked lock or lease wait rechecks while waiting.
  std::chrono::milliseconds lock_poll_interval{50};
};

// Library configuration for one model store. There is no default root; the
// caller always supplies it. See docs/architecture/model-acquisition-and-
// parsing.md, "Model directory configuration".
struct ModelStoreConfig {
  std::filesystem::path model_directory;
  StoreLimits limits;
};

class ArtifactHandle;

// A read-only mapping of one artifact file. The mapping keeps the artifact
// lease alive, so its bytes stay valid for the mapping's lifetime. The file
// length is revalidated against the manifest when the mapping is created.
class FileMapping {
 public:
  std::span<const std::byte> bytes() const;
  const ManifestFile& file() const;

  // Opaque owner; shared by every copy of this mapping.
  struct State;
  explicit FileMapping(std::shared_ptr<const State> state);

 private:
  std::shared_ptr<const State> state_;
};

// A lease on one published artifact. Copies share the lease. While any lease
// exists in any process, the artifact cannot be deleted; leases are
// cross-process locks on the artifact directory.
class ArtifactHandle {
 public:
  const ArtifactManifest& manifest() const;
  const std::filesystem::path& directory() const;

  // Maps a file listed in the manifest. kNotFound for an index out of range;
  // kIntegrity when the on-disk length no longer matches the manifest.
  Result<FileMapping> map_file(std::uint32_t file_index) const;

  struct State;
  explicit ArtifactHandle(std::shared_ptr<const State> state);

 private:
  std::shared_ptr<const State> state_;
};

// The configured model store root containing staging/, artifacts/, derived/
// and index/. Thread-safe. Several processes may open the same root;
// publication and deletion coordinate through filesystem locks under the root.
class ModelStore {
 public:
  // Validates access to the root, creates the layout if absent and returns
  // the store. The effective directory is the canonical absolute path.
  static Result<ModelStore> open(const ModelStoreConfig& config);

  const std::filesystem::path& effective_directory() const;
  const StoreLimits& limits() const;

  // Leases a published artifact. kNotFound if it is not published.
  Result<ArtifactHandle> open_artifact(const ArtifactId& id) const;

  // The verified manifest of a published artifact, read without a lease.
  // kNotFound if it is not published or is being deleted.
  Result<ArtifactManifest> manifest(const ArtifactId& id) const;

  // IDs of every published artifact, sorted.
  Result<std::vector<ArtifactId>> list() const;

  // Deletes a published artifact and its model index record after every
  // lease in every process is released. Returns kCancelled if `stop` is
  // requested while waiting; the artifact then remains published. New leases
  // are refused once deletion has started.
  Result<void> remove(const ArtifactId& id, const std::stop_token& stop) const;

  struct State;
  explicit ModelStore(std::shared_ptr<const State> state);
  std::shared_ptr<const State> state() const { return state_; }

 private:
  std::shared_ptr<const State> state_;
};

}  // namespace metallm::models

#endif  // METALLM_MODELS_STORE_HPP_
