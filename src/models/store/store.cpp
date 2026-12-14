#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <set>
#include <string>
#include <system_error>
#include <utility>

#include "core/errors.hpp"
#include "core/files.hpp"
#include "models/store/store_internal.hpp"

namespace metallm::models {

using internal::fail;

namespace {

constexpr Stage kStage = Stage::kStore;

// `follow` permits a symlinked path; only the configured root may be one.
Result<void> ensure_directory(const std::filesystem::path& path, Stage stage,
                              bool follow = false) {
  std::error_code ec;
  std::filesystem::create_directories(path, ec);
  if (ec) {
    return fail(stage, ErrorCode::kIo,
                "cannot create directory: " + ec.message(), path.string());
  }
  struct stat info{};
  const int status =
      follow ? ::stat(path.c_str(), &info) : ::lstat(path.c_str(), &info);
  if (status != 0 || !S_ISDIR(info.st_mode)) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "store path is not a directory", path.string());
  }
  if (::access(path.c_str(), R_OK | W_OK | X_OK) != 0) {
    return internal::errno_error(stage, "store directory access",
                                 path.string());
  }
  return {};
}

std::filesystem::path deleting_marker(const ModelStore::State& store,
                                      const ArtifactId& id) {
  return store.artifacts / (id.hex + ".deleting");
}

// A deletion marker is meaningful only while its creator holds an exclusive
// lock on it. A marker left by a crashed deletion is unlocked; it is removed
// and the artifact stays published. Correctness does not rest on the marker:
// deletion still waits for every lease. The marker only stops new leases from
// starving a deletion in progress.
bool deletion_in_progress(const ModelStore::State& store,
                          const ArtifactId& id) {
  const auto marker = deleting_marker(store, id);
  auto lock = internal::FileLock::try_acquire_existing(
      marker, internal::FileLock::Mode::kExclusive, kStage);
  if (!lock) {
    return lock.error().code != ErrorCode::kNotFound;
  }
  if (lock->names(marker)) {
    ::unlink(marker.c_str());
  }
  return false;
}

bool path_exists(const std::filesystem::path& path) {
  struct stat info{};
  return ::lstat(path.c_str(), &info) == 0;
}

}  // namespace

// --- FileMapping -----------------------------------------------------------

FileMapping::FileMapping(std::shared_ptr<const State> state)
    : state_(std::move(state)) {}

std::span<const std::byte> FileMapping::bytes() const {
  return state_->mapping->bytes();
}

const ManifestFile& FileMapping::file() const { return state_->file; }

// --- ArtifactHandle --------------------------------------------------------

ArtifactHandle::ArtifactHandle(std::shared_ptr<const State> state)
    : state_(std::move(state)) {}

const ArtifactManifest& ArtifactHandle::manifest() const {
  return state_->manifest;
}

const std::filesystem::path& ArtifactHandle::directory() const {
  return state_->directory;
}

Result<FileMapping> ArtifactHandle::map_file(std::uint32_t file_index) const {
  const auto& files = state_->manifest.files;
  if (file_index >= files.size()) {
    return fail(kStage, ErrorCode::kNotFound,
                "file index " + std::to_string(file_index) + " out of range");
  }
  const ManifestFile& file = files[file_index];
  auto path = internal::resolve_within(state_->directory, file.path, kStage);
  if (!path) {
    return std::unexpected(path.error());
  }
  auto mapping = internal::MappedFile::map(*path, kStage, file.path);
  if (!mapping) {
    return std::unexpected(mapping.error());
  }
  if ((*mapping)->bytes().size() != file.length) {
    Error error{.stage = kStage,
                .code = ErrorCode::kIntegrity,
                .retryability = Retryability::kPermanent,
                .artifact = state_->manifest.id.hex,
                .file = file.path,
                .detail = "on-disk length " +
                          std::to_string((*mapping)->bytes().size()) +
                          " differs from manifest length " +
                          std::to_string(file.length)};
    return std::unexpected(std::move(error));
  }
  return FileMapping(
      std::make_shared<const FileMapping::State>(FileMapping::State{
          .artifact = state_, .mapping = std::move(*mapping), .file = file}));
}

// --- ModelStore ------------------------------------------------------------

ModelStore::ModelStore(std::shared_ptr<const State> state)
    : state_(std::move(state)) {}

Result<ModelStore> ModelStore::open(const ModelStoreConfig& config) {
  constexpr Stage stage = Stage::kConfiguration;
  if (config.model_directory.empty()) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "model_directory must be set; the library has no default");
  }
  if (config.limits.lock_poll_interval.count() <= 0) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "lock_poll_interval must be positive");
  }
  if (auto ok = ensure_directory(config.model_directory, stage, true); !ok) {
    return std::unexpected(ok.error());
  }
  std::error_code ec;
  const auto root = std::filesystem::canonical(config.model_directory, ec);
  if (ec) {
    return fail(stage, ErrorCode::kIo, "cannot resolve model_directory",
                config.model_directory.string());
  }
  auto state = std::make_shared<State>();
  state->root = root;
  state->staging = root / "staging";
  state->artifacts = root / "artifacts";
  state->derived = root / "derived";
  state->index = root / "index";
  state->limits = config.limits;
  for (const auto& dir :
       {state->staging, state->staging / "locks", state->staging / "work",
        state->artifacts, state->derived, state->index}) {
    if (auto ok = ensure_directory(dir, stage); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return ModelStore(std::move(state));
}

const std::filesystem::path& ModelStore::effective_directory() const {
  return state_->root;
}

const StoreLimits& ModelStore::limits() const { return state_->limits; }

namespace {

// Reads and verifies the manifest of artifact `id`. A file that vanished
// meanwhile (a deletion completed) is kNotFound.
Result<ArtifactManifest> read_manifest(const ModelStore::State& state,
                                       const ArtifactId& id) {
  auto text = internal::read_file(
      state.artifacts / id.hex / store_internal::kManifestName,
      state.limits.max_manifest_bytes, kStage);
  if (!text) {
    Error error = text.error();
    error.artifact = id.hex;
    return std::unexpected(std::move(error));
  }
  auto manifest = store_internal::parse_manifest(*text, state.limits);
  if (!manifest) {
    Error error = manifest.error();
    error.artifact = id.hex;
    return std::unexpected(std::move(error));
  }
  if (!(manifest->id == id)) {
    return fail(kStage, ErrorCode::kIntegrity,
                "manifest id does not match directory name");
  }
  return manifest;
}

}  // namespace

Result<ArtifactManifest> ModelStore::manifest(const ArtifactId& id) const {
  if (!store_internal::is_artifact_id(id.hex)) {
    return fail(kStage, ErrorCode::kInvalidArgument, "invalid artifact id");
  }
  const auto directory = state_->artifacts / id.hex;
  if (deletion_in_progress(*state_, id) ||
      !path_exists(directory / store_internal::kManifestName)) {
    Error error{.stage = kStage,
                .code = ErrorCode::kNotFound,
                .retryability = Retryability::kPermanent,
                .artifact = id.hex,
                .file = {},
                .detail = "artifact is not published"};
    return std::unexpected(std::move(error));
  }
  return read_manifest(*state_, id);
}

Result<ArtifactHandle> ModelStore::open_artifact(const ArtifactId& id) const {
  if (!store_internal::is_artifact_id(id.hex)) {
    return fail(kStage, ErrorCode::kInvalidArgument, "invalid artifact id");
  }
  const auto directory = state_->artifacts / id.hex;
  const auto not_found = [&] {
    Error error{.stage = kStage,
                .code = ErrorCode::kNotFound,
                .retryability = Retryability::kPermanent,
                .artifact = id.hex,
                .file = {},
                .detail = "artifact is not published"};
    return std::unexpected(std::move(error));
  };
  if (!path_exists(directory / store_internal::kManifestName)) {
    return not_found();
  }
  const auto lease_path = directory / store_internal::kLeaseName;
  auto lease = internal::FileLock::try_acquire_existing(
      lease_path, internal::FileLock::Mode::kShared, kStage);
  if (!lease) {
    // Absent: removed meanwhile. Busy: an exclusive holder is deleting it.
    if (lease.error().code == ErrorCode::kBusy ||
        lease.error().code == ErrorCode::kNotFound) {
      return not_found();
    }
    return std::unexpected(lease.error());
  }
  // A lease on a lease file that a completed deletion moved away protects
  // nothing; the path must still name the locked file.
  if (!lease->names(lease_path)) {
    return not_found();
  }
  // Checked after the lease is held: a deletion that started earlier holds
  // its marker, and one that starts later waits for this lease.
  if (deletion_in_progress(*state_, id)) {
    return not_found();
  }
  auto manifest = read_manifest(*state_, id);
  if (!manifest) {
    return std::unexpected(manifest.error());
  }
  return ArtifactHandle(std::make_shared<const ArtifactHandle::State>(
      ArtifactHandle::State{.store = state_,
                            .manifest = std::move(*manifest),
                            .directory = directory,
                            .lease = std::move(*lease)}));
}

Result<std::vector<ArtifactId>> ModelStore::list() const {
  std::vector<ArtifactId> ids;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(state_->artifacts, ec)) {
    const std::string name = entry.path().filename().string();
    if (store_internal::is_artifact_id(name) &&
        path_exists(entry.path() / store_internal::kManifestName) &&
        !deletion_in_progress(*state_, ArtifactId{name})) {
      ids.push_back(ArtifactId{name});
    }
  }
  if (ec) {
    return fail(kStage, ErrorCode::kIo,
                "cannot list artifacts: " + ec.message(),
                state_->artifacts.string());
  }
  std::sort(
      ids.begin(), ids.end(),
      [](const ArtifactId& a, const ArtifactId& b) { return a.hex < b.hex; });
  return ids;
}

Result<void> ModelStore::remove(const ArtifactId& id,
                                const std::stop_token& stop) const {
  if (!store_internal::is_artifact_id(id.hex)) {
    return fail(kStage, ErrorCode::kInvalidArgument, "invalid artifact id");
  }
  const auto directory = state_->artifacts / id.hex;
  if (!path_exists(directory / store_internal::kManifestName)) {
    return fail(kStage, ErrorCode::kNotFound, "artifact is not published",
                id.hex);
  }
  if (deletion_in_progress(*state_, id)) {
    return fail(kStage, ErrorCode::kBusy, "deletion already in progress",
                id.hex, Retryability::kTransient);
  }
  // The marker is locked before it becomes visible, so no observer can see
  // an unlocked marker from a live deletion.
  const auto marker = deleting_marker(*state_, id);
  auto pending =
      store_internal::create_staging_file(*state_, "marker-", kStage);
  if (!pending) {
    return std::unexpected(pending.error());
  }
  auto marker_lock = internal::FileLock::try_acquire_fd(
      pending->take_fd(), pending->path(), internal::FileLock::Mode::kExclusive,
      kStage);
  if (!marker_lock) {
    return std::unexpected(marker_lock.error());
  }
  if (::rename(pending->path().c_str(), marker.c_str()) != 0) {
    return internal::errno_error(kStage, "publish deletion marker",
                                 marker.string());
  }
  pending->release();
  const auto drop_marker = [&] {
    if (marker_lock->names(marker)) {
      ::unlink(marker.c_str());
    }
  };
  auto lock =
      internal::FileLock::acquire(directory / store_internal::kLeaseName,
                                  internal::FileLock::Mode::kExclusive, kStage,
                                  state_->limits.lock_poll_interval, stop);
  if (!lock) {
    // Cancelled: the artifact stays published and leasable.
    drop_marker();
    return std::unexpected(lock.error());
  }
  auto trash =
      store_internal::create_staging_directory(*state_, "trash-", kStage);
  if (!trash) {
    drop_marker();
    return std::unexpected(trash.error());
  }
  const auto trashed_artifact = trash->path() / "artifact";
  if (::rename(directory.c_str(), trashed_artifact.c_str()) != 0) {
    const auto error = internal::errno_error(kStage, "rename for deletion",
                                             directory.string());
    drop_marker();
    return error;
  }
  // The index record goes with the artifact. Indexing writes it only under a
  // lease, which this exclusive lock excluded.
  ::unlink((state_->index / id.hex).c_str());
  drop_marker();
  trash->remove();
  return {};
}

namespace store_internal {

Result<internal::TempFile> create_staging_file(const ModelStore::State& store,
                                               std::string_view prefix,
                                               Stage stage) {
  return internal::TempFile::create(store.staging, prefix, stage);
}

Result<internal::TempDirectory> create_staging_directory(
    const ModelStore::State& store, std::string_view prefix, Stage stage) {
  return internal::TempDirectory::create(store.staging, prefix, stage);
}

Result<ArtifactHandle> publish(const ModelStore& store,
                               std::vector<SourceIdentity> sources,
                               std::string selection,
                               const std::vector<StagedFile>& files) {
  constexpr Stage stage = Stage::kPublication;
  const auto& state = *store.state();
  if (files.empty()) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "an artifact needs at least one file");
  }
  if (files.size() > state.limits.max_files_per_artifact) {
    return fail(stage, ErrorCode::kLimitExceeded,
                "artifact has too many files");
  }
  std::set<std::string> paths;
  std::vector<ManifestFile> entries;
  for (const auto& file : files) {
    if (!is_valid_package_path(file.entry.path)) {
      return fail(stage, ErrorCode::kInvalidArgument, "unsafe package path",
                  file.entry.path);
    }
    if (!paths.insert(file.entry.path).second) {
      return fail(stage, ErrorCode::kInvalidArgument, "duplicate package path",
                  file.entry.path);
    }
    if (file.entry.source >= sources.size()) {
      return fail(stage, ErrorCode::kInvalidArgument,
                  "file refers to an unknown source", file.entry.path);
    }
    entries.push_back(file.entry);
  }
  ArtifactManifest manifest;
  manifest.id = compute_artifact_id(sources, selection, entries);
  manifest.sources = std::move(sources);
  manifest.selection = std::move(selection);
  manifest.files = std::move(entries);

  const auto destination = state.artifacts / manifest.id.hex;
  if (path_exists(destination / kManifestName)) {
    for (const auto& file : files) {
      std::error_code ignored;
      std::filesystem::remove(file.location, ignored);
    }
    return store.open_artifact(manifest.id);
  }

  auto assembly = create_staging_directory(state, "publish-", stage);
  if (!assembly) {
    Error error = assembly.error();
    error.artifact = manifest.id.hex;
    return std::unexpected(std::move(error));
  }
  const auto discard = [&](Error error) {
    error.artifact = manifest.id.hex;
    return std::unexpected(std::move(error));
  };
  for (const auto& file : files) {
    const auto target = assembly->path() / file.entry.path;
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) {
      return discard(
          Error{.stage = stage,
                .code = ErrorCode::kIo,
                .retryability = Retryability::kPermanent,
                .artifact = {},
                .file = file.entry.path,
                .detail = "cannot create directory: " + ec.message()});
    }
    struct stat info{};
    if (::lstat(file.location.c_str(), &info) != 0 || !S_ISREG(info.st_mode) ||
        static_cast<std::uint64_t>(info.st_size) != file.entry.length) {
      return discard(Error{.stage = stage,
                           .code = ErrorCode::kIntegrity,
                           .retryability = Retryability::kPermanent,
                           .artifact = {},
                           .file = file.entry.path,
                           .detail = "staged file is missing or has the wrong "
                                     "length"});
    }
    if (::rename(file.location.c_str(), target.c_str()) != 0) {
      return discard(
          internal::errno_error(stage, "move staged file", file.entry.path)
              .error());
    }
    ::chmod(target.c_str(), 0444);
  }
  if (auto ok =
          internal::write_file_atomic(assembly->path() / kManifestName,
                                      serialize_manifest(manifest), stage);
      !ok) {
    return discard(ok.error());
  }
  {
    auto lease =
        internal::open_write(assembly->path() / kLeaseName, stage, false);
    if (!lease) {
      return discard(lease.error());
    }
  }
  ::chmod(assembly->path().c_str(), 0755);
  if (auto ok = internal::sync_directory(assembly->path(), stage); !ok) {
    return discard(ok.error());
  }
  if (::rename(assembly->path().c_str(), destination.c_str()) != 0) {
    const int code = errno;
    if (code == EEXIST || code == ENOTEMPTY) {
      // Another acquisition published the same artifact first.
      return store.open_artifact(manifest.id);
    }
    errno = code;
    return internal::errno_error(stage, "publish rename", destination.string());
  }
  assembly->release();
  if (auto ok = internal::sync_directory(state.artifacts, stage); !ok) {
    return std::unexpected(ok.error());
  }
  return store.open_artifact(manifest.id);
}

}  // namespace store_internal
}  // namespace metallm::models
