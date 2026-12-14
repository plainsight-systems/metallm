// The model index: one record per artifact under <root>/index/, holding the
// inspection outcome so listing and loading never re-parse an artifact.

#include <sys/stat.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "metallm/models/artifact.hpp"
#include "models/formats/index_codec.hpp"
#include "models/store/store_internal.hpp"

namespace metallm::models {
namespace {

constexpr Stage kStage = Stage::kInspection;
// An index record is bounded by the parse limits that produced it; this cap
// keeps a damaged length from being read into memory.
constexpr std::uint64_t kMaxIndexBytes = 1ULL << 30U;

bool same_limits(const ParseLimits& a, const ParseLimits& b) {
  return a.max_header_bytes == b.max_header_bytes &&
         a.max_metadata_entries == b.max_metadata_entries &&
         a.max_string_bytes == b.max_string_bytes &&
         a.max_array_elements == b.max_array_elements &&
         a.max_nesting_depth == b.max_nesting_depth &&
         a.max_tensors == b.max_tensors &&
         a.max_graph_nodes == b.max_graph_nodes &&
         a.max_decoded_bytes == b.max_decoded_bytes;
}

// An inspection error that describes the files rather than the attempt: the
// same files under the same limits fail the same way, so it is recorded.
bool records_outcome(const Result<ArtifactDescription>& outcome) {
  if (outcome) {
    return true;
  }
  const Error& e = outcome.error();
  return e.retryability == Retryability::kPermanent &&
         e.code != ErrorCode::kIo && e.code != ErrorCode::kPermissionDenied &&
         e.code != ErrorCode::kResourceExhausted &&
         e.code != ErrorCode::kCancelled;
}

// Writes the record beside the store's other staging files, then renames it
// into index/, so readers see the old record or the new one.
Result<void> write_record(const ModelStore::State& store,
                          const std::filesystem::path& destination,
                          std::span<const std::byte> bytes) {
  auto temporary = store_internal::create_staging_file(store, "index-", kStage);
  if (!temporary) {
    return std::unexpected(temporary.error());
  }
  if (auto ok = internal::write_all(temporary->fd(), bytes, kStage,
                                    temporary->path().string());
      !ok) {
    return ok;
  }
  ::fchmod(temporary->fd().get(), 0644);
  if (auto ok = internal::sync_file(temporary->fd(), kStage,
                                    temporary->path().string());
      !ok) {
    return ok;
  }
  temporary->close();
  if (::rename(temporary->path().c_str(), destination.c_str()) != 0) {
    const int code = errno;
    return internal::fail(
        kStage, ErrorCode::kIo,
        std::string("cannot record index: ") + std::strerror(code),
        destination.string());
  }
  temporary->release();
  return internal::sync_directory(destination.parent_path(), kStage);
}

}  // namespace

Result<IndexedArtifact> describe(const ModelStore& store, const ArtifactId& id,
                                 const ParseLimits& limits) {
  auto manifest = store.manifest(id);
  if (!manifest) {
    return std::unexpected(manifest.error());
  }
  const ModelStore::State& state = *store.state();
  const auto path = state.index / id.hex;

  auto text = internal::read_file(path, kMaxIndexBytes, kStage);
  if (text) {
    auto record = formats::decode_index(internal::as_bytes(*text), *manifest,
                                        path.string());
    // A damaged record, one from another inspector version or one made
    // under other limits is rebuilt below.
    if (record && same_limits(record->limits, limits)) {
      return IndexedArtifact{.manifest = std::move(*manifest),
                             .inspection = std::move(record->inspection)};
    }
  } else if (text.error().code != ErrorCode::kNotFound &&
             text.error().code != ErrorCode::kLimitExceeded) {
    return std::unexpected(text.error());
  }

  // Inspect under a lease held only for this call. A deletion in progress
  // refuses the lease, so no record is written for a deleted artifact.
  auto handle = store.open_artifact(id);
  if (!handle) {
    return std::unexpected(handle.error());
  }
  auto inspected = inspect(*handle, limits);
  Result<ArtifactDescription> outcome =
      inspected
          ? Result<ArtifactDescription>(inspected->description())
          : Result<ArtifactDescription>(std::unexpected(inspected.error()));
  if (records_outcome(outcome)) {
    const auto bytes = formats::encode_index(formats::IndexRecord{
        .artifact = id, .limits = limits, .inspection = outcome});
    if (bytes.size() > kMaxIndexBytes) {
      return internal::fail(kStage, ErrorCode::kLimitExceeded,
                            "artifact description exceeds the index limit",
                            path.string());
    }
    if (auto ok = write_record(state, path, bytes); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return IndexedArtifact{.manifest = std::move(*manifest),
                         .inspection = std::move(outcome)};
}

}  // namespace metallm::models
