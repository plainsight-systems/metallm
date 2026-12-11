#ifndef METALLM_SRC_MODELS_ACQUISITION_TRANSFER_HPP_
#define METALLM_SRC_MODELS_ACQUISITION_TRANSFER_HPP_

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/store.hpp"
#include "models/acquisition/http.hpp"

// One planned file into one staged file. A transfer leaves either a complete,
// verified file or resumable partial data in the plan's work directory:
//
//   <work>/<key>.part   bytes received so far
//   <work>/<key>.state  identity of those bytes: origin, validator, expected
//                       length and source digest
//
// Partial data is resumed only when the recorded identity equals the planned
// file's. Resume uses `Range: bytes=N-`. Files pinned by a source digest are
// resumed without If-Range (the digest check after completion is the content
// identity, and CDN validators differ from the Hub's); other files are resumed
// only with a validator, sent as If-Range. A 200 answer to a ranged request
// restarts the file from zero; a 206 must start exactly at N and agree with
// the expected length.
namespace metallm::models::acquisition {

struct TransferLimits {
  std::size_t write_buffer_bytes;
  std::uint64_t max_artifact_bytes;
};

// Bytes written for the whole plan, shared by concurrent transfers.
struct ByteBudget {
  std::uint64_t limit;
  std::atomic<std::uint64_t> used{0};
};

using ProgressFn = std::function<void(const ProgressEvent&)>;

struct StagedTransfer {
  std::filesystem::path location;
  std::uint64_t length = 0;
  Sha256 content_digest{};
};

// Fetches a remote planned file through `exchange` (which owns redirects and
// credential scoping) and verifies length and source digest.
Result<StagedTransfer> transfer_remote(const Exchange& exchange,
                                       const PlannedFile& file,
                                       const std::filesystem::path& work,
                                       const TransferLimits& limits,
                                       ByteBudget& budget,
                                       const ProgressFn& progress,
                                       const std::stop_token& stop);

// Snapshots a local file: clonefile(2) when possible, otherwise a bounded
// copy. `file.origin` is the absolute source path, already validated against
// its root during resolution.
Result<StagedTransfer> import_local(const PlannedFile& file,
                                    const std::filesystem::path& work,
                                    const TransferLimits& limits,
                                    ByteBudget& budget,
                                    const ProgressFn& progress,
                                    const std::stop_token& stop);

// Bytes already held in `work` for `file` with a matching identity.
std::uint64_t resumable_bytes(const PlannedFile& file,
                              const std::filesystem::path& work);

}  // namespace metallm::models::acquisition

#endif  // METALLM_SRC_MODELS_ACQUISITION_TRANSFER_HPP_
