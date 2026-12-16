#ifndef METALLM_MODELS_ACQUISITION_HPP_
#define METALLM_MODELS_ACQUISITION_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"

namespace metallm::models {

// ---------------------------------------------------------------------------
// Transport boundary. The library's acquisition logic talks to the network
// only through HttpTransport, so resume, redirect and cancellation behavior is
// testable with a deterministic in-process transport.

struct HttpHeader {
  std::string name;  // Compared case-insensitively.
  std::string value;
};

struct HttpRequest {
  enum class Method : std::uint8_t { kGet, kHead };
  Method method = Method::kGet;
  std::string url;  // Absolute https:// URL.
  std::vector<HttpHeader> headers;
};

struct HttpResponseHead {
  int status = 0;
  std::vector<HttpHeader> headers;
};

// Receives one response. Returning an error aborts the transfer, and the
// transport returns that error unchanged. Calls for one request are
// sequential; `on_data` is never called before `on_head`.
class HttpBodySink {
 public:
  virtual ~HttpBodySink() = default;
  virtual Result<void> on_head(const HttpResponseHead& head) = 0;
  virtual Result<void> on_data(std::span<const std::byte> chunk) = 0;
};

// Performs one HTTP exchange. Contract for implementations:
//  - Never follows redirects; 3xx responses are delivered to the sink.
//  - Sends exactly the given headers (no cookies, no stored credentials).
//  - Returns kCancelled promptly after `stop` is requested.
//  - Returns kNetwork (transient) when no response was received.
// Implementations must be safe to call from several threads at once.
class HttpTransport {
 public:
  virtual ~HttpTransport() = default;
  virtual Result<HttpResponseHead> fetch(const HttpRequest& request,
                                         HttpBodySink& sink,
                                         const std::stop_token& stop) = 0;
};

// The production transport, backed by NSURLSession with an ephemeral
// configuration (no cookie, credential or URL cache storage).
Result<std::shared_ptr<HttpTransport>> make_system_transport();

// ---------------------------------------------------------------------------
// Requests and plans.

// Credentials are supplied by the caller; the library never reads them from
// the environment. The token is sent only to the configured Hugging Face
// endpoint's host and never appears in manifests, plans, errors or progress.
struct Credentials {
  std::optional<std::string> hugging_face_token;
};

struct HuggingFaceSource {
  std::string repository;  // "owner/name".
  std::string revision = "main";
  std::string endpoint = "https://huggingface.co";
};

// A single file at a fixed URL. Without `expected_sha256` the artifact records
// the ETag and length only, and the result reports the digest as unverified.
struct HttpsSource {
  std::string url;
  std::string path;  // Artifact-relative destination path.
  std::optional<std::string> expected_sha256;
};

// Existing local files. Import snapshots them into the store; later changes
// to the originals do not affect the artifact.
struct LocalSource {
  std::filesystem::path root;
  std::vector<std::string> paths;  // Relative to root; empty means discover.
};

using SourceRequest = std::variant<HuggingFaceSource, HttpsSource, LocalSource>;

// Selects files within a resolved revision. At most one of `filename` or
// `quantization` is set; with neither, the reader-specific default for the
// package is used and the plan reports which variant it chose. When
// `components` is set, multi-component sharded packages omit a shard only when
// every indexed tensor in that shard is positively identified as belonging to
// an unselected known optional component, acquiring every required, shared or
// unrecognized shard whole.
struct VariantSelection {
  std::optional<std::string> filename;      // Exact repository path.
  std::optional<std::string> quantization;  // GGUF variant, e.g. "Q4_K_M".
  std::optional<ModelSelection> components;
};

// Files taken from another source, such as a tokenizer from a different
// repository. Each dependency carries its own pinned identity.
struct DependencyRequest {
  SourceRequest source;
  std::vector<std::string> paths;
  FileRole role;
};

struct ArtifactRequest {
  SourceRequest source;
  VariantSelection selection;
  std::vector<DependencyRequest> dependencies;
};

struct PlannedFile {
  std::uint32_t source;  // Index into DownloadPlan::sources.
  std::string path;      // Artifact-relative destination.
  FileRole role;
  std::string origin;  // URL for remote files, absolute path for local.
  std::optional<std::uint64_t> expected_length;
  std::optional<SourceDigest> source_digest;
  std::optional<std::string> validator;
};

// A resolved, closed file set. Every revision is pinned; every required
// shard, index, external-data file and sidecar the readers identified is
// listed. Plans contain no credentials.
struct DownloadPlan {
  std::vector<SourceIdentity> sources;
  std::string selection;  // Canonical selection the plan resolved.
  std::vector<PlannedFile> files;
};

struct AcquisitionLimits {
  std::uint32_t max_concurrent_transfers = 4;
  std::size_t write_buffer_bytes = 4U << 20U;
  std::uint64_t max_artifact_bytes = 512ULL << 30U;
  std::uint64_t max_metadata_bytes = 64U << 20U;  // Per discovery read.
  std::uint32_t max_dependency_depth = 4;
  std::uint32_t max_redirects = 8;
  std::uint64_t min_free_disk_bytes = 1ULL << 30U;
};

struct ProgressEvent {
  enum class Phase : std::uint8_t {
    kResolving,
    kDiscovering,
    kTransferring,
    kVerifying,
    kPublishing,
  };
  Phase phase;
  std::string path;  // Artifact-relative file, empty for whole-plan events.
  std::uint64_t bytes_done = 0;
  std::optional<std::uint64_t> bytes_total;
};

// Calls are serialized; the sink is never invoked concurrently. Sinks must
// return quickly and must not call back into the acquisition service.
class ProgressSink {
 public:
  virtual ~ProgressSink() = default;
  virtual void on_progress(const ProgressEvent& event) = 0;
};

// Resolves requests into plans and acquires plans into published artifacts.
class AcquisitionService {
 public:
  AcquisitionService(ModelStore store, std::shared_ptr<HttpTransport> transport,
                     Credentials credentials, AcquisitionLimits limits);

  // Pins revisions, lists files, reads package metadata in staging and
  // follows reader-identified dependencies until the file set is closed.
  Result<DownloadPlan> resolve(const ArtifactRequest& request,
                               ProgressSink* progress,
                               const std::stop_token& stop);

  // Transfers into staging, verifies lengths and digests, and publishes the
  // artifact atomically. Success is reported only after publication. An
  // artifact with the same ID that is already published is returned without
  // transfer. A concurrent acquisition of the same plan in any process waits
  // for the other to finish. On cancellation or failure, verified and
  // resumable partial data stays in staging; a later call resumes it only if
  // the source identity and validator still match.
  Result<ArtifactHandle> acquire(const DownloadPlan& plan,
                                 ProgressSink* progress,
                                 const std::stop_token& stop);

 private:
  struct State;
  std::shared_ptr<State> state_;
};

}  // namespace metallm::models

#endif  // METALLM_MODELS_ACQUISITION_HPP_
