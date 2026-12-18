#ifndef METALLM_CORE_ERROR_HPP_
#define METALLM_CORE_ERROR_HPP_

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace metallm {

// The pipeline stage that produced an error. Every library error names one.
enum class Stage : std::uint8_t {
  kConfiguration,  // Store root validation and initialization.
  kResolution,     // Source and revision resolution into a download plan.
  kDiscovery,      // Reading package metadata to find required files.
  kTransfer,       // Network transfer or local import into staging.
  kVerification,   // Length and digest checks before publication.
  kPublication,    // Atomic publication of a complete artifact.
  kStore,          // Opening, leasing or deleting published artifacts.
  kInspection,     // Format readers validating published files.
  kAdaptation,     // Model adapters interpreting an inspected artifact.
  kTokenization,   // Tokenizer compilation, loading, formatting and decoding.
  kPlanning,       // Resource planning and reservation.
  kPreparation,    // Mapping, transformation and device resource setup.
  kInference,      // Session lifecycle, turn admission and execution handoff.
};

// What went wrong, independent of stage. Codes are stable contract values;
// callers branch on them, never on `Error::detail`.
enum class ErrorCode : std::uint8_t {
  kInvalidArgument,       // Caller-supplied value violates a documented rule.
  kNotFound,              // Named artifact, file, revision or tensor is absent.
  kAlreadyExists,         // Destination exists where a new one was required.
  kPermissionDenied,      // Filesystem or remote access was refused.
  kIo,                    // Operating-system I/O failure.
  kNetwork,               // Transport failure without a usable response.
  kProtocol,              // Response violated the HTTP or source contract.
  kIntegrity,             // Length or digest mismatch.
  kMalformed,             // Input violates its format specification.
  kUnsupported,           // Valid input outside the accepted profile.
  kLimitExceeded,         // A configured bound would be exceeded.
  kInconsistent,          // Files or metadata contradict each other.
  kBusy,                  // A lock or lease prevents the operation now.
  kCancelled,             // The caller requested cancellation.
  kIncompleteAssessment,  // Required facts are missing; no decision is made.
  kIneligible,            // A complete assessment rejected the request.
  kResourceExhausted,     // Allocation or reservation failed.
};

// Whether repeating the same operation can succeed without caller changes.
enum class Retryability : std::uint8_t {
  kPermanent,  // Same inputs will fail again.
  kTransient,  // A later attempt may succeed (network, contention).
};

// A failure with enough context to diagnose it. `artifact` and `file` are
// empty when the failure is not tied to one. `detail` is human-readable and
// never contains credentials.
struct Error {
  Stage stage;
  ErrorCode code;
  Retryability retryability = Retryability::kPermanent;
  std::string artifact;  // Artifact ID, when one is known.
  std::string file;      // Artifact-relative path or source URL path.
  std::string detail;
};

// Every fallible library operation returns Result. Exceptions do not cross
// the library boundary.
template <class T>
using Result = std::expected<T, Error>;

// Stable lowercase names for display and serialization, e.g. "inspection"
// and "limit_exceeded".
std::string_view stage_name(Stage stage);
std::string_view error_code_name(ErrorCode code);

}  // namespace metallm

#endif  // METALLM_CORE_ERROR_HPP_
