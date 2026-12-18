#ifndef METALLM_CORE_ERROR_HPP_
#define METALLM_CORE_ERROR_HPP_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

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

// Human-readable error detail backed either by a static NUL-terminated string
// literal (zero heap allocation on construction, copy, and move — used for
// steady-state bounded-resource refusals) or by an owned `std::string` (used
// for dynamically formatted initialization/acquisition diagnostics).
class ErrorDetail {
 public:
  constexpr ErrorDetail() noexcept = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  ErrorDetail(std::string owned) noexcept : storage_(std::move(owned)) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  ErrorDetail(const char* s)
      : storage_(s != nullptr ? std::string(s) : std::string{}) {}
  explicit ErrorDetail(std::string_view s) : storage_(std::string(s)) {}

  // Constructs a non-allocating detail referencing a static string literal.
  // The literal must have static storage duration and remain valid forever.
  template <std::size_t N>
  static constexpr ErrorDetail from_static_literal(
      const char (&lit)[N]) noexcept {
    ErrorDetail out;
    out.storage_ = std::string_view(lit, N > 0 ? N - 1 : 0);
    return out;
  }

  constexpr std::string_view view() const noexcept {
    if (const auto* sv = std::get_if<std::string_view>(&storage_)) {
      return *sv;
    }
    if (const auto* s = std::get_if<std::string>(&storage_)) {
      return *s;
    }
    return {};
  }

  // NOLINTNEXTLINE(google-explicit-constructor)
  constexpr operator std::string_view() const noexcept { return view(); }
  constexpr const char* data() const noexcept { return view().data(); }
  constexpr const char* c_str() const noexcept {
    if (const auto* sv = std::get_if<std::string_view>(&storage_)) {
      return sv->data() != nullptr ? sv->data() : "";
    }
    if (const auto* s = std::get_if<std::string>(&storage_)) {
      return s->c_str();
    }
    return "";
  }
  constexpr std::size_t size() const noexcept { return view().size(); }
  constexpr bool empty() const noexcept { return view().empty(); }

  std::size_t find(std::string_view needle,
                   std::size_t pos = 0) const noexcept {
    return view().find(needle, pos);
  }

  std::string str() const { return std::string(view()); }

  friend bool operator==(const ErrorDetail& a, const ErrorDetail& b) noexcept {
    return a.view() == b.view();
  }
  friend bool operator==(const ErrorDetail& a, std::string_view b) noexcept {
    return a.view() == b;
  }
  friend bool operator==(std::string_view a, const ErrorDetail& b) noexcept {
    return a == b.view();
  }

  friend std::ostream& operator<<(std::ostream& os, const ErrorDetail& d) {
    return os << d.view();
  }

  friend std::string operator+(const char* lhs, const ErrorDetail& rhs) {
    std::string out(lhs != nullptr ? lhs : "");
    out.append(rhs.view());
    return out;
  }
  friend std::string operator+(const std::string& lhs, const ErrorDetail& rhs) {
    std::string out = lhs;
    out.append(rhs.view());
    return out;
  }
  friend std::string operator+(const ErrorDetail& lhs, const char* rhs) {
    std::string out(lhs.view());
    if (rhs != nullptr) {
      out.append(rhs);
    }
    return out;
  }

 private:
  std::variant<std::string_view, std::string> storage_{std::string_view{}};
};

// A failure with enough context to diagnose it. `artifact` and `file` are
// empty when the failure is not tied to one. `detail` is human-readable and
// never contains credentials. Steady-state bounded-resource refusals use
// static `ErrorDetail` storage and perform zero heap allocations.
struct Error {
  Stage stage;
  ErrorCode code;
  Retryability retryability = Retryability::kPermanent;
  std::string artifact;  // Artifact ID, when one is known.
  std::string file;      // Artifact-relative path or source URL path.
  ErrorDetail detail;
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
