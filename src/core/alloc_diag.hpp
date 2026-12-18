#ifndef METALLM_SRC_CORE_ALLOC_DIAG_HPP_
#define METALLM_SRC_CORE_ALLOC_DIAG_HPP_

#ifdef METALLM_DIAGNOSTICS

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace metallm::diag {

enum class AllocOwner : std::uint8_t {
  kMetallm = 0,
  kFramework = 1,
  kCaller = 2,
  kCount = 3,
};

enum class AllocPhase : std::uint8_t {
  kUnattributed = 0,
  kSubmit = 1,
  kFormatAndEncode = 2,
  kCacheLookup = 3,
  kSchedule = 4,
  kPrefill = 5,
  kDecode = 6,
  kStreamDelivery = 7,
  kCommitOrRollback = 8,
  kOutputRead = 9,
  kOutputRelease = 10,
  kControl = 11,
  kCount = 12,
};

inline constexpr std::size_t kOwnerCount =
    static_cast<std::size_t>(AllocOwner::kCount);
inline constexpr std::size_t kPhaseCount =
    static_cast<std::size_t>(AllocPhase::kCount);
inline constexpr std::size_t kMaxTrackedRequests = 64;
inline constexpr std::uint32_t kSharedBatchRequestId = 0;
inline constexpr std::size_t kMaxSiteFrames = 10;

struct DiagContext {
  AllocOwner owner = AllocOwner::kMetallm;
  AllocPhase phase = AllocPhase::kUnattributed;
  std::uint32_t request_id = kSharedBatchRequestId;
};

struct FirstSiteSnapshot {
  bool captured = false;
  std::size_t bytes = 0;
  std::uint32_t request_id = 0;
  std::size_t depth = 0;
  std::array<void*, kMaxSiteFrames> frames{};
};

struct PhaseBucketSnapshot {
  std::uint64_t alloc_calls = 0;
  std::uint64_t alloc_bytes = 0;
  std::uint64_t device_alloc_calls = 0;
  std::uint64_t device_alloc_bytes = 0;
  FirstSiteSnapshot first_site{};
};

struct RequestBucketSnapshot {
  std::array<std::uint64_t, kOwnerCount> alloc_calls{};
  std::array<std::uint64_t, kOwnerCount> alloc_bytes{};
  std::uint64_t device_alloc_calls = 0;
  std::uint64_t device_alloc_bytes = 0;
  FirstSiteSnapshot first_metallm_site{};
};

struct AllocSnapshot {
  std::array<std::array<PhaseBucketSnapshot, kPhaseCount>, kOwnerCount>
      by_owner_phase{};
  std::array<RequestBucketSnapshot, kMaxTrackedRequests> by_request{};
  std::uint32_t max_request_id = 0;
};

std::string_view owner_name(AllocOwner owner) noexcept;
std::string_view phase_name(AllocPhase phase) noexcept;

void reset_stats() noexcept;
void begin_window() noexcept;
void end_window() noexcept;
bool window_active() noexcept;

std::uint32_t allocate_request_id() noexcept;
DiagContext current_context() noexcept;
void set_current_context(DiagContext ctx) noexcept;

// Called by allocation hooks (operator new / malloc_default_zone). Strictly
// lock-free and never allocates.
void record_host_alloc(std::size_t bytes) noexcept;
void record_device_alloc(std::size_t bytes) noexcept;

// Call ONLY after end_window()!
AllocSnapshot snapshot_stats() noexcept;
std::string symbolize_site(const FirstSiteSnapshot& site);

class ScopedPhase {
 public:
  explicit ScopedPhase(AllocPhase phase) noexcept : prev_(current_context()) {
    DiagContext next = prev_;
    next.owner = AllocOwner::kMetallm;
    next.phase = phase;
    set_current_context(next);
  }
  ScopedPhase(const ScopedPhase&) = delete;
  ScopedPhase& operator=(const ScopedPhase&) = delete;
  ~ScopedPhase() noexcept { set_current_context(prev_); }

 private:
  DiagContext prev_;
};

class ScopedOwner {
 public:
  explicit ScopedOwner(AllocOwner owner) noexcept : prev_(current_context()) {
    DiagContext next = prev_;
    next.owner = owner;
    set_current_context(next);
  }
  ScopedOwner(const ScopedOwner&) = delete;
  ScopedOwner& operator=(const ScopedOwner&) = delete;
  ~ScopedOwner() noexcept { set_current_context(prev_); }

 private:
  DiagContext prev_;
};

class ScopedRequest {
 public:
  explicit ScopedRequest(std::uint32_t request_id, AllocPhase phase) noexcept
      : prev_(current_context()) {
    set_current_context(DiagContext{.owner = AllocOwner::kMetallm,
                                    .phase = phase,
                                    .request_id = request_id});
  }
  ScopedRequest(const ScopedRequest&) = delete;
  ScopedRequest& operator=(const ScopedRequest&) = delete;
  ~ScopedRequest() noexcept { set_current_context(prev_); }

 private:
  DiagContext prev_;
};

class ScopedAttachContext {
 public:
  explicit ScopedAttachContext(DiagContext ctx) noexcept
      : prev_(current_context()) {
    set_current_context(ctx);
  }
  ScopedAttachContext(const ScopedAttachContext&) = delete;
  ScopedAttachContext& operator=(const ScopedAttachContext&) = delete;
  ~ScopedAttachContext() noexcept { set_current_context(prev_); }

 private:
  DiagContext prev_;
};

}  // namespace metallm::diag

#define METALLM_DIAG_CONCAT_IMPL(a, b) a##b
#define METALLM_DIAG_CONCAT(a, b) METALLM_DIAG_CONCAT_IMPL(a, b)
#define METALLM_DIAG_PHASE(phase)                         \
  const ::metallm::diag::ScopedPhase METALLM_DIAG_CONCAT( \
      metallm_diag_phase_, __LINE__)(::metallm::diag::AllocPhase::phase)
#define METALLM_DIAG_OWNER(owner)                         \
  const ::metallm::diag::ScopedOwner METALLM_DIAG_CONCAT( \
      metallm_diag_owner_, __LINE__)(::metallm::diag::AllocOwner::owner)
#define METALLM_DIAG_REQUEST(req_id, phase)                 \
  const ::metallm::diag::ScopedRequest METALLM_DIAG_CONCAT( \
      metallm_diag_req_, __LINE__)((req_id),                \
                                   ::metallm::diag::AllocPhase::phase)
#define METALLM_DIAG_ATTACH(ctx)                                  \
  const ::metallm::diag::ScopedAttachContext METALLM_DIAG_CONCAT( \
      metallm_diag_attach_, __LINE__)(ctx)
#define METALLM_DIAG_DEVICE_ALLOC(bytes) \
  ::metallm::diag::record_device_alloc(bytes)

#else  // !METALLM_DIAGNOSTICS

#define METALLM_DIAG_PHASE(phase) ((void)0)
#define METALLM_DIAG_OWNER(owner) ((void)0)
#define METALLM_DIAG_REQUEST(req_id, phase) ((void)0)
#define METALLM_DIAG_ATTACH(ctx) ((void)0)
#define METALLM_DIAG_DEVICE_ALLOC(bytes) ((void)0)

#endif  // METALLM_DIAGNOSTICS

#endif  // METALLM_SRC_CORE_ALLOC_DIAG_HPP_
