#include "core/alloc_diag.hpp"

#ifdef METALLM_DIAGNOSTICS

#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <sstream>

namespace metallm::diag {

namespace {

struct AtomicFirstSite {
  std::atomic<std::uint8_t> state{0};  // 0=empty, 1=writing, 2=ready.
  std::size_t bytes = 0;
  std::uint32_t request_id = 0;
  std::size_t depth = 0;
  std::array<void*, kMaxSiteFrames> frames{};

  void reset() noexcept {
    state.store(0, std::memory_order_relaxed);
    bytes = 0;
    request_id = 0;
    depth = 0;
    frames.fill(nullptr);
  }

  void try_capture(std::size_t req_bytes, const DiagContext& ctx) noexcept {
    std::uint8_t expected = 0;
    if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                       std::memory_order_relaxed)) {
      return;
    }
    bytes = req_bytes;
    request_id = ctx.request_id;
    const int n = ::backtrace(frames.data(), static_cast<int>(kMaxSiteFrames));
    depth = n > 0 ? static_cast<std::size_t>(n) : 0;
    state.store(2, std::memory_order_release);
  }

  FirstSiteSnapshot snapshot() const noexcept {
    FirstSiteSnapshot out;
    if (state.load(std::memory_order_acquire) == 2) {
      out.captured = true;
      out.bytes = bytes;
      out.request_id = request_id;
      out.depth = depth;
      out.frames = frames;
    }
    return out;
  }
};

struct AtomicPhaseBucket {
  std::atomic<std::uint64_t> alloc_calls{0};
  std::atomic<std::uint64_t> alloc_bytes{0};
  std::atomic<std::uint64_t> device_alloc_calls{0};
  std::atomic<std::uint64_t> device_alloc_bytes{0};
  AtomicFirstSite first_site{};

  void reset() noexcept {
    alloc_calls.store(0, std::memory_order_relaxed);
    alloc_bytes.store(0, std::memory_order_relaxed);
    device_alloc_calls.store(0, std::memory_order_relaxed);
    device_alloc_bytes.store(0, std::memory_order_relaxed);
    first_site.reset();
  }
};

struct AtomicRequestBucket {
  std::array<std::atomic<std::uint64_t>, kOwnerCount> alloc_calls{};
  std::array<std::atomic<std::uint64_t>, kOwnerCount> alloc_bytes{};
  std::atomic<std::uint64_t> device_alloc_calls{0};
  std::atomic<std::uint64_t> device_alloc_bytes{0};
  AtomicFirstSite first_metallm_site{};

  void reset() noexcept {
    for (std::size_t i = 0; i < kOwnerCount; ++i) {
      alloc_calls[i].store(0, std::memory_order_relaxed);
      alloc_bytes[i].store(0, std::memory_order_relaxed);
    }
    device_alloc_calls.store(0, std::memory_order_relaxed);
    device_alloc_bytes.store(0, std::memory_order_relaxed);
    first_metallm_site.reset();
  }
};

struct GlobalDiagState {
  std::atomic<bool> active{false};
  std::atomic<std::uint32_t> next_req_id{1};
  std::array<std::array<AtomicPhaseBucket, kPhaseCount>, kOwnerCount>
      by_owner_phase{};
  std::array<AtomicRequestBucket, kMaxTrackedRequests> by_request{};
};

GlobalDiagState& global_state() noexcept {
  static GlobalDiagState g;
  return g;
}

thread_local DiagContext g_tls_ctx{};
thread_local bool g_in_record = false;

}  // namespace

std::string_view owner_name(AllocOwner owner) noexcept {
  switch (owner) {
    case AllocOwner::kMetallm:
      return "metallm";
    case AllocOwner::kFramework:
      return "framework";
    case AllocOwner::kCaller:
      return "caller";
    case AllocOwner::kCount:
      break;
  }
  return "unknown";
}

std::string_view phase_name(AllocPhase phase) noexcept {
  switch (phase) {
    case AllocPhase::kUnattributed:
      return "unattributed";
    case AllocPhase::kSubmit:
      return "submit";
    case AllocPhase::kFormatAndEncode:
      return "format_and_encode";
    case AllocPhase::kCacheLookup:
      return "cache_lookup";
    case AllocPhase::kSchedule:
      return "schedule";
    case AllocPhase::kPrefill:
      return "prefill";
    case AllocPhase::kDecode:
      return "decode";
    case AllocPhase::kStreamDelivery:
      return "stream_delivery";
    case AllocPhase::kCommitOrRollback:
      return "commit_or_rollback";
    case AllocPhase::kOutputRead:
      return "output_read";
    case AllocPhase::kOutputRelease:
      return "output_release";
    case AllocPhase::kControl:
      return "control";
    case AllocPhase::kCount:
      break;
  }
  return "unknown";
}

void reset_stats() noexcept {
  auto& g = global_state();
  g.active.store(false, std::memory_order_seq_cst);
  g.next_req_id.store(1, std::memory_order_relaxed);
  for (std::size_t o = 0; o < kOwnerCount; ++o) {
    for (std::size_t p = 0; p < kPhaseCount; ++p) {
      g.by_owner_phase[o][p].reset();
    }
  }
  for (std::size_t r = 0; r < kMaxTrackedRequests; ++r) {
    g.by_request[r].reset();
  }
}

void begin_window() noexcept {
  global_state().active.store(true, std::memory_order_seq_cst);
}

void end_window() noexcept {
  global_state().active.store(false, std::memory_order_seq_cst);
}

bool window_active() noexcept {
  return global_state().active.load(std::memory_order_relaxed);
}

std::uint32_t allocate_request_id() noexcept {
  const std::uint32_t id =
      global_state().next_req_id.fetch_add(1, std::memory_order_relaxed);
  return id < kMaxTrackedRequests ? id : kSharedBatchRequestId;
}

DiagContext current_context() noexcept { return g_tls_ctx; }

void set_current_context(DiagContext ctx) noexcept { g_tls_ctx = ctx; }

void record_host_alloc(std::size_t bytes) noexcept {
  auto& g = global_state();
  if (!g.active.load(std::memory_order_relaxed) || g_in_record) {
    return;
  }
  g_in_record = true;
  const DiagContext ctx = g_tls_ctx;
  const std::size_t oi = static_cast<std::size_t>(ctx.owner);
  const std::size_t pi = static_cast<std::size_t>(ctx.phase);
  const std::size_t ri =
      ctx.request_id < kMaxTrackedRequests ? ctx.request_id : 0U;

  auto& pb = g.by_owner_phase[oi][pi];
  pb.alloc_calls.fetch_add(1, std::memory_order_relaxed);
  pb.alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
  pb.first_site.try_capture(bytes, ctx);

  auto& rb = g.by_request[ri];
  rb.alloc_calls[oi].fetch_add(1, std::memory_order_relaxed);
  rb.alloc_bytes[oi].fetch_add(bytes, std::memory_order_relaxed);
  if (ctx.owner == AllocOwner::kMetallm) {
    rb.first_metallm_site.try_capture(bytes, ctx);
  }
  g_in_record = false;
}

void record_device_alloc(std::size_t bytes) noexcept {
  auto& g = global_state();
  if (!g.active.load(std::memory_order_relaxed) || g_in_record) {
    return;
  }
  g_in_record = true;
  const DiagContext ctx = g_tls_ctx;
  const std::size_t oi = static_cast<std::size_t>(ctx.owner);
  const std::size_t pi = static_cast<std::size_t>(ctx.phase);
  const std::size_t ri =
      ctx.request_id < kMaxTrackedRequests ? ctx.request_id : 0U;
  auto& pb = g.by_owner_phase[oi][pi];
  pb.device_alloc_calls.fetch_add(1, std::memory_order_relaxed);
  pb.device_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
  auto& rb = g.by_request[ri];
  rb.device_alloc_calls.fetch_add(1, std::memory_order_relaxed);
  rb.device_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
  g_in_record = false;
}

AllocSnapshot snapshot_stats() noexcept {
  const auto& g = global_state();
  AllocSnapshot out;
  out.max_request_id =
      std::min<std::uint32_t>(g.next_req_id.load(std::memory_order_relaxed),
                              static_cast<std::uint32_t>(kMaxTrackedRequests));
  for (std::size_t o = 0; o < kOwnerCount; ++o) {
    for (std::size_t p = 0; p < kPhaseCount; ++p) {
      const auto& src = g.by_owner_phase[o][p];
      auto& dst = out.by_owner_phase[o][p];
      dst.alloc_calls = src.alloc_calls.load(std::memory_order_relaxed);
      dst.alloc_bytes = src.alloc_bytes.load(std::memory_order_relaxed);
      dst.device_alloc_calls =
          src.device_alloc_calls.load(std::memory_order_relaxed);
      dst.device_alloc_bytes =
          src.device_alloc_bytes.load(std::memory_order_relaxed);
      dst.first_site = src.first_site.snapshot();
    }
  }
  for (std::size_t r = 0; r < kMaxTrackedRequests; ++r) {
    const auto& src = g.by_request[r];
    auto& dst = out.by_request[r];
    for (std::size_t o = 0; o < kOwnerCount; ++o) {
      dst.alloc_calls[o] = src.alloc_calls[o].load(std::memory_order_relaxed);
      dst.alloc_bytes[o] = src.alloc_bytes[o].load(std::memory_order_relaxed);
    }
    dst.device_alloc_calls =
        src.device_alloc_calls.load(std::memory_order_relaxed);
    dst.device_alloc_bytes =
        src.device_alloc_bytes.load(std::memory_order_relaxed);
    dst.first_metallm_site = src.first_metallm_site.snapshot();
  }
  return out;
}

std::string symbolize_site(const FirstSiteSnapshot& site) {
  if (!site.captured || site.depth == 0) {
    return "none";
  }
  std::ostringstream oss;
  oss << site.bytes << "B [";
  bool first = true;
  for (std::size_t i = 0; i < site.depth; ++i) {
    Dl_info info{};
    if (::dladdr(site.frames[i], &info) == 0 || info.dli_sname == nullptr) {
      continue;
    }
    const std::string_view raw(info.dli_sname);
    if (raw.find("record_host_alloc") != std::string_view::npos ||
        raw.find("hooked_") != std::string_view::npos ||
        raw.find("try_capture") != std::string_view::npos) {
      continue;
    }
    if (!first) {
      oss << " <- ";
    }
    first = false;
    int status = 0;
    char* demangled =
        abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
    if (status == 0 && demangled != nullptr) {
      std::string_view name(demangled);
      if (name.size() > 96) {
        name = name.substr(0, 96);
      }
      oss << name;
      std::free(demangled);
    } else {
      oss << raw;
    }
    if (i >= 5) {
      break;
    }
  }
  oss << "]";
  return oss.str();
}

}  // namespace metallm::diag

#endif  // METALLM_DIAGNOSTICS
