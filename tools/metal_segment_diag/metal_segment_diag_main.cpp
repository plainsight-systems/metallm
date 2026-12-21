// Local diagnostic runner for the Metal 4 Qwen3-0.6B embedding lookup and
// layer 0 input RMSNorm segment. Built ONLY under METALLM_DIAGNOSTICS=ON.
//
// Exercises public caller (`InferenceEngine`, `Session`) and public
// backend (`BatchExecutor`) contracts:
//  - Cold configuration (`configure_model`) vs second-process reopen
//    (`load_active_configuration(..., allow_local_rebuild=false)`) vs missing
//    or wrong-variant archive repair (`allow_local_rebuild=true` and
//    reconfiguration).
//  - Standalone and fused submissions, overlap, and budget admission.
//    The optional --trace-leases diagnostic compares leases to Metal bindings.
//  - Bounded BF16 tensor export (`residual.bin`, `normalized.bin`, `meta.json`)
//    sized 1:1 with the reopened plan's `max_in_flight_submissions` and
//    `max_batch_tokens` (zero numerical checks in C++).
//  - Real caller `InferenceEngine` / `Session` lifetime, gated capture
//    cancellation, overlap & backpressure protection, refusal with unconsumed
//    `BatchCompletion` + same-completion retry, and immediate final-owner
//    teardown.
//  - Steady-state allocation, device backing, and command-allocator internal
//    heap probe with four independent positive controls: C (`malloc`/`realloc`
//    interposer), C++ (`operator new`), real counted Metal buffer allocation,
//    and unprimed `MTL4CommandAllocator` first-use heap growth.

#include <Metal/Metal.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "metal/metal_internal.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/acquisition.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace fs = std::filesystem;
namespace diag = metallm::diag;

namespace {

thread_local bool g_in_alloc_hook = false;
std::atomic<std::uint64_t> g_cpp_new_calls{0};
std::atomic<std::uint64_t> g_cpp_new_bytes{0};
std::atomic<std::uint64_t> g_c_interpose_calls{0};
std::atomic<std::uint64_t> g_c_interpose_bytes{0};

}  // namespace

extern "C" __attribute__((visibility("default"))) void
metallm_diag_record_c_alloc(std::size_t bytes) {
  if (!g_in_alloc_hook) {
    g_in_alloc_hook = true;
    if (diag::window_active() &&
        diag::current_context().owner == diag::AllocOwner::kMetallm) {
      g_c_interpose_calls.fetch_add(1, std::memory_order_relaxed);
      g_c_interpose_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    diag::record_host_alloc(bytes);
    g_in_alloc_hook = false;
  }
}

void* operator new(std::size_t sz) {
  const bool top = !g_in_alloc_hook;
  if (top) {
    g_in_alloc_hook = true;
    if (diag::window_active() &&
        diag::current_context().owner == diag::AllocOwner::kMetallm) {
      g_cpp_new_calls.fetch_add(1, std::memory_order_relaxed);
      g_cpp_new_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
    diag::record_host_alloc(sz);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (top) {
    g_in_alloc_hook = false;
  }
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void* operator new[](std::size_t sz) { return ::operator new(sz); }

void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
  const bool top = !g_in_alloc_hook;
  if (top) {
    g_in_alloc_hook = true;
    if (diag::window_active() &&
        diag::current_context().owner == diag::AllocOwner::kMetallm) {
      g_cpp_new_calls.fetch_add(1, std::memory_order_relaxed);
      g_cpp_new_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
    diag::record_host_alloc(sz);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (top) {
    g_in_alloc_hook = false;
  }
  return p;
}

void* operator new[](std::size_t sz, const std::nothrow_t& nt) noexcept {
  return ::operator new(sz, nt);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace metallm;  // NOLINT(google-build-using-namespace)

constexpr auto kBoundedWaitTimeout = std::chrono::seconds(5);

struct Options {
  fs::path store_dir;
  fs::path model_dir;
  fs::path export_dir;
  fs::path wrong_archive_path;
  std::string artifact_id;
  metal::KernelSelectionMode mode = metal::KernelSelectionMode::kFused;
  std::uint32_t max_batch = 64;
  std::uint32_t max_context = 256;
  std::uint32_t max_in_flight = 1;
  std::uint32_t command_slots = 0;
  bool reopen = false;
  bool repair_archive = false;
  bool test_lifetime = false;
  bool test_overlap = false;
  bool test_budget = false;
  bool trace_leases = false;
  bool alloc_probe = false;
  bool engine_prompt_export = false;
  std::string prompt = "Hello";
  std::vector<std::uint32_t> ids;
};

std::vector<std::uint32_t> parse_csv_ids(std::string_view csv) {
  std::vector<std::uint32_t> out;
  std::size_t start = 0;
  while (start < csv.size()) {
    const std::size_t comma = csv.find(',', start);
    const std::string_view tok = comma == std::string_view::npos
                                     ? csv.substr(start)
                                     : csv.substr(start, comma - start);
    if (!tok.empty()) {
      out.push_back(static_cast<std::uint32_t>(std::stoul(std::string(tok))));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  return out;
}

bool parse_args(int argc, char** argv, Options& opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto next_val =
        [&](std::string_view flag) -> std::optional<std::string_view> {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << "\n";
        return std::nullopt;
      }
      return std::string_view(argv[++i]);
    };
    if (arg == "--store") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.store_dir = fs::path(*v);
    } else if (arg == "--model-dir") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.model_dir = fs::path(*v);
    } else if (arg == "--export-dir") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.export_dir = fs::path(*v);
    } else if (arg == "--wrong-archive") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.wrong_archive_path = fs::path(*v);
    } else if (arg == "--artifact-id") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.artifact_id = std::string(*v);
    } else if (arg == "--variant") {
      auto v = next_val(arg);
      if (!v) return false;
      if (*v == "fused") {
        opt.mode = metal::KernelSelectionMode::kFused;
      } else if (*v == "standalone") {
        opt.mode = metal::KernelSelectionMode::kStandalone;
      } else if (*v == "default") {
        opt.mode = metal::KernelSelectionMode::kDefault;
      } else {
        std::cerr << "invalid --variant: " << *v << "\n";
        return false;
      }
    } else if (arg == "--max-batch") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.max_batch = static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--max-context") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.max_context = static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--max-in-flight") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.max_in_flight =
          static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--command-slots") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.command_slots =
          static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--ids") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.ids = parse_csv_ids(*v);
    } else if (arg == "--prompt") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.prompt = std::string(*v);
      opt.engine_prompt_export = true;
    } else if (arg == "--reopen") {
      opt.reopen = true;
    } else if (arg == "--repair-archive") {
      opt.repair_archive = true;
    } else if (arg == "--test-lifetime") {
      opt.test_lifetime = true;
    } else if (arg == "--test-overlap") {
      opt.test_overlap = true;
    } else if (arg == "--test-budget") {
      opt.test_budget = true;
    } else if (arg == "--trace-leases") {
      opt.trace_leases = true;
    } else if (arg == "--alloc-probe") {
      opt.alloc_probe = true;
    } else {
      std::cerr << "unknown argument: " << arg << "\n";
      return false;
    }
  }
  if (opt.store_dir.empty()) {
    std::cerr << "--store is required\n";
    return false;
  }
  return true;
}

// Live capture slot sized 1:1 with the planned `max_in_flight_submissions`
// (reconciled with `compute_shape_costs_from_program()`). Tool-only retained
// exports for sequential MLX-LM file dumps are kept explicitly separate.
struct CaptureSlot {
  std::vector<std::byte> residual;
  std::vector<std::byte> normalized;
  std::uint64_t submission_id = 0;
  std::uint32_t token_count = 0;
  std::uint32_t hidden_size = 0;
  std::size_t captured_bytes = 0;
  metal::KernelSelectionMode resolved_mode =
      metal::KernelSelectionMode::kDefault;
  bool complete = false;
  bool overflow = false;
};

struct CaptureState {
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<CaptureSlot> slots;
  std::uint64_t next_slot_cursor = 0;
  bool record_bytes = true;

  // Optional gate pausing `gate_target_ordinal` inside `on_capture` AFTER GPU
  // completion and BEFORE completion publication, with a bounded wait.
  bool gate_enabled = false;
  std::uint64_t gate_target_ordinal = 0;
  bool gate_entered = false;
  bool gate_released = false;
  bool gate_timed_out = false;

  struct InitSpec {
    std::size_t slot_count = 0;
    std::size_t max_bytes_per_tensor = 0;
  };

  void init(const InitSpec& spec) {
    const std::scoped_lock lock(mutex);
    slots.clear();
    slots.resize(spec.slot_count);
    for (CaptureSlot& s : slots) {
      s.residual.resize(spec.max_bytes_per_tensor);
      s.normalized.resize(spec.max_bytes_per_tensor);
    }
    next_slot_cursor = 0;
    gate_enabled = false;
    gate_entered = false;
    gate_released = false;
    gate_timed_out = false;
  }

  void reset_captures() {
    const std::scoped_lock lock(mutex);
    next_slot_cursor = 0;
    for (CaptureSlot& s : slots) {
      s.submission_id = 0;
      s.token_count = 0;
      s.hidden_size = 0;
      s.captured_bytes = 0;
      s.complete = false;
      s.overflow = false;
    }
    gate_enabled = false;
    gate_entered = false;
    gate_released = false;
    gate_timed_out = false;
  }

  void arm_gate(std::uint64_t target_ordinal) {
    const std::scoped_lock lock(mutex);
    gate_enabled = true;
    gate_target_ordinal = target_ordinal;
    gate_entered = false;
    gate_released = false;
    gate_timed_out = false;
  }

  bool wait_until_gate_entered() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, kBoundedWaitTimeout,
                       [&]() noexcept { return gate_entered; });
  }

  // Always notify while holding `mutex` so callers cannot destroy `this` before
  // `notify_all()` finishes.
  void release_gate() {
    const std::scoped_lock lock(mutex);
    gate_released = true;
    cv.notify_all();
  }

  const CaptureSlot* find_by_submission_id(std::uint64_t sub_id) {
    const std::scoped_lock lock(mutex);
    for (const CaptureSlot& s : slots) {
      if (s.complete && s.submission_id == sub_id) {
        return &s;
      }
    }
    return nullptr;
  }

  const CaptureSlot* latest_complete() {
    const std::scoped_lock lock(mutex);
    for (std::size_t i = slots.size(); i > 0; --i) {
      const CaptureSlot& s = slots[i - 1U];
      if (s.complete) {
        return &s;
      }
    }
    return nullptr;
  }

  static void on_capture(void* ctx,
                         const metal::SegmentCaptureView& view) noexcept {
    auto* self = static_cast<CaptureState*>(ctx);
    std::uint64_t ordinal = 0;
    bool should_gate = false;
    bool do_record = false;
    CaptureSlot* target_slot = nullptr;

    {
      const std::scoped_lock lock(self->mutex);
      ordinal = self->next_slot_cursor++;
      do_record = self->record_bytes;
      should_gate =
          self->gate_enabled && (ordinal == self->gate_target_ordinal);
      if (!self->slots.empty()) {
        target_slot = &self->slots[ordinal % self->slots.size()];
      }
    }

    if (should_gate) {
      std::unique_lock lock(self->mutex);
      self->gate_entered = true;
      self->cv.notify_all();
      const bool released =
          self->cv.wait_for(lock, kBoundedWaitTimeout,
                            [&]() noexcept { return self->gate_released; });
      if (!released) {
        self->gate_timed_out = true;
      }
    }

    if (target_slot == nullptr) {
      return;
    }

    // Read the live Metal output views AFTER any gate release so concurrent
    // overlap tests genuinely detect whether another submission clobbered live
    // GPU output buffers.
    const auto elems =
        internal::checked_mul(static_cast<std::uint64_t>(view.token_count),
                              static_cast<std::uint64_t>(view.hidden_size));
    const auto expected_u64 =
        elems ? internal::checked_mul(*elems, 2ULL) : std::nullopt;

    const std::scoped_lock lock(self->mutex);
    target_slot->submission_id = view.submission_id;
    target_slot->token_count = view.token_count;
    target_slot->hidden_size = view.hidden_size;
    target_slot->resolved_mode = view.resolved_mode;
    target_slot->captured_bytes = 0;
    target_slot->complete = false;
    target_slot->overflow = false;

    if (!expected_u64 || view.residual_bf16.size() != *expected_u64 ||
        view.normalized_bf16.size() != *expected_u64) {
      target_slot->overflow = true;
      return;
    }
    const auto expected_bytes = static_cast<std::size_t>(*expected_u64);
    if (!do_record) {
      target_slot->captured_bytes = expected_bytes;
      target_slot->complete = true;
      return;
    }
    if (expected_bytes > target_slot->residual.size() ||
        expected_bytes > target_slot->normalized.size()) {
      target_slot->overflow = true;
      return;
    }
    std::memcpy(target_slot->residual.data(), view.residual_bf16.data(),
                expected_bytes);
    std::memcpy(target_slot->normalized.data(), view.normalized_bf16.data(),
                expected_bytes);
    target_slot->captured_bytes = expected_bytes;
    target_slot->complete = true;
  }
};

struct GateReleaseGuard {
  CaptureState& state;
  explicit GateReleaseGuard(CaptureState& s) noexcept : state(s) {}
  ~GateReleaseGuard() noexcept { state.release_gate(); }
  GateReleaseGuard(const GateReleaseGuard&) = delete;
  GateReleaseGuard& operator=(const GateReleaseGuard&) = delete;
};

// Public `BatchExecutor` wrapper receiving genuine coordinator submissions
// (with genuine `scratch_leases` and `BatchCompletion` handles) and forwarding
// them to `MetalBatchExecutor`. Zero heap allocation inside `submit_batch()`.
class SegmentObserverExecutor final : public inference::BatchExecutor {
 public:
  enum class RefusalProbe : std::uint8_t {
    kNone,
    kInvalidToken,
    kMissingLease,
    kDuplicateLease,
  };

  struct LeaseRecord {
    std::uint64_t submission_id = 0;
    std::uint32_t output_slot = UINT32_MAX;
    std::uint32_t staging_slot = UINT32_MAX;
    std::array<std::uint32_t, 2> output_ids{UINT32_MAX, UINT32_MAX};
    std::uint32_t output_count = 0;
    std::array<std::uint32_t, 2> staging_ids{UINT32_MAX, UINT32_MAX};
    std::uint32_t staging_count = 0;
  };

  explicit SegmentObserverExecutor(
      std::shared_ptr<const inference::BatchExecutor> inner,
      std::uint32_t vocab_size,
      const runtime::PreparedModel* fallback_prepared = nullptr)
      : inner_(std::move(inner)),
        bad_id_buf_{vocab_size},
        fallback_prepared_(fallback_prepared) {
    if (fallback_prepared_ != nullptr) {
      for (const runtime::ScratchPlacement& p :
           fallback_prepared_->plan().scratch_layout().placements) {
        if (p.target == runtime::ExecutionTarget::kMetal &&
            p.phase == runtime::ExecutionPhase::kPrefill && p.slot_index == 0 &&
            (p.role == runtime::ScratchBufferRole::kOutputHandoff ||
             p.role == runtime::ScratchBufferRole::kStaging) &&
            fallback_lease_count_ < fallback_leases_.size()) {
          fallback_leases_[fallback_lease_count_++] =
              inference::BatchScratchLease{
                  .buffer_id = p.buffer_id,
                  .arena_id = p.arena_id,
                  .offset = p.offset,
                  .size_bytes = p.size_bytes,
                  .phase = p.phase,
                  .target = p.target,
                  .role = p.role,
                  .slot_index = p.slot_index,
              };
        }
      }
    }
  }

  inference::BatchCapabilities capabilities() const noexcept override {
    return inner_->capabilities();
  }

  void clear_state() {
    const std::scoped_lock lock(mutex_);
    override_head_ = 0;
    override_tail_ = 0;
    override_count_ = 0;
    override_sub_id_count_ = 0;
    refusal_probe_ = RefusalProbe::kNone;
    refusal_probe_passed_ = false;
    last_refusal_seen_ = false;
    last_refusal_code_ = ErrorCode::kInvalidArgument;
    last_refusal_preserved_completion_ = false;
    accepted_count_ = 0;
    lease_record_count_ = 0;
  }

  void push_override_ids(std::span<const std::uint32_t> ids) {
    const std::scoped_lock lock(mutex_);
    if (override_count_ < override_queue_.size()) {
      override_queue_[override_tail_] = ids;
      override_tail_ = (override_tail_ + 1U) % override_queue_.size();
      ++override_count_;
    }
  }

  void arm_refusal_probe(RefusalProbe probe) {
    const std::scoped_lock lock(mutex_);
    refusal_probe_ = probe;
    refusal_probe_passed_ = false;
  }

  bool refusal_probe_passed() const {
    const std::scoped_lock lock(mutex_);
    return refusal_probe_passed_;
  }

  bool last_refusal_preserved_completion(ErrorCode* code_out = nullptr) const {
    const std::scoped_lock lock(mutex_);
    if (code_out != nullptr) {
      *code_out = last_refusal_code_;
    }
    return last_refusal_seen_ && last_refusal_preserved_completion_;
  }

  bool wait_until_accepted(std::uint64_t target_count) const {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, kBoundedWaitTimeout, [&]() noexcept {
      return accepted_count_ >= target_count;
    });
  }

  std::uint64_t override_submission_id(std::size_t idx) const {
    const std::scoped_lock lock(mutex_);
    return idx < override_sub_id_count_ ? override_sub_ids_[idx] : 0ULL;
  }

  std::vector<LeaseRecord> lease_records() const {
    const std::scoped_lock lock(mutex_);
    const std::size_t cap = lease_records_.size();
    const std::size_t count = std::min(lease_record_count_, cap);
    const std::size_t start =
        lease_record_count_ > cap ? (lease_record_count_ - cap) : 0U;
    std::vector<LeaseRecord> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      out.push_back(lease_records_[(start + i) % cap]);
    }
    return out;
  }

  Result<void> submit_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const noexcept override {
    std::span<const std::uint32_t> override_ids;
    bool has_override = false;
    RefusalProbe probe = RefusalProbe::kNone;
    {
      const std::scoped_lock lock(mutex_);
      if (override_count_ > 0) {
        override_ids = override_queue_[override_head_];
        override_head_ = (override_head_ + 1U) % override_queue_.size();
        --override_count_;
        has_override = true;
        if (override_sub_id_count_ < override_sub_ids_.size()) {
          override_sub_ids_[override_sub_id_count_++] =
              submission.submission_id;
        }
      }
      if (refusal_probe_ != RefusalProbe::kNone) {
        probe = refusal_probe_;
        refusal_probe_ = RefusalProbe::kNone;
      }
    }

    // Build effective valid submission on the stack (zero heap allocation).
    inference::BatchSubmission effective_sub = submission;
    if (effective_sub.prepared_model == nullptr &&
        fallback_prepared_ != nullptr) {
      effective_sub.prepared_model = fallback_prepared_;
      if (fallback_lease_count_ > 0) {
        effective_sub.scratch_leases =
            std::span<const inference::BatchScratchLease>(
                fallback_leases_.data(), fallback_lease_count_);
      }
    }
    inference::BatchRow effective_row{};
    if (has_override && !submission.rows.empty()) {
      effective_row = submission.rows[0];
      effective_row.input_tokens = override_ids;
      effective_row.valid_tokens =
          static_cast<std::uint32_t>(override_ids.size());
      effective_row.padded_tokens = effective_row.valid_tokens;
      effective_sub.rows =
          std::span<const inference::BatchRow>(&effective_row, 1U);
      effective_sub.total_valid_tokens = effective_row.valid_tokens;
      effective_sub.total_padded_tokens = effective_row.padded_tokens;
    }

    // Optional refusal-and-same-completion-retry probe on a genuine coordinator
    // submission and completion handle.
    if (probe != RefusalProbe::kNone) {
      inference::BatchSubmission bad_sub = effective_sub;
      inference::BatchRow bad_row{};
      std::array<inference::BatchScratchLease, 4> dup_leases{};
      if (probe == RefusalProbe::kInvalidToken && !effective_sub.rows.empty()) {
        bad_row = effective_sub.rows[0];
        bad_row.input_tokens = bad_id_buf_;
        bad_row.valid_tokens = 1;
        bad_row.padded_tokens = 1;
        bad_sub.rows = std::span<const inference::BatchRow>(&bad_row, 1U);
        bad_sub.total_valid_tokens = 1;
        bad_sub.total_padded_tokens = 1;
      } else if (probe == RefusalProbe::kMissingLease) {
        bad_sub.scratch_leases = {};
      } else if (probe == RefusalProbe::kDuplicateLease &&
                 !effective_sub.scratch_leases.empty()) {
        const std::size_t n =
            std::min(dup_leases.size(), effective_sub.scratch_leases.size());
        for (std::size_t i = 0; i < n; ++i) {
          dup_leases[i] = effective_sub.scratch_leases[0];
        }
        bad_sub.scratch_leases =
            std::span<const inference::BatchScratchLease>(dup_leases.data(), n);
      }

      auto bad_res = inner_->submit_batch(bad_sub, std::move(completion));
      // NOLINTNEXTLINE(bugprone-use-after-move)
      const bool preserved = static_cast<bool>(completion);
      const bool ok_refusal =
          !bad_res && bad_res.error().code == ErrorCode::kInvalidArgument &&
          preserved;
      {
        const std::scoped_lock lock(mutex_);
        refusal_probe_passed_ = ok_refusal;
        last_refusal_seen_ = !bad_res;
        if (!bad_res) {
          last_refusal_code_ = bad_res.error().code;
        }
        last_refusal_preserved_completion_ = preserved;
      }
      if (!preserved) {
        return internal::fail_static(
            Stage::kInference, ErrorCode::kInconsistent,
            "refused Metal submission unexpectedly consumed BatchCompletion",
            Retryability::kPermanent);
      }
      if (!ok_refusal) {
        return internal::fail_static(
            Stage::kInference, ErrorCode::kInconsistent,
            "refusal probe did not return expected kInvalidArgument",
            Retryability::kPermanent);
      }
      // Retry using the EXACT SAME unconsumed coordinator `completion`!
    }

    // Record the genuine coordinator `scratch_leases` before forwarding.
    LeaseRecord rec{};
    rec.submission_id = effective_sub.submission_id;
    for (const inference::BatchScratchLease& l : effective_sub.scratch_leases) {
      if (l.target != runtime::ExecutionTarget::kMetal) {
        continue;
      }
      if (l.role == runtime::ScratchBufferRole::kOutputHandoff) {
        rec.output_slot = l.slot_index;
        if (rec.output_count < rec.output_ids.size()) {
          rec.output_ids[rec.output_count++] = l.buffer_id;
        }
      } else if (l.role == runtime::ScratchBufferRole::kStaging) {
        rec.staging_slot = l.slot_index;
        if (rec.staging_count < rec.staging_ids.size()) {
          rec.staging_ids[rec.staging_count++] = l.buffer_id;
        }
      }
    }

    // NOLINTNEXTLINE(bugprone-use-after-move)
    auto res = inner_->submit_batch(effective_sub, std::move(completion));
    if (!res) {
      // NOLINTNEXTLINE(bugprone-use-after-move)
      const bool preserved = static_cast<bool>(completion);
      const std::scoped_lock lock(mutex_);
      last_refusal_seen_ = true;
      last_refusal_code_ = res.error().code;
      last_refusal_preserved_completion_ = preserved;
      return res;
    }

    {
      const std::scoped_lock lock(mutex_);
      lease_records_[lease_record_count_ % lease_records_.size()] = rec;
      ++lease_record_count_;
      ++accepted_count_;
      cv_.notify_all();
    }
    return {};
  }

 private:
  std::shared_ptr<const inference::BatchExecutor> inner_;
  std::array<std::uint32_t, 1> bad_id_buf_{0};
  const runtime::PreparedModel* fallback_prepared_ = nullptr;
  std::array<inference::BatchScratchLease, 8> fallback_leases_{};
  std::size_t fallback_lease_count_ = 0;

  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable std::array<std::span<const std::uint32_t>, 4> override_queue_{};
  mutable std::size_t override_head_ = 0;
  mutable std::size_t override_tail_ = 0;
  mutable std::size_t override_count_ = 0;
  mutable std::array<std::uint64_t, 8> override_sub_ids_{};
  mutable std::size_t override_sub_id_count_ = 0;
  mutable RefusalProbe refusal_probe_ = RefusalProbe::kNone;
  mutable bool refusal_probe_passed_ = false;
  mutable bool last_refusal_seen_ = false;
  mutable ErrorCode last_refusal_code_ = ErrorCode::kInvalidArgument;
  mutable bool last_refusal_preserved_completion_ = false;
  mutable std::uint64_t accepted_count_ = 0;
  mutable std::array<LeaseRecord, 64> lease_records_{};
  mutable std::size_t lease_record_count_ = 0;
};

bool write_binary(const fs::path& path, std::span<const std::byte> data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  return out.good();
}

bool export_capture_slot(const fs::path& export_dir, const CaptureSlot& cap,
                         std::span<const std::uint32_t> ids,
                         std::string_view plan_id,
                         const std::vector<std::string>& program_assets) {
  if (!cap.complete || cap.overflow) {
    std::cerr << "refusing export: capture incomplete or overflowed "
                 "(complete="
              << cap.complete << " overflow=" << cap.overflow << ")\n";
    return false;
  }
  if (cap.token_count != ids.size()) {
    std::cerr << "refusing export: captured token_count (" << cap.token_count
              << ") != input ids count (" << ids.size() << ")\n";
    return false;
  }
  const auto elems =
      internal::checked_mul(static_cast<std::uint64_t>(cap.token_count),
                            static_cast<std::uint64_t>(cap.hidden_size));
  const auto expected_u64 =
      elems ? internal::checked_mul(*elems, 2ULL) : std::nullopt;
  if (!expected_u64 || cap.captured_bytes != *expected_u64 ||
      cap.captured_bytes > cap.residual.size() ||
      cap.captured_bytes > cap.normalized.size()) {
    std::cerr << "refusing export: checked byte length mismatch ("
              << cap.captured_bytes << " vs allocated " << cap.residual.size()
              << ")\n";
    return false;
  }

  std::error_code ec;
  fs::create_directories(export_dir, ec);
  if (ec) {
    std::cerr << "failed to create export dir: " << export_dir << "\n";
    return false;
  }
  if (!write_binary(export_dir / "residual.bin",
                    std::span<const std::byte>(cap.residual.data(),
                                               cap.captured_bytes)) ||
      !write_binary(export_dir / "normalized.bin",
                    std::span<const std::byte>(cap.normalized.data(),
                                               cap.captured_bytes))) {
    std::cerr << "failed to write binary exports\n";
    return false;
  }
  std::ofstream meta(export_dir / "meta.json", std::ios::trunc);
  if (!meta) {
    return false;
  }
  meta << "{\n";
  meta << "  \"token_count\": " << cap.token_count << ",\n";
  meta << "  \"hidden_size\": " << cap.hidden_size << ",\n";
  meta << "  \"resolved_mode\": \""
       << metal::kernel_selection_mode_name(cap.resolved_mode) << "\",\n";
  meta << "  \"plan_id\": \"" << plan_id << "\",\n";
  meta << "  \"program_assets\": [";
  for (std::size_t i = 0; i < program_assets.size(); ++i) {
    if (i > 0) meta << ", ";
    meta << "\"" << program_assets[i] << "\"";
  }
  meta << "],\n";
  meta << "  \"token_ids\": [";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i > 0) meta << ", ";
    meta << ids[i];
  }
  meta << "]\n";
  meta << "}\n";
  return meta.good();
}

Result<models::ArtifactHandle> open_or_acquire_model(
    const models::ModelStore& store, const fs::path& model_dir,
    const std::string& artifact_id, bool reopen) {
  if (!artifact_id.empty()) {
    return store.open_artifact(models::ArtifactId{.hex = artifact_id});
  }
  if (!reopen && !model_dir.empty()) {
    models::AcquisitionService acq(store, nullptr, models::Credentials{},
                                   models::AcquisitionLimits{});
    models::ArtifactRequest req;
    req.source = models::LocalSource{.root = model_dir, .paths = {}};
    const std::stop_source stop;
    auto plan = acq.resolve(req, nullptr, stop.get_token());
    if (!plan) {
      return std::unexpected(plan.error());
    }
    return acq.acquire(*plan, nullptr, stop.get_token());
  }
  auto existing = store.list();
  if (!existing) {
    return std::unexpected(existing.error());
  }
  if (!existing->empty()) {
    return store.open_artifact(existing->front());
  }
  Error err;
  err.stage = reopen ? Stage::kStore : Stage::kConfiguration;
  err.code = reopen ? ErrorCode::kNotFound : ErrorCode::kInvalidArgument;
  err.retryability = Retryability::kPermanent;
  err.detail = reopen ? "store has no published artifact to reopen"
                      : "--model-dir is required for cold acquisition";
  return std::unexpected(std::move(err));
}

bool run_budget_scaling_check(
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const tokenizer::TokenizerResourceRequirements& tok_resources,
    const Options& opt) {
  struct BudgetCase {
    std::uint32_t batch_toks = 64;
    std::uint32_t in_flight = 1;
    std::uint32_t cmd_slots = 2;
    std::uint64_t metal_budget_override = 0;
    bool expect_ineligible = false;
  };
  auto assess_case =
      [&](const BudgetCase& c) -> std::optional<runtime::MemoryEstimate> {
    metal::MetalExecutionOptions eo;
    eo.selection_mode = opt.mode;
    eo.max_in_flight_submissions = c.in_flight;
    eo.command_slots = c.cmd_slots;
    eo.diagnostic_segment =
        metal::DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm;
    runtime::ExecutionRegistry reg;
    reg.add(metal::make_metal_execution(eo));
    runtime::WorkloadSettings ws;
    ws.worker_limit = c.in_flight;
    ws.reserved_sessions = std::max<std::uint32_t>(1U, c.in_flight);
    ws.max_batch_tokens = c.batch_toks;
    ws.max_context_tokens = opt.max_context;
    ws.cache_budget_bytes = 256ULL << 20U;
    ws.ane_prefill = runtime::AnePrefillPolicy::kDisabled;
    ws.diagnostic_mode = true;
    const std::uint64_t metal_budget = c.metal_budget_override > 0
                                           ? c.metal_budget_override
                                           : dev.recommended_max_working_set;
    runtime::ReservationLedger ledger(dev.unified_memory_bytes, metal_budget);
    const runtime::Assessment a =
        runtime::assess(resolved, dev, reg, ws, ledger, tok_resources);
    if (c.expect_ineligible) {
      if (a.status != runtime::Assessment::Status::kIneligible ||
          a.plan.has_value() ||
          !std::ranges::contains(a.reasons, ErrorCode::kResourceExhausted,
                                 &runtime::AssessmentReason::code)) {
        std::cerr << "test_budget: expected resource exhaustion below peak\n";
        return std::nullopt;
      }
      return runtime::MemoryEstimate{};
    }
    if (a.status != runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      std::cerr << "test_budget case(b=" << c.batch_toks
                << ",if=" << c.in_flight << ",s=" << c.cmd_slots
                << ") assess status=" << static_cast<int>(a.status)
                << (a.reasons.empty() ? ""
                                      : (" reason=" + a.reasons[0].message))
                << "\n";
      return std::nullopt;
    }
    auto res = ledger.reserve(*a.plan);
    if (!res || res->steady_bytes() != a.plan->estimate().steady_bytes() ||
        res->metal_steady_bytes() != a.plan->estimate().metal_steady_bytes) {
      std::cerr << "test_budget case(b=" << c.batch_toks
                << ",if=" << c.in_flight << ",s=" << c.cmd_slots
                << ") reserve failed: "
                << (res ? "size mismatch"
                        : std::string(res.error().detail.view()))
                << "\n";
      return std::nullopt;
    }
    return a.plan->estimate();
  };

  const auto est_b64_if1_s2 =
      assess_case(BudgetCase{.batch_toks = 64, .in_flight = 1, .cmd_slots = 2});
  const auto est_b64_if1_s4 =
      assess_case(BudgetCase{.batch_toks = 64, .in_flight = 1, .cmd_slots = 4});
  const auto est_b128_if1_s2 = assess_case(
      BudgetCase{.batch_toks = 128, .in_flight = 1, .cmd_slots = 2});
  const auto est_b64_if2_s4 =
      assess_case(BudgetCase{.batch_toks = 64, .in_flight = 2, .cmd_slots = 4});
  if (!est_b64_if1_s2 || !est_b64_if1_s4 || !est_b128_if1_s2 ||
      !est_b64_if2_s4) {
    std::cerr << "test_budget: failed to assess/reserve scaling cases\n";
    return false;
  }
  if (est_b128_if1_s2->scratch_bytes <= est_b64_if1_s2->scratch_bytes ||
      est_b128_if1_s2->metal_steady_bytes <=
          est_b64_if1_s2->metal_steady_bytes ||
      est_b128_if1_s2->host_overhead_bytes <=
          est_b64_if1_s2->host_overhead_bytes ||
      est_b64_if2_s4->scratch_bytes <= est_b64_if1_s2->scratch_bytes ||
      est_b64_if2_s4->metal_steady_bytes <=
          est_b64_if1_s2->metal_steady_bytes ||
      est_b64_if2_s4->host_overhead_bytes <=
          est_b64_if1_s2->host_overhead_bytes ||
      est_b64_if1_s4->metal_steady_bytes <=
          est_b64_if1_s2->metal_steady_bytes) {
    std::cerr << "test_budget: estimates did not scale with batch size, "
                 "in-flight capacity or command slots\n";
    return false;
  }

  // A reservation must fit at the reported Metal peak and fail one byte below.
  for (auto c :
       {BudgetCase{.cmd_slots = 2,
                   .metal_budget_override = est_b64_if1_s2->metal_peak_bytes},
        BudgetCase{
            .cmd_slots = 4,
            .metal_budget_override = est_b64_if1_s4->metal_peak_bytes}}) {
    if (!assess_case(c)) {
      return false;
    }
    --c.metal_budget_override;
    c.expect_ineligible = true;
    if (!assess_case(c)) {
      return false;
    }
  }

  const std::uint64_t cmd_slot_delta =
      est_b64_if1_s4->metal_steady_bytes - est_b64_if1_s2->metal_steady_bytes;
  std::cout << "budget_scaling: PASS"
            << " b64_if1_s2(scratch=" << est_b64_if1_s2->scratch_bytes
            << ",metal_steady=" << est_b64_if1_s2->metal_steady_bytes
            << ",host=" << est_b64_if1_s2->host_overhead_bytes << ")"
            << " b64_if1_s4(metal_steady=" << est_b64_if1_s4->metal_steady_bytes
            << ",cmd_slot_delta=" << cmd_slot_delta << ")"
            << " b128_if1_s2(scratch=" << est_b128_if1_s2->scratch_bytes
            << ",metal_steady=" << est_b128_if1_s2->metal_steady_bytes
            << ",host=" << est_b128_if1_s2->host_overhead_bytes << ")"
            << " b64_if2_s4(scratch=" << est_b64_if2_s4->scratch_bytes
            << ",metal_steady=" << est_b64_if2_s4->metal_steady_bytes
            << ",host=" << est_b64_if2_s4->host_overhead_bytes << ")"
            << " exact_peak_reservation=PASS tight_budget_refusal=PASS\n";
  return true;
}

std::uint64_t sum_u64(const std::vector<std::uint64_t>& vals) {
  std::uint64_t total = 0;
  for (std::uint64_t v : vals) {
    total += v;
  }
  return total;
}

bool verify_lease_trace_matches(const SegmentObserverExecutor& observer,
                                const inference::BatchExecutor& executor) {
  const auto leased = observer.lease_records();
  const auto bound = metal::detail::query_metal_executor_bound_leases(executor);
  if (leased.empty() || bound.size() < leased.size()) {
    std::cerr << "lease_trace: missing records (leased=" << leased.size()
              << " bound=" << bound.size() << ")\n";
    return false;
  }
  for (std::size_t i = 0; i < leased.size(); ++i) {
    const auto& l = leased[i];
    const auto entry =
        std::ranges::find(bound, l.submission_id,
                          &metal::detail::BoundLeaseTraceEntry::submission_id);
    if (entry == bound.end()) {
      std::cerr << "lease_trace: missing submission " << l.submission_id
                << "\n";
      return false;
    }
    const auto& b = *entry;
    auto contains = [](std::span<const std::uint32_t> ids, std::uint32_t id) {
      return std::ranges::find(ids, id) != ids.end();
    };
    const std::span<const std::uint32_t> out_span(l.output_ids.data(),
                                                  l.output_count);
    const std::span<const std::uint32_t> stg_span(l.staging_ids.data(),
                                                  l.staging_count);
    const bool match = contains(out_span, b.residual_buffer_id) &&
                       contains(out_span, b.norm_out_buffer_id) &&
                       contains(stg_span, b.params_buffer_id) &&
                       contains(stg_span, b.token_ids_buffer_id);
    std::cout << "lease_trace[" << i << "]: sub=" << b.submission_id
              << " cmd_slot=" << b.command_slot
              << " leased_out(slot=" << l.output_slot
              << ",ids=" << l.output_ids[0] << "," << l.output_ids[1] << ")"
              << " bound_out(pair=" << b.output_pair
              << ",ids=" << b.residual_buffer_id << "," << b.norm_out_buffer_id
              << ")"
              << " leased_stg(slot=" << l.staging_slot
              << ",ids=" << l.staging_ids[0] << "," << l.staging_ids[1] << ")"
              << " bound_stg(pair=" << b.staging_pair
              << ",ids=" << b.params_buffer_id << "," << b.token_ids_buffer_id
              << ")"
              << " match=" << (match ? "YES" : "NO") << "\n";
    if (!match) {
      return false;
    }
  }
  return true;
}

struct AllocProbeContext {
  const Options& opt;
  const models::ResolvedModel& resolved;
  const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok;
  const std::shared_ptr<const runtime::PreparedModel>& prepared;
  const std::shared_ptr<const inference::BatchExecutor>& batch_exec;
  const std::shared_ptr<SegmentObserverExecutor>& observer_a;
  const std::shared_ptr<inference::InferenceEngine>& engine;
  CaptureState& capture;
  std::uint32_t plan_max_batch = 64;
};

int run_alloc_probe(const AllocProbeContext& ctx) {
  const Options& opt = ctx.opt;
  const models::ResolvedModel& resolved = ctx.resolved;
  const auto& prepared_tok = ctx.prepared_tok;
  const auto& prepared = ctx.prepared;
  const auto& batch_exec = ctx.batch_exec;
  const auto& observer_a = ctx.observer_a;
  const auto& engine = ctx.engine;
  CaptureState& capture = ctx.capture;
  const std::uint32_t plan_max_batch = ctx.plan_max_batch;
  inference::GenerationOptions default_gen_opts;
  default_gen_opts.max_output_tokens = 16;

  auto* mtl_dev = MTL::CreateSystemDefaultDevice();
  if (mtl_dev == nullptr) {
    std::cerr << "alloc_probe: no Metal device\n";
    return 1;
  }

  // Positive control 1: C `malloc` + `realloc` via interposer (exit 2 if
  // `DYLD_INSERT_LIBRARIES` was omitted).
  {
    diag::reset_stats();
    g_c_interpose_calls.store(0, std::memory_order_relaxed);
    g_c_interpose_bytes.store(0, std::memory_order_relaxed);
    diag::begin_window();
    {
      METALLM_DIAG_PHASE(kControl);
      void* volatile raw = std::malloc(64);
      if (raw != nullptr) {
        void* volatile grown = std::realloc(raw, 192);
        if (grown != nullptr) {
          std::free(grown);
        } else {
          std::free(raw);
        }
      }
    }
    diag::end_window();
    const std::uint64_t c_calls =
        g_c_interpose_calls.load(std::memory_order_relaxed);
    const std::uint64_t c_bytes =
        g_c_interpose_bytes.load(std::memory_order_relaxed);
    if (c_calls < 2 || c_bytes < 256) {
      mtl_dev->release();
      std::cerr << "alloc_probe: C INTERPOSER POSITIVE CONTROL FAILED "
                   "(c_calls="
                << c_calls << ", c_bytes=" << c_bytes
                << "; run with DYLD_INSERT_LIBRARIES="
                   "libmetallm_alloc_interpose.dylib)\n";
      return 2;
    }
    std::cout << "alloc_probe: control_c_interpose calls=" << c_calls
              << " bytes=" << c_bytes << " PASS\n";
  }

  // Positive control 2: C++ `operator new`.
  {
    diag::reset_stats();
    g_cpp_new_calls.store(0, std::memory_order_relaxed);
    g_cpp_new_bytes.store(0, std::memory_order_relaxed);
    diag::begin_window();
    {
      METALLM_DIAG_PHASE(kControl);
      volatile auto* probe = new char[128];
      probe[0] = 1;
      delete[] probe;
    }
    diag::end_window();
    const std::uint64_t n_calls =
        g_cpp_new_calls.load(std::memory_order_relaxed);
    const std::uint64_t n_bytes =
        g_cpp_new_bytes.load(std::memory_order_relaxed);
    if (n_calls < 1 || n_bytes < 128) {
      mtl_dev->release();
      std::cerr << "alloc_probe: C++ NEW POSITIVE CONTROL FAILED\n";
      return 2;
    }
    std::cout << "alloc_probe: control_cpp_new calls=" << n_calls
              << " bytes=" << n_bytes << " PASS\n";
  }

  // Positive control 3: real counted Metal backing request + release.
  {
    diag::reset_stats();
    diag::begin_window();
    {
      METALLM_DIAG_PHASE(kControl);
      auto tmp_buf = metal::detail::alloc_mtl_buffer(
          *mtl_dev, 4096ULL, MTL::ResourceStorageModeShared);
      if (!tmp_buf) {
        diag::end_window();
        mtl_dev->release();
        std::cerr << "alloc_probe: device control buffer alloc failed\n";
        return 2;
      }
      tmp_buf.reset();
    }
    diag::end_window();
    const diag::AllocSnapshot snap = diag::snapshot_stats();
    const auto& ctrl_b = snap.by_owner_phase[static_cast<std::size_t>(
        diag::AllocOwner::kMetallm)]
                                            [static_cast<std::size_t>(
                                                diag::AllocPhase::kControl)];
    if (ctrl_b.device_alloc_calls < 1 || ctrl_b.device_alloc_bytes < 4096ULL) {
      mtl_dev->release();
      std::cerr << "alloc_probe: DEVICE BACKING POSITIVE CONTROL FAILED\n";
      return 2;
    }
    std::cout << "alloc_probe: control_device_backing calls="
              << ctrl_b.device_alloc_calls
              << " bytes=" << ctrl_b.device_alloc_bytes << " PASS\n";
  }

  // Positive control 4: fresh unprimed `MTL4CommandAllocator` grows its
  // internal encoding heap on first compute encoding (`after > before`).
  {
    auto raw_alloc = metal::detail::own_mtl(mtl_dev->newCommandAllocator());
    auto raw_cb = metal::detail::own_mtl(mtl_dev->newCommandBuffer());
    if (!raw_alloc || !raw_cb) {
      mtl_dev->release();
      std::cerr << "alloc_probe: command-heap control creation failed\n";
      return 2;
    }
    const std::uint64_t before_sz =
        static_cast<std::uint64_t>(raw_alloc->allocatedSize());
    raw_cb->beginCommandBuffer(raw_alloc.get());
    MTL4::ComputeCommandEncoder* enc = raw_cb->computeCommandEncoder();
    if (enc != nullptr) {
      enc->endEncoding();
    }
    raw_cb->endCommandBuffer();
    raw_alloc->reset();
    const std::uint64_t after_sz =
        static_cast<std::uint64_t>(raw_alloc->allocatedSize());
    if (after_sz <= before_sz) {
      mtl_dev->release();
      std::cerr << "alloc_probe: COMMAND-HEAP POSITIVE CONTROL FAILED "
                   "(before="
                << before_sz << ", after=" << after_sz << ")\n";
      return 2;
    }
    std::cout << "alloc_probe: control_command_heap before=" << before_sz
              << "B after=" << after_sz << "B delta=" << (after_sz - before_sz)
              << "B PASS\n";
  }

  const auto primed_sizes =
      metal::detail::query_metal_executor_allocator_sizes(*batch_exec);
  std::cout << "alloc_probe: primed_command_heaps slots=" << primed_sizes.size()
            << " sizes=[";
  for (std::size_t i = 0; i < primed_sizes.size(); ++i) {
    if (i > 0) std::cout << ",";
    std::cout << primed_sizes[i];
  }
  std::cout << "]B total=" << sum_u64(primed_sizes) << "B\n";

  auto observer_b = std::make_shared<SegmentObserverExecutor>(
      batch_exec, static_cast<std::uint32_t>(resolved.vocabulary_size),
      prepared.get());
  inference::EngineConfig ecfg_b;
  ecfg_b.model = resolved;
  ecfg_b.tokenizer = prepared_tok;
  ecfg_b.batch_executor = observer_b;
  ecfg_b.max_context_tokens = opt.max_context;
  ecfg_b.worker_limit = 1;
  auto engine_b = inference::InferenceEngine::create(std::move(ecfg_b));
  if (!engine_b) {
    mtl_dev->release();
    std::cerr << "alloc_probe: engine_b create failed: "
              << engine_b.error().detail.view() << "\n";
    return 1;
  }

  std::vector<std::uint32_t> max_batch_ids(plan_max_batch);
  for (std::uint32_t i = 0; i < plan_max_batch; ++i) {
    max_batch_ids[i] =
        (i * 131U + 42U) % static_cast<std::uint32_t>(resolved.vocabulary_size);
  }

  capture.record_bytes = false;
  const std::uint64_t dev_bytes_before = mtl_dev->currentAllocatedSize();

  struct ProbeMark {
    std::uint64_t dev_bytes = 0;
    std::uint64_t cmd_heap_bytes = 0;
  };

  auto begin_probe = [&]() -> ProbeMark {
    diag::reset_stats();
    g_cpp_new_calls.store(0, std::memory_order_relaxed);
    g_cpp_new_bytes.store(0, std::memory_order_relaxed);
    g_c_interpose_calls.store(0, std::memory_order_relaxed);
    g_c_interpose_bytes.store(0, std::memory_order_relaxed);
    const ProbeMark m{
        .dev_bytes = mtl_dev->currentAllocatedSize(),
        .cmd_heap_bytes = sum_u64(
            metal::detail::query_metal_executor_allocator_sizes(*batch_exec)),
    };
    diag::begin_window();
    return m;
  };

  auto finish_probe = [&](std::string_view label,
                          const ProbeMark& mark) -> bool {
    diag::end_window();
    const std::uint64_t b1 = mtl_dev->currentAllocatedSize();
    const std::uint64_t h1 = sum_u64(
        metal::detail::query_metal_executor_allocator_sizes(*batch_exec));
    const diag::AllocSnapshot snap = diag::snapshot_stats();
    const std::uint64_t new_calls =
        g_cpp_new_calls.load(std::memory_order_relaxed);
    const std::uint64_t new_bytes =
        g_cpp_new_bytes.load(std::memory_order_relaxed);

    std::uint64_t m_calls = 0;
    std::uint64_t m_bytes = 0;
    std::uint64_t bg_calls = 0;
    std::uint64_t bg_bytes = 0;
    std::uint64_t fw_calls = 0;
    std::uint64_t fw_bytes = 0;
    std::uint64_t dev_calls = 0;
    std::uint64_t dev_bytes = 0;
    diag::FirstSiteSnapshot first_m{};
    diag::FirstSiteSnapshot first_bg{};
    for (std::size_t p = 0; p < diag::kPhaseCount; ++p) {
      const auto& mb = snap.by_owner_phase[static_cast<std::size_t>(
          diag::AllocOwner::kMetallm)][p];
      if (p == static_cast<std::size_t>(diag::AllocPhase::kUnattributed)) {
        bg_calls += mb.alloc_calls;
        bg_bytes += mb.alloc_bytes;
        if (!first_bg.captured && mb.first_site.captured) {
          first_bg = mb.first_site;
        }
      } else {
        m_calls += mb.alloc_calls;
        m_bytes += mb.alloc_bytes;
        if (!first_m.captured && mb.first_site.captured) {
          first_m = mb.first_site;
        }
      }
      dev_calls += mb.device_alloc_calls;
      dev_bytes += mb.device_alloc_bytes;
      const auto& fb = snap.by_owner_phase[static_cast<std::size_t>(
          diag::AllocOwner::kFramework)][p];
      fw_calls += fb.alloc_calls;
      fw_bytes += fb.alloc_bytes;
    }
    const std::int64_t dev_delta = static_cast<std::int64_t>(b1) -
                                   static_cast<std::int64_t>(mark.dev_bytes);
    const std::int64_t cmd_heap_delta =
        static_cast<std::int64_t>(h1) -
        static_cast<std::int64_t>(mark.cmd_heap_bytes);
    std::cout << "alloc_probe [" << label << "]: cpp_new=" << new_calls << "/"
              << new_bytes << "B, metallm_phases=" << m_calls << "/" << m_bytes
              << "B, framework=" << fw_calls << "/" << fw_bytes
              << "B, unattributed_bg=" << bg_calls << "/" << bg_bytes
              << "B, device_hooks=" << dev_calls << "/" << dev_bytes
              << "B, mtl_allocated_delta=" << dev_delta
              << "B, cmd_heap_delta=" << cmd_heap_delta << "B\n";
    if (m_calls > 0 && first_m.captured) {
      std::cout << "  first metallm alloc site (" << first_m.bytes
                << " B): " << diag::symbolize_site(first_m) << "\n";
    }
    if (bg_calls > 0 && first_bg.captured) {
      std::cout << "  unattributed_bg site (" << first_bg.bytes
                << " B): " << diag::symbolize_site(first_bg) << "\n";
    }
    return new_calls == 0 && m_calls == 0 && dev_calls == 0 && dev_delta == 0 &&
           cmd_heap_delta == 0;
  };

  tokenizer::PromptMessage eng_msg;
  eng_msg.role = tokenizer::MessageRole::kUser;
  eng_msg.content = "Hello";
  const tokenizer::PromptMessage engine_msgs[1] = {eng_msg};

  bool all_ok = true;

  // Window 1: invalid token refusal + same-completion retry.
  {
    observer_a->clear_state();
    observer_a->arm_refusal_probe(
        SegmentObserverExecutor::RefusalProbe::kInvalidToken);
    const ProbeMark m = begin_probe();
    auto req = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                default_gen_opts);
    if (!req) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    const inference::GenerationResult& res = req->wait();
    if (res.finish_reason != inference::FinishReason::kError ||
        res.error_code != ErrorCode::kUnsupported ||
        !observer_a->refusal_probe_passed()) {
      diag::end_window();
      std::cerr << "alloc_probe: invalid token refusal/retry failed\n";
      mtl_dev->release();
      return 1;
    }
    all_ok &= finish_probe("metal4_refusal_invalid_and_retry", m);
  }

  // Window 2: missing scratch-lease refusal + same-completion retry.
  {
    observer_a->clear_state();
    observer_a->arm_refusal_probe(
        SegmentObserverExecutor::RefusalProbe::kMissingLease);
    const ProbeMark m = begin_probe();
    auto req = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                default_gen_opts);
    if (!req) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    const inference::GenerationResult& res = req->wait();
    if (res.finish_reason != inference::FinishReason::kError ||
        res.error_code != ErrorCode::kUnsupported ||
        !observer_a->refusal_probe_passed()) {
      diag::end_window();
      std::cerr << "alloc_probe: missing-lease refusal/retry failed\n";
      mtl_dev->release();
      return 1;
    }
    all_ok &= finish_probe("metal4_refusal_missing_lease_and_retry", m);
  }

  // Window 3: busy refusal + retry when `max_in_flight == 1`.
  if (opt.max_in_flight == 1) {
    capture.reset_captures();
    observer_a->clear_state();
    observer_b->clear_state();
    capture.arm_gate(0);
    GateReleaseGuard guard{capture};
    const ProbeMark m = begin_probe();
    auto req1 = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                 default_gen_opts);
    if (!req1 || !capture.wait_until_gate_entered()) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    auto req_busy = (*engine_b)->generate(
        engine_msgs, tokenizer::PromptOptions{}, default_gen_opts);
    if (!req_busy) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    const inference::GenerationResult& busy_res = req_busy->wait();
    ErrorCode ref_code = ErrorCode::kInvalidArgument;
    if (busy_res.finish_reason != inference::FinishReason::kError ||
        busy_res.error_code != ErrorCode::kBusy ||
        !observer_b->last_refusal_preserved_completion(&ref_code) ||
        ref_code != ErrorCode::kBusy) {
      diag::end_window();
      std::cerr << "alloc_probe: busy refusal check failed\n";
      mtl_dev->release();
      return 1;
    }
    capture.release_gate();
    const inference::GenerationResult& r1 = req1->wait();
    if (r1.finish_reason != inference::FinishReason::kError ||
        r1.error_code != ErrorCode::kUnsupported) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    auto req_retry = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                      default_gen_opts);
    if (!req_retry) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    const inference::GenerationResult& r2 = req_retry->wait();
    if (r2.finish_reason != inference::FinishReason::kError ||
        r2.error_code != ErrorCode::kUnsupported) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    all_ok &= finish_probe("metal4_busy_refusal_and_retry", m);
  }

  // Window 4 & 6: engine first and 8x steady-state submissions.
  auto run_engine_window = [&](std::string_view label, int iters) {
    const ProbeMark m = begin_probe();
    for (int i = 0; i < iters; ++i) {
      auto req = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                  default_gen_opts);
      if (!req) {
        diag::end_window();
        return false;
      }
      const inference::GenerationResult& res = req->wait();
      if (res.finish_reason != inference::FinishReason::kError ||
          !res.has_error || res.error_code != ErrorCode::kUnsupported) {
        diag::end_window();
        return false;
      }
    }
    return finish_probe(label, m);
  };
  all_ok &= run_engine_window("metal4_engine_first", 1);

  // Window 5: full `max_batch_tokens` submission.
  {
    observer_a->clear_state();
    observer_a->push_override_ids(max_batch_ids);
    const ProbeMark m = begin_probe();
    auto req = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                default_gen_opts);
    if (!req) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    const inference::GenerationResult& res = req->wait();
    if (res.finish_reason != inference::FinishReason::kError ||
        res.error_code != ErrorCode::kUnsupported) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    all_ok &= finish_probe("metal4_engine_max_batch", m);
  }

  all_ok &= run_engine_window("metal4_engine_steady_x8", 8);

  // Window 7: gated cancellation + follow-up retry.
  {
    capture.reset_captures();
    capture.arm_gate(0);
    GateReleaseGuard guard{capture};
    const ProbeMark m = begin_probe();
    auto req = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                default_gen_opts);
    if (!req || !capture.wait_until_gate_entered()) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    req->cancel();
    capture.release_gate();
    const inference::GenerationResult& cres = req->wait();
    if (cres.finish_reason != inference::FinishReason::kCancelled) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    auto req2 = engine->generate(engine_msgs, tokenizer::PromptOptions{},
                                 default_gen_opts);
    if (!req2) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    const inference::GenerationResult& res2 = req2->wait();
    if (res2.finish_reason != inference::FinishReason::kError ||
        res2.error_code != ErrorCode::kUnsupported) {
      diag::end_window();
      mtl_dev->release();
      return 1;
    }
    all_ok &= finish_probe("metal4_engine_cancel_and_retry", m);
  }

  const std::uint64_t dev_bytes_after = mtl_dev->currentAllocatedSize();
  mtl_dev->release();
  std::cout << "alloc_probe: total mtl_allocated_delta="
            << (static_cast<std::int64_t>(dev_bytes_after) -
                static_cast<std::int64_t>(dev_bytes_before))
            << " B\n";
  return all_ok ? 0 : 1;
}

int run_main(int argc, char** argv) {
  Options opt;
  if (!parse_args(argc, argv, opt)) {
    return 2;
  }

  auto dev = runtime::query_default_device();
  if (!dev) {
    std::cerr << "query_default_device failed: " << dev.error().detail.view()
              << "\n";
    return 1;
  }
  if (auto ok = metal::check_metal4_device_support(*dev); !ok) {
    std::cerr << "check_metal4_device_support failed: "
              << ok.error().detail.view() << "\n";
    return 1;
  }

  models::ModelStoreConfig store_cfg;
  store_cfg.model_directory = opt.store_dir;
  auto store = models::ModelStore::open(store_cfg);
  if (!store) {
    std::cerr << "ModelStore::open failed: " << store.error().detail.view()
              << "\n";
    return 1;
  }

  auto handle =
      open_or_acquire_model(*store, opt.model_dir, opt.artifact_id, opt.reopen);
  if (!handle) {
    std::cerr << "open_or_acquire_model failed: "
              << handle.error().detail.view() << "\n";
    return 1;
  }
  std::cout << "artifact_id=" << handle->manifest().id.hex << "\n";

  auto inspected = models::inspect(*handle, models::ParseLimits{});
  if (!inspected) {
    std::cerr << "inspect failed: " << inspected.error().detail.view() << "\n";
    return 1;
  }
  auto resolved = models::AdapterRegistry::default_adapters().resolve(
      inspected->description(), models::ModelSelection{});
  if (!resolved) {
    std::cerr << "resolve failed: " << resolved.error().detail.view() << "\n";
    return 1;
  }

  auto prepared_tok = tokenizer::PreparedTokenizer::load(*store, *resolved);
  if (!prepared_tok) {
    std::cerr << "PreparedTokenizer::load failed: "
              << prepared_tok.error().detail.view() << "\n";
    return 1;
  }

  if (opt.test_budget &&
      !run_budget_scaling_check(*resolved, *dev, (*prepared_tok)->resources(),
                                opt)) {
    return 1;
  }

  metal::MetalExecutionOptions exec_opts;
  exec_opts.selection_mode = opt.mode;
  exec_opts.max_in_flight_submissions = opt.max_in_flight;
  exec_opts.command_slots = opt.command_slots;
  exec_opts.diagnostic_segment =
      metal::DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm;
  auto metal_impl = metal::make_metal_execution(exec_opts);
  runtime::ExecutionRegistry registry;
  registry.add(metal_impl);

  runtime::WorkloadSettings settings;
  settings.worker_limit = std::max<std::uint32_t>(1U, opt.max_in_flight);
  settings.reserved_sessions = std::max<std::uint32_t>(2U, opt.max_in_flight);
  settings.max_batch_tokens = opt.max_batch;
  settings.max_context_tokens = opt.max_context;
  settings.cache_budget_bytes = 256ULL << 20U;
  settings.ane_prefill = runtime::AnePrefillPolicy::kDisabled;
  settings.diagnostic_mode = true;

  const std::stop_source stop;
  std::optional<runtime::ExecutionPlan> exec_plan;

  if (!opt.wrong_archive_path.empty()) {
    auto before = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, false, stop.get_token(),
        (*prepared_tok)->resources());
    if (!before) {
      std::cerr << "wrong_archive: initial load failed: "
                << before.error().detail.view() << "\n";
      return 1;
    }
    fs::path target_archive;
    for (const std::string& key : before->program_assets()) {
      if (key.ends_with(".mtlarc")) {
        target_archive = opt.store_dir / "derived" / key;
        break;
      }
    }
    if (target_archive.empty() || !fs::exists(target_archive)) {
      std::cerr << "wrong_archive: could not locate target .mtlarc\n";
      return 1;
    }
    fs::copy_file(opt.wrong_archive_path, target_archive,
                  fs::copy_options::overwrite_existing);

    const auto wrong_size = fs::file_size(target_archive);
    auto strict_fail = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, false, stop.get_token(),
        (*prepared_tok)->resources());
    if (strict_fail) {
      std::cerr << "wrong_archive: strict load unexpectedly accepted wrong "
                   "archive!\n";
      return 1;
    }
    if (fs::file_size(target_archive) != wrong_size) {
      std::cerr << "wrong_archive: strict load mutated archive on disk!\n";
      return 1;
    }
    std::cout << "wrong_archive: strict load rejected incompatible archive ("
              << strict_fail.error().detail.view() << ")\n";

    auto reconfigured = runtime::configure_model(
        *store, *resolved, *dev, registry, before->settings(), stop.get_token(),
        (*prepared_tok)->resources());
    if (!reconfigured || !reconfigured->plan.has_value()) {
      std::cerr << "wrong_archive: configure_model repair failed\n";
      return 1;
    }
    if (reconfigured->reused_plan) {
      std::cerr << "wrong_archive: configure_model erroneously reported "
                   "reused_plan=true on incompatible archive!\n";
      return 1;
    }
    auto strict_after = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, false, stop.get_token(),
        (*prepared_tok)->resources());
    if (!strict_after) {
      std::cerr << "wrong_archive: reopen after repair failed: "
                << strict_after.error().detail.view() << "\n";
      return 1;
    }
    std::cout << "wrong_archive: repaired via configure_model and verified "
                 "strict reopen\n";
    exec_plan = std::move(*strict_after);
  } else if (opt.repair_archive) {
    auto before = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, false, stop.get_token(),
        (*prepared_tok)->resources());
    if (!before) {
      std::cerr << "repair_archive: initial load failed: "
                << before.error().detail.view() << "\n";
      return 1;
    }
    fs::path deleted_archive;
    for (const std::string& key : before->program_assets()) {
      if (key.ends_with(".mtlarc")) {
        deleted_archive = opt.store_dir / "derived" / key;
        break;
      }
    }
    if (deleted_archive.empty() || !fs::exists(deleted_archive)) {
      std::cerr << "repair_archive: could not locate persisted .mtlarc\n";
      return 1;
    }
    fs::remove(deleted_archive);
    auto strict_fail = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, false, stop.get_token(),
        (*prepared_tok)->resources());
    if (strict_fail) {
      std::cerr << "repair_archive: strict load unexpectedly succeeded after "
                   "deleting archive!\n";
      return 1;
    }
    std::cout << "repair_archive: strict load rejected missing archive ("
              << strict_fail.error().detail.view() << ")\n";

    auto repaired = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, true, stop.get_token(),
        (*prepared_tok)->resources());
    if (!repaired) {
      std::cerr << "repair_archive: rebuild failed: "
                << repaired.error().detail.view() << "\n";
      return 1;
    }
    if (!fs::exists(deleted_archive)) {
      std::cerr << "repair_archive: rebuilt archive still missing!\n";
      return 1;
    }
    std::cout << "repair_archive: repaired " << deleted_archive << "\n";
    exec_plan = std::move(*repaired);
  } else if (opt.reopen) {
    auto loaded = runtime::load_active_configuration(
        *store, *resolved, *dev, registry, false, stop.get_token(),
        (*prepared_tok)->resources());
    if (!loaded) {
      std::cerr << "load_active_configuration (reopen) failed: "
                << loaded.error().detail.view() << "\n";
      return 1;
    }
    std::cout << "reopen: reused persisted plan_id=" << loaded->plan_id()
              << " max_batch=" << loaded->settings().max_batch_tokens
              << " program_assets=" << loaded->program_assets().size() << "\n";
    exec_plan = std::move(*loaded);
  } else {
    auto cfg = runtime::configure_model(*store, *resolved, *dev, registry,
                                        settings, stop.get_token(),
                                        (*prepared_tok)->resources());
    if (!cfg || !cfg->plan.has_value()) {
      std::cerr << "configure_model failed: "
                << (cfg ? cfg->readiness.detail : cfg.error().detail.view())
                << "\n";
      return 1;
    }
    std::cout << "configure: plan_id=" << cfg->plan->plan_id()
              << " max_batch=" << cfg->plan->settings().max_batch_tokens
              << " reused_plan=" << (cfg->reused_plan ? "true" : "false")
              << " prepared_assets=" << cfg->program_assets_prepared
              << " reused_assets=" << cfg->program_assets_reused << "\n";
    exec_plan = std::move(*cfg->plan);
  }

  runtime::ReservationLedger ledger(dev->unified_memory_bytes,
                                    dev->recommended_max_working_set);
  const runtime::Assessment assessment =
      runtime::assess(*exec_plan, *resolved, *dev, registry, ledger);
  if (assessment.status != runtime::Assessment::Status::kEligible ||
      !assessment.plan.has_value()) {
    std::cerr << "assess(saved_plan) failed:";
    for (const auto& reason : assessment.reasons) {
      std::cerr << " " << reason.message;
    }
    std::cerr << "\n";
    return 1;
  }

  auto reservation = ledger.reserve(*assessment.plan);
  if (!reservation) {
    std::cerr << "reserve failed: " << reservation.error().detail.view()
              << "\n";
    return 1;
  }

  auto prepared =
      runtime::prepare(*resolved, *assessment.plan, std::move(*reservation),
                       *metal_impl, *store, stop.get_token());
  if (!prepared) {
    std::cerr << "prepare failed: " << prepared.error().detail.view() << "\n";
    return 1;
  }

  // Size live capture storage 1:1 with the reopened/assessed plan's
  // `max_batch_tokens` and `max_in_flight_submissions` (reconciled with
  // `compute_shape_costs_from_program()`).
  const std::uint32_t plan_max_batch =
      assessment.plan->settings().max_batch_tokens;
  const auto max_elems = internal::checked_mul(
      static_cast<std::uint64_t>(plan_max_batch), resolved->hidden_size);
  const auto max_out_bytes =
      max_elems ? internal::checked_mul(*max_elems, 2ULL) : std::nullopt;
  if (!max_out_bytes) {
    std::cerr << "capture buffer sizing overflow\n";
    return 1;
  }

  // Declare `capture` BEFORE `batch_exec` and `engine` so callback storage
  // always outlives executor teardown on every normal and error exit path.
  CaptureState capture;
  capture.init(CaptureState::InitSpec{
      .slot_count = opt.max_in_flight,
      .max_bytes_per_tensor = static_cast<std::size_t>(*max_out_bytes),
  });

  metal::MetalExecutorOptions exec_create_opts;
  exec_create_opts.capture_sink = metal::SegmentCaptureSink{
      .ctx = &capture,
      .on_capture = &CaptureState::on_capture,
  };
  auto batch_exec =
      metal::create_metal_batch_executor(*prepared, exec_create_opts);
  if (!batch_exec) {
    std::cerr << "create_metal_batch_executor failed: "
              << batch_exec.error().detail.view() << "\n";
    return 1;
  }

  auto observer_a = std::make_shared<SegmentObserverExecutor>(
      *batch_exec, static_cast<std::uint32_t>(resolved->vocabulary_size));
  inference::EngineConfig ecfg;
  ecfg.model = *resolved;
  ecfg.tokenizer = *prepared_tok;
  ecfg.prepared_model = *prepared;
  ecfg.batch_executor = observer_a;
  auto engine = inference::InferenceEngine::create(std::move(ecfg));
  if (!engine) {
    std::cerr << "InferenceEngine::create failed: "
              << engine.error().detail.view() << "\n";
    return 1;
  }

  tokenizer::PromptMessage trigger_msg;
  trigger_msg.role = tokenizer::MessageRole::kUser;
  trigger_msg.content = "Hi";
  const tokenizer::PromptMessage trigger_msgs[1] = {trigger_msg};
  inference::GenerationOptions default_gen_opts;
  default_gen_opts.max_output_tokens = 16;

  // 1. Exact token-ID export mode through public `InferenceEngine` +
  // `SegmentObserverExecutor` (genuine coordinator leases & BatchCompletion).
  if (!opt.ids.empty()) {
    capture.reset_captures();
    observer_a->clear_state();
    observer_a->push_override_ids(opt.ids);

    auto req = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                   default_gen_opts);
    if (!req) {
      std::cerr << "engine->generate failed: " << req.error().detail.view()
                << "\n";
      return 1;
    }
    const inference::GenerationResult& res = req->wait();
    if (res.finish_reason != inference::FinishReason::kError ||
        !res.has_error || res.error_code != ErrorCode::kUnsupported ||
        res.error_retryability != Retryability::kPermanent) {
      ErrorCode ref_code = ErrorCode::kInvalidArgument;
      const bool preserved =
          observer_a->last_refusal_preserved_completion(&ref_code);
      std::cerr << "submit_batch failed: finish_reason="
                << static_cast<int>(res.finish_reason)
                << " error_code=" << static_cast<int>(res.error_code)
                << " completion_preserved=" << (preserved ? "true" : "false")
                << "\n";
      return 1;
    }

    const std::uint64_t sub_id = observer_a->override_submission_id(0);
    const CaptureSlot* cap_slot = capture.find_by_submission_id(sub_id);
    if (cap_slot == nullptr || !cap_slot->complete || cap_slot->overflow) {
      std::cerr << "capture failed or overflowed for submission " << sub_id
                << "\n";
      return 1;
    }
    if (!opt.export_dir.empty()) {
      if (!export_capture_slot(opt.export_dir, *cap_slot, opt.ids,
                               exec_plan->plan_id(),
                               exec_plan->program_assets())) {
        return 1;
      }
      std::cout << "exported: dir=" << opt.export_dir
                << " tokens=" << cap_slot->token_count
                << " hidden=" << cap_slot->hidden_size << " mode="
                << metal::kernel_selection_mode_name(cap_slot->resolved_mode)
                << "\n";
    }
  }

  // 2. Authoritative lease trace & refusal-preservation check (Finding 1).
  if (opt.trace_leases) {
    capture.reset_captures();
    observer_a->clear_state();

    // Missing-lease and duplicate-lease refusals must reject with
    // `kInvalidArgument`, leave `BatchCompletion` unconsumed, and allow
    // immediate retry using the exact same `BatchCompletion`.
    for (const SegmentObserverExecutor::RefusalProbe probe :
         {SegmentObserverExecutor::RefusalProbe::kMissingLease,
          SegmentObserverExecutor::RefusalProbe::kDuplicateLease}) {
      observer_a->arm_refusal_probe(probe);
      auto req = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                     default_gen_opts);
      if (!req) {
        std::cerr << "trace_leases: generate failed\n";
        return 1;
      }
      const inference::GenerationResult& res = req->wait();
      if (res.finish_reason != inference::FinishReason::kError ||
          res.error_code != ErrorCode::kUnsupported ||
          !observer_a->refusal_probe_passed()) {
        std::cerr << "trace_leases: lease refusal/retry contract failed!\n";
        return 1;
      }
    }

    // Sequential requests across rotating command slots: bound Metal buffers
    // must match the coordinator's leased buffers 100%.
    observer_a->clear_state();
    for (int i = 0; i < 4; ++i) {
      auto req = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                     default_gen_opts);
      if (!req) {
        std::cerr << "trace_leases: sequential generate failed\n";
        return 1;
      }
      const inference::GenerationResult& res = req->wait();
      if (res.finish_reason != inference::FinishReason::kError ||
          res.error_code != ErrorCode::kUnsupported) {
        std::cerr << "trace_leases: unexpected sequential status\n";
        return 1;
      }
    }
    if (!verify_lease_trace_matches(*observer_a, **batch_exec)) {
      return 1;
    }
    std::cout << "trace_leases: PASS (missing/duplicate lease refusals + "
                 "unconsumed completion retry + sequential bindings matched)\n";
  }

  // 3. Overlap protection & kBusy backpressure check through real engines.
  if (opt.test_overlap) {
    const std::uint32_t advertised =
        (*batch_exec)->capabilities().max_in_flight_submissions;
    if (advertised != opt.max_in_flight) {
      std::cerr << "test_overlap: advertised max_in_flight=" << advertised
                << " != configured " << opt.max_in_flight << "\n";
      return 1;
    }
    {
      metal::MetalExecutorOptions over_opts;
      over_opts.max_in_flight_submissions = opt.max_in_flight + 1U;
      auto over = metal::create_metal_batch_executor(*prepared, over_opts);
      if (over || over.error().code != ErrorCode::kLimitExceeded) {
        std::cerr << "test_overlap: expected kLimitExceeded when requesting "
                     "more in-flight slots than planned\n";
        return 1;
      }
    }

    // Second lightweight engine sharing the same MetalBatchExecutor so
    // concurrent over-submission exercises genuine coordinator
    // `BatchCompletion` handling on `kBusy` refusal without fabricating
    // scheduler internals or double-reserving `PreparedModel` host memory.
    auto observer_b = std::make_shared<SegmentObserverExecutor>(
        *batch_exec, static_cast<std::uint32_t>(resolved->vocabulary_size),
        prepared->get());
    inference::EngineConfig ecfg_b;
    ecfg_b.model = *resolved;
    ecfg_b.tokenizer = *prepared_tok;
    ecfg_b.batch_executor = observer_b;
    ecfg_b.max_context_tokens = opt.max_context;
    ecfg_b.worker_limit = 1;
    auto engine_b = inference::InferenceEngine::create(std::move(ecfg_b));
    if (!engine_b) {
      std::cerr << "test_overlap: engine_b create failed: "
                << engine_b.error().detail.view() << "\n";
      return 1;
    }

    const std::uint32_t id_first[1] = {42};
    const std::uint32_t id_second[1] = {317};
    const std::uint32_t id_third[1] = {99};

    capture.reset_captures();
    observer_a->clear_state();
    observer_b->clear_state();
    capture.arm_gate(0);
    GateReleaseGuard gate_guard{capture};

    observer_a->push_override_ids(id_first);
    auto req1 = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                    default_gen_opts);
    if (!req1) {
      std::cerr << "test_overlap: first generate failed: "
                << req1.error().detail.view() << "\n";
      return 1;
    }
    if (!capture.wait_until_gate_entered()) {
      std::cerr << "test_overlap: timed out waiting for first capture gate\n";
      return 1;
    }

    // Tool-only retained export copy used when `max_in_flight == 1` (live
    // runtime `CaptureState` holds only 1 slot matching the plan).
    CaptureSlot tool_retained_first;
    bool has_tool_retained_first = false;

    if (opt.max_in_flight == 1) {
      observer_b->push_override_ids(id_second);
      auto req_busy = (*engine_b)->generate(
          trigger_msgs, tokenizer::PromptOptions{}, default_gen_opts);
      if (!req_busy) {
        std::cerr << "test_overlap(in_flight=1): busy submit failed to create "
                     "request\n";
        return 1;
      }
      const inference::GenerationResult& busy_res = req_busy->wait();
      ErrorCode ref_code = ErrorCode::kInvalidArgument;
      const bool preserved =
          observer_b->last_refusal_preserved_completion(&ref_code);
      if (busy_res.finish_reason != inference::FinishReason::kError ||
          busy_res.error_code != ErrorCode::kBusy ||
          ref_code != ErrorCode::kBusy || !preserved) {
        std::cerr << "test_overlap(in_flight=1): expected kBusy refusal with "
                     "unconsumed completion (got code="
                  << static_cast<int>(busy_res.error_code)
                  << " preserved=" << preserved
                  << " detail=" << busy_res.error_detail << ")\n";
        return 1;
      }

      capture.release_gate();
      const inference::GenerationResult& r1 = req1->wait();
      if (r1.finish_reason != inference::FinishReason::kError ||
          r1.error_code != ErrorCode::kUnsupported || capture.gate_timed_out) {
        std::cerr << "test_overlap(in_flight=1): req1 did not finish cleanly\n";
        return 1;
      }

      const std::uint64_t first_sub_id = observer_a->override_submission_id(0);
      const CaptureSlot* s1 = capture.find_by_submission_id(first_sub_id);
      if (s1 == nullptr || !s1->complete || s1->overflow) {
        std::cerr << "test_overlap(in_flight=1): missing first capture\n";
        return 1;
      }
      // Retain first export in tool-only storage before live slot 0 is reused.
      tool_retained_first = *s1;
      has_tool_retained_first = true;

      observer_a->clear_state();
      observer_a->push_override_ids(id_second);
      auto req2 = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                      default_gen_opts);
      if (!req2) {
        std::cerr << "test_overlap(in_flight=1): retry generate failed\n";
        return 1;
      }
      const inference::GenerationResult& r2 = req2->wait();
      if (r2.finish_reason != inference::FinishReason::kError ||
          r2.error_code != ErrorCode::kUnsupported) {
        std::cerr << "test_overlap(in_flight=1): retry failed\n";
        return 1;
      }
      const std::uint64_t second_sub_id = observer_a->override_submission_id(0);
      const CaptureSlot* s2 = capture.find_by_submission_id(second_sub_id);
      if (s2 == nullptr || !s2->complete || s2->overflow) {
        std::cerr << "test_overlap(in_flight=1): missing second capture\n";
        return 1;
      }
      if (!opt.export_dir.empty()) {
        if (!export_capture_slot(
                opt.export_dir / "first_42", tool_retained_first, id_first,
                exec_plan->plan_id(), exec_plan->program_assets()) ||
            !export_capture_slot(opt.export_dir / "second_317", *s2, id_second,
                                 exec_plan->plan_id(),
                                 exec_plan->program_assets())) {
          return 1;
        }
      }
      std::cout << "test_overlap(in_flight=1): PASS (kBusy refusal left "
                   "BatchCompletion unconsumed + retry succeeded)\n";
    } else {
      // Hold the first capture while a second request runs on the same
      // engine. A third request must retain its completion on refusal.
      observer_a->push_override_ids(id_second);
      auto req2 = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                      default_gen_opts);
      if (!req2) {
        std::cerr << "test_overlap(in_flight=2): concurrent req2 failed\n";
        return 1;
      }
      if (!observer_a->wait_until_accepted(2)) {
        std::cerr << "test_overlap(in_flight=2): timed out waiting for req2 "
                     "acceptance\n";
        return 1;
      }
      observer_b->push_override_ids(id_third);
      auto req3 = (*engine_b)->generate(
          trigger_msgs, tokenizer::PromptOptions{}, default_gen_opts);
      if (!req3) {
        std::cerr << "test_overlap(in_flight=2): req3 create failed\n";
        return 1;
      }
      const inference::GenerationResult& r3 = req3->wait();
      ErrorCode ref_code = ErrorCode::kInvalidArgument;
      const bool preserved =
          observer_b->last_refusal_preserved_completion(&ref_code);
      if (r3.finish_reason != inference::FinishReason::kError ||
          r3.error_code != ErrorCode::kBusy || ref_code != ErrorCode::kBusy ||
          !preserved) {
        std::cerr
            << "test_overlap(in_flight=2): expected 3rd concurrent "
               "submission to fail with kBusy and unconsumed completion\n";
        return 1;
      }

      capture.release_gate();
      const inference::GenerationResult& r1 = req1->wait();
      const inference::GenerationResult& r2 = req2->wait();
      if (capture.gate_timed_out ||
          r1.finish_reason != inference::FinishReason::kError ||
          r1.error_code != ErrorCode::kUnsupported ||
          r2.finish_reason != inference::FinishReason::kError ||
          r2.error_code != ErrorCode::kUnsupported) {
        std::cerr << "test_overlap(in_flight=2): req1/req2 completion failed\n";
        return 1;
      }

      const std::uint64_t first_sub_id = observer_a->override_submission_id(0);
      const std::uint64_t second_sub_id = observer_a->override_submission_id(1);
      const CaptureSlot* s1 = capture.find_by_submission_id(first_sub_id);
      const CaptureSlot* s2 = capture.find_by_submission_id(second_sub_id);
      if (first_sub_id == second_sub_id || s1 == nullptr || s2 == nullptr ||
          !s1->complete || !s2->complete || s1->overflow || s2->overflow) {
        std::cerr << "test_overlap(in_flight=2): missing concurrent captures\n";
        return 1;
      }
      if (!opt.export_dir.empty()) {
        if (!export_capture_slot(opt.export_dir / "first_42", *s1, id_first,
                                 exec_plan->plan_id(),
                                 exec_plan->program_assets()) ||
            !export_capture_slot(opt.export_dir / "second_317", *s2, id_second,
                                 exec_plan->plan_id(),
                                 exec_plan->program_assets())) {
          return 1;
        }
      }
      std::cout << "test_overlap(in_flight=2): PASS (concurrent submissions "
                   "produced separate captures + 3rd refused with "
                   "kBusy and unconsumed completion)\n";
    }
    (void)has_tool_retained_first;
  }

  if (opt.trace_leases && opt.test_overlap && opt.max_in_flight > 1) {
    if (!verify_lease_trace_matches(*observer_a, **batch_exec)) {
      return 1;
    }
    std::cout << "trace_leases: PASS (concurrent bindings matched)\n";
  }

  // 4. Engine prompt export.
  if (opt.engine_prompt_export) {
    tokenizer::PromptMessage user_msg;
    user_msg.role = tokenizer::MessageRole::kUser;
    user_msg.content = opt.prompt;
    const tokenizer::PromptMessage msgs[1] = {user_msg};
    std::vector<std::uint32_t> prompt_ids(opt.max_context);
    auto scratch = (*prepared_tok)->create_scratch();
    auto encoded = (*prepared_tok)
                       ->encode_prompt(msgs, tokenizer::PromptOptions{},
                                       scratch, prompt_ids);
    if (!encoded) {
      std::cerr << "encode_prompt failed: " << encoded.error().detail.view()
                << "\n";
      return 1;
    }
    prompt_ids.resize(encoded->token_ids.size());

    capture.reset_captures();
    observer_a->clear_state();
    auto req =
        (*engine)->generate(msgs, tokenizer::PromptOptions{}, default_gen_opts);
    if (!req) {
      std::cerr << "engine->generate failed: " << req.error().detail.view()
                << "\n";
      return 1;
    }
    const inference::GenerationResult& res = req->wait();
    if (res.finish_reason != inference::FinishReason::kError ||
        !res.has_error || res.error_code != ErrorCode::kUnsupported ||
        res.error_retryability != Retryability::kPermanent ||
        !res.generated_token_ids.empty() || !res.assistant_text.empty()) {
      std::cerr << "engine boundary contract violated!\n";
      return 1;
    }
    const CaptureSlot* cap_slot = capture.latest_complete();
    if (cap_slot == nullptr || cap_slot->token_count != prompt_ids.size()) {
      std::cerr << "engine capture length mismatch\n";
      return 1;
    }
    if (!opt.export_dir.empty()) {
      if (!export_capture_slot(opt.export_dir, *cap_slot, prompt_ids,
                               exec_plan->plan_id(),
                               exec_plan->program_assets())) {
        return 1;
      }
      std::cout << "engine_exported: dir=" << opt.export_dir
                << " tokens=" << cap_slot->token_count << " mode="
                << metal::kernel_selection_mode_name(cap_slot->resolved_mode)
                << "\n";
    }
  }

  // 5. Real-caller lifetime, gated in-flight cancellation, and immediate
  // final-owner teardown (asserting observable outcomes & captures, never
  // exact callback counts).
  if (opt.test_lifetime) {
    const std::string prompts[4] = {
        "Hi",
        "Explain Metal 4 residency sets briefly.",
        "Count one two three four five six seven eight nine ten eleven.",
        "Done",
    };
    for (const std::string& p : prompts) {
      capture.reset_captures();
      tokenizer::PromptMessage msg;
      msg.role = tokenizer::MessageRole::kUser;
      msg.content = p;
      const tokenizer::PromptMessage msgs[1] = {msg};
      auto req = (*engine)->generate(msgs, tokenizer::PromptOptions{},
                                     default_gen_opts);
      if (!req) {
        std::cerr << "lifetime generate failed: " << req.error().detail.view()
                  << "\n";
        return 1;
      }
      const inference::GenerationResult& res = req->wait();
      const CaptureSlot* cap_slot = capture.latest_complete();
      if (res.finish_reason != inference::FinishReason::kError ||
          !res.has_error || res.error_code != ErrorCode::kUnsupported ||
          cap_slot == nullptr || !cap_slot->complete || cap_slot->overflow) {
        std::cerr << "lifetime slot-reuse boundary check failed\n";
        return 1;
      }
    }

    // Real caller gated cancellation: hold accepted work in the public capture
    // callback, cancel through `Session`/`GenerationRequest`, verify
    // `FinishReason::kCancelled`, unchanged session history, and valid
    // follow-up execution + capture.
    {
      auto session = (*engine)->open_session();
      if (!session) {
        std::cerr << "open_session failed\n";
        return 1;
      }
      capture.reset_captures();
      capture.arm_gate(0);
      GateReleaseGuard guard{capture};

      tokenizer::PromptMessage cancel_msg;
      cancel_msg.role = tokenizer::MessageRole::kUser;
      cancel_msg.content = "Gated in-flight cancel prompt";
      auto req = (*session)->submit(cancel_msg, default_gen_opts);
      if (!req) {
        std::cerr << "session->submit failed: " << req.error().detail.view()
                  << "\n";
        return 1;
      }
      if (!capture.wait_until_gate_entered()) {
        std::cerr << "lifetime cancel: timed out waiting for capture gate\n";
        return 1;
      }
      req->cancel();
      capture.release_gate();
      const inference::GenerationResult& cancel_res = req->wait();
      if (capture.gate_timed_out ||
          cancel_res.finish_reason != inference::FinishReason::kCancelled ||
          (*session)->message_count() != 0 ||
          (*session)->committed_token_count() != 0) {
        std::cerr << "lifetime cancel: expected FinishReason::kCancelled "
                     "with unchanged session history (got finish_reason="
                  << static_cast<int>(cancel_res.finish_reason) << ")\n";
        return 1;
      }

      capture.reset_captures();
      tokenizer::PromptMessage followup_msg;
      followup_msg.role = tokenizer::MessageRole::kUser;
      followup_msg.content = "Follow-up prompt after cancel";
      auto req2 = (*session)->submit(followup_msg, default_gen_opts);
      if (!req2) {
        std::cerr << "follow-up session->submit failed: "
                  << req2.error().detail.view() << "\n";
        return 1;
      }
      const inference::GenerationResult& res2 = req2->wait();
      const CaptureSlot* followup_cap = capture.latest_complete();
      if (res2.finish_reason != inference::FinishReason::kError ||
          !res2.has_error || res2.error_code != ErrorCode::kUnsupported ||
          followup_cap == nullptr || !followup_cap->complete ||
          followup_cap->overflow || (*session)->message_count() != 0) {
        std::cerr << "follow-up segment boundary check failed\n";
        return 1;
      }
    }

    // Immediate final-owner teardown stress: drop the final executor handle
    // immediately after completion and after gated cancellation.
    engine->reset();
    observer_a.reset();
    batch_exec->reset();
    for (int iter = 0; iter < 10; ++iter) {
      CaptureState local_cap;
      local_cap.init(CaptureState::InitSpec{
          .slot_count = opt.max_in_flight,
          .max_bytes_per_tensor = static_cast<std::size_t>(*max_out_bytes),
      });
      metal::MetalExecutorOptions local_opts;
      local_opts.capture_sink = metal::SegmentCaptureSink{
          .ctx = &local_cap,
          .on_capture = &CaptureState::on_capture,
      };
      auto local_exec =
          metal::create_metal_batch_executor(*prepared, local_opts);
      if (!local_exec) {
        std::cerr << "teardown stress: create executor failed\n";
        return 1;
      }
      inference::EngineConfig lcfg;
      lcfg.model = *resolved;
      lcfg.tokenizer = *prepared_tok;
      lcfg.prepared_model = *prepared;
      lcfg.batch_executor = *local_exec;
      auto local_eng = inference::InferenceEngine::create(std::move(lcfg));
      if (!local_eng) {
        std::cerr << "teardown stress: create engine failed\n";
        return 1;
      }
      local_exec->reset();

      tokenizer::PromptMessage msg;
      msg.role = tokenizer::MessageRole::kUser;
      msg.content = "Immediate release";
      const tokenizer::PromptMessage msgs[1] = {msg};
      if (iter % 2 == 1) {
        local_cap.arm_gate(0);
        GateReleaseGuard guard{local_cap};
        auto req =
            (*local_eng)
                ->generate(msgs, tokenizer::PromptOptions{}, default_gen_opts);
        if (!req || !local_cap.wait_until_gate_entered()) {
          std::cerr << "teardown stress: gated submit failed\n";
          return 1;
        }
        req->cancel();
        local_cap.release_gate();
        (void)req->wait();
      } else {
        auto req =
            (*local_eng)
                ->generate(msgs, tokenizer::PromptOptions{}, default_gen_opts);
        if (!req) {
          std::cerr << "teardown stress: submit failed\n";
          return 1;
        }
        (void)req->wait();
      }
      local_eng->reset();
    }
    std::cout << "lifetime_tests: PASS (engine slot reuse, gated in-flight "
                 "cancel, immediate final-owner teardown x10)\n";

    if (opt.alloc_probe) {
      batch_exec =
          metal::create_metal_batch_executor(*prepared, exec_create_opts);
      if (!batch_exec) {
        return 1;
      }
      observer_a = std::make_shared<SegmentObserverExecutor>(
          *batch_exec, static_cast<std::uint32_t>(resolved->vocabulary_size));
      inference::EngineConfig rcfg;
      rcfg.model = *resolved;
      rcfg.tokenizer = *prepared_tok;
      rcfg.prepared_model = *prepared;
      rcfg.batch_executor = observer_a;
      engine = inference::InferenceEngine::create(std::move(rcfg));
      if (!engine) {
        return 1;
      }
    }
  }

  // 6. Steady-state host, device backing, and command-allocator heap probe.
  if (opt.alloc_probe) {
    return run_alloc_probe(AllocProbeContext{
        .opt = opt,
        .resolved = *resolved,
        .prepared_tok = *prepared_tok,
        .prepared = *prepared,
        .batch_exec = *batch_exec,
        .observer_a = observer_a,
        .engine = *engine,
        .capture = capture,
        .plan_max_batch = plan_max_batch,
    });
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run_main(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "unhandled exception: " << e.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "unhandled unknown exception\n";
    return 1;
  }
}
