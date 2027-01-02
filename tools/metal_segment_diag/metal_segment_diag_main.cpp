// Local diagnostic runner for Metal 4 Qwen3-0.6B embedding, normalization
// and linear segments. Built only under METALLM_DIAGNOSTICS=ON.
//
// Exercises public caller (`InferenceEngine`, `Session`) and public
// backend (`BatchExecutor`) contracts:
//  - Cold configuration (`configure_model`) vs second-process reopen
//    (`load_active_configuration(..., allow_local_rebuild=false)`) vs missing
//    or wrong-variant archive repair (`allow_local_rebuild=true` and
//    reconfiguration).
//  - Standalone and fused submissions, overlap, and budget admission.
//    The optional --trace-leases diagnostic compares leases to Metal bindings.
//  - Bounded activation and logit exports for external MLX-LM comparison.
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
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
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
#include "inference/scheduler_internal.hpp"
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

void operator delete(void* p) noexcept {
  std::free(p);  // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}
void operator delete[](void* p) noexcept {
  std::free(p);  // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}
void operator delete(void* p, std::size_t) noexcept {
  std::free(p);  // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}
void operator delete[](void* p, std::size_t) noexcept {
  std::free(p);  // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

namespace {

using namespace metallm;  // NOLINT(google-build-using-namespace)

constexpr auto kBoundedWaitTimeout = std::chrono::seconds(5);

struct Options {
  fs::path store_dir;
  fs::path model_dir;
  fs::path export_dir;
  fs::path wrong_archive_path;
  fs::path x_file;
  fs::path long_decode_tokens_file;
  std::string artifact_id;
  std::string workload_name = "embed-norm0";
  metal::DiagnosticSegment segment =
      metal::DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm;
  metal::KernelSelectionMode mode = metal::KernelSelectionMode::kFused;
  std::uint32_t max_batch = 64;
  std::uint32_t max_context = 256;
  std::uint32_t max_in_flight = 1;
  std::uint32_t command_slots = 0;
  std::uint32_t ext_rows = 0;
  std::uint32_t active_rows = 0;
  bool use_row_indices = false;
  bool use_handoff_leases = false;
  bool minimal_backing = false;
  bool reopen = false;
  bool repair_archive = false;
  bool test_lifetime = false;
  bool test_overlap = false;
  bool test_budget = false;
  bool trace_leases = false;
  bool alloc_probe = false;
  bool engine_prompt_export = false;
  std::uint32_t decode_tail = 128;
  metal::OutputNormMode output_norm_mode = metal::OutputNormMode::kDefault;
  std::string paths_filter;
  std::string prompt = "Hello";
  std::vector<std::uint32_t> ids;
  std::vector<std::uint32_t> m_seq;
};

bool parse_workload(std::string_view name, metal::DiagnosticSegment& out) {
  if (name == "full-model" || name == "sampling-oracle") {
    out = metal::DiagnosticSegment::kDecoderStack;
    return true;
  }
  if (name == "embed-norm0") {
    out = metal::DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm;
    return true;
  }
  if (name == "embed-qkv") {
    out = metal::DiagnosticSegment::kQwen3EmbeddingToLayer0Qkv;
    return true;
  }
  if (name == "qkv") {
    out = metal::DiagnosticSegment::kQwen3Layer0Qkv;
    return true;
  }
  if (name == "out") {
    out = metal::DiagnosticSegment::kQwen3Layer0AttentionOutput;
    return true;
  }
  if (name == "gu") {
    out = metal::DiagnosticSegment::kQwen3Layer0GateUp;
    return true;
  }
  if (name == "sw-sep") {
    out = metal::DiagnosticSegment::kQwen3Layer0GateUpSeparateSwiGlu;
    return true;
  }
  if (name == "sw-fused") {
    out = metal::DiagnosticSegment::kQwen3Layer0GateUpFusedSwiGlu;
    return true;
  }
  if (name == "sw-down") {
    out = metal::DiagnosticSegment::kQwen3Layer0FusedSwiGluToDown;
    return true;
  }
  if (name == "down") {
    out = metal::DiagnosticSegment::kQwen3Layer0Down;
    return true;
  }
  if (name == "vocab") {
    out = metal::DiagnosticSegment::kQwen3TiedVocabulary;
    return true;
  }
  if (name == "vocab-handoff") {
    out = metal::DiagnosticSegment::kQwen3TiedVocabulary;
    return true;
  }
  if (name == "layer-attn") {
    out = metal::DiagnosticSegment::kLayerAttention;
    return true;
  }
  if (name == "embed-layer-attn") {
    out = metal::DiagnosticSegment::kEmbeddingToLayerAttention;
    return true;
  }
  if (name == "decoder") {
    out = metal::DiagnosticSegment::kDecoderStack;
    return true;
  }
  return false;
}

bool segment_uses_external_input(metal::DiagnosticSegment seg) noexcept {
  return seg != metal::DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm &&
         seg != metal::DiagnosticSegment::kQwen3EmbeddingToLayer0Qkv &&
         seg != metal::DiagnosticSegment::kEmbeddingToLayerAttention &&
         seg != metal::DiagnosticSegment::kDecoderStack;
}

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
    } else if (arg == "--workload") {
      auto v = next_val(arg);
      if (!v) return false;
      if (!parse_workload(*v, opt.segment)) {
        std::cerr << "invalid --workload: " << *v << "\n";
        return false;
      }
      opt.workload_name = std::string(*v);
      opt.use_handoff_leases = (*v == "vocab-handoff");
    } else if (arg == "--x-file") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.x_file = fs::path(*v);
    } else if (arg == "--long-decode-tokens-file") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.long_decode_tokens_file = fs::path(*v);
    } else if (arg == "--ext-rows") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.ext_rows = static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--rows") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.active_rows = static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--m-seq") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.m_seq = parse_csv_ids(*v);
    } else if (arg == "--use-row-indices") {
      opt.use_row_indices = true;
    } else if (arg == "--minimal-backing") {
      opt.minimal_backing = true;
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
    } else if (arg == "--decode-tail") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.decode_tail = static_cast<std::uint32_t>(std::stoul(std::string(*v)));
    } else if (arg == "--output-norm") {
      auto v = next_val(arg);
      if (!v) return false;
      if (*v == "default") {
        opt.output_norm_mode = metal::OutputNormMode::kDefault;
      } else if (*v == "standalone") {
        opt.output_norm_mode = metal::OutputNormMode::kStandalone;
      } else if (*v == "fused") {
        opt.output_norm_mode =
            metal::OutputNormMode::kFusedFinalResidualRmsNorm;
      } else {
        std::cerr << "invalid --output-norm: " << *v << "\n";
        return false;
      }
    } else if (arg == "--paths") {
      auto v = next_val(arg);
      if (!v) return false;
      opt.paths_filter = std::string(*v);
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

// Tool-owned copy of a completed submission, retained across slot reuse.
struct CaptureSlot {
  std::vector<std::byte> residual;
  std::vector<std::byte> normalized;
  std::vector<std::byte> primary;
  std::vector<std::byte> secondary;
  std::vector<std::uint64_t> projected_turn_ids;
  std::uint64_t submission_id = 0;
  std::uint32_t token_count = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t primary_cols = 0;
  Encoding primary_encoding = Encoding::kBF16;
  std::uint32_t secondary_cols = 0;
  Encoding secondary_encoding = Encoding::kBF16;
  std::size_t captured_bytes = 0;
  std::size_t primary_bytes = 0;
  std::size_t secondary_bytes = 0;
  std::size_t projected_turn_count = 0;
  metal::KernelSelectionMode resolved_mode =
      metal::KernelSelectionMode::kDefault;
  bool dispatch_skipped = false;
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
    std::size_t max_primary_bytes = 0;
    std::size_t max_secondary_bytes = 0;
    std::size_t max_projected_turns = 0;
  };

  void init(const InitSpec& spec) {
    const std::scoped_lock lock(mutex);
    slots.clear();
    slots.resize(spec.slot_count);
    for (CaptureSlot& s : slots) {
      s.residual.resize(spec.max_bytes_per_tensor);
      s.normalized.resize(spec.max_bytes_per_tensor);
      s.primary.resize(spec.max_primary_bytes);
      s.secondary.resize(spec.max_secondary_bytes);
      s.projected_turn_ids.resize(spec.max_projected_turns);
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
      s.primary_cols = 0;
      s.secondary_cols = 0;
      s.captured_bytes = 0;
      s.primary_bytes = 0;
      s.secondary_bytes = 0;
      s.projected_turn_count = 0;
      s.dispatch_skipped = false;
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
    const std::scoped_lock lock(self->mutex);
    target_slot->submission_id = view.submission_id;
    target_slot->token_count = view.token_count;
    target_slot->hidden_size = view.hidden_size;
    target_slot->primary_cols = view.primary_cols;
    target_slot->primary_encoding = view.primary_encoding;
    target_slot->secondary_cols = view.secondary_cols;
    target_slot->secondary_encoding = view.secondary_encoding;
    target_slot->resolved_mode = view.resolved_mode;
    target_slot->captured_bytes = 0;
    target_slot->primary_bytes = 0;
    target_slot->secondary_bytes = 0;
    target_slot->projected_turn_count = 0;
    target_slot->dispatch_skipped = view.dispatch_skipped;
    target_slot->complete = false;
    target_slot->overflow = false;

    if (!view.projected_turn_ids.empty()) {
      if (view.projected_turn_ids.size() >
          target_slot->projected_turn_ids.size()) {
        target_slot->overflow = true;
        return;
      }
      std::memcpy(target_slot->projected_turn_ids.data(),
                  view.projected_turn_ids.data(),
                  view.projected_turn_ids.size() * sizeof(std::uint64_t));
      target_slot->projected_turn_count = view.projected_turn_ids.size();
    }

    if (!view.residual_bf16.empty() || !view.normalized_bf16.empty()) {
      const auto elems =
          internal::checked_mul(static_cast<std::uint64_t>(view.token_count),
                                static_cast<std::uint64_t>(view.hidden_size));
      const auto expected_u64 =
          elems ? internal::checked_mul(*elems, 2ULL) : std::nullopt;
      if (!expected_u64 || view.residual_bf16.size() != *expected_u64 ||
          view.normalized_bf16.size() != *expected_u64) {
        target_slot->overflow = true;
        return;
      }
      const auto expected_bytes = static_cast<std::size_t>(*expected_u64);
      target_slot->captured_bytes = expected_bytes;
      if (do_record) {
        if (expected_bytes > target_slot->residual.size() ||
            expected_bytes > target_slot->normalized.size()) {
          target_slot->overflow = true;
          return;
        }
        std::memcpy(target_slot->residual.data(), view.residual_bf16.data(),
                    expected_bytes);
        std::memcpy(target_slot->normalized.data(), view.normalized_bf16.data(),
                    expected_bytes);
      }
    }

    if (view.primary_cols > 0) {
      const std::uint64_t eb =
          view.primary_encoding == Encoding::kF32 ? 4ULL : 2ULL;
      const auto expected_p = internal::checked_mul(
          static_cast<std::uint64_t>(view.token_count),
          static_cast<std::uint64_t>(view.primary_cols) * eb);
      if (!expected_p || view.primary_output.size() != *expected_p) {
        target_slot->overflow = true;
        return;
      }
      const auto p_bytes = static_cast<std::size_t>(*expected_p);
      target_slot->primary_bytes = p_bytes;
      if (do_record) {
        if (p_bytes > target_slot->primary.size()) {
          target_slot->overflow = true;
          return;
        }
        std::memcpy(target_slot->primary.data(), view.primary_output.data(),
                    p_bytes);
      }
    }

    if (view.secondary_cols > 0) {
      const std::uint64_t eb =
          view.secondary_encoding == Encoding::kF32 ? 4ULL : 2ULL;
      const auto expected_s = internal::checked_mul(
          static_cast<std::uint64_t>(view.token_count),
          static_cast<std::uint64_t>(view.secondary_cols) * eb);
      if (!expected_s || view.secondary_output.size() != *expected_s) {
        target_slot->overflow = true;
        return;
      }
      const auto s_bytes = static_cast<std::size_t>(*expected_s);
      target_slot->secondary_bytes = s_bytes;
      if (do_record) {
        if (s_bytes > target_slot->secondary.size()) {
          target_slot->overflow = true;
          return;
        }
        std::memcpy(target_slot->secondary.data(), view.secondary_output.data(),
                    s_bytes);
      }
    }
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
    std::array<std::uint32_t, 4> output_ids{UINT32_MAX, UINT32_MAX, UINT32_MAX,
                                            UINT32_MAX};
    std::uint32_t output_count = 0;
    std::array<std::uint32_t, 4> staging_ids{UINT32_MAX, UINT32_MAX, UINT32_MAX,
                                             UINT32_MAX};
    std::uint32_t staging_count = 0;
  };

  struct OverrideItem {
    std::span<const std::uint32_t> ids;
    std::uint32_t row_count = 0;
  };

  explicit SegmentObserverExecutor(
      std::shared_ptr<const inference::BatchExecutor> inner,
      std::uint32_t invalid_id_value,
      const runtime::PreparedModel* fallback_prepared = nullptr,
      bool external_no_indices = false)
      : inner_(std::move(inner)),
        bad_id_buf_{invalid_id_value},
        fallback_prepared_(fallback_prepared),
        external_no_indices_(external_no_indices) {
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
      override_queue_[override_tail_] = OverrideItem{
          .ids = ids, .row_count = static_cast<std::uint32_t>(ids.size())};
      override_tail_ = (override_tail_ + 1U) % override_queue_.size();
      ++override_count_;
    }
  }

  void push_override_rows(std::uint32_t rows) {
    const std::scoped_lock lock(mutex_);
    if (override_count_ < override_queue_.size()) {
      override_queue_[override_tail_] =
          OverrideItem{.ids = {}, .row_count = rows};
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
    OverrideItem override_item{};
    bool has_override = false;
    RefusalProbe probe = RefusalProbe::kNone;
    {
      const std::scoped_lock lock(mutex_);
      if (override_count_ > 0) {
        override_item = override_queue_[override_head_];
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
      effective_row.input_tokens = override_item.ids;
      effective_row.valid_tokens = override_item.row_count;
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
        if (external_no_indices_) {
          // Mismatched input_tokens length triggers kInvalidArgument.
          bad_row.input_tokens = bad_id_buf_;
          bad_row.valid_tokens = 2;
          bad_row.padded_tokens = 2;
          bad_sub.total_valid_tokens = 2;
          bad_sub.total_padded_tokens = 2;
        } else {
          bad_row.input_tokens = bad_id_buf_;
          bad_row.valid_tokens = 1;
          bad_row.padded_tokens = 1;
          bad_sub.total_valid_tokens = 1;
          bad_sub.total_padded_tokens = 1;
        }
        bad_sub.rows = std::span<const inference::BatchRow>(&bad_row, 1U);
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
  bool external_no_indices_ = false;
  std::array<inference::BatchScratchLease, 16> fallback_leases_{};
  std::size_t fallback_lease_count_ = 0;

  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable std::array<OverrideItem, 16> override_queue_{};
  mutable std::size_t override_head_ = 0;
  mutable std::size_t override_tail_ = 0;
  mutable std::size_t override_count_ = 0;
  mutable std::array<std::uint64_t, 16> override_sub_ids_{};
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
                         const std::vector<std::string>& program_assets,
                         const Options& opt,
                         std::uint32_t effective_ext_rows = 0) {
  if (!cap.complete || cap.overflow) {
    std::cerr << "refusing export: capture incomplete or overflowed "
                 "(complete="
              << cap.complete << " overflow=" << cap.overflow << ")\n";
    return false;
  }
  if (!ids.empty() && cap.token_count != ids.size()) {
    std::cerr << "refusing export: captured token_count (" << cap.token_count
              << ") != input ids count (" << ids.size() << ")\n";
    return false;
  }

  std::error_code ec;
  fs::create_directories(export_dir, ec);
  if (ec) {
    std::cerr << "failed to create export dir: " << export_dir << "\n";
    return false;
  }
  if (cap.captured_bytes > 0) {
    if (cap.captured_bytes > cap.residual.size() ||
        cap.captured_bytes > cap.normalized.size()) {
      std::cerr << "refusing export: residual/norm byte length mismatch\n";
      return false;
    }
    if (!write_binary(export_dir / "residual.bin",
                      std::span<const std::byte>(cap.residual.data(),
                                                 cap.captured_bytes)) ||
        !write_binary(export_dir / "normalized.bin",
                      std::span<const std::byte>(cap.normalized.data(),
                                                 cap.captured_bytes))) {
      std::cerr << "failed to write residual/normalized binary exports\n";
      return false;
    }
  }
  if (cap.primary_bytes > 0) {
    if (cap.primary_bytes > cap.primary.size() ||
        !write_binary(export_dir / "primary.bin",
                      std::span<const std::byte>(cap.primary.data(),
                                                 cap.primary_bytes))) {
      std::cerr << "failed to write primary binary export\n";
      return false;
    }
  }
  if (cap.secondary_bytes > 0) {
    if (cap.secondary_bytes > cap.secondary.size() ||
        !write_binary(export_dir / "secondary.bin",
                      std::span<const std::byte>(cap.secondary.data(),
                                                 cap.secondary_bytes))) {
      std::cerr << "failed to write secondary binary export\n";
      return false;
    }
  }
  auto enc_str = [](Encoding e) -> const char* {
    return e == Encoding::kF32 ? "f32" : "bf16";
  };
  std::ofstream meta(export_dir / "meta.json", std::ios::trunc);
  if (!meta) {
    return false;
  }
  meta << "{\n";
  meta << "  \"workload\": \"" << opt.workload_name << "\",\n";
  meta << "  \"token_count\": " << cap.token_count << ",\n";
  meta << "  \"hidden_size\": " << cap.hidden_size << ",\n";
  meta << "  \"primary_cols\": " << cap.primary_cols << ",\n";
  meta << "  \"primary_encoding\": \"" << enc_str(cap.primary_encoding)
       << "\",\n";
  meta << "  \"secondary_cols\": " << cap.secondary_cols << ",\n";
  meta << "  \"secondary_encoding\": \"" << enc_str(cap.secondary_encoding)
       << "\",\n";
  meta << "  \"use_row_indices\": " << (opt.use_row_indices ? "true" : "false")
       << ",\n";
  meta << "  \"use_handoff_leases\": "
       << (opt.use_handoff_leases ? "true" : "false") << ",\n";
  meta << "  \"dispatch_skipped\": "
       << (cap.dispatch_skipped ? "true" : "false") << ",\n";
  meta << "  \"projected_turn_ids\": [";
  for (std::size_t i = 0; i < cap.projected_turn_count; ++i) {
    if (i > 0) meta << ", ";
    meta << cap.projected_turn_ids[i];
  }
  meta << "],\n";
  meta << "  \"external_input_rows\": " << effective_ext_rows << ",\n";
  meta << "  \"x_file\": \"" << opt.x_file.string() << "\",\n";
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
    const bool match =
        (b.residual_buffer_id == 0 ||
         contains(out_span, b.residual_buffer_id)) &&
        (b.norm_out_buffer_id == 0 ||
         contains(out_span, b.norm_out_buffer_id)) &&
        (b.primary_buffer_id == 0 || contains(out_span, b.primary_buffer_id)) &&
        (b.secondary_buffer_id == 0 ||
         contains(out_span, b.secondary_buffer_id)) &&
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
  std::uint32_t effective_ext_rows = 0;
};

bool run_alloc_positive_controls(MTL::Device* mtl_dev) {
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
      std::cerr << "alloc_probe: C INTERPOSER POSITIVE CONTROL FAILED "
                   "(c_calls="
                << c_calls << ", c_bytes=" << c_bytes
                << "; run with DYLD_INSERT_LIBRARIES="
                   "libmetallm_alloc_interpose.dylib)\n";
      return false;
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
      std::cerr << "alloc_probe: C++ NEW POSITIVE CONTROL FAILED\n";
      return false;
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
        std::cerr << "alloc_probe: device control buffer alloc failed\n";
        return false;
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
      std::cerr << "alloc_probe: DEVICE BACKING POSITIVE CONTROL FAILED\n";
      return false;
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
      std::cerr << "alloc_probe: command-heap control creation failed\n";
      return false;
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
      std::cerr << "alloc_probe: COMMAND-HEAP POSITIVE CONTROL FAILED "
                   "(before="
                << before_sz << ", after=" << after_sz << ")\n";
      return false;
    }
    std::cout << "alloc_probe: control_command_heap before=" << before_sz
              << "B after=" << after_sz << "B delta=" << (after_sz - before_sz)
              << "B PASS\n";
  }
  return true;
}

struct HandoffCompletionLatch {
  std::mutex mutex;
  std::condition_variable cv;
  std::uint64_t completed_id = 0;
  std::uint64_t completion_count = 0;
  inference::BatchCompletionStatus status{};
  std::array<inference::BatchRowOutcome, 16> outcomes{};

  void reset() {
    const std::scoped_lock lock(mutex);
    completed_id = 0;
    completion_count = 0;
    status = inference::BatchCompletionStatus{};
    for (auto& o : outcomes) {
      o = inference::BatchRowOutcome{};
    }
  }

  static void on_complete(
      void* ctx, inference::BatchSubmissionKey key,
      const inference::BatchCompletionStatus& completion) noexcept {
    auto* self = static_cast<HandoffCompletionLatch*>(ctx);
    const std::scoped_lock lock(self->mutex);
    self->status = completion;
    self->completed_id = key.id;
    ++self->completion_count;
    self->cv.notify_all();
  }

  bool wait_for_id(std::uint64_t target_id) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, kBoundedWaitTimeout,
                       [&]() noexcept { return completed_id == target_id; });
  }
};

// Stand-in prefill producer for exercising the real `InferenceEngine` and
// `HostScheduler` end-to-end with the real `MetalBatchExecutor` on
// `kProjectAndSample` without modifying scheduler semantics:
//  - On `kPrefill`: writes each turn's assigned MLX-LM final hidden row into
//    the scheduler's actual leased `BatchRow::handoff_lease` and completes
//    prefill without manufacturing any token.
//  - On `kProjectAndSample`: verifies zero consumed tokens and forwards the
//    unmodified `BatchSubmission` straight to `MetalBatchExecutor`.
class HandoffStandInExecutor final : public inference::BatchExecutor {
 public:
  HandoffStandInExecutor(std::shared_ptr<const inference::BatchExecutor> inner,
                         std::shared_ptr<const runtime::PreparedModel> prepared,
                         std::span<const std::byte> source_rows_bf16,
                         std::uint32_t row_bytes,
                         std::span<const std::uint32_t> turn_source_rows)
      : inner_(std::move(inner)),
        prepared_(std::move(prepared)),
        source_rows_bf16_(source_rows_bf16),
        row_bytes_(row_bytes),
        turn_source_rows_(turn_source_rows.begin(), turn_source_rows.end()) {}

  inference::BatchCapabilities capabilities() const override {
    return inner_->capabilities();
  }

  struct ObservedProjection {
    std::uint64_t submission_id = 0;
    std::vector<std::uint64_t> turn_ids;
    std::vector<std::uint32_t> source_rows;
  };

  std::vector<ObservedProjection> observed_projections() const {
    const std::scoped_lock lock(mutex_);
    return projections_;
  }

  bool saw_protocol_error() const {
    const std::scoped_lock lock(mutex_);
    return protocol_error_;
  }

  Result<void> submit_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const override {
    if (submission.phase == runtime::ExecutionPhase::kPrefill) {
      std::span<inference::BatchRowOutcome> outcomes = completion.outcomes();
      if (outcomes.size() < submission.rows.size()) {
        const std::scoped_lock lock(mutex_);
        protocol_error_ = true;
        return internal::fail_static(Stage::kInference,
                                     ErrorCode::kInconsistent,
                                     "prefill outcomes span too small");
      }
      for (std::size_t i = 0; i < submission.rows.size(); ++i) {
        const inference::BatchRow& row = submission.rows[i];
        std::uint32_t src_row = 0;
        {
          const std::scoped_lock lock(mutex_);
          auto it = turn_to_row_.find(row.turn_id);
          if (it == turn_to_row_.end()) {
            const std::size_t idx =
                next_turn_ordinal_++ % turn_source_rows_.size();
            src_row = turn_source_rows_[idx];
            turn_to_row_.emplace(row.turn_id, src_row);
          } else {
            src_row = it->second;
          }
        }
        if (row.is_final_chunk) {
          if (!row.handoff_lease.has_value()) {
            const std::scoped_lock lock(mutex_);
            protocol_error_ = true;
            return internal::fail_static(
                Stage::kInference, ErrorCode::kInconsistent,
                "final prefill chunk missing scheduler handoff_lease");
          }
          const std::size_t byte_off =
              static_cast<std::size_t>(src_row) * row_bytes_;
          if (byte_off + row_bytes_ > source_rows_bf16_.size()) {
            return internal::fail_static(Stage::kInference,
                                         ErrorCode::kInvalidArgument,
                                         "source row index out of range");
          }
          auto w = metal::write_diagnostic_handoff_row(
              *prepared_, *row.handoff_lease,
              source_rows_bf16_.subspan(byte_off, row_bytes_));
          if (!w) {
            const std::scoped_lock lock(mutex_);
            protocol_error_ = true;
            return w;
          }
        }
        outcomes[i].turn_id = row.turn_id;
        outcomes[i].slot_index = row.slot_index;
        outcomes[i].consumed_tokens = row.valid_tokens;
        outcomes[i].produced_token = false;
        outcomes[i].has_next_token_logits = false;
        outcomes[i].state_confirmed = true;
        outcomes[i].storage_generation = row.private_state.storage_generation;
        outcomes[i].owner_delta_count = 0;
      }
      inference::BatchCompletionStatus ok_status;
      ok_status.ok = true;
      completion.complete(ok_status);
      return {};
    }

    if (submission.phase == runtime::ExecutionPhase::kProjectAndSample) {
      ObservedProjection obs;
      obs.submission_id = submission.submission_id;
      if (submission.total_valid_tokens != 0 ||
          submission.total_padded_tokens != 0) {
        const std::scoped_lock lock(mutex_);
        protocol_error_ = true;
      }
      for (const inference::BatchRow& row : submission.rows) {
        if (row.phase != inference::BatchRowPhase::kProjectAndSample ||
            !row.input_tokens.empty() || row.valid_tokens != 0 ||
            row.padded_tokens != 0) {
          const std::scoped_lock lock(mutex_);
          protocol_error_ = true;
        }
        if (!row.uses_retained_logits) {
          obs.turn_ids.push_back(row.turn_id);
          const std::scoped_lock lock(mutex_);
          const auto it = turn_to_row_.find(row.turn_id);
          obs.source_rows.push_back(it != turn_to_row_.end() ? it->second : 0U);
        }
      }
      {
        const std::scoped_lock lock(mutex_);
        projections_.push_back(std::move(obs));
      }
      auto result = inner_->submit_batch(submission, std::move(completion));
      if (!result) {
        const std::scoped_lock lock(mutex_);
        protocol_error_ = true;
      }
      return result;
    }

    return inner_->submit_batch(submission, std::move(completion));
  }

 private:
  std::shared_ptr<const inference::BatchExecutor> inner_;
  std::shared_ptr<const runtime::PreparedModel> prepared_;
  std::span<const std::byte> source_rows_bf16_;
  std::uint32_t row_bytes_ = 0;
  std::vector<std::uint32_t> turn_source_rows_;

  mutable std::mutex mutex_;
  mutable std::size_t next_turn_ordinal_ = 0;
  mutable std::map<std::uint64_t, std::uint32_t> turn_to_row_;
  mutable std::vector<ObservedProjection> projections_;
  mutable bool protocol_error_ = false;
};

struct HandoffSuiteContext {
  const Options& opt;
  const models::ResolvedModel& resolved;
  const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok;
  const std::shared_ptr<const runtime::PreparedModel>& prepared;
  const std::shared_ptr<const inference::BatchExecutor>& batch_exec;
  const runtime::ExecutionPlan& exec_plan;
  CaptureState& capture;
  std::span<const std::byte> source_rows_bf16;
  std::uint32_t source_row_count = 0;
  std::uint32_t plan_max_batch = 16;
};

int run_projection_handoff_suite(const HandoffSuiteContext& ctx) {
  const Options& opt = ctx.opt;
  const std::uint32_t hidden =
      static_cast<std::uint32_t>(ctx.resolved.hidden_size);
  const std::uint32_t row_bytes = hidden * 2U;
  if (ctx.source_rows_bf16.size() < static_cast<std::size_t>(row_bytes) * 60U) {
    std::cerr << "vocab-handoff requires --x-file with at least 60 BF16 rows\n";
    return 1;
  }

  // Collect planned projection workspace + staging leases (slot 0) and planned
  // per-turn `kHandoff` leases from the immutable assessed `LoadPlan`.
  std::vector<inference::BatchScratchLease> base_proj_leases;
  std::vector<inference::BatchScratchLease> handoff_leases;
  for (const runtime::ScratchPlacement& p :
       ctx.prepared->plan().scratch_layout().placements) {
    if (p.target != runtime::ExecutionTarget::kMetal) {
      continue;
    }
    inference::BatchScratchLease lease{
        .buffer_id = p.buffer_id,
        .arena_id = p.arena_id,
        .offset = p.offset,
        .size_bytes = p.size_bytes,
        .phase = p.phase,
        .target = p.target,
        .role = p.role,
        .slot_index = p.slot_index,
    };
    if (p.phase == runtime::ExecutionPhase::kProjectAndSample &&
        p.slot_index == 0U &&
        (p.role == runtime::ScratchBufferRole::kOutputHandoff ||
         p.role == runtime::ScratchBufferRole::kStaging)) {
      base_proj_leases.push_back(lease);
    } else if (p.phase == runtime::ExecutionPhase::kHandoff &&
               p.role == runtime::ScratchBufferRole::kOutputHandoff) {
      handoff_leases.push_back(lease);
    }
  }
  std::sort(
      handoff_leases.begin(), handoff_leases.end(),
      [](const auto& a, const auto& b) { return a.slot_index < b.slot_index; });
  if (handoff_leases.size() < 4U) {
    std::cerr << "vocab-handoff requires at least 4 planned handoff slots (got "
              << handoff_leases.size() << ")\n";
    return 1;
  }

  auto stage_row = [&](std::size_t handoff_slot,
                       std::uint32_t src_row_idx) -> bool {
    const std::size_t off = static_cast<std::size_t>(src_row_idx) * row_bytes;
    auto ok = metal::write_diagnostic_handoff_row(
        *ctx.prepared, handoff_leases[handoff_slot],
        ctx.source_rows_bf16.subspan(off, row_bytes));
    if (!ok) {
      std::cerr << "write_diagnostic_handoff_row failed: "
                << ok.error().detail.view() << "\n";
      return false;
    }
    return true;
  };

  HandoffCompletionLatch latch;
  std::uint64_t next_sub_id = 1000;
  // Probe cold and steady-state execution before either correctness scenario.
  if (opt.alloc_probe) {
    // Initialize inputs without submitting work on the executor being measured.
    constexpr std::array<std::uint32_t, 5> input_rows = {3, 17, 29, 41, 53};
    for (std::size_t i = 0;
         i < std::min(input_rows.size(), handoff_leases.size()); ++i) {
      if (!stage_row(i, input_rows[i])) {
        return 1;
      }
    }
    auto* mtl_dev = MTL::CreateSystemDefaultDevice();
    if (mtl_dev == nullptr) {
      std::cerr << "alloc_probe: no Metal device\n";
      return 1;
    }
    if (!run_alloc_positive_controls(mtl_dev)) {
      mtl_dev->release();
      return 2;
    }

    const auto primed_sizes =
        metal::detail::query_metal_executor_allocator_sizes(*ctx.batch_exec);
    std::cout << "alloc_probe: primed_command_heaps slots="
              << primed_sizes.size() << " total=" << sum_u64(primed_sizes)
              << "B\n";

    // Pre-build reusable steady-state submissions outside measurement windows.
    std::vector<inference::BatchScratchLease> leases_m1 = base_proj_leases;
    leases_m1.push_back(handoff_leases[0]);
    std::vector<inference::BatchScratchLease> leases_m2 = base_proj_leases;
    leases_m2.push_back(handoff_leases[0]);
    leases_m2.push_back(handoff_leases[1]);
    std::vector<inference::BatchScratchLease> leases_m5 = base_proj_leases;
    for (std::size_t h = 0; h < 5U && h < handoff_leases.size(); ++h) {
      leases_m5.push_back(handoff_leases[h]);
    }

    std::array<inference::BatchRow, 5> rows_buf{};
    for (std::size_t h = 0; h < 5U && h < handoff_leases.size(); ++h) {
      rows_buf[h].turn_id = 1000ULL + h;
      rows_buf[h].slot_index = static_cast<std::uint32_t>(h);
      rows_buf[h].phase = inference::BatchRowPhase::kProjectAndSample;
      rows_buf[h].sample_next_token = true;
      rows_buf[h].handoff_lease = handoff_leases[h];
    }
    std::array<inference::BatchRow, 2> retained_rows{};
    retained_rows[0].turn_id = 2001ULL;
    retained_rows[0].phase = inference::BatchRowPhase::kProjectAndSample;
    retained_rows[0].uses_retained_logits = true;
    retained_rows[1].turn_id = 2002ULL;
    retained_rows[1].phase = inference::BatchRowPhase::kProjectAndSample;
    retained_rows[1].uses_retained_logits = true;

    inference::BatchRow missing_row{};
    missing_row.turn_id = 3001ULL;
    missing_row.phase = inference::BatchRowPhase::kProjectAndSample;
    missing_row.uses_retained_logits = false;
    missing_row.handoff_lease = std::nullopt;

    ctx.capture.record_bytes = false;

    auto run_one =
        [&](std::span<const inference::BatchRow> rspan,
            std::span<const inference::BatchScratchLease> lspan) -> bool {
      const std::uint64_t sid = next_sub_id++;
      latch.reset();
      inference::BatchSubmission sub{};
      sub.submission_id = sid;
      sub.model = &ctx.resolved;
      sub.prepared_model = ctx.prepared.get();
      sub.target = runtime::ExecutionTarget::kMetal;
      sub.phase = runtime::ExecutionPhase::kProjectAndSample;
      sub.rows = rspan;
      sub.scratch_leases = lspan;
      auto comp = inference::scheduler_internal::BatchCompletionFactory::make(
          &latch, &HandoffCompletionLatch::on_complete,
          inference::BatchSubmissionKey{.slot = 0, .id = sid},
          std::span<inference::BatchRowOutcome>(latch.outcomes.data(),
                                                rspan.size()));
      auto res = ctx.batch_exec->submit_batch(sub, std::move(comp));
      return res && latch.wait_for_id(sid) && latch.completion_count == 1U &&
             !latch.status.ok &&
             latch.status.error_code == ErrorCode::kUnsupported;
    };

    auto measure_window = [&](std::string_view label, auto&& fn) -> bool {
      const std::uint64_t dev_before = mtl_dev->currentAllocatedSize();
      const std::uint64_t heap_before = sum_u64(
          metal::detail::query_metal_executor_allocator_sizes(*ctx.batch_exec));
      diag::reset_stats();
      g_c_interpose_calls.store(0, std::memory_order_relaxed);
      g_c_interpose_bytes.store(0, std::memory_order_relaxed);
      g_cpp_new_calls.store(0, std::memory_order_relaxed);
      g_cpp_new_bytes.store(0, std::memory_order_relaxed);
      diag::begin_window();
      const bool fn_ok = fn();
      diag::end_window();
      const diag::AllocSnapshot snap = diag::snapshot_stats();
      const std::uint64_t dev_after = mtl_dev->currentAllocatedSize();
      const std::uint64_t heap_after = sum_u64(
          metal::detail::query_metal_executor_allocator_sizes(*ctx.batch_exec));
      const std::int64_t dev_delta = static_cast<std::int64_t>(dev_after) -
                                     static_cast<std::int64_t>(dev_before);
      const std::int64_t heap_delta = static_cast<std::int64_t>(heap_after) -
                                      static_cast<std::int64_t>(heap_before);
      const std::uint64_t new_calls =
          g_cpp_new_calls.load(std::memory_order_relaxed);
      const std::uint64_t new_bytes =
          g_cpp_new_bytes.load(std::memory_order_relaxed);

      std::uint64_t m_calls = 0;
      std::uint64_t m_bytes = 0;
      std::uint64_t bg_calls = 0;
      std::uint64_t bg_bytes = 0;
      std::uint64_t m_dev_calls = 0;
      std::uint64_t m_dev_bytes = 0;
      std::uint64_t fw_calls = 0;
      std::uint64_t fw_bytes = 0;
      diag::FirstSiteSnapshot first_m{};
      diag::FirstSiteSnapshot first_bg{};
      for (std::size_t ph = 0; ph < diag::kPhaseCount; ++ph) {
        const auto& m = snap.by_owner_phase[static_cast<std::size_t>(
            diag::AllocOwner::kMetallm)][ph];
        const auto& f = snap.by_owner_phase[static_cast<std::size_t>(
            diag::AllocOwner::kFramework)][ph];
        if (ph == static_cast<std::size_t>(diag::AllocPhase::kUnattributed)) {
          bg_calls += m.alloc_calls;
          bg_bytes += m.alloc_bytes;
          if (!first_bg.captured && m.first_site.captured) {
            first_bg = m.first_site;
          }
        } else {
          m_calls += m.alloc_calls;
          m_bytes += m.alloc_bytes;
          if (!first_m.captured && m.first_site.captured) {
            first_m = m.first_site;
          }
        }
        m_dev_calls += m.device_alloc_calls;
        m_dev_bytes += m.device_alloc_bytes;
        fw_calls += f.alloc_calls;
        fw_bytes += f.alloc_bytes;
      }
      const bool pass = fn_ok && new_calls == 0 && m_calls == 0 &&
                        m_bytes == 0 && m_dev_calls == 0 && m_dev_bytes == 0 &&
                        dev_delta == 0 && heap_delta == 0;
      std::cout << "alloc_probe [" << label << "]: cpp_new=" << new_calls << "/"
                << new_bytes << "B, metallm_phases=" << m_calls << "/"
                << m_bytes << "B, framework=" << fw_calls << "/" << fw_bytes
                << "B, unattributed_bg=" << bg_calls << "/" << bg_bytes
                << "B, device_hooks=" << m_dev_calls << "/" << m_dev_bytes
                << "B, mtl_allocated_delta=" << dev_delta
                << "B, cmd_heap_delta=" << heap_delta << "B "
                << (pass ? "PASS" : "FAIL") << "\n";
      if (m_calls > 0 && first_m.captured) {
        std::cout << "  first metallm alloc site (" << first_m.bytes
                  << " B): " << diag::symbolize_site(first_m) << "\n";
      }
      if (bg_calls > 0 && first_bg.captured) {
        std::cout << "  unattributed_bg site (" << first_bg.bytes
                  << " B): " << diag::symbolize_site(first_bg) << "\n";
      }
      return pass;
    };

    bool all_ok = true;
    // This is the first submission after command allocator priming.
    all_ok &= measure_window("metal4_handoff_first_use_m2", [&]() {
      return run_one(std::span<const inference::BatchRow>(rows_buf.data(), 2U),
                     leases_m2);
    });
    all_ok &= measure_window("metal4_handoff_m1", [&]() {
      for (int i = 0; i < 6; ++i) {
        if (!run_one(std::span<const inference::BatchRow>(rows_buf.data(), 1U),
                     leases_m1)) {
          return false;
        }
      }
      return true;
    });
    all_ok &= measure_window("metal4_handoff_m2_gather", [&]() {
      for (int i = 0; i < 6; ++i) {
        if (!run_one(std::span<const inference::BatchRow>(rows_buf.data(), 2U),
                     leases_m2)) {
          return false;
        }
      }
      return true;
    });
    if (handoff_leases.size() >= 5U && ctx.plan_max_batch >= 5U) {
      all_ok &= measure_window("metal4_handoff_m5_gather", [&]() {
        for (int i = 0; i < 6; ++i) {
          if (!run_one(
                  std::span<const inference::BatchRow>(rows_buf.data(), 5U),
                  leases_m5)) {
            return false;
          }
        }
        return true;
      });
    }
    all_ok &= measure_window("metal4_handoff_all_retained_skip", [&]() {
      for (int i = 0; i < 6; ++i) {
        if (!run_one(retained_rows, base_proj_leases)) {
          return false;
        }
      }
      return true;
    });
    all_ok &= measure_window("metal4_handoff_missing_refusal_retry", [&]() {
      const std::uint64_t sid = next_sub_id++;
      latch.reset();
      inference::BatchSubmission bad_sub{};
      bad_sub.submission_id = sid;
      bad_sub.model = &ctx.resolved;
      bad_sub.prepared_model = ctx.prepared.get();
      bad_sub.target = runtime::ExecutionTarget::kMetal;
      bad_sub.phase = runtime::ExecutionPhase::kProjectAndSample;
      bad_sub.rows = std::span<const inference::BatchRow>(&missing_row, 1U);
      bad_sub.scratch_leases = base_proj_leases;
      auto comp = inference::scheduler_internal::BatchCompletionFactory::make(
          &latch, &HandoffCompletionLatch::on_complete,
          inference::BatchSubmissionKey{.slot = 0, .id = sid},
          std::span<inference::BatchRowOutcome>(latch.outcomes.data(), 1U));
      auto bad_r = ctx.batch_exec->submit_batch(bad_sub, std::move(comp));
      // NOLINTNEXTLINE(bugprone-use-after-move)
      if (bad_r || !static_cast<bool>(comp)) {
        return false;
      }
      inference::BatchSubmission ok_sub = bad_sub;
      ok_sub.rows = std::span<const inference::BatchRow>(rows_buf.data(), 1U);
      ok_sub.scratch_leases = leases_m1;
      // NOLINTNEXTLINE(bugprone-use-after-move)
      auto ok_r = ctx.batch_exec->submit_batch(ok_sub, std::move(comp));
      return ok_r && latch.wait_for_id(sid) && latch.completion_count == 1U &&
             !latch.status.ok &&
             latch.status.error_code == ErrorCode::kUnsupported;
    });

    ctx.capture.record_bytes = true;
    mtl_dev->release();
    if (!all_ok) {
      return 1;
    }
  }

  // Real InferenceEngine / HostScheduler end-to-end zero-token
  // `kProjectAndSample` handoff verification with two concurrent turns.
  {
    const std::array<std::uint32_t, 2> sched_src_rows = {5U, 19U};
    auto stand_in = std::make_shared<HandoffStandInExecutor>(
        ctx.batch_exec, ctx.prepared, ctx.source_rows_bf16, row_bytes,
        sched_src_rows);
    inference::EngineConfig ecfg;
    ecfg.model = ctx.resolved;
    ecfg.tokenizer = ctx.prepared_tok;
    ecfg.prepared_model = ctx.prepared;
    ecfg.batch_executor = stand_in;
    auto engine = inference::InferenceEngine::create(std::move(ecfg));
    if (!engine) {
      std::cerr << "vocab-handoff engine create failed: "
                << engine.error().detail.view() << "\n";
      return 1;
    }

    ctx.capture.reset_captures();
    tokenizer::PromptMessage m1;
    m1.role = tokenizer::MessageRole::kUser;
    m1.content = "Turn alpha";
    tokenizer::PromptMessage m2;
    m2.role = tokenizer::MessageRole::kUser;
    m2.content = "Turn beta";
    const tokenizer::PromptMessage msgs1[1] = {m1};
    const tokenizer::PromptMessage msgs2[1] = {m2};
    inference::GenerationOptions gopt;
    gopt.max_output_tokens = 8;

    auto req1 = (*engine)->generate(msgs1, tokenizer::PromptOptions{}, gopt);
    auto req2 = (*engine)->generate(msgs2, tokenizer::PromptOptions{}, gopt);
    if (!req1 || !req2) {
      std::cerr << "vocab-handoff scheduler generate failed\n";
      return 1;
    }
    const inference::GenerationResult& r1 = req1->wait();
    const inference::GenerationResult& r2 = req2->wait();
    if (stand_in->saw_protocol_error() ||
        r1.finish_reason != inference::FinishReason::kError ||
        r1.error_code != ErrorCode::kUnsupported ||
        !r1.generated_token_ids.empty() ||
        r2.finish_reason != inference::FinishReason::kError ||
        r2.error_code != ErrorCode::kUnsupported ||
        !r2.generated_token_ids.empty()) {
      std::cerr << "vocab-handoff scheduler e2e contract violation "
                   "(r1_code="
                << static_cast<int>(r1.error_code)
                << " r2_code=" << static_cast<int>(r2.error_code)
                << " proto_err=" << stand_in->saw_protocol_error() << ")\n";
      return 1;
    }
    const auto observed = stand_in->observed_projections();
    // A refusal and the diagnostic stop after logits can both report
    // kUnsupported. Require a completed GPU capture for each submission.
    // The scheduler may batch both turns or issue two single-row projections.
    CaptureSlot combined;
    std::vector<std::uint32_t> sources;
    for (const auto& op : observed) {
      const CaptureSlot* cap =
          ctx.capture.find_by_submission_id(op.submission_id);
      if (cap == nullptr || cap->overflow || cap->dispatch_skipped ||
          cap->primary_encoding != Encoding::kF32 ||
          cap->primary_cols != ctx.resolved.vocabulary_size ||
          cap->token_count != op.turn_ids.size() ||
          cap->projected_turn_count != op.turn_ids.size() ||
          !std::equal(op.turn_ids.begin(), op.turn_ids.end(),
                      cap->projected_turn_ids.begin())) {
        std::cerr << "missing or mismatched scheduler logits for submission "
                  << op.submission_id << "\n";
        return 1;
      }
      sources.insert(sources.end(), op.source_rows.begin(),
                     op.source_rows.end());
      combined.projected_turn_ids.insert(combined.projected_turn_ids.end(),
                                         op.turn_ids.begin(),
                                         op.turn_ids.end());
      if (!opt.export_dir.empty()) {
        combined.primary.insert(combined.primary.end(), cap->primary.data(),
                                cap->primary.data() + cap->primary_bytes);
        combined.primary_cols = cap->primary_cols;
        combined.primary_encoding = cap->primary_encoding;
        combined.hidden_size = cap->hidden_size;
        combined.resolved_mode = cap->resolved_mode;
      }
    }
    if (combined.projected_turn_ids.size() != sched_src_rows.size() ||
        !std::is_permutation(sources.begin(), sources.end(),
                             sched_src_rows.begin(), sched_src_rows.end()) ||
        combined.projected_turn_ids[0] == combined.projected_turn_ids[1]) {
      std::cerr << "expected two distinct scheduler turns and source rows\n";
      return 1;
    }
    if (!opt.export_dir.empty()) {
      combined.token_count = static_cast<std::uint32_t>(sources.size());
      combined.projected_turn_count = sources.size();
      combined.primary_bytes = combined.primary.size();
      combined.complete = true;
      if (!export_capture_slot(opt.export_dir / "scheduler", combined, sources,
                               ctx.exec_plan.plan_id(),
                               ctx.exec_plan.program_assets(), opt,
                               ctx.source_row_count)) {
        return 1;
      }
    }
    std::cout << "vocab_handoff_scheduler_e2e: PASS (submissions="
              << observed.size() << ", turns_projected=" << sources.size()
              << ", zero_consumed_tokens=true, sampled_tokens=0)\n";
  }

  // Deterministic multi-turn matrix directly on the real
  // `MetalBatchExecutor` covering distinct handoffs, reversed turn order,
  // changing membership + retained logits, all-retained skip, missing handoff
  // refusal + same-completion retry, slot reuse, and TensorOps cutoffs.

  struct HandoffTurnSpec {
    std::uint64_t turn_id = 0;
    bool retained_logits = false;
    bool omit_handoff = false;
    std::size_t handoff_slot = 0;
    std::uint32_t src_row = 0;
  };

  auto submit_handoff_case = [&](std::string_view name,
                                 std::span<const HandoffTurnSpec> turns,
                                 bool expect_dispatch_skipped,
                                 const fs::path& export_sub_dir) -> bool {
    std::vector<inference::BatchRow> rows;
    rows.reserve(turns.size());
    std::vector<inference::BatchScratchLease> leases = base_proj_leases;
    std::vector<std::uint64_t> expected_turn_ids;
    std::vector<std::uint32_t> expected_src_rows;

    for (std::size_t i = 0; i < turns.size(); ++i) {
      const HandoffTurnSpec& t = turns[i];
      inference::BatchRow row{};
      row.turn_id = t.turn_id;
      row.slot_index = static_cast<std::uint32_t>(i);
      row.phase = inference::BatchRowPhase::kProjectAndSample;
      row.valid_tokens = 0;
      row.padded_tokens = 0;
      row.sample_next_token = true;
      row.uses_retained_logits = t.retained_logits;
      if (!t.retained_logits && !t.omit_handoff) {
        row.handoff_lease = handoff_leases[t.handoff_slot];
        leases.push_back(handoff_leases[t.handoff_slot]);
        expected_turn_ids.push_back(t.turn_id);
        expected_src_rows.push_back(t.src_row);
      }
      rows.push_back(row);
    }

    ctx.capture.reset_captures();
    latch.reset();
    const std::uint64_t sub_id = next_sub_id++;
    inference::BatchSubmission sub{};
    sub.submission_id = sub_id;
    sub.submission_slot = 0;
    sub.model = &ctx.resolved;
    sub.prepared_model = ctx.prepared.get();
    sub.target = runtime::ExecutionTarget::kMetal;
    sub.phase = runtime::ExecutionPhase::kProjectAndSample;
    sub.total_valid_tokens = 0;
    sub.total_padded_tokens = 0;
    sub.rows = rows;
    sub.scratch_leases = leases;

    auto completion =
        inference::scheduler_internal::BatchCompletionFactory::make(
            &latch, &HandoffCompletionLatch::on_complete,
            inference::BatchSubmissionKey{.slot = 0, .id = sub_id},
            std::span<inference::BatchRowOutcome>(latch.outcomes.data(),
                                                  rows.size()));
    auto res = ctx.batch_exec->submit_batch(sub, std::move(completion));
    if (!res) {
      std::cerr << "handoff case '" << name
                << "' submit failed: " << res.error().detail.view() << "\n";
      return false;
    }
    if (!latch.wait_for_id(sub_id) || latch.completion_count != 1U ||
        latch.status.ok || latch.status.error_code != ErrorCode::kUnsupported) {
      std::cerr << "handoff case '" << name
                << "' unexpected completion state (count="
                << latch.completion_count << " ok=" << latch.status.ok << ")\n";
      return false;
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (latch.outcomes[i].produced_token) {
        std::cerr << "handoff case '" << name
                  << "' unexpectedly manufactured a sampled token!\n";
        return false;
      }
    }

    const CaptureSlot* cap = ctx.capture.find_by_submission_id(sub_id);
    if (cap == nullptr || !cap->complete || cap->overflow) {
      std::cerr << "handoff case '" << name << "' capture missing/overflow\n";
      return false;
    }
    if (cap->dispatch_skipped != expect_dispatch_skipped ||
        cap->token_count != expected_turn_ids.size() ||
        cap->projected_turn_count != expected_turn_ids.size()) {
      std::cerr << "handoff case '" << name
                << "' capture metadata mismatch (skipped="
                << cap->dispatch_skipped << " M=" << cap->token_count
                << " turns=" << cap->projected_turn_count << ")\n";
      return false;
    }
    for (std::size_t i = 0; i < expected_turn_ids.size(); ++i) {
      if (cap->projected_turn_ids[i] != expected_turn_ids[i]) {
        std::cerr << "handoff case '" << name << "' turn_id mismatch at row "
                  << i << ": got " << cap->projected_turn_ids[i]
                  << ", expected " << expected_turn_ids[i] << "\n";
        return false;
      }
    }

    if (!export_sub_dir.empty() && !expect_dispatch_skipped) {
      if (!export_capture_slot(
              export_sub_dir, *cap, expected_src_rows, ctx.exec_plan.plan_id(),
              ctx.exec_plan.program_assets(), opt, ctx.source_row_count)) {
        return false;
      }
    }
    std::cout << "vocab_handoff[" << name << "]: PASS (M=" << cap->token_count
              << ", dispatch_skipped="
              << (cap->dispatch_skipped ? "true" : "false") << ")\n";
    return true;
  };

  // Stage distinct real MLX-LM rows into separate leased handoff slots.
  if (!stage_row(0, 3U) || !stage_row(1, 17U) || !stage_row(2, 29U) ||
      !stage_row(3, 41U)) {
    return 1;
  }

  // 1. Two distinct leased activations [turn 101 -> row 3, turn 202 -> row 17].
  {
    const std::array<HandoffTurnSpec, 2> turns = {{
        {.turn_id = 101, .handoff_slot = 0, .src_row = 3U},
        {.turn_id = 202, .handoff_slot = 1, .src_row = 17U},
    }};
    if (!submit_handoff_case("pair_ab", turns, false,
                             opt.export_dir.empty()
                                 ? fs::path{}
                                 : (opt.export_dir / "pair_ab"))) {
      return 1;
    }
  }

  // 2. Reversed turn order [turn 202 -> row 17, turn 101 -> row 3].
  {
    const std::array<HandoffTurnSpec, 2> turns = {{
        {.turn_id = 202, .handoff_slot = 1, .src_row = 17U},
        {.turn_id = 101, .handoff_slot = 0, .src_row = 3U},
    }};
    if (!submit_handoff_case("pair_ba_reversed", turns, false,
                             opt.export_dir.empty()
                                 ? fs::path{}
                                 : (opt.export_dir / "pair_ba_reversed"))) {
      return 1;
    }
  }

  // 3. Changing membership + retained logits in middle [303, 404(ret), 101].
  {
    const std::array<HandoffTurnSpec, 3> turns = {{
        {.turn_id = 303, .handoff_slot = 2, .src_row = 29U},
        {.turn_id = 404, .retained_logits = true},
        {.turn_id = 101, .handoff_slot = 0, .src_row = 3U},
    }};
    if (!submit_handoff_case(
            "membership_retained_mid", turns, false,
            opt.export_dir.empty()
                ? fs::path{}
                : (opt.export_dir / "membership_retained_mid"))) {
      return 1;
    }
  }

  // 4. All turns reuse retained logits -> skip GPU dispatch, 1 completion.
  {
    const std::array<HandoffTurnSpec, 2> turns = {{
        {.turn_id = 404, .retained_logits = true},
        {.turn_id = 505, .retained_logits = true},
    }};
    if (!submit_handoff_case("all_retained_skip", turns, true, fs::path{})) {
      return 1;
    }
  }

  // 5. Missing required handoff -> refused with unconsumed BatchCompletion,
  // followed by valid retry using the EXACT SAME BatchCompletion.
  {
    ctx.capture.reset_captures();
    latch.reset();
    const std::uint64_t sub_id = next_sub_id++;
    inference::BatchRow bad_row{};
    bad_row.turn_id = 606;
    bad_row.slot_index = 0;
    bad_row.phase = inference::BatchRowPhase::kProjectAndSample;
    bad_row.valid_tokens = 0;
    bad_row.padded_tokens = 0;
    bad_row.sample_next_token = true;
    bad_row.uses_retained_logits = false;
    bad_row.handoff_lease = std::nullopt;

    inference::BatchSubmission bad_sub{};
    bad_sub.submission_id = sub_id;
    bad_sub.submission_slot = 0;
    bad_sub.model = &ctx.resolved;
    bad_sub.prepared_model = ctx.prepared.get();
    bad_sub.target = runtime::ExecutionTarget::kMetal;
    bad_sub.phase = runtime::ExecutionPhase::kProjectAndSample;
    bad_sub.rows = std::span<const inference::BatchRow>(&bad_row, 1U);
    bad_sub.scratch_leases = base_proj_leases;

    auto completion =
        inference::scheduler_internal::BatchCompletionFactory::make(
            &latch, &HandoffCompletionLatch::on_complete,
            inference::BatchSubmissionKey{.slot = 0, .id = sub_id},
            std::span<inference::BatchRowOutcome>(latch.outcomes.data(), 1U));
    auto bad_res = ctx.batch_exec->submit_batch(bad_sub, std::move(completion));
    // NOLINTNEXTLINE(bugprone-use-after-move)
    const bool completion_preserved = static_cast<bool>(completion);
    if (bad_res || bad_res.error().code != ErrorCode::kInvalidArgument ||
        !completion_preserved || latch.completion_count != 0U) {
      std::cerr << "vocab_handoff[missing_handoff_retry]: refusal contract "
                   "failed!\n";
      return 1;
    }

    // Retry with the EXACT SAME unconsumed `completion` and slot 3 (row 41).
    inference::BatchRow good_row = bad_row;
    good_row.handoff_lease = handoff_leases[3];
    std::vector<inference::BatchScratchLease> good_leases = base_proj_leases;
    good_leases.push_back(handoff_leases[3]);
    inference::BatchSubmission good_sub = bad_sub;
    good_sub.rows = std::span<const inference::BatchRow>(&good_row, 1U);
    good_sub.scratch_leases = good_leases;

    // NOLINTNEXTLINE(bugprone-use-after-move)
    auto ok_res = ctx.batch_exec->submit_batch(good_sub, std::move(completion));
    if (!ok_res || !latch.wait_for_id(sub_id) || latch.completion_count != 1U ||
        latch.status.ok || latch.status.error_code != ErrorCode::kUnsupported ||
        latch.outcomes[0].produced_token) {
      std::cerr << "vocab_handoff[missing_handoff_retry]: valid retry failed\n";
      return 1;
    }
    const CaptureSlot* cap = ctx.capture.find_by_submission_id(sub_id);
    if (cap == nullptr || !cap->complete || cap->overflow ||
        cap->token_count != 1U || cap->projected_turn_count != 1U ||
        cap->projected_turn_ids[0] != 606ULL) {
      std::cerr << "vocab_handoff[missing_handoff_retry]: capture invalid\n";
      return 1;
    }
    if (!opt.export_dir.empty()) {
      const std::array<std::uint32_t, 1> src = {41U};
      if (!export_capture_slot(opt.export_dir / "missing_handoff_retry", *cap,
                               src, ctx.exec_plan.plan_id(),
                               ctx.exec_plan.program_assets(), opt,
                               ctx.source_row_count)) {
        return 1;
      }
    }
    std::cout << "vocab_handoff[missing_handoff_retry]: PASS (refused "
                 "kInvalidArgument with unconsumed completion + retry M=1)\n";
  }

  // 6. Reuse handoff slot 0 with updated activation row 53.
  if (!stage_row(0, 53U)) {
    return 1;
  }
  {
    const std::array<HandoffTurnSpec, 1> turns = {{
        {.turn_id = 707, .handoff_slot = 0, .src_row = 53U},
    }};
    if (!submit_handoff_case("slot_reuse_updated", turns, false,
                             opt.export_dir.empty()
                                 ? fs::path{}
                                 : (opt.export_dir / "slot_reuse_updated"))) {
      return 1;
    }
  }

  // 7. Multi-turn TensorOps-range handoffs (`M=5` and `M=9`) when planned.
  if (handoff_leases.size() >= 9U && ctx.plan_max_batch >= 9U) {
    const std::array<std::uint32_t, 9> rows9 = {2U,  5U,  11U, 17U, 23U,
                                                31U, 37U, 43U, 47U};
    for (std::size_t h = 0; h < 9U; ++h) {
      if (!stage_row(h, rows9[h])) {
        return 1;
      }
    }
    std::array<HandoffTurnSpec, 5> turns5{};
    for (std::size_t h = 0; h < 5U; ++h) {
      turns5[h] = HandoffTurnSpec{
          .turn_id = 801ULL + h, .handoff_slot = h, .src_row = rows9[h]};
    }
    if (!submit_handoff_case("handoff_m5", turns5, false,
                             opt.export_dir.empty()
                                 ? fs::path{}
                                 : (opt.export_dir / "handoff_m5"))) {
      return 1;
    }
    std::array<HandoffTurnSpec, 9> turns9{};
    for (std::size_t h = 0; h < 9U; ++h) {
      turns9[h] = HandoffTurnSpec{
          .turn_id = 901ULL + h, .handoff_slot = h, .src_row = rows9[h]};
    }
    if (!submit_handoff_case("handoff_m9", turns9, false,
                             opt.export_dir.empty()
                                 ? fs::path{}
                                 : (opt.export_dir / "handoff_m9"))) {
      return 1;
    }
  }

  return 0;
}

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

  if (!run_alloc_positive_controls(mtl_dev)) {
    mtl_dev->release();
    return 2;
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

  const bool uses_external_x = segment_uses_external_input(opt.segment);
  const std::uint32_t ext_limit =
      ctx.effective_ext_rows > 0 ? ctx.effective_ext_rows : plan_max_batch;
  const std::uint32_t invalid_id_sentinel =
      (uses_external_x && opt.use_row_indices)
          ? ext_limit
          : static_cast<std::uint32_t>(resolved.vocabulary_size);
  auto observer_b = std::make_shared<SegmentObserverExecutor>(
      batch_exec, invalid_id_sentinel, prepared.get(),
      uses_external_x && !opt.use_row_indices);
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
  const std::uint32_t id_mod =
      (uses_external_x && opt.use_row_indices)
          ? ext_limit
          : static_cast<std::uint32_t>(resolved.vocabulary_size);
  for (std::uint32_t i = 0; i < plan_max_batch; ++i) {
    max_batch_ids[i] = (i * 131U + 42U) % id_mod;
  }
  const std::array<std::uint32_t, 4> small_row_ids = {
      0U % ext_limit, 1U % ext_limit, 2U % ext_limit, 3U % ext_limit};
  auto prep_valid_override = [&](SegmentObserverExecutor& obs) {
    if (uses_external_x && opt.use_row_indices) {
      obs.push_override_ids(small_row_ids);
    }
  };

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
    prep_valid_override(*observer_a);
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
    prep_valid_override(*observer_a);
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
    prep_valid_override(*observer_a);
    prep_valid_override(*observer_b);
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
    prep_valid_override(*observer_a);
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
      prep_valid_override(*observer_a);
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
    if (uses_external_x && !opt.use_row_indices) {
      observer_a->push_override_rows(plan_max_batch);
    } else {
      observer_a->push_override_ids(max_batch_ids);
    }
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
    observer_a->clear_state();
    prep_valid_override(*observer_a);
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
    prep_valid_override(*observer_a);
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

int run_attention_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok);

int run_decoder_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok);

int run_full_model_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok);

int run_sampling_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok);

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

  // Read optional external BF16 activations once during startup.
  std::vector<std::byte> ext_input_bytes;
  std::uint32_t effective_ext_rows = opt.ext_rows;
  const bool uses_external_x = segment_uses_external_input(opt.segment);
  if (uses_external_x) {
    std::uint32_t k_dim = static_cast<std::uint32_t>(resolved->hidden_size);
    if (opt.segment == metal::DiagnosticSegment::kQwen3Layer0AttentionOutput) {
      k_dim = 2048U;
    } else if (opt.segment == metal::DiagnosticSegment::kQwen3Layer0Down) {
      k_dim = 3072U;
    }
    if (!opt.x_file.empty()) {
      std::ifstream in(opt.x_file, std::ios::binary | std::ios::ate);
      if (!in) {
        std::cerr << "failed to open --x-file: " << opt.x_file << "\n";
        return 1;
      }
      const auto sz = in.tellg();
      if (sz <= 0) {
        std::cerr << "--x-file is empty: " << opt.x_file << "\n";
        return 1;
      }
      in.seekg(0, std::ios::beg);
      ext_input_bytes.resize(static_cast<std::size_t>(sz));
      in.read(reinterpret_cast<char*>(ext_input_bytes.data()), sz);
      if (!in) {
        std::cerr << "failed to read --x-file: " << opt.x_file << "\n";
        return 1;
      }
      const std::uint64_t row_bytes = static_cast<std::uint64_t>(k_dim) * 2ULL;
      if (ext_input_bytes.size() % row_bytes != 0ULL) {
        std::cerr << "--x-file byte size " << ext_input_bytes.size()
                  << " is not divisible by K*2 (" << row_bytes << ")\n";
        return 1;
      }
      const auto file_rows =
          static_cast<std::uint32_t>(ext_input_bytes.size() / row_bytes);
      if (effective_ext_rows == 0U) {
        effective_ext_rows = file_rows;
      } else if (effective_ext_rows <= file_rows) {
        ext_input_bytes.resize(static_cast<std::size_t>(effective_ext_rows) *
                               row_bytes);
      } else {
        std::cerr << "--ext-rows (" << effective_ext_rows
                  << ") exceeds rows in --x-file (" << file_rows << ")\n";
        return 1;
      }
    } else if (effective_ext_rows == 0U) {
      effective_ext_rows = opt.max_batch;
    }
  }

  if (opt.workload_name == "full-model") {
    return run_full_model_oracle_suite(opt, *store, *resolved, *dev,
                                       *prepared_tok);
  }
  if (opt.workload_name == "sampling-oracle") {
    return run_sampling_oracle_suite(opt, *store, *resolved, *dev,
                                     *prepared_tok);
  }
  if (opt.segment == metal::DiagnosticSegment::kEmbeddingToLayerAttention ||
      opt.segment == metal::DiagnosticSegment::kLayerAttention) {
    return run_attention_oracle_suite(opt, *store, *resolved, *dev,
                                      *prepared_tok);
  }
  if (opt.segment == metal::DiagnosticSegment::kDecoderStack) {
    return run_decoder_oracle_suite(opt, *store, *resolved, *dev,
                                    *prepared_tok);
  }

  metal::MetalExecutionOptions exec_opts;
  exec_opts.selection_mode = opt.mode;
  exec_opts.max_in_flight_submissions = opt.max_in_flight;
  exec_opts.command_slots = opt.command_slots;
  exec_opts.diagnostic_segment = opt.segment;
  exec_opts.external_input_rows =
      opt.use_handoff_leases ? 0U : effective_ext_rows;
  exec_opts.use_row_indices = opt.use_row_indices;
  exec_opts.use_handoff_leases = opt.use_handoff_leases;
  exec_opts.minimal_legal_backing = opt.minimal_backing;
  auto metal_impl = metal::make_metal_execution(exec_opts);
  runtime::ExecutionRegistry registry;
  registry.add(metal_impl);

  runtime::WorkloadSettings settings;
  settings.worker_limit = opt.use_handoff_leases
                              ? std::max<std::uint32_t>(2U, opt.max_in_flight)
                              : std::max<std::uint32_t>(1U, opt.max_in_flight);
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
  // `max_batch_tokens` and `max_in_flight_submissions`.
  const std::uint32_t plan_max_batch =
      assessment.plan->settings().max_batch_tokens;
  const std::uint64_t h_dim = resolved->hidden_size;
  const std::uint64_t max_h_bytes =
      static_cast<std::uint64_t>(plan_max_batch) * h_dim * 2ULL;
  std::uint64_t max_pri_bytes = 0;
  std::uint64_t max_sec_bytes = 0;
  switch (opt.segment) {
    case metal::DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm:
    case metal::DiagnosticSegment::kNone:
      break;
    case metal::DiagnosticSegment::kQwen3EmbeddingToLayer0Qkv:
    case metal::DiagnosticSegment::kQwen3Layer0Qkv:
      max_pri_bytes =
          static_cast<std::uint64_t>(plan_max_batch) * 4096ULL * 2ULL;
      break;
    case metal::DiagnosticSegment::kQwen3Layer0AttentionOutput:
    case metal::DiagnosticSegment::kQwen3Layer0Down:
      max_pri_bytes = static_cast<std::uint64_t>(plan_max_batch) * h_dim * 2ULL;
      break;
    case metal::DiagnosticSegment::kQwen3Layer0GateUp:
      max_pri_bytes =
          static_cast<std::uint64_t>(plan_max_batch) * 6144ULL * 2ULL;
      break;
    case metal::DiagnosticSegment::kQwen3Layer0GateUpSeparateSwiGlu:
      max_sec_bytes =
          static_cast<std::uint64_t>(plan_max_batch) * 6144ULL * 2ULL;
      max_pri_bytes =
          static_cast<std::uint64_t>(plan_max_batch) * 3072ULL * 2ULL;
      break;
    case metal::DiagnosticSegment::kQwen3Layer0GateUpFusedSwiGlu:
      max_pri_bytes =
          static_cast<std::uint64_t>(plan_max_batch) * 3072ULL * 2ULL;
      break;
    case metal::DiagnosticSegment::kQwen3Layer0FusedSwiGluToDown:
      max_sec_bytes =
          static_cast<std::uint64_t>(plan_max_batch) * 3072ULL * 2ULL;
      max_pri_bytes = static_cast<std::uint64_t>(plan_max_batch) * h_dim * 2ULL;
      break;
    case metal::DiagnosticSegment::kQwen3TiedVocabulary:
      max_pri_bytes = static_cast<std::uint64_t>(plan_max_batch) *
                      resolved->vocabulary_size * 4ULL;
      break;
    case metal::DiagnosticSegment::kLayerAttention:
    case metal::DiagnosticSegment::kEmbeddingToLayerAttention:
    case metal::DiagnosticSegment::kDecoderStack:
      break;
  }

  // Declare `capture` BEFORE `batch_exec` and `engine` so callback storage
  // always outlives executor teardown on every normal and error exit path.
  CaptureState capture;
  capture.init(CaptureState::InitSpec{
      // Retain both scheduler turns until the engine requests have completed.
      .slot_count = opt.use_handoff_leases ? std::max(2U, opt.max_in_flight)
                                           : opt.max_in_flight,
      .max_bytes_per_tensor =
          uses_external_x ? 0U : static_cast<std::size_t>(max_h_bytes),
      .max_primary_bytes = static_cast<std::size_t>(max_pri_bytes),
      .max_secondary_bytes = static_cast<std::size_t>(max_sec_bytes),
      .max_projected_turns = opt.use_handoff_leases
                                 ? static_cast<std::size_t>(plan_max_batch)
                                 : 0U,
  });

  metal::MetalExecutorOptions exec_create_opts;
  exec_create_opts.capture_sink = metal::SegmentCaptureSink{
      .ctx = &capture,
      .on_capture = &CaptureState::on_capture,
  };
  if (!opt.use_handoff_leases) {
    exec_create_opts.external_input_bf16 = ext_input_bytes;
  }
  auto batch_exec =
      metal::create_metal_batch_executor(*prepared, exec_create_opts);
  if (!batch_exec) {
    std::cerr << "create_metal_batch_executor failed: "
              << batch_exec.error().detail.view() << "\n";
    return 1;
  }

  if (opt.use_handoff_leases) {
    return run_projection_handoff_suite(HandoffSuiteContext{
        .opt = opt,
        .resolved = *resolved,
        .prepared_tok = *prepared_tok,
        .prepared = *prepared,
        .batch_exec = *batch_exec,
        .exec_plan = *exec_plan,
        .capture = capture,
        .source_rows_bf16 = ext_input_bytes,
        .source_row_count = effective_ext_rows,
        .plan_max_batch = plan_max_batch,
    });
  }

  const std::uint32_t invalid_id_sentinel =
      (uses_external_x && opt.use_row_indices)
          ? effective_ext_rows
          : static_cast<std::uint32_t>(resolved->vocabulary_size);
  const bool ext_no_indices = (uses_external_x && !opt.use_row_indices);
  auto observer_a = std::make_shared<SegmentObserverExecutor>(
      *batch_exec, invalid_id_sentinel, nullptr, ext_no_indices);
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

  // 1a. Multi-M sequence export mode (verifies changing active batch size M
  // across submissions on the SAME prepared/reopened executor!).
  if (!opt.m_seq.empty()) {
    for (std::size_t idx = 0; idx < opt.m_seq.size(); ++idx) {
      const std::uint32_t m_val = opt.m_seq[idx];
      std::vector<std::uint32_t> seq_ids;
      capture.reset_captures();
      observer_a->clear_state();
      if (!uses_external_x) {
        seq_ids.resize(m_val);
        for (std::uint32_t k = 0; k < m_val; ++k) {
          seq_ids[k] = static_cast<std::uint32_t>((k * 997U + 13U) %
                                                  resolved->vocabulary_size);
        }
        observer_a->push_override_ids(seq_ids);
      } else if (opt.use_row_indices) {
        seq_ids.resize(m_val);
        for (std::uint32_t k = 0; k < m_val; ++k) {
          seq_ids[k] = (k * 7U + 3U) % effective_ext_rows;
        }
        observer_a->push_override_ids(seq_ids);
      } else {
        observer_a->push_override_rows(m_val);
      }
      auto req = (*engine)->generate(trigger_msgs, tokenizer::PromptOptions{},
                                     default_gen_opts);
      if (!req) {
        std::cerr << "m_seq[" << idx << "] M=" << m_val
                  << " generate failed: " << req.error().detail.view() << "\n";
        return 1;
      }
      const inference::GenerationResult& res = req->wait();
      if (res.finish_reason != inference::FinishReason::kError ||
          !res.has_error || res.error_code != ErrorCode::kUnsupported ||
          res.error_retryability != Retryability::kPermanent) {
        std::cerr << "m_seq[" << idx << "] M=" << m_val
                  << " unexpected status\n";
        return 1;
      }
      const std::uint64_t sub_id = observer_a->override_submission_id(0);
      const CaptureSlot* cap_slot = capture.find_by_submission_id(sub_id);
      if (cap_slot == nullptr || !cap_slot->complete || cap_slot->overflow ||
          cap_slot->token_count != m_val) {
        std::cerr << "m_seq[" << idx << "] M=" << m_val << " capture failed\n";
        return 1;
      }
      if (!opt.export_dir.empty()) {
        const fs::path sub_dir =
            opt.export_dir / ("m_" + std::to_string(m_val));
        if (!export_capture_slot(
                sub_dir, *cap_slot, seq_ids, exec_plan->plan_id(),
                exec_plan->program_assets(), opt, effective_ext_rows)) {
          return 1;
        }
      }
      std::cout << "m_seq: workload=" << opt.workload_name << " M=" << m_val
                << " primary_cols=" << cap_slot->primary_cols
                << " secondary_cols=" << cap_slot->secondary_cols << " OK\n";
    }
  }

  // 1b. Exact token-ID / row-count export mode through public `InferenceEngine`
  // + `SegmentObserverExecutor` (genuine coordinator leases & BatchCompletion).
  if (!opt.ids.empty() || opt.active_rows > 0) {
    capture.reset_captures();
    observer_a->clear_state();
    if (!opt.ids.empty()) {
      observer_a->push_override_ids(opt.ids);
    } else {
      observer_a->push_override_rows(opt.active_rows);
    }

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
      if (!export_capture_slot(
              opt.export_dir, *cap_slot, opt.ids, exec_plan->plan_id(),
              exec_plan->program_assets(), opt, effective_ext_rows)) {
        return 1;
      }
      std::cout << "exported: dir=" << opt.export_dir
                << " workload=" << opt.workload_name
                << " tokens=" << cap_slot->token_count
                << " primary_cols=" << cap_slot->primary_cols << " mode="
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
                exec_plan->plan_id(), exec_plan->program_assets(), opt,
                effective_ext_rows) ||
            !export_capture_slot(opt.export_dir / "second_317", *s2, id_second,
                                 exec_plan->plan_id(),
                                 exec_plan->program_assets(), opt,
                                 effective_ext_rows)) {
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
                                 exec_plan->program_assets(), opt,
                                 effective_ext_rows) ||
            !export_capture_slot(opt.export_dir / "second_317", *s2, id_second,
                                 exec_plan->plan_id(),
                                 exec_plan->program_assets(), opt,
                                 effective_ext_rows)) {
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
      if (!export_capture_slot(
              opt.export_dir, *cap_slot, prompt_ids, exec_plan->plan_id(),
              exec_plan->program_assets(), opt, effective_ext_rows)) {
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
          .max_bytes_per_tensor =
              uses_external_x ? 0U : static_cast<std::size_t>(max_h_bytes),
          .max_primary_bytes = static_cast<std::size_t>(max_pri_bytes),
          .max_secondary_bytes = static_cast<std::size_t>(max_sec_bytes),
      });
      metal::MetalExecutorOptions local_opts;
      local_opts.capture_sink = metal::SegmentCaptureSink{
          .ctx = &local_cap,
          .on_capture = &CaptureState::on_capture,
      };
      local_opts.external_input_bf16 = ext_input_bytes;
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
        .effective_ext_rows = effective_ext_rows,
    });
  }

  return 0;
}

int run_attention_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok) {
  if (opt.export_dir.empty()) {
    std::cerr << "embed-layer-attn requires --export-dir\n";
    return 1;
  }
  fs::create_directories(opt.export_dir);

  auto write_bin = [](const fs::path& p,
                      std::span<const std::byte> data) -> bool {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
  };

  struct AttnCapture {
    std::mutex mu;
    std::vector<std::byte> prepared_q;
    std::vector<std::byte> attn_out;
    std::vector<std::byte> o_proj_out;
    std::uint32_t token_count = 0;
    std::uint32_t q_cols = 0;
    std::uint32_t hidden_cols = 0;
    bool capture_failed = false;

    static void on_capture(void* ctx,
                           const metal::SegmentCaptureView& view) noexcept {
      auto* self = static_cast<AttnCapture*>(ctx);
      try {
        const std::scoped_lock lock(self->mu);
        self->token_count = view.token_count;
        self->q_cols = view.prepared_q_cols;
        self->hidden_cols = view.primary_cols;
        self->prepared_q.assign(view.prepared_q_bf16.begin(),
                                view.prepared_q_bf16.end());
        self->attn_out.assign(view.secondary_output.begin(),
                              view.secondary_output.end());
        self->o_proj_out.assign(view.primary_output.begin(),
                                view.primary_output.end());
      } catch (...) {
        self->capture_failed = true;
      }
    }
  };

  struct PreparedCase {
    std::string plan_id;
    bool reused_plan = false;
    std::uint32_t prepared_assets = 0;
    std::shared_ptr<const runtime::PreparedModel> prepared;
    std::shared_ptr<metal::AttentionSegmentRunner> runner;
    std::shared_ptr<metal::MetalCacheRuntime> cache_rt;
    std::unique_ptr<AttnCapture> cap;
  };

  struct PrepBudget {
    std::uint32_t max_context_tokens = 256U;
    std::uint64_t cache_budget_bytes = 256ULL << 20U;
  };

  auto prepare_case = [&](metal::KernelSelectionMode sel,
                          metal::AttentionDecodeMode dec, Encoding kv_enc,
                          runtime::CacheStorageAccess kv_acc,
                          std::uint32_t split_parts, bool reopen_only,
                          PrepBudget budget = {}) -> Result<PreparedCase> {
    metal::MetalExecutionOptions exec_opts{};
    exec_opts.execution_scope =
        metal::ExecutionScope::kEmbeddingToAttentionLayer;
    exec_opts.attention_layer_index = 0;
    exec_opts.selection_mode = sel;
    exec_opts.attention_decode_mode = dec;
    exec_opts.kv_cache_encoding = kv_enc;
    exec_opts.kv_cache_access = kv_acc;
    exec_opts.split_kv_partitions = split_parts;
    exec_opts.diagnostic_segment =
        metal::DiagnosticSegment::kEmbeddingToLayerAttention;

    auto metal_impl = metal::make_metal_execution(exec_opts);
    runtime::ExecutionRegistry reg;
    reg.add(metal_impl);

    runtime::WorkloadSettings settings{};
    settings.worker_limit = 4;
    settings.reserved_sessions = 4;
    settings.max_batch_tokens = 128;
    settings.max_context_tokens = budget.max_context_tokens;
    settings.cache_budget_bytes = budget.cache_budget_bytes;
    settings.ane_prefill = runtime::AnePrefillPolicy::kDisabled;
    settings.diagnostic_mode = true;

    const std::stop_source stop;
    std::optional<runtime::ExecutionPlan> plan;
    bool reused_plan = false;
    std::uint32_t prepared_assets = 0;
    if (reopen_only) {
      auto loaded = runtime::load_active_configuration(
          store, resolved, dev, reg, false, stop.get_token(),
          prepared_tok->resources());
      if (!loaded) return std::unexpected(loaded.error());
      reused_plan = true;
      plan = std::move(*loaded);
    } else {
      auto cfg =
          runtime::configure_model(store, resolved, dev, reg, settings,
                                   stop.get_token(), prepared_tok->resources());
      if (!cfg || !cfg->plan.has_value()) {
        return internal::fail(Stage::kPlanning, ErrorCode::kInconsistent,
                              cfg ? cfg->readiness.detail
                                  : std::string(cfg.error().detail.view()));
      }
      reused_plan = cfg->reused_plan;
      prepared_assets = cfg->program_assets_prepared;
      plan = std::move(*cfg->plan);
    }

    runtime::ReservationLedger ledger(dev.unified_memory_bytes,
                                      dev.recommended_max_working_set);
    const runtime::Assessment a =
        runtime::assess(*plan, resolved, dev, reg, ledger);
    if (a.status != runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      return internal::fail(Stage::kPlanning, ErrorCode::kInconsistent,
                            "assess failed for attention oracle case");
    }
    auto res = ledger.reserve(*a.plan);
    if (!res) return std::unexpected(res.error());
    auto prep = runtime::prepare(resolved, *a.plan, std::move(*res),
                                 *metal_impl, store, stop.get_token());
    if (!prep) return std::unexpected(prep.error());

    auto cap = std::make_unique<AttnCapture>();
    metal::MetalExecutorOptions eopts{};
    eopts.capture_sink = metal::SegmentCaptureSink{
        .ctx = cap.get(),
        .on_capture = &AttnCapture::on_capture,
    };
    auto runner = metal::AttentionSegmentRunner::create(*prep, eopts);
    if (!runner) return std::unexpected(runner.error());
    auto crt = metal::MetalCacheRuntime::create(*prep);
    if (!crt) return std::unexpected(crt.error());

    return PreparedCase{
        .plan_id = std::string(plan->plan_id()),
        .reused_plan = reused_plan,
        .prepared_assets = prepared_assets,
        .prepared = std::move(*prep),
        .runner = std::move(*runner),
        .cache_rt = std::move(*crt),
        .cap = std::move(cap),
    };
  };

  struct RowSpec {
    std::uint64_t turn_id = 1;
    std::uint32_t slot_index = 0;
    runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
    std::uint64_t backing_id = 1;
    std::uint64_t start_pos = 0;
    std::uint64_t pt_ver = 1;
    std::vector<std::uint32_t> tokens;
    std::vector<std::uint32_t> pages;
    std::vector<inference::BatchStateCopy> cow;
  };

  auto run_sub = [&](const PreparedCase& pc,
                     std::span<const RowSpec> specs) -> bool {
    if (specs.empty()) return false;
    const runtime::ExecutionPhase phase = specs.front().phase;
    std::vector<metal::AttentionSegmentRow> rows(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
      const RowSpec& s = specs[i];
      if (s.phase != phase) {
        std::cerr << "attention oracle mixed row phases in submission\n";
        return false;
      }
      rows[i].turn_id = s.turn_id;
      rows[i].slot_index = s.slot_index;
      rows[i].backing_id = s.backing_id;
      rows[i].start_position = s.start_pos;
      rows[i].valid_tokens = static_cast<std::uint32_t>(s.tokens.size());
      rows[i].padded_tokens = rows[i].valid_tokens;
      rows[i].page_table_version = s.pt_ver;
      rows[i].input_tokens = s.tokens;
      rows[i].page_table = s.pages;
      rows[i].pending_copies = s.cow;
    }
    metal::AttentionSegmentRequest req{};
    req.phase = phase;
    req.rows = rows;
    auto sr = pc.runner->execute(req);
    if (!sr) {
      std::cerr << "attention oracle execute failed: " << sr.error().detail
                << "\n";
      return false;
    }
    return !pc.cap->capture_failed;
  };

  // Gathers layer 0 K and V planes (first two planes of physical group 0) for
  // [0, count) into separate contiguous K and V host byte buffers.
  auto gather_l0_kv = [&](const PreparedCase& pc, std::uint32_t count,
                          std::span<const std::uint32_t> pages,
                          std::vector<std::byte>& out_k,
                          std::vector<std::byte>& out_v) -> bool {
    const auto& planes = pc.prepared->cache_planes();
    std::uint64_t row_bytes_all = 0;
    for (const auto& pl : planes) {
      if (pl.physical_group_id == 0U) {
        row_bytes_all += pl.row_stride_bytes;
      }
    }
    const std::uint64_t slot_cap = pc.cache_rt->staging_slot_capacity_bytes(0);
    const std::uint32_t chunk_cap = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1ULL, slot_cap / row_bytes_all));
    const std::uint64_t k_rb = planes[0].row_stride_bytes;
    const std::uint64_t v_rb = planes[1].row_stride_bytes;
    out_k.resize(static_cast<std::size_t>(count) * k_rb);
    out_v.resize(static_cast<std::size_t>(count) * v_rb);

    for (std::uint32_t start = 0; start < count;) {
      const std::uint32_t take = std::min(chunk_cap, count - start);
      const std::uint64_t bytes = row_bytes_all * take;
      auto lease = pc.cache_rt->acquire_staging_lease(bytes);
      if (!lease) return false;
      metal::CacheTransferDescriptor td{};
      td.op = metal::CacheTransferDescriptor::Op::kPagedGather;
      td.physical_group_id = 0U;
      td.start_token = start;
      td.valid_tokens = take;
      td.page_table_base_logical_page = 0;
      td.page_table = pages;
      td.staging_slot = lease->slot_index();
      td.staging_byte_length = bytes;
      if (!pc.cache_rt->execute_transfers(std::span(&td, 1)).has_value()) {
        return false;
      }
      // Planes are stored plane-major in gather staging: plane 0 [take rows],
      // plane 1 [take rows], ...
      const std::byte* base = lease->bytes().data();
      std::memcpy(out_k.data() + static_cast<std::size_t>(start) * k_rb, base,
                  static_cast<std::size_t>(take) * k_rb);
      std::memcpy(out_v.data() + static_cast<std::size_t>(start) * v_rb,
                  base + static_cast<std::size_t>(take) * k_rb,
                  static_cast<std::size_t>(take) * v_rb);
      start += take;
    }
    return true;
  };

  auto format_u32_list = [](std::span<const std::uint32_t> xs) {
    std::string s = "[";
    for (std::size_t i = 0; i < xs.size(); ++i) {
      if (i > 0) s += ",";
      s += std::to_string(xs[i]);
    }
    s += "]";
    return s;
  };

  // Real Qwen3-0.6B token sequences covering partial page tails and multi-page
  // context (all valid token IDs < 151936).
  const std::vector<std::uint32_t> seq_37 = {
      151644, 872,  198,  3838, 374,  279,  220,   17,   15,  15,
      339,    315,  9338, 323,  1246, 1558, 432,   1671, 304, 5484,
      11,     198,  785,  6864, 374,  459,  220,   19,   15,  11,
      481,    5707, 389,  279,  1495, 30,   151645};
  const std::vector<std::uint32_t> dec_4 = {198, 151644, 77091, 198};
  std::vector<std::uint32_t> seq_40(seq_37.begin(), seq_37.begin() + 36);
  seq_40.insert(seq_40.end(), dec_4.begin(), dec_4.end());

  auto export_simple_prefill =
      [&](const std::string& name, metal::KernelSelectionMode sel,
          Encoding kv_enc, runtime::CacheStorageAccess kv_acc, bool reopen_only,
          std::string* out_plan_id = nullptr) -> bool {
    auto pc = prepare_case(sel, metal::AttentionDecodeMode::kSinglePass, kv_enc,
                           kv_acc, 0, reopen_only);
    if (!pc) {
      std::cerr << name << " prepare failed: " << pc.error().detail << "\n";
      return false;
    }
    if (out_plan_id != nullptr) *out_plan_id = pc->plan_id;
    RowSpec r{};
    r.phase = runtime::ExecutionPhase::kPrefill;
    r.tokens = seq_37;
    r.pages = {0, 1, 2};
    if (!run_sub(*pc, std::span(&r, 1))) return false;
    std::vector<std::byte> k_buf;
    std::vector<std::byte> v_buf;
    if (!gather_l0_kv(*pc, 37, r.pages, k_buf, v_buf)) return false;

    const fs::path dir = opt.export_dir / name;
    fs::create_directories(dir);
    if (!write_bin(dir / "prepared_q.bin", pc->cap->prepared_q) ||
        !write_bin(dir / "attn_out.bin", pc->cap->attn_out) ||
        !write_bin(dir / "o_proj_out.bin", pc->cap->o_proj_out) ||
        !write_bin(dir / "k_cache.bin", k_buf) ||
        !write_bin(dir / "v_cache.bin", v_buf)) {
      return false;
    }
    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"" << name << "\",\"kind\":\"prefill\",\"kv_encoding\":\""
       << (kv_enc == Encoding::kF16 ? "f16" : "bf16") << "\",\"plan_id\":\""
       << pc->plan_id
       << "\",\"reused_plan\":" << (pc->reused_plan ? "true" : "false")
       << ",\"prepared_assets\":" << pc->prepared_assets
       << ",\"tokens\":" << format_u32_list(seq_37) << "}\n";
    return true;
  };

  std::string fused_plan_id;
  std::uint32_t exported_cases = 0;
  if (!export_simple_prefill("fresh_prefill_standalone_bf16",
                             metal::KernelSelectionMode::kStandalone,
                             Encoding::kBF16,
                             runtime::CacheStorageAccess::kPrivateGpu, false)) {
    return 1;
  }
  ++exported_cases;
  if (!export_simple_prefill(
          "fresh_prefill_standalone_f16",
          metal::KernelSelectionMode::kStandalone, Encoding::kF16,
          runtime::CacheStorageAccess::kSharedCpuGpu, false)) {
    return 1;
  }
  ++exported_cases;
  if (!export_simple_prefill(
          "fresh_prefill_fused_f16", metal::KernelSelectionMode::kFused,
          Encoding::kF16, runtime::CacheStorageAccess::kSharedCpuGpu, false)) {
    return 1;
  }
  ++exported_cases;
  if (!export_simple_prefill(
          "fresh_prefill_fused_bf16", metal::KernelSelectionMode::kFused,
          Encoding::kBF16, runtime::CacheStorageAccess::kPrivateGpu, false,
          &fused_plan_id)) {
    return 1;
  }
  ++exported_cases;
  // Reopen the immediately preceding active configuration strictly
  // (`reopen_only=true`).
  std::string reopened_plan_id;
  if (!export_simple_prefill(
          "reopen_persisted_plan", metal::KernelSelectionMode::kFused,
          Encoding::kBF16, runtime::CacheStorageAccess::kPrivateGpu, true,
          &reopened_plan_id)) {
    return 1;
  }
  ++exported_cases;
  if (reopened_plan_id != fused_plan_id) {
    std::cerr << "reopen_persisted_plan plan_id mismatch\n";
    return 1;
  }

  // Diagnostic invariant check: direct MetalBatchExecutor MUST refuse prefill
  // scratch leases submitted under ExecutionPhase::kDecode.
  {
    auto pc =
        prepare_case(metal::KernelSelectionMode::kFused,
                     metal::AttentionDecodeMode::kSinglePass, Encoding::kBF16,
                     runtime::CacheStorageAccess::kPrivateGpu, 0, false);
    if (!pc) return 1;
    auto direct_exec = metal::create_metal_batch_executor(pc->prepared);
    if (!direct_exec) return 1;
    std::vector<inference::BatchScratchLease> prefill_leases;
    for (const auto& p : pc->prepared->plan().scratch_layout().placements) {
      if (p.target == runtime::ExecutionTarget::kMetal &&
          p.phase == runtime::ExecutionPhase::kPrefill && p.slot_index == 0U) {
        prefill_leases.push_back(inference::BatchScratchLease{
            .buffer_id = p.buffer_id,
            .arena_id = p.arena_id,
            .offset = p.offset,
            .size_bytes = p.size_bytes,
            .phase = p.phase,
            .target = p.target,
            .role = p.role,
            .slot_index = p.slot_index,
        });
      }
    }
    const std::array<std::uint32_t, 1> tok = {198};
    const std::array<std::uint32_t, 1> pgs_arr = {0};
    inference::BatchPhysicalGroupBinding pg{};
    pg.physical_group_id = 0;
    pg.logical_page_tokens = 16;
    pg.page_table_version = 1;
    pg.page_table = pgs_arr;
    inference::BatchRow row{};
    row.turn_id = 1;
    row.slot_index = 0;
    row.phase = inference::BatchRowPhase::kDecodeStep;
    row.input_tokens = tok;
    row.start_position = 0;
    row.valid_tokens = 1;
    row.padded_tokens = 1;
    row.private_state.backing_id = 1;
    row.private_state.kv_block_tokens = 16;
    row.private_state.physical_groups = std::span(&pg, 1);
    inference::BatchRowOutcome out{};
    inference::BatchSubmission bad_sub{};
    bad_sub.submission_id = 9999;
    bad_sub.phase = runtime::ExecutionPhase::kDecode;
    bad_sub.target = runtime::ExecutionTarget::kMetal;
    bad_sub.prepared_model = pc->prepared.get();
    bad_sub.rows = std::span(&row, 1);
    bad_sub.scratch_leases = prefill_leases;
    bad_sub.total_valid_tokens = 1;
    bad_sub.total_padded_tokens = 1;
    auto dummy_pub = [](void*, inference::BatchSubmissionKey,
                        const inference::BatchCompletionStatus&) noexcept {};
    auto comp = inference::scheduler_internal::BatchCompletionFactory::make(
        nullptr, dummy_pub, inference::BatchSubmissionKey{0, 9999},
        std::span(&out, 1));
    auto res = (*direct_exec)->submit_batch(bad_sub, std::move(comp));
    // NOLINTNEXTLINE(bugprone-use-after-move)
    if (static_cast<bool>(comp)) {
      inference::scheduler_internal::BatchCompletionFactory::disarm(comp);
    }
    if (res.has_value() || res.error().code != ErrorCode::kInvalidArgument) {
      std::cerr << "expected kInvalidArgument when submitting kPrefill leases "
                   "for kDecode phase\n";
      return 1;
    }
  }

  // Resumed chunked prefill (11 + 17 + 8 = 36) + 4 real kDecode steps for
  // single-pass, split-KV p=4, and split-KV p=8.
  auto export_resumed_decode = [&](const std::string& name,
                                   metal::AttentionDecodeMode dec,
                                   std::uint32_t split_parts) -> bool {
    auto pc = prepare_case(
        metal::KernelSelectionMode::kFused, dec, Encoding::kBF16,
        runtime::CacheStorageAccess::kPrivateGpu, split_parts, false);
    if (!pc) {
      std::cerr << name << " prepare failed: " << pc.error().detail << "\n";
      return false;
    }
    std::vector<std::byte> all_q;
    std::vector<std::byte> all_attn;
    std::vector<std::byte> all_o;
    struct PartSpec {
      runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
      std::uint32_t start = 0;
      std::uint32_t len = 0;
      std::uint64_t pt_ver = 1;
      std::vector<std::uint32_t> pages;
    };
    auto run_part = [&](PartSpec part) -> bool {
      RowSpec r{};
      r.phase = part.phase;
      r.start_pos = part.start;
      r.pt_ver = part.pt_ver;
      r.tokens.assign(seq_40.begin() + part.start,
                      seq_40.begin() + part.start + part.len);
      r.pages = std::move(part.pages);
      if (!run_sub(*pc, std::span(&r, 1))) return false;
      all_q.insert(all_q.end(), pc->cap->prepared_q.begin(),
                   pc->cap->prepared_q.end());
      all_attn.insert(all_attn.end(), pc->cap->attn_out.begin(),
                      pc->cap->attn_out.end());
      all_o.insert(all_o.end(), pc->cap->o_proj_out.begin(),
                   pc->cap->o_proj_out.end());
      return true;
    };
    if (!run_part({runtime::ExecutionPhase::kPrefill, 0, 11, 1, {0}}) ||
        !run_part({runtime::ExecutionPhase::kPrefill, 11, 17, 2, {0, 1}}) ||
        !run_part({runtime::ExecutionPhase::kPrefill, 28, 8, 3, {0, 1, 2}}) ||
        !run_part({runtime::ExecutionPhase::kDecode, 36, 1, 3, {0, 1, 2}}) ||
        !run_part({runtime::ExecutionPhase::kDecode, 37, 1, 3, {0, 1, 2}}) ||
        !run_part({runtime::ExecutionPhase::kDecode, 38, 1, 3, {0, 1, 2}}) ||
        !run_part({runtime::ExecutionPhase::kDecode, 39, 1, 3, {0, 1, 2}})) {
      return false;
    }
    const std::vector<std::uint32_t> pages = {0, 1, 2};
    std::vector<std::byte> k_buf;
    std::vector<std::byte> v_buf;
    if (!gather_l0_kv(*pc, 40, pages, k_buf, v_buf)) return false;

    const fs::path dir = opt.export_dir / name;
    fs::create_directories(dir);
    if (!write_bin(dir / "prepared_q.bin", all_q) ||
        !write_bin(dir / "attn_out.bin", all_attn) ||
        !write_bin(dir / "o_proj_out.bin", all_o) ||
        !write_bin(dir / "k_cache.bin", k_buf) ||
        !write_bin(dir / "v_cache.bin", v_buf)) {
      return false;
    }
    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"" << name
       << "\",\"kind\":\"resumed_decode\",\"kv_encoding\":\"bf16\","
       << "\"tokens\":" << format_u32_list(seq_40) << "}\n";
    return true;
  };

  if (!export_resumed_decode("resumed_chunked_and_decode_single_pass",
                             metal::AttentionDecodeMode::kSinglePass, 0) ||
      !export_resumed_decode("decode_split_kv_p4",
                             metal::AttentionDecodeMode::kSplitKv, 4) ||
      !export_resumed_decode("decode_split_kv_p8",
                             metal::AttentionDecodeMode::kSplitKv, 8)) {
    return 1;
  }
  exported_cases += 3U;

  // Concurrent mixed-length decode (lengths 3, 21, 53 -> includes inactive
  // partitions under split_parts=8) with reordered batch [row2, row0, row1].
  {
    auto pc =
        prepare_case(metal::KernelSelectionMode::kFused,
                     metal::AttentionDecodeMode::kSplitKv, Encoding::kBF16,
                     runtime::CacheStorageAccess::kPrivateGpu, 8, false);
    if (!pc) return 1;
    std::vector<std::uint32_t> s0 = {151644, 872, 198, 3838};
    std::vector<std::uint32_t> s1(22);
    std::vector<std::uint32_t> s2(54);
    for (std::uint32_t i = 0; i < 22; ++i) s1[i] = 1000U + i * 37U;
    for (std::uint32_t i = 0; i < 54; ++i) s2[i] = 5000U + i * 53U;

    struct PrefillSeqSpec {
      std::uint32_t slot = 0;
      std::span<const std::uint32_t> full;
      std::vector<std::uint32_t> pages;
    };
    auto prefill_seq = [&](PrefillSeqSpec spec) -> bool {
      RowSpec r{};
      r.phase = runtime::ExecutionPhase::kPrefill;
      r.turn_id = 10 + spec.slot;
      r.slot_index = spec.slot;
      r.backing_id = 100 + spec.slot;
      r.tokens.assign(spec.full.begin(), spec.full.end() - 1);
      r.pages = std::move(spec.pages);
      return run_sub(*pc, std::span(&r, 1));
    };
    if (!prefill_seq({0, s0, {0}}) || !prefill_seq({1, s1, {1, 2}}) ||
        !prefill_seq({2, s2, {3, 4, 5, 6}})) {
      return 1;
    }

    // Reordered concurrent decode via real ExecutionPhase::kDecode:
    // [seq2 (len 53->54), seq0 (len 3->4), seq1 (len 21->22)].
    std::array<RowSpec, 3> batch{};
    batch[0].turn_id = 12;
    batch[0].slot_index = 2;
    batch[0].phase = runtime::ExecutionPhase::kDecode;
    batch[0].backing_id = 102;
    batch[0].start_pos = 53;
    batch[0].pt_ver = 1;
    batch[0].tokens = {s2[53]};
    batch[0].pages = {3, 4, 5, 6};

    batch[1].turn_id = 10;
    batch[1].slot_index = 0;
    batch[1].phase = runtime::ExecutionPhase::kDecode;
    batch[1].backing_id = 100;
    batch[1].start_pos = 3;
    batch[1].pt_ver = 1;
    batch[1].tokens = {s0[3]};
    batch[1].pages = {0};

    batch[2].turn_id = 11;
    batch[2].slot_index = 1;
    batch[2].phase = runtime::ExecutionPhase::kDecode;
    batch[2].backing_id = 101;
    batch[2].start_pos = 21;
    batch[2].pt_ver = 1;
    batch[2].tokens = {s1[21]};
    batch[2].pages = {1, 2};
    if (!run_sub(*pc, batch)) return 1;

    const fs::path dir = opt.export_dir / "concurrent_mixed_lengths_split_kv";
    fs::create_directories(dir);
    if (!write_bin(dir / "prepared_q.bin", pc->cap->prepared_q) ||
        !write_bin(dir / "attn_out.bin", pc->cap->attn_out) ||
        !write_bin(dir / "o_proj_out.bin", pc->cap->o_proj_out)) {
      return 1;
    }
    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"concurrent_mixed_lengths_split_kv\","
       << "\"kind\":\"concurrent_decode\",\"kv_encoding\":\"bf16\","
       << "\"rows\":[" << format_u32_list(s2) << "," << format_u32_list(s0)
       << "," << format_u32_list(s1) << "]}\n";
    ++exported_cases;
  }

  // Mid-page CoW fork at position 20 (page 0 full + 4 rows on page 1).
  {
    auto pc =
        prepare_case(metal::KernelSelectionMode::kFused,
                     metal::AttentionDecodeMode::kSinglePass, Encoding::kBF16,
                     runtime::CacheStorageAccess::kPrivateGpu, 0, false);
    if (!pc) return 1;
    const std::vector<std::uint32_t> prefix(seq_37.begin(),
                                            seq_37.begin() + 20);
    const std::vector<std::uint32_t> tail_a(seq_37.begin() + 20,
                                            seq_37.begin() + 28);
    const std::vector<std::uint32_t> tail_b = {2001, 2002, 2003, 2004,
                                               2005, 2006, 2007, 2008};

    RowSpec a0{};
    a0.phase = runtime::ExecutionPhase::kPrefill;
    a0.turn_id = 1;
    a0.slot_index = 0;
    a0.backing_id = 10;
    a0.start_pos = 0;
    a0.tokens = prefix;
    a0.pages = {0, 1};

    RowSpec a1{};
    a1.phase = runtime::ExecutionPhase::kPrefill;
    a1.turn_id = 1;
    a1.slot_index = 0;
    a1.backing_id = 10;
    a1.start_pos = 20;
    a1.tokens = tail_a;
    a1.pages = {0, 1};
    if (!run_sub(*pc, std::span(&a0, 1)) || !run_sub(*pc, std::span(&a1, 1))) {
      return 1;
    }

    RowSpec b_fork{};
    b_fork.phase = runtime::ExecutionPhase::kPrefill;
    b_fork.turn_id = 2;
    b_fork.slot_index = 1;
    b_fork.backing_id = 20;
    b_fork.start_pos = 20;
    b_fork.tokens = tail_b;
    b_fork.pages = {0, 2};
    b_fork.cow = {inference::BatchStateCopy{
        .kind = inference::BatchStateCopy::Kind::kPartialKvBlock,
        .physical_group_id = 0,
        .src_block_or_slot = 1,
        .dst_block_or_slot = 2,
        .valid_rows = 4,
    }};
    if (!run_sub(*pc, std::span(&b_fork, 1))) return 1;

    std::vector<std::byte> a_k;
    std::vector<std::byte> a_v;
    std::vector<std::byte> b_k;
    std::vector<std::byte> b_v;
    if (!gather_l0_kv(*pc, 28, a1.pages, a_k, a_v) ||
        !gather_l0_kv(*pc, 28, b_fork.pages, b_k, b_v)) {
      return 1;
    }
    const fs::path dir = opt.export_dir / "mid_page_cow_fork";
    fs::create_directories(dir);
    if (!write_bin(dir / "prepared_q.bin", pc->cap->prepared_q) ||
        !write_bin(dir / "attn_out.bin", pc->cap->attn_out) ||
        !write_bin(dir / "o_proj_out.bin", pc->cap->o_proj_out) ||
        !write_bin(dir / "a_k_cache.bin", a_k) ||
        !write_bin(dir / "a_v_cache.bin", a_v) ||
        !write_bin(dir / "b_k_cache.bin", b_k) ||
        !write_bin(dir / "b_v_cache.bin", b_v)) {
      return 1;
    }
    std::vector<std::uint32_t> full_a = prefix;
    full_a.insert(full_a.end(), tail_a.begin(), tail_a.end());
    std::vector<std::uint32_t> full_b = prefix;
    full_b.insert(full_b.end(), tail_b.begin(), tail_b.end());
    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"mid_page_cow_fork\",\"kind\":\"cow_fork\","
       << "\"kv_encoding\":\"bf16\",\"fork_pos\":20,"
       << "\"tokens_a\":" << format_u32_list(full_a)
       << ",\"tokens_b\":" << format_u32_list(full_b) << "}\n";
    ++exported_cases;
  }

  // Optional long-context decode export (e.g. 4096 prefill + 1 decode) driven
  // by caller-supplied token IDs file (--long-decode-tokens-file).
  if (!opt.long_decode_tokens_file.empty()) {
    std::ifstream tf(opt.long_decode_tokens_file);
    if (!tf) {
      std::cerr << "failed to open --long-decode-tokens-file: "
                << opt.long_decode_tokens_file << "\n";
      return 1;
    }
    const std::string raw((std::istreambuf_iterator<char>(tf)), {});
    std::string_view sv(raw);
    if (const std::size_t key_pos = sv.find("\"tokens\"");
        key_pos != std::string_view::npos) {
      const std::size_t lb = sv.find('[', key_pos);
      const std::size_t rb = (lb != std::string_view::npos)
                                 ? sv.find(']', lb)
                                 : std::string_view::npos;
      if (lb == std::string_view::npos || rb == std::string_view::npos) {
        std::cerr << "malformed JSON tokens array in "
                  << opt.long_decode_tokens_file << "\n";
        return 1;
      }
      sv = sv.substr(lb + 1, rb - lb - 1);
    }
    std::vector<std::uint32_t> long_tokens;
    std::size_t i = 0;
    while (i < sv.size()) {
      while (i < sv.size() &&
             !std::isdigit(static_cast<unsigned char>(sv[i]))) {
        ++i;
      }
      if (i >= sv.size()) break;
      std::uint64_t val = 0;
      while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
        val = val * 10ULL + static_cast<std::uint64_t>(sv[i] - '0');
        ++i;
      }
      if (val >= resolved.vocabulary_size) {
        std::cerr << "long-decode token ID out of vocab range: " << val << "\n";
        return 1;
      }
      long_tokens.push_back(static_cast<std::uint32_t>(val));
    }
    if (long_tokens.size() < 2U) {
      std::cerr << "--long-decode-tokens-file must contain at least 2 tokens\n";
      return 1;
    }
    const auto n_total = static_cast<std::uint32_t>(long_tokens.size());
    const std::uint32_t n_prefill = n_total - 1U;
    const std::uint32_t max_ctx =
        std::max<std::uint32_t>(4608U, n_total + 512U);
    const std::uint32_t total_pages = (n_total + 15U) / 16U;
    std::vector<std::uint32_t> all_pages(total_pages);
    for (std::uint32_t p = 0; p < total_pages; ++p) {
      all_pages[p] = p;
    }

    auto export_long_decode = [&](const std::string& name,
                                  metal::AttentionDecodeMode dec,
                                  std::uint32_t split_parts) -> bool {
      auto pc = prepare_case(
          metal::KernelSelectionMode::kFused, dec, Encoding::kBF16,
          runtime::CacheStorageAccess::kPrivateGpu, split_parts, false,
          PrepBudget{.max_context_tokens = max_ctx,
                     .cache_budget_bytes = 2ULL << 30U});
      if (!pc) {
        std::cerr << name << " prepare failed: " << pc.error().detail << "\n";
        return false;
      }
      std::vector<std::byte> all_q;
      std::vector<std::byte> all_attn;
      std::vector<std::byte> all_o;
      std::uint64_t pt_ver = 1;
      for (std::uint32_t start = 0; start < n_prefill; start += 128U) {
        const std::uint32_t len =
            std::min<std::uint32_t>(128U, n_prefill - start);
        const std::uint32_t pages_needed = (start + len + 15U) / 16U;
        RowSpec r{};
        r.phase = runtime::ExecutionPhase::kPrefill;
        r.start_pos = start;
        r.pt_ver = pt_ver++;
        r.tokens.assign(long_tokens.begin() + start,
                        long_tokens.begin() + start + len);
        r.pages.assign(all_pages.begin(), all_pages.begin() + pages_needed);
        if (!run_sub(*pc, std::span(&r, 1))) return false;
        all_q.insert(all_q.end(), pc->cap->prepared_q.begin(),
                     pc->cap->prepared_q.end());
        all_attn.insert(all_attn.end(), pc->cap->attn_out.begin(),
                        pc->cap->attn_out.end());
        all_o.insert(all_o.end(), pc->cap->o_proj_out.begin(),
                     pc->cap->o_proj_out.end());
      }
      // Final real kDecode step at position n_prefill.
      {
        RowSpec dec_r{};
        dec_r.phase = runtime::ExecutionPhase::kDecode;
        dec_r.start_pos = n_prefill;
        dec_r.pt_ver = pt_ver++;
        dec_r.tokens = {long_tokens[n_prefill]};
        dec_r.pages = all_pages;
        if (!run_sub(*pc, std::span(&dec_r, 1))) return false;
        all_q.insert(all_q.end(), pc->cap->prepared_q.begin(),
                     pc->cap->prepared_q.end());
        all_attn.insert(all_attn.end(), pc->cap->attn_out.begin(),
                        pc->cap->attn_out.end());
        all_o.insert(all_o.end(), pc->cap->o_proj_out.begin(),
                     pc->cap->o_proj_out.end());
      }

      std::vector<std::byte> k_buf;
      std::vector<std::byte> v_buf;
      if (!gather_l0_kv(*pc, n_total, all_pages, k_buf, v_buf)) return false;

      const fs::path dir = opt.export_dir / name;
      fs::create_directories(dir);
      if (!write_bin(dir / "prepared_q.bin", all_q) ||
          !write_bin(dir / "attn_out.bin", all_attn) ||
          !write_bin(dir / "o_proj_out.bin", all_o) ||
          !write_bin(dir / "k_cache.bin", k_buf) ||
          !write_bin(dir / "v_cache.bin", v_buf)) {
        return false;
      }
      std::ofstream mf(dir / "meta.json");
      mf << "{\"case\":\"" << name
         << "\",\"kind\":\"resumed_decode\",\"kv_encoding\":\"bf16\","
         << "\"tokens\":" << format_u32_list(long_tokens) << "}\n";
      return true;
    };

    if (!export_long_decode("long_decode_single_pass",
                            metal::AttentionDecodeMode::kSinglePass, 0) ||
        !export_long_decode("long_decode_split_kv_p16",
                            metal::AttentionDecodeMode::kSplitKv, 16)) {
      return 1;
    }
    exported_cases += 2U;
  }

  std::cout << "attention_oracle_suite: exported " << exported_cases
            << " cases to " << opt.export_dir << "\n";
  return 0;
}

int run_decoder_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok) {
  if (opt.export_dir.empty()) {
    std::cerr << "decoder requires --export-dir\n";
    return 1;
  }
  fs::create_directories(opt.export_dir);

  auto write_bin = [](const fs::path& p,
                      std::span<const std::byte> data) -> bool {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
  };

  auto format_u32_list = [](std::span<const std::uint32_t> xs) {
    std::string s = "[";
    for (std::size_t i = 0; i < xs.size(); ++i) {
      if (i > 0) s += ",";
      s += std::to_string(xs[i]);
    }
    s += "]";
    return s;
  };

  struct DecoderCapture {
    std::mutex mu;
    std::uint32_t token_count = 0;
    std::uint32_t hidden_cols = 0;
    std::uint32_t capture_layer = UINT32_MAX;
    std::vector<std::byte> final_out;
    std::vector<std::byte> layer_in;
    std::vector<std::byte> layer_in_norm;
    std::vector<std::byte> layer_post_attn_res;
    std::vector<std::byte> layer_ffn_norm;
    std::vector<std::byte> layer_out;
    std::vector<std::byte> next_in_norm;
    bool capture_failed = false;

    static void on_capture(void* ctx,
                           const metal::SegmentCaptureView& view) noexcept {
      auto* self = static_cast<DecoderCapture*>(ctx);
      try {
        const std::scoped_lock lock(self->mu);
        self->token_count = view.token_count;
        self->hidden_cols = view.primary_cols;
        self->capture_layer = view.decoder_capture_layer;
        self->final_out.assign(view.primary_output.begin(),
                               view.primary_output.end());
        self->layer_in.assign(view.decoder_layer_input_bf16.begin(),
                              view.decoder_layer_input_bf16.end());
        self->layer_in_norm.assign(view.decoder_layer_input_norm_bf16.begin(),
                                   view.decoder_layer_input_norm_bf16.end());
        self->layer_post_attn_res.assign(
            view.decoder_layer_post_attn_residual_bf16.begin(),
            view.decoder_layer_post_attn_residual_bf16.end());
        self->layer_ffn_norm.assign(view.decoder_layer_ffn_norm_bf16.begin(),
                                    view.decoder_layer_ffn_norm_bf16.end());
        self->layer_out.assign(view.decoder_layer_output_bf16.begin(),
                               view.decoder_layer_output_bf16.end());
        self->next_in_norm.assign(
            view.decoder_next_layer_input_norm_bf16.begin(),
            view.decoder_next_layer_input_norm_bf16.end());
      } catch (...) {
        self->capture_failed = true;
      }
    }
  };

  struct PreparedDecoderCase {
    std::string plan_id;
    bool reused_plan = false;
    std::uint32_t prepared_assets = 0;
    std::uint32_t layer_count = 0;
    std::uint64_t scratch_metal_bytes = 0;
    std::uint64_t kv_state_bytes = 0;
    std::uint64_t cmd_alloc_bytes = 0;
    std::uint64_t steady_metal_bytes = 0;
    std::shared_ptr<const runtime::PreparedModel> prepared;
    std::shared_ptr<metal::DecoderStackRunner> runner;
    std::shared_ptr<metal::MetalCacheRuntime> cache_rt;
    std::unique_ptr<DecoderCapture> cap;
  };

  struct CaseSpec {
    std::uint32_t layers = 0;
    metal::DecoderResidualMode residual_mode =
        metal::DecoderResidualMode::kDefault;
    std::uint32_t layers_per_cb = 0;
    metal::AttentionDecodeMode dec_mode = metal::AttentionDecodeMode::kDefault;
    std::uint32_t split_parts = 0;
    std::uint32_t capture_layer = UINT32_MAX;
    std::uint32_t max_context = 256;
    std::uint64_t cache_budget = 512ULL << 20U;
    bool reopen_only = false;
  };

  auto prepare_case = [&](const CaseSpec& cs) -> Result<PreparedDecoderCase> {
    metal::MetalExecutionOptions exec_opts{};
    exec_opts.execution_scope = metal::ExecutionScope::kDecoderStack;
    exec_opts.decoder_layer_count = cs.layers;
    exec_opts.decoder_residual_mode = cs.residual_mode;
    exec_opts.decoder_layers_per_command_buffer = cs.layers_per_cb;
    exec_opts.attention_decode_mode = cs.dec_mode;
    exec_opts.split_kv_partitions = cs.split_parts;
    exec_opts.kv_cache_encoding = Encoding::kBF16;
    exec_opts.kv_cache_access = runtime::CacheStorageAccess::kPrivateGpu;
    exec_opts.share_decoder_output_buffer = true;
    exec_opts.diagnostic_segment = metal::DiagnosticSegment::kDecoderStack;
    exec_opts.diagnostic_capture_layer = cs.capture_layer;

    auto metal_impl = metal::make_metal_execution(exec_opts);
    runtime::ExecutionRegistry reg;
    reg.add(metal_impl);

    runtime::WorkloadSettings settings{};
    settings.worker_limit = 4;
    settings.reserved_sessions = 4;
    settings.max_batch_tokens = 128;
    settings.max_context_tokens = cs.max_context;
    settings.cache_budget_bytes = cs.cache_budget;
    settings.ane_prefill = runtime::AnePrefillPolicy::kDisabled;
    settings.diagnostic_mode = true;

    const std::stop_source stop;
    std::optional<runtime::ExecutionPlan> plan;
    bool reused_plan = false;
    std::uint32_t prepared_assets = 0;
    if (cs.reopen_only) {
      auto loaded = runtime::load_active_configuration(
          store, resolved, dev, reg, false, stop.get_token(),
          prepared_tok->resources());
      if (!loaded) return std::unexpected(loaded.error());
      reused_plan = true;
      plan = std::move(*loaded);
    } else {
      auto cfg =
          runtime::configure_model(store, resolved, dev, reg, settings,
                                   stop.get_token(), prepared_tok->resources());
      if (!cfg || !cfg->plan.has_value()) {
        return internal::fail(Stage::kPlanning, ErrorCode::kInconsistent,
                              cfg ? cfg->readiness.detail
                                  : std::string(cfg.error().detail.view()));
      }
      reused_plan = cfg->reused_plan;
      prepared_assets = cfg->program_assets_prepared;
      plan = std::move(*cfg->plan);
    }

    runtime::ReservationLedger ledger(dev.unified_memory_bytes,
                                      dev.recommended_max_working_set);
    const runtime::Assessment a =
        runtime::assess(*plan, resolved, dev, reg, ledger);
    if (a.status != runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInconsistent,
          a.reasons.empty() ? "assess failed" : a.reasons.front().message);
    }
    auto res = ledger.reserve(*a.plan);
    if (!res) return std::unexpected(res.error());
    auto prep = runtime::prepare(resolved, *a.plan, std::move(*res),
                                 *metal_impl, store, stop.get_token());
    if (!prep) return std::unexpected(prep.error());

    auto cap = std::make_unique<DecoderCapture>();
    metal::MetalExecutorOptions eopts{};
    eopts.capture_sink = metal::SegmentCaptureSink{
        .ctx = cap.get(),
        .on_capture = &DecoderCapture::on_capture,
    };
    auto runner = metal::DecoderStackRunner::create(*prep, eopts);
    if (!runner) return std::unexpected(runner.error());
    auto crt = metal::MetalCacheRuntime::create(*prep);
    if (!crt) return std::unexpected(crt.error());

    std::uint64_t alloc_sum = 0;
    for (std::uint64_t v :
         metal::detail::query_decoder_runner_allocator_sizes(**runner)) {
      alloc_sum += v;
    }

    return PreparedDecoderCase{
        .plan_id = std::string(plan->plan_id()),
        .reused_plan = reused_plan,
        .prepared_assets = prepared_assets,
        .layer_count = (*runner)->layer_count(),
        .scratch_metal_bytes = a.plan->scratch_layout().total_metal_bytes,
        .kv_state_bytes = (*prep)->state_pool_bytes(),
        .cmd_alloc_bytes = alloc_sum,
        .steady_metal_bytes = a.plan->estimate().metal_steady_bytes,
        .prepared = std::move(*prep),
        .runner = std::move(*runner),
        .cache_rt = std::move(*crt),
        .cap = std::move(cap),
    };
  };

  auto run_rows = [&](const PreparedDecoderCase& pc,
                      runtime::ExecutionPhase phase,
                      std::span<const metal::DecoderStackRow> rows,
                      std::vector<std::byte>& out_buf) -> bool {
    std::uint32_t total = 0;
    for (const auto& r : rows) total += r.valid_tokens;
    out_buf.resize(static_cast<std::size_t>(total) *
                   static_cast<std::size_t>(resolved.hidden_size) * 2U);
    metal::DecoderStackRequest req{};
    req.phase = phase;
    req.rows = rows;
    req.output_bf16 = out_buf;
    auto st = pc.runner->execute(req);
    if (!st) {
      std::cerr << "decoder oracle execute failed: " << st.error().detail
                << "\n";
      return false;
    }
    return !pc.cap->capture_failed;
  };

  struct KvGatherSpec {
    std::uint32_t count = 0;
    std::span<const std::uint32_t> pages;
    std::span<const std::uint32_t> layers;
  };
  auto gather_layers_kv = [&](const PreparedDecoderCase& pc,
                              const KvGatherSpec& req,
                              const fs::path& dir) -> bool {
    const auto& planes = pc.prepared->cache_planes();
    std::vector<std::uint32_t> pg0_indices;
    std::uint64_t row_bytes_all = 0;
    for (std::uint32_t i = 0; i < planes.size(); ++i) {
      if (planes[i].physical_group_id == 0U) {
        pg0_indices.push_back(i);
        row_bytes_all += planes[i].row_stride_bytes;
      }
    }
    if (pg0_indices.empty() || row_bytes_all == 0ULL) return false;
    const std::uint64_t slot_cap = pc.cache_rt->staging_slot_capacity_bytes(0);
    const std::uint32_t chunk_cap = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1ULL, slot_cap / row_bytes_all));

    std::map<std::uint32_t, std::vector<std::byte>> k_out;
    std::map<std::uint32_t, std::vector<std::byte>> v_out;
    for (const std::uint32_t l : req.layers) {
      const std::size_t kpi = static_cast<std::size_t>(l) * 2U;
      const std::size_t vpi = kpi + 1U;
      if (vpi >= pg0_indices.size()) return false;
      const auto& kp = planes[pg0_indices[kpi]];
      const auto& vp = planes[pg0_indices[vpi]];
      k_out[l].resize(static_cast<std::size_t>(req.count) *
                      kp.row_stride_bytes);
      v_out[l].resize(static_cast<std::size_t>(req.count) *
                      vp.row_stride_bytes);
    }

    for (std::uint32_t start = 0; start < req.count;) {
      const std::uint32_t take = std::min(chunk_cap, req.count - start);
      const std::uint64_t bytes = row_bytes_all * take;
      auto lease = pc.cache_rt->acquire_staging_lease(bytes);
      if (!lease) return false;
      metal::CacheTransferDescriptor td{};
      td.op = metal::CacheTransferDescriptor::Op::kPagedGather;
      td.physical_group_id = 0U;
      td.start_token = start;
      td.valid_tokens = take;
      td.page_table_base_logical_page = 0;
      td.page_table = req.pages;
      td.staging_slot = lease->slot_index();
      td.staging_byte_length = bytes;
      if (!pc.cache_rt->execute_transfers(std::span(&td, 1)).has_value()) {
        return false;
      }
      const std::byte* base = lease->bytes().data();
      std::vector<std::size_t> plane_offsets(pg0_indices.size(), 0);
      std::size_t off = 0;
      for (std::size_t pi = 0; pi < pg0_indices.size(); ++pi) {
        plane_offsets[pi] = off;
        off += static_cast<std::size_t>(take) *
               planes[pg0_indices[pi]].row_stride_bytes;
      }
      for (const std::uint32_t l : req.layers) {
        const std::size_t kpi = static_cast<std::size_t>(l) * 2U;
        const std::size_t vpi = kpi + 1U;
        const std::uint64_t krb = planes[pg0_indices[kpi]].row_stride_bytes;
        const std::uint64_t vrb = planes[pg0_indices[vpi]].row_stride_bytes;
        std::memcpy(k_out[l].data() + static_cast<std::size_t>(start) * krb,
                    base + plane_offsets[kpi],
                    static_cast<std::size_t>(take) * krb);
        std::memcpy(v_out[l].data() + static_cast<std::size_t>(start) * vrb,
                    base + plane_offsets[vpi],
                    static_cast<std::size_t>(take) * vrb);
      }
      start += take;
    }

    for (const std::uint32_t l : req.layers) {
      if (!write_bin(dir / ("layer" + std::to_string(l) + "_k_cache.bin"),
                     k_out[l]) ||
          !write_bin(dir / ("layer" + std::to_string(l) + "_v_cache.bin"),
                     v_out[l])) {
        return false;
      }
    }
    return true;
  };

  const std::vector<std::uint32_t> seq_37 = {
      151644, 872,  198,  3838, 374,  279,  220,   17,   15,  15,
      339,    315,  9338, 323,  1246, 1558, 432,   1671, 304, 5484,
      11,     198,  785,  6864, 374,  459,  220,   19,   15,  11,
      481,    5707, 389,  279,  1495, 30,   151645};
  const std::vector<std::uint32_t> dec_4 = {198, 151644, 77091, 198};
  std::vector<std::uint32_t> seq_40(seq_37.begin(), seq_37.begin() + 36);
  seq_40.insert(seq_40.end(), dec_4.begin(), dec_4.end());

  std::uint32_t exported = 0;
  std::vector<std::string> mem_entries;

  auto export_prefill = [&](const std::string& name, const CaseSpec& cs,
                            std::span<const std::uint32_t> kv_layers,
                            std::string* out_plan_id = nullptr) -> bool {
    auto pc = prepare_case(cs);
    if (!pc) {
      std::cerr << name << " prepare failed: " << pc.error().detail << "\n";
      return false;
    }
    if (out_plan_id != nullptr) *out_plan_id = pc->plan_id;
    const std::vector<std::uint32_t> pages = {0, 1, 2};
    metal::DecoderStackRow r{};
    r.turn_id = 1;
    r.slot_index = 0;
    r.backing_id = 1;
    r.start_position = 0;
    r.valid_tokens = static_cast<std::uint32_t>(seq_37.size());
    r.padded_tokens = r.valid_tokens;
    r.page_table = pages;
    r.page_table_version = 1;
    r.input_tokens = seq_37;
    std::vector<std::byte> out_buf;
    if (!run_rows(*pc, runtime::ExecutionPhase::kPrefill, std::span(&r, 1),
                  out_buf)) {
      return false;
    }
    const fs::path dir = opt.export_dir / name;
    fs::create_directories(dir);
    if (!write_bin(dir / "final_hidden.bin", out_buf)) return false;
    if (!pc->cap->layer_in.empty()) {
      if (!write_bin(dir / "probe_layer_in.bin", pc->cap->layer_in) ||
          !write_bin(dir / "probe_layer_in_norm.bin", pc->cap->layer_in_norm) ||
          !write_bin(dir / "probe_layer_post_attn_res.bin",
                     pc->cap->layer_post_attn_res) ||
          !write_bin(dir / "probe_layer_ffn_norm.bin",
                     pc->cap->layer_ffn_norm) ||
          !write_bin(dir / "probe_layer_out.bin", pc->cap->layer_out)) {
        return false;
      }
      if (!pc->cap->next_in_norm.empty()) {
        if (!write_bin(dir / "probe_next_in_norm.bin", pc->cap->next_in_norm)) {
          return false;
        }
      }
    }
    if (!gather_layers_kv(
            *pc,
            KvGatherSpec{.count = static_cast<std::uint32_t>(seq_37.size()),
                         .pages = pages,
                         .layers = kv_layers},
            dir)) {
      return false;
    }
    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"" << name << "\",\"kind\":\"prefill\","
       << "\"layers\":" << pc->layer_count << ","
       << "\"residual_mode\":\""
       << metal::decoder_residual_mode_name(cs.residual_mode) << "\","
       << "\"layers_per_cb\":" << cs.layers_per_cb << ","
       << "\"capture_layer\":"
       << (cs.capture_layer < pc->layer_count ? std::to_string(cs.capture_layer)
                                              : "null")
       << ",\"has_next_norm\":"
       << (!pc->cap->next_in_norm.empty() ? "true" : "false") << ","
       << "\"kv_layers\":" << format_u32_list(kv_layers) << ","
       << "\"plan_id\":\"" << pc->plan_id << "\","
       << "\"reused_plan\":" << (pc->reused_plan ? "true" : "false") << ","
       << "\"prepared_assets\":" << pc->prepared_assets << ","
       << "\"tokens\":" << format_u32_list(seq_37) << "}\n";
    mem_entries.push_back(
        "{\"case\":\"" + name +
        "\",\"layers\":" + std::to_string(pc->layer_count) +
        ",\"scratch_metal_bytes\":" + std::to_string(pc->scratch_metal_bytes) +
        ",\"kv_state_bytes\":" + std::to_string(pc->kv_state_bytes) +
        ",\"cmd_alloc_bytes\":" + std::to_string(pc->cmd_alloc_bytes) +
        ",\"steady_metal_bytes\":" + std::to_string(pc->steady_metal_bytes) +
        "}");
    ++exported;
    return true;
  };

  auto export_resumed_decode =
      [&](const std::string& name, const CaseSpec& cs,
          std::span<const std::uint32_t> kv_layers) -> bool {
    auto pc = prepare_case(cs);
    if (!pc) {
      std::cerr << name << " prepare failed: " << pc.error().detail << "\n";
      return false;
    }
    const std::vector<std::uint32_t> pages = {0, 1, 2};
    std::vector<std::byte> all_out;
    std::vector<std::byte> all_post_attn;
    std::vector<std::byte> all_ffn_norm;
    std::vector<std::byte> all_layer_out;
    std::vector<std::byte> all_next_norm;
    auto append_cap = [&](const std::vector<std::byte>& out_buf) {
      all_out.insert(all_out.end(), out_buf.begin(), out_buf.end());
      all_post_attn.insert(all_post_attn.end(),
                           pc->cap->layer_post_attn_res.begin(),
                           pc->cap->layer_post_attn_res.end());
      all_ffn_norm.insert(all_ffn_norm.end(), pc->cap->layer_ffn_norm.begin(),
                          pc->cap->layer_ffn_norm.end());
      all_layer_out.insert(all_layer_out.end(), pc->cap->layer_out.begin(),
                           pc->cap->layer_out.end());
      all_next_norm.insert(all_next_norm.end(), pc->cap->next_in_norm.begin(),
                           pc->cap->next_in_norm.end());
    };

    std::uint32_t pos = 0;
    std::uint64_t pt_ver = 1;
    for (const std::uint32_t len : {11U, 17U, 8U}) {
      metal::DecoderStackRow r{};
      r.turn_id = 1;
      r.slot_index = 0;
      r.backing_id = 1;
      r.start_position = pos;
      r.valid_tokens = len;
      r.padded_tokens = len;
      r.page_table = pages;
      r.page_table_version = pt_ver++;
      r.input_tokens = std::span(seq_40.data() + pos, len);
      std::vector<std::byte> out_buf;
      if (!run_rows(*pc, runtime::ExecutionPhase::kPrefill, std::span(&r, 1),
                    out_buf)) {
        return false;
      }
      append_cap(out_buf);
      pos += len;
    }
    for (std::uint32_t d = 0; d < 4U; ++d) {
      const std::uint32_t tok = seq_40[pos];
      metal::DecoderStackRow r{};
      r.turn_id = 1;
      r.slot_index = 0;
      r.backing_id = 1;
      r.start_position = pos;
      r.valid_tokens = 1;
      r.padded_tokens = 1;
      r.page_table = pages;
      r.page_table_version = pt_ver++;
      r.input_tokens = std::span(&tok, 1);
      std::vector<std::byte> out_buf;
      if (!run_rows(*pc, runtime::ExecutionPhase::kDecode, std::span(&r, 1),
                    out_buf)) {
        return false;
      }
      append_cap(out_buf);
      ++pos;
    }

    const fs::path dir = opt.export_dir / name;
    fs::create_directories(dir);
    if (!write_bin(dir / "final_hidden.bin", all_out)) return false;
    if (!all_post_attn.empty()) {
      if (!write_bin(dir / "probe_layer_post_attn_res.bin", all_post_attn) ||
          !write_bin(dir / "probe_layer_ffn_norm.bin", all_ffn_norm) ||
          !write_bin(dir / "probe_layer_out.bin", all_layer_out)) {
        return false;
      }
      if (!all_next_norm.empty()) {
        if (!write_bin(dir / "probe_next_in_norm.bin", all_next_norm)) {
          return false;
        }
      }
    }
    if (!gather_layers_kv(
            *pc,
            KvGatherSpec{.count = static_cast<std::uint32_t>(seq_40.size()),
                         .pages = pages,
                         .layers = kv_layers},
            dir)) {
      return false;
    }
    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"" << name << "\",\"kind\":\"resumed_decode\","
       << "\"layers\":" << pc->layer_count << ","
       << "\"residual_mode\":\""
       << metal::decoder_residual_mode_name(cs.residual_mode) << "\","
       << "\"layers_per_cb\":" << cs.layers_per_cb << ","
       << "\"capture_layer\":"
       << (cs.capture_layer < pc->layer_count ? std::to_string(cs.capture_layer)
                                              : "null")
       << ",\"has_next_norm\":" << (!all_next_norm.empty() ? "true" : "false")
       << ",\"kv_layers\":" << format_u32_list(kv_layers) << ","
       << "\"tokens\":" << format_u32_list(seq_40) << "}\n";
    ++exported;
    return true;
  };

  if (opt.long_decode_tokens_file.empty()) {
    const std::array<std::uint32_t, 1> kv_l0 = {0U};
    const std::array<std::uint32_t, 2> kv_l01 = {0U, 1U};
    const std::array<std::uint32_t, 3> kv_l28 = {0U, 13U, 27U};

    // Milestone 1: 1 layer (layer 0).
    if (!export_prefill(
            "m1_l1_prefill_standalone",
            {.layers = 1,
             .residual_mode = metal::DecoderResidualMode::kStandalone,
             .capture_layer = 0},
            kv_l0) ||
        !export_prefill(
            "m1_l1_prefill_fused_rms",
            {.layers = 1,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .capture_layer = 0},
            kv_l0) ||
        !export_prefill(
            "m1_l1_prefill_fused_proj",
            {.layers = 1,
             .residual_mode =
                 metal::DecoderResidualMode::kFusedProjectionResidual,
             .capture_layer = 0},
            kv_l0) ||
        !export_resumed_decode(
            "m1_l1_resumed_decode",
            {.layers = 1,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .dec_mode = metal::AttentionDecodeMode::kSinglePass,
             .capture_layer = 0},
            kv_l0)) {
      return 1;
    }

    // Milestone 2: 2 adjacent layers (layers 0..1).
    if (!export_prefill(
            "m2_l2_prefill_standalone",
            {.layers = 2,
             .residual_mode = metal::DecoderResidualMode::kStandalone,
             .capture_layer = 0},
            kv_l01) ||
        !export_prefill(
            "m2_l2_prefill_fused_rms",
            {.layers = 2,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .capture_layer = 0},
            kv_l01) ||
        !export_prefill(
            "m2_l2_prefill_fused_proj",
            {.layers = 2,
             .residual_mode =
                 metal::DecoderResidualMode::kFusedProjectionResidual,
             .capture_layer = 0},
            kv_l01) ||
        !export_resumed_decode(
            "m2_l2_resumed_decode",
            {.layers = 2,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .dec_mode = metal::AttentionDecodeMode::kSinglePass,
             .capture_layer = 0},
            kv_l01)) {
      return 1;
    }

    // Milestone 3: All 28 resolved layers (decoder_layer_count = 0 -> 28).
    std::string default_plan_id;
    if (!export_prefill(
            "m3_l28_prefill_standalone",
            {.layers = 0,
             .residual_mode = metal::DecoderResidualMode::kStandalone,
             .capture_layer = 27},
            kv_l28) ||
        !export_prefill(
            "m3_l28_prefill_fused_rms",
            {.layers = 0,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .capture_layer = 27},
            kv_l28) ||
        !export_prefill(
            "m3_l28_prefill_fused_proj",
            {.layers = 0,
             .residual_mode =
                 metal::DecoderResidualMode::kFusedProjectionResidual,
             .capture_layer = 27},
            kv_l28) ||
        !export_prefill(
            "m3_l28_prefill_cb4",
            {.layers = 0,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .layers_per_cb = 4,
             .capture_layer = 27},
            kv_l28) ||
        !export_resumed_decode(
            "m3_l28_resumed_decode_single",
            {.layers = 0,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .dec_mode = metal::AttentionDecodeMode::kSinglePass,
             .capture_layer = 27},
            kv_l28) ||
        !export_resumed_decode(
            "m3_l28_resumed_decode_split_kv",
            {.layers = 0,
             .residual_mode = metal::DecoderResidualMode::kFusedResidualRmsNorm,
             .dec_mode = metal::AttentionDecodeMode::kSplitKv,
             .split_parts = 4,
             .capture_layer = 27},
            kv_l28) ||
        !export_prefill("m3_l28_prefill_default",
                        {.layers = 0,
                         .residual_mode = metal::DecoderResidualMode::kDefault,
                         .capture_layer = UINT32_MAX},
                        kv_l28, &default_plan_id) ||
        !export_prefill("m3_l28_reopen_persisted_plan",
                        {.layers = 0,
                         .residual_mode = metal::DecoderResidualMode::kDefault,
                         .capture_layer = UINT32_MAX,
                         .reopen_only = true},
                        kv_l28)) {
      return 1;
    }

    std::ofstream memf(opt.export_dir / "memory_stats.json");
    memf << "[\n";
    for (std::size_t i = 0; i < mem_entries.size(); ++i) {
      memf << "  " << mem_entries[i] << (i + 1U < mem_entries.size() ? "," : "")
           << "\n";
    }
    memf << "]\n";
  } else {
    // Long-context 28-layer prefill + decode from populated history.
    std::ifstream tf(opt.long_decode_tokens_file);
    if (!tf) {
      std::cerr << "failed to open --long-decode-tokens-file: "
                << opt.long_decode_tokens_file << "\n";
      return 1;
    }
    const std::string raw((std::istreambuf_iterator<char>(tf)), {});
    std::string_view sv(raw);
    if (const std::size_t kp = sv.find("\"tokens\"");
        kp != std::string_view::npos) {
      const std::size_t lb = sv.find('[', kp);
      const std::size_t rb = (lb != std::string_view::npos)
                                 ? sv.find(']', lb)
                                 : std::string_view::npos;
      if (lb == std::string_view::npos || rb == std::string_view::npos) {
        return 1;
      }
      sv = sv.substr(lb + 1, rb - lb - 1);
    }
    std::vector<std::uint32_t> long_tokens;
    for (std::size_t i = 0; i < sv.size();) {
      while (i < sv.size() &&
             !std::isdigit(static_cast<unsigned char>(sv[i]))) {
        ++i;
      }
      if (i >= sv.size()) break;
      std::uint64_t val = 0;
      while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
        val = val * 10ULL + static_cast<std::uint64_t>(sv[i] - '0');
        ++i;
      }
      long_tokens.push_back(static_cast<std::uint32_t>(val));
    }
    if (long_tokens.size() < 2U) return 1;
    const auto n_total = static_cast<std::uint32_t>(long_tokens.size());
    const std::uint32_t n_prefill = n_total - 1U;
    const std::uint32_t max_ctx =
        std::max<std::uint32_t>(4608U, n_total + 512U);
    const std::uint32_t total_pages = (n_total + 15U) / 16U;
    std::vector<std::uint32_t> all_pages(total_pages);
    for (std::uint32_t p = 0; p < total_pages; ++p) all_pages[p] = p;
    const std::array<std::uint32_t, 3> kv_l28 = {0U, 13U, 27U};

    auto export_long = [&](const std::string& name,
                           metal::AttentionDecodeMode dm_mode,
                           std::uint32_t sp) -> bool {
      auto pc = prepare_case(CaseSpec{
          .layers = 0,
          .residual_mode = metal::DecoderResidualMode::kDefault,
          .dec_mode = dm_mode,
          .split_parts = sp,
          .capture_layer = UINT32_MAX,
          .max_context = max_ctx,
          .cache_budget = 2ULL << 30U,
      });
      if (!pc) {
        std::cerr << name << " prepare failed: " << pc.error().detail << "\n";
        return false;
      }
      std::vector<std::byte> all_out;
      std::uint64_t pt_ver = 1;
      for (std::uint32_t start = 0; start < n_prefill; start += 128U) {
        const std::uint32_t len =
            std::min<std::uint32_t>(128U, n_prefill - start);
        const std::uint32_t pages_needed = (start + len + 15U) / 16U;
        metal::DecoderStackRow r{};
        r.turn_id = 1;
        r.slot_index = 0;
        r.backing_id = 1;
        r.start_position = start;
        r.valid_tokens = len;
        r.padded_tokens = len;
        r.page_table = std::span(all_pages.data(), pages_needed);
        r.page_table_version = pt_ver++;
        r.input_tokens = std::span(long_tokens.data() + start, len);
        std::vector<std::byte> out_buf;
        if (!run_rows(*pc, runtime::ExecutionPhase::kPrefill, std::span(&r, 1),
                      out_buf)) {
          return false;
        }
        all_out.insert(all_out.end(), out_buf.begin(), out_buf.end());
      }
      {
        const std::uint32_t tok = long_tokens[n_prefill];
        metal::DecoderStackRow r{};
        r.turn_id = 1;
        r.slot_index = 0;
        r.backing_id = 1;
        r.start_position = n_prefill;
        r.valid_tokens = 1;
        r.padded_tokens = 1;
        r.page_table = all_pages;
        r.page_table_version = pt_ver++;
        r.input_tokens = std::span(&tok, 1);
        std::vector<std::byte> out_buf;
        if (!run_rows(*pc, runtime::ExecutionPhase::kDecode, std::span(&r, 1),
                      out_buf)) {
          return false;
        }
        all_out.insert(all_out.end(), out_buf.begin(), out_buf.end());
      }
      const fs::path dir = opt.export_dir / name;
      fs::create_directories(dir);
      if (!write_bin(dir / "final_hidden.bin", all_out)) return false;
      if (!gather_layers_kv(
              *pc,
              KvGatherSpec{
                  .count = n_total, .pages = all_pages, .layers = kv_l28},
              dir)) {
        return false;
      }
      std::ofstream mf(dir / "meta.json");
      mf << "{\"case\":\"" << name << "\",\"kind\":\"long_decode\","
         << "\"layers\":" << pc->layer_count << ",\"kv_layers\":[0,13,27],"
         << "\"tokens\":" << format_u32_list(long_tokens) << "}\n";
      ++exported;
      return true;
    };

    if (!export_long("m3_l28_long_decode_single",
                     metal::AttentionDecodeMode::kSinglePass, 0) ||
        !export_long("m3_l28_long_decode_split_kv",
                     metal::AttentionDecodeMode::kSplitKv, 16)) {
      return 1;
    }
  }

  std::cout << "decoder_oracle_suite: exported " << exported << " cases to "
            << opt.export_dir << "\n";
  return 0;
}

int run_full_model_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok) {
  if (opt.export_dir.empty()) {
    std::cerr << "full-model requires --export-dir\n";
    return 1;
  }
  fs::create_directories(opt.export_dir);

  auto format_u32_list = [](std::span<const std::uint32_t> xs) {
    std::string s = "[";
    for (std::size_t i = 0; i < xs.size(); ++i) {
      if (i > 0) s += ",";
      s += std::to_string(xs[i]);
    }
    s += "]";
    return s;
  };

  auto lowest_id_argmax = [](std::span<const float> logits) -> std::uint32_t {
    if (logits.empty()) return 0U;
    std::uint32_t best_id = 0U;
    float best_val = logits[0];
    for (std::uint32_t i = 1; i < static_cast<std::uint32_t>(logits.size());
         ++i) {
      if (logits[i] > best_val) {
        best_val = logits[i];
        best_id = i;
      }
    }
    return best_id;
  };

  struct FullModelCapture {
    std::mutex mu;
    std::uint32_t vocab_size = 0;
    std::vector<float> raw_logits_f32;
    std::vector<std::uint32_t> selected_token_ids;
    std::vector<std::uint64_t> selected_turn_ids;
    bool capture_failed = false;

    static void on_capture(void* ctx,
                           const metal::SegmentCaptureView& view) noexcept {
      auto* self = static_cast<FullModelCapture*>(ctx);
      try {
        const std::scoped_lock lock(self->mu);
        self->vocab_size = view.vocab_size;
        self->raw_logits_f32.assign(view.raw_logits_f32.begin(),
                                    view.raw_logits_f32.end());
        self->selected_token_ids.assign(view.selected_token_ids.begin(),
                                        view.selected_token_ids.end());
        self->selected_turn_ids.assign(view.selected_turn_ids.begin(),
                                       view.selected_turn_ids.end());
      } catch (...) {
        self->capture_failed = true;
      }
    }
  };

  struct PreparedFullModel {
    std::string plan_id;
    bool reused_plan = false;
    std::shared_ptr<const runtime::PreparedModel> prepared;
    std::shared_ptr<metal::MetalPredictionRunner> runner;
    std::unique_ptr<FullModelCapture> cap;
  };

  struct PrepareFullArgs {
    metal::AttentionDecodeMode dec_mode = metal::AttentionDecodeMode::kDefault;
    std::uint32_t split_parts = 0;
    metal::OutputNormMode norm_mode = metal::OutputNormMode::kDefault;
    std::uint32_t max_context = 4608;
    std::uint64_t cache_budget = 2ULL << 30U;
  };
  auto prepare_runner =
      [&](const PrepareFullArgs& args) -> Result<PreparedFullModel> {
    metal::MetalExecutionOptions exec_opts{};
    exec_opts.execution_scope = metal::ExecutionScope::kFullModel;
    exec_opts.decoder_residual_mode = metal::DecoderResidualMode::kDefault;
    exec_opts.output_norm_mode = args.norm_mode;
    exec_opts.sampling_kernel_mode = metal::SamplingKernelMode::kDefault;
    exec_opts.attention_decode_mode = args.dec_mode;
    exec_opts.split_kv_partitions = args.split_parts;
    exec_opts.kv_cache_encoding = Encoding::kBF16;
    exec_opts.kv_cache_access = runtime::CacheStorageAccess::kPrivateGpu;
    exec_opts.enable_retained_logits = false;
    exec_opts.capture_full_model_logits = true;

    auto metal_impl = metal::make_metal_execution(exec_opts);
    runtime::ExecutionRegistry reg;
    reg.add(metal_impl);

    runtime::WorkloadSettings settings{};
    settings.worker_limit = 4;
    settings.reserved_sessions = 4;
    settings.max_batch_tokens = 128;
    settings.max_context_tokens = args.max_context;
    settings.cache_budget_bytes = args.cache_budget;
    settings.ane_prefill = runtime::AnePrefillPolicy::kDisabled;
    settings.diagnostic_mode = true;

    const std::stop_source stop;
    auto cfg =
        runtime::configure_model(store, resolved, dev, reg, settings,
                                 stop.get_token(), prepared_tok->resources());
    if (!cfg || !cfg->plan.has_value()) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInconsistent,
          cfg ? cfg->readiness.detail : std::string(cfg.error().detail.view()));
    }
    runtime::ReservationLedger ledger(dev.unified_memory_bytes,
                                      dev.recommended_max_working_set);
    const runtime::Assessment a =
        runtime::assess(*cfg->plan, resolved, dev, reg, ledger);
    if (a.status != runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInconsistent,
          a.reasons.empty() ? "assess failed" : a.reasons.front().message);
    }
    auto res = ledger.reserve(*a.plan);
    if (!res) return std::unexpected(res.error());
    auto prep = runtime::prepare(resolved, *a.plan, std::move(*res),
                                 *metal_impl, store, stop.get_token());
    if (!prep) return std::unexpected(prep.error());

    auto cap = std::make_unique<FullModelCapture>();
    metal::MetalExecutorOptions eopts{};
    eopts.capture_sink = metal::SegmentCaptureSink{
        .ctx = cap.get(),
        .on_capture = &FullModelCapture::on_capture,
    };
    auto runner = metal::MetalPredictionRunner::create(*prep, eopts);
    if (!runner) return std::unexpected(runner.error());

    return PreparedFullModel{
        .plan_id = std::string(cfg->plan->plan_id()),
        .reused_plan = cfg->reused_plan,
        .prepared = std::move(*prep),
        .runner = std::move(*runner),
        .cap = std::move(cap),
    };
  };

  // Parse token list from --long-decode-tokens-file, or tokenize a default
  // prompt if omitted (also exporting standalone vs fused parity check).
  std::vector<std::uint32_t> tokens;
  if (!opt.long_decode_tokens_file.empty()) {
    std::ifstream tf(opt.long_decode_tokens_file);
    if (!tf) {
      std::cerr << "failed to open --long-decode-tokens-file: "
                << opt.long_decode_tokens_file << "\n";
      return 1;
    }
    const std::string raw((std::istreambuf_iterator<char>(tf)), {});
    std::string_view sv(raw);
    if (const std::size_t kp = sv.find("\"tokens\"");
        kp != std::string_view::npos) {
      const std::size_t lb = sv.find('[', kp);
      const std::size_t rb = (lb != std::string_view::npos)
                                 ? sv.find(']', lb)
                                 : std::string_view::npos;
      if (lb == std::string_view::npos || rb == std::string_view::npos) {
        std::cerr << "malformed JSON tokens array\n";
        return 1;
      }
      sv = sv.substr(lb + 1, rb - lb - 1);
    }
    for (std::size_t i = 0; i < sv.size();) {
      while (i < sv.size() &&
             !std::isdigit(static_cast<unsigned char>(sv[i]))) {
        ++i;
      }
      if (i >= sv.size()) break;
      std::uint64_t val = 0;
      while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
        val = val * 10ULL + static_cast<std::uint64_t>(sv[i] - '0');
        ++i;
      }
      if (val >= resolved.vocabulary_size) {
        std::cerr << "token ID out of vocab range: " << val << "\n";
        return 1;
      }
      tokens.push_back(static_cast<std::uint32_t>(val));
    }
  } else {
    tokenizer::PromptMessage msg{};
    msg.role = tokenizer::MessageRole::kUser;
    msg.content =
        "The architectural contract for Metal 4 full-model inference separates "
        "prefill chunking from first-token projection and single-submission "
        "decode steps.";
    const tokenizer::PromptMessage msgs[1] = {msg};
    std::vector<std::uint32_t> buf(512);
    auto scratch = prepared_tok->create_scratch();
    auto enc = prepared_tok->encode_prompt(msgs, tokenizer::PromptOptions{},
                                           scratch, buf);
    if (!enc) {
      std::cerr << "encode_prompt failed: " << enc.error().detail.view()
                << "\n";
      return 1;
    }
    tokens.assign(enc->token_ids.begin(), enc->token_ids.end());
  }
  if (tokens.size() < 2U) {
    std::cerr << "full-model requires at least 2 tokens\n";
    return 1;
  }

  const auto n_total = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t decode_tail =
      std::min<std::uint32_t>(opt.decode_tail, n_total - 2U);
  const std::uint32_t n_prefill = n_total - 1U - decode_tail;
  const std::uint32_t max_ctx = std::max<std::uint32_t>(4608U, n_total + 512U);
  const std::uint32_t total_pages = (n_total + 15U) / 16U;
  std::vector<std::uint32_t> all_pages(total_pages);
  for (std::uint32_t p = 0; p < total_pages; ++p) all_pages[p] = p;

  auto export_one =
      [&](const std::string& case_name, const std::string& path_name,
          metal::AttentionDecodeMode dec_mode, std::uint32_t split_parts,
          metal::OutputNormMode norm_mode) -> bool {
    auto pm = prepare_runner(PrepareFullArgs{.dec_mode = dec_mode,
                                             .split_parts = split_parts,
                                             .norm_mode = norm_mode,
                                             .max_context = max_ctx,
                                             .cache_budget = 2ULL << 30U});
    if (!pm) {
      std::cerr << case_name << " prepare failed: " << pm.error().detail.view()
                << "\n";
      return false;
    }

    const fs::path dir = opt.export_dir / case_name;
    fs::create_directories(dir);
    std::ofstream logits_out(dir / "native_logits_f32.bin",
                             std::ios::binary | std::ios::trunc);
    if (!logits_out) {
      std::cerr << "failed to open logits output file in " << dir << "\n";
      return false;
    }

    std::vector<std::uint32_t> positions;
    std::vector<std::string> phases;
    std::vector<std::uint32_t> gpu_selected_ids;
    const std::uint32_t expected_rows = 1U + (n_total - n_prefill);
    positions.reserve(expected_rows);
    phases.reserve(expected_rows);
    gpu_selected_ids.reserve(expected_rows);

    metal::HandoffRowLease handoff;
    std::uint64_t pt_ver = 1;
    for (std::uint32_t start = 0; start < n_prefill; start += 128U) {
      const std::uint32_t len =
          std::min<std::uint32_t>(128U, n_prefill - start);
      const bool is_final = (start + len == n_prefill);
      const std::uint32_t pages_needed = (start + len + 15U) / 16U;
      metal::PredictionPrefillRow r{};
      r.turn_id = 1;
      r.slot_index = 0;
      r.backing_id = 1;
      r.start_position = start;
      r.valid_tokens = len;
      r.padded_tokens = len;
      r.is_final_chunk = is_final;
      r.page_table = std::span(all_pages.data(), pages_needed);
      r.page_table_version = pt_ver++;
      r.input_tokens = std::span(tokens.data() + start, len);
      r.handoff_out = is_final ? &handoff : nullptr;
      metal::PredictionRowResult pr_out{};
      auto pr =
          pm->runner->prefill_chunk(std::span(&r, 1), std::span(&pr_out, 1));
      if (!pr || pr_out.has_error) {
        std::cerr << case_name << " prefill_chunk failed at start=" << start
                  << ": " << (pr ? "row error" : pr.error().detail.view())
                  << "\n";
        return false;
      }
    }
    if (!handoff) {
      std::cerr << case_name << " final prefill did not yield handoff lease\n";
      return false;
    }

    auto record_step = [&](std::uint32_t pos, const char* phase_label,
                           std::uint32_t returned_token_id) -> bool {
      const std::scoped_lock lock(pm->cap->mu);
      if (pm->cap->capture_failed ||
          pm->cap->vocab_size != resolved.vocabulary_size ||
          pm->cap->raw_logits_f32.size() != resolved.vocabulary_size) {
        std::cerr << case_name << " capture mismatch at pos=" << pos
                  << " captured=" << pm->cap->raw_logits_f32.size()
                  << " vocab=" << resolved.vocabulary_size << "\n";
        return false;
      }
      for (float v : pm->cap->raw_logits_f32) {
        if (!std::isfinite(v)) {
          std::cerr << case_name << " non-finite native logit at pos=" << pos
                    << "\n";
          return false;
        }
      }
      const std::uint32_t expected_greedy =
          lowest_id_argmax(pm->cap->raw_logits_f32);
      if (returned_token_id != expected_greedy) {
        std::cerr << case_name << " native GPU greedy mismatch at pos=" << pos
                  << ": gpu=" << returned_token_id
                  << " argmax=" << expected_greedy << "\n";
        return false;
      }
      logits_out.write(
          reinterpret_cast<const char*>(pm->cap->raw_logits_f32.data()),
          static_cast<std::streamsize>(pm->cap->raw_logits_f32.size() *
                                       sizeof(float)));
      if (!logits_out) return false;
      positions.push_back(pos);
      phases.emplace_back(phase_label);
      gpu_selected_ids.push_back(returned_token_id);
      return true;
    };

    // Separate first-token projection + greedy selection submission.
    {
      inference::ResolvedSamplingPolicy greedy{};
      greedy.temperature = 0.0F;
      metal::PredictionSampleRow sr{};
      sr.turn_id = 1;
      sr.slot_index = 0;
      sr.handoff_row = &handoff;
      sr.sampling = greedy;
      metal::PredictionRowResult sr_out{};
      auto res = pm->runner->project_and_sample(std::span(&sr, 1),
                                                std::span(&sr_out, 1));
      if (!res || sr_out.has_error || !sr_out.produced_token) {
        std::cerr << case_name << " project_and_sample failed: "
                  << (res ? "row error" : res.error().detail.view()) << "\n";
        return false;
      }
      if (!record_step(n_prefill - 1U, "prefill_first_prediction",
                       sr_out.selected_token_id)) {
        return false;
      }
      handoff.release();
    }

    // Real single-submission decode steps consuming ground-truth tokens.
    for (std::uint32_t pos = n_prefill; pos < n_total; ++pos) {
      const std::uint32_t pages_needed = (pos + 1U + 15U) / 16U;
      inference::ResolvedSamplingPolicy greedy{};
      greedy.temperature = 0.0F;
      metal::PredictionDecodeRow dr{};
      dr.turn_id = 1;
      dr.slot_index = 0;
      dr.backing_id = 1;
      dr.start_position = pos;
      dr.input_token = tokens[pos];
      dr.page_table = std::span(all_pages.data(), pages_needed);
      dr.page_table_version = pt_ver++;
      dr.sampling = greedy;
      metal::PredictionRowResult dr_out{};
      auto res =
          pm->runner->decode_step(std::span(&dr, 1), std::span(&dr_out, 1));
      if (!res || dr_out.has_error || !dr_out.produced_token) {
        std::cerr << case_name << " decode_step failed at pos=" << pos << ": "
                  << (res ? "row error" : res.error().detail.view()) << "\n";
        return false;
      }
      if (!record_step(pos, "decode", dr_out.selected_token_id)) {
        return false;
      }
    }
    logits_out.close();

    std::ofstream mf(dir / "meta.json");
    mf << "{\"case\":\"" << case_name << "\",\"kind\":\"full_model_native\","
       << "\"attention_path\":\"" << path_name << "\","
       << "\"output_norm_mode\":\"" << metal::output_norm_mode_name(norm_mode)
       << "\","
       << "\"layers\":" << resolved.layers.size() << ","
       << "\"vocab_size\":" << resolved.vocabulary_size << ","
       << "\"n_total\":" << n_total << ","
       << "\"n_prefill\":" << n_prefill << ","
       << "\"decode_tail\":" << decode_tail << ","
       << "\"row_count\":" << positions.size() << ","
       << "\"reused_plan\":" << (pm->reused_plan ? "true" : "false") << ","
       << "\"positions\":" << format_u32_list(positions) << ","
       << "\"phases\":[";
    for (std::size_t i = 0; i < phases.size(); ++i) {
      if (i > 0) mf << ",";
      mf << "\"" << phases[i] << "\"";
    }
    mf << "],\"gpu_selected_token_ids\":" << format_u32_list(gpu_selected_ids)
       << ",\"tokens\":" << format_u32_list(tokens) << "}\n";
    return static_cast<bool>(mf);
  };

  const bool run_single = opt.paths_filter.empty() ||
                          opt.paths_filter.find("single") != std::string::npos;
  const bool run_split = opt.paths_filter.empty() ||
                         opt.paths_filter.find("split_kv") != std::string::npos;

  std::uint32_t exported = 0;
  if (run_single) {
    if (!export_one("full_model_native_single", "single",
                    metal::AttentionDecodeMode::kSinglePass, 0,
                    opt.output_norm_mode)) {
      return 1;
    }
    ++exported;
  }
  if (run_split) {
    if (!export_one("full_model_native_split_kv", "split_kv",
                    metal::AttentionDecodeMode::kSplitKv, 16,
                    opt.output_norm_mode)) {
      return 1;
    }
    ++exported;
  }

  std::cout << "full_model_oracle_suite: exported " << exported << " paths ("
            << (1U + (n_total - n_prefill)) << " rows each) to "
            << opt.export_dir << "\n";
  return 0;
}

int run_sampling_oracle_suite(
    const Options& opt, const models::ModelStore& store,
    const models::ResolvedModel& resolved,
    const runtime::DeviceCapabilities& dev,
    const std::shared_ptr<const tokenizer::PreparedTokenizer>& prepared_tok) {
  if (opt.export_dir.empty()) {
    std::cerr << "sampling-oracle requires --export-dir\n";
    return 1;
  }
  fs::create_directories(opt.export_dir);

  struct SamplingCapture {
    std::mutex mu;
    std::uint32_t vocab_size = 0;
    std::vector<float> raw_logits_f32;
    bool capture_failed = false;

    static void on_capture(void* ctx,
                           const metal::SegmentCaptureView& view) noexcept {
      auto* self = static_cast<SamplingCapture*>(ctx);
      try {
        const std::scoped_lock lock(self->mu);
        self->vocab_size = view.vocab_size;
        self->raw_logits_f32.assign(view.raw_logits_f32.begin(),
                                    view.raw_logits_f32.end());
      } catch (...) {
        self->capture_failed = true;
      }
    }
  };

  auto make_runner = [&](metal::SamplingKernelMode sampling_mode,
                         bool capture_logits, SamplingCapture& cap)
      -> Result<std::pair<std::shared_ptr<const runtime::PreparedModel>,
                          std::shared_ptr<metal::MetalPredictionRunner>>> {
    metal::MetalExecutionOptions exec_opts{};
    exec_opts.execution_scope = metal::ExecutionScope::kFullModel;
    exec_opts.output_norm_mode = metal::OutputNormMode::kDefault;
    exec_opts.sampling_kernel_mode = sampling_mode;
    exec_opts.kv_cache_encoding = Encoding::kBF16;
    exec_opts.kv_cache_access = runtime::CacheStorageAccess::kPrivateGpu;
    exec_opts.enable_retained_logits = true;
    exec_opts.max_retained_logits_slots = 8;
    exec_opts.capture_full_model_logits = capture_logits;

    auto metal_impl = metal::make_metal_execution(exec_opts);
    runtime::ExecutionRegistry reg;
    reg.add(metal_impl);

    runtime::WorkloadSettings settings{};
    settings.worker_limit = 16;
    settings.reserved_sessions = 16;
    settings.max_batch_tokens = 128;
    settings.max_context_tokens = 256;
    settings.cache_budget_bytes = 1024ULL << 20U;
    settings.ane_prefill = runtime::AnePrefillPolicy::kDisabled;
    settings.diagnostic_mode = true;

    const std::stop_source stop;
    auto cfg =
        runtime::configure_model(store, resolved, dev, reg, settings,
                                 stop.get_token(), prepared_tok->resources());
    if (!cfg || !cfg->plan.has_value()) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInconsistent,
          cfg ? cfg->readiness.detail : std::string(cfg.error().detail.view()));
    }
    runtime::ReservationLedger ledger(dev.unified_memory_bytes,
                                      dev.recommended_max_working_set);
    const runtime::Assessment a =
        runtime::assess(*cfg->plan, resolved, dev, reg, ledger);
    if (a.status != runtime::Assessment::Status::kEligible ||
        !a.plan.has_value()) {
      return internal::fail(Stage::kPlanning, ErrorCode::kInconsistent,
                            "assess failed");
    }
    auto res = ledger.reserve(*a.plan);
    if (!res) return std::unexpected(res.error());
    auto prep = runtime::prepare(resolved, *a.plan, std::move(*res),
                                 *metal_impl, store, stop.get_token());
    if (!prep) return std::unexpected(prep.error());

    metal::MetalExecutorOptions eopts{};
    if (capture_logits) {
      eopts.capture_sink = metal::SegmentCaptureSink{
          .ctx = &cap,
          .on_capture = &SamplingCapture::on_capture,
      };
    }
    auto runner = metal::MetalPredictionRunner::create(*prep, eopts);
    if (!runner) return std::unexpected(runner.error());
    return std::make_pair(std::move(*prep), std::move(*runner));
  };

  const std::array<std::string_view, 4> prompts = {
      "In a distant galaxy, the spacecraft approached the glowing nebula and",
      "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return",
      "The capital of France is Paris, and the capital of Japan is",
      "Given a sequence of independent uniform random variables in (0, 1), "
      "the probability that",
  };

  std::array<std::vector<std::uint32_t>, 4> encoded_prompts;
  auto tok_scratch = prepared_tok->create_scratch();
  std::vector<std::uint32_t> tok_buf(256);
  for (std::size_t i = 0; i < 4; ++i) {
    auto enc = prepared_tok->encode_ordinary(prompts[i], tok_scratch, tok_buf);
    if (!enc || *enc == 0U) {
      std::cerr << "failed to encode sampling prompt " << i << "\n";
      return 1;
    }
    encoded_prompts[i].assign(
        tok_buf.begin(), tok_buf.begin() + static_cast<std::ptrdiff_t>(*enc));
  }

  // Capture 4 real native FP32 logit vectors and retain them under BOTH
  // kDefault and kGeneralOnly runners so every sampling check operates on the
  // exact same real Qwen3-0.6B FP32 logits.
  struct ModeRun {
    std::string mode_name;
    metal::SamplingKernelMode mode;
    SamplingCapture cap;
    std::shared_ptr<const runtime::PreparedModel> prepared;
    std::shared_ptr<metal::MetalPredictionRunner> runner;
    std::array<metal::RetainedLogitsLease, 4> retained;
    std::vector<float> logits_4xV;
  };

  std::array<ModeRun, 2> modes{};
  modes[0].mode_name = "default";
  modes[0].mode = metal::SamplingKernelMode::kDefault;
  modes[1].mode_name = "general_only";
  modes[1].mode = metal::SamplingKernelMode::kGeneralOnly;

  const std::size_t vocab = resolved.vocabulary_size;
  for (ModeRun& mr : modes) {
    auto r = make_runner(mr.mode, true, mr.cap);
    if (!r) {
      std::cerr << "sampling runner create (" << mr.mode_name
                << ") failed: " << r.error().detail.view() << "\n";
      return 1;
    }
    mr.prepared = std::move(r->first);
    mr.runner = std::move(r->second);
    mr.logits_4xV.resize(4U * vocab);

    for (std::uint32_t p = 0; p < 4U; ++p) {
      const auto& toks = encoded_prompts[p];
      const auto n = static_cast<std::uint32_t>(toks.size());
      const std::uint32_t pages_needed = (n + 15U) / 16U;
      std::vector<std::uint32_t> pages(pages_needed);
      for (std::uint32_t k = 0; k < pages_needed; ++k) {
        pages[k] = p * 8U + k;
      }
      metal::HandoffRowLease handoff;
      metal::PredictionPrefillRow pr{};
      pr.turn_id = p + 1U;
      pr.slot_index = p;
      pr.backing_id = p + 1U;
      pr.start_position = 0;
      pr.valid_tokens = n;
      pr.padded_tokens = n;
      pr.is_final_chunk = true;
      pr.page_table = pages;
      pr.page_table_version = 1;
      pr.input_tokens = toks;
      pr.handoff_out = &handoff;
      metal::PredictionRowResult pre_out{};
      auto pre_res =
          mr.runner->prefill_chunk(std::span(&pr, 1), std::span(&pre_out, 1));
      if (!pre_res || pre_out.has_error || !handoff) {
        std::cerr << "sampling prefill failed for prompt " << p << "\n";
        return 1;
      }

      inference::ResolvedSamplingPolicy greedy{};
      greedy.temperature = 0.0F;
      metal::PredictionSampleRow sr{};
      sr.turn_id = p + 1U;
      sr.slot_index = p;
      sr.handoff_row = &handoff;
      sr.sampling = greedy;
      sr.retain_logits_out = &mr.retained[p];
      metal::PredictionRowResult s_out{};
      auto s_res = mr.runner->project_and_sample(std::span(&sr, 1),
                                                 std::span(&s_out, 1));
      if (!s_res || s_out.has_error || !mr.retained[p]) {
        std::cerr << "sampling initial retain failed for prompt " << p << "\n";
        return 1;
      }
      const std::scoped_lock lock(mr.cap.mu);
      if (mr.cap.capture_failed || mr.cap.raw_logits_f32.size() != vocab) {
        std::cerr << "sampling logits capture mismatch for prompt " << p
                  << "\n";
        return 1;
      }
      std::copy(mr.cap.raw_logits_f32.begin(), mr.cap.raw_logits_f32.end(),
                mr.logits_4xV.begin() + static_cast<std::ptrdiff_t>(p * vocab));
    }
  }

  // Verify the captured native FP32 logits are bit-identical between the
  // default and general_only runners before running sampling checks.
  if (modes[0].logits_4xV != modes[1].logits_4xV) {
    std::cerr << "native FP32 logits differed between default and general_only "
                 "runners\n";
    return 1;
  }
  {
    std::ofstream out(opt.export_dir / "raw_logits_f32.bin",
                      std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(modes[0].logits_4xV.data()),
              static_cast<std::streamsize>(modes[0].logits_4xV.size() *
                                           sizeof(float)));
    if (!out) {
      std::cerr << "failed to write raw_logits_f32.bin\n";
      return 1;
    }
  }

  struct DetCase {
    std::string name;
    float temperature = 0.0F;
    std::uint32_t top_k = 0;
    float top_p = 1.0F;
    std::uint64_t base_seed = 1000;
    std::uint64_t gen_idx = 0;
  };
  const std::vector<DetCase> det_cases = {
      {"greedy", 0.0F, 0U, 1.0F, 100ULL, 0ULL},
      {"temp_only_08", 0.8F, 0U, 1.0F, 200ULL, 0ULL},
      {"temp_only_12_gen7", 1.2F, 0U, 1.0F, 200ULL, 7ULL},
      {"topk_1", 0.8F, 1U, 1.0F, 300ULL, 0ULL},
      {"topk_7", 0.8F, 7U, 1.0F, 400ULL, 1ULL},
      {"topk_20", 0.7F, 20U, 1.0F, 500ULL, 2ULL},
      {"topk_20_topp_095_qwen_default", 0.6F, 20U, 0.95F, 600ULL, 3ULL},
      {"topk_33", 0.8F, 33U, 1.0F, 700ULL, 4ULL},
      {"topk_64", 0.8F, 64U, 1.0F, 800ULL, 5ULL},
      {"topk_64_topp_092", 0.8F, 64U, 0.92F, 900ULL, 6ULL},
      {"topk_100_general", 0.8F, 100U, 1.0F, 1000ULL, 0ULL},
      {"topp_090_general", 0.8F, 0U, 0.90F, 1100ULL, 1ULL},
      {"topp_tiny_0001_cutoff", 0.8F, 0U, 0.001F, 1200ULL, 2ULL},
  };

  struct DistCase {
    std::string name;
    std::uint32_t prompt_idx = 0;
    float temperature = 1.0F;
    std::uint32_t top_k = 0;
    float top_p = 1.0F;
    std::uint64_t seed_start = 50000;
    std::uint32_t draws = 2000;
  };
  const std::vector<DistCase> dist_cases = {
      {"dist_temp_only_p0", 0U, 1.0F, 0U, 1.0F, 50000ULL, 2000U},
      {"dist_temp_only_p1", 1U, 1.0F, 0U, 1.0F, 60000ULL, 2000U},
      {"dist_temp_only_p3_t14", 3U, 1.4F, 0U, 1.0F, 65000ULL, 2000U},
      {"dist_topk_20_p1_t14", 1U, 1.4F, 20U, 1.0F, 70000ULL, 2000U},
      {"dist_topk_20_topp_095_p3_t14", 3U, 1.4F, 20U, 0.95F, 80000ULL, 2000U},
      {"dist_topk_64_topp_092_p3_t15", 3U, 1.5F, 64U, 0.92F, 90000ULL, 2000U},
      {"dist_topp_090_p3_t15", 3U, 1.5F, 0U, 0.90F, 100000ULL, 2000U},
  };

  auto json_u32_vec = [](const std::vector<std::uint32_t>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (i > 0) s += ",";
      s += std::to_string(v[i]);
    }
    s += "]";
    return s;
  };

  std::ofstream jf(opt.export_dir / "sampling_results.json");
  jf << "{\n  \"vocab_size\": " << vocab << ",\n  \"num_prompts\": 4,\n";
  jf << "  \"deterministic\": [\n";

  bool first_det = true;
  for (const DetCase& dc : det_cases) {
    for (ModeRun& mr : modes) {
      // Single-row (M=1) for each of the 4 prompts.
      std::vector<std::uint32_t> single_ids(4);
      for (std::uint32_t p = 0; p < 4U; ++p) {
        inference::ResolvedSamplingPolicy pol{};
        pol.temperature = dc.temperature;
        pol.top_k = dc.top_k;
        pol.top_p = dc.top_p;
        pol.seed = dc.base_seed + p;
        pol.generation_index = dc.gen_idx;
        metal::PredictionSampleRow sr{};
        sr.turn_id = p + 1U;
        sr.slot_index = p;
        sr.retained_logits = &mr.retained[p];
        sr.sampling = pol;
        metal::PredictionRowResult sr_out{};
        auto res = mr.runner->project_and_sample(std::span(&sr, 1),
                                                 std::span(&sr_out, 1));
        if (!res || sr_out.has_error) {
          std::cerr << "det single failed: " << dc.name << " " << mr.mode_name
                    << "\n";
          return 1;
        }
        single_ids[p] = sr_out.selected_token_id;
      }

      // Batched (M=4) forward order [0, 1, 2, 3].
      std::array<metal::PredictionSampleRow, 4> batch_fwd{};
      for (std::uint32_t p = 0; p < 4U; ++p) {
        inference::ResolvedSamplingPolicy pol{};
        pol.temperature = dc.temperature;
        pol.top_k = dc.top_k;
        pol.top_p = dc.top_p;
        pol.seed = dc.base_seed + p;
        pol.generation_index = dc.gen_idx;
        batch_fwd[p].turn_id = p + 1U;
        batch_fwd[p].slot_index = p;
        batch_fwd[p].retained_logits = &mr.retained[p];
        batch_fwd[p].sampling = pol;
      }
      std::array<metal::PredictionRowResult, 4> fwd_out{};
      auto fwd_res = mr.runner->project_and_sample(batch_fwd, fwd_out);
      if (!fwd_res) {
        std::cerr << "det batch_fwd failed: " << dc.name << "\n";
        return 1;
      }
      std::vector<std::uint32_t> batch_fwd_ids(4);
      for (std::size_t p = 0; p < 4; ++p) {
        batch_fwd_ids[p] = fwd_out[p].selected_token_id;
      }

      // Batched (M=4) reversed order [3, 2, 1, 0].
      std::array<metal::PredictionSampleRow, 4> batch_rev = {
          batch_fwd[3], batch_fwd[2], batch_fwd[1], batch_fwd[0]};
      std::array<metal::PredictionRowResult, 4> rev_out{};
      auto rev_res = mr.runner->project_and_sample(batch_rev, rev_out);
      if (!rev_res) {
        std::cerr << "det batch_rev failed: " << dc.name << "\n";
        return 1;
      }
      std::vector<std::uint32_t> batch_rev_ids_by_prompt(4);
      for (std::size_t i = 0; i < 4; ++i) {
        batch_rev_ids_by_prompt[3U - i] = rev_out[i].selected_token_id;
      }

      if (!first_det) jf << ",\n";
      first_det = false;
      jf << "    {\"name\":\"" << dc.name << "\",\"mode\":\"" << mr.mode_name
         << "\",\"temperature\":" << dc.temperature << ",\"top_k\":" << dc.top_k
         << ",\"top_p\":" << dc.top_p << ",\"base_seed\":" << dc.base_seed
         << ",\"generation_index\":" << dc.gen_idx
         << ",\"single_ids\":" << json_u32_vec(single_ids)
         << ",\"batch_fwd_ids\":" << json_u32_vec(batch_fwd_ids)
         << ",\"batch_rev_ids\":" << json_u32_vec(batch_rev_ids_by_prompt)
         << "}";
    }
  }
  jf << "\n  ],\n";

  // Mixed-policy batch check (4 distinct policies in one submission, forward
  // and reversed).
  jf << "  \"mixed_batch\": [\n";
  bool first_mix = true;
  const std::array<inference::ResolvedSamplingPolicy, 4> mix_pols = {{
      {.temperature = 0.0F,
       .top_k = 0U,
       .top_p = 1.0F,
       .seed = 2001ULL,
       .generation_index = 0ULL},
      {.temperature = 0.6F,
       .top_k = 20U,
       .top_p = 0.95F,
       .seed = 2002ULL,
       .generation_index = 1ULL},
      {.temperature = 0.8F,
       .top_k = 64U,
       .top_p = 0.92F,
       .seed = 2003ULL,
       .generation_index = 2ULL},
      {.temperature = 0.8F,
       .top_k = 0U,
       .top_p = 0.90F,
       .seed = 2004ULL,
       .generation_index = 3ULL},
  }};
  for (ModeRun& mr : modes) {
    std::array<metal::PredictionSampleRow, 4> rows_fwd{};
    for (std::uint32_t p = 0; p < 4U; ++p) {
      rows_fwd[p].turn_id = 100U + p;
      rows_fwd[p].slot_index = p;
      rows_fwd[p].retained_logits = &mr.retained[p];
      rows_fwd[p].sampling = mix_pols[p];
    }
    std::array<metal::PredictionRowResult, 4> fwd_out{};
    auto fwd_res = mr.runner->project_and_sample(rows_fwd, fwd_out);
    std::array<metal::PredictionSampleRow, 4> rows_rev = {
        rows_fwd[3], rows_fwd[2], rows_fwd[1], rows_fwd[0]};
    std::array<metal::PredictionRowResult, 4> rev_out{};
    auto rev_res = mr.runner->project_and_sample(rows_rev, rev_out);
    if (!fwd_res || !rev_res) {
      std::cerr << "mixed batch failed for " << mr.mode_name << "\n";
      return 1;
    }
    std::vector<std::uint32_t> fwd_ids(4), rev_ids(4);
    for (std::size_t i = 0; i < 4; ++i) {
      fwd_ids[i] = fwd_out[i].selected_token_id;
      rev_ids[3U - i] = rev_out[i].selected_token_id;
    }
    if (!first_mix) jf << ",\n";
    first_mix = false;
    jf << "    {\"mode\":\"" << mr.mode_name
       << "\",\"fwd_ids\":" << json_u32_vec(fwd_ids)
       << ",\"rev_ids\":" << json_u32_vec(rev_ids) << "}";
  }
  jf << "\n  ],\n";

  // Stochastic distribution batches (2000 seeds per distribution in batches
  // of 16 using retained logits so zero vocab projections occur).
  jf << "  \"distributions\": [\n";
  bool first_dist = true;
  for (const DistCase& dc : dist_cases) {
    for (ModeRun& mr : modes) {
      std::vector<std::uint32_t> samples;
      samples.reserve(dc.draws);
      const std::uint32_t batch_cap = std::max<std::uint32_t>(
          1U,
          std::min<std::uint32_t>(16U, mr.prepared->plan().max_sequences()));
      for (std::uint32_t base = 0; base < dc.draws; base += batch_cap) {
        const std::uint32_t chunk =
            std::min<std::uint32_t>(batch_cap, dc.draws - base);
        std::vector<metal::PredictionSampleRow> rows(chunk);
        for (std::uint32_t j = 0; j < chunk; ++j) {
          inference::ResolvedSamplingPolicy pol{};
          pol.temperature = dc.temperature;
          pol.top_k = dc.top_k;
          pol.top_p = dc.top_p;
          pol.seed = dc.seed_start + base + j;
          pol.generation_index = 0ULL;
          rows[j].turn_id = static_cast<std::uint64_t>(base) +
                            static_cast<std::uint64_t>(j) + 1ULL;
          rows[j].slot_index = j;
          rows[j].retained_logits = &mr.retained[dc.prompt_idx];
          rows[j].sampling = pol;
        }
        std::vector<metal::PredictionRowResult> out_rows(chunk);
        auto res = mr.runner->project_and_sample(rows, out_rows);
        if (!res) {
          std::cerr << "dist batch failed: " << dc.name << " " << mr.mode_name
                    << ": " << res.error().detail.view() << "\n";
          return 1;
        }
        for (const auto& rr : out_rows) {
          if (rr.has_error || !rr.produced_token) {
            std::cerr << "dist row error: " << dc.name << "\n";
            return 1;
          }
          samples.push_back(rr.selected_token_id);
        }
      }
      if (!first_dist) jf << ",\n";
      first_dist = false;
      jf << "    {\"name\":\"" << dc.name << "\",\"mode\":\"" << mr.mode_name
         << "\",\"prompt_idx\":" << dc.prompt_idx
         << ",\"temperature\":" << dc.temperature << ",\"top_k\":" << dc.top_k
         << ",\"top_p\":" << dc.top_p << ",\"seed_start\":" << dc.seed_start
         << ",\"draws\":" << dc.draws
         << ",\"samples\":" << json_u32_vec(samples) << "}";
    }
  }
  jf << "\n  ]\n}\n";
  if (!jf) {
    std::cerr << "failed to write sampling_results.json\n";
    return 1;
  }

  std::cout << "sampling_oracle_suite: exported 4x" << vocab << " FP32 logits, "
            << det_cases.size() << " deterministic cases, and "
            << dist_cases.size()
            << "x2000 distribution draws (default + general_only) to "
            << opt.export_dir << "\n";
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
