#ifndef METALLM_METAL_RUNTIME_HPP_
#define METALLM_METAL_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/preparation.hpp"

namespace metallm::metal {

// Kernel implementation selection policy resolved once at configuration time.
// `kDefault` chooses the registry's default compatible path (fused when the
// shape and limits match, standalone otherwise). `kFused` and `kStandalone`
// explicitly select a compatible alternative or reject if unsupported.
enum class KernelSelectionMode : std::uint8_t {
  kDefault,
  kFused,
  kStandalone,
};

std::string_view kernel_selection_mode_name(KernelSelectionMode mode) noexcept;

#ifdef METALLM_DIAGNOSTICS
// Explicitly scoped partial execution segments available ONLY in diagnostic
// builds (`METALLM_DIAGNOSTICS=1`). Production and Release builds compile out
// segment selection and tensor readback completely and require full model
// coverage.
enum class DiagnosticSegment : std::uint8_t {
  kNone,
  kQwen3EmbeddingAndLayer0InputNorm,
  kQwen3EmbeddingToLayer0Qkv,
  kQwen3Layer0Qkv,
  kQwen3Layer0AttentionOutput,
  kQwen3Layer0GateUp,
  kQwen3Layer0GateUpSeparateSwiGlu,
  kQwen3Layer0GateUpFusedSwiGlu,
  kQwen3Layer0FusedSwiGluToDown,
  kQwen3Layer0Down,
  kQwen3TiedVocabulary,
};

// Borrowed read-only view of segment output tensors captured on GPU completion
// in diagnostic builds. Valid only for the duration of the callback; callers
// wanting persistent copies copy into preallocated storage.
struct SegmentCaptureView {
  std::uint64_t submission_id = 0;
  std::uint32_t token_count = 0;
  std::uint32_t hidden_size = 0;
  KernelSelectionMode resolved_mode = KernelSelectionMode::kDefault;
  // Raw BF16 bytes (`token_count * hidden_size * 2` bytes each, row-major) for
  // embedding/norm segments; empty when the segment does not produce them.
  std::span<const std::byte> residual_bf16;
  std::span<const std::byte> normalized_bf16;
  // Primary projection output (`token_count * primary_cols * elem_bytes`),
  // empty for `kQwen3EmbeddingAndLayer0InputNorm`.
  std::uint32_t primary_cols = 0;
  Encoding primary_encoding = Encoding::kBF16;
  std::span<const std::byte> primary_output;
  // Optional secondary live intermediate (e.g. separate BF16 gate/up output
  // before SwiGLU, or fused SwiGLU output before down projection).
  std::uint32_t secondary_cols = 0;
  Encoding secondary_encoding = Encoding::kBF16;
  std::span<const std::byte> secondary_output;
  // For scheduler-shaped `kProjectAndSample` submissions: ordered `turn_id`
  // corresponding to each projected row `[0, token_count)` in `primary_output`
  // after excluding turns with `uses_retained_logits == true`. Empty for
  // non-handoff workloads or when GPU dispatch was skipped (`token_count ==
  // 0`).
  std::span<const std::uint64_t> projected_turn_ids;
  // True when a `kProjectAndSample` submission had zero turns requiring fresh
  // logits (all turns set `uses_retained_logits == true`) and GPU dispatch was
  // skipped without touching projection output storage.
  bool dispatch_skipped = false;
};

using SegmentCaptureCallback =
    void (*)(void* ctx, const SegmentCaptureView& view) noexcept;

struct SegmentCaptureSink {
  void* ctx = nullptr;
  SegmentCaptureCallback on_capture = nullptr;
};
#endif  // METALLM_DIAGNOSTICS

struct MetalExecutionOptions {
  KernelSelectionMode selection_mode = KernelSelectionMode::kDefault;
  // Number of disjoint planned output pairs (and maximum concurrent in-flight
  // Metal submissions) reserved in the ExecutionPlan. Must be >= 1.
  std::uint32_t max_in_flight_submissions = 1;
  // Number of preallocated command slots (each owning one command allocator,
  // command buffer, argument table, and planned shared param/token slices).
  // Zero selects `std::max<std::uint32_t>(2, max_in_flight_submissions)`.
  std::uint32_t command_slots = 0;
#ifdef METALLM_DIAGNOSTICS
  DiagnosticSegment diagnostic_segment = DiagnosticSegment::kNone;
  // For external-activation linear segments: total input rows staged in the
  // planned read-only activation buffer (`0` defaults to `max_batch_tokens`).
  // Must be `>= max_batch_tokens` when non-zero.
  std::uint32_t external_input_rows = 0;
  // For external-activation linear segments: when true,
  // `BatchRow::input_tokens` supplies active row indices (`<
  // external_input_rows`) selecting a subset of rows to project from the larger
  // staged input buffer.
  bool use_row_indices = false;
  // For `kQwen3TiedVocabulary`: when true, configures the scheduler-shaped
  // projection handoff contract (`ExecutionPhase::kProjectAndSample` workspace
  // and staging plus `max_batch_tokens` planned `ExecutionPhase::kHandoff`
  // final-row slots). Submissions must use `BatchRowPhase::kProjectAndSample`
  // with zero consumed tokens (`input_tokens.empty()`, `valid_tokens == 0`,
  // `padded_tokens == 0`), deriving active rows `M` from participating turns
  // with `!uses_retained_logits` and reading each turn's final hidden row from
  // its leased `BatchRow::handoff_lease`. Mutually exclusive with
  // `use_row_indices`.
  bool use_handoff_leases = false;
  // When true, place external input and primary output in dedicated minimal
  // Metal buffers (no shared arena padding) to verify partial-tile bounds under
  // Metal shader validation.
  bool minimal_legal_backing = false;
#endif
};

// Options for constructing a `MetalBatchExecutor` bound to a `PreparedModel`.
// Invariants:
//  - `max_in_flight_submissions == 0` inherits the prepared plan's planned
//    disjoint output-slot count; an explicit value must be >= 1 and must not
//    exceed the plan's disjoint output slots (`ErrorCode::kLimitExceeded`).
//  - `slot_count == 0` inherits the prepared plan's reserved command slots;
//    an explicit value must be >= effective `max_in_flight_submissions` and
//    must not exceed the plan's reserved command slots.
//  - The scheduler (or caller) is authoritative for writable ranges via
//    `BatchSubmission::scratch_leases`: `submit_batch()` binds outputs,
//    parameters, and token/row-index staging strictly to the leased planned
//    ranges and refuses submissions lacking valid disjoint output and staging
//    leases without consuming `BatchCompletion`. Reusable command objects are
//    allocated independently of writable storage ownership.
//  - Executor creation establishes command-allocator encoding heap capacity
//    for the largest prepared dispatch program across every command slot before
//    accepting requests and rejects plans whose live command-heap requirement
//    exceeds the reserved command-slot budget.
//  - Steady-state submission, refusal, cancellation, and completion perform
//    zero metallm general-purpose heap allocations, zero new device backing
//    allocations, and zero command-allocator heap growth.
struct MetalExecutorOptions {
  std::uint32_t max_in_flight_submissions = 0;
  std::uint32_t slot_count = 0;
#ifdef METALLM_DIAGNOSTICS
  SegmentCaptureSink capture_sink{};
  // Optional initial BF16 activations copied once into the plan's budgeted
  // `external_input_x` scratch buffer during executor creation (exact size
  // `external_input_rows * K * 2` bytes; zero runtime allocation).
  std::span<const std::byte> external_input_bf16;
#endif
};

// Verifies the Metal 4 inference baseline: macOS 26.1+, Metal 4 support, Apple9
// (M3/M4) or newer GPU family, and valid compute threadgroup limits.
// Returns `ErrorCode::kUnsupported` with a specific reason when unsatisfied.
Result<void> check_metal4_device_support(
    const runtime::DeviceCapabilities& device);

// Constructs the reusable Metal 4 ExecutionImplementation backed by the
// bundled kernel library and Metal 4 compiler/archive pipeline.
// Invariants:
//  - In production mode (always when `METALLM_DIAGNOSTICS` is disabled, or when
//    `diagnostic_segment == DiagnosticSegment::kNone`), requires full model
//    logical-graph coverage and returns `ErrorCode::kUnsupported` naming the
//    uncovered operations while inference kernels remain incomplete.
//  - Configuration selects kernels once per projection and valid row range,
//    prepares contiguous BF16 weights (direct source binding where compatible
//    or persisted derived concatenation where required), specializes pipelines
//    via Metal 4 compiler + archive APIs under `derived_root`, and reuses
//    persisted archives and verified pipelines across processes without
//    recompilation or repeated selection.
std::shared_ptr<const runtime::ExecutionImplementation> make_metal_execution(
    MetalExecutionOptions options = {});

// Creates a `BatchExecutor` executing prepared Metal 4 dispatch programs on a
// persistent Metal 4 command queue with committed residency sets, bounded
// reusable slots, explicit intrapass barriers, and asynchronous commit-feedback
// completion.
// Invariants:
//  - Retains `prepared_model` for the executor's lifetime; destroying the
//    executor drains all in-flight GPU work and callbacks before releasing
//    slots, residency sets, queue, or prepared resources.
//  - Unsupported work is refused with `BatchCompletion` untouched. Accepted
//    work publishes completion exactly once, including on device failure.
Result<std::shared_ptr<const inference::BatchExecutor>>
create_metal_batch_executor(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalExecutorOptions options = {});

#ifdef METALLM_DIAGNOSTICS
// Copies one BF16 final hidden row (`hidden_size * 2` bytes) into a planned
// CPU-visible Metal `ExecutionPhase::kHandoff` lease owned by `prepared_model`
// so a diagnostic stand-in upstream producer can populate the exact handoff
// range leased to a turn without heap allocation or touching private Metal
// headers. Returns `ErrorCode::kInvalidArgument` if `lease` does not match a
// planned CPU-visible Metal `kHandoff` buffer in `prepared_model` or if
// `row_bf16.size()` does not equal `hidden_size * 2`.
Result<void> write_diagnostic_handoff_row(
    const runtime::PreparedModel& prepared_model,
    const inference::BatchScratchLease& lease,
    std::span<const std::byte> row_bf16) noexcept;
#endif

}  // namespace metallm::metal

#endif  // METALLM_METAL_RUNTIME_HPP_
