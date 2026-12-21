#ifndef METALLM_METAL_RUNTIME_HPP_
#define METALLM_METAL_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "metallm/core/error.hpp"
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
};

// Borrowed read-only view of the two BF16 segment output tensors captured on
// GPU completion in diagnostic builds. Valid only for the duration of the
// callback; callers wanting persistent copies copy into preallocated storage.
struct SegmentCaptureView {
  std::uint64_t submission_id = 0;
  std::uint32_t token_count = 0;
  std::uint32_t hidden_size = 0;
  KernelSelectionMode resolved_mode = KernelSelectionMode::kDefault;
  // Raw BF16 bytes: `token_count * hidden_size * 2` bytes each, row-major.
  std::span<const std::byte> residual_bf16;
  std::span<const std::byte> normalized_bf16;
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
#endif
};

// Options for constructing a `MetalBatchExecutor` bound to a `PreparedModel`.
// Invariants:
//  - `max_in_flight_submissions == 0` inherits the prepared plan's planned
//    disjoint output-pair count; an explicit value must be >= 1 and must not
//    exceed the plan's disjoint output pairs (`ErrorCode::kLimitExceeded`).
//  - `slot_count == 0` inherits the prepared plan's reserved command slots;
//    an explicit value must be >= effective `max_in_flight_submissions` and
//    must not exceed the plan's reserved command slots.
//  - The scheduler (or caller) is authoritative for writable ranges via
//    `BatchSubmission::scratch_leases`: `submit_batch()` binds outputs,
//    parameters, and token IDs strictly to the leased planned ranges and
//    refuses submissions lacking valid disjoint output and staging leases
//    without consuming `BatchCompletion`. Reusable command objects are
//    allocated independently of writable storage ownership.
//  - Executor creation establishes command-allocator encoding heap capacity
//    for every command slot before accepting requests and rejects plans whose
//    live command-heap requirement exceeds the reserved command-slot budget.
//  - Steady-state submission, refusal, cancellation, and completion perform
//    zero metallm general-purpose heap allocations, zero new device backing
//    allocations, and zero command-allocator heap growth.
struct MetalExecutorOptions {
  std::uint32_t max_in_flight_submissions = 0;
  std::uint32_t slot_count = 0;
#ifdef METALLM_DIAGNOSTICS
  SegmentCaptureSink capture_sink{};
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
//  - Configuration specializes pipelines via Metal 4 compiler + archive APIs
//    under `derived_root` and reuses persisted archives across processes on
//    matching loads without recompilation.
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

}  // namespace metallm::metal

#endif  // METALLM_METAL_RUNTIME_HPP_
