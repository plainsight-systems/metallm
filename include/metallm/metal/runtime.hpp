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

// Scopes which logical operations a Metal 4 ExecutionImplementation configures
// and executes.
// Invariants:
//  - `kFullModel` (the default) requires complete logical-graph coverage from
//    token embedding through all resolved layers, final model RMSNorm,
//    vocabulary projection (tied or independent), logit processing, and GPU
//    sampling. Models requiring unavailable operations (such as logit
//    soft-capping, unit-offset or gated norms, post-norms, layer scalars,
//    embedding scaling, MoE, Gated DeltaNet, PLE, or quantized weights) are
//    rejected at configuration with `ErrorCode::kUnsupported` naming the
//    uncovered operation.
//  - `kAttentionLayer` and `kEmbeddingToAttentionLayer` scope configuration
//    honestly to the implemented shared Metal 4 attention segment for
//    `attention_layer_index`, matching resolved `AttentionMixerSpec`, norms,
//    RoPE, mask, state layout, and weights independently of checkpoint name.
//    Partial segments never manufacture sampled tokens, full-model progress,
//    or completed generations.
//  - `kDecoderStack` scopes configuration honestly to the dense BF16 Metal 4
//    decoder stack from token embedding through `decoder_layer_count` resolved
//    layers (0 = all resolved layers), terminating at the final layer's
//    residual sum before final model RMSNorm, vocabulary projection, and
//    sampling. One- and two-layer prefixes use the exact same arithmetic,
//    scratch placement, and ownership as the full stack.
enum class ExecutionScope : std::uint8_t {
  kFullModel,
  kAttentionLayer,
  kEmbeddingToAttentionLayer,
  kDecoderStack,
};

std::string_view execution_scope_name(ExecutionScope scope) noexcept;

// Residual fusion policy for `ExecutionScope::kDecoderStack`, resolved once at
// configuration time.
// Invariants:
//  - Every mode preserves exact BF16 rounding at branch outputs and residual
//    sums, FP32 RMSNorm reduction over the complete normalization group, and
//    exactly-once addition on every residual connection.
//  - `kDefault` chooses a fused path only when measured to win for the target
//    device and workload, falling back to standalone kernels for untuned
//    shapes or under workspace pressure.
//  - `kStandalone` emits separate residual add and RMSNorm dispatches.
//  - `kFusedResidualRmsNorm` fuses residual add + RMSNorm (including the
//    cross-layer transition from add2 of layer L to input RMSNorm of layer
//    L+1, retaining both the rounded sum and normalized row); the final layer
//    emits its sum.
//  - `kFusedProjectionResidual` fuses residual addition into attention output
//    and down projection epilogues where legal (skipping the standalone add
//    so each addition runs once).
enum class DecoderResidualMode : std::uint8_t {
  kDefault,
  kStandalone,
  kFusedResidualRmsNorm,
  kFusedProjectionResidual,
};

std::string_view decoder_residual_mode_name(DecoderResidualMode mode) noexcept;

// Decode attention execution policy resolved once at configuration time.
// Invariants:
//  - Each prepared layer uses one decode algorithm and partition count across
//    all visible history lengths and batch compositions.
//  - `kDefault` selects split-KV for measured profiles when the entire planned
//    decode capacity fits the scratch budget. Others use single-pass paged GQA.
//  - `kSinglePass` forces single-pass paged GQA and reserves zero partition
//    scratch.
//  - `kSplitKv` forces split-KV paged decode with preplanned FP32 partition
//    scratch and stable GPU merge, rejecting during configuration if the shape
//    or partition scratch exceeds limits.
enum class AttentionDecodeMode : std::uint8_t {
  kDefault,
  kSinglePass,
  kSplitKv,
};

std::string_view attention_decode_mode_name(AttentionDecodeMode mode) noexcept;

// Final normalization policy for `ExecutionScope::kFullModel`, resolved once
// at configuration time.
// Invariants:
//  - Both paths preserve exact BF16 rounding at the final decoder residual sum
//    before FP32 RMSNorm reduction over the full hidden dimension.
//  - `kDefault` selects the measured default (standalone unless fusion is
//    measured to win with production bindings).
//  - `kStandalone` emits the final decoder residual add and final RMSNorm as
//    separate dispatches.
//  - `kFusedFinalResidualRmsNorm` fuses the final layer's residual addition
//    with final model RMSNorm for supported rows, preserving BF16 boundaries.
enum class OutputNormMode : std::uint8_t {
  kDefault,
  kStandalone,
  kFusedFinalResidualRmsNorm,
};

std::string_view output_norm_mode_name(OutputNormMode mode) noexcept;

// GPU token-selection kernel policy for `ExecutionScope::kFullModel`, resolved
// once at configuration time.
// Invariants:
//  - `kDefault` selects specialized bounded top-k and Gumbel-max kernels only
//    for measured device and head geometries (such as the 1,024 x 151,936 tied
//    BF16 head on Apple M3 Max, using direct reduction for greedy and single-
//    row top-k, 128-column blocks for batched k <= 20, and 256-column blocks
//    for batched 21 <= k <= 64) and automatically selects exact general GPU
//    sampling for compatible untuned heads.
//  - `kGeneralOnly` routes positive-temperature sampling through the exact
//    general GPU path without requiring or compiling specialized top-k
//    pipelines.
enum class SamplingKernelMode : std::uint8_t {
  kDefault,
  kGeneralOnly,
};

std::string_view sampling_kernel_mode_name(SamplingKernelMode mode) noexcept;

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
  kLayerAttention,
  kEmbeddingToLayerAttention,
  kDecoderStack,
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
  // before SwiGLU, fused SwiGLU output before down projection, or pre-O-proj
  // attention output `[token_count, num_q_heads * head_dim]`).
  std::uint32_t secondary_cols = 0;
  Encoding secondary_encoding = Encoding::kBF16;
  std::span<const std::byte> secondary_output;
  // Optional prepared query tensor (`token_count * prepared_q_cols * 2` bytes,
  // BF16 post-norm and post-RoPE) for attention segments; empty otherwise.
  std::uint32_t prepared_q_cols = 0;
  std::span<const std::byte> prepared_q_bf16;
  // Optional diagnostic decoder probe captures for `diagnostic_capture_layer`
  // (`token_count * hidden_size * 2` bytes each, BF16 row-major); empty when
  // not configured or outside decoder diagnostic runs.
  std::uint32_t decoder_capture_layer = UINT32_MAX;
  std::span<const std::byte> decoder_layer_input_bf16;
  std::span<const std::byte> decoder_layer_input_norm_bf16;
  std::span<const std::byte> decoder_layer_post_attn_residual_bf16;
  std::span<const std::byte> decoder_layer_ffn_norm_bf16;
  std::span<const std::byte> decoder_layer_output_bf16;
  std::span<const std::byte> decoder_next_layer_input_norm_bf16;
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
  // For full-model diagnostic captures: raw FP32 logits (`projected_row_count
  // * vocab_size` floats, row-major) captured directly from the native output
  // projection before request temperature scaling or filtering, and selected
  // token IDs (`row_count`) with their corresponding `turn_id`s. Empty outside
  // diagnostic full-model capture.
  std::uint32_t vocab_size = 0;
  std::span<const float> raw_logits_f32;
  std::span<const std::uint32_t> selected_token_ids;
  std::span<const std::uint64_t> selected_turn_ids;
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
  // Scopes configuration to either full-model coverage (`kFullModel`) or the
  // implemented family-agnostic Metal 4 attention segment.
  ExecutionScope execution_scope = ExecutionScope::kFullModel;
  // Target resolved layer index when `execution_scope` selects an attention
  // segment (`kEmbeddingToAttentionLayer` requires layer 0).
  std::uint32_t attention_layer_index = 0;
  // Paged decode attention policy resolved at configuration time.
  AttentionDecodeMode attention_decode_mode = AttentionDecodeMode::kDefault;
  // KV cache plane encoding (`kBF16` or `kF16`) and storage access mode
  // (`kPrivateGpu` or `kSharedCpuGpu`) for paged KV attention segments,
  // preserving compatibility with shared/staged ANE-to-Metal cache layouts.
  Encoding kv_cache_encoding = Encoding::kBF16;
  runtime::CacheStorageAccess kv_cache_access =
      runtime::CacheStorageAccess::kPrivateGpu;
  // For `kAttentionLayer`: number of BF16 hidden input rows reserved in the
  // planned read-only input buffer (`0` defaults to `max_batch_tokens`). Must
  // be `>= max_batch_tokens` when non-zero.
  std::uint32_t attention_input_rows = 0;
  // When true, places the attention segment's final projected output buffers in
  // CPU-visible shared storage so `AttentionSegmentRunner` can copy completed
  // output slices into `AttentionSegmentRequest::output_bf16` while holding the
  // exclusive output lease. Defaults to `false` (private GPU storage with zero
  // readback overhead).
  bool share_attention_output_buffer = false;
  // Optional partition cap for split-KV decode (`0` lets configuration select
  // the planned split count from geometry and budget).
  std::uint32_t split_kv_partitions = 0;
  // Number of resolved decoder layers `[0, decoder_layer_count)` to execute
  // when `execution_scope == ExecutionScope::kDecoderStack`. Zero selects all
  // resolved layers in `model.layers`. Values > `model.layers.size()` are
  // refused at configuration.
  std::uint32_t decoder_layer_count = 0;
  // Residual addition and cross-layer fusion policy for `kDecoderStack`.
  DecoderResidualMode decoder_residual_mode = DecoderResidualMode::kDefault;
  // Maximum decoder layers encoded per Metal 4 command buffer inside one
  // logical submission (`0` = one command buffer for the whole stack). Nonzero
  // values group layers into ordered command buffers with GPU fence
  // dependencies and zero CPU waits between groups.
  std::uint32_t decoder_layers_per_command_buffer = 0;
  // When true, places the decoder stack's final residual output buffer in
  // CPU-visible shared storage so `DecoderStackRunner` can copy completed
  // hidden rows into `DecoderStackRequest::output_bf16` while holding the
  // exclusive output lease. All intermediate activations remain GPU-private.
  bool share_decoder_output_buffer = false;
  // Final model RMSNorm fusion policy for `ExecutionScope::kFullModel`.
  OutputNormMode output_norm_mode = OutputNormMode::kDefault;
  // GPU sampling kernel selection policy for `ExecutionScope::kFullModel`.
  SamplingKernelMode sampling_kernel_mode = SamplingKernelMode::kDefault;
  // When true (default), `ExecutionScope::kFullModel` budgets persistent FP32
  // retained-logits slots inside `cache_budget_bytes` (independent of reusable
  // projection scratch) so exact prefix hits can skip projection and replay
  // immutable raw logits under different sampling policies.
  bool enable_retained_logits = true;
  // Optional cap on budgeted persistent retained-logits slots (`0` uses the
  // planner default derived from `max_cache_entries` and `max_sequences`).
  std::uint32_t max_retained_logits_slots = 0;
  // When true on an eligible full-model full-history KV configuration,
  // prepares one-step single-row Metal decode lookahead (two live decode
  // submissions for one logical worker, independently budgeted selected-ID
  // slots, and two stable page-table views per sequence) when the extra
  // resources fit the reservation. Ineligible models (e.g. sliding-window or
  // recurrent state) and default plans keep ordinary single-submit scheduling.
  bool enable_decode_lookahead = false;
#ifdef METALLM_DIAGNOSTICS
  DiagnosticSegment diagnostic_segment = DiagnosticSegment::kNone;
  // Optional resolved layer index (`< effective decoder_layer_count`) whose
  // intermediate residuals and normalized inputs are captured into budgeted
  // diagnostic buffers in diagnostic builds (`UINT32_MAX` disables per-layer
  // intermediate capture).
  std::uint32_t diagnostic_capture_layer = UINT32_MAX;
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
  // When true in diagnostic builds (`METALLM_DIAGNOSTICS=1`), places
  // `ExecutionScope::kFullModel` projection logits scratch in CPU-visible
  // shared storage so `SegmentCaptureSink` can inspect raw native FP32 logits
  // for offline external oracle alignment. Compiled out of Release builds.
  bool capture_full_model_logits = false;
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
  // Optional override for advertising/accepting one-step Metal decode
  // lookahead on this executor. `std::nullopt` (default) inherits the prepared
  // plan's `decode_lookahead().enabled`; `false` keeps ordinary serial
  // scheduling on the same prepared plan; `true` requires a lookahead-prepared
  // plan (refusing with `ErrorCode::kUnsupported` otherwise).
  std::optional<bool> enable_decode_lookahead;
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

// Row descriptor for one sequence participating in a scoped Metal 4 attention
// segment execution (`AttentionSegmentRunner`).
// Invariants:
//  - `slot_index` is the active worker slot (`< max_sequences`) and must be
//    unique among rows in one request.
//  - For `ExecutionScope::kEmbeddingToAttentionLayer`, `input_tokens.size()`
//    must equal `valid_tokens`.
//  - For `ExecutionScope::kAttentionLayer`, inputs are read from staged rows in
//    the prepared model's input buffer
//    (`AttentionSegmentRunner::write_input_rows`).
//  - `page_table` covers all visible and newly written logical pages starting
//    at `page_table_base_logical_page`. A nonzero version and backing ID
//    identify immutable table contents. Change the version on each edit,
//    or leave it zero to submit an unversioned table.
//  - `pending_copies` lists any copy-on-write partial-tail copies required
//    before reads/writes execute on this submission.
struct AttentionSegmentRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  std::uint64_t backing_id = 0;
  std::uint64_t start_position = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  std::uint64_t earliest_retained_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
  std::uint64_t page_table_version = 0;
  std::span<const std::uint32_t> input_tokens;
  std::span<const std::uint32_t> page_table;
  std::span<const inference::BatchStateCopy> pending_copies;
};

// Scoped execution request for `AttentionSegmentRunner`.
// Invariants:
//  - `phase` must be `ExecutionPhase::kPrefill` or `ExecutionPhase::kDecode`.
//  - Decode requests require every row to have `valid_tokens <= 1`.
//  - `output_bf16`, when non-empty, requires `share_attention_output_buffer`
//    and must equal `total_valid_tokens * hidden_size * 2` bytes; completed
//    output rows are copied while the submission's exclusive output lease is
//    still held, before releasing that lease for reuse.
struct AttentionSegmentRequest {
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
  std::span<const AttentionSegmentRow> rows;
  std::span<std::byte> output_bf16;
};

// Asynchronous completion callback for `AttentionSegmentRunner::submit`.
// Invoked once per accepted submission after GPU completion and any requested
// `output_bf16` copy finish.
using AttentionSegmentCallback = void (*)(void* ctx,
                                          const Result<void>& status) noexcept;

// Scoped production runner for a prepared Metal 4 attention segment
// (`ExecutionScope::kAttentionLayer` or `kEmbeddingToAttentionLayer`).
// Executes planned prefill (`select_prefill_schedule`) and decode
// (`decode_schedule`) batches through the bound `BatchExecutor` using
// production schedule-bound scratch lease acquisition,
// `PreparedModel::ActiveUse` lifetime pinning, and concurrent in-flight slot
// isolation without fabricating full-model tokens or confirmed cache
// generations. Invariants:
//  - Refuses non-attention `PreparedModel`s.
//  - Prefill requests exclusively acquire `ExecutionPhase::kPrefill` leases
//    referenced by `plan().select_prefill_schedule(0)`.
//  - Decode requests exclusively acquire `ExecutionPhase::kDecode` leases
//    referenced by `plan().decode_schedule()`.
//  - Never binds prefill leases for decode or violates
//  `prefill_decode_overlap`.
//  - Destructor drains all in-flight GPU work before releasing resources.
//  - Steady-state `write_input_rows()`, `execute()`, and `submit()` perform
//    zero metallm heap or device backing allocations.
class AttentionSegmentRunner {
 public:
  struct State;

  static Result<std::shared_ptr<AttentionSegmentRunner>> create(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      MetalExecutorOptions options = {});

  ~AttentionSegmentRunner();
  AttentionSegmentRunner(const AttentionSegmentRunner&) = delete;
  AttentionSegmentRunner& operator=(const AttentionSegmentRunner&) = delete;

  // Copies BF16 hidden input rows into the planned CPU-visible input buffer of
  // an `ExecutionScope::kAttentionLayer` model starting at `start_row`.
  // Returns kBusy while a submission can read the shared input buffer.
  Result<void> write_input_rows(
      std::uint32_t start_row,
      std::span<const std::byte> rows_bf16) const noexcept;

  // Executes one scoped prefill or decode request synchronously on the real
  // planned schedule and scratch leases, waiting on commit feedback (no
  // device-wide wait).
  Result<void> execute(const AttentionSegmentRequest& request) const;

  // Submits one scoped prefill or decode request asynchronously on the real
  // planned schedule and scratch leases, supporting up to
  // `max_in_flight_submissions()` concurrent overlapping submissions on
  // disjoint leases. On refusal, returns an Error without invoking
  // `on_complete`. On acceptance, invokes `on_complete(ctx, status)` once.
  // Keep the runner, output storage and callback context alive through
  // completion. Input spans are consumed before submit returns. Concurrent
  // submissions must own disjoint writable KV pages and worker slots.
  Result<void> submit(const AttentionSegmentRequest& request,
                      AttentionSegmentCallback on_complete,
                      void* ctx) const noexcept;

  std::uint32_t max_in_flight_submissions() const noexcept;

  explicit AttentionSegmentRunner(std::shared_ptr<State> state);

 private:
  friend struct State;
  std::shared_ptr<State> state_;
};

// Row descriptor for one sequence participating in a scoped Metal 4 dense
// decoder stack execution (`DecoderStackRunner`).
// Invariants:
//  - `slot_index` is the active worker slot (`< max_sequences`) and must be
//    unique among rows in one request.
//  - `input_tokens.size()` must equal `valid_tokens`.
//  - Every layer in the stack sees the exact same sequence positions
//    `[start_position, start_position + valid_tokens)`.
//  - For models with one physical KV group (e.g. Qwen3 full-history KV),
//    `page_table`, `page_table_base_logical_page`, `earliest_retained_token`,
//    and `page_table_version` bind physical group 0 directly across all layers.
//  - For models with multiple physical KV groups (e.g. mixed sliding-window
//    and full-history layers), supply `physical_groups` with one entry per
//    active physical group; when non-empty, `physical_groups` takes precedence
//    over the single-group fields.
//  - `pending_copies` lists copy-on-write partial-tail copies required before
//    reads/writes execute; all active layers in the matching physical group
//    receive their copied partial-tail rows before layer 0 runs.
struct DecoderStackRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  std::uint64_t backing_id = 0;
  std::uint64_t start_position = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  std::uint64_t earliest_retained_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
  std::uint64_t page_table_version = 0;
  std::span<const std::uint32_t> input_tokens;
  std::span<const std::uint32_t> page_table;
  std::span<const inference::BatchPhysicalGroupBinding> physical_groups;
  std::span<const inference::BatchStateCopy> pending_copies;
};

// Scoped execution request for `DecoderStackRunner`.
// Invariants:
//  - `phase` must be `ExecutionPhase::kPrefill` or `ExecutionPhase::kDecode`.
//  - Decode requests require every row to have `valid_tokens <= 1`.
//  - `output_bf16`, when non-empty, requires `share_decoder_output_buffer` and
//    must equal `total_valid_tokens * hidden_size * 2` bytes; completed final
//    residual rows are copied while the submission's exclusive output lease is
//    still held, before releasing that lease for reuse.
struct DecoderStackRequest {
  runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
  std::span<const DecoderStackRow> rows;
  std::span<std::byte> output_bf16;
};

// Asynchronous completion callback for `DecoderStackRunner::submit`.
// Invoked once per accepted submission after GPU completion and any requested
// `output_bf16` copy finish.
using DecoderStackCallback = void (*)(void* ctx,
                                      const Result<void>& status) noexcept;

// Scoped production runner for a prepared Metal 4 dense decoder stack
// (`ExecutionScope::kDecoderStack`, covering 1, 2, or all resolved layers on
// the exact same planner, phase schedules, scratch leases, and executor).
// Invariants:
//  - Refuses non-decoder `PreparedModel`s.
//  - Prefill requests exclusively acquire `ExecutionPhase::kPrefill` leases
//    referenced by `plan().select_prefill_schedule(0)`.
//  - Decode requests exclusively acquire `ExecutionPhase::kDecode` leases
//    referenced by `plan().decode_schedule()`.
//  - Intermediate activations remain GPU-private; only the final layer's
//    residual output is copied when `output_bf16` is requested.
//  - Destructor drains all in-flight GPU work before releasing resources.
//  - Steady-state `execute()` and `submit()` perform zero metallm heap or
//    device backing allocations.
class DecoderStackRunner {
 public:
  struct State;

  static Result<std::shared_ptr<DecoderStackRunner>> create(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      MetalExecutorOptions options = {});

  ~DecoderStackRunner();
  DecoderStackRunner(const DecoderStackRunner&) = delete;
  DecoderStackRunner& operator=(const DecoderStackRunner&) = delete;

  // Executes one scoped prefill or decode request synchronously on the real
  // planned schedule and scratch leases, waiting on commit feedback.
  Result<void> execute(const DecoderStackRequest& request) const;

  // Submits one scoped prefill or decode request asynchronously on the real
  // planned schedule and scratch leases, supporting up to
  // `max_in_flight_submissions()` concurrent overlapping submissions on
  // disjoint leases. On refusal, returns an Error without invoking
  // `on_complete`. On acceptance, invokes `on_complete(ctx, status)` once.
  Result<void> submit(const DecoderStackRequest& request,
                      DecoderStackCallback on_complete,
                      void* ctx) const noexcept;

  std::uint32_t max_in_flight_submissions() const noexcept;
  std::uint32_t layer_count() const noexcept;

  explicit DecoderStackRunner(std::shared_ptr<State> state);

 private:
  friend struct State;
  std::shared_ptr<State> state_;
};

// ---------------------------------------------------------------------------
// Production full-model scheduled prediction step interface
// (`ExecutionScope::kFullModel`).
//
// Executes the complete native Metal 4 path:
//  - Prefill chunks advance KV state without sampling; final prompt chunks
//    normalize ONLY the final valid row of each completed prompt into an
//    exclusively leased `HandoffRowLease`.
//  - First-token projection and sampling run in a separate Metal submission,
//    compacting only rows needing fresh projection while reading immutable
//    `RetainedLogitsLease` rows directly from the persistent pool.
//  - Decode batches consume supplied pending token IDs and execute all decoder
//    layers, final RMSNorm, vocabulary projection, optional logits retention,
//    and GPU sampling in ONE Metal submission with GPU dependencies and zero
//    intermediate CPU waits or logits readback.

class MetalPredictionRunner;

// Move-only RAII lease over one planned `ExecutionPhase::kHandoff` final
// normalized row slot produced by a final prefill chunk and consumed by
// `project_and_sample`. Disjoint from active prefill, decode, and projection
// scratch while held. Retains the owning `PreparedModel` and its model-wide
// release authority even if the runner that produced it is destroyed first,
// freeing the slot only after all GPU readers have completed.
class HandoffRowLease {
 public:
  HandoffRowLease() noexcept = default;
  HandoffRowLease(HandoffRowLease&& other) noexcept;
  HandoffRowLease& operator=(HandoffRowLease&& other) noexcept;
  HandoffRowLease(const HandoffRowLease&) = delete;
  HandoffRowLease& operator=(const HandoffRowLease&) = delete;
  ~HandoffRowLease();

  explicit operator bool() const noexcept { return owner_ != nullptr; }
  std::uint32_t slot_index() const noexcept { return lease_.slot_index; }
  const inference::BatchScratchLease& scratch_lease() const noexcept {
    return lease_;
  }
  void release() noexcept;

 private:
  friend class MetalPredictionRunner;
  HandoffRowLease(std::shared_ptr<const void> owner,
                  std::uint32_t placement_index,
                  inference::BatchScratchLease lease,
                  std::uint64_t owner_tag) noexcept;

  std::shared_ptr<const void> owner_;
  std::uint32_t placement_index_ = 0;
  std::uint64_t owner_tag_ = 0;
  inference::BatchScratchLease lease_{};
};

// Move-only RAII pin over one immutable raw-logits row in `PreparedModel`'s
// persistent `retained_logits_pool()`. May be replayed across multiple
// `project_and_sample` submissions with different sampling policies while held.
// Retains the owning `PreparedModel` and its model-wide release authority even
// if the runner that produced it is destroyed first; destruction (or
// `release()`) returns the slot only after all GPU submissions reading it have
// completed.
class RetainedLogitsLease {
 public:
  RetainedLogitsLease() noexcept = default;
  RetainedLogitsLease(RetainedLogitsLease&& other) noexcept;
  RetainedLogitsLease& operator=(RetainedLogitsLease&& other) noexcept;
  RetainedLogitsLease(const RetainedLogitsLease&) = delete;
  RetainedLogitsLease& operator=(const RetainedLogitsLease&) = delete;
  ~RetainedLogitsLease();

  explicit operator bool() const noexcept { return owner_ != nullptr; }
  std::uint32_t slot_id() const noexcept { return binding_.slot_id; }
  const inference::BatchRetainedLogitsBinding& binding() const noexcept {
    return binding_;
  }
  void release() noexcept;

 private:
  friend class MetalPredictionRunner;
  RetainedLogitsLease(std::shared_ptr<const void> owner,
                      inference::BatchRetainedLogitsBinding binding) noexcept;

  std::shared_ptr<const void> owner_;
  inference::BatchRetainedLogitsBinding binding_{};
};

// Per-row input for a scheduled prefill chunk (`MetalPredictionRunner`).
// When `is_final_chunk` is true, `handoff_out` MUST be non-null and receives
// the leased final normalized hidden row upon successful completion.
struct PredictionPrefillRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  std::uint64_t backing_id = 0;
  std::uint64_t start_position = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  bool is_final_chunk = false;
  std::uint64_t earliest_retained_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
  std::uint64_t page_table_version = 0;
  std::span<const std::uint32_t> input_tokens;
  std::span<const std::uint32_t> page_table;
  std::span<const inference::BatchPhysicalGroupBinding> physical_groups;
  std::span<const inference::BatchStateCopy> pending_copies;
  HandoffRowLease* handoff_out = nullptr;
};

// Per-row input for a separate `ExecutionPhase::kProjectAndSample` submission.
// Supply EITHER `handoff_row` (for fresh vocabulary projection) OR
// `retained_logits` (for zero-projection reuse of immutable retained raw
// logits), never both and never neither.
// When `retain_logits_out` is non-null on a fresh row, raw FP32 logits are
// published into an independent persistent pool slot before returning.
struct PredictionSampleRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  const HandoffRowLease* handoff_row = nullptr;
  const RetainedLogitsLease* retained_logits = nullptr;
  inference::ResolvedSamplingPolicy sampling{};
  RetainedLogitsLease* retain_logits_out = nullptr;
};

// Per-row input for a single-submission decode batch consuming one supplied
// pending token ID per row through final RMSNorm, projection, and GPU sampling.
// `input_token` is consumed at `start_position`, advancing processed position
// to `start_position + 1`; the newly selected token ID remains pending.
struct PredictionDecodeRow {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  std::uint64_t backing_id = 0;
  std::uint64_t start_position = 0;
  std::uint32_t input_token = 0;
  std::uint64_t earliest_retained_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
  std::uint64_t page_table_version = 0;
  std::span<const std::uint32_t> page_table;
  std::span<const inference::BatchPhysicalGroupBinding> physical_groups;
  std::span<const inference::BatchStateCopy> pending_copies;
  inference::ResolvedSamplingPolicy sampling{};
  RetainedLogitsLease* retain_logits_out = nullptr;
};

// Per-row outcome published for one scheduled prediction step (1:1 with input
// rows, preserving turn identity regardless of row ordering or compaction).
struct PredictionRowResult {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  std::uint32_t consumed_tokens = 0;
  bool produced_token = false;
  std::uint32_t selected_token_id = 0;
  bool sampled_token_processed = false;
  bool state_confirmed = false;
  bool retained_logits_written = false;
  bool has_error = false;
  ErrorCode error_code = ErrorCode::kInvalidArgument;
};

// Asynchronous completion callback for `MetalPredictionRunner::submit_*`.
// Invoked exactly once per accepted submission on commit feedback.
using PredictionStepCallback = void (*)(void* ctx,
                                        const Result<void>& status) noexcept;

// Smallest coherent production runner for one scheduled full-model prediction
// step (`ExecutionScope::kFullModel`). Reuses the prepared plan, phase
// schedules, scratch/handoff leases, persistent retained-logits pool,
// `PreparedModel::ActiveUse`, and `BatchExecutor` without manufacturing cache
// state or tokens.
// Invariants:
//  - Refuses non-full-model `PreparedModel`s.
//  - Destructor drains all in-flight GPU work before releasing resources.
//  - Steady-state `prefill_chunk`, `project_and_sample`, `decode_step`, and
//    their `submit_*` counterparts perform zero metallm heap or device backing
//    allocations.
class MetalPredictionRunner {
 public:
  struct State;

  static Result<std::shared_ptr<MetalPredictionRunner>> create(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      MetalExecutorOptions options = {});

  ~MetalPredictionRunner();
  MetalPredictionRunner(const MetalPredictionRunner&) = delete;
  MetalPredictionRunner& operator=(const MetalPredictionRunner&) = delete;

  // Synchronous scheduled step entry points (wait on single-submission commit
  // feedback; never issue device-wide waits).
  Result<void> prefill_chunk(std::span<const PredictionPrefillRow> rows,
                             std::span<PredictionRowResult> out_results) const;

  Result<void> project_and_sample(
      std::span<const PredictionSampleRow> rows,
      std::span<PredictionRowResult> out_results) const;

  Result<void> decode_step(std::span<const PredictionDecodeRow> rows,
                           std::span<PredictionRowResult> out_results) const;

  // Asynchronous scheduled step entry points supporting up to
  // `max_in_flight_submissions()` concurrent submissions on disjoint leases.
  // Refusal leaves `on_complete` uninvoked and releases provisional leases
  // immediately. Acceptance invokes `on_complete(ctx, status)` exactly once.
  // Keep `out_results`, any `handoff_out`/`retain_logits_out`, any read
  // `handoff_row`/`retained_logits` leases, and `ctx` alive until completion.
  Result<void> submit_prefill_chunk(std::span<const PredictionPrefillRow> rows,
                                    std::span<PredictionRowResult> out_results,
                                    PredictionStepCallback on_complete,
                                    void* ctx) const noexcept;

  Result<void> submit_project_and_sample(
      std::span<const PredictionSampleRow> rows,
      std::span<PredictionRowResult> out_results,
      PredictionStepCallback on_complete, void* ctx) const noexcept;

  Result<void> submit_decode_step(std::span<const PredictionDecodeRow> rows,
                                  std::span<PredictionRowResult> out_results,
                                  PredictionStepCallback on_complete,
                                  void* ctx) const noexcept;

  std::uint32_t max_in_flight_submissions() const noexcept;
  std::uint32_t layer_count() const noexcept;
  std::uint32_t vocab_size() const noexcept;
  std::uint32_t retained_logits_capacity() const noexcept;

  explicit MetalPredictionRunner(std::shared_ptr<State> state);

 private:
  friend struct State;
  friend class HandoffRowLease;
  friend class RetainedLogitsLease;
  std::shared_ptr<State> state_;
};

// Zero-copy interior view into a Metal-owned shared FP16 cache plane for
// direct Core ML / ANE prefill output over a contiguous reserved page run.
// Invariants:
//  - `data` points into a `MTL::ResourceStorageModeShared` buffer retained by
//    the owning `PreparedModel` (`ActiveUse` must remain live through producer
//    completion).
//  - `padded_tokens` covers the complete compiled chunk run (`page_count *
//    logical_page_tokens`), while `valid_tokens <= padded_tokens` marks the
//    rows actually populated.
//  - Direct output is accepted ONLY when the producer actually returned `data`
//    unchanged (`accept_direct_ane_output_backing`); if backing differs, the
//    caller routes through prebudgeted staged scatter or intact Metal recovery.
struct DirectAnePlaneView {
  std::uint32_t plane_index = 0;
  std::uint32_t owner_id = 0;
  runtime::CachePlaneKind kind = runtime::CachePlaneKind::kKey;
  Encoding encoding = Encoding::kF16;
  void* data = nullptr;
  std::uint64_t byte_length = 0;
  std::uint32_t start_page = 0;
  std::uint32_t page_count = 0;
  std::uint32_t padded_tokens = 0;
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint64_t row_stride_bytes = 0;
};

// Describes one GPU cache memory operation executed on a `PreparedModel`'s
// preallocated Metal 4 state pools (copy-on-write partial tail, fixed-state
// checkpoint copy, paged append, staged ANE scatter with optional FP16->BF16
// conversion, or paged gather readback).
struct CacheTransferDescriptor {
  enum class Op : std::uint8_t {
    kCopyPartialTail,
    kCopyFixedCheckpoint,
    kPagedAppend,
    kStagedScatter,
    kPagedGather,
  };
  Op op = Op::kCopyPartialTail;
  std::uint32_t physical_group_id = 0;
  std::uint32_t src_page_or_slot = 0;
  std::uint32_t dst_page_or_slot = 0;
  std::uint64_t start_token = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  std::uint64_t page_table_base_logical_page = 0;
  std::span<const std::uint32_t> page_table;
  // Source encoding for kPagedAppend / kStagedScatter (supports FP16 -> BF16
  // conversion when destination planes use BF16).
  Encoding source_encoding = Encoding::kF16;
  // Disjoint leased staging buffer slice (`staging_slot` from a live
  // `StagingLease`, byte range `[staging_offset_bytes, staging_offset_bytes +
  // staging_byte_length)`). When `staging_byte_length == 0`, uses the remainder
  // of `staging_slot` from `staging_offset_bytes`. Distinct transfers within
  // one batch or across concurrent submissions use disjoint slices/slots so
  // payloads never collide at byte zero.
  std::uint32_t staging_slot = 0;
  std::uint64_t staging_offset_bytes = 0;
  std::uint64_t staging_byte_length = 0;
};

// Outcome of one Metal 4 cache command batch.
struct CacheExecutionMetrics {
  std::uint64_t bytes_transferred = 0;
  std::uint32_t dispatches_encoded = 0;
  double gpu_time_ms = 0.0;
};

// Options for constructing a `MetalCacheRuntime` bound to a `PreparedModel`.
// Zero fields inherit exact planned capacities from
// `prepared_model->cache_transfer_resources()` (already charged in
// `MemoryEstimate` and allocated in `PreparedModel`). Explicit values must not
// exceed the prepared plan's budgeted capacities.
struct MetalCacheRuntimeOptions {
  // Optional cap on concurrent Metal 4 command slots (0 inherits planned
  // `command_slot_count`).
  std::uint32_t command_slots = 0;
};

// Asynchronous completion callback for `MetalCacheRuntime::submit_transfers`.
// Invoked exactly once per accepted submission from the Metal 4 commit
// feedback handler (zero heap allocation).
using CacheTransferCallback = void (*)(
    void* ctx, bool gpu_ok, const CacheExecutionMetrics& metrics) noexcept;

class CacheRowProducer;

// Production Metal 4 cache memory execution engine bound to one
// `PreparedModel`. Binds directly to the prepared model's budgeted state
// pools, planned staging slices, and planned command metadata buffers so
// runtime creation and steady-state transfers perform zero unbudgeted device
// allocations and zero steady-state metallm heap allocations.
// Invariants:
//  - Owns and drains all submitted GPU work before destruction.
//  - Never performs live defragmentation or device-wide waits on the hot path.
//  - Disjoint `StagingLease` slices prevent payload aliasing across rows in a
//    batch and across concurrently in-flight GPU submissions.
//  - Direct Core ML output views bind interior slices of Metal-owned shared
//    FP16 buffers and are accepted ONLY after verifying the returned backing
//    matches the requested view pointer.
class MetalCacheRuntime {
 public:
  struct State;

  // Move-only RAII lease over one preallocated shared staging slot owned by
  // `MetalCacheRuntime` (and backed by `PreparedModel`). Remains valid until
  // `release()` or destruction; returning a lease immediately makes the slot
  // available to waiting producers without heap or device allocations.
  class StagingLease {
   public:
    StagingLease() = default;
    StagingLease(StagingLease&& other) noexcept;
    StagingLease& operator=(StagingLease&& other) noexcept;
    StagingLease(const StagingLease&) = delete;
    StagingLease& operator=(const StagingLease&) = delete;
    ~StagingLease();

    explicit operator bool() const noexcept { return state_ != nullptr; }
    std::uint32_t slot_index() const noexcept { return slot_index_; }
    std::span<std::byte> bytes() const noexcept { return view_; }
    std::uint64_t capacity_bytes() const noexcept { return view_.size(); }
    void release() noexcept;

   private:
    friend class MetalCacheRuntime;
    friend struct State;
    StagingLease(std::shared_ptr<State> state, std::uint32_t slot_index,
                 std::span<std::byte> view) noexcept;
    std::shared_ptr<State> state_;
    std::uint32_t slot_index_ = 0;
    std::span<std::byte> view_;
  };

  static Result<std::shared_ptr<MetalCacheRuntime>> create(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      MetalCacheRuntimeOptions options = {});

  ~MetalCacheRuntime();
  MetalCacheRuntime(const MetalCacheRuntime&) = delete;
  MetalCacheRuntime& operator=(const MetalCacheRuntime&) = delete;

  // Binds zero-copy interior views over Metal-owned shared FP16 planes for a
  // contiguous reserved page run (`[start_page, start_page + page_count)`) in
  // `physical_group_id`. Fails with kUnsupported if any plane in the group is
  // not `direct_ane_compatible` or `kSharedCpuGpu`, or kInvalidArgument if out
  // of bounds. Zero heap allocations into caller-provided `out_views`.
  Result<std::size_t> bind_direct_ane_output_views(
      std::uint32_t physical_group_id, std::uint32_t start_page,
      std::uint32_t page_count,
      std::span<DirectAnePlaneView> out_views) const noexcept;

  // Verifies that every Core ML / ANE output buffer pointer returned by
  // prediction matches the exact Metal-owned shared view pointer requested in
  // `requested_views`. Returns true iff direct zero-copy output is accepted.
  static bool accept_direct_ane_output_backing(
      std::span<const DirectAnePlaneView> requested_views,
      std::span<const void* const> returned_data_ptrs) noexcept;

  // Planned staging pool geometry.
  std::uint32_t staging_slot_count() const noexcept;
  std::uint64_t staging_slot_capacity_bytes(
      std::uint32_t slot_index = 0) const noexcept;
  std::uint32_t command_slot_count() const noexcept;

  // Acquires an exclusive preallocated staging slot whose capacity is at least
  // `min_bytes`. `try_acquire_staging_lease` never blocks;
  // `acquire_staging_lease` waits until an in-flight lease is returned or
  // shutdown begins. Fails with `kLimitExceeded` if no planned slot is large
  // enough for `min_bytes`.
  Result<StagingLease> try_acquire_staging_lease(
      std::uint64_t min_bytes = 0) const noexcept;
  Result<StagingLease> acquire_staging_lease(std::uint64_t min_bytes = 0) const;

  // Executes an ordered sequence of GPU cache transfers (with explicit Metal 4
  // intrapass barriers between transfers) on the persistent Metal 4 queue and
  // waits on that single submission's commit feedback (no device-wide wait).
  // Always collects GPU timing metrics. Zero metallm heap or device
  // allocations in steady state.
  Result<CacheExecutionMetrics> execute_transfers(
      std::span<const CacheTransferDescriptor> transfers) const;

  // Submits an ordered sequence of GPU cache transfers asynchronously on a
  // preallocated Metal 4 command slot. Invokes `on_complete(ctx, gpu_ok,
  // metrics)` once on commit feedback. When `collect_timing` is false, skips
  // GPU start/end timestamp queries on the feedback path. Zero metallm heap or
  // device allocations in steady state.
  Result<void> submit_transfers(
      std::span<const CacheTransferDescriptor> transfers,
      CacheTransferCallback on_complete, void* ctx,
      bool collect_timing = false) const;

  explicit MetalCacheRuntime(std::shared_ptr<State> state);

 private:
  friend Result<std::shared_ptr<const inference::BatchExecutor>>
  create_cache_batch_executor(std::shared_ptr<MetalCacheRuntime> runtime,
                              std::shared_ptr<const CacheRowProducer> producer);
  std::shared_ptr<State> state_;
};

// Result of one row produced by a `CacheRowProducer` bound to
// `create_cache_batch_executor`.
struct CacheProducedRow {
  // True iff every required state group for this row was genuinely produced
  // (or verified direct-backed) and may be confirmed once GPU transfers finish.
  // False leaves `state_confirmed = false` and `storage_generation = 0` so no
  // reusable cache generation is ever created from missing/unsupported work.
  bool produced_state = false;
  // Encoding of staged KV/index bytes written into the leased staging range.
  Encoding source_encoding = Encoding::kF16;
  // True when `produced_state` for a `kProjectAndSample` or `kDecodeStep` row
  // also produced a sampled token ID.
  bool produced_token = false;
  std::uint32_t sampled_token_id = 0;
  bool sampled_token_processed = false;
};

// Production producer hook consumed by `create_cache_batch_executor`.
// Supplies real produced row payloads into leased staging buffers or bound
// direct shared FP16 views and performs sampling; production never fabricates
// scripted tokens or confirms unproduced state.
class CacheRowProducer {
 public:
  virtual ~CacheRowProducer() = default;

  // Produces direct shared FP16 outputs for a `kAneDirect` prefill chunk into
  // `views`, writing each plane's actually returned backing pointer into
  // `out_returned_ptrs` (`out_returned_ptrs.size() == views.size()`).
  // `create_cache_batch_executor` independently verifies
  // `accept_direct_ane_output_backing(views, out_returned_ptrs)` before
  // accepting direct output.
  virtual Result<CacheProducedRow> produce_direct_ane_row(
      const inference::BatchRow& row, std::uint32_t physical_group_id,
      std::span<const DirectAnePlaneView> views,
      std::span<const void*> out_returned_ptrs) const = 0;

  // Produces staged payload bytes for `physical_group_id` into the caller's
  // disjoint leased `dst_staging` buffer (for `kMetal` prefill, `kAneStaged`
  // scatter, `kDecodeStep`, or `kFixedCheckpointSlots` advancement).
  // `out_bytes_written` reports bytes populated inside `dst_staging`.
  virtual Result<CacheProducedRow> produce_staged_group_row(
      const inference::BatchRow& row, std::uint32_t physical_group_id,
      std::span<std::byte> dst_staging,
      std::uint64_t& out_bytes_written) const = 0;

  // Samples next token for `kProjectAndSample` or `kDecodeStep`.
  virtual Result<CacheProducedRow> sample_row(
      const inference::BatchRow& row) const = 0;
};

// Creates a production `BatchExecutor` combining `MetalCacheRuntime` with a
// real `CacheRowProducer`.
// Invariants:
//  - Refuses construction (`kInvalidArgument`) if `runtime` or `producer` is
//    null.
//  - Executes every row's `pending_copies` (CoW partial tail, fixed checkpoint
//    copy), validates `accept_direct_ane_output_backing` for `kAneDirect`
//    (degrading to leased `kStagedScatter` ONLY when the plan supports staged
//    transfer and the producer supplies staged bytes; otherwise failing without
//    confirming state), leases disjoint staging slices per row/submission, and
//    confirms `storage_generation` ONLY after GPU commit feedback succeeds on
//    genuinely produced rows.
Result<std::shared_ptr<const inference::BatchExecutor>>
create_cache_batch_executor(std::shared_ptr<MetalCacheRuntime> runtime,
                            std::shared_ptr<const CacheRowProducer> producer);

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
