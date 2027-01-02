#ifndef METALLM_RUNTIME_EXECUTION_HPP_
#define METALLM_RUNTIME_EXECUTION_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/models/adapter.hpp"

namespace metallm::runtime {

// Facts about the Metal device and installed Mac reported by the system.
// These are reported ceilings and budgets, not guaranteed allocation capacity.
struct DeviceCapabilities {
  std::string name;
  std::uint64_t registry_id = 0;
  std::vector<int> apple_families;  // e.g. {7, 8, 9}.
  bool unified_memory = false;
  std::uint64_t max_buffer_length = 0;
  std::uint64_t recommended_max_working_set = 0;
  std::uint64_t page_size = 0;  // Host VM page size.
  // Total physical unified RAM reported by the OS (0 when unspecified in
  // synthetic tests).
  std::uint64_t unified_memory_bytes = 0;
  // OS build identifier (e.g. macOS kern.osversion) used for backend and
  // compiled-asset compatibility scoping.
  std::string os_build;
  // Host product version for API availability, independent of GPU family.
  std::uint32_t os_major_version = 0;
  std::uint32_t os_minor_version = 0;
  // True when the Metal device reports MTL::GPUFamilyMetal4.
  bool supports_metal4 = false;
  // Device compute threadgroup limits reported by MTL::Device.
  std::uint64_t max_threadgroup_memory_length = 0;
  std::uint32_t max_threads_per_threadgroup_x = 0;
  std::uint32_t max_threads_per_threadgroup_y = 0;
  std::uint32_t max_threads_per_threadgroup_z = 0;
  friend bool operator==(const DeviceCapabilities&,
                         const DeviceCapabilities&) = default;
};

// Fixed hardware and OS profile recorded for one metallm installation.
struct InstallationProfile {
  DeviceCapabilities device;
  std::uint32_t abi_version = 1;
  friend bool operator==(const InstallationProfile&,
                         const InstallationProfile&) = default;
};

// Queries the system default Metal device and host OS/memory facts.
// Returns kNotFound without a Metal device.
Result<DeviceCapabilities> query_default_device();

// User-facing ANE prefill policy shared by the library, CLI, and server/UI.
enum class AnePrefillPolicy : std::uint8_t {
  kAuto,      // Default: follow planner recommendation (Metal absent evidence).
  kEnabled,   // Prefer full ANE prefill for eligible prompts; reject if none.
  kDisabled,  // Use Metal exclusively; reserve zero ANE memory.
};

std::string_view ane_prefill_policy_name(AnePrefillPolicy policy) noexcept;
std::optional<AnePrefillPolicy> parse_ane_prefill_policy(
    std::string_view text) noexcept;

enum class ExecutionTarget : std::uint8_t {
  kMetal,
  kAne,
};

enum class ExecutionPhase : std::uint8_t {
  kPrefill,
  kDecode,
  kProjectAndSample,
  kHandoff,
};

std::string_view execution_target_name(ExecutionTarget target) noexcept;
std::string_view execution_phase_name(ExecutionPhase phase) noexcept;

// Measured placement evidence supplied by a backend or benchmark profile for
// a specific shape and concurrency envelope. Absent evidence, `kAuto` defaults
// to Metal without inventing thresholds or benchmark data.
struct MeasuredPlacementEvidence {
  bool prefers_ane_fresh = false;
  bool prefers_ane_resumed = false;
  // Measured prompt-length envelope [min_overlap_prompt_tokens,
  // max_overlap_prompt_tokens] where overlapping ANE fresh prefill with active
  // GPU decode wins under `AnePrefillPolicy::kAuto` (0 means unbounded on that
  // side).
  std::uint32_t min_overlap_prompt_tokens = 0;
  std::uint32_t max_overlap_prompt_tokens = 0;
  std::optional<double> ane_ttft_ms;
  std::optional<double> metal_ttft_ms;
  std::optional<double> ongoing_decode_p95_delta_ms;
  std::optional<double> transfer_cost_ms;
  std::string rationale;
  friend bool operator==(const MeasuredPlacementEvidence&,
                         const MeasuredPlacementEvidence&) = default;
};

// Optional one-step single-row Metal decode lookahead plan resolved at
// configuration and persisted inside `ExecutionPlan`.
// Invariants:
//  - `enabled == true` requires `max_lead_steps == 1`,
//    `selected_id_slots >= 3`, `page_table_views_per_sequence >= 2`,
//    all state owners supporting a private append preserving the confirmed
//    position (full-history KV only; no sliding-window eviction or in-place
//    recurrent updates), and at least two disjoint Metal decode/projection
//    submission slots fitting within the plan's reservation.
//  - Ordinary single-submit plans leave `enabled == false`,
//    `max_lead_steps == 0`, `selected_id_slots == 0`, and
//    `page_table_views_per_sequence == 1`.
struct DecodeLookaheadPlan {
  bool enabled = false;
  std::uint32_t max_lead_steps = 0;
  std::uint32_t selected_id_slots = 0;
  std::uint32_t page_table_views_per_sequence = 1;
  friend bool operator==(const DecodeLookaheadPlan&,
                         const DecodeLookaheadPlan&) = default;
};

// Optional full-phase ANE prefill capability declared by an
// ExecutionImplementation for one resolved model, device and shape envelope.
// Invariants:
//  - Full ANE prefill requires complete graph coverage, export of every
//    physical state owner to Metal, export of the final normalized hidden row,
//    last-chunk padding masking, and positive chunk length.
//  - Prefix import from Metal for resumed turns is gated independently via
//    `imports_prefix_from_metal`.
//  - Direct shared output (`direct_shared_backing`) requires compatible shared
//    FP16 planes (`kv_output_encoding == kF16`, dense strides, aligned base);
//    staged scatter (`supports_staged_transfer` or `handoff_staging_bytes > 0`)
//    budgets bounded staging for conversion/scatter when direct runs cannot be
//    bound.
//  - Output projection, sampling and decode always stay on Metal.
//  - `ane_weight_bytes` is charged separately from Metal weights unless
//    `shares_resident_weights_with_metal` is true.
struct AnePrefillCapability {
  bool full_graph_coverage = false;
  bool exports_all_state_to_metal = false;
  bool exports_final_normalized_row = false;
  bool masks_last_chunk_padding = false;
  bool imports_prefix_from_metal = false;
  bool direct_shared_backing = false;
  bool supports_staged_transfer = false;
  Encoding kv_output_encoding = Encoding::kF16;
  std::uint64_t kv_output_alignment = 256;
  std::uint32_t max_chunk_tokens = 0;
  std::uint64_t ane_weight_bytes = 0;
  bool shares_resident_weights_with_metal = false;
  std::uint64_t ane_scratch_bytes = 0;
  std::uint64_t handoff_staging_bytes = 0;
  std::uint64_t retained_metal_fallback_bytes = 0;
  std::uint64_t ane_preparation_peak_bytes = 0;
  std::uint32_t max_concurrent_predictions = 1;
  std::uint32_t output_handoff_slots = 1;
  std::uint32_t state_transfer_slots = 1;
  std::uint32_t staging_slots = 1;
  bool supports_overlap_with_decode = false;
  std::optional<MeasuredPlacementEvidence> measured_evidence;
  std::string ineligibility_reason;
  friend bool operator==(const AnePrefillCapability&,
                         const AnePrefillCapability&) = default;
};

// Exact logical handoff contract for a prompt suffix of N > 0 valid tokens
// starting at prefix position P.
struct PrefillHandoffContract {
  std::uint64_t prefix_position = 0;
  std::uint64_t suffix_tokens = 0;
  std::uint32_t chunk_tokens = 0;
  std::uint32_t chunk_count = 0;
  std::uint32_t last_chunk_valid_tokens = 0;
  std::uint32_t last_chunk_padding_tokens = 0;
  std::uint64_t state_position_after = 0;           // P + N
  std::uint64_t final_normalized_row_position = 0;  // P + N - 1
  ExecutionTarget prefill_target = ExecutionTarget::kMetal;
  ExecutionTarget projection_and_decode_target = ExecutionTarget::kMetal;
  bool imports_retained_prefix = false;
  bool direct_shared_backing = false;
  bool masks_last_chunk_padding = true;
  bool independent_decode_runnable_during_handoff = true;
  friend bool operator==(const PrefillHandoffContract&,
                         const PrefillHandoffContract&) = default;
};

// Functional slot role for a scratch/handoff buffer when a backend declares
// concurrent prediction, output handoff, state transfer, or staging slots.
enum class ScratchBufferRole : std::uint8_t {
  kGeneral,
  kPrediction,
  kOutputHandoff,
  kStateTransfer,
  kStaging,
};

// One transient workspace / handoff / staging buffer declared by a backend
// schedule for offline interval-packed offset assignment.
// Invariants:
//  - `size_bytes > 0`, `alignment` is a power of two >= 1, and
//    `first_step <= last_step`.
//  - Any view or outstanding async reader extends `last_step` to its final
//    ordered consumer; reuse occurs strictly after `last_step`.
//  - `whole_buffer_required == true` assigns a dedicated buffer slot rather
//    than suballocating an offset inside a shared arena.
//  - Simultaneous slots sharing a non-general `role` are placed in disjoint
//    backing ranges and never alias one another.
struct ScratchBufferSpec {
  std::uint32_t id = 0;
  std::string name;
  ExecutionPhase phase = ExecutionPhase::kPrefill;
  ExecutionTarget target = ExecutionTarget::kMetal;
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment = 256;
  std::int32_t first_step = 0;
  std::int32_t last_step = 0;
  bool whole_buffer_required = false;
  bool cpu_visible = false;
  bool metal_resident = true;
  ScratchBufferRole role = ScratchBufferRole::kGeneral;
  std::uint32_t slot_index = 0;
  friend bool operator==(const ScratchBufferSpec&,
                         const ScratchBufferSpec&) = default;
};

struct ScratchScheduleSpec {
  std::vector<ScratchBufferSpec> buffers;
  bool allow_prefill_decode_overlap = false;
  std::uint32_t prediction_slots = 1;
  std::uint32_t output_slots = 1;
  std::uint32_t state_slots = 1;
  std::uint32_t staging_slots = 1;
  friend bool operator==(const ScratchScheduleSpec&,
                         const ScratchScheduleSpec&) = default;
};

// One named source tensor input consumed by a weight transformation (e.g.,
// primary weight plus quantization scale and zero-point tensors).
struct TransformInput {
  std::string name;          // Stable input role, e.g. "weight", "scale".
  std::uint32_t tensor = 0;  // Index into ArtifactDescription::tensors.
  std::uint64_t byte_offset = 0;
  std::uint64_t byte_length = 0;  // 0 means the tensor's full byte range.
  friend bool operator==(const TransformInput&,
                         const TransformInput&) = default;
};

// One physical transformed output allocation produced by
// ExecutionImplementation::transform. Multiple WeightPlacement bindings may
// reference views within the same TransformOutputSpec.
struct TransformOutputSpec {
  std::uint32_t id = 0;  // Unique within ExecutionRequirements::transforms.
  Encoding output_encoding = Encoding::kF16;
  std::uint64_t output_bytes = 0;
  std::uint64_t alignment = 1;  // Power of two >= 1.
  std::vector<TransformInput> inputs;
  // Deterministic implementation parameters affecting the transformed output
  // bytes (included in derived-asset identity).
  std::string parameters;
  friend bool operator==(const TransformOutputSpec&,
                         const TransformOutputSpec&) = default;
};

// Borrowed source bytes for one TransformInput passed to transform().
struct NamedInputView {
  std::string_view name;
  std::uint32_t tensor = 0;
  std::span<const std::byte> bytes;
};

// How preparation must provide one bound weight (or one of its named
// auxiliaries) to the execution implementation.
// Invariants:
//  - Every ResolvedModel::bindings entry must have exactly one primary
//    placement (auxiliary_name == std::nullopt).
//  - Every AuxiliaryTensorRef on a binding must either have an explicit
//    placement with matching (binding, auxiliary_name) or be consumed as a
//    TransformInput of that binding's TransformOutputSpec.
struct WeightPlacement {
  enum class Kind : std::uint8_t {
    kSourceBytes,  // Use the artifact bytes unchanged (mapped, no copy).
    kTransformed,  // View into a TransformOutputSpec allocation.
  };
  std::uint32_t binding = 0;  // Index into ResolvedModel::bindings.
  // Absent for the binding's primary weight; otherwise matches an
  // AuxiliaryTensorRef::name on ResolvedModel::bindings[binding].
  std::optional<std::string> auxiliary_name;
  Kind kind = Kind::kSourceBytes;
  // For kTransformed: TransformOutputSpec::id and byte range within it.
  std::uint32_t transform_output = 0;
  std::uint64_t view_offset = 0;
  std::uint64_t view_length = 0;  // 0 means the entire transform output.
  friend bool operator==(const WeightPlacement&,
                         const WeightPlacement&) = default;
};

// Per-sequence full-history token-block state: bytes_per_block * ceil(T / B).
// Non-empty states require bytes_per_block > 0 and block_tokens > 0.
struct FullHistoryStateAllocation {
  std::uint64_t bytes_per_block = 0;
  std::uint32_t block_tokens = 0;  // Must be > 0.
  friend bool operator==(const FullHistoryStateAllocation&,
                         const FullHistoryStateAllocation&) = default;
};

// Per-sequence window-bounded token-block state:
// bytes_per_block * ceil(min(T, window_tokens + overlap_tokens) / B).
// Non-empty states require bytes_per_block > 0 and block_tokens > 0.
struct WindowBoundedStateAllocation {
  std::uint64_t bytes_per_block = 0;
  std::uint32_t block_tokens = 0;    // Must be > 0.
  std::uint64_t window_tokens = 0;   // Must be >= semantic window.
  std::uint64_t overlap_tokens = 0;  // Implementation-required extra overlap.
  friend bool operator==(const WindowBoundedStateAllocation&,
                         const WindowBoundedStateAllocation&) = default;
};

// Per-sequence fixed-size state independent of context length.
// Non-empty FixedTensorState descriptors require bytes > 0.
struct FixedSizeStateAllocation {
  std::uint64_t bytes = 0;
  friend bool operator==(const FixedSizeStateAllocation&,
                         const FixedSizeStateAllocation&) = default;
};

using StateRetentionRequirement =
    std::variant<FullHistoryStateAllocation, WindowBoundedStateAllocation,
                 FixedSizeStateAllocation>;

// Physical storage access mode for a persistent cache pool or plane.
// Metal-only cache defaults to kPrivateGpu; direct ANE shared output uses
// kSharedCpuGpu over Metal-owned shared FP16 buffers.
enum class CacheStorageAccess : std::uint8_t {
  kPrivateGpu,
  kSharedCpuGpu,
};

// Logical role of one physical cache plane inside a PhysicalStateGroup.
enum class CachePlaneKind : std::uint8_t {
  kKey,
  kValue,
  kCompressedIndexKey,
  kFixedTensor,
};

// Axis ordering for one physical cache plane.
// Baseline KV uses separate token-major K and V planes ordered by:
//   [physical_page, token_in_page, kv_head, channel] (channels contiguous).
enum class CachePlaneOrder : std::uint8_t {
  kPageTokenHeadChannel,
  kFixedTensor,
};

// Physical lifetime class of a group sharing page IDs or fixed checkpoint
// slots. Distinct from StateProgressGroup (owners may advance in lockstep while
// recycling pages on independent lifetimes, e.g. Gemma 4 global vs sliding).
enum class CachePhysicalGroupKind : std::uint8_t {
  kFullHistoryPages,
  kSlidingWindowPages,
  kFixedCheckpointSlots,
};

// Baseline logical tokens per KV page (independent of attention work tile).
inline constexpr std::uint32_t kDefaultCachePageTokens = 16;

// Physical storage requirement for one models::StateSpec entry.
// Non-alias states must carry distinct `owner_id` values. An alias requires a
// matching semantic `models::StateSpec::alias_of_state` declaration, compatible
// geometry/reset semantics, and identical physical owner, encoding, alignment,
// fixed_metadata_bytes, storage_access and retention so independent mutable
// state can never be silently erased.
struct StateRequirement {
  std::uint32_t state_id = 0;  // Matches models::StateSpec::id.
  std::uint32_t owner_id = 0;  // Physical allocation owner identity.
  Encoding encoding = Encoding::kF16;
  std::uint64_t alignment = 1;             // Power of two >= 1.
  std::uint64_t fixed_metadata_bytes = 0;  // Per-sequence metadata cost.
  StateRetentionRequirement retention;
  std::optional<std::uint32_t> alias_of_state_id;
  CacheStorageAccess storage_access = CacheStorageAccess::kPrivateGpu;
  // Optional kernel attention work tile (0 = unspecified), explicitly
  // independent of logical page length `block_tokens`.
  std::uint32_t attention_tile_tokens = 0;
  friend bool operator==(const StateRequirement&,
                         const StateRequirement&) = default;
};

// The workload envelope scratch requirements are computed for.
struct ShapeEnvelope {
  std::uint32_t max_sequences;
  std::uint32_t max_batch_tokens;
  std::uint64_t max_context_tokens;
  // Optional Metal scratch budget ceiling (bytes) derived from remaining
  // device/ledger working set after weights and state. Zero means unbounded
  // beyond `DeviceCapabilities` limits.
  std::uint64_t metal_scratch_budget_bytes = 0;
};

// Optional persistent retained-logits storage requirement declared by an
// ExecutionImplementation that produces and consumes independent next-token
// prediction rows across turns. Absent (std::nullopt) when the backend does
// not support persistent retained predictions (keeping retained-logits reuse
// ineligible and replaying safely).
struct RetainedLogitsRequirement {
  Encoding encoding = Encoding::kF16;  // kF16, kBF16, or kF32.
  std::uint64_t alignment = 256;       // Power of two >= 1.
  // Maximum persistent retained prediction rows requested (0 derives
  // `max_cache_entries + effective_max_sequences`, capped by remaining
  // `cache_budget_bytes` and `device.max_buffer_length`).
  std::uint32_t max_slots = 0;
  friend bool operator==(const RetainedLogitsRequirement&,
                         const RetainedLogitsRequirement&) = default;
};

struct ExecutionRequirements {
  std::vector<WeightPlacement> weights;
  std::vector<TransformOutputSpec> transforms;
  std::vector<StateRequirement> state;
  std::optional<RetainedLogitsRequirement> retained_logits;
  std::uint64_t host_overhead_bytes = 0;          // Steady host overhead.
  std::uint64_t transient_preparation_bytes = 0;  // Peak during transforms.
  // False when backend costs are missing or unmeasured for this model/device,
  // causing assessment to report Status::kIncomplete rather than guessing.
  bool costs_complete = true;
  std::string missing_cost_reason;
};

struct ScratchLayoutPlan;

// Shape- and concurrency-dependent steady and transient costs beyond
// model-only `ExecutionRequirements`. Returned by
// `ExecutionImplementation::shape_costs()` once the real `ShapeEnvelope` is
// known.
struct ExecutionShapeCosts {
  // Additional steady host bytes (command slot state, pipeline metadata,
  // diagnostic capture capacity in diagnostic builds).
  std::uint64_t host_overhead_bytes = 0;
  // Additional steady Metal working set bytes beyond `ScratchLayoutPlan`
  // arenas (command allocator backing, compiled pipeline GPU storage).
  // Counted in both unified steady bytes and combined live Metal working set.
  std::uint64_t metal_overhead_bytes = 0;
  // Additional transient preparation peak bytes during pipeline compilation.
  std::uint64_t transient_preparation_bytes = 0;
  friend bool operator==(const ExecutionShapeCosts&,
                         const ExecutionShapeCosts&) = default;
};

// Opaque RAII handle representing one backend-bound prepared program asset
// (e.g., compiled Metal pipeline library or Core ML program handle) retained
// by a `PreparedModel` for its full lifetime (and kept alive by `ActiveUse`).
class PreparedProgramAsset {
 public:
  virtual ~PreparedProgramAsset() = default;
  virtual std::string_view asset_key() const = 0;
};

// A set of kernels (or a framework runtime) able to execute resolved models.
// Implementations are registered explicitly; their transforms, schedules and
// scratch requirements define the representation configuration persists and
// preparation binds.
class ExecutionImplementation {
 public:
  virtual ~ExecutionImplementation() = default;
  virtual std::string_view id() const = 0;
  virtual std::uint32_t version() const = 0;

  // Stable backend/compiler/OS compatibility identity included in persisted
  // execution plan keys. Defaults to `<id>@v<version>:<os_build>`.
  virtual std::string backend_compatibility_key(
      const DeviceCapabilities& device) const;

  // kUnsupported, with the reason, when this implementation cannot run the
  // model on the device.
  virtual Result<ExecutionRequirements> requirements(
      const models::ResolvedModel& model,
      const DeviceCapabilities& device) const = 0;

  // Scratch and staging bytes for the envelope.
  virtual Result<std::uint64_t> scratch_bytes(
      const models::ResolvedModel& model, const ShapeEnvelope& shape) const = 0;

  // Detailed scratch buffer schedule with lifetimes, alignments and allowed
  // overlap. Defaults to a single Metal workspace sized by `scratch_bytes()`.
  virtual Result<ScratchScheduleSpec> scratch_schedule(
      const models::ResolvedModel& model, const ShapeEnvelope& shape,
      ExecutionTarget prefill_target) const;

  // Device-aware scratch schedule overload invoked by the planner so backends
  // select once against actual hardware capabilities rather than fabricating
  // device limits. Defaults to forwarding to the 3-argument overload.
  virtual Result<ScratchScheduleSpec> scratch_schedule(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape, ExecutionTarget prefill_target) const;

  // Shape- and concurrency-dependent steady host, steady Metal, and transient
  // preparation costs computed once the real `ShapeEnvelope` is resolved.
  // Defaults to zero additional cost beyond `requirements()`.
  virtual Result<ExecutionShapeCosts> shape_costs(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape, ExecutionTarget prefill_target) const;

  // Optional full-phase ANE prefill capability for this model, device and
  // envelope. Returns std::nullopt when ANE prefill is not supported.
  virtual std::optional<AnePrefillCapability> ane_prefill_capability(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape) const;

  // Optional prepared one-step single-row Metal decode lookahead plan for this
  // model, device, and envelope. Defaults to disabled (ordinary single-submit
  // scheduling).
  virtual DecodeLookaheadPlan decode_lookahead_plan(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape) const;

  // Optional ahead-of-time program preparation hook invoked during
  // configuration (not on matching repeat loads) for every selected execution
  // target (both fresh and resumed targets when distinct). Returns stable
  // derived asset keys published under `derived_root`.
  virtual Result<std::vector<std::string>> prepare_program_assets(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape, ExecutionTarget prefill_target,
      const std::filesystem::path& derived_root,
      const std::stop_token& stop) const;

  // Layout-aware program preparation overload receiving the final
  // `ScratchLayoutPlan` so physical range hazards are derived from the exact
  // placements bound at load. Defaults to forwarding to the 6-argument hook.
  virtual Result<std::vector<std::string>> prepare_program_assets(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape, const ScratchLayoutPlan& scratch_layout,
      ExecutionTarget prefill_target, const std::filesystem::path& derived_root,
      const std::stop_token& stop) const;

  // Verifies that persisted program assets under `derived_root` exist and are
  // compatible with the selected program and target hardware without mutating
  // disk or recompiling shaders. Defaults to true (existence-only check).
  virtual Result<bool> verify_program_assets(
      const models::ResolvedModel& model, const DeviceCapabilities& device,
      const ShapeEnvelope& shape, const ScratchLayoutPlan& scratch_layout,
      ExecutionTarget prefill_target, const std::filesystem::path& derived_root,
      std::span<const std::string> asset_keys) const;

  // Binds one persisted program asset referenced by
  // `ExecutionPlan::program_assets()` during `prepare()`. The default
  // implementation validates `asset_key`, verifies the asset exists under
  // `derived_root`, and retains a read-only handle to the backing file or
  // directory, failing with kNotFound/kIntegrity if missing or invalid.
  virtual Result<std::shared_ptr<const PreparedProgramAsset>>
  bind_program_asset(const models::ResolvedModel& model,
                     const std::filesystem::path& derived_root,
                     std::string_view asset_key,
                     const std::stop_token& stop) const;

  // Writes the transformed representation for one TransformOutputSpec. Called
  // once per unique TransformOutputSpec; `inputs` matches `output.inputs` in
  // order and `destination.size()` equals `output.output_bytes`.
  virtual Result<void> transform(const models::ResolvedModel& model,
                                 const TransformOutputSpec& output,
                                 std::span<const NamedInputView> inputs,
                                 std::span<std::byte> destination) const = 0;
};

// Registered execution implementations. The production registry is empty
// until Metal kernels exist; with it, every assessment is incomplete and
// names the missing execution implementation.
class ExecutionRegistry {
 public:
  static ExecutionRegistry production();
  void add(std::shared_ptr<const ExecutionImplementation> implementation);
  std::span<const std::shared_ptr<const ExecutionImplementation>>
  implementations() const;

 private:
  std::vector<std::shared_ptr<const ExecutionImplementation>> implementations_;
};

}  // namespace metallm::runtime

#endif  // METALLM_RUNTIME_EXECUTION_HPP_
