#include <Block.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "inference/scheduler_internal.hpp"
#include "metal/metal_internal.hpp"
#include "metal/segment_benchmark.hpp"
#include "metallm/metal/runtime.hpp"
#include "runtime/preparation/prepared_internal.hpp"

extern "C" {
void* objc_autoreleasePoolPush();
void objc_autoreleasePoolPop(void* pool);
}

namespace metallm::metal {

namespace {

using detail::AttentionDispatchParams;
using detail::AttentionProgramMeta;
using detail::AttentionRowMeta;
using detail::AttentionTokenMeta;
using detail::DecoderLayerProgramMeta;
using detail::DecoderProgramMeta;
using detail::DispatchStepKind;
using detail::DispatchStepSpec;
using detail::kAttnKvEncF16;
using detail::kAttnNormRms;
using detail::kBindingBranchIn;
using detail::kBindingEmbedWeight;
using detail::kBindingNormOut;
using detail::kBindingNormWeight;
using detail::kBindingParams;
using detail::kBindingResidualOut;
using detail::kBindingSkipIn;
using detail::kBindingTokenIds;
using detail::kLinearBindingInput;
using detail::kLinearBindingOutput;
using detail::kLinearBindingParams;
using detail::kLinearBindingResidual;
using detail::kLinearBindingRowIndices;
using detail::kLinearBindingWeight;
using detail::kMaxAttentionBatchRows;
using detail::kMaxBufferBindings;
using detail::kMaxCowCopiesPerSubmission;
using detail::kMaxHandoffBatchRows;
using detail::kParamsSliceBytes;
using detail::LinearDispatchParams;
using detail::MetalDispatchProgram;
using detail::own_mtl;
using detail::OwnedMtl;
using detail::PreparedMetalProgramAsset;
using detail::ProgramDispatchCapacities;
using detail::RowRangeVariant;
using detail::SegmentDispatchParams;
using detail::SegmentExecutionMode;
using detail::SegmentWorkloadKind;
using detail::StepBufferSlot;

// Exact host mirrors of structs in `cache_memory.metal` for inline CoW
// partial-tail copies inside an attention submission.
struct alignas(8) CowPlaneGpuDesc {
  std::uint64_t base_offset_bytes = 0;
  std::uint64_t page_or_slot_stride_bytes = 0;
  std::uint64_t row_stride_bytes = 0;
  std::uint64_t staging_offset_bytes = 0;
  std::uint32_t logical_page_tokens = 16;
  std::uint32_t token_to_row_divisor = 1;
  std::uint32_t rows_per_page = 16;
  std::uint32_t dst_encoding = 2;
};
static_assert(sizeof(CowPlaneGpuDesc) == 48);

struct alignas(8) CowTransferParams {
  std::uint32_t plane_count = 0;
  std::uint32_t src_page_or_slot = 0;
  std::uint32_t dst_page_or_slot = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  std::uint32_t src_encoding = 0;
  std::uint32_t chunks_per_plane = 1;
  std::uint32_t reserved = 0;
  std::uint64_t start_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
};
static_assert(sizeof(CowTransferParams) == 48);

constexpr Stage kStage = Stage::kInference;

struct ScopedAutoreleasePool {
  void* token = nullptr;
  ScopedAutoreleasePool() noexcept : token(::objc_autoreleasePoolPush()) {}
  ~ScopedAutoreleasePool() noexcept { ::objc_autoreleasePoolPop(token); }
  ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
  ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
};

std::string ns_error_str(const NS::Error* err) {
  if (err == nullptr || err->localizedDescription() == nullptr ||
      err->localizedDescription()->utf8String() == nullptr) {
    return "unknown Metal error";
  }
  return err->localizedDescription()->utf8String();
}

#ifdef METALLM_DIAGNOSTICS
std::uint64_t elem_size_bytes(Encoding enc) noexcept {
  return enc == Encoding::kF32 ? 4ULL : 2ULL;
}
#endif

const RowRangeVariant* find_row_range(const DispatchStepSpec& step,
                                      std::uint32_t rows) noexcept {
  for (const RowRangeVariant& rr : step.row_ranges) {
    if (rows >= rr.min_rows && rows <= rr.max_rows) {
      return &rr;
    }
  }
  return nullptr;
}

std::string_view segment_boundary_detail(SegmentWorkloadKind kind) noexcept {
  switch (kind) {
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      return "diagnostic segment boundary reached after layer 0 input RMSNorm";
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      return "diagnostic segment boundary reached after layer 0 QKV projection";
    case SegmentWorkloadKind::kQwen3TiedVocabulary:
      return "diagnostic segment boundary reached after tied vocabulary "
             "projection; sampling is not implemented";
    case SegmentWorkloadKind::kLayerAttention:
    case SegmentWorkloadKind::kEmbeddingToLayerAttention:
      return "attention segment boundary reached; remaining model layers and "
             "token sampling are not implemented";
    case SegmentWorkloadKind::kDecoderStack:
      return "decoder stack boundary reached at final residual; final model "
             "RMSNorm, output projection, and token sampling are not "
             "implemented";
    default:
      return "diagnostic segment boundary reached";
  }
}

struct ResolvedBufferSlice {
  std::uint32_t buffer_id = 0;
  std::uint32_t arena_id = 0;
  MTL::Buffer* buffer = nullptr;
  std::uint64_t offset = 0;
  std::uint64_t size_bytes = 0;
  MTL::GPUAddress gpu_address = 0;
  void* cpu_ptr = nullptr;
};

bool slices_overlap(const ResolvedBufferSlice& a,
                    const ResolvedBufferSlice& b) noexcept {
  if (a.buffer != b.buffer || a.size_bytes == 0 || b.size_bytes == 0) {
    return false;
  }
  return a.offset < b.offset + b.size_bytes &&
         b.offset < a.offset + a.size_bytes;
}

Result<ResolvedBufferSlice> resolve_weight_slice(
    const runtime::PreparedModel::State& state, std::uint32_t binding_index,
    const char* role_name) {
  for (const runtime::PreparedWeight& w : state.weights) {
    if (w.binding == binding_index && !w.auxiliary_name.has_value()) {
      if (w.buffer >= state.buffers.size() ||
          state.buffers[w.buffer] == nullptr) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            std::string("prepared weight buffer index out of range for ") +
                role_name);
      }
      MTL::Buffer* buf = state.buffers[w.buffer];
      if (!internal::range_within(w.offset, w.length, buf->length())) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            std::string("prepared weight slice out of bounds for ") +
                role_name);
      }
      return ResolvedBufferSlice{
          .buffer = buf,
          .offset = w.offset,
          .size_bytes = w.length,
          .gpu_address = buf->gpuAddress() + w.offset,
          .cpu_ptr = nullptr,
      };
    }
  }
  return internal::fail(
      Stage::kPreparation, ErrorCode::kNotFound,
      std::string("prepared model is missing required weight binding for ") +
          role_name);
}

Result<MTL::GPUAddress> resolve_linear_weight_address(
    const runtime::PreparedModel::State& state, const DispatchStepSpec& step) {
  if (step.weight_binding_indices.empty()) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "dense linear step has no weight binding indices");
  }
  auto first = resolve_weight_slice(state, step.weight_binding_indices[0],
                                    "dense_linear_weight");
  if (!first) {
    return std::unexpected(first.error());
  }
  if ((first->gpu_address % 8ULL) != 0ULL) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "dense linear weight base GPU address is not 8-byte aligned");
  }
  std::uint64_t total_len = first->size_bytes;
  std::uint64_t expected_next_offset = first->offset + first->size_bytes;
  for (std::size_t i = 1; i < step.weight_binding_indices.size(); ++i) {
    auto next = resolve_weight_slice(state, step.weight_binding_indices[i],
                                     "dense_linear_weight");
    if (!next) {
      return std::unexpected(next.error());
    }
    if (next->buffer != first->buffer || next->offset != expected_next_offset) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "combined dense linear weight slices are not physically contiguous");
    }
    total_len += next->size_bytes;
    expected_next_offset += next->size_bytes;
  }
  const std::uint64_t expected_rows =
      step.fused_swiglu ? (static_cast<std::uint64_t>(step.output_dim) * 2ULL)
                        : static_cast<std::uint64_t>(step.output_dim);
  const auto expected_elems = internal::checked_mul(
      expected_rows, static_cast<std::uint64_t>(step.input_dim));
  const auto expected_bytes = expected_elems
                                  ? internal::checked_mul(*expected_elems, 2ULL)
                                  : std::nullopt;
  if (!expected_bytes || total_len != *expected_bytes) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "dense linear weight byte length does not match step geometry");
  }
  return first->gpu_address;
}

Result<ResolvedBufferSlice> resolve_scratch_slice(
    const runtime::PreparedModel::State& state, std::uint32_t buffer_id,
    bool require_cpu_visible, const char* role_name) {
  const runtime::ScratchPlacement* placement = nullptr;
  for (const runtime::ScratchPlacement& p :
       state.plan.scratch_layout().placements) {
    if (p.buffer_id == buffer_id) {
      placement = &p;
      break;
    }
  }
  if (placement == nullptr) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kNotFound,
        std::string("prepared model scratch layout missing buffer for ") +
            role_name);
  }
  const runtime::PreparedScratchArena* arena = nullptr;
  for (const runtime::PreparedScratchArena& a : state.scratch_arenas) {
    if (a.arena_id == placement->arena_id) {
      arena = &a;
      break;
    }
  }
  if (arena == nullptr || !arena->metal_resident ||
      arena->buffer >= state.buffers.size() ||
      state.buffers[arena->buffer] == nullptr) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        std::string("prepared model scratch arena missing Metal buffer for ") +
            role_name);
  }
  MTL::Buffer* buf = state.buffers[arena->buffer];
  if (!internal::range_within(placement->offset, placement->size_bytes,
                              buf->length())) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        std::string("prepared scratch placement out of bounds for ") +
            role_name);
  }
  void* cpu_ptr = nullptr;
  if (arena->cpu_visible && buf->contents() != nullptr) {
    cpu_ptr = static_cast<std::byte*>(buf->contents()) + placement->offset;
  }
  if (require_cpu_visible && cpu_ptr == nullptr) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        std::string("buffer is not CPU-visible for ") + role_name);
  }
  return ResolvedBufferSlice{
      .buffer_id = buffer_id,
      .arena_id = placement->arena_id,
      .buffer = buf,
      .offset = placement->offset,
      .size_bytes = placement->size_bytes,
      .gpu_address = buf->gpuAddress() + placement->offset,
      .cpu_ptr = cpu_ptr,
  };
}

// Stack-allocated thread-local marker recording active completion callbacks
// for an execution state or core so last-handle release inside a callback can
// defer destruction without self-waiting or spawning a thread.
struct ActiveCallbackScope {
  const void* owner = nullptr;
  const ActiveCallbackScope* prev = nullptr;

  static inline thread_local const ActiveCallbackScope* head = nullptr;

  explicit ActiveCallbackScope(const void* o) noexcept : owner(o), prev(head) {
    head = this;
  }
  ~ActiveCallbackScope() noexcept { head = prev; }
  ActiveCallbackScope(const ActiveCallbackScope&) = delete;
  ActiveCallbackScope& operator=(const ActiveCallbackScope&) = delete;

  static bool is_active(const void* o) noexcept {
    for (const ActiveCallbackScope* cur = head; cur != nullptr;
         cur = cur->prev) {
      if (cur->owner == o) {
        return true;
      }
    }
    return false;
  }
};

struct PageTableSlotCache {
  std::uint64_t backing_id = 0;
  std::uint64_t page_table_version = UINT64_MAX;
  std::uint64_t base_logical_page = UINT64_MAX;
  std::uint32_t page_count = 0;
  bool valid = false;
  bool in_use = false;
};

struct PendingDecoderCow {
  std::uint32_t physical_group_id = 0;
  std::uint32_t src_page = 0;
  std::uint32_t dst_page = 0;
  std::uint32_t valid_tokens = 0;
};

// Coherent mutable execution state shared by all Metal executors and scoped
// runners bound to one `PreparedModel`. Stored on `PreparedModel::State` so
// concurrent or interleaved handles share one authoritative owner for output
// slots, staging slots, device page-table caches, external input writes, and
// runner scratch leases without adding steady-state allocations or extra hot
// checks. `mutex` is always acquired as a leaf lock.
struct SharedMetalMutableState {
  mutable std::mutex mutex;
  std::vector<std::uint8_t> output_slot_in_use;
  std::vector<std::uint8_t> staging_slot_in_use;
  std::vector<std::uint8_t> decode_output_slot_in_use;
  std::vector<std::uint8_t> decode_staging_slot_in_use;
  std::vector<PageTableSlotCache> page_table_cache;
  std::vector<inference::scheduler_internal::TrackedScratchPlacement>
      runner_placements;
  std::uint64_t next_lease_tag = 1;
  std::uint32_t total_in_flight = 0;
  std::uint32_t exec_prefill_in_flight = 0;
  std::uint32_t exec_decode_in_flight = 0;
  std::uint32_t runner_prefill_leases = 0;
  std::uint32_t runner_decode_leases = 0;
  bool page_table_initialized = false;
  bool external_input_initialized = false;
  bool runner_placements_initialized = false;
};

struct SharedMetalStateSizes {
  std::size_t out_slots = 0;
  std::size_t stg_slots = 0;
  std::size_t dec_out_slots = 0;
  std::size_t dec_stg_slots = 0;
  std::size_t pt_slots = 0;
};

std::shared_ptr<SharedMetalMutableState> get_or_init_shared_metal_state(
    const runtime::PreparedModel::State& state, SharedMetalStateSizes sizes) {
  std::shared_ptr<SharedMetalMutableState> shared;
  {
    const std::scoped_lock lock(state.metal_execution_mutex);
    if (!state.metal_execution_state) {
      shared = std::make_shared<SharedMetalMutableState>();
      state.metal_execution_state = shared;
    } else {
      shared = std::static_pointer_cast<SharedMetalMutableState>(
          state.metal_execution_state);
    }
  }
  {
    const std::scoped_lock lock(shared->mutex);
    if (shared->output_slot_in_use.size() < sizes.out_slots) {
      shared->output_slot_in_use.resize(sizes.out_slots, 0U);
    }
    if (shared->staging_slot_in_use.size() < sizes.stg_slots) {
      shared->staging_slot_in_use.resize(sizes.stg_slots, 0U);
    }
    if (shared->decode_output_slot_in_use.size() < sizes.dec_out_slots) {
      shared->decode_output_slot_in_use.resize(sizes.dec_out_slots, 0U);
    }
    if (shared->decode_staging_slot_in_use.size() < sizes.dec_stg_slots) {
      shared->decode_staging_slot_in_use.resize(sizes.dec_stg_slots, 0U);
    }
    if (shared->page_table_cache.size() < sizes.pt_slots) {
      shared->page_table_cache.resize(sizes.pt_slots);
    }
  }
  return shared;
}

std::shared_ptr<SharedMetalMutableState> get_or_init_shared_runner_state(
    const runtime::PreparedModel::State& state) {
  auto shared = get_or_init_shared_metal_state(state, {});
  const runtime::ScratchLayoutPlan& slayout = state.plan.scratch_layout();
  const std::scoped_lock lock(shared->mutex);
  if (!shared->runner_placements_initialized) {
    shared->runner_placements.reserve(slayout.placements.size());
    for (const runtime::ScratchPlacement& p : slayout.placements) {
      shared->runner_placements.push_back(
          inference::scheduler_internal::TrackedScratchPlacement{
              .lease =
                  inference::BatchScratchLease{
                      .buffer_id = p.buffer_id,
                      .arena_id = p.arena_id,
                      .offset = p.offset,
                      .size_bytes = p.size_bytes,
                      .phase = p.phase,
                      .target = p.target,
                      .role = p.role,
                      .slot_index = p.slot_index,
                  },
              .owner_tag = 0,
          });
    }
    shared->runner_placements_initialized = true;
  }
  return shared;
}

template <bool kRecordBenchmarkGpuTime>
class MetalBatchExecutorCore
    : public std::enable_shared_from_this<
          MetalBatchExecutorCore<kRecordBenchmarkGpuTime>> {
 public:
  struct BufferLookupEntry {
    enum class Kind : std::uint8_t {
      kNone = 0,
      kResidual = 1,
      kNormOut = 2,
      kPrimaryOut = 3,
      kSecondaryOut = 4,
      kParams = 5,
      kTokenIds = 6,
      kGatheredInput = 7,
      kHandoffInput = 8,
      kAttnQkvScratch = 9,
      kAttnQScratch = 10,
      kAttnKTmp = 11,
      kAttnVTmp = 12,
      kAttnSplitMs = 13,
      kAttnSplitV = 14,
      kAttnMeta = 15,
      kResidualB = 16,
      kAttnBranchOut = 17,
      kFfnBranchOut = 18,
      kGateUpScratch = 19,
      kFfnActScratch = 20,
      kDiagLayerIn = 21,
      kDiagLayerInNorm = 22,
      kDiagLayerPostAttnRes = 23,
      kDiagLayerFfnNorm = 24,
      kDiagLayerOut = 25,
      kDiagNextInNorm = 26,
    };
    Kind kind = Kind::kNone;
    bool is_decode = false;
    std::uint32_t index = 0;
    std::uint32_t arena_id = 0;
    std::uint64_t offset = 0;
    std::uint64_t size_bytes = 0;
  };

  using PageTableSlotCache = metallm::metal::PageTableSlotCache;

  struct AttentionStaticBindings {
    bool enabled = false;
    std::uint32_t physical_group_id = 0;
    MTL::GPUAddress k_plane_gpu = 0;
    MTL::GPUAddress v_plane_gpu = 0;
    MTL::GPUAddress k_pool_gpu = 0;
    MTL::GPUAddress v_pool_gpu = 0;
    std::uint64_t k_plane_base_offset = 0;
    std::uint64_t v_plane_base_offset = 0;
    std::uint64_t k_page_stride_bytes = 0;
    std::uint64_t k_row_stride_bytes = 0;
    std::uint64_t v_page_stride_bytes = 0;
    std::uint64_t v_row_stride_bytes = 0;
    std::uint32_t k_buffer_index = 0;
    std::uint32_t v_buffer_index = 0;
    std::uint32_t k_page_count = 0;
    std::uint32_t v_page_count = 0;
    MTL::GPUAddress q_norm_weight_gpu = 0;
    MTL::GPUAddress k_norm_weight_gpu = 0;
    MTL::GPUAddress page_table_gpu = 0;
    std::uint32_t* page_table_cpu = nullptr;
    std::uint32_t max_sequences = 0;
    std::uint32_t max_pages_per_seq = 0;
    std::uint64_t row_meta_bytes = 0;
    std::uint64_t tok_meta_bytes = 0;
    std::uint64_t decode_tok_meta_bytes = 0;
  };

  struct DecoderLayerStaticBindings {
    std::uint32_t physical_group_id = 0;
    std::uint32_t pg_slot = 0;
    MTL::GPUAddress input_norm_weight_gpu = 0;
    MTL::GPUAddress ffn_norm_weight_gpu = 0;
    MTL::GPUAddress q_norm_weight_gpu = 0;
    MTL::GPUAddress k_norm_weight_gpu = 0;
    MTL::GPUAddress k_plane_gpu = 0;
    MTL::GPUAddress v_plane_gpu = 0;
    std::uint64_t k_page_stride_bytes = 0;
    std::uint64_t k_row_stride_bytes = 0;
    std::uint64_t v_page_stride_bytes = 0;
    std::uint64_t v_row_stride_bytes = 0;
    std::uint32_t k_page_count = 0;
    std::uint32_t v_page_count = 0;
  };

  struct DecoderCowBufferBatch {
    std::uint32_t physical_group_id = 0;
    std::uint32_t buffer_index = 0;
    MTL::GPUAddress pool_gpu = 0;
    std::uint32_t max_page_count = 0;
    std::uint64_t max_row_stride_bytes = 0;
    std::vector<CowPlaneGpuDesc> planes;
  };

  struct DecoderStaticBindings {
    bool enabled = false;
    std::uint32_t command_buffers_per_slot = 1;
    std::uint32_t max_sequences = 0;
    std::uint32_t max_pages_per_seq = 0;
    std::uint32_t physical_group_count = 1;
    std::vector<std::uint32_t> physical_group_ids;
    std::vector<std::uint32_t> pg_max_pages;
    MTL::GPUAddress page_table_gpu = 0;
    std::uint32_t* page_table_cpu = nullptr;
    std::uint64_t row_meta_bytes = 0;
    std::uint64_t tok_meta_bytes = 0;
    std::uint64_t decode_tok_meta_bytes = 0;
    std::uint64_t cow_copy_stride_bytes = 256;
    std::uint32_t max_cow_copies = 0;
    std::vector<DecoderLayerStaticBindings> layers;
    std::vector<DecoderCowBufferBatch> cow_batches;
  };

  struct HandoffInputSlot {
    std::uint32_t buffer_id = 0;
    MTL::Buffer* buffer = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t size_bytes = 0;
    MTL::GPUAddress gpu_address = 0;
  };

  struct OutputSlot {
    std::uint32_t residual_buffer_id = 0;
    std::uint32_t norm_out_buffer_id = 0;
    std::uint32_t primary_buffer_id = 0;
    std::uint32_t secondary_buffer_id = 0;
    MTL::GPUAddress residual_gpu_address = 0;
    MTL::GPUAddress norm_out_gpu_address = 0;
    MTL::GPUAddress primary_gpu_address = 0;
    MTL::GPUAddress secondary_gpu_address = 0;
    MTL::GPUAddress qkv_scratch_gpu_address = 0;
    MTL::GPUAddress q_scratch_gpu_address = 0;
    MTL::GPUAddress k_tmp_gpu_address = 0;
    MTL::GPUAddress v_tmp_gpu_address = 0;
    MTL::GPUAddress split_ms_gpu_address = 0;
    MTL::GPUAddress split_v_gpu_address = 0;
    MTL::GPUAddress residual_b_gpu_address = 0;
    MTL::GPUAddress attn_branch_out_gpu_address = 0;
    MTL::GPUAddress ffn_branch_out_gpu_address = 0;
    MTL::GPUAddress gate_up_scratch_gpu_address = 0;
    MTL::GPUAddress ffn_act_scratch_gpu_address = 0;
#ifdef METALLM_DIAGNOSTICS
    MTL::Buffer* residual_buffer = nullptr;
    std::uint64_t residual_offset = 0;
    MTL::Buffer* residual_b_buffer = nullptr;
    std::uint64_t residual_b_offset = 0;
    MTL::Buffer* norm_out_buffer = nullptr;
    std::uint64_t norm_out_offset = 0;
    MTL::Buffer* primary_buffer = nullptr;
    std::uint64_t primary_offset = 0;
    const std::byte* residual_cpu_ptr = nullptr;
    std::uint64_t residual_capacity_bytes = 0;
    const std::byte* norm_out_cpu_ptr = nullptr;
    std::uint64_t norm_out_capacity_bytes = 0;
    const std::byte* primary_cpu_ptr = nullptr;
    std::uint64_t primary_capacity_bytes = 0;
    const std::byte* secondary_cpu_ptr = nullptr;
    std::uint64_t secondary_capacity_bytes = 0;
    const std::byte* q_scratch_cpu_ptr = nullptr;
    std::uint64_t q_scratch_capacity_bytes = 0;
    struct DiagCaptureBuf {
      MTL::Buffer* buffer = nullptr;
      std::uint64_t offset = 0;
      const std::byte* cpu_ptr = nullptr;
      std::uint64_t capacity_bytes = 0;
    };
    DiagCaptureBuf diag_layer_in{};
    DiagCaptureBuf diag_layer_in_norm{};
    DiagCaptureBuf diag_layer_post_attn_res{};
    DiagCaptureBuf diag_layer_ffn_norm{};
    DiagCaptureBuf diag_layer_out{};
    DiagCaptureBuf diag_next_in_norm{};
#endif
    bool in_use = false;
  };

  struct StagingSlot {
    std::uint32_t params_buffer_id = 0;
    std::uint32_t token_ids_buffer_id = 0;
    std::uint32_t gathered_input_buffer_id = 0;
    std::uint32_t attn_meta_buffer_id = 0;
    MTL::Buffer* gathered_input_buffer = nullptr;
    std::uint64_t gathered_input_offset = 0;
    MTL::GPUAddress params_gpu_address = 0;
    MTL::GPUAddress token_ids_gpu_address = 0;
    MTL::GPUAddress gathered_input_gpu_address = 0;
    MTL::GPUAddress attn_meta_gpu_address = 0;
    // Non-owning views into preallocated shared `PreparedModel` scratch arenas
    // (lifetime pinned by `prepared_model_` and kept resident by
    // `residency_set_`).
    void* params_cpu_ptr = nullptr;
    void* token_ids_cpu_ptr = nullptr;
    void* attn_meta_cpu_ptr = nullptr;
    bool in_use = false;
  };

  struct CommandSlot {
    OwnedMtl<MTL4::CommandAllocator> allocator;
    OwnedMtl<MTL4::CommandBuffer> command_buffer;
    std::vector<OwnedMtl<MTL4::CommandAllocator>> extra_allocators;
    std::vector<OwnedMtl<MTL4::CommandBuffer>> extra_command_buffers;
    std::vector<const MTL4::CommandBuffer*> commit_cb_ptrs;
    OwnedMtl<MTL4::ArgumentTable> arg_table;
    OwnedMtl<MTL4::CommitOptions> commit_options;
    MTL4::CommitFeedbackHandler feedback_block = nullptr;
    std::uint32_t bound_output_slot = UINT32_MAX;
    std::uint32_t bound_staging_slot = UINT32_MAX;

    bool in_use = false;
    bool active_is_decode = false;
    bool active_tracks_phase = false;
    std::uint32_t active_output_slot = 0;
    std::uint32_t active_staging_slot = 0;
    std::uint64_t submission_id = 0;
    std::uint32_t token_count = 0;
    bool has_projected_turns = false;
    std::vector<std::uint64_t> projected_turn_ids;
    std::vector<std::uint32_t> active_pt_slots;
    std::uint32_t active_pt_slot_count = 0;
    std::vector<PendingDecoderCow> cow_copies;
    std::vector<const inference::BatchPhysicalGroupBinding*> row_pgs;
    std::array<std::uint64_t, kMaxAttentionBatchRows> row_turn_ids{};
    std::array<std::uint32_t, kMaxAttentionBatchRows> row_slot_indices{};
    std::array<std::uint64_t, kMaxAttentionBatchRows> row_start_positions{};
    std::uint32_t row_count = 0;
    inference::BatchCompletion completion;
    std::shared_ptr<const MetalBatchExecutorCore> in_flight_core;

    CommandSlot() = default;
    CommandSlot(CommandSlot&& other) noexcept
        : allocator(std::move(other.allocator)),
          command_buffer(std::move(other.command_buffer)),
          extra_allocators(std::move(other.extra_allocators)),
          extra_command_buffers(std::move(other.extra_command_buffers)),
          commit_cb_ptrs(std::move(other.commit_cb_ptrs)),
          arg_table(std::move(other.arg_table)),
          commit_options(std::move(other.commit_options)),
          feedback_block(std::exchange(other.feedback_block, nullptr)),
          bound_output_slot(other.bound_output_slot),
          bound_staging_slot(other.bound_staging_slot),
          in_use(other.in_use),
          active_is_decode(other.active_is_decode),
          active_tracks_phase(other.active_tracks_phase),
          active_output_slot(other.active_output_slot),
          active_staging_slot(other.active_staging_slot),
          submission_id(other.submission_id),
          token_count(other.token_count),
          has_projected_turns(other.has_projected_turns),
          projected_turn_ids(std::move(other.projected_turn_ids)),
          active_pt_slots(std::move(other.active_pt_slots)),
          active_pt_slot_count(other.active_pt_slot_count),
          cow_copies(std::move(other.cow_copies)),
          row_pgs(std::move(other.row_pgs)),
          row_turn_ids(other.row_turn_ids),
          row_slot_indices(other.row_slot_indices),
          row_start_positions(other.row_start_positions),
          row_count(other.row_count),
          completion(std::move(other.completion)),
          in_flight_core(std::move(other.in_flight_core)) {}
    CommandSlot& operator=(CommandSlot&& other) noexcept = delete;
    CommandSlot(const CommandSlot&) = delete;
    CommandSlot& operator=(const CommandSlot&) = delete;
    ~CommandSlot() {
      if (feedback_block != nullptr) {
        Block_release(feedback_block);
        feedback_block = nullptr;
      }
    }
  };

  struct StaticBindings {
    MTL::GPUAddress embed_weight_gpu = 0;
    MTL::GPUAddress norm_weight_gpu = 0;
    MTL::GPUAddress external_input_gpu = 0;
    std::vector<MTL::GPUAddress> step_weight_gpu;
    std::vector<MTL::GPUAddress> step_norm_weight_gpu;
    bool has_embed_norm = false;
    bool has_primary_out = false;
    bool has_secondary_out = false;
    bool has_gathered_input = false;
    bool cache_single_table = false;
    bool has_attn_standalone_tmp = false;
    bool has_attn_split_kv = false;
    bool has_decoder_branch_scratch = false;
    bool has_decoder_gate_up_scratch = false;
    bool has_decoder_diag_capture = false;
    AttentionStaticBindings attn;
    DecoderStaticBindings decoder;
  };

  MetalBatchExecutorCore(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      std::shared_ptr<const PreparedMetalProgramAsset> asset,
      std::shared_ptr<SharedMetalMutableState> shared,
      OwnedMtl<MTL::Device> device, OwnedMtl<MTL4::CommandQueue> queue,
      OwnedMtl<MTL::ResidencySet> residency_set, std::uint32_t max_in_flight,
      bool allow_prefill_decode_overlap, StaticBindings bindings,
      std::vector<BufferLookupEntry> buffer_lookup,
      std::vector<HandoffInputSlot> handoff_slots,
      std::vector<OutputSlot> output_slots,
      std::vector<StagingSlot> staging_slots,
      std::vector<OutputSlot> decode_output_slots,
      std::vector<StagingSlot> decode_staging_slots,
      std::vector<CommandSlot> slots, std::atomic<double>* last_gpu_us,
      bool stop_at_segment_boundary
#ifdef METALLM_DIAGNOSTICS
      ,
      SegmentCaptureSink capture_sink
#endif
      ) noexcept
      : prepared_model_(std::move(prepared_model)),
        asset_(std::move(asset)),
        shared_(std::move(shared)),
        device_(std::move(device)),
        queue_(std::move(queue)),
        residency_set_(std::move(residency_set)),
        max_in_flight_(max_in_flight),
        allow_prefill_decode_overlap_(allow_prefill_decode_overlap),
        bindings_(std::move(bindings)),
        buffer_lookup_(std::move(buffer_lookup)),
        handoff_slots_(std::move(handoff_slots)),
        output_slots_(std::move(output_slots)),
        staging_slots_(std::move(staging_slots)),
        decode_output_slots_(std::move(decode_output_slots)),
        decode_staging_slots_(std::move(decode_staging_slots)),
        slots_(std::move(slots)),
        last_gpu_us_(last_gpu_us),
        stop_at_segment_boundary_(stop_at_segment_boundary)
#ifdef METALLM_DIAGNOSTICS
        ,
        capture_sink_(capture_sink)
#endif
  {
  }

  void release_metal_resources() noexcept {
    if (resources_released_) {
      return;
    }
    resources_released_ = true;
    if (queue_ && residency_set_) {
      queue_->removeResidencySet(residency_set_.get());
    }
    if (residency_set_) {
      residency_set_->endResidency();
    }
    slots_.clear();
    residency_set_.reset();
    queue_.reset();
    device_.reset();
    asset_.reset();
    shared_.reset();
    prepared_model_.reset();
  }

  void drain_on_handle_destroy() noexcept {
    const bool on_cb = ActiveCallbackScope::is_active(this);
    {
      std::unique_lock lock(slot_mutex_);
      shutting_down_ = true;
      if (!on_cb) {
        drain_cv_.wait(lock, [this]() noexcept {
          return in_flight_count_ == 0 && active_callbacks_ == 0;
        });
      }
    }
    if (!on_cb) {
      release_metal_resources();
    }
  }

  ~MetalBatchExecutorCore() {
    if (!resources_released_) {
      const bool on_cb = ActiveCallbackScope::is_active(this);
      {
        std::unique_lock lock(slot_mutex_);
        shutting_down_ = true;
        if (!on_cb) {
          drain_cv_.wait(lock, [this]() noexcept {
            return in_flight_count_ == 0 && active_callbacks_ == 0;
          });
        }
      }
      release_metal_resources();
    }
  }

  // Allocates one persistent heap-copied feedback block per slot ONCE after
  // the core object has its stable heap address. Re-attaching an already
  // heap-copied block to `commit_options` on commit performs an atomic retain
  // only (zero heap allocation in metallm).
  void wire_slot_feedback_handlers() {
    MetalBatchExecutorCore* self = this;
    for (std::uint32_t idx = 0; idx < slots_.size(); ++idx) {
      const std::uint32_t slot_idx = idx;
      slots_[idx].feedback_block =
          Block_copy(^(MTL4::CommitFeedback* feedback) {
            self->on_slot_feedback(slot_idx, feedback);
          });
    }
  }

  inference::BatchCapabilities capabilities() const {
    const bool block_table =
        bindings_.attn.enabled || bindings_.decoder.enabled;
    const std::uint32_t max_rows =
        bindings_.decoder.enabled
            ? bindings_.decoder.max_sequences
            : (bindings_.attn.enabled ? bindings_.attn.max_sequences : 0U);
    return inference::BatchCapabilities{
        .max_in_flight_submissions = max_in_flight_,
        .supports_mixed_prefill_decode_batch = false,
        .supports_retained_logits = false,
        .supports_block_table_state = block_table,
        .variant_compatibility_key = 0,
        .max_rows_per_batch = max_rows,
    };
  }

  Result<void> submit_batch(const inference::BatchSubmission& submission,
                            inference::BatchCompletion&& completion) const {
#ifdef METALLM_DIAGNOSTICS
    const diag::ScopedPhase phase_guard(submission.phase ==
                                                runtime::ExecutionPhase::kDecode
                                            ? diag::AllocPhase::kDecode
                                            : diag::AllocPhase::kPrefill);
#endif
    // Refuse unsupported or malformed batches with zero heap allocations,
    // leaving `completion` unconsumed and without mutating any slot.
    if (submission.target != runtime::ExecutionTarget::kMetal) {
      return internal::fail_static(
          kStage, ErrorCode::kUnsupported,
          "MetalBatchExecutor accepts Metal submissions only");
    }
    if (submission.prepared_model != prepared_model_.get()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission references a different PreparedModel");
    }
    if (submission.rows.empty()) {
      return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                   "BatchSubmission contains no rows");
    }
#ifdef METALLM_DIAGNOSTICS
    // Diagnostic-only invariant audit: verify shared read-only prefix blocks
    // are disjoint from private write blocks and every copy-on-write request
    // targets a distinct writable destination block. Compiled completely out
    // of Release and performance builds.
    for (const inference::BatchRow& row : submission.rows) {
      const auto& ps = row.private_state;
      for (const std::uint32_t wb : ps.write_blocks) {
        for (const std::uint32_t rb : ps.read_prefix_blocks) {
          if (wb == rb) {
            return internal::fail_static(
                kStage, ErrorCode::kInconsistent,
                "diagnostic audit: read_prefix_blocks overlaps write_blocks");
          }
        }
      }
      for (const inference::BatchStateCopy& cp : ps.pending_copies) {
        if (cp.valid_rows == 0) {
          continue;
        }
        if (cp.kind == inference::BatchStateCopy::Kind::kPartialKvBlock &&
            cp.src_block_or_slot == cp.dst_block_or_slot) {
          return internal::fail_static(kStage, ErrorCode::kInconsistent,
                                       "diagnostic audit: copy-on-write KV "
                                       "partial block aliases source");
        }
      }
    }
#endif

    const MetalDispatchProgram& program = asset_->program();
    const bool uses_external_x =
        detail::workload_uses_external_input(program.workload) &&
        !program.use_handoff_leases;
    const bool allow_project_phase =
        (program.workload == SegmentWorkloadKind::kQwen3TiedVocabulary);

    if (bindings_.decoder.enabled) {
      return submit_decoder_batch(submission, std::move(completion));
    }
    if (bindings_.attn.enabled) {
      return submit_attention_batch(submission, std::move(completion));
    }

    bool any_project = false;
    bool all_project = true;
    for (const inference::BatchRow& row : submission.rows) {
      if (row.phase == inference::BatchRowPhase::kProjectAndSample) {
        any_project = true;
      } else {
        all_project = false;
      }
    }

    std::uint32_t active_rows = 0;
    std::array<std::uint32_t, kMaxHandoffBatchRows> handoff_indices{};
    std::array<std::uint64_t, kMaxHandoffBatchRows> projected_turn_ids{};

    if (any_project) {
      if (!allow_project_phase || !program.use_handoff_leases) {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "Metal 4 segment does not cover output projection");
      }
      if (!all_project) {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "Metal 4 vocabulary projection does not mix phases in one "
            "submission");
      }
      if (submission.phase != runtime::ExecutionPhase::kProjectAndSample) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "projection rows require ExecutionPhase::kProjectAndSample");
      }
      if (submission.total_valid_tokens != 0 ||
          submission.total_padded_tokens != 0) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "projection submission must carry zero consumed tokens");
      }

      const std::uint64_t min_handoff_bytes =
          static_cast<std::uint64_t>(program.hidden_size) * 2ULL;
      for (const inference::BatchRow& row : submission.rows) {
        if (!row.input_tokens.empty() || row.valid_tokens != 0 ||
            row.padded_tokens != 0) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "projection row must carry empty input tokens and zero token "
              "counts");
        }
        if (row.uses_retained_logits) {
          // Reusable logits consume no projection row or handoff read.
          continue;
        }
        if (!row.handoff_lease.has_value()) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "projection row missing required final-row handoff lease");
        }
        const inference::BatchScratchLease& hl = *row.handoff_lease;
        if (hl.target != runtime::ExecutionTarget::kMetal ||
            hl.buffer_id >= buffer_lookup_.size()) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "projection row handoff lease references unknown Metal buffer");
        }
        const BufferLookupEntry& entry = buffer_lookup_[hl.buffer_id];
        if (entry.kind != BufferLookupEntry::Kind::kHandoffInput ||
            hl.arena_id != entry.arena_id || hl.offset != entry.offset ||
            hl.size_bytes != entry.size_bytes ||
            entry.size_bytes < min_handoff_bytes) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "projection row handoff lease does not match planned Metal "
              "handoff placement");
        }
        bool listed_in_submission = false;
        for (const inference::BatchScratchLease& sl :
             submission.scratch_leases) {
          if (sl.target == hl.target && sl.buffer_id == hl.buffer_id &&
              sl.arena_id == hl.arena_id && sl.offset == hl.offset &&
              sl.size_bytes == hl.size_bytes) {
            listed_in_submission = true;
            break;
          }
        }
        if (!listed_in_submission) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "projection row handoff lease is not retained in submission "
              "scratch_leases");
        }
        if (active_rows >= program.max_batch_tokens ||
            active_rows >= kMaxHandoffBatchRows) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "participating projection turns exceed prepared "
              "max_batch_tokens");
        }
        handoff_indices[active_rows] = entry.index;
        projected_turn_ids[active_rows] = row.turn_id;
        ++active_rows;
      }
    } else {
      if (program.use_handoff_leases) {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "Metal 4 handoff vocabulary projection requires "
            "BatchRowPhase::kProjectAndSample");
      }
      if (submission.total_valid_tokens == 0) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchSubmission contains no valid tokens");
      }
      if (submission.total_valid_tokens > program.max_batch_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "BatchSubmission token count exceeds prepared max_batch_tokens");
      }

      std::uint32_t counted_tokens = 0;
      for (const inference::BatchRow& row : submission.rows) {
        if (row.valid_tokens > program.max_batch_tokens - counted_tokens) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "sum of BatchRow valid_tokens exceeds prepared max_batch_tokens");
        }
        if (!uses_external_x) {
          if (row.input_tokens.size() != row.valid_tokens) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchRow input_tokens length does not match valid_tokens");
          }
          for (const std::uint32_t token_id : row.input_tokens) {
            if (token_id >= program.vocab_size) {
              return internal::fail_static(
                  kStage, ErrorCode::kInvalidArgument,
                  "input token ID exceeds model vocabulary size");
            }
          }
        } else if (program.use_row_indices) {
          if (row.input_tokens.size() != row.valid_tokens) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchRow row indices length does not match valid_tokens");
          }
          for (const std::uint32_t row_idx : row.input_tokens) {
            if (row_idx >= program.external_input_rows) {
              return internal::fail_static(
                  kStage, ErrorCode::kInvalidArgument,
                  "active row index exceeds staged external_input_rows");
            }
          }
        } else if (!row.input_tokens.empty() &&
                   row.input_tokens.size() != row.valid_tokens) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow input_tokens length does not match valid_tokens");
        }
        counted_tokens += row.valid_tokens;
      }
      if (counted_tokens != submission.total_valid_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchSubmission total_valid_tokens does not match row token sum");
      }
      if (uses_external_x && !program.use_row_indices &&
          counted_tokens > program.external_input_rows) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "BatchSubmission active rows exceed staged external_input_rows");
      }
      active_rows = counted_tokens;
    }

    // Linear row-range coverage of `[1, program.max_batch_tokens]` is proven
    // once during preparation (`validate_program_pipelines`).
    // Authoritatively resolve writable output and staging slots from the
    // scheduler's `submission.scratch_leases` in O(|leases|) with zero heap
    // allocations. Never write outside leased ranges.
    constexpr std::uint32_t kUnset = UINT32_MAX;
    std::uint32_t leased_res = kUnset;
    std::uint32_t leased_norm = kUnset;
    std::uint32_t leased_pri = kUnset;
    std::uint32_t leased_sec = kUnset;
    std::uint32_t leased_params = kUnset;
    std::uint32_t leased_tokens = kUnset;
    std::uint32_t leased_gather = kUnset;

    // Projection retains the producer's handoff lease alongside its own
    // writable scratch. The handoff binding was checked against the row above.
    for (const inference::BatchScratchLease& lease :
         submission.scratch_leases) {
      if (lease.target != runtime::ExecutionTarget::kMetal ||
          lease.buffer_id >= buffer_lookup_.size()) {
        continue;
      }
      const BufferLookupEntry& entry = buffer_lookup_[lease.buffer_id];
      if (entry.kind == BufferLookupEntry::Kind::kNone ||
          (lease.phase == runtime::ExecutionPhase::kHandoff &&
           lease.role == runtime::ScratchBufferRole::kOutputHandoff)) {
        continue;
      }
      if (lease.arena_id != entry.arena_id || lease.offset != entry.offset ||
          lease.size_bytes != entry.size_bytes) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchScratchLease range does not match prepared Metal placement");
      }
      switch (entry.kind) {
        case BufferLookupEntry::Kind::kResidual:
          if (leased_res != kUnset && leased_res != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal residual leases");
          }
          leased_res = entry.index;
          break;
        case BufferLookupEntry::Kind::kNormOut:
          if (leased_norm != kUnset && leased_norm != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal norm leases");
          }
          leased_norm = entry.index;
          break;
        case BufferLookupEntry::Kind::kPrimaryOut:
          if (leased_pri != kUnset && leased_pri != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal primary output "
                "leases");
          }
          leased_pri = entry.index;
          break;
        case BufferLookupEntry::Kind::kSecondaryOut:
          if (leased_sec != kUnset && leased_sec != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal secondary output "
                "leases");
          }
          leased_sec = entry.index;
          break;
        case BufferLookupEntry::Kind::kParams:
          if (leased_params != kUnset && leased_params != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal parameter leases");
          }
          leased_params = entry.index;
          break;
        case BufferLookupEntry::Kind::kTokenIds:
          if (leased_tokens != kUnset && leased_tokens != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal token-ID leases");
          }
          leased_tokens = entry.index;
          break;
        case BufferLookupEntry::Kind::kGatheredInput:
          if (leased_gather != kUnset && leased_gather != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal gather scratch "
                "leases");
          }
          leased_gather = entry.index;
          break;
        case BufferLookupEntry::Kind::kHandoffInput:
        case BufferLookupEntry::Kind::kAttnQkvScratch:
        case BufferLookupEntry::Kind::kAttnQScratch:
        case BufferLookupEntry::Kind::kAttnKTmp:
        case BufferLookupEntry::Kind::kAttnVTmp:
        case BufferLookupEntry::Kind::kAttnSplitMs:
        case BufferLookupEntry::Kind::kAttnSplitV:
        case BufferLookupEntry::Kind::kAttnMeta:
        case BufferLookupEntry::Kind::kResidualB:
        case BufferLookupEntry::Kind::kAttnBranchOut:
        case BufferLookupEntry::Kind::kFfnBranchOut:
        case BufferLookupEntry::Kind::kGateUpScratch:
        case BufferLookupEntry::Kind::kFfnActScratch:
        case BufferLookupEntry::Kind::kDiagLayerIn:
        case BufferLookupEntry::Kind::kDiagLayerInNorm:
        case BufferLookupEntry::Kind::kDiagLayerPostAttnRes:
        case BufferLookupEntry::Kind::kDiagLayerFfnNorm:
        case BufferLookupEntry::Kind::kDiagLayerOut:
        case BufferLookupEntry::Kind::kDiagNextInNorm:
        case BufferLookupEntry::Kind::kNone:
          break;
      }
    }

    std::uint32_t chosen_out = kUnset;
    auto bind_req_out = [&](bool required, std::uint32_t leased) -> bool {
      if (!required) {
        return true;
      }
      if (leased == kUnset) {
        return false;
      }
      if (chosen_out == kUnset) {
        chosen_out = leased;
      }
      return chosen_out == leased;
    };
    if (!bind_req_out(bindings_.has_embed_norm, leased_res) ||
        !bind_req_out(bindings_.has_embed_norm, leased_norm) ||
        !bind_req_out(bindings_.has_primary_out, leased_pri) ||
        !bind_req_out(bindings_.has_secondary_out, leased_sec) ||
        chosen_out == kUnset || chosen_out >= output_slots_.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal output leases");
    }
    if (leased_params == kUnset || leased_tokens == kUnset ||
        leased_params != leased_tokens ||
        (bindings_.has_gathered_input &&
         (leased_gather == kUnset || leased_gather != leased_params)) ||
        leased_params >= staging_slots_.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal staging leases");
    }

    const std::uint32_t chosen_staging = leased_params;

    // When every projection row can reuse retained logits (`active_rows == 0`),
    // skip GPU dispatch completely while preserving completion ownership and
    // never manufacturing a sampled token.
    if (any_project && active_rows == 0) {
      const auto core_guard = this->shared_from_this();
      {
        const std::scoped_lock lock(slot_mutex_, shared_->mutex);
        if (shutting_down_) {
          return internal::fail_static(kStage, ErrorCode::kCancelled,
                                       "MetalBatchExecutor is shutting down",
                                       Retryability::kTransient);
        }
        if (shared_->output_slot_in_use[chosen_out] != 0U ||
            shared_->staging_slot_in_use[chosen_staging] != 0U) {
          return internal::fail_static(
              kStage, ErrorCode::kBusy,
              "leased Metal output or staging range is already in flight",
              Retryability::kTransient);
        }
      }
      if constexpr (kRecordBenchmarkGpuTime) {
        if (last_gpu_us_ != nullptr) {
          last_gpu_us_->store(0.0, std::memory_order_release);
        }
      }
      const ActiveCallbackScope cb_scope(this);
#ifdef METALLM_DIAGNOSTICS
      if (capture_sink_.on_capture != nullptr) {
        SegmentCaptureView view{};
        view.submission_id = submission.submission_id;
        view.token_count = 0;
        view.hidden_size = program.hidden_size;
        view.resolved_mode = program.resolved_mode;
        view.primary_cols = program.primary_output_cols;
        view.primary_encoding = program.primary_output_encoding;
        view.dispatch_skipped = true;
        capture_sink_.on_capture(capture_sink_.ctx, view);
      }
#endif
      if (completion) {
        if (stop_at_segment_boundary_) {
          completion.complete(inference::BatchCompletionStatus{
              .ok = false,
              .error_code = ErrorCode::kUnsupported,
              .retryability = Retryability::kPermanent,
              .detail = "diagnostic segment boundary reached with retained "
                        "logits; sampling is not implemented",
              .fallback_eligible = false,
          });
        } else {
          inference::BatchCompletionStatus ok_status;
          ok_status.ok = true;
          completion.complete(ok_status);
        }
      }
      return {};
    }

    std::uint32_t chosen_slot = 0;
    {
      const std::scoped_lock lock(slot_mutex_, shared_->mutex);
      if (shutting_down_) {
        return internal::fail_static(kStage, ErrorCode::kCancelled,
                                     "MetalBatchExecutor is shutting down",
                                     Retryability::kTransient);
      }
      if (in_flight_count_ >= max_in_flight_) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "MetalBatchExecutor in-flight slot limit reached",
            Retryability::kTransient);
      }
      if (shared_->output_slot_in_use[chosen_out] != 0U ||
          shared_->staging_slot_in_use[chosen_staging] != 0U) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "leased Metal output or staging range is already in flight",
            Retryability::kTransient);
      }
      bool found_slot = false;
      const auto s_count = static_cast<std::uint32_t>(slots_.size());
      for (std::uint32_t probe = 0; probe < s_count; ++probe) {
        const std::uint32_t candidate = (next_slot_ + probe) % s_count;
        if (!slots_[candidate].in_use) {
          chosen_slot = candidate;
          found_slot = true;
          break;
        }
      }
      if (!found_slot) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "MetalBatchExecutor has no free command slot",
            Retryability::kTransient);
      }
      next_slot_ = (chosen_slot + 1U) % s_count;
      shared_->output_slot_in_use[chosen_out] = 1U;
      shared_->staging_slot_in_use[chosen_staging] = 1U;
      ++shared_->total_in_flight;
      slots_[chosen_slot].in_use = true;
      slots_[chosen_slot].active_is_decode = false;
      slots_[chosen_slot].active_tracks_phase = false;
      slots_[chosen_slot].active_output_slot = chosen_out;
      slots_[chosen_slot].active_staging_slot = chosen_staging;
      slots_[chosen_slot].submission_id = submission.submission_id;
      slots_[chosen_slot].token_count = active_rows;
      slots_[chosen_slot].has_projected_turns = any_project;
      if (any_project &&
          active_rows <= slots_[chosen_slot].projected_turn_ids.size()) {
        std::memcpy(
            slots_[chosen_slot].projected_turn_ids.data(),
            projected_turn_ids.data(),
            static_cast<std::size_t>(active_rows) * sizeof(std::uint64_t));
      }
      slots_[chosen_slot].completion = std::move(completion);
      slots_[chosen_slot].in_flight_core = this->shared_from_this();
      ++in_flight_count_;
#ifdef METALLM_DIAGNOSTICS
      const std::size_t trace_idx =
          bound_lease_trace_count_ % bound_lease_trace_.size();
      bound_lease_trace_[trace_idx] = detail::BoundLeaseTraceEntry{
          .submission_id = submission.submission_id,
          .command_slot = chosen_slot,
          .output_pair = chosen_out,
          .staging_pair = chosen_staging,
          .residual_buffer_id = output_slots_[chosen_out].residual_buffer_id,
          .norm_out_buffer_id = output_slots_[chosen_out].norm_out_buffer_id,
          .primary_buffer_id = output_slots_[chosen_out].primary_buffer_id,
          .secondary_buffer_id = output_slots_[chosen_out].secondary_buffer_id,
          .params_buffer_id = staging_slots_[chosen_staging].params_buffer_id,
          .token_ids_buffer_id =
              staging_slots_[chosen_staging].token_ids_buffer_id,
      };
      ++bound_lease_trace_count_;
#endif
    }

    CommandSlot& slot = slots_[chosen_slot];
    const OutputSlot& out_slot = output_slots_[chosen_out];
    const StagingSlot& stg_slot = staging_slots_[chosen_staging];

    // Copy token IDs or active row indices strictly into the LEASED shared
    // Metal staging slice (zero heap allocation, zero new device backing).
    if (!any_project && (!uses_external_x || program.use_row_indices)) {
      auto* id_dst = static_cast<std::uint32_t*>(stg_slot.token_ids_cpu_ptr);
      std::uint32_t dst_offset = 0;
      for (const inference::BatchRow& row : submission.rows) {
        if (!row.input_tokens.empty()) {
          std::memcpy(id_dst + dst_offset, row.input_tokens.data(),
                      row.input_tokens.size() * sizeof(std::uint32_t));
          dst_offset += row.valid_tokens;
        }
      }
    }

    auto resolve_step_addr = [&](StepBufferSlot s) noexcept -> MTL::GPUAddress {
      switch (s) {
        case StepBufferSlot::kResidualOut:
          return out_slot.residual_gpu_address;
        case StepBufferSlot::kNormOut:
          return out_slot.norm_out_gpu_address;
        case StepBufferSlot::kPrimaryOut:
          return out_slot.primary_gpu_address;
        case StepBufferSlot::kSecondaryOut:
          return out_slot.secondary_gpu_address;
        case StepBufferSlot::kExternalInput:
          return bindings_.external_input_gpu;
        case StepBufferSlot::kGatheredInput:
          return stg_slot.gathered_input_gpu_address;
        case StepBufferSlot::kAttnQkvScratch:
          return out_slot.qkv_scratch_gpu_address;
        case StepBufferSlot::kAttnQScratch:
          return out_slot.q_scratch_gpu_address;
        case StepBufferSlot::kAttnOutScratch:
          return out_slot.secondary_gpu_address;
        case StepBufferSlot::kResidualA:
        case StepBufferSlot::kResidualB:
        case StepBufferSlot::kAttnBranchOut:
        case StepBufferSlot::kFfnBranchOut:
        case StepBufferSlot::kGateUpScratch:
        case StepBufferSlot::kFfnActScratch:
        case StepBufferSlot::kNone:
          return 0;
      }
      return 0;
    };

    auto* params_base = static_cast<std::byte*>(stg_slot.params_cpu_ptr);
    std::uint32_t next_params_slice = 0;

    // Encode one reusable Metal 4 command buffer in a scoped autorelease pool
    // so autoreleased encoder wrappers are drained immediately before return.
    {
      METALLM_DIAG_OWNER(kFramework);
      const ScopedAutoreleasePool pool;

      slot.allocator->reset();
      slot.command_buffer->beginCommandBuffer(slot.allocator.get());
      MTL4::ComputeCommandEncoder* encoder =
          slot.command_buffer->computeCommandEncoder();
      encoder->setArgumentTable(slot.arg_table.get());

      if (bindings_.cache_single_table) {
        if (slot.bound_staging_slot != chosen_staging ||
            slot.bound_output_slot != chosen_out) {
          if (bindings_.has_embed_norm) {
            slot.arg_table->setAddress(stg_slot.params_gpu_address,
                                       kBindingParams);
            slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                       kBindingTokenIds);
            slot.arg_table->setAddress(bindings_.embed_weight_gpu,
                                       kBindingEmbedWeight);
            slot.arg_table->setAddress(bindings_.norm_weight_gpu,
                                       kBindingNormWeight);
            slot.arg_table->setAddress(out_slot.residual_gpu_address,
                                       kBindingResidualOut);
            slot.arg_table->setAddress(out_slot.norm_out_gpu_address,
                                       kBindingNormOut);
          } else {
            const DispatchStepSpec& step0 = program.dispatches[0];
            slot.arg_table->setAddress(resolve_step_addr(step0.input_slot),
                                       kLinearBindingInput);
            slot.arg_table->setAddress(bindings_.step_weight_gpu[0],
                                       kLinearBindingWeight);
            slot.arg_table->setAddress(resolve_step_addr(step0.output_slot),
                                       kLinearBindingOutput);
            slot.arg_table->setAddress(stg_slot.params_gpu_address,
                                       kLinearBindingParams);
            slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                       kLinearBindingRowIndices);
          }
          slot.bound_staging_slot = chosen_staging;
          slot.bound_output_slot = chosen_out;
        }
      }

      bool embed_params_written = false;
      std::uint32_t embed_params_slice = 0;

      for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
        const DispatchStepSpec& step = program.dispatches[i];
        if (step.barrier_before) {
          encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
        }

        switch (step.kind) {
          case DispatchStepKind::kEmbeddingGather:
          case DispatchStepKind::kRmsNorm:
          case DispatchStepKind::kFusedEmbeddingRmsNorm: {
            if (!embed_params_written) {
              embed_params_slice = next_params_slice++;
              const SegmentDispatchParams params{
                  .token_count = active_rows,
                  .epsilon = program.epsilon,
                  .hidden_stride = program.hidden_size,
                  .reserved = 0,
              };
              std::memcpy(
                  params_base + static_cast<std::size_t>(embed_params_slice) *
                                    kParamsSliceBytes,
                  &params, sizeof(params));
              embed_params_written = true;
            }
            if (!bindings_.cache_single_table) {
              const MTL::GPUAddress p_addr =
                  stg_slot.params_gpu_address +
                  static_cast<std::uint64_t>(embed_params_slice) *
                      kParamsSliceBytes;
              slot.arg_table->setAddress(p_addr, kBindingParams);
              slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                         kBindingTokenIds);
              slot.arg_table->setAddress(bindings_.embed_weight_gpu,
                                         kBindingEmbedWeight);
              slot.arg_table->setAddress(bindings_.norm_weight_gpu,
                                         kBindingNormWeight);
              slot.arg_table->setAddress(out_slot.residual_gpu_address,
                                         kBindingResidualOut);
              slot.arg_table->setAddress(out_slot.norm_out_gpu_address,
                                         kBindingNormOut);
            }
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(active_rows, 1, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kDenseLinear: {
            const RowRangeVariant& rr = *find_row_range(step, active_rows);
            MTL::GPUAddress input_addr = resolve_step_addr(step.input_slot);
            if (any_project) {
              if (active_rows == 1U) {
                input_addr = handoff_slots_[handoff_indices[0]].gpu_address;
              } else {
                const std::uint64_t row_bytes =
                    static_cast<std::uint64_t>(step.input_dim) * 2ULL;
                for (std::uint32_t r = 0; r < active_rows; ++r) {
                  const HandoffInputSlot& hs =
                      handoff_slots_[handoff_indices[r]];
                  encoder->copyFromBuffer(
                      hs.buffer, hs.offset, stg_slot.gathered_input_buffer,
                      stg_slot.gathered_input_offset +
                          static_cast<std::uint64_t>(r) * row_bytes,
                      row_bytes);
                }
                encoder->barrierAfterEncoderStages(
                    MTL::StageBlit, MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                input_addr = stg_slot.gathered_input_gpu_address;
              }
            } else if (step.supports_row_indices && rr.uses_tensor_ops) {
              const std::uint32_t g_slice = next_params_slice++;
              const LinearDispatchParams g_params{
                  .rows = active_rows,
                  .input_stride = step.input_dim,
                  .output_stride = step.input_dim,
                  .flags = 0,
              };
              std::memcpy(params_base + static_cast<std::size_t>(g_slice) *
                                            kParamsSliceBytes,
                          &g_params, sizeof(g_params));
              const MTL::GPUAddress gp_addr =
                  stg_slot.params_gpu_address +
                  static_cast<std::uint64_t>(g_slice) * kParamsSliceBytes;
              slot.arg_table->setAddress(input_addr, kLinearBindingInput);
              slot.arg_table->setAddress(stg_slot.gathered_input_gpu_address,
                                         kLinearBindingOutput);
              slot.arg_table->setAddress(gp_addr, kLinearBindingParams);
              slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                         kLinearBindingRowIndices);
              encoder->setComputePipelineState(
                  asset_->pipeline(step.gather_pipeline_id));
              const std::uint32_t gather_tg =
                  program.pipelines[step.gather_pipeline_id].threads_per_group;
              encoder->dispatchThreadgroups(MTL::Size::Make(active_rows, 1, 1),
                                            MTL::Size::Make(gather_tg, 1, 1));
              encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                                 MTL::StageDispatch,
                                                 MTL4::VisibilityOptionDevice);
              input_addr = stg_slot.gathered_input_gpu_address;
            }

            const std::uint32_t p_slice = next_params_slice++;
            const LinearDispatchParams l_params{
                .rows = active_rows,
                .input_stride = step.input_dim,
                .output_stride = step.output_dim,
                .flags = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &l_params, sizeof(l_params));

            if (!bindings_.cache_single_table) {
              const MTL::GPUAddress lp_addr =
                  stg_slot.params_gpu_address +
                  static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
              slot.arg_table->setAddress(input_addr, kLinearBindingInput);
              slot.arg_table->setAddress(bindings_.step_weight_gpu[i],
                                         kLinearBindingWeight);
              slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                         kLinearBindingOutput);
              slot.arg_table->setAddress(lp_addr, kLinearBindingParams);
              if (rr.uses_row_indices) {
                slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                           kLinearBindingRowIndices);
              }
            }
            const std::uint32_t gx =
                (step.output_dim + rr.tile_n - 1U) / rr.tile_n;
            const std::uint32_t gy = (active_rows + rr.tile_m - 1U) / rr.tile_m;
            encoder->setComputePipelineState(asset_->pipeline(rr.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(gx, gy, 1),
                MTL::Size::Make(rr.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kSwiGluActivation: {
            const std::uint32_t p_slice = next_params_slice++;
            const LinearDispatchParams a_params{
                .rows = active_rows,
                .input_stride = step.input_dim,
                .output_stride = step.output_dim,
                .flags = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &a_params, sizeof(a_params));
            const MTL::GPUAddress ap_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(resolve_step_addr(step.input_slot),
                                       kLinearBindingInput);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kLinearBindingOutput);
            slot.arg_table->setAddress(ap_addr, kLinearBindingParams);
            const std::uint32_t gx =
                (step.output_dim + step.threads_per_group - 1U) /
                step.threads_per_group;
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(gx, active_rows, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kAttentionPrep:
          case DispatchStepKind::kAttentionCore:
          case DispatchStepKind::kResidualAdd:
          case DispatchStepKind::kFusedResidualRmsNorm:
            break;
        }
      }

      encoder->endEncoding();
      slot.command_buffer->endCommandBuffer();

      slot.commit_options->addFeedbackHandler(slot.feedback_block);
      const MTL4::CommandBuffer* cbs[1] = {slot.command_buffer.get()};
      queue_->commit(cbs, 1, slot.commit_options.get());
    }

    return {};
  }

#ifdef METALLM_DIAGNOSTICS
  std::vector<std::uint64_t> allocator_sizes() const {
    const std::scoped_lock lock(slot_mutex_);
    std::vector<std::uint64_t> out;
    out.reserve(slots_.size());
    for (const CommandSlot& s : slots_) {
      std::uint64_t total =
          s.allocator ? static_cast<std::uint64_t>(s.allocator->allocatedSize())
                      : 0ULL;
      for (const auto& ea : s.extra_allocators) {
        if (ea) {
          total += static_cast<std::uint64_t>(ea->allocatedSize());
        }
      }
      out.push_back(total);
    }
    return out;
  }

  std::vector<detail::BoundLeaseTraceEntry> bound_leases() const {
    const std::scoped_lock lock(slot_mutex_);
    const std::size_t cap = bound_lease_trace_.size();
    const std::size_t count = std::min(bound_lease_trace_count_, cap);
    const std::size_t start =
        bound_lease_trace_count_ > cap ? (bound_lease_trace_count_ - cap) : 0U;
    std::vector<detail::BoundLeaseTraceEntry> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      out.push_back(bound_lease_trace_[(start + i) % cap]);
    }
    return out;
  }
#endif

 private:
  struct PendingCowRecord {
    std::uint32_t src_page = 0;
    std::uint32_t dst_page = 0;
    std::uint32_t valid_tokens = 0;
  };

  Result<void> submit_attention_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const {
    const MetalDispatchProgram& program = asset_->program();
    const AttentionProgramMeta& am = program.attention;
    const AttentionStaticBindings& ab = bindings_.attn;
    const bool uses_external_x =
        detail::workload_uses_external_input(program.workload);

    if (submission.rows.size() > am.max_sequences ||
        submission.rows.size() > kMaxAttentionBatchRows) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "attention submission row count exceeds prepared max_sequences");
    }

    bool any_prefill = false;
    bool any_decode = false;
    for (const inference::BatchRow& row : submission.rows) {
      if (row.phase == inference::BatchRowPhase::kPrefillChunk) {
        any_prefill = true;
      } else if (row.phase == inference::BatchRowPhase::kDecodeStep) {
        any_decode = true;
      } else {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "Metal 4 attention segment does not cover output projection or "
            "token sampling");
      }
    }
    if (any_prefill && any_decode) {
      return internal::fail_static(
          kStage, ErrorCode::kUnsupported,
          "Metal 4 attention segment does not mix prefill and decode rows in "
          "one submission");
    }
    const bool is_decode = any_decode;
    if (is_decode && submission.phase != runtime::ExecutionPhase::kDecode) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "decode attention rows require ExecutionPhase::kDecode");
    }
    if (!is_decode && submission.phase != runtime::ExecutionPhase::kPrefill) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "prefill attention rows require ExecutionPhase::kPrefill");
    }

    const std::uint32_t max_phase_tokens =
        is_decode ? am.max_decode_tokens : program.max_batch_tokens;
    if (submission.total_valid_tokens == 0 ||
        submission.total_valid_tokens > max_phase_tokens) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "attention submission total_valid_tokens is zero or exceeds "
          "prepared phase token capacity");
    }

    const auto num_rows = static_cast<std::uint32_t>(submission.rows.size());
    std::array<const inference::BatchPhysicalGroupBinding*,
               kMaxAttentionBatchRows>
        row_pgs{};
    std::array<std::uint32_t, kMaxAttentionBatchRows> row_pt_slots{};
    std::array<PendingCowRecord, kMaxCowCopiesPerSubmission> cow_copies{};
    std::uint32_t cow_count = 0;

    std::uint32_t counted_tokens = 0;
    std::uint32_t max_row_tokens = 0;
    std::uint32_t max_visible_len = 0;
    const std::uint32_t page_tokens = am.page_tokens;

    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const inference::BatchRow& row = submission.rows[r];
      if (row.slot_index >= ab.max_sequences) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "attention BatchRow slot_index exceeds prepared max_sequences");
      }
#ifdef METALLM_DIAGNOSTICS
      for (std::uint32_t prev = 0; prev < r; ++prev) {
        if (row_pt_slots[prev] == row.slot_index) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "concurrent attention BatchRows must use distinct slot_index "
              "values");
        }
      }
#endif
      row_pt_slots[r] = row.slot_index;

      if (is_decode && row.valid_tokens > 1U) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "decode BatchRow valid_tokens must be 0 or 1");
      }
      if (row.valid_tokens > max_phase_tokens - counted_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "sum of BatchRow valid_tokens exceeds prepared phase token "
            "capacity");
      }
      if (!uses_external_x) {
        if (row.input_tokens.size() != row.valid_tokens) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow input_tokens length does not match valid_tokens");
        }
      } else if (program.use_row_indices) {
        if (row.input_tokens.size() != row.valid_tokens) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow row indices length does not match valid_tokens");
        }
      } else if (!row.input_tokens.empty() &&
                 row.input_tokens.size() != row.valid_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchRow input_tokens length does not match valid_tokens");
      }

      const inference::BatchPhysicalGroupBinding* matched_pg = nullptr;
      for (const inference::BatchPhysicalGroupBinding& pg :
           row.private_state.physical_groups) {
        if (pg.physical_group_id == ab.physical_group_id) {
          matched_pg = &pg;
          break;
        }
      }
      if (matched_pg == nullptr) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "attention BatchRow missing physical_groups binding for active "
            "layer KV group");
      }
      if (matched_pg->logical_page_tokens != page_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "attention BatchRow logical_page_tokens does not match prepared "
            "cache geometry");
      }
      if (matched_pg->page_table.size() > ab.max_pages_per_seq) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "BatchRow page_table length exceeds prepared max_pages_per_seq");
      }

      if (row.valid_tokens > 0U) {
        if (row.start_position >
            static_cast<std::uint64_t>(UINT32_MAX) - row.valid_tokens) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "BatchRow position overflows 32-bit attention position range");
        }
        const std::uint64_t kv_end = row.start_position + row.valid_tokens;
        std::uint64_t vis_start = matched_pg->earliest_retained_token;
        if (am.sliding_window > 0U &&
            row.start_position + 1ULL >
                static_cast<std::uint64_t>(am.sliding_window)) {
          vis_start = std::max(vis_start,
                               row.start_position + 1ULL - am.sliding_window);
        }
        if (vis_start > row.start_position) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow earliest_retained_token exceeds start_position");
        }
        const std::uint64_t first_lp = vis_start / page_tokens;
        const std::uint64_t last_lp = (kv_end - 1ULL) / page_tokens;
        if (first_lp < matched_pg->page_table_base_logical_page) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow visible history precedes page_table_base_logical_page");
        }
        const std::uint64_t last_pt_idx =
            last_lp - matched_pg->page_table_base_logical_page;
        if (last_pt_idx >= matched_pg->page_table.size()) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow page_table does not cover all visible/written pages");
        }
        const std::uint32_t row_vis_len =
            static_cast<std::uint32_t>(kv_end - vis_start);
        max_visible_len = std::max(max_visible_len, row_vis_len);
      }

      if (am.is_kv_producer) {
        for (const inference::BatchStateCopy& cp :
             row.private_state.pending_copies) {
          if (cp.kind != inference::BatchStateCopy::Kind::kPartialKvBlock ||
              cp.physical_group_id != ab.physical_group_id) {
            continue;
          }
          const std::uint32_t cp_tokens =
              cp.valid_tokens > 0U ? cp.valid_tokens : cp.valid_rows;
          if (cp_tokens == 0U) {
            continue;
          }
          if (cp_tokens > page_tokens ||
              cp.src_block_or_slot >= ab.k_page_count ||
              cp.dst_block_or_slot >= ab.k_page_count ||
              cp.src_block_or_slot >= ab.v_page_count ||
              cp.dst_block_or_slot >= ab.v_page_count ||
              cp.src_block_or_slot == cp.dst_block_or_slot) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "attention pending CoW partial-tail copy has invalid page IDs "
                "or token count");
          }
          if (cow_count >= kMaxCowCopiesPerSubmission) {
            return internal::fail_static(
                kStage, ErrorCode::kLimitExceeded,
                "attention submission exceeds max CoW copies per submission");
          }
          cow_copies[cow_count++] = PendingCowRecord{
              .src_page = cp.src_block_or_slot,
              .dst_page = cp.dst_block_or_slot,
              .valid_tokens = cp_tokens,
          };
        }
      }

      row_pgs[r] = matched_pg;
      counted_tokens += row.valid_tokens;
      max_row_tokens = std::max(max_row_tokens, row.valid_tokens);
    }

    if (counted_tokens != submission.total_valid_tokens) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission total_valid_tokens does not match row token sum");
    }
    if (uses_external_x && !program.use_row_indices &&
        counted_tokens > program.external_input_rows) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "BatchSubmission active rows exceed staged external_input_rows");
    }

    const std::uint32_t active_rows = counted_tokens;

    // Linear row-range coverage of `[1, program.max_batch_tokens]` is proven
    // once during preparation (`validate_program_pipelines`).
    // Authoritatively resolve leased output and staging slots from
    // `submission.scratch_leases`.
    constexpr std::uint32_t kUnset = UINT32_MAX;
    std::uint32_t leased_res = kUnset;
    std::uint32_t leased_norm = kUnset;
    std::uint32_t leased_pri = kUnset;
    std::uint32_t leased_sec = kUnset;
    std::uint32_t leased_qkv = kUnset;
    std::uint32_t leased_q = kUnset;
    std::uint32_t leased_kt = kUnset;
    std::uint32_t leased_vt = kUnset;
    std::uint32_t leased_sms = kUnset;
    std::uint32_t leased_sv = kUnset;
    std::uint32_t leased_params = kUnset;
    std::uint32_t leased_tokens = kUnset;
    std::uint32_t leased_gather = kUnset;
    std::uint32_t leased_ameta = kUnset;

    for (const inference::BatchScratchLease& lease :
         submission.scratch_leases) {
      if (lease.target != runtime::ExecutionTarget::kMetal ||
          lease.buffer_id >= buffer_lookup_.size()) {
        continue;
      }
      const BufferLookupEntry& entry = buffer_lookup_[lease.buffer_id];
      if (entry.kind == BufferLookupEntry::Kind::kNone ||
          (lease.phase == runtime::ExecutionPhase::kHandoff &&
           lease.role == runtime::ScratchBufferRole::kOutputHandoff)) {
        continue;
      }
      if (entry.is_decode != is_decode || lease.phase != submission.phase) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchScratchLease phase does not match Metal attention "
            "submission phase");
      }
      if (lease.arena_id != entry.arena_id || lease.offset != entry.offset ||
          lease.size_bytes != entry.size_bytes) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchScratchLease range does not match prepared Metal placement");
      }
      auto set_or_conflict = [&](std::uint32_t& dst) -> bool {
        if (dst != kUnset && dst != entry.index) {
          return false;
        }
        dst = entry.index;
        return true;
      };
      bool ok = true;
      switch (entry.kind) {
        case BufferLookupEntry::Kind::kResidual:
          ok = set_or_conflict(leased_res);
          break;
        case BufferLookupEntry::Kind::kNormOut:
          ok = set_or_conflict(leased_norm);
          break;
        case BufferLookupEntry::Kind::kPrimaryOut:
          ok = set_or_conflict(leased_pri);
          break;
        case BufferLookupEntry::Kind::kSecondaryOut:
          ok = set_or_conflict(leased_sec);
          break;
        case BufferLookupEntry::Kind::kAttnQkvScratch:
          ok = set_or_conflict(leased_qkv);
          break;
        case BufferLookupEntry::Kind::kAttnQScratch:
          ok = set_or_conflict(leased_q);
          break;
        case BufferLookupEntry::Kind::kAttnKTmp:
          ok = set_or_conflict(leased_kt);
          break;
        case BufferLookupEntry::Kind::kAttnVTmp:
          ok = set_or_conflict(leased_vt);
          break;
        case BufferLookupEntry::Kind::kAttnSplitMs:
          ok = set_or_conflict(leased_sms);
          break;
        case BufferLookupEntry::Kind::kAttnSplitV:
          ok = set_or_conflict(leased_sv);
          break;
        case BufferLookupEntry::Kind::kParams:
          ok = set_or_conflict(leased_params);
          break;
        case BufferLookupEntry::Kind::kTokenIds:
          ok = set_or_conflict(leased_tokens);
          break;
        case BufferLookupEntry::Kind::kGatheredInput:
          ok = set_or_conflict(leased_gather);
          break;
        case BufferLookupEntry::Kind::kAttnMeta:
          ok = set_or_conflict(leased_ameta);
          break;
        case BufferLookupEntry::Kind::kHandoffInput:
        case BufferLookupEntry::Kind::kResidualB:
        case BufferLookupEntry::Kind::kAttnBranchOut:
        case BufferLookupEntry::Kind::kFfnBranchOut:
        case BufferLookupEntry::Kind::kGateUpScratch:
        case BufferLookupEntry::Kind::kFfnActScratch:
        case BufferLookupEntry::Kind::kDiagLayerIn:
        case BufferLookupEntry::Kind::kDiagLayerInNorm:
        case BufferLookupEntry::Kind::kDiagLayerPostAttnRes:
        case BufferLookupEntry::Kind::kDiagLayerFfnNorm:
        case BufferLookupEntry::Kind::kDiagLayerOut:
        case BufferLookupEntry::Kind::kDiagNextInNorm:
        case BufferLookupEntry::Kind::kNone:
          break;
      }
      if (!ok) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchSubmission contains conflicting Metal attention leases");
      }
    }

    std::uint32_t chosen_out = kUnset;
    auto bind_req_out = [&](bool required, std::uint32_t leased) -> bool {
      if (!required) {
        return true;
      }
      if (leased == kUnset) {
        return false;
      }
      if (chosen_out == kUnset) {
        chosen_out = leased;
      }
      return chosen_out == leased;
    };
    auto& phase_out_slots = is_decode ? decode_output_slots_ : output_slots_;
    auto& phase_stg_slots = is_decode ? decode_staging_slots_ : staging_slots_;
    if (!bind_req_out(bindings_.has_embed_norm, leased_res) ||
        !bind_req_out(bindings_.has_embed_norm, leased_norm) ||
        !bind_req_out(true, leased_pri) || !bind_req_out(true, leased_sec) ||
        !bind_req_out(true, leased_qkv) || !bind_req_out(true, leased_q) ||
        !bind_req_out(bindings_.has_attn_standalone_tmp, leased_kt) ||
        !bind_req_out(bindings_.has_attn_standalone_tmp, leased_vt) ||
        !bind_req_out(is_decode && bindings_.has_attn_split_kv, leased_sms) ||
        !bind_req_out(is_decode && bindings_.has_attn_split_kv, leased_sv) ||
        chosen_out == kUnset || chosen_out >= phase_out_slots.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal attention workspace leases");
    }
    if (leased_params == kUnset || leased_tokens == kUnset ||
        leased_ameta == kUnset || leased_params != leased_tokens ||
        leased_params != leased_ameta ||
        (bindings_.has_gathered_input &&
         (leased_gather == kUnset || leased_gather != leased_params)) ||
        leased_params >= phase_stg_slots.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal attention staging leases");
    }
    const std::uint32_t chosen_staging = leased_params;

    // Acquire command slot, phase output/staging slots, and per-row page-table
    // slots atomically under `(slot_mutex_, shared_->mutex)` (pure O(R)
    // ownership checks; zero page-table scans under the mutex).
    auto& phase_out_in_use = is_decode ? shared_->decode_output_slot_in_use
                                       : shared_->output_slot_in_use;
    auto& phase_stg_in_use = is_decode ? shared_->decode_staging_slot_in_use
                                       : shared_->staging_slot_in_use;
    std::uint32_t chosen_slot = 0;
    {
      const std::scoped_lock lock(slot_mutex_, shared_->mutex);
      if (shutting_down_) {
        return internal::fail_static(kStage, ErrorCode::kCancelled,
                                     "MetalBatchExecutor is shutting down",
                                     Retryability::kTransient);
      }
      if (in_flight_count_ >= max_in_flight_) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "MetalBatchExecutor in-flight slot limit reached",
            Retryability::kTransient);
      }
      if (!allow_prefill_decode_overlap_ &&
          ((is_decode && shared_->exec_prefill_in_flight > 0U) ||
           (!is_decode && shared_->exec_decode_in_flight > 0U))) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "prefill and decode overlap is not enabled by the execution plan",
            Retryability::kTransient);
      }
      if (phase_out_in_use[chosen_out] != 0U ||
          phase_stg_in_use[chosen_staging] != 0U) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "leased Metal output or staging range is already in flight",
            Retryability::kTransient);
      }
      for (std::uint32_t r = 0; r < num_rows; ++r) {
        if (shared_->page_table_cache[row_pt_slots[r]].in_use) {
          return internal::fail_static(
              kStage, ErrorCode::kBusy,
              "attention row page-table slot is already in flight",
              Retryability::kTransient);
        }
      }
      bool found_slot = false;
      const auto s_count = static_cast<std::uint32_t>(slots_.size());
      for (std::uint32_t probe = 0; probe < s_count; ++probe) {
        const std::uint32_t candidate = (next_slot_ + probe) % s_count;
        if (!slots_[candidate].in_use) {
          chosen_slot = candidate;
          found_slot = true;
          break;
        }
      }
      if (!found_slot) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "MetalBatchExecutor has no free command slot",
            Retryability::kTransient);
      }
      next_slot_ = (chosen_slot + 1U) % s_count;
      phase_out_in_use[chosen_out] = 1U;
      phase_stg_in_use[chosen_staging] = 1U;
      ++shared_->total_in_flight;
      if (is_decode) {
        ++shared_->exec_decode_in_flight;
      } else {
        ++shared_->exec_prefill_in_flight;
      }
      CommandSlot& sl = slots_[chosen_slot];
      sl.in_use = true;
      sl.active_is_decode = is_decode;
      sl.active_tracks_phase = true;
      sl.active_output_slot = chosen_out;
      sl.active_staging_slot = chosen_staging;
      sl.submission_id = submission.submission_id;
      sl.token_count = active_rows;
      sl.has_projected_turns = false;
      sl.active_pt_slot_count = num_rows;
      sl.row_count = num_rows;
      for (std::uint32_t r = 0; r < num_rows; ++r) {
        shared_->page_table_cache[row_pt_slots[r]].in_use = true;
        sl.active_pt_slots[r] = row_pt_slots[r];
        sl.row_turn_ids[r] = submission.rows[r].turn_id;
        sl.row_slot_indices[r] = submission.rows[r].slot_index;
        sl.row_start_positions[r] = submission.rows[r].start_position;
      }
      sl.in_flight_core = this->shared_from_this();

      ++in_flight_count_;
    }

    CommandSlot& slot = slots_[chosen_slot];
    const OutputSlot& out_slot = phase_out_slots[chosen_out];
    const StagingSlot& stg_slot = phase_stg_slots[chosen_staging];

    // Only the scoped runner supplies raw indices. Scheduler bindings have
    // already been validated by their owners. Refusal leaves completion with
    // the caller, before any GPU work or KV writes.
#ifdef METALLM_DIAGNOSTICS
    constexpr bool check_indices = true;
#else
    const bool check_indices = !stop_at_segment_boundary_;
#endif
    const auto refuse_indices = [&](const auto& message) -> Result<void> {
      std::shared_ptr<const MetalBatchExecutorCore> released_core;
      {
        const std::scoped_lock lock(slot_mutex_, shared_->mutex);
        for (std::uint32_t i = 0; i < num_rows; ++i) {
          shared_->page_table_cache[row_pt_slots[i]].in_use = false;
          shared_->page_table_cache[row_pt_slots[i]].valid = false;
        }
        phase_out_in_use[chosen_out] = 0U;
        phase_stg_in_use[chosen_staging] = 0U;
        if (shared_->total_in_flight > 0U) {
          --shared_->total_in_flight;
        }
        if (is_decode) {
          if (shared_->exec_decode_in_flight > 0U) {
            --shared_->exec_decode_in_flight;
          }
        } else if (shared_->exec_prefill_in_flight > 0U) {
          --shared_->exec_prefill_in_flight;
        }
        released_core = std::move(slot.in_flight_core);
        slot.active_pt_slot_count = 0;
        slot.active_tracks_phase = false;
        slot.in_use = false;
        --in_flight_count_;
        drain_cv_.notify_all();
      }
      return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                   message);
    };
    const std::uint64_t active_tok_meta_bytes =
        is_decode ? ab.decode_tok_meta_bytes : ab.tok_meta_bytes;
    auto* row_meta_dst =
        static_cast<AttentionRowMeta*>(stg_slot.attn_meta_cpu_ptr);
    auto* tok_meta_dst = reinterpret_cast<AttentionTokenMeta*>(
        static_cast<std::byte*>(stg_slot.attn_meta_cpu_ptr) +
        ab.row_meta_bytes);
    auto* cow_meta_base = static_cast<std::byte*>(stg_slot.attn_meta_cpu_ptr) +
                          ab.row_meta_bytes + active_tok_meta_bytes;
    const MTL::GPUAddress row_meta_gpu = stg_slot.attn_meta_gpu_address;
    const MTL::GPUAddress tok_meta_gpu =
        stg_slot.attn_meta_gpu_address + ab.row_meta_bytes;
    const MTL::GPUAddress cow_meta_gpu = stg_slot.attn_meta_gpu_address +
                                         ab.row_meta_bytes +
                                         active_tok_meta_bytes;

    std::uint32_t tok_cursor = 0;
    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const inference::BatchRow& row = submission.rows[r];
      const auto& pg = *row_pgs[r];
      const std::uint32_t pt_slot = row_pt_slots[r];
      const std::uint32_t pt_off = pt_slot * ab.max_pages_per_seq;
      std::uint32_t* pt_dst = ab.page_table_cpu + pt_off;
      PageTableSlotCache& ptc = shared_->page_table_cache[pt_slot];
      const auto new_cnt = static_cast<std::uint32_t>(pg.page_table.size());

      const bool exact_hit =
          ptc.valid && row.private_state.backing_id != 0ULL &&
          pg.page_table_version != 0ULL &&
          ptc.backing_id == row.private_state.backing_id &&
          ptc.page_table_version == pg.page_table_version &&
          ptc.base_logical_page == pg.page_table_base_logical_page &&
          ptc.page_count == new_cnt;
      if (!exact_hit) {
        if (check_indices &&
            std::ranges::any_of(pg.page_table, [&](std::uint32_t page) {
              return page >= ab.k_page_count || page >= ab.v_page_count;
            })) {
          return refuse_indices("attention physical page ID out of bounds");
        }
        const bool same_base =
            ptc.valid && row.private_state.backing_id != 0ULL &&
            ptc.backing_id == row.private_state.backing_id &&
            ptc.base_logical_page == pg.page_table_base_logical_page;
        if (same_base) {
          const std::uint32_t common = std::min(ptc.page_count, new_cnt);
          for (std::uint32_t i = 0; i < common; ++i) {
            if (pt_dst[i] != pg.page_table[i]) {
              pt_dst[i] = pg.page_table[i];
            }
          }
          if (new_cnt > common) {
            std::memcpy(pt_dst + common, pg.page_table.data() + common,
                        static_cast<std::size_t>(new_cnt - common) *
                            sizeof(std::uint32_t));
          }
        } else if (new_cnt > 0U) {
          std::memcpy(
              pt_dst, pg.page_table.data(),
              static_cast<std::size_t>(new_cnt) * sizeof(std::uint32_t));
        }
        ptc.backing_id = row.private_state.backing_id;
        ptc.page_table_version = pg.page_table_version;
        ptc.base_logical_page = pg.page_table_base_logical_page;
        ptc.page_count = new_cnt;
        ptc.valid = true;
      }

      row_meta_dst[r] = AttentionRowMeta{
          .token_offset = tok_cursor,
          .valid_tokens = row.valid_tokens,
          .start_position = static_cast<std::uint32_t>(row.start_position),
          .kv_length =
              static_cast<std::uint32_t>(row.start_position + row.valid_tokens),
          .visible_start =
              static_cast<std::uint32_t>(pg.earliest_retained_token),
          .page_table_offset = pt_off,
          .page_table_base_page =
              static_cast<std::uint32_t>(pg.page_table_base_logical_page),
          .page_table_length = new_cnt,
      };
      for (std::uint32_t i = 0; i < row.valid_tokens; ++i) {
        tok_meta_dst[tok_cursor + i] = AttentionTokenMeta{
            .row_index = r,
            .abs_position = static_cast<std::uint32_t>(row.start_position + i),
        };
      }
      tok_cursor += row.valid_tokens;
    }

    // Copy token IDs or row indices when applicable.
    if (!uses_external_x || program.use_row_indices) {
      auto* id_dst = static_cast<std::uint32_t*>(stg_slot.token_ids_cpu_ptr);
      std::uint32_t dst_off = 0;
      for (const inference::BatchRow& row : submission.rows) {
        if (!row.input_tokens.empty()) {
          if (check_indices) {
            const auto limit = uses_external_x ? program.external_input_rows
                                               : program.vocab_size;
            for (const auto id : row.input_tokens) {
              if (id >= limit) {
                return refuse_indices(
                    "attention token or input row out of bounds");
              }
              id_dst[dst_off++] = id;
            }
            continue;
          }
          std::memcpy(id_dst + dst_off, row.input_tokens.data(),
                      row.input_tokens.size() * sizeof(std::uint32_t));
          dst_off += row.valid_tokens;
        }
      }
    }

    slot.completion = std::move(completion);
    auto resolve_step_addr = [&](StepBufferSlot s) noexcept -> MTL::GPUAddress {
      switch (s) {
        case StepBufferSlot::kResidualOut:
          return out_slot.residual_gpu_address;
        case StepBufferSlot::kNormOut:
          return out_slot.norm_out_gpu_address;
        case StepBufferSlot::kPrimaryOut:
          return out_slot.primary_gpu_address;
        case StepBufferSlot::kSecondaryOut:
        case StepBufferSlot::kAttnOutScratch:
          return out_slot.secondary_gpu_address;
        case StepBufferSlot::kExternalInput:
          return bindings_.external_input_gpu;
        case StepBufferSlot::kGatheredInput:
          return stg_slot.gathered_input_gpu_address;
        case StepBufferSlot::kAttnQkvScratch:
          return out_slot.qkv_scratch_gpu_address;
        case StepBufferSlot::kAttnQScratch:
          return out_slot.q_scratch_gpu_address;
        case StepBufferSlot::kResidualA:
        case StepBufferSlot::kResidualB:
        case StepBufferSlot::kAttnBranchOut:
        case StepBufferSlot::kFfnBranchOut:
        case StepBufferSlot::kGateUpScratch:
        case StepBufferSlot::kFfnActScratch:
        case StepBufferSlot::kNone:
          return 0;
      }
      return 0;
    };

    auto* params_base = static_cast<std::byte*>(stg_slot.params_cpu_ptr);
    std::uint32_t next_params_slice = 0;

    {
      METALLM_DIAG_OWNER(kFramework);
      const ScopedAutoreleasePool pool;

      slot.allocator->reset();
      slot.command_buffer->beginCommandBuffer(slot.allocator.get());
      MTL4::ComputeCommandEncoder* encoder =
          slot.command_buffer->computeCommandEncoder();
      encoder->setArgumentTable(slot.arg_table.get());

      // 0. Encode pending CoW partial-tail copies BEFORE any KV write or read.
      if (cow_count > 0U) {
        MTL::ComputePipelineState* cow_pso =
            asset_->pipeline(am.cow_copy_pipeline_id);
        const std::uint32_t gpu_enc =
            (am.kv_encoding == Encoding::kF16) ? kAttnKvEncF16 : 2U;
        const bool same_pool = (ab.k_buffer_index == ab.v_buffer_index);
        for (std::uint32_t c = 0; c < cow_count; ++c) {
          const PendingCowRecord& rec = cow_copies[c];
          std::byte* slot_meta =
              cow_meta_base + static_cast<std::size_t>(c) * 256U;
          const MTL::GPUAddress slot_meta_gpu =
              cow_meta_gpu + static_cast<std::uint64_t>(c) * 256ULL;

          CowPlaneGpuDesc descs[2];
          descs[0] = CowPlaneGpuDesc{
              .base_offset_bytes = ab.k_plane_base_offset,
              .page_or_slot_stride_bytes = ab.k_page_stride_bytes,
              .row_stride_bytes = ab.k_row_stride_bytes,
              .staging_offset_bytes = 0,
              .logical_page_tokens = am.page_tokens,
              .token_to_row_divisor = 1,
              .rows_per_page = am.page_tokens,
              .dst_encoding = gpu_enc,
          };
          descs[1] = CowPlaneGpuDesc{
              .base_offset_bytes = ab.v_plane_base_offset,
              .page_or_slot_stride_bytes = ab.v_page_stride_bytes,
              .row_stride_bytes = ab.v_row_stride_bytes,
              .staging_offset_bytes = 0,
              .logical_page_tokens = am.page_tokens,
              .token_to_row_divisor = 1,
              .rows_per_page = am.page_tokens,
              .dst_encoding = gpu_enc,
          };
          const std::uint64_t copy_bytes =
              static_cast<std::uint64_t>(rec.valid_tokens) *
              std::max(ab.k_row_stride_bytes, ab.v_row_stride_bytes);
          const std::uint32_t chunks =
              static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                  (copy_bytes + 4095ULL) / 4096ULL, 1ULL, 64ULL));

          CowTransferParams tp{};
          tp.plane_count = same_pool ? 2U : 1U;
          tp.src_page_or_slot = rec.src_page;
          tp.dst_page_or_slot = rec.dst_page;
          tp.valid_tokens = rec.valid_tokens;
          tp.chunks_per_plane = chunks;

          std::memcpy(slot_meta, &tp, sizeof(tp));
          std::memcpy(slot_meta + 64U, descs, sizeof(descs));

          encoder->setComputePipelineState(cow_pso);
          if (same_pool) {
            slot.arg_table->setAddress(slot_meta_gpu, 0);
            slot.arg_table->setAddress(slot_meta_gpu + 64ULL, 1);
            slot.arg_table->setAddress(ab.k_pool_gpu, 3);
            encoder->dispatchThreadgroups(MTL::Size::Make(chunks, 2, 1),
                                          MTL::Size::Make(256, 1, 1));
          } else {
            slot.arg_table->setAddress(slot_meta_gpu, 0);
            slot.arg_table->setAddress(slot_meta_gpu + 64ULL, 1);
            slot.arg_table->setAddress(ab.k_pool_gpu, 3);
            encoder->dispatchThreadgroups(MTL::Size::Make(chunks, 1, 1),
                                          MTL::Size::Make(256, 1, 1));
            slot.arg_table->setAddress(
                slot_meta_gpu + 64ULL + sizeof(CowPlaneGpuDesc), 1);
            slot.arg_table->setAddress(ab.v_pool_gpu, 3);
            encoder->dispatchThreadgroups(MTL::Size::Make(chunks, 1, 1),
                                          MTL::Size::Make(256, 1, 1));
          }
        }
        encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                           MTL::StageDispatch,
                                           MTL4::VisibilityOptionDevice);
      }

      const std::uint32_t q_dim = am.num_q_heads * am.head_dim;
      const std::uint32_t kv_dim = am.num_kv_heads * am.head_dim;
      const std::uint32_t qkv_stride = am.value_reuses_key_projection
                                           ? (q_dim + kv_dim)
                                           : (q_dim + 2U * kv_dim);
      const std::uint32_t k_off_qkv = q_dim;
      const std::uint32_t v_off_qkv =
          am.value_reuses_key_projection ? q_dim : (q_dim + kv_dim);

      bool embed_params_written = false;
      std::uint32_t embed_params_slice = 0;

      for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
        const DispatchStepSpec& step = program.dispatches[i];
        if (step.barrier_before) {
          encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
        }

        switch (step.kind) {
          case DispatchStepKind::kEmbeddingGather:
          case DispatchStepKind::kRmsNorm:
          case DispatchStepKind::kFusedEmbeddingRmsNorm: {
            if (!embed_params_written) {
              embed_params_slice = next_params_slice++;
              const SegmentDispatchParams params{
                  .token_count = active_rows,
                  .epsilon = program.epsilon,
                  .hidden_stride = program.hidden_size,
                  .reserved = 0,
              };
              std::memcpy(
                  params_base + static_cast<std::size_t>(embed_params_slice) *
                                    kParamsSliceBytes,
                  &params, sizeof(params));
              embed_params_written = true;
            }
            const MTL::GPUAddress p_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(embed_params_slice) *
                    kParamsSliceBytes;
            slot.arg_table->setAddress(p_addr, kBindingParams);
            slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                       kBindingTokenIds);
            slot.arg_table->setAddress(bindings_.embed_weight_gpu,
                                       kBindingEmbedWeight);
            slot.arg_table->setAddress(bindings_.norm_weight_gpu,
                                       kBindingNormWeight);
            slot.arg_table->setAddress(out_slot.residual_gpu_address,
                                       kBindingResidualOut);
            slot.arg_table->setAddress(out_slot.norm_out_gpu_address,
                                       kBindingNormOut);
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(active_rows, 1, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kDenseLinear: {
            const RowRangeVariant& rr = *find_row_range(step, active_rows);
            MTL::GPUAddress input_addr = resolve_step_addr(step.input_slot);
            if (step.supports_row_indices && rr.uses_tensor_ops) {
              const std::uint32_t g_slice = next_params_slice++;
              const LinearDispatchParams g_params{
                  .rows = active_rows,
                  .input_stride = step.input_dim,
                  .output_stride = step.input_dim,
                  .flags = 0,
              };
              std::memcpy(params_base + static_cast<std::size_t>(g_slice) *
                                            kParamsSliceBytes,
                          &g_params, sizeof(g_params));
              const MTL::GPUAddress gp_addr =
                  stg_slot.params_gpu_address +
                  static_cast<std::uint64_t>(g_slice) * kParamsSliceBytes;
              slot.arg_table->setAddress(input_addr, kLinearBindingInput);
              slot.arg_table->setAddress(stg_slot.gathered_input_gpu_address,
                                         kLinearBindingOutput);
              slot.arg_table->setAddress(gp_addr, kLinearBindingParams);
              slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                         kLinearBindingRowIndices);
              encoder->setComputePipelineState(
                  asset_->pipeline(step.gather_pipeline_id));
              const std::uint32_t gather_tg =
                  program.pipelines[step.gather_pipeline_id].threads_per_group;
              encoder->dispatchThreadgroups(MTL::Size::Make(active_rows, 1, 1),
                                            MTL::Size::Make(gather_tg, 1, 1));
              encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                                 MTL::StageDispatch,
                                                 MTL4::VisibilityOptionDevice);
              input_addr = stg_slot.gathered_input_gpu_address;
            }
            const std::uint32_t p_slice = next_params_slice++;
            const LinearDispatchParams l_params{
                .rows = active_rows,
                .input_stride = step.input_dim,
                .output_stride = step.output_dim,
                .flags = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &l_params, sizeof(l_params));
            const MTL::GPUAddress lp_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(input_addr, kLinearBindingInput);
            slot.arg_table->setAddress(bindings_.step_weight_gpu[i],
                                       kLinearBindingWeight);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kLinearBindingOutput);
            slot.arg_table->setAddress(lp_addr, kLinearBindingParams);
            if (rr.uses_row_indices) {
              slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                         kLinearBindingRowIndices);
            }
            const std::uint32_t gx =
                (step.output_dim + rr.tile_n - 1U) / rr.tile_n;
            const std::uint32_t gy = (active_rows + rr.tile_m - 1U) / rr.tile_m;
            encoder->setComputePipelineState(asset_->pipeline(rr.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(gx, gy, 1),
                MTL::Size::Make(rr.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kAttentionPrep: {
            const std::uint32_t p_slice = next_params_slice++;
            const AttentionDispatchParams ap{
                .total_tokens = active_rows,
                .num_rows = num_rows,
                .qkv_stride = qkv_stride,
                .k_offset_in_qkv = k_off_qkv,
                .v_offset_in_qkv = v_off_qkv,
                .q_stride = q_dim,
                .out_stride = q_dim,
                .num_splits = 1U,
                .scale = am.attention_scale,
                .q_norm_eps = am.q_norm_eps,
                .k_norm_eps = am.k_norm_eps,
                .v_norm_eps = am.v_norm_eps,
                .rope_theta = am.rope_theta,
                .sliding_window = am.sliding_window,
                .write_kv = am.is_kv_producer ? 1U : 0U,
                .max_row_tokens = max_row_tokens,
                .k_page_stride_bytes = ab.k_page_stride_bytes,
                .k_row_stride_bytes = ab.k_row_stride_bytes,
                .v_page_stride_bytes = ab.v_page_stride_bytes,
                .v_row_stride_bytes = ab.v_row_stride_bytes,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &ap, sizeof(ap));
            const MTL::GPUAddress ap_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            const MTL::GPUAddress qnw =
                ab.q_norm_weight_gpu != 0ULL ? ab.q_norm_weight_gpu : ap_addr;
            const MTL::GPUAddress knw =
                ab.k_norm_weight_gpu != 0ULL ? ab.k_norm_weight_gpu : ap_addr;

            const std::uint32_t total_heads =
                am.num_q_heads + 2U * am.num_kv_heads;
            if (am.prep_fused_pipeline_id != UINT32_MAX) {
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(row_meta_gpu, 1);
              slot.arg_table->setAddress(tok_meta_gpu, 2);
              slot.arg_table->setAddress(ab.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.qkv_scratch_gpu_address, 4);
              slot.arg_table->setAddress(qnw, 5);
              slot.arg_table->setAddress(knw, 6);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 7);
              slot.arg_table->setAddress(ab.k_plane_gpu, 8);
              slot.arg_table->setAddress(ab.v_plane_gpu, 9);
              const std::uint32_t tg =
                  program.pipelines[am.prep_fused_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(am.prep_fused_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(total_heads, active_rows, 1),
                  MTL::Size::Make(tg, 1, 1));
            } else {
              // 1. Standalone head RMSNorm.
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(out_slot.qkv_scratch_gpu_address, 1);
              slot.arg_table->setAddress(qnw, 2);
              slot.arg_table->setAddress(knw, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(out_slot.k_tmp_gpu_address, 5);
              slot.arg_table->setAddress(out_slot.v_tmp_gpu_address, 6);
              const std::uint32_t norm_tg =
                  program.pipelines[am.prep_norm_pipeline_id].threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(am.prep_norm_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(total_heads, active_rows, 1),
                  MTL::Size::Make(norm_tg, 1, 1));

              // 2. Standalone RoPE (when rope_dim > 0).
              if (am.rope_dim > 0U) {
                encoder->barrierAfterEncoderStages(
                    MTL::StageDispatch, MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                slot.arg_table->setAddress(ap_addr, 0);
                slot.arg_table->setAddress(tok_meta_gpu, 1);
                slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
                slot.arg_table->setAddress(out_slot.k_tmp_gpu_address, 5);
                const std::uint32_t rope_tg =
                    program.pipelines[am.prep_rope_pipeline_id]
                        .threads_per_group;
                encoder->setComputePipelineState(
                    asset_->pipeline(am.prep_rope_pipeline_id));
                encoder->dispatchThreadgroups(
                    MTL::Size::Make(am.num_q_heads + am.num_kv_heads,
                                    active_rows, 1),
                    MTL::Size::Make(rope_tg, 1, 1));
              }

              // 3. Standalone direct paged KV write.
              if (am.is_kv_producer) {
                encoder->barrierAfterEncoderStages(
                    MTL::StageDispatch, MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                slot.arg_table->setAddress(ap_addr, 0);
                slot.arg_table->setAddress(row_meta_gpu, 1);
                slot.arg_table->setAddress(tok_meta_gpu, 2);
                slot.arg_table->setAddress(ab.page_table_gpu, 3);
                slot.arg_table->setAddress(out_slot.k_tmp_gpu_address, 5);
                slot.arg_table->setAddress(out_slot.v_tmp_gpu_address, 6);
                slot.arg_table->setAddress(ab.k_plane_gpu, 7);
                slot.arg_table->setAddress(ab.v_plane_gpu, 8);
                const std::uint32_t kw_tg =
                    program.pipelines[am.prep_kv_write_pipeline_id]
                        .threads_per_group;
                encoder->setComputePipelineState(
                    asset_->pipeline(am.prep_kv_write_pipeline_id));
                encoder->dispatchThreadgroups(
                    MTL::Size::Make(am.num_kv_heads, active_rows, 1),
                    MTL::Size::Make(kw_tg, 1, 1));
              }
            }
            break;
          }
          case DispatchStepKind::kAttentionCore: {
            const bool use_split = is_decode &&
                                   am.decode_split_pipeline_id != UINT32_MAX &&
                                   am.decode_merge_pipeline_id != UINT32_MAX &&
                                   am.max_split_kv_partitions > 1U &&
                                   am.split_kv_min_context > 0U &&
                                   max_visible_len >= am.split_kv_min_context &&
                                   num_rows <= am.split_kv_max_active_rows;
            const std::uint32_t num_splits =
                use_split ? am.max_split_kv_partitions : 1U;

            const std::uint32_t p_slice = next_params_slice++;
            const AttentionDispatchParams ap{
                .total_tokens = active_rows,
                .num_rows = num_rows,
                .qkv_stride = qkv_stride,
                .k_offset_in_qkv = k_off_qkv,
                .v_offset_in_qkv = v_off_qkv,
                .q_stride = q_dim,
                .out_stride = q_dim,
                .num_splits = num_splits,
                .scale = am.attention_scale,
                .q_norm_eps = am.q_norm_eps,
                .k_norm_eps = am.k_norm_eps,
                .v_norm_eps = am.v_norm_eps,
                .rope_theta = am.rope_theta,
                .sliding_window = am.sliding_window,
                .write_kv = am.is_kv_producer ? 1U : 0U,
                .max_row_tokens = max_row_tokens,
                .k_page_stride_bytes = ab.k_page_stride_bytes,
                .k_row_stride_bytes = ab.k_row_stride_bytes,
                .v_page_stride_bytes = ab.v_page_stride_bytes,
                .v_row_stride_bytes = ab.v_row_stride_bytes,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &ap, sizeof(ap));
            const MTL::GPUAddress ap_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;

            if (!is_decode) {
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(row_meta_gpu, 1);
              slot.arg_table->setAddress(ab.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(ab.k_plane_gpu, 5);
              slot.arg_table->setAddress(ab.v_plane_gpu, 6);
              slot.arg_table->setAddress(out_slot.secondary_gpu_address, 7);
              const std::uint32_t prefill_tg =
                  program.pipelines[am.prefill_pipeline_id].threads_per_group;
              const std::uint32_t q_tiles =
                  (max_row_tokens + am.prefill_tile_q - 1U) / am.prefill_tile_q;
              encoder->setComputePipelineState(
                  asset_->pipeline(am.prefill_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(q_tiles, am.num_q_heads, num_rows),
                  MTL::Size::Make(prefill_tg, 1, 1));
            } else if (!use_split) {
              const std::uint32_t gqa_ratio = am.num_q_heads / am.num_kv_heads;
              const std::uint32_t q_groups_per_kv =
                  (gqa_ratio + am.decode_queries_per_simd - 1U) /
                  am.decode_queries_per_simd;
              const std::uint32_t total_q_groups =
                  am.num_kv_heads * q_groups_per_kv;
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(row_meta_gpu, 1);
              slot.arg_table->setAddress(ab.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(ab.k_plane_gpu, 5);
              slot.arg_table->setAddress(ab.v_plane_gpu, 6);
              slot.arg_table->setAddress(out_slot.secondary_gpu_address, 7);
              const std::uint32_t dec_tg =
                  program.pipelines[am.decode_single_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(am.decode_single_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(total_q_groups, num_rows, 1),
                  MTL::Size::Make(dec_tg, 1, 1));
            } else {
              const std::uint32_t gqa_ratio = am.num_q_heads / am.num_kv_heads;
              const std::uint32_t q_groups_per_kv =
                  (gqa_ratio + am.decode_queries_per_simd - 1U) /
                  am.decode_queries_per_simd;
              const std::uint32_t total_q_groups =
                  am.num_kv_heads * q_groups_per_kv;
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(row_meta_gpu, 1);
              slot.arg_table->setAddress(ab.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(ab.k_plane_gpu, 5);
              slot.arg_table->setAddress(ab.v_plane_gpu, 6);
              slot.arg_table->setAddress(out_slot.split_ms_gpu_address, 7);
              slot.arg_table->setAddress(out_slot.split_v_gpu_address, 8);
              const std::uint32_t sp_tg =
                  program.pipelines[am.decode_split_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(am.decode_split_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(num_splits, total_q_groups, num_rows),
                  MTL::Size::Make(sp_tg, 1, 1));

              encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                                 MTL::StageDispatch,
                                                 MTL4::VisibilityOptionDevice);

              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(row_meta_gpu, 1);
              slot.arg_table->setAddress(out_slot.split_ms_gpu_address, 7);
              slot.arg_table->setAddress(out_slot.split_v_gpu_address, 8);
              slot.arg_table->setAddress(out_slot.secondary_gpu_address, 9);
              const std::uint32_t mg_tg =
                  program.pipelines[am.decode_merge_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(am.decode_merge_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(am.num_q_heads, num_rows, 1),
                  MTL::Size::Make(mg_tg, 1, 1));
            }
            break;
          }
          case DispatchStepKind::kSwiGluActivation:
          case DispatchStepKind::kResidualAdd:
          case DispatchStepKind::kFusedResidualRmsNorm:
            break;
        }
      }

      encoder->endEncoding();
      slot.command_buffer->endCommandBuffer();

      slot.commit_options->addFeedbackHandler(slot.feedback_block);
      const MTL4::CommandBuffer* cbs[1] = {slot.command_buffer.get()};
      queue_->commit(cbs, 1, slot.commit_options.get());
    }
    return {};
  }

  void populate_decoder_slot_inputs(
      const inference::BatchSubmission& submission,
      CommandSlot& slot) const noexcept {
    const DecoderStaticBindings& db = bindings_.decoder;
    const auto num_rows = static_cast<std::uint32_t>(submission.rows.size());
    const std::uint32_t pg_count = db.physical_group_count;
    std::uint32_t cow_write = 0;
    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const inference::BatchRow& row = submission.rows[r];
      for (std::uint32_t g = 0; g < pg_count; ++g) {
        const std::uint32_t target_pg_id = db.physical_group_ids[g];
        for (const inference::BatchPhysicalGroupBinding& pg :
             row.private_state.physical_groups) {
          if (pg.physical_group_id == target_pg_id) {
            slot.row_pgs[static_cast<std::size_t>(r) * pg_count + g] = &pg;
            break;
          }
        }
      }
      for (const inference::BatchStateCopy& cp :
           row.private_state.pending_copies) {
        if (cp.kind != inference::BatchStateCopy::Kind::kPartialKvBlock) {
          continue;
        }
        const std::uint32_t cp_tokens =
            cp.valid_tokens > 0U ? cp.valid_tokens : cp.valid_rows;
        if (cp_tokens == 0U) {
          continue;
        }
        bool matched = false;
        for (std::uint32_t g = 0; g < pg_count; ++g) {
          if (db.physical_group_ids[g] == cp.physical_group_id) {
            matched = true;
            break;
          }
        }
        if (!matched) {
          continue;
        }
        slot.cow_copies[cow_write++] = PendingDecoderCow{
            .physical_group_id = cp.physical_group_id,
            .src_page = cp.src_block_or_slot,
            .dst_page = cp.dst_block_or_slot,
            .valid_tokens = cp_tokens,
        };
      }
    }
  }

  bool encode_decoder_cow_copies(MTL4::ComputeCommandEncoder* encoder,
                                 CommandSlot& slot, std::uint32_t cow_count,
                                 std::byte* cow_meta_base,
                                 MTL::GPUAddress cow_meta_gpu) const noexcept {
    if (cow_count == 0U) {
      return false;
    }
    const DecoderProgramMeta& dm = asset_->program().decoder;
    const DecoderStaticBindings& db = bindings_.decoder;
    bool encoded = false;
    encoder->setComputePipelineState(asset_->pipeline(dm.cow_copy_pipeline_id));
    for (std::uint32_t c = 0; c < cow_count; ++c) {
      const PendingDecoderCow& rec = slot.cow_copies[c];
      std::byte* slot_meta = cow_meta_base + static_cast<std::size_t>(c) *
                                                 db.cow_copy_stride_bytes;
      const MTL::GPUAddress slot_meta_gpu =
          cow_meta_gpu +
          static_cast<std::uint64_t>(c) * db.cow_copy_stride_bytes;
      std::uint64_t meta_off = 0ULL;
      for (const DecoderCowBufferBatch& batch : db.cow_batches) {
        if (batch.physical_group_id != rec.physical_group_id ||
            batch.planes.empty()) {
          continue;
        }
        const auto pcount = static_cast<std::uint32_t>(batch.planes.size());
        const std::uint64_t copy_bytes =
            static_cast<std::uint64_t>(rec.valid_tokens) *
            batch.max_row_stride_bytes;
        const std::uint32_t chunks =
            static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                (copy_bytes + 4095ULL) / 4096ULL, 1ULL, 64ULL));
        CowTransferParams tp{};
        tp.plane_count = pcount;
        tp.src_page_or_slot = rec.src_page;
        tp.dst_page_or_slot = rec.dst_page;
        tp.valid_tokens = rec.valid_tokens;
        tp.chunks_per_plane = chunks;
        const std::uint64_t desc_off = meta_off + 64ULL;
        std::memcpy(slot_meta + meta_off, &tp, sizeof(tp));
        std::memcpy(slot_meta + desc_off, batch.planes.data(),
                    static_cast<std::size_t>(pcount) * sizeof(CowPlaneGpuDesc));
        slot.arg_table->setAddress(slot_meta_gpu + meta_off, 0);
        slot.arg_table->setAddress(slot_meta_gpu + desc_off, 1);
        slot.arg_table->setAddress(batch.pool_gpu, 3);
        encoder->dispatchThreadgroups(MTL::Size::Make(chunks, pcount, 1),
                                      MTL::Size::Make(256, 1, 1));
        meta_off = desc_off +
                   static_cast<std::uint64_t>(pcount) * sizeof(CowPlaneGpuDesc);
        encoded = true;
      }
    }
    if (encoded) {
      encoder->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch,
                                         MTL4::VisibilityOptionDevice);
    }
    return encoded;
  }

  Result<void> submit_decoder_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const {
    const MetalDispatchProgram& program = asset_->program();
    const DecoderProgramMeta& dm = program.decoder;
    const DecoderStaticBindings& db = bindings_.decoder;

    const bool is_decode =
        (submission.phase == runtime::ExecutionPhase::kDecode);
    if (!is_decode && submission.phase != runtime::ExecutionPhase::kPrefill) {
      return internal::fail_static(
          kStage, ErrorCode::kUnsupported,
          "Metal decoder stack supports kPrefill and kDecode phases only");
    }
    if (submission.rows.size() > db.max_sequences ||
        submission.rows.size() > kMaxAttentionBatchRows) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "BatchSubmission row count exceeds prepared max_sequences");
    }
    const std::uint32_t max_phase_tokens =
        is_decode ? dm.max_decode_tokens : program.max_batch_tokens;
    if (submission.total_valid_tokens == 0 ||
        submission.total_valid_tokens > max_phase_tokens) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "BatchSubmission valid token count exceeds prepared decoder phase "
          "capacity");
    }

    const std::uint32_t num_rows =
        static_cast<std::uint32_t>(submission.rows.size());
    const std::uint32_t pg_count = db.physical_group_count;
    const std::uint32_t page_tokens = dm.page_tokens;

    std::uint32_t cow_count = 0;
    std::uint32_t counted_tokens = 0;
    std::uint32_t max_row_tokens = 0;
    std::uint32_t max_visible_len = 0;

    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const inference::BatchRow& row = submission.rows[r];
      if (is_decode && row.phase != inference::BatchRowPhase::kDecodeStep) {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "decode decoder submission requires kDecodeStep rows");
      }
      if (!is_decode && row.phase != inference::BatchRowPhase::kPrefillChunk) {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "prefill decoder submission requires kPrefillChunk rows");
      }
      if (row.valid_tokens == 0 || (is_decode && row.valid_tokens != 1U)) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "decoder row has invalid valid_tokens for phase");
      }
      if (row.input_tokens.size() != row.valid_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "decoder BatchRow input_tokens size must match valid_tokens");
      }
      if (row.slot_index >= db.max_sequences) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchRow slot_index exceeds prepared max_sequences");
      }
      for (std::uint32_t prev = 0; prev < r; ++prev) {
        if (submission.rows[prev].slot_index == row.slot_index) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchSubmission contains duplicate row slot_index");
        }
      }

      const std::uint64_t kv_end =
          row.start_position + static_cast<std::uint64_t>(row.valid_tokens);
      if (kv_end > dm.max_context_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "BatchRow position exceeds prepared max_context_tokens");
      }

      for (std::uint32_t g = 0; g < pg_count; ++g) {
        const std::uint32_t target_pg_id = db.physical_group_ids[g];
        const inference::BatchPhysicalGroupBinding* matched_pg = nullptr;
        for (const inference::BatchPhysicalGroupBinding& pg :
             row.private_state.physical_groups) {
          if (pg.physical_group_id == target_pg_id) {
            matched_pg = &pg;
            break;
          }
        }
        if (matched_pg == nullptr) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow is missing physical_group binding for decoder layer");
        }
        if (matched_pg->logical_page_tokens != page_tokens ||
            matched_pg->page_table.size() > db.max_pages_per_seq) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow page_table exceeds prepared page geometry");
        }
        const std::uint64_t vis_start = matched_pg->earliest_retained_token;
        if (vis_start > row.start_position) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow earliest_retained_token exceeds start_position");
        }
        const std::uint64_t first_lp = vis_start / page_tokens;
        const std::uint64_t last_lp = (kv_end - 1ULL) / page_tokens;
        if (first_lp < matched_pg->page_table_base_logical_page) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow visible history precedes page_table_base_logical_page");
        }
        const std::uint64_t last_pt_idx =
            last_lp - matched_pg->page_table_base_logical_page;
        if (last_pt_idx >= matched_pg->page_table.size()) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "BatchRow page_table does not cover all visible/written pages");
        }
        max_visible_len = std::max(
            max_visible_len, static_cast<std::uint32_t>(kv_end - vis_start));
      }

      for (const inference::BatchStateCopy& cp :
           row.private_state.pending_copies) {
        if (cp.kind != inference::BatchStateCopy::Kind::kPartialKvBlock) {
          continue;
        }
        const std::uint32_t cp_tokens =
            cp.valid_tokens > 0U ? cp.valid_tokens : cp.valid_rows;
        if (cp_tokens == 0U) {
          continue;
        }
        std::uint32_t matched_g = UINT32_MAX;
        for (std::uint32_t g = 0; g < pg_count; ++g) {
          if (db.physical_group_ids[g] == cp.physical_group_id) {
            matched_g = g;
            break;
          }
        }
        if (matched_g == UINT32_MAX) {
          continue;
        }
        const std::uint32_t pg_pages = db.pg_max_pages[matched_g];
        if (cp_tokens > page_tokens || cp.src_block_or_slot >= pg_pages ||
            cp.dst_block_or_slot >= pg_pages ||
            cp.src_block_or_slot == cp.dst_block_or_slot) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "decoder pending CoW partial-tail copy has invalid page IDs or "
              "token count");
        }
        if (cow_count >= db.max_cow_copies) {
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "decoder submission exceeds max CoW copies per submission");
        }
        ++cow_count;
      }

      counted_tokens += row.valid_tokens;
      max_row_tokens = std::max(max_row_tokens, row.valid_tokens);
    }

    if (counted_tokens != submission.total_valid_tokens) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission total_valid_tokens does not match row token sum");
    }
    const std::uint32_t active_rows = counted_tokens;

    // Linear row-range coverage of `[1, program.max_batch_tokens]` is proven
    // once during preparation (`validate_program_pipelines`).
    constexpr std::uint32_t kUnset = UINT32_MAX;
    std::uint32_t leased_res_a = kUnset;
    std::uint32_t leased_res_b = kUnset;
    std::uint32_t leased_norm = kUnset;
    std::uint32_t leased_pri = kUnset;
    std::uint32_t leased_qkv = kUnset;
    std::uint32_t leased_q = kUnset;
    std::uint32_t leased_kt = kUnset;
    std::uint32_t leased_vt = kUnset;
    std::uint32_t leased_aout = kUnset;
    std::uint32_t leased_abr = kUnset;
    std::uint32_t leased_gu = kUnset;
    std::uint32_t leased_fact = kUnset;
    std::uint32_t leased_fbr = kUnset;
    std::uint32_t leased_sms = kUnset;
    std::uint32_t leased_sv = kUnset;
    std::uint32_t leased_params = kUnset;
    std::uint32_t leased_tokens = kUnset;
    std::uint32_t leased_ameta = kUnset;
    std::uint32_t leased_d0 = kUnset;
    std::uint32_t leased_d1 = kUnset;
    std::uint32_t leased_d2 = kUnset;
    std::uint32_t leased_d3 = kUnset;
    std::uint32_t leased_d4 = kUnset;
    std::uint32_t leased_d5 = kUnset;

    for (const inference::BatchScratchLease& lease :
         submission.scratch_leases) {
      if (lease.target != runtime::ExecutionTarget::kMetal ||
          lease.buffer_id >= buffer_lookup_.size()) {
        continue;
      }
      const BufferLookupEntry& entry = buffer_lookup_[lease.buffer_id];
      if (entry.kind == BufferLookupEntry::Kind::kNone ||
          (lease.phase == runtime::ExecutionPhase::kHandoff &&
           lease.role == runtime::ScratchBufferRole::kOutputHandoff)) {
        continue;
      }
      if (entry.is_decode != is_decode || lease.phase != submission.phase) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchScratchLease phase does not match Metal decoder submission "
            "phase");
      }
      if (lease.arena_id != entry.arena_id || lease.offset != entry.offset ||
          lease.size_bytes != entry.size_bytes) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchScratchLease range does not match prepared Metal placement");
      }
      auto set_or_conflict = [&](std::uint32_t& dst) -> bool {
        if (dst != kUnset && dst != entry.index) {
          return false;
        }
        dst = entry.index;
        return true;
      };
      bool ok = true;
      switch (entry.kind) {
        case BufferLookupEntry::Kind::kResidual:
          ok = set_or_conflict(leased_res_a);
          if (!dm.separate_primary_output_buffer) {
            ok = ok && set_or_conflict(leased_pri);
          }
          break;
        case BufferLookupEntry::Kind::kResidualB:
          ok = set_or_conflict(leased_res_b);
          break;
        case BufferLookupEntry::Kind::kNormOut:
          ok = set_or_conflict(leased_norm);
          break;
        case BufferLookupEntry::Kind::kPrimaryOut:
          ok = set_or_conflict(leased_pri);
          break;
        case BufferLookupEntry::Kind::kSecondaryOut:
          ok = set_or_conflict(leased_aout);
          break;
        case BufferLookupEntry::Kind::kAttnQkvScratch:
          ok = set_or_conflict(leased_qkv);
          break;
        case BufferLookupEntry::Kind::kAttnQScratch:
          ok = set_or_conflict(leased_q);
          break;
        case BufferLookupEntry::Kind::kAttnKTmp:
          ok = set_or_conflict(leased_kt);
          break;
        case BufferLookupEntry::Kind::kAttnVTmp:
          ok = set_or_conflict(leased_vt);
          break;
        case BufferLookupEntry::Kind::kAttnBranchOut:
          ok = set_or_conflict(leased_abr);
          break;
        case BufferLookupEntry::Kind::kGateUpScratch:
          ok = set_or_conflict(leased_gu);
          break;
        case BufferLookupEntry::Kind::kFfnActScratch:
          ok = set_or_conflict(leased_fact);
          break;
        case BufferLookupEntry::Kind::kFfnBranchOut:
          ok = set_or_conflict(leased_fbr);
          break;
        case BufferLookupEntry::Kind::kAttnSplitMs:
          ok = set_or_conflict(leased_sms);
          break;
        case BufferLookupEntry::Kind::kAttnSplitV:
          ok = set_or_conflict(leased_sv);
          break;
        case BufferLookupEntry::Kind::kParams:
          ok = set_or_conflict(leased_params);
          break;
        case BufferLookupEntry::Kind::kTokenIds:
          ok = set_or_conflict(leased_tokens);
          break;
        case BufferLookupEntry::Kind::kAttnMeta:
          ok = set_or_conflict(leased_ameta);
          break;
        case BufferLookupEntry::Kind::kDiagLayerIn:
          ok = set_or_conflict(leased_d0);
          break;
        case BufferLookupEntry::Kind::kDiagLayerInNorm:
          ok = set_or_conflict(leased_d1);
          break;
        case BufferLookupEntry::Kind::kDiagLayerPostAttnRes:
          ok = set_or_conflict(leased_d2);
          break;
        case BufferLookupEntry::Kind::kDiagLayerFfnNorm:
          ok = set_or_conflict(leased_d3);
          break;
        case BufferLookupEntry::Kind::kDiagLayerOut:
          ok = set_or_conflict(leased_d4);
          break;
        case BufferLookupEntry::Kind::kDiagNextInNorm:
          ok = set_or_conflict(leased_d5);
          break;
        case BufferLookupEntry::Kind::kGatheredInput:
        case BufferLookupEntry::Kind::kHandoffInput:
        case BufferLookupEntry::Kind::kNone:
          break;
      }
      if (!ok) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchSubmission contains conflicting Metal decoder leases");
      }
    }

    std::uint32_t chosen_out = kUnset;
    auto bind_req = [&](bool required, std::uint32_t leased) -> bool {
      if (!required) return true;
      if (leased == kUnset) return false;
      if (chosen_out == kUnset) chosen_out = leased;
      return chosen_out == leased;
    };
    auto& phase_out_slots = is_decode ? decode_output_slots_ : output_slots_;
    auto& phase_stg_slots = is_decode ? decode_staging_slots_ : staging_slots_;
    if (!bind_req(true, leased_res_a) || !bind_req(true, leased_res_b) ||
        !bind_req(true, leased_norm) || !bind_req(true, leased_pri) ||
        !bind_req(true, leased_qkv) || !bind_req(true, leased_q) ||
        !bind_req(true, leased_aout) || !bind_req(true, leased_fact) ||
        !bind_req(bindings_.has_attn_standalone_tmp, leased_kt) ||
        !bind_req(bindings_.has_attn_standalone_tmp, leased_vt) ||
        !bind_req(bindings_.has_decoder_branch_scratch, leased_abr) ||
        !bind_req(bindings_.has_decoder_branch_scratch, leased_fbr) ||
        !bind_req(bindings_.has_decoder_gate_up_scratch, leased_gu) ||
        !bind_req(is_decode && bindings_.has_attn_split_kv, leased_sms) ||
        !bind_req(is_decode && bindings_.has_attn_split_kv, leased_sv) ||
        !bind_req(bindings_.has_decoder_diag_capture, leased_d0) ||
        !bind_req(bindings_.has_decoder_diag_capture, leased_d1) ||
        !bind_req(bindings_.has_decoder_diag_capture, leased_d2) ||
        !bind_req(bindings_.has_decoder_diag_capture, leased_d3) ||
        !bind_req(bindings_.has_decoder_diag_capture, leased_d4) ||
        !bind_req(bindings_.has_decoder_diag_capture, leased_d5) ||
        chosen_out == kUnset || chosen_out >= phase_out_slots.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal decoder workspace leases");
    }
    if (leased_params == kUnset || leased_tokens == kUnset ||
        leased_ameta == kUnset || leased_params != leased_tokens ||
        leased_params != leased_ameta ||
        leased_params >= phase_stg_slots.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal decoder staging leases");
    }
    const std::uint32_t chosen_staging = leased_params;

    auto& phase_out_in_use = is_decode ? shared_->decode_output_slot_in_use
                                       : shared_->output_slot_in_use;
    auto& phase_stg_in_use = is_decode ? shared_->decode_staging_slot_in_use
                                       : shared_->staging_slot_in_use;
    std::uint32_t chosen_slot = kUnset;
    {
      const std::scoped_lock lock(slot_mutex_, shared_->mutex);
      if (shutting_down_) {
        return internal::fail_static(kStage, ErrorCode::kCancelled,
                                     "MetalBatchExecutor is shutting down",
                                     Retryability::kTransient);
      }
      if (in_flight_count_ >= max_in_flight_) {
        return internal::fail_static(kStage, ErrorCode::kBusy,
                                     "MetalBatchExecutor reached "
                                     "max_in_flight_submissions",
                                     Retryability::kTransient);
      }
      if (!allow_prefill_decode_overlap_ &&
          ((is_decode && shared_->exec_prefill_in_flight > 0U) ||
           (!is_decode && shared_->exec_decode_in_flight > 0U))) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "prefill and decode overlap is not enabled by the execution plan",
            Retryability::kTransient);
      }
      if (phase_out_in_use[chosen_out] != 0U) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "leased Metal decoder output slot is already in flight",
            Retryability::kTransient);
      }
      if (phase_stg_in_use[chosen_staging] != 0U) {
        return internal::fail_static(
            kStage, ErrorCode::kBusy,
            "leased Metal decoder staging slot is already in flight",
            Retryability::kTransient);
      }
      for (std::uint32_t r = 0; r < num_rows; ++r) {
        const std::uint32_t slot_id = submission.rows[r].slot_index;
        for (std::uint32_t g = 0; g < pg_count; ++g) {
          const std::uint32_t pt_idx = g * db.max_sequences + slot_id;
          if (shared_->page_table_cache[pt_idx].in_use) {
            return internal::fail_static(
                kStage, ErrorCode::kBusy,
                "decoder row slot page table is already in flight",
                Retryability::kTransient);
          }
        }
      }
      for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        const std::uint32_t idx = (next_slot_ + i) % slots_.size();
        if (!slots_[idx].in_use) {
          chosen_slot = idx;
          next_slot_ = (idx + 1U) % slots_.size();
          break;
        }
      }
      if (chosen_slot == kUnset) {
        return internal::fail_static(kStage, ErrorCode::kBusy,
                                     "no free Metal 4 command slot available",
                                     Retryability::kTransient);
      }

      phase_out_in_use[chosen_out] = 1U;
      phase_stg_in_use[chosen_staging] = 1U;
      ++shared_->total_in_flight;
      if (is_decode) {
        ++shared_->exec_decode_in_flight;
      } else {
        ++shared_->exec_prefill_in_flight;
      }
      CommandSlot& sl = slots_[chosen_slot];
      sl.in_use = true;
      sl.active_is_decode = is_decode;
      sl.active_tracks_phase = true;
      sl.active_output_slot = chosen_out;
      sl.active_staging_slot = chosen_staging;
      sl.submission_id = submission.submission_id;
      sl.token_count = active_rows;
      sl.has_projected_turns = false;
      sl.active_pt_slot_count = 0;
      sl.row_count = num_rows;
      for (std::uint32_t r = 0; r < num_rows; ++r) {
        const std::uint32_t slot_id = submission.rows[r].slot_index;
        for (std::uint32_t g = 0; g < pg_count; ++g) {
          const std::uint32_t pt_idx = g * db.max_sequences + slot_id;
          shared_->page_table_cache[pt_idx].in_use = true;
          sl.active_pt_slots[sl.active_pt_slot_count++] = pt_idx;
        }
        sl.row_turn_ids[r] = submission.rows[r].turn_id;
        sl.row_slot_indices[r] = slot_id;
        sl.row_start_positions[r] = submission.rows[r].start_position;
      }
      sl.in_flight_core = this->shared_from_this();
      ++in_flight_count_;
    }

    CommandSlot& slot = slots_[chosen_slot];
    const OutputSlot& out_slot = phase_out_slots[chosen_out];
    const StagingSlot& stg_slot = phase_stg_slots[chosen_staging];

    populate_decoder_slot_inputs(submission, slot);

#ifdef METALLM_DIAGNOSTICS
    constexpr bool check_indices = true;
#else
    const bool check_indices = !stop_at_segment_boundary_;
#endif
    const auto refuse_indices = [&](const auto& message) -> Result<void> {
      std::shared_ptr<const MetalBatchExecutorCore> released_core;
      {
        const std::scoped_lock lock(slot_mutex_, shared_->mutex);
        for (std::uint32_t k = 0; k < slot.active_pt_slot_count; ++k) {
          const std::uint32_t pt_idx = slot.active_pt_slots[k];
          shared_->page_table_cache[pt_idx].in_use = false;
          shared_->page_table_cache[pt_idx].valid = false;
        }
        slot.active_pt_slot_count = 0;
        phase_out_in_use[chosen_out] = 0U;
        phase_stg_in_use[chosen_staging] = 0U;
        if (shared_->total_in_flight > 0U) {
          --shared_->total_in_flight;
        }
        if (is_decode) {
          if (shared_->exec_decode_in_flight > 0U) {
            --shared_->exec_decode_in_flight;
          }
        } else if (shared_->exec_prefill_in_flight > 0U) {
          --shared_->exec_prefill_in_flight;
        }
        released_core = std::move(slot.in_flight_core);
        slot.active_tracks_phase = false;
        slot.in_use = false;
        --in_flight_count_;
        drain_cv_.notify_all();
      }
      return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                   message);
    };

    const std::uint64_t active_tok_meta_bytes =
        is_decode ? db.decode_tok_meta_bytes : db.tok_meta_bytes;
    auto* row_meta_dst =
        static_cast<AttentionRowMeta*>(stg_slot.attn_meta_cpu_ptr);
    auto* tok_meta_dst = reinterpret_cast<AttentionTokenMeta*>(
        static_cast<std::byte*>(stg_slot.attn_meta_cpu_ptr) +
        db.row_meta_bytes);
    auto* cow_meta_base = static_cast<std::byte*>(stg_slot.attn_meta_cpu_ptr) +
                          db.row_meta_bytes + active_tok_meta_bytes;
    const MTL::GPUAddress row_meta_gpu = stg_slot.attn_meta_gpu_address;
    const MTL::GPUAddress tok_meta_gpu =
        stg_slot.attn_meta_gpu_address + db.row_meta_bytes;
    const MTL::GPUAddress cow_meta_gpu = stg_slot.attn_meta_gpu_address +
                                         db.row_meta_bytes +
                                         active_tok_meta_bytes;

    auto* id_dst = static_cast<std::uint32_t*>(stg_slot.token_ids_cpu_ptr);
    std::uint32_t tok_cursor = 0;
    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const inference::BatchRow& row = submission.rows[r];
      for (std::uint32_t g = 0; g < pg_count; ++g) {
        const auto& pg =
            *slot.row_pgs[static_cast<std::size_t>(r) * pg_count + g];
        const std::uint32_t pt_idx = g * db.max_sequences + row.slot_index;
        const std::uint32_t pt_off = pt_idx * db.max_pages_per_seq;
        std::uint32_t* pt_dst = db.page_table_cpu + pt_off;
        PageTableSlotCache& ptc = shared_->page_table_cache[pt_idx];
        const auto new_cnt = static_cast<std::uint32_t>(pg.page_table.size());
        const std::uint32_t pg_pages = db.pg_max_pages[g];

        const bool exact_hit =
            ptc.valid && row.private_state.backing_id != 0ULL &&
            pg.page_table_version != 0ULL &&
            ptc.backing_id == row.private_state.backing_id &&
            ptc.page_table_version == pg.page_table_version &&
            ptc.base_logical_page == pg.page_table_base_logical_page &&
            ptc.page_count == new_cnt;
        if (!exact_hit) {
          if (check_indices &&
              std::ranges::any_of(pg.page_table, [&](std::uint32_t page) {
                return page >= pg_pages;
              })) {
            return refuse_indices("decoder physical page ID out of bounds");
          }
          const bool same_base =
              ptc.valid && row.private_state.backing_id != 0ULL &&
              ptc.backing_id == row.private_state.backing_id &&
              ptc.base_logical_page == pg.page_table_base_logical_page;
          if (same_base) {
            const std::uint32_t common = std::min(ptc.page_count, new_cnt);
            for (std::uint32_t i = 0; i < common; ++i) {
              if (pt_dst[i] != pg.page_table[i]) {
                pt_dst[i] = pg.page_table[i];
              }
            }
            if (new_cnt > common) {
              std::memcpy(pt_dst + common, pg.page_table.data() + common,
                          static_cast<std::size_t>(new_cnt - common) *
                              sizeof(std::uint32_t));
            }
          } else if (new_cnt > 0U) {
            std::memcpy(
                pt_dst, pg.page_table.data(),
                static_cast<std::size_t>(new_cnt) * sizeof(std::uint32_t));
          }
          ptc.backing_id = row.private_state.backing_id;
          ptc.page_table_version = pg.page_table_version;
          ptc.base_logical_page = pg.page_table_base_logical_page;
          ptc.page_count = new_cnt;
          ptc.valid = true;
        }

        row_meta_dst[g * db.max_sequences + r] = AttentionRowMeta{
            .token_offset = tok_cursor,
            .valid_tokens = row.valid_tokens,
            .start_position = static_cast<std::uint32_t>(row.start_position),
            .kv_length = static_cast<std::uint32_t>(row.start_position +
                                                    row.valid_tokens),
            .visible_start =
                static_cast<std::uint32_t>(pg.earliest_retained_token),
            .page_table_offset = pt_off,
            .page_table_base_page =
                static_cast<std::uint32_t>(pg.page_table_base_logical_page),
            .page_table_length = new_cnt,
        };
      }
      if (check_indices) {
        for (std::uint32_t i = 0; i < row.valid_tokens; ++i) {
          const std::uint32_t tid = row.input_tokens[i];
          if (tid >= program.vocab_size) {
            return refuse_indices("decoder token ID out of vocabulary bounds");
          }
          id_dst[tok_cursor + i] = tid;
          tok_meta_dst[tok_cursor + i] = AttentionTokenMeta{
              .row_index = r,
              .abs_position =
                  static_cast<std::uint32_t>(row.start_position + i),
          };
        }
      } else {
        std::memcpy(
            id_dst + tok_cursor, row.input_tokens.data(),
            static_cast<std::size_t>(row.valid_tokens) * sizeof(std::uint32_t));
        for (std::uint32_t i = 0; i < row.valid_tokens; ++i) {
          tok_meta_dst[tok_cursor + i] = AttentionTokenMeta{
              .row_index = r,
              .abs_position =
                  static_cast<std::uint32_t>(row.start_position + i),
          };
        }
      }
      tok_cursor += row.valid_tokens;
    }

    slot.completion = std::move(completion);
    auto resolve_step_addr = [&](StepBufferSlot s) noexcept -> MTL::GPUAddress {
      switch (s) {
        case StepBufferSlot::kResidualOut:
        case StepBufferSlot::kResidualA:
          return out_slot.residual_gpu_address;
        case StepBufferSlot::kResidualB:
          return out_slot.residual_b_gpu_address;
        case StepBufferSlot::kNormOut:
          return out_slot.norm_out_gpu_address;
        case StepBufferSlot::kPrimaryOut:
          return out_slot.primary_gpu_address;
        case StepBufferSlot::kSecondaryOut:
        case StepBufferSlot::kAttnOutScratch:
          return out_slot.secondary_gpu_address;
        case StepBufferSlot::kAttnQkvScratch:
          return out_slot.qkv_scratch_gpu_address;
        case StepBufferSlot::kAttnQScratch:
          return out_slot.q_scratch_gpu_address;
        case StepBufferSlot::kAttnBranchOut:
          return out_slot.attn_branch_out_gpu_address;
        case StepBufferSlot::kFfnBranchOut:
          return out_slot.ffn_branch_out_gpu_address;
        case StepBufferSlot::kGateUpScratch:
          return out_slot.gate_up_scratch_gpu_address;
        case StepBufferSlot::kFfnActScratch:
          return out_slot.ffn_act_scratch_gpu_address;
        case StepBufferSlot::kExternalInput:
        case StepBufferSlot::kGatheredInput:
        case StepBufferSlot::kNone:
          return 0;
      }
      return 0;
    };

    auto* params_base = static_cast<std::byte*>(stg_slot.params_cpu_ptr);
    std::uint32_t next_params_slice = 0;

    {
      METALLM_DIAG_OWNER(kFramework);
      const ScopedAutoreleasePool pool;

      slot.allocator->reset();
      for (auto& ea : slot.extra_allocators) {
        ea->reset();
      }
      const std::uint32_t num_cbs = db.command_buffers_per_slot;
      auto get_cb = [&](std::uint32_t g) noexcept -> MTL4::CommandBuffer* {
        return g == 0U ? slot.command_buffer.get()
                       : slot.extra_command_buffers[g - 1U].get();
      };
      auto get_alloc =
          [&](std::uint32_t g) noexcept -> MTL4::CommandAllocator* {
        return g == 0U ? slot.allocator.get()
                       : slot.extra_allocators[g - 1U].get();
      };

      std::uint32_t cur_cb_group = 0U;
      MTL4::CommandBuffer* cur_cb = get_cb(0U);
      cur_cb->beginCommandBuffer(get_alloc(0U));
      MTL4::ComputeCommandEncoder* encoder = cur_cb->computeCommandEncoder();
      encoder->setArgumentTable(slot.arg_table.get());
      bool encoded_in_cur_cb = encode_decoder_cow_copies(
          encoder, slot, cow_count, cow_meta_base, cow_meta_gpu);

#ifdef METALLM_DIAGNOSTICS
      const std::uint32_t cap_layer = dm.diagnostic_capture_layer;
      const bool do_diag_cap =
          bindings_.has_decoder_diag_capture && cap_layer < dm.layer_count;
      const std::uint64_t cap_bytes =
          static_cast<std::uint64_t>(active_rows) *
          static_cast<std::uint64_t>(program.hidden_size) * 2ULL;
      auto emit_diag_copy =
          [&](MTL::Buffer* src_buf, std::uint64_t src_off,
              const typename OutputSlot::DiagCaptureBuf& dst) {
            if (src_buf == nullptr || dst.buffer == nullptr ||
                cap_bytes == 0ULL) {
              return;
            }
            encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                               MTL::StageBlit,
                                               MTL4::VisibilityOptionDevice);
            encoder->copyFromBuffer(src_buf, src_off, dst.buffer, dst.offset,
                                    cap_bytes);
            encoder->barrierAfterEncoderStages(MTL::StageBlit,
                                               MTL::StageDispatch,
                                               MTL4::VisibilityOptionDevice);
          };
#endif

      for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
        const DispatchStepSpec& step = program.dispatches[i];
        const std::uint32_t target_cb_group =
            (num_cbs > 1U && step.command_buffer_group < num_cbs)
                ? step.command_buffer_group
                : 0U;

        if (target_cb_group != cur_cb_group) {
          while (cur_cb_group < target_cb_group) {
            encoder->barrierAfterStages(MTL::StageDispatch | MTL::StageBlit,
                                        MTL::StageDispatch | MTL::StageBlit,
                                        MTL4::VisibilityOptionDevice);
            encoder->endEncoding();
            cur_cb->endCommandBuffer();
            ++cur_cb_group;
            cur_cb = get_cb(cur_cb_group);
            cur_cb->beginCommandBuffer(get_alloc(cur_cb_group));
            encoder = cur_cb->computeCommandEncoder();
            encoder->barrierAfterQueueStages(
                MTL::StageDispatch | MTL::StageBlit,
                MTL::StageDispatch | MTL::StageBlit,
                MTL4::VisibilityOptionDevice);
            encoder->setArgumentTable(slot.arg_table.get());
            encoded_in_cur_cb = false;
          }
        } else if (step.barrier_before && encoded_in_cur_cb) {
          encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
        }

#ifdef METALLM_DIAGNOSTICS
        if (do_diag_cap && step.layer_index == cap_layer) {
          if (step.kind == DispatchStepKind::kDenseLinear &&
              step.projection_role == detail::ProjectionRole::kQkv) {
            emit_diag_copy(out_slot.residual_buffer, out_slot.residual_offset,
                           out_slot.diag_layer_in);
            emit_diag_copy(out_slot.norm_out_buffer, out_slot.norm_out_offset,
                           out_slot.diag_layer_in_norm);
          } else if (step.kind == DispatchStepKind::kDenseLinear &&
                     (step.projection_role == detail::ProjectionRole::kGateUp ||
                      step.projection_role ==
                          detail::ProjectionRole::kGateUpSwiGlu)) {
            emit_diag_copy(out_slot.residual_b_buffer,
                           out_slot.residual_b_offset,
                           out_slot.diag_layer_post_attn_res);
            emit_diag_copy(out_slot.norm_out_buffer, out_slot.norm_out_offset,
                           out_slot.diag_layer_ffn_norm);
          }
        }
#endif

        switch (step.kind) {
          case DispatchStepKind::kEmbeddingGather:
          case DispatchStepKind::kFusedEmbeddingRmsNorm: {
            const std::uint32_t p_slice = next_params_slice++;
            const SegmentDispatchParams params{
                .token_count = active_rows,
                .epsilon = step.norm_epsilon > 0.0F ? step.norm_epsilon
                                                    : program.epsilon,
                .hidden_stride = program.hidden_size,
                .reserved = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &params, sizeof(params));
            const MTL::GPUAddress p_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(p_addr, kBindingParams);
            slot.arg_table->setAddress(stg_slot.token_ids_gpu_address,
                                       kBindingTokenIds);
            slot.arg_table->setAddress(bindings_.embed_weight_gpu,
                                       kBindingEmbedWeight);
            slot.arg_table->setAddress(bindings_.step_norm_weight_gpu[i],
                                       kBindingNormWeight);
            slot.arg_table->setAddress(out_slot.residual_gpu_address,
                                       kBindingResidualOut);
            slot.arg_table->setAddress(out_slot.norm_out_gpu_address,
                                       kBindingNormOut);
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(active_rows, 1, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kRmsNorm: {
            const std::uint32_t p_slice = next_params_slice++;
            const SegmentDispatchParams params{
                .token_count = active_rows,
                .epsilon = step.norm_epsilon,
                .hidden_stride = program.hidden_size,
                .reserved = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &params, sizeof(params));
            const MTL::GPUAddress p_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(p_addr, kBindingParams);
            slot.arg_table->setAddress(bindings_.step_norm_weight_gpu[i],
                                       kBindingNormWeight);
            slot.arg_table->setAddress(resolve_step_addr(step.input_slot),
                                       kBindingResidualOut);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kBindingNormOut);
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(active_rows, 1, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kResidualAdd: {
            const std::uint32_t p_slice = next_params_slice++;
            const SegmentDispatchParams params{
                .token_count = active_rows,
                .epsilon = 0.0F,
                .hidden_stride = program.hidden_size,
                .reserved = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &params, sizeof(params));
            const MTL::GPUAddress p_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(p_addr, kBindingParams);
            slot.arg_table->setAddress(resolve_step_addr(step.residual_slot),
                                       kBindingSkipIn);
            slot.arg_table->setAddress(resolve_step_addr(step.input_slot),
                                       kBindingBranchIn);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kBindingResidualOut);
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(active_rows, 1, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kFusedResidualRmsNorm: {
            const std::uint32_t p_slice = next_params_slice++;
            const SegmentDispatchParams params{
                .token_count = active_rows,
                .epsilon = step.norm_epsilon,
                .hidden_stride = program.hidden_size,
                .reserved = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &params, sizeof(params));
            const MTL::GPUAddress p_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(p_addr, kBindingParams);
            slot.arg_table->setAddress(resolve_step_addr(step.residual_slot),
                                       kBindingSkipIn);
            slot.arg_table->setAddress(resolve_step_addr(step.input_slot),
                                       kBindingBranchIn);
            slot.arg_table->setAddress(bindings_.step_norm_weight_gpu[i],
                                       kBindingNormWeight);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kBindingResidualOut);
            slot.arg_table->setAddress(
                resolve_step_addr(step.secondary_output_slot), kBindingNormOut);
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(active_rows, 1, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kDenseLinear: {
            const RowRangeVariant& rr = *find_row_range(step, active_rows);
            const std::uint32_t p_slice = next_params_slice++;
            const LinearDispatchParams l_params{
                .rows = active_rows,
                .input_stride = step.input_dim,
                .output_stride = step.output_dim,
                .flags = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &l_params, sizeof(l_params));
            const MTL::GPUAddress lp_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(resolve_step_addr(step.input_slot),
                                       kLinearBindingInput);
            slot.arg_table->setAddress(bindings_.step_weight_gpu[i],
                                       kLinearBindingWeight);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kLinearBindingOutput);
            slot.arg_table->setAddress(lp_addr, kLinearBindingParams);
            if (step.add_residual) {
              slot.arg_table->setAddress(resolve_step_addr(step.residual_slot),
                                         kLinearBindingResidual);
            }
            const std::uint32_t gx =
                (step.output_dim + rr.tile_n - 1U) / rr.tile_n;
            const std::uint32_t gy = (active_rows + rr.tile_m - 1U) / rr.tile_m;
            encoder->setComputePipelineState(asset_->pipeline(rr.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(gx, gy, 1),
                MTL::Size::Make(rr.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kSwiGluActivation: {
            const std::uint32_t p_slice = next_params_slice++;
            const LinearDispatchParams l_params{
                .rows = active_rows,
                .input_stride = step.input_dim,
                .output_stride = step.output_dim,
                .flags = 0,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &l_params, sizeof(l_params));
            const MTL::GPUAddress lp_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            slot.arg_table->setAddress(resolve_step_addr(step.input_slot),
                                       kLinearBindingInput);
            slot.arg_table->setAddress(resolve_step_addr(step.output_slot),
                                       kLinearBindingOutput);
            slot.arg_table->setAddress(lp_addr, kLinearBindingParams);
            const std::uint32_t gx =
                (step.output_dim + step.threads_per_group - 1U) /
                step.threads_per_group;
            encoder->setComputePipelineState(
                asset_->pipeline(step.pipeline_id));
            encoder->dispatchThreadgroups(
                MTL::Size::Make(gx, active_rows, 1),
                MTL::Size::Make(step.threads_per_group, 1, 1));
            break;
          }
          case DispatchStepKind::kAttentionPrep: {
            const DecoderLayerProgramMeta& lm = dm.layers[step.layer_index];
            const DecoderLayerStaticBindings& lb = db.layers[step.layer_index];
            const std::uint32_t q_dim = lm.num_q_heads * lm.head_dim;
            const std::uint32_t kv_dim = lm.num_kv_heads * lm.head_dim;
            const std::uint32_t qkv_stride = lm.value_reuses_key_projection
                                                 ? (q_dim + kv_dim)
                                                 : (q_dim + 2U * kv_dim);
            const std::uint32_t k_off_qkv = q_dim;
            const std::uint32_t v_off_qkv =
                lm.value_reuses_key_projection ? q_dim : (q_dim + kv_dim);
            const MTL::GPUAddress layer_row_meta_gpu =
                row_meta_gpu +
                static_cast<std::uint64_t>(lb.pg_slot) *
                    static_cast<std::uint64_t>(db.max_sequences) *
                    sizeof(AttentionRowMeta);
            const std::uint32_t p_slice = next_params_slice++;
            const AttentionDispatchParams ap{
                .total_tokens = active_rows,
                .num_rows = num_rows,
                .qkv_stride = qkv_stride,
                .k_offset_in_qkv = k_off_qkv,
                .v_offset_in_qkv = v_off_qkv,
                .q_stride = q_dim,
                .out_stride = q_dim,
                .num_splits = 1U,
                .scale = lm.attention_scale,
                .q_norm_eps = lm.q_norm_eps,
                .k_norm_eps = lm.k_norm_eps,
                .v_norm_eps = lm.v_norm_eps,
                .rope_theta = lm.rope_theta,
                .sliding_window = lm.sliding_window,
                .write_kv = lm.is_kv_producer ? 1U : 0U,
                .max_row_tokens = max_row_tokens,
                .k_page_stride_bytes = lb.k_page_stride_bytes,
                .k_row_stride_bytes = lb.k_row_stride_bytes,
                .v_page_stride_bytes = lb.v_page_stride_bytes,
                .v_row_stride_bytes = lb.v_row_stride_bytes,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &ap, sizeof(ap));
            const MTL::GPUAddress ap_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            const MTL::GPUAddress qnw =
                lb.q_norm_weight_gpu != 0ULL ? lb.q_norm_weight_gpu : ap_addr;
            const MTL::GPUAddress knw =
                lb.k_norm_weight_gpu != 0ULL ? lb.k_norm_weight_gpu : ap_addr;
            const std::uint32_t total_heads =
                lm.num_q_heads + 2U * lm.num_kv_heads;
            if (lm.prep_fused_pipeline_id != UINT32_MAX) {
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(layer_row_meta_gpu, 1);
              slot.arg_table->setAddress(tok_meta_gpu, 2);
              slot.arg_table->setAddress(db.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.qkv_scratch_gpu_address, 4);
              slot.arg_table->setAddress(qnw, 5);
              slot.arg_table->setAddress(knw, 6);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 7);
              slot.arg_table->setAddress(lb.k_plane_gpu, 8);
              slot.arg_table->setAddress(lb.v_plane_gpu, 9);
              const std::uint32_t tg =
                  program.pipelines[lm.prep_fused_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(lm.prep_fused_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(total_heads, active_rows, 1),
                  MTL::Size::Make(tg, 1, 1));
            } else {
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(out_slot.qkv_scratch_gpu_address, 1);
              slot.arg_table->setAddress(qnw, 2);
              slot.arg_table->setAddress(knw, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(out_slot.k_tmp_gpu_address, 5);
              slot.arg_table->setAddress(out_slot.v_tmp_gpu_address, 6);
              const std::uint32_t norm_tg =
                  program.pipelines[lm.prep_norm_pipeline_id].threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(lm.prep_norm_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(total_heads, active_rows, 1),
                  MTL::Size::Make(norm_tg, 1, 1));
              if (lm.rope_dim > 0U) {
                encoder->barrierAfterEncoderStages(
                    MTL::StageDispatch, MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                slot.arg_table->setAddress(ap_addr, 0);
                slot.arg_table->setAddress(tok_meta_gpu, 1);
                slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
                slot.arg_table->setAddress(out_slot.k_tmp_gpu_address, 5);
                const std::uint32_t rope_tg =
                    program.pipelines[lm.prep_rope_pipeline_id]
                        .threads_per_group;
                encoder->setComputePipelineState(
                    asset_->pipeline(lm.prep_rope_pipeline_id));
                encoder->dispatchThreadgroups(
                    MTL::Size::Make(lm.num_q_heads + lm.num_kv_heads,
                                    active_rows, 1),
                    MTL::Size::Make(rope_tg, 1, 1));
              }
              if (lm.is_kv_producer) {
                encoder->barrierAfterEncoderStages(
                    MTL::StageDispatch, MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                slot.arg_table->setAddress(ap_addr, 0);
                slot.arg_table->setAddress(layer_row_meta_gpu, 1);
                slot.arg_table->setAddress(tok_meta_gpu, 2);
                slot.arg_table->setAddress(db.page_table_gpu, 3);
                slot.arg_table->setAddress(out_slot.k_tmp_gpu_address, 5);
                slot.arg_table->setAddress(out_slot.v_tmp_gpu_address, 6);
                slot.arg_table->setAddress(lb.k_plane_gpu, 7);
                slot.arg_table->setAddress(lb.v_plane_gpu, 8);
                const std::uint32_t kw_tg =
                    program.pipelines[lm.prep_kv_write_pipeline_id]
                        .threads_per_group;
                encoder->setComputePipelineState(
                    asset_->pipeline(lm.prep_kv_write_pipeline_id));
                encoder->dispatchThreadgroups(
                    MTL::Size::Make(lm.num_kv_heads, active_rows, 1),
                    MTL::Size::Make(kw_tg, 1, 1));
              }
            }
            break;
          }
          case DispatchStepKind::kAttentionCore: {
            const DecoderLayerProgramMeta& lm = dm.layers[step.layer_index];
            const DecoderLayerStaticBindings& lb = db.layers[step.layer_index];
            const std::uint32_t q_dim = lm.num_q_heads * lm.head_dim;
            const std::uint32_t kv_dim = lm.num_kv_heads * lm.head_dim;
            const std::uint32_t qkv_stride = lm.value_reuses_key_projection
                                                 ? (q_dim + kv_dim)
                                                 : (q_dim + 2U * kv_dim);
            const std::uint32_t k_off_qkv = q_dim;
            const std::uint32_t v_off_qkv =
                lm.value_reuses_key_projection ? q_dim : (q_dim + kv_dim);
            const MTL::GPUAddress layer_row_meta_gpu =
                row_meta_gpu +
                static_cast<std::uint64_t>(lb.pg_slot) *
                    static_cast<std::uint64_t>(db.max_sequences) *
                    sizeof(AttentionRowMeta);
            const bool use_split = is_decode &&
                                   lm.decode_split_pipeline_id != UINT32_MAX &&
                                   lm.decode_merge_pipeline_id != UINT32_MAX &&
                                   lm.max_split_kv_partitions > 1U &&
                                   lm.split_kv_min_context > 0U &&
                                   max_visible_len >= lm.split_kv_min_context &&
                                   num_rows <= lm.split_kv_max_active_rows;
            const std::uint32_t num_splits =
                use_split ? lm.max_split_kv_partitions : 1U;
            const std::uint32_t p_slice = next_params_slice++;
            const AttentionDispatchParams ap{
                .total_tokens = active_rows,
                .num_rows = num_rows,
                .qkv_stride = qkv_stride,
                .k_offset_in_qkv = k_off_qkv,
                .v_offset_in_qkv = v_off_qkv,
                .q_stride = q_dim,
                .out_stride = q_dim,
                .num_splits = num_splits,
                .scale = lm.attention_scale,
                .q_norm_eps = lm.q_norm_eps,
                .k_norm_eps = lm.k_norm_eps,
                .v_norm_eps = lm.v_norm_eps,
                .rope_theta = lm.rope_theta,
                .sliding_window = lm.sliding_window,
                .write_kv = lm.is_kv_producer ? 1U : 0U,
                .max_row_tokens = max_row_tokens,
                .k_page_stride_bytes = lb.k_page_stride_bytes,
                .k_row_stride_bytes = lb.k_row_stride_bytes,
                .v_page_stride_bytes = lb.v_page_stride_bytes,
                .v_row_stride_bytes = lb.v_row_stride_bytes,
            };
            std::memcpy(params_base + static_cast<std::size_t>(p_slice) *
                                          kParamsSliceBytes,
                        &ap, sizeof(ap));
            const MTL::GPUAddress ap_addr =
                stg_slot.params_gpu_address +
                static_cast<std::uint64_t>(p_slice) * kParamsSliceBytes;
            if (!is_decode) {
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(layer_row_meta_gpu, 1);
              slot.arg_table->setAddress(db.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(lb.k_plane_gpu, 5);
              slot.arg_table->setAddress(lb.v_plane_gpu, 6);
              slot.arg_table->setAddress(out_slot.secondary_gpu_address, 7);
              const std::uint32_t prefill_tg =
                  program.pipelines[lm.prefill_pipeline_id].threads_per_group;
              const std::uint32_t q_tiles =
                  (max_row_tokens + lm.prefill_tile_q - 1U) / lm.prefill_tile_q;
              encoder->setComputePipelineState(
                  asset_->pipeline(lm.prefill_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(q_tiles, lm.num_q_heads, num_rows),
                  MTL::Size::Make(prefill_tg, 1, 1));
            } else if (!use_split) {
              const std::uint32_t gqa_ratio = lm.num_q_heads / lm.num_kv_heads;
              const std::uint32_t q_groups_per_kv =
                  (gqa_ratio + lm.decode_queries_per_simd - 1U) /
                  lm.decode_queries_per_simd;
              const std::uint32_t total_q_groups =
                  lm.num_kv_heads * q_groups_per_kv;
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(layer_row_meta_gpu, 1);
              slot.arg_table->setAddress(db.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(lb.k_plane_gpu, 5);
              slot.arg_table->setAddress(lb.v_plane_gpu, 6);
              slot.arg_table->setAddress(out_slot.secondary_gpu_address, 7);
              const std::uint32_t dec_tg =
                  program.pipelines[lm.decode_single_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(lm.decode_single_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(total_q_groups, num_rows, 1),
                  MTL::Size::Make(dec_tg, 1, 1));
            } else {
              const std::uint32_t gqa_ratio = lm.num_q_heads / lm.num_kv_heads;
              const std::uint32_t q_groups_per_kv =
                  (gqa_ratio + lm.decode_queries_per_simd - 1U) /
                  lm.decode_queries_per_simd;
              const std::uint32_t total_q_groups =
                  lm.num_kv_heads * q_groups_per_kv;
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(layer_row_meta_gpu, 1);
              slot.arg_table->setAddress(db.page_table_gpu, 3);
              slot.arg_table->setAddress(out_slot.q_scratch_gpu_address, 4);
              slot.arg_table->setAddress(lb.k_plane_gpu, 5);
              slot.arg_table->setAddress(lb.v_plane_gpu, 6);
              slot.arg_table->setAddress(out_slot.split_ms_gpu_address, 7);
              slot.arg_table->setAddress(out_slot.split_v_gpu_address, 8);
              const std::uint32_t sp_tg =
                  program.pipelines[lm.decode_split_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(lm.decode_split_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(num_splits, total_q_groups, num_rows),
                  MTL::Size::Make(sp_tg, 1, 1));
              encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                                 MTL::StageDispatch,
                                                 MTL4::VisibilityOptionDevice);
              slot.arg_table->setAddress(ap_addr, 0);
              slot.arg_table->setAddress(layer_row_meta_gpu, 1);
              slot.arg_table->setAddress(out_slot.split_ms_gpu_address, 7);
              slot.arg_table->setAddress(out_slot.split_v_gpu_address, 8);
              slot.arg_table->setAddress(out_slot.secondary_gpu_address, 9);
              const std::uint32_t mg_tg =
                  program.pipelines[lm.decode_merge_pipeline_id]
                      .threads_per_group;
              encoder->setComputePipelineState(
                  asset_->pipeline(lm.decode_merge_pipeline_id));
              encoder->dispatchThreadgroups(
                  MTL::Size::Make(lm.num_q_heads, num_rows, 1),
                  MTL::Size::Make(mg_tg, 1, 1));
            }
            break;
          }
        }
        encoded_in_cur_cb = true;

#ifdef METALLM_DIAGNOSTICS
        if (do_diag_cap) {
          const bool produced_layer_out =
              (step.layer_index == cap_layer) &&
              ((step.kind == DispatchStepKind::kResidualAdd &&
                step.residual_slot == StepBufferSlot::kResidualB) ||
               (step.kind == DispatchStepKind::kFusedResidualRmsNorm &&
                step.residual_slot == StepBufferSlot::kResidualB) ||
               (step.kind == DispatchStepKind::kDenseLinear &&
                step.projection_role == detail::ProjectionRole::kDown &&
                step.add_residual));
          if (produced_layer_out) {
            const bool wrote_primary =
                (step.output_slot == StepBufferSlot::kPrimaryOut);
            emit_diag_copy(wrote_primary ? out_slot.primary_buffer
                                         : out_slot.residual_buffer,
                           wrote_primary ? out_slot.primary_offset
                                         : out_slot.residual_offset,
                           out_slot.diag_layer_out);
            if (step.kind == DispatchStepKind::kFusedResidualRmsNorm &&
                cap_layer + 1U < dm.layer_count) {
              emit_diag_copy(out_slot.norm_out_buffer, out_slot.norm_out_offset,
                             out_slot.diag_next_in_norm);
            }
          } else if (cap_layer + 1U < dm.layer_count &&
                     step.kind == DispatchStepKind::kRmsNorm &&
                     step.layer_index == cap_layer + 1U &&
                     step.input_slot == StepBufferSlot::kResidualA) {
            emit_diag_copy(out_slot.norm_out_buffer, out_slot.norm_out_offset,
                           out_slot.diag_next_in_norm);
          }
        }
#endif
      }

      encoder->endEncoding();
      cur_cb->endCommandBuffer();
      const std::uint32_t committed_cbs = cur_cb_group + 1U;
      slot.commit_options->addFeedbackHandler(slot.feedback_block);
      queue_->commit(slot.commit_cb_ptrs.data(), committed_cbs,
                     slot.commit_options.get());
    }
    return {};
  }

  void on_slot_feedback(std::uint32_t slot_idx,
                        MTL4::CommitFeedback* feedback) noexcept {
    METALLM_DIAG_PHASE(kCommitOrRollback);
    // Keep `MetalBatchExecutorCore` alive until after the final mutex unlock
    // and `drain_cv_.notify_all()` even if the completion callback drops the
    // last external handle.
    std::shared_ptr<const MetalBatchExecutorCore> core_guard;
    std::uint64_t submission_id = 0;
    std::uint32_t token_count = 0;
    std::uint32_t output_slot_idx = 0;
    std::uint32_t staging_slot_idx = 0;
    bool active_is_decode = false;
    bool active_tracks_phase = false;
    bool has_projected_turns = false;
    inference::BatchCompletion completion;
    {
      const std::scoped_lock lock(slot_mutex_);
      ++active_callbacks_;
      CommandSlot& slot = slots_[slot_idx];
      core_guard = std::move(slot.in_flight_core);
      submission_id = slot.submission_id;
      token_count = slot.token_count;
      output_slot_idx = slot.active_output_slot;
      staging_slot_idx = slot.active_staging_slot;
      active_is_decode = slot.active_is_decode;
      active_tracks_phase = slot.active_tracks_phase;
      has_projected_turns = slot.has_projected_turns;
      completion = std::move(slot.completion);
    }

    bool gpu_ok = false;
    {
      METALLM_DIAG_OWNER(kFramework);
      gpu_ok = (feedback != nullptr && feedback->error() == nullptr);
      if constexpr (kRecordBenchmarkGpuTime) {
        if (gpu_ok && last_gpu_us_ != nullptr) {
          const double start_s = feedback->GPUStartTime();
          const double end_s = feedback->GPUEndTime();
          const double gpu_us =
              (end_s > start_s) ? ((end_s - start_s) * 1e6) : -1.0;
          last_gpu_us_->store(gpu_us, std::memory_order_release);
        }
      }
    }

#ifdef METALLM_DIAGNOSTICS
    // Capture reads ONLY this submission's dedicated, physically disjoint
    // leased output slot while `output_slots_[output_slot_idx].in_use` stays
    // true.
    if (gpu_ok && capture_sink_.on_capture != nullptr) {
      const MetalDispatchProgram& program = asset_->program();
      const OutputSlot& out_slot = active_is_decode
                                       ? decode_output_slots_[output_slot_idx]
                                       : output_slots_[output_slot_idx];
      SegmentCaptureView view{};
      view.submission_id = submission_id;
      view.token_count = token_count;
      view.hidden_size = program.hidden_size;
      view.resolved_mode = program.resolved_mode;

      if (bindings_.has_embed_norm) {
        const std::size_t h_bytes =
            static_cast<std::size_t>(token_count) *
            static_cast<std::size_t>(program.hidden_size) * 2U;
        if (out_slot.residual_cpu_ptr != nullptr &&
            h_bytes <= out_slot.residual_capacity_bytes) {
          view.residual_bf16 = {out_slot.residual_cpu_ptr, h_bytes};
        }
        if (out_slot.norm_out_cpu_ptr != nullptr &&
            h_bytes <= out_slot.norm_out_capacity_bytes) {
          view.normalized_bf16 = {out_slot.norm_out_cpu_ptr, h_bytes};
        }
      }
      if (bindings_.has_primary_out) {
        view.primary_cols = program.primary_output_cols;
        view.primary_encoding = program.primary_output_encoding;
        const std::size_t p_bytes =
            static_cast<std::size_t>(token_count) *
            static_cast<std::size_t>(program.primary_output_cols) *
            static_cast<std::size_t>(
                elem_size_bytes(program.primary_output_encoding));
        if (out_slot.primary_cpu_ptr != nullptr &&
            p_bytes <= out_slot.primary_capacity_bytes) {
          view.primary_output = {out_slot.primary_cpu_ptr, p_bytes};
        }
      }
      if (bindings_.has_secondary_out) {
        view.secondary_cols = program.secondary_output_cols;
        view.secondary_encoding = program.secondary_output_encoding;
        const std::size_t s_bytes =
            static_cast<std::size_t>(token_count) *
            static_cast<std::size_t>(program.secondary_output_cols) *
            static_cast<std::size_t>(
                elem_size_bytes(program.secondary_output_encoding));
        if (out_slot.secondary_cpu_ptr != nullptr &&
            s_bytes <= out_slot.secondary_capacity_bytes) {
          view.secondary_output = {out_slot.secondary_cpu_ptr, s_bytes};
        }
      }
      if (bindings_.attn.enabled && out_slot.q_scratch_cpu_ptr != nullptr) {
        const std::uint32_t q_cols =
            program.attention.num_q_heads * program.attention.head_dim;
        view.prepared_q_cols = q_cols;
        const std::size_t q_bytes = static_cast<std::size_t>(token_count) *
                                    static_cast<std::size_t>(q_cols) * 2U;
        if (q_bytes <= out_slot.q_scratch_capacity_bytes) {
          view.prepared_q_bf16 = {out_slot.q_scratch_cpu_ptr, q_bytes};
        }
      }
      if (bindings_.decoder.enabled && bindings_.has_decoder_diag_capture &&
          program.decoder.diagnostic_capture_layer <
              program.decoder.layer_count) {
        view.decoder_capture_layer = program.decoder.diagnostic_capture_layer;
        const std::size_t h_bytes =
            static_cast<std::size_t>(token_count) *
            static_cast<std::size_t>(program.hidden_size) * 2U;
        auto bind_cap = [&](const typename OutputSlot::DiagCaptureBuf& buf,
                            std::span<const std::byte>& dst) {
          if (buf.cpu_ptr != nullptr && h_bytes <= buf.capacity_bytes) {
            dst = {buf.cpu_ptr, h_bytes};
          }
        };
        bind_cap(out_slot.diag_layer_in, view.decoder_layer_input_bf16);
        bind_cap(out_slot.diag_layer_in_norm,
                 view.decoder_layer_input_norm_bf16);
        bind_cap(out_slot.diag_layer_post_attn_res,
                 view.decoder_layer_post_attn_residual_bf16);
        bind_cap(out_slot.diag_layer_ffn_norm,
                 view.decoder_layer_ffn_norm_bf16);
        bind_cap(out_slot.diag_layer_out, view.decoder_layer_output_bf16);
        if (program.decoder.diagnostic_capture_layer + 1U <
            program.decoder.layer_count) {
          bind_cap(out_slot.diag_next_in_norm,
                   view.decoder_next_layer_input_norm_bf16);
        }
      }
      if (has_projected_turns &&
          token_count <= slots_[slot_idx].projected_turn_ids.size()) {
        view.projected_turn_ids = std::span<const std::uint64_t>(
            slots_[slot_idx].projected_turn_ids.data(), token_count);
      }
      capture_sink_.on_capture(capture_sink_.ctx, view);
    }
#else
    (void)submission_id;
    (void)token_count;
    (void)has_projected_turns;
#endif

    // Release the leased output & staging ranges AFTER GPU execution and
    // capture finish, BEFORE publishing `completion` so an immediate follow-up
    // reusing those leases never observes a spuriously busy range. When spare
    // command slots exist (`slots_.size() > max_in_flight_`), hold this
    // command slot until the final lock block after `complete()` so its Metal
    // command objects cannot be touched before this callback exits.
    const bool release_slot_after_complete =
        (slots_.size() > static_cast<std::size_t>(max_in_flight_));
    std::array<std::uint64_t, kMaxAttentionBatchRows> row_turns{};
    std::array<std::uint32_t, kMaxAttentionBatchRows> row_slots{};
    std::array<std::uint64_t, kMaxAttentionBatchRows> row_starts{};
    std::uint32_t row_count = 0;
    {
      const std::scoped_lock lock(slot_mutex_, shared_->mutex);
      CommandSlot& slot = slots_[slot_idx];
      for (std::uint32_t k = 0; k < slot.active_pt_slot_count; ++k) {
        const std::uint32_t pt_s = slot.active_pt_slots[k];
        if (pt_s < shared_->page_table_cache.size()) {
          shared_->page_table_cache[pt_s].in_use = false;
          if (!gpu_ok) {
            shared_->page_table_cache[pt_s].valid = false;
          }
        }
      }
      slot.active_pt_slot_count = 0;
      row_count = slot.row_count;
      for (std::uint32_t r = 0; r < row_count; ++r) {
        row_turns[r] = slot.row_turn_ids[r];
        row_slots[r] = slot.row_slot_indices[r];
        row_starts[r] = slot.row_start_positions[r];
      }
      slot.row_count = 0;
      slot.submission_id = 0;
      slot.token_count = 0;
      slot.has_projected_turns = false;
      slot.active_is_decode = false;
      slot.active_tracks_phase = false;
      if (!release_slot_after_complete) {
        slot.in_use = false;
      }
      if (active_is_decode) {
        shared_->decode_output_slot_in_use[output_slot_idx] = 0U;
        shared_->decode_staging_slot_in_use[staging_slot_idx] = 0U;
      } else {
        shared_->output_slot_in_use[output_slot_idx] = 0U;
        shared_->staging_slot_in_use[staging_slot_idx] = 0U;
      }
      if (shared_->total_in_flight > 0U) {
        --shared_->total_in_flight;
      }
      if (active_tracks_phase) {
        if (active_is_decode) {
          if (shared_->exec_decode_in_flight > 0U) {
            --shared_->exec_decode_in_flight;
          }
        } else if (shared_->exec_prefill_in_flight > 0U) {
          --shared_->exec_prefill_in_flight;
        }
      }
      if (in_flight_count_ > 0) {
        --in_flight_count_;
      }
    }

    if (completion) {
      const ActiveCallbackScope cb_scope(this);
      if (bindings_.attn.enabled || bindings_.decoder.enabled) {
        auto outs = completion.outcomes();
        const std::size_t n = std::min<std::size_t>(
            outs.size(), static_cast<std::size_t>(row_count));
        for (std::size_t r = 0; r < n; ++r) {
          outs[r].turn_id = row_turns[r];
          outs[r].slot_index = row_slots[r];
          outs[r].consumed_tokens = 0U;
          outs[r].state_confirmed = false;
          outs[r].produced_token = false;
          outs[r].sampled_token_id = 0U;
          outs[r].sampled_token_processed = false;
          outs[r].state_intact = true;
          outs[r].intact_checkpoint_position = row_starts[r];
          outs[r].has_error = !gpu_ok;
          outs[r].storage_generation = 0ULL;
          outs[r].owner_delta_count = 0U;
        }
      }
      if (gpu_ok) {
        if (stop_at_segment_boundary_) {
          completion.complete(inference::BatchCompletionStatus{
              .ok = false,
              .error_code = ErrorCode::kUnsupported,
              .retryability = Retryability::kPermanent,
              .detail = segment_boundary_detail(asset_->program().workload),
              .fallback_eligible = false,
          });
        } else {
          inference::BatchCompletionStatus ok_status;
          ok_status.ok = true;
          completion.complete(ok_status);
        }
      } else {
        completion.complete(inference::BatchCompletionStatus{
            .ok = false,
            .error_code = ErrorCode::kIo,
            .retryability = Retryability::kTransient,
            .detail = "Metal 4 command buffer execution failed",
            .fallback_eligible = false,
        });
      }
    }

    // Release any held command slot and notify under `slot_mutex_` so a caller
    // dropping the final executor handle immediately upon observing completion
    // cannot destroy `drain_cv_` before `notify_all()` returns. No member of
    // `this` is touched after `lock` unlocks; `core_guard` destroys `this` last
    // if the callback dropped the final external handle.
    {
      const std::scoped_lock lock(slot_mutex_);
      if (release_slot_after_complete) {
        slots_[slot_idx].in_use = false;
      }
      if (active_callbacks_ > 0) {
        --active_callbacks_;
      }
      drain_cv_.notify_all();
    }
  }

  std::shared_ptr<const runtime::PreparedModel> prepared_model_;
  std::shared_ptr<const PreparedMetalProgramAsset> asset_;
  std::shared_ptr<SharedMetalMutableState> shared_;
  OwnedMtl<MTL::Device> device_;
  OwnedMtl<MTL4::CommandQueue> queue_;
  OwnedMtl<MTL::ResidencySet> residency_set_;
  std::uint32_t max_in_flight_ = 1;
  bool allow_prefill_decode_overlap_ = false;
  StaticBindings bindings_;
  std::vector<BufferLookupEntry> buffer_lookup_;
  std::vector<HandoffInputSlot> handoff_slots_;

  mutable std::mutex slot_mutex_;
  mutable std::condition_variable drain_cv_;
  mutable std::vector<OutputSlot> output_slots_;
  mutable std::vector<StagingSlot> staging_slots_;
  mutable std::vector<OutputSlot> decode_output_slots_;
  mutable std::vector<StagingSlot> decode_staging_slots_;
  mutable std::vector<CommandSlot> slots_;
  mutable std::uint32_t next_slot_ = 0;
  mutable std::uint32_t in_flight_count_ = 0;
  mutable std::uint32_t active_callbacks_ = 0;
  bool shutting_down_ = false;
  bool resources_released_ = false;
  std::atomic<double>* last_gpu_us_ = nullptr;
  bool stop_at_segment_boundary_ = false;

#ifdef METALLM_DIAGNOSTICS
  SegmentCaptureSink capture_sink_{};
  mutable std::array<detail::BoundLeaseTraceEntry, 32> bound_lease_trace_{};
  mutable std::size_t bound_lease_trace_count_ = 0;
#endif
};

template <bool kRecordBenchmarkGpuTime>
class MetalBatchExecutorImpl final : public inference::BatchExecutor {
 public:
  using Core = MetalBatchExecutorCore<kRecordBenchmarkGpuTime>;
  using BufferLookupEntry = typename Core::BufferLookupEntry;
  using PageTableSlotCache = typename Core::PageTableSlotCache;
  using StaticBindings = typename Core::StaticBindings;
  using HandoffInputSlot = typename Core::HandoffInputSlot;
  using OutputSlot = typename Core::OutputSlot;
  using StagingSlot = typename Core::StagingSlot;
  using CommandSlot = typename Core::CommandSlot;
  using DecoderCowBufferBatch = typename Core::DecoderCowBufferBatch;

  explicit MetalBatchExecutorImpl(std::shared_ptr<Core> core) noexcept
      : core_(std::move(core)) {}

  ~MetalBatchExecutorImpl() override {
    if (core_) {
      core_->drain_on_handle_destroy();
      core_.reset();
    }
  }

  inference::BatchCapabilities capabilities() const override {
    return core_->capabilities();
  }

  Result<void> submit_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const override {
    return core_->submit_batch(submission, std::move(completion));
  }

#ifdef METALLM_DIAGNOSTICS
  std::vector<std::uint64_t> allocator_sizes() const {
    return core_->allocator_sizes();
  }

  std::vector<detail::BoundLeaseTraceEntry> bound_leases() const {
    return core_->bound_leases();
  }
#endif

 private:
  std::shared_ptr<Core> core_;
};

struct ExecutorCreateParams {
  bool scoped_attention = false;
  bool scoped_decoder = false;
  std::uint32_t max_in_flight = 0;
  std::uint32_t slot_count = 0;
  std::span<const std::byte> external_input_bf16;
  std::atomic<double>* last_gpu_us = nullptr;
#ifdef METALLM_DIAGNOSTICS
  SegmentCaptureSink capture_sink{};
#endif
};

ExecutorCreateParams executor_params(const MetalExecutorOptions& options) {
  ExecutorCreateParams params;
  params.max_in_flight = options.max_in_flight_submissions;
  params.slot_count = options.slot_count;
#ifdef METALLM_DIAGNOSTICS
  params.external_input_bf16 = options.external_input_bf16;
  params.capture_sink = options.capture_sink;
#endif
  return params;
}

template <typename Impl, typename CheckSliceFn>
Result<void> populate_attention_decode_slots(
    const runtime::PreparedModel::State& state, const AttentionProgramMeta& am,
    const typename Impl::StaticBindings& bindings,
    bool need_cpu_visible_outputs, CheckSliceFn&& check_and_record_slice,
    std::vector<typename Impl::BufferLookupEntry>& buffer_lookup,
    std::vector<typename Impl::OutputSlot>& decode_output_slots,
    std::vector<typename Impl::StagingSlot>& decode_staging_slots) {
  const auto planned_pairs =
      static_cast<std::uint32_t>(am.decode_primary_out_buffer_ids.size());
  const auto planned_slots =
      static_cast<std::uint32_t>(am.decode_params_buffer_ids.size());
  decode_output_slots.reserve(planned_pairs);
  for (std::uint32_t p = 0; p < planned_pairs; ++p) {
    const auto dec_slot_group = static_cast<std::int32_t>(planned_pairs + p);
    typename Impl::OutputSlot dout;
    if (bindings.has_embed_norm) {
      auto res_slice = resolve_scratch_slice(
          state, am.decode_residual_buffer_ids[p], need_cpu_visible_outputs,
          "decode_residual_hidden");
      if (!res_slice) return std::unexpected(res_slice.error());
      auto norm_slice = resolve_scratch_slice(
          state, am.decode_norm_out_buffer_ids[p], need_cpu_visible_outputs,
          "decode_layer0_input_norm");
      if (!norm_slice) return std::unexpected(norm_slice.error());
      if (auto ok = check_and_record_slice(
              *res_slice, "planned Metal decode residual overlaps",
              dec_slot_group);
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_and_record_slice(*norm_slice,
                                           "planned Metal decode norm overlaps",
                                           dec_slot_group);
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[res_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kResidual,
          .is_decode = true,
          .index = p,
          .arena_id = res_slice->arena_id,
          .offset = res_slice->offset,
          .size_bytes = res_slice->size_bytes,
      };
      buffer_lookup[norm_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kNormOut,
          .is_decode = true,
          .index = p,
          .arena_id = norm_slice->arena_id,
          .offset = norm_slice->offset,
          .size_bytes = norm_slice->size_bytes,
      };
      dout.residual_buffer_id = res_slice->buffer_id;
      dout.norm_out_buffer_id = norm_slice->buffer_id;
      dout.residual_gpu_address = res_slice->gpu_address;
      dout.norm_out_gpu_address = norm_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
      dout.residual_cpu_ptr = static_cast<const std::byte*>(res_slice->cpu_ptr);
      dout.residual_capacity_bytes = res_slice->size_bytes;
      dout.norm_out_cpu_ptr =
          static_cast<const std::byte*>(norm_slice->cpu_ptr);
      dout.norm_out_capacity_bytes = norm_slice->size_bytes;
#endif
    }

    auto pri_slice = resolve_scratch_slice(
        state, am.decode_primary_out_buffer_ids[p], need_cpu_visible_outputs,
        "decode_primary_output");
    if (!pri_slice) return std::unexpected(pri_slice.error());
    if (auto ok = check_and_record_slice(
            *pri_slice, "planned Metal decode primary output overlaps",
            dec_slot_group);
        !ok) {
      return std::unexpected(ok.error());
    }
    buffer_lookup[pri_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kPrimaryOut,
        .is_decode = true,
        .index = p,
        .arena_id = pri_slice->arena_id,
        .offset = pri_slice->offset,
        .size_bytes = pri_slice->size_bytes,
    };
    dout.primary_buffer_id = pri_slice->buffer_id;
    dout.primary_gpu_address = pri_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
    dout.primary_cpu_ptr = static_cast<const std::byte*>(pri_slice->cpu_ptr);
    dout.primary_capacity_bytes = pri_slice->size_bytes;
#endif

    auto sec_slice = resolve_scratch_slice(
        state, am.decode_attn_out_buffer_ids[p], need_cpu_visible_outputs,
        "decode_secondary_output");
    if (!sec_slice) return std::unexpected(sec_slice.error());
    if (auto ok = check_and_record_slice(
            *sec_slice, "planned Metal decode attention out overlaps",
            dec_slot_group);
        !ok) {
      return std::unexpected(ok.error());
    }
    buffer_lookup[sec_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kSecondaryOut,
        .is_decode = true,
        .index = p,
        .arena_id = sec_slice->arena_id,
        .offset = sec_slice->offset,
        .size_bytes = sec_slice->size_bytes,
    };
    dout.secondary_buffer_id = sec_slice->buffer_id;
    dout.secondary_gpu_address = sec_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
    dout.secondary_cpu_ptr = static_cast<const std::byte*>(sec_slice->cpu_ptr);
    dout.secondary_capacity_bytes = sec_slice->size_bytes;
#endif

    auto qkv_slice =
        resolve_scratch_slice(state, am.decode_qkv_scratch_buffer_ids[p], false,
                              "decode_attn_qkv_scratch");
    if (!qkv_slice) return std::unexpected(qkv_slice.error());
    if (auto ok = check_and_record_slice(
            *qkv_slice, "planned Metal decode QKV scratch overlaps",
            dec_slot_group);
        !ok) {
      return std::unexpected(ok.error());
    }
    buffer_lookup[qkv_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kAttnQkvScratch,
        .is_decode = true,
        .index = p,
        .arena_id = qkv_slice->arena_id,
        .offset = qkv_slice->offset,
        .size_bytes = qkv_slice->size_bytes,
    };
    dout.qkv_scratch_gpu_address = qkv_slice->gpu_address;

    auto q_slice = resolve_scratch_slice(
        state, am.decode_q_scratch_buffer_ids[p], need_cpu_visible_outputs,
        "decode_attn_q_scratch");
    if (!q_slice) return std::unexpected(q_slice.error());
    if (auto ok = check_and_record_slice(
            *q_slice, "planned Metal decode Q scratch overlaps",
            dec_slot_group);
        !ok) {
      return std::unexpected(ok.error());
    }
    buffer_lookup[q_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kAttnQScratch,
        .is_decode = true,
        .index = p,
        .arena_id = q_slice->arena_id,
        .offset = q_slice->offset,
        .size_bytes = q_slice->size_bytes,
    };
    dout.q_scratch_gpu_address = q_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
    dout.q_scratch_cpu_ptr = static_cast<const std::byte*>(q_slice->cpu_ptr);
    dout.q_scratch_capacity_bytes = q_slice->size_bytes;
#endif

    if (bindings.has_attn_standalone_tmp) {
      auto kt_slice = resolve_scratch_slice(
          state, am.decode_k_tmp_buffer_ids[p], false, "decode_attn_k_tmp");
      if (!kt_slice) return std::unexpected(kt_slice.error());
      if (auto ok = check_and_record_slice(
              *kt_slice, "planned Metal decode K tmp overlaps", dec_slot_group);
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[kt_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kAttnKTmp,
          .is_decode = true,
          .index = p,
          .arena_id = kt_slice->arena_id,
          .offset = kt_slice->offset,
          .size_bytes = kt_slice->size_bytes,
      };
      dout.k_tmp_gpu_address = kt_slice->gpu_address;

      auto vt_slice = resolve_scratch_slice(
          state, am.decode_v_tmp_buffer_ids[p], false, "decode_attn_v_tmp");
      if (!vt_slice) return std::unexpected(vt_slice.error());
      if (auto ok = check_and_record_slice(
              *vt_slice, "planned Metal decode V tmp overlaps", dec_slot_group);
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[vt_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kAttnVTmp,
          .is_decode = true,
          .index = p,
          .arena_id = vt_slice->arena_id,
          .offset = vt_slice->offset,
          .size_bytes = vt_slice->size_bytes,
      };
      dout.v_tmp_gpu_address = vt_slice->gpu_address;
    }

    if (bindings.has_attn_split_kv) {
      auto ms_slice = resolve_scratch_slice(state, am.split_ms_buffer_ids[p],
                                            false, "decode_attn_split_ms");
      if (!ms_slice) return std::unexpected(ms_slice.error());
      if (auto ok = check_and_record_slice(
              *ms_slice, "planned Metal decode split ms overlaps",
              dec_slot_group);
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[ms_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kAttnSplitMs,
          .is_decode = true,
          .index = p,
          .arena_id = ms_slice->arena_id,
          .offset = ms_slice->offset,
          .size_bytes = ms_slice->size_bytes,
      };
      dout.split_ms_gpu_address = ms_slice->gpu_address;

      auto sv_slice = resolve_scratch_slice(state, am.split_v_buffer_ids[p],
                                            false, "decode_attn_split_v");
      if (!sv_slice) return std::unexpected(sv_slice.error());
      if (auto ok = check_and_record_slice(
              *sv_slice, "planned Metal decode split V overlaps",
              dec_slot_group);
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[sv_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kAttnSplitV,
          .is_decode = true,
          .index = p,
          .arena_id = sv_slice->arena_id,
          .offset = sv_slice->offset,
          .size_bytes = sv_slice->size_bytes,
      };
      dout.split_v_gpu_address = sv_slice->gpu_address;
    }
    decode_output_slots.push_back(dout);
  }

  decode_staging_slots.reserve(planned_slots);
  for (std::uint32_t s = 0; s < planned_slots; ++s) {
    auto p_slice = resolve_scratch_slice(state, am.decode_params_buffer_ids[s],
                                         true, "decode_dispatch_params");
    if (!p_slice) return std::unexpected(p_slice.error());
    auto t_slice = resolve_scratch_slice(
        state, am.decode_token_ids_buffer_ids[s], true, "decode_token_ids");
    if (!t_slice) return std::unexpected(t_slice.error());
    auto am_slice =
        resolve_scratch_slice(state, am.decode_attn_meta_buffer_ids[s], true,
                              "decode_attn_meta_staging");
    if (!am_slice) return std::unexpected(am_slice.error());
    if (auto ok = check_and_record_slice(
            *p_slice, "planned Metal decode params staging overlaps");
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = check_and_record_slice(
            *t_slice, "planned Metal decode token-ID staging overlaps");
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = check_and_record_slice(
            *am_slice, "planned Metal decode metadata staging overlaps");
        !ok) {
      return std::unexpected(ok.error());
    }
    buffer_lookup[p_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kParams,
        .is_decode = true,
        .index = s,
        .arena_id = p_slice->arena_id,
        .offset = p_slice->offset,
        .size_bytes = p_slice->size_bytes,
    };
    buffer_lookup[t_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kTokenIds,
        .is_decode = true,
        .index = s,
        .arena_id = t_slice->arena_id,
        .offset = t_slice->offset,
        .size_bytes = t_slice->size_bytes,
    };
    buffer_lookup[am_slice->buffer_id] = {
        .kind = Impl::BufferLookupEntry::Kind::kAttnMeta,
        .is_decode = true,
        .index = s,
        .arena_id = am_slice->arena_id,
        .offset = am_slice->offset,
        .size_bytes = am_slice->size_bytes,
    };

    typename Impl::StagingSlot dstg;
    dstg.params_buffer_id = p_slice->buffer_id;
    dstg.token_ids_buffer_id = t_slice->buffer_id;
    dstg.attn_meta_buffer_id = am_slice->buffer_id;
    dstg.params_gpu_address = p_slice->gpu_address;
    dstg.token_ids_gpu_address = t_slice->gpu_address;
    dstg.attn_meta_gpu_address = am_slice->gpu_address;
    dstg.params_cpu_ptr = p_slice->cpu_ptr;
    dstg.token_ids_cpu_ptr = t_slice->cpu_ptr;
    dstg.attn_meta_cpu_ptr = am_slice->cpu_ptr;

    if (bindings.has_gathered_input) {
      auto g_slice =
          resolve_scratch_slice(state, am.decode_gathered_input_buffer_ids[s],
                                false, "decode_gathered_input");
      if (!g_slice) return std::unexpected(g_slice.error());
      if (auto ok = check_and_record_slice(
              *g_slice, "planned Metal decode gather scratch overlaps");
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[g_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kGatheredInput,
          .is_decode = true,
          .index = s,
          .arena_id = g_slice->arena_id,
          .offset = g_slice->offset,
          .size_bytes = g_slice->size_bytes,
      };
      dstg.gathered_input_buffer_id = g_slice->buffer_id;
      dstg.gathered_input_buffer = g_slice->buffer;
      dstg.gathered_input_offset = g_slice->offset;
      dstg.gathered_input_gpu_address = g_slice->gpu_address;
    }
    decode_staging_slots.push_back(dstg);
  }
  return {};
}

template <typename Impl, typename CheckSliceFn>
Result<void> populate_decoder_phase_slots(
    const runtime::PreparedModel::State& state,
    const MetalDispatchProgram& program, const ProgramDispatchCapacities& cap,
    const typename Impl::StaticBindings& bindings, bool is_decode,
    std::int32_t slot_group_base, bool need_cpu_visible_outputs,
    CheckSliceFn&& check_and_record_slice,
    std::vector<typename Impl::BufferLookupEntry>& buffer_lookup,
    std::vector<typename Impl::OutputSlot>& out_slots,
    std::vector<typename Impl::StagingSlot>& stg_slots) {
  const DecoderProgramMeta& dm = program.decoder;
  const std::uint32_t planned_pairs = program.max_in_flight_submissions;
  const std::uint32_t planned_slots =
      static_cast<std::uint32_t>(program.params_buffer_ids.size());

  const auto& res_a_ids =
      is_decode ? dm.decode_residual_a_buffer_ids : program.residual_buffer_ids;
  const auto& res_b_ids =
      is_decode ? dm.decode_residual_b_buffer_ids : dm.residual_b_buffer_ids;
  const auto& norm_ids =
      is_decode ? dm.decode_norm_out_buffer_ids : program.norm_out_buffer_ids;
  const auto& pri_ids = is_decode ? dm.decode_primary_out_buffer_ids
                                  : program.primary_out_buffer_ids;
  const auto& qkv_ids =
      is_decode ? dm.decode_qkv_scratch_buffer_ids : dm.qkv_scratch_buffer_ids;
  const auto& q_ids =
      is_decode ? dm.decode_q_scratch_buffer_ids : dm.q_scratch_buffer_ids;
  const auto& kt_ids =
      is_decode ? dm.decode_k_tmp_buffer_ids : dm.k_tmp_buffer_ids;
  const auto& vt_ids =
      is_decode ? dm.decode_v_tmp_buffer_ids : dm.v_tmp_buffer_ids;
  const auto& aout_ids =
      is_decode ? dm.decode_attn_out_buffer_ids : dm.attn_out_buffer_ids;
  const auto& abr_ids = is_decode ? dm.decode_attn_branch_out_buffer_ids
                                  : dm.attn_branch_out_buffer_ids;
  const auto& gu_ids = is_decode ? dm.decode_gate_up_scratch_buffer_ids
                                 : dm.gate_up_scratch_buffer_ids;
  const auto& fact_ids = is_decode ? dm.decode_ffn_act_scratch_buffer_ids
                                   : dm.ffn_act_scratch_buffer_ids;
  const auto& fbr_ids = is_decode ? dm.decode_ffn_branch_out_buffer_ids
                                  : dm.ffn_branch_out_buffer_ids;
  const auto& par_ids =
      is_decode ? dm.decode_params_buffer_ids : program.params_buffer_ids;
  const auto& tok_ids =
      is_decode ? dm.decode_token_ids_buffer_ids : program.token_ids_buffer_ids;
  const auto& ameta_ids =
      is_decode ? dm.decode_attn_meta_buffer_ids : dm.attn_meta_buffer_ids;

  struct RecordSliceReq {
    std::uint32_t buf_id = 0;
    typename Impl::BufferLookupEntry::Kind kind{};
    std::uint32_t slot_idx = 0;
    std::int32_t slot_group = -1;
    bool req_cpu = false;
    const char* label = "";
  };
  auto record = [&](const RecordSliceReq& r) -> Result<ResolvedBufferSlice> {
    auto sl = resolve_scratch_slice(state, r.buf_id, r.req_cpu, r.label);
    if (!sl) return std::unexpected(sl.error());
    if (auto ok = check_and_record_slice(
            *sl, "planned Metal decoder buffer overlaps physically",
            r.slot_group);
        !ok) {
      return std::unexpected(ok.error());
    }
    buffer_lookup[sl->buffer_id] = {
        .kind = r.kind,
        .is_decode = is_decode,
        .index = r.slot_idx,
        .arena_id = sl->arena_id,
        .offset = sl->offset,
        .size_bytes = sl->size_bytes,
    };
    return *sl;
  };

  out_slots.reserve(planned_pairs);
  for (std::uint32_t p = 0; p < planned_pairs; ++p) {
    const std::int32_t sg = slot_group_base + static_cast<std::int32_t>(p);
    typename Impl::OutputSlot out;

    auto ra = record({res_a_ids[p], Impl::BufferLookupEntry::Kind::kResidual, p,
                      sg, false, "dec_residual_a"});
    if (!ra) return std::unexpected(ra.error());
    auto rb = record({res_b_ids[p], Impl::BufferLookupEntry::Kind::kResidualB,
                      p, sg, false, "dec_residual_b"});
    if (!rb) return std::unexpected(rb.error());
    auto nb = record({norm_ids[p], Impl::BufferLookupEntry::Kind::kNormOut, p,
                      sg, false, "dec_norm_out"});
    if (!nb) return std::unexpected(nb.error());
    auto qkv =
        record({qkv_ids[p], Impl::BufferLookupEntry::Kind::kAttnQkvScratch, p,
                sg, false, "dec_qkv_scratch"});
    if (!qkv) return std::unexpected(qkv.error());
    auto qb = record({q_ids[p], Impl::BufferLookupEntry::Kind::kAttnQScratch, p,
                      sg, false, "dec_q_scratch"});
    if (!qb) return std::unexpected(qb.error());
    auto aout =
        record({aout_ids[p], Impl::BufferLookupEntry::Kind::kSecondaryOut, p,
                sg, false, "dec_attn_out"});
    if (!aout) return std::unexpected(aout.error());
    auto fact =
        record({fact_ids[p], Impl::BufferLookupEntry::Kind::kFfnActScratch, p,
                sg, false, "dec_ffn_act"});
    if (!fact) return std::unexpected(fact.error());

    out.residual_buffer_id = ra->buffer_id;
    out.norm_out_buffer_id = nb->buffer_id;
    out.secondary_buffer_id = aout->buffer_id;
    out.residual_gpu_address = ra->gpu_address;
    out.residual_b_gpu_address = rb->gpu_address;
    out.norm_out_gpu_address = nb->gpu_address;
    out.qkv_scratch_gpu_address = qkv->gpu_address;
    out.q_scratch_gpu_address = qb->gpu_address;
    out.secondary_gpu_address = aout->gpu_address;
    out.ffn_act_scratch_gpu_address = fact->gpu_address;
#ifdef METALLM_DIAGNOSTICS
    out.residual_buffer = ra->buffer;
    out.residual_offset = ra->offset;
    out.residual_b_buffer = rb->buffer;
    out.residual_b_offset = rb->offset;
    out.norm_out_buffer = nb->buffer;
    out.norm_out_offset = nb->offset;
    out.residual_cpu_ptr = static_cast<const std::byte*>(ra->cpu_ptr);
    out.residual_capacity_bytes = ra->size_bytes;
    out.norm_out_cpu_ptr = static_cast<const std::byte*>(nb->cpu_ptr);
    out.norm_out_capacity_bytes = nb->size_bytes;
#endif

    if (dm.separate_primary_output_buffer) {
      auto pri = record({pri_ids[p], Impl::BufferLookupEntry::Kind::kPrimaryOut,
                         p, sg, need_cpu_visible_outputs, "dec_primary_out"});
      if (!pri) return std::unexpected(pri.error());
      out.primary_buffer_id = pri->buffer_id;
      out.primary_gpu_address = pri->gpu_address;
#ifdef METALLM_DIAGNOSTICS
      out.primary_buffer = pri->buffer;
      out.primary_offset = pri->offset;
      out.primary_cpu_ptr = static_cast<const std::byte*>(pri->cpu_ptr);
      out.primary_capacity_bytes = pri->size_bytes;
#endif
    } else {
      out.primary_buffer_id = ra->buffer_id;
      out.primary_gpu_address = ra->gpu_address;
#ifdef METALLM_DIAGNOSTICS
      out.primary_buffer = ra->buffer;
      out.primary_offset = ra->offset;
      out.primary_cpu_ptr = static_cast<const std::byte*>(ra->cpu_ptr);
      out.primary_capacity_bytes = ra->size_bytes;
#endif
    }

    if (bindings.has_attn_standalone_tmp) {
      auto kt = record({kt_ids[p], Impl::BufferLookupEntry::Kind::kAttnKTmp, p,
                        sg, false, "dec_k_tmp"});
      if (!kt) return std::unexpected(kt.error());
      auto vt = record({vt_ids[p], Impl::BufferLookupEntry::Kind::kAttnVTmp, p,
                        sg, false, "dec_v_tmp"});
      if (!vt) return std::unexpected(vt.error());
      out.k_tmp_gpu_address = kt->gpu_address;
      out.v_tmp_gpu_address = vt->gpu_address;
    }
    if (bindings.has_decoder_branch_scratch) {
      auto ab =
          record({abr_ids[p], Impl::BufferLookupEntry::Kind::kAttnBranchOut, p,
                  sg, false, "dec_attn_branch"});
      if (!ab) return std::unexpected(ab.error());
      auto fb =
          record({fbr_ids[p], Impl::BufferLookupEntry::Kind::kFfnBranchOut, p,
                  sg, false, "dec_ffn_branch"});
      if (!fb) return std::unexpected(fb.error());
      out.attn_branch_out_gpu_address = ab->gpu_address;
      out.ffn_branch_out_gpu_address = fb->gpu_address;
    }
    if (bindings.has_decoder_gate_up_scratch) {
      auto gu =
          record({gu_ids[p], Impl::BufferLookupEntry::Kind::kGateUpScratch, p,
                  sg, false, "dec_gate_up"});
      if (!gu) return std::unexpected(gu.error());
      out.gate_up_scratch_gpu_address = gu->gpu_address;
    }
    if (is_decode && bindings.has_attn_split_kv) {
      auto sms = record({dm.split_ms_buffer_ids[p],
                         Impl::BufferLookupEntry::Kind::kAttnSplitMs, p, sg,
                         false, "dec_split_ms"});
      if (!sms) return std::unexpected(sms.error());
      auto sv = record({dm.split_v_buffer_ids[p],
                        Impl::BufferLookupEntry::Kind::kAttnSplitV, p, sg,
                        false, "dec_split_v"});
      if (!sv) return std::unexpected(sv.error());
      out.split_ms_gpu_address = sms->gpu_address;
      out.split_v_gpu_address = sv->gpu_address;
    }
    if (bindings.has_decoder_diag_capture) {
      const auto& d0_ids = is_decode ? dm.decode_diag_layer_in_buffer_ids
                                     : dm.diag_layer_in_buffer_ids;
      const auto& d1_ids = is_decode ? dm.decode_diag_layer_in_norm_buffer_ids
                                     : dm.diag_layer_in_norm_buffer_ids;
      const auto& d2_ids = is_decode
                               ? dm.decode_diag_layer_post_attn_res_buffer_ids
                               : dm.diag_layer_post_attn_res_buffer_ids;
      const auto& d3_ids = is_decode ? dm.decode_diag_layer_ffn_norm_buffer_ids
                                     : dm.diag_layer_ffn_norm_buffer_ids;
      const auto& d4_ids = is_decode ? dm.decode_diag_layer_out_buffer_ids
                                     : dm.diag_layer_out_buffer_ids;
      const auto& d5_ids = is_decode ? dm.decode_diag_next_in_norm_buffer_ids
                                     : dm.diag_next_in_norm_buffer_ids;
      auto s0 = record({d0_ids[p], Impl::BufferLookupEntry::Kind::kDiagLayerIn,
                        p, sg, true, "dec_diag_in"});
      if (!s0) return std::unexpected(s0.error());
      auto s1 =
          record({d1_ids[p], Impl::BufferLookupEntry::Kind::kDiagLayerInNorm, p,
                  sg, true, "dec_diag_in_norm"});
      if (!s1) return std::unexpected(s1.error());
      auto s2 = record({d2_ids[p],
                        Impl::BufferLookupEntry::Kind::kDiagLayerPostAttnRes, p,
                        sg, true, "dec_diag_post_attn"});
      if (!s2) return std::unexpected(s2.error());
      auto s3 =
          record({d3_ids[p], Impl::BufferLookupEntry::Kind::kDiagLayerFfnNorm,
                  p, sg, true, "dec_diag_ffn_norm"});
      if (!s3) return std::unexpected(s3.error());
      auto s4 = record({d4_ids[p], Impl::BufferLookupEntry::Kind::kDiagLayerOut,
                        p, sg, true, "dec_diag_out"});
      if (!s4) return std::unexpected(s4.error());
      auto s5 =
          record({d5_ids[p], Impl::BufferLookupEntry::Kind::kDiagNextInNorm, p,
                  sg, true, "dec_diag_next_norm"});
      if (!s5) return std::unexpected(s5.error());
#ifdef METALLM_DIAGNOSTICS
      auto fill_cap = [](const ResolvedBufferSlice& sl,
                         typename Impl::OutputSlot::DiagCaptureBuf& dst) {
        dst.buffer = sl.buffer;
        dst.offset = sl.offset;
        dst.cpu_ptr = static_cast<const std::byte*>(sl.cpu_ptr);
        dst.capacity_bytes = sl.size_bytes;
      };
      fill_cap(*s0, out.diag_layer_in);
      fill_cap(*s1, out.diag_layer_in_norm);
      fill_cap(*s2, out.diag_layer_post_attn_res);
      fill_cap(*s3, out.diag_layer_ffn_norm);
      fill_cap(*s4, out.diag_layer_out);
      fill_cap(*s5, out.diag_next_in_norm);
#endif
    }
    out_slots.push_back(out);
  }

  const std::uint64_t required_attn_meta_bytes =
      bindings.decoder.row_meta_bytes +
      (is_decode ? bindings.decoder.decode_tok_meta_bytes
                 : bindings.decoder.tok_meta_bytes) +
      cap.cow_meta_bytes;
  stg_slots.reserve(planned_slots);
  for (std::uint32_t s = 0; s < planned_slots; ++s) {
    auto ps = record({par_ids[s], Impl::BufferLookupEntry::Kind::kParams, s, -1,
                      true, "dec_params"});
    if (!ps) return std::unexpected(ps.error());
    auto ts = record({tok_ids[s], Impl::BufferLookupEntry::Kind::kTokenIds, s,
                      -1, true, "dec_token_ids"});
    if (!ts) return std::unexpected(ts.error());
    auto ms = record({ameta_ids[s], Impl::BufferLookupEntry::Kind::kAttnMeta, s,
                      -1, true, "dec_attn_meta"});
    if (!ms) return std::unexpected(ms.error());
    if (ps->size_bytes < cap.params_buffer_bytes ||
        ms->size_bytes < required_attn_meta_bytes) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "prepared Metal decoder staging metadata placement is undersized");
    }
    typename Impl::StagingSlot stg;
    stg.params_buffer_id = ps->buffer_id;
    stg.token_ids_buffer_id = ts->buffer_id;
    stg.attn_meta_buffer_id = ms->buffer_id;
    stg.params_gpu_address = ps->gpu_address;
    stg.token_ids_gpu_address = ts->gpu_address;
    stg.attn_meta_gpu_address = ms->gpu_address;
    stg.params_cpu_ptr = ps->cpu_ptr;
    stg.token_ids_cpu_ptr = ts->cpu_ptr;
    stg.attn_meta_cpu_ptr = ms->cpu_ptr;
    stg_slots.push_back(stg);
  }
  return {};
}

template <typename Impl>
Result<void> validate_and_bind_decoder_program(
    const runtime::PreparedModel::State& state,
    const PreparedMetalProgramAsset& asset, const MetalDispatchProgram& program,
    const ProgramDispatchCapacities& cap,
    typename Impl::StaticBindings& bindings) {
  const DecoderProgramMeta& dm = program.decoder;
  if (asset.pipeline(dm.cow_copy_pipeline_id) == nullptr) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "bound Metal 4 decoder program missing CoW copy pipeline state");
  }
  for (const DecoderLayerProgramMeta& lm : dm.layers) {
    if (asset.pipeline(lm.prefill_pipeline_id) == nullptr ||
        asset.pipeline(lm.decode_single_pipeline_id) == nullptr) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 decoder layer missing attention pipeline state");
    }
    if (lm.prep_fused_pipeline_id != UINT32_MAX) {
      if (asset.pipeline(lm.prep_fused_pipeline_id) == nullptr) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "bound Metal 4 decoder layer missing fused prep pipeline state");
      }
    } else {
      if (asset.pipeline(lm.prep_norm_pipeline_id) == nullptr ||
          (lm.rope_dim > 0U &&
           asset.pipeline(lm.prep_rope_pipeline_id) == nullptr) ||
          (lm.is_kv_producer &&
           asset.pipeline(lm.prep_kv_write_pipeline_id) == nullptr)) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "bound Metal 4 decoder layer missing standalone prep pipeline");
      }
    }
    if ((lm.decode_split_pipeline_id != UINT32_MAX &&
         asset.pipeline(lm.decode_split_pipeline_id) == nullptr) ||
        (lm.decode_merge_pipeline_id != UINT32_MAX &&
         asset.pipeline(lm.decode_merge_pipeline_id) == nullptr)) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 decoder layer missing split-KV pipeline state");
    }
  }

  auto& db = bindings.decoder;
  db.enabled = true;
  db.command_buffers_per_slot = cap.command_buffers_per_slot;
  db.max_sequences = dm.max_sequences;
  db.max_pages_per_seq = dm.max_pages_per_seq;
  db.max_cow_copies = cap.max_cow_copies;
  db.cow_copy_stride_bytes =
      ((64ULL + static_cast<std::uint64_t>(cap.cow_planes_per_copy) * 48ULL) +
       255ULL) &
      ~255ULL;
  db.layers.resize(dm.layer_count);

  const std::uint32_t gpu_enc =
      (dm.kv_encoding == Encoding::kF16) ? kAttnKvEncF16 : 2U;

  for (std::uint32_t l = 0; l < dm.layer_count; ++l) {
    const DecoderLayerProgramMeta& lm = dm.layers[l];
    const runtime::PreparedCachePlane* k_plane = nullptr;
    const runtime::PreparedCachePlane* v_plane = nullptr;
    for (const runtime::PreparedCachePlane& plane : state.cache_planes) {
      if (plane.owner_id != lm.kv_owner_id) continue;
      if (plane.kind == runtime::CachePlaneKind::kKey) k_plane = &plane;
      if (plane.kind == runtime::CachePlaneKind::kValue) v_plane = &plane;
    }
    if (k_plane == nullptr || v_plane == nullptr ||
        k_plane->buffer >= state.buffers.size() ||
        v_plane->buffer >= state.buffers.size() ||
        state.buffers[k_plane->buffer] == nullptr ||
        state.buffers[v_plane->buffer] == nullptr ||
        k_plane->physical_group_id != v_plane->physical_group_id) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "prepared model is missing valid K/V cache planes for decoder "
          "layer " +
              std::to_string(l));
    }
    std::uint32_t pg_slot = UINT32_MAX;
    for (std::uint32_t g = 0; g < db.physical_group_ids.size(); ++g) {
      if (db.physical_group_ids[g] == k_plane->physical_group_id) {
        pg_slot = g;
        break;
      }
    }
    if (pg_slot == UINT32_MAX) {
      pg_slot = static_cast<std::uint32_t>(db.physical_group_ids.size());
      db.physical_group_ids.push_back(k_plane->physical_group_id);
      db.pg_max_pages.push_back(
          std::min(k_plane->page_or_slot_count, v_plane->page_or_slot_count));
    } else {
      db.pg_max_pages[pg_slot] = std::min(
          db.pg_max_pages[pg_slot],
          std::min(k_plane->page_or_slot_count, v_plane->page_or_slot_count));
    }

    auto& lb = db.layers[l];
    lb.physical_group_id = k_plane->physical_group_id;
    lb.pg_slot = pg_slot;
    MTL::Buffer* k_buf = state.buffers[k_plane->buffer];
    MTL::Buffer* v_buf = state.buffers[v_plane->buffer];
    lb.k_plane_gpu = k_buf->gpuAddress() + k_plane->base_offset;
    lb.v_plane_gpu = v_buf->gpuAddress() + v_plane->base_offset;
    lb.k_page_stride_bytes = k_plane->page_or_slot_stride_bytes;
    lb.k_row_stride_bytes = k_plane->row_stride_bytes;
    lb.v_page_stride_bytes = v_plane->page_or_slot_stride_bytes;
    lb.v_row_stride_bytes = v_plane->row_stride_bytes;
    lb.k_page_count = k_plane->page_or_slot_count;
    lb.v_page_count = v_plane->page_or_slot_count;

    auto in_nw = resolve_weight_slice(state, lm.input_norm_binding_index,
                                      "decoder_input_norm");
    if (!in_nw) return std::unexpected(in_nw.error());
    auto ffn_nw = resolve_weight_slice(state, lm.ffn_norm_binding_index,
                                       "decoder_ffn_norm");
    if (!ffn_nw) return std::unexpected(ffn_nw.error());
    lb.input_norm_weight_gpu = in_nw->gpu_address;
    lb.ffn_norm_weight_gpu = ffn_nw->gpu_address;

    if (lm.q_norm_kind == kAttnNormRms) {
      auto qn = resolve_weight_slice(state, lm.q_norm_binding_index,
                                     "decoder_q_head_norm");
      if (!qn) return std::unexpected(qn.error());
      lb.q_norm_weight_gpu = qn->gpu_address;
    }
    if (lm.k_norm_kind == kAttnNormRms) {
      auto kn = resolve_weight_slice(state, lm.k_norm_binding_index,
                                     "decoder_k_head_norm");
      if (!kn) return std::unexpected(kn.error());
      lb.k_norm_weight_gpu = kn->gpu_address;
    }

    if (lm.is_kv_producer) {
      auto append_cow_plane = [&](const runtime::PreparedCachePlane& pl,
                                  MTL::Buffer* buf) {
        typename Impl::DecoderCowBufferBatch* batch = nullptr;
        for (auto& existing : db.cow_batches) {
          if (existing.physical_group_id == pl.physical_group_id &&
              existing.buffer_index == pl.buffer) {
            batch = &existing;
            break;
          }
        }
        if (batch == nullptr) {
          db.cow_batches.push_back(typename Impl::DecoderCowBufferBatch{
              .physical_group_id = pl.physical_group_id,
              .buffer_index = pl.buffer,
              .pool_gpu = buf->gpuAddress(),
              .max_page_count = pl.page_or_slot_count,
              .max_row_stride_bytes = pl.row_stride_bytes,
              .planes = {},
          });
          batch = &db.cow_batches.back();
        } else {
          batch->max_page_count =
              std::min(batch->max_page_count, pl.page_or_slot_count);
          batch->max_row_stride_bytes =
              std::max(batch->max_row_stride_bytes, pl.row_stride_bytes);
        }
        batch->planes.push_back(CowPlaneGpuDesc{
            .base_offset_bytes = pl.base_offset,
            .page_or_slot_stride_bytes = pl.page_or_slot_stride_bytes,
            .row_stride_bytes = pl.row_stride_bytes,
            .staging_offset_bytes = 0,
            .logical_page_tokens = dm.page_tokens,
            .token_to_row_divisor = 1,
            .rows_per_page = dm.page_tokens,
            .dst_encoding = gpu_enc,
        });
      };
      append_cow_plane(*k_plane, k_buf);
      append_cow_plane(*v_plane, v_buf);
    }
  }
  db.physical_group_count =
      static_cast<std::uint32_t>(db.physical_group_ids.size());
  if (db.physical_group_count == 0U ||
      db.physical_group_count > dm.physical_group_count) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "prepared model decoder physical_group_count exceeds planned capacity");
  }
  const auto rm = internal::align_up(
      static_cast<std::uint64_t>(dm.max_sequences) *
          static_cast<std::uint64_t>(dm.physical_group_count) *
          sizeof(AttentionRowMeta),
      256ULL);
  const auto tm =
      internal::align_up(static_cast<std::uint64_t>(program.max_batch_tokens) *
                             sizeof(AttentionTokenMeta),
                         256ULL);
  const auto dtm =
      internal::align_up(static_cast<std::uint64_t>(dm.max_decode_tokens) *
                             sizeof(AttentionTokenMeta),
                         256ULL);
  if (!rm || !tm || !dtm) {
    return internal::fail(Stage::kPreparation, ErrorCode::kLimitExceeded,
                          "decoder attention metadata size overflow");
  }
  for (const std::uint32_t pg_id : db.physical_group_ids) {
    std::uint64_t required_meta = 0ULL;
    for (const auto& batch : db.cow_batches) {
      if (batch.physical_group_id != pg_id || batch.planes.empty()) {
        continue;
      }
      required_meta += 64ULL + static_cast<std::uint64_t>(batch.planes.size()) *
                                   sizeof(CowPlaneGpuDesc);
    }
    if (required_meta > db.cow_copy_stride_bytes) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "decoder CoW metadata stride does not cover all physical group "
          "buffer batches");
    }
  }
  db.row_meta_bytes = *rm;
  db.tok_meta_bytes = *tm;
  db.decode_tok_meta_bytes = *dtm;
  return {};
}

struct PlannedSlotCounts {
  std::uint32_t pairs = 0;
  std::uint32_t slots = 0;
};

Result<void> validate_decoder_program_shape(const DecoderProgramMeta& dm,
                                            PlannedSlotCounts planned) {
  const std::uint32_t planned_pairs = planned.pairs;
  const std::uint32_t planned_slots = planned.slots;
  const bool has_standalone_tmp = !dm.k_tmp_buffer_ids.empty();
  const bool has_branch_bufs = !dm.attn_branch_out_buffer_ids.empty();
  const bool has_gu_bufs = !dm.gate_up_scratch_buffer_ids.empty();
  const bool has_split_bufs = !dm.split_ms_buffer_ids.empty();
  const bool has_diag_bufs = !dm.diag_layer_in_buffer_ids.empty();
  if (dm.layer_count == 0U || dm.layers.size() != dm.layer_count ||
      dm.residual_b_buffer_ids.size() != planned_pairs ||
      dm.qkv_scratch_buffer_ids.size() != planned_pairs ||
      dm.q_scratch_buffer_ids.size() != planned_pairs ||
      dm.attn_out_buffer_ids.size() != planned_pairs ||
      dm.ffn_act_scratch_buffer_ids.size() != planned_pairs ||
      dm.attn_meta_buffer_ids.size() != planned_slots ||
      dm.decode_residual_a_buffer_ids.size() != planned_pairs ||
      dm.decode_residual_b_buffer_ids.size() != planned_pairs ||
      dm.decode_norm_out_buffer_ids.size() != planned_pairs ||
      dm.decode_primary_out_buffer_ids.size() != planned_pairs ||
      dm.decode_qkv_scratch_buffer_ids.size() != planned_pairs ||
      dm.decode_q_scratch_buffer_ids.size() != planned_pairs ||
      dm.decode_attn_out_buffer_ids.size() != planned_pairs ||
      dm.decode_ffn_act_scratch_buffer_ids.size() != planned_pairs ||
      dm.decode_params_buffer_ids.size() != planned_slots ||
      dm.decode_token_ids_buffer_ids.size() != planned_slots ||
      dm.decode_attn_meta_buffer_ids.size() != planned_slots ||
      dm.page_table_buffer_id == 0U || dm.max_sequences == 0U ||
      dm.max_decode_tokens == 0U || dm.max_pages_per_seq == 0U ||
      dm.page_tokens == 0U || dm.physical_group_count == 0U ||
      (has_standalone_tmp &&
       (dm.k_tmp_buffer_ids.size() != planned_pairs ||
        dm.v_tmp_buffer_ids.size() != planned_pairs ||
        dm.decode_k_tmp_buffer_ids.size() != planned_pairs ||
        dm.decode_v_tmp_buffer_ids.size() != planned_pairs)) ||
      (has_branch_bufs &&
       (dm.attn_branch_out_buffer_ids.size() != planned_pairs ||
        dm.ffn_branch_out_buffer_ids.size() != planned_pairs ||
        dm.decode_attn_branch_out_buffer_ids.size() != planned_pairs ||
        dm.decode_ffn_branch_out_buffer_ids.size() != planned_pairs)) ||
      (has_gu_bufs &&
       (dm.gate_up_scratch_buffer_ids.size() != planned_pairs ||
        dm.decode_gate_up_scratch_buffer_ids.size() != planned_pairs)) ||
      (has_split_bufs && (dm.split_ms_buffer_ids.size() != planned_pairs ||
                          dm.split_v_buffer_ids.size() != planned_pairs)) ||
      (has_diag_bufs &&
       (dm.diag_layer_in_buffer_ids.size() != planned_pairs ||
        dm.diag_layer_in_norm_buffer_ids.size() != planned_pairs ||
        dm.diag_layer_post_attn_res_buffer_ids.size() != planned_pairs ||
        dm.diag_layer_ffn_norm_buffer_ids.size() != planned_pairs ||
        dm.diag_layer_out_buffer_ids.size() != planned_pairs ||
        dm.diag_next_in_norm_buffer_ids.size() != planned_pairs ||
        dm.decode_diag_layer_in_buffer_ids.size() != planned_pairs ||
        dm.decode_diag_layer_in_norm_buffer_ids.size() != planned_pairs ||
        dm.decode_diag_layer_post_attn_res_buffer_ids.size() != planned_pairs ||
        dm.decode_diag_layer_ffn_norm_buffer_ids.size() != planned_pairs ||
        dm.decode_diag_layer_out_buffer_ids.size() != planned_pairs ||
        dm.decode_diag_next_in_norm_buffer_ids.size() != planned_pairs))) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "bound Metal 4 decoder dispatch program is incomplete");
  }
  return {};
}

template <typename Impl>
Result<void> validate_and_bind_attention_program(
    const runtime::PreparedModel::State& state,
    const MetalDispatchProgram& program,
    typename Impl::StaticBindings& bindings) {
  const AttentionProgramMeta& am = program.attention;
  const runtime::PreparedCachePlane* k_plane = nullptr;
  const runtime::PreparedCachePlane* v_plane = nullptr;
  for (const runtime::PreparedCachePlane& plane : state.cache_planes) {
    if (plane.owner_id != am.kv_owner_id) {
      continue;
    }
    if (plane.kind == runtime::CachePlaneKind::kKey) {
      k_plane = &plane;
    } else if (plane.kind == runtime::CachePlaneKind::kValue) {
      v_plane = &plane;
    }
  }
  if (k_plane == nullptr || v_plane == nullptr ||
      k_plane->physical_group_id != v_plane->physical_group_id) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "PreparedModel is missing K/V cache planes for active attention layer");
  }
  if (k_plane->buffer >= state.buffers.size() ||
      v_plane->buffer >= state.buffers.size() ||
      state.buffers[k_plane->buffer] == nullptr ||
      state.buffers[v_plane->buffer] == nullptr) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "PreparedModel K/V cache plane references missing Metal buffer");
  }
  if (k_plane->encoding != am.kv_encoding ||
      v_plane->encoding != am.kv_encoding ||
      k_plane->logical_page_tokens != am.page_tokens ||
      v_plane->logical_page_tokens != am.page_tokens ||
      k_plane->page_or_slot_count == 0U || v_plane->page_or_slot_count == 0U ||
      k_plane->page_or_slot_stride_bytes == 0ULL ||
      v_plane->page_or_slot_stride_bytes == 0ULL ||
      k_plane->row_stride_bytes == 0ULL || v_plane->row_stride_bytes == 0ULL) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "PreparedModel K/V cache plane geometry or encoding mismatch");
  }
  MTL::Buffer* k_buf = state.buffers[k_plane->buffer];
  MTL::Buffer* v_buf = state.buffers[v_plane->buffer];
  auto& ab = bindings.attn;
  ab.enabled = true;
  ab.physical_group_id = k_plane->physical_group_id;
  ab.k_pool_gpu = k_buf->gpuAddress();
  ab.v_pool_gpu = v_buf->gpuAddress();
  ab.k_plane_base_offset = k_plane->base_offset;
  ab.v_plane_base_offset = v_plane->base_offset;
  ab.k_plane_gpu = ab.k_pool_gpu + ab.k_plane_base_offset;
  ab.v_plane_gpu = ab.v_pool_gpu + ab.v_plane_base_offset;
  ab.k_page_stride_bytes = k_plane->page_or_slot_stride_bytes;
  ab.k_row_stride_bytes = k_plane->row_stride_bytes;
  ab.v_page_stride_bytes = v_plane->page_or_slot_stride_bytes;
  ab.v_row_stride_bytes = v_plane->row_stride_bytes;
  ab.k_buffer_index = k_plane->buffer;
  ab.v_buffer_index = v_plane->buffer;
  ab.k_page_count = k_plane->page_or_slot_count;
  ab.v_page_count = v_plane->page_or_slot_count;
  ab.max_sequences = am.max_sequences;
  ab.max_pages_per_seq = am.max_pages_per_seq;
  const auto rm = internal::align_up(
      static_cast<std::uint64_t>(am.max_sequences) * sizeof(AttentionRowMeta),
      64ULL);
  const auto tm =
      internal::align_up(static_cast<std::uint64_t>(program.max_batch_tokens) *
                             sizeof(AttentionTokenMeta),
                         64ULL);
  const auto dtm =
      internal::align_up(static_cast<std::uint64_t>(am.max_decode_tokens) *
                             sizeof(AttentionTokenMeta),
                         64ULL);
  if (!rm || !tm || !dtm) {
    return internal::fail(Stage::kPreparation, ErrorCode::kLimitExceeded,
                          "attention metadata size overflow");
  }
  ab.row_meta_bytes = *rm;
  ab.tok_meta_bytes = *tm;
  ab.decode_tok_meta_bytes = *dtm;
  if (am.q_norm_kind == kAttnNormRms) {
    auto qn =
        resolve_weight_slice(state, am.q_norm_binding_index, "q_head_norm");
    if (!qn) {
      return std::unexpected(qn.error());
    }
    ab.q_norm_weight_gpu = qn->gpu_address;
  }
  if (am.k_norm_kind == kAttnNormRms) {
    auto kn =
        resolve_weight_slice(state, am.k_norm_binding_index, "k_head_norm");
    if (!kn) {
      return std::unexpected(kn.error());
    }
    ab.k_norm_weight_gpu = kn->gpu_address;
  }
  return {};
}

struct AttentionShapeFlags {
  bool has_embed_norm = false;
  bool has_gathered = false;
};

Result<void> validate_attention_program_shape(const AttentionProgramMeta& am,
                                              PlannedSlotCounts planned,
                                              AttentionShapeFlags flags) {
  const std::uint32_t planned_pairs = planned.pairs;
  const std::uint32_t planned_slots = planned.slots;
  const bool has_standalone_tmp = !am.k_tmp_buffer_ids.empty();
  const bool has_split_bufs = !am.split_ms_buffer_ids.empty();
  if (am.qkv_scratch_buffer_ids.size() != planned_pairs ||
      am.q_scratch_buffer_ids.size() != planned_pairs ||
      am.attn_out_buffer_ids.size() != planned_pairs ||
      am.attn_meta_buffer_ids.size() != planned_slots ||
      am.decode_primary_out_buffer_ids.size() != planned_pairs ||
      am.decode_qkv_scratch_buffer_ids.size() != planned_pairs ||
      am.decode_q_scratch_buffer_ids.size() != planned_pairs ||
      am.decode_attn_out_buffer_ids.size() != planned_pairs ||
      am.decode_params_buffer_ids.size() != planned_slots ||
      am.decode_token_ids_buffer_ids.size() != planned_slots ||
      am.decode_attn_meta_buffer_ids.size() != planned_slots ||
      (flags.has_embed_norm &&
       (am.decode_residual_buffer_ids.size() != planned_pairs ||
        am.decode_norm_out_buffer_ids.size() != planned_pairs)) ||
      (flags.has_gathered &&
       am.decode_gathered_input_buffer_ids.size() != planned_slots) ||
      am.page_table_buffer_id == 0U || am.max_sequences == 0U ||
      am.max_decode_tokens == 0U || am.max_pages_per_seq == 0U ||
      am.page_tokens == 0U ||
      (has_standalone_tmp &&
       (am.k_tmp_buffer_ids.size() != planned_pairs ||
        am.v_tmp_buffer_ids.size() != planned_pairs ||
        am.decode_k_tmp_buffer_ids.size() != planned_pairs ||
        am.decode_v_tmp_buffer_ids.size() != planned_pairs)) ||
      (has_split_bufs && (am.split_ms_buffer_ids.size() != planned_pairs ||
                          am.split_v_buffer_ids.size() != planned_pairs))) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "bound Metal 4 attention dispatch program is incomplete");
  }
  return {};
}

std::uint32_t compute_max_program_buffer_id(
    const MetalDispatchProgram& program) {
  std::uint32_t max_buffer_id = program.external_input_buffer_id;
  for (const auto* vec : {
           &program.residual_buffer_ids,
           &program.norm_out_buffer_ids,
           &program.primary_out_buffer_ids,
           &program.secondary_out_buffer_ids,
           &program.params_buffer_ids,
           &program.token_ids_buffer_ids,
           &program.gathered_input_buffer_ids,
           &program.handoff_input_buffer_ids,
       }) {
    for (const std::uint32_t id : *vec) {
      max_buffer_id = std::max(max_buffer_id, id);
    }
  }
  if (program.attention.enabled) {
    const AttentionProgramMeta& am = program.attention;
    max_buffer_id = std::max(max_buffer_id, am.page_table_buffer_id);
    for (const auto* vec : {
             &am.qkv_scratch_buffer_ids,
             &am.q_scratch_buffer_ids,
             &am.k_tmp_buffer_ids,
             &am.v_tmp_buffer_ids,
             &am.attn_meta_buffer_ids,
             &am.decode_residual_buffer_ids,
             &am.decode_norm_out_buffer_ids,
             &am.decode_primary_out_buffer_ids,
             &am.decode_qkv_scratch_buffer_ids,
             &am.decode_q_scratch_buffer_ids,
             &am.decode_k_tmp_buffer_ids,
             &am.decode_v_tmp_buffer_ids,
             &am.decode_attn_out_buffer_ids,
             &am.split_ms_buffer_ids,
             &am.split_v_buffer_ids,
             &am.decode_params_buffer_ids,
             &am.decode_token_ids_buffer_ids,
             &am.decode_gathered_input_buffer_ids,
             &am.decode_attn_meta_buffer_ids,
         }) {
      for (const std::uint32_t id : *vec) {
        max_buffer_id = std::max(max_buffer_id, id);
      }
    }
  }
  if (program.decoder.enabled) {
    max_buffer_id =
        std::max(max_buffer_id, program.decoder.page_table_buffer_id);
    for (const detail::ProgramBufferSpec& b : program.buffers) {
      max_buffer_id = std::max(max_buffer_id, b.buffer_id);
    }
  }
  return max_buffer_id;
}

Result<void> validate_program_pipelines(const MetalDispatchProgram& program,
                                        const PreparedMetalProgramAsset& asset,
                                        bool has_gathered) {
  if (program.decoder.enabled &&
      program.decoder.max_decode_tokens > program.max_batch_tokens) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "bound Metal 4 decoder max_decode_tokens exceeds max_batch_tokens");
  }
  if (program.attention.enabled &&
      program.attention.max_decode_tokens > program.max_batch_tokens) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "bound Metal 4 attention max_decode_tokens exceeds max_batch_tokens");
  }
  for (const DispatchStepSpec& step : program.dispatches) {
    if (step.kind == DispatchStepKind::kDenseLinear) {
      if (step.row_ranges.empty() || step.row_ranges.front().min_rows != 1U ||
          step.row_ranges.back().max_rows < program.max_batch_tokens) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "dense linear step row ranges do not cover [1, max_batch_tokens]");
      }
      for (std::size_t i = 0; i < step.row_ranges.size(); ++i) {
        const RowRangeVariant& rr = step.row_ranges[i];
        if (rr.min_rows > rr.max_rows ||
            (i > 0U && rr.min_rows != step.row_ranges[i - 1U].max_rows + 1U) ||
            rr.tile_m == 0U || rr.tile_n == 0U || rr.threads_per_group == 0U) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kIntegrity,
              "bound Metal 4 linear row range is non-contiguous or invalid");
        }
        if (asset.pipeline(rr.pipeline_id) == nullptr) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kIntegrity,
              "bound Metal 4 linear row range references missing pipeline");
        }
      }
      if (step.gather_pipeline_id != UINT32_MAX) {
        if (asset.pipeline(step.gather_pipeline_id) == nullptr ||
            !has_gathered) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kIntegrity,
              "bound Metal 4 gather pipeline or scratch buffer is missing");
        }
      }
    } else if (asset.pipeline(step.pipeline_id) == nullptr) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 dispatch references missing pipeline state");
    }
  }
  if (program.attention.enabled) {
    const AttentionProgramMeta& am = program.attention;
    if (asset.pipeline(am.cow_copy_pipeline_id) == nullptr ||
        asset.pipeline(am.prefill_pipeline_id) == nullptr ||
        asset.pipeline(am.decode_single_pipeline_id) == nullptr) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 attention program references missing pipeline state");
    }
    if (am.prep_fused_pipeline_id != UINT32_MAX) {
      if (asset.pipeline(am.prep_fused_pipeline_id) == nullptr) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "bound Metal 4 fused attention prep pipeline state is missing");
      }
    } else {
      if (asset.pipeline(am.prep_norm_pipeline_id) == nullptr ||
          (am.rope_dim > 0U &&
           asset.pipeline(am.prep_rope_pipeline_id) == nullptr) ||
          (am.is_kv_producer &&
           asset.pipeline(am.prep_kv_write_pipeline_id) == nullptr)) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "bound Metal 4 standalone attention prep pipeline state is "
            "missing");
      }
    }
    if ((am.decode_split_pipeline_id != UINT32_MAX &&
         asset.pipeline(am.decode_split_pipeline_id) == nullptr) ||
        (am.decode_merge_pipeline_id != UINT32_MAX &&
         asset.pipeline(am.decode_merge_pipeline_id) == nullptr)) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 split-KV attention pipeline state is missing");
    }
  }
  return {};
}

template <bool kRecordBenchmarkGpuTime>
Result<std::shared_ptr<const inference::BatchExecutor>>
create_metal_batch_executor_impl(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    const ExecutorCreateParams& params) {
  const std::uint32_t req_max_in_flight = params.max_in_flight;
  const std::uint32_t req_slot_count = params.slot_count;
  const std::span<const std::byte> external_input_bf16 =
      params.external_input_bf16;
  std::atomic<double>* last_gpu_us = params.last_gpu_us;
#ifdef METALLM_DIAGNOSTICS
  const SegmentCaptureSink capture_sink = params.capture_sink;
#endif
  using Impl = MetalBatchExecutorImpl<kRecordBenchmarkGpuTime>;
  if (!prepared_model) {
    return internal::fail(Stage::kPreparation, ErrorCode::kInvalidArgument,
                          "create_metal_batch_executor requires PreparedModel");
  }

  auto live_dev = runtime::query_default_device();
  if (!live_dev) {
    return std::unexpected(
        internal::restage(live_dev.error(), Stage::kPreparation));
  }
  if (auto ok = check_metal4_device_support(*live_dev); !ok) {
    return std::unexpected(internal::restage(ok.error(), Stage::kPreparation));
  }

  const runtime::PreparedModel::State& state =
      runtime::preparation_internal::PreparedModelAccess::state(
          *prepared_model);
  if (state.plan.device_registry_id() != live_dev->registry_id) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "PreparedModel was built for a different Metal device");
  }

  std::shared_ptr<const PreparedMetalProgramAsset> asset;
  for (const auto& bound : state.bound_programs) {
    if (auto casted =
            std::dynamic_pointer_cast<const PreparedMetalProgramAsset>(bound)) {
      asset = std::move(casted);
      break;
    }
  }
  if (!asset) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kNotFound,
        "PreparedModel has no bound Metal 4 dispatch program asset");
  }
  const MetalDispatchProgram& program = asset->program();
#ifndef METALLM_DIAGNOSTICS
  if (program.segment_mode == SegmentExecutionMode::kDiagnosticSegment) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kUnsupported,
        "diagnostic segment programs cannot execute in non-diagnostic builds");
  }
#endif

  const bool has_embed_norm =
      detail::workload_produces_embed_norm(program.workload);
  const bool has_primary = program.primary_output_cols > 0;
  const bool has_secondary = program.secondary_output_cols > 0;
  const bool has_gathered = !program.gathered_input_buffer_ids.empty();
  const bool is_attention = program.attention.enabled;
  const AttentionProgramMeta& am = program.attention;
  const bool is_decoder = program.decoder.enabled;
  const DecoderProgramMeta& dm = program.decoder;
  const auto cap_res = detail::compute_program_dispatch_capacities(program);
  if (!cap_res) {
    return std::unexpected(
        internal::restage(cap_res.error(), Stage::kPreparation));
  }
  const ProgramDispatchCapacities& cap = *cap_res;

  const std::uint32_t planned_pairs = program.max_in_flight_submissions;
  const auto planned_slots =
      static_cast<std::uint32_t>(program.params_buffer_ids.size());

  if (program.dispatches.empty() || program.max_batch_tokens == 0 ||
      planned_pairs == 0 || planned_slots == 0 ||
      program.params_buffer_ids.size() != program.token_ids_buffer_ids.size() ||
      (has_gathered &&
       program.gathered_input_buffer_ids.size() != planned_slots) ||
      (has_embed_norm &&
       (program.residual_buffer_ids.size() != planned_pairs ||
        program.norm_out_buffer_ids.size() != planned_pairs)) ||
      (!has_embed_norm && (!program.residual_buffer_ids.empty() ||
                           !program.norm_out_buffer_ids.empty())) ||
      (has_primary && program.primary_out_buffer_ids.size() != planned_pairs) ||
      (!has_primary && !program.primary_out_buffer_ids.empty()) ||
      (has_secondary &&
       program.secondary_out_buffer_ids.size() != planned_pairs) ||
      (!has_secondary && !program.secondary_out_buffer_ids.empty())) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "bound Metal 4 dispatch program is incomplete");
  }
  if (is_decoder) {
    if (auto ok = validate_decoder_program_shape(
            dm, {.pairs = planned_pairs, .slots = planned_slots});
        !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (is_attention) {
    if (auto ok = validate_attention_program_shape(
            am, {.pairs = planned_pairs, .slots = planned_slots},
            {.has_embed_norm = has_embed_norm, .has_gathered = has_gathered});
        !ok) {
      return std::unexpected(ok.error());
    }
  }

  const std::uint32_t effective_max_in_flight =
      req_max_in_flight == 0 ? planned_pairs : req_max_in_flight;
  const std::uint32_t effective_slots =
      req_slot_count == 0 ? planned_slots : req_slot_count;

  if (effective_max_in_flight > planned_pairs) {
    return internal::fail(Stage::kPreparation, ErrorCode::kLimitExceeded,
                          "requested max_in_flight_submissions (" +
                              std::to_string(effective_max_in_flight) +
                              ") exceeds planned disjoint output slots (" +
                              std::to_string(planned_pairs) + ")");
  }
  if (effective_slots < effective_max_in_flight) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "slot_count must be at least max_in_flight_submissions");
  }
  if (effective_slots > planned_slots) {
    return internal::fail(Stage::kPreparation, ErrorCode::kLimitExceeded,
                          "requested slot_count (" +
                              std::to_string(effective_slots) +
                              ") exceeds planned command slots (" +
                              std::to_string(planned_slots) + ")");
  }

  if (auto ok = validate_program_pipelines(program, *asset, has_gathered);
      !ok) {
    return std::unexpected(ok.error());
  }

  typename Impl::StaticBindings bindings;
  bindings.has_embed_norm = has_embed_norm;
  bindings.has_primary_out = has_primary;
  bindings.has_secondary_out = has_secondary;
  bindings.has_gathered_input = has_gathered;
  bindings.has_attn_standalone_tmp =
      is_decoder ? !dm.k_tmp_buffer_ids.empty()
                 : (is_attention && !am.k_tmp_buffer_ids.empty());
  bindings.has_attn_split_kv =
      is_decoder ? !dm.split_ms_buffer_ids.empty()
                 : (is_attention && !am.split_ms_buffer_ids.empty());
  bindings.has_decoder_branch_scratch =
      is_decoder && !dm.attn_branch_out_buffer_ids.empty();
  bindings.has_decoder_gate_up_scratch =
      is_decoder && !dm.gate_up_scratch_buffer_ids.empty();
  bindings.has_decoder_diag_capture =
      is_decoder && !dm.diag_layer_in_buffer_ids.empty();
  bindings.step_weight_gpu.assign(program.dispatches.size(), 0ULL);
  bindings.step_norm_weight_gpu.assign(program.dispatches.size(), 0ULL);

  if (is_decoder) {
    if (auto ok = validate_and_bind_decoder_program<Impl>(
            state, *asset, program, cap, bindings);
        !ok) {
      return std::unexpected(ok.error());
    }
  }

  if (is_attention) {
    if (auto ok =
            validate_and_bind_attention_program<Impl>(state, program, bindings);
        !ok) {
      return std::unexpected(ok.error());
    }
  }

  if (has_embed_norm) {
    auto embed_weight = resolve_weight_slice(state, program.embed_binding_index,
                                             "token_embedding");
    if (!embed_weight) {
      return std::unexpected(embed_weight.error());
    }
    auto norm_weight = resolve_weight_slice(state, program.norm_binding_index,
                                            "layer0_input_norm");
    if (!norm_weight) {
      return std::unexpected(norm_weight.error());
    }
    bindings.embed_weight_gpu = embed_weight->gpu_address;
    bindings.norm_weight_gpu = norm_weight->gpu_address;
  }

  for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
    const DispatchStepSpec& step = program.dispatches[i];
    if (step.kind == DispatchStepKind::kDenseLinear) {
      auto addr = resolve_linear_weight_address(state, step);
      if (!addr) {
        return std::unexpected(addr.error());
      }
      bindings.step_weight_gpu[i] = *addr;
    } else if (step.kind == DispatchStepKind::kRmsNorm ||
               step.kind == DispatchStepKind::kFusedEmbeddingRmsNorm ||
               step.kind == DispatchStepKind::kFusedResidualRmsNorm) {
      if (step.norm_binding_index != UINT32_MAX) {
        auto nw = resolve_weight_slice(state, step.norm_binding_index,
                                       "step_norm_weight");
        if (!nw) {
          return std::unexpected(nw.error());
        }
        bindings.step_norm_weight_gpu[i] = nw->gpu_address;
      } else {
        bindings.step_norm_weight_gpu[i] = bindings.norm_weight_gpu;
      }
    }
  }

  // Single-table caching is safe when every dispatch in the program uses the
  // exact same argument-table slot layout without dynamic gather or handoff
  // address switching.
  bindings.cache_single_table =
      (program.workload ==
       SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm) ||
      (!has_embed_norm && !program.use_handoff_leases &&
       program.dispatches.size() == 1U &&
       program.dispatches[0].kind == DispatchStepKind::kDenseLinear &&
       program.dispatches[0].gather_pipeline_id == UINT32_MAX);

#ifdef METALLM_DIAGNOSTICS
  const bool need_cpu_visible_outputs = (capture_sink.on_capture != nullptr);
#else
  constexpr bool need_cpu_visible_outputs = false;
#endif

  const std::uint32_t max_buffer_id = compute_max_program_buffer_id(program);
  if (max_buffer_id > 65536U) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "Metal dispatch program buffer ID exceeds bounds");
  }

  std::vector<typename Impl::BufferLookupEntry> buffer_lookup(
      static_cast<std::size_t>(max_buffer_id) + 1U);
  struct RecordedSlice {
    ResolvedBufferSlice slice;
    std::int32_t slot_group = -1;
    std::int32_t first_dispatch = 0;
    std::int32_t last_dispatch = 0;
  };
  std::vector<RecordedSlice> all_slices;
  all_slices.reserve(static_cast<std::size_t>(planned_pairs) * 10U +
                     static_cast<std::size_t>(planned_slots) * 4U + 4U);

  auto find_buf_lifetime =
      [&](std::uint32_t buffer_id) -> std::pair<std::int32_t, std::int32_t> {
    for (const detail::ProgramBufferSpec& b : program.buffers) {
      if (b.buffer_id == buffer_id) {
        return {b.first_dispatch, b.last_dispatch};
      }
    }
    return {0, INT32_MAX};
  };

  auto check_and_record_slice =
      [&](const ResolvedBufferSlice& slice, const char* err_msg,
          std::int32_t slot_group = -1) -> Result<void> {
    const auto [first_d, last_d] = find_buf_lifetime(slice.buffer_id);
    for (const RecordedSlice& prior : all_slices) {
      if (!slices_overlap(prior.slice, slice)) {
        continue;
      }
      const bool same_reusable_slot =
          (slot_group >= 0 && prior.slot_group == slot_group);
      const bool disjoint_lifetime =
          (last_d < prior.first_dispatch || prior.last_dispatch < first_d);
      if (!same_reusable_slot || !disjoint_lifetime) {
        return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                              err_msg);
      }
    }
    all_slices.push_back(RecordedSlice{
        .slice = slice,
        .slot_group = slot_group,
        .first_dispatch = first_d,
        .last_dispatch = last_d,
    });
    return {};
  };

  const std::size_t shared_pt_slots =
      is_decoder
          ? (static_cast<std::size_t>(dm.max_sequences) *
             static_cast<std::size_t>(dm.physical_group_count))
          : (is_attention ? static_cast<std::size_t>(am.max_sequences) : 0U);
  const std::size_t shared_dec_pairs =
      (is_decoder || is_attention) ? planned_pairs : 0U;
  const std::size_t shared_dec_slots =
      (is_decoder || is_attention) ? planned_slots : 0U;
  auto shared = get_or_init_shared_metal_state(
      state, SharedMetalStateSizes{
                 .out_slots = planned_pairs,
                 .stg_slots = planned_slots,
                 .dec_out_slots = shared_dec_pairs,
                 .dec_stg_slots = shared_dec_slots,
                 .pt_slots = shared_pt_slots,
             });

  if (is_decoder) {
    auto pt_slice = resolve_scratch_slice(state, dm.page_table_buffer_id, true,
                                          "decoder_device_page_tables");
    if (!pt_slice) {
      return std::unexpected(pt_slice.error());
    }
    const std::uint64_t required_pt_bytes =
        static_cast<std::uint64_t>(dm.max_sequences) *
        static_cast<std::uint64_t>(dm.physical_group_count) *
        static_cast<std::uint64_t>(dm.max_pages_per_seq) *
        sizeof(std::uint32_t);
    if (pt_slice->size_bytes < required_pt_bytes) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "decoder_device_page_tables placement is undersized");
    }
    if (auto ok = check_and_record_slice(
            *pt_slice,
            "decoder_device_page_tables overlaps another Metal scratch buffer",
            -1);
        !ok) {
      return std::unexpected(ok.error());
    }
    {
      const std::scoped_lock lock(shared->mutex);
      if (!shared->page_table_initialized) {
        std::memset(pt_slice->cpu_ptr, 0, pt_slice->size_bytes);
        shared->page_table_initialized = true;
      }
    }
    bindings.decoder.page_table_gpu = pt_slice->gpu_address;
    bindings.decoder.page_table_cpu =
        static_cast<std::uint32_t*>(pt_slice->cpu_ptr);
  }

  if (is_attention) {
    auto pt_slice = resolve_scratch_slice(state, am.page_table_buffer_id, true,
                                          "attn_device_page_tables");
    if (!pt_slice) {
      return std::unexpected(pt_slice.error());
    }
    const std::uint64_t required_pt_bytes =
        static_cast<std::uint64_t>(am.max_sequences) *
        static_cast<std::uint64_t>(am.max_pages_per_seq) *
        sizeof(std::uint32_t);
    if (pt_slice->size_bytes < required_pt_bytes) {
      return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                            "attn_device_page_tables placement is undersized");
    }
    if (auto ok = check_and_record_slice(
            *pt_slice,
            "attn_device_page_tables overlaps another Metal scratch buffer",
            -2);
        !ok) {
      return std::unexpected(ok.error());
    }
    {
      const std::scoped_lock lock(shared->mutex);
      if (!shared->page_table_initialized) {
        std::memset(pt_slice->cpu_ptr, 0, pt_slice->size_bytes);
        shared->page_table_initialized = true;
      }
    }
    bindings.attn.page_table_gpu = pt_slice->gpu_address;
    bindings.attn.page_table_cpu =
        static_cast<std::uint32_t*>(pt_slice->cpu_ptr);
  }

  if (program.external_input_buffer_id != 0U) {
    auto ext_slice = resolve_scratch_slice(
        state, program.external_input_buffer_id, true, "external_input_x");
    if (!ext_slice) {
      return std::unexpected(ext_slice.error());
    }
    if ((ext_slice->gpu_address % 8ULL) != 0ULL) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "external_input_x GPU address is not 8-byte aligned");
    }
    if (auto ok = check_and_record_slice(
            *ext_slice,
            "external_input_x overlaps another Metal scratch buffer");
        !ok) {
      return std::unexpected(ok.error());
    }
    if (!external_input_bf16.empty()) {
      const std::uint64_t expected_ext_bytes =
          static_cast<std::uint64_t>(program.external_input_rows) *
          static_cast<std::uint64_t>(program.external_input_dim) * 2ULL;
      if (external_input_bf16.size() != expected_ext_bytes ||
          expected_ext_bytes > ext_slice->size_bytes) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kInvalidArgument,
            "external_input_bf16 byte length must equal exact "
            "external_input_rows * K * 2 bytes");
      }
      const std::scoped_lock lock(shared->mutex);
      if (shared->total_in_flight != 0U) {
        return internal::fail_static(
            Stage::kPreparation, ErrorCode::kBusy,
            "external_input_x is in use by an active Metal submission",
            Retryability::kTransient);
      }
      std::memcpy(ext_slice->cpu_ptr, external_input_bf16.data(),
                  external_input_bf16.size());
      if (external_input_bf16.size() < ext_slice->size_bytes) {
        std::memset(static_cast<std::byte*>(ext_slice->cpu_ptr) +
                        external_input_bf16.size(),
                    0, ext_slice->size_bytes - external_input_bf16.size());
      }
      shared->external_input_initialized = true;
    } else {
      const std::scoped_lock lock(shared->mutex);
      if (!shared->external_input_initialized) {
        std::memset(ext_slice->cpu_ptr, 0, ext_slice->size_bytes);
        shared->external_input_initialized = true;
      }
    }
    bindings.external_input_gpu = ext_slice->gpu_address;
  } else if (!external_input_bf16.empty()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "external_input_bf16 provided for a token-ID or handoff workload");
  }

  std::vector<typename Impl::HandoffInputSlot> handoff_slots;
  if (program.use_handoff_leases) {
    if (program.handoff_input_buffer_ids.size() != program.max_batch_tokens ||
        (program.max_batch_tokens > 1U && !has_gathered)) {
      return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                            "handoff Metal 4 dispatch program is missing "
                            "handoff or gather scratch buffers");
    }
    const std::uint64_t min_row_bytes =
        static_cast<std::uint64_t>(program.hidden_size) * 2ULL;
    handoff_slots.reserve(program.handoff_input_buffer_ids.size());
    for (std::uint32_t h = 0; h < program.handoff_input_buffer_ids.size();
         ++h) {
      auto h_slice =
          resolve_scratch_slice(state, program.handoff_input_buffer_ids[h],
                                false, "final_row_handoff");
      if (!h_slice) {
        return std::unexpected(h_slice.error());
      }
      if ((h_slice->gpu_address % 8ULL) != 0ULL ||
          h_slice->size_bytes < min_row_bytes) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "final_row_handoff placement is misaligned or undersized");
      }
      if (auto ok = check_and_record_slice(
              *h_slice, "planned Metal handoff slot overlaps physically");
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[h_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kHandoffInput,
          .index = h,
          .arena_id = h_slice->arena_id,
          .offset = h_slice->offset,
          .size_bytes = h_slice->size_bytes,
      };
      handoff_slots.push_back(typename Impl::HandoffInputSlot{
          .buffer_id = h_slice->buffer_id,
          .buffer = h_slice->buffer,
          .offset = h_slice->offset,
          .size_bytes = h_slice->size_bytes,
          .gpu_address = h_slice->gpu_address,
      });
    }
  }

  std::vector<typename Impl::OutputSlot> output_slots;
  std::vector<typename Impl::OutputSlot> decode_output_slots;
  std::vector<typename Impl::StagingSlot> staging_slots;
  std::vector<typename Impl::StagingSlot> decode_staging_slots;

  if (is_decoder) {
    if (auto ok = populate_decoder_phase_slots<Impl>(
            state, program, cap, bindings, /*is_decode=*/false, 0,
            need_cpu_visible_outputs, check_and_record_slice, buffer_lookup,
            output_slots, staging_slots);
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = populate_decoder_phase_slots<Impl>(
            state, program, cap, bindings, /*is_decode=*/true, 0,
            need_cpu_visible_outputs, check_and_record_slice, buffer_lookup,
            decode_output_slots, decode_staging_slots);
        !ok) {
      return std::unexpected(ok.error());
    }
  } else {
    output_slots.reserve(planned_pairs);
    for (std::uint32_t p = 0; p < planned_pairs; ++p) {
      const auto out_slot_group = static_cast<std::int32_t>(p);
      typename Impl::OutputSlot out;
      if (has_embed_norm) {
        auto res_slice =
            resolve_scratch_slice(state, program.residual_buffer_ids[p],
                                  need_cpu_visible_outputs, "residual_hidden");
        if (!res_slice) {
          return std::unexpected(res_slice.error());
        }
        auto norm_slice = resolve_scratch_slice(
            state, program.norm_out_buffer_ids[p], need_cpu_visible_outputs,
            "layer0_input_norm");
        if (!norm_slice) {
          return std::unexpected(norm_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *res_slice, "planned Metal residual output overlaps physically",
                out_slot_group);
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = check_and_record_slice(
                *norm_slice, "planned Metal norm output overlaps physically",
                out_slot_group);
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[res_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kResidual,
            .index = p,
            .arena_id = res_slice->arena_id,
            .offset = res_slice->offset,
            .size_bytes = res_slice->size_bytes,
        };
        buffer_lookup[norm_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kNormOut,
            .index = p,
            .arena_id = norm_slice->arena_id,
            .offset = norm_slice->offset,
            .size_bytes = norm_slice->size_bytes,
        };
        out.residual_buffer_id = res_slice->buffer_id;
        out.norm_out_buffer_id = norm_slice->buffer_id;
        out.residual_gpu_address = res_slice->gpu_address;
        out.norm_out_gpu_address = norm_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
        out.residual_cpu_ptr =
            static_cast<const std::byte*>(res_slice->cpu_ptr);
        out.residual_capacity_bytes = res_slice->size_bytes;
        out.norm_out_cpu_ptr =
            static_cast<const std::byte*>(norm_slice->cpu_ptr);
        out.norm_out_capacity_bytes = norm_slice->size_bytes;
#endif
      }
      if (has_primary) {
        auto pri_slice =
            resolve_scratch_slice(state, program.primary_out_buffer_ids[p],
                                  need_cpu_visible_outputs, "primary_output");
        if (!pri_slice) {
          return std::unexpected(pri_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *pri_slice, "planned Metal primary output overlaps physically",
                out_slot_group);
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[pri_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kPrimaryOut,
            .index = p,
            .arena_id = pri_slice->arena_id,
            .offset = pri_slice->offset,
            .size_bytes = pri_slice->size_bytes,
        };
        out.primary_buffer_id = pri_slice->buffer_id;
        out.primary_gpu_address = pri_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
        out.primary_cpu_ptr = static_cast<const std::byte*>(pri_slice->cpu_ptr);
        out.primary_capacity_bytes = pri_slice->size_bytes;
#endif
      }
      if (has_secondary) {
        auto sec_slice =
            resolve_scratch_slice(state, program.secondary_out_buffer_ids[p],
                                  need_cpu_visible_outputs, "secondary_output");
        if (!sec_slice) {
          return std::unexpected(sec_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *sec_slice,
                "planned Metal secondary output overlaps physically",
                out_slot_group);
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[sec_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kSecondaryOut,
            .index = p,
            .arena_id = sec_slice->arena_id,
            .offset = sec_slice->offset,
            .size_bytes = sec_slice->size_bytes,
        };
        out.secondary_buffer_id = sec_slice->buffer_id;
        out.secondary_gpu_address = sec_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
        out.secondary_cpu_ptr =
            static_cast<const std::byte*>(sec_slice->cpu_ptr);
        out.secondary_capacity_bytes = sec_slice->size_bytes;
#endif
      }
      if (is_attention) {
        auto qkv_slice = resolve_scratch_slice(
            state, am.qkv_scratch_buffer_ids[p], false, "attn_qkv_scratch");
        if (!qkv_slice) {
          return std::unexpected(qkv_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *qkv_slice, "planned Metal attention QKV scratch overlaps",
                out_slot_group);
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[qkv_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kAttnQkvScratch,
            .index = p,
            .arena_id = qkv_slice->arena_id,
            .offset = qkv_slice->offset,
            .size_bytes = qkv_slice->size_bytes,
        };
        out.qkv_scratch_gpu_address = qkv_slice->gpu_address;

        auto q_slice =
            resolve_scratch_slice(state, am.q_scratch_buffer_ids[p],
                                  need_cpu_visible_outputs, "attn_q_scratch");
        if (!q_slice) {
          return std::unexpected(q_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *q_slice, "planned Metal attention Q scratch overlaps",
                out_slot_group);
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[q_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kAttnQScratch,
            .index = p,
            .arena_id = q_slice->arena_id,
            .offset = q_slice->offset,
            .size_bytes = q_slice->size_bytes,
        };
        out.q_scratch_gpu_address = q_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
        out.q_scratch_cpu_ptr = static_cast<const std::byte*>(q_slice->cpu_ptr);
        out.q_scratch_capacity_bytes = q_slice->size_bytes;
#endif

        if (bindings.has_attn_standalone_tmp) {
          auto kt_slice = resolve_scratch_slice(state, am.k_tmp_buffer_ids[p],
                                                false, "attn_k_tmp");
          if (!kt_slice) {
            return std::unexpected(kt_slice.error());
          }
          if (auto ok = check_and_record_slice(
                  *kt_slice, "planned Metal attention K tmp overlaps",
                  out_slot_group);
              !ok) {
            return std::unexpected(ok.error());
          }
          buffer_lookup[kt_slice->buffer_id] = {
              .kind = Impl::BufferLookupEntry::Kind::kAttnKTmp,
              .is_decode = false,
              .index = p,
              .arena_id = kt_slice->arena_id,
              .offset = kt_slice->offset,
              .size_bytes = kt_slice->size_bytes,
          };
          out.k_tmp_gpu_address = kt_slice->gpu_address;

          auto vt_slice = resolve_scratch_slice(state, am.v_tmp_buffer_ids[p],
                                                false, "attn_v_tmp");
          if (!vt_slice) {
            return std::unexpected(vt_slice.error());
          }
          if (auto ok = check_and_record_slice(
                  *vt_slice, "planned Metal attention V tmp overlaps",
                  out_slot_group);
              !ok) {
            return std::unexpected(ok.error());
          }
          buffer_lookup[vt_slice->buffer_id] = {
              .kind = Impl::BufferLookupEntry::Kind::kAttnVTmp,
              .is_decode = false,
              .index = p,
              .arena_id = vt_slice->arena_id,
              .offset = vt_slice->offset,
              .size_bytes = vt_slice->size_bytes,
          };
          out.v_tmp_gpu_address = vt_slice->gpu_address;
        }
      }
      output_slots.push_back(out);
    }

    staging_slots.reserve(planned_slots);
    for (std::uint32_t s = 0; s < planned_slots; ++s) {
      auto p_slice = resolve_scratch_slice(state, program.params_buffer_ids[s],
                                           true, "dispatch_params");
      if (!p_slice) {
        return std::unexpected(p_slice.error());
      }
      auto t_slice = resolve_scratch_slice(
          state, program.token_ids_buffer_ids[s], true, "token_ids");
      if (!t_slice) {
        return std::unexpected(t_slice.error());
      }
      if (auto ok = check_and_record_slice(
              *p_slice, "planned Metal params staging overlaps physically");
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_and_record_slice(
              *t_slice, "planned Metal token-ID staging overlaps physically");
          !ok) {
        return std::unexpected(ok.error());
      }
      buffer_lookup[p_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kParams,
          .index = s,
          .arena_id = p_slice->arena_id,
          .offset = p_slice->offset,
          .size_bytes = p_slice->size_bytes,
      };
      buffer_lookup[t_slice->buffer_id] = {
          .kind = Impl::BufferLookupEntry::Kind::kTokenIds,
          .index = s,
          .arena_id = t_slice->arena_id,
          .offset = t_slice->offset,
          .size_bytes = t_slice->size_bytes,
      };

      typename Impl::StagingSlot stg;
      stg.params_buffer_id = p_slice->buffer_id;
      stg.token_ids_buffer_id = t_slice->buffer_id;
      stg.params_gpu_address = p_slice->gpu_address;
      stg.token_ids_gpu_address = t_slice->gpu_address;
      stg.params_cpu_ptr = p_slice->cpu_ptr;
      stg.token_ids_cpu_ptr = t_slice->cpu_ptr;

      if (has_gathered) {
        auto g_slice =
            resolve_scratch_slice(state, program.gathered_input_buffer_ids[s],
                                  false, "gathered_input");
        if (!g_slice) {
          return std::unexpected(g_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *g_slice, "planned Metal gather scratch overlaps physically");
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[g_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kGatheredInput,
            .index = s,
            .arena_id = g_slice->arena_id,
            .offset = g_slice->offset,
            .size_bytes = g_slice->size_bytes,
        };
        stg.gathered_input_buffer_id = g_slice->buffer_id;
        stg.gathered_input_buffer = g_slice->buffer;
        stg.gathered_input_offset = g_slice->offset;
        stg.gathered_input_gpu_address = g_slice->gpu_address;
      }
      if (is_attention) {
        auto am_slice = resolve_scratch_slice(state, am.attn_meta_buffer_ids[s],
                                              true, "attn_meta_staging");
        if (!am_slice) {
          return std::unexpected(am_slice.error());
        }
        if (auto ok = check_and_record_slice(
                *am_slice,
                "planned Metal attention metadata overlaps physically");
            !ok) {
          return std::unexpected(ok.error());
        }
        buffer_lookup[am_slice->buffer_id] = {
            .kind = Impl::BufferLookupEntry::Kind::kAttnMeta,
            .index = s,
            .arena_id = am_slice->arena_id,
            .offset = am_slice->offset,
            .size_bytes = am_slice->size_bytes,
        };
        stg.attn_meta_buffer_id = am_slice->buffer_id;
        stg.attn_meta_gpu_address = am_slice->gpu_address;
        stg.attn_meta_cpu_ptr = am_slice->cpu_ptr;
      }
      staging_slots.push_back(stg);
    }

    if (is_attention) {
      if (auto ok = populate_attention_decode_slots<Impl>(
              state, am, bindings, need_cpu_visible_outputs,
              check_and_record_slice, buffer_lookup, decode_output_slots,
              decode_staging_slots);
          !ok) {
        return std::unexpected(ok.error());
      }
    }
  }  // !is_decoder

  const ScopedAutoreleasePool pool;
  auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
  if (!mtl_device || mtl_device->registryID() != live_dev->registry_id) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kNotFound,
        "live Metal device unavailable for executor creation");
  }

  auto queue = own_mtl(mtl_device->newMTL4CommandQueue());
  if (!queue) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIo,
                          "failed to create MTL4CommandQueue");
  }
  NS::Error* ns_err = nullptr;

  const std::uint32_t handoff_copy_rows =
      program.use_handoff_leases ? program.max_batch_tokens : 0U;
  const std::uint64_t per_slot_budget =
      detail::planned_command_slot_metal_bytes(detail::CommandSlotBudgetInput{
          .dispatch_count = cap.max_encoded_dispatches,
          .handoff_copy_rows = handoff_copy_rows,
          .command_buffers_per_slot = cap.command_buffers_per_slot,
      });
  const std::uint64_t total_slot_budget =
      static_cast<std::uint64_t>(effective_slots) * per_slot_budget;
  std::uint64_t total_primed_command_heap = 0;

  std::vector<typename Impl::CommandSlot> slots;
  slots.reserve(effective_slots);
  for (std::uint32_t i = 0; i < effective_slots; ++i) {
    typename Impl::CommandSlot slot;
    slot.allocator = own_mtl(mtl_device->newCommandAllocator());
    slot.command_buffer = own_mtl(mtl_device->newCommandBuffer());

    auto at_desc = own_mtl(MTL4::ArgumentTableDescriptor::alloc()->init());
    if (!slot.allocator || !slot.command_buffer || !at_desc) {
      return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                            "failed to allocate Metal 4 slot command objects");
    }
    at_desc->setMaxBufferBindCount(kMaxBufferBindings);
    at_desc->setInitializeBindings(false);
    ns_err = nullptr;
    slot.arg_table =
        own_mtl(mtl_device->newArgumentTable(at_desc.get(), &ns_err));
    if (!slot.arg_table) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kResourceExhausted,
          "failed to create MTL4ArgumentTable: " + ns_error_str(ns_err));
    }

    slot.commit_options = own_mtl(MTL4::CommitOptions::alloc()->init());
    if (!slot.commit_options) {
      return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                            "failed to allocate MTL4CommitOptions");
    }

    const std::uint32_t num_cbs = cap.command_buffers_per_slot;
    slot.commit_cb_ptrs.resize(num_cbs, nullptr);
    slot.commit_cb_ptrs[0] = slot.command_buffer.get();
    if (num_cbs > 1U) {
      slot.extra_allocators.reserve(num_cbs - 1U);
      slot.extra_command_buffers.reserve(num_cbs - 1U);
      for (std::uint32_t g = 1U; g < num_cbs; ++g) {
        auto extra_alloc = own_mtl(mtl_device->newCommandAllocator());
        auto extra_cb = own_mtl(mtl_device->newCommandBuffer());
        if (!extra_alloc || !extra_cb) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kResourceExhausted,
              "failed to allocate grouped Metal 4 command buffer or allocator");
        }
        slot.commit_cb_ptrs[g] = extra_cb.get();
        slot.extra_allocators.push_back(std::move(extra_alloc));
        slot.extra_command_buffers.push_back(std::move(extra_cb));
      }
    }
    const std::uint32_t max_pt_active =
        is_decoder ? (dm.max_sequences * dm.physical_group_count)
                   : (is_attention ? am.max_sequences : 0U);
    if (max_pt_active > 0U) {
      slot.active_pt_slots.assign(max_pt_active, 0U);
    }
    if (is_decoder) {
      slot.cow_copies.resize(bindings.decoder.max_cow_copies);
      slot.row_pgs.assign(static_cast<std::size_t>(dm.max_sequences) *
                              static_cast<std::size_t>(dm.physical_group_count),
                          nullptr);
    }

    const std::uint32_t init_out = i % planned_pairs;
    const std::uint32_t init_stg = i % planned_slots;
    const auto& os = output_slots[init_out];
    const auto& ss = staging_slots[init_stg];

    auto resolve_init_addr = [&](StepBufferSlot s) noexcept -> MTL::GPUAddress {
      switch (s) {
        case StepBufferSlot::kResidualOut:
        case StepBufferSlot::kResidualA:
          return os.residual_gpu_address;
        case StepBufferSlot::kResidualB:
          return os.residual_b_gpu_address;
        case StepBufferSlot::kNormOut:
          return os.norm_out_gpu_address;
        case StepBufferSlot::kPrimaryOut:
          return os.primary_gpu_address;
        case StepBufferSlot::kSecondaryOut:
        case StepBufferSlot::kAttnOutScratch:
          return os.secondary_gpu_address;
        case StepBufferSlot::kExternalInput:
          return bindings.external_input_gpu;
        case StepBufferSlot::kGatheredInput:
          return ss.gathered_input_gpu_address;
        case StepBufferSlot::kAttnQkvScratch:
          return os.qkv_scratch_gpu_address;
        case StepBufferSlot::kAttnQScratch:
          return os.q_scratch_gpu_address;
        case StepBufferSlot::kAttnBranchOut:
          return os.attn_branch_out_gpu_address;
        case StepBufferSlot::kFfnBranchOut:
          return os.ffn_branch_out_gpu_address;
        case StepBufferSlot::kGateUpScratch:
          return os.gate_up_scratch_gpu_address;
        case StepBufferSlot::kFfnActScratch:
          return os.ffn_act_scratch_gpu_address;
        case StepBufferSlot::kNone:
          return 0;
      }
      return 0;
    };

    // Establish full command-allocator internal encoding heap capacity before
    // accepting requests by encoding one uncommitted submission (across all
    // grouped command buffers if any) matching the program's largest dispatch
    // structure at `max_batch_tokens`, then resetting the allocator (zero GPU
    // commit).
    auto get_prime_cb = [&](std::uint32_t g) noexcept -> MTL4::CommandBuffer* {
      return g == 0U ? slot.command_buffer.get()
                     : slot.extra_command_buffers[g - 1U].get();
    };
    auto get_prime_alloc =
        [&](std::uint32_t g) noexcept -> MTL4::CommandAllocator* {
      return g == 0U ? slot.allocator.get()
                     : slot.extra_allocators[g - 1U].get();
    };
    std::uint32_t prime_cb_group = 0U;
    MTL4::CommandBuffer* prime_cb = get_prime_cb(0U);
    slot.allocator->reset();
    for (auto& ea : slot.extra_allocators) {
      ea->reset();
    }
    prime_cb->beginCommandBuffer(get_prime_alloc(0U));
    MTL4::ComputeCommandEncoder* prime_enc = prime_cb->computeCommandEncoder();
    prime_enc->setArgumentTable(slot.arg_table.get());

    if (is_decoder) {
      prime_enc->setComputePipelineState(
          asset->pipeline(dm.cow_copy_pipeline_id));
      const std::uint32_t cow_n = bindings.decoder.max_cow_copies;
      const MTL::GPUAddress dummy_pool =
          bindings.decoder.cow_batches.empty()
              ? ss.attn_meta_gpu_address
              : bindings.decoder.cow_batches.front().pool_gpu;
      for (std::uint32_t c = 0; c < cow_n; ++c) {
        slot.arg_table->setAddress(ss.attn_meta_gpu_address, 0);
        slot.arg_table->setAddress(ss.attn_meta_gpu_address + 64ULL, 1);
        slot.arg_table->setAddress(dummy_pool, 3);
        prime_enc->dispatchThreadgroups(
            MTL::Size::Make(1, cap.cow_planes_per_copy, 1),
            MTL::Size::Make(256, 1, 1));
      }
      if (cow_n > 0U) {
        prime_enc->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
      }
    } else if (is_attention) {
      // Prime worst-case CoW partial-tail dispatches (2 planes per row).
      prime_enc->setComputePipelineState(
          asset->pipeline(am.cow_copy_pipeline_id));
      for (std::uint32_t c = 0; c < am.max_sequences; ++c) {
        slot.arg_table->setAddress(ss.attn_meta_gpu_address, 0);
        slot.arg_table->setAddress(ss.attn_meta_gpu_address + 64ULL, 1);
        slot.arg_table->setAddress(bindings.attn.k_pool_gpu, 3);
        prime_enc->dispatchThreadgroups(MTL::Size::Make(1, 2, 1),
                                        MTL::Size::Make(256, 1, 1));
      }
      prime_enc->barrierAfterEncoderStages(
          MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    }

    for (std::size_t d = 0; d < program.dispatches.size(); ++d) {
      const DispatchStepSpec& step = program.dispatches[d];
      const std::uint32_t target_g =
          (num_cbs > 1U && step.command_buffer_group < num_cbs)
              ? step.command_buffer_group
              : 0U;
      if (target_g != prime_cb_group) {
        while (prime_cb_group < target_g) {
          prime_enc->barrierAfterStages(MTL::StageDispatch | MTL::StageBlit,
                                        MTL::StageDispatch | MTL::StageBlit,
                                        MTL4::VisibilityOptionDevice);
          prime_enc->endEncoding();
          prime_cb->endCommandBuffer();
          ++prime_cb_group;
          prime_cb = get_prime_cb(prime_cb_group);
          prime_cb->beginCommandBuffer(get_prime_alloc(prime_cb_group));
          prime_enc = prime_cb->computeCommandEncoder();
          prime_enc->barrierAfterQueueStages(
              MTL::StageDispatch | MTL::StageBlit,
              MTL::StageDispatch | MTL::StageBlit,
              MTL4::VisibilityOptionDevice);
          prime_enc->setArgumentTable(slot.arg_table.get());
        }
      } else if (step.barrier_before) {
        prime_enc->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
      }
      switch (step.kind) {
        case DispatchStepKind::kEmbeddingGather:
        case DispatchStepKind::kRmsNorm:
        case DispatchStepKind::kFusedEmbeddingRmsNorm:
        case DispatchStepKind::kResidualAdd:
        case DispatchStepKind::kFusedResidualRmsNorm:
          slot.arg_table->setAddress(ss.params_gpu_address, kBindingParams);
          slot.arg_table->setAddress(ss.token_ids_gpu_address,
                                     kBindingTokenIds);
          slot.arg_table->setAddress(bindings.embed_weight_gpu,
                                     kBindingEmbedWeight);
          slot.arg_table->setAddress(bindings.step_norm_weight_gpu[d] != 0ULL
                                         ? bindings.step_norm_weight_gpu[d]
                                         : bindings.norm_weight_gpu,
                                     kBindingNormWeight);
          slot.arg_table->setAddress(os.residual_gpu_address,
                                     kBindingResidualOut);
          slot.arg_table->setAddress(os.norm_out_gpu_address, kBindingNormOut);
          prime_enc->setComputePipelineState(asset->pipeline(step.pipeline_id));
          prime_enc->dispatchThreadgroups(
              MTL::Size::Make(program.max_batch_tokens, 1, 1),
              MTL::Size::Make(step.threads_per_group, 1, 1));
          break;
        case DispatchStepKind::kDenseLinear: {
          const RowRangeVariant* rr =
              find_row_range(step, program.max_batch_tokens);
          if (rr == nullptr) {
            rr = &step.row_ranges.back();
          }
          MTL::GPUAddress in_addr = resolve_init_addr(step.input_slot);
          if (program.use_handoff_leases) {
            if (program.max_batch_tokens > 1U) {
              const std::uint64_t row_bytes =
                  static_cast<std::uint64_t>(step.input_dim) * 2ULL;
              for (std::uint32_t r = 0; r < program.max_batch_tokens; ++r) {
                const auto& hs = handoff_slots[r];
                prime_enc->copyFromBuffer(
                    hs.buffer, hs.offset, ss.gathered_input_buffer,
                    ss.gathered_input_offset +
                        static_cast<std::uint64_t>(r) * row_bytes,
                    row_bytes);
              }
              prime_enc->barrierAfterEncoderStages(
                  MTL::StageBlit, MTL::StageDispatch,
                  MTL4::VisibilityOptionDevice);
              in_addr = ss.gathered_input_gpu_address;
            } else {
              in_addr = handoff_slots[0].gpu_address;
            }
          } else if (step.gather_pipeline_id != UINT32_MAX) {
            slot.arg_table->setAddress(in_addr, kLinearBindingInput);
            slot.arg_table->setAddress(ss.gathered_input_gpu_address,
                                       kLinearBindingOutput);
            slot.arg_table->setAddress(ss.params_gpu_address,
                                       kLinearBindingParams);
            slot.arg_table->setAddress(ss.token_ids_gpu_address,
                                       kLinearBindingRowIndices);
            prime_enc->setComputePipelineState(
                asset->pipeline(step.gather_pipeline_id));
            const std::uint32_t g_tg =
                program.pipelines[step.gather_pipeline_id].threads_per_group;
            prime_enc->dispatchThreadgroups(
                MTL::Size::Make(program.max_batch_tokens, 1, 1),
                MTL::Size::Make(g_tg, 1, 1));
            prime_enc->barrierAfterEncoderStages(MTL::StageDispatch,
                                                 MTL::StageDispatch,
                                                 MTL4::VisibilityOptionDevice);
            in_addr = ss.gathered_input_gpu_address;
          }
          slot.arg_table->setAddress(in_addr, kLinearBindingInput);
          slot.arg_table->setAddress(bindings.step_weight_gpu[d],
                                     kLinearBindingWeight);
          slot.arg_table->setAddress(resolve_init_addr(step.output_slot),
                                     kLinearBindingOutput);
          slot.arg_table->setAddress(ss.params_gpu_address,
                                     kLinearBindingParams);
          slot.arg_table->setAddress(ss.token_ids_gpu_address,
                                     kLinearBindingRowIndices);
          const std::uint32_t gx =
              (step.output_dim + rr->tile_n - 1U) / rr->tile_n;
          const std::uint32_t gy =
              (program.max_batch_tokens + rr->tile_m - 1U) / rr->tile_m;
          prime_enc->setComputePipelineState(asset->pipeline(rr->pipeline_id));
          prime_enc->dispatchThreadgroups(
              MTL::Size::Make(gx, gy, 1),
              MTL::Size::Make(rr->threads_per_group, 1, 1));
          break;
        }
        case DispatchStepKind::kSwiGluActivation: {
          slot.arg_table->setAddress(resolve_init_addr(step.input_slot),
                                     kLinearBindingInput);
          slot.arg_table->setAddress(resolve_init_addr(step.output_slot),
                                     kLinearBindingOutput);
          slot.arg_table->setAddress(ss.params_gpu_address,
                                     kLinearBindingParams);
          const std::uint32_t gx =
              (step.output_dim + step.threads_per_group - 1U) /
              step.threads_per_group;
          prime_enc->setComputePipelineState(asset->pipeline(step.pipeline_id));
          prime_enc->dispatchThreadgroups(
              MTL::Size::Make(gx, program.max_batch_tokens, 1),
              MTL::Size::Make(step.threads_per_group, 1, 1));
          break;
        }
        case DispatchStepKind::kAttentionPrep: {
          const std::uint32_t pf_id =
              is_decoder ? dm.layers[step.layer_index].prep_fused_pipeline_id
                         : am.prep_fused_pipeline_id;
          const std::uint32_t pn_id =
              is_decoder ? dm.layers[step.layer_index].prep_norm_pipeline_id
                         : am.prep_norm_pipeline_id;
          const std::uint32_t pr_id =
              is_decoder ? dm.layers[step.layer_index].prep_rope_pipeline_id
                         : am.prep_rope_pipeline_id;
          const std::uint32_t pk_id =
              is_decoder ? dm.layers[step.layer_index].prep_kv_write_pipeline_id
                         : am.prep_kv_write_pipeline_id;
          const std::uint32_t nqh =
              is_decoder ? dm.layers[step.layer_index].num_q_heads
                         : am.num_q_heads;
          const std::uint32_t nkvh =
              is_decoder ? dm.layers[step.layer_index].num_kv_heads
                         : am.num_kv_heads;
          const std::uint32_t rdim =
              is_decoder ? dm.layers[step.layer_index].rope_dim : am.rope_dim;
          const bool prod = is_decoder
                                ? dm.layers[step.layer_index].is_kv_producer
                                : am.is_kv_producer;
          if (pf_id != UINT32_MAX) {
            for (std::uint32_t b = 0; b < 10U; ++b) {
              slot.arg_table->setAddress(ss.params_gpu_address, b);
            }
            const std::uint32_t tg = program.pipelines[pf_id].threads_per_group;
            prime_enc->setComputePipelineState(asset->pipeline(pf_id));
            prime_enc->dispatchThreadgroups(
                MTL::Size::Make(nqh + 2U * nkvh, program.max_batch_tokens, 1),
                MTL::Size::Make(tg, 1, 1));
          } else {
            for (std::uint32_t b = 0; b < 9U; ++b) {
              slot.arg_table->setAddress(ss.params_gpu_address, b);
            }
            prime_enc->setComputePipelineState(asset->pipeline(pn_id));
            prime_enc->dispatchThreadgroups(
                MTL::Size::Make(nqh + 2U * nkvh, program.max_batch_tokens, 1),
                MTL::Size::Make(program.pipelines[pn_id].threads_per_group, 1,
                                1));
            if (rdim > 0U) {
              prime_enc->barrierAfterEncoderStages(
                  MTL::StageDispatch, MTL::StageDispatch,
                  MTL4::VisibilityOptionDevice);
              prime_enc->setComputePipelineState(asset->pipeline(pr_id));
              prime_enc->dispatchThreadgroups(
                  MTL::Size::Make(nqh + nkvh, program.max_batch_tokens, 1),
                  MTL::Size::Make(program.pipelines[pr_id].threads_per_group, 1,
                                  1));
            }
            if (prod) {
              prime_enc->barrierAfterEncoderStages(
                  MTL::StageDispatch, MTL::StageDispatch,
                  MTL4::VisibilityOptionDevice);
              prime_enc->setComputePipelineState(asset->pipeline(pk_id));
              prime_enc->dispatchThreadgroups(
                  MTL::Size::Make(nkvh, program.max_batch_tokens, 1),
                  MTL::Size::Make(program.pipelines[pk_id].threads_per_group, 1,
                                  1));
            }
          }
          break;
        }
        case DispatchStepKind::kAttentionCore: {
          const std::uint32_t pre_id =
              is_decoder ? dm.layers[step.layer_index].prefill_pipeline_id
                         : am.prefill_pipeline_id;
          const std::uint32_t sp_id =
              is_decoder ? dm.layers[step.layer_index].decode_split_pipeline_id
                         : am.decode_split_pipeline_id;
          const std::uint32_t mg_id =
              is_decoder ? dm.layers[step.layer_index].decode_merge_pipeline_id
                         : am.decode_merge_pipeline_id;
          const std::uint32_t msp =
              is_decoder ? dm.layers[step.layer_index].max_split_kv_partitions
                         : am.max_split_kv_partitions;
          const std::uint32_t nqh =
              is_decoder ? dm.layers[step.layer_index].num_q_heads
                         : am.num_q_heads;
          const std::uint32_t mseq =
              is_decoder ? dm.max_sequences : am.max_sequences;
          for (std::uint32_t b = 0; b < 10U; ++b) {
            slot.arg_table->setAddress(ss.params_gpu_address, b);
          }
          if (sp_id != UINT32_MAX && mg_id != UINT32_MAX) {
            prime_enc->setComputePipelineState(asset->pipeline(sp_id));
            prime_enc->dispatchThreadgroups(
                MTL::Size::Make(std::max<std::uint32_t>(1U, msp), nqh, mseq),
                MTL::Size::Make(program.pipelines[sp_id].threads_per_group, 1,
                                1));
            prime_enc->barrierAfterEncoderStages(MTL::StageDispatch,
                                                 MTL::StageDispatch,
                                                 MTL4::VisibilityOptionDevice);
            prime_enc->setComputePipelineState(asset->pipeline(mg_id));
            prime_enc->dispatchThreadgroups(
                MTL::Size::Make(nqh, mseq, 1),
                MTL::Size::Make(program.pipelines[mg_id].threads_per_group, 1,
                                1));
          } else {
            prime_enc->setComputePipelineState(asset->pipeline(pre_id));
            prime_enc->dispatchThreadgroups(
                MTL::Size::Make(program.max_batch_tokens, nqh, mseq),
                MTL::Size::Make(program.pipelines[pre_id].threads_per_group, 1,
                                1));
          }
          break;
        }
      }
    }
#ifdef METALLM_DIAGNOSTICS
    if (is_decoder && bindings.has_decoder_diag_capture &&
        os.residual_buffer != nullptr && os.diag_layer_in.buffer != nullptr) {
      const std::uint64_t cb =
          static_cast<std::uint64_t>(program.max_batch_tokens) *
          static_cast<std::uint64_t>(program.hidden_size) * 2ULL;
      for (int c = 0; c < 6; ++c) {
        prime_enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageBlit,
                                             MTL4::VisibilityOptionDevice);
        prime_enc->copyFromBuffer(os.residual_buffer, os.residual_offset,
                                  os.diag_layer_in.buffer,
                                  os.diag_layer_in.offset, cb);
        prime_enc->barrierAfterEncoderStages(MTL::StageBlit, MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
      }
    }
#endif
    prime_enc->endEncoding();
    prime_cb->endCommandBuffer();
    slot.allocator->reset();
    for (auto& ea : slot.extra_allocators) {
      ea->reset();
    }

    if (bindings.cache_single_table) {
      slot.bound_output_slot = init_out;
      slot.bound_staging_slot = init_stg;
    }

    if (program.use_handoff_leases) {
      slot.projected_turn_ids.assign(program.max_batch_tokens, 0ULL);
    }

    total_primed_command_heap +=
        static_cast<std::uint64_t>(slot.allocator->allocatedSize());
    for (const auto& ea : slot.extra_allocators) {
      total_primed_command_heap +=
          static_cast<std::uint64_t>(ea->allocatedSize());
    }
    slots.push_back(std::move(slot));
  }

  if (total_primed_command_heap > total_slot_budget) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "primed Metal 4 command-allocator heap capacity (" +
                              std::to_string(total_primed_command_heap) +
                              " B) exceeds reserved command-slot budget (" +
                              std::to_string(total_slot_budget) + " B)");
  }

  auto rs_desc = own_mtl(MTL::ResidencySetDescriptor::alloc()->init());
  if (!rs_desc) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTLResidencySetDescriptor");
  }
  rs_desc->setInitialCapacity(std::max<std::size_t>(1U, state.buffers.size()));
  ns_err = nullptr;
  auto residency = own_mtl(mtl_device->newResidencySet(rs_desc.get(), &ns_err));
  if (!residency) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kResourceExhausted,
        "failed to create MTLResidencySet: " + ns_error_str(ns_err));
  }
  for (MTL::Buffer* buf : state.buffers) {
    if (buf != nullptr) {
      residency->addAllocation(buf);
    }
  }
  residency->commit();
  residency->requestResidency();
  queue->addResidencySet(residency.get());

  const bool stop_at_segment_boundary =
      !params.scoped_attention && !params.scoped_decoder &&
      program.segment_mode != SegmentExecutionMode::kBenchmarkSegment;
  const bool allow_prefill_decode_overlap =
      state.plan.scratch_layout().prefill_decode_overlap;

  auto core = std::make_shared<typename Impl::Core>(
      std::move(prepared_model), std::move(asset), std::move(shared),
      std::move(mtl_device), std::move(queue), std::move(residency),
      effective_max_in_flight, allow_prefill_decode_overlap,
      std::move(bindings), std::move(buffer_lookup), std::move(handoff_slots),
      std::move(output_slots), std::move(staging_slots),
      std::move(decode_output_slots), std::move(decode_staging_slots),
      std::move(slots), last_gpu_us, stop_at_segment_boundary
#ifdef METALLM_DIAGNOSTICS
      ,
      capture_sink
#endif
  );
  core->wire_slot_feedback_handlers();
  return std::make_shared<Impl>(std::move(core));
}

Result<void> write_handoff_row_impl(
    const runtime::PreparedModel& prepared_model,
    const inference::BatchScratchLease& lease,
    std::span<const std::byte> row_bf16) noexcept {
  const runtime::PreparedModel::State& state =
      runtime::preparation_internal::PreparedModelAccess::state(prepared_model);
  const std::uint64_t expected_bytes =
      static_cast<std::uint64_t>(state.model.hidden_size) * 2ULL;
  if (expected_bytes == 0 || row_bf16.size() != expected_bytes) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "handoff row byte length must equal hidden_size * 2");
  }
  if (lease.target != runtime::ExecutionTarget::kMetal ||
      lease.phase != runtime::ExecutionPhase::kHandoff) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "handoff write requires a Metal ExecutionPhase::kHandoff lease");
  }
  const runtime::ScratchPlacement* placement = nullptr;
  for (const runtime::ScratchPlacement& p :
       state.plan.scratch_layout().placements) {
    if (p.buffer_id == lease.buffer_id) {
      placement = &p;
      break;
    }
  }
  if (placement == nullptr || placement->phase != lease.phase ||
      placement->target != lease.target ||
      placement->arena_id != lease.arena_id ||
      placement->offset != lease.offset ||
      placement->size_bytes != lease.size_bytes ||
      placement->size_bytes < expected_bytes) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "handoff lease does not match a planned Metal handoff placement");
  }
  const runtime::PreparedScratchArena* arena = nullptr;
  for (const runtime::PreparedScratchArena& a : state.scratch_arenas) {
    if (a.arena_id == placement->arena_id) {
      arena = &a;
      break;
    }
  }
  if (arena == nullptr || !arena->metal_resident || !arena->cpu_visible ||
      arena->buffer >= state.buffers.size() ||
      state.buffers[arena->buffer] == nullptr) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "planned Metal handoff arena is not CPU-visible");
  }
  MTL::Buffer* buf = state.buffers[arena->buffer];
  if (buf->contents() == nullptr ||
      !internal::range_within(placement->offset, expected_bytes,
                              buf->length())) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kIntegrity,
        "planned Metal handoff placement is out of bounds");
  }
  std::memcpy(static_cast<std::byte*>(buf->contents()) + placement->offset,
              row_bf16.data(), expected_bytes);
  return {};
}

}  // namespace

// Production scoped runner binding `PreparedModel` schedules and
// `scheduler_internal` scratch-lease ownership onto `MetalBatchExecutor`.
struct AttentionSegmentRunner::State {
  struct SubSlot {
    bool in_use = false;
    runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
    std::uint64_t submission_id = 0;
    std::uint64_t lease_tag = 0;
    std::uint32_t output_slot_index = 0;
    std::uint32_t total_valid_tokens = 0;
    std::span<std::byte> output_dst;
    runtime::PreparedModel::ActiveUse active_use;
    std::shared_ptr<State> in_flight_state;
    AttentionSegmentCallback callback = nullptr;
    void* callback_ctx = nullptr;
    std::vector<inference::BatchRow> rows;
    std::vector<inference::BatchPhysicalGroupBinding> pgs;
    std::vector<inference::BatchRowOutcome> outcomes;
    std::vector<std::uint32_t> lease_indices;
    std::vector<inference::BatchScratchLease> leases;
    std::size_t row_count = 0;
  };

  struct OutputBacking {
    std::uint32_t buffer_id = 0;
    const std::byte* cpu_ptr = nullptr;
    std::uint64_t capacity_bytes = 0;
  };

  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  std::shared_ptr<const PreparedMetalProgramAsset> asset;
  std::shared_ptr<SharedMetalMutableState> shared;
  std::shared_ptr<const inference::BatchExecutor> executor;
  const runtime::PhaseSchedule* prefill_schedule = nullptr;
  const runtime::PhaseSchedule* decode_schedule = nullptr;
  bool allow_prefill_decode_overlap = false;
  std::uint32_t max_in_flight = 1;
  std::uint32_t max_sequences = 1;
  std::uint32_t max_batch_tokens = 1;
  std::uint32_t max_decode_tokens = 1;
  std::uint32_t page_tokens = 16;
  std::uint32_t hidden_size = 0;
  std::uint32_t physical_group_id = 0;

  std::byte* external_input_cpu = nullptr;
  std::uint32_t external_input_rows = 0;
  std::uint32_t external_input_dim = 0;
  std::uint64_t external_input_capacity = 0;

  std::vector<OutputBacking> prefill_primary_outputs;
  std::vector<OutputBacking> decode_primary_outputs;

  mutable std::mutex mutex;
  mutable std::condition_variable drain_cv;
  mutable std::vector<SubSlot> sub_slots;
  mutable std::uint64_t next_submission_id = 1;
  mutable std::uint32_t in_flight_count = 0;
  mutable std::uint32_t active_callbacks = 0;
  bool shutting_down = false;

  void drain_on_handle_destroy() noexcept {
    const bool on_cb = ActiveCallbackScope::is_active(this);
    {
      std::unique_lock lock(mutex);
      shutting_down = true;
      if (!on_cb) {
        drain_cv.wait(lock, [this]() noexcept {
          return in_flight_count == 0 && active_callbacks == 0;
        });
      }
    }
    if (!on_cb) {
      executor.reset();
      asset.reset();
      shared.reset();
      prepared_model.reset();
    }
  }

  static void on_completion_trampoline(
      void* ctx, inference::BatchSubmissionKey key,
      const inference::BatchCompletionStatus& status) noexcept {
    if (ctx != nullptr) {
      static_cast<State*>(ctx)->on_completion(key, status);
    }
  }

  static const inference::BatchExecutor* executor_of(
      const AttentionSegmentRunner& runner) noexcept {
    return runner.state_ ? runner.state_->executor.get() : nullptr;
  }

  void on_completion(inference::BatchSubmissionKey key,
                     const inference::BatchCompletionStatus& status) noexcept {
    // Declared first so `State` stays alive past the epilogue unlock even if
    // the user callback releases the last `AttentionSegmentRunner` handle.
    std::shared_ptr<State> self_guard;
    AttentionSegmentCallback cb = nullptr;
    void* cb_ctx = nullptr;
    Result<void> result{};

    {
      const std::scoped_lock lock(mutex, shared->mutex);
      if (key.slot >= sub_slots.size()) {
        return;
      }
      SubSlot& sl = sub_slots[key.slot];
      if (!sl.in_use || sl.submission_id != key.id) {
        return;
      }
      self_guard = std::move(sl.in_flight_state);

      bool any_row_error = false;
      for (std::size_t i = 0; i < sl.row_count; ++i) {
        if (sl.outcomes[i].has_error) {
          any_row_error = true;
          break;
        }
      }
      if (!status.ok || any_row_error) {
        result = internal::fail_static(
            Stage::kInference, status.ok ? ErrorCode::kIo : status.error_code,
            "Metal 4 attention segment execution failed", status.retryability);
      } else if (!sl.output_dst.empty()) {
        const auto& outs = (sl.phase == runtime::ExecutionPhase::kDecode)
                               ? decode_primary_outputs
                               : prefill_primary_outputs;
        if (sl.output_slot_index >= outs.size() ||
            outs[sl.output_slot_index].cpu_ptr == nullptr ||
            sl.output_dst.size() > outs[sl.output_slot_index].capacity_bytes) {
          result = internal::fail_static(
              Stage::kInference, ErrorCode::kIntegrity,
              "planned Metal attention output buffer is unavailable for copy");
        } else {
          // Copy completed output slice while the exclusive output lease is
          // still held so concurrent submissions cannot overwrite it.
          std::memcpy(sl.output_dst.data(), outs[sl.output_slot_index].cpu_ptr,
                      sl.output_dst.size());
        }
      }

      inference::scheduler_internal::release_scratch_lease_tag(
          shared->runner_placements, sl.lease_tag);
      if (sl.phase == runtime::ExecutionPhase::kDecode) {
        if (shared->runner_decode_leases > 0U) {
          --shared->runner_decode_leases;
        }
      } else if (shared->runner_prefill_leases > 0U) {
        --shared->runner_prefill_leases;
      }
      sl.active_use.release();
      cb = sl.callback;
      cb_ctx = sl.callback_ctx;
      sl.callback = nullptr;
      sl.callback_ctx = nullptr;
      sl.output_dst = {};
      sl.lease_tag = 0;
      sl.submission_id = 0;
      sl.in_use = false;
      if (in_flight_count > 0) {
        --in_flight_count;
      }
      ++active_callbacks;
    }

    if (cb != nullptr) {
      const ActiveCallbackScope cb_scope(this);
      cb(cb_ctx, result);
    }

    {
      const std::scoped_lock lock(mutex);
      if (active_callbacks > 0) {
        --active_callbacks;
      }
      drain_cv.notify_all();
    }
  }
};

namespace {

Result<std::shared_ptr<AttentionSegmentRunner>> create_attention_runner_impl(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    std::shared_ptr<const inference::BatchExecutor> executor) {
  if (!prepared_model || !executor) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "AttentionSegmentRunner requires PreparedModel and BatchExecutor");
  }
  const runtime::PreparedModel::State& pstate =
      runtime::preparation_internal::PreparedModelAccess::state(
          *prepared_model);
  std::shared_ptr<const PreparedMetalProgramAsset> asset;
  for (const auto& bound : pstate.bound_programs) {
    if (auto casted =
            std::dynamic_pointer_cast<const PreparedMetalProgramAsset>(bound)) {
      asset = std::move(casted);
      break;
    }
  }
  if (!asset || !asset->program().attention.enabled) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kUnsupported,
        "AttentionSegmentRunner requires a Metal 4 attention PreparedModel");
  }

  const MetalDispatchProgram& program = asset->program();
  const AttentionProgramMeta& am = program.attention;

  std::uint32_t phys_group_id = 0;
  bool found_plane = false;
  for (const runtime::PreparedCachePlane& plane : pstate.cache_planes) {
    if (plane.owner_id == am.kv_owner_id &&
        plane.kind == runtime::CachePlaneKind::kKey) {
      phys_group_id = plane.physical_group_id;
      found_plane = true;
      break;
    }
  }
  if (!found_plane) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "PreparedModel is missing KV cache plane for active attention layer");
  }

  auto state = std::make_shared<AttentionSegmentRunner::State>();
  state->shared = get_or_init_shared_runner_state(pstate);
  state->prepared_model = std::move(prepared_model);
  state->asset = std::move(asset);
  state->executor = std::move(executor);
  state->prefill_schedule =
      &state->prepared_model->plan().select_prefill_schedule(0);
  state->decode_schedule = &state->prepared_model->plan().decode_schedule();
  const runtime::ScratchLayoutPlan& slayout =
      state->prepared_model->plan().scratch_layout();
  state->allow_prefill_decode_overlap = slayout.prefill_decode_overlap;
  state->max_in_flight = std::max<std::uint32_t>(
      1U, state->executor->capabilities().max_in_flight_submissions);
  state->max_sequences = am.max_sequences;
  state->max_batch_tokens = program.max_batch_tokens;
  state->max_decode_tokens = am.max_decode_tokens;
  state->page_tokens = am.page_tokens;
  state->hidden_size = program.hidden_size;
  state->physical_group_id = phys_group_id;

  if (program.external_input_buffer_id != 0U &&
      program.external_input_dim > 0U) {
    auto ext_slice = resolve_scratch_slice(
        pstate, program.external_input_buffer_id, true, "attention_input_x");
    if (!ext_slice) {
      return std::unexpected(ext_slice.error());
    }
    state->external_input_cpu = static_cast<std::byte*>(ext_slice->cpu_ptr);
    state->external_input_rows = program.external_input_rows;
    state->external_input_dim = program.external_input_dim;
    state->external_input_capacity = ext_slice->size_bytes;
  }

  auto resolve_outputs =
      [&](std::span<const std::uint32_t> ids,
          std::vector<AttentionSegmentRunner::State::OutputBacking>& dst)
      -> Result<void> {
    dst.reserve(ids.size());
    for (const std::uint32_t bid : ids) {
      auto sl = resolve_scratch_slice(pstate, bid, false, "attention_output");
      if (!sl) {
        return std::unexpected(sl.error());
      }
      dst.push_back(AttentionSegmentRunner::State::OutputBacking{
          .buffer_id = bid,
          .cpu_ptr = static_cast<const std::byte*>(sl->cpu_ptr),
          .capacity_bytes = sl->size_bytes,
      });
    }
    return {};
  };
  if (auto ok = resolve_outputs(program.primary_out_buffer_ids,
                                state->prefill_primary_outputs);
      !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = resolve_outputs(am.decode_primary_out_buffer_ids,
                                state->decode_primary_outputs);
      !ok) {
    return std::unexpected(ok.error());
  }

  state->sub_slots.resize(state->max_in_flight);
  for (auto& sl : state->sub_slots) {
    sl.rows.resize(state->max_sequences);
    sl.pgs.resize(state->max_sequences);
    sl.outcomes.resize(state->max_sequences);
    sl.lease_indices.reserve(slayout.placements.size());
    sl.leases.reserve(slayout.placements.size());
  }

  return std::make_shared<AttentionSegmentRunner>(std::move(state));
}

}  // namespace

AttentionSegmentRunner::AttentionSegmentRunner(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

AttentionSegmentRunner::~AttentionSegmentRunner() {
  if (state_) {
    state_->drain_on_handle_destroy();
    state_.reset();
  }
}

Result<std::shared_ptr<AttentionSegmentRunner>> AttentionSegmentRunner::create(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalExecutorOptions options) {
  auto params = executor_params(options);
  params.scoped_attention = true;
  auto exec = create_metal_batch_executor_impl<false>(prepared_model, params);
  if (!exec) {
    return std::unexpected(exec.error());
  }
  return create_attention_runner_impl(std::move(prepared_model),
                                      std::move(*exec));
}

std::uint32_t AttentionSegmentRunner::max_in_flight_submissions()
    const noexcept {
  return state_ ? state_->max_in_flight : 0U;
}

Result<void> AttentionSegmentRunner::write_input_rows(
    std::uint32_t start_row,
    std::span<const std::byte> rows_bf16) const noexcept {
  if (!state_ || state_->external_input_cpu == nullptr ||
      state_->external_input_dim == 0U) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "AttentionSegmentRunner does not own a planned attention input buffer");
  }
  const std::uint64_t row_bytes =
      static_cast<std::uint64_t>(state_->external_input_dim) * 2ULL;
  if (rows_bf16.empty() || (rows_bf16.size() % row_bytes) != 0ULL) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "rows_bf16 byte size must be a non-zero multiple of hidden_size * 2");
  }
  const std::uint64_t row_count = rows_bf16.size() / row_bytes;
  if (start_row > state_->external_input_rows ||
      row_count >
          static_cast<std::uint64_t>(state_->external_input_rows) - start_row) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "attention input row range exceeds reserved input capacity");
  }
  const std::uint64_t byte_off =
      static_cast<std::uint64_t>(start_row) * row_bytes;
  if (!internal::range_within(byte_off, rows_bf16.size(),
                              state_->external_input_capacity)) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kIntegrity,
        "planned attention input range is out of bounds");
  }
  const std::scoped_lock lock(state_->shared->mutex);
  if (state_->shared->total_in_flight != 0U ||
      state_->shared->runner_prefill_leases != 0U ||
      state_->shared->runner_decode_leases != 0U) {
    return internal::fail_static(Stage::kInference, ErrorCode::kBusy,
                                 "attention input buffer is in use",
                                 Retryability::kTransient);
  }
  std::memcpy(state_->external_input_cpu + byte_off, rows_bf16.data(),
              rows_bf16.size());
  return {};
}

Result<void> AttentionSegmentRunner::submit(
    const AttentionSegmentRequest& request,
    AttentionSegmentCallback on_complete, void* ctx) const noexcept {
  if (!state_) {
    return internal::fail_static(Stage::kInference, ErrorCode::kInvalidArgument,
                                 "AttentionSegmentRunner is uninitialized");
  }
  const bool is_decode = (request.phase == runtime::ExecutionPhase::kDecode);
  if (!is_decode && request.phase != runtime::ExecutionPhase::kPrefill) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "AttentionSegmentRunner supports ExecutionPhase::kPrefill and "
        "ExecutionPhase::kDecode only");
  }
#ifdef METALLM_DIAGNOSTICS
  const diag::ScopedPhase phase_guard(is_decode ? diag::AllocPhase::kDecode
                                                : diag::AllocPhase::kPrefill);
#endif

  if (on_complete == nullptr) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "attention submission requires a completion callback");
  }
  if (request.rows.empty() || request.rows.size() > state_->max_sequences ||
      request.rows.size() > kMaxAttentionBatchRows) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "AttentionSegmentRequest row count is zero or exceeds max_sequences");
  }

  const std::uint32_t max_phase_tokens =
      is_decode ? state_->max_decode_tokens : state_->max_batch_tokens;
  std::uint32_t total_valid = 0;
  std::uint32_t total_padded = 0;
  std::array<std::uint64_t, (kMaxAttentionBatchRows + 63U) / 64U> seen_slots{};
  for (const AttentionSegmentRow& r : request.rows) {
    if (r.slot_index >= state_->max_sequences) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "AttentionSegmentRow slot_index exceeds max_sequences");
    }
    const std::uint64_t bit = 1ULL << (r.slot_index & 63U);
    std::uint64_t& word = seen_slots[r.slot_index >> 6U];
    if ((word & bit) != 0ULL) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "AttentionSegmentRequest contains duplicate row slot_index");
    }
    word |= bit;
    if (is_decode && r.valid_tokens > 1U) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "decode AttentionSegmentRow valid_tokens must be 0 or 1");
    }
    if (r.valid_tokens > max_phase_tokens - total_valid) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kLimitExceeded,
          "AttentionSegmentRequest valid_tokens exceeds phase capacity");
    }
    total_valid += r.valid_tokens;
    total_padded += std::max(r.padded_tokens, r.valid_tokens);
  }
  if (total_valid == 0U) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "AttentionSegmentRequest contains zero valid tokens");
  }
  if (!request.output_bf16.empty()) {
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(total_valid) *
        static_cast<std::uint64_t>(state_->hidden_size) * 2ULL;
    if (request.output_bf16.size() != expected_bytes) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "AttentionSegmentRequest output_bf16 size must equal "
          "total_valid_tokens * hidden_size * 2");
    }
  }

  const runtime::PhaseSchedule* schedule =
      is_decode ? state_->decode_schedule : state_->prefill_schedule;
  const auto& expected_outs = is_decode ? state_->decode_primary_outputs
                                        : state_->prefill_primary_outputs;

  std::uint32_t chosen_sub_slot = UINT32_MAX;
  std::uint64_t sub_id = 0;
  {
    const std::scoped_lock lock(state_->mutex, state_->shared->mutex);
    if (state_->shutting_down) {
      return internal::fail_static(Stage::kInference, ErrorCode::kCancelled,
                                   "AttentionSegmentRunner is shutting down",
                                   Retryability::kTransient);
    }
    if (!state_->allow_prefill_decode_overlap &&
        ((is_decode && (state_->shared->runner_prefill_leases > 0U ||
                        state_->shared->exec_prefill_in_flight > 0U)) ||
         (!is_decode && (state_->shared->runner_decode_leases > 0U ||
                         state_->shared->exec_decode_in_flight > 0U)))) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kBusy,
          "prefill and decode overlap is not enabled by the execution plan",
          Retryability::kTransient);
    }
    for (std::uint32_t i = 0; i < state_->sub_slots.size(); ++i) {
      if (!state_->sub_slots[i].in_use) {
        chosen_sub_slot = i;
        break;
      }
    }
    if (chosen_sub_slot == UINT32_MAX) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kBusy,
          "AttentionSegmentRunner max_in_flight_submissions reached",
          Retryability::kTransient);
    }

    auto& sl = state_->sub_slots[chosen_sub_slot];
    sl.lease_indices.clear();
    sl.leases.clear();
    const std::uint64_t lease_tag = state_->shared->next_lease_tag++;
    const inference::scheduler_internal::PhaseLeaseTagFilter filter{
        .owner_tag = lease_tag, .allowed_a = lease_tag, .allowed_b = 0};
    if (!inference::scheduler_internal::acquire_phase_scratch_leases(
            state_->shared->runner_placements, request.phase,
            runtime::ExecutionTarget::kMetal, schedule, filter,
            sl.lease_indices, sl.leases,
            /*optional_if_none=*/false)) {
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, lease_tag);
      return internal::fail_static(
          Stage::kInference, ErrorCode::kBusy,
          "no free planned phase scratch leases available",
          Retryability::kTransient);
    }

    std::uint32_t matched_out_slot = UINT32_MAX;
    for (const auto& l : sl.leases) {
      for (std::uint32_t p = 0; p < expected_outs.size(); ++p) {
        if (l.buffer_id == expected_outs[p].buffer_id) {
          matched_out_slot = p;
          break;
        }
      }
      if (matched_out_slot != UINT32_MAX) {
        break;
      }
    }
    if (matched_out_slot == UINT32_MAX) {
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, lease_tag);
      return internal::fail_static(
          Stage::kInference, ErrorCode::kIntegrity,
          "planned phase schedule did not lease an attention output buffer");
    }
    if (!request.output_bf16.empty() &&
        (expected_outs[matched_out_slot].cpu_ptr == nullptr ||
         request.output_bf16.size() >
             expected_outs[matched_out_slot].capacity_bytes)) {
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, lease_tag);
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "planned attention output buffer is not CPU-visible "
          "(set share_attention_output_buffer = true)");
    }

    sub_id = state_->next_submission_id++;
    if (is_decode) {
      ++state_->shared->runner_decode_leases;
    } else {
      ++state_->shared->runner_prefill_leases;
    }
    sl.in_use = true;
    sl.phase = request.phase;
    sl.submission_id = sub_id;
    sl.lease_tag = lease_tag;
    sl.output_slot_index = matched_out_slot;
    sl.total_valid_tokens = total_valid;
    sl.output_dst = request.output_bf16;
    sl.callback = on_complete;
    sl.callback_ctx = ctx;
    sl.active_use = state_->prepared_model->acquire_active_use();
    sl.in_flight_state = state_;
    ++state_->in_flight_count;
  }

  auto& sl = state_->sub_slots[chosen_sub_slot];
  const inference::BatchRowPhase row_phase =
      is_decode ? inference::BatchRowPhase::kDecodeStep
                : inference::BatchRowPhase::kPrefillChunk;
  const std::size_t n = request.rows.size();
  sl.row_count = n;
  for (std::size_t i = 0; i < n; ++i) {
    const AttentionSegmentRow& r = request.rows[i];
    inference::BatchPhysicalGroupBinding pg{};
    pg.physical_group_id = state_->physical_group_id;
    pg.logical_page_tokens = state_->page_tokens;
    pg.page_table_base_logical_page = r.page_table_base_logical_page;
    pg.earliest_retained_token = r.earliest_retained_token;
    pg.page_table_version = r.page_table_version;
    pg.page_table = r.page_table;
    sl.pgs[i] = pg;

    inference::BatchRow br{};
    br.turn_id = r.turn_id;
    br.slot_index = r.slot_index;
    br.phase = row_phase;
    br.input_tokens = r.input_tokens;
    br.start_position = r.start_position;
    br.valid_tokens = r.valid_tokens;
    br.padded_tokens = std::max(r.padded_tokens, r.valid_tokens);
    br.mask_padding_tail = (br.padded_tokens > r.valid_tokens);
    br.private_state.backing_id = r.backing_id;
    br.private_state.kv_block_tokens = state_->page_tokens;
    br.private_state.pending_copies = r.pending_copies;
    sl.rows[i] = br;
    sl.outcomes[i] = inference::BatchRowOutcome{};
  }
  for (std::size_t i = 0; i < n; ++i) {
    sl.rows[i].private_state.physical_groups = std::span(&sl.pgs[i], 1);
  }

  inference::BatchSubmission sub{};
  sub.submission_id = sub_id;
  sub.submission_slot = chosen_sub_slot;
  sub.prepared_model = state_->prepared_model.get();
  sub.schedule = schedule;
  sub.target = runtime::ExecutionTarget::kMetal;
  sub.phase = request.phase;
  sub.total_valid_tokens = total_valid;
  sub.total_padded_tokens = total_padded;
  sub.rows = std::span(sl.rows.data(), n);
  sub.scratch_leases = sl.leases;

  auto comp = inference::scheduler_internal::BatchCompletionFactory::make(
      state_.get(), &State::on_completion_trampoline,
      inference::BatchSubmissionKey{.slot = chosen_sub_slot, .id = sub_id},
      std::span(sl.outcomes.data(), n));

  auto sr = state_->executor->submit_batch(sub, std::move(comp));
  if (!sr) {
    // NOLINTNEXTLINE(bugprone-use-after-move)
    if (static_cast<bool>(comp)) {
      inference::scheduler_internal::BatchCompletionFactory::disarm(comp);
    }
    std::shared_ptr<State> released_state;
    {
      const std::scoped_lock lock(state_->mutex, state_->shared->mutex);
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, sl.lease_tag);
      if (is_decode) {
        if (state_->shared->runner_decode_leases > 0U) {
          --state_->shared->runner_decode_leases;
        }
      } else if (state_->shared->runner_prefill_leases > 0U) {
        --state_->shared->runner_prefill_leases;
      }
      released_state = std::move(sl.in_flight_state);
      sl.active_use.release();
      sl.callback = nullptr;
      sl.callback_ctx = nullptr;
      sl.output_dst = {};
      sl.lease_tag = 0;
      sl.submission_id = 0;
      sl.in_use = false;
      if (state_->in_flight_count > 0) {
        --state_->in_flight_count;
      }
      state_->drain_cv.notify_all();
    }
    return sr;
  }
  return {};
}

Result<void> AttentionSegmentRunner::execute(
    const AttentionSegmentRequest& request) const {
  struct SyncWait {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = true;
    ErrorCode code = ErrorCode::kIo;
    Retryability retryability = Retryability::kPermanent;

    static void on_done(void* ctx, const Result<void>& status) noexcept {
      auto* self = static_cast<SyncWait*>(ctx);
      const std::scoped_lock lock(self->mu);
      self->ok = status.has_value();
      if (!status.has_value()) {
        self->code = status.error().code;
        self->retryability = status.error().retryability;
      }
      self->done = true;
      self->cv.notify_one();
    }
  };

  SyncWait sync;
  if (auto sr = submit(request, &SyncWait::on_done, &sync); !sr) {
    return sr;
  }
  std::unique_lock lock(sync.mu);
  sync.cv.wait(lock, [&]() noexcept { return sync.done; });
  if (!sync.ok) {
    return internal::fail_static(Stage::kInference, sync.code,
                                 "Metal 4 attention segment execution failed",
                                 sync.retryability);
  }
  return {};
}

struct DecoderStackRunner::State {
  struct OutputBacking {
    std::uint32_t buffer_id = 0;
    const std::byte* cpu_ptr = nullptr;
    std::uint64_t capacity_bytes = 0;
  };

  struct SubmissionSlot {
    bool in_use = false;
    runtime::ExecutionPhase phase = runtime::ExecutionPhase::kPrefill;
    std::uint64_t submission_id = 0;
    std::uint64_t lease_tag = 0;
    std::uint32_t output_slot_index = 0;
    std::uint32_t total_valid_tokens = 0;
    std::span<std::byte> output_dst;
    DecoderStackCallback callback = nullptr;
    void* callback_ctx = nullptr;
    runtime::PreparedModel::ActiveUse active_use;
    std::shared_ptr<State> in_flight_state;
    std::vector<std::uint32_t> lease_indices;
    std::vector<inference::BatchScratchLease> leases;
    std::vector<inference::BatchRow> rows;
    std::vector<inference::BatchPhysicalGroupBinding> pgs;
    std::vector<inference::BatchRowOutcome> outcomes;
    std::size_t row_count = 0;
  };

  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  std::shared_ptr<const PreparedMetalProgramAsset> asset;
  std::shared_ptr<SharedMetalMutableState> shared;
  std::shared_ptr<const inference::BatchExecutor> executor;
  const runtime::PhaseSchedule* prefill_schedule = nullptr;
  const runtime::PhaseSchedule* decode_schedule = nullptr;
  bool allow_prefill_decode_overlap = false;
  std::uint32_t max_in_flight = 1;
  std::uint32_t layer_count = 0;
  std::uint32_t max_sequences = 1;
  std::uint32_t max_batch_tokens = 1;
  std::uint32_t max_decode_tokens = 1;
  std::uint32_t page_tokens = 16;
  std::uint32_t hidden_size = 0;
  std::uint32_t default_physical_group_id = 0;
  std::uint32_t physical_group_count = 1;
  std::vector<OutputBacking> prefill_primary_outputs;
  std::vector<OutputBacking> decode_primary_outputs;

  mutable std::mutex mutex;
  mutable std::condition_variable drain_cv;
  std::vector<SubmissionSlot> sub_slots;
  std::uint64_t next_submission_id = 1;
  std::uint32_t in_flight_count = 0;
  std::uint32_t active_callbacks = 0;
  bool shutting_down = false;

  void drain_on_handle_destroy() noexcept {
    const bool on_cb = ActiveCallbackScope::is_active(this);
    {
      std::unique_lock lock(mutex);
      shutting_down = true;
      if (!on_cb) {
        drain_cv.wait(lock, [this]() noexcept {
          return in_flight_count == 0U && active_callbacks == 0U;
        });
      }
    }
    if (!on_cb) {
      executor.reset();
      asset.reset();
      shared.reset();
      prepared_model.reset();
    }
  }

  static const inference::BatchExecutor* executor_of(
      const DecoderStackRunner& runner) noexcept {
    return runner.state_ ? runner.state_->executor.get() : nullptr;
  }

  static void on_completion_trampoline(
      void* ctx, inference::BatchSubmissionKey key,
      const inference::BatchCompletionStatus& status) noexcept {
    auto* self = static_cast<State*>(ctx);
    // Declared first so `State` remains alive through the epilogue unlock even
    // if the completion callback releases the last `DecoderStackRunner` handle.
    std::shared_ptr<State> self_guard;
    DecoderStackCallback cb = nullptr;
    void* cb_ctx = nullptr;
    Result<void> result;
    if (!status.ok) {
      result = internal::fail_static(Stage::kInference, status.error_code,
                                     "Metal 4 decoder stack execution failed",
                                     status.retryability);
    }

    {
      const std::scoped_lock lock(self->mutex, self->shared->mutex);
      ++self->active_callbacks;
      if (key.slot < self->sub_slots.size()) {
        SubmissionSlot& sl = self->sub_slots[key.slot];
        if (sl.in_use && sl.submission_id == key.id) {
          self_guard = std::move(sl.in_flight_state);
          if (status.ok && !sl.output_dst.empty()) {
            const auto& backs = (sl.phase == runtime::ExecutionPhase::kDecode)
                                    ? self->decode_primary_outputs
                                    : self->prefill_primary_outputs;
            if (sl.output_slot_index < backs.size() &&
                backs[sl.output_slot_index].cpu_ptr != nullptr &&
                sl.output_dst.size() <=
                    backs[sl.output_slot_index].capacity_bytes) {
              std::memcpy(sl.output_dst.data(),
                          backs[sl.output_slot_index].cpu_ptr,
                          sl.output_dst.size());
            } else {
              result = internal::fail_static(
                  Stage::kInference, ErrorCode::kIntegrity,
                  "decoder output buffer unavailable for readback");
            }
          }
          cb = sl.callback;
          cb_ctx = sl.callback_ctx;
          inference::scheduler_internal::release_scratch_lease_tag(
              self->shared->runner_placements, sl.lease_tag);
          if (sl.phase == runtime::ExecutionPhase::kDecode) {
            if (self->shared->runner_decode_leases > 0U) {
              --self->shared->runner_decode_leases;
            }
          } else if (self->shared->runner_prefill_leases > 0U) {
            --self->shared->runner_prefill_leases;
          }
          sl.active_use.release();
          sl.callback = nullptr;
          sl.callback_ctx = nullptr;
          sl.output_dst = {};
          sl.lease_tag = 0;
          sl.submission_id = 0;
          sl.in_use = false;
          if (self->in_flight_count > 0) {
            --self->in_flight_count;
          }
        }
      }
    }

    if (cb != nullptr) {
      const ActiveCallbackScope cb_scope(self);
      cb(cb_ctx, result);
    }

    {
      const std::scoped_lock lock(self->mutex);
      if (self->active_callbacks > 0) {
        --self->active_callbacks;
      }
      self->drain_cv.notify_all();
    }
  }
};

namespace {

Result<std::shared_ptr<DecoderStackRunner>> create_decoder_runner_impl(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    std::shared_ptr<const inference::BatchExecutor> executor) {
  if (!prepared_model || !executor) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "DecoderStackRunner requires PreparedModel and BatchExecutor");
  }
  const runtime::PreparedModel::State& pstate =
      runtime::preparation_internal::PreparedModelAccess::state(
          *prepared_model);
  std::shared_ptr<const PreparedMetalProgramAsset> asset;
  for (const auto& bound : pstate.bound_programs) {
    if (auto casted =
            std::dynamic_pointer_cast<const PreparedMetalProgramAsset>(bound)) {
      asset = std::move(casted);
      break;
    }
  }
  if (!asset || !asset->program().decoder.enabled) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kUnsupported,
        "DecoderStackRunner requires a Metal 4 decoder PreparedModel");
  }

  const MetalDispatchProgram& program = asset->program();
  const DecoderProgramMeta& dm = program.decoder;
  std::uint32_t default_pg_id = 0;
  bool found_plane = false;
  for (const runtime::PreparedCachePlane& plane : pstate.cache_planes) {
    if (plane.owner_id == dm.layers[0].kv_owner_id &&
        plane.kind == runtime::CachePlaneKind::kKey) {
      default_pg_id = plane.physical_group_id;
      found_plane = true;
      break;
    }
  }
  if (!found_plane) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "PreparedModel is missing KV cache plane for decoder layer 0");
  }

  auto state = std::make_shared<DecoderStackRunner::State>();
  state->shared = get_or_init_shared_runner_state(pstate);
  state->prepared_model = std::move(prepared_model);
  state->asset = std::move(asset);
  state->executor = std::move(executor);
  state->prefill_schedule =
      &state->prepared_model->plan().select_prefill_schedule(0);
  state->decode_schedule = &state->prepared_model->plan().decode_schedule();
  const runtime::ScratchLayoutPlan& slayout =
      state->prepared_model->plan().scratch_layout();
  state->allow_prefill_decode_overlap = slayout.prefill_decode_overlap;
  state->max_in_flight = std::max<std::uint32_t>(
      1U, state->executor->capabilities().max_in_flight_submissions);
  state->layer_count = dm.layer_count;
  state->max_sequences = dm.max_sequences;
  state->max_batch_tokens = program.max_batch_tokens;
  state->max_decode_tokens = dm.max_decode_tokens;
  state->page_tokens = dm.page_tokens;
  state->hidden_size = program.hidden_size;
  state->default_physical_group_id = default_pg_id;
  state->physical_group_count = dm.physical_group_count;

  auto resolve_outputs =
      [&](std::span<const std::uint32_t> ids,
          std::vector<DecoderStackRunner::State::OutputBacking>& dst)
      -> Result<void> {
    dst.reserve(ids.size());
    for (const std::uint32_t bid : ids) {
      auto sl = resolve_scratch_slice(pstate, bid, false, "decoder_output");
      if (!sl) return std::unexpected(sl.error());
      dst.push_back(DecoderStackRunner::State::OutputBacking{
          .buffer_id = bid,
          .cpu_ptr = static_cast<const std::byte*>(sl->cpu_ptr),
          .capacity_bytes = sl->size_bytes,
      });
    }
    return {};
  };
  if (auto ok = resolve_outputs(program.primary_out_buffer_ids,
                                state->prefill_primary_outputs);
      !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = resolve_outputs(dm.decode_primary_out_buffer_ids,
                                state->decode_primary_outputs);
      !ok) {
    return std::unexpected(ok.error());
  }

  state->sub_slots.resize(state->max_in_flight);
  for (auto& sl : state->sub_slots) {
    sl.rows.resize(state->max_sequences);
    sl.pgs.resize(static_cast<std::size_t>(state->max_sequences) *
                  state->physical_group_count);
    sl.outcomes.resize(state->max_sequences);
    sl.lease_indices.reserve(slayout.placements.size());
    sl.leases.reserve(slayout.placements.size());
  }
  return std::make_shared<DecoderStackRunner>(std::move(state));
}

}  // namespace

DecoderStackRunner::DecoderStackRunner(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

DecoderStackRunner::~DecoderStackRunner() {
  if (state_) {
    state_->drain_on_handle_destroy();
    state_.reset();
  }
}

Result<std::shared_ptr<DecoderStackRunner>> DecoderStackRunner::create(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalExecutorOptions options) {
  auto params = executor_params(options);
  params.scoped_decoder = true;
  auto exec = create_metal_batch_executor_impl<false>(prepared_model, params);
  if (!exec) {
    return std::unexpected(exec.error());
  }
  return create_decoder_runner_impl(std::move(prepared_model),
                                    std::move(*exec));
}

std::uint32_t DecoderStackRunner::max_in_flight_submissions() const noexcept {
  return state_ ? state_->max_in_flight : 0U;
}

std::uint32_t DecoderStackRunner::layer_count() const noexcept {
  return state_ ? state_->layer_count : 0U;
}

Result<void> DecoderStackRunner::submit(const DecoderStackRequest& request,
                                        DecoderStackCallback on_complete,
                                        void* ctx) const noexcept {
  if (!state_) {
    return internal::fail_static(Stage::kInference, ErrorCode::kInvalidArgument,
                                 "DecoderStackRunner is uninitialized");
  }
  const bool is_decode = (request.phase == runtime::ExecutionPhase::kDecode);
  if (!is_decode && request.phase != runtime::ExecutionPhase::kPrefill) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kUnsupported,
        "DecoderStackRunner supports kPrefill and kDecode phases only");
  }
  if (request.rows.empty() || request.rows.size() > state_->max_sequences) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kInvalidArgument,
        "DecoderStackRequest row count is empty or exceeds max_sequences");
  }
  std::uint32_t total_valid = 0;
  std::uint32_t total_padded = 0;
  for (const DecoderStackRow& r : request.rows) {
    if (r.valid_tokens == 0U || (is_decode && r.valid_tokens != 1U) ||
        r.input_tokens.size() != r.valid_tokens) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "DecoderStackRow valid_tokens/input_tokens invalid for phase");
    }
    const std::uint32_t pad = std::max(r.padded_tokens, r.valid_tokens);
    if (r.valid_tokens > UINT32_MAX - total_valid ||
        pad > UINT32_MAX - total_padded) {
      return internal::fail_static(Stage::kInference, ErrorCode::kLimitExceeded,
                                   "DecoderStackRequest token count overflow");
    }
    total_valid += r.valid_tokens;
    total_padded += pad;
  }
  const std::uint32_t phase_max_toks =
      is_decode ? state_->max_decode_tokens : state_->max_batch_tokens;
  if (total_valid == 0U || total_valid > phase_max_toks) {
    return internal::fail_static(
        Stage::kInference, ErrorCode::kLimitExceeded,
        "DecoderStackRequest token count exceeds prepared phase capacity");
  }
  if (!request.output_bf16.empty()) {
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(total_valid) *
        static_cast<std::uint64_t>(state_->hidden_size) * 2ULL;
    if (request.output_bf16.size() != expected_bytes) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "DecoderStackRequest output_bf16 size must equal "
          "total_valid_tokens * hidden_size * 2");
    }
  }

  const runtime::PhaseSchedule* schedule =
      is_decode ? state_->decode_schedule : state_->prefill_schedule;
  const auto& expected_outs = is_decode ? state_->decode_primary_outputs
                                        : state_->prefill_primary_outputs;

  std::uint32_t chosen_sub_slot = UINT32_MAX;
  std::uint64_t sub_id = 0;
  {
    const std::scoped_lock lock(state_->mutex, state_->shared->mutex);
    if (state_->shutting_down) {
      return internal::fail_static(Stage::kInference, ErrorCode::kCancelled,
                                   "DecoderStackRunner is shutting down",
                                   Retryability::kTransient);
    }
    if (!state_->allow_prefill_decode_overlap &&
        ((is_decode && (state_->shared->runner_prefill_leases > 0U ||
                        state_->shared->exec_prefill_in_flight > 0U)) ||
         (!is_decode && (state_->shared->runner_decode_leases > 0U ||
                         state_->shared->exec_decode_in_flight > 0U)))) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kBusy,
          "prefill and decode overlap is not enabled by the execution plan",
          Retryability::kTransient);
    }
    for (std::uint32_t i = 0; i < state_->sub_slots.size(); ++i) {
      if (!state_->sub_slots[i].in_use) {
        chosen_sub_slot = i;
        break;
      }
    }
    if (chosen_sub_slot == UINT32_MAX) {
      return internal::fail_static(
          Stage::kInference, ErrorCode::kBusy,
          "DecoderStackRunner max_in_flight_submissions reached",
          Retryability::kTransient);
    }

    auto& sl = state_->sub_slots[chosen_sub_slot];
    sl.lease_indices.clear();
    sl.leases.clear();
    const std::uint64_t lease_tag = state_->shared->next_lease_tag++;
    const inference::scheduler_internal::PhaseLeaseTagFilter filter{
        .owner_tag = lease_tag, .allowed_a = lease_tag, .allowed_b = 0};
    if (!inference::scheduler_internal::acquire_phase_scratch_leases(
            state_->shared->runner_placements, request.phase,
            runtime::ExecutionTarget::kMetal, schedule, filter,
            sl.lease_indices, sl.leases,
            /*optional_if_none=*/false)) {
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, lease_tag);
      return internal::fail_static(
          Stage::kInference, ErrorCode::kBusy,
          "no free planned phase scratch leases available",
          Retryability::kTransient);
    }

    std::uint32_t matched_out_slot = UINT32_MAX;
    for (const auto& l : sl.leases) {
      for (std::uint32_t p = 0; p < expected_outs.size(); ++p) {
        if (l.buffer_id == expected_outs[p].buffer_id) {
          matched_out_slot = p;
          break;
        }
      }
      if (matched_out_slot != UINT32_MAX) {
        break;
      }
    }
    if (matched_out_slot == UINT32_MAX) {
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, lease_tag);
      return internal::fail_static(
          Stage::kInference, ErrorCode::kIntegrity,
          "planned phase schedule did not lease a decoder output buffer");
    }
    if (!request.output_bf16.empty() &&
        (expected_outs[matched_out_slot].cpu_ptr == nullptr ||
         request.output_bf16.size() >
             expected_outs[matched_out_slot].capacity_bytes)) {
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, lease_tag);
      return internal::fail_static(
          Stage::kInference, ErrorCode::kInvalidArgument,
          "planned decoder output buffer is not CPU-visible "
          "(set share_decoder_output_buffer = true)");
    }

    sub_id = state_->next_submission_id++;
    if (is_decode) {
      ++state_->shared->runner_decode_leases;
    } else {
      ++state_->shared->runner_prefill_leases;
    }
    sl.in_use = true;
    sl.phase = request.phase;
    sl.submission_id = sub_id;
    sl.lease_tag = lease_tag;
    sl.output_slot_index = matched_out_slot;
    sl.total_valid_tokens = total_valid;
    sl.output_dst = request.output_bf16;
    sl.callback = on_complete;
    sl.callback_ctx = ctx;
    sl.active_use = state_->prepared_model->acquire_active_use();
    sl.in_flight_state = state_;
    ++state_->in_flight_count;
  }

  auto& sl = state_->sub_slots[chosen_sub_slot];
  const inference::BatchRowPhase row_phase =
      is_decode ? inference::BatchRowPhase::kDecodeStep
                : inference::BatchRowPhase::kPrefillChunk;
  const std::size_t n = request.rows.size();
  sl.row_count = n;
  std::size_t pg_cursor = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const DecoderStackRow& r = request.rows[i];
    inference::BatchRow br{};
    br.turn_id = r.turn_id;
    br.slot_index = r.slot_index;
    br.phase = row_phase;
    br.input_tokens = r.input_tokens;
    br.start_position = r.start_position;
    br.valid_tokens = r.valid_tokens;
    br.padded_tokens = std::max(r.padded_tokens, r.valid_tokens);
    br.mask_padding_tail = (br.padded_tokens > r.valid_tokens);
    br.private_state.backing_id = r.backing_id;
    br.private_state.kv_block_tokens = state_->page_tokens;
    br.private_state.pending_copies = r.pending_copies;
    if (!r.physical_groups.empty()) {
      br.private_state.physical_groups = r.physical_groups;
    } else {
      inference::BatchPhysicalGroupBinding pg{};
      pg.physical_group_id = state_->default_physical_group_id;
      pg.logical_page_tokens = state_->page_tokens;
      pg.page_table_base_logical_page = r.page_table_base_logical_page;
      pg.earliest_retained_token = r.earliest_retained_token;
      pg.page_table_version = r.page_table_version;
      pg.page_table = r.page_table;
      sl.pgs[pg_cursor] = pg;
      br.private_state.physical_groups = std::span(&sl.pgs[pg_cursor], 1);
      ++pg_cursor;
    }
    sl.rows[i] = br;
    sl.outcomes[i] = inference::BatchRowOutcome{};
  }

  inference::BatchSubmission sub{};
  sub.submission_id = sub_id;
  sub.submission_slot = chosen_sub_slot;
  sub.prepared_model = state_->prepared_model.get();
  sub.schedule = schedule;
  sub.target = runtime::ExecutionTarget::kMetal;
  sub.phase = request.phase;
  sub.total_valid_tokens = total_valid;
  sub.total_padded_tokens = total_padded;
  sub.rows = std::span(sl.rows.data(), n);
  sub.scratch_leases = sl.leases;

  auto comp = inference::scheduler_internal::BatchCompletionFactory::make(
      state_.get(), &State::on_completion_trampoline,
      inference::BatchSubmissionKey{.slot = chosen_sub_slot, .id = sub_id},
      std::span(sl.outcomes.data(), n));

  auto sr = state_->executor->submit_batch(sub, std::move(comp));
  if (!sr) {
    // NOLINTNEXTLINE(bugprone-use-after-move)
    if (static_cast<bool>(comp)) {
      inference::scheduler_internal::BatchCompletionFactory::disarm(comp);
    }
    std::shared_ptr<State> released_state;
    {
      const std::scoped_lock lock(state_->mutex, state_->shared->mutex);
      inference::scheduler_internal::release_scratch_lease_tag(
          state_->shared->runner_placements, sl.lease_tag);
      if (is_decode) {
        if (state_->shared->runner_decode_leases > 0U) {
          --state_->shared->runner_decode_leases;
        }
      } else if (state_->shared->runner_prefill_leases > 0U) {
        --state_->shared->runner_prefill_leases;
      }
      released_state = std::move(sl.in_flight_state);
      sl.active_use.release();
      sl.callback = nullptr;
      sl.callback_ctx = nullptr;
      sl.output_dst = {};
      sl.lease_tag = 0;
      sl.submission_id = 0;
      sl.in_use = false;
      if (state_->in_flight_count > 0) {
        --state_->in_flight_count;
      }
      state_->drain_cv.notify_all();
    }
    return sr;
  }
  return {};
}

Result<void> DecoderStackRunner::execute(
    const DecoderStackRequest& request) const {
  struct SyncWait {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = true;
    ErrorCode code = ErrorCode::kIo;
    Retryability retryability = Retryability::kPermanent;

    static void on_done(void* ctx, const Result<void>& status) noexcept {
      auto* self = static_cast<SyncWait*>(ctx);
      const std::scoped_lock lock(self->mu);
      self->ok = status.has_value();
      if (!status.has_value()) {
        self->code = status.error().code;
        self->retryability = status.error().retryability;
      }
      self->done = true;
      self->cv.notify_one();
    }
  };

  SyncWait sync;
  if (auto sr = submit(request, &SyncWait::on_done, &sync); !sr) {
    return sr;
  }
  std::unique_lock lock(sync.mu);
  sync.cv.wait(lock, [&]() noexcept { return sync.done; });
  if (!sync.ok) {
    return internal::fail_static(Stage::kInference, sync.code,
                                 "Metal 4 decoder stack execution failed",
                                 sync.retryability);
  }
  return {};
}

Result<std::shared_ptr<const inference::BatchExecutor>>
create_metal_batch_executor(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalExecutorOptions options) {
  const auto params = executor_params(options);
  return create_metal_batch_executor_impl<false>(std::move(prepared_model),
                                                 params);
}

#ifdef METALLM_DIAGNOSTICS
Result<void> write_diagnostic_handoff_row(
    const runtime::PreparedModel& prepared_model,
    const inference::BatchScratchLease& lease,
    std::span<const std::byte> row_bf16) noexcept {
  return write_handoff_row_impl(prepared_model, lease, row_bf16);
}
#endif

namespace benchmark_internal {

Result<std::shared_ptr<const inference::BatchExecutor>>
create_segment_benchmark_executor(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options) {
  ExecutorCreateParams params;
  params.max_in_flight = options.max_in_flight_submissions;
  params.slot_count = options.slot_count;
  params.external_input_bf16 = options.external_input_bf16;
  params.last_gpu_us = options.last_gpu_us;
  return create_metal_batch_executor_impl<true>(std::move(prepared_model),
                                                params);
}

Result<std::shared_ptr<AttentionSegmentRunner>> create_segment_benchmark_runner(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options) {
  auto exec = create_segment_benchmark_executor(prepared_model, options);
  if (!exec) {
    return std::unexpected(exec.error());
  }
  return create_attention_runner_impl(std::move(prepared_model),
                                      std::move(*exec));
}

Result<std::shared_ptr<DecoderStackRunner>> create_decoder_benchmark_runner(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    BenchmarkExecutorOptions options) {
  auto exec = create_segment_benchmark_executor(prepared_model, options);
  if (!exec) {
    return std::unexpected(exec.error());
  }
  return create_decoder_runner_impl(std::move(prepared_model),
                                    std::move(*exec));
}

Result<void> write_benchmark_handoff_row(
    const runtime::PreparedModel& prepared_model,
    const inference::BatchScratchLease& lease,
    std::span<const std::byte> row_bf16) noexcept {
  return write_handoff_row_impl(prepared_model, lease, row_bf16);
}

}  // namespace benchmark_internal

#ifdef METALLM_DIAGNOSTICS
namespace detail {

std::vector<std::uint64_t> query_metal_executor_allocator_sizes(
    const inference::BatchExecutor& executor) {
  if (const auto* impl =
          dynamic_cast<const MetalBatchExecutorImpl<false>*>(&executor)) {
    return impl->allocator_sizes();
  }
  return {};
}

std::vector<std::uint64_t> query_attention_runner_allocator_sizes(
    const AttentionSegmentRunner& runner) {
  const inference::BatchExecutor* exec =
      AttentionSegmentRunner::State::executor_of(runner);
  if (exec == nullptr) {
    return {};
  }
  return query_metal_executor_allocator_sizes(*exec);
}

std::vector<std::uint64_t> query_decoder_runner_allocator_sizes(
    const DecoderStackRunner& runner) {
  const inference::BatchExecutor* exec =
      DecoderStackRunner::State::executor_of(runner);
  if (exec == nullptr) {
    return {};
  }
  return query_metal_executor_allocator_sizes(*exec);
}

std::vector<BoundLeaseTraceEntry> query_metal_executor_bound_leases(
    const inference::BatchExecutor& executor) {
  if (const auto* impl =
          dynamic_cast<const MetalBatchExecutorImpl<false>*>(&executor)) {
    return impl->bound_leases();
  }
  return {};
}

}  // namespace detail
#endif

}  // namespace metallm::metal
