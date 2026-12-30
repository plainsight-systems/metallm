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
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "metal/metal_internal.hpp"
#include "metallm/metal/runtime.hpp"
#include "runtime/planning/planning_internal.hpp"
#include "runtime/preparation/prepared_internal.hpp"

extern "C" {
void* objc_autoreleasePoolPush();
void objc_autoreleasePoolPop(void* pool);
}

namespace metallm::metal {

namespace {

using detail::embedded_metallib_bytes;
using detail::own_mtl;
using detail::OwnedMtl;

constexpr Stage kStage = Stage::kInference;
constexpr std::uint32_t kCacheEncRaw = 0U;
constexpr std::uint32_t kCacheEncF16 = 1U;
constexpr std::uint32_t kCacheEncBF16 = 2U;
constexpr std::uint32_t kThreadsPerGroup = 256U;
constexpr std::uint32_t kMaxBatchRows = 64U;
constexpr std::size_t kMaxLeasesPerCommandSlot = 8U;
constexpr std::size_t kMaxDirectViewsPerGroup = 128U;
constexpr std::uint64_t kStagingSliceAlign = 256ULL;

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

std::uint32_t to_gpu_encoding(Encoding enc) noexcept {
  switch (enc) {
    case Encoding::kF16:
      return kCacheEncF16;
    case Encoding::kBF16:
      return kCacheEncBF16;
    default:
      return kCacheEncRaw;
  }
}

std::uint64_t align_up_staging(std::uint64_t v) noexcept {
  constexpr std::uint64_t kMask = kStagingSliceAlign - 1ULL;
  if (v > std::numeric_limits<std::uint64_t>::max() - kMask) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return (v + kMask) & ~kMask;
}

struct alignas(8) CachePlaneGpuDesc {
  std::uint64_t base_offset_bytes = 0;
  std::uint64_t page_or_slot_stride_bytes = 0;
  std::uint64_t row_stride_bytes = 0;
  std::uint64_t staging_offset_bytes = 0;
  std::uint32_t logical_page_tokens = 16;
  std::uint32_t token_to_row_divisor = 1;
  std::uint32_t rows_per_page = 16;
  std::uint32_t dst_encoding = kCacheEncRaw;
};
static_assert(sizeof(CachePlaneGpuDesc) == 48);

struct alignas(8) CacheTransferParams {
  std::uint32_t plane_count = 0;
  std::uint32_t src_page_or_slot = 0;
  std::uint32_t dst_page_or_slot = 0;
  std::uint32_t valid_tokens = 0;
  std::uint32_t padded_tokens = 0;
  std::uint32_t src_encoding = kCacheEncRaw;
  std::uint32_t chunks_per_plane = 1;
  std::uint32_t reserved = 0;
  std::uint64_t start_token = 0;
  std::uint64_t page_table_base_logical_page = 0;
};
static_assert(sizeof(CacheTransferParams) == 48);

struct GroupBufferRun {
  std::uint32_t buffer_index = 0;
  MTL::Buffer* buffer = nullptr;
  MTL::GPUAddress buffer_gpu_address = 0;
  std::vector<std::uint32_t> plane_indices;
};

struct IndexedGroup {
  std::uint32_t group_id = 0;
  runtime::CachePhysicalGroupKind kind =
      runtime::CachePhysicalGroupKind::kFullHistoryPages;
  std::uint32_t logical_page_tokens = 16;
  std::uint32_t capacity_count = 0;
  std::vector<std::uint32_t> plane_indices;
  std::vector<GroupBufferRun> buffer_runs;
};

struct StagingSlot {
  std::uint32_t buffer_index = 0;
  MTL::Buffer* buffer = nullptr;
  MTL::GPUAddress gpu_address = 0;
  std::byte* cpu_ptr = nullptr;
  std::uint64_t capacity_bytes = 0;
  bool in_use = false;
};

struct PendingBatchRowInfo {
  std::uint64_t turn_id = 0;
  std::uint32_t slot_index = 0;
  inference::BatchRowPhase phase = inference::BatchRowPhase::kDecodeStep;
  std::uint32_t valid_tokens = 0;
  std::uint64_t storage_generation = 0;
  std::uint64_t start_position = 0;
  std::uint32_t sampled_token_id = 0;
  bool produced_state = false;
  bool produced_token = false;
  bool sampled_token_processed = false;
  bool row_error = false;
  ErrorCode row_error_code = ErrorCode::kUnsupported;
  Retryability row_error_retryability = Retryability::kPermanent;
  std::string_view row_error_detail;
};

enum class CommandSlotMode : std::uint8_t {
  kSyncExecute,
  kAsyncCallback,
  kAsyncBatch,
};

struct CommandSlot {
  OwnedMtl<MTL4::CommandAllocator> allocator;
  OwnedMtl<MTL4::CommandBuffer> command_buffer;
  OwnedMtl<MTL4::ArgumentTable> arg_table;
  OwnedMtl<MTL4::CommitOptions> commit_options;
  MTL4::CommitFeedbackHandler feedback_block = nullptr;

  // Non-owning views into `PreparedModel`'s budgeted command metadata buffer
  // (zero unbudgeted device allocations).
  MTL::GPUAddress params_gpu_address = 0;
  MTL::GPUAddress plane_descs_gpu_address = 0;
  MTL::GPUAddress page_table_gpu_address = 0;
  std::byte* params_cpu = nullptr;
  CachePlaneGpuDesc* plane_descs_cpu = nullptr;
  std::uint32_t* page_table_cpu = nullptr;
  std::uint32_t max_dispatches = 0;
  std::uint32_t plane_desc_capacity = 0;
  std::uint32_t page_table_capacity = 0;

  bool in_use = false;
  bool completed = false;
  bool gpu_ok = false;
  bool collect_timing = false;
  CommandSlotMode mode = CommandSlotMode::kSyncExecute;
  CacheExecutionMetrics encoded_metrics{};
  double gpu_time_ms = 0.0;

  CacheTransferCallback async_transfer_cb = nullptr;
  void* async_transfer_ctx = nullptr;

  inference::BatchCompletion async_completion;
  std::array<PendingBatchRowInfo, kMaxBatchRows> async_rows{};
  std::uint32_t async_row_count = 0;
  std::vector<CacheTransferDescriptor> pending_transfers;
  std::array<MetalCacheRuntime::StagingLease, kMaxLeasesPerCommandSlot>
      held_staging_leases{};
  std::uint32_t held_staging_count = 0;
};

Result<OwnedMtl<MTL::ComputePipelineState>> build_cache_pipeline(
    MTL4::Compiler& compiler, MTL::Library* library, const char* entry_point) {
  auto fn_desc = own_mtl(MTL4::LibraryFunctionDescriptor::alloc()->init());
  auto pipe_desc = own_mtl(MTL4::ComputePipelineDescriptor::alloc()->init());
  if (!fn_desc || !pipe_desc) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate Metal 4 pipeline descriptors");
  }
  fn_desc->setLibrary(library);
  fn_desc->setName(NS::String::string(entry_point, NS::UTF8StringEncoding));
  pipe_desc->setComputeFunctionDescriptor(fn_desc.get());
  pipe_desc->setMaxTotalThreadsPerThreadgroup(kThreadsPerGroup);

  NS::Error* ns_err = nullptr;
  auto pso = own_mtl(compiler.newComputePipelineState(
      pipe_desc.get(), static_cast<MTL4::CompilerTaskOptions*>(nullptr),
      &ns_err));
  if (!pso) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIo,
        std::string("failed to compile Metal 4 cache kernel '") + entry_point +
            "': " + ns_error_str(ns_err));
  }
  return pso;
}

}  // namespace

struct MetalCacheRuntime::State {
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  runtime::PreparedModel::ActiveUse active_use;
  OwnedMtl<MTL::Device> device;
  OwnedMtl<MTL4::CommandQueue> queue;
  OwnedMtl<MTL::ResidencySet> residency;
  OwnedMtl<MTL::ComputePipelineState> pso_partial_copy;
  OwnedMtl<MTL::ComputePipelineState> pso_fixed_copy;
  OwnedMtl<MTL::ComputePipelineState> pso_paged_append;
  OwnedMtl<MTL::ComputePipelineState> pso_staged_scatter;
  OwnedMtl<MTL::ComputePipelineState> pso_paged_gather;

  std::vector<runtime::PreparedCachePlane> planes;
  std::vector<IndexedGroup> groups;
  std::vector<MTL::Buffer*> prepared_buffers;
  std::vector<StagingSlot> staging_slots;
  std::uint64_t max_staging_slot_bytes = 0;

  mutable std::mutex mutex;
  mutable std::condition_variable cv;
  std::vector<CommandSlot> slots;
  std::uint32_t in_flight = 0;
  std::uint32_t active_callbacks = 0;
  bool shutting_down = false;

  static MetalCacheRuntime::StagingLease make_lease(
      std::shared_ptr<State> st, std::uint32_t slot_idx,
      std::span<std::byte> view) noexcept {
    return MetalCacheRuntime::StagingLease(std::move(st), slot_idx, view);
  }

  const IndexedGroup* find_group(std::uint32_t group_id) const noexcept {
    for (const IndexedGroup& g : groups) {
      if (g.group_id == group_id) {
        return &g;
      }
    }
    return nullptr;
  }

  std::uint64_t compute_group_staging_bytes(
      const IndexedGroup& grp, std::uint64_t start_token,
      std::uint32_t valid_tokens, std::uint32_t padded_tokens,
      bool is_staged_scatter) const noexcept {
    const bool is_fixed =
        (grp.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots);
    const std::uint32_t stride_tokens =
        (is_staged_scatter && padded_tokens > valid_tokens) ? padded_tokens
                                                            : valid_tokens;
    std::uint64_t total = 0;
    for (const GroupBufferRun& run : grp.buffer_runs) {
      for (const std::uint32_t pi : run.plane_indices) {
        const runtime::PreparedCachePlane& p = planes[pi];
        if (is_fixed) {
          total += p.row_stride_bytes;
        } else {
          const std::uint32_t div =
              std::max<std::uint32_t>(1U, p.token_to_row_divisor);
          const std::uint64_t start_r = start_token / div;
          const std::uint64_t end_r = (start_token + valid_tokens) / div;
          const std::uint64_t r_cnt =
              end_r > start_r ? (end_r - start_r) : 0ULL;
          const std::uint64_t stg_rows =
              is_staged_scatter ? ((stride_tokens + div - 1U) / div) : r_cnt;
          total += stg_rows * p.row_stride_bytes;
        }
      }
    }
    return total;
  }

  void release_staging_slot(std::uint32_t slot_idx) noexcept {
    {
      const std::scoped_lock lock(mutex);
      if (slot_idx < staging_slots.size()) {
        staging_slots[slot_idx].in_use = false;
      }
    }
    cv.notify_all();
  }

  std::optional<std::uint32_t> find_free_staging_slot_locked(
      std::uint64_t min_bytes) const noexcept {
    std::optional<std::uint32_t> best;
    for (std::uint32_t i = 0; i < staging_slots.size(); ++i) {
      const StagingSlot& s = staging_slots[i];
      if (s.in_use || s.capacity_bytes < min_bytes) {
        continue;
      }
      if (!best.has_value() ||
          s.capacity_bytes < staging_slots[*best].capacity_bytes) {
        best = i;
      }
    }
    return best;
  }

  void on_feedback(std::uint32_t slot_idx,
                   MTL4::CommitFeedback* feedback) noexcept {
    METALLM_DIAG_PHASE(kCommitOrRollback);
    const bool want_timing = slots[slot_idx].collect_timing;
    bool gpu_ok = false;
    double gpu_ms = 0.0;
    {
      METALLM_DIAG_OWNER(kFramework);
      gpu_ok = (feedback != nullptr && feedback->error() == nullptr);
      if (gpu_ok && want_timing) {
        const double s = feedback->GPUStartTime();
        const double e = feedback->GPUEndTime();
        if (e > s) {
          gpu_ms = (e - s) * 1e3;
        }
      }
    }

    CommandSlotMode mode = CommandSlotMode::kSyncExecute;
    CacheExecutionMetrics metrics{};
    CacheTransferCallback transfer_cb = nullptr;
    void* transfer_ctx = nullptr;
    inference::BatchCompletion completion;
    std::array<PendingBatchRowInfo, kMaxBatchRows> rows_copy{};
    std::uint32_t row_count = 0;
    std::array<MetalCacheRuntime::StagingLease, kMaxLeasesPerCommandSlot>
        leases_to_release{};
    std::uint32_t lease_release_count = 0;

    {
      const std::scoped_lock lock(mutex);
      ++active_callbacks;
      CommandSlot& slot = slots[slot_idx];
      slot.gpu_ok = gpu_ok;
      slot.gpu_time_ms = gpu_ms;
      mode = slot.mode;
      metrics = slot.encoded_metrics;
      metrics.gpu_time_ms = gpu_ms;
      if (mode == CommandSlotMode::kAsyncCallback) {
        transfer_cb = slot.async_transfer_cb;
        transfer_ctx = slot.async_transfer_ctx;
        slot.async_transfer_cb = nullptr;
        slot.async_transfer_ctx = nullptr;
        slot.in_use = false;
        if (in_flight > 0) {
          --in_flight;
        }
      } else if (mode == CommandSlotMode::kAsyncBatch) {
        completion = std::move(slot.async_completion);
        row_count = slot.async_row_count;
        for (std::uint32_t i = 0; i < row_count; ++i) {
          rows_copy[i] = slot.async_rows[i];
        }
        slot.async_row_count = 0;
        lease_release_count = slot.held_staging_count;
        for (std::uint32_t i = 0; i < lease_release_count; ++i) {
          leases_to_release[i] = std::move(slot.held_staging_leases[i]);
        }
        slot.held_staging_count = 0;
        slot.in_use = false;
        if (in_flight > 0) {
          --in_flight;
        }
      } else {
        slot.completed = true;
      }
    }
    // Release leased staging slots outside `mutex` BEFORE invoking completion
    // callbacks so next submissions immediately observe freed staging capacity.
    for (std::uint32_t i = 0; i < lease_release_count; ++i) {
      leases_to_release[i].release();
    }
    cv.notify_all();

    if (mode == CommandSlotMode::kAsyncCallback && transfer_cb != nullptr) {
      transfer_cb(transfer_ctx, gpu_ok, metrics);
    } else if (mode == CommandSlotMode::kAsyncBatch && completion) {
      auto outcomes = completion.outcomes();
      if (gpu_ok) {
        for (std::uint32_t i = 0; i < row_count && i < outcomes.size(); ++i) {
          const PendingBatchRowInfo& r = rows_copy[i];
          auto& o = outcomes[i];
          o.turn_id = r.turn_id;
          o.slot_index = r.slot_index;
          if (r.row_error) {
            o.has_error = true;
            o.error_code = r.row_error_code;
            o.error_retryability = r.row_error_retryability;
            o.error_detail = r.row_error_detail;
            o.state_confirmed = false;
            o.storage_generation = 0;
            o.consumed_tokens = 0;
            o.produced_token = false;
            continue;
          }
          o.state_confirmed = r.produced_state;
          o.storage_generation = r.produced_state ? r.storage_generation : 0ULL;
          if (r.phase == inference::BatchRowPhase::kPrefillChunk) {
            o.consumed_tokens = r.valid_tokens;
            o.produced_token = false;
          } else if (r.phase == inference::BatchRowPhase::kProjectAndSample) {
            o.consumed_tokens = 0;
            o.produced_token = r.produced_token;
            o.sampled_token_id = r.sampled_token_id;
            o.sampled_token_processed = r.sampled_token_processed;
          } else {
            o.consumed_tokens = 1;
            o.produced_token = r.produced_token;
            o.sampled_token_id = r.sampled_token_id;
            o.sampled_token_processed = r.sampled_token_processed;
          }
          // Uniform fixed/paged owner advance is derived by the scheduler from
          // `(state_confirmed, consumed_tokens, capture_confirmed)` with zero
          // per-token sparse owner delta loops.
          o.owner_delta_count = 0;
        }
        inference::BatchCompletionStatus ok_status;
        ok_status.ok = true;
        completion.complete(ok_status);
      } else {
        completion.complete(inference::BatchCompletionStatus{
            .ok = false,
            .error_code = ErrorCode::kIo,
            .retryability = Retryability::kTransient,
            .detail = "Metal 4 cache transfer command failed",
            .fallback_eligible = false});
      }
    }

    {
      const std::scoped_lock lock(mutex);
      if (active_callbacks > 0) {
        --active_callbacks;
      }
    }
    cv.notify_all();
  }

  Result<CacheExecutionMetrics> encode_transfers_into_slot(
      CommandSlot& slot,
      std::span<const CacheTransferDescriptor> transfers) const noexcept {
    CacheExecutionMetrics metrics{};
    if (transfers.empty()) {
      return metrics;
    }

    std::uint32_t param_cursor = 0;
    std::uint32_t desc_cursor = 0;
    std::uint32_t page_table_cursor = 0;
    bool need_barrier = false;

    slot.allocator->reset();
    slot.command_buffer->beginCommandBuffer(slot.allocator.get());
    MTL4::ComputeCommandEncoder* enc =
        slot.command_buffer->computeCommandEncoder();
    enc->setArgumentTable(slot.arg_table.get());

    const MTL::GPUAddress params_gpu_base = slot.params_gpu_address;
    const MTL::GPUAddress descs_gpu_base = slot.plane_descs_gpu_address;
    const MTL::GPUAddress pt_gpu_base = slot.page_table_gpu_address;

    for (std::size_t t = 0; t < transfers.size(); ++t) {
      const CacheTransferDescriptor& xfer = transfers[t];
      const IndexedGroup* grp = find_group(xfer.physical_group_id);
      if (grp == nullptr) {
        enc->endEncoding();
        slot.command_buffer->endCommandBuffer();
        return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                     "unknown physical_group_id in transfer");
      }

      const bool is_fixed =
          (grp->kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots);
      const bool is_copy_op =
          (xfer.op == CacheTransferDescriptor::Op::kCopyPartialTail ||
           xfer.op == CacheTransferDescriptor::Op::kCopyFixedCheckpoint);
      const bool needs_page_table =
          !is_fixed &&
          (xfer.op == CacheTransferDescriptor::Op::kPagedAppend ||
           xfer.op == CacheTransferDescriptor::Op::kStagedScatter ||
           xfer.op == CacheTransferDescriptor::Op::kPagedGather);

      MTL::GPUAddress xfer_staging_gpu_addr =
          staging_slots.empty() ? 0 : staging_slots[0].gpu_address;
      std::uint64_t xfer_staging_cap = 0;
      if (!is_copy_op) {
        if (xfer.staging_slot >= staging_slots.size()) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "cache transfer references out-of-range staging_slot");
        }
        const StagingSlot& sslot = staging_slots[xfer.staging_slot];
        if (xfer.staging_offset_bytes > sslot.capacity_bytes) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "cache transfer staging_offset_bytes exceeds slot capacity");
        }
        xfer_staging_cap =
            xfer.staging_byte_length > 0
                ? xfer.staging_byte_length
                : (sslot.capacity_bytes - xfer.staging_offset_bytes);
        if (!internal::range_within(xfer.staging_offset_bytes, xfer_staging_cap,
                                    sslot.capacity_bytes)) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "cache transfer staging range exceeds slot capacity");
        }
        xfer_staging_gpu_addr = sslot.gpu_address + xfer.staging_offset_bytes;
      }

      std::uint32_t pt_offset_entries = 0;
      std::uint64_t effective_pt_base_lp = xfer.page_table_base_logical_page;
      if (needs_page_table) {
        if (xfer.page_table.empty()) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "paged cache transfer missing page_table");
        }
        const std::uint32_t pt =
            std::max<std::uint32_t>(1U, grp->logical_page_tokens);
        if (xfer.valid_tokens == 0) {
          continue;
        }
        // Upload ONLY the active `[first_lp, last_lp]` slice referenced by
        // this transfer (4 bytes on 1-token decode) instead of copying the
        // entire sequence page table on every step.
        const std::uint64_t first_lp = xfer.start_token / pt;
        const std::uint64_t last_lp =
            (xfer.start_token + xfer.valid_tokens - 1ULL) / pt;
        if (first_lp < xfer.page_table_base_logical_page ||
            (last_lp - xfer.page_table_base_logical_page) >=
                xfer.page_table.size()) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "transfer token span exceeds page_table bounds");
        }
        const std::size_t active_pt_start = static_cast<std::size_t>(
            first_lp - xfer.page_table_base_logical_page);
        const std::size_t active_pt_count =
            static_cast<std::size_t>(last_lp - first_lp + 1ULL);
        if (page_table_cursor + active_pt_count > slot.page_table_capacity) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                       "active page_table slice exceeds slot "
                                       "capacity");
        }
        for (std::size_t k = 0; k < active_pt_count; ++k) {
          const std::uint32_t phys = xfer.page_table[active_pt_start + k];
          if (phys >= grp->capacity_count) {
            enc->endEncoding();
            slot.command_buffer->endCommandBuffer();
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "page_table contains out-of-range physical page ID");
          }
        }
        pt_offset_entries = page_table_cursor;
        std::memcpy(slot.page_table_cpu + pt_offset_entries,
                    xfer.page_table.data() + active_pt_start,
                    active_pt_count * sizeof(std::uint32_t));
        page_table_cursor += static_cast<std::uint32_t>(active_pt_count);
        effective_pt_base_lp = first_lp;
      } else if (is_copy_op) {
        if (xfer.src_page_or_slot >= grp->capacity_count ||
            xfer.dst_page_or_slot >= grp->capacity_count) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "copy transfer source or destination page/slot out of range");
        }
      } else if (is_fixed) {
        const std::uint32_t slot_id =
            (xfer.op == CacheTransferDescriptor::Op::kPagedGather)
                ? xfer.src_page_or_slot
                : xfer.dst_page_or_slot;
        if (slot_id >= grp->capacity_count) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "fixed-state transfer slot out of range");
        }
      }

      if (need_barrier) {
        enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch,
                                       MTL4::VisibilityOptionDevice);
      }

      std::uint64_t staging_cursor = 0;
      const std::uint32_t stride_tokens =
          (xfer.op == CacheTransferDescriptor::Op::kStagedScatter &&
           xfer.padded_tokens > xfer.valid_tokens)
              ? xfer.padded_tokens
              : xfer.valid_tokens;

      for (const GroupBufferRun& run : grp->buffer_runs) {
        if (run.plane_indices.empty()) {
          continue;
        }
        if (param_cursor >= slot.max_dispatches ||
            desc_cursor + run.plane_indices.size() > slot.plane_desc_capacity) {
          enc->endEncoding();
          slot.command_buffer->endCommandBuffer();
          return internal::fail_static(
              kStage, ErrorCode::kLimitExceeded,
              "transfer batch exceeds preallocated descriptor capacity");
        }

        const std::uint32_t run_desc_start = desc_cursor;
        std::uint64_t max_copy_bytes = 0;
        std::uint32_t max_rows = 1U;
        for (const std::uint32_t pi : run.plane_indices) {
          const runtime::PreparedCachePlane& p = planes[pi];
          const std::uint32_t div =
              std::max<std::uint32_t>(1U, p.token_to_row_divisor);
          CachePlaneGpuDesc gd{};
          gd.base_offset_bytes = p.base_offset;
          gd.page_or_slot_stride_bytes = p.page_or_slot_stride_bytes;
          gd.row_stride_bytes = p.row_stride_bytes;
          gd.staging_offset_bytes = staging_cursor;
          gd.logical_page_tokens = is_fixed ? 0U : p.logical_page_tokens;
          gd.token_to_row_divisor = div;
          gd.rows_per_page = std::max<std::uint32_t>(1U, p.rows_per_page);
          gd.dst_encoding = to_gpu_encoding(p.encoding);
          slot.plane_descs_cpu[desc_cursor++] = gd;

          if (xfer.op == CacheTransferDescriptor::Op::kCopyPartialTail) {
            const std::uint32_t rows = xfer.valid_tokens / div;
            const std::uint64_t bytes =
                static_cast<std::uint64_t>(rows) * p.row_stride_bytes;
            max_copy_bytes = std::max(max_copy_bytes, bytes);
            metrics.bytes_transferred += bytes;
          } else if (xfer.op ==
                     CacheTransferDescriptor::Op::kCopyFixedCheckpoint) {
            max_copy_bytes = std::max(max_copy_bytes, p.row_stride_bytes);
            metrics.bytes_transferred += p.row_stride_bytes;
          } else {
            std::uint64_t plane_valid_bytes = 0;
            std::uint64_t plane_staging_bytes = 0;
            if (is_fixed) {
              plane_valid_bytes = p.row_stride_bytes;
              plane_staging_bytes = p.row_stride_bytes;
            } else {
              const std::uint64_t start_r = xfer.start_token / div;
              const std::uint64_t end_r =
                  (xfer.start_token + xfer.valid_tokens) / div;
              const std::uint64_t r_cnt =
                  end_r > start_r ? (end_r - start_r) : 0ULL;
              max_rows = std::max(max_rows, static_cast<std::uint32_t>(r_cnt));
              plane_valid_bytes = r_cnt * p.row_stride_bytes;
              const std::uint64_t stg_rows =
                  (xfer.op == CacheTransferDescriptor::Op::kStagedScatter)
                      ? ((stride_tokens + div - 1U) / div)
                      : r_cnt;
              plane_staging_bytes = stg_rows * p.row_stride_bytes;
            }
            if (staging_cursor + plane_staging_bytes > xfer_staging_cap) {
              enc->endEncoding();
              slot.command_buffer->endCommandBuffer();
              return internal::fail_static(
                  kStage, ErrorCode::kLimitExceeded,
                  "cache transfer exceeds leased staging buffer slice");
            }
            staging_cursor += plane_staging_bytes;
            metrics.bytes_transferred += plane_valid_bytes;
          }
        }

        const std::uint32_t chunks =
            is_copy_op ? static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                             (max_copy_bytes + 4095ULL) / 4096ULL, 1ULL, 64ULL))
                       : 1U;

        CacheTransferParams tp{};
        tp.plane_count = static_cast<std::uint32_t>(run.plane_indices.size());
        tp.src_page_or_slot = xfer.src_page_or_slot;
        tp.dst_page_or_slot = xfer.dst_page_or_slot;
        tp.valid_tokens = xfer.valid_tokens;
        tp.padded_tokens = xfer.padded_tokens;
        tp.src_encoding = to_gpu_encoding(xfer.source_encoding);
        tp.chunks_per_plane = chunks;
        tp.start_token = xfer.start_token;
        tp.page_table_base_logical_page = effective_pt_base_lp;

        const std::uint64_t param_off =
            static_cast<std::uint64_t>(param_cursor++) * 64ULL;
        std::memcpy(slot.params_cpu + param_off, &tp, sizeof(tp));

        slot.arg_table->setAddress(params_gpu_base + param_off, 0);
        slot.arg_table->setAddress(
            descs_gpu_base + static_cast<std::uint64_t>(run_desc_start) *
                                 sizeof(CachePlaneGpuDesc),
            1);
        slot.arg_table->setAddress(
            pt_gpu_base + static_cast<std::uint64_t>(pt_offset_entries) *
                              sizeof(std::uint32_t),
            2);
        slot.arg_table->setAddress(run.buffer_gpu_address, 3);
        slot.arg_table->setAddress(xfer_staging_gpu_addr, 4);

        MTL::ComputePipelineState* pso = nullptr;
        std::uint32_t gx = 1U;
        switch (xfer.op) {
          case CacheTransferDescriptor::Op::kCopyPartialTail:
            pso = pso_partial_copy.get();
            gx = chunks;
            break;
          case CacheTransferDescriptor::Op::kCopyFixedCheckpoint:
            pso = pso_fixed_copy.get();
            gx = chunks;
            break;
          case CacheTransferDescriptor::Op::kPagedAppend:
            pso = pso_paged_append.get();
            gx = std::max<std::uint32_t>(1U, max_rows);
            break;
          case CacheTransferDescriptor::Op::kStagedScatter:
            pso = pso_staged_scatter.get();
            gx = std::max<std::uint32_t>(1U, max_rows);
            break;
          case CacheTransferDescriptor::Op::kPagedGather:
            pso = pso_paged_gather.get();
            gx = std::max<std::uint32_t>(1U, max_rows);
            break;
        }
        enc->setComputePipelineState(pso);
        enc->dispatchThreadgroups(MTL::Size::Make(gx, tp.plane_count, 1),
                                  MTL::Size::Make(kThreadsPerGroup, 1, 1));
        ++metrics.dispatches_encoded;
      }
      need_barrier = true;
    }

    enc->endEncoding();
    slot.command_buffer->endCommandBuffer();
    return metrics;
  }

  ~State() {
    {
      std::unique_lock lock(mutex);
      shutting_down = true;
      cv.wait(lock, [&] { return in_flight == 0 && active_callbacks == 0; });
    }
    for (CommandSlot& slot : slots) {
      if (slot.feedback_block != nullptr) {
        Block_release(slot.feedback_block);
        slot.feedback_block = nullptr;
      }
    }
    if (queue && residency) {
      queue->removeResidencySet(residency.get());
    }
    if (residency) {
      residency->endResidency();
    }
    active_use.release();
  }
};

// --- MetalCacheRuntime::StagingLease ---------------------------------------

MetalCacheRuntime::StagingLease::StagingLease(
    std::shared_ptr<State> state, std::uint32_t slot_index,
    std::span<std::byte> view) noexcept
    : state_(std::move(state)), slot_index_(slot_index), view_(view) {}

MetalCacheRuntime::StagingLease::StagingLease(StagingLease&& other) noexcept
    : state_(std::move(other.state_)),
      slot_index_(std::exchange(other.slot_index_, 0U)),
      view_(std::exchange(other.view_, std::span<std::byte>{})) {}

MetalCacheRuntime::StagingLease& MetalCacheRuntime::StagingLease::operator=(
    StagingLease&& other) noexcept {
  if (this != &other) {
    release();
    state_ = std::move(other.state_);
    slot_index_ = std::exchange(other.slot_index_, 0U);
    view_ = std::exchange(other.view_, std::span<std::byte>{});
  }
  return *this;
}

MetalCacheRuntime::StagingLease::~StagingLease() { release(); }

void MetalCacheRuntime::StagingLease::release() noexcept {
  if (state_) {
    state_->release_staging_slot(slot_index_);
    state_.reset();
  }
  slot_index_ = 0;
  view_ = {};
}

// --- Production Producer-Driven BatchExecutor ------------------------------

namespace {

class ProducerCacheBatchExecutor final : public inference::BatchExecutor {
 public:
  ProducerCacheBatchExecutor(std::shared_ptr<MetalCacheRuntime> runtime,
                             std::shared_ptr<MetalCacheRuntime::State> state,
                             std::shared_ptr<const CacheRowProducer> producer)
      : runtime_(std::move(runtime)),
        state_(std::move(state)),
        producer_(std::move(producer)) {
    const auto& plan = state_->prepared_model->plan();
    const auto& geom = plan.cache_geometry();
    supports_staged_fallback_ = geom.supports_staged_ane_kv;

    // Derive max_rows_per_batch directly from actual runtime staging & command
    // metadata capacities so batch formation never exceeds live resources.
    std::uint64_t decode_row_bytes = 0;
    std::uint32_t decode_row_dispatches = 0;
    std::uint32_t decode_row_plane_descs = 0;
    for (const IndexedGroup& grp : state_->groups) {
      const bool is_fixed =
          (grp.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots);
      const std::uint64_t grp_b =
          state_->compute_group_staging_bytes(grp, 0ULL, 1U, 1U, false);
      decode_row_bytes += align_up_staging(grp_b);
      const std::uint32_t xfers_per_row = is_fixed ? 3U : 2U;
      const std::uint32_t bufs = std::max<std::uint32_t>(
          1U, static_cast<std::uint32_t>(grp.buffer_runs.size()));
      decode_row_dispatches += xfers_per_row * bufs;
      decode_row_plane_descs +=
          xfers_per_row * static_cast<std::uint32_t>(grp.plane_indices.size());
    }
    std::uint32_t bound = kMaxBatchRows;
    if (decode_row_bytes > 0 && state_->max_staging_slot_bytes > 0) {
      const std::uint64_t by_stg =
          state_->max_staging_slot_bytes / decode_row_bytes;
      bound = std::min<std::uint32_t>(
          bound,
          static_cast<std::uint32_t>(std::max<std::uint64_t>(1ULL, by_stg)));
    }
    if (!state_->slots.empty()) {
      const CommandSlot& s0 = state_->slots[0];
      if (decode_row_dispatches > 0) {
        bound = std::min<std::uint32_t>(
            bound, std::max<std::uint32_t>(
                       1U, s0.max_dispatches / decode_row_dispatches));
      }
      if (decode_row_plane_descs > 0) {
        bound = std::min<std::uint32_t>(
            bound, std::max<std::uint32_t>(
                       1U, s0.plane_desc_capacity / decode_row_plane_descs));
      }
    }
    max_rows_per_batch_ = std::max<std::uint32_t>(1U, bound);
  }

  inference::BatchCapabilities capabilities() const override {
    inference::BatchCapabilities caps{};
    caps.supports_mixed_prefill_decode_batch = false;
    caps.supports_retained_logits = false;
    const std::uint32_t cmd_slots =
        static_cast<std::uint32_t>(state_->slots.size());
    const std::uint32_t stg_slots =
        static_cast<std::uint32_t>(state_->staging_slots.size());
    caps.max_in_flight_submissions =
        stg_slots > 0 ? std::min(cmd_slots, stg_slots) : cmd_slots;
    caps.supports_block_table_state = true;
    caps.max_rows_per_batch = max_rows_per_batch_;
    return caps;
  }

  Result<void> submit_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const override {
    METALLM_DIAG_PHASE(kPrefill);
    if (submission.rows.empty() || submission.rows.size() > kMaxBatchRows) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "batch submission row count outside MetalCacheRuntime bounds");
    }

    const std::uint32_t row_count =
        static_cast<std::uint32_t>(submission.rows.size());

    // Phase 0: Pre-calculate exact staging buckets for the entire submission
    // BEFORE acquiring any staging lease or command slot so a submission can
    // NEVER wait on leases it already holds (no self-deadlock, no AB-BA
    // deadlock between command slots and staging slots).
    std::array<std::uint64_t, kMaxLeasesPerCommandSlot> bucket_bytes{};
    std::uint32_t needed_buckets = 0;
    auto plan_staging_slice =
        [&](std::uint64_t needed) noexcept -> Result<void> {
      if (needed == 0) {
        return {};
      }
      if (needed > state_->max_staging_slot_bytes) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "requested staging bytes exceed planned staging slot capacity");
      }
      if (needed_buckets > 0) {
        const std::uint64_t aligned =
            align_up_staging(bucket_bytes[needed_buckets - 1U]);
        if (aligned <= state_->max_staging_slot_bytes &&
            needed <= (state_->max_staging_slot_bytes - aligned)) {
          bucket_bytes[needed_buckets - 1U] = aligned + needed;
          return {};
        }
      }
      if (needed_buckets >= bucket_bytes.size() ||
          needed_buckets >= state_->staging_slots.size()) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "batch submission staging requirements exceed available staging "
            "slots");
      }
      bucket_bytes[needed_buckets++] = needed;
      return {};
    };

    for (std::uint32_t r_idx = 0; r_idx < row_count; ++r_idx) {
      const inference::BatchRow& row = submission.rows[r_idx];
      if (row.phase != inference::BatchRowPhase::kPrefillChunk &&
          row.phase != inference::BatchRowPhase::kDecodeStep) {
        continue;
      }
      for (const inference::BatchPhysicalGroupBinding& pg :
           row.private_state.physical_groups) {
        const IndexedGroup* grp = state_->find_group(pg.physical_group_id);
        if (grp == nullptr) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "batch row references unknown physical_group_id");
        }
        if (pg.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
          if (!pg.private_working_slot.has_value()) {
            continue;
          }
          const std::uint64_t fixed_bytes =
              state_->compute_group_staging_bytes(*grp, 0ULL, 1U, 1U, false);
          if (auto ok = plan_staging_slice(fixed_bytes); !ok) {
            return std::unexpected(ok.error());
          }
          continue;
        }
        if (row.valid_tokens == 0 || pg.page_table.empty()) {
          continue;
        }
        const bool want_direct =
            (row.phase == inference::BatchRowPhase::kPrefillChunk &&
             row.prefill_route == inference::PrefillHandoffRoute::kAneDirect);
        const bool is_staged =
            (row.phase == inference::BatchRowPhase::kPrefillChunk &&
             (row.prefill_route == inference::PrefillHandoffRoute::kAneStaged ||
              (want_direct && supports_staged_fallback_)));
        if (want_direct && !supports_staged_fallback_) {
          continue;
        }
        const std::uint64_t grp_bytes = state_->compute_group_staging_bytes(
            *grp, row.start_position, row.valid_tokens, row.padded_tokens,
            is_staged);
        if (auto ok = plan_staging_slice(grp_bytes); !ok) {
          return std::unexpected(ok.error());
        }
      }
    }

    // Phase 1: Atomically claim 1 CommandSlot + all `needed_buckets`
    // StagingSlots in a single lock/wait while holding ZERO resources.
    std::uint32_t slot_idx = 0;
    std::array<MetalCacheRuntime::StagingLease, kMaxLeasesPerCommandSlot>
        leases{};
    std::uint32_t lease_count = 0;
    {
      std::array<std::uint32_t, kMaxLeasesPerCommandSlot> picked_stg{};
      std::optional<std::uint32_t> picked_cmd;
      auto try_pick_all_locked = [&]() noexcept -> bool {
        picked_cmd.reset();
        for (std::uint32_t i = 0; i < state_->slots.size(); ++i) {
          if (!state_->slots[i].in_use) {
            picked_cmd = i;
            break;
          }
        }
        if (!picked_cmd.has_value()) {
          return false;
        }
        std::array<bool, 64> temp_used{};
        for (std::uint32_t b = 0; b < needed_buckets; ++b) {
          std::optional<std::uint32_t> best;
          for (std::uint32_t s = 0; s < state_->staging_slots.size(); ++s) {
            const StagingSlot& ss = state_->staging_slots[s];
            const bool already = (s < temp_used.size() && temp_used[s]);
            if (ss.in_use || already || ss.capacity_bytes < bucket_bytes[b]) {
              continue;
            }
            if (!best.has_value() ||
                ss.capacity_bytes <
                    state_->staging_slots[*best].capacity_bytes) {
              best = s;
            }
          }
          if (!best.has_value()) {
            return false;
          }
          picked_stg[b] = *best;
          if (*best < temp_used.size()) {
            temp_used[*best] = true;
          }
        }
        return true;
      };

      std::unique_lock lock(state_->mutex);
      state_->cv.wait(
          lock, [&] { return state_->shutting_down || try_pick_all_locked(); });
      if (state_->shutting_down || !picked_cmd.has_value()) {
        return internal::fail_static(kStage, ErrorCode::kCancelled,
                                     "MetalCacheRuntime is shutting down",
                                     Retryability::kTransient);
      }
      slot_idx = *picked_cmd;
      CommandSlot& s = state_->slots[slot_idx];
      s.in_use = true;
      s.completed = false;
      s.gpu_ok = false;
      s.collect_timing = false;
      s.mode = CommandSlotMode::kAsyncBatch;
      ++state_->in_flight;

      lease_count = needed_buckets;
      for (std::uint32_t b = 0; b < needed_buckets; ++b) {
        StagingSlot& ss = state_->staging_slots[picked_stg[b]];
        ss.in_use = true;
        leases[b] = MetalCacheRuntime::State::make_lease(
            state_, picked_stg[b],
            std::span<std::byte>(ss.cpu_ptr,
                                 static_cast<std::size_t>(ss.capacity_bytes)));
      }
    }

    // RAII guard ensures the claimed CommandSlot is released on any early
    // refusal/error return before commit (`leases` release automatically via
    // their own RAII destructors).
    struct CommandSlotGuard {
      MetalCacheRuntime::State* st = nullptr;
      std::uint32_t idx = 0;
      bool armed = true;
      ~CommandSlotGuard() {
        if (armed && st != nullptr) {
          {
            const std::scoped_lock lock(st->mutex);
            st->slots[idx].in_use = false;
            st->slots[idx].async_row_count = 0;
            if (st->in_flight > 0) {
              --st->in_flight;
            }
          }
          st->cv.notify_all();
        }
      }
    } slot_guard{state_.get(), slot_idx, true};

    CommandSlot& slot = state_->slots[slot_idx];

    std::uint32_t active_lease_idx = 0;
    std::uint64_t active_lease_cursor = 0;
    struct ReservedStaging {
      std::uint32_t slot = 0;
      std::uint64_t offset = 0;
      std::span<std::byte> view;
    };

    auto suballocate_staging =
        [&](std::uint64_t needed_bytes) noexcept -> Result<ReservedStaging> {
      if (needed_bytes == 0) {
        return ReservedStaging{};
      }
      while (active_lease_idx < lease_count) {
        const std::uint64_t aligned = align_up_staging(active_lease_cursor);
        auto& cur = leases[active_lease_idx];
        if (aligned <= cur.capacity_bytes() &&
            needed_bytes <= (cur.capacity_bytes() - aligned)) {
          const ReservedStaging out{
              .slot = cur.slot_index(),
              .offset = aligned,
              .view =
                  cur.bytes().subspan(static_cast<std::size_t>(aligned),
                                      static_cast<std::size_t>(needed_bytes))};
          active_lease_cursor = aligned + needed_bytes;
          return out;
        }
        ++active_lease_idx;
        active_lease_cursor = 0;
      }
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "batch submission exceeded pre-reserved staging slice capacity");
    };

    std::size_t xfer_count = 0;
    const std::size_t max_xfers = slot.pending_transfers.size();
    auto push_xfer = [&](const CacheTransferDescriptor& d) noexcept -> bool {
      if (xfer_count >= max_xfers) {
        return false;
      }
      slot.pending_transfers[xfer_count++] = d;
      return true;
    };

    std::array<PendingBatchRowInfo, kMaxBatchRows> pending_rows{};
    std::array<DirectAnePlaneView, kMaxDirectViewsPerGroup> direct_views{};
    std::array<const void*, kMaxDirectViewsPerGroup> returned_ptrs{};

    for (std::uint32_t r_idx = 0; r_idx < row_count; ++r_idx) {
      const inference::BatchRow& row = submission.rows[r_idx];
      PendingBatchRowInfo& dst = pending_rows[r_idx];
      dst.turn_id = row.turn_id;
      dst.slot_index = row.slot_index;
      dst.phase = row.phase;
      dst.valid_tokens = row.valid_tokens;
      dst.storage_generation = row.private_state.storage_generation;
      dst.start_position = row.start_position;

      // 1. Always execute scheduler-required copy-on-write / resume copies
      //    BEFORE this row's own writes.
      for (const inference::BatchStateCopy& cp :
           row.private_state.pending_copies) {
        CacheTransferDescriptor d{};
        d.physical_group_id = cp.physical_group_id;
        d.src_page_or_slot = cp.src_block_or_slot;
        d.dst_page_or_slot = cp.dst_block_or_slot;
        d.valid_tokens = cp.valid_tokens > 0 ? cp.valid_tokens : cp.valid_rows;
        if (cp.kind == inference::BatchStateCopy::Kind::kPartialKvBlock) {
          d.op = CacheTransferDescriptor::Op::kCopyPartialTail;
          if (!push_xfer(d)) {
            return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                         "too many cache transfers in batch");
          }
        } else if (cp.kind ==
                   inference::BatchStateCopy::Kind::kFixedCheckpoint) {
          const IndexedGroup* grp = state_->find_group(cp.physical_group_id);
          if (grp != nullptr && cp.src_block_or_slot < grp->capacity_count &&
              cp.dst_block_or_slot < grp->capacity_count) {
            d.op = CacheTransferDescriptor::Op::kCopyFixedCheckpoint;
            if (!push_xfer(d)) {
              return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                           "too many cache transfers in batch");
            }
          }
        }
      }

      // 2. Produce and bind every physical group for prefill / decode rows.
      const std::size_t row_write_xfer_mark = xfer_count;
      bool all_groups_produced = true;

      if (row.phase == inference::BatchRowPhase::kPrefillChunk ||
          row.phase == inference::BatchRowPhase::kDecodeStep) {
        for (const inference::BatchPhysicalGroupBinding& pg :
             row.private_state.physical_groups) {
          const IndexedGroup* grp = state_->find_group(pg.physical_group_id);
          if (grp == nullptr) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "batch row references unknown physical_group_id");
          }

          if (pg.kind ==
              runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
            if (!pg.private_working_slot.has_value()) {
              all_groups_produced = false;
              continue;
            }
            const std::uint64_t fixed_bytes =
                state_->compute_group_staging_bytes(*grp, 0ULL, 1U, 1U, false);
            auto stg = suballocate_staging(fixed_bytes);
            if (!stg) {
              return std::unexpected(stg.error());
            }
            std::uint64_t written = 0;
            auto prod = producer_->produce_staged_group_row(
                row, pg.physical_group_id, stg->view, written);
            if (!prod) {
              dst.row_error = true;
              dst.row_error_code = prod.error().code;
              dst.row_error_retryability = prod.error().retryability;
              dst.row_error_detail =
                  "fixed-state producer failed for cache row";
              all_groups_produced = false;
              break;
            }
            if (!prod->produced_state || written < fixed_bytes) {
              all_groups_produced = false;
              continue;
            }
            CacheTransferDescriptor wr{};
            wr.op = CacheTransferDescriptor::Op::kPagedAppend;
            wr.physical_group_id = pg.physical_group_id;
            wr.dst_page_or_slot = *pg.private_working_slot;
            wr.valid_tokens = 1U;
            wr.padded_tokens = 1U;
            wr.source_encoding = prod->source_encoding;
            wr.staging_slot = stg->slot;
            wr.staging_offset_bytes = stg->offset;
            wr.staging_byte_length = fixed_bytes;
            if (!push_xfer(wr)) {
              return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                           "too many cache transfers in batch");
            }

            // Capture checkpoint ONLY after advancing the working slot (the
            // encoder inserts an explicit Metal 4 intrapass barrier between
            // consecutive transfers).
            if (const auto cap_slot = row.checkpoint_capture_slot;
                cap_slot.has_value()) {
              CacheTransferDescriptor cap{};
              cap.op = CacheTransferDescriptor::Op::kCopyFixedCheckpoint;
              cap.physical_group_id = pg.physical_group_id;
              cap.src_page_or_slot = *pg.private_working_slot;
              cap.dst_page_or_slot = *cap_slot;
              if (!push_xfer(cap)) {
                return internal::fail_static(
                    kStage, ErrorCode::kLimitExceeded,
                    "too many cache transfers in batch");
              }
            }
            continue;
          }

          if (row.valid_tokens == 0) {
            continue;
          }
          if (pg.page_table.empty()) {
            all_groups_produced = false;
            continue;
          }

          const bool want_direct =
              (row.phase == inference::BatchRowPhase::kPrefillChunk &&
               row.prefill_route == inference::PrefillHandoffRoute::kAneDirect);
          bool use_staged_scatter =
              (row.phase == inference::BatchRowPhase::kPrefillChunk &&
               row.prefill_route == inference::PrefillHandoffRoute::kAneStaged);

          if (want_direct) {
            if (!pg.uses_direct_ane_run || pg.direct_run_page_count == 0) {
              if (!supports_staged_fallback_) {
                dst.row_error = true;
                dst.row_error_code = ErrorCode::kUnsupported;
                dst.row_error_retryability = Retryability::kPermanent;
                dst.row_error_detail =
                    "direct ANE prefill row missing contiguous direct run "
                    "without staged fallback";
                all_groups_produced = false;
                break;
              }
              use_staged_scatter = true;
            } else {
              auto bound = runtime_->bind_direct_ane_output_views(
                  pg.physical_group_id, pg.direct_run_start_page,
                  pg.direct_run_page_count, direct_views);
              if (!bound) {
                if (!supports_staged_fallback_) {
                  dst.row_error = true;
                  dst.row_error_code = bound.error().code;
                  dst.row_error_retryability = bound.error().retryability;
                  dst.row_error_detail =
                      "failed to bind direct ANE output views";
                  all_groups_produced = false;
                  break;
                }
                use_staged_scatter = true;
              } else {
                const std::size_t n_views = *bound;
                std::fill_n(returned_ptrs.begin(), n_views, nullptr);
                auto dprod = producer_->produce_direct_ane_row(
                    row, pg.physical_group_id,
                    std::span<const DirectAnePlaneView>(direct_views.data(),
                                                        n_views),
                    std::span<const void*>(returned_ptrs.data(), n_views));
                const bool accepted =
                    dprod.has_value() && dprod->produced_state &&
                    MetalCacheRuntime::accept_direct_ane_output_backing(
                        std::span<const DirectAnePlaneView>(direct_views.data(),
                                                            n_views),
                        std::span<const void* const>(returned_ptrs.data(),
                                                     n_views));
                if (accepted) {
                  continue;  // Verified zero-copy direct output accepted.
                }
                if (!supports_staged_fallback_) {
                  dst.row_error = true;
                  dst.row_error_code = ErrorCode::kUnsupported;
                  dst.row_error_retryability = Retryability::kTransient;
                  dst.row_error_detail =
                      "direct ANE output backing rejected without prepared "
                      "staged fallback";
                  all_groups_produced = false;
                  break;
                }
                use_staged_scatter = true;
              }
            }
          }

          const std::uint64_t group_stg_bytes =
              state_->compute_group_staging_bytes(
                  *grp, row.start_position, row.valid_tokens, row.padded_tokens,
                  use_staged_scatter);
          if (group_stg_bytes == 0) {
            continue;
          }
          auto stg = suballocate_staging(group_stg_bytes);
          if (!stg) {
            return std::unexpected(stg.error());
          }
          std::uint64_t written = 0;
          auto prod = producer_->produce_staged_group_row(
              row, pg.physical_group_id, stg->view, written);
          if (!prod) {
            dst.row_error = true;
            dst.row_error_code = prod.error().code;
            dst.row_error_retryability = prod.error().retryability;
            dst.row_error_detail = "staged cache producer failed for row";
            all_groups_produced = false;
            break;
          }
          if (!prod->produced_state || written < group_stg_bytes) {
            all_groups_produced = false;
            continue;
          }

          CacheTransferDescriptor app{};
          app.op = use_staged_scatter
                       ? CacheTransferDescriptor::Op::kStagedScatter
                       : CacheTransferDescriptor::Op::kPagedAppend;
          app.physical_group_id = pg.physical_group_id;
          app.start_token = row.start_position;
          app.valid_tokens = row.valid_tokens;
          app.padded_tokens = row.padded_tokens;
          app.page_table_base_logical_page = pg.page_table_base_logical_page;
          app.page_table = pg.page_table;
          app.source_encoding = prod->source_encoding;
          app.staging_slot = stg->slot;
          app.staging_offset_bytes = stg->offset;
          app.staging_byte_length = group_stg_bytes;
          if (!push_xfer(app)) {
            return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                         "too many cache transfers in batch");
          }
        }
      }

      // Drop partial unconfirmed writes for this row so missing/short group
      // production never leaves partially-written private cache pages or
      // unconfirmed checkpoint captures.
      if (!all_groups_produced || dst.row_error) {
        xfer_count = row_write_xfer_mark;
      }

      // 3. Sampling for projection / decode rows (never scripted in
      //    production).
      if (!dst.row_error &&
          (row.phase == inference::BatchRowPhase::kProjectAndSample ||
           row.phase == inference::BatchRowPhase::kDecodeStep)) {
        auto sampled = producer_->sample_row(row);
        if (!sampled) {
          dst.row_error = true;
          dst.row_error_code = sampled.error().code;
          dst.row_error_retryability = sampled.error().retryability;
          dst.row_error_detail = "row sampler failed";
          all_groups_produced = false;
        } else {
          dst.produced_token = sampled->produced_token;
          dst.sampled_token_id = sampled->sampled_token_id;
          dst.sampled_token_processed = sampled->sampled_token_processed;
          if (row.phase == inference::BatchRowPhase::kProjectAndSample) {
            all_groups_produced = sampled->produced_state;
          } else {
            all_groups_produced =
                all_groups_produced && sampled->produced_state;
          }
        }
      }

      dst.produced_state = (!dst.row_error) && all_groups_produced;
    }

    slot.async_row_count = row_count;
    for (std::uint32_t i = 0; i < row_count; ++i) {
      slot.async_rows[i] = pending_rows[i];
    }

    {
      METALLM_DIAG_OWNER(kFramework);
      const ScopedAutoreleasePool pool;
      if (xfer_count > 0) {
        auto enc_res = state_->encode_transfers_into_slot(
            slot, std::span<const CacheTransferDescriptor>(
                      slot.pending_transfers.data(), xfer_count));
        if (!enc_res) {
          return std::unexpected(enc_res.error());
        }
        slot.encoded_metrics = *enc_res;
      } else {
        slot.encoded_metrics = CacheExecutionMetrics{};
        slot.allocator->reset();
        slot.command_buffer->beginCommandBuffer(slot.allocator.get());
        slot.command_buffer->endCommandBuffer();
      }

      // Transfer staging lease ownership and disarm RAII guard right before
      // GPU commit; `on_feedback` releases them once the GPU completes.
      slot.held_staging_count = lease_count;
      for (std::uint32_t i = 0; i < lease_count; ++i) {
        slot.held_staging_leases[i] = std::move(leases[i]);
      }

      slot.async_completion = std::move(completion);
      slot_guard.armed = false;
      slot.commit_options->addFeedbackHandler(slot.feedback_block);
      const MTL4::CommandBuffer* cbs[1] = {slot.command_buffer.get()};
      state_->queue->commit(cbs, 1, slot.commit_options.get());
    }
    return {};
  }

 private:
  std::shared_ptr<MetalCacheRuntime> runtime_;
  std::shared_ptr<MetalCacheRuntime::State> state_;
  std::shared_ptr<const CacheRowProducer> producer_;
  bool supports_staged_fallback_ = false;
  std::uint32_t max_rows_per_batch_ = kMaxBatchRows;
};

}  // namespace

// --- MetalCacheRuntime public implementation -------------------------------

MetalCacheRuntime::MetalCacheRuntime(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

MetalCacheRuntime::~MetalCacheRuntime() = default;

Result<std::shared_ptr<MetalCacheRuntime>> MetalCacheRuntime::create(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalCacheRuntimeOptions options) {
  if (!prepared_model) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "MetalCacheRuntime requires a non-null PreparedModel");
  }
  const runtime::PreparedModel::State& prep_state =
      runtime::preparation_internal::PreparedModelAccess::state(
          *prepared_model);
  const auto& geom = prep_state.plan.cache_geometry();
  if (geom.physical_groups.empty() || prep_state.cache_planes.empty()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "PreparedModel has no physical cache groups or cache planes");
  }
  const auto& xfer_res = prep_state.cache_transfer_resources;
  if (xfer_res.staging_slices.empty() ||
      xfer_res.command_metadata_slices.empty()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "PreparedModel has no planned cache transfer staging or metadata "
        "resources");
  }
  const bool plan_uses_ane =
      prep_state.plan.prefill_preview().selected_fresh_target ==
          runtime::ExecutionTarget::kAne ||
      prep_state.plan.prefill_preview().selected_resumed_target ==
          runtime::ExecutionTarget::kAne;
  if (auto feasible =
          runtime::planning_internal::validate_cache_transfer_feasibility(
              geom, prep_state.plan.scratch_layout(),
              prep_state.plan.settings(), prep_state.plan.max_sequences(),
              plan_uses_ane ? prep_state.plan.ane_capability() : std::nullopt);
      !feasible) {
    return std::unexpected(
        internal::restage(feasible.error(), Stage::kPreparation));
  }
  const std::uint32_t planned_cmd_slots =
      static_cast<std::uint32_t>(xfer_res.command_metadata_slices.size());
  const std::uint32_t slot_count =
      options.command_slots > 0 ? options.command_slots : planned_cmd_slots;
  if (slot_count > planned_cmd_slots) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kLimitExceeded,
        "requested command_slots exceeds PreparedModel cache transfer plan");
  }

  const ScopedAutoreleasePool pool;
  auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
  if (!mtl_device) {
    return internal::fail(Stage::kPreparation, ErrorCode::kNotFound,
                          "no Metal device available for MetalCacheRuntime");
  }
  if (prep_state.plan.device_registry_id() != 0 &&
      mtl_device->registryID() != prep_state.plan.device_registry_id()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kInvalidArgument,
        "PreparedModel device registry ID does not match active Metal device");
  }

  const std::span<const std::byte> metallib_bytes = embedded_metallib_bytes();
  if (metallib_bytes.empty()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kNotFound,
        "bundled Metal 4 kernel library is unavailable in this build");
  }
  dispatch_data_t data =
      ::dispatch_data_create(metallib_bytes.data(), metallib_bytes.size(),
                             nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  if (data == nullptr) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to wrap embedded Metal library bytes");
  }
  NS::Error* ns_err = nullptr;
  auto library = own_mtl(mtl_device->newLibrary(data, &ns_err));
  ::dispatch_release(data);
  if (!library) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIntegrity,
        "failed to load bundled Metal kernel library: " + ns_error_str(ns_err));
  }

  auto comp_desc = own_mtl(MTL4::CompilerDescriptor::alloc()->init());
  if (!comp_desc) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTL4CompilerDescriptor");
  }
  ns_err = nullptr;
  auto compiler = own_mtl(mtl_device->newCompiler(comp_desc.get(), &ns_err));
  if (!compiler) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kIo,
        "failed to create MTL4Compiler: " + ns_error_str(ns_err));
  }

  auto pso_partial = build_cache_pipeline(*compiler, library.get(),
                                          "cache_copy_partial_page_rows");
  if (!pso_partial) return std::unexpected(pso_partial.error());
  auto pso_fixed = build_cache_pipeline(*compiler, library.get(),
                                        "cache_copy_fixed_checkpoint");
  if (!pso_fixed) return std::unexpected(pso_fixed.error());
  auto pso_append =
      build_cache_pipeline(*compiler, library.get(), "cache_paged_append_rows");
  if (!pso_append) return std::unexpected(pso_append.error());
  auto pso_scatter = build_cache_pipeline(*compiler, library.get(),
                                          "cache_scatter_staged_handoff");
  if (!pso_scatter) return std::unexpected(pso_scatter.error());
  auto pso_gather =
      build_cache_pipeline(*compiler, library.get(), "cache_gather_paged_rows");
  if (!pso_gather) return std::unexpected(pso_gather.error());

  auto queue = own_mtl(mtl_device->newMTL4CommandQueue());
  if (!queue) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIo,
                          "failed to create MTL4CommandQueue");
  }

  auto st = std::make_shared<State>();
  st->prepared_model = std::move(prepared_model);
  st->active_use = st->prepared_model->acquire_active_use();
  st->device = std::move(mtl_device);
  st->queue = std::move(queue);
  st->pso_partial_copy = std::move(*pso_partial);
  st->pso_fixed_copy = std::move(*pso_fixed);
  st->pso_paged_append = std::move(*pso_append);
  st->pso_staged_scatter = std::move(*pso_scatter);
  st->pso_paged_gather = std::move(*pso_gather);
  st->planes = prep_state.cache_planes;
  st->prepared_buffers = prep_state.buffers;

  // Pre-index groups and per-buffer plane runs once at initialization.
  st->groups.reserve(geom.physical_groups.size());
  for (const runtime::PhysicalStateGroup& pg : geom.physical_groups) {
    IndexedGroup ig{};
    ig.group_id = pg.group_id;
    ig.kind = pg.kind;
    ig.logical_page_tokens = pg.logical_page_tokens;
    ig.capacity_count = pg.capacity_count;
    for (std::uint32_t pi = 0; pi < st->planes.size(); ++pi) {
      const runtime::PreparedCachePlane& plane = st->planes[pi];
      if (plane.physical_group_id != pg.group_id) {
        continue;
      }
      if (plane.buffer >= st->prepared_buffers.size() ||
          st->prepared_buffers[plane.buffer] == nullptr) {
        return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                              "cache plane references missing Metal buffer");
      }
      ig.plane_indices.push_back(pi);
      GroupBufferRun* target_run = nullptr;
      for (GroupBufferRun& run : ig.buffer_runs) {
        if (run.buffer_index == plane.buffer) {
          target_run = &run;
          break;
        }
      }
      if (target_run == nullptr) {
        MTL::Buffer* buf = st->prepared_buffers[plane.buffer];
        ig.buffer_runs.push_back(
            GroupBufferRun{.buffer_index = plane.buffer,
                           .buffer = buf,
                           .buffer_gpu_address = buf->gpuAddress(),
                           .plane_indices = {}});
        target_run = &ig.buffer_runs.back();
      }
      target_run->plane_indices.push_back(pi);
    }
    st->groups.push_back(std::move(ig));
  }

  // Bind directly to `PreparedModel`'s budgeted staging slices (zero new
  // device allocations).
  st->staging_slots.reserve(xfer_res.staging_slices.size());
  for (const runtime::PreparedCacheStagingSlice& slice :
       xfer_res.staging_slices) {
    if (slice.buffer >= st->prepared_buffers.size() ||
        st->prepared_buffers[slice.buffer] == nullptr) {
      return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                            "cache staging slice references missing buffer");
    }
    MTL::Buffer* buf = st->prepared_buffers[slice.buffer];
    if (buf->contents() == nullptr ||
        !internal::range_within(slice.offset, slice.size_bytes,
                                buf->length())) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "cache staging slice is not CPU-visible or exceeds buffer bounds");
    }
    st->staging_slots.push_back(StagingSlot{
        .buffer_index = slice.buffer,
        .buffer = buf,
        .gpu_address = buf->gpuAddress() + slice.offset,
        .cpu_ptr = static_cast<std::byte*>(buf->contents()) + slice.offset,
        .capacity_bytes = slice.size_bytes,
        .in_use = false});
    st->max_staging_slot_bytes =
        std::max(st->max_staging_slot_bytes, slice.size_bytes);
  }

  auto rs_desc = own_mtl(MTL::ResidencySetDescriptor::alloc()->init());
  if (!rs_desc) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTLResidencySetDescriptor");
  }
  rs_desc->setInitialCapacity(
      std::max<std::size_t>(1U, st->prepared_buffers.size()));
  ns_err = nullptr;
  st->residency = own_mtl(st->device->newResidencySet(rs_desc.get(), &ns_err));
  if (!st->residency) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kResourceExhausted,
        "failed to create MTLResidencySet: " + ns_error_str(ns_err));
  }
  for (MTL::Buffer* buf : st->prepared_buffers) {
    if (buf != nullptr) {
      st->residency->addAllocation(buf);
    }
  }

  st->slots.resize(slot_count);
  for (std::uint32_t i = 0; i < slot_count; ++i) {
    const runtime::PreparedCacheCommandMetadataSlice& cmd_slice =
        xfer_res.command_metadata_slices[i];
    if (cmd_slice.buffer >= st->prepared_buffers.size() ||
        st->prepared_buffers[cmd_slice.buffer] == nullptr) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "cache command metadata slice references missing buffer");
    }
    MTL::Buffer* meta_buf = st->prepared_buffers[cmd_slice.buffer];
    if (meta_buf->contents() == nullptr ||
        !internal::range_within(cmd_slice.params_offset, cmd_slice.params_bytes,
                                meta_buf->length()) ||
        !internal::range_within(cmd_slice.plane_descs_offset,
                                cmd_slice.plane_descs_bytes,
                                meta_buf->length()) ||
        !internal::range_within(cmd_slice.page_table_offset,
                                cmd_slice.page_table_bytes,
                                meta_buf->length())) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "cache command metadata slice exceeds budgeted buffer bounds");
    }

    CommandSlot& slot = st->slots[i];
    slot.allocator = own_mtl(st->device->newCommandAllocator());
    slot.command_buffer = own_mtl(st->device->newCommandBuffer());
    auto at_desc = own_mtl(MTL4::ArgumentTableDescriptor::alloc()->init());
    slot.commit_options = own_mtl(MTL4::CommitOptions::alloc()->init());
    if (!slot.allocator || !slot.command_buffer || !at_desc ||
        !slot.commit_options) {
      return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                            "failed to allocate Metal 4 cache command slot");
    }
    at_desc->setMaxBufferBindCount(8);
    at_desc->setInitializeBindings(false);
    ns_err = nullptr;
    slot.arg_table =
        own_mtl(st->device->newArgumentTable(at_desc.get(), &ns_err));
    if (!slot.arg_table) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kResourceExhausted,
          "failed to create MTL4ArgumentTable: " + ns_error_str(ns_err));
    }

    auto* meta_base = static_cast<std::byte*>(meta_buf->contents());
    const MTL::GPUAddress meta_gpu = meta_buf->gpuAddress();
    slot.params_gpu_address = meta_gpu + cmd_slice.params_offset;
    slot.plane_descs_gpu_address = meta_gpu + cmd_slice.plane_descs_offset;
    slot.page_table_gpu_address = meta_gpu + cmd_slice.page_table_offset;
    slot.params_cpu = meta_base + cmd_slice.params_offset;
    slot.plane_descs_cpu = reinterpret_cast<CachePlaneGpuDesc*>(
        meta_base + cmd_slice.plane_descs_offset);
    slot.page_table_cpu = reinterpret_cast<std::uint32_t*>(
        meta_base + cmd_slice.page_table_offset);
    slot.max_dispatches = std::min<std::uint32_t>(
        xfer_res.spec.max_dispatches_per_slot,
        static_cast<std::uint32_t>(cmd_slice.params_bytes / 64ULL));
    slot.plane_desc_capacity = std::min<std::uint32_t>(
        xfer_res.spec.plane_descs_per_slot,
        static_cast<std::uint32_t>(cmd_slice.plane_descs_bytes /
                                   sizeof(CachePlaneGpuDesc)));
    slot.page_table_capacity = std::min<std::uint32_t>(
        xfer_res.spec.page_table_entries_per_slot,
        static_cast<std::uint32_t>(cmd_slice.page_table_bytes /
                                   sizeof(std::uint32_t)));
    slot.pending_transfers.resize(
        std::max<std::uint32_t>(64U, slot.max_dispatches));

    // Prime command allocator encoding heap once before steady-state use.
    slot.allocator->reset();
    slot.command_buffer->beginCommandBuffer(slot.allocator.get());
    MTL4::ComputeCommandEncoder* prime_enc =
        slot.command_buffer->computeCommandEncoder();
    prime_enc->setArgumentTable(slot.arg_table.get());
    slot.arg_table->setAddress(slot.params_gpu_address, 0);
    slot.arg_table->setAddress(slot.plane_descs_gpu_address, 1);
    slot.arg_table->setAddress(slot.page_table_gpu_address, 2);
    slot.arg_table->setAddress(st->staging_slots[0].gpu_address, 3);
    slot.arg_table->setAddress(st->staging_slots[0].gpu_address, 4);
    prime_enc->setComputePipelineState(st->pso_partial_copy.get());
    prime_enc->dispatchThreadgroups(MTL::Size::Make(1, 1, 1),
                                    MTL::Size::Make(kThreadsPerGroup, 1, 1));
    prime_enc->endEncoding();
    slot.command_buffer->endCommandBuffer();
    slot.allocator->reset();

    State* raw_state = st.get();
    const std::uint32_t slot_index = i;
    slot.feedback_block = Block_copy(^(MTL4::CommitFeedback* feedback) {
      raw_state->on_feedback(slot_index, feedback);
    });
  }

  st->residency->commit();
  st->residency->requestResidency();
  st->queue->addResidencySet(st->residency.get());

  return std::make_shared<MetalCacheRuntime>(std::move(st));
}

Result<std::size_t> MetalCacheRuntime::bind_direct_ane_output_views(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::uint32_t physical_group_id, std::uint32_t start_page,
    std::uint32_t page_count,
    std::span<DirectAnePlaneView> out_views) const noexcept {
  const IndexedGroup* grp = state_->find_group(physical_group_id);
  if (grp == nullptr ||
      grp->kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
    return internal::fail_static(
        kStage, ErrorCode::kInvalidArgument,
        "direct ANE output requires a paged physical group");
  }
  if (page_count == 0 || start_page > grp->capacity_count ||
      page_count > grp->capacity_count - start_page) {
    return internal::fail_static(
        kStage, ErrorCode::kInvalidArgument,
        "direct ANE page run is out of physical group bounds");
  }
  if (grp->plane_indices.size() > out_views.size()) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "caller out_views span too small for physical group planes");
  }

  std::size_t written = 0;
  for (const std::uint32_t pi : grp->plane_indices) {
    const runtime::PreparedCachePlane& plane = state_->planes[pi];
    if (!plane.direct_ane_compatible || !plane.cpu_visible ||
        plane.encoding != Encoding::kF16) {
      return internal::fail_static(
          kStage, ErrorCode::kUnsupported,
          "physical group plane is not direct shared FP16 ANE compatible");
    }
    MTL::Buffer* buf = state_->prepared_buffers[plane.buffer];
    if (buf == nullptr || buf->contents() == nullptr) {
      return internal::fail_static(
          kStage, ErrorCode::kUnsupported,
          "cache plane buffer is not CPU-visible for direct ANE view binding");
    }
    const std::uint64_t run_offset =
        plane.base_offset + static_cast<std::uint64_t>(start_page) *
                                plane.page_or_slot_stride_bytes;
    const std::uint64_t run_bytes = static_cast<std::uint64_t>(page_count) *
                                    plane.page_or_slot_stride_bytes;
    if (!internal::range_within(run_offset, run_bytes, buf->length())) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "direct ANE plane interior slice exceeds Metal buffer length");
    }
    out_views[written++] = DirectAnePlaneView{
        .plane_index = pi,
        .owner_id = plane.owner_id,
        .kind = plane.kind,
        .encoding = plane.encoding,
        .data = static_cast<std::byte*>(buf->contents()) + run_offset,
        .byte_length = run_bytes,
        .start_page = start_page,
        .page_count = page_count,
        .padded_tokens = page_count * plane.logical_page_tokens,
        .heads = plane.heads,
        .head_dim = plane.head_dim,
        .row_stride_bytes = plane.row_stride_bytes};
  }
  return written;
}

bool MetalCacheRuntime::accept_direct_ane_output_backing(
    std::span<const DirectAnePlaneView> requested_views,
    std::span<const void* const> returned_data_ptrs) noexcept {
  if (requested_views.empty() ||
      requested_views.size() != returned_data_ptrs.size()) {
    return false;
  }
  for (std::size_t i = 0; i < requested_views.size(); ++i) {
    if (requested_views[i].data == nullptr ||
        returned_data_ptrs[i] != requested_views[i].data) {
      return false;
    }
  }
  return true;
}

std::uint32_t MetalCacheRuntime::staging_slot_count() const noexcept {
  return static_cast<std::uint32_t>(state_->staging_slots.size());
}

std::uint64_t MetalCacheRuntime::staging_slot_capacity_bytes(
    std::uint32_t slot_index) const noexcept {
  if (slot_index >= state_->staging_slots.size()) {
    return 0;
  }
  return state_->staging_slots[slot_index].capacity_bytes;
}

std::uint32_t MetalCacheRuntime::command_slot_count() const noexcept {
  return static_cast<std::uint32_t>(state_->slots.size());
}

Result<MetalCacheRuntime::StagingLease>
MetalCacheRuntime::try_acquire_staging_lease(
    std::uint64_t min_bytes) const noexcept {
  if (min_bytes > state_->max_staging_slot_bytes) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "requested staging bytes exceed planned staging slot capacity");
  }
  const std::scoped_lock lock(state_->mutex);
  if (state_->shutting_down) {
    return internal::fail_static(kStage, ErrorCode::kCancelled,
                                 "MetalCacheRuntime is shutting down",
                                 Retryability::kTransient);
  }
  const auto picked = state_->find_free_staging_slot_locked(min_bytes);
  if (!picked.has_value()) {
    return internal::fail_static(kStage, ErrorCode::kBusy,
                                 "all planned staging slots are in use",
                                 Retryability::kTransient);
  }
  StagingSlot& s = state_->staging_slots[*picked];
  s.in_use = true;
  return StagingLease(state_, *picked,
                      std::span<std::byte>(s.cpu_ptr, static_cast<std::size_t>(
                                                          s.capacity_bytes)));
}

Result<MetalCacheRuntime::StagingLease>
MetalCacheRuntime::acquire_staging_lease(std::uint64_t min_bytes) const {
  if (min_bytes > state_->max_staging_slot_bytes) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "requested staging bytes exceed planned staging slot capacity");
  }
  std::unique_lock lock(state_->mutex);
  std::optional<std::uint32_t> picked;
  state_->cv.wait(lock, [&] {
    if (state_->shutting_down) {
      return true;
    }
    picked = state_->find_free_staging_slot_locked(min_bytes);
    return picked.has_value();
  });
  if (state_->shutting_down || !picked.has_value()) {
    return internal::fail_static(kStage, ErrorCode::kCancelled,
                                 "MetalCacheRuntime is shutting down",
                                 Retryability::kTransient);
  }
  StagingSlot& s = state_->staging_slots[*picked];
  s.in_use = true;
  return StagingLease(state_, *picked,
                      std::span<std::byte>(s.cpu_ptr, static_cast<std::size_t>(
                                                          s.capacity_bytes)));
}

Result<CacheExecutionMetrics> MetalCacheRuntime::execute_transfers(
    std::span<const CacheTransferDescriptor> transfers) const {
  METALLM_DIAG_PHASE(kPrefill);
  if (transfers.empty()) {
    return CacheExecutionMetrics{};
  }

  std::uint32_t slot_idx = 0;
  {
    std::unique_lock lock(state_->mutex);
    state_->cv.wait(lock, [&] {
      if (state_->shutting_down) {
        return true;
      }
      for (const CommandSlot& s : state_->slots) {
        if (!s.in_use) {
          return true;
        }
      }
      return false;
    });
    if (state_->shutting_down) {
      return internal::fail_static(kStage, ErrorCode::kCancelled,
                                   "MetalCacheRuntime is shutting down",
                                   Retryability::kTransient);
    }
    for (std::uint32_t i = 0; i < state_->slots.size(); ++i) {
      if (!state_->slots[i].in_use) {
        slot_idx = i;
        CommandSlot& s = state_->slots[i];
        s.in_use = true;
        s.completed = false;
        s.gpu_ok = false;
        s.collect_timing = true;
        s.mode = CommandSlotMode::kSyncExecute;
        ++state_->in_flight;
        break;
      }
    }
  }

  CommandSlot& slot = state_->slots[slot_idx];
  Result<CacheExecutionMetrics> enc_res = CacheExecutionMetrics{};
  {
    METALLM_DIAG_OWNER(kFramework);
    const ScopedAutoreleasePool pool;
    enc_res = state_->encode_transfers_into_slot(slot, transfers);
    if (!enc_res) {
      {
        const std::scoped_lock lock(state_->mutex);
        slot.in_use = false;
        if (state_->in_flight > 0) {
          --state_->in_flight;
        }
      }
      state_->cv.notify_all();
      return std::unexpected(enc_res.error());
    }
    slot.encoded_metrics = *enc_res;
    slot.commit_options->addFeedbackHandler(slot.feedback_block);
    const MTL4::CommandBuffer* cbs[1] = {slot.command_buffer.get()};
    state_->queue->commit(cbs, 1, slot.commit_options.get());
  }

  bool gpu_ok = false;
  double gpu_ms = 0.0;
  {
    std::unique_lock lock(state_->mutex);
    state_->cv.wait(lock, [&] { return slot.completed; });
    gpu_ok = slot.gpu_ok;
    gpu_ms = slot.gpu_time_ms;
    slot.completed = false;
    slot.in_use = false;
    if (state_->in_flight > 0) {
      --state_->in_flight;
    }
  }
  state_->cv.notify_all();

  if (!gpu_ok) {
    return internal::fail_static(kStage, ErrorCode::kIo,
                                 "Metal 4 cache transfer failed on GPU",
                                 Retryability::kTransient);
  }
  CacheExecutionMetrics metrics = *enc_res;
  metrics.gpu_time_ms = gpu_ms;
  return metrics;
}

Result<void> MetalCacheRuntime::submit_transfers(
    std::span<const CacheTransferDescriptor> transfers,
    CacheTransferCallback on_complete, void* ctx, bool collect_timing) const {
  METALLM_DIAG_PHASE(kPrefill);
  if (on_complete == nullptr) {
    return internal::fail_static(
        kStage, ErrorCode::kInvalidArgument,
        "submit_transfers requires a non-null completion callback");
  }
  if (transfers.empty()) {
    on_complete(ctx, true, CacheExecutionMetrics{});
    return {};
  }

  std::uint32_t slot_idx = 0;
  {
    std::unique_lock lock(state_->mutex);
    state_->cv.wait(lock, [&] {
      if (state_->shutting_down) {
        return true;
      }
      for (const CommandSlot& s : state_->slots) {
        if (!s.in_use) {
          return true;
        }
      }
      return false;
    });
    if (state_->shutting_down) {
      return internal::fail_static(kStage, ErrorCode::kCancelled,
                                   "MetalCacheRuntime is shutting down",
                                   Retryability::kTransient);
    }
    for (std::uint32_t i = 0; i < state_->slots.size(); ++i) {
      if (!state_->slots[i].in_use) {
        slot_idx = i;
        CommandSlot& s = state_->slots[i];
        s.in_use = true;
        s.completed = false;
        s.gpu_ok = false;
        s.collect_timing = collect_timing;
        s.mode = CommandSlotMode::kAsyncCallback;
        s.async_transfer_cb = on_complete;
        s.async_transfer_ctx = ctx;
        ++state_->in_flight;
        break;
      }
    }
  }

  CommandSlot& slot = state_->slots[slot_idx];
  {
    METALLM_DIAG_OWNER(kFramework);
    const ScopedAutoreleasePool pool;
    auto enc_res = state_->encode_transfers_into_slot(slot, transfers);
    if (!enc_res) {
      {
        const std::scoped_lock lock(state_->mutex);
        slot.in_use = false;
        slot.async_transfer_cb = nullptr;
        slot.async_transfer_ctx = nullptr;
        if (state_->in_flight > 0) {
          --state_->in_flight;
        }
      }
      state_->cv.notify_all();
      return std::unexpected(enc_res.error());
    }
    slot.encoded_metrics = *enc_res;
    slot.commit_options->addFeedbackHandler(slot.feedback_block);
    const MTL4::CommandBuffer* cbs[1] = {slot.command_buffer.get()};
    state_->queue->commit(cbs, 1, slot.commit_options.get());
  }
  return {};
}

Result<std::shared_ptr<const inference::BatchExecutor>>
create_cache_batch_executor(std::shared_ptr<MetalCacheRuntime> runtime,
                            std::shared_ptr<const CacheRowProducer> producer) {
  if (!runtime || !producer) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "create_cache_batch_executor requires non-null runtime and producer");
  }
  auto state = runtime->state_;
  return std::make_shared<ProducerCacheBatchExecutor>(
      std::move(runtime), std::move(state), std::move(producer));
}

}  // namespace metallm::metal
