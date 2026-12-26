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

using detail::DispatchStepKind;
using detail::DispatchStepSpec;
using detail::kBindingEmbedWeight;
using detail::kBindingNormOut;
using detail::kBindingNormWeight;
using detail::kBindingParams;
using detail::kBindingResidualOut;
using detail::kBindingTokenIds;
using detail::kLinearBindingInput;
using detail::kLinearBindingOutput;
using detail::kLinearBindingParams;
using detail::kLinearBindingRowIndices;
using detail::kLinearBindingWeight;
using detail::kMaxBufferBindings;
using detail::kMaxDispatchesPerSubmission;
using detail::kMaxHandoffBatchRows;
using detail::kParamsSliceBytes;
using detail::LinearDispatchParams;
using detail::MetalDispatchProgram;
using detail::own_mtl;
using detail::OwnedMtl;
using detail::PreparedMetalProgramAsset;
using detail::RowRangeVariant;
using detail::SegmentDispatchParams;
using detail::SegmentExecutionMode;
using detail::SegmentWorkloadKind;
using detail::StepBufferSlot;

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

#ifdef METALLM_DIAGNOSTICS
std::string_view diagnostic_boundary_detail(SegmentWorkloadKind kind) noexcept {
  switch (kind) {
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      return "diagnostic segment boundary reached after layer 0 input RMSNorm";
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      return "diagnostic segment boundary reached after layer 0 QKV projection";
    case SegmentWorkloadKind::kQwen3TiedVocabulary:
      return "diagnostic segment boundary reached after tied vocabulary "
             "projection; sampling is not implemented";
    default:
      return "diagnostic segment boundary reached";
  }
}
#endif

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

template <bool kRecordBenchmarkGpuTime>
class MetalBatchExecutorImpl final : public inference::BatchExecutor {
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
    };
    Kind kind = Kind::kNone;
    std::uint32_t index = 0;
    std::uint32_t arena_id = 0;
    std::uint64_t offset = 0;
    std::uint64_t size_bytes = 0;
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
#ifdef METALLM_DIAGNOSTICS
    const std::byte* residual_cpu_ptr = nullptr;
    std::uint64_t residual_capacity_bytes = 0;
    const std::byte* norm_out_cpu_ptr = nullptr;
    std::uint64_t norm_out_capacity_bytes = 0;
    const std::byte* primary_cpu_ptr = nullptr;
    std::uint64_t primary_capacity_bytes = 0;
    const std::byte* secondary_cpu_ptr = nullptr;
    std::uint64_t secondary_capacity_bytes = 0;
#endif
    bool in_use = false;
  };

  struct StagingSlot {
    std::uint32_t params_buffer_id = 0;
    std::uint32_t token_ids_buffer_id = 0;
    std::uint32_t gathered_input_buffer_id = 0;
    MTL::Buffer* gathered_input_buffer = nullptr;
    std::uint64_t gathered_input_offset = 0;
    MTL::GPUAddress params_gpu_address = 0;
    MTL::GPUAddress token_ids_gpu_address = 0;
    MTL::GPUAddress gathered_input_gpu_address = 0;
    // Non-owning views into preallocated shared `PreparedModel` scratch arenas
    // (lifetime pinned by `prepared_model_` and kept resident by
    // `residency_set_`).
    void* params_cpu_ptr = nullptr;
    void* token_ids_cpu_ptr = nullptr;
    bool in_use = false;
  };

  struct CommandSlot {
    OwnedMtl<MTL4::CommandAllocator> allocator;
    OwnedMtl<MTL4::CommandBuffer> command_buffer;
    OwnedMtl<MTL4::ArgumentTable> arg_table;
    OwnedMtl<MTL4::CommitOptions> commit_options;
    MTL4::CommitFeedbackHandler feedback_block = nullptr;
    std::uint32_t bound_output_slot = UINT32_MAX;
    std::uint32_t bound_staging_slot = UINT32_MAX;

    bool in_use = false;
    std::uint32_t active_output_slot = 0;
    std::uint32_t active_staging_slot = 0;
    std::uint64_t submission_id = 0;
    std::uint32_t token_count = 0;
    bool has_projected_turns = false;
    std::vector<std::uint64_t> projected_turn_ids;
    inference::BatchCompletion completion;

    CommandSlot() = default;
    CommandSlot(CommandSlot&& other) noexcept
        : allocator(std::move(other.allocator)),
          command_buffer(std::move(other.command_buffer)),
          arg_table(std::move(other.arg_table)),
          commit_options(std::move(other.commit_options)),
          feedback_block(std::exchange(other.feedback_block, nullptr)),
          bound_output_slot(other.bound_output_slot),
          bound_staging_slot(other.bound_staging_slot),
          in_use(other.in_use),
          active_output_slot(other.active_output_slot),
          active_staging_slot(other.active_staging_slot),
          submission_id(other.submission_id),
          token_count(other.token_count),
          has_projected_turns(other.has_projected_turns),
          projected_turn_ids(std::move(other.projected_turn_ids)),
          completion(std::move(other.completion)) {}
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
    bool has_embed_norm = false;
    bool has_primary_out = false;
    bool has_secondary_out = false;
    bool has_gathered_input = false;
    bool cache_single_table = false;
  };

  MetalBatchExecutorImpl(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      std::shared_ptr<const PreparedMetalProgramAsset> asset,
      OwnedMtl<MTL::Device> device, OwnedMtl<MTL4::CommandQueue> queue,
      OwnedMtl<MTL::ResidencySet> residency_set, std::uint32_t max_in_flight,
      StaticBindings bindings, std::vector<BufferLookupEntry> buffer_lookup,
      std::vector<HandoffInputSlot> handoff_slots,
      std::vector<OutputSlot> output_slots,
      std::vector<StagingSlot> staging_slots, std::vector<CommandSlot> slots,
      std::atomic<double>* last_gpu_us
#ifdef METALLM_DIAGNOSTICS
      ,
      bool diagnostic_boundary_stop, SegmentCaptureSink capture_sink
#endif
      ) noexcept
      : prepared_model_(std::move(prepared_model)),
        asset_(std::move(asset)),
        device_(std::move(device)),
        queue_(std::move(queue)),
        residency_set_(std::move(residency_set)),
        max_in_flight_(max_in_flight),
        bindings_(std::move(bindings)),
        buffer_lookup_(std::move(buffer_lookup)),
        handoff_slots_(std::move(handoff_slots)),
        output_slots_(std::move(output_slots)),
        staging_slots_(std::move(staging_slots)),
        slots_(std::move(slots)),
        last_gpu_us_(last_gpu_us)
#ifdef METALLM_DIAGNOSTICS
        ,
        diagnostic_boundary_stop_(diagnostic_boundary_stop),
        capture_sink_(capture_sink)
#endif
  {
  }

  ~MetalBatchExecutorImpl() override {
    {
      std::unique_lock lock(slot_mutex_);
      shutting_down_ = true;
      drain_cv_.wait(lock, [this]() noexcept {
        return in_flight_count_ == 0 && active_callbacks_ == 0;
      });
    }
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
    prepared_model_.reset();
  }

  // Allocates one persistent heap-copied feedback block per slot ONCE after
  // the executor object has its stable heap address. Re-attaching an already
  // heap-copied block to `commit_options` on commit performs an atomic retain
  // only (zero heap allocation in metallm).
  void wire_slot_feedback_handlers() {
    MetalBatchExecutorImpl* self = this;
    for (std::uint32_t idx = 0; idx < slots_.size(); ++idx) {
      const std::uint32_t slot_idx = idx;
      slots_[idx].feedback_block =
          Block_copy(^(MTL4::CommitFeedback* feedback) {
            self->on_slot_feedback(slot_idx, feedback);
          });
    }
  }

  inference::BatchCapabilities capabilities() const override {
    return inference::BatchCapabilities{
        .max_in_flight_submissions = max_in_flight_,
        .supports_mixed_prefill_decode_batch = false,
        .supports_retained_logits = false,
        .supports_block_table_state = false,
        .variant_compatibility_key = 0,
    };
  }

  Result<void> submit_batch(
      const inference::BatchSubmission& submission,
      inference::BatchCompletion&& completion) const override {
    METALLM_DIAG_PHASE(kPrefill);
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

    // Resolve each dense-linear step's prepared row-range variant BEFORE
    // mutating any slot state (skipped when all projection rows reuse retained
    // logits and `active_rows == 0`).
    std::array<const RowRangeVariant*, kMaxDispatchesPerSubmission>
        selected_ranges{};
    if (active_rows > 0) {
      for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
        const DispatchStepSpec& step = program.dispatches[i];
        if (step.kind == DispatchStepKind::kDenseLinear) {
          const RowRangeVariant* rr = find_row_range(step, active_rows);
          if (rr == nullptr) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "no prepared linear kernel covers active batch row count");
          }
          selected_ranges[i] = rr;
        }
      }
    }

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

    for (const inference::BatchScratchLease& lease :
         submission.scratch_leases) {
      if (lease.target != runtime::ExecutionTarget::kMetal ||
          lease.buffer_id >= buffer_lookup_.size()) {
        continue;
      }
      const BufferLookupEntry& entry = buffer_lookup_[lease.buffer_id];
      if (entry.kind == BufferLookupEntry::Kind::kNone) {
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
      {
        const std::scoped_lock lock(slot_mutex_);
        if (shutting_down_) {
          return internal::fail_static(kStage, ErrorCode::kCancelled,
                                       "MetalBatchExecutor is shutting down",
                                       Retryability::kTransient);
        }
        if (output_slots_[chosen_out].in_use ||
            staging_slots_[chosen_staging].in_use) {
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
#ifdef METALLM_DIAGNOSTICS
        if (diagnostic_boundary_stop_) {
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
#else
        inference::BatchCompletionStatus ok_status;
        ok_status.ok = true;
        completion.complete(ok_status);
#endif
      }
      return {};
    }

    std::uint32_t chosen_slot = 0;
    {
      const std::scoped_lock lock(slot_mutex_);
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
      if (output_slots_[chosen_out].in_use ||
          staging_slots_[chosen_staging].in_use) {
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
      output_slots_[chosen_out].in_use = true;
      staging_slots_[chosen_staging].in_use = true;
      slots_[chosen_slot].in_use = true;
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
            const RowRangeVariant& rr = *selected_ranges[i];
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
      out.push_back(
          s.allocator ? static_cast<std::uint64_t>(s.allocator->allocatedSize())
                      : 0ULL);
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
  void on_slot_feedback(std::uint32_t slot_idx,
                        MTL4::CommitFeedback* feedback) noexcept {
    METALLM_DIAG_PHASE(kCommitOrRollback);
    std::uint64_t submission_id = 0;
    std::uint32_t token_count = 0;
    std::uint32_t output_slot_idx = 0;
    std::uint32_t staging_slot_idx = 0;
    bool has_projected_turns = false;
    inference::BatchCompletion completion;
    {
      const std::scoped_lock lock(slot_mutex_);
      ++active_callbacks_;
      CommandSlot& slot = slots_[slot_idx];
      submission_id = slot.submission_id;
      token_count = slot.token_count;
      output_slot_idx = slot.active_output_slot;
      staging_slot_idx = slot.active_staging_slot;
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
      const OutputSlot& out_slot = output_slots_[output_slot_idx];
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
    {
      const std::scoped_lock lock(slot_mutex_);
      CommandSlot& slot = slots_[slot_idx];
      slot.submission_id = 0;
      slot.token_count = 0;
      slot.has_projected_turns = false;
      if (!release_slot_after_complete) {
        slot.in_use = false;
      }
      output_slots_[output_slot_idx].in_use = false;
      staging_slots_[staging_slot_idx].in_use = false;
      if (in_flight_count_ > 0) {
        --in_flight_count_;
      }
    }

    if (completion) {
      if (gpu_ok) {
#ifdef METALLM_DIAGNOSTICS
        if (diagnostic_boundary_stop_) {
          completion.complete(inference::BatchCompletionStatus{
              .ok = false,
              .error_code = ErrorCode::kUnsupported,
              .retryability = Retryability::kPermanent,
              .detail = diagnostic_boundary_detail(asset_->program().workload),
              .fallback_eligible = false,
          });
        } else {
          inference::BatchCompletionStatus ok_status;
          ok_status.ok = true;
          completion.complete(ok_status);
        }
#else
        inference::BatchCompletionStatus ok_status;
        ok_status.ok = true;
        completion.complete(ok_status);
#endif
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
    // `this` is touched after `lock` unlocks.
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
  OwnedMtl<MTL::Device> device_;
  OwnedMtl<MTL4::CommandQueue> queue_;
  OwnedMtl<MTL::ResidencySet> residency_set_;
  std::uint32_t max_in_flight_ = 1;
  StaticBindings bindings_;
  std::vector<BufferLookupEntry> buffer_lookup_;
  std::vector<HandoffInputSlot> handoff_slots_;

  mutable std::mutex slot_mutex_;
  mutable std::condition_variable drain_cv_;
  mutable std::vector<OutputSlot> output_slots_;
  mutable std::vector<StagingSlot> staging_slots_;
  mutable std::vector<CommandSlot> slots_;
  mutable std::uint32_t next_slot_ = 0;
  mutable std::uint32_t in_flight_count_ = 0;
  mutable std::uint32_t active_callbacks_ = 0;
  bool shutting_down_ = false;
  std::atomic<double>* last_gpu_us_ = nullptr;

#ifdef METALLM_DIAGNOSTICS
  bool diagnostic_boundary_stop_ = false;
  SegmentCaptureSink capture_sink_{};
  mutable std::array<detail::BoundLeaseTraceEntry, 32> bound_lease_trace_{};
  mutable std::size_t bound_lease_trace_count_ = 0;
#endif
};

struct ExecutorCreateParams {
  std::uint32_t max_in_flight = 0;
  std::uint32_t slot_count = 0;
  std::span<const std::byte> external_input_bf16;
  std::atomic<double>* last_gpu_us = nullptr;
#ifdef METALLM_DIAGNOSTICS
  SegmentCaptureSink capture_sink{};
#endif
};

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

  const std::uint32_t planned_pairs = program.max_in_flight_submissions;
  const auto planned_slots =
      static_cast<std::uint32_t>(program.params_buffer_ids.size());

  if (program.dispatches.empty() ||
      program.dispatches.size() > kMaxDispatchesPerSubmission ||
      program.max_batch_tokens == 0 || planned_pairs == 0 ||
      planned_slots == 0 ||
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

  std::size_t max_encoded_dispatches = program.dispatches.size();
  for (const DispatchStepSpec& step : program.dispatches) {
    if (step.kind == DispatchStepKind::kDenseLinear) {
      if (step.row_ranges.empty()) {
        return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                              "dense linear step has no prepared row ranges");
      }
      for (const RowRangeVariant& rr : step.row_ranges) {
        if (asset->pipeline(rr.pipeline_id) == nullptr) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kIntegrity,
              "bound Metal 4 linear row range references missing pipeline");
        }
      }
      if (step.gather_pipeline_id != UINT32_MAX) {
        if (asset->pipeline(step.gather_pipeline_id) == nullptr ||
            !has_gathered) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kIntegrity,
              "bound Metal 4 gather pipeline or scratch buffer is missing");
        }
        ++max_encoded_dispatches;
      }
    } else if (asset->pipeline(step.pipeline_id) == nullptr) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 dispatch references missing pipeline state");
    }
  }
  if (max_encoded_dispatches > kMaxDispatchesPerSubmission) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kLimitExceeded,
        "prepared Metal 4 dispatch count exceeds parameter staging capacity");
  }

  typename Impl::StaticBindings bindings;
  bindings.has_embed_norm = has_embed_norm;
  bindings.has_primary_out = has_primary;
  bindings.has_secondary_out = has_secondary;
  bindings.has_gathered_input = has_gathered;
  bindings.step_weight_gpu.assign(program.dispatches.size(), 0ULL);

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

  std::uint32_t max_buffer_id = program.external_input_buffer_id;
  for (std::uint32_t id : program.residual_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.norm_out_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.primary_out_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.secondary_out_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.params_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.token_ids_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.gathered_input_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  for (std::uint32_t id : program.handoff_input_buffer_ids) {
    max_buffer_id = std::max(max_buffer_id, id);
  }
  if (max_buffer_id > 4096U) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "Metal dispatch program buffer ID exceeds bounds");
  }

  std::vector<typename Impl::BufferLookupEntry> buffer_lookup(
      static_cast<std::size_t>(max_buffer_id) + 1U);
  std::vector<ResolvedBufferSlice> all_slices;
  all_slices.reserve(static_cast<std::size_t>(planned_pairs) * 4U +
                     static_cast<std::size_t>(planned_slots) * 3U + 1U);

  auto check_and_record_slice = [&](const ResolvedBufferSlice& slice,
                                    const char* err_msg) -> Result<void> {
    for (const ResolvedBufferSlice& prior : all_slices) {
      if (slices_overlap(prior, slice)) {
        return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                              err_msg);
      }
    }
    all_slices.push_back(slice);
    return {};
  };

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
      std::memcpy(ext_slice->cpu_ptr, external_input_bf16.data(),
                  external_input_bf16.size());
      if (external_input_bf16.size() < ext_slice->size_bytes) {
        std::memset(static_cast<std::byte*>(ext_slice->cpu_ptr) +
                        external_input_bf16.size(),
                    0, ext_slice->size_bytes - external_input_bf16.size());
      }
    } else {
      std::memset(ext_slice->cpu_ptr, 0, ext_slice->size_bytes);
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
  output_slots.reserve(planned_pairs);
  for (std::uint32_t p = 0; p < planned_pairs; ++p) {
    typename Impl::OutputSlot out;
    if (has_embed_norm) {
      auto res_slice =
          resolve_scratch_slice(state, program.residual_buffer_ids[p],
                                need_cpu_visible_outputs, "residual_hidden");
      if (!res_slice) {
        return std::unexpected(res_slice.error());
      }
      auto norm_slice =
          resolve_scratch_slice(state, program.norm_out_buffer_ids[p],
                                need_cpu_visible_outputs, "layer0_input_norm");
      if (!norm_slice) {
        return std::unexpected(norm_slice.error());
      }
      if (auto ok = check_and_record_slice(
              *res_slice, "planned Metal residual output overlaps physically");
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_and_record_slice(
              *norm_slice, "planned Metal norm output overlaps physically");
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
      out.residual_cpu_ptr = static_cast<const std::byte*>(res_slice->cpu_ptr);
      out.residual_capacity_bytes = res_slice->size_bytes;
      out.norm_out_cpu_ptr = static_cast<const std::byte*>(norm_slice->cpu_ptr);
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
              *pri_slice, "planned Metal primary output overlaps physically");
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
              *sec_slice, "planned Metal secondary output overlaps physically");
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
      out.secondary_cpu_ptr = static_cast<const std::byte*>(sec_slice->cpu_ptr);
      out.secondary_capacity_bytes = sec_slice->size_bytes;
#endif
    }
    output_slots.push_back(out);
  }

  std::vector<typename Impl::StagingSlot> staging_slots;
  staging_slots.reserve(planned_slots);
  for (std::uint32_t s = 0; s < planned_slots; ++s) {
    auto p_slice = resolve_scratch_slice(state, program.params_buffer_ids[s],
                                         true, "dispatch_params");
    if (!p_slice) {
      return std::unexpected(p_slice.error());
    }
    auto t_slice = resolve_scratch_slice(state, program.token_ids_buffer_ids[s],
                                         true, "token_ids");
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
      auto g_slice = resolve_scratch_slice(
          state, program.gathered_input_buffer_ids[s], false, "gathered_input");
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
    staging_slots.push_back(stg);
  }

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
          .dispatch_count = program.dispatches.size(),
          .handoff_copy_rows = handoff_copy_rows});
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

    const std::uint32_t init_out = i % planned_pairs;
    const std::uint32_t init_stg = i % planned_slots;
    const auto& os = output_slots[init_out];
    const auto& ss = staging_slots[init_stg];

    auto resolve_init_addr = [&](StepBufferSlot s) noexcept -> MTL::GPUAddress {
      switch (s) {
        case StepBufferSlot::kResidualOut:
          return os.residual_gpu_address;
        case StepBufferSlot::kNormOut:
          return os.norm_out_gpu_address;
        case StepBufferSlot::kPrimaryOut:
          return os.primary_gpu_address;
        case StepBufferSlot::kSecondaryOut:
          return os.secondary_gpu_address;
        case StepBufferSlot::kExternalInput:
          return bindings.external_input_gpu;
        case StepBufferSlot::kGatheredInput:
          return ss.gathered_input_gpu_address;
        case StepBufferSlot::kNone:
          return 0;
      }
      return 0;
    };

    // Establish full command-allocator internal encoding heap capacity before
    // accepting requests by encoding one uncommitted command buffer matching
    // the program's largest dispatch structure at `max_batch_tokens`, then
    // resetting the allocator (zero GPU commit).
    slot.allocator->reset();
    slot.command_buffer->beginCommandBuffer(slot.allocator.get());
    MTL4::ComputeCommandEncoder* prime_enc =
        slot.command_buffer->computeCommandEncoder();
    prime_enc->setArgumentTable(slot.arg_table.get());

    for (std::size_t d = 0; d < program.dispatches.size(); ++d) {
      const DispatchStepSpec& step = program.dispatches[d];
      if (step.barrier_before) {
        prime_enc->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
      }
      switch (step.kind) {
        case DispatchStepKind::kEmbeddingGather:
        case DispatchStepKind::kRmsNorm:
        case DispatchStepKind::kFusedEmbeddingRmsNorm:
          slot.arg_table->setAddress(ss.params_gpu_address, kBindingParams);
          slot.arg_table->setAddress(ss.token_ids_gpu_address,
                                     kBindingTokenIds);
          slot.arg_table->setAddress(bindings.embed_weight_gpu,
                                     kBindingEmbedWeight);
          slot.arg_table->setAddress(bindings.norm_weight_gpu,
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
      }
    }
    prime_enc->endEncoding();
    slot.command_buffer->endCommandBuffer();
    slot.allocator->reset();

    if (bindings.cache_single_table) {
      slot.bound_output_slot = init_out;
      slot.bound_staging_slot = init_stg;
    }

    if (program.use_handoff_leases) {
      slot.projected_turn_ids.assign(program.max_batch_tokens, 0ULL);
    }

    total_primed_command_heap +=
        static_cast<std::uint64_t>(slot.allocator->allocatedSize());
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

#ifdef METALLM_DIAGNOSTICS
  const bool diag_boundary_stop =
      (program.segment_mode == SegmentExecutionMode::kDiagnosticSegment);
#endif

  auto executor = std::make_shared<Impl>(
      std::move(prepared_model), std::move(asset), std::move(mtl_device),
      std::move(queue), std::move(residency), effective_max_in_flight,
      std::move(bindings), std::move(buffer_lookup), std::move(handoff_slots),
      std::move(output_slots), std::move(staging_slots), std::move(slots),
      last_gpu_us
#ifdef METALLM_DIAGNOSTICS
      ,
      diag_boundary_stop, capture_sink
#endif
  );
  executor->wire_slot_feedback_handlers();
  return executor;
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

Result<std::shared_ptr<const inference::BatchExecutor>>
create_metal_batch_executor(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalExecutorOptions options) {
  ExecutorCreateParams params;
  params.max_in_flight = options.max_in_flight_submissions;
  params.slot_count = options.slot_count;
#ifdef METALLM_DIAGNOSTICS
  params.external_input_bf16 = options.external_input_bf16;
  params.capture_sink = options.capture_sink;
#endif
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
