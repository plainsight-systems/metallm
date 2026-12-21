#include <Block.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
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
#include "metallm/metal/runtime.hpp"
#include "runtime/preparation/prepared_internal.hpp"

extern "C" {
void* objc_autoreleasePoolPush();
void objc_autoreleasePoolPop(void* pool);
}

namespace metallm::metal {

namespace {

using detail::kBindingEmbedWeight;
using detail::kBindingNormOut;
using detail::kBindingNormWeight;
using detail::kBindingParams;
using detail::kBindingResidualOut;
using detail::kBindingTokenIds;
using detail::kMaxBufferBindings;
using detail::MetalDispatchProgram;
using detail::own_mtl;
using detail::OwnedMtl;
using detail::PreparedMetalProgramAsset;
using detail::SegmentDispatchParams;
using detail::SegmentExecutionMode;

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

class MetalBatchExecutorImpl final : public inference::BatchExecutor {
 public:
  struct BufferLookupEntry {
    enum class Kind : std::uint8_t {
      kNone = 0,
      kResidual = 1,
      kNormOut = 2,
      kParams = 3,
      kTokenIds = 4,
    };
    Kind kind = Kind::kNone;
    std::uint32_t index = 0;
    std::uint32_t arena_id = 0;
    std::uint64_t offset = 0;
    std::uint64_t size_bytes = 0;
  };

  struct OutputPair {
    std::uint32_t residual_buffer_id = 0;
    std::uint32_t norm_out_buffer_id = 0;
    MTL::GPUAddress residual_gpu_address = 0;
    MTL::GPUAddress norm_out_gpu_address = 0;
#ifdef METALLM_DIAGNOSTICS
    const std::byte* residual_cpu_ptr = nullptr;
    std::uint64_t residual_capacity_bytes = 0;
    const std::byte* norm_out_cpu_ptr = nullptr;
    std::uint64_t norm_out_capacity_bytes = 0;
#endif
    bool in_use = false;
  };

  struct StagingPair {
    std::uint32_t params_buffer_id = 0;
    std::uint32_t token_ids_buffer_id = 0;
    MTL::GPUAddress params_gpu_address = 0;
    MTL::GPUAddress token_ids_gpu_address = 0;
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
    std::uint32_t bound_output_pair = UINT32_MAX;
    std::uint32_t bound_staging_pair = UINT32_MAX;

    bool in_use = false;
    std::uint32_t active_output_pair = 0;
    std::uint32_t active_staging_pair = 0;
    std::uint64_t submission_id = 0;
    std::uint32_t token_count = 0;
    inference::BatchCompletion completion;

    CommandSlot() = default;
    CommandSlot(CommandSlot&& other) noexcept
        : allocator(std::move(other.allocator)),
          command_buffer(std::move(other.command_buffer)),
          arg_table(std::move(other.arg_table)),
          commit_options(std::move(other.commit_options)),
          feedback_block(std::exchange(other.feedback_block, nullptr)),
          bound_output_pair(other.bound_output_pair),
          bound_staging_pair(other.bound_staging_pair),
          in_use(other.in_use),
          active_output_pair(other.active_output_pair),
          active_staging_pair(other.active_staging_pair),
          submission_id(other.submission_id),
          token_count(other.token_count),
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

  MetalBatchExecutorImpl(
      std::shared_ptr<const runtime::PreparedModel> prepared_model,
      std::shared_ptr<const PreparedMetalProgramAsset> asset,
      OwnedMtl<MTL::Device> device, OwnedMtl<MTL4::CommandQueue> queue,
      OwnedMtl<MTL::ResidencySet> residency_set, std::uint32_t max_in_flight,
      std::vector<BufferLookupEntry> buffer_lookup,
      std::vector<OutputPair> output_pairs,
      std::vector<StagingPair> staging_pairs, std::vector<CommandSlot> slots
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
        buffer_lookup_(std::move(buffer_lookup)),
        output_pairs_(std::move(output_pairs)),
        staging_pairs_(std::move(staging_pairs)),
        slots_(std::move(slots))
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
    if (submission.rows.empty() || submission.total_valid_tokens == 0) {
      return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                   "BatchSubmission contains no valid tokens");
    }

    const MetalDispatchProgram& program = asset_->program();
    if (submission.total_valid_tokens > program.max_batch_tokens) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "BatchSubmission token count exceeds prepared max_batch_tokens");
    }

    std::uint32_t counted_tokens = 0;
    for (const inference::BatchRow& row : submission.rows) {
      if (row.phase == inference::BatchRowPhase::kProjectAndSample) {
        return internal::fail_static(
            kStage, ErrorCode::kUnsupported,
            "Metal 4 segment does not cover output projection");
      }
      if (row.input_tokens.size() != row.valid_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kInvalidArgument,
            "BatchRow input_tokens length does not match valid_tokens");
      }
      if (row.valid_tokens > program.max_batch_tokens - counted_tokens) {
        return internal::fail_static(
            kStage, ErrorCode::kLimitExceeded,
            "sum of BatchRow valid_tokens exceeds prepared max_batch_tokens");
      }
      for (const std::uint32_t token_id : row.input_tokens) {
        if (token_id >= program.vocab_size) {
          return internal::fail_static(
              kStage, ErrorCode::kInvalidArgument,
              "input token ID exceeds model vocabulary size");
        }
      }
      counted_tokens += row.valid_tokens;
    }
    if (counted_tokens != submission.total_valid_tokens) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission total_valid_tokens does not match row token sum");
    }

    // Authoritatively resolve writable output and staging pairs from the
    // scheduler's `submission.scratch_leases` in O(|leases|) with zero heap
    // allocations. Never write outside leased ranges.
    constexpr std::uint32_t kUnset = UINT32_MAX;
    std::uint32_t leased_res_pair = kUnset;
    std::uint32_t leased_norm_pair = kUnset;
    std::uint32_t leased_params_slot = kUnset;
    std::uint32_t leased_tokens_slot = kUnset;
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
          if (leased_res_pair != kUnset && leased_res_pair != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal residual leases");
          }
          leased_res_pair = entry.index;
          break;
        case BufferLookupEntry::Kind::kNormOut:
          if (leased_norm_pair != kUnset && leased_norm_pair != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal norm leases");
          }
          leased_norm_pair = entry.index;
          break;
        case BufferLookupEntry::Kind::kParams:
          if (leased_params_slot != kUnset &&
              leased_params_slot != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal parameter leases");
          }
          leased_params_slot = entry.index;
          break;
        case BufferLookupEntry::Kind::kTokenIds:
          if (leased_tokens_slot != kUnset &&
              leased_tokens_slot != entry.index) {
            return internal::fail_static(
                kStage, ErrorCode::kInvalidArgument,
                "BatchSubmission contains conflicting Metal token-ID leases");
          }
          leased_tokens_slot = entry.index;
          break;
        case BufferLookupEntry::Kind::kNone:
          break;
      }
    }
    if (leased_res_pair == kUnset || leased_norm_pair == kUnset ||
        leased_res_pair != leased_norm_pair ||
        leased_res_pair >= output_pairs_.size() ||
        leased_params_slot == kUnset || leased_tokens_slot == kUnset ||
        leased_params_slot != leased_tokens_slot ||
        leased_params_slot >= staging_pairs_.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kInvalidArgument,
          "BatchSubmission missing required Metal output or staging leases");
    }

    const std::uint32_t chosen_pair = leased_res_pair;
    const std::uint32_t chosen_staging = leased_params_slot;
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
      if (output_pairs_[chosen_pair].in_use ||
          staging_pairs_[chosen_staging].in_use) {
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
      output_pairs_[chosen_pair].in_use = true;
      staging_pairs_[chosen_staging].in_use = true;
      slots_[chosen_slot].in_use = true;
      slots_[chosen_slot].active_output_pair = chosen_pair;
      slots_[chosen_slot].active_staging_pair = chosen_staging;
      slots_[chosen_slot].submission_id = submission.submission_id;
      slots_[chosen_slot].token_count = counted_tokens;
      slots_[chosen_slot].completion = std::move(completion);
      ++in_flight_count_;
#ifdef METALLM_DIAGNOSTICS
      const std::size_t trace_idx =
          bound_lease_trace_count_ % bound_lease_trace_.size();
      bound_lease_trace_[trace_idx] = detail::BoundLeaseTraceEntry{
          .submission_id = submission.submission_id,
          .command_slot = chosen_slot,
          .output_pair = chosen_pair,
          .staging_pair = chosen_staging,
          .residual_buffer_id = output_pairs_[chosen_pair].residual_buffer_id,
          .norm_out_buffer_id = output_pairs_[chosen_pair].norm_out_buffer_id,
          .params_buffer_id = staging_pairs_[chosen_staging].params_buffer_id,
          .token_ids_buffer_id =
              staging_pairs_[chosen_staging].token_ids_buffer_id,
      };
      ++bound_lease_trace_count_;
#endif
    }

    CommandSlot& slot = slots_[chosen_slot];
    const OutputPair& out_pair = output_pairs_[chosen_pair];
    const StagingPair& stg_pair = staging_pairs_[chosen_staging];

    // Copy token IDs and dispatch parameters strictly into the LEASED shared
    // Metal staging slices (zero heap allocation, zero new device backing).
    auto* token_dst = static_cast<std::uint32_t*>(stg_pair.token_ids_cpu_ptr);
    std::uint32_t dst_offset = 0;
    for (const inference::BatchRow& row : submission.rows) {
      if (!row.input_tokens.empty()) {
        std::memcpy(token_dst + dst_offset, row.input_tokens.data(),
                    row.input_tokens.size() * sizeof(std::uint32_t));
        dst_offset += row.valid_tokens;
      }
    }

    const SegmentDispatchParams params{
        .token_count = counted_tokens,
        .epsilon = program.epsilon,
        .hidden_stride = program.hidden_size,
        .reserved = 0,
    };
    std::memcpy(stg_pair.params_cpu_ptr, &params, sizeof(params));

    // Encode one reusable Metal 4 command buffer in a scoped autorelease pool
    // so autoreleased encoder wrappers are drained immediately before return.
    // Attribute Metal/IOGPU framework-internal allocations separately in
    // diagnostic builds (`METALLM_DIAG_OWNER` compiles out completely in
    // Release and benchmark builds).
    {
      METALLM_DIAG_OWNER(kFramework);
      const ScopedAutoreleasePool pool;
      if (slot.bound_staging_pair != chosen_staging) {
        slot.arg_table->setAddress(stg_pair.params_gpu_address, kBindingParams);
        slot.arg_table->setAddress(stg_pair.token_ids_gpu_address,
                                   kBindingTokenIds);
        slot.bound_staging_pair = chosen_staging;
      }
      if (slot.bound_output_pair != chosen_pair) {
        slot.arg_table->setAddress(out_pair.residual_gpu_address,
                                   kBindingResidualOut);
        slot.arg_table->setAddress(out_pair.norm_out_gpu_address,
                                   kBindingNormOut);
        slot.bound_output_pair = chosen_pair;
      }

      slot.allocator->reset();
      slot.command_buffer->beginCommandBuffer(slot.allocator.get());
      MTL4::ComputeCommandEncoder* encoder =
          slot.command_buffer->computeCommandEncoder();
      encoder->setArgumentTable(slot.arg_table.get());

      for (const detail::DispatchStepSpec& step : program.dispatches) {
        if (step.barrier_before) {
          encoder->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
        }
        encoder->setComputePipelineState(asset_->pipeline(step.pipeline_id));
        encoder->dispatchThreadgroups(
            MTL::Size::Make(counted_tokens, 1, 1),
            MTL::Size::Make(step.threads_per_group, 1, 1));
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
    std::uint32_t output_pair_idx = 0;
    std::uint32_t staging_pair_idx = 0;
    inference::BatchCompletion completion;
    {
      const std::scoped_lock lock(slot_mutex_);
      ++active_callbacks_;
      CommandSlot& slot = slots_[slot_idx];
      submission_id = slot.submission_id;
      token_count = slot.token_count;
      output_pair_idx = slot.active_output_pair;
      staging_pair_idx = slot.active_staging_pair;
      completion = std::move(slot.completion);
    }

    bool gpu_ok = false;
    {
      METALLM_DIAG_OWNER(kFramework);
      gpu_ok = (feedback != nullptr && feedback->error() == nullptr);
    }

#ifdef METALLM_DIAGNOSTICS
    // Capture reads ONLY this submission's dedicated, physically disjoint
    // leased output pair while `output_pairs_[output_pair_idx].in_use` stays
    // true.
    if (gpu_ok && capture_sink_.on_capture != nullptr) {
      const MetalDispatchProgram& program = asset_->program();
      const OutputPair& out_pair = output_pairs_[output_pair_idx];
      const std::size_t byte_len =
          static_cast<std::size_t>(token_count) *
          static_cast<std::size_t>(program.hidden_size) * 2U;
      if (out_pair.residual_cpu_ptr != nullptr &&
          out_pair.norm_out_cpu_ptr != nullptr &&
          byte_len <= out_pair.residual_capacity_bytes &&
          byte_len <= out_pair.norm_out_capacity_bytes) {
        const SegmentCaptureView view{
            .submission_id = submission_id,
            .token_count = token_count,
            .hidden_size = program.hidden_size,
            .resolved_mode = program.resolved_mode,
            .residual_bf16 = {out_pair.residual_cpu_ptr, byte_len},
            .normalized_bf16 = {out_pair.norm_out_cpu_ptr, byte_len},
        };
        capture_sink_.on_capture(capture_sink_.ctx, view);
      }
    }
#else
    (void)submission_id;
    (void)token_count;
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
      if (!release_slot_after_complete) {
        slot.in_use = false;
      }
      output_pairs_[output_pair_idx].in_use = false;
      staging_pairs_[staging_pair_idx].in_use = false;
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
              .detail =
                  "diagnostic segment boundary reached after layer 0 input "
                  "RMSNorm",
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
  std::vector<BufferLookupEntry> buffer_lookup_;

  mutable std::mutex slot_mutex_;
  mutable std::condition_variable drain_cv_;
  mutable std::vector<OutputPair> output_pairs_;
  mutable std::vector<StagingPair> staging_pairs_;
  mutable std::vector<CommandSlot> slots_;
  mutable std::uint32_t next_slot_ = 0;
  mutable std::uint32_t in_flight_count_ = 0;
  mutable std::uint32_t active_callbacks_ = 0;
  bool shutting_down_ = false;

#ifdef METALLM_DIAGNOSTICS
  bool diagnostic_boundary_stop_ = false;
  SegmentCaptureSink capture_sink_{};
  mutable std::array<detail::BoundLeaseTraceEntry, 32> bound_lease_trace_{};
  mutable std::size_t bound_lease_trace_count_ = 0;
#endif
};

}  // namespace

Result<std::shared_ptr<const inference::BatchExecutor>>
create_metal_batch_executor(
    std::shared_ptr<const runtime::PreparedModel> prepared_model,
    MetalExecutorOptions options) {
  if (!prepared_model) {
    return internal::fail(Stage::kPreparation, ErrorCode::kInvalidArgument,
                          "create_metal_batch_executor requires PreparedModel");
  }

  // Validate live Metal 4 device support before allocating execution objects.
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

  // Locate the bound Metal 4 program asset retained by PreparedModel.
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
  if (program.dispatches.empty() || program.max_batch_tokens == 0 ||
      program.residual_buffer_ids.empty() ||
      program.residual_buffer_ids.size() !=
          program.norm_out_buffer_ids.size() ||
      program.params_buffer_ids.empty() ||
      program.params_buffer_ids.size() != program.token_ids_buffer_ids.size()) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "bound Metal 4 dispatch program is incomplete");
  }

  const auto planned_pairs =
      static_cast<std::uint32_t>(program.residual_buffer_ids.size());
  const auto planned_slots =
      static_cast<std::uint32_t>(program.params_buffer_ids.size());

  const std::uint32_t effective_max_in_flight =
      options.max_in_flight_submissions == 0
          ? planned_pairs
          : options.max_in_flight_submissions;
  const std::uint32_t effective_slots =
      options.slot_count == 0 ? planned_slots : options.slot_count;

  if (effective_max_in_flight > planned_pairs) {
    return internal::fail(Stage::kPreparation, ErrorCode::kLimitExceeded,
                          "requested max_in_flight_submissions (" +
                              std::to_string(effective_max_in_flight) +
                              ") exceeds planned disjoint output pairs (" +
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

  for (const detail::DispatchStepSpec& step : program.dispatches) {
    if (asset->pipeline(step.pipeline_id) == nullptr) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "bound Metal 4 dispatch references missing pipeline state");
    }
  }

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

#ifdef METALLM_DIAGNOSTICS
  const bool need_cpu_visible_outputs =
      options.capture_sink.on_capture != nullptr;
#else
  constexpr bool need_cpu_visible_outputs = false;
#endif

  // Resolve and verify pairwise physical disjointness across all planned
  // output pairs and staging pairs so concurrent submissions can never clobber
  // one another, and build an O(1) lookup table for authoritative lease
  // validation in `submit_batch()`.
  std::uint32_t max_buffer_id = 0;
  for (std::uint32_t p = 0; p < planned_pairs; ++p) {
    max_buffer_id = std::max(max_buffer_id, program.residual_buffer_ids[p]);
    max_buffer_id = std::max(max_buffer_id, program.norm_out_buffer_ids[p]);
  }
  for (std::uint32_t s = 0; s < planned_slots; ++s) {
    max_buffer_id = std::max(max_buffer_id, program.params_buffer_ids[s]);
    max_buffer_id = std::max(max_buffer_id, program.token_ids_buffer_ids[s]);
  }
  if (max_buffer_id > 4096U) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "Metal dispatch program buffer ID exceeds bounds");
  }
  std::vector<MetalBatchExecutorImpl::BufferLookupEntry> buffer_lookup(
      static_cast<std::size_t>(max_buffer_id) + 1U);

  std::vector<ResolvedBufferSlice> all_writable_slices;
  all_writable_slices.reserve(static_cast<std::size_t>(planned_pairs) * 2U +
                              static_cast<std::size_t>(planned_slots) * 2U);
  std::vector<MetalBatchExecutorImpl::OutputPair> output_pairs;
  output_pairs.reserve(planned_pairs);
  for (std::uint32_t p = 0; p < planned_pairs; ++p) {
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
    for (const ResolvedBufferSlice& prior : all_writable_slices) {
      if (slices_overlap(prior, *res_slice) ||
          slices_overlap(prior, *norm_slice)) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "planned Metal output pairs overlap physically in scratch arena");
      }
    }
    if (slices_overlap(*res_slice, *norm_slice)) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "planned residual and normalized outputs overlap physically");
    }
    all_writable_slices.push_back(*res_slice);
    all_writable_slices.push_back(*norm_slice);

    buffer_lookup[res_slice->buffer_id] = {
        .kind = MetalBatchExecutorImpl::BufferLookupEntry::Kind::kResidual,
        .index = p,
        .arena_id = res_slice->arena_id,
        .offset = res_slice->offset,
        .size_bytes = res_slice->size_bytes,
    };
    buffer_lookup[norm_slice->buffer_id] = {
        .kind = MetalBatchExecutorImpl::BufferLookupEntry::Kind::kNormOut,
        .index = p,
        .arena_id = norm_slice->arena_id,
        .offset = norm_slice->offset,
        .size_bytes = norm_slice->size_bytes,
    };

    MetalBatchExecutorImpl::OutputPair pair;
    pair.residual_buffer_id = res_slice->buffer_id;
    pair.norm_out_buffer_id = norm_slice->buffer_id;
    pair.residual_gpu_address = res_slice->gpu_address;
    pair.norm_out_gpu_address = norm_slice->gpu_address;
#ifdef METALLM_DIAGNOSTICS
    pair.residual_cpu_ptr = static_cast<const std::byte*>(res_slice->cpu_ptr);
    pair.residual_capacity_bytes = res_slice->size_bytes;
    pair.norm_out_cpu_ptr = static_cast<const std::byte*>(norm_slice->cpu_ptr);
    pair.norm_out_capacity_bytes = norm_slice->size_bytes;
#endif
    output_pairs.push_back(pair);
  }

  // Resolve preallocated shared parameter and token-ID staging pairs directly
  // from `PreparedModel`'s budgeted scratch arenas (owned independently of
  // reusable command objects).
  std::vector<MetalBatchExecutorImpl::StagingPair> staging_pairs;
  staging_pairs.reserve(planned_slots);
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
    for (const ResolvedBufferSlice& prior : all_writable_slices) {
      if (slices_overlap(prior, *p_slice) || slices_overlap(prior, *t_slice)) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kIntegrity,
            "planned Metal staging buffers overlap physically in scratch "
            "arena");
      }
    }
    if (slices_overlap(*p_slice, *t_slice)) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "planned parameter and token-ID staging buffers overlap physically");
    }
    all_writable_slices.push_back(*p_slice);
    all_writable_slices.push_back(*t_slice);

    buffer_lookup[p_slice->buffer_id] = {
        .kind = MetalBatchExecutorImpl::BufferLookupEntry::Kind::kParams,
        .index = s,
        .arena_id = p_slice->arena_id,
        .offset = p_slice->offset,
        .size_bytes = p_slice->size_bytes,
    };
    buffer_lookup[t_slice->buffer_id] = {
        .kind = MetalBatchExecutorImpl::BufferLookupEntry::Kind::kTokenIds,
        .index = s,
        .arena_id = t_slice->arena_id,
        .offset = t_slice->offset,
        .size_bytes = t_slice->size_bytes,
    };

    MetalBatchExecutorImpl::StagingPair stg;
    stg.params_buffer_id = p_slice->buffer_id;
    stg.token_ids_buffer_id = t_slice->buffer_id;
    stg.params_gpu_address = p_slice->gpu_address;
    stg.token_ids_gpu_address = t_slice->gpu_address;
    stg.params_cpu_ptr = p_slice->cpu_ptr;
    stg.token_ids_cpu_ptr = t_slice->cpu_ptr;
    staging_pairs.push_back(stg);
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

  const std::uint64_t per_slot_budget =
      detail::planned_command_slot_metal_bytes(program.dispatches.size());
  const std::uint64_t total_slot_budget =
      static_cast<std::uint64_t>(effective_slots) * per_slot_budget;
  std::uint64_t total_primed_command_heap = 0;

  std::vector<MetalBatchExecutorImpl::CommandSlot> slots;
  slots.reserve(effective_slots);
  for (std::uint32_t i = 0; i < effective_slots; ++i) {
    MetalBatchExecutorImpl::CommandSlot slot;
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

    // Bind invariant weight addresses once; bind initial valid staging and
    // output pair addresses (updated on submission whenever the scheduler
    // leases a different pair).
    const std::uint32_t initial_pair = i % planned_pairs;
    const std::uint32_t initial_staging = i % planned_slots;
    slot.arg_table->setAddress(
        staging_pairs[initial_staging].params_gpu_address, kBindingParams);
    slot.arg_table->setAddress(
        staging_pairs[initial_staging].token_ids_gpu_address, kBindingTokenIds);
    slot.arg_table->setAddress(embed_weight->gpu_address, kBindingEmbedWeight);
    slot.arg_table->setAddress(norm_weight->gpu_address, kBindingNormWeight);
    slot.arg_table->setAddress(output_pairs[initial_pair].residual_gpu_address,
                               kBindingResidualOut);
    slot.arg_table->setAddress(output_pairs[initial_pair].norm_out_gpu_address,
                               kBindingNormOut);
    slot.bound_output_pair = initial_pair;
    slot.bound_staging_pair = initial_staging;

    // Establish full command-allocator internal encoding heap capacity before
    // accepting requests by encoding one uncommitted command buffer matching
    // the program's exact dispatch structure at `max_batch_tokens`, then
    // resetting the allocator (zero GPU commit).
    slot.allocator->reset();
    slot.command_buffer->beginCommandBuffer(slot.allocator.get());
    MTL4::ComputeCommandEncoder* prime_enc =
        slot.command_buffer->computeCommandEncoder();
    prime_enc->setArgumentTable(slot.arg_table.get());
    for (const detail::DispatchStepSpec& step : program.dispatches) {
      if (step.barrier_before) {
        prime_enc->barrierAfterEncoderStages(MTL::StageDispatch,
                                             MTL::StageDispatch,
                                             MTL4::VisibilityOptionDevice);
      }
      prime_enc->setComputePipelineState(asset->pipeline(step.pipeline_id));
      prime_enc->dispatchThreadgroups(
          MTL::Size::Make(program.max_batch_tokens, 1, 1),
          MTL::Size::Make(step.threads_per_group, 1, 1));
    }
    prime_enc->endEncoding();
    slot.command_buffer->endCommandBuffer();
    slot.allocator->reset();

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

  // Create and commit one persistent ResidencySet covering all PreparedModel
  // buffers (which include weights, state pool, outputs, and all slot param/
  // token shared arenas), then attach it to the queue.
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

  auto executor = std::make_shared<MetalBatchExecutorImpl>(
      std::move(prepared_model), std::move(asset), std::move(mtl_device),
      std::move(queue), std::move(residency), effective_max_in_flight,
      std::move(buffer_lookup), std::move(output_pairs),
      std::move(staging_pairs), std::move(slots)
#ifdef METALLM_DIAGNOSTICS
                                    ,
      diag_boundary_stop, options.capture_sink
#endif
  );
  executor->wire_slot_feedback_handlers();
  return executor;
}

#ifdef METALLM_DIAGNOSTICS
namespace detail {

std::vector<std::uint64_t> query_metal_executor_allocator_sizes(
    const inference::BatchExecutor& executor) {
  if (const auto* impl =
          dynamic_cast<const MetalBatchExecutorImpl*>(&executor)) {
    return impl->allocator_sizes();
  }
  return {};
}

std::vector<BoundLeaseTraceEntry> query_metal_executor_bound_leases(
    const inference::BatchExecutor& executor) {
  if (const auto* impl =
          dynamic_cast<const MetalBatchExecutorImpl*>(&executor)) {
    return impl->bound_leases();
  }
  return {};
}

}  // namespace detail
#endif

}  // namespace metallm::metal
