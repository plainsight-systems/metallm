#include "metallm/inference/session.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "inference/scheduler_internal.hpp"
#include "tokenizer/prompt_append.hpp"

namespace metallm::inference {

namespace {

constexpr Stage kStage = Stage::kInference;
constexpr std::size_t kDecodeScratchChunkBytes = 4096;
constexpr std::size_t kErrorDetailCap = 256;

}  // namespace

// --- TurnCancellation & TurnExecutor ---------------------------------------

struct TurnCancellation::State {
  std::atomic<bool> requested{false};
  mutable std::mutex mutex;
  Callback* head = nullptr;
  std::condition_variable callback_done_cv;
  bool invoking_callbacks = false;
  std::thread::id invoking_thread{};

  void reset() noexcept {
    requested.store(false, std::memory_order_release);
    // Slot is idle and unreferenced by workers/callers here.
    head = nullptr;
    invoking_callbacks = false;
    invoking_thread = {};
  }

  void request_stop() noexcept {
    if (requested.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    std::unique_lock lock(mutex);
    invoking_callbacks = true;
    invoking_thread = std::this_thread::get_id();
    while (head != nullptr) {
      Callback* cb = head;
      head = cb->next_;
      cb->next_ = nullptr;
      cb->registered_ = false;
      const auto fn = cb->fn_;
      void* ctx = cb->ctx_;
      lock.unlock();
      if (fn != nullptr) {
        fn(ctx);
      }
      lock.lock();
    }
    invoking_callbacks = false;
    invoking_thread = {};
    lock.unlock();
    callback_done_cv.notify_all();
  }
};

TurnCancellation::Callback::Callback(const TurnCancellation& token, Fn fn,
                                     void* ctx, DeferRegister) noexcept
    : state_(token.state_), fn_(fn), ctx_(ctx) {}

bool TurnCancellation::Callback::try_register() noexcept {
  if (state_ == nullptr || fn_ == nullptr) {
    return false;
  }
  const std::scoped_lock lock(state_->mutex);
  if (state_->requested.load(std::memory_order_acquire)) {
    state_ = nullptr;
    return false;
  }
  next_ = state_->head;
  state_->head = this;
  registered_ = true;
  return true;
}

bool TurnCancellation::Callback::try_unregister() noexcept {
  if (state_ == nullptr) {
    return true;
  }
  const std::scoped_lock lock(state_->mutex);
  if (registered_) {
    Callback** cur = &state_->head;
    while (*cur != nullptr) {
      if (*cur == this) {
        *cur = next_;
        next_ = nullptr;
        registered_ = false;
        state_ = nullptr;
        return true;
      }
      cur = &((*cur)->next_);
    }
    registered_ = false;
  }
  if (!state_->invoking_callbacks ||
      state_->invoking_thread == std::this_thread::get_id()) {
    state_ = nullptr;
    return true;
  }
  return false;
}

void TurnCancellation::Callback::wait_for_callback_done() noexcept {
  if (state_ == nullptr) {
    return;
  }
  std::unique_lock lock(state_->mutex);
  if (state_->invoking_callbacks &&
      state_->invoking_thread != std::this_thread::get_id()) {
    state_->callback_done_cv.wait(lock,
                                  [&] { return !state_->invoking_callbacks; });
  }
  state_ = nullptr;
}

TurnCancellation::Callback::Callback(const TurnCancellation& token, Fn fn,
                                     void* ctx) noexcept
    : state_(token.state_), fn_(fn), ctx_(ctx) {
  if (state_ == nullptr || fn_ == nullptr) {
    return;
  }
  if (!try_register()) {
    fn_(ctx_);
  }
}

TurnCancellation::Callback::~Callback() noexcept {
  if (state_ == nullptr) {
    return;
  }
  if (!try_unregister()) {
    wait_for_callback_done();
  }
}

bool TurnCancellation::stop_requested() const noexcept {
  return state_ != nullptr && state_->requested.load(std::memory_order_acquire);
}

namespace {

class UnavailableTurnExecutor final : public TurnExecutor {
 public:
  Result<void> run_turn(const TurnExecutionInput& /*input*/,
                        TurnExecutionSink& /*sink*/,
                        const TurnCancellation& /*cancel*/) const override {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "no production execution implementation is available; Metal inference "
        "kernels do not exist yet");
  }
};

// Return a complete UTF-8 prefix <= limit, or zero when the first scalar
// cannot fit.
std::size_t utf8_chunk_len(std::string_view s, std::size_t limit) noexcept {
  if (s.size() <= limit) return s.size();
  std::size_t cut = limit;
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0U) == 0x80U) {
    --cut;
  }
  return cut;
}

// Counts non-alias physical state owners in `model.state`.
std::size_t count_state_owners(const models::ResolvedModel& model) noexcept {
  std::size_t count = 0;
  for (const auto& st : model.state) {
    if (!st.alias_of_state.has_value()) {
      ++count;
    }
  }
  return count;
}

struct DefaultOutputTextSizing {
  std::size_t max_output_queue_bytes = 0;
  std::uint32_t max_output_tokens = 0;
};

std::size_t derive_output_text_bytes(DefaultOutputTextSizing sizing) noexcept {
  const std::uint64_t scaled =
      static_cast<std::uint64_t>(sizing.max_output_tokens) * 32ULL;
  const std::uint64_t clamped =
      std::min<std::uint64_t>(scaled, 4ULL << 20U);  // 4 MiB ceiling by default
  return static_cast<std::size_t>(
      std::max<std::uint64_t>(sizing.max_output_queue_bytes, clamped));
}

// Fixed-capacity circular byte ring buffer. Preallocated once per request slot;
// preserves UTF-8 scalar boundaries across wrap-around and performs zero heap
// allocations in steady state.
class ByteRing {
 public:
  explicit ByteRing(std::size_t capacity = 0)
      : buf_(capacity), cap_(capacity) {}

  void reset(std::size_t logical_limit) noexcept {
    head_ = 0;
    tail_ = 0;
    used_ = 0;
    limit_ = std::min(logical_limit, cap_);
  }

  std::size_t capacity() const noexcept { return cap_; }
  std::size_t limit() const noexcept { return limit_; }
  std::size_t size() const noexcept { return used_; }
  std::size_t available() const noexcept { return limit_ - used_; }
  bool empty() const noexcept { return used_ == 0; }

  void clear() noexcept {
    head_ = 0;
    tail_ = 0;
    used_ = 0;
  }

  void write(std::string_view data) noexcept {
    const std::size_t n = data.size();
    if (n == 0) return;
    const std::size_t first = std::min(n, cap_ - tail_);
    std::memcpy(buf_.data() + tail_, data.data(), first);
    if (n > first) {
      std::memcpy(buf_.data(), data.data() + first, n - first);
    }
    tail_ = (tail_ + n) % cap_;
    used_ += n;
  }

  // Reads up to `dst.size()` bytes into `dst`. When reading a strict prefix of
  // buffered valid UTF-8 and `dst.size() >= 4`, backs off up to 3 bytes so a
  // multi-byte UTF-8 scalar is never split across reads.
  std::size_t read(std::span<char> dst) noexcept {
    if (used_ == 0 || dst.empty()) {
      return 0;
    }
    std::size_t take = std::min(used_, dst.size());
    if (take < used_ && dst.size() >= 4) {
      while (take > 0 &&
             (static_cast<unsigned char>(buf_[(head_ + take) % cap_]) &
              0xC0U) == 0x80U) {
        --take;
      }
      if (take == 0) {
        take = std::min(used_, dst.size());
      }
    }
    const std::size_t first = std::min(take, cap_ - head_);
    std::memcpy(dst.data(), buf_.data() + head_, first);
    if (take > first) {
      std::memcpy(dst.data() + first, buf_.data(), take - first);
    }
    head_ = (head_ + take) % cap_;
    used_ -= take;
    return take;
  }

 private:
  std::vector<char> buf_;
  std::size_t cap_ = 0;
  std::size_t limit_ = 0;
  std::size_t head_ = 0;
  std::size_t tail_ = 0;
  std::size_t used_ = 0;
};

}  // namespace

std::shared_ptr<const TurnExecutor> unavailable_turn_executor() {
  static const auto kInstance = std::make_shared<UnavailableTurnExecutor>();
  return kInstance;
}

// --- Leased Request Slot & Pool --------------------------------------------

enum class SlotExecPhase : std::uint8_t {
  kIdle,
  kQueued,
  kRunning,
  kDone,
};

struct GenerationRequest::EngineOwner {
  InferenceEngine::State* state = nullptr;
};

struct GenerationRequest::Slot {
  std::uint32_t index = 0;

  // Reference count: initialized to 2 on lease (1 worker + 1
  // GenerationRequest). Slot returns to Pool free-list only when refs drops 1
  // -> 0.
  std::atomic<std::uint32_t> refs{0};

  // Lifecycle & stream synchronization.
  mutable std::mutex mutex;
  std::condition_variable data_cv;
  std::condition_variable space_cv;
  ByteRing output_ring;
  std::atomic<std::size_t> output_ring_used_bytes{0};
  bool stream_discarded = false;
  bool cancelled = false;
  bool finished = false;
  SlotExecPhase exec_phase = SlotExecPhase::kIdle;

  // Resettable zero-allocation cancellation state (reused across unlimited
  // cancel/retry cycles with zero heap allocations).
  TurnCancellation::State cancel_state;

  // Worker threads NEVER own InferenceEngine::State; only caller-side
  // GenerationRequest / Session / InferenceEngine handles own it, guaranteeing
  // worker threads are always joined from a caller thread.
  std::shared_ptr<Session::State> session;  // Null for stateless generate.

  // Per-turn preallocated buffers (never reallocated in steady state).
  // `stateless_prompt_tokens` is sized once at slot creation to
  // `max_context_tokens` and never cleared/resized; `stateless_prompt_len`
  // tracks the valid written prefix length for the current request.
  static constexpr std::size_t kStatelessScopeCap = 128;
  std::vector<std::uint32_t> stateless_prompt_tokens;
  std::size_t stateless_prompt_len = 0;
  std::array<char, kStatelessScopeCap> stateless_scope_buf{};
  std::size_t stateless_scope_len = 0;
  std::uint64_t private_cache_candidate_id = 0;
  std::optional<std::size_t> private_known_match;
  std::string_view shared_prefix_scope_view;
  std::vector<std::uint32_t> generated_tokens;
  std::vector<char> assistant_text;
  std::vector<std::uint32_t> stop_token_ids;
  std::vector<std::string> stop_strings;
  std::vector<std::string_view> stop_string_views;
  std::size_t active_stop_strings = 0;

  // Per-turn cache handoff.
  ResumePlan resume_plan;
  SequenceCachePool::Lease base_cache_lease;

  // Preallocated staging for zero-alloc on_state_update().
  bool has_staged_state = false;
  bool staged_matches_prompt_prefix = false;
  std::vector<std::uint32_t> staged_cache_tokens;
  std::uint64_t staged_processed_tokens = 0;
  bool staged_has_next_token_logits = false;
  std::optional<std::uint32_t> staged_retained_logits_slot;
  std::uint64_t staged_storage_generation = 0;
  std::uint64_t staged_backing_id = 0;
  std::vector<std::uint32_t> staged_retained_blocks;
  std::vector<std::vector<std::uint32_t>> staged_retained_group_storage;
  std::vector<std::vector<PhysicalCheckpointSlot>>
      staged_retained_group_checkpoints;
  std::vector<PhysicalGroupPages> staged_retained_groups;
  std::vector<std::vector<std::uint64_t>> staged_checkpoints;
  std::vector<StateOwnerCheckpoint> staged_owners;

  // Turn options & admission-reserved reply byte bound.
  std::uint32_t max_output_tokens = 0;
  std::size_t effective_max_output_text_bytes = 0;
  bool skip_special_tokens = true;
  std::optional<std::uint64_t> known_branch_point;
  ResolvedSamplingPolicy sampling_policy{};

  // Terminal result backed directly by this slot's buffers.
  std::array<char, kErrorDetailCap> error_detail_buf{};
  std::size_t error_detail_len = 0;
  std::optional<std::size_t> matched_stop_index;
  GenerationResult result{};

#ifdef METALLM_DIAGNOSTICS
  std::atomic<std::size_t>* pool_ring_peak = nullptr;
  diag::DiagContext diag_ctx{};
#endif

#ifdef METALLM_DIAGNOSTICS
  Slot(std::uint32_t idx, const HostStorageSpec& spec,
       std::atomic<std::size_t>* ring_peak)
      : index(idx),
        output_ring(spec.max_output_queue_bytes),
        pool_ring_peak(ring_peak){
#else
  Slot(std::uint32_t idx, const HostStorageSpec& spec)
      : index(idx), output_ring(spec.max_output_queue_bytes) {
#endif
            stateless_prompt_tokens.resize(spec.max_context_tokens);
  generated_tokens.reserve(spec.max_output_tokens);
  assistant_text.reserve(spec.max_output_text_bytes);
  stop_token_ids.reserve(spec.max_stop_tokens);
  stop_strings.resize(spec.max_stop_strings);
  for (std::string& s : stop_strings) {
    s.reserve(spec.max_stop_string_bytes);
  }
  stop_string_views.reserve(spec.max_stop_strings);
  staged_cache_tokens.reserve(spec.max_context_tokens);
  const std::uint32_t block_tokens =
      std::max<std::uint32_t>(1U, spec.kv_block_tokens);
  const std::size_t max_blocks_per_seq = static_cast<std::size_t>(
      (spec.max_context_tokens + block_tokens - 1ULL) / block_tokens);
  staged_retained_blocks.reserve(max_blocks_per_seq);
  const std::size_t group_cap =
      std::max<std::size_t>(4U, spec.physical_group_count);
  staged_retained_group_storage.resize(group_cap);
  staged_retained_group_checkpoints.resize(group_cap);
  const std::size_t per_group_cap =
      std::max<std::size_t>({max_blocks_per_seq, spec.max_checkpoints_per_owner,
                             static_cast<std::size_t>(8U)});
  const std::size_t per_group_ckpt_cap =
      std::max<std::size_t>(spec.max_checkpoints_per_owner, 8U);
  for (std::size_t g = 0; g < group_cap; ++g) {
    staged_retained_group_storage[g].reserve(per_group_cap);
    staged_retained_group_checkpoints[g].reserve(per_group_ckpt_cap);
  }
  staged_retained_groups.reserve(group_cap);
  staged_checkpoints.resize(spec.max_state_owners);
  for (auto& cp : staged_checkpoints) {
    cp.reserve(spec.max_checkpoints_per_owner);
  }
  staged_owners.reserve(spec.max_state_owners);
}

  void set_inline_error(Stage stage, ErrorCode code, Retryability retry,
                        std::string_view detail) noexcept {
  result.has_error = true;
  result.error_stage = stage;
  result.error_code = code;
  result.error_retryability = retry;
  const std::size_t n = std::min(detail.size(), error_detail_buf.size());
  if (n > 0) {
    std::memcpy(error_detail_buf.data(), detail.data(), n);
  }
  error_detail_len = n;
  result.error_detail = std::string_view(error_detail_buf.data(), n);
}

#ifdef METALLM_DIAGNOSTICS
void update_ring_peak(std::size_t used) noexcept {
  if (pool_ring_peak == nullptr) return;
  std::size_t prev = pool_ring_peak->load(std::memory_order_relaxed);
  while (used > prev && !pool_ring_peak->compare_exchange_weak(
                            prev, used, std::memory_order_relaxed)) {
  }
}
#endif

// Enqueues `chunk` respecting `output_ring.limit()` with backpressure.
// Returns false on cancellation or error (recording inline error on slot).
bool push_output(std::string_view chunk) {
  METALLM_DIAG_PHASE(kStreamDelivery);
  std::size_t offset = 0;
  while (offset < chunk.size()) {
    const std::string_view rem = chunk.substr(offset);
    const std::size_t piece_len = utf8_chunk_len(rem, output_ring.limit());
    if (piece_len == 0) {
      set_inline_error(kStage, ErrorCode::kLimitExceeded,
                       Retryability::kPermanent,
                       "output queue cannot fit one UTF-8 character");
      return false;
    }
    const std::string_view piece = rem.substr(0, piece_len);
    {
      std::unique_lock lock(mutex);
      space_cv.wait(lock, [&] {
        return finished || stream_discarded || cancelled ||
               piece.size() <= output_ring.available();
      });
      if (cancelled) {
        set_inline_error(kStage, ErrorCode::kCancelled,
                         Retryability::kTransient, "stream cancelled");
        return false;
      }
      if (finished || stream_discarded) {
        return true;
      }
      output_ring.write(piece);
      output_ring_used_bytes.store(output_ring.size(),
                                   std::memory_order_release);
#ifdef METALLM_DIAGNOSTICS
      update_ring_peak(output_ring.size());
#endif
    }
    data_cv.notify_all();
    offset += piece_len;
  }
  return true;
}

void discard_pending_output() noexcept {
  {
    const std::scoped_lock lock(mutex);
    stream_discarded = true;
    output_ring.clear();
    output_ring_used_bytes.store(0, std::memory_order_release);
  }
  space_cv.notify_all();
  data_cv.notify_all();
}
};  // namespace metallm::inference

struct GenerationRequest::Pool {
  std::vector<std::unique_ptr<Slot>> slots;
  mutable std::mutex mutex;
  std::vector<std::uint32_t> free_stack;
  std::size_t free_count = 0;
  std::size_t in_use = 0;
#ifdef METALLM_DIAGNOSTICS
  std::size_t peak_in_use = 0;
  std::atomic<std::size_t> output_ring_peak_bytes{0};
#endif

  explicit Pool(const HostStorageSpec& spec) {
    const std::size_t count =
        std::max<std::size_t>(1, spec.max_in_flight_requests);
    slots.reserve(count);
    free_stack.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
#ifdef METALLM_DIAGNOSTICS
      slots.push_back(std::make_unique<Slot>(static_cast<std::uint32_t>(i),
                                             spec, &output_ring_peak_bytes));
#else
      slots.push_back(
          std::make_unique<Slot>(static_cast<std::uint32_t>(i), spec));
#endif
      free_stack[i] = static_cast<std::uint32_t>(count - 1 - i);
    }
    free_count = count;
  }

  Slot* acquire(std::size_t logical_queue_limit) noexcept {
    Slot* slot = nullptr;
    {
      const std::scoped_lock lock(mutex);
      if (free_count == 0) {
        return nullptr;
      }
      const std::uint32_t idx = free_stack[--free_count];
      ++in_use;
#ifdef METALLM_DIAGNOSTICS
      if (in_use > peak_in_use) {
        peak_in_use = in_use;
      }
#endif
      slot = slots[idx].get();
    }
    // Reset per-turn state (zero heap allocations, including cancellation).
    slot->cancel_state.reset();
    slot->output_ring.reset(logical_queue_limit);
    slot->output_ring_used_bytes.store(0, std::memory_order_release);
    slot->stream_discarded = false;
    slot->cancelled = false;
    slot->finished = false;
    slot->exec_phase = SlotExecPhase::kIdle;
    slot->session.reset();
    slot->stateless_prompt_len = 0;
    slot->stateless_scope_len = 0;
    slot->private_cache_candidate_id = 0;
    slot->private_known_match.reset();
    slot->shared_prefix_scope_view = {};
    slot->generated_tokens.clear();
    slot->assistant_text.clear();
    slot->stop_token_ids.clear();
    slot->stop_string_views.clear();
    slot->active_stop_strings = 0;
    slot->resume_plan = ResumePlan{};
    slot->base_cache_lease = SequenceCachePool::Lease{};
    slot->has_staged_state = false;
    slot->staged_matches_prompt_prefix = false;
    slot->staged_cache_tokens.clear();
    slot->staged_processed_tokens = 0;
    slot->staged_has_next_token_logits = false;
    slot->staged_retained_logits_slot.reset();
    slot->staged_storage_generation = 0;
    slot->staged_backing_id = 0;
    slot->staged_retained_blocks.clear();
    slot->staged_retained_groups.clear();
    slot->staged_owners.clear();
    slot->max_output_tokens = 0;
    slot->effective_max_output_text_bytes = 0;
    slot->skip_special_tokens = true;
    slot->known_branch_point.reset();
    slot->sampling_policy = ResolvedSamplingPolicy{};
    slot->error_detail_len = 0;
    slot->matched_stop_index.reset();
    slot->result = GenerationResult{};
    slot->refs.store(2, std::memory_order_release);
    return slot;
  }

  void return_to_free_list(Slot* slot) noexcept {
    slot->session.reset();
    slot->base_cache_lease = SequenceCachePool::Lease{};
    const std::scoped_lock lock(mutex);
    if (free_count < free_stack.size()) {
      free_stack[free_count++] = slot->index;
    }
    if (in_use > 0) --in_use;
  }

  void release_ref(Slot* slot) noexcept {
    if (slot == nullptr) return;
    if (slot->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      return_to_free_list(slot);
    }
  }

  // Publishes terminal completion and drops the execution owner's slot
  // reference inside one `slot->mutex` critical section. Every caller read of
  // `slot->finished` (`wait()`, `next_output()`, `done()`, `release()`) locks
  // `slot->mutex`, so no caller can observe completion until both CV
  // notifications have run and the execution ref has been released; after
  // unlocking, the execution path never touches `slot` again.
  void publish_completion_and_release_ref(Slot* slot) noexcept {
    if (slot == nullptr) return;
    bool last_ref = false;
    {
      const std::scoped_lock lock(slot->mutex);
      if (!slot->finished) {
        slot->finished = true;
      }
      slot->space_cv.notify_all();
      slot->data_cv.notify_all();
      last_ref = (slot->refs.fetch_sub(1, std::memory_order_acq_rel) == 1);
    }
    if (last_ref) {
      return_to_free_list(slot);
    }
  }
};

// --- InferenceEngine::State ------------------------------------------------

struct InferenceEngine::State : GenerationRequest::EngineOwner {
  // Owns a PreparedModel's exclusive engine binding from `try_bind_engine()`
  // until `InferenceEngine::State` finishes cleanup, rolling back automatically
  // if engine construction fails or throws. Nested inside
  // `InferenceEngine::State` so friend access to `PreparedModel::unbind_engine`
  // stays strictly encapsulated without touching public headers.
  class EngineBinding {
   public:
    EngineBinding() = default;
    explicit EngineBinding(
        std::shared_ptr<const runtime::PreparedModel> prepared) noexcept
        : prepared_(std::move(prepared)) {}
    EngineBinding(EngineBinding&& other) noexcept
        : prepared_(std::move(other.prepared_)) {}
    EngineBinding& operator=(EngineBinding&& other) noexcept {
      if (this != &other) {
        reset();
        prepared_ = std::move(other.prepared_);
      }
      return *this;
    }
    EngineBinding(const EngineBinding&) = delete;
    EngineBinding& operator=(const EngineBinding&) = delete;

    ~EngineBinding() { reset(); }

    void reset() noexcept {
      if (prepared_ != nullptr) {
        prepared_->unbind_engine();
        prepared_.reset();
      }
    }

   private:
    std::shared_ptr<const runtime::PreparedModel> prepared_;
  };

  models::ResolvedModel model;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  std::optional<runtime::LoadPlan> load_plan;
  runtime::PreparedStateLayout state_layout;
  // Declared before `workers` so worker threads always join before unbinding.
  EngineBinding engine_binding;
  SequenceExecutionIdentity execution_identity;
  HostStorageSpec storage_spec;
  HostStorageRequirements storage_requirements;
  std::uint32_t worker_limit = 1;
  std::uint64_t max_context_tokens = 0;
  std::uint64_t max_active_sequence_tokens = 0;
  tokenizer::EncodingScratchPool scratch_pool;
  std::shared_ptr<SequenceCachePool> cache_pool;
  std::shared_ptr<const TurnExecutor> executor;
  std::shared_ptr<const BatchExecutor> batch_executor;
  std::shared_ptr<GenerationRequest::Pool> request_pool;
  std::unique_ptr<scheduler_internal::HostScheduler> scheduler;

  // Logical open session count vs physical session backing ownership against
  // `prepared_model->plan().settings().reserved_sessions` and pre-reserved
  // session bytes. Guarded by `session_limit_mutex` (strictly ordered before
  // `Reservation::LedgerState::mutex`).
  std::optional<std::uint32_t> reserved_session_limit;
  std::uint64_t pre_reserved_session_bytes = 0;
  mutable std::mutex session_limit_mutex;
  std::size_t open_sessions = 0;
  std::size_t live_session_backings = 0;
  std::uint64_t live_session_bytes = 0;
  std::uint64_t extra_session_charged_bytes = 0;

  void release_open_session_slot() noexcept {
    const std::scoped_lock lock(session_limit_mutex);
    if (open_sessions > 0) {
      --open_sessions;
    }
  }

  void release_session_backing(std::uint64_t session_bytes,
                               bool was_still_open) noexcept {
    const std::scoped_lock lock(session_limit_mutex);
    if (was_still_open && open_sessions > 0) {
      --open_sessions;
    }
    if (live_session_backings > 0) {
      --live_session_backings;
    }
    live_session_bytes = (live_session_bytes >= session_bytes)
                             ? (live_session_bytes - session_bytes)
                             : 0;
    const std::uint64_t needed_extra =
        live_session_bytes > pre_reserved_session_bytes
            ? (live_session_bytes - pre_reserved_session_bytes)
            : 0;
    if (extra_session_charged_bytes > needed_extra) {
      const std::uint64_t release_delta =
          extra_session_charged_bytes - needed_extra;
      extra_session_charged_bytes = needed_extra;
      if (prepared_model != nullptr) {
        prepared_model->release_overlapping_host_bytes(release_delta);
      }
    }
  }

  // Prestarted persistent worker pool startup synchronization.
  mutable std::mutex startup_mutex;
  std::uint32_t workers_started = 0;
  std::condition_variable ready_cv;

  struct WorkerResources {
    std::unique_ptr<tokenizer::DecodeStream> decoder;
    std::vector<char> chunk_buf;
  };
  std::vector<WorkerResources> worker_resources;
  std::vector<std::thread> workers;

  struct StateInitSizing {
    std::size_t max_scratch_bytes = 0;
    std::uint64_t max_active_sequence_tokens = 0;
    bool track_idle_cache_tokens = false;
  };

  State(EngineConfig cfg, HostStorageSpec spec, HostStorageRequirements reqs,
        StateInitSizing sizing, EngineBinding binding)
      : model(std::move(cfg.model)),
        tokenizer(std::move(cfg.tokenizer)),
        prepared_model(std::move(cfg.prepared_model)),
        load_plan(std::move(cfg.load_plan)),
        state_layout(
            prepared_model
                ? prepared_model->plan().state_layout()
                : (load_plan ? load_plan->state_layout()
                             : runtime::compile_prepared_state_layout(model))),
        engine_binding(std::move(binding)),
        execution_identity(make_execution_identity(model, tokenizer.get(),
                                                   prepared_model.get())),
        storage_spec(spec),
        storage_requirements(reqs),
        worker_limit(spec.worker_limit),
        max_context_tokens(spec.max_context_tokens),
        max_active_sequence_tokens(sizing.max_active_sequence_tokens),
        scratch_pool(tokenizer::EncodingScratchPool::Config{
            .max_concurrent = spec.scratch_pool_size,
            .max_input_bytes =
                tokenizer::EncodingScratch::kDefaultMaxInputBytes,
            .max_scratch_bytes = sizing.max_scratch_bytes}),
        cache_pool(
            cfg.cache_pool
                ? std::move(cfg.cache_pool)
                : std::make_shared<SequenceCachePool>(SequenceCachePool::Config{
                      .max_entries = spec.max_cache_entries,
                      .max_tokens_per_entry =
                          static_cast<std::size_t>(spec.max_context_tokens),
                      .max_state_owners = spec.max_state_owners,
                      .max_checkpoints_per_owner =
                          spec.max_checkpoints_per_owner,
                      .kv_block_tokens = spec.kv_block_tokens})),
        executor(cfg.batch_executor
                     ? nullptr
                     : (cfg.executor ? std::move(cfg.executor)
                                     : unavailable_turn_executor())),
        batch_executor(std::move(cfg.batch_executor)),
        request_pool(std::make_shared<GenerationRequest::Pool>(spec)),
        reserved_session_limit(
            prepared_model
                ? std::optional<std::uint32_t>(
                      prepared_model->plan().settings().reserved_sessions)
                : std::nullopt),
        pre_reserved_session_bytes(
            prepared_model
                ? static_cast<std::uint64_t>(
                      prepared_model->plan().settings().reserved_sessions) *
                      prepared_model->plan()
                          .session_storage_requirements()
                          .total_session_bytes
                : 0ULL) {
    this->state = this;
    execution_identity.state_layout_digest = state_layout.layout_digest;
    // Ensure externally-provided cache pools also pre-reserve storage and bind
    // the prepared state layout at init (zero steady-state allocations).
    cache_pool->reserve_storage(
        static_cast<std::size_t>(spec.max_context_tokens),
        spec.max_state_owners, spec.max_checkpoints_per_owner,
        spec.kv_block_tokens);
    cache_pool->bind_state_layout(state_layout);

    scheduler = std::make_unique<scheduler_internal::HostScheduler>(
        scheduler_internal::HostScheduler::Config{
            .model = &model,
            .prepared_model = prepared_model.get(),
            .load_plan = load_plan ? &*load_plan : nullptr,
            .state_layout = &state_layout,
            .cache_pool = cache_pool.get(),
            .execution_identity = &execution_identity,
            .batch_executor = batch_executor,
            .storage_spec = spec,
            .max_active_sequence_tokens = sizing.max_active_sequence_tokens,
            .track_idle_cache_tokens = sizing.track_idle_cache_tokens});

    worker_resources.resize(worker_limit);
    for (auto& wr : worker_resources) {
      wr.decoder =
          tokenizer->create_decode_stream(tokenizer::DecodeStreamConfig{
              .max_stop_strings = spec.max_stop_strings,
              .max_stop_string_bytes = spec.max_stop_string_bytes});
      wr.chunk_buf.resize(kDecodeScratchChunkBytes);
    }
    workers.reserve(worker_limit);
    try {
      for (std::uint32_t i = 0; i < worker_limit; ++i) {
        workers.emplace_back([this, i] { worker_loop(i); });
      }
    } catch (...) {
      scheduler->shutdown();
      for (auto& t : workers) {
        if (t.joinable()) {
          t.join();
        }
      }
      throw;
    }
    // Wait until all prestarted worker threads have entered their idle loop
    // before returning from InferenceEngine::create().
    std::unique_lock lock(startup_mutex);
    ready_cv.wait(lock, [&] { return workers_started == worker_limit; });
  }

  ~State() {
    if (scheduler) {
      scheduler->shutdown();
    }
    for (auto& t : workers) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

  void enqueue_slot(GenerationRequest::Slot* slot);

  void worker_loop(std::uint32_t worker_idx);
};

// Owns one session's provisional/live open slot and physical backing charge
// against `InferenceEngine::State`. Acquired under `session_limit_mutex`
// before `Session::State` construction and moved directly into
// `Session::State`, rolling back only this attempt's claim on any failed exit.
class SessionBackingClaim {
 public:
  SessionBackingClaim() = default;
  SessionBackingClaim(std::shared_ptr<InferenceEngine::State> engine,
                      std::uint64_t session_bytes) noexcept
      : engine_(std::move(engine)),
        session_bytes_(session_bytes),
        holds_open_slot_(true) {}
  SessionBackingClaim(SessionBackingClaim&& other) noexcept
      : engine_(std::move(other.engine_)),
        session_bytes_(other.session_bytes_),
        holds_open_slot_(other.holds_open_slot_) {
    other.session_bytes_ = 0;
    other.holds_open_slot_ = false;
  }
  SessionBackingClaim& operator=(SessionBackingClaim&& other) noexcept {
    if (this != &other) {
      reset();
      engine_ = std::move(other.engine_);
      session_bytes_ = other.session_bytes_;
      holds_open_slot_ = other.holds_open_slot_;
      other.session_bytes_ = 0;
      other.holds_open_slot_ = false;
    }
    return *this;
  }
  SessionBackingClaim(const SessionBackingClaim&) = delete;
  SessionBackingClaim& operator=(const SessionBackingClaim&) = delete;

  ~SessionBackingClaim() { reset(); }

  bool release_open_slot_flag() noexcept {
    const bool had = holds_open_slot_;
    holds_open_slot_ = false;
    return had;
  }

  void reset() noexcept {
    if (engine_ != nullptr) {
      const bool still_open = holds_open_slot_;
      holds_open_slot_ = false;
      const std::uint64_t bytes = session_bytes_;
      session_bytes_ = 0;
      auto eng = std::move(engine_);
      eng->release_session_backing(bytes, still_open);
    }
  }

 private:
  std::shared_ptr<InferenceEngine::State> engine_;
  std::uint64_t session_bytes_ = 0;
  bool holds_open_slot_ = false;
};

// --- Session::State (flat preallocated append-only history arena) ----------

struct Session::State {
  // Declared first so session backing/ledger release occurs after all session
  // arenas are freed and automatically rolls back if any member throws during
  // construction.
  SessionBackingClaim backing_claim;
  std::shared_ptr<InferenceEngine::State> engine;
  // Owned copies of session configuration taken once at open_session() (init
  // boundary) into a single flat text arena + tool view table, so steady-state
  // turns reference immutable memory with zero allocations and sizing matches
  // actual retained storage without per-string duplication.
  std::vector<char> config_text_arena;
  std::string_view shared_prefix_scope;
  std::size_t max_output_queue_bytes = 64U << 10U;
  std::vector<tokenizer::ToolDefinition> tool_views;
  tokenizer::PromptOptions prompt_options;

  SessionStorageRequirements storage_requirements;
  mutable std::mutex mutex;
  bool closed = false;

  // Append-only, fixed-capacity committed message & text arena (never
  // reallocated after open_session). Committed entries are immutable for the
  // lifetime of this Session, so views returned by Session::messages() remain
  // valid across subsequent turns and close().
  std::size_t max_history_messages = 0;
  std::size_t max_history_tool_calls = 0;
  std::vector<char> history_text_arena;
  std::size_t history_text_used = 0;
  std::vector<tokenizer::PromptMessage> committed_messages;
  std::vector<tokenizer::ToolCall> committed_tool_calls;

  // Active turn staging marks inside the flat arena (O(1) rollback).
  bool has_staged_turn = false;
  std::size_t staged_text_mark = 0;
  std::size_t staged_tc_mark = 0;
  tokenizer::PromptMessage staged_user_msg{};

  // Pre-reserved encoded prompt & undo buffer.
  tokenizer::detail::PromptBuffer prompt;
  tokenizer::detail::PromptUndoBuffer undo;
  bool has_active_undo = false;

  // Idle sessions store only the cache handle ID (never a Lease), so idle
  // pool slots stay unpinned and can always be evicted/reused in place under
  // cache pressure with zero heap allocations.
  std::uint64_t cache_handle_id = 0;
  // True when `cache_handle_id`'s cached_tokens is verified to be a prefix of
  // the committed `prompt.token_ids`, allowing `PromptFormatter`'s
  // `reused_prefix_tokens` to skip comparing unchanged prefix tokens.
  bool cache_handle_matches_committed_prefix = false;
  GenerationRequest::Slot* active_slot = nullptr;

  State(std::shared_ptr<InferenceEngine::State> eng, SessionBackingClaim claim,
        const SessionOptions& opts, std::size_t resolved_max_output_queue_bytes,
        const SessionStorageSpec& spec, SessionStorageRequirements reqs)
      : backing_claim(std::move(claim)),
        engine(std::move(eng)),
        config_text_arena(spec.shared_prefix_scope_bytes +
                          spec.retained_tool_text_bytes),
        max_output_queue_bytes(resolved_max_output_queue_bytes),
        storage_requirements(reqs),
        max_history_messages(spec.max_history_messages),
        max_history_tool_calls(spec.max_history_messages * 2 + 16),
        history_text_arena(spec.max_history_text_bytes) {
    // Deep-copy sharing scope and tool definitions once at open_session() into
    // `config_text_arena` (never reallocated afterwards).
    std::size_t config_off = 0;
    auto copy_config_text = [&](std::string_view src) noexcept {
      if (src.empty()) {
        return std::string_view{};
      }
      char* dst = config_text_arena.data() + config_off;
      std::memcpy(dst, src.data(), src.size());
      config_off += src.size();
      return std::string_view(dst, src.size());
    };
    shared_prefix_scope = copy_config_text(opts.shared_prefix_scope);
    tool_views.reserve(opts.prompt_options.tools.size());
    for (const auto& t : opts.prompt_options.tools) {
      tool_views.push_back(tokenizer::ToolDefinition{
          .name = copy_config_text(t.name),
          .description = copy_config_text(t.description),
          .parameters_json = copy_config_text(t.parameters_json),
          .raw_json = copy_config_text(t.raw_json)});
    }
    prompt_options = opts.prompt_options;
    prompt_options.tools = tool_views;

    committed_messages.reserve(max_history_messages);
    committed_tool_calls.reserve(max_history_tool_calls);
    const std::size_t max_tokens =
        static_cast<std::size_t>(engine->max_context_tokens);
    const std::size_t max_segments = max_history_messages * 2 + 8;
    const tokenizer::detail::PromptCapacityBounds cap{
        .max_tokens = max_tokens, .max_segments = max_segments};
    prompt.reserve(cap);
    undo.reserve(cap);
  }

  ~State() = default;

  std::optional<std::string_view> append_text_locked(
      std::string_view s) noexcept {
    if (s.size() > history_text_arena.size() - history_text_used) {
      return std::nullopt;
    }
    const std::size_t off = history_text_used;
    if (!s.empty()) {
      std::memcpy(history_text_arena.data() + off, s.data(), s.size());
      history_text_used += s.size();
    }
    return std::string_view(history_text_arena.data() + off, s.size());
  }

  std::optional<tokenizer::PromptMessage> stage_message_locked(
      const tokenizer::PromptMessage& msg) {
    if (committed_tool_calls.size() + msg.tool_calls.size() >
        max_history_tool_calls) {
      return std::nullopt;
    }
    tokenizer::PromptMessage out;
    out.role = msg.role;
    auto c = append_text_locked(msg.content);
    if (!c) return std::nullopt;
    out.content = *c;

    if (msg.reasoning_content.has_value()) {
      auto r = append_text_locked(*msg.reasoning_content);
      if (!r) return std::nullopt;
      out.reasoning_content = *r;
    }
    if (msg.tool_call_id.has_value()) {
      auto tcid = append_text_locked(*msg.tool_call_id);
      if (!tcid) return std::nullopt;
      out.tool_call_id = *tcid;
    }
    if (msg.name.has_value()) {
      auto nm = append_text_locked(*msg.name);
      if (!nm) return std::nullopt;
      out.name = *nm;
    }

    const std::size_t tc_start = committed_tool_calls.size();
    for (const auto& tc : msg.tool_calls) {
      auto id = append_text_locked(tc.id);
      auto name = append_text_locked(tc.name);
      auto args = append_text_locked(tc.arguments_json);
      if (!id || !name || !args) return std::nullopt;
      committed_tool_calls.push_back(tokenizer::ToolCall{
          .id = *id, .name = *name, .arguments_json = *args});
    }
    if (!msg.tool_calls.empty()) {
      out.tool_calls = std::span<const tokenizer::ToolCall>(
          committed_tool_calls.data() + tc_start, msg.tool_calls.size());
    }
    return out;
  }

  void rollback_staged_locked() {
    if (has_active_undo) {
      undo.restore(prompt);
      has_active_undo = false;
    }
    if (has_staged_turn) {
      history_text_used = staged_text_mark;
      committed_tool_calls.resize(staged_tc_mark);
      has_staged_turn = false;
    }
  }
};

// --- Unified host & per-session storage requirements -----------------------

HostStorageRequirements compute_host_storage_requirements(
    const HostStorageSpec& spec) {
  HostStorageRequirements req;
  req.tokenizer_resident_bytes = spec.tokenizer_resources.resident_mapped_bytes;
  req.tokenizer_runtime_binding_bytes =
      spec.tokenizer_resources.runtime_binding_bytes;

  const std::size_t scratch_logical =
      spec.tokenizer_resources.scratch_bytes_per_encode > 0
          ? static_cast<std::size_t>(
                spec.tokenizer_resources.scratch_bytes_per_encode)
          : tokenizer::EncodingScratch::kDefaultMaxScratchBytes;
  const std::uint64_t scratch_each_backing =
      tokenizer::scratch_arena_backing_bytes(scratch_logical) +
      sizeof(tokenizer::EncodingScratch);
  req.scratch_pool_bytes =
      scratch_each_backing * std::max<std::size_t>(1, spec.scratch_pool_size);

  const std::uint64_t per_worker_decoder =
      std::max<std::uint64_t>(
          spec.tokenizer_resources.decoder_bytes_per_stream,
          static_cast<std::uint64_t>(spec.max_stop_strings) *
                  (sizeof(std::string) + spec.max_stop_string_bytes) +
              2048ULL) +
      kDecodeScratchChunkBytes;
  req.worker_decoder_bytes =
      per_worker_decoder * std::max<std::uint32_t>(1, spec.worker_limit);

  const std::uint32_t block_tokens =
      std::max<std::uint32_t>(1U, spec.kv_block_tokens);
  const std::uint64_t max_blocks_per_seq =
      (spec.max_context_tokens + block_tokens - 1ULL) / block_tokens;

  const std::uint64_t slot_ring = spec.max_output_queue_bytes;
  const std::uint64_t slot_prompt_tokens =
      spec.max_context_tokens * sizeof(std::uint32_t);
  const std::uint64_t slot_gen_tokens =
      static_cast<std::uint64_t>(spec.max_output_tokens) *
      sizeof(std::uint32_t);
  const std::uint64_t slot_text = spec.max_output_text_bytes;
  const std::uint64_t slot_stops =
      static_cast<std::uint64_t>(spec.max_stop_tokens) * sizeof(std::uint32_t) +
      static_cast<std::uint64_t>(spec.max_stop_strings) *
          (sizeof(std::string) + sizeof(std::string_view) +
           spec.max_stop_string_bytes);
  const std::uint64_t group_cap =
      std::max<std::uint64_t>(4ULL, spec.physical_group_count);
  const std::uint64_t slot_state_staging =
      spec.max_context_tokens * sizeof(std::uint32_t) +
      max_blocks_per_seq * sizeof(std::uint32_t) +
      group_cap *
          (sizeof(PhysicalGroupPages) + sizeof(std::vector<std::uint32_t>) +
           sizeof(std::vector<PhysicalCheckpointSlot>) +
           max_blocks_per_seq * sizeof(std::uint32_t) +
           std::max<std::size_t>(spec.max_checkpoints_per_owner, 8U) *
               sizeof(PhysicalCheckpointSlot)) +
      static_cast<std::uint64_t>(spec.max_state_owners) *
          (sizeof(std::vector<std::uint64_t>) + sizeof(StateOwnerCheckpoint) +
           spec.max_checkpoints_per_owner * sizeof(std::uint64_t));
  req.request_slot_bytes = sizeof(GenerationRequest::Slot) + slot_ring +
                           slot_prompt_tokens + slot_gen_tokens + slot_text +
                           slot_stops + slot_state_staging;
  const std::size_t slot_count =
      std::max<std::size_t>(1, spec.max_in_flight_requests);
  req.request_pool_bytes =
      req.request_slot_bytes * slot_count +
      static_cast<std::uint64_t>(slot_count) *
          (sizeof(std::unique_ptr<GenerationRequest::Slot>) +
           sizeof(std::uint32_t) + sizeof(GenerationRequest::Slot*));

  const std::size_t cache_entries =
      std::max<std::size_t>(1, spec.max_cache_entries);
  const std::size_t cache_cp_cap =
      std::max<std::size_t>(spec.max_checkpoints_per_owner, 8);
  const std::size_t summary_cp_cap =
      std::max<std::size_t>(cache_cp_cap * 2U, 16U);
  const std::uint64_t cache_entry_bytes =
      sizeof(SequenceCacheHandle) + sizeof(SequenceExecutionIdentity) +
      spec.max_context_tokens * sizeof(std::uint32_t) +
      max_blocks_per_seq * sizeof(std::uint32_t) +
      group_cap *
          (sizeof(PhysicalGroupPages) + sizeof(std::vector<std::uint32_t>) +
           sizeof(std::vector<PhysicalCheckpointSlot>) +
           max_blocks_per_seq * sizeof(std::uint32_t) +
           cache_cp_cap * sizeof(PhysicalCheckpointSlot)) +
      static_cast<std::uint64_t>(summary_cp_cap) * sizeof(std::uint64_t) +
      static_cast<std::uint64_t>(spec.max_state_owners) *
          (sizeof(StateOwnerCheckpoint) + sizeof(std::vector<std::uint64_t>) +
           cache_cp_cap * sizeof(std::uint64_t)) +
      128ULL +  // sharing_scope
      512ULL;   // execution_identity reserved strings
  // Scoped radix index: up to `cache_entries` scope partitions,
  // `3 * cache_entries + 1` compressed radix nodes, and
  // `cache_entries * summary_cp_cap` discrete edge checkpoint nodes.
  const std::uint64_t radix_partition_bytes =
      static_cast<std::uint64_t>(cache_entries) *
      (sizeof(SequenceExecutionIdentity) + 128ULL + 512ULL + 48ULL);
  const std::uint64_t radix_node_bytes =
      static_cast<std::uint64_t>(cache_entries * 3U + 1U) * 64ULL;
  const std::uint64_t radix_cp_bytes =
      static_cast<std::uint64_t>(cache_entries) *
      static_cast<std::uint64_t>(summary_cp_cap) * 24ULL;
  const std::uint64_t publish_scratch_bytes =
      static_cast<std::uint64_t>(
          std::max<std::size_t>(spec.max_state_owners, 1)) *
      (sizeof(void*) + (cache_cp_cap + 1U) * sizeof(std::uint64_t));
  req.sequence_cache_bytes = cache_entry_bytes * cache_entries +
                             radix_partition_bytes + radix_node_bytes +
                             radix_cp_bytes + publish_scratch_bytes;
  req.scheduler_bytes = scheduler_internal::compute_scheduler_host_bytes(spec);

  req.steady_state_pool_bytes =
      req.scratch_pool_bytes + req.worker_decoder_bytes +
      req.request_pool_bytes + req.sequence_cache_bytes + req.scheduler_bytes;
  req.total_host_bytes = req.tokenizer_resident_bytes +
                         req.tokenizer_runtime_binding_bytes +
                         req.steady_state_pool_bytes;
  return req;
}

SessionStorageRequirements compute_session_storage_requirements(
    const SessionStorageSpec& spec) {
  SessionStorageRequirements req;
  const std::size_t max_msgs = spec.max_history_messages;
  const std::size_t max_tcs = max_msgs * 2 + 16;
  const std::size_t max_segments = max_msgs * 2 + 8;

  req.history_text_bytes = spec.max_history_text_bytes;
  req.message_metadata_bytes =
      sizeof(Session::State) +
      static_cast<std::uint64_t>(max_msgs) * sizeof(tokenizer::PromptMessage) +
      static_cast<std::uint64_t>(max_tcs) * sizeof(tokenizer::ToolCall);
  req.prompt_buffer_bytes = spec.max_context_tokens * sizeof(std::uint32_t) +
                            static_cast<std::uint64_t>(max_segments) *
                                sizeof(tokenizer::PromptSegment);
  req.rollback_buffer_bytes = spec.max_context_tokens * sizeof(std::uint32_t) +
                              static_cast<std::uint64_t>(max_segments) *
                                  sizeof(tokenizer::PromptSegment);
  req.session_config_bytes = static_cast<std::uint64_t>(spec.tool_count) *
                                 sizeof(tokenizer::ToolDefinition) +
                             spec.retained_tool_text_bytes +
                             spec.shared_prefix_scope_bytes;
  req.total_session_bytes =
      req.history_text_bytes + req.message_metadata_bytes +
      req.prompt_buffer_bytes + req.rollback_buffer_bytes +
      req.session_config_bytes;
  return req;
}

// --- Turn Execution Orchestrator -------------------------------------------

namespace {

bool collect_stop_tokens_into(const tokenizer::PreparedTokenizer& tok,
                              std::span<const std::uint32_t> extra,
                              std::vector<std::uint32_t>& out,
                              std::size_t max_stop_tokens) {
  out.clear();
  auto insert_unique = [&](std::uint32_t id) -> bool {
    for (const std::uint32_t existing : out) {
      if (existing == id) return true;
    }
    if (out.size() >= max_stop_tokens) return false;
    out.push_back(id);
    return true;
  };
  for (const std::uint32_t id : tok.eos_tokens()) {
    if (!insert_unique(id)) return false;
  }
  for (const std::uint32_t id : extra) {
    if (!insert_unique(id)) return false;
  }
  std::sort(out.begin(), out.end());
  return true;
}

bool contains_sorted(std::span<const std::uint32_t> sorted_ids,
                     std::uint32_t id) noexcept {
  return std::binary_search(sorted_ids.begin(), sorted_ids.end(), id);
}

struct ContextAdmissionArgs {
  std::size_t prompt_tokens = 0;
  std::uint32_t max_output_tokens = 0;
  std::uint64_t max_context_tokens = 0;
};

Result<void> check_context_admission(ContextAdmissionArgs args) {
  const auto total =
      internal::checked_add(static_cast<std::uint64_t>(args.prompt_tokens),
                            static_cast<std::uint64_t>(args.max_output_tokens));
  if (!total || *total > args.max_context_tokens) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "prompt tokens plus max_output_tokens exceeds context limit");
  }
  return {};
}

class LiveTurnSink final : public TurnExecutionSink {
 public:
  LiveTurnSink(GenerationRequest::Slot& slot, tokenizer::DecodeStream& decoder,
               std::span<char> decode_buf, TurnCancellation cancel)
      : slot_(slot),
        decoder_(decoder),
        decode_buf_(decode_buf),
        cancel_(cancel) {}

  void on_prefill_complete(std::uint64_t processed_tokens) override {
    prefill_processed_ = processed_tokens;
    processed_tokens_ = processed_tokens;
  }

  bool on_token(std::uint32_t token_id, bool processed_into_state) override {
    if (stopped_) {
      return false;
    }
    if (cancel_.stop_requested()) {
      finish_reason_ = FinishReason::kCancelled;
      stopped_ = true;
      return false;
    }
    if (slot_.generated_tokens.size() >= slot_.max_output_tokens) {
      finish_reason_ = FinishReason::kTokenLimit;
      stopped_ = true;
      return false;
    }

    if (contains_sorted(slot_.stop_token_ids, token_id)) {
      if (slot_.generated_tokens.size() < slot_.generated_tokens.capacity()) {
        slot_.generated_tokens.push_back(token_id);
      }
      if (processed_into_state) {
        ++processed_tokens_;
      }
      finish_reason_ = FinishReason::kEosToken;
      stopped_ = true;
      return false;
    }

    auto step = decoder_.advance(token_id, decode_buf_);
    if (!step) {
      slot_.set_inline_error(step.error().stage, step.error().code,
                             step.error().retryability, step.error().detail);
      finish_reason_ = FinishReason::kError;
      stopped_ = true;
      return false;
    }
    if (slot_.generated_tokens.size() < slot_.generated_tokens.capacity()) {
      slot_.generated_tokens.push_back(token_id);
    }
    if (processed_into_state) {
      ++processed_tokens_;
    }

    if (!step->emitted_text.empty()) {
      if (!deliver(step->emitted_text)) {
        stopped_ = true;
        return false;
      }
    }
    if (step->stopped_by_text) {
      slot_.matched_stop_index = step->matched_stop_index;
      finish_reason_ = FinishReason::kStopString;
      stopped_ = true;
      return false;
    }
    if (slot_.generated_tokens.size() >= slot_.max_output_tokens) {
      finish_reason_ = FinishReason::kTokenLimit;
      stopped_ = true;
      return false;
    }
    return true;
  }

  void on_state_update(const SequenceCacheUpdate& update) override {
    if (update.cached_tokens.size() > slot_.staged_cache_tokens.capacity() ||
        update.state_owners.size() > slot_.staged_checkpoints.size() ||
        update.retained_block_ids.size() >
            slot_.staged_retained_blocks.capacity() ||
        update.retained_group_pages.size() >
            slot_.staged_retained_group_storage.size()) {
      return;  // Exceeds reserved staging capacity; skip update safely.
    }
    slot_.staged_cache_tokens.assign(update.cached_tokens.begin(),
                                     update.cached_tokens.end());
    slot_.staged_processed_tokens = update.processed_tokens;
    slot_.staged_has_next_token_logits = update.has_next_token_logits;
    slot_.staged_retained_logits_slot = update.retained_logits_slot;
    slot_.staged_storage_generation = update.storage_generation;
    slot_.staged_backing_id = update.backing_id;
    slot_.staged_retained_blocks.assign(update.retained_block_ids.begin(),
                                        update.retained_block_ids.end());
    slot_.staged_retained_groups.clear();
    for (std::size_t g = 0; g < update.retained_group_pages.size(); ++g) {
      const auto& src = update.retained_group_pages[g];
      auto& dst = slot_.staged_retained_group_storage[g];
      auto& dst_cps = slot_.staged_retained_group_checkpoints[g];
      if (src.page_ids.size() > dst.capacity() ||
          src.checkpoint_slots.size() > dst_cps.capacity()) {
        slot_.has_staged_state = false;
        return;
      }
      dst.assign(src.page_ids.begin(), src.page_ids.end());
      dst_cps.assign(src.checkpoint_slots.begin(), src.checkpoint_slots.end());
      slot_.staged_retained_groups.push_back(
          PhysicalGroupPages{.physical_group_id = src.physical_group_id,
                             .base_logical_page = src.base_logical_page,
                             .page_ids = dst,
                             .fixed_checkpoint_slot = src.fixed_checkpoint_slot,
                             .checkpoint_position = src.checkpoint_position,
                             .checkpoint_slots = dst_cps});
    }
    slot_.staged_owners.clear();
    for (std::size_t i = 0; i < update.state_owners.size(); ++i) {
      const auto& src = update.state_owners[i];
      auto& cp_buf = slot_.staged_checkpoints[i];
      if (src.checkpoint_positions.size() > cp_buf.capacity()) {
        slot_.has_staged_state = false;
        return;
      }
      cp_buf.assign(src.checkpoint_positions.begin(),
                    src.checkpoint_positions.end());
      slot_.staged_owners.push_back(StateOwnerCheckpoint{
          .state_id = src.state_id,
          .processed_position = src.processed_position,
          .checkpoint_positions = cp_buf,
          .earliest_retained_position = src.earliest_retained_position});
    }
    slot_.staged_matches_prompt_prefix = false;
    slot_.has_staged_state = true;
  }

  void finalize(const Result<void>& exec_status, std::size_t prompt_tokens) {
    slot_.result.prompt_tokens = prompt_tokens;
    slot_.result.resume_plan = slot_.resume_plan;
    slot_.result.generated_token_ids = slot_.generated_tokens;
    if (slot_.matched_stop_index.has_value() &&
        *slot_.matched_stop_index < slot_.active_stop_strings) {
      slot_.result.matched_stop_string =
          slot_.stop_string_views[*slot_.matched_stop_index];
    } else {
      slot_.result.matched_stop_string = std::nullopt;
    }

    if (cancel_.stop_requested() && finish_reason_ != FinishReason::kEosToken &&
        finish_reason_ != FinishReason::kStopString &&
        finish_reason_ != FinishReason::kTokenLimit) {
      finish_reason_ = FinishReason::kCancelled;
    } else if (!exec_status && finish_reason_ != FinishReason::kCancelled) {
      if (!slot_.result.has_error) {
        slot_.set_inline_error(
            exec_status.error().stage, exec_status.error().code,
            exec_status.error().retryability, exec_status.error().detail);
      }
      finish_reason_ = exec_status.error().code == ErrorCode::kCancelled
                           ? FinishReason::kCancelled
                           : FinishReason::kError;
    } else if (!stopped_) {
      finish_reason_ = slot_.generated_tokens.size() >= slot_.max_output_tokens
                           ? FinishReason::kTokenLimit
                           : FinishReason::kEosToken;
    }

    const auto term_reason = [&]() {
      switch (finish_reason_) {
        case FinishReason::kEosToken:
          return tokenizer::TerminationReason::kEosToken;
        case FinishReason::kStopString:
          return tokenizer::TerminationReason::kStopString;
        case FinishReason::kTokenLimit:
          return tokenizer::TerminationReason::kTokenLimit;
        case FinishReason::kCancelled:
          return tokenizer::TerminationReason::kCancelled;
        case FinishReason::kError:
          return tokenizer::TerminationReason::kError;
      }
      return tokenizer::TerminationReason::kError;
    }();

    auto tail_len = decoder_.finalize(term_reason, decode_buf_);
    if (!tail_len) {
      if (finish_reason_ != FinishReason::kCancelled) {
        slot_.set_inline_error(tail_len.error().stage, tail_len.error().code,
                               tail_len.error().retryability,
                               tail_len.error().detail);
        finish_reason_ = FinishReason::kError;
      }
    } else if (*tail_len > 0 && finish_reason_ != FinishReason::kCancelled &&
               finish_reason_ != FinishReason::kError) {
      (void)deliver(std::string_view(decode_buf_.data(), *tail_len));
    }

    slot_.result.finish_reason = finish_reason_;
    if (finish_reason_ == FinishReason::kCancelled) {
      slot_.discard_pending_output();
      if (!slot_.result.has_error) {
        slot_.set_inline_error(kStage, ErrorCode::kCancelled,
                               Retryability::kTransient,
                               "generation turn cancelled");
      }
      slot_.result.assistant_text = {};
    } else if (finish_reason_ == FinishReason::kError) {
      slot_.discard_pending_output();
      if (!slot_.result.has_error) {
        slot_.set_inline_error(kStage, ErrorCode::kInconsistent,
                               Retryability::kPermanent, "generation failed");
      }
      slot_.result.assistant_text = {};
    } else {
      slot_.result.assistant_text = std::string_view(
          slot_.assistant_text.data(), slot_.assistant_text.size());
    }
  }

 private:
  bool deliver(std::string_view text) {
    const std::size_t text_limit = std::min(
        slot_.assistant_text.capacity(), slot_.effective_max_output_text_bytes);
    if (text.size() > text_limit - slot_.assistant_text.size()) {
      slot_.set_inline_error(kStage, ErrorCode::kLimitExceeded,
                             Retryability::kPermanent,
                             "generated assistant text exceeds slot capacity");
      finish_reason_ = FinishReason::kError;
      return false;
    }
    if (!slot_.push_output(text)) {
      finish_reason_ = slot_.result.error_code == ErrorCode::kCancelled
                           ? FinishReason::kCancelled
                           : FinishReason::kError;
      return false;
    }
    slot_.assistant_text.insert(slot_.assistant_text.end(), text.begin(),
                                text.end());
    return true;
  }

  GenerationRequest::Slot& slot_;
  tokenizer::DecodeStream& decoder_;
  std::span<char> decode_buf_;
  TurnCancellation cancel_;
  std::uint64_t prefill_processed_ = 0;
  std::uint64_t processed_tokens_ = 0;
  FinishReason finish_reason_ = FinishReason::kError;
  bool stopped_ = false;
};

struct SessionFinalizeOutcome {
  bool turn_committed = false;
  bool cache_stored = false;
  bool retained_logits_stored = false;
};

// Commits or rolls back session state on turn completion (zero allocations).
SessionFinalizeOutcome finalize_session_slot(GenerationRequest::Slot& slot,
                                             InferenceEngine::State& engine,
                                             bool should_commit) {
  METALLM_DIAG_PHASE(kCommitOrRollback);
  if (!slot.session) {
    return {};
  }
  auto& sess = *slot.session;

  std::uint64_t prev_private_id = 0;
  std::optional<std::uint64_t> new_private_id;
  if (should_commit && slot.has_staged_state) {
    {
      const std::scoped_lock lock(sess.mutex);
      prev_private_id = sess.cache_handle_id;
    }
    const SequenceCacheUpdate update{
        .cached_tokens = slot.staged_cache_tokens,
        .processed_tokens = slot.staged_processed_tokens,
        .has_next_token_logits = slot.staged_has_next_token_logits,
        .retained_logits_slot = slot.staged_retained_logits_slot,
        .state_owners = slot.staged_owners,
        .storage_generation = slot.staged_storage_generation,
        .backing_id = slot.staged_backing_id,
        .retained_block_ids = slot.staged_retained_blocks,
        .retained_group_pages = slot.staged_retained_groups};
    new_private_id = engine.cache_pool->store_private(engine.execution_identity,
                                                      update, prev_private_id);
  } else if (should_commit) {
    const std::scoped_lock lock(sess.mutex);
    prev_private_id = sess.cache_handle_id;
  }

  bool did_commit = false;
  bool cache_stored = false;
  bool retained_logits_stored = false;
  {
    const std::scoped_lock lock(sess.mutex);
    if (should_commit && !sess.closed) {
      const std::string_view asst_text = slot.result.assistant_text;
      const auto gen_ids = slot.result.generated_token_ids;
      const bool fits_msgs =
          sess.committed_messages.size() + 2 <= sess.max_history_messages;
      const bool fits_text =
          asst_text.size() <=
          sess.history_text_arena.size() - sess.history_text_used;
      const bool fits_tokens = sess.prompt.token_ids.size() + gen_ids.size() <=
                               sess.prompt.token_ids.capacity();
      if (fits_msgs && fits_text && fits_tokens) {
        auto asst_view = sess.append_text_locked(asst_text);
        if (asst_view.has_value()) {
          sess.committed_messages.push_back(sess.staged_user_msg);
          tokenizer::PromptMessage asst_msg;
          asst_msg.role = tokenizer::MessageRole::kAssistant;
          asst_msg.content = *asst_view;
          sess.committed_messages.push_back(asst_msg);
          sess.prompt.token_ids.insert(sess.prompt.token_ids.end(),
                                       gen_ids.begin(), gen_ids.end());
          if (new_private_id.has_value()) {
            sess.cache_handle_id = *new_private_id;
            if (slot.staged_matches_prompt_prefix) {
              sess.cache_handle_matches_committed_prefix = true;
            } else {
              const auto& committed = sess.prompt.token_ids;
              const auto& cached = slot.staged_cache_tokens;
              sess.cache_handle_matches_committed_prefix =
                  cached.size() <= committed.size() &&
                  (cached.empty() ||
                   std::memcmp(cached.data(), committed.data(),
                               cached.size() * sizeof(std::uint32_t)) == 0);
            }
            cache_stored = true;
            retained_logits_stored =
                slot.staged_has_next_token_logits &&
                slot.staged_retained_logits_slot.has_value();
          } else {
            // Committed history advanced beyond any superseded private state.
            // Clear the private handle association rather than leaving a
            // superseded entry attached to the session.
            sess.cache_handle_id = 0;
            sess.cache_handle_matches_committed_prefix = false;
          }
          sess.has_active_undo = false;
          sess.has_staged_turn = false;
          did_commit = true;
        }
      } else {
        // Defensive fallback (admission reserves commit capacity up front).
        sess.rollback_staged_locked();
        slot.result.finish_reason = FinishReason::kError;
        slot.result.assistant_text = {};
        slot.set_inline_error(
            kStage, ErrorCode::kLimitExceeded, Retryability::kPermanent,
            "session history capacity exceeded on turn commit");
      }
    } else {
      sess.rollback_staged_locked();
    }
    if (sess.active_slot == &slot) {
      sess.active_slot = nullptr;
    }
  }
  if (!did_commit && new_private_id.has_value()) {
    (void)engine.cache_pool->evict_handle(*new_private_id);
  } else if (did_commit && prev_private_id != 0 &&
             (!new_private_id.has_value() ||
              prev_private_id != *new_private_id)) {
    // Retire superseded unpinned private snapshot immediately so its backing
    // slice, private KV blocks, and retained-logits slot return to the unified
    // O(1) free lists without waiting for pool saturation.
    (void)engine.cache_pool->evict_handle(prev_private_id);
  }
  return SessionFinalizeOutcome{
      .turn_committed = did_commit,
      .cache_stored = cache_stored,
      .retained_logits_stored = retained_logits_stored};
}

void cancel_slot(InferenceEngine::State& eng, GenerationRequest::Slot* slot) {
  if (slot == nullptr) {
    return;
  }
  {
    const std::scoped_lock lock(slot->mutex);
    if (slot->finished) {
      slot->stream_discarded = true;
      slot->output_ring.clear();
      slot->output_ring_used_bytes.store(0, std::memory_order_release);
      return;
    }
    slot->cancelled = true;
    slot->stream_discarded = true;
    slot->output_ring.clear();
    slot->output_ring_used_bytes.store(0, std::memory_order_release);
  }
  slot->cancel_state.request_stop();
  slot->space_cv.notify_all();
  slot->data_cv.notify_all();

  // If the turn is still waiting in the submission queue (not yet admitted),
  // remove it from the queue and finalize immediately so wait() never blocks
  // on busy workers. Otherwise mark the active turn cancelled in the scheduler.
  const bool cancelled_before_start = eng.scheduler->cancel_queued(slot);
  if (cancelled_before_start) {
    slot->exec_phase = SlotExecPhase::kDone;
    slot->result.finish_reason = FinishReason::kCancelled;
    slot->result.prompt_tokens = slot->session
                                     ? slot->session->prompt.token_ids.size()
                                     : slot->stateless_prompt_len;
    slot->result.resume_plan = slot->resume_plan;
    slot->set_inline_error(kStage, ErrorCode::kCancelled,
                           Retryability::kTransient,
                           "turn cancelled while waiting for a worker");
    slot->base_cache_lease = SequenceCachePool::Lease{};
    slot->result.turn_committed =
        finalize_session_slot(*slot, eng, /*should_commit=*/false)
            .turn_committed;
    slot->session.reset();
    // Atomically publish completion and release the worker's ref since the
    // slot was removed from the waiting queue and will never be admitted.
    eng.request_pool->publish_completion_and_release_ref(slot);
  } else {
    eng.scheduler->mark_active_cancelled(slot);
  }
}

// Stages zero-allocation sequence cache metadata strictly from
// backend-confirmed progress, storage generation, backing identity, and
// per-owner checkpoints. Never invents a storage generation or fabricates
// unsupported checkpoints.
void stage_batch_state_update(
    const scheduler_internal::HostScheduler& scheduler,
    std::uint32_t worker_idx, GenerationRequest::Slot& slot,
    std::span<const std::uint32_t> prompt_tokens,
    const scheduler_internal::TurnWorkerEvent& terminal_ev) {
  if (terminal_ev.final_processed_position == 0 ||
      terminal_ev.final_storage_generation == 0) {
    slot.has_staged_state = false;
    return;
  }
  const std::size_t max_toks = std::min<std::size_t>(
      static_cast<std::size_t>(terminal_ev.final_processed_position),
      slot.staged_cache_tokens.capacity());
  const std::size_t from_prompt = std::min(max_toks, prompt_tokens.size());
  const std::size_t from_gen =
      std::min(max_toks - from_prompt, slot.generated_tokens.size());
  const std::size_t total_toks = from_prompt + from_gen;
  if (total_toks == 0) {
    slot.has_staged_state = false;
    return;
  }
  if (!scheduler.copy_confirmed_state_owners(
          worker_idx, slot.staged_owners, slot.staged_checkpoints,
          &slot.staged_retained_blocks, &slot.staged_retained_groups,
          &slot.staged_retained_group_storage,
          &slot.staged_retained_group_checkpoints)) {
    slot.has_staged_state = false;
    return;
  }
  slot.staged_cache_tokens.clear();
  slot.staged_cache_tokens.insert(
      slot.staged_cache_tokens.end(), prompt_tokens.begin(),
      prompt_tokens.begin() + static_cast<std::ptrdiff_t>(from_prompt));
  if (from_gen > 0) {
    slot.staged_cache_tokens.insert(
        slot.staged_cache_tokens.end(), slot.generated_tokens.begin(),
        slot.generated_tokens.begin() + static_cast<std::ptrdiff_t>(from_gen));
  }
  slot.staged_processed_tokens = static_cast<std::uint64_t>(total_toks);
  slot.staged_has_next_token_logits = terminal_ev.final_has_next_token_logits;
  slot.staged_retained_logits_slot = terminal_ev.final_retained_logits_slot;
  slot.staged_storage_generation = terminal_ev.final_storage_generation;
  slot.staged_backing_id = terminal_ev.final_backing_id;
  slot.staged_matches_prompt_prefix = true;
  slot.has_staged_state = true;
}

std::shared_ptr<GenerationRequest::EngineOwner> make_engine_owner(
    const std::shared_ptr<InferenceEngine::State>& eng) noexcept {
  return std::shared_ptr<GenerationRequest::EngineOwner>(
      eng, static_cast<GenerationRequest::EngineOwner*>(eng.get()));
}

}  // namespace

void InferenceEngine::State::enqueue_slot(GenerationRequest::Slot* slot) {
  slot->exec_phase = SlotExecPhase::kQueued;
  const std::span<const std::uint32_t> prompt_tokens =
      slot->session
          ? std::span<const std::uint32_t>(slot->session->prompt.token_ids)
          : std::span<const std::uint32_t>(slot->stateless_prompt_tokens.data(),
                                           slot->stateless_prompt_len);
  scheduler->enqueue(scheduler_internal::QueuedTurnInput{
      .slot_cookie = slot,
      .slot_index = slot->index,
      .prompt_tokens = prompt_tokens,
      .max_output_tokens = slot->max_output_tokens,
      .private_cache_candidate_id = slot->private_cache_candidate_id,
      .private_known_match = slot->private_known_match,
      .shared_prefix_scope = slot->shared_prefix_scope_view,
      .known_branch_point = slot->known_branch_point,
      .sampling_policy = slot->sampling_policy,
      .resume_plan_out = &slot->resume_plan,
      .base_cache_lease_out = &slot->base_cache_lease,
      .output_ring_used = &slot->output_ring_used_bytes,
      .output_ring_capacity = slot->output_ring.limit()});
}

// --- Persistent Worker Loop ------------------------------------------------

void InferenceEngine::State::worker_loop(std::uint32_t worker_idx) {
#ifdef METALLM_DIAGNOSTICS
  // Touch diagnostic thread-local state once at worker startup (engine init)
  // so dyld does not lazily allocate the diagnostic TLS block during the first
  // steady-state measurement window.
  (void)diag::current_context();
#endif
  {
    const std::scoped_lock lock(startup_mutex);
    ++workers_started;
  }
  ready_cv.notify_one();
  auto& wr = worker_resources[worker_idx];
  const bool batch_mode = scheduler->uses_batch_executor();

  for (;;) {
    void* slot_cookie = nullptr;
    const bool got_work =
        batch_mode
            ? scheduler->wait_for_assigned_turn(worker_idx, slot_cookie)
            : scheduler->wait_for_turn_executor_work(worker_idx, slot_cookie);
    if (!got_work) {
      return;
    }
    auto* slot = static_cast<GenerationRequest::Slot*>(slot_cookie);
    if (slot == nullptr) {
      scheduler->release_turn(worker_idx);
      continue;
    }
    slot->exec_phase = SlotExecPhase::kRunning;

    runtime::PreparedModel::ActiveUse prepared_active_use;
    if (!batch_mode && prepared_model != nullptr) {
      prepared_active_use = prepared_model->acquire_active_use();
    }

    auto finish_worker_accounting = [&](bool committed_to_cache,
                                        bool committed_retained_logits) {
      // Clear slot->session and release active turn capacity BEFORE publishing
      // completion while the caller's GenerationRequest still pins
      // InferenceEngine::State, guaranteeing no self-join and immediate
      // single-slot reuse after wait() + handle release.
      slot->base_cache_lease = SequenceCachePool::Lease{};
      slot->session.reset();
      prepared_active_use.release();
      slot->exec_phase = SlotExecPhase::kDone;
      scheduler->release_turn(worker_idx, committed_to_cache,
                              committed_retained_logits);
      request_pool->publish_completion_and_release_ref(slot);
    };

#ifdef METALLM_DIAGNOSTICS
    METALLM_DIAG_ATTACH(slot->diag_ctx);
#endif
    METALLM_DIAG_PHASE(kSchedule);
    const TurnCancellation cancel(&slot->cancel_state);
    const std::span<const std::uint32_t> prompt_tokens =
        slot->session
            ? std::span<const std::uint32_t>(slot->session->prompt.token_ids)
            : std::span<const std::uint32_t>(
                  slot->stateless_prompt_tokens.data(),
                  slot->stateless_prompt_len);

    const tokenizer::DecodeStreamOptions dec_opts{
        .skip_special_tokens = slot->skip_special_tokens,
        .stop_strings = std::span<const std::string_view>(
            slot->stop_string_views.data(), slot->active_stop_strings),
        .incomplete_tail_policy = tokenizer::InvalidUtf8Policy::kReplace};
    if (auto ok = wr.decoder->reset(dec_opts); !ok) {
      if (batch_mode) {
        scheduler->mark_worker_init_failed(worker_idx);
      }
      slot->set_inline_error(ok.error().stage, ok.error().code,
                             ok.error().retryability, ok.error().detail);
      slot->result.finish_reason = FinishReason::kError;
      slot->result.prompt_tokens = prompt_tokens.size();
      slot->result.resume_plan = slot->resume_plan;
      slot->base_cache_lease = SequenceCachePool::Lease{};
      slot->result.turn_committed =
          finalize_session_slot(*slot, *this, /*should_commit=*/false)
              .turn_committed;
      finish_worker_accounting(/*committed_to_cache=*/false,
                               /*committed_retained_logits=*/false);
      continue;
    }

    LiveTurnSink sink(*slot, *wr.decoder, wr.chunk_buf, cancel);
    Result<void> exec_status;

    if (!batch_mode) {
      const TurnExecutionInput exec_input{
          .model = &model,
          .tokenizer = tokenizer,
          .prepared_model = prepared_model,
          .prompt_tokens = prompt_tokens,
          .resume_plan = slot->resume_plan,
          .base_cache = slot->base_cache_lease
                            ? &slot->base_cache_lease.handle()
                            : nullptr,
          .max_output_tokens = slot->max_output_tokens,
          .stop_token_ids = slot->stop_token_ids};
      METALLM_DIAG_PHASE(kPrefill);
      exec_status = executor->run_turn(exec_input, sink, cancel);
    } else {
      // BatchExecutor mode: coordinator drives prefill/projection/decode
      // submissions while this worker owns TurnExecutionSink, decoding, stop
      // checks, bounded output delivery, and commit/rollback.
      const bool ready = scheduler->mark_worker_ready(worker_idx);
      scheduler_internal::TurnWorkerEvent terminal_ev{};
      bool saw_terminal = false;
      if (ready) {
        for (;;) {
          scheduler_internal::TurnWorkerEvent ev{};
          scheduler->wait_for_turn_event(worker_idx, ev);
          if (ev.prefill_complete) {
            METALLM_DIAG_PHASE(kPrefill);
            sink.on_prefill_complete(ev.prefill_position);
          }
          if (ev.token_ready) {
            METALLM_DIAG_PHASE(kDecode);
            const bool cont =
                sink.on_token(ev.token_id, ev.token_processed_into_state);
            scheduler->ack_token(worker_idx, cont, ev.token_id);
          }
          if (ev.terminal) {
            terminal_ev = ev;
            saw_terminal = true;
            break;
          }
        }
      } else {
        terminal_ev.terminal = true;
        terminal_ev.cancelled = true;
        saw_terminal = true;
      }

      if (saw_terminal) {
        if (terminal_ev.cancelled) {
          slot->set_inline_error(kStage, ErrorCode::kCancelled,
                                 Retryability::kTransient,
                                 "generation turn cancelled");
        } else if (terminal_ev.failed) {
          slot->set_inline_error(kStage, terminal_ev.error_code,
                                 terminal_ev.error_retryability,
                                 terminal_ev.error_detail());
          exec_status = internal::fail_static(kStage, terminal_ev.error_code,
                                              "batch execution failed",
                                              terminal_ev.error_retryability);
        } else if (slot->session && terminal_ev.final_processed_position > 0) {
          stage_batch_state_update(*scheduler, worker_idx, *slot, prompt_tokens,
                                   terminal_ev);
        }
      }
    }

    // Release base cache lease BEFORE finalizing session state so the
    // session's own superseded private cache slot is unpinned for
    // zero-allocation in-place reuse.
    slot->base_cache_lease = SequenceCachePool::Lease{};

    {
      METALLM_DIAG_PHASE(kDecode);
      sink.finalize(exec_status, prompt_tokens.size());
    }

    const bool should_commit =
        slot->result.finish_reason == FinishReason::kEosToken ||
        slot->result.finish_reason == FinishReason::kStopString ||
        slot->result.finish_reason == FinishReason::kTokenLimit;
    const SessionFinalizeOutcome fin =
        finalize_session_slot(*slot, *this, should_commit);
    slot->result.turn_committed = fin.turn_committed;

    finish_worker_accounting(fin.cache_stored, fin.retained_logits_stored);
  }
}

// --- GenerationRequest -----------------------------------------------------

GenerationRequest::GenerationRequest(std::shared_ptr<EngineOwner> engine,
                                     Slot* slot) noexcept
    : engine_(std::move(engine)), slot_(slot) {}

GenerationRequest::GenerationRequest(GenerationRequest&& other) noexcept
    : engine_(std::move(other.engine_)),
      slot_(std::exchange(other.slot_, nullptr)) {}

GenerationRequest& GenerationRequest::operator=(
    GenerationRequest&& other) noexcept {
  if (this != &other) {
    release();
    engine_ = std::move(other.engine_);
    slot_ = std::exchange(other.slot_, nullptr);
  }
  return *this;
}

GenerationRequest::~GenerationRequest() {
  METALLM_DIAG_PHASE(kOutputRelease);
  release();
}

void GenerationRequest::release() noexcept {
  if (slot_ != nullptr) {
    try {
      bool active = false;
      {
        const std::scoped_lock lock(slot_->mutex);
        active = !slot_->finished;
      }
      if (active) {
        cancel();
        // Wait until the worker (or queued cancel) has finished touching
        // `slot_` and cleared `slot_->session` BEFORE dropping `engine_`.
        std::unique_lock lock(slot_->mutex);
        slot_->data_cv.wait(lock, [&] { return slot_->finished; });
      }
    } catch (...) {
      std::terminate();
    }
    engine_->state->request_pool->release_ref(slot_);
    slot_ = nullptr;
    engine_.reset();
  }
}

std::optional<std::size_t> GenerationRequest::next_output(std::span<char> dst) {
  METALLM_DIAG_PHASE(kOutputRead);
  if (slot_ == nullptr || dst.empty()) {
    return std::nullopt;
  }
  std::size_t n = 0;
  {
    std::unique_lock lock(slot_->mutex);
    slot_->data_cv.wait(lock, [&] {
      return !slot_->output_ring.empty() || slot_->finished ||
             slot_->stream_discarded;
    });
    if (slot_->output_ring.empty()) {
      return std::nullopt;
    }
    n = slot_->output_ring.read(dst);
    slot_->output_ring_used_bytes.store(slot_->output_ring.size(),
                                        std::memory_order_release);
  }
  slot_->space_cv.notify_all();
  return n;
}

void GenerationRequest::cancel() {
  if (slot_ == nullptr || !engine_) {
    return;
  }
  cancel_slot(*engine_->state, slot_);
}

const GenerationResult& GenerationRequest::wait() {
  std::unique_lock lock(slot_->mutex);
  if (!slot_->finished) {
    // Discard unread ring bytes so a producer blocked on backpressure cannot
    // deadlock when the caller skips reading output.
    slot_->stream_discarded = true;
    slot_->output_ring.clear();
    slot_->output_ring_used_bytes.store(0, std::memory_order_release);
    lock.unlock();
    slot_->space_cv.notify_all();
    slot_->data_cv.notify_all();
    lock.lock();
  }
  slot_->data_cv.wait(lock, [&] { return slot_->finished; });
  return slot_->result;
}

std::size_t GenerationRequest::queued_output_bytes() const {
  if (slot_ == nullptr) return 0;
  const std::scoped_lock lock(slot_->mutex);
  return slot_->output_ring.size();
}

bool GenerationRequest::done() const {
  if (slot_ == nullptr) return true;
  const std::scoped_lock lock(slot_->mutex);
  return slot_->finished;
}

// --- Session ---------------------------------------------------------------

Session::Session(std::shared_ptr<State> state) : state_(std::move(state)) {}

Session::~Session() {
  try {
    close();
  } catch (...) {
    std::terminate();
  }
}

Result<GenerationRequest> Session::submit(tokenizer::PromptMessage user_message,
                                          GenerationOptions options) {
#ifdef METALLM_DIAGNOSTICS
  const std::uint32_t diag_req_id = diag::allocate_request_id();
  METALLM_DIAG_REQUEST(diag_req_id, kSubmit);
#endif
  auto& session = state_;
  auto& engine = *session->engine;
  const auto& spec = engine.storage_spec;

  // Validate per-turn option bounds before acquiring pool resources.
  auto resolved_sampling = resolve_sampling_policy(
      options.sampling, engine.model.generation_defaults, 0ULL);
  if (!resolved_sampling) {
    return std::unexpected(resolved_sampling.error());
  }
  if (options.max_output_tokens > spec.max_output_tokens) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "max_output_tokens exceeds engine preallocated bound");
  }
  if (options.stop_strings.size() > spec.max_stop_strings) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "stop_strings count exceeds engine bound");
  }
  for (const std::string_view s : options.stop_strings) {
    if (s.size() > spec.max_stop_string_bytes) {
      return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                   "stop string length exceeds engine bound");
    }
  }

  // Compute worst-case assistant reply text bytes to reserve commit capacity
  // during admission so an admitted turn cannot fail at commit after streaming
  // because of predictable history capacity constraints.
  const std::uint64_t per_token_text_bound =
      engine.tokenizer->max_decoded_bytes_per_token(
          options.skip_special_tokens);
  const std::uint64_t raw_reply_bound =
      internal::checked_mul(
          static_cast<std::uint64_t>(options.max_output_tokens),
          per_token_text_bound)
          .value_or(spec.max_output_text_bytes);
  const std::size_t reserved_reply_bytes = static_cast<std::size_t>(
      std::min<std::uint64_t>(spec.max_output_text_bytes, raw_reply_bound));

  std::uint64_t private_cache_id = 0;
  bool private_matches_prefix = false;
  std::string_view shared_scope;
  std::size_t max_queue_bytes = 64U << 10U;
  GenerationRequest::Slot* slot = nullptr;

  {
    const std::scoped_lock lock(session->mutex);
    if (session->closed) {
      return internal::fail_static(kStage, ErrorCode::kInvalidArgument,
                                   "cannot submit turn to a closed session");
    }
    if (session->active_slot != nullptr) {
      return internal::fail_static(kStage, ErrorCode::kBusy,
                                   "session already has an outstanding turn",
                                   Retryability::kTransient);
    }
    if (session->committed_messages.size() + 2 >
        session->max_history_messages) {
      return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                   "session committed message limit exceeded");
    }
    max_queue_bytes = session->max_output_queue_bytes;
    slot = engine.request_pool->acquire(max_queue_bytes);
    if (slot == nullptr) {
      return internal::fail_static(
          kStage, ErrorCode::kBusy,
          "all engine request slots are in use or retained by callers",
          Retryability::kTransient);
    }

    // Stage incoming user message in the flat arena (O(1) rollback on error).
    session->staged_text_mark = session->history_text_used;
    session->staged_tc_mark = session->committed_tool_calls.size();
    auto staged = session->stage_message_locked(user_message);
    if (!staged) {
      session->history_text_used = session->staged_text_mark;
      session->committed_tool_calls.resize(session->staged_tc_mark);
      engine.request_pool->release_ref(slot);
      engine.request_pool->release_ref(slot);
      return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                   "session history text arena exhausted");
    }
    // Verify remaining history arena capacity fits the worst-case reply bytes
    // before admitting execution.
    const std::size_t remaining_text =
        session->history_text_arena.size() - session->history_text_used;
    if (reserved_reply_bytes > remaining_text) {
      session->history_text_used = session->staged_text_mark;
      session->committed_tool_calls.resize(session->staged_tc_mark);
      engine.request_pool->release_ref(slot);
      engine.request_pool->release_ref(slot);
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "session history text arena lacks commit capacity for "
          "max_output_tokens");
    }
    session->staged_user_msg = *staged;
    session->has_staged_turn = true;
    session->active_slot = slot;
    private_cache_id = session->cache_handle_id;
    private_matches_prefix = session->cache_handle_matches_committed_prefix;
    shared_scope = session->shared_prefix_scope;
  }

  // Ownership of caller ref + worker ref until enqueued.
  auto abort_before_enqueue = [&]() {
    {
      const std::scoped_lock lock(session->mutex);
      session->rollback_staged_locked();
      if (session->active_slot == slot) {
        session->active_slot = nullptr;
      }
    }
    slot->base_cache_lease = SequenceCachePool::Lease{};
    engine.request_pool->release_ref(slot);
    engine.request_pool->release_ref(slot);
  };

  auto scratch_lease = engine.scratch_pool.acquire();
  if (!scratch_lease) {
    abort_before_enqueue();
    return std::unexpected(scratch_lease.error());
  }

  {
    METALLM_DIAG_PHASE(kFormatAndEncode);
    const std::size_t max_tokens =
        static_cast<std::size_t>(engine.max_context_tokens);
    const std::size_t max_segments = session->max_history_messages * 2 + 8;

    auto ok = tokenizer::detail::PromptAppend::prepare_and_exchange_in_place(
        *engine.tokenizer, session->prompt, session->committed_messages,
        std::span(&session->staged_user_msg, 1), session->prompt_options,
        **scratch_lease,
        tokenizer::detail::PromptCapacityBounds{.max_tokens = max_tokens,
                                                .max_segments = max_segments},
        session->undo, &session->mutex, &session->has_active_undo);
    if (!ok) {
      abort_before_enqueue();
      return std::unexpected(ok.error());
    }
  }

  const auto& prompt_ids = session->prompt.token_ids;
  if (auto ok = check_context_admission(
          {.prompt_tokens = prompt_ids.size(),
           .max_output_tokens = options.max_output_tokens,
           .max_context_tokens = std::min(engine.max_context_tokens,
                                          engine.max_active_sequence_tokens)});
      !ok) {
    abort_before_enqueue();
    return std::unexpected(ok.error());
  }

  // Defer cache lookup and pinning until admission so waiting turns never hold
  // cache pins or worker capacity and always observe live cache state when
  // admitted.
  slot->resume_plan = ResumePlan{};
  slot->resume_plan.replay_tokens = prompt_ids.size();
  slot->resume_plan.full_recompute = true;
  slot->private_cache_candidate_id = private_cache_id;
  slot->private_known_match =
      (private_cache_id != 0 && private_matches_prefix)
          ? std::optional<std::size_t>(session->prompt.reused_prefix_tokens)
          : std::nullopt;
  slot->shared_prefix_scope_view = shared_scope;

  METALLM_DIAG_PHASE(kSchedule);
  if (!collect_stop_tokens_into(*engine.tokenizer, options.extra_stop_token_ids,
                                slot->stop_token_ids, spec.max_stop_tokens)) {
    abort_before_enqueue();
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "stop token count exceeds engine bound");
  }
  slot->active_stop_strings = 0;
  slot->stop_string_views.clear();
  for (const std::string_view s : options.stop_strings) {
    if (s.empty()) continue;
    auto& dst = slot->stop_strings[slot->active_stop_strings++];
    dst.assign(s.data(), s.size());
    slot->stop_string_views.emplace_back(dst.data(), dst.size());
  }
  slot->max_output_tokens = options.max_output_tokens;
  slot->effective_max_output_text_bytes = reserved_reply_bytes;
  slot->skip_special_tokens = options.skip_special_tokens;
  slot->known_branch_point = options.known_branch_point;
  slot->sampling_policy = *resolved_sampling;
  slot->session = session;
#ifdef METALLM_DIAGNOSTICS
  slot->diag_ctx = diag::current_context();
#endif

  // Return request holding the caller's ref + engine ownership; enqueue slot
  // holding worker's ref.
  GenerationRequest request(make_engine_owner(session->engine), slot);
  engine.enqueue_slot(slot);
  return request;
}

void Session::close() {
  if (!state_) {
    return;
  }
  GenerationRequest::Slot* active = nullptr;
  std::shared_ptr<InferenceEngine::State> eng;
  bool release_slot = false;
  {
    const std::scoped_lock lock(state_->mutex);
    state_->closed = true;
    if (state_->backing_claim.release_open_slot_flag()) {
      release_slot = true;
      eng = state_->engine;
    }
    active = state_->active_slot;
    if (active != nullptr) {
      // Pin a temporary ref so `active` cannot be recycled while cancelling
      // outside `state_->mutex`.
      active->refs.fetch_add(1, std::memory_order_acq_rel);
      eng = state_->engine;
    }
    state_->cache_handle_id = 0;
    state_->cache_handle_matches_committed_prefix = false;
  }
  if (active != nullptr && eng) {
    cancel_slot(*eng, active);
    eng->request_pool->release_ref(active);
  }
  if (release_slot && eng) {
    eng->release_open_session_slot();
  }
}

Result<std::size_t> Session::messages(
    std::span<tokenizer::PromptMessage> out_messages) const {
  const std::scoped_lock lock(state_->mutex);
  const std::size_t count = state_->committed_messages.size();
  if (count > out_messages.size()) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "committed session messages exceed caller buffer capacity");
  }
  for (std::size_t i = 0; i < count; ++i) {
    out_messages[i] = state_->committed_messages[i];
  }
  return count;
}

std::size_t Session::message_count() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->committed_messages.size();
}

Result<std::size_t> Session::committed_tokens(
    std::span<std::uint32_t> out_tokens) const {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->has_active_undo) {
    const std::size_t count = state_->prompt.token_ids.size();
    if (count > out_tokens.size()) {
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "committed session tokens exceed caller buffer capacity");
    }
    if (count > 0) {
      std::memcpy(out_tokens.data(), state_->prompt.token_ids.data(),
                  count * sizeof(std::uint32_t));
    }
    return count;
  }
  const std::size_t prefix_len = state_->undo.keep_tokens;
  const std::size_t tail_len = state_->undo.displaced_tokens.size();
  const std::size_t total = prefix_len + tail_len;
  if (total > out_tokens.size()) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "committed session tokens exceed caller buffer capacity");
  }
  if (prefix_len > 0) {
    std::memcpy(out_tokens.data(), state_->prompt.token_ids.data(),
                prefix_len * sizeof(std::uint32_t));
  }
  if (tail_len > 0) {
    std::memcpy(out_tokens.data() + prefix_len,
                state_->undo.displaced_tokens.data(),
                tail_len * sizeof(std::uint32_t));
  }
  return total;
}

std::size_t Session::committed_token_count() const {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->has_active_undo) {
    return state_->prompt.token_ids.size();
  }
  return state_->undo.keep_tokens + state_->undo.displaced_tokens.size();
}

std::optional<std::uint64_t> Session::cache_handle_id() const {
  const std::scoped_lock lock(state_->mutex);
  if (state_->cache_handle_id == 0) {
    return std::nullopt;
  }
  return state_->cache_handle_id;
}

const SessionStorageRequirements& Session::storage_requirements() const {
  return state_->storage_requirements;
}

bool Session::has_active_turn() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->active_slot != nullptr;
}

bool Session::is_closed() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->closed;
}

// --- InferenceEngine -------------------------------------------------------

InferenceEngine::InferenceEngine(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

InferenceEngine::~InferenceEngine() = default;

Result<std::shared_ptr<InferenceEngine>> InferenceEngine::create(
    EngineConfig config) {
  if (!config.tokenizer) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "InferenceEngine requires a non-null tokenizer");
  }
  if (config.executor && config.batch_executor) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "InferenceEngine accepts either executor or batch_executor, not both");
  }
  if (config.prepared_model && config.load_plan.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "InferenceEngine accepts either prepared_model or load_plan, not both");
  }

  const runtime::LoadPlan* planned_load =
      config.prepared_model
          ? &config.prepared_model->plan()
          : (config.load_plan.has_value() ? &*config.load_plan : nullptr);
  const HostStorageSpec* planned_host =
      planned_load ? &planned_load->host_storage_spec() : nullptr;

  if (planned_load != nullptr) {
    if (!(planned_load->artifact() == config.model.artifact.manifest.id) ||
        !(planned_load->selection() == config.model.selection)) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "prepared_model does not match engine model artifact or selection");
    }
  }

  const std::uint32_t eff_workers = config.worker_limit.value_or(
      planned_host != nullptr ? planned_host->worker_limit : 1U);
  if (eff_workers == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "worker_limit must be at least 1");
  }
  if (planned_host != nullptr && eff_workers > planned_host->worker_limit) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "worker_limit exceeds prepared plan reservation");
  }

  const std::size_t eff_queue_bytes = config.max_output_queue_bytes.value_or(
      planned_host != nullptr ? planned_host->max_output_queue_bytes
                              : (64U << 10U));
  if (eff_queue_bytes == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "max_output_queue_bytes must be at least 1");
  }
  if (planned_host != nullptr &&
      eff_queue_bytes > planned_host->max_output_queue_bytes) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "max_output_queue_bytes exceeds prepared plan reservation");
  }

  const std::uint64_t eff_context =
      (config.max_context_tokens.has_value() && *config.max_context_tokens != 0)
          ? *config.max_context_tokens
          : (planned_host != nullptr ? planned_host->max_context_tokens
                                     : config.model.max_context);
  if (eff_context == 0 || eff_context > config.model.max_context) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "max_context_tokens must fit model limits");
  }
  if (planned_host != nullptr &&
      eff_context > planned_host->max_context_tokens) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "max_context_tokens exceeds prepared plan reservation");
  }

  const std::size_t scratch_slots =
      (config.scratch_pool_size.has_value() && *config.scratch_pool_size != 0)
          ? *config.scratch_pool_size
          : (planned_host != nullptr
                 ? std::min<std::size_t>(planned_host->scratch_pool_size,
                                         eff_workers)
                 : static_cast<std::size_t>(eff_workers));
  if (scratch_slots > eff_workers) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "encode slots must fit the worker limit");
  }
  if (planned_host != nullptr &&
      scratch_slots > planned_host->scratch_pool_size) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "scratch_pool_size exceeds prepared plan reservation");
  }

  const std::size_t max_in_flight =
      (config.max_in_flight_requests.has_value() &&
       *config.max_in_flight_requests != 0)
          ? *config.max_in_flight_requests
          : (planned_host != nullptr
                 ? planned_host->max_in_flight_requests
                 : std::max<std::size_t>(
                       static_cast<std::size_t>(eff_workers) * 2U, 4U));
  if (max_in_flight < eff_workers) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "max_in_flight_requests must be >= worker_limit");
  }
  if (planned_host != nullptr &&
      max_in_flight > planned_host->max_in_flight_requests) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "max_in_flight_requests exceeds prepared plan reservation");
  }

  const std::uint32_t raw_max_output =
      (config.max_output_tokens.has_value() && *config.max_output_tokens != 0)
          ? *config.max_output_tokens
          : (planned_host != nullptr ? planned_host->max_output_tokens : 4096U);
  const std::uint32_t eff_max_output = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(raw_max_output, eff_context));
  if (planned_host != nullptr &&
      eff_max_output > planned_host->max_output_tokens) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "max_output_tokens exceeds prepared plan reservation");
  }

  const std::size_t eff_max_text_bytes =
      (config.max_output_text_bytes.has_value() &&
       *config.max_output_text_bytes != 0)
          ? *config.max_output_text_bytes
          : (planned_host != nullptr
                 ? planned_host->max_output_text_bytes
                 : derive_output_text_bytes(DefaultOutputTextSizing{
                       .max_output_queue_bytes = eff_queue_bytes,
                       .max_output_tokens = eff_max_output}));
  if (planned_host != nullptr &&
      eff_max_text_bytes > planned_host->max_output_text_bytes) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "max_output_text_bytes exceeds prepared plan reservation");
  }

  const std::size_t cache_cap =
      config.cache_pool
          ? config.cache_pool->capacity()
          : config.max_cache_entries.value_or(
                planned_host != nullptr ? planned_host->max_cache_entries
                                        : 64U);
  if (planned_host != nullptr && cache_cap > planned_host->max_cache_entries) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "sequence cache capacity exceeds prepared plan reservation");
  }

  const std::size_t eff_stop_strings = std::max<std::size_t>(
      1, config.max_stop_strings.value_or(
             planned_host != nullptr ? planned_host->max_stop_strings : 16U));
  const std::size_t eff_stop_string_bytes = std::max<std::size_t>(
      16, config.max_stop_string_bytes.value_or(
              planned_host != nullptr ? planned_host->max_stop_string_bytes
                                      : 256U));
  const std::size_t eff_stop_tokens = std::max<std::size_t>(
      config.tokenizer->eos_tokens().size() + 8,
      config.max_stop_tokens.value_or(
          planned_host != nullptr ? planned_host->max_stop_tokens : 64U));
  if (planned_host != nullptr &&
      (eff_stop_strings > planned_host->max_stop_strings ||
       eff_stop_string_bytes > planned_host->max_stop_string_bytes ||
       eff_stop_tokens > planned_host->max_stop_tokens)) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "stop configuration exceeds prepared plan "
                          "reservation");
  }

  const tokenizer::TokenizerResourceRequirements tok_res =
      config.tokenizer->resources();
  if (planned_host != nullptr) {
    const auto& planned_tok = planned_host->tokenizer_resources;
    if (tok_res.resident_mapped_bytes > planned_tok.resident_mapped_bytes ||
        tok_res.runtime_binding_bytes > planned_tok.runtime_binding_bytes ||
        tok_res.scratch_bytes_per_encode >
            planned_tok.scratch_bytes_per_encode ||
        tok_res.decoder_bytes_per_stream >
            planned_tok.decoder_bytes_per_stream) {
      return internal::fail(
          kStage, ErrorCode::kLimitExceeded,
          "tokenizer resource requirements exceed prepared plan reservation");
    }
  }

  const std::size_t scratch_budget =
      tok_res.scratch_bytes_per_encode > 0
          ? static_cast<std::size_t>(tok_res.scratch_bytes_per_encode)
          : tokenizer::EncodingScratch::kDefaultMaxScratchBytes;

  const std::uint32_t eff_batch_tokens =
      (config.max_batch_tokens.has_value() && *config.max_batch_tokens != 0)
          ? *config.max_batch_tokens
          : (planned_host != nullptr ? planned_host->max_batch_tokens : 512U);
  if (eff_batch_tokens == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "max_batch_tokens must be at least 1");
  }
  if (planned_host != nullptr &&
      eff_batch_tokens > planned_host->max_batch_tokens) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "max_batch_tokens exceeds prepared plan reservation");
  }

  const std::uint32_t default_sub_slots =
      std::max<std::uint32_t>(4U, eff_workers * 2U);
  const std::uint32_t requested_sub_slots =
      config.batch_executor
          ? std::max<std::uint32_t>(
                1U,
                config.batch_executor->capabilities().max_in_flight_submissions)
          : 1U;
  const std::uint32_t eff_sub_slots =
      planned_host != nullptr
          ? planned_host->max_in_flight_submissions
          : std::max(default_sub_slots, requested_sub_slots);
  if (planned_host != nullptr &&
      requested_sub_slots > planned_host->max_in_flight_submissions) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "batch_executor max_in_flight_submissions exceeds prepared plan "
        "reservation");
  }

  const std::size_t eff_scratch_placements =
      planned_host != nullptr ? planned_host->max_scratch_placements : 64U;
  if (planned_load != nullptr &&
      planned_load->scratch_layout().placements.size() >
          eff_scratch_placements) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "prepared scratch layout placements exceed host lease table capacity");
  }

  const auto max_total_seq_tokens =
      internal::checked_mul(static_cast<std::uint64_t>(eff_workers),
                            eff_context)
          .value_or(eff_context);
  const bool track_idle_cache = config.max_active_sequence_tokens.has_value();
  const std::uint64_t eff_seq_tokens =
      config.max_active_sequence_tokens.value_or(max_total_seq_tokens);
  if (eff_seq_tokens == 0 || eff_seq_tokens > max_total_seq_tokens) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "max_active_sequence_tokens must be in [1, worker_limit * "
        "max_context_tokens]");
  }

  HostStorageSpec spec{
      .tokenizer_resources = tok_res,
      .worker_limit = eff_workers,
      .scratch_pool_size = scratch_slots,
      .max_in_flight_requests = max_in_flight,
      .max_context_tokens = eff_context,
      .max_output_tokens = eff_max_output,
      .max_output_text_bytes = eff_max_text_bytes,
      .max_output_queue_bytes = eff_queue_bytes,
      .max_cache_entries = cache_cap,
      .max_state_owners = count_state_owners(config.model),
      .max_checkpoints_per_owner = planned_host != nullptr
                                       ? planned_host->max_checkpoints_per_owner
                                       : 8U,
      .max_stop_strings = eff_stop_strings,
      .max_stop_string_bytes = eff_stop_string_bytes,
      .max_stop_tokens = eff_stop_tokens,
      .max_batch_tokens = eff_batch_tokens,
      .max_in_flight_submissions = eff_sub_slots,
      .max_scratch_placements = eff_scratch_placements,
      .kv_block_tokens =
          planned_host != nullptr ? planned_host->kv_block_tokens : 16U,
      .max_retained_logits_slots = planned_host != nullptr
                                       ? planned_host->max_retained_logits_slots
                                       : 0U,
      .physical_group_count =
          planned_host != nullptr
              ? std::max<std::uint32_t>(1U, planned_host->physical_group_count)
              : 4U,
      .max_gpu_checkpoint_slots = planned_host != nullptr
                                      ? planned_host->max_gpu_checkpoint_slots
                                      : 0U};
  const HostStorageRequirements reqs = compute_host_storage_requirements(spec);
  if (planned_load != nullptr &&
      reqs.total_host_bytes >
          planned_load->host_storage_requirements().total_host_bytes) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "bound host storage exceeds prepared plan host reservation");
  }

  State::EngineBinding engine_binding;
  if (config.prepared_model != nullptr) {
    if (!config.prepared_model->try_bind_engine()) {
      return internal::fail(
          kStage, ErrorCode::kBusy,
          "prepared_model is already bound to an active InferenceEngine or has "
          "live direct-runner work or leases; release them before binding",
          {}, Retryability::kTransient);
    }
    engine_binding = State::EngineBinding(config.prepared_model);
  }

  auto st = std::make_shared<State>(
      std::move(config), spec, reqs,
      State::StateInitSizing{.max_scratch_bytes = scratch_budget,
                             .max_active_sequence_tokens = eff_seq_tokens,
                             .track_idle_cache_tokens = track_idle_cache},
      std::move(engine_binding));
  return std::make_shared<InferenceEngine>(std::move(st));
}

namespace {

// Shared sizing derivation used identically by both pre-open estimation
// (`InferenceEngine::session_storage_requirements`) and session creation
// (`InferenceEngine::open_session`).
SessionStorageSpec derive_session_storage_spec(
    const InferenceEngine::State& engine, const SessionOptions& options,
    std::size_t* init_text_bytes_out = nullptr) {
  const std::size_t init_msgs = options.initial_messages.size();
  std::size_t init_text_bytes = 0;
  for (const auto& m : options.initial_messages) {
    init_text_bytes += m.content.size();
    if (m.reasoning_content) init_text_bytes += m.reasoning_content->size();
    if (m.tool_call_id) init_text_bytes += m.tool_call_id->size();
    if (m.name) init_text_bytes += m.name->size();
    for (const auto& tc : m.tool_calls) {
      init_text_bytes +=
          tc.id.size() + tc.name.size() + tc.arguments_json.size();
    }
  }
  if (init_text_bytes_out != nullptr) {
    *init_text_bytes_out = init_text_bytes;
  }
  std::size_t tool_text_bytes = 0;
  for (const auto& t : options.prompt_options.tools) {
    tool_text_bytes += t.name.size() + t.description.size() +
                       t.parameters_json.size() + t.raw_json.size();
  }
  const SessionStorageSpec* planned_sess =
      engine.prepared_model
          ? &engine.prepared_model->plan().session_storage_spec()
          : nullptr;
  const std::size_t max_msgs =
      options.max_history_messages > 0
          ? options.max_history_messages
          : (planned_sess != nullptr
                 ? planned_sess->max_history_messages
                 : std::clamp<std::size_t>(
                       static_cast<std::size_t>(engine.max_context_tokens / 4),
                       std::max<std::size_t>(init_msgs + 16, 64), 4096));
  const std::size_t default_text_bytes =
      planned_sess != nullptr
          ? planned_sess->max_history_text_bytes
          : std::max<std::size_t>(
                init_text_bytes + engine.storage_spec.max_output_text_bytes +
                    (64U << 10U),
                std::clamp<std::size_t>(
                    static_cast<std::size_t>(engine.max_context_tokens * 8),
                    64U << 10U, 8U << 20U));
  const std::size_t max_text_bytes = options.max_history_text_bytes > 0
                                         ? options.max_history_text_bytes
                                         : default_text_bytes;
  return SessionStorageSpec{
      .max_context_tokens = engine.max_context_tokens,
      .max_history_messages = max_msgs,
      .max_history_text_bytes = max_text_bytes,
      .tool_count = options.prompt_options.tools.size(),
      .retained_tool_text_bytes = tool_text_bytes,
      .shared_prefix_scope_bytes = options.shared_prefix_scope.size()};
}

}  // namespace

Result<std::shared_ptr<Session>> InferenceEngine::open_session(
    SessionOptions options) {
  const std::size_t eff_queue_bytes = options.max_output_queue_bytes.value_or(
      state_->storage_spec.max_output_queue_bytes);
  if (eff_queue_bytes == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "output queue must have nonzero capacity");
  }
  if (eff_queue_bytes > state_->storage_spec.max_output_queue_bytes) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "session max_output_queue_bytes exceeds engine preallocated bound");
  }
  std::size_t init_text_bytes = 0;
  const SessionStorageSpec session_spec =
      derive_session_storage_spec(*state_, options, &init_text_bytes);
  if (options.initial_messages.size() > session_spec.max_history_messages) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "initial_messages count exceeds session bound");
  }
  if (init_text_bytes > session_spec.max_history_text_bytes) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "initial_messages text exceeds session arena bound");
  }

  const SessionStorageRequirements session_reqs =
      compute_session_storage_requirements(session_spec);

  if (state_->prepared_model != nullptr) {
    const runtime::LoadPlan& plan = state_->prepared_model->plan();
    const SessionStorageSpec& planned_sess = plan.session_storage_spec();
    if (session_spec.max_history_messages > planned_sess.max_history_messages ||
        session_spec.max_history_text_bytes >
            planned_sess.max_history_text_bytes ||
        session_spec.tool_count > planned_sess.tool_count ||
        session_spec.retained_tool_text_bytes >
            planned_sess.retained_tool_text_bytes ||
        session_spec.shared_prefix_scope_bytes >
            planned_sess.shared_prefix_scope_bytes ||
        session_reqs.total_session_bytes >
            plan.session_storage_requirements().total_session_bytes) {
      return internal::fail(
          kStage, ErrorCode::kLimitExceeded,
          "session storage requirements exceed prepared plan reservation");
    }
  }

  // Enforce reserved_sessions logical limit and account for live physical
  // session backing (including any closed-but-retained handles) atomically
  // before allocating session storage. The RAII guard rolls back this attempt
  // if Session::State allocation, construction, or initial_messages staging
  // fails.
  SessionBackingClaim backing_claim;
  {
    const std::scoped_lock lock(state_->session_limit_mutex);
    if (state_->reserved_session_limit.has_value() &&
        state_->open_sessions >= *state_->reserved_session_limit) {
      return internal::fail(
          kStage, ErrorCode::kResourceExhausted,
          "reserved session capacity exhausted; close an existing session "
          "or acquire additional capacity",
          {}, Retryability::kTransient);
    }
    if (state_->prepared_model != nullptr) {
      const std::uint64_t next_live =
          state_->live_session_bytes + session_reqs.total_session_bytes;
      const std::uint64_t needed_extra =
          next_live > state_->pre_reserved_session_bytes
              ? (next_live - state_->pre_reserved_session_bytes)
              : 0;
      const std::uint64_t delta_charge =
          needed_extra > state_->extra_session_charged_bytes
              ? (needed_extra - state_->extra_session_charged_bytes)
              : 0;
      if (delta_charge > 0 &&
          !state_->prepared_model->try_charge_overlapping_host_bytes(
              delta_charge)) {
        return internal::fail(
            kStage, ErrorCode::kResourceExhausted,
            "overlapping session backing exceeds remaining unified "
            "reservation capacity; release retained closed sessions first",
            {}, Retryability::kTransient);
      }
      state_->extra_session_charged_bytes += delta_charge;
      state_->live_session_bytes = next_live;
    } else {
      state_->live_session_bytes += session_reqs.total_session_bytes;
    }
    ++state_->open_sessions;
    ++state_->live_session_backings;
    backing_claim =
        SessionBackingClaim(state_, session_reqs.total_session_bytes);
  }

  auto st = std::make_shared<Session::State>(state_, std::move(backing_claim),
                                             options, eff_queue_bytes,
                                             session_spec, session_reqs);
  for (const auto& m : options.initial_messages) {
    auto staged = st->stage_message_locked(m);
    if (!staged) {
      return internal::fail(kStage, ErrorCode::kLimitExceeded,
                            "initial_messages exceed session history arena");
    }
    st->committed_messages.push_back(*staged);
  }
  return std::make_shared<Session>(std::move(st));
}

Result<GenerationRequest> InferenceEngine::generate(
    std::span<const tokenizer::PromptMessage> messages,
    const tokenizer::PromptOptions& prompt_options,
    GenerationOptions gen_options, std::string_view shared_prefix_scope) {
#ifdef METALLM_DIAGNOSTICS
  const std::uint32_t diag_req_id = diag::allocate_request_id();
  METALLM_DIAG_REQUEST(diag_req_id, kSubmit);
#endif
  auto& engine = state_;
  const auto& spec = engine->storage_spec;
  auto resolved_sampling = resolve_sampling_policy(
      gen_options.sampling, engine->model.generation_defaults, 0ULL);
  if (!resolved_sampling) {
    return std::unexpected(resolved_sampling.error());
  }
  if (gen_options.max_output_tokens > spec.max_output_tokens) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "max_output_tokens exceeds engine preallocated bound");
  }
  if (gen_options.stop_strings.size() > spec.max_stop_strings) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "stop_strings count exceeds engine bound");
  }
  for (const std::string_view s : gen_options.stop_strings) {
    if (s.size() > spec.max_stop_string_bytes) {
      return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                   "stop string length exceeds engine bound");
    }
  }
  if (shared_prefix_scope.size() >
      GenerationRequest::Slot::kStatelessScopeCap) {
    return internal::fail_static(
        kStage, ErrorCode::kLimitExceeded,
        "shared_prefix_scope exceeds engine preallocated bound");
  }

  GenerationRequest::Slot* slot =
      engine->request_pool->acquire(spec.max_output_queue_bytes);
  if (slot == nullptr) {
    return internal::fail_static(
        kStage, ErrorCode::kBusy,
        "all engine request slots are in use or retained by callers",
        Retryability::kTransient);
  }

  auto abort_before_enqueue = [&]() noexcept {
    slot->stateless_prompt_len = 0;
    slot->base_cache_lease = SequenceCachePool::Lease{};
    engine->request_pool->release_ref(slot);
    engine->request_pool->release_ref(slot);
  };

  auto scratch_lease = engine->scratch_pool.acquire();
  if (!scratch_lease) {
    abort_before_enqueue();
    return std::unexpected(scratch_lease.error());
  }

  std::size_t prompt_len = 0;
  {
    METALLM_DIAG_PHASE(kFormatAndEncode);
    const std::size_t max_tokens =
        static_cast<std::size_t>(engine->max_context_tokens);
    // `stateless_prompt_tokens` is sized once at slot construction to
    // `max_context_tokens`; encode directly into its writable span without
    // clearing or zero-initializing the unused tail.
    auto encoded = engine->tokenizer->encode_prompt(
        messages, prompt_options, **scratch_lease,
        std::span<std::uint32_t>(slot->stateless_prompt_tokens.data(),
                                 max_tokens));
    if (!encoded) {
      abort_before_enqueue();
      return std::unexpected(encoded.error());
    }
    prompt_len = encoded->token_ids.size();
    slot->stateless_prompt_len = prompt_len;
  }

  if (auto ok = check_context_admission(
          {.prompt_tokens = prompt_len,
           .max_output_tokens = gen_options.max_output_tokens,
           .max_context_tokens = std::min(engine->max_context_tokens,
                                          engine->max_active_sequence_tokens)});
      !ok) {
    abort_before_enqueue();
    return std::unexpected(ok.error());
  }

  // Copy stateless sharing scope into preallocated per-slot storage so the
  // caller can safely release its input string immediately after generate()
  // returns, and defer cache lookup/pinning to admission.
  slot->resume_plan = ResumePlan{};
  slot->resume_plan.replay_tokens = prompt_len;
  slot->resume_plan.full_recompute = true;
  slot->private_cache_candidate_id = 0;
  slot->private_known_match.reset();
  slot->stateless_scope_len = shared_prefix_scope.size();
  if (slot->stateless_scope_len > 0) {
    std::memcpy(slot->stateless_scope_buf.data(), shared_prefix_scope.data(),
                slot->stateless_scope_len);
    slot->shared_prefix_scope_view = std::string_view(
        slot->stateless_scope_buf.data(), slot->stateless_scope_len);
  } else {
    slot->shared_prefix_scope_view = {};
  }

  METALLM_DIAG_PHASE(kSchedule);
  if (!collect_stop_tokens_into(*engine->tokenizer,
                                gen_options.extra_stop_token_ids,
                                slot->stop_token_ids, spec.max_stop_tokens)) {
    abort_before_enqueue();
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "stop token count exceeds engine bound");
  }
  slot->active_stop_strings = 0;
  slot->stop_string_views.clear();
  for (const std::string_view s : gen_options.stop_strings) {
    if (s.empty()) continue;
    auto& dst = slot->stop_strings[slot->active_stop_strings++];
    dst.assign(s.data(), s.size());
    slot->stop_string_views.emplace_back(dst.data(), dst.size());
  }
  slot->max_output_tokens = gen_options.max_output_tokens;
  slot->effective_max_output_text_bytes = spec.max_output_text_bytes;
  slot->skip_special_tokens = gen_options.skip_special_tokens;
  slot->known_branch_point = gen_options.known_branch_point;
  slot->sampling_policy = *resolved_sampling;
  slot->session.reset();
#ifdef METALLM_DIAGNOSTICS
  slot->diag_ctx = diag::current_context();
#endif

  GenerationRequest request(make_engine_owner(engine), slot);
  engine->enqueue_slot(slot);
  return request;
}

std::uint32_t InferenceEngine::worker_limit() const {
  return state_->worker_limit;
}

std::uint32_t InferenceEngine::active_workers() const {
  return state_->scheduler->active_workers();
}

std::uint64_t InferenceEngine::max_context_tokens() const {
  return state_->max_context_tokens;
}

std::size_t InferenceEngine::open_session_count() const {
  const std::scoped_lock lock(state_->session_limit_mutex);
  return state_->open_sessions;
}

std::optional<std::uint32_t> InferenceEngine::reserved_session_limit() const {
  return state_->reserved_session_limit;
}

const HostStorageRequirements& InferenceEngine::host_storage_requirements()
    const {
  return state_->storage_requirements;
}

SessionStorageRequirements InferenceEngine::session_storage_requirements(
    const SessionOptions& options) const {
  return compute_session_storage_requirements(
      derive_session_storage_spec(*state_, options));
}

SessionStorageRequirements
InferenceEngine::default_session_storage_requirements() const {
  return session_storage_requirements({});
}

HostStorageMetrics InferenceEngine::host_storage_metrics() const {
  HostStorageMetrics m;
  m.scratch_capacity = state_->scratch_pool.max_concurrent();
  m.scratch_in_use = m.scratch_capacity - state_->scratch_pool.available();
  {
    const std::scoped_lock lock(state_->request_pool->mutex);
    m.request_slot_capacity = state_->request_pool->slots.size();
    m.request_slots_in_use = state_->request_pool->in_use;
#ifdef METALLM_DIAGNOSTICS
    m.request_slots_peak_in_use = state_->request_pool->peak_in_use;
#endif
  }
  m.cache_capacity = state_->cache_pool->capacity();
  m.cache_live_entries = state_->cache_pool->live_count();
#ifdef METALLM_DIAGNOSTICS
  m.scratch_peak_in_use = state_->scratch_pool.peak_in_use();
  m.scratch_peak_bytes = state_->scratch_pool.peak_scratch_bytes();
  m.output_ring_peak_bytes = state_->request_pool->output_ring_peak_bytes.load(
      std::memory_order_relaxed);
  m.cache_peak_entries = state_->cache_pool->peak_live_count();
#endif
  return m;
}

const models::ResolvedModel& InferenceEngine::model() const {
  return state_->model;
}

const std::shared_ptr<const tokenizer::PreparedTokenizer>&
InferenceEngine::tokenizer() const {
  return state_->tokenizer;
}

const std::shared_ptr<SequenceCachePool>& InferenceEngine::cache_pool() const {
  return state_->cache_pool;
}

const SequenceExecutionIdentity& InferenceEngine::execution_identity() const {
  return state_->execution_identity;
}

}  // namespace metallm::inference
