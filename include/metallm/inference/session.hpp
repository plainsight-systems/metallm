#ifndef METALLM_INFERENCE_SESSION_HPP_
#define METALLM_INFERENCE_SESSION_HPP_

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/inference/host_storage.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::inference {

// ---------------------------------------------------------------------------
// Sequence state checkpoints, resume selection and cache isolation.

// Non-owning retained resumability metadata for one non-alias physical state
// owner in models::ResolvedModel::state.
struct StateOwnerCheckpoint {
  std::uint32_t state_id = 0;  // Matches models::StateSpec::id.
  // Highest token position represented in this owner's retained state.
  std::uint64_t processed_position = 0;
  // Exact saved checkpoint positions. Required for fixed-size recurrent,
  // convolutional and PLE n-gram states that cannot be arbitrarily truncated.
  // Optional for KV states (allows restoring earlier sliding-window states).
  std::span<const std::uint64_t> checkpoint_positions = {};
  // For sliding-window KV: the earliest token position whose KV entry is still
  // retained in the ring buffer (typically max(0, processed_position -
  // window)).
  std::uint64_t earliest_retained_position = 0;
};

// Pairs one explicit sparse checkpoint token position with the live physical
// fixed-state slot backing that exact position in a `kFixedCheckpointSlots`
// group. Restoration at `position` requires a matching entry; slots are never
// substituted across mismatched token positions.
struct PhysicalCheckpointSlot {
  std::uint64_t position = 0;
  std::uint32_t slot_id = 0;
  friend bool operator==(const PhysicalCheckpointSlot&,
                         const PhysicalCheckpointSlot&) = default;
};

// Retained physical pages or fixed checkpoint slots for one PhysicalStateGroup
// inside a published snapshot.
struct PhysicalGroupPages {
  std::uint32_t physical_group_id = 0;
  // Logical page index corresponding to `page_ids[0]` (0 for full history;
  // `earliest_retained_token / logical_page_tokens` for sliding window).
  std::uint64_t base_logical_page = 0;
  std::span<const std::uint32_t> page_ids = {};
  // Present for single-checkpoint kFixedCheckpointSlots snapshots when a GPU
  // checkpoint slot was captured and retained at `checkpoint_position`.
  std::optional<std::uint32_t> fixed_checkpoint_slot = std::nullopt;
  std::uint64_t checkpoint_position = 0;
  // Explicit `(position, slot_id)` pairs retained for `kFixedCheckpointSlots`
  // groups (ordered by ascending `position`). Every referenced `slot_id` is
  // retained in the pool until snapshot eviction.
  std::span<const PhysicalCheckpointSlot> checkpoint_slots = {};
};

// Non-owning sequence state snapshot supplied to `SequenceCachePool` and
// `TurnExecutionSink::on_state_update()`.
struct SequenceCacheUpdate {
  std::span<const std::uint32_t> cached_tokens = {};
  std::uint64_t processed_tokens = 0;
  bool has_next_token_logits = false;
  // Independent retained-logits slot holding next-token logits at
  // `processed_tokens` (outlives projection scratch reuse).
  std::optional<std::uint32_t> retained_logits_slot = std::nullopt;
  std::span<const StateOwnerCheckpoint> state_owners = {};
  std::uint64_t storage_generation = 0;
  // Sequence state backing reservation identity transferred on commit (0 for
  // external or unbound updates).
  std::uint64_t backing_id = 0;
  // Optional prefix block IDs for single-group callers (physical group 0).
  std::span<const std::uint32_t> retained_block_ids = {};
  // Per-physical-group retained pages and fixed checkpoint slots (supersedes
  // flat `retained_block_ids` when non-empty).
  std::span<const PhysicalGroupPages> retained_group_pages = {};
};

// Compatible execution identity binding retained sequence cache state to the
// model artifact, selected variant, tokenizer, prepared state layout, and
// prepared execution binding that produced it. Shared cache entries match only
// when execution identities are compatible. Constructed once during
// model/engine initialization.
struct SequenceExecutionIdentity {
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  std::string family;
  std::string tokenizer_derived_id;
  std::string implementation_id;
  std::uint32_t implementation_version = 0;
  std::uint64_t device_registry_id = 0;
  // Deterministic digest of the prepared `PreparedStateLayout` bound at load.
  std::uint64_t state_layout_digest = 0;
  friend bool operator==(const SequenceExecutionIdentity&,
                         const SequenceExecutionIdentity&) = default;
};

// Constructs a SequenceExecutionIdentity from existing resolved model,
// compiled tokenizer and optional prepared device model identities (binding the
// prepared state layout digest automatically).
SequenceExecutionIdentity make_execution_identity(
    const models::ResolvedModel& model,
    const tokenizer::PreparedTokenizer* tokenizer = nullptr,
    const runtime::PreparedModel* prepared_model = nullptr);

// Non-owning read-only view of retained sequence state (either session-private
// or an immutable shared prefix within an explicitly authorized scope).
// When obtained from `SequenceCachePool::Lease`, all referenced spans and
// pointers remain valid and immutable while the `Lease` is held.
// Invariants:
//  - `processed_tokens <= cached_tokens.size()`: processed execution position
//    is strictly separated from any last-sampled token ID not yet ingested.
//  - `has_next_token_logits` is true ONLY when next-token logits at
//    `processed_tokens` are confirmed AND backed by a live
//    `retained_logits_slot`. A snapshot missing `retained_logits_slot` or a
//    shorter prompt ending at `k < processed_tokens` never produces zero-replay
//    selection and restores at the latest joint position strictly `<
//    prompt_len`.
//  - Restore availability (`usable_for_resume`, `common_watermark`,
//    `continuous_min_position`, `sparse_restore`, `joint_checkpoints`) is
//    summarized ONCE at publication against the pool's `PreparedStateLayout`.
//  - `evicted == true` marks reclaimed idle state; callers must replay from
//    retained session token history without error.
struct SequenceCacheHandle {
  std::uint64_t handle_id = 0;
  // Empty means session-local private state (never shared across sessions).
  // Non-empty identifies an explicitly authorized shared prefix scope.
  std::string_view sharing_scope;
  const SequenceExecutionIdentity* execution_identity = nullptr;
  bool immutable_shared = false;
  bool evicted = false;
  std::span<const std::uint32_t> cached_tokens;
  std::uint64_t processed_tokens = 0;
  // True only when next-token logits at `processed_tokens` are also retained.
  bool has_next_token_logits = false;
  std::optional<std::uint32_t> retained_logits_slot;
  std::span<const StateOwnerCheckpoint> state_owners;
  // Published joint restore summary computed once at snapshot publication.
  bool usable_for_resume = false;
  bool sparse_restore = false;
  std::uint64_t common_watermark = 0;
  std::uint64_t continuous_min_position = 1;
  std::span<const std::uint64_t> joint_checkpoints;
  // Opaque caller/runtime payload (e.g., private device buffer token). Shared
  // immutable prefixes are never mutated in place; continuations copy-on-write
  // into a new private handle.
  std::uint64_t storage_generation = 0;
  // Sequence state backing reservation identity retained by this cache entry
  // until eviction or replacement (0 for external/unbound entries).
  std::uint64_t backing_id = 0;
  // Immutable prefix block IDs owned/retained by this snapshot (group 0).
  std::span<const std::uint32_t> retained_block_ids;
  // Per-physical-group retained pages and fixed checkpoint slots owned by this
  // snapshot until eviction.
  std::span<const PhysicalGroupPages> retained_group_pages;
};

// Result of selecting a safe execution resume position for a prompt.
struct ResumePlan {
  std::size_t common_prefix_tokens = 0;
  std::size_t resume_position = 0;
  std::size_t replay_tokens = 0;
  bool full_recompute = true;
  bool shared_prefix_hit = false;
  bool uses_retained_logits = false;
  std::optional<std::uint32_t> retained_logits_slot;
  std::uint64_t source_handle_id = 0;
  friend bool operator==(const ResumePlan&, const ResumePlan&) = default;
};

// Lightweight value-only candidate returned by
// `SequenceCachePool::select_and_pin` for fallback on capacity shortage or
// bounded queued-turn retry. Holds NO tree pointers and NO pin.
struct CacheCandidate {
  std::uint64_t handle_id = 0;
  std::size_t common_prefix_tokens = 0;
  std::size_t resume_position = 0;
  std::size_t replay_tokens = 0;
  bool shared_prefix_hit = false;
  bool uses_retained_logits = false;
  std::optional<std::uint32_t> retained_logits_slot;
  friend bool operator==(const CacheCandidate&,
                         const CacheCandidate&) = default;
};

// Thread-safe bounded pool owning snapshot generations, O(1) direct private
// handles, a mutable scoped compressed radix tree for authorized shared
// prefixes, published restore summaries, and O(1) idle LRU reclamation.
// Invariants:
//  - All slots, token runs, restore summaries, radix tree nodes, scope
//    partitions, checkpoint list nodes, and LRU links are preallocated at
//    construction (or via `reserve_storage()` during initialization).
//  - Steady-state publication, private storage, single-operation selection and
//    pinning, direct pin, and eviction perform zero heap allocations and never
//    fall back to heap growth on saturation.
//  - Stale generational handle IDs never resolve to replacement snapshots.
//  - `select_and_pin()` atomically evaluates the private handle and authorized
//    shared index, pins the winning live generation, and returns both
//    `ResumePlan` and its move-only `Lease` in one operation.
class SequenceCachePool {
 public:
  struct Config {
    std::size_t max_entries = 64;
    std::size_t max_tokens_per_entry = 4096;
    std::size_t max_state_owners = 64;
    std::size_t max_checkpoints_per_owner = 8;
    std::uint32_t kv_block_tokens = 16;
    // Optional prepared state layout compiled once at model configuration.
    // When unset, `bind_state_layout()` may bind it during initialization;
    // snapshots with empty layout use `processed_tokens` as full-history
    // watermark.
    std::optional<runtime::PreparedStateLayout> state_layout = std::nullopt;
  };

  // Move-only RAII lease pinning one live slot in the pool. Prevents eviction
  // or slot reuse until destroyed, and exposes a stable read-only
  // `SequenceCacheHandle` viewing the pinned slot's backing storage.
  class Lease {
   public:
    Lease() = default;
    Lease(Lease&&) noexcept;
    Lease& operator=(Lease&&) noexcept;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease();

    explicit operator bool() const noexcept { return handle_ != nullptr; }
    const SequenceCacheHandle& handle() const noexcept { return *handle_; }
    const SequenceCacheHandle& operator*() const noexcept { return *handle_; }
    const SequenceCacheHandle* operator->() const noexcept { return handle_; }
    std::uint64_t handle_id() const noexcept { return id_; }

   private:
    friend class SequenceCachePool;
    struct State;
    Lease(std::shared_ptr<State> pool, std::size_t slot_index,
          const SequenceCacheHandle* handle) noexcept;
    void release() noexcept;
    std::shared_ptr<State> pool_;
    std::size_t slot_index_ = 0;
    std::uint64_t id_ = 0;
    const SequenceCacheHandle* handle_ = nullptr;
  };

  struct SelectOptions {
    std::span<const std::uint32_t> prompt_tokens = {};
    const SequenceExecutionIdentity* expected_identity = nullptr;
    // Direct private session handle (0 if none).
    std::uint64_t private_handle_id = 0;
    // Exact known matching prefix length against `private_handle_id` from the
    // incremental prompt formatter (skips recomparing unchanged prefix tokens).
    // When unset, compares tokens directly.
    std::optional<std::size_t> private_known_match = std::nullopt;
    // Optional authorized shared scope (empty skips shared radix lookup).
    std::string_view sharing_scope = {};
    // When true, skips the shared radix walk even if `sharing_scope` is
    // non-empty (used on queued retries when `scope_epoch` has not changed).
    bool skip_shared_lookup = false;
    // When false, retained-logits exact hits are ineligible (for backends or
    // plans without persistent retained-logits backing) and selection backs up
    // to the latest joint restore position strictly `< prompt_len`.
    bool allow_retained_logits = true;
    // Optional caller-owned bounded candidate list filled with ranked
    // alternatives from this search (descending `resume_position`, preferring
    // private on ties) for fallback on capacity shortage or queued retries.
    std::span<CacheCandidate> out_candidates = {};
    std::size_t* out_candidate_count = nullptr;
    // Optional output receiving the scope's current mutation epoch.
    std::uint64_t* out_scope_epoch = nullptr;
    // Optional handle IDs to skip on this attempt (e.g., candidates whose
    // provisional reservation failed).
    std::span<const std::uint64_t> excluded_handle_ids = {};
  };

  struct PinnedResume {
    ResumePlan plan;
    Lease lease;
  };

  explicit SequenceCachePool(std::size_t max_entries = 64);
  explicit SequenceCachePool(Config config);

  // Pre-reserves per-slot backing storage up front (called at engine init) so
  // steady-state operations perform zero heap allocations within these bounds.
  void reserve_storage(std::size_t max_tokens_per_entry,
                       std::size_t max_state_owners,
                       std::size_t max_checkpoints_per_owner = 8,
                       std::uint32_t kv_block_tokens = 16);

  // Binds the prepared state layout (compiled at model configuration) used to
  // summarize joint restore positions once per published snapshot.
  void bind_state_layout(const runtime::PreparedStateLayout& layout);

  // Registers an immutable shared prefix explicitly bound to `identity` for an
  // explicitly authorized non-empty `sharing_scope`, summarizes joint restore
  // availability once against the bound `PreparedStateLayout`, inserts it into
  // that partition's compressed radix tree, and returns the live generational
  // handle ID (without pinning the slot). Evicts the LRU unpinned idle slot if
  // needed; returns ErrorCode::kLimitExceeded if all slots are pinned or
  // `update` exceeds reserved bounds. Performs zero heap allocations on
  // success.
  Result<std::uint64_t> publish_shared_prefix(
      std::string_view sharing_scope, const SequenceExecutionIdentity& identity,
      const SequenceCacheUpdate& update);

  // Stores or updates a private session entry (copy-on-write: never mutates
  // any shared entry or inserts into any shared radix index), summarizing joint
  // restore availability once. Returns the new live generational handle ID, or
  // std::nullopt when every slot is pinned or reserved bounds are exceeded.
  // When `replaceable_private_handle_id != 0`, prefers reusing that superseded
  // unpinned private slot before evicting another session's idle slot.
  std::optional<std::uint64_t> store_private(
      const SequenceExecutionIdentity& identity,
      const SequenceCacheUpdate& update,
      std::uint64_t replaceable_private_handle_id = 0);

  // Atomically checks liveness of `handle_id` in O(1) and pins it, returning a
  // Lease (or an empty Lease if stale, evicted, or unknown). Performs zero heap
  // allocations.
  Lease pin(std::uint64_t handle_id) const;

  // Atomically evaluates the direct private handle (using `private_known_match`
  // when supplied) and, unless a full private hit with usable logits already
  // wins, walks the authorized scope's mutable compressed radix tree once,
  // ranks usable positions (preferring private on ties), pins the winning live
  // generation, and returns both `ResumePlan` and its move-only `Lease`. A miss
  // returns `resume_position == 0`, `full_recompute == true`, and an empty
  // `Lease`. Performs zero heap allocations.
  PinnedResume select_and_pin(const SelectOptions& options) const;

  // Atomically pins one specific live generation by `handle_id` in O(1) and
  // computes its `ResumePlan` from its published restore summary (used by
  // queued retries and fallback attempts without re-walking the radix tree).
  // Returns full recompute and an empty `Lease` if stale, evicted, or
  // incompatible with `expected_identity`. Performs zero heap allocations.
  PinnedResume pin_for_resume(
      std::uint64_t handle_id, std::span<const std::uint32_t> prompt_tokens,
      const SequenceExecutionIdentity* expected_identity = nullptr,
      std::optional<std::size_t> known_match = std::nullopt) const;

  // Returns the current mutation epoch for `(expected_identity, sharing_scope)`
  // (0 if no live partition exists). Zero heap allocations.
  std::uint64_t scope_epoch(
      std::string_view sharing_scope,
      const SequenceExecutionIdentity& expected_identity) const;

  // Marks all currently unpinned idle entries as evicted and removes them from
  // their scoped radix partitions. Active pinned entries are untouched.
  std::size_t evict_idle();

  // Evicts the single least-recently-used unpinned live entry in O(1) and
  // returns its reclaimed `processed_tokens` (0 if no unpinned entries exist).
  // Performs zero heap allocations.
  std::uint64_t evict_lru_idle();

  // Total `processed_tokens` currently held by live unpinned entries (O(1)).
  std::uint64_t idle_unpinned_tokens() const;

  // Total `processed_tokens` currently held by live pinned entries (O(1),
  // counting each shared or private entry once regardless of pin count).
  std::uint64_t pinned_tokens() const;

  // Total `processed_tokens` currently held by all live entries (O(1)).
  std::uint64_t live_tokens() const;

  // Returns the current active pin count for `handle_id` in O(1) (0 if
  // unpinned, stale, or evicted). Zero heap allocations.
  std::size_t pin_count(std::uint64_t handle_id) const;

  // Marks a specific handle evicted in O(1) if not pinned and removes it from
  // its scoped radix partition, releasing any retained backing/block/logits
  // references immediately. Returns true if evicted.
  bool evict_handle(std::uint64_t handle_id);

  // True when `handle_id` is still live (not evicted) in this pool (O(1)).
  bool is_live(std::uint64_t handle_id) const;

  std::size_t live_count() const;
  // Diagnostic high-water mark; populated only when METALLM_DIAGNOSTICS is
  // enabled (0 with zero tracking overhead in Release builds).
  std::size_t peak_live_count() const;
  std::size_t capacity() const;

  struct ResourcePoolAccess;

 private:
  friend struct ResourcePoolAccess;
  std::shared_ptr<Lease::State> state_;
};

// ---------------------------------------------------------------------------
// Runtime execution handoff boundary.

struct TurnExecutionInput {
  const models::ResolvedModel* model = nullptr;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  std::span<const std::uint32_t> prompt_tokens;
  ResumePlan resume_plan;
  // Candidate retained cache handle chosen and pinned by the scheduler for the
  // duration of `TurnExecutor::run_turn()` (null on full recompute). If
  // `base_cache->immutable_shared` is true, execution must treat it as
  // read-only and produce a private continuation update.
  const SequenceCacheHandle* base_cache = nullptr;
  std::uint32_t max_output_tokens = 0;
  std::span<const std::uint32_t> stop_token_ids;
};

// Callback sink fed by a TurnExecutor as prefill and decode steps complete.
class TurnExecutionSink {
 public:
  virtual ~TurnExecutionSink() = default;

  // Reports that prefill completed through `processed_tokens`.
  virtual void on_prefill_complete(std::uint64_t processed_tokens) = 0;

  // Delivers one sampled token ID. `processed_into_state` indicates whether
  // the token has already been folded into the runtime sequence state (false
  // for a last-sampled token whose forward step has not yet executed).
  // Returns true to continue decoding, false when the turn must stop (EOS
  // token, text stop string, token limit, cancellation or error).
  virtual bool on_token(std::uint32_t token_id, bool processed_into_state) = 0;

  // Delivers the updated private sequence state snapshot produced by execution.
  // Non-owning spans in `update` need only remain valid for the duration of
  // this callback; the engine stages them into preallocated slot storage.
  virtual void on_state_update(const SequenceCacheUpdate& update) = 0;
};

// Lightweight, resettable, allocation-free cancellation token backed by a
// leased request slot's inline atomic state. Supports sustained repeated
// cancellation and slot reuse with zero heap allocations, both for polling
// (`stop_requested()`) and condition-variable waits (`wait()` / `Callback`).
class TurnCancellation {
 public:
  struct State;

  // Stack-allocated intrusive cancellation callback (zero heap allocation).
  // Destroying Callback blocks if the callback is currently executing on
  // another thread so stack captures remain safe.
  class Callback {
   public:
    using Fn = void (*)(void*) noexcept;
    Callback(const TurnCancellation& token, Fn fn, void* ctx) noexcept;
    Callback(const Callback&) = delete;
    Callback& operator=(const Callback&) = delete;
    ~Callback() noexcept;

   private:
    friend class TurnCancellation;
    friend struct State;
    struct DeferRegister {};
    Callback(const TurnCancellation& token, Fn fn, void* ctx,
             DeferRegister) noexcept;
    bool try_register() noexcept;
    bool try_unregister() noexcept;
    void wait_for_callback_done() noexcept;

    State* state_ = nullptr;
    Fn fn_ = nullptr;
    void* ctx_ = nullptr;
    Callback* next_ = nullptr;
    bool registered_ = false;
  };

  TurnCancellation() = default;
  explicit TurnCancellation(State* state) noexcept : state_(state) {}

  bool stop_possible() const noexcept { return state_ != nullptr; }
  bool stop_requested() const noexcept;

  // Blocks on `cv` under `lock` until `pred()` is true or `stop_requested()`
  // becomes true, without heap allocation.
  // Invariants:
  //  - Caller must hold `lock` on entry; `lock` is guaranteed held on return
  //    (normal return or exception).
  //  - `pred()` is only evaluated while `lock` is held.
  //  - Never invokes the wakeup callback inline while `lock` is held and never
  //    blocks awaiting an in-flight callback while `lock` is held (avoiding
  //    lock-order deadlock with concurrent cancellation).
  //  - On a normal non-cancelled wakeup, `lock` is never released during
  //    callback teardown.
  //  - Returns `pred()` evaluated under `lock`.
  template <typename Pred>
  bool wait(std::condition_variable& cv, std::unique_lock<std::mutex>& lock,
            Pred pred) const {
    if (pred()) {
      return true;
    }
    if (stop_requested() || state_ == nullptr) {
      return false;
    }
    struct WaiterCtx {
      std::mutex* mtx;
      std::condition_variable* cv;
    } ctx{lock.mutex(), &cv};

    struct WaitRegistration {
      Callback cb;
      std::unique_lock<std::mutex>* lock;
      bool* unlocked_during_teardown;
      bool registered = false;

      WaitRegistration(const TurnCancellation& tok, Callback::Fn fn,
                       void* raw_ctx, std::unique_lock<std::mutex>& lk,
                       bool* unlocked_flag) noexcept
          : cb(tok, fn, raw_ctx, Callback::DeferRegister{}),
            lock(&lk),
            unlocked_during_teardown(unlocked_flag) {
        registered = cb.try_register();
      }
      WaitRegistration(const WaitRegistration&) = delete;
      WaitRegistration& operator=(const WaitRegistration&) = delete;
      WaitRegistration(WaitRegistration&&) = delete;
      WaitRegistration& operator=(WaitRegistration&&) = delete;

      ~WaitRegistration() noexcept {
        if (!registered) {
          return;
        }
        if (cb.try_unregister()) {
          return;
        }
        // Stop was requested concurrently and the wakeup callback is running on
        // the cancelling thread (and may need `*lock->mutex()` to finish).
        // Release `*lock` while awaiting callback completion, then re-acquire.
        const bool was_locked = lock->owns_lock();
        if (was_locked) {
          *unlocked_during_teardown = true;
          lock->unlock();
        }
        cb.wait_for_callback_done();
        if (was_locked) {
          lock->lock();
        }
      }
    };

    bool pred_result = false;
    bool unlocked_during_teardown = false;
    {
      const WaitRegistration reg(
          *this,
          [](void* raw) noexcept {
            auto* w = static_cast<WaiterCtx*>(raw);
            {
              const std::scoped_lock lk(*w->mtx);
            }
            w->cv->notify_all();
          },
          &ctx, lock, &unlocked_during_teardown);
      if (!reg.registered) {
        return false;
      }
      while (!(pred_result = pred()) && !stop_requested()) {
        cv.wait(lock);
      }
    }
    return unlocked_during_teardown ? pred() : pred_result;
  }

 private:
  friend class Callback;
  State* state_ = nullptr;
};

// Runtime execution contract consumed by InferenceEngine. Production builds
// have no Metal inference kernels yet and use unavailable_turn_executor(),
// which fails honestly with ErrorCode::kUnsupported. Tests supply a
// deterministic TurnExecutor to exercise session, streaming and cache-handoff
// contracts without building a CPU inference backend.
class TurnExecutor {
 public:
  virtual ~TurnExecutor() = default;

  virtual Result<void> run_turn(const TurnExecutionInput& input,
                                TurnExecutionSink& sink,
                                const TurnCancellation& cancel) const = 0;
};

// Default production executor while ExecutionRegistry::production() is empty.
// Always returns Stage::kInference / ErrorCode::kUnsupported.
std::shared_ptr<const TurnExecutor> unavailable_turn_executor();

// ---------------------------------------------------------------------------
// Engine, sessions, stateless requests and generation results.

enum class FinishReason : std::uint8_t {
  kEosToken,
  kStopString,
  kTokenLimit,
  kCancelled,
  kError,
};

// Non-owning per-turn generation options. Spans need only remain valid until
// `Session::submit()` or `InferenceEngine::generate()` returns (copied into
// preallocated slot storage during admission).
struct GenerationOptions {
  std::uint32_t max_output_tokens = 256;
  std::span<const std::string_view> stop_strings;
  std::span<const std::uint32_t> extra_stop_token_ids;
  bool skip_special_tokens = true;
  // Optional semantic branch point inside the prompt (1 <= pos <= prompt_len)
  // at which to capture a mutable fixed-state checkpoint when the producer
  // reaches that exact processed position (within GPU checkpoint budget).
  // Periodic page-boundary snapshots are never taken.
  std::optional<std::uint64_t> known_branch_point = std::nullopt;
  // Per-request sampling overrides resolved once at admission against the
  // model's `GenerationDefaultsSpec`.
  SamplingOptions sampling{};
};

// Terminal result backed by an owning GenerationRequest lease.
// All string_view and span fields view the leased request slot's preallocated
// storage and remain valid and immutable until the owning GenerationRequest is
// destroyed (even while workers serve subsequent turns on other slots).
struct GenerationResult {
  FinishReason finish_reason = FinishReason::kError;
  bool has_error = false;
  Stage error_stage = Stage::kInference;
  ErrorCode error_code = ErrorCode::kInconsistent;
  Retryability error_retryability = Retryability::kPermanent;
  std::string_view error_detail;
  std::string_view assistant_text;
  std::span<const std::uint32_t> generated_token_ids;
  std::optional<std::string_view> matched_stop_string;
  ResumePlan resume_plan;
  std::size_t prompt_tokens = 0;
  bool turn_committed = false;
};

// Configuration passed to `InferenceEngine::open_session()` (initialization
// boundary). All referenced spans/strings are copied into the Session's
// preallocated storage before `open_session()` returns.
// When the engine is bound to a `PreparedModel`:
//  - Unset limits inherit from `prepared_model->plan().session_storage_spec()`
//    and engine `max_output_queue_bytes`.
//  - Any explicit limit, tool count/text, or sharing scope exceeding the
//    planned `session_storage_spec()` is rejected with `kLimitExceeded` before
//    allocating session storage.
//  - Logical open sessions cannot exceed `plan.settings().reserved_sessions`;
//    excess opens fail with transient `kResourceExhausted` without mutating
//    existing sessions or ledger balances.
//  - Physical session backing stays accounted for until the final owner of the
//    Session (including any in-flight turn) releases it. Closing a Session
//    frees its logical open slot while preserving its committed views; opening
//    a replacement while closed backing is still retained charges the
//    overlapping host bytes against the PreparedModel's ReservationLedger
//    before allocation (failing with transient `kResourceExhausted` under
//    tight capacity) and releases the overlapping charge as soon as live
//    backing returns within the pre-reserved session budget.
struct SessionOptions {
  tokenizer::PromptOptions prompt_options;
  // Empty (default): strictly session-local state; never shares KV/state
  // across sessions. Non-empty: explicitly authorized shared prefix scope.
  std::string_view shared_prefix_scope;
  // Positive byte limit <= engine max_output_queue_bytes. Unset inherits the
  // engine's preallocated `max_output_queue_bytes`. Four bytes accommodate any
  // single UTF-8 scalar.
  std::optional<std::size_t> max_output_queue_bytes;
  // Optional bounded committed message and text arena capacities for this
  // session. Zero inherits from `prepared_model->plan().session_storage_spec()`
  // when bound, or derives bounded defaults from engine `max_context_tokens`.
  std::size_t max_history_messages = 0;
  std::size_t max_history_text_bytes = 0;
  std::span<const tokenizer::PromptMessage> initial_messages;
};

// Configuration for `InferenceEngine::create()`.
// Invariants when `prepared_model` is non-null:
//  - Unset (`std::nullopt`) numeric bounds inherit directly from
//    `prepared_model->plan().host_storage_spec()` so planned and bound host
//    storage match byte-for-byte without manual mirroring.
//  - Explicit overrides or a caller-supplied `cache_pool` / `tokenizer` that
//    exceed `prepared_model->plan().host_storage_spec()` or
//    `host_storage_requirements().total_host_bytes` are rejected before
//    allocating engine pools.
//  - At most one live `InferenceEngine` may bind a given `PreparedModel` at a
//    time, and binding is mutually exclusive with active direct-runner work or
//    live runner leases (`HandoffRowLease` / `RetainedLogitsLease`) on the same
//    `PreparedModel` so host pools, KV cache pages, handoff rows, and retained
//    logits are never duplicated or overwritten across incompatible owners.
//    Attempting to bind while another engine or active runner use holds the
//    model fails with transient `ErrorCode::kBusy` without affecting existing
//    readers, sessions, or ledger balances; rebinding succeeds once the prior
//    owner and its live leases are released.
struct EngineConfig {
  models::ResolvedModel model;
  std::shared_ptr<const tokenizer::PreparedTokenizer> tokenizer;
  // Optional prepared device model; when provided, retained across every
  // active request until completion and authoritative for host/session bounds.
  std::shared_ptr<const runtime::PreparedModel> prepared_model;
  // Optional immutable assessed LoadPlan for host-only execution without bound
  // device buffers (mutually exclusive with `prepared_model`). Authoritative
  // for compiled phase schedules, scratch/handoff ranges, ANE chunk shape, and
  // host storage bounds.
  std::optional<runtime::LoadPlan> load_plan;
  // Unset => prepared_model->plan().max_sequences() when bound, else 1.
  std::optional<std::uint32_t> worker_limit;
  // Effective context limit; unset or 0 uses prepared plan limit or
  // `model.max_context`. Must not exceed `model.max_context` or plan limit.
  std::optional<std::uint64_t> max_context_tokens;
  // Upper bound on generated tokens per turn; unset inherits planned bound
  // (or 4096 capped to `max_context_tokens` when unbound).
  std::optional<std::uint32_t> max_output_tokens;
  // Upper bound on per-request output queue ring bytes; unset inherits planned
  // bound (or 64 KiB when unbound).
  std::optional<std::size_t> max_output_queue_bytes;
  // Preallocated request slots in the engine pool (includes in-flight and
  // caller-retained completed GenerationRequests). Unset or 0 inherits planned
  // bound when bound, else max(worker_limit * 2, 4). When non-zero, must be >=
  // worker_limit.
  std::optional<std::size_t> max_in_flight_requests;
  // Upper bound on accumulated assistant text bytes per request slot. Unset or
  // 0 inherits planned bound when bound, else derives a compact bound from
  // max_output_queue_bytes and max_output_tokens.
  std::optional<std::size_t> max_output_text_bytes;
  // Bounded per-turn stop configuration limits for preallocated slot storage.
  // Unset inherits planned bounds when bound, else 16 / 256 / 64.
  std::optional<std::size_t> max_stop_strings;
  std::optional<std::size_t> max_stop_string_bytes;
  std::optional<std::size_t> max_stop_tokens;
  // Encode slots cannot exceed worker_limit. Unset or 0 inherits planned bound
  // when bound, else uses worker_limit.
  std::optional<std::size_t> scratch_pool_size;
  // Maximum sequence cache entries when `cache_pool` is null. Unset inherits
  // planned bound when bound, else 64.
  std::optional<std::size_t> max_cache_entries;
  // Maximum input tokens combined in one Metal batch submission. Unset or 0
  // inherits prepared plan `max_batch_tokens` when bound, else 512. Must not
  // exceed the prepared plan bound when bound.
  std::optional<std::uint32_t> max_batch_tokens;
  // Optional shared sequence token budget across active admitted turns and
  // reclaimable idle cached prefixes. Unset defaults to
  // `worker_limit * max_context_tokens` (no idle prefix token pressure). When
  // set, admission reclaims idle unpinned prefixes before delaying admission
  // and applies oldest-fitting + first-claim-after-bypass scheduling.
  std::optional<std::uint64_t> max_active_sequence_tokens;
  std::shared_ptr<SequenceCachePool> cache_pool;
  // Optional whole-turn executor (mutually exclusive with `batch_executor`).
  // When both `executor` and `batch_executor` are null, defaults to
  // unavailable_turn_executor() returning honest ErrorCode::kUnsupported.
  std::shared_ptr<const TurnExecutor> executor;
  // Optional asynchronous batch-submission backend driven by the host
  // scheduler coordinator (mutually exclusive with `executor`).
  std::shared_ptr<const BatchExecutor> batch_executor;
};

class InferenceEngine;

// Move-only RAII lease on one preallocated request slot from InferenceEngine.
// Invariants:
//  - Streaming (`next_output`), cancellation (`cancel`), terminal wait
//    (`wait`), and inspection (`queued_output_bytes`, `done`) perform zero
//    metallm heap allocations and are safe to call concurrently on the same
//    live GenerationRequest from multiple threads.
//  - Retaining a completed GenerationRequest keeps its leased slot pinned so
//    the `GenerationResult` views returned by `wait()` remain valid while
//    workers serve subsequent turns on other slots (without occupying an
//    active worker).
//  - Retains the owning engine through an aliasing shared_ptr so worker
//    threads are always joined from caller teardown rather than self-joined.
//  - Unread output is bounded by the configured `max_output_queue_bytes`:
//    producers block under backpressure when full, `cancel()` discards unread
//    output and wakes waiters, and `wait()` discards unread output to prevent
//    deadlock when callers do not drain `next_output()`.
class GenerationRequest {
 public:
  GenerationRequest() = default;
  GenerationRequest(GenerationRequest&&) noexcept;
  GenerationRequest& operator=(GenerationRequest&&) noexcept;
  GenerationRequest(const GenerationRequest&) = delete;
  GenerationRequest& operator=(const GenerationRequest&) = delete;
  ~GenerationRequest();

  explicit operator bool() const noexcept { return slot_ != nullptr; }

  // Blocks until valid UTF-8 output bytes are available in the bounded output
  // ring, copies up to `dst.size()` bytes (preserving UTF-8 scalar boundaries
  // when `dst.size() >= 4`), and returns the number of bytes written. Returns
  // std::nullopt once output has ended or been cancelled/discarded.
  std::optional<std::size_t> next_output(std::span<char> dst);

  // Requests cancellation, wakes blocked waiters, and discards pending unread
  // output. Safe to call from any thread and idempotent.
  void cancel();

  // Blocks until the turn reaches its terminal state, discarding any unread
  // output ring bytes to prevent deadlock, and returns a result whose views
  // remain valid until this GenerationRequest is destroyed.
  const GenerationResult& wait();

  std::size_t queued_output_bytes() const;
  bool done() const;

  struct Slot;
  struct Pool;
  struct EngineOwner;
  GenerationRequest(std::shared_ptr<EngineOwner> engine, Slot* slot) noexcept;

 private:
  void release() noexcept;
  std::shared_ptr<EngineOwner> engine_;
  Slot* slot_ = nullptr;
};

// Stateful multi-turn conversation bound to one InferenceEngine.
// Invariants:
//  - At most one turn may be active at a time; overlapping submit() returns
//    ErrorCode::kBusy without mutating committed history.
//  - Idle sessions hold no worker slot.
//  - Admission reserves worst-case reply text commit capacity before execution
//    begins so a streamed response cannot fail at commit due to predictable
//    history capacity exhaustion.
//  - Committed messages, token segments and sequence cache references advance
//    atomically only on normal stop (kEosToken, kStopString) or kTokenLimit.
//    Rejected, cancelled or failed turns leave committed history unchanged.
//  - Committed text and tool-call storage inside a Session is append-only and
//    immutable; views returned by `messages()` remain valid across subsequent
//    turns and `close()` for as long as the `Session` remains alive.
//  - `messages()`, `message_count()`, `committed_tokens()`, and
//    `committed_token_count()` are safe to call concurrently with `submit()`,
//    completion, rollback, and `close()`, and perform zero heap allocations.
//  - `close()` cancels any active turn, rejects future submits, and drops idle
//    session cache handle references.
class Session {
 public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Submits one turn and returns a move-only GenerationRequest lease.
  // Returns ErrorCode::kBusy when another turn is active on this session or
  // all engine request slots are occupied, or ErrorCode::kLimitExceeded when
  // context, option, or reserved session history bounds (including worst-case
  // reply commit capacity) are exceeded. Performs zero metallm heap
  // allocations in steady state.
  Result<GenerationRequest> submit(tokenizer::PromptMessage user_message,
                                   GenerationOptions options = {});

  // Cancels any in-flight turn, marks the session closed so future submits are
  // rejected, and drops idle session cache references.
  void close();

  // Copies views of committed messages into caller-supplied `out_messages` and
  // returns the count written (or ErrorCode::kLimitExceeded if `out_messages`
  // is too small). Returned views point into this Session's immutable
  // committed arena and remain valid for the lifetime of this Session.
  Result<std::size_t> messages(
      std::span<tokenizer::PromptMessage> out_messages) const;
  std::size_t message_count() const;

  // Copies committed prompt token IDs into caller-supplied `out_tokens` and
  // returns the count written (or ErrorCode::kLimitExceeded if `out_tokens` is
  // too small).
  Result<std::size_t> committed_tokens(
      std::span<std::uint32_t> out_tokens) const;
  std::size_t committed_token_count() const;

  std::optional<std::uint64_t> cache_handle_id() const;
  const SessionStorageRequirements& storage_requirements() const;
  bool has_active_turn() const;
  bool is_closed() const;

  struct State;
  explicit Session(std::shared_ptr<State> state);

 private:
  std::shared_ptr<State> state_;
};

// Owns worker admission, bounded encoding scratch, sequence cache pool and
// execution handoff for one loaded model + tokenizer.
class InferenceEngine : public std::enable_shared_from_this<InferenceEngine> {
 public:
  static Result<std::shared_ptr<InferenceEngine>> create(EngineConfig config);

  ~InferenceEngine();
  InferenceEngine(const InferenceEngine&) = delete;
  InferenceEngine& operator=(const InferenceEngine&) = delete;

  Result<std::shared_ptr<Session>> open_session(SessionOptions options = {});

  // Stateless one-shot generation sharing the same admission, worker pool,
  // tokenizer and runtime handoff without retaining session state. Returns a
  // move-only GenerationRequest lease; performs zero metallm heap allocations
  // in steady state.
  Result<GenerationRequest> generate(
      std::span<const tokenizer::PromptMessage> messages,
      const tokenizer::PromptOptions& prompt_options = {},
      GenerationOptions gen_options = {},
      std::string_view shared_prefix_scope = {});

  std::uint32_t worker_limit() const;
  std::uint32_t active_workers() const;
  std::uint64_t max_context_tokens() const;
  std::size_t open_session_count() const;
  std::optional<std::uint32_t> reserved_session_limit() const;
  const HostStorageRequirements& host_storage_requirements() const;
  // Estimates the exact per-session host storage budget for `options` using
  // the same sizing logic as `open_session()` (charging retained tool
  // descriptors/strings and sharing scope once per session).
  SessionStorageRequirements session_storage_requirements(
      const SessionOptions& options = {}) const;
  SessionStorageRequirements default_session_storage_requirements() const;
  HostStorageMetrics host_storage_metrics() const;
  const models::ResolvedModel& model() const;
  const std::shared_ptr<const tokenizer::PreparedTokenizer>& tokenizer() const;
  const std::shared_ptr<SequenceCachePool>& cache_pool() const;
  const SequenceExecutionIdentity& execution_identity() const;

  struct State;
  explicit InferenceEngine(std::shared_ptr<State> state);

 private:
  std::shared_ptr<State> state_;
};

}  // namespace metallm::inference

#endif  // METALLM_INFERENCE_SESSION_HPP_
