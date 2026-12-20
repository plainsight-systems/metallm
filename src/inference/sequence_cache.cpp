#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/errors.hpp"
#include "metallm/inference/session.hpp"

namespace metallm::inference {

namespace {

constexpr Stage kStage = Stage::kInference;
constexpr std::size_t kSharingScopeCap = 128;

bool has_checkpoint(const StateOwnerCheckpoint& owner,
                    std::uint64_t pos) noexcept {
  return std::find(owner.checkpoint_positions.begin(),
                   owner.checkpoint_positions.end(),
                   pos) != owner.checkpoint_positions.end();
}

bool owner_supports_position(const models::StateSpec& spec,
                             const StateOwnerCheckpoint& owner,
                             std::uint64_t pos) noexcept {
  if (pos == 0) {
    return true;
  }
  if (pos > owner.processed_position) {
    return false;
  }
  if (std::holds_alternative<models::FullHistoryKvState>(spec.geometry) ||
      std::holds_alternative<models::CompressedHistoryState>(spec.geometry)) {
    return true;
  }
  if (const auto* win =
          std::get_if<models::SlidingWindowKvState>(&spec.geometry)) {
    if (pos == owner.processed_position || has_checkpoint(owner, pos)) {
      return true;
    }
    const std::uint64_t required_start =
        pos > win->window_tokens ? pos - win->window_tokens : 0;
    return owner.earliest_retained_position <= required_start;
  }
  if (std::holds_alternative<models::FixedTensorState>(spec.geometry)) {
    // Fixed-size recurrent, convolutional and PLE n-gram states cannot be
    // arbitrarily truncated; they may resume only at explicit checkpoints.
    return has_checkpoint(owner, pos);
  }
  return false;
}

const StateOwnerCheckpoint* find_owner_sorted(
    const std::vector<std::pair<std::uint32_t, const StateOwnerCheckpoint*>>&
        index,
    std::uint32_t state_id) noexcept {
  const auto it = std::lower_bound(
      index.begin(), index.end(), state_id,
      [](const auto& entry, std::uint32_t id) { return entry.first < id; });
  if (it == index.end() || it->first != state_id) {
    return nullptr;
  }
  return it->second;
}

void reserve_identity_strings(SequenceExecutionIdentity& id) {
  id.artifact_id.hex.reserve(128);
  id.family.reserve(64);
  id.tokenizer_derived_id.reserve(128);
  id.implementation_id.reserve(128);
  id.selection.extra_components.reserve(8);
}

bool assign_identity_in_place(SequenceExecutionIdentity& dst,
                              const SequenceExecutionIdentity& src) {
  if (src.artifact_id.hex.size() > dst.artifact_id.hex.capacity() ||
      src.family.size() > dst.family.capacity() ||
      src.tokenizer_derived_id.size() > dst.tokenizer_derived_id.capacity() ||
      src.implementation_id.size() > dst.implementation_id.capacity() ||
      src.selection.extra_components.size() >
          dst.selection.extra_components.capacity()) {
    return false;
  }
  dst.artifact_id.hex.assign(src.artifact_id.hex.data(),
                             src.artifact_id.hex.size());
  dst.selection.extra_components.assign(src.selection.extra_components.begin(),
                                        src.selection.extra_components.end());
  dst.family.assign(src.family.data(), src.family.size());
  dst.tokenizer_derived_id.assign(src.tokenizer_derived_id.data(),
                                  src.tokenizer_derived_id.size());
  dst.implementation_id.assign(src.implementation_id.data(),
                               src.implementation_id.size());
  dst.implementation_version = src.implementation_version;
  dst.device_registry_id = src.device_registry_id;
  return true;
}

}  // namespace

void ResumeWorkspace::reserve(std::size_t max_state_owners,
                              std::size_t max_checkpoints_per_owner) {
  required_specs.reserve(max_state_owners);
  owner_index.reserve(max_state_owners);
  candidates.reserve(std::max<std::size_t>(
      16,
      max_state_owners * std::max<std::size_t>(1, max_checkpoints_per_owner)));
}

SequenceExecutionIdentity make_execution_identity(
    const models::ResolvedModel& model,
    const tokenizer::PreparedTokenizer* tokenizer,
    const runtime::PreparedModel* prepared_model) {
  SequenceExecutionIdentity id{
      .artifact_id = model.artifact.manifest.id,
      .selection = model.selection,
      .family = model.family,
      .tokenizer_derived_id = tokenizer != nullptr
                                  ? std::string(tokenizer->derived_id())
                                  : std::string{},
      .implementation_id = {},
      .implementation_version = 0,
      .device_registry_id = 0};
  if (prepared_model != nullptr) {
    const auto& plan = prepared_model->plan();
    id.implementation_id = plan.implementation_id();
    id.implementation_version = plan.implementation_version();
    id.device_registry_id = plan.device_registry_id();
  }
  return id;
}

ResumePlan select_resume_position(const models::ResolvedModel& model,
                                  std::span<const std::uint32_t> prompt_tokens,
                                  const SequenceCacheHandle* cache,
                                  ResumeWorkspace& workspace) {
  METALLM_DIAG_PHASE(kCacheLookup);
  ResumePlan plan;
  plan.replay_tokens = prompt_tokens.size();
  plan.full_recompute = true;

  if (cache == nullptr || cache->evicted || cache->processed_tokens == 0 ||
      cache->cached_tokens.empty() || prompt_tokens.empty()) {
    return plan;
  }

  // Reject handles explicitly bound to an incompatible model artifact,
  // selection or family.
  if (cache->execution_identity != nullptr &&
      !cache->execution_identity->artifact_id.hex.empty()) {
    const auto& id = *cache->execution_identity;
    if (!(id.artifact_id == model.artifact.manifest.id) ||
        !(id.selection == model.selection) || id.family != model.family) {
      return plan;
    }
  }

  // Strictly bound matching prefix to processed_tokens (never treat an
  // unprocessed last-sampled token ID as cached state).
  const std::size_t usable_cached =
      static_cast<std::size_t>(std::min<std::uint64_t>(
          cache->processed_tokens, cache->cached_tokens.size()));
  const std::size_t max_cmp = std::min(prompt_tokens.size(), usable_cached);
  std::size_t common = 0;
  while (common < max_cmp &&
         prompt_tokens[common] == cache->cached_tokens[common]) {
    ++common;
  }
  plan.common_prefix_tokens = common;
  if (common == 0) {
    return plan;
  }

  // Retained next-token logits belong strictly to `cache->processed_tokens`.
  std::size_t upper = common;
  const bool logits_at_prompt_end =
      cache->has_next_token_logits &&
      static_cast<std::uint64_t>(prompt_tokens.size()) ==
          cache->processed_tokens;
  if (upper == prompt_tokens.size() && !logits_at_prompt_end) {
    upper = prompt_tokens.size() - 1;
  }
  if (upper == 0) {
    return plan;
  }

  // Collect all required non-alias state owners from the resolved model into
  // the reusable flat workspace (zero map/set/vector allocations when
  // reserved).
  auto& required_specs = workspace.required_specs;
  auto& owner_index = workspace.owner_index;
  auto& candidates = workspace.candidates;
  required_specs.clear();
  owner_index.clear();
  candidates.clear();

  for (const auto& st : model.state) {
    if (!st.alias_of_state.has_value()) {
      required_specs.push_back(&st);
    }
  }

  std::size_t chosen = 0;
  if (required_specs.empty()) {
    chosen = upper;
  } else {
    for (const auto& owner : cache->state_owners) {
      owner_index.emplace_back(owner.state_id, &owner);
    }
    std::sort(owner_index.begin(), owner_index.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Verify every required non-alias state owner is present.
    std::uint64_t min_processed = upper;
    const StateOwnerCheckpoint* first_fixed = nullptr;
    for (const auto* spec : required_specs) {
      const StateOwnerCheckpoint* owner =
          find_owner_sorted(owner_index, spec->id);
      if (owner == nullptr) {
        return plan;  // Missing state owner -> full recompute.
      }
      min_processed = std::min(min_processed, owner->processed_position);
      if (first_fixed == nullptr &&
          std::holds_alternative<models::FixedTensorState>(spec->geometry)) {
        first_fixed = owner;
      }
    }

    auto all_support = [&](std::uint64_t pos) {
      for (const auto* spec : required_specs) {
        const StateOwnerCheckpoint* owner =
            find_owner_sorted(owner_index, spec->id);
        if (owner == nullptr || !owner_supports_position(*spec, *owner, pos)) {
          return false;
        }
      }
      return true;
    };

    if (first_fixed != nullptr) {
      candidates.assign(first_fixed->checkpoint_positions.begin(),
                        first_fixed->checkpoint_positions.end());
      std::sort(candidates.begin(), candidates.end(),
                std::greater<std::uint64_t>{});
      candidates.erase(std::unique(candidates.begin(), candidates.end()),
                       candidates.end());
      for (const std::uint64_t pos : candidates) {
        if (pos > 0 && pos <= min_processed && all_support(pos)) {
          chosen = static_cast<std::size_t>(pos);
          break;
        }
      }
    } else if (min_processed > 0) {
      if (all_support(min_processed)) {
        chosen = static_cast<std::size_t>(min_processed);
      } else {
        for (const auto* spec : required_specs) {
          const StateOwnerCheckpoint* owner =
              find_owner_sorted(owner_index, spec->id);
          if (owner == nullptr) continue;
          for (const std::uint64_t cp : owner->checkpoint_positions) {
            if (cp > 0 && cp <= min_processed) {
              candidates.push_back(cp);
            }
          }
        }
        std::sort(candidates.begin(), candidates.end(),
                  std::greater<std::uint64_t>{});
        candidates.erase(std::unique(candidates.begin(), candidates.end()),
                         candidates.end());
        for (const std::uint64_t pos : candidates) {
          if (all_support(pos)) {
            chosen = static_cast<std::size_t>(pos);
            break;
          }
        }
      }
    }
  }

  plan.resume_position = chosen;
  plan.replay_tokens = prompt_tokens.size() - chosen;
  plan.full_recompute = (chosen == 0);
  plan.shared_prefix_hit = (chosen > 0 && cache->immutable_shared);
  plan.source_handle_id = chosen > 0 ? cache->handle_id : 0;
  return plan;
}

// --- SequenceCachePool -----------------------------------------------------

struct SequenceCachePool::Lease::State {
  struct Slot {
    std::string sharing_scope;
    SequenceExecutionIdentity identity;
    std::vector<std::uint32_t> cached_tokens;
    std::vector<std::vector<std::uint64_t>> owner_checkpoints;
    std::vector<StateOwnerCheckpoint> owner_views;
    SequenceCacheHandle handle;
    std::uint64_t handle_id = 0;
    std::uint64_t lru_seq = 0;
    std::size_t pin_count = 0;
    bool live = false;
  };

  explicit State(SequenceCachePool::Config cfg)
      : max_entries(std::max<std::size_t>(1, cfg.max_entries)) {
    slots.resize(max_entries);
    for (auto& s : slots) {
      s.sharing_scope.reserve(kSharingScopeCap);
      reserve_identity_strings(s.identity);
      s.handle.evicted = true;
      s.handle.execution_identity = &s.identity;
    }
    reserve_storage_locked(cfg.max_tokens_per_entry, cfg.max_state_owners,
                           cfg.max_checkpoints_per_owner);
  }

  void reserve_storage_locked(std::size_t tokens_cap, std::size_t owners_cap,
                              std::size_t checkpoints_cap) {
    reserved_tokens_cap = std::max(reserved_tokens_cap, tokens_cap);
    reserved_owners_cap = std::max(reserved_owners_cap, owners_cap);
    reserved_checkpoints_cap =
        std::max<std::size_t>(reserved_checkpoints_cap, checkpoints_cap);
    for (auto& s : slots) {
      if (!s.live && s.pin_count == 0) {
        reserve_slot_storage(s);
      }
    }
  }

  void reserve_slot_storage(Slot& s) const {
    s.sharing_scope.reserve(kSharingScopeCap);
    reserve_identity_strings(s.identity);
    if (reserved_tokens_cap > 0) {
      s.cached_tokens.reserve(reserved_tokens_cap);
    }
    if (reserved_owners_cap > 0) {
      s.owner_views.reserve(reserved_owners_cap);
      if (s.owner_checkpoints.size() < reserved_owners_cap) {
        s.owner_checkpoints.resize(reserved_owners_cap);
      }
      for (auto& cps : s.owner_checkpoints) {
        cps.reserve(std::max<std::size_t>(reserved_checkpoints_cap, 8));
      }
    }
    s.handle.execution_identity = &s.identity;
  }

  Slot* find_live_slot_locked(std::uint64_t id,
                              std::size_t* out_idx = nullptr) noexcept {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].live && slots[i].handle_id == id) {
        if (out_idx != nullptr) *out_idx = i;
        return &slots[i];
      }
    }
    return nullptr;
  }

  const Slot* find_live_slot_locked(std::uint64_t id) const noexcept {
    for (const auto& s : slots) {
      if (s.live && s.handle_id == id) {
        return &s;
      }
    }
    return nullptr;
  }

  // Finds a slot safe to overwrite in place (zero heap allocation):
  //   1. Non-live slot with pin_count == 0.
  //   2. Superseded unpinned private slot owned by the same session
  //      (`replaceable_private_handle_id != 0`, !immutable_shared) so a
  //      session's follow-up turn does not needlessly evict another session's
  //      hot cache slot.
  //   3. Oldest live unpinned slot (evicts it first).
  // Returns nullptr if every slot is actively pinned.
  Slot* acquire_reusable_slot_locked(
      std::uint64_t replaceable_private_handle_id = 0) noexcept {
    for (auto& s : slots) {
      if (!s.live && s.pin_count == 0) {
        return &s;
      }
    }
    if (replaceable_private_handle_id != 0) {
      for (auto& s : slots) {
        if (s.live && s.handle_id == replaceable_private_handle_id &&
            s.pin_count == 0 && !s.handle.immutable_shared) {
          s.handle.evicted = true;
          s.live = false;
          s.handle_id = 0;
          if (live_entries > 0) --live_entries;
          return &s;
        }
      }
    }
    Slot* oldest = nullptr;
    for (auto& s : slots) {
      if (s.live && s.pin_count == 0) {
        if (oldest == nullptr || s.lru_seq < oldest->lru_seq) {
          oldest = &s;
        }
      }
    }
    if (oldest != nullptr) {
      oldest->handle.evicted = true;
      oldest->live = false;
      oldest->handle_id = 0;
      if (live_entries > 0) --live_entries;
      return oldest;
    }
    return nullptr;
  }

  enum class PopulateStatus : std::uint8_t {
    kOk,
    kExhausted,
    kUpdateTooLarge,
    kCheckpointsTooLarge,
    kIdentityTooLarge,
  };

  std::pair<Slot*, PopulateStatus> try_populate_locked(
      bool shared, std::string_view sharing_scope,
      const SequenceExecutionIdentity& identity,
      const SequenceCacheUpdate& update,
      std::uint64_t replaceable_private_handle_id = 0) {
    // Validate reserved bounds BEFORE evicting any live slot.
    if (sharing_scope.size() > kSharingScopeCap ||
        update.cached_tokens.size() > reserved_tokens_cap ||
        update.state_owners.size() > reserved_owners_cap) {
      return {nullptr, PopulateStatus::kUpdateTooLarge};
    }
    const std::size_t cp_cap =
        std::max<std::size_t>(reserved_checkpoints_cap, 8);
    for (const auto& owner : update.state_owners) {
      if (owner.checkpoint_positions.size() > cp_cap) {
        return {nullptr, PopulateStatus::kCheckpointsTooLarge};
      }
    }

    Slot* slot = acquire_reusable_slot_locked(replaceable_private_handle_id);
    if (slot == nullptr) {
      return {nullptr, PopulateStatus::kExhausted};
    }
    if (sharing_scope.size() > slot->sharing_scope.capacity() ||
        update.cached_tokens.size() > slot->cached_tokens.capacity() ||
        update.state_owners.size() > slot->owner_views.capacity() ||
        update.state_owners.size() > slot->owner_checkpoints.size()) {
      return {nullptr, PopulateStatus::kUpdateTooLarge};
    }
    for (std::size_t i = 0; i < update.state_owners.size(); ++i) {
      if (update.state_owners[i].checkpoint_positions.size() >
          slot->owner_checkpoints[i].capacity()) {
        return {nullptr, PopulateStatus::kCheckpointsTooLarge};
      }
    }
    if (!assign_identity_in_place(slot->identity, identity)) {
      return {nullptr, PopulateStatus::kIdentityTooLarge};
    }

    const std::uint64_t new_id = next_id++;
    slot->sharing_scope.assign(sharing_scope.data(), sharing_scope.size());
    slot->cached_tokens.assign(update.cached_tokens.begin(),
                               update.cached_tokens.end());
    slot->owner_views.clear();
    for (std::size_t i = 0; i < update.state_owners.size(); ++i) {
      const auto& src = update.state_owners[i];
      auto& cps = slot->owner_checkpoints[i];
      cps.assign(src.checkpoint_positions.begin(),
                 src.checkpoint_positions.end());
      slot->owner_views.push_back(StateOwnerCheckpoint{
          .state_id = src.state_id,
          .processed_position = src.processed_position,
          .checkpoint_positions = cps,
          .earliest_retained_position = src.earliest_retained_position});
    }

    SequenceCacheHandle& h = slot->handle;
    h.handle_id = new_id;
    h.sharing_scope = slot->sharing_scope;
    h.execution_identity = &slot->identity;
    h.immutable_shared = shared;
    h.evicted = false;
    h.cached_tokens = slot->cached_tokens;
    h.processed_tokens = std::min<std::uint64_t>(
        update.processed_tokens,
        static_cast<std::uint64_t>(slot->cached_tokens.size()));
    h.has_next_token_logits = update.has_next_token_logits;
    h.state_owners = slot->owner_views;
    h.storage_generation = update.storage_generation;
    h.backing_id = update.backing_id;

    slot->handle_id = new_id;
    slot->lru_seq = next_seq++;
    slot->pin_count = 0;
    slot->live = true;
    ++live_entries;
#ifdef METALLM_DIAGNOSTICS
    if (live_entries > peak_live_entries) {
      peak_live_entries = live_entries;
    }
#endif
    return {slot, PopulateStatus::kOk};
  }

  std::size_t max_entries = 64;
  std::size_t reserved_tokens_cap = 0;
  std::size_t reserved_owners_cap = 0;
  std::size_t reserved_checkpoints_cap = 8;
  mutable std::mutex mutex;
  std::uint64_t next_id = 1;
  std::uint64_t next_seq = 1;
  std::size_t live_entries = 0;
#ifdef METALLM_DIAGNOSTICS
  std::size_t peak_live_entries = 0;
#endif
  std::vector<Slot> slots;
};

SequenceCachePool::Lease::Lease(std::shared_ptr<State> pool,
                                std::size_t slot_index,
                                const SequenceCacheHandle* handle) noexcept
    : pool_(std::move(pool)),
      slot_index_(slot_index),
      id_(handle != nullptr ? handle->handle_id : 0),
      handle_(handle) {}

SequenceCachePool::Lease::Lease(Lease&& other) noexcept
    : pool_(std::move(other.pool_)),
      slot_index_(std::exchange(other.slot_index_, 0)),
      id_(std::exchange(other.id_, 0)),
      handle_(std::exchange(other.handle_, nullptr)) {}

SequenceCachePool::Lease& SequenceCachePool::Lease::operator=(
    Lease&& other) noexcept {
  if (this != &other) {
    release();
    pool_ = std::move(other.pool_);
    slot_index_ = std::exchange(other.slot_index_, 0);
    id_ = std::exchange(other.id_, 0);
    handle_ = std::exchange(other.handle_, nullptr);
  }
  return *this;
}

SequenceCachePool::Lease::~Lease() { release(); }

void SequenceCachePool::Lease::release() noexcept {
  if (pool_ && handle_ != nullptr) {
    const std::scoped_lock lock(pool_->mutex);
    if (slot_index_ < pool_->slots.size()) {
      auto& s = pool_->slots[slot_index_];
      if (s.handle_id == id_ && s.pin_count > 0) {
        --s.pin_count;
      }
    }
  }
  pool_.reset();
  slot_index_ = 0;
  id_ = 0;
  handle_ = nullptr;
}

SequenceCachePool::SequenceCachePool(std::size_t max_entries)
    : SequenceCachePool(Config{.max_entries = max_entries}) {}

SequenceCachePool::SequenceCachePool(Config config)
    : state_(std::make_shared<Lease::State>(config)) {}

void SequenceCachePool::reserve_storage(std::size_t max_tokens_per_entry,
                                        std::size_t max_state_owners,
                                        std::size_t max_checkpoints_per_owner) {
  const std::scoped_lock lock(state_->mutex);
  state_->reserve_storage_locked(max_tokens_per_entry, max_state_owners,
                                 max_checkpoints_per_owner);
}

Result<std::uint64_t> SequenceCachePool::publish_shared_prefix(
    std::string_view sharing_scope, const SequenceExecutionIdentity& identity,
    const SequenceCacheUpdate& update) {
  METALLM_DIAG_PHASE(kCacheLookup);
  if (sharing_scope.empty()) {
    return internal::fail_static(
        kStage, ErrorCode::kInvalidArgument,
        "shared prefix publication requires a non-empty sharing_scope");
  }
  const std::scoped_lock lock(state_->mutex);
  const auto [slot, status] = state_->try_populate_locked(
      /*shared=*/true, sharing_scope, identity, update);
  switch (status) {
    case Lease::State::PopulateStatus::kOk:
      return slot->handle_id;
    case Lease::State::PopulateStatus::kExhausted:
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "sequence cache pool exhausted (all slots pinned)",
          Retryability::kTransient);
    case Lease::State::PopulateStatus::kUpdateTooLarge:
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "sequence cache update exceeds reserved slot capacity");
    case Lease::State::PopulateStatus::kCheckpointsTooLarge:
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "state owner checkpoint list exceeds reserved slot capacity");
    case Lease::State::PopulateStatus::kIdentityTooLarge:
      return internal::fail_static(
          kStage, ErrorCode::kLimitExceeded,
          "sequence execution identity exceeds reserved slot capacity");
  }
  return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                               "sequence cache update rejected");
}

std::optional<std::uint64_t> SequenceCachePool::store_private(
    const SequenceExecutionIdentity& identity,
    const SequenceCacheUpdate& update,
    std::uint64_t replaceable_private_handle_id) {
  METALLM_DIAG_PHASE(kCacheLookup);
  const std::scoped_lock lock(state_->mutex);
  const auto [slot, status] = state_->try_populate_locked(
      /*shared=*/false, {}, identity, update, replaceable_private_handle_id);
  if (status != Lease::State::PopulateStatus::kOk || slot == nullptr) {
    return std::nullopt;
  }
  return slot->handle_id;
}

SequenceCachePool::Lease SequenceCachePool::pin(std::uint64_t handle_id) const {
  if (handle_id == 0) {
    return {};
  }
  const std::scoped_lock lock(state_->mutex);
  std::size_t idx = 0;
  auto* slot = state_->find_live_slot_locked(handle_id, &idx);
  if (slot == nullptr || slot->handle.evicted) {
    return {};
  }
  ++slot->pin_count;
  return Lease(state_, idx, &slot->handle);
}

SequenceCachePool::Lease SequenceCachePool::find_shared_prefix(
    const models::ResolvedModel& model, std::string_view sharing_scope,
    std::span<const std::uint32_t> prompt_tokens,
    const SequenceExecutionIdentity& expected_identity,
    ResumeWorkspace& workspace) const {
  METALLM_DIAG_PHASE(kCacheLookup);
  if (sharing_scope.empty() || prompt_tokens.empty() ||
      expected_identity.artifact_id.hex.empty()) {
    return {};
  }
  const std::scoped_lock lock(state_->mutex);
  std::size_t best_idx = 0;
  std::size_t best_pos = 0;
  bool found = false;
  for (std::size_t i = 0; i < state_->slots.size(); ++i) {
    const auto& slot = state_->slots[i];
    if (!slot.live) continue;
    const auto& h = slot.handle;
    if (!h.immutable_shared || h.evicted || h.sharing_scope != sharing_scope) {
      continue;
    }
    if (h.execution_identity == nullptr ||
        h.execution_identity->artifact_id.hex.empty() ||
        !(*h.execution_identity == expected_identity)) {
      continue;
    }
    const ResumePlan rp =
        select_resume_position(model, prompt_tokens, &h, workspace);
    if (rp.resume_position > best_pos) {
      best_pos = rp.resume_position;
      best_idx = i;
      found = true;
    }
  }
  if (!found) {
    return {};
  }
  auto& best = state_->slots[best_idx];
  ++best.pin_count;
  return Lease(state_, best_idx, &best.handle);
}

std::size_t SequenceCachePool::evict_idle() {
  const std::scoped_lock lock(state_->mutex);
  std::size_t evicted_count = 0;
  for (auto& s : state_->slots) {
    if (s.live && s.pin_count == 0) {
      s.handle.evicted = true;
      s.live = false;
      s.handle_id = 0;
      if (state_->live_entries > 0) --state_->live_entries;
      ++evicted_count;
    }
  }
  return evicted_count;
}

std::uint64_t SequenceCachePool::evict_lru_idle() {
  const std::scoped_lock lock(state_->mutex);
  Lease::State::Slot* oldest = nullptr;
  for (auto& s : state_->slots) {
    if (s.live && s.pin_count == 0) {
      if (oldest == nullptr || s.lru_seq < oldest->lru_seq) {
        oldest = &s;
      }
    }
  }
  if (oldest == nullptr) {
    return 0;
  }
  const std::uint64_t reclaimed = oldest->handle.processed_tokens;
  oldest->handle.evicted = true;
  oldest->live = false;
  oldest->handle_id = 0;
  if (state_->live_entries > 0) --state_->live_entries;
  return reclaimed;
}

std::uint64_t SequenceCachePool::idle_unpinned_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  std::uint64_t total = 0;
  for (const auto& s : state_->slots) {
    if (s.live && s.pin_count == 0) {
      total += s.handle.processed_tokens;
    }
  }
  return total;
}

std::uint64_t SequenceCachePool::pinned_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  std::uint64_t total = 0;
  for (const auto& s : state_->slots) {
    if (s.live && s.pin_count > 0) {
      total += s.handle.processed_tokens;
    }
  }
  return total;
}

std::uint64_t SequenceCachePool::live_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  std::uint64_t total = 0;
  for (const auto& s : state_->slots) {
    if (s.live) {
      total += s.handle.processed_tokens;
    }
  }
  return total;
}

bool SequenceCachePool::is_backing_live(std::uint64_t backing_id) const {
  if (backing_id == 0) {
    return false;
  }
  const std::scoped_lock lock(state_->mutex);
  for (const auto& s : state_->slots) {
    if (s.live && !s.handle.evicted && s.handle.backing_id == backing_id) {
      return true;
    }
  }
  return false;
}

std::size_t SequenceCachePool::pin_count(std::uint64_t handle_id) const {
  if (handle_id == 0) {
    return 0;
  }
  const std::scoped_lock lock(state_->mutex);
  const auto* s = state_->find_live_slot_locked(handle_id);
  return s != nullptr ? s->pin_count : 0;
}

bool SequenceCachePool::evict_handle(std::uint64_t handle_id) {
  const std::scoped_lock lock(state_->mutex);
  auto* s = state_->find_live_slot_locked(handle_id);
  if (s == nullptr || s->pin_count > 0) {
    return false;
  }
  s->handle.evicted = true;
  s->live = false;
  s->handle_id = 0;
  if (state_->live_entries > 0) --state_->live_entries;
  return true;
}

bool SequenceCachePool::is_live(std::uint64_t handle_id) const {
  const std::scoped_lock lock(state_->mutex);
  return state_->find_live_slot_locked(handle_id) != nullptr;
}

std::size_t SequenceCachePool::live_count() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->live_entries;
}

std::size_t SequenceCachePool::peak_live_count() const {
#ifdef METALLM_DIAGNOSTICS
  const std::scoped_lock lock(state_->mutex);
  return state_->peak_live_entries;
#else
  return 0;
#endif
}

std::size_t SequenceCachePool::capacity() const { return state_->max_entries; }

}  // namespace metallm::inference
