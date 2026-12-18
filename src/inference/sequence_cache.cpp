#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/errors.hpp"
#include "metallm/inference/session.hpp"

namespace metallm::inference {

namespace {

constexpr Stage kStage = Stage::kInference;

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

}  // namespace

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
                                  const SequenceCacheHandle* cache) {
  ResumePlan plan;
  plan.replay_tokens = prompt_tokens.size();
  plan.full_recompute = true;

  if (cache == nullptr || cache->evicted || cache->processed_tokens == 0 ||
      cache->cached_tokens.empty() || prompt_tokens.empty()) {
    return plan;
  }

  // Reject handles explicitly bound to an incompatible model artifact,
  // selection or family.
  if (!cache->execution_identity.artifact_id.hex.empty()) {
    if (!(cache->execution_identity.artifact_id ==
          model.artifact.manifest.id) ||
        !(cache->execution_identity.selection == model.selection) ||
        cache->execution_identity.family != model.family) {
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
  // Unless the prompt ends at that exact position with retained logits, replay
  // at least the final prompt token to produce next-token logits.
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

  // Collect all required non-alias state owners from the resolved model.
  std::vector<const models::StateSpec*> required_specs;
  for (const auto& st : model.state) {
    if (!st.alias_of_state.has_value()) {
      required_specs.push_back(&st);
    }
  }

  std::size_t chosen = 0;
  if (required_specs.empty()) {
    chosen = upper;
  } else {
    std::map<std::uint32_t, const StateOwnerCheckpoint*> owner_by_id;
    for (const auto& owner : cache->state_owners) {
      owner_by_id[owner.state_id] = &owner;
    }

    // Verify every required non-alias state owner is present.
    std::uint64_t min_processed = upper;
    const StateOwnerCheckpoint* first_fixed = nullptr;
    for (const auto* spec : required_specs) {
      const auto it = owner_by_id.find(spec->id);
      if (it == owner_by_id.end()) {
        return plan;  // Missing state owner -> full recompute.
      }
      min_processed = std::min(min_processed, it->second->processed_position);
      if (first_fixed == nullptr &&
          std::holds_alternative<models::FixedTensorState>(spec->geometry)) {
        first_fixed = it->second;
      }
    }

    auto all_support = [&](std::uint64_t pos) {
      for (const auto* spec : required_specs) {
        if (!owner_supports_position(*spec, *owner_by_id[spec->id], pos)) {
          return false;
        }
      }
      return true;
    };

    if (first_fixed != nullptr) {
      // Candidate positions must appear in the fixed-state owner's checkpoints.
      std::vector<std::uint64_t> cands = first_fixed->checkpoint_positions;
      std::sort(cands.begin(), cands.end(), std::greater<std::uint64_t>{});
      cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
      for (const std::uint64_t pos : cands) {
        if (pos > 0 && pos <= min_processed && all_support(pos)) {
          chosen = static_cast<std::size_t>(pos);
          break;
        }
      }
    } else if (min_processed > 0) {
      if (all_support(min_processed)) {
        chosen = static_cast<std::size_t>(min_processed);
      } else {
        // Sliding-window KV whose ring buffer dropped earlier tokens: collect
        // explicit checkpoints from all owners <= min_processed.
        std::set<std::uint64_t, std::greater<std::uint64_t>> cands;
        for (const auto* spec : required_specs) {
          for (const std::uint64_t cp :
               owner_by_id[spec->id]->checkpoint_positions) {
            if (cp > 0 && cp <= min_processed) {
              cands.insert(cp);
            }
          }
        }
        for (const std::uint64_t pos : cands) {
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

struct SequenceCachePool::Pin::State {
  explicit State(std::size_t limit)
      : max_entries(std::max<std::size_t>(1, limit)) {}

  std::size_t max_entries = 64;
  mutable std::mutex mutex;
  std::uint64_t next_id = 1;  // Guarded by mutex.
  struct Entry {
    std::shared_ptr<SequenceCacheHandle> handle;
    std::size_t pin_count = 0;
  };
  std::map<std::uint64_t, Entry> entries;  // Guarded by mutex.

  void evict_if_over_capacity_locked() {
    while (entries.size() > max_entries) {
      bool evicted_one = false;
      for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->second.pin_count == 0) {
          it->second.handle->evicted = true;
          entries.erase(it);
          evicted_one = true;
          break;
        }
      }
      if (!evicted_one) {
        break;
      }
    }
  }
};

SequenceCachePool::Pin::Pin(std::shared_ptr<State> pool, std::uint64_t id)
    : pool_(std::move(pool)), id_(id) {}

SequenceCachePool::Pin::Pin(Pin&& other) noexcept
    : pool_(std::move(other.pool_)), id_(std::exchange(other.id_, 0)) {}

SequenceCachePool::Pin& SequenceCachePool::Pin::operator=(
    Pin&& other) noexcept {
  if (this != &other) {
    if (pool_ && id_ != 0) {
      const std::scoped_lock lock(pool_->mutex);
      if (const auto it = pool_->entries.find(id_);
          it != pool_->entries.end() && it->second.pin_count > 0) {
        --it->second.pin_count;
      }
    }
    pool_ = std::move(other.pool_);
    id_ = std::exchange(other.id_, 0);
  }
  return *this;
}

SequenceCachePool::Pin::~Pin() {
  if (pool_ && id_ != 0) {
    const std::scoped_lock lock(pool_->mutex);
    if (const auto it = pool_->entries.find(id_);
        it != pool_->entries.end() && it->second.pin_count > 0) {
      --it->second.pin_count;
    }
  }
}

SequenceCachePool::SequenceCachePool(std::size_t max_entries)
    : state_(std::make_shared<Pin::State>(max_entries)) {}

Result<std::shared_ptr<const SequenceCacheHandle>>
SequenceCachePool::publish_shared_prefix(std::string sharing_scope,
                                         SequenceCacheHandle handle) {
  if (sharing_scope.empty()) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "shared prefix publication requires a non-empty sharing_scope");
  }
  const std::scoped_lock lock(state_->mutex);
  handle.handle_id = state_->next_id++;
  handle.sharing_scope = std::move(sharing_scope);
  handle.immutable_shared = true;
  handle.evicted = false;
  if (handle.processed_tokens > handle.cached_tokens.size()) {
    handle.processed_tokens = handle.cached_tokens.size();
  }
  auto ptr = std::make_shared<SequenceCacheHandle>(std::move(handle));
  state_->entries.emplace(ptr->handle_id, Pin::State::Entry{.handle = ptr});
  state_->evict_if_over_capacity_locked();
  return ptr;
}

Result<std::shared_ptr<const SequenceCacheHandle>>
SequenceCachePool::publish_shared_prefix(std::string sharing_scope,
                                         SequenceExecutionIdentity identity,
                                         SequenceCacheHandle handle) {
  handle.execution_identity = std::move(identity);
  return publish_shared_prefix(std::move(sharing_scope), std::move(handle));
}

std::shared_ptr<const SequenceCacheHandle> SequenceCachePool::store_private(
    SequenceCacheHandle handle) {
  const std::scoped_lock lock(state_->mutex);
  handle.handle_id = state_->next_id++;
  handle.sharing_scope.clear();
  handle.immutable_shared = false;
  handle.evicted = false;
  if (handle.processed_tokens > handle.cached_tokens.size()) {
    handle.processed_tokens = handle.cached_tokens.size();
  }
  auto ptr = std::make_shared<SequenceCacheHandle>(std::move(handle));
  state_->entries.emplace(ptr->handle_id, Pin::State::Entry{.handle = ptr});
  state_->evict_if_over_capacity_locked();
  return ptr;
}

std::shared_ptr<const SequenceCacheHandle>
SequenceCachePool::find_shared_prefix(
    const models::ResolvedModel& model, std::string_view sharing_scope,
    std::span<const std::uint32_t> prompt_tokens) const {
  if (sharing_scope.empty() || prompt_tokens.empty() ||
      model.artifact.manifest.id.hex.empty()) {
    return nullptr;
  }
  const std::scoped_lock lock(state_->mutex);
  std::shared_ptr<const SequenceCacheHandle> best;
  std::size_t best_pos = 0;
  for (const auto& [id, entry] : state_->entries) {
    const auto& h = entry.handle;
    if (!h->immutable_shared || h->evicted ||
        h->sharing_scope != sharing_scope) {
      continue;
    }
    // Require an explicitly bound, compatible model identity.
    if (h->execution_identity.artifact_id.hex.empty() ||
        !(h->execution_identity.artifact_id == model.artifact.manifest.id) ||
        !(h->execution_identity.selection == model.selection) ||
        h->execution_identity.family != model.family) {
      continue;
    }
    const ResumePlan rp = select_resume_position(model, prompt_tokens, h.get());
    if (rp.resume_position > best_pos) {
      best_pos = rp.resume_position;
      best = h;
    }
  }
  return best;
}

std::shared_ptr<const SequenceCacheHandle>
SequenceCachePool::find_shared_prefix(
    const models::ResolvedModel& model, std::string_view sharing_scope,
    std::span<const std::uint32_t> prompt_tokens,
    const SequenceExecutionIdentity& expected_identity) const {
  if (sharing_scope.empty() || prompt_tokens.empty() ||
      expected_identity.artifact_id.hex.empty()) {
    return nullptr;
  }
  const std::scoped_lock lock(state_->mutex);
  std::shared_ptr<const SequenceCacheHandle> best;
  std::size_t best_pos = 0;
  for (const auto& [id, entry] : state_->entries) {
    const auto& h = entry.handle;
    if (!h->immutable_shared || h->evicted ||
        h->sharing_scope != sharing_scope) {
      continue;
    }
    if (!(h->execution_identity == expected_identity)) {
      continue;
    }
    const ResumePlan rp = select_resume_position(model, prompt_tokens, h.get());
    if (rp.resume_position > best_pos) {
      best_pos = rp.resume_position;
      best = h;
    }
  }
  return best;
}

std::size_t SequenceCachePool::evict_idle() {
  const std::scoped_lock lock(state_->mutex);
  std::size_t count = 0;
  for (auto it = state_->entries.begin(); it != state_->entries.end();) {
    if (it->second.pin_count == 0) {
      it->second.handle->evicted = true;
      it = state_->entries.erase(it);
      ++count;
    } else {
      ++it;
    }
  }
  return count;
}

bool SequenceCachePool::evict_handle(std::uint64_t handle_id) {
  const std::scoped_lock lock(state_->mutex);
  const auto it = state_->entries.find(handle_id);
  if (it == state_->entries.end() || it->second.pin_count > 0) {
    return false;
  }
  it->second.handle->evicted = true;
  state_->entries.erase(it);
  return true;
}

bool SequenceCachePool::is_live(std::uint64_t handle_id) const {
  const std::scoped_lock lock(state_->mutex);
  const auto it = state_->entries.find(handle_id);
  return it != state_->entries.end() && !it->second.handle->evicted;
}

SequenceCachePool::Pin SequenceCachePool::pin(std::uint64_t handle_id) const {
  if (handle_id == 0) {
    return Pin{};
  }
  const std::scoped_lock lock(state_->mutex);
  const auto it = state_->entries.find(handle_id);
  if (it == state_->entries.end() || it->second.handle->evicted) {
    return Pin{};
  }
  ++it->second.pin_count;
  return Pin(state_, handle_id);
}

std::size_t SequenceCachePool::live_count() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->entries.size();
}

}  // namespace metallm::inference
