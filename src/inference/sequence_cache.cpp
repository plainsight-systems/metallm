#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/alloc_diag.hpp"
#include "core/errors.hpp"
#include "inference/cache_resource_internal.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/runtime/execution_plan.hpp"

namespace metallm::inference {

namespace {

constexpr Stage kStage = Stage::kInference;
constexpr std::size_t kSharingScopeCap = 128;
constexpr std::uint32_t kSlotIndexBits = 20U;
constexpr std::uint64_t kSlotIndexMask = (1ULL << kSlotIndexBits) - 1ULL;
constexpr std::uint64_t kManagedBackingBit = 1ULL << 63U;
constexpr std::uint32_t kInvalidSlot =
    std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kInvalidNode =
    std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kInvalidCp = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kInvalidPartition =
    std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kInvalidResource =
    std::numeric_limits<std::uint32_t>::max();

std::uint64_t make_handle_id(std::uint64_t generation,
                             std::size_t slot_index) noexcept {
  return (generation << kSlotIndexBits) |
         static_cast<std::uint64_t>(slot_index + 1U);
}

std::uint64_t make_managed_backing_id(std::uint64_t generation,
                                      std::size_t slice_index) noexcept {
  return kManagedBackingBit |
         ((generation & ((1ULL << 43U) - 1ULL)) << kSlotIndexBits) |
         static_cast<std::uint64_t>(slice_index + 1U);
}

struct ManagedSliceDecodeRequest {
  std::uint64_t backing_id = 0;
  std::size_t slice_count = 0;
};

std::optional<std::uint32_t> decode_managed_slice(
    ManagedSliceDecodeRequest req) noexcept {
  if ((req.backing_id & kManagedBackingBit) == 0ULL) {
    return std::nullopt;
  }
  const std::size_t encoded =
      static_cast<std::size_t>(req.backing_id & kSlotIndexMask);
  if (encoded == 0 || (encoded - 1U) >= req.slice_count) {
    return std::nullopt;
  }
  return static_cast<std::uint32_t>(encoded - 1U);
}

struct HandleDecodeRequest {
  std::uint64_t handle_id = 0;
  std::size_t slot_count = 0;
};

std::optional<std::size_t> decode_slot_index(HandleDecodeRequest req) noexcept {
  const std::size_t encoded =
      static_cast<std::size_t>(req.handle_id & kSlotIndexMask);
  if (encoded == 0 || (encoded - 1U) >= req.slot_count) {
    return std::nullopt;
  }
  return encoded - 1U;
}

// Fast chunked longest common prefix over contiguous token ID spans.
std::size_t lcp_tokens(std::span<const std::uint32_t> a,
                       std::span<const std::uint32_t> b,
                       std::size_t pos = 0) noexcept {
  const std::size_t end = std::min(a.size(), b.size());
  while (pos + 16U <= end &&
         std::memcmp(a.data() + pos, b.data() + pos, 64U) == 0) {
    pos += 16U;
  }
  while (pos < end && a[pos] == b[pos]) {
    ++pos;
  }
  return pos;
}

std::uint64_t fnv1a_mix(std::uint64_t h, const void* data,
                        std::size_t len) noexcept {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < len; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

std::uint64_t hash_partition_key(std::string_view scope,
                                 const SequenceExecutionIdentity& id) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  h = fnv1a_mix(h, scope.data(), scope.size());
  const std::uint8_t sep = 0xFFU;
  h = fnv1a_mix(h, &sep, 1);
  h = fnv1a_mix(h, id.artifact_id.hex.data(), id.artifact_id.hex.size());
  h = fnv1a_mix(h, &sep, 1);
  h = fnv1a_mix(h, id.family.data(), id.family.size());
  h = fnv1a_mix(h, &sep, 1);
  h = fnv1a_mix(h, id.tokenizer_derived_id.data(),
                id.tokenizer_derived_id.size());
  h = fnv1a_mix(h, &sep, 1);
  h = fnv1a_mix(h, id.implementation_id.data(), id.implementation_id.size());
  h = fnv1a_mix(h, &id.implementation_version,
                sizeof(id.implementation_version));
  h = fnv1a_mix(h, &id.device_registry_id, sizeof(id.device_registry_id));
  h = fnv1a_mix(h, &id.state_layout_digest, sizeof(id.state_layout_digest));
  const auto ep = static_cast<std::uint64_t>(id.selection.entry_point);
  h = fnv1a_mix(h, &ep, sizeof(ep));
  for (const auto comp : id.selection.extra_components) {
    const auto c = static_cast<std::uint64_t>(comp);
    h = fnv1a_mix(h, &c, sizeof(c));
  }
  return h;
}

bool has_checkpoint_value(std::span<const std::uint64_t> cps,
                          std::uint64_t pos) noexcept {
  for (const std::uint64_t cp : cps) {
    if (cp == pos) {
      return true;
    }
  }
  return false;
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
  dst.selection.entry_point = src.selection.entry_point;
  dst.selection.extra_components.assign(src.selection.extra_components.begin(),
                                        src.selection.extra_components.end());
  dst.family.assign(src.family.data(), src.family.size());
  dst.tokenizer_derived_id.assign(src.tokenizer_derived_id.data(),
                                  src.tokenizer_derived_id.size());
  dst.implementation_id.assign(src.implementation_id.data(),
                               src.implementation_id.size());
  dst.implementation_version = src.implementation_version;
  dst.device_registry_id = src.device_registry_id;
  dst.state_layout_digest = src.state_layout_digest;
  return true;
}

bool is_handle_excluded(std::span<const std::uint64_t> excluded,
                        std::uint64_t handle_id) noexcept {
  for (const std::uint64_t ex : excluded) {
    if (ex == handle_id) {
      return true;
    }
  }
  return false;
}

bool identities_compatible(const SequenceExecutionIdentity* stored,
                           const SequenceExecutionIdentity* expected) noexcept {
  if (expected == nullptr) {
    return true;
  }
  if (stored == nullptr) {
    return false;
  }
  return *stored == *expected;
}

std::uint64_t saturating_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return a > std::numeric_limits<std::uint64_t>::max() - b
             ? std::numeric_limits<std::uint64_t>::max()
             : (a + b);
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
      .device_registry_id = 0,
      .state_layout_digest = 0};
  if (prepared_model != nullptr) {
    const auto& plan = prepared_model->plan();
    id.implementation_id = std::string(plan.implementation_id());
    id.implementation_version = plan.implementation_version();
    id.device_registry_id = plan.device_registry_id();
    id.state_layout_digest = plan.state_layout().layout_digest;
  } else {
    id.state_layout_digest =
        runtime::compile_prepared_state_layout(model).layout_digest;
  }
  return id;
}

// --- SequenceCachePool::Lease::State ---------------------------------------

struct SequenceCachePool::Lease::State {
  struct RadixNode {
    std::uint32_t parent = kInvalidNode;
    std::uint32_t first_child = kInvalidNode;
    std::uint32_t next_sibling = kInvalidNode;
    std::uint32_t depth = 0;
    std::uint32_t edge_slot = kInvalidSlot;
    std::uint32_t endpoint_head = kInvalidSlot;
    std::uint32_t logits_endpoint_slot = kInvalidSlot;
    std::uint32_t subtree_count = 0;
    std::uint32_t min_cont_slot = kInvalidSlot;
    std::uint64_t min_cont_min = std::numeric_limits<std::uint64_t>::max();
    std::uint32_t cp_head = kInvalidCp;
  };

  struct CheckpointNode {
    std::uint64_t pos = 0;
    std::uint32_t slot_idx = kInvalidSlot;
    std::uint32_t node_idx = kInvalidNode;
    std::uint32_t prev = kInvalidCp;
    std::uint32_t next = kInvalidCp;
  };

  struct ScopePartition {
    bool active = false;
    std::uint32_t root_node = kInvalidNode;
    std::uint32_t live_count = 0;
    std::uint64_t mutation_epoch = 0;
    std::uint64_t key_hash = 0;
    std::string scope;
    SequenceExecutionIdentity identity;
  };

  struct Slot {
    std::string sharing_scope;
    SequenceExecutionIdentity identity;
    std::vector<std::uint32_t> cached_tokens;
    std::vector<std::uint32_t> retained_block_ids;
    std::vector<std::vector<std::uint32_t>> retained_group_page_storage;
    std::vector<std::vector<PhysicalCheckpointSlot>>
        retained_group_checkpoint_storage;
    std::vector<PhysicalGroupPages> retained_group_views;
    std::vector<std::vector<std::uint64_t>> owner_checkpoints;
    std::vector<StateOwnerCheckpoint> owner_views;
    // Published joint restore checkpoints (sorted descending, computed once).
    std::vector<std::uint64_t> joint_checkpoints;
    // Indices into `State::cp_nodes` for O(1) unlink on eviction.
    std::vector<std::uint32_t> cp_node_indices;
    SequenceCacheHandle handle;
    std::uint64_t handle_id = 0;
    std::uint64_t max_usable_position = 0;
    std::size_t pin_count = 0;
    bool live = false;
    // Intrusive O(1) free list (when !live && pin_count == 0).
    std::uint32_t free_next = kInvalidSlot;
    bool in_free_list = false;
    // Intrusive O(1) idle unpinned LRU list (when live && pin_count == 0).
    std::uint32_t lru_prev = kInvalidSlot;
    std::uint32_t lru_next = kInvalidSlot;
    bool in_lru = false;
    // Intrusive radix tree membership (when shared & usable).
    std::uint32_t partition_idx = kInvalidPartition;
    std::uint32_t radix_node = kInvalidNode;
    std::uint32_t ep_prev = kInvalidSlot;
    std::uint32_t ep_next = kInvalidSlot;
  };

  struct CandidateRank {
    std::uint32_t slot_idx = kInvalidSlot;
    CacheCandidate cand{};
    bool is_private = false;
  };

  struct BackingSliceEntry {
    std::uint64_t backing_id = 0;
    std::uint32_t snapshot_refs = 0;
    bool active_turn = false;
    bool in_free = false;
    std::uint32_t free_prev = kInvalidResource;
    std::uint32_t free_next = kInvalidResource;
  };

  struct BlockEntry {
    std::uint32_t snapshot_refs = 0;
    std::uint32_t active_read_refs = 0;
    bool active_writer = false;
    bool in_free = false;
    std::uint32_t free_prev = kInvalidResource;
    std::uint32_t free_next = kInvalidResource;
  };

  struct GroupPool {
    SequenceCachePool::ResourcePoolAccess::GroupPoolGeometry geom{};
    std::vector<BlockEntry> entries;
    std::uint32_t free_head = kInvalidResource;
    std::size_t free_count = 0;
  };

  struct LogitsSlotEntry {
    std::uint32_t snapshot_refs = 0;
    std::uint32_t active_read_refs = 0;
    bool active_writer = false;
    bool in_free = false;
    std::uint32_t free_prev = kInvalidResource;
    std::uint32_t free_next = kInvalidResource;
  };

  explicit State(SequenceCachePool::Config cfg)
      : max_entries(std::max<std::size_t>(1U, cfg.max_entries)),
        kv_block_tokens(std::max<std::uint32_t>(1U, cfg.kv_block_tokens)) {
    slots.resize(max_entries);
    for (std::size_t i = 0; i < slots.size(); ++i) {
      auto& s = slots[i];
      s.sharing_scope.reserve(kSharingScopeCap);
      reserve_identity_strings(s.identity);
      s.handle.evicted = true;
      s.handle.execution_identity = &s.identity;
      s.in_free_list = true;
      s.free_next = (i + 1U < slots.size()) ? static_cast<std::uint32_t>(i + 1U)
                                            : kInvalidSlot;
    }
    free_head = 0;

    // Preallocate bounded scoped radix tree partitions and nodes.
    partitions.resize(max_entries);
    for (auto& part : partitions) {
      part.scope.reserve(kSharingScopeCap);
      reserve_identity_strings(part.identity);
    }
    active_partitions.reserve(max_entries);

    const std::size_t node_cap = max_entries * 3U + 1U;
    radix_nodes.resize(node_cap);
    for (std::size_t i = 0; i < node_cap; ++i) {
      radix_nodes[i].next_sibling = (i + 1U < node_cap)
                                        ? static_cast<std::uint32_t>(i + 1U)
                                        : kInvalidNode;
    }
    node_free_head = 0;

    if (cfg.state_layout.has_value()) {
      bind_state_layout_locked(*cfg.state_layout);
    }
    reserve_storage_locked(
        ReserveParams{.tokens_cap = cfg.max_tokens_per_entry,
                      .owners_cap = cfg.max_state_owners,
                      .checkpoints_cap = cfg.max_checkpoints_per_owner,
                      .block_tokens = kv_block_tokens});
  }

  void bind_state_layout_locked(const runtime::PreparedStateLayout& layout) {
    state_layout = layout;
    state_id_to_owner_idx.clear();
    state_id_to_owner_idx.reserve(layout.owners.size());
    for (const auto& o : layout.owners) {
      state_id_to_owner_idx.emplace_back(o.primary_state_id, o.owner_index);
    }
    std::sort(state_id_to_owner_idx.begin(), state_id_to_owner_idx.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    publish_owner_ptrs.resize(layout.owners.size(), nullptr);
    if (layout.owners.size() > reserved_owners_cap) {
      reserve_storage_locked(
          ReserveParams{.tokens_cap = reserved_tokens_cap,
                        .owners_cap = layout.owners.size(),
                        .checkpoints_cap = reserved_checkpoints_cap,
                        .block_tokens = kv_block_tokens});
    }
  }

  struct ReserveParams {
    std::size_t tokens_cap = 0;
    std::size_t owners_cap = 0;
    std::size_t checkpoints_cap = 8;
    std::uint32_t block_tokens = 16;
  };

  void reserve_storage_locked(ReserveParams p) {
    reserved_tokens_cap = std::max(reserved_tokens_cap, p.tokens_cap);
    reserved_owners_cap = std::max(reserved_owners_cap, p.owners_cap);
    reserved_checkpoints_cap =
        std::max<std::size_t>(reserved_checkpoints_cap, p.checkpoints_cap);
    kv_block_tokens = std::max<std::uint32_t>(1U, p.block_tokens);
    summary_cp_cap = std::max<std::size_t>(reserved_checkpoints_cap, 16U);
    max_blocks_per_entry =
        (reserved_tokens_cap + kv_block_tokens - 1U) / kv_block_tokens;

    const std::size_t total_cp_nodes = max_entries * summary_cp_cap;
    if (cp_nodes.size() < total_cp_nodes && live_entries == 0) {
      cp_nodes.resize(total_cp_nodes);
      for (std::size_t i = 0; i < total_cp_nodes; ++i) {
        cp_nodes[i].next = (i + 1U < total_cp_nodes)
                               ? static_cast<std::uint32_t>(i + 1U)
                               : kInvalidCp;
      }
      cp_free_head = total_cp_nodes > 0 ? 0U : kInvalidCp;
    }

    publish_candidates.reserve(std::max<std::size_t>(
        summary_cp_cap * 2U, reserved_owners_cap * summary_cp_cap));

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
    if (max_blocks_per_entry > 0) {
      s.retained_block_ids.reserve(max_blocks_per_entry);
    }
    const std::size_t group_cap = std::max<std::size_t>(4U, group_pools.size());
    if (s.retained_group_page_storage.size() < group_cap) {
      s.retained_group_page_storage.resize(group_cap);
    }
    if (s.retained_group_checkpoint_storage.size() < group_cap) {
      s.retained_group_checkpoint_storage.resize(group_cap);
    }
    const std::size_t page_cap =
        std::max<std::size_t>({max_blocks_per_entry, reserved_checkpoints_cap,
                               static_cast<std::size_t>(8U)});
    const std::size_t ckpt_slot_cap =
        std::max<std::size_t>(reserved_checkpoints_cap, 8U);
    for (std::size_t g = 0; g < s.retained_group_page_storage.size(); ++g) {
      std::size_t cap_g = page_cap;
      if (g < group_pools.size() &&
          group_pools[g].geom.kind !=
              runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
        const std::uint32_t pt =
            std::max<std::uint32_t>(1U, group_pools[g].geom.page_tokens);
        const std::size_t by_tokens = (reserved_tokens_cap + pt - 1U) / pt + 2U;
        cap_g = std::max(cap_g, by_tokens);
      }
      s.retained_group_page_storage[g].reserve(cap_g);
      s.retained_group_checkpoint_storage[g].reserve(ckpt_slot_cap);
    }
    s.retained_group_views.reserve(group_cap);
    s.joint_checkpoints.reserve(summary_cp_cap);
    s.cp_node_indices.reserve(summary_cp_cap);
    if (reserved_owners_cap > 0) {
      s.owner_views.reserve(reserved_owners_cap);
      if (s.owner_checkpoints.size() < reserved_owners_cap) {
        s.owner_checkpoints.resize(reserved_owners_cap);
      }
      const std::size_t cp_cap =
          std::max<std::size_t>(reserved_checkpoints_cap, 8U);
      for (auto& cps : s.owner_checkpoints) {
        cps.reserve(cp_cap);
      }
    }
    s.handle.execution_identity = &s.identity;
  }

  // --- O(1) Free & LRU list maintenance ------------------------------------

  void push_free_locked(std::uint32_t idx) noexcept {
    Slot& s = slots[idx];
    if (s.in_free_list || s.live || s.pin_count > 0) {
      return;
    }
    s.free_next = free_head;
    free_head = idx;
    s.in_free_list = true;
  }

  std::uint32_t pop_free_locked() noexcept {
    while (free_head != kInvalidSlot) {
      const std::uint32_t idx = free_head;
      Slot& s = slots[idx];
      free_head = s.free_next;
      s.free_next = kInvalidSlot;
      s.in_free_list = false;
      if (!s.live && s.pin_count == 0) {
        return idx;
      }
    }
    return kInvalidSlot;
  }

  void lru_unlink_locked(std::uint32_t idx) noexcept {
    Slot& s = slots[idx];
    if (!s.in_lru) {
      return;
    }
    if (s.lru_prev != kInvalidSlot) {
      slots[s.lru_prev].lru_next = s.lru_next;
    } else {
      lru_head = s.lru_next;
    }
    if (s.lru_next != kInvalidSlot) {
      slots[s.lru_next].lru_prev = s.lru_prev;
    } else {
      lru_tail = s.lru_prev;
    }
    s.lru_prev = kInvalidSlot;
    s.lru_next = kInvalidSlot;
    s.in_lru = false;
  }

  void lru_push_back_locked(std::uint32_t idx) noexcept {
    Slot& s = slots[idx];
    if (s.in_lru || !s.live || s.pin_count > 0) {
      return;
    }
    s.lru_prev = lru_tail;
    s.lru_next = kInvalidSlot;
    if (lru_tail != kInvalidSlot) {
      slots[lru_tail].lru_next = idx;
    } else {
      lru_head = idx;
    }
    lru_tail = idx;
    s.in_lru = true;
  }

  // --- O(1) Unified Physical Resource Ledger Helpers -----------------------

  struct FreeListRef {
    std::uint32_t& head;
    std::size_t& count;
  };

  template <typename Entry>
  static void resource_push_free(std::vector<Entry>& entries, FreeListRef list,
                                 std::uint32_t idx) noexcept {
    Entry& e = entries[idx];
    if (e.in_free) {
      return;
    }
    e.free_prev = kInvalidResource;
    e.free_next = list.head;
    if (list.head != kInvalidResource) {
      entries[list.head].free_prev = idx;
    }
    list.head = idx;
    e.in_free = true;
    ++list.count;
  }

  template <typename Entry>
  static void resource_unlink_free(std::vector<Entry>& entries,
                                   FreeListRef list,
                                   std::uint32_t idx) noexcept {
    Entry& e = entries[idx];
    if (!e.in_free) {
      return;
    }
    if (e.free_prev != kInvalidResource) {
      entries[e.free_prev].free_next = e.free_next;
    } else {
      list.head = e.free_next;
    }
    if (e.free_next != kInvalidResource) {
      entries[e.free_next].free_prev = e.free_prev;
    }
    e.free_prev = kInvalidResource;
    e.free_next = kInvalidResource;
    e.in_free = false;
    if (list.count > 0) {
      --list.count;
    }
  }

  GroupPool* find_group_pool_locked(std::uint32_t group_id) noexcept {
    for (GroupPool& gp : group_pools) {
      if (gp.geom.group_id == group_id) {
        return &gp;
      }
    }
    return nullptr;
  }

  const GroupPool* find_group_pool_locked(
      std::uint32_t group_id) const noexcept {
    for (const GroupPool& gp : group_pools) {
      if (gp.geom.group_id == group_id) {
        return &gp;
      }
    }
    return nullptr;
  }

  void retain_group_entry_snapshot_locked(GroupPool& gp,
                                          std::uint32_t idx) noexcept {
    if (idx >= gp.entries.size()) {
      return;
    }
    BlockEntry& be = gp.entries[idx];
    if (be.in_free) {
      resource_unlink_free(gp.entries, {gp.free_head, gp.free_count}, idx);
    }
    ++be.snapshot_refs;
  }

  void release_group_entry_snapshot_locked(GroupPool& gp,
                                           std::uint32_t idx) noexcept {
    if (idx >= gp.entries.size()) {
      return;
    }
    BlockEntry& be = gp.entries[idx];
    if (be.snapshot_refs > 0) {
      --be.snapshot_refs;
      if (be.snapshot_refs == 0 && be.active_read_refs == 0 &&
          !be.active_writer) {
        resource_push_free(gp.entries, {gp.free_head, gp.free_count}, idx);
      }
    }
  }

  void retain_snapshot_resources_locked(const Slot& s) noexcept {
    if (const auto slice =
            decode_managed_slice({.backing_id = s.handle.backing_id,
                                  .slice_count = backing_slices.size()});
        slice.has_value()) {
      BackingSliceEntry& bs = backing_slices[*slice];
      if (bs.backing_id == s.handle.backing_id) {
        if (bs.in_free) {
          resource_unlink_free(backing_slices,
                               {backing_free_head, backing_free_count}, *slice);
        }
        ++bs.snapshot_refs;
      }
    }
    if (!s.retained_group_views.empty()) {
      for (const PhysicalGroupPages& gp_view : s.retained_group_views) {
        GroupPool* gp = find_group_pool_locked(gp_view.physical_group_id);
        if (gp == nullptr) {
          continue;
        }
        if (gp->geom.kind ==
            runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
          std::array<std::uint32_t, 64> seen{};
          std::size_t seen_n = 0;
          auto retain_unique = [&](std::uint32_t id) noexcept {
            for (std::size_t k = 0; k < seen_n; ++k) {
              if (seen[k] == id) {
                return;
              }
            }
            if (seen_n < seen.size()) {
              seen[seen_n++] = id;
            }
            retain_group_entry_snapshot_locked(*gp, id);
          };
          for (const std::uint32_t id : gp_view.page_ids) {
            retain_unique(id);
          }
          for (const PhysicalCheckpointSlot cs : gp_view.checkpoint_slots) {
            retain_unique(cs.slot_id);
          }
          if (const auto fixed_slot = gp_view.fixed_checkpoint_slot;
              fixed_slot.has_value()) {
            retain_unique(*fixed_slot);
          }
        } else {
          for (const std::uint32_t id : gp_view.page_ids) {
            retain_group_entry_snapshot_locked(*gp, id);
          }
        }
      }
    } else if (primary_paged_group_idx < group_pools.size()) {
      GroupPool& gp = group_pools[primary_paged_group_idx];
      for (const std::uint32_t b : s.retained_block_ids) {
        retain_group_entry_snapshot_locked(gp, b);
      }
    }
    if (s.handle.has_next_token_logits &&
        s.handle.retained_logits_slot.has_value()) {
      const std::uint32_t ls = *s.handle.retained_logits_slot;
      if (ls < logits_entries.size()) {
        LogitsSlotEntry& le = logits_entries[ls];
        if (le.in_free) {
          resource_unlink_free(logits_entries,
                               {logits_free_head, logits_free_count}, ls);
        }
        ++le.snapshot_refs;
      }
    }
  }

  void release_snapshot_resources_locked(const Slot& s) noexcept {
    if (const auto slice =
            decode_managed_slice({.backing_id = s.handle.backing_id,
                                  .slice_count = backing_slices.size()});
        slice.has_value()) {
      BackingSliceEntry& bs = backing_slices[*slice];
      if (bs.backing_id == s.handle.backing_id && bs.snapshot_refs > 0) {
        --bs.snapshot_refs;
        if (bs.snapshot_refs == 0 && !bs.active_turn) {
          bs.backing_id = 0;
          resource_push_free(backing_slices,
                             {backing_free_head, backing_free_count}, *slice);
        }
      }
    }
    if (!s.retained_group_views.empty()) {
      for (const PhysicalGroupPages& gp_view : s.retained_group_views) {
        GroupPool* gp = find_group_pool_locked(gp_view.physical_group_id);
        if (gp == nullptr) {
          continue;
        }
        if (gp->geom.kind ==
            runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
          std::array<std::uint32_t, 64> seen{};
          std::size_t seen_n = 0;
          auto release_unique = [&](std::uint32_t id) noexcept {
            for (std::size_t k = 0; k < seen_n; ++k) {
              if (seen[k] == id) {
                return;
              }
            }
            if (seen_n < seen.size()) {
              seen[seen_n++] = id;
            }
            release_group_entry_snapshot_locked(*gp, id);
          };
          for (const std::uint32_t id : gp_view.page_ids) {
            release_unique(id);
          }
          for (const PhysicalCheckpointSlot cs : gp_view.checkpoint_slots) {
            release_unique(cs.slot_id);
          }
          if (const auto fixed_slot = gp_view.fixed_checkpoint_slot;
              fixed_slot.has_value()) {
            release_unique(*fixed_slot);
          }
        } else {
          for (const std::uint32_t id : gp_view.page_ids) {
            release_group_entry_snapshot_locked(*gp, id);
          }
        }
      }
    } else if (primary_paged_group_idx < group_pools.size()) {
      GroupPool& gp = group_pools[primary_paged_group_idx];
      for (const std::uint32_t b : s.retained_block_ids) {
        release_group_entry_snapshot_locked(gp, b);
      }
    }
    if (s.handle.has_next_token_logits &&
        s.handle.retained_logits_slot.has_value()) {
      const std::uint32_t ls = *s.handle.retained_logits_slot;
      if (ls < logits_entries.size()) {
        LogitsSlotEntry& le = logits_entries[ls];
        if (le.snapshot_refs > 0) {
          --le.snapshot_refs;
          if (le.snapshot_refs == 0 && le.active_read_refs == 0 &&
              !le.active_writer) {
            resource_push_free(logits_entries,
                               {logits_free_head, logits_free_count}, ls);
          }
        }
      }
    }
  }

  void configure_resources_locked(
      SequenceCachePool::ResourcePoolAccess::PoolGeometry geom) {
    backing_slices.assign(geom.backing_slice_count, BackingSliceEntry{});
    backing_free_head = kInvalidResource;
    backing_free_count = 0;
    for (std::size_t i = geom.backing_slice_count; i > 0; --i) {
      resource_push_free(backing_slices,
                         {backing_free_head, backing_free_count},
                         static_cast<std::uint32_t>(i - 1U));
    }

    logits_entries.assign(geom.logits_slot_count, LogitsSlotEntry{});
    logits_free_head = kInvalidResource;
    logits_free_count = 0;
    for (std::size_t i = geom.logits_slot_count; i > 0; --i) {
      resource_push_free(logits_entries, {logits_free_head, logits_free_count},
                         static_cast<std::uint32_t>(i - 1U));
    }

    group_pools.clear();
    primary_paged_group_idx = kInvalidResource;
    fixed_group_idx = kInvalidResource;
    if (!geom.groups.empty()) {
      group_pools.resize(geom.groups.size());
      for (std::size_t g = 0; g < geom.groups.size(); ++g) {
        GroupPool& gp = group_pools[g];
        gp.geom = geom.groups[g];
        gp.entries.assign(gp.geom.capacity, BlockEntry{});
        gp.free_head = kInvalidResource;
        gp.free_count = 0;
        for (std::size_t i = gp.geom.capacity; i > 0; --i) {
          resource_push_free(gp.entries, {gp.free_head, gp.free_count},
                             static_cast<std::uint32_t>(i - 1U));
        }
        if (gp.geom.kind ==
                runtime::CachePhysicalGroupKind::kFullHistoryPages ||
            gp.geom.kind ==
                runtime::CachePhysicalGroupKind::kSlidingWindowPages) {
          if (primary_paged_group_idx == kInvalidResource) {
            primary_paged_group_idx = static_cast<std::uint32_t>(g);
          }
        } else if (gp.geom.kind ==
                   runtime::CachePhysicalGroupKind::kFixedCheckpointSlots) {
          if (fixed_group_idx == kInvalidResource) {
            fixed_group_idx = static_cast<std::uint32_t>(g);
          }
        }
      }
    } else if (geom.total_kv_blocks > 0) {
      group_pools.resize(1);
      GroupPool& gp = group_pools[0];
      gp.geom.group_id = 0;
      gp.geom.kind = runtime::CachePhysicalGroupKind::kFullHistoryPages;
      gp.geom.page_tokens = kv_block_tokens;
      gp.geom.capacity = geom.total_kv_blocks;
      gp.entries.assign(geom.total_kv_blocks, BlockEntry{});
      gp.free_head = kInvalidResource;
      gp.free_count = 0;
      for (std::size_t i = geom.total_kv_blocks; i > 0; --i) {
        resource_push_free(gp.entries, {gp.free_head, gp.free_count},
                           static_cast<std::uint32_t>(i - 1U));
      }
      primary_paged_group_idx = 0;
    }

    strict_physical_logits_bounds = geom.strict_physical_logits_bounds;
    for (Slot& s : slots) {
      if (!s.live && s.pin_count == 0) {
        reserve_slot_storage(s);
      }
    }
    for (const Slot& s : slots) {
      if (s.live && !s.handle.evicted) {
        retain_snapshot_resources_locked(s);
      }
    }
  }

  void add_pin_locked(std::uint32_t idx) noexcept {
    Slot& s = slots[idx];
    if (s.pin_count == 0 && s.live) {
      lru_unlink_locked(idx);
      const std::uint64_t toks = s.handle.processed_tokens;
      if (idle_unpinned_tokens_total >= toks) {
        idle_unpinned_tokens_total -= toks;
      } else {
        idle_unpinned_tokens_total = 0;
      }
      pinned_tokens_total += toks;
    }
    ++s.pin_count;
  }

  struct PinReleaseRef {
    std::uint32_t slot_idx = 0;
    std::uint64_t expected_id = 0;
  };

  void release_pin_locked(PinReleaseRef ref) noexcept {
    if (ref.slot_idx >= slots.size()) {
      return;
    }
    Slot& s = slots[ref.slot_idx];
    if (s.handle_id != ref.expected_id || s.pin_count == 0) {
      return;
    }
    --s.pin_count;
    if (s.pin_count == 0) {
      if (s.live) {
        const std::uint64_t toks = s.handle.processed_tokens;
        if (pinned_tokens_total >= toks) {
          pinned_tokens_total -= toks;
        } else {
          pinned_tokens_total = 0;
        }
        idle_unpinned_tokens_total += toks;
        lru_push_back_locked(ref.slot_idx);
      } else {
        push_free_locked(ref.slot_idx);
      }
    }
  }

  // --- O(1) Radix node, checkpoint node & partition helpers ----------------

  std::uint32_t alloc_radix_node_locked() noexcept {
    if (node_free_head == kInvalidNode) {
      return kInvalidNode;
    }
    const std::uint32_t idx = node_free_head;
    node_free_head = radix_nodes[idx].next_sibling;
    radix_nodes[idx] = RadixNode{};
    return idx;
  }

  void free_radix_node_locked(std::uint32_t idx) noexcept {
    radix_nodes[idx] = RadixNode{};
    radix_nodes[idx].next_sibling = node_free_head;
    node_free_head = idx;
  }

  std::uint32_t alloc_cp_node_locked() noexcept {
    if (cp_free_head == kInvalidCp) {
      return kInvalidCp;
    }
    const std::uint32_t idx = cp_free_head;
    cp_free_head = cp_nodes[idx].next;
    cp_nodes[idx] = CheckpointNode{};
    return idx;
  }

  void free_cp_node_locked(std::uint32_t idx) noexcept {
    cp_nodes[idx] = CheckpointNode{};
    cp_nodes[idx].next = cp_free_head;
    cp_free_head = idx;
  }

  struct NodeCpLink {
    std::uint32_t node_idx = kInvalidNode;
    std::uint32_t cp_idx = kInvalidCp;
  };

  void insert_cp_descending_locked(NodeCpLink link) noexcept {
    RadixNode& node = radix_nodes[link.node_idx];
    CheckpointNode& entry = cp_nodes[link.cp_idx];
    entry.node_idx = link.node_idx;
    std::uint32_t prev = kInvalidCp;
    std::uint32_t cur = node.cp_head;
    while (cur != kInvalidCp && cp_nodes[cur].pos > entry.pos) {
      prev = cur;
      cur = cp_nodes[cur].next;
    }
    entry.prev = prev;
    entry.next = cur;
    if (prev != kInvalidCp) {
      cp_nodes[prev].next = link.cp_idx;
    } else {
      node.cp_head = link.cp_idx;
    }
    if (cur != kInvalidCp) {
      cp_nodes[cur].prev = link.cp_idx;
    }
  }

  void unlink_cp_locked(std::uint32_t cp_idx) noexcept {
    CheckpointNode& entry = cp_nodes[cp_idx];
    if (entry.node_idx == kInvalidNode) {
      return;
    }
    RadixNode& node = radix_nodes[entry.node_idx];
    if (entry.prev != kInvalidCp) {
      cp_nodes[entry.prev].next = entry.next;
    } else {
      node.cp_head = entry.next;
    }
    if (entry.next != kInvalidCp) {
      cp_nodes[entry.next].prev = entry.prev;
    }
    entry.node_idx = kInvalidNode;
    entry.prev = kInvalidCp;
    entry.next = kInvalidCp;
  }

  struct NodeSlotRef {
    std::uint32_t node_idx = kInvalidNode;
    std::uint32_t slot_idx = kInvalidSlot;
  };

  void update_node_min_cont_locked(NodeSlotRef ref) noexcept {
    const Slot& s = slots[ref.slot_idx];
    if (!s.handle.usable_for_resume || s.handle.sparse_restore ||
        s.handle.continuous_min_position > s.handle.common_watermark) {
      return;
    }
    RadixNode& n = radix_nodes[ref.node_idx];
    if (n.min_cont_slot == kInvalidSlot ||
        s.handle.continuous_min_position < n.min_cont_min) {
      n.min_cont_slot = ref.slot_idx;
      n.min_cont_min = s.handle.continuous_min_position;
    }
  }

  void recompute_node_min_cont_locked(std::uint32_t node_idx) noexcept {
    RadixNode& n = radix_nodes[node_idx];
    n.min_cont_slot = kInvalidSlot;
    n.min_cont_min = std::numeric_limits<std::uint64_t>::max();
    for (std::uint32_t ep = n.endpoint_head; ep != kInvalidSlot;
         ep = slots[ep].ep_next) {
      update_node_min_cont_locked({.node_idx = node_idx, .slot_idx = ep});
    }
    for (std::uint32_t ch = n.first_child; ch != kInvalidNode;
         ch = radix_nodes[ch].next_sibling) {
      const RadixNode& cn = radix_nodes[ch];
      if (cn.min_cont_slot != kInvalidSlot &&
          (n.min_cont_slot == kInvalidSlot ||
           cn.min_cont_min < n.min_cont_min)) {
        n.min_cont_slot = cn.min_cont_slot;
        n.min_cont_min = cn.min_cont_min;
      }
    }
  }

  void attach_endpoint_locked(std::uint32_t node_idx,
                              std::uint32_t slot_idx) noexcept {
    RadixNode& n = radix_nodes[node_idx];
    Slot& s = slots[slot_idx];
    s.radix_node = node_idx;
    s.ep_prev = kInvalidSlot;
    s.ep_next = n.endpoint_head;
    if (n.endpoint_head != kInvalidSlot) {
      slots[n.endpoint_head].ep_prev = slot_idx;
    }
    n.endpoint_head = slot_idx;
    if (s.handle.has_next_token_logits &&
        s.handle.retained_logits_slot.has_value() &&
        s.handle.processed_tokens == static_cast<std::uint64_t>(n.depth)) {
      n.logits_endpoint_slot = slot_idx;
    }
    update_node_min_cont_locked({.node_idx = node_idx, .slot_idx = slot_idx});
  }

  std::uint32_t find_partition_locked(
      std::string_view scope,
      const SequenceExecutionIdentity& identity) const noexcept {
    if (scope.empty()) {
      return kInvalidPartition;
    }
    const std::uint64_t h = hash_partition_key(scope, identity);
    for (const std::uint32_t idx : active_partitions) {
      const ScopePartition& p = partitions[idx];
      if (p.key_hash == h && p.scope == scope && p.identity == identity) {
        return idx;
      }
    }
    return kInvalidPartition;
  }

  std::uint32_t find_or_create_partition_locked(
      std::string_view scope, const SequenceExecutionIdentity& identity) {
    const std::uint32_t existing = find_partition_locked(scope, identity);
    if (existing != kInvalidPartition) {
      return existing;
    }
    for (std::uint32_t i = 0; i < partitions.size(); ++i) {
      ScopePartition& p = partitions[i];
      if (!p.active) {
        if (!assign_identity_in_place(p.identity, identity) ||
            scope.size() > p.scope.capacity()) {
          return kInvalidPartition;
        }
        const std::uint32_t root = alloc_radix_node_locked();
        if (root == kInvalidNode) {
          return kInvalidPartition;
        }
        p.scope.assign(scope.data(), scope.size());
        p.key_hash = hash_partition_key(scope, identity);
        p.root_node = root;
        p.live_count = 0;
        p.mutation_epoch = ++global_epoch;
        p.active = true;
        active_partitions.push_back(i);
        return i;
      }
    }
    return kInvalidPartition;
  }

  void radix_insert_slot_locked(std::uint32_t slot_idx) {
    Slot& s = slots[slot_idx];
    if (!s.handle.immutable_shared || !s.handle.usable_for_resume ||
        s.max_usable_position == 0 || s.sharing_scope.empty()) {
      return;
    }
    const std::uint32_t part_idx =
        find_or_create_partition_locked(s.sharing_scope, s.identity);
    if (part_idx == kInvalidPartition) {
      return;
    }
    ScopePartition& part = partitions[part_idx];
    const auto key_len = static_cast<std::uint32_t>(s.max_usable_position);
    const std::span<const std::uint32_t> key =
        std::span<const std::uint32_t>(s.cached_tokens).first(key_len);

    s.partition_idx = part_idx;
    std::uint32_t cur = part.root_node;
    std::uint32_t ep_node = kInvalidNode;

    for (;;) {
      RadixNode& a = radix_nodes[cur];
      ++a.subtree_count;
      update_node_min_cont_locked({.node_idx = cur, .slot_idx = slot_idx});
      const std::uint32_t d = a.depth;
      if (d == key_len) {
        attach_endpoint_locked(cur, slot_idx);
        ep_node = cur;
        break;
      }

      std::uint32_t* link = &a.first_child;
      while (*link != kInvalidNode) {
        const RadixNode& cand = radix_nodes[*link];
        if (slots[cand.edge_slot].cached_tokens[d] == key[d]) {
          break;
        }
        link = &radix_nodes[*link].next_sibling;
      }

      if (*link == kInvalidNode) {
        const std::uint32_t leaf = alloc_radix_node_locked();
        if (leaf == kInvalidNode) {
          break;
        }
        RadixNode& lf = radix_nodes[leaf];
        lf.parent = cur;
        lf.depth = key_len;
        lf.edge_slot = slot_idx;
        lf.subtree_count = 1;
        *link = leaf;
        attach_endpoint_locked(leaf, slot_idx);
        ep_node = leaf;
        break;
      }

      const std::uint32_t child_idx = *link;
      RadixNode& b = radix_nodes[child_idx];
      const std::span<const std::uint32_t> edge_tokens =
          std::span<const std::uint32_t>(slots[b.edge_slot].cached_tokens)
              .first(b.depth);
      const auto p =
          static_cast<std::uint32_t>(lcp_tokens(edge_tokens, key, d));
      if (p < b.depth) {
        // Split edge cur -> child_idx at depth p.
        const std::uint32_t mid = alloc_radix_node_locked();
        if (mid == kInvalidNode) {
          break;
        }
        RadixNode& m = radix_nodes[mid];
        m.parent = cur;
        m.depth = p;
        m.edge_slot = b.edge_slot;
        m.subtree_count = b.subtree_count + 1U;
        m.min_cont_slot = b.min_cont_slot;
        m.min_cont_min = b.min_cont_min;
        m.first_child = child_idx;
        m.next_sibling = b.next_sibling;
        *link = mid;
        b.parent = mid;
        b.next_sibling = kInvalidNode;

        // Partition edge checkpoints on `b`: those with pos <= p move to `mid`.
        std::uint32_t cp = b.cp_head;
        while (cp != kInvalidCp) {
          const std::uint32_t next_cp = cp_nodes[cp].next;
          if (cp_nodes[cp].pos <= p) {
            unlink_cp_locked(cp);
            insert_cp_descending_locked({.node_idx = mid, .cp_idx = cp});
          }
          cp = next_cp;
        }
        update_node_min_cont_locked({.node_idx = mid, .slot_idx = slot_idx});

        if (p == key_len) {
          attach_endpoint_locked(mid, slot_idx);
          ep_node = mid;
          break;
        }
        const std::uint32_t leaf = alloc_radix_node_locked();
        if (leaf == kInvalidNode) {
          break;
        }
        RadixNode& lf = radix_nodes[leaf];
        lf.parent = mid;
        lf.depth = key_len;
        lf.edge_slot = slot_idx;
        lf.subtree_count = 1;
        lf.next_sibling = child_idx;
        radix_nodes[mid].first_child = leaf;
        attach_endpoint_locked(leaf, slot_idx);
        ep_node = leaf;
        break;
      }

      cur = child_idx;
    }

    // Attach discrete checkpoints onto their unique owning edge along the path
    // in a single bottom-up pass (`joint_checkpoints` is sorted descending).
    s.cp_node_indices.clear();
    if (ep_node != kInvalidNode && !s.joint_checkpoints.empty()) {
      std::uint32_t owner_node = ep_node;
      for (const std::uint64_t cp_pos : s.joint_checkpoints) {
        if (cp_pos == 0 || cp_pos > key_len) {
          continue;
        }
        while (owner_node != part.root_node) {
          const std::uint32_t par = radix_nodes[owner_node].parent;
          if (par == kInvalidNode || radix_nodes[par].depth < cp_pos) {
            break;
          }
          owner_node = par;
        }
        if (owner_node == part.root_node) {
          continue;
        }
        const std::uint32_t cp_idx = alloc_cp_node_locked();
        if (cp_idx == kInvalidCp) {
          break;
        }
        cp_nodes[cp_idx].pos = cp_pos;
        cp_nodes[cp_idx].slot_idx = slot_idx;
        insert_cp_descending_locked({.node_idx = owner_node, .cp_idx = cp_idx});
        s.cp_node_indices.push_back(cp_idx);
      }
    }

    ++part.live_count;
    part.mutation_epoch = ++global_epoch;
  }

  void radix_remove_slot_locked(std::uint32_t slot_idx) noexcept {
    Slot& s = slots[slot_idx];
    if (s.radix_node == kInvalidNode || s.partition_idx == kInvalidPartition) {
      s.radix_node = kInvalidNode;
      s.partition_idx = kInvalidPartition;
      return;
    }
    const std::uint32_t part_idx = s.partition_idx;
    ScopePartition& part = partitions[part_idx];

    // 1. Unlink all discrete checkpoints owned by this slot in O(k).
    for (const std::uint32_t cp_idx : s.cp_node_indices) {
      unlink_cp_locked(cp_idx);
      free_cp_node_locked(cp_idx);
    }
    s.cp_node_indices.clear();

    // 2. Unlink this slot from its endpoint node in O(1).
    const std::uint32_t ep_node = s.radix_node;
    {
      RadixNode& en = radix_nodes[ep_node];
      if (s.ep_prev != kInvalidSlot) {
        slots[s.ep_prev].ep_next = s.ep_next;
      } else {
        en.endpoint_head = s.ep_next;
      }
      if (s.ep_next != kInvalidSlot) {
        slots[s.ep_next].ep_prev = s.ep_prev;
      }
      s.ep_prev = kInvalidSlot;
      s.ep_next = kInvalidSlot;
      if (en.logits_endpoint_slot == slot_idx) {
        en.logits_endpoint_slot = kInvalidSlot;
        for (std::uint32_t ep = en.endpoint_head; ep != kInvalidSlot;
             ep = slots[ep].ep_next) {
          if (slots[ep].handle.has_next_token_logits &&
              slots[ep].handle.retained_logits_slot.has_value() &&
              slots[ep].handle.processed_tokens ==
                  static_cast<std::uint64_t>(en.depth)) {
            en.logits_endpoint_slot = ep;
            break;
          }
        }
      }
    }
    s.radix_node = kInvalidNode;
    s.partition_idx = kInvalidPartition;

    // 3. Walk bottom-up to root: decrement subtree_count, repair edge_slot and
    //    min_cont_slot, prune empty nodes, and merge unbranched runs.
    std::uint32_t cur = ep_node;
    while (cur != kInvalidNode) {
      RadixNode& n = radix_nodes[cur];
      if (n.subtree_count > 0) {
        --n.subtree_count;
      }
      const std::uint32_t par = n.parent;
      if (cur != part.root_node && n.subtree_count == 0) {
        std::uint32_t* link = &radix_nodes[par].first_child;
        while (*link != kInvalidNode && *link != cur) {
          link = &radix_nodes[*link].next_sibling;
        }
        if (*link == cur) {
          *link = n.next_sibling;
        }
        free_radix_node_locked(cur);
        cur = par;
        continue;
      }

      if (cur != part.root_node && n.edge_slot == slot_idx) {
        n.edge_slot = (n.endpoint_head != kInvalidSlot)
                          ? n.endpoint_head
                          : radix_nodes[n.first_child].edge_slot;
      }
      if (n.min_cont_slot == slot_idx) {
        recompute_node_min_cont_locked(cur);
      }

      if (cur != part.root_node && n.endpoint_head == kInvalidSlot &&
          n.first_child != kInvalidNode &&
          radix_nodes[n.first_child].next_sibling == kInvalidNode) {
        // Merge `cur` with its sole child `ch`. Every checkpoint on `cur` has
        // pos <= cur.depth < every checkpoint on `ch`, so `cur`'s descending
        // list appends directly to the tail of `ch`'s descending list.
        const std::uint32_t ch = n.first_child;
        RadixNode& cn = radix_nodes[ch];
        if (n.cp_head != kInvalidCp) {
          std::uint32_t cur_cp = n.cp_head;
          while (cur_cp != kInvalidCp) {
            cp_nodes[cur_cp].node_idx = ch;
            cur_cp = cp_nodes[cur_cp].next;
          }
          if (cn.cp_head == kInvalidCp) {
            cn.cp_head = n.cp_head;
          } else {
            std::uint32_t tail = cn.cp_head;
            while (cp_nodes[tail].next != kInvalidCp) {
              tail = cp_nodes[tail].next;
            }
            cp_nodes[tail].next = n.cp_head;
            cp_nodes[n.cp_head].prev = tail;
          }
          n.cp_head = kInvalidCp;
        }
        cn.parent = par;
        cn.next_sibling = n.next_sibling;
        std::uint32_t* link = &radix_nodes[par].first_child;
        while (*link != kInvalidNode && *link != cur) {
          link = &radix_nodes[*link].next_sibling;
        }
        if (*link == cur) {
          *link = ch;
        }
        free_radix_node_locked(cur);
      }
      cur = par;
    }

    if (part.live_count > 0) {
      --part.live_count;
    }
    part.mutation_epoch = ++global_epoch;
    if (part.live_count == 0) {
      if (part.root_node != kInvalidNode) {
        free_radix_node_locked(part.root_node);
        part.root_node = kInvalidNode;
      }
      part.active = false;
      const auto it = std::find(active_partitions.begin(),
                                active_partitions.end(), part_idx);
      if (it != active_partitions.end()) {
        *it = active_partitions.back();
        active_partitions.pop_back();
      }
    }
  }

  // --- Once-per-publication restore summary --------------------------------

  std::optional<std::uint32_t> resolve_owner_index_locked(
      std::uint32_t state_id, std::size_t hint_idx) const noexcept {
    if (hint_idx < state_layout.owners.size() &&
        state_layout.owners[hint_idx].primary_state_id == state_id) {
      return static_cast<std::uint32_t>(hint_idx);
    }
    const auto it = std::lower_bound(
        state_id_to_owner_idx.begin(), state_id_to_owner_idx.end(), state_id,
        [](const auto& entry, std::uint32_t id) { return entry.first < id; });
    if (it != state_id_to_owner_idx.end() && it->first == state_id) {
      return it->second;
    }
    return std::nullopt;
  }

  void summarize_slot_restore_locked(Slot& s) {
    SequenceCacheHandle& h = s.handle;
    s.joint_checkpoints.clear();
    h.usable_for_resume = false;
    h.sparse_restore = false;
    h.common_watermark = 0;
    h.continuous_min_position = 1;
    h.joint_checkpoints = {};
    s.max_usable_position = 0;

    if (h.processed_tokens == 0 || s.cached_tokens.empty()) {
      return;
    }

    if (state_layout.owners.empty()) {
      h.usable_for_resume = true;
      h.sparse_restore = false;
      h.common_watermark = h.processed_tokens;
      h.continuous_min_position = 1;
      s.max_usable_position = h.processed_tokens;
      return;
    }

    const std::size_t n_owners = state_layout.owners.size();
    std::fill(publish_owner_ptrs.begin(), publish_owner_ptrs.end(), nullptr);
    for (std::size_t i = 0; i < s.owner_views.size(); ++i) {
      const StateOwnerCheckpoint& oc = s.owner_views[i];
      const auto oidx = resolve_owner_index_locked(oc.state_id, i);
      if (oidx.has_value()) {
        publish_owner_ptrs[*oidx] = &oc;
      }
    }

    // Verify every distinct required owner in the prepared layout is present
    // within this snapshot. Missing required state makes the snapshot unusable.
    std::uint64_t common_wm = h.processed_tokens;
    for (std::size_t i = 0; i < n_owners; ++i) {
      if (publish_owner_ptrs[i] == nullptr) {
        return;
      }
      common_wm =
          std::min(common_wm, publish_owner_ptrs[i]->processed_position);
    }
    if (common_wm == 0) {
      return;
    }

    if (state_layout.all_uniform_full_history) {
      h.usable_for_resume = true;
      h.sparse_restore = false;
      h.common_watermark = common_wm;
      h.continuous_min_position = 1;
      s.max_usable_position = common_wm;
      return;
    }

    auto sliding_supports = [&](std::size_t owner_idx,
                                std::uint64_t pos) noexcept -> bool {
      const auto& spec = state_layout.owners[owner_idx];
      const auto& oc = *publish_owner_ptrs[owner_idx];
      if (pos > oc.processed_position) {
        return false;
      }
      if (pos == oc.processed_position ||
          has_checkpoint_value(oc.checkpoint_positions, pos)) {
        return true;
      }
      const std::uint64_t req_start =
          pos > spec.window_tokens ? (pos - spec.window_tokens) : 0ULL;
      return oc.earliest_retained_position <= req_start;
    };

    auto all_sliding_support = [&](std::uint64_t pos) noexcept -> bool {
      for (std::size_t i = 0; i < n_owners; ++i) {
        if (state_layout.owners[i].restore_rule ==
                runtime::StateRestoreRule::kSlidingWindow &&
            !sliding_supports(i, pos)) {
          return false;
        }
      }
      return true;
    };

    if (state_layout.sparse_checkpoint_owner_count > 0) {
      // If a fixed-checkpoint physical pool is configured, verify that this
      // snapshot retains live GPU checkpoint backing and restrict summarized
      // checkpoints to positions paired with a valid physical slot.
      const PhysicalGroupPages* fixed_view = nullptr;
      std::size_t fixed_pool_cap = 0;
      if (fixed_group_idx < group_pools.size()) {
        const GroupPool& fgp = group_pools[fixed_group_idx];
        fixed_pool_cap = fgp.entries.size();
        for (const PhysicalGroupPages& v : s.retained_group_views) {
          if (v.physical_group_id == fgp.geom.group_id) {
            fixed_view = &v;
            break;
          }
        }
        bool has_live_backing = false;
        if (fixed_view != nullptr) {
          for (const PhysicalCheckpointSlot cs : fixed_view->checkpoint_slots) {
            if (cs.slot_id < fixed_pool_cap) {
              has_live_backing = true;
              break;
            }
          }
          if (!has_live_backing &&
              fixed_view->fixed_checkpoint_slot.has_value() &&
              *fixed_view->fixed_checkpoint_slot < fixed_pool_cap &&
              fixed_view->checkpoint_position > 0) {
            has_live_backing = true;
          }
        } else if (s.handle.backing_id != 0) {
          has_live_backing = true;
        }
        if (!has_live_backing) {
          return;
        }
      }
      auto position_has_fixed_slot = [&](std::uint64_t pos) noexcept -> bool {
        if (fixed_view == nullptr) {
          return true;
        }
        if (!fixed_view->checkpoint_slots.empty()) {
          for (const PhysicalCheckpointSlot cs : fixed_view->checkpoint_slots) {
            if (cs.position == pos && cs.slot_id < fixed_pool_cap) {
              return true;
            }
          }
          return false;
        }
        return fixed_view->fixed_checkpoint_slot.has_value() &&
               *fixed_view->fixed_checkpoint_slot < fixed_pool_cap &&
               fixed_view->checkpoint_position == pos;
      };
      // Intersect explicit saved checkpoints across all FixedTensorState owners
      // and filter by common_wm, exact fixed-slot backing, and sliding-window
      // rules.
      std::size_t first_sparse = n_owners;
      for (std::size_t i = 0; i < n_owners; ++i) {
        if (state_layout.owners[i].restore_rule ==
            runtime::StateRestoreRule::kSparseCheckpoint) {
          first_sparse = i;
          break;
        }
      }
      publish_candidates.clear();
      const auto& first_cps =
          publish_owner_ptrs[first_sparse]->checkpoint_positions;
      for (const std::uint64_t cp : first_cps) {
        if (cp == 0 || cp > common_wm || !position_has_fixed_slot(cp)) {
          continue;
        }
        bool ok = true;
        for (std::size_t i = first_sparse + 1U; i < n_owners; ++i) {
          if (state_layout.owners[i].restore_rule ==
                  runtime::StateRestoreRule::kSparseCheckpoint &&
              !has_checkpoint_value(publish_owner_ptrs[i]->checkpoint_positions,
                                    cp)) {
            ok = false;
            break;
          }
        }
        if (ok && all_sliding_support(cp)) {
          publish_candidates.push_back(cp);
        }
      }
      std::sort(publish_candidates.begin(), publish_candidates.end(),
                std::greater<std::uint64_t>{});
      publish_candidates.erase(
          std::unique(publish_candidates.begin(), publish_candidates.end()),
          publish_candidates.end());

      const std::size_t keep =
          std::min(publish_candidates.size(), s.joint_checkpoints.capacity());
      s.joint_checkpoints.assign(
          publish_candidates.begin(),
          publish_candidates.begin() + static_cast<std::ptrdiff_t>(keep));
      h.common_watermark = common_wm;
      h.sparse_restore = true;
      h.continuous_min_position = std::numeric_limits<std::uint64_t>::max();
      h.joint_checkpoints = s.joint_checkpoints;
      h.usable_for_resume = !s.joint_checkpoints.empty();
      s.max_usable_position =
          h.usable_for_resume ? s.joint_checkpoints.front() : 0ULL;
      return;
    }

    // FullHistory + SlidingWindow (no sparse fixed-state owners).
    std::uint64_t cont_min = 1ULL;
    for (std::size_t i = 0; i < n_owners; ++i) {
      const auto& spec = state_layout.owners[i];
      if (spec.restore_rule != runtime::StateRestoreRule::kSlidingWindow) {
        continue;
      }
      const auto& oc = *publish_owner_ptrs[i];
      if (oc.earliest_retained_position > 0) {
        cont_min =
            std::max(cont_min, saturating_add_u64(oc.earliest_retained_position,
                                                  spec.window_tokens));
      }
    }

    // Collect any discrete jointly-supported positions below `cont_min`
    // (explicit sliding-window checkpoints or exact owner processed positions).
    publish_candidates.clear();
    if (cont_min > 1ULL) {
      const std::uint64_t discrete_cap = std::min(cont_min - 1ULL, common_wm);
      for (std::size_t i = 0; i < n_owners; ++i) {
        if (state_layout.owners[i].restore_rule !=
            runtime::StateRestoreRule::kSlidingWindow) {
          continue;
        }
        const auto& oc = *publish_owner_ptrs[i];
        if (oc.processed_position > 0 &&
            oc.processed_position <= discrete_cap &&
            all_sliding_support(oc.processed_position)) {
          publish_candidates.push_back(oc.processed_position);
        }
        for (const std::uint64_t cp : oc.checkpoint_positions) {
          if (cp > 0 && cp <= discrete_cap && all_sliding_support(cp)) {
            publish_candidates.push_back(cp);
          }
        }
      }
      std::sort(publish_candidates.begin(), publish_candidates.end(),
                std::greater<std::uint64_t>{});
      publish_candidates.erase(
          std::unique(publish_candidates.begin(), publish_candidates.end()),
          publish_candidates.end());
      const std::size_t keep =
          std::min(publish_candidates.size(), s.joint_checkpoints.capacity());
      s.joint_checkpoints.assign(
          publish_candidates.begin(),
          publish_candidates.begin() + static_cast<std::ptrdiff_t>(keep));
    }

    const bool has_continuous = (cont_min <= common_wm);
    h.common_watermark = common_wm;
    h.sparse_restore = false;
    h.continuous_min_position = cont_min;
    h.joint_checkpoints = s.joint_checkpoints;
    h.usable_for_resume = has_continuous || !s.joint_checkpoints.empty();
    s.max_usable_position =
        has_continuous
            ? common_wm
            : (s.joint_checkpoints.empty() ? 0ULL
                                           : s.joint_checkpoints.front());
  }

  // --- O(1) / O(k) resume evaluation from published summary ----------------

  static std::size_t best_resume_for_slot(const Slot& s, std::size_t prompt_len,
                                          std::size_t match_len,
                                          bool allow_retained_logits,
                                          std::size_t strict_logits_bound,
                                          bool& out_uses_logits) noexcept {
    out_uses_logits = false;
    const SequenceCacheHandle& h = s.handle;
    if (!h.usable_for_resume || match_len == 0 || prompt_len == 0) {
      return 0;
    }
    std::size_t upper = std::min<std::size_t>(
        match_len, static_cast<std::size_t>(s.max_usable_position));
    if (upper == 0) {
      return 0;
    }
    const bool logits_slot_backed =
        h.retained_logits_slot.has_value() &&
        (strict_logits_bound == 0 ||
         *h.retained_logits_slot < strict_logits_bound);
    const bool exact_logits =
        allow_retained_logits && h.has_next_token_logits &&
        logits_slot_backed &&
        static_cast<std::uint64_t>(prompt_len) == h.processed_tokens;
    if (upper == prompt_len && !exact_logits) {
      if (prompt_len <= 1U) {
        return 0;
      }
      upper = prompt_len - 1U;
    }

    std::size_t pos = 0;
    if (!h.sparse_restore) {
      if (upper >= h.continuous_min_position &&
          h.continuous_min_position <= h.common_watermark) {
        pos = std::min<std::size_t>(
            upper, static_cast<std::size_t>(h.common_watermark));
      } else {
        for (const std::uint64_t cp : s.joint_checkpoints) {
          if (cp <= upper) {
            pos = static_cast<std::size_t>(cp);
            break;
          }
        }
      }
    } else {
      for (const std::uint64_t cp : s.joint_checkpoints) {
        if (cp <= upper) {
          pos = static_cast<std::size_t>(cp);
          break;
        }
      }
    }

    if (pos == prompt_len && exact_logits) {
      out_uses_logits = true;
    }
    return pos;
  }

  struct PlanSpec {
    std::size_t prompt_len = 0;
    std::size_t common_match = 0;
    std::size_t resume_pos = 0;
    bool uses_logits = false;
  };

  static ResumePlan make_plan_from_slot(const Slot& s, PlanSpec spec) noexcept {
    ResumePlan plan;
    plan.common_prefix_tokens = spec.common_match;
    plan.resume_position = spec.resume_pos;
    plan.replay_tokens = spec.prompt_len - spec.resume_pos;
    plan.full_recompute = (spec.resume_pos == 0);
    plan.shared_prefix_hit = (spec.resume_pos > 0 && s.handle.immutable_shared);
    plan.uses_retained_logits = (spec.resume_pos > 0 && spec.uses_logits);
    if (plan.uses_retained_logits) {
      plan.retained_logits_slot = s.handle.retained_logits_slot;
    }
    plan.source_handle_id = spec.resume_pos > 0 ? s.handle.handle_id : 0ULL;
    return plan;
  }

  // --- Slot lookup & eviction ----------------------------------------------

  Slot* find_live_slot_locked(std::uint64_t id,
                              std::uint32_t* out_idx = nullptr) noexcept {
    const auto idx =
        decode_slot_index({.handle_id = id, .slot_count = slots.size()});
    if (!idx.has_value()) {
      return nullptr;
    }
    Slot& s = slots[*idx];
    if (!s.live || s.handle_id != id) {
      return nullptr;
    }
    if (out_idx != nullptr) {
      *out_idx = static_cast<std::uint32_t>(*idx);
    }
    return &s;
  }

  const Slot* find_live_slot_locked(
      std::uint64_t id, std::uint32_t* out_idx = nullptr) const noexcept {
    const auto idx =
        decode_slot_index({.handle_id = id, .slot_count = slots.size()});
    if (!idx.has_value()) {
      return nullptr;
    }
    const Slot& s = slots[*idx];
    if (!s.live || s.handle_id != id) {
      return nullptr;
    }
    if (out_idx != nullptr) {
      *out_idx = static_cast<std::uint32_t>(*idx);
    }
    return &s;
  }

  void evict_live_unpinned_slot_locked(std::uint32_t idx) noexcept {
    Slot& s = slots[idx];
    if (!s.live || s.pin_count > 0) {
      return;
    }
    lru_unlink_locked(idx);
    radix_remove_slot_locked(idx);
    release_snapshot_resources_locked(s);
    const std::uint64_t toks = s.handle.processed_tokens;
    if (idle_unpinned_tokens_total >= toks) {
      idle_unpinned_tokens_total -= toks;
    } else {
      idle_unpinned_tokens_total = 0;
    }
    s.handle.evicted = true;
    s.live = false;
    s.handle_id = 0;
    if (live_entries > 0) {
      --live_entries;
    }
    push_free_locked(idx);
  }

  std::uint32_t acquire_reusable_slot_locked(
      std::uint64_t replaceable_private_handle_id = 0) noexcept {
    const std::uint32_t free_idx = pop_free_locked();
    if (free_idx != kInvalidSlot) {
      return free_idx;
    }
    if (replaceable_private_handle_id != 0) {
      std::uint32_t rep_idx = kInvalidSlot;
      Slot* rep =
          find_live_slot_locked(replaceable_private_handle_id, &rep_idx);
      if (rep != nullptr && rep->pin_count == 0 &&
          !rep->handle.immutable_shared) {
        evict_live_unpinned_slot_locked(rep_idx);
        return pop_free_locked();
      }
    }
    if (lru_head != kInvalidSlot) {
      const std::uint32_t victim = lru_head;
      evict_live_unpinned_slot_locked(victim);
      return pop_free_locked();
    }
    return kInvalidSlot;
  }

  enum class PopulateStatus : std::uint8_t {
    kOk,
    kExhausted,
    kUpdateTooLarge,
    kCheckpointsTooLarge,
    kIdentityTooLarge,
    kResourceBusy,
  };

  std::pair<std::uint32_t, PopulateStatus> try_populate_locked(
      bool shared, std::string_view sharing_scope,
      const SequenceExecutionIdentity& identity,
      const SequenceCacheUpdate& update,
      std::uint64_t replaceable_private_handle_id = 0) {
    if (sharing_scope.size() > kSharingScopeCap ||
        update.cached_tokens.size() > reserved_tokens_cap ||
        update.state_owners.size() > reserved_owners_cap ||
        update.retained_block_ids.size() > max_blocks_per_entry ||
        update.retained_group_pages.size() >
            std::max<std::size_t>(4U, group_pools.size())) {
      return {kInvalidSlot, PopulateStatus::kUpdateTooLarge};
    }
    const bool backed_logits =
        update.has_next_token_logits && update.retained_logits_slot.has_value();
    if (shared) {
      // External shared publication cannot alias a page, fixed checkpoint slot,
      // or retained-logits slot currently owned as an exclusive writable
      // destination by an active turn.
      if (!update.retained_group_pages.empty()) {
        for (const PhysicalGroupPages& gp_upd : update.retained_group_pages) {
          const GroupPool* gp =
              find_group_pool_locked(gp_upd.physical_group_id);
          if (gp == nullptr) {
            continue;
          }
          for (const std::uint32_t id : gp_upd.page_ids) {
            if (id < gp->entries.size() && gp->entries[id].active_writer) {
              return {kInvalidSlot, PopulateStatus::kResourceBusy};
            }
          }
          for (const PhysicalCheckpointSlot cs : gp_upd.checkpoint_slots) {
            if (cs.slot_id < gp->entries.size() &&
                gp->entries[cs.slot_id].active_writer) {
              return {kInvalidSlot, PopulateStatus::kResourceBusy};
            }
          }
          if (const auto fslot = gp_upd.fixed_checkpoint_slot;
              fslot.has_value() && *fslot < gp->entries.size() &&
              gp->entries[*fslot].active_writer) {
            return {kInvalidSlot, PopulateStatus::kResourceBusy};
          }
        }
      } else if (primary_paged_group_idx < group_pools.size()) {
        const GroupPool& gp = group_pools[primary_paged_group_idx];
        for (const std::uint32_t b : update.retained_block_ids) {
          if (b < gp.entries.size() && gp.entries[b].active_writer) {
            return {kInvalidSlot, PopulateStatus::kResourceBusy};
          }
        }
      }
      if (backed_logits &&
          *update.retained_logits_slot < logits_entries.size() &&
          logits_entries[*update.retained_logits_slot].active_writer) {
        return {kInvalidSlot, PopulateStatus::kResourceBusy};
      }
    }
    const std::size_t cp_cap =
        std::max<std::size_t>(reserved_checkpoints_cap, 8U);
    for (const auto& owner : update.state_owners) {
      if (owner.checkpoint_positions.size() > cp_cap) {
        return {kInvalidSlot, PopulateStatus::kCheckpointsTooLarge};
      }
    }

    const std::uint32_t slot_idx =
        acquire_reusable_slot_locked(replaceable_private_handle_id);
    if (slot_idx == kInvalidSlot) {
      return {kInvalidSlot, PopulateStatus::kExhausted};
    }
    Slot& slot = slots[slot_idx];
    if (sharing_scope.size() > slot.sharing_scope.capacity() ||
        update.cached_tokens.size() > slot.cached_tokens.capacity() ||
        update.retained_block_ids.size() > slot.retained_block_ids.capacity() ||
        update.retained_group_pages.size() >
            slot.retained_group_page_storage.size() ||
        update.retained_group_pages.size() >
            slot.retained_group_views.capacity() ||
        update.state_owners.size() > slot.owner_views.capacity() ||
        update.state_owners.size() > slot.owner_checkpoints.size()) {
      push_free_locked(slot_idx);
      return {kInvalidSlot, PopulateStatus::kUpdateTooLarge};
    }
    for (std::size_t g = 0; g < update.retained_group_pages.size(); ++g) {
      if (update.retained_group_pages[g].page_ids.size() >
              slot.retained_group_page_storage[g].capacity() ||
          update.retained_group_pages[g].checkpoint_slots.size() >
              slot.retained_group_checkpoint_storage[g].capacity()) {
        push_free_locked(slot_idx);
        return {kInvalidSlot, PopulateStatus::kUpdateTooLarge};
      }
    }
    for (std::size_t i = 0; i < update.state_owners.size(); ++i) {
      if (update.state_owners[i].checkpoint_positions.size() >
          slot.owner_checkpoints[i].capacity()) {
        push_free_locked(slot_idx);
        return {kInvalidSlot, PopulateStatus::kCheckpointsTooLarge};
      }
    }
    if (!assign_identity_in_place(slot.identity, identity)) {
      push_free_locked(slot_idx);
      return {kInvalidSlot, PopulateStatus::kIdentityTooLarge};
    }

    const std::uint64_t new_id = make_handle_id(next_generation++, slot_idx);
    slot.sharing_scope.assign(sharing_scope.data(), sharing_scope.size());
    slot.cached_tokens.assign(update.cached_tokens.begin(),
                              update.cached_tokens.end());
    slot.retained_block_ids.assign(update.retained_block_ids.begin(),
                                   update.retained_block_ids.end());
    slot.retained_group_views.clear();
    for (std::size_t g = 0; g < update.retained_group_pages.size(); ++g) {
      const auto& src = update.retained_group_pages[g];
      auto& dst_ids = slot.retained_group_page_storage[g];
      auto& dst_cps = slot.retained_group_checkpoint_storage[g];
      dst_ids.assign(src.page_ids.begin(), src.page_ids.end());
      dst_cps.assign(src.checkpoint_slots.begin(), src.checkpoint_slots.end());
      slot.retained_group_views.push_back(
          PhysicalGroupPages{.physical_group_id = src.physical_group_id,
                             .base_logical_page = src.base_logical_page,
                             .page_ids = dst_ids,
                             .fixed_checkpoint_slot = src.fixed_checkpoint_slot,
                             .checkpoint_position = src.checkpoint_position,
                             .checkpoint_slots = dst_cps});
    }
    if (slot.retained_block_ids.empty() && !slot.retained_group_views.empty() &&
        primary_paged_group_idx < group_pools.size()) {
      const std::uint32_t prim_gid =
          group_pools[primary_paged_group_idx].geom.group_id;
      for (const PhysicalGroupPages& v : slot.retained_group_views) {
        if (v.physical_group_id == prim_gid &&
            v.page_ids.size() <= slot.retained_block_ids.capacity()) {
          slot.retained_block_ids.assign(v.page_ids.begin(), v.page_ids.end());
          break;
        }
      }
    }
    slot.owner_views.clear();
    for (std::size_t i = 0; i < update.state_owners.size(); ++i) {
      const auto& src = update.state_owners[i];
      auto& cps = slot.owner_checkpoints[i];
      cps.assign(src.checkpoint_positions.begin(),
                 src.checkpoint_positions.end());
      slot.owner_views.push_back(StateOwnerCheckpoint{
          .state_id = src.state_id,
          .processed_position = src.processed_position,
          .checkpoint_positions = cps,
          .earliest_retained_position = src.earliest_retained_position});
    }

    SequenceCacheHandle& h = slot.handle;
    h.handle_id = new_id;
    h.sharing_scope = slot.sharing_scope;
    h.execution_identity = &slot.identity;
    h.immutable_shared = shared;
    h.evicted = false;
    h.cached_tokens = slot.cached_tokens;
    h.processed_tokens = std::min<std::uint64_t>(
        update.processed_tokens,
        static_cast<std::uint64_t>(slot.cached_tokens.size()));
    h.has_next_token_logits = backed_logits;
    h.retained_logits_slot =
        backed_logits ? update.retained_logits_slot : std::nullopt;
    h.state_owners = slot.owner_views;
    h.storage_generation = update.storage_generation;
    h.backing_id = update.backing_id;
    h.retained_block_ids = slot.retained_block_ids;
    h.retained_group_pages = slot.retained_group_views;

    slot.handle_id = new_id;
    slot.pin_count = 0;
    slot.live = true;
    ++live_entries;
    idle_unpinned_tokens_total += h.processed_tokens;
    retain_snapshot_resources_locked(slot);
    lru_push_back_locked(slot_idx);

    summarize_slot_restore_locked(slot);
    if (shared && h.usable_for_resume && slot.max_usable_position > 0) {
      radix_insert_slot_locked(slot_idx);
    }

#ifdef METALLM_DIAGNOSTICS
    if (live_entries > peak_live_entries) {
      peak_live_entries = live_entries;
    }
#endif
    return {slot_idx, PopulateStatus::kOk};
  }

  // --- Ranked top-K candidate accumulator (stack-allocated, zero heap) -----

  static constexpr std::size_t kMaxRankedCandidates = 16U;

  struct RankedList {
    std::array<CandidateRank, kMaxRankedCandidates> items{};
    std::size_t count = 0;
    std::size_t limit = 1;
    std::size_t strict_logits_bound = 0;

    static bool better_than(const CandidateRank& a,
                            const CandidateRank& b) noexcept {
      if (a.cand.resume_position != b.cand.resume_position) {
        return a.cand.resume_position > b.cand.resume_position;
      }
      if (a.is_private != b.is_private) {
        return a.is_private;
      }
      return a.cand.common_prefix_tokens > b.cand.common_prefix_tokens;
    }

    void consider(std::uint32_t slot_idx, const Slot& s, std::size_t prompt_len,
                  std::size_t match_len, bool is_private,
                  bool allow_retained_logits,
                  std::span<const std::uint64_t> excluded) noexcept {
      if (is_handle_excluded(excluded, s.handle_id)) {
        return;
      }
      bool uses_logits = false;
      const std::size_t pos =
          best_resume_for_slot(s, prompt_len, match_len, allow_retained_logits,
                               strict_logits_bound, uses_logits);
      if (pos == 0) {
        return;
      }
      CandidateRank cr;
      cr.slot_idx = slot_idx;
      cr.is_private = is_private;
      cr.cand.handle_id = s.handle_id;
      cr.cand.common_prefix_tokens = match_len;
      cr.cand.resume_position = pos;
      cr.cand.replay_tokens = prompt_len - pos;
      cr.cand.shared_prefix_hit = s.handle.immutable_shared;
      cr.cand.uses_retained_logits = uses_logits;
      cr.cand.retained_logits_slot =
          uses_logits ? s.handle.retained_logits_slot : std::nullopt;

      // Deduplicate by handle_id (keep better match if seen twice on path).
      for (std::size_t i = 0; i < count; ++i) {
        if (items[i].cand.handle_id == cr.cand.handle_id) {
          if (better_than(cr, items[i])) {
            items[i] = cr;
            while (i > 0 && better_than(items[i], items[i - 1])) {
              std::swap(items[i], items[i - 1]);
              --i;
            }
          }
          return;
        }
      }

      if (count < limit) {
        items[count] = cr;
        std::size_t i = count++;
        while (i > 0 && better_than(items[i], items[i - 1])) {
          std::swap(items[i], items[i - 1]);
          --i;
        }
      } else if (limit > 0 && better_than(cr, items[limit - 1])) {
        items[limit - 1] = cr;
        std::size_t i = limit - 1;
        while (i > 0 && better_than(items[i], items[i - 1])) {
          std::swap(items[i], items[i - 1]);
          --i;
        }
      }
    }

    std::size_t best_pos() const noexcept {
      return count > 0 ? items[0].cand.resume_position : 0U;
    }
  };

  void walk_shared_partition_locked(
      std::uint32_t part_idx, std::span<const std::uint32_t> prompt_tokens,
      bool allow_retained_logits, std::span<const std::uint64_t> excluded,
      RankedList& ranked) const noexcept {
    const ScopePartition& part = partitions[part_idx];
    if (!part.active || part.root_node == kInvalidNode ||
        prompt_tokens.empty()) {
      return;
    }
    const std::size_t prompt_len = prompt_tokens.size();
    const bool want_multiple = ranked.limit > 1U || !excluded.empty();

    std::uint32_t cur = part.root_node;
    for (;;) {
      const RadixNode& a = radix_nodes[cur];
      const std::size_t d = a.depth;
      if (d >= prompt_len) {
        break;
      }

      std::uint32_t child = a.first_child;
      while (child != kInvalidNode &&
             slots[radix_nodes[child].edge_slot].cached_tokens[d] !=
                 prompt_tokens[d]) {
        child = radix_nodes[child].next_sibling;
      }
      if (child == kInvalidNode) {
        break;
      }

      const RadixNode& b = radix_nodes[child];
      const std::span<const std::uint32_t> edge_tokens =
          std::span<const std::uint32_t>(slots[b.edge_slot].cached_tokens)
              .first(b.depth);
      const std::size_t p = lcp_tokens(edge_tokens, prompt_tokens, d);

      // 1. Best continuous snapshot in `b`'s subtree (O(1)).
      if (b.min_cont_slot != kInvalidSlot) {
        if (!is_handle_excluded(excluded, slots[b.min_cont_slot].handle_id)) {
          ranked.consider(b.min_cont_slot, slots[b.min_cont_slot], prompt_len,
                          p, /*is_private=*/false, allow_retained_logits,
                          excluded);
        } else {
          // Rare fallback only when the subtree's primary representative is
          // explicitly excluded: find any non-excluded continuous snapshot
          // under `child` without heap allocation.
          std::uint32_t probe = child;
          while (probe != kInvalidNode) {
            const RadixNode& pn = radix_nodes[probe];
            for (std::uint32_t ep = pn.endpoint_head; ep != kInvalidSlot;
                 ep = slots[ep].ep_next) {
              ranked.consider(ep, slots[ep], prompt_len, p,
                              /*is_private=*/false, allow_retained_logits,
                              excluded);
            }
            std::uint32_t next_probe = kInvalidNode;
            for (std::uint32_t gc = pn.first_child; gc != kInvalidNode;
                 gc = radix_nodes[gc].next_sibling) {
              const std::uint32_t gs = radix_nodes[gc].min_cont_slot;
              if (gs == kInvalidSlot) {
                continue;
              }
              if (!is_handle_excluded(excluded, slots[gs].handle_id)) {
                ranked.consider(gs, slots[gs], prompt_len, p,
                                /*is_private=*/false, allow_retained_logits,
                                excluded);
              } else {
                next_probe = gc;
              }
            }
            probe = next_probe;
          }
        }
        if (want_multiple) {
          for (std::uint32_t ep = b.endpoint_head; ep != kInvalidSlot;
               ep = slots[ep].ep_next) {
            ranked.consider(ep, slots[ep], prompt_len, p, /*is_private=*/false,
                            allow_retained_logits, excluded);
          }
          for (std::uint32_t gc = b.first_child; gc != kInvalidNode;
               gc = radix_nodes[gc].next_sibling) {
            const std::uint32_t gc_slot = radix_nodes[gc].min_cont_slot;
            if (gc_slot != kInvalidSlot) {
              ranked.consider(gc_slot, slots[gc_slot], prompt_len, p,
                              /*is_private=*/false, allow_retained_logits,
                              excluded);
            }
          }
        }
      }

      // 2. Exact prompt-end logits hit at endpoint `b.depth == prompt_len`.
      if (allow_retained_logits && p == prompt_len && p == b.depth &&
          b.logits_endpoint_slot != kInvalidSlot) {
        ranked.consider(b.logits_endpoint_slot, slots[b.logits_endpoint_slot],
                        prompt_len, p, /*is_private=*/false,
                        allow_retained_logits, excluded);
        if (want_multiple) {
          for (std::uint32_t ep = b.endpoint_head; ep != kInvalidSlot;
               ep = slots[ep].ep_next) {
            ranked.consider(ep, slots[ep], prompt_len, p, /*is_private=*/false,
                            allow_retained_logits, excluded);
          }
        }
      }

      // 3. Discrete checkpoints strictly inside edge `(d, b.depth]` (sorted
      //    descending by `cp.pos`).
      for (std::uint32_t cp = b.cp_head; cp != kInvalidCp;
           cp = cp_nodes[cp].next) {
        const CheckpointNode& cn = cp_nodes[cp];
        if (cn.pos > p) {
          continue;
        }
        if (!want_multiple && cn.pos <= ranked.best_pos()) {
          break;
        }
        ranked.consider(cn.slot_idx, slots[cn.slot_idx], prompt_len, p,
                        /*is_private=*/false, allow_retained_logits, excluded);
      }

      if (p < b.depth || p == prompt_len) {
        break;
      }
      cur = child;
    }
  }

  std::size_t max_entries = 64;
  std::size_t reserved_tokens_cap = 0;
  std::size_t reserved_owners_cap = 0;
  std::size_t reserved_checkpoints_cap = 8;
  std::size_t summary_cp_cap = 16;
  std::size_t max_blocks_per_entry = 0;
  std::uint64_t next_generation = 1;
  std::uint64_t global_epoch = 1;
  std::size_t live_entries = 0;
  std::uint64_t pinned_tokens_total = 0;
  std::uint64_t idle_unpinned_tokens_total = 0;
#ifdef METALLM_DIAGNOSTICS
  std::size_t peak_live_entries = 0;
#endif
  std::size_t backing_free_count = 0;
  std::uint64_t next_backing_gen = 1;
  std::size_t logits_free_count = 0;

  std::vector<std::pair<std::uint32_t, std::uint32_t>> state_id_to_owner_idx;
  // Preallocated publish-time scratch (protected by `mutex`, zero heap allocs).
  std::vector<const StateOwnerCheckpoint*> publish_owner_ptrs;
  std::vector<std::uint64_t> publish_candidates;
  std::vector<Slot> slots;
  std::vector<ScopePartition> partitions;
  std::vector<std::uint32_t> active_partitions;
  std::vector<RadixNode> radix_nodes;
  std::vector<CheckpointNode> cp_nodes;
  // Unified O(1) physical backing-slice, multi-group page/checkpoint slot, and
  // retained-logits ledgers (configured once at engine initialization; zero
  // steady-state allocations).
  std::vector<BackingSliceEntry> backing_slices;
  std::vector<GroupPool> group_pools;
  std::vector<LogitsSlotEntry> logits_entries;

  mutable std::mutex mutex;
  runtime::PreparedStateLayout state_layout;

  std::uint32_t kv_block_tokens = 16;
  std::uint32_t free_head = kInvalidSlot;
  std::uint32_t lru_head = kInvalidSlot;
  std::uint32_t lru_tail = kInvalidSlot;
  std::uint32_t node_free_head = kInvalidNode;
  std::uint32_t cp_free_head = kInvalidCp;
  std::uint32_t backing_free_head = kInvalidResource;
  std::uint32_t primary_paged_group_idx = kInvalidResource;
  std::uint32_t fixed_group_idx = kInvalidResource;
  std::uint32_t logits_free_head = kInvalidResource;
  bool strict_physical_logits_bounds = false;
};

// --- SequenceCachePool::Lease ----------------------------------------------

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
    pool_->release_pin_locked(
        {.slot_idx = static_cast<std::uint32_t>(slot_index_),
         .expected_id = id_});
  }
  pool_.reset();
  slot_index_ = 0;
  id_ = 0;
  handle_ = nullptr;
}

// --- SequenceCachePool -----------------------------------------------------

SequenceCachePool::SequenceCachePool(std::size_t max_entries)
    : SequenceCachePool(Config{.max_entries = max_entries}) {}

SequenceCachePool::SequenceCachePool(Config config)
    : state_(std::make_shared<Lease::State>(std::move(config))) {}

void SequenceCachePool::reserve_storage(std::size_t max_tokens_per_entry,
                                        std::size_t max_state_owners,
                                        std::size_t max_checkpoints_per_owner,
                                        std::uint32_t kv_block_tokens) {
  const std::scoped_lock lock(state_->mutex);
  state_->reserve_storage_locked(
      Lease::State::ReserveParams{.tokens_cap = max_tokens_per_entry,
                                  .owners_cap = max_state_owners,
                                  .checkpoints_cap = max_checkpoints_per_owner,
                                  .block_tokens = kv_block_tokens});
}

void SequenceCachePool::bind_state_layout(
    const runtime::PreparedStateLayout& layout) {
  const std::scoped_lock lock(state_->mutex);
  state_->bind_state_layout_locked(layout);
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
  const auto [slot_idx, status] = state_->try_populate_locked(
      /*shared=*/true, sharing_scope, identity, update);
  switch (status) {
    case Lease::State::PopulateStatus::kOk:
      return state_->slots[slot_idx].handle_id;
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
    case Lease::State::PopulateStatus::kResourceBusy:
      return internal::fail_static(
          kStage, ErrorCode::kBusy,
          "shared prefix references a block or retained-logits slot owned by "
          "an active writer",
          Retryability::kTransient);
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
  const auto [slot_idx, status] = state_->try_populate_locked(
      /*shared=*/false, {}, identity, update, replaceable_private_handle_id);
  if (status != Lease::State::PopulateStatus::kOk || slot_idx == kInvalidSlot) {
    return std::nullopt;
  }
  return state_->slots[slot_idx].handle_id;
}

SequenceCachePool::Lease SequenceCachePool::pin(std::uint64_t handle_id) const {
  if (handle_id == 0) {
    return {};
  }
  const std::scoped_lock lock(state_->mutex);
  std::uint32_t idx = kInvalidSlot;
  auto* slot = state_->find_live_slot_locked(handle_id, &idx);
  if (slot == nullptr || slot->handle.evicted) {
    return {};
  }
  state_->add_pin_locked(idx);
  return Lease(state_, idx, &slot->handle);
}

SequenceCachePool::PinnedResume SequenceCachePool::select_and_pin(
    const SelectOptions& options) const {
  METALLM_DIAG_PHASE(kCacheLookup);
  PinnedResume out;
  out.plan.replay_tokens = options.prompt_tokens.size();
  out.plan.full_recompute = true;
  if (options.out_candidate_count != nullptr) {
    *options.out_candidate_count = 0;
  }
  if (options.out_scope_epoch != nullptr) {
    *options.out_scope_epoch = 0;
  }
  if (options.prompt_tokens.empty()) {
    return out;
  }

  const std::size_t prompt_len = options.prompt_tokens.size();
  Lease::State::RankedList ranked;
  ranked.limit = std::clamp<std::size_t>(
      std::max<std::size_t>(1U, options.out_candidates.size()), 1U,
      Lease::State::kMaxRankedCandidates);

  const std::scoped_lock lock(state_->mutex);
  ranked.strict_logits_bound = state_->strict_physical_logits_bounds
                                   ? state_->logits_entries.size()
                                   : 0U;
  //    supplied (never recomparing unchanged prefix tokens).
  bool private_full_exact_hit = false;
  if (options.private_handle_id != 0) {
    std::uint32_t priv_idx = kInvalidSlot;
    const auto* priv =
        state_->find_live_slot_locked(options.private_handle_id, &priv_idx);
    if (priv != nullptr && !priv->handle.evicted &&
        identities_compatible(priv->handle.execution_identity,
                              options.expected_identity)) {
      const std::size_t usable_cached = static_cast<std::size_t>(
          std::min<std::uint64_t>(priv->handle.processed_tokens,
                                  priv->handle.cached_tokens.size()));
      const std::size_t known_prefix =
          options.private_known_match.has_value()
              ? std::min<std::size_t>(
                    {*options.private_known_match, prompt_len, usable_cached})
              : 0U;
      const std::size_t match_len = lcp_tokens(
          options.prompt_tokens,
          priv->handle.cached_tokens.first(usable_cached), known_prefix);
      ranked.consider(priv_idx, *priv, prompt_len, match_len,
                      /*is_private=*/true, options.allow_retained_logits,
                      options.excluded_handle_ids);
      if (ranked.count > 0 && ranked.items[0].is_private &&
          ranked.items[0].cand.resume_position == prompt_len &&
          ranked.items[0].cand.uses_retained_logits) {
        private_full_exact_hit = true;
      }
    }
  }

  // 2. Authorized shared radix lookup (skipped on an exact full private hit
  //    with usable logits, when no scope is authorized, or when caller skips
  //    unchanged scope).
  if (!options.sharing_scope.empty() && options.expected_identity != nullptr &&
      !options.expected_identity->artifact_id.hex.empty()) {
    const std::uint32_t part_idx = state_->find_partition_locked(
        options.sharing_scope, *options.expected_identity);
    if (part_idx != kInvalidPartition) {
      if (options.out_scope_epoch != nullptr) {
        *options.out_scope_epoch = state_->partitions[part_idx].mutation_epoch;
      }
      if (!options.skip_shared_lookup && !private_full_exact_hit) {
        state_->walk_shared_partition_locked(
            part_idx, options.prompt_tokens, options.allow_retained_logits,
            options.excluded_handle_ids, ranked);
      }
    }
  }

  if (options.out_candidate_count != nullptr) {
    const std::size_t copy_n =
        std::min(ranked.count, options.out_candidates.size());
    for (std::size_t i = 0; i < copy_n; ++i) {
      options.out_candidates[i] = ranked.items[i].cand;
    }
    *options.out_candidate_count = copy_n;
  }

  if (ranked.count == 0) {
    return out;
  }

  const auto& winner = ranked.items[0];
  auto& win_slot = state_->slots[winner.slot_idx];
  state_->add_pin_locked(winner.slot_idx);
  out.plan = Lease::State::make_plan_from_slot(
      win_slot,
      Lease::State::PlanSpec{.prompt_len = prompt_len,
                             .common_match = winner.cand.common_prefix_tokens,
                             .resume_pos = winner.cand.resume_position,
                             .uses_logits = winner.cand.uses_retained_logits});
  out.lease = Lease(state_, winner.slot_idx, &win_slot.handle);
  return out;
}

SequenceCachePool::PinnedResume SequenceCachePool::pin_for_resume(
    std::uint64_t handle_id, std::span<const std::uint32_t> prompt_tokens,
    const SequenceExecutionIdentity* expected_identity,
    std::optional<std::size_t> known_match) const {
  METALLM_DIAG_PHASE(kCacheLookup);
  PinnedResume out;
  out.plan.replay_tokens = prompt_tokens.size();
  out.plan.full_recompute = true;
  if (handle_id == 0 || prompt_tokens.empty()) {
    return out;
  }

  const std::scoped_lock lock(state_->mutex);
  std::uint32_t idx = kInvalidSlot;
  auto* slot = state_->find_live_slot_locked(handle_id, &idx);
  if (slot == nullptr || slot->handle.evicted ||
      !identities_compatible(slot->handle.execution_identity,
                             expected_identity)) {
    return out;
  }
  const std::size_t usable_cached =
      static_cast<std::size_t>(std::min<std::uint64_t>(
          slot->handle.processed_tokens, slot->handle.cached_tokens.size()));
  const std::size_t known_prefix =
      known_match.has_value()
          ? std::min<std::size_t>(
                {*known_match, prompt_tokens.size(), usable_cached})
          : 0U;
  const std::size_t match_len =
      lcp_tokens(prompt_tokens, slot->handle.cached_tokens.first(usable_cached),
                 known_prefix);
  const std::size_t strict_bound = state_->strict_physical_logits_bounds
                                       ? state_->logits_entries.size()
                                       : 0U;
  bool uses_logits = false;
  const std::size_t pos = Lease::State::best_resume_for_slot(
      *slot, prompt_tokens.size(), match_len, /*allow_retained_logits=*/true,
      strict_bound, uses_logits);
  if (pos == 0) {
    out.plan.common_prefix_tokens = match_len;
    return out;
  }
  state_->add_pin_locked(idx);
  out.plan = Lease::State::make_plan_from_slot(
      *slot, Lease::State::PlanSpec{.prompt_len = prompt_tokens.size(),
                                    .common_match = match_len,
                                    .resume_pos = pos,
                                    .uses_logits = uses_logits});
  out.lease = Lease(state_, idx, &slot->handle);
  return out;
}

std::uint64_t SequenceCachePool::scope_epoch(
    std::string_view sharing_scope,
    const SequenceExecutionIdentity& expected_identity) const {
  if (sharing_scope.empty()) {
    return 0;
  }
  const std::scoped_lock lock(state_->mutex);
  const std::uint32_t part_idx =
      state_->find_partition_locked(sharing_scope, expected_identity);
  if (part_idx == kInvalidPartition) {
    return 0;
  }
  return state_->partitions[part_idx].mutation_epoch;
}

std::size_t SequenceCachePool::evict_idle() {
  const std::scoped_lock lock(state_->mutex);
  std::size_t evicted_count = 0;
  while (state_->lru_head != kInvalidSlot) {
    state_->evict_live_unpinned_slot_locked(state_->lru_head);
    ++evicted_count;
  }
  return evicted_count;
}

std::uint64_t SequenceCachePool::evict_lru_idle() {
  const std::scoped_lock lock(state_->mutex);
  if (state_->lru_head == kInvalidSlot) {
    return 0;
  }
  const std::uint32_t victim = state_->lru_head;
  const std::uint64_t reclaimed = state_->slots[victim].handle.processed_tokens;
  state_->evict_live_unpinned_slot_locked(victim);
  return reclaimed;
}

std::uint64_t SequenceCachePool::idle_unpinned_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->idle_unpinned_tokens_total;
}

std::uint64_t SequenceCachePool::pinned_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->pinned_tokens_total;
}

std::uint64_t SequenceCachePool::live_tokens() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->pinned_tokens_total + state_->idle_unpinned_tokens_total;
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
  if (handle_id == 0) {
    return false;
  }
  const std::scoped_lock lock(state_->mutex);
  std::uint32_t idx = kInvalidSlot;
  auto* s = state_->find_live_slot_locked(handle_id, &idx);
  if (s == nullptr || s->pin_count > 0) {
    return false;
  }
  state_->evict_live_unpinned_slot_locked(idx);
  return true;
}

bool SequenceCachePool::is_live(std::uint64_t handle_id) const {
  if (handle_id == 0) {
    return false;
  }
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

std::size_t SequenceCachePool::capacity() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->max_entries;
}

// --- SequenceCachePool::ResourcePoolAccess ---------------------------------

void SequenceCachePool::ResourcePoolAccess::configure(SequenceCachePool& pool,
                                                      PoolGeometry geom) {
  const std::scoped_lock lock(pool.state_->mutex);
  pool.state_->configure_resources_locked(geom);
}

std::optional<SequenceCachePool::ResourcePoolAccess::AcquiredBacking>
SequenceCachePool::ResourcePoolAccess::acquire_backing_slice(
    SequenceCachePool& pool, std::uint64_t pinned_base_backing_id) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  if (st.backing_slices.empty()) {
    return std::nullopt;
  }
  while (st.backing_free_head == kInvalidResource) {
    // Avoid gratuitously evicting idle snapshots if the sole slice is pinned
    // by this turn's own read-only base.
    if (st.backing_slices.size() == 1U && pinned_base_backing_id != 0 &&
        st.backing_slices[0].backing_id == pinned_base_backing_id) {
      return std::nullopt;
    }
    if (st.lru_head == kInvalidSlot) {
      return std::nullopt;
    }
    st.evict_live_unpinned_slot_locked(st.lru_head);
  }
  const std::uint32_t idx = st.backing_free_head;
  Lease::State::resource_unlink_free(
      st.backing_slices, {st.backing_free_head, st.backing_free_count}, idx);
  auto& bs = st.backing_slices[idx];
  bs.active_turn = true;
  bs.backing_id = make_managed_backing_id(st.next_backing_gen++, idx);
  return AcquiredBacking{.slice_index = idx, .backing_id = bs.backing_id};
}

std::optional<SequenceCachePool::ResourcePoolAccess::GroupAcquireResult>
SequenceCachePool::ResourcePoolAccess::acquire_group_pages(
    SequenceCachePool& pool, const GroupAcquireRequest& req) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  Lease::State::GroupPool* gp = st.find_group_pool_locked(req.group_id);
  if (gp == nullptr || req.total_needed_pages == 0) {
    return GroupAcquireResult{};
  }

  // Locate the base pages corresponding to `req.first_logical_page`.
  std::span<const std::uint32_t> aligned_base{};
  if (!req.base_pages.empty() &&
      req.first_logical_page >= req.base_first_logical_page) {
    const std::size_t shift = static_cast<std::size_t>(
        req.first_logical_page - req.base_first_logical_page);
    if (shift < req.base_pages.size()) {
      aligned_base = req.base_pages.subspan(shift);
    }
  }

  const std::size_t share_n = std::min(
      {req.full_prefix_pages, aligned_base.size(), req.out_read_pages.size()});
  const bool has_partial_tail =
      (req.tail_rows > 0 && req.full_prefix_pages < aligned_base.size());
  const std::size_t write_needed = req.total_needed_pages > share_n
                                       ? (req.total_needed_pages - share_n)
                                       : 0U;
  if (write_needed > req.out_write_pages.size() ||
      (has_partial_tail && write_needed == 0)) {
    return std::nullopt;
  }

  // Check whether the partial tail page qualifies for exclusive in-place
  // growth: private (not shared), sole pin on base handle, sole snapshot ref,
  // zero active readers, and no active writer.
  bool exclusive_tail = false;
  std::uint32_t tail_page_id = 0;
  if (has_partial_tail) {
    tail_page_id = aligned_base[req.full_prefix_pages];
    if (req.allow_exclusive_tail_in_place && req.base_handle_id != 0 &&
        tail_page_id < gp->entries.size()) {
      const auto* base_slot = st.find_live_slot_locked(req.base_handle_id);
      const auto& be = gp->entries[tail_page_id];
      if (base_slot != nullptr && !base_slot->handle.immutable_shared &&
          base_slot->pin_count == 1U && be.snapshot_refs == 1U &&
          be.active_read_refs == 0U && !be.active_writer) {
        exclusive_tail = true;
      }
    }
  }

  const std::size_t fresh_write_needed =
      exclusive_tail ? (write_needed > 0 ? write_needed - 1U : 0U)
                     : write_needed;

  while (gp->free_count < fresh_write_needed) {
    if (st.lru_head == kInvalidSlot) {
      return std::nullopt;
    }
    st.evict_live_unpinned_slot_locked(st.lru_head);
  }

  GroupAcquireResult res{};
  for (std::size_t i = 0; i < share_n; ++i) {
    const std::uint32_t b = aligned_base[i];
    if (b < gp->entries.size()) {
      auto& be = gp->entries[b];
      if (be.in_free) {
        Lease::State::resource_unlink_free(gp->entries,
                                           {gp->free_head, gp->free_count}, b);
      }
      ++be.active_read_refs;
    }
    req.out_read_pages[res.read_count++] = b;
  }

  if (has_partial_tail && !exclusive_tail) {
    if (tail_page_id < gp->entries.size()) {
      auto& be = gp->entries[tail_page_id];
      if (be.in_free) {
        Lease::State::resource_unlink_free(
            gp->entries, {gp->free_head, gp->free_count}, tail_page_id);
      }
      ++be.active_read_refs;
    }
    res.cow_source_page = tail_page_id;
  }

  // Re-verify free page count after retaining any out-of-band external base
  // IDs; if retaining them consumed free pages, roll back atomically.
  if (gp->free_count < fresh_write_needed) {
    while (gp->free_count < fresh_write_needed && st.lru_head != kInvalidSlot) {
      st.evict_live_unpinned_slot_locked(st.lru_head);
    }
  }
  if (gp->free_count < fresh_write_needed) {
    for (std::size_t i = 0; i < res.read_count; ++i) {
      const std::uint32_t b = req.out_read_pages[i];
      if (b < gp->entries.size() && gp->entries[b].active_read_refs > 0) {
        auto& be = gp->entries[b];
        --be.active_read_refs;
        if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
            !be.active_writer) {
          Lease::State::resource_push_free(gp->entries,
                                           {gp->free_head, gp->free_count}, b);
        }
      }
    }
    if (res.cow_source_page.has_value() &&
        *res.cow_source_page < gp->entries.size()) {
      auto& be = gp->entries[*res.cow_source_page];
      if (be.active_read_refs > 0) {
        --be.active_read_refs;
        if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
            !be.active_writer) {
          Lease::State::resource_push_free(gp->entries,
                                           {gp->free_head, gp->free_count},
                                           *res.cow_source_page);
        }
      }
    }
    return std::nullopt;
  }

  if (exclusive_tail) {
    auto& be = gp->entries[tail_page_id];
    if (be.in_free) {
      Lease::State::resource_unlink_free(
          gp->entries, {gp->free_head, gp->free_count}, tail_page_id);
    }
    be.active_writer = true;
    req.out_write_pages[res.write_count++] = tail_page_id;
    res.exclusive_tail_in_place = true;
  }

  std::size_t remaining_fresh = fresh_write_needed;
  // Optional contiguous run reservation for direct ANE output (without live
  // defragmentation): only uses already-free pages. Supports padded ANE output
  // runs larger than `fresh_write_needed` when `out_write_pages` has capacity.
  if (!exclusive_tail && req.prefer_contiguous_write_run &&
      req.contiguous_run_pages > 0 && remaining_fresh > 0 &&
      req.contiguous_run_pages <= req.out_write_pages.size()) {
    const std::size_t run_len = req.contiguous_run_pages;
    if (gp->free_count >= std::max(run_len, remaining_fresh)) {
      std::size_t cur_run = 0;
      std::optional<std::uint32_t> run_start;
      for (std::size_t p = 0; p < gp->entries.size(); ++p) {
        if (gp->entries[p].in_free) {
          ++cur_run;
          if (cur_run >= run_len) {
            run_start = static_cast<std::uint32_t>(p + 1U - run_len);
            break;
          }
        } else {
          cur_run = 0;
        }
      }
      if (run_start.has_value()) {
        for (std::size_t k = 0; k < run_len; ++k) {
          const std::uint32_t wb = *run_start + static_cast<std::uint32_t>(k);
          Lease::State::resource_unlink_free(
              gp->entries, {gp->free_head, gp->free_count}, wb);
          gp->entries[wb].active_writer = true;
          req.out_write_pages[res.write_count++] = wb;
        }
        remaining_fresh =
            (remaining_fresh > run_len) ? (remaining_fresh - run_len) : 0U;
        res.contiguous_write_run = true;
        res.contiguous_run_start_page = *run_start;
      }
    }
  }

  for (std::size_t k = 0; k < remaining_fresh; ++k) {
    const std::uint32_t wb = gp->free_head;
    Lease::State::resource_unlink_free(gp->entries,
                                       {gp->free_head, gp->free_count}, wb);
    gp->entries[wb].active_writer = true;
    req.out_write_pages[res.write_count++] = wb;
  }
  return res;
}

std::size_t SequenceCachePool::ResourcePoolAccess::acquire_up_to_write_pages(
    SequenceCachePool& pool,
    std::uint32_t group_id,  // NOLINT(bugprone-easily-swappable-parameters)
    std::size_t max_count, std::span<std::uint32_t> out_pages) noexcept {
  const std::size_t target = std::min(max_count, out_pages.size());
  if (target == 0) {
    return 0;
  }
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  Lease::State::GroupPool* gp = st.find_group_pool_locked(group_id);
  if (gp == nullptr) {
    return 0;
  }
  while (gp->free_count < target && st.lru_head != kInvalidSlot) {
    st.evict_live_unpinned_slot_locked(st.lru_head);
  }
  const std::size_t take = std::min(target, gp->free_count);
  for (std::size_t k = 0; k < take; ++k) {
    const std::uint32_t wb = gp->free_head;
    Lease::State::resource_unlink_free(gp->entries,
                                       {gp->free_head, gp->free_count}, wb);
    gp->entries[wb].active_writer = true;
    out_pages[k] = wb;
  }
  return take;
}

void SequenceCachePool::ResourcePoolAccess::retire_turn_pages(
    SequenceCachePool& pool, std::uint32_t group_id,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::span<const std::uint32_t> retired_read_pages,
    std::span<const std::uint32_t> retired_write_pages) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  Lease::State::GroupPool* gp = st.find_group_pool_locked(group_id);
  if (gp == nullptr) {
    return;
  }
  for (const std::uint32_t b : retired_read_pages) {
    if (b < gp->entries.size() && gp->entries[b].active_read_refs > 0) {
      auto& be = gp->entries[b];
      --be.active_read_refs;
      if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
          !be.active_writer) {
        Lease::State::resource_push_free(gp->entries,
                                         {gp->free_head, gp->free_count}, b);
      }
    }
  }
  for (const std::uint32_t wb : retired_write_pages) {
    if (wb < gp->entries.size()) {
      auto& be = gp->entries[wb];
      be.active_writer = false;
      if (be.snapshot_refs == 0 && be.active_read_refs == 0) {
        Lease::State::resource_push_free(gp->entries,
                                         {gp->free_head, gp->free_count}, wb);
      }
    }
  }
}

std::optional<SequenceCachePool::ResourcePoolAccess::FixedSlotAcquireResult>
SequenceCachePool::ResourcePoolAccess::acquire_fixed_slot(
    SequenceCachePool& pool, const FixedSlotAcquireRequest& req) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  Lease::State::GroupPool* gp = st.find_group_pool_locked(req.group_id);
  if (gp == nullptr || gp->entries.empty()) {
    return std::nullopt;
  }

  std::optional<std::uint32_t> retained_read;
  if (req.base_checkpoint_slot.has_value()) {
    if (*req.base_checkpoint_slot >= gp->entries.size()) {
      return std::nullopt;
    }
    auto& be = gp->entries[*req.base_checkpoint_slot];
    if (be.in_free) {
      Lease::State::resource_unlink_free(gp->entries,
                                         {gp->free_head, gp->free_count},
                                         *req.base_checkpoint_slot);
    }
    ++be.active_read_refs;
    retained_read = req.base_checkpoint_slot;
  }

  while (gp->free_count == 0) {
    if (st.lru_head == kInvalidSlot) {
      if (retained_read.has_value()) {
        auto& be = gp->entries[*retained_read];
        if (be.active_read_refs > 0) {
          --be.active_read_refs;
          if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
              !be.active_writer) {
            Lease::State::resource_push_free(
                gp->entries, {gp->free_head, gp->free_count}, *retained_read);
          }
        }
      }
      return std::nullopt;
    }
    st.evict_live_unpinned_slot_locked(st.lru_head);
  }

  const std::uint32_t ws = gp->free_head;
  Lease::State::resource_unlink_free(gp->entries,
                                     {gp->free_head, gp->free_count}, ws);
  gp->entries[ws].active_writer = true;
  return FixedSlotAcquireResult{.write_slot = ws, .read_slot = retained_read};
}

std::optional<std::uint32_t>
SequenceCachePool::ResourcePoolAccess::try_acquire_checkpoint_capture_slot(
    SequenceCachePool& pool, std::uint32_t group_id) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  Lease::State::GroupPool* gp = st.find_group_pool_locked(group_id);
  if (gp == nullptr || gp->entries.empty()) {
    return std::nullopt;
  }
  while (gp->free_count == 0) {
    if (st.lru_head == kInvalidSlot) {
      return std::nullopt;
    }
    st.evict_live_unpinned_slot_locked(st.lru_head);
  }
  const std::uint32_t cs = gp->free_head;
  Lease::State::resource_unlink_free(gp->entries,
                                     {gp->free_head, gp->free_count}, cs);
  gp->entries[cs].active_writer = true;
  return cs;
}

std::optional<std::uint32_t>
SequenceCachePool::ResourcePoolAccess::try_acquire_logits_slot(
    SequenceCachePool& pool,
    std::optional<std::uint32_t> base_logits_slot) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  if (base_logits_slot.has_value() &&
      *base_logits_slot < st.logits_entries.size()) {
    auto& base_e = st.logits_entries[*base_logits_slot];
    if (base_e.in_free) {
      Lease::State::resource_unlink_free(
          st.logits_entries, {st.logits_free_head, st.logits_free_count},
          *base_logits_slot);
    }
    ++base_e.active_read_refs;
  }
  if (st.logits_entries.empty() || st.logits_free_head == kInvalidResource) {
    return std::nullopt;
  }
  const std::uint32_t ls = st.logits_free_head;
  Lease::State::resource_unlink_free(
      st.logits_entries, {st.logits_free_head, st.logits_free_count}, ls);
  st.logits_entries[ls].active_writer = true;
  return ls;
}

void SequenceCachePool::ResourcePoolAccess::retain_base_logits_read(
    SequenceCachePool& pool, std::uint32_t base_logits_slot) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  if (base_logits_slot < st.logits_entries.size()) {
    auto& base_e = st.logits_entries[base_logits_slot];
    if (base_e.in_free) {
      Lease::State::resource_unlink_free(
          st.logits_entries, {st.logits_free_head, st.logits_free_count},
          base_logits_slot);
    }
    ++base_e.active_read_refs;
  }
}

void SequenceCachePool::ResourcePoolAccess::release_turn_resources(
    SequenceCachePool& pool, const TurnResourceRelease& rel) noexcept {
  auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);

  if (rel.backing_slice_idx.has_value() &&
      *rel.backing_slice_idx < st.backing_slices.size()) {
    auto& bs = st.backing_slices[*rel.backing_slice_idx];
    if (bs.backing_id == rel.backing_id) {
      bs.active_turn = false;
      if (bs.snapshot_refs == 0) {
        bs.backing_id = 0;
        Lease::State::resource_push_free(
            st.backing_slices, {st.backing_free_head, st.backing_free_count},
            *rel.backing_slice_idx);
      }
    }
  }

  for (const GroupRelease& gr : rel.groups) {
    Lease::State::GroupPool* gp = st.find_group_pool_locked(gr.group_id);
    if (gp == nullptr) {
      continue;
    }
    for (const std::uint32_t b : gr.read_pages) {
      if (b < gp->entries.size() && gp->entries[b].active_read_refs > 0) {
        auto& be = gp->entries[b];
        --be.active_read_refs;
        if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
            !be.active_writer) {
          Lease::State::resource_push_free(gp->entries,
                                           {gp->free_head, gp->free_count}, b);
        }
      }
    }
    if (const auto cow_pg = gr.cow_source_page;
        cow_pg.has_value() && *cow_pg < gp->entries.size()) {
      auto& be = gp->entries[*cow_pg];
      if (be.active_read_refs > 0) {
        --be.active_read_refs;
        if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
            !be.active_writer) {
          Lease::State::resource_push_free(
              gp->entries, {gp->free_head, gp->free_count}, *cow_pg);
        }
      }
    }
    for (const std::uint32_t wb : gr.write_pages) {
      if (wb < gp->entries.size()) {
        auto& be = gp->entries[wb];
        be.active_writer = false;
        if (be.snapshot_refs == 0 && be.active_read_refs == 0) {
          Lease::State::resource_push_free(gp->entries,
                                           {gp->free_head, gp->free_count}, wb);
        }
      }
    }
    if (const auto rslot = gr.read_fixed_slot;
        rslot.has_value() && *rslot < gp->entries.size()) {
      auto& be = gp->entries[*rslot];
      if (be.active_read_refs > 0) {
        --be.active_read_refs;
        if (be.active_read_refs == 0 && be.snapshot_refs == 0 &&
            !be.active_writer) {
          Lease::State::resource_push_free(
              gp->entries, {gp->free_head, gp->free_count}, *rslot);
        }
      }
    }
    if (const auto wslot = gr.write_fixed_slot;
        wslot.has_value() && *wslot < gp->entries.size()) {
      auto& be = gp->entries[*wslot];
      be.active_writer = false;
      if (be.snapshot_refs == 0 && be.active_read_refs == 0) {
        Lease::State::resource_push_free(
            gp->entries, {gp->free_head, gp->free_count}, *wslot);
      }
    }
    if (const auto cslot = gr.capture_fixed_slot;
        cslot.has_value() && *cslot < gp->entries.size()) {
      auto& be = gp->entries[*cslot];
      be.active_writer = false;
      if (be.snapshot_refs == 0 && be.active_read_refs == 0) {
        Lease::State::resource_push_free(
            gp->entries, {gp->free_head, gp->free_count}, *cslot);
      }
    }
  }

  if (rel.private_logits_slot.has_value() &&
      *rel.private_logits_slot < st.logits_entries.size()) {
    auto& le = st.logits_entries[*rel.private_logits_slot];
    le.active_writer = false;
    if (le.snapshot_refs == 0 && le.active_read_refs == 0) {
      Lease::State::resource_push_free(
          st.logits_entries, {st.logits_free_head, st.logits_free_count},
          *rel.private_logits_slot);
    }
  }
  if (rel.base_logits_slot.has_value() &&
      *rel.base_logits_slot < st.logits_entries.size()) {
    auto& le = st.logits_entries[*rel.base_logits_slot];
    if (le.active_read_refs > 0) {
      --le.active_read_refs;
      if (le.active_read_refs == 0 && le.snapshot_refs == 0 &&
          !le.active_writer) {
        Lease::State::resource_push_free(
            st.logits_entries, {st.logits_free_head, st.logits_free_count},
            *rel.base_logits_slot);
      }
    }
  }
}

bool SequenceCachePool::ResourcePoolAccess::is_sole_backing_slice_held_by(
    const SequenceCachePool& pool, std::uint64_t backing_id) noexcept {
  if (backing_id == 0) {
    return false;
  }
  const auto& st = *pool.state_;
  const std::scoped_lock lock(st.mutex);
  return st.backing_slices.size() == 1U &&
         st.backing_slices[0].backing_id == backing_id &&
         (st.backing_slices[0].snapshot_refs > 0 ||
          st.backing_slices[0].active_turn);
}

}  // namespace metallm::inference
