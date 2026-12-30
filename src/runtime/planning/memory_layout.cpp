#include <algorithm>
#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "runtime/planning/planning_internal.hpp"

namespace metallm::runtime {

using internal::fail;
using internal::JsonValue;

namespace planning_internal {

Result<TensorLocation> locate_tensor_slice(const models::ResolvedModel& model,
                                           TensorSliceRef slice, Stage stage) {
  if (!model.artifact.tensors) {
    return fail(stage, ErrorCode::kInvalidArgument, "model has no tensor set");
  }
  const models::TensorSet& set = *model.artifact.tensors;
  if (slice.tensor >= set.tensors.size()) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "tensor index out of range");
  }
  const TensorDescriptor& desc = set.tensors[slice.tensor];
  if (desc.storage >= set.storages.size()) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "tensor refers to an unknown storage", desc.name);
  }
  const StorageRange& storage = set.storages[desc.storage];
  if (storage.form != StorageRange::Form::kRaw) {
    return fail(stage, ErrorCode::kUnsupported,
                "weight storage needs materialization and cannot be mapped "
                "without a copy",
                desc.name);
  }
  if (storage.file_index >= model.artifact.manifest.files.size()) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "tensor storage refers to an unknown manifest file", desc.name);
  }
  const std::uint64_t effective_length =
      (slice.byte_length == 0 && slice.byte_offset == 0) ? desc.byte_extent
                                                         : slice.byte_length;
  if (!internal::range_within(slice.byte_offset, effective_length,
                              desc.byte_extent)) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "input byte range lies outside tensor extent", desc.name);
  }
  const auto base = internal::checked_add(storage.offset, desc.byte_offset);
  const auto start =
      base ? internal::checked_add(*base, slice.byte_offset) : std::nullopt;
  if (!start) {
    return fail(stage, ErrorCode::kIntegrity, "tensor offset overflows",
                desc.name);
  }
  const std::uint64_t file_len =
      model.artifact.manifest.files[storage.file_index].length;
  if (!internal::range_within(*start, effective_length, file_len)) {
    return fail(stage, ErrorCode::kIntegrity,
                "tensor byte range lies outside its artifact file", desc.name);
  }
  return TensorLocation{.file_index = storage.file_index,
                        .start = *start,
                        .length = effective_length};
}

std::string compute_transform_derived_key(
    const models::ResolvedModel& model, const models::TensorSet& set,
    const models::ModelSelection& selection, std::string_view implementation_id,
    std::uint32_t implementation_version, std::uint64_t device_registry_id,
    const TransformOutputSpec& output,
    const std::vector<TensorLocation>& input_locations) {
  std::vector<JsonValue> extra_components;
  extra_components.reserve(selection.extra_components.size());
  for (const models::ComponentKind comp : selection.extra_components) {
    extra_components.push_back(
        JsonValue::make_unsigned(static_cast<std::uint64_t>(comp)));
  }

  std::vector<JsonValue> inputs_json;
  inputs_json.reserve(output.inputs.size());
  for (std::size_t i = 0; i < output.inputs.size(); ++i) {
    const TransformInput& in = output.inputs[i];
    const TensorLocation& loc = input_locations[i];
    const auto& file = model.artifact.manifest.files[loc.file_index];
    const TensorDescriptor& desc = set.tensors[in.tensor];
    std::vector<JsonValue> dims_json;
    dims_json.reserve(desc.dims.size());
    for (const std::uint64_t d : desc.dims) {
      dims_json.push_back(JsonValue::make_unsigned(d));
    }
    inputs_json.push_back(JsonValue::make_object({
        {"name", JsonValue::make_string(in.name)},
        {"source_sha256",
         JsonValue::make_string(internal::to_hex(file.content_digest))},
        {"offset", JsonValue::make_unsigned(loc.start)},
        {"length", JsonValue::make_unsigned(loc.length)},
        {"encoding",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(desc.encoding))},
        {"order",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(desc.order))},
        {"byte_order",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(desc.byte_order))},
        {"dims", JsonValue::make_array(std::move(dims_json))},
    }));
  }

  const std::string text = internal::write_json(JsonValue::make_object({
      {"metallm_derived", JsonValue::make_unsigned(2)},
      {"entry_point", JsonValue::make_unsigned(
                          static_cast<std::uint64_t>(selection.entry_point))},
      {"extra_components", JsonValue::make_array(std::move(extra_components))},
      {"implementation",
       JsonValue::make_string(std::string(implementation_id))},
      {"version", JsonValue::make_unsigned(implementation_version)},
      {"device", JsonValue::make_unsigned(device_registry_id)},
      {"output_encoding", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                              output.output_encoding))},
      {"output_bytes", JsonValue::make_unsigned(output.output_bytes)},
      {"alignment", JsonValue::make_unsigned(output.alignment)},
      {"parameters", JsonValue::make_string(output.parameters)},
      {"inputs", JsonValue::make_array(std::move(inputs_json))},
  }));
  return internal::to_hex(internal::sha256(internal::as_bytes(text)));
}

std::string selection_storage_key(const models::ModelSelection& selection) {
  std::vector<models::ComponentKind> extras = selection.extra_components;
  std::sort(extras.begin(), extras.end());
  extras.erase(std::unique(extras.begin(), extras.end()), extras.end());

  std::string key =
      "ep" + std::to_string(static_cast<std::uint64_t>(selection.entry_point));
  for (const models::ComponentKind comp : extras) {
    key += "_c" + std::to_string(static_cast<std::uint64_t>(comp));
  }
  return key;
}

}  // namespace planning_internal

inference::HostStorageSpec derive_host_storage_spec(
    const models::ResolvedModel& model, const WorkloadSettings& settings,
    std::uint32_t effective_max_sequences,
    const std::optional<tokenizer::TokenizerResourceRequirements>&
        tokenizer_resources) {
  std::size_t state_owners = 0;
  for (const models::StateSpec& st : model.state) {
    if (!st.alias_of_state.has_value()) {
      ++state_owners;
    }
  }
  const std::uint32_t workers =
      std::max<std::uint32_t>(1, effective_max_sequences);
  const std::size_t scratch_slots =
      settings.scratch_pool_size == 0
          ? static_cast<std::size_t>(workers)
          : std::min<std::size_t>(settings.scratch_pool_size, workers);
  const std::size_t max_in_flight =
      settings.max_in_flight_requests == 0
          ? std::max<std::size_t>(static_cast<std::size_t>(workers) * 2U, 4U)
          : std::max<std::size_t>(settings.max_in_flight_requests, workers);
  const std::uint32_t eff_max_output =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(
          settings.max_output_tokens == 0 ? 4096ULL
                                          : settings.max_output_tokens,
          settings.max_context_tokens));
  const std::size_t eff_max_text_bytes =
      settings.max_output_text_bytes > 0
          ? static_cast<std::size_t>(settings.max_output_text_bytes)
          : static_cast<std::size_t>(std::max<std::uint64_t>(
                settings.max_output_queue_bytes,
                std::min<std::uint64_t>(
                    static_cast<std::uint64_t>(eff_max_output) * 32ULL,
                    4ULL << 20U)));

  inference::HostStorageSpec spec;
  spec.tokenizer_resources =
      tokenizer_resources.value_or(tokenizer::TokenizerResourceRequirements{});
  spec.worker_limit = workers;
  spec.scratch_pool_size = scratch_slots;
  spec.max_in_flight_requests = max_in_flight;
  spec.max_context_tokens = settings.max_context_tokens;
  spec.max_output_tokens = eff_max_output;
  spec.max_output_text_bytes = eff_max_text_bytes;
  spec.max_output_queue_bytes = settings.max_output_queue_bytes;
  spec.max_cache_entries = settings.max_cache_entries;
  spec.max_state_owners = state_owners;
  spec.max_checkpoints_per_owner = 8;
  spec.max_stop_strings = std::max<std::size_t>(1, settings.max_stop_strings);
  spec.max_stop_string_bytes =
      std::max<std::size_t>(16, settings.max_stop_string_bytes);
  spec.max_stop_tokens = std::max<std::size_t>(
      model.tokenizer.eos_tokens.size() + 8, settings.max_stop_tokens);
  spec.max_batch_tokens = std::max<std::uint32_t>(1, settings.max_batch_tokens);
  spec.max_in_flight_submissions = std::max<std::uint32_t>(4U, workers * 2U);
  spec.max_scratch_placements = 64U;
  spec.kv_block_tokens = kDefaultCachePageTokens;
  spec.max_retained_logits_slots =
      std::max<std::size_t>(1U, spec.max_cache_entries) +
      static_cast<std::size_t>(workers);
  spec.physical_group_count = 1U;
  spec.max_gpu_checkpoint_slots = 0U;
  return spec;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::optional<std::uint64_t> checked_peak_window_pages(
    std::uint64_t max_context_tokens, std::uint64_t window_tokens,
    std::uint64_t overlap_tokens, std::uint32_t page_tokens) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (page_tokens == 0) {
    return std::nullopt;
  }
  if (max_context_tokens == 0) {
    return 0ULL;
  }
  const auto span_cap = internal::checked_add(window_tokens, overlap_tokens);
  if (!span_cap) {
    return std::nullopt;
  }
  const std::uint64_t live_span = std::min(max_context_tokens, *span_cap);
  if (live_span == 0) {
    return 0ULL;
  }
  // Worst-case misaligned start offset `r = start % page_tokens` across all
  // reachable windows `[start, start + live_span)` with `start + live_span <=
  // max_context_tokens`: `r_max = min(page_tokens - 1, max_context_tokens -
  // live_span)`. At W=1024, B=16:
  //  - T=1024, overlap=0 -> r_max=0 -> ceil(1024/16) = 64 pages
  //  - T=1025, overlap=0 -> r_max=1 -> ceil(1025/16) = 65 pages
  //  - T=1281, overlap=256 -> r_max=1 -> ceil(1281/16) = 81 pages
  const std::uint64_t max_shift =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(page_tokens - 1U),
                              max_context_tokens - live_span);
  const auto worst_end = internal::checked_add(live_span, max_shift);
  if (!worst_end) {
    return std::nullopt;
  }
  return (*worst_end - 1ULL) / page_tokens + 1ULL;
}

PreparedStateLayout compile_prepared_state_layout(
    const models::ResolvedModel& model, std::span<const StateOwnerRange> ranges,
    const CachePoolGeometry* cache_geometry) {
  PreparedStateLayout layout;

  // Map primary state_id -> optional planned range metadata.
  std::map<std::uint32_t, const StateOwnerRange*> range_by_state;
  for (const StateOwnerRange& r : ranges) {
    range_by_state[r.primary_state_id] = &r;
  }

  // Map primary state_id -> dense owner_index.
  std::map<std::uint32_t, std::uint32_t> primary_to_owner_index;
  std::map<std::uint32_t, std::vector<std::uint32_t>> aliases_by_primary;
  std::map<std::uint32_t, std::uint32_t> alias_parent;
  for (const models::StateSpec& st : model.state) {
    if (st.alias_of_state.has_value()) {
      alias_parent[st.id] = *st.alias_of_state;
    }
  }
  auto resolve_primary = [&](std::uint32_t state_id) -> std::uint32_t {
    std::uint32_t cur = state_id;
    for (std::size_t hops = 0; hops < model.state.size(); ++hops) {
      const auto it = alias_parent.find(cur);
      if (it == alias_parent.end()) {
        break;
      }
      cur = it->second;
    }
    return cur;
  };
  for (const models::StateSpec& st : model.state) {
    if (st.alias_of_state.has_value()) {
      aliases_by_primary[resolve_primary(st.id)].push_back(st.id);
    }
  }
  for (auto& [pid, aliases] : aliases_by_primary) {
    std::sort(aliases.begin(), aliases.end());
    aliases.erase(std::unique(aliases.begin(), aliases.end()), aliases.end());
  }

  // Collect distinct non-alias owners and group by (restore_rule,
  // window_tokens) for progress updates, keeping physical lifetime groups
  // independent.
  std::map<std::pair<StateRestoreRule, std::uint64_t>, std::uint32_t> group_map;
  for (const models::StateSpec& st : model.state) {
    if (st.alias_of_state.has_value()) {
      continue;
    }
    const auto owner_index = static_cast<std::uint32_t>(layout.owners.size());
    PreparedStateOwner owner;
    owner.owner_index = owner_index;
    if (const auto it = range_by_state.find(st.id);
        it != range_by_state.end()) {
      owner.owner_id = it->second->owner_id;
      owner.physical_group_id = it->second->physical_group_id;
      owner.first_plane_index = it->second->first_plane_index;
      owner.plane_count = it->second->plane_count;
    } else {
      owner.owner_id = owner_index;
    }
    owner.primary_state_id = st.id;
    if (const auto ait = aliases_by_primary.find(st.id);
        ait != aliases_by_primary.end()) {
      owner.alias_state_ids = ait->second;
    }
    owner.role = st.role;
    if (const auto* win =
            std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
      owner.restore_rule = StateRestoreRule::kSlidingWindow;
      owner.window_tokens = win->window_tokens;
      owner.advances_uniformly = true;
      ++layout.sliding_window_owner_count;
    } else if (std::holds_alternative<models::FixedTensorState>(st.geometry)) {
      owner.restore_rule = StateRestoreRule::kSparseCheckpoint;
      owner.window_tokens = 0;
      owner.advances_uniformly = false;
      ++layout.sparse_checkpoint_owner_count;
    } else {
      owner.restore_rule = StateRestoreRule::kFullHistory;
      owner.window_tokens = 0;
      owner.advances_uniformly = true;
      ++layout.full_history_owner_count;
    }

    const auto gkey = std::make_pair(owner.restore_rule, owner.window_tokens);
    auto [git, inserted] = group_map.emplace(
        gkey, static_cast<std::uint32_t>(layout.groups.size()));
    if (inserted) {
      layout.groups.push_back(StateProgressGroup{
          .group_id = git->second,
          .restore_rule = owner.restore_rule,
          .window_tokens = owner.window_tokens,
          .owner_indices = {},
      });
    }
    owner.progress_group = git->second;
    layout.groups[git->second].owner_indices.push_back(owner_index);
    primary_to_owner_index[st.id] = owner_index;
    layout.owners.push_back(std::move(owner));
  }
  (void)primary_to_owner_index;

  layout.all_uniform_full_history = (layout.sliding_window_owner_count == 0 &&
                                     layout.sparse_checkpoint_owner_count == 0);

  // Hash structural cache geometry (independent of pool capacity/offsets so
  // resizing worker_limit preserves structural PreparedStateLayout equality
  // while changing encoding, page size, plane order, row divisor, access,
  // window limits, or aliases changes layout_digest).
  std::uint64_t struct_geom_digest = 0;
  if (cache_geometry != nullptr) {
    layout.logical_page_tokens = cache_geometry->logical_page_tokens;
    layout.attention_tile_tokens = cache_geometry->attention_tile_tokens;
    std::vector<JsonValue> pg_json;
    pg_json.reserve(cache_geometry->physical_groups.size());
    for (const PhysicalStateGroup& g : cache_geometry->physical_groups) {
      pg_json.push_back(JsonValue::make_object({
          {"gid", JsonValue::make_unsigned(g.group_id)},
          {"kind",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(g.kind))},
          {"acc",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(g.access))},
          {"ptok", JsonValue::make_unsigned(g.logical_page_tokens)},
          {"win", JsonValue::make_unsigned(g.window_tokens)},
          {"ovl", JsonValue::make_unsigned(g.overlap_tokens)},
          {"bpg", JsonValue::make_unsigned(g.bytes_per_page_or_slot)},
      }));
    }
    std::vector<JsonValue> pl_json;
    pl_json.reserve(cache_geometry->planes.size());
    for (const CachePlaneSpec& p : cache_geometry->planes) {
      pl_json.push_back(JsonValue::make_object({
          {"pi", JsonValue::make_unsigned(p.plane_index)},
          {"oi", JsonValue::make_unsigned(p.owner_index)},
          {"pg", JsonValue::make_unsigned(p.physical_group_id)},
          {"kind",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.kind))},
          {"ord",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.order))},
          {"acc",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.access))},
          {"enc",
           JsonValue::make_unsigned(static_cast<std::uint64_t>(p.encoding))},
          {"al", JsonValue::make_unsigned(p.alignment)},
          {"ptok", JsonValue::make_unsigned(p.logical_page_tokens)},
          {"div", JsonValue::make_unsigned(p.token_to_row_divisor)},
          {"rpp", JsonValue::make_unsigned(p.rows_per_page)},
          {"hd", JsonValue::make_unsigned(p.heads)},
          {"dim", JsonValue::make_unsigned(p.head_dim)},
          {"rstr", JsonValue::make_unsigned(p.row_stride_bytes)},
          {"pstr", JsonValue::make_unsigned(p.page_or_slot_stride_bytes)},
          {"win", JsonValue::make_unsigned(p.window_tokens)},
          {"dane", JsonValue::make_bool(p.direct_ane_compatible)},
      }));
    }
    const std::string gcanon = internal::write_json(JsonValue::make_object({
        {"v", JsonValue::make_unsigned(2)},
        {"ptok", JsonValue::make_unsigned(cache_geometry->logical_page_tokens)},
        {"tile",
         JsonValue::make_unsigned(cache_geometry->attention_tile_tokens)},
        {"dane", JsonValue::make_bool(cache_geometry->supports_direct_ane_kv)},
        {"sane", JsonValue::make_bool(cache_geometry->supports_staged_ane_kv)},
        {"pgs", JsonValue::make_array(std::move(pg_json))},
        {"pls", JsonValue::make_array(std::move(pl_json))},
    }));
    const auto ghash = internal::sha256(internal::as_bytes(gcanon));
    for (std::size_t i = 0; i < 8; ++i) {
      struct_geom_digest =
          (struct_geom_digest << 8U) | static_cast<std::uint64_t>(ghash[i]);
    }
    if (struct_geom_digest == 0) {
      struct_geom_digest = 1ULL;
    }
  } else {
    // Assign deterministic physical group IDs when compiled without a planned
    // CachePoolGeometry (host-only SequenceCachePool).
    std::map<std::tuple<CachePhysicalGroupKind, std::uint64_t>, std::uint32_t>
        pg_map;
    std::uint32_t next_gid = 0;
    for (PreparedStateOwner& o : layout.owners) {
      const CachePhysicalGroupKind kind =
          (o.restore_rule == StateRestoreRule::kSlidingWindow)
              ? CachePhysicalGroupKind::kSlidingWindowPages
              : ((o.restore_rule == StateRestoreRule::kSparseCheckpoint)
                     ? CachePhysicalGroupKind::kFixedCheckpointSlots
                     : CachePhysicalGroupKind::kFullHistoryPages);
      const auto key = std::make_tuple(kind, o.window_tokens);
      auto [pit, ins] = pg_map.emplace(key, next_gid);
      if (ins) {
        ++next_gid;
      }
      o.physical_group_id = pit->second;
    }
  }

  // Compute deterministic 64-bit digest over canonical prepared state layout
  // including structural physical cache geometry.
  std::vector<JsonValue> owners_json;
  owners_json.reserve(layout.owners.size());
  for (const PreparedStateOwner& o : layout.owners) {
    std::vector<JsonValue> aliases_json;
    aliases_json.reserve(o.alias_state_ids.size());
    for (const std::uint32_t aid : o.alias_state_ids) {
      aliases_json.push_back(JsonValue::make_unsigned(aid));
    }
    owners_json.push_back(JsonValue::make_object({
        {"idx", JsonValue::make_unsigned(o.owner_index)},
        {"oid", JsonValue::make_unsigned(o.owner_id)},
        {"sid", JsonValue::make_unsigned(o.primary_state_id)},
        {"aliases", JsonValue::make_array(std::move(aliases_json))},
        {"role", JsonValue::make_unsigned(static_cast<std::uint64_t>(o.role))},
        {"rule",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(o.restore_rule))},
        {"win", JsonValue::make_unsigned(o.window_tokens)},
        {"grp", JsonValue::make_unsigned(o.progress_group)},
        {"pgrp", JsonValue::make_unsigned(o.physical_group_id)},
        {"p0", JsonValue::make_unsigned(o.first_plane_index)},
        {"pc", JsonValue::make_unsigned(o.plane_count)},
        {"unif", JsonValue::make_bool(o.advances_uniformly)},
    }));
  }
  const std::string canonical = internal::write_json(JsonValue::make_object({
      {"v", JsonValue::make_unsigned(2)},
      {"geom", JsonValue::make_unsigned(struct_geom_digest)},
      {"owners", JsonValue::make_array(std::move(owners_json))},
  }));
  const auto hash = internal::sha256(internal::as_bytes(canonical));
  std::uint64_t digest = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    digest = (digest << 8U) | static_cast<std::uint64_t>(hash[i]);
  }
  layout.layout_digest = (digest == 0) ? 1ULL : digest;
  return layout;
}

inference::SessionStorageSpec derive_session_storage_spec(
    const WorkloadSettings& settings,
    const inference::HostStorageSpec& host_spec) {
  const std::size_t max_msgs =
      settings.session_max_history_messages > 0
          ? static_cast<std::size_t>(settings.session_max_history_messages)
          : std::clamp<std::size_t>(
                static_cast<std::size_t>(settings.max_context_tokens / 4), 64U,
                4096U);
  const std::size_t default_text_bytes = std::max<std::size_t>(
      host_spec.max_output_text_bytes + (64U << 10U),
      std::clamp<std::size_t>(
          static_cast<std::size_t>(settings.max_context_tokens * 8), 64U << 10U,
          8U << 20U));
  const std::size_t max_text_bytes =
      settings.session_max_history_text_bytes > 0
          ? static_cast<std::size_t>(settings.session_max_history_text_bytes)
          : default_text_bytes;

  inference::SessionStorageSpec spec;
  spec.max_context_tokens = settings.max_context_tokens;
  spec.max_history_messages = max_msgs;
  spec.max_history_text_bytes = max_text_bytes;
  spec.tool_count = settings.session_tool_count;
  spec.retained_tool_text_bytes = settings.session_retained_tool_text_bytes;
  spec.shared_prefix_scope_bytes =
      static_cast<std::size_t>(settings.session_shared_prefix_scope_bytes);
  return spec;
}

Result<MappedWeightPlan> derive_mapped_weight_spans(
    const models::ResolvedModel& model,
    const ExecutionRequirements& requirements, std::uint64_t page_size,
    std::uint64_t max_buffer_length) {
  constexpr Stage kStage = Stage::kPlanning;
  if (!planning_internal::is_power_of_two(page_size)) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "device page size must be a positive power of two");
  }
  if (max_buffer_length < page_size) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "device max_buffer_length must be at least one page");
  }
  if (!model.artifact.tensors) {
    return fail(kStage, ErrorCode::kInvalidArgument, "model has no tensor set");
  }

  struct SourceRange {
    std::uint32_t binding = 0;
    std::optional<std::string> auxiliary_name;
    std::uint32_t tensor = 0;
    std::uint64_t start = 0;
    std::uint64_t length = 0;
  };

  std::map<std::uint32_t, std::vector<SourceRange>> by_file;
  for (const WeightPlacement& placement : requirements.weights) {
    if (placement.kind != WeightPlacement::Kind::kSourceBytes) {
      continue;
    }
    if (placement.binding >= model.bindings.size()) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "weight placement binding index out of range");
    }
    const models::TensorBinding& binding = model.bindings[placement.binding];
    std::uint32_t target_tensor = binding.tensor;
    if (placement.auxiliary_name.has_value()) {
      const auto aux_it =
          std::find_if(binding.auxiliaries.begin(), binding.auxiliaries.end(),
                       [&](const models::AuxiliaryTensorRef& aux) {
                         return aux.name == *placement.auxiliary_name;
                       });
      if (aux_it == binding.auxiliaries.end()) {
        return fail(kStage, ErrorCode::kInvalidArgument,
                    "weight placement refers to unknown auxiliary tensor");
      }
      target_tensor = aux_it->tensor;
    }
    auto loc = planning_internal::locate_tensor_slice(
        model,
        planning_internal::TensorSliceRef{
            .tensor = target_tensor, .byte_offset = 0, .byte_length = 0},
        kStage);
    if (!loc) {
      return std::unexpected(loc.error());
    }
    by_file[loc->file_index].push_back(SourceRange{
        .binding = placement.binding,
        .auxiliary_name = placement.auxiliary_name,
        .tensor = target_tensor,
        .start = loc->start,
        .length = loc->length,
    });
  }

  const std::uint64_t max_span_length =
      (max_buffer_length / page_size) * page_size;
  if (max_span_length == 0) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "aligned device max_buffer_length is zero");
  }

  MappedWeightPlan plan;
  for (auto& [file_index, ranges] : by_file) {
    const std::uint64_t file_size =
        model.artifact.manifest.files[file_index].length;
    const auto mapped_end = internal::align_up(file_size, page_size);
    if (!mapped_end) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "aligned file length overflows");
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const SourceRange& a, const SourceRange& b) {
                return std::tie(a.start, a.length, a.binding,
                                a.auxiliary_name) <
                       std::tie(b.start, b.length, b.binding, b.auxiliary_name);
              });

    std::vector<std::pair<std::uint64_t, std::uint64_t>> file_intervals;
    std::size_t next = 0;
    while (next < ranges.size()) {
      const std::uint64_t begin = (ranges[next].start / page_size) * page_size;
      std::uint64_t end = begin;
      std::size_t last = next;
      for (; last < ranges.size(); ++last) {
        const SourceRange& r = ranges[last];
        const auto r_byte_end = internal::checked_add(r.start, r.length);
        if (!r_byte_end || *r_byte_end > file_size) {
          return fail(kStage, ErrorCode::kIntegrity,
                      "weight byte range lies outside its file");
        }
        std::uint64_t aligned_end_target = *r_byte_end;
        if (r.length == 0 && file_size > 0) {
          aligned_end_target = std::min(file_size, r.start + 1);
        }
        const auto r_end = internal::align_up(aligned_end_target, page_size);
        if (!r_end) {
          return fail(kStage, ErrorCode::kIntegrity,
                      "aligned weight end overflows");
        }
        const std::uint64_t clamped_end = std::min(*r_end, *mapped_end);
        if (clamped_end < begin || clamped_end - begin > max_span_length) {
          break;
        }
        end = std::max(end, clamped_end);
      }
      if (last == next) {
        return fail(kStage, ErrorCode::kResourceExhausted,
                    "a mapped source weight exceeds the device buffer length "
                    "limit");
      }

      MappedWeightSpan span;
      span.file_index = file_index;
      span.map_offset = begin;
      span.map_length = end - begin;
      span.views.reserve(last - next);
      for (std::size_t i = next; i < last; ++i) {
        span.views.push_back(MappedWeightView{
            .binding = ranges[i].binding,
            .auxiliary_name = ranges[i].auxiliary_name,
            .tensor = ranges[i].tensor,
            .offset_in_span = ranges[i].start - begin,
            .byte_length = ranges[i].length,
        });
      }
      if (span.map_length > 0) {
        file_intervals.emplace_back(span.map_offset,
                                    span.map_offset + span.map_length);
      }
      plan.spans.push_back(std::move(span));
      next = last;
    }

    // Charge the union of page-aligned mapped spans per file once, including
    // any gaps wrapped inside a span, without double-charging a shared page
    // across a max_buffer_length split.
    std::sort(file_intervals.begin(), file_intervals.end());
    std::uint64_t cur_begin = 0;
    std::uint64_t cur_end = 0;
    bool have_interval = false;
    for (const auto& [lo, hi] : file_intervals) {
      if (!have_interval) {
        cur_begin = lo;
        cur_end = hi;
        have_interval = true;
      } else if (lo <= cur_end) {
        cur_end = std::max(cur_end, hi);
      } else {
        const auto sum =
            internal::checked_add(plan.total_mapped_bytes, cur_end - cur_begin);
        if (!sum) {
          return fail(kStage, ErrorCode::kIntegrity,
                      "mapped source weight byte total overflows");
        }
        plan.total_mapped_bytes = *sum;
        cur_begin = lo;
        cur_end = hi;
      }
    }
    if (have_interval) {
      const auto sum =
          internal::checked_add(plan.total_mapped_bytes, cur_end - cur_begin);
      if (!sum) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "mapped source weight byte total overflows");
      }
      plan.total_mapped_bytes = *sum;
    }
  }
  return plan;
}

Result<ScratchLayoutPlan> plan_scratch_layout(
    const ScratchScheduleSpec& schedule, std::uint64_t max_buffer_length) {
  constexpr Stage kStage = Stage::kPlanning;
  ScratchLayoutPlan layout;
  layout.prefill_decode_overlap = schedule.allow_prefill_decode_overlap;
  layout.prediction_slots =
      std::max<std::uint32_t>(1, schedule.prediction_slots);
  layout.output_slots = std::max<std::uint32_t>(1, schedule.output_slots);
  layout.state_slots = std::max<std::uint32_t>(1, schedule.state_slots);
  layout.staging_slots = std::max<std::uint32_t>(1, schedule.staging_slots);

  if (schedule.buffers.empty()) {
    if (layout.prediction_slots > 1 || layout.output_slots > 1 ||
        layout.state_slots > 1 || layout.staging_slots > 1) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "declared concurrent scratch slots lack backing buffers");
    }
    return layout;
  }

  std::uint32_t backed_prediction_slots = 0;
  std::uint32_t backed_output_slots = 0;
  std::uint32_t backed_state_slots = 0;
  std::uint32_t backed_staging_slots = 0;

  for (const ScratchBufferSpec& spec : schedule.buffers) {
    if (spec.size_bytes == 0) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "scratch buffer spec must have positive size", spec.name);
    }
    if (!planning_internal::is_power_of_two(spec.alignment)) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "scratch buffer alignment must be a power of two", spec.name);
    }
    if (spec.first_step > spec.last_step) {
      return fail(kStage, ErrorCode::kInvalidArgument,
                  "scratch buffer lifetime has first_step > last_step",
                  spec.name);
    }
    if (spec.metal_resident && max_buffer_length > 0 &&
        spec.size_bytes > max_buffer_length) {
      return fail(kStage, ErrorCode::kResourceExhausted,
                  "scratch buffer exceeds device max_buffer_length", spec.name);
    }
    switch (spec.role) {
      case ScratchBufferRole::kGeneral:
        break;
      case ScratchBufferRole::kPrediction:
        ++backed_prediction_slots;
        break;
      case ScratchBufferRole::kOutputHandoff:
        ++backed_output_slots;
        break;
      case ScratchBufferRole::kStateTransfer:
        ++backed_state_slots;
        break;
      case ScratchBufferRole::kStaging:
        ++backed_staging_slots;
        break;
    }
  }

  if (layout.prediction_slots > 1 &&
      backed_prediction_slots < layout.prediction_slots) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "declared prediction_slots exceeds backed prediction buffers");
  }
  if (layout.output_slots > 1 && backed_output_slots < layout.output_slots) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "declared output_slots exceeds backed output handoff buffers");
  }
  if (layout.state_slots > 1 && backed_state_slots < layout.state_slots) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "declared state_slots exceeds backed state transfer buffers");
  }
  if (layout.staging_slots > 1 && backed_staging_slots < layout.staging_slots) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "declared staging_slots exceeds backed staging buffers");
  }

  // Two buffers conflict when ordering does not guarantee the earlier use
  // finishes before the next writer begins (shared rule with live admission).
  const auto conflicts = [&](const ScratchBufferSpec& a,
                             const ScratchBufferSpec& b) -> bool {
    return planning_internal::make_scratch_use_interval(a).conflicts_with(
        planning_internal::make_scratch_use_interval(b),
        schedule.allow_prefill_decode_overlap);
  };

  struct ArenaKey {
    ExecutionTarget target = ExecutionTarget::kMetal;
    bool cpu_visible = false;
    bool metal_resident = true;
    bool operator==(const ArenaKey& other) const noexcept = default;
  };

  struct OpenArena {
    std::uint32_t arena_id = 0;
    ArenaKey key;
    std::uint64_t size_bytes = 0;
    std::uint64_t alignment = 1;
    std::vector<std::size_t> placement_indices;
  };

  std::vector<std::size_t> order(schedule.buffers.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  // MEM.11 Greedy-by-Size: sort descending by size_bytes, tie-breaking on
  // alignment, first_step, id for deterministic packing.
  std::sort(order.begin(), order.end(), [&](std::size_t ia, std::size_t ib) {
    const ScratchBufferSpec& a = schedule.buffers[ia];
    const ScratchBufferSpec& b = schedule.buffers[ib];
    if (a.size_bytes != b.size_bytes) {
      return a.size_bytes > b.size_bytes;
    }
    if (a.alignment != b.alignment) {
      return a.alignment > b.alignment;
    }
    if (a.first_step != b.first_step) {
      return a.first_step < b.first_step;
    }
    return a.id < b.id;
  });

  std::vector<OpenArena> open_arenas;
  layout.placements.reserve(schedule.buffers.size());
  std::vector<std::size_t> spec_index_by_placement;
  spec_index_by_placement.reserve(schedule.buffers.size());

  for (const std::size_t idx : order) {
    const ScratchBufferSpec& spec = schedule.buffers[idx];
    if (spec.whole_buffer_required) {
      const auto arena_id = static_cast<std::uint32_t>(layout.arenas.size());
      layout.arenas.push_back(ScratchArenaSpec{
          .arena_id = arena_id,
          .target = spec.target,
          .whole_buffer = true,
          .cpu_visible = spec.cpu_visible,
          .metal_resident = spec.metal_resident,
          .size_bytes = spec.size_bytes,
          .alignment = spec.alignment,
      });
      layout.placements.push_back(ScratchPlacement{
          .buffer_id = spec.id,
          .name = spec.name,
          .phase = spec.phase,
          .target = spec.target,
          .arena_id = arena_id,
          .offset = 0,
          .size_bytes = spec.size_bytes,
          .alignment = spec.alignment,
          .first_step = spec.first_step,
          .last_step = spec.last_step,
          .whole_buffer = true,
          .cpu_visible = spec.cpu_visible,
          .metal_resident = spec.metal_resident,
          .role = spec.role,
          .slot_index = spec.slot_index,
      });
      spec_index_by_placement.push_back(idx);
      continue;
    }

    const ArenaKey key{.target = spec.target,
                       .cpu_visible = spec.cpu_visible,
                       .metal_resident = spec.metal_resident};

    // Best-fit placement inside an existing compatible arena (lowest offset
    // that respects alignment, non-overlap with conflicting placements, and
    // max_buffer_length).
    std::optional<std::size_t> chosen_open_arena;
    std::uint64_t chosen_offset = 0;

    for (std::size_t a_idx = 0; a_idx < open_arenas.size(); ++a_idx) {
      const OpenArena& arena = open_arenas[a_idx];
      if (arena.key != key) {
        continue;
      }

      std::vector<std::pair<std::uint64_t, std::uint64_t>> busy;
      for (const std::size_t p_idx : arena.placement_indices) {
        const ScratchBufferSpec& other =
            schedule.buffers[spec_index_by_placement[p_idx]];
        if (conflicts(spec, other)) {
          const ScratchPlacement& placed = layout.placements[p_idx];
          busy.emplace_back(placed.offset, placed.offset + placed.size_bytes);
        }
      }
      std::sort(busy.begin(), busy.end());

      std::uint64_t candidate = 0;
      bool overflowed = false;
      for (const auto& [busy_start, busy_end] : busy) {
        const auto aligned = internal::align_up(candidate, spec.alignment);
        if (!aligned) {
          overflowed = true;
          break;
        }
        const auto cand_end = internal::checked_add(*aligned, spec.size_bytes);
        if (!cand_end) {
          overflowed = true;
          break;
        }
        if (*cand_end <= busy_start) {
          candidate = *aligned;
          break;
        }
        if (busy_end > candidate) {
          candidate = busy_end;
        }
      }
      if (overflowed) {
        continue;
      }
      const auto final_offset = internal::align_up(candidate, spec.alignment);
      if (!final_offset) {
        continue;
      }
      const auto final_end =
          internal::checked_add(*final_offset, spec.size_bytes);
      if (!final_end) {
        continue;
      }
      if (spec.metal_resident && max_buffer_length > 0 &&
          *final_end > max_buffer_length) {
        continue;
      }
      chosen_open_arena = a_idx;
      chosen_offset = *final_offset;
      break;
    }

    if (!chosen_open_arena.has_value()) {
      const auto arena_id = static_cast<std::uint32_t>(layout.arenas.size());
      layout.arenas.push_back(ScratchArenaSpec{
          .arena_id = arena_id,
          .target = spec.target,
          .whole_buffer = false,
          .cpu_visible = spec.cpu_visible,
          .metal_resident = spec.metal_resident,
          .size_bytes = spec.size_bytes,
          .alignment = spec.alignment,
      });
      open_arenas.push_back(OpenArena{
          .arena_id = arena_id,
          .key = key,
          .size_bytes = spec.size_bytes,
          .alignment = spec.alignment,
          .placement_indices = {},
      });
      chosen_open_arena = open_arenas.size() - 1;
      chosen_offset = 0;
    }

    OpenArena& arena = open_arenas[*chosen_open_arena];
    const auto placed_end =
        internal::checked_add(chosen_offset, spec.size_bytes);
    if (!placed_end) {
      return fail(kStage, ErrorCode::kIntegrity,
                  "scratch placement offset overflows");
    }
    arena.size_bytes = std::max(arena.size_bytes, *placed_end);
    arena.alignment = std::max(arena.alignment, spec.alignment);
    ScratchArenaSpec& arena_spec = layout.arenas[arena.arena_id];
    arena_spec.size_bytes = arena.size_bytes;
    arena_spec.alignment = arena.alignment;

    const std::size_t placement_idx = layout.placements.size();
    layout.placements.push_back(ScratchPlacement{
        .buffer_id = spec.id,
        .name = spec.name,
        .phase = spec.phase,
        .target = spec.target,
        .arena_id = arena.arena_id,
        .offset = chosen_offset,
        .size_bytes = spec.size_bytes,
        .alignment = spec.alignment,
        .first_step = spec.first_step,
        .last_step = spec.last_step,
        .whole_buffer = false,
        .cpu_visible = spec.cpu_visible,
        .metal_resident = spec.metal_resident,
        .role = spec.role,
        .slot_index = spec.slot_index,
    });
    spec_index_by_placement.push_back(idx);
    arena.placement_indices.push_back(placement_idx);
  }

  // Sort placements by buffer_id for stable, deterministic inspection and JSON.
  std::sort(layout.placements.begin(), layout.placements.end(),
            [](const ScratchPlacement& a, const ScratchPlacement& b) {
              return std::tie(a.buffer_id, a.arena_id, a.offset) <
                     std::tie(b.buffer_id, b.arena_id, b.offset);
            });

  // Compute totals and MEM.11 peak live lower bounds.
  for (const ScratchArenaSpec& arena : layout.arenas) {
    if (arena.metal_resident) {
      const auto sum =
          internal::checked_add(layout.total_metal_bytes, arena.size_bytes);
      if (!sum) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "metal scratch byte total overflows");
      }
      layout.total_metal_bytes = *sum;
    } else {
      const auto sum =
          internal::checked_add(layout.total_ane_bytes, arena.size_bytes);
      if (!sum) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "ANE scratch byte total overflows");
      }
      layout.total_ane_bytes = *sum;
    }
  }
  const auto total =
      internal::checked_add(layout.total_metal_bytes, layout.total_ane_bytes);
  if (!total) {
    return fail(kStage, ErrorCode::kIntegrity, "total scratch bytes overflow");
  }
  layout.total_bytes = *total;

  // Peak live bytes across all distinct step boundaries.
  std::vector<std::int32_t> steps;
  steps.reserve(schedule.buffers.size() * 2);
  for (const ScratchBufferSpec& spec : schedule.buffers) {
    steps.push_back(spec.first_step);
    steps.push_back(spec.last_step);
  }
  std::sort(steps.begin(), steps.end());
  steps.erase(std::unique(steps.begin(), steps.end()), steps.end());

  const auto compute_peak = [&](bool metal_flag) -> std::uint64_t {
    std::uint64_t peak = 0;
    for (const std::int32_t step : steps) {
      std::uint64_t live = 0;
      for (const ScratchBufferSpec& spec : schedule.buffers) {
        if (spec.metal_resident != metal_flag) {
          continue;
        }
        if (spec.first_step <= step && step <= spec.last_step) {
          live += spec.size_bytes;
        }
      }
      peak = std::max(peak, live);
    }
    if (schedule.allow_prefill_decode_overlap) {
      // Independent prefill and decode schedules can simultaneously occupy any
      // pair of local steps `(prefill_step, decode_step)`. Count each distinct
      // buffer once when active in either schedule at that pair (including
      // `kProjectAndSample` during decode alongside live prefill activations).
      for (const std::int32_t prefill_step : steps) {
        for (const std::int32_t decode_step : steps) {
          std::uint64_t live = 0;
          for (const ScratchBufferSpec& spec : schedule.buffers) {
            if (spec.metal_resident != metal_flag) {
              continue;
            }
            const bool active_in_prefill =
                planning_internal::consumed_by_prefill_schedule(spec.phase) &&
                spec.first_step <= prefill_step &&
                prefill_step <= spec.last_step;
            const bool active_in_decode =
                planning_internal::consumed_by_decode_schedule(spec.phase) &&
                spec.first_step <= decode_step && decode_step <= spec.last_step;
            if (active_in_prefill || active_in_decode) {
              live += spec.size_bytes;
            }
          }
          peak = std::max(peak, live);
        }
      }
    }
    return peak;
  };

  layout.peak_live_metal_bytes = compute_peak(true);
  layout.peak_live_ane_bytes = compute_peak(false);
  return layout;
}

}  // namespace metallm::runtime
