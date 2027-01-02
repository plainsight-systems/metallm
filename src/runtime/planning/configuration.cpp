#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "models/store/store_internal.hpp"
#include "runtime/planning/planning_internal.hpp"

namespace metallm::runtime {

using internal::fail;
using internal::JsonLimits;
using internal::JsonValue;

namespace {

constexpr Stage kStage = Stage::kPlanning;
constexpr std::uint32_t kPlanFormatVersion =
    planning_internal::kExecutionPlanFormatVersion;
constexpr std::uint32_t kConfigPointerVersion = 1;
constexpr std::uint32_t kProfileVersion = 1;
constexpr std::uint64_t kMaxPlanJsonBytes = 64U << 20U;
constexpr std::uint64_t kMaxSmallJsonBytes = 1U << 20U;

std::filesystem::path profile_path(const models::ModelStore& store) {
  return store.state()->derived / "installation-profile.json";
}

std::filesystem::path plan_file_path(const models::ModelStore& store,
                                     std::string_view plan_id) {
  return store.state()->derived / "plans" / std::string(plan_id) / "plan.json";
}

std::filesystem::path config_pointer_path(
    const models::ModelStore& store, const models::ArtifactId& artifact_id,
    const models::ModelSelection& selection) {
  return store.state()->derived / "configs" / artifact_id.hex /
         (planning_internal::selection_storage_key(selection) + ".json");
}

std::filesystem::path transform_weight_path(const models::ModelStore& store,
                                            std::string_view derived_key) {
  return store.state()->derived / std::string(derived_key) / "weight.bin";
}

std::filesystem::path graph_file_path(const models::ModelStore& store,
                                      std::string_view graph_id) {
  return store.state()->derived / "graphs" / std::string(graph_id) /
         "graph.json";
}

JsonValue make_double(double value) {
  JsonValue v;
  v.kind = JsonValue::Kind::kDouble;
  v.number = value;
  return v;
}

Result<std::uint64_t> req_u64(const JsonValue& obj, std::string_view key,
                              std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing unsigned field: " + std::string(key),
                std::string(file));
  }
  const auto val = v->as_uint64();
  if (!val) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing unsigned field: " + std::string(key),
                std::string(file));
  }
  return *val;
}

Result<std::int64_t> req_i64(const JsonValue& obj, std::string_view key,
                             std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing signed field: " + std::string(key), std::string(file));
  }
  const auto val = v->as_int64();
  if (!val) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing signed field: " + std::string(key), std::string(file));
  }
  return *val;
}

Result<bool> req_bool(const JsonValue& obj, std::string_view key,
                      std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing bool field: " + std::string(key), std::string(file));
  }
  const auto val = v->as_bool();
  if (!val) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing bool field: " + std::string(key), std::string(file));
  }
  return *val;
}

Result<std::string> req_str(const JsonValue& obj, std::string_view key,
                            std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr || v->as_string() == nullptr) {
    return fail(kStage, ErrorCode::kMalformed,
                "missing string field: " + std::string(key), std::string(file));
  }
  return *v->as_string();
}

// --- JSON serialization for InstallationProfile ----------------------------

std::string serialize_profile(const InstallationProfile& profile) {
  std::vector<JsonValue> families;
  families.reserve(profile.device.apple_families.size());
  for (const int fam : profile.device.apple_families) {
    families.push_back(JsonValue::make_integer(fam));
  }
  return internal::write_json(JsonValue::make_object({
      {"format_version", JsonValue::make_unsigned(kProfileVersion)},
      {"abi_version", JsonValue::make_unsigned(profile.abi_version)},
      {"name", JsonValue::make_string(profile.device.name)},
      {"registry_id", JsonValue::make_unsigned(profile.device.registry_id)},
      {"apple_families", JsonValue::make_array(std::move(families))},
      {"unified_memory", JsonValue::make_bool(profile.device.unified_memory)},
      {"max_buffer_length",
       JsonValue::make_unsigned(profile.device.max_buffer_length)},
      {"recommended_max_working_set",
       JsonValue::make_unsigned(profile.device.recommended_max_working_set)},
      {"page_size", JsonValue::make_unsigned(profile.device.page_size)},
      {"unified_memory_bytes",
       JsonValue::make_unsigned(profile.device.unified_memory_bytes)},
      {"os_build", JsonValue::make_string(profile.device.os_build)},
      {"os_major_version",
       JsonValue::make_unsigned(profile.device.os_major_version)},
      {"os_minor_version",
       JsonValue::make_unsigned(profile.device.os_minor_version)},
      {"supports_metal4", JsonValue::make_bool(profile.device.supports_metal4)},
      {"max_threadgroup_memory_length",
       JsonValue::make_unsigned(profile.device.max_threadgroup_memory_length)},
      {"max_threads_per_threadgroup_x",
       JsonValue::make_unsigned(profile.device.max_threads_per_threadgroup_x)},
      {"max_threads_per_threadgroup_y",
       JsonValue::make_unsigned(profile.device.max_threads_per_threadgroup_y)},
      {"max_threads_per_threadgroup_z",
       JsonValue::make_unsigned(profile.device.max_threads_per_threadgroup_z)},
  }));
}

Result<InstallationProfile> parse_profile(std::string_view text,
                                          std::string_view file) {
  auto parsed = internal::parse_json(
      text, JsonLimits{.max_bytes = kMaxSmallJsonBytes}, kStage, file);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (!parsed->is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "profile is not a JSON object",
                std::string(file));
  }
  auto ver = req_u64(*parsed, "format_version", file);
  auto abi = req_u64(*parsed, "abi_version", file);
  auto name = req_str(*parsed, "name", file);
  auto reg_id = req_u64(*parsed, "registry_id", file);
  auto unified = req_bool(*parsed, "unified_memory", file);
  auto max_buf = req_u64(*parsed, "max_buffer_length", file);
  auto rec_ws = req_u64(*parsed, "recommended_max_working_set", file);
  auto page = req_u64(*parsed, "page_size", file);
  auto ram = req_u64(*parsed, "unified_memory_bytes", file);
  auto os_build = req_str(*parsed, "os_build", file);
  if (!ver || !abi || !name || !reg_id || !unified || !max_buf || !rec_ws ||
      !page || !ram || !os_build) {
    return fail(kStage, ErrorCode::kMalformed,
                "installation profile is corrupt", std::string(file));
  }
  if (*ver != kProfileVersion) {
    return fail(kStage, ErrorCode::kInconsistent,
                "unsupported installation profile version", std::string(file));
  }
  InstallationProfile profile;
  profile.abi_version = static_cast<std::uint32_t>(*abi);
  profile.device.name = std::move(*name);
  profile.device.registry_id = *reg_id;
  profile.device.unified_memory = *unified;
  profile.device.max_buffer_length = *max_buf;
  profile.device.recommended_max_working_set = *rec_ws;
  profile.device.page_size = *page;
  profile.device.unified_memory_bytes = *ram;
  profile.device.os_build = std::move(*os_build);
  if (const JsonValue* v = parsed->find("os_major_version"); v != nullptr) {
    if (const auto u = v->as_uint64(); u.has_value()) {
      profile.device.os_major_version = static_cast<std::uint32_t>(*u);
    }
  }
  if (const JsonValue* v = parsed->find("os_minor_version"); v != nullptr) {
    if (const auto u = v->as_uint64(); u.has_value()) {
      profile.device.os_minor_version = static_cast<std::uint32_t>(*u);
    }
  }
  if (const JsonValue* v = parsed->find("supports_metal4"); v != nullptr) {
    if (const auto b = v->as_bool(); b.has_value()) {
      profile.device.supports_metal4 = *b;
    }
  }
  if (const JsonValue* v = parsed->find("max_threadgroup_memory_length");
      v != nullptr) {
    if (const auto u = v->as_uint64(); u.has_value()) {
      profile.device.max_threadgroup_memory_length = *u;
    }
  }
  if (const JsonValue* v = parsed->find("max_threads_per_threadgroup_x");
      v != nullptr) {
    if (const auto u = v->as_uint64(); u.has_value()) {
      profile.device.max_threads_per_threadgroup_x =
          static_cast<std::uint32_t>(*u);
    }
  }
  if (const JsonValue* v = parsed->find("max_threads_per_threadgroup_y");
      v != nullptr) {
    if (const auto u = v->as_uint64(); u.has_value()) {
      profile.device.max_threads_per_threadgroup_y =
          static_cast<std::uint32_t>(*u);
    }
  }
  if (const JsonValue* v = parsed->find("max_threads_per_threadgroup_z");
      v != nullptr) {
    if (const auto u = v->as_uint64(); u.has_value()) {
      profile.device.max_threads_per_threadgroup_z =
          static_cast<std::uint32_t>(*u);
    }
  }
  if (const JsonValue* fams = parsed->find("apple_families");
      fams != nullptr && fams->is_array()) {
    for (const JsonValue& item : fams->items) {
      auto v = item.as_int64();
      if (!v) {
        return fail(kStage, ErrorCode::kMalformed,
                    "invalid apple_families entry", std::string(file));
      }
      profile.device.apple_families.push_back(static_cast<int>(*v));
    }
  }
  return profile;
}

// --- JSON serialization for ActiveConfigPointer ----------------------------

struct ActiveConfigPointer {
  std::string plan_id;
  std::string implementation_id;
  AnePrefillPolicy ane_prefill_policy = AnePrefillPolicy::kAuto;
  ExecutionTarget recommended_fresh_target = ExecutionTarget::kMetal;
  ExecutionTarget selected_fresh_target = ExecutionTarget::kMetal;
  ExecutionTarget selected_resumed_target = ExecutionTarget::kMetal;
};

std::string serialize_config_pointer(const ExecutionPlan& plan) {
  return internal::write_json(JsonValue::make_object({
      {"format_version", JsonValue::make_unsigned(kConfigPointerVersion)},
      {"plan_id", JsonValue::make_string(std::string(plan.plan_id()))},
      {"artifact_id", JsonValue::make_string(plan.artifact_id().hex)},
      {"implementation_id",
       JsonValue::make_string(std::string(plan.implementation_id()))},
      {"ane_prefill_policy",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(plan.requested_ane_prefill_policy()))},
      {"recommended_fresh_target",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(
           plan.prefill_preview().recommended_fresh_target))},
      {"selected_fresh_target",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(
           plan.prefill_preview().selected_fresh_target))},
      {"selected_resumed_target",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(
           plan.prefill_preview().selected_resumed_target))},
  }));
}

Result<ActiveConfigPointer> parse_config_pointer(std::string_view text,
                                                 std::string_view file) {
  auto parsed = internal::parse_json(
      text, JsonLimits{.max_bytes = kMaxSmallJsonBytes}, kStage, file);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (!parsed->is_object()) {
    return fail(kStage, ErrorCode::kMalformed,
                "config pointer is not a JSON object", std::string(file));
  }
  auto ver = req_u64(*parsed, "format_version", file);
  auto plan_id = req_str(*parsed, "plan_id", file);
  auto impl_id = req_str(*parsed, "implementation_id", file);
  auto policy = req_u64(*parsed, "ane_prefill_policy", file);
  auto rec_fresh = req_u64(*parsed, "recommended_fresh_target", file);
  auto sel_fresh = req_u64(*parsed, "selected_fresh_target", file);
  auto sel_resumed = req_u64(*parsed, "selected_resumed_target", file);
  if (!ver || !plan_id || !impl_id || !policy || !rec_fresh || !sel_fresh ||
      !sel_resumed) {
    return fail(kStage, ErrorCode::kMalformed, "config pointer is corrupt",
                std::string(file));
  }
  if (*ver != kConfigPointerVersion) {
    return fail(kStage, ErrorCode::kInconsistent,
                "unsupported config pointer version", std::string(file));
  }
  return ActiveConfigPointer{
      .plan_id = std::move(*plan_id),
      .implementation_id = std::move(*impl_id),
      .ane_prefill_policy = static_cast<AnePrefillPolicy>(*policy),
      .recommended_fresh_target = static_cast<ExecutionTarget>(*rec_fresh),
      .selected_fresh_target = static_cast<ExecutionTarget>(*sel_fresh),
      .selected_resumed_target = static_cast<ExecutionTarget>(*sel_resumed),
  };
}

// --- JSON serialization for ExecutionPlan ----------------------------------

JsonValue serialize_settings(const WorkloadSettings& s) {
  return JsonValue::make_object({
      {"cache_budget_bytes", JsonValue::make_unsigned(s.cache_budget_bytes)},
      {"worker_limit", JsonValue::make_unsigned(s.worker_limit)},
      {"max_context_tokens", JsonValue::make_unsigned(s.max_context_tokens)},
      {"max_batch_tokens", JsonValue::make_unsigned(s.max_batch_tokens)},
      {"ane_prefill",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(s.ane_prefill))},
      {"max_output_tokens", JsonValue::make_unsigned(s.max_output_tokens)},
      {"max_output_text_bytes",
       JsonValue::make_unsigned(s.max_output_text_bytes)},
      {"max_output_queue_bytes",
       JsonValue::make_unsigned(s.max_output_queue_bytes)},
      {"max_in_flight_requests",
       JsonValue::make_unsigned(s.max_in_flight_requests)},
      {"scratch_pool_size", JsonValue::make_unsigned(s.scratch_pool_size)},
      {"max_cache_entries", JsonValue::make_unsigned(s.max_cache_entries)},
      {"max_stop_strings", JsonValue::make_unsigned(s.max_stop_strings)},
      {"max_stop_string_bytes",
       JsonValue::make_unsigned(s.max_stop_string_bytes)},
      {"max_stop_tokens", JsonValue::make_unsigned(s.max_stop_tokens)},
      {"reserved_sessions", JsonValue::make_unsigned(s.reserved_sessions)},
      {"session_max_history_messages",
       JsonValue::make_unsigned(s.session_max_history_messages)},
      {"session_max_history_text_bytes",
       JsonValue::make_unsigned(s.session_max_history_text_bytes)},
      {"session_tool_count", JsonValue::make_unsigned(s.session_tool_count)},
      {"session_retained_tool_text_bytes",
       JsonValue::make_unsigned(s.session_retained_tool_text_bytes)},
      {"session_shared_prefix_scope_bytes",
       JsonValue::make_unsigned(s.session_shared_prefix_scope_bytes)},
      {"gpu_retained_checkpoint_slots",
       JsonValue::make_unsigned(s.gpu_retained_checkpoint_slots)},
      {"extra_paged_cache_pages",
       JsonValue::make_unsigned(s.extra_paged_cache_pages)},
      {"diagnostic_mode", JsonValue::make_bool(s.diagnostic_mode)},
  });
}

Result<WorkloadSettings> parse_settings(const JsonValue& obj,
                                        std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "settings is not an object",
                std::string(file));
  }
  auto cache = req_u64(obj, "cache_budget_bytes", file);
  auto workers = req_u64(obj, "worker_limit", file);
  auto ctx = req_u64(obj, "max_context_tokens", file);
  auto batch = req_u64(obj, "max_batch_tokens", file);
  auto ane = req_u64(obj, "ane_prefill", file);
  auto max_out = req_u64(obj, "max_output_tokens", file);
  auto max_out_txt = req_u64(obj, "max_output_text_bytes", file);
  auto max_q = req_u64(obj, "max_output_queue_bytes", file);
  auto max_inf = req_u64(obj, "max_in_flight_requests", file);
  auto scratch_pool = req_u64(obj, "scratch_pool_size", file);
  auto cache_ent = req_u64(obj, "max_cache_entries", file);
  auto stop_str = req_u64(obj, "max_stop_strings", file);
  auto stop_str_b = req_u64(obj, "max_stop_string_bytes", file);
  auto stop_tok = req_u64(obj, "max_stop_tokens", file);
  auto res_sess = req_u64(obj, "reserved_sessions", file);
  auto sess_msg = req_u64(obj, "session_max_history_messages", file);
  auto sess_txt = req_u64(obj, "session_max_history_text_bytes", file);
  auto sess_tools = req_u64(obj, "session_tool_count", file);
  auto sess_tool_b = req_u64(obj, "session_retained_tool_text_bytes", file);
  auto sess_scope = req_u64(obj, "session_shared_prefix_scope_bytes", file);
  auto gpu_ckpts = req_u64(obj, "gpu_retained_checkpoint_slots", file);
  auto extra_pgs = req_u64(obj, "extra_paged_cache_pages", file);
  auto diag = req_bool(obj, "diagnostic_mode", file);
  if (!cache || !workers || !ctx || !batch || !ane || !max_out ||
      !max_out_txt || !max_q || !max_inf || !scratch_pool || !cache_ent ||
      !stop_str || !stop_str_b || !stop_tok || !res_sess || !sess_msg ||
      !sess_txt || !sess_tools || !sess_tool_b || !sess_scope || !gpu_ckpts ||
      !extra_pgs || !diag) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt WorkloadSettings",
                std::string(file));
  }
  return WorkloadSettings{
      .cache_budget_bytes = *cache,
      .worker_limit = static_cast<std::uint32_t>(*workers),
      .max_context_tokens = *ctx,
      .max_batch_tokens = static_cast<std::uint32_t>(*batch),
      .ane_prefill = static_cast<AnePrefillPolicy>(*ane),
      .max_output_tokens = static_cast<std::uint32_t>(*max_out),
      .max_output_text_bytes = static_cast<std::uint32_t>(*max_out_txt),
      .max_output_queue_bytes = static_cast<std::uint32_t>(*max_q),
      .max_in_flight_requests = static_cast<std::uint32_t>(*max_inf),
      .scratch_pool_size = static_cast<std::uint32_t>(*scratch_pool),
      .max_cache_entries = static_cast<std::uint32_t>(*cache_ent),
      .max_stop_strings = static_cast<std::uint32_t>(*stop_str),
      .max_stop_string_bytes = static_cast<std::uint32_t>(*stop_str_b),
      .max_stop_tokens = static_cast<std::uint32_t>(*stop_tok),
      .reserved_sessions = static_cast<std::uint32_t>(*res_sess),
      .session_max_history_messages = static_cast<std::uint32_t>(*sess_msg),
      .session_max_history_text_bytes = static_cast<std::uint32_t>(*sess_txt),
      .session_tool_count = static_cast<std::uint32_t>(*sess_tools),
      .session_retained_tool_text_bytes =
          static_cast<std::uint32_t>(*sess_tool_b),
      .session_shared_prefix_scope_bytes = *sess_scope,
      .gpu_retained_checkpoint_slots = static_cast<std::uint32_t>(*gpu_ckpts),
      .extra_paged_cache_pages = static_cast<std::uint32_t>(*extra_pgs),
      .diagnostic_mode = *diag,
  };
}

JsonValue serialize_evidence(const MeasuredPlacementEvidence& ev) {
  std::vector<JsonValue::Member> m = {
      {"prefers_ane_fresh", JsonValue::make_bool(ev.prefers_ane_fresh)},
      {"prefers_ane_resumed", JsonValue::make_bool(ev.prefers_ane_resumed)},
      {"min_overlap_prompt_tokens",
       JsonValue::make_unsigned(ev.min_overlap_prompt_tokens)},
      {"max_overlap_prompt_tokens",
       JsonValue::make_unsigned(ev.max_overlap_prompt_tokens)},
      {"rationale", JsonValue::make_string(ev.rationale)},
  };
  if (ev.ane_ttft_ms) {
    m.emplace_back("ane_ttft_ms", make_double(*ev.ane_ttft_ms));
  }
  if (ev.metal_ttft_ms) {
    m.emplace_back("metal_ttft_ms", make_double(*ev.metal_ttft_ms));
  }
  if (ev.ongoing_decode_p95_delta_ms) {
    m.emplace_back("ongoing_decode_p95_delta_ms",
                   make_double(*ev.ongoing_decode_p95_delta_ms));
  }
  if (ev.transfer_cost_ms) {
    m.emplace_back("transfer_cost_ms", make_double(*ev.transfer_cost_ms));
  }
  return JsonValue::make_object(std::move(m));
}

Result<MeasuredPlacementEvidence> parse_evidence(const JsonValue& obj,
                                                 std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "evidence is not an object",
                std::string(file));
  }
  auto pf = req_bool(obj, "prefers_ane_fresh", file);
  auto pr = req_bool(obj, "prefers_ane_resumed", file);
  auto rat = req_str(obj, "rationale", file);
  if (!pf || !pr || !rat) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt evidence",
                std::string(file));
  }
  MeasuredPlacementEvidence ev;
  ev.prefers_ane_fresh = *pf;
  ev.prefers_ane_resumed = *pr;
  if (const JsonValue* v = obj.find("min_overlap_prompt_tokens");
      v != nullptr) {
    if (const auto u = v->as_uint64()) {
      ev.min_overlap_prompt_tokens = static_cast<std::uint32_t>(*u);
    }
  }
  if (const JsonValue* v = obj.find("max_overlap_prompt_tokens");
      v != nullptr) {
    if (const auto u = v->as_uint64()) {
      ev.max_overlap_prompt_tokens = static_cast<std::uint32_t>(*u);
    }
  }
  ev.rationale = std::move(*rat);
  if (const JsonValue* v = obj.find("ane_ttft_ms"); v != nullptr) {
    ev.ane_ttft_ms = v->as_double();
  }
  if (const JsonValue* v = obj.find("metal_ttft_ms"); v != nullptr) {
    ev.metal_ttft_ms = v->as_double();
  }
  if (const JsonValue* v = obj.find("ongoing_decode_p95_delta_ms");
      v != nullptr) {
    ev.ongoing_decode_p95_delta_ms = v->as_double();
  }
  if (const JsonValue* v = obj.find("transfer_cost_ms"); v != nullptr) {
    ev.transfer_cost_ms = v->as_double();
  }
  return ev;
}

JsonValue serialize_preview(const PrefillPlacementPreview& p) {
  std::vector<JsonValue> reasons;
  reasons.reserve(p.reasons.size());
  for (const std::string& r : p.reasons) {
    reasons.push_back(JsonValue::make_string(r));
  }
  std::vector<JsonValue::Member> m = {
      {"requested_policy", JsonValue::make_unsigned(
                               static_cast<std::uint64_t>(p.requested_policy))},
      {"ane_available", JsonValue::make_bool(p.ane_available)},
      {"ane_fresh_eligible", JsonValue::make_bool(p.ane_fresh_eligible)},
      {"ane_resumed_eligible", JsonValue::make_bool(p.ane_resumed_eligible)},
      {"recommended_fresh_target",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(p.recommended_fresh_target))},
      {"recommended_resumed_target",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(p.recommended_resumed_target))},
      {"selected_fresh_target",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(p.selected_fresh_target))},
      {"selected_resumed_target",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(p.selected_resumed_target))},
      {"policy_accepted", JsonValue::make_bool(p.policy_accepted)},
      {"reload_required", JsonValue::make_bool(p.reload_required)},
      {"metal_only_steady_bytes",
       JsonValue::make_unsigned(p.metal_only_steady_bytes)},
      {"metal_only_peak_bytes",
       JsonValue::make_unsigned(p.metal_only_peak_bytes)},
      {"selected_steady_bytes",
       JsonValue::make_unsigned(p.selected_steady_bytes)},
      {"selected_peak_bytes", JsonValue::make_unsigned(p.selected_peak_bytes)},
      {"steady_delta_bytes", JsonValue::make_integer(p.steady_delta_bytes)},
      {"peak_delta_bytes", JsonValue::make_integer(p.peak_delta_bytes)},
      {"reasons", JsonValue::make_array(std::move(reasons))},
  };
  if (p.measured_evidence.has_value()) {
    m.emplace_back("measured_evidence",
                   serialize_evidence(*p.measured_evidence));
  }
  return JsonValue::make_object(std::move(m));
}

Result<PrefillPlacementPreview> parse_preview(const JsonValue& obj,
                                              std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "preview is not an object",
                std::string(file));
  }
  auto pol = req_u64(obj, "requested_policy", file);
  auto avail = req_bool(obj, "ane_available", file);
  auto fresh_e = req_bool(obj, "ane_fresh_eligible", file);
  auto res_e = req_bool(obj, "ane_resumed_eligible", file);
  auto rec_f = req_u64(obj, "recommended_fresh_target", file);
  auto rec_r = req_u64(obj, "recommended_resumed_target", file);
  auto sel_f = req_u64(obj, "selected_fresh_target", file);
  auto sel_r = req_u64(obj, "selected_resumed_target", file);
  auto acc = req_bool(obj, "policy_accepted", file);
  auto rel = req_bool(obj, "reload_required", file);
  auto ms = req_u64(obj, "metal_only_steady_bytes", file);
  auto mp = req_u64(obj, "metal_only_peak_bytes", file);
  auto ss = req_u64(obj, "selected_steady_bytes", file);
  auto sp = req_u64(obj, "selected_peak_bytes", file);
  auto sd = req_i64(obj, "steady_delta_bytes", file);
  auto pd = req_i64(obj, "peak_delta_bytes", file);
  if (!pol || !avail || !fresh_e || !res_e || !rec_f || !rec_r || !sel_f ||
      !sel_r || !acc || !rel || !ms || !mp || !ss || !sp || !sd || !pd) {
    return fail(kStage, ErrorCode::kMalformed,
                "corrupt PrefillPlacementPreview", std::string(file));
  }
  PrefillPlacementPreview p;
  p.requested_policy = static_cast<AnePrefillPolicy>(*pol);
  p.ane_available = *avail;
  p.ane_fresh_eligible = *fresh_e;
  p.ane_resumed_eligible = *res_e;
  p.recommended_fresh_target = static_cast<ExecutionTarget>(*rec_f);
  p.recommended_resumed_target = static_cast<ExecutionTarget>(*rec_r);
  p.selected_fresh_target = static_cast<ExecutionTarget>(*sel_f);
  p.selected_resumed_target = static_cast<ExecutionTarget>(*sel_r);
  p.policy_accepted = *acc;
  p.reload_required = *rel;
  p.metal_only_steady_bytes = *ms;
  p.metal_only_peak_bytes = *mp;
  p.selected_steady_bytes = *ss;
  p.selected_peak_bytes = *sp;
  p.steady_delta_bytes = *sd;
  p.peak_delta_bytes = *pd;
  if (const JsonValue* ev = obj.find("measured_evidence"); ev != nullptr) {
    auto parsed_ev = parse_evidence(*ev, file);
    if (!parsed_ev) {
      return std::unexpected(parsed_ev.error());
    }
    p.measured_evidence = std::move(*parsed_ev);
  }
  if (const JsonValue* r_arr = obj.find("reasons");
      r_arr != nullptr && r_arr->is_array()) {
    for (const JsonValue& item : r_arr->items) {
      if (item.as_string() == nullptr) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt preview reason",
                    std::string(file));
      }
      p.reasons.push_back(*item.as_string());
    }
  }
  return p;
}

JsonValue serialize_ane_capability(const AnePrefillCapability& c) {
  std::vector<JsonValue::Member> m = {
      {"full_graph_coverage", JsonValue::make_bool(c.full_graph_coverage)},
      {"exports_all_state_to_metal",
       JsonValue::make_bool(c.exports_all_state_to_metal)},
      {"exports_final_normalized_row",
       JsonValue::make_bool(c.exports_final_normalized_row)},
      {"masks_last_chunk_padding",
       JsonValue::make_bool(c.masks_last_chunk_padding)},
      {"imports_prefix_from_metal",
       JsonValue::make_bool(c.imports_prefix_from_metal)},
      {"direct_shared_backing", JsonValue::make_bool(c.direct_shared_backing)},
      {"supports_staged_transfer",
       JsonValue::make_bool(c.supports_staged_transfer)},
      {"kv_output_encoding",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(c.kv_output_encoding))},
      {"kv_output_alignment", JsonValue::make_unsigned(c.kv_output_alignment)},
      {"max_chunk_tokens", JsonValue::make_unsigned(c.max_chunk_tokens)},
      {"ane_weight_bytes", JsonValue::make_unsigned(c.ane_weight_bytes)},
      {"shares_resident_weights_with_metal",
       JsonValue::make_bool(c.shares_resident_weights_with_metal)},
      {"ane_scratch_bytes", JsonValue::make_unsigned(c.ane_scratch_bytes)},
      {"handoff_staging_bytes",
       JsonValue::make_unsigned(c.handoff_staging_bytes)},
      {"retained_metal_fallback_bytes",
       JsonValue::make_unsigned(c.retained_metal_fallback_bytes)},
      {"ane_preparation_peak_bytes",
       JsonValue::make_unsigned(c.ane_preparation_peak_bytes)},
      {"max_concurrent_predictions",
       JsonValue::make_unsigned(c.max_concurrent_predictions)},
      {"output_handoff_slots",
       JsonValue::make_unsigned(c.output_handoff_slots)},
      {"state_transfer_slots",
       JsonValue::make_unsigned(c.state_transfer_slots)},
      {"staging_slots", JsonValue::make_unsigned(c.staging_slots)},
      {"supports_overlap_with_decode",
       JsonValue::make_bool(c.supports_overlap_with_decode)},
      {"ineligibility_reason", JsonValue::make_string(c.ineligibility_reason)},
  };
  if (c.measured_evidence) {
    m.emplace_back("measured_evidence",
                   serialize_evidence(*c.measured_evidence));
  }
  return JsonValue::make_object(std::move(m));
}

Result<AnePrefillCapability> parse_ane_capability(const JsonValue& obj,
                                                  std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed,
                "ane_capability is not an object", std::string(file));
  }
  auto fgc = req_bool(obj, "full_graph_coverage", file);
  auto eas = req_bool(obj, "exports_all_state_to_metal", file);
  auto efn = req_bool(obj, "exports_final_normalized_row", file);
  auto mlp = req_bool(obj, "masks_last_chunk_padding", file);
  auto ipm = req_bool(obj, "imports_prefix_from_metal", file);
  auto dsb = req_bool(obj, "direct_shared_backing", file);
  auto sst = req_bool(obj, "supports_staged_transfer", file);
  auto koe = req_u64(obj, "kv_output_encoding", file);
  auto koa = req_u64(obj, "kv_output_alignment", file);
  auto mct = req_u64(obj, "max_chunk_tokens", file);
  auto awb = req_u64(obj, "ane_weight_bytes", file);
  auto srw = req_bool(obj, "shares_resident_weights_with_metal", file);
  auto asb = req_u64(obj, "ane_scratch_bytes", file);
  auto hsb = req_u64(obj, "handoff_staging_bytes", file);
  auto rfb = req_u64(obj, "retained_metal_fallback_bytes", file);
  auto app = req_u64(obj, "ane_preparation_peak_bytes", file);
  auto mcp = req_u64(obj, "max_concurrent_predictions", file);
  auto ohs = req_u64(obj, "output_handoff_slots", file);
  auto sts = req_u64(obj, "state_transfer_slots", file);
  auto ss = req_u64(obj, "staging_slots", file);
  auto sod = req_bool(obj, "supports_overlap_with_decode", file);
  auto ir = req_str(obj, "ineligibility_reason", file);
  if (!fgc || !eas || !efn || !mlp || !ipm || !dsb || !sst || !koe || !koa ||
      !mct || !awb || !srw || !asb || !hsb || !rfb || !app || !mcp || !ohs ||
      !sts || !ss || !sod || !ir) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt AnePrefillCapability",
                std::string(file));
  }
  AnePrefillCapability c;
  c.full_graph_coverage = *fgc;
  c.exports_all_state_to_metal = *eas;
  c.exports_final_normalized_row = *efn;
  c.masks_last_chunk_padding = *mlp;
  c.imports_prefix_from_metal = *ipm;
  c.direct_shared_backing = *dsb;
  c.supports_staged_transfer = *sst;
  c.kv_output_encoding = static_cast<Encoding>(*koe);
  c.kv_output_alignment = *koa;
  c.max_chunk_tokens = static_cast<std::uint32_t>(*mct);
  c.ane_weight_bytes = *awb;
  c.shares_resident_weights_with_metal = *srw;
  c.ane_scratch_bytes = *asb;
  c.handoff_staging_bytes = *hsb;
  c.retained_metal_fallback_bytes = *rfb;
  c.ane_preparation_peak_bytes = *app;
  c.max_concurrent_predictions = static_cast<std::uint32_t>(*mcp);
  c.output_handoff_slots = static_cast<std::uint32_t>(*ohs);
  c.state_transfer_slots = static_cast<std::uint32_t>(*sts);
  c.staging_slots = static_cast<std::uint32_t>(*ss);
  c.supports_overlap_with_decode = *sod;
  c.ineligibility_reason = std::move(*ir);
  if (const JsonValue* ev = obj.find("measured_evidence"); ev != nullptr) {
    auto parsed = parse_evidence(*ev, file);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    c.measured_evidence = std::move(*parsed);
  }
  return c;
}

JsonValue serialize_requirements(const ExecutionRequirements& req) {
  std::vector<JsonValue> weights;
  weights.reserve(req.weights.size());
  for (const WeightPlacement& w : req.weights) {
    std::vector<JsonValue::Member> m = {
        {"binding", JsonValue::make_unsigned(w.binding)},
        {"kind", JsonValue::make_unsigned(static_cast<std::uint64_t>(w.kind))},
        {"transform_output", JsonValue::make_unsigned(w.transform_output)},
        {"view_offset", JsonValue::make_unsigned(w.view_offset)},
        {"view_length", JsonValue::make_unsigned(w.view_length)},
    };
    if (w.auxiliary_name) {
      m.emplace_back("auxiliary_name",
                     JsonValue::make_string(*w.auxiliary_name));
    }
    weights.push_back(JsonValue::make_object(std::move(m)));
  }

  std::vector<JsonValue> transforms;
  transforms.reserve(req.transforms.size());
  for (const TransformOutputSpec& t : req.transforms) {
    std::vector<JsonValue> inputs;
    inputs.reserve(t.inputs.size());
    for (const TransformInput& in : t.inputs) {
      inputs.push_back(JsonValue::make_object({
          {"name", JsonValue::make_string(in.name)},
          {"tensor", JsonValue::make_unsigned(in.tensor)},
          {"byte_offset", JsonValue::make_unsigned(in.byte_offset)},
          {"byte_length", JsonValue::make_unsigned(in.byte_length)},
      }));
    }
    transforms.push_back(JsonValue::make_object({
        {"id", JsonValue::make_unsigned(t.id)},
        {"output_encoding", JsonValue::make_unsigned(
                                static_cast<std::uint64_t>(t.output_encoding))},
        {"output_bytes", JsonValue::make_unsigned(t.output_bytes)},
        {"alignment", JsonValue::make_unsigned(t.alignment)},
        {"parameters", JsonValue::make_string(t.parameters)},
        {"inputs", JsonValue::make_array(std::move(inputs))},
    }));
  }

  std::vector<JsonValue> states;
  states.reserve(req.state.size());
  for (const StateRequirement& s : req.state) {
    std::vector<JsonValue::Member> m = {
        {"state_id", JsonValue::make_unsigned(s.state_id)},
        {"owner_id", JsonValue::make_unsigned(s.owner_id)},
        {"encoding",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(s.encoding))},
        {"alignment", JsonValue::make_unsigned(s.alignment)},
        {"fixed_metadata_bytes",
         JsonValue::make_unsigned(s.fixed_metadata_bytes)},
        {"storage_access", JsonValue::make_unsigned(
                               static_cast<std::uint64_t>(s.storage_access))},
        {"attention_tile_tokens",
         JsonValue::make_unsigned(s.attention_tile_tokens)},
    };
    if (s.alias_of_state_id) {
      m.emplace_back("alias_of_state_id",
                     JsonValue::make_unsigned(*s.alias_of_state_id));
    }
    if (const auto* f = std::get_if<FullHistoryStateAllocation>(&s.retention)) {
      m.emplace_back("retention_kind", JsonValue::make_string("full"));
      m.emplace_back("bytes_per_block",
                     JsonValue::make_unsigned(f->bytes_per_block));
      m.emplace_back("block_tokens", JsonValue::make_unsigned(f->block_tokens));
    } else if (const auto* w =
                   std::get_if<WindowBoundedStateAllocation>(&s.retention)) {
      m.emplace_back("retention_kind", JsonValue::make_string("window"));
      m.emplace_back("bytes_per_block",
                     JsonValue::make_unsigned(w->bytes_per_block));
      m.emplace_back("block_tokens", JsonValue::make_unsigned(w->block_tokens));
      m.emplace_back("window_tokens",
                     JsonValue::make_unsigned(w->window_tokens));
      m.emplace_back("overlap_tokens",
                     JsonValue::make_unsigned(w->overlap_tokens));
    } else if (const auto* fx =
                   std::get_if<FixedSizeStateAllocation>(&s.retention)) {
      m.emplace_back("retention_kind", JsonValue::make_string("fixed"));
      m.emplace_back("bytes", JsonValue::make_unsigned(fx->bytes));
    }
    states.push_back(JsonValue::make_object(std::move(m)));
  }

  std::vector<JsonValue::Member> req_obj = {
      {"weights", JsonValue::make_array(std::move(weights))},
      {"transforms", JsonValue::make_array(std::move(transforms))},
      {"state", JsonValue::make_array(std::move(states))},
      {"host_overhead_bytes",
       JsonValue::make_unsigned(req.host_overhead_bytes)},
      {"transient_preparation_bytes",
       JsonValue::make_unsigned(req.transient_preparation_bytes)},
      {"costs_complete", JsonValue::make_bool(req.costs_complete)},
      {"missing_cost_reason", JsonValue::make_string(req.missing_cost_reason)},
  };
  if (req.retained_logits.has_value()) {
    req_obj.emplace_back(
        "retained_logits",
        JsonValue::make_object({
            {"encoding", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                             req.retained_logits->encoding))},
            {"alignment",
             JsonValue::make_unsigned(req.retained_logits->alignment)},
            {"max_slots",
             JsonValue::make_unsigned(req.retained_logits->max_slots)},
        }));
  }
  return JsonValue::make_object(std::move(req_obj));
}

Result<ExecutionRequirements> parse_requirements(const JsonValue& obj,
                                                 std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "requirements is not an object",
                std::string(file));
  }
  auto ho = req_u64(obj, "host_overhead_bytes", file);
  auto tp = req_u64(obj, "transient_preparation_bytes", file);
  auto cc = req_bool(obj, "costs_complete", file);
  auto mcr = req_str(obj, "missing_cost_reason", file);
  const JsonValue* w_arr = obj.find("weights");
  const JsonValue* t_arr = obj.find("transforms");
  const JsonValue* s_arr = obj.find("state");
  if (!ho || !tp || !cc || !mcr || !w_arr || !w_arr->is_array() || !t_arr ||
      !t_arr->is_array() || !s_arr || !s_arr->is_array()) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt ExecutionRequirements",
                std::string(file));
  }

  ExecutionRequirements req;
  req.host_overhead_bytes = *ho;
  req.transient_preparation_bytes = *tp;
  req.costs_complete = *cc;
  req.missing_cost_reason = std::move(*mcr);

  for (const JsonValue& item : w_arr->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt weight placement",
                  std::string(file));
    }
    auto b = req_u64(item, "binding", file);
    auto k = req_u64(item, "kind", file);
    auto to = req_u64(item, "transform_output", file);
    auto vo = req_u64(item, "view_offset", file);
    auto vl = req_u64(item, "view_length", file);
    if (!b || !k || !to || !vo || !vl) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt weight placement field", std::string(file));
    }
    WeightPlacement wp;
    wp.binding = static_cast<std::uint32_t>(*b);
    wp.kind = static_cast<WeightPlacement::Kind>(*k);
    wp.transform_output = static_cast<std::uint32_t>(*to);
    wp.view_offset = *vo;
    wp.view_length = *vl;
    if (const JsonValue* aux = item.find("auxiliary_name");
        aux && aux->as_string()) {
      wp.auxiliary_name = *aux->as_string();
    }
    req.weights.push_back(std::move(wp));
  }

  for (const JsonValue& item : t_arr->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt transform spec",
                  std::string(file));
    }
    auto id = req_u64(item, "id", file);
    auto enc = req_u64(item, "output_encoding", file);
    auto ob = req_u64(item, "output_bytes", file);
    auto al = req_u64(item, "alignment", file);
    auto params = req_str(item, "parameters", file);
    const JsonValue* in_arr = item.find("inputs");
    if (!id || !enc || !ob || !al || !params || !in_arr ||
        !in_arr->is_array()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt transform spec field",
                  std::string(file));
    }
    TransformOutputSpec spec;
    spec.id = static_cast<std::uint32_t>(*id);
    spec.output_encoding = static_cast<Encoding>(*enc);
    spec.output_bytes = *ob;
    spec.alignment = *al;
    spec.parameters = std::move(*params);
    for (const JsonValue& in_val : in_arr->items) {
      if (!in_val.is_object()) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt transform input",
                    std::string(file));
      }
      auto nm = req_str(in_val, "name", file);
      auto ten = req_u64(in_val, "tensor", file);
      auto bo = req_u64(in_val, "byte_offset", file);
      auto bl = req_u64(in_val, "byte_length", file);
      if (!nm || !ten || !bo || !bl) {
        return fail(kStage, ErrorCode::kMalformed,
                    "corrupt transform input field", std::string(file));
      }
      spec.inputs.push_back(TransformInput{
          .name = std::move(*nm),
          .tensor = static_cast<std::uint32_t>(*ten),
          .byte_offset = *bo,
          .byte_length = *bl,
      });
    }
    req.transforms.push_back(std::move(spec));
  }

  for (const JsonValue& item : s_arr->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt state requirement",
                  std::string(file));
    }
    auto sid = req_u64(item, "state_id", file);
    auto oid = req_u64(item, "owner_id", file);
    auto enc = req_u64(item, "encoding", file);
    auto al = req_u64(item, "alignment", file);
    auto meta = req_u64(item, "fixed_metadata_bytes", file);
    auto rkind = req_str(item, "retention_kind", file);
    if (!sid || !oid || !enc || !al || !meta || !rkind) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt state requirement field", std::string(file));
    }
    StateRequirement sr;
    sr.state_id = static_cast<std::uint32_t>(*sid);
    sr.owner_id = static_cast<std::uint32_t>(*oid);
    sr.encoding = static_cast<Encoding>(*enc);
    sr.alignment = *al;
    sr.fixed_metadata_bytes = *meta;
    if (const JsonValue* sa = item.find("storage_access"); sa != nullptr) {
      if (const auto sav = sa->as_uint64()) {
        sr.storage_access = static_cast<CacheStorageAccess>(*sav);
      }
    }
    if (const JsonValue* at = item.find("attention_tile_tokens");
        at != nullptr) {
      if (const auto atv = at->as_uint64()) {
        sr.attention_tile_tokens = static_cast<std::uint32_t>(*atv);
      }
    }
    if (const JsonValue* a = item.find("alias_of_state_id"); a != nullptr) {
      if (const auto a_val = a->as_uint64()) {
        sr.alias_of_state_id = static_cast<std::uint32_t>(*a_val);
      }
    }
    if (*rkind == "full") {
      auto bpb = req_u64(item, "bytes_per_block", file);
      auto bt = req_u64(item, "block_tokens", file);
      if (!bpb || !bt) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt full state",
                    std::string(file));
      }
      sr.retention = FullHistoryStateAllocation{
          .bytes_per_block = *bpb,
          .block_tokens = static_cast<std::uint32_t>(*bt),
      };
    } else if (*rkind == "window") {
      auto bpb = req_u64(item, "bytes_per_block", file);
      auto bt = req_u64(item, "block_tokens", file);
      auto wt = req_u64(item, "window_tokens", file);
      auto ot = req_u64(item, "overlap_tokens", file);
      if (!bpb || !bt || !wt || !ot) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt window state",
                    std::string(file));
      }
      sr.retention = WindowBoundedStateAllocation{
          .bytes_per_block = *bpb,
          .block_tokens = static_cast<std::uint32_t>(*bt),
          .window_tokens = *wt,
          .overlap_tokens = *ot,
      };
    } else if (*rkind == "fixed") {
      auto b = req_u64(item, "bytes", file);
      if (!b) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt fixed state",
                    std::string(file));
      }
      sr.retention = FixedSizeStateAllocation{.bytes = *b};
    } else {
      return fail(kStage, ErrorCode::kMalformed, "unknown state retention_kind",
                  std::string(file));
    }
    req.state.push_back(sr);
  }
  if (const JsonValue* rl_val = obj.find("retained_logits");
      rl_val != nullptr && rl_val->is_object()) {
    auto enc = req_u64(*rl_val, "encoding", file);
    auto al = req_u64(*rl_val, "alignment", file);
    auto ms = req_u64(*rl_val, "max_slots", file);
    if (!enc || !al || !ms) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt retained_logits requirement", std::string(file));
    }
    req.retained_logits = RetainedLogitsRequirement{
        .encoding = static_cast<Encoding>(*enc),
        .alignment = *al,
        .max_slots = static_cast<std::uint32_t>(*ms),
    };
  }
  return req;
}

JsonValue serialize_mapped_weights(const MappedWeightPlan& mwp) {
  std::vector<JsonValue> spans;
  spans.reserve(mwp.spans.size());
  for (const MappedWeightSpan& sp : mwp.spans) {
    std::vector<JsonValue> views;
    views.reserve(sp.views.size());
    for (const MappedWeightView& v : sp.views) {
      std::vector<JsonValue::Member> vm = {
          {"binding", JsonValue::make_unsigned(v.binding)},
          {"tensor", JsonValue::make_unsigned(v.tensor)},
          {"offset_in_span", JsonValue::make_unsigned(v.offset_in_span)},
          {"byte_length", JsonValue::make_unsigned(v.byte_length)},
      };
      if (v.auxiliary_name) {
        vm.emplace_back("auxiliary_name",
                        JsonValue::make_string(*v.auxiliary_name));
      }
      views.push_back(JsonValue::make_object(std::move(vm)));
    }
    spans.push_back(JsonValue::make_object({
        {"file_index", JsonValue::make_unsigned(sp.file_index)},
        {"map_offset", JsonValue::make_unsigned(sp.map_offset)},
        {"map_length", JsonValue::make_unsigned(sp.map_length)},
        {"views", JsonValue::make_array(std::move(views))},
    }));
  }
  return JsonValue::make_object({
      {"total_mapped_bytes", JsonValue::make_unsigned(mwp.total_mapped_bytes)},
      {"spans", JsonValue::make_array(std::move(spans))},
  });
}

Result<MappedWeightPlan> parse_mapped_weights(const JsonValue& obj,
                                              std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed,
                "mapped_source_weights not object", std::string(file));
  }
  auto total = req_u64(obj, "total_mapped_bytes", file);
  const JsonValue* s_arr = obj.find("spans");
  if (!total || !s_arr || !s_arr->is_array()) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt mapped_source_weights",
                std::string(file));
  }
  MappedWeightPlan mwp;
  mwp.total_mapped_bytes = *total;
  for (const JsonValue& sp_val : s_arr->items) {
    if (!sp_val.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt mapped span",
                  std::string(file));
    }
    auto fi = req_u64(sp_val, "file_index", file);
    auto mo = req_u64(sp_val, "map_offset", file);
    auto ml = req_u64(sp_val, "map_length", file);
    const JsonValue* v_arr = sp_val.find("views");
    if (!fi || !mo || !ml || !v_arr || !v_arr->is_array()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt mapped span field",
                  std::string(file));
    }
    MappedWeightSpan sp;
    sp.file_index = static_cast<std::uint32_t>(*fi);
    sp.map_offset = *mo;
    sp.map_length = *ml;
    for (const JsonValue& v_val : v_arr->items) {
      if (!v_val.is_object()) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt mapped view",
                    std::string(file));
      }
      auto b = req_u64(v_val, "binding", file);
      auto t = req_u64(v_val, "tensor", file);
      auto off = req_u64(v_val, "offset_in_span", file);
      auto len = req_u64(v_val, "byte_length", file);
      if (!b || !t || !off || !len) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt mapped view field",
                    std::string(file));
      }
      MappedWeightView vw;
      vw.binding = static_cast<std::uint32_t>(*b);
      vw.tensor = static_cast<std::uint32_t>(*t);
      vw.offset_in_span = *off;
      vw.byte_length = *len;
      if (const JsonValue* aux = v_val.find("auxiliary_name");
          aux && aux->as_string()) {
        vw.auxiliary_name = *aux->as_string();
      }
      sp.views.push_back(std::move(vw));
    }
    mwp.spans.push_back(std::move(sp));
  }
  return mwp;
}

JsonValue serialize_scratch_layout(const ScratchLayoutPlan& sl) {
  std::vector<JsonValue> arenas;
  arenas.reserve(sl.arenas.size());
  for (const ScratchArenaSpec& a : sl.arenas) {
    arenas.push_back(JsonValue::make_object({
        {"arena_id", JsonValue::make_unsigned(a.arena_id)},
        {"target",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(a.target))},
        {"whole_buffer", JsonValue::make_bool(a.whole_buffer)},
        {"cpu_visible", JsonValue::make_bool(a.cpu_visible)},
        {"metal_resident", JsonValue::make_bool(a.metal_resident)},
        {"size_bytes", JsonValue::make_unsigned(a.size_bytes)},
        {"alignment", JsonValue::make_unsigned(a.alignment)},
    }));
  }
  std::vector<JsonValue> placements;
  placements.reserve(sl.placements.size());
  for (const ScratchPlacement& p : sl.placements) {
    placements.push_back(JsonValue::make_object({
        {"buffer_id", JsonValue::make_unsigned(p.buffer_id)},
        {"name", JsonValue::make_string(p.name)},
        {"phase",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.phase))},
        {"target",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.target))},
        {"arena_id", JsonValue::make_unsigned(p.arena_id)},
        {"offset", JsonValue::make_unsigned(p.offset)},
        {"size_bytes", JsonValue::make_unsigned(p.size_bytes)},
        {"alignment", JsonValue::make_unsigned(p.alignment)},
        {"first_step", JsonValue::make_integer(p.first_step)},
        {"last_step", JsonValue::make_integer(p.last_step)},
        {"whole_buffer", JsonValue::make_bool(p.whole_buffer)},
        {"cpu_visible", JsonValue::make_bool(p.cpu_visible)},
        {"metal_resident", JsonValue::make_bool(p.metal_resident)},
        {"role", JsonValue::make_unsigned(static_cast<std::uint64_t>(p.role))},
        {"slot_index", JsonValue::make_unsigned(p.slot_index)},
    }));
  }
  return JsonValue::make_object({
      {"arenas", JsonValue::make_array(std::move(arenas))},
      {"placements", JsonValue::make_array(std::move(placements))},
      {"total_metal_bytes", JsonValue::make_unsigned(sl.total_metal_bytes)},
      {"total_ane_bytes", JsonValue::make_unsigned(sl.total_ane_bytes)},
      {"total_bytes", JsonValue::make_unsigned(sl.total_bytes)},
      {"peak_live_metal_bytes",
       JsonValue::make_unsigned(sl.peak_live_metal_bytes)},
      {"peak_live_ane_bytes", JsonValue::make_unsigned(sl.peak_live_ane_bytes)},
      {"prefill_decode_overlap",
       JsonValue::make_bool(sl.prefill_decode_overlap)},
      {"prediction_slots", JsonValue::make_unsigned(sl.prediction_slots)},
      {"output_slots", JsonValue::make_unsigned(sl.output_slots)},
      {"state_slots", JsonValue::make_unsigned(sl.state_slots)},
      {"staging_slots", JsonValue::make_unsigned(sl.staging_slots)},
  });
}

Result<ScratchLayoutPlan> parse_scratch_layout(const JsonValue& obj,
                                               std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "scratch_layout not object",
                std::string(file));
  }
  auto tm = req_u64(obj, "total_metal_bytes", file);
  auto ta = req_u64(obj, "total_ane_bytes", file);
  auto tb = req_u64(obj, "total_bytes", file);
  auto pm = req_u64(obj, "peak_live_metal_bytes", file);
  auto pa = req_u64(obj, "peak_live_ane_bytes", file);
  auto ov = req_bool(obj, "prefill_decode_overlap", file);
  auto ps = req_u64(obj, "prediction_slots", file);
  auto os = req_u64(obj, "output_slots", file);
  auto ss = req_u64(obj, "state_slots", file);
  auto sts = req_u64(obj, "staging_slots", file);
  const JsonValue* a_arr = obj.find("arenas");
  const JsonValue* p_arr = obj.find("placements");
  if (!tm || !ta || !tb || !pm || !pa || !ov || !ps || !os || !ss || !sts ||
      !a_arr || !a_arr->is_array() || !p_arr || !p_arr->is_array()) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt scratch_layout",
                std::string(file));
  }
  ScratchLayoutPlan sl;
  sl.total_metal_bytes = *tm;
  sl.total_ane_bytes = *ta;
  sl.total_bytes = *tb;
  sl.peak_live_metal_bytes = *pm;
  sl.peak_live_ane_bytes = *pa;
  sl.prefill_decode_overlap = *ov;
  sl.prediction_slots = static_cast<std::uint32_t>(*ps);
  sl.output_slots = static_cast<std::uint32_t>(*os);
  sl.state_slots = static_cast<std::uint32_t>(*ss);
  sl.staging_slots = static_cast<std::uint32_t>(*sts);

  for (const JsonValue& a_val : a_arr->items) {
    if (!a_val.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt scratch arena",
                  std::string(file));
    }
    auto aid = req_u64(a_val, "arena_id", file);
    auto tgt = req_u64(a_val, "target", file);
    auto wb = req_bool(a_val, "whole_buffer", file);
    auto cv = req_bool(a_val, "cpu_visible", file);
    auto mr = req_bool(a_val, "metal_resident", file);
    auto sz = req_u64(a_val, "size_bytes", file);
    auto al = req_u64(a_val, "alignment", file);
    if (!aid || !tgt || !wb || !cv || !mr || !sz || !al) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt scratch arena field",
                  std::string(file));
    }
    sl.arenas.push_back(ScratchArenaSpec{
        .arena_id = static_cast<std::uint32_t>(*aid),
        .target = static_cast<ExecutionTarget>(*tgt),
        .whole_buffer = *wb,
        .cpu_visible = *cv,
        .metal_resident = *mr,
        .size_bytes = *sz,
        .alignment = *al,
    });
  }
  for (const JsonValue& p_val : p_arr->items) {
    if (!p_val.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt scratch placement",
                  std::string(file));
    }
    auto bid = req_u64(p_val, "buffer_id", file);
    auto nm = req_str(p_val, "name", file);
    auto ph = req_u64(p_val, "phase", file);
    auto tgt = req_u64(p_val, "target", file);
    auto aid = req_u64(p_val, "arena_id", file);
    auto off = req_u64(p_val, "offset", file);
    auto sz = req_u64(p_val, "size_bytes", file);
    auto al = req_u64(p_val, "alignment", file);
    auto fs = req_i64(p_val, "first_step", file);
    auto ls = req_i64(p_val, "last_step", file);
    auto wb = req_bool(p_val, "whole_buffer", file);
    auto cv = req_bool(p_val, "cpu_visible", file);
    auto mr = req_bool(p_val, "metal_resident", file);
    auto rl = req_u64(p_val, "role", file);
    auto si = req_u64(p_val, "slot_index", file);
    if (!bid || !nm || !ph || !tgt || !aid || !off || !sz || !al || !fs ||
        !ls || !wb || !cv || !mr || !rl || !si) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt scratch placement field", std::string(file));
    }
    sl.placements.push_back(ScratchPlacement{
        .buffer_id = static_cast<std::uint32_t>(*bid),
        .name = std::move(*nm),
        .phase = static_cast<ExecutionPhase>(*ph),
        .target = static_cast<ExecutionTarget>(*tgt),
        .arena_id = static_cast<std::uint32_t>(*aid),
        .offset = *off,
        .size_bytes = *sz,
        .alignment = *al,
        .first_step = static_cast<std::int32_t>(*fs),
        .last_step = static_cast<std::int32_t>(*ls),
        .whole_buffer = *wb,
        .cpu_visible = *cv,
        .metal_resident = *mr,
        .role = static_cast<ScratchBufferRole>(*rl),
        .slot_index = static_cast<std::uint32_t>(*si),
    });
  }
  return sl;
}

JsonValue serialize_cache_geometry(const CachePoolGeometry& cg) {
  std::vector<JsonValue> pgroups_arr;
  pgroups_arr.reserve(cg.physical_groups.size());
  for (const PhysicalStateGroup& pg : cg.physical_groups) {
    std::vector<JsonValue> oidxs;
    oidxs.reserve(pg.owner_indices.size());
    for (const std::uint32_t oi : pg.owner_indices) {
      oidxs.push_back(JsonValue::make_unsigned(oi));
    }
    std::vector<JsonValue> pidxs;
    pidxs.reserve(pg.plane_indices.size());
    for (const std::uint32_t pi : pg.plane_indices) {
      pidxs.push_back(JsonValue::make_unsigned(pi));
    }
    pgroups_arr.push_back(JsonValue::make_object({
        {"group_id", JsonValue::make_unsigned(pg.group_id)},
        {"kind", JsonValue::make_unsigned(static_cast<std::uint64_t>(pg.kind))},
        {"access",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(pg.access))},
        {"logical_page_tokens",
         JsonValue::make_unsigned(pg.logical_page_tokens)},
        {"window_tokens", JsonValue::make_unsigned(pg.window_tokens)},
        {"overlap_tokens", JsonValue::make_unsigned(pg.overlap_tokens)},
        {"min_live_per_sequence",
         JsonValue::make_unsigned(pg.min_live_per_sequence)},
        {"capacity_count", JsonValue::make_unsigned(pg.capacity_count)},
        {"working_slot_count", JsonValue::make_unsigned(pg.working_slot_count)},
        {"retained_checkpoint_slot_count",
         JsonValue::make_unsigned(pg.retained_checkpoint_slot_count)},
        {"bytes_per_page_or_slot",
         JsonValue::make_unsigned(pg.bytes_per_page_or_slot)},
        {"total_group_bytes", JsonValue::make_unsigned(pg.total_group_bytes)},
        {"owner_indices", JsonValue::make_array(std::move(oidxs))},
        {"plane_indices", JsonValue::make_array(std::move(pidxs))},
    }));
  }
  std::vector<JsonValue> planes_arr;
  planes_arr.reserve(cg.planes.size());
  for (const CachePlaneSpec& p : cg.planes) {
    planes_arr.push_back(JsonValue::make_object({
        {"plane_index", JsonValue::make_unsigned(p.plane_index)},
        {"owner_index", JsonValue::make_unsigned(p.owner_index)},
        {"owner_id", JsonValue::make_unsigned(p.owner_id)},
        {"primary_state_id", JsonValue::make_unsigned(p.primary_state_id)},
        {"physical_group_id", JsonValue::make_unsigned(p.physical_group_id)},
        {"kind", JsonValue::make_unsigned(static_cast<std::uint64_t>(p.kind))},
        {"order",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.order))},
        {"access",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.access))},
        {"encoding",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(p.encoding))},
        {"buffer_index", JsonValue::make_unsigned(p.buffer_index)},
        {"base_offset", JsonValue::make_unsigned(p.base_offset)},
        {"total_bytes", JsonValue::make_unsigned(p.total_bytes)},
        {"alignment", JsonValue::make_unsigned(p.alignment)},
        {"logical_page_tokens",
         JsonValue::make_unsigned(p.logical_page_tokens)},
        {"token_to_row_divisor",
         JsonValue::make_unsigned(p.token_to_row_divisor)},
        {"rows_per_page", JsonValue::make_unsigned(p.rows_per_page)},
        {"heads", JsonValue::make_unsigned(p.heads)},
        {"head_dim", JsonValue::make_unsigned(p.head_dim)},
        {"row_stride_bytes", JsonValue::make_unsigned(p.row_stride_bytes)},
        {"page_or_slot_stride_bytes",
         JsonValue::make_unsigned(p.page_or_slot_stride_bytes)},
        {"page_or_slot_count", JsonValue::make_unsigned(p.page_or_slot_count)},
        {"window_tokens", JsonValue::make_unsigned(p.window_tokens)},
        {"direct_ane_compatible",
         JsonValue::make_bool(p.direct_ane_compatible)},
    }));
  }
  const CacheTransferResourceSpec& tr = cg.transfer_resources;
  JsonValue transfer_obj = JsonValue::make_object({
      {"command_slot_count", JsonValue::make_unsigned(tr.command_slot_count)},
      {"staging_slot_count", JsonValue::make_unsigned(tr.staging_slot_count)},
      {"staging_bytes_per_slot",
       JsonValue::make_unsigned(tr.staging_bytes_per_slot)},
      {"total_staging_bytes", JsonValue::make_unsigned(tr.total_staging_bytes)},
      {"max_dispatches_per_slot",
       JsonValue::make_unsigned(tr.max_dispatches_per_slot)},
      {"plane_descs_per_slot",
       JsonValue::make_unsigned(tr.plane_descs_per_slot)},
      {"page_table_entries_per_slot",
       JsonValue::make_unsigned(tr.page_table_entries_per_slot)},
      {"command_metadata_bytes_per_slot",
       JsonValue::make_unsigned(tr.command_metadata_bytes_per_slot)},
      {"total_command_metadata_bytes",
       JsonValue::make_unsigned(tr.total_command_metadata_bytes)},
      {"uses_planned_scratch_staging",
       JsonValue::make_bool(tr.uses_planned_scratch_staging)},
      {"dedicated_buffer_bytes",
       JsonValue::make_unsigned(tr.dedicated_buffer_bytes)},
  });
  return JsonValue::make_object({
      {"logical_page_tokens", JsonValue::make_unsigned(cg.logical_page_tokens)},
      {"attention_tile_tokens",
       JsonValue::make_unsigned(cg.attention_tile_tokens)},
      {"vm_page_size", JsonValue::make_unsigned(cg.vm_page_size)},
      {"physical_groups", JsonValue::make_array(std::move(pgroups_arr))},
      {"planes", JsonValue::make_array(std::move(planes_arr))},
      {"transfer_resources", std::move(transfer_obj)},
      {"total_page_pool_bytes",
       JsonValue::make_unsigned(cg.total_page_pool_bytes)},
      {"total_fixed_working_bytes",
       JsonValue::make_unsigned(cg.total_fixed_working_bytes)},
      {"total_retained_checkpoint_bytes",
       JsonValue::make_unsigned(cg.total_retained_checkpoint_bytes)},
      {"total_metadata_bytes",
       JsonValue::make_unsigned(cg.total_metadata_bytes)},
      {"total_pool_bytes", JsonValue::make_unsigned(cg.total_pool_bytes)},
      {"supports_direct_ane_kv",
       JsonValue::make_bool(cg.supports_direct_ane_kv)},
      {"supports_staged_ane_kv",
       JsonValue::make_bool(cg.supports_staged_ane_kv)},
      {"geometry_digest", JsonValue::make_unsigned(cg.geometry_digest)},
  });
}

Result<CachePoolGeometry> parse_cache_geometry(const JsonValue& cg_v,
                                               std::string_view file) {
  if (!cg_v.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "cache_geometry is not object",
                std::string(file));
  }
  auto lpt = req_u64(cg_v, "logical_page_tokens", file);
  auto att = req_u64(cg_v, "attention_tile_tokens", file);
  auto vmp = req_u64(cg_v, "vm_page_size", file);
  auto tpp = req_u64(cg_v, "total_page_pool_bytes", file);
  auto tfw = req_u64(cg_v, "total_fixed_working_bytes", file);
  auto trc = req_u64(cg_v, "total_retained_checkpoint_bytes", file);
  auto tmb = req_u64(cg_v, "total_metadata_bytes", file);
  auto tpb = req_u64(cg_v, "total_pool_bytes", file);
  auto sda = req_bool(cg_v, "supports_direct_ane_kv", file);
  auto ssa = req_bool(cg_v, "supports_staged_ane_kv", file);
  auto gdig = req_u64(cg_v, "geometry_digest", file);
  const JsonValue* pgs_v = cg_v.find("physical_groups");
  const JsonValue* pls_v = cg_v.find("planes");
  if (!lpt || !att || !vmp || !tpp || !tfw || !trc || !tmb || !tpb || !sda ||
      !ssa || !gdig || !pgs_v || !pgs_v->is_array() || !pls_v ||
      !pls_v->is_array()) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt cache_geometry",
                std::string(file));
  }
  CachePoolGeometry cg;
  cg.logical_page_tokens = static_cast<std::uint32_t>(*lpt);
  cg.attention_tile_tokens = static_cast<std::uint32_t>(*att);
  cg.vm_page_size = *vmp;
  cg.total_page_pool_bytes = *tpp;
  cg.total_fixed_working_bytes = *tfw;
  cg.total_retained_checkpoint_bytes = *trc;
  cg.total_metadata_bytes = *tmb;
  cg.total_pool_bytes = *tpb;
  cg.supports_direct_ane_kv = *sda;
  cg.supports_staged_ane_kv = *ssa;
  cg.geometry_digest = *gdig;

  if (const JsonValue* tr_v = cg_v.find("transfer_resources");
      tr_v != nullptr && tr_v->is_object()) {
    auto csc = req_u64(*tr_v, "command_slot_count", file);
    auto ssc = req_u64(*tr_v, "staging_slot_count", file);
    auto sbs = req_u64(*tr_v, "staging_bytes_per_slot", file);
    auto tsb = req_u64(*tr_v, "total_staging_bytes", file);
    auto mds = req_u64(*tr_v, "max_dispatches_per_slot", file);
    auto pds = req_u64(*tr_v, "plane_descs_per_slot", file);
    auto pts = req_u64(*tr_v, "page_table_entries_per_slot", file);
    auto cms = req_u64(*tr_v, "command_metadata_bytes_per_slot", file);
    auto tcm = req_u64(*tr_v, "total_command_metadata_bytes", file);
    auto ups = req_bool(*tr_v, "uses_planned_scratch_staging", file);
    auto dbb = req_u64(*tr_v, "dedicated_buffer_bytes", file);
    if (!csc || !ssc || !sbs || !tsb || !mds || !pds || !pts || !cms || !tcm ||
        !ups || !dbb) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt transfer_resources",
                  std::string(file));
    }
    cg.transfer_resources = CacheTransferResourceSpec{
        .command_slot_count = static_cast<std::uint32_t>(*csc),
        .staging_slot_count = static_cast<std::uint32_t>(*ssc),
        .staging_bytes_per_slot = *sbs,
        .total_staging_bytes = *tsb,
        .max_dispatches_per_slot = static_cast<std::uint32_t>(*mds),
        .plane_descs_per_slot = static_cast<std::uint32_t>(*pds),
        .page_table_entries_per_slot = static_cast<std::uint32_t>(*pts),
        .command_metadata_bytes_per_slot = *cms,
        .total_command_metadata_bytes = *tcm,
        .uses_planned_scratch_staging = *ups,
        .dedicated_buffer_bytes = *dbb,
    };
  }
  cg.physical_groups.reserve(pgs_v->items.size());
  for (const JsonValue& item : pgs_v->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt physical_group",
                  std::string(file));
    }
    auto gid = req_u64(item, "group_id", file);
    auto kind = req_u64(item, "kind", file);
    auto acc = req_u64(item, "access", file);
    auto pt = req_u64(item, "logical_page_tokens", file);
    auto wt = req_u64(item, "window_tokens", file);
    auto ot = req_u64(item, "overlap_tokens", file);
    auto ml = req_u64(item, "min_live_per_sequence", file);
    auto cap = req_u64(item, "capacity_count", file);
    auto ws = req_u64(item, "working_slot_count", file);
    auto rs = req_u64(item, "retained_checkpoint_slot_count", file);
    auto bpg = req_u64(item, "bytes_per_page_or_slot", file);
    auto tgb = req_u64(item, "total_group_bytes", file);
    const JsonValue* oi_v = item.find("owner_indices");
    const JsonValue* pi_v = item.find("plane_indices");
    if (!gid || !kind || !acc || !pt || !wt || !ot || !ml || !cap || !ws ||
        !rs || !bpg || !tgb || !oi_v || !oi_v->is_array() || !pi_v ||
        !pi_v->is_array()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt physical_group field",
                  std::string(file));
    }
    PhysicalStateGroup pg;
    pg.group_id = static_cast<std::uint32_t>(*gid);
    pg.kind = static_cast<CachePhysicalGroupKind>(*kind);
    pg.access = static_cast<CacheStorageAccess>(*acc);
    pg.logical_page_tokens = static_cast<std::uint32_t>(*pt);
    pg.window_tokens = *wt;
    pg.overlap_tokens = *ot;
    pg.min_live_per_sequence = static_cast<std::uint32_t>(*ml);
    pg.capacity_count = static_cast<std::uint32_t>(*cap);
    pg.working_slot_count = static_cast<std::uint32_t>(*ws);
    pg.retained_checkpoint_slot_count = static_cast<std::uint32_t>(*rs);
    pg.bytes_per_page_or_slot = *bpg;
    pg.total_group_bytes = *tgb;
    for (const JsonValue& el : oi_v->items) {
      auto val = el.as_uint64();
      if (!val) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt owner_indices",
                    std::string(file));
      }
      pg.owner_indices.push_back(static_cast<std::uint32_t>(*val));
    }
    for (const JsonValue& el : pi_v->items) {
      auto val = el.as_uint64();
      if (!val) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt plane_indices",
                    std::string(file));
      }
      pg.plane_indices.push_back(static_cast<std::uint32_t>(*val));
    }
    cg.physical_groups.push_back(std::move(pg));
  }

  cg.planes.reserve(pls_v->items.size());
  for (const JsonValue& item : pls_v->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt cache_plane",
                  std::string(file));
    }
    auto pi = req_u64(item, "plane_index", file);
    auto oi = req_u64(item, "owner_index", file);
    auto oid = req_u64(item, "owner_id", file);
    auto pid = req_u64(item, "primary_state_id", file);
    auto pgid = req_u64(item, "physical_group_id", file);
    auto kind = req_u64(item, "kind", file);
    auto ord = req_u64(item, "order", file);
    auto acc = req_u64(item, "access", file);
    auto enc = req_u64(item, "encoding", file);
    auto buf = req_u64(item, "buffer_index", file);
    auto off = req_u64(item, "base_offset", file);
    auto tot = req_u64(item, "total_bytes", file);
    auto al = req_u64(item, "alignment", file);
    auto pt = req_u64(item, "logical_page_tokens", file);
    auto div = req_u64(item, "token_to_row_divisor", file);
    auto rpp = req_u64(item, "rows_per_page", file);
    auto hd = req_u64(item, "heads", file);
    auto dim = req_u64(item, "head_dim", file);
    auto rstr = req_u64(item, "row_stride_bytes", file);
    auto pstr = req_u64(item, "page_or_slot_stride_bytes", file);
    auto cnt = req_u64(item, "page_or_slot_count", file);
    auto win = req_u64(item, "window_tokens", file);
    auto dane = req_bool(item, "direct_ane_compatible", file);
    if (!pi || !oi || !oid || !pid || !pgid || !kind || !ord || !acc || !enc ||
        !buf || !off || !tot || !al || !pt || !div || !rpp || !hd || !dim ||
        !rstr || !pstr || !cnt || !win || !dane) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt cache_plane field",
                  std::string(file));
    }
    cg.planes.push_back(CachePlaneSpec{
        .plane_index = static_cast<std::uint32_t>(*pi),
        .owner_index = static_cast<std::uint32_t>(*oi),
        .owner_id = static_cast<std::uint32_t>(*oid),
        .primary_state_id = static_cast<std::uint32_t>(*pid),
        .physical_group_id = static_cast<std::uint32_t>(*pgid),
        .kind = static_cast<CachePlaneKind>(*kind),
        .order = static_cast<CachePlaneOrder>(*ord),
        .access = static_cast<CacheStorageAccess>(*acc),
        .encoding = static_cast<Encoding>(*enc),
        .buffer_index = static_cast<std::uint32_t>(*buf),
        .base_offset = *off,
        .total_bytes = *tot,
        .alignment = *al,
        .logical_page_tokens = static_cast<std::uint32_t>(*pt),
        .token_to_row_divisor = static_cast<std::uint32_t>(*div),
        .rows_per_page = static_cast<std::uint32_t>(*rpp),
        .heads = static_cast<std::uint32_t>(*hd),
        .head_dim = static_cast<std::uint32_t>(*dim),
        .row_stride_bytes = *rstr,
        .page_or_slot_stride_bytes = *pstr,
        .page_or_slot_count = static_cast<std::uint32_t>(*cnt),
        .window_tokens = *win,
        .direct_ane_compatible = *dane,
    });
  }
  return cg;
}

JsonValue serialize_prepared_state_layout(const PreparedStateLayout& layout) {
  std::vector<JsonValue> owners_arr;
  owners_arr.reserve(layout.owners.size());
  for (const PreparedStateOwner& o : layout.owners) {
    std::vector<JsonValue> aliases;
    aliases.reserve(o.alias_state_ids.size());
    for (const std::uint32_t aid : o.alias_state_ids) {
      aliases.push_back(JsonValue::make_unsigned(aid));
    }
    owners_arr.push_back(JsonValue::make_object({
        {"owner_index", JsonValue::make_unsigned(o.owner_index)},
        {"owner_id", JsonValue::make_unsigned(o.owner_id)},
        {"primary_state_id", JsonValue::make_unsigned(o.primary_state_id)},
        {"alias_state_ids", JsonValue::make_array(std::move(aliases))},
        {"role", JsonValue::make_unsigned(static_cast<std::uint64_t>(o.role))},
        {"restore_rule",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(o.restore_rule))},
        {"window_tokens", JsonValue::make_unsigned(o.window_tokens)},
        {"progress_group", JsonValue::make_unsigned(o.progress_group)},
        {"physical_group_id", JsonValue::make_unsigned(o.physical_group_id)},
        {"first_plane_index", JsonValue::make_unsigned(o.first_plane_index)},
        {"plane_count", JsonValue::make_unsigned(o.plane_count)},
        {"advances_uniformly", JsonValue::make_bool(o.advances_uniformly)},
    }));
  }
  std::vector<JsonValue> groups_arr;
  groups_arr.reserve(layout.groups.size());
  for (const StateProgressGroup& g : layout.groups) {
    std::vector<JsonValue> indices;
    indices.reserve(g.owner_indices.size());
    for (const std::uint32_t idx : g.owner_indices) {
      indices.push_back(JsonValue::make_unsigned(idx));
    }
    groups_arr.push_back(JsonValue::make_object({
        {"group_id", JsonValue::make_unsigned(g.group_id)},
        {"restore_rule",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(g.restore_rule))},
        {"window_tokens", JsonValue::make_unsigned(g.window_tokens)},
        {"owner_indices", JsonValue::make_array(std::move(indices))},
    }));
  }
  return JsonValue::make_object({
      {"owners", JsonValue::make_array(std::move(owners_arr))},
      {"groups", JsonValue::make_array(std::move(groups_arr))},
      {"logical_page_tokens",
       JsonValue::make_unsigned(layout.logical_page_tokens)},
      {"attention_tile_tokens",
       JsonValue::make_unsigned(layout.attention_tile_tokens)},
      {"full_history_owner_count",
       JsonValue::make_unsigned(layout.full_history_owner_count)},
      {"sliding_window_owner_count",
       JsonValue::make_unsigned(layout.sliding_window_owner_count)},
      {"sparse_checkpoint_owner_count",
       JsonValue::make_unsigned(layout.sparse_checkpoint_owner_count)},
      {"all_uniform_full_history",
       JsonValue::make_bool(layout.all_uniform_full_history)},
      {"layout_digest", JsonValue::make_unsigned(layout.layout_digest)},
  });
}

Result<PreparedStateLayout> parse_prepared_state_layout(const JsonValue& v,
                                                        std::string_view file) {
  if (!v.is_object()) {
    return fail(kStage, ErrorCode::kMalformed,
                "prepared_state_layout is not an object", std::string(file));
  }
  const JsonValue* owners_v = v.find("owners");
  const JsonValue* groups_v = v.find("groups");
  auto lpt = req_u64(v, "logical_page_tokens", file);
  auto att = req_u64(v, "attention_tile_tokens", file);
  auto fh_cnt = req_u64(v, "full_history_owner_count", file);
  auto sw_cnt = req_u64(v, "sliding_window_owner_count", file);
  auto sp_cnt = req_u64(v, "sparse_checkpoint_owner_count", file);
  auto all_fh = req_bool(v, "all_uniform_full_history", file);
  auto digest = req_u64(v, "layout_digest", file);
  if (!owners_v || !owners_v->is_array() || !groups_v ||
      !groups_v->is_array() || !lpt || !att || !fh_cnt || !sw_cnt || !sp_cnt ||
      !all_fh || !digest) {
    return fail(kStage, ErrorCode::kMalformed,
                "corrupt prepared_state_layout header", std::string(file));
  }
  PreparedStateLayout layout;
  layout.logical_page_tokens = static_cast<std::uint32_t>(*lpt);
  layout.attention_tile_tokens = static_cast<std::uint32_t>(*att);
  layout.full_history_owner_count = static_cast<std::uint32_t>(*fh_cnt);
  layout.sliding_window_owner_count = static_cast<std::uint32_t>(*sw_cnt);
  layout.sparse_checkpoint_owner_count = static_cast<std::uint32_t>(*sp_cnt);
  layout.all_uniform_full_history = *all_fh;
  layout.layout_digest = *digest;

  layout.owners.reserve(owners_v->items.size());
  for (const JsonValue& item : owners_v->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt prepared_state_owner",
                  std::string(file));
    }
    auto oi = req_u64(item, "owner_index", file);
    auto oid = req_u64(item, "owner_id", file);
    auto pid = req_u64(item, "primary_state_id", file);
    auto role = req_u64(item, "role", file);
    auto rule = req_u64(item, "restore_rule", file);
    auto win = req_u64(item, "window_tokens", file);
    auto grp = req_u64(item, "progress_group", file);
    auto pgrp = req_u64(item, "physical_group_id", file);
    auto p0 = req_u64(item, "first_plane_index", file);
    auto pc = req_u64(item, "plane_count", file);
    auto unif = req_bool(item, "advances_uniformly", file);
    const JsonValue* aliases_v = item.find("alias_state_ids");
    if (!oi || !oid || !pid || !role || !rule || !win || !grp || !pgrp || !p0 ||
        !pc || !unif || !aliases_v || !aliases_v->is_array()) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt prepared_state_owner field", std::string(file));
    }
    PreparedStateOwner o;
    o.owner_index = static_cast<std::uint32_t>(*oi);
    o.owner_id = static_cast<std::uint32_t>(*oid);
    o.primary_state_id = static_cast<std::uint32_t>(*pid);
    o.role = static_cast<models::StateRole>(*role);
    o.restore_rule = static_cast<StateRestoreRule>(*rule);
    o.window_tokens = *win;
    o.progress_group = static_cast<std::uint32_t>(*grp);
    o.physical_group_id = static_cast<std::uint32_t>(*pgrp);
    o.first_plane_index = static_cast<std::uint32_t>(*p0);
    o.plane_count = static_cast<std::uint32_t>(*pc);
    o.advances_uniformly = *unif;
    for (const JsonValue& av : aliases_v->items) {
      auto aid = av.as_uint64();
      if (!aid) {
        return fail(kStage, ErrorCode::kMalformed,
                    "corrupt prepared_state_owner alias_state_ids",
                    std::string(file));
      }
      o.alias_state_ids.push_back(static_cast<std::uint32_t>(*aid));
    }
    layout.owners.push_back(std::move(o));
  }

  layout.groups.reserve(groups_v->items.size());
  for (const JsonValue& item : groups_v->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt state_progress_group",
                  std::string(file));
    }
    auto gid = req_u64(item, "group_id", file);
    auto rule = req_u64(item, "restore_rule", file);
    auto win = req_u64(item, "window_tokens", file);
    const JsonValue* idx_v = item.find("owner_indices");
    if (!gid || !rule || !win || !idx_v || !idx_v->is_array()) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt state_progress_group field", std::string(file));
    }
    StateProgressGroup g;
    g.group_id = static_cast<std::uint32_t>(*gid);
    g.restore_rule = static_cast<StateRestoreRule>(*rule);
    g.window_tokens = *win;
    for (const JsonValue& iv : idx_v->items) {
      auto idx = iv.as_uint64();
      if (!idx) {
        return fail(kStage, ErrorCode::kMalformed,
                    "corrupt state_progress_group owner_indices",
                    std::string(file));
      }
      g.owner_indices.push_back(static_cast<std::uint32_t>(*idx));
    }
    layout.groups.push_back(std::move(g));
  }
  return layout;
}

JsonValue serialize_state_owner_ranges(
    const std::vector<StateOwnerRange>& ranges) {
  std::vector<JsonValue> arr;
  arr.reserve(ranges.size());
  for (const StateOwnerRange& r : ranges) {
    std::vector<JsonValue> aliases;
    aliases.reserve(r.alias_state_ids.size());
    for (const std::uint32_t aid : r.alias_state_ids) {
      aliases.push_back(JsonValue::make_unsigned(aid));
    }
    arr.push_back(JsonValue::make_object({
        {"owner_id", JsonValue::make_unsigned(r.owner_id)},
        {"primary_state_id", JsonValue::make_unsigned(r.primary_state_id)},
        {"alias_state_ids", JsonValue::make_array(std::move(aliases))},
        {"physical_group_id", JsonValue::make_unsigned(r.physical_group_id)},
        {"storage_access", JsonValue::make_unsigned(
                               static_cast<std::uint64_t>(r.storage_access))},
        {"buffer_index", JsonValue::make_unsigned(r.buffer_index)},
        {"offset", JsonValue::make_unsigned(r.offset)},
        {"per_sequence_bytes", JsonValue::make_unsigned(r.per_sequence_bytes)},
        {"total_bytes", JsonValue::make_unsigned(r.total_bytes)},
        {"alignment", JsonValue::make_unsigned(r.alignment)},
        {"encoding",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(r.encoding))},
        {"block_tokens", JsonValue::make_unsigned(r.block_tokens)},
        {"token_to_row_divisor",
         JsonValue::make_unsigned(r.token_to_row_divisor)},
        {"block_stride_bytes", JsonValue::make_unsigned(r.block_stride_bytes)},
        {"block_count", JsonValue::make_unsigned(r.block_count)},
        {"first_plane_index", JsonValue::make_unsigned(r.first_plane_index)},
        {"plane_count", JsonValue::make_unsigned(r.plane_count)},
    }));
  }
  return JsonValue::make_array(std::move(arr));
}

JsonValue serialize_retained_logits_pool(const RetainedLogitsPoolSpec& p) {
  return JsonValue::make_object({
      {"buffer_index", JsonValue::make_unsigned(p.buffer_index)},
      {"offset", JsonValue::make_unsigned(p.offset)},
      {"slot_count", JsonValue::make_unsigned(p.slot_count)},
      {"vocab_size", JsonValue::make_unsigned(p.vocab_size)},
      {"row_stride_bytes", JsonValue::make_unsigned(p.row_stride_bytes)},
      {"total_bytes", JsonValue::make_unsigned(p.total_bytes)},
      {"alignment", JsonValue::make_unsigned(p.alignment)},
      {"encoding",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(p.encoding))},
  });
}

Result<RetainedLogitsPoolSpec> parse_retained_logits_pool(
    const JsonValue& obj, std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed,
                "retained_logits_pool is not an object", std::string(file));
  }
  auto bi = req_u64(obj, "buffer_index", file);
  auto off = req_u64(obj, "offset", file);
  auto sc = req_u64(obj, "slot_count", file);
  auto vs = req_u64(obj, "vocab_size", file);
  auto rs = req_u64(obj, "row_stride_bytes", file);
  auto tb = req_u64(obj, "total_bytes", file);
  auto al = req_u64(obj, "alignment", file);
  auto enc = req_u64(obj, "encoding", file);
  if (!bi || !off || !sc || !vs || !rs || !tb || !al || !enc) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt retained_logits_pool",
                std::string(file));
  }
  return RetainedLogitsPoolSpec{
      .buffer_index = static_cast<std::uint32_t>(*bi),
      .offset = *off,
      .slot_count = static_cast<std::uint32_t>(*sc),
      .vocab_size = *vs,
      .row_stride_bytes = *rs,
      .total_bytes = *tb,
      .alignment = *al,
      .encoding = static_cast<Encoding>(*enc),
  };
}

Result<std::vector<StateOwnerRange>> parse_state_owner_ranges(
    const JsonValue& arr, std::string_view file) {
  if (!arr.is_array()) {
    return fail(kStage, ErrorCode::kMalformed,
                "state_owner_ranges is not an array", std::string(file));
  }
  std::vector<StateOwnerRange> out;
  out.reserve(arr.items.size());
  for (const JsonValue& item : arr.items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt state_owner_range",
                  std::string(file));
    }
    auto oid = req_u64(item, "owner_id", file);
    auto pid = req_u64(item, "primary_state_id", file);
    auto pgid = req_u64(item, "physical_group_id", file);
    auto sacc = req_u64(item, "storage_access", file);
    auto bi = req_u64(item, "buffer_index", file);
    auto off = req_u64(item, "offset", file);
    auto ps = req_u64(item, "per_sequence_bytes", file);
    auto tb = req_u64(item, "total_bytes", file);
    auto al = req_u64(item, "alignment", file);
    auto enc = req_u64(item, "encoding", file);
    auto bt = req_u64(item, "block_tokens", file);
    auto div = req_u64(item, "token_to_row_divisor", file);
    auto bs = req_u64(item, "block_stride_bytes", file);
    auto bc = req_u64(item, "block_count", file);
    auto p0 = req_u64(item, "first_plane_index", file);
    auto pc = req_u64(item, "plane_count", file);
    const JsonValue* a_arr = item.find("alias_state_ids");
    if (!oid || !pid || !pgid || !sacc || !bi || !off || !ps || !tb || !al ||
        !enc || !bt || !div || !bs || !bc || !p0 || !pc || a_arr == nullptr ||
        !a_arr->is_array()) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt state_owner_range field", std::string(file));
    }
    StateOwnerRange r;
    r.owner_id = static_cast<std::uint32_t>(*oid);
    r.primary_state_id = static_cast<std::uint32_t>(*pid);
    r.physical_group_id = static_cast<std::uint32_t>(*pgid);
    r.storage_access = static_cast<CacheStorageAccess>(*sacc);
    r.buffer_index = static_cast<std::uint32_t>(*bi);
    r.offset = *off;
    r.per_sequence_bytes = *ps;
    r.total_bytes = *tb;
    r.alignment = *al;
    r.encoding = static_cast<Encoding>(*enc);
    r.block_tokens = static_cast<std::uint32_t>(*bt);
    r.token_to_row_divisor = static_cast<std::uint32_t>(*div);
    r.block_stride_bytes = *bs;
    r.block_count = static_cast<std::uint32_t>(*bc);
    r.first_plane_index = static_cast<std::uint32_t>(*p0);
    r.plane_count = static_cast<std::uint32_t>(*pc);
    r.alias_state_ids.reserve(a_arr->items.size());
    for (const JsonValue& el : a_arr->items) {
      const auto v = el.as_uint64();
      if (!v) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt alias_state_id",
                    std::string(file));
      }
      r.alias_state_ids.push_back(static_cast<std::uint32_t>(*v));
    }
    out.push_back(std::move(r));
  }
  return out;
}

JsonValue serialize_phase_schedule(const PhaseSchedule& sched) {
  auto make_u32_arr = [](const std::vector<std::uint32_t>& vals) {
    std::vector<JsonValue> arr;
    arr.reserve(vals.size());
    for (const std::uint32_t v : vals) {
      arr.push_back(JsonValue::make_unsigned(v));
    }
    return JsonValue::make_array(std::move(arr));
  };
  std::vector<JsonValue> steps;
  steps.reserve(sched.steps.size());
  for (const ScheduledStep& s : sched.steps) {
    std::vector<JsonValue::Member> m = {
        {"step_index", JsonValue::make_unsigned(s.step_index)},
        {"graph_op_id", JsonValue::make_unsigned(s.graph_op_id)},
        {"op_kind",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(s.op_kind))},
        {"name", JsonValue::make_string(s.name)},
        {"target",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(s.target))},
        {"weight_bindings", make_u32_arr(s.weight_bindings)},
        {"state_owner_reads", make_u32_arr(s.state_owner_reads)},
        {"state_owner_writes", make_u32_arr(s.state_owner_writes)},
        {"scratch_buffer_ids", make_u32_arr(s.scratch_buffer_ids)},
        {"dependencies", make_u32_arr(s.dependencies)},
    };
    if (s.layer.has_value()) {
      m.emplace_back("layer", JsonValue::make_unsigned(*s.layer));
    }
    steps.push_back(JsonValue::make_object(std::move(m)));
  }
  std::vector<JsonValue> prog_arr;
  prog_arr.reserve(sched.program_assets.size());
  for (const std::string& p : sched.program_assets) {
    prog_arr.push_back(JsonValue::make_string(p));
  }
  return JsonValue::make_object({
      {"phase",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(sched.phase))},
      {"default_target", JsonValue::make_unsigned(
                             static_cast<std::uint64_t>(sched.default_target))},
      {"program_assets", JsonValue::make_array(std::move(prog_arr))},
      {"steps", JsonValue::make_array(std::move(steps))},
  });
}

Result<PhaseSchedule> parse_phase_schedule(const JsonValue& obj,
                                           std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "phase_schedule not object",
                std::string(file));
  }
  auto ph = req_u64(obj, "phase", file);
  auto dt = req_u64(obj, "default_target", file);
  const JsonValue* p_arr = obj.find("program_assets");
  const JsonValue* s_arr = obj.find("steps");
  if (!ph || !dt || p_arr == nullptr || !p_arr->is_array() ||
      s_arr == nullptr || !s_arr->is_array()) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt phase_schedule",
                std::string(file));
  }
  PhaseSchedule sched;
  sched.phase = static_cast<ExecutionPhase>(*ph);
  sched.default_target = static_cast<ExecutionTarget>(*dt);
  sched.program_assets.reserve(p_arr->items.size());
  for (const JsonValue& el : p_arr->items) {
    if (el.as_string() == nullptr) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt phase_schedule program_asset", std::string(file));
    }
    sched.program_assets.push_back(*el.as_string());
  }
  sched.steps.reserve(s_arr->items.size());
  const auto read_u32_vec = [](const JsonValue& item, std::string_view key,
                               std::vector<std::uint32_t>& out) -> bool {
    const JsonValue* arr = item.find(key);
    if (arr == nullptr || !arr->is_array()) {
      return false;
    }
    out.reserve(arr->items.size());
    for (const JsonValue& el : arr->items) {
      const auto v = el.as_uint64();
      if (!v) {
        return false;
      }
      out.push_back(static_cast<std::uint32_t>(*v));
    }
    return true;
  };
  for (const JsonValue& item : s_arr->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt scheduled step",
                  std::string(file));
    }
    auto si = req_u64(item, "step_index", file);
    auto gid = req_u64(item, "graph_op_id", file);
    auto ok = req_u64(item, "op_kind", file);
    auto nm = req_str(item, "name", file);
    auto tgt = req_u64(item, "target", file);
    if (!si || !gid || !ok || !nm || !tgt) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt scheduled step field",
                  std::string(file));
    }
    ScheduledStep step;
    step.step_index = static_cast<std::uint32_t>(*si);
    step.graph_op_id = static_cast<std::uint32_t>(*gid);
    step.op_kind = static_cast<GraphOpKind>(*ok);
    step.name = std::move(*nm);
    step.target = static_cast<ExecutionTarget>(*tgt);
    if (const JsonValue* lyr = item.find("layer"); lyr != nullptr) {
      if (const auto lv = lyr->as_uint64()) {
        step.layer = static_cast<std::uint32_t>(*lv);
      }
    }
    if (!read_u32_vec(item, "weight_bindings", step.weight_bindings) ||
        !read_u32_vec(item, "state_owner_reads", step.state_owner_reads) ||
        !read_u32_vec(item, "state_owner_writes", step.state_owner_writes) ||
        !read_u32_vec(item, "scratch_buffer_ids", step.scratch_buffer_ids) ||
        !read_u32_vec(item, "dependencies", step.dependencies)) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt scheduled step lists",
                  std::string(file));
    }
    sched.steps.push_back(std::move(step));
  }
  return sched;
}

JsonValue serialize_estimate(const MemoryEstimate& e) {
  return JsonValue::make_object({
      {"source_weight_bytes", JsonValue::make_unsigned(e.source_weight_bytes)},
      {"derived_weight_bytes",
       JsonValue::make_unsigned(e.derived_weight_bytes)},
      {"state_bytes", JsonValue::make_unsigned(e.state_bytes)},
      {"scratch_bytes", JsonValue::make_unsigned(e.scratch_bytes)},
      {"cache_transfer_bytes",
       JsonValue::make_unsigned(e.cache_transfer_bytes)},
      {"ane_weight_bytes", JsonValue::make_unsigned(e.ane_weight_bytes)},
      {"ane_scratch_bytes", JsonValue::make_unsigned(e.ane_scratch_bytes)},
      {"host_overhead_bytes", JsonValue::make_unsigned(e.host_overhead_bytes)},
      {"preparation_peak_bytes",
       JsonValue::make_unsigned(e.preparation_peak_bytes)},
      {"metal_steady_bytes", JsonValue::make_unsigned(e.metal_steady_bytes)},
      {"metal_peak_bytes", JsonValue::make_unsigned(e.metal_peak_bytes)},
  });
}

Result<MemoryEstimate> parse_estimate(const JsonValue& obj,
                                      std::string_view file) {
  if (!obj.is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "estimate not object",
                std::string(file));
  }
  auto sw = req_u64(obj, "source_weight_bytes", file);
  auto dw = req_u64(obj, "derived_weight_bytes", file);
  auto st = req_u64(obj, "state_bytes", file);
  auto sc = req_u64(obj, "scratch_bytes", file);
  auto ct = req_u64(obj, "cache_transfer_bytes", file);
  auto aw = req_u64(obj, "ane_weight_bytes", file);
  auto as = req_u64(obj, "ane_scratch_bytes", file);
  auto ho = req_u64(obj, "host_overhead_bytes", file);
  auto pp = req_u64(obj, "preparation_peak_bytes", file);
  auto ms = req_u64(obj, "metal_steady_bytes", file);
  auto mp = req_u64(obj, "metal_peak_bytes", file);
  if (!sw || !dw || !st || !sc || !ct || !aw || !as || !ho || !pp || !ms ||
      !mp) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt MemoryEstimate",
                std::string(file));
  }
  return MemoryEstimate{
      .source_weight_bytes = *sw,
      .derived_weight_bytes = *dw,
      .state_bytes = *st,
      .scratch_bytes = *sc,
      .cache_transfer_bytes = *ct,
      .ane_weight_bytes = *aw,
      .ane_scratch_bytes = *as,
      .host_overhead_bytes = *ho,
      .preparation_peak_bytes = *pp,
      .metal_steady_bytes = *ms,
      .metal_peak_bytes = *mp,
  };
}

// --- Materialize missing transform weight assets ---------------------------

struct TransformMaterializationCounts {
  std::uint32_t executed = 0;
  std::uint32_t reused = 0;
};

Result<TransformMaterializationCounts> materialize_transform_assets(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const ExecutionImplementation& implementation, const ExecutionPlan& plan,
    const std::stop_token& stop) {
  TransformMaterializationCounts counts;
  if (plan.transform_assets().empty()) {
    return counts;
  }
  if (!model.artifact.tensors) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "model has no tensor set for transforms");
  }

  std::map<std::uint32_t, const TransformOutputSpec*> specs_by_id;
  for (const TransformOutputSpec& spec : plan.requirements().transforms) {
    specs_by_id[spec.id] = &spec;
  }

  std::optional<models::ArtifactHandle> lease;
  std::map<std::uint32_t, models::FileMapping> mappings;

  for (const TransformAssetBinding& binding : plan.transform_assets()) {
    if (stop.stop_requested()) {
      return fail(kStage, ErrorCode::kCancelled, "configuration was cancelled");
    }
    const std::filesystem::path weight_path =
        transform_weight_path(store, binding.derived_key);
    std::error_code ec;
    if (std::filesystem::is_regular_file(weight_path, ec) && !ec) {
      const auto existing_size = std::filesystem::file_size(weight_path, ec);
      if (!ec && existing_size == binding.output_bytes) {
        ++counts.reused;
        continue;
      }
    }

    const auto spec_it = specs_by_id.find(binding.transform_id);
    if (spec_it == specs_by_id.end()) {
      return fail(kStage, ErrorCode::kInconsistent,
                  "transform asset binding references unknown transform spec");
    }
    const TransformOutputSpec& spec = *spec_it->second;

    if (!lease.has_value()) {
      auto leased = store.open_artifact(model.artifact.manifest.id);
      if (!leased) {
        return std::unexpected(internal::restage(leased.error(), kStage));
      }
      lease.emplace(std::move(*leased));
    }

    std::vector<NamedInputView> input_views;
    input_views.reserve(spec.inputs.size());
    for (const TransformInput& in : spec.inputs) {
      auto loc = planning_internal::locate_tensor_slice(
          model,
          planning_internal::TensorSliceRef{.tensor = in.tensor,
                                            .byte_offset = in.byte_offset,
                                            .byte_length = in.byte_length},
          kStage);
      if (!loc) {
        return std::unexpected(loc.error());
      }
      auto map_it = mappings.find(loc->file_index);
      if (map_it == mappings.end()) {
        auto mapped = lease->map_file(loc->file_index);
        if (!mapped) {
          return std::unexpected(internal::restage(mapped.error(), kStage));
        }
        map_it = mappings.emplace(loc->file_index, std::move(*mapped)).first;
      }
      const std::span<const std::byte> file_bytes = map_it->second.bytes();
      if (!internal::range_within(loc->start, loc->length, file_bytes.size())) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "transform input lies outside artifact file");
      }
      input_views.push_back(NamedInputView{
          .name = in.name,
          .tensor = in.tensor,
          .bytes = file_bytes.subspan(loc->start, loc->length),
      });
    }

    std::vector<std::byte> output_bytes(spec.output_bytes);
    auto tx = implementation.transform(model, spec, input_views, output_bytes);
    if (!tx) {
      return std::unexpected(internal::restage(tx.error(), kStage));
    }
    if (stop.stop_requested()) {
      return fail(kStage, ErrorCode::kCancelled, "configuration was cancelled");
    }

    const std::filesystem::path asset_dir = weight_path.parent_path();
    std::filesystem::create_directories(asset_dir, ec);
    if (ec) {
      return fail(kStage, ErrorCode::kIo,
                  "could not create derived transform directory",
                  asset_dir.string());
    }
    auto tmp = internal::TempFile::create(asset_dir, "weight-", kStage);
    if (!tmp) {
      return std::unexpected(tmp.error());
    }
    if (auto wr = internal::write_all(tmp->fd(), output_bytes, kStage,
                                      tmp->path().string());
        !wr) {
      return std::unexpected(wr.error());
    }
    if (auto sy = internal::sync_file(tmp->fd(), kStage, tmp->path().string());
        !sy) {
      return std::unexpected(sy.error());
    }
    tmp->close();
    std::filesystem::rename(tmp->path(), weight_path, ec);
    if (ec) {
      return fail(kStage, ErrorCode::kIo,
                  "could not publish derived transform weight",
                  weight_path.string());
    }
    tmp->release();
    if (auto sd = internal::sync_directory(asset_dir, kStage); !sd) {
      return std::unexpected(sd.error());
    }
    ++counts.executed;
  }
  return counts;
}

bool program_asset_exists(const models::ModelStore& store,
                          std::string_view asset_key) {
  if (!internal::is_safe_relative_path(asset_key)) {
    return false;
  }
  std::error_code ec;
  const std::filesystem::path full =
      store.state()->derived / std::string(asset_key);
  return std::filesystem::exists(full, ec) && !ec;
}

struct AssetStatStamp {
  bool exists = false;
  std::uint64_t ino = 0;
  std::uint64_t size = 0;
  std::int64_t mtime_sec = 0;
  std::int64_t mtime_nsec = 0;
  bool operator==(const AssetStatStamp&) const noexcept = default;
};

AssetStatStamp stat_program_asset(const models::ModelStore& store,
                                  std::string_view asset_key) {
  AssetStatStamp stamp;
  if (!internal::is_safe_relative_path(asset_key)) {
    return stamp;
  }
  const std::filesystem::path full =
      store.state()->derived / std::string(asset_key);
  struct stat st{};
  if (::stat(full.c_str(), &st) != 0) {
    return stamp;
  }
  stamp.exists = true;
  stamp.ino = static_cast<std::uint64_t>(st.st_ino);
  stamp.size = static_cast<std::uint64_t>(st.st_size);
  stamp.mtime_sec = static_cast<std::int64_t>(st.st_mtimespec.tv_sec);
  stamp.mtime_nsec = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
  return stamp;
}

std::vector<ExecutionTarget> required_program_targets(
    const ExecutionPlan& plan) {
  // Projection, sampling, and decode always run on Metal, so Metal programs
  // are always required; ANE programs are additionally required whenever fresh
  // or resumed prefill targets ANE.
  std::vector<ExecutionTarget> targets{ExecutionTarget::kMetal};
  if (plan.prefill_preview().selected_fresh_target == ExecutionTarget::kAne ||
      plan.prefill_preview().selected_resumed_target == ExecutionTarget::kAne) {
    targets.push_back(ExecutionTarget::kAne);
  }
  return targets;
}

std::shared_ptr<const ExecutionImplementation> find_matching_implementation(
    const ExecutionRegistry& registry, const ExecutionPlan& plan,
    const DeviceCapabilities& device) {
  for (const auto& impl : registry.implementations()) {
    if (impl->id() == plan.implementation_id() &&
        impl->version() == plan.implementation_version() &&
        impl->backend_compatibility_key(device) ==
            plan.backend_compatibility_key()) {
      return impl;
    }
  }
  return nullptr;
}

bool plan_matches_device(const ExecutionPlan& plan,
                         const DeviceCapabilities& device) {
  return plan.device_registry_id() == device.registry_id &&
         plan.device_page_size() == device.page_size &&
         plan.device_max_buffer_length() == device.max_buffer_length &&
         plan.os_build() == device.os_build;
}

struct DependencyStatus {
  bool graph_ok = false;
  bool transforms_ok = false;
  bool programs_ok = false;
  std::string detail;
};

DependencyStatus verify_plan_dependencies(const models::ModelStore& store,
                                          const ExecutionPlan& plan) {
  DependencyStatus status;
  std::error_code ec;
  const std::filesystem::path gpath = graph_file_path(store, plan.graph_id());
  status.graph_ok = !plan.graph_id().empty() &&
                    std::filesystem::is_regular_file(gpath, ec) && !ec &&
                    std::filesystem::file_size(gpath, ec) > 0 && !ec;
  if (!status.graph_ok) {
    status.detail = "missing or empty persisted logical graph " +
                    std::string(plan.graph_id());
  }

  status.transforms_ok = true;
  for (const TransformAssetBinding& tx : plan.transform_assets()) {
    const std::filesystem::path wpath =
        transform_weight_path(store, tx.derived_key);
    if (!std::filesystem::is_regular_file(wpath, ec) || ec ||
        std::filesystem::file_size(wpath, ec) != tx.output_bytes || ec) {
      status.transforms_ok = false;
      if (status.detail.empty()) {
        status.detail =
            "missing or damaged derived transform asset " + tx.derived_key;
      }
      break;
    }
  }

  status.programs_ok = true;
  for (const std::string& prog : plan.program_assets()) {
    if (!program_asset_exists(store, prog)) {
      status.programs_ok = false;
      if (status.detail.empty()) {
        status.detail = "missing derived program asset " + prog;
      }
      break;
    }
  }
  return status;
}

std::optional<ExecutionPlan> try_load_active_plan_readonly(
    const models::ModelStore& store, const models::ArtifactId& artifact_id,
    const models::ModelSelection& selection) {
  const std::filesystem::path ptr_path =
      config_pointer_path(store, artifact_id, selection);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(ptr_path, ec) || ec) {
    return std::nullopt;
  }
  auto ptr_text = internal::read_file(ptr_path, kMaxSmallJsonBytes, kStage);
  if (!ptr_text) {
    return std::nullopt;
  }
  auto ptr = parse_config_pointer(*ptr_text, ptr_path.string());
  if (!ptr) {
    return std::nullopt;
  }
  const std::filesystem::path ppath = plan_file_path(store, ptr->plan_id);
  auto plan_text = internal::read_file(ppath, kMaxPlanJsonBytes, kStage);
  if (!plan_text) {
    return std::nullopt;
  }
  auto plan = planning_internal::parse_execution_plan(*plan_text);
  if (!plan) {
    return std::nullopt;
  }
  return planning_internal::ExecutionPlanAccess::with_policy(
      *plan, ptr->ane_prefill_policy);
}

}  // namespace

namespace planning_internal {

std::string serialize_execution_plan(const ExecutionPlan& plan) {
  const ExecutionPlan::Data& d = ExecutionPlanAccess::data(plan);
  std::vector<JsonValue> extra_components;
  extra_components.reserve(d.selection.extra_components.size());
  for (const models::ComponentKind comp : d.selection.extra_components) {
    extra_components.push_back(
        JsonValue::make_unsigned(static_cast<std::uint64_t>(comp)));
  }

  std::vector<JsonValue> tx_assets;
  tx_assets.reserve(d.transform_assets.size());
  for (const TransformAssetBinding& tx : d.transform_assets) {
    tx_assets.push_back(JsonValue::make_object({
        {"transform_id", JsonValue::make_unsigned(tx.transform_id)},
        {"derived_key", JsonValue::make_string(tx.derived_key)},
        {"output_bytes", JsonValue::make_unsigned(tx.output_bytes)},
        {"alignment", JsonValue::make_unsigned(tx.alignment)},
        {"output_encoding", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                                tx.output_encoding))},
        {"metal_resident", JsonValue::make_bool(tx.metal_resident)},
    }));
  }

  std::vector<JsonValue> prog_assets;
  prog_assets.reserve(d.program_assets.size());
  for (const std::string& p : d.program_assets) {
    prog_assets.push_back(JsonValue::make_string(p));
  }

  std::vector<JsonValue::Member> m = {
      {"format_version", JsonValue::make_unsigned(d.format_version)},
      {"plan_id", JsonValue::make_string(d.plan_id)},
      {"graph_id", JsonValue::make_string(d.graph_id)},
      {"artifact_id", JsonValue::make_string(d.artifact_id.hex)},
      {"entry_point", JsonValue::make_unsigned(
                          static_cast<std::uint64_t>(d.selection.entry_point))},
      {"extra_components", JsonValue::make_array(std::move(extra_components))},
      {"implementation_id", JsonValue::make_string(d.implementation_id)},
      {"implementation_version",
       JsonValue::make_unsigned(d.implementation_version)},
      {"backend_compatibility_key",
       JsonValue::make_string(d.backend_compatibility_key)},
      {"device_registry_id", JsonValue::make_unsigned(d.device_registry_id)},
      {"device_page_size", JsonValue::make_unsigned(d.device_page_size)},
      {"device_max_buffer_length",
       JsonValue::make_unsigned(d.device_max_buffer_length)},
      {"os_build", JsonValue::make_string(d.os_build)},
      {"diagnostic_mode", JsonValue::make_bool(d.diagnostic_mode)},
      {"effective_max_sequences",
       JsonValue::make_unsigned(d.effective_max_sequences)},
      {"settings", serialize_settings(d.settings)},
      {"prefill_preview", serialize_preview(d.prefill_preview)},
      {"mapped_source_weights",
       serialize_mapped_weights(d.mapped_source_weights)},
      {"transform_assets", JsonValue::make_array(std::move(tx_assets))},
      {"program_assets", JsonValue::make_array(std::move(prog_assets))},
      {"requirements", serialize_requirements(d.requirements)},
      {"state_owner_ranges",
       serialize_state_owner_ranges(d.state_owner_ranges)},
      {"cache_geometry", serialize_cache_geometry(d.cache_geometry)},
      {"retained_logits_pool",
       serialize_retained_logits_pool(d.retained_logits_pool)},
      {"prepared_state_layout",
       serialize_prepared_state_layout(d.state_layout)},
      {"prefill_schedule", serialize_phase_schedule(*d.prefill_schedule)},
      {"resumed_prefill_same_as_fresh",
       JsonValue::make_bool(d.resumed_prefill_schedule == d.prefill_schedule)},
      {"decode_schedule", serialize_phase_schedule(*d.decode_schedule)},
      {"scratch_layout", serialize_scratch_layout(d.scratch_layout)},
      {"decode_lookahead",
       JsonValue::make_object({
           {"enabled", JsonValue::make_bool(d.decode_lookahead.enabled)},
           {"max_lead_steps",
            JsonValue::make_unsigned(d.decode_lookahead.max_lead_steps)},
           {"selected_id_slots",
            JsonValue::make_unsigned(d.decode_lookahead.selected_id_slots)},
           {"page_table_views_per_sequence",
            JsonValue::make_unsigned(
                d.decode_lookahead.page_table_views_per_sequence)},
       })},
      {"estimate", serialize_estimate(d.estimate)},
  };
  if (d.resumed_prefill_schedule != d.prefill_schedule &&
      d.resumed_prefill_schedule != nullptr) {
    m.emplace_back("resumed_prefill_schedule",
                   serialize_phase_schedule(*d.resumed_prefill_schedule));
  }
  if (d.fallback_prefill_schedule == nullptr) {
    m.emplace_back("fallback_prefill_source", JsonValue::make_string("none"));
  } else if (d.fallback_prefill_schedule == d.prefill_schedule) {
    m.emplace_back("fallback_prefill_source", JsonValue::make_string("fresh"));
  } else if (d.fallback_prefill_schedule == d.resumed_prefill_schedule) {
    m.emplace_back("fallback_prefill_source",
                   JsonValue::make_string("resumed"));
  } else {
    m.emplace_back("fallback_prefill_source", JsonValue::make_string("inline"));
    m.emplace_back("fallback_prefill_schedule",
                   serialize_phase_schedule(*d.fallback_prefill_schedule));
  }
  if (d.ane_capability.has_value()) {
    m.emplace_back("ane_capability",
                   serialize_ane_capability(*d.ane_capability));
  }
  if (d.tokenizer_resources.has_value()) {
    const auto& tr = *d.tokenizer_resources;
    m.emplace_back("tokenizer_resources",
                   JsonValue::make_object({
                       {"resident_mapped_bytes",
                        JsonValue::make_unsigned(tr.resident_mapped_bytes)},
                       {"runtime_binding_bytes",
                        JsonValue::make_unsigned(tr.runtime_binding_bytes)},
                       {"scratch_bytes_per_encode",
                        JsonValue::make_unsigned(tr.scratch_bytes_per_encode)},
                       {"decoder_bytes_per_stream",
                        JsonValue::make_unsigned(tr.decoder_bytes_per_stream)},
                   }));
  }
  m.emplace_back(
      "host_storage_spec_meta",
      JsonValue::make_object({
          {"max_state_owners",
           JsonValue::make_unsigned(d.host_storage_spec.max_state_owners)},
          {"max_checkpoints_per_owner",
           JsonValue::make_unsigned(
               d.host_storage_spec.max_checkpoints_per_owner)},
          {"max_stop_tokens",
           JsonValue::make_unsigned(d.host_storage_spec.max_stop_tokens)},
          {"max_in_flight_submissions",
           JsonValue::make_unsigned(
               d.host_storage_spec.max_in_flight_submissions)},
          {"max_scratch_placements",
           JsonValue::make_unsigned(
               d.host_storage_spec.max_scratch_placements)},
          {"kv_block_tokens",
           JsonValue::make_unsigned(d.host_storage_spec.kv_block_tokens)},
          {"max_retained_logits_slots",
           JsonValue::make_unsigned(
               d.host_storage_spec.max_retained_logits_slots)},
          {"physical_group_count",
           JsonValue::make_unsigned(d.host_storage_spec.physical_group_count)},
          {"max_gpu_checkpoint_slots",
           JsonValue::make_unsigned(
               d.host_storage_spec.max_gpu_checkpoint_slots)},
      }));
  return internal::write_json(JsonValue::make_object(std::move(m)));
}

Result<ExecutionPlan> parse_execution_plan(std::string_view text) {
  constexpr std::string_view kFile = "plan.json";
  auto parsed = internal::parse_json(
      text, JsonLimits{.max_bytes = kMaxPlanJsonBytes}, kStage, kFile);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (!parsed->is_object()) {
    return fail(kStage, ErrorCode::kMalformed, "plan is not a JSON object",
                std::string(kFile));
  }
  auto ver = req_u64(*parsed, "format_version", kFile);
  if (!ver) {
    return std::unexpected(ver.error());
  }
  if (*ver != kPlanFormatVersion) {
    return fail(kStage, ErrorCode::kInconsistent,
                "unsupported execution plan format version",
                std::string(kFile));
  }
  auto plan_id = req_str(*parsed, "plan_id", kFile);
  auto graph_id = req_str(*parsed, "graph_id", kFile);
  auto art_id = req_str(*parsed, "artifact_id", kFile);
  auto ep = req_u64(*parsed, "entry_point", kFile);
  auto impl_id = req_str(*parsed, "implementation_id", kFile);
  auto impl_ver = req_u64(*parsed, "implementation_version", kFile);
  auto bck = req_str(*parsed, "backend_compatibility_key", kFile);
  auto dev_id = req_u64(*parsed, "device_registry_id", kFile);
  auto dev_pg = req_u64(*parsed, "device_page_size", kFile);
  auto dev_mb = req_u64(*parsed, "device_max_buffer_length", kFile);
  auto os_b = req_str(*parsed, "os_build", kFile);
  auto diag = req_bool(*parsed, "diagnostic_mode", kFile);
  auto max_seq = req_u64(*parsed, "effective_max_sequences", kFile);
  if (!plan_id || !graph_id || !art_id || !ep || !impl_id || !impl_ver ||
      !bck || !dev_id || !dev_pg || !dev_mb || !os_b || !diag || !max_seq) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt ExecutionPlan header",
                std::string(kFile));
  }

  ExecutionPlan::Data plan;
  plan.format_version = static_cast<std::uint32_t>(*ver);
  plan.plan_id = std::move(*plan_id);
  plan.graph_id = std::move(*graph_id);
  plan.artifact_id.hex = std::move(*art_id);
  plan.selection.entry_point = static_cast<models::EntryPoint>(*ep);
  plan.implementation_id = std::move(*impl_id);
  plan.implementation_version = static_cast<std::uint32_t>(*impl_ver);
  plan.backend_compatibility_key = std::move(*bck);
  plan.device_registry_id = *dev_id;
  plan.device_page_size = *dev_pg;
  plan.device_max_buffer_length = *dev_mb;
  plan.os_build = std::move(*os_b);
  plan.diagnostic_mode = *diag;
  plan.effective_max_sequences = static_cast<std::uint32_t>(*max_seq);

  if (const JsonValue* extras = parsed->find("extra_components");
      extras && extras->is_array()) {
    for (const JsonValue& item : extras->items) {
      auto v = item.as_uint64();
      if (!v) {
        return fail(kStage, ErrorCode::kMalformed, "corrupt extra_components",
                    std::string(kFile));
      }
      plan.selection.extra_components.push_back(
          static_cast<models::ComponentKind>(*v));
    }
  }

  const JsonValue* s_val = parsed->find("settings");
  const JsonValue* pv_val = parsed->find("prefill_preview");
  const JsonValue* mw_val = parsed->find("mapped_source_weights");
  const JsonValue* rq_val = parsed->find("requirements");
  const JsonValue* sr_val = parsed->find("state_owner_ranges");
  const JsonValue* cg_val = parsed->find("cache_geometry");
  const JsonValue* rlp_val = parsed->find("retained_logits_pool");
  const JsonValue* psl_val = parsed->find("prepared_state_layout");
  const JsonValue* ps_val = parsed->find("prefill_schedule");
  const JsonValue* ds_val = parsed->find("decode_schedule");
  const JsonValue* sl_val = parsed->find("scratch_layout");
  const JsonValue* dla_val = parsed->find("decode_lookahead");
  const JsonValue* es_val = parsed->find("estimate");
  const JsonValue* tx_arr = parsed->find("transform_assets");
  const JsonValue* pr_arr = parsed->find("program_assets");
  if (!s_val || !pv_val || !mw_val || !rq_val || !sr_val || !cg_val ||
      !rlp_val || !psl_val || !ps_val || !ds_val || !sl_val || !dla_val ||
      !dla_val->is_object() || !es_val || !tx_arr || !tx_arr->is_array() ||
      !pr_arr || !pr_arr->is_array()) {
    return fail(kStage, ErrorCode::kMalformed, "ExecutionPlan missing sections",
                std::string(kFile));
  }
  auto dla_en = req_bool(*dla_val, "enabled", kFile);
  auto dla_lead = req_u64(*dla_val, "max_lead_steps", kFile);
  auto dla_ids = req_u64(*dla_val, "selected_id_slots", kFile);
  auto dla_views = req_u64(*dla_val, "page_table_views_per_sequence", kFile);
  if (!dla_en || !dla_lead || !dla_ids || !dla_views || *dla_views == 0U) {
    return fail(kStage, ErrorCode::kMalformed,
                "corrupt decode_lookahead section", std::string(kFile));
  }

  auto settings = parse_settings(*s_val, kFile);
  auto preview = parse_preview(*pv_val, kFile);
  auto mapped = parse_mapped_weights(*mw_val, kFile);
  auto req = parse_requirements(*rq_val, kFile);
  auto state_ranges = parse_state_owner_ranges(*sr_val, kFile);
  auto cache_geom = parse_cache_geometry(*cg_val, kFile);
  auto logits_pool = parse_retained_logits_pool(*rlp_val, kFile);
  auto state_layout = parse_prepared_state_layout(*psl_val, kFile);
  auto prefill_sched = parse_phase_schedule(*ps_val, kFile);
  auto resumed_same = req_bool(*parsed, "resumed_prefill_same_as_fresh", kFile);
  auto fallback_src = req_str(*parsed, "fallback_prefill_source", kFile);
  auto decode_sched = parse_phase_schedule(*ds_val, kFile);
  auto scratch = parse_scratch_layout(*sl_val, kFile);
  auto est = parse_estimate(*es_val, kFile);
  if (!settings || !preview || !mapped || !req || !state_ranges ||
      !cache_geom || !logits_pool || !state_layout || !prefill_sched ||
      !resumed_same || !fallback_src || !decode_sched || !scratch || !est) {
    return fail(kStage, ErrorCode::kMalformed, "corrupt ExecutionPlan section",
                std::string(kFile));
  }
  plan.settings = *settings;
  plan.requested_ane_prefill_policy = settings->ane_prefill;
  plan.prefill_preview = std::move(*preview);
  plan.mapped_source_weights = std::move(*mapped);
  plan.requirements = std::move(*req);
  plan.state_owner_ranges = std::move(*state_ranges);
  plan.cache_geometry = std::move(*cache_geom);
  plan.retained_logits_pool = *logits_pool;
  plan.state_layout = std::move(*state_layout);
  plan.prefill_schedule =
      std::make_shared<const PhaseSchedule>(std::move(*prefill_sched));
  if (*resumed_same) {
    plan.resumed_prefill_schedule = plan.prefill_schedule;
  } else {
    const JsonValue* rps_val = parsed->find("resumed_prefill_schedule");
    if (rps_val == nullptr) {
      return fail(kStage, ErrorCode::kMalformed,
                  "missing resumed_prefill_schedule", std::string(kFile));
    }
    auto resumed_sched = parse_phase_schedule(*rps_val, kFile);
    if (!resumed_sched) {
      return std::unexpected(resumed_sched.error());
    }
    plan.resumed_prefill_schedule =
        std::make_shared<const PhaseSchedule>(std::move(*resumed_sched));
  }
  if (*fallback_src == "fresh") {
    plan.fallback_prefill_schedule = plan.prefill_schedule;
  } else if (*fallback_src == "resumed") {
    plan.fallback_prefill_schedule = plan.resumed_prefill_schedule;
  } else if (*fallback_src == "inline") {
    const JsonValue* fbs_val = parsed->find("fallback_prefill_schedule");
    if (fbs_val == nullptr) {
      return fail(kStage, ErrorCode::kMalformed,
                  "missing fallback_prefill_schedule", std::string(kFile));
    }
    auto fb_sched = parse_phase_schedule(*fbs_val, kFile);
    if (!fb_sched) {
      return std::unexpected(fb_sched.error());
    }
    plan.fallback_prefill_schedule =
        std::make_shared<const PhaseSchedule>(std::move(*fb_sched));
  } else if (*fallback_src != "none") {
    return fail(kStage, ErrorCode::kMalformed,
                "unknown fallback_prefill_source", std::string(kFile));
  }
  plan.decode_schedule =
      std::make_shared<const PhaseSchedule>(std::move(*decode_sched));
  plan.scratch_layout = std::move(*scratch);
  plan.decode_lookahead = DecodeLookaheadPlan{
      .enabled = *dla_en,
      .max_lead_steps = static_cast<std::uint32_t>(*dla_lead),
      .selected_id_slots = static_cast<std::uint32_t>(*dla_ids),
      .page_table_views_per_sequence = static_cast<std::uint32_t>(*dla_views),
  };
  plan.estimate = *est;

  if (const JsonValue* ac = parsed->find("ane_capability"); ac != nullptr) {
    auto cap = parse_ane_capability(*ac, kFile);
    if (!cap) {
      return std::unexpected(cap.error());
    }
    plan.ane_capability = std::move(*cap);
  }

  if (const JsonValue* tr_val = parsed->find("tokenizer_resources");
      tr_val != nullptr && tr_val->is_object()) {
    auto rm = req_u64(*tr_val, "resident_mapped_bytes", kFile);
    auto rb = req_u64(*tr_val, "runtime_binding_bytes", kFile);
    auto spe = req_u64(*tr_val, "scratch_bytes_per_encode", kFile);
    auto dps = req_u64(*tr_val, "decoder_bytes_per_stream", kFile);
    if (!rm || !rb || !spe || !dps) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt tokenizer_resources",
                  std::string(kFile));
    }
    plan.tokenizer_resources = tokenizer::TokenizerResourceRequirements{
        .resident_mapped_bytes = *rm,
        .runtime_binding_bytes = *rb,
        .scratch_bytes_per_encode = *spe,
        .decoder_bytes_per_stream = *dps,
    };
  }

  for (const JsonValue& item : tx_arr->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt transform_asset",
                  std::string(kFile));
    }
    auto tid = req_u64(item, "transform_id", kFile);
    auto dk = req_str(item, "derived_key", kFile);
    auto ob = req_u64(item, "output_bytes", kFile);
    auto al = req_u64(item, "alignment", kFile);
    auto oe = req_u64(item, "output_encoding", kFile);
    auto mr = req_bool(item, "metal_resident", kFile);
    if (!tid || !dk || !ob || !al || !oe || !mr) {
      return fail(kStage, ErrorCode::kMalformed,
                  "corrupt transform_asset field", std::string(kFile));
    }
    plan.transform_assets.push_back(TransformAssetBinding{
        .transform_id = static_cast<std::uint32_t>(*tid),
        .derived_key = std::move(*dk),
        .output_bytes = *ob,
        .alignment = *al,
        .output_encoding = static_cast<Encoding>(*oe),
        .metal_resident = *mr,
    });
  }

  for (const JsonValue& item : pr_arr->items) {
    if (item.as_string() == nullptr) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt program_asset",
                  std::string(kFile));
    }
    plan.program_assets.push_back(*item.as_string());
  }

  // Re-derive canonical Round 1 host & session specs/requirements from the
  // persisted settings, tokenizer resources, and state owner metadata.
  std::size_t state_owners = 0;
  std::size_t max_ckpts = 8;
  std::size_t max_stop_toks = plan.settings.max_stop_tokens;
  std::optional<std::uint32_t> max_sub_slots;
  std::optional<std::size_t> max_scratch_slots;
  std::optional<std::uint32_t> saved_kv_block_tokens;
  std::optional<std::size_t> saved_retained_logits_slots;
  std::optional<std::uint32_t> saved_physical_group_count;
  std::optional<std::uint32_t> saved_gpu_ckpt_slots;
  if (const JsonValue* hsm = parsed->find("host_storage_spec_meta");
      hsm != nullptr && hsm->is_object()) {
    if (auto so = req_u64(*hsm, "max_state_owners", kFile)) {
      state_owners = static_cast<std::size_t>(*so);
    }
    if (auto ck = req_u64(*hsm, "max_checkpoints_per_owner", kFile)) {
      max_ckpts = static_cast<std::size_t>(*ck);
    }
    if (auto st = req_u64(*hsm, "max_stop_tokens", kFile)) {
      max_stop_toks = static_cast<std::size_t>(*st);
    }
    if (auto ms = req_u64(*hsm, "max_in_flight_submissions", kFile)) {
      max_sub_slots = static_cast<std::uint32_t>(*ms);
    }
    if (auto mp = req_u64(*hsm, "max_scratch_placements", kFile)) {
      max_scratch_slots = static_cast<std::size_t>(*mp);
    }
    if (auto kb = req_u64(*hsm, "kv_block_tokens", kFile)) {
      saved_kv_block_tokens = static_cast<std::uint32_t>(*kb);
    }
    if (auto rl = req_u64(*hsm, "max_retained_logits_slots", kFile)) {
      saved_retained_logits_slots = static_cast<std::size_t>(*rl);
    }
    if (auto pgc = req_u64(*hsm, "physical_group_count", kFile)) {
      saved_physical_group_count = static_cast<std::uint32_t>(*pgc);
    }
    if (auto gcs = req_u64(*hsm, "max_gpu_checkpoint_slots", kFile)) {
      saved_gpu_ckpt_slots = static_cast<std::uint32_t>(*gcs);
    }
  }
  models::ResolvedModel stub_model;
  stub_model.state.resize(state_owners);
  plan.host_storage_spec = derive_host_storage_spec(
      stub_model, plan.settings, plan.effective_max_sequences,
      plan.tokenizer_resources);
  plan.host_storage_spec.max_checkpoints_per_owner = max_ckpts;
  plan.host_storage_spec.max_stop_tokens = max_stop_toks;
  if (max_sub_slots.has_value()) {
    plan.host_storage_spec.max_in_flight_submissions = *max_sub_slots;
  }
  if (saved_physical_group_count.has_value()) {
    plan.host_storage_spec.physical_group_count = *saved_physical_group_count;
  }
  if (saved_gpu_ckpt_slots.has_value()) {
    plan.host_storage_spec.max_gpu_checkpoint_slots = *saved_gpu_ckpt_slots;
  }
  if (max_scratch_slots.has_value()) {
    plan.host_storage_spec.max_scratch_placements = *max_scratch_slots;
  }
  if (saved_kv_block_tokens.has_value() && *saved_kv_block_tokens > 0) {
    plan.host_storage_spec.kv_block_tokens = *saved_kv_block_tokens;
  }
  if (saved_retained_logits_slots.has_value()) {
    plan.host_storage_spec.max_retained_logits_slots =
        *saved_retained_logits_slots;
  }
  plan.host_storage_requirements =
      inference::compute_host_storage_requirements(plan.host_storage_spec);
  plan.session_storage_spec =
      derive_session_storage_spec(plan.settings, plan.host_storage_spec);
  plan.session_storage_requirements =
      inference::compute_session_storage_requirements(
          plan.session_storage_spec);
  return ExecutionPlanAccess::make(std::move(plan));
}

}  // namespace planning_internal

Result<void> record_installation_profile(const models::ModelStore& store,
                                         const InstallationProfile& profile) {
  const std::filesystem::path path = profile_path(store);
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    return fail(kStage, ErrorCode::kIo, "could not create derived directory",
                path.parent_path().string());
  }
  return internal::write_file_atomic(path, serialize_profile(profile), kStage);
}

Result<std::optional<InstallationProfile>> load_installation_profile(
    const models::ModelStore& store) {
  const std::filesystem::path path = profile_path(store);
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return std::optional<InstallationProfile>{};
  }
  auto text = internal::read_file(path, kMaxSmallJsonBytes, kStage);
  if (!text) {
    return std::unexpected(text.error());
  }
  auto parsed = parse_profile(*text, path.string());
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  return std::optional<InstallationProfile>(std::move(*parsed));
}

Result<ConfigurationReadiness> inspect_configuration_readiness(
    const models::ModelStore& store, const models::ArtifactId& artifact_id,
    const models::ModelSelection& selection, const DeviceCapabilities& device,
    const ExecutionRegistry* registry) {
  const std::filesystem::path ptr_path =
      config_pointer_path(store, artifact_id, selection);
  std::error_code ec;
  if (!std::filesystem::exists(ptr_path, ec)) {
    ConfigurationReadiness r;
    r.status = ConfigurationReadiness::Status::kMissing;
    r.detail = "no active execution configuration has been published";
    return r;
  }
  auto ptr_text = internal::read_file(ptr_path, kMaxSmallJsonBytes, kStage);
  if (!ptr_text) {
    ConfigurationReadiness r;
    r.status = ConfigurationReadiness::Status::kIncompatible;
    r.detail = std::string(ptr_text.error().detail.view());
    return r;
  }
  auto ptr = parse_config_pointer(*ptr_text, ptr_path.string());
  if (!ptr) {
    ConfigurationReadiness r;
    r.status = ConfigurationReadiness::Status::kIncompatible;
    r.detail = std::string(ptr.error().detail.view());
    return r;
  }

  ConfigurationReadiness readiness;
  readiness.plan_id = ptr->plan_id;
  readiness.implementation_id = ptr->implementation_id;
  readiness.ane_prefill_policy = ptr->ane_prefill_policy;
  readiness.recommended_fresh_target = ptr->recommended_fresh_target;
  readiness.selected_fresh_target = ptr->selected_fresh_target;
  readiness.selected_resumed_target = ptr->selected_resumed_target;

  const std::filesystem::path ppath = plan_file_path(store, ptr->plan_id);
  if (!std::filesystem::is_regular_file(ppath, ec) || ec) {
    readiness.status = ConfigurationReadiness::Status::kIncompatible;
    readiness.detail = "referenced execution plan file is missing";
    return readiness;
  }
  auto plan_text = internal::read_file(ppath, kMaxPlanJsonBytes, kStage);
  if (!plan_text) {
    readiness.status = ConfigurationReadiness::Status::kIncompatible;
    readiness.detail = std::string(plan_text.error().detail.view());
    return readiness;
  }
  auto plan = planning_internal::parse_execution_plan(*plan_text);
  if (!plan) {
    readiness.status = ConfigurationReadiness::Status::kIncompatible;
    readiness.detail = std::string(plan.error().detail.view());
    return readiness;
  }
  if (!(plan->artifact_id() == artifact_id) ||
      !(plan->selection() == selection)) {
    readiness.status = ConfigurationReadiness::Status::kIncompatible;
    readiness.detail = "persisted execution plan identity does not match model";
    return readiness;
  }
  if (!plan_matches_device(*plan, device)) {
    readiness.status = ConfigurationReadiness::Status::kIncompatible;
    readiness.detail =
        "persisted execution plan does not match the installed device or OS "
        "build";
    return readiness;
  }
  if (registry != nullptr) {
    if (registry->implementations().empty()) {
      readiness.status = ConfigurationReadiness::Status::kIncomplete;
      readiness.detail = "no execution implementation is registered";
      return readiness;
    }
    if (!find_matching_implementation(*registry, *plan, device)) {
      readiness.status = ConfigurationReadiness::Status::kIncompatible;
      readiness.detail =
          "installed execution registry does not match persisted backend";
      return readiness;
    }
  }
  const DependencyStatus deps = verify_plan_dependencies(store, *plan);
  if (!deps.graph_ok || !deps.transforms_ok || !deps.programs_ok) {
    readiness.status = ConfigurationReadiness::Status::kIncompatible;
    readiness.detail = deps.detail;
    return readiness;
  }
  readiness.status = ConfigurationReadiness::Status::kReady;
  readiness.detail = "configured and ready for live admission";
  return readiness;
}

Result<PrefillPlacementPreview> preview_configuration(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const DeviceCapabilities& device, const ExecutionRegistry& registry,
    const WorkloadSettings& settings,
    std::optional<tokenizer::TokenizerResourceRequirements>
        tokenizer_resources) {
  auto graph = compile_logical_graph(model);
  if (!graph) {
    return std::unexpected(graph.error());
  }
  const std::optional<ExecutionPlan> active = try_load_active_plan_readonly(
      store, model.artifact.manifest.id, model.selection);
  const planning_internal::CompiledCandidatePlan candidate =
      planning_internal::compile_candidate_plan(
          model, device, registry, settings, tokenizer_resources, *graph,
          active ? &*active : nullptr);
  if (candidate.preview.has_value()) {
    return *candidate.preview;
  }
  if (!candidate.reasons.empty()) {
    return fail(kStage, candidate.reasons[0].code,
                candidate.reasons[0].message);
  }
  return fail(kStage, ErrorCode::kIncompleteAssessment,
              "could not preview configuration");
}

Result<ConfigurationOutcome> configure_model(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const DeviceCapabilities& device, const ExecutionRegistry& registry,
    const WorkloadSettings& settings, const std::stop_token& stop,
    std::optional<tokenizer::TokenizerResourceRequirements>
        tokenizer_resources) {
  if (stop.stop_requested()) {
    return fail(kStage, ErrorCode::kCancelled, "configuration was cancelled");
  }

  // Record installation profile (idempotent atomic write).
  if (auto prof = record_installation_profile(
          store, InstallationProfile{.device = device, .abi_version = 1});
      !prof) {
    return std::unexpected(prof.error());
  }

  // Acquire per-(artifact, selection) writer lock so concurrent reconfigures
  // serialize without corrupting the active pointer.
  const std::filesystem::path lock_dir =
      store.state()->derived.parent_path() / "staging" / "locks";
  std::error_code ec;
  std::filesystem::create_directories(lock_dir, ec);
  if (ec) {
    return fail(kStage, ErrorCode::kIo, "could not create config lock dir",
                lock_dir.string());
  }
  const std::filesystem::path lock_path =
      lock_dir /
      ("config-" + model.artifact.manifest.id.hex + "-" +
       planning_internal::selection_storage_key(model.selection) + ".lock");
  auto writer_lock = internal::FileLock::acquire(
      lock_path, internal::FileLock::Mode::kExclusive, kStage,
      std::chrono::milliseconds(10), stop);
  if (!writer_lock) {
    return std::unexpected(writer_lock.error());
  }

  // 1. Reuse or compile immutable logical graph (disk-first index lookup).
  bool reused_graph = false;
  auto graph = load_or_compile_logical_graph(store, model, &reused_graph);
  if (!graph) {
    return std::unexpected(graph.error());
  }

  const std::optional<ExecutionPlan> active = try_load_active_plan_readonly(
      store, model.artifact.manifest.id, model.selection);

  // 2. Build candidate ExecutionPlan (validates policy, layouts, schedules,
  // costs).
  planning_internal::CompiledCandidatePlan candidate =
      planning_internal::compile_candidate_plan(
          model, device, registry, settings, tokenizer_resources, *graph,
          active ? &*active : nullptr);

  if (candidate.outcome ==
      planning_internal::CompiledCandidatePlan::Outcome::kIncomplete) {
    const std::string detail =
        candidate.reasons.empty()
            ? "no runnable execution implementation is registered"
            : candidate.reasons[0].message;
    ConfigurationOutcome out;
    out.readiness.status = ConfigurationReadiness::Status::kIncomplete;
    out.readiness.ane_prefill_policy = settings.ane_prefill;
    out.readiness.detail = detail;
    out.preview = candidate.preview;
    out.reused_graph = reused_graph;
    return out;
  }

  if (candidate.outcome !=
          planning_internal::CompiledCandidatePlan::Outcome::kValid ||
      !candidate.plan.has_value() || candidate.implementation == nullptr) {
    const ErrorCode code = candidate.reasons.empty()
                               ? ErrorCode::kInvalidArgument
                               : candidate.reasons[0].code;
    const std::string detail = candidate.reasons.empty()
                                   ? "model configuration rejected"
                                   : candidate.reasons[0].message;
    return fail(kStage, code, detail);
  }

  ExecutionPlan plan = *candidate.plan;
  const std::filesystem::path ppath = plan_file_path(store, plan.plan_id());

  ConfigurationOutcome outcome;
  outcome.reused_graph = reused_graph;
  outcome.preview = plan.prefill_preview();

  // Check if this exact immutable plan is already published and healthy.
  bool exact_plan_healthy = false;
  if (std::filesystem::is_regular_file(ppath, ec) && !ec) {
    if (auto existing_text =
            internal::read_file(ppath, kMaxPlanJsonBytes, kStage);
        existing_text) {
      if (auto existing_plan =
              planning_internal::parse_execution_plan(*existing_text);
          existing_plan && existing_plan->plan_id() == plan.plan_id()) {
        const DependencyStatus deps =
            verify_plan_dependencies(store, *existing_plan);
        bool programs_compatible = deps.programs_ok;
        if (deps.graph_ok && deps.transforms_ok && programs_compatible) {
          const ShapeEnvelope existing_shape{
              .max_sequences = existing_plan->effective_max_sequences(),
              .max_batch_tokens = existing_plan->settings().max_batch_tokens,
              .max_context_tokens =
                  existing_plan->settings().max_context_tokens,
          };
          for (const ExecutionTarget target :
               required_program_targets(*existing_plan)) {
            auto ok = candidate.implementation->verify_program_assets(
                model, device, existing_shape, existing_plan->scratch_layout(),
                target, store.state()->derived,
                existing_plan->program_assets());
            if (!ok || !*ok) {
              programs_compatible = false;
              break;
            }
          }
        }
        if (deps.graph_ok && deps.transforms_ok && programs_compatible) {
          // Apply the caller's requested policy metadata (stored in the
          // active pointer) while reusing the identical immutable plan_id.
          plan = planning_internal::ExecutionPlanAccess::with_policy(
              *existing_plan, settings.ane_prefill);
          exact_plan_healthy = true;
          outcome.reused_plan = true;
          outcome.transforms_reused =
              static_cast<std::uint32_t>(plan.transform_assets().size());
          outcome.program_assets_reused =
              static_cast<std::uint32_t>(plan.program_assets().size());
        }
      }
    }
  }

  if (!exact_plan_healthy) {
    // 3. Run or reuse weight transforms before publishing the plan.
    auto tx = materialize_transform_assets(
        store, model, *candidate.implementation, plan, stop);
    if (!tx) {
      return std::unexpected(tx.error());
    }
    outcome.transforms_executed = tx->executed;
    outcome.transforms_reused = tx->reused;

    // 4. Prepare or reuse program assets for EVERY selected target (fresh and
    // resumed when distinct) before publishing the plan.
    if (stop.stop_requested()) {
      return fail(kStage, ErrorCode::kCancelled, "configuration was cancelled");
    }
    const ShapeEnvelope shape{
        .max_sequences = plan.effective_max_sequences(),
        .max_batch_tokens = plan.settings().max_batch_tokens,
        .max_context_tokens = plan.settings().max_context_tokens,
        .metal_scratch_budget_bytes = plan.scratch_layout().total_metal_bytes,
    };

    // Snapshot pre-call on-disk state of previously referenced program assets
    // so deleted or rebuilt assets are truthfully counted as prepared.
    std::map<std::string, AssetStatStamp> pre_existing_stamps;
    if (active.has_value()) {
      for (const std::string& prev_key : active->program_assets()) {
        pre_existing_stamps[prev_key] = stat_program_asset(store, prev_key);
      }
    }

    const std::vector<ExecutionTarget> targets = required_program_targets(plan);
    planning_internal::ProgramAssetsByTarget prog_by_target;
    for (const ExecutionTarget target : targets) {
      if (stop.stop_requested()) {
        return fail(kStage, ErrorCode::kCancelled,
                    "configuration was cancelled");
      }
      auto prog_keys = candidate.implementation->prepare_program_assets(
          model, device, shape, plan.scratch_layout(), target,
          store.state()->derived, stop);
      if (!prog_keys) {
        return std::unexpected(internal::restage(prog_keys.error(), kStage));
      }
      std::vector<std::string>& target_bucket =
          (target == ExecutionTarget::kAne) ? prog_by_target.ane_assets
                                            : prog_by_target.metal_assets;
      for (const std::string& key : *prog_keys) {
        if (!program_asset_exists(store, key)) {
          return fail(
              kStage, ErrorCode::kIntegrity,
              "prepared program asset does not exist under derived root", key);
        }
        if (std::find(target_bucket.begin(), target_bucket.end(), key) ==
            target_bucket.end()) {
          target_bucket.push_back(key);
        }
        if (std::find(prog_by_target.all_assets.begin(),
                      prog_by_target.all_assets.end(),
                      key) == prog_by_target.all_assets.end()) {
          prog_by_target.all_assets.push_back(key);
        }
      }
    }

    for (const std::string& key : prog_by_target.all_assets) {
      const auto it = pre_existing_stamps.find(key);
      const AssetStatStamp after = stat_program_asset(store, key);
      const bool genuinely_reused = it != pre_existing_stamps.end() &&
                                    it->second.exists && after.exists &&
                                    it->second == after;
      if (genuinely_reused) {
        ++outcome.program_assets_reused;
      } else {
        ++outcome.program_assets_prepared;
      }
    }
    plan = planning_internal::ExecutionPlanAccess::with_program_assets(
        plan, std::move(prog_by_target));

    if (stop.stop_requested()) {
      return fail(kStage, ErrorCode::kCancelled, "configuration was cancelled");
    }

    // 5. Publish immutable ExecutionPlan to derived/plans/<plan_id>/plan.json.
    std::filesystem::create_directories(ppath.parent_path(), ec);
    if (ec) {
      return fail(kStage, ErrorCode::kIo, "could not create plan directory",
                  ppath.parent_path().string());
    }
    if (auto wr = internal::write_file_atomic(
            ppath, planning_internal::serialize_execution_plan(plan), kStage);
        !wr) {
      return std::unexpected(wr.error());
    }
  }

  // 6. Atomically switch active config pointer ONLY after all referenced
  // assets and the immutable plan are published.
  const std::filesystem::path ptr_path =
      config_pointer_path(store, model.artifact.manifest.id, model.selection);
  std::filesystem::create_directories(ptr_path.parent_path(), ec);
  if (ec) {
    return fail(kStage, ErrorCode::kIo, "could not create config directory",
                ptr_path.parent_path().string());
  }
  if (auto sw = internal::write_file_atomic(
          ptr_path, serialize_config_pointer(plan), kStage);
      !sw) {
    return std::unexpected(sw.error());
  }

  outcome.readiness = ConfigurationReadiness{
      .status = ConfigurationReadiness::Status::kReady,
      .plan_id = std::string(plan.plan_id()),
      .implementation_id = std::string(plan.implementation_id()),
      .ane_prefill_policy = plan.requested_ane_prefill_policy(),
      .recommended_fresh_target =
          plan.prefill_preview().recommended_fresh_target,
      .selected_fresh_target = plan.prefill_preview().selected_fresh_target,
      .selected_resumed_target = plan.prefill_preview().selected_resumed_target,
      .detail = "configured and ready for live admission",
  };
  outcome.plan = std::move(plan);
  return outcome;
}

Result<ExecutionPlan> load_active_configuration(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const DeviceCapabilities& device, const ExecutionRegistry& registry,
    bool allow_local_rebuild, const std::stop_token& stop,
    std::optional<tokenizer::TokenizerResourceRequirements>
        tokenizer_resources) {
  if (registry.implementations().empty()) {
    return fail(kStage, ErrorCode::kIncompleteAssessment,
                "no execution implementation is registered; persisted "
                "configuration cannot be loaded without an installed backend");
  }

  const std::filesystem::path ptr_path =
      config_pointer_path(store, model.artifact.manifest.id, model.selection);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(ptr_path, ec) || ec) {
    return fail(kStage, ErrorCode::kNotFound,
                "no active execution configuration exists for this model");
  }
  auto ptr_text = internal::read_file(ptr_path, kMaxSmallJsonBytes, kStage);
  if (!ptr_text) {
    return std::unexpected(ptr_text.error());
  }
  auto ptr = parse_config_pointer(*ptr_text, ptr_path.string());
  if (!ptr) {
    return std::unexpected(ptr.error());
  }

  const std::filesystem::path ppath = plan_file_path(store, ptr->plan_id);
  auto plan_text = internal::read_file(ppath, kMaxPlanJsonBytes, kStage);
  if (!plan_text) {
    return std::unexpected(plan_text.error());
  }
  auto parsed_plan = planning_internal::parse_execution_plan(*plan_text);
  if (!parsed_plan) {
    return std::unexpected(parsed_plan.error());
  }
  ExecutionPlan plan = planning_internal::ExecutionPlanAccess::with_policy(
      *parsed_plan, ptr->ane_prefill_policy);

  if (!(plan.artifact_id() == model.artifact.manifest.id) ||
      !(plan.selection() == model.selection)) {
    return fail(kStage, ErrorCode::kInconsistent,
                "active execution plan does not match artifact or selection");
  }

  const auto matching_impl =
      find_matching_implementation(registry, plan, device);
  const bool backend_ok = matching_impl != nullptr;
  const bool device_ok = plan_matches_device(plan, device);
  const PreparedStateLayout expected_state_layout =
      compile_prepared_state_layout(model, plan.state_owner_ranges(),
                                    &plan.cache_geometry());
  const bool state_layout_ok = (plan.state_layout() == expected_state_layout);
  const bool plan_uses_ane =
      plan.prefill_preview().selected_fresh_target == ExecutionTarget::kAne ||
      plan.prefill_preview().selected_resumed_target == ExecutionTarget::kAne;
  auto transfer_feasible =
      planning_internal::validate_cache_transfer_feasibility(
          plan.cache_geometry(), plan.scratch_layout(), plan.settings(),
          plan.effective_max_sequences(),
          plan_uses_ane ? plan.ane_capability() : std::nullopt);
  const bool transfer_ok = transfer_feasible.has_value();
  DependencyStatus deps = verify_plan_dependencies(store, plan);
  if (!state_layout_ok && deps.detail.empty()) {
    deps.detail =
        "persisted prepared state layout is incompatible with current model";
  }
  if (!transfer_ok && deps.detail.empty()) {
    deps.detail = transfer_feasible.error().detail.str();
  }
  if (backend_ok && device_ok && deps.programs_ok) {
    const ShapeEnvelope shape{
        .max_sequences = plan.effective_max_sequences(),
        .max_batch_tokens = plan.settings().max_batch_tokens,
        .max_context_tokens = plan.settings().max_context_tokens,
        .metal_scratch_budget_bytes = plan.scratch_layout().total_metal_bytes,
    };
    for (const ExecutionTarget target : required_program_targets(plan)) {
      auto ok = matching_impl->verify_program_assets(
          model, device, shape, plan.scratch_layout(), target,
          store.state()->derived, plan.program_assets());
      if (!ok || !*ok) {
        deps.programs_ok = false;
        if (deps.detail.empty()) {
          deps.detail = ok ? "persisted program asset is incompatible with "
                             "current configuration or hardware"
                           : ok.error().detail.str();
        }
        break;
      }
    }
  }

  if (backend_ok && device_ok && state_layout_ok && transfer_ok &&
      deps.graph_ok && deps.transforms_ok && deps.programs_ok) {
    // Healthy matching load: zero graph compilation, zero model-wide rehash,
    // zero weight transforms, zero program rebuilds.
    return plan;
  }

  if (!allow_local_rebuild) {
    if (!backend_ok) {
      return fail(kStage, ErrorCode::kInconsistent,
                  "active execution plan requires backend '" +
                      std::string(plan.implementation_id()) + "' v" +
                      std::to_string(plan.implementation_version()) + " (" +
                      std::string(plan.backend_compatibility_key()) +
                      "), which is not registered");
    }
    if (!device_ok) {
      return fail(kStage, ErrorCode::kInconsistent,
                  "active execution plan is incompatible with current device "
                  "or OS build");
    }
    return fail(kStage, ErrorCode::kMalformed, deps.detail);
  }

  // Local refresh/rebuild before admission.
  if (!backend_ok || !device_ok) {
    auto rebuilt = configure_model(
        store, model, device, registry, plan.settings(), stop,
        tokenizer_resources.has_value() ? tokenizer_resources
                                        : plan.tokenizer_resources());
    if (!rebuilt) {
      return std::unexpected(rebuilt.error());
    }
    if (!rebuilt->plan.has_value()) {
      return fail(kStage, ErrorCode::kIncompleteAssessment,
                  rebuilt->readiness.detail);
    }
    return std::move(*rebuilt->plan);
  }

  if (!deps.graph_ok) {
    auto rebuilt_graph = load_or_compile_logical_graph(store, model);
    if (!rebuilt_graph) {
      return std::unexpected(rebuilt_graph.error());
    }
    if (rebuilt_graph->graph_id != plan.graph_id()) {
      return fail(kStage, ErrorCode::kInconsistent,
                  "rebuilt logical graph does not match persisted plan");
    }
  }

  if (!deps.transforms_ok) {
    if (auto tx = materialize_transform_assets(store, model, *matching_impl,
                                               plan, stop);
        !tx) {
      return std::unexpected(tx.error());
    }
  }

  if (!deps.programs_ok) {
    const ShapeEnvelope shape{
        .max_sequences = plan.effective_max_sequences(),
        .max_batch_tokens = plan.settings().max_batch_tokens,
        .max_context_tokens = plan.settings().max_context_tokens,
        .metal_scratch_budget_bytes = plan.scratch_layout().total_metal_bytes,
    };
    for (const ExecutionTarget target : required_program_targets(plan)) {
      auto rebuilt_progs = matching_impl->prepare_program_assets(
          model, device, shape, plan.scratch_layout(), target,
          store.state()->derived, stop);
      if (!rebuilt_progs) {
        return std::unexpected(
            internal::restage(rebuilt_progs.error(), kStage));
      }
    }
    for (const std::string& p : plan.program_assets()) {
      if (!program_asset_exists(store, p)) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "local rebuild failed to restore missing program asset", p);
      }
    }
    for (const ExecutionTarget target : required_program_targets(plan)) {
      auto ok = matching_impl->verify_program_assets(
          model, device, shape, plan.scratch_layout(), target,
          store.state()->derived, plan.program_assets());
      if (!ok || !*ok) {
        return fail(kStage, ErrorCode::kIntegrity,
                    "local rebuild produced an incompatible program asset");
      }
    }
  }

  return plan;
}

}  // namespace metallm::runtime
