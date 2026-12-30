#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "metal/metal_internal.hpp"
#include "metallm/runtime/execution_plan.hpp"

namespace metallm::metal::detail {

namespace {

constexpr Stage kStage = Stage::kPlanning;
constexpr std::uint64_t kMaxProgramJsonBytes = 4U << 20U;

std::uint64_t encoding_elem_bytes(Encoding enc) noexcept {
  return enc == Encoding::kF32 ? 4ULL : 2ULL;
}

std::string sha256_str(std::string_view material) {
  return internal::to_hex(internal::sha256(
      std::as_bytes(std::span<const char>(material.data(), material.size()))));
}

void append_target(std::string& material,
                   const runtime::DeviceCapabilities& device) {
  material += "|os=";
  material += device.os_build;
  material += "|os_version=";
  material += std::to_string(device.os_major_version);
  material += ".";
  material += std::to_string(device.os_minor_version);
  material += "|dev=";
  material += std::to_string(device.registry_id);
}

std::string compute_pipeline_key(const PipelineSpec& spec,
                                 std::string_view shader_sha256,
                                 const runtime::DeviceCapabilities& device) {
  std::string material;
  material.reserve(384);
  material += "metallm.metal4.pipeline.v4|";
  material += shader_sha256;
  material += "|abi=";
  material += std::to_string(kBindingAbiVersion);
  material += "|entry=";
  material += spec.entry_point;
  material += "|IN=";
  material += std::to_string(spec.input_dim);
  material += "|OUT=";
  material += std::to_string(spec.output_dim);
  material += "|TG=";
  material += std::to_string(spec.threads_per_group);
  material += "|lin=";
  material += spec.has_linear_constants ? "1" : "0";
  material += "|attn=";
  material += spec.has_attention_constants ? "1" : "0";
  material += "|noc=";
  material += spec.has_no_constants ? "1" : "0";
  material += "|f32=";
  material += spec.output_f32 ? "1" : "0";
  material += "|rgu=";
  material += spec.round_gate_up_bf16 ? "1" : "0";
  material += "|ridx=";
  material += spec.use_row_indices ? "1" : "0";
  if (spec.has_attention_constants) {
    material += "|hq=";
    material += std::to_string(spec.attn_num_q_heads);
    material += "|hkv=";
    material += std::to_string(spec.attn_num_kv_heads);
    material += "|hd=";
    material += std::to_string(spec.attn_head_dim);
    material += "|rd=";
    material += std::to_string(spec.attn_rope_dim);
    material += "|rfd=";
    material += std::to_string(spec.attn_rope_freq_dim);
    material += "|qn=";
    material += std::to_string(spec.attn_q_norm_kind);
    material += "|kn=";
    material += std::to_string(spec.attn_k_norm_kind);
    material += "|vn=";
    material += std::to_string(spec.attn_v_norm_kind);
    material += "|kvc=";
    material += std::to_string(spec.attn_kv_encoding);
    material += "|pg=";
    material += std::to_string(spec.attn_page_tokens);
    material += "|qps=";
    material += std::to_string(spec.attn_queries_per_simd);
  }
  material += "|mow=";
  material += spec.multiple_of_execution_width ? "1" : "0";
  append_target(material, device);
  return sha256_str(material);
}

std::string compute_archive_key(const MetalDispatchProgram& program,
                                const runtime::DeviceCapabilities& device) {
  std::vector<std::string> sorted_keys;
  sorted_keys.reserve(program.pipelines.size());
  for (const PipelineSpec& p : program.pipelines) {
    sorted_keys.push_back(p.pipeline_key);
  }
  std::sort(sorted_keys.begin(), sorted_keys.end());
  sorted_keys.erase(std::unique(sorted_keys.begin(), sorted_keys.end()),
                    sorted_keys.end());

  std::string material;
  material.reserve(256);
  material += "metallm.metal4.archive.v3|";
  material += program.shader_library_sha256;
  material += "|abi=";
  material += std::to_string(program.binding_abi_version);
  append_target(material, device);
  for (const std::string& pk : sorted_keys) {
    material += "|P:";
    material += pk;
  }
  return sha256_str(material);
}

std::string compute_program_key(const MetalDispatchProgram& program,
                                const runtime::DeviceCapabilities& device) {
  const std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(program.epsilon);
  std::string material;
  material.reserve(2048);
  material += "metallm.metal4.program.v";
  material += std::to_string(program.format_version);
  material += "|arc=";
  material += program.archive_key;
  material += "|shader=";
  material += program.shader_library_sha256;
  material += "|abi=";
  material += std::to_string(program.binding_abi_version);
  material += "|mode=";
  material += kernel_selection_mode_name(program.resolved_mode);
  material += "|seg=";
  material += std::to_string(static_cast<std::uint32_t>(program.segment_mode));
  material += "|wl=";
  material += std::to_string(static_cast<std::uint32_t>(program.workload));
  material += "|lv=";
  material +=
      std::to_string(static_cast<std::uint32_t>(program.linear_variant));
  append_target(material, device);
  material += "|H=";
  material += std::to_string(program.hidden_size);
  material += "|V=";
  material += std::to_string(program.vocab_size);
  material += "|B=";
  material += std::to_string(program.max_batch_tokens);
  material += "|EXR=";
  material += std::to_string(program.external_input_rows);
  material += "|EXD=";
  material += std::to_string(program.external_input_dim);
  material += "|RIDX=";
  material += program.use_row_indices ? "1" : "0";
  material += "|HND=";
  material += program.use_handoff_leases ? "1" : "0";
  material += "|MINB=";
  material += program.minimal_legal_backing ? "1" : "0";
  material += "|IF=";
  material += std::to_string(program.max_in_flight_submissions);
  material += "|SL=";
  material += std::to_string(program.command_slots);
  material += "|eps=";
  material += std::to_string(eps_bits);
  material += "|emb=";
  material += std::to_string(program.embed_binding_index);
  material += "|norm=";
  material += std::to_string(program.norm_binding_index);
  material += "|pcol=";
  material += std::to_string(program.primary_output_cols);
  material += "|penc=";
  material += std::to_string(
      static_cast<std::uint32_t>(program.primary_output_encoding));
  material += "|scol=";
  material += std::to_string(program.secondary_output_cols);
  material += "|senc=";
  material += std::to_string(
      static_cast<std::uint32_t>(program.secondary_output_encoding));
  for (const PipelineSpec& p : program.pipelines) {
    material += "|P:";
    material += p.pipeline_key;
  }
  for (const ProgramBufferSpec& b : program.buffers) {
    material += "|BUF:";
    material += std::to_string(b.buffer_id);
    material += ':';
    material += std::to_string(b.arena_id);
    material += ':';
    material += std::to_string(b.offset);
    material += ':';
    material += std::to_string(b.size_bytes);
    material += ':';
    material += std::to_string(b.slot_index);
    material += ':';
    material += b.cpu_visible ? "1" : "0";
    material += ':';
    material += b.whole_buffer_required ? "1" : "0";
  }
  for (const DispatchStepSpec& d : program.dispatches) {
    material += "|D:";
    material += std::to_string(d.dispatch_index);
    material += ':';
    material += std::to_string(static_cast<std::uint32_t>(d.kind));
    material += ':';
    material += std::to_string(d.pipeline_id);
    material += ':';
    material += d.barrier_before ? "1" : "0";
    material += ':';
    material += std::to_string(d.input_dim);
    material += 'x';
    material += std::to_string(d.output_dim);
    material += ':';
    material += std::to_string(d.gather_pipeline_id);
    for (const std::uint32_t wb : d.weight_binding_indices) {
      material += ",wb=";
      material += std::to_string(wb);
    }
    for (const RowRangeVariant& rr : d.row_ranges) {
      material += ",rr=";
      material += std::to_string(rr.min_rows);
      material += '-';
      material += std::to_string(rr.max_rows);
      material += '@';
      material += std::to_string(rr.pipeline_id);
    }
    for (const std::uint32_t op : d.source_op_ids) {
      material += ",op=";
      material += std::to_string(op);
    }
    for (const std::uint32_t r : d.read_buffer_ids) {
      material += ",r=";
      material += std::to_string(r);
    }
    for (const std::uint32_t w : d.write_buffer_ids) {
      material += ",w=";
      material += std::to_string(w);
    }
  }
  if (program.attention.enabled) {
    const AttentionProgramMeta& a = program.attention;
    material += "|ATTN:L=";
    material += std::to_string(a.layer_index);
    material += ",hq=";
    material += std::to_string(a.num_q_heads);
    material += ",hkv=";
    material += std::to_string(a.num_kv_heads);
    material += ",hd=";
    material += std::to_string(a.head_dim);
    material += ",rd=";
    material += std::to_string(a.rope_dim);
    material += ",rfd=";
    material += std::to_string(a.rope_freq_dim);
    material += ",qn=";
    material += std::to_string(a.q_norm_kind);
    material += ",kn=";
    material += std::to_string(a.k_norm_kind);
    material += ",vn=";
    material += std::to_string(a.v_norm_kind);
    material += ",sc=";
    material += std::to_string(std::bit_cast<std::uint32_t>(a.attention_scale));
    material += ",qeps=";
    material += std::to_string(std::bit_cast<std::uint32_t>(a.q_norm_eps));
    material += ",keps=";
    material += std::to_string(std::bit_cast<std::uint32_t>(a.k_norm_eps));
    material += ",veps=";
    material += std::to_string(std::bit_cast<std::uint32_t>(a.v_norm_eps));
    material += ",th=";
    material += std::to_string(std::bit_cast<std::uint32_t>(a.rope_theta));
    material += ",win=";
    material += std::to_string(a.sliding_window);
    material += ",pg=";
    material += std::to_string(a.page_tokens);
    material += ",kvc=";
    material += std::to_string(static_cast<std::uint32_t>(a.kv_encoding));
    material += ",kva=";
    material += std::to_string(static_cast<std::uint32_t>(a.kv_access));
    material += ",keqv=";
    material += a.value_reuses_key_projection ? "1" : "0";
    material += ",prod=";
    material += a.is_kv_producer ? "1" : "0";
    material += ",own=";
    material += std::to_string(a.kv_owner_id);
    material += ",ms=";
    material += std::to_string(a.max_sequences);
    material += ",mc=";
    material += std::to_string(a.max_context_tokens);
    material += ",dm=";
    material += std::to_string(static_cast<std::uint32_t>(a.decode_mode));
    material += ",qps=";
    material += std::to_string(a.decode_queries_per_simd);
    material += ",sp=";
    material += std::to_string(a.max_split_kv_partitions);
    material += ",smc=";
    material += std::to_string(a.split_kv_min_context);
    material += ",smr=";
    material += std::to_string(a.split_kv_max_active_rows);
    material += ",sh=";
    material += a.share_output_buffer ? "1" : "0";
    material += ",pids=";
    material += std::to_string(a.cow_copy_pipeline_id) + "," +
                std::to_string(a.prep_fused_pipeline_id) + "," +
                std::to_string(a.prep_norm_pipeline_id) + "," +
                std::to_string(a.prep_rope_pipeline_id) + "," +
                std::to_string(a.prep_kv_write_pipeline_id) + "," +
                std::to_string(a.prefill_pipeline_id) + "," +
                std::to_string(a.decode_single_pipeline_id) + "," +
                std::to_string(a.decode_split_pipeline_id) + "," +
                std::to_string(a.decode_merge_pipeline_id);
  }
  return sha256_str(material);
}

bool physical_ranges_overlap(const ProgramBufferSpec& a,
                             const ProgramBufferSpec& b) noexcept {
  if (a.arena_id != b.arena_id || a.size_bytes == 0 || b.size_bytes == 0) {
    return false;
  }
  return a.offset < b.offset + b.size_bytes &&
         b.offset < a.offset + a.size_bytes;
}

using internal::JsonLimits;
using internal::JsonValue;

Result<std::uint64_t> req_u64(const JsonValue& obj, std::string_view key,
                              std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing unsigned field: " + std::string(key),
                          std::string(file));
  }
  const auto val = v->as_uint64();
  if (!val.has_value()) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing unsigned field: " + std::string(key),
                          std::string(file));
  }
  return *val;
}

Result<std::int64_t> req_i64(const JsonValue& obj, std::string_view key,
                             std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing signed field: " + std::string(key),
                          std::string(file));
  }
  const auto val = v->as_int64();
  if (!val.has_value()) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing signed field: " + std::string(key),
                          std::string(file));
  }
  return *val;
}

Result<bool> req_bool(const JsonValue& obj, std::string_view key,
                      std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing bool field: " + std::string(key),
                          std::string(file));
  }
  const auto val = v->as_bool();
  if (!val.has_value()) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing bool field: " + std::string(key),
                          std::string(file));
  }
  return *val;
}

Result<std::string> req_str(const JsonValue& obj, std::string_view key,
                            std::string_view file) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr || v->as_string() == nullptr) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "missing string field: " + std::string(key),
                          std::string(file));
  }
  return *v->as_string();
}

struct MatrixBindingExpectation {
  std::uint32_t binding_idx = 0;
  std::uint64_t expected_rows = 0;
  std::uint64_t expected_cols = 0;
  std::string_view label;
};

Result<void> check_bf16_matrix_binding(const models::ResolvedModel& model,
                                       const MatrixBindingExpectation& spec) {
  if (!model.artifact.tensors.has_value()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "resolved model has no tensor inventory");
  }
  if (spec.binding_idx >= model.bindings.size()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "missing binding for " + std::string(spec.label));
  }
  const models::TensorBinding& b = model.bindings[spec.binding_idx];
  if (!b.auxiliaries.empty()) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "quantized weight is not supported by BF16 Metal 4 "
                          "linear kernel: " +
                              std::string(spec.label));
  }
  if (b.view.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "sliced or interleaved tensor views are not supported by BF16 Metal 4 "
        "kernel: " +
            std::string(spec.label));
  }
  const models::TensorSet& tset = *model.artifact.tensors;
  if (b.tensor >= tset.tensors.size()) {
    return internal::fail(
        kStage, ErrorCode::kIntegrity,
        "binding tensor index out of bounds for " + std::string(spec.label));
  }
  const TensorDescriptor& t = tset.tensors[b.tensor];
  if (!t.strides.empty()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "non-contiguous strided weight is not supported by BF16 Metal 4 "
        "kernel: " +
            std::string(spec.label));
  }
  if (t.encoding != Encoding::kBF16) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "Metal 4 BF16 linear kernel requires BF16 weight: " +
                              std::string(spec.label));
  }
  if (b.logical_shape.size() != 2 || b.logical_shape[0] != spec.expected_rows ||
      b.logical_shape[1] != spec.expected_cols) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "weight logical shape mismatch for " + std::string(spec.label));
  }
  return {};
}

struct Bf16VectorBindingSpec {
  std::uint32_t binding_idx = 0;
  std::uint64_t expected_len = 0;
  std::string_view label;
};

Result<void> check_bf16_vector_binding(const models::ResolvedModel& model,
                                       Bf16VectorBindingSpec spec) {
  if (!model.artifact.tensors.has_value()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "resolved model has no tensor inventory");
  }
  if (spec.binding_idx >= model.bindings.size()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "missing binding for " + std::string(spec.label));
  }
  const models::TensorBinding& b = model.bindings[spec.binding_idx];
  if (!b.auxiliaries.empty()) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "quantized norm weight is not supported by BF16 "
                          "Metal 4 kernel: " +
                              std::string(spec.label));
  }
  if (b.view.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "sliced or interleaved norm weight views are not supported by BF16 "
        "Metal 4 kernel: " +
            std::string(spec.label));
  }
  const models::TensorSet& tset = *model.artifact.tensors;
  if (b.tensor >= tset.tensors.size()) {
    return internal::fail(
        kStage, ErrorCode::kIntegrity,
        "binding tensor index out of bounds for " + std::string(spec.label));
  }
  const TensorDescriptor& t = tset.tensors[b.tensor];
  if (!t.strides.empty()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "non-contiguous strided norm weight is not supported by BF16 Metal 4 "
        "kernel: " +
            std::string(spec.label));
  }
  if (t.encoding != Encoding::kBF16) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "Metal 4 head norm kernel requires BF16 weight: " +
                              std::string(spec.label));
  }
  if (b.logical_shape.size() != 1 || b.logical_shape[0] != spec.expected_len) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "norm weight logical shape mismatch for " + std::string(spec.label));
  }
  return {};
}

Result<std::pair<std::uint32_t, float>> validate_head_norm_spec(
    const std::optional<models::NormSpec>& norm, bool allow_learned_scale,
    std::string_view label) {
  if (!norm.has_value()) {
    return std::make_pair(kAttnNormNone, 0.0F);
  }
  if (norm->group_size.has_value()) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "grouped head normalization is not supported for " +
                              std::string(label));
  }
  if (norm->gate_activation.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "gated head normalization is not supported for " + std::string(label));
  }
  if (!(norm->epsilon > 0.0) || !std::isfinite(norm->epsilon)) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "head normalization epsilon must be positive and finite for " +
            std::string(label));
  }
  switch (norm->kind) {
    case models::NormSpec::Kind::kRmsNorm:
      if (!allow_learned_scale) {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "learned-scale RMSNorm is not supported for " + std::string(label));
      }
      return std::make_pair(kAttnNormRms, static_cast<float>(norm->epsilon));
    case models::NormSpec::Kind::kRmsNormUnscaled:
      return std::make_pair(kAttnNormUnscaled,
                            static_cast<float>(norm->epsilon));
    case models::NormSpec::Kind::kRmsNormUnitOffset:
      return internal::fail(
          kStage, ErrorCode::kUnsupported,
          "unit-offset (1 + w) Gemma-style head RMSNorm is not covered by "
          "Metal 4 attention for " +
              std::string(label));
    case models::NormSpec::Kind::kRmsNormGated:
      return internal::fail(
          kStage, ErrorCode::kUnsupported,
          "gated head RMSNorm is not covered by Metal 4 attention for " +
              std::string(label));
  }
  return internal::fail(
      kStage, ErrorCode::kUnsupported,
      "unsupported head normalization kind for " + std::string(label));
}

Result<std::uint64_t> checked_tensor_bytes(std::uint32_t rows,
                                           std::uint32_t cols,
                                           Encoding encoding,
                                           bool minimal_backing) {
  const auto elems = internal::checked_mul(static_cast<std::uint64_t>(rows),
                                           static_cast<std::uint64_t>(cols));
  const auto raw =
      elems ? internal::checked_mul(*elems, encoding_elem_bytes(encoding))
            : std::nullopt;
  if (!raw) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "Metal buffer size calculation overflow");
  }
  if (minimal_backing) {
    return std::max<std::uint64_t>(1ULL, *raw);
  }
  const auto aligned =
      internal::align_up(std::max<std::uint64_t>(256ULL, *raw), 256ULL);
  if (!aligned) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "Metal buffer alignment overflow");
  }
  return *aligned;
}

}  // namespace

bool bindings_are_contiguous_aligned_source(
    const models::ResolvedModel& model,
    std::span<const std::uint32_t> binding_indices,
    std::uint64_t max_buffer_length) {
  if (binding_indices.empty() || !model.artifact.tensors.has_value()) {
    return false;
  }
  const models::TensorSet& tset = *model.artifact.tensors;
  std::uint32_t common_file = 0;
  std::uint64_t first_start = 0;
  std::uint64_t expected_next = 0;
  std::uint64_t total_len = 0;

  for (std::size_t i = 0; i < binding_indices.size(); ++i) {
    const std::uint32_t bi = binding_indices[i];
    if (bi >= model.bindings.size()) {
      return false;
    }
    const models::TensorBinding& b = model.bindings[bi];
    if (b.tensor >= tset.tensors.size()) {
      return false;
    }
    const TensorDescriptor& t = tset.tensors[b.tensor];
    if (b.view.has_value() || !t.strides.empty() ||
        t.storage >= tset.storages.size()) {
      return false;
    }
    const StorageRange& sr = tset.storages[t.storage];
    if (sr.form != StorageRange::Form::kRaw) {
      return false;
    }
    const auto start_opt = internal::checked_add(sr.offset, t.byte_offset);
    if (!start_opt) {
      return false;
    }
    const std::uint64_t start = *start_opt;
    const std::uint64_t length = t.byte_extent;
    if (length == 0 || (start % 8ULL) != 0ULL) {
      return false;
    }
    if (i == 0) {
      common_file = sr.file_index;
      first_start = start;
      expected_next = start + length;
      total_len = length;
    } else {
      if (sr.file_index != common_file || start != expected_next) {
        return false;
      }
      const auto next_end = internal::checked_add(expected_next, length);
      const auto next_total = internal::checked_add(total_len, length);
      if (!next_end || !next_total) {
        return false;
      }
      expected_next = *next_end;
      total_len = *next_total;
    }
  }
  (void)first_start;
  if (max_buffer_length > 0 && total_len > max_buffer_length) {
    return false;
  }
  return true;
}

Result<AttentionLayerFacts> validate_attention_layer_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    const SegmentConfigOptions& config) {
  if (device != nullptr) {
    if (auto ok = check_metal4_device_support(*device); !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (!model.artifact.tensors.has_value()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "resolved model has no tensor inventory");
  }
  if (model.layers.empty()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "resolved model has no layers");
  }
  const std::uint32_t layer_idx = config.base.attention_layer_index;
  if (layer_idx >= model.layers.size()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "attention_layer_index (" +
                              std::to_string(layer_idx) +
                              ") exceeds model layer count (" +
                              std::to_string(model.layers.size()) + ")");
  }
  const bool need_embed_norm =
      (config.workload == SegmentWorkloadKind::kEmbeddingToLayerAttention);
  if (need_embed_norm && layer_idx != 0U) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "kEmbeddingToAttentionLayer requires attention_layer_index == 0");
  }
  if (model.hidden_size == 0 || model.hidden_size > UINT32_MAX ||
      (need_embed_norm &&
       (model.vocabulary_size == 0 || model.vocabulary_size > UINT32_MAX))) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "model hidden or vocabulary size exceeds supported "
                          "Metal 4 kernel range");
  }
  if (config.base.kv_cache_encoding != Encoding::kBF16 &&
      config.base.kv_cache_encoding != Encoding::kF16) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "Metal 4 paged attention supports BF16 and F16 KV cache encodings "
        "only");
  }

  const models::LayerSpec& layer = model.layers[layer_idx];
  if (std::holds_alternative<models::GatedDeltaNetMixerSpec>(layer.mixer)) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer " + std::to_string(layer_idx) +
            " uses Gated DeltaNet linear attention, which is not covered by "
            "Metal 4 paged attention");
  }
  const auto* attn = std::get_if<models::AttentionMixerSpec>(&layer.mixer);
  if (attn == nullptr) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "layer " + std::to_string(layer_idx) +
                              " does not declare an AttentionMixerSpec");
  }
  if (attn->sparse_indexer.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer " + std::to_string(layer_idx) +
            " requires sparse-indexer attention selection, which is not "
            "covered by Metal 4 dense paged attention");
  }
  if (attn->output_gate.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer " + std::to_string(layer_idx) +
            " requires gated attention output, which is not covered by Metal 4 "
            "attention");
  }
  if (attn->query_heads == 0 || attn->key_value_heads == 0 ||
      attn->head_dimension < 2 || (attn->head_dimension % 2U) != 0U ||
      attn->head_dimension > 512U ||
      (attn->query_heads % attn->key_value_heads) != 0U) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer " + std::to_string(layer_idx) +
            " attention head geometry (q_heads=" +
            std::to_string(attn->query_heads) +
            ", kv_heads=" + std::to_string(attn->key_value_heads) +
            ", head_dim=" + std::to_string(attn->head_dimension) +
            ") is outside supported Metal 4 attention bounds");
  }
  if (!(attn->attention_scale > 0.0) || !std::isfinite(attn->attention_scale)) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "layer " + std::to_string(layer_idx) +
                              " attention_scale must be positive and finite");
  }

  std::uint32_t sliding_window = 0;
  if (attn->mask.kind ==
      models::AttentionMaskSpec::Kind::kSlidingWindowCausal) {
    if (!attn->mask.sliding_window.has_value() ||
        *attn->mask.sliding_window == 0 ||
        *attn->mask.sliding_window > UINT32_MAX) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "layer " + std::to_string(layer_idx) +
              " sliding-window attention requires a positive sliding_window");
    }
    sliding_window = static_cast<std::uint32_t>(*attn->mask.sliding_window);
  } else if (attn->mask.kind != models::AttentionMaskSpec::Kind::kCausal) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "layer " + std::to_string(layer_idx) +
                              " uses an unsupported attention mask");
  }

  std::uint32_t rope_freq_dim = attn->rope.dimension;
  if (attn->rope.dimension > attn->head_dimension ||
      (attn->rope.dimension % 2U) != 0U) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "layer " + std::to_string(layer_idx) +
            " RoPE dimension must be an even integer <= head_dimension");
  }
  if (attn->rope.dimension > 0U) {
    if (!(attn->rope.theta > 0.0) || !std::isfinite(attn->rope.theta)) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "layer " + std::to_string(layer_idx) +
                                " RoPE theta must be positive and finite");
    }
    switch (attn->rope.scaling) {
      case models::RopeSpec::ScalingKind::kDefault:
        rope_freq_dim = attn->rope.dimension;
        break;
      case models::RopeSpec::ScalingKind::kProportional:
        rope_freq_dim = attn->head_dimension;
        break;
      case models::RopeSpec::ScalingKind::kLinear:
      case models::RopeSpec::ScalingKind::kYarn:
      case models::RopeSpec::ScalingKind::kMultiDimensional:
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "layer " + std::to_string(layer_idx) +
                " uses unsupported RoPE scaling mode (linear/YaRN/M-RoPE)");
    }
    if (attn->rope.mrope_interleaved || !attn->rope.mrope_section.empty()) {
      return internal::fail(
          kStage, ErrorCode::kUnsupported,
          "layer " + std::to_string(layer_idx) +
              " uses multi-dimensional M-RoPE sections, which are not covered "
              "by Metal 4 attention");
    }
  }

  auto q_norm_res = validate_head_norm_spec(attn->query_norm, true, "query");
  if (!q_norm_res) return std::unexpected(q_norm_res.error());
  auto k_norm_res = validate_head_norm_spec(attn->key_norm, true, "key");
  if (!k_norm_res) return std::unexpected(k_norm_res.error());
  auto v_norm_res = validate_head_norm_spec(attn->value_norm, false, "value");
  if (!v_norm_res) return std::unexpected(v_norm_res.error());

  const std::uint64_t q_dim = static_cast<std::uint64_t>(attn->query_heads) *
                              static_cast<std::uint64_t>(attn->head_dimension);
  const std::uint64_t kv_dim =
      static_cast<std::uint64_t>(attn->key_value_heads) *
      static_cast<std::uint64_t>(attn->head_dimension);
  if (q_dim == 0 || kv_dim == 0 || q_dim > UINT32_MAX || kv_dim > UINT32_MAX) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "attention projection dimension out of range");
  }

  const models::StateSpec* kv_state = nullptr;
  for (const models::StateSpec& st : model.state) {
    if (st.layer == layer_idx && st.role == models::StateRole::kKeyValueCache) {
      kv_state = &st;
      break;
    }
  }
  if (kv_state == nullptr) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "layer " + std::to_string(layer_idx) +
                              " is missing its kKeyValueCache StateSpec");
  }
  const std::uint32_t kv_owner_id =
      kv_state->alias_of_state.value_or(kv_state->id);
  const bool is_kv_producer = !kv_state->alias_of_state.has_value() &&
                              !attn->kv_source_layer.has_value();

  if (sliding_window > 0U) {
    const auto* sw =
        std::get_if<models::SlidingWindowKvState>(&kv_state->geometry);
    if (sw == nullptr || sw->key_value_heads != attn->key_value_heads ||
        sw->key_dimension != attn->head_dimension ||
        sw->value_dimension != attn->head_dimension || !sw->distinct_k_and_v ||
        sw->window_tokens != sliding_window) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "layer " + std::to_string(layer_idx) +
              " sliding-window KV StateSpec does not match AttentionMixerSpec");
    }
  } else {
    const auto* fh =
        std::get_if<models::FullHistoryKvState>(&kv_state->geometry);
    if (fh == nullptr || fh->key_value_heads != attn->key_value_heads ||
        fh->key_dimension != attn->head_dimension ||
        fh->value_dimension != attn->head_dimension || !fh->distinct_k_and_v) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "layer " + std::to_string(layer_idx) +
              " full-history KV StateSpec does not match AttentionMixerSpec");
    }
  }

  std::optional<std::uint32_t> embed_binding;
  std::optional<std::uint32_t> input_norm_binding;
  std::optional<std::uint32_t> q_binding;
  std::optional<std::uint32_t> k_binding;
  std::optional<std::uint32_t> v_binding;
  std::optional<std::uint32_t> o_binding;
  std::optional<std::uint32_t> q_norm_binding;
  std::optional<std::uint32_t> k_norm_binding;

  for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
    const models::TensorBinding& b = model.bindings[i];
    if (!b.layer.has_value()) {
      if (b.role == models::TensorRole::kTokenEmbedding) {
        embed_binding = i;
      }
    } else if (*b.layer == layer_idx) {
      switch (b.role) {
        case models::TensorRole::kAttentionNorm:
          input_norm_binding = i;
          break;
        case models::TensorRole::kQueryProjection:
          q_binding = i;
          break;
        case models::TensorRole::kKeyProjection:
          k_binding = i;
          break;
        case models::TensorRole::kValueProjection:
          v_binding = i;
          break;
        case models::TensorRole::kOutputProjection:
          o_binding = i;
          break;
        case models::TensorRole::kQueryNorm:
          q_norm_binding = i;
          break;
        case models::TensorRole::kKeyNorm:
          k_norm_binding = i;
          break;
        default:
          break;
      }
    }
  }

  if (!q_binding.has_value() || !k_binding.has_value() ||
      (!attn->value_reuses_key_projection && !v_binding.has_value()) ||
      !o_binding.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "layer " + std::to_string(layer_idx) +
            " is missing required Q/K/V/O attention projection bindings");
  }
  if (q_norm_res->first == kAttnNormRms && !q_norm_binding.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "layer " + std::to_string(layer_idx) +
            " declares learned query RMSNorm without kQueryNorm binding");
  }
  if (k_norm_res->first == kAttnNormRms && !k_norm_binding.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "layer " + std::to_string(layer_idx) +
            " declares learned key RMSNorm without kKeyNorm binding");
  }

  if (auto ok = check_bf16_matrix_binding(
          model, {*q_binding, q_dim, model.hidden_size, "q_proj"});
      !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = check_bf16_matrix_binding(
          model, {*k_binding, kv_dim, model.hidden_size, "k_proj"});
      !ok) {
    return std::unexpected(ok.error());
  }
  if (!attn->value_reuses_key_projection) {
    if (auto ok = check_bf16_matrix_binding(
            model, {*v_binding, kv_dim, model.hidden_size, "v_proj"});
        !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (auto ok = check_bf16_matrix_binding(
          model, {*o_binding, model.hidden_size, q_dim, "o_proj"});
      !ok) {
    return std::unexpected(ok.error());
  }
  if (q_norm_res->first == kAttnNormRms) {
    if (auto ok = check_bf16_vector_binding(
            model, {*q_norm_binding, attn->head_dimension, "q_norm"});
        !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (k_norm_res->first == kAttnNormRms) {
    if (auto ok = check_bf16_vector_binding(
            model, {*k_norm_binding, attn->head_dimension, "k_norm"});
        !ok) {
      return std::unexpected(ok.error());
    }
  }

  float input_norm_eps = 0.0F;
  if (need_embed_norm) {
    if (model.output.embedding_scale.has_value()) {
      const double scale = *model.output.embedding_scale;
      if (!std::isfinite(scale) || scale != 1.0) {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "kEmbeddingToAttentionLayer does not cover scaled token "
            "embeddings (embedding_scale != 1.0)");
      }
    }
    if (layer.auxiliary_embedding.has_value()) {
      return internal::fail(
          kStage, ErrorCode::kUnsupported,
          "kEmbeddingToAttentionLayer does not cover auxiliary/PLE token "
          "embeddings on layer 0");
    }
    const auto* res_spec =
        std::get_if<models::StandardResidualSpec>(&layer.residual);
    if (res_spec == nullptr ||
        res_spec->pre_mixer_norm.kind != models::NormSpec::Kind::kRmsNorm ||
        res_spec->pre_mixer_norm.group_size.has_value() ||
        res_spec->pre_mixer_norm.gate_activation.has_value() ||
        !(res_spec->pre_mixer_norm.epsilon > 0.0) ||
        !std::isfinite(res_spec->pre_mixer_norm.epsilon)) {
      return internal::fail(
          kStage, ErrorCode::kUnsupported,
          "kEmbeddingToAttentionLayer requires ungrouped, ungated standard "
          "RMSNorm pre-mixer residual on layer 0");
    }
    input_norm_eps = static_cast<float>(res_spec->pre_mixer_norm.epsilon);
    if (!embed_binding.has_value() || !input_norm_binding.has_value()) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "missing kTokenEmbedding or layer 0 kAttentionNorm binding");
    }
    if (auto ok = check_bf16_matrix_binding(
            model, {*embed_binding, model.vocabulary_size, model.hidden_size,
                    "token_embedding"});
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = check_bf16_vector_binding(
            model, {*input_norm_binding, model.hidden_size, "attention_norm"});
        !ok) {
      return std::unexpected(ok.error());
    }
  }

  auto graph = runtime::compile_logical_graph(model);
  if (!graph) {
    return std::unexpected(graph.error());
  }
  std::optional<std::uint32_t> embed_op_id;
  std::optional<std::uint32_t> norm_op_id;
  std::optional<std::uint32_t> attn_op_id;
  for (const runtime::GraphOp& op : graph->ops) {
    if (op.kind == runtime::GraphOpKind::kTokenEmbedding &&
        !op.layer.has_value()) {
      embed_op_id = op.id;
    } else if (op.kind == runtime::GraphOpKind::kNorm && op.layer.has_value() &&
               *op.layer == layer_idx &&
               op.name.find("attention_norm") != std::string::npos) {
      norm_op_id = op.id;
    } else if (op.kind == runtime::GraphOpKind::kAttention &&
               op.layer.has_value() && *op.layer == layer_idx) {
      attn_op_id = op.id;
    }
  }
  if (!attn_op_id.has_value() ||
      (need_embed_norm &&
       (!embed_op_id.has_value() || !norm_op_id.has_value()))) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "logical graph is missing required attention or embedding/norm ops");
  }

  return AttentionLayerFacts{
      .layer_index = layer_idx,
      .hidden_size = static_cast<std::uint32_t>(model.hidden_size),
      .vocab_size = static_cast<std::uint32_t>(model.vocabulary_size),
      .num_q_heads = attn->query_heads,
      .num_kv_heads = attn->key_value_heads,
      .head_dim = attn->head_dimension,
      .q_dim = static_cast<std::uint32_t>(q_dim),
      .kv_dim = static_cast<std::uint32_t>(kv_dim),
      .rope_dim = attn->rope.dimension,
      .rope_freq_dim = rope_freq_dim,
      .q_norm_kind = q_norm_res->first,
      .k_norm_kind = k_norm_res->first,
      .v_norm_kind = v_norm_res->first,
      .attention_scale = static_cast<float>(attn->attention_scale),
      .q_norm_eps = q_norm_res->second,
      .k_norm_eps = k_norm_res->second,
      .v_norm_eps = v_norm_res->second,
      .rope_theta = static_cast<float>(attn->rope.theta),
      .sliding_window = sliding_window,
      .value_reuses_key_projection = attn->value_reuses_key_projection,
      .is_kv_producer = is_kv_producer,
      .kv_state_id = kv_state->id,
      .kv_owner_id = kv_owner_id,
      .has_embed_norm = need_embed_norm,
      .input_norm_eps = input_norm_eps,
      .embed_binding_index = embed_binding.value_or(UINT32_MAX),
      .input_norm_binding_index = input_norm_binding.value_or(UINT32_MAX),
      .embed_op_id = embed_op_id.value_or(0U),
      .input_norm_op_id = norm_op_id.value_or(0U),
      .q_binding_index = *q_binding,
      .k_binding_index = *k_binding,
      .v_binding_index = v_binding.value_or(*k_binding),
      .o_binding_index = *o_binding,
      .q_norm_binding_index = q_norm_binding.value_or(UINT32_MAX),
      .k_norm_binding_index = k_norm_binding.value_or(UINT32_MAX),
      .attn_op_id = *attn_op_id,
  };
}

Result<Qwen3ModelFacts> validate_qwen3_segment_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    const SegmentConfigOptions& config) {
  if (device != nullptr) {
    if (auto ok = check_metal4_device_support(*device); !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (model.family != "qwen3") {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "Metal 4 execution currently supports Qwen3 only (got family '" +
            model.family + "')");
  }
  if (!model.artifact.tensors.has_value()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "resolved model has no tensor inventory");
  }
  if (model.layers.empty()) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "resolved model has no layers");
  }
  if (model.hidden_size == 0 || model.hidden_size > UINT32_MAX ||
      model.vocabulary_size == 0 || model.vocabulary_size > UINT32_MAX) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "model hidden or vocabulary size exceeds supported "
                          "Metal 4 kernel range");
  }

  const auto* residual_spec =
      std::get_if<models::StandardResidualSpec>(&model.layers[0].residual);
  if (residual_spec == nullptr) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer 0 does not declare standard pre-mixer norm semantics");
  }
  const models::NormSpec& norm_spec = residual_spec->pre_mixer_norm;
  if (norm_spec.kind != models::NormSpec::Kind::kRmsNorm ||
      !(norm_spec.epsilon > 0.0) || !std::isfinite(norm_spec.epsilon)) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer 0 pre-mixer norm must be RMSNorm with positive finite epsilon");
  }

  const auto* attn_spec =
      std::get_if<models::AttentionMixerSpec>(&model.layers[0].mixer);
  const auto* ffn_spec =
      std::get_if<models::DenseMlpSpec>(&model.layers[0].feed_forward);
  if (attn_spec == nullptr || ffn_spec == nullptr) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "layer 0 must declare dense grouped-query attention and dense FFN");
  }
  if (!ffn_spec->gated ||
      ffn_spec->activation != models::ActivationKind::kSilu) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "layer 0 feed-forward activation must be gated SiLU");
  }

  const std::uint64_t q_dim =
      static_cast<std::uint64_t>(attn_spec->query_heads) *
      static_cast<std::uint64_t>(attn_spec->head_dimension);
  const std::uint64_t k_dim =
      static_cast<std::uint64_t>(attn_spec->key_value_heads) *
      static_cast<std::uint64_t>(attn_spec->head_dimension);
  const std::uint64_t v_dim = k_dim;
  const std::uint64_t ffn_dim = ffn_spec->intermediate_size;
  if (q_dim == 0 || k_dim == 0 || ffn_dim == 0 || q_dim > UINT32_MAX ||
      k_dim > UINT32_MAX || ffn_dim > UINT32_MAX) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "layer 0 projection dimension is out of range");
  }

  std::optional<std::uint32_t> embed_binding;
  std::optional<std::uint32_t> norm_binding;
  std::optional<std::uint32_t> q_binding;
  std::optional<std::uint32_t> k_binding;
  std::optional<std::uint32_t> v_binding;
  std::optional<std::uint32_t> o_binding;
  std::optional<std::uint32_t> gate_binding;
  std::optional<std::uint32_t> up_binding;
  std::optional<std::uint32_t> down_binding;
  std::optional<std::uint32_t> head_binding;

  for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
    const models::TensorBinding& b = model.bindings[i];
    if (!b.layer.has_value()) {
      if (b.role == models::TensorRole::kTokenEmbedding) {
        embed_binding = i;
      } else if (b.role == models::TensorRole::kOutputHead) {
        head_binding = i;
      }
    } else if (*b.layer == 0U) {
      switch (b.role) {
        case models::TensorRole::kAttentionNorm:
          norm_binding = i;
          break;
        case models::TensorRole::kQueryProjection:
          q_binding = i;
          break;
        case models::TensorRole::kKeyProjection:
          k_binding = i;
          break;
        case models::TensorRole::kValueProjection:
          v_binding = i;
          break;
        case models::TensorRole::kOutputProjection:
          o_binding = i;
          break;
        case models::TensorRole::kGateProjection:
          gate_binding = i;
          break;
        case models::TensorRole::kUpProjection:
          up_binding = i;
          break;
        case models::TensorRole::kDownProjection:
          down_binding = i;
          break;
        default:
          break;
      }
    }
  }

  if (!embed_binding.has_value() || !norm_binding.has_value() ||
      !q_binding.has_value() || !k_binding.has_value() ||
      !v_binding.has_value() || !o_binding.has_value() ||
      !gate_binding.has_value() || !up_binding.has_value() ||
      !down_binding.has_value() || !head_binding.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "Qwen3 model is missing required embedding, layer 0, or output head "
        "bindings");
  }

  const models::TensorSet& tset = *model.artifact.tensors;
  const models::TensorBinding& emb_b = model.bindings[*embed_binding];
  const models::TensorBinding& norm_b = model.bindings[*norm_binding];
  if (!emb_b.auxiliaries.empty() || !norm_b.auxiliaries.empty()) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "quantized embedding or layer 0 norm weights are not covered by "
        "Metal 4 BF16 kernels");
  }
  if (emb_b.tensor >= tset.tensors.size() ||
      norm_b.tensor >= tset.tensors.size()) {
    return internal::fail(kStage, ErrorCode::kIntegrity,
                          "model binding tensor index out of bounds");
  }
  const TensorDescriptor& emb_t = tset.tensors[emb_b.tensor];
  const TensorDescriptor& norm_t = tset.tensors[norm_b.tensor];
  if (emb_t.encoding != Encoding::kBF16 || norm_t.encoding != Encoding::kBF16) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "Metal 4 embedding and layer 0 norm kernels require BF16 weights");
  }
  if (emb_b.logical_shape.size() != 2 ||
      emb_b.logical_shape[0] != model.vocabulary_size ||
      emb_b.logical_shape[1] != model.hidden_size) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "kTokenEmbedding logical shape mismatch");
  }
  if (norm_b.logical_shape.size() != 1 ||
      norm_b.logical_shape[0] != model.hidden_size) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "layer 0 kAttentionNorm logical shape mismatch");
  }

  auto graph = runtime::compile_logical_graph(model);
  if (!graph) {
    return std::unexpected(graph.error());
  }

  std::optional<std::uint32_t> embed_op_id;
  std::optional<std::uint32_t> norm0_op_id;
  std::optional<std::uint32_t> attn0_op_id;
  std::optional<std::uint32_t> ffn0_op_id;
  std::optional<std::uint32_t> head_op_id;
  std::string first_uncovered_op;
  for (const runtime::GraphOp& op : graph->ops) {
    if (op.kind == runtime::GraphOpKind::kTokenEmbedding &&
        !op.layer.has_value()) {
      embed_op_id = op.id;
    } else if (op.kind == runtime::GraphOpKind::kNorm && op.layer.has_value() &&
               *op.layer == 0U &&
               op.name.find("attention_norm") != std::string::npos) {
      norm0_op_id = op.id;
    } else {
      if (op.kind == runtime::GraphOpKind::kAttention && op.layer.has_value() &&
          *op.layer == 0U) {
        attn0_op_id = op.id;
      } else if (op.kind == runtime::GraphOpKind::kFeedForward &&
                 op.layer.has_value() && *op.layer == 0U) {
        ffn0_op_id = op.id;
      } else if (op.kind == runtime::GraphOpKind::kOutputProjection &&
                 !op.layer.has_value()) {
        head_op_id = op.id;
      }
      if (first_uncovered_op.empty()) {
        first_uncovered_op = op.name;
      }
    }
  }
  if (!embed_op_id.has_value() || !norm0_op_id.has_value() ||
      !attn0_op_id.has_value() || !ffn0_op_id.has_value() ||
      !head_op_id.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "logical graph is missing required Qwen3 embedding, layer 0, or output "
        "projection ops");
  }

  // Production / full-model honesty gate: QKV and dense projections alone do
  // not complete attention (head RMSNorm, RoPE, KV cache, attention), residual
  // wiring across layers, or sampling. Always reject incomplete full-model
  // plans with an actionable coverage error.
  bool allow_segment = false;
  if (config.segment_mode == SegmentExecutionMode::kBenchmarkSegment &&
      config.workload != SegmentWorkloadKind::kNone) {
    allow_segment = true;
  }
#ifdef METALLM_DIAGNOSTICS
  if (config.segment_mode == SegmentExecutionMode::kDiagnosticSegment &&
      config.workload != SegmentWorkloadKind::kNone) {
    allow_segment = true;
  }
#endif
  if (!allow_segment) {
    const std::string missing = first_uncovered_op.empty()
                                    ? "remaining model layers"
                                    : first_uncovered_op;
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "Metal 4 backend covers embedding, input RMSNorm, and dense BF16 "
        "projections only; uncovered operation '" +
            missing +
            "' (attention, KV cache, sampling) prevents a runnable "
            "full-model inference plan");
  }

  // Validate BF16 projection weights consumed by the selected segment workload.
  switch (config.workload) {
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
    case SegmentWorkloadKind::kQwen3Layer0Qkv:
      if (auto ok = check_bf16_matrix_binding(
              model, {*q_binding, q_dim, model.hidden_size, "q_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_bf16_matrix_binding(
              model, {*k_binding, k_dim, model.hidden_size, "k_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_bf16_matrix_binding(
              model, {*v_binding, v_dim, model.hidden_size, "v_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      break;
    case SegmentWorkloadKind::kQwen3Layer0AttentionOutput:
      if (auto ok = check_bf16_matrix_binding(
              model, {*o_binding, model.hidden_size, q_dim, "o_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      break;
    case SegmentWorkloadKind::kQwen3Layer0GateUp:
    case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu:
    case SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu:
      if (auto ok = check_bf16_matrix_binding(
              model, {*gate_binding, ffn_dim, model.hidden_size, "gate_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_bf16_matrix_binding(
              model, {*up_binding, ffn_dim, model.hidden_size, "up_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      break;
    case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown:
      if (auto ok = check_bf16_matrix_binding(
              model, {*gate_binding, ffn_dim, model.hidden_size, "gate_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_bf16_matrix_binding(
              model, {*up_binding, ffn_dim, model.hidden_size, "up_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = check_bf16_matrix_binding(
              model, {*down_binding, model.hidden_size, ffn_dim, "down_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      break;
    case SegmentWorkloadKind::kQwen3Layer0Down:
      if (auto ok = check_bf16_matrix_binding(
              model, {*down_binding, model.hidden_size, ffn_dim, "down_proj"});
          !ok) {
        return std::unexpected(ok.error());
      }
      break;
    case SegmentWorkloadKind::kQwen3TiedVocabulary:
      if (auto ok = check_bf16_matrix_binding(
              model, {*head_binding, model.vocabulary_size, model.hidden_size,
                      "output_head"});
          !ok) {
        return std::unexpected(ok.error());
      }
      break;
    case SegmentWorkloadKind::kNone:
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
    case SegmentWorkloadKind::kLayerAttention:
    case SegmentWorkloadKind::kEmbeddingToLayerAttention:
      break;
  }

  const bool head_tied =
      model.bindings[*head_binding].alias_of_binding.has_value() &&
      *model.bindings[*head_binding].alias_of_binding == *embed_binding &&
      model.bindings[*head_binding].tensor == emb_b.tensor;

  return Qwen3ModelFacts{
      .hidden_size = static_cast<std::uint32_t>(model.hidden_size),
      .vocab_size = static_cast<std::uint32_t>(model.vocabulary_size),
      .q_dim = static_cast<std::uint32_t>(q_dim),
      .k_dim = static_cast<std::uint32_t>(k_dim),
      .v_dim = static_cast<std::uint32_t>(v_dim),
      .ffn_dim = static_cast<std::uint32_t>(ffn_dim),
      .epsilon = static_cast<float>(norm_spec.epsilon),
      .embed_binding_index = *embed_binding,
      .norm_binding_index = *norm_binding,
      .q_binding_index = *q_binding,
      .k_binding_index = *k_binding,
      .v_binding_index = *v_binding,
      .o_binding_index = *o_binding,
      .gate_binding_index = *gate_binding,
      .up_binding_index = *up_binding,
      .down_binding_index = *down_binding,
      .output_head_binding_index = *head_binding,
      .output_head_tied_to_embed = head_tied,
      .embed_encoding = emb_t.encoding,
      .norm_encoding = norm_t.encoding,
      .embed_op_id = *embed_op_id,
      .norm0_op_id = *norm0_op_id,
      .attn0_op_id = *attn0_op_id,
      .ffn0_op_id = *ffn0_op_id,
      .output_head_op_id = *head_op_id,
  };
}

Result<MetalDispatchProgram> select_attention_dispatch_program(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const SegmentConfigOptions& config) {
  auto facts = validate_attention_layer_model(model, &device, config);
  if (!facts) {
    return std::unexpected(facts.error());
  }
  const MetalExecutionOptions& options = config.base;
  if (options.max_in_flight_submissions == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "MetalExecutionOptions::max_in_flight_submissions "
                          "must be at least 1");
  }
  const std::uint32_t max_in_flight = options.max_in_flight_submissions;
  const std::uint32_t command_slots =
      options.command_slots == 0 ? std::max<std::uint32_t>(2U, max_in_flight)
                                 : options.command_slots;
  if (command_slots < max_in_flight) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "MetalExecutionOptions::command_slots must be at "
                          "least max_in_flight_submissions");
  }
  const std::uint32_t max_tokens =
      std::max<std::uint32_t>(1U, shape.max_batch_tokens);
  const std::uint32_t max_sequences =
      std::max<std::uint32_t>(1U, shape.max_sequences);
  if (max_sequences > kMaxAttentionBatchRows) {
    return internal::fail(
        kStage, ErrorCode::kLimitExceeded,
        "max_sequences exceeds Metal 4 attention batch row limit");
  }
  if (shape.max_context_tokens == 0 || shape.max_context_tokens > UINT32_MAX) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "max_context_tokens must be in [1, UINT32_MAX] for Metal 4 attention");
  }

  auto kernels = select_attention_kernels(*facts, device, shape, config);
  if (!kernels) {
    return std::unexpected(kernels.error());
  }

  const bool has_embed_norm = facts->has_embed_norm;
  const bool uses_external_x = !has_embed_norm;
  const std::uint32_t req_ext_rows = config.external_input_rows > 0U
                                         ? config.external_input_rows
                                         : options.attention_input_rows;
  const std::uint32_t ext_rows =
      uses_external_x ? (req_ext_rows == 0U ? max_tokens : req_ext_rows) : 0U;
  if (uses_external_x && ext_rows < max_tokens) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "attention_input_rows / external_input_rows must be >= "
        "max_batch_tokens");
  }

  const std::uint32_t page_tokens = runtime::kDefaultCachePageTokens;
  const std::uint32_t max_pages_per_seq = static_cast<std::uint32_t>(
      (shape.max_context_tokens + page_tokens - 1ULL) / page_tokens + 2ULL);
  const std::uint32_t kv_enc_code =
      (options.kv_cache_encoding == Encoding::kF16) ? kAttnKvEncF16
                                                    : kAttnKvEncBF16;

  const bool diag_capture =
      (config.segment_mode == SegmentExecutionMode::kDiagnosticSegment);
  const bool share_output =
      diag_capture || options.share_attention_output_buffer;

  MetalDispatchProgram program;
  program.format_version = kDispatchProgramFormatVersion;
  program.shader_library_sha256 = std::string(embedded_metallib_sha256());
  program.binding_abi_version = kBindingAbiVersion;
  program.resolved_mode = kernels->use_fused_prep
                              ? KernelSelectionMode::kFused
                              : KernelSelectionMode::kStandalone;
  program.segment_mode = config.segment_mode;
  program.workload = config.workload;
  program.linear_variant = config.linear_variant;
  program.hidden_size = facts->hidden_size;
  program.vocab_size = facts->vocab_size;
  program.max_batch_tokens = max_tokens;
  program.external_input_rows = ext_rows;
  program.external_input_dim = uses_external_x ? facts->hidden_size : 0U;
  program.use_row_indices = config.use_row_indices;
  program.use_handoff_leases = false;
  program.minimal_legal_backing = config.minimal_legal_backing;
  program.max_in_flight_submissions = max_in_flight;
  program.command_slots = command_slots;
  program.epsilon = facts->input_norm_eps;
  program.embed_binding_index =
      has_embed_norm ? facts->embed_binding_index : 0U;
  program.norm_binding_index =
      has_embed_norm ? facts->input_norm_binding_index : 0U;
  program.primary_output_cols = facts->hidden_size;
  program.primary_output_encoding = Encoding::kBF16;
  program.secondary_output_cols = facts->q_dim;
  program.secondary_output_encoding = Encoding::kBF16;

  auto add_pipeline = [&](PipelineSpec spec) -> std::uint32_t {
    spec.pipeline_key =
        compute_pipeline_key(spec, program.shader_library_sha256, device);
    for (const PipelineSpec& existing : program.pipelines) {
      if (existing.pipeline_key == spec.pipeline_key) {
        return existing.pipeline_id;
      }
    }
    spec.pipeline_id = static_cast<std::uint32_t>(program.pipelines.size());
    const std::uint32_t id = spec.pipeline_id;
    program.pipelines.push_back(std::move(spec));
    return id;
  };

  auto add_embed_pipeline = [&](const KernelEntry& entry) -> std::uint32_t {
    const std::uint32_t tg =
        choose_threads_per_group(entry, facts->hidden_size, device);
    PipelineSpec spec{};
    spec.entry_point = std::string(entry.entry_point);
    spec.input_dim = facts->hidden_size;
    spec.output_dim = 0;
    spec.threads_per_group = tg;
    spec.required_threadgroup_memory_bytes =
        entry.required_threadgroup_memory_bytes;
    spec.multiple_of_execution_width = (tg % 32U) == 0U;
    return add_pipeline(std::move(spec));
  };

  auto add_linear_pipeline = [&](const KernelEntry& entry, std::uint32_t k_dim,
                                 std::uint32_t n_dim, Encoding out_enc,
                                 bool round_gu_bf16,
                                 bool row_indices) -> std::uint32_t {
    const std::uint32_t tg = choose_threads_per_group(entry, k_dim, device);
    PipelineSpec spec{};
    spec.entry_point = std::string(entry.entry_point);
    spec.input_dim = k_dim;
    spec.output_dim = n_dim;
    spec.threads_per_group = tg;
    spec.has_linear_constants = true;
    spec.output_f32 = (out_enc == Encoding::kF32);
    spec.round_gate_up_bf16 = round_gu_bf16;
    spec.use_row_indices = row_indices;
    spec.required_threadgroup_memory_bytes =
        entry.required_threadgroup_memory_bytes;
    spec.multiple_of_execution_width = (tg % 32U) == 0U;
    return add_pipeline(std::move(spec));
  };

  struct AttnPipelineLaunch {
    std::uint32_t threads_per_group = 0;
    std::uint32_t queries_per_simd = 1;
  };
  auto add_attn_pipeline = [&](const KernelEntry& entry,
                               AttnPipelineLaunch launch) -> std::uint32_t {
    PipelineSpec spec{};
    spec.entry_point = std::string(entry.entry_point);
    spec.input_dim = facts->head_dim;
    spec.output_dim = facts->q_dim;
    spec.threads_per_group = launch.threads_per_group;
    spec.has_attention_constants = true;
    spec.attn_num_q_heads = facts->num_q_heads;
    spec.attn_num_kv_heads = facts->num_kv_heads;
    spec.attn_head_dim = facts->head_dim;
    spec.attn_rope_dim = facts->rope_dim;
    spec.attn_rope_freq_dim = facts->rope_freq_dim;
    spec.attn_q_norm_kind = facts->q_norm_kind;
    spec.attn_k_norm_kind = facts->k_norm_kind;
    spec.attn_v_norm_kind = facts->v_norm_kind;
    spec.attn_kv_encoding = kv_enc_code;
    spec.attn_page_tokens = page_tokens;
    spec.attn_queries_per_simd = launch.queries_per_simd;
    spec.required_threadgroup_memory_bytes =
        entry.required_threadgroup_memory_bytes;
    spec.multiple_of_execution_width = (launch.threads_per_group % 32U) == 0U;
    return add_pipeline(std::move(spec));
  };

  bool use_fused_embed_norm = false;
  const KernelEntry* embed_fused = nullptr;
  const KernelEntry* embed_gather = nullptr;
  const KernelEntry* embed_rmsnorm = nullptr;
  if (has_embed_norm) {
    embed_fused = find_matching_kernel(
        {KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm,
         Encoding::kBF16, Encoding::kBF16, facts->hidden_size},
        device);
    embed_gather = find_matching_kernel(
        {KernelOpPattern::kTokenEmbeddingGather, Encoding::kBF16,
         Encoding::kBF16, facts->hidden_size},
        device);
    embed_rmsnorm = find_matching_kernel(
        {KernelOpPattern::kPreAttentionRmsNorm, Encoding::kBF16,
         Encoding::kBF16, facts->hidden_size},
        device);
    const bool is_measured_m3max_qwen3_embed =
        (device.name.find("Apple M3 Max") != std::string::npos) &&
        facts->hidden_size == 1024U;
    if (options.selection_mode == KernelSelectionMode::kFused) {
      if (embed_fused == nullptr) {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "fused Metal 4 embedding/RMSNorm kernel does not cover "
            "hidden_size=" +
                std::to_string(facts->hidden_size));
      }
      use_fused_embed_norm = true;
    } else if (options.selection_mode == KernelSelectionMode::kDefault &&
               is_measured_m3max_qwen3_embed && embed_fused != nullptr) {
      use_fused_embed_norm = true;
    } else if (embed_gather != nullptr && embed_rmsnorm != nullptr) {
      use_fused_embed_norm = false;
    } else {
      return internal::fail(
          kStage, ErrorCode::kUnsupported,
          "no compatible Metal 4 embedding/RMSNorm kernel covers hidden_size=" +
              std::to_string(facts->hidden_size));
    }
  }

  const std::uint32_t max_decode_tokens =
      std::max<std::uint32_t>(1U, std::min(max_sequences, max_tokens));

  AttentionProgramMeta& am = program.attention;
  am.enabled = true;
  am.layer_index = facts->layer_index;
  am.num_q_heads = facts->num_q_heads;
  am.num_kv_heads = facts->num_kv_heads;
  am.head_dim = facts->head_dim;
  am.rope_dim = facts->rope_dim;
  am.rope_freq_dim = facts->rope_freq_dim;
  am.q_norm_kind = facts->q_norm_kind;
  am.k_norm_kind = facts->k_norm_kind;
  am.v_norm_kind = facts->v_norm_kind;
  am.attention_scale = facts->attention_scale;
  am.q_norm_eps = facts->q_norm_eps;
  am.k_norm_eps = facts->k_norm_eps;
  am.v_norm_eps = facts->v_norm_eps;
  am.rope_theta = facts->rope_theta;
  am.sliding_window = facts->sliding_window;
  am.page_tokens = page_tokens;
  am.kv_encoding = options.kv_cache_encoding;
  am.kv_access = options.kv_cache_access;
  am.value_reuses_key_projection = facts->value_reuses_key_projection;
  am.is_kv_producer = facts->is_kv_producer;
  am.kv_state_id = facts->kv_state_id;
  am.kv_owner_id = facts->kv_owner_id;
  am.q_norm_binding_index = facts->q_norm_binding_index;
  am.k_norm_binding_index = facts->k_norm_binding_index;
  am.max_sequences = max_sequences;
  am.max_decode_tokens = max_decode_tokens;
  am.max_context_tokens = static_cast<std::uint32_t>(shape.max_context_tokens);
  am.max_pages_per_seq = max_pages_per_seq;
  am.decode_mode = options.attention_decode_mode;
  am.decode_queries_per_simd = kernels->decode_queries_per_simd;
  am.max_split_kv_partitions = kernels->max_split_partitions;
  am.split_kv_min_context = kernels->split_min_context;
  am.split_kv_max_active_rows = kernels->split_max_active_rows;
  am.share_output_buffer = share_output;
  am.prefill_tile_q = kernels->prefill_tile_q;

  {
    PipelineSpec cow_spec{};
    cow_spec.entry_point = std::string(kernels->cow_copy_kernel->entry_point);
    cow_spec.threads_per_group = 256U;
    cow_spec.has_no_constants = true;
    cow_spec.multiple_of_execution_width = true;
    am.cow_copy_pipeline_id = add_pipeline(std::move(cow_spec));
  }

  if (kernels->use_fused_prep) {
    const std::uint32_t tg =
        choose_threads_per_group(*kernels->prep_fused, facts->head_dim, device);
    am.prep_fused_pipeline_id =
        add_attn_pipeline(*kernels->prep_fused, {tg, 1U});
  } else {
    am.prep_norm_pipeline_id = add_attn_pipeline(
        *kernels->prep_norm,
        {choose_threads_per_group(*kernels->prep_norm, facts->head_dim, device),
         1U});
    am.prep_rope_pipeline_id = add_attn_pipeline(
        *kernels->prep_rope,
        {choose_threads_per_group(*kernels->prep_rope, facts->head_dim, device),
         1U});
    am.prep_kv_write_pipeline_id =
        add_attn_pipeline(*kernels->prep_kv_write,
                          {choose_threads_per_group(*kernels->prep_kv_write,
                                                    facts->head_dim, device),
                           1U});
  }

  am.prefill_pipeline_id =
      add_attn_pipeline(*kernels->prefill_kernel,
                        {choose_threads_per_group(*kernels->prefill_kernel,
                                                  facts->head_dim, device),
                         1U});
  am.decode_single_pipeline_id = add_attn_pipeline(
      *kernels->decode_single_kernel,
      {kernels->decode_threads_per_group, kernels->decode_queries_per_simd});

  bool has_split_kv = (kernels->decode_split_kernel != nullptr &&
                       kernels->decode_merge_kernel != nullptr &&
                       kernels->max_split_partitions > 1U);

  const std::int32_t d_qkv =
      has_embed_norm ? (use_fused_embed_norm ? 1 : 2) : 0;
  const std::int32_t d_prep = d_qkv + 1;
  const std::int32_t d_attn = d_prep + 1;
  const std::int32_t d_oproj = d_attn + 1;
  const std::int32_t final_dispatch = d_oproj;

  const std::uint32_t qkv_dim = facts->value_reuses_key_projection
                                    ? (facts->q_dim + facts->kv_dim)
                                    : (facts->q_dim + 2U * facts->kv_dim);

  // Prefill buffer sizes (covering up to `max_tokens`).
  auto pri_bytes = checked_tensor_bytes(max_tokens, facts->hidden_size,
                                        Encoding::kBF16, false);
  auto qkv_bytes =
      checked_tensor_bytes(max_tokens, qkv_dim, Encoding::kBF16, false);
  auto q_bytes =
      checked_tensor_bytes(max_tokens, facts->q_dim, Encoding::kBF16, false);
  auto kv_tmp_bytes =
      checked_tensor_bytes(max_tokens, facts->kv_dim, Encoding::kBF16, false);
  // Decode buffer sizes (covering up to `max_decode_tokens`).
  auto dec_pri_bytes = checked_tensor_bytes(
      max_decode_tokens, facts->hidden_size, Encoding::kBF16, false);
  auto dec_qkv_bytes =
      checked_tensor_bytes(max_decode_tokens, qkv_dim, Encoding::kBF16, false);
  auto dec_q_bytes = checked_tensor_bytes(max_decode_tokens, facts->q_dim,
                                          Encoding::kBF16, false);
  auto dec_kv_tmp_bytes = checked_tensor_bytes(max_decode_tokens, facts->kv_dim,
                                               Encoding::kBF16, false);
  if (!pri_bytes || !qkv_bytes || !q_bytes || !kv_tmp_bytes || !dec_pri_bytes ||
      !dec_qkv_bytes || !dec_q_bytes || !dec_kv_tmp_bytes) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "attention scratch buffer byte calculation overflow");
  }

  std::uint64_t pt_al = 0;
  {
    const auto pt_entries =
        internal::checked_mul(static_cast<std::uint64_t>(max_sequences),
                              static_cast<std::uint64_t>(max_pages_per_seq));
    const auto pt_raw =
        pt_entries ? internal::checked_mul(*pt_entries, 4ULL) : std::nullopt;
    const auto pt_opt =
        pt_raw ? internal::align_up(std::max<std::uint64_t>(256ULL, *pt_raw),
                                    256ULL)
               : std::nullopt;
    if (!pt_opt) {
      return internal::fail(kStage, ErrorCode::kLimitExceeded,
                            "device page table buffer size overflow");
    }
    pt_al = *pt_opt;
  }

  std::uint64_t ext_bytes_val = 0;
  if (uses_external_x) {
    auto ext_bytes = checked_tensor_bytes(ext_rows, facts->hidden_size,
                                          Encoding::kBF16, false);
    if (!ext_bytes) return std::unexpected(ext_bytes.error());
    ext_bytes_val = *ext_bytes;
  }

  const auto tok_raw = internal::checked_mul(
      static_cast<std::uint64_t>(max_tokens), sizeof(std::uint32_t));
  const auto tok_al =
      tok_raw ? internal::align_up(std::max<std::uint64_t>(256ULL, *tok_raw),
                                   256ULL)
              : std::nullopt;
  const auto dec_tok_raw = internal::checked_mul(
      static_cast<std::uint64_t>(max_decode_tokens), sizeof(std::uint32_t));
  const auto dec_tok_al =
      dec_tok_raw ? internal::align_up(
                        std::max<std::uint64_t>(256ULL, *dec_tok_raw), 256ULL)
                  : std::nullopt;
  const std::uint64_t row_meta_bytes =
      ((static_cast<std::uint64_t>(max_sequences) * sizeof(AttentionRowMeta)) +
       255ULL) &
      ~255ULL;
  const std::uint64_t tok_meta_bytes =
      ((static_cast<std::uint64_t>(max_tokens) * sizeof(AttentionTokenMeta)) +
       255ULL) &
      ~255ULL;
  const std::uint64_t dec_tok_meta_bytes =
      ((static_cast<std::uint64_t>(max_decode_tokens) *
        sizeof(AttentionTokenMeta)) +
       255ULL) &
      ~255ULL;
  const std::uint64_t cow_meta_bytes =
      ((static_cast<std::uint64_t>(kMaxCowCopiesPerSubmission) * 256ULL) +
       255ULL) &
      ~255ULL;
  const std::uint64_t attn_meta_total =
      row_meta_bytes + tok_meta_bytes + cow_meta_bytes;
  const std::uint64_t dec_attn_meta_total =
      row_meta_bytes + dec_tok_meta_bytes + cow_meta_bytes;
  if (!tok_al || !dec_tok_al) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "attention staging buffer overflow");
  }

  std::uint64_t split_ms_bytes = 0;
  std::uint64_t split_v_bytes = 0;
  if (has_split_kv) {
    const std::uint64_t entries =
        static_cast<std::uint64_t>(am.split_kv_max_active_rows) *
        static_cast<std::uint64_t>(facts->num_q_heads) *
        static_cast<std::uint64_t>(am.max_split_kv_partitions);
    const auto ms_raw = internal::checked_mul(entries, 8ULL);
    const auto v_elems = internal::checked_mul(
        entries, static_cast<std::uint64_t>(facts->head_dim));
    const auto v_raw =
        v_elems ? internal::checked_mul(*v_elems, 4ULL) : std::nullopt;
    const auto ms_al =
        ms_raw ? internal::align_up(std::max<std::uint64_t>(256ULL, *ms_raw),
                                    256ULL)
               : std::nullopt;
    const auto v_al = v_raw
                          ? internal::align_up(
                                std::max<std::uint64_t>(256ULL, *v_raw), 256ULL)
                          : std::nullopt;
    if (!ms_al || !v_al) {
      return internal::fail(kStage, ErrorCode::kLimitExceeded,
                            "split-KV partition scratch size overflow");
    }
    split_ms_bytes = *ms_al;
    split_v_bytes = *v_al;

    // Whole-working-set scratch admission check across ALL in-flight slots and
    // command slots: if default split-KV would push total scratch past device
    // or planner remaining working-set budget, fall back cleanly to
    // single-pass decode (zero split buffers, zero split pipelines). Explicit
    // `kSplitKv` fails instead of silently downgrading.
    std::uint64_t base_per_out_slot =
        *pri_bytes + *qkv_bytes + *q_bytes + *q_bytes + *dec_pri_bytes +
        *dec_qkv_bytes + *dec_q_bytes + *dec_q_bytes;
    if (has_embed_norm) {
      base_per_out_slot += (*pri_bytes + *dec_pri_bytes) * 2ULL;
    }
    if (!kernels->use_fused_prep) {
      base_per_out_slot += (*kv_tmp_bytes + *dec_kv_tmp_bytes) * 2ULL;
    }
    const std::uint64_t base_per_stg_slot =
        (kCommandSlotParamsBytes + *tok_al + attn_meta_total) +
        (kCommandSlotParamsBytes + *dec_tok_al + dec_attn_meta_total);
    const std::uint64_t total_non_split_scratch =
        static_cast<std::uint64_t>(max_in_flight) * base_per_out_slot +
        static_cast<std::uint64_t>(command_slots) * base_per_stg_slot + pt_al +
        ext_bytes_val;
    const auto split_per_slot =
        internal::checked_add(split_ms_bytes, split_v_bytes);
    const auto total_split_scratch =
        split_per_slot
            ? internal::checked_mul(static_cast<std::uint64_t>(max_in_flight),
                                    *split_per_slot)
            : std::nullopt;
    const auto total_with_split =
        total_split_scratch ? internal::checked_add(total_non_split_scratch,
                                                    *total_split_scratch)
                            : std::nullopt;
    const bool fits_buf = total_with_split.has_value() &&
                          (device.max_buffer_length == 0 ||
                           (split_ms_bytes <= device.max_buffer_length &&
                            split_v_bytes <= device.max_buffer_length));
    const bool fits_ws =
        total_with_split.has_value() &&
        (device.recommended_max_working_set == 0 ||
         *total_with_split <= device.recommended_max_working_set) &&
        (shape.metal_scratch_budget_bytes == 0 ||
         *total_with_split <= shape.metal_scratch_budget_bytes);
    if (!(fits_buf && fits_ws)) {
      if (options.attention_decode_mode == AttentionDecodeMode::kDefault) {
        has_split_kv = false;
        split_ms_bytes = 0;
        split_v_bytes = 0;
        am.max_split_kv_partitions = 1U;
        am.split_kv_min_context = 0U;
        am.split_kv_max_active_rows = 0U;
      } else {
        return internal::fail(
            kStage, ErrorCode::kResourceExhausted,
            "split-KV FP32 partition scratch across all in-flight slots "
            "exceeds device or working-set budget");
      }
    }
  }

  if (has_split_kv) {
    am.decode_split_pipeline_id = add_attn_pipeline(
        *kernels->decode_split_kernel,
        {choose_threads_per_group(*kernels->decode_split_kernel,
                                  facts->head_dim, device),
         kernels->decode_queries_per_simd});
    am.decode_merge_pipeline_id = add_attn_pipeline(
        *kernels->decode_merge_kernel,
        {choose_threads_per_group(*kernels->decode_merge_kernel,
                                  facts->head_dim, device),
         1U});
  }

  std::uint32_t next_buf_id = 1U;

  // Prefill working buffers (`ExecutionPhase::kPrefill`).
  if (has_embed_norm) {
    program.residual_buffer_ids.reserve(max_in_flight);
    program.norm_out_buffer_ids.reserve(max_in_flight);
    for (std::uint32_t p = 0; p < max_in_flight; ++p) {
      const std::uint32_t rid = next_buf_id++;
      const std::uint32_t nid = next_buf_id++;
      program.residual_buffer_ids.push_back(rid);
      program.norm_out_buffer_ids.push_back(nid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = rid,
          .name = "residual_hidden_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *pri_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .cpu_visible = diag_capture,
          .is_live_output = diag_capture,
      });
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = nid,
          .name = "layer0_input_norm_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *pri_bytes,
          .alignment = 256,
          .first_dispatch = use_fused_embed_norm ? 0 : 1,
          .last_dispatch = d_qkv,
          .cpu_visible = diag_capture,
          .is_live_output = diag_capture,
      });
    }
  }

  program.primary_out_buffer_ids.reserve(max_in_flight);
  program.secondary_out_buffer_ids.reserve(max_in_flight);
  am.qkv_scratch_buffer_ids.reserve(max_in_flight);
  am.q_scratch_buffer_ids.reserve(max_in_flight);
  am.attn_out_buffer_ids.reserve(max_in_flight);
  for (std::uint32_t p = 0; p < max_in_flight; ++p) {
    const std::uint32_t pri_id = next_buf_id++;
    const std::uint32_t qkv_id = next_buf_id++;
    const std::uint32_t q_id = next_buf_id++;
    const std::uint32_t aout_id = next_buf_id++;
    program.primary_out_buffer_ids.push_back(pri_id);
    program.secondary_out_buffer_ids.push_back(aout_id);
    am.qkv_scratch_buffer_ids.push_back(qkv_id);
    am.q_scratch_buffer_ids.push_back(q_id);
    am.attn_out_buffer_ids.push_back(aout_id);

    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = pri_id,
        .name = "attn_proj_out_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *pri_bytes,
        .alignment = 256,
        .first_dispatch = d_oproj,
        .last_dispatch = final_dispatch,
        .cpu_visible = share_output,
        .is_live_output = true,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = qkv_id,
        .name = "attn_qkv_scratch_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *qkv_bytes,
        .alignment = 256,
        .first_dispatch = d_qkv,
        .last_dispatch = d_prep,
        .cpu_visible = false,
        .is_live_output = false,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = q_id,
        .name = "attn_q_scratch_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *q_bytes,
        .alignment = 256,
        .first_dispatch = d_prep,
        .last_dispatch = diag_capture ? final_dispatch : d_attn,
        .cpu_visible = diag_capture,
        .is_live_output = diag_capture,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = aout_id,
        .name = "attn_core_out_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *q_bytes,
        .alignment = 256,
        .first_dispatch = d_attn,
        .last_dispatch = final_dispatch,
        .cpu_visible = diag_capture,
        .is_live_output = diag_capture,
    });

    if (!kernels->use_fused_prep) {
      const std::uint32_t kt_id = next_buf_id++;
      const std::uint32_t vt_id = next_buf_id++;
      am.k_tmp_buffer_ids.push_back(kt_id);
      am.v_tmp_buffer_ids.push_back(vt_id);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = kt_id,
          .name = "attn_k_tmp_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *kv_tmp_bytes,
          .alignment = 256,
          .first_dispatch = d_prep,
          .last_dispatch = d_prep,
          .cpu_visible = false,
          .is_live_output = false,
      });
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = vt_id,
          .name = "attn_v_tmp_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *kv_tmp_bytes,
          .alignment = 256,
          .first_dispatch = d_prep,
          .last_dispatch = d_prep,
          .cpu_visible = false,
          .is_live_output = false,
      });
    }
  }

  // Decode working & split-KV buffers (`ExecutionPhase::kDecode`).
  if (has_embed_norm) {
    am.decode_residual_buffer_ids.reserve(max_in_flight);
    am.decode_norm_out_buffer_ids.reserve(max_in_flight);
    for (std::uint32_t p = 0; p < max_in_flight; ++p) {
      const std::uint32_t rid = next_buf_id++;
      const std::uint32_t nid = next_buf_id++;
      am.decode_residual_buffer_ids.push_back(rid);
      am.decode_norm_out_buffer_ids.push_back(nid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = rid,
          .name = "decode_residual_hidden_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *dec_pri_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .cpu_visible = diag_capture,
          .is_live_output = diag_capture,
      });
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = nid,
          .name = "decode_layer0_input_norm_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *dec_pri_bytes,
          .alignment = 256,
          .first_dispatch = use_fused_embed_norm ? 0 : 1,
          .last_dispatch = d_qkv,
          .cpu_visible = diag_capture,
          .is_live_output = diag_capture,
      });
    }
  }

  am.decode_primary_out_buffer_ids.reserve(max_in_flight);
  am.decode_qkv_scratch_buffer_ids.reserve(max_in_flight);
  am.decode_q_scratch_buffer_ids.reserve(max_in_flight);
  am.decode_attn_out_buffer_ids.reserve(max_in_flight);
  for (std::uint32_t p = 0; p < max_in_flight; ++p) {
    const std::uint32_t pri_id = next_buf_id++;
    const std::uint32_t qkv_id = next_buf_id++;
    const std::uint32_t q_id = next_buf_id++;
    const std::uint32_t aout_id = next_buf_id++;
    am.decode_primary_out_buffer_ids.push_back(pri_id);
    am.decode_qkv_scratch_buffer_ids.push_back(qkv_id);
    am.decode_q_scratch_buffer_ids.push_back(q_id);
    am.decode_attn_out_buffer_ids.push_back(aout_id);

    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = pri_id,
        .name = "decode_attn_proj_out_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *dec_pri_bytes,
        .alignment = 256,
        .first_dispatch = d_oproj,
        .last_dispatch = final_dispatch,
        .cpu_visible = share_output,
        .is_live_output = true,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = qkv_id,
        .name = "decode_attn_qkv_scratch_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *dec_qkv_bytes,
        .alignment = 256,
        .first_dispatch = d_qkv,
        .last_dispatch = d_prep,
        .cpu_visible = false,
        .is_live_output = false,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = q_id,
        .name = "decode_attn_q_scratch_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *dec_q_bytes,
        .alignment = 256,
        .first_dispatch = d_prep,
        .last_dispatch = diag_capture ? final_dispatch : d_attn,
        .cpu_visible = diag_capture,
        .is_live_output = diag_capture,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = aout_id,
        .name = "decode_attn_core_out_slot_" + std::to_string(p),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kOutputHandoff,
        .slot_index = p,
        .size_bytes = *dec_q_bytes,
        .alignment = 256,
        .first_dispatch = d_attn,
        .last_dispatch = final_dispatch,
        .cpu_visible = diag_capture,
        .is_live_output = diag_capture,
    });

    if (!kernels->use_fused_prep) {
      const std::uint32_t kt_id = next_buf_id++;
      const std::uint32_t vt_id = next_buf_id++;
      am.decode_k_tmp_buffer_ids.push_back(kt_id);
      am.decode_v_tmp_buffer_ids.push_back(vt_id);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = kt_id,
          .name = "decode_attn_k_tmp_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *dec_kv_tmp_bytes,
          .alignment = 256,
          .first_dispatch = d_prep,
          .last_dispatch = d_prep,
          .cpu_visible = false,
          .is_live_output = false,
      });
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = vt_id,
          .name = "decode_attn_v_tmp_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *dec_kv_tmp_bytes,
          .alignment = 256,
          .first_dispatch = d_prep,
          .last_dispatch = d_prep,
          .cpu_visible = false,
          .is_live_output = false,
      });
    }

    if (has_split_kv) {
      const std::uint32_t ms_id = next_buf_id++;
      const std::uint32_t pv_id = next_buf_id++;
      am.split_ms_buffer_ids.push_back(ms_id);
      am.split_v_buffer_ids.push_back(pv_id);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = ms_id,
          .name = "decode_attn_split_ms_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = split_ms_bytes,
          .alignment = 256,
          .first_dispatch = d_attn,
          .last_dispatch = d_attn,
          .cpu_visible = false,
          .is_live_output = false,
      });
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = pv_id,
          .name = "decode_attn_split_v_slot_" + std::to_string(p),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = split_v_bytes,
          .alignment = 256,
          .first_dispatch = d_attn,
          .last_dispatch = d_attn,
          .cpu_visible = false,
          .is_live_output = false,
      });
    }
  }

  {
    const std::uint32_t pt_id = next_buf_id++;
    am.page_table_buffer_id = pt_id;
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = pt_id,
        .name = "attn_device_page_tables",
        .phase = runtime::ExecutionPhase::kHandoff,
        .role = runtime::ScratchBufferRole::kStateTransfer,
        .slot_index = 0,
        .size_bytes = pt_al,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .whole_buffer_required = false,
        .cpu_visible = true,
        .is_live_output = false,
    });
  }

  if (uses_external_x) {
    const std::uint32_t ext_id = next_buf_id++;
    program.external_input_buffer_id = ext_id;
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = ext_id,
        .name = "attention_input_x",
        .phase = runtime::ExecutionPhase::kHandoff,
        .role = runtime::ScratchBufferRole::kStateTransfer,
        .slot_index = 1,
        .size_bytes = ext_bytes_val,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .whole_buffer_required = false,
        .cpu_visible = true,
        .is_live_output = false,
    });
  }

  // Prefill and decode per-command-slot staging buffers.
  program.params_buffer_ids.reserve(command_slots);
  program.token_ids_buffer_ids.reserve(command_slots);
  am.attn_meta_buffer_ids.reserve(command_slots);
  am.decode_params_buffer_ids.reserve(command_slots);
  am.decode_token_ids_buffer_ids.reserve(command_slots);
  am.decode_attn_meta_buffer_ids.reserve(command_slots);
  for (std::uint32_t s = 0; s < command_slots; ++s) {
    const std::uint32_t pid = next_buf_id++;
    const std::uint32_t tid = next_buf_id++;
    const std::uint32_t mid = next_buf_id++;
    program.params_buffer_ids.push_back(pid);
    program.token_ids_buffer_ids.push_back(tid);
    am.attn_meta_buffer_ids.push_back(mid);
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = pid,
        .name = "dispatch_params_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = kCommandSlotParamsBytes,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = tid,
        .name = "token_ids_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = *tok_al,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = mid,
        .name = "attn_meta_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = attn_meta_total,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
    });

    const std::uint32_t dpid = next_buf_id++;
    const std::uint32_t dtid = next_buf_id++;
    const std::uint32_t dmid = next_buf_id++;
    am.decode_params_buffer_ids.push_back(dpid);
    am.decode_token_ids_buffer_ids.push_back(dtid);
    am.decode_attn_meta_buffer_ids.push_back(dmid);
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = dpid,
        .name = "decode_dispatch_params_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = kCommandSlotParamsBytes,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = dtid,
        .name = "decode_token_ids_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = *dec_tok_al,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = dmid,
        .name = "decode_attn_meta_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kDecode,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = dec_attn_meta_total,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
    });
  }

  std::uint32_t next_disp = 0;
  if (has_embed_norm) {
    const std::uint32_t res0 = program.residual_buffer_ids[0];
    const std::uint32_t norm0 = program.norm_out_buffer_ids[0];
    if (use_fused_embed_norm) {
      const std::uint32_t pid = add_embed_pipeline(*embed_fused);
      DispatchStepSpec st{};
      st.dispatch_index = next_disp++;
      st.kind = DispatchStepKind::kFusedEmbeddingRmsNorm;
      st.pipeline_id = pid;
      st.source_op_ids = {facts->embed_op_id, facts->input_norm_op_id};
      st.write_buffer_ids = {res0, norm0};
      st.threads_per_group = program.pipelines[pid].threads_per_group;
      program.dispatches.push_back(std::move(st));
    } else {
      const std::uint32_t gpid = add_embed_pipeline(*embed_gather);
      const std::uint32_t npid = add_embed_pipeline(*embed_rmsnorm);
      DispatchStepSpec gst{};
      gst.dispatch_index = next_disp++;
      gst.kind = DispatchStepKind::kEmbeddingGather;
      gst.pipeline_id = gpid;
      gst.source_op_ids = {facts->embed_op_id};
      gst.write_buffer_ids = {res0};
      gst.threads_per_group = program.pipelines[gpid].threads_per_group;
      program.dispatches.push_back(std::move(gst));

      DispatchStepSpec nst{};
      nst.dispatch_index = next_disp++;
      nst.kind = DispatchStepKind::kRmsNorm;
      nst.pipeline_id = npid;
      nst.source_op_ids = {facts->input_norm_op_id};
      nst.read_buffer_ids = {res0};
      nst.write_buffer_ids = {norm0};
      nst.threads_per_group = program.pipelines[npid].threads_per_group;
      program.dispatches.push_back(std::move(nst));
    }
  }

  struct LinearStepRequest {
    ProjectionRole role = ProjectionRole::kQkv;
    std::uint32_t k_dim = 0;
    std::uint32_t n_dim = 0;
    bool allow_row_indices = false;
    std::vector<std::uint32_t> weight_bindings;
    StepBufferSlot in_slot = StepBufferSlot::kNone;
    StepBufferSlot out_slot = StepBufferSlot::kNone;
    std::vector<std::uint32_t> reads;
    std::vector<std::uint32_t> writes;
  };
  auto build_linear = [&](LinearStepRequest req) -> Result<DispatchStepSpec> {
    auto selected = select_linear_row_ranges(
        req.role, req.k_dim, req.n_dim, max_tokens, Encoding::kBF16,
        req.allow_row_indices, device, config.linear_variant);
    if (!selected) return std::unexpected(selected.error());
    DispatchStepSpec step;
    step.dispatch_index = next_disp++;
    step.kind = DispatchStepKind::kDenseLinear;
    step.source_op_ids = {facts->attn_op_id};
    step.read_buffer_ids = std::move(req.reads);
    step.write_buffer_ids = std::move(req.writes);
    step.projection_role = req.role;
    step.input_dim = req.k_dim;
    step.output_dim = req.n_dim;
    step.output_encoding = Encoding::kBF16;
    step.supports_row_indices = req.allow_row_indices;
    step.weight_binding_indices = std::move(req.weight_bindings);
    step.input_slot = req.in_slot;
    step.output_slot = req.out_slot;
    bool needs_gather = false;
    for (const SelectedLinearRange& sr : *selected) {
      const std::uint32_t pid =
          add_linear_pipeline(*sr.kernel, req.k_dim, req.n_dim, Encoding::kBF16,
                              false, sr.uses_row_indices);
      step.row_ranges.push_back(RowRangeVariant{
          .min_rows = sr.min_rows,
          .max_rows = sr.max_rows,
          .pipeline_id = pid,
          .tile_m = sr.kernel->tile_m,
          .tile_n = sr.kernel->tile_n,
          .threads_per_group = program.pipelines[pid].threads_per_group,
          .uses_tensor_ops = sr.kernel->uses_tensor_ops,
          .uses_row_indices = sr.uses_row_indices,
      });
      if (req.allow_row_indices && sr.kernel->uses_tensor_ops) {
        needs_gather = true;
      }
    }
    step.pipeline_id = step.row_ranges.front().pipeline_id;
    step.threads_per_group = step.row_ranges.front().threads_per_group;
    if (needs_gather) {
      const KernelEntry* gather_k =
          find_matching_kernel({KernelOpPattern::kGatherRows, Encoding::kBF16,
                                Encoding::kBF16, req.k_dim},
                               device);
      if (gather_k == nullptr) {
        return internal::fail(kStage, ErrorCode::kUnsupported,
                              "missing gather_rows_bf16 kernel");
      }
      step.gather_pipeline_id = add_linear_pipeline(
          *gather_k, req.k_dim, req.k_dim, Encoding::kBF16, false, true);
    }
    return step;
  };

  const std::uint32_t qkv0 = am.qkv_scratch_buffer_ids[0];
  const std::uint32_t q0 = am.q_scratch_buffer_ids[0];
  const std::uint32_t aout0 = am.attn_out_buffer_ids[0];
  const std::uint32_t pri0 = program.primary_out_buffer_ids[0];

  {
    std::vector<std::uint32_t> qkv_wb = {facts->q_binding_index,
                                         facts->k_binding_index};
    if (!facts->value_reuses_key_projection) {
      qkv_wb.push_back(facts->v_binding_index);
    }
    const StepBufferSlot in_slot = has_embed_norm
                                       ? StepBufferSlot::kNormOut
                                       : StepBufferSlot::kExternalInput;
    const std::uint32_t in_buf = has_embed_norm
                                     ? program.norm_out_buffer_ids[0]
                                     : program.external_input_buffer_id;
    auto qkv_step = build_linear(LinearStepRequest{
        .role = ProjectionRole::kQkv,
        .k_dim = facts->hidden_size,
        .n_dim = qkv_dim,
        .allow_row_indices = uses_external_x && config.use_row_indices,
        .weight_bindings = std::move(qkv_wb),
        .in_slot = in_slot,
        .out_slot = StepBufferSlot::kAttnQkvScratch,
        .reads = {in_buf},
        .writes = {qkv0},
    });
    if (!qkv_step) return std::unexpected(qkv_step.error());
    program.dispatches.push_back(std::move(*qkv_step));
  }

  {
    std::vector<std::uint32_t> prep_writes = {q0};
    if (!kernels->use_fused_prep) {
      prep_writes.push_back(am.k_tmp_buffer_ids[0]);
      prep_writes.push_back(am.v_tmp_buffer_ids[0]);
    }
    const std::uint32_t prep_pid = kernels->use_fused_prep
                                       ? am.prep_fused_pipeline_id
                                       : am.prep_norm_pipeline_id;
    DispatchStepSpec pstep{};
    pstep.dispatch_index = next_disp++;
    pstep.kind = DispatchStepKind::kAttentionPrep;
    pstep.pipeline_id = prep_pid;
    pstep.source_op_ids = {facts->attn_op_id};
    pstep.read_buffer_ids = {qkv0};
    pstep.write_buffer_ids = std::move(prep_writes);
    pstep.threads_per_group = program.pipelines[prep_pid].threads_per_group;
    pstep.input_slot = StepBufferSlot::kAttnQkvScratch;
    pstep.output_slot = StepBufferSlot::kAttnQScratch;
    program.dispatches.push_back(std::move(pstep));
  }

  {
    std::vector<std::uint32_t> attn_writes = {aout0};
    DispatchStepSpec astep{};
    astep.dispatch_index = next_disp++;
    astep.kind = DispatchStepKind::kAttentionCore;
    astep.pipeline_id = am.prefill_pipeline_id;
    astep.source_op_ids = {facts->attn_op_id};
    astep.read_buffer_ids = {q0};
    astep.write_buffer_ids = std::move(attn_writes);
    astep.threads_per_group =
        program.pipelines[am.prefill_pipeline_id].threads_per_group;
    astep.input_slot = StepBufferSlot::kAttnQScratch;
    astep.output_slot = StepBufferSlot::kAttnOutScratch;
    program.dispatches.push_back(std::move(astep));
  }

  {
    auto o_step = build_linear(LinearStepRequest{
        .role = ProjectionRole::kAttentionOutput,
        .k_dim = facts->q_dim,
        .n_dim = facts->hidden_size,
        .allow_row_indices = false,
        .weight_bindings = {facts->o_binding_index},
        .in_slot = StepBufferSlot::kAttnOutScratch,
        .out_slot = StepBufferSlot::kPrimaryOut,
        .reads = {aout0},
        .writes = {pri0},
    });
    if (!o_step) return std::unexpected(o_step.error());
    program.dispatches.push_back(std::move(*o_step));
  }

  bool any_gather = false;
  for (const DispatchStepSpec& d : program.dispatches) {
    if (d.gather_pipeline_id != UINT32_MAX) {
      any_gather = true;
      break;
    }
  }
  if (any_gather && uses_external_x) {
    auto g_bytes = checked_tensor_bytes(max_tokens, facts->hidden_size,
                                        Encoding::kBF16, false);
    auto dg_bytes = checked_tensor_bytes(max_decode_tokens, facts->hidden_size,
                                         Encoding::kBF16, false);
    if (!g_bytes) return std::unexpected(g_bytes.error());
    if (!dg_bytes) return std::unexpected(dg_bytes.error());
    program.gathered_input_buffer_ids.reserve(command_slots);
    am.decode_gathered_input_buffer_ids.reserve(command_slots);
    for (std::uint32_t s = 0; s < command_slots; ++s) {
      const std::uint32_t gid = next_buf_id++;
      program.gathered_input_buffer_ids.push_back(gid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = gid,
          .name = "gathered_input_slot_" + std::to_string(s),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kStaging,
          .slot_index = s,
          .size_bytes = *g_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .cpu_visible = false,
      });

      const std::uint32_t dgid = next_buf_id++;
      am.decode_gathered_input_buffer_ids.push_back(dgid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = dgid,
          .name = "decode_gathered_input_slot_" + std::to_string(s),
          .phase = runtime::ExecutionPhase::kDecode,
          .role = runtime::ScratchBufferRole::kStaging,
          .slot_index = s,
          .size_bytes = *dg_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .cpu_visible = false,
      });
    }
  }

  // Use `(0, 0)` logical step bounds across all attention buffers so
  // `normalize_scratch_schedule_lifetimes` stretches every `kPrefill` and
  // `kDecode` buffer to `[first_body_step, handoff_producer_step]` and every
  // `kHandoff` buffer to `[handoff_producer_step, last_projection_step]`,
  // binding both schedules and guaranteeing physical disjointness from
  // `final_row_handoff` under `HostScheduler` for any model depth.
  for (ProgramBufferSpec& b : program.buffers) {
    b.first_dispatch = 0;
    b.last_dispatch = 0;
  }

  program.archive_key = compute_archive_key(program, device);
  program.archive_relpath =
      "metal_archives/" + program.archive_key + "/pipelines.mtlarc";
  return program;
}

Result<MetalDispatchProgram> select_metal_dispatch_program(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const SegmentConfigOptions& config) {
  if (workload_is_attention(config.workload)) {
    return select_attention_dispatch_program(model, device, shape, config);
  }
  auto facts = validate_qwen3_segment_model(model, &device, config);
  if (!facts) {
    return std::unexpected(facts.error());
  }
  const MetalExecutionOptions& options = config.base;
  if (options.max_in_flight_submissions == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "MetalExecutionOptions::max_in_flight_submissions "
                          "must be at least 1");
  }
  const std::uint32_t max_in_flight = options.max_in_flight_submissions;
  const std::uint32_t command_slots =
      options.command_slots == 0 ? std::max<std::uint32_t>(2U, max_in_flight)
                                 : options.command_slots;
  if (command_slots < max_in_flight) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "MetalExecutionOptions::command_slots must be at "
                          "least max_in_flight_submissions");
  }
  const std::uint32_t max_tokens =
      std::max<std::uint32_t>(1U, shape.max_batch_tokens);
  if (config.use_handoff_leases) {
    if (config.workload != SegmentWorkloadKind::kQwen3TiedVocabulary) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "use_handoff_leases is supported only for kQwen3TiedVocabulary");
    }
    if (config.use_row_indices) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "use_handoff_leases and use_row_indices are mutually exclusive");
    }
    if (max_tokens > kMaxHandoffBatchRows) {
      return internal::fail(
          kStage, ErrorCode::kLimitExceeded,
          "max_batch_tokens exceeds maximum handoff batch row capacity");
    }
  }
  const bool uses_external_x = workload_uses_external_input(config.workload) &&
                               !config.use_handoff_leases;
  const std::uint32_t ext_rows =
      uses_external_x
          ? (config.external_input_rows == 0 ? max_tokens
                                             : config.external_input_rows)
          : 0U;
  if (uses_external_x && ext_rows < max_tokens) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "external_input_rows must be >= max_batch_tokens");
  }

  const bool outputs_cpu_visible =
      (config.segment_mode == SegmentExecutionMode::kDiagnosticSegment);
  const bool min_backing = config.minimal_legal_backing;
  const runtime::ExecutionPhase work_phase =
      config.use_handoff_leases ? runtime::ExecutionPhase::kProjectAndSample
                                : runtime::ExecutionPhase::kPrefill;

  MetalDispatchProgram program;
  program.format_version = kDispatchProgramFormatVersion;
  program.shader_library_sha256 = std::string(embedded_metallib_sha256());
  program.binding_abi_version = kBindingAbiVersion;
  program.segment_mode = config.segment_mode;
  program.workload = config.workload;
  program.linear_variant = config.linear_variant;
  program.hidden_size = facts->hidden_size;
  program.vocab_size = facts->vocab_size;
  program.max_batch_tokens = max_tokens;
  program.external_input_rows = ext_rows;
  program.use_row_indices = config.use_row_indices;
  program.use_handoff_leases = config.use_handoff_leases;
  program.minimal_legal_backing = min_backing;
  program.max_in_flight_submissions = max_in_flight;
  program.command_slots = command_slots;
  program.epsilon = facts->epsilon;
  program.embed_binding_index = facts->embed_binding_index;
  program.norm_binding_index = facts->norm_binding_index;

  auto add_pipeline = [&](PipelineSpec spec) -> std::uint32_t {
    spec.pipeline_key =
        compute_pipeline_key(spec, program.shader_library_sha256, device);
    for (const PipelineSpec& existing : program.pipelines) {
      if (existing.pipeline_key == spec.pipeline_key) {
        return existing.pipeline_id;
      }
    }
    spec.pipeline_id = static_cast<std::uint32_t>(program.pipelines.size());
    const std::uint32_t id = spec.pipeline_id;
    program.pipelines.push_back(std::move(spec));
    return id;
  };

  auto add_embed_pipeline = [&](const KernelEntry& entry) -> std::uint32_t {
    const std::uint32_t tg =
        choose_threads_per_group(entry, facts->hidden_size, device);
    return add_pipeline(PipelineSpec{
        .pipeline_id = 0,
        .pipeline_key = {},
        .entry_point = std::string(entry.entry_point),
        .input_dim = facts->hidden_size,
        .output_dim = 0,
        .threads_per_group = tg,
        .has_linear_constants = false,
        .output_f32 = false,
        .round_gate_up_bf16 = false,
        .use_row_indices = false,
        .required_threadgroup_memory_bytes =
            entry.required_threadgroup_memory_bytes,
        .multiple_of_execution_width = (tg % 32U) == 0U,
    });
  };

  auto add_linear_pipeline = [&](const KernelEntry& entry, std::uint32_t k_dim,
                                 std::uint32_t n_dim, Encoding out_enc,
                                 bool round_gu_bf16,
                                 bool row_indices) -> std::uint32_t {
    const std::uint32_t tg = choose_threads_per_group(entry, k_dim, device);
    return add_pipeline(PipelineSpec{
        .pipeline_id = 0,
        .pipeline_key = {},
        .entry_point = std::string(entry.entry_point),
        .input_dim = k_dim,
        .output_dim = n_dim,
        .threads_per_group = tg,
        .has_linear_constants = true,
        .output_f32 = (out_enc == Encoding::kF32),
        .round_gate_up_bf16 = round_gu_bf16,
        .use_row_indices = row_indices,
        .required_threadgroup_memory_bytes =
            entry.required_threadgroup_memory_bytes,
        .multiple_of_execution_width = (tg % 32U) == 0U,
    });
  };

  // Resolve embedding + norm0 mode when the workload includes them.
  const bool has_embed_norm = workload_produces_embed_norm(config.workload);
  bool use_fused_embed_norm = false;
  const KernelEntry* embed_fused = nullptr;
  const KernelEntry* embed_gather = nullptr;
  const KernelEntry* embed_rmsnorm = nullptr;
  if (has_embed_norm) {
    embed_fused = find_matching_kernel(
        {KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm,
         facts->embed_encoding, Encoding::kBF16, facts->hidden_size},
        device);
    embed_gather = find_matching_kernel(
        {KernelOpPattern::kTokenEmbeddingGather, facts->embed_encoding,
         Encoding::kBF16, facts->hidden_size},
        device);
    embed_rmsnorm = find_matching_kernel(
        {KernelOpPattern::kPreAttentionRmsNorm, facts->norm_encoding,
         Encoding::kBF16, facts->hidden_size},
        device);
    switch (options.selection_mode) {
      case KernelSelectionMode::kDefault:
        if (embed_fused != nullptr) {
          use_fused_embed_norm = true;
        } else if (embed_gather != nullptr && embed_rmsnorm != nullptr) {
          use_fused_embed_norm = false;
        } else {
          return internal::fail(
              kStage, ErrorCode::kUnsupported,
              "no compatible Metal 4 kernel covers BF16 hidden_size=" +
                  std::to_string(facts->hidden_size));
        }
        break;
      case KernelSelectionMode::kFused:
        if (embed_fused == nullptr) {
          return internal::fail(
              kStage, ErrorCode::kUnsupported,
              "fused Metal 4 embedding+RMSNorm kernel does not cover "
              "hidden_size=" +
                  std::to_string(facts->hidden_size));
        }
        use_fused_embed_norm = true;
        break;
      case KernelSelectionMode::kStandalone:
        if (embed_gather == nullptr || embed_rmsnorm == nullptr) {
          return internal::fail(
              kStage, ErrorCode::kUnsupported,
              "standalone Metal 4 embedding/RMSNorm kernels do not cover "
              "hidden_size=" +
                  std::to_string(facts->hidden_size));
        }
        use_fused_embed_norm = false;
        break;
    }
    program.resolved_mode = use_fused_embed_norm
                                ? KernelSelectionMode::kFused
                                : KernelSelectionMode::kStandalone;
  } else {
    const bool is_fused_sw =
        config.workload == SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu ||
        config.workload == SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown;
    program.resolved_mode = is_fused_sw ? KernelSelectionMode::kFused
                                        : KernelSelectionMode::kStandalone;
  }

  // Determine output shapes, external input dimension, and dispatch count.
  const std::uint32_t qkv_dim = facts->q_dim + facts->k_dim + facts->v_dim;
  const std::uint32_t gu_dim = facts->ffn_dim * 2U;

  std::uint32_t primary_cols = 0;
  Encoding primary_enc = Encoding::kBF16;
  std::uint32_t secondary_cols = 0;
  Encoding secondary_enc = Encoding::kBF16;
  std::uint32_t ext_dim = 0;
  bool needs_secondary = false;
  std::string primary_name;
  std::string secondary_name;

  switch (config.workload) {
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      break;
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      primary_cols = qkv_dim;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_qkv";
      break;
    case SegmentWorkloadKind::kQwen3Layer0Qkv:
      ext_dim = facts->hidden_size;
      primary_cols = qkv_dim;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_qkv";
      break;
    case SegmentWorkloadKind::kQwen3Layer0AttentionOutput:
      ext_dim = facts->q_dim;
      primary_cols = facts->hidden_size;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_attn_out";
      break;
    case SegmentWorkloadKind::kQwen3Layer0GateUp:
      ext_dim = facts->hidden_size;
      primary_cols = gu_dim;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_gate_up";
      break;
    case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu:
      ext_dim = facts->hidden_size;
      secondary_cols = gu_dim;
      secondary_enc = Encoding::kBF16;
      secondary_name = "layer0_gate_up_tmp";
      needs_secondary = true;
      primary_cols = facts->ffn_dim;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_swiglu_out";
      break;
    case SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu:
      ext_dim = facts->hidden_size;
      primary_cols = facts->ffn_dim;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_swiglu_out";
      break;
    case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown:
      ext_dim = facts->hidden_size;
      secondary_cols = facts->ffn_dim;
      secondary_enc = Encoding::kBF16;
      secondary_name = "layer0_swiglu_mid";
      needs_secondary = true;
      primary_cols = facts->hidden_size;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_down_out";
      break;
    case SegmentWorkloadKind::kQwen3Layer0Down:
      ext_dim = facts->ffn_dim;
      primary_cols = facts->hidden_size;
      primary_enc = Encoding::kBF16;
      primary_name = "layer0_down_out";
      break;
    case SegmentWorkloadKind::kQwen3TiedVocabulary:
      ext_dim = config.use_handoff_leases ? 0U : facts->hidden_size;
      primary_cols = facts->vocab_size;
      primary_enc = Encoding::kF32;
      primary_name = "vocab_logits";
      break;
    case SegmentWorkloadKind::kNone:
    case SegmentWorkloadKind::kLayerAttention:
    case SegmentWorkloadKind::kEmbeddingToLayerAttention:
      return internal::fail(kStage, ErrorCode::kUnsupported,
                            "no Metal 4 segment workload selected");
  }

  program.external_input_dim = ext_dim;
  program.primary_output_cols = primary_cols;
  program.primary_output_encoding = primary_enc;
  program.secondary_output_cols = secondary_cols;
  program.secondary_output_encoding = secondary_enc;

  // Build logical linear dispatch helper (populates row-range table and
  // pipelines once during configuration).
  struct LinearStepBuild {
    ProjectionRole role = ProjectionRole::kQkv;
    std::uint32_t k_dim = 0;
    std::uint32_t n_dim = 0;
    Encoding out_enc = Encoding::kBF16;
    bool fused_swiglu = false;
    bool round_gu_bf16 = true;
    bool allow_row_indices = false;
    std::vector<std::uint32_t> weight_bindings;
    std::vector<std::uint32_t> source_ops;
    StepBufferSlot input_slot = StepBufferSlot::kNone;
    StepBufferSlot output_slot = StepBufferSlot::kNone;
  };

  auto build_linear_step =
      [&](const LinearStepBuild& b, std::uint32_t dispatch_idx,
          std::vector<std::uint32_t> reads,
          std::vector<std::uint32_t> writes) -> Result<DispatchStepSpec> {
    auto selected = select_linear_row_ranges(
        b.role, b.k_dim, b.n_dim, max_tokens, b.out_enc, b.allow_row_indices,
        device, config.linear_variant);
    if (!selected) {
      return std::unexpected(selected.error());
    }
    DispatchStepSpec step;
    step.dispatch_index = dispatch_idx;
    step.kind = DispatchStepKind::kDenseLinear;
    step.source_op_ids = b.source_ops;
    step.read_buffer_ids = std::move(reads);
    step.write_buffer_ids = std::move(writes);
    step.projection_role = b.role;
    step.input_dim = b.k_dim;
    step.output_dim = b.n_dim;
    step.output_encoding = b.out_enc;
    step.fused_swiglu = b.fused_swiglu;
    step.round_gate_up_bf16 = b.round_gu_bf16;
    step.supports_row_indices = b.allow_row_indices;
    step.weight_binding_indices = b.weight_bindings;
    step.input_slot = b.input_slot;
    step.output_slot = b.output_slot;
    step.row_ranges.reserve(selected->size());

    bool needs_gather_for_to = false;
    for (const SelectedLinearRange& sr : *selected) {
      const std::uint32_t pid =
          add_linear_pipeline(*sr.kernel, b.k_dim, b.n_dim, b.out_enc,
                              b.round_gu_bf16, sr.uses_row_indices);
      step.row_ranges.push_back(RowRangeVariant{
          .min_rows = sr.min_rows,
          .max_rows = sr.max_rows,
          .pipeline_id = pid,
          .tile_m = sr.kernel->tile_m,
          .tile_n = sr.kernel->tile_n,
          .threads_per_group = program.pipelines[pid].threads_per_group,
          .uses_tensor_ops = sr.kernel->uses_tensor_ops,
          .uses_row_indices = sr.uses_row_indices,
      });
      if (b.allow_row_indices && sr.kernel->uses_tensor_ops) {
        needs_gather_for_to = true;
      }
    }
    step.pipeline_id = step.row_ranges.front().pipeline_id;
    step.threads_per_group = step.row_ranges.front().threads_per_group;
    if (needs_gather_for_to) {
      const KernelEntry* gather_k =
          find_matching_kernel({KernelOpPattern::kGatherRows, Encoding::kBF16,
                                Encoding::kBF16, b.k_dim},
                               device);
      if (gather_k == nullptr) {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "missing gather_rows_bf16 kernel for row-indexed TensorOps");
      }
      step.gather_pipeline_id = add_linear_pipeline(
          *gather_k, b.k_dim, b.k_dim, Encoding::kBF16, false, true);
    }
    return step;
  };

  // Compute total physical dispatch count first so buffer lifetimes are exact.
  std::int32_t final_dispatch = 0;
  switch (config.workload) {
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      final_dispatch = use_fused_embed_norm ? 0 : 1;
      break;
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      final_dispatch = use_fused_embed_norm ? 1 : 2;
      break;
    case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu:
    case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown:
      final_dispatch = 1;
      break;
    default:
      final_dispatch = 0;
      break;
  }

  std::uint32_t next_buf_id = 1;

  // Declare per-in-flight output buffers (`role = kOutputHandoff`).
  if (has_embed_norm) {
    auto out_bytes = checked_tensor_bytes(max_tokens, facts->hidden_size,
                                          Encoding::kBF16, false);
    if (!out_bytes) {
      return std::unexpected(out_bytes.error());
    }
    program.residual_buffer_ids.reserve(max_in_flight);
    program.norm_out_buffer_ids.reserve(max_in_flight);
    for (std::uint32_t p = 0; p < max_in_flight; ++p) {
      const std::uint32_t res_id = next_buf_id++;
      const std::uint32_t norm_id = next_buf_id++;
      program.residual_buffer_ids.push_back(res_id);
      program.norm_out_buffer_ids.push_back(norm_id);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = res_id,
          .name = max_in_flight == 1
                      ? "residual_hidden"
                      : ("residual_hidden_slot_" + std::to_string(p)),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *out_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .whole_buffer_required = false,
          .cpu_visible = outputs_cpu_visible,
          .is_live_output = true,
      });
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = norm_id,
          .name = max_in_flight == 1
                      ? "layer0_input_norm"
                      : ("layer0_input_norm_slot_" + std::to_string(p)),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *out_bytes,
          .alignment = 256,
          .first_dispatch = use_fused_embed_norm ? 0 : 1,
          .last_dispatch = final_dispatch,
          .whole_buffer_required = false,
          .cpu_visible = outputs_cpu_visible,
          .is_live_output = true,
      });
    }
  }

  if (primary_cols > 0) {
    auto pri_bytes = checked_tensor_bytes(max_tokens, primary_cols, primary_enc,
                                          min_backing);
    if (!pri_bytes) {
      return std::unexpected(pri_bytes.error());
    }
    program.primary_out_buffer_ids.reserve(max_in_flight);
    for (std::uint32_t p = 0; p < max_in_flight; ++p) {
      const std::uint32_t pid = next_buf_id++;
      program.primary_out_buffer_ids.push_back(pid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = pid,
          .name = max_in_flight == 1
                      ? primary_name
                      : (primary_name + "_slot_" + std::to_string(p)),
          .phase = work_phase,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *pri_bytes,
          .alignment = min_backing ? 16ULL : 256ULL,
          .first_dispatch = final_dispatch,
          .last_dispatch = final_dispatch,
          .whole_buffer_required = min_backing,
          .cpu_visible = outputs_cpu_visible,
          .is_live_output = true,
      });
    }
  }

  if (needs_secondary) {
    auto sec_bytes =
        checked_tensor_bytes(max_tokens, secondary_cols, secondary_enc, false);
    if (!sec_bytes) {
      return std::unexpected(sec_bytes.error());
    }
    program.secondary_out_buffer_ids.reserve(max_in_flight);
    for (std::uint32_t p = 0; p < max_in_flight; ++p) {
      const std::uint32_t sid = next_buf_id++;
      program.secondary_out_buffer_ids.push_back(sid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = sid,
          .name = max_in_flight == 1
                      ? secondary_name
                      : (secondary_name + "_slot_" + std::to_string(p)),
          .phase = runtime::ExecutionPhase::kPrefill,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = p,
          .size_bytes = *sec_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .whole_buffer_required = false,
          .cpu_visible = outputs_cpu_visible,
          .is_live_output = outputs_cpu_visible,
      });
    }
  }

  // Optional budgeted external activation buffer for isolated boundary
  // workloads (`role = kGeneral`, populated once at executor creation).
  if (uses_external_x) {
    auto ext_bytes =
        checked_tensor_bytes(ext_rows, ext_dim, Encoding::kBF16, min_backing);
    if (!ext_bytes) {
      return std::unexpected(ext_bytes.error());
    }
    const std::uint32_t ext_id = next_buf_id++;
    program.external_input_buffer_id = ext_id;
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = ext_id,
        .name = "external_input_x",
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kGeneral,
        .slot_index = 0,
        .size_bytes = *ext_bytes,
        .alignment = min_backing ? 16ULL : 256ULL,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .whole_buffer_required = min_backing,
        .cpu_visible = true,
        .is_live_output = false,
    });
  }

  // Planned per-turn final hidden row handoff slots for scheduler-shaped
  // `kProjectAndSample` vocabulary projection (disjoint from projection outputs
  // and staging so concurrent turns retain distinct final hidden rows through
  // projection completion).
  if (config.use_handoff_leases) {
    auto row_bytes =
        checked_tensor_bytes(1U, facts->hidden_size, Encoding::kBF16, false);
    if (!row_bytes) {
      return std::unexpected(row_bytes.error());
    }
    program.handoff_input_buffer_ids.reserve(max_tokens);
    for (std::uint32_t h = 0; h < max_tokens; ++h) {
      const std::uint32_t hid = next_buf_id++;
      program.handoff_input_buffer_ids.push_back(hid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = hid,
          .name = "final_row_handoff_slot_" + std::to_string(h),
          .phase = runtime::ExecutionPhase::kHandoff,
          .role = runtime::ScratchBufferRole::kOutputHandoff,
          .slot_index = h,
          .size_bytes = *row_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .whole_buffer_required = false,
          .cpu_visible = true,
          .is_live_output = false,
      });
    }
  }

  // Per-command-slot shared parameter and token/row-index staging buffers.
  const auto token_raw_bytes =
      internal::checked_mul(static_cast<std::uint64_t>(max_tokens),
                            static_cast<std::uint64_t>(sizeof(std::uint32_t)));
  const auto aligned_token_bytes =
      token_raw_bytes
          ? internal::align_up(
                std::max<std::uint64_t>(256ULL, *token_raw_bytes), 256ULL)
          : std::nullopt;
  if (!aligned_token_bytes) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "token staging buffer size overflow");
  }
  program.params_buffer_ids.reserve(command_slots);
  program.token_ids_buffer_ids.reserve(command_slots);
  for (std::uint32_t s = 0; s < command_slots; ++s) {
    const std::uint32_t params_id = next_buf_id++;
    const std::uint32_t toks_id = next_buf_id++;
    program.params_buffer_ids.push_back(params_id);
    program.token_ids_buffer_ids.push_back(toks_id);
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = params_id,
        .name = "dispatch_params_slot_" + std::to_string(s),
        .phase = work_phase,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = kCommandSlotParamsBytes,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .whole_buffer_required = false,
        .cpu_visible = true,
        .is_live_output = false,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = toks_id,
        .name = "token_ids_slot_" + std::to_string(s),
        .phase = work_phase,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = *aligned_token_bytes,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .whole_buffer_required = false,
        .cpu_visible = true,
        .is_live_output = false,
    });
  }

  // Construct ordered physical dispatch steps for the workload.
  std::uint32_t next_disp = 0;
  if (has_embed_norm) {
    const std::uint32_t res0 = program.residual_buffer_ids[0];
    const std::uint32_t norm0 = program.norm_out_buffer_ids[0];
    if (use_fused_embed_norm) {
      const std::uint32_t pid = add_embed_pipeline(*embed_fused);
      DispatchStepSpec step;
      step.dispatch_index = next_disp++;
      step.kind = DispatchStepKind::kFusedEmbeddingRmsNorm;
      step.pipeline_id = pid;
      step.source_op_ids = {facts->embed_op_id, facts->norm0_op_id};
      step.write_buffer_ids = {res0, norm0};
      step.threads_per_group = program.pipelines[pid].threads_per_group;
      step.barrier_before = false;
      program.dispatches.push_back(std::move(step));
    } else {
      const std::uint32_t gather_pid = add_embed_pipeline(*embed_gather);
      const std::uint32_t norm_pid = add_embed_pipeline(*embed_rmsnorm);
      DispatchStepSpec g_step;
      g_step.dispatch_index = next_disp++;
      g_step.kind = DispatchStepKind::kEmbeddingGather;
      g_step.pipeline_id = gather_pid;
      g_step.source_op_ids = {facts->embed_op_id};
      g_step.write_buffer_ids = {res0};
      g_step.threads_per_group =
          program.pipelines[gather_pid].threads_per_group;
      g_step.barrier_before = false;
      program.dispatches.push_back(std::move(g_step));

      DispatchStepSpec n_step;
      n_step.dispatch_index = next_disp++;
      n_step.kind = DispatchStepKind::kRmsNorm;
      n_step.pipeline_id = norm_pid;
      n_step.source_op_ids = {facts->norm0_op_id};
      n_step.read_buffer_ids = {res0};
      n_step.write_buffer_ids = {norm0};
      n_step.threads_per_group = program.pipelines[norm_pid].threads_per_group;
      n_step.barrier_before = false;
      program.dispatches.push_back(std::move(n_step));
    }
  }

  const std::uint32_t pri0 = program.primary_out_buffer_ids.empty()
                                 ? 0U
                                 : program.primary_out_buffer_ids[0];
  const std::uint32_t sec0 = program.secondary_out_buffer_ids.empty()
                                 ? 0U
                                 : program.secondary_out_buffer_ids[0];

  switch (config.workload) {
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      break;
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv: {
      const std::uint32_t norm0 = program.norm_out_buffer_ids[0];
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kQkv,
              .k_dim = facts->hidden_size,
              .n_dim = qkv_dim,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = false,
              .weight_bindings = {facts->q_binding_index,
                                  facts->k_binding_index,
                                  facts->v_binding_index},
              .source_ops = {facts->attn0_op_id},
              .input_slot = StepBufferSlot::kNormOut,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {norm0}, {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0Qkv: {
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kQkv,
              .k_dim = facts->hidden_size,
              .n_dim = qkv_dim,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->q_binding_index,
                                  facts->k_binding_index,
                                  facts->v_binding_index},
              .source_ops = {facts->attn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0AttentionOutput: {
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kAttentionOutput,
              .k_dim = facts->q_dim,
              .n_dim = facts->hidden_size,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->o_binding_index},
              .source_ops = {facts->attn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0GateUp: {
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kGateUp,
              .k_dim = facts->hidden_size,
              .n_dim = gu_dim,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->gate_binding_index,
                                  facts->up_binding_index},
              .source_ops = {facts->ffn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu: {
      auto gu_step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kGateUp,
              .k_dim = facts->hidden_size,
              .n_dim = gu_dim,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = true,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->gate_binding_index,
                                  facts->up_binding_index},
              .source_ops = {facts->ffn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kSecondaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {sec0});
      if (!gu_step) {
        return std::unexpected(gu_step.error());
      }
      program.dispatches.push_back(std::move(*gu_step));

      const KernelEntry* act_k = find_matching_kernel(
          {KernelOpPattern::kSwiGluActivation, Encoding::kBF16, Encoding::kBF16,
           facts->ffn_dim},
          device);
      if (act_k == nullptr) {
        return internal::fail(kStage, ErrorCode::kUnsupported,
                              "missing swiglu_bf16_act kernel");
      }
      const std::uint32_t act_pid = add_linear_pipeline(
          *act_k, gu_dim, facts->ffn_dim, Encoding::kBF16, true, false);
      program.dispatches.push_back(DispatchStepSpec{
          .dispatch_index = next_disp++,
          .kind = DispatchStepKind::kSwiGluActivation,
          .pipeline_id = act_pid,
          .source_op_ids = {facts->ffn0_op_id},
          .read_buffer_ids = {sec0},
          .write_buffer_ids = {pri0},
          .threads_per_group = program.pipelines[act_pid].threads_per_group,
          .barrier_before = false,
          .projection_role = ProjectionRole::kGateUpSwiGlu,
          .input_dim = gu_dim,
          .output_dim = facts->ffn_dim,
          .output_encoding = Encoding::kBF16,
          .fused_swiglu = false,
          .round_gate_up_bf16 = true,
          .supports_row_indices = false,
          .weight_binding_indices = {},
          .input_slot = StepBufferSlot::kSecondaryOut,
          .output_slot = StepBufferSlot::kPrimaryOut,
          .row_ranges = {},
          .gather_pipeline_id = UINT32_MAX,
      });
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu: {
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kGateUpSwiGlu,
              .k_dim = facts->hidden_size,
              .n_dim = facts->ffn_dim,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = true,
              .round_gu_bf16 = true,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->gate_binding_index,
                                  facts->up_binding_index},
              .source_ops = {facts->ffn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown: {
      auto sw_step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kGateUpSwiGlu,
              .k_dim = facts->hidden_size,
              .n_dim = facts->ffn_dim,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = true,
              .round_gu_bf16 = true,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->gate_binding_index,
                                  facts->up_binding_index},
              .source_ops = {facts->ffn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kSecondaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {sec0});
      if (!sw_step) {
        return std::unexpected(sw_step.error());
      }
      program.dispatches.push_back(std::move(*sw_step));

      auto down_step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kDown,
              .k_dim = facts->ffn_dim,
              .n_dim = facts->hidden_size,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = false,
              .weight_bindings = {facts->down_binding_index},
              .source_ops = {facts->ffn0_op_id},
              .input_slot = StepBufferSlot::kSecondaryOut,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {sec0}, {pri0});
      if (!down_step) {
        return std::unexpected(down_step.error());
      }
      program.dispatches.push_back(std::move(*down_step));
      break;
    }
    case SegmentWorkloadKind::kQwen3Layer0Down: {
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kDown,
              .k_dim = facts->ffn_dim,
              .n_dim = facts->hidden_size,
              .out_enc = Encoding::kBF16,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->down_binding_index},
              .source_ops = {facts->ffn0_op_id},
              .input_slot = StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, {program.external_input_buffer_id}, {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kQwen3TiedVocabulary: {
      std::vector<std::uint32_t> read_ids;
      if (config.use_handoff_leases) {
        read_ids = program.handoff_input_buffer_ids;
      } else {
        read_ids = {program.external_input_buffer_id};
      }
      auto step = build_linear_step(
          LinearStepBuild{
              .role = ProjectionRole::kVocabulary,
              .k_dim = facts->hidden_size,
              .n_dim = facts->vocab_size,
              .out_enc = Encoding::kF32,
              .fused_swiglu = false,
              .round_gu_bf16 = false,
              .allow_row_indices = config.use_row_indices,
              .weight_bindings = {facts->output_head_binding_index},
              .source_ops = {facts->output_head_op_id},
              .input_slot = config.use_handoff_leases
                                ? StepBufferSlot::kGatheredInput
                                : StepBufferSlot::kExternalInput,
              .output_slot = StepBufferSlot::kPrimaryOut,
          },
          next_disp++, std::move(read_ids), {pri0});
      if (!step) {
        return std::unexpected(step.error());
      }
      program.dispatches.push_back(std::move(*step));
      break;
    }
    case SegmentWorkloadKind::kNone:
    case SegmentWorkloadKind::kLayerAttention:
    case SegmentWorkloadKind::kEmbeddingToLayerAttention:
      break;
  }

  // If any dispatch needs gathered compact rows (for row-indexed TensorOps or
  // multi-turn handoff compaction), allocate per-command-slot Metal-private
  // gathered input scratch ahead of time.
  bool any_gather = false;
  for (const DispatchStepSpec& d : program.dispatches) {
    if (d.gather_pipeline_id != UINT32_MAX) {
      any_gather = true;
      break;
    }
  }
  const bool needs_handoff_gather =
      config.use_handoff_leases && max_tokens > 1U;
  const std::uint32_t gather_dim =
      config.use_handoff_leases ? facts->hidden_size : ext_dim;
  if ((any_gather || needs_handoff_gather) && gather_dim > 0) {
    auto g_bytes =
        checked_tensor_bytes(max_tokens, gather_dim, Encoding::kBF16, false);
    if (!g_bytes) {
      return std::unexpected(g_bytes.error());
    }
    program.gathered_input_buffer_ids.reserve(command_slots);
    for (std::uint32_t s = 0; s < command_slots; ++s) {
      const std::uint32_t gid = next_buf_id++;
      program.gathered_input_buffer_ids.push_back(gid);
      program.buffers.push_back(ProgramBufferSpec{
          .buffer_id = gid,
          .name = "gathered_input_slot_" + std::to_string(s),
          .phase = work_phase,
          .role = runtime::ScratchBufferRole::kStaging,
          .slot_index = s,
          .size_bytes = *g_bytes,
          .alignment = 256,
          .first_dispatch = 0,
          .last_dispatch = final_dispatch,
          .whole_buffer_required = false,
          .cpu_visible = false,
          .is_live_output = false,
      });
    }
  }

  program.archive_key = compute_archive_key(program, device);
  program.archive_relpath =
      "metal_archives/" + program.archive_key + "/pipelines.mtlarc";
  return program;
}

Result<MetalDispatchProgram> finalize_dispatch_program_layout(
    MetalDispatchProgram program, const runtime::DeviceCapabilities& device,
    const runtime::ScratchLayoutPlan& scratch_layout) {
  std::map<std::uint32_t, ProgramBufferSpec*> buf_by_id;
  for (ProgramBufferSpec& b : program.buffers) {
    buf_by_id[b.buffer_id] = &b;
  }
  std::size_t matched_placements = 0;
  for (const runtime::ScratchPlacement& p : scratch_layout.placements) {
    if (const auto it = buf_by_id.find(p.buffer_id); it != buf_by_id.end()) {
      it->second->arena_id = p.arena_id;
      it->second->offset = p.offset;
      ++matched_placements;
    }
  }
  if (matched_placements != program.buffers.size()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "ScratchLayoutPlan is missing one or more Metal dispatch program "
        "buffers");
  }

  // Derive inter-dispatch barriers strictly from overlapping final physical
  // byte ranges between preceding writes and subsequent reads/writes.
  for (std::size_t i = 1; i < program.dispatches.size(); ++i) {
    DispatchStepSpec& cur = program.dispatches[i];
    bool needs_barrier = false;
    for (std::size_t prev_i = 0; prev_i < i && !needs_barrier; ++prev_i) {
      const DispatchStepSpec& prev = program.dispatches[prev_i];
      for (const std::uint32_t w_id : prev.write_buffer_ids) {
        const ProgramBufferSpec& w_buf = *buf_by_id.at(w_id);
        for (const std::uint32_t r_id : cur.read_buffer_ids) {
          if (physical_ranges_overlap(w_buf, *buf_by_id.at(r_id))) {
            needs_barrier = true;
            break;
          }
        }
        for (const std::uint32_t cw_id : cur.write_buffer_ids) {
          if (physical_ranges_overlap(w_buf, *buf_by_id.at(cw_id))) {
            needs_barrier = true;
            break;
          }
        }
        if (needs_barrier) {
          break;
        }
      }
      for (const std::uint32_t r_id : prev.read_buffer_ids) {
        const ProgramBufferSpec& r_buf = *buf_by_id.at(r_id);
        for (const std::uint32_t cw_id : cur.write_buffer_ids) {
          if (physical_ranges_overlap(r_buf, *buf_by_id.at(cw_id))) {
            needs_barrier = true;
            break;
          }
        }
        if (needs_barrier) {
          break;
        }
      }
    }
    cur.barrier_before = needs_barrier;
  }

  program.program_key = compute_program_key(program, device);
  return program;
}

Result<void> validate_persisted_dispatch_program(
    const MetalDispatchProgram& persisted, const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape,
    const runtime::ScratchLayoutPlan& scratch_layout,
    const SegmentConfigOptions& config) {
  const MetalExecutionOptions& options = config.base;
  if (options.max_in_flight_submissions == 0) {
    return internal::fail(kStage, ErrorCode::kInvalidArgument,
                          "MetalExecutionOptions::max_in_flight_submissions "
                          "must be at least 1");
  }
  const std::uint32_t expected_in_flight = options.max_in_flight_submissions;
  const std::uint32_t expected_slots =
      options.command_slots == 0
          ? std::max<std::uint32_t>(2U, expected_in_flight)
          : options.command_slots;
  const std::uint32_t expected_max_tokens =
      std::max<std::uint32_t>(1U, shape.max_batch_tokens);

  if (persisted.format_version != kDispatchProgramFormatVersion ||
      persisted.binding_abi_version != kBindingAbiVersion ||
      persisted.shader_library_sha256 != embedded_metallib_sha256() ||
      persisted.segment_mode != config.segment_mode ||
      persisted.workload != config.workload ||
      persisted.linear_variant != config.linear_variant ||
      persisted.use_row_indices != config.use_row_indices ||
      persisted.use_handoff_leases != config.use_handoff_leases ||
      persisted.minimal_legal_backing != config.minimal_legal_backing) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "persisted Metal dispatch program version, ABI, "
                          "workload, or shader digest mismatch");
  }

  if (workload_is_attention(config.workload)) {
    auto facts = validate_attention_layer_model(model, &device, config);
    if (!facts) {
      return std::unexpected(facts.error());
    }
    const AttentionProgramMeta& a = persisted.attention;
    if (!a.enabled || a.layer_index != facts->layer_index ||
        a.num_q_heads != facts->num_q_heads ||
        a.num_kv_heads != facts->num_kv_heads ||
        a.head_dim != facts->head_dim || a.rope_dim != facts->rope_dim ||
        a.rope_freq_dim != facts->rope_freq_dim ||
        a.q_norm_kind != facts->q_norm_kind ||
        a.k_norm_kind != facts->k_norm_kind ||
        a.v_norm_kind != facts->v_norm_kind ||
        std::bit_cast<std::uint32_t>(a.attention_scale) !=
            std::bit_cast<std::uint32_t>(facts->attention_scale) ||
        std::bit_cast<std::uint32_t>(a.rope_theta) !=
            std::bit_cast<std::uint32_t>(facts->rope_theta) ||
        a.sliding_window != facts->sliding_window ||
        a.kv_encoding != options.kv_cache_encoding ||
        a.kv_access != options.kv_cache_access ||
        a.value_reuses_key_projection != facts->value_reuses_key_projection ||
        a.is_kv_producer != facts->is_kv_producer ||
        a.kv_owner_id != facts->kv_owner_id ||
        a.max_sequences != std::max<std::uint32_t>(1U, shape.max_sequences) ||
        a.max_decode_tokens !=
            std::max<std::uint32_t>(
                1U, std::min(a.max_sequences, expected_max_tokens)) ||
        a.max_context_tokens != shape.max_context_tokens ||
        a.decode_mode != options.attention_decode_mode ||
        a.decode_primary_out_buffer_ids.size() != expected_in_flight ||
        a.decode_params_buffer_ids.size() != expected_slots ||
        a.decode_token_ids_buffer_ids.size() != expected_slots ||
        a.decode_attn_meta_buffer_ids.size() != expected_slots ||
        persisted.hidden_size != facts->hidden_size ||
        persisted.max_batch_tokens != expected_max_tokens ||
        persisted.max_in_flight_submissions != expected_in_flight ||
        persisted.command_slots != expected_slots) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "persisted Metal attention dispatch program does not match model, "
          "shape, cache encoding, or decode mode");
    }
    if (options.selection_mode == KernelSelectionMode::kFused &&
        persisted.resolved_mode != KernelSelectionMode::kFused) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "persisted Metal attention program preparation mode mismatch");
    }
    if (options.selection_mode == KernelSelectionMode::kStandalone &&
        persisted.resolved_mode != KernelSelectionMode::kStandalone) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "persisted Metal attention program preparation mode mismatch");
    }
    const std::size_t p_cnt = persisted.pipelines.size();
    const bool prep_ok =
        a.prep_fused_pipeline_id != UINT32_MAX
            ? (a.prep_fused_pipeline_id < p_cnt)
            : (a.prep_norm_pipeline_id < p_cnt &&
               (a.rope_dim == 0U || a.prep_rope_pipeline_id < p_cnt) &&
               (!a.is_kv_producer || a.prep_kv_write_pipeline_id < p_cnt));
    if (a.cow_copy_pipeline_id >= p_cnt || !prep_ok ||
        a.prefill_pipeline_id >= p_cnt ||
        a.decode_single_pipeline_id >= p_cnt ||
        (a.decode_split_pipeline_id != UINT32_MAX &&
         a.decode_split_pipeline_id >= p_cnt) ||
        (a.decode_merge_pipeline_id != UINT32_MAX &&
         a.decode_merge_pipeline_id >= p_cnt)) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "persisted Metal attention dispatch program references invalid "
          "pipeline ID");
    }
  } else {
    auto facts = validate_qwen3_segment_model(model, &device, config);
    if (!facts) {
      return std::unexpected(facts.error());
    }
    if (persisted.use_handoff_leases &&
        persisted.handoff_input_buffer_ids.size() != expected_max_tokens) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "persisted Metal dispatch program handoff slot count mismatch");
    }
    if (workload_produces_embed_norm(config.workload)) {
      if (options.selection_mode == KernelSelectionMode::kFused &&
          persisted.resolved_mode != KernelSelectionMode::kFused) {
        return internal::fail(kStage, ErrorCode::kInconsistent,
                              "persisted Metal dispatch program mode mismatch");
      }
      if (options.selection_mode == KernelSelectionMode::kStandalone &&
          persisted.resolved_mode != KernelSelectionMode::kStandalone) {
        return internal::fail(kStage, ErrorCode::kInconsistent,
                              "persisted Metal dispatch program mode mismatch");
      }
    }
    if (persisted.hidden_size != facts->hidden_size ||
        persisted.vocab_size != facts->vocab_size ||
        persisted.max_batch_tokens != expected_max_tokens ||
        persisted.max_in_flight_submissions != expected_in_flight ||
        persisted.command_slots != expected_slots ||
        std::bit_cast<std::uint32_t>(persisted.epsilon) !=
            std::bit_cast<std::uint32_t>(facts->epsilon) ||
        persisted.embed_binding_index != facts->embed_binding_index ||
        persisted.norm_binding_index != facts->norm_binding_index) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted Metal dispatch program model, shape, or "
                            "concurrency mismatch");
    }
  }

  // Validate pipelines, row-range coverage, and keys WITHOUT re-selecting.
  if (persisted.pipelines.empty() || persisted.dispatches.empty()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "persisted Metal dispatch program has empty "
                          "pipelines or dispatches");
  }
  for (std::size_t i = 0; i < persisted.pipelines.size(); ++i) {
    const PipelineSpec& p = persisted.pipelines[i];
    if (p.pipeline_id != i ||
        p.pipeline_key !=
            compute_pipeline_key(p, persisted.shader_library_sha256, device)) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted Metal pipeline key mismatch");
    }
  }
  const std::string expected_archive_key =
      compute_archive_key(persisted, device);
  if (persisted.archive_key != expected_archive_key ||
      persisted.archive_relpath !=
          ("metal_archives/" + expected_archive_key + "/pipelines.mtlarc") ||
      persisted.program_key != compute_program_key(persisted, device)) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "persisted Metal dispatch program key mismatch");
  }

  for (const DispatchStepSpec& d : persisted.dispatches) {
    if (d.pipeline_id >= persisted.pipelines.size()) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted dispatch references invalid pipeline");
    }
    if (d.gather_pipeline_id != UINT32_MAX &&
        d.gather_pipeline_id >= persisted.pipelines.size()) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted dispatch references invalid gather "
                            "pipeline");
    }
    if (d.kind == DispatchStepKind::kDenseLinear) {
      if (d.row_ranges.empty() || d.row_ranges.front().min_rows != 1U ||
          d.row_ranges.back().max_rows != persisted.max_batch_tokens) {
        return internal::fail(kStage, ErrorCode::kInconsistent,
                              "persisted linear row ranges do not cover "
                              "[1, max_batch_tokens]");
      }
      for (std::size_t i = 0; i < d.row_ranges.size(); ++i) {
        const RowRangeVariant& rr = d.row_ranges[i];
        if (rr.pipeline_id >= persisted.pipelines.size() ||
            rr.min_rows > rr.max_rows ||
            (i > 0 && rr.min_rows != d.row_ranges[i - 1].max_rows + 1U)) {
          return internal::fail(kStage, ErrorCode::kInconsistent,
                                "persisted linear row range invalid");
        }
      }
      for (const std::uint32_t wb : d.weight_binding_indices) {
        if (wb >= model.bindings.size()) {
          return internal::fail(kStage, ErrorCode::kInconsistent,
                                "persisted linear weight binding out of range");
        }
      }
    }
  }

  // Verify every buffer placement matches `scratch_layout` and check barriers.
  std::map<std::uint32_t, const ProgramBufferSpec*> buf_by_id;
  for (const ProgramBufferSpec& b : persisted.buffers) {
    buf_by_id[b.buffer_id] = &b;
  }
  std::size_t matched = 0;
  for (const runtime::ScratchPlacement& p : scratch_layout.placements) {
    if (const auto it = buf_by_id.find(p.buffer_id); it != buf_by_id.end()) {
      if (it->second->arena_id != p.arena_id ||
          it->second->offset != p.offset ||
          it->second->size_bytes != p.size_bytes) {
        return internal::fail(kStage, ErrorCode::kInconsistent,
                              "persisted Metal buffer placement does not match "
                              "reconciled ScratchLayoutPlan");
      }
      ++matched;
    }
  }
  if (matched != persisted.buffers.size()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "ScratchLayoutPlan missing persisted Metal buffer");
  }

  for (std::size_t i = 1; i < persisted.dispatches.size(); ++i) {
    const DispatchStepSpec& cur = persisted.dispatches[i];
    bool needs_barrier = false;
    for (std::size_t prev_i = 0; prev_i < i && !needs_barrier; ++prev_i) {
      const DispatchStepSpec& prev = persisted.dispatches[prev_i];
      for (const std::uint32_t w_id : prev.write_buffer_ids) {
        const auto w_it = buf_by_id.find(w_id);
        if (w_it == buf_by_id.end()) {
          return internal::fail(kStage, ErrorCode::kInconsistent,
                                "persisted dispatch references unknown buffer");
        }
        for (const std::uint32_t r_id : cur.read_buffer_ids) {
          const auto r_it = buf_by_id.find(r_id);
          if (r_it == buf_by_id.end()) {
            return internal::fail(kStage, ErrorCode::kInconsistent,
                                  "persisted dispatch references unknown "
                                  "buffer");
          }
          if (physical_ranges_overlap(*w_it->second, *r_it->second)) {
            needs_barrier = true;
            break;
          }
        }
        for (const std::uint32_t cw_id : cur.write_buffer_ids) {
          const auto cw_it = buf_by_id.find(cw_id);
          if (cw_it == buf_by_id.end()) {
            return internal::fail(kStage, ErrorCode::kInconsistent,
                                  "persisted dispatch references unknown "
                                  "buffer");
          }
          if (physical_ranges_overlap(*w_it->second, *cw_it->second)) {
            needs_barrier = true;
            break;
          }
        }
        if (needs_barrier) {
          break;
        }
      }
      for (const std::uint32_t r_id : prev.read_buffer_ids) {
        const auto r_it = buf_by_id.find(r_id);
        if (r_it == buf_by_id.end()) {
          return internal::fail(kStage, ErrorCode::kInconsistent,
                                "persisted dispatch references unknown buffer");
        }
        for (const std::uint32_t cw_id : cur.write_buffer_ids) {
          const auto cw_it = buf_by_id.find(cw_id);
          if (cw_it == buf_by_id.end()) {
            return internal::fail(kStage, ErrorCode::kInconsistent,
                                  "persisted dispatch references unknown "
                                  "buffer");
          }
          if (physical_ranges_overlap(*r_it->second, *cw_it->second)) {
            needs_barrier = true;
            break;
          }
        }
        if (needs_barrier) {
          break;
        }
      }
    }
    if (cur.barrier_before != needs_barrier) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted Metal dispatch barrier does not match "
                            "physical buffer hazards");
    }
  }
  return {};
}

runtime::ScratchScheduleSpec build_scratch_schedule_from_program(
    const MetalDispatchProgram& program) {
  runtime::ScratchScheduleSpec sched;
  sched.allow_prefill_decode_overlap = false;
  sched.output_slots = program.max_in_flight_submissions;
  sched.staging_slots = program.command_slots;
  sched.buffers.reserve(program.buffers.size());
  for (const ProgramBufferSpec& b : program.buffers) {
    sched.buffers.push_back(runtime::ScratchBufferSpec{
        .id = b.buffer_id,
        .name = b.name,
        .phase = b.phase,
        .target = runtime::ExecutionTarget::kMetal,
        .size_bytes = b.size_bytes,
        .alignment = b.alignment,
        .first_step = b.first_dispatch,
        .last_step = b.last_dispatch,
        .whole_buffer_required = b.whole_buffer_required,
        .cpu_visible = b.cpu_visible,
        .metal_resident = true,
        .role = b.role,
        .slot_index = b.slot_index,
    });
  }
  return sched;
}

Result<runtime::ExecutionShapeCosts> compute_shape_costs_from_program(
    const MetalDispatchProgram& program) {
  const std::uint64_t slots = program.command_slots;
  const std::uint64_t pipes = program.pipelines.size();
  std::size_t worst_dispatches = program.dispatches.size();
  for (const DispatchStepSpec& d : program.dispatches) {
    if (d.gather_pipeline_id != UINT32_MAX) {
      ++worst_dispatches;
    }
  }
  if (program.attention.enabled) {
    worst_dispatches +=
        4U + std::min<std::uint32_t>(program.attention.max_sequences,
                                     kMaxCowCopiesPerSubmission);
  }
  const std::uint32_t handoff_copy_rows =
      program.use_handoff_leases ? program.max_batch_tokens : 0U;
  const std::uint64_t per_slot_metal = planned_command_slot_metal_bytes(
      CommandSlotBudgetInput{.dispatch_count = worst_dispatches,
                             .handoff_copy_rows = handoff_copy_rows});

  const auto slot_host = internal::checked_mul(slots, kPerCommandSlotHostBytes);
  const auto slot_metal = internal::checked_mul(slots, per_slot_metal);
  const auto pipe_host = internal::checked_mul(pipes, kPerPipelineHostBytes);
  const auto pipe_metal = internal::checked_mul(pipes, kPerPipelineMetalBytes);
  const auto pipe_transient =
      internal::checked_mul(pipes, kPerPipelineCompileTransientBytes);

  std::uint64_t capture_host_bytes = 0;
#ifdef METALLM_DIAGNOSTICS
  if (program.segment_mode == SegmentExecutionMode::kDiagnosticSegment) {
    std::uint64_t per_slot_cap = 0;
    if (!program.residual_buffer_ids.empty()) {
      auto b = checked_tensor_bytes(program.max_batch_tokens,
                                    program.hidden_size, Encoding::kBF16, true);
      if (!b) return std::unexpected(b.error());
      auto sum = internal::checked_add(per_slot_cap, *b * 2ULL);
      if (!sum) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "diagnostic capture overflow");
      }
      per_slot_cap = *sum;
    }
    if (program.primary_output_cols > 0) {
      auto b = checked_tensor_bytes(program.max_batch_tokens,
                                    program.primary_output_cols,
                                    program.primary_output_encoding, true);
      if (!b) return std::unexpected(b.error());
      auto sum = internal::checked_add(per_slot_cap, *b);
      if (!sum) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "diagnostic capture overflow");
      }
      per_slot_cap = *sum;
    }
    if (program.secondary_output_cols > 0) {
      auto b = checked_tensor_bytes(program.max_batch_tokens,
                                    program.secondary_output_cols,
                                    program.secondary_output_encoding, true);
      if (!b) return std::unexpected(b.error());
      auto sum = internal::checked_add(per_slot_cap, *b);
      if (!sum) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "diagnostic capture overflow");
      }
      per_slot_cap = *sum;
    }
    const auto total_cap = internal::checked_mul(
        per_slot_cap,
        static_cast<std::uint64_t>(program.max_in_flight_submissions));
    if (!total_cap) {
      return internal::fail(kStage, ErrorCode::kLimitExceeded,
                            "diagnostic capture capacity calculation overflow");
    }
    capture_host_bytes = *total_cap;
  }
#endif

  if (!slot_host || !slot_metal || !pipe_host || !pipe_metal ||
      !pipe_transient) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "Metal shape cost calculation overflow");
  }
  auto host_total = internal::checked_add(kExecutorBaseHostBytes, *slot_host);
  host_total = host_total ? internal::checked_add(*host_total, *pipe_host)
                          : std::nullopt;
  host_total = host_total
                   ? internal::checked_add(*host_total, capture_host_bytes)
                   : std::nullopt;
  auto metal_total =
      internal::checked_add(kExecutorBaseMetalBytes, *slot_metal);
  metal_total = metal_total ? internal::checked_add(*metal_total, *pipe_metal)
                            : std::nullopt;
  if (!host_total || !metal_total) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "Metal shape cost sum overflow");
  }

  return runtime::ExecutionShapeCosts{
      .host_overhead_bytes = *host_total,
      .metal_overhead_bytes = *metal_total,
      .transient_preparation_bytes = *pipe_transient,
  };
}

std::string serialize_dispatch_program(const MetalDispatchProgram& program) {
  auto make_u32_array = [](const std::vector<std::uint32_t>& vals) {
    std::vector<JsonValue> arr;
    arr.reserve(vals.size());
    for (const std::uint32_t v : vals) {
      arr.push_back(JsonValue::make_unsigned(v));
    }
    return JsonValue::make_array(std::move(arr));
  };

  std::vector<JsonValue> buffers_json;
  buffers_json.reserve(program.buffers.size());
  for (const ProgramBufferSpec& b : program.buffers) {
    buffers_json.push_back(JsonValue::make_object({
        {"buffer_id", JsonValue::make_unsigned(b.buffer_id)},
        {"name", JsonValue::make_string(b.name)},
        {"phase",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(b.phase))},
        {"role", JsonValue::make_unsigned(static_cast<std::uint64_t>(b.role))},
        {"slot_index", JsonValue::make_unsigned(b.slot_index)},
        {"size_bytes", JsonValue::make_unsigned(b.size_bytes)},
        {"alignment", JsonValue::make_unsigned(b.alignment)},
        {"first_dispatch", JsonValue::make_integer(b.first_dispatch)},
        {"last_dispatch", JsonValue::make_integer(b.last_dispatch)},
        {"whole_buffer_required",
         JsonValue::make_bool(b.whole_buffer_required)},
        {"cpu_visible", JsonValue::make_bool(b.cpu_visible)},
        {"is_live_output", JsonValue::make_bool(b.is_live_output)},
        {"arena_id", JsonValue::make_unsigned(b.arena_id)},
        {"offset", JsonValue::make_unsigned(b.offset)},
    }));
  }

  std::vector<JsonValue> pipelines_json;
  pipelines_json.reserve(program.pipelines.size());
  for (const PipelineSpec& p : program.pipelines) {
    pipelines_json.push_back(JsonValue::make_object({
        {"pipeline_id", JsonValue::make_unsigned(p.pipeline_id)},
        {"pipeline_key", JsonValue::make_string(p.pipeline_key)},
        {"entry_point", JsonValue::make_string(p.entry_point)},
        {"input_dim", JsonValue::make_unsigned(p.input_dim)},
        {"output_dim", JsonValue::make_unsigned(p.output_dim)},
        {"threads_per_group", JsonValue::make_unsigned(p.threads_per_group)},
        {"has_linear_constants", JsonValue::make_bool(p.has_linear_constants)},
        {"has_attention_constants",
         JsonValue::make_bool(p.has_attention_constants)},
        {"has_no_constants", JsonValue::make_bool(p.has_no_constants)},
        {"output_f32", JsonValue::make_bool(p.output_f32)},
        {"round_gate_up_bf16", JsonValue::make_bool(p.round_gate_up_bf16)},
        {"use_row_indices", JsonValue::make_bool(p.use_row_indices)},
        {"attn_num_q_heads", JsonValue::make_unsigned(p.attn_num_q_heads)},
        {"attn_num_kv_heads", JsonValue::make_unsigned(p.attn_num_kv_heads)},
        {"attn_head_dim", JsonValue::make_unsigned(p.attn_head_dim)},
        {"attn_rope_dim", JsonValue::make_unsigned(p.attn_rope_dim)},
        {"attn_rope_freq_dim", JsonValue::make_unsigned(p.attn_rope_freq_dim)},
        {"attn_q_norm_kind", JsonValue::make_unsigned(p.attn_q_norm_kind)},
        {"attn_k_norm_kind", JsonValue::make_unsigned(p.attn_k_norm_kind)},
        {"attn_v_norm_kind", JsonValue::make_unsigned(p.attn_v_norm_kind)},
        {"attn_kv_encoding", JsonValue::make_unsigned(p.attn_kv_encoding)},
        {"attn_page_tokens", JsonValue::make_unsigned(p.attn_page_tokens)},
        {"attn_queries_per_simd",
         JsonValue::make_unsigned(p.attn_queries_per_simd)},
        {"required_threadgroup_memory_bytes",
         JsonValue::make_unsigned(p.required_threadgroup_memory_bytes)},
        {"multiple_of_execution_width",
         JsonValue::make_bool(p.multiple_of_execution_width)},
    }));
  }

  std::vector<JsonValue> dispatches_json;
  dispatches_json.reserve(program.dispatches.size());
  for (const DispatchStepSpec& d : program.dispatches) {
    std::vector<JsonValue> rr_json;
    rr_json.reserve(d.row_ranges.size());
    for (const RowRangeVariant& rr : d.row_ranges) {
      rr_json.push_back(JsonValue::make_object({
          {"min_rows", JsonValue::make_unsigned(rr.min_rows)},
          {"max_rows", JsonValue::make_unsigned(rr.max_rows)},
          {"pipeline_id", JsonValue::make_unsigned(rr.pipeline_id)},
          {"tile_m", JsonValue::make_unsigned(rr.tile_m)},
          {"tile_n", JsonValue::make_unsigned(rr.tile_n)},
          {"threads_per_group", JsonValue::make_unsigned(rr.threads_per_group)},
          {"uses_tensor_ops", JsonValue::make_bool(rr.uses_tensor_ops)},
          {"uses_row_indices", JsonValue::make_bool(rr.uses_row_indices)},
      }));
    }
    dispatches_json.push_back(JsonValue::make_object({
        {"dispatch_index", JsonValue::make_unsigned(d.dispatch_index)},
        {"kind", JsonValue::make_unsigned(static_cast<std::uint64_t>(d.kind))},
        {"pipeline_id", JsonValue::make_unsigned(d.pipeline_id)},
        {"source_op_ids", make_u32_array(d.source_op_ids)},
        {"read_buffer_ids", make_u32_array(d.read_buffer_ids)},
        {"write_buffer_ids", make_u32_array(d.write_buffer_ids)},
        {"threads_per_group", JsonValue::make_unsigned(d.threads_per_group)},
        {"barrier_before", JsonValue::make_bool(d.barrier_before)},
        {"projection_role", JsonValue::make_unsigned(
                                static_cast<std::uint64_t>(d.projection_role))},
        {"input_dim", JsonValue::make_unsigned(d.input_dim)},
        {"output_dim", JsonValue::make_unsigned(d.output_dim)},
        {"output_encoding", JsonValue::make_unsigned(
                                static_cast<std::uint64_t>(d.output_encoding))},
        {"fused_swiglu", JsonValue::make_bool(d.fused_swiglu)},
        {"round_gate_up_bf16", JsonValue::make_bool(d.round_gate_up_bf16)},
        {"supports_row_indices", JsonValue::make_bool(d.supports_row_indices)},
        {"weight_binding_indices", make_u32_array(d.weight_binding_indices)},
        {"input_slot",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(d.input_slot))},
        {"output_slot",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(d.output_slot))},
        {"row_ranges", JsonValue::make_array(std::move(rr_json))},
        {"gather_pipeline_id", JsonValue::make_unsigned(d.gather_pipeline_id)},
    }));
  }

  const AttentionProgramMeta& am = program.attention;
  auto attn_json = JsonValue::make_object({
      {"enabled", JsonValue::make_bool(am.enabled)},
      {"layer_index", JsonValue::make_unsigned(am.layer_index)},
      {"num_q_heads", JsonValue::make_unsigned(am.num_q_heads)},
      {"num_kv_heads", JsonValue::make_unsigned(am.num_kv_heads)},
      {"head_dim", JsonValue::make_unsigned(am.head_dim)},
      {"rope_dim", JsonValue::make_unsigned(am.rope_dim)},
      {"rope_freq_dim", JsonValue::make_unsigned(am.rope_freq_dim)},
      {"q_norm_kind", JsonValue::make_unsigned(am.q_norm_kind)},
      {"k_norm_kind", JsonValue::make_unsigned(am.k_norm_kind)},
      {"v_norm_kind", JsonValue::make_unsigned(am.v_norm_kind)},
      {"scale_bits", JsonValue::make_unsigned(
                         std::bit_cast<std::uint32_t>(am.attention_scale))},
      {"q_eps_bits",
       JsonValue::make_unsigned(std::bit_cast<std::uint32_t>(am.q_norm_eps))},
      {"k_eps_bits",
       JsonValue::make_unsigned(std::bit_cast<std::uint32_t>(am.k_norm_eps))},
      {"v_eps_bits",
       JsonValue::make_unsigned(std::bit_cast<std::uint32_t>(am.v_norm_eps))},
      {"rope_theta_bits",
       JsonValue::make_unsigned(std::bit_cast<std::uint32_t>(am.rope_theta))},
      {"sliding_window", JsonValue::make_unsigned(am.sliding_window)},
      {"page_tokens", JsonValue::make_unsigned(am.page_tokens)},
      {"kv_encoding",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(am.kv_encoding))},
      {"kv_access",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(am.kv_access))},
      {"value_reuses_key_projection",
       JsonValue::make_bool(am.value_reuses_key_projection)},
      {"is_kv_producer", JsonValue::make_bool(am.is_kv_producer)},
      {"kv_state_id", JsonValue::make_unsigned(am.kv_state_id)},
      {"kv_owner_id", JsonValue::make_unsigned(am.kv_owner_id)},
      {"q_norm_binding_index",
       JsonValue::make_unsigned(am.q_norm_binding_index)},
      {"k_norm_binding_index",
       JsonValue::make_unsigned(am.k_norm_binding_index)},
      {"max_sequences", JsonValue::make_unsigned(am.max_sequences)},
      {"max_decode_tokens", JsonValue::make_unsigned(am.max_decode_tokens)},
      {"max_context_tokens", JsonValue::make_unsigned(am.max_context_tokens)},
      {"max_pages_per_seq", JsonValue::make_unsigned(am.max_pages_per_seq)},
      {"decode_mode",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(am.decode_mode))},
      {"decode_queries_per_simd",
       JsonValue::make_unsigned(am.decode_queries_per_simd)},
      {"max_split_kv_partitions",
       JsonValue::make_unsigned(am.max_split_kv_partitions)},
      {"split_kv_min_context",
       JsonValue::make_unsigned(am.split_kv_min_context)},
      {"split_kv_max_active_rows",
       JsonValue::make_unsigned(am.split_kv_max_active_rows)},
      {"share_output_buffer", JsonValue::make_bool(am.share_output_buffer)},
      {"cow_copy_pipeline_id",
       JsonValue::make_unsigned(am.cow_copy_pipeline_id)},
      {"prep_fused_pipeline_id",
       JsonValue::make_unsigned(am.prep_fused_pipeline_id)},
      {"prep_norm_pipeline_id",
       JsonValue::make_unsigned(am.prep_norm_pipeline_id)},
      {"prep_rope_pipeline_id",
       JsonValue::make_unsigned(am.prep_rope_pipeline_id)},
      {"prep_kv_write_pipeline_id",
       JsonValue::make_unsigned(am.prep_kv_write_pipeline_id)},
      {"prefill_pipeline_id", JsonValue::make_unsigned(am.prefill_pipeline_id)},
      {"prefill_tile_q", JsonValue::make_unsigned(am.prefill_tile_q)},
      {"decode_single_pipeline_id",
       JsonValue::make_unsigned(am.decode_single_pipeline_id)},
      {"decode_split_pipeline_id",
       JsonValue::make_unsigned(am.decode_split_pipeline_id)},
      {"decode_merge_pipeline_id",
       JsonValue::make_unsigned(am.decode_merge_pipeline_id)},
      {"qkv_scratch_buffer_ids", make_u32_array(am.qkv_scratch_buffer_ids)},
      {"q_scratch_buffer_ids", make_u32_array(am.q_scratch_buffer_ids)},
      {"k_tmp_buffer_ids", make_u32_array(am.k_tmp_buffer_ids)},
      {"v_tmp_buffer_ids", make_u32_array(am.v_tmp_buffer_ids)},
      {"attn_out_buffer_ids", make_u32_array(am.attn_out_buffer_ids)},
      {"attn_meta_buffer_ids", make_u32_array(am.attn_meta_buffer_ids)},
      {"decode_residual_buffer_ids",
       make_u32_array(am.decode_residual_buffer_ids)},
      {"decode_norm_out_buffer_ids",
       make_u32_array(am.decode_norm_out_buffer_ids)},
      {"decode_primary_out_buffer_ids",
       make_u32_array(am.decode_primary_out_buffer_ids)},
      {"decode_qkv_scratch_buffer_ids",
       make_u32_array(am.decode_qkv_scratch_buffer_ids)},
      {"decode_q_scratch_buffer_ids",
       make_u32_array(am.decode_q_scratch_buffer_ids)},
      {"decode_k_tmp_buffer_ids", make_u32_array(am.decode_k_tmp_buffer_ids)},
      {"decode_v_tmp_buffer_ids", make_u32_array(am.decode_v_tmp_buffer_ids)},
      {"decode_attn_out_buffer_ids",
       make_u32_array(am.decode_attn_out_buffer_ids)},
      {"split_ms_buffer_ids", make_u32_array(am.split_ms_buffer_ids)},
      {"split_v_buffer_ids", make_u32_array(am.split_v_buffer_ids)},
      {"decode_params_buffer_ids", make_u32_array(am.decode_params_buffer_ids)},
      {"decode_token_ids_buffer_ids",
       make_u32_array(am.decode_token_ids_buffer_ids)},
      {"decode_gathered_input_buffer_ids",
       make_u32_array(am.decode_gathered_input_buffer_ids)},
      {"decode_attn_meta_buffer_ids",
       make_u32_array(am.decode_attn_meta_buffer_ids)},
      {"page_table_buffer_id",
       JsonValue::make_unsigned(am.page_table_buffer_id)},
  });

  const std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(program.epsilon);
  return internal::write_json(JsonValue::make_object({
      {"format_version", JsonValue::make_unsigned(program.format_version)},
      {"program_key", JsonValue::make_string(program.program_key)},
      {"archive_key", JsonValue::make_string(program.archive_key)},
      {"archive_relpath", JsonValue::make_string(program.archive_relpath)},
      {"shader_library_sha256",
       JsonValue::make_string(program.shader_library_sha256)},
      {"binding_abi_version",
       JsonValue::make_unsigned(program.binding_abi_version)},
      {"resolved_mode", JsonValue::make_unsigned(
                            static_cast<std::uint64_t>(program.resolved_mode))},
      {"segment_mode", JsonValue::make_unsigned(
                           static_cast<std::uint64_t>(program.segment_mode))},
      {"workload",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(program.workload))},
      {"linear_variant", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                             program.linear_variant))},
      {"hidden_size", JsonValue::make_unsigned(program.hidden_size)},
      {"vocab_size", JsonValue::make_unsigned(program.vocab_size)},
      {"max_batch_tokens", JsonValue::make_unsigned(program.max_batch_tokens)},
      {"external_input_rows",
       JsonValue::make_unsigned(program.external_input_rows)},
      {"external_input_dim",
       JsonValue::make_unsigned(program.external_input_dim)},
      {"use_row_indices", JsonValue::make_bool(program.use_row_indices)},
      {"use_handoff_leases", JsonValue::make_bool(program.use_handoff_leases)},
      {"minimal_legal_backing",
       JsonValue::make_bool(program.minimal_legal_backing)},
      {"max_in_flight_submissions",
       JsonValue::make_unsigned(program.max_in_flight_submissions)},
      {"command_slots", JsonValue::make_unsigned(program.command_slots)},
      {"epsilon_bits", JsonValue::make_unsigned(eps_bits)},
      {"embed_binding_index",
       JsonValue::make_unsigned(program.embed_binding_index)},
      {"norm_binding_index",
       JsonValue::make_unsigned(program.norm_binding_index)},
      {"primary_output_cols",
       JsonValue::make_unsigned(program.primary_output_cols)},
      {"primary_output_encoding",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(program.primary_output_encoding))},
      {"secondary_output_cols",
       JsonValue::make_unsigned(program.secondary_output_cols)},
      {"secondary_output_encoding",
       JsonValue::make_unsigned(
           static_cast<std::uint64_t>(program.secondary_output_encoding))},
      {"residual_buffer_ids", make_u32_array(program.residual_buffer_ids)},
      {"norm_out_buffer_ids", make_u32_array(program.norm_out_buffer_ids)},
      {"primary_out_buffer_ids",
       make_u32_array(program.primary_out_buffer_ids)},
      {"secondary_out_buffer_ids",
       make_u32_array(program.secondary_out_buffer_ids)},
      {"external_input_buffer_id",
       JsonValue::make_unsigned(program.external_input_buffer_id)},
      {"handoff_input_buffer_ids",
       make_u32_array(program.handoff_input_buffer_ids)},
      {"params_buffer_ids", make_u32_array(program.params_buffer_ids)},
      {"token_ids_buffer_ids", make_u32_array(program.token_ids_buffer_ids)},
      {"gathered_input_buffer_ids",
       make_u32_array(program.gathered_input_buffer_ids)},
      {"buffers", JsonValue::make_array(std::move(buffers_json))},
      {"pipelines", JsonValue::make_array(std::move(pipelines_json))},
      {"dispatches", JsonValue::make_array(std::move(dispatches_json))},
      {"attention", std::move(attn_json)},
  }));
}

Result<MetalDispatchProgram> parse_dispatch_program(std::string_view text,
                                                    std::string_view file) {
  auto parsed = internal::parse_json(
      text, JsonLimits{.max_bytes = kMaxProgramJsonBytes}, kStage, file);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (!parsed->is_object()) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "dispatch program JSON is not an object",
                          std::string(file));
  }

  auto ver = req_u64(*parsed, "format_version", file);
  auto key = req_str(*parsed, "program_key", file);
  auto arc_key = req_str(*parsed, "archive_key", file);
  auto arc_rel = req_str(*parsed, "archive_relpath", file);
  auto sha = req_str(*parsed, "shader_library_sha256", file);
  auto abi = req_u64(*parsed, "binding_abi_version", file);
  auto mode = req_u64(*parsed, "resolved_mode", file);
  auto seg = req_u64(*parsed, "segment_mode", file);
  auto wl = req_u64(*parsed, "workload", file);
  auto lv = req_u64(*parsed, "linear_variant", file);
  auto hidden = req_u64(*parsed, "hidden_size", file);
  auto vocab = req_u64(*parsed, "vocab_size", file);
  auto max_batch = req_u64(*parsed, "max_batch_tokens", file);
  auto ext_rows = req_u64(*parsed, "external_input_rows", file);
  auto ext_dim = req_u64(*parsed, "external_input_dim", file);
  auto ridx = req_bool(*parsed, "use_row_indices", file);
  auto hnd = req_bool(*parsed, "use_handoff_leases", file);
  auto minb = req_bool(*parsed, "minimal_legal_backing", file);
  auto max_if = req_u64(*parsed, "max_in_flight_submissions", file);
  auto slots = req_u64(*parsed, "command_slots", file);
  auto eps_bits = req_u64(*parsed, "epsilon_bits", file);
  auto emb_idx = req_u64(*parsed, "embed_binding_index", file);
  auto norm_idx = req_u64(*parsed, "norm_binding_index", file);
  auto pcol = req_u64(*parsed, "primary_output_cols", file);
  auto penc = req_u64(*parsed, "primary_output_encoding", file);
  auto scol = req_u64(*parsed, "secondary_output_cols", file);
  auto senc = req_u64(*parsed, "secondary_output_encoding", file);
  auto ext_bid = req_u64(*parsed, "external_input_buffer_id", file);
  if (!ver || !key || !arc_key || !arc_rel || !sha || !abi || !mode || !seg ||
      !wl || !lv || !hidden || !vocab || !max_batch || !ext_rows || !ext_dim ||
      !ridx || !hnd || !minb || !max_if || !slots || !eps_bits || !emb_idx ||
      !norm_idx || !pcol || !penc || !scol || !senc || !ext_bid) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "dispatch program JSON missing required fields",
                          std::string(file));
  }
  if (*ver != kDispatchProgramFormatVersion) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "unsupported dispatch program format version",
                          std::string(file));
  }

  const auto parse_u32_vec =
      [&](const JsonValue& obj,
          std::string_view field) -> Result<std::vector<std::uint32_t>> {
    const JsonValue* arr = obj.find(field);
    if (arr == nullptr || !arr->is_array()) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "missing array field: " + std::string(field),
                            std::string(file));
    }
    std::vector<std::uint32_t> out;
    out.reserve(arr->items.size());
    for (const JsonValue& item : arr->items) {
      const auto v = item.as_uint64();
      if (!v.has_value()) {
        return internal::fail(kStage, ErrorCode::kMalformed,
                              "invalid integer in array: " + std::string(field),
                              std::string(file));
      }
      out.push_back(static_cast<std::uint32_t>(*v));
    }
    return out;
  };

  auto res_ids = parse_u32_vec(*parsed, "residual_buffer_ids");
  auto norm_ids = parse_u32_vec(*parsed, "norm_out_buffer_ids");
  auto pri_ids = parse_u32_vec(*parsed, "primary_out_buffer_ids");
  auto sec_ids = parse_u32_vec(*parsed, "secondary_out_buffer_ids");
  auto hnd_ids = parse_u32_vec(*parsed, "handoff_input_buffer_ids");
  auto params_ids = parse_u32_vec(*parsed, "params_buffer_ids");
  auto toks_ids = parse_u32_vec(*parsed, "token_ids_buffer_ids");
  auto gath_ids = parse_u32_vec(*parsed, "gathered_input_buffer_ids");
  if (!res_ids || !norm_ids || !pri_ids || !sec_ids || !hnd_ids ||
      !params_ids || !toks_ids || !gath_ids) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "dispatch program JSON missing slot buffer ID arrays",
                          std::string(file));
  }

  MetalDispatchProgram prog;
  prog.format_version = static_cast<std::uint32_t>(*ver);
  prog.program_key = std::move(*key);
  prog.archive_key = std::move(*arc_key);
  prog.archive_relpath = std::move(*arc_rel);
  prog.shader_library_sha256 = std::move(*sha);
  prog.binding_abi_version = static_cast<std::uint32_t>(*abi);
  prog.resolved_mode = static_cast<KernelSelectionMode>(*mode);
  prog.segment_mode = static_cast<SegmentExecutionMode>(*seg);
  prog.workload = static_cast<SegmentWorkloadKind>(*wl);
  prog.linear_variant =
      static_cast<benchmark_internal::BenchmarkLinearVariant>(*lv);
  prog.hidden_size = static_cast<std::uint32_t>(*hidden);
  prog.vocab_size = static_cast<std::uint32_t>(*vocab);
  prog.max_batch_tokens = static_cast<std::uint32_t>(*max_batch);
  prog.external_input_rows = static_cast<std::uint32_t>(*ext_rows);
  prog.external_input_dim = static_cast<std::uint32_t>(*ext_dim);
  prog.use_row_indices = *ridx;
  prog.use_handoff_leases = *hnd;
  prog.minimal_legal_backing = *minb;
  prog.max_in_flight_submissions = static_cast<std::uint32_t>(*max_if);
  prog.command_slots = static_cast<std::uint32_t>(*slots);
  prog.epsilon = std::bit_cast<float>(static_cast<std::uint32_t>(*eps_bits));
  prog.embed_binding_index = static_cast<std::uint32_t>(*emb_idx);
  prog.norm_binding_index = static_cast<std::uint32_t>(*norm_idx);
  prog.primary_output_cols = static_cast<std::uint32_t>(*pcol);
  prog.primary_output_encoding = static_cast<Encoding>(*penc);
  prog.secondary_output_cols = static_cast<std::uint32_t>(*scol);
  prog.secondary_output_encoding = static_cast<Encoding>(*senc);
  prog.residual_buffer_ids = std::move(*res_ids);
  prog.norm_out_buffer_ids = std::move(*norm_ids);
  prog.primary_out_buffer_ids = std::move(*pri_ids);
  prog.secondary_out_buffer_ids = std::move(*sec_ids);
  prog.external_input_buffer_id = static_cast<std::uint32_t>(*ext_bid);
  prog.handoff_input_buffer_ids = std::move(*hnd_ids);
  prog.params_buffer_ids = std::move(*params_ids);
  prog.token_ids_buffer_ids = std::move(*toks_ids);
  prog.gathered_input_buffer_ids = std::move(*gath_ids);

  const JsonValue* bufs = parsed->find("buffers");
  const JsonValue* pipes = parsed->find("pipelines");
  const JsonValue* disps = parsed->find("dispatches");
  if (bufs == nullptr || !bufs->is_array() || pipes == nullptr ||
      !pipes->is_array() || disps == nullptr || !disps->is_array()) {
    return internal::fail(
        kStage, ErrorCode::kMalformed,
        "dispatch program missing buffers/pipelines/dispatches",
        std::string(file));
  }

  for (const JsonValue& item : bufs->items) {
    if (!item.is_object()) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "buffer entry is not an object", std::string(file));
    }
    auto bid = req_u64(item, "buffer_id", file);
    auto bname = req_str(item, "name", file);
    auto bphase = req_u64(item, "phase", file);
    auto brole = req_u64(item, "role", file);
    auto bslot = req_u64(item, "slot_index", file);
    auto bsz = req_u64(item, "size_bytes", file);
    auto bal = req_u64(item, "alignment", file);
    auto bfd = req_i64(item, "first_dispatch", file);
    auto bld = req_i64(item, "last_dispatch", file);
    auto bwb = req_bool(item, "whole_buffer_required", file);
    auto bcpu = req_bool(item, "cpu_visible", file);
    auto blive = req_bool(item, "is_live_output", file);
    auto barena = req_u64(item, "arena_id", file);
    auto boff = req_u64(item, "offset", file);
    if (!bid || !bname || !bphase || !brole || !bslot || !bsz || !bal || !bfd ||
        !bld || !bwb || !bcpu || !blive || !barena || !boff) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "malformed buffer entry in dispatch program",
                            std::string(file));
    }
    prog.buffers.push_back(ProgramBufferSpec{
        .buffer_id = static_cast<std::uint32_t>(*bid),
        .name = std::move(*bname),
        .phase = static_cast<runtime::ExecutionPhase>(*bphase),
        .role = static_cast<runtime::ScratchBufferRole>(*brole),
        .slot_index = static_cast<std::uint32_t>(*bslot),
        .size_bytes = *bsz,
        .alignment = *bal,
        .first_dispatch = static_cast<std::int32_t>(*bfd),
        .last_dispatch = static_cast<std::int32_t>(*bld),
        .whole_buffer_required = *bwb,
        .cpu_visible = *bcpu,
        .is_live_output = *blive,
        .arena_id = static_cast<std::uint32_t>(*barena),
        .offset = *boff,
    });
  }

  for (const JsonValue& item : pipes->items) {
    if (!item.is_object()) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "pipeline entry is not an object",
                            std::string(file));
    }
    auto pid = req_u64(item, "pipeline_id", file);
    auto pkey = req_str(item, "pipeline_key", file);
    auto pep = req_str(item, "entry_point", file);
    auto pin = req_u64(item, "input_dim", file);
    auto pout = req_u64(item, "output_dim", file);
    auto ptg = req_u64(item, "threads_per_group", file);
    auto plin = req_bool(item, "has_linear_constants", file);
    auto pattn = req_bool(item, "has_attention_constants", file);
    auto pnoc = req_bool(item, "has_no_constants", file);
    auto pf32 = req_bool(item, "output_f32", file);
    auto prgu = req_bool(item, "round_gate_up_bf16", file);
    auto pridx = req_bool(item, "use_row_indices", file);
    auto pahq = req_u64(item, "attn_num_q_heads", file);
    auto pahkv = req_u64(item, "attn_num_kv_heads", file);
    auto pahd = req_u64(item, "attn_head_dim", file);
    auto pard = req_u64(item, "attn_rope_dim", file);
    auto parfd = req_u64(item, "attn_rope_freq_dim", file);
    auto paqn = req_u64(item, "attn_q_norm_kind", file);
    auto pakn = req_u64(item, "attn_k_norm_kind", file);
    auto pavn = req_u64(item, "attn_v_norm_kind", file);
    auto pakvc = req_u64(item, "attn_kv_encoding", file);
    auto papg = req_u64(item, "attn_page_tokens", file);
    auto paqps = req_u64(item, "attn_queries_per_simd", file);
    auto ptgm = req_u64(item, "required_threadgroup_memory_bytes", file);
    auto pmow = req_bool(item, "multiple_of_execution_width", file);
    if (!pid || !pkey || !pep || !pin || !pout || !ptg || !plin || !pattn ||
        !pnoc || !pf32 || !prgu || !pridx || !pahq || !pahkv || !pahd ||
        !pard || !parfd || !paqn || !pakn || !pavn || !pakvc || !papg ||
        !paqps || !ptgm || !pmow) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "malformed pipeline entry in dispatch program",
                            std::string(file));
    }
    prog.pipelines.push_back(PipelineSpec{
        .pipeline_id = static_cast<std::uint32_t>(*pid),
        .pipeline_key = std::move(*pkey),
        .entry_point = std::move(*pep),
        .input_dim = static_cast<std::uint32_t>(*pin),
        .output_dim = static_cast<std::uint32_t>(*pout),
        .threads_per_group = static_cast<std::uint32_t>(*ptg),
        .has_linear_constants = *plin,
        .has_attention_constants = *pattn,
        .has_no_constants = *pnoc,
        .output_f32 = *pf32,
        .round_gate_up_bf16 = *prgu,
        .use_row_indices = *pridx,
        .attn_num_q_heads = static_cast<std::uint32_t>(*pahq),
        .attn_num_kv_heads = static_cast<std::uint32_t>(*pahkv),
        .attn_head_dim = static_cast<std::uint32_t>(*pahd),
        .attn_rope_dim = static_cast<std::uint32_t>(*pard),
        .attn_rope_freq_dim = static_cast<std::uint32_t>(*parfd),
        .attn_q_norm_kind = static_cast<std::uint32_t>(*paqn),
        .attn_k_norm_kind = static_cast<std::uint32_t>(*pakn),
        .attn_v_norm_kind = static_cast<std::uint32_t>(*pavn),
        .attn_kv_encoding = static_cast<std::uint32_t>(*pakvc),
        .attn_page_tokens = static_cast<std::uint32_t>(*papg),
        .attn_queries_per_simd = static_cast<std::uint32_t>(*paqps),
        .required_threadgroup_memory_bytes = *ptgm,
        .multiple_of_execution_width = *pmow,
    });
  }

  for (const JsonValue& item : disps->items) {
    if (!item.is_object()) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "dispatch entry is not an object",
                            std::string(file));
    }
    auto didx = req_u64(item, "dispatch_index", file);
    auto dkind = req_u64(item, "kind", file);
    auto dpid = req_u64(item, "pipeline_id", file);
    auto dops = parse_u32_vec(item, "source_op_ids");
    auto dr = parse_u32_vec(item, "read_buffer_ids");
    auto dw = parse_u32_vec(item, "write_buffer_ids");
    auto dtg = req_u64(item, "threads_per_group", file);
    auto dbar = req_bool(item, "barrier_before", file);
    auto drole = req_u64(item, "projection_role", file);
    auto din = req_u64(item, "input_dim", file);
    auto dout = req_u64(item, "output_dim", file);
    auto denc = req_u64(item, "output_encoding", file);
    auto dfused = req_bool(item, "fused_swiglu", file);
    auto drgu = req_bool(item, "round_gate_up_bf16", file);
    auto dridx = req_bool(item, "supports_row_indices", file);
    auto dwb = parse_u32_vec(item, "weight_binding_indices");
    auto dislot = req_u64(item, "input_slot", file);
    auto doslot = req_u64(item, "output_slot", file);
    auto dgpid = req_u64(item, "gather_pipeline_id", file);
    const JsonValue* rr_arr = item.find("row_ranges");
    if (!didx || !dkind || !dpid || !dops || !dr || !dw || !dtg || !dbar ||
        !drole || !din || !dout || !denc || !dfused || !drgu || !dridx ||
        !dwb || !dislot || !doslot || !dgpid || rr_arr == nullptr ||
        !rr_arr->is_array()) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "malformed dispatch entry in dispatch program",
                            std::string(file));
    }
    std::vector<RowRangeVariant> rrs;
    rrs.reserve(rr_arr->items.size());
    for (const JsonValue& ri : rr_arr->items) {
      if (!ri.is_object()) {
        return internal::fail(kStage, ErrorCode::kMalformed,
                              "row_range entry is not an object",
                              std::string(file));
      }
      auto rmin = req_u64(ri, "min_rows", file);
      auto rmax = req_u64(ri, "max_rows", file);
      auto rpid = req_u64(ri, "pipeline_id", file);
      auto rtm = req_u64(ri, "tile_m", file);
      auto rtn = req_u64(ri, "tile_n", file);
      auto rtg = req_u64(ri, "threads_per_group", file);
      auto rto = req_bool(ri, "uses_tensor_ops", file);
      auto rri = req_bool(ri, "uses_row_indices", file);
      if (!rmin || !rmax || !rpid || !rtm || !rtn || !rtg || !rto || !rri) {
        return internal::fail(kStage, ErrorCode::kMalformed,
                              "malformed row_range entry in dispatch program",
                              std::string(file));
      }
      rrs.push_back(RowRangeVariant{
          .min_rows = static_cast<std::uint32_t>(*rmin),
          .max_rows = static_cast<std::uint32_t>(*rmax),
          .pipeline_id = static_cast<std::uint32_t>(*rpid),
          .tile_m = static_cast<std::uint32_t>(*rtm),
          .tile_n = static_cast<std::uint32_t>(*rtn),
          .threads_per_group = static_cast<std::uint32_t>(*rtg),
          .uses_tensor_ops = *rto,
          .uses_row_indices = *rri,
      });
    }
    prog.dispatches.push_back(DispatchStepSpec{
        .dispatch_index = static_cast<std::uint32_t>(*didx),
        .kind = static_cast<DispatchStepKind>(*dkind),
        .pipeline_id = static_cast<std::uint32_t>(*dpid),
        .source_op_ids = std::move(*dops),
        .read_buffer_ids = std::move(*dr),
        .write_buffer_ids = std::move(*dw),
        .threads_per_group = static_cast<std::uint32_t>(*dtg),
        .barrier_before = *dbar,
        .projection_role = static_cast<ProjectionRole>(*drole),
        .input_dim = static_cast<std::uint32_t>(*din),
        .output_dim = static_cast<std::uint32_t>(*dout),
        .output_encoding = static_cast<Encoding>(*denc),
        .fused_swiglu = *dfused,
        .round_gate_up_bf16 = *drgu,
        .supports_row_indices = *dridx,
        .weight_binding_indices = std::move(*dwb),
        .input_slot = static_cast<StepBufferSlot>(*dislot),
        .output_slot = static_cast<StepBufferSlot>(*doslot),
        .row_ranges = std::move(rrs),
        .gather_pipeline_id = static_cast<std::uint32_t>(*dgpid),
    });
  }

  const JsonValue* attn_obj = parsed->find("attention");
  if (attn_obj == nullptr || !attn_obj->is_object()) {
    return internal::fail(kStage, ErrorCode::kMalformed,
                          "dispatch program missing attention object",
                          std::string(file));
  }
  {
    auto en = req_bool(*attn_obj, "enabled", file);
    auto li = req_u64(*attn_obj, "layer_index", file);
    auto hq = req_u64(*attn_obj, "num_q_heads", file);
    auto hkv = req_u64(*attn_obj, "num_kv_heads", file);
    auto hd = req_u64(*attn_obj, "head_dim", file);
    auto rd = req_u64(*attn_obj, "rope_dim", file);
    auto rfd = req_u64(*attn_obj, "rope_freq_dim", file);
    auto qn = req_u64(*attn_obj, "q_norm_kind", file);
    auto kn = req_u64(*attn_obj, "k_norm_kind", file);
    auto vn = req_u64(*attn_obj, "v_norm_kind", file);
    auto sc = req_u64(*attn_obj, "scale_bits", file);
    auto qeps = req_u64(*attn_obj, "q_eps_bits", file);
    auto keps = req_u64(*attn_obj, "k_eps_bits", file);
    auto veps = req_u64(*attn_obj, "v_eps_bits", file);
    auto th = req_u64(*attn_obj, "rope_theta_bits", file);
    auto win = req_u64(*attn_obj, "sliding_window", file);
    auto pg = req_u64(*attn_obj, "page_tokens", file);
    auto kvc = req_u64(*attn_obj, "kv_encoding", file);
    auto kva = req_u64(*attn_obj, "kv_access", file);
    auto keqv = req_bool(*attn_obj, "value_reuses_key_projection", file);
    auto prod = req_bool(*attn_obj, "is_kv_producer", file);
    auto ksid = req_u64(*attn_obj, "kv_state_id", file);
    auto koid = req_u64(*attn_obj, "kv_owner_id", file);
    auto qnb = req_u64(*attn_obj, "q_norm_binding_index", file);
    auto knb = req_u64(*attn_obj, "k_norm_binding_index", file);
    auto ms = req_u64(*attn_obj, "max_sequences", file);
    auto mdt = req_u64(*attn_obj, "max_decode_tokens", file);
    auto mc = req_u64(*attn_obj, "max_context_tokens", file);
    auto mp = req_u64(*attn_obj, "max_pages_per_seq", file);
    auto dm = req_u64(*attn_obj, "decode_mode", file);
    auto qps = req_u64(*attn_obj, "decode_queries_per_simd", file);
    auto msp = req_u64(*attn_obj, "max_split_kv_partitions", file);
    auto smc = req_u64(*attn_obj, "split_kv_min_context", file);
    auto smr = req_u64(*attn_obj, "split_kv_max_active_rows", file);
    auto sh = req_bool(*attn_obj, "share_output_buffer", file);
    auto p_cow = req_u64(*attn_obj, "cow_copy_pipeline_id", file);
    auto p_pf = req_u64(*attn_obj, "prep_fused_pipeline_id", file);
    auto p_pn = req_u64(*attn_obj, "prep_norm_pipeline_id", file);
    auto p_pr = req_u64(*attn_obj, "prep_rope_pipeline_id", file);
    auto p_pk = req_u64(*attn_obj, "prep_kv_write_pipeline_id", file);
    auto p_pre = req_u64(*attn_obj, "prefill_pipeline_id", file);
    auto ptq = req_u64(*attn_obj, "prefill_tile_q", file);
    auto p_ds = req_u64(*attn_obj, "decode_single_pipeline_id", file);
    auto p_dk = req_u64(*attn_obj, "decode_split_pipeline_id", file);
    auto p_dm = req_u64(*attn_obj, "decode_merge_pipeline_id", file);
    auto qkv_b = parse_u32_vec(*attn_obj, "qkv_scratch_buffer_ids");
    auto q_b = parse_u32_vec(*attn_obj, "q_scratch_buffer_ids");
    auto kt_b = parse_u32_vec(*attn_obj, "k_tmp_buffer_ids");
    auto vt_b = parse_u32_vec(*attn_obj, "v_tmp_buffer_ids");
    auto ao_b = parse_u32_vec(*attn_obj, "attn_out_buffer_ids");
    auto am_b = parse_u32_vec(*attn_obj, "attn_meta_buffer_ids");
    auto dr_b = parse_u32_vec(*attn_obj, "decode_residual_buffer_ids");
    auto dn_b = parse_u32_vec(*attn_obj, "decode_norm_out_buffer_ids");
    auto dp_b = parse_u32_vec(*attn_obj, "decode_primary_out_buffer_ids");
    auto dqkv_b = parse_u32_vec(*attn_obj, "decode_qkv_scratch_buffer_ids");
    auto dq_b = parse_u32_vec(*attn_obj, "decode_q_scratch_buffer_ids");
    auto dkt_b = parse_u32_vec(*attn_obj, "decode_k_tmp_buffer_ids");
    auto dvt_b = parse_u32_vec(*attn_obj, "decode_v_tmp_buffer_ids");
    auto dao_b = parse_u32_vec(*attn_obj, "decode_attn_out_buffer_ids");
    auto sms_b = parse_u32_vec(*attn_obj, "split_ms_buffer_ids");
    auto sv_b = parse_u32_vec(*attn_obj, "split_v_buffer_ids");
    auto dpar_b = parse_u32_vec(*attn_obj, "decode_params_buffer_ids");
    auto dtok_b = parse_u32_vec(*attn_obj, "decode_token_ids_buffer_ids");
    auto dgath_b = parse_u32_vec(*attn_obj, "decode_gathered_input_buffer_ids");
    auto dam_b = parse_u32_vec(*attn_obj, "decode_attn_meta_buffer_ids");
    auto pt_b = req_u64(*attn_obj, "page_table_buffer_id", file);
    if (!en || !li || !hq || !hkv || !hd || !rd || !rfd || !qn || !kn || !vn ||
        !sc || !qeps || !keps || !veps || !th || !win || !pg || !kvc || !kva ||
        !keqv || !prod || !ksid || !koid || !qnb || !knb || !ms || !mdt ||
        !mc || !mp || !dm || !qps || !msp || !smc || !smr || !sh || !p_cow ||
        !p_pf || !p_pn || !p_pr || !p_pk || !p_pre || !ptq || !p_ds || !p_dk ||
        !p_dm || !qkv_b || !q_b || !kt_b || !vt_b || !ao_b || !am_b || !dr_b ||
        !dn_b || !dp_b || !dqkv_b || !dq_b || !dkt_b || !dvt_b || !dao_b ||
        !sms_b || !sv_b || !dpar_b || !dtok_b || !dgath_b || !dam_b || !pt_b) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "malformed attention object in dispatch program",
                            std::string(file));
    }
    AttentionProgramMeta& am = prog.attention;
    am.enabled = *en;
    am.layer_index = static_cast<std::uint32_t>(*li);
    am.num_q_heads = static_cast<std::uint32_t>(*hq);
    am.num_kv_heads = static_cast<std::uint32_t>(*hkv);
    am.head_dim = static_cast<std::uint32_t>(*hd);
    am.rope_dim = static_cast<std::uint32_t>(*rd);
    am.rope_freq_dim = static_cast<std::uint32_t>(*rfd);
    am.q_norm_kind = static_cast<std::uint32_t>(*qn);
    am.k_norm_kind = static_cast<std::uint32_t>(*kn);
    am.v_norm_kind = static_cast<std::uint32_t>(*vn);
    am.attention_scale = std::bit_cast<float>(static_cast<std::uint32_t>(*sc));
    am.q_norm_eps = std::bit_cast<float>(static_cast<std::uint32_t>(*qeps));
    am.k_norm_eps = std::bit_cast<float>(static_cast<std::uint32_t>(*keps));
    am.v_norm_eps = std::bit_cast<float>(static_cast<std::uint32_t>(*veps));
    am.rope_theta = std::bit_cast<float>(static_cast<std::uint32_t>(*th));
    am.sliding_window = static_cast<std::uint32_t>(*win);
    am.page_tokens = static_cast<std::uint32_t>(*pg);
    am.kv_encoding = static_cast<Encoding>(*kvc);
    am.kv_access = static_cast<runtime::CacheStorageAccess>(*kva);
    am.value_reuses_key_projection = *keqv;
    am.is_kv_producer = *prod;
    am.kv_state_id = static_cast<std::uint32_t>(*ksid);
    am.kv_owner_id = static_cast<std::uint32_t>(*koid);
    am.q_norm_binding_index = static_cast<std::uint32_t>(*qnb);
    am.k_norm_binding_index = static_cast<std::uint32_t>(*knb);
    am.max_sequences = static_cast<std::uint32_t>(*ms);
    am.max_decode_tokens = static_cast<std::uint32_t>(*mdt);
    am.max_context_tokens = static_cast<std::uint32_t>(*mc);
    am.max_pages_per_seq = static_cast<std::uint32_t>(*mp);
    am.decode_mode = static_cast<AttentionDecodeMode>(*dm);
    am.decode_queries_per_simd = static_cast<std::uint32_t>(*qps);
    am.max_split_kv_partitions = static_cast<std::uint32_t>(*msp);
    am.split_kv_min_context = static_cast<std::uint32_t>(*smc);
    am.split_kv_max_active_rows = static_cast<std::uint32_t>(*smr);
    am.share_output_buffer = *sh;
    am.cow_copy_pipeline_id = static_cast<std::uint32_t>(*p_cow);
    am.prep_fused_pipeline_id = static_cast<std::uint32_t>(*p_pf);
    am.prep_norm_pipeline_id = static_cast<std::uint32_t>(*p_pn);
    am.prep_rope_pipeline_id = static_cast<std::uint32_t>(*p_pr);
    am.prep_kv_write_pipeline_id = static_cast<std::uint32_t>(*p_pk);
    am.prefill_pipeline_id = static_cast<std::uint32_t>(*p_pre);
    am.prefill_tile_q = static_cast<std::uint32_t>(*ptq);
    am.decode_single_pipeline_id = static_cast<std::uint32_t>(*p_ds);
    am.decode_split_pipeline_id = static_cast<std::uint32_t>(*p_dk);
    am.decode_merge_pipeline_id = static_cast<std::uint32_t>(*p_dm);
    am.qkv_scratch_buffer_ids = std::move(*qkv_b);
    am.q_scratch_buffer_ids = std::move(*q_b);
    am.k_tmp_buffer_ids = std::move(*kt_b);
    am.v_tmp_buffer_ids = std::move(*vt_b);
    am.attn_out_buffer_ids = std::move(*ao_b);
    am.attn_meta_buffer_ids = std::move(*am_b);
    am.decode_residual_buffer_ids = std::move(*dr_b);
    am.decode_norm_out_buffer_ids = std::move(*dn_b);
    am.decode_primary_out_buffer_ids = std::move(*dp_b);
    am.decode_qkv_scratch_buffer_ids = std::move(*dqkv_b);
    am.decode_q_scratch_buffer_ids = std::move(*dq_b);
    am.decode_k_tmp_buffer_ids = std::move(*dkt_b);
    am.decode_v_tmp_buffer_ids = std::move(*dvt_b);
    am.decode_attn_out_buffer_ids = std::move(*dao_b);
    am.split_ms_buffer_ids = std::move(*sms_b);
    am.split_v_buffer_ids = std::move(*sv_b);
    am.decode_params_buffer_ids = std::move(*dpar_b);
    am.decode_token_ids_buffer_ids = std::move(*dtok_b);
    am.decode_gathered_input_buffer_ids = std::move(*dgath_b);
    am.decode_attn_meta_buffer_ids = std::move(*dam_b);
    am.page_table_buffer_id = static_cast<std::uint32_t>(*pt_b);
  }

  return prog;
}

}  // namespace metallm::metal::detail
