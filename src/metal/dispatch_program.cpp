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
  material.reserve(320);
  material += "metallm.metal4.pipeline.v3|";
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
  material += "|f32=";
  material += spec.output_f32 ? "1" : "0";
  material += "|rgu=";
  material += spec.round_gate_up_bf16 ? "1" : "0";
  material += "|ridx=";
  material += spec.use_row_indices ? "1" : "0";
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
  const models::TensorSet& tset = *model.artifact.tensors;
  if (b.tensor >= tset.tensors.size()) {
    return internal::fail(
        kStage, ErrorCode::kIntegrity,
        "binding tensor index out of bounds for " + std::string(spec.label));
  }
  const TensorDescriptor& t = tset.tensors[b.tensor];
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

Result<MetalDispatchProgram> select_metal_dispatch_program(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const SegmentConfigOptions& config) {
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
  if (persisted.use_handoff_leases &&
      persisted.handoff_input_buffer_ids.size() != expected_max_tokens) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "persisted Metal dispatch program handoff slot count "
                          "mismatch");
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
        {"output_f32", JsonValue::make_bool(p.output_f32)},
        {"round_gate_up_bf16", JsonValue::make_bool(p.round_gate_up_bf16)},
        {"use_row_indices", JsonValue::make_bool(p.use_row_indices)},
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
    auto pf32 = req_bool(item, "output_f32", file);
    auto prgu = req_bool(item, "round_gate_up_bf16", file);
    auto pridx = req_bool(item, "use_row_indices", file);
    auto ptgm = req_u64(item, "required_threadgroup_memory_bytes", file);
    auto pmow = req_bool(item, "multiple_of_execution_width", file);
    if (!pid || !pkey || !pep || !pin || !pout || !ptg || !plin || !pf32 ||
        !prgu || !pridx || !ptgm || !pmow) {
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
        .output_f32 = *pf32,
        .round_gate_up_bf16 = *prgu,
        .use_row_indices = *pridx,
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

  return prog;
}

}  // namespace metallm::metal::detail
