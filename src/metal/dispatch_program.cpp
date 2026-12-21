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

std::string sha256_str(std::string_view material) {
  return internal::to_hex(internal::sha256(
      std::as_bytes(std::span<const char>(material.data(), material.size()))));
}

std::string compute_pipeline_key(const PipelineSpec& spec,
                                 std::string_view shader_sha256,
                                 const runtime::DeviceCapabilities& device) {
  std::string material;
  material.reserve(256);
  material += "metallm.metal4.pipeline.v2|";
  material += shader_sha256;
  material += "|abi=";
  material += std::to_string(kBindingAbiVersion);
  material += "|entry=";
  material += spec.entry_point;
  material += "|H=";
  material += std::to_string(spec.hidden_size);
  material += "|TG=";
  material += std::to_string(spec.threads_per_group);
  material += "|mow=";
  material += spec.multiple_of_execution_width ? "1" : "0";
  material += "|os=";
  material += device.os_build;
  material += "|os_major=";
  material += std::to_string(device.os_major_version);
  material += "|dev=";
  material += std::to_string(device.registry_id);
  return sha256_str(material);
}

// Reusable binary archive identity: depends ONLY on the compiled pipeline
// descriptors, shader library digest, binding ABI, and target OS/device.
// Independent of RMSNorm epsilon, weight binding indices, batch limit, and
// slot count so compiled binary archives are reused across model variants and
// workload resizes that share the same specialized compute kernels.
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
  material += "metallm.metal4.archive.v2|";
  material += program.shader_library_sha256;
  material += "|abi=";
  material += std::to_string(program.binding_abi_version);
  material += "|os=";
  material += device.os_build;
  material += "|os_major=";
  material += std::to_string(device.os_major_version);
  material += "|dev=";
  material += std::to_string(device.registry_id);
  for (const std::string& pk : sorted_keys) {
    material += "|P:";
    material += pk;
  }
  return sha256_str(material);
}

// Model- and layout-specific dispatch program identity: covers EVERY consumed
// model fact (including exact IEEE-754 epsilon bits and weight binding
// indices), shape, concurrency, slot count, final physical buffer placements,
// and derived dispatch synchronization.
std::string compute_program_key(const MetalDispatchProgram& program,
                                const runtime::DeviceCapabilities& device) {
  const std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(program.epsilon);
  std::string material;
  material.reserve(1024);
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
  material += "|os=";
  material += device.os_build;
  material += "|os_major=";
  material += std::to_string(device.os_major_version);
  material += "|dev=";
  material += std::to_string(device.registry_id);
  material += "|H=";
  material += std::to_string(program.hidden_size);
  material += "|V=";
  material += std::to_string(program.vocab_size);
  material += "|B=";
  material += std::to_string(program.max_batch_tokens);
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
  }
  for (const DispatchStepSpec& d : program.dispatches) {
    material += "|D:";
    material += std::to_string(d.dispatch_index);
    material += ':';
    material += std::to_string(d.pipeline_id);
    material += ':';
    material += d.barrier_before ? "1" : "0";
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

}  // namespace

Result<Qwen3SegmentModelFacts> validate_qwen3_segment_model(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities* device,
    SegmentExecutionMode segment_mode) {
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

  // Verify layer 0 pre-mixer norm semantics directly from the resolved model.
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

  std::optional<std::uint32_t> embed_binding;
  std::optional<std::uint32_t> norm_binding;
  for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
    const models::TensorBinding& b = model.bindings[i];
    if (b.role == models::TensorRole::kTokenEmbedding && !b.layer.has_value()) {
      embed_binding = i;
    } else if (b.role == models::TensorRole::kAttentionNorm &&
               b.layer.has_value() && *b.layer == 0U) {
      norm_binding = i;
    }
  }
  if (!embed_binding.has_value()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "model is missing kTokenEmbedding binding");
  }
  if (!norm_binding.has_value()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "model is missing layer 0 kAttentionNorm binding");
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
  std::string first_uncovered_op;
  for (const runtime::GraphOp& op : graph->ops) {
    if (op.kind == runtime::GraphOpKind::kTokenEmbedding &&
        !op.layer.has_value()) {
      embed_op_id = op.id;
    } else if (op.kind == runtime::GraphOpKind::kNorm && op.layer.has_value() &&
               *op.layer == 0U &&
               op.name.find("attention_norm") != std::string::npos) {
      norm0_op_id = op.id;
    } else if (first_uncovered_op.empty()) {
      first_uncovered_op = op.name;
    }
  }
  if (!embed_op_id.has_value() || !norm0_op_id.has_value()) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "logical graph is missing token embedding or layer 0 attention norm");
  }

  // Production / full-model honesty gate: withhold a runnable plan whenever
  // any model operation lacks registered Metal 4 kernel coverage.
  bool allow_segment = false;
  if (segment_mode == SegmentExecutionMode::kBenchmarkSegment) {
    allow_segment = true;
  }
#ifdef METALLM_DIAGNOSTICS
  if (segment_mode == SegmentExecutionMode::kDiagnosticSegment) {
    allow_segment = true;
  }
#endif
  if (!allow_segment) {
    const std::string missing = first_uncovered_op.empty()
                                    ? "remaining model layers"
                                    : first_uncovered_op;
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "Metal 4 backend currently implements token embedding and layer 0 "
        "input RMSNorm only; uncovered operation '" +
            missing + "' prevents a runnable full-model inference plan");
  }

  return Qwen3SegmentModelFacts{
      .hidden_size = static_cast<std::uint32_t>(model.hidden_size),
      .vocab_size = static_cast<std::uint32_t>(model.vocabulary_size),
      .epsilon = static_cast<float>(norm_spec.epsilon),
      .embed_binding_index = *embed_binding,
      .norm_binding_index = *norm_binding,
      .embed_encoding = emb_t.encoding,
      .norm_encoding = norm_t.encoding,
      .embed_op_id = *embed_op_id,
      .norm0_op_id = *norm0_op_id,
  };
}

Result<MetalDispatchProgram> select_metal_dispatch_program(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    const runtime::ShapeEnvelope& shape, const MetalExecutionOptions& options,
    SegmentExecutionMode segment_mode) {
  auto facts = validate_qwen3_segment_model(model, &device, segment_mode);
  if (!facts) {
    return std::unexpected(facts.error());
  }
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

  // Resolve legal kernel candidates from the private KernelRegistry.
  const KernelEntry* fused = find_matching_kernel(
      KernelOpPattern::kFusedTokenEmbeddingAndPreAttentionRmsNorm,
      facts->embed_encoding, Encoding::kBF16, facts->hidden_size, device);
  const KernelEntry* gather = find_matching_kernel(
      KernelOpPattern::kTokenEmbeddingGather, facts->embed_encoding,
      Encoding::kBF16, facts->hidden_size, device);
  const KernelEntry* rmsnorm = find_matching_kernel(
      KernelOpPattern::kPreAttentionRmsNorm, facts->norm_encoding,
      Encoding::kBF16, facts->hidden_size, device);

  bool use_fused = false;
  switch (options.selection_mode) {
    case KernelSelectionMode::kDefault:
      if (fused != nullptr) {
        use_fused = true;
      } else if (gather != nullptr && rmsnorm != nullptr) {
        use_fused = false;
      } else {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "no compatible Metal 4 kernel covers BF16 hidden_size=" +
                std::to_string(facts->hidden_size));
      }
      break;
    case KernelSelectionMode::kFused:
      if (fused == nullptr) {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "fused Metal 4 embedding+RMSNorm kernel does not cover "
            "hidden_size=" +
                std::to_string(facts->hidden_size) +
                " (requires BF16, multiple of 4, <= 4096)");
      }
      use_fused = true;
      break;
    case KernelSelectionMode::kStandalone:
      if (gather == nullptr || rmsnorm == nullptr) {
        return internal::fail(
            kStage, ErrorCode::kUnsupported,
            "standalone Metal 4 embedding/RMSNorm kernels do not cover "
            "hidden_size=" +
                std::to_string(facts->hidden_size));
      }
      use_fused = false;
      break;
  }

  // Size BOTH live BF16 outputs (residual skip connection + layer 0 norm) per
  // concurrent in-flight submission, plus per-command-slot parameter and token
  // ID shared Metal buffers.
  const auto elems =
      internal::checked_mul(static_cast<std::uint64_t>(max_tokens),
                            static_cast<std::uint64_t>(facts->hidden_size));
  const auto raw_bytes =
      elems ? internal::checked_mul(*elems, 2ULL) : std::nullopt;
  const auto aligned_out_bytes =
      raw_bytes ? internal::align_up(
                      std::max<std::uint64_t>(256ULL, *raw_bytes), 256ULL)
                : std::nullopt;
  const auto token_raw_bytes =
      internal::checked_mul(static_cast<std::uint64_t>(max_tokens),
                            static_cast<std::uint64_t>(sizeof(std::uint32_t)));
  const auto aligned_token_bytes =
      token_raw_bytes
          ? internal::align_up(
                std::max<std::uint64_t>(256ULL, *token_raw_bytes), 256ULL)
          : std::nullopt;
  if (!aligned_out_bytes || !aligned_token_bytes) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "segment buffer size overflows");
  }

  // Diagnostic builds require CPU-visible outputs for tensor export; benchmark
  // and production builds keep both BF16 outputs strictly on device (private).
  const bool outputs_cpu_visible =
      (segment_mode == SegmentExecutionMode::kDiagnosticSegment);

  MetalDispatchProgram program;
  program.format_version = kDispatchProgramFormatVersion;
  program.shader_library_sha256 = std::string(embedded_metallib_sha256());
  program.binding_abi_version = kBindingAbiVersion;
  program.resolved_mode = use_fused ? KernelSelectionMode::kFused
                                    : KernelSelectionMode::kStandalone;
  program.segment_mode = segment_mode;
  program.hidden_size = facts->hidden_size;
  program.vocab_size = facts->vocab_size;
  program.max_batch_tokens = max_tokens;
  program.max_in_flight_submissions = max_in_flight;
  program.command_slots = command_slots;
  program.epsilon = facts->epsilon;
  program.embed_binding_index = facts->embed_binding_index;
  program.norm_binding_index = facts->norm_binding_index;

  const std::int32_t final_dispatch = use_fused ? 0 : 1;
  std::uint32_t next_buf_id = 1;

  // Declare `max_in_flight` physically disjoint live output pairs using
  // physical dispatch lifetimes `[first_dispatch, last_dispatch]`.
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
        .size_bytes = *aligned_out_bytes,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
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
        .size_bytes = *aligned_out_bytes,
        .alignment = 256,
        .first_dispatch = use_fused ? 0 : 1,
        .last_dispatch = final_dispatch,
        .cpu_visible = outputs_cpu_visible,
        .is_live_output = true,
    });
  }

  // Declare per-command-slot shared parameter (256 B) and token-ID buffers in
  // the scratch schedule so `prepare()` allocates them once under the plan's
  // Metal working-set budget and `MetalBatchExecutor` never creates unbudgeted
  // buffers.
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
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = 256ULL,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
        .is_live_output = false,
    });
    program.buffers.push_back(ProgramBufferSpec{
        .buffer_id = toks_id,
        .name = "token_ids_slot_" + std::to_string(s),
        .phase = runtime::ExecutionPhase::kPrefill,
        .role = runtime::ScratchBufferRole::kStaging,
        .slot_index = s,
        .size_bytes = *aligned_token_bytes,
        .alignment = 256,
        .first_dispatch = 0,
        .last_dispatch = final_dispatch,
        .cpu_visible = true,
        .is_live_output = false,
    });
  }

  auto add_pipeline = [&](const KernelEntry& entry) -> std::uint32_t {
    const std::uint32_t tg =
        choose_threads_per_group(entry, facts->hidden_size, device);
    PipelineSpec spec{
        .pipeline_id = static_cast<std::uint32_t>(program.pipelines.size()),
        .pipeline_key = {},
        .entry_point = std::string(entry.entry_point),
        .hidden_size = facts->hidden_size,
        .threads_per_group = tg,
        .required_threadgroup_memory_bytes =
            entry.required_threadgroup_memory_bytes,
        .multiple_of_execution_width = (tg % 32U) == 0U,
    };
    spec.pipeline_key =
        compute_pipeline_key(spec, program.shader_library_sha256, device);
    for (const PipelineSpec& existing : program.pipelines) {
      if (existing.pipeline_key == spec.pipeline_key) {
        return existing.pipeline_id;
      }
    }
    const std::uint32_t id = spec.pipeline_id;
    program.pipelines.push_back(std::move(spec));
    return id;
  };

  const std::uint32_t res0 = program.residual_buffer_ids[0];
  const std::uint32_t norm0 = program.norm_out_buffer_ids[0];
  if (use_fused) {
    const std::uint32_t pid = add_pipeline(*fused);
    program.dispatches.push_back(DispatchStepSpec{
        .dispatch_index = 0,
        .pipeline_id = pid,
        .source_op_ids = {facts->embed_op_id, facts->norm0_op_id},
        .read_buffer_ids = {},
        .write_buffer_ids = {res0, norm0},
        .threads_per_group = program.pipelines[pid].threads_per_group,
        .barrier_before = false,
    });
  } else {
    const std::uint32_t gather_pid = add_pipeline(*gather);
    const std::uint32_t norm_pid = add_pipeline(*rmsnorm);
    program.dispatches.push_back(DispatchStepSpec{
        .dispatch_index = 0,
        .pipeline_id = gather_pid,
        .source_op_ids = {facts->embed_op_id},
        .read_buffer_ids = {},
        .write_buffer_ids = {res0},
        .threads_per_group = program.pipelines[gather_pid].threads_per_group,
        .barrier_before = false,
    });
    program.dispatches.push_back(DispatchStepSpec{
        .dispatch_index = 1,
        .pipeline_id = norm_pid,
        .source_op_ids = {facts->norm0_op_id},
        .read_buffer_ids = {res0},
        .write_buffer_ids = {norm0},
        .threads_per_group = program.pipelines[norm_pid].threads_per_group,
        .barrier_before = false,
    });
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
    const MetalExecutionOptions& options, SegmentExecutionMode segment_mode) {
  auto facts = validate_qwen3_segment_model(model, &device, segment_mode);
  if (!facts) {
    return std::unexpected(facts.error());
  }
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
      persisted.segment_mode != segment_mode) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "persisted Metal dispatch program version, ABI, or "
                          "shader digest mismatch");
  }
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
  if (persisted.hidden_size != facts->hidden_size ||
      persisted.vocab_size != facts->vocab_size ||
      persisted.max_batch_tokens != expected_max_tokens ||
      persisted.max_in_flight_submissions != expected_in_flight ||
      persisted.command_slots != expected_slots ||
      persisted.embed_binding_index != facts->embed_binding_index ||
      persisted.norm_binding_index != facts->norm_binding_index ||
      std::bit_cast<std::uint32_t>(persisted.epsilon) !=
          std::bit_cast<std::uint32_t>(facts->epsilon)) {
    return internal::fail(
        kStage, ErrorCode::kInconsistent,
        "persisted Metal dispatch program does not match model, shape, or "
        "concurrency settings");
  }
  if (persisted.residual_buffer_ids.size() != expected_in_flight ||
      persisted.norm_out_buffer_ids.size() != expected_in_flight ||
      persisted.params_buffer_ids.size() != expected_slots ||
      persisted.token_ids_buffer_ids.size() != expected_slots ||
      persisted.pipelines.empty() || persisted.dispatches.empty()) {
    return internal::fail(kStage, ErrorCode::kInconsistent,
                          "persisted Metal dispatch program buffer or dispatch "
                          "inventory is incomplete");
  }

  // Validate persisted placements match the active plan's `scratch_layout`
  // directly (zero kernel re-selection!).
  std::map<std::uint32_t, const runtime::ScratchPlacement*> layout_by_id;
  for (const runtime::ScratchPlacement& p : scratch_layout.placements) {
    layout_by_id[p.buffer_id] = &p;
  }
  std::map<std::uint32_t, const ProgramBufferSpec*> buf_by_id;
  for (const ProgramBufferSpec& b : persisted.buffers) {
    buf_by_id[b.buffer_id] = &b;
    const auto it = layout_by_id.find(b.buffer_id);
    if (it == layout_by_id.end()) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted Metal buffer missing from active "
                            "ScratchLayoutPlan");
    }
    const runtime::ScratchPlacement& p = *it->second;
    if (p.arena_id != b.arena_id || p.offset != b.offset ||
        p.size_bytes != b.size_bytes || p.cpu_visible != b.cpu_visible) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted Metal buffer placement does not match "
                            "active ScratchLayoutPlan");
    }
  }
  for (const PipelineSpec& p : persisted.pipelines) {
    if (p.pipeline_key !=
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
                          "persisted Metal program or archive key mismatch");
  }

  // Confirm inter-dispatch barriers match physical overlaps in the persisted
  // layout.
  for (std::size_t i = 1; i < persisted.dispatches.size(); ++i) {
    const DispatchStepSpec& cur = persisted.dispatches[i];
    bool needs_barrier = false;
    for (std::size_t prev_i = 0; prev_i < i && !needs_barrier; ++prev_i) {
      const DispatchStepSpec& prev = persisted.dispatches[prev_i];
      for (const std::uint32_t w_id : prev.write_buffer_ids) {
        const auto w_it = buf_by_id.find(w_id);
        if (w_it == buf_by_id.end()) {
          return internal::fail(kStage, ErrorCode::kInconsistent,
                                "dispatch references unknown write buffer");
        }
        for (const std::uint32_t r_id : cur.read_buffer_ids) {
          const auto r_it = buf_by_id.find(r_id);
          if (r_it == buf_by_id.end()) {
            return internal::fail(kStage, ErrorCode::kInconsistent,
                                  "dispatch references unknown read buffer");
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
                                  "dispatch references unknown write buffer");
          }
          if (physical_ranges_overlap(*w_it->second, *cw_it->second)) {
            needs_barrier = true;
            break;
          }
        }
        if (needs_barrier) break;
      }
    }
    if (needs_barrier && !cur.barrier_before) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "persisted Metal dispatch missing required hazard "
                            "barrier");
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
        .whole_buffer_required = false,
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
  const std::uint64_t per_slot_metal =
      planned_command_slot_metal_bytes(program.dispatches.size());

  const auto slot_host = internal::checked_mul(slots, kPerCommandSlotHostBytes);
  const auto slot_metal = internal::checked_mul(slots, per_slot_metal);
  const auto pipe_host = internal::checked_mul(pipes, kPerPipelineHostBytes);
  const auto pipe_metal = internal::checked_mul(pipes, kPerPipelineMetalBytes);
  const auto pipe_transient =
      internal::checked_mul(pipes, kPerPipelineCompileTransientBytes);

  std::uint64_t capture_host_bytes = 0;
#ifdef METALLM_DIAGNOSTICS
  if (program.segment_mode == SegmentExecutionMode::kDiagnosticSegment) {
    // Diagnostic capture retains up to two BF16 tensors (`residual_bf16` +
    // `normalized_bf16`) per concurrent in-flight submission.
    const auto per_row = internal::checked_mul(
        static_cast<std::uint64_t>(program.hidden_size), 2ULL);
    const auto per_tensor =
        per_row ? internal::checked_mul(*per_row, static_cast<std::uint64_t>(
                                                      program.max_batch_tokens))
                : std::nullopt;
    const auto pair_bytes =
        per_tensor ? internal::checked_mul(*per_tensor, 2ULL) : std::nullopt;
    const auto total_cap =
        pair_bytes
            ? internal::checked_mul(
                  *pair_bytes,
                  static_cast<std::uint64_t>(program.max_in_flight_submissions))
            : std::nullopt;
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
        {"hidden_size", JsonValue::make_unsigned(p.hidden_size)},
        {"threads_per_group", JsonValue::make_unsigned(p.threads_per_group)},
        {"required_threadgroup_memory_bytes",
         JsonValue::make_unsigned(p.required_threadgroup_memory_bytes)},
        {"multiple_of_execution_width",
         JsonValue::make_bool(p.multiple_of_execution_width)},
    }));
  }

  std::vector<JsonValue> dispatches_json;
  dispatches_json.reserve(program.dispatches.size());
  for (const DispatchStepSpec& d : program.dispatches) {
    dispatches_json.push_back(JsonValue::make_object({
        {"dispatch_index", JsonValue::make_unsigned(d.dispatch_index)},
        {"pipeline_id", JsonValue::make_unsigned(d.pipeline_id)},
        {"source_op_ids", make_u32_array(d.source_op_ids)},
        {"read_buffer_ids", make_u32_array(d.read_buffer_ids)},
        {"write_buffer_ids", make_u32_array(d.write_buffer_ids)},
        {"threads_per_group", JsonValue::make_unsigned(d.threads_per_group)},
        {"barrier_before", JsonValue::make_bool(d.barrier_before)},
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
      {"hidden_size", JsonValue::make_unsigned(program.hidden_size)},
      {"vocab_size", JsonValue::make_unsigned(program.vocab_size)},
      {"max_batch_tokens", JsonValue::make_unsigned(program.max_batch_tokens)},
      {"max_in_flight_submissions",
       JsonValue::make_unsigned(program.max_in_flight_submissions)},
      {"command_slots", JsonValue::make_unsigned(program.command_slots)},
      {"epsilon_bits", JsonValue::make_unsigned(eps_bits)},
      {"embed_binding_index",
       JsonValue::make_unsigned(program.embed_binding_index)},
      {"norm_binding_index",
       JsonValue::make_unsigned(program.norm_binding_index)},
      {"residual_buffer_ids", make_u32_array(program.residual_buffer_ids)},
      {"norm_out_buffer_ids", make_u32_array(program.norm_out_buffer_ids)},
      {"params_buffer_ids", make_u32_array(program.params_buffer_ids)},
      {"token_ids_buffer_ids", make_u32_array(program.token_ids_buffer_ids)},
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
  auto hidden = req_u64(*parsed, "hidden_size", file);
  auto vocab = req_u64(*parsed, "vocab_size", file);
  auto max_batch = req_u64(*parsed, "max_batch_tokens", file);
  auto max_if = req_u64(*parsed, "max_in_flight_submissions", file);
  auto slots = req_u64(*parsed, "command_slots", file);
  auto eps_bits = req_u64(*parsed, "epsilon_bits", file);
  auto emb_idx = req_u64(*parsed, "embed_binding_index", file);
  auto norm_idx = req_u64(*parsed, "norm_binding_index", file);
  if (!ver || !key || !arc_key || !arc_rel || !sha || !abi || !mode || !seg ||
      !hidden || !vocab || !max_batch || !max_if || !slots || !eps_bits ||
      !emb_idx || !norm_idx) {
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
  auto params_ids = parse_u32_vec(*parsed, "params_buffer_ids");
  auto toks_ids = parse_u32_vec(*parsed, "token_ids_buffer_ids");
  if (!res_ids || !norm_ids || !params_ids || !toks_ids) {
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
  prog.hidden_size = static_cast<std::uint32_t>(*hidden);
  prog.vocab_size = static_cast<std::uint32_t>(*vocab);
  prog.max_batch_tokens = static_cast<std::uint32_t>(*max_batch);
  prog.max_in_flight_submissions = static_cast<std::uint32_t>(*max_if);
  prog.command_slots = static_cast<std::uint32_t>(*slots);
  prog.epsilon = std::bit_cast<float>(static_cast<std::uint32_t>(*eps_bits));
  prog.embed_binding_index = static_cast<std::uint32_t>(*emb_idx);
  prog.norm_binding_index = static_cast<std::uint32_t>(*norm_idx);
  prog.residual_buffer_ids = std::move(*res_ids);
  prog.norm_out_buffer_ids = std::move(*norm_ids);
  prog.params_buffer_ids = std::move(*params_ids);
  prog.token_ids_buffer_ids = std::move(*toks_ids);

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
    auto bcpu = req_bool(item, "cpu_visible", file);
    auto blive = req_bool(item, "is_live_output", file);
    auto barena = req_u64(item, "arena_id", file);
    auto boff = req_u64(item, "offset", file);
    if (!bid || !bname || !bphase || !brole || !bslot || !bsz || !bal || !bfd ||
        !bld || !bcpu || !blive || !barena || !boff) {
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
    auto ph = req_u64(item, "hidden_size", file);
    auto ptg = req_u64(item, "threads_per_group", file);
    auto ptgm = req_u64(item, "required_threadgroup_memory_bytes", file);
    auto pmow = req_bool(item, "multiple_of_execution_width", file);
    if (!pid || !pkey || !pep || !ph || !ptg || !ptgm || !pmow) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "malformed pipeline entry in dispatch program",
                            std::string(file));
    }
    prog.pipelines.push_back(PipelineSpec{
        .pipeline_id = static_cast<std::uint32_t>(*pid),
        .pipeline_key = std::move(*pkey),
        .entry_point = std::move(*pep),
        .hidden_size = static_cast<std::uint32_t>(*ph),
        .threads_per_group = static_cast<std::uint32_t>(*ptg),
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
    auto dpid = req_u64(item, "pipeline_id", file);
    auto dops = parse_u32_vec(item, "source_op_ids");
    auto dr = parse_u32_vec(item, "read_buffer_ids");
    auto dw = parse_u32_vec(item, "write_buffer_ids");
    auto dtg = req_u64(item, "threads_per_group", file);
    auto dbar = req_bool(item, "barrier_before", file);
    if (!didx || !dpid || !dops || !dr || !dw || !dtg || !dbar) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "malformed dispatch entry in dispatch program",
                            std::string(file));
    }
    prog.dispatches.push_back(DispatchStepSpec{
        .dispatch_index = static_cast<std::uint32_t>(*didx),
        .pipeline_id = static_cast<std::uint32_t>(*dpid),
        .source_op_ids = std::move(*dops),
        .read_buffer_ids = std::move(*dr),
        .write_buffer_ids = std::move(*dw),
        .threads_per_group = static_cast<std::uint32_t>(*dtg),
        .barrier_before = *dbar,
    });
  }

  return prog;
}

}  // namespace metallm::metal::detail
