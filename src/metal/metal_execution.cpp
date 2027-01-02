#include <dispatch/dispatch.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "metal/metal_internal.hpp"
#include "metal/segment_benchmark.hpp"
#include "metallm/metal/runtime.hpp"

namespace metallm::metal {

namespace detail {

namespace {

std::string ns_error_detail(const NS::Error* err) {
  if (err == nullptr || err->localizedDescription() == nullptr ||
      err->localizedDescription()->utf8String() == nullptr) {
    return "unknown Metal error";
  }
  return err->localizedDescription()->utf8String();
}

}  // namespace

Result<void> validate_compiled_pipeline_limits(
    const MTL::ComputePipelineState& pso, const PipelineSpec& spec,
    const MTL::Device& device, Stage stage) {
  if (pso.maxTotalThreadsPerThreadgroup() < spec.threads_per_group) {
    return internal::fail(
        stage, ErrorCode::kUnsupported,
        "compiled pipeline '" + spec.entry_point +
            "' maxTotalThreadsPerThreadgroup (" +
            std::to_string(pso.maxTotalThreadsPerThreadgroup()) +
            ") is below required threads_per_group (" +
            std::to_string(spec.threads_per_group) + ")");
  }
  if (spec.multiple_of_execution_width &&
      (spec.threads_per_group % pso.threadExecutionWidth()) != 0U) {
    return internal::fail(stage, ErrorCode::kUnsupported,
                          "compiled pipeline '" + spec.entry_point +
                              "' threadExecutionWidth (" +
                              std::to_string(pso.threadExecutionWidth()) +
                              ") does not divide threads_per_group (" +
                              std::to_string(spec.threads_per_group) + ")");
  }
  if (pso.staticThreadgroupMemoryLength() >
      device.maxThreadgroupMemoryLength()) {
    return internal::fail(
        stage, ErrorCode::kUnsupported,
        "compiled pipeline '" + spec.entry_point +
            "' static threadgroup memory exceeds device limit");
  }
  return {};
}

Result<OwnedMtl<MTL::Library>> load_bundled_metallib(MTL::Device& device) {
  const std::span<const std::byte> bytes = embedded_metallib_bytes();
  if (bytes.empty()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kNotFound,
        "bundled Metal kernel library is unavailable in this host-only build");
  }
  dispatch_data_t data = ::dispatch_data_create(
      bytes.data(), bytes.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  if (data == nullptr) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "could not wrap embedded Metal library bytes");
  }
  NS::Error* ns_err = nullptr;
  auto lib = own_mtl(device.newLibrary(data, &ns_err));
  ::dispatch_release(data);
  if (!lib) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "failed to load bundled Metal kernel library: " +
                              ns_error_detail(ns_err));
  }
  return lib;
}

Result<OwnedMtl<MTL4::ComputePipelineDescriptor>> make_compute_pipeline_desc(
    const PipelineSpec& spec, MTL::Library* library) {
  auto lib_fn = own_mtl(MTL4::LibraryFunctionDescriptor::alloc()->init());
  if (!lib_fn) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTL4LibraryFunctionDescriptor");
  }
  lib_fn->setLibrary(library);
  lib_fn->setName(
      NS::String::string(spec.entry_point.c_str(), NS::UTF8StringEncoding));

  auto pipe_desc = own_mtl(MTL4::ComputePipelineDescriptor::alloc()->init());
  if (!pipe_desc) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTL4ComputePipelineDescriptor");
  }
  if (spec.has_no_constants) {
    pipe_desc->setComputeFunctionDescriptor(lib_fn.get());
  } else {
    auto constants = own_mtl(MTL::FunctionConstantValues::alloc()->init());
    if (!constants) {
      return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                            "failed to allocate MTLFunctionConstantValues");
    }
    if (spec.has_attention_constants) {
      constants->setConstantValue(&spec.attn_num_q_heads, MTL::DataTypeUInt,
                                  kFcAttnNumQHeads);
      constants->setConstantValue(&spec.attn_num_kv_heads, MTL::DataTypeUInt,
                                  kFcAttnNumKvHeads);
      constants->setConstantValue(&spec.attn_head_dim, MTL::DataTypeUInt,
                                  kFcAttnHeadDim);
      constants->setConstantValue(&spec.attn_rope_dim, MTL::DataTypeUInt,
                                  kFcAttnRopeDim);
      constants->setConstantValue(&spec.attn_rope_freq_dim, MTL::DataTypeUInt,
                                  kFcAttnRopeFreqDim);
      constants->setConstantValue(&spec.attn_q_norm_kind, MTL::DataTypeUInt,
                                  kFcAttnQNormKind);
      constants->setConstantValue(&spec.attn_k_norm_kind, MTL::DataTypeUInt,
                                  kFcAttnKNormKind);
      constants->setConstantValue(&spec.attn_v_norm_kind, MTL::DataTypeUInt,
                                  kFcAttnVNormKind);
      constants->setConstantValue(&spec.attn_kv_encoding, MTL::DataTypeUInt,
                                  kFcAttnKvEncoding);
      constants->setConstantValue(&spec.attn_page_tokens, MTL::DataTypeUInt,
                                  kFcAttnPageTokens);
      constants->setConstantValue(&spec.threads_per_group, MTL::DataTypeUInt,
                                  kFcAttnThreadsPerGroup);
      constants->setConstantValue(&spec.attn_queries_per_simd,
                                  MTL::DataTypeUInt, kFcAttnQueriesPerSimd);
    } else if (spec.has_output_sampling_constants) {
      constants->setConstantValue(&spec.input_dim, MTL::DataTypeUInt,
                                  kFcOutputDim0);
      constants->setConstantValue(&spec.output_block_width, MTL::DataTypeUInt,
                                  kFcOutputBlockWidth);
      constants->setConstantValue(&spec.threads_per_group, MTL::DataTypeUInt,
                                  kFcOutputThreadsPerGroup);
      constants->setConstantValue(&spec.output_topk_cap, MTL::DataTypeUInt,
                                  kFcOutputTopKCap);
    } else {
      constants->setConstantValue(&spec.input_dim, MTL::DataTypeUInt,
                                  kFcInputDim);
      constants->setConstantValue(&spec.threads_per_group, MTL::DataTypeUInt,
                                  kFcThreadsPerGroup);
      if (spec.has_linear_constants) {
        constants->setConstantValue(&spec.output_dim, MTL::DataTypeUInt,
                                    kFcOutputDim);
        constants->setConstantValue(&spec.output_f32, MTL::DataTypeBool,
                                    kFcOutputF32);
        constants->setConstantValue(&spec.round_gate_up_bf16, MTL::DataTypeBool,
                                    kFcRoundGateUpBf16);
        constants->setConstantValue(&spec.use_row_indices, MTL::DataTypeBool,
                                    kFcUseRowIndices);
        constants->setConstantValue(&spec.add_residual, MTL::DataTypeBool,
                                    kFcAddResidual);
      }
    }

    auto spec_fn =
        own_mtl(MTL4::SpecializedFunctionDescriptor::alloc()->init());
    if (!spec_fn) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kResourceExhausted,
          "failed to allocate MTL4SpecializedFunctionDescriptor");
    }
    spec_fn->setFunctionDescriptor(lib_fn.get());
    spec_fn->setConstantValues(constants.get());
    pipe_desc->setComputeFunctionDescriptor(spec_fn.get());
  }
  pipe_desc->setMaxTotalThreadsPerThreadgroup(spec.threads_per_group);
  pipe_desc->setThreadGroupSizeIsMultipleOfThreadExecutionWidth(
      spec.multiple_of_execution_width);
  return pipe_desc;
}

}  // namespace detail

namespace {

using detail::kBindingAbiVersion;
using detail::kImplementationVersion;
using detail::MetalDispatchProgram;
using detail::own_mtl;
using detail::OwnedMtl;
using detail::PipelineSpec;
using detail::PreparedMetalProgramAsset;
using detail::SegmentConfigOptions;
using detail::SegmentExecutionMode;
using detail::SegmentWorkloadKind;

std::string_view workload_slug(SegmentWorkloadKind wl) noexcept {
  switch (wl) {
    case SegmentWorkloadKind::kNone:
      return "none";
    case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      return "qwen3-embed-norm0";
    case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      return "qwen3-embed-norm0-qkv";
    case SegmentWorkloadKind::kQwen3Layer0Qkv:
      return "qwen3-qkv";
    case SegmentWorkloadKind::kQwen3Layer0AttentionOutput:
      return "qwen3-attn-out";
    case SegmentWorkloadKind::kQwen3Layer0GateUp:
      return "qwen3-gate-up";
    case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu:
      return "qwen3-gate-up-sep-swiglu";
    case SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu:
      return "qwen3-gate-up-fused-swiglu";
    case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown:
      return "qwen3-fused-swiglu-down";
    case SegmentWorkloadKind::kQwen3Layer0Down:
      return "qwen3-down";
    case SegmentWorkloadKind::kQwen3TiedVocabulary:
      return "qwen3-tied-vocab";
    case SegmentWorkloadKind::kLayerAttention:
      return "layer-attn";
    case SegmentWorkloadKind::kEmbeddingToLayerAttention:
      return "embed-layer-attn";
    case SegmentWorkloadKind::kDecoderStack:
      return "decoder-stack";
    case SegmentWorkloadKind::kFullModel:
      return "full-model";
  }
  return "none";
}

std::string_view linear_variant_slug(
    benchmark_internal::BenchmarkLinearVariant lv) noexcept {
  switch (lv) {
    case benchmark_internal::BenchmarkLinearVariant::kPolicy:
      return "policy";
    case benchmark_internal::BenchmarkLinearVariant::kForceVector:
      return "vec";
    case benchmark_internal::BenchmarkLinearVariant::kForceTensorOps:
      return "to";
  }
  return "policy";
}

std::string build_impl_id(const SegmentConfigOptions& cfg) {
  if (cfg.segment_mode == SegmentExecutionMode::kScopedDecoderStack) {
    std::string id =
        "metal4-decoder-k" + std::to_string(cfg.base.decoder_layer_count);
    id += "-";
    id += kernel_selection_mode_name(cfg.base.selection_mode);
    id += "-";
    id += decoder_residual_mode_name(cfg.base.decoder_residual_mode);
    id += "-";
    id += attention_decode_mode_name(cfg.base.attention_decode_mode);
    if (cfg.base.decoder_layers_per_command_buffer > 0U) {
      id += "-cb" + std::to_string(cfg.base.decoder_layers_per_command_buffer);
    }
    return id;
  }
  if (cfg.segment_mode == SegmentExecutionMode::kScopedAttentionSegment) {
    std::string id = "metal4-";
    id += workload_slug(cfg.workload);
    id += "-l" + std::to_string(cfg.base.attention_layer_index);
    id += "-";
    id += kernel_selection_mode_name(cfg.base.selection_mode);
    id += "-";
    id += attention_decode_mode_name(cfg.base.attention_decode_mode);
    return id;
  }
  if (cfg.segment_mode == SegmentExecutionMode::kBenchmarkSegment) {
    std::string id = "metal4-bench-";
    id += workload_slug(cfg.workload);
    if (detail::workload_is_attention(cfg.workload)) {
      id += "-l" + std::to_string(cfg.base.attention_layer_index);
      id += "-";
      id += attention_decode_mode_name(cfg.base.attention_decode_mode);
    } else if (detail::workload_is_decoder(cfg.workload)) {
      id += "-k" + std::to_string(cfg.base.decoder_layer_count);
      id += "-";
      id += decoder_residual_mode_name(cfg.base.decoder_residual_mode);
      id += "-";
      id += attention_decode_mode_name(cfg.base.attention_decode_mode);
      if (cfg.base.decoder_layers_per_command_buffer > 0U) {
        id +=
            "-cb" + std::to_string(cfg.base.decoder_layers_per_command_buffer);
      }
    }
    if (cfg.use_handoff_leases) {
      id += "-handoff";
    }
    id += "-";
    id += kernel_selection_mode_name(cfg.base.selection_mode);
    if (cfg.linear_variant !=
        benchmark_internal::BenchmarkLinearVariant::kPolicy) {
      id += "-";
      id += linear_variant_slug(cfg.linear_variant);
    }
    return id;
  }
#ifdef METALLM_DIAGNOSTICS
  if (cfg.segment_mode == SegmentExecutionMode::kDiagnosticSegment) {
    std::string id = "metal4-diag-";
    id += workload_slug(cfg.workload);
    if (detail::workload_is_attention(cfg.workload)) {
      id += "-l" + std::to_string(cfg.base.attention_layer_index);
      id += "-";
      id += attention_decode_mode_name(cfg.base.attention_decode_mode);
    } else if (detail::workload_is_decoder(cfg.workload)) {
      id += "-k" + std::to_string(cfg.base.decoder_layer_count);
      id += "-";
      id += decoder_residual_mode_name(cfg.base.decoder_residual_mode);
      id += "-";
      id += attention_decode_mode_name(cfg.base.attention_decode_mode);
      if (cfg.base.decoder_layers_per_command_buffer > 0U) {
        id +=
            "-cb" + std::to_string(cfg.base.decoder_layers_per_command_buffer);
      }
    }
    if (cfg.use_handoff_leases) {
      id += "-handoff";
    }
    id += "-";
    id += kernel_selection_mode_name(cfg.base.selection_mode);
    return id;
  }
#endif
  return "metal4";
}

struct FileIdentity {
  std::uint64_t dev = 0;
  std::uint64_t ino = 0;
  std::uint64_t size = 0;
  std::int64_t mtime_sec = 0;
  std::int64_t mtime_nsec = 0;
  friend bool operator==(const FileIdentity&, const FileIdentity&) = default;
};

std::optional<FileIdentity> stat_regular_file(
    const std::filesystem::path& path) noexcept {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return std::nullopt;
  }
  return FileIdentity{
      .dev = static_cast<std::uint64_t>(st.st_dev),
      .ino = static_cast<std::uint64_t>(st.st_ino),
      .size = static_cast<std::uint64_t>(st.st_size),
      .mtime_sec = static_cast<std::int64_t>(st.st_mtimespec.tv_sec),
      .mtime_nsec = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec),
  };
}

struct VerifiedAssetCacheKey {
  std::string asset_key;
  std::filesystem::path derived_root;
  FileIdentity manifest_file;
  FileIdentity archive_file;
  std::uint64_t device_registry_id = 0;
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  friend bool operator==(const VerifiedAssetCacheKey&,
                         const VerifiedAssetCacheKey&) = default;
};

Result<std::shared_ptr<const PreparedMetalProgramAsset>>
load_and_verify_archive_asset(std::string asset_key, MetalDispatchProgram prog,
                              const std::filesystem::path& archive_path,
                              MTL::Device& device, MTL::Library* library,
                              const std::stop_token& stop, Stage stage) {
  const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
  const NS::String* ns_path =
      NS::String::string(archive_path.c_str(), NS::UTF8StringEncoding);
  const NS::URL* url = NS::URL::fileURLWithPath(ns_path);
  NS::Error* ns_err = nullptr;
  auto archive = own_mtl(device.newArchive(url, &ns_err));
  if (!archive) {
    std::string msg = "failed to open Metal 4 pipeline archive";
    if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
      msg += ": ";
      msg += ns_err->localizedDescription()->utf8String();
    }
    return internal::fail(stage, ErrorCode::kIntegrity, std::move(msg),
                          archive_path.string());
  }

  std::vector<OwnedMtl<MTL::ComputePipelineState>> bound_pipelines;
  bound_pipelines.reserve(prog.pipelines.size());
  for (const PipelineSpec& spec : prog.pipelines) {
    if (stop.stop_requested()) {
      return internal::fail(stage, ErrorCode::kCancelled,
                            "Metal 4 pipeline binding was cancelled");
    }
    auto desc = detail::make_compute_pipeline_desc(spec, library);
    if (!desc) {
      return std::unexpected(internal::restage(desc.error(), stage));
    }
    ns_err = nullptr;
    auto pso = own_mtl(archive->newComputePipelineState(desc->get(), &ns_err));
    if (!pso) {
      std::string msg = "Metal 4 archive miss or incompatible pipeline '" +
                        spec.entry_point + "'";
      if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
        msg += ": ";
        msg += ns_err->localizedDescription()->utf8String();
      }
      return internal::fail(stage, ErrorCode::kIntegrity, std::move(msg),
                            archive_path.string());
    }
    if (auto ok = detail::validate_compiled_pipeline_limits(*pso, spec, device,
                                                            stage);
        !ok) {
      return std::unexpected(ok.error());
    }
    bound_pipelines.push_back(std::move(pso));
  }

  return std::make_shared<PreparedMetalProgramAsset>(
      std::move(asset_key), std::move(prog), std::move(archive),
      std::move(bound_pipelines));
}

bool archive_has_all_pipelines(const std::filesystem::path& archive_path,
                               const std::vector<PipelineSpec>& pipelines,
                               MTL::Device& device, MTL::Library* library) {
  if (!stat_regular_file(archive_path).has_value()) {
    return false;
  }
  MetalDispatchProgram tmp;
  tmp.pipelines = pipelines;
  auto loaded = load_and_verify_archive_asset(
      "verify", std::move(tmp), archive_path, device, library,
      std::stop_token{}, Stage::kPlanning);
  return loaded.has_value();
}

bool manifest_matches_program(const std::filesystem::path& manifest_path,
                              const MetalDispatchProgram& expected) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(manifest_path, ec) || ec) {
    return false;
  }
  auto text = internal::read_file(manifest_path, 16U << 20U, Stage::kPlanning);
  if (!text) {
    return false;
  }
  auto parsed = detail::parse_dispatch_program(*text, manifest_path.string());
  if (!parsed) {
    return false;
  }
  return parsed->program_key == expected.program_key &&
         parsed->archive_key == expected.archive_key &&
         parsed->archive_relpath == expected.archive_relpath &&
         parsed->shader_library_sha256 == expected.shader_library_sha256 &&
         parsed->binding_abi_version == expected.binding_abi_version &&
         parsed->resolved_mode == expected.resolved_mode &&
         parsed->segment_mode == expected.segment_mode &&
         parsed->workload == expected.workload &&
         parsed->linear_variant == expected.linear_variant &&
         parsed->hidden_size == expected.hidden_size &&
         parsed->vocab_size == expected.vocab_size &&
         parsed->max_batch_tokens == expected.max_batch_tokens &&
         parsed->external_input_rows == expected.external_input_rows &&
         parsed->use_handoff_leases == expected.use_handoff_leases &&
         parsed->max_in_flight_submissions ==
             expected.max_in_flight_submissions &&
         parsed->command_slots == expected.command_slots &&
         std::bit_cast<std::uint32_t>(parsed->epsilon) ==
             std::bit_cast<std::uint32_t>(expected.epsilon) &&
         parsed->embed_binding_index == expected.embed_binding_index &&
         parsed->norm_binding_index == expected.norm_binding_index &&
         parsed->pipelines.size() == expected.pipelines.size() &&
         parsed->dispatches.size() == expected.dispatches.size();
}

struct SelectionCacheKey {
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  std::uint64_t device_registry_id = 0;
  std::string os_build;
  std::uint32_t os_major = 0;
  std::uint32_t os_minor = 0;
  std::uint32_t max_sequences = 0;
  std::uint32_t max_batch_tokens = 0;
  std::uint64_t max_context_tokens = 0;
  std::uint64_t metal_scratch_budget_bytes = 0;
  friend bool operator==(const SelectionCacheKey&,
                         const SelectionCacheKey&) = default;
};

Result<void> maybe_add_concat_transform(
    const models::ResolvedModel& model,
    const runtime::DeviceCapabilities& device,
    std::span<const std::uint32_t> binding_indices,
    std::span<const std::string_view> role_names, std::string_view param_tag,
    runtime::ExecutionRequirements& req, std::uint32_t& next_tx_id) {
  if (detail::bindings_are_contiguous_aligned_source(
          model, binding_indices, device.max_buffer_length)) {
    // Compatible contiguous 8-byte aligned source ranges: bind directly with
    // zero derived copy.
    return {};
  }
  if (!model.artifact.tensors.has_value()) {
    return internal::fail(Stage::kPlanning, ErrorCode::kInvalidArgument,
                          "resolved model has no tensor inventory");
  }
  const models::TensorSet& tset = *model.artifact.tensors;
  runtime::TransformOutputSpec spec;
  spec.id = next_tx_id++;
  spec.output_encoding = Encoding::kBF16;
  spec.alignment = 256;
  spec.parameters = "concat_bf16_rows:" + std::string(param_tag);
  spec.inputs.reserve(binding_indices.size());

  std::uint64_t total_bytes = 0;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint64_t> lengths;
  offsets.reserve(binding_indices.size());
  lengths.reserve(binding_indices.size());

  for (std::size_t i = 0; i < binding_indices.size(); ++i) {
    const models::TensorBinding& b = model.bindings[binding_indices[i]];
    if (b.view.has_value()) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kUnsupported,
          "combined BF16 weight transform requires dense unviewed tensors");
    }
    const TensorDescriptor& t = tset.tensors[b.tensor];
    const std::uint64_t in_len = t.byte_extent;
    const auto next_total = internal::checked_add(total_bytes, in_len);
    if (!next_total) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kLimitExceeded,
          "combined BF16 weight transform byte size overflow");
    }
    spec.inputs.push_back(runtime::TransformInput{
        .name = std::string(role_names[i]),
        .tensor = b.tensor,
        .byte_offset = 0ULL,
        .byte_length = 0ULL,
    });
    offsets.push_back(total_bytes);
    lengths.push_back(in_len);
    total_bytes = *next_total;
  }
  spec.output_bytes = total_bytes;
  req.transforms.push_back(std::move(spec));

  // Point each binding's primary WeightPlacement to its view inside the
  // combined TransformOutputSpec.
  for (std::size_t i = 0; i < binding_indices.size(); ++i) {
    const std::uint32_t target_bi = binding_indices[i];
    for (runtime::WeightPlacement& wp : req.weights) {
      if (wp.binding == target_bi && !wp.auxiliary_name.has_value()) {
        wp.kind = runtime::WeightPlacement::Kind::kTransformed;
        wp.transform_output = req.transforms.back().id;
        wp.view_offset = offsets[i];
        wp.view_length = lengths[i];
        break;
      }
    }
  }
  return {};
}

class MetalExecutionImplementation final
    : public runtime::ExecutionImplementation {
 public:
  explicit MetalExecutionImplementation(SegmentConfigOptions config)
      : config_(config), id_(build_impl_id(config)) {}

  std::string_view id() const override { return id_; }
  std::uint32_t version() const override { return kImplementationVersion; }

  std::string backend_compatibility_key(
      const runtime::DeviceCapabilities& device) const override {
    int max_apple = 0;
    for (const int fam : device.apple_families) {
      max_apple = std::max(max_apple, fam);
    }
    const std::uint32_t slots =
        config_.base.command_slots == 0
            ? std::max<std::uint32_t>(2U,
                                      config_.base.max_in_flight_submissions)
            : config_.base.command_slots;
    std::string key(id_);
    key += "@v";
    key += std::to_string(kImplementationVersion);
    key += ":abi=";
    key += std::to_string(kBindingAbiVersion);
    key += ":wl=";
    key += workload_slug(config_.workload);
    key += ":lv=";
    key += linear_variant_slug(config_.linear_variant);
    key += ":mode=";
    key += kernel_selection_mode_name(config_.base.selection_mode);
    key += ":if=";
    key += std::to_string(config_.base.max_in_flight_submissions);
    key += ":slots=";
    key += std::to_string(slots);
    key += ":exr=";
    key += std::to_string(config_.external_input_rows);
    key += ":ridx=";
    key += config_.use_row_indices ? "1" : "0";
    key += ":minb=";
    key += config_.minimal_legal_backing ? "1" : "0";
    if (detail::workload_is_attention(config_.workload)) {
      key += ":al=";
      key += std::to_string(config_.base.attention_layer_index);
      key += ":adm=";
      key += attention_decode_mode_name(config_.base.attention_decode_mode);
      key += ":kvc=";
      key += std::to_string(
          static_cast<std::uint32_t>(config_.base.kv_cache_encoding));
      key += ":kva=";
      key += std::to_string(
          static_cast<std::uint32_t>(config_.base.kv_cache_access));
      key += ":ain=";
      key += std::to_string(config_.base.attention_input_rows);
      key += ":ash=";
      key += config_.base.share_attention_output_buffer ? "1" : "0";
      key += ":asp=";
      key += std::to_string(config_.base.split_kv_partitions);
      key += ":aqps=";
      key += std::to_string(config_.attention_queries_per_simd_override);
      key += ":apv=";
      key += std::to_string(config_.attention_prefill_variant_override);
      key += ":asmc=";
      key += std::to_string(config_.split_kv_min_context_override);
    } else if (detail::workload_is_decoder(config_.workload)) {
      key += ":dl=";
      key += std::to_string(config_.base.decoder_layer_count);
      key += ":drm=";
      key += decoder_residual_mode_name(config_.base.decoder_residual_mode);
      key += ":dcb=";
      key += std::to_string(config_.base.decoder_layers_per_command_buffer);
      key += ":dsh=";
      key += config_.base.share_decoder_output_buffer ? "1" : "0";
      key += ":adm=";
      key += attention_decode_mode_name(config_.base.attention_decode_mode);
      key += ":kvc=";
      key += std::to_string(
          static_cast<std::uint32_t>(config_.base.kv_cache_encoding));
      key += ":kva=";
      key += std::to_string(
          static_cast<std::uint32_t>(config_.base.kv_cache_access));
      key += ":asp=";
      key += std::to_string(config_.base.split_kv_partitions);
      key += ":aqps=";
      key += std::to_string(config_.attention_queries_per_simd_override);
      key += ":apv=";
      key += std::to_string(config_.attention_prefill_variant_override);
      key += ":asmc=";
      key += std::to_string(config_.split_kv_min_context_override);
      if (detail::workload_is_full_model(config_.workload)) {
        key += ":onm=";
        key += output_norm_mode_name(config_.base.output_norm_mode);
        key += ":skm=";
        key += sampling_kernel_mode_name(config_.base.sampling_kernel_mode);
        key += ":ret=";
        key += config_.base.enable_retained_logits ? "1" : "0";
        key += ":rets=";
        key += std::to_string(config_.base.max_retained_logits_slots);
        key += ":dla=";
        key += config_.base.enable_decode_lookahead ? "1" : "0";
#ifdef METALLM_DIAGNOSTICS
        key += ":capl=";
        key += config_.base.capture_full_model_logits ? "1" : "0";
#endif
      }
#ifdef METALLM_DIAGNOSTICS
      if (config_.base.diagnostic_capture_layer != UINT32_MAX) {
        key += ":dcap=";
        key += std::to_string(config_.base.diagnostic_capture_layer);
      }
#endif
    }
    key += ":shader=";
    key += detail::embedded_metallib_sha256().substr(0, 16);
    key += ":os=";
    key += device.os_build.empty() ? "unknown-os" : device.os_build;
    key += ":os_version=";
    key += std::to_string(device.os_major_version);
    key += ".";
    key += std::to_string(device.os_minor_version);
    key += ":m4=";
    key += device.supports_metal4 ? "1" : "0";
    key += ":apple=";
    key += std::to_string(max_apple);
    return key;
  }

  Result<runtime::ExecutionRequirements> requirements(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device) const override {
    if (detail::workload_is_decoder(config_.workload)) {
      auto facts =
          detail::validate_decoder_stack_model(model, &device, config_);
      if (!facts) {
        return std::unexpected(facts.error());
      }
      runtime::ExecutionRequirements req;
      req.weights.reserve(model.bindings.size());
      for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
        req.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = std::nullopt,
            .kind = runtime::WeightPlacement::Kind::kSourceBytes,
        });
        for (const models::AuxiliaryTensorRef& aux :
             model.bindings[i].auxiliaries) {
          req.weights.push_back(runtime::WeightPlacement{
              .binding = i,
              .auxiliary_name = aux.name,
              .kind = runtime::WeightPlacement::Kind::kSourceBytes,
          });
        }
      }

      std::uint32_t next_tx_id = 1U;
      for (const detail::DecoderLayerFacts& lf : facts->layers) {
        const std::string ltag =
            "layer" + std::to_string(lf.attention.layer_index);
        if (lf.attention.value_reuses_key_projection) {
          const std::array<std::uint32_t, 2> qk_b = {
              lf.attention.q_binding_index, lf.attention.k_binding_index};
          const std::array<std::string_view, 2> qk_names = {"q", "k"};
          if (auto ok = maybe_add_concat_transform(
                  model, device, qk_b, qk_names, ltag + "_qk", req, next_tx_id);
              !ok) {
            return std::unexpected(ok.error());
          }
        } else {
          const std::array<std::uint32_t, 3> qkv_b = {
              lf.attention.q_binding_index, lf.attention.k_binding_index,
              lf.attention.v_binding_index};
          const std::array<std::string_view, 3> qkv_names = {"q", "k", "v"};
          if (auto ok =
                  maybe_add_concat_transform(model, device, qkv_b, qkv_names,
                                             ltag + "_qkv", req, next_tx_id);
              !ok) {
            return std::unexpected(ok.error());
          }
        }
        const std::array<std::uint32_t, 1> o_b = {lf.attention.o_binding_index};
        const std::array<std::string_view, 1> o_names = {"o"};
        if (auto ok = maybe_add_concat_transform(model, device, o_b, o_names,
                                                 ltag + "_o_aligned", req,
                                                 next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        const std::array<std::uint32_t, 2> gu_b = {lf.gate_binding_index,
                                                   lf.up_binding_index};
        const std::array<std::string_view, 2> gu_names = {"gate", "up"};
        if (auto ok =
                maybe_add_concat_transform(model, device, gu_b, gu_names,
                                           ltag + "_gate_up", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        const std::array<std::uint32_t, 1> d_b = {lf.down_binding_index};
        const std::array<std::string_view, 1> d_names = {"down"};
        if (auto ok = maybe_add_concat_transform(model, device, d_b, d_names,
                                                 ltag + "_down_aligned", req,
                                                 next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      if (facts->has_output_head) {
        // Tied output head reuses `embed_tokens` directly (zero duplicate
        // weight copy); only align-copy when untied or misaligned in source.
        const std::uint32_t head_bi = facts->output_head_tied_to_embed
                                          ? facts->embed_binding_index
                                          : facts->output_head_binding_index;
        const std::array<std::uint32_t, 1> h_b = {head_bi};
        const std::array<std::string_view, 1> h_names = {"output_head"};
        if (auto ok = maybe_add_concat_transform(model, device, h_b, h_names,
                                                 "output_head_aligned", req,
                                                 next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        if (config_.base.enable_retained_logits) {
          req.retained_logits = runtime::RetainedLogitsRequirement{
              .encoding = Encoding::kF32,
              .alignment = 256,
              .max_slots = config_.base.max_retained_logits_slots,
          };
        }
      }

      const Encoding kv_enc = config_.base.kv_cache_encoding;
      const runtime::CacheStorageAccess kv_acc = config_.base.kv_cache_access;
      const std::uint64_t kv_elem_bytes = 2ULL;
      constexpr std::uint32_t kBlockTokens = runtime::kDefaultCachePageTokens;

      req.state.reserve(model.state.size());
      for (const models::StateSpec& st : model.state) {
        runtime::StateRequirement sr;
        sr.state_id = st.id;
        sr.owner_id = st.alias_of_state.value_or(st.id);
        sr.encoding = kv_enc;
        sr.alignment = 256;
        sr.fixed_metadata_bytes = 64;
        sr.alias_of_state_id = st.alias_of_state;
        sr.storage_access = kv_acc;
        sr.attention_tile_tokens = 16U;
        if (const auto* kv =
                std::get_if<models::FullHistoryKvState>(&st.geometry)) {
          const std::uint64_t per_tok_elems =
              static_cast<std::uint64_t>(kv->key_value_heads) *
              (static_cast<std::uint64_t>(kv->key_dimension) +
               (kv->distinct_k_and_v
                    ? static_cast<std::uint64_t>(kv->value_dimension)
                    : 0ULL));
          const auto per_block = internal::checked_mul(
              per_tok_elems * kv_elem_bytes, kBlockTokens);
          if (!per_block) {
            return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                  "KV state block byte calculation overflow");
          }
          sr.retention = runtime::FullHistoryStateAllocation{
              .bytes_per_block = *per_block,
              .block_tokens = kBlockTokens,
          };
        } else if (const auto* sw = std::get_if<models::SlidingWindowKvState>(
                       &st.geometry)) {
          const std::uint64_t per_tok_elems =
              static_cast<std::uint64_t>(sw->key_value_heads) *
              (static_cast<std::uint64_t>(sw->key_dimension) +
               (sw->distinct_k_and_v
                    ? static_cast<std::uint64_t>(sw->value_dimension)
                    : 0ULL));
          const auto per_block = internal::checked_mul(
              per_tok_elems * kv_elem_bytes, kBlockTokens);
          if (!per_block) {
            return internal::fail(
                Stage::kPlanning, ErrorCode::kLimitExceeded,
                "sliding-window KV block byte calculation overflow");
          }
          sr.retention = runtime::WindowBoundedStateAllocation{
              .bytes_per_block = *per_block,
              .block_tokens = kBlockTokens,
              .window_tokens = sw->window_tokens,
              .overlap_tokens = 0ULL,
          };
        } else {
          return internal::fail(
              Stage::kPlanning, ErrorCode::kUnsupported,
              "Metal 4 dense decoder covers full-history and sliding-window "
              "KV state only; compressed-index or fixed recurrent state is not "
              "supported");
        }
        req.state.push_back(sr);
      }

      req.host_overhead_bytes = 0;
      req.transient_preparation_bytes = 0;
      req.costs_complete = true;
      return req;
    }

    if (detail::workload_is_attention(config_.workload)) {
      auto facts =
          detail::validate_attention_layer_model(model, &device, config_);
      if (!facts) {
        return std::unexpected(facts.error());
      }
      runtime::ExecutionRequirements req;
      req.weights.reserve(model.bindings.size());
      for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
        req.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = std::nullopt,
            .kind = runtime::WeightPlacement::Kind::kSourceBytes,
        });
        for (const models::AuxiliaryTensorRef& aux :
             model.bindings[i].auxiliaries) {
          req.weights.push_back(runtime::WeightPlacement{
              .binding = i,
              .auxiliary_name = aux.name,
              .kind = runtime::WeightPlacement::Kind::kSourceBytes,
          });
        }
      }

      std::uint32_t next_tx_id = 1U;
      const std::string layer_tag =
          "layer" + std::to_string(facts->layer_index);
      if (facts->value_reuses_key_projection) {
        const std::array<std::uint32_t, 2> qk_b = {facts->q_binding_index,
                                                   facts->k_binding_index};
        const std::array<std::string_view, 2> qk_names = {"q", "k"};
        if (auto ok =
                maybe_add_concat_transform(model, device, qk_b, qk_names,
                                           layer_tag + "_qk", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
      } else {
        const std::array<std::uint32_t, 3> qkv_b = {facts->q_binding_index,
                                                    facts->k_binding_index,
                                                    facts->v_binding_index};
        const std::array<std::string_view, 3> qkv_names = {"q", "k", "v"};
        if (auto ok =
                maybe_add_concat_transform(model, device, qkv_b, qkv_names,
                                           layer_tag + "_qkv", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      const std::array<std::uint32_t, 1> o_b = {facts->o_binding_index};
      const std::array<std::string_view, 1> o_names = {"o"};
      if (auto ok = maybe_add_concat_transform(model, device, o_b, o_names,
                                               layer_tag + "_o_aligned", req,
                                               next_tx_id);
          !ok) {
        return std::unexpected(ok.error());
      }

      const Encoding kv_enc = config_.base.kv_cache_encoding;
      const runtime::CacheStorageAccess kv_acc = config_.base.kv_cache_access;
      const std::uint64_t kv_elem_bytes = 2ULL;  // BF16 or F16.
      constexpr std::uint32_t kBlockTokens = runtime::kDefaultCachePageTokens;

      req.state.reserve(model.state.size());
      for (const models::StateSpec& st : model.state) {
        runtime::StateRequirement sr;
        sr.state_id = st.id;
        sr.owner_id = st.alias_of_state.value_or(st.id);
        sr.encoding = kv_enc;
        sr.alignment = 256;
        sr.fixed_metadata_bytes = 64;
        sr.alias_of_state_id = st.alias_of_state;
        sr.storage_access = kv_acc;
        sr.attention_tile_tokens = 16U;
        if (const auto* kv =
                std::get_if<models::FullHistoryKvState>(&st.geometry)) {
          const std::uint64_t per_tok_elems =
              static_cast<std::uint64_t>(kv->key_value_heads) *
              (static_cast<std::uint64_t>(kv->key_dimension) +
               (kv->distinct_k_and_v
                    ? static_cast<std::uint64_t>(kv->value_dimension)
                    : 0ULL));
          const auto per_block = internal::checked_mul(
              per_tok_elems * kv_elem_bytes, kBlockTokens);
          if (!per_block) {
            return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                  "KV state block byte calculation overflow");
          }
          sr.retention = runtime::FullHistoryStateAllocation{
              .bytes_per_block = *per_block,
              .block_tokens = kBlockTokens,
          };
        } else if (const auto* sw = std::get_if<models::SlidingWindowKvState>(
                       &st.geometry)) {
          const std::uint64_t per_tok_elems =
              static_cast<std::uint64_t>(sw->key_value_heads) *
              (static_cast<std::uint64_t>(sw->key_dimension) +
               (sw->distinct_k_and_v
                    ? static_cast<std::uint64_t>(sw->value_dimension)
                    : 0ULL));
          const auto per_block = internal::checked_mul(
              per_tok_elems * kv_elem_bytes, kBlockTokens);
          if (!per_block) {
            return internal::fail(
                Stage::kPlanning, ErrorCode::kLimitExceeded,
                "sliding-window KV block byte calculation overflow");
          }
          sr.retention = runtime::WindowBoundedStateAllocation{
              .bytes_per_block = *per_block,
              .block_tokens = kBlockTokens,
              .window_tokens = sw->window_tokens,
              .overlap_tokens = 0ULL,
          };
        } else {
          return internal::fail(
              Stage::kPlanning, ErrorCode::kUnsupported,
              "Metal 4 paged attention covers full-history and sliding-window "
              "KV state only; compressed-index or fixed recurrent state is not "
              "supported");
        }
        req.state.push_back(sr);
      }

      req.host_overhead_bytes = 0;
      req.transient_preparation_bytes = 0;
      req.costs_complete = true;
      return req;
    }

    auto facts = detail::validate_qwen3_segment_model(model, &device, config_);
    if (!facts) {
      return std::unexpected(facts.error());
    }

    runtime::ExecutionRequirements req;
    req.weights.reserve(model.bindings.size());
    for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
      req.weights.push_back(runtime::WeightPlacement{
          .binding = i,
          .auxiliary_name = std::nullopt,
          .kind = runtime::WeightPlacement::Kind::kSourceBytes,
      });
      for (const models::AuxiliaryTensorRef& aux :
           model.bindings[i].auxiliaries) {
        req.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = aux.name,
            .kind = runtime::WeightPlacement::Kind::kSourceBytes,
        });
      }
    }

    // Prepare aligned combined QKV or gate/up derived weights ONLY where
    // source tensors are not already contiguous and 8-byte aligned in one file.
    // Preserve tied vocabulary weights without an extra resident copy.
    std::uint32_t next_tx_id = 1;
    switch (config_.workload) {
      case SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv:
      case SegmentWorkloadKind::kQwen3Layer0Qkv: {
        const std::array<std::uint32_t, 3> qkv_b = {
            facts->q_binding_index,
            facts->k_binding_index,
            facts->v_binding_index,
        };
        const std::array<std::string_view, 3> qkv_names = {"q", "k", "v"};
        if (auto ok = maybe_add_concat_transform(
                model, device, qkv_b, qkv_names, "layer0_qkv", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case SegmentWorkloadKind::kQwen3Layer0AttentionOutput: {
        const std::array<std::uint32_t, 1> o_b = {facts->o_binding_index};
        const std::array<std::string_view, 1> o_names = {"o"};
        if (auto ok =
                maybe_add_concat_transform(model, device, o_b, o_names,
                                           "layer0_o_aligned", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case SegmentWorkloadKind::kQwen3Layer0GateUp:
      case SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu:
      case SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu: {
        const std::array<std::uint32_t, 2> gu_b = {
            facts->gate_binding_index,
            facts->up_binding_index,
        };
        const std::array<std::string_view, 2> gu_names = {"gate", "up"};
        if (auto ok =
                maybe_add_concat_transform(model, device, gu_b, gu_names,
                                           "layer0_gate_up", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown: {
        const std::array<std::uint32_t, 2> gu_b = {
            facts->gate_binding_index,
            facts->up_binding_index,
        };
        const std::array<std::string_view, 2> gu_names = {"gate", "up"};
        if (auto ok =
                maybe_add_concat_transform(model, device, gu_b, gu_names,
                                           "layer0_gate_up", req, next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        const std::array<std::uint32_t, 1> d_b = {facts->down_binding_index};
        const std::array<std::string_view, 1> d_names = {"down"};
        if (auto ok = maybe_add_concat_transform(model, device, d_b, d_names,
                                                 "layer0_down_aligned", req,
                                                 next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case SegmentWorkloadKind::kQwen3Layer0Down: {
        const std::array<std::uint32_t, 1> d_b = {facts->down_binding_index};
        const std::array<std::string_view, 1> d_names = {"down"};
        if (auto ok = maybe_add_concat_transform(model, device, d_b, d_names,
                                                 "layer0_down_aligned", req,
                                                 next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case SegmentWorkloadKind::kQwen3TiedVocabulary: {
        // Tied output_head binds `embed_tokens` directly (zero copy when
        // aligned; only transform if an untied or misaligned source requires
        // it).
        const std::array<std::uint32_t, 1> h_b = {
            facts->output_head_binding_index};
        const std::array<std::string_view, 1> h_names = {"output_head"};
        if (auto ok = maybe_add_concat_transform(model, device, h_b, h_names,
                                                 "output_head_aligned", req,
                                                 next_tx_id);
            !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case SegmentWorkloadKind::kNone:
      case SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm:
      case SegmentWorkloadKind::kLayerAttention:
      case SegmentWorkloadKind::kEmbeddingToLayerAttention:
      case SegmentWorkloadKind::kDecoderStack:
      case SegmentWorkloadKind::kFullModel:
        break;
    }

    req.state.reserve(model.state.size());
    for (const models::StateSpec& st : model.state) {
      runtime::StateRequirement sr;
      sr.state_id = st.id;
      sr.owner_id = st.alias_of_state.value_or(st.id);
      sr.encoding = Encoding::kBF16;
      sr.alignment = 256;
      sr.fixed_metadata_bytes = 64;
      sr.alias_of_state_id = st.alias_of_state;
      if (const auto* kv =
              std::get_if<models::FullHistoryKvState>(&st.geometry)) {
        constexpr std::uint32_t kBlockTokens = 16;
        const std::uint64_t per_tok_elems =
            static_cast<std::uint64_t>(kv->key_value_heads) *
            (static_cast<std::uint64_t>(kv->key_dimension) +
             (kv->distinct_k_and_v
                  ? static_cast<std::uint64_t>(kv->value_dimension)
                  : 0ULL));
        const auto per_block =
            internal::checked_mul(per_tok_elems * 2ULL, kBlockTokens);
        if (!per_block) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "KV state block byte calculation overflow");
        }
        sr.retention = runtime::FullHistoryStateAllocation{
            .bytes_per_block = *per_block,
            .block_tokens = kBlockTokens,
        };
      } else {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kUnsupported,
            "Metal 4 backend does not yet cover non-full-history state");
      }
      req.state.push_back(sr);
    }

    req.host_overhead_bytes = 0;
    req.transient_preparation_bytes = 0;
    req.costs_complete = true;
    return req;
  }

  Result<std::uint64_t> scratch_bytes(
      const models::ResolvedModel& model,
      const runtime::ShapeEnvelope& shape) const override {
    auto dev = runtime::query_default_device();
    if (!dev) {
      return std::unexpected(internal::restage(dev.error(), Stage::kPlanning));
    }
    auto sched =
        scratch_schedule(model, *dev, shape, runtime::ExecutionTarget::kMetal);
    if (!sched) {
      return std::unexpected(sched.error());
    }
    auto layout = runtime::plan_scratch_layout(*sched, dev->max_buffer_length);
    if (!layout) {
      return std::unexpected(layout.error());
    }
    return layout->total_metal_bytes;
  }

  Result<runtime::ScratchScheduleSpec> scratch_schedule(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      runtime::ExecutionTarget prefill_target) const override {
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                            "Metal 4 implementation does not support ANE");
    }
    auto prog = select_once(model, device, shape);
    if (!prog) {
      return std::unexpected(prog.error());
    }
    return detail::build_scratch_schedule_from_program(**prog);
  }

  Result<runtime::ExecutionShapeCosts> shape_costs(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      runtime::ExecutionTarget prefill_target) const override {
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                            "Metal 4 implementation does not support ANE");
    }
    auto prog = select_once(model, device, shape);
    if (!prog) {
      return std::unexpected(prog.error());
    }
    return detail::compute_shape_costs_from_program(**prog);
  }

  runtime::DecodeLookaheadPlan decode_lookahead_plan(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape) const override {
    if (!config_.base.enable_decode_lookahead ||
        !detail::workload_is_full_model(config_.workload)) {
      return runtime::DecodeLookaheadPlan{};
    }
    auto prog = select_once(model, device, shape);
    if (!prog || !(*prog)->output_head.enabled ||
        !(*prog)->output_head.decode_lookahead_enabled) {
      return runtime::DecodeLookaheadPlan{};
    }
    return runtime::DecodeLookaheadPlan{
        .enabled = true,
        .max_lead_steps = 1U,
        .selected_id_slots = (*prog)->output_head.selected_id_slot_count,
        .page_table_views_per_sequence =
            (*prog)->decoder.page_table_views_per_sequence,
    };
  }

  Result<bool> verify_program_assets(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      const runtime::ScratchLayoutPlan& scratch_layout,
      runtime::ExecutionTarget prefill_target,
      const std::filesystem::path& derived_root,
      std::span<const std::string> asset_keys) const override {
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return false;
    }
    std::string manifest_key;
    for (const std::string& k : asset_keys) {
      if (k.ends_with("/program.json") && internal::is_safe_relative_path(k)) {
        manifest_key = k;
        break;
      }
    }
    if (manifest_key.empty()) {
      return false;
    }
    const std::filesystem::path manifest_path = derived_root / manifest_key;
    const auto manifest_stat = stat_regular_file(manifest_path);
    if (!manifest_stat.has_value()) {
      return false;
    }
    auto text =
        internal::read_file(manifest_path, 16U << 20U, Stage::kPlanning);
    if (!text) {
      return false;
    }
    auto prog = detail::parse_dispatch_program(*text, manifest_path.string());
    if (!prog) {
      return false;
    }
    if (!detail::validate_persisted_dispatch_program(
            *prog, model, device, shape, scratch_layout, config_)) {
      return false;
    }
    const std::string expected_manifest_key =
        "metal_programs/" + prog->program_key + "/program.json";
    if (manifest_key != expected_manifest_key ||
        !internal::is_safe_relative_path(prog->archive_relpath)) {
      return false;
    }
    const bool has_archive =
        std::find(asset_keys.begin(), asset_keys.end(),
                  prog->archive_relpath) != asset_keys.end();
    if (!has_archive) {
      return false;
    }
    const std::filesystem::path archive_path =
        derived_root / prog->archive_relpath;
    const auto archive_stat = stat_regular_file(archive_path);
    if (!archive_stat.has_value()) {
      return false;
    }

    const VerifiedAssetCacheKey vkey{
        .asset_key = manifest_key,
        .derived_root = derived_root,
        .manifest_file = *manifest_stat,
        .archive_file = *archive_stat,
        .device_registry_id = device.registry_id,
        .artifact_id = model.artifact.manifest.id,
        .selection = model.selection,
    };
    {
      const std::scoped_lock lock(cache_mutex_);
      if (verified_asset_key_.has_value() && *verified_asset_key_ == vkey &&
          verified_asset_) {
        return true;
      }
    }

    const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
    auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
    if (!mtl_device || mtl_device->registryID() != device.registry_id) {
      return false;
    }
    auto library = detail::load_bundled_metallib(*mtl_device);
    if (!library) {
      return false;
    }
    auto bound = load_and_verify_archive_asset(
        manifest_key, std::move(*prog), archive_path, *mtl_device,
        library->get(), std::stop_token{}, Stage::kPlanning);
    if (!bound) {
      return false;
    }
    {
      const std::scoped_lock lock(cache_mutex_);
      verified_asset_key_ = vkey;
      verified_asset_ = std::move(*bound);
    }
    return true;
  }

  Result<std::vector<std::string>> prepare_program_assets(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      const runtime::ScratchLayoutPlan& scratch_layout,
      runtime::ExecutionTarget prefill_target,
      const std::filesystem::path& derived_root,
      const std::stop_token& stop) const override {
    if (stop.stop_requested()) {
      return internal::fail(Stage::kPlanning, ErrorCode::kCancelled,
                            "Metal 4 program preparation was cancelled");
    }
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                            "Metal 4 implementation does not support ANE");
    }
    auto selected = select_once(model, device, shape);
    if (!selected) {
      return std::unexpected(selected.error());
    }
    auto prog = detail::finalize_dispatch_program_layout(**selected, device,
                                                         scratch_layout);
    if (!prog && shape.metal_scratch_budget_bytes == 0ULL &&
        scratch_layout.total_metal_bytes > 0ULL) {
      runtime::ShapeEnvelope bounded_shape = shape;
      bounded_shape.metal_scratch_budget_bytes =
          scratch_layout.total_metal_bytes;
      auto retry_sel = select_once(model, device, bounded_shape);
      if (retry_sel) {
        prog = detail::finalize_dispatch_program_layout(**retry_sel, device,
                                                        scratch_layout);
      }
    }
    if (!prog) {
      return std::unexpected(prog.error());
    }

    {
      const std::scoped_lock lock(cache_mutex_);
      verified_asset_key_.reset();
      verified_asset_.reset();
    }

    const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
    auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
    if (!mtl_device) {
      return internal::fail(Stage::kPlanning, ErrorCode::kNotFound,
                            "no Metal device available to specialize shaders");
    }
    if (mtl_device->registryID() != device.registry_id) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInvalidArgument,
          "target DeviceCapabilities does not match live Metal device");
    }
    auto library = detail::load_bundled_metallib(*mtl_device);
    if (!library) {
      return std::unexpected(
          internal::restage(library.error(), Stage::kPlanning));
    }

    const std::string program_rel = "metal_programs/" + prog->program_key;
    const std::string manifest_key = program_rel + "/program.json";
    const std::filesystem::path program_dir = derived_root / program_rel;
    const std::filesystem::path manifest_path = program_dir / "program.json";
    const std::filesystem::path archive_final =
        derived_root / prog->archive_relpath;
    const std::filesystem::path archive_dir = archive_final.parent_path();

    std::error_code ec;
    if (!archive_has_all_pipelines(archive_final, prog->pipelines, *mtl_device,
                                   library->get())) {
      auto ser_desc =
          own_mtl(MTL4::PipelineDataSetSerializerDescriptor::alloc()->init());
      if (!ser_desc) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kResourceExhausted,
            "failed to allocate MTL4PipelineDataSetSerializerDescriptor");
      }
      ser_desc->setConfiguration(
          MTL4::PipelineDataSetSerializerConfigurationCaptureBinaries);
      auto serializer =
          own_mtl(mtl_device->newPipelineDataSetSerializer(ser_desc.get()));
      if (!serializer) {
        return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                              "failed to create MTL4PipelineDataSetSerializer");
      }

      auto comp_desc = own_mtl(MTL4::CompilerDescriptor::alloc()->init());
      if (!comp_desc) {
        return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                              "failed to allocate MTL4CompilerDescriptor");
      }
      comp_desc->setPipelineDataSetSerializer(serializer.get());
      NS::Error* ns_err = nullptr;
      auto compiler =
          own_mtl(mtl_device->newCompiler(comp_desc.get(), &ns_err));
      if (!compiler) {
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "failed to create MTL4Compiler");
      }

      for (const PipelineSpec& spec : prog->pipelines) {
        if (stop.stop_requested()) {
          return internal::fail(
              Stage::kPlanning, ErrorCode::kCancelled,
              "Metal 4 pipeline specialization was cancelled");
        }
        auto pipe_desc =
            detail::make_compute_pipeline_desc(spec, library->get());
        if (!pipe_desc) {
          return std::unexpected(
              internal::restage(pipe_desc.error(), Stage::kPlanning));
        }
        ns_err = nullptr;
        auto pso = own_mtl(compiler->newComputePipelineState(pipe_desc->get(),
                                                             nullptr, &ns_err));
        if (!pso) {
          std::string msg = "Metal 4 compiler failed to specialize '" +
                            spec.entry_point + "'";
          if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
            msg += ": ";
            msg += ns_err->localizedDescription()->utf8String();
          }
          return internal::fail(Stage::kPlanning, ErrorCode::kIntegrity,
                                std::move(msg));
        }
        if (auto ok = detail::validate_compiled_pipeline_limits(
                *pso, spec, *mtl_device, Stage::kPlanning);
            !ok) {
          return std::unexpected(ok.error());
        }
      }

      std::filesystem::create_directories(archive_dir, ec);
      if (ec) {
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "could not create Metal archive directory",
                              archive_dir.string());
      }

      const std::filesystem::path archive_tmp =
          archive_dir /
          ("tmp." + std::to_string(static_cast<std::uint64_t>(::getpid())) +
           ".pipelines.mtlarc");
      std::filesystem::remove(archive_tmp, ec);

      const NS::String* ns_tmp =
          NS::String::string(archive_tmp.c_str(), NS::UTF8StringEncoding);
      const NS::URL* tmp_url = NS::URL::fileURLWithPath(ns_tmp);
      ns_err = nullptr;
      if (!serializer->serializeAsArchiveAndFlushToURL(tmp_url, &ns_err)) {
        std::filesystem::remove(archive_tmp, ec);
        std::string msg = "failed to serialize Metal 4 pipeline archive";
        if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
          msg += ": ";
          msg += ns_err->localizedDescription()->utf8String();
        }
        return internal::fail(Stage::kPlanning, ErrorCode::kIo, std::move(msg),
                              archive_final.string());
      }
      if (::rename(archive_tmp.c_str(), archive_final.c_str()) != 0) {
        const int err = errno;
        std::filesystem::remove(archive_tmp, ec);
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "failed to publish Metal 4 pipeline archive: " +
                                  std::string(std::strerror(err)),
                              archive_final.string());
      }
      if (auto synced = internal::sync_directory(archive_dir, Stage::kPlanning);
          !synced) {
        return std::unexpected(synced.error());
      }
    }

    if (!manifest_matches_program(manifest_path, *prog)) {
      std::filesystem::create_directories(program_dir, ec);
      if (ec) {
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "could not create Metal program asset directory",
                              program_dir.string());
      }
      if (auto wr = internal::write_file_atomic(
              manifest_path, detail::serialize_dispatch_program(*prog),
              Stage::kPlanning);
          !wr) {
        return std::unexpected(wr.error());
      }
      if (auto synced = internal::sync_directory(program_dir, Stage::kPlanning);
          !synced) {
        return std::unexpected(synced.error());
      }
    }

    return std::vector<std::string>{manifest_key, prog->archive_relpath};
  }

  Result<std::shared_ptr<const runtime::PreparedProgramAsset>>
  bind_program_asset(const models::ResolvedModel& model,
                     const std::filesystem::path& derived_root,
                     std::string_view asset_key,
                     const std::stop_token& stop) const override {
    if (stop.stop_requested()) {
      return internal::fail(Stage::kPreparation, ErrorCode::kCancelled,
                            "Metal 4 program asset binding was cancelled");
    }
    if (!internal::is_safe_relative_path(asset_key)) {
      return internal::fail(Stage::kPreparation, ErrorCode::kInvalidArgument,
                            "invalid Metal program asset key",
                            std::string(asset_key));
    }

    const std::filesystem::path asset_path =
        derived_root / std::string(asset_key);
    if (asset_key.ends_with(".mtlarc")) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(asset_path, ec) || ec) {
        return internal::fail(Stage::kPreparation, ErrorCode::kNotFound,
                              "persisted Metal 4 pipeline archive is missing",
                              asset_path.string());
      }
      class ArchivePresenceAsset final : public runtime::PreparedProgramAsset {
       public:
        explicit ArchivePresenceAsset(std::string key) : key_(std::move(key)) {}
        std::string_view asset_key() const override { return key_; }

       private:
        std::string key_;
      };
      return std::make_shared<ArchivePresenceAsset>(std::string(asset_key));
    }

    const std::filesystem::path manifest_path =
        asset_key.ends_with("/program.json") ? asset_path
                                             : (asset_path / "program.json");

    const auto manifest_stat = stat_regular_file(manifest_path);
    if (manifest_stat.has_value()) {
      const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
      auto live_dev = own_mtl(MTL::CreateSystemDefaultDevice());
      if (live_dev) {
        const std::scoped_lock lock(cache_mutex_);
        if (verified_asset_key_.has_value() && verified_asset_ &&
            verified_asset_key_->asset_key == asset_key &&
            verified_asset_key_->derived_root == derived_root &&
            verified_asset_key_->manifest_file == *manifest_stat &&
            verified_asset_key_->device_registry_id == live_dev->registryID() &&
            verified_asset_key_->artifact_id == model.artifact.manifest.id &&
            verified_asset_key_->selection == model.selection) {
          const std::filesystem::path cached_arc =
              derived_root / verified_asset_->program().archive_relpath;
          const auto arc_stat = stat_regular_file(cached_arc);
          if (arc_stat.has_value() &&
              *arc_stat == verified_asset_key_->archive_file) {
            return verified_asset_;
          }
        }
      }
    }

    auto text =
        internal::read_file(manifest_path, 16U << 20U, Stage::kPreparation);
    if (!text) {
      return std::unexpected(text.error());
    }
    auto prog = detail::parse_dispatch_program(*text, manifest_path.string());
    if (!prog) {
      return std::unexpected(
          internal::restage(prog.error(), Stage::kPreparation));
    }
    if (prog->shader_library_sha256 != detail::embedded_metallib_sha256()) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kInconsistent,
          "persisted Metal dispatch program shader digest does not match "
          "bundled kernel library",
          manifest_path.string());
    }
    if (prog->binding_abi_version != kBindingAbiVersion) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kInconsistent,
          "persisted Metal dispatch program ABI version mismatch",
          manifest_path.string());
    }

    SegmentConfigOptions verify_cfg = config_;
    verify_cfg.segment_mode = prog->segment_mode;
    verify_cfg.workload = prog->workload;
    if (detail::workload_is_decoder(prog->workload)) {
      verify_cfg.base.decoder_layer_count = prog->decoder.layer_count;
      verify_cfg.base.kv_cache_encoding = prog->decoder.kv_encoding;
      verify_cfg.base.kv_cache_access = prog->decoder.kv_access;
      auto df =
          detail::validate_decoder_stack_model(model, nullptr, verify_cfg);
      if (!df) {
        return std::unexpected(
            internal::restage(df.error(), Stage::kPreparation));
      }
      if (!prog->decoder.enabled || prog->hidden_size != df->hidden_size ||
          prog->vocab_size != df->vocab_size ||
          prog->embed_binding_index != df->embed_binding_index ||
          prog->decoder.layer_count != df->layer_count ||
          prog->decoder.layers.size() != df->layers.size()) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kInconsistent,
            "persisted Metal decoder program facts do not match resolved model",
            manifest_path.string());
      }
      for (std::size_t i = 0; i < df->layers.size(); ++i) {
        const auto& pl = prog->decoder.layers[i];
        const auto& fl = df->layers[i];
        if (pl.layer_index != fl.attention.layer_index ||
            pl.num_q_heads != fl.attention.num_q_heads ||
            pl.num_kv_heads != fl.attention.num_kv_heads ||
            pl.head_dim != fl.attention.head_dim ||
            pl.kv_owner_id != fl.attention.kv_owner_id ||
            pl.ffn_dim != fl.ffn_dim ||
            pl.input_norm_binding_index != fl.input_norm_binding_index ||
            pl.ffn_norm_binding_index != fl.ffn_norm_binding_index) {
          return internal::fail(
              Stage::kPreparation, ErrorCode::kInconsistent,
              "persisted Metal decoder layer facts do not match resolved model",
              manifest_path.string());
        }
      }
    } else if (detail::workload_is_attention(prog->workload)) {
      verify_cfg.base.attention_layer_index = prog->attention.layer_index;
      verify_cfg.base.kv_cache_encoding = prog->attention.kv_encoding;
      verify_cfg.base.kv_cache_access = prog->attention.kv_access;
      auto af =
          detail::validate_attention_layer_model(model, nullptr, verify_cfg);
      if (!af) {
        return std::unexpected(
            internal::restage(af.error(), Stage::kPreparation));
      }
      if (!prog->attention.enabled || prog->hidden_size != af->hidden_size ||
          prog->attention.num_q_heads != af->num_q_heads ||
          prog->attention.num_kv_heads != af->num_kv_heads ||
          prog->attention.head_dim != af->head_dim ||
          prog->attention.rope_dim != af->rope_dim ||
          prog->attention.kv_owner_id != af->kv_owner_id) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kInconsistent,
            "persisted Metal attention program facts do not match resolved "
            "model",
            manifest_path.string());
      }
    } else {
      auto model_facts =
          detail::validate_qwen3_segment_model(model, nullptr, verify_cfg);
      if (!model_facts) {
        return std::unexpected(
            internal::restage(model_facts.error(), Stage::kPreparation));
      }
      if (prog->hidden_size != model_facts->hidden_size ||
          prog->vocab_size != model_facts->vocab_size ||
          prog->embed_binding_index != model_facts->embed_binding_index ||
          prog->norm_binding_index != model_facts->norm_binding_index ||
          std::bit_cast<std::uint32_t>(prog->epsilon) !=
              std::bit_cast<std::uint32_t>(model_facts->epsilon)) {
        return internal::fail(
            Stage::kPreparation, ErrorCode::kInconsistent,
            "persisted Metal dispatch program model facts (geometry, epsilon, "
            "or weight bindings) do not match resolved model",
            manifest_path.string());
      }
    }
    if (!internal::is_safe_relative_path(prog->archive_relpath)) {
      return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                            "invalid archive path in dispatch program",
                            manifest_path.string());
    }

    const std::filesystem::path archive_path =
        derived_root / prog->archive_relpath;
    const auto archive_stat = stat_regular_file(archive_path);
    if (!archive_stat.has_value()) {
      return internal::fail(Stage::kPreparation, ErrorCode::kNotFound,
                            "persisted Metal 4 pipeline archive is missing",
                            archive_path.string());
    }

    const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
    auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
    if (!mtl_device) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kNotFound,
          "no Metal device available to bind pipeline archive");
    }
    auto library = detail::load_bundled_metallib(*mtl_device);
    if (!library) {
      return std::unexpected(library.error());
    }

    auto bound = load_and_verify_archive_asset(
        std::string(asset_key), std::move(*prog), archive_path, *mtl_device,
        library->get(), stop, Stage::kPreparation);
    if (!bound) {
      return std::unexpected(bound.error());
    }
    if (manifest_stat.has_value()) {
      const std::scoped_lock lock(cache_mutex_);
      verified_asset_key_ = VerifiedAssetCacheKey{
          .asset_key = std::string(asset_key),
          .derived_root = derived_root,
          .manifest_file = *manifest_stat,
          .archive_file = *archive_stat,
          .device_registry_id = mtl_device->registryID(),
          .artifact_id = model.artifact.manifest.id,
          .selection = model.selection,
      };
      verified_asset_ = *bound;
    }
    return *bound;
  }

  Result<void> transform(const models::ResolvedModel& /*model*/,
                         const runtime::TransformOutputSpec& output,
                         std::span<const runtime::NamedInputView> inputs,
                         std::span<std::byte> destination) const override {
    if (!output.parameters.starts_with("concat_bf16_rows:")) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kUnsupported,
          "unsupported Metal 4 weight transform: " + output.parameters);
    }
    if (inputs.size() != output.inputs.size() ||
        destination.size() != output.output_bytes) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "Metal 4 weight transform input/output length mismatch");
    }
    std::size_t offset = 0;
    for (const runtime::NamedInputView& in : inputs) {
      if (in.bytes.size() > destination.size() - offset) {
        return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                              "Metal 4 weight transform overflows destination");
      }
      if (!in.bytes.empty()) {
        std::memcpy(destination.data() + offset, in.bytes.data(),
                    in.bytes.size());
        offset += in.bytes.size();
      }
    }
    if (offset != destination.size()) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kIntegrity,
          "Metal 4 weight transform input bytes do not match output_bytes");
    }
    return {};
  }

 private:
  Result<std::shared_ptr<const MetalDispatchProgram>> select_once(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape) const {
    const SelectionCacheKey key{
        .artifact_id = model.artifact.manifest.id,
        .selection = model.selection,
        .device_registry_id = device.registry_id,
        .os_build = device.os_build,
        .os_major = device.os_major_version,
        .os_minor = device.os_minor_version,
        .max_sequences = shape.max_sequences,
        .max_batch_tokens = shape.max_batch_tokens,
        .max_context_tokens = shape.max_context_tokens,
        .metal_scratch_budget_bytes = shape.metal_scratch_budget_bytes,
    };
    {
      const std::scoped_lock lock(cache_mutex_);
      if (cached_key_.has_value() && *cached_key_ == key && cached_program_) {
        return cached_program_;
      }
    }
    auto selected =
        detail::select_metal_dispatch_program(model, device, shape, config_);
    if (!selected) {
      return std::unexpected(selected.error());
    }
    auto ptr =
        std::make_shared<const MetalDispatchProgram>(std::move(*selected));
    {
      const std::scoped_lock lock(cache_mutex_);
      cached_key_ = key;
      cached_program_ = ptr;
    }
    return ptr;
  }

  SegmentConfigOptions config_;
  std::string id_;
  mutable std::mutex cache_mutex_;
  mutable std::optional<SelectionCacheKey> cached_key_;
  mutable std::shared_ptr<const MetalDispatchProgram> cached_program_;
  mutable std::optional<VerifiedAssetCacheKey> verified_asset_key_;
  mutable std::shared_ptr<const PreparedMetalProgramAsset> verified_asset_;
};

#ifdef METALLM_DIAGNOSTICS
SegmentWorkloadKind map_diagnostic_segment(DiagnosticSegment seg) noexcept {
  switch (seg) {
    case DiagnosticSegment::kNone:
      return SegmentWorkloadKind::kNone;
    case DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm:
      return SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm;
    case DiagnosticSegment::kQwen3EmbeddingToLayer0Qkv:
      return SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv;
    case DiagnosticSegment::kQwen3Layer0Qkv:
      return SegmentWorkloadKind::kQwen3Layer0Qkv;
    case DiagnosticSegment::kQwen3Layer0AttentionOutput:
      return SegmentWorkloadKind::kQwen3Layer0AttentionOutput;
    case DiagnosticSegment::kQwen3Layer0GateUp:
      return SegmentWorkloadKind::kQwen3Layer0GateUp;
    case DiagnosticSegment::kQwen3Layer0GateUpSeparateSwiGlu:
      return SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu;
    case DiagnosticSegment::kQwen3Layer0GateUpFusedSwiGlu:
      return SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu;
    case DiagnosticSegment::kQwen3Layer0FusedSwiGluToDown:
      return SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown;
    case DiagnosticSegment::kQwen3Layer0Down:
      return SegmentWorkloadKind::kQwen3Layer0Down;
    case DiagnosticSegment::kQwen3TiedVocabulary:
      return SegmentWorkloadKind::kQwen3TiedVocabulary;
    case DiagnosticSegment::kLayerAttention:
      return SegmentWorkloadKind::kLayerAttention;
    case DiagnosticSegment::kEmbeddingToLayerAttention:
      return SegmentWorkloadKind::kEmbeddingToLayerAttention;
    case DiagnosticSegment::kDecoderStack:
      return SegmentWorkloadKind::kDecoderStack;
  }
  return SegmentWorkloadKind::kNone;
}
#endif

SegmentWorkloadKind map_benchmark_segment(
    benchmark_internal::BenchmarkSegment seg) noexcept {
  switch (seg) {
    case benchmark_internal::BenchmarkSegment::
        kQwen3EmbeddingAndLayer0InputNorm:
      return SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm;
    case benchmark_internal::BenchmarkSegment::kQwen3EmbeddingToLayer0Qkv:
      return SegmentWorkloadKind::kQwen3EmbeddingToLayer0Qkv;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0Qkv:
      return SegmentWorkloadKind::kQwen3Layer0Qkv;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0AttentionOutput:
      return SegmentWorkloadKind::kQwen3Layer0AttentionOutput;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0GateUp:
      return SegmentWorkloadKind::kQwen3Layer0GateUp;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0GateUpSeparateSwiGlu:
      return SegmentWorkloadKind::kQwen3Layer0GateUpSeparateSwiGlu;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0GateUpFusedSwiGlu:
      return SegmentWorkloadKind::kQwen3Layer0GateUpFusedSwiGlu;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0FusedSwiGluToDown:
      return SegmentWorkloadKind::kQwen3Layer0FusedSwiGluToDown;
    case benchmark_internal::BenchmarkSegment::kQwen3Layer0Down:
      return SegmentWorkloadKind::kQwen3Layer0Down;
    case benchmark_internal::BenchmarkSegment::kQwen3TiedVocabulary:
      return SegmentWorkloadKind::kQwen3TiedVocabulary;
    case benchmark_internal::BenchmarkSegment::kLayerAttention:
      return SegmentWorkloadKind::kLayerAttention;
    case benchmark_internal::BenchmarkSegment::kEmbeddingToLayerAttention:
      return SegmentWorkloadKind::kEmbeddingToLayerAttention;
    case benchmark_internal::BenchmarkSegment::kDecoderStack:
      return SegmentWorkloadKind::kDecoderStack;
  }
  return SegmentWorkloadKind::kQwen3EmbeddingAndLayer0InputNorm;
}

}  // namespace

std::shared_ptr<const runtime::ExecutionImplementation> make_metal_execution(
    MetalExecutionOptions options) {
  SegmentConfigOptions cfg;
  cfg.base = options;
  cfg.segment_mode = SegmentExecutionMode::kProduction;
  cfg.workload = SegmentWorkloadKind::kFullModel;
  if (options.execution_scope == ExecutionScope::kAttentionLayer) {
    cfg.segment_mode = SegmentExecutionMode::kScopedAttentionSegment;
    cfg.workload = SegmentWorkloadKind::kLayerAttention;
    cfg.external_input_rows = options.attention_input_rows;
  } else if (options.execution_scope ==
             ExecutionScope::kEmbeddingToAttentionLayer) {
    cfg.segment_mode = SegmentExecutionMode::kScopedAttentionSegment;
    cfg.workload = SegmentWorkloadKind::kEmbeddingToLayerAttention;
  } else if (options.execution_scope == ExecutionScope::kDecoderStack) {
    cfg.segment_mode = SegmentExecutionMode::kScopedDecoderStack;
    cfg.workload = SegmentWorkloadKind::kDecoderStack;
  }
#ifdef METALLM_DIAGNOSTICS
  const SegmentWorkloadKind diag_wl =
      map_diagnostic_segment(options.diagnostic_segment);
  if (diag_wl != SegmentWorkloadKind::kNone) {
    cfg.segment_mode = SegmentExecutionMode::kDiagnosticSegment;
    cfg.workload = diag_wl;
    cfg.external_input_rows = options.external_input_rows > 0U
                                  ? options.external_input_rows
                                  : options.attention_input_rows;
    cfg.use_row_indices = options.use_row_indices;
    cfg.use_handoff_leases = options.use_handoff_leases;
    cfg.minimal_legal_backing = options.minimal_legal_backing;
  }
#endif
  return std::make_shared<MetalExecutionImplementation>(cfg);
}

namespace benchmark_internal {

std::shared_ptr<const runtime::ExecutionImplementation>
make_segment_benchmark_execution(MetalExecutionOptions options) {
  BenchmarkExecutionOptions bopt;
  bopt.base = options;
  bopt.segment = BenchmarkSegment::kQwen3EmbeddingAndLayer0InputNorm;
  return make_segment_benchmark_execution(bopt);
}

std::shared_ptr<const runtime::ExecutionImplementation>
make_segment_benchmark_execution(BenchmarkExecutionOptions options) {
  SegmentConfigOptions cfg;
  cfg.base = options.base;
  cfg.segment_mode = SegmentExecutionMode::kBenchmarkSegment;
  cfg.workload = map_benchmark_segment(options.segment);
  cfg.linear_variant = options.linear_variant;
  cfg.external_input_rows = options.external_input_rows > 0U
                                ? options.external_input_rows
                                : options.base.attention_input_rows;
  cfg.use_row_indices = options.use_row_indices;
  cfg.use_handoff_leases = options.use_handoff_leases;
  cfg.attention_queries_per_simd_override = options.attention_queries_per_simd;
  cfg.attention_prefill_variant_override = options.attention_prefill_variant;
  cfg.split_kv_min_context_override = options.split_kv_min_context;
  return std::make_shared<MetalExecutionImplementation>(cfg);
}

}  // namespace benchmark_internal

}  // namespace metallm::metal
