#ifndef METALLM_TESTS_SUPPORT_ATTENTION_FIXTURE_HPP_
#define METALLM_TESTS_SUPPORT_ATTENTION_FIXTURE_HPP_

// Test-only builder for family-agnostic synthetic BF16 transformer models with
// deterministic varied weights, persisted into a temporary ModelStore so both
// device-free planner unit tests and live Metal 4 GPU integration tests run
// through the real public configure_model -> assess -> prepare -> executor
// pipeline.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "support/fixtures.hpp"
#include "support/minimal_tokenizer_fixture.hpp"

namespace metallm::testing {

inline std::uint16_t float_to_bf16_bits(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  const std::uint32_t rounded = bits + 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(rounded >> 16U);
}

inline float bf16_bits_to_float(std::uint16_t h) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16U;
  return std::bit_cast<float>(bits);
}

struct SyntheticAttentionModelSpec {
  std::string family = "custom-attn";
  std::uint32_t layers = 2;
  std::uint32_t hidden = 128;
  std::uint32_t query_heads = 4;
  std::uint32_t kv_heads = 2;
  std::uint32_t head_dim = 32;
  std::uint32_t ffn = 256;
  std::uint32_t vocab = 264;
  std::uint32_t context = 512;
  std::uint32_t rope_dim = 32;
  double rope_theta = 10000.0;
  models::RopeSpec::ScalingKind rope_scaling =
      models::RopeSpec::ScalingKind::kDefault;
  std::uint32_t sliding_window = 0;
  models::NormSpec::Kind input_norm_kind = models::NormSpec::Kind::kRmsNorm;
  std::optional<models::NormSpec::Kind> q_norm_kind =
      models::NormSpec::Kind::kRmsNorm;
  std::optional<models::NormSpec::Kind> k_norm_kind =
      models::NormSpec::Kind::kRmsNorm;
  std::optional<models::NormSpec::Kind> v_norm_kind = std::nullopt;
  bool value_reuses_key_projection = false;
  bool output_gate = false;
  bool sparse_indexer = false;
  bool gated_deltanet = false;
  bool quantized_q_weight = false;
  bool f32_weights = false;
  bool include_tokenizer = false;
  std::optional<double> embedding_scale = std::nullopt;
  bool post_mixer_norm = false;
  bool post_feed_forward_norm = false;
  bool has_layer_scalar = false;
  bool hyper_connection_residual = false;
  bool auxiliary_embedding = false;
  bool moe_ffn = false;
  models::ActivationKind ffn_activation = models::ActivationKind::kSilu;
  bool ffn_gated = true;
  models::NormSpec::Kind ffn_norm_kind = models::NormSpec::Kind::kRmsNorm;
  bool tied_output_head = false;
  bool zero_output_head = false;
  std::uint32_t seed = 1337;
};

struct SyntheticAttentionFixture {
  std::unique_ptr<TempDir> store_dir;
  std::unique_ptr<TempDir> derived_dir;
  models::ModelStore store;
  models::ResolvedModel model;
};

inline runtime::DeviceCapabilities synthetic_m3_max_device() {
  runtime::DeviceCapabilities dev{};
  dev.name = "Apple M3 Max";
  dev.registry_id = 0x100000A5BULL;
  dev.recommended_max_working_set = 96ULL << 30U;
  dev.unified_memory_bytes = 128ULL << 30U;
  dev.page_size = 16384U;
  dev.os_build = "25G342";
  dev.max_buffer_length = 32ULL << 30U;
  dev.max_threadgroup_memory_length = 32768U;
  dev.max_threads_per_threadgroup_x = 1024U;
  dev.max_threads_per_threadgroup_y = 1024U;
  dev.max_threads_per_threadgroup_z = 1024U;
  dev.unified_memory = true;
  dev.apple_families = {7, 8, 9};
  dev.supports_metal4 = true;
  dev.os_major_version = 26U;
  dev.os_minor_version = 7U;
  return dev;
}

inline SyntheticAttentionFixture build_synthetic_attention_fixture(
    const SyntheticAttentionModelSpec& s) {
  struct TensorDef {
    std::string name;
    std::vector<std::uint64_t> shape;
    models::TensorRole role;
    std::optional<std::uint32_t> layer;
    bool is_norm = false;
    bool is_quant_aux = false;
  };

  const std::uint64_t q_dim = std::uint64_t{s.query_heads} * s.head_dim;
  const std::uint64_t kv_dim = std::uint64_t{s.kv_heads} * s.head_dim;

  std::vector<TensorDef> defs;
  defs.push_back({"model.embed_tokens.weight",
                  {s.vocab, s.hidden},
                  models::TensorRole::kTokenEmbedding,
                  std::nullopt,
                  false});
  defs.push_back({"model.norm.weight",
                  {s.hidden},
                  models::TensorRole::kOutputNorm,
                  std::nullopt,
                  true});
  if (!s.tied_output_head) {
    defs.push_back({"lm_head.weight",
                    {s.vocab, s.hidden},
                    models::TensorRole::kOutputHead,
                    std::nullopt,
                    false});
  }

  for (std::uint32_t l = 0; l < s.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    defs.push_back({p + "input_layernorm.weight",
                    {s.hidden},
                    models::TensorRole::kAttentionNorm,
                    l,
                    true});
    defs.push_back({p + "self_attn.q_proj.weight",
                    {q_dim, s.hidden},
                    models::TensorRole::kQueryProjection,
                    l,
                    false});
    if (s.quantized_q_weight && l == 0) {
      defs.push_back({p + "self_attn.q_proj.scales",
                      {q_dim},
                      models::TensorRole::kQueryProjection,
                      l,
                      false,
                      true});
    }
    defs.push_back({p + "self_attn.k_proj.weight",
                    {kv_dim, s.hidden},
                    models::TensorRole::kKeyProjection,
                    l,
                    false});
    if (!s.value_reuses_key_projection) {
      defs.push_back({p + "self_attn.v_proj.weight",
                      {kv_dim, s.hidden},
                      models::TensorRole::kValueProjection,
                      l,
                      false});
    }
    defs.push_back({p + "self_attn.o_proj.weight",
                    {s.hidden, q_dim},
                    models::TensorRole::kOutputProjection,
                    l,
                    false});
    if (s.q_norm_kind.has_value() &&
        *s.q_norm_kind != models::NormSpec::Kind::kRmsNormUnscaled) {
      defs.push_back({p + "self_attn.q_norm.weight",
                      {s.head_dim},
                      models::TensorRole::kQueryNorm,
                      l,
                      true});
    }
    if (s.k_norm_kind.has_value() &&
        *s.k_norm_kind != models::NormSpec::Kind::kRmsNormUnscaled) {
      defs.push_back({p + "self_attn.k_norm.weight",
                      {s.head_dim},
                      models::TensorRole::kKeyNorm,
                      l,
                      true});
    }
    defs.push_back({p + "post_attention_layernorm.weight",
                    {s.hidden},
                    models::TensorRole::kFeedForwardNorm,
                    l,
                    true});
    defs.push_back({p + "mlp.gate_proj.weight",
                    {s.ffn, s.hidden},
                    models::TensorRole::kGateProjection,
                    l,
                    false});
    defs.push_back({p + "mlp.up_proj.weight",
                    {s.ffn, s.hidden},
                    models::TensorRole::kUpProjection,
                    l,
                    false});
    defs.push_back({p + "mlp.down_proj.weight",
                    {s.hidden, s.ffn},
                    models::TensorRole::kDownProjection,
                    l,
                    false});
  }

  std::string header = "{";
  Bytes data;
  std::uint64_t rng = std::uint64_t{s.seed} * 0x9E3779B97F4A7C15ULL + 1ULL;
  auto next_val = [&](bool is_norm) -> float {
    rng ^= rng >> 12U;
    rng ^= rng << 25U;
    rng ^= rng >> 27U;
    const std::uint32_t u =
        static_cast<std::uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40U);
    const float unit = static_cast<float>(u) / static_cast<float>(1U << 24U);
    if (is_norm) {
      return 0.75F + 0.5F * unit;
    }
    return (unit * 2.0F - 1.0F) * 0.22F;
  };

  const std::string dtype_str = s.f32_weights ? "F32" : "BF16";
  for (std::size_t i = 0; i < defs.size(); ++i) {
    const TensorDef& d = defs[i];
    std::uint64_t count = 1;
    for (std::uint64_t dim : d.shape) {
      count *= dim;
    }
    const std::uint64_t begin = data.size();
    const bool zero_tensor =
        s.zero_output_head && d.role == models::TensorRole::kOutputHead;
    for (std::uint64_t k = 0; k < count; ++k) {
      const float v = zero_tensor ? 0.0F : next_val(d.is_norm);
      if (s.f32_weights) {
        data.put(v);
      } else {
        data.put(float_to_bf16_bits(v));
      }
    }
    if (i > 0) {
      header += ',';
    }
    header += '"';
    header += d.name;
    header += "\":{\"dtype\":\"";
    header += dtype_str;
    header += "\",\"shape\":[";
    for (std::size_t j = 0; j < d.shape.size(); ++j) {
      if (j > 0) header += ',';
      header += std::to_string(d.shape[j]);
    }
    header += "],\"data_offsets\":[";
    header += std::to_string(begin);
    header += ',';
    header += std::to_string(data.size());
    header += "]}";
  }
  header += "}";
  while (header.size() % 8 != 0) {
    header += ' ';
  }

  Bytes st_file;
  st_file.put(static_cast<std::uint64_t>(header.size()))
      .raw(header)
      .raw(data.data());

  auto store_dir = std::make_unique<TempDir>();
  auto derived_dir = std::make_unique<TempDir>();
  auto store = open_store(store_dir->path());
  std::vector<InMemoryFile> files = {
      {"model.safetensors", st_file.take()},
  };
  if (s.include_tokenizer) {
    files.push_back(
        {"tokenizer.json", to_bytes(minimal_qwen3_tokenizer_json())});
    files.push_back(
        {"tokenizer_config.json",
         to_bytes(R"({"chat_template":"{% include 'metallm/qwen3' %}"})")});
  }
  auto imported = import_files(store, files);
  if (!imported) {
    throw std::runtime_error("import_files failed: " + imported.error().detail);
  }
  auto inspected = models::inspect(*imported, models::ParseLimits{});
  if (!inspected || !inspected->description().tensors.has_value()) {
    throw std::runtime_error("inspect failed");
  }

  const models::ArtifactDescription& desc = inspected->description();
  const models::TensorSet& tset = *desc.tensors;
  auto find_tensor = [&](const std::string& name) -> std::uint32_t {
    for (std::size_t i = 0; i < tset.tensors.size(); ++i) {
      if (tset.tensors[i].name == name) {
        return static_cast<std::uint32_t>(i);
      }
    }
    throw std::runtime_error("missing tensor in inspected set: " + name);
  };

  auto make_norm = [](models::NormSpec::Kind kind,
                      std::optional<models::ActivationKind> gate =
                          std::nullopt) {
    models::NormSpec n{};
    n.kind = kind;
    n.epsilon = 1e-6;
    n.gate_activation = gate;
    return n;
  };

  models::ResolvedModel model;
  model.artifact = desc;
  model.family = s.family;
  model.architecture = "SyntheticCausalLM";
  model.hidden_size = s.hidden;
  model.vocabulary_size = s.vocab;
  model.max_context = s.context;
  model.output.tied_embedding = s.tied_output_head;
  model.output.embedding_scale = s.embedding_scale;
  model.output.final_norm = make_norm(models::NormSpec::Kind::kRmsNorm);

  if (s.include_tokenizer) {
    std::vector<std::uint32_t> tok_indices;
    std::optional<std::uint32_t> tpl_idx;
    for (std::uint32_t i = 0; i < desc.manifest.files.size(); ++i) {
      const auto& fp = desc.manifest.files[i].path;
      if (fp == "tokenizer.json" || fp == "tokenizer_config.json") {
        tok_indices.push_back(i);
      }
      if (fp == "tokenizer_config.json") {
        tpl_idx = i;
      }
    }
    models::TokenizerSpec ts{};
    ts.source = models::TokenizerSpec::Source::kTokenizerJson;
    ts.model = "qwen3";
    ts.vocabulary_size = s.vocab;
    ts.file_indices = std::move(tok_indices);
    ts.eos_tokens = {258U};
    ts.chat_template_file = tpl_idx;
    ts.chat_template_key = "tokenizer_config.json:chat_template";
    model.tokenizer = std::move(ts);
  }

  std::optional<std::uint32_t> q_binding_l0;
  for (const TensorDef& d : defs) {
    if (d.is_quant_aux) {
      if (q_binding_l0.has_value()) {
        models::AuxiliaryTensorRef aux{};
        aux.kind = models::AuxiliaryTensorRef::Kind::kScale;
        aux.name = "scale";
        aux.tensor = find_tensor(d.name);
        model.bindings[*q_binding_l0].auxiliaries.push_back(std::move(aux));
      }
      continue;
    }
    const std::uint32_t tidx = find_tensor(d.name);
    if (d.layer == std::optional<std::uint32_t>{0} &&
        d.role == models::TensorRole::kQueryProjection) {
      q_binding_l0 = static_cast<std::uint32_t>(model.bindings.size());
    }
    models::TensorBinding tb{};
    tb.role = d.role;
    tb.layer = d.layer;
    tb.tensor = tidx;
    tb.logical_shape = d.shape;
    model.bindings.push_back(std::move(tb));
  }
  if (s.tied_output_head) {
    std::uint32_t embed_binding = 0;
    std::uint32_t embed_tensor = 0;
    for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
      if (model.bindings[i].role == models::TensorRole::kTokenEmbedding) {
        embed_binding = i;
        embed_tensor = model.bindings[i].tensor;
        break;
      }
    }
    models::TensorBinding tb{};
    tb.role = models::TensorRole::kOutputHead;
    tb.layer = std::nullopt;
    tb.tensor = embed_tensor;
    tb.logical_shape = {s.vocab, s.hidden};
    tb.alias_of_binding = embed_binding;
    model.bindings.push_back(std::move(tb));
  }

  for (std::uint32_t l = 0; l < s.layers; ++l) {
    models::LayerSpec layer;
    layer.index = l;
    if (s.auxiliary_embedding && l == 0) {
      models::NgramPleLayerSpec aux{};
      aux.ngram_size = 2;
      aux.heads_per_ngram = 2;
      aux.num_heads = 2;
      aux.head_dimension = 16;
      aux.embed_dimension = 32;
      aux.num_shards = 1;
      aux.conv_kernel_size = 3;
      aux.conv_dilation = 1;
      aux.key_norm = make_norm(models::NormSpec::Kind::kRmsNorm);
      aux.query_norm = make_norm(models::NormSpec::Kind::kRmsNorm);
      aux.conv_norm = make_norm(models::NormSpec::Kind::kRmsNorm);
      layer.auxiliary_embedding = aux;
    }
    if (s.hyper_connection_residual && l == 0) {
      models::HyperConnectionResidualSpec hc{};
      hc.stream_count = 4;
      hc.low_rank = 16;
      hc.expanded_hidden_size = s.hidden * 4ULL;
      hc.stream_norm = make_norm(s.input_norm_kind);
      layer.residual = hc;
    } else {
      models::StandardResidualSpec res{};
      res.pre_mixer_norm = make_norm(s.input_norm_kind);
      res.pre_feed_forward_norm = make_norm(s.ffn_norm_kind);
      if (s.post_mixer_norm && l == 0) {
        res.post_mixer_norm = make_norm(models::NormSpec::Kind::kRmsNorm);
      }
      if (s.post_feed_forward_norm && l == 0) {
        res.post_feed_forward_norm =
            make_norm(models::NormSpec::Kind::kRmsNorm);
      }
      if (s.has_layer_scalar && l == 0) {
        res.has_layer_scalar = true;
      }
      layer.residual = res;
    }

    if (s.moe_ffn && l == 0) {
      models::MoeSpec moe{};
      moe.num_experts = 8;
      moe.active_experts = 2;
      moe.expert_intermediate_size = s.ffn;
      moe.activation = models::ActivationKind::kSilu;
      layer.feed_forward = moe;
    } else {
      models::DenseMlpSpec mlp{};
      mlp.intermediate_size = s.ffn;
      mlp.activation = s.ffn_activation;
      mlp.gated = s.ffn_gated;
      layer.feed_forward = mlp;
    }

    if (s.gated_deltanet && l == 0) {
      models::GatedDeltaNetMixerSpec gdn{};
      gdn.key_heads = s.kv_heads;
      gdn.key_head_dimension = s.head_dim;
      gdn.value_heads = s.query_heads;
      gdn.value_head_dimension = s.head_dim;
      gdn.conv_kernel_size = 4;
      gdn.conv_activation = models::ActivationKind::kSilu;
      gdn.output_norm = make_norm(models::NormSpec::Kind::kRmsNormGated,
                                  models::ActivationKind::kSilu);
      layer.mixer = gdn;
    } else {
      models::AttentionMixerSpec attn;
      attn.query_heads = s.query_heads;
      attn.key_value_heads = s.kv_heads;
      attn.head_dimension = s.head_dim;
      attn.attention_scale = 1.0 / std::sqrt(static_cast<double>(s.head_dim));
      attn.mask = models::AttentionMaskSpec{};
      if (s.sliding_window > 0) {
        attn.mask.kind = models::AttentionMaskSpec::Kind::kSlidingWindowCausal;
        attn.mask.sliding_window = s.sliding_window;
      } else {
        attn.mask.kind = models::AttentionMaskSpec::Kind::kCausal;
      }
      attn.rope = models::RopeSpec{};
      attn.rope.theta = s.rope_theta;
      attn.rope.dimension = s.rope_dim;
      attn.rope.partial_rotary_factor =
          static_cast<double>(s.rope_dim) / static_cast<double>(s.head_dim);
      attn.rope.scaling = s.rope_scaling;
      if (s.q_norm_kind.has_value()) {
        attn.query_norm = make_norm(*s.q_norm_kind);
      }
      if (s.k_norm_kind.has_value()) {
        attn.key_norm = make_norm(*s.k_norm_kind);
      }
      if (s.v_norm_kind.has_value()) {
        attn.value_norm = make_norm(*s.v_norm_kind);
      }
      if (s.output_gate && l == 0) {
        attn.output_gate = models::ActivationKind::kSigmoid;
      }
      attn.value_reuses_key_projection = s.value_reuses_key_projection;
      if (s.sparse_indexer && l == 0) {
        models::SparseIndexerSpec sp{};
        sp.num_heads = 2;
        sp.kv_heads = 1;
        sp.head_dimension = 16;
        sp.compress_ratio = 4;
        sp.token_budget = 64;
        sp.selected_groups = 16;
        attn.sparse_indexer = sp;
      }
      layer.mixer = std::move(attn);
    }
    model.layers.push_back(std::move(layer));

    if (!(s.gated_deltanet && l == 0)) {
      models::StateSpec st{};
      st.id = l;
      st.layer = l;
      st.role = models::StateRole::kKeyValueCache;
      if (s.sliding_window > 0) {
        st.geometry = models::SlidingWindowKvState{
            .key_value_heads = s.kv_heads,
            .key_dimension = s.head_dim,
            .value_dimension = s.head_dim,
            .window_tokens = s.sliding_window,
            .distinct_k_and_v = true,
        };
      } else {
        st.geometry = models::FullHistoryKvState{
            .key_value_heads = s.kv_heads,
            .key_dimension = s.head_dim,
            .value_dimension = s.head_dim,
            .distinct_k_and_v = true,
        };
      }
      model.state.push_back(std::move(st));
    }
  }

  return SyntheticAttentionFixture{
      .store_dir = std::move(store_dir),
      .derived_dir = std::move(derived_dir),
      .store = std::move(store),
      .model = std::move(model),
  };
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_ATTENTION_FIXTURE_HPP_
