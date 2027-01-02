// Qwen4 MoE adapter (Qwen4MoeForConditionalGeneration / Qwen4MoeForCausalLM).
//
// Sources for semantics, tensor names, defaults and state geometries:
//  - Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8
//    (config.json, generation_config.json, tokenizer_config.json,
//     model.safetensors.index.json, safetensors headers).
//  - huggingface/transformers@74b176d73f676e79b6b80fd240b16543898e43af
//    (models/qwen4_moe/configuration_qwen4_moe.py,
//     models/qwen4_moe/modeling_qwen4_moe.py).

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "models/adapters/adapters_internal.hpp"
#include "models/adapters/component_classifier.hpp"

namespace metallm::models {

namespace {

enum class Qwen4LayerKind : std::uint8_t {
  kLinearAttention,
  kIndexedAttention,
};

struct Qwen4Config {
  std::uint64_t layers = 0;
  std::uint64_t hidden = 0;
  std::uint64_t vocab_size = 0;
  std::uint64_t max_context = 0;
  double norm_epsilon = 1e-6;
  std::uint64_t hc_count = 0;
  std::uint64_t hc_lowrank = 0;
  std::uint64_t hc_hidden_size = 0;
  std::uint64_t query_heads = 0;
  std::uint64_t key_value_heads = 0;
  std::uint64_t head_dim = 0;
  std::uint64_t indexer_n_heads = 0;
  std::uint64_t indexer_kv_heads = 0;
  std::uint64_t indexer_head_dim = 0;
  std::uint64_t indexer_compress_ratio = 0;
  std::uint64_t indexer_budget = 0;
  std::uint64_t indexer_selected_groups = 0;
  double rope_theta = 10000000.0;
  double partial_rotary_factor = 1.0;
  std::uint64_t linear_key_heads = 0;
  std::uint64_t linear_key_head_dim = 0;
  std::uint64_t linear_value_heads = 0;
  std::uint64_t linear_value_head_dim = 0;
  std::uint64_t linear_conv_kernel_dim = 0;
  std::uint64_t num_experts = 0;
  std::uint64_t active_experts = 0;
  std::uint64_t moe_intermediate = 0;
  std::uint64_t shared_intermediate = 0;
  std::uint64_t ple_conv_kernel_size = 4;
  std::uint64_t ple_embed_dim = 0;
  std::uint64_t ngram_size = 3;
  std::uint64_t heads_per_ngram = 8;
  std::uint64_t ngram_heads = 0;
  std::uint64_t ngram_head_dim = 0;
  std::uint64_t split_ngram_parts = 512;
  std::uint64_t mtp_layers = 0;
  std::optional<std::uint64_t> vision_depth;
  std::optional<std::uint32_t> text_eos_token_id;
  std::string architecture;
  std::vector<std::uint32_t> mrope_section;
  std::set<std::uint32_t> ple_zero_indexed_layers;
  std::vector<Qwen4LayerKind> schedule;
  std::uint32_t rotary_dim = 0;
  bool conditional_generation = true;
  ActivationKind hidden_act = ActivationKind::kSilu;
  bool tie_word_embeddings = false;
  bool mrope_interleaved = false;
  ActivationKind linear_output_gate = ActivationKind::kSigmoid;
  bool norm_topk_prob = true;
  std::optional<Encoding> linear_state_encoding;
};

const MetadataEntry* text_entry(const AdapterMetadata& m, bool nested,
                                std::string_view key) {
  if (nested) {
    std::string full = "text_config.";
    full.append(key);
    return m.json("config.json", full);
  }
  return m.json("config.json", key);
}

std::string text_source_label(bool nested, std::string_view key) {
  std::string out = nested ? "config.json:text_config." : "config.json:";
  out.append(key);
  return out;
}

Result<Qwen4Config> parse_config(const ArtifactDescription& artifact,
                                 const AdapterMetadata& m,
                                 const std::string& arch,
                                 std::vector<ConfigProvenance>& provenance) {
  Qwen4Config c;
  c.architecture = arch;
  c.conditional_generation = (arch == "Qwen4MoeForConditionalGeneration");
  const bool nested = c.conditional_generation;

  const auto req_uint = [&](std::string_view key,
                            std::uint64_t& out) -> Result<void> {
    const auto v = AdapterMetadata::as_uint(text_entry(m, nested, key));
    if (!v) {
      return adaptation_error(
          artifact, ErrorCode::kInconsistent,
          "missing or invalid " + text_source_label(nested, key));
    }
    out = *v;
    return {};
  };

  if (auto ok = req_uint("num_hidden_layers", c.layers); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("hidden_size", c.hidden); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("vocab_size", c.vocab_size); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("max_position_embeddings", c.max_context); !ok) {
    return std::unexpected(ok.error());
  }

  if (const auto eps =
          AdapterMetadata::as_double(text_entry(m, nested, "rms_norm_eps"))) {
    c.norm_epsilon = *eps;
    provenance.push_back(
        ConfigProvenance{.parameter = "norm_epsilon",
                         .origin = ConfigOrigin::kExplicit,
                         .source = text_source_label(nested, "rms_norm_eps")});
  } else {
    c.norm_epsilon = 1e-6;
    provenance.push_back(
        ConfigProvenance{.parameter = "norm_epsilon",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "qwen4_moe_default"});
  }

  if (const auto act_str =
          AdapterMetadata::as_string(text_entry(m, nested, "hidden_act"))) {
    const auto act = parse_activation(*act_str);
    if (!act) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported Qwen4 activation " + *act_str);
    }
    c.hidden_act = *act;
  } else {
    provenance.push_back(
        ConfigProvenance{.parameter = "hidden_act",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "qwen4_moe_default"});
  }

  // tie_word_embeddings: root config.json > text_config > family default false.
  if (const auto root_tie = AdapterMetadata::as_bool(
          m.json("config.json", "tie_word_embeddings"))) {
    c.tie_word_embeddings = *root_tie;
    provenance.push_back(
        ConfigProvenance{.parameter = "tie_word_embeddings",
                         .origin = ConfigOrigin::kExplicit,
                         .source = "config.json:tie_word_embeddings"});
  } else if (const auto nested_tie = AdapterMetadata::as_bool(
                 text_entry(m, nested, "tie_word_embeddings"))) {
    c.tie_word_embeddings = *nested_tie;
    provenance.push_back(ConfigProvenance{
        .parameter = "tie_word_embeddings",
        .origin = ConfigOrigin::kExplicit,
        .source = text_source_label(nested, "tie_word_embeddings")});
  } else {
    c.tie_word_embeddings = false;
    provenance.push_back(
        ConfigProvenance{.parameter = "tie_word_embeddings",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "qwen4_moe_default"});
  }

  if (AdapterMetadata::as_bool(text_entry(m, nested, "attention_bias"))
          .value_or(false)) {
    return adaptation_error(artifact, ErrorCode::kUnsupported,
                            "attention biases are not supported in Qwen4");
  }

  // Hyper-connections (Qwen4MoeTextConfig defaults: hc_count=4,
  // hc_lowrank=320).
  if (const auto hc_cnt =
          AdapterMetadata::as_uint(text_entry(m, nested, "hc_count"))) {
    c.hc_count = *hc_cnt;
  } else {
    c.hc_count = 4;
    provenance.push_back(
        ConfigProvenance{.parameter = "hc_count",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "qwen4_moe_default"});
  }
  if (const auto hc_lr =
          AdapterMetadata::as_uint(text_entry(m, nested, "hc_lowrank"))) {
    c.hc_lowrank = *hc_lr;
  } else {
    c.hc_lowrank = 320;
    provenance.push_back(
        ConfigProvenance{.parameter = "hc_lowrank",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "qwen4_moe_default"});
  }
  if (const auto hc_h =
          AdapterMetadata::as_uint(text_entry(m, nested, "hc_hidden_size"))) {
    c.hc_hidden_size = *hc_h;
  } else {
    c.hc_hidden_size = c.hc_count * c.hidden;
    provenance.push_back(ConfigProvenance{.parameter = "hc_hidden_size",
                                          .origin = ConfigOrigin::kDerived,
                                          .source = "hc_count*hidden_size"});
  }

  // Layer schedule.
  const auto layer_types =
      AdapterMetadata::as_string_array(text_entry(m, nested, "layer_types"));
  if (!layer_types || layer_types->size() != c.layers) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "layer_types must be present and match num_hidden_layers");
  }
  bool has_linear = false;
  bool has_indexed = false;
  bool remapped_full_attention = false;
  c.schedule.reserve(c.layers);
  for (std::size_t i = 0; i < layer_types->size(); ++i) {
    const std::string& kind = (*layer_types)[i];
    if (kind == "linear_attention") {
      c.schedule.push_back(Qwen4LayerKind::kLinearAttention);
      has_linear = true;
    } else if (kind == "indexed_attention" || kind == "full_attention") {
      c.schedule.push_back(Qwen4LayerKind::kIndexedAttention);
      has_indexed = true;
      if (kind == "full_attention") {
        remapped_full_attention = true;
      }
    } else {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported Qwen4 layer type " + kind);
    }
  }
  if (remapped_full_attention) {
    provenance.push_back(ConfigProvenance{
        .parameter = "full_attention_mixer",
        .origin = ConfigOrigin::kDerived,
        .source = "Qwen4MoeTextConfig.__post_init__:indexed_attention"});
  }

  // Attention & sparse indexer parameters using exact upstream config keys
  // (configuration_qwen4_moe.py:224-248).
  if (has_indexed) {
    if (auto ok = req_uint("num_attention_heads", c.query_heads); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("num_key_value_heads", c.key_value_heads); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("head_dim", c.head_dim); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("indexer_n_heads", c.indexer_n_heads); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("indexer_kv_heads", c.indexer_kv_heads); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("indexer_head_dim", c.indexer_head_dim); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("indexer_compress_ratio", c.indexer_compress_ratio);
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("indexer_budget", c.indexer_budget); !ok) {
      return std::unexpected(ok.error());
    }
    if (const auto theta = AdapterMetadata::as_double(
            text_entry(m, nested, "rope_parameters.rope_theta"))) {
      c.rope_theta = *theta;
    } else if (const auto legacy_theta = AdapterMetadata::as_double(
                   text_entry(m, nested, "rope_theta"))) {
      c.rope_theta = *legacy_theta;
    } else {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "missing rope_parameters.rope_theta");
    }
    if (const auto prf = AdapterMetadata::as_double(
            text_entry(m, nested, "rope_parameters.partial_rotary_factor"))) {
      c.partial_rotary_factor = *prf;
    } else if (const auto top_prf = AdapterMetadata::as_double(
                   text_entry(m, nested, "partial_rotary_factor"))) {
      c.partial_rotary_factor = *top_prf;
    } else {
      c.partial_rotary_factor = 1.0;
    }
    c.mrope_interleaved =
        AdapterMetadata::as_bool(
            text_entry(m, nested, "rope_parameters.mrope_interleaved"))
            .value_or(false);
    if (const auto sections = AdapterMetadata::as_uint_array(
            text_entry(m, nested, "rope_parameters.mrope_section"))) {
      for (const std::uint64_t s : *sections) {
        if (s > UINT32_MAX) {
          return adaptation_error(artifact, ErrorCode::kInconsistent,
                                  "mrope_section element exceeds 32 bits");
        }
        c.mrope_section.push_back(static_cast<std::uint32_t>(s));
      }
    }
  }

  // Linear attention (Gated DeltaNet).
  if (has_linear) {
    if (auto ok = req_uint("linear_num_key_heads", c.linear_key_heads); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("linear_key_head_dim", c.linear_key_head_dim); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("linear_num_value_heads", c.linear_value_heads);
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("linear_value_head_dim", c.linear_value_head_dim);
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
        !ok) {
      return std::unexpected(ok.error());
    }
    if (const auto gate_str = AdapterMetadata::as_string(
            text_entry(m, nested, "output_gate_type"))) {
      const auto gate = parse_activation(*gate_str);
      if (!gate) {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unsupported output_gate_type " + *gate_str);
      }
      c.linear_output_gate = *gate;
    } else {
      c.linear_output_gate = c.hidden_act;
      provenance.push_back(ConfigProvenance{.parameter = "output_gate_type",
                                            .origin = ConfigOrigin::kDerived,
                                            .source = "hidden_act"});
    }
    if (const auto ssm_dtype = AdapterMetadata::as_string(
            text_entry(m, nested, "mamba_ssm_dtype"))) {
      if (*ssm_dtype == "float32") {
        c.linear_state_encoding = Encoding::kF32;
      } else if (*ssm_dtype == "bfloat16") {
        c.linear_state_encoding = Encoding::kBF16;
      } else if (*ssm_dtype == "float16") {
        c.linear_state_encoding = Encoding::kF16;
      } else {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unsupported mamba_ssm_dtype " + *ssm_dtype);
      }
    }
  }

  // MoE parameters.
  if (auto ok = req_uint("num_experts", c.num_experts); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("num_experts_per_tok", c.active_experts); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("moe_intermediate_size", c.moe_intermediate); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok =
          req_uint("shared_expert_intermediate_size", c.shared_intermediate);
      !ok) {
    return std::unexpected(ok.error());
  }
  if (const auto norm_topk =
          AdapterMetadata::as_bool(text_entry(m, nested, "norm_topk_prob"))) {
    c.norm_topk_prob = *norm_topk;
    provenance.push_back(ConfigProvenance{
        .parameter = "norm_topk_prob",
        .origin = ConfigOrigin::kExplicit,
        .source = text_source_label(nested, "norm_topk_prob")});
  } else {
    c.norm_topk_prob = true;
    provenance.push_back(
        ConfigProvenance{.parameter = "norm_topk_prob",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "qwen4_moe_default"});
  }

  // Text-model EOS token ID (used by Qwen4MoeTextNGramEmbedding for n-gram
  // history initialization and reset; modeling_qwen4_moe.py:805).
  const auto text_eos =
      AdapterMetadata::as_token_ids(text_entry(m, nested, "eos_token_id"));
  if (!text_eos.empty()) {
    c.text_eos_token_id = text_eos.front();
  }

  // PLE / n-gram parameters using exact upstream keys
  // (configuration_qwen4_moe.py:149-157, 184-185, 250-275).
  const MetadataEntry* ple_ids_entry = text_entry(m, nested, "ple_layer_ids");
  if (ple_ids_entry != nullptr && !AdapterMetadata::is_null(ple_ids_entry)) {
    const auto ple_ids = AdapterMetadata::as_uint_array(ple_ids_entry);
    if (!ple_ids) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "invalid ple_layer_ids array");
    }
    for (const std::uint64_t one_based : *ple_ids) {
      if (one_based == 0 || one_based > c.layers) {
        return adaptation_error(artifact, ErrorCode::kInconsistent,
                                "ple_layer_ids entry " +
                                    std::to_string(one_based) +
                                    " out of 1..num_hidden_layers range");
      }
      c.ple_zero_indexed_layers.insert(
          static_cast<std::uint32_t>(one_based - 1));
    }
    if (!c.ple_zero_indexed_layers.empty()) {
      provenance.push_back(ConfigProvenance{
          .parameter = "ple_layers",
          .origin = ConfigOrigin::kDerived,
          .source = "1-indexed ple_layer_ids -> 0-indexed layers"});

      const auto read_ple_uint =
          [&](std::string_view key,
              std::uint64_t fallback) -> Result<std::uint64_t> {
        const MetadataEntry* e = text_entry(m, nested, key);
        if (e == nullptr || AdapterMetadata::is_null(e)) {
          provenance.push_back(
              ConfigProvenance{.parameter = std::string(key),
                               .origin = ConfigOrigin::kFamilyDefault,
                               .source = "qwen4_moe_default"});
          return fallback;
        }
        const auto v = AdapterMetadata::as_uint(e);
        if (!v) {
          return adaptation_error(artifact, ErrorCode::kInconsistent,
                                  "invalid " + text_source_label(nested, key));
        }
        provenance.push_back(
            ConfigProvenance{.parameter = std::string(key),
                             .origin = ConfigOrigin::kExplicit,
                             .source = text_source_label(nested, key)});
        return *v;
      };

      auto ksize = read_ple_uint("ple_conv_kernel_size", 4);
      if (!ksize) {
        return std::unexpected(ksize.error());
      }
      c.ple_conv_kernel_size = *ksize;

      auto nsize = read_ple_uint("ngram_size", 3);
      if (!nsize) {
        return std::unexpected(nsize.error());
      }
      c.ngram_size = *nsize;

      auto hpn = read_ple_uint("heads_per_ngram", 8);
      if (!hpn) {
        return std::unexpected(hpn.error());
      }
      c.heads_per_ngram = *hpn;

      const MetadataEntry* ped = text_entry(m, nested, "ple_embed_dim");
      if (ped == nullptr || AdapterMetadata::is_null(ped)) {
        c.ple_embed_dim = c.hidden;
        provenance.push_back(ConfigProvenance{.parameter = "ple_embed_dim",
                                              .origin = ConfigOrigin::kDerived,
                                              .source = "hidden_size"});
      } else if (const auto v = AdapterMetadata::as_uint(ped)) {
        c.ple_embed_dim = *v;
        provenance.push_back(ConfigProvenance{
            .parameter = "ple_embed_dim",
            .origin = ConfigOrigin::kExplicit,
            .source = text_source_label(nested, "ple_embed_dim")});
      } else {
        return adaptation_error(
            artifact, ErrorCode::kInconsistent,
            "invalid " + text_source_label(nested, "ple_embed_dim"));
      }

      auto parts = read_ple_uint("split_ngram_parts", 512);
      if (!parts) {
        return std::unexpected(parts.error());
      }
      c.split_ngram_parts = *parts;
    }
  }

  // Optional component bounds for strict unselected tensor classification.
  c.vision_depth =
      AdapterMetadata::as_uint(m.json("config.json", "vision_config.depth"));
  c.mtp_layers =
      AdapterMetadata::as_uint(text_entry(m, nested, "mtp_num_hidden_layers"))
          .value_or(0);

  return c;
}

Result<void> validate_config(const ArtifactDescription& artifact,
                             Qwen4Config& c) {
  const auto bad = [&](std::string detail) {
    return adaptation_error(artifact, ErrorCode::kInconsistent,
                            std::move(detail));
  };
  if (c.layers == 0 || c.layers > 4096) {
    return bad("layer count out of range");
  }
  if (c.hidden == 0 || c.vocab_size == 0 || c.max_context == 0) {
    return bad("model core dimension is zero");
  }
  if (!(c.norm_epsilon > 0) || !std::isfinite(c.norm_epsilon)) {
    return bad("norm epsilon must be positive and finite");
  }
  if (c.hc_count <= 1 || c.hc_lowrank == 0 ||
      c.hc_hidden_size != c.hc_count * c.hidden) {
    return bad("invalid hyper-connection dimensions");
  }
  if (c.num_experts == 0 || c.active_experts == 0 ||
      c.active_experts > c.num_experts || c.moe_intermediate == 0 ||
      c.shared_intermediate == 0) {
    return bad("invalid MoE expert configuration");
  }
  if (c.num_experts > UINT32_MAX || c.active_experts > UINT32_MAX ||
      c.hc_count > UINT32_MAX || c.hc_lowrank > UINT32_MAX) {
    return bad("MoE or hyper-connection count exceeds 32 bits");
  }

  bool has_indexed = false;
  bool has_linear = false;
  for (const Qwen4LayerKind kind : c.schedule) {
    has_indexed |= (kind == Qwen4LayerKind::kIndexedAttention);
    has_linear |= (kind == Qwen4LayerKind::kLinearAttention);
  }
  if (has_indexed) {
    if (c.query_heads == 0 || c.key_value_heads == 0 || c.head_dim == 0 ||
        c.query_heads % c.key_value_heads != 0) {
      return bad("invalid attention head configuration");
    }
    if (c.indexer_n_heads == 0 || c.indexer_head_dim == 0 ||
        c.indexer_compress_ratio == 0 || c.indexer_budget == 0) {
      return bad("invalid sparse indexer configuration");
    }
    if (c.indexer_kv_heads != 1) {
      return bad("Qwen4 QSA requires indexer_kv_heads == 1");
    }
    if (c.indexer_budget % c.indexer_compress_ratio != 0) {
      return bad("indexer_budget must be divisible by indexer_compress_ratio");
    }
    c.indexer_selected_groups = c.indexer_budget / c.indexer_compress_ratio;
    if (!(c.rope_theta > 0) || !std::isfinite(c.rope_theta) ||
        !(c.partial_rotary_factor > 0.0 && c.partial_rotary_factor <= 1.0)) {
      return bad("invalid rotary embedding parameters");
    }
    const double raw_rotary =
        static_cast<double>(c.head_dim) * c.partial_rotary_factor;
    const auto rotary_dim =
        static_cast<std::uint64_t>(std::llround(raw_rotary));
    if (std::abs(raw_rotary - static_cast<double>(rotary_dim)) > 1e-6 ||
        rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > c.head_dim) {
      return bad(
          "rotary dimension must be a positive even integer <= head_dim");
    }
    if (rotary_dim > c.indexer_head_dim) {
      return bad("attention rotary dimension exceeds indexer_head_dim");
    }
    c.rotary_dim = static_cast<std::uint32_t>(rotary_dim);
    if (!c.mrope_section.empty()) {
      std::uint64_t section_sum = 0;
      for (const std::uint32_t s : c.mrope_section) {
        section_sum += s;
      }
      if (section_sum * 2 != rotary_dim) {
        return bad("mrope_section sum * 2 does not match rotary dimension");
      }
    }
  }
  if (has_linear) {
    if (c.linear_key_heads == 0 || c.linear_key_head_dim == 0 ||
        c.linear_value_heads == 0 || c.linear_value_head_dim == 0 ||
        c.linear_conv_kernel_dim == 0 ||
        c.linear_value_heads % c.linear_key_heads != 0) {
      return bad("invalid linear attention configuration");
    }
  }
  if (!c.ple_zero_indexed_layers.empty()) {
    for (const std::uint32_t layer : c.ple_zero_indexed_layers) {
      if (c.schedule[layer] != Qwen4LayerKind::kLinearAttention) {
        return bad("Qwen4 PLE is supported on linear_attention layers only");
      }
    }
    if (c.ngram_size < 2 || c.heads_per_ngram == 0 ||
        c.ple_conv_kernel_size < 2 || c.split_ngram_parts == 0 ||
        c.ple_embed_dim == 0) {
      return bad("invalid PLE / n-gram configuration");
    }
    c.ngram_heads = (c.ngram_size - 1) * c.heads_per_ngram;
    if (c.ngram_heads == 0 || c.ngram_heads > UINT32_MAX ||
        c.ple_embed_dim % c.ngram_heads != 0) {
      return bad(
          "ple_embed_dim must be positive and divisible by "
          "(ngram_size - 1) * heads_per_ngram");
    }
    c.ngram_head_dim = c.ple_embed_dim / c.ngram_heads;
    if (c.ngram_head_dim == 0 || c.ngram_head_dim > UINT32_MAX ||
        c.split_ngram_parts > UINT32_MAX || c.heads_per_ngram > UINT32_MAX ||
        c.ple_conv_kernel_size > UINT32_MAX || c.ngram_size > UINT32_MAX) {
      return bad("PLE / n-gram dimension out of range");
    }
    if (!c.text_eos_token_id.has_value()) {
      return bad("text_config.eos_token_id is required when PLE is enabled");
    }
  }
  return {};
}

Result<TokenizerSpec> build_tokenizer(
    const ArtifactDescription& artifact, const AdapterMetadata& m,
    const Qwen4Config& c, std::vector<ConfigProvenance>& provenance) {
  const auto root_cls = AdapterMetadata::as_string(
      m.json("tokenizer_config.json", "tokenizer_class", /*root_only=*/true));
  const auto compat_cls = AdapterMetadata::as_string(
      m.json_path("tokenizer-compat/tokenizer_config.json", "tokenizer_class"));
  bool has_tiktoken = false;
  bool has_root_tok_json = false;
  bool has_root_vocab = false;
  bool has_root_merges = false;
  bool has_compat_tok_json = false;
  bool has_compat_vocab = false;
  bool has_compat_merges = false;

  std::vector<std::uint32_t> primary_files;
  std::vector<std::uint32_t> compat_files;
  std::optional<std::uint32_t> root_template;
  std::optional<std::uint32_t> compat_template;

  const auto& files = artifact.manifest.files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string& path = files[i].path;
    const bool is_compat = path.starts_with("tokenizer-compat/");
    const std::size_t slash = path.rfind('/');
    const std::string_view base =
        slash == std::string_view::npos
            ? std::string_view(path)
            : std::string_view(path).substr(slash + 1);
    if (!is_compat) {
      if (base == "tiktoken.model") {
        has_tiktoken = true;
      } else if (base == "tokenizer.json") {
        has_root_tok_json = true;
      } else if (base == "vocab.json") {
        has_root_vocab = true;
      } else if (base == "merges.txt") {
        has_root_merges = true;
      }
    } else {
      if (base == "tokenizer.json") {
        has_compat_tok_json = true;
      } else if (base == "vocab.json") {
        has_compat_vocab = true;
      } else if (base == "merges.txt") {
        has_compat_merges = true;
      }
    }
    if (files[i].role == FileRole::kTokenizer) {
      if (is_compat) {
        compat_files.push_back(static_cast<std::uint32_t>(i));
      } else {
        primary_files.push_back(static_cast<std::uint32_t>(i));
      }
    }
    if (!is_compat && base == "chat_template.jinja") {
      root_template = static_cast<std::uint32_t>(i);
    } else if (is_compat && base == "chat_template.jinja") {
      compat_template = static_cast<std::uint32_t>(i);
      compat_files.push_back(static_cast<std::uint32_t>(i));
    }
  }

  const bool has_root_alt =
      has_root_tok_json || (has_root_vocab && has_root_merges);
  const bool has_compat_alt =
      has_compat_tok_json || (has_compat_vocab && has_compat_merges);
  if (!has_tiktoken && !has_root_alt && !has_compat_alt) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "missing required tokenizer payload for Qwen4 text generation "
        "(expected tiktoken.model, tokenizer.json, vocab.json+merges.txt, or "
        "complete tokenizer-compat assets)");
  }

  TokenizerSpec::Source source = TokenizerSpec::Source::kTokenizerJson;
  std::string model_name;
  std::vector<std::uint32_t> active_files;
  std::vector<std::uint32_t> secondary_compat;
  std::optional<std::uint32_t> selected_template;
  bool compat_promoted_to_primary = false;
  if (has_tiktoken) {
    source = TokenizerSpec::Source::kTiktokenCustom;
    model_name = root_cls.value_or("Qwen4Tokenizer");
    active_files = std::move(primary_files);
    secondary_compat = std::move(compat_files);
    // Native tiktoken protocol must never silently borrow the compatibility
    // Jinja template from tokenizer-compat/.
    selected_template = root_template;
  } else if (has_root_alt) {
    source = has_root_tok_json ? TokenizerSpec::Source::kTokenizerJson
                               : TokenizerSpec::Source::kVocabAndMerges;
    model_name = root_cls.value_or(compat_cls.value_or("Qwen4Tokenizer"));
    active_files = std::move(primary_files);
    secondary_compat = std::move(compat_files);
    selected_template = root_template;
  } else {
    // Complete alternate tokenizer-compat path promoted to primary.
    source = has_compat_tok_json ? TokenizerSpec::Source::kTokenizerJson
                                 : TokenizerSpec::Source::kVocabAndMerges;
    model_name = compat_cls.value_or(root_cls.value_or("Qwen2Tokenizer"));
    active_files = std::move(compat_files);
    selected_template = compat_template;
    compat_promoted_to_primary = true;
  }

  TokenizerSpec spec{.source = source,
                     .model = std::move(model_name),
                     .vocabulary_size = c.vocab_size,
                     .file_indices = std::move(active_files),
                     .compat_file_indices = std::move(secondary_compat),
                     .bos_token = std::nullopt,
                     .pad_token = std::nullopt,
                     .eos_tokens = {},
                     .chat_template_file = selected_template,
                     .chat_template_key = std::nullopt};

  if (!spec.chat_template_file) {
    if (const MetadataEntry* t =
            m.json("tokenizer_config.json", "chat_template",
                   /*root_only=*/!compat_promoted_to_primary)) {
      spec.chat_template_file = t->file_index;
      spec.chat_template_key = t->key;
    }
  }

  if (const auto bos = AdapterMetadata::as_uint(
          m.json("generation_config.json", "bos_token_id"));
      bos && *bos <= UINT32_MAX) {
    spec.bos_token = static_cast<std::uint32_t>(*bos);
  } else if (const auto nested_bos = AdapterMetadata::as_uint(
                 text_entry(m, c.conditional_generation, "bos_token_id"));
             nested_bos && *nested_bos <= UINT32_MAX) {
    spec.bos_token = static_cast<std::uint32_t>(*nested_bos);
  }
  if (const auto pad = AdapterMetadata::as_uint(
          m.json("generation_config.json", "pad_token_id"));
      pad && *pad <= UINT32_MAX) {
    spec.pad_token = static_cast<std::uint32_t>(*pad);
  } else if (const auto nested_pad = AdapterMetadata::as_uint(
                 text_entry(m, c.conditional_generation, "pad_token_id"));
             nested_pad && *nested_pad <= UINT32_MAX) {
    spec.pad_token = static_cast<std::uint32_t>(*nested_pad);
  }

  const std::array<std::pair<const MetadataEntry*, std::string_view>, 4>
      eos_sources{
          {{m.json("generation_config.json", "eos_token_id"),
            "generation_config.json:eos_token_id"},
           {m.json("config.json", "eos_token_id"), "config.json:eos_token_id"},
           {text_entry(m, c.conditional_generation, "eos_token_id"),
            c.conditional_generation ? "config.json:text_config.eos_token_id"
                                     : "config.json:eos_token_id"},
           {m.json("tokenizer_config.json", "eos_token_id",
                   /*root_only=*/true),
            "tokenizer_config.json:eos_token_id"}}};
  spec.eos_tokens = resolve_eos_tokens(eos_sources, provenance);
  return spec;
}

class Qwen4MoeAdapter final : public ModelAdapter {
 public:
  std::string_view family() const override { return "qwen4_moe"; }

  bool claims(const ArtifactDescription& artifact) const override {
    const AdapterMetadata m(artifact);
    static constexpr std::array<std::string_view, 2> kArchs{
        "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"};
    return match_hf_architecture(m, kArchs).has_value();
  }

  Result<ResolvedModel> resolve(
      const ArtifactDescription& artifact,
      const ModelSelection& selection) const override {
    if (selection.entry_point != EntryPoint::kTextGeneration) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "Qwen4 supports text generation selection only");
    }
    for (const ComponentKind extra : selection.extra_components) {
      if (extra != ComponentKind::kTextDecoder &&
          extra != ComponentKind::kAuxiliaryEmbedding) {
        return adaptation_error(
            artifact, ErrorCode::kUnsupported,
            "selecting vision or multi-token prediction components is not "
            "supported yet");
      }
    }
    if (artifact.format != ContainerFormat::kSafetensors) {
      return adaptation_error(
          artifact, ErrorCode::kUnsupported,
          "Qwen4 MoE is resolved from Safetensors packages only");
    }
    const TensorSet* tensors = artifact.tensors ? &*artifact.tensors : nullptr;
    if (tensors == nullptr) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "artifact exposes no tensors");
    }

    const AdapterMetadata m(artifact);
    static constexpr std::array<std::string_view, 2> kArchs{
        "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"};
    const auto arch = match_hf_architecture(m, kArchs);
    if (!arch) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "missing Qwen4 architecture declaration");
    }

    std::vector<ConfigProvenance> provenance;
    auto cfg = parse_config(artifact, m, *arch, provenance);
    if (!cfg) {
      return std::unexpected(cfg.error());
    }
    if (auto ok = validate_config(artifact, *cfg); !ok) {
      return std::unexpected(ok.error());
    }

    auto tokenizer = build_tokenizer(artifact, m, *cfg, provenance);
    if (!tokenizer) {
      return std::unexpected(tokenizer.error());
    }

    const std::string lm_prefix =
        cfg->conditional_generation ? "model.language_model." : "model.";

    std::vector<TensorBinding> bindings;
    std::set<std::size_t> used;
    std::vector<std::uint32_t> text_tensors;
    std::vector<std::uint32_t> ple_tensors;

    const auto record_tensor = [&](ComponentKind comp, std::uint32_t idx) {
      used.insert(idx);
      if (comp == ComponentKind::kAuxiliaryEmbedding) {
        ple_tensors.push_back(idx);
      } else {
        text_tensors.push_back(idx);
      }
    };

    const auto bind =
        [&](ComponentKind comp, TensorRole role,
            std::optional<std::uint32_t> layer,
            std::optional<std::uint32_t> group, const std::string& name,
            const std::vector<std::uint64_t>& shape) -> Result<std::uint32_t> {
      const auto index = tensors->find(name);
      if (!index) {
        return adaptation_error(artifact, ErrorCode::kInconsistent,
                                "missing tensor " + name);
      }
      const auto actual = outermost_first(tensors->tensors[*index]);
      if (actual != shape) {
        return adaptation_error(artifact, ErrorCode::kInconsistent,
                                "tensor " + name + " has shape " +
                                    shape_text(actual) + ", expected " +
                                    shape_text(shape));
      }
      const auto idx = static_cast<std::uint32_t>(*index);
      record_tensor(comp, idx);
      const auto binding_idx = static_cast<std::uint32_t>(bindings.size());
      bindings.push_back(TensorBinding{.component = comp,
                                       .role = role,
                                       .layer = layer,
                                       .group = group,
                                       .tensor = idx,
                                       .logical_shape = shape,
                                       .view = std::nullopt,
                                       .alias_of_binding = std::nullopt,
                                       .auxiliaries = {}});
      return binding_idx;
    };

    // Model-level text decoder weights.
    const std::vector<std::uint64_t> vocab_shape = {cfg->vocab_size,
                                                    cfg->hidden};
    auto embed_binding = bind(
        ComponentKind::kTextDecoder, TensorRole::kTokenEmbedding, std::nullopt,
        std::nullopt, lm_prefix + "embed_tokens.weight", vocab_shape);
    if (!embed_binding) {
      return std::unexpected(embed_binding.error());
    }
    if (auto ok = bind(ComponentKind::kTextDecoder, TensorRole::kOutputHcNorm,
                       std::nullopt, std::nullopt,
                       lm_prefix + "hyper_connection_mixer.hc_norm.weight",
                       {cfg->hc_hidden_size});
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = bind(
            ComponentKind::kTextDecoder, TensorRole::kOutputHcInputMixDown,
            std::nullopt, std::nullopt,
            lm_prefix + "hyper_connection_mixer.input_mix_weight_down.weight",
            {cfg->hc_lowrank, cfg->hc_hidden_size});
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = bind(
            ComponentKind::kTextDecoder, TensorRole::kOutputHcInputMixUp,
            std::nullopt, std::nullopt,
            lm_prefix + "hyper_connection_mixer.input_mix_weight_up.weight",
            {cfg->hc_hidden_size, cfg->hc_lowrank});
        !ok) {
      return std::unexpected(ok.error());
    }

    const bool has_head = tensors->find("lm_head.weight").has_value();
    if (!cfg->tie_word_embeddings && !has_head) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "untied Qwen4 model is missing lm_head.weight");
    }
    const bool tied = !has_head;
    if (tied) {
      bindings.push_back(
          TensorBinding{.component = ComponentKind::kTextDecoder,
                        .role = TensorRole::kOutputHead,
                        .layer = std::nullopt,
                        .group = std::nullopt,
                        .tensor = bindings[*embed_binding].tensor,
                        .logical_shape = vocab_shape,
                        .view = std::nullopt,
                        .alias_of_binding = *embed_binding,
                        .auxiliaries = {}});
    } else if (auto ok = bind(ComponentKind::kTextDecoder,
                              TensorRole::kOutputHead, std::nullopt,
                              std::nullopt, "lm_head.weight", vocab_shape);
               !ok) {
      return std::unexpected(ok.error());
    }

    // Shared norm & residual descriptors.
    const NormSpec unit_offset_norm{.kind = NormSpec::Kind::kRmsNormUnitOffset,
                                    .epsilon = cfg->norm_epsilon,
                                    .group_size = std::nullopt,
                                    .gate_activation = std::nullopt};
    const NormSpec grouped_hc_norm{
        .kind = NormSpec::Kind::kRmsNormUnitOffset,
        .epsilon = cfg->norm_epsilon,
        .group_size = static_cast<std::uint32_t>(cfg->hidden),
        .gate_activation = std::nullopt};
    const HyperConnectionResidualSpec hc_spec{
        .stream_count = static_cast<std::uint32_t>(cfg->hc_count),
        .low_rank = static_cast<std::uint32_t>(cfg->hc_lowrank),
        .expanded_hidden_size = cfg->hc_hidden_size,
        .stream_norm = grouped_hc_norm};

    std::vector<LayerSpec> layers;
    std::vector<StateSpec> state;
    layers.reserve(cfg->layers);
    std::uint32_t next_state_id = 0;

    for (std::uint32_t layer = 0; layer < cfg->layers; ++layer) {
      std::string lp = lm_prefix + "layers." + std::to_string(layer) + ".";

      const auto bind_hc = [&](std::string_view sub, TensorRole norm_role,
                               TensorRole down_role, TensorRole up_role,
                               TensorRole inject_role) -> Result<void> {
        const std::string hp = lp + std::string(sub) + ".";
        if (auto ok = bind(ComponentKind::kTextDecoder, norm_role, layer,
                           std::nullopt, hp + "hc_norm.weight",
                           {cfg->hc_hidden_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder, down_role, layer,
                           std::nullopt, hp + "input_mix_weight_down.weight",
                           {cfg->hc_lowrank, cfg->hc_hidden_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder, up_role, layer,
                           std::nullopt, hp + "input_mix_weight_up.weight",
                           {cfg->hc_hidden_size, cfg->hc_lowrank});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder, inject_role, layer,
                           std::nullopt, hp + "block_inject_weight.weight",
                           {cfg->hc_count, cfg->hc_hidden_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        return {};
      };

      if (auto ok =
              bind_hc("attn_hyper_connection", TensorRole::kAttentionHcNorm,
                      TensorRole::kAttentionHcInputMixDown,
                      TensorRole::kAttentionHcInputMixUp,
                      TensorRole::kAttentionHcBlockInject);
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = bind_hc("mlp_hyper_connection", TensorRole::kMlpHcNorm,
                            TensorRole::kMlpHcInputMixDown,
                            TensorRole::kMlpHcInputMixUp,
                            TensorRole::kMlpHcBlockInject);
          !ok) {
        return std::unexpected(ok.error());
      }

      // Mixer (linear_attention vs indexed_attention).
      MixerSpec mixer_spec;
      if (cfg->schedule[layer] == Qwen4LayerKind::kLinearAttention) {
        const std::uint64_t key_dim =
            cfg->linear_key_heads * cfg->linear_key_head_dim;
        const std::uint64_t val_dim =
            cfg->linear_value_heads * cfg->linear_value_head_dim;
        const std::uint64_t conv_dim = 2 * key_dim + val_dim;

        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionQkvProjection, layer,
                           std::nullopt, lp + "linear_attn.in_proj_qkv.weight",
                           {conv_dim, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionZProjection, layer,
                           std::nullopt, lp + "linear_attn.in_proj_z.weight",
                           {val_dim, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionAProjection, layer,
                           std::nullopt, lp + "linear_attn.in_proj_a.weight",
                           {cfg->linear_value_heads, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionBProjection, layer,
                           std::nullopt, lp + "linear_attn.in_proj_b.weight",
                           {cfg->linear_value_heads, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionConvWeight, layer,
                           std::nullopt, lp + "linear_attn.conv1d.weight",
                           {conv_dim, 1, cfg->linear_conv_kernel_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(ComponentKind::kTextDecoder,
                     TensorRole::kLinearAttentionALog, layer, std::nullopt,
                     lp + "linear_attn.A_log", {cfg->linear_value_heads});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(ComponentKind::kTextDecoder,
                     TensorRole::kLinearAttentionDtBias, layer, std::nullopt,
                     lp + "linear_attn.dt_bias", {cfg->linear_value_heads});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionNorm, layer,
                           std::nullopt, lp + "linear_attn.norm.weight",
                           {cfg->linear_value_head_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kLinearAttentionOutputProjection, layer,
                           std::nullopt, lp + "linear_attn.out_proj.weight",
                           {cfg->hidden, val_dim});
            !ok) {
          return std::unexpected(ok.error());
        }

        mixer_spec = GatedDeltaNetMixerSpec{
            .key_heads = static_cast<std::uint32_t>(cfg->linear_key_heads),
            .key_head_dimension =
                static_cast<std::uint32_t>(cfg->linear_key_head_dim),
            .value_heads = static_cast<std::uint32_t>(cfg->linear_value_heads),
            .value_head_dimension =
                static_cast<std::uint32_t>(cfg->linear_value_head_dim),
            .conv_kernel_size =
                static_cast<std::uint32_t>(cfg->linear_conv_kernel_dim),
            .conv_activation = ActivationKind::kSilu,
            .output_norm = NormSpec{.kind = NormSpec::Kind::kRmsNormGated,
                                    .epsilon = cfg->norm_epsilon,
                                    .group_size = std::nullopt,
                                    .gate_activation = cfg->linear_output_gate},
            .preferred_state_encoding = cfg->linear_state_encoding};

        state.push_back(StateSpec{
            .id = next_state_id++,
            .component = ComponentKind::kTextDecoder,
            .layer = layer,
            .role = StateRole::kRecurrentMatrix,
            .reset = StateResetPolicy::kZeroFill,
            .reset_token_id = std::nullopt,
            .geometry =
                FixedTensorState{
                    .shape = {cfg->linear_value_heads, cfg->linear_key_head_dim,
                              cfg->linear_value_head_dim},
                    .preferred_encoding = cfg->linear_state_encoding},
            .alias_of_state = std::nullopt});
        state.push_back(StateSpec{
            .id = next_state_id++,
            .component = ComponentKind::kTextDecoder,
            .layer = layer,
            .role = StateRole::kConvolutionHistory,
            .reset = StateResetPolicy::kZeroFill,
            .reset_token_id = std::nullopt,
            .geometry = FixedTensorState{.shape = {conv_dim,
                                                   cfg->linear_conv_kernel_dim},
                                         .preferred_encoding = std::nullopt},
            .alias_of_state = std::nullopt});
      } else {
        // Indexed attention (Qwen Sparse Attention).
        const std::uint64_t q_dim = cfg->query_heads * cfg->head_dim;
        const std::uint64_t kv_dim = cfg->key_value_heads * cfg->head_dim;
        const std::uint64_t idx_qk_dim =
            (cfg->indexer_n_heads + cfg->indexer_kv_heads) *
            cfg->indexer_head_dim;

        // Fused q_proj reshapes to [..., num_heads, 2 * head_dim] before
        // splitting last dim into (query, gate) (modeling_qwen4_moe.py:1439).
        // Head h reads query rows [h*2*D, h*2*D + D) and gate rows
        // [h*2*D + D, h*2*D + 2*D).
        const std::string q_name = lp + "self_attn.q_proj.weight";
        const auto q_idx = tensors->find(q_name);
        if (!q_idx) {
          return adaptation_error(artifact, ErrorCode::kInconsistent,
                                  "missing tensor " + q_name);
        }
        const std::vector<std::uint64_t> q_phys = {2 * q_dim, cfg->hidden};
        const auto q_actual = outermost_first(tensors->tensors[*q_idx]);
        if (q_actual != q_phys) {
          return adaptation_error(artifact, ErrorCode::kInconsistent,
                                  "tensor " + q_name + " has shape " +
                                      shape_text(q_actual) + ", expected " +
                                      shape_text(q_phys));
        }
        record_tensor(ComponentKind::kTextDecoder,
                      static_cast<std::uint32_t>(*q_idx));
        bindings.push_back(TensorBinding{
            .component = ComponentKind::kTextDecoder,
            .role = TensorRole::kQueryProjection,
            .layer = layer,
            .group = std::nullopt,
            .tensor = static_cast<std::uint32_t>(*q_idx),
            .logical_shape = {q_dim, cfg->hidden},
            .view = InterleavedBlockView{.axis = 0,
                                         .block_count = cfg->query_heads,
                                         .block_stride = 2 * cfg->head_dim,
                                         .initial_offset = 0,
                                         .block_extent = cfg->head_dim},
            .alias_of_binding = std::nullopt,
            .auxiliaries = {}});
        bindings.push_back(TensorBinding{
            .component = ComponentKind::kTextDecoder,
            .role = TensorRole::kQueryOutputGateProjection,
            .layer = layer,
            .group = std::nullopt,
            .tensor = static_cast<std::uint32_t>(*q_idx),
            .logical_shape = {q_dim, cfg->hidden},
            .view = InterleavedBlockView{.axis = 0,
                                         .block_count = cfg->query_heads,
                                         .block_stride = 2 * cfg->head_dim,
                                         .initial_offset = cfg->head_dim,
                                         .block_extent = cfg->head_dim},
            .alias_of_binding = std::nullopt,
            .auxiliaries = {}});

        if (auto ok =
                bind(ComponentKind::kTextDecoder, TensorRole::kKeyProjection,
                     layer, std::nullopt, lp + "self_attn.k_proj.weight",
                     {kv_dim, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(ComponentKind::kTextDecoder, TensorRole::kValueProjection,
                     layer, std::nullopt, lp + "self_attn.v_proj.weight",
                     {kv_dim, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(ComponentKind::kTextDecoder, TensorRole::kOutputProjection,
                     layer, std::nullopt, lp + "self_attn.o_proj.weight",
                     {cfg->hidden, q_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder, TensorRole::kQueryNorm,
                           layer, std::nullopt, lp + "self_attn.q_norm.weight",
                           {cfg->head_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder, TensorRole::kKeyNorm,
                           layer, std::nullopt, lp + "self_attn.k_norm.weight",
                           {cfg->head_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kIndexerQueryKeyProjection, layer,
                           std::nullopt,
                           lp + "self_attn.indexer.index_qk_proj.weight",
                           {idx_qk_dim, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kIndexerQueryNorm, layer, std::nullopt,
                           lp + "self_attn.indexer.q_layernorm.weight",
                           {cfg->indexer_head_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kTextDecoder,
                           TensorRole::kIndexerKeyNorm, layer, std::nullopt,
                           lp + "self_attn.indexer.k_layernorm.weight",
                           {cfg->indexer_head_dim});
            !ok) {
          return std::unexpected(ok.error());
        }

        const RopeSpec rope{
            .theta = cfg->rope_theta,
            .dimension = cfg->rotary_dim,
            .partial_rotary_factor = cfg->partial_rotary_factor,
            .scaling = cfg->mrope_section.empty()
                           ? RopeSpec::ScalingKind::kDefault
                           : RopeSpec::ScalingKind::kMultiDimensional,
            .mrope_section = cfg->mrope_section,
            .mrope_interleaved = cfg->mrope_interleaved};

        mixer_spec = AttentionMixerSpec{
            .query_heads = static_cast<std::uint32_t>(cfg->query_heads),
            .key_value_heads = static_cast<std::uint32_t>(cfg->key_value_heads),
            .head_dimension = static_cast<std::uint32_t>(cfg->head_dim),
            .attention_scale =
                1.0 / std::sqrt(static_cast<double>(cfg->head_dim)),
            .mask = AttentionMaskSpec{.kind = AttentionMaskSpec::Kind::kCausal,
                                      .sliding_window = std::nullopt},
            .rope = rope,
            .query_norm = unit_offset_norm,
            .key_norm = unit_offset_norm,
            .value_norm = std::nullopt,
            .output_gate = ActivationKind::kSigmoid,
            .value_reuses_key_projection = false,
            .sparse_indexer =
                SparseIndexerSpec{
                    .num_heads =
                        static_cast<std::uint32_t>(cfg->indexer_n_heads),
                    .kv_heads =
                        static_cast<std::uint32_t>(cfg->indexer_kv_heads),
                    .head_dimension =
                        static_cast<std::uint32_t>(cfg->indexer_head_dim),
                    .compress_ratio =
                        static_cast<std::uint32_t>(cfg->indexer_compress_ratio),
                    .token_budget = cfg->indexer_budget,
                    .selected_groups = cfg->indexer_selected_groups,
                    .query_norm = unit_offset_norm,
                    .key_norm = unit_offset_norm},
            .kv_source_layer = std::nullopt};

        state.push_back(StateSpec{
            .id = next_state_id++,
            .component = ComponentKind::kTextDecoder,
            .layer = layer,
            .role = StateRole::kKeyValueCache,
            .reset = StateResetPolicy::kZeroFill,
            .reset_token_id = std::nullopt,
            .geometry =
                FullHistoryKvState{
                    .key_value_heads =
                        static_cast<std::uint32_t>(cfg->key_value_heads),
                    .key_dimension = static_cast<std::uint32_t>(cfg->head_dim),
                    .value_dimension =
                        static_cast<std::uint32_t>(cfg->head_dim),
                    .distinct_k_and_v = true},
            .alias_of_state = std::nullopt});
        state.push_back(StateSpec{
            .id = next_state_id++,
            .component = ComponentKind::kTextDecoder,
            .layer = layer,
            .role = StateRole::kIndexerCompressedKeys,
            .reset = StateResetPolicy::kZeroFill,
            .reset_token_id = std::nullopt,
            .geometry =
                CompressedHistoryState{
                    .heads = static_cast<std::uint32_t>(cfg->indexer_kv_heads),
                    .dimension =
                        static_cast<std::uint32_t>(cfg->indexer_head_dim),
                    .compress_ratio = static_cast<std::uint32_t>(
                        cfg->indexer_compress_ratio)},
            .alias_of_state = std::nullopt});
        if (cfg->indexer_compress_ratio > 1) {
          state.push_back(
              StateSpec{.id = next_state_id++,
                        .component = ComponentKind::kTextDecoder,
                        .layer = layer,
                        .role = StateRole::kIndexerTail,
                        .reset = StateResetPolicy::kZeroFill,
                        .reset_token_id = std::nullopt,
                        .geometry =
                            FixedTensorState{
                                .shape = {cfg->indexer_compress_ratio - 1,
                                          cfg->indexer_head_dim +
                                              2ULL * static_cast<std::uint64_t>(
                                                         cfg->rotary_dim)},
                                .preferred_encoding = std::nullopt},
                        .alias_of_state = std::nullopt});
        }
      }

      // MoE + gated shared expert.
      if (auto ok =
              bind(ComponentKind::kTextDecoder, TensorRole::kMoeRouterWeight,
                   layer, std::nullopt, lp + "mlp.gate.weight",
                   {cfg->num_experts, cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok =
              bind(ComponentKind::kTextDecoder,
                   TensorRole::kMoeExpertsGateUpProjection, layer, std::nullopt,
                   lp + "mlp.experts.gate_up_proj",
                   {cfg->num_experts, 2 * cfg->moe_intermediate, cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok =
              bind(ComponentKind::kTextDecoder,
                   TensorRole::kMoeExpertsDownProjection, layer, std::nullopt,
                   lp + "mlp.experts.down_proj",
                   {cfg->num_experts, cfg->hidden, cfg->moe_intermediate});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok =
              bind(ComponentKind::kTextDecoder,
                   TensorRole::kSharedExpertGateProjection, layer, std::nullopt,
                   lp + "mlp.shared_expert.gate_proj.weight",
                   {cfg->shared_intermediate, cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = bind(ComponentKind::kTextDecoder,
                         TensorRole::kSharedExpertUpProjection, layer,
                         std::nullopt, lp + "mlp.shared_expert.up_proj.weight",
                         {cfg->shared_intermediate, cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok =
              bind(ComponentKind::kTextDecoder,
                   TensorRole::kSharedExpertDownProjection, layer, std::nullopt,
                   lp + "mlp.shared_expert.down_proj.weight",
                   {cfg->hidden, cfg->shared_intermediate});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok =
              bind(ComponentKind::kTextDecoder,
                   TensorRole::kSharedExpertGateWeight, layer, std::nullopt,
                   lp + "mlp.shared_expert_gate.weight", {1, cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }

      // Per-layer n-gram embedding (PLE), when present on this layer.
      std::optional<NgramPleLayerSpec> ple_spec;
      if (cfg->ple_zero_indexed_layers.contains(layer)) {
        if (auto ok = bind(ComponentKind::kAuxiliaryEmbedding,
                           TensorRole::kPleKeyProjection, layer, std::nullopt,
                           lp + "ple.key_proj.weight",
                           {cfg->hc_hidden_size, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kAuxiliaryEmbedding,
                           TensorRole::kPleValueProjection, layer, std::nullopt,
                           lp + "ple.value_proj.weight",
                           {cfg->hidden, cfg->ple_embed_dim});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kAuxiliaryEmbedding,
                           TensorRole::kPleKeyNorm, layer, std::nullopt,
                           lp + "ple.norm_key.weight", {cfg->hc_hidden_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kAuxiliaryEmbedding,
                           TensorRole::kPleQueryNorm, layer, std::nullopt,
                           lp + "ple.norm_query.weight", {cfg->hc_hidden_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kAuxiliaryEmbedding,
                           TensorRole::kPleConvNorm, layer, std::nullopt,
                           lp + "ple.norm_conv.weight", {cfg->hc_hidden_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(ComponentKind::kAuxiliaryEmbedding,
                           TensorRole::kPleConvWeight, layer, std::nullopt,
                           lp + "ple.conv1d.weight",
                           {cfg->hc_hidden_size, 1, cfg->ple_conv_kernel_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(
                ComponentKind::kAuxiliaryEmbedding,
                TensorRole::kPleLayerMultipliers, layer, std::nullopt,
                lp + "ple.ple_embedding.layer_multipliers", {cfg->ngram_size});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(ComponentKind::kAuxiliaryEmbedding,
                     TensorRole::kPleNgramHeadOffsets, layer, std::nullopt,
                     lp + "ple.ple_embedding.ngram_heads_offsets",
                     {cfg->ngram_heads});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(ComponentKind::kAuxiliaryEmbedding,
                     TensorRole::kPleNgramHeadVocabSizes, layer, std::nullopt,
                     lp + "ple.ple_embedding.ngram_heads_vocab_sizes",
                     {cfg->ngram_heads});
            !ok) {
          return std::unexpected(ok.error());
        }
        for (std::uint64_t shard = 0; shard < cfg->split_ngram_parts; ++shard) {
          const std::string sname = lp +
                                    "ple.ple_embedding.ngram_embedding.shard_" +
                                    std::to_string(shard) + ".weight";
          const auto sidx = tensors->find(sname);
          if (!sidx) {
            return adaptation_error(artifact, ErrorCode::kInconsistent,
                                    "missing PLE shard tensor " + sname);
          }
          const auto actual = outermost_first(tensors->tensors[*sidx]);
          if (actual.size() != 2 || actual[0] == 0 ||
              actual[1] != cfg->ngram_head_dim) {
            return adaptation_error(artifact, ErrorCode::kInconsistent,
                                    "PLE shard tensor " + sname +
                                        " has invalid shape " +
                                        shape_text(actual));
          }
          const auto tid = static_cast<std::uint32_t>(*sidx);
          record_tensor(ComponentKind::kAuxiliaryEmbedding, tid);
          bindings.push_back(
              TensorBinding{.component = ComponentKind::kAuxiliaryEmbedding,
                            .role = TensorRole::kPleNgramEmbeddingShard,
                            .layer = layer,
                            .group = static_cast<std::uint32_t>(shard),
                            .tensor = tid,
                            .logical_shape = actual,
                            .view = std::nullopt,
                            .alias_of_binding = std::nullopt,
                            .auxiliaries = {}});
        }

        const std::uint32_t ple_eos = cfg->text_eos_token_id.value_or(0);
        ple_spec = NgramPleLayerSpec{
            .ngram_size = static_cast<std::uint32_t>(cfg->ngram_size),
            .heads_per_ngram = static_cast<std::uint32_t>(cfg->heads_per_ngram),
            .num_heads = static_cast<std::uint32_t>(cfg->ngram_heads),
            .head_dimension = static_cast<std::uint32_t>(cfg->ngram_head_dim),
            .embed_dimension = cfg->ple_embed_dim,
            .num_shards = static_cast<std::uint32_t>(cfg->split_ngram_parts),
            .conv_kernel_size =
                static_cast<std::uint32_t>(cfg->ple_conv_kernel_size),
            .conv_dilation = static_cast<std::uint32_t>(cfg->ngram_size),
            .reset_eos_token_id = ple_eos,
            .key_norm = grouped_hc_norm,
            .query_norm = grouped_hc_norm,
            .conv_norm = grouped_hc_norm};

        state.push_back(StateSpec{
            .id = next_state_id++,
            .component = ComponentKind::kAuxiliaryEmbedding,
            .layer = layer,
            .role = StateRole::kConvolutionHistory,
            .reset = StateResetPolicy::kZeroFill,
            .reset_token_id = std::nullopt,
            .geometry =
                FixedTensorState{.shape = {cfg->hc_hidden_size,
                                           (cfg->ple_conv_kernel_size - 1) *
                                               cfg->ngram_size},
                                 .preferred_encoding = std::nullopt},
            .alias_of_state = std::nullopt});
        state.push_back(StateSpec{
            .id = next_state_id++,
            .component = ComponentKind::kAuxiliaryEmbedding,
            .layer = layer,
            .role = StateRole::kNgramTokenHistory,
            .reset = StateResetPolicy::kEosTokenFill,
            .reset_token_id = ple_eos,
            .geometry = FixedTensorState{.shape = {cfg->ngram_size - 1},
                                         .preferred_encoding = Encoding::kI64},
            .alias_of_state = std::nullopt});
      }

      const MoeSpec moe_spec{
          .num_experts = static_cast<std::uint32_t>(cfg->num_experts),
          .active_experts = static_cast<std::uint32_t>(cfg->active_experts),
          .expert_intermediate_size = cfg->moe_intermediate,
          .activation = cfg->hidden_act,
          .expert_layout = ExpertLayout::kStacked3DFusedGateUp,
          .router = RouterSpec{.score_function = RouterScoreFunction::kSoftmax,
                               .normalize_top_k = cfg->norm_topk_prob,
                               .pre_scale_by_inv_sqrt_hidden = false,
                               .input_norm = std::nullopt,
                               .has_per_expert_scale = false},
          .routed_pre_norm = std::nullopt,
          .routed_post_norm = std::nullopt,
          .shared_branch = SharedExpertBranchSpec{
              .mlp = DenseMlpSpec{.intermediate_size = cfg->shared_intermediate,
                                  .activation = cfg->hidden_act,
                                  .gated = true},
              .topology = SharedBranchTopology::kGatedParallel,
              .gate_activation = ActivationKind::kSigmoid,
              .pre_norm = std::nullopt,
              .post_norm = std::nullopt}};

      layers.push_back(LayerSpec{.index = layer,
                                 .mixer = std::move(mixer_spec),
                                 .feed_forward = moe_spec,
                                 .residual = hc_spec,
                                 .auxiliary_embedding = ple_spec});
    }

    // Strictly classify every remaining tensor into known unselected
    // components; reject any unrecognized tensor.
    std::vector<std::uint32_t> visual_tensors;
    std::vector<std::uint32_t> mtp_tensors;
    for (std::size_t i = 0; i < tensors->tensors.size(); ++i) {
      if (used.contains(i)) {
        continue;
      }
      const std::string& name = tensors->tensors[i].name;
      if (cfg->conditional_generation &&
          components::is_known_qwen4_visual_tensor(name, cfg->vision_depth)) {
        visual_tensors.push_back(static_cast<std::uint32_t>(i));
      } else if (components::is_known_qwen4_mtp_tensor(name, cfg->mtp_layers)) {
        mtp_tensors.push_back(static_cast<std::uint32_t>(i));
      } else {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unrecognized tensor " + name + " for Qwen4");
      }
    }

    std::sort(text_tensors.begin(), text_tensors.end());
    std::sort(ple_tensors.begin(), ple_tensors.end());
    std::vector<ComponentInventory> components;
    components.push_back(ComponentInventory{
        .kind = ComponentKind::kTextDecoder,
        .selected = true,
        .name = "language_model",
        .tensor_indices = text_tensors,
        .file_indices = collect_tensor_files(*tensors, text_tensors)});
    if (!ple_tensors.empty()) {
      components.push_back(ComponentInventory{
          .kind = ComponentKind::kAuxiliaryEmbedding,
          .selected = true,
          .name = "ple_ngram",
          .tensor_indices = ple_tensors,
          .file_indices = collect_tensor_files(*tensors, ple_tensors)});
    }
    if (!visual_tensors.empty()) {
      components.push_back(ComponentInventory{
          .kind = ComponentKind::kVisionEncoder,
          .selected = false,
          .name = "visual",
          .tensor_indices = visual_tensors,
          .file_indices = collect_tensor_files(*tensors, visual_tensors)});
    }
    if (!mtp_tensors.empty()) {
      components.push_back(ComponentInventory{
          .kind = ComponentKind::kMultiTokenPrediction,
          .selected = false,
          .name = "mtp",
          .tensor_indices = mtp_tensors,
          .file_indices = collect_tensor_files(*tensors, mtp_tensors)});
    }

    auto gen_defaults = resolve_generation_defaults(artifact, m, provenance);
    if (!gen_defaults) {
      return std::unexpected(gen_defaults.error());
    }

    return ResolvedModel{
        .artifact = artifact,
        .selection = selection,
        .family = "qwen4_moe",
        .architecture = cfg->architecture,
        .hidden_size = cfg->hidden,
        .vocabulary_size = cfg->vocab_size,
        .max_context = cfg->max_context,
        .output = OutputHeadSpec{.embedding_scale = std::nullopt,
                                 .final_norm = std::nullopt,
                                 .final_hyper_connection_mixer = hc_spec,
                                 .tied_embedding = tied,
                                 .logit_softcapping = std::nullopt},
        .components = std::move(components),
        .config_provenance = std::move(provenance),
        .layers = std::move(layers),
        .bindings = std::move(bindings),
        .state = std::move(state),
        .tokenizer = std::move(*tokenizer),
        .generation_defaults = *gen_defaults};
  }
};

}  // namespace

std::shared_ptr<const ModelAdapter> make_qwen4_moe_adapter() {
  return std::make_shared<const Qwen4MoeAdapter>();
}

}  // namespace metallm::models
