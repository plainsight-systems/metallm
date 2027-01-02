// Gemma 4 adapter (Gemma4ForConditionalGeneration / Gemma4ForCausalLM).
//
// Sources for semantics, tensor names, defaults and state geometries:
//  - google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
//    (config.json, generation_config.json, tokenizer_config.json,
//     model.safetensors.index.json, safetensors headers).
//  - huggingface/transformers@74b176d73f676e79b6b80fd240b16543898e43af
//    (models/gemma4/configuration_gemma4.py,
//     models/gemma4/modeling_gemma4.py).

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

enum class Gemma4LayerKind : std::uint8_t {
  kSlidingAttention,
  kFullAttention,
};

struct Gemma4Config {
  std::string architecture;
  bool conditional_generation = true;
  std::uint64_t layers = 0;
  std::uint64_t hidden = 0;
  std::uint64_t vocab_size = 0;
  std::uint64_t max_context = 0;
  double norm_epsilon = 1e-6;
  ActivationKind hidden_act = ActivationKind::kGeluPytorchTanh;
  bool tie_word_embeddings = true;
  std::optional<double> final_logit_softcapping;

  // Attention geometry (distinct for sliding vs full attention).
  std::uint64_t query_heads = 0;
  std::uint64_t sliding_kv_heads = 0;
  std::uint64_t sliding_head_dim = 0;
  std::uint64_t sliding_window = 0;
  std::uint64_t global_kv_heads = 0;
  std::uint64_t global_head_dim = 0;
  bool attention_k_eq_v = false;  // Applies to full_attention layers only.

  // Per-layer-type RoPE specs.
  RopeSpec sliding_rope;
  RopeSpec full_rope;

  // Dense MLP / parallel MoE.
  std::uint64_t dense_intermediate = 0;
  bool enable_moe_block = false;
  std::uint64_t num_experts = 0;
  std::uint64_t active_experts = 0;
  std::uint64_t moe_intermediate = 0;

  // Optional component bounds for strict classification.
  std::optional<std::uint64_t> vision_layers;

  std::vector<Gemma4LayerKind> schedule;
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

struct Gemma4RopeQuery {
  std::string_view layer_type;
  std::uint64_t head_dim = 0;
  double default_theta = 10000.0;
  RopeSpec::ScalingKind default_scaling = RopeSpec::ScalingKind::kDefault;
};

Result<RopeSpec> parse_gemma4_rope(const ArtifactDescription& artifact,
                                   const AdapterMetadata& m, bool nested,
                                   const Gemma4RopeQuery& query,
                                   std::vector<ConfigProvenance>& provenance) {
  const std::string base =
      "rope_parameters." + std::string(query.layer_type) + ".";
  RopeSpec rope;
  if (const auto theta = AdapterMetadata::as_double(
          text_entry(m, nested, base + "rope_theta"))) {
    rope.theta = *theta;
  } else {
    rope.theta = query.default_theta;
    provenance.push_back(ConfigProvenance{
        .parameter = std::string(query.layer_type) + ".rope_theta",
        .origin = ConfigOrigin::kFamilyDefault,
        .source = "gemma4_default"});
  }
  if (const auto rtype = AdapterMetadata::as_string(
          text_entry(m, nested, base + "rope_type"))) {
    const auto parsed = parse_rope_scaling(*rtype);
    if (!parsed) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported Gemma 4 rope_type " + *rtype);
    }
    rope.scaling = *parsed;
  } else {
    rope.scaling = query.default_scaling;
    provenance.push_back(ConfigProvenance{
        .parameter = std::string(query.layer_type) + ".rope_type",
        .origin = ConfigOrigin::kFamilyDefault,
        .source = "gemma4_default"});
  }
  if (const auto prf = AdapterMetadata::as_double(
          text_entry(m, nested, base + "partial_rotary_factor"))) {
    rope.partial_rotary_factor = *prf;
  } else {
    rope.partial_rotary_factor = 1.0;
    provenance.push_back(ConfigProvenance{
        .parameter = std::string(query.layer_type) + ".partial_rotary_factor",
        .origin = ConfigOrigin::kFamilyDefault,
        .source = "gemma4_default"});
  }
  if (!(rope.theta > 0) || !std::isfinite(rope.theta) ||
      !(rope.partial_rotary_factor > 0.0 &&
        rope.partial_rotary_factor <= 1.0)) {
    return adaptation_error(artifact, ErrorCode::kInconsistent,
                            "invalid Gemma 4 rotary parameters for " +
                                std::string(query.layer_type));
  }
  const double raw_dim =
      static_cast<double>(query.head_dim) * rope.partial_rotary_factor;
  const auto dim = static_cast<std::uint64_t>(std::llround(raw_dim));
  if (std::abs(raw_dim - static_cast<double>(dim)) > 1e-6 || dim == 0 ||
      dim % 2 != 0 || dim > query.head_dim) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "rotary dimension must be a positive even integer <= head_dim");
  }
  rope.dimension = static_cast<std::uint32_t>(dim);
  return rope;
}

Result<Gemma4Config> parse_config(const ArtifactDescription& artifact,
                                  const AdapterMetadata& m,
                                  const std::string& arch,
                                  std::vector<ConfigProvenance>& provenance) {
  Gemma4Config c;
  c.architecture = arch;
  c.conditional_generation = (arch == "Gemma4ForConditionalGeneration");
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
  if (auto ok = req_uint("num_attention_heads", c.query_heads); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("num_key_value_heads", c.sliding_kv_heads); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("head_dim", c.sliding_head_dim); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = req_uint("intermediate_size", c.dense_intermediate); !ok) {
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
                         .source = "gemma4_default"});
  }

  if (const auto act_str = AdapterMetadata::as_string(
          text_entry(m, nested, "hidden_activation"))) {
    const auto act = parse_activation(*act_str);
    if (!act) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported Gemma 4 activation " + *act_str);
    }
    c.hidden_act = *act;
  } else {
    c.hidden_act = ActivationKind::kGeluPytorchTanh;
    provenance.push_back(
        ConfigProvenance{.parameter = "hidden_activation",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "gemma4_default"});
  }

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
    c.tie_word_embeddings = true;
    provenance.push_back(
        ConfigProvenance{.parameter = "tie_word_embeddings",
                         .origin = ConfigOrigin::kFamilyDefault,
                         .source = "gemma4_default"});
  }

  const MetadataEntry* softcap_entry =
      text_entry(m, nested, "final_logit_softcapping");
  if (softcap_entry != nullptr && !AdapterMetadata::is_null(softcap_entry)) {
    const auto sc = AdapterMetadata::as_double(softcap_entry);
    if (!sc || !(*sc > 0.0) || !std::isfinite(*sc)) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "invalid final_logit_softcapping");
    }
    c.final_logit_softcapping = sc;
    provenance.push_back(ConfigProvenance{
        .parameter = "final_logit_softcapping",
        .origin = ConfigOrigin::kExplicit,
        .source = text_source_label(nested, "final_logit_softcapping")});
  }

  if (AdapterMetadata::as_bool(text_entry(m, nested, "attention_bias"))
          .value_or(false)) {
    return adaptation_error(artifact, ErrorCode::kUnsupported,
                            "attention biases are not supported in Gemma 4");
  }
  if (AdapterMetadata::as_uint(text_entry(m, nested, "num_kv_shared_layers"))
          .value_or(0) != 0) {
    return adaptation_error(
        artifact, ErrorCode::kUnsupported,
        "Gemma 4 cross-layer KV sharing (num_kv_shared_layers > 0) is not "
        "supported yet");
  }
  if (AdapterMetadata::as_uint(
          text_entry(m, nested, "hidden_size_per_layer_input"))
          .value_or(0) != 0) {
    return adaptation_error(
        artifact, ErrorCode::kUnsupported,
        "Gemma 4 per-layer input embeddings are not supported yet");
  }
  if (AdapterMetadata::as_bool(text_entry(m, nested, "use_double_wide_mlp"))
          .value_or(false)) {
    return adaptation_error(artifact, ErrorCode::kUnsupported,
                            "Gemma 4 double-wide MLP is not supported yet");
  }

  // Layer schedule.
  const auto layer_types =
      AdapterMetadata::as_string_array(text_entry(m, nested, "layer_types"));
  if (!layer_types || layer_types->size() != c.layers) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "layer_types must be present and match num_hidden_layers");
  }
  bool has_sliding = false;
  bool has_full = false;
  c.schedule.reserve(c.layers);
  for (const std::string& kind : *layer_types) {
    if (kind == "sliding_attention") {
      c.schedule.push_back(Gemma4LayerKind::kSlidingAttention);
      has_sliding = true;
    } else if (kind == "full_attention") {
      c.schedule.push_back(Gemma4LayerKind::kFullAttention);
      has_full = true;
    } else {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported Gemma 4 layer type " + kind);
    }
  }
  if (c.schedule.empty() ||
      c.schedule.back() != Gemma4LayerKind::kFullAttention) {
    return adaptation_error(artifact, ErrorCode::kInconsistent,
                            "Gemma 4 final layer must be full_attention");
  }

  if (has_sliding) {
    if (auto ok = req_uint("sliding_window", c.sliding_window); !ok) {
      return std::unexpected(ok.error());
    }
  }

  c.global_kv_heads = AdapterMetadata::as_uint(
                          text_entry(m, nested, "num_global_key_value_heads"))
                          .value_or(c.sliding_kv_heads);
  c.global_head_dim =
      AdapterMetadata::as_uint(text_entry(m, nested, "global_head_dim"))
          .value_or(c.sliding_head_dim);
  c.attention_k_eq_v =
      AdapterMetadata::as_bool(text_entry(m, nested, "attention_k_eq_v"))
          .value_or(false);

  if (has_sliding) {
    auto r = parse_gemma4_rope(
        artifact, m, nested,
        Gemma4RopeQuery{.layer_type = "sliding_attention",
                        .head_dim = c.sliding_head_dim,
                        .default_theta = 10000.0,
                        .default_scaling = RopeSpec::ScalingKind::kDefault},
        provenance);
    if (!r) {
      return std::unexpected(r.error());
    }
    c.sliding_rope = std::move(*r);
  }
  if (has_full) {
    auto r = parse_gemma4_rope(
        artifact, m, nested,
        Gemma4RopeQuery{
            .layer_type = "full_attention",
            .head_dim = c.global_head_dim,
            .default_theta = 1000000.0,
            .default_scaling = RopeSpec::ScalingKind::kProportional},
        provenance);
    if (!r) {
      return std::unexpected(r.error());
    }
    c.full_rope = std::move(*r);
  }

  c.enable_moe_block =
      AdapterMetadata::as_bool(text_entry(m, nested, "enable_moe_block"))
          .value_or(false);
  if (c.enable_moe_block) {
    if (auto ok = req_uint("num_experts", c.num_experts); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("top_k_experts", c.active_experts); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = req_uint("moe_intermediate_size", c.moe_intermediate); !ok) {
      return std::unexpected(ok.error());
    }
  }

  c.vision_layers = AdapterMetadata::as_uint(
      m.json("config.json", "vision_config.num_hidden_layers"));

  return c;
}

Result<void> validate_config(const ArtifactDescription& artifact,
                             const Gemma4Config& c) {
  const auto bad = [&](std::string detail) {
    return adaptation_error(artifact, ErrorCode::kInconsistent,
                            std::move(detail));
  };
  if (c.layers == 0 || c.layers > 4096) {
    return bad("layer count out of range");
  }
  if (c.hidden == 0 || c.vocab_size == 0 || c.max_context == 0 ||
      c.dense_intermediate == 0) {
    return bad("model core dimension is zero");
  }
  if (!(c.norm_epsilon > 0) || !std::isfinite(c.norm_epsilon)) {
    return bad("norm epsilon must be positive and finite");
  }
  if (c.query_heads == 0 || c.sliding_kv_heads == 0 ||
      c.sliding_head_dim == 0 || c.global_kv_heads == 0 ||
      c.global_head_dim == 0 || c.query_heads % c.sliding_kv_heads != 0 ||
      c.query_heads % c.global_kv_heads != 0) {
    return bad("invalid Gemma 4 attention head configuration");
  }
  for (const std::uint64_t v :
       {c.query_heads, c.sliding_kv_heads, c.sliding_head_dim,
        c.global_kv_heads, c.global_head_dim}) {
    if (v > UINT32_MAX) {
      return bad("attention dimension exceeds 32 bits");
    }
  }
  for (const Gemma4LayerKind kind : c.schedule) {
    if (kind == Gemma4LayerKind::kSlidingAttention && c.sliding_window == 0) {
      return bad("sliding_window must be positive for sliding_attention");
    }
  }
  if (c.enable_moe_block) {
    if (c.num_experts == 0 || c.active_experts == 0 ||
        c.active_experts > c.num_experts || c.moe_intermediate == 0 ||
        c.num_experts > UINT32_MAX || c.active_experts > UINT32_MAX) {
      return bad("invalid Gemma 4 MoE expert configuration");
    }
  }
  return {};
}

Result<TokenizerSpec> build_tokenizer(
    const ArtifactDescription& artifact, const AdapterMetadata& m,
    const Gemma4Config& c, std::vector<ConfigProvenance>& provenance) {
  TokenizerSpec spec{
      .source = TokenizerSpec::Source::kTokenizerJson,
      .model = AdapterMetadata::as_string(
                   m.json("tokenizer_config.json", "tokenizer_class"))
                   .value_or("GemmaTokenizer"),
      .vocabulary_size = c.vocab_size,
      .file_indices = {},
      .compat_file_indices = {},
      .bos_token = std::nullopt,
      .pad_token = std::nullopt,
      .eos_tokens = {},
      .chat_template_file = std::nullopt,
      .chat_template_key = std::nullopt};

  bool has_tokenizer_json = false;
  bool has_tokenizer_model = false;
  const auto& files = artifact.manifest.files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string& path = files[i].path;
    const std::size_t slash = path.rfind('/');
    const std::string_view base =
        slash == std::string_view::npos
            ? std::string_view(path)
            : std::string_view(path).substr(slash + 1);
    if (base == "tokenizer.json") {
      has_tokenizer_json = true;
    } else if (base == "tokenizer.model") {
      has_tokenizer_model = true;
    }
    if (files[i].role == FileRole::kTokenizer) {
      spec.file_indices.push_back(static_cast<std::uint32_t>(i));
    }
    if (base == "chat_template.jinja") {
      spec.chat_template_file = static_cast<std::uint32_t>(i);
    }
  }
  if (!has_tokenizer_json && !has_tokenizer_model) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "missing required tokenizer payload for Gemma 4 text generation "
        "(expected tokenizer.json or tokenizer.model)");
  }
  spec.source = has_tokenizer_json ? TokenizerSpec::Source::kTokenizerJson
                                   : TokenizerSpec::Source::kSentencePiece;
  if (!spec.chat_template_file) {
    if (const MetadataEntry* t =
            m.json("tokenizer_config.json", "chat_template")) {
      spec.chat_template_file = t->file_index;
      spec.chat_template_key = t->key;
    }
  }

  // BOS: generation_config.json > root config.json > text_config.
  for (const MetadataEntry* bos_entry :
       {m.json("generation_config.json", "bos_token_id"),
        m.json("config.json", "bos_token_id"),
        text_entry(m, c.conditional_generation, "bos_token_id")}) {
    if (const auto bos = AdapterMetadata::as_uint(bos_entry);
        bos && *bos <= UINT32_MAX) {
      spec.bos_token = static_cast<std::uint32_t>(*bos);
      break;
    }
  }
  for (const MetadataEntry* pad_entry :
       {m.json("generation_config.json", "pad_token_id"),
        m.json("config.json", "pad_token_id"),
        text_entry(m, c.conditional_generation, "pad_token_id")}) {
    if (const auto pad = AdapterMetadata::as_uint(pad_entry);
        pad && *pad <= UINT32_MAX) {
      spec.pad_token = static_cast<std::uint32_t>(*pad);
      break;
    }
  }

  // EOS precedence: generation_config.json > root config.json > text_config >
  // tokenizer_config.json.
  const std::array<std::pair<const MetadataEntry*, std::string_view>, 4>
      eos_sources{
          {{m.json("generation_config.json", "eos_token_id"),
            "generation_config.json:eos_token_id"},
           {m.json("config.json", "eos_token_id"), "config.json:eos_token_id"},
           {text_entry(m, c.conditional_generation, "eos_token_id"),
            c.conditional_generation ? "config.json:text_config.eos_token_id"
                                     : "config.json:eos_token_id"},
           {m.json("tokenizer_config.json", "eos_token_id"),
            "tokenizer_config.json:eos_token_id"}}};
  spec.eos_tokens = resolve_eos_tokens(eos_sources, provenance);
  return spec;
}

class Gemma4Adapter final : public ModelAdapter {
 public:
  std::string_view family() const override { return "gemma4"; }

  bool claims(const ArtifactDescription& artifact) const override {
    const AdapterMetadata m(artifact);
    static constexpr std::array<std::string_view, 2> kArchs{
        "Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"};
    return match_hf_architecture(m, kArchs).has_value();
  }

  Result<ResolvedModel> resolve(
      const ArtifactDescription& artifact,
      const ModelSelection& selection) const override {
    if (selection.entry_point != EntryPoint::kTextGeneration) {
      return adaptation_error(
          artifact, ErrorCode::kUnsupported,
          "Gemma 4 supports text generation selection only");
    }
    for (const ComponentKind extra : selection.extra_components) {
      if (extra != ComponentKind::kTextDecoder) {
        return adaptation_error(
            artifact, ErrorCode::kUnsupported,
            "selecting vision or projector components is not supported yet");
      }
    }
    if (artifact.format != ContainerFormat::kSafetensors) {
      return adaptation_error(
          artifact, ErrorCode::kUnsupported,
          "Gemma 4 is resolved from Safetensors packages only");
    }
    const TensorSet* tensors = artifact.tensors ? &*artifact.tensors : nullptr;
    if (tensors == nullptr) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "artifact exposes no tensors");
    }

    const AdapterMetadata m(artifact);
    static constexpr std::array<std::string_view, 2> kArchs{
        "Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"};
    const auto arch = match_hf_architecture(m, kArchs);
    if (!arch) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "missing Gemma 4 architecture declaration");
    }

    std::vector<ConfigProvenance> provenance;
    auto cfg = parse_config(artifact, m, *arch, provenance);
    if (!cfg) {
      return std::unexpected(cfg.error());
    }
    if (auto ok = validate_config(artifact, *cfg); !ok) {
      return std::unexpected(ok.error());
    }

    const std::string lm_prefix =
        cfg->conditional_generation ? "model.language_model." : "model.";

    std::vector<TensorBinding> bindings;
    std::set<std::size_t> used;
    std::vector<std::uint32_t> text_tensors;

    const auto bind =
        [&](TensorRole role, std::optional<std::uint32_t> layer,
            const std::string& name,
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
      used.insert(idx);
      text_tensors.push_back(idx);
      const auto binding_idx = static_cast<std::uint32_t>(bindings.size());
      bindings.push_back(TensorBinding{.component = ComponentKind::kTextDecoder,
                                       .role = role,
                                       .layer = layer,
                                       .group = std::nullopt,
                                       .tensor = idx,
                                       .logical_shape = shape,
                                       .view = std::nullopt,
                                       .alias_of_binding = std::nullopt,
                                       .auxiliaries = {}});
      return binding_idx;
    };

    const std::vector<std::uint64_t> vocab_shape = {cfg->vocab_size,
                                                    cfg->hidden};
    auto embed_binding = bind(TensorRole::kTokenEmbedding, std::nullopt,
                              lm_prefix + "embed_tokens.weight", vocab_shape);
    if (!embed_binding) {
      return std::unexpected(embed_binding.error());
    }
    if (auto ok = bind(TensorRole::kOutputNorm, std::nullopt,
                       lm_prefix + "norm.weight", {cfg->hidden});
        !ok) {
      return std::unexpected(ok.error());
    }
    const bool has_head = tensors->find("lm_head.weight").has_value();
    if (!cfg->tie_word_embeddings && !has_head) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "untied Gemma 4 model is missing lm_head.weight");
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
    } else if (auto ok = bind(TensorRole::kOutputHead, std::nullopt,
                              "lm_head.weight", vocab_shape);
               !ok) {
      return std::unexpected(ok.error());
    }

    // Gemma4RMSNorm uses direct w * rms_norm(x) (NOT 1+w); v_norm and
    // router.norm are unscaled (no weight tensor).
    const NormSpec rms_norm{.kind = NormSpec::Kind::kRmsNorm,
                            .epsilon = cfg->norm_epsilon,
                            .group_size = std::nullopt,
                            .gate_activation = std::nullopt};
    const NormSpec unscaled_norm{.kind = NormSpec::Kind::kRmsNormUnscaled,
                                 .epsilon = cfg->norm_epsilon,
                                 .group_size = std::nullopt,
                                 .gate_activation = std::nullopt};

    std::vector<LayerSpec> layers;
    std::vector<StateSpec> state;
    layers.reserve(cfg->layers);
    state.reserve(cfg->layers);

    for (std::uint32_t layer = 0; layer < cfg->layers; ++layer) {
      const bool is_full =
          cfg->schedule[layer] == Gemma4LayerKind::kFullAttention;
      const std::uint64_t kv_heads =
          is_full ? cfg->global_kv_heads : cfg->sliding_kv_heads;
      const std::uint64_t hd =
          is_full ? cfg->global_head_dim : cfg->sliding_head_dim;
      const std::uint64_t q_dim = cfg->query_heads * hd;
      const std::uint64_t kv_dim = kv_heads * hd;
      const bool k_eq_v = is_full && cfg->attention_k_eq_v;

      std::string lp = lm_prefix + "layers." + std::to_string(layer) + ".";

      if (auto ok = bind(TensorRole::kAttentionNorm, layer,
                         lp + "input_layernorm.weight", {cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = bind(TensorRole::kPostAttentionNorm, layer,
                         lp + "post_attention_layernorm.weight", {cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = bind(TensorRole::kQueryProjection, layer,
                         lp + "self_attn.q_proj.weight", {q_dim, cfg->hidden});
          !ok) {
        return std::unexpected(ok.error());
      }
      auto k_binding =
          bind(TensorRole::kKeyProjection, layer,
               lp + "self_attn.k_proj.weight", {kv_dim, cfg->hidden});
      if (!k_binding) {
        return std::unexpected(k_binding.error());
      }
      const std::string v_name = lp + "self_attn.v_proj.weight";
      if (k_eq_v) {
        if (tensors->find(v_name).has_value()) {
          return adaptation_error(
              artifact, ErrorCode::kInconsistent,
              "full_attention layer with attention_k_eq_v must not carry " +
                  v_name);
        }
        bindings.push_back(
            TensorBinding{.component = ComponentKind::kTextDecoder,
                          .role = TensorRole::kValueProjection,
                          .layer = layer,
                          .group = std::nullopt,
                          .tensor = bindings[*k_binding].tensor,
                          .logical_shape = {kv_dim, cfg->hidden},
                          .view = std::nullopt,
                          .alias_of_binding = *k_binding,
                          .auxiliaries = {}});
      } else {
        if (auto ok = bind(TensorRole::kValueProjection, layer, v_name,
                           {kv_dim, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      if (auto ok = bind(TensorRole::kOutputProjection, layer,
                         lp + "self_attn.o_proj.weight", {cfg->hidden, q_dim});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = bind(TensorRole::kQueryNorm, layer,
                         lp + "self_attn.q_norm.weight", {hd});
          !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = bind(TensorRole::kKeyNorm, layer,
                         lp + "self_attn.k_norm.weight", {hd});
          !ok) {
        return std::unexpected(ok.error());
      }

      // Feed-forward: parallel dense + routed MoE or pure dense.
      FeedForwardSpec ffn_spec;
      if (cfg->enable_moe_block) {
        if (auto ok =
                bind(TensorRole::kFeedForwardNorm, layer,
                     lp + "pre_feedforward_layernorm.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kSharedExpertGateProjection, layer,
                           lp + "mlp.gate_proj.weight",
                           {cfg->dense_intermediate, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kSharedExpertUpProjection, layer,
                           lp + "mlp.up_proj.weight",
                           {cfg->dense_intermediate, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kSharedExpertDownProjection, layer,
                           lp + "mlp.down_proj.weight",
                           {cfg->hidden, cfg->dense_intermediate});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(TensorRole::kSharedFeedForwardPostNorm, layer,
                     lp + "post_feedforward_layernorm_1.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(TensorRole::kRoutedFeedForwardPreNorm, layer,
                     lp + "pre_feedforward_layernorm_2.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kMoeRouterWeight, layer,
                           lp + "router.proj.weight",
                           {cfg->num_experts, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kMoeRouterScale, layer,
                           lp + "router.scale", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kMoeRouterPerExpertScale, layer,
                           lp + "router.per_expert_scale", {cfg->num_experts});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(
                TensorRole::kMoeExpertsGateUpProjection, layer,
                lp + "experts.gate_up_proj",
                {cfg->num_experts, 2 * cfg->moe_intermediate, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(TensorRole::kMoeExpertsDownProjection, layer,
                     lp + "experts.down_proj",
                     {cfg->num_experts, cfg->hidden, cfg->moe_intermediate});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(TensorRole::kRoutedFeedForwardPostNorm, layer,
                     lp + "post_feedforward_layernorm_2.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(TensorRole::kPostFeedForwardNorm, layer,
                     lp + "post_feedforward_layernorm.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }

        ffn_spec = MoeSpec{
            .num_experts = static_cast<std::uint32_t>(cfg->num_experts),
            .active_experts = static_cast<std::uint32_t>(cfg->active_experts),
            .expert_intermediate_size = cfg->moe_intermediate,
            .activation = cfg->hidden_act,
            .expert_layout = ExpertLayout::kStacked3DFusedGateUp,
            .router =
                RouterSpec{.score_function = RouterScoreFunction::kSoftmax,
                           .normalize_top_k = true,
                           .pre_scale_by_inv_sqrt_hidden = true,
                           .input_norm = unscaled_norm,
                           .has_per_expert_scale = true},
            .routed_pre_norm = rms_norm,
            .routed_post_norm = rms_norm,
            .shared_branch = SharedExpertBranchSpec{
                .mlp =
                    DenseMlpSpec{.intermediate_size = cfg->dense_intermediate,
                                 .activation = cfg->hidden_act,
                                 .gated = true},
                .topology = SharedBranchTopology::kAdditiveParallel,
                .gate_activation = std::nullopt,
                .pre_norm = rms_norm,
                .post_norm = rms_norm}};
      } else {
        if (auto ok =
                bind(TensorRole::kFeedForwardNorm, layer,
                     lp + "pre_feedforward_layernorm.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kGateProjection, layer,
                           lp + "mlp.gate_proj.weight",
                           {cfg->dense_intermediate, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kUpProjection, layer,
                           lp + "mlp.up_proj.weight",
                           {cfg->dense_intermediate, cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok = bind(TensorRole::kDownProjection, layer,
                           lp + "mlp.down_proj.weight",
                           {cfg->hidden, cfg->dense_intermediate});
            !ok) {
          return std::unexpected(ok.error());
        }
        if (auto ok =
                bind(TensorRole::kPostFeedForwardNorm, layer,
                     lp + "post_feedforward_layernorm.weight", {cfg->hidden});
            !ok) {
          return std::unexpected(ok.error());
        }
        ffn_spec = DenseMlpSpec{.intermediate_size = cfg->dense_intermediate,
                                .activation = cfg->hidden_act,
                                .gated = true};
      }

      if (auto ok =
              bind(TensorRole::kLayerScalar, layer, lp + "layer_scalar", {1});
          !ok) {
        return std::unexpected(ok.error());
      }

      const AttentionMaskSpec mask =
          is_full ? AttentionMaskSpec{.kind = AttentionMaskSpec::Kind::kCausal,
                                      .sliding_window = std::nullopt}
                  : AttentionMaskSpec{
                        .kind = AttentionMaskSpec::Kind::kSlidingWindowCausal,
                        .sliding_window = cfg->sliding_window};

      layers.push_back(LayerSpec{
          .index = layer,
          .mixer =
              AttentionMixerSpec{
                  .query_heads = static_cast<std::uint32_t>(cfg->query_heads),
                  .key_value_heads = static_cast<std::uint32_t>(kv_heads),
                  .head_dimension = static_cast<std::uint32_t>(hd),
                  .attention_scale = 1.0,  // Gemma 4 uses scaling = 1.0.
                  .mask = mask,
                  .rope = is_full ? cfg->full_rope : cfg->sliding_rope,
                  .query_norm = rms_norm,
                  .key_norm = rms_norm,
                  .value_norm = unscaled_norm,
                  .output_gate = std::nullopt,
                  .value_reuses_key_projection = k_eq_v,
                  .sparse_indexer = std::nullopt,
                  .kv_source_layer = std::nullopt},
          .feed_forward = ffn_spec,
          .residual = StandardResidualSpec{.pre_mixer_norm = rms_norm,
                                           .post_mixer_norm = rms_norm,
                                           .pre_feed_forward_norm = rms_norm,
                                           .post_feed_forward_norm = rms_norm,
                                           .has_layer_scalar = true},
          .auxiliary_embedding = std::nullopt});

      // Runtime KV state keeps distinct K and V even when attention_k_eq_v is
      // true on full_attention layers (K gets k_norm + RoPE, V gets unscaled
      // v_norm without RoPE).
      StateGeometrySpec geom;
      if (is_full) {
        geom = FullHistoryKvState{
            .key_value_heads = static_cast<std::uint32_t>(kv_heads),
            .key_dimension = static_cast<std::uint32_t>(hd),
            .value_dimension = static_cast<std::uint32_t>(hd),
            .distinct_k_and_v = true};
      } else {
        geom = SlidingWindowKvState{
            .key_value_heads = static_cast<std::uint32_t>(kv_heads),
            .key_dimension = static_cast<std::uint32_t>(hd),
            .value_dimension = static_cast<std::uint32_t>(hd),
            .window_tokens = cfg->sliding_window,
            .distinct_k_and_v = true};
      }
      state.push_back(StateSpec{.id = layer,
                                .component = ComponentKind::kTextDecoder,
                                .layer = layer,
                                .role = StateRole::kKeyValueCache,
                                .reset = StateResetPolicy::kZeroFill,
                                .reset_token_id = std::nullopt,
                                .geometry = std::move(geom),
                                .alias_of_state = std::nullopt});
    }

    // Strict unselected component classification.
    std::vector<std::uint32_t> vision_tensors;
    std::vector<std::uint32_t> projector_tensors;
    for (std::size_t i = 0; i < tensors->tensors.size(); ++i) {
      if (used.contains(i)) {
        continue;
      }
      const std::string& name = tensors->tensors[i].name;
      if (cfg->conditional_generation &&
          components::is_known_gemma4_vision_tower_tensor(name,
                                                          cfg->vision_layers)) {
        vision_tensors.push_back(static_cast<std::uint32_t>(i));
      } else if (cfg->conditional_generation &&
                 components::is_known_gemma4_embed_vision_tensor(
                     name, cfg->vision_layers)) {
        projector_tensors.push_back(static_cast<std::uint32_t>(i));
      } else {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unrecognized tensor " + name + " for Gemma 4");
      }
    }

    std::sort(text_tensors.begin(), text_tensors.end());
    std::vector<ComponentInventory> components;
    components.push_back(ComponentInventory{
        .kind = ComponentKind::kTextDecoder,
        .selected = true,
        .name = "language_model",
        .tensor_indices = text_tensors,
        .file_indices = collect_tensor_files(*tensors, text_tensors)});
    if (!vision_tensors.empty()) {
      components.push_back(ComponentInventory{
          .kind = ComponentKind::kVisionEncoder,
          .selected = false,
          .name = "vision_tower",
          .tensor_indices = vision_tensors,
          .file_indices = collect_tensor_files(*tensors, vision_tensors)});
    }
    if (!projector_tensors.empty()) {
      components.push_back(ComponentInventory{
          .kind = ComponentKind::kMultimodalProjector,
          .selected = false,
          .name = "embed_vision",
          .tensor_indices = projector_tensors,
          .file_indices = collect_tensor_files(*tensors, projector_tensors)});
    }

    auto tokenizer = build_tokenizer(artifact, m, *cfg, provenance);
    if (!tokenizer) {
      return std::unexpected(tokenizer.error());
    }
    auto gen_defaults = resolve_generation_defaults(artifact, m, provenance);
    if (!gen_defaults) {
      return std::unexpected(gen_defaults.error());
    }

    return ResolvedModel{
        .artifact = artifact,
        .selection = selection,
        .family = "gemma4",
        .architecture = cfg->architecture,
        .hidden_size = cfg->hidden,
        .vocabulary_size = cfg->vocab_size,
        .max_context = cfg->max_context,
        .output =
            OutputHeadSpec{
                .embedding_scale = std::sqrt(static_cast<double>(cfg->hidden)),
                .final_norm = rms_norm,
                .final_hyper_connection_mixer = std::nullopt,
                .tied_embedding = tied,
                .logit_softcapping = cfg->final_logit_softcapping},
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

std::shared_ptr<const ModelAdapter> make_gemma4_adapter() {
  return std::make_shared<const Gemma4Adapter>();
}

}  // namespace metallm::models
