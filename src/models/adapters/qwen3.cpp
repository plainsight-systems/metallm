// Dense Qwen3 adapter. Interprets GGUF artifacts (architecture "qwen3") and
// Hugging Face repository artifacts (Qwen3ForCausalLM) as grouped-query
// attention layers with Q/K RMS norms and gated-SiLU feed-forward blocks.
//
// Sources for names and configuration keys:
//  - transformers models/qwen3/modeling_qwen3.py and configuration_qwen3.py
//    (pinned at
//    huggingface/transformers@74b176d73f676e79b6b80fd240b16543898e43af).
//  - Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca.
//  - llama.cpp gguf-py constants.py, MODEL_ARCH.QWEN3 tensor list, and
//    src/llama-model.cpp LLM_ARCH_QWEN3 hyperparameter loading.

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <variant>

#include "models/adapters/adapters_internal.hpp"

namespace metallm::models {

namespace {

// Hyperparameters common to both source spellings.
struct Hyperparameters {
  std::string architecture;
  std::uint64_t layers = 0;
  std::uint64_t hidden = 0;
  std::uint64_t query_heads = 0;
  std::uint64_t key_value_heads = 0;
  std::uint64_t head_dimension = 0;
  std::uint64_t feed_forward = 0;
  std::uint64_t vocabulary = 0;
  std::uint64_t max_context = 0;
  double norm_epsilon = 0;
  double rope_theta = 0;
  RopeSpec::ScalingKind rope_scaling = RopeSpec::ScalingKind::kDefault;
  std::optional<bool> tied;  // Declared by the source, when it says.
  std::optional<std::uint64_t> quant_bits;
  std::optional<std::uint64_t> quant_group_size;
};

struct Naming {
  std::string embedding;
  std::string output_norm;
  std::string output_head;
  std::string (*layer)(std::uint32_t, TensorRole);
};

std::string gguf_layer(std::uint32_t layer, TensorRole role) {
  std::string name = "blk.";
  name.append(std::to_string(layer));
  name.push_back('.');
  switch (role) {
    case TensorRole::kAttentionNorm:
      name.append("attn_norm.weight");
      return name;
    case TensorRole::kQueryProjection:
      name.append("attn_q.weight");
      return name;
    case TensorRole::kKeyProjection:
      name.append("attn_k.weight");
      return name;
    case TensorRole::kValueProjection:
      name.append("attn_v.weight");
      return name;
    case TensorRole::kOutputProjection:
      name.append("attn_output.weight");
      return name;
    case TensorRole::kQueryNorm:
      name.append("attn_q_norm.weight");
      return name;
    case TensorRole::kKeyNorm:
      name.append("attn_k_norm.weight");
      return name;
    case TensorRole::kFeedForwardNorm:
      name.append("ffn_norm.weight");
      return name;
    case TensorRole::kGateProjection:
      name.append("ffn_gate.weight");
      return name;
    case TensorRole::kUpProjection:
      name.append("ffn_up.weight");
      return name;
    case TensorRole::kDownProjection:
      name.append("ffn_down.weight");
      return name;
    default:
      return {};
  }
}

std::string hf_layer(std::uint32_t layer, TensorRole role) {
  std::string name = "model.layers.";
  name.append(std::to_string(layer));
  name.push_back('.');
  switch (role) {
    case TensorRole::kAttentionNorm:
      name.append("input_layernorm.weight");
      return name;
    case TensorRole::kQueryProjection:
      name.append("self_attn.q_proj.weight");
      return name;
    case TensorRole::kKeyProjection:
      name.append("self_attn.k_proj.weight");
      return name;
    case TensorRole::kValueProjection:
      name.append("self_attn.v_proj.weight");
      return name;
    case TensorRole::kOutputProjection:
      name.append("self_attn.o_proj.weight");
      return name;
    case TensorRole::kQueryNorm:
      name.append("self_attn.q_norm.weight");
      return name;
    case TensorRole::kKeyNorm:
      name.append("self_attn.k_norm.weight");
      return name;
    case TensorRole::kFeedForwardNorm:
      name.append("post_attention_layernorm.weight");
      return name;
    case TensorRole::kGateProjection:
      name.append("mlp.gate_proj.weight");
      return name;
    case TensorRole::kUpProjection:
      name.append("mlp.up_proj.weight");
      return name;
    case TensorRole::kDownProjection:
      name.append("mlp.down_proj.weight");
      return name;
    default:
      return {};
  }
}

constexpr TensorRole kLayerRoles[] = {
    TensorRole::kAttentionNorm,    TensorRole::kQueryProjection,
    TensorRole::kKeyProjection,    TensorRole::kValueProjection,
    TensorRole::kOutputProjection, TensorRole::kQueryNorm,
    TensorRole::kKeyNorm,          TensorRole::kFeedForwardNorm,
    TensorRole::kGateProjection,   TensorRole::kUpProjection,
    TensorRole::kDownProjection,
};

Result<Hyperparameters> gguf_hyperparameters(
    const ArtifactDescription& artifact, const AdapterMetadata& m,
    std::vector<ConfigProvenance>& provenance) {
  Hyperparameters h;
  h.architecture = "qwen3";
  const auto u = [&](std::string_view key) {
    std::string full = "qwen3.";
    full.append(key);
    return AdapterMetadata::as_uint(m.entry(full));
  };
  const auto missing = [&](std::string_view key) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "missing or invalid GGUF key qwen3." + std::string(key));
  };
  const std::pair<std::string_view, std::uint64_t*> required[] = {
      {"block_count", &h.layers},
      {"embedding_length", &h.hidden},
      {"attention.head_count", &h.query_heads},
      {"feed_forward_length", &h.feed_forward},
      {"context_length", &h.max_context},
  };
  for (const auto& [key, out] : required) {
    const auto value = u(key);
    if (!value) {
      return missing(key);
    }
    *out = *value;
  }
  if (const auto kv = u("attention.head_count_kv")) {
    h.key_value_heads = *kv;
  } else {
    h.key_value_heads = h.query_heads;
    provenance.push_back(
        ConfigProvenance{.parameter = "key_value_heads",
                         .origin = ConfigOrigin::kDerived,
                         .source = "qwen3.attention.head_count"});
  }
  if (const auto key_length = u("attention.key_length")) {
    h.head_dimension = *key_length;
    if (u("attention.value_length").value_or(*key_length) != *key_length) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "key and value head dimensions differ");
    }
  } else if (h.query_heads > 0) {
    h.head_dimension = h.hidden / h.query_heads;
    provenance.push_back(ConfigProvenance{.parameter = "head_dimension",
                                          .origin = ConfigOrigin::kDerived,
                                          .source = "hidden_size/query_heads"});
  }
  const auto eps = AdapterMetadata::as_double(
      m.entry("qwen3.attention.layer_norm_rms_epsilon"));
  const auto theta =
      AdapterMetadata::as_double(m.entry("qwen3.rope.freq_base"));
  if (!eps) {
    return missing("attention.layer_norm_rms_epsilon");
  }
  if (!theta) {
    return missing("rope.freq_base");
  }
  h.norm_epsilon = *eps;
  h.rope_theta = *theta;
  provenance.push_back(
      ConfigProvenance{.parameter = "norm_epsilon",
                       .origin = ConfigOrigin::kExplicit,
                       .source = "qwen3.attention.layer_norm_rms_epsilon"});
  provenance.push_back(ConfigProvenance{.parameter = "rope_theta",
                                        .origin = ConfigOrigin::kExplicit,
                                        .source = "qwen3.rope.freq_base"});
  if (const auto scaling =
          AdapterMetadata::as_string(m.entry("qwen3.rope.scaling.type"))) {
    const auto parsed = parse_rope_scaling(*scaling);
    if (!parsed) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported rope scaling type " + *scaling);
    }
    h.rope_scaling = *parsed;
  }
  if (const MetadataEntry* tokens = m.entry("tokenizer.ggml.tokens")) {
    if (const auto* array =
            std::get_if<MetadataValue::Array>(&tokens->value.value)) {
      h.vocabulary = array->size();
    }
  }
  if (h.vocabulary == 0) {
    return missing("tokenizer.ggml.tokens");
  }
  return h;
}

Result<Hyperparameters> hf_hyperparameters(
    const ArtifactDescription& artifact, const AdapterMetadata& m,
    std::vector<ConfigProvenance>& provenance) {
  Hyperparameters h;
  h.architecture = "Qwen3ForCausalLM";
  const auto missing = [&](std::string_view key) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "missing or invalid config.json key " + std::string(key));
  };
  const std::pair<std::string_view, std::uint64_t*> required[] = {
      {"num_hidden_layers", &h.layers},
      {"hidden_size", &h.hidden},
      {"num_attention_heads", &h.query_heads},
      {"intermediate_size", &h.feed_forward},
      {"vocab_size", &h.vocabulary},
      {"max_position_embeddings", &h.max_context},
  };
  for (const auto& [key, out] : required) {
    const auto value = AdapterMetadata::as_uint(m.json("config.json", key));
    if (!value) {
      return missing(key);
    }
    *out = *value;
  }
  if (const auto kv = AdapterMetadata::as_uint(
          m.json("config.json", "num_key_value_heads"))) {
    h.key_value_heads = *kv;
  } else {
    h.key_value_heads = h.query_heads;
    provenance.push_back(
        ConfigProvenance{.parameter = "key_value_heads",
                         .origin = ConfigOrigin::kDerived,
                         .source = "config.json:num_attention_heads"});
  }
  if (const auto hd =
          AdapterMetadata::as_uint(m.json("config.json", "head_dim"))) {
    h.head_dimension = *hd;
  } else if (h.query_heads > 0) {
    h.head_dimension = h.hidden / h.query_heads;
    provenance.push_back(ConfigProvenance{.parameter = "head_dimension",
                                          .origin = ConfigOrigin::kDerived,
                                          .source = "hidden_size/query_heads"});
  }
  const auto eps =
      AdapterMetadata::as_double(m.json("config.json", "rms_norm_eps"));
  const auto theta =
      AdapterMetadata::as_double(m.json("config.json", "rope_theta"));
  if (!eps) {
    return missing("rms_norm_eps");
  }
  if (!theta) {
    return missing("rope_theta");
  }
  h.norm_epsilon = *eps;
  h.rope_theta = *theta;
  provenance.push_back(ConfigProvenance{.parameter = "norm_epsilon",
                                        .origin = ConfigOrigin::kExplicit,
                                        .source = "config.json:rms_norm_eps"});
  provenance.push_back(ConfigProvenance{.parameter = "rope_theta",
                                        .origin = ConfigOrigin::kExplicit,
                                        .source = "config.json:rope_theta"});
  for (const char* key : {"rope_scaling.rope_type", "rope_scaling.type"}) {
    if (const auto scaling =
            AdapterMetadata::as_string(m.json("config.json", key))) {
      const auto parsed = parse_rope_scaling(*scaling);
      if (!parsed) {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unsupported rope scaling type " + *scaling);
      }
      h.rope_scaling = *parsed;
      break;
    }
  }
  if (const auto act =
          AdapterMetadata::as_string(m.json("config.json", "hidden_act"))) {
    if (*act != "silu") {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "unsupported Qwen3 activation " + *act);
    }
  }
  if (AdapterMetadata::as_bool(m.json("config.json", "attention_bias"))
          .value_or(false)) {
    return adaptation_error(artifact, ErrorCode::kUnsupported,
                            "attention biases are not part of dense Qwen3");
  }
  if (AdapterMetadata::as_bool(m.json("config.json", "use_sliding_window"))
          .value_or(false)) {
    return adaptation_error(
        artifact, ErrorCode::kUnsupported,
        "sliding window attention is not supported in Qwen3");
  }
  h.tied =
      AdapterMetadata::as_bool(m.json("config.json", "tie_word_embeddings"));
  if (h.tied.has_value()) {
    provenance.push_back(
        ConfigProvenance{.parameter = "tie_word_embeddings",
                         .origin = ConfigOrigin::kExplicit,
                         .source = "config.json:tie_word_embeddings"});
  }
  h.quant_bits = AdapterMetadata::as_uint(
      m.json("config.json", "quantization_config.bits"));
  if (!h.quant_bits) {
    h.quant_bits =
        AdapterMetadata::as_uint(m.json("quantization_config.json", "bits"));
  }
  h.quant_group_size = AdapterMetadata::as_uint(
      m.json("config.json", "quantization_config.group_size"));
  if (!h.quant_group_size) {
    h.quant_group_size = AdapterMetadata::as_uint(
        m.json("quantization_config.json", "group_size"));
  }
  return h;
}

Result<void> validate_hyperparameters(const ArtifactDescription& artifact,
                                      const Hyperparameters& h) {
  const auto bad = [&](std::string detail) {
    return adaptation_error(artifact, ErrorCode::kInconsistent,
                            std::move(detail));
  };
  if (h.layers == 0 || h.layers > 4096) {
    return bad("layer count " + std::to_string(h.layers) + " is out of range");
  }
  if (h.hidden == 0 || h.query_heads == 0 || h.key_value_heads == 0 ||
      h.head_dimension == 0 || h.feed_forward == 0 || h.vocabulary == 0 ||
      h.max_context == 0) {
    return bad("a model dimension is zero");
  }
  if (h.query_heads % h.key_value_heads != 0) {
    return bad("query heads are not a multiple of key/value heads");
  }
  for (const std::uint64_t v :
       {h.query_heads, h.key_value_heads, h.head_dimension, h.feed_forward}) {
    if (v > UINT32_MAX) {
      return bad("a layer dimension exceeds 32 bits");
    }
  }
  if (h.head_dimension % 2 != 0) {
    return bad("head dimension must be even for rotary embeddings");
  }
  if (!(h.norm_epsilon > 0) || !std::isfinite(h.norm_epsilon) ||
      !(h.rope_theta > 0) || !std::isfinite(h.rope_theta)) {
    return bad("norm epsilon and rope theta must be positive and finite");
  }
  return {};
}

TokenizerSpec gguf_tokenizer(const ArtifactDescription& artifact,
                             const AdapterMetadata& m, std::uint64_t vocabulary,
                             std::vector<ConfigProvenance>& provenance) {
  TokenizerSpec spec{
      .source = TokenizerSpec::Source::kGgufMetadata,
      .model = AdapterMetadata::as_string(m.entry("tokenizer.ggml.model"))
                   .value_or(""),
      .vocabulary_size = vocabulary,
      .file_indices = {},
      .compat_file_indices = {},
      .bos_token = std::nullopt,
      .pad_token = std::nullopt,
      .eos_tokens = {},
      .chat_template_file = std::nullopt,
      .chat_template_key = std::nullopt};
  if (const MetadataEntry* e = m.entry("tokenizer.ggml.tokens")) {
    spec.file_indices.push_back(e->file_index);
  }
  if (const auto bos =
          AdapterMetadata::as_uint(m.entry("tokenizer.ggml.bos_token_id"));
      bos && *bos <= UINT32_MAX &&
      AdapterMetadata::as_bool(m.entry("tokenizer.ggml.add_bos_token"))
          .value_or(true)) {
    spec.bos_token = static_cast<std::uint32_t>(*bos);
  }
  if (const auto pad =
          AdapterMetadata::as_uint(m.entry("tokenizer.ggml.padding_token_id"));
      pad && *pad <= UINT32_MAX) {
    spec.pad_token = static_cast<std::uint32_t>(*pad);
  }
  const std::array<std::pair<const MetadataEntry*, std::string_view>, 1>
      eos_sources{{{m.entry("tokenizer.ggml.eos_token_id"),
                    "tokenizer.ggml.eos_token_id"}}};
  spec.eos_tokens = resolve_eos_tokens(eos_sources, provenance);
  if (const MetadataEntry* t = m.entry("tokenizer.chat_template")) {
    spec.chat_template_key = t->key;
    spec.chat_template_file = t->file_index;
  }
  (void)artifact;
  return spec;
}

Result<TokenizerSpec> hf_tokenizer(const ArtifactDescription& artifact,
                                   const AdapterMetadata& m,
                                   std::uint64_t vocabulary,
                                   std::vector<ConfigProvenance>& provenance) {
  TokenizerSpec spec{
      .source = TokenizerSpec::Source::kTokenizerJson,
      .model = AdapterMetadata::as_string(
                   m.json("tokenizer_config.json", "tokenizer_class"))
                   .value_or(""),
      .vocabulary_size = vocabulary,
      .file_indices = {},
      .compat_file_indices = {},
      .bos_token = std::nullopt,
      .pad_token = std::nullopt,
      .eos_tokens = {},
      .chat_template_file = std::nullopt,
      .chat_template_key = std::nullopt};
  bool has_tokenizer_json = false;
  bool has_vocab = false;
  bool has_merges = false;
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
    } else if (base == "vocab.json") {
      has_vocab = true;
    } else if (base == "merges.txt") {
      has_merges = true;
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
  if (!has_tokenizer_json && !(has_vocab && has_merges) &&
      !has_tokenizer_model) {
    return adaptation_error(
        artifact, ErrorCode::kInconsistent,
        "missing required tokenizer payload for Qwen3 text generation "
        "(expected tokenizer.json, vocab.json+merges.txt, or tokenizer.model)");
  }
  if (has_tokenizer_json) {
    spec.source = TokenizerSpec::Source::kTokenizerJson;
  } else if (has_vocab && has_merges) {
    spec.source = TokenizerSpec::Source::kVocabAndMerges;
  } else {
    spec.source = TokenizerSpec::Source::kSentencePiece;
  }
  if (!spec.chat_template_file) {
    if (const MetadataEntry* t =
            m.json("tokenizer_config.json", "chat_template")) {
      spec.chat_template_file = t->file_index;
      spec.chat_template_key = t->key;
    }
  }
  if (const auto bos = AdapterMetadata::as_uint(
          m.json("generation_config.json", "bos_token_id"));
      bos && *bos <= UINT32_MAX) {
    spec.bos_token = static_cast<std::uint32_t>(*bos);
  }
  if (const auto pad = AdapterMetadata::as_uint(
          m.json("generation_config.json", "pad_token_id"));
      pad && *pad <= UINT32_MAX) {
    spec.pad_token = static_cast<std::uint32_t>(*pad);
  } else if (const auto cfg_pad = AdapterMetadata::as_uint(
                 m.json("config.json", "pad_token_id"));
             cfg_pad && *cfg_pad <= UINT32_MAX) {
    spec.pad_token = static_cast<std::uint32_t>(*cfg_pad);
  }
  const std::array<std::pair<const MetadataEntry*, std::string_view>, 2>
      eos_sources{{{m.json("generation_config.json", "eos_token_id"),
                    "generation_config.json:eos_token_id"},
                   {m.json("config.json", "eos_token_id"),
                    "config.json:eos_token_id"}}};
  spec.eos_tokens = resolve_eos_tokens(eos_sources, provenance);
  return spec;
}

bool is_packed_integer_encoding(Encoding encoding) {
  return encoding == Encoding::kU32 || encoding == Encoding::kI32 ||
         encoding == Encoding::kU8 || encoding == Encoding::kI8;
}

std::uint64_t carrier_bits(Encoding encoding) {
  switch (encoding) {
    case Encoding::kU32:
    case Encoding::kI32:
      return 32;
    case Encoding::kU8:
    case Encoding::kI8:
      return 8;
    default:
      return 0;
  }
}

enum class PackedAxis : std::uint8_t { kNone, kInner, kOuter };

PackedAxis detect_packed_axis(const TensorDescriptor& desc,
                              const std::vector<std::uint64_t>& logical_shape,
                              const Hyperparameters& h) {
  if (!h.quant_bits || *h.quant_bits == 0 || *h.quant_bits >= 32 ||
      logical_shape.size() != 2 || !is_packed_integer_encoding(desc.encoding)) {
    return PackedAxis::kNone;
  }
  const std::uint64_t bits = carrier_bits(desc.encoding);
  if (bits == 0 || bits % *h.quant_bits != 0) {
    return PackedAxis::kNone;
  }
  const std::uint64_t pack = bits / *h.quant_bits;
  const auto actual = outermost_first(desc);
  if (actual.size() != 2) {
    return PackedAxis::kNone;
  }
  if (logical_shape[1] % pack == 0 && actual[0] == logical_shape[0] &&
      actual[1] == logical_shape[1] / pack) {
    return PackedAxis::kInner;
  }
  if (logical_shape[0] % pack == 0 && actual[0] == logical_shape[0] / pack &&
      actual[1] == logical_shape[1]) {
    return PackedAxis::kOuter;
  }
  return PackedAxis::kNone;
}

bool validate_auxiliary_shape(const TensorDescriptor& aux,
                              const std::vector<std::uint64_t>& logical_shape,
                              PackedAxis packed_axis,
                              const Hyperparameters& h) {
  const auto dims = outermost_first(aux);
  if (dims.empty() || dims.size() > 2) {
    return false;
  }
  for (const std::uint64_t d : dims) {
    if (d == 0) {
      return false;
    }
  }
  if (packed_axis != PackedAxis::kNone) {
    // Packed weights with an explicit group_size must match exact group counts
    // along the packed axis.
    if (h.quant_group_size.has_value()) {
      const std::uint64_t gs = *h.quant_group_size;
      if (gs == 0 || dims.size() != 2) {
        return false;
      }
      if (packed_axis == PackedAxis::kInner) {
        return logical_shape[1] % gs == 0 && dims[0] == logical_shape[0] &&
               dims[1] == logical_shape[1] / gs;
      }
      return logical_shape[0] % gs == 0 && dims[0] == logical_shape[0] / gs &&
             dims[1] == logical_shape[1];
    }
    // Without group_size, only per-row or per-tensor scales are permitted.
    if (dims.size() == 2) {
      return (dims[0] == logical_shape[0] && dims[1] == 1) ||
             (dims[0] == 1 && dims[1] == 1);
    }
    return dims[0] == 1 || dims[0] == logical_shape[0];
  }
  if (logical_shape.size() == 2 && dims.size() == 2) {
    return (logical_shape[0] % dims[0] == 0 && logical_shape[1] % dims[1] == 0);
  }
  if (dims.size() == 1) {
    return dims[0] == 1 || dims[0] == logical_shape[0];
  }
  return false;
}

class Qwen3Adapter final : public ModelAdapter {
 public:
  std::string_view family() const override { return "qwen3"; }

  bool claims(const ArtifactDescription& artifact) const override {
    const AdapterMetadata m(artifact);
    if (artifact.format == ContainerFormat::kGguf) {
      return AdapterMetadata::as_string(m.entry("general.architecture")) ==
             "qwen3";
    }
    static constexpr std::array<std::string_view, 1> kArchs{"Qwen3ForCausalLM"};
    return match_hf_architecture(m, kArchs).has_value();
  }

  Result<ResolvedModel> resolve(
      const ArtifactDescription& artifact,
      const ModelSelection& selection) const override {
    if (selection.entry_point != EntryPoint::kTextGeneration) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "Qwen3 supports text generation only");
    }
    for (const ComponentKind extra : selection.extra_components) {
      if (extra != ComponentKind::kTextDecoder) {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "Qwen3 has no non-text optional components");
      }
    }
    const AdapterMetadata m(artifact);
    const bool gguf = artifact.format == ContainerFormat::kGguf;
    if (!gguf && artifact.format != ContainerFormat::kSafetensors &&
        artifact.format != ContainerFormat::kPytorch) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "Qwen3 is resolved from GGUF, safetensors or "
                              "PyTorch tensors");
    }
    const TensorSet* tensors = artifact.tensors ? &*artifact.tensors : nullptr;
    if (tensors == nullptr) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "artifact exposes no tensors");
    }
    std::vector<ConfigProvenance> provenance;
    auto h = gguf ? gguf_hyperparameters(artifact, m, provenance)
                  : hf_hyperparameters(artifact, m, provenance);
    if (!h) {
      return std::unexpected(h.error());
    }
    if (auto ok = validate_hyperparameters(artifact, *h); !ok) {
      return std::unexpected(ok.error());
    }
    const Naming naming =
        gguf ? Naming{"token_embd.weight", "output_norm.weight",
                      "output.weight", &gguf_layer}
             : Naming{"model.embed_tokens.weight", "model.norm.weight",
                      "lm_head.weight", &hf_layer};

    const std::uint64_t q = h->query_heads * h->head_dimension;
    const std::uint64_t kv = h->key_value_heads * h->head_dimension;
    const std::map<TensorRole, std::vector<std::uint64_t>> layer_shapes = {
        {TensorRole::kAttentionNorm, {h->hidden}},
        {TensorRole::kQueryProjection, {q, h->hidden}},
        {TensorRole::kKeyProjection, {kv, h->hidden}},
        {TensorRole::kValueProjection, {kv, h->hidden}},
        {TensorRole::kOutputProjection, {h->hidden, q}},
        {TensorRole::kQueryNorm, {h->head_dimension}},
        {TensorRole::kKeyNorm, {h->head_dimension}},
        {TensorRole::kFeedForwardNorm, {h->hidden}},
        {TensorRole::kGateProjection, {h->feed_forward, h->hidden}},
        {TensorRole::kUpProjection, {h->feed_forward, h->hidden}},
        {TensorRole::kDownProjection, {h->hidden, h->feed_forward}},
    };

    std::vector<TensorBinding> bindings;
    std::set<std::size_t> used;
    std::vector<std::uint32_t> component_tensors;

    const auto bind =
        [&](TensorRole role, std::optional<std::uint32_t> layer,
            const std::string& name,
            const std::vector<std::uint64_t>& shape) -> Result<void> {
      const auto index = tensors->find(name);
      if (!index) {
        return adaptation_error(artifact, ErrorCode::kInconsistent,
                                "missing tensor " + name);
      }
      const TensorDescriptor& desc = tensors->tensors[*index];
      const auto actual = outermost_first(desc);
      const PackedAxis packed_axis = (!gguf && actual != shape)
                                         ? detect_packed_axis(desc, shape, *h)
                                         : PackedAxis::kNone;
      const bool packed = packed_axis != PackedAxis::kNone;
      if (actual != shape && !packed) {
        return adaptation_error(artifact, ErrorCode::kInconsistent,
                                "tensor " + name + " has shape " +
                                    shape_text(actual) + ", expected " +
                                    shape_text(shape));
      }

      std::vector<AuxiliaryTensorRef> auxiliaries;
      if (!gguf && shape.size() == 2) {
        const std::array<std::tuple<std::string_view, AuxiliaryTensorRef::Kind,
                                    std::string_view>,
                         3>
            aux_suffixes{{
                {"_scale", AuxiliaryTensorRef::Kind::kScale, "scale"},
                {"_scale_inv", AuxiliaryTensorRef::Kind::kScale, "scale_inv"},
                {"_zero_point", AuxiliaryTensorRef::Kind::kZeroPoint,
                 "zero_point"},
            }};
        bool has_scale = false;
        bool has_zero_point = false;
        std::vector<std::uint64_t> scale_dims;
        for (const auto& [suffix, kind, input_name] : aux_suffixes) {
          std::string aux_name = name;
          aux_name.append(suffix);
          if (const auto aux_idx = tensors->find(aux_name)) {
            if (!validate_auxiliary_shape(tensors->tensors[*aux_idx], shape,
                                          packed_axis, *h)) {
              return adaptation_error(
                  artifact, ErrorCode::kInconsistent,
                  "auxiliary tensor " + aux_name + " has incompatible shape");
            }
            if (kind == AuxiliaryTensorRef::Kind::kScale) {
              if (has_scale) {
                return adaptation_error(
                    artifact, ErrorCode::kInconsistent,
                    "tensor " + name + " carries duplicate scale auxiliaries");
              }
              has_scale = true;
              scale_dims = outermost_first(tensors->tensors[*aux_idx]);
            } else if (kind == AuxiliaryTensorRef::Kind::kZeroPoint) {
              has_zero_point = true;
            }
            used.insert(*aux_idx);
            component_tensors.push_back(static_cast<std::uint32_t>(*aux_idx));
            auxiliaries.push_back(AuxiliaryTensorRef{
                .kind = kind,
                .name = std::string(input_name),
                .tensor = static_cast<std::uint32_t>(*aux_idx)});
          }
        }
        if (packed && !has_scale) {
          return adaptation_error(
              artifact, ErrorCode::kInconsistent,
              "packed tensor " + name + " is missing a quantization scale");
        }
        if (has_zero_point && !has_scale) {
          return adaptation_error(
              artifact, ErrorCode::kInconsistent,
              "tensor " + name + " has zero_point without a scale auxiliary");
        }
        if (has_zero_point) {
          for (const auto& aux : auxiliaries) {
            if (aux.kind == AuxiliaryTensorRef::Kind::kZeroPoint &&
                outermost_first(tensors->tensors[aux.tensor]) != scale_dims) {
              return adaptation_error(
                  artifact, ErrorCode::kInconsistent,
                  "tensor " + name +
                      " zero_point shape does not match its scale shape");
            }
          }
        }
      }

      used.insert(*index);
      component_tensors.push_back(static_cast<std::uint32_t>(*index));
      bindings.push_back(
          TensorBinding{.component = ComponentKind::kTextDecoder,
                        .role = role,
                        .layer = layer,
                        .group = std::nullopt,
                        .tensor = static_cast<std::uint32_t>(*index),
                        .logical_shape = shape,
                        .view = std::nullopt,
                        .alias_of_binding = std::nullopt,
                        .auxiliaries = std::move(auxiliaries)});
      return {};
    };

    const std::vector<std::uint64_t> table = {h->vocabulary, h->hidden};
    if (auto ok = bind(TensorRole::kTokenEmbedding, std::nullopt,
                       naming.embedding, table);
        !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = bind(TensorRole::kOutputNorm, std::nullopt,
                       naming.output_norm, {h->hidden});
        !ok) {
      return std::unexpected(ok.error());
    }
    const bool has_head = tensors->find(naming.output_head).has_value();
    if (h->tied == false && !has_head) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "untied model has no output head tensor");
    }
    const bool tied = !has_head;
    if (tied) {
      bindings.push_back(TensorBinding{.component = ComponentKind::kTextDecoder,
                                       .role = TensorRole::kOutputHead,
                                       .layer = std::nullopt,
                                       .group = std::nullopt,
                                       .tensor = bindings.front().tensor,
                                       .logical_shape = table,
                                       .view = std::nullopt,
                                       .alias_of_binding = 0U,
                                       .auxiliaries = {}});
    } else if (auto ok = bind(TensorRole::kOutputHead, std::nullopt,
                              naming.output_head, table);
               !ok) {
      return std::unexpected(ok.error());
    }

    const NormSpec rms_norm{.kind = NormSpec::Kind::kRmsNorm,
                            .epsilon = h->norm_epsilon,
                            .group_size = std::nullopt,
                            .gate_activation = std::nullopt};
    const RopeSpec rope{
        .theta = h->rope_theta,
        .dimension = static_cast<std::uint32_t>(h->head_dimension),
        .partial_rotary_factor = 1.0,
        .scaling = h->rope_scaling,
        .mrope_section = {},
        .mrope_interleaved = false};
    const double attn_scale =
        1.0 / std::sqrt(static_cast<double>(h->head_dimension));

    std::vector<LayerSpec> layers;
    std::vector<StateSpec> state;
    layers.reserve(h->layers);
    state.reserve(h->layers);
    for (std::uint32_t layer = 0; layer < h->layers; ++layer) {
      for (const TensorRole role : kLayerRoles) {
        if (auto ok = bind(role, layer, naming.layer(layer, role),
                           layer_shapes.at(role));
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      layers.push_back(LayerSpec{
          .index = layer,
          .mixer =
              AttentionMixerSpec{
                  .query_heads = static_cast<std::uint32_t>(h->query_heads),
                  .key_value_heads =
                      static_cast<std::uint32_t>(h->key_value_heads),
                  .head_dimension =
                      static_cast<std::uint32_t>(h->head_dimension),
                  .attention_scale = attn_scale,
                  .mask =
                      AttentionMaskSpec{
                          .kind = AttentionMaskSpec::Kind::kCausal,
                          .sliding_window = std::nullopt},
                  .rope = rope,
                  .query_norm = rms_norm,
                  .key_norm = rms_norm,
                  .value_norm = std::nullopt,
                  .output_gate = std::nullopt,
                  .value_reuses_key_projection = false,
                  .sparse_indexer = std::nullopt,
                  .kv_source_layer = std::nullopt},
          .feed_forward = DenseMlpSpec{.intermediate_size = h->feed_forward,
                                       .activation = ActivationKind::kSilu,
                                       .gated = true},
          .residual =
              StandardResidualSpec{.pre_mixer_norm = rms_norm,
                                   .post_mixer_norm = std::nullopt,
                                   .pre_feed_forward_norm = rms_norm,
                                   .post_feed_forward_norm = std::nullopt,
                                   .has_layer_scalar = false},
          .auxiliary_embedding = std::nullopt});
      state.push_back(
          StateSpec{.id = layer,
                    .component = ComponentKind::kTextDecoder,
                    .layer = layer,
                    .role = StateRole::kKeyValueCache,
                    .reset = StateResetPolicy::kZeroFill,
                    .reset_token_id = std::nullopt,
                    .geometry =
                        FullHistoryKvState{
                            .key_value_heads =
                                static_cast<std::uint32_t>(h->key_value_heads),
                            .key_dimension =
                                static_cast<std::uint32_t>(h->head_dimension),
                            .value_dimension =
                                static_cast<std::uint32_t>(h->head_dimension),
                            .distinct_k_and_v = true},
                    .alias_of_state = std::nullopt});
    }

    // Every tensor must be accounted for.
    for (std::size_t i = 0; i < tensors->tensors.size(); ++i) {
      if (!used.contains(i)) {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unrecognized tensor " +
                                    tensors->tensors[i].name +
                                    " for dense Qwen3");
      }
    }

    std::sort(component_tensors.begin(), component_tensors.end());
    std::vector<ComponentInventory> components;
    components.push_back(ComponentInventory{
        .kind = ComponentKind::kTextDecoder,
        .selected = true,
        .name = "language_model",
        .tensor_indices = component_tensors,
        .file_indices = collect_tensor_files(*tensors, component_tensors)});

    Result<TokenizerSpec> tokenizer =
        gguf ? Result<TokenizerSpec>(
                   gguf_tokenizer(artifact, m, h->vocabulary, provenance))
             : hf_tokenizer(artifact, m, h->vocabulary, provenance);
    if (!tokenizer) {
      return std::unexpected(tokenizer.error());
    }

    return ResolvedModel{
        .artifact = artifact,
        .selection = selection,
        .family = "qwen3",
        .architecture = h->architecture,
        .hidden_size = h->hidden,
        .vocabulary_size = h->vocabulary,
        .max_context = h->max_context,
        .output = OutputHeadSpec{.embedding_scale = std::nullopt,
                                 .final_norm = rms_norm,
                                 .final_hyper_connection_mixer = std::nullopt,
                                 .tied_embedding = tied,
                                 .logit_softcapping = std::nullopt},
        .components = std::move(components),
        .config_provenance = std::move(provenance),
        .layers = std::move(layers),
        .bindings = std::move(bindings),
        .state = std::move(state),
        .tokenizer = std::move(*tokenizer)};
  }
};

}  // namespace

std::shared_ptr<const ModelAdapter> make_qwen3_adapter() {
  return std::make_shared<const Qwen3Adapter>();
}

}  // namespace metallm::models
