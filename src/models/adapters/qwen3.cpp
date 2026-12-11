// Dense Qwen3 adapter. Interprets GGUF artifacts (architecture "qwen3") and
// Hugging Face repository artifacts (Qwen3ForCausalLM) as grouped-query
// attention layers with Q/K RMS norms and gated-SiLU feed-forward blocks.
//
// Sources for names and configuration keys:
//  - transformers models/qwen3/modeling_qwen3.py and configuration_qwen3.py.
//  - llama.cpp gguf-py constants.py, MODEL_ARCH.QWEN3 tensor list, and
//    src/llama-model.cpp LLM_ARCH_QWEN3 hyperparameter loading.

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <variant>

#include "core/errors.hpp"
#include "models/adapters/adapters_internal.hpp"

namespace metallm::models {

namespace {

constexpr Stage kStage = Stage::kAdaptation;

// Typed access to an artifact's metadata entries.
class Metadata {
 public:
  explicit Metadata(const ArtifactDescription& artifact)
      : artifact_(artifact) {}

  const MetadataEntry* entry(std::string_view key) const {
    for (const auto& e : artifact_.metadata) {
      if (e.key == key) {
        return &e;
      }
    }
    return nullptr;
  }

  // The first JSON-asset entry for `key` in a file whose base name is
  // `file_name`, e.g. ("config.json", "hidden_size").
  const MetadataEntry* json(std::string_view file_name,
                            std::string_view key) const {
    for (const auto& e : artifact_.metadata) {
      if (e.origin != MetadataEntry::Origin::kJsonAsset) {
        continue;
      }
      const std::string& path = artifact_.manifest.files[e.file_index].path;
      const std::string_view base =
          std::string_view(path).substr(path.rfind('/') + 1);
      if (base == file_name && e.key == path + ":" + std::string(key)) {
        return &e;
      }
    }
    return nullptr;
  }

  static std::optional<std::uint64_t> as_uint(const MetadataEntry* e) {
    if (e == nullptr) {
      return std::nullopt;
    }
    if (const auto* u = std::get_if<std::uint64_t>(&e->value.value)) {
      return *u;
    }
    if (const auto* i = std::get_if<std::int64_t>(&e->value.value)) {
      return *i >= 0 ? std::optional<std::uint64_t>(*i) : std::nullopt;
    }
    return std::nullopt;
  }

  static std::optional<double> as_double(const MetadataEntry* e) {
    if (e == nullptr) {
      return std::nullopt;
    }
    if (const auto* d = std::get_if<double>(&e->value.value)) {
      return *d;
    }
    if (const auto u = as_uint(e)) {
      return static_cast<double>(*u);
    }
    return std::nullopt;
  }

  static std::optional<std::string> as_string(const MetadataEntry* e) {
    if (e == nullptr) {
      return std::nullopt;
    }
    if (const auto* s = std::get_if<std::string>(&e->value.value)) {
      return *s;
    }
    return std::nullopt;
  }

  static std::optional<bool> as_bool(const MetadataEntry* e) {
    if (e == nullptr) {
      return std::nullopt;
    }
    if (const auto* b = std::get_if<bool>(&e->value.value)) {
      return *b;
    }
    return std::nullopt;
  }

  // Token IDs given as one integer or an array of integers.
  static std::vector<std::uint32_t> as_token_ids(const MetadataEntry* e) {
    std::vector<std::uint32_t> ids;
    if (e == nullptr) {
      return ids;
    }
    const auto push = [&](const MetadataValue& v) {
      MetadataEntry wrapper{.key = {},
                            .value = v,
                            .origin = e->origin,
                            .file_index = e->file_index};
      if (const auto u = as_uint(&wrapper); u && *u <= UINT32_MAX) {
        ids.push_back(static_cast<std::uint32_t>(*u));
      }
    };
    if (const auto* array =
            std::get_if<MetadataValue::Array>(&e->value.value)) {
      for (const auto& v : *array) {
        push(v);
      }
    } else {
      push(e->value);
    }
    return ids;
  }

 private:
  const ArtifactDescription& artifact_;
};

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
  std::string rope_scaling;
  std::optional<bool> tied;  // Declared by the source, when it says.
};

// Tensor naming for one source spelling.
struct Naming {
  std::string embedding;
  std::string output_norm;
  std::string output_head;
  std::string (*layer)(std::uint32_t, TensorRole);
};

std::string gguf_layer(std::uint32_t layer, TensorRole role) {
  const std::string prefix = "blk." + std::to_string(layer) + ".";
  switch (role) {
    case TensorRole::kAttentionNorm:
      return prefix + "attn_norm.weight";
    case TensorRole::kQueryProjection:
      return prefix + "attn_q.weight";
    case TensorRole::kKeyProjection:
      return prefix + "attn_k.weight";
    case TensorRole::kValueProjection:
      return prefix + "attn_v.weight";
    case TensorRole::kOutputProjection:
      return prefix + "attn_output.weight";
    case TensorRole::kQueryNorm:
      return prefix + "attn_q_norm.weight";
    case TensorRole::kKeyNorm:
      return prefix + "attn_k_norm.weight";
    case TensorRole::kFeedForwardNorm:
      return prefix + "ffn_norm.weight";
    case TensorRole::kGateProjection:
      return prefix + "ffn_gate.weight";
    case TensorRole::kUpProjection:
      return prefix + "ffn_up.weight";
    case TensorRole::kDownProjection:
      return prefix + "ffn_down.weight";
    default:
      return {};
  }
}

std::string hf_layer(std::uint32_t layer, TensorRole role) {
  const std::string prefix = "model.layers." + std::to_string(layer) + ".";
  switch (role) {
    case TensorRole::kAttentionNorm:
      return prefix + "input_layernorm.weight";
    case TensorRole::kQueryProjection:
      return prefix + "self_attn.q_proj.weight";
    case TensorRole::kKeyProjection:
      return prefix + "self_attn.k_proj.weight";
    case TensorRole::kValueProjection:
      return prefix + "self_attn.v_proj.weight";
    case TensorRole::kOutputProjection:
      return prefix + "self_attn.o_proj.weight";
    case TensorRole::kQueryNorm:
      return prefix + "self_attn.q_norm.weight";
    case TensorRole::kKeyNorm:
      return prefix + "self_attn.k_norm.weight";
    case TensorRole::kFeedForwardNorm:
      return prefix + "post_attention_layernorm.weight";
    case TensorRole::kGateProjection:
      return prefix + "mlp.gate_proj.weight";
    case TensorRole::kUpProjection:
      return prefix + "mlp.up_proj.weight";
    case TensorRole::kDownProjection:
      return prefix + "mlp.down_proj.weight";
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

std::string shape_text(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  }
  return text + "]";
}

std::unexpected<Error> adaptation_error(const ArtifactDescription& artifact,
                                        ErrorCode code, std::string detail) {
  return std::unexpected(Error{.stage = kStage,
                               .code = code,
                               .retryability = Retryability::kPermanent,
                               .artifact = artifact.manifest.id.hex,
                               .file = {},
                               .detail = std::move(detail)});
}

Result<Hyperparameters> gguf_hyperparameters(
    const ArtifactDescription& artifact, const Metadata& m) {
  Hyperparameters h;
  h.architecture = "qwen3";
  const auto u = [&](std::string_view key) {
    return Metadata::as_uint(m.entry("qwen3." + std::string(key)));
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
  h.key_value_heads = u("attention.head_count_kv").value_or(h.query_heads);
  if (const auto key_length = u("attention.key_length")) {
    h.head_dimension = *key_length;
    if (u("attention.value_length").value_or(*key_length) != *key_length) {
      return adaptation_error(artifact, ErrorCode::kUnsupported,
                              "key and value head dimensions differ");
    }
  } else if (h.query_heads > 0) {
    h.head_dimension = h.hidden / h.query_heads;
  }
  const auto eps =
      Metadata::as_double(m.entry("qwen3.attention.layer_norm_rms_epsilon"));
  const auto theta = Metadata::as_double(m.entry("qwen3.rope.freq_base"));
  if (!eps) {
    return missing("attention.layer_norm_rms_epsilon");
  }
  if (!theta) {
    return missing("rope.freq_base");
  }
  h.norm_epsilon = *eps;
  h.rope_theta = *theta;
  if (const auto scaling =
          Metadata::as_string(m.entry("qwen3.rope.scaling.type"));
      scaling && *scaling != "none") {
    h.rope_scaling = *scaling;
  }
  // The vocabulary is the token list length.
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

Result<Hyperparameters> hf_hyperparameters(const ArtifactDescription& artifact,
                                           const Metadata& m) {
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
    const auto value = Metadata::as_uint(m.json("config.json", key));
    if (!value) {
      return missing(key);
    }
    *out = *value;
  }
  h.key_value_heads =
      Metadata::as_uint(m.json("config.json", "num_key_value_heads"))
          .value_or(h.query_heads);
  h.head_dimension =
      Metadata::as_uint(m.json("config.json", "head_dim"))
          .value_or(h.query_heads > 0 ? h.hidden / h.query_heads : 0);
  const auto eps = Metadata::as_double(m.json("config.json", "rms_norm_eps"));
  const auto theta = Metadata::as_double(m.json("config.json", "rope_theta"));
  if (!eps) {
    return missing("rms_norm_eps");
  }
  if (!theta) {
    return missing("rope_theta");
  }
  h.norm_epsilon = *eps;
  h.rope_theta = *theta;
  for (const char* key : {"rope_scaling.rope_type", "rope_scaling.type"}) {
    if (const auto scaling = Metadata::as_string(m.json("config.json", key))) {
      h.rope_scaling = *scaling;
      break;
    }
  }
  if (Metadata::as_bool(m.json("config.json", "attention_bias"))
          .value_or(false)) {
    return adaptation_error(artifact, ErrorCode::kUnsupported,
                            "attention biases are not part of dense Qwen3");
  }
  h.tied = Metadata::as_bool(m.json("config.json", "tie_word_embeddings"));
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
                             const Metadata& m, std::uint64_t vocabulary) {
  TokenizerSpec spec{
      .source = TokenizerSpec::Source::kGgufMetadata,
      .model =
          Metadata::as_string(m.entry("tokenizer.ggml.model")).value_or(""),
      .vocabulary_size = vocabulary,
      .file_indices = {},
      .bos_token = std::nullopt,
      .eos_tokens = {},
      .chat_template_file = std::nullopt,
      .chat_template_key = std::nullopt};
  if (const MetadataEntry* e = m.entry("tokenizer.ggml.tokens")) {
    spec.file_indices.push_back(e->file_index);
  }
  if (const auto bos =
          Metadata::as_uint(m.entry("tokenizer.ggml.bos_token_id"));
      bos && *bos <= UINT32_MAX &&
      Metadata::as_bool(m.entry("tokenizer.ggml.add_bos_token"))
          .value_or(true)) {
    spec.bos_token = static_cast<std::uint32_t>(*bos);
  }
  spec.eos_tokens =
      Metadata::as_token_ids(m.entry("tokenizer.ggml.eos_token_id"));
  if (const MetadataEntry* t = m.entry("tokenizer.chat_template")) {
    spec.chat_template_key = t->key;
    spec.chat_template_file = t->file_index;
  }
  (void)artifact;
  return spec;
}

TokenizerSpec hf_tokenizer(const ArtifactDescription& artifact,
                           const Metadata& m, std::uint64_t vocabulary) {
  TokenizerSpec spec{
      .source = TokenizerSpec::Source::kTokenizerJson,
      .model = Metadata::as_string(
                   m.json("tokenizer_config.json", "tokenizer_class"))
                   .value_or(""),
      .vocabulary_size = vocabulary,
      .file_indices = {},
      .bos_token = std::nullopt,
      .eos_tokens = {},
      .chat_template_file = std::nullopt,
      .chat_template_key = std::nullopt};
  const auto& files = artifact.manifest.files;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string& path = files[i].path;
    const std::string_view base =
        std::string_view(path).substr(path.rfind('/') + 1);
    if (files[i].role == FileRole::kTokenizer) {
      spec.file_indices.push_back(static_cast<std::uint32_t>(i));
    }
    if (base == "chat_template.jinja") {
      spec.chat_template_file = static_cast<std::uint32_t>(i);
    }
  }
  if (!spec.chat_template_file) {
    if (const MetadataEntry* t =
            m.json("tokenizer_config.json", "chat_template")) {
      spec.chat_template_file = t->file_index;
      spec.chat_template_key = t->key;
    }
  }
  if (const auto bos =
          Metadata::as_uint(m.json("generation_config.json", "bos_token_id"));
      bos && *bos <= UINT32_MAX) {
    spec.bos_token = static_cast<std::uint32_t>(*bos);
  }
  spec.eos_tokens =
      Metadata::as_token_ids(m.json("generation_config.json", "eos_token_id"));
  if (spec.eos_tokens.empty()) {
    spec.eos_tokens =
        Metadata::as_token_ids(m.json("config.json", "eos_token_id"));
  }
  return spec;
}

class Qwen3Adapter final : public ModelAdapter {
 public:
  std::string_view family() const override { return "qwen3"; }

  bool claims(const ArtifactDescription& artifact) const override {
    const Metadata m(artifact);
    if (artifact.format == ContainerFormat::kGguf) {
      return Metadata::as_string(m.entry("general.architecture")) == "qwen3";
    }
    const MetadataEntry* architectures = m.json("config.json", "architectures");
    if (architectures == nullptr) {
      return false;
    }
    const auto* array =
        std::get_if<MetadataValue::Array>(&architectures->value.value);
    return array != nullptr && array->size() == 1 &&
           std::get_if<std::string>(&(*array)[0].value) != nullptr &&
           std::get<std::string>((*array)[0].value) == "Qwen3ForCausalLM";
  }

  Result<ResolvedModel> resolve(
      const ArtifactDescription& artifact) const override {
    const Metadata m(artifact);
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
    auto h = gguf ? gguf_hyperparameters(artifact, m)
                  : hf_hyperparameters(artifact, m);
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
    const auto bind =
        [&](TensorRole role, std::optional<std::uint32_t> layer,
            const std::string& name,
            const std::vector<std::uint64_t>& shape) -> Result<void> {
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
      used.insert(*index);
      bindings.push_back(
          TensorBinding{.role = role,
                        .layer = layer,
                        .tensor = static_cast<std::uint32_t>(*index),
                        .logical_shape = shape});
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
      // Tied output heads bind the embedding table.
      bindings.push_back(TensorBinding{.role = TensorRole::kOutputHead,
                                       .layer = std::nullopt,
                                       .tensor = bindings.front().tensor,
                                       .logical_shape = table});
    } else if (auto ok = bind(TensorRole::kOutputHead, std::nullopt,
                              naming.output_head, table);
               !ok) {
      return std::unexpected(ok.error());
    }

    std::vector<LayerSpec> layers;
    std::vector<StateGeometry> state;
    for (std::uint32_t layer = 0; layer < h->layers; ++layer) {
      for (const TensorRole role : kLayerRoles) {
        if (auto ok = bind(role, layer, naming.layer(layer, role),
                           layer_shapes.at(role));
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      layers.push_back(LayerSpec{
          .mixer = MixerKind::kGroupedQueryAttention,
          .feed_forward = FeedForwardKind::kGatedSilu,
          .state = StateKind::kKeyValueCache,
          .query_heads = static_cast<std::uint32_t>(h->query_heads),
          .key_value_heads = static_cast<std::uint32_t>(h->key_value_heads),
          .head_dimension = static_cast<std::uint32_t>(h->head_dimension),
          .feed_forward_dimension = static_cast<std::uint32_t>(h->feed_forward),
          .query_key_norm = true});
      state.push_back(StateGeometry{
          .layer = layer,
          .kind = StateKind::kKeyValueCache,
          .key_value_heads = static_cast<std::uint32_t>(h->key_value_heads),
          .key_dimension = static_cast<std::uint32_t>(h->head_dimension),
          .value_dimension = static_cast<std::uint32_t>(h->head_dimension)});
    }
    // Every tensor must be accounted for: an unrecognized tensor means the
    // artifact uses a feature this adapter does not interpret.
    for (std::size_t i = 0; i < tensors->tensors.size(); ++i) {
      if (!used.contains(i)) {
        return adaptation_error(artifact, ErrorCode::kUnsupported,
                                "unrecognized tensor " +
                                    tensors->tensors[i].name +
                                    " for dense Qwen3");
      }
    }

    TokenizerSpec tokenizer = gguf ? gguf_tokenizer(artifact, m, h->vocabulary)
                                   : hf_tokenizer(artifact, m, h->vocabulary);
    return ResolvedModel{
        .artifact = artifact,
        .family = "qwen3",
        .architecture = h->architecture,
        .hidden_size = h->hidden,
        .vocabulary_size = h->vocabulary,
        .max_context = h->max_context,
        .norm_epsilon = h->norm_epsilon,
        .rope =
            RopeSpec{.theta = h->rope_theta,
                     .dimension = static_cast<std::uint32_t>(h->head_dimension),
                     .scaling = h->rope_scaling},
        .tied_output_head = tied,
        .layers = std::move(layers),
        .bindings = std::move(bindings),
        .state = std::move(state),
        .tokenizer = std::move(tokenizer)};
  }
};

}  // namespace

std::shared_ptr<const ModelAdapter> make_qwen3_adapter() {
  return std::make_shared<const Qwen3Adapter>();
}

}  // namespace metallm::models
