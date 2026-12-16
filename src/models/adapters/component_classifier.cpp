#include "models/adapters/component_classifier.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <string_view>

#include "core/errors.hpp"
#include "models/adapters/adapters_internal.hpp"

namespace metallm::models::components {

namespace {

struct FamilyPattern {
  std::string_view model_type;
  std::string_view arch_prefix;
};

bool config_matches_family(const internal::JsonValue& root,
                           FamilyPattern pattern) {
  if (const internal::JsonValue* mt = root.find("model_type");
      mt != nullptr && mt->kind == internal::JsonValue::Kind::kString &&
      mt->string == pattern.model_type) {
    return true;
  }
  if (const internal::JsonValue* archs = root.find("architectures");
      archs != nullptr && archs->is_array()) {
    for (const auto& item : archs->items) {
      if (item.kind == internal::JsonValue::Kind::kString &&
          item.string.starts_with(pattern.arch_prefix)) {
        return true;
      }
    }
  }
  return false;
}

struct JsonKeyPath {
  std::string_view section;
  std::string_view key;
};

std::optional<std::uint64_t> nested_uint(const internal::JsonValue& root,
                                         JsonKeyPath path) {
  const internal::JsonValue* obj = root.find(path.section);
  if (obj == nullptr || !obj->is_object()) {
    return std::nullopt;
  }
  const internal::JsonValue* val = obj->find(path.key);
  return val != nullptr ? val->as_uint64() : std::nullopt;
}

bool has_architecture(const internal::JsonValue& root,
                      std::string_view arch_name) {
  if (const internal::JsonValue* archs = root.find("architectures");
      archs != nullptr && archs->is_array()) {
    for (const auto& item : archs->items) {
      if (item.kind == internal::JsonValue::Kind::kString &&
          item.string == arch_name) {
        return true;
      }
    }
  }
  return false;
}

std::string_view component_kind_tag(ComponentKind kind) {
  switch (kind) {
    case ComponentKind::kTextDecoder:
      return "text_decoder";
    case ComponentKind::kAuxiliaryEmbedding:
      return "auxiliary_embedding";
    case ComponentKind::kVisionEncoder:
      return "vision_encoder";
    case ComponentKind::kMultimodalProjector:
      return "multimodal_projector";
    case ComponentKind::kMultiTokenPrediction:
      return "multi_token_prediction";
  }
  return "unknown";
}

std::optional<ComponentKind> parse_component_tag(std::string_view tag) {
  if (tag == "text_decoder") {
    return ComponentKind::kTextDecoder;
  }
  if (tag == "auxiliary_embedding") {
    return ComponentKind::kAuxiliaryEmbedding;
  }
  if (tag == "vision_encoder") {
    return ComponentKind::kVisionEncoder;
  }
  if (tag == "multimodal_projector") {
    return ComponentKind::kMultimodalProjector;
  }
  if (tag == "multi_token_prediction") {
    return ComponentKind::kMultiTokenPrediction;
  }
  return std::nullopt;
}

}  // namespace

FamilyConfig parse_family_config_json(const internal::JsonValue& root) {
  FamilyConfig cfg;
  if (!root.is_object()) {
    return cfg;
  }
  if (config_matches_family(root, FamilyPattern{.model_type = "qwen4_moe",
                                                .arch_prefix = "Qwen4Moe"})) {
    cfg.family = Family::kQwen4Moe;
    const bool conditional_generation =
        !has_architecture(root, "Qwen4MoeForCausalLM");
    if (conditional_generation) {
      cfg.qwen4_vision_depth = nested_uint(
          root, JsonKeyPath{.section = "vision_config", .key = "depth"});
    }
    if (const auto mtp =
            nested_uint(root, JsonKeyPath{.section = "text_config",
                                          .key = "mtp_num_hidden_layers"})) {
      cfg.qwen4_mtp_layers = *mtp;
    } else if (const internal::JsonValue* root_mtp =
                   root.find("mtp_num_hidden_layers");
               root_mtp != nullptr) {
      cfg.qwen4_mtp_layers = root_mtp->as_uint64().value_or(0);
    }
    return cfg;
  }
  if (config_matches_family(root, FamilyPattern{.model_type = "gemma4",
                                                .arch_prefix = "Gemma4"})) {
    cfg.family = Family::kGemma4;
    const bool conditional_generation =
        !has_architecture(root, "Gemma4ForCausalLM");
    if (conditional_generation) {
      cfg.gemma4_vision_layers = nested_uint(
          root,
          JsonKeyPath{.section = "vision_config", .key = "num_hidden_layers"});
    }
    return cfg;
  }
  return cfg;
}

bool is_known_qwen4_visual_tensor(std::string_view name,
                                  std::optional<std::uint64_t> vision_depth) {
  static constexpr std::string_view kPrefix = "model.visual.";
  if (!vision_depth.has_value() || *vision_depth == 0 ||
      !name.starts_with(kPrefix)) {
    return false;
  }
  const std::string_view sub = name.substr(kPrefix.size());
  static constexpr std::array<std::string_view, 9> kTopLevel{
      "patch_embed.proj.weight", "patch_embed.proj.bias",
      "pos_embed.weight",        "merger.norm.weight",
      "merger.norm.bias",        "merger.linear_fc1.weight",
      "merger.linear_fc1.bias",  "merger.linear_fc2.weight",
      "merger.linear_fc2.bias",
  };
  for (const std::string_view allowed : kTopLevel) {
    if (sub == allowed) {
      return true;
    }
  }
  std::uint64_t idx = 0;
  std::string_view rest;
  if (!parse_indexed_suffix(sub, "blocks.", idx, rest)) {
    return false;
  }
  if (idx >= *vision_depth) {
    return false;
  }
  static constexpr std::array<std::string_view, 12> kBlockTensors{
      "norm1.weight",          "norm1.bias",
      "norm2.weight",          "norm2.bias",
      "attn.qkv.weight",       "attn.qkv.bias",
      "attn.proj.weight",      "attn.proj.bias",
      "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
      "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
  };
  for (const std::string_view allowed : kBlockTensors) {
    if (rest == allowed) {
      return true;
    }
  }
  return false;
}

bool is_known_qwen4_mtp_tensor(std::string_view name,
                               std::uint64_t mtp_layers) {
  static constexpr std::string_view kPrefix = "mtp.";
  if (mtp_layers == 0 || !name.starts_with(kPrefix)) {
    return false;
  }
  const std::string_view sub = name.substr(kPrefix.size());
  static constexpr std::array<std::string_view, 7> kTopLevel{
      "fc_embedding.weight",
      "fc_hidden.weight",
      "pre_fc_norm_embedding.weight",
      "pre_fc_norm_hidden.weight",
      "hyper_connection_mixer.hc_norm.weight",
      "hyper_connection_mixer.input_mix_weight_down.weight",
      "hyper_connection_mixer.input_mix_weight_up.weight",
  };
  for (const std::string_view allowed : kTopLevel) {
    if (sub == allowed) {
      return true;
    }
  }
  std::uint64_t idx = 0;
  std::string_view rest;
  if (!parse_indexed_suffix(sub, "layers.", idx, rest)) {
    return false;
  }
  if (idx >= mtp_layers) {
    return false;
  }
  static constexpr std::array<std::string_view, 24> kLayerTensors{
      "attn_hyper_connection.hc_norm.weight",
      "attn_hyper_connection.input_mix_weight_down.weight",
      "attn_hyper_connection.input_mix_weight_up.weight",
      "attn_hyper_connection.block_inject_weight.weight",
      "mlp_hyper_connection.hc_norm.weight",
      "mlp_hyper_connection.input_mix_weight_down.weight",
      "mlp_hyper_connection.input_mix_weight_up.weight",
      "mlp_hyper_connection.block_inject_weight.weight",
      "self_attn.q_proj.weight",
      "self_attn.k_proj.weight",
      "self_attn.v_proj.weight",
      "self_attn.o_proj.weight",
      "self_attn.q_norm.weight",
      "self_attn.k_norm.weight",
      "self_attn.indexer.index_qk_proj.weight",
      "self_attn.indexer.q_layernorm.weight",
      "self_attn.indexer.k_layernorm.weight",
      "mlp.gate.weight",
      "mlp.experts.gate_up_proj",
      "mlp.experts.down_proj",
      "mlp.shared_expert.gate_proj.weight",
      "mlp.shared_expert.up_proj.weight",
      "mlp.shared_expert.down_proj.weight",
      "mlp.shared_expert_gate.weight",
  };
  for (const std::string_view allowed : kLayerTensors) {
    if (rest == allowed) {
      return true;
    }
  }
  return false;
}

bool is_known_gemma4_vision_tower_tensor(
    std::string_view name, std::optional<std::uint64_t> vision_layers) {
  static constexpr std::string_view kPrefix = "model.vision_tower.";
  if (!vision_layers.has_value() || *vision_layers == 0 ||
      !name.starts_with(kPrefix)) {
    return false;
  }
  const std::string_view sub = name.substr(kPrefix.size());
  static constexpr std::array<std::string_view, 4> kTopLevel{
      "patch_embedder.input_proj.weight",
      "patch_embedder.position_embedding_table",
      "std_bias",
      "std_scale",
  };
  for (const std::string_view allowed : kTopLevel) {
    if (sub == allowed) {
      return true;
    }
  }
  std::uint64_t idx = 0;
  std::string_view rest;
  if (!parse_indexed_suffix(sub, "encoder.layers.", idx, rest)) {
    return false;
  }
  if (idx >= *vision_layers) {
    return false;
  }
  static constexpr std::array<std::string_view, 13> kLayerTensors{
      "input_layernorm.weight",           "post_attention_layernorm.weight",
      "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
      "self_attn.q_proj.linear.weight",   "self_attn.k_proj.linear.weight",
      "self_attn.v_proj.linear.weight",   "self_attn.o_proj.linear.weight",
      "self_attn.q_norm.weight",          "self_attn.k_norm.weight",
      "mlp.gate_proj.linear.weight",      "mlp.up_proj.linear.weight",
      "mlp.down_proj.linear.weight",
  };
  for (const std::string_view allowed : kLayerTensors) {
    if (rest == allowed) {
      return true;
    }
  }
  return false;
}

bool is_known_gemma4_embed_vision_tensor(
    std::string_view name, std::optional<std::uint64_t> vision_layers) {
  if (!vision_layers.has_value() || *vision_layers == 0) {
    return false;
  }
  return name == "model.embed_vision.embedding_projection.weight";
}

std::optional<ComponentKind> classify_optional_tensor(
    const FamilyConfig& config, std::string_view name) {
  switch (config.family) {
    case Family::kQwen4Moe:
      if (is_known_qwen4_visual_tensor(name, config.qwen4_vision_depth)) {
        return ComponentKind::kVisionEncoder;
      }
      if (is_known_qwen4_mtp_tensor(name, config.qwen4_mtp_layers)) {
        return ComponentKind::kMultiTokenPrediction;
      }
      return std::nullopt;
    case Family::kGemma4:
      if (is_known_gemma4_vision_tower_tensor(name,
                                              config.gemma4_vision_layers)) {
        return ComponentKind::kVisionEncoder;
      }
      if (is_known_gemma4_embed_vision_tensor(name,
                                              config.gemma4_vision_layers)) {
        return ComponentKind::kMultimodalProjector;
      }
      return std::nullopt;
    case Family::kUnknown:
      return std::nullopt;
  }
  return std::nullopt;
}

bool is_omittable_optional_tensor(const FamilyConfig& config,
                                  const ModelSelection& selection,
                                  std::string_view name) {
  const auto opt_component = classify_optional_tensor(config, name);
  if (!opt_component.has_value()) {
    return false;
  }
  return std::find(selection.extra_components.begin(),
                   selection.extra_components.end(),
                   *opt_component) == selection.extra_components.end();
}

std::string format_selection_suffix(const ModelSelection& selection) {
  std::string out = "#components=";
  switch (selection.entry_point) {
    case EntryPoint::kTextGeneration:
      out += "text_generation";
      break;
  }
  std::set<ComponentKind> sorted_extras(selection.extra_components.begin(),
                                        selection.extra_components.end());
  for (const ComponentKind kind : sorted_extras) {
    out.push_back('+');
    out.append(component_kind_tag(kind));
  }
  return out;
}

Result<std::optional<ModelSelection>> parse_selection_suffix(
    std::string_view selection, Stage stage) {
  static constexpr std::string_view kMarker = "#components=";
  const std::size_t pos = selection.find(kMarker);
  if (pos == std::string_view::npos) {
    return std::optional<ModelSelection>{};
  }
  const std::string_view spec = selection.substr(pos + kMarker.size());
  if (spec.empty()) {
    return internal::fail(stage, ErrorCode::kInconsistent,
                          "empty component selection suffix in manifest");
  }
  ModelSelection parsed;
  bool first = true;
  std::size_t start = 0;
  while (start <= spec.size()) {
    const std::size_t plus = spec.find('+', start);
    const std::string_view token = (plus == std::string_view::npos)
                                       ? spec.substr(start)
                                       : spec.substr(start, plus - start);
    if (token.empty()) {
      return internal::fail(stage, ErrorCode::kInconsistent,
                            "malformed component selection suffix in manifest");
    }
    if (first) {
      if (token != "text_generation") {
        return internal::fail(stage, ErrorCode::kInconsistent,
                              "unknown entry point '" + std::string(token) +
                                  "' in component selection suffix");
      }
      parsed.entry_point = EntryPoint::kTextGeneration;
      first = false;
    } else {
      const auto kind = parse_component_tag(token);
      if (!kind.has_value()) {
        return internal::fail(stage, ErrorCode::kInconsistent,
                              "unknown component '" + std::string(token) +
                                  "' in component selection suffix");
      }
      parsed.extra_components.push_back(*kind);
    }
    if (plus == std::string_view::npos) {
      break;
    }
    start = plus + 1;
  }
  return std::optional<ModelSelection>{std::move(parsed)};
}

}  // namespace metallm::models::components
