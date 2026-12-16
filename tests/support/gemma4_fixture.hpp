#ifndef METALLM_TESTS_SUPPORT_GEMMA4_FIXTURE_HPP_
#define METALLM_TESTS_SUPPORT_GEMMA4_FIXTURE_HPP_

// Test-only generators for schema-faithful reduced Gemma 4 MoE Safetensors
// packages and lease-free full 30-layer schedule ArtifactDescriptions.
//
// Pinned upstream provenance:
//  - google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
//  - huggingface/transformers@74b176d73f676e79b6b80fd240b16543898e43af

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/qwen4_fixture.hpp"

namespace metallm::testing {

struct Gemma4Shape {
  std::vector<std::string> layer_types = {
      "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "full_attention"};
  std::uint32_t hidden = 8;
  std::uint32_t vocab_size = 128;
  std::uint32_t context = 128;
  std::uint32_t query_heads = 2;
  std::uint32_t sliding_kv_heads = 2;
  std::uint32_t sliding_head_dim = 4;
  std::uint32_t sliding_window = 8;
  std::uint32_t global_kv_heads = 1;
  std::uint32_t global_head_dim = 8;
  bool attention_k_eq_v = true;
  double full_partial_rotary_factor = 0.5;
  double final_logit_softcapping = 30.0;

  std::uint32_t dense_intermediate = 8;
  bool enable_moe_block = true;
  std::uint32_t num_experts = 4;
  std::uint32_t active_experts = 2;
  std::uint32_t moe_intermediate = 4;
  bool tie_word_embeddings = true;

  bool include_vision = true;
  std::uint32_t vision_layers = 1;
  bool include_generation_config = true;
  bool include_root_eos = true;
  bool include_tokenizer_payload = true;

  // Mutations for strict rejection tests.
  std::set<std::string> omit;
  std::string extra_tensor;
  std::string reshape;
  std::string hidden_activation = "gelu_pytorch_tanh";
  bool force_v_proj_on_full = false;
};

inline std::vector<TypedTensorSpec> gemma4_tensors(const Gemma4Shape& s) {
  std::vector<TypedTensorSpec> out;
  const auto f32 = [&](std::string name, std::vector<std::uint64_t> shape) {
    out.push_back({std::move(name), "F32", Encoding::kF32, std::move(shape)});
  };

  f32("model.language_model.embed_tokens.weight", {s.vocab_size, s.hidden});
  f32("model.language_model.norm.weight", {s.hidden});
  if (!s.tie_word_embeddings) {
    f32("lm_head.weight", {s.vocab_size, s.hidden});
  }

  for (std::uint32_t l = 0; l < s.layer_types.size(); ++l) {
    const bool is_full = s.layer_types[l] == "full_attention";
    const std::uint64_t kv_heads =
        is_full ? s.global_kv_heads : s.sliding_kv_heads;
    const std::uint64_t hd = is_full ? s.global_head_dim : s.sliding_head_dim;
    const std::uint64_t q_dim = std::uint64_t{s.query_heads} * hd;
    const std::uint64_t kv_dim = kv_heads * hd;
    const std::string lp =
        "model.language_model.layers." + std::to_string(l) + ".";

    f32(lp + "input_layernorm.weight", {s.hidden});
    f32(lp + "post_attention_layernorm.weight", {s.hidden});
    f32(lp + "self_attn.q_proj.weight", {q_dim, s.hidden});
    f32(lp + "self_attn.k_proj.weight", {kv_dim, s.hidden});
    if (!is_full || !s.attention_k_eq_v || s.force_v_proj_on_full) {
      f32(lp + "self_attn.v_proj.weight", {kv_dim, s.hidden});
    }
    f32(lp + "self_attn.o_proj.weight", {s.hidden, q_dim});
    f32(lp + "self_attn.q_norm.weight", {hd});
    f32(lp + "self_attn.k_norm.weight", {hd});

    f32(lp + "pre_feedforward_layernorm.weight", {s.hidden});
    f32(lp + "mlp.gate_proj.weight", {s.dense_intermediate, s.hidden});
    f32(lp + "mlp.up_proj.weight", {s.dense_intermediate, s.hidden});
    f32(lp + "mlp.down_proj.weight", {s.hidden, s.dense_intermediate});
    if (s.enable_moe_block) {
      f32(lp + "post_feedforward_layernorm_1.weight", {s.hidden});
      f32(lp + "pre_feedforward_layernorm_2.weight", {s.hidden});
      f32(lp + "router.proj.weight", {s.num_experts, s.hidden});
      f32(lp + "router.scale", {s.hidden});
      f32(lp + "router.per_expert_scale", {s.num_experts});
      f32(lp + "experts.gate_up_proj",
          {s.num_experts, 2ULL * s.moe_intermediate, s.hidden});
      f32(lp + "experts.down_proj",
          {s.num_experts, s.hidden, s.moe_intermediate});
      f32(lp + "post_feedforward_layernorm_2.weight", {s.hidden});
    }
    f32(lp + "post_feedforward_layernorm.weight", {s.hidden});
    f32(lp + "layer_scalar", {1});
  }

  if (s.include_vision) {
    f32("model.vision_tower.patch_embedder.input_proj.weight", {4, 4});
    f32("model.vision_tower.patch_embedder.position_embedding_table",
        {2, 4, 4});
    f32("model.vision_tower.std_bias", {4});
    f32("model.vision_tower.std_scale", {4});
    for (std::uint32_t v = 0; v < s.vision_layers; ++v) {
      const std::string vp =
          "model.vision_tower.encoder.layers." + std::to_string(v) + ".";
      f32(vp + "input_layernorm.weight", {4});
      f32(vp + "post_attention_layernorm.weight", {4});
      f32(vp + "pre_feedforward_layernorm.weight", {4});
      f32(vp + "post_feedforward_layernorm.weight", {4});
      f32(vp + "self_attn.q_proj.linear.weight", {4, 4});
      f32(vp + "self_attn.k_proj.linear.weight", {4, 4});
      f32(vp + "self_attn.v_proj.linear.weight", {4, 4});
      f32(vp + "self_attn.o_proj.linear.weight", {4, 4});
      f32(vp + "self_attn.q_norm.weight", {2});
      f32(vp + "self_attn.k_norm.weight", {2});
      f32(vp + "mlp.gate_proj.linear.weight", {8, 4});
      f32(vp + "mlp.up_proj.linear.weight", {8, 4});
      f32(vp + "mlp.down_proj.linear.weight", {4, 8});
    }
    f32("model.embed_vision.embedding_projection.weight", {s.hidden, 4});
  }

  std::vector<TypedTensorSpec> kept;
  for (auto& t : out) {
    if (s.omit.contains(t.name)) {
      continue;
    }
    if (t.name == s.reshape) {
      t.shape.back() += 1;
    }
    kept.push_back(std::move(t));
  }
  if (!s.extra_tensor.empty()) {
    kept.push_back({s.extra_tensor, "F32", Encoding::kF32, {s.hidden}});
  }
  return kept;
}

inline std::string gemma4_config_json(const Gemma4Shape& s) {
  std::string lt = "[";
  for (std::size_t i = 0; i < s.layer_types.size(); ++i) {
    if (i > 0) {
      lt.push_back(',');
    }
    lt.append("\"" + s.layer_types[i] + "\"");
  }
  lt.push_back(']');

  const std::string root_eos =
      s.include_root_eos ? "\"eos_token_id\":[1,106]," : "";
  return "{\"architectures\":[\"Gemma4ForConditionalGeneration\"],"
         "\"model_type\":\"gemma4\"," +
         root_eos + "\"tie_word_embeddings\":" +
         (s.tie_word_embeddings ? "true" : "false") +
         ",\"vision_config\":{\"num_hidden_layers\":" +
         std::to_string(s.vision_layers) +
         "},\"text_config\":{"
         "\"model_type\":\"gemma4_text\","
         "\"hidden_size\":" +
         std::to_string(s.hidden) +
         ",\"num_hidden_layers\":" + std::to_string(s.layer_types.size()) +
         ",\"vocab_size\":" + std::to_string(s.vocab_size) +
         ",\"max_position_embeddings\":" + std::to_string(s.context) +
         ",\"rms_norm_eps\":1e-06,\"hidden_activation\":\"" +
         s.hidden_activation +
         "\",\"attention_bias\":false,\"bos_token_id\":2,\"eos_token_id\":1,"
         "\"pad_token_id\":0,"
         "\"num_attention_heads\":" +
         std::to_string(s.query_heads) +
         ",\"num_key_value_heads\":" + std::to_string(s.sliding_kv_heads) +
         ",\"head_dim\":" + std::to_string(s.sliding_head_dim) +
         ",\"sliding_window\":" + std::to_string(s.sliding_window) +
         ",\"num_global_key_value_heads\":" +
         std::to_string(s.global_kv_heads) +
         ",\"global_head_dim\":" + std::to_string(s.global_head_dim) +
         ",\"attention_k_eq_v\":" + (s.attention_k_eq_v ? "true" : "false") +
         ",\"num_kv_shared_layers\":0,\"hidden_size_per_layer_input\":0,"
         "\"use_double_wide_mlp\":false,"
         "\"final_logit_softcapping\":" +
         std::to_string(s.final_logit_softcapping) +
         ",\"intermediate_size\":" + std::to_string(s.dense_intermediate) +
         ",\"enable_moe_block\":" + (s.enable_moe_block ? "true" : "false") +
         ",\"num_experts\":" + std::to_string(s.num_experts) +
         ",\"top_k_experts\":" + std::to_string(s.active_experts) +
         ",\"moe_intermediate_size\":" + std::to_string(s.moe_intermediate) +
         ",\"layer_types\":" + lt +
         ",\"rope_parameters\":{"
         "\"sliding_attention\":{\"rope_theta\":10000,\"rope_type\":"
         "\"default\"},"
         "\"full_attention\":{\"rope_theta\":1000000,"
         "\"rope_type\":\"proportional\",\"partial_rotary_factor\":" +
         std::to_string(s.full_partial_rotary_factor) + "}}}}";
}

inline std::vector<InMemoryFile> gemma4_safetensors(const Gemma4Shape& s) {
  auto all = gemma4_tensors(s);
  const std::size_t split = all.size() / 2;
  std::vector<TypedTensorSpec> shard1(
      all.begin(), all.begin() + static_cast<std::ptrdiff_t>(split));
  std::vector<TypedTensorSpec> shard2(
      all.begin() + static_cast<std::ptrdiff_t>(split), all.end());

  std::string index = "{\"metadata\":{\"total_size\":1},\"weight_map\":{";
  bool first = true;
  const auto add_map = [&](const std::vector<TypedTensorSpec>& specs,
                           std::string_view fname) {
    for (const auto& t : specs) {
      if (!first) {
        index.push_back(',');
      }
      index.append("\"" + t.name + "\":\"" + std::string(fname) + "\"");
      first = false;
    }
  };
  add_map(shard1, "model-00001-of-00002.safetensors");
  add_map(shard2, "model-00002-of-00002.safetensors");
  index.append("}}");

  std::vector<InMemoryFile> files;
  files.push_back({"config.json", to_bytes(gemma4_config_json(s))});
  if (s.include_generation_config) {
    files.push_back({"generation_config.json",
                     to_bytes("{\"bos_token_id\":2,\"eos_token_id\":[1,106,50],"
                              "\"pad_token_id\":0}")});
  }
  if (s.include_tokenizer_payload) {
    files.push_back({"tokenizer.json", to_bytes("{}")});
  }
  files.push_back({"tokenizer_config.json",
                   to_bytes("{\"tokenizer_class\":\"GemmaTokenizer\"}")});
  files.push_back({"chat_template.jinja", to_bytes("{{ messages }}")});
  files.push_back({"processor_config.json",
                   to_bytes("{\"processor_class\":\"Gemma4Processor\"}")});
  files.push_back({"model.safetensors.index.json", to_bytes(index)});
  files.push_back(
      {"model-00001-of-00002.safetensors", build_safetensors_shard(shard1)});
  files.push_back(
      {"model-00002-of-00002.safetensors", build_safetensors_shard(shard2)});
  return files;
}

// Builds a lease-free ArtifactDescription exercising the full real 30-layer
// Gemma 4 26B-A4B-it schedule (5 x [5 sliding, 1 full], 27 vision layers,
// embed_vision) without allocating full-size weight payloads.
inline models::ArtifactDescription gemma4_full_schedule_description() {
  Gemma4Shape s;
  s.layer_types.clear();
  for (int g = 0; g < 5; ++g) {
    for (int k = 0; k < 5; ++k) {
      s.layer_types.emplace_back("sliding_attention");
    }
    s.layer_types.emplace_back("full_attention");
  }
  s.sliding_window = 1024;
  s.vision_layers = 27;

  models::ArtifactDescription desc;
  desc.format = models::ContainerFormat::kSafetensors;
  desc.manifest.id.hex = std::string(64, 'g');
  const auto add_file = [&](std::string path, models::FileRole role,
                            std::uint64_t length) {
    desc.manifest.files.push_back(
        models::ManifestFile{.path = std::move(path),
                             .role = role,
                             .source = 0,
                             .length = length,
                             .content_digest = {},
                             .source_digest = std::nullopt,
                             .validator = std::nullopt});
  };
  add_file("config.json", models::FileRole::kConfig, 1);
  add_file("generation_config.json", models::FileRole::kGenerationConfig, 1);
  add_file("tokenizer_config.json", models::FileRole::kTokenizer, 1);
  add_file("tokenizer.json", models::FileRole::kTokenizer, 1);
  add_file("chat_template.jinja", models::FileRole::kPromptTemplate, 1);
  add_file("model-00001-of-00001.safetensors", models::FileRole::kWeights,
           1ULL << 40);

  const auto add_meta = [&](std::uint32_t fi, std::string_view path,
                            std::string_view key, models::MetadataValue val) {
    desc.metadata.push_back(models::MetadataEntry{
        .key = std::string(path) + ":" + std::string(key),
        .value = std::move(val),
        .origin = models::MetadataEntry::Origin::kJsonAsset,
        .file_index = fi});
  };
  const auto str_v = [](std::string v) {
    return models::MetadataValue{.value = std::move(v)};
  };
  const auto u64_v = [](std::uint64_t v) {
    return models::MetadataValue{.value = v};
  };
  const auto f64_v = [](double v) { return models::MetadataValue{.value = v}; };
  const auto bool_v = [](bool v) { return models::MetadataValue{.value = v}; };

  add_meta(0, "config.json", "architectures",
           {.value = models::MetadataValue::Array{
                str_v("Gemma4ForConditionalGeneration")}});
  add_meta(0, "config.json", "tie_word_embeddings", bool_v(true));
  add_meta(0, "config.json", "eos_token_id",
           {.value = models::MetadataValue::Array{u64_v(1), u64_v(106)}});
  add_meta(0, "config.json", "vision_config.num_hidden_layers", u64_v(27));
  add_meta(0, "config.json", "text_config.hidden_size", u64_v(s.hidden));
  add_meta(0, "config.json", "text_config.num_hidden_layers", u64_v(30));
  add_meta(0, "config.json", "text_config.vocab_size", u64_v(s.vocab_size));
  add_meta(0, "config.json", "text_config.max_position_embeddings",
           u64_v(262144));
  add_meta(0, "config.json", "text_config.rms_norm_eps", f64_v(1e-6));
  add_meta(0, "config.json", "text_config.hidden_activation",
           str_v("gelu_pytorch_tanh"));
  add_meta(0, "config.json", "text_config.num_attention_heads",
           u64_v(s.query_heads));
  add_meta(0, "config.json", "text_config.num_key_value_heads",
           u64_v(s.sliding_kv_heads));
  add_meta(0, "config.json", "text_config.head_dim", u64_v(s.sliding_head_dim));
  add_meta(0, "config.json", "text_config.sliding_window", u64_v(1024));
  add_meta(0, "config.json", "text_config.num_global_key_value_heads",
           u64_v(s.global_kv_heads));
  add_meta(0, "config.json", "text_config.global_head_dim",
           u64_v(s.global_head_dim));
  add_meta(0, "config.json", "text_config.attention_k_eq_v", bool_v(true));
  add_meta(0, "config.json", "text_config.final_logit_softcapping",
           f64_v(30.0));
  add_meta(0, "config.json", "text_config.intermediate_size",
           u64_v(s.dense_intermediate));
  add_meta(0, "config.json", "text_config.enable_moe_block", bool_v(true));
  add_meta(0, "config.json", "text_config.num_experts", u64_v(s.num_experts));
  add_meta(0, "config.json", "text_config.top_k_experts",
           u64_v(s.active_experts));
  add_meta(0, "config.json", "text_config.moe_intermediate_size",
           u64_v(s.moe_intermediate));
  add_meta(0, "config.json", "text_config.eos_token_id", u64_v(1));
  models::MetadataValue::Array lt_arr;
  for (const auto& t : s.layer_types) {
    lt_arr.push_back(str_v(t));
  }
  add_meta(0, "config.json", "text_config.layer_types", {.value = lt_arr});
  add_meta(0, "config.json",
           "text_config.rope_parameters.sliding_attention.rope_theta",
           f64_v(10000.0));
  add_meta(0, "config.json",
           "text_config.rope_parameters.sliding_attention.rope_type",
           str_v("default"));
  add_meta(0, "config.json",
           "text_config.rope_parameters.full_attention.rope_theta",
           f64_v(1000000.0));
  add_meta(0, "config.json",
           "text_config.rope_parameters.full_attention.rope_type",
           str_v("proportional"));
  add_meta(0, "config.json",
           "text_config.rope_parameters.full_attention.partial_rotary_factor",
           f64_v(0.5));
  add_meta(
      1, "generation_config.json", "eos_token_id",
      {.value = models::MetadataValue::Array{u64_v(1), u64_v(106), u64_v(50)}});
  add_meta(2, "tokenizer_config.json", "tokenizer_class",
           str_v("GemmaTokenizer"));

  models::TensorSet set;
  set.storages.push_back(StorageRange{.file_index = 5,
                                      .offset = 0,
                                      .length = 1ULL << 39,
                                      .form = StorageRange::Form::kRaw,
                                      .varint_element_bytes = 0});
  std::uint64_t off = 0;
  for (const auto& t : gemma4_tensors(s)) {
    std::uint64_t elems = 1;
    for (const std::uint64_t d : t.shape) {
      elems *= d;
    }
    const std::uint64_t bytes = elems * 4ULL;
    set.tensors.push_back(
        TensorDescriptor{.name = t.name,
                         .encoding = t.encoding,
                         .order = DimensionOrder::kOutermostFirst,
                         .byte_order = ByteOrder::kLittle,
                         .dims = t.shape,
                         .strides = {},
                         .storage = 0,
                         .byte_offset = off,
                         .byte_extent = bytes});
    off += bytes;
  }
  desc.tensors = std::move(set);
  return desc;
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_GEMMA4_FIXTURE_HPP_
