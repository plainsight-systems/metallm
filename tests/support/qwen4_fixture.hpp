#ifndef METALLM_TESTS_SUPPORT_QWEN4_FIXTURE_HPP_
#define METALLM_TESTS_SUPPORT_QWEN4_FIXTURE_HPP_

// Test-only generators for schema-faithful reduced Qwen4 MoE Safetensors
// packages and lease-free full 40-layer schedule ArtifactDescriptions.
//
// Pinned upstream provenance:
//  - Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8
//  - huggingface/transformers@74b176d73f676e79b6b80fd240b16543898e43af
//
// Every tensor name and config field matches the real checkpoint schema;
// dimensions are scaled down for fast deterministic unit tests.

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"

namespace metallm::testing {

struct Qwen4Shape {
  std::vector<std::string> layer_types = {"linear_attention",
                                          "linear_attention",
                                          "linear_attention", "full_attention"};
  std::uint32_t hidden = 8;
  std::uint32_t vocab_size = 16;
  std::uint32_t context = 128;
  std::uint32_t hc_count = 4;
  std::uint32_t hc_lowrank = 4;

  // Indexed attention (QSA).
  std::uint32_t query_heads = 2;
  std::uint32_t key_value_heads = 1;
  std::uint32_t head_dim = 24;  // 24 * 0.25 = 6 rotary dims, mrope [1,1,1].
  double partial_rotary_factor = 0.25;
  std::vector<std::uint32_t> mrope_section = {1, 1, 1};
  std::uint32_t indexer_n_heads = 2;
  std::uint32_t indexer_kv_heads = 1;
  std::uint32_t indexer_head_dim = 8;  // Must be >= rotary_dim (6).
  std::uint32_t indexer_compress_ratio = 4;
  std::uint32_t indexer_budget = 16;

  // Linear attention (Gated DeltaNet).
  std::uint32_t linear_key_heads = 2;
  std::uint32_t linear_key_head_dim = 4;
  std::uint32_t linear_value_heads = 4;
  std::uint32_t linear_value_head_dim = 4;
  std::uint32_t linear_conv_kernel_dim = 4;

  // MoE + shared expert.
  std::uint32_t num_experts = 4;
  std::uint32_t active_experts = 2;
  std::uint32_t moe_intermediate = 4;
  std::uint32_t shared_intermediate = 4;
  bool omit_norm_topk_prob = true;  // Real checkpoint omits it (default true).

  // PLE / n-gram (1-indexed layer IDs).
  std::vector<std::uint32_t> ple_layer_ids = {2};
  std::uint32_t ple_conv_kernel_size = 4;
  std::uint32_t ngram_size = 3;
  std::uint32_t heads_per_ngram = 2;  // ngram_heads = (3 - 1) * 2 = 4.
  std::uint32_t ple_embed_dim = 8;    // Defaults to hidden_size when omitted.
  bool omit_ple_embed_dim = false;
  std::uint32_t split_ngram_parts = 2;
  std::uint32_t ngram_shard_rows = 8;
  std::uint32_t text_eos_token_id = 10;

  // Optional unselected components.
  bool include_visual = true;
  std::uint32_t vision_depth = 1;
  bool include_mtp = true;
  std::uint32_t mtp_layers = 1;

  // Tokenizer & generation options.
  bool include_generation_config = true;
  bool include_tiktoken = true;
  bool include_compat_tokenizer = true;
  bool include_tokenizer_config = true;

  // Mutations for strict rejection tests.
  std::set<std::string> omit;
  std::string extra_tensor;
  std::string reshape;
  std::string hidden_act = "silu";
};

struct TypedTensorSpec {
  std::string name;
  std::string dtype;  // "F32" or "I64".
  Encoding encoding;
  std::vector<std::uint64_t> shape;
};

inline std::vector<TypedTensorSpec> qwen4_tensors(const Qwen4Shape& s) {
  const std::uint64_t hc_hidden = std::uint64_t{s.hc_count} * s.hidden;
  const std::uint64_t q_dim = std::uint64_t{s.query_heads} * s.head_dim;
  const std::uint64_t kv_dim = std::uint64_t{s.key_value_heads} * s.head_dim;
  const std::uint64_t idx_qk_dim =
      (std::uint64_t{s.indexer_n_heads} + s.indexer_kv_heads) *
      s.indexer_head_dim;
  const std::uint64_t key_dim =
      std::uint64_t{s.linear_key_heads} * s.linear_key_head_dim;
  const std::uint64_t val_dim =
      std::uint64_t{s.linear_value_heads} * s.linear_value_head_dim;
  const std::uint64_t conv_dim = 2 * key_dim + val_dim;
  const std::uint64_t effective_ple_embed =
      s.omit_ple_embed_dim ? s.hidden : s.ple_embed_dim;
  const std::uint64_t ngram_num_heads =
      std::uint64_t{s.ngram_size - 1} * s.heads_per_ngram;
  const std::uint64_t ngram_head_dim =
      ngram_num_heads > 0 ? effective_ple_embed / ngram_num_heads : 0;

  std::set<std::uint32_t> ple_zero;
  for (const std::uint32_t id : s.ple_layer_ids) {
    if (id > 0) {
      ple_zero.insert(id - 1);
    }
  }

  std::vector<TypedTensorSpec> out;
  const auto f32 = [&](std::string name, std::vector<std::uint64_t> shape) {
    out.push_back({std::move(name), "F32", Encoding::kF32, std::move(shape)});
  };
  const auto i64 = [&](std::string name, std::vector<std::uint64_t> shape) {
    out.push_back({std::move(name), "I64", Encoding::kI64, std::move(shape)});
  };

  f32("model.language_model.embed_tokens.weight", {s.vocab_size, s.hidden});
  f32("model.language_model.hyper_connection_mixer.hc_norm.weight",
      {hc_hidden});
  f32("model.language_model.hyper_connection_mixer.input_mix_weight_down."
      "weight",
      {s.hc_lowrank, hc_hidden});
  f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
      {hc_hidden, s.hc_lowrank});
  f32("lm_head.weight", {s.vocab_size, s.hidden});

  for (std::uint32_t l = 0; l < s.layer_types.size(); ++l) {
    const std::string lp =
        "model.language_model.layers." + std::to_string(l) + ".";
    for (const char* hc : {"attn_hyper_connection", "mlp_hyper_connection"}) {
      const std::string hp = lp + hc + ".";
      f32(hp + "hc_norm.weight", {hc_hidden});
      f32(hp + "input_mix_weight_down.weight", {s.hc_lowrank, hc_hidden});
      f32(hp + "input_mix_weight_up.weight", {hc_hidden, s.hc_lowrank});
      f32(hp + "block_inject_weight.weight", {s.hc_count, hc_hidden});
    }
    if (s.layer_types[l] == "linear_attention") {
      f32(lp + "linear_attn.in_proj_qkv.weight", {conv_dim, s.hidden});
      f32(lp + "linear_attn.in_proj_z.weight", {val_dim, s.hidden});
      f32(lp + "linear_attn.in_proj_a.weight",
          {s.linear_value_heads, s.hidden});
      f32(lp + "linear_attn.in_proj_b.weight",
          {s.linear_value_heads, s.hidden});
      f32(lp + "linear_attn.conv1d.weight",
          {conv_dim, 1, s.linear_conv_kernel_dim});
      f32(lp + "linear_attn.A_log", {s.linear_value_heads});
      f32(lp + "linear_attn.dt_bias", {s.linear_value_heads});
      f32(lp + "linear_attn.norm.weight", {s.linear_value_head_dim});
      f32(lp + "linear_attn.out_proj.weight", {s.hidden, val_dim});
    } else {
      f32(lp + "self_attn.q_proj.weight", {2 * q_dim, s.hidden});
      f32(lp + "self_attn.k_proj.weight", {kv_dim, s.hidden});
      f32(lp + "self_attn.v_proj.weight", {kv_dim, s.hidden});
      f32(lp + "self_attn.o_proj.weight", {s.hidden, q_dim});
      f32(lp + "self_attn.q_norm.weight", {s.head_dim});
      f32(lp + "self_attn.k_norm.weight", {s.head_dim});
      f32(lp + "self_attn.indexer.index_qk_proj.weight",
          {idx_qk_dim, s.hidden});
      f32(lp + "self_attn.indexer.q_layernorm.weight", {s.indexer_head_dim});
      f32(lp + "self_attn.indexer.k_layernorm.weight", {s.indexer_head_dim});
    }
    f32(lp + "mlp.gate.weight", {s.num_experts, s.hidden});
    f32(lp + "mlp.experts.gate_up_proj",
        {s.num_experts, 2ULL * s.moe_intermediate, s.hidden});
    f32(lp + "mlp.experts.down_proj",
        {s.num_experts, s.hidden, s.moe_intermediate});
    f32(lp + "mlp.shared_expert.gate_proj.weight",
        {s.shared_intermediate, s.hidden});
    f32(lp + "mlp.shared_expert.up_proj.weight",
        {s.shared_intermediate, s.hidden});
    f32(lp + "mlp.shared_expert.down_proj.weight",
        {s.hidden, s.shared_intermediate});
    f32(lp + "mlp.shared_expert_gate.weight", {1, s.hidden});

    if (ple_zero.contains(l)) {
      f32(lp + "ple.key_proj.weight", {hc_hidden, s.hidden});
      f32(lp + "ple.value_proj.weight", {s.hidden, effective_ple_embed});
      f32(lp + "ple.norm_key.weight", {hc_hidden});
      f32(lp + "ple.norm_query.weight", {hc_hidden});
      f32(lp + "ple.norm_conv.weight", {hc_hidden});
      f32(lp + "ple.conv1d.weight", {hc_hidden, 1, s.ple_conv_kernel_size});
      i64(lp + "ple.ple_embedding.layer_multipliers", {s.ngram_size});
      i64(lp + "ple.ple_embedding.ngram_heads_offsets", {ngram_num_heads});
      i64(lp + "ple.ple_embedding.ngram_heads_vocab_sizes", {ngram_num_heads});
      for (std::uint32_t sh = 0; sh < s.split_ngram_parts; ++sh) {
        f32(lp + "ple.ple_embedding.ngram_embedding.shard_" +
                std::to_string(sh) + ".weight",
            {s.ngram_shard_rows, ngram_head_dim});
      }
    }
  }

  if (s.include_visual) {
    f32("model.visual.patch_embed.proj.weight", {4, 3, 2, 2, 2});
    f32("model.visual.patch_embed.proj.bias", {4});
    f32("model.visual.pos_embed.weight", {4, 4});
    f32("model.visual.merger.norm.weight", {4});
    f32("model.visual.merger.norm.bias", {4});
    f32("model.visual.merger.linear_fc1.weight", {4, 4});
    f32("model.visual.merger.linear_fc1.bias", {4});
    f32("model.visual.merger.linear_fc2.weight", {s.hidden, 4});
    f32("model.visual.merger.linear_fc2.bias", {s.hidden});
    for (std::uint32_t b = 0; b < s.vision_depth; ++b) {
      const std::string bp = "model.visual.blocks." + std::to_string(b) + ".";
      f32(bp + "norm1.weight", {4});
      f32(bp + "norm1.bias", {4});
      f32(bp + "norm2.weight", {4});
      f32(bp + "norm2.bias", {4});
      f32(bp + "attn.qkv.weight", {12, 4});
      f32(bp + "attn.qkv.bias", {12});
      f32(bp + "attn.proj.weight", {4, 4});
      f32(bp + "attn.proj.bias", {4});
      f32(bp + "mlp.linear_fc1.weight", {8, 4});
      f32(bp + "mlp.linear_fc1.bias", {8});
      f32(bp + "mlp.linear_fc2.weight", {4, 8});
      f32(bp + "mlp.linear_fc2.bias", {4});
    }
  }

  if (s.include_mtp) {
    f32("mtp.fc_embedding.weight", {s.hidden, s.hidden});
    f32("mtp.fc_hidden.weight", {s.hidden, hc_hidden});
    f32("mtp.pre_fc_norm_embedding.weight", {s.hidden});
    f32("mtp.pre_fc_norm_hidden.weight", {hc_hidden});
    f32("mtp.hyper_connection_mixer.hc_norm.weight", {hc_hidden});
    f32("mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        {s.hc_lowrank, hc_hidden});
    f32("mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        {hc_hidden, s.hc_lowrank});
    for (std::uint32_t m = 0; m < s.mtp_layers; ++m) {
      const std::string mp = "mtp.layers." + std::to_string(m) + ".";
      f32(mp + "self_attn.q_proj.weight", {2 * q_dim, s.hidden});
      f32(mp + "mlp.gate.weight", {s.num_experts, s.hidden});
    }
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

inline std::vector<std::byte> build_safetensors_shard(
    const std::vector<TypedTensorSpec>& specs) {
  std::string header = "{";
  Bytes data;
  bool first = true;
  for (const auto& t : specs) {
    const std::uint64_t begin = data.size();
    std::uint64_t elems = 1;
    for (const std::uint64_t d : t.shape) {
      elems *= d;
    }
    if (t.encoding == Encoding::kI64) {
      for (std::uint64_t i = 0; i < elems; ++i) {
        data.put(static_cast<std::int64_t>(i + 1));
      }
    } else {
      for (std::uint64_t i = 0; i < elems; ++i) {
        data.put(static_cast<float>(i % 7) * 0.25F);
      }
    }
    std::string shape;
    for (std::size_t i = 0; i < t.shape.size(); ++i) {
      if (i > 0) {
        shape.push_back(',');
      }
      shape.append(std::to_string(t.shape[i]));
    }
    if (!first) {
      header.push_back(',');
    }
    header.append("\"");
    header.append(t.name);
    header.append("\":{\"dtype\":\"");
    header.append(t.dtype);
    header.append("\",\"shape\":[");
    header.append(shape);
    header.append("],\"data_offsets\":[");
    header.append(std::to_string(begin));
    header.append(",");
    header.append(std::to_string(data.size()));
    header.append("]}");
    first = false;
  }
  header.push_back('}');
  while (header.size() % 8 != 0) {
    header.push_back(' ');
  }
  Bytes file;
  file.put(static_cast<std::uint64_t>(header.size()))
      .raw(header)
      .raw(data.data());
  return file.take();
}

inline std::string qwen4_config_json(const Qwen4Shape& s) {
  std::string lt = "[";
  for (std::size_t i = 0; i < s.layer_types.size(); ++i) {
    if (i > 0) {
      lt.push_back(',');
    }
    lt.append("\"" + s.layer_types[i] + "\"");
  }
  lt.push_back(']');

  std::string ple = "[";
  for (std::size_t i = 0; i < s.ple_layer_ids.size(); ++i) {
    if (i > 0) {
      ple.push_back(',');
    }
    ple.append(std::to_string(s.ple_layer_ids[i]));
  }
  ple.push_back(']');

  std::string mrope = "[";
  for (std::size_t i = 0; i < s.mrope_section.size(); ++i) {
    if (i > 0) {
      mrope.push_back(',');
    }
    mrope.append(std::to_string(s.mrope_section[i]));
  }
  mrope.push_back(']');

  const std::uint64_t hc_hidden = std::uint64_t{s.hc_count} * s.hidden;
  const std::string norm_topk =
      s.omit_norm_topk_prob ? "" : ",\"norm_topk_prob\":true";
  const std::string ple_embed_json =
      s.omit_ple_embed_dim
          ? ""
          : ",\"ple_embed_dim\":" + std::to_string(s.ple_embed_dim);
  return "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
         "\"model_type\":\"qwen4_moe\","
         "\"tie_word_embeddings\":false,"
         "\"vision_config\":{\"depth\":" +
         std::to_string(s.vision_depth) +
         "},\"text_config\":{"
         "\"model_type\":\"qwen4_moe_text\","
         "\"hidden_size\":" +
         std::to_string(s.hidden) +
         ",\"num_hidden_layers\":" + std::to_string(s.layer_types.size()) +
         ",\"vocab_size\":" + std::to_string(s.vocab_size) +
         ",\"max_position_embeddings\":" + std::to_string(s.context) +
         ",\"rms_norm_eps\":1e-06,\"hidden_act\":\"" + s.hidden_act +
         "\",\"attention_bias\":false,\"eos_token_id\":" +
         std::to_string(s.text_eos_token_id) +
         ",\"hc_count\":" + std::to_string(s.hc_count) +
         ",\"hc_lowrank\":" + std::to_string(s.hc_lowrank) +
         ",\"hc_hidden_size\":" + std::to_string(hc_hidden) +
         ",\"layer_types\":" + lt +
         ",\"num_attention_heads\":" + std::to_string(s.query_heads) +
         ",\"num_key_value_heads\":" + std::to_string(s.key_value_heads) +
         ",\"head_dim\":" + std::to_string(s.head_dim) +
         ",\"indexer_n_heads\":" + std::to_string(s.indexer_n_heads) +
         ",\"indexer_kv_heads\":" + std::to_string(s.indexer_kv_heads) +
         ",\"indexer_head_dim\":" + std::to_string(s.indexer_head_dim) +
         ",\"indexer_compress_ratio\":" +
         std::to_string(s.indexer_compress_ratio) +
         ",\"indexer_budget\":" + std::to_string(s.indexer_budget) +
         ",\"rope_parameters\":{\"rope_theta\":10000000,"
         "\"partial_rotary_factor\":" +
         std::to_string(s.partial_rotary_factor) +
         ",\"mrope_interleaved\":true,\"mrope_section\":" + mrope +
         "},\"linear_num_key_heads\":" + std::to_string(s.linear_key_heads) +
         ",\"linear_key_head_dim\":" + std::to_string(s.linear_key_head_dim) +
         ",\"linear_num_value_heads\":" + std::to_string(s.linear_value_heads) +
         ",\"linear_value_head_dim\":" +
         std::to_string(s.linear_value_head_dim) +
         ",\"linear_conv_kernel_dim\":" +
         std::to_string(s.linear_conv_kernel_dim) +
         ",\"output_gate_type\":\"sigmoid\",\"mamba_ssm_dtype\":\"float32\","
         "\"num_experts\":" +
         std::to_string(s.num_experts) +
         ",\"num_experts_per_tok\":" + std::to_string(s.active_experts) +
         ",\"moe_intermediate_size\":" + std::to_string(s.moe_intermediate) +
         ",\"shared_expert_intermediate_size\":" +
         std::to_string(s.shared_intermediate) + norm_topk +
         ",\"ple_layer_ids\":" + ple +
         ",\"ple_conv_kernel_size\":" + std::to_string(s.ple_conv_kernel_size) +
         ",\"ngram_size\":" + std::to_string(s.ngram_size) +
         ",\"heads_per_ngram\":" + std::to_string(s.heads_per_ngram) +
         ple_embed_json +
         ",\"split_ngram_parts\":" + std::to_string(s.split_ngram_parts) +
         ",\"mtp_num_hidden_layers\":" + std::to_string(s.mtp_layers) +
         ",\"rope_scaling\":null}}";
}

// Sharded Safetensors package matching Qwen4's layout (shared shard between
// text/PLE and unselected visual/MTP + tiktoken + tokenizer-compat).
inline std::vector<InMemoryFile> qwen4_safetensors(const Qwen4Shape& s) {
  auto all = qwen4_tensors(s);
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
  files.push_back({"config.json", to_bytes(qwen4_config_json(s))});
  if (s.include_generation_config) {
    files.push_back({"generation_config.json",
                     to_bytes("{\"bos_token_id\":null,\"eos_token_id\":[12,10],"
                              "\"pad_token_id\":10}")});
  }
  if (s.include_tokenizer_config) {
    files.push_back({"tokenizer_config.json",
                     to_bytes("{\"tokenizer_class\":\"Qwen4Tokenizer\","
                              "\"auto_map\":{\"AutoTokenizer\":[\"tokenization_"
                              "qwen4.Qwen4Tokenizer\",null]}}")});
  }
  if (s.include_tiktoken) {
    files.push_back({"tiktoken.model", to_bytes("dummy-tiktoken")});
    files.push_back(
        {"tokenization_qwen4.py", to_bytes("# tokenizer script\n")});
    files.push_back({"encoding_qwen4.py", to_bytes("# encoding script\n")});
  }
  if (s.include_compat_tokenizer) {
    files.push_back({"tokenizer-compat/tokenizer.json", to_bytes("{}")});
    files.push_back({"tokenizer-compat/tokenizer_config.json",
                     to_bytes("{\"tokenizer_class\":\"Qwen2Tokenizer\"}")});
    files.push_back(
        {"tokenizer-compat/chat_template.jinja", to_bytes("{{ messages }}")});
  }
  files.push_back({"processor_config.json",
                   to_bytes("{\"processor_class\":\"Qwen3VLProcessor\"}")});
  files.push_back({"video_preprocessor_config.json", to_bytes("{\"fps\":2}")});
  files.push_back({"model.safetensors.index.json", to_bytes(index)});
  files.push_back(
      {"model-00001-of-00002.safetensors", build_safetensors_shard(shard1)});
  files.push_back(
      {"model-00002-of-00002.safetensors", build_safetensors_shard(shard2)});
  return files;
}

// Builds a lease-free ArtifactDescription exercising the full real 40-layer
// Qwen4-35B-A3B schedule (10 x [3 linear, 1 full], 128 PLE shards on layer 1,
// 27 vision blocks, 1 MTP layer) without allocating full-size weight payloads.
inline models::ArtifactDescription qwen4_full_schedule_description() {
  Qwen4Shape s;
  s.layer_types.clear();
  for (int g = 0; g < 10; ++g) {
    s.layer_types.emplace_back("linear_attention");
    s.layer_types.emplace_back("linear_attention");
    s.layer_types.emplace_back("linear_attention");
    s.layer_types.emplace_back("full_attention");
  }
  s.split_ngram_parts = 128;
  s.vision_depth = 27;
  s.mtp_layers = 1;
  s.ple_layer_ids = {2};
  s.text_eos_token_id = 248044;

  models::ArtifactDescription desc;
  desc.format = models::ContainerFormat::kSafetensors;
  desc.manifest.id.hex = std::string(64, '4');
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
  add_file("tiktoken.model", models::FileRole::kTokenizer, 1);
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
                str_v("Qwen4MoeForConditionalGeneration")}});
  add_meta(0, "config.json", "tie_word_embeddings", bool_v(false));
  add_meta(0, "config.json", "vision_config.depth", u64_v(27));
  add_meta(0, "config.json", "text_config.hidden_size", u64_v(s.hidden));
  add_meta(0, "config.json", "text_config.num_hidden_layers", u64_v(40));
  add_meta(0, "config.json", "text_config.vocab_size", u64_v(s.vocab_size));
  add_meta(0, "config.json", "text_config.max_position_embeddings",
           u64_v(262144));
  add_meta(0, "config.json", "text_config.rms_norm_eps", f64_v(1e-6));
  add_meta(0, "config.json", "text_config.hidden_act", str_v("silu"));
  add_meta(0, "config.json", "text_config.hc_count", u64_v(s.hc_count));
  add_meta(0, "config.json", "text_config.hc_lowrank", u64_v(s.hc_lowrank));
  add_meta(0, "config.json", "text_config.hc_hidden_size",
           u64_v(std::uint64_t{s.hc_count} * s.hidden));
  models::MetadataValue::Array lt_arr;
  for (const auto& t : s.layer_types) {
    lt_arr.push_back(str_v(t));
  }
  add_meta(0, "config.json", "text_config.layer_types", {.value = lt_arr});
  add_meta(0, "config.json", "text_config.num_attention_heads",
           u64_v(s.query_heads));
  add_meta(0, "config.json", "text_config.num_key_value_heads",
           u64_v(s.key_value_heads));
  add_meta(0, "config.json", "text_config.head_dim", u64_v(s.head_dim));
  add_meta(0, "config.json", "text_config.indexer_n_heads",
           u64_v(s.indexer_n_heads));
  add_meta(0, "config.json", "text_config.indexer_kv_heads",
           u64_v(s.indexer_kv_heads));
  add_meta(0, "config.json", "text_config.indexer_head_dim",
           u64_v(s.indexer_head_dim));
  add_meta(0, "config.json", "text_config.indexer_compress_ratio",
           u64_v(s.indexer_compress_ratio));
  add_meta(0, "config.json", "text_config.indexer_budget", u64_v(2048));
  add_meta(0, "config.json", "text_config.rope_parameters.rope_theta",
           f64_v(1e7));
  add_meta(0, "config.json",
           "text_config.rope_parameters.partial_rotary_factor", f64_v(0.25));
  add_meta(0, "config.json", "text_config.rope_parameters.mrope_interleaved",
           bool_v(true));
  add_meta(
      0, "config.json", "text_config.rope_parameters.mrope_section",
      {.value = models::MetadataValue::Array{u64_v(1), u64_v(1), u64_v(1)}});
  add_meta(0, "config.json", "text_config.linear_num_key_heads",
           u64_v(s.linear_key_heads));
  add_meta(0, "config.json", "text_config.linear_key_head_dim",
           u64_v(s.linear_key_head_dim));
  add_meta(0, "config.json", "text_config.linear_num_value_heads",
           u64_v(s.linear_value_heads));
  add_meta(0, "config.json", "text_config.linear_value_head_dim",
           u64_v(s.linear_value_head_dim));
  add_meta(0, "config.json", "text_config.linear_conv_kernel_dim", u64_v(4));
  add_meta(0, "config.json", "text_config.output_gate_type", str_v("sigmoid"));
  add_meta(0, "config.json", "text_config.mamba_ssm_dtype", str_v("float32"));
  add_meta(0, "config.json", "text_config.num_experts", u64_v(s.num_experts));
  add_meta(0, "config.json", "text_config.num_experts_per_tok",
           u64_v(s.active_experts));
  add_meta(0, "config.json", "text_config.moe_intermediate_size",
           u64_v(s.moe_intermediate));
  add_meta(0, "config.json", "text_config.shared_expert_intermediate_size",
           u64_v(s.shared_intermediate));
  add_meta(0, "config.json", "text_config.ple_layer_ids",
           {.value = models::MetadataValue::Array{u64_v(2)}});
  add_meta(0, "config.json", "text_config.ple_conv_kernel_size", u64_v(4));
  add_meta(0, "config.json", "text_config.ngram_size", u64_v(3));
  add_meta(0, "config.json", "text_config.heads_per_ngram",
           u64_v(s.heads_per_ngram));
  add_meta(0, "config.json", "text_config.ple_embed_dim",
           u64_v(s.ple_embed_dim));
  add_meta(0, "config.json", "text_config.split_ngram_parts", u64_v(128));
  add_meta(0, "config.json", "text_config.mtp_num_hidden_layers", u64_v(1));
  add_meta(0, "config.json", "text_config.eos_token_id", u64_v(248044));
  add_meta(
      1, "generation_config.json", "eos_token_id",
      {.value = models::MetadataValue::Array{u64_v(248046), u64_v(248044)}});
  add_meta(2, "tokenizer_config.json", "tokenizer_class",
           str_v("Qwen4Tokenizer"));

  models::TensorSet set;
  set.storages.push_back(StorageRange{.file_index = 4,
                                      .offset = 0,
                                      .length = 1ULL << 39,
                                      .form = StorageRange::Form::kRaw,
                                      .varint_element_bytes = 0});
  std::uint64_t off = 0;
  for (const auto& t : qwen4_tensors(s)) {
    std::uint64_t elems = 1;
    for (const std::uint64_t d : t.shape) {
      elems *= d;
    }
    const std::uint64_t bytes =
        elems * (t.encoding == Encoding::kI64 ? 8ULL : 4ULL);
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

#endif  // METALLM_TESTS_SUPPORT_QWEN4_FIXTURE_HPP_
