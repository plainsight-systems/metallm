#ifndef METALLM_TESTS_SUPPORT_QWEN3_FIXTURE_HPP_
#define METALLM_TESTS_SUPPORT_QWEN3_FIXTURE_HPP_

// Test-only generators for tiny dense Qwen3 artifacts in GGUF and in
// Hugging Face safetensors layout. Bytes follow the published formats:
//  - GGUF v3: ggml docs/gguf.md (header, typed key/values, tensor infos,
//    general.alignment padding, innermost-first dimensions).
//  - safetensors: huggingface/safetensors README "Format" (u64 header length,
//    JSON header with dtype/shape/data_offsets, outermost-first shapes).
// Tensor values are arbitrary; only geometry and names matter to the
// contracts these fixtures serve.

#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "support/fixtures.hpp"

namespace metallm::testing {

struct Qwen3Shape {
  std::uint32_t layers = 2;
  std::uint32_t hidden = 8;
  std::uint32_t query_heads = 2;
  std::uint32_t key_value_heads = 1;
  std::uint32_t head_dimension = 4;
  std::uint32_t feed_forward = 16;
  std::uint32_t vocabulary = 12;
  std::uint32_t context = 64;
  bool tied = false;
  bool store_tied_head = false;
  bool include_tokenizer = true;
  std::string dtype = "F32";  // Safetensors element dtype ("F32" or "BF16").
  // Mutations for rejection tests.
  std::set<std::string> omit;  // Tensor names to leave out.
  std::string extra_tensor;    // Added when non-empty.
  std::string reshape;         // Tensor given a wrong shape.
};

struct NamedTensor {
  std::string name;
  std::vector<std::uint64_t> shape;  // Outermost-first.
};

// Tensor names and logical shapes in GGUF or Hugging Face spelling.
inline std::vector<NamedTensor> qwen3_tensors(const Qwen3Shape& s, bool gguf) {
  const std::uint64_t q = std::uint64_t{s.query_heads} * s.head_dimension;
  const std::uint64_t kv = std::uint64_t{s.key_value_heads} * s.head_dimension;
  std::vector<NamedTensor> out;
  out.push_back({gguf ? "token_embd.weight" : "model.embed_tokens.weight",
                 {s.vocabulary, s.hidden}});
  out.push_back(
      {gguf ? "output_norm.weight" : "model.norm.weight", {s.hidden}});
  if (!s.tied || (!gguf && s.store_tied_head)) {
    out.push_back(
        {gguf ? "output.weight" : "lm_head.weight", {s.vocabulary, s.hidden}});
  }
  for (std::uint32_t l = 0; l < s.layers; ++l) {
    const std::string g = "blk." + std::to_string(l) + ".";
    const std::string h = "model.layers." + std::to_string(l) + ".";
    const auto add = [&](const char* gn, const char* hn,
                         std::vector<std::uint64_t> shape) {
      out.push_back({gguf ? g + gn : h + hn, std::move(shape)});
    };
    add("attn_norm.weight", "input_layernorm.weight", {s.hidden});
    add("attn_q.weight", "self_attn.q_proj.weight", {q, s.hidden});
    add("attn_k.weight", "self_attn.k_proj.weight", {kv, s.hidden});
    add("attn_v.weight", "self_attn.v_proj.weight", {kv, s.hidden});
    add("attn_output.weight", "self_attn.o_proj.weight", {s.hidden, q});
    add("attn_q_norm.weight", "self_attn.q_norm.weight", {s.head_dimension});
    add("attn_k_norm.weight", "self_attn.k_norm.weight", {s.head_dimension});
    add("ffn_norm.weight", "post_attention_layernorm.weight", {s.hidden});
    add("ffn_gate.weight", "mlp.gate_proj.weight", {s.feed_forward, s.hidden});
    add("ffn_up.weight", "mlp.up_proj.weight", {s.feed_forward, s.hidden});
    add("ffn_down.weight", "mlp.down_proj.weight", {s.hidden, s.feed_forward});
  }
  std::vector<NamedTensor> kept;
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
    kept.push_back({s.extra_tensor, {s.hidden}});
  }
  return kept;
}

inline std::uint64_t element_count(const std::vector<std::uint64_t>& shape) {
  std::uint64_t n = 1;
  for (const auto d : shape) {
    n *= d;
  }
  return n;
}

// GGUF value type codes (gguf.md, gguf_metadata_value_type).
inline constexpr std::uint32_t kGgufU32 = 4;
inline constexpr std::uint32_t kGgufF32 = 6;
inline constexpr std::uint32_t kGgufBool = 7;
inline constexpr std::uint32_t kGgufString = 8;
inline constexpr std::uint32_t kGgufArray = 9;

class GgufWriter {
 public:
  void u32(const std::string& key, std::uint32_t v) {
    begin(key, kGgufU32);
    kv_.put(v);
  }
  void f32(const std::string& key, float v) {
    begin(key, kGgufF32);
    kv_.put(v);
  }
  void boolean(const std::string& key, bool v) {
    begin(key, kGgufBool);
    kv_.put(static_cast<std::uint8_t>(v ? 1 : 0));
  }
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void string(const std::string& key, const std::string& v) {
    begin(key, kGgufString);
    put_string(kv_, v);
  }
  void strings(const std::string& key, const std::vector<std::string>& values) {
    begin(key, kGgufArray);
    kv_.put(kGgufString).put(static_cast<std::uint64_t>(values.size()));
    for (const auto& v : values) {
      put_string(kv_, v);
    }
  }
  // F32 tensor with outermost-first `shape`; GGUF stores dims innermost-first.
  void tensor(const std::string& name,
              const std::vector<std::uint64_t>& shape) {
    put_string(infos_, name);
    infos_.put(static_cast<std::uint32_t>(shape.size()));
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
      infos_.put(*it);
    }
    infos_.put(std::uint32_t{0});  // GGML_TYPE_F32.
    infos_.put(static_cast<std::uint64_t>(data_.size()));
    for (std::uint64_t i = 0; i < element_count(shape); ++i) {
      data_.put(static_cast<float>(i % 7) * 0.25F);
    }
    data_.pad_to(32);
    ++tensors_;
  }
  std::vector<std::byte> finish() {
    Bytes out;
    out.raw("GGUF").put(std::uint32_t{3}).put(tensors_).put(kvs_);
    out.raw(kv_.data()).raw(infos_.data()).pad_to(32).raw(data_.data());
    return out.take();
  }

 private:
  static void put_string(Bytes& b, const std::string& s) {
    b.put(static_cast<std::uint64_t>(s.size())).raw(s);
  }
  void begin(const std::string& key, std::uint32_t type) {
    put_string(kv_, key);
    kv_.put(type);
    ++kvs_;
  }
  Bytes kv_;
  Bytes infos_;
  Bytes data_;
  std::uint64_t tensors_ = 0;
  std::uint64_t kvs_ = 0;
};

inline std::vector<std::byte> qwen3_gguf(const Qwen3Shape& s) {
  GgufWriter w;
  w.string("general.architecture", "qwen3");
  w.u32("general.alignment", 32);
  w.u32("qwen3.block_count", s.layers);
  w.u32("qwen3.context_length", s.context);
  w.u32("qwen3.embedding_length", s.hidden);
  w.u32("qwen3.feed_forward_length", s.feed_forward);
  w.u32("qwen3.attention.head_count", s.query_heads);
  w.u32("qwen3.attention.head_count_kv", s.key_value_heads);
  w.u32("qwen3.attention.key_length", s.head_dimension);
  w.u32("qwen3.attention.value_length", s.head_dimension);
  w.f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6F);
  w.f32("qwen3.rope.freq_base", 1000000.0F);
  w.string("tokenizer.ggml.model", "gpt2");
  std::vector<std::string> tokens;
  tokens.reserve(s.vocabulary);
  for (std::uint32_t i = 0; i < s.vocabulary; ++i) {
    tokens.push_back("t" + std::to_string(i));
  }
  w.strings("tokenizer.ggml.tokens", tokens);
  w.u32("tokenizer.ggml.eos_token_id", s.vocabulary - 1);
  w.boolean("tokenizer.ggml.add_bos_token", false);
  w.string("tokenizer.chat_template", "{{ messages }}");
  for (const auto& t : qwen3_tensors(s, true)) {
    w.tensor(t.name, t.shape);
  }
  return w.finish();
}

// config.json, generation_config.json and model.safetensors.
inline std::vector<InMemoryFile> qwen3_safetensors(const Qwen3Shape& s) {
  std::string header = "{";
  Bytes data;
  bool first = true;
  const bool bf16 = (s.dtype == "BF16");
  const std::string& dtype = bf16 ? s.dtype : std::string("F32");
  for (const auto& t : qwen3_tensors(s, false)) {
    const std::uint64_t begin = data.size();
    for (std::uint64_t i = 0; i < element_count(t.shape); ++i) {
      if (bf16) {
        data.put(std::uint16_t{0x3F80});  // 1.0 in BF16.
      } else {
        data.put(static_cast<float>(i % 5));
      }
    }
    std::string shape;
    for (std::size_t i = 0; i < t.shape.size(); ++i) {
      shape += (i == 0 ? "" : ",") + std::to_string(t.shape[i]);
    }
    if (!first) {
      header += ',';
    }
    header += '"';
    header += t.name;
    header += "\":{\"dtype\":\"";
    header += dtype;
    header += "\",\"shape\":[";
    header += shape;
    header += "],\"data_offsets\":[";
    header += std::to_string(begin);
    header += ',';
    header += std::to_string(data.size());
    header += "]}";
    first = false;
  }
  header += "}";
  while (header.size() % 8 != 0) {
    header += ' ';
  }
  Bytes file;
  file.put(static_cast<std::uint64_t>(header.size()))
      .raw(header)
      .raw(data.data());

  const std::string config =
      "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\","
      "\"hidden_size\":" +
      std::to_string(s.hidden) +
      ",\"num_hidden_layers\":" + std::to_string(s.layers) +
      ",\"num_attention_heads\":" + std::to_string(s.query_heads) +
      ",\"num_key_value_heads\":" + std::to_string(s.key_value_heads) +
      ",\"head_dim\":" + std::to_string(s.head_dimension) +
      ",\"intermediate_size\":" + std::to_string(s.feed_forward) +
      ",\"vocab_size\":" + std::to_string(s.vocabulary) +
      ",\"max_position_embeddings\":" + std::to_string(s.context) +
      ",\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"rope_scaling\":null,"
      "\"attention_bias\":false,\"tie_word_embeddings\":" +
      (s.tied ? "true" : "false") + "}";
  const std::string generation = "{\"bos_token_id\":0,\"eos_token_id\":[" +
                                 std::to_string(s.vocabulary - 1) + "," +
                                 std::to_string(s.vocabulary - 2) + "]}";
  std::vector<InMemoryFile> files = {
      {"config.json", to_bytes(config)},
      {"generation_config.json", to_bytes(generation)},
      {"model.safetensors", file.take()},
  };
  if (s.include_tokenizer) {
    files.push_back({"tokenizer.json", to_bytes("{}")});
  }
  return files;
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_QWEN3_FIXTURE_HPP_
