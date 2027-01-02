// Contract: the dense Qwen3 adapter binds every required role exactly once
// per layer from GGUF or Hugging Face spellings, checks shapes against the
// configuration, binds the embedding for tied heads, preserves physical vs
// semantic encoding with quantization auxiliaries, and rejects artifacts it
// cannot fully interpret with the documented codes.

#include <gtest/gtest.h>

#include <algorithm>
#include <iterator>
#include <string>
#include <variant>

#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/qwen3_fixture.hpp"

namespace metallm::models {
namespace {

using testing::Qwen3Shape;

class Qwen3AdapterTest : public ::testing::TestWithParam<bool> {
 protected:
  Result<ResolvedModel> resolve(const Qwen3Shape& shape) {
    std::vector<testing::InMemoryFile> files =
        GetParam()
            ? std::vector<testing::InMemoryFile>{{"qwen3.gguf",
                                                  testing::qwen3_gguf(shape)}}
            : testing::qwen3_safetensors(shape);
    const ArtifactHandle handle = testing::publish_files(store_, files);
    auto artifact = inspect(handle, ParseLimits{});
    if (!artifact) {
      ADD_FAILURE() << "inspection failed: " << artifact.error().detail;
      return std::unexpected(artifact.error());
    }
    return AdapterRegistry::default_adapters().resolve(artifact->description());
  }

  testing::TempDir dir_;
  ModelStore store_ = testing::open_store(dir_.path());
};

TEST_P(Qwen3AdapterTest, ResolvesEveryRole) {
  const Qwen3Shape shape;
  auto model = resolve(shape);
  ASSERT_TRUE(model) << model.error().detail;
  EXPECT_EQ(model->family, "qwen3");
  EXPECT_EQ(model->hidden_size, shape.hidden);
  EXPECT_EQ(model->vocabulary_size, shape.vocabulary);
  EXPECT_EQ(model->max_context, shape.context);
  EXPECT_FALSE(model->output.tied_embedding);
  if (!model->output.final_norm.has_value()) {
    GTEST_FAIL() << "missing final_norm";
  }
  EXPECT_EQ(model->output.final_norm->kind, NormSpec::Kind::kRmsNorm);
  ASSERT_EQ(model->layers.size(), shape.layers);

  const auto* attn = std::get_if<AttentionMixerSpec>(&model->layers[0].mixer);
  ASSERT_NE(attn, nullptr);
  EXPECT_EQ(attn->query_heads, shape.query_heads);
  EXPECT_EQ(attn->key_value_heads, shape.key_value_heads);
  EXPECT_EQ(attn->head_dimension, shape.head_dimension);
  EXPECT_EQ(attn->mask.kind, AttentionMaskSpec::Kind::kCausal);
  EXPECT_TRUE(attn->query_norm.has_value());
  EXPECT_TRUE(attn->key_norm.has_value());
  EXPECT_EQ(attn->rope.dimension, shape.head_dimension);
  EXPECT_DOUBLE_EQ(attn->rope.theta, 1000000.0);

  const auto* mlp = std::get_if<DenseMlpSpec>(&model->layers[0].feed_forward);
  ASSERT_NE(mlp, nullptr);
  EXPECT_EQ(mlp->intermediate_size, shape.feed_forward);
  EXPECT_EQ(mlp->activation, ActivationKind::kSilu);
  EXPECT_TRUE(mlp->gated);

  EXPECT_EQ(model->bindings.size(), 3U + 11U * shape.layers);
  ASSERT_EQ(model->state.size(), shape.layers);
  const auto* kv = std::get_if<FullHistoryKvState>(&model->state[1].geometry);
  ASSERT_NE(kv, nullptr);
  EXPECT_EQ(kv->key_dimension, shape.head_dimension);
  EXPECT_EQ(kv->value_dimension, shape.head_dimension);
  EXPECT_TRUE(kv->distinct_k_and_v);

  const auto q = std::find_if(
      model->bindings.begin(), model->bindings.end(), [](const auto& b) {
        return b.role == TensorRole::kQueryProjection && b.layer == 1U;
      });
  ASSERT_NE(q, model->bindings.end());
  EXPECT_EQ(q->logical_shape,
            (std::vector<std::uint64_t>{
                std::uint64_t{shape.query_heads} * shape.head_dimension,
                shape.hidden}));
  EXPECT_FALSE(model->tokenizer.eos_tokens.empty());
  EXPECT_EQ(model->tokenizer.eos_tokens.front(), shape.vocabulary - 1);
  EXPECT_EQ(model->tokenizer.chat_template_file.has_value(), GetParam());

  ASSERT_EQ(model->components.size(), 1U);
  EXPECT_EQ(model->components[0].kind, ComponentKind::kTextDecoder);
  EXPECT_TRUE(model->components[0].selected);
}

TEST_P(Qwen3AdapterTest, TiedHeadBindsEmbedding) {
  Qwen3Shape shape;
  shape.tied = true;
  // Safetensors can include a redundant lm_head even with explicit tying.
  // GGUF expresses the same relationship by omitting the output matrix.
  for (bool duplicate : {false, true}) {
    if (duplicate && GetParam()) continue;
    shape.store_tied_head = duplicate;
    auto model = resolve(shape);
    ASSERT_TRUE(model) << model.error().detail;
    EXPECT_TRUE(model->output.tied_embedding);
    const auto find_binding = [&](TensorRole role) {
      return std::find_if(model->bindings.begin(), model->bindings.end(),
                          [&](const auto& b) { return b.role == role; });
    };
    const auto head = find_binding(TensorRole::kOutputHead);
    const auto emb = find_binding(TensorRole::kTokenEmbedding);
    ASSERT_NE(head, model->bindings.end());
    ASSERT_NE(emb, model->bindings.end());
    EXPECT_EQ(head->tensor, emb->tensor);
    if (!head->alias_of_binding.has_value()) {
      GTEST_FAIL() << "missing alias_of_binding";
    }
    EXPECT_EQ(*head->alias_of_binding, static_cast<std::uint32_t>(std::distance(
                                           model->bindings.begin(), emb)));
  }
}

struct Mutation {
  const char* name;
  void (*apply)(Qwen3Shape&, bool gguf);
  ErrorCode code;
  const char* detail;
};

class Qwen3RejectTest
    : public ::testing::TestWithParam<std::tuple<bool, Mutation>> {};

TEST_P(Qwen3RejectTest, Rejects) {
  const auto& [gguf, mutation] = GetParam();
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  Qwen3Shape shape;
  mutation.apply(shape, gguf);
  std::vector<testing::InMemoryFile> files =
      gguf ? std::vector<testing::InMemoryFile>{{"qwen3.gguf",
                                                 testing::qwen3_gguf(shape)}}
           : testing::qwen3_safetensors(shape);
  auto artifact = inspect(testing::publish_files(store, files), ParseLimits{});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  auto model =
      AdapterRegistry::default_adapters().resolve(artifact->description());
  ASSERT_FALSE(model);
  EXPECT_EQ(model.error().code, mutation.code);
  EXPECT_EQ(model.error().stage, Stage::kAdaptation);
  EXPECT_NE(model.error().detail.find(mutation.detail), std::string::npos)
      << model.error().detail;
  EXPECT_EQ(model.error().artifact, artifact->manifest().id.hex);
}

constexpr Mutation kMutations[] = {
    {"MissingTensor",
     [](Qwen3Shape& s, bool gguf) {
       s.omit.insert(gguf ? "blk.1.ffn_up.weight"
                          : "model.layers.1.mlp.up_proj.weight");
     },
     ErrorCode::kInconsistent, "missing tensor"},
    {"WrongShape",
     [](Qwen3Shape& s, bool gguf) {
       s.reshape = gguf ? "blk.0.attn_k.weight"
                        : "model.layers.0.self_attn.k_proj.weight";
     },
     ErrorCode::kInconsistent, "has shape"},
    {"UnrecognizedTensor",
     [](Qwen3Shape& s, bool gguf) {
       s.extra_tensor =
           gguf ? "blk.0.attn_q.bias" : "model.layers.0.self_attn.q_proj.bias";
     },
     ErrorCode::kUnsupported, "unrecognized tensor"},
};

INSTANTIATE_TEST_SUITE_P(Layouts, Qwen3AdapterTest, ::testing::Bool(),
                         [](const auto& info) {
                           return info.param ? "Gguf" : "Safetensors";
                         });

INSTANTIATE_TEST_SUITE_P(
    Mutations, Qwen3RejectTest,
    ::testing::Combine(::testing::Bool(), ::testing::ValuesIn(kMutations)),
    [](const auto& info) {
      return std::string(std::get<0>(info.param) ? "Gguf" : "Safetensors") +
             std::get<1>(info.param).name;
    });

// Contract: physical packed carrier shapes stay distinct from semantic
// logical_shape, and companion scale/zero-point tensors attach as explicit
// named auxiliaries on the primary TensorBinding.
TEST(Qwen3QuantizedAuxiliaryTest, PreservesPackedPhysicalAndAuxiliaryBindings) {
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  Qwen3Shape shape;
  shape.layers = 1;
  shape.hidden = 16;  // Divisible by 8 for 4-bit packing into U32.
  shape.query_heads = 2;
  shape.key_value_heads = 1;
  shape.head_dimension = 8;
  shape.feed_forward = 16;
  shape.vocabulary = 16;

  // Build safetensors where layer 0 q_proj.weight is packed 4-bit in U32
  // ([16, 2] physical vs [16, 16] logical) with companion _scale and
  // _zero_point auxiliary tensors.
  std::string header = "{";
  testing::Bytes data;
  bool first = true;
  const auto append_tensor =
      [&](const std::string& name, std::string_view dtype,
          const std::vector<std::uint64_t>& dims, std::size_t elem_bytes) {
        const std::uint64_t begin = data.size();
        const std::uint64_t count = testing::element_count(dims);
        for (std::uint64_t i = 0; i < count; ++i) {
          if (elem_bytes == 4) {
            data.put(static_cast<std::uint32_t>(i + 1));
          } else {
            data.put(static_cast<std::uint16_t>(i + 1));
          }
        }
        std::string shape_str;
        for (std::size_t i = 0; i < dims.size(); ++i) {
          if (i > 0) {
            shape_str.push_back(',');
          }
          shape_str.append(std::to_string(dims[i]));
        }
        if (!first) {
          header.push_back(',');
        }
        header.append("\"" + name + "\":{\"dtype\":\"" + std::string(dtype) +
                      "\",\"shape\":[" + shape_str + "],\"data_offsets\":[" +
                      std::to_string(begin) + "," +
                      std::to_string(data.size()) + "]}");
        first = false;
      };

  for (const auto& t : testing::qwen3_tensors(shape, false)) {
    if (t.name == "model.layers.0.self_attn.q_proj.weight") {
      append_tensor(t.name, "U32", {16, 2}, 4);
      append_tensor(t.name + "_scale", "F32", {16, 2}, 4);
      append_tensor(t.name + "_zero_point", "F32", {16, 2}, 4);
    } else {
      append_tensor(t.name, "F32", t.shape, 4);
    }
  }
  header.push_back('}');
  while (header.size() % 8 != 0) {
    header.push_back(' ');
  }
  testing::Bytes file;
  file.put(static_cast<std::uint64_t>(header.size()))
      .raw(header)
      .raw(data.data());

  const std::string config =
      "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\","
      "\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"head_dim\":8,\"intermediate_size\":16,"
      "\"vocab_size\":16,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-6,"
      "\"rope_theta\":1000000,\"attention_bias\":false,"
      "\"tie_word_embeddings\":false,"
      "\"quantization_config\":{\"bits\":4,\"group_size\":8}}";

  const ArtifactHandle handle = testing::publish_files(
      store, {{"config.json", testing::to_bytes(config)},
              {"tokenizer.json", testing::to_bytes("{}")},
              {"model.safetensors", file.take()}});
  auto artifact = inspect(handle, ParseLimits{});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  auto model =
      AdapterRegistry::default_adapters().resolve(artifact->description());
  ASSERT_TRUE(model) << model.error().detail;

  const auto q = std::find_if(model->bindings.begin(), model->bindings.end(),
                              [](const TensorBinding& b) {
                                return b.role == TensorRole::kQueryProjection &&
                                       b.layer == 0U;
                              });
  ASSERT_NE(q, model->bindings.end());
  EXPECT_EQ(q->logical_shape, (std::vector<std::uint64_t>{16, 16}));
  if (!model->artifact.tensors.has_value()) {
    GTEST_FAIL() << "missing tensors";
  }
  const TensorDescriptor& phys = model->artifact.tensors->tensors[q->tensor];
  EXPECT_EQ(phys.encoding, Encoding::kU32);
  EXPECT_EQ(phys.dims, (std::vector<std::uint64_t>{16, 2}));
  ASSERT_EQ(q->auxiliaries.size(), 2U);
  EXPECT_EQ(q->auxiliaries[0].kind, AuxiliaryTensorRef::Kind::kScale);
  EXPECT_EQ(q->auxiliaries[0].name, "scale");
  EXPECT_EQ(q->auxiliaries[1].kind, AuxiliaryTensorRef::Kind::kZeroPoint);
  EXPECT_EQ(q->auxiliaries[1].name, "zero_point");
}

// Contract: packed quantized weights require a scale auxiliary (a lone
// _zero_point is invalid) and scale dimensions must match quantization
// group_size.
TEST(Qwen3QuantizedAuxiliaryTest, RejectsMissingScaleAndIncompatibleGroupSize) {
  const auto run_case = [](bool include_scale,
                           std::uint32_t group_size) -> Result<ResolvedModel> {
    testing::TempDir dir;
    const ModelStore store = testing::open_store(dir.path());
    Qwen3Shape shape;
    shape.layers = 1;
    shape.hidden = 16;
    shape.query_heads = 2;
    shape.key_value_heads = 1;
    shape.head_dimension = 8;
    shape.feed_forward = 16;
    shape.vocabulary = 16;

    std::string header = "{";
    testing::Bytes data;
    bool first = true;
    const auto append_tensor = [&](const std::string& name,
                                   std::string_view dtype,
                                   const std::vector<std::uint64_t>& dims) {
      const std::uint64_t begin = data.size();
      const std::uint64_t count = testing::element_count(dims);
      for (std::uint64_t i = 0; i < count; ++i) {
        data.put(static_cast<std::uint32_t>(i + 1));
      }
      std::string shape_str;
      for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) {
          shape_str.push_back(',');
        }
        shape_str.append(std::to_string(dims[i]));
      }
      if (!first) {
        header.push_back(',');
      }
      header.append("\"" + name + "\":{\"dtype\":\"" + std::string(dtype) +
                    "\",\"shape\":[" + shape_str + "],\"data_offsets\":[" +
                    std::to_string(begin) + "," + std::to_string(data.size()) +
                    "]}");
      first = false;
    };

    for (const auto& t : testing::qwen3_tensors(shape, false)) {
      if (t.name == "model.layers.0.self_attn.q_proj.weight") {
        append_tensor(t.name, "U32", {16, 2});
        if (include_scale) {
          append_tensor(t.name + "_scale", "F32", {16, 2});
        }
        append_tensor(t.name + "_zero_point", "F32", {16, 2});
      } else {
        append_tensor(t.name, "F32", t.shape);
      }
    }
    header.push_back('}');
    while (header.size() % 8 != 0) {
      header.push_back(' ');
    }
    testing::Bytes file;
    file.put(static_cast<std::uint64_t>(header.size()))
        .raw(header)
        .raw(data.data());

    const std::string config =
        "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\","
        "\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":8,\"intermediate_size\":16,"
        "\"vocab_size\":16,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-"
        "6,"
        "\"rope_theta\":1000000,\"attention_bias\":false,"
        "\"tie_word_embeddings\":false,"
        "\"quantization_config\":{\"bits\":4,\"group_size\":" +
        std::to_string(group_size) + "}}";

    const ArtifactHandle handle = testing::publish_files(
        store, {{"config.json", testing::to_bytes(config)},
                {"tokenizer.json", testing::to_bytes("{}")},
                {"model.safetensors", file.take()}});
    auto artifact = inspect(handle, ParseLimits{});
    if (!artifact) {
      return std::unexpected(artifact.error());
    }
    return AdapterRegistry::default_adapters().resolve(artifact->description());
  };

  auto no_scale = run_case(false, 8);
  ASSERT_FALSE(no_scale);
  EXPECT_EQ(no_scale.error().code, ErrorCode::kInconsistent);
  EXPECT_NE(no_scale.error().detail.find("scale"), std::string::npos)
      << no_scale.error().detail;

  // group_size=4 expects 16/4=4 groups, but scale has 2 groups.
  auto bad_group = run_case(true, 4);
  ASSERT_FALSE(bad_group);
  EXPECT_EQ(bad_group.error().code, ErrorCode::kInconsistent);
  EXPECT_NE(bad_group.error().detail.find("incompatible shape"),
            std::string::npos)
      << bad_group.error().detail;
}

// Contract: text generation requires a tokenizer payload (not merely
// tokenizer_config.json), and accepts vocab.json + merges.txt as an alternate
// complete tokenizer representation.
TEST(Qwen3TokenizerTest, RequiresCompleteTokenizerPayload) {
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());

  Qwen3Shape no_tok_shape;
  no_tok_shape.include_tokenizer = false;
  auto missing_files = testing::qwen3_safetensors(no_tok_shape);
  missing_files.push_back(
      {"tokenizer_config.json",
       testing::to_bytes("{\"tokenizer_class\":\"Qwen2Tokenizer\"}")});
  auto missing_art =
      inspect(testing::publish_files(store, missing_files), ParseLimits{});
  ASSERT_TRUE(missing_art) << missing_art.error().detail;
  auto missing_res =
      AdapterRegistry::default_adapters().resolve(missing_art->description());
  ASSERT_FALSE(missing_res);
  EXPECT_EQ(missing_res.error().code, ErrorCode::kInconsistent);
  EXPECT_NE(missing_res.error().detail.find("tokenizer"), std::string::npos);

  auto vocab_merges = testing::qwen3_safetensors(no_tok_shape);
  vocab_merges.push_back({"vocab.json", testing::to_bytes("{}")});
  vocab_merges.push_back({"merges.txt", testing::to_bytes("#version: 0.2\n")});
  auto vm_art =
      inspect(testing::publish_files(store, vocab_merges), ParseLimits{});
  ASSERT_TRUE(vm_art) << vm_art.error().detail;
  auto vm_res =
      AdapterRegistry::default_adapters().resolve(vm_art->description());
  ASSERT_TRUE(vm_res) << vm_res.error().detail;
  EXPECT_GE(vm_res->tokenizer.file_indices.size(), 2U);
}

TEST(AdapterRegistryTest, NamesUnclaimedArchitecture) {
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  auto files = testing::qwen3_safetensors(Qwen3Shape{});
  std::string config(reinterpret_cast<const char*>(files[0].bytes.data()),
                     files[0].bytes.size());
  config.replace(config.find("Qwen3ForCausalLM"), 16, "LlamaForCausalLM");
  files[0].bytes = testing::to_bytes(config);
  auto artifact = inspect(testing::publish_files(store, files), ParseLimits{});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  auto model =
      AdapterRegistry::default_adapters().resolve(artifact->description());
  ASSERT_FALSE(model);
  EXPECT_EQ(model.error().code, ErrorCode::kUnsupported);
  EXPECT_NE(model.error().detail.find("LlamaForCausalLM"), std::string::npos);
}

// Contract: Qwen3 adapter resolves generation_config.json sampling defaults
// (do_sample, temperature, top_k, top_p) with provenance, leaves defaults
// unset when generation_config.json is absent, and rejects out-of-range
// generation_config.json values.
TEST(Qwen3GenerationDefaultsTest,
     ResolvesValidGenerationConfigAndRejectsInvalidValues) {
  {
    testing::TempDir dir;
    const ModelStore store = testing::open_store(dir.path());
    auto files = testing::qwen3_safetensors(Qwen3Shape{});
    files.push_back(
        {"generation_config.json",
         testing::to_bytes("{\"do_sample\":true,\"temperature\":0.6,"
                           "\"top_k\":20,\"top_p\":0.95}")});
    auto artifact =
        inspect(testing::publish_files(store, files), ParseLimits{});
    ASSERT_TRUE(artifact) << artifact.error().detail;
    auto model =
        AdapterRegistry::default_adapters().resolve(artifact->description());
    ASSERT_TRUE(model) << model.error().detail;
    const auto& gd = model->generation_defaults;
    if (!gd.do_sample.has_value() || !gd.temperature.has_value() ||
        !gd.top_k.has_value() || !gd.top_p.has_value()) {
      FAIL() << "expected all generation_defaults fields to be populated";
    }
    EXPECT_TRUE(gd.do_sample.value());
    EXPECT_NEAR(gd.temperature.value(), 0.6, 1e-6);
    EXPECT_EQ(gd.top_k.value(), 20U);
    EXPECT_NEAR(gd.top_p.value(), 0.95, 1e-6);

    auto has_prov = [&](std::string_view param, std::string_view src) {
      for (const auto& p : model->config_provenance) {
        if (p.parameter == param && p.origin == ConfigOrigin::kExplicit &&
            p.source == src) {
          return true;
        }
      }
      return false;
    };
    EXPECT_TRUE(
        has_prov("generation.do_sample", "generation_config.json:do_sample"));
    EXPECT_TRUE(has_prov("generation.temperature",
                         "generation_config.json:temperature"));
    EXPECT_TRUE(has_prov("generation.top_k", "generation_config.json:top_k"));
    EXPECT_TRUE(has_prov("generation.top_p", "generation_config.json:top_p"));
  }
  {
    testing::TempDir dir;
    const ModelStore store = testing::open_store(dir.path());
    auto files = testing::qwen3_safetensors(Qwen3Shape{});
    auto artifact =
        inspect(testing::publish_files(store, files), ParseLimits{});
    ASSERT_TRUE(artifact) << artifact.error().detail;
    auto model =
        AdapterRegistry::default_adapters().resolve(artifact->description());
    ASSERT_TRUE(model) << model.error().detail;
    EXPECT_FALSE(model->generation_defaults.do_sample.has_value());
    EXPECT_FALSE(model->generation_defaults.temperature.has_value());
    EXPECT_FALSE(model->generation_defaults.top_k.has_value());
    EXPECT_FALSE(model->generation_defaults.top_p.has_value());
    for (const auto& p : model->config_provenance) {
      EXPECT_FALSE(p.parameter.starts_with("generation."))
          << "unexpected generation provenance: " << p.parameter;
    }
  }
  for (const std::string_view bad_cfg : {
           std::string_view("{\"temperature\":-0.1}"),
           std::string_view("{\"top_p\":0.0}"),
           std::string_view("{\"top_p\":1.5}"),
           std::string_view("{\"top_k\":-5}"),
       }) {
    testing::TempDir dir;
    const ModelStore store = testing::open_store(dir.path());
    auto files = testing::qwen3_safetensors(Qwen3Shape{});
    files.push_back({"generation_config.json", testing::to_bytes(bad_cfg)});
    auto artifact =
        inspect(testing::publish_files(store, files), ParseLimits{});
    ASSERT_TRUE(artifact) << artifact.error().detail;
    auto model =
        AdapterRegistry::default_adapters().resolve(artifact->description());
    EXPECT_FALSE(model) << "expected rejection for " << bad_cfg;
  }
}

}  // namespace
}  // namespace metallm::models
