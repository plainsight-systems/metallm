// Contract: the dense Qwen3 adapter binds every required role exactly once
// per layer from GGUF or Hugging Face spellings, checks shapes against the
// configuration, binds the embedding for tied heads, and rejects artifacts it
// cannot fully interpret with the documented codes.

#include <gtest/gtest.h>

#include <string>

#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/qwen3_fixture.hpp"

namespace metallm::models {
namespace {

using testing::Qwen3Shape;

class Qwen3AdapterTest : public ::testing::TestWithParam<bool> {
 protected:
  // Publishes the fixture in the parameter's layout and resolves it.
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
  EXPECT_EQ(model.value().family, "qwen3");
  EXPECT_EQ(model.value().hidden_size, shape.hidden);
  EXPECT_EQ(model.value().vocabulary_size, shape.vocabulary);
  EXPECT_EQ(model.value().max_context, shape.context);
  EXPECT_FALSE(model.value().tied_output_head);
  ASSERT_EQ(model.value().layers.size(), shape.layers);
  EXPECT_EQ(model.value().layers[0].query_heads, shape.query_heads);
  EXPECT_EQ(model.value().layers[0].key_value_heads, shape.key_value_heads);
  EXPECT_EQ(model.value().layers[0].head_dimension, shape.head_dimension);
  EXPECT_TRUE(model.value().layers[0].query_key_norm);
  EXPECT_EQ(model.value().rope.dimension, shape.head_dimension);
  EXPECT_DOUBLE_EQ(model.value().rope.theta, 1000000.0);
  EXPECT_EQ(model.value().bindings.size(), 3U + 11U * shape.layers);
  ASSERT_EQ(model.value().state.size(), shape.layers);
  EXPECT_EQ(model.value().state[1].key_dimension, shape.head_dimension);

  const auto q = std::find_if(model.value().bindings.begin(),
                              model.value().bindings.end(), [](const auto& b) {
                                return b.role == TensorRole::kQueryProjection &&
                                       b.layer == 1U;
                              });
  ASSERT_NE(q, model.value().bindings.end());
  EXPECT_EQ(q->logical_shape,
            (std::vector<std::uint64_t>{
                std::uint64_t{shape.query_heads} * shape.head_dimension,
                shape.hidden}));
  EXPECT_FALSE(model.value().tokenizer.eos_tokens.empty());
  EXPECT_EQ(model.value().tokenizer.eos_tokens.front(), shape.vocabulary - 1);
  EXPECT_TRUE(model.value().tokenizer.chat_template_file.has_value() ==
              GetParam());
}

TEST_P(Qwen3AdapterTest, TiedHeadBindsEmbedding) {
  Qwen3Shape shape;
  shape.tied = true;
  auto model = resolve(shape);
  ASSERT_TRUE(model) << model.error().detail;
  EXPECT_TRUE(model.value().tied_output_head);
  const auto find = [&](TensorRole role) {
    return std::find_if(model.value().bindings.begin(),
                        model.value().bindings.end(),
                        [&](const auto& b) { return b.role == role; })
        ->tensor;
  };
  EXPECT_EQ(find(TensorRole::kOutputHead), find(TensorRole::kTokenEmbedding));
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

}  // namespace
}  // namespace metallm::models
