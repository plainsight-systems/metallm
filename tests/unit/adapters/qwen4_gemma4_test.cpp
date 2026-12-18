// Contracts for Qwen4 MoE and Gemma 4 adapters:
//  - Three-profile semantic resolution with exact typed layer, mixer, MoE,
//    residual, output, state, provenance, component and tokenizer contracts.
//  - Full real 40-layer Qwen4 and 30-layer Gemma 4 schedules in lease-free
//    ArtifactDescriptions.
//  - Table-driven strict rejection of missing selected dependencies, wrong
//    shapes, invalid expert selection, unknown operations, invalid component
//    selections and unclassified tensors (even under known prefixes).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <variant>

#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/qwen4_fixture.hpp"

namespace metallm::models {
namespace {

Result<ResolvedModel> publish_and_resolve(
    const ModelStore& store, const std::vector<testing::InMemoryFile>& files,
    const ModelSelection& selection = {}) {
  const ArtifactHandle handle = testing::publish_files(store, files);
  auto artifact = inspect(handle, ParseLimits{});
  if (!artifact) {
    return std::unexpected(artifact.error());
  }
  return AdapterRegistry::default_adapters().resolve(artifact->description(),
                                                     selection);
}

// --- Qwen4 MoE -------------------------------------------------------------

TEST(Qwen4AdapterTest, ResolvesHeterogeneousLayersPleAndComponents) {
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const testing::Qwen4Shape shape;
  auto model = publish_and_resolve(store, testing::qwen4_safetensors(shape));
  ASSERT_TRUE(model) << model.error().detail;

  EXPECT_EQ(model->family, "qwen4_moe");
  EXPECT_EQ(model->architecture, "Qwen4MoeForConditionalGeneration");
  EXPECT_EQ(model->hidden_size, shape.hidden);
  EXPECT_EQ(model->vocabulary_size, shape.vocab_size);
  EXPECT_EQ(model->max_context, shape.context);
  EXPECT_FALSE(model->output.tied_embedding);
  EXPECT_FALSE(model->output.final_norm.has_value());
  if (!model->output.final_hyper_connection_mixer.has_value()) {
    GTEST_FAIL() << "missing final_hyper_connection_mixer";
  }
  const auto& hc_out = *model->output.final_hyper_connection_mixer;
  EXPECT_EQ(hc_out.stream_count, shape.hc_count);
  EXPECT_EQ(hc_out.stream_norm.kind, NormSpec::Kind::kRmsNormUnitOffset);
  EXPECT_EQ(hc_out.stream_norm.group_size, shape.hidden);

  // 4 layers: [0..2] linear_attention (Gated DeltaNet), [3] indexed_attention
  // (remapped from config "full_attention"), PLE on 0-indexed layer 1 only.
  ASSERT_EQ(model->layers.size(), 4U);
  for (std::uint32_t i = 0; i < 3; ++i) {
    const auto* lin =
        std::get_if<GatedDeltaNetMixerSpec>(&model->layers[i].mixer);
    ASSERT_NE(lin, nullptr) << "layer " << i;
    EXPECT_EQ(lin->key_heads, shape.linear_key_heads);
    EXPECT_EQ(lin->value_heads, shape.linear_value_heads);
    EXPECT_EQ(lin->conv_kernel_size, shape.linear_conv_kernel_dim);
    EXPECT_EQ(lin->output_norm.kind, NormSpec::Kind::kRmsNormGated);
    EXPECT_EQ(lin->output_norm.gate_activation, ActivationKind::kSigmoid);
    EXPECT_EQ(lin->preferred_state_encoding, Encoding::kF32);
    EXPECT_EQ(model->layers[i].auxiliary_embedding.has_value(), i == 1U);
  }
  const auto* qsa = std::get_if<AttentionMixerSpec>(&model->layers[3].mixer);
  ASSERT_NE(qsa, nullptr);
  EXPECT_EQ(qsa->query_heads, shape.query_heads);
  EXPECT_EQ(qsa->key_value_heads, shape.key_value_heads);
  EXPECT_EQ(qsa->head_dimension, shape.head_dim);
  EXPECT_EQ(qsa->output_gate, ActivationKind::kSigmoid);
  if (!qsa->query_norm.has_value()) {
    GTEST_FAIL() << "missing query_norm";
  }
  EXPECT_EQ(qsa->query_norm->kind, NormSpec::Kind::kRmsNormUnitOffset);
  EXPECT_EQ(qsa->rope.dimension, 6U);
  EXPECT_EQ(qsa->rope.scaling, RopeSpec::ScalingKind::kMultiDimensional);
  EXPECT_TRUE(qsa->rope.mrope_interleaved);
  EXPECT_EQ(qsa->rope.mrope_section, (std::vector<std::uint32_t>{1, 1, 1}));
  if (!qsa->sparse_indexer.has_value()) {
    GTEST_FAIL() << "missing sparse_indexer";
  }
  const auto& idx = *qsa->sparse_indexer;
  EXPECT_EQ(idx.num_heads, shape.indexer_n_heads);
  EXPECT_EQ(idx.kv_heads, shape.indexer_kv_heads);
  EXPECT_EQ(idx.head_dimension, shape.indexer_head_dim);
  EXPECT_EQ(idx.compress_ratio, shape.indexer_compress_ratio);
  EXPECT_EQ(idx.token_budget, shape.indexer_budget);
  EXPECT_EQ(idx.selected_groups,
            shape.indexer_budget / shape.indexer_compress_ratio);

  // MoE + gated shared expert + norm_topk_prob default provenance.
  const auto* moe = std::get_if<MoeSpec>(&model->layers[0].feed_forward);
  ASSERT_NE(moe, nullptr);
  EXPECT_EQ(moe->num_experts, shape.num_experts);
  EXPECT_EQ(moe->active_experts, shape.active_experts);
  EXPECT_TRUE(moe->router.normalize_top_k);
  if (!moe->shared_branch.has_value()) {
    GTEST_FAIL() << "missing shared_branch";
  }
  EXPECT_EQ(moe->shared_branch->topology, SharedBranchTopology::kGatedParallel);
  EXPECT_EQ(moe->shared_branch->gate_activation, ActivationKind::kSigmoid);

  const auto norm_topk_prov = std::find_if(
      model->config_provenance.begin(), model->config_provenance.end(),
      [](const ConfigProvenance& p) {
        return p.parameter == "norm_topk_prob";
      });
  ASSERT_NE(norm_topk_prov, model->config_provenance.end());
  EXPECT_EQ(norm_topk_prov->origin, ConfigOrigin::kFamilyDefault);

  // Fused per-head interleaved q_proj: head h reads query rows
  // [h*2D, h*2D+D) and gate rows [h*2D+D, (h+1)*2D) from one physical tensor.
  const auto q_bind = std::find_if(
      model->bindings.begin(), model->bindings.end(),
      [](const TensorBinding& b) {
        return b.role == TensorRole::kQueryProjection && b.layer == 3U;
      });
  const auto gate_bind =
      std::find_if(model->bindings.begin(), model->bindings.end(),
                   [](const TensorBinding& b) {
                     return b.role == TensorRole::kQueryOutputGateProjection &&
                            b.layer == 3U;
                   });
  ASSERT_NE(q_bind, model->bindings.end());
  ASSERT_NE(gate_bind, model->bindings.end());
  EXPECT_EQ(q_bind->tensor, gate_bind->tensor);
  if (!q_bind->view.has_value() || !gate_bind->view.has_value()) {
    GTEST_FAIL() << "missing fused q_proj view";
  }
  const auto* q_view = std::get_if<InterleavedBlockView>(&*q_bind->view);
  const auto* gate_view = std::get_if<InterleavedBlockView>(&*gate_bind->view);
  ASSERT_NE(q_view, nullptr);
  ASSERT_NE(gate_view, nullptr);
  EXPECT_EQ(q_view->axis, 0U);
  EXPECT_EQ(q_view->block_count, shape.query_heads);
  EXPECT_EQ(q_view->block_stride, 2ULL * shape.head_dim);
  EXPECT_EQ(q_view->initial_offset, 0U);
  EXPECT_EQ(q_view->block_extent, shape.head_dim);
  EXPECT_EQ(gate_view->axis, 0U);
  EXPECT_EQ(gate_view->block_count, shape.query_heads);
  EXPECT_EQ(gate_view->block_stride, 2ULL * shape.head_dim);
  EXPECT_EQ(gate_view->initial_offset, shape.head_dim);
  EXPECT_EQ(gate_view->block_extent, shape.head_dim);
  // Check exact first and last head row intervals match upstream chunk(2, -1).
  for (std::uint64_t h = 0; h < shape.query_heads; ++h) {
    EXPECT_EQ(q_view->initial_offset + h * q_view->block_stride,
              h * 2ULL * shape.head_dim);
    EXPECT_EQ(gate_view->initial_offset + h * gate_view->block_stride,
              h * 2ULL * shape.head_dim + shape.head_dim);
  }

  // States: 3 linear layers x 2 + 1 PLE layer x 2 + 1 indexed layer x 3 = 11.
  ASSERT_EQ(model->state.size(), 11U);
  const auto qsa_kv = std::find_if(
      model->state.begin(), model->state.end(), [](const StateSpec& st) {
        return st.layer == 3U && st.role == StateRole::kKeyValueCache;
      });
  ASSERT_NE(qsa_kv, model->state.end());
  // Full history retained even though indexer_budget = 16.
  EXPECT_TRUE(std::holds_alternative<FullHistoryKvState>(qsa_kv->geometry));

  const auto ngram_state = std::find_if(
      model->state.begin(), model->state.end(), [](const StateSpec& st) {
        return st.layer == 1U && st.role == StateRole::kNgramTokenHistory;
      });
  ASSERT_NE(ngram_state, model->state.end());
  EXPECT_EQ(ngram_state->component, ComponentKind::kAuxiliaryEmbedding);
  EXPECT_EQ(ngram_state->reset, StateResetPolicy::kEosTokenFill);
  EXPECT_EQ(ngram_state->reset_token_id, shape.text_eos_token_id);
  const auto* ngram_fixed =
      std::get_if<FixedTensorState>(&ngram_state->geometry);
  ASSERT_NE(ngram_fixed, nullptr);
  EXPECT_EQ(ngram_fixed->shape, (std::vector<std::uint64_t>{2}));
  EXPECT_EQ(ngram_fixed->preferred_encoding, Encoding::kI64);
  const auto& ple_opt = model->layers[1].auxiliary_embedding;
  if (!ple_opt.has_value()) {
    GTEST_FAIL() << "missing PLE spec on layer 1";
  }
  EXPECT_EQ(ple_opt->reset_eos_token_id, shape.text_eos_token_id);

  // Components: text decoder + PLE selected; visual + mtp unselected.
  ASSERT_EQ(model->components.size(), 4U);
  EXPECT_EQ(model->components[0].kind, ComponentKind::kTextDecoder);
  EXPECT_TRUE(model->components[0].selected);
  EXPECT_EQ(model->components[1].kind, ComponentKind::kAuxiliaryEmbedding);
  EXPECT_TRUE(model->components[1].selected);
  EXPECT_EQ(model->components[2].kind, ComponentKind::kVisionEncoder);
  EXPECT_FALSE(model->components[2].selected);
  EXPECT_FALSE(model->components[2].tensor_indices.empty());
  EXPECT_EQ(model->components[3].kind, ComponentKind::kMultiTokenPrediction);
  EXPECT_FALSE(model->components[3].selected);
  EXPECT_FALSE(model->components[3].tensor_indices.empty());

  // Tokenizer: custom tiktoken primary + encoding script + compat files +
  // generation EOS wins for stop tokens while text EOS is kept for PLE reset.
  EXPECT_EQ(model->tokenizer.source, TokenizerSpec::Source::kTiktokenCustom);
  EXPECT_EQ(model->tokenizer.model, "Qwen4Tokenizer");
  EXPECT_FALSE(model->tokenizer.file_indices.empty());
  bool has_encoding_script = false;
  for (const std::uint32_t fi : model->tokenizer.file_indices) {
    if (model->artifact.manifest.files[fi].path == "encoding_qwen4.py") {
      has_encoding_script = true;
    }
  }
  EXPECT_TRUE(has_encoding_script);
  EXPECT_FALSE(model->tokenizer.compat_file_indices.empty());
  bool compat_has_template = false;
  for (const std::uint32_t fi : model->tokenizer.compat_file_indices) {
    if (model->artifact.manifest.files[fi].path ==
        "tokenizer-compat/chat_template.jinja") {
      compat_has_template = true;
    }
  }
  EXPECT_TRUE(compat_has_template);
  // Native tiktoken primary must not silently borrow tokenizer-compat's
  // chat_template.jinja.
  EXPECT_FALSE(model->tokenizer.chat_template_file.has_value());
  EXPECT_EQ(model->tokenizer.eos_tokens, (std::vector<std::uint32_t>{12, 10}));
}

// Contract: Qwen4 derives PLE head count and head dim from upstream keys
// (`ngram_size`, `heads_per_ngram`, `ple_embed_dim`, `split_ngram_parts`,
// `ple_conv_kernel_size`), preserves `text_config.eos_token_id` separately
// from `generation_config.json` stop tokens, and resolves complete compat
// tokenizers when `tiktoken.model` is absent.
TEST(Qwen4AdapterTest, NonDefaultPleGeometrySeparateResetEosAndCompatFallback) {
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  testing::Qwen4Shape shape;
  shape.ngram_size = 4;
  shape.heads_per_ngram = 3;  // (4 - 1) * 3 = 9 heads.
  shape.ple_embed_dim = 36;   // 36 / 9 = 4 head_dim (distinct from hidden=8).
  shape.split_ngram_parts = 3;
  shape.ple_conv_kernel_size = 5;
  shape.text_eos_token_id = 77;
  shape.include_tiktoken = false;
  shape.include_compat_tokenizer = true;

  auto model = publish_and_resolve(store, testing::qwen4_safetensors(shape));
  ASSERT_TRUE(model) << model.error().detail;
  const auto& ple_opt = model->layers[1].auxiliary_embedding;
  if (!ple_opt.has_value()) {
    GTEST_FAIL() << "missing PLE spec on layer 1";
  }
  const auto& ple = *ple_opt;
  EXPECT_EQ(ple.ngram_size, 4U);
  EXPECT_EQ(ple.heads_per_ngram, 3U);
  EXPECT_EQ(ple.num_heads, 9U);
  EXPECT_EQ(ple.head_dimension, 4U);
  EXPECT_EQ(ple.embed_dimension, 36U);
  EXPECT_EQ(ple.num_shards, 3U);
  EXPECT_EQ(ple.conv_kernel_size, 5U);
  EXPECT_EQ(ple.reset_eos_token_id, 77U);

  // Generation stop tokens remain [12, 10], distinct from PLE reset EOS 77.
  EXPECT_EQ(model->tokenizer.eos_tokens, (std::vector<std::uint32_t>{12, 10}));
  const auto ngram_state = std::find_if(
      model->state.begin(), model->state.end(), [](const StateSpec& st) {
        return st.role == StateRole::kNgramTokenHistory;
      });
  ASSERT_NE(ngram_state, model->state.end());
  EXPECT_EQ(ngram_state->reset_token_id, 77U);

  // Without tiktoken.model, compat tokenizer payload promotes to primary files
  // along with its compatibility chat template.
  EXPECT_EQ(model->tokenizer.source, TokenizerSpec::Source::kTokenizerJson);
  EXPECT_FALSE(model->tokenizer.file_indices.empty());
  if (!model->tokenizer.chat_template_file.has_value()) {
    FAIL() << "expected compat chat_template_file";
    return;
  }
  EXPECT_EQ(
      model->artifact.manifest.files[*model->tokenizer.chat_template_file].path,
      "tokenizer-compat/chat_template.jinja");
}

TEST(Qwen4AdapterTest, ResolvesFull40LayerRealScheduleLeaseFree) {
  const ArtifactDescription desc = testing::qwen4_full_schedule_description();
  auto model = AdapterRegistry::default_adapters().resolve(desc);
  ASSERT_TRUE(model) << model.error().detail;
  ASSERT_EQ(model->layers.size(), 40U);
  int linear_count = 0;
  int indexed_count = 0;
  int ple_count = 0;
  for (std::uint32_t i = 0; i < 40; ++i) {
    if (std::holds_alternative<GatedDeltaNetMixerSpec>(
            model->layers[i].mixer)) {
      ++linear_count;
      EXPECT_NE(i % 4, 3U);
    } else {
      ++indexed_count;
      EXPECT_EQ(i % 4, 3U);
    }
    if (const auto& ple = model->layers[i].auxiliary_embedding;
        ple.has_value()) {
      ++ple_count;
      EXPECT_EQ(i, 1U);
      EXPECT_EQ(ple->num_shards, 128U);
    }
  }
  EXPECT_EQ(linear_count, 30);
  EXPECT_EQ(indexed_count, 10);
  EXPECT_EQ(ple_count, 1);
  // 30*2 + 10*3 + 2 (PLE) = 92 states.
  EXPECT_EQ(model->state.size(), 92U);
  EXPECT_EQ(model->tokenizer.eos_tokens,
            (std::vector<std::uint32_t>{248046, 248044}));
  // Check real 40-layer QSA selected_groups (2048 / 4 = 512) and PLE reset EOS.
  const auto* qsa3 = std::get_if<AttentionMixerSpec>(&model->layers[3].mixer);
  ASSERT_NE(qsa3, nullptr);
  if (!qsa3->sparse_indexer.has_value()) {
    GTEST_FAIL() << "missing sparse_indexer on layer 3";
  }
  EXPECT_EQ(qsa3->sparse_indexer->token_budget, 2048U);
  EXPECT_EQ(qsa3->sparse_indexer->selected_groups, 512U);
  const auto& ple_opt = model->layers[1].auxiliary_embedding;
  if (!ple_opt.has_value()) {
    GTEST_FAIL() << "missing PLE spec on layer 1";
  }
  EXPECT_EQ(ple_opt->reset_eos_token_id, 248044U);
}

// --- Gemma 4 MoE -----------------------------------------------------------

TEST(Gemma4AdapterTest, ResolvesLocalGlobalAttentionKeqVMoeAndPrecedence) {
  testing::TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const testing::Gemma4Shape shape;
  auto model = publish_and_resolve(store, testing::gemma4_safetensors(shape));
  ASSERT_TRUE(model) << model.error().detail;

  EXPECT_EQ(model->family, "gemma4");
  EXPECT_EQ(model->architecture, "Gemma4ForConditionalGeneration");
  EXPECT_TRUE(model->output.tied_embedding);
  if (!model->output.embedding_scale.has_value() ||
      !model->output.logit_softcapping.has_value() ||
      !model->output.final_norm.has_value()) {
    GTEST_FAIL() << "missing Gemma 4 output fields";
  }
  EXPECT_DOUBLE_EQ(*model->output.embedding_scale, std::sqrt(8.0));
  EXPECT_DOUBLE_EQ(*model->output.logit_softcapping, 30.0);
  EXPECT_EQ(model->output.final_norm->kind, NormSpec::Kind::kRmsNorm);

  ASSERT_EQ(model->layers.size(), 6U);
  // Layers 0..4: sliding_attention (window 8, hd=4, kv=2, default RoPE,
  // separate v_proj).
  const auto* slide = std::get_if<AttentionMixerSpec>(&model->layers[0].mixer);
  ASSERT_NE(slide, nullptr);
  EXPECT_EQ(slide->key_value_heads, shape.sliding_kv_heads);
  EXPECT_EQ(slide->head_dimension, shape.sliding_head_dim);
  EXPECT_DOUBLE_EQ(slide->attention_scale, 1.0);
  EXPECT_EQ(slide->mask.kind, AttentionMaskSpec::Kind::kSlidingWindowCausal);
  EXPECT_EQ(slide->mask.sliding_window, shape.sliding_window);
  EXPECT_FALSE(slide->value_reuses_key_projection);
  EXPECT_DOUBLE_EQ(slide->rope.theta, 10000.0);
  EXPECT_EQ(slide->rope.scaling, RopeSpec::ScalingKind::kDefault);
  if (!slide->value_norm.has_value()) {
    GTEST_FAIL() << "missing value_norm";
  }
  EXPECT_EQ(slide->value_norm->kind, NormSpec::Kind::kRmsNormUnscaled);

  // Layer 5: full_attention (causal, hd=8, kv=1, proportional RoPE with
  // partial_rotary_factor=0.5 -> dim 4, value_reuses_key_projection=true).
  const auto* full = std::get_if<AttentionMixerSpec>(&model->layers[5].mixer);
  ASSERT_NE(full, nullptr);
  EXPECT_EQ(full->key_value_heads, shape.global_kv_heads);
  EXPECT_EQ(full->head_dimension, shape.global_head_dim);
  EXPECT_EQ(full->mask.kind, AttentionMaskSpec::Kind::kCausal);
  EXPECT_TRUE(full->value_reuses_key_projection);
  EXPECT_DOUBLE_EQ(full->rope.theta, 1000000.0);
  EXPECT_EQ(full->rope.scaling, RopeSpec::ScalingKind::kProportional);
  EXPECT_EQ(full->rope.dimension, 4U);

  // Verify K/V weight aliasing occurs ONLY on full_attention (layer 5), while
  // sliding layers bind independent v_proj weights, and ALL layers retain
  // distinct K and V runtime state.
  const auto find_bind = [&](std::uint32_t layer, TensorRole role) {
    return std::find_if(model->bindings.begin(), model->bindings.end(),
                        [&](const TensorBinding& b) {
                          return b.layer == layer && b.role == role;
                        });
  };
  const auto slide_k = find_bind(0, TensorRole::kKeyProjection);
  const auto slide_v = find_bind(0, TensorRole::kValueProjection);
  ASSERT_NE(slide_k, model->bindings.end());
  ASSERT_NE(slide_v, model->bindings.end());
  EXPECT_NE(slide_k->tensor, slide_v->tensor);
  EXPECT_FALSE(slide_v->alias_of_binding.has_value());

  const auto full_k = find_bind(5, TensorRole::kKeyProjection);
  const auto full_v = find_bind(5, TensorRole::kValueProjection);
  ASSERT_NE(full_k, model->bindings.end());
  ASSERT_NE(full_v, model->bindings.end());
  EXPECT_EQ(full_k->tensor, full_v->tensor);
  ASSERT_TRUE(full_v->alias_of_binding.has_value());

  const auto* slide_state =
      std::get_if<SlidingWindowKvState>(&model->state[0].geometry);
  ASSERT_NE(slide_state, nullptr);
  EXPECT_EQ(slide_state->window_tokens, shape.sliding_window);
  EXPECT_TRUE(slide_state->distinct_k_and_v);

  const auto* full_state =
      std::get_if<FullHistoryKvState>(&model->state[5].geometry);
  ASSERT_NE(full_state, nullptr);
  EXPECT_EQ(full_state->key_value_heads, shape.global_kv_heads);
  EXPECT_EQ(full_state->key_dimension, shape.global_head_dim);
  EXPECT_TRUE(full_state->distinct_k_and_v);
  EXPECT_FALSE(model->state[5].alias_of_state.has_value());

  // Parallel dense + routed MoE with GELU-tanh and layer_scalar.
  const auto* moe = std::get_if<MoeSpec>(&model->layers[0].feed_forward);
  ASSERT_NE(moe, nullptr);
  EXPECT_EQ(moe->activation, ActivationKind::kGeluPytorchTanh);
  EXPECT_TRUE(moe->router.pre_scale_by_inv_sqrt_hidden);
  EXPECT_TRUE(moe->router.has_per_expert_scale);
  if (!moe->router.input_norm.has_value() || !moe->shared_branch.has_value()) {
    GTEST_FAIL() << "missing Gemma 4 router norm or shared branch";
  }
  EXPECT_EQ(moe->router.input_norm->kind, NormSpec::Kind::kRmsNormUnscaled);
  EXPECT_EQ(moe->shared_branch->topology,
            SharedBranchTopology::kAdditiveParallel);
  const auto* res =
      std::get_if<StandardResidualSpec>(&model->layers[0].residual);
  ASSERT_NE(res, nullptr);
  EXPECT_TRUE(res->has_layer_scalar);

  // Unselected vision_tower and embed_vision components remain inspectable.
  ASSERT_EQ(model->components.size(), 3U);
  EXPECT_EQ(model->components[1].kind, ComponentKind::kVisionEncoder);
  EXPECT_FALSE(model->components[1].selected);
  EXPECT_EQ(model->components[2].kind, ComponentKind::kMultimodalProjector);
  EXPECT_FALSE(model->components[2].selected);

  // EOS precedence: generation_config.json > root config.json > text_config.
  EXPECT_EQ(model->tokenizer.eos_tokens,
            (std::vector<std::uint32_t>{1, 106, 50}));
  EXPECT_TRUE(model->tokenizer.chat_template_file.has_value());

  // Without generation_config.json, root config.json EOS [1, 106] beats
  // text_config EOS 1.
  testing::Gemma4Shape no_gen = shape;
  no_gen.include_generation_config = false;
  auto root_only =
      publish_and_resolve(store, testing::gemma4_safetensors(no_gen));
  ASSERT_TRUE(root_only) << root_only.error().detail;
  EXPECT_EQ(root_only->tokenizer.eos_tokens,
            (std::vector<std::uint32_t>{1, 106}));

  // Without root EOS either, text_config EOS [1] is used.
  no_gen.include_root_eos = false;
  auto nested_only =
      publish_and_resolve(store, testing::gemma4_safetensors(no_gen));
  ASSERT_TRUE(nested_only) << nested_only.error().detail;
  EXPECT_EQ(nested_only->tokenizer.eos_tokens, (std::vector<std::uint32_t>{1}));
}

TEST(Gemma4AdapterTest, ResolvesFull30LayerRealScheduleLeaseFree) {
  const ArtifactDescription desc = testing::gemma4_full_schedule_description();
  auto model = AdapterRegistry::default_adapters().resolve(desc);
  ASSERT_TRUE(model) << model.error().detail;
  ASSERT_EQ(model->layers.size(), 30U);
  int sliding_count = 0;
  int full_count = 0;
  for (std::uint32_t i = 0; i < 30; ++i) {
    const auto* attn = std::get_if<AttentionMixerSpec>(&model->layers[i].mixer);
    ASSERT_NE(attn, nullptr);
    if (attn->mask.kind == AttentionMaskSpec::Kind::kSlidingWindowCausal) {
      ++sliding_count;
      EXPECT_NE(i % 6, 5U);
      EXPECT_FALSE(attn->value_reuses_key_projection);
    } else {
      ++full_count;
      EXPECT_EQ(i % 6, 5U);
      EXPECT_TRUE(attn->value_reuses_key_projection);
    }
  }
  EXPECT_EQ(sliding_count, 25);
  EXPECT_EQ(full_count, 5);
  EXPECT_EQ(model->state.size(), 30U);
}

// --- Table-driven strict rejection tests -----------------------------------

struct Qwen4Rejection {
  const char* name;
  void (*mutate)(testing::Qwen4Shape&);
  ModelSelection selection;
  ErrorCode code;
  const char* detail;
};

TEST(Qwen4AdapterTest, StrictRejections) {
  const Qwen4Rejection cases[] = {
      {"MissingPleShard",
       [](testing::Qwen4Shape& s) {
         s.omit.insert(
             "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
             "shard_1.weight");
       },
       {},
       ErrorCode::kInconsistent,
       "missing PLE shard"},
      {"WrongTensorShape",
       [](testing::Qwen4Shape& s) {
         s.reshape =
             "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
       },
       {},
       ErrorCode::kInconsistent,
       "has shape"},
      {"ActiveExpertsAboveTotal",
       [](testing::Qwen4Shape& s) { s.active_experts = s.num_experts + 1; },
       {},
       ErrorCode::kInconsistent,
       "invalid MoE"},
      {"UnknownLayerType",
       [](testing::Qwen4Shape& s) { s.layer_types[0] = "hyper_magic"; },
       {},
       ErrorCode::kUnsupported,
       "unsupported Qwen4 layer type"},
      {"UnknownActivation",
       [](testing::Qwen4Shape& s) { s.hidden_act = "relu_squared"; },
       {},
       ErrorCode::kUnsupported,
       "unsupported Qwen4 activation"},
      {"UnclassifiedUnderVisualPrefix",
       [](testing::Qwen4Shape& s) {
         s.extra_tensor = "model.visual.mystery_head.weight";
       },
       {},
       ErrorCode::kUnsupported,
       "unrecognized tensor"},
      {"UnclassifiedUnderMtpPrefix",
       [](testing::Qwen4Shape& s) {
         s.extra_tensor = "mtp.unexpected_head.weight";
       },
       {},
       ErrorCode::kUnsupported,
       "unrecognized tensor"},
      {"UnsupportedVisionSelection", [](testing::Qwen4Shape&) {},
       ModelSelection{.entry_point = EntryPoint::kTextGeneration,
                      .extra_components = {ComponentKind::kVisionEncoder}},
       ErrorCode::kUnsupported, "vision"},
      {"InvalidIndexerKvHeads",
       [](testing::Qwen4Shape& s) { s.indexer_kv_heads = 2; },
       {},
       ErrorCode::kInconsistent,
       "indexer_kv_heads"},
      {"IndexerBudgetNotDivisibleByCompressRatio",
       [](testing::Qwen4Shape& s) { s.indexer_budget = 15; },
       {},
       ErrorCode::kInconsistent,
       "indexer_budget"},
      {"IndexerHeadDimBelowRotaryDim",
       [](testing::Qwen4Shape& s) { s.indexer_head_dim = 4; },
       {},
       ErrorCode::kInconsistent,
       "indexer_head_dim"},
      {"PleEmbedDimNotDivisibleByNgramHeads",
       [](testing::Qwen4Shape& s) { s.ple_embed_dim = 10; },
       {},
       ErrorCode::kInconsistent,
       "ple_embed_dim"},
      {"PleOnFullAttentionLayer",
       [](testing::Qwen4Shape& s) { s.ple_layer_ids = {4}; },
       {},
       ErrorCode::kInconsistent,
       "linear_attention"},
      {"MissingTokenizerPayload",
       [](testing::Qwen4Shape& s) {
         s.include_tiktoken = false;
         s.include_compat_tokenizer = false;
       },
       {},
       ErrorCode::kInconsistent,
       "tokenizer"},
  };

  for (const auto& row : cases) {
    SCOPED_TRACE(row.name);
    testing::TempDir dir;
    const ModelStore store = testing::open_store(dir.path());
    testing::Qwen4Shape shape;
    row.mutate(shape);
    auto model = publish_and_resolve(store, testing::qwen4_safetensors(shape),
                                     row.selection);
    ASSERT_FALSE(model);
    EXPECT_EQ(model.error().code, row.code);
    EXPECT_EQ(model.error().stage, Stage::kAdaptation);
    EXPECT_NE(model.error().detail.find(row.detail), std::string::npos)
        << model.error().detail;
  }
}

struct Gemma4Rejection {
  const char* name;
  void (*mutate)(testing::Gemma4Shape&);
  ModelSelection selection;
  ErrorCode code;
  const char* detail;
};

TEST(Gemma4AdapterTest, StrictRejections) {
  const Gemma4Rejection cases[] = {
      {"MissingSlidingVProj",
       [](testing::Gemma4Shape& s) {
         s.omit.insert("model.language_model.layers.0.self_attn.v_proj.weight");
       },
       {},
       ErrorCode::kInconsistent,
       "missing tensor"},
      {"UnexpectedVProjOnFullKeqV",
       [](testing::Gemma4Shape& s) { s.force_v_proj_on_full = true; },
       {},
       ErrorCode::kInconsistent,
       "attention_k_eq_v"},
      {"WrongShape",
       [](testing::Gemma4Shape& s) {
         s.reshape = "model.language_model.layers.5.self_attn.k_proj.weight";
       },
       {},
       ErrorCode::kInconsistent,
       "has shape"},
      {"InvalidExpertCount",
       [](testing::Gemma4Shape& s) { s.active_experts = s.num_experts + 1; },
       {},
       ErrorCode::kInconsistent,
       "invalid Gemma 4 MoE"},
      {"FinalLayerNotFull",
       [](testing::Gemma4Shape& s) {
         s.layer_types.back() = "sliding_attention";
       },
       {},
       ErrorCode::kInconsistent,
       "final layer"},
      {"UnknownActivation",
       [](testing::Gemma4Shape& s) { s.hidden_activation = "swish_custom"; },
       {},
       ErrorCode::kUnsupported,
       "unsupported Gemma 4 activation"},
      {"UnclassifiedUnderVisionTowerPrefix",
       [](testing::Gemma4Shape& s) {
         s.extra_tensor = "model.vision_tower.unknown_layer.weight";
       },
       {},
       ErrorCode::kUnsupported,
       "unrecognized tensor"},
      {"UnclassifiedUnderEmbedVisionPrefix",
       [](testing::Gemma4Shape& s) {
         s.extra_tensor = "model.embed_vision.extra_proj.weight";
       },
       {},
       ErrorCode::kUnsupported,
       "unrecognized tensor"},
      {"UnsupportedVisionSelection", [](testing::Gemma4Shape&) {},
       ModelSelection{.entry_point = EntryPoint::kTextGeneration,
                      .extra_components = {ComponentKind::kVisionEncoder}},
       ErrorCode::kUnsupported, "vision"},
      {"MissingTokenizerPayload",
       [](testing::Gemma4Shape& s) { s.include_tokenizer_payload = false; },
       {},
       ErrorCode::kInconsistent,
       "tokenizer"},
  };

  for (const auto& row : cases) {
    SCOPED_TRACE(row.name);
    testing::TempDir dir;
    const ModelStore store = testing::open_store(dir.path());
    testing::Gemma4Shape shape;
    row.mutate(shape);
    auto model = publish_and_resolve(store, testing::gemma4_safetensors(shape),
                                     row.selection);
    ASSERT_FALSE(model);
    EXPECT_EQ(model.error().code, row.code);
    EXPECT_EQ(model.error().stage, Stage::kAdaptation);
    EXPECT_NE(model.error().detail.find(row.detail), std::string::npos)
        << model.error().detail;
  }
}

}  // namespace
}  // namespace metallm::models
