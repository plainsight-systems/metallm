#ifndef METALLM_MODELS_ADAPTER_HPP_
#define METALLM_MODELS_ADAPTER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/models/artifact.hpp"

namespace metallm::models {

// ---------------------------------------------------------------------------
// Component selection and inventory.

// Distinct functional subsystems carried by a model package.
enum class ComponentKind : std::uint8_t {
  kTextDecoder,
  kAuxiliaryEmbedding,    // e.g., Qwen4 PLE / n-gram embedding tables.
  kVisionEncoder,         // e.g., Qwen4 model.visual.*, Gemma 4 vision_tower.*.
  kMultimodalProjector,   // e.g., Gemma 4 model.embed_vision.*.
  kMultiTokenPrediction,  // e.g., Qwen4 mtp.*.
};

// Entry point selected for resolution.
enum class EntryPoint : std::uint8_t {
  kTextGeneration,
};

// Selects an entry point and any optional additional components. An empty
// `extra_components` resolves the entry point's required dependency closure
// (e.g., kTextDecoder plus required kAuxiliaryEmbedding for Qwen4).
struct ModelSelection {
  EntryPoint entry_point = EntryPoint::kTextGeneration;
  std::vector<ComponentKind> extra_components;
  friend bool operator==(const ModelSelection&,
                         const ModelSelection&) = default;
};

// Classification of every component present in the artifact. Every tensor in
// ArtifactDescription::tensors belongs to an entry here; unselected known
// components remain inspectable without being bound for execution.
struct ComponentInventory {
  ComponentKind kind;
  bool selected = false;
  std::string name;  // Component scope name, e.g. "language_model", "visual".
  std::vector<std::uint32_t> tensor_indices;  // Indices into TensorSet.
  std::vector<std::uint32_t> file_indices;    // Manifest file indices used.
  friend bool operator==(const ComponentInventory&,
                         const ComponentInventory&) = default;
};

// ---------------------------------------------------------------------------
// Configuration scope and effective-default provenance.

enum class ConfigOrigin : std::uint8_t {
  kExplicit,       // Present in source metadata or config asset.
  kFamilyDefault,  // Verified upstream family default when omitted or null.
  kDerived,        // Computed from other explicit or default parameters.
};

struct ConfigProvenance {
  std::string parameter;  // Semantic parameter name, e.g. "eos_tokens".
  ConfigOrigin origin;
  std::string source;  // Source key/scope or family default identifier.
  friend bool operator==(const ConfigProvenance&,
                         const ConfigProvenance&) = default;
};

// ---------------------------------------------------------------------------
// Typed layer operations: activations, norms, position encoding, mixers, FFN.

enum class ActivationKind : std::uint8_t {
  kSilu,
  kGeluPytorchTanh,
  kSigmoid,
};

struct NormSpec {
  enum class Kind : std::uint8_t {
    kRmsNorm,            // w * rms_norm(x)
    kRmsNormUnitOffset,  // (1 + w) * rms_norm(x)
    kRmsNormUnscaled,    // rms_norm(x) without learned scale tensor
    kRmsNormGated,       // w * rms_norm(x) * act(gate)
  };
  Kind kind = Kind::kRmsNorm;
  double epsilon = 1e-6;
  // Optional channel group size for grouped RMSNorm (e.g., Qwen4 HC/PLE).
  std::optional<std::uint32_t> group_size;
  // Required when kind == kRmsNormGated.
  std::optional<ActivationKind> gate_activation;
  friend bool operator==(const NormSpec&, const NormSpec&) = default;
};

struct RopeSpec {
  enum class ScalingKind : std::uint8_t {
    kDefault,
    kLinear,
    kYarn,
    kProportional,
    kMultiDimensional,
  };
  double theta = 10000.0;
  std::uint32_t dimension = 0;  // Rotated dimensions per head.
  double partial_rotary_factor = 1.0;
  ScalingKind scaling = ScalingKind::kDefault;
  // Non-empty for kMultiDimensional (e.g., Qwen4 M-RoPE [11, 11, 10]).
  std::vector<std::uint32_t> mrope_section;
  bool mrope_interleaved = false;
  friend bool operator==(const RopeSpec&, const RopeSpec&) = default;
};

struct AttentionMaskSpec {
  enum class Kind : std::uint8_t {
    kCausal,
    kSlidingWindowCausal,
  };
  Kind kind = Kind::kCausal;
  // Present iff kind == kSlidingWindowCausal.
  std::optional<std::uint64_t> sliding_window;
  friend bool operator==(const AttentionMaskSpec&,
                         const AttentionMaskSpec&) = default;
};

// Sparse attention token-selection indexer (e.g., Qwen4 QSA).
// `token_budget` is the maximum token budget and `selected_groups` is the
// compressed-group top-k count (`token_budget / compress_ratio`). Neither caps
// KV history retention.
struct SparseIndexerSpec {
  std::uint32_t num_heads = 0;
  std::uint32_t kv_heads = 1;
  std::uint32_t head_dimension = 0;
  std::uint32_t compress_ratio = 0;
  std::uint64_t token_budget = 0;
  std::uint64_t selected_groups = 0;
  NormSpec query_norm;
  NormSpec key_norm;
  friend bool operator==(const SparseIndexerSpec&,
                         const SparseIndexerSpec&) = default;
};

struct AttentionMixerSpec {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dimension = 0;
  double attention_scale = 0.0;  // Explicit QK scale (e.g. 1/sqrt(d) or 1.0).
  AttentionMaskSpec mask;
  RopeSpec rope;
  std::optional<NormSpec> query_norm;
  std::optional<NormSpec> key_norm;
  std::optional<NormSpec> value_norm;
  // Present when attention output is gated by a fused/projected gate (Qwen4).
  std::optional<ActivationKind> output_gate;
  // True when V reuses the K projection weight before K/V-specific norms and
  // RoPE (Gemma 4 full_attention with attention_k_eq_v). Sharing projection
  // weights does not imply shared runtime KV state.
  bool value_reuses_key_projection = false;
  std::optional<SparseIndexerSpec> sparse_indexer;
  // Present when a layer reuses another layer's KV cache semantically.
  std::optional<std::uint32_t> kv_source_layer;
  friend bool operator==(const AttentionMixerSpec&,
                         const AttentionMixerSpec&) = default;
};

// Recurrent linear attention mixer (Qwen4 Gated DeltaNet).
struct GatedDeltaNetMixerSpec {
  std::uint32_t key_heads = 0;
  std::uint32_t key_head_dimension = 0;
  std::uint32_t value_heads = 0;
  std::uint32_t value_head_dimension = 0;
  std::uint32_t conv_kernel_size = 0;
  ActivationKind conv_activation = ActivationKind::kSilu;
  NormSpec output_norm;  // kRmsNormGated.
  std::optional<Encoding> preferred_state_encoding;
  friend bool operator==(const GatedDeltaNetMixerSpec&,
                         const GatedDeltaNetMixerSpec&) = default;
};

using MixerSpec = std::variant<AttentionMixerSpec, GatedDeltaNetMixerSpec>;

struct DenseMlpSpec {
  std::uint64_t intermediate_size = 0;
  ActivationKind activation = ActivationKind::kSilu;
  bool gated = true;
  friend bool operator==(const DenseMlpSpec&, const DenseMlpSpec&) = default;
};

enum class RouterScoreFunction : std::uint8_t {
  kSoftmax,
};

struct RouterSpec {
  RouterScoreFunction score_function = RouterScoreFunction::kSoftmax;
  bool normalize_top_k = true;
  bool pre_scale_by_inv_sqrt_hidden = false;
  std::optional<NormSpec> input_norm;
  bool has_per_expert_scale = false;
  friend bool operator==(const RouterSpec&, const RouterSpec&) = default;
};

enum class ExpertLayout : std::uint8_t {
  kStacked3DFusedGateUp,  // [num_experts, 2 * intermediate, hidden]
  kPerExpertSeparate,
};

enum class SharedBranchTopology : std::uint8_t {
  kAdditiveParallel,  // Shared branch output added to routed output.
  kGatedParallel,     // Shared branch output gated by sigmoid(gate(x)).
};

struct SharedExpertBranchSpec {
  DenseMlpSpec mlp;
  SharedBranchTopology topology = SharedBranchTopology::kAdditiveParallel;
  std::optional<ActivationKind> gate_activation;
  std::optional<NormSpec> pre_norm;
  std::optional<NormSpec> post_norm;
  friend bool operator==(const SharedExpertBranchSpec&,
                         const SharedExpertBranchSpec&) = default;
};

struct MoeSpec {
  std::uint32_t num_experts = 0;
  std::uint32_t active_experts = 0;
  std::uint64_t expert_intermediate_size = 0;
  ActivationKind activation = ActivationKind::kSilu;
  ExpertLayout expert_layout = ExpertLayout::kStacked3DFusedGateUp;
  RouterSpec router;
  std::optional<NormSpec> routed_pre_norm;
  std::optional<NormSpec> routed_post_norm;
  std::optional<SharedExpertBranchSpec> shared_branch;
  friend bool operator==(const MoeSpec&, const MoeSpec&) = default;
};

using FeedForwardSpec = std::variant<DenseMlpSpec, MoeSpec>;

// Standard residual path around mixer and feed-forward sublayers.
struct StandardResidualSpec {
  NormSpec pre_mixer_norm;
  std::optional<NormSpec> post_mixer_norm;
  std::optional<NormSpec> pre_feed_forward_norm;
  std::optional<NormSpec> post_feed_forward_norm;
  bool has_layer_scalar = false;
  friend bool operator==(const StandardResidualSpec&,
                         const StandardResidualSpec&) = default;
};

// Multi-stream hyper-connection residual path (Qwen4).
struct HyperConnectionResidualSpec {
  std::uint32_t stream_count = 0;
  std::uint32_t low_rank = 0;
  std::uint64_t expanded_hidden_size = 0;
  NormSpec stream_norm;
  friend bool operator==(const HyperConnectionResidualSpec&,
                         const HyperConnectionResidualSpec&) = default;
};

using ResidualSpec =
    std::variant<StandardResidualSpec, HyperConnectionResidualSpec>;

// Per-layer n-gram embedding / PLE injection module (Qwen4).
// `reset_eos_token_id` is the text model's EOS token ID used to initialize and
// reset n-gram token history (distinct from generation stop-token sets).
struct NgramPleLayerSpec {
  std::uint32_t ngram_size = 0;
  std::uint32_t heads_per_ngram = 0;
  std::uint32_t num_heads = 0;       // (ngram_size - 1) * heads_per_ngram.
  std::uint32_t head_dimension = 0;  // embed_dimension / num_heads.
  std::uint64_t embed_dimension = 0;
  std::uint32_t num_shards = 0;        // split_ngram_parts.
  std::uint32_t conv_kernel_size = 0;  // ple_conv_kernel_size.
  std::uint32_t conv_dilation = 0;
  std::uint32_t reset_eos_token_id = 0;
  NormSpec key_norm;
  NormSpec query_norm;
  NormSpec conv_norm;
  friend bool operator==(const NgramPleLayerSpec&,
                         const NgramPleLayerSpec&) = default;
};

struct LayerSpec {
  std::uint32_t index = 0;
  MixerSpec mixer;
  FeedForwardSpec feed_forward;
  ResidualSpec residual;
  std::optional<NgramPleLayerSpec> auxiliary_embedding;
  friend bool operator==(const LayerSpec&, const LayerSpec&) = default;
};

struct OutputHeadSpec {
  std::optional<double> embedding_scale;
  std::optional<NormSpec> final_norm;
  std::optional<HyperConnectionResidualSpec> final_hyper_connection_mixer;
  bool tied_embedding = false;
  std::optional<double> logit_softcapping;
  friend bool operator==(const OutputHeadSpec&,
                         const OutputHeadSpec&) = default;
};

// Default generation/sampling settings declared by checkpoint metadata (for
// example, `generation_config.json`). Absent fields mean the checkpoint did
// not declare a default for that setting; library admission applies explicit
// deterministic fallbacks.
struct GenerationDefaultsSpec {
  std::optional<bool> do_sample;
  std::optional<float> temperature;
  std::optional<std::uint32_t> top_k;
  std::optional<float> top_p;
  friend bool operator==(const GenerationDefaultsSpec&,
                         const GenerationDefaultsSpec&) = default;
};

// ---------------------------------------------------------------------------
// Tensor bindings, views and quantization auxiliaries.

enum class TensorRole : std::uint8_t {
  // Model-level weights.
  kTokenEmbedding,
  kOutputNorm,
  kOutputHead,
  kOutputHcNorm,
  kOutputHcInputMixDown,
  kOutputHcInputMixUp,

  // Layer residual, norms and scalars.
  kAttentionNorm,
  kPostAttentionNorm,
  kFeedForwardNorm,
  kPostFeedForwardNorm,
  kRoutedFeedForwardPreNorm,
  kRoutedFeedForwardPostNorm,
  kSharedFeedForwardPostNorm,
  kLayerScalar,
  kAttentionHcNorm,
  kAttentionHcInputMixDown,
  kAttentionHcInputMixUp,
  kAttentionHcBlockInject,
  kMlpHcNorm,
  kMlpHcInputMixDown,
  kMlpHcInputMixUp,
  kMlpHcBlockInject,

  // Attention and sparse indexer weights.
  kQueryProjection,
  kQueryOutputGateProjection,
  kKeyProjection,
  kValueProjection,
  kOutputProjection,
  kQueryNorm,
  kKeyNorm,
  kIndexerQueryKeyProjection,
  kIndexerQueryNorm,
  kIndexerKeyNorm,

  // Gated DeltaNet linear attention weights.
  kLinearAttentionQkvProjection,
  kLinearAttentionZProjection,
  kLinearAttentionAProjection,
  kLinearAttentionBProjection,
  kLinearAttentionConvWeight,
  kLinearAttentionALog,
  kLinearAttentionDtBias,
  kLinearAttentionNorm,
  kLinearAttentionOutputProjection,

  // Dense and MoE feed-forward weights.
  kGateProjection,
  kUpProjection,
  kDownProjection,
  kMoeRouterWeight,
  kMoeRouterScale,
  kMoeRouterPerExpertScale,
  kMoeExpertsGateUpProjection,
  kMoeExpertsDownProjection,
  kSharedExpertGateProjection,
  kSharedExpertUpProjection,
  kSharedExpertDownProjection,
  kSharedExpertGateWeight,

  // Auxiliary PLE / n-gram embedding weights and index tables.
  kPleKeyProjection,
  kPleValueProjection,
  kPleKeyNorm,
  kPleQueryNorm,
  kPleConvNorm,
  kPleConvWeight,
  kPleLayerMultipliers,
  kPleNgramHeadOffsets,
  kPleNgramHeadVocabSizes,
  kPleNgramEmbeddingShard,
};

// Contiguous sub-slice of a fused source tensor in logical element coordinates.
struct ContiguousSliceView {
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint64_t> extents;
  friend bool operator==(const ContiguousSliceView&,
                         const ContiguousSliceView&) = default;
};

// Periodically interleaved blocks along one axis of a fused tensor. Block h
// (0 <= h < block_count) addresses source indices
// [initial_offset + h * block_stride,
//  initial_offset + h * block_stride + block_extent) along `axis`.
struct InterleavedBlockView {
  std::uint32_t axis = 0;
  std::uint64_t block_count = 0;
  std::uint64_t block_stride = 0;
  std::uint64_t initial_offset = 0;
  std::uint64_t block_extent = 0;
  friend bool operator==(const InterleavedBlockView&,
                         const InterleavedBlockView&) = default;
};

using TensorView = std::variant<ContiguousSliceView, InterleavedBlockView>;

// Named auxiliary tensor associated with a primary weight (e.g., quantization
// scales or zero points).
struct AuxiliaryTensorRef {
  enum class Kind : std::uint8_t {
    kScale,
    kZeroPoint,
    kGroupIndex,
  };
  Kind kind = Kind::kScale;
  std::string name;          // Stable input name for transforms, e.g. "scale".
  std::uint32_t tensor = 0;  // Index into ArtifactDescription::tensors.
  friend bool operator==(const AuxiliaryTensorRef&,
                         const AuxiliaryTensorRef&) = default;
};

// Semantic binding of one weight role. Required bindings are unique by
// (component, role, layer, group). Logical shape is outermost-first and stays
// distinct from physical storage packing.
struct TensorBinding {
  ComponentKind component = ComponentKind::kTextDecoder;
  TensorRole role;
  std::optional<std::uint32_t> layer;  // Absent for model-level roles.
  std::optional<std::uint32_t> group;  // Expert index or auxiliary shard ID.
  std::uint32_t tensor = 0;  // Index into ArtifactDescription::tensors.
  std::vector<std::uint64_t> logical_shape;
  std::optional<TensorView> view;
  // Explicit index into ResolvedModel::bindings when sharing another binding's
  // physical weight (e.g., tied lm_head or Gemma 4 full-attention K/V).
  std::optional<std::uint32_t> alias_of_binding;
  std::vector<AuxiliaryTensorRef> auxiliaries;
  friend bool operator==(const TensorBinding&, const TensorBinding&) = default;
};

// ---------------------------------------------------------------------------
// Persistent sequence state descriptors.

enum class StateRole : std::uint8_t {
  kKeyValueCache,
  kRecurrentMatrix,
  kConvolutionHistory,
  kIndexerCompressedKeys,
  kIndexerTail,
  kNgramTokenHistory,
};

enum class StateResetPolicy : std::uint8_t {
  kZeroFill,
  kEosTokenFill,
};

struct FullHistoryKvState {
  std::uint32_t key_value_heads = 0;
  std::uint32_t key_dimension = 0;
  std::uint32_t value_dimension = 0;
  bool distinct_k_and_v = true;
  friend bool operator==(const FullHistoryKvState&,
                         const FullHistoryKvState&) = default;
};

struct SlidingWindowKvState {
  std::uint32_t key_value_heads = 0;
  std::uint32_t key_dimension = 0;
  std::uint32_t value_dimension = 0;
  std::uint64_t window_tokens = 0;
  bool distinct_k_and_v = true;
  friend bool operator==(const SlidingWindowKvState&,
                         const SlidingWindowKvState&) = default;
};

struct CompressedHistoryState {
  std::uint32_t heads = 0;
  std::uint32_t dimension = 0;
  std::uint32_t compress_ratio = 0;
  friend bool operator==(const CompressedHistoryState&,
                         const CompressedHistoryState&) = default;
};

struct FixedTensorState {
  std::vector<std::uint64_t> shape;
  std::optional<Encoding> preferred_encoding;
  friend bool operator==(const FixedTensorState&,
                         const FixedTensorState&) = default;
};

using StateGeometrySpec =
    std::variant<FullHistoryKvState, SlidingWindowKvState,
                 CompressedHistoryState, FixedTensorState>;

// One persistent state object owned by a layer for a single sequence, before
// any execution implementation chooses its physical encoding or alignment.
struct StateSpec {
  std::uint32_t id = 0;  // Stable unique ID within ResolvedModel::state.
  ComponentKind component = ComponentKind::kTextDecoder;
  std::uint32_t layer = 0;
  StateRole role;
  StateResetPolicy reset = StateResetPolicy::kZeroFill;
  // Present when reset == StateResetPolicy::kEosTokenFill.
  std::optional<std::uint32_t> reset_token_id;
  StateGeometrySpec geometry;
  // Present only when this state semantically aliases another StateSpec::id.
  std::optional<std::uint32_t> alias_of_state;
  friend bool operator==(const StateSpec&, const StateSpec&) = default;
};

// ---------------------------------------------------------------------------
// Tokenizer identity.

// Tokenizer identity only; tokenization itself is owned by src/tokenizer/.
struct TokenizerSpec {
  enum class Source : std::uint8_t {
    kGgufMetadata,
    kTokenizerJson,
    kVocabAndMerges,
    kSentencePiece,
    kTiktokenCustom,
  };
  Source source;
  std::string model;  // e.g. "gpt2", "Qwen4Tokenizer", "GemmaTokenizer".
  std::uint64_t vocabulary_size = 0;
  std::vector<std::uint32_t> file_indices;         // Primary manifest files.
  std::vector<std::uint32_t> compat_file_indices;  // Compat tokenizer files.
  std::optional<std::uint32_t> bos_token;
  std::optional<std::uint32_t> pad_token;
  std::vector<std::uint32_t> eos_tokens;
  std::optional<std::uint32_t> chat_template_file;  // Manifest index.
  std::optional<std::string> chat_template_key;     // GGUF metadata key.
  friend bool operator==(const TokenizerSpec&, const TokenizerSpec&) = default;
};

// ---------------------------------------------------------------------------
// Resolved model and adapters.

// The adapter's interpretation of an artifact for one ModelSelection.
// Invariants:
//  - Every tensor in `artifact.tensors` is classified into `components`
//    (selected or unselected); unknown tensors fail resolution.
//  - Every required binding for the selected components is unique by
//    (component, role, layer, group) and agrees with configuration shapes and
//    view bounds.
//  - Every StateSpec has a unique `id`, valid `layer`, and any `alias_of_state`
//    refers to a prior compatible StateSpec.
//  - Holds the lease-free ArtifactDescription; preparation leases the artifact
//    when mapping weights.
struct ResolvedModel {
  ArtifactDescription artifact;
  ModelSelection selection;
  std::string family;  // Adapter family, e.g. "qwen3", "qwen4_moe", "gemma4".
  std::string architecture;  // Source spelling, e.g. "Qwen3ForCausalLM".
  std::uint64_t hidden_size = 0;
  std::uint64_t vocabulary_size = 0;
  std::uint64_t max_context = 0;  // As declared by the source configuration.
  OutputHeadSpec output;
  std::vector<ComponentInventory> components;
  std::vector<ConfigProvenance> config_provenance;
  std::vector<LayerSpec> layers;
  std::vector<TensorBinding> bindings;
  std::vector<StateSpec> state;
  TokenizerSpec tokenizer;
  GenerationDefaultsSpec generation_defaults{};
};

// Interprets artifacts of one model family.
class ModelAdapter {
 public:
  virtual ~ModelAdapter() = default;
  virtual std::string_view family() const = 0;
  // True when the artifact declares an architecture this adapter owns.
  virtual bool claims(const ArtifactDescription& artifact) const = 0;
  // kUnsupported for claimed artifacts using unsupported features or
  // selections; kInconsistent when tensors and configuration disagree.
  virtual Result<ResolvedModel> resolve(
      const ArtifactDescription& artifact,
      const ModelSelection& selection) const = 0;
};

// The adapters known to the library. `default_adapters` contains the
// production adapters: Qwen3, Qwen4 MoE and Gemma 4.
class AdapterRegistry {
 public:
  static AdapterRegistry default_adapters();
  void add(std::shared_ptr<const ModelAdapter> adapter);

  // Resolves with the default text-generation selection.
  Result<ResolvedModel> resolve(const ArtifactDescription& artifact) const;

  // kUnsupported, naming the declared architecture, when no adapter claims
  // the artifact; kInconsistent if more than one does.
  Result<ResolvedModel> resolve(const ArtifactDescription& artifact,
                                const ModelSelection& selection) const;

 private:
  std::vector<std::shared_ptr<const ModelAdapter>> adapters_;
};

}  // namespace metallm::models

#endif  // METALLM_MODELS_ADAPTER_HPP_
