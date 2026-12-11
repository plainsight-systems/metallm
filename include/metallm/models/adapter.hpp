#ifndef METALLM_MODELS_ADAPTER_HPP_
#define METALLM_MODELS_ADAPTER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/artifact.hpp"

namespace metallm::models {

// Semantic role of a weight. Per-layer roles pair with a layer index.
enum class TensorRole : std::uint8_t {
  kTokenEmbedding,
  kOutputNorm,
  kOutputHead,
  kAttentionNorm,
  kQueryProjection,
  kKeyProjection,
  kValueProjection,
  kOutputProjection,
  kQueryNorm,
  kKeyNorm,
  kFeedForwardNorm,
  kGateProjection,
  kUpProjection,
  kDownProjection,
};

struct TensorBinding {
  TensorRole role;
  std::optional<std::uint32_t> layer;  // Absent for model-level roles.
  std::uint32_t tensor;                // Index into the artifact's TensorSet.
  // Logical shape outermost-first, e.g. [out_features, in_features].
  std::vector<std::uint64_t> logical_shape;
};

// How a layer mixes tokens, transforms features and what sequence state it
// keeps. Families add values here as adapters are introduced.
enum class MixerKind : std::uint8_t { kGroupedQueryAttention };
enum class FeedForwardKind : std::uint8_t { kGatedSilu };
enum class StateKind : std::uint8_t { kKeyValueCache };

struct LayerSpec {
  MixerKind mixer;
  FeedForwardKind feed_forward;
  StateKind state;
  std::uint32_t query_heads;
  std::uint32_t key_value_heads;
  std::uint32_t head_dimension;
  std::uint32_t feed_forward_dimension;
  bool query_key_norm;
};

struct RopeSpec {
  double theta;
  std::uint32_t dimension;  // Rotated dimensions per head.
  std::string scaling;      // Empty for none; otherwise the source's type.
};

// Tokenizer identity only; tokenization itself is owned by src/tokenizer/.
struct TokenizerSpec {
  enum class Source : std::uint8_t { kGgufMetadata, kTokenizerJson };
  Source source;
  std::string model;  // e.g. "gpt2" byte-level BPE.
  std::uint64_t vocabulary_size;
  std::vector<std::uint32_t> file_indices;  // Manifest files used.
  std::optional<std::uint32_t> bos_token;
  std::vector<std::uint32_t> eos_tokens;
  std::optional<std::uint32_t> chat_template_file;  // Manifest index.
  std::optional<std::string> chat_template_key;     // GGUF metadata key.
};

// What one sequence needs per layer for persistent state, before any
// execution implementation chooses an encoding.
struct StateGeometry {
  std::uint32_t layer;
  StateKind kind;
  std::uint32_t key_value_heads;
  std::uint32_t key_dimension;
  std::uint32_t value_dimension;
};

// The adapter's interpretation of an artifact as a computation. Invariants:
// every required role is bound exactly once per layer; bound tensor shapes
// agree with the configuration; tied output heads bind the embedding tensor
// and set `tied_output_head`.
// It refers to the artifact by its lease-free description; preparation
// leases the artifact when it maps weights.
struct ResolvedModel {
  ArtifactDescription artifact;
  std::string family;        // Adapter family, e.g. "qwen3".
  std::string architecture;  // Source spelling, e.g. "Qwen3ForCausalLM".
  std::uint64_t hidden_size;
  std::uint64_t vocabulary_size;
  std::uint64_t max_context;  // As declared by the source configuration.
  double norm_epsilon;
  RopeSpec rope;
  bool tied_output_head;
  std::vector<LayerSpec> layers;
  std::vector<TensorBinding> bindings;
  std::vector<StateGeometry> state;
  TokenizerSpec tokenizer;
};

// Interprets artifacts of one model family.
class ModelAdapter {
 public:
  virtual ~ModelAdapter() = default;
  virtual std::string_view family() const = 0;
  // True when the artifact declares an architecture this adapter owns.
  virtual bool claims(const ArtifactDescription& artifact) const = 0;
  // kUnsupported for claimed artifacts using unsupported features;
  // kInconsistent when tensors and configuration disagree.
  virtual Result<ResolvedModel> resolve(
      const ArtifactDescription& artifact) const = 0;
};

// The adapters known to the library. `default_adapters` contains the
// production adapters: currently the dense Qwen3 family.
class AdapterRegistry {
 public:
  static AdapterRegistry default_adapters();
  void add(std::shared_ptr<const ModelAdapter> adapter);

  // kUnsupported, naming the declared architecture, when no adapter claims
  // the artifact; kInconsistent if more than one does.
  Result<ResolvedModel> resolve(const ArtifactDescription& artifact) const;

 private:
  std::vector<std::shared_ptr<const ModelAdapter>> adapters_;
};

}  // namespace metallm::models

#endif  // METALLM_MODELS_ADAPTER_HPP_
