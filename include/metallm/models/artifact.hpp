#ifndef METALLM_MODELS_ARTIFACT_HPP_
#define METALLM_MODELS_ARTIFACT_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"
#include "metallm/models/store.hpp"

namespace metallm::models {

// Container formats with a reader. Each reader states its accepted profile
// in docs/architecture/model-acquisition-and-parsing.md and returns
// kUnsupported, naming the feature, for anything outside it.
enum class ContainerFormat : std::uint8_t {
  kGguf,
  kSafetensors,
  kPytorch,
  kOnnx,
  kCoreMl,
};

// ---------------------------------------------------------------------------
// Metadata.

struct MetadataValue {
  using Null = std::monostate;
  using Array = std::vector<MetadataValue>;
  std::variant<Null, bool, std::int64_t, std::uint64_t, double, std::string,
               Array>
      value;
  friend bool operator==(const MetadataValue&, const MetadataValue&) = default;
};

// Where a metadata entry was read. Keys keep their source spelling; JSON
// configuration keys are flattened with '.' and prefixed by the file path,
// e.g. "config.json:rope_scaling.factor".
struct MetadataEntry {
  enum class Origin : std::uint8_t {
    kGgufKeyValue,
    kSafetensorsHeader,
    kJsonAsset,
    kOnnxMetadataProps,
    kCoreMlMetadata,
  };
  std::string key;
  MetadataValue value;
  Origin origin;
  std::uint32_t file_index;  // Manifest file the entry came from.
  friend bool operator==(const MetadataEntry&, const MetadataEntry&) = default;
};

// ---------------------------------------------------------------------------
// Representations.

// Named tensors over shared storages. Tensor names are unique. Readers
// preserve source encodings, dimension order and packing carriers; auxiliary
// tensors (scales, zero points) remain separate entries.
struct TensorSet {
  std::vector<StorageRange> storages;
  std::vector<TensorDescriptor> tensors;

  // Index of the tensor with `name`, if present.
  std::optional<std::size_t> find(std::string_view name) const;
  friend bool operator==(const TensorSet&, const TensorSet&) = default;
};

struct OperatorSet {
  std::string domain;  // Empty means the default ONNX domain.
  std::int64_t version;
  friend bool operator==(const OperatorSet&, const OperatorSet&) = default;
};

// A dimension that is either a fixed extent or a named symbol.
using Dimension = std::variant<std::uint64_t, std::string>;

struct ValueInfo {
  std::string name;
  std::optional<Encoding> encoding;  // Absent for non-tensor or unknown types.
  std::optional<std::vector<Dimension>> shape;  // Absent when unranked.
  friend bool operator==(const ValueInfo&, const ValueInfo&) = default;
};

struct Attribute {
  std::string name;
  struct GraphRef {
    std::uint32_t graph;  // Index into GraphProgram::graphs.
    friend bool operator==(const GraphRef&, const GraphRef&) = default;
  };
  struct TensorRef {
    std::uint32_t tensor;  // Index into GraphProgram::tensors.
    friend bool operator==(const TensorRef&, const TensorRef&) = default;
  };
  std::variant<std::int64_t, double, std::string, std::vector<std::int64_t>,
               std::vector<double>, std::vector<std::string>, TensorRef,
               GraphRef, std::vector<GraphRef>>
      value;
  friend bool operator==(const Attribute&, const Attribute&) = default;
};

struct Node {
  std::string name;
  std::string domain;
  std::string op_type;
  std::vector<std::string> inputs;  // Empty string marks an omitted input.
  std::vector<std::string> outputs;
  std::vector<Attribute> attributes;
  friend bool operator==(const Node&, const Node&) = default;
};

struct Graph {
  std::string name;
  std::vector<Node> nodes;
  std::vector<ValueInfo> inputs;
  std::vector<ValueInfo> outputs;
  std::vector<ValueInfo> value_info;
  std::vector<std::uint32_t> initializers;  // Indices into tensors.
  friend bool operator==(const Graph&, const Graph&) = default;
};

struct Function {
  std::string domain;
  std::string name;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<std::string> attribute_names;
  std::vector<OperatorSet> opsets;
  std::vector<Node> nodes;
  friend bool operator==(const Function&, const Function&) = default;
};

// An operator graph. graphs[0] is the entry graph; nested graphs referenced
// by attributes follow. Initializer storages are embedded file ranges or
// external-data files resolved inside the artifact.
struct GraphProgram {
  std::string dialect;          // "onnx" or "coreml-mil".
  std::int64_t ir_version = 0;  // Dialect-specific IR version.
  std::string producer;
  std::vector<OperatorSet> opsets;
  std::vector<Graph> graphs;
  std::vector<Function> functions;
  TensorSet tensors;
  friend bool operator==(const GraphProgram&, const GraphProgram&) = default;
};

struct FeatureBinding {
  std::string name;
  enum class Kind : std::uint8_t {
    kMultiArray,
    kImage,
    kInt64,
    kDouble,
    kString,
    kDictionary,
    kSequence,
    kState,
  };
  Kind kind;
  std::optional<Encoding> encoding;
  std::optional<std::vector<Dimension>> shape;
  friend bool operator==(const FeatureBinding&,
                         const FeatureBinding&) = default;
};

// A program whose execution belongs to a framework runtime. Internal weights
// stay framework-owned. Bindings are absent when the form does not expose
// them without loading (compiled packages).
struct FrameworkProgram {
  enum class Framework : std::uint8_t { kCoreMl };
  enum class Form : std::uint8_t { kSpecification, kPackage, kCompiled };
  Framework framework;
  Form form;
  std::int64_t specification_version = 0;
  std::string model_type;  // e.g. "mlProgram", "neuralNetwork", "pipeline".
  std::vector<std::uint32_t> files;  // Manifest indices of package files.
  std::optional<std::vector<FeatureBinding>> inputs;
  std::optional<std::vector<FeatureBinding>> outputs;
  std::optional<std::vector<FeatureBinding>> states;
  friend bool operator==(const FrameworkProgram&,
                         const FrameworkProgram&) = default;
};

// ---------------------------------------------------------------------------
// The inspected artifact.

struct ParseLimits {
  std::uint64_t max_header_bytes = 256U << 20U;
  std::uint64_t max_metadata_entries = 1U << 20U;
  std::uint64_t max_string_bytes = 16U << 20U;
  std::uint64_t max_array_elements = 1U << 24U;
  std::uint32_t max_nesting_depth = 64;
  std::uint64_t max_tensors = 1U << 20U;
  std::uint64_t max_graph_nodes = 1U << 22U;
  std::uint64_t max_decoded_bytes = 1ULL << 30U;
};

// What inspection established about a published artifact: plain data that
// holds no lease and no mapping. Every storage, tensor, graph and file
// reference is in range for `manifest`, and every storage extent lies inside
// its file. This is what the catalog lists and what loading starts from.
struct ArtifactDescription {
  ArtifactManifest manifest;
  ContainerFormat format;
  std::vector<MetadataEntry> metadata;
  std::optional<TensorSet> tensors;  // Absent when not exposed.
  std::optional<GraphProgram> graph;
  std::optional<FrameworkProgram> framework;
  friend bool operator==(const ArtifactDescription&,
                         const ArtifactDescription&) = default;
};

// An ArtifactDescription bound to the artifact's lease and file mappings,
// for reading storage bytes. Copies share the backing owner, so storage
// views stay valid while any copy exists; while it exists the artifact
// cannot be deleted.
class ModelArtifact {
 public:
  const ArtifactDescription& description() const;
  const ArtifactManifest& manifest() const;
  ContainerFormat format() const;
  const std::vector<MetadataEntry>& metadata() const;

  const TensorSet* tensors() const;  // Null when not exposed.
  const GraphProgram* graph() const;
  const FrameworkProgram* framework() const;

  // Borrowed bytes of a raw storage in `set`. kUnsupported for storages that
  // need materialization.
  Result<std::span<const std::byte>> storage_bytes(const TensorSet& set,
                                                   std::uint32_t storage) const;

  // Decoded copy of a storage needing materialization, bounded by the
  // artifact's ParseLimits::max_decoded_bytes.
  Result<std::vector<std::byte>> materialize(const TensorSet& set,
                                             std::uint32_t storage) const;

  const ArtifactHandle& lease() const;

  struct State;
  explicit ModelArtifact(std::shared_ptr<const State> state);

 private:
  std::shared_ptr<const State> state_;
};

// Identifies the container, validates every file it uses and builds the
// artifact. Structural errors are kMalformed or kInconsistent; valid input
// outside a reader's profile is kUnsupported.
Result<ModelArtifact> inspect(const ArtifactHandle& artifact,
                              const ParseLimits& limits);

// An artifact's manifest and its recorded inspection outcome.
struct IndexedArtifact {
  ArtifactManifest manifest;
  Result<ArtifactDescription> inspection;  // Description or typed error.
};

// The model index: the inspection outcome recorded for an artifact under the
// store's index/ directory. Returns the recorded outcome when one exists for
// these limits and the current inspector version. Otherwise inspects the
// artifact under a lease held only for this call, records the outcome
// (description or inspection error) atomically, and returns it; a damaged or
// outdated record is rebuilt the same way. Holds no lease on return. The
// outer error is a store failure: kNotFound when the artifact is absent or
// being deleted.
Result<IndexedArtifact> describe(const ModelStore& store, const ArtifactId& id,
                                 const ParseLimits& limits);

}  // namespace metallm::models

#endif  // METALLM_MODELS_ARTIFACT_HPP_
