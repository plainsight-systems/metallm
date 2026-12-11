// ONNX inspection: ModelProto → GraphProgram.
//
// Accepted profile (docs/architecture/model-acquisition-and-parsing.md):
// ModelProto with nested graphs, local functions and external data inside the
// artifact. Outside it, with kUnsupported: sparse tensors, string tensors,
// segmented tensors, TENSORS/TYPE_PROTO attributes, attribute references,
// training info, typed data split over several fields, and UINT2/INT2.
//
// Nested graphs are parsed from a work queue rather than by recursion, so the
// depth of untrusted input never reaches the call stack; it is bounded by
// ParseLimits::max_nesting_depth.

#include <charconv>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/protobuf.hpp"
#include "models/formats/onnx/onnx_internal.hpp"
#include "models/formats/onnx/proto_fields.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats {

namespace {

using internal::ProtoField;
using internal::ProtoReader;
using onnx::AttributeType;
using WireType = ProtoField::WireType;

std::optional<std::uint64_t> parse_decimal(std::string_view text) {
  if (text.empty()) {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc() || ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

class OnnxParser {
 public:
  OnnxParser(InspectionContext& context, std::uint32_t file_index,
             std::span<const std::byte> file)
      : context_(context),
        limits_(context.limits()),
        file_index_(file_index),
        path_(context.manifest().files[file_index].path),
        file_(file) {}

  Result<ReaderOutput> run();

 private:
  struct GraphTask {
    std::uint32_t index;
    std::span<const std::byte> bytes;
    std::uint64_t offset;
    std::uint32_t depth;
  };

  ProtoReader reader(std::span<const std::byte> bytes,
                     std::uint64_t offset) const {
    return {bytes, offset, Stage::kInspection, path_};
  }
  ProtoReader nested(const ProtoReader& parent, const ProtoField& field,
                     bool& ok) const {
    ok = field.wire_type == WireType::kLengthDelimited;
    return parent.nested(field);
  }
  std::unexpected<Error> error(ErrorCode code, std::string detail) const {
    return context_.error(code, std::move(detail), file_index_);
  }
  Result<std::string> text(const ProtoReader& r, const ProtoField& f) const {
    return proto::string_field(r, f, limits_.max_string_bytes);
  }

  Result<void> parse_model();
  Result<OperatorSet> parse_opset(const ProtoReader& parent,
                                  const ProtoField& field);
  Result<std::pair<std::string, std::string>> parse_entry(
      const ProtoReader& parent, const ProtoField& field);
  Result<void> parse_graph(const GraphTask& task);
  Result<Node> parse_node(const ProtoReader& parent, const ProtoField& field,
                          std::uint32_t depth, const std::string& scope);
  Result<Attribute> parse_attribute(const ProtoReader& parent,
                                    const ProtoField& field,
                                    std::uint32_t depth,
                                    const std::string& scope);
  Result<ValueInfo> parse_value_info(const ProtoReader& parent,
                                     const ProtoField& field);
  Result<std::uint32_t> parse_tensor(const ProtoReader& parent,
                                     const ProtoField& field,
                                     const std::string& fallback_name);
  Result<Function> parse_function(const ProtoReader& parent,
                                  const ProtoField& field);
  Result<std::uint32_t> enqueue_graph(const ProtoReader& parent,
                                      const ProtoField& field,
                                      std::uint32_t depth);
  Result<void> count_node();

  InspectionContext& context_;
  const ParseLimits& limits_;
  std::uint32_t file_index_;
  std::string path_;
  std::span<const std::byte> file_;
  GraphProgram program_;
  std::vector<MetadataEntry> metadata_;
  // Tensor name → the scope (graph index, or kFunctionScope) defining it.
  // TensorSet names are program-wide, so a name reused in another scope
  // cannot be represented.
  static constexpr std::uint32_t kFunctionScope = UINT32_MAX;
  std::unordered_map<std::string, std::uint32_t> tensor_scopes_;
  std::uint32_t current_scope_ = 0;
  std::deque<GraphTask> pending_;
  std::uint64_t node_count_ = 0;
};

Result<ReaderOutput> OnnxParser::run() {
  program_.dialect = "onnx";
  if (auto ok = parse_model(); !ok) {
    return std::unexpected(ok.error());
  }
  while (!pending_.empty()) {
    const GraphTask task = pending_.front();
    pending_.pop_front();
    if (auto ok = parse_graph(task); !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (auto ok = append_repository_assets(context_, metadata_); !ok) {
    return std::unexpected(ok.error());
  }
  return ReaderOutput{.format = ContainerFormat::kOnnx,
                      .metadata = std::move(metadata_),
                      .tensors = std::nullopt,
                      .graph = std::move(program_),
                      .framework = std::nullopt};
}

Result<void> OnnxParser::count_node() {
  if (++node_count_ > limits_.max_graph_nodes) {
    return error(ErrorCode::kLimitExceeded, "graph exceeds the node limit");
  }
  return {};
}

Result<void> OnnxParser::parse_model() {
  ProtoReader r = reader(file_, 0);
  bool has_graph = false;
  std::string producer_version;
  while (!r.done()) {
    auto field = r.next();
    if (!field) {
      return std::unexpected(field.error());
    }
    switch (field->number) {
      case onnx::kModelIrVersion: {
        auto value = proto::varint_field(r, *field);
        if (!value) {
          return std::unexpected(value.error());
        }
        program_.ir_version = proto::signed_from_varint(*value);
        break;
      }
      case onnx::kModelProducerName:
      case onnx::kModelProducerVersion: {
        auto value = text(r, *field);
        if (!value) {
          return std::unexpected(value.error());
        }
        (field->number == onnx::kModelProducerName ? program_.producer
                                                   : producer_version) =
            std::move(*value);
        break;
      }
      case onnx::kModelGraph: {
        if (has_graph) {
          return error(ErrorCode::kUnsupported,
                       "ModelProto repeats its graph field");
        }
        has_graph = true;
        auto index = enqueue_graph(r, *field, 1);
        if (!index) {
          return std::unexpected(index.error());
        }
        break;
      }
      case onnx::kModelOpsetImport: {
        auto opset = parse_opset(r, *field);
        if (!opset) {
          return std::unexpected(opset.error());
        }
        program_.opsets.push_back(std::move(*opset));
        break;
      }
      case onnx::kModelMetadataProps: {
        auto entry = parse_entry(r, *field);
        if (!entry) {
          return std::unexpected(entry.error());
        }
        if (metadata_.size() >= limits_.max_metadata_entries) {
          return error(ErrorCode::kLimitExceeded, "too many metadata entries");
        }
        metadata_.push_back(
            MetadataEntry{.key = std::move(entry->first),
                          .value = MetadataValue{std::move(entry->second)},
                          .origin = MetadataEntry::Origin::kOnnxMetadataProps,
                          .file_index = file_index_});
        break;
      }
      case onnx::kModelTrainingInfo:
        return error(ErrorCode::kUnsupported,
                     "ONNX training info is not supported");
      case onnx::kModelFunctions: {
        auto function = parse_function(r, *field);
        if (!function) {
          return std::unexpected(function.error());
        }
        program_.functions.push_back(std::move(*function));
        break;
      }
      default:
        break;  // doc_string, domain, model_version, configuration.
    }
  }
  if (!has_graph) {
    return error(ErrorCode::kMalformed, "ModelProto has no graph");
  }
  if (!producer_version.empty()) {
    program_.producer +=
        program_.producer.empty() ? producer_version : " " + producer_version;
  }
  return {};
}

Result<OperatorSet> OnnxParser::parse_opset(const ProtoReader& parent,
                                            const ProtoField& field) {
  current_scope_ = kFunctionScope;
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("opset_import is not a message");
  }
  OperatorSet opset{.domain = {}, .version = 0};
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == onnx::kOpsetDomain) {
      auto value = text(r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      opset.domain = std::move(*value);
    } else if (f->number == onnx::kOpsetVersion) {
      auto value = proto::varint_field(r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      opset.version = proto::signed_from_varint(*value);
    }
  }
  return opset;
}

Result<std::pair<std::string, std::string>> OnnxParser::parse_entry(
    const ProtoReader& parent, const ProtoField& field) {
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("string entry is not a message");
  }
  std::pair<std::string, std::string> entry;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == onnx::kEntryKey || f->number == onnx::kEntryValue) {
      auto value = text(r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      (f->number == onnx::kEntryKey ? entry.first : entry.second) =
          std::move(*value);
    }
  }
  return entry;
}

Result<std::uint32_t> OnnxParser::enqueue_graph(const ProtoReader& parent,
                                                const ProtoField& field,
                                                std::uint32_t depth) {
  if (field.wire_type != WireType::kLengthDelimited) {
    return parent.malformed("graph is not a message");
  }
  if (depth > limits_.max_nesting_depth) {
    return error(ErrorCode::kLimitExceeded,
                 "nested graphs exceed the nesting limit");
  }
  if (program_.graphs.size() >= limits_.max_graph_nodes) {
    return error(ErrorCode::kLimitExceeded, "too many graphs");
  }
  const auto index = static_cast<std::uint32_t>(program_.graphs.size());
  program_.graphs.emplace_back();
  pending_.push_back(GraphTask{.index = index,
                               .bytes = field.bytes,
                               .offset = field.offset,
                               .depth = depth});
  return index;
}

Result<void> OnnxParser::parse_graph(const GraphTask& task) {
  ProtoReader r = reader(task.bytes, task.offset);
  Graph graph;
  current_scope_ = task.index;
  const std::string scope = "g" + std::to_string(task.index);
  while (!r.done()) {
    auto field = r.next();
    if (!field) {
      return std::unexpected(field.error());
    }
    switch (field->number) {
      case onnx::kGraphNode: {
        auto node =
            parse_node(r, *field, task.depth,
                       scope + "/n" + std::to_string(graph.nodes.size()));
        if (!node) {
          return std::unexpected(node.error());
        }
        graph.nodes.push_back(std::move(*node));
        break;
      }
      case onnx::kGraphName: {
        auto value = text(r, *field);
        if (!value) {
          return std::unexpected(value.error());
        }
        graph.name = std::move(*value);
        break;
      }
      case onnx::kGraphInitializer: {
        auto tensor = parse_tensor(r, *field, {});
        if (!tensor) {
          return std::unexpected(tensor.error());
        }
        graph.initializers.push_back(*tensor);
        break;
      }
      case onnx::kGraphInput:
      case onnx::kGraphOutput:
      case onnx::kGraphValueInfo: {
        auto info = parse_value_info(r, *field);
        if (!info) {
          return std::unexpected(info.error());
        }
        (field->number == onnx::kGraphInput
             ? graph.inputs
             : (field->number == onnx::kGraphOutput ? graph.outputs
                                                    : graph.value_info))
            .push_back(std::move(*info));
        break;
      }
      case onnx::kGraphSparseInitializer:
        return error(ErrorCode::kUnsupported,
                     "sparse initializers are not supported");
      default:
        break;  // doc_string, quantization_annotation, metadata_props.
    }
  }
  program_.graphs[task.index] = std::move(graph);
  return {};
}

Result<Node> OnnxParser::parse_node(const ProtoReader& parent,
                                    const ProtoField& field,
                                    std::uint32_t depth,
                                    const std::string& scope) {
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("node is not a message");
  }
  if (auto counted = count_node(); !counted) {
    return std::unexpected(counted.error());
  }
  Node node;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    switch (f->number) {
      case onnx::kNodeInput:
      case onnx::kNodeOutput: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        auto& list = f->number == onnx::kNodeInput ? node.inputs : node.outputs;
        if (list.size() >= limits_.max_array_elements) {
          return error(ErrorCode::kLimitExceeded, "node has too many values");
        }
        list.push_back(std::move(*value));
        break;
      }
      case onnx::kNodeName:
      case onnx::kNodeOpType:
      case onnx::kNodeDomain: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        (f->number == onnx::kNodeName
             ? node.name
             : (f->number == onnx::kNodeOpType ? node.op_type : node.domain)) =
            std::move(*value);
        break;
      }
      case onnx::kNodeAttribute: {
        auto attribute = parse_attribute(r, *f, depth, scope);
        if (!attribute) {
          return std::unexpected(attribute.error());
        }
        node.attributes.push_back(std::move(*attribute));
        break;
      }
      default:
        break;  // doc_string, overload, metadata_props, device configs.
    }
  }
  return node;
}

Result<Attribute> OnnxParser::parse_attribute(const ProtoReader& parent,
                                              const ProtoField& field,
                                              std::uint32_t depth,
                                              const std::string& scope) {
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("attribute is not a message");
  }
  std::string name;
  std::optional<std::uint64_t> declared;
  std::optional<std::uint64_t> f_bits;
  std::optional<std::uint64_t> i_value;
  std::optional<std::string> s_value;
  std::optional<ProtoField> t_field;
  std::optional<ProtoField> g_field;
  std::vector<std::uint64_t> floats;
  std::vector<std::uint64_t> ints;
  std::vector<std::string> strings;
  std::vector<ProtoField> graph_fields;
  bool has_floats = false;
  bool has_ints = false;
  bool has_strings = false;
  std::optional<std::string> unsupported;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    Result<void> step{};
    switch (f->number) {
      case onnx::kAttrName: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        name = std::move(*value);
        break;
      }
      case onnx::kAttrType: {
        auto value = proto::varint_field(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        declared = *value;
        break;
      }
      case onnx::kAttrRefAttrName:
        unsupported = "attribute references (ref_attr_name)";
        break;
      case onnx::kAttrF:
        step = proto::expect_wire(r, *f, WireType::kFixed32);
        f_bits = f->varint;
        break;
      case onnx::kAttrI: {
        auto value = proto::varint_field(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        i_value = *value;
        break;
      }
      case onnx::kAttrS: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        s_value = std::move(*value);
        break;
      }
      case onnx::kAttrT:
        t_field = *f;
        break;
      case onnx::kAttrG:
        g_field = *f;
        break;
      case onnx::kAttrFloats:
        has_floats = true;
        step =
            proto::append_fixed(r, *f, 4, limits_.max_array_elements, floats);
        break;
      case onnx::kAttrInts:
        has_ints = true;
        step = proto::append_varints(r, *f, limits_.max_array_elements, ints);
        break;
      case onnx::kAttrStrings: {
        has_strings = true;
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        if (strings.size() >= limits_.max_array_elements) {
          return error(ErrorCode::kLimitExceeded,
                       "attribute has too many strings");
        }
        strings.push_back(std::move(*value));
        break;
      }
      case onnx::kAttrGraphs:
        graph_fields.push_back(*f);
        break;
      case onnx::kAttrTensors:
        unsupported = "TENSORS attributes";
        break;
      case onnx::kAttrSparseTensor:
      case onnx::kAttrSparseTensors:
        unsupported = "sparse tensor attributes";
        break;
      case onnx::kAttrTp:
      case onnx::kAttrTypeProtos:
        unsupported = "TYPE_PROTO attributes";
        break;
      default:
        break;  // doc_string.
    }
    if (!step) {
      return std::unexpected(step.error());
    }
  }
  if (unsupported) {
    return error(ErrorCode::kUnsupported,
                 "attribute " + name + " uses " + *unsupported);
  }
  // Producers before IR version 3 may omit the type; infer it from the one
  // value field that is present.
  AttributeType type = AttributeType::kUndefined;
  if (declared) {
    if (*declared > static_cast<std::uint64_t>(AttributeType::kTypeProtos)) {
      return error(ErrorCode::kMalformed,
                   "attribute " + name + " has an unknown type");
    }
    type = static_cast<AttributeType>(*declared);
  } else if (f_bits) {
    type = AttributeType::kFloat;
  } else if (i_value) {
    type = AttributeType::kInt;
  } else if (s_value) {
    type = AttributeType::kString;
  } else if (t_field) {
    type = AttributeType::kTensor;
  } else if (g_field) {
    type = AttributeType::kGraph;
  } else if (has_floats) {
    type = AttributeType::kFloats;
  } else if (has_ints) {
    type = AttributeType::kInts;
  } else if (has_strings) {
    type = AttributeType::kStrings;
  } else if (!graph_fields.empty()) {
    type = AttributeType::kGraphs;
  }
  Attribute attribute{.name = name, .value = std::int64_t{0}};
  const auto missing = [&] {
    return error(ErrorCode::kMalformed,
                 "attribute " + name + " has no value for its type");
  };
  switch (type) {
    case AttributeType::kFloat:
      if (!f_bits) {
        return missing();
      }
      attribute.value = proto::float_from_bits(*f_bits);
      break;
    case AttributeType::kInt:
      attribute.value = proto::signed_from_varint(i_value.value_or(0));
      break;
    case AttributeType::kString:
      attribute.value = s_value.value_or(std::string{});
      break;
    case AttributeType::kTensor: {
      if (!t_field) {
        return missing();
      }
      auto tensor = parse_tensor(r, *t_field, "#" + scope + "/" + name);
      if (!tensor) {
        return std::unexpected(tensor.error());
      }
      attribute.value = Attribute::TensorRef{*tensor};
      break;
    }
    case AttributeType::kGraph: {
      if (!g_field) {
        return missing();
      }
      auto index = enqueue_graph(r, *g_field, depth + 1);
      if (!index) {
        return std::unexpected(index.error());
      }
      attribute.value = Attribute::GraphRef{*index};
      break;
    }
    case AttributeType::kFloats: {
      std::vector<double> values;
      values.reserve(floats.size());
      for (const std::uint64_t bits : floats) {
        values.push_back(proto::float_from_bits(bits));
      }
      attribute.value = std::move(values);
      break;
    }
    case AttributeType::kInts: {
      std::vector<std::int64_t> values;
      values.reserve(ints.size());
      for (const std::uint64_t value : ints) {
        values.push_back(proto::signed_from_varint(value));
      }
      attribute.value = std::move(values);
      break;
    }
    case AttributeType::kStrings:
      attribute.value = std::move(strings);
      break;
    case AttributeType::kGraphs: {
      std::vector<Attribute::GraphRef> refs;
      refs.reserve(graph_fields.size());
      for (const ProtoField& g : graph_fields) {
        auto index = enqueue_graph(r, g, depth + 1);
        if (!index) {
          return std::unexpected(index.error());
        }
        refs.push_back(Attribute::GraphRef{*index});
      }
      attribute.value = std::move(refs);
      break;
    }
    case AttributeType::kTensors:
    case AttributeType::kSparseTensor:
    case AttributeType::kSparseTensors:
    case AttributeType::kTypeProto:
    case AttributeType::kTypeProtos:
      return error(ErrorCode::kUnsupported,
                   "attribute " + name + " has an unsupported type");
    case AttributeType::kUndefined:
      return missing();
  }
  return attribute;
}

Result<ValueInfo> OnnxParser::parse_value_info(const ProtoReader& parent,
                                               const ProtoField& field) {
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("value info is not a message");
  }
  ValueInfo info{.name = {}, .encoding = std::nullopt, .shape = std::nullopt};
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == onnx::kValueInfoName) {
      auto value = text(r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      info.name = std::move(*value);
      continue;
    }
    if (f->number != onnx::kValueInfoType) {
      continue;
    }
    // TypeProto: only tensor types carry an encoding and shape here; other
    // kinds (sequence, map, optional, sparse, opaque) are left absent, so
    // their nesting is never descended.
    ProtoReader type = nested(r, *f, ok);
    if (!ok) {
      return r.malformed("type is not a message");
    }
    while (!type.done()) {
      auto tf = type.next();
      if (!tf) {
        return std::unexpected(tf.error());
      }
      if (tf->number != onnx::kTypeTensor) {
        continue;
      }
      ProtoReader tensor = nested(type, *tf, ok);
      if (!ok) {
        return type.malformed("tensor type is not a message");
      }
      while (!tensor.done()) {
        auto ttf = tensor.next();
        if (!ttf) {
          return std::unexpected(ttf.error());
        }
        if (ttf->number == onnx::kTensorTypeElem) {
          auto elem = proto::varint_field(tensor, *ttf);
          if (!elem) {
            return std::unexpected(elem.error());
          }
          info.encoding = onnx::encoding_of(*elem);
        } else if (ttf->number == onnx::kTensorTypeShape) {
          ProtoReader shape = nested(tensor, *ttf, ok);
          if (!ok) {
            return tensor.malformed("shape is not a message");
          }
          std::vector<Dimension> dims;
          while (!shape.done()) {
            auto sf = shape.next();
            if (!sf) {
              return std::unexpected(sf.error());
            }
            if (sf->number != onnx::kShapeDim) {
              continue;
            }
            ProtoReader dim = nested(shape, *sf, ok);
            if (!ok) {
              return shape.malformed("dimension is not a message");
            }
            if (dims.size() >= limits_.max_array_elements) {
              return error(ErrorCode::kLimitExceeded, "shape is too long");
            }
            // A dimension with neither value nor parameter is an unnamed
            // symbol, represented by the empty name.
            Dimension value = std::string{};
            while (!dim.done()) {
              auto df = dim.next();
              if (!df) {
                return std::unexpected(df.error());
              }
              if (df->number == onnx::kDimValue) {
                auto extent = proto::varint_field(dim, *df);
                if (!extent) {
                  return std::unexpected(extent.error());
                }
                if (proto::signed_from_varint(*extent) < 0) {
                  return dim.malformed("negative dimension");
                }
                value = *extent;
              } else if (df->number == onnx::kDimParam) {
                auto param = text(dim, *df);
                if (!param) {
                  return std::unexpected(param.error());
                }
                value = std::move(*param);
              }
            }
            dims.push_back(std::move(value));
          }
          info.shape = std::move(dims);
        }
      }
    }
  }
  return info;
}

Result<std::uint32_t> OnnxParser::parse_tensor(
    const ProtoReader& parent, const ProtoField& field,
    const std::string& fallback_name) {
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("tensor is not a message");
  }
  std::vector<std::uint64_t> dims;
  std::optional<std::uint64_t> data_type;
  std::string name;
  std::optional<ProtoField> data;
  std::uint32_t data_fields = 0;
  bool repeated_data = false;
  std::vector<std::pair<std::string, std::string>> external;
  std::uint64_t location = 0;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    switch (f->number) {
      case onnx::kTensorDims:
        if (auto step = proto::append_varints(
                r, *f, TensorDescriptor::kMaxTensorRank + 1, dims);
            !step) {
          if (step.error().code == ErrorCode::kLimitExceeded) {
            return error(ErrorCode::kUnsupported,
                         "tensor rank exceeds " +
                             std::to_string(TensorDescriptor::kMaxTensorRank));
          }
          return std::unexpected(step.error());
        }
        break;
      case onnx::kTensorDataType: {
        auto value = proto::varint_field(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        data_type = *value;
        break;
      }
      case onnx::kTensorSegment:
        return error(ErrorCode::kUnsupported,
                     "segmented tensors are not supported");
      case onnx::kTensorStringData:
        return error(ErrorCode::kUnsupported,
                     "string tensors are not supported");
      case onnx::kTensorName: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        name = std::move(*value);
        break;
      }
      case onnx::kTensorFloatData:
      case onnx::kTensorInt32Data:
      case onnx::kTensorInt64Data:
      case onnx::kTensorRawData:
      case onnx::kTensorDoubleData:
      case onnx::kTensorUint64Data:
        if (data && data->number == f->number) {
          repeated_data = true;
        } else if (data) {
          ++data_fields;
        } else {
          data_fields = 1;
        }
        data = *f;
        if (f->wire_type != WireType::kLengthDelimited) {
          repeated_data = true;  // Unpacked encoding of a packed field.
        }
        break;
      case onnx::kTensorExternalData: {
        auto entry = parse_entry(r, *f);
        if (!entry) {
          return std::unexpected(entry.error());
        }
        external.push_back(std::move(*entry));
        break;
      }
      case onnx::kTensorDataLocation: {
        auto value = proto::varint_field(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        location = *value;
        break;
      }
      default:
        break;  // doc_string, metadata_props.
    }
  }
  const std::string tensor_name = name.empty() ? fallback_name : name;
  const auto fail_tensor = [&](ErrorCode code, const std::string& detail) {
    return error(code, "tensor " + tensor_name + ": " + detail);
  };
  if (tensor_name.empty()) {
    return error(ErrorCode::kMalformed, "initializer has no name");
  }
  if (data_fields > 1) {
    return fail_tensor(ErrorCode::kMalformed, "data in several fields");
  }
  if (repeated_data) {
    return fail_tensor(ErrorCode::kUnsupported,
                       "typed data split over several fields");
  }
  if (dims.size() > TensorDescriptor::kMaxTensorRank) {
    return fail_tensor(ErrorCode::kUnsupported, "rank exceeds the limit");
  }
  if (!data_type || *data_type == 0) {
    return fail_tensor(ErrorCode::kMalformed, "missing data type");
  }
  if (*data_type == 8) {
    return fail_tensor(ErrorCode::kUnsupported, "string tensors");
  }
  const std::optional<Encoding> encoding = onnx::encoding_of(*data_type);
  if (!encoding) {
    return fail_tensor(ErrorCode::kUnsupported,
                       "data type " + std::to_string(*data_type));
  }
  std::uint64_t elements = 1;
  for (const std::uint64_t dim : dims) {
    if (proto::signed_from_varint(dim) < 0) {
      return fail_tensor(ErrorCode::kMalformed, "negative dimension");
    }
    const auto product = internal::checked_mul(elements, dim);
    if (!product) {
      return fail_tensor(ErrorCode::kLimitExceeded, "element count overflows");
    }
    elements = *product;
  }
  auto expected =
      onnx::dense_bytes(*encoding, elements, Stage::kInspection, path_);
  if (!expected) {
    return std::unexpected(expected.error());
  }

  StorageRange storage{.file_index = file_index_,
                       .offset = 0,
                       .length = 0,
                       .form = StorageRange::Form::kRaw,
                       .varint_element_bytes = 0};
  std::uint64_t extent = *expected;
  if (location == onnx::kDataLocationExternal) {
    if (data) {
      return fail_tensor(ErrorCode::kMalformed,
                         "external tensor also has embedded data");
    }
    std::optional<std::string> where;
    std::optional<std::uint64_t> offset;
    std::optional<std::uint64_t> length;
    for (const auto& [key, value] : external) {
      if (key == "location") {
        where = value;
      } else if (key == "offset" || key == "length") {
        const auto number = parse_decimal(value);
        if (!number) {
          return fail_tensor(ErrorCode::kMalformed, "invalid external " + key);
        }
        (key == "offset" ? offset : length) = number;
      }
    }
    if (!where) {
      return fail_tensor(ErrorCode::kMalformed,
                         "external data has no location");
    }
    const auto resolved = onnx::resolve_location(path_, *where);
    const auto index = resolved ? context_.find(*resolved) : std::nullopt;
    if (!index) {
      return fail_tensor(
          ErrorCode::kInconsistent,
          "external data " + *where + " is not a file inside the artifact");
    }
    if (context_.manifest().files[*index].role != FileRole::kExternalData) {
      return fail_tensor(
          ErrorCode::kInconsistent,
          "external data " + *where + " is not recorded as external data");
    }
    auto bytes = context_.bytes(*index);
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    storage.file_index = *index;
    storage.offset = offset.value_or(0);
    storage.length = length.value_or(*expected);
    if (storage.length < *expected) {
      return fail_tensor(ErrorCode::kMalformed,
                         "external length is shorter than the tensor");
    }
    if (!internal::range_within(storage.offset, storage.length,
                                bytes->size())) {
      return fail_tensor(ErrorCode::kMalformed,
                         "external range exceeds " + *resolved);
    }
  } else if (location != 0) {
    return fail_tensor(ErrorCode::kMalformed, "unknown data location");
  } else if (!external.empty()) {
    return fail_tensor(ErrorCode::kMalformed,
                       "external_data without an external location");
  } else if (!data) {
    if (elements != 0) {
      return fail_tensor(ErrorCode::kMalformed, "tensor has no data");
    }
  } else {
    storage.offset = data->offset;
    storage.length = data->bytes.size();
    const Encoding e = *encoding;
    switch (data->number) {
      case onnx::kTensorRawData:
        if (storage.length != *expected) {
          return fail_tensor(ErrorCode::kMalformed,
                             "raw_data length does not match the shape");
        }
        break;
      case onnx::kTensorFloatData:
      case onnx::kTensorDoubleData: {
        const bool is_float = data->number == onnx::kTensorFloatData;
        const bool allowed =
            is_float ? (e == Encoding::kF32 || e == Encoding::kComplex64)
                     : (e == Encoding::kF64 || e == Encoding::kComplex128);
        if (!allowed) {
          return fail_tensor(ErrorCode::kMalformed,
                             "typed data field does not match the data type");
        }
        if (storage.length != *expected) {
          return fail_tensor(ErrorCode::kMalformed,
                             "typed data length does not match the shape");
        }
        break;
      }
      case onnx::kTensorInt32Data:
      case onnx::kTensorInt64Data:
      case onnx::kTensorUint64Data: {
        // Width of each materialized varint and how many the shape implies.
        std::uint8_t width = 0;
        std::uint64_t units = elements;
        if (data->number == onnx::kTensorInt64Data) {
          width = e == Encoding::kI64 ? 8 : 0;
        } else if (data->number == onnx::kTensorUint64Data) {
          width = e == Encoding::kU64 ? 8 : (e == Encoding::kU32 ? 4 : 0);
        } else {
          switch (e) {
            case Encoding::kI32:
              width = 4;
              break;
            case Encoding::kI16:
            case Encoding::kU16:
            case Encoding::kF16:
            case Encoding::kBF16:
              width = 2;
              break;
            case Encoding::kI8:
            case Encoding::kU8:
            case Encoding::kBool:
            case Encoding::kF8E4M3:
            case Encoding::kF8E4M3Fnuz:
            case Encoding::kF8E5M2:
            case Encoding::kF8E5M2Fnuz:
            case Encoding::kF8E8M0:
              width = 1;
              break;
            case Encoding::kU4:
            case Encoding::kI4:
            case Encoding::kF4E2M1:
              // Two 4-bit elements per int32_data value.
              width = 1;
              units = elements / 2 + elements % 2;
              break;
            case Encoding::kF6E2M3:
            case Encoding::kF6E3M2:
              return fail_tensor(
                  ErrorCode::kUnsupported,
                  "6-bit elements in int32_data have no packed byte form");
            default:
              break;
          }
        }
        if (width == 0) {
          return fail_tensor(ErrorCode::kMalformed,
                             "typed data field does not match the data type");
        }
        const auto count = proto::count_varints(data->bytes);
        if (!count) {
          return fail_tensor(ErrorCode::kMalformed, "truncated packed varint");
        }
        if (*count != units) {
          return fail_tensor(ErrorCode::kMalformed,
                             "typed data count does not match the shape");
        }
        const auto decoded = internal::checked_mul(units, width);
        if (!decoded || *decoded > limits_.max_decoded_bytes) {
          return fail_tensor(ErrorCode::kLimitExceeded,
                             "decoded tensor exceeds the decoded limit");
        }
        storage.form = StorageRange::Form::kPackedVarint;
        storage.varint_element_bytes = width;
        extent = *decoded;
        break;
      }
      default:
        break;
    }
  }

  auto& tensors = program_.tensors;
  if (tensors.tensors.size() >= limits_.max_tensors) {
    return error(ErrorCode::kLimitExceeded, "too many tensors");
  }
  if (const auto [it, inserted] =
          tensor_scopes_.emplace(tensor_name, current_scope_);
      !inserted) {
    if (it->second == current_scope_) {
      return fail_tensor(ErrorCode::kMalformed, "duplicate tensor name");
    }
    return fail_tensor(ErrorCode::kUnsupported,
                       "tensor name is reused in another graph; tensor names "
                       "are program-wide");
  }
  const auto storage_index =
      static_cast<std::uint32_t>(tensors.storages.size());
  tensors.storages.push_back(storage);
  tensors.tensors.push_back(
      TensorDescriptor{.name = tensor_name,
                       .encoding = *encoding,
                       .order = DimensionOrder::kOutermostFirst,
                       .byte_order = ByteOrder::kLittle,
                       .dims = std::move(dims),
                       .strides = {},
                       .storage = storage_index,
                       .byte_offset = 0,
                       .byte_extent = extent});
  return static_cast<std::uint32_t>(tensors.tensors.size() - 1);
}

Result<Function> OnnxParser::parse_function(const ProtoReader& parent,
                                            const ProtoField& field) {
  bool ok = false;
  ProtoReader r = nested(parent, field, ok);
  if (!ok) {
    return parent.malformed("function is not a message");
  }
  Function function;
  const std::string scope = "f" + std::to_string(program_.functions.size());
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    switch (f->number) {
      case onnx::kFunctionName:
      case onnx::kFunctionDomain: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        (f->number == onnx::kFunctionName ? function.name : function.domain) =
            std::move(*value);
        break;
      }
      case onnx::kFunctionInput:
      case onnx::kFunctionOutput:
      case onnx::kFunctionAttribute: {
        auto value = text(r, *f);
        if (!value) {
          return std::unexpected(value.error());
        }
        auto& list = f->number == onnx::kFunctionInput
                         ? function.inputs
                         : (f->number == onnx::kFunctionOutput
                                ? function.outputs
                                : function.attribute_names);
        if (list.size() >= limits_.max_array_elements) {
          return error(ErrorCode::kLimitExceeded,
                       "function has too many values");
        }
        list.push_back(std::move(*value));
        break;
      }
      case onnx::kFunctionAttributeProto: {
        // Attributes with defaults: the name is the interface; a default
        // value is represented only by the attribute's presence here.
        ProtoReader a = nested(r, *f, ok);
        if (!ok) {
          return r.malformed("function attribute is not a message");
        }
        while (!a.done()) {
          auto af = a.next();
          if (!af) {
            return std::unexpected(af.error());
          }
          if (af->number == onnx::kAttrName) {
            auto value = text(a, *af);
            if (!value) {
              return std::unexpected(value.error());
            }
            function.attribute_names.push_back(std::move(*value));
          }
        }
        break;
      }
      case onnx::kFunctionNode: {
        auto node = parse_node(
            r, *f, 1, scope + "/n" + std::to_string(function.nodes.size()));
        if (!node) {
          return std::unexpected(node.error());
        }
        function.nodes.push_back(std::move(*node));
        break;
      }
      case onnx::kFunctionOpsetImport: {
        auto opset = parse_opset(r, *f);
        if (!opset) {
          return std::unexpected(opset.error());
        }
        function.opsets.push_back(std::move(*opset));
        break;
      }
      default:
        break;  // doc_string, overload, value_info, metadata_props.
    }
  }
  return function;
}

}  // namespace

Result<ReaderOutput> inspect_onnx(InspectionContext& context) {
  std::vector<std::uint32_t> models;
  for (const std::uint32_t index : context.files_with_suffix(".onnx")) {
    const FileRole role = context.manifest().files[index].role;
    if (role == FileRole::kGraph || role == FileRole::kWeights) {
      models.push_back(index);
    }
  }
  if (models.size() != 1) {
    return std::unexpected(Error{
        .stage = Stage::kInspection,
        .code = ErrorCode::kInconsistent,
        .retryability = Retryability::kPermanent,
        .artifact = context.manifest().id.hex,
        .file = {},
        .detail = models.empty() ? "artifact has no ONNX model file"
                                 : "artifact has several ONNX model files"});
  }
  auto bytes = context.bytes(models[0]);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  OnnxParser parser(context, models[0], *bytes);
  return parser.run();
}

}  // namespace metallm::models::formats
