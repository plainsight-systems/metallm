#include "models/formats/index_codec.hpp"

#include <bit>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"

namespace metallm::models::formats {
namespace {

constexpr Stage kStage = Stage::kInspection;
constexpr std::string_view kMagic = "MLMINDEX";
constexpr std::uint8_t kDescribed = 0;
constexpr std::uint8_t kFailed = 1;
// Metadata arrays nest at most this deep in an index; readers bound source
// nesting far below it.
constexpr std::uint32_t kMaxValueDepth = 64;

// --- Encoding --------------------------------------------------------------

class Writer {
 public:
  template <class T>
  void put(T value) {
    const auto* p = reinterpret_cast<const std::byte*>(&value);
    out_.insert(out_.end(), p, p + sizeof(T));
  }
  void u8(std::uint8_t v) { put(v); }
  void u32(std::uint32_t v) { put(v); }
  void u64(std::uint64_t v) { put(v); }
  void i64(std::int64_t v) { put(v); }
  void f64(double v) { put(std::bit_cast<std::uint64_t>(v)); }
  void count(std::size_t n) { u64(n); }
  void str(std::string_view s) {
    count(s.size());
    const auto bytes = internal::as_bytes(s);
    out_.insert(out_.end(), bytes.begin(), bytes.end());
  }
  template <class E>
  void e(E value) {
    u8(static_cast<std::uint8_t>(value));
  }
  std::vector<std::byte> take() { return std::move(out_); }

 private:
  std::vector<std::byte> out_;
};

void put_value(Writer& w, const MetadataValue& value) {
  w.u8(static_cast<std::uint8_t>(value.value.index()));
  std::visit(
      [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, MetadataValue::Null>) {
          // No payload bytes.
        } else if constexpr (std::is_same_v<T, bool>) {
          w.u8(v ? 1 : 0);
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          w.i64(v);
        } else if constexpr (std::is_same_v<T, std::uint64_t>) {
          w.u64(v);
        } else if constexpr (std::is_same_v<T, double>) {
          w.f64(v);
        } else if constexpr (std::is_same_v<T, std::string>) {
          w.str(v);
        } else {
          w.count(v.size());
          for (const auto& item : v) {
            put_value(w, item);
          }
        }
      },
      value.value);
}

void put_tensors(Writer& w, const TensorSet& set) {
  w.count(set.storages.size());
  for (const auto& s : set.storages) {
    w.u32(s.file_index);
    w.u64(s.offset);
    w.u64(s.length);
    w.e(s.form);
    w.u8(s.varint_element_bytes);
  }
  w.count(set.tensors.size());
  for (const auto& t : set.tensors) {
    w.str(t.name);
    w.e(t.encoding);
    w.e(t.order);
    w.e(t.byte_order);
    w.count(t.dims.size());
    for (const auto d : t.dims) {
      w.u64(d);
    }
    w.count(t.strides.size());
    for (const auto s : t.strides) {
      w.i64(s);
    }
    w.u32(t.storage);
    w.u64(t.byte_offset);
    w.u64(t.byte_extent);
  }
}

void put_dims(Writer& w, const std::optional<std::vector<Dimension>>& shape) {
  w.u8(shape ? 1 : 0);
  if (!shape) {
    return;
  }
  w.count(shape->size());
  for (const auto& d : *shape) {
    if (const auto* fixed = std::get_if<std::uint64_t>(&d)) {
      w.u8(0);
      w.u64(*fixed);
    } else {
      w.u8(1);
      w.str(std::get<std::string>(d));
    }
  }
}

void put_encoding(Writer& w, const std::optional<Encoding>& encoding) {
  w.u8(encoding ? 1 : 0);
  if (encoding) {
    w.e(*encoding);
  }
}

void put_strings(Writer& w, const std::vector<std::string>& values) {
  w.count(values.size());
  for (const auto& v : values) {
    w.str(v);
  }
}

void put_value_infos(Writer& w, const std::vector<ValueInfo>& values) {
  w.count(values.size());
  for (const auto& v : values) {
    w.str(v.name);
    put_encoding(w, v.encoding);
    put_dims(w, v.shape);
  }
}

void put_opsets(Writer& w, const std::vector<OperatorSet>& opsets) {
  w.count(opsets.size());
  for (const auto& o : opsets) {
    w.str(o.domain);
    w.i64(o.version);
  }
}

void put_attribute(Writer& w, const Attribute& a) {
  w.str(a.name);
  w.u8(static_cast<std::uint8_t>(a.value.index()));
  std::visit(
      [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::int64_t>) {
          w.i64(v);
        } else if constexpr (std::is_same_v<T, double>) {
          w.f64(v);
        } else if constexpr (std::is_same_v<T, std::string>) {
          w.str(v);
        } else if constexpr (std::is_same_v<T, std::vector<std::int64_t>>) {
          w.count(v.size());
          for (const auto x : v) {
            w.i64(x);
          }
        } else if constexpr (std::is_same_v<T, std::vector<double>>) {
          w.count(v.size());
          for (const auto x : v) {
            w.f64(x);
          }
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
          put_strings(w, v);
        } else if constexpr (std::is_same_v<T, Attribute::TensorRef>) {
          w.u32(v.tensor);
        } else if constexpr (std::is_same_v<T, Attribute::GraphRef>) {
          w.u32(v.graph);
        } else {
          w.count(v.size());
          for (const auto& g : v) {
            w.u32(g.graph);
          }
        }
      },
      a.value);
}

void put_nodes(Writer& w, const std::vector<Node>& nodes) {
  w.count(nodes.size());
  for (const auto& n : nodes) {
    w.str(n.name);
    w.str(n.domain);
    w.str(n.op_type);
    put_strings(w, n.inputs);
    put_strings(w, n.outputs);
    w.count(n.attributes.size());
    for (const auto& a : n.attributes) {
      put_attribute(w, a);
    }
  }
}

void put_graph(Writer& w, const GraphProgram& p) {
  w.str(p.dialect);
  w.i64(p.ir_version);
  w.str(p.producer);
  put_opsets(w, p.opsets);
  w.count(p.graphs.size());
  for (const auto& g : p.graphs) {
    w.str(g.name);
    put_nodes(w, g.nodes);
    put_value_infos(w, g.inputs);
    put_value_infos(w, g.outputs);
    put_value_infos(w, g.value_info);
    w.count(g.initializers.size());
    for (const auto i : g.initializers) {
      w.u32(i);
    }
  }
  w.count(p.functions.size());
  for (const auto& f : p.functions) {
    w.str(f.domain);
    w.str(f.name);
    put_strings(w, f.inputs);
    put_strings(w, f.outputs);
    put_strings(w, f.attribute_names);
    put_opsets(w, f.opsets);
    put_nodes(w, f.nodes);
  }
  put_tensors(w, p.tensors);
}

void put_bindings(Writer& w,
                  const std::optional<std::vector<FeatureBinding>>& bindings) {
  w.u8(bindings ? 1 : 0);
  if (!bindings) {
    return;
  }
  w.count(bindings->size());
  for (const auto& b : *bindings) {
    w.str(b.name);
    w.e(b.kind);
    put_encoding(w, b.encoding);
    put_dims(w, b.shape);
  }
}

void put_framework(Writer& w, const FrameworkProgram& f) {
  w.e(f.framework);
  w.e(f.form);
  w.i64(f.specification_version);
  w.str(f.model_type);
  w.count(f.files.size());
  for (const auto i : f.files) {
    w.u32(i);
  }
  put_bindings(w, f.inputs);
  put_bindings(w, f.outputs);
  put_bindings(w, f.states);
}

void put_limits(Writer& w, const ParseLimits& l) {
  w.u64(l.max_header_bytes);
  w.u64(l.max_metadata_entries);
  w.u64(l.max_string_bytes);
  w.u64(l.max_array_elements);
  w.u64(l.max_nesting_depth);
  w.u64(l.max_tensors);
  w.u64(l.max_graph_nodes);
  w.u64(l.max_decoded_bytes);
}

// --- Decoding --------------------------------------------------------------

class Reader {
 public:
  Reader(std::span<const std::byte> bytes, std::string_view file)
      : in_(bytes, kStage, std::string(file)) {}

  template <class T>
  Result<T> get() {
    return in_.read<T>();
  }
  Result<double> f64() {
    auto bits = in_.read<std::uint64_t>();
    if (!bits) {
      return std::unexpected(bits.error());
    }
    return std::bit_cast<double>(*bits);
  }
  // An element count; every element occupies at least one byte, so a count
  // above the remaining length is damage, not an allocation request.
  Result<std::size_t> count() {
    auto n = in_.read<std::uint64_t>();
    if (!n) {
      return std::unexpected(n.error());
    }
    if (*n > in_.remaining()) {
      return in_.malformed("count " + std::to_string(*n) + " exceeds input");
    }
    return static_cast<std::size_t>(*n);
  }
  Result<std::string> str() {
    auto n = in_.read<std::uint64_t>();
    if (!n) {
      return std::unexpected(n.error());
    }
    auto text = in_.take_string(*n);
    if (!text) {
      return std::unexpected(text.error());
    }
    return std::string(*text);
  }
  // An enumerator no larger than `last`.
  template <class E>
  Result<E> e(E last) {
    auto raw = in_.read<std::uint8_t>();
    if (!raw) {
      return std::unexpected(raw.error());
    }
    if (*raw > static_cast<std::uint8_t>(last)) {
      return in_.malformed("enumerator " + std::to_string(*raw) +
                           " out of range");
    }
    return static_cast<E>(*raw);
  }
  Result<std::span<const std::byte>> take(std::uint64_t n) {
    return in_.take(n);
  }
  std::unexpected<Error> malformed(std::string detail) const {
    return in_.malformed(std::move(detail));
  }
  std::uint64_t remaining() const { return in_.remaining(); }

 private:
  internal::ByteReader in_;
};

// Unwraps a Result into `out`, returning its error from the enclosing
// function on failure. `out` names the declared variable, so it cannot be
// parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define METALLM_INDEX_TRY(out, expr)              \
  auto out##_result = (expr);                     \
  if (!out##_result) {                            \
    return std::unexpected(out##_result.error()); \
  }                                               \
  auto out = std::move(*out##_result)
// NOLINTEND(bugprone-macro-parentheses)

Result<MetadataValue> get_value(Reader& r, std::uint32_t depth) {
  if (depth > kMaxValueDepth) {
    return r.malformed("metadata value nests too deeply");
  }
  METALLM_INDEX_TRY(kind, r.get<std::uint8_t>());
  MetadataValue value;
  switch (kind) {
    case 0: {
      value.value = MetadataValue::Null{};
      break;
    }
    case 1: {
      METALLM_INDEX_TRY(b, r.get<std::uint8_t>());
      if (b > 1) {
        return r.malformed("invalid boolean");
      }
      value.value = b == 1;
      break;
    }
    case 2: {
      METALLM_INDEX_TRY(v, r.get<std::int64_t>());
      value.value = v;
      break;
    }
    case 3: {
      METALLM_INDEX_TRY(v, r.get<std::uint64_t>());
      value.value = v;
      break;
    }
    case 4: {
      METALLM_INDEX_TRY(v, r.f64());
      value.value = v;
      break;
    }
    case 5: {
      METALLM_INDEX_TRY(v, r.str());
      value.value = std::move(v);
      break;
    }
    case 6: {
      METALLM_INDEX_TRY(n, r.count());
      MetadataValue::Array items;
      items.reserve(n);
      for (std::size_t i = 0; i < n; ++i) {
        METALLM_INDEX_TRY(item, get_value(r, depth + 1));
        items.push_back(std::move(item));
      }
      value.value = std::move(items);
      break;
    }
    default:
      return r.malformed("unknown metadata value kind");
  }
  return value;
}

Result<std::vector<std::string>> get_strings(Reader& r) {
  METALLM_INDEX_TRY(n, r.count());
  std::vector<std::string> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    METALLM_INDEX_TRY(s, r.str());
    out.push_back(std::move(s));
  }
  return out;
}

Result<std::optional<Encoding>> get_encoding(Reader& r) {
  METALLM_INDEX_TRY(present, r.get<std::uint8_t>());
  if (present == 0) {
    return std::optional<Encoding>{};
  }
  METALLM_INDEX_TRY(enc, r.e(Encoding::kGgmlQ2_0));
  return std::optional<Encoding>{enc};
}

Result<std::optional<std::vector<Dimension>>> get_dims(Reader& r) {
  METALLM_INDEX_TRY(present, r.get<std::uint8_t>());
  if (present == 0) {
    return std::optional<std::vector<Dimension>>{};
  }
  METALLM_INDEX_TRY(n, r.count());
  std::vector<Dimension> dims;
  dims.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    METALLM_INDEX_TRY(kind, r.get<std::uint8_t>());
    if (kind == 0) {
      METALLM_INDEX_TRY(v, r.get<std::uint64_t>());
      dims.emplace_back(v);
    } else if (kind == 1) {
      METALLM_INDEX_TRY(s, r.str());
      dims.emplace_back(std::move(s));
    } else {
      return r.malformed("unknown dimension kind");
    }
  }
  return std::optional<std::vector<Dimension>>{std::move(dims)};
}

Result<std::vector<ValueInfo>> get_value_infos(Reader& r) {
  METALLM_INDEX_TRY(n, r.count());
  std::vector<ValueInfo> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    METALLM_INDEX_TRY(name, r.str());
    METALLM_INDEX_TRY(encoding, get_encoding(r));
    METALLM_INDEX_TRY(shape, get_dims(r));
    out.push_back(ValueInfo{.name = std::move(name),
                            .encoding = encoding,
                            .shape = std::move(shape)});
  }
  return out;
}

Result<std::vector<OperatorSet>> get_opsets(Reader& r) {
  METALLM_INDEX_TRY(n, r.count());
  std::vector<OperatorSet> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    METALLM_INDEX_TRY(domain, r.str());
    METALLM_INDEX_TRY(version, r.get<std::int64_t>());
    out.push_back(OperatorSet{.domain = std::move(domain), .version = version});
  }
  return out;
}

template <class T>
Result<std::vector<T>> get_scalars(Reader& r) {
  METALLM_INDEX_TRY(n, r.count());
  std::vector<T> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if constexpr (std::is_same_v<T, double>) {
      METALLM_INDEX_TRY(v, r.f64());
      out.push_back(v);
    } else {
      METALLM_INDEX_TRY(v, r.get<T>());
      out.push_back(v);
    }
  }
  return out;
}

Result<Attribute> get_attribute(Reader& r) {
  Attribute a;
  METALLM_INDEX_TRY(name, r.str());
  a.name = std::move(name);
  METALLM_INDEX_TRY(kind, r.get<std::uint8_t>());
  switch (kind) {
    case 0: {
      METALLM_INDEX_TRY(v, r.get<std::int64_t>());
      a.value = v;
      break;
    }
    case 1: {
      METALLM_INDEX_TRY(v, r.f64());
      a.value = v;
      break;
    }
    case 2: {
      METALLM_INDEX_TRY(v, r.str());
      a.value = std::move(v);
      break;
    }
    case 3: {
      METALLM_INDEX_TRY(v, get_scalars<std::int64_t>(r));
      a.value = std::move(v);
      break;
    }
    case 4: {
      METALLM_INDEX_TRY(v, get_scalars<double>(r));
      a.value = std::move(v);
      break;
    }
    case 5: {
      METALLM_INDEX_TRY(v, get_strings(r));
      a.value = std::move(v);
      break;
    }
    case 6: {
      METALLM_INDEX_TRY(v, r.get<std::uint32_t>());
      a.value = Attribute::TensorRef{.tensor = v};
      break;
    }
    case 7: {
      METALLM_INDEX_TRY(v, r.get<std::uint32_t>());
      a.value = Attribute::GraphRef{.graph = v};
      break;
    }
    case 8: {
      METALLM_INDEX_TRY(refs, get_scalars<std::uint32_t>(r));
      std::vector<Attribute::GraphRef> graphs;
      graphs.reserve(refs.size());
      for (const auto g : refs) {
        graphs.push_back(Attribute::GraphRef{.graph = g});
      }
      a.value = std::move(graphs);
      break;
    }
    default:
      return r.malformed("unknown attribute kind");
  }
  return a;
}

Result<std::vector<Node>> get_nodes(Reader& r) {
  METALLM_INDEX_TRY(n, r.count());
  std::vector<Node> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    Node node;
    METALLM_INDEX_TRY(name, r.str());
    METALLM_INDEX_TRY(domain, r.str());
    METALLM_INDEX_TRY(op_type, r.str());
    METALLM_INDEX_TRY(inputs, get_strings(r));
    METALLM_INDEX_TRY(outputs, get_strings(r));
    METALLM_INDEX_TRY(count, r.count());
    node.name = std::move(name);
    node.domain = std::move(domain);
    node.op_type = std::move(op_type);
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    node.attributes.reserve(count);
    for (std::size_t j = 0; j < count; ++j) {
      METALLM_INDEX_TRY(attribute, get_attribute(r));
      node.attributes.push_back(std::move(attribute));
    }
    out.push_back(std::move(node));
  }
  return out;
}

Result<TensorSet> get_tensors(Reader& r) {
  TensorSet set;
  METALLM_INDEX_TRY(storages, r.count());
  set.storages.reserve(storages);
  for (std::size_t i = 0; i < storages; ++i) {
    METALLM_INDEX_TRY(file_index, r.get<std::uint32_t>());
    METALLM_INDEX_TRY(offset, r.get<std::uint64_t>());
    METALLM_INDEX_TRY(length, r.get<std::uint64_t>());
    METALLM_INDEX_TRY(form, r.e(StorageRange::Form::kPackedVarint));
    METALLM_INDEX_TRY(width, r.get<std::uint8_t>());
    set.storages.push_back(StorageRange{.file_index = file_index,
                                        .offset = offset,
                                        .length = length,
                                        .form = form,
                                        .varint_element_bytes = width});
  }
  METALLM_INDEX_TRY(tensors, r.count());
  set.tensors.reserve(tensors);
  for (std::size_t i = 0; i < tensors; ++i) {
    METALLM_INDEX_TRY(name, r.str());
    METALLM_INDEX_TRY(encoding, r.e(Encoding::kGgmlQ2_0));
    METALLM_INDEX_TRY(order, r.e(DimensionOrder::kInnermostFirst));
    METALLM_INDEX_TRY(byte_order, r.e(ByteOrder::kBig));
    METALLM_INDEX_TRY(dims, get_scalars<std::uint64_t>(r));
    METALLM_INDEX_TRY(strides, get_scalars<std::int64_t>(r));
    METALLM_INDEX_TRY(storage, r.get<std::uint32_t>());
    METALLM_INDEX_TRY(byte_offset, r.get<std::uint64_t>());
    METALLM_INDEX_TRY(byte_extent, r.get<std::uint64_t>());
    set.tensors.push_back(TensorDescriptor{.name = std::move(name),
                                           .encoding = encoding,
                                           .order = order,
                                           .byte_order = byte_order,
                                           .dims = std::move(dims),
                                           .strides = std::move(strides),
                                           .storage = storage,
                                           .byte_offset = byte_offset,
                                           .byte_extent = byte_extent});
  }
  return set;
}

Result<GraphProgram> get_graph(Reader& r) {
  GraphProgram p;
  METALLM_INDEX_TRY(dialect, r.str());
  METALLM_INDEX_TRY(ir_version, r.get<std::int64_t>());
  METALLM_INDEX_TRY(producer, r.str());
  METALLM_INDEX_TRY(opsets, get_opsets(r));
  p.dialect = std::move(dialect);
  p.ir_version = ir_version;
  p.producer = std::move(producer);
  p.opsets = std::move(opsets);
  METALLM_INDEX_TRY(graphs, r.count());
  p.graphs.reserve(graphs);
  for (std::size_t i = 0; i < graphs; ++i) {
    Graph g;
    METALLM_INDEX_TRY(name, r.str());
    METALLM_INDEX_TRY(nodes, get_nodes(r));
    METALLM_INDEX_TRY(inputs, get_value_infos(r));
    METALLM_INDEX_TRY(outputs, get_value_infos(r));
    METALLM_INDEX_TRY(value_info, get_value_infos(r));
    METALLM_INDEX_TRY(initializers, get_scalars<std::uint32_t>(r));
    g.name = std::move(name);
    g.nodes = std::move(nodes);
    g.inputs = std::move(inputs);
    g.outputs = std::move(outputs);
    g.value_info = std::move(value_info);
    g.initializers = std::move(initializers);
    p.graphs.push_back(std::move(g));
  }
  METALLM_INDEX_TRY(functions, r.count());
  p.functions.reserve(functions);
  for (std::size_t i = 0; i < functions; ++i) {
    Function f;
    METALLM_INDEX_TRY(domain, r.str());
    METALLM_INDEX_TRY(name, r.str());
    METALLM_INDEX_TRY(inputs, get_strings(r));
    METALLM_INDEX_TRY(outputs, get_strings(r));
    METALLM_INDEX_TRY(attribute_names, get_strings(r));
    METALLM_INDEX_TRY(f_opsets, get_opsets(r));
    METALLM_INDEX_TRY(nodes, get_nodes(r));
    f.domain = std::move(domain);
    f.name = std::move(name);
    f.inputs = std::move(inputs);
    f.outputs = std::move(outputs);
    f.attribute_names = std::move(attribute_names);
    f.opsets = std::move(f_opsets);
    f.nodes = std::move(nodes);
    p.functions.push_back(std::move(f));
  }
  METALLM_INDEX_TRY(tensors, get_tensors(r));
  p.tensors = std::move(tensors);
  return p;
}

Result<std::optional<std::vector<FeatureBinding>>> get_bindings(Reader& r) {
  METALLM_INDEX_TRY(present, r.get<std::uint8_t>());
  if (present == 0) {
    return std::optional<std::vector<FeatureBinding>>{};
  }
  METALLM_INDEX_TRY(n, r.count());
  std::vector<FeatureBinding> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    METALLM_INDEX_TRY(name, r.str());
    METALLM_INDEX_TRY(kind, r.e(FeatureBinding::Kind::kState));
    METALLM_INDEX_TRY(encoding, get_encoding(r));
    METALLM_INDEX_TRY(shape, get_dims(r));
    out.push_back(FeatureBinding{.name = std::move(name),
                                 .kind = kind,
                                 .encoding = encoding,
                                 .shape = std::move(shape)});
  }
  return std::optional<std::vector<FeatureBinding>>{std::move(out)};
}

Result<FrameworkProgram> get_framework(Reader& r) {
  METALLM_INDEX_TRY(framework, r.e(FrameworkProgram::Framework::kCoreMl));
  METALLM_INDEX_TRY(form, r.e(FrameworkProgram::Form::kCompiled));
  METALLM_INDEX_TRY(version, r.get<std::int64_t>());
  METALLM_INDEX_TRY(model_type, r.str());
  METALLM_INDEX_TRY(files, get_scalars<std::uint32_t>(r));
  METALLM_INDEX_TRY(inputs, get_bindings(r));
  METALLM_INDEX_TRY(outputs, get_bindings(r));
  METALLM_INDEX_TRY(states, get_bindings(r));
  return FrameworkProgram{.framework = framework,
                          .form = form,
                          .specification_version = version,
                          .model_type = std::move(model_type),
                          .files = std::move(files),
                          .inputs = std::move(inputs),
                          .outputs = std::move(outputs),
                          .states = std::move(states)};
}

Result<ParseLimits> get_limits(Reader& r) {
  ParseLimits l;
  METALLM_INDEX_TRY(header, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(entries, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(strings, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(arrays, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(depth, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(tensors, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(nodes, r.get<std::uint64_t>());
  METALLM_INDEX_TRY(decoded, r.get<std::uint64_t>());
  if (depth > UINT32_MAX) {
    return r.malformed("nesting limit out of range");
  }
  l.max_header_bytes = header;
  l.max_metadata_entries = entries;
  l.max_string_bytes = strings;
  l.max_array_elements = arrays;
  l.max_nesting_depth = static_cast<std::uint32_t>(depth);
  l.max_tensors = tensors;
  l.max_graph_nodes = nodes;
  l.max_decoded_bytes = decoded;
  return l;
}

// --- Reference validation --------------------------------------------------

std::unexpected<Error> inconsistent(std::string detail, std::string_view file) {
  return internal::fail(kStage, ErrorCode::kInconsistent, std::move(detail),
                        std::string(file));
}

Result<void> check_tensors(const TensorSet& set,
                           const ArtifactManifest& manifest,
                           std::string_view file) {
  for (const auto& s : set.storages) {
    if (s.file_index >= manifest.files.size() ||
        !internal::range_within(s.offset, s.length,
                                manifest.files[s.file_index].length)) {
      return inconsistent("index storage lies outside its file", file);
    }
    const bool varint = s.form == StorageRange::Form::kPackedVarint;
    const bool width_ok =
        varint ? (s.varint_element_bytes == 1 || s.varint_element_bytes == 2 ||
                  s.varint_element_bytes == 4 || s.varint_element_bytes == 8)
               : s.varint_element_bytes == 0;
    if (!width_ok) {
      return inconsistent("index storage has an invalid element width", file);
    }
  }
  for (const auto& t : set.tensors) {
    if (t.storage >= set.storages.size() ||
        !internal::range_within(t.byte_offset, t.byte_extent,
                                set.storages[t.storage].length)) {
      return inconsistent("index tensor " + t.name + " lies outside storage",
                          file);
    }
    if (t.dims.size() > TensorDescriptor::kMaxTensorRank ||
        (!t.strides.empty() && t.strides.size() != t.dims.size())) {
      return inconsistent("index tensor " + t.name + " has an invalid shape",
                          file);
    }
  }
  return {};
}

bool attribute_refs_valid(const std::vector<Node>& nodes,
                          const GraphProgram& p) {
  for (const auto& n : nodes) {
    for (const auto& a : n.attributes) {
      if (const auto* t = std::get_if<Attribute::TensorRef>(&a.value)) {
        if (t->tensor >= p.tensors.tensors.size()) {
          return false;
        }
      } else if (const auto* g = std::get_if<Attribute::GraphRef>(&a.value)) {
        if (g->graph >= p.graphs.size()) {
          return false;
        }
      } else if (const auto* gs =
                     std::get_if<std::vector<Attribute::GraphRef>>(&a.value)) {
        for (const auto& ref : *gs) {
          if (ref.graph >= p.graphs.size()) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

Result<void> check_description(const ArtifactDescription& d,
                               const ArtifactManifest& manifest,
                               std::string_view file) {
  for (const auto& m : d.metadata) {
    if (m.file_index >= manifest.files.size()) {
      return inconsistent("index metadata names an absent file", file);
    }
  }
  if (d.tensors) {
    if (auto ok = check_tensors(*d.tensors, manifest, file); !ok) {
      return ok;
    }
  }
  if (d.graph) {
    const GraphProgram& p = *d.graph;
    if (auto ok = check_tensors(p.tensors, manifest, file); !ok) {
      return ok;
    }
    for (const auto& g : p.graphs) {
      for (const auto i : g.initializers) {
        if (i >= p.tensors.tensors.size()) {
          return inconsistent("index initializer out of range", file);
        }
      }
      if (!attribute_refs_valid(g.nodes, p)) {
        return inconsistent("index attribute reference out of range", file);
      }
    }
    for (const auto& f : p.functions) {
      if (!attribute_refs_valid(f.nodes, p)) {
        return inconsistent("index attribute reference out of range", file);
      }
    }
  }
  if (d.framework) {
    for (const auto i : d.framework->files) {
      if (i >= manifest.files.size()) {
        return inconsistent("index framework file out of range", file);
      }
    }
  }
  return {};
}

}  // namespace

std::vector<std::byte> encode_index(const IndexRecord& record) {
  Writer w;
  for (const char c : kMagic) {
    w.u8(static_cast<std::uint8_t>(c));
  }
  w.u32(kIndexFormatVersion);
  w.u32(kInspectorVersion);
  for (const char c : record.artifact.hex) {
    w.u8(static_cast<std::uint8_t>(c));
  }
  put_limits(w, record.limits);
  if (!record.inspection) {
    const Error& e = record.inspection.error();
    w.u8(kFailed);
    w.e(e.stage);
    w.e(e.code);
    w.e(e.retryability);
    w.str(e.file);
    w.str(e.detail);
    return w.take();
  }
  const ArtifactDescription& d = *record.inspection;
  w.u8(kDescribed);
  w.e(d.format);
  w.count(d.metadata.size());
  for (const auto& m : d.metadata) {
    w.str(m.key);
    put_value(w, m.value);
    w.e(m.origin);
    w.u32(m.file_index);
  }
  w.u8(d.tensors ? 1 : 0);
  if (d.tensors) {
    put_tensors(w, *d.tensors);
  }
  w.u8(d.graph ? 1 : 0);
  if (d.graph) {
    put_graph(w, *d.graph);
  }
  w.u8(d.framework ? 1 : 0);
  if (d.framework) {
    put_framework(w, *d.framework);
  }
  return w.take();
}

Result<IndexRecord> decode_index(std::span<const std::byte> bytes,
                                 const ArtifactManifest& manifest,
                                 std::string_view file) {
  Reader r(bytes, file);
  METALLM_INDEX_TRY(magic, r.take(kMagic.size()));
  if (internal::as_chars(magic) != kMagic) {
    return r.malformed("not a metallm index");
  }
  METALLM_INDEX_TRY(format_version, r.get<std::uint32_t>());
  METALLM_INDEX_TRY(inspector_version, r.get<std::uint32_t>());
  if (format_version != kIndexFormatVersion ||
      inspector_version != kInspectorVersion) {
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "index written by another inspector version",
                          std::string(file));
  }
  METALLM_INDEX_TRY(id, r.take(64));
  IndexRecord record{
      .artifact = ArtifactId{.hex = std::string(internal::as_chars(id))},
      .limits = {},
      .inspection = std::unexpected(Error{})};
  if (!(record.artifact == manifest.id)) {
    return inconsistent("index names another artifact", file);
  }
  METALLM_INDEX_TRY(limits, get_limits(r));
  record.limits = limits;
  METALLM_INDEX_TRY(outcome, r.get<std::uint8_t>());
  if (outcome == kFailed) {
    METALLM_INDEX_TRY(stage, r.e(Stage::kPreparation));
    METALLM_INDEX_TRY(code, r.e(ErrorCode::kResourceExhausted));
    METALLM_INDEX_TRY(retry, r.e(Retryability::kTransient));
    METALLM_INDEX_TRY(error_file, r.str());
    METALLM_INDEX_TRY(detail, r.str());
    record.inspection = std::unexpected(Error{.stage = stage,
                                              .code = code,
                                              .retryability = retry,
                                              .artifact = manifest.id.hex,
                                              .file = std::move(error_file),
                                              .detail = std::move(detail)});
  } else if (outcome == kDescribed) {
    ArtifactDescription d{.manifest = manifest,
                          .format = ContainerFormat::kGguf,
                          .metadata = {},
                          .tensors = std::nullopt,
                          .graph = std::nullopt,
                          .framework = std::nullopt};
    METALLM_INDEX_TRY(format, r.e(ContainerFormat::kCoreMl));
    d.format = format;
    METALLM_INDEX_TRY(entries, r.count());
    d.metadata.reserve(entries);
    for (std::size_t i = 0; i < entries; ++i) {
      METALLM_INDEX_TRY(key, r.str());
      METALLM_INDEX_TRY(value, get_value(r, 0));
      METALLM_INDEX_TRY(origin, r.e(MetadataEntry::Origin::kCoreMlMetadata));
      METALLM_INDEX_TRY(file_index, r.get<std::uint32_t>());
      d.metadata.push_back(MetadataEntry{.key = std::move(key),
                                         .value = std::move(value),
                                         .origin = origin,
                                         .file_index = file_index});
    }
    METALLM_INDEX_TRY(has_tensors, r.get<std::uint8_t>());
    if (has_tensors == 1) {
      METALLM_INDEX_TRY(tensors, get_tensors(r));
      d.tensors = std::move(tensors);
    }
    METALLM_INDEX_TRY(has_graph, r.get<std::uint8_t>());
    if (has_graph == 1) {
      METALLM_INDEX_TRY(graph, get_graph(r));
      d.graph = std::move(graph);
    }
    METALLM_INDEX_TRY(has_framework, r.get<std::uint8_t>());
    if (has_framework == 1) {
      METALLM_INDEX_TRY(framework, get_framework(r));
      d.framework = std::move(framework);
    }
    if (has_tensors > 1 || has_graph > 1 || has_framework > 1) {
      return r.malformed("invalid presence flag");
    }
    if (auto ok = check_description(d, manifest, file); !ok) {
      return std::unexpected(ok.error());
    }
    record.inspection = std::move(d);
  } else {
    return r.malformed("unknown index outcome");
  }
  if (r.remaining() != 0) {
    return r.malformed("trailing bytes after index");
  }
  return record;
}

#undef METALLM_INDEX_TRY

}  // namespace metallm::models::formats
