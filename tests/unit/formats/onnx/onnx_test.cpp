// Contracts of ONNX support, observed through the public interface: a local
// import (AcquisitionService) discovers the ONNX package and its external-data
// closure, and models::inspect() turns the published artifact into a
// GraphProgram with embedded, typed and external tensor storages. Valid input
// outside the accepted profile and damaged input fail with typed errors at the
// boundary that detects them.
//
// Fixtures are built in-test with field numbers from onnx.in.proto at
// onnx/onnx 417261e2c324a46bdb21d279f73456b9bc1b06b3.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/index_check.hpp"
#include "support/proto_builder.hpp"

namespace metallm::models {
namespace {

using testing::InMemoryFile;
using testing::ProtoWriter;
using testing::TempDir;

// TensorProto.DataType.
constexpr std::int64_t kFloat = 1;
constexpr std::int64_t kInt8 = 3;
constexpr std::int64_t kInt64 = 7;
constexpr std::int64_t kString = 8;
constexpr std::int64_t kInt4 = 22;

ProtoWriter entry(std::string_view key, std::string_view value) {
  return ProtoWriter().str(1, key).str(2, value);
}

ProtoWriter raw_tensor(std::string_view name, std::int64_t type,
                       std::initializer_list<std::int64_t> dims,
                       std::span<const std::byte> raw) {
  ProtoWriter t;
  for (const std::int64_t d : dims) {
    t.varint(1, static_cast<std::uint64_t>(d));  // dims
  }
  t.varint(2, static_cast<std::uint64_t>(type)).str(8, name).bytes(9, raw);
  return t;
}

ProtoWriter value_info(std::string_view name, std::int64_t elem,
                       std::uint64_t first_dim, std::string_view symbol) {
  const ProtoWriter shape =
      ProtoWriter()
          .message(1, ProtoWriter().varint(1, first_dim))  // dim_value
          .message(1, ProtoWriter().str(2, symbol));       // dim_param
  const ProtoWriter tensor_type =
      ProtoWriter()
          .varint(1, static_cast<std::uint64_t>(elem))
          .message(2, shape);
  return ProtoWriter().str(1, name).message(
      2, ProtoWriter().message(1, tensor_type));
}

ProtoWriter model(const ProtoWriter& graph) {
  return ProtoWriter()
      .varint(1, 10)                                       // ir_version
      .str(2, "producer")                                  // producer_name
      .str(3, "1.0")                                       // producer_version
      .message(7, graph)                                   // graph
      .message(8, ProtoWriter().str(1, "").varint(2, 21))  // opset_import
      .message(14, entry("author", "test"));               // metadata_props
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
ProtoWriter external_tensor(std::string_view location, std::string_view offset,
                            std::string_view length) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ProtoWriter t =
      ProtoWriter().varint(1, 4).varint(2, kFloat).str(8, "big").message(
          13, entry("location", location));
  if (!offset.empty()) {
    t.message(13, entry("offset", offset));
  }
  if (!length.empty()) {
    t.message(13, entry("length", length));
  }
  return t.varint(14, 1);  // data_location = EXTERNAL
}

// An If node whose then_branch is `branch`.
ProtoWriter if_node(const ProtoWriter& branch) {
  return ProtoWriter().str(4, "If").message(
      5, ProtoWriter().str(1, "then_branch").message(6, branch).varint(20, 5));
}

std::vector<std::byte> floats_le(std::initializer_list<float> values) {
  std::vector<std::byte> out(values.size() * 4);
  std::memcpy(out.data(), values.begin(), out.size());
  return out;
}

std::vector<InMemoryFile> single_model(const ProtoWriter& m) {
  return {{"onnx/model.onnx", m.data()}};
}

// One local import followed by public inspection. Members are declared so
// the artifact (which holds a lease) is destroyed before its store.
struct Outcome {
  TempDir dir;
  std::optional<ModelStore> store;
  Result<DownloadPlan> plan = std::unexpected(Error{});
  Result<ArtifactHandle> handle = std::unexpected(Error{});
  Result<ModelArtifact> artifact = std::unexpected(Error{});

  // The error of the first boundary that failed.
  const Error& error() const {
    if (!plan) {
      return plan.error();
    }
    if (!handle) {
      return handle.error();
    }
    return artifact.error();
  }
};

std::unique_ptr<Outcome> run(const std::vector<InMemoryFile>& files,
                             const ParseLimits& parse = {},
                             const AcquisitionLimits& acquisition = {},
                             VariantSelection selection = {}) {
  auto o = std::make_unique<Outcome>();
  o->store = testing::open_store(o->dir.path() / "store");
  const auto root = o->dir.path() / "source";
  LocalSource source{.root = root, .paths = {}};
  for (const auto& file : files) {
    std::filesystem::create_directories((root / file.path).parent_path());
    std::ofstream(root / file.path, std::ios::binary)
        .write(reinterpret_cast<const char*>(file.bytes.data()),
               static_cast<std::streamsize>(file.bytes.size()));
    source.paths.push_back(file.path);
  }
  AcquisitionService service(*o->store, nullptr, Credentials{}, acquisition);
  o->plan = service.resolve(ArtifactRequest{.source = source,
                                            .selection = std::move(selection),
                                            .dependencies = {}},
                            nullptr, std::stop_token{});
  if (o->plan) {
    o->handle = service.acquire(*o->plan, nullptr, std::stop_token{});
  }
  if (o->handle) {
    o->artifact = inspect(*o->handle, parse);
    testing::expect_index_matches(*o->store, o->handle->manifest().id,
                                  o->artifact, parse);
  }
  return o;
}

const GraphProgram& graph_of(const Outcome& o) {
  static const GraphProgram kEmpty;
  if (!o.artifact || o.artifact->graph() == nullptr) {
    ADD_FAILURE() << "no graph program";
    return kEmpty;
  }
  return *o.artifact->graph();
}

const TensorDescriptor* tensor_named(const TensorSet& set,
                                     std::string_view name) {
  const auto index = set.find(name);
  return index ? &set.tensors[*index] : nullptr;
}

// Contract: a ModelProto becomes a GraphProgram carrying versions, opsets,
// nodes, every attribute kind, symbolic input dimensions, metadata_props and a
// raw initializer whose storage serves its raw_data bytes. Catches a
// regression in graph construction or initializer addressing.
TEST(OnnxTest, BuildsGraphProgram) {
  const auto weights = floats_le({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  const ProtoWriter node =
      ProtoWriter()
          .str(1, "x")
          .str(1, "w")
          .str(2, "y")
          .str(3, "matmul0")
          .str(4, "MatMul")
          .message(5, ProtoWriter().str(1, "alpha").f32(2, 0.5F).varint(20, 1))
          .message(5, ProtoWriter().str(1, "axis").sint(3, -1).varint(20, 2))
          .message(5, ProtoWriter().str(1, "mode").str(4, "fast").varint(20, 3))
          .message(
              5, ProtoWriter().str(1, "perm").packed_varints(8, {1, 0}).varint(
                     20, 7))
          .message(5, ProtoWriter()
                          .str(1, "scales")
                          .packed_floats(7, {1.5F, 2.0F})
                          .varint(20, 6))
          .message(5, ProtoWriter()
                          .str(1, "names")
                          .str(9, "a")
                          .str(9, "b")
                          .varint(20, 8));
  const ProtoWriter graph =
      ProtoWriter()
          .message(1, node)
          .str(2, "main")
          .message(5, raw_tensor("w", kFloat, {2, 3}, weights))
          .message(11, value_info("x", kFloat, 4, "batch"))
          .message(12, value_info("y", kFloat, 4, "batch"));
  auto o = run(single_model(model(graph)));
  ASSERT_TRUE(o->artifact) << o->error().detail;
  EXPECT_EQ(o->artifact->format(), ContainerFormat::kOnnx);
  const GraphProgram& p = graph_of(*o);
  EXPECT_EQ(p.dialect, "onnx");
  EXPECT_EQ(p.ir_version, 10);
  EXPECT_EQ(p.producer, "producer 1.0");
  ASSERT_EQ(p.opsets.size(), 1U);
  EXPECT_EQ(p.opsets[0].version, 21);
  ASSERT_EQ(p.graphs.size(), 1U);
  const Graph& g = p.graphs[0];
  EXPECT_EQ(g.name, "main");
  ASSERT_EQ(g.nodes.size(), 1U);
  const Node& n = g.nodes[0];
  EXPECT_EQ(n.op_type, "MatMul");
  EXPECT_EQ(n.inputs, (std::vector<std::string>{"x", "w"}));
  ASSERT_EQ(n.attributes.size(), 6U);
  EXPECT_EQ(std::get<double>(n.attributes[0].value), 0.5);
  EXPECT_EQ(std::get<std::int64_t>(n.attributes[1].value), -1);
  EXPECT_EQ(std::get<std::string>(n.attributes[2].value), "fast");
  EXPECT_EQ(std::get<std::vector<std::int64_t>>(n.attributes[3].value),
            (std::vector<std::int64_t>{1, 0}));
  EXPECT_EQ(std::get<std::vector<double>>(n.attributes[4].value),
            (std::vector<double>{1.5, 2.0}));
  EXPECT_EQ(std::get<std::vector<std::string>>(n.attributes[5].value),
            (std::vector<std::string>{"a", "b"}));

  ASSERT_EQ(g.inputs.size(), 1U);
  EXPECT_EQ(g.inputs[0].encoding, Encoding::kF32);
  const auto shape = g.inputs[0].shape.value_or(std::vector<Dimension>{});
  ASSERT_EQ(shape.size(), 2U);
  EXPECT_EQ(shape[0], Dimension{std::uint64_t{4}});
  EXPECT_EQ(shape[1], Dimension{std::string("batch")});

  ASSERT_EQ(g.initializers.size(), 1U);
  const TensorDescriptor& w = p.tensors.tensors[g.initializers[0]];
  EXPECT_EQ(w.name, "w");
  EXPECT_EQ(w.encoding, Encoding::kF32);
  EXPECT_EQ(w.order, DimensionOrder::kOutermostFirst);
  EXPECT_EQ(w.dims, (std::vector<std::uint64_t>{2, 3}));
  EXPECT_EQ(w.byte_extent, 24U);
  auto bytes = o->artifact->storage_bytes(p.tensors, w.storage);
  ASSERT_TRUE(bytes) << bytes.error().detail;
  EXPECT_TRUE(
      std::equal(bytes->begin(), bytes->end(), weights.begin(), weights.end()));

  const auto& metadata = o->artifact->metadata();
  ASSERT_EQ(metadata.size(), 1U);
  EXPECT_EQ(metadata[0].key, "author");
  EXPECT_EQ(metadata[0].origin, MetadataEntry::Origin::kOnnxMetadataProps);
}

// Contract: typed data fields are described without copying (packed fixed32
// as raw storage, packed int fields as kPackedVarint with the element width of
// the declared type) and materialize() decodes varints, sign-extending
// negatives, while rejecting a value outside the element width. Catches a
// wrong width, a borrowed view of varint data, or lost sign extension.
TEST(OnnxTest, DescribesTypedDataAndMaterializesVarints) {
  const ProtoWriter graph =
      ProtoWriter()
          .message(5, ProtoWriter()  // float_data: packed fixed32 → raw
                          .varint(1, 2)
                          .varint(2, kFloat)
                          .str(8, "f")
                          .packed_floats(4, {1.0F, 2.0F}))
          .message(5, ProtoWriter()  // int32_data carrying int8 values
                          .varint(1, 4)
                          .varint(2, kInt8)
                          .str(8, "i8")
                          .packed_varints(5, {-1, 2, -128, 127}))
          .message(5, ProtoWriter()  // int32_data with a value wider than int8
                          .varint(1, 3)
                          .varint(2, kInt8)
                          .str(8, "wide")
                          .packed_varints(5, {1, 300, 3}))
          .message(5, ProtoWriter()  // int64_data
                          .varint(1, 2)
                          .varint(2, kInt64)
                          .str(8, "i64")
                          .packed_varints(7, {-5, 7}))
          .message(5, ProtoWriter()  // int4: two elements per varint
                          .varint(1, 3)
                          .varint(2, kInt4)
                          .str(8, "i4")
                          .packed_varints(5, {0x21, 0x03}));
  auto o = run(single_model(model(graph)));
  ASSERT_TRUE(o->artifact) << o->error().detail;
  const TensorSet& set = graph_of(*o).tensors;

  struct Expected {
    const char* name;
    StorageRange::Form form;
    unsigned width;
    std::uint64_t extent;
  };
  for (const Expected& e :
       std::vector<Expected>{{"f", StorageRange::Form::kRaw, 0, 8},
                             {"i8", StorageRange::Form::kPackedVarint, 1, 4},
                             {"i64", StorageRange::Form::kPackedVarint, 8, 16},
                             {"i4", StorageRange::Form::kPackedVarint, 1, 2}}) {
    SCOPED_TRACE(e.name);
    const TensorDescriptor* t = tensor_named(set, e.name);
    ASSERT_NE(t, nullptr);
    const StorageRange& s = set.storages[t->storage];
    EXPECT_EQ(s.form, e.form);
    EXPECT_EQ(s.varint_element_bytes, e.width);
    EXPECT_EQ(t->byte_extent, e.extent);
  }

  const TensorDescriptor* i8 = tensor_named(set, "i8");
  ASSERT_NE(i8, nullptr);
  auto borrowed = o->artifact->storage_bytes(set, i8->storage);
  ASSERT_FALSE(borrowed);
  EXPECT_EQ(borrowed.error().code, ErrorCode::kUnsupported);
  auto decoded = o->artifact->materialize(set, i8->storage);
  ASSERT_TRUE(decoded) << decoded.error().detail;
  EXPECT_EQ(*decoded,
            (std::vector<std::byte>{std::byte{0xFF}, std::byte{0x02},
                                    std::byte{0x80}, std::byte{0x7F}}));

  const TensorDescriptor* wide = tensor_named(set, "wide");
  ASSERT_NE(wide, nullptr);
  auto rejected = o->artifact->materialize(set, wide->storage);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kMalformed);
}

// Contract: subgraph attributes become further graphs referenced by index,
// local functions keep their domain, attribute names, body and opsets, and
// nesting within the configured depth is accepted. Catches lost subgraphs or
// functions, or a nesting limit applied off by one.
TEST(OnnxTest, ParsesNestedGraphsAndFunctions) {
  const ProtoWriter branch =
      ProtoWriter()
          .str(2, "then")
          .message(1, ProtoWriter().str(2, "t").str(4, "Identity"))
          .message(5, raw_tensor("c", kFloat, {1}, floats_le({1.0F})));
  ProtoWriter m = model(ProtoWriter().message(1, if_node(branch)));
  m.message(25, ProtoWriter()
                    .str(1, "Gelu")
                    .str(10, "custom")
                    .str(4, "x")
                    .str(5, "y")
                    .str(6, "approximate")
                    .message(7, ProtoWriter().str(4, "Erf"))
                    .message(9, ProtoWriter().str(1, "").varint(2, 18)));
  auto o = run(single_model(m));
  ASSERT_TRUE(o->artifact) << o->error().detail;
  const GraphProgram& p = graph_of(*o);
  ASSERT_EQ(p.graphs.size(), 2U);
  const auto& ref =
      std::get<Attribute::GraphRef>(p.graphs[0].nodes[0].attributes[0].value);
  EXPECT_EQ(ref.graph, 1U);
  EXPECT_EQ(p.graphs[1].name, "then");
  EXPECT_EQ(p.graphs[1].initializers.size(), 1U);
  ASSERT_EQ(p.functions.size(), 1U);
  EXPECT_EQ(p.functions[0].name, "Gelu");
  EXPECT_EQ(p.functions[0].domain, "custom");
  EXPECT_EQ(p.functions[0].attribute_names,
            (std::vector<std::string>{"approximate"}));
  EXPECT_EQ(p.functions[0].nodes[0].op_type, "Erf");
  EXPECT_EQ(p.functions[0].opsets[0].version, 18);

  // Four nested levels fit a depth limit of five; the rejection table holds
  // the same program against a limit of three.
  ProtoWriter deep = ProtoWriter().str(2, "leaf");
  for (int level = 0; level < 4; ++level) {
    deep = ProtoWriter().message(1, if_node(deep));
  }
  ParseLimits limits;
  limits.max_nesting_depth = 5;
  auto nested = run(single_model(model(deep)), limits);
  EXPECT_TRUE(nested->artifact) << nested->error().detail;
}

// Contract: an external-data reference resolves to a storage range in the
// referenced artifact file, which the import published as external data,
// whatever the data file's suffix: ".bin" beside a graph is ONNX external
// data, not a PyTorch checkpoint. Catches a range addressed in the wrong file
// or at the wrong offset, or a ".bin" data file claimed by the PyTorch reader.
TEST(OnnxTest, ResolvesExternalDataInsideArtifact) {
  std::vector<std::byte> data(64);
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<std::byte>(i);
  }
  for (const std::string_view name : {"weights.onnx_data", "weights.bin"}) {
    SCOPED_TRACE(name);
    auto o =
        run({{"onnx/model.onnx",
              model(ProtoWriter().message(5, external_tensor(name, "16", "16")))
                  .data()},
             {"onnx/" + std::string(name), data}});
    ASSERT_TRUE(o->artifact) << o->error().detail;
    EXPECT_EQ(o->artifact->format(), ContainerFormat::kOnnx);
    const TensorSet& set = graph_of(*o).tensors;
    const TensorDescriptor* big = tensor_named(set, "big");
    ASSERT_NE(big, nullptr);
    EXPECT_EQ(big->byte_extent, 16U);
    const StorageRange& s = set.storages[big->storage];
    const ManifestFile& file = o->handle->manifest().files.at(s.file_index);
    EXPECT_EQ(file.path, "onnx/" + std::string(name));
    EXPECT_EQ(file.role, FileRole::kExternalData);
    auto bytes = o->artifact->storage_bytes(set, big->storage);
    ASSERT_TRUE(bytes) << bytes.error().detail;
    EXPECT_TRUE(std::equal(bytes->begin(), bytes->end(), data.begin() + 16,
                           data.begin() + 32));
  }

  // A repository with a PyTorch checkpoint and an ONNX export keeps the
  // ONNX directory's ".bin" data out of the PyTorch plan.
  auto mixed = run({{"pytorch_model.bin", std::vector<std::byte>(8)},
                    {"onnx/model.onnx",
                     model(ProtoWriter().message(
                               5, external_tensor("weights.bin", "0", "16")))
                         .data()},
                    {"onnx/weights.bin", data}});
  ASSERT_TRUE(mixed->plan) << mixed->error().detail;
  ASSERT_EQ(mixed->plan->files.size(), 1U);
  EXPECT_EQ(mixed->plan->files[0].path, "pytorch_model.bin");
}

// Contract: discovery closes the package over the selected graph, external
// data referenced from nested graphs and repository sidecars, leaves
// unreferenced files out, honours an explicit filename selection, and reads
// only bounded metadata: a 2 MiB embedded initializer does not count against
// a 256 KiB per-read limit. Catches a missing dependency, an over-inclusive
// plan, or discovery reading tensor payloads.
TEST(OnnxTest, DiscoveryClosesExternalDataWithinMetadataBound) {
  const std::vector<std::byte> payload(2U << 20U, std::byte{1});
  const ProtoWriter graph =
      ProtoWriter()
          .message(5, raw_tensor("embedded", kInt8,
                                 {static_cast<std::int64_t>(payload.size())},
                                 payload))
          .message(1, if_node(ProtoWriter().message(
                          5, external_tensor("data/w.onnx_data", "", ""))));
  AcquisitionLimits limits;
  limits.max_metadata_bytes = 256U << 10U;
  auto o = run({{"onnx/model.onnx", model(graph).data()},
                {"onnx/data/w.onnx_data", std::vector<std::byte>(16)},
                {"onnx/unrelated.onnx_data", std::vector<std::byte>(4)},
                {"config.json", testing::to_bytes("{}")}},
               {}, limits);
  ASSERT_TRUE(o->plan) << o->error().detail;
  std::vector<std::pair<std::string, FileRole>> files;
  files.reserve(o->plan->files.size());
  for (const PlannedFile& f : o->plan->files) {
    files.emplace_back(f.path, f.role);
  }
  std::ranges::sort(files);
  EXPECT_EQ(files, (std::vector<std::pair<std::string, FileRole>>{
                       {"config.json", FileRole::kConfig},
                       {"onnx/data/w.onnx_data", FileRole::kExternalData},
                       {"onnx/model.onnx", FileRole::kGraph}}));

  // Two candidate graphs: an explicit filename selects one.
  auto chosen =
      run({{"a.onnx", model(ProtoWriter()).data()},
           {"b.onnx", model(ProtoWriter()).data()}},
          {}, {},
          VariantSelection{
              .filename = "b.onnx", .quantization = {}, .components = {}});
  ASSERT_TRUE(chosen->artifact) << chosen->error().detail;
  ASSERT_EQ(chosen->handle->manifest().files.size(), 1U);
  EXPECT_EQ(chosen->handle->manifest().files[0].path, "b.onnx");
}

struct Rejection {
  const char* name;
  std::vector<InMemoryFile> files;
  Stage stage;
  ErrorCode code;
  ParseLimits parse = {};
  AcquisitionLimits acquisition = {};
};

// Contract: input outside the accepted profile, damaged input and input
// exceeding configured bounds fail with a typed error from the boundary that
// detects it; inspection errors name the file and artifact. Each row catches
// the reader or discovery accepting that input or misreporting it.
TEST(OnnxTest, RejectsInputOutsideProfile) {
  const auto three = floats_le({1.0F, 2.0F, 3.0F});
  const auto graph_only = [](const ProtoWriter& graph) {
    return single_model(model(graph));
  };
  std::vector<std::byte> truncated = model(ProtoWriter().str(2, "main")).data();
  truncated.resize(truncated.size() - 3);
  const ProtoWriter branch = ProtoWriter().str(2, "then").message(
      5, raw_tensor("c", kFloat, {1}, floats_le({1.0F})));
  ProtoWriter deep = ProtoWriter().str(2, "leaf");
  for (int level = 0; level < 4; ++level) {
    deep = ProtoWriter().message(1, if_node(deep));
  }
  ProtoWriter many_nodes;
  for (int i = 0; i < 64; ++i) {
    many_nodes.message(1, ProtoWriter().str(4, "Relu").str(1, "x").str(2, "y"));
  }
  const std::vector<std::byte> external_data(32);
  const auto with_external = [&](std::string_view location,
                                 std::string_view offset) {
    return std::vector<InMemoryFile>{
        {"onnx/model.onnx",
         model(ProtoWriter().message(5, external_tensor(location, offset, "")))
             .data()},
        {"onnx/weights.onnx_data", external_data}};
  };
  ParseLimits shallow;
  shallow.max_nesting_depth = 3;
  AcquisitionLimits small_reads;
  small_reads.max_metadata_bytes = 128;

  const std::vector<Rejection> rows = {
      {"RawLengthMismatch",
       graph_only(
           ProtoWriter().message(5, raw_tensor("w", kFloat, {4}, three))),
       Stage::kInspection, ErrorCode::kMalformed},
      {"StringTensor",
       graph_only(ProtoWriter().message(5, ProtoWriter()
                                               .varint(1, 1)
                                               .varint(2, kString)
                                               .str(8, "s")
                                               .str(6, "x"))),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"SparseInitializer",
       graph_only(ProtoWriter().message(15, ProtoWriter())), Stage::kInspection,
       ErrorCode::kUnsupported},
      {"AttributeReference",
       graph_only(ProtoWriter().message(
           1,
           ProtoWriter().str(4, "Op").message(
               5, ProtoWriter().str(1, "a").str(21, "outer").varint(20, 2)))),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"DuplicateInitializer",
       graph_only(ProtoWriter()
                      .message(5, raw_tensor("w", kFloat, {3}, three))
                      .message(5, raw_tensor("w", kFloat, {3}, three))),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ElementCountMismatch",
       graph_only(ProtoWriter().message(5, ProtoWriter()
                                               .varint(1, 4)
                                               .varint(2, kInt8)
                                               .str(8, "i")
                                               .packed_varints(5, {1, 2, 3}))),
       Stage::kInspection, ErrorCode::kMalformed},
      {"DataFieldWrongForType",
       graph_only(ProtoWriter().message(5, ProtoWriter()
                                               .varint(1, 2)
                                               .varint(2, kFloat)
                                               .str(8, "f")
                                               .packed_varints(7, {1, 2}))),
       Stage::kInspection, ErrorCode::kMalformed},
      {"MissingData",
       graph_only(ProtoWriter().message(
           5, ProtoWriter().varint(1, 2).varint(2, kFloat).str(8, "f"))),
       Stage::kInspection, ErrorCode::kMalformed},
      {"NoGraph", single_model(ProtoWriter().varint(1, 9)), Stage::kInspection,
       ErrorCode::kMalformed},
      {"Truncated",
       {{"onnx/model.onnx", truncated}},
       Stage::kDiscovery,
       ErrorCode::kMalformed},
      // Protobuf wire format: groups are outside the profile; a varint
      // longer than ten bytes is damage.
      {"GroupWireType",
       {{"onnx/model.onnx",
         model(ProtoWriter())
             .append(std::vector<std::byte>{std::byte{0x9B}, std::byte{0x01}})
             .data()}},
       Stage::kDiscovery,
       ErrorCode::kUnsupported},
      {"OverlongVarint",
       {{"onnx/model.onnx",
         model(ProtoWriter())
             .append(std::vector<std::byte>{
                 std::byte{0x08}, std::byte{0xFF}, std::byte{0xFF},
                 std::byte{0xFF}, std::byte{0xFF}, std::byte{0xFF},
                 std::byte{0xFF}, std::byte{0xFF}, std::byte{0xFF},
                 std::byte{0xFF}, std::byte{0xFF}, std::byte{0x01}})
             .data()}},
       Stage::kDiscovery,
       ErrorCode::kMalformed},
      {"TrainingInfo",
       single_model(model(ProtoWriter()).message(20, ProtoWriter())),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"TensorNameRepeatedAcrossGraphs",
       graph_only(ProtoWriter().message(
           1, if_node(branch).message(5, ProtoWriter()
                                             .str(1, "branches")
                                             .message(11, branch)
                                             .varint(20, 10)))),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"NestingBeyondLimit", graph_only(deep), Stage::kInspection,
       ErrorCode::kLimitExceeded, shallow},
      {"ExternalDataPastFileEnd", with_external("weights.onnx_data", "24"),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ExternalDataOutsideArtifact", with_external("../weights.onnx_data", ""),
       Stage::kDiscovery, ErrorCode::kInconsistent},
      {"ExternalDataMissing",
       single_model(model(ProtoWriter().message(
           5, external_tensor("gone.onnx_data", "", "")))),
       Stage::kDiscovery, ErrorCode::kNotFound},
      {"AmbiguousGraphs",
       {{"a.onnx", model(ProtoWriter()).data()},
        {"b.onnx", model(ProtoWriter()).data()}},
       Stage::kDiscovery,
       ErrorCode::kInvalidArgument},
      {"GraphMetadataBeyondReadLimit",
       graph_only(many_nodes),
       Stage::kDiscovery,
       ErrorCode::kLimitExceeded,
       {},
       small_reads},
  };
  for (const Rejection& row : rows) {
    SCOPED_TRACE(row.name);
    auto o = run(row.files, row.parse, row.acquisition);
    ASSERT_FALSE(o->artifact);
    const Error& e = o->error();
    EXPECT_EQ(e.stage, row.stage) << e.detail;
    EXPECT_EQ(e.code, row.code) << e.detail;
    if (row.stage == Stage::kInspection && o->handle) {
      EXPECT_FALSE(e.file.empty());
      EXPECT_EQ(e.artifact, o->handle->manifest().id.hex);
    }
  }
}

}  // namespace
}  // namespace metallm::models
