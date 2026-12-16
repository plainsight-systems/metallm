// Contracts of Core ML support, observed through the public interface: a
// local import (AcquisitionService) closes Core ML packages from the listing,
// and models::inspect() exposes specifications and packages as a
// FrameworkProgram with model type and bindings; ML programs also expose a MIL
// GraphProgram whose blob weights resolve into the package and are validated
// against the MIL blob storage format; compiled packages expose files only.
// Input outside the accepted profile fails with a typed error at the boundary
// that detects it.
//
// Fixtures are built in-test with field numbers from mlmodel/format/
// {Model,FeatureTypes,MIL}.proto and the blob layout from mlmodel/src/
// MILBlob/Blob/StorageFormat.hpp at apple/coremltools
// a207b1a3452eafe02f2d870f486287834af2c82d.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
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

// Access to an optional the test asserted on; throws (failing the test)
// instead of dereferencing an empty optional.
template <class T>
const T& present(const std::optional<T>& value) {
  if (!value) {
    throw std::logic_error("expected a value");
  }
  return *value;
}

using testing::InMemoryFile;
using testing::ProtoWriter;
using testing::TempDir;

// MIL DataType.
constexpr std::uint64_t kMilFp16 = 10;
constexpr std::uint64_t kMilFp32 = 11;
constexpr std::uint64_t kMilString = 2;
constexpr std::uint64_t kMilBool = 1;
// ArrayFeatureType.ArrayDataType.
constexpr std::uint64_t kArrayFloat32 = 65568;

ProtoWriter map_entry(std::string_view key, const ProtoWriter& value) {
  return ProtoWriter().str(1, key).message(2, value);
}

ProtoWriter tensor_type(std::uint64_t dtype,
                        std::initializer_list<std::uint64_t> dims) {
  ProtoWriter t = ProtoWriter().varint(1, dtype).varint(2, dims.size());
  for (const std::uint64_t d : dims) {
    t.message(3, ProtoWriter().message(1, ProtoWriter().varint(1, d)));
  }
  return ProtoWriter().message(1, t);  // ValueType.tensorType
}

ProtoWriter named(std::string_view name, const ProtoWriter& type) {
  return ProtoWriter().str(1, name).message(2, type);
}

ProtoWriter blob_value(const ProtoWriter& type, std::string_view file,
                       std::uint64_t offset) {
  return ProtoWriter().message(2, type).message(
      5, ProtoWriter().str(1, file).varint(2, offset));
}

ProtoWriter immediate(const ProtoWriter& type, std::uint32_t kind,
                      const ProtoWriter& repeated) {
  return ProtoWriter().message(2, type).message(
      3, ProtoWriter().message(1, ProtoWriter().message(kind, repeated)));
}

ProtoWriter float_scalar(float value) {
  return immediate(tensor_type(kMilFp32, {}), 1,
                   ProtoWriter().packed_floats(1, {value}));
}

ProtoWriter string_scalar(std::string_view value) {
  return immediate(tensor_type(kMilString, {}), 4, ProtoWriter().str(1, value));
}

ProtoWriter argument(std::initializer_list<std::string_view> names) {
  ProtoWriter a;
  for (const std::string_view n : names) {
    a.message(1, ProtoWriter().str(1, n));
  }
  return a;
}

ProtoWriter const_op(std::string_view output, const ProtoWriter& type,
                     const ProtoWriter& value) {
  return ProtoWriter()
      .str(1, "const")
      .message(3, named(output, type))
      .message(5, map_entry("name", string_scalar(output)))
      .message(5, map_entry("val", value));
}

// MIL blob storage file with one fp16 blob of `count` elements at offset 64.
std::vector<std::byte> blob_file(std::uint32_t version, std::uint32_t sentinel,
                                 std::uint32_t dtype, std::uint64_t size) {
  testing::Bytes b;
  b.put<std::uint32_t>(1).put<std::uint32_t>(version).zeros(56);
  b.put<std::uint32_t>(sentinel)
      .put<std::uint32_t>(dtype)
      .put<std::uint64_t>(size)
      .put<std::uint64_t>(128)
      .put<std::uint64_t>(0)
      .zeros(32);
  for (std::uint64_t i = 0; i < size; ++i) {
    b.put<std::uint8_t>(static_cast<std::uint8_t>(i + 1));
  }
  return b.take();
}

ProtoWriter feature(std::string_view name, const ProtoWriter& type) {
  return ProtoWriter().str(1, name).message(3, type);
}

ProtoWriter array_type(std::initializer_list<std::int64_t> shape) {
  return ProtoWriter().message(
      5, ProtoWriter().packed_varints(1, shape).varint(2, kArrayFloat32));
}

ProtoWriter description() {
  return ProtoWriter()
      .message(1, feature("x", array_type({1, 4})))
      .message(10, feature("y", ProtoWriter().message(2, ProtoWriter())))
      .message(100,
               ProtoWriter()
                   .str(3, "tester")
                   .message(100, map_entry("com.example.k", ProtoWriter())));
}

ProtoWriter program(const ProtoWriter& block) {
  const ProtoWriter function =
      ProtoWriter()
          .message(1, named("x", tensor_type(kMilFp32, {1, 4})))
          .str(2, "CoreML7")
          .message(3, map_entry("CoreML7", block));
  return ProtoWriter().varint(1, 1).message(2, map_entry("main", function));
}

ProtoWriter ml_program_block(std::string_view blob_path, std::uint64_t offset) {
  const ProtoWriter inner_block = ProtoWriter().str(2, "z").message(
      3, const_op("z", tensor_type(kMilFp32, {}), float_scalar(2.0F)));
  return ProtoWriter()
      .str(2, "y")
      .message(3, const_op("w", tensor_type(kMilFp16, {4}),
                           blob_value(tensor_type(kMilFp16, {4}), blob_path,
                                      offset)))
      .message(3, const_op("s", tensor_type(kMilFp32, {}), float_scalar(0.5F)))
      .message(3, ProtoWriter()
                      .str(1, "add")
                      .message(2, map_entry("x", argument({"x"})))
                      .message(2, map_entry("y", argument({"w"})))
                      .message(3, named("y", tensor_type(kMilFp32, {1, 4}))))
      .message(3, ProtoWriter()
                      .str(1, "cond")
                      .message(3, named("c", tensor_type(kMilBool, {})))
                      .message(4, inner_block));
}

std::vector<std::byte> ml_program_spec(const ProtoWriter& block) {
  return ProtoWriter()
      .varint(1, 8)  // specificationVersion
      .message(2, description())
      .message(502, program(block))
      .data();
}

std::vector<std::byte> package_manifest() {
  return testing::to_bytes(
      R"({"fileFormatVersion":"1.0.0","itemInfoEntries":{"A":{"author":)"
      R"("com.apple.CoreML","description":"spec","name":"model.mlmodel",)"
      R"("path":"com.apple.CoreML/model.mlmodel"}},"rootModelIdentifier":"A"})");
}

constexpr std::uint64_t kMilInt8 = 21;
constexpr std::uint64_t kMilInt32 = 23;
constexpr std::uint64_t kMilInt64 = 24;

ProtoWriter mil_function(const ProtoWriter& block) {
  return ProtoWriter()
      .message(1, named("x", tensor_type(kMilFp32, {1, 4})))
      .str(2, "CoreML7")
      .message(3, map_entry("CoreML7", block));
}

ProtoWriter program_of(
    std::initializer_list<std::pair<std::string_view, ProtoWriter>> functions) {
  ProtoWriter p = ProtoWriter().varint(1, 1);
  for (const auto& [name, block] : functions) {
    p.message(2, map_entry(name, mil_function(block)));
  }
  return p;
}

std::vector<std::byte> spec_of(const ProtoWriter& desc,
                               const ProtoWriter& prog) {
  return ProtoWriter().varint(1, 8).message(2, desc).message(502, prog).data();
}

std::vector<InMemoryFile> single_spec(std::vector<std::byte> spec) {
  return {{"m.mlmodel", std::move(spec)}};
}

// A block whose only operation is a const with an immediate value.
ProtoWriter const_block(std::string_view output, std::uint64_t dtype,
                        std::initializer_list<std::uint64_t> dims,
                        std::uint32_t kind, const ProtoWriter& repeated) {
  const ProtoWriter type = tensor_type(dtype, dims);
  return ProtoWriter().str(2, output).message(
      3, const_op(output, type, immediate(type, kind, repeated)));
}

const Attribute* attribute_named(const Node& node, std::string_view name) {
  for (const Attribute& a : node.attributes) {
    if (a.name == name) {
      return &a;
    }
  }
  return nullptr;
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
  AcquisitionService service(*o->store, nullptr, Credentials{},
                             AcquisitionLimits{});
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
  static const GraphProgram kEmpty{};
  if (!o.artifact || o.artifact->graph() == nullptr) {
    ADD_FAILURE() << "no graph program";
    return kEmpty;
  }
  return *o.artifact->graph();
}

const FrameworkProgram& framework_of(const Outcome& o) {
  static const FrameworkProgram kEmpty{};
  if (!o.artifact || o.artifact->framework() == nullptr) {
    ADD_FAILURE() << "no framework program";
    return kEmpty;
  }
  return *o.artifact->framework();
}

const TensorDescriptor* tensor_named(const TensorSet& set,
                                     std::string_view name) {
  const auto index = set.find(name);
  return index ? &set.tensors[*index] : nullptr;
}

std::vector<InMemoryFile> package_files(std::vector<std::byte> spec,
                                        std::vector<std::byte> weights) {
  return {
      {"m.mlpackage/Manifest.json", package_manifest()},
      {"m.mlpackage/Data/com.apple.CoreML/model.mlmodel", std::move(spec)},
      {"m.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
       std::move(weights)},
  };
}

std::vector<InMemoryFile> mil_program(const ProtoWriter& block) {
  return single_spec(spec_of(description(), program_of({{"main", block}})));
}

// Contract: a specification exposes a FrameworkProgram with its version, model
// type, files, typed input/output bindings, an empty state list and its
// metadata (including user-defined keys), and no graph for non-program model
// types. Catches lost or mistyped bindings or metadata.
TEST(CoreMlTest, ReadsSpecificationBindingsAndMetadata) {
  const auto spec = ProtoWriter()
                        .varint(1, 4)
                        .message(2, description())
                        .message(500, ProtoWriter())  // neuralNetwork
                        .data();
  auto o = run({{"m.mlmodel", spec}});
  ASSERT_TRUE(o->artifact) << o->error().detail;
  EXPECT_EQ(o->artifact->format(), ContainerFormat::kCoreMl);
  EXPECT_EQ(o->artifact->graph(), nullptr);
  const FrameworkProgram& f = framework_of(*o);
  EXPECT_EQ(f.form, FrameworkProgram::Form::kSpecification);
  EXPECT_EQ(f.specification_version, 4);
  EXPECT_EQ(f.model_type, "neuralNetwork");
  EXPECT_EQ(f.files, (std::vector<std::uint32_t>{0}));
  ASSERT_EQ(present(f.inputs).size(), 1U);
  EXPECT_EQ(present(f.inputs)[0].name, "x");
  EXPECT_EQ(present(f.inputs)[0].kind, FeatureBinding::Kind::kMultiArray);
  EXPECT_EQ(present(f.inputs)[0].encoding, Encoding::kF32);
  EXPECT_EQ(present(f.inputs)[0].shape,
            (std::vector<Dimension>{std::uint64_t{1}, std::uint64_t{4}}));
  ASSERT_EQ(present(f.outputs).size(), 1U);
  EXPECT_EQ(present(f.outputs)[0].kind, FeatureBinding::Kind::kDouble);
  EXPECT_TRUE(present(f.states).empty());
  const auto& metadata = o->artifact->metadata();
  ASSERT_EQ(metadata.size(), 2U);
  EXPECT_EQ(metadata[0].key, "author");
  EXPECT_EQ(metadata[1].key, "userDefined.com.example.k");
  EXPECT_EQ(metadata[0].origin, MetadataEntry::Origin::kCoreMlMetadata);
}

// Contract: an ML program package is a FrameworkProgram over all package
// files and a MIL GraphProgram: functions as graphs, blob constants as tensors
// served from weights/weight.bin, rank-0 immediates as scalar attributes,
// named arguments flattened with their binding recorded, and nested blocks as
// referenced graphs. Package membership wins over the member's .bin suffix.
// Catches a regression in MIL graph construction or blob addressing.
TEST(CoreMlTest, ExposesMlProgramPackageAsMilGraph) {
  auto o = run(package_files(
      ml_program_spec(ml_program_block("@model_path/weights/weight.bin", 64)),
      blob_file(2, 0xDEADBEEF, 1, 8)));
  ASSERT_TRUE(o->artifact) << o->error().detail;
  EXPECT_EQ(o->artifact->format(), ContainerFormat::kCoreMl);
  const FrameworkProgram& f = framework_of(*o);
  EXPECT_EQ(f.form, FrameworkProgram::Form::kPackage);
  EXPECT_EQ(f.model_type, "mlProgram");
  EXPECT_EQ(f.specification_version, 8);
  EXPECT_EQ(f.files.size(), 3U);

  const GraphProgram& p = graph_of(*o);
  EXPECT_EQ(p.dialect, "coreml-mil");
  EXPECT_EQ(p.ir_version, 1);
  ASSERT_EQ(p.opsets.size(), 1U);
  EXPECT_EQ(p.opsets[0].domain, "CoreML7");
  EXPECT_EQ(p.opsets[0].version, 7);
  ASSERT_EQ(p.graphs.size(), 2U);
  const Graph& main = p.graphs[0];
  EXPECT_EQ(main.name, "main");
  ASSERT_EQ(main.inputs.size(), 1U);
  EXPECT_EQ(main.inputs[0].encoding, Encoding::kF32);
  ASSERT_EQ(main.outputs.size(), 1U);
  EXPECT_EQ(main.outputs[0].name, "y");
  EXPECT_EQ(main.outputs[0].encoding, Encoding::kF32);
  ASSERT_EQ(main.nodes.size(), 4U);

  // Blob-backed constant: named after its output, served from weight.bin.
  const TensorDescriptor* w = tensor_named(p.tensors, "w");
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(w->encoding, Encoding::kF16);
  EXPECT_EQ(w->dims, (std::vector<std::uint64_t>{4}));
  EXPECT_EQ(w->byte_extent, 8U);
  const StorageRange& s = p.tensors.storages[w->storage];
  EXPECT_EQ(o->handle->manifest().files.at(s.file_index).path,
            "m.mlpackage/Data/com.apple.CoreML/weights/weight.bin");
  auto bytes = o->artifact->storage_bytes(p.tensors, w->storage);
  ASSERT_TRUE(bytes) << bytes.error().detail;
  const std::vector<std::byte> expected = {
      std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4},
      std::byte{5}, std::byte{6}, std::byte{7}, std::byte{8}};
  EXPECT_TRUE(std::equal(bytes->begin(), bytes->end(), expected.begin(),
                         expected.end()));
  EXPECT_EQ(main.nodes[0].name, "w");

  // Rank-0 immediates are scalar attributes, not tensors.
  const Attribute* val = attribute_named(main.nodes[1], "val");
  ASSERT_NE(val, nullptr);
  EXPECT_EQ(std::get<double>(val->value), 0.5);
  EXPECT_EQ(tensor_named(p.tensors, "s"), nullptr);

  // Named inputs: flattened in parameter order, with the binding recorded.
  const Node& add = main.nodes[2];
  EXPECT_EQ(add.op_type, "add");
  EXPECT_EQ(add.inputs, (std::vector<std::string>{"x", "w"}));
  const Attribute* bound = attribute_named(add, "input:y");
  ASSERT_NE(bound, nullptr);
  EXPECT_EQ(std::get<std::vector<std::string>>(bound->value),
            (std::vector<std::string>{"w"}));

  // Nested block: a further graph referenced from the operation.
  const Attribute* blocks = attribute_named(main.nodes[3], "blocks");
  ASSERT_NE(blocks, nullptr);
  const auto& refs = std::get<std::vector<Attribute::GraphRef>>(blocks->value);
  ASSERT_EQ(refs.size(), 1U);
  EXPECT_EQ(p.graphs[refs[0].graph].nodes.size(), 1U);
  EXPECT_EQ(p.graphs[refs[0].graph].outputs[0].name, "z");
}

// Contract: a compiled package exposes its files as a compiled
// FrameworkProgram with no bindings and no graph before preparation. Catches
// a reader that parses compiled internals or invents bindings.
TEST(CoreMlTest, CompiledPackageExposesFilesOnly) {
  auto o = run({{"m.mlmodelc/model.mil", testing::to_bytes("program")},
                {"m.mlmodelc/coremldata.bin", testing::to_bytes("data")},
                {"m.mlmodelc/weights/weight.bin", testing::to_bytes("w")}});
  ASSERT_TRUE(o->artifact) << o->error().detail;
  const FrameworkProgram& f = framework_of(*o);
  EXPECT_EQ(f.form, FrameworkProgram::Form::kCompiled);
  EXPECT_EQ(f.files.size(), 3U);
  EXPECT_FALSE(f.inputs);
  EXPECT_FALSE(f.outputs);
  EXPECT_FALSE(f.states);
  EXPECT_EQ(o->artifact->graph(), nullptr);
}

// Contract: with several functions, the description's default function comes
// first and supplies the framework bindings. Catches function ordering or
// default-function selection regressions.
TEST(CoreMlTest, SelectsDefaultFunction) {
  const auto described = [](std::string_view name, std::string_view input) {
    return ProtoWriter()
        .str(1, name)
        .message(2, feature(input, array_type({1, 4})))
        .message(3, feature("y", ProtoWriter().message(2, ProtoWriter())));
  };
  const ProtoWriter desc = ProtoWriter()
                               .message(20, described("first", "x1"))
                               .message(20, described("second", "x2"))
                               .str(21, "second");
  const ProtoWriter a = const_block("a", kMilFp32, {2}, 1,
                                    ProtoWriter().packed_floats(1, {1, 2}));
  const ProtoWriter b = const_block("b", kMilFp32, {2}, 1,
                                    ProtoWriter().packed_floats(1, {3, 4}));
  auto o = run(
      single_spec(spec_of(desc, program_of({{"first", a}, {"second", b}}))));
  ASSERT_TRUE(o->artifact) << o->error().detail;
  const GraphProgram& p = graph_of(*o);
  ASSERT_EQ(p.graphs.size(), 2U);
  EXPECT_EQ(p.graphs[0].name, "second");
  EXPECT_EQ(p.graphs[1].name, "first");
  EXPECT_EQ(present(framework_of(*o).inputs)[0].name, "x2");
}

// Contract: immediate tensor values are described in place: float and byte
// payloads as raw storage, integer and bool payloads as kPackedVarint with
// the element width of the MIL type. Catches a wrong storage form, width,
// stored length or decoded extent.
TEST(CoreMlTest, DescribesImmediateTensorValues) {
  struct Case {
    const char* name;
    std::uint64_t dtype;
    std::uint64_t count;
    std::uint32_t kind;
    ProtoWriter repeated;
    StorageRange::Form form;
    unsigned width;
    std::uint64_t length;  // Stored payload bytes.
    std::uint64_t extent;  // Decoded bytes.
  };
  const auto raw = [](std::size_t n) {
    return ProtoWriter().bytes(1, std::vector<std::byte>(n, std::byte{1}));
  };
  const std::vector<Case> cases = {
      {"Floats", kMilFp32, 2, 1, ProtoWriter().packed_floats(1, {1, 2}),
       StorageRange::Form::kRaw, 0, 8, 8},
      {"Fp16Bytes", kMilFp16, 2, 7, raw(4), StorageRange::Form::kRaw, 0, 4, 4},
      {"Int32", kMilInt32, 3, 2, ProtoWriter().packed_varints(1, {1, -1, 300}),
       StorageRange::Form::kPackedVarint, 4, 13, 12},
      {"Int8", kMilInt8, 2, 2, ProtoWriter().packed_varints(1, {-1, 5}),
       StorageRange::Form::kPackedVarint, 1, 11, 2},
      {"Bools", kMilBool, 2, 3, ProtoWriter().packed_varints(1, {0, 1}),
       StorageRange::Form::kPackedVarint, 1, 2, 2},
      {"LongInts", kMilInt64, 2, 5, ProtoWriter().packed_varints(1, {7, -7}),
       StorageRange::Form::kPackedVarint, 8, 11, 16},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto o = run(
        mil_program(const_block("c", c.dtype, {c.count}, c.kind, c.repeated)));
    ASSERT_TRUE(o->artifact) << o->error().detail;
    const GraphProgram& p = graph_of(*o);
    const TensorDescriptor* t = tensor_named(p.tensors, "c");
    ASSERT_NE(t, nullptr);
    const StorageRange& s = p.tensors.storages[t->storage];
    EXPECT_EQ(s.form, c.form);
    EXPECT_EQ(s.varint_element_bytes, c.width);
    EXPECT_EQ(s.length, c.length);
    EXPECT_EQ(t->byte_extent, c.extent);
    EXPECT_EQ(s.file_index, 0U);
  }
}

// Contract: inline tensor arguments become synthesized, named tensors used as
// node inputs, and inline scalars become attributes rather than inputs.
// Catches lost inline arguments or scalars misread as tensor inputs.
TEST(CoreMlTest, MapsInlineArguments) {
  const ProtoWriter inline_tensor = immediate(
      tensor_type(kMilInt32, {2}), 2, ProtoWriter().packed_varints(1, {1, 1}));
  const ProtoWriter block = ProtoWriter().str(2, "y").message(
      3, ProtoWriter()
             .str(1, "conv")
             .message(2, map_entry("x", argument({"x"})))
             .message(2, map_entry("strides", ProtoWriter().message(
                                                  1, ProtoWriter().message(
                                                         2, inline_tensor))))
             .message(2, map_entry("pad_type",
                                   ProtoWriter().message(
                                       1, ProtoWriter().message(
                                              2, string_scalar("valid")))))
             .message(3, named("y", tensor_type(kMilFp32, {1, 4}))));
  auto o = run(mil_program(block));
  ASSERT_TRUE(o->artifact) << o->error().detail;
  const GraphProgram& p = graph_of(*o);
  const Node& conv = p.graphs[0].nodes[0];
  EXPECT_EQ(conv.inputs, (std::vector<std::string>{"x", "#y/strides/0"}));
  const TensorDescriptor* strides = tensor_named(p.tensors, "#y/strides/0");
  ASSERT_NE(strides, nullptr);
  EXPECT_EQ(strides->encoding, Encoding::kI32);
  const Attribute* pad = attribute_named(conv, "pad_type");
  ASSERT_NE(pad, nullptr);
  EXPECT_EQ(std::get<std::string>(pad->value), "valid");
  EXPECT_EQ(attribute_named(conv, "input:pad_type"), nullptr);
}

// Contract: discovery closes a Core ML package from the listing alone: every
// package member as a framework-package file plus repository sidecars, other
// files left out, and an explicit filename selecting one of several
// packages. File contents are not consulted, so damaged package contents
// still import and fail at inspection. Catches an incomplete package plan or
// content errors surfacing as acquisition failures.
TEST(CoreMlTest, DiscoveryClosesPackageFromListing) {
  auto o = run({{"m.mlpackage/Manifest.json", testing::to_bytes("not json")},
                {"m.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                 testing::to_bytes("garbage")},
                {"m.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
                 testing::to_bytes("w")},
                {"tokenizer.json", testing::to_bytes("{}")},
                {"README.md", testing::to_bytes("readme")}});
  ASSERT_TRUE(o->handle) << o->error().detail;
  std::vector<std::pair<std::string, FileRole>> files;
  files.reserve(o->handle->manifest().files.size());
  for (const ManifestFile& f : o->handle->manifest().files) {
    files.emplace_back(f.path, f.role);
  }
  std::ranges::sort(files);
  EXPECT_EQ(files,
            (std::vector<std::pair<std::string, FileRole>>{
                {"m.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                 FileRole::kFrameworkPackage},
                {"m.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
                 FileRole::kFrameworkPackage},
                {"m.mlpackage/Manifest.json", FileRole::kFrameworkPackage},
                {"tokenizer.json", FileRole::kTokenizer}}));
  ASSERT_FALSE(o->artifact);
  EXPECT_EQ(o->artifact.error().stage, Stage::kInspection);

  const auto nn = ProtoWriter().varint(1, 4).message(500, ProtoWriter()).data();
  auto chosen = run(
      {{"a.mlmodel", nn}, {"b.mlmodelc/model.mil", testing::to_bytes("p")}}, {},
      VariantSelection{
          .filename = "b.mlmodelc", .quantization = {}, .components = {}});
  ASSERT_TRUE(chosen->handle) << chosen->error().detail;
  ASSERT_EQ(chosen->handle->manifest().files.size(), 1U);
  EXPECT_EQ(chosen->handle->manifest().files[0].path, "b.mlmodelc/model.mil");
}

struct Rejection {
  const char* name;
  std::vector<InMemoryFile> files;
  Stage stage;
  ErrorCode code;
  ParseLimits parse = {};
  VariantSelection selection = {};
};

// Contract: input outside the accepted profile, damaged input and input
// exceeding configured bounds fail with a typed error from the boundary that
// detects it; inspection errors name the file and artifact. Each row catches
// the reader or discovery accepting that input or misreporting it.
TEST(CoreMlTest, RejectsInputOutsideProfile) {
  const auto blob_package = [](std::vector<std::byte> weights,
                               std::string_view path, std::uint64_t offset) {
    return package_files(ml_program_spec(ml_program_block(path, offset)),
                         std::move(weights));
  };
  constexpr std::string_view kBlob = "@model_path/weights/weight.bin";
  const auto good_blob = [] { return blob_file(2, 0xDEADBEEF, 1, 8); };
  const auto with_manifest = [&](const std::string& manifest) {
    auto files = blob_package(good_blob(), kBlob, 64);
    files[0].bytes = testing::to_bytes(manifest);
    return files;
  };
  const auto manifest = [](std::string_view version, std::string_view root,
                           std::string_view path) {
    return std::string(R"({"fileFormatVersion":")") + std::string(version) +
           R"(","itemInfoEntries":{"A":{"path":")" + std::string(path) +
           R"("}},"rootModelIdentifier":")" + std::string(root) + R"("})";
  };
  const std::string good_path = "com.apple.CoreML/model.mlmodel";
  const auto immediate_program = [](std::uint64_t dtype, std::uint64_t count,
                                    std::uint32_t kind,
                                    const ProtoWriter& repeated) {
    return mil_program(const_block("c", dtype, {count}, kind, repeated));
  };
  const auto nn = ProtoWriter().varint(1, 4).message(500, ProtoWriter()).data();
  std::vector<std::byte> truncated = nn;
  truncated.pop_back();
  truncated.push_back(std::byte{0x05});  // Length 5 beyond the end.
  ProtoWriter deep = ProtoWriter().str(2, "leaf");
  for (int level = 0; level < 4; ++level) {
    deep =
        ProtoWriter().message(3, ProtoWriter().str(1, "cond").message(4, deep));
  }
  ParseLimits shallow;
  shallow.max_nesting_depth = 3;
  const ProtoWriter a = const_block("a", kMilFp32, {2}, 1,
                                    ProtoWriter().packed_floats(1, {1, 2}));
  const auto described = [](std::string_view name, std::string_view input) {
    return ProtoWriter()
        .str(1, name)
        .message(2, feature(input, array_type({1, 4})))
        .message(3, feature("y", ProtoWriter().message(2, ProtoWriter())));
  };
  const ProtoWriter two_functions_desc =
      ProtoWriter()
          .message(20, described("first", "x1"))
          .message(20, described("second", "x2"))
          .str(21, "second");

  const std::vector<Rejection> rows = {
      // MIL blob storage.
      {"BlobSentinel", blob_package(blob_file(2, 0x12345678, 1, 8), kBlob, 64),
       Stage::kInspection, ErrorCode::kMalformed},
      {"BlobDataType", blob_package(blob_file(2, 0xDEADBEEF, 2, 8), kBlob, 64),
       Stage::kInspection, ErrorCode::kInconsistent},
      {"BlobSize", blob_package(blob_file(2, 0xDEADBEEF, 1, 6), kBlob, 64),
       Stage::kInspection, ErrorCode::kMalformed},
      {"BlobVersion", blob_package(blob_file(1, 0xDEADBEEF, 1, 8), kBlob, 64),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"BlobOffsetPastEnd", blob_package(good_blob(), kBlob, 4096),
       Stage::kInspection, ErrorCode::kMalformed},
      {"BlobFileMissing",
       blob_package(good_blob(), "@model_path/weights/other.bin", 64),
       Stage::kInspection, ErrorCode::kInconsistent},
      {"BlobPathEscapes", blob_package(good_blob(), "../weight.bin", 64),
       Stage::kInspection, ErrorCode::kInconsistent},
      // Package manifest.
      {"ManifestNewerMajor", with_manifest(manifest("2.0.0", "A", good_path)),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"ManifestNewerPatch", with_manifest(manifest("1.0.1", "A", good_path)),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"ManifestBadVersion", with_manifest(manifest("one", "A", good_path)),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ManifestUnknownRoot", with_manifest(manifest("1.0.0", "B", good_path)),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ManifestPathEscapes",
       with_manifest(manifest("1.0.0", "A", "../model.mlmodel")),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ManifestNotJson", with_manifest("{"), Stage::kInspection,
       ErrorCode::kMalformed},
      // Specifications.
      {"SpecWithoutModelType",
       {{"m.mlmodel", ProtoWriter().varint(1, 4).data()}},
       Stage::kInspection,
       ErrorCode::kMalformed},
      {"SpecUnknownModelType",
       {{"m.mlmodel",
         ProtoWriter().varint(1, 4).message(9999, ProtoWriter()).data()}},
       Stage::kInspection,
       ErrorCode::kUnsupported},
      {"SpecTruncated",
       {{"m.mlmodel", truncated}},
       Stage::kInspection,
       ErrorCode::kMalformed},
      // Immediate values.
      {"ImmediateKindMismatch",
       immediate_program(kMilInt32, 2, 1,
                         ProtoWriter().packed_floats(1, {1, 2})),
       Stage::kInspection, ErrorCode::kInconsistent},
      {"ImmediateCountMismatch",
       immediate_program(kMilInt32, 3, 2, ProtoWriter().packed_varints(1, {1})),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ImmediateLengthMismatch",
       immediate_program(
           kMilFp16, 2, 7,
           ProtoWriter().bytes(1, std::vector<std::byte>(3, std::byte{1}))),
       Stage::kInspection, ErrorCode::kMalformed},
      {"ImmediateStrings",
       immediate_program(kMilString, 2, 4,
                         ProtoWriter().str(1, "a").str(1, "b")),
       Stage::kInspection, ErrorCode::kUnsupported},
      // MIL program structure.
      {"BlockNestingBeyondLimit",
       single_spec(spec_of(description(), program(deep))), Stage::kInspection,
       ErrorCode::kLimitExceeded, shallow},
      {"TensorNameRepeatedAcrossFunctions",
       single_spec(spec_of(two_functions_desc,
                           program_of({{"first", a}, {"second", a}}))),
       Stage::kInspection, ErrorCode::kUnsupported},
      {"DefaultFunctionMissing",
       single_spec(spec_of(description(), program_of({{"other", a}}))),
       Stage::kInspection, ErrorCode::kMalformed},
      // Discovery.
      {"AmbiguousModels",
       {{"a.mlmodel", nn}, {"b.mlmodel", nn}},
       Stage::kDiscovery,
       ErrorCode::kInvalidArgument},
      {"SelectedModelMissing",
       {{"a.mlmodel", nn}, {"b.mlmodel", nn}},
       Stage::kDiscovery,
       ErrorCode::kNotFound,
       {},
       VariantSelection{
           .filename = "c.mlmodel", .quantization = {}, .components = {}}},
      {"PackageWithoutManifest",
       {{"m.mlpackage/Data/com.apple.CoreML/model.mlmodel", nn}},
       Stage::kDiscovery,
       ErrorCode::kInconsistent},
  };
  for (const Rejection& row : rows) {
    SCOPED_TRACE(row.name);
    auto o = run(row.files, row.parse, row.selection);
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
