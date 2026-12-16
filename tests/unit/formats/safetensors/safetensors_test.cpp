// Contract of safetensors artifacts through the public library: inspect()
// accepts a strict JSON header, the dtype table and a data region tiled
// exactly by the tensors, reconciles a shard index with its shards, and
// rejects everything else with typed errors; AcquisitionService::resolve
// selects a single file or follows a shard index.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/index_check.hpp"
#include "support/safetensors_builder.hpp"

namespace metallm::models {
namespace {

using testing::InMemoryFile;
using testing::safetensors_file;
using testing::TempDir;

class SafetensorsTest : public ::testing::Test {
 protected:
  // Imports `files` and inspects the published artifact. An import failure
  // is returned as is (its stage is not kInspection).
  Result<ModelArtifact> inspect_files(const std::vector<InMemoryFile>& files,
                                      const ParseLimits& limits = {}) {
    auto handle = testing::import_files(store_, files);
    if (!handle) {
      return std::unexpected(handle.error());
    }
    handle_ = *handle;
    auto artifact = inspect(*handle_, limits);
    testing::expect_index_matches(store_, handle_->manifest().id, artifact,
                                  limits);
    return artifact;
  }

  // Resolves a local directory holding `files`.
  Result<DownloadPlan> resolve_dir(const std::vector<InMemoryFile>& files,
                                   VariantSelection selection,
                                   AcquisitionLimits limits = {}) {
    const TempDir source;
    for (const auto& file : files) {
      std::ofstream out(source.path() / file.path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(file.bytes.data()),
                static_cast<std::streamsize>(file.bytes.size()));
    }
    AcquisitionService service(store_, nullptr, Credentials{}, limits);
    return service.resolve(
        ArtifactRequest{
            .source = LocalSource{.root = source.path(), .paths = {}},
            .selection = std::move(selection),
            .dependencies = {}},
        nullptr, std::stop_token{});
  }

  // ID of the artifact the last inspect_files call imported.
  std::string imported_id() const {
    return handle_ ? handle_->manifest().id.hex : std::string();
  }

  TempDir dir_;
  ModelStore store_ = testing::open_store(dir_.path());
  std::optional<ArtifactHandle> handle_;
};

const TensorDescriptor& tensor_named(const TensorSet& set,
                                     std::string_view name) {
  static const TensorDescriptor kMissing{};
  const auto index = set.find(name);
  if (!index) {
    ADD_FAILURE() << "no tensor " << name;
    return kMissing;
  }
  return set.tensors[*index];
}

const MetadataEntry* find_key(const ModelArtifact& artifact,
                              std::string_view key) {
  for (const auto& entry : artifact.metadata()) {
    if (entry.key == key) {
      return &entry;
    }
  }
  return nullptr;
}

std::vector<std::string> plan_paths(const DownloadPlan& plan) {
  std::vector<std::string> out;
  out.reserve(plan.files.size());
  for (const auto& file : plan.files) {
    out.push_back(file.path);
  }
  return out;
}

constexpr std::string_view kHeader =
    R"({"__metadata__":{"format":"pt"},)"
    R"("a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},)"
    R"("b":{"dtype":"F8_E4M3","shape":[4],"data_offsets":[12,16]}})";

// Tensors over the single data-region storage, header metadata with its
// provenance, and borrowed payload bytes; catches wrong offsets, encodings,
// dimension order or a storage that misses the header length.
TEST_F(SafetensorsTest, ExposesTensorsOverOneStorage) {
  auto artifact =
      inspect_files({{"model.safetensors", safetensors_file(kHeader, 16)}});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  EXPECT_EQ(artifact->format(), ContainerFormat::kSafetensors);
  const TensorSet* set = artifact->tensors();
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(set->storages.size(), 1U);
  EXPECT_EQ(set->storages[0].offset, 8 + kHeader.size());
  EXPECT_EQ(set->storages[0].length, 16U);
  const TensorDescriptor& a = tensor_named(*set, "a");
  EXPECT_EQ(a.encoding, Encoding::kBF16);
  EXPECT_EQ(a.order, DimensionOrder::kOutermostFirst);
  EXPECT_EQ(a.dims, (std::vector<std::uint64_t>{2, 3}));
  EXPECT_EQ(a.byte_offset, 0U);
  EXPECT_EQ(a.byte_extent, 12U);
  EXPECT_EQ(tensor_named(*set, "b").encoding, Encoding::kF8E4M3);

  auto bytes = artifact->storage_bytes(*set, a.storage);
  ASSERT_TRUE(bytes) << bytes.error().detail;
  ASSERT_EQ(bytes->size(), 16U);
  EXPECT_EQ((*bytes)[15], std::byte{15});  // The builder's pattern.

  const MetadataEntry* format =
      find_key(*artifact, "model.safetensors:__metadata__.format");
  ASSERT_NE(format, nullptr);
  EXPECT_EQ(std::get<std::string>(format->value.value), "pt");
  EXPECT_EQ(format->origin, MetadataEntry::Origin::kSafetensorsHeader);
}

// A space-padded header and rank-0 tensors are inside the profile; catches a
// reader that trims or rejects padding, or treats scalars as malformed.
TEST_F(SafetensorsTest, AcceptsPaddedHeaderAndScalars) {
  const std::string header =
      R"({"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}    )";
  auto artifact =
      inspect_files({{"model.safetensors", safetensors_file(header, 4)}});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  ASSERT_NE(artifact->tensors(), nullptr);
  EXPECT_TRUE(tensor_named(*artifact->tensors(), "s").dims.empty());
}

std::vector<std::byte> shard(const std::string& name) {
  return safetensors_file(
      R"({")" + name + R"(":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})",
      4);
}

std::vector<std::byte> index_json(const std::string& map) {
  return testing::to_bytes(R"({"metadata":{"total_size":8},"weight_map":{)" +
                           map + "}}");
}

// Everything outside the profile, and shard indexes that disagree with their
// shards, fail inspection with the documented code; catches accepting holes,
// overlaps, unknown dtypes, a lying index or exceeded limits.
TEST_F(SafetensorsTest, RejectsInputOutsideProfile) {
  struct Row {
    const char* name;
    std::vector<InMemoryFile> files;
    ErrorCode code;
    ParseLimits limits;
  };
  const auto single = [](const std::string& header, std::size_t data) {
    return std::vector<InMemoryFile>{
        {"model.safetensors", safetensors_file(header, data)}};
  };
  const auto sharded = [](const std::string& map) {
    return std::vector<InMemoryFile>{
        {"model.safetensors.index.json", index_json(map)},
        {"s1.safetensors", shard("x")},
        {"s2.safetensors", shard("y")}};
  };
  auto truncated = safetensors_file(kHeader, 0);
  truncated.resize(20);
  ParseLimits small_header;
  small_header.max_header_bytes = 16;
  const Row rows[] = {
      {"HeaderNotStartingWithBrace",
       single(" " + std::string(kHeader), 16),
       ErrorCode::kMalformed,
       {}},
      {"DuplicateKeys",
       single(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},)"
              R"("a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
              2),
       ErrorCode::kMalformed,
       {}},
      {"Hole",
       single(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", 2),
       ErrorCode::kMalformed,
       {}},
      {"Overlap",
       single(R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},)"
              R"("b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}})",
              3),
       ErrorCode::kMalformed,
       {}},
      {"UncoveredTrailingData",
       single(R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})", 3),
       ErrorCode::kMalformed,
       {}},
      {"ExtentDisagreesWithShape",
       single(R"({"a":{"dtype":"F16","shape":[2],"data_offsets":[0,2]}})", 2),
       ErrorCode::kMalformed,
       {}},
      {"UnknownDtype",
       single(R"({"a":{"dtype":"I128","shape":[1],"data_offsets":[0,16]}})",
              16),
       ErrorCode::kUnsupported,
       {}},
      {"FractionalBytePacking",
       single(R"({"a":{"dtype":"F4","shape":[3],"data_offsets":[0,2]}})", 2),
       ErrorCode::kMalformed,
       {}},
      // The header is strict RFC 8259 JSON, parsed within a depth bound.
      {"JsonTrailingComma",
       single(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},})", 1),
       ErrorCode::kMalformed,
       {}},
      {"JsonInvalidUtf8",
       single("{\"\xff\":{\"dtype\":\"U8\",\"shape\":[1],"
              "\"data_offsets\":[0,1]}}",
              1),
       ErrorCode::kMalformed,
       {}},
      {"JsonLoneSurrogate",
       single(R"({"\ud800":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
              1),
       ErrorCode::kMalformed,
       {}},
      {"JsonUnterminated",
       single(R"({"a":{"dtype":"U8")", 1),
       ErrorCode::kMalformed,
       {}},
      {"JsonNestingBeyondLimit",
       single(R"({"__metadata__":{"k":[[[[[1]]]]]}})", 0),
       ErrorCode::kLimitExceeded,
       {}},
      {"HeaderPastEndOfFile",
       {{"model.safetensors", truncated}},
       ErrorCode::kMalformed,
       {}},
      {"HeaderLimit", single(std::string(kHeader), 16),
       ErrorCode::kLimitExceeded, small_header},
      {"IndexNamesWrongShard",
       sharded(R"("x":"s2.safetensors","y":"s2.safetensors")"),
       ErrorCode::kInconsistent,
       {}},
      {"IndexNamesAbsentTensor",
       sharded(R"("x":"s1.safetensors","y":"s2.safetensors",)"
               R"("z":"s2.safetensors")"),
       ErrorCode::kInconsistent,
       {}},
      {"ShardHoldsUnindexedTensor",
       sharded(R"("x":"s1.safetensors","q":"s2.safetensors")"),
       ErrorCode::kInconsistent,
       {}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto artifact = inspect_files(row.files, row.limits);
    ASSERT_FALSE(artifact);
    EXPECT_EQ(artifact.error().code, row.code) << artifact.error().detail;
    EXPECT_EQ(artifact.error().stage, Stage::kInspection);
    EXPECT_EQ(artifact.error().artifact, imported_id());
    EXPECT_FALSE(artifact.error().file.empty());
  }
}

// A consistent shard index yields one storage per shard and exposes the
// index metadata; catches tensors bound to the wrong shard storage.
TEST_F(SafetensorsTest, ReconcilesShardIndex) {
  auto artifact =
      inspect_files({{"model.safetensors.index.json",
                      index_json(R"("x":"model-00001-of-00002.safetensors",)"
                                 R"("y":"model-00002-of-00002.safetensors")")},
                     {"model-00001-of-00002.safetensors", shard("x")},
                     {"model-00002-of-00002.safetensors", shard("y")}});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  const TensorSet* set = artifact->tensors();
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(set->storages.size(), 2U);
  const auto path_of = [&](std::string_view name) {
    const auto& storage = set->storages[tensor_named(*set, name).storage];
    return artifact->manifest().files[storage.file_index].path;
  };
  EXPECT_EQ(path_of("x"), "model-00001-of-00002.safetensors");
  EXPECT_EQ(path_of("y"), "model-00002-of-00002.safetensors");
  const MetadataEntry* total =
      find_key(*artifact, "model.safetensors.index.json:metadata.total_size");
  ASSERT_NE(total, nullptr);
  EXPECT_EQ(std::get<std::uint64_t>(total->value.value), 8U);
}

// Resolution picks the index and exactly the shards it names (in order) plus
// sidecars, or the single selected file; catches unlisted weights leaking
// into the artifact or shards missing from it.
TEST_F(SafetensorsTest, ResolveSelectsIndexOrSingleFile) {
  struct Row {
    const char* name;
    std::vector<InMemoryFile> files;
    VariantSelection selection;
    std::string canonical;
    std::vector<std::string> paths;
  };
  const auto w = testing::to_bytes("w");
  const auto braces = testing::to_bytes("{}");
  const Row rows[] = {
      {"FollowsShardIndex",
       {{"model.safetensors.index.json",
         testing::to_bytes(
             R"({"weight_map":{"x":"model-00001-of-00002.safetensors",)"
             R"("y":"model-00002-of-00002.safetensors"}})")},
        {"model-00001-of-00002.safetensors", w},
        {"model-00002-of-00002.safetensors", w},
        {"config.json", braces},
        {"other.safetensors", w}},
       {},
       "model.safetensors.index.json",
       {"model.safetensors.index.json", "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors", "config.json"}},
      {"SingleFileWithSidecar",
       {{"model.safetensors", w}, {"generation_config.json", braces}},
       {},
       "",
       {"model.safetensors", "generation_config.json"}},
      {"FilenameChoosesAmongFiles",
       {{"a.safetensors", w}, {"b.safetensors", w}},
       {.filename = "b.safetensors", .quantization = {}, .components = {}},
       "b.safetensors",
       {"b.safetensors"}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto plan = resolve_dir(row.files, row.selection);
    ASSERT_TRUE(plan) << plan.error().detail;
    if (!row.canonical.empty()) {
      EXPECT_EQ(plan->selection, row.canonical);
    }
    EXPECT_EQ(plan_paths(*plan), row.paths);
  }
}

// Unresolvable packages fail discovery with a typed error; catches guessing
// between files, a GGUF quantization selector matching non-GGUF files,
// publishing an index whose shards are absent, or reading metadata past the
// configured limit.
TEST_F(SafetensorsTest, ResolveRejectsUnresolvablePackages) {
  struct Row {
    const char* name;
    std::vector<InMemoryFile> files;
    VariantSelection selection;
    AcquisitionLimits limits;
    ErrorCode code;
  };
  const auto w = testing::to_bytes("w");
  AcquisitionLimits tiny_metadata;
  tiny_metadata.max_metadata_bytes = 8;
  const Row rows[] = {
      {"AmbiguousFiles",
       {{"a.safetensors", w}, {"b.safetensors", w}},
       {},
       {},
       ErrorCode::kInvalidArgument},
      {"QuantizationSelectorMatchesNoGguf",
       {{"model.safetensors", w}},
       {.filename = {}, .quantization = "Q4_K_M", .components = {}},
       {},
       ErrorCode::kNotFound},
      {"UnlistedFilename",
       {{"model.safetensors", w}},
       {.filename = "nope.safetensors", .quantization = {}, .components = {}},
       {},
       ErrorCode::kNotFound},
      {"IndexNamesAbsentShard",
       {{"model.safetensors.index.json",
         testing::to_bytes(R"({"weight_map":{"x":"missing.safetensors"}})")}},
       {},
       {},
       ErrorCode::kInconsistent},
      {"MetadataLimit",
       {{"model.safetensors.index.json",
         testing::to_bytes(R"({"weight_map":{"x":"model.safetensors"}})")},
        {"model.safetensors", w}},
       {},
       tiny_metadata,
       ErrorCode::kLimitExceeded},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto plan = resolve_dir(row.files, row.selection, row.limits);
    ASSERT_FALSE(plan);
    EXPECT_EQ(plan.error().code, row.code) << plan.error().detail;
    EXPECT_EQ(plan.error().stage, Stage::kDiscovery);
  }
}

}  // namespace
}  // namespace metallm::models
