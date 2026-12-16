// Contract of GGUF artifacts through the public library: inspect() accepts
// the documented reader profile (versions 2-3, little-endian, power-of-two
// alignment, aligned, in-bounds and non-overlapping tensors, known type
// codes, consistent split series) and rejects everything else with typed
// errors; AcquisitionService::resolve selects a complete GGUF variant.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/artifact.hpp"
#include "support/fixtures.hpp"
#include "support/gguf_builder.hpp"
#include "support/index_check.hpp"

namespace metallm::models {
namespace {

using testing::GgufBuilder;
using testing::InMemoryFile;
using testing::TempDir;

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kQ4K = 12;

class GgufTest : public ::testing::Test {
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

  // Resolves a local directory holding `files` (empty content allowed: GGUF
  // discovery works from file names).
  Result<DownloadPlan> resolve_dir(const std::vector<std::string>& paths,
                                   VariantSelection selection) {
    const TempDir source;
    for (const auto& path : paths) {
      const auto target = source.path() / path;
      std::filesystem::create_directories(target.parent_path());
      std::ofstream(target) << "x";
    }
    AcquisitionService service(store_, nullptr, Credentials{},
                               AcquisitionLimits{});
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

GgufBuilder basic() {
  GgufBuilder b;
  b.kv_string("general.architecture", "qwen3")
      .kv_u32("qwen3.block_count", 2)
      .kv_string_array("tokenizer.ggml.tokens", {"a", "b", "c"})
      .tensor("token_embd.weight", {4, 2}, kF32, 32)
      .tensor("blk.0.attn_q.weight", {256, 2}, kQ4K, 288);
  return b;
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

// Metadata (typed values, provenance, repository JSON flattened with its
// path) and the tensor directory over one aligned storage; catches wrong
// encodings, dimension order, offsets or lost sidecar metadata.
TEST_F(GgufTest, ExposesMetadataAndTensorDirectory) {
  auto artifact = inspect_files(
      {{"model.gguf", basic().build()},
       {"config.json", testing::to_bytes(R"({"hidden_size":64})")}});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  EXPECT_EQ(artifact->format(), ContainerFormat::kGguf);

  const MetadataEntry* arch = find_key(*artifact, "general.architecture");
  ASSERT_NE(arch, nullptr);
  EXPECT_EQ(std::get<std::string>(arch->value.value), "qwen3");
  EXPECT_EQ(arch->origin, MetadataEntry::Origin::kGgufKeyValue);
  EXPECT_EQ(artifact->manifest().files[arch->file_index].path, "model.gguf");
  const MetadataEntry* blocks = find_key(*artifact, "qwen3.block_count");
  ASSERT_NE(blocks, nullptr);
  EXPECT_EQ(std::get<std::uint64_t>(blocks->value.value), 2U);
  const MetadataEntry* tokens = find_key(*artifact, "tokenizer.ggml.tokens");
  ASSERT_NE(tokens, nullptr);
  const auto& list = std::get<MetadataValue::Array>(tokens->value.value);
  ASSERT_EQ(list.size(), 3U);
  EXPECT_EQ(std::get<std::string>(list[2].value), "c");
  const MetadataEntry* hidden = find_key(*artifact, "config.json:hidden_size");
  ASSERT_NE(hidden, nullptr);
  EXPECT_EQ(hidden->origin, MetadataEntry::Origin::kJsonAsset);

  const TensorSet* set = artifact->tensors();
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(set->storages.size(), 1U);
  const StorageRange& storage = set->storages[0];
  const ManifestFile& file = artifact->manifest().files[storage.file_index];
  EXPECT_EQ(file.path, "model.gguf");
  EXPECT_EQ(storage.offset % 32, 0U);
  EXPECT_EQ(storage.offset + storage.length, file.length);

  ASSERT_EQ(set->tensors.size(), 2U);
  const TensorDescriptor& q = tensor_named(*set, "blk.0.attn_q.weight");
  EXPECT_EQ(q.encoding, Encoding::kGgmlQ4K);
  EXPECT_EQ(q.order, DimensionOrder::kInnermostFirst);
  EXPECT_EQ(q.dims, (std::vector<std::uint64_t>{256, 2}));
  EXPECT_EQ(outermost_first(q), (std::vector<std::uint64_t>{2, 256}));
  EXPECT_EQ(q.byte_offset, 32U);  // After 32 bytes of F32, aligned to 32.
  EXPECT_EQ(q.byte_extent, 288U);
  EXPECT_TRUE(q.strides.empty());
  EXPECT_EQ(q.storage, 0U);

  // Tensor bytes are served from the mapped file, not copied.
  auto bytes = artifact->storage_bytes(*set, q.storage);
  ASSERT_TRUE(bytes) << bytes.error().detail;
  EXPECT_EQ(bytes->size(), storage.length);
}

// Accepted profile variants other than the basic file; catches a reader that
// rejects version 2, ignores general.alignment, lacks newer type codes or
// matches the file suffix case-sensitively.
TEST_F(GgufTest, AcceptsProfileVariants) {
  struct Row {
    const char* name;
    std::function<GgufBuilder()> build;
    std::function<void(const TensorSet&)> check;
    std::string path = "model.gguf";
  };
  const Row rows[] = {
      {"UppercaseSuffix", basic,
       [](const TensorSet& set) { EXPECT_EQ(set.tensors.size(), 2U); },
       "MODEL.GGUF"},
      {"VersionTwo",
       [] {
         auto b = basic();
         b.version(2);
         return b;
       },
       [](const TensorSet& set) { EXPECT_EQ(set.tensors.size(), 2U); }},
      {"CustomAlignment",
       [] {
         GgufBuilder b;
         b.alignment(64).tensor("a", {3}, kF32, 12).tensor("b", {3}, kF32, 12);
         return b;
       },
       [](const TensorSet& set) {
         EXPECT_EQ(set.storages[0].offset % 64, 0U);
         EXPECT_EQ(tensor_named(set, "b").byte_offset, 64U);
       }},
      {"NewerTypeCodes",
       [] {
         GgufBuilder b;
         b.tensor("nv", {64}, 40, 36).tensor("f8", {32}, 43, 32);
         return b;
       },
       [](const TensorSet& set) {
         EXPECT_EQ(tensor_named(set, "nv").encoding, Encoding::kGgmlNvfp4);
         EXPECT_EQ(tensor_named(set, "f8").encoding, Encoding::kF8E4M3);
       }},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto artifact = inspect_files({{row.path, row.build().build()}});
    ASSERT_TRUE(artifact) << artifact.error().detail;
    ASSERT_NE(artifact->tensors(), nullptr);
    row.check(*artifact->tensors());
  }
}

std::vector<std::byte> split_part(std::uint16_t no, std::uint16_t count,
                                  const std::string& tensor) {
  GgufBuilder b;
  b.kv_u16("split.no", no).kv_u16("split.count", count);
  if (no == 0) {
    b.kv_string("general.architecture", "qwen3")
        .kv_i32("split.tensors.count", 2);
  }
  b.tensor(tensor, {8}, kF32, 32);
  return b.build();
}

// Everything outside the profile fails inspection with the documented code,
// naming the artifact and file; catches a reader that accepts damaged or
// unsupported input, or reports it with the wrong code.
TEST_F(GgufTest, RejectsInputOutsideProfile) {
  struct Row {
    const char* name;
    std::function<std::vector<InMemoryFile>()> files;
    ErrorCode code;
    const char* file;
    ParseLimits limits;
  };
  const auto one = [](const GgufBuilder& b) {
    return std::vector<InMemoryFile>{{"model.gguf", b.build()}};
  };
  const auto with = [&](auto change) {
    return [=] {
      auto b = basic();
      change(b);
      return one(b);
    };
  };
  const auto raw = [&](auto change) {
    return [=] {
      auto bytes = basic().build();
      change(bytes);
      return std::vector<InMemoryFile>{{"model.gguf", bytes}};
    };
  };
  const auto made = [&](auto build) {
    return [=] {
      GgufBuilder b;
      build(b);
      return one(b);
    };
  };
  ParseLimits small_arrays;
  small_arrays.max_array_elements = 2;
  const Row rows[] = {
      {"BigEndian",
       with([](GgufBuilder& b) { b.version(0x03000000U); }),
       ErrorCode::kUnsupported,
       "model.gguf",
       {}},
      {"VersionOne",
       with([](GgufBuilder& b) { b.version(1); }),
       ErrorCode::kUnsupported,
       "model.gguf",
       {}},
      {"MissingMagic",
       raw([](std::vector<std::byte>& bytes) { bytes[0] = std::byte{'X'}; }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"TruncatedHeader",
       raw([](std::vector<std::byte>& bytes) { bytes.resize(40); }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"UnknownTypeCode",
       made([](GgufBuilder& b) { b.tensor("retired", {32}, 4, 32); }),
       ErrorCode::kUnsupported,
       "model.gguf",
       {}},
      {"MisalignedTensor",
       made([](GgufBuilder& b) { b.tensor("a", {4}, kF32, 16, 16); }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"OverlappingTensors",
       made([](GgufBuilder& b) {
         b.tensor("a", {16}, kF32, 64, 0).tensor("b", {16}, kF32, 64, 32);
       }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"TensorPastEndOfData",
       with([](GgufBuilder& b) { b.data_adjust(-1); }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"NonPowerOfTwoAlignment",
       made([](GgufBuilder& b) {
         b.kv_u32("general.alignment", 48).tensor("a", {4}, kF32, 16);
       }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"DuplicateKeys",
       made([](GgufBuilder& b) { b.kv_u32("k", 1).kv_u32("k", 2); }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"InvalidBoolean",
       made([](GgufBuilder& b) { b.kv_bool("flag", 2); }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"NestedArrays",
       made([](GgufBuilder& b) {
         testing::Bytes payload;
         payload.put<std::uint32_t>(9).put<std::uint64_t>(0);
         b.kv_raw("nested", 9, payload.take());
       }),
       ErrorCode::kUnsupported,
       "model.gguf",
       {}},
      {"PartialBlocks",
       made([](GgufBuilder& b) { b.tensor("q", {33}, kQ8_0, 34); }),
       ErrorCode::kMalformed,
       "model.gguf",
       {}},
      {"ArrayLimit", [&] { return one(basic()); }, ErrorCode::kLimitExceeded,
       "model.gguf", small_arrays},
      {"SplitNumberMismatch",
       [] {
         return std::vector<InMemoryFile>{
             {"m-00001-of-00002.gguf", split_part(0, 2, "a")},
             {"m-00002-of-00002.gguf", split_part(0, 2, "b")}};
       },
       ErrorCode::kInconsistent,
       "m-00002-of-00002.gguf",
       {}},
      {"TensorRepeatedAcrossSplits",
       [] {
         return std::vector<InMemoryFile>{
             {"m-00001-of-00002.gguf", split_part(0, 2, "a")},
             {"m-00002-of-00002.gguf", split_part(1, 2, "a")}};
       },
       ErrorCode::kInconsistent,
       "",
       {}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto artifact = inspect_files(row.files(), row.limits);
    ASSERT_FALSE(artifact);
    EXPECT_EQ(artifact.error().code, row.code) << artifact.error().detail;
    EXPECT_EQ(artifact.error().stage, Stage::kInspection);
    EXPECT_EQ(artifact.error().artifact, imported_id());
    if (*row.file != '\0') {
      EXPECT_EQ(artifact.error().file, row.file);
    }
  }
}

// A split series becomes one tensor set with one storage per part in part
// order, regardless of file order; catches storages bound to the wrong part.
TEST_F(GgufTest, CombinesSplitSeriesInPartOrder) {
  auto artifact =
      inspect_files({{"m-00002-of-00002.gguf", split_part(1, 2, "b")},
                     {"m-00001-of-00002.gguf", split_part(0, 2, "a")}});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  const TensorSet* set = artifact->tensors();
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(set->storages.size(), 2U);
  const auto path_of = [&](std::uint32_t storage) {
    return artifact->manifest().files[set->storages[storage].file_index].path;
  };
  EXPECT_EQ(path_of(0), "m-00001-of-00002.gguf");
  EXPECT_EQ(path_of(1), "m-00002-of-00002.gguf");
  EXPECT_EQ(tensor_named(*set, "a").storage, 0U);
  EXPECT_EQ(tensor_named(*set, "b").storage, 1U);
  EXPECT_NE(find_key(*artifact, "general.architecture"), nullptr);
}

std::vector<std::string> variants() {
  return {"model-Q4_K_M.gguf",
          "model-Q4_K_S.gguf",
          "Q8_0/model-Q8_0-00001-of-00002.gguf",
          "Q8_0/model-Q8_0-00002-of-00002.gguf",
          "tokenizer.json",
          "config.json",
          "README.md"};
}

// Selection resolves to exactly one complete variant (whole split series in
// part order) plus sidecars, excluding other variants and unrelated files;
// catches partial series, wrong variant or missing sidecars in the plan.
TEST_F(GgufTest, ResolveSelectsCompleteVariant) {
  struct Row {
    const char* name;
    VariantSelection selection;
    std::string canonical;
    std::vector<std::string> weights;
  };
  const Row rows[] = {
      {"QuantizationLabelIgnoresCase",
       {.filename = {}, .quantization = "q4_k_m", .components = {}},
       "Q4_K_M",
       {"model-Q4_K_M.gguf"}},
      {"QuantizationSelectsSeries",
       {.filename = {}, .quantization = "Q8_0", .components = {}},
       "Q8_0",
       {"Q8_0/model-Q8_0-00001-of-00002.gguf",
        "Q8_0/model-Q8_0-00002-of-00002.gguf"}},
      {"FilenameSelectsItsWholeSeries",
       {.filename = "Q8_0/model-Q8_0-00002-of-00002.gguf",
        .quantization = {},
        .components = {}},
       "",
       {"Q8_0/model-Q8_0-00001-of-00002.gguf",
        "Q8_0/model-Q8_0-00002-of-00002.gguf"}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto plan = resolve_dir(variants(), row.selection);
    ASSERT_TRUE(plan) << plan.error().detail;
    if (!row.canonical.empty()) {
      EXPECT_EQ(plan->selection, row.canonical);
    }
    std::vector<std::string> weights;
    std::vector<std::string> all;
    for (const auto& file : plan->files) {
      all.push_back(file.path);
      if (file.role == FileRole::kWeights) {
        weights.push_back(file.path);
      }
    }
    EXPECT_EQ(weights, row.weights);
    EXPECT_NE(std::find(all.begin(), all.end(), "tokenizer.json"), all.end());
    EXPECT_NE(std::find(all.begin(), all.end(), "config.json"), all.end());
    EXPECT_EQ(std::find(all.begin(), all.end(), "README.md"), all.end());
  }
}

// Unresolvable selections fail discovery with a typed error that lists what
// the package offers; catches silently picking a variant, matching labels by
// substring, or publishing an incomplete or unrelated set of GGUF files.
TEST_F(GgufTest, ResolveRejectsUnresolvableSelections) {
  struct Row {
    const char* name;
    std::vector<std::string> paths;
    VariantSelection selection;
    ErrorCode code;
    std::vector<std::string> detail_mentions;
  };
  const Row rows[] = {
      {"NoSelectionAmongVariants",
       variants(),
       {},
       ErrorCode::kInvalidArgument,
       {"model-Q4_K_M.gguf", "(2 parts)"}},
      {"LabelMatchesWholeTokensOnly",
       variants(),
       {.filename = {}, .quantization = "Q4_K", .components = {}},
       ErrorCode::kNotFound,
       {"model-Q4_K_S.gguf"}},
      {"IncompleteSeries",
       {"m-00001-of-00003.gguf", "m-00002-of-00003.gguf"},
       {},
       ErrorCode::kInconsistent,
       {}},
      {"UnrelatedFiles",
       {"a.gguf", "b.gguf"},
       {},
       ErrorCode::kInvalidArgument,
       {"a.gguf", "b.gguf"}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto plan = resolve_dir(row.paths, row.selection);
    ASSERT_FALSE(plan);
    EXPECT_EQ(plan.error().code, row.code) << plan.error().detail;
    EXPECT_EQ(plan.error().stage, Stage::kDiscovery);
    for (const auto& mention : row.detail_mentions) {
      EXPECT_NE(plan.error().detail.find(mention), std::string::npos)
          << plan.error().detail;
    }
  }
}

}  // namespace
}  // namespace metallm::models
