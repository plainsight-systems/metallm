// Contract of PyTorch checkpoint artifacts through the public library:
// inspect() accepts ZIP/ZIP64 archives with stored members and the restricted
// state-dictionary pickle profile, preserving storage sharing, strides and
// offsets, and rejects everything else (including any global outside the
// rebuild allowlist) with typed errors; AcquisitionService::resolve prefers a
// shard index and ignores Core ML package members.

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
#include "support/index_check.hpp"
#include "support/pytorch_builder.hpp"

namespace metallm::models {
namespace {

using testing::InMemoryFile;
using testing::PickleWriter;
using testing::TempDir;
using testing::ZipMember;

class PytorchTest : public ::testing::Test {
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
  Result<ModelArtifact> inspect_archive(std::vector<std::byte> archive,
                                        const ParseLimits& limits = {}) {
    return inspect_files({{"pytorch_model.bin", std::move(archive)}}, limits);
  }

  // Resolves a local directory holding `files`.
  Result<DownloadPlan> resolve_dir(const std::vector<InMemoryFile>& files) {
    const TempDir source;
    for (const auto& file : files) {
      const auto target = source.path() / file.path;
      std::filesystem::create_directories(target.parent_path());
      std::ofstream out(target, std::ios::binary);
      out.write(reinterpret_cast<const char*>(file.bytes.data()),
                static_cast<std::streamsize>(file.bytes.size()));
    }
    AcquisitionService service(store_, nullptr, Credentials{},
                               AcquisitionLimits{});
    return service.resolve(
        ArtifactRequest{
            .source = LocalSource{.root = source.path(), .paths = {}},
            .selection = {},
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

std::vector<std::byte> state_dict_pickle() {
  PickleWriter p;
  p.empty_ordered_dict().op('q').op(0);  // BINPUT 0
  p.mark();
  p.string("w").tensor("FloatStorage", "0", 6, 0, {2, 3}, {3, 1});
  p.op('q').op(1);  // BINPUT 1: the tensor "w".
  p.string("wt").tensor("FloatStorage", "0", 6, 0, {3, 2}, {1, 3});
  p.string("b").tensor("HalfStorage", "1", 4, 1, {2}, {1});
  p.string("alias").op('h').op(1);  // BINGET 1: the same tensor object.
  p.op('u');
  return p.finish();
}

std::vector<ZipMember> checkpoint_members(std::vector<std::byte> pickle) {
  return {{"archive/data.pkl", std::move(pickle)},
          {"archive/byteorder", testing::to_bytes("little")},
          {"archive/data/0", testing::patterned(24)},
          {"archive/data/1", testing::patterned(8)},
          {"archive/version", testing::to_bytes("3\n")}};
}

// The state dictionary from ZIP and ZIP64 archives: encodings, contiguous and
// strided views sharing one storage, element offsets, memo aliases, and
// storage bytes served from the stored member; catches lost sharing, strides
// or offsets, or storages pointing outside their member.
TEST_F(PytorchTest, ExposesStateDictionaryWithSharedStorage) {
  for (const bool zip64 : {false, true}) {
    SCOPED_TRACE(zip64 ? "zip64" : "zip");
    auto artifact = inspect_archive(
        testing::zip_archive(checkpoint_members(state_dict_pickle()), zip64));
    ASSERT_TRUE(artifact) << artifact.error().detail;
    EXPECT_EQ(artifact->format(), ContainerFormat::kPytorch);
    const TensorSet* set = artifact->tensors();
    ASSERT_NE(set, nullptr);
    ASSERT_EQ(set->storages.size(), 2U);
    ASSERT_EQ(set->tensors.size(), 4U);

    const TensorDescriptor& w = tensor_named(*set, "w");
    EXPECT_EQ(w.encoding, Encoding::kF32);
    EXPECT_EQ(w.order, DimensionOrder::kOutermostFirst);
    EXPECT_EQ(w.dims, (std::vector<std::uint64_t>{2, 3}));
    EXPECT_TRUE(w.strides.empty());  // Contiguous.
    EXPECT_EQ(w.byte_extent, 24U);

    const TensorDescriptor& wt = tensor_named(*set, "wt");
    EXPECT_EQ(wt.storage, w.storage);
    EXPECT_EQ(wt.strides, (std::vector<std::int64_t>{1, 3}));
    EXPECT_EQ(wt.byte_extent, 24U);

    const TensorDescriptor& b = tensor_named(*set, "b");
    EXPECT_EQ(b.encoding, Encoding::kF16);
    EXPECT_EQ(b.byte_offset, 2U);  // One element of offset.
    EXPECT_EQ(b.byte_extent, 4U);
    EXPECT_NE(b.storage, w.storage);

    EXPECT_EQ(tensor_named(*set, "alias").storage, w.storage);

    auto bytes = artifact->storage_bytes(*set, w.storage);
    ASSERT_TRUE(bytes) << bytes.error().detail;
    const auto expected = testing::patterned(24);
    EXPECT_TRUE(std::equal(bytes->begin(), bytes->end(), expected.begin(),
                           expected.end()));
  }
}

// Nested dictionaries flatten to dotted names; catches a reader that drops
// or misnames tensors under a sub-dictionary such as {"model": {...}}.
TEST_F(PytorchTest, FlattensNestedDictionaries) {
  PickleWriter p;
  p.op('}').string("model").op('}');
  p.string("w").tensor("ByteStorage", "0", 8, 0, {8}, {1});
  p.op('s').op('s');
  auto artifact = inspect_archive(testing::zip_archive(
      {{"a/data.pkl", p.finish()}, {"a/data/0", testing::patterned(8)}}));
  ASSERT_TRUE(artifact) << artifact.error().detail;
  ASSERT_NE(artifact->tensors(), nullptr);
  EXPECT_TRUE(artifact->tensors()->find("model.w").has_value());
}

// Everything outside the accepted profile fails inspection with the
// documented code; catches executing or tolerating arbitrary globals,
// compressed or legacy archives, damaged pickles, storages that disagree
// with their records, big-endian data or exceeded nesting limits.
TEST_F(PytorchTest, RejectsInputOutsideProfile) {
  struct Row {
    const char* name;
    std::function<std::vector<std::byte>()> archive;
    ErrorCode code;
    const char* detail_mentions;
    ParseLimits limits;
  };
  const auto members = [](auto change) {
    return [=] {
      auto m = checkpoint_members(state_dict_pickle());
      change(m);
      return testing::zip_archive(m);
    };
  };
  const auto pickle_only = [](auto build) {
    return [=] {
      PickleWriter p;
      build(p);
      return testing::zip_archive({{"a/data.pkl", p.finish()}});
    };
  };
  ParseLimits shallow;
  shallow.max_nesting_depth = 1;
  const Row rows[] = {
      {"CompressedMember",
       members([](std::vector<ZipMember>& m) { m[2].method = 8; }),
       ErrorCode::kUnsupported,
       "",
       {}},
      {"LegacySerialization",
       [] { return PickleWriter().finish(); },
       ErrorCode::kUnsupported,
       "",
       {}},
      {"NotAnArchive",
       [] { return testing::to_bytes("not a checkpoint"); },
       ErrorCode::kMalformed,
       "",
       {}},
      {"GlobalOutsideAllowlist",
       pickle_only([](PickleWriter& p) {
         p.global("os", "system").string("echo").op(0x85).op('R');
       }),
       ErrorCode::kUnsupported,
       "os.system",
       {}},
      {"OpcodeOutsideProfile",
       [] {
         PickleWriter p;
         p.op('C').op(1).op('x');  // SHORT_BINBYTES
         return testing::zip_archive({{"a/data.pkl", p.finish()}});
       },
       ErrorCode::kUnsupported,
       "",
       {}},
      {"OldPickleProtocol",
       [] {
         return testing::zip_archive(
             {{"a/data.pkl", {std::byte{'}'}, std::byte{'.'}}}});
       },
       ErrorCode::kUnsupported,
       "",
       {}},
      {"NonTensorEntry",
       pickle_only([](PickleWriter& p) {
         p.op('}').string("step").integer(3).op('s');
       }),
       ErrorCode::kUnsupported,
       "",
       {}},
      {"PickleWithoutStop",
       [] {
         PickleWriter p;
         p.op('}');
         return testing::zip_archive({{"a/data.pkl", p.raw_bytes()}});
       },
       ErrorCode::kMalformed,
       "",
       {}},
      {"MissingStorageMember",
       members([](std::vector<ZipMember>& m) { m.erase(m.begin() + 3); }),
       ErrorCode::kInconsistent,
       "",
       {}},
      {"StorageOfWrongSize",
       members([](std::vector<ZipMember>& m) {
         m[2].data = testing::patterned(20);
       }),
       ErrorCode::kInconsistent,
       "",
       {}},
      {"ViewOutsideStorage",
       [] {
         PickleWriter p;
         p.op('}').string("w").tensor("FloatStorage", "0", 2, 1, {2}, {1});
         p.op('s');
         return testing::zip_archive(
             {{"a/data.pkl", p.finish()}, {"a/data/0", testing::patterned(8)}});
       },
       ErrorCode::kInconsistent,
       "",
       {}},
      {"BigEndian",
       members([](std::vector<ZipMember>& m) {
         m[1].data = testing::to_bytes("big");
       }),
       ErrorCode::kUnsupported,
       "",
       {}},
      {"NestingLimit",
       [] {
         return testing::zip_archive(checkpoint_members(state_dict_pickle()));
       },
       ErrorCode::kLimitExceeded, "", shallow},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto artifact = inspect_archive(row.archive(), row.limits);
    ASSERT_FALSE(artifact);
    EXPECT_EQ(artifact.error().code, row.code) << artifact.error().detail;
    EXPECT_EQ(artifact.error().stage, Stage::kInspection);
    EXPECT_EQ(artifact.error().file, "pytorch_model.bin");
    EXPECT_EQ(artifact.error().artifact, imported_id());
    EXPECT_NE(artifact.error().detail.find(row.detail_mentions),
              std::string::npos)
        << artifact.error().detail;
  }
}

// A shard index yields one storage per shard with each tensor bound to its
// own shard; catches tensors attributed to the wrong checkpoint file.
TEST_F(PytorchTest, ReconcilesShardIndex) {
  const auto shard = [](const std::string& name) {
    PickleWriter p;
    p.op('}').string(name).tensor("ByteStorage", "0", 4, 0, {4}, {1}).op('s');
    return testing::zip_archive(
        {{"a/data.pkl", p.finish()}, {"a/data/0", testing::patterned(4)}});
  };
  auto artifact = inspect_files(
      {{"pytorch_model.bin.index.json",
        testing::to_bytes(R"({"weight_map":{"x":"pytorch_model-1.bin",)"
                          R"("y":"pytorch_model-2.bin"}})")},
       {"pytorch_model-1.bin", shard("x")},
       {"pytorch_model-2.bin", shard("y")}});
  ASSERT_TRUE(artifact) << artifact.error().detail;
  const TensorSet* set = artifact->tensors();
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(set->storages.size(), 2U);
  const auto path_of = [&](std::string_view name) {
    const auto& storage = set->storages[tensor_named(*set, name).storage];
    return artifact->manifest().files[storage.file_index].path;
  };
  EXPECT_EQ(path_of("x"), "pytorch_model-1.bin");
  EXPECT_EQ(path_of("y"), "pytorch_model-2.bin");
}

// Resolution prefers a shard index (with the shards it names and sidecars)
// and otherwise takes the single checkpoint, never a Core ML package's
// weight.bin; catches .bin members of an .mlpackage treated as checkpoints.
TEST_F(PytorchTest, ResolvePrefersIndexAndIgnoresCoreMlMembers) {
  struct Row {
    const char* name;
    std::vector<InMemoryFile> files;
    std::vector<std::string> paths;
  };
  const auto w = testing::to_bytes("w");
  const Row rows[] = {
      {"ShardIndex",
       {{"pytorch_model.bin.index.json",
         testing::to_bytes(R"({"weight_map":{"x":"pytorch_model-1.bin"}})")},
        {"pytorch_model-1.bin", w},
        {"model.mlpackage/Data/weights/weight.bin", w},
        {"config.json", testing::to_bytes("{}")}},
       {"pytorch_model.bin.index.json", "pytorch_model-1.bin", "config.json"}},
      {"SingleCandidateWithoutStandardName",
       {{"weights/model.pt", w},
        {"model.mlpackage/Data/weights/weight.bin", w}},
       {"weights/model.pt"}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto plan = resolve_dir(row.files);
    ASSERT_TRUE(plan) << plan.error().detail;
    std::vector<std::string> paths;
    for (const auto& file : plan->files) {
      paths.push_back(file.path);
    }
    EXPECT_EQ(paths, row.paths);
  }
}

}  // namespace
}  // namespace metallm::models
