// Contracts of the artifact store, observed through ModelStore and
// ArtifactHandle with artifacts published by the public local import:
// explicit root, content-derived IDs, manifest round trip and tamper
// detection, length revalidation on mapping, leases that deletion waits for,
// and stale deletion markers.

#include "metallm/models/store.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <stdexcept>
#include <stop_token>
#include <thread>

#include "metallm/models/acquisition.hpp"
#include "support/fixtures.hpp"

namespace metallm::models {
namespace {

using testing::InMemoryFile;
using testing::TempDir;

// A single-tensor F32 safetensors package of `elements` values whose payload
// bytes are all `payload`.
std::vector<InMemoryFile> package(char payload,
                                  std::string path = "w.safetensors",
                                  std::size_t elements = 2) {
  std::string header = R"({"w":{"dtype":"F32","shape":[)" +
                       std::to_string(elements) + R"(],"data_offsets":[0,)" +
                       std::to_string(4 * elements) + "]}}";
  while ((8 + header.size()) % 8 != 0) {
    header.push_back(' ');
  }
  std::string file(8, '\0');
  const std::uint64_t length = header.size();
  std::memcpy(file.data(), &length, sizeof(length));
  file += header + std::string(4 * elements, payload);
  return {{std::move(path), testing::to_bytes(file)}};
}

// Imports `files` from the fixed local directory `root` through the public
// service. The source locator is part of the artifact ID, so tests comparing
// IDs import from the same root.
ArtifactHandle import_from(const ModelStore& store,
                           const std::filesystem::path& root,
                           const std::vector<InMemoryFile>& files) {
  LocalSource source{.root = root, .paths = {}};
  for (const auto& file : files) {
    std::filesystem::create_directories((root / file.path).parent_path());
    std::ofstream out(root / file.path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(file.bytes.data()),
              static_cast<std::streamsize>(file.bytes.size()));
    source.paths.push_back(file.path);
  }
  AcquisitionLimits limits;
  limits.min_free_disk_bytes = 0;
  AcquisitionService service(store, nullptr, Credentials{}, limits);
  auto plan = service.resolve(
      ArtifactRequest{.source = source, .selection = {}, .dependencies = {}},
      nullptr, {});
  if (!plan) {
    throw std::runtime_error(plan.error().detail.str());
  }
  auto handle = service.acquire(*plan, nullptr, {});
  if (!handle) {
    throw std::runtime_error(handle.error().detail.str());
  }
  return *std::move(handle);
}

// Index of `path` in the manifest.
std::uint32_t index_of(const ArtifactHandle& handle, std::string_view path) {
  const auto& files = handle.manifest().files;
  for (std::uint32_t i = 0; i < files.size(); ++i) {
    if (files[i].path == path) {
      return i;
    }
  }
  ADD_FAILURE() << "no file " << path;
  return 0;
}

// Contract: the library has no default root.
TEST(StoreTest, RequiresExplicitRoot) {
  auto store = ModelStore::open(ModelStoreConfig{});
  ASSERT_FALSE(store);
  EXPECT_EQ(store.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(store.error().stage, Stage::kConfiguration);
}

// Contract: opening creates the layout and reports the canonical root.
TEST(StoreTest, CreatesLayoutAndReportsCanonicalRoot) {
  TempDir dir;
  auto store = ModelStore::open(ModelStoreConfig{
      .model_directory = dir.path() / "a" / ".." / "store", .limits = {}});
  ASSERT_TRUE(store) << store.error().detail;
  EXPECT_EQ(store->effective_directory(), dir.path() / "store");
  EXPECT_TRUE(std::filesystem::is_directory(dir.path() / "store" / "staging"));
  EXPECT_TRUE(
      std::filesystem::is_directory(dir.path() / "store" / "artifacts"));
  EXPECT_TRUE(std::filesystem::is_directory(dir.path() / "store" / "derived"));
}

// Contract: identical bytes publish once under one ID; different bytes get
// a different ID; mapped bytes are the published bytes. (Re-importing
// same-length changed bytes is an acquisition contract: see
// LocalImportTest.ReimportOfChangedBytesPublishesNewArtifact.)
TEST(StoreTest, PublicationIsIdempotentAndContentAddressed) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const auto root = dir.path() / "pkg";
  const ArtifactHandle first = import_from(store, root, package('a'));
  const ArtifactHandle again = import_from(store, root, package('a'));
  const ArtifactHandle other =
      import_from(store, root, package('b', "w.safetensors", 4));
  EXPECT_EQ(first.manifest().id, again.manifest().id);
  EXPECT_NE(first.manifest().id, other.manifest().id);
  auto ids = store.list();
  ASSERT_TRUE(ids);
  EXPECT_EQ(ids->size(), 2U);

  auto mapping = first.map_file(0);
  ASSERT_TRUE(mapping);
  const std::string bytes(
      reinterpret_cast<const char*>(mapping->bytes().data()),
      mapping->bytes().size());
  EXPECT_EQ(testing::to_bytes(bytes), package('a')[0].bytes);
}

// Contract: a manifest reopened by another store instance is the one that
// was published, including non-ASCII paths and roles.
TEST(StoreTest, ReopenedArtifactHasSameManifest) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  auto files = package('a', "mod\u00e8le \"q\"/w.safetensors");
  files.push_back({"config.json", testing::to_bytes(R"({"a":1})")});
  const ArtifactHandle handle = testing::publish_files(store, files);
  auto reopened =
      testing::open_store(dir.path()).open_artifact(handle.manifest().id);
  ASSERT_TRUE(reopened) << reopened.error().detail;
  const ArtifactManifest& before = handle.manifest();
  const ArtifactManifest& after = reopened->manifest();
  EXPECT_EQ(after.id, before.id);
  EXPECT_EQ(after.selection, before.selection);
  ASSERT_EQ(after.files.size(), 2U);
  for (std::size_t i = 0; i < after.files.size(); ++i) {
    EXPECT_EQ(after.files[i].path, before.files[i].path);
    EXPECT_EQ(after.files[i].role, before.files[i].role);
    EXPECT_EQ(after.files[i].length, before.files[i].length);
    EXPECT_EQ(after.files[i].content_digest, before.files[i].content_digest);
  }
  EXPECT_EQ(after.files[index_of(*reopened, "config.json")].role,
            FileRole::kConfig);
}

// Contract: mapping revalidates the on-disk length against the manifest.
TEST(StoreTest, MappingDetectsChangedLength) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const ArtifactHandle handle = testing::publish_files(store, package('a'));
  const auto path = handle.directory() / "w.safetensors";
  std::filesystem::permissions(path, std::filesystem::perms::owner_write,
                               std::filesystem::perm_options::add);
  std::ofstream(path, std::ios::app) << "5";
  auto mapping = handle.map_file(0);
  ASSERT_FALSE(mapping);
  EXPECT_EQ(mapping.error().code, ErrorCode::kIntegrity);
  EXPECT_EQ(mapping.error().file, "w.safetensors");
}

// Contract: an unpublished ID is kNotFound.
TEST(StoreTest, MissingArtifactIsNotFound) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  auto handle = store.open_artifact(ArtifactId{std::string(64, 'a')});
  ASSERT_FALSE(handle);
  EXPECT_EQ(handle.error().code, ErrorCode::kNotFound);
}

// Contract: deletion refuses new leases at once and completes only after
// every existing lease is released.
TEST(StoreTest, RemoveWaitsForLeasesAndRefusesNewOnes) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  std::optional<ArtifactHandle> handle =
      testing::publish_files(store, package('a'));
  const ArtifactId id = handle->manifest().id;

  std::promise<void> started;
  auto removal = std::async(std::launch::async, [&] {
    started.set_value();
    return store.remove(id, std::stop_token{});
  });
  started.get_future().wait();
  // While the existing lease is held the deletion cannot finish, and new
  // leases are refused once it has begun.
  bool refused = false;
  for (int i = 0; i < 200 && !refused; ++i) {
    refused = !store.open_artifact(id).has_value();
    if (!refused) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  EXPECT_TRUE(refused);
  EXPECT_EQ(removal.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);
  EXPECT_TRUE(handle->map_file(0).has_value());

  handle.reset();
  auto removed = removal.get();
  ASSERT_TRUE(removed) << removed.error().detail;
  EXPECT_FALSE(std::filesystem::exists(dir.path() / "artifacts" / id.hex));
  EXPECT_TRUE(store.list()->empty());
}

// Contract: a cancelled deletion leaves the artifact published.
TEST(StoreTest, CancelledRemoveKeepsArtifact) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const ArtifactHandle handle = testing::publish_files(store, package('a'));
  std::stop_source stop;
  stop.request_stop();
  auto removed = store.remove(handle.manifest().id, stop.get_token());
  ASSERT_FALSE(removed);
  EXPECT_EQ(removed.error().code, ErrorCode::kCancelled);
  EXPECT_TRUE(store.open_artifact(handle.manifest().id).has_value());
}

// Contract: a marker left by a crashed deletion (no process holds it) does
// not hide the artifact.
TEST(StoreTest, StaleDeletionMarkerDoesNotHideArtifact) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const ArtifactHandle handle = testing::publish_files(store, package('a'));
  const ArtifactId id = handle.manifest().id;
  // A deletion that crashed leaves an unlocked marker behind.
  std::ofstream(dir.path() / "artifacts" / (id.hex + ".deleting")) << id.hex;
  auto ids = store.list();
  ASSERT_TRUE(ids);
  EXPECT_EQ(ids->size(), 1U);
  EXPECT_TRUE(store.open_artifact(id).has_value());
}

// Contract: a manifest edited after publication no longer matches its ID
// and is refused.
TEST(StoreTest, TamperedManifestIsRejected) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path());
  const ArtifactId id =
      testing::publish_files(store, package('a')).manifest().id;
  const auto manifest_path =
      dir.path() / "artifacts" / id.hex / ".metallm-manifest.json";
  std::string text;
  {
    std::ifstream in(manifest_path);
    text.assign(std::istreambuf_iterator<char>(in), {});
  }
  const auto at = text.find("\"length\":");
  ASSERT_NE(at, std::string::npos);
  text.insert(at + 9, "1");
  std::filesystem::permissions(manifest_path,
                               std::filesystem::perms::owner_write,
                               std::filesystem::perm_options::add);
  std::ofstream(manifest_path, std::ios::trunc) << text;
  auto reopened = store.open_artifact(id);
  ASSERT_FALSE(reopened);
  EXPECT_EQ(reopened.error().code, ErrorCode::kIntegrity);
}

// Contract: the configured root may itself be a symlink; the effective
// directory is its target.
TEST(StoreTest, AcceptsSymlinkedRoot) {
  TempDir dir;
  std::filesystem::create_directory(dir.path() / "real");
  std::filesystem::create_directory_symlink(dir.path() / "real",
                                            dir.path() / "link");
  auto store = ModelStore::open(
      ModelStoreConfig{.model_directory = dir.path() / "link", .limits = {}});
  ASSERT_TRUE(store) << store.error().detail;
  EXPECT_EQ(store->effective_directory(), dir.path() / "real");
}

// Contract: an import cannot name a path outside its root, and the store's
// reserved files never enter an artifact, whatever an import names.
TEST(StoreTest, ImportRejectsReservedAndUnsafePackagePaths) {
  TempDir dir;
  const ModelStore store = testing::open_store(dir.path() / "store");
  const auto root = dir.path() / "pkg";
  std::filesystem::create_directories(root / "dir");
  {
    const auto bytes = package('a')[0].bytes;
    std::ofstream out(root / "w.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  for (const char* name : {".metallm-manifest.json", "dir/.metallm-lease"}) {
    std::ofstream(root / name) << "x";
  }
  AcquisitionLimits limits;
  limits.min_free_disk_bytes = 0;
  AcquisitionService service(store, nullptr, Credentials{}, limits);
  const auto import_with = [&](const char* path) -> Result<ArtifactHandle> {
    auto plan = service.resolve(
        ArtifactRequest{.source = LocalSource{.root = root,
                                              .paths = {"w.safetensors", path}},
                        .selection = {},
                        .dependencies = {}},
        nullptr, {});
    if (!plan) {
      return std::unexpected(plan.error());
    }
    return service.acquire(*plan, nullptr, {});
  };
  for (const char* path : {"../x", "/abs", "a//b", "a\\b"}) {
    SCOPED_TRACE(path);
    auto handle = import_with(path);
    ASSERT_FALSE(handle);
    EXPECT_EQ(handle.error().code, ErrorCode::kInvalidArgument);
  }
  EXPECT_TRUE(store.list()->empty());
  for (const char* path : {".metallm-manifest.json", "dir/.metallm-lease"}) {
    SCOPED_TRACE(path);
    auto handle = import_with(path);
    if (handle) {
      for (const ManifestFile& file : handle->manifest().files) {
        EXPECT_NE(file.path, path);
      }
    }
  }
}

}  // namespace
}  // namespace metallm::models
