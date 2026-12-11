#ifndef METALLM_TESTS_SUPPORT_FIXTURES_HPP_
#define METALLM_TESTS_SUPPORT_FIXTURES_HPP_

// Test-only helpers: temporary store roots, little-endian byte builders and
// import of in-memory files through the public acquisition path. Never linked
// into the library.

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/store.hpp"

namespace metallm::testing {

// A unique directory removed on destruction. The base is passed explicitly
// so tests do not depend on ambient configuration beyond the system temp dir
// they choose.
class TempDir {
 public:
  TempDir() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "metallm-test-XXXXXX")
            .string();
    if (::mkdtemp(pattern.data()) == nullptr) {
      throw std::runtime_error("mkdtemp failed");
    }
    path_ = std::filesystem::canonical(pattern);
  }
  ~TempDir() {
    std::error_code ec;
    // Published files are read-only; make them removable first.
    for (auto it = std::filesystem::recursive_directory_iterator(path_, ec);
         it != std::filesystem::recursive_directory_iterator(); ++it) {
      std::filesystem::permissions(it->path(),
                                   std::filesystem::perms::owner_write,
                                   std::filesystem::perm_options::add, ec);
    }
    std::filesystem::remove_all(path_, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

inline models::ModelStore open_store(const std::filesystem::path& root) {
  auto store = models::ModelStore::open(
      models::ModelStoreConfig{.model_directory = root, .limits = {}});
  if (!store) {
    throw std::runtime_error("open_store: " + store.error().detail);
  }
  return *store;
}

// Appends little-endian values and raw bytes.
class Bytes {
 public:
  template <class T>
  Bytes& put(T value) {
    const auto* p = reinterpret_cast<const std::byte*>(&value);
    data_.insert(data_.end(), p, p + sizeof(T));
    return *this;
  }
  Bytes& raw(std::string_view text) {
    const auto* p = reinterpret_cast<const std::byte*>(text.data());
    data_.insert(data_.end(), p, p + text.size());
    return *this;
  }
  Bytes& raw(std::span<const std::byte> bytes) {
    data_.insert(data_.end(), bytes.begin(), bytes.end());
    return *this;
  }
  Bytes& zeros(std::size_t count) {
    data_.insert(data_.end(), count, std::byte{0});
    return *this;
  }
  Bytes& pad_to(std::size_t alignment) {
    while (data_.size() % alignment != 0) {
      data_.push_back(std::byte{0});
    }
    return *this;
  }
  std::size_t size() const { return data_.size(); }
  const std::vector<std::byte>& data() const { return data_; }
  std::vector<std::byte> take() { return std::move(data_); }

 private:
  std::vector<std::byte> data_;
};

inline std::vector<std::byte> to_bytes(std::string_view text) {
  const auto* p = reinterpret_cast<const std::byte*>(text.data());
  return {p, p + text.size()};
}

struct InMemoryFile {
  std::string path;
  std::vector<std::byte> bytes;
};

// Imports in-memory files through the public acquisition path: writes them to
// a scratch directory and runs a local import naming exactly those paths, so
// the artifact is discovered, verified and published as a user's import is.
// Returns the acquisition result, including discovery-time rejections.
inline Result<models::ArtifactHandle> import_files(
    const models::ModelStore& store, const std::vector<InMemoryFile>& files,
    models::VariantSelection selection = {}) {
  const TempDir source;
  models::LocalSource local{.root = source.path(), .paths = {}};
  for (const auto& file : files) {
    const auto target = source.path() / file.path;
    std::filesystem::create_directories(target.parent_path());
    std::ofstream out(target, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.bytes.data()),
              static_cast<std::streamsize>(file.bytes.size()));
    local.paths.push_back(file.path);
  }
  // Local import never touches the transport.
  models::AcquisitionService service(store, nullptr, models::Credentials{},
                                     models::AcquisitionLimits{});
  auto plan =
      service.resolve(models::ArtifactRequest{.source = local,
                                              .selection = std::move(selection),
                                              .dependencies = {}},
                      nullptr, std::stop_token{});
  if (!plan) {
    return std::unexpected(plan.error());
  }
  return service.acquire(*plan, nullptr, std::stop_token{});
}

// import_files for test preconditions that must succeed.
inline models::ArtifactHandle publish_files(
    const models::ModelStore& store, const std::vector<InMemoryFile>& files,
    models::VariantSelection selection = {}) {
  auto handle = import_files(store, files, std::move(selection));
  if (!handle) {
    throw std::runtime_error("import failed: " + handle.error().detail);
  }
  return *std::move(handle);
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_FIXTURES_HPP_
