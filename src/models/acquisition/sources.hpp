#ifndef METALLM_SRC_MODELS_ACQUISITION_SOURCES_HPP_
#define METALLM_SRC_MODELS_ACQUISITION_SOURCES_HPP_

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "models/acquisition/http.hpp"
#include "models/formats/reader.hpp"

// Pinned source snapshots: everything resolution learns about one source
// before the readers choose files from it.
namespace metallm::models::acquisition {

struct SourceFile {
  std::string origin;  // URL or absolute path.
  std::optional<std::uint64_t> length;
  std::optional<SourceDigest> digest;
  std::optional<std::string> validator;
};

struct SourceSnapshot {
  SourceIdentity identity;
  std::optional<Url> token_origin;          // Set for Hugging Face sources.
  std::map<std::string, SourceFile> files;  // Keyed by package path.

  std::vector<formats::ListedFile> listing() const;
};

struct SourceContext {
  HttpTransport* transport;  // Null when no transport was configured.
  const Credentials& credentials;
  const AcquisitionLimits& limits;
  std::uint32_t max_listed_files;
};

// Pins a source: resolves Hugging Face revisions to commits and lists files,
// probes an HTTPS file's length and validator, or lists local files.
Result<SourceSnapshot> snapshot_source(const SourceRequest& request,
                                       const SourceContext& context,
                                       const std::stop_token& stop);

// Bounded reads of snapshot files for reader discovery.
std::unique_ptr<formats::PackageReader> make_package_reader(
    const SourceSnapshot& snapshot, const SourceContext& context,
    const std::stop_token& stop);

}  // namespace metallm::models::acquisition

#endif  // METALLM_SRC_MODELS_ACQUISITION_SOURCES_HPP_
