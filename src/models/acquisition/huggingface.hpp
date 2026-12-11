#ifndef METALLM_SRC_MODELS_ACQUISITION_HUGGINGFACE_HPP_
#define METALLM_SRC_MODELS_ACQUISITION_HUGGINGFACE_HPP_

#include <cstdint>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "models/acquisition/http.hpp"

// Hugging Face Hub API, as observed on huggingface.co:
//   GET /api/models/{repo}/revision/{rev}           -> {"sha": "<40 hex>"}
//   GET /api/models/{repo}/tree/{sha}?recursive=true -> [{"type": "file",
//       "path", "size", "oid", "lfs": {"oid": "<sha256>", "size"}}...],
//       paginated through a Link header entry with rel="next"
//   GET /{repo}/resolve/{sha}/{path}                -> 200, or a 302/307 to a
//       CDN or a relative cache path; X-Linked-Etag, X-Linked-Size and
//       X-Repo-Commit describe the file.
// Missing or private repositories answer 401 with X-Error-Code RepoNotFound;
// missing revisions and files answer 404 with RevisionNotFound/EntryNotFound.
namespace metallm::models::acquisition {

struct HubFile {
  std::string path;
  std::uint64_t size = 0;
  std::string git_oid;                    // Git blob SHA-1, 40 hex.
  std::optional<std::string> lfs_sha256;  // 64 hex, for LFS/Xet files.
};

// "owner/name", each part [A-Za-z0-9][A-Za-z0-9._-]{0,95}, no "..".
bool is_valid_repository(std::string_view repository);
bool is_commit_sha(std::string_view text);

// The endpoint origin: https, no path beyond "/", no query.
Result<Url> parse_endpoint(std::string_view endpoint);

class HubClient {
 public:
  HubClient(const Exchange& exchange, Url endpoint, std::string repository,
            std::uint64_t max_metadata_bytes)
      : exchange_(exchange),
        endpoint_(std::move(endpoint)),
        repository_(std::move(repository)),
        max_metadata_bytes_(max_metadata_bytes) {}

  // Resolves a branch, tag or commit to the commit SHA it names now.
  Result<std::string> resolve_revision(std::string_view revision,
                                       const std::stop_token& stop) const;

  // Every file of a pinned commit. kLimitExceeded beyond `max_files`.
  Result<std::vector<HubFile>> list_files(std::string_view commit,
                                          std::uint32_t max_files,
                                          const std::stop_token& stop) const;

  Url file_url(std::string_view commit, std::string_view path) const;

 private:
  const Exchange& exchange_;
  Url endpoint_;
  std::string repository_;
  std::uint64_t max_metadata_bytes_;
};

}  // namespace metallm::models::acquisition

#endif  // METALLM_SRC_MODELS_ACQUISITION_HUGGINGFACE_HPP_
