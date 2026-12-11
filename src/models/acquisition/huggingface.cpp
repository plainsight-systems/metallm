#include "models/acquisition/huggingface.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <utility>

#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"

namespace metallm::models::acquisition {

using internal::fail;
using internal::JsonValue;

namespace {

constexpr Stage kStage = Stage::kResolution;

bool is_lower_hex(std::string_view text, std::size_t length) {
  return text.size() == length &&
         std::all_of(text.begin(), text.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

bool is_repository_part(std::string_view part) {
  if (part.empty() || part.size() > 96 || part.find("..") != part.npos) {
    return false;
  }
  const auto alnum = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9');
  };
  if (!alnum(part.front())) {
    return false;
  }
  return std::all_of(part.begin(), part.end(), [&](char c) {
    return alnum(c) || c == '.' || c == '_' || c == '-';
  });
}

std::unexpected<Error> protocol(std::string detail) {
  return fail(kStage, ErrorCode::kProtocol,
              "Hugging Face response: " + std::move(detail));
}

Result<JsonValue> parse(std::string_view text, std::uint64_t max_bytes) {
  internal::JsonLimits limits;
  limits.max_bytes = max_bytes;
  limits.max_depth = 16;
  auto value = internal::parse_json(text, limits, kStage, "");
  if (!value) {
    Error error = value.error();
    error.code = ErrorCode::kProtocol;
    error.detail = "Hugging Face response: " + error.detail;
    return std::unexpected(std::move(error));
  }
  return value;
}

}  // namespace

bool is_valid_repository(std::string_view repository) {
  const std::size_t slash = repository.find('/');
  return slash != std::string_view::npos &&
         is_repository_part(repository.substr(0, slash)) &&
         is_repository_part(repository.substr(slash + 1));
}

bool is_commit_sha(std::string_view text) { return is_lower_hex(text, 40); }

Result<Url> parse_endpoint(std::string_view endpoint) {
  while (endpoint.size() > 8 && endpoint.ends_with('/')) {
    endpoint.remove_suffix(1);
  }
  auto url = parse_https_url(endpoint, Stage::kConfiguration);
  if (!url) {
    return url;
  }
  if (url->path_and_query != "/") {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "Hugging Face endpoint must be an origin without a path");
  }
  return url;
}

Result<std::string> HubClient::resolve_revision(
    std::string_view revision, const std::stop_token& stop) const {
  if (revision.empty()) {
    return fail(kStage, ErrorCode::kInvalidArgument, "empty revision");
  }
  Url url = endpoint_;
  url.path_and_query = "/api/models/" + encode_path(repository_) +
                       "/revision/" + encode_segment(revision);
  auto text = exchange_.fetch_text(url, max_metadata_bytes_, kStage, stop);
  if (!text) {
    return std::unexpected(text.error());
  }
  auto json = parse(*text, max_metadata_bytes_);
  if (!json) {
    return std::unexpected(json.error());
  }
  const JsonValue* sha = json->find("sha");
  if (sha == nullptr || !sha->is_string() || !is_commit_sha(sha->string)) {
    return protocol("revision response has no commit sha");
  }
  if (is_commit_sha(revision) && sha->string != revision) {
    return protocol("commit " + std::string(revision) + " resolved to " +
                    sha->string);
  }
  return sha->string;
}

Result<std::vector<HubFile>> HubClient::list_files(
    std::string_view commit, std::uint32_t max_files,
    const std::stop_token& stop) const {
  if (!is_commit_sha(commit)) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "listing requires a pinned commit");
  }
  Url url = endpoint_;
  url.path_and_query = "/api/models/" + encode_path(repository_) + "/tree/" +
                       std::string(commit) + "?recursive=true";
  std::vector<HubFile> files;
  std::set<std::string> seen;
  while (true) {
    std::vector<HttpHeader> headers;
    auto text =
        exchange_.fetch_text(url, max_metadata_bytes_, kStage, stop, &headers);
    if (!text) {
      return std::unexpected(text.error());
    }
    auto json = parse(*text, max_metadata_bytes_);
    if (!json) {
      return std::unexpected(json.error());
    }
    if (!json->is_array()) {
      return protocol("tree listing is not an array");
    }
    for (const JsonValue& entry : json->items) {
      const JsonValue* type = entry.find("type");
      if (type == nullptr || !type->is_string()) {
        return protocol("tree entry without type");
      }
      if (type->string != "file") {
        continue;  // Directories carry no content of their own.
      }
      const JsonValue* path = entry.find("path");
      const JsonValue* size = entry.find("size");
      const JsonValue* oid = entry.find("oid");
      const std::optional<std::uint64_t> length =
          size != nullptr ? size->as_uint64() : std::nullopt;
      if (path == nullptr || !path->is_string() || !length || oid == nullptr ||
          !oid->is_string()) {
        return protocol("incomplete tree entry");
      }
      if (!internal::is_safe_relative_path(path->string)) {
        return protocol("unsafe path in listing: " + path->string);
      }
      if (!is_lower_hex(oid->string, 40)) {
        return protocol("invalid git oid for " + path->string);
      }
      HubFile file{.path = path->string,
                   .size = *length,
                   .git_oid = oid->string,
                   .lfs_sha256 = std::nullopt};
      if (const JsonValue* lfs = entry.find("lfs"); lfs != nullptr) {
        const JsonValue* lfs_oid = lfs->find("oid");
        const JsonValue* lfs_size = lfs->find("size");
        if (lfs_oid == nullptr || !lfs_oid->is_string() ||
            !is_lower_hex(lfs_oid->string, 64) || lfs_size == nullptr ||
            lfs_size->as_uint64() != file.size) {
          return protocol("invalid LFS entry for " + path->string);
        }
        file.lfs_sha256 = lfs_oid->string;
      }
      if (!seen.insert(file.path).second) {
        return protocol("duplicate path in listing: " + file.path);
      }
      if (files.size() >= max_files) {
        return fail(kStage, ErrorCode::kLimitExceeded,
                    "repository lists more than " + std::to_string(max_files) +
                        " files");
      }
      files.push_back(std::move(file));
    }
    const std::string* link = find_header(headers, "link");
    const auto next = link != nullptr ? next_link(*link) : std::nullopt;
    if (!next) {
      break;
    }
    if (json->items.empty()) {
      return protocol("empty listing page with a next link");
    }
    auto next_url = resolve_location(url, *next, kStage);
    if (!next_url || next_url->origin() != endpoint_.origin()) {
      return protocol("listing pagination leaves the endpoint");
    }
    url = std::move(*next_url);
  }
  std::sort(files.begin(), files.end(),
            [](const HubFile& a, const HubFile& b) { return a.path < b.path; });
  return files;
}

Url HubClient::file_url(std::string_view commit, std::string_view path) const {
  Url url = endpoint_;
  url.path_and_query = "/" + encode_path(repository_) + "/resolve/" +
                       std::string(commit) + "/" + encode_path(path);
  return url;
}

}  // namespace metallm::models::acquisition
