#include "models/acquisition/sources.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <string>
#include <utility>

#include "core/errors.hpp"
#include "core/files.hpp"
#include "models/acquisition/acquisition_internal.hpp"
#include "models/acquisition/huggingface.hpp"
#include "models/store/store_internal.hpp"

namespace metallm::models::acquisition {

using internal::fail;

namespace {

constexpr Stage kResolve = Stage::kResolution;
constexpr Stage kDiscover = Stage::kDiscovery;

std::string lowercase(std::string_view text) {
  std::string out(text);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

std::optional<std::uint64_t> parse_length(const std::string* text) {
  if (text == nullptr) {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  const auto [ptr, ec] =
      std::from_chars(text->data(), text->data() + text->size(), value);
  if (ec != std::errc() || ptr != text->data() + text->size()) {
    return std::nullopt;
  }
  return value;
}

class DiscardSink final : public HttpBodySink {
 public:
  Result<void> on_head(const HttpResponseHead& /*head*/) override { return {}; }
  Result<void> on_data(std::span<const std::byte> /*chunk*/) override {
    return {};
  }
};

Result<SourceSnapshot> snapshot_hub(const HuggingFaceSource& source,
                                    const SourceContext& context,
                                    const std::stop_token& stop) {
  auto endpoint = parse_endpoint(source.endpoint);
  if (!endpoint) {
    return std::unexpected(endpoint.error());
  }
  if (!is_valid_repository(source.repository)) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "invalid Hugging Face repository: " + source.repository);
  }
  if (context.transport == nullptr) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "Hugging Face sources need an HTTP transport");
  }
  const Exchange exchange = make_exchange(
      *context.transport, context.credentials, context.limits, *endpoint);
  const HubClient hub(exchange, *endpoint, source.repository,
                      context.limits.max_metadata_bytes);
  auto commit = hub.resolve_revision(source.revision, stop);
  if (!commit) {
    return std::unexpected(commit.error());
  }
  auto files = hub.list_files(*commit, context.max_listed_files, stop);
  if (!files) {
    return std::unexpected(files.error());
  }
  SourceSnapshot snapshot{
      .identity =
          SourceIdentity{.kind = SourceIdentity::Kind::kHuggingFace,
                         .locator = hub_locator(*endpoint, source.repository),
                         .requested_revision = source.revision,
                         .resolved_revision = *commit},
      .token_origin = *endpoint,
      .files = {}};
  for (const HubFile& file : *files) {
    SourceDigest digest =
        file.lfs_sha256
            ? SourceDigest{.algorithm = SourceDigest::Algorithm::kSha256,
                           .hex = *file.lfs_sha256}
            : SourceDigest{.algorithm = SourceDigest::Algorithm::kGitBlobSha1,
                           .hex = file.git_oid};
    std::string validator = "\"" + digest.hex + "\"";
    snapshot.files.emplace(
        file.path, SourceFile{.origin = hub.file_url(*commit, file.path).text(),
                              .length = file.size,
                              .digest = std::move(digest),
                              .validator = std::move(validator)});
  }
  return snapshot;
}

Result<SourceSnapshot> snapshot_https(const HttpsSource& source,
                                      const SourceContext& context,
                                      const std::stop_token& stop) {
  auto url = parse_https_url(source.url, Stage::kConfiguration);
  if (!url) {
    return std::unexpected(url.error());
  }
  if (!store_internal::is_valid_package_path(source.path)) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "unsafe artifact path", source.path);
  }
  std::optional<SourceDigest> digest;
  if (source.expected_sha256) {
    const std::string hex = lowercase(*source.expected_sha256);
    const bool valid =
        hex.size() == 64 && std::all_of(hex.begin(), hex.end(), [](char c) {
          return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
    if (!valid) {
      return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                  "expected_sha256 is not 64 hex digits");
    }
    digest =
        SourceDigest{.algorithm = SourceDigest::Algorithm::kSha256, .hex = hex};
  }
  if (context.transport == nullptr) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "HTTPS sources need an HTTP transport");
  }
  // HTTPS sources never receive the Hugging Face token.
  const Exchange exchange = make_exchange(
      *context.transport, context.credentials, context.limits, std::nullopt);
  DiscardSink sink;
  auto head = exchange.fetch(
      HttpRequest::Method::kHead, *url,
      {HttpHeader{.name = "Accept-Encoding", .value = "identity"}}, sink,
      kResolve, stop);
  if (!head) {
    return std::unexpected(head.error());
  }
  if (head->status != 200) {
    return std::unexpected(
        status_error(*head, kResolve, "HEAD " + url->text()));
  }
  // Weak ETags do not identify bytes; Last-Modified is the fallback.
  std::optional<std::string> validator;
  if (const std::string* etag = find_header(head->headers, "etag");
      etag != nullptr && !etag->starts_with("W/")) {
    validator = *etag;
  } else if (const std::string* modified =
                 find_header(head->headers, "last-modified")) {
    validator = *modified;
  }
  // The recorded locator omits the query: a presigned URL carries its
  // signature there, and locators are written to manifests. The full URL is
  // used only to transfer.
  const std::string locator =
      url->origin() +
      url->path_and_query.substr(0, url->path_and_query.find('?'));
  SourceSnapshot snapshot{
      .identity = SourceIdentity{.kind = SourceIdentity::Kind::kHttps,
                                 .locator = locator,
                                 .requested_revision = {},
                                 .resolved_revision = {}},
      .token_origin = std::nullopt,
      .files = {}};
  snapshot.files.emplace(
      source.path, SourceFile{.origin = url->text(),
                              .length = parse_length(
                                  find_header(head->headers, "content-length")),
                              .digest = std::move(digest),
                              .validator = std::move(validator)});
  return snapshot;
}

Result<SourceFile> local_file(const std::filesystem::path& root,
                              std::string_view relative) {
  auto path = internal::resolve_within(root, relative, kResolve);
  if (!path) {
    return std::unexpected(path.error());
  }
  struct stat info{};
  if (::lstat(path->c_str(), &info) != 0) {
    return internal::errno_error(kResolve, "stat local file",
                                 std::string(relative));
  }
  if (!S_ISREG(info.st_mode)) {
    return fail(kResolve, ErrorCode::kInvalidArgument, "not a regular file",
                std::string(relative));
  }
  return SourceFile{.origin = path->string(),
                    .length = static_cast<std::uint64_t>(info.st_size),
                    .digest = std::nullopt,
                    .validator = std::nullopt};
}

Result<SourceSnapshot> snapshot_local(const LocalSource& source,
                                      const SourceContext& context) {
  std::error_code ec;
  const auto root = std::filesystem::canonical(source.root, ec);
  if (ec || !std::filesystem::is_directory(root, ec)) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "local root is not an accessible directory",
                source.root.string());
  }
  SourceSnapshot snapshot{
      .identity = SourceIdentity{.kind = SourceIdentity::Kind::kLocal,
                                 .locator = root.string(),
                                 .requested_revision = {},
                                 .resolved_revision = {}},
      .token_origin = std::nullopt,
      .files = {}};
  const auto add = [&](const std::string& relative) -> Result<void> {
    if (snapshot.files.size() >= context.max_listed_files) {
      return fail(kResolve, ErrorCode::kLimitExceeded,
                  "local source lists too many files");
    }
    auto file = local_file(root, relative);
    if (!file) {
      return std::unexpected(file.error());
    }
    snapshot.files.emplace(relative, std::move(*file));
    return {};
  };
  if (!source.paths.empty()) {
    for (const auto& relative : source.paths) {
      if (auto ok = add(relative); !ok) {
        return std::unexpected(ok.error());
      }
    }
    return snapshot;
  }
  // Walk the tree; symlinks are neither followed nor listed, and hidden
  // entries (".git", ".DS_Store") are skipped.
  auto it = std::filesystem::recursive_directory_iterator(
      root, std::filesystem::directory_options::none, ec);
  for (; !ec && it != std::filesystem::recursive_directory_iterator();
       it.increment(ec)) {
    const auto name = it->path().filename().string();
    if (name.starts_with('.')) {
      if (it->is_directory(ec)) {
        it.disable_recursion_pending();
      }
      continue;
    }
    if (it->is_symlink(ec) || !it->is_regular_file(ec)) {
      continue;
    }
    const std::string relative =
        it->path().string().substr(root.string().size() + 1);
    if (!internal::is_safe_relative_path(relative)) {
      continue;
    }
    if (auto ok = add(relative); !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (ec) {
    return fail(kResolve, ErrorCode::kIo,
                "cannot list local source: " + ec.message(), root.string());
  }
  return snapshot;
}

// Collects bytes [offset, offset + length) of one response, whether the
// server honored the range (206) or sent the whole file (200).
class RangeSink final : public HttpBodySink {
 public:
  // (offset, length) order, as for every range in the code.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  RangeSink(std::uint64_t offset, std::uint64_t length, std::string path)
      : offset_(offset), length_(length), path_(std::move(path)) {}

  Result<void> on_head(const HttpResponseHead& head) override {
    status_ = head.status;
    position_ = 0;
    bytes_.clear();
    if (head.status == 206) {
      const std::string* text = find_header(head.headers, "content-range");
      const auto range =
          text != nullptr ? parse_content_range(*text) : std::nullopt;
      if (!range || range->first != offset_) {
        return fail(kDiscover, ErrorCode::kProtocol,
                    "invalid Content-Range for metadata read", path_,
                    Retryability::kTransient);
      }
      position_ = offset_;
    }
    return {};
  }

  Result<void> on_data(std::span<const std::byte> chunk) override {
    if (status_ != 200 && status_ != 206) {
      return {};
    }
    std::uint64_t start = 0;
    if (position_ < offset_) {
      start = std::min<std::uint64_t>(offset_ - position_, chunk.size());
    }
    const std::uint64_t room = length_ - bytes_.size();
    const std::uint64_t take =
        std::min<std::uint64_t>(room, chunk.size() - start);
    bytes_.insert(bytes_.end(),
                  chunk.begin() + static_cast<std::ptrdiff_t>(start),
                  chunk.begin() + static_cast<std::ptrdiff_t>(start + take));
    position_ += chunk.size();
    if (bytes_.size() == length_) {
      satisfied_ = true;
      // Stop the exchange: the rest of a whole-file answer is not needed.
      return fail(kDiscover, ErrorCode::kCancelled, "metadata read complete");
    }
    return {};
  }

  int status() const { return status_; }
  bool satisfied() const { return satisfied_; }
  std::vector<std::byte> take() { return std::move(bytes_); }

 private:
  std::uint64_t offset_;
  std::uint64_t length_;
  std::string path_;
  int status_ = 0;
  std::uint64_t position_ = 0;
  bool satisfied_ = false;
  std::vector<std::byte> bytes_;
};

class SnapshotReader final : public formats::PackageReader {
 public:
  SnapshotReader(const SourceSnapshot& snapshot, const SourceContext& context,
                 const std::stop_token& stop)
      : snapshot_(snapshot), context_(context), stop_(stop) {}

  Result<std::vector<std::byte>> read(std::string_view path,
                                      std::uint64_t offset,
                                      std::uint64_t length) override {
    if (length > context_.limits.max_metadata_bytes) {
      return fail(kDiscover, ErrorCode::kLimitExceeded,
                  "metadata read of " + std::to_string(length) +
                      " bytes exceeds max_metadata_bytes",
                  std::string(path));
    }
    const auto it = snapshot_.files.find(std::string(path));
    if (it == snapshot_.files.end()) {
      return fail(kDiscover, ErrorCode::kNotFound,
                  "package does not contain the file", std::string(path));
    }
    const SourceFile& file = it->second;
    if (file.length) {
      if (offset >= *file.length) {
        return std::vector<std::byte>{};
      }
      length = std::min(length, *file.length - offset);
    }
    if (length == 0) {
      return std::vector<std::byte>{};
    }
    if (snapshot_.identity.kind == SourceIdentity::Kind::kLocal) {
      return read_local(file, path, offset, length);
    }
    return read_remote(file, path, offset, length);
  }

 private:
  // NOLINTBEGIN(bugprone-easily-swappable-parameters): (offset, length).
  Result<std::vector<std::byte>> read_local(const SourceFile& file,
                                            std::string_view path,
                                            std::uint64_t offset,
                                            std::uint64_t length) const {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    auto fd = internal::open_read(file.origin, kDiscover);
    if (!fd) {
      return std::unexpected(fd.error());
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(length));
    std::size_t done = 0;
    while (done < bytes.size()) {
      const ssize_t n =
          ::pread(fd->get(), bytes.data() + done, bytes.size() - done,
                  static_cast<off_t>(offset + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return internal::errno_error(kDiscover, "read", std::string(path));
      }
      if (n == 0) {
        break;
      }
      done += static_cast<std::size_t>(n);
    }
    bytes.resize(done);
    return bytes;
  }

  Result<std::vector<std::byte>> read_remote(const SourceFile& file,
                                             std::string_view path,
                                             std::uint64_t offset,
                                             std::uint64_t length) const {
    if (context_.transport == nullptr) {
      return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                  "remote sources need an HTTP transport");
    }
    auto url = parse_https_url(file.origin, kDiscover);
    if (!url) {
      return std::unexpected(url.error());
    }
    const Exchange exchange =
        make_exchange(*context_.transport, context_.credentials,
                      context_.limits, snapshot_.token_origin);
    RangeSink sink(offset, length, std::string(path));
    auto head = exchange.fetch(
        HttpRequest::Method::kGet, *url,
        {HttpHeader{.name = "Accept-Encoding", .value = "identity"},
         HttpHeader{.name = "Range",
                    .value = "bytes=" + std::to_string(offset) + "-" +
                             std::to_string(offset + length - 1)}},
        sink, kDiscover, stop_);
    if (sink.satisfied()) {
      return sink.take();
    }
    if (!head) {
      Error error = head.error();
      error.file = std::string(path);
      return std::unexpected(std::move(error));
    }
    if (head->status == 416) {
      return std::vector<std::byte>{};
    }
    if (head->status != 200 && head->status != 206) {
      Error error = status_error(*head, kDiscover, "metadata read");
      error.file = std::string(path);
      return std::unexpected(std::move(error));
    }
    return sink.take();  // Shorter only at end of file.
  }

  const SourceSnapshot& snapshot_;
  const SourceContext& context_;
  std::stop_token stop_;
};

}  // namespace

std::vector<formats::ListedFile> SourceSnapshot::listing() const {
  std::vector<formats::ListedFile> result;
  result.reserve(files.size());
  for (const auto& [path, file] : files) {
    result.push_back(formats::ListedFile{.path = path, .length = file.length});
  }
  return result;
}

Result<SourceSnapshot> snapshot_source(const SourceRequest& request,
                                       const SourceContext& context,
                                       const std::stop_token& stop) {
  if (const auto* hub = std::get_if<HuggingFaceSource>(&request)) {
    return snapshot_hub(*hub, context, stop);
  }
  if (const auto* https = std::get_if<HttpsSource>(&request)) {
    return snapshot_https(*https, context, stop);
  }
  return snapshot_local(std::get<LocalSource>(request), context);
}

std::unique_ptr<formats::PackageReader> make_package_reader(
    const SourceSnapshot& snapshot, const SourceContext& context,
    const std::stop_token& stop) {
  return std::make_unique<SnapshotReader>(snapshot, context, stop);
}

}  // namespace metallm::models::acquisition
