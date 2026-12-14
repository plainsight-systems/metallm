#include "models/acquisition/transfer.hpp"

#include <fcntl.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <string>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"

namespace metallm::models::acquisition {

using internal::fail;
using internal::JsonValue;

namespace {

constexpr Stage kTransfer = Stage::kTransfer;
constexpr Stage kVerify = Stage::kVerification;
constexpr std::uint64_t kProgressStep = 1U << 20U;

std::string file_key(const PlannedFile& file) {
  const std::string identity = file.path + '\n' + file.origin;
  const auto digest = internal::sha256(
      {reinterpret_cast<const std::byte*>(identity.data()), identity.size()});
  return internal::to_hex(digest).substr(0, 32);
}

std::filesystem::path part_path(const PlannedFile& file,
                                const std::filesystem::path& work) {
  return work / (file_key(file) + ".part");
}

std::filesystem::path state_path(const PlannedFile& file,
                                 const std::filesystem::path& work) {
  return work / (file_key(file) + ".state");
}

std::string identity_text(const PlannedFile& file) {
  // The origin is recorded by digest: a presigned URL's query must not be
  // written under the store root.
  const auto origin_digest =
      internal::sha256({reinterpret_cast<const std::byte*>(file.origin.data()),
                        file.origin.size()});
  std::vector<JsonValue::Member> members = {
      {"origin_sha256",
       JsonValue::make_string(internal::to_hex(origin_digest))},
      {"path", JsonValue::make_string(file.path)},
  };
  if (file.expected_length) {
    members.emplace_back("expected_length",
                         JsonValue::make_unsigned(*file.expected_length));
  }
  if (file.validator) {
    members.emplace_back("validator", JsonValue::make_string(*file.validator));
  }
  if (file.source_digest) {
    members.emplace_back(
        "source_digest",
        JsonValue::make_string(
            std::string(file.source_digest->algorithm ==
                                SourceDigest::Algorithm::kSha256
                            ? "sha256:"
                            : "git-blob-sha1:") +
            file.source_digest->hex));
  }
  return internal::write_json(JsonValue::make_object(std::move(members)));
}

// Partial data can be resumed only when its content can be checked: either a
// source digest verifies the finished file, or a validator lets the server
// refuse a range of changed content.
bool resumable(const PlannedFile& file) {
  return file.source_digest.has_value() || file.validator.has_value();
}

void discard(const PlannedFile& file, const std::filesystem::path& work) {
  ::unlink(part_path(file, work).c_str());
  ::unlink(state_path(file, work).c_str());
}

std::optional<std::uint64_t> existing_length(
    const std::filesystem::path& path) {
  struct stat info{};
  if (::lstat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(info.st_size);
}

Error tag(Error error, const PlannedFile& file) {
  if (error.file.empty() || error.file.starts_with('/')) {
    error.file = file.path;
  }
  return error;
}

struct FileDigests {
  Sha256 sha256{};
  std::optional<std::array<std::uint8_t, 20>> git_sha1;
};

Result<FileDigests> digest_file(const std::filesystem::path& path,
                                std::uint64_t length, bool want_git_sha1,
                                std::size_t buffer_bytes,
                                const std::stop_token& stop) {
  auto fd = internal::open_read(path, kVerify);
  if (!fd) {
    return std::unexpected(fd.error());
  }
  internal::Sha256Hasher sha256;
  std::optional<internal::GitBlobSha1Hasher> sha1;
  if (want_git_sha1) {
    sha1.emplace(length);
  }
  std::vector<std::byte> buffer(std::max<std::size_t>(buffer_bytes, 1U << 16U));
  std::uint64_t total = 0;
  while (true) {
    if (stop.stop_requested()) {
      return fail(kVerify, ErrorCode::kCancelled, "verification cancelled", {},
                  Retryability::kTransient);
    }
    const ssize_t n = ::read(fd->get(), buffer.data(), buffer.size());
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return internal::errno_error(kVerify, "read for digest", path.string());
    }
    if (n == 0) {
      break;
    }
    const std::span<const std::byte> chunk(buffer.data(),
                                           static_cast<std::size_t>(n));
    sha256.update(chunk);
    if (sha1) {
      sha1->update(chunk);
    }
    total += static_cast<std::uint64_t>(n);
  }
  if (total != length) {
    return fail(kVerify, ErrorCode::kIntegrity,
                "file changed while it was verified");
  }
  FileDigests digests{.sha256 = sha256.finish(), .git_sha1 = std::nullopt};
  if (sha1) {
    digests.git_sha1 = sha1->finish();
  }
  return digests;
}

// Verifies a complete staged file against its plan and returns its digest.
Result<StagedTransfer> verify(const PlannedFile& file,
                              const std::filesystem::path& work,
                              std::size_t buffer_bytes,
                              const ProgressFn& progress,
                              const std::stop_token& stop) {
  const auto part = part_path(file, work);
  const auto existing = existing_length(part);
  if (!existing) {
    discard(file, work);
    return fail(kVerify, ErrorCode::kIo, "staged file is missing", file.path);
  }
  const std::uint64_t length = *existing;
  if (file.expected_length && length != *file.expected_length) {
    discard(file, work);
    return fail(kVerify, ErrorCode::kIntegrity,
                "received " + std::to_string(length) + " bytes, expected " +
                    std::to_string(*file.expected_length),
                file.path);
  }
  progress(ProgressEvent{.phase = ProgressEvent::Phase::kVerifying,
                         .path = file.path,
                         .bytes_done = 0,
                         .bytes_total = length});
  const bool git =
      file.source_digest &&
      file.source_digest->algorithm == SourceDigest::Algorithm::kGitBlobSha1;
  auto digests = digest_file(part, length, git, buffer_bytes, stop);
  if (!digests) {
    if (digests.error().code != ErrorCode::kCancelled) {
      discard(file, work);
    }
    return std::unexpected(tag(digests.error(), file));
  }
  if (file.source_digest) {
    const std::string actual = git && digests->git_sha1
                                   ? internal::to_hex(*digests->git_sha1)
                                   : internal::to_hex(digests->sha256);
    if (actual != file.source_digest->hex) {
      discard(file, work);
      return fail(kVerify, ErrorCode::kIntegrity,
                  "digest mismatch: expected " + file.source_digest->hex +
                      ", received " + actual,
                  file.path);
    }
  }
  progress(ProgressEvent{.phase = ProgressEvent::Phase::kVerifying,
                         .path = file.path,
                         .bytes_done = length,
                         .bytes_total = length});
  return StagedTransfer{
      .location = part, .length = length, .content_digest = digests->sha256};
}

// Streams one response into the partial file.
class PartSink final : public HttpBodySink {
 public:
  PartSink(const PlannedFile& file, std::filesystem::path part_path,
           internal::UniqueFd fd, std::uint64_t offset,
           const TransferLimits& limits, ByteBudget& budget,
           const ProgressFn& progress)
      : file_(file),
        part_path_(std::move(part_path)),
        fd_(std::move(fd)),
        offset_(offset),
        written_(offset),
        limits_(limits),
        budget_(budget),
        progress_(progress) {}

  Result<void> on_head(const HttpResponseHead& head) override {
    status_ = head.status;
    if (head.status == 206) {
      return accept_partial(head);
    }
    if (head.status == 200) {
      return accept_full(head);
    }
    return {};  // Non-success bodies are discarded; the caller maps status.
  }

  Result<void> on_data(std::span<const std::byte> chunk) override {
    if (status_ != 200 && status_ != 206) {
      return {};
    }
    if (total_ && chunk.size() > *total_ - written_ - buffer_.size()) {
      return fail(kTransfer, ErrorCode::kIntegrity,
                  "response is longer than the expected length", file_.path);
    }
    const std::uint64_t used =
        budget_.used.fetch_add(chunk.size()) + chunk.size();
    if (used > budget_.limit) {
      return fail(kTransfer, ErrorCode::kLimitExceeded,
                  "artifact exceeds max_artifact_bytes", file_.path);
    }
    std::size_t consumed = 0;
    while (consumed < chunk.size()) {
      const std::size_t room = limits_.write_buffer_bytes - buffer_.size();
      const std::size_t take = std::min(room, chunk.size() - consumed);
      buffer_.insert(
          buffer_.end(), chunk.begin() + static_cast<std::ptrdiff_t>(consumed),
          chunk.begin() + static_cast<std::ptrdiff_t>(consumed + take));
      consumed += take;
      if (buffer_.size() == limits_.write_buffer_bytes) {
        if (auto ok = flush(); !ok) {
          return ok;
        }
      }
    }
    return {};
  }

  // Writes buffered bytes and makes them durable.
  Result<void> finish() {
    if (!fd_.valid()) {
      return fail(kTransfer, ErrorCode::kInconsistent,
                  "staged file was not opened", file_.path);
    }
    if (auto ok = flush(); !ok) {
      return ok;
    }
    return internal::sync_file(fd_, kTransfer, file_.path);
  }

  int status() const { return status_; }
  std::uint64_t written() const { return written_; }
  bool has_bytes() const { return written_ > 0 || !buffer_.empty(); }
  std::optional<std::uint64_t> body_length() const { return body_length_; }

 private:
  Result<void> accept_partial(const HttpResponseHead& head) {
    const std::string* text = find_header(head.headers, "content-range");
    const auto range =
        text != nullptr ? parse_content_range(*text) : std::nullopt;
    if (offset_ == 0 || !range || range->first != offset_ || !range->total ||
        range->last + 1 != *range->total) {
      return fail(kTransfer, ErrorCode::kProtocol,
                  "invalid Content-Range for resumed transfer", file_.path,
                  Retryability::kTransient);
    }
    if (file_.expected_length && *range->total != *file_.expected_length) {
      return fail(kTransfer, ErrorCode::kIntegrity,
                  "source length differs from the plan", file_.path);
    }
    total_ = range->total;
    body_length_ = range->last + 1 - range->first;
    return {};
  }

  Result<void> accept_full(const HttpResponseHead& head) {
    if (file_.validator && !file_.source_digest) {
      // Without a digest the validator is the only content identity.
      const std::string* etag = find_header(head.headers, "etag");
      const std::string* modified = find_header(head.headers, "last-modified");
      const bool matches =
          (etag != nullptr && *etag == *file_.validator) ||
          (modified != nullptr && *modified == *file_.validator);
      if (!matches) {
        return fail(kTransfer, ErrorCode::kInconsistent,
                    "source changed since the plan was resolved", file_.path);
      }
    }
    std::optional<std::uint64_t> total = file_.expected_length;
    std::optional<std::uint64_t> body_length;
    if (const std::string* length =
            find_header(head.headers, "content-length")) {
      std::uint64_t value = 0;
      const auto [ptr, ec] = std::from_chars(
          length->data(), length->data() + length->size(), value);
      if (ec == std::errc() && ptr == length->data() + length->size()) {
        body_length = value;
        if (total && value != *total) {
          return fail(kTransfer, ErrorCode::kIntegrity,
                      "source length differs from the plan", file_.path);
        }
        total = value;
      }
    }
    if (offset_ > 0) {
      // The server ignored the range (or If-Range failed): restart.
      if (::ftruncate(fd_.get(), 0) != 0 ||
          ::lseek(fd_.get(), 0, SEEK_SET) != 0) {
        return internal::errno_error(kTransfer, "truncate partial file",
                                     file_.path);
      }
      budget_.used.fetch_sub(offset_);
      offset_ = 0;
      written_ = 0;
    } else if (!fd_.valid()) {
      // Create the staged file only after headers validate so a failed fresh
      // transfer never leaves a zero-length .part file behind.
      auto opened = internal::open_write(part_path_, kTransfer, true);
      if (!opened) {
        return std::unexpected(opened.error());
      }
      fd_ = std::move(*opened);
    }
    total_ = total;
    body_length_ = body_length;
    return {};
  }

  Result<void> flush() {
    if (buffer_.empty()) {
      return {};
    }
    if (auto ok = internal::write_all(fd_, buffer_, kTransfer, file_.path);
        !ok) {
      return ok;
    }
    const std::uint64_t before = written_;
    written_ += buffer_.size();
    buffer_.clear();
    if (written_ / kProgressStep != before / kProgressStep ||
        (total_ && written_ == *total_)) {
      progress_(ProgressEvent{.phase = ProgressEvent::Phase::kTransferring,
                              .path = file_.path,
                              .bytes_done = written_,
                              .bytes_total = total_});
    }
    return {};
  }

  const PlannedFile& file_;
  std::filesystem::path part_path_;
  internal::UniqueFd fd_;
  std::uint64_t offset_;
  std::uint64_t written_;
  const TransferLimits& limits_;
  ByteBudget& budget_;
  const ProgressFn& progress_;
  int status_ = 0;
  std::optional<std::uint64_t> total_;
  std::optional<std::uint64_t> body_length_;
  std::vector<std::byte> buffer_;
};

struct PreparedPart {
  bool exists = false;
  std::uint64_t offset = 0;
};

Result<PreparedPart> prepare_part(const PlannedFile& file,
                                  const std::filesystem::path& work) {
  const auto part = part_path(file, work);
  const auto state = state_path(file, work);
  const std::string identity = identity_text(file);
  if (resumable(file)) {
    auto recorded = internal::read_file(state, 1U << 20U, kTransfer);
    if (recorded && *recorded == identity) {
      if (const auto length = existing_length(part)) {
        return PreparedPart{.exists = true, .offset = *length};
      }
      return PreparedPart{.exists = false, .offset = 0};
    }
  }
  discard(file, work);
  if (auto ok = internal::write_file_atomic(state, identity, kTransfer); !ok) {
    return std::unexpected(ok.error());
  }
  return PreparedPart{.exists = false, .offset = 0};
}

}  // namespace

std::uint64_t resumable_bytes(const PlannedFile& file,
                              const std::filesystem::path& work) {
  if (!resumable(file)) {
    return 0;
  }
  auto recorded =
      internal::read_file(state_path(file, work), 1U << 20U, kTransfer);
  return recorded && *recorded == identity_text(file)
             ? existing_length(part_path(file, work)).value_or(0)
             : 0;
}

Result<StagedTransfer> transfer_remote(const Exchange& exchange,
                                       const PlannedFile& file,
                                       const std::filesystem::path& work,
                                       const TransferLimits& limits,
                                       ByteBudget& budget,
                                       const ProgressFn& progress,
                                       const std::stop_token& stop) {
  auto url = parse_https_url(file.origin, kTransfer);
  if (!url) {
    return std::unexpected(tag(url.error(), file));
  }
  auto prepared = prepare_part(file, work);
  if (!prepared) {
    return std::unexpected(tag(prepared.error(), file));
  }
  if (prepared->exists && file.expected_length &&
      prepared->offset > *file.expected_length) {
    discard(file, work);
    prepared = prepare_part(file, work);
    if (!prepared) {
      return std::unexpected(tag(prepared.error(), file));
    }
  }
  const std::uint64_t offset = prepared->offset;
  budget.used.fetch_add(offset);
  const bool complete = prepared->exists && file.expected_length &&
                        offset == *file.expected_length;
  if (!complete) {
    const auto part = part_path(file, work);
    internal::UniqueFd fd;
    if (offset > 0) {
      auto opened = internal::open_write(part, kTransfer, false);
      if (!opened) {
        return std::unexpected(tag(opened.error(), file));
      }
      if (::lseek(opened->get(), static_cast<off_t>(offset), SEEK_SET) < 0) {
        return internal::errno_error(kTransfer, "seek partial file", file.path);
      }
      fd = std::move(*opened);
    }
    std::vector<HttpHeader> headers = {
        HttpHeader{.name = "Accept-Encoding", .value = "identity"}};
    if (offset > 0) {
      headers.push_back(HttpHeader{
          .name = "Range", .value = "bytes=" + std::to_string(offset) + "-"});
      if (!file.source_digest && file.validator) {
        headers.push_back(
            HttpHeader{.name = "If-Range", .value = *file.validator});
      }
    }
    progress(ProgressEvent{.phase = ProgressEvent::Phase::kTransferring,
                           .path = file.path,
                           .bytes_done = offset,
                           .bytes_total = file.expected_length});
    PartSink sink(file, part, std::move(fd), offset, limits, budget, progress);
    auto head = exchange.fetch(HttpRequest::Method::kGet, *url,
                               std::move(headers), sink, kTransfer, stop);
    if (!head) {
      const Error error = tag(head.error(), file);
      // Keep what arrived only when the failure is not about the content and
      // at least one byte was received; an empty .part from an interrupted
      // attempt must not look like a completed empty transfer.
      const bool keep = (error.code == ErrorCode::kCancelled ||
                         error.code == ErrorCode::kNetwork) &&
                        sink.has_bytes();
      if (keep && sink.finish()) {
        return std::unexpected(error);
      }
      discard(file, work);
      return std::unexpected(error);
    }
    if (head->status == 416) {
      discard(file, work);
      Error error = status_error(*head, kTransfer, "range not satisfiable");
      error.retryability = Retryability::kTransient;
      return std::unexpected(tag(std::move(error), file));
    }
    if (head->status != 200 && head->status != 206) {
      // Existing partial data (when offset > 0) stays; fresh transfers have
      // not created .part.
      return std::unexpected(
          tag(status_error(*head, kTransfer, "download"), file));
    }
    if (auto ok = sink.finish(); !ok) {
      if (!sink.has_bytes()) {
        discard(file, work);
      }
      return std::unexpected(tag(ok.error(), file));
    }
    const std::uint64_t received =
        sink.written() - (head->status == 206 ? offset : 0);
    if (sink.body_length() && received != *sink.body_length()) {
      if (sink.written() == 0) {
        discard(file, work);
      }
      // A short body is resumable from what arrived.
      return fail(kTransfer, ErrorCode::kNetwork,
                  "connection ended after " + std::to_string(received) +
                      " of " + std::to_string(*sink.body_length()) + " bytes",
                  file.path, Retryability::kTransient);
    }
  }
  return verify(file, work, limits.write_buffer_bytes, progress, stop);
}

Result<StagedTransfer> import_local(const PlannedFile& file,
                                    const std::filesystem::path& work,
                                    const TransferLimits& limits,
                                    ByteBudget& budget,
                                    const ProgressFn& progress,
                                    const std::stop_token& stop) {
  const std::filesystem::path source = file.origin;
  const auto part = part_path(file, work);
  discard(file, work);
  progress(ProgressEvent{.phase = ProgressEvent::Phase::kTransferring,
                         .path = file.path,
                         .bytes_done = 0,
                         .bytes_total = file.expected_length});
  struct stat info{};
  if (::lstat(source.c_str(), &info) != 0) {
    return internal::errno_error(kTransfer, "stat local file", file.path);
  }
  if (!S_ISREG(info.st_mode)) {
    return fail(kTransfer, ErrorCode::kInvalidArgument,
                "local source is not a regular file", file.path);
  }
  const auto size = static_cast<std::uint64_t>(info.st_size);
  if (budget.used.fetch_add(size) + size > budget.limit) {
    return fail(kTransfer, ErrorCode::kLimitExceeded,
                "artifact exceeds max_artifact_bytes", file.path);
  }
  if (::clonefile(source.c_str(), part.c_str(), CLONE_NOFOLLOW) != 0) {
    if (errno != EXDEV && errno != ENOTSUP && errno != EPERM) {
      return internal::errno_error(kTransfer, "clone local file", file.path);
    }
    // Different volume or no clone support: bounded copy.
    auto in = internal::open_read(source, kTransfer);
    if (!in) {
      return std::unexpected(tag(in.error(), file));
    }
    auto out = internal::open_write(part, kTransfer, true);
    if (!out) {
      return std::unexpected(tag(out.error(), file));
    }
    std::vector<std::byte> buffer(
        std::max<std::size_t>(limits.write_buffer_bytes, 1U << 16U));
    while (true) {
      if (stop.stop_requested()) {
        discard(file, work);
        return fail(kTransfer, ErrorCode::kCancelled, "import cancelled",
                    file.path, Retryability::kTransient);
      }
      const ssize_t n = ::read(in->get(), buffer.data(), buffer.size());
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        discard(file, work);
        return internal::errno_error(kTransfer, "read local file", file.path);
      }
      if (n == 0) {
        break;
      }
      if (auto ok = internal::write_all(
              *out, {buffer.data(), static_cast<std::size_t>(n)}, kTransfer,
              file.path);
          !ok) {
        discard(file, work);
        return std::unexpected(ok.error());
      }
    }
    if (auto ok = internal::sync_file(*out, kTransfer, file.path); !ok) {
      discard(file, work);
      return std::unexpected(ok.error());
    }
  }
  const auto staged_length = existing_length(part);
  if (!staged_length ||
      (file.expected_length && *staged_length != *file.expected_length)) {
    discard(file, work);
    return fail(kTransfer, ErrorCode::kInconsistent,
                "local file changed since the plan was resolved", file.path);
  }
  return verify(file, work, limits.write_buffer_bytes, progress, stop);
}

}  // namespace metallm::models::acquisition
