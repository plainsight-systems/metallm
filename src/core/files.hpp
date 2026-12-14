#ifndef METALLM_SRC_CORE_FILES_HPP_
#define METALLM_SRC_CORE_FILES_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>

#include "metallm/core/error.hpp"

namespace metallm::internal {

// Owns a POSIX file descriptor.
class UniqueFd {
 public:
  UniqueFd() = default;
  explicit UniqueFd(int fd) : fd_(fd) {}
  UniqueFd(UniqueFd&& other) noexcept : fd_(other.release()) {}
  UniqueFd& operator=(UniqueFd&& other) noexcept;
  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  ~UniqueFd();

  int get() const { return fd_; }
  bool valid() const { return fd_ >= 0; }
  int release() {
    const int fd = fd_;
    fd_ = -1;
    return fd;
  }

 private:
  int fd_ = -1;
};

Result<UniqueFd> open_read(const std::filesystem::path& path, Stage stage);
// Creates or truncates a file for writing (mode 0644).
Result<UniqueFd> open_write(const std::filesystem::path& path, Stage stage,
                            bool truncate);
Result<std::uint64_t> file_length(const UniqueFd& fd, Stage stage,
                                  const std::string& name);

Result<void> write_all(const UniqueFd& fd, std::span<const std::byte> bytes,
                       Stage stage, const std::string& name);
Result<void> sync_file(const UniqueFd& fd, Stage stage,
                       const std::string& name);
Result<void> sync_directory(const std::filesystem::path& path, Stage stage);

// Reads a whole file of at most `max_bytes`.
Result<std::string> read_file(const std::filesystem::path& path,
                              std::uint64_t max_bytes, Stage stage);

// Writes a file durably: write to a unique sibling temp file, fsync, then
// rename into place.
Result<void> write_file_atomic(const std::filesystem::path& path,
                               std::string_view contents, Stage stage);

// Owns an atomically created temporary file (mkostemp). Destruction closes
// the descriptor and unlinks the path unless release() was called after
// renaming the file into place.
class TempFile {
 public:
  static Result<TempFile> create(const std::filesystem::path& directory,
                                 std::string_view prefix, Stage stage);

  TempFile(TempFile&& other) noexcept;
  TempFile& operator=(TempFile&& other) noexcept;
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  ~TempFile();

  const std::filesystem::path& path() const { return path_; }
  const UniqueFd& fd() const { return fd_; }
  UniqueFd take_fd() { return std::move(fd_); }
  void close() { fd_ = UniqueFd{}; }
  // Disarms unlinking on destruction (call only after renaming away).
  void release() noexcept { path_.clear(); }

 private:
  TempFile(std::filesystem::path path, UniqueFd fd)
      : path_(std::move(path)), fd_(std::move(fd)) {}

  std::filesystem::path path_;
  UniqueFd fd_;
};

// Owns an atomically created temporary directory (mkdtemp). Destruction
// recursively removes the directory unless release() was called after renaming
// it into place.
class TempDirectory {
 public:
  static Result<TempDirectory> create(const std::filesystem::path& directory,
                                      std::string_view prefix, Stage stage);

  TempDirectory(TempDirectory&& other) noexcept;
  TempDirectory& operator=(TempDirectory&& other) noexcept;
  TempDirectory(const TempDirectory&) = delete;
  TempDirectory& operator=(const TempDirectory&) = delete;
  ~TempDirectory();

  const std::filesystem::path& path() const { return path_; }
  // Disarms recursive removal on destruction (call only after renaming away).
  void release() noexcept { path_.clear(); }
  // Removes the directory immediately and disarms destructor cleanup.
  void remove() noexcept;

 private:
  explicit TempDirectory(std::filesystem::path path) : path_(std::move(path)) {}

  std::filesystem::path path_;
};

// A read-only private mapping of an entire file. Empty files map to an empty
// span. The mapping stays valid until destruction, independent of the fd.
class MappedFile {
 public:
  static Result<std::shared_ptr<const MappedFile>> map(
      const std::filesystem::path& path, Stage stage, const std::string& name);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  std::span<const std::byte> bytes() const { return {data_, size_}; }

 private:
  MappedFile(const std::byte* data, std::size_t size)
      : data_(data), size_(size) {}
  const std::byte* data_;
  std::size_t size_;
};

// An advisory flock(2) lock on a lock file. Locks are held per open file
// description, so they coordinate between processes and between separate
// opens in one process.
class FileLock {
 public:
  enum class Mode : std::uint8_t { kShared, kExclusive };

  // Acquires without waiting; kBusy if another holder conflicts.
  static Result<FileLock> try_acquire(const std::filesystem::path& path,
                                      Mode mode, Stage stage);
  // Acquires without waiting on an already-open descriptor; kBusy if another
  // holder conflicts.
  static Result<FileLock> try_acquire_fd(UniqueFd fd,
                                         const std::filesystem::path& path,
                                         Mode mode, Stage stage);
  // As try_acquire, but never creates the file: kNotFound if it is absent.
  static Result<FileLock> try_acquire_existing(
      const std::filesystem::path& path, Mode mode, Stage stage);
  // Waits, polling every `interval`, until acquired or `stop` is requested
  // (kCancelled).
  static Result<FileLock> acquire(const std::filesystem::path& path, Mode mode,
                                  Stage stage,
                                  std::chrono::milliseconds interval,
                                  const std::stop_token& stop);

  // True while `path` still names the locked file (same device and inode).
  // A lock on a file that was unlinked or replaced protects nothing.
  bool names(const std::filesystem::path& path) const;

  FileLock(FileLock&&) noexcept = default;
  FileLock& operator=(FileLock&&) noexcept = default;
  ~FileLock();

 private:
  explicit FileLock(UniqueFd fd) : fd_(std::move(fd)) {}
  static Result<FileLock> lock(UniqueFd fd, const std::filesystem::path& path,
                               Mode mode, Stage stage);
  UniqueFd fd_;
};

// Validates an artifact-relative path: non-empty, '/'-separated, no empty,
// "." or ".." components, no leading '/', no backslash or NUL, at most 1024
// bytes.
bool is_safe_relative_path(std::string_view path);

// Resolves `relative` under `root` and verifies that no component of the
// result is a symlink and that it stays under `root`.
Result<std::filesystem::path> resolve_within(const std::filesystem::path& root,
                                             std::string_view relative,
                                             Stage stage);

std::unexpected<Error> errno_error(Stage stage, std::string what,
                                   std::string file);

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_FILES_HPP_
