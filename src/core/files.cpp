#include "core/files.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <thread>
#include <utility>

#include "core/errors.hpp"

namespace metallm::internal {

std::unexpected<Error> errno_error(Stage stage, std::string what,
                                   std::string file) {
  const int code = errno;
  ErrorCode kind = ErrorCode::kIo;
  if (code == ENOENT || code == ENOTDIR) {
    kind = ErrorCode::kNotFound;
  } else if (code == EACCES || code == EPERM || code == EROFS) {
    kind = ErrorCode::kPermissionDenied;
  } else if (code == EEXIST) {
    kind = ErrorCode::kAlreadyExists;
  } else if (code == ENOSPC) {
    kind = ErrorCode::kResourceExhausted;
  }
  return fail(stage, kind, std::move(what) + ": " + std::strerror(code),
              std::move(file));
}

UniqueFd& UniqueFd::operator=(UniqueFd&& other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = other.release();
  }
  return *this;
}

UniqueFd::~UniqueFd() {
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

Result<UniqueFd> open_read(const std::filesystem::path& path, Stage stage) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    return errno_error(stage, "open", path.string());
  }
  return UniqueFd(fd);
}

Result<UniqueFd> open_write(const std::filesystem::path& path, Stage stage,
                            bool truncate) {
  const int flags =
      O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | (truncate ? O_TRUNC : 0);
  const int fd = ::open(path.c_str(), flags, 0644);
  if (fd < 0) {
    return errno_error(stage, "open for write", path.string());
  }
  return UniqueFd(fd);
}

Result<std::uint64_t> file_length(const UniqueFd& fd, Stage stage,
                                  const std::string& name) {
  struct stat info{};
  if (::fstat(fd.get(), &info) != 0) {
    return errno_error(stage, "fstat", name);
  }
  if (!S_ISREG(info.st_mode)) {
    return fail(stage, ErrorCode::kInvalidArgument, "not a regular file", name);
  }
  return static_cast<std::uint64_t>(info.st_size);
}

Result<void> write_all(const UniqueFd& fd, std::span<const std::byte> bytes,
                       Stage stage, const std::string& name) {
  while (!bytes.empty()) {
    const ssize_t written = ::write(fd.get(), bytes.data(), bytes.size());
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return errno_error(stage, "write", name);
    }
    bytes = bytes.subspan(static_cast<std::size_t>(written));
  }
  return {};
}

Result<void> sync_file(const UniqueFd& fd, Stage stage,
                       const std::string& name) {
  // F_FULLFSYNC flushes the drive cache on macOS; fsync alone does not.
  if (::fcntl(fd.get(), F_FULLFSYNC) != 0 && ::fsync(fd.get()) != 0) {
    return errno_error(stage, "fsync", name);
  }
  return {};
}

Result<void> sync_directory(const std::filesystem::path& path, Stage stage) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
  if (fd < 0) {
    return errno_error(stage, "open directory", path.string());
  }
  UniqueFd owned(fd);
  if (::fsync(owned.get()) != 0) {
    return errno_error(stage, "fsync directory", path.string());
  }
  return {};
}

Result<std::string> read_file(const std::filesystem::path& path,
                              std::uint64_t max_bytes, Stage stage) {
  auto fd = open_read(path, stage);
  if (!fd) {
    return std::unexpected(fd.error());
  }
  auto length = file_length(*fd, stage, path.string());
  if (!length) {
    return std::unexpected(length.error());
  }
  if (*length > max_bytes) {
    return fail(stage, ErrorCode::kLimitExceeded,
                "file is " + std::to_string(*length) + " bytes, limit " +
                    std::to_string(max_bytes),
                path.string());
  }
  std::string contents(static_cast<std::size_t>(*length), '\0');
  std::size_t done = 0;
  while (done < contents.size()) {
    const ssize_t got =
        ::read(fd->get(), contents.data() + done, contents.size() - done);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      return errno_error(stage, "read", path.string());
    }
    if (got == 0) {
      return fail(stage, ErrorCode::kIntegrity, "file shrank while reading",
                  path.string());
    }
    done += static_cast<std::size_t>(got);
  }
  return contents;
}

Result<TempFile> TempFile::create(const std::filesystem::path& directory,
                                  std::string_view prefix, Stage stage) {
  std::string tmpl = (directory / (std::string(prefix) + "XXXXXX")).string();
  const int fd = ::mkostemp(tmpl.data(), O_CLOEXEC);
  if (fd < 0) {
    return errno_error(stage, "create temporary file", directory.string());
  }
  return TempFile(std::filesystem::path(std::move(tmpl)), UniqueFd(fd));
}

TempFile::TempFile(TempFile&& other) noexcept
    : path_(std::move(other.path_)), fd_(std::move(other.fd_)) {
  other.path_.clear();
}

TempFile& TempFile::operator=(TempFile&& other) noexcept {
  if (this != &other) {
    const TempFile released(std::move(*this));
    path_ = std::move(other.path_);
    other.path_.clear();
    fd_ = std::move(other.fd_);
  }
  return *this;
}

TempFile::~TempFile() {
  fd_ = UniqueFd{};
  if (!path_.empty()) {
    ::unlink(path_.c_str());
  }
}

Result<TempDirectory> TempDirectory::create(
    const std::filesystem::path& directory, std::string_view prefix,
    Stage stage) {
  std::string tmpl = (directory / (std::string(prefix) + "XXXXXX")).string();
  if (::mkdtemp(tmpl.data()) == nullptr) {
    return errno_error(stage, "create temporary directory", directory.string());
  }
  return TempDirectory(std::filesystem::path(std::move(tmpl)));
}

TempDirectory::TempDirectory(TempDirectory&& other) noexcept
    : path_(std::move(other.path_)) {
  other.path_.clear();
}

TempDirectory& TempDirectory::operator=(TempDirectory&& other) noexcept {
  if (this != &other) {
    const TempDirectory released(std::move(*this));
    path_ = std::move(other.path_);
    other.path_.clear();
  }
  return *this;
}

void TempDirectory::remove() noexcept {
  if (!path_.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    path_.clear();
  }
}

TempDirectory::~TempDirectory() { remove(); }

Result<void> write_file_atomic(const std::filesystem::path& path,
                               std::string_view contents, Stage stage) {
  const std::filesystem::path parent = path.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : path.parent_path();
  auto temporary =
      TempFile::create(parent, "." + path.filename().string() + ".tmp-", stage);
  if (!temporary) {
    return std::unexpected(temporary.error());
  }
  const std::span<const std::byte> bytes(
      reinterpret_cast<const std::byte*>(contents.data()), contents.size());
  if (auto ok =
          write_all(temporary->fd(), bytes, stage, temporary->path().string());
      !ok) {
    return ok;
  }
  ::fchmod(temporary->fd().get(), 0644);
  if (auto ok = sync_file(temporary->fd(), stage, temporary->path().string());
      !ok) {
    return ok;
  }
  temporary->close();
  if (::rename(temporary->path().c_str(), path.c_str()) != 0) {
    return errno_error(stage, "rename", path.string());
  }
  temporary->release();
  return sync_directory(parent, stage);
}

Result<std::shared_ptr<const MappedFile>> MappedFile::map(
    const std::filesystem::path& path, Stage stage, const std::string& name) {
  auto fd = open_read(path, stage);
  if (!fd) {
    return std::unexpected(fd.error());
  }
  auto length = file_length(*fd, stage, name);
  if (!length) {
    return std::unexpected(length.error());
  }
  if (*length == 0) {
    return std::shared_ptr<const MappedFile>(new MappedFile(nullptr, 0));
  }
  void* address = ::mmap(nullptr, static_cast<std::size_t>(*length), PROT_READ,
                         MAP_PRIVATE, fd->get(), 0);
  if (address == MAP_FAILED) {
    return errno_error(stage, "mmap", name);
  }
  return std::shared_ptr<const MappedFile>(
      new MappedFile(static_cast<const std::byte*>(address),
                     static_cast<std::size_t>(*length)));
}

MappedFile::~MappedFile() {
  if (data_ != nullptr) {
    ::munmap(const_cast<std::byte*>(data_), size_);
  }
}

namespace {

Result<UniqueFd> open_lock_file(const std::filesystem::path& path,
                                Stage stage) {
  const int fd =
      ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0644);
  if (fd < 0) {
    return errno_error(stage, "open lock", path.string());
  }
  return UniqueFd(fd);
}

int lock_operation(FileLock::Mode mode) {
  return mode == FileLock::Mode::kShared ? LOCK_SH : LOCK_EX;
}

}  // namespace

Result<FileLock> FileLock::try_acquire(const std::filesystem::path& path,
                                       Mode mode, Stage stage) {
  auto fd = open_lock_file(path, stage);
  if (!fd) {
    return std::unexpected(fd.error());
  }
  return FileLock::lock(std::move(*fd), path, mode, stage);
}

Result<FileLock> FileLock::try_acquire_fd(UniqueFd fd,
                                          const std::filesystem::path& path,
                                          Mode mode, Stage stage) {
  return FileLock::lock(std::move(fd), path, mode, stage);
}

Result<FileLock> FileLock::try_acquire_existing(
    const std::filesystem::path& path, Mode mode, Stage stage) {
  const int raw = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  if (raw < 0) {
    if (errno == ENOENT) {
      return fail(stage, ErrorCode::kNotFound, "lock file is absent",
                  path.string());
    }
    return errno_error(stage, "open lock", path.string());
  }
  return FileLock::lock(UniqueFd(raw), path, mode, stage);
}

bool FileLock::names(const std::filesystem::path& path) const {
  struct stat held{};
  struct stat named{};
  return ::fstat(fd_.get(), &held) == 0 && ::lstat(path.c_str(), &named) == 0 &&
         held.st_dev == named.st_dev && held.st_ino == named.st_ino;
}

Result<FileLock> FileLock::lock(UniqueFd fd, const std::filesystem::path& path,
                                Mode mode, Stage stage) {
  while (::flock(fd.get(), lock_operation(mode) | LOCK_NB) != 0) {
    if (errno == EINTR) {
      continue;
    }
    if (errno == EWOULDBLOCK) {
      return fail(stage, ErrorCode::kBusy, "lock is held", path.string(),
                  Retryability::kTransient);
    }
    return errno_error(stage, "flock", path.string());
  }
  return FileLock(std::move(fd));
}

Result<FileLock> FileLock::acquire(const std::filesystem::path& path, Mode mode,
                                   Stage stage,
                                   std::chrono::milliseconds interval,
                                   const std::stop_token& stop) {
  while (true) {
    auto lock = try_acquire(path, mode, stage);
    if (lock || lock.error().code != ErrorCode::kBusy) {
      return lock;
    }
    if (stop.stop_requested()) {
      return fail(stage, ErrorCode::kCancelled, "cancelled waiting for lock",
                  path.string());
    }
    std::this_thread::sleep_for(interval);
  }
}

FileLock::~FileLock() {
  if (fd_.valid()) {
    ::flock(fd_.get(), LOCK_UN);
  }
}

bool is_safe_relative_path(std::string_view path) {
  if (path.empty() || path.size() > 1024 || path.front() == '/') {
    return false;
  }
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t end = std::min(path.find('/', start), path.size());
    const std::string_view part = path.substr(start, end - start);
    if (part.empty() || part == "." || part == "..") {
      return false;
    }
    for (const char c : part) {
      if (c == '\\' || c == '\0') {
        return false;
      }
    }
    start = end + 1;
  }
  return true;
}

Result<std::filesystem::path> resolve_within(const std::filesystem::path& root,
                                             std::string_view relative,
                                             Stage stage) {
  if (!is_safe_relative_path(relative)) {
    return fail(stage, ErrorCode::kInvalidArgument,
                "unsafe artifact-relative path", std::string(relative));
  }
  std::filesystem::path current = root;
  std::size_t start = 0;
  while (start < relative.size()) {
    const std::size_t end =
        std::min(relative.find('/', start), relative.size());
    current /= std::string(relative.substr(start, end - start));
    struct stat info{};
    if (::lstat(current.c_str(), &info) == 0 && S_ISLNK(info.st_mode)) {
      return fail(stage, ErrorCode::kInvalidArgument,
                  "path traverses a symlink", std::string(relative));
    }
    start = end + 1;
  }
  return current;
}

}  // namespace metallm::internal
