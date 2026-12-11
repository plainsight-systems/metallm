#include "models/formats/pytorch/zip.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <set>
#include <string>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"

namespace metallm::models::formats::zip {

namespace {

constexpr std::uint32_t kLocalHeader = 0x04034b50U;
constexpr std::uint32_t kCentralHeader = 0x02014b50U;
constexpr std::uint32_t kEndRecord = 0x06054b50U;
constexpr std::uint32_t kZip64EndRecord = 0x06064b50U;
constexpr std::uint32_t kZip64Locator = 0x07064b50U;
constexpr std::uint16_t kZip64ExtraId = 0x0001U;
constexpr std::uint64_t kEndRecordSize = 22;
constexpr std::uint64_t kMaxCommentSize = 0xFFFF;
constexpr std::uint64_t kLocatorSize = 20;
constexpr std::uint32_t kSentinel32 = 0xFFFFFFFFU;
constexpr std::uint16_t kSentinel16 = 0xFFFFU;

std::uint32_t load32(std::span<const std::byte> bytes, std::uint64_t at) {
  std::uint32_t value = 0;
  std::memcpy(&value, bytes.data() + at, sizeof(value));
  return value;
}

struct EndOfDirectory {
  std::uint64_t entries;
  std::uint64_t size;
  std::uint64_t offset;
};

}  // namespace

bool looks_like_zip(std::span<const std::byte> bytes) {
  return bytes.size() >= 4 && load32(bytes, 0) == kLocalHeader;
}

Result<std::vector<Member>> read_directory(std::span<const std::byte> archive,
                                           std::uint64_t max_members,
                                           const std::string& file) {
  const auto malformed = [&](std::string detail) {
    return internal::fail(Stage::kInspection, ErrorCode::kMalformed,
                          "zip: " + std::move(detail), file);
  };
  const auto unsupported = [&](std::string detail) {
    return internal::fail(Stage::kInspection, ErrorCode::kUnsupported,
                          "zip: " + std::move(detail), file);
  };
  const std::uint64_t size = archive.size();
  if (size < kEndRecordSize) {
    return malformed("archive is too short");
  }
  // The end record is the last signature within the comment window.
  std::optional<std::uint64_t> end_at;
  const std::uint64_t lowest = size - kEndRecordSize > kMaxCommentSize
                                   ? size - kEndRecordSize - kMaxCommentSize
                                   : 0;
  for (std::uint64_t at = size - kEndRecordSize + 1; at-- > lowest;) {
    if (load32(archive, at) == kEndRecord) {
      end_at = at;
      break;
    }
  }
  if (!end_at) {
    return malformed("end of central directory not found");
  }
  internal::ByteReader end(archive.subspan(*end_at), Stage::kInspection, file);
  if (!end.take(4)) {
    return malformed("truncated end record");
  }
  const auto disk = end.read<std::uint16_t>();
  const auto cd_disk = end.read<std::uint16_t>();
  const auto disk_entries = end.read<std::uint16_t>();
  const auto entries16 = end.read<std::uint16_t>();
  const auto size32 = end.read<std::uint32_t>();
  const auto offset32 = end.read<std::uint32_t>();
  const auto comment = end.read<std::uint16_t>();
  if (!comment || *end_at + kEndRecordSize + *comment != size) {
    return malformed("end of central directory record is inconsistent");
  }
  if (*disk != 0 || *cd_disk != 0 || *disk_entries != *entries16) {
    return unsupported("multi-disk archives are not supported");
  }
  EndOfDirectory directory{
      .entries = *entries16, .size = *size32, .offset = *offset32};
  const bool zip64 = *entries16 == kSentinel16 || *size32 == kSentinel32 ||
                     *offset32 == kSentinel32;
  if (zip64) {
    if (*end_at < kLocatorSize ||
        load32(archive, *end_at - kLocatorSize) != kZip64Locator) {
      return malformed("ZIP64 locator is missing");
    }
    internal::ByteReader locator(archive.subspan(*end_at - kLocatorSize),
                                 Stage::kInspection, file);
    if (!locator.take(4)) {
      return malformed("truncated ZIP64 locator");
    }
    const auto locator_disk = locator.read<std::uint32_t>();
    const auto record_at = locator.read<std::uint64_t>();
    const auto disks = locator.read<std::uint32_t>();
    if (!disks || *locator_disk != 0 || *disks != 1) {
      return unsupported("multi-disk archives are not supported");
    }
    if (!internal::range_within(*record_at, 56, size) ||
        load32(archive, *record_at) != kZip64EndRecord) {
      return malformed("ZIP64 end of central directory record is missing");
    }
    internal::ByteReader record(archive.subspan(*record_at), Stage::kInspection,
                                file);
    // Signature, record size, versions and disk numbers.
    if (!record.take(4 + 8 + 2 + 2 + 4 + 4)) {
      return malformed("truncated ZIP64 end record");
    }
    const auto disk_count = record.read<std::uint64_t>();
    const auto total = record.read<std::uint64_t>();
    const auto cd_size = record.read<std::uint64_t>();
    const auto cd_offset = record.read<std::uint64_t>();
    if (!cd_offset || *disk_count != *total) {
      return malformed("ZIP64 end record is inconsistent");
    }
    directory = {.entries = *total, .size = *cd_size, .offset = *cd_offset};
  }
  if (directory.entries > max_members) {
    return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                          "zip: too many members", file);
  }
  if (!internal::range_within(directory.offset, directory.size, size)) {
    return malformed("central directory extends past the archive");
  }
  // Each central header is at least 46 bytes.
  const auto minimum = internal::checked_mul(directory.entries, 46);
  if (!minimum || *minimum > directory.size) {
    return malformed("central directory is too small for its entries");
  }

  internal::ByteReader cd(archive.subspan(directory.offset, directory.size),
                          Stage::kInspection, file);
  std::vector<Member> members;
  members.reserve(static_cast<std::size_t>(directory.entries));
  std::set<std::string> names;
  for (std::uint64_t i = 0; i < directory.entries; ++i) {
    const auto signature = cd.read<std::uint32_t>();
    if (!signature || *signature != kCentralHeader) {
      return malformed("bad central directory header");
    }
    const auto versions = cd.take(4);  // Versions made by and needed.
    const auto flags = cd.read<std::uint16_t>();
    const auto method = cd.read<std::uint16_t>();
    const auto stamps = cd.take(8);  // Time, date, CRC-32.
    const auto compressed32 = cd.read<std::uint32_t>();
    const auto uncompressed32 = cd.read<std::uint32_t>();
    const auto name_length = cd.read<std::uint16_t>();
    const auto extra_length = cd.read<std::uint16_t>();
    const auto comment_length = cd.read<std::uint16_t>();
    const auto start_disk = cd.read<std::uint16_t>();
    const auto attributes = cd.take(6);  // File attributes.
    const auto local32 = cd.read<std::uint32_t>();
    if (!versions || !stamps || !attributes || !local32) {
      return malformed("truncated central directory header");
    }
    auto name = cd.take_string(*name_length);
    auto extra = cd.take(*extra_length);
    auto skipped = cd.take(*comment_length);
    if (!name || !extra || !skipped) {
      return malformed("truncated central directory header");
    }
    if ((*flags & 0x1U) != 0) {
      return unsupported("encrypted member " + std::string(*name));
    }
    if (*method != 0) {
      return unsupported("compressed member " + std::string(*name) +
                         " (method " + std::to_string(*method) + ")");
    }
    std::uint64_t compressed = *compressed32;
    std::uint64_t uncompressed = *uncompressed32;
    std::uint64_t local = *local32;
    std::uint64_t member_disk = *start_disk;
    // ZIP64 extra field: present values appear in fixed order for the
    // header fields that hold the sentinel.
    internal::ByteReader extras(*extra, Stage::kInspection, file);
    while (extras.remaining() >= 4) {
      const auto id = extras.read<std::uint16_t>();
      const auto length = extras.read<std::uint16_t>();
      auto body = extras.take(*length);
      if (!body) {
        return malformed("truncated extra field in " + std::string(*name));
      }
      if (*id != kZip64ExtraId) {
        continue;
      }
      internal::ByteReader z(*body, Stage::kInspection, file);
      const auto take64 = [&](std::uint64_t& field) -> bool {
        auto value = z.read<std::uint64_t>();
        if (!value) {
          return false;
        }
        field = *value;
        return true;
      };
      if ((uncompressed == kSentinel32 && !take64(uncompressed)) ||
          (compressed == kSentinel32 && !take64(compressed)) ||
          (local == kSentinel32 && !take64(local))) {
        return malformed("truncated ZIP64 extra field in " +
                         std::string(*name));
      }
      if (member_disk == kSentinel16) {
        auto value = z.read<std::uint32_t>();
        if (!value) {
          return malformed("truncated ZIP64 extra field in " +
                           std::string(*name));
        }
        member_disk = *value;
      }
    }
    if (member_disk != 0) {
      return unsupported("multi-disk archives are not supported");
    }
    if (compressed != uncompressed) {
      return malformed("stored member " + std::string(*name) +
                       " has differing sizes");
    }
    if (!names.insert(std::string(*name)).second) {
      return malformed("duplicate member " + std::string(*name));
    }
    // Local header: 30 fixed bytes, then name and extra field.
    if (!internal::range_within(local, 30, size) ||
        load32(archive, local) != kLocalHeader) {
      return malformed("bad local header for " + std::string(*name));
    }
    internal::ByteReader header(archive.subspan(local + 26, 4),
                                Stage::kInspection, file);
    const auto local_name = header.read<std::uint16_t>();
    const auto local_extra = header.read<std::uint16_t>();
    if (*local_name != *name_length ||
        std::memcmp(archive.data() + local + 30, name->data(),
                    std::min<std::uint64_t>(*name_length, size - local - 30)) !=
            0) {
      return malformed("local header name differs for " + std::string(*name));
    }
    const std::uint64_t data = local + 30 + *local_name + *local_extra;
    if (!internal::range_within(data, compressed, size)) {
      return malformed("member " + std::string(*name) +
                       " extends past the archive");
    }
    members.push_back(Member{
        .name = std::string(*name), .data_offset = data, .length = compressed});
  }
  return members;
}

}  // namespace metallm::models::formats::zip
