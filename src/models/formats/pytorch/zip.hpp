#ifndef METALLM_SRC_MODELS_FORMATS_PYTORCH_ZIP_HPP_
#define METALLM_SRC_MODELS_FORMATS_PYTORCH_ZIP_HPP_

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "metallm/core/error.hpp"

// Read-only directory of a ZIP or ZIP64 archive whose members are all
// stored (compression method 0), as written by torch.save. Reference: PKWARE
// APPNOTE.TXT 6.3.10, sections 4.3.6 (layout), 4.3.12 (central directory
// header), 4.3.14-4.3.16 (ZIP64 end records and end of central directory),
// 4.5.3 (ZIP64 extended information extra field).
namespace metallm::models::formats::zip {

struct Member {
  std::string name;
  std::uint64_t data_offset;  // Absolute offset of the stored bytes.
  std::uint64_t length;
};

// Errors: kMalformed for structural violations, kUnsupported for
// compressed, encrypted or multi-disk archives. `file` names the archive.
Result<std::vector<Member>> read_directory(std::span<const std::byte> archive,
                                           std::uint64_t max_members,
                                           const std::string& file);

// True when `bytes` begins with a local file header signature.
bool looks_like_zip(std::span<const std::byte> bytes);

}  // namespace metallm::models::formats::zip

#endif  // METALLM_SRC_MODELS_FORMATS_PYTORCH_ZIP_HPP_
