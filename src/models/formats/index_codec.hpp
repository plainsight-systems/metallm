#ifndef METALLM_SRC_MODELS_FORMATS_INDEX_CODEC_HPP_
#define METALLM_SRC_MODELS_FORMATS_INDEX_CODEC_HPP_

// Binary encoding of the persisted inspection index (index/<artifact-id>).
//
// The index records what inspection produced for one artifact under one set
// of parse limits: the lease-free description, or the typed inspection
// error. Layout (little-endian):
//   magic "MLMINDEX" | u32 format version | u32 inspector version
//   | 64-byte artifact ID hex | ParseLimits (8 x u64) | u8 outcome | body
// Decoding is bounded by the input length and re-establishes the reader
// invariants consumers depend on: every storage, tensor, graph and file
// reference is in range and every extent lies inside its file.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/artifact.hpp"

namespace metallm::models::formats {

inline constexpr std::uint32_t kIndexFormatVersion = 1;

// Bumped whenever any reader changes what it produces for the same files, so
// indexes written by an older inspector are rebuilt rather than trusted.
inline constexpr std::uint32_t kInspectorVersion = 1;

struct IndexRecord {
  ArtifactId artifact;
  ParseLimits limits;
  Result<ArtifactDescription> inspection;  // Description or typed error.
};

std::vector<std::byte> encode_index(const IndexRecord& record);

// Decodes an index for the artifact whose verified manifest is `manifest`.
// kMalformed for damaged input; kInconsistent when the index names another
// artifact or a reference falls outside the manifest. A record from another
// inspector or format version is reported as kUnsupported so the caller can
// rebuild it.
Result<IndexRecord> decode_index(std::span<const std::byte> bytes,
                                 const ArtifactManifest& manifest,
                                 std::string_view file);

}  // namespace metallm::models::formats

#endif  // METALLM_SRC_MODELS_FORMATS_INDEX_CODEC_HPP_
