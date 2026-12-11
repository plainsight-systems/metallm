#include <algorithm>
#include <set>
#include <string>
#include <utility>

#include "core/errors.hpp"
#include "models/formats/artifact_internal.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models {

// --- ModelArtifact ---------------------------------------------------------

ModelArtifact::ModelArtifact(std::shared_ptr<const State> state)
    : state_(std::move(state)) {}

const ArtifactDescription& ModelArtifact::description() const {
  return state_->description;
}
const ArtifactManifest& ModelArtifact::manifest() const {
  return state_->description.manifest;
}
ContainerFormat ModelArtifact::format() const {
  return state_->description.format;
}
const std::vector<MetadataEntry>& ModelArtifact::metadata() const {
  return state_->description.metadata;
}
const TensorSet* ModelArtifact::tensors() const {
  const auto& t = state_->description.tensors;
  return t ? &*t : nullptr;
}
const GraphProgram* ModelArtifact::graph() const {
  const auto& g = state_->description.graph;
  return g ? &*g : nullptr;
}
const FrameworkProgram* ModelArtifact::framework() const {
  const auto& f = state_->description.framework;
  return f ? &*f : nullptr;
}
const ArtifactHandle& ModelArtifact::lease() const { return state_->lease; }

Result<std::span<const std::byte>> ModelArtifact::storage_bytes(
    const TensorSet& set, std::uint32_t storage) const {
  if (storage >= set.storages.size()) {
    return internal::fail(Stage::kInspection, ErrorCode::kNotFound,
                          "storage index out of range");
  }
  const StorageRange& range = set.storages[storage];
  if (range.form != StorageRange::Form::kRaw) {
    return internal::fail(Stage::kInspection, ErrorCode::kUnsupported,
                          "storage needs materialization");
  }
  const std::optional<FileMapping>* mapping =
      range.file_index < state_->mappings.size()
          ? &state_->mappings[range.file_index]
          : nullptr;
  if (mapping == nullptr || !mapping->has_value()) {
    return internal::fail(Stage::kInspection, ErrorCode::kNotFound,
                          "storage file is not mapped");
  }
  const auto bytes = mapping->value().bytes();
  if (range.offset > bytes.size() ||
      range.length > bytes.size() - range.offset) {
    return internal::fail(Stage::kInspection, ErrorCode::kIntegrity,
                          "storage exceeds its file");
  }
  return bytes.subspan(range.offset, range.length);
}

Result<std::vector<std::byte>> ModelArtifact::materialize(
    const TensorSet& set, std::uint32_t storage) const {
  if (storage >= set.storages.size()) {
    return internal::fail(Stage::kInspection, ErrorCode::kNotFound,
                          "storage index out of range");
  }
  StorageRange range = set.storages[storage];
  const auto form = range.form;
  range.form = StorageRange::Form::kRaw;
  TensorSet raw;
  raw.storages.push_back(range);
  auto bytes = storage_bytes(raw, 0);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  if (form == StorageRange::Form::kRaw) {
    if (bytes->size() > state_->limits.max_decoded_bytes) {
      return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                            "storage exceeds decoded-storage limit");
    }
    return std::vector<std::byte>(bytes->begin(), bytes->end());
  }
  const unsigned width = set.storages[storage].varint_element_bytes;
  if (width != 1 && width != 2 && width != 4 && width != 8) {
    return internal::fail(Stage::kInspection, ErrorCode::kMalformed,
                          "packed varint storage has no element width");
  }
  const std::uint64_t unsigned_limit =
      width == 8 ? UINT64_MAX : (std::uint64_t{1} << (8 * width)) - 1;
  const std::uint64_t negative_floor =
      width == 8 ? 0 : ~std::uint64_t{0} << (8 * width - 1);
  std::vector<std::byte> out;
  std::size_t position = 0;
  const auto data = *bytes;
  while (position < data.size()) {
    std::uint64_t value = 0;
    bool complete = false;
    for (unsigned shift = 0; shift < 64 && position < data.size(); shift += 7) {
      const auto byte = static_cast<std::uint8_t>(data[position++]);
      value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
      if ((byte & 0x80U) == 0) {
        complete = true;
        break;
      }
    }
    if (!complete) {
      return internal::fail(Stage::kInspection, ErrorCode::kMalformed,
                            "truncated packed varint");
    }
    if (value > unsigned_limit && value < negative_floor) {
      return internal::fail(Stage::kInspection, ErrorCode::kMalformed,
                            "packed varint exceeds its element width");
    }
    if (out.size() + width > state_->limits.max_decoded_bytes) {
      return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                            "decoded storage exceeds limit");
    }
    for (unsigned i = 0; i < width; ++i) {
      out.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xFFU));
    }
  }
  return out;
}

std::optional<std::size_t> TensorSet::find(std::string_view name) const {
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (tensors[i].name == name) {
      return i;
    }
  }
  return std::nullopt;
}

// --- inspect ---------------------------------------------------------------

Result<ModelArtifact> inspect(const ArtifactHandle& artifact,
                              const ParseLimits& limits) {
  std::set<ContainerFormat> formats;
  for (const auto& file : artifact.manifest().files) {
    if (file.role == FileRole::kWeights || file.role == FileRole::kGraph ||
        file.role == FileRole::kFrameworkPackage) {
      if (const auto format = formats::format_of_path(file.path)) {
        formats.insert(*format);
      }
    }
  }
  const auto failure = [&](ErrorCode code, std::string detail) {
    return std::unexpected(Error{.stage = Stage::kInspection,
                                 .code = code,
                                 .retryability = Retryability::kPermanent,
                                 .artifact = artifact.manifest().id.hex,
                                 .file = {},
                                 .detail = std::move(detail)});
  };
  if (formats.empty()) {
    return failure(ErrorCode::kUnsupported,
                   "artifact contains no file a reader accepts");
  }
  if (formats.size() > 1) {
    return failure(ErrorCode::kInconsistent,
                   "artifact mixes model container formats");
  }
  formats::InspectionContext context(artifact, limits);
  Result<formats::ReaderOutput> output = std::unexpected(Error{});
  switch (*formats.begin()) {
    case ContainerFormat::kGguf:
      output = formats::inspect_gguf(context);
      break;
    case ContainerFormat::kSafetensors:
      output = formats::inspect_safetensors(context);
      break;
    case ContainerFormat::kPytorch:
      output = formats::inspect_pytorch(context);
      break;
    case ContainerFormat::kOnnx:
      output = formats::inspect_onnx(context);
      break;
    case ContainerFormat::kCoreMl:
      output = formats::inspect_coreml(context);
      break;
  }
  if (!output) {
    Error error = output.error();
    error.stage = Stage::kInspection;
    if (error.artifact.empty()) {
      error.artifact = artifact.manifest().id.hex;
    }
    return std::unexpected(std::move(error));
  }
  if (output->metadata.size() > limits.max_metadata_entries) {
    return failure(ErrorCode::kLimitExceeded, "too many metadata entries");
  }
  auto state = std::make_shared<ModelArtifact::State>(ModelArtifact::State{
      .lease = artifact,
      .limits = limits,
      .description =
          ArtifactDescription{.manifest = artifact.manifest(),
                              .format = output->format,
                              .metadata = std::move(output->metadata),
                              .tensors = std::move(output->tensors),
                              .graph = std::move(output->graph),
                              .framework = std::move(output->framework)},
      .mappings = context.take_mappings()});
  return ModelArtifact(std::move(state));
}

}  // namespace metallm::models
