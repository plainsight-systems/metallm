// ONNX discovery: the selected model file plus every external-data file its
// tensors reference, plus repository sidecars.
//
// The model is scanned without reading it whole: tensor payloads are skipped
// by their length prefix, and the rest is read through a sliding window. The
// bytes fetched are bounded by DiscoveryLimits::max_metadata_bytes, so a model
// whose structure (not its embedded weights) exceeds the limit is reported as
// kLimitExceeded.

#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/protobuf.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/onnx/onnx_internal.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats {

namespace {

constexpr Stage kStage = Stage::kDiscovery;
constexpr std::uint64_t kWindowBytes = 64U << 10U;
constexpr std::uint64_t kMaxEntryBytes = 64U << 10U;
// Four protobuf messages per level of graph nesting (graph, node, attribute,
// graph) at the parse limit's default depth.
constexpr std::size_t kMaxScanDepth = std::size_t{4} * 64;

class WindowedFile {
 public:
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  WindowedFile(PackageReader& reader, std::string path, std::uint64_t length,
               std::uint64_t budget)
      // NOLINTEND(bugprone-easily-swappable-parameters)
      : reader_(reader),
        path_(std::move(path)),
        length_(length),
        budget_(budget) {}

  const std::string& path() const { return path_; }

  // Bytes at [offset, offset + length); fewer only at end of file.
  Result<std::span<const std::byte>> view(std::uint64_t offset,
                                          std::uint64_t length) {
    const bool in_window =
        offset >= start_ && offset - start_ <= window_.size();
    const bool enough =
        in_window && (window_.size() - (offset - start_) >= length || at_end_);
    if (!enough) {
      // Read ahead up to a window, never past the end of the file or the
      // remaining budget.
      const std::uint64_t rest = offset < length_ ? length_ - offset : 0;
      const std::uint64_t left = budget_ - fetched_;
      if (length > left) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "ONNX model structure exceeds the metadata "
                              "limit",
                              path_);
      }
      const std::uint64_t want =
          std::max(length, std::min({kWindowBytes, rest, left}));
      if (want == 0) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "ONNX model structure exceeds the metadata "
                              "limit",
                              path_);
      }
      auto bytes = reader_.read(path_, offset, want);
      if (!bytes) {
        return std::unexpected(bytes.error());
      }
      fetched_ += bytes->size();
      at_end_ = bytes->size() < want;
      window_ = std::move(*bytes);
      start_ = offset;
    }
    const std::uint64_t skip = offset - start_;
    const std::uint64_t available = window_.size() - skip;
    return std::span<const std::byte>(window_).subspan(
        skip, std::min(length, available));
  }

  std::unexpected<Error> malformed(const std::string& detail,
                                   std::uint64_t offset) const {
    return internal::fail(
        kStage, ErrorCode::kMalformed,
        "protobuf " + detail + " at offset " + std::to_string(offset), path_);
  }

 private:
  PackageReader& reader_;
  std::string path_;
  std::uint64_t length_;
  std::uint64_t budget_;
  std::uint64_t fetched_ = 0;
  std::vector<std::byte> window_;
  std::uint64_t start_ = 0;
  bool at_end_ = false;
};

enum class Kind : std::uint8_t {
  kModel,
  kTraining,
  kGraph,
  kNode,
  kAttribute,
  kFunction,
  kSparse,
  kTensor,
};

std::optional<Kind> child_kind(Kind parent, std::uint64_t number) {
  switch (parent) {
    case Kind::kModel:
      if (number == onnx::kModelGraph) {
        return Kind::kGraph;
      }
      if (number == onnx::kModelFunctions) {
        return Kind::kFunction;
      }
      if (number == onnx::kModelTrainingInfo) {
        return Kind::kTraining;
      }
      return std::nullopt;
    case Kind::kTraining:
      if (number == onnx::kTrainingInitialization ||
          number == onnx::kTrainingAlgorithm) {
        return Kind::kGraph;
      }
      return std::nullopt;
    case Kind::kGraph:
      if (number == onnx::kGraphNode) {
        return Kind::kNode;
      }
      if (number == onnx::kGraphInitializer) {
        return Kind::kTensor;
      }
      if (number == onnx::kGraphSparseInitializer) {
        return Kind::kSparse;
      }
      return std::nullopt;
    case Kind::kNode:
      return number == onnx::kNodeAttribute ? std::optional(Kind::kAttribute)
                                            : std::nullopt;
    case Kind::kFunction:
      return number == onnx::kFunctionNode ? std::optional(Kind::kNode)
                                           : std::nullopt;
    case Kind::kAttribute:
      if (number == onnx::kAttrT || number == onnx::kAttrTensors) {
        return Kind::kTensor;
      }
      if (number == onnx::kAttrG || number == onnx::kAttrGraphs) {
        return Kind::kGraph;
      }
      if (number == onnx::kAttrSparseTensor ||
          number == onnx::kAttrSparseTensors) {
        return Kind::kSparse;
      }
      return std::nullopt;
    case Kind::kSparse:
      if (number == onnx::kSparseValues || number == onnx::kSparseIndices) {
        return Kind::kTensor;
      }
      return std::nullopt;
    case Kind::kTensor:
      return std::nullopt;
  }
  return std::nullopt;
}

struct Frame {
  Kind kind;
  std::uint64_t position;
  std::uint64_t end;
  // Tensor frames only.
  bool external = false;
  std::optional<std::string> location;
};

Result<std::uint64_t> read_varint(WindowedFile& file, std::uint64_t& position,
                                  std::uint64_t end) {
  std::uint64_t value = 0;
  for (unsigned shift = 0; shift < 64; shift += 7) {
    if (position >= end) {
      return file.malformed("truncated varint", position);
    }
    auto byte_view = file.view(position, 1);
    if (!byte_view) {
      return std::unexpected(byte_view.error());
    }
    if (byte_view->empty()) {
      return file.malformed("truncated varint", position);
    }
    const auto byte = static_cast<std::uint8_t>((*byte_view)[0]);
    ++position;
    if (shift == 63 && byte > 1) {
      return file.malformed("varint overflow", position);
    }
    value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
    if ((byte & 0x80U) == 0) {
      return value;
    }
  }
  return file.malformed("varint too long", position);
}

// Reads one StringStringEntryProto; returns the value when the key is
// "location".
Result<std::optional<std::string>> read_location(WindowedFile& file,
                                                 std::uint64_t offset,
                                                 std::uint64_t length) {
  if (length > kMaxEntryBytes) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "external data entry is too long", file.path());
  }
  auto bytes = file.view(offset, length);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  if (bytes->size() != length) {
    return file.malformed("truncated external data entry", offset);
  }
  // Copy: the window may move while the entry is decoded.
  const std::vector<std::byte> copy(bytes->begin(), bytes->end());
  internal::ProtoReader reader(copy, offset, kStage, file.path());
  std::string key;
  std::string value;
  while (!reader.done()) {
    auto field = reader.next();
    if (!field) {
      return std::unexpected(field.error());
    }
    if (field->wire_type != internal::ProtoField::WireType::kLengthDelimited) {
      continue;
    }
    if (field->number == onnx::kEntryKey) {
      key = std::string(field->text());
    } else if (field->number == onnx::kEntryValue) {
      value = std::string(field->text());
    }
  }
  if (key == "location") {
    return std::optional<std::string>(std::move(value));
  }
  return std::optional<std::string>();
}

// Collects the external-data locations of every tensor in the model.
Result<std::set<std::string>> scan_external_locations(
    WindowedFile& file, std::uint64_t file_length) {
  std::set<std::string> locations;
  std::vector<Frame> stack{Frame{.kind = Kind::kModel,
                                 .position = 0,
                                 .end = file_length,
                                 .external = false,
                                 .location = std::nullopt}};
  while (!stack.empty()) {
    Frame& frame = stack.back();
    if (frame.position >= frame.end) {
      if (frame.kind == Kind::kTensor && frame.external) {
        if (!frame.location) {
          return file.malformed("external tensor has no location", frame.end);
        }
        locations.insert(*frame.location);
      }
      stack.pop_back();
      continue;
    }
    std::uint64_t position = frame.position;
    auto key = read_varint(file, position, frame.end);
    if (!key) {
      return std::unexpected(key.error());
    }
    const std::uint64_t number = *key >> 3U;
    const std::uint64_t wire = *key & 0x7U;
    std::optional<Frame> child;
    switch (wire) {
      case 0: {
        auto value = read_varint(file, position, frame.end);
        if (!value) {
          return std::unexpected(value.error());
        }
        if (frame.kind == Kind::kTensor &&
            number == onnx::kTensorDataLocation) {
          frame.external = *value == onnx::kDataLocationExternal;
        }
        break;
      }
      case 1:
      case 5: {
        const std::uint64_t width = wire == 1 ? 8 : 4;
        if (frame.end - position < width) {
          return file.malformed("truncated fixed field", position);
        }
        position += width;
        break;
      }
      case 2: {
        auto length = read_varint(file, position, frame.end);
        if (!length) {
          return std::unexpected(length.error());
        }
        if (*length > frame.end - position) {
          return file.malformed("length-delimited field exceeds message",
                                position);
        }
        const std::uint64_t payload = position;
        position += *length;
        if (frame.kind == Kind::kTensor &&
            number == onnx::kTensorExternalData) {
          auto location = read_location(file, payload, *length);
          if (!location) {
            return std::unexpected(location.error());
          }
          if (*location) {
            frame.location = std::move(*location);
          }
        } else if (const auto kind = child_kind(frame.kind, number)) {
          child = Frame{.kind = *kind,
                        .position = payload,
                        .end = position,
                        .external = false,
                        .location = std::nullopt};
        }
        break;
      }
      case 3:
      case 4:
        return internal::fail(kStage, ErrorCode::kUnsupported,
                              "protobuf groups are not supported", file.path());
      default:
        return file.malformed("invalid wire type", position);
    }
    frame.position = position;
    if (child) {
      if (stack.size() >= kMaxScanDepth) {
        return internal::fail(kStage, ErrorCode::kLimitExceeded,
                              "ONNX nesting exceeds the depth limit",
                              file.path());
      }
      stack.push_back(std::move(*child));  // Invalidates `frame`.
    }
  }
  return locations;
}

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

}  // namespace

Result<DiscoveryResult> discover_onnx(std::span<const ListedFile> listing,
                                      const VariantSelection& selection,
                                      PackageReader& reader,
                                      const DiscoveryLimits& limits) {
  const auto listed = [&](std::string_view path) -> const ListedFile* {
    for (const ListedFile& file : listing) {
      if (file.path == path) {
        return &file;
      }
    }
    return nullptr;
  };
  const ListedFile* model = nullptr;
  if (selection.filename) {
    model = listed(*selection.filename);
    if (model == nullptr) {
      return internal::fail(kStage, ErrorCode::kNotFound,
                            "selected file is not in the package",
                            *selection.filename);
    }
  } else {
    std::vector<const ListedFile*> candidates;
    for (const ListedFile& file : listing) {
      if (format_of_path(file.path) == ContainerFormat::kOnnx) {
        candidates.push_back(&file);
      }
    }
    if (candidates.empty()) {
      return internal::fail(kStage, ErrorCode::kNotFound,
                            "package has no ONNX model");
    }
    if (candidates.size() > 1) {
      std::string names;
      for (const ListedFile* file : candidates) {
        names += (names.empty() ? "" : ", ") + file->path;
      }
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "several ONNX models; select one of: " + names);
    }
    model = candidates.front();
  }
  if (!model->length) {
    return internal::fail(kStage, ErrorCode::kProtocol,
                          "listing gives no length for the model", model->path);
  }

  WindowedFile file(reader, model->path, *model->length,
                    limits.max_metadata_bytes);
  auto locations = scan_external_locations(file, *model->length);
  if (!locations) {
    return std::unexpected(locations.error());
  }

  DiscoveryResult result{
      .format = ContainerFormat::kOnnx,
      .selection = model->path,
      .files = {RequiredFile{.path = model->path, .role = FileRole::kGraph}}};
  for (const std::string& location : *locations) {
    const auto path = onnx::resolve_location(model->path, location);
    if (!path) {
      return internal::fail(
          kStage, ErrorCode::kInconsistent,
          "external data location " + location + " leaves the package",
          model->path);
    }
    if (listed(*path) == nullptr) {
      return internal::fail(kStage, ErrorCode::kNotFound,
                            "external data " + *path +
                                " referenced by the model is not in the "
                                "package",
                            model->path);
    }
    if (*path == model->path) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "external data names the model itself",
                            model->path);
    }
    result.files.push_back(
        RequiredFile{.path = *path, .role = FileRole::kExternalData});
  }
  for (RequiredFile& sidecar :
       repository_sidecars(listing, directory_of(model->path))) {
    result.files.push_back(std::move(sidecar));
  }
  if (result.files.size() > limits.max_files) {
    return internal::fail(kStage, ErrorCode::kLimitExceeded,
                          "package needs more files than the limit");
  }
  return result;
}

}  // namespace metallm::models::formats
