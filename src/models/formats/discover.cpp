#include <algorithm>
#include <string>

#include "core/errors.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats {

namespace {

bool has_file(std::span<const ListedFile> listing, std::string_view path) {
  return std::any_of(listing.begin(), listing.end(),
                     [&](const ListedFile& f) { return f.path == path; });
}

bool any_of_format(std::span<const ListedFile> listing,
                   ContainerFormat format) {
  return std::any_of(listing.begin(), listing.end(), [&](const ListedFile& f) {
    return format == ContainerFormat::kPytorch
               ? is_pytorch_candidate(f.path, listing)
               : format_of_path(f.path) == format;
  });
}

std::string_view directory_of(std::string_view path) {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? std::string_view{}
                                         : path.substr(0, slash);
}

}  // namespace

bool is_pytorch_candidate(std::string_view path,
                          std::span<const ListedFile> listing) {
  if (format_of_path(path) != ContainerFormat::kPytorch) {
    return false;
  }
  if (!ascii_lower(path).ends_with(".bin")) {
    return true;
  }
  const std::string_view directory = directory_of(path);
  return std::none_of(listing.begin(), listing.end(), [&](const ListedFile& f) {
    return format_of_path(f.path) == ContainerFormat::kOnnx &&
           directory_of(f.path) == directory;
  });
}

Result<DiscoveryResult> discover(std::span<const ListedFile> listing,
                                 const VariantSelection& selection,
                                 PackageReader& reader,
                                 const DiscoveryLimits& limits) {
  if (selection.filename && selection.quantization) {
    return internal::fail(Stage::kDiscovery, ErrorCode::kInvalidArgument,
                          "select either a filename or a quantization");
  }
  std::optional<ContainerFormat> format;
  if (selection.filename) {
    format = format_of_path(*selection.filename);
    if (!format) {
      return internal::fail(Stage::kDiscovery, ErrorCode::kUnsupported,
                            "no reader for selected file", *selection.filename);
    }
  } else if (selection.quantization) {
    format = ContainerFormat::kGguf;
  } else if (has_file(listing, "model.safetensors") ||
             has_file(listing, "model.safetensors.index.json")) {
    format = ContainerFormat::kSafetensors;
  } else {
    // Without a selection, prefer formats in this order; a repository that
    // offers several GGUF variants still needs a quantization selection,
    // which discover_gguf reports.
    for (const ContainerFormat candidate :
         {ContainerFormat::kGguf, ContainerFormat::kSafetensors,
          ContainerFormat::kPytorch, ContainerFormat::kOnnx,
          ContainerFormat::kCoreMl}) {
      if (any_of_format(listing, candidate)) {
        format = candidate;
        break;
      }
    }
  }
  if (!format) {
    return internal::fail(Stage::kDiscovery, ErrorCode::kUnsupported,
                          "no supported model files in the package");
  }
  switch (*format) {
    case ContainerFormat::kGguf:
      return discover_gguf(listing, selection, reader, limits);
    case ContainerFormat::kSafetensors:
      return discover_safetensors(listing, selection, reader, limits);
    case ContainerFormat::kPytorch:
      return discover_pytorch(listing, selection, reader, limits);
    case ContainerFormat::kOnnx:
      return discover_onnx(listing, selection, reader, limits);
    case ContainerFormat::kCoreMl:
      return discover_coreml(listing, selection, reader, limits);
  }
  return internal::fail(Stage::kDiscovery, ErrorCode::kUnsupported,
                        "unknown format");
}

}  // namespace metallm::models::formats
