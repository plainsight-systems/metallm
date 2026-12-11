#include "models/formats/format_paths.hpp"

#include <algorithm>

namespace metallm::models::formats {

std::string ascii_lower(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(), [](char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
  });
  return out;
}

std::optional<ContainerFormat> format_of_path(std::string_view path) {
  const std::string name = ascii_lower(path);
  // Core ML package membership takes precedence over member suffixes such as
  // weights/weight.bin.
  for (const std::string_view package : {".mlpackage", ".mlmodelc"}) {
    if (name.ends_with(package) ||
        name.find(std::string(package) + "/") != std::string::npos) {
      return ContainerFormat::kCoreMl;
    }
  }
  if (name.ends_with(".mlmodel")) {
    return ContainerFormat::kCoreMl;
  }
  if (name.ends_with(".gguf")) {
    return ContainerFormat::kGguf;
  }
  if (name.ends_with(".safetensors") ||
      name.ends_with(".safetensors.index.json")) {
    return ContainerFormat::kSafetensors;
  }
  if (name.ends_with(".bin") || name.ends_with(".pt") ||
      name.ends_with(".pth") || name.ends_with(".bin.index.json")) {
    return ContainerFormat::kPytorch;
  }
  if (name.ends_with(".onnx")) {
    return ContainerFormat::kOnnx;
  }
  return std::nullopt;
}

}  // namespace metallm::models::formats
