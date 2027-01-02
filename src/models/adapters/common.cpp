#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <variant>

#include "models/adapters/adapters_internal.hpp"

namespace metallm::models {

AdapterMetadata::AdapterMetadata(const ArtifactDescription& artifact)
    : artifact_(artifact) {}

const MetadataEntry* AdapterMetadata::entry(std::string_view key) const {
  for (const auto& e : artifact_.metadata) {
    if (e.key == key) {
      return &e;
    }
  }
  return nullptr;
}

const MetadataEntry* AdapterMetadata::json(std::string_view file_name,
                                           std::string_view key,
                                           bool root_only) const {
  for (const auto& e : artifact_.metadata) {
    if (e.origin != MetadataEntry::Origin::kJsonAsset) {
      continue;
    }
    const std::string& path = artifact_.manifest.files[e.file_index].path;
    const std::size_t slash = path.rfind('/');
    if (root_only && slash != std::string::npos) {
      continue;
    }
    const std::string_view base =
        slash == std::string::npos ? std::string_view(path)
                                   : std::string_view(path).substr(slash + 1);
    if (base == file_name && e.key.size() == path.size() + 1 + key.size() &&
        e.key.starts_with(path) && e.key[path.size()] == ':' &&
        std::string_view(e.key).substr(path.size() + 1) == key) {
      return &e;
    }
  }
  return nullptr;
}

const MetadataEntry* AdapterMetadata::json_path(std::string_view manifest_path,
                                                std::string_view key) const {
  for (const auto& e : artifact_.metadata) {
    if (e.origin != MetadataEntry::Origin::kJsonAsset) {
      continue;
    }
    const std::string& path = artifact_.manifest.files[e.file_index].path;
    if (path == manifest_path && e.key.size() == path.size() + 1 + key.size() &&
        e.key.starts_with(path) && e.key[path.size()] == ':' &&
        std::string_view(e.key).substr(path.size() + 1) == key) {
      return &e;
    }
  }
  return nullptr;
}

bool AdapterMetadata::is_null(const MetadataEntry* e) {
  return e != nullptr &&
         std::holds_alternative<MetadataValue::Null>(e->value.value);
}

std::optional<std::uint64_t> AdapterMetadata::as_uint(const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  if (const auto* u = std::get_if<std::uint64_t>(&e->value.value)) {
    return *u;
  }
  if (const auto* i = std::get_if<std::int64_t>(&e->value.value)) {
    return *i >= 0 ? std::optional<std::uint64_t>(*i) : std::nullopt;
  }
  return std::nullopt;
}

std::optional<std::int64_t> AdapterMetadata::as_int(const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  if (const auto* i = std::get_if<std::int64_t>(&e->value.value)) {
    return *i;
  }
  if (const auto* u = std::get_if<std::uint64_t>(&e->value.value);
      u != nullptr && *u <= static_cast<std::uint64_t>(INT64_MAX)) {
    return static_cast<std::int64_t>(*u);
  }
  return std::nullopt;
}

std::optional<double> AdapterMetadata::as_double(const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  if (const auto* d = std::get_if<double>(&e->value.value)) {
    return *d;
  }
  if (const auto u = as_uint(e)) {
    return static_cast<double>(*u);
  }
  if (const auto i = as_int(e)) {
    return static_cast<double>(*i);
  }
  return std::nullopt;
}

std::optional<std::string> AdapterMetadata::as_string(const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  if (const auto* s = std::get_if<std::string>(&e->value.value)) {
    return *s;
  }
  return std::nullopt;
}

std::optional<bool> AdapterMetadata::as_bool(const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  if (const auto* b = std::get_if<bool>(&e->value.value)) {
    return *b;
  }
  return std::nullopt;
}

std::optional<std::vector<std::string>> AdapterMetadata::as_string_array(
    const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  const auto* array = std::get_if<MetadataValue::Array>(&e->value.value);
  if (array == nullptr) {
    return std::nullopt;
  }
  std::vector<std::string> out;
  out.reserve(array->size());
  for (const auto& item : *array) {
    const auto* s = std::get_if<std::string>(&item.value);
    if (s == nullptr) {
      return std::nullopt;
    }
    out.push_back(*s);
  }
  return out;
}

std::optional<std::vector<std::uint64_t>> AdapterMetadata::as_uint_array(
    const MetadataEntry* e) {
  if (e == nullptr) {
    return std::nullopt;
  }
  const auto* array = std::get_if<MetadataValue::Array>(&e->value.value);
  if (array == nullptr) {
    return std::nullopt;
  }
  std::vector<std::uint64_t> out;
  out.reserve(array->size());
  for (const auto& item : *array) {
    MetadataEntry wrapper{.key = {},
                          .value = item,
                          .origin = e->origin,
                          .file_index = e->file_index};
    const auto u = as_uint(&wrapper);
    if (!u) {
      return std::nullopt;
    }
    out.push_back(*u);
  }
  return out;
}

std::vector<std::uint32_t> AdapterMetadata::as_token_ids(
    const MetadataEntry* e) {
  std::vector<std::uint32_t> ids;
  if (e == nullptr || is_null(e)) {
    return ids;
  }
  std::set<std::uint32_t> seen;
  const auto push = [&](const MetadataValue& v) {
    MetadataEntry wrapper{.key = {},
                          .value = v,
                          .origin = e->origin,
                          .file_index = e->file_index};
    if (const auto u = as_uint(&wrapper); u && *u <= UINT32_MAX) {
      const auto id = static_cast<std::uint32_t>(*u);
      if (seen.insert(id).second) {
        ids.push_back(id);
      }
    }
  };
  if (const auto* array = std::get_if<MetadataValue::Array>(&e->value.value)) {
    for (const auto& v : *array) {
      push(v);
    }
  } else {
    push(e->value);
  }
  return ids;
}

std::unexpected<Error> adaptation_error(const ArtifactDescription& artifact,
                                        ErrorCode code, std::string detail) {
  return std::unexpected(Error{.stage = Stage::kAdaptation,
                               .code = code,
                               .retryability = Retryability::kPermanent,
                               .artifact = artifact.manifest.id.hex,
                               .file = {},
                               .detail = std::move(detail)});
}

std::string shape_text(std::span<const std::uint64_t> shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      text.append(", ");
    }
    text.append(std::to_string(shape[i]));
  }
  text.push_back(']');
  return text;
}

std::optional<ActivationKind> parse_activation(std::string_view name) {
  if (name == "silu") {
    return ActivationKind::kSilu;
  }
  if (name == "gelu_pytorch_tanh") {
    return ActivationKind::kGeluPytorchTanh;
  }
  if (name == "sigmoid") {
    return ActivationKind::kSigmoid;
  }
  return std::nullopt;
}

std::optional<RopeSpec::ScalingKind> parse_rope_scaling(std::string_view name) {
  if (name.empty() || name == "default" || name == "none") {
    return RopeSpec::ScalingKind::kDefault;
  }
  if (name == "linear") {
    return RopeSpec::ScalingKind::kLinear;
  }
  if (name == "yarn") {
    return RopeSpec::ScalingKind::kYarn;
  }
  if (name == "proportional") {
    return RopeSpec::ScalingKind::kProportional;
  }
  if (name == "mrope") {
    return RopeSpec::ScalingKind::kMultiDimensional;
  }
  return std::nullopt;
}

std::vector<std::uint32_t> collect_tensor_files(
    const TensorSet& tensors, std::span<const std::uint32_t> tensor_indices) {
  std::set<std::uint32_t> unique;
  for (const std::uint32_t idx : tensor_indices) {
    if (idx < tensors.tensors.size()) {
      const std::uint32_t storage = tensors.tensors[idx].storage;
      if (storage < tensors.storages.size()) {
        unique.insert(tensors.storages[storage].file_index);
      }
    }
  }
  return {unique.begin(), unique.end()};
}

std::optional<std::string> match_hf_architecture(
    const AdapterMetadata& m, std::span<const std::string_view> expected) {
  const MetadataEntry* architectures = m.json("config.json", "architectures");
  const auto list = AdapterMetadata::as_string_array(architectures);
  if (!list || list->size() != 1) {
    return std::nullopt;
  }
  for (const std::string_view candidate : expected) {
    if (list->front() == candidate) {
      return list->front();
    }
  }
  return std::nullopt;
}

bool parse_indexed_suffix(std::string_view name, std::string_view prefix,
                          std::uint64_t& index, std::string_view& rest) {
  if (!name.starts_with(prefix)) {
    return false;
  }
  const std::string_view tail = name.substr(prefix.size());
  const std::size_t dot = tail.find('.');
  if (dot == std::string_view::npos || dot == 0) {
    return false;
  }
  const std::string_view digits = tail.substr(0, dot);
  std::uint64_t parsed = 0;
  const auto [ptr, ec] =
      std::from_chars(digits.data(), digits.data() + digits.size(), parsed);
  if (ec != std::errc{} || ptr != digits.data() + digits.size()) {
    return false;
  }
  index = parsed;
  rest = tail.substr(dot + 1);
  return true;
}

std::vector<std::uint32_t> resolve_eos_tokens(
    std::span<const std::pair<const MetadataEntry*, std::string_view>> sources,
    std::vector<ConfigProvenance>& provenance) {
  for (const auto& [entry, label] : sources) {
    auto ids = AdapterMetadata::as_token_ids(entry);
    if (!ids.empty()) {
      provenance.push_back(ConfigProvenance{.parameter = "eos_tokens",
                                            .origin = ConfigOrigin::kExplicit,
                                            .source = std::string(label)});
      return ids;
    }
  }
  return {};
}

Result<GenerationDefaultsSpec> resolve_generation_defaults(
    const ArtifactDescription& artifact, const AdapterMetadata& m,
    std::vector<ConfigProvenance>& provenance) {
  GenerationDefaultsSpec out{};
  if (const MetadataEntry* e = m.json("generation_config.json", "do_sample");
      e != nullptr && !AdapterMetadata::is_null(e)) {
    const auto b = AdapterMetadata::as_bool(e);
    if (!b.has_value()) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "invalid generation_config.json:do_sample");
    }
    out.do_sample = b;
    provenance.push_back(
        ConfigProvenance{.parameter = "generation.do_sample",
                         .origin = ConfigOrigin::kExplicit,
                         .source = "generation_config.json:do_sample"});
  }
  if (const MetadataEntry* e = m.json("generation_config.json", "temperature");
      e != nullptr && !AdapterMetadata::is_null(e)) {
    const auto d = AdapterMetadata::as_double(e);
    if (!d.has_value() || !std::isfinite(*d) || *d < 0.0) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "invalid generation_config.json:temperature");
    }
    out.temperature = static_cast<float>(*d);
    provenance.push_back(
        ConfigProvenance{.parameter = "generation.temperature",
                         .origin = ConfigOrigin::kExplicit,
                         .source = "generation_config.json:temperature"});
  }
  if (const MetadataEntry* e = m.json("generation_config.json", "top_k");
      e != nullptr && !AdapterMetadata::is_null(e)) {
    const auto u = AdapterMetadata::as_uint(e);
    if (!u.has_value() || *u > UINT32_MAX) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "invalid generation_config.json:top_k");
    }
    out.top_k = static_cast<std::uint32_t>(*u);
    provenance.push_back(
        ConfigProvenance{.parameter = "generation.top_k",
                         .origin = ConfigOrigin::kExplicit,
                         .source = "generation_config.json:top_k"});
  }
  if (const MetadataEntry* e = m.json("generation_config.json", "top_p");
      e != nullptr && !AdapterMetadata::is_null(e)) {
    const auto d = AdapterMetadata::as_double(e);
    if (!d.has_value() || !std::isfinite(*d) || !(*d > 0.0 && *d <= 1.0)) {
      return adaptation_error(artifact, ErrorCode::kInconsistent,
                              "invalid generation_config.json:top_p");
    }
    out.top_p = static_cast<float>(*d);
    provenance.push_back(
        ConfigProvenance{.parameter = "generation.top_p",
                         .origin = ConfigOrigin::kExplicit,
                         .source = "generation_config.json:top_p"});
  }
  return out;
}

}  // namespace metallm::models
