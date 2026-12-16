#ifndef METALLM_SRC_MODELS_ADAPTERS_COMPONENT_CLASSIFIER_HPP_
#define METALLM_SRC_MODELS_ADAPTERS_COMPONENT_CLASSIFIER_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "core/json.hpp"
#include "metallm/core/error.hpp"
#include "metallm/models/adapter.hpp"

namespace metallm::models::components {

enum class Family : std::uint8_t {
  kUnknown,
  kQwen4Moe,
  kGemma4,
};

// Bounded optional-component metadata extracted from a package's config.json.
struct FamilyConfig {
  Family family = Family::kUnknown;
  // Qwen4: vision_config.depth.
  std::optional<std::uint64_t> qwen4_vision_depth;
  // Qwen4: text_config.mtp_num_hidden_layers (or root fallback).
  std::uint64_t qwen4_mtp_layers = 0;
  // Gemma 4: vision_config.num_hidden_layers.
  std::optional<std::uint64_t> gemma4_vision_layers;
};

// Parses model family and optional-component layer bounds from a config.json
// object. Shared by acquisition discovery, shard reconciliation and adapters.
FamilyConfig parse_family_config_json(const internal::JsonValue& root);

// Exact positive predicates for known optional-component tensors. Each returns
// true only when `name` matches an explicitly recognized tensor name and its
// layer/block index lies strictly within the configured component bounds.
bool is_known_qwen4_visual_tensor(std::string_view name,
                                  std::optional<std::uint64_t> vision_depth);
bool is_known_qwen4_mtp_tensor(std::string_view name, std::uint64_t mtp_layers);
bool is_known_gemma4_vision_tower_tensor(
    std::string_view name, std::optional<std::uint64_t> vision_layers);
bool is_known_gemma4_embed_vision_tensor(
    std::string_view name, std::optional<std::uint64_t> vision_layers);

// Positive classification of optional-component tensors for `config`. Returns
// std::nullopt for required tensors, unknown names (even under recognized
// prefixes) and out-of-bounds block/layer indices.
std::optional<ComponentKind> classify_optional_tensor(
    const FamilyConfig& config, std::string_view name);

// True iff `name` is positively classified as a known optional-component tensor
// that is NOT selected by `selection`.
bool is_omittable_optional_tensor(const FamilyConfig& config,
                                  const ModelSelection& selection,
                                  std::string_view name);

// Canonical `#components=...` suffix encoding and parsing shared between
// acquisition discovery and shard-index reconciliation.
std::string format_selection_suffix(const ModelSelection& selection);
Result<std::optional<ModelSelection>> parse_selection_suffix(
    std::string_view selection, Stage stage);

}  // namespace metallm::models::components

#endif  // METALLM_SRC_MODELS_ADAPTERS_COMPONENT_CLASSIFIER_HPP_
