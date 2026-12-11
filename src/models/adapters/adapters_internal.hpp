#ifndef METALLM_SRC_MODELS_ADAPTERS_ADAPTERS_INTERNAL_HPP_
#define METALLM_SRC_MODELS_ADAPTERS_ADAPTERS_INTERNAL_HPP_

#include <memory>

#include "metallm/models/adapter.hpp"

namespace metallm::models {

std::shared_ptr<const ModelAdapter> make_qwen3_adapter();

}  // namespace metallm::models

#endif  // METALLM_SRC_MODELS_ADAPTERS_ADAPTERS_INTERNAL_HPP_
