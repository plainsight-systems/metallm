#ifndef METALLM_SRC_RUNTIME_PREPARATION_PREPARED_INTERNAL_HPP_
#define METALLM_SRC_RUNTIME_PREPARATION_PREPARED_INTERNAL_HPP_

#include <Metal/Metal.hpp>
#include <utility>
#include <vector>

#include "metallm/runtime/preparation.hpp"

namespace metallm::runtime {

// Owns everything a prepared model's device buffers depend on. Members are
// destroyed in reverse order: buffers are released before the mappings and
// lease that back them.
struct PreparedModel::State {
  State(models::ResolvedModel resolved, LoadPlan load_plan, Reservation held,
        models::ArtifactHandle artifact_lease)
      : model(std::move(resolved)),
        plan(std::move(load_plan)),
        reservation(std::move(held)),
        lease(std::move(artifact_lease)) {}
  State(const State&) = delete;
  State& operator=(const State&) = delete;

  models::ResolvedModel model;
  LoadPlan plan;
  Reservation reservation;
  models::ArtifactHandle lease;  // Deletion waits for the prepared model.
  std::vector<models::FileMapping> mappings;  // Back no-copy buffers.
  std::vector<PreparedWeight> weights;
  std::vector<MTL::Buffer*> buffers;  // Retained; released on destruction.

  ~State() {
    for (MTL::Buffer* buffer : buffers) {
      buffer->release();
    }
  }
};

}  // namespace metallm::runtime

#endif  // METALLM_SRC_RUNTIME_PREPARATION_PREPARED_INTERNAL_HPP_
