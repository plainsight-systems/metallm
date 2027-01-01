#ifndef METALLM_SRC_RUNTIME_PREPARATION_PREPARED_INTERNAL_HPP_
#define METALLM_SRC_RUNTIME_PREPARATION_PREPARED_INTERNAL_HPP_

#include <Metal/Metal.hpp>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "metallm/runtime/preparation.hpp"

namespace metallm::runtime {

// Owns everything a prepared model's device buffers depend on. Members are
// destroyed in reverse order: buffers are released before the mappings,
// artifact lease, and steady reservation that back them.
struct PreparedModel::State {
  State(models::ResolvedModel resolved, const LoadPlan& load_plan,
        Reservation held, models::ArtifactHandle artifact_lease)
      : model(std::move(resolved)),
        plan(load_plan),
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
  std::vector<PreparedScratchArena> scratch_arenas;
  std::vector<PreparedStateOwnerRange> state_owner_ranges;
  std::vector<PreparedCachePlane> cache_planes;
  PreparedCacheTransferResources cache_transfer_resources;
  PreparedRetainedLogitsPool retained_logits_pool;
  std::vector<std::shared_ptr<const PreparedProgramAsset>> bound_programs;
  std::uint32_t state_pool_buffer_count = 0;
  std::uint64_t state_pool_bytes = 0;
  std::vector<MTL::Buffer*> buffers;  // Retained; released on destruction.

  // Tracks exclusive active InferenceEngine binding so host pools and reserved
  // session capacity are never duplicated against one PreparedModel.
  mutable std::atomic<bool> engine_bound{false};

  // Tracks in-flight asynchronous consumers (e.g. GPU/ANE work) so unload,
  // cancellation, and reconfiguration can drain active work before recycling.
  mutable std::atomic<std::uint64_t> active_uses{0};
  mutable std::mutex drain_mutex;
  mutable std::condition_variable drain_cv;

  // Opaque coherent mutable execution state shared across Metal executors and
  // runners bound to this PreparedModel (initialized lazily under
  // `metal_execution_mutex`, destroyed with `PreparedModel::State`).
  mutable std::mutex metal_execution_mutex;
  mutable std::shared_ptr<void> metal_execution_state;

  ~State() {
    for (MTL::Buffer* buffer : buffers) {
      buffer->release();
    }
  }
};

namespace preparation_internal {

struct PreparedModelAccess {
  static const PreparedModel::State& state(
      const PreparedModel& model) noexcept {
    return *model.state_;
  }
};

}  // namespace preparation_internal

}  // namespace metallm::runtime

#endif  // METALLM_SRC_RUNTIME_PREPARATION_PREPARED_INTERNAL_HPP_
