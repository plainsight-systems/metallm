#ifndef METALLM_SRC_METAL_SEGMENT_BENCHMARK_HPP_
#define METALLM_SRC_METAL_SEGMENT_BENCHMARK_HPP_

#include <memory>

#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/execution.hpp"

namespace metallm::metal::benchmark_internal {

// Explicitly scoped local benchmark entry point for Qwen3 BF16 token embedding
// lookup + layer 0 input RMSNorm on uninstrumented Release builds. Isolated
// from production model admission (`ExecutionRegistry::production()` stays
// empty and `make_metal_execution()` rejects incomplete models).
// Produces private on-device BF16 residual and normalized outputs with zero
// readback, capture, logging, or validation overhead, and propagates real GPU
// completion status.
std::shared_ptr<const runtime::ExecutionImplementation>
make_segment_benchmark_execution(MetalExecutionOptions options = {});

}  // namespace metallm::metal::benchmark_internal

#endif  // METALLM_SRC_METAL_SEGMENT_BENCHMARK_HPP_
