metallm_add_embedded_metal_library(
    metallm_kernels
    metallm_kernels_embedded_cpp
    SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/embedding_rmsnorm.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/decoder_residual.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear_bf16.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/cache_memory.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/output_sampling.metal"
    STD metal4.0
    MIN_OS 26.1
    FLAGS -O3 -fno-fast-math
)

target_sources(metallm PRIVATE
    metal_cpp.cpp
    kernel_registry.cpp
    dispatch_program.cpp
    metal_execution.cpp
    metal_batch_executor.cpp
    metal_cache_runtime.cpp
    "${metallm_kernels_embedded_cpp}"
)

add_dependencies(metallm metallm_kernels)
