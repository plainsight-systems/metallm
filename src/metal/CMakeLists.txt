metallm_add_embedded_metal_library(
    metallm_kernels
    metallm_kernels_embedded_cpp
    SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/embedding_rmsnorm.metal"
    STD metal4.0
    MIN_OS 26.0
)

target_sources(metallm PRIVATE
    metal_cpp.cpp
    kernel_registry.cpp
    dispatch_program.cpp
    metal_execution.cpp
    metal_batch_executor.cpp
    "${metallm_kernels_embedded_cpp}"
)

add_dependencies(metallm metallm_kernels)
