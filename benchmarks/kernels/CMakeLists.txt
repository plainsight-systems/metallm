# Uninstrumented local benchmark for the Metal 4 Qwen3-0.6B BF16 embedding
# lookup through layer 0 input RMSNorm segment.
# Excluded from METALLM_DIAGNOSTICS, METALLM_SANITIZERS, and ci-unit.

add_executable(metallm_metal_segment_bench metal_segment_bench_main.cpp)
target_link_libraries(metallm_metal_segment_bench PRIVATE
    metallm::metallm
    metallm_build_options
    "-framework Foundation"
    "-framework Metal"
    "-framework CoreFoundation"
    "-framework Security"
)
target_include_directories(metallm_metal_segment_bench PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
)
target_compile_definitions(metallm_metal_segment_bench PRIVATE
    METALLM_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    METALLM_BENCH_CXX_FLAGS="${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}"
)
