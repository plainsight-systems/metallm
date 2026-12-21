# Local diagnostic runner for the Metal 4 Qwen3-0.6B embedding + layer 0
# input RMSNorm segment and steady-state Metal 4 allocation probe.
# Built ONLY when METALLM_DIAGNOSTICS=ON (diagnostic preset); excluded from
# Release, Debug, Sanitize, and CI builds.

add_executable(metallm_metal_segment_diag metal_segment_diag_main.cpp)
target_link_libraries(metallm_metal_segment_diag PRIVATE
    metallm::metallm
    metallm_build_options
    "-framework Foundation"
    "-framework Metal"
    "-framework CoreFoundation"
    "-framework Security"
)
target_include_directories(metallm_metal_segment_diag PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
)
