add_subdirectory(unit)

if(NOT METALLM_INTEGRATION_TESTS)
    return()
endif()

include("${PROJECT_SOURCE_DIR}/cmake/Metal.cmake")
add_executable(metallm_toolchain integration/toolchain.cpp)
target_link_libraries(metallm_toolchain PRIVATE metallm::metallm metallm_build_options)
add_test(NAME toolchain.host COMMAND metallm_toolchain)
set_tests_properties(toolchain.host PROPERTIES LABELS "integration;host;toolchain" TIMEOUT 15)

metallm_add_metal_library(metallm_smoke "${CMAKE_CURRENT_SOURCE_DIR}/integration/smoke.metal")
add_dependencies(metallm_toolchain metallm_smoke)
if(METALLM_GPU_TESTS)
    add_test(NAME toolchain.gpu COMMAND metallm_toolchain "${metallm_smoke_PATH}")
    set_tests_properties(toolchain.gpu PROPERTIES LABELS "integration;gpu;toolchain" TIMEOUT 30)
endif()
