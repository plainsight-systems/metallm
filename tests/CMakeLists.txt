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
# The single acquisition integration probe (host only).
add_executable(metallm_acquisition_probe integration/acquisition_probe_test.cpp)
target_link_libraries(metallm_acquisition_probe PRIVATE
    metallm::metallm metallm_build_options GTest::gtest_main)
target_include_directories(metallm_acquisition_probe PRIVATE
    "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/tests")
gtest_discover_tests(metallm_acquisition_probe
    PROPERTIES LABELS integration TIMEOUT 60
    DISCOVERY_TIMEOUT 30)

if(METALLM_GPU_TESTS)
    add_test(NAME toolchain.gpu COMMAND metallm_toolchain "${metallm_smoke_PATH}")
    set_tests_properties(toolchain.gpu PROPERTIES LABELS "integration;gpu;toolchain" TIMEOUT 30)

    # Preparation on the real Metal device with the test-only execution
    # implementation.
    add_executable(metallm_preparation_gpu_tests integration/preparation_gpu_test.cpp)
    target_link_libraries(metallm_preparation_gpu_tests PRIVATE
        metallm::metallm metallm_build_options GTest::gtest_main)
    target_include_directories(metallm_preparation_gpu_tests PRIVATE
        "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/tests")
    gtest_discover_tests(metallm_preparation_gpu_tests
        PROPERTIES LABELS gpu TIMEOUT 30
        DISCOVERY_TIMEOUT 30)

    # Common cache memory layout GPU + Core ML MLMultiArray device verification.
    add_executable(metallm_cache_memory_gpu_tests integration/cache_memory_gpu_test.mm)
    target_link_libraries(metallm_cache_memory_gpu_tests PRIVATE
        metallm::metallm metallm_build_options GTest::gtest_main
        "-framework CoreML" "-framework Foundation")
    target_include_directories(metallm_cache_memory_gpu_tests PRIVATE
        "${PROJECT_SOURCE_DIR}/tests")
    set_source_files_properties(integration/cache_memory_gpu_test.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc")
    gtest_discover_tests(metallm_cache_memory_gpu_tests
        PROPERTIES LABELS gpu TIMEOUT 60
        DISCOVERY_TIMEOUT 30)

    # Metal 4 attention GPU contract tests.
    add_executable(metallm_attention_gpu_tests integration/attention_gpu_test.cpp)
    target_link_libraries(metallm_attention_gpu_tests PRIVATE
        metallm::metallm metallm_build_options GTest::gtest_main)
    target_include_directories(metallm_attention_gpu_tests PRIVATE
        "${PROJECT_SOURCE_DIR}/tests")
    gtest_discover_tests(metallm_attention_gpu_tests
        PROPERTIES LABELS gpu TIMEOUT 60
        DISCOVERY_TIMEOUT 30)

    # Metal 4 dense decoder stack GPU contract tests.
    add_executable(metallm_decoder_gpu_tests integration/decoder_gpu_test.cpp)
    target_link_libraries(metallm_decoder_gpu_tests PRIVATE
        metallm::metallm metallm_build_options GTest::gtest_main)
    target_include_directories(metallm_decoder_gpu_tests PRIVATE
        "${PROJECT_SOURCE_DIR}/tests")
    gtest_discover_tests(metallm_decoder_gpu_tests
        PROPERTIES LABELS gpu TIMEOUT 90
        DISCOVERY_TIMEOUT 30)

    # Metal 4 full-model output head & GPU sampling contract tests.
    add_executable(metallm_output_sampling_gpu_tests
        integration/output_sampling_gpu_test.cpp)
    target_link_libraries(metallm_output_sampling_gpu_tests PRIVATE
        metallm::metallm metallm_build_options GTest::gtest_main)
    target_include_directories(metallm_output_sampling_gpu_tests PRIVATE
        "${PROJECT_SOURCE_DIR}/tests")
    gtest_discover_tests(metallm_output_sampling_gpu_tests
        PROPERTIES LABELS gpu TIMEOUT 120
        DISCOVERY_TIMEOUT 30)
endif()
