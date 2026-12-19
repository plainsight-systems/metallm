# Add unit-test executables as dependencies of this target and label their
# add_test entries "unit". CI builds this target and selects that label only.
add_custom_target(metallm_unit_tests)

include(GoogleTest)

# metallm_add_unit_test(<name> <sources>...): one GoogleTest executable whose
# tests are registered with the "unit" label.
function(metallm_add_unit_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE
        "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/tests")
    target_link_libraries(${name} PRIVATE
        metallm::metallm metallm_build_options GTest::gtest_main)
    target_compile_definitions(${name} PRIVATE
        METALLM_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
    gtest_discover_tests(${name} PROPERTIES LABELS unit TIMEOUT 30 DISCOVERY_TIMEOUT 30)
    add_dependencies(metallm_unit_tests ${name})
endfunction()

add_subdirectory(core)
add_subdirectory(store)
add_subdirectory(formats)
add_subdirectory(acquisition)
add_subdirectory(adapters)
add_subdirectory(runtime)
add_subdirectory(catalog)
add_subdirectory(tokenizer)
add_subdirectory(inference)
