# Local steady-state allocation diagnostic harness.
# Built ONLY when METALLM_DIAGNOSTICS=ON (diagnostic preset); never registered
# with CTest and excluded from Release, Debug, Sanitize, and CI builds.

add_library(metallm_alloc_interpose SHARED alloc_interpose.cpp)
target_link_options(metallm_alloc_interpose PRIVATE -undefined dynamic_lookup)
target_compile_features(metallm_alloc_interpose PRIVATE cxx_std_23)

add_executable(metallm_alloc_diag alloc_diag_main.cpp)
target_link_libraries(metallm_alloc_diag PRIVATE
    metallm::metallm
    metallm_build_options
    "-framework Foundation"
    "-framework Metal"
    "-framework CoreFoundation"
    "-framework Security"
)
target_include_directories(metallm_alloc_diag PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/tests"
)

add_custom_target(run_alloc_diag
    COMMAND "${CMAKE_COMMAND}" -E env
        "DYLD_INSERT_LIBRARIES=$<TARGET_FILE:metallm_alloc_interpose>"
        "$<TARGET_FILE:metallm_alloc_diag>"
        --fixtures-root "${PROJECT_SOURCE_DIR}/research-raw"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    DEPENDS metallm_alloc_interpose metallm_alloc_diag
    USES_TERMINAL
    COMMENT "Running local steady-state allocation diagnostics"
)
