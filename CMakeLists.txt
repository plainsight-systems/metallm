cmake_minimum_required(VERSION 3.25)

# Baseline is configurable; validate older OS versions before promising support.
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Supported host architecture")
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum deployment target")
project(metallm VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "metallm currently targets macOS arm64")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(METALLM_SANITIZERS "Enable host AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(METALLM_DIAGNOSTICS "Enable local diagnostic allocation counting (excluded from Release)" OFF)
option(METALLM_INTEGRATION_TESTS "Build local toolchain and integration checks" ON)
option(METALLM_GPU_TESTS "Register tests that require a working Metal device" OFF)

include(cmake/Dependencies.cmake)
include(cmake/CompilerWarnings.cmake)

add_library(metallm STATIC)
add_library(metallm::metallm ALIAS metallm)
target_include_directories(metallm
    PUBLIC "${PROJECT_SOURCE_DIR}/include"
    PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(metallm PUBLIC metal_cpp PRIVATE metallm_build_options)
target_compile_features(metallm PUBLIC cxx_std_23)
if(METALLM_DIAGNOSTICS)
    target_compile_definitions(metallm PUBLIC METALLM_DIAGNOSTICS=1)
endif()
add_subdirectory(src)

if(METALLM_DIAGNOSTICS)
    add_subdirectory(tools/alloc_diag)
    add_subdirectory(tools/metal_segment_diag)
endif()

option(METALLM_BENCHMARKS "Build local uninstrumented benchmark executables" ON)
if(METALLM_BENCHMARKS AND NOT METALLM_DIAGNOSTICS AND NOT METALLM_SANITIZERS)
    add_subdirectory(benchmarks/kernels)
endif()

option(METALLM_APPS "Build the command-line application" ON)
if(METALLM_APPS)
    add_subdirectory(apps/cli)
endif()

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
