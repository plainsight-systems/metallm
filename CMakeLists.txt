cmake_minimum_required(VERSION 3.25)

# Baseline is configurable; validate older OS versions before promising support.
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Supported host architecture")
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum deployment target")
project(metallm VERSION 0.1.0 LANGUAGES CXX)

if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "metallm currently targets macOS arm64")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(METALLM_SANITIZERS "Enable host AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(METALLM_INTEGRATION_TESTS "Build local toolchain and integration checks" ON)
option(METALLM_GPU_TESTS "Register tests that require a working Metal device" OFF)

include(cmake/Dependencies.cmake)
include(cmake/CompilerWarnings.cmake)

add_library(metallm STATIC src/metal/metal_cpp.cpp)
add_library(metallm::metallm ALIAS metallm)
target_include_directories(metallm PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(metallm PUBLIC metal_cpp PRIVATE metallm_build_options)
target_compile_features(metallm PUBLIC cxx_std_23)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
