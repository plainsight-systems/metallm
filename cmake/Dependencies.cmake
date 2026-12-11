include(FetchContent)
# Apple's macOS 26 / iOS 26 release, compatible with the selected Xcode 26 SDK.
FetchContent_Declare(metal_cpp_source
    URL https://codeload.github.com/apple/metal-cpp/tar.gz/f567ed836e4cbb85788c42115a2682bbe68097ee
    URL_HASH SHA256=c3d867f795340934ce3d61b06f84bd019528102fb8ea45e0f193d6ae24912e62
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(metal_cpp_source)
add_library(metal_cpp INTERFACE)
target_include_directories(metal_cpp SYSTEM INTERFACE "${metal_cpp_source_SOURCE_DIR}")
find_library(METALLM_METAL_FRAMEWORK Metal REQUIRED)
find_library(METALLM_FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(METALLM_COREML_FRAMEWORK CoreML REQUIRED)
# Link SDK frameworks by name. A full framework path makes CMake add -F for the
# SDK framework directory, which a non-Apple clang then treats as user headers
# (warnings in SDK headers break -Werror in Objective-C++ sources).
target_link_libraries(metal_cpp INTERFACE "-framework Metal" "-framework Foundation")

if(BUILD_TESTING)
    # GoogleTest v1.18.0.
    FetchContent_Declare(googletest
        URL https://codeload.github.com/google/googletest/tar.gz/063de7e9578f82b369302001269680b4b1553359
        URL_HASH SHA256=623fe05d283020f37a579a8985ba338091ac7229da62b5591ff40acdf05b95e2
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SYSTEM
    )
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()
