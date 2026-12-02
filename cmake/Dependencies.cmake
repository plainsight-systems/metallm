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
target_link_libraries(metal_cpp INTERFACE
    "${METALLM_METAL_FRAMEWORK}" "${METALLM_FOUNDATION_FRAMEWORK}")
