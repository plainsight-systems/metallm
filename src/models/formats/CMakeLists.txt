target_sources(metallm PRIVATE
    common.cpp
    discover.cpp
    format_paths.cpp
    index.cpp
    index_codec.cpp
    inspect.cpp)
add_subdirectory(gguf)
add_subdirectory(safetensors)
add_subdirectory(pytorch)
add_subdirectory(onnx)
add_subdirectory(coreml)
