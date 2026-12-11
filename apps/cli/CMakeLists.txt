add_executable(metallm_cli main.cpp)
set_target_properties(metallm_cli PROPERTIES OUTPUT_NAME metallm)
target_link_libraries(metallm_cli PRIVATE metallm::metallm metallm_build_options)
# Development builds default the model store to the repository's ignored
# models/ directory; release builds require --model-dir.
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_definitions(metallm_cli PRIVATE
        METALLM_DEV_MODEL_DIR="${PROJECT_SOURCE_DIR}/models")
endif()
