include("${PROJECT_SOURCE_DIR}/cmake/Metal.cmake")

# Each area lists its own sources with target_sources(metallm PRIVATE ...).
add_subdirectory(metal)
add_subdirectory(core)
add_subdirectory(models/store)
add_subdirectory(models/formats)
add_subdirectory(models/acquisition)
add_subdirectory(models/adapters)
add_subdirectory(models/catalog)
add_subdirectory(tokenizer)
add_subdirectory(runtime)
add_subdirectory(inference)

target_link_libraries(metallm PRIVATE "-framework CoreML")

# Objective-C++ boundary files use automatic reference counting.
get_target_property(metallm_sources metallm SOURCES)
foreach(source IN LISTS metallm_sources)
    if(source MATCHES "\\.mm$")
        set_source_files_properties("${source}" TARGET_DIRECTORY metallm
            PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    endif()
endforeach()
