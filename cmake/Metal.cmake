include_guard(GLOBAL)

find_program(METALLM_XCRUN xcrun)
set(_metallm_has_metal FALSE)
if(METALLM_XCRUN)
    execute_process(COMMAND "${METALLM_XCRUN}" --no-cache --sdk macosx --find metal
        RESULT_VARIABLE metal_status OUTPUT_QUIET ERROR_QUIET)
    if(metal_status EQUAL 0)
        set(_metallm_has_metal TRUE)
    endif()
endif()
set(METALLM_HAS_METAL_COMPILER "${_metallm_has_metal}" CACHE INTERNAL
    "Whether the Xcode Metal shader compiler is available")

if(NOT METALLM_HAS_METAL_COMPILER AND (METALLM_INTEGRATION_TESTS OR METALLM_GPU_TESTS))
    message(FATAL_ERROR "Metal compiler missing. Install the Xcode Metal toolchain (xcodebuild -downloadComponent MetalToolchain).")
endif()

# Compiles one or more .metal sources into a .metallib.
# Preserves the 2-argument signature `metallm_add_metal_library(target source)`
# while supporting additional sources and optional `STD` / `MIN_OS` overrides:
#   metallm_add_metal_library(target source1 [source2 ...] [STD metal4.0] [MIN_OS 26.1])
function(metallm_add_metal_library target)
    if(NOT METALLM_HAS_METAL_COMPILER)
        message(FATAL_ERROR "metallm_add_metal_library(${target}) requires the Xcode Metal toolchain")
    endif()
    set(options)
    set(oneValueArgs STD MIN_OS)
    set(multiValueArgs SOURCES FLAGS)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(all_sources ${ARG_SOURCES} ${ARG_UNPARSED_ARGUMENTS})
    if(NOT all_sources)
        message(FATAL_ERROR "metallm_add_metal_library(${target}) requires at least one .metal source")
    endif()
    if(NOT ARG_STD)
        set(ARG_STD "metal4.0")
    endif()
    if(NOT ARG_MIN_OS)
        set(ARG_MIN_OS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()

    set(airs)
    set(idx 0)
    foreach(source IN LISTS all_sources)
        get_filename_component(stem "${source}" NAME_WE)
        set(air "${CMAKE_CURRENT_BINARY_DIR}/${target}_${idx}_${stem}.air")
        add_custom_command(OUTPUT "${air}"
            COMMAND "${METALLM_XCRUN}" --no-cache --sdk macosx metal
                "-std=${ARG_STD}"
                "-mmacosx-version-min=${ARG_MIN_OS}"
                ${ARG_FLAGS}
                -c "${source}" -o "${air}"
            DEPENDS "${source}" VERBATIM)
        list(APPEND airs "${air}")
        math(EXPR idx "${idx} + 1")
    endforeach()

    set(library "${CMAKE_CURRENT_BINARY_DIR}/${target}.metallib")
    add_custom_command(OUTPUT "${library}"
        COMMAND "${METALLM_XCRUN}" --no-cache --sdk macosx metallib ${airs} -o "${library}"
        DEPENDS ${airs} VERBATIM)
    add_custom_target(${target} ALL DEPENDS "${library}")
    set(${target}_PATH "${library}" PARENT_SCOPE)
endfunction()

# Compiles .metal sources into a bundled .metallib and generates a C++ file
# embedding its bytes so executables work outside the build directory without
# invoking Xcode tools at runtime. When the Metal compiler is unavailable on a
# host-only CI runner (METALLM_HAS_METAL_COMPILER=FALSE), emits an empty stub.
function(metallm_add_embedded_metal_library target out_cpp_var)
    set(options)
    set(oneValueArgs STD MIN_OS)
    set(multiValueArgs SOURCES FLAGS)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(gen_cpp "${CMAKE_CURRENT_BINARY_DIR}/${target}_embedded.cpp")
    set(embed_script "${PROJECT_SOURCE_DIR}/cmake/EmbedBinary.cmake")

    if(METALLM_HAS_METAL_COMPILER)
        metallm_add_metal_library(${target}_lib
            SOURCES ${ARG_SOURCES}
            STD "${ARG_STD}"
            MIN_OS "${ARG_MIN_OS}"
            FLAGS ${ARG_FLAGS})
        set(lib_path "${${target}_lib_PATH}")
        add_custom_command(OUTPUT "${gen_cpp}"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT_FILE=${lib_path}"
                "-DOUTPUT_FILE=${gen_cpp}"
                -P "${embed_script}"
            DEPENDS "${lib_path}" "${embed_script}" VERBATIM)
        add_custom_target(${target} DEPENDS "${gen_cpp}" "${lib_path}")
        set(${target}_PATH "${lib_path}" PARENT_SCOPE)
    else()
        add_custom_command(OUTPUT "${gen_cpp}"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT_FILE="
                "-DOUTPUT_FILE=${gen_cpp}"
                -P "${embed_script}"
            DEPENDS "${embed_script}" VERBATIM)
        add_custom_target(${target} DEPENDS "${gen_cpp}")
        set(${target}_PATH "" PARENT_SCOPE)
    endif()
    set(${out_cpp_var} "${gen_cpp}" PARENT_SCOPE)
endfunction()
