find_program(METALLM_XCRUN xcrun REQUIRED)
execute_process(COMMAND "${METALLM_XCRUN}" --sdk macosx --find metal
    RESULT_VARIABLE metal_status OUTPUT_QUIET ERROR_QUIET)
if(NOT metal_status EQUAL 0)
    message(FATAL_ERROR "Metal compiler missing. Install the Xcode Metal toolchain (xcodebuild -downloadComponent MetalToolchain).")
endif()

# One source per library for the initial scaffold; extend when real kernels land.
function(metallm_add_metal_library target source)
    set(air "${CMAKE_CURRENT_BINARY_DIR}/${target}.air")
    set(library "${CMAKE_CURRENT_BINARY_DIR}/${target}.metallib")
    add_custom_command(OUTPUT "${air}"
        COMMAND "${METALLM_XCRUN}" --sdk macosx metal -std=metal3.0
            "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}"
            -c "${source}" -o "${air}"
        DEPENDS "${source}" VERBATIM)
    add_custom_command(OUTPUT "${library}"
        COMMAND "${METALLM_XCRUN}" --sdk macosx metallib "${air}" -o "${library}"
        DEPENDS "${air}" VERBATIM)
    add_custom_target(${target} ALL DEPENDS "${library}")
    set(${target}_PATH "${library}" PARENT_SCOPE)
endfunction()
