add_library(metallm_build_options INTERFACE)
target_compile_options(metallm_build_options INTERFACE
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror)
if(METALLM_SANITIZERS)
    target_compile_options(metallm_build_options INTERFACE
        -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(metallm_build_options INTERFACE -fsanitize=address,undefined)
endif()
