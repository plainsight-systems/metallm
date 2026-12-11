# A separate sanitizer compiler avoids the old AppleClang runtime's startup
# deadlock on recent macOS releases. Normal builds continue to use AppleClang.
find_program(METALLM_BREW brew REQUIRED)
execute_process(COMMAND "${METALLM_BREW}" --prefix llvm@22
    OUTPUT_VARIABLE METALLM_LLVM_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT EXISTS "${METALLM_LLVM_PREFIX}/bin/clang++")
    message(FATAL_ERROR "LLVM 22 is required for sanitizer builds. Run scripts/bootstrap.sh.")
endif()
set(CMAKE_CXX_COMPILER "${METALLM_LLVM_PREFIX}/bin/clang++" CACHE FILEPATH "Sanitizer compiler")
set(CMAKE_OBJCXX_COMPILER "${METALLM_LLVM_PREFIX}/bin/clang++" CACHE FILEPATH "Sanitizer Objective-C++ compiler")
