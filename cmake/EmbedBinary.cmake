# Generates a C++ translation unit embedding a compiled Metal library's raw
# bytes into metallm::metal::detail::embedded_metallib_bytes().
# Kept dependency-free (pure CMake script) so host builds need no extra tools.

if(NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "EmbedBinary.cmake requires -DOUTPUT_FILE=...")
endif()

if(DEFINED INPUT_FILE AND NOT "${INPUT_FILE}" STREQUAL "")
    file(READ "${INPUT_FILE}" hex_data HEX)
    string(LENGTH "${hex_data}" hex_len)
    math(EXPR byte_len "${hex_len} / 2")
else()
    set(hex_data "")
    set(byte_len 0)
endif()

set(out "#include <cstddef>\n#include <cstdint>\n#include <span>\n\nnamespace metallm::metal::detail {\n\n")
if(byte_len GREATER 0)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1, " c_bytes "${hex_data}")
    string(APPEND out "alignas(16) constexpr std::uint8_t kEmbeddedMetallibBytes[${byte_len}] = {\n${c_bytes}\n};\n\n")
    string(APPEND out "std::span<const std::byte> embedded_metallib_bytes() noexcept {\n")
    string(APPEND out "  return std::as_bytes(std::span<const std::uint8_t>(kEmbeddedMetallibBytes));\n")
    string(APPEND out "}\n")
else()
    string(APPEND out "std::span<const std::byte> embedded_metallib_bytes() noexcept {\n")
    string(APPEND out "  return {};\n")
    string(APPEND out "}\n")
endif()
string(APPEND out "\n}  // namespace metallm::metal::detail\n")

file(WRITE "${OUTPUT_FILE}" "${out}")
