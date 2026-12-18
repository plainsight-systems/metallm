# C++

Use C++23, explicit ownership, RAII, and narrow interfaces. Keep Metal details
inside the native implementation where practical. Define metal-cpp implementation
macros in src/metal/metal_cpp.cpp only. Do not use global compiler flags that
silently restrict binaries to the developer's CPU (for example, -march=native).

Use the project's CMake targets and Google-based clang-format configuration.
Enable clang-tidy's `google-*` checks alongside the configured bug detection and
performance checks. Use the repository's LLVM 22 tooling for consistent output.
Formatting uses the unmodified Google preset (two-space indentation and an
80-column limit). The automated checks cover only part of the Google C++ Style
Guide: https://google.github.io/styleguide/cppguide.html.

Use [the verification levels](testing.md#verification-levels) for local checks.
Include native tools in formatting and static analysis. When adding conditional
code, ensure clang-tidy sees the enabled branch with the correct compilation
database. Check shared code once across the selected host presets.

Keep dependencies pinned and small. Express ownership, failure semantics, and
invariants in public headers before implementing a substantial change. Choose
abstractions for the actual model path. Consult both configured C++ MCP corpora
for substantive changes and use only guidance relevant to the work.
