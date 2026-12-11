# Development

## Requirements

Use an Apple silicon Mac, Xcode 26 or newer with its macOS SDK and Metal compiler,
Homebrew, CMake >= 3.25, Ninja, LLVM 22 tooling, and Python >= 3.11. The build uses
Apple Clang/libc++ for normal builds and Homebrew LLVM 22 for sanitizer builds
and analysis/editor tools.
Run ./scripts/bootstrap.sh to install missing Homebrew tools and check Xcode.
If Metal is missing, run `xcodebuild -downloadComponent MetalToolchain`.

## Commands

Formatting follows clang-format's unmodified `Google` preset, including two-space
indentation and an 80-column limit. clang-tidy enables `google-*` plus the existing
compiler/analyzer, bug detection, performance, and selected modernization checks.
Warnings remain errors. These tools automate part of the
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html);
they are not an exhaustive style-guide compliance check.

Use LLVM 22 clang-format (from `brew --prefix llvm@22`) when formatting C++ and
Metal source. `./scripts/check.sh` selects that toolchain automatically.

```sh
./scripts/doctor.sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
./scripts/check.sh debug
./scripts/check.sh release
./scripts/check.sh sanitize
ctest --preset gpu-debug
./scripts/check-mcp.sh
```

check.sh runs formatting checks, config validation, configure/build, clang-tidy,
and host tests. GPU tests are explicitly selected: the gpu-debug preset requires
an actual Metal device and fails if none is available. It verifies compilation,
.metallib loading, dispatch, and shared-buffer readback using a sentinel kernel.
This is a toolchain smoke test. Inference comparisons use an external oracle;
see [oracle checks](../../tests/oracle/README.md).

The debug build registers the GPU test, but its ordinary test preset excludes it.
Release and sanitizer test presets select host tests only. Sanitizers
instrument host code, not GPU kernels. For GPU debugging use Xcode's Metal API
and shader validation facilities; keep validation out of performance runs.

Normal presets select /usr/bin/clang++ explicitly so a Homebrew clang++ earlier on PATH
does not silently replace Apple Clang. Shared defaults are arm64, C++23, macOS
15.0 deployment target, and Metal language 3.0. Use ignored CMakeUserPresets.json
for local variants.

clangd uses build/debug/compile_commands.json through .clangd. Use the LLVM
clangd from `brew --prefix llvm@22` in your editor. clang-tidy uses the same database
and receives the selected SDK's system include path when run by check.sh.

## Command-line application

The `metallm` executable (build/<preset>/apps/cli/metallm) acquires, imports,
lists, inspects, plans and deletes artifacts in a model store. Debug builds
default `--model-dir` to the repository's ignored `models/`; release builds
require it. `metallm` without arguments prints the commands. The Hugging Face
token comes from `--hf-token-file` or the `HF_TOKEN` variable of that command;
the library itself never reads the environment.

## VS Code

Open the repository folder in VS Code. Install the extensions recommended by
`.vscode/extensions.json`. Choose the debug configure preset if CMake Tools asks.
Run the default build task with Cmd+Shift+B to configure/build and generate
`build/debug/compile_commands.json`.

- C++ completion, navigation, diagnostics, and format-on-save use LLVM 22 clangd.
  It reads .clangd, .clang-tidy, and the Google .clang-format configuration.
  The editor uses debug compile flags, including when another build preset is
  selected. Build-time checks still use that selected preset's flags.
- The Microsoft C/C++ extension's overlapping IntelliSense, formatting, and
  clang-tidy features are disabled for this workspace only.
- Tasks include build, host tests, GPU tests, all debug checks, and formatting.
  Run `metallm: format sources` to format C++ and Metal sources with LLVM 22.
- .metal files use Metal syntax highlighting. Apple compilation produces their
  diagnostics through the build task. They are not sent to the host C++ language
  server; Metal format-on-save is disabled. Use the formatting task instead.
- F5 launches either host or Metal toolchain smoke under CodeLLDB and builds
  first.

scripts/editor/ wrappers resolve Homebrew tools for GUI launches without depending
on the interactive shell's PATH or a username-specific absolute path. Workspace
trust remains controlled by VS Code. Large local data/build directories are
excluded from editor search and file watching.

## CI workflows

CI builds and runs unit tests only through the `ci-unit` preset:

```sh
cmake --preset ci-unit
cmake --build --preset ci-unit
ctest --preset ci-unit
```

Unit-test executables belong to the `metallm_unit_tests` build target and their
CTest entries carry the `unit` label. Integration checks and Metal shader
compilation are excluded from this preset. The workflow reports an empty unit
suite explicitly without substituting other checks. Formatting, static analysis,
sanitizers, GPU checks, and oracle comparisons run locally.

GPU and external-oracle checks must pass against the revision being pushed.
Missing required hardware or oracle access blocks the push; see
[testing requirements](../../agents/testing.md). CI does not establish inference
correctness. Website publishing uses the separate, manually triggered Pages workflow.

## Local data

models/, artifacts/, and research-raw/ retain only README.md and .gitignore in Git.
Use `./scripts/fetch-model.sh REPOSITORY REVISION DESTINATION` after installing
the Hugging Face `hf` CLI. Supply an immutable commit revision. Third-party
weights retain their own licenses.

## Sanitizer compiler

The sanitize preset uses Homebrew LLVM 22 to avoid the AddressSanitizer startup
deadlock in older runtimes on recent macOS versions. Normal builds use Apple Clang.
The sanitizer compiler is resolved in `cmake/toolchains/LLVM.cmake`.

Upstream fixes:
https://github.com/llvm/llvm-project/issues/182943
https://github.com/llvm/llvm-project/pull/191039
