# Development

## Requirements

Use an Apple silicon Mac running macOS 26.1 or later, Xcode with the
macOS 26.1 or newer SDK and Metal compiler,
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

Use `./scripts/doctor.sh` to check the toolchain and `./scripts/check-mcp.sh`
to check both running C++ guidance servers. The local check and formatting
scripts select Homebrew LLVM 22.

## Verification

Choose one level for the current work. The commands run from the repository
root. Use `./scripts/check.sh LEVEL --help` for the available options.

### During implementation

`./scripts/check.sh edit` builds Debug incrementally and runs the host tests.
Use `-R` to select CTest names. Pair `--target` with a matching expression
to rebuild only the test executables you need. For example, to work on
sessions and tokenization, run

```sh
./scripts/check.sh edit --target metallm_session_tests metallm_tokenizer_tests \
  -R '^(Session|ResumeSelection|Tokenizer|DecodeStream)'
```

### At completion

`./scripts/check.sh complete` validates the agent configurations, checks
formatting, builds and tests Debug, builds the local allocation tools and
runs clang-tidy. Combine the options relevant to the assignment in one
invocation. For a change to request memory and lifetime, run

```sh
./scripts/check.sh complete --release --sanitize --alloc
```

- `--release` adds the optimized host build and tests.
- `--sanitize` adds the host AddressSanitizer and UndefinedBehaviorSanitizer run.
- `--alloc` runs the allocation diagnostic target with its interposer and
  positive control. It exercises synthetic cases and adds pinned model cases
  when the local fixtures are present. Check the output for coverage gaps.

`./scripts/format.sh` applies the Google preset. `./scripts/format.sh --check`
checks the same native files without writing, including Metal and `tools/`.
The completion run batches formatting once. It analyzes shared translation
units using the first selected host compilation database. It also analyzes
diagnostic-only sources and instrumentation sites using the diagnostic
database with `METALLM_DIAGNOSTICS` enabled. Host tests use up to eight workers
and clang-tidy uses up to twelve, bounded by CPU count. Pass `-j N` to change
both limits. Ninja manages build parallelism separately.

### Before pushing

Run `./scripts/check.sh pre-push --oracle COMMAND [ARGS...]` with the actual
[external comparison](../../tests/oracle/README.md) command and its arguments
last. It runs the full completion checks, `ctest --preset gpu-debug` and the
comparison in that order. Supply an executable that compares this revision
against the reference engine and exits nonzero on failure. Keep credentials
in the environment. Missing hardware or oracle coverage blocks a push.

The Debug host preset excludes GPU tests. The GPU preset exercises model
preparation and the Metal toolchain, including dispatch and shared-buffer
readback. Use Xcode Metal API and shader validation for GPU debugging and
keep validation out of performance measurements.

### Compiler selection

Normal presets select /usr/bin/clang++ explicitly so a Homebrew clang++ earlier on PATH
does not silently replace Apple Clang. Shared defaults are arm64, C++23, macOS
26.1 deployment target, and Metal language 4.0. Use ignored CMakeUserPresets.json
for local variants.

clangd uses build/debug/compile_commands.json through .clangd. Use the LLVM
clangd from `brew --prefix llvm@22` in your editor. The check script supplies
the selected SDK's system include path to clang-tidy.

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
  selected. Each build uses its selected preset's flags.
- The Microsoft C/C++ extension's overlapping IntelliSense, formatting, and
  clang-tidy features are disabled for this workspace only.
- Tasks include build, host tests, GPU tests, completion checks and formatting.
  Use `metallm: check complete with allocations` to run the diagnostic harness.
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
