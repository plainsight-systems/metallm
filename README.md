![metallm — ALL METAL. ALL MODELS. ALL THE TIME.](docs/assets/metallm-banner-v1.png)

# metallm

A low-level C++23 and Metal inference harness for Apple silicon, by Plainsight Systems.

## Development

Requires an Apple silicon Mac running macOS 26.1 or later, full Xcode with
the Metal toolchain, and Homebrew.

```sh
./scripts/bootstrap.sh
./scripts/check.sh edit
./scripts/check-mcp.sh
```

The bootstrap installs missing CMake, Ninja, LLVM 22 tooling, and Python via
Homebrew. Normal builds use Xcode's Apple Clang and libc++; LLVM 22 supplies
clang-tidy, clang-format, clangd, and the separate sanitizer compiler. CMake
fetches a pinned, checksum-verified metal-cpp archive.
See [verification](docs/development/README.md#verification) for focused tests,
diagnostics and pre-push GPU and oracle checks.

## Layout

- `include/metallm/`, `src/`: native library interface and implementation.
- `apps/cli/`, `apps/server/`, `apps/web/`: command line, local server, browser UI.
- `api/`: shared HTTP contract.
- `tests/oracle/`: comparisons against an established external inference engine.
- `tests/unit/`, `tests/integration/`: focused component and integration tests.
- `benchmarks/`: kernel and end-to-end measurements.
- `docs/`: architecture, technical writeups, curated research, development help.
- `research-raw/`: ignored local source material and working notes.
- `site/`: public GitHub Pages website, separate from the harness UI.
- `models/`, `artifacts/`, `build/`: ignored weights, outputs, and build products.

## Agent setup

[AGENTS.md](AGENTS.md) is the shared instruction entry point. Claude and Gemini
import it. All three clients have project configuration for the C++ Core
Guidelines and C++ Performance MCP servers; see [tooling](agents/tooling.md).

## License

[Apache-2.0](LICENSE-CODE) for code and configuration;
[CC BY 4.0](LICENSE-CONTENT) for documentation and original content.
See [LICENSE](LICENSE) for scope and [NOTICE](NOTICE) for attribution.
