# Architecture

See [high-level-architecture](high-level-architecture.md) for the logical
components, application boundaries, execution locations, and data ownership.

See [model-acquisition-and-parsing](model-acquisition-and-parsing.md) for artifact
downloads, format readers, model resolution, and execution preparation. The
[loading and validation flowchart](model-acquisition-and-parsing.md#model-loading-and-validation)
shows where a load can fail and when the runtime releases resources.

See [tokenization](tokenization.md) for ahead-of-time compilation, shared
read-only tables, prompt encoding and streaming text output.

See [sessions](sessions.md) for the conversation interface, turn lifecycle,
token reuse, sequence checkpoints and cache eviction.

See [model-semantics-and-resources](model-semantics-and-resources.md) for
heterogeneous layers, component selection, tensor bindings and state capacity
across dense, recurrent and mixture-of-experts models.

See [execution-planning](execution-planning.md) for configuration during
download, [ANE prefill controls](execution-planning.md#ane-prefill-policy),
phase schedules, accelerator handoffs and the
[allocation-counting harness](execution-planning.md#allocation-counting).

See [memory-management](memory-management.md) for allocation layouts, load
reservations, turn admission and buffer reuse across concurrent submissions.

See [scheduling-and-execution](scheduling-and-execution.md) for continuous
batching, prefill and decode fairness, projection ownership and completion.

| Boundary | Responsibility |
| --- | --- |
| `include/metallm/`, `src/` | Native C++23 library interface, inference, and execution |
| `src/metal/` | Metal devices, queues, pipelines, and GPU kernels |
| `apps/cli/`, `apps/server/` | Library consumers for command-line and local HTTP access |
| `apps/web/` | Browser interaction through the local server |
| `site/` | Public project website |

The native library is independent of HTTP transport and browser presentation.
The CLI and server share the library; inference logic belongs behind its public
interface. Metal resources stay alive until the GPU work using them completes.

The hardware target is Apple silicon M1–M4. Host code targets ARM64. GPU paths
use an M1-compatible baseline and select optimizations by device capabilities:
M1 is Apple7, M2 is Apple8, and M3/M4 are Apple9.

C++23 is the host language; Metal Shading Language is compiled separately.
Deployment targets and language/compiler settings are defined in the CMake
configuration. See [development](../development/README.md) for tool requirements.
