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
token reuse and committed history.

See [sequence-cache](sequence-cache.md) for private handles, shared prefix
lookup, restore positions, publication and eviction.

See [cache-memory-layout](cache-memory-layout.md) for KV page addressing,
private continuations, checkpoint storage and shared ANE and Metal buffers.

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

See [metal-execution-runtime](metal-execution-runtime.md) for kernel selection,
fusion, pipeline specialization, command submission and GPU synchronization.

See [metal-linear-algebra](metal-linear-algebra.md) for projection kernels,
weight layouts, fusion and row-count selection for each model and device.

See [metal-attention](metal-attention.md) for head normalization, rotary
encoding, paged prefill and decode, and split-KV reduction.

See [metal-decoder](metal-decoder.md) for residual connections, cross-layer
fusion, activation reuse and submission of the decoder stack.

See [metal-output-and-sampling](metal-output-and-sampling.md) for vocabulary
projection, GPU token selection and the generation loop.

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

Host code targets Apple silicon ARM64. The Metal inference baseline is
macOS 26.1 or later with Metal 4 and Apple9 GPU features (M3 and M4).
The runtime selects kernels by device capabilities.

C++23 is the host language; Metal Shading Language is compiled separately.
Deployment targets and language/compiler settings are defined in the CMake
configuration. See [development](../development/README.md) for tool requirements.
