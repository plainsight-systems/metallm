# Metal linear algebra

**Each model configuration owns a projection schedule. Compatible projections
share Metal kernels.** The [model adapter](model-semantics-and-resources.md#semantic-interfaces)
describes the math and identifies the weights. The [Metal backend](metal-execution-runtime.md#model-configuration)
chooses the weight layout, fusion and kernel for each range of input rows
on the installed Mac. The same choices serve the library, CLI and web server.

A dense projection computes `Y = X Wᵀ`. Each of the `M` input rows has
`K` features. Each of the `N` output features has a row of `K` weights.
Configuration knows `K` and `N`. The current submission supplies `M`.
A decode batch of eight sequences and a prefill chunk of eight tokens can
use the same projection when their operands and output contracts agree.

## Configuration workflow

```mermaid
flowchart TD
    model["Resolved model and selected components"] --> ops["Identify projections, consumers,<br/>weight aliases and precision boundaries"]
    ops --> groups["Group compatible projections and fusion candidates"]
    registry["Bundled kernels and device limits"] --> fit
    groups --> fit{"Compatible implementations?"}
    fit -->|No| reject["Report uncovered operation and shape"]
    fit -->|Yes| select["Choose a shared weight layout<br/>and kernels by valid row count"]
    measurements["Matching measurements or<br/>compatible registry defaults"] --> select
    select --> compile["Specialize pipelines and check launch limits"]
    compile --> cover{"All admitted rows and tails covered?"}
    cover -->|Try another candidate| select
    cover -->|Exhausted| reject
    cover -->|Yes| prepare["Prepare weights once and assign scratch<br/>from selected dispatch lifetimes"]
    prepare --> save["Persist dispatch programs, archives and<br/>asset references with the execution plan"]
```

Download, import or reconfiguration performs this work. Configuration
uses measured choices for compatible operations and the registry's default
compatible implementation elsewhere. Measurements guide selection among
kernels that satisfy the model's arithmetic and storage requirements.
The [execution plan](execution-planning.md#configuration-and-reuse) covers
the full admitted workload before publication.

## Interfaces and responsibilities

| Interface | Owner | Contract |
| --- | --- | --- |
| `ResolvedModel` | Model adapter | Supply ordered operations, dimensions, weight bindings, bias, activation, aliases and required intermediate results. |
| Kernel registry | Metal backend | Describe entry points, supported operand and accumulator types, layouts, alignment, row tiles, tail handling, fusion and launch limits. |
| `ExecutionImplementation` | Metal backend at configuration | Match the graph to eligible variants. Use the same selection for weight transforms, scratch requirements and program preparation. |
| `MetalDispatchProgram` | Metal backend | Map each projection's valid row ranges to pipeline keys, source operations, bindings, grid sizing and dependencies. |
| `PreparedModel` | Load runtime | Bind immutable weights, pipeline archives, scratch slots and row tables. Retain their backing through the last active use. |
| `BatchSubmission` | Scheduler | Supply compatible rows, valid lengths, positions, state ranges and result destinations. |
| `MetalBatchExecutor` | Metal runtime | Select the prepared range for each projection, bind its resources and submit the ordered dispatches. Publish completion to the coordinator. |

### What transfers between models

A pipeline can serve multiple layers and models when its entry point,
specialization constants, binding layout and target compatibility match.
Measurements apply to a narrower performance question. Match the chip,
software and kernel versions, dimensions, encoding, strides, arithmetic,
fusion and row range. A change in those inputs triggers selection for the
affected projection. Each plan binds its own weights and records the chosen
ranges. A weight transform is reusable only for the same source contents,
slice, order, encoding and layout.

For example, Qwen3-0.6B repeats the same projection dimensions across 28
layers. One set of pipeline variants can serve those layers with different
weight bindings. A wider Qwen3 checkpoint gets its own shape decisions.
The [general Metal path](metal-execution-runtime.md#default-kernel-coverage)
covers compatible untuned widths and partial tiles. Standalone projections
and activations preserve the required intermediate precision when a fused
variant cannot cover a range.

[Qwen4 and Gemma 4](model-semantics-and-resources.md#architecture-coverage)
also have routed experts. Each expert sees the rows routed to its weights.
Grouped execution preserves those assignments and the model's combination
rules. Gemma's gated GELU requires its own activation semantics.

## Weight layout and fusion

Dense BF16 projections use contiguous input features within each output
weight row and FP32 accumulation. Prepare one physical layout per weight
for both vector and matrix kernels. Bind compatible source ranges directly.
When an operation needs packing, configuration writes the aligned derived
asset once. Both paths preserve tied weights, including Qwen3's embedding
and vocabulary matrix. A blocked layout replaces the native layout when
the selected consumers share it and the measured workload benefits.

- **QKV.** Projections that read the same input can share one dispatch.
  Preserve the order and widths of Q, K and V for
  [attention preparation](metal-attention.md#preparing-queries-and-cache-rows).
  A shared K/V projection can feed distinct transforms and cache planes.
- **Gate and up.** When SwiGLU is the only consumer, accumulate both products
  and compute `SiLU(gate) * up` before storing the down projection's input.
  Preserve required rounding at the gate and up boundary. Separate variants
  retain intermediate values for other consumers.
- **Attention output and down projections.** A projection can add the
  [residual](metal-decoder.md#residuals-and-fusion) in its final write when
  the selected path preserves rounding and every consumer of the projection.
- **Vocabulary.** Project the final normalized row for each sequence needing
  fresh logits. [GPU selection](metal-output-and-sampling.md) also accepts
  retained logits from an exact prefix hit.

The [memory layout](memory-management.md#scratch-and-accelerator-handoffs)
covers every permitted variant. A fused path releases storage for eliminated
intermediates. A separate path reserves both outputs through their last
reader. Disjoint output slices can share backing.

## Submission workflow

```mermaid
flowchart TD
    batch["Scheduler submits compatible rows"] --> group["Identify rows using the same weights<br/>and count valid inputs M"]
    group --> range["Look up this projection's prepared range"]
    range --> vector["One or a few rows per vector reduction"]
    range --> matrix["Tiled TensorOps matrix product"]
    vector --> finish["Apply selected fusion and rounding<br/>Write valid outputs"]
    matrix --> finish
    finish --> next{"Next consumer?"}
    next -->|Another projection| group
    next -->|Attention or state update| state["Use each row's positions and private state"]
    next -->|Logits| sample["Sample on Metal and return selected IDs"]
```

For one row, a matrix-vector kernel (GEMV) streams adjacent weights
across SIMD lanes. Small batches reuse those weights across several
accumulators. For larger batches, TensorOps kernels tile the matrix
product (GEMM) across rows and output features. The executor skips
projections with no participating rows.
A final partial tile uses a bounded edge kernel or planned padding. Padded
rows consume no sequence positions, KV entries or sampling state.
The [scheduler](scheduling-and-execution.md#compatibility-and-bindings)
can change batch membership at the next submission. An ANE prefill
contributes one row to the vocabulary projection once its state and
final hidden row are ready for Metal.

## Qwen3-0.6B on M3 Max

These BF16 starting ranges come from projection measurements on the M3
Max with FP32 accumulation. Near a crossover, compare both candidates
with the actual consumer, intermediate precision and partial tiles.
The input and output widths describe the matrix product before activation.

| Projection | K → N | Vector rows | TensorOps rows |
| --- | ---: | ---: | ---: |
| QKV | 1,024 → 4,096 | 1–12 | 13+ |
| Attention output | 2,048 → 1,024 | 1–32 | 33+ |
| Gate and up, separate activation | 1,024 → 6,144 | 1–12 | 13+ |
| Gate and up with SwiGLU | 1,024 → 6,144 | 1–16 | 17+ |
| Down | 3,072 → 1,024 | 1–32 | 33+ |
| Vocabulary | 1,024 → 151,936 | 1–4 | 5+ |

The combined QKV result has widths 2,048, 1,024 and 1,024. Fused SwiGLU
writes 3,072 features. The planner clips ranges to the configured limits
and the selected kernels' supported shapes.

## Verification

The [diagnostic harness](metal-execution-runtime.md#diagnostics) compares
outputs against an external engine with identical inputs and weights.
Exercise both sides of range boundaries, partial tiles, fused and separate
paths, tied weights and final-row selection. Release and performance
builds compile out diagnostic code, logging, numerical checks and captures.
Measure clean GPU time and submission latency separately, then compare
time to first token, ongoing stream latency and throughput under the same
arrival schedule.
