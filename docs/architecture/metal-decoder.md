# Metal decoder

The planner prepares the decoder stack as one GPU program per phase and
workload range. The scheduler submits a prefill chunk or a batch of decode
rows. Layer boundaries identify weights, state and arithmetic. The GPU can
carry a hidden row across those boundaries in the same submission.

## Interfaces and responsibilities

| Interface | Responsibility |
| --- | --- |
| Model adapter and `LayerSpec` | Describe the mixer, feed-forward branch, residual connections, normalization order, scales and state owners for each layer. |
| `LogicalGraph` and `PhaseSchedule` | Preserve every value dependency, including the skip path around each branch, and identify the outputs that survive the phase. |
| `ExecutionImplementation` and `KernelRegistry` | Match complete operations to general and measured kernels. Select fusion, precision and synchronization before placing scratch. |
| `MetalDispatchProgram` | Record the ordered dispatches, source operations, layer bindings, row ranges, barriers and command storage requirements. |
| `PreparedModel` | Bind reusable pipelines, per-layer weights, persistent state and preallocated submission slots. |
| `MetalBatchExecutor` | Resolve the scheduled rows and leases, encode the stack, and return one completion with each row's outcome. |

The [model description](model-semantics-and-resources.md#semantic-interfaces)
determines the order of operations. Qwen3 uses two pre-normalized branches.
Gemma 4 adds branch normalization and layer scaling. Qwen4 uses multiple
residual streams. Each selected kernel must implement the declared semantics.

## A dense decoder block

For Qwen3, the input `x` is the embedding row or the previous layer's output.
The two skip connections carry the unnormalized sums. The mixer includes its
output projection and the feed-forward branch includes its down projection.

```mermaid
flowchart TD
    x["Hidden row x"] --> norm1["Input RMSNorm"]
    norm1 --> attn["QKV, head transforms, paged attention and output projection"]
    kv["Layer KV pages"] <--> attn
    x --> add1["r = x + attention output"]
    attn --> add1
    add1 --> norm2["Feed-forward RMSNorm"]
    norm2 --> mlp["Gate and up projections, SwiGLU and down projection"]
    add1 --> add2["y = r + feed-forward output"]
    mlp --> add2
    add2 --> next{"Another layer?"}
    next -->|Yes| carry["Carry y as the next x"]
    next -->|No| final["Final RMSNorm on prediction rows"]
```

The same block consumes a matrix of valid prefill rows or one row per
active decode sequence. Each [attention operation](metal-attention.md)
uses the row's absolute positions and the producing owner's cache planes.
Every layer sees the same token positions. The scheduler advances a row
once after the stack completes.

## Residuals and fusion

Keep the residual in GPU-private storage through the last branch that reads
it. In the Qwen3 BF16 program, round each branch output and residual sum to
BF16 at its logical boundary. RMSNorm reads that rounded sum, computes in
FP32 and writes BF16. A fused kernel preserves those conversions even when
the intermediate stays in registers.

| Candidate | Values the program must preserve |
| --- | --- |
| Attention output projection or down projection with residual add | Combine the projected channels with the matching skip row. Write the rounded sum. |
| Residual add with RMSNorm | Produce both the sum for the next skip connection and the normalized branch input. The reduction covers the full normalization group. |
| Final add of layer L with input RMSNorm of layer L+1 | Preserve the sum as the next layer's input and bind the next layer's normalization weights and epsilon. |

Select each add exactly once. Cross-layer fusion requires adjacent compatible
operations on the same accelerator in the same submission. An intervening
scale, normalization or additional consumer must be accounted for by the
selected program. Keep the source operation IDs for both layers. Use
[standalone kernels](metal-execution-runtime.md#default-kernel-coverage)
where the fused path lacks coverage or a measured advantage.

## Layer chaining and storage

Configuration resolves each layer's weights, state owners and pipeline
keys. Layers with matching descriptors reuse pipelines and bind their own
resources. The planner sizes each slot from the largest simultaneously live
set across its permitted variants. It includes per-dispatch parameters,
argument tables, command storage, optional copies and split-KV reductions.

For a serial stack of equal blocks, the next block reuses the previous
block's activation scratch. A skip row stays live across its branch.
Attention temporaries can give way to feed-forward temporaries after their
last read. In-place updates require an alias-safe kernel and a dependency
ordering the previous readers before the overwrite. Overlapping submissions
use [disjoint live ranges](memory-management.md#scratch-and-accelerator-handoffs).
Weights, persistent KV pages and retained handoff rows have separate lifetimes.

## Submission and completion

```mermaid
flowchart TD
    batch["Scheduler leases a slot for valid rows"] --> phase{"Scheduled work"}
    phase -->|Metal prefill| pre["Run all layers for the chunk"]
    phase -->|Decode| dec["Run all layers for the pending IDs"]
    pre --> last{"Final prompt rows?"}
    last -->|No| advance["Complete the chunk and schedule more input"]
    last -->|Yes| retain["Retain each final normalized row"]
    ane["Completed ANE prefill and accepted state"] --> retain
    retain --> first["Separate first-token projection and sampling submission"]
    dec --> step["Final RMSNorm, projection and sampling in the decode submission"]
    first --> result["Return selected IDs and per-row status"]
    step --> result
```

The [output program](metal-output-and-sampling.md) consumes the final
normalized row and returns the selected ID for each prediction.
One command buffer covers the stack by default. A prepared grouping can
divide it across command buffers with explicit GPU dependencies. The CPU
submits the group without waiting between layers. Chunk size controls how
often the scheduler can admit other work during prefill.

Keep the row map, state leases, slot and model active through the final
GPU use. Report progress only for the contiguous interval confirmed by all
required state owners. On failure or cancellation, preserve the pinned
source and retire private writes through the
[sequence cache](sequence-cache.md#execution-and-retirement).
Scoped execution returns the requested hidden rows. Only the complete
inference path can publish a generated token or commit session state.
