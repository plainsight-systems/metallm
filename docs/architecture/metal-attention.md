# Metal attention

**The model defines what each query can see. The cache supplies the pages.
The Metal program decides how to read them.** A layer consumes projected
queries, keys and values and produces the input to its output projection.
Prefill and decode share the same persistent K and V planes.

## Interfaces and responsibilities

| Interface | Owner | Responsibility |
| --- | --- | --- |
| `AttentionMixerSpec` and tensor bindings | Model adapter | Resolve head geometry, scale, normalization, rotary rules, visibility, gates, indexer and state ownership per layer. |
| `KernelRegistry` and `ExecutionImplementation` | Metal backend at configuration | Match preparation, attention and reduction kernels. Derive their precision, layouts, dependencies and scratch lifetimes. |
| `MetalDispatchProgram` | Execution planner and Metal backend | Map admitted workload ranges to ordered dispatches, pipelines and resource bindings. |
| `PreparedModel` | Load runtime | Bind weights, pipelines, cache planes and scratch pools for the lifetime of their device uses. |
| `BatchRow` and `BatchPhysicalGroupBinding` | Scheduler | Supply absolute start, valid token count, pinned reads, private destinations, page table and logical base for each sequence. |
| `AttentionSegmentRunner` | Metal runtime | Run a scoped prefill or decode request on the prepared schedule and return the projected rows to the caller. |
| `MetalBatchExecutor` | Metal runtime | Encode dependencies and dispatches, then report confirmed state progress through `BatchCompletion`. |

## Layer semantics

- **Qwen3-0.6B** maps 16 query heads to eight KV heads of width 128.
  Each pair of query heads reads the same KV head. Apply RMS normalization
  with learned scales to each Q and K head before rotary encoding. V uses its projected
  value. Every query sees the causal prefix through its own position.
- **Gemma 4** selects windowed or global visibility, head width and rotary
  parameters per layer. When V reuses the K projection, the two transforms
  read the original result. K takes learned normalization and rotary encoding.
  V takes unscaled normalization. The resulting cache rows are distinct.
- **Qwen4** uses the indexer's selection for sparse attention and retains
  the underlying history independently of that selection. Its recurrent
  layers require a Gated DeltaNet program and separate state. The planner
  matches each mixer, including its required output gate, independently.

A layer that reads another layer's KV binds the producing owner's pages
after its writes. Only the producer advances that state.

## Configuration

During download, import or reconfiguration, the planner builds
[complete kernel coverage](metal-execution-runtime.md#default-kernel-coverage)
for the installed Mac. General programs combine standalone preparation,
tiled prefill and single-pass paged decode. They handle partial tiles and
the masks, strides and head widths declared by their registry entries.

Configuration specializes head geometry, query grouping, rotary dimension,
precision, page addressing, window and tile shape. It compares compatible
fusion and split choices using measurements for that device and workload.
The immutable program records one decode algorithm per layer, its partition
count, reduction scratch and synchronization. Identical descriptors share
pipelines. Each row retains its own positions, lengths, page table and
destination. A neighbour joining or leaving the batch preserves the row's
attention reduction order.

For Qwen3-0.6B on M3 Max with private BF16 KV, configuration sizes split-KV
for the maximum simultaneous decode rows allowed by the worker and token
limits. One row with at least 1,024 configured context tokens uses 16
partitions. Other plans supporting up to four rows use eight. Larger plans,
unmeasured profiles and plans without room for partition scratch default
to single-pass. Explicit split-KV requires sufficient scratch for every
admitted row and in-flight submission.

## Preparing queries and cache rows

```mermaid
flowchart TD
    input["QKV projection"] --> prep["Head normalization and rotary encoding"]
    prep --> q["Q in GPU scratch"]
    prep --> kv["Write valid K and V to private pages"]
    source["Pinned prefix"] --> copy["Copy valid shared tail rows when required"]
    copy --> kv
    source --> read["Read history through the page table"]
    kv --> read
    q --> attn["Prefill or decode attention"]
    read --> attn
    attn --> output["Apply any output gate and project"]
```

For an input at absolute position `p`, apply the layer's normalization and
rotate the specified Q and K channels at `p`. Store the transformed key
and the layer's value at the [physical addresses](cache-memory-layout.md#physical-groups-and-addressing)
for `p`. Adjacent SIMD lanes access adjacent channels. Each KV head has
one writer regardless of how many query heads share it.

For Qwen3 BF16, evaluate RMS normalization in FP32 and round the result
to BF16. Round the rotated key to BF16 before converting it to the cache
encoding. Standalone and fused preparation therefore write identical keys
and values for both BF16 and FP16 storage.

A fused preparation kernel can keep intermediate values in registers and
write directly to the same destinations. Fusion into the QKV projection
requires the whole normalization reduction and the specified rounding
boundaries. Compare the full projection-through-attention path, including
scratch traffic and the cost of synchronizing producers with readers.

## Prefill

Let `P` be the number of restored or previously processed tokens and `N`
the valid rows in the chunk. Query `i` has position `p = P + i`. Causal
attention reads keys in `[0, p + 1)`. A window of `W` positions including
the query narrows that range to `[max(0, p + 1 - W), p + 1)`. The scheduler
keeps the union of the required pages live through the chunk's final read.

With 8,192 restored tokens and 128 new ones, the first query sees 8,193
keys and the last sees 8,320. Only 128 rows advance state. Padding
contributes neither cache entries nor softmax mass.

Metal tiles queries against paged K and V, skipping invisible tiles and
masking partial tiles. Apply the layer's score scale before softmax.
Each query carries an FP32 running maximum, sum of
exponentials and weighted value vector. Rescale prior contributions as
the maximum changes and normalize once at the end. This bounds temporary
storage independently of the full score matrix. The tile width and the
cache page size are independent.

For [ANE prefill](execution-planning.md#ane-prefill-policy), the graph
owns the whole suffix. Metal consumes the accepted shared pages or the
completed staged transfer and the final valid hidden row. Decode uses
the same absolute positions and page bindings for either route.

## Decode

```mermaid
flowchart TD
    row["One new query per active sequence"] --> select{"Layer's configured pipeline"}
    select -->|Single pass| scan["Scan visible pages and normalize"]
    select -->|Split KV| parts["Scan disjoint history ranges in parallel"]
    parts --> partial["FP32 partials by row, query head and partition"]
    partial --> reduce["Rescale, combine and normalize on GPU"]
    scan --> result["Attention output in batch row order"]
    reduce --> result
```

Single-pass decode streams the visible history directly. Grouping query
heads that share a KV head can reuse loads. The planner selects grouping
by measured performance, accounting for the extra live accumulators.

Split-KV decode exposes more parallel work when there are few queries
and long histories. For each nonempty partition `j`, store the local
maximum `m_j`, sum `s_j` and unnormalized weighted vector `v_j`.
The reduction takes `m = max(m_j)` and weights both `s_j` and `v_j`
by `exp(m_j - m)` before dividing the combined vector by the combined
sum. Empty partitions contribute zero. The plan budgets
[partition scratch](memory-management.md#scratch-and-accelerator-handoffs)
through reduction and includes the extra dispatch in its timing decision.

## Completion and verification

The scheduler and scoped runner acquire scratch from the schedule for
the requested phase. The runner validates caller-supplied token IDs and
changed page tables. The scheduler supplies trusted bindings. The caller
owns the mapped pages through completion and gives overlapping submissions
disjoint write destinations.

Scoped completion returns projected rows while the output lease is live.
When the inference engine reaches the end of a partial program it reports
`kUnsupported` and leaves the session's committed state unchanged.

Metal orders private tail copies, new writes and dependent reads inside
the submission. Device completion confirms a contiguous interval of valid
state. A missing write invalidates reuse across that gap. Cancellation and
failure preserve the pinned source. The [sequence cache](sequence-cache.md)
publishes eligible state when the turn commits.

The diagnostic harness exports prepared Q, K and V, attention results and
projected outputs for external comparison at matching absolute positions.
Exercise fresh and resumed prefill, independent forks, mixed history lengths,
window boundaries and decode partitions. Compare general and optimized
programs to the external engine with the same inputs and precision.
Release and performance builds compile out diagnostic capture and logging.
