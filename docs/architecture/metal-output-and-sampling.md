# Metal output and sampling

Metal turns the final normalized row into a token ID. The CPU schedules
the next iteration and streams the result. The same output program serves
the first prediction after Metal or ANE prefill and every subsequent
prediction from the [decoder](metal-decoder.md).

## What varies by model

| Scope | Decisions |
| --- | --- |
| Shared framework | Prediction row mapping, logit lifetime, filter order, random streams, completion and generation progress. |
| Model adapter | Normalization and output transforms, weight aliases, tensor dimensions, generation defaults and stop IDs. |
| Reusable Metal kernels | Projection, score reduction, candidate selection and sampling over supported shapes and encodings. |
| [Configured plan](execution-planning.md#shared-execution-and-model-configuration) | Weight bindings, pipeline constants, fusion, candidate capacities, block widths and row-count crossovers for the model and device. |

The registry matches operations and operand contracts independently of
checkpoint names. A tied head reads the embedding allocation. An untied
head binds its own matrix to the same compatible projection. Configuration
derives hidden and vocabulary widths from the resolved tensors. It supplies
those dimensions to the kernels through pipeline specialization or prepared
arguments. Compatible untuned shapes use [general kernels](metal-execution-runtime.md#default-kernel-coverage).

The request supplies the effective k, p and temperature. A prepared
capacity bounds scratch and kernel work. It preserves the requested k even
when several requests share a larger capacity. A turn that overrides the
model defaults selects an eligible prepared path at admission.

## Interfaces and responsibilities

| Owner | Contract |
| --- | --- |
| Model adapter | Describe final normalization, tied or independent output weights, vocabulary width, model logit transforms, generation defaults and stop IDs. |
| Execution planner and kernel registry | Prepare projection ranges, selection variants and their workspace requirements for the target device. |
| Library turn options | Override sampling defaults with temperature, top-k, top-p and a seed. The CLI and web host use the same interface. |
| Scheduler | Resolve and validate options once at admission. Bind each row to its turn, input position, sampling settings, random stream and result slot. |
| Metal batch executor | Run the prepared dispatches, keep logits on the GPU and publish the selected ID and completion status for each row. |
| Coordinator and stream worker | Advance confirmed state, consume the result, apply stop conditions and deliver text through the turn's output sink. |

## Prediction workflow

```mermaid
flowchart TD
    hit["Exact prefix with retained logits"] --> policy
    pre["Final valid prefill row on Metal or ANE"] --> handoff["Retain normalized row"]
    handoff --> first["First-token submission"]
    first --> project
    step["Decode pending ID on Metal"] --> norm["Final residual and RMSNorm"]
    norm --> project["Project participating rows"]
    project --> model["Apply model logit transforms"]
    model --> raw["Raw prediction logits"]
    raw -->|Retention granted| cache["Retain GPU row privately until state is confirmed"]
    raw --> policy["Apply request policy on Metal"]
    policy --> token["Write selected ID and status"]
    token --> confirmed["Coordinator confirms prediction in order"]
    confirmed --> host{"Stream worker decision"}
    host -->|Continue| queued{"Successor already submitted?"}
    queued -->|Yes| promote["Promote successor and collect its result"]
    promote --> confirmed
    queued -->|No| step
    host -->|Stop| finish["Drain any successor and finalize turn"]
```

Intermediate prefill chunks advance state without producing predictions.
The final chunk normalizes only the last valid row of each completed
prompt. A prepared fusion can combine the last residual addition with
RMSNorm while preserving the model's rounding boundaries. ANE supplies
the same normalized row through the [handoff](execution-planning.md#state-handoff).
First-token projection and sampling use a separate Metal submission.
Decode includes the stack, final normalization, projection and selection
in one submission.

When the scheduler [queues a successor](scheduling-and-execution.md#single-request-decode-lookahead),
the GPU consumes the selected ID while the worker decides whether to
continue. Promotion uses that submission exactly once.

Compact the rows that need fresh logits and preserve their turn mapping.
Choose the [projection kernel](metal-linear-algebra.md) by that row count.
Compatible rows share the weight read even when their sampling settings
differ. Dispatch selection by policy and scatter IDs back to the original
result slots. A batch composed entirely of exact hits skips projection.

Raw logits include model-defined transforms such as soft-capping.
Persistent logits belong to the [sequence cache](sequence-cache.md) at the
processed prefix position. Each request reads them with its own policy.
Keep request-specific penalties, filters and random state private to the
turn. A change of temperature can reuse the same raw logits.

## Token selection

Apply request-specific score adjustments before ranking. Resolve equal
scores by lowest token ID. Temperature zero selects the highest score.
For positive temperature, divide scores by temperature, keep the best k
when enabled, then apply top-p to the normalized remaining distribution.
Keep the shortest descending prefix whose cumulative probability reaches
p, renormalize and draw one ID. A top-p of one retains every candidate.

| Request | Prepared GPU path |
| --- | --- |
| Greedy | Reduce score and token ID pairs to one winner. |
| Temperature only | Reduce logits perturbed with independent Gumbel draws to one winner. |
| Bounded top-k | Select exact candidates, apply any nucleus cutoff and draw from the remaining weights. |
| Top-p alone or k above a specialized capacity | Use the general path over the eligible vocabulary, preserving the same filter order. |

The random stream belongs to the turn. Address draws by seed and generation
index, with a distinct subcounter per draw or vocabulary ID. Worker
identity, batch order and padding never enter the stream. Advance the
generation index once per accepted prediction. Retrying an uncommitted
step reuses its draw coordinates. A queued successor uses the next
index provisionally. Discarding its output leaves the
accepted stream unchanged.

### Exact block selection

For batched top-k, compare block maxima before ranking individual tokens.
This reduction works for any vocabulary width. Rank the scores after
applying all transformations that affect their order.

```mermaid
flowchart LR
    scores["Eligible scores"] --> blocks["Best score and ID per block"]
    blocks --> winners["Best k blocks"]
    winners --> gather["Read scores in winning blocks"]
    gather --> merge["Global top-k in score order"]
    merge --> sample["Nucleus cutoff and draw"]
```

Every discarded block has at least k distinct tokens ahead of its best
token, one from each winning block. The same ordering, including tie
breaking, applies at every reduction. Include the partial last block and
exclude padding. If fewer than k blocks exist, keep them all.

A fused variant that emits only candidates requires every consumer to
accept that representation. Retention requires raw logits.

### Qwen3-0.6B BF16 on M3 Max

The measured profile uses separate projection and selection dispatches
for the 1,024 × 151,936 tied head. Use direct reduction for greedy and
single-row top-k. For batched k = 20, blocks of 128 reduce detailed
ranking to at most 2,560 scores per row after the maximum scan. For
batched k = 64 on this same head, use blocks of 256. The [projection
schedule](metal-linear-algebra.md#qwen3-06b-on-m3-max) selects vector
kernels through four fresh rows and TensorOps from five.

## Storage and completion

Configuration budgets logits, block maxima, candidate lists, merge
scratch and result slots for the permitted batch sizes. Load binds
the storage. Each submission owns its workspace through the final GPU
reader. Retained logits use separate persistent slots. The hot path
uses prepared storage and pipelines.

The [scheduler](scheduling-and-execution.md#completion-backpressure-and-cancellation)
regains control at each batch completion. A selected ID is pending until
decode consumes it. Stopping after selection leaves the processed position
unchanged by that ID. A blocked stream pauses only its own turn.
Cancellation drains accepted work and discards provisional output.

## Verification

Apply the [inference criteria](../../agents/testing.md#inference-validation)
to raw next-token logits from the native output path. Check sampling
separately with identical scores and matching policy order. Cover ties,
filter boundaries, seeded draws across reordered batches, retained logits
under a new policy and the processed position at stop. Keep captures and
allocation diagnostics in diagnostic builds. Measure projection, selection,
time to first token, inter-token gaps and sustained throughput in Release.
