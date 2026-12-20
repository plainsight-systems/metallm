# Execution planning

Each metallm installation targets one Mac. Installation records its hardware
capabilities, including GPU family, buffer limits and page size. Download or
import applies the selected model configuration to that target and persists
an immutable execution plan with its [memory layout](memory-management.md).
The CLI, library and web harness reuse the same plan across loads and sessions.

## From download to first request

```mermaid
flowchart TD
    model["Download or import<br/>Resolve model and component selection"] --> logical["Build and store the logical graph"]
    logical --> configure["Apply model configuration"]
    target["Installed Mac, ANE prefill policy<br/>and workload limits"] --> configure
    configure --> decide["Check eligible paths, recommend placement<br/>and apply the user's policy"]
    decide -->|Eligible| lookup{"Matching plan and assets?"}
    decide -->|Unavailable choice| reason
    lookup -->|Yes| saved["Stored plan, layout and prepared assets"]
    lookup -->|No| compile["Compile phase variants and compute layout<br/>Pack weights and build reusable programs"]
    compile -->|Publish atomically| saved
    existing["Load configured model"] --> lookup
    saved -->|Load requested| assess["Assess load against current reservations"]
    assess -->|Eligible| load["Reserve against the assessed LoadPlan"]
    assess -->|Incomplete or ineligible| reason["Return reasons to caller"]
    load -->|Reserved| bind["Bind resources to the plan"]
    load -->|Capacity changed| reason
    bind --> ready["PreparedModel shared by active requests"]
```

The **execution plan** describes how to run the model within configured
limits. The **load plan** answers whether those resources fit on this Mac
alongside the other loaded models. Unloading another model changes the
capacity available for a reservation. The execution schedule stays valid.

### Interfaces and ownership

| Owner | Inputs and result | Responsibility |
| --- | --- | --- |
| Model adapter and graph compiler | `ResolvedModel` → logical graph | Record ordered operations, tensor views, weight bindings, state reads and writes, and dependencies for the selected components. |
| Execution implementation | Graph and device capabilities → candidate placements | Declare supported operations, precisions, layouts, weight transforms, state representations and shape limits. |
| Execution planner | Eligible placements, ANE prefill policy and effective workload limits → `ExecutionPlan` | Recommend placement, apply the policy, compile phase schedules and persist storage assignments, dependencies and prepared asset identities. |
| Backend preparation | Selected layouts and source tensors → derived assets | Pack weights and compile reusable programs during configuration. Share compatible outputs across plans. |
| Resource planner | Plan requirements, tokenizer costs and current capacity → `Assessment` | Return eligibility, effective limits and reasons. Only a successful assessment creates an immutable `LoadPlan` bound to the selected execution plan. |
| Runtime | `LoadPlan` and its reservation → `PreparedModel` | Map prepared assets, allocate pools, instantiate pipelines and bind live resources. |
| Scheduler | Ready requests and available slots → submissions | Select a prepared variant, supply request data and retain its resources through completion. |

The logical graph preserves the [model's semantics](model-semantics-and-resources.md#semantic-interfaces).
For example, Qwen3's embedding lookup and output projection can read the
same weight allocation. Their operations and intermediate results remain
distinct. During configuration the [Metal backend](metal-execution-runtime.md#model-configuration)
maps each phase to physical dispatches. It selects fused or standalone
kernels and specializes pipelines before scratch placement. The schedule
keeps the logical operation IDs even when several operations share a dispatch.

## ANE prefill policy

New model configurations default to **Auto**. The library owns the decision
for the CLI and web server. The caller can set the policy during download,
import or reconfiguration. Subsequent loads use the saved choice. The
web server maps the selector to the same `ane_prefill` values as the CLI.

| Web UI · ANE prefill | CLI | Library · `WorkloadSettings::ane_prefill` | Selection at configuration |
| --- | --- | --- | --- |
| Auto (recommended) | `--ane-prefill auto` | `AnePrefillPolicy::kAuto` | Use the planner's recommendation. |
| Enabled | `--ane-prefill enabled` | `AnePrefillPolicy::kEnabled` | Prefer full ANE prefill for every eligible prompt, even when the planner predicts better performance on Metal. |
| Disabled | `--ane-prefill disabled` | `AnePrefillPolicy::kDisabled` | Use Metal exclusively for prefill and decode. |

The planner first checks operator coverage, supported shapes, state export
to Metal and [memory requirements](memory-management.md#capacity-and-placement).
It evaluates prefix import separately for resumed turns. Among eligible
paths it recommends placement using the configured worker count, expected
time to first token, effect on ongoing decode latency, bandwidth contention
and transfer costs. Auto uses Metal where measurements give no basis for
preferring ANE.

The configuration preview reports the requested policy, ANE availability,
recommendation, selected path for fresh and resumed prompts, estimated
additional memory over Metal and reasons for the decision. The web UI
disables **Enabled** and shows the reason when no ANE path qualifies.
If a caller explicitly requests Enabled in that case, the library rejects
the change with the reason and preserves the prior configuration. A
recommendation for Metal on performance grounds leaves Enabled available.
Temporary load pressure affects admission and preserves the saved choice.

For example, a plan can use ANE for fresh prompts and Metal for follow-up
turns when the ANE graph cannot import the retained state. The scheduler
dispatches by shape and resume position using the stored choices. Output
projection, sampling and decode stay on Metal in all three modes.

## Configuration and reuse

The resource planner derives the effective sequence count from the worker
limit, cache budget and each placement's [persistent state requirements](model-semantics-and-resources.md#persistent-state-and-capacity).
The execution planner uses that count, maximum context, batch token limit
and allowed overlap to size each candidate. The apps can preview capacity
and eligibility before applying a configuration.

The derived store keys the graph by artifact, component selection and the
version of the model semantics. The plan key adds the installation profile,
OS and backend compatibility, compiler and layout versions, precision,
effective placement rules, state import and export paths, effective shapes,
host limits and concurrency. The configuration stores the requested policy
and recommendation alongside the plan identity. One writer publishes the
plan atomically after its referenced assets are ready. Configuration
rebuilds missing or incompatible dependencies locally before load admission.
Live addresses, reservations and request state belong to the runtime.

| Change | Work to repeat |
| --- | --- |
| Checkpoint, component selection or model semantics | Resolve the affected graph and its dependents. |
| OS, compiler or backend update | Rebuild only assets whose compatibility changed and refresh dependent plans. |
| Precision, layout or placement | Rebuild affected transforms, variants and dependent schedules. |
| ANE prefill policy | Reassess placement and memory. Reuse the plan if the effective schedules and layout match. Otherwise prepare missing assets and publish a new immutable plan. |
| Worker, batch, context, cache or host limits | Recompute capacity and pool sizes. Reuse variants that cover the effective shapes and regenerate offsets when lifetimes or concurrency change. |
| Other loads, releases or a new process | Reassess live capacity and bind process-local resources on load. |

For example, a larger cache budget can admit a fourth worker. The planner
resizes the state and host pools and reuses kernels that already cover the
batch shapes. Applying a new configuration leaves the old plan and its
resources alive until their final users finish.

## Prefill and decode

Metal runs both phases in the baseline plan. The preferred offload moves
the entire prompt suffix to the ANE so the GPU can keep decoding for other
requests. Metal owns the output projection, logit processing, sampling and
every decode step in both plans.

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant N as ANE
    participant G as Metal GPU
    par Request A streams
        loop While A is active
            S->>G: Decode A and sample its next token
            G-->>S: Selected ID for A
        end
    and Request B arrives
        S->>N: Prefill B from its resume position
        loop Each prompt chunk
            N->>N: Run all layers and advance B's state
        end
        N-->>S: B's state and last valid hidden row ready
        S->>G: Bind B's state, project the row and sample
        G-->>S: First selected ID for B
        S->>G: Decode B alongside other ready sequences
    end
```

Full ANE prefill runs embedding lookup, normalization, rotary encoding,
attention, feed-forward computation and state updates on the ANE. Placement
is verified for the compiled graph and supported shapes. The graph carries
state across chunks and releases intermediate activations after their last
use. **One logical handoff from ANE to Metal** delivers the completed state
and the final normalized hidden row after the last chunk.

A prompt can require several ANE submissions. Only B depends on their
completion. The scheduler keeps that wait off A's queue and adds B to a
compatible decode batch as soon as its first token is ready.

A hybrid plan that sends individual subgraphs to the ANE incurs a pair of
device transitions each time Metal delegates work and consumes the result.
When the policy permits ANE, the planner considers this alternative only
when measurements including all crossings justify it against the available
whole-phase plans.

### Fresh prompts and resumed turns

[Session resume](sessions.md#finding-the-resume-position) selects the latest
usable checkpoint within the exact matching prefix. The scheduler chooses
among variants compiled at configuration time. Export to Metal and import
from Metal are separate capabilities.

```mermaid
flowchart TD
    start["Prompt suffix at position P"] --> eligible{"Stored policy and shape rules<br/>select ANE prefill?"}
    eligible -->|No| gpu["Metal: prefill from P"]
    eligible -->|Fresh prompt| ane["ANE: prefill from P"]
    eligible -->|Resumed turn| accept{"Can import all state at P<br/>within the planned budget?"}
    accept -->|No| gpu
    accept -->|Bind or convert prefix| ane
    ane -->|Updated state and final row| project["Metal: project final row<br/>and sample first token"]
    gpu --> project
    project --> decode["Metal: decode and extend state"]
```

For example, a variant that starts only at position zero can serve a fresh
prompt. After Metal extends the cache during decode, a follow-up turn can
stay on Metal and process just the suffix. An ANE variant that accepts the
retained prefix can resume there when the import cost fits its measured
operating range.

### State handoff

Starting at position `P` with `N > 0` valid IDs, prefill leaves every state
owner at `P + N`. Metal projects the row at `P + N - 1`. Sampling selects
an ID. The next decode step consumes it and advances state by one. For a
600-token suffix in 256-token chunks, the final chunk masks the padding,
advances state by 88 and returns the row for the 88th valid token.

| Plan requirement | Responsibility |
| --- | --- |
| State coverage | Describe the retained ranges and updates for each owner. Gemma requires global and windowed KV. Qwen4 also requires recurrent, convolution, indexer and n-gram state. |
| Buffer access | Specify producer, consumer, encoding, shape, strides, valid range, lifetime and completion dependency. Direct reuse requires verified access to the same backing in a compatible layout. |
| Transfer | Schedule and budget each copy, conversion or merge of new entries with retained state. Count both representations while they overlap. |
| Publication | Make the result available to the dependent submission only after all state and the final row are ready. Failed or cancelled work preserves the last committed session state. |

When Metal retains the exact prefix, an ANE graph that exports new KV rows
can return just those rows. For explicit Core ML outputs, the runtime
checks that the result uses the requested [shared backing](https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings)
before binding it directly. For [`MLState`](https://developer.apple.com/documentation/coreml/mlstate),
the runtime serializes predictions per state and copies the required ranges
inside the state access callback. Metal retains the runtime-owned copy.

A fallback starts from a compatible checkpoint using a prepared, reserved
variant. The scheduler can continue independent requests during recovery.

## Storage and submission

The [memory layout](memory-management.md#scratch-and-accelerator-handoffs)
assigns aligned scratch offsets from the schedule. Two uses
can share bytes when the last consumer of the first use is guaranteed to
finish before the next writer starts. Overlapping prefill and decode need
space for both sets of live values, including buffers awaiting an accelerator
handoff. The plan limits concurrent predictions independently of active
requests. A single shared input/output pair serializes those predictions
while independent GPU work can proceed.

The resource planner charges Metal weights and compiled ANE weights
separately unless both use the same verified resident allocation. Tied
weights in the source model can require distinct device representations.
The reservation includes both when prefill and decode overlap.

The plan stores dispatch order, binding slots, offsets and dependencies.
The [scheduler](scheduling-and-execution.md#choosing-the-next-batch) selects
ready requests and binds them to compatible rows for each submission.
At load, the runtime binds those slots to live buffers, pipelines and queues.
Each submission supplies token IDs, active sequence slots, positions, valid
lengths, cache assignments and sampling parameters. Requests draw scratch
from reserved pools. Cancellation stops new submissions and completion
releases the resources held by work already in flight.

## Diagnostics and measurement

The diagnostic build uses production optimizations and adds selected tensor
captures, oracle comparison hooks, GPU counters and per-operation timing.
Its plans have a separate identity to account for capture storage and
extended lifetimes. The host and Metal compilers exclude all diagnostic
code, flags, bindings, buffers and synchronization from Release. Normal
error reporting remains active.

An external driver times the Release library. Establish decode latency in
isolation, then replay the same prompt arrivals with chunked Metal prefill
and full ANE prefill. Compare fresh prompts and resumed turns by prefix
length, suffix length and active decode count. Measure time to first token,
p95 and p99 gaps between tokens for ongoing requests, aggregate throughput
and peak resident memory. These measurements guide placement at configuration.

Diagnostic runs verify where each operation executes, account for transfers
in both directions and compare first-token and subsequent predictions with
an external oracle across the phase boundary and a resumed turn.

### Allocation counting

The diagnostic harness checks the [steady-state allocation contract](memory-management.md#steady-state-storage)
on the first and subsequent turns after the model becomes ready. It records
configuration, load and initialization separately. Measurement starts at
turn submission and covers formatting, encoding, cache lookup, scheduling,
prefill, decode, text streaming and session commit or cancellation. It ends
after the final callback and release of the turn's output storage.

| What the harness counts | How to interpret it |
| --- | --- |
| General-purpose allocation and reallocation calls and requested bytes attributable to metallm | Any call in the measured interval fails the allocation check, even if the storage is freed immediately. |
| New backing allocations requested by metallm for device buffers or heaps | Any request during steady state fails the check. Borrowing a slot or block uses existing backing. |
| Pool usage, high-water marks, stalls and exhaustion | Identify which configured capacity constrains a workload. |
| Framework, driver and caller activity | Report separately where observable, with coverage gaps identified. |

Instrument allocation entry points so ordinary container growth and fallback
allocators count too. Attribute each event once to a phase and request or
shared batch, carrying that identity into worker and completion callbacks.
Preallocated counters retain the first offending site. Aggregate and format
results after the interval. Exercise fresh and resumed prompts, overlapping
prefill and decode, slow consumers and cancellation. A diagnostic control
allocation verifies the counter before measurement.

Release compiles out the allocation hooks, counters, tags and checks.
Verify their absence in the linked binary and generated hot-loop code.
