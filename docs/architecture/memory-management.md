# Memory management

Download or import computes the storage layout for the installed Mac and
the selected model configuration. Loading allocates and binds the pools.
Each turn borrows space and returns it after the last consumer finishes.
**Steady-state inference makes zero general-purpose heap allocations in
metallm**, including text processing, scheduling and stream delivery.

Two decisions control admission. Loading a model reserves capacity against
the other models on the Mac. Starting a turn reserves space **within** the
loaded model's pools. All workers share the prepared weights.

## From configuration to a loaded model

```mermaid
flowchart TD
    inputs["Download, import or reconfigure<br/>Installed Mac and workload limits"] --> state["Size each sequence and derive the worker limit"]
    state --> schedule["Select prefill routes and size permitted<br/>ANE prefill plus Metal decode overlap"]
    schedule --> layout["Assign storage, views and aligned offsets"]
    layout --> plan["Persist pool sizes, offsets and costs<br/>with the immutable ExecutionPlan"]
    plan -->|Load requested| assess["Assess against current capacity"]
    assess -->|Incomplete or ineligible| report["Return reasons to the caller"]
    assess -->|Eligible LoadPlan| reserve["Reserve the load peak atomically"]
    reserve -->|Capacity changed| report
    reserve -->|Reserved| bind["Map prepared assets, allocate pools<br/>and bind resources"]
    bind -->|Failure or cancellation| unwind["Drain submitted work and release resources and reservation"]
    bind -->|Preparation complete| ready["Release temporary capacity and publish PreparedModel"]
```

The [execution planner](execution-planning.md#configuration-and-reuse)
computes one layout covering every route in a candidate plan. It records
allocation identities, sizes, alignment, access requirements and lifetimes. Each
tensor view names its backing, byte range, encoding, shape and strides.
The runtime resolves those identities to mappings, buffers and framework
objects at load. The same plan can bind at different addresses on each load.
Configuration budgets its own temporary workspace for compilation and
packing. The persisted load estimate covers only work repeated at load.

### Interfaces and responsibilities

| Interface | Owner | Contract |
| --- | --- | --- |
| `ExecutionImplementation::requirements` and `scratch_bytes` | Backend | Describe weight sources and transforms, state owners, supported layouts, preparation costs and workspace for the admitted shapes. |
| Memory layout in `ExecutionPlan` | Execution planner | Assign offsets and pool sizes from the schedule, including synchronization and storage for each allowed overlap. |
| `assess(...)` → `Assessment` | Resource planner | Combine the layout, tokenizer, workload and live capacity. Return the estimate, effective limits and reasons. Only eligible assessments issue an immutable `LoadPlan`. |
| `ReservationLedger::reserve(plan)` → `Reservation` | Runtime | Recheck available capacity and charge the peak in one operation. The reservation belongs to that exact assessed plan. |
| `prepare(...)` → `PreparedModel` | Runtime and backend | Acquire backing, retain source leases, bind views and initialize pools. Hold the steady reservation through final use. |
| Turn admission and cache pins | Scheduler and sequence cache | Pin a compatible prefix, reserve writable growth and acquire a worker. Retain committed state within the cache budget. |
| Submission and completion | Scheduler and backend | Borrow a compatible scratch slot, bind the active sequence ranges and retain each resource until its last use completes. |

## Capacity and placement

The CLI, library and web server supply the same `WorkloadSettings`. For each
candidate, the planner sums the [distinct state owners](model-semantics-and-resources.md#persistent-state-and-capacity)
at maximum context, including alignment, block rounding, window overlap and
metadata. The planner fits [page groups and checkpoint slots](cache-memory-layout.md#physical-groups-and-addressing)
within the cache budget. The effective worker count is the largest count
up to the worker limit that fits every required pool and concurrent use.
A model with zero persistent state uses the worker limit.

For example, at 512 MiB per sequence a 2 GiB cache budget and six requested
workers admit four. If the schedule permits one prefill and one decode
batch in flight, the runtime needs storage for those two concurrent
submissions.

The [ANE prefill preview](execution-planning.md#ane-prefill-policy) compares
steady and load peak bytes against Metal alone at the same workload limits.
Auto retains Metal prefill capacity. When the plan adds ANE, load reserves
its compiled weights, framework state, scratch and handoff slots alongside
the Metal resources needed for concurrent decode. Size this reservation
for the peak live set across permitted schedules, including the supported
prefix shapes resident together. The planner weighs the cost of additional
compiled shapes against the work they save on padded positions.

The reservation stays fixed as requests arrive and leave. A Metal-only
plan incurs no ANE charge, even when compiled assets remain on disk.
A policy change reports any required reload and accounts for the old
plan while its users finish.

| `MemoryEstimate` category | Storage and lifetime |
| --- | --- |
| Source weights | Map the used file ranges and bind compatible shared Metal buffers. Retain the mappings and artifact lease through the last buffer use. |
| Derived weights | Bind each distinct representation prepared during configuration. Charge compiled ANE and Metal representations separately unless they share verified backing. |
| Sequence state | Reserve the effective worker count times the per-sequence cost. Active state, retained prefixes and checkpoints draw from this pool. |
| Scratch | Preallocate aligned activation storage, staging and handoff slots for the permitted concurrent submissions. |
| Host overhead | Budget tokenizer tables and scratch, bounded session history, sequence indexes, request and decoder state, submission records and stream queues. |
| Preparation peak | Add temporary staging, device initialization and framework workspace live only during load. |

**Steady bytes** sum the first five categories. **Load peak** adds temporary
preparation bytes. Each allocation counts once, including padding. Views
into it add no payload. For mapped weights the planner counts the union
of page-aligned buffer ranges per file, including gaps spanned by a single
binding. A conversion that keeps two representations live charges both.
The backend includes framework-owned storage in the applicable category.
A missing cost makes that candidate's assessment incomplete.

For [linear projections](metal-linear-algebra.md#weight-layout-and-fusion),
vector and matrix kernels share one weight allocation. The plan charges
scratch for the largest live set across eligible row ranges, including
tile padding and intermediate values needed by separate dispatches.
Mutually exclusive variants can reuse those bytes.

Metal-only scratch and state default to private buffers. CPU-visible
submission inputs and selected IDs use shared buffers. The backend splits
large allocations at device limits and preserves the alignment of each
binding. [Metal storage modes](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)
govern access to unified memory.

The ledger charges the full load peak against the unified memory budget,
leaving headroom for other users of the Mac. The planner separately compares
the combined working set of live Metal resources and heaps with the device's
[recommended working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize).
A shared Metal buffer appears in both checks and costs one allocation.
For opaque framework allocations, the backend supplies a measured allowance
for the model, device, OS and supported shapes.

A reservation accounts for capacity. macOS controls physical residency.
Under pressure the runtime can pause new loads. Reclaiming a loaded
model's fixed pools requires draining their users and releasing the backing.
The [diagnostic build](execution-planning.md#diagnostics-and-measurement)
reports pool usage, Metal allocations and process footprint separately
because those measurements can cover the same bytes.

## Steady-state storage

Configuration sizes the following storage from the tokenizer's declared
requirements and the model's context, output, queue and concurrency limits.
Load creates the backing and initializes reusable workers. Each turn resets
cursors and borrows only the slots it needs.

| Work | Reusable storage |
| --- | --- |
| Prompt formatting and encoding | A bounded arena per concurrent encode. Transfer retained IDs and boundaries to turn storage before resetting the arena. |
| [Sequence cache](sequence-cache.md) | Snapshot slots, token runs, scoped radix nodes, restore ranges, checkpoints and eviction metadata. Reserve space for branch splits and publication. |
| Admission and session resume | Request records, bounded candidate storage, block tables and private write slots. |
| Generation | Fixed-capacity token ID and response buffers, decoder state and stop matching workspace per active request. |
| Prefill and decode | Submission records, bindings, scratch slots and handoff buffers sized by concurrent work. |
| Streaming and commit | A bounded byte ring per stream and reserved session history. Preserve unread bytes until consumed and transfer committed data before releasing turn storage. |

Size the index from the configured entry, context and checkpoint limits.
Charge physical blocks once across all references. Retained logits count
against the cache budget and occupy stable storage independent of reusable
projection scratch. When retention space runs out, evict idle entries or
skip retention. A successful turn can still commit its history.

The [diagnostic harness](execution-planning.md#allocation-counting) counts
allocations across these stages, including asynchronous completion. A pool
can return a capacity error or apply backpressure. It has no heap fallback.

## Turn admission and reuse

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant C as Sequence cache
    participant P as Submission pools
    participant D as Metal or ANE
    S->>C: Select and pin the best usable prefix
    C-->>S: Resume plan and lease
    S->>S: Choose a feasible route using active decodes and free slots
    S->>S: Reserve worker, private growth and route resources together
    loop Each ready prefill chunk or decode batch
        S->>P: Borrow slots for the prepared variant
        P-->>S: Bound ranges and completion dependencies
        S->>D: Submit with retained owners
        D-->>S: Completion and outcome
        S->>P: Return slots whose last use finished
    end
    alt Turn committed
        S->>C: Retain eligible state and return unused capacity
    else Cancelled or failed
        S->>C: Discard provisional writes after final use
    end
    S->>C: Release active pins
```

Admission checks the full prompt and output allowance. Block tables map
token positions to pool blocks for full-history and sliding-window state.
Fixed-size recurrent state uses dedicated slots. A prefix hit pins the
matching blocks. The scheduler reserves new blocks and private copies for
shared partial pages or mutable checkpoints. Each continuation owns its
writes. Idle, unpinned prefixes yield space first. Eviction returns a block
to the pool only after its last snapshot, active turn and submitted reader
release it. The model keeps its steady reservation.

A request outside the configured limits is rejected. A temporary shortage
of workers or state places the request in the bounded queue without holding
a partial reservation. On retry, the scheduler can reuse a saved
[resume position](sequence-cache.md#admission-and-replay) when it pins the
same live generation. If a submission slot is busy, the scheduler can advance
other ready work. Pool exhaustion never triggers heap growth.

### Scratch and accelerator handoffs

For [decode lookahead](execution-planning.md#decode-lookahead), reserve
two live submissions for one logical sequence. Each has its own command
resources, completion record, row metadata and stable page-table view.
Use distinct writable scratch wherever lifetimes overlap. Budget selected
IDs separately from reusable command resources so a successor can read
its predecessor's ID while writing its own. Both steps address the same
KV pages and use the turn's reserved private growth. A page boundary
can extend the successor's table while the producer still reads its view.
If the next private append or table view is unavailable, use the ordinary
schedule. All records and views come from the prepared pools.

The planner places larger temporaries first into the smallest compatible
aligned gap. Bindings that require a whole buffer get dedicated slots.
A submission selects a preallocated slot and applies the stored offsets.
Two temporaries may reuse bytes only when the schedule
orders every previous access before the next writer. The writer initializes
each range before use. The [scheduler](scheduling-and-execution.md#overlap-and-projection-ownership)
holds shared projection scratch through the last sampling read.
A view extends the backing's lifetime through its
own last consumer. Independent queues can overlap even when the CPU
submits their work in order.

Within a [decoder stack](metal-decoder.md#layer-chaining-and-storage),
charge activation scratch by peak live bytes across the ordered layers.
Keep each residual through its skip connection and count per-layer state
and command records separately. A slot holds its command records until
the GPU completes every buffer that references them.

For [split-KV decode](metal-attention.md#decode), each live partition
needs an FP32 maximum, normalization sum and weighted value vector per
query head. Reserve disjoint ranges for concurrent rows and submissions
through the last reduction read. Configuration accounts for the largest
permitted combination of live ranges, including query scratch. A single-pass
program needs no partition buffer.

For example, mutually exclusive 64 MiB prefill and 16 MiB decode workspaces
can share 64 MiB. If both are live together they need 80 MiB, plus any
separate handoff storage. The [overlap policy](execution-planning.md#diagnostics-and-measurement)
also accounts for the effect of concurrent prefill on active decode latency.

For [concurrent prefill](scheduling-and-execution.md#prefill-placement),
reserve the incoming turn's [handoff destination](cache-memory-layout.md#ane-prefill-to-metal-decode)
independently of active decode scratch. Direct FP16 output occupies shared
sequence pages. Staged output needs additional storage through transfer.
Reserve growth through the output allowance for either route. Retained
prefixes occupy sequence storage after the submission slots return.

At the [ANE-to-Metal handoff](execution-planning.md#state-handoff), only
the incoming turn waits for its new state and final hidden row.
The runtime holds the row through projection and each state range through
its last reader. If the backend returns different backing, the runtime
uses a budgeted copy path or restarts from a compatible checkpoint on
Metal. Staging becomes reusable when the import finishes.
One ANE prediction at a time can still require two output slots if Metal
reads the previous result while the ANE writes the next one.

Auto pins a resumed Metal prefix in place. An Enabled route that imports
the prefix into ANE budgets the import and any simultaneous representations.
A compatible graph can export just the changed ranges.

### Cancellation and unload

Cancellation stops new submissions. The runtime drains outstanding uses
before recycling their ranges. The session keeps its committed history and
can replay it if private state was overwritten. Unloading stops admission.
The last model owner releases device resources, mappings and leases before
returning steady capacity to the ledger.
