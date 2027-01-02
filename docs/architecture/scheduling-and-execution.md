# Scheduling and execution

When a long prompt arrives while another user is streaming, the scheduler
can start the prompt and keep the stream moving. It chooses the next batch
each time work becomes ready. The [execution plan](execution-planning.md)
defines which operations can run together, their dependencies and the
storage they can use.

## Ownership and interfaces

One CPU coordinator per engine owns the ready queues, batch membership
and outstanding submissions. Each active turn has a worker for its
[session](sessions.md), decoder and stream. The CLI and local server
submit through the same library interfaces.

| Boundary | Responsibility |
| --- | --- |
| `Session::submit` and `InferenceEngine::generate` | Validate the request, claim a bounded request slot and return a `GenerationRequest` lease. |
| Admission, CPU | Acquire the [resume plan and lease](sequence-cache.md#admission-and-replay), worker and private sequence growth together. |
| `TurnExecutor::run_turn`, CPU worker | Register the turn with the coordinator. Consume completed results, call `TurnExecutionSink` and report whether the turn can continue. |
| Scheduler, CPU coordinator | Select the prefill route at admission, choose ready rows, enforce plan limits, acquire submission resources and route each completion to its turn. |
| Execution runtime, CPU | Bind the selected schedule to live ranges, encode dependencies and submit through the Metal or ANE adapter. |
| ANE | Execute eligible prompt chunks and return the state and final hidden row required by Metal. |
| Metal GPU | Execute Metal prefill, all decode work, projection, logit processing and token selection. |
| Completion handler | Publish status and the submission identity to its reserved completion record and wake the coordinator. |

The worker limit bounds active turns. Request slots also cover queued
turns and completed handles retained by callers. Batch capacity bounds
the inputs to one dispatch. Physical scratch and handoff slots limit
which dispatches can be in flight together.

## Admission and progress

```mermaid
flowchart TD
    submit["Submit prompt and output allowance"] --> fits{"Fits configured limits?"}
    fits -->|No| refuse["Return the limiting reason"]
    fits -->|Yes| slot{"Request slot available?"}
    slot -->|No| busy["Return busy"]
    slot -->|Yes| wait["Queue turn with staged input"]
    wait --> admit{"Can the worker, resume plan, growth<br/>and route be reserved together?"}
    admit -->|No| retry["Release provisional leases<br/>Wait for capacity change"]
    retry --> admit
    admit -->|Yes| hit{"Complete hit with usable logits?"}
    hit -->|Yes| select["Metal token selection"]
    hit -->|No| prefill["Process the next chunk on the selected device"]
    prefill -->|More valid IDs| prefill
    prefill -->|Final row ready| project["Metal projection"]
    project --> select
    select --> sink["Worker handles selected ID and stream output"]
    sink -->|Continue| queued{"Successor queued?"}
    queued -->|Yes| promote["Promote and confirm successful successor"]
    promote --> sink
    queued -->|No| decode["Decode the selected ID"]
    decode --> project
    sink -->|Stop| finish["Finalize turn and release active capacity"]
```

Admit the oldest turn that fits. The coordinator owns cache mutation.
Use the position returned with the winning lease throughout admission and
route selection. Reclaim idle prefixes and try earlier feasible positions
before delaying admission. A waiting turn holds its request storage and
session claim. On a capacity change, reuse saved positions for live
generations and refresh expired matches. When a smaller turn bypasses the
oldest waiting turn, give that oldest turn first claim on returning capacity.
Only admit more work that leaves its required capacity available.

Track the confirmed position, outstanding input ranges and last selected
ID separately. A selected ID stays pending until its decode is confirmed.
An exact prefix hit without usable logits replays enough input to produce
the next prediction. Intermediate prefill chunks advance state without
sampling.

Bind state owners at load. On confirmed completion, advance the row once
by the consumed input count. Owners sharing that progress inherit the row
position. Record independent changes only when they occur. This replaces
per-token owner initialization, completeness checks and copying with a
single progress update. The [cache](sequence-cache.md#hot-path) summarizes
joint restore positions at publication. Device errors and cancellation
prevent affected writes from becoming reusable.

### Prefill placement

The coordinator selects one route for the entire suffix after pinning the
resume position. Under [Auto](execution-planning.md#ane-prefill-policy),
count other turns with a Metal decode ready or in flight. Queued requests
and streams blocked on output contribute no decode work.

| Work at admission under Auto | Route |
| --- | --- |
| Retained prefix on Metal | Process the suffix on Metal. |
| Fresh prompt with no active GPU decode | Prefill on Metal. |
| Fresh prompt with active GPU decode | Use ANE within a measured overlap range when prediction and handoff capacity are available. Otherwise schedule bounded Metal chunks. |

Prefer a [direct run](cache-memory-layout.md#ane-prefill-to-metal-decode)
in shared pages. If fragmentation prevents a dense binding, use a prepared
staged route when it qualifies under the selected policy. Auto falls back
to Metal when neither fits. Reserve the selected destination together
with growth and the worker. A waiting request releases provisional claims.

Disabled always uses Metal. Enabled prefers ANE for every eligible suffix
and waits for its slots when busy. The coordinator acquires the first
submission's resources together before dispatch. Subsequent chunks keep
the selected route even if another stream finishes or a slot becomes busy.
Only recovery from a compatible checkpoint can switch devices mid-prefill.

## Choosing the next batch

Every arrival, completion, cancellation, resource release or worker
acknowledgement can make work runnable. The coordinator drains completions
first and dispatches ready work without waiting for a batch to fill.

1. Take one input per ready decode in round-robin order. Include ready
   first-token projections in the same rotation for access to Metal
   projection and sampling. Carry the cursor across batch boundaries.
2. Give one eligible prompt a bounded chunk before starting another
   decode round. Rotate among prompts at chunk boundaries. With no
   decode ready, continue prompt work immediately.
3. Pack compatible rows up to the prepared shape and sequence limits.
   Metal's `max_batch_tokens` covers the sum of input tokens across the
   batch. A mixed batch requires a prepared schedule supporting both
   phases. Separate schedules use separate submissions. When decode fills
   the round's batches, dispatch the eligible prompt chunk separately.
4. Dispatch eligible ANE chunks alongside independent Metal work when
   the plan permits overlap. Use the compiled chunk shape and mask the
   padded tail. Only the dependent request waits for its handoff.

A decode round gives each ready stream at the start of the round one
opportunity. Skip blocked rows. New arrivals join behind existing ready
rows. The prompt opportunity applies to runnable work competing for the
same device. A busy ANE or a full output ring leaves Metal free to run.

For example, a Metal batch with room for 128 inputs and three ready
decodes can accept up to 125 prompt IDs if the mixed variant supports
that shape. With separate variants, the scheduler issues the three
decodes together and a bounded prefill chunk separately. The configured
chunk limit bounds how much prompt work can get ahead of the next decode.

### Compatibility and bindings

Rows share a submission when the prepared model, phase variant, device,
state representation, kernel shape and sampling capabilities agree.
Each row identifies its turn, input range, position, valid length, state
owners, private write ranges, sampling state and output destination.
Batch order never determines request identity or random-number state.

The [projection schedule](metal-linear-algebra.md#submission-workflow)
uses the valid rows sharing a weight matrix. For example, three decodes
and 125 prompt tokens can share a 128-row projection. If the prompt
continues into another chunk, only the three decodes need vocabulary
projection. The executor selects the prepared range for each operation.

Configuration sizes the row tables, ready queues, completion records and
result storage. Engine creation allocates them from the planned host
budget. Each outstanding submission owns a fixed row map and a completion
record. Each participating turn has space for its result before dispatch.
Each turn has one current range. An eligible Metal decode can also have
one provisional successor. Other turns can advance while the worker
processes output. The worker reports prefill completion once,
passes each confirmed prediction to `on_token` and publishes the final
processed state through `on_state_update`. A false return from `on_token`
ends that row's participation.

### Single-request decode lookahead

The first prediction follows the ordinary worker decision. During a run
of single-row decodes the CPU can encode the next step while the GPU
executes the current one. The GPU reads the actual selected ID from the
[producer's result slot](metal-execution-runtime.md#synchronization-and-completion).
The worker still decides whether that input belongs to the turn.

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant G as Metal queue
    participant W as Stream worker
    C->>G: Decode accepted ID at position P
    C->>G: Queue provisional decode at P+1 from the GPU result
    G->>G: Write KV at P and select X before consuming X
    G-->>C: Current step succeeded, selected X
    C->>C: Confirm processed length P+1
    C-->>W: Deliver X once
    alt Worker accepts continuation
        W-->>C: Continue
        C->>C: Promote the successor to current
        C->>C: Collect successor completion or use its buffered result
        C->>C: Confirm P+2 on success and deliver the next prediction
    else Stop on X
        W-->>C: Stop
        C->>C: Drain successor and discard its result and KV tail
        C->>C: Finish at P+1
    end
```

The coordinator offers the extra slot only when the plan permits it,
the current step is a single decode, another prediction fits the request
and context limits, and the turn has output capacity. Give ready batches,
first predictions and the round's prompt opportunity priority. Reserve
the dependent submission, private append range and completion space
together. If a resource is busy or submission is refused, keep the current
step and use its returned ID through ordinary scheduling.

Charge the successor to the turn's next decode opportunity. If competing
work arrives, let an accepted successor drain and return the turn to
rotation before issuing more work. One turn can occupy at most two
submission records and one worker. A blocked worker holds at most one
provisional result. Only a continue decision permits another successor.

Retire results in generation order even when callbacks arrive out of
order. Promotion requires both producer success and the worker's continue
decision. Completion alone never publishes a provisional ID, consumes
an output allowance or advances [reusable state](sequence-cache.md#execution-and-retirement).
On producer failure, discard both results and drain their uses. A failed
successor follows ordinary failure handling if promoted. A stop discards
the unneeded successor. Cancellation suppresses both outstanding results.

## Overlap and projection ownership

```mermaid
sequenceDiagram
    participant S as CPU coordinator
    participant N as ANE
    participant G as Metal GPU
    participant W as Stream workers
    par A is streaming
        S->>G: Decode A and sample using projection slot
        G-->>S: A selected ID and completion
        S-->>W: Deliver A and release finished device uses
    and Fresh prompt B arrives
        S->>S: Match B and active decode A to an Auto overlap range
        S->>N: Prefill B into its reserved state
        N-->>S: B state and final row ready
    end
    S->>G: Project B when the shared slot is free
    G-->>S: B first ID and completion
    S-->>W: Deliver B and release its final row
    S->>S: Keep B's KV pages for decode
    W-->>S: A and B ready to continue
    S->>G: Decode compatible rows together
```

The coordinator leases each physical range through its last reader.
A shared projection workspace serves one submission at a time through
sampling. If A still reads its logits when B finishes prefill, B retains
its final row until A releases that workspace. Independent projections
can overlap only with distinct planned ranges. A compatible batch uses
the storage sized for all its rows.

Acquire all required bindings for a submission together. Reserve the
handoff destination before starting its producer. A pending handoff keeps
its data and state live while waiting for projection. The
[layout](memory-management.md#scratch-and-accelerator-handoffs) keeps those
ranges disjoint from work needed to finish the consumer. A queued prompt
cannot monopolize a resource needed to retire an earlier submission.

## Completion, backpressure and cancellation

The coordinator holds a `PreparedModel::ActiveUse` lease, state, bindings and
submission record through device completion. The [Metal executor](metal-execution-runtime.md#synchronization-and-completion)
owns the accepted completion handle. The coordinator consumes the published
status, applies confirmed state updates, copies selected IDs into the
reserved per-turn results and releases finished device uses. Logits remain
on the GPU. Workers call the sink outside scheduler locks.

| Event | Action |
| --- | --- |
| Output ring fills | The stream worker waits for space. Its turn becomes ready again only after the sink accepts continuation. Other rows keep running. |
| A row stops | Remove it from future batches. Commit the successful exchange and retain eligible private state. Publish shared state only by explicit request. |
| Queued cancellation | Remove the turn and roll back staged input immediately. |
| In-flight cancellation | Suppress further work and output for that row. Preserve the submitted row map, drain its device uses and discard provisional writes. Other successful rows continue. |
| Submission failure | Invalidate affected writes, release their leases after final use and report failure to affected turns. A prepared fallback can resume from a compatible intact checkpoint. |
| Engine drain | Close admission, finish or cancel outstanding turns and wait for all device uses before releasing prepared resources. |

Publish the terminal result after releasing execution ownership. A retained
request keeps its result views and unread bytes. Releasing the last handle
returns the request slot for immediate reuse.

The [diagnostic build](execution-planning.md#diagnostics-and-measurement)
records queue delay, batch sizes, prompt progress, resource waits and
allocation counts through final release. Measure Release time to first
token, p95 and p99 inter-token gaps and aggregate throughput with identical
arrivals for Metal-only and eligible ANE plans.
