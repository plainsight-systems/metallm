# Sequence cache

A session keeps a handle to its last retained turn. The CPU follows it
directly. When a caller authorizes sharing, the CPU also walks a
compressed radix tree of completed prefixes in that scope. Both paths answer
the same question. **How many prompt tokens can this turn skip while still
producing its next prediction?**

A cache hit returns that position with a lease on the state. Metal and the
ANE receive bound ranges and a starting position. The scheduler keeps the
tree and session handles on the CPU.

## Interfaces and responsibilities

| Logical interface | Owner | Contract |
| --- | --- | --- |
| Prepared state layout | [Execution planner](execution-planning.md) | Bind each distinct state owner to a slot, resolve aliases and compile restore and progress rules for each representation. |
| Prompt and reuse inputs | [Session](sessions.md) and [tokenizer](tokenization.md#multi-turn-encoding) | Supply ordered IDs, the exact match against committed history, its private handle and any authorized scope. Stateless requests supply complete input. |
| `SequenceCachePool` | CPU coordinator | Own snapshot generations, direct handles, scoped prefix indexes and idle eviction. Serialize index changes with selection and pinning. |
| Select and pin | Scheduler → cache | Take the prompt, private match and scope. Return the best usable plan with its lease in one operation. |
| `ResumePlan` and `SequenceCachePool::Lease` | Cache → [scheduler](scheduling-and-execution.md#admission-and-progress) | Deliver one selected position, replay range, optional reference to retained GPU logits and a move-only pin on the backing. A miss starts at zero with an empty lease. |
| Active sequence | [Memory runtime](cache-memory-layout.md#reserving-a-continuation) | Reserve growth and private writes. Supply stable page tables, fixed-state slots and dependencies for each submission. |
| Row outcome | Metal or ANE → coordinator | Report completion status, valid progress and any independently changed state. Sampling reports a selected ID separately. |
| `store_private` and `publish_shared_prefix` | Session commit and explicit publisher | Retain private state by handle or publish an immutable prefix to an authorized scope. A handle names one generation and holds no pin. |

## Preparing and publishing state

```mermaid
flowchart TD
    model["Model configuration"] --> layout["Resolve owners and aliases once<br/>Compile restore rules and size pools"]
    layout --> load["Load model and bind storage<br/>Create empty indexes"]
    load --> active["Turn writes to its private ranges"]
    active --> done{"Work completed and turn committed?"}
    done -->|Cancelled or failed| discard["Drain uses and discard provisional writes"]
    done -->|Yes| summary["Record processed IDs, jointly usable positions<br/>and any retained logits"]
    summary --> auth{"Explicit shared publication?"}
    auth -->|Yes| insert["Insert immutable prefix in its scope"]
    auth -->|Normal session commit| finish["Store private handle if capacity permits"]
```

A snapshot describes one generation of completed state. Its processed length
excludes padding and any sampled ID still waiting for a forward pass. Its
restore positions are the intersection of the positions available from every
distinct owner **in that generation**. Compute this summary once when the
state becomes reusable. A missing required owner makes the snapshot unusable.

| State | Positions available for restore |
| --- | --- |
| Qwen3 full-history KV | Any prefix through the common processed position. Store one upper bound for owners advancing together. |
| Gemma 4 global and sliding KV | A position needs global history and each local window. For a window of width `W` at `P`, retain `[max(0, P - W), P)` or a saved state at `P`. Count an aliased KV owner once. |
| Qwen4 MoE hybrid state | Intersect attention and indexer coverage with the saved positions common to recurrent, convolution and n-gram state. Keep the resulting sparse checkpoints. |

The loaded execution identity binds weights, selected components, tokenizer,
implementation, device and state layout. A nonempty authorized scope selects
a shared index within that identity. Position, mask and other input differences
that change state end the match at the first affected token. Sampling settings
and random state belong to the requesting turn.

Each compressed edge names a run of exact token IDs. Insertion splits an
edge at a divergence or a new prefix endpoint. An endpoint can have children
and several snapshots with different restore positions. Each path retains
access to the ranges and checkpoints contributed by its branches, including
points inside an edge. Eviction removes only the departing contribution,
repairs borrowed edge references and merges unbranched runs where possible.

## Admission and replay

```mermaid
flowchart TD
    request["Turn fits the configured limits"] --> direct["Follow private handle with known token match"]
    direct --> scope{"Need authorized shared candidates?"}
    scope -->|Yes| walk["Walk matching edges once<br/>Keep eligible positions along the path"]
    scope -->|No| choose
    walk --> choose["Rank usable positions from both paths"]
    choose --> fit{"Can we reserve growth with<br/>the best remaining candidate?"}
    fit -->|Yes| lease["Admit with selected plan and lease"]
    fit -->|No| next{"Another candidate including replay at zero?"}
    next -->|Yes| choose
    next -->|No| queue["Wait for capacity without a pin"]
    queue -->|Capacity returns| retry["Reuse live candidates or refresh expired matches"]
    retry --> choose
    lease --> exact{"At prompt end with retained logits?"}
    exact -->|Yes| sample["Metal samples with this turn's settings"]
    exact -->|No| suffix["Prefill remaining IDs on the selected route"]
    suffix --> project["Metal projects the final row"]
    project --> sample
```

For a prompt of length `L`, choose the greatest joint restore position `P`
within both the exact token match and the snapshot's processed length.
Position `L` also requires retained next-token logits produced at exactly
`L`. Otherwise back up to a usable position below `L`. Replay `[P, L)`.
Prefer the private handle on a tie. A full private hit with usable logits
and room for growth skips shared lookup. Replay from zero is the final choice.

### Choosing between branches

```mermaid
flowchart LR
    root["Start"] -->|"2,048 IDs"| a["A can restore<br/>at 2,048"]
    a -->|"1,024 IDs"| b["B can restore<br/>at 3,072"]
    b -->|"128 IDs"| fork["Paths split<br/>at 3,200"]
    fork -->|"Matches 384 more IDs"| adeep["A matches 3,584"]
    fork -->|"Diverges"| bshort["B matches 3,200"]
```

For this 4,096-token prompt, branch B wins and replays 1,024 IDs. Walking
only to the deepest matching leaf would select A and replay 2,048. The
walk keeps B's checkpoint when it follows A past the split. The checkpoint
markers describe positions inside a token run. They require no extra edge
split or KV copy.

### Checkpoint retention

Save mutable state at semantic boundaries where a continuation can reuse
it. Candidates include the last processed position of a committed turn,
an explicitly published prompt prefix and a known branch point. Capture
the state while the producer is at that position. A later radix split
can only use positions already retained. Crossing a page boundary alone
never triggers a recurrent state copy.

Budget each [physical checkpoint](cache-memory-layout.md#physical-groups-and-addressing)
with the history it depends on. Evict the least recently used unpinned
snapshot first. Remove its contribution to the restore positions
and preserve all surviving references. If a checkpoint cannot be retained,
the next lookup falls back to an earlier joint position and replays the
suffix. Committed history remains available even after full eviction.

### Pinning and retry

Select and pin the winning live generation together. The scheduler takes
the plan with the pin and reserves growth before dispatch. On a failed
reservation, release provisional resources and try the next feasible
candidate from the same search. A waiting turn can retain positions and
generation IDs in request storage. A live handle keeps its result across
retries. Drop stale generations and refresh the shared search only when
the index for that scope changes. Queued turns hold no tree pointers or pins.

## Execution and retirement

```mermaid
sequenceDiagram
    participant C as CPU coordinator
    participant M as Memory runtime
    participant D as Metal or ANE
    C->>M: Bind pinned reads and private writes
    loop Ready chunk or decode step
        C->>D: Submit row with position and valid inputs
        D-->>C: Status, progress and changed state
        C->>C: Advance confirmed row by consumed inputs
    end
    alt Successful commit
        C->>C: Publish eligible snapshot and replace private handle
    else Failure or cancellation
        C->>C: Discard provisional writes and retire overwritten state
    end
    C->>M: Release ranges after their final consumer
```

The coordinator finishes index access before submitting work. A fork
reads shared blocks in place. Before a write, the continuation copies
the shared partial page or mutable checkpoint into private storage.
A submission keeps its bindings stable through completion, including an
ANE handoff to Metal. Reclaim bytes only after the final reference and
device use retire.

With [decode lookahead](scheduling-and-execution.md#single-request-decode-lookahead),
the private append can be one position beyond confirmed progress. Keep
that tail, its logits and any checkpoint private until promotion and
successful completion. On stop, drain the GPU reads and writes, retain
the confirmed length and release any pages used only by the discarded
tail. In a partially filled page the length excludes the discarded entry.
The next append overwrites it before use.

## Hot path

- **Admission** uses prepared owner bindings and published restore positions.
  The scheduler consumes the pinned plan directly. Owner discovery and
  sorting happen at configuration. Unchanged private history uses the
  tokenizer's exact match length.
- **Decode** advances one processed position per confirmed row. Prebound
  owners that advance together inherit it. Apply only independent changes,
  such as a newly retained checkpoint. This removes per-token owner setup,
  completeness scans, record copies and redundant position verification.
- **Release and performance builds** compile out invariant checks, tracing,
  counters and hot-path logging. Request limits, authorization, live pins,
  capacity decisions and device failure handling remain operational.
  The [diagnostic harness](execution-planning.md#diagnostics-and-measurement)
  checks progress and counts allocations through mutation and final release.
