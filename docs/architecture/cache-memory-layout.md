# Cache memory layout

The [sequence cache](sequence-cache.md) chooses a reusable position and
pins its generation. The memory runtime maps that position to physical
pages and checkpoint slots. **A turn keeps the same page tables across
ANE prefill and Metal decode.** The CPU owns the tables and prefix graph.
Accelerators consume bound ranges and write only the turn's private state.

## Interfaces and responsibilities

| Interface | Owner | Contract |
| --- | --- | --- |
| State layout in the execution plan | Planner at model configuration | Resolve aliases, group owners by storage lifetime and assign plane geometry, precision, access, alignment and capacity. Include these choices in plan identity. |
| Loaded pools | Memory runtime at load | Allocate page arrays, checkpoint slots, tables and transfer workspace. Bind plane bases and initialize free lists. |
| Resume plan and lease | Sequence cache | Supply the joint restore position and pin the source generation across reservation and use. |
| Turn reservation | Scheduler and memory runtime | Acquire the worker, writable state, growth and route resources together. Return provisional capacity on failure. |
| Submission bindings | Execution runtime | Supply stable page references, valid ranges, private destinations and producer dependencies through completion. |
| Completed state | CPU coordinator | Advance by successful inputs, retain eligible snapshots on commit and retire each range after its last reference and device use. |

## Physical groups and addressing

A progress group tells the coordinator which owners advance together.
A physical group shares page IDs among owners that allocate and retire
pages together. Global and sliding attention can advance in lockstep
while recycling pages independently. True aliases use one owner.

The baseline uses **16 logical tokens per page** and separate token-major
K and V planes. Each plane is ordered by physical page, token within the
page, KV head and contiguous channel. Configuration specializes the page
size independently of the attention tile. For logical token `t` with
page size `B`, index the group's table at
`floor(t / B) - page_table_base_logical_page`. The physical ID selects
a page relative to each plane's payload base. Within that page, row
`t % B` uses the plane's own byte stride. The plan records
buffer boundaries and alignment so a direct run fits one dense view
per plane.

[Metal attention](metal-attention.md#preparing-queries-and-cache-rows)
writes new K and V rows at those addresses and reads pinned history in
place. An attention tile can cross several unrelated physical pages.
The consumer uses absolute positions for masking and rotary encoding,
including after a sliding table advances.

| Model | Persistent storage | What a continuation needs |
| --- | --- | --- |
| Qwen3 | Full-history K and V | Keep complete pages through the restore position and copy the valid part of a shared tail before writing. |
| Gemma 4 | Independent global and sliding groups | Keep global history and each required window. Recycle a local page after the window passes and its last reader and snapshot release it. |
| Qwen4 MoE | Attention history, completed index keys and fixed state | Map four tokens to one completed index row. Save pending raw rows with recurrent, convolution and n-gram state at the same position. |

For Qwen4 at position 19, four index keys are complete and three raw
rows are pending. Each branch supplies its own twentieth token to finish
the next key. A branch shares complete pages, copies valid rows of a
partial page using each plane's row count and resumes from private
mutable state.

## Reserving a continuation

```mermaid
flowchart TD
    pin["Pin the selected generation or start at zero"] --> fit{"Can a prepared route reserve all groups<br/>and the worker together?"}
    fit -->|No| retry["Release provisional claims and try another<br/>candidate or queue without a pin"]
    fit -->|Yes| share["Map retained complete pages read-only"]
    share --> fork["Prepare private tails, checkpoint state<br/>and growth through the output allowance"]
    fork --> use["Order copies before first use and submit"]
    use --> commit{"Turn committed?"}
    commit -->|Yes| retain["Retain eligible pages and checkpoints within budget"]
    commit -->|No| discard["Discard provisional state"]
    retain --> release["Return unused ranges after final device use"]
    discard --> release
```

At a 20-token Qwen3 fork, both branches read the first page in place.
Each writer needs four rows from the second page. On Qwen3-0.6B with
28 layers, eight KV heads, 128 channels and FP16, that copy is 448 KiB
across 56 planes. An exclusively owned writable tail can grow in place.

Size each pool for the largest simultaneous set of distinct pages or
slots in the [admitted schedule](memory-management.md#capacity-and-placement).
Include page rounding, private tails, active working state, retained
snapshots and overlap with submitted readers. Charge shared pages once.
A shifted 1,024-token window at position 1,025 spans 65 pages. Keeping
that window live while appending 256 tokens needs 81 pages before any
additional pinned history. Reuse the same capacity rules for model
eligibility and turn admission.

## ANE prefill to Metal decode

```mermaid
sequenceDiagram
    participant S as CPU coordinator
    participant C as Cache pools
    participant N as Core ML
    participant G as Metal
    S->>C: Reserve output, final hidden row and decode growth
    par Incoming turn
        S->>N: Bind contiguous FP16 views and run prefill
        N-->>S: Prediction complete with valid rows
    and Independent stream
        S->>G: Continue decoding other pages
        G-->>S: Selected ID and progress
    end
    alt Direct output in reserved pages
        S->>G: Bind the same pages and final valid hidden row
    else Prepared transfer
        S->>G: Scatter valid rows into reserved pages, converting if required
    end
    G->>G: Project final row and sample
    G-->>S: Selected ID and completion
    opt Generation continues
        S->>G: Decode selected ID and append through the page table
        G-->>S: Report progress and completed uses
    end
```

**Direct.** Configuration qualifies the graph's precision, strides,
alignment and access against the Metal layout. At admission reserve a
contiguous run per output plane, including graph padding. Bind Core ML
outputs to views inside Metal-owned shared buffers. Each chunk reads
the valid prefix and writes disjoint new rows. After successful prediction
and [backing acceptance](execution-planning.md#state-handoff), Metal
uses the same pages. A 255-token prompt in a 256-row output leaves row
255 available for the first decode. The next page can be anywhere in
the group.

**Staged.** When the layout requires conversion or the pool lacks a
suitable run, a prepared transfer can scatter the valid rows directly
from bounded staging into the destination pages. Budget both live
representations. Order the transfer before dependent reads and retire
staging after its last use. [Placement policy](scheduling-and-execution.md#prefill-placement)
selects among feasible routes without compacting live pages.

Only the incoming turn depends on the handoff. Hold the hidden row through
projection and KV through its final consumer. Device completion makes
the state usable by this turn. [Publication](sequence-cache.md#preparing-and-publishing-state)
makes committed state reusable by another turn. A failed or cancelled
producer leaves the pinned source intact.
