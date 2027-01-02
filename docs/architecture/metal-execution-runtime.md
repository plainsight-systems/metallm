# Metal execution runtime

**Model configuration chooses the kernels. Inference supplies the rows.**
During download, import or reconfiguration, metallm turns the selected
Metal phases into GPU dispatch programs for the installed Mac. Loading binds
those programs to live pipelines and buffers. Each batch runs a prepared
variant with the current tokens, positions and state ranges.

The inference baseline is macOS 26.1 or later, Metal 4 and the Apple9 GPU
features shared by M3 and M4. Configuration checks OS availability,
`supportsFamily` for Metal4 and Apple9, then each kernel's device and
pipeline limits. [Apple's feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=2)
distinguish the Metal API version from the GPU hardware family.

## Interfaces and responsibilities

| Interface | Owner | Responsibility |
| --- | --- | --- |
| `LogicalGraph` and `PhaseSchedule` | [Execution planner](execution-planning.md) | Define model operations, dependencies, state owners, accelerator placement and phase boundaries. Reference the prepared programs by asset key. |
| `KernelRegistry` | Metal backend | Describe each shader entry point, the computation it implements, supported shapes, types and layouts, function constants, binding requirements and resource limits. |
| `ExecutionImplementation` | Metal backend | Select implementations, declare weight transforms and scratch lifetimes, prepare program assets and bind them at load. |
| `MetalDispatchProgram` | Metal backend | Store one variant's shape constraints, ordered dispatches, source operation IDs, pipeline keys, binding slots, grid dimensions or sizing rules, and synchronization. |
| `PreparedModel` | Resource runtime | Own the bound `PreparedProgramAsset` objects, weight mappings, buffers and reservation. Keep them live through every `ActiveUse`. |
| `MetalBatchExecutor` implementing `BatchExecutor` | Engine | Advertise `BatchCapabilities`, encode a `BatchSubmission` and publish the outcome through `BatchCompletion`. |

The [scheduler](scheduling-and-execution.md) owns fairness, batch membership
and leases. It passes stable binding IDs and byte ranges to the executor.
The executor resolves them through the prepared model's private Metal
bindings. The library, CLI and local server share this interface.

## Model configuration

The metallm build compiles handwritten standalone and fused kernels into
a [Metal library](https://developer.apple.com/documentation/metal/metal-libraries)
containing Metal IR. The registry ships with that library. Configuration
selects from those entry points and specializes them on the target Mac.

```mermaid
flowchart TD
    model["Model operations and Metal phases"] --> expand["Expand computations and dependencies"]
    limits["GPU, precision and workload limits"] --> match
    library["Registry and bundled metallib"] --> match
    expand --> match["Match standalone and fused kernels<br/>by phase and shape range"]
    match --> base["Map compatible general kernels to each range"]
    base --> select["Select measured variants and weight layouts"]
    select --> compile["Specialize pipelines and check compiled limits"]
    compile --> coverage{"All admitted shapes covered?"}
    coverage -->|More candidates| select
    coverage -->|No compatible path| reject["Report unsupported operation and shape"]
    coverage -->|Yes| pack["Pack weights and assign scratch from dispatch lifetimes"]
    pack --> sync["Order conflicting accesses to physical ranges"]
    sync --> publish["Publish immutable plan,<br/>dispatch programs and pipeline archives"]
```

### Default kernel coverage

**A new checkpoint can run without a tuning profile.** The registry supplies
a general Metal implementation for each supported operation over its declared
types, layouts and shape range. An implementation can be a sequence of
standalone kernels. Configuration matches the resolved computation, including
its state updates and precision boundaries, independently of the model name.

| Configuration input | Planner decision |
| --- | --- |
| Compatible operation, unfamiliar geometry or missing measurements | Use the general implementation and its tail handling. |
| Measured specialization or fusion | Substitute it over the ranges where it wins and preserves every required result. Keep general coverage for the remaining ranges. |
| Candidate exceeds compiled limits or its memory budget | Reconsider compatible alternatives and their storage costs before publishing the plan. |
| Source encoding needs conversion | Use an allowed, budgeted preparation transform and match the resulting representation. |
| Required operation or shape has no legal implementation | Report the layer, operation, shape and unmet requirement during configuration. |

General, specialized and fused paths are production implementations. They
share the same completion, allocation and external verification contracts.
Selection covers every admitted combination of phase, batch and history
length. The plan stores the chosen programs and budgets their live resources.
Only reachable variants need to be resident. A dispatch uses its prepared
range directly. A device error follows the [completion contract](#synchronization-and-completion)
and cannot trigger an unplanned retry over partially written state.

### Selection and fusion

[Metal linear algebra](metal-linear-algebra.md) maps each projection to
vector and TensorOps variants, sharing a prepared weight representation.
The macOS 26.1 deployment target supports [BF16 TensorOps](https://developer.apple.com/videos/play/tech-talks/111432/).
The backend selects tiles and fusion boundaries for the installed GPU.

One logical [attention operation](metal-attention.md) can expand into
projections, rotary encoding, cache updates and attention dispatches. A single
dispatch can satisfy several computations. Each dispatch records the
logical operations it serves. The mapping lets the backend change how
work runs while preserving the model graph.

For example, a Qwen3 feed-forward block computes `SiLU(gate) * up`.
Either path produces the input to the down projection.

```mermaid
flowchart LR
    subgraph separate["Two dispatches"]
        direction LR
        g["Gate"] --> s["SiLU"] --> t[("Temporary")] --> m["Multiply"]
        u["Up"] --> m
    end
    subgraph fused["One dispatch"]
        direction LR
        fg["Gate"] --> f["SiLU and multiply"]
        fu["Up"] --> f
    end
```

With a single consumer, the fused kernel can keep the activation in a
register and eliminate the temporary's write, read and scratch allocation.
Fusing both projections with SwiGLU also eliminates the gate and up
output buffers. The down projection consumes the resulting product.

The planner applies three rules when choosing a kernel.

1. Match precision, accumulation and rounding requirements, tensor strides,
   alignment, weight encoding, phase and device features.
2. Preserve every live output and state update. A fused residual add and
   RMSNorm must also write the sum when the next residual connection reads
   it. Preserve cache writes, valid lengths and per-turn sampling state.
   Fusion stays within one submission and one accelerator. It can cross
   [decoder layer boundaries](metal-decoder.md#residuals-and-fusion)
   when both layers' arithmetic and live outputs are preserved.
3. Choose among eligible implementations using measured performance for
   the device and workload when available. Extra registers or threadgroup
   storage can make a fusion slower. Without measurements, use the
   registry's default compatible path. Standalone kernels cover shapes
   outside a fusion's limits.

### Specialization and storage

Configuration prepares a bounded set of variants for prefill, decode,
first-token projection and sampling, and any supported mixed batches.
Together the variants cover all admitted row counts and input lengths,
including partial batches and short final chunks. A function constant can
fix the hidden width at 1024 for Qwen3-0.6B. The current position and valid token
count stay in the row data. Layers with identical pipeline descriptors
share a pipeline and bind their own weights.

The [Metal 4 compiler](https://developer.apple.com/documentation/metal/using-the-metal-4-compilation-api)
builds the selected compute pipelines. Configuration checks threadgroup
size and memory against the specialized pipeline and device. It saves
the binaries in Metal 4 archives. A pipeline key covers library version,
entry point, typed constants, compiler options, binding layout and target
compatibility. The [plan key](execution-planning.md#configuration-and-reuse)
also covers the graph, selection rules, shapes and placement. A matching
plan reuses its dispatch programs and archives across loads. A change in
worker count can resize pools while reusing the same pipelines.

The same selection drives `requirements`, `scratch_schedule` and
`prepare_program_assets`. Within a program, lifetimes run from the
producing dispatch through the last reader of any view. The
[memory planner](memory-management.md#scratch-and-accelerator-handoffs)
reserves the largest workspace among mutually exclusive variants and
disjoint ranges for simultaneous uses. After placement the backend adds
dependencies for reused bytes, including aliases with different tensor
names. Configuration publishes the plan only after all assets are ready.

## Load and submission

Configuration repairs missing or incompatible assets before load admission.
After reservation, `bind_program_asset` resolves archive entries to live
pipeline states. The runtime binds weight, scratch and sequence storage
and attaches committed residency sets to the queue for GPU access.
The engine creates one persistent Metal 4 queue and a bounded pool of
submission slots. Each owns a command allocator, reusable command buffers,
argument tables and shared input and result records. The prepared program
sets their capacities from the largest legal dispatch sequence for the slot.

```mermaid
sequenceDiagram
    participant C as CPU coordinator
    participant M as MetalBatchExecutor
    participant G as Metal GPU
    participant W as Stream worker
    C->>M: Submit rows, schedule, leases and completion
    M->>M: Select prepared variant and fill slot bindings
    M->>G: Commit the prepared command buffers and GPU dependencies
    M-->>C: Accepted
    par Independent work
        C->>C: Schedule other ready rows using free slots
    and Submitted batch
        G->>G: Execute dispatches and write results
        G-->>M: Commit feedback and status
        M-->>C: Publish row outcomes and complete once
    end
    C->>C: Apply confirmed progress and retire finished uses
    opt Sampled ID ready
        C-->>W: Deliver ID to the owning turn
        W-->>C: Continue or stop
    end
```

The scheduler leases ranges for a compatible phase and batch shape.
The executor looks up the corresponding prepared program, fills the row
records and encodes one command buffer by default. A
[grouped decoder program](metal-decoder.md#submission-and-completion)
keeps one scheduler submission and completion across all its buffers.
The [sequence cache](sequence-cache.md#execution-and-retirement) supplies
the starting position and pinned reads. Metal uses the bound block table,
fixed-state slots and private write ranges directly. The row map keeps
these bindings stable through completion. All pipelines and storage are
ready before the first request.
Through completion, metallm [borrows reserved storage](memory-management.md#steady-state-storage)
with zero general-purpose heap allocations or new device backing.
When a slot is busy the coordinator can advance independent work.

| Row | GPU work and result |
| --- | --- |
| Prefill chunk | Advance state by valid inputs. The final chunk retains the last normalized row for projection. |
| Project and sample | Project the final row from Metal or [ANE prefill](execution-planning.md#state-handoff), or reuse retained logits on an exact hit. Select the first ID. |
| Decode step | Consume one pending ID, update state, project and sample the next ID in the same submission. |

Logits stay on the GPU. Shared results carry selected IDs, status,
one progress update per row and any independent state changes. Identity
and random state follow each turn across changes in batch order.

For [one-step lookahead](scheduling-and-execution.md#single-request-decode-lookahead),
the input binding can name the preceding submission's selected-ID slot.
The coordinator passes the producer lease, row identity and next position.
The executor binds the device address to embedding lookup and commits on
the same queue. Each submission retains its own row map and completion.
The ordinary binding accepts an ID already returned to the CPU.

## Synchronization and completion

[Metal 4](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api)
allows concurrent dispatches and treats resources as untracked. The
program orders overlapping byte ranges whenever either access writes.
Independent reads can proceed together.

| Dependency | Enforcement |
| --- | --- |
| Dispatches in one compute pass | Encode an intrapass barrier between conflicting stages. |
| Dependent decode submissions | Order the producer's selection and KV writes before the successor's embedding and attention reads with a queue barrier. Retain the ID through CPU collection and the final GPU read. |
| Passes or command buffers on the queue | Use a producer/consumer barrier or fence for a live GPU dependency. A completed submission already satisfies its dependency. |
| CPU and GPU sharing a slot | Finish CPU input writes before commit. Read output after [commit feedback](https://developer.apple.com/documentation/metal/mtl4commitfeedback). The CPU remains free between submission and completion. |
| ANE to Metal | Admit projection after the state and final row are ready. Only the dependent turn waits. |

The coordinator holds `ActiveUse`, the row map and leases through completion.
Metal 4 command buffers borrow their resources. Residency keeps allocations
accessible, and the owners keep the backing alive. Reset a slot's allocator
only after all GPU work using it finishes. Reuse the slot after the
coordinator consumes the results. Handoff storage stays leased through its
last reader. A dependent read can outlive producer feedback. Keep its
storage leased independently so the command slot can return to the pool.

If `submit_batch` refuses work, it leaves the completion handle untouched.
The coordinator releases provisional leases immediately. On acceptance,
the executor takes the handle, fills the reserved outcomes and calls
`complete` exactly once, including on device failure. Cancellation drains
accepted work and discards the cancelled row's writes.
The coordinator publishes only confirmed progress and preserves successful
neighboring rows.

## Diagnostics

The [diagnostic harness](execution-planning.md#diagnostics-and-measurement)
maps dispatches to logical operations, compares selected outputs and logits
with an external engine and counts allocations through completion.
Diagnostic plans account for capture buffers and extended lifetimes.
Release and performance builds compile out host and shader instrumentation,
including progress audits and hot-path logging. Compare fused and
standalone programs on identical workloads using external Release timings
for prefill, inter-token latency and throughput.
