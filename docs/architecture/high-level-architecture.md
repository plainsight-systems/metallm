# high-level-architecture

metallm is a C++23 inference library for Apple silicon with
command-line and local web applications.
Each library instance runs on one inference Mac and supports multiple active
requests. The [Metal execution runtime](metal-execution-runtime.md) runs
inference on the GPU. Eligible plans can place prefill on the ANE.

## System and execution locations

```mermaid
flowchart TB
    subgraph browser["Browser"]
        web["apps/web — harness UI<br/>Model, cache budget, worker limit, ANE prefill"]
    end

    subgraph mac["Inference Mac"]
        subgraph host["CPU — native application process"]
            cli["apps/cli — terminal input/output"]
            server["apps/server — HTTP and streaming"]
            subgraph library["Native library — embedded in each consuming app"]
                entry["Model, session and request interfaces"]
                sessions["Sessions<br/>Messages and token history"]
                models["Model acquisition, catalog and resolution"]
                planner["Execution and resource planning<br/>Phase schedules, capacity, admission"]
                text["Prompt formatting, tokenization,<br/>incremental text decoding"]
                inference["Request state and scheduler<br/>Prefill / decode orchestration"]
                cache["Sequence cache<br/>Private handles and shared prefix index"]
                runtime["Execution and resource runtime<br/>State storage, submissions, completion"]
                metal["Metal adapter"]
                anehost["Optional ANE integration"]
            end
        end
        files[("Local storage<br/>Installation profile, models,<br/>plans and prepared assets")]
        gpu["GPU — Metal kernel black boxes<br/>Model computation and token selection"]
        ane["ANE — optional compiled subgraphs"]
    end

    web <-->|"HTTP requests / streamed results"| server
    cli <--> entry
    server <--> entry
    entry <--> sessions
    entry <--> models
    entry <-->|"Settings / recommendation, placement and capacity"| planner
    models -->|"Model requirements"| planner
    files <-->|"Target profile and configured plans"| planner
    runtime -->|"Live capacity and reservations"| planner
    planner -->|"Reservation plan"| runtime
    planner -->|"Admission limits"| inference
    sessions <--> text
    text <--> inference
    entry <-->|"Stateless requests"| inference
    sessions <-->|"Turns and results"| inference
    files --> models
    models -->|"Resolved model and artifact lease"| runtime
    models -->|"Tokenizer assets"| text
    inference <-->|"Prompt / pinned resume plan"| cache
    cache <-->|"State bindings and leases"| runtime
    inference <-->|"Work and completion"| runtime
    runtime <--> metal
    runtime <-.-> anehost
    metal <-->|"Submission / results"| gpu
    anehost <-.-> ane

    site["site — public project pages<br/>Hosted on GitHub Pages; viewed in a browser"]
```

Solid edges show the primary path; dashed edges show optional ANE integration.
The boxes represent logical responsibilities. CLI and server are separate
executables: each embeds its own library instance and owns its loaded models
and resources. The web UI uses the server. The public site explains the project.

## Responsibilities and placement

| Component | Where it runs | Responsibility and ownership |
| --- | --- | --- |
| Harness UI (`apps/web/`) | Browser | Set model directory, model, cache budget, worker limit and ANE prefill policy. Show recommendations, selected execution paths, capacity, streamed text and metrics. |
| CLI (`apps/cli/`) | Mac CPU, CLI process | Arguments, terminal interaction, library lifetime and result presentation. |
| Server (`apps/server/`) | Mac CPU, server process | Serve the built web UI, provide loopback HTTP access and streaming, manage connection lifetime, and translate through the shared `api/` contract. |
| Model acquisition, catalog and resolution (`src/models/`) | CPU | Acquire and inspect model artifacts before loading full weights. Resolve architecture, tensors and tokenizer/configuration; own artifact and model identity and metadata. |
| Execution planner (`src/runtime/`) | CPU | Compile and store immutable prefill and decode schedules, accelerator bindings and storage requirements for the configured model. |
| Resource planner (`src/runtime/`) | CPU | Combine user settings, execution requirements and device capacity into load eligibility, reservation plans and admission limits. The same decisions serve every app. |
| Sessions (native library) | CPU | Bind a conversation to a loaded model, retain committed messages and token segments, and coordinate turns and their cache references. |
| Text processing (`src/tokenizer/`) | CPU | Compile tokenizer assets during acquisition, bind shared tables at load and handle prompt formatting, encoding, incremental decoding and text stops for all apps. |
| Inference control (`src/inference/`) | CPU | Admit turns and stateless requests, schedule prefill and decode, apply sampling policy and handle cancellation. Own active sequence mappings. |
| [Sequence cache](sequence-cache.md) (`src/inference/`) | CPU | Select and pin reusable state, publish private and authorized shared prefixes and evict idle snapshots. The runtime owns accelerator storage. |
| Execution and memory (`src/runtime/`) | CPU control and accelerator work | Prepare weights and programs during configuration. Allocate pools and bind resources on load. Submit work and retire storage after completion. |
| Metal adapter (`src/metal/`) | CPU | Select and specialize kernels during configuration. Own Metal devices, queues, pipelines and resource bindings. Report completion or execution errors. |
| Kernel operations (`src/metal/`) | GPU | Execute the model's numerical operations, state updates, logit processing, and token selection. |
| Optional ANE integration | CPU submission; ANE execution where supported | Execute selected compiled subgraphs and coordinate their data and completion with the runtime. |
| Project website (`site/`) | GitHub Pages and visitor's browser | Explain the project independently of the local harness applications. |

`include/metallm/` exposes the library boundary. `src/core/` supplies common types
and tensor metadata. The library emits
request results, errors, and timing observations independently of HTTP or UI.

## Configuration and resource decisions

Each installation targets one Mac. Installation records its hardware profile
once. The library, CLI and web server use that profile to configure every
downloaded or imported model. Each model's [Metal projection schedule](metal-linear-algebra.md)
binds its weights to kernels selected for that Mac. Available memory and
active reservations are live inputs to admission.

The CLI, C++ library and web UI expose the same per-model
[ANE prefill policy](execution-planning.md#ane-prefill-policy).
**Auto** selects prepared ANE prefill for eligible fresh prompts while
other requests decode on the GPU. **Enabled**
prefers eligible ANE prefill. **Disabled** keeps execution on Metal.
The web server passes the selected value to the library and returns the
same preview the CLI displays, including the recommendation, prepared
routes, memory difference and reasons. Decode stays on Metal.

The model directory is library configuration, set directly by library callers,
through the CLI, or through the web UI's server configuration. It identifies the
model store on the inference Mac.

The web UI also exposes a sequence-cache budget and an active-worker limit. Here,
**worker** means an active inference request. Idle sessions occupy no worker
slots. **Cache** means persistent KV and other sequence state, including
retained prefixes and checkpoints. The planner accounts for session messages
and token history as host memory. Weights and transient execution scratch
have separate budgets. The cache budget is shared across requests.

The algorithmic decision engine is the CPU-side resource planner in the native
library. The UI sends preferences and displays its results; the CLI uses the same
policy. Multiple requests remain active while the scheduler interleaves or
batches their accelerator work. Requests using the same loaded model share its
weights and can share immutable prefix state. Each continuation owns its writes.

| Planner input | Decision it informs |
| --- | --- |
| Cache budget, worker cap, context/output limits | Sequence capacity and request admission bounds. |
| ANE prefill policy and supported state transfers | Which eligible prefill paths to prepare for fresh and resumed prompts. |
| Model architecture, tensor formats and execution requirements | Supported models, prepared weight size and per-sequence state cost. |
| Device capabilities, usable memory budget and current reservations | Which candidate models can be loaded alongside existing allocations. |
| Prefill/decode shapes and allowed work in flight | Scratch, staging and submission reservations. |
| Runtime allocation and completion observations | Recheck capacity and release reservations when resources become reusable. |

The planner accounts for prepared weights, the cache pool, execution scratch,
loading/conversion peaks, host overhead and memory headroom. Cache capacity
depends on the model, representation and context length. Model eligibility is
evaluated against the combined footprint of existing resources and the candidate
model under the configured workload limits.

[Model semantics and resources](model-semantics-and-resources.md) defines the
layer, expert and state contracts behind these decisions. Each layer may own
full-history, window-bounded or fixed recurrent state, with separate auxiliary
state. The planner budgets their distinct physical allocations and the complete
resident weight set, including experts and auxiliary embeddings.

Settings produce a capacity preview with model eligibility and reasons for
exclusion, estimated memory use, and the effective request/context limits. The
planner requires complete resource requirements before marking a model eligible.
Applying a configuration selects or compiles a reusable
[execution plan](execution-planning.md). Load admission rechecks capacity and
charges each reservation against the available budget. A reservation
accounts for budget; the runtime acquires the physical backing. Allocation
failure releases partial reservations and returns an error.

Settings changes also go through the planner. Lower limits stop incompatible new
admissions; live state is retained until its users finish. A change that requires
draining or reloading is reported to the UI before application. Requested and
effective limits remain visible.

## Model and request flows

Model files enter through the
[acquisition and parsing workflow](model-acquisition-and-parsing.md), which
provides immutable artifacts and inspected model descriptions. For text
generation, [tokenization](tokenization.md) compiles the resolved tokenizer
during download or import. Each loaded model shares one read-only mapping
across requests.

**Configuration.** During download or import the library resolves the
selected components, compiles phase schedules and programs, packs weights
and persists the memory layout. Settings changes reuse unaffected assets.

**Load.** The planner checks the configured model against current capacity.
The runtime reserves the load peak, maps the prepared assets, allocates
pools and binds resources before admitting requests.

**Conversation.** The library exposes [sessions](sessions.md) and stateless
generation. The CLI holds a session directly. The server binds a web
conversation to a session. Each session accepts one outstanding turn and
retains completed exchanges. Different sessions run concurrently.

**Generation.** The app submits input and generation options. Text processing
reuses stable token segments and encodes the affected suffix. Inference
control admits the request within the worker cap and available sequence and
scratch reservations, or leaves it in a bounded queue.
Requests that cannot fit the configured limits are rejected with a reason.
The [scheduler](scheduling-and-execution.md) interleaves prefill and decode
across active requests and groups compatible work within the resource plan.
The [sequence cache](sequence-cache.md#admission-and-replay) follows a
private handle and searches authorized shared prefixes. The winning lease
determines where prefill starts. An exact hit with retained logits goes
directly to token selection. Each request owns its writes and sampling state.
Decode consumes selected tokens and advances that state.
The CPU supplies sampling settings; logit processing, filtering, and token
selection run on the GPU. Logits stay on the GPU through token selection.
Selected IDs and requested output metadata become
available to the CPU after completion. Incremental decoding turns IDs into text
for the app's stream.

**Completion and cancellation.** Normal stopping or a token limit commits a
session turn. Cancellation or failure preserves the previous conversation.
Each request ends with an explicit result. Cancellation stops
scheduling new work; already submitted work retains its resources until it
finishes. Output buffering is bounded: a slow consumer applies backpressure to
that request, and a disconnected server client releases its request through
cancellation. Terminal results distinguish successful completion, cancellation,
and failure.

## Memory and the kernel boundary

The runtime [reserves and binds storage](memory-management.md) for the loaded
model. Weights have model lifetime, sequence state has request or retained
context lifetime, and transient activations/scratch have execution lifetime.
In-flight submissions retain every resource they use, including during unload
or cancellation.

Apple silicon CPU and GPU resources use unified system memory. Storage modes
control access, and the runtime enforces dependencies and resource lifetimes.
[Apple GPU storage modes](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)

The generation path keeps weights, sequence tensors, and intermediate
activations available to accelerator work between steps. Host interaction carries
input tokens, control metadata and selected output tokens. The
[diagnostic harness](execution-planning.md#allocation-counting) checks
that metallm uses preallocated storage from turn submission through
streaming, session completion and final resource release. Release builds
compile out the counters and probes. GPU registers and on-chip scratch remain
internal to the kernel black boxes.

Each black box has defined input/output tensor meanings, supported shapes and
representations, state mutations, scratch needs, dependencies, and a completion
signal. The runtime uses these contracts to schedule execution and manage memory.

ANE/GPU handoffs belong inside execution: representation conversion, backing
storage, synchronization, and any duplicate weights must be accounted for there.
Apple's Metal ML passes execute compiled models and select an engine at runtime;
execution observations identify actual placement.
[Apple ML passes](https://developer.apple.com/documentation/metal/machine-learning-passes)
