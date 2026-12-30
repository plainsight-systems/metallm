# model-semantics-and-resources

Model adapters describe computation and its persistent state. Execution
implementations choose representations and storage; the resource planner derives
load eligibility and request capacity from those requirements. These contracts
serve the library, CLI and web harness through the same catalog and planner.

## Architecture coverage

Concrete checkpoints establish the semantic requirements independently of their
file format or quantization. The configurations below pin the source schemas.

| Checkpoint | Requirements exercised |
| --- | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) | Dense gated feed-forward layers, grouped-query attention, full-context KV, Q/K normalization and tied embeddings. |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) | Heterogeneous linear/full-attention layers, routed/shared experts, convolution history, n-gram embeddings, gated residual branches and nested text/vision configuration. |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) | Routed MoE, alternating window/global attention, different local/global head geometry and positional rules, K/V sharing semantics, GELU and output softcapping. |

Qwen4's [model definition](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md)
identifies its linear mixer as Gated DeltaNet and its attention mixer as Qwen
Sparse Attention. Sparse selection, retained history and indexer state have
distinct meanings. Adapters derive exact operations, defaults and tensor
relationships from the checkpoint configuration and its matching reference
implementation.

Format support, architecture resolution and execution support are independent
capabilities. A supported container can carry an unsupported model or encoding;
a resolved model becomes loadable only with complete execution requirements.
The [default Metal kernels](metal-execution-runtime.md#default-kernel-coverage)
can satisfy those requirements for a checkpoint without a tuning profile.
The adapter supplies the [attention semantics](metal-attention.md#layer-semantics)
that determine whether a kernel is compatible.

## Workflow and ownership

```mermaid
flowchart LR
    artifact["ArtifactDescription<br/>Source metadata, tensors, programs, assets"]
    selection["Model selection<br/>Entry point and components"]
    resolve["CPU: model adapter<br/>Typed semantics and dependency closure"]
    requirements["CPU: execution implementation<br/>Bindings, storage, transforms, scratch"]
    schedule["Configuration on the installed Mac<br/>Schedules, memory layout and prepared assets"]
    planner["CPU: load assessment<br/>Eligibility, capacity, reservations"]
    prepare["Runtime: load<br/>Leases, mappings, pools and bindings"]
    run["GPU kernels / optional ANE subgraphs"]
    artifact --> resolve
    selection --> resolve
    resolve --> requirements
    requirements --> schedule
    schedule --> planner
    planner --> prepare
    prepare --> run
```

The artifact retains the complete acquired inventory and source provenance.
During acquisition, format readers discover container dependencies and model
profiles identify component assets from bounded package configuration. Acquisition
discovery and adapter resolution share model-specific tensor classification rules:
component-filtered acquisition omits a shard only when every indexed tensor in
that shard is positively identified as belonging to an unselected component,
keeps shared shards whole, and reconciles omissions against the recorded
selection. Selection identifies an entry point and the dependency closure of its
components: text decoder, auxiliary embeddings, vision encoder or prediction
head. The adapter classifies every tensor and asset as a selected dependency, an
alias, or part of an identified unselected component. Unknown tensors and
missing required dependencies produce explicit compatibility errors regardless
of component selection. Selecting text generation binds its decoder and
tokenizer while preserving the identities of other components in the artifact.

| Contract | Owner and contents |
| --- | --- |
| Source description | Format reader: physical shapes, encodings, storage extents, aliases, typed metadata and asset identities. |
| Resolved model | Model adapter: selected components, ordered layer semantics, tensor bindings, state identities, tokenizer and generation configuration. |
| Execution requirements | Execution implementation: supported semantic operations, device constraints, physical layouts, transformations, state storage and workload-dependent scratch. |
| [Execution plan](execution-planning.md) | Execution planner: immutable phase schedules, buffer assignments and cross-device dependencies for a model configuration. |
| Load plan | Planner: immutable, assessment-constructed plan carrying checked byte estimates, effective limits, allocation ownership and execution requirements for one model selection and workload. |
| Prepared model | Runtime: leased inputs, derived assets and executable resources retained through their final consumers. |

## Semantic interfaces

Layer descriptions use typed alternatives for attention and recurrent mixers,
and for dense and mixture-of-experts feed-forward operations. Each alternative
carries its own required parameters. Attention describes head geometry, masks,
retention, positional encoding and indexer dependencies. Recurrent mixers describe
their update semantics, matrix state and convolution history. MoE describes
router scoring and normalization, expert count, active selection, expert shapes
and shared branches. Ordered normalization, residual operations, activation,
gating and logit processing preserve the model's computation.

The adapter supplies the ordered weight bindings and activation for each
projection. [Metal linear algebra](metal-linear-algebra.md#what-transfers-between-models)
uses those facts to select kernels across layers and models. Routed and
shared experts keep their distinct weight identities and row assignments.

Position parameters belong to the layers that use them, including rotary
dimension, scaling parameters and local/global differences. Configuration scopes
remain explicit: a nested text configuration and its parent generation settings
are resolved with the model's defined precedence. Effective defaults retain their
origin. Tokenizer assets, special-token sets and prompt templates bind to the
selected entry point.

Tensor bindings identify component, layer, semantic role and expert or auxiliary
group. They support fused and separate storage through explicit views and
relationships. Logical shape, physical packing and quantization parameters remain
distinct. Scales, zero points and other transform inputs are named dependencies.
Tied weights and K/V relationships identify their shared owner explicitly;
shared weights alone do not imply shared runtime state.

## Persistent state and capacity

A layer can own several state objects. Each has a stable identity, logical
geometry, retention rule and reset/update semantics. Execution supplies its
encoding, alignment, allocation granularity and metadata cost.
The planner uses those rules to bind each distinct owner once. The
[sequence cache](sequence-cache.md#preparing-and-publishing-state) combines
their retained ranges and checkpoints into a snapshot's restore positions.

| Retention | Capacity rule per sequence |
| --- | --- |
| Full history | Storage grows to the configured context limit. |
| Sliding window | Retained history is capped by the semantic window. |
| Fixed recurrent state | Matrix state and convolution history have fixed geometry independent of context length. |
| Indexer or auxiliary state | Each object declares its own retention and representation. |

For token-aligned pages with `b` bytes and `B` tokens per page, full history
through position `T` costs `b * ceil(T / B)`. A window of width `W` covers
`[max(0, T - W), T)` and costs
`b * (ceil(T / B) - floor(max(0, T - W) / B))`.
The [physical layout](cache-memory-layout.md#reserving-a-continuation)
also accounts for pinned history, overlapping writes, alignment and
metadata. Each live working copy or retained checkpoint of fixed state
contributes its fixed byte size. Prefill workspace follows the workload limits.
Sparse attention's selection budget does not determine how much history must be
retained.

The planner sums distinct physical owners. Explicit aliases share one allocation;
independent states remain separate even when their shapes match. The cache budget
covers all persistent sequence state and retained prefixes. The worker cap and
context limits therefore affect full-history, windowed and recurrent models
according to their actual state requirements. Arithmetic is checked before
allocation or admission; incomplete requirements produce an incomplete assessment.

## Weight preparation and execution

Resident expert storage follows the placement plan's complete required weight
set. The number of experts activated by one token describes computation, not
resident weight capacity. Auxiliary embedding tables carry their own storage and
placement requirements. Mapped file length, resident working set and reserved
capacity are distinct quantities; CPU and GPU views of one unified allocation
share one physical owner.

During download or import, configuration consumes named sets of inputs,
including quantization auxiliaries, and persists packed outputs and their
views for the installed Mac. Derived-asset identity covers
all input content, semantic parameters affecting the transformation, selection,
encoding, transformation version/options and device compatibility. Multiple
bindings may use the same prepared owner.

Load admission atomically reserves steady capacity plus the temporary load
peak against the assessed `LoadPlan`. The runtime binds that plan's prepared
weights and [preallocated pools](memory-management.md#steady-state-storage).
It releases temporary capacity after initialization and asynchronous work
finish. The prepared owner retains steady capacity through final use.

GPU kernel contracts consume resolved operations and prepared bindings, declare
state reads/writes and scratch, and signal completion. The GPU runs output
projection, sampling and decode. The [prefill schedule](execution-planning.md#prefill-and-decode)
selects Metal or a compatible ANE implementation and accounts for all state
transfers, weight representations and working storage.
