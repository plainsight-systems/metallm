# model-acquisition-and-parsing

metallm acquires model files into an immutable local artifact store, reads them
through format-specific readers, and exposes a common model description to the
catalog and resource planner. Downloads and imports apply the model
configuration for the installed Mac. The derived store holds the compiled
tokenizer, logical graph, execution plan, memory layout and prepared
representations alongside the immutable source artifact.

## Workflow and execution locations

```mermaid
flowchart TB
    ui["Browser UI"]
    subgraph cpu["Inference Mac — CPU"]
        cli["CLI"]
        server["Local server"]
        acquisition["Acquisition service<br/>Resolve, discover files, transfer, verify"]
        readers["Format readers<br/>Discover dependencies and inspect"]
        artifact["ArtifactDescription<br/>Identity, files, metadata, representations"]
        adapter["Model adapter<br/>Architecture, tensor roles, tokenizer, state"]
        compiler["Tokenizer compiler"]
        catalog["Model catalog<br/>Availability, compatibility, load eligibility"]
        planner["Model configuration<br/>and load assessment"]
        prepare["Load and bind"]
        runtime["Prepared model and execution runtime"]
    end
    remote["Remote source<br/>Hugging Face / HTTPS"]
    local["Existing local files"]
    subgraph disk["Local storage"]
        staging["Private staging area"]
        store["Immutable artifact store"]
        tokenizer["Compiled tokenizer"]
        derived["Logical graphs, execution plans<br/>and prepared assets"]
        index["Model index<br/>Recorded descriptions"]
    end
    accelerators["GPU / optional ANE"]

    ui <-->|"HTTP controls and progress"| server
    cli <--> acquisition
    server <--> acquisition
    remote --> acquisition
    local --> acquisition
    acquisition <--> staging
    acquisition <-->|"Metadata / required files"| readers
    acquisition -->|"Publish complete artifact"| store
    store --> readers
    readers --> artifact
    artifact -->|"Record once"| index
    index -->|"Lease-free description"| catalog
    index --> adapter
    adapter -->|"TokenizerSpec"| compiler
    compiler -->|"Publish once"| tokenizer
    tokenizer -->|"Text storage requirements"| planner
    tokenizer -->|"Map read-only"| prepare
    adapter -->|"Resolved model description"| planner
    planner <--> derived
    planner -->|"Eligibility and memory estimate"| catalog
    cli <--> catalog
    server <--> catalog
    planner -->|"Accepted reservation plan"| prepare
    store -->|"Lease and mapped weights"| prepare
    derived -->|"Prepared weights, programs and layout"| prepare
    prepare --> runtime
    planner <-->|"Pack weights and compile programs"| accelerators
    runtime <--> accelerators
```

Acquisition, parsing, model resolution, tokenizer compilation and planning run
on the CPU. Configuration coordinates CPU and accelerator work. The CLI
and server use the same library operations. The web UI sends selections and
renders progress, inspection results, and eligibility reasons.

### Model directory configuration

`ModelStoreConfig.model_directory` sets the model store root. The library has no
default: every caller supplies the root explicitly. The CLI exposes `--model-dir`,
and the web UI updates it through the server's configuration interface. The path
belongs to the filesystem of the process hosting the library; a web selection
refers to the server's disk.

Development builds of the CLI and server default to the repository's ignored
`models/` directory. The build configuration supplies that path to the
applications; release builds have no default and require `--model-dir`.

The configured root contains `staging/`, `artifacts/`, `derived/` and `index/`. The library
validates access and initializes the store before applying the setting, then
reports the effective directory to callers. Changing the root applies to new
operations; existing transfers, artifact handles and prepared models retain
their original store ownership through completion. Existing files stay in their
original location.

### Model loading and validation

New downloads and imports start in staging. The selected configuration
determines which assets to prepare. A load starts with the saved plan and
its dependencies. Matching records reuse the inspection result and prepared
assets without repeating transfer verification or parsing the weights.

```mermaid
flowchart TD
    staged["Stage download or import"] --> integrity{"Required files, sizes and<br/>available digests match?"}
    integrity -->|No| unpublished["Acquisition error<br/>No publication"]
    integrity -->|Yes| publish["Publish complete artifact"]
    publish --> index["Read the model index"]
    local["Load configured model"] --> match{"Plan and assets current?"}
    match -->|Yes| fit
    match -->|No| index
    index -->|Missing or stale| inspect["Check format, ranges<br/>and shard consistency<br/>Record the result"]
    index -->|Current| valid{"Inspection passed?"}
    inspect --> valid
    valid -->|Yes| resolve{"Architecture, tensors and<br/>tokenizer resolve?"}
    valid -->|No| invalid["Return inspection error"]
    resolve -->|Yes| assets["Reuse or build the tokenizer<br/>and logical graph independently"]
    resolve -->|No| unsupported["Model resolution error"]
    assets -->|Failure| unavailable["Report configuration error<br/>Keep artifact and prior plan"]
    assets --> execution{"Compatible execution<br/>on the installed Mac?"}
    execution -->|None registered| incomplete["Incomplete assessment"]
    execution -->|Yes| policy{"Can the configured ANE prefill<br/>policy be satisfied?"}
    policy -->|Enabled unavailable| unavailable
    policy -->|Yes| schedule["Compute schedules and memory layout<br/>Reuse or build packed weights and programs"]
    schedule -->|Failure| unavailable
    schedule --> stored["Publish configuration and plan"]
    stored -->|Load requested| fit{"Workload and peak<br/>memory fit limits?"}
    execution -->|Incompatible| incompatible["Ineligible on this device"]
    fit -->|No| ineligible["Report eligibility reasons"]
    fit -->|Yes| plan["Create immutable LoadPlan"]
    plan --> reserve{"Reserve peak against<br/>current capacity?"}
    reserve -->|Yes| prepare["Check plan and reservation<br/>against the installation profile"]
    reserve -->|No| busy["Insufficient capacity<br/>No new reservation"]
    prepare -->|Pass| weights["Lease artifact and prepared assets<br/>Map tables and weights<br/>Allocate pools and bind resources"]
    prepare -->|Fail| release["Release full reservation"]
    weights -->|Failure or cancellation| cleanup["Wait for submitted work<br/>Free resources and lease"]
    cleanup --> release
    weights -->|Success| steady["Release temporary capacity"]
    steady --> ready["Ready for inference<br/>PreparedModel holds lease<br/>and steady capacity"]

    classDef stop fill:#fff1e6,stroke:#b45309,color:#78350f
    class unpublished,invalid,unsupported,unavailable,incomplete,incompatible,ineligible,busy,release stop
    classDef success fill:#dcfce7,stroke:#15803d,color:#14532d
    class stored,ready success
```

### Acquire and inspect

1. **Resolve the selection.** Resolve the source, revision and selected model
   variant into a download plan. Hugging Face branches/tags resolve to a commit;
   a quantization or filename selector identifies files within that revision.
   Explicit dependencies from other sources carry their own pinned identities.
2. **Discover the complete file set.** Read bounded package-metadata ranges from
   the source into memory (range requests for remote sources) and let
   the appropriate reader identify required shards, external tensor data,
   configuration, tokenizer assets, auxiliary embedding data and program files.
   Component selection and its dependency closure identify required assets;
   acquisition records the selection and component ownership. Follow dependencies
   until the selected package is complete. The plan records paths, roles, expected
   sizes, source validators and available digests.
3. **Acquire into staging.** Stream files with bounded buffers and bounded
   transfer concurrency. Local import creates a store-owned snapshot of the
   selected files. Progress and cancellation are observable for each operation.
4. **Verify and publish.** Verify transferred lengths and available source
   digests, calculate local content digests, and close the manifest over the
   required file set. The complete artifact directory, manifest included, is
   assembled in staging and published by one rename into `artifacts/<id>`.
   Readers opening the artifact see the complete set. The acquisition result
   is an `ArtifactHandle`.
5. **Inspect and index.** Format readers validate the completed files and
   produce an `ArtifactDescription`: metadata, storage ranges and program
   representations. Tensor payloads remain in their source storage. The
   description, or the typed inspection error, is recorded in the model index
   (`index/<id>`), once per inspector version and parse limits. The catalog
   and loading read the record; neither re-parses the artifact nor holds its
   lease to list it.

Metadata discovery establishes acquisition dependencies. Full inspection checks
the actual files, tensor extents, and cross-file consistency. A completed download
can therefore have a parsing error or unsupported encoding recorded separately.

### Resolve and compile the tokenizer

After inspection the model adapter resolves the architecture, tensor roles,
quantization relationships, tokenizer identity, input/output bindings and
persistent sequence state. For text generation, the acquisition workflow passes
the resolved `TokenizerSpec` and leased files to the CPU tokenizer compiler.
It publishes `derived/<derived-id>/tokenizer.bin` independently of accelerator
availability. The catalog reports tokenizer readiness separately from artifact
publication and execution eligibility.

The [tokenization architecture](tokenization.md#from-acquisition-to-a-loaded-tokenizer)
defines the asset identity, binary layout and local rebuild path. A missing or
incompatible asset is rebuilt from the published files before loading.

### Prepare for loading

1. **Configure during acquisition.** The graph compiler records operations
   and dependencies. [Execution planning](execution-planning.md) combines the
   installation profile, tokenizer requirements, workload limits and
   [ANE prefill policy](execution-planning.md#ane-prefill-policy). New
   selections default to Auto. The catalog keeps the caller's choice and
   the planner's recommendation with the configuration.
   The backend packs weights and compiles reusable programs. The planner
   persists their identities, phase schedules, [memory layout](memory-management.md)
   and load costs. A settings change rebuilds only affected parts from local
   inputs. The catalog reports configuration readiness separately from the
   capacity available to load the model now.
2. **Load a configured model.** The resource planner assesses the saved
   requirements against live capacity. Admission reserves the peak against
   the resulting immutable `LoadPlan`. The runtime leases the artifact and
   derived assets, maps tokenizer tables and prepared weights, creates the
   pools and binds process-local device resources.
3. **Publish the loaded model.** After initialization finishes, the runtime
   releases temporary capacity. The `PreparedModel` retains the steady
   reservation, source mappings and derived assets through final use.
   Requests share one immutable `PreparedTokenizer`. Failure or cancellation
   unwinds partial resources before releasing the entire reservation.

## Common model artifact

`ArtifactDescription` is an immutable, lease-free description with a common
envelope and typed representations; `ModelArtifact` binds one to its lease and
storage views. A package can expose several representations. Configuration
selects the compatible representation explicitly.

| Part | Contents and invariant |
| --- | --- |
| Identity and manifest | Artifact ID, source identities, resolved revisions, selected variant, file roles, paths, lengths and content digests. Source validators and content digests have distinct fields. |
| Metadata | Typed source metadata with provenance, plus references to configuration, tokenizer, prompt-template and generation assets. |
| `TensorSet` | Named tensors referring to storage objects. Descriptors preserve dimensions, dimension order, strides where applicable, byte order, source encoding and validated storage extents. Shared-storage aliases remain explicit. |
| `GraphProgram` | Graph dialect/version, operator domains and versions, functions/subgraphs, attributes, typed inputs/outputs, symbolic dimensions, and initializer/storage bindings. |
| `FrameworkProgram` | Source or compiled form, framework identity, package files, compatibility requirements, entry points and input/output/state bindings exposed by the framework. Internal weights remain framework-owned assets. |
| Backing owner | Artifact lease, open files, mappings and bounded decoded storage that keep every descriptor or borrowed view valid. |

Storage references distinguish file ranges, shared storage views, embedded values
and encoded payloads requiring materialization. Packed protobuf integer fields
declare their element width; materialization rejects values outside it. Shape and byte extent are
separate: block quantization includes packing and auxiliary data, and strided
views can share storage. Readers preserve source encodings; adapters resolve
relationships such as packed weights with separate scales or zero points.

The model adapter produces a `ResolvedModel` from these descriptions. It owns
semantic tensor-name mapping, cross-tensor shape checks, tied-weight relationships,
graph interpretation, and tokenizer/configuration consistency. It also establishes
the generation bindings: prefill/decode inputs, persistent state, and logits for
GPU sampling. Configuration owns layout conversion and program compilation.
Loading instantiates the resources that use those assets.

[Model semantics and resources](model-semantics-and-resources.md) defines the
resolved layer, component, binding and state contracts. Adapters preserve nested
configuration scopes and classify the complete acquired inventory. Model
selection identifies an entry point and its required components; the description
retains identities for acquired components outside that selection. Format,
architecture and execution compatibility remain separate catalog results.

## Format reader responsibilities

| Reader | Acquisition dependencies | Inspection and representation |
| --- | --- | --- |
| GGUF | Selected file or complete split set; associated assets named by the package | Validate headers, typed metadata, tensor directory, block encodings and split consistency. Produce a `TensorSet` with architecture/tokenizer metadata. |
| Safetensors package | Selected tensor files, shard index, model/quantization configuration and tokenizer assets | Validate JSON directories and payload extents; reconcile shard index and actual tensors. Produce a `TensorSet` while preserving packing carriers and auxiliary tensors. |
| PyTorch checkpoint | Selected checkpoint shards, storage records, model configuration and tokenizer assets | Interpret the supported declarative state-dictionary serialization: tensor reconstruction records, storage IDs, offsets, dimensions and strides. Produce a `TensorSet` preserving storage sharing. Unsupported serialized objects receive a typed compatibility error. |
| ONNX | Graph file and its external-data dependencies | Parse graph/operator versions, nested graphs, attributes, input/output shapes and initializers. Produce a `GraphProgram` with embedded or external tensor bindings. |
| Core ML | Model specification/package, referenced weights and functions, or compiled package | Produce a `FrameworkProgram` with model type, metadata and bindings. Inspectable graph forms also expose a `GraphProgram`. Configuration compiles source packages or selects compatible compiled packages. |

PyTorch inspection uses a restricted declarative state-dictionary reader. Its
accepted profile specifies archive layouts/compression, serialization opcodes,
built-in tensor reconstruction records and tensor layouts. Unsupported custom
objects receive a compatibility error. Model semantics come from registered
adapters. ONNX external-data references resolve within the acquired package.
Core ML loading and compilation remain in the framework adapter. Each reader
declares its accepted format versions and encoding features and returns a precise
unsupported-feature result otherwise.

### Accepted reader profiles

| Reader | Accepted | Rejected as unsupported |
| --- | --- | --- |
| GGUF | Versions 2 and 3, little-endian; power-of-two `general.alignment` (default 32); aligned, in-bounds, non-overlapping tensor extents; known GGML type codes; numbered split series with consistent `split.*` metadata | Big-endian files, unknown type codes |
| Safetensors | Header starting with `{`, strict UTF-8 JSON without duplicate keys; data region covered without holes or overlaps; shard index naming every tensor exactly once (component-filtered selections may omit a shard only when every indexed tensor in it is positively identified as an unselected component for that selection) | Dtypes outside the encoding table |
| PyTorch | ZIP/ZIP64 archives with stored members, `data.pkl` pickle protocols 2–5 limited to state-dictionary opcodes and the tensor/storage rebuild globals | Compressed members, legacy non-ZIP serialization, any other global |
| ONNX | `ModelProto` with nested graphs, local functions and external data inside the artifact | External data outside the artifact; a tensor name repeated across graphs or functions |
| Core ML | `.mlmodel`, `.mlpackage` and `.mlmodelc`; ML programs also exposed as a MIL `GraphProgram` | Compiled-package bindings before preparation; a tensor name repeated across MIL functions |

Execution implementations register explicitly. Without one able to run a
resolved model, its assessment is incomplete and names the missing
implementation.

## Interfaces and ownership

These operations define the logical library interfaces and their results.

| Interface | Inputs → outputs | Owner and responsibility |
| --- | --- | --- |
| Source resolver | `SourceRequest`, variant selection → `DownloadPlan` | Acquisition owns remote identity, credentials, revision resolution and transport metadata. Credentials remain outside persisted manifests and progress events. |
| Dependency discovery | Bounded package metadata and component selection → required file references | Readers interpret manifests, shard indexes and external references; model profiles identify component and auxiliary assets. Acquisition resolves and fetches the combined file closure. |
| Acquisition service | `DownloadPlan`, cancellation → operation progress and `ArtifactHandle` | Own transfers, staging, verification and publication. A writer lock for the resolved source and selection coordinates concurrent acquisitions. |
| Artifact store | `ModelStoreConfig`, artifact ID → `ArtifactHandle` | Own the configured root, immutable files, manifests and leases. Deletion waits for readers and prepared models to release their leases. |
| Format reader | `ArtifactHandle`, parsing limits → `ModelArtifact` | Own format validation and metadata/index construction. `ModelArtifact` is the lease-free `ArtifactDescription` bound to the lease and mappings that back storage views. |
| Model index | Store, artifact ID, parsing limits → manifest and `ArtifactDescription` or inspection error | Record each artifact's inspection outcome under `index/` and serve it without a lease. Rebuild records that are missing, damaged, foreign, or from another inspector version or limits. Failures of the attempt, such as an unreadable file, are returned but not recorded. |
| Model adapter | `ArtifactDescription`, model selection → `ResolvedModel` | Own model semantics and select tokenizer assets through `TokenizerSpec`. |
| Tokenizer compiler | `TokenizerSpec` and leased inputs → compiled tokenizer asset | Build and publish reusable tables and formatting instructions during download or import. |
| Resource planner | `ResolvedModel`, execution plan, tokenizer requirements, capabilities, settings and current usage → eligibility and immutable `LoadPlan` | Own memory estimates, reservations and admission limits. Only assessment constructs a `LoadPlan`. |
| Model configuration | Resolved selection, installation profile, workload and ANE prefill policy → stored `ExecutionPlan` and derived assets | Recommend and select placement, compute the layout and schedules, prepare weight representations and compile programs. |
| Load preparation | Leased assets, immutable `LoadPlan` and bound reservation → `PreparedModel` | Map the shared tokenizer and weights, allocate pools and bind runtime resources. |
| Model catalog | Source/artifact IDs → availability, inspection, tokenizer readiness, compatibility, eligibility and operation progress | Combine indexed inspection results with derived asset status and assessment. Entries hold no lease. Return reasons alongside each decision. |

### Identity, locks and leases

| Item | Rule |
| --- | --- |
| Artifact ID | SHA-256 over the canonical encoding of source identities, resolved revisions, variant selection and each file's path, length and content digest. Re-acquiring a pinned selection finds the published artifact. |
| Writer lock | An exclusive `flock` per download plan under `staging/`. A concurrent acquisition in any process waits, then observes the published artifact. |
| Model index record | `index/<id>`: a versioned binary record keyed by the artifact ID, inspector version and parsing limits, written by rename while a lease is held. Decoding checks every reference against the manifest. Deletion removes it. |
| Lease | A shared `flock` on the artifact's lease file, held by `ModelArtifact`, preparation and prepared models; never by catalog entries or index records. Deletion refuses new leases with a deletion marker that the deleting process holds locked, then takes the exclusive lease lock, so it waits for every process's readers and prepared models. A marker no process holds is stale and ignored. |
| Transport | `HttpTransport` performs one exchange without following redirects; acquisition handles redirects, ranges and validators. Callers supply credentials explicitly; the Hugging Face token is sent only to the configured endpoint host. |
| Retry | Library operations do not retry internally. Errors state their retryability and the caller decides. |

The configured model directory separates staging, original artifacts and derived
assets. Original artifacts are immutable. Compiled tokenizers use recorded
input digests, effective configuration and compiler and format versions.
Execution assets are keyed by
all input content and transform dependencies, effective semantic parameters,
component selection, transformation version/options, encoding, and relevant
device/OS/compiler compatibility. The runtime retains each mapping or resource
through its final asynchronous consumer. Mapping size, resident memory and
planner reservations are tracked separately.

## Completion, failure and resource rules

- **Resume preserves identity.** A persisted partial transfer records its source
  identity, validator and verified length. Resume requires matching identity and
  a valid server range response; changed content or incompatible responses cause
  a clean restart. Local content hashes identify bytes; expected source digests
  provide the comparison for integrity verification.
- **Publication is transactional.** An artifact becomes visible only through
  the rename of its complete staged directory. Interrupted operations retain
  eligible resumable data in staging. Retry reconciles already verified files and publishes one complete
  manifest. Acquisition reports success only after publication.
- **Operations are bounded.** Transfer buffers, concurrent downloads, disk use,
  metadata sizes and nesting, tensor counts, and decoded temporary storage have
  explicit limits. Download concurrency is separate from inference worker count.
  Artifact-store disk limits are separate from the inference sequence-cache budget.
- **References stay within their artifact.** Package paths, shard references,
  archive members and symlink resolution are validated against the store root.
  Tensor address calculations use checked arithmetic and the size of the same
  owned backing used for access.
- **Compatibility is explicit.** Acquisition completeness, structural validity,
  model support, tokenizer readiness, device compatibility and memory eligibility
  are separate results.
  Insufficient metadata produces an incomplete assessment with named missing
  requirements. A load requires a complete, accepted resource plan.
- **Cancellation has one terminal result.** Before publication, cancellation
  ends acquisition with resumable staging retained according to disk policy.
  Publication completes acquisition. Cancelling configuration discards
  unfinished output and preserves the published artifact and prior plan.
  During preparation, submitted accelerator work retains its resources until
  completion, then releases reservations. Errors identify stage, artifact/file,
  cause and retryability.

## Design basis

| Engine mechanism | Decision in metallm |
| --- | --- |
| vLLM resolves model, configuration and tokenizer repositories individually; llama.cpp builds HF URLs and snapshot paths from a resolved commit. [vLLM source](https://github.com/vllm-project/vllm/blob/36b0fd4d9409bb0c50543d19bd2a5f0c0dc36a7a/vllm/config/model.py#L637-L725), [llama.cpp source](https://github.com/ggml-org/llama.cpp/blob/de96f03cdc2114d6f00a2eae251e8ec800957907/common/hf-cache.cpp#L282-L352) | Record identity for every constituent source and distinguish revision from model-variant selection. |
| HF snapshot acquisition assembles individually downloaded files, with offline completeness checks dependent on cached file listings. [Hub source](https://github.com/huggingface/huggingface_hub/blob/1cf47c3b88b1e2545194c2d5312c1d7f9ed89a4e/src/huggingface_hub/_snapshot_download.py#L522-L606) | Publish a manifest covering the complete selected artifact as the acquisition success boundary. |
| vLLM's GGUF plugin builds a model-specific name/layout plan before constructing and loading the model. [Plugin source](https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/loader.py#L159-L232) | Keep container inspection, semantic adaptation and execution preparation as distinct interfaces. |
| vLLM's PyTorch iterator uses `torch.load(weights_only=True)` to reconstruct a shard dictionary. [Checkpoint reader](https://github.com/vllm-project/vllm/blob/36b0fd4d9409bb0c50543d19bd2a5f0c0dc36a7a/vllm/model_executor/model_loader/weight_utils.py#L1452-L1499) | Define the native reader's accepted serialization profile explicitly and preserve storage/view relationships. |
| llama.cpp transfers mappings used by mapped buffers into the loaded model's ownership. [Loader source](https://github.com/ggml-org/llama.cpp/blob/de96f03cdc2114d6f00a2eae251e8ec800957907/src/llama-model.cpp#L2159-L2183) | Retain backing owners through prepared-model lifetime and final in-flight use. |

## Format references

- [GGUF specification](https://github.com/ggml-org/ggml/blob/bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4/docs/gguf.md)
- [Safetensors format](https://github.com/safetensors/safetensors/blob/4d5192420099720383d9447b165348b0328ec8fc/README.md#format)
- [PyTorch serialization and storage sharing](https://docs.pytorch.org/docs/2.15/notes/serialization.html)
- [ONNX external tensor data](https://onnx.ai/onnx/repo-docs/ExternalData.html)
- [Core ML model specification](https://apple.github.io/coremltools/mlmodel/Format/Model.html)
- [Hugging Face revision-specific downloads](https://huggingface.co/docs/huggingface_hub/guides/download)
