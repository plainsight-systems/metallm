# tokenization

The CPU compiles the tokenizer during download or local import. A model load
maps the compiled tables once. Concurrent requests share those tables and keep
their own decoding state. The CLI, server and library use the same text path.
[Sessions](sessions.md) retain reusable token segments between turns.

## From acquisition to a loaded tokenizer

```mermaid
flowchart TD
    acquire["Download or import<br/>Publish and inspect"] --> spec["Resolve TokenizerSpec"]
    load["Load configured model"] --> asset
    spec --> lookup{"Matching tokenizer.bin<br/>in the derived store?"}
    lookup -->|Yes| asset["Ready on disk"]
    lookup -->|Missing or incompatible| compile["CPU compiler<br/>Read leased local assets<br/>Build and validate tables"]
    compile -->|Success| publish["Publish by atomic rename"]
    publish --> asset
    compile -->|Error or cancellation| failure["Discard temporary output<br/>Keep source artifact"]
    asset -->|On load| bind["Map tables, bind views<br/>and initialize text pools"]
    bind --> shared["PreparedTokenizer<br/>Shared across requests"]
```

The [acquisition workflow](model-acquisition-and-parsing.md#model-loading-and-validation)
starts compilation as soon as the adapter resolves the text selection. It can
finish on a machine with no compatible execution implementation. Publication of
the source artifact and readiness of the tokenizer are separate catalog results.

### Derived asset

The compiler writes `derived/<derived-id>/tokenizer.bin`. Its identity covers
the selected tokenizer and template inputs, effective configuration, special
IDs, formatting rules, compiler version and binary format version. The store
uses digests recorded at acquisition, including the containing file's digest
and metadata keys for embedded GGUF data. Loading reads the identity and
section directory without hashing the source files again.

One writer builds each identity under a temporary name. Concurrent callers
reuse the published result. A missing, incompatible or structurally invalid
asset follows the same local build path before loading. A build failure reports
the affected input and reason. The original artifact remains available for
inspection and another build.

| Binary section | Contents |
| --- | --- |
| Header and directory | Identity, version, resource requirements, file-relative section offsets, alignments, lengths and counts. |
| Encoding | Vocabulary lookup, added tokens, normalization and splitting rules, BPE ranks or Unigram trie and scores. |
| Formatting | Compiled template instructions, control IDs and special-token insertion rules. |
| Decoding | ID-indexed offsets and lengths into contiguous piece bytes, token kinds and decoder rules. |

The loader checks the header and section ranges before binding views. Relative
offsets let each process map the file at its own address. The loader initializes
process-specific objects such as compiled regex patterns once. Mutable match
state lives in encoding scratch. The mapping stays alive through the last
request using its views.

## Interfaces and responsibilities

| Owner | Logical interface | Responsibility |
| --- | --- | --- |
| Model adapter | Inspected artifact and selection → `ResolvedModel` with `TokenizerSpec` | Identify primary and compatibility assets, template, model vocabulary capacity and special IDs. |
| Tokenizer compiler | `TokenizerSpec` and leased source assets → derived asset and resource requirements | Interpret the selected pipeline, validate IDs and build reusable tables. Report unsupported rules explicitly. |
| Tokenizer loader | Derived asset → `PreparedTokenizer` | Own the read-only mapping and immutable runtime bindings. The loaded model shares this instance across requests. |
| `PromptFormatter` | Messages, template options and prior boundaries → stable prefix and formatted suffix | Apply conversation roles, generation prompts and control-token policy. Identify which earlier spans depend on the new turn. |
| Encoder | Formatted text and control IDs, `PreparedTokenizer`, borrowed `EncodingScratch` and caller-provided output buffers → token IDs and segments | Encode affected spans directly into caller-provided or session buffers and return views over the written prefix. Release scratch when encoding ends. |
| `Session` | Committed segments and new segments → logical prompt | Retain token history across turns. Give the scheduler the complete prompt and the exact matching prefix. |
| `DecodeStream` | Prompt context and stop strings, then selected IDs → UTF-8 fragments and text-stop signal | Maintain one request's decoder context, incomplete bytes and pending stop prefixes. Finalize on termination. |
| Inference runtime | Prompt IDs and generation settings → selected IDs and completion reason | Own admission, token limits, token-ID stops, cancellation and scheduling. Sampling stays on the GPU. |

The adapter selects the source representation. The compiler selects the
algorithm and stage order from its contents. A SentencePiece model can specify
BPE or Unigram. A GGUF file can embed the vocabulary and pre-tokenizer rules.
The compiler preserves the selected profile's added-token and decoding rules.

| Text model | Behavior the compiled pipeline preserves |
| --- | --- |
| Qwen3 | NFC normalization, Unicode splitting and byte-level BPE. |
| Qwen4 MoE | Native formatting with explicit control IDs and tiktoken ranks. Compatibility assets have a distinct identity. |
| Gemma 4 | Space replacement with `▁`, BPE and byte fallback during decoding. |

The set of defined token IDs can be smaller than the model's embedding or
output capacity. The compiler checks required IDs against their model bindings
and exposes valid output IDs for sampling. The runtime uses generation stop IDs
independently of any state-reset IDs in the model.

## Multi-turn encoding

The result for a session turn must equal encoding the complete conversation
with the same template, options and tokenizer. A token segment records its
source message range, formatting dependencies and range in the ID history.
These records belong to the session. The prepared tokenizer stays immutable.

1. **Find stable input.** The formatter starts at the earliest span affected by
   new messages or changed formatting options. A previous generation prompt,
   assistant reasoning or tool exchange can change when its role in the
   conversation changes.
2. **Find a safe encoding boundary.** Reuse IDs through a boundary where the
   template, normalization, splitting and segmentation agree. An explicit
   control ID can establish that boundary. Adjacent messages alone cannot.
   If the pipeline cannot establish a stable prefix, encode from the start.
3. **Encode the suffix.** Reuse unchanged segments by reference. Compare the
   recomputed IDs against the prior continuation up to the first difference.
   This preserves an exact token match even when formatting had to restart
   earlier. The normal append path visits only the affected spans.
4. **Hand off to inference.** Supply the full token count, ordered ID ranges
   and exact matching length against the committed history. The
   [sequence cache](sequence-cache.md#admission-and-replay) uses that length
   directly for the corresponding private handle. Shared history follows
   its own token path. The resume position can precede the token match.
   Eviction still permits replay from IDs. Each turn starts a fresh decoder
   with the resulting prompt context.

## Request and streaming workflow

The sequence shows a request with text stops enabled. When only token-ID
stops and limits apply, the runtime can schedule the next step while the CPU
decodes the previous ID for display.

```mermaid
sequenceDiagram
    participant App as CLI / server / library
    participant Text as CPU text processing
    participant Run as CPU runtime
    participant GPU as Metal GPU
    App->>Run: Session turn or stateless request
    Run->>Text: Input and any retained segments
    Text->>Text: Format and encode affected spans
    Text-->>Run: Prompt segments and matching prefix
    Run->>Run: Admit and select resume position
    Run->>GPU: Prefill remaining prompt IDs
    loop While the request is active
        GPU-->>Run: Selected token ID
        Run->>Text: Advance request decoder
        Text-->>Run: Stable text and text-stop signal
        Run-->>App: Queue any visible UTF-8 fragment
        opt Generation continues
            Run->>GPU: Schedule decode with selected ID
        end
    end
    Run->>Text: Finalize with termination reason
    Text-->>Run: Remaining visible text
    Run-->>App: Any final text and completion reason
```

**Prompt encoding.** A raw prompt enters as ordinary text. The formatter
receives complete input because network chunks can split a Unicode sequence
or a BPE merge. Adjacent ordinary text spans remain eligible for segmentation
together. Explicit control IDs bypass text segmentation and form hard
boundaries. The formatter marks the control
IDs it inserts so the encoder adds each required marker exactly once. This
preserves Qwen4's distinction between control IDs and identically spelled text.

**Incremental output.** Each selected ID advances generation even when it
produces no visible text. The decoder uses prompt context for leading-space
rules and retains incomplete byte sequences until it can emit valid UTF-8.
The runtime feeds selected IDs directly into subsequent decode steps. Text
delivery to a client runs through a bounded per-request queue.

**Stops and completion.** The decoder scans new text together with the held
suffix before emission. It withholds any suffix that could complete a stop
string. A match suppresses the stop and any following text in that fragment
and signals the runtime to stop scheduling the request. At a token limit or
end token, the decoder applies the model's final-byte policy and flushes
unmatched text. Cancellation discards pending output and releases request
state once its users finish.

## Memory ownership

During download or import the compiler records table sizes, encoding scratch
requirements and decoded piece bounds. Configuration combines these with
input, output, stop-string and concurrency limits to size the
[text pools](memory-management.md#steady-state-storage). Load maps the shared
tables, binds runtime objects and allocates bounded arenas for concurrent
encodes and decoder slots for active requests.

Formatting and encoding use borrowed scratch. Prompt IDs and segment
boundaries live in turn or session storage before the encoder returns its
arena for reuse. Each decoder resets its slot at the start of a turn.
It holds incomplete UTF-8 and stop prefixes in reusable buffers and writes
stable bytes into the request's output ring. The ring retains unread bytes
through consumption. Encoding, decoding and streaming use these buffers
without growing containers or allocating a string for each fragment.
