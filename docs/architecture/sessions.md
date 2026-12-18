# sessions

A `Session` is the library handle for a conversation with a loaded model.
Callers submit new messages each turn. The library retains the conversation,
reuses unchanged token IDs on the CPU and resumes execution from the latest
usable sequence state. Evicting that state changes the cost of the next turn
without changing its prompt.

## Library interface

The CLI and native callers hold session handles directly. The server maps each
client's conversation ID to a handle in its library instance. A stateless
request supplies its complete input and uses the same scheduler for one turn.

| Operation | Result and responsibility |
| --- | --- |
| `open_session(options)` | Return an idle `Session` bound to the prepared model, copied prompt options and sharing scope. |
| `Session.submit(message, generation)` | Stage new message against the last completed turn and reserve commit capacity. Return a move-only `GenerationRequest` lease providing bounded `next_output(span)` streaming and one terminal `GenerationResult`. |
| `GenerationRequest.cancel()` | Stop scheduling the turn and discard its staged changes and unread output. The session remains usable. |
| `Session.close()` | Reject new turns, cancel outstanding work and drop idle cache handle references. |
| `generate(messages, prompt_options, generation)` | Run a stateless request and return the same move-only `GenerationRequest` lease. |

Each session accepts one outstanding turn, including time in the queue.
Overlapping submissions return a busy result. Different sessions can run
concurrently. An idle session consumes no active worker slot.

## Turn lifecycle

```mermaid
sequenceDiagram
    participant App as Caller
    participant S as Session
    participant T as CPU tokenizer
    participant R as Scheduler and cache
    participant G as Metal GPU
    App->>S: Submit new messages
    S->>T: Borrow encoding scratch for the proposed turn
    T-->>S: Reused IDs and newly encoded suffix
    S->>R: Full logical prompt and generation limits
    R->>R: Pin state and reserve growth
    R->>G: Prefill from resume position
    loop Generation
        G-->>R: Completed work and selected ID
        R-->>S: Processed position and sampled ID
        S->>T: Decode for this request
        T-->>S: Stable text and text-stop signal
        S-->>App: Publish visible bytes through the stream ring
        opt Generation continues
            R->>G: Decode with selected ID
        end
    end
    alt Normal stop or token limit
        S->>S: Commit turn and token history
        R->>R: Retain eligible state within budget
    else Cancellation or error
        S->>S: Discard staged turn
        R->>R: Retire private state after last use
    end
    S-->>App: Terminal result
```

The session commits the input messages and assistant reply together. Streamed
fragments are provisional until completion. Rejection, cancellation and failure
leave the previous conversation intact. If the turn overwrote private execution
state, the next turn can replay the committed IDs. A web disconnect cancels the
request. Closing the conversation releases the session. Submitted GPU work
keeps its resources alive through completion.

## Ownership and lifetimes

| Owner | Retained data | Lifetime |
| --- | --- | --- |
| Session, CPU | Ordered messages, roles, tool exchanges and formatting options. These define the next prompt. | Conversation |
| Session, CPU | Token IDs, segment boundaries, formatting dependencies and the processed position for retained state. | Reusable across turns, including after cache eviction |
| [Tokenizer](tokenization.md#multi-turn-encoding), CPU | Shared immutable tables, borrowed encoding scratch and a private decoder per request. | Model, encode operation and request respectively |
| Scheduler, CPU | Admission, request-to-state mappings, sampling state, progress and cancellation. | Outstanding turn |
| Sequence cache, runtime | KV pages, sliding windows, recurrent checkpoints, indexer and auxiliary state. | Active use or budgeted idle retention |

Model configuration sizes the [host pools](memory-management.md#steady-state-storage)
for the installed Mac. Turn submission borrows a move-only `GenerationRequest`
slot lease with bounded storage for prompt IDs, output IDs, response bytes and
resume lookup. Admission reserves commit capacity for the exchange before
execution begins. The scheduler assigns a prepared worker and preallocated
decoder slot. A slow reader applies backpressure to its own byte ring.
Retaining a completed `GenerationRequest` keeps its `GenerationResult` views
and unread ring bytes alive independently of the worker until the lease is
destroyed. Commit transfers the exchange into append-only, immutable reserved
session storage whose views remain valid across subsequent turns for the
lifetime of the `Session`. Cancellation returns provisional storage after its
last use.

Generated IDs and visible text are distinct. A stop marker may be hidden and
the last sampled ID may still await its forward pass. The runtime advances the
processed position only when execution has incorporated the corresponding
inputs. Reuse also requires the new prompt to contain those exact IDs.

## Finding the resume position

```mermaid
flowchart TD
    turn["Committed history and new messages"] --> format["Find the last stable formatting boundary"]
    format --> encode["Reuse stable token segments<br/>Encode the affected suffix"]
    encode --> match["Find the exact common token prefix<br/>with compatible execution inputs"]
    match --> state{"State available for all<br/>required layers?"}
    state -->|At the matching boundary| resume["Resume there"]
    state -->|At an earlier boundary| restore["Restore the earlier checkpoint"]
    state -->|Evicted or no match| replay["Start at position zero"]
    resume --> run["Process the remaining prompt IDs"]
    restore --> run
    replay --> run
    run --> next["Sample the next token"]
```

The tokenizer identifies unchanged segments and compares newly encoded IDs
where the template changed. A session can follow its retained prefix directly
without hashing the conversation each turn. The cache chooses the latest
position within that exact prefix where **every required state object** can
resume. The model, weights, execution layout, positions, masks and other inputs
must agree through that position. A complete prompt hit still needs a next-token
prediction. If the cache holds only sequence state, resume early enough to
process the final prompt token and produce logits.

For example, a Qwen3 template can omit the previous assistant's thinking block
when a new user message arrives. The next prompt diverges immediately after
the assistant header. The runtime can reuse the prefix through that header
and replay the visible answer followed by the new user turn.

| Model | What makes a position usable |
| --- | --- |
| Qwen3 | Full-history KV covers the prefix. A shorter match can use the corresponding logical range. |
| Gemma 4 | Global KV and each layer's required window are present at that position. Shared KV owners count once. |
| Qwen4 MoE | Attention and indexer history, recurrent state, convolution history and n-gram state agree at the same position. Restore an earlier checkpoint and replay if necessary. |

## Sharing and eviction

Reuse defaults to the session. A caller can authorize a shared scope for
sessions using a common prefix, such as several agents working with the same
repository context. The cache shares completed, immutable prefix state.
Each continuation owns its writes, copying a shared partial page or mutable
checkpoint before modifying it.

The [planner](model-semantics-and-resources.md#persistent-state-and-capacity)
budgets session messages and token history as host memory. The sequence-cache
budget covers active state, retained prefixes and checkpoints, charging shared
allocations once. Admission checks the full context and output allowance even
on a cache hit. It pins the chosen state and reserves space for growth before
submission. A queued turn rechecks available state at admission. Under
pressure, active work takes priority over idle prefixes.
An allocation becomes reusable after its final owner and in-flight submission
release it.
