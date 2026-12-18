# Tokenization and session performance on an M3 Max

I wanted to know how much CPU work a short follow-up adds when the conversation
already contains a few hundred thousand tokens of source code. To get at that
question, the benchmark measures two operations separately. One encodes a
file from scratch. The other submits a new message to a session that already
has the token IDs for the preceding turns.

At roughly 735,000 tokens of Qwen4 history, the median time to submit a
follow-up and receive a scripted completion fell from **86.92 µs to 27.83 µs**.
The largest change was in how the session handled IDs it already had.

## Adding a turn

Both implementations reuse previously encoded text. The first builds a new
vector for each turn and copies the reusable IDs into it. The second keeps
the session's buffer, saves the portion about to change and replaces that
portion in place. The saved IDs let the session roll back a failed turn.

| Tokenizer | Starting prompt IDs | Copy prefix, p50 | Replace tail, p50 | Copy prefix, p95 | Replace tail, p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 20,069 | 34.46 µs | 29.58 µs | 40.13 µs | 35.25 µs |
| Qwen4 | 21,091 | 30.96 µs | 29.04 µs | 37.71 µs | 35.13 µs |
| Qwen4 | 210,136 | 45.04 µs | 27.75 µs | 50.13 µs | 33.04 µs |
| Qwen4 | 735,261 | 86.92 µs | 27.83 µs | 97.67 µs | 33.54 µs |
| Gemma 4 | 24,073 | 27.63 µs | 24.29 µs | 31.21 µs | 30.00 µs |

Each initial message contained 1,000 copies of this line, including the
trailing newline, for 69,000 bytes per message.

```cpp
if (auto ok = load_model(store, device); !ok) { return ok.error(); }
```

Qwen4 ran with 1, 10 and 35 such messages. Qwen3 and Gemma ran with one.
An untimed request established the history with “Review the above.” Each
timed turn then asked “And this?” in the same session. The table gives the prompt
length at the first timed turn. The conversation grew a little with each
sample.

The timer ran from `Session::submit` through `GenerationRequest::wait`.
It included prompt preparation, worker startup and committing the turn.
A scripted executor reported the prompt processed and returned an empty
reply. This isolates the cost a caller incurs before accounting for model
execution. The test exercised neither a populated key/value (KV) cache nor
GPU prefill, sampling or generation.

The three Qwen4 medians stayed within 1.3 µs of one another after the change.
That result applies to a short, stable follow-up. A template change can
require more work, and growing the vector can still move its contents.

## Encoding source code

For the separate encoding test, the input was the 45,786 bytes in the six
[C++ source files under `src/core`](../../src/core/) at `a3351a5`,
concatenated in Git path order. Each call to `encode_ordinary` used a loaded
tokenizer and reusable scratch. All three ID sequences matched their
external references exactly.

| Tokenizer | IDs | Before, p50 | After, p50 | After, p95 | After, million IDs/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 12,925 | 5.110 ms | 4.832 ms | 4.994 ms | 2.67 |
| Qwen4 | 14,396 | 4.288 ms | 4.169 ms | 4.346 ms | 3.45 |
| Gemma 4 | 15,568 | 2.914 ms | 2.725 ms | 2.784 ms | 5.71 |

The same file produced three different token counts. For the question
“How long does it take to feed this file to the tokenizer?” I find elapsed
time more useful than tokens per second. The smaller timing differences
also warrant some caution given run-to-run variation on one machine.

### Temporary storage

| Tokenizer | Scratch retained before | Scratch retained after |
| --- | ---: | ---: |
| Qwen3 | 311,102 B | 48,960 B |
| Qwen4 | 309,185 B | 47,020 B |
| Gemma 4 | 97,781 B | 97,760 B |

The Qwen tokenizers use regular expressions to split text. The earlier
implementation saved every match and, for non-ASCII input, built a table
to translate UTF-16 offsets into UTF-8 byte positions. Matches arrive in
order. The [regex implementation](../../src/tokenizer/unicode_regex.mm)
now advances a pair of offsets as it visits each match and intervening gap.
Gemma uses a different splitting algorithm.

A longer Qwen4 case shows why this matters. A line containing `// test 🤘`
followed by 12,000 copies of the C++ line above totaled 828,013 bytes. The
earlier encoder had already allocated 11,646,453 bytes when it checked the
4 MiB limit and rejected the input. The revised encoder returned all
**252,006 IDs** in agreement with tiktoken and retained **828,204 bytes**
of scratch.

The table measures storage retained after the call. The earlier counter
summed container capacities. The revised allocator accounts for live bytes
and checks the limit before allocating, including when old and new buffers
overlap during growth. The figures exclude input, returned IDs, mapped
tables and Foundation's internal allocations. Peak process memory would
require a separate measurement.

## Measurement details

The machine was an Apple M3 Max with 128 GiB of unified memory running
macOS 26.7.3. Both arm64 builds used Apple Clang 17, with `-O3` for the
Release library and `-O2` for the driver. Both libraries came from the same
working tree during development. The earlier library was a local build.

Each of three paired runs used three warmups per workload, followed by
31 encoding calls or 101 session turns timed with `std::chrono::steady_clock`.
The order was original first, revised first, then original first. Each table
reports the median of the three run-level medians or 95th percentiles.
Throughput divides the ID count by the reported median duration.

The model inputs were pinned tokenizer files and model metadata. The ordinary
text comparisons used [Hugging Face Tokenizers 0.22.1](https://pypi.org/project/tokenizers/0.22.1/)
with automatic special tokens disabled for [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
and [Gemma 4 26B A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52).
[tiktoken 0.12.0](https://pypi.org/project/tiktoken/0.12.0/) used the ranks
and splitting expression from [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).

A separate check exercised 30 turns for each tokenizer with reasoning
preservation enabled and disabled. On all 180 turns, the IDs passed to the
executor matched a fresh encoding of the conversation. The committed IDs
also matched the prompt followed by the scripted reply.

[How much of a conversation can I reuse?](../technical-writeups/reusing-a-conversation.md)
explains how the chat template and the model's execution state affect that
decision.
