# How much of a conversation can I reuse?

If I give a model several hundred thousand tokens of source code to review
and then ask it a second question, I'd like to avoid doing all that work
again. The tokenizer has already figured out which tokens make up the
prompt. Along the way, the model has calculated the keys and values its
attention layers use to refer back to those tokens. In an inference engine
we keep those calculations around in what's called the KV cache.

I wanted to pair the two in metallm. If I know which tokens I've already
given the model, shouldn't I know how much of the KV cache I can reuse?

## Two plus two

One of the Qwen3 test cases starts with the system message “You are a concise
assistant.” The user asks “What is 2 + 2?” and the scripted reply includes
a little reasoning followed by the answer. Here's the end of that first
turn in the format Qwen3 uses.

```text
<|im_start|>assistant
<think>
Add two and two.
</think>

4.<|im_end|>
```

Now ask “And 3 + 3?” and let Qwen3's chat template format the conversation
again. Pick it up at the same point.

```text
<|im_start|>assistant
4.<|im_end|>
<|im_start|>user
And 3 + 3?<|im_end|>
<|im_start|>assistant
```

The template left out the reasoning from the previous answer. The original
sequence had 39 token IDs. The new prompt has 46. They agree on the first
27, right through the newline after `assistant`.

The part that interests me is the `4`. It's the same token in both
versions. In the first sequence it comes after “Add two and two.” In the
second it follows the assistant header. Its position has changed, and so
has the text the model can attend to. If I reuse the cached state for the
`4`, I can carry the effect of a sentence I've just removed into the next
calculation.

That's quite a bit of trouble to get into adding two and two.

## What belongs to the model and what belongs to me?

The vocabulary, merge rules and chat template come with the model. Why
wait until I ask the first question to prepare them? I wanted that work
done at download time. When I download or import a model, metallm
[compiles those inputs](../architecture/tokenization.md) into a file the
library can map read-only at load time. A dozen conversations using that
model can share the same tables.

The next decision was to make a conversation a [session in the library](../architecture/sessions.md).
I want the same behavior whether I'm using the web harness or calling the
library from C++. The session keeps the messages, the token IDs and enough
information to tell which parts of the formatted prompt depend on which
messages. When I ask the next question, the formatter can work back from the
end of the conversation to the part it needs to reconsider.

That gives me two useful answers. The formatter can tell me where to start
encoding again. Once it's done that, I can compare the new IDs with the
ones I saved and find out how far the two sequences actually agree. In the
arithmetic example the formatter has to revisit the assistant's reply, but
the header still matches.

There's a third question for the inference engine. How far did it get, and
what state does it still have at that point? A model can select a token and
send it back to the caller before it has processed that token as input.
The session already knows the ID. The model still has work to do. And if
another request needed the memory and the runtime evicted the entire KV
cache, the session can hand the engine the IDs to process again without
having to tokenize the source code a second time.

## The copy that was still there

An early implementation could skip encoding the old text and still spend
more time on the same short follow-up as the conversation grew. It was
building a new C++ vector for the prompt and copying the IDs it had just
decided to reuse. At 735,000 tokens and four bytes per ID, that's close to
3 MB to copy every time I ask “And this?”

There's a useful property of a conversation here. I can have several
conversations in progress at once, but a single session accepts one turn
at a time. That gives the active turn exclusive use of the session's token
buffer. It can leave the beginning alone, save the part it's about to
replace and write the new ending into the same buffer. If I cancel the
request halfway through the answer, the session puts the old ending back.

On an M3 Max, the median time for that Qwen4 follow-up went from about
87 µs to 28 µs at 735,000 tokens. At 21,000 tokens it took about 29 µs
with the same change. The [measurements](../research/tokenization-and-session-performance.md)
use an empty scripted reply so you can see what the library itself costs.

That leaves me some latitude when several people are using the same
machine. If my code review has been sitting idle for an hour, I'd much
rather give an active request the memory occupied by my KV cache. When
I come back, I may have to wait for the model to process the code again.
I still have my conversation and the tokens to pick it up where I left off.
