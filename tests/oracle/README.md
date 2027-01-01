# External inference oracle

Use an established engine such as vLLM on suitable hardware. The oracle may be
remote; it does not need to run on the Mac executing metallm.

Follow the [inference validation criteria](../../agents/testing.md#inference-validation).
Score next-token distributions for alignment. Keep intermediate captures in
diagnostics so they can help locate discrepancies without changing the verdict.

- `clients/`: reference-engine adapters.
- `configs/`: model/tokenizer revisions and inference settings.
- `cases/`: inputs and comparison expectations.

Record model and tokenizer revisions, chat template, prompt/token inputs,
precision, sampling parameters, and engine version. Compare the outputs actually
exposed by the selected engine. Do not create CPU reference inference or kernels.
Keep credentials in environment variables and generated results in `artifacts/`.
