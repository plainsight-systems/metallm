# Testing

Tests protect public contracts: results, refused inputs, ownership and lifetime,
failure behavior, and invariants another component depends on. Before adding a
scenario, name the contract and the change it catches that the compiler or an
existing scenario does not already catch.

A behavior-preserving refactor leaves contract tests intact. Do not test private
helpers merely because they exist, prescribe internal call sequences, or expose
implementation details for tests. A contract change changes its tests deliberately.
Do not test what a thin wrapper forwards to a standard-library or platform call.
Prefer table-driven cases and shared expensive fixtures over scenario sprawl.

Unit tests exercise isolated contracts. Keep integration checks to a small set
that establishes real boundaries work together. State what each check observes;
do not turn an end-to-end result into evidence for an unobserved internal change.
Reuse parsed fixtures when testing adapter decisions. Exercise actual import,
publication and durable storage where the contract depends on those operations.

For model acquisition and parsing, use at most one local integration probe:
acquire a small fixture from a controlled source, publish it into a configured
temporary model store, and inspect it through the public library interface.
Keep parser results, rejected inputs, artifact completeness, cancellation and
ownership behavior in focused contract tests. Transport and filesystem wrappers
do not each get an integration test.

## Verification levels

Choose the level for the work. For documentation alone, check the affected
links, commands and diff. For native code, use `./scripts/check.sh` from the
repository root. See [development](../docs/development/README.md#verification)
for examples.

1. **During implementation** use `edit` with the affected test targets and
   a matching CTest expression. Rebuild the affected targets after a fix.
   Use the full Debug host suite when the change crosses many components.
2. **At completion** run `complete` once on the finished tree. It checks
   configuration, formatting, Debug host contracts and static analysis,
   including the diagnostic tools. Combine applicable options in one run.
   Add `--release` for optimized code, performance or build configuration,
   `--sanitize` for memory, lifetime, concurrency or parsing changes and
   `--alloc` for steady-state paths, pools or diagnostics. For build or test
   wiring, also verify the `ci-unit` preset locally.
3. **Before pushing** run `pre-push --oracle COMMAND [ARGS...]` on the
   revision being pushed. It includes completion with all three options,
   the local GPU suite and the supplied external comparison. When pushing
   immediately, this run also serves as completion. Supply the actual
   comparison command last. It must fail on a mismatch or missing coverage.

Rerun checks affected by a subsequent change or failure. Explain which risk
any additional run covers. Avoid repeating repository-wide formatting or
static analysis for each preset. Report the commands, results and gaps.

## Inference validation

Use an established external engine and the same weights, tokenizer, template,
input IDs, positions, cache history, precision and generation settings. Record
the model revision, engine version, device, chunking and paths exercised. Run
comparisons offline from the serving path. Keep numerical checks and captures
out of Release and performance builds. See [oracle layout](../tests/oracle/README.md).

Keep three questions separate.

- **Kernel correctness.** Compare an individual operation on identical inputs
  and history against its external counterpart. Enforce the operation's frozen
  shape, finiteness, pointwise, relative L2 and cosine requirements. Never
  implement a parallel CPU reference.
- **Execution correctness.** Require cache isolation, position and visibility
  semantics, copy-on-write preservation, batch ordering, safe lifetimes and
  plan reopen parity. Require exact results where arithmetic order and
  precision are preserved.
- **Oracle alignment.** Score next-token distributions. Intermediate
  activations, residuals and KV values from independently accumulated histories
  are diagnostic only. Use them to localize failures and understand drift.
  They never decide alignment or excuse an output failure.

### Frozen Qwen3-0.6B BF16 alignment criteria

Run MLX-LM with 128-token prefill chunks for the reference and 64-token
chunks for the self-agreement control. Feed identical tokens at every
position, including decode. Keep the BF16 checkpoint, MLX-LM decoder and
final normalization identical across both runs.

For each MLX-LM history, cast the final normalized rows and the tied
embedding weights to FP32 before the MLX vocabulary projection. Use those
FP32 logits for all five measures. BF16 output rounding can collapse
distinct scores into ties and change the selected token. Report stock
BF16 top-1 agreement separately as a diagnostic.

Full inference uses metallm's own final normalization, vocabulary projection
and raw FP32 logits. Score before sampling, filtering or temperature scaling.
For a decoder-only comparison, apply the same MLX-LM final normalization
and FP32 projection to both outputs and label the result decoder-only.

| Measure | Required result |
| --- | --- |
| Top-1 agreement where the reference's two highest logits differ by at least 1 | 100% |
| Overall top-1 agreement | At least MLX-LM self-agreement minus 0.5 percentage points |
| Mean Jensen-Shannon divergence | ≤ 0.001 nats |
| 99th percentile Jensen-Shannon divergence | ≤ 0.005 nats |
| Mean next-token negative log-likelihood increase over the reference | ≤ 0.01 nats per token |

Use the lowest token ID to break exact ties. Compute Jensen-Shannon divergence
over the full vocabulary with equal mixture weights and natural logs. Pool
positions across the corpus separately for each execution path. Use the linear
99th percentile and compare unrounded values. For negative log-likelihood,
score the actual next input token and omit the final row of each sequence.
Keep every row for the other four measures. Report counts, including confident
disagreements, and break down results by workload and phase.

Freeze the corpus manifest, paths, comparator and limits before evaluation.
Keep calibration inputs separate from held-out evaluation. Require all five
criteria on each path. Fail on missing cases, mismatched inputs, invalid
shapes, non-finite results or an empty required population. Preserve failures
and return a nonzero exit status. Any change to the criteria requires explicit
agreement and a new held-out run. Report missing GPU or oracle access as
missing coverage.

## CI and pushing

CI runs unit tests only. Register them with the `unit` CTest label and make their
executables dependencies of `metallm_unit_tests` in `tests/unit/CMakeLists.txt`.
The `ci-unit` preset builds only that target and selects only that label.
Keep toolchain, integration, GPU, and oracle checks out of CI; do not relabel
them as unit tests to fill the suite. An empty suite is reported as no tests run.

Before pushing, run the relevant local checks, including GPU and external-oracle
checks against the revision being pushed. The GPU smoke check proves toolchain
wiring only; it does not substitute for model comparisons. Missing required
hardware, an oracle, or a comparison path blocks the push. Report that gap to the
user rather than skipping the check or treating a green CI run as evidence.
These are agent/maintainer requirements; no automatic Git pre-push hook is installed.
