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

Inference validation uses an established external engine such as vLLM. Match
weights, tokenizer, inputs, chat template, precision, and generation settings.
Compare logits or probabilities when exposed; define tolerances for the actual
outputs. Deterministic generation does not guarantee exact agreement across engines.
See [oracle layout](../tests/oracle/README.md).

Do not create a CPU inference backend or parallel CPU implementations of kernels.
Oracle checks are separate from ordinary builds and require a running reference
engine and model. Report missing GPU/oracle access to the user as missing coverage.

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
