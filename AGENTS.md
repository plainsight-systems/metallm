# Working on metallm

## Read for the assignment

Read only what the work needs:

- [README.md](README.md): purpose, layout, build and test entry points.
- [Architecture](docs/architecture/README.md): system boundaries and ownership.
- [Development](docs/development/README.md): tools, commands, and editor setup.
- [C++](agents/cpp.md), [Metal](agents/metal.md), [testing](agents/testing.md),
  [performance](agents/performance.md), and [tooling](agents/tooling.md): focused
  instructions for the relevant work.

A bounded research question needs its brief and sources; it does not require
reading the application's setup instructions. Claude and Gemini import this file.

## Design and implementation

- Work through substantial design changes with the user. The order is
  architecture, public headers and explicit invariants, then implementation.
  Bring a change to the agreed contract back to the user before implementing it.
  A small edit needs no slice or implementation packet.
- Revisit earlier decisions when new evidence reaches them. Explain the conflict
  and its consequences across the system; do not bend a design around an old
  assumption or inherit another project's choices as requirements.
- Consult both C++ MCP corpora for substantive C++/Metal design, implementation,
  and review. Read the relevant entries; see [tooling](agents/tooling.md).
- Architecture documents describe ownership, invariants, and flows. Keep them
  short; use diagrams and tables where they clarify the system. Plans and working
  notes belong in ignored `research-raw/`; git history records changes.
- Do not commit, push, merge, or publish without the user's instruction.
- Follow the [three verification levels](agents/testing.md#verification-levels).
  Run affected contracts while editing, check the assignment once at completion,
  and include local GPU and external-oracle checks before pushing. CI runs unit
  tests only.

## Recurring mistakes

- **Turning READMEs into status reports.** Keep purpose, layout, usage, and
  enduring constraints. No progress summaries, completed/pending lists, dated
  verification reports, or session history. Git history is the record.
- **Hedging architecture with exclusions and deferred decisions.** State the
  architecture directly: responsibilities, ownership, invariants, and flows.
  Omit descriptions of what the document does not cover and what is left for
  later discussion. Keep open design questions in conversation or `research-raw/`.
- **Building a second implementation to validate inference.** Use an established
  external engine as the oracle. Do not build CPU inference or reference kernels.
- **Testing the implementation instead of its contract.** A behavior-preserving
  refactor must leave contract tests intact. Do not expose private structure or
  move code just to make a test pass. See [testing](agents/testing.md).
- **Blocking changes over contrived misuse.** Ground review findings in a
  plausible production path. Show how a real workload or external input can
  trigger the failure and what it costs. Trust established internal invariants
  unless that path can break them. Avoid redundant checks in hot paths.
- **Claiming more than a check observes.** Report the commands and observations
  that support the claim. A build is not inference validation or a performance
  result; a missing GPU or oracle remains a gap in the report to the user.

Keep this file small. Consolidate overlapping corrections, remove obsolete ones,
and keep detailed procedures in the relevant reference rather than repeating them.
