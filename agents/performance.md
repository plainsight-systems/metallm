# Performance

Measure before optimizing. Separate kernel timing, prefill, decode, and total
request latency. Record chip, memory, OS, compiler/build, model revision, precision,
input lengths, warmup, and synchronization with results.

Use consistent workloads in benchmarks/configs/. Store raw results and captures
in ignored artifacts/; commit selected findings to docs/technical-writeups/ or
docs/research/. Keep trace/validation/sanitizer runs separate from clean timing.
Consult the performance MCP corpus for relevant measurement and optimization
techniques. Avoid speculative abstractions and unmeasured performance claims.

For changes to allocation behavior or diagnostics, include `--alloc` in
the [completion run](testing.md#verification-levels). Report the positive
control, exercised paths, allocation counts and any missing fixture or device
coverage. For instrumentation changes, inspect the affected Release binary
and hot code for residual counters or hooks. Keep timing runs separate.
