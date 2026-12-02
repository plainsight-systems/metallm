# Benchmarks

`kernels/` is for individual GPU operations; `inference/` is for prefill, decode,
and request latency. `configs/` holds repeatable workload definitions.

Store generated output in `artifacts/`. Record hardware, build, model/settings,
input lengths, warmup, and synchronization with measurements.
