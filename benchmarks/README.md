# Benchmarks

`kernels/` is for individual GPU operations and segments; `inference/` is for
prefill, decode, and request latency. `configs/` holds repeatable workload
definitions.

Store generated output in `artifacts/`. Record hardware, build, model/settings,
input lengths, warmup, and synchronization with measurements.

## Metal 4 Qwen3-0.6B segment benchmark

`metallm_metal_segment_bench` measures host-observed submission-to-completion
latency for the BF16 token embedding lookup through layer 0 input RMSNorm
segment, comparing standalone (two dispatches) against fused (one dispatch)
with private on-device outputs. It is excluded from diagnostic, sanitizer, and
CI unit builds and refuses to run when instrumentation, interposers, or Metal
validation layers are active.

Build in Release and run against a local model directory and disposable store:

```sh
cmake --preset release
cmake --build --preset release --target metallm_metal_segment_bench
./build/release/benchmarks/kernels/metallm_metal_segment_bench \
  --model-dir "$HOME/models/metallm/Qwen3-0.6B" \
  --store /tmp/metallm-segment-bench-store \
  --config benchmarks/configs/qwen3_0_6b_embed_norm0.json \
  --output artifacts/benchmarks/qwen3_0_6b_embed_norm0.json
```
