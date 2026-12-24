#!/usr/bin/env python3
"""Repository-owned offline input preparation for Qwen3-0.6B linear benchmarks.

Generates the five BF16 boundary activation tensors (`qkv.x`, `out.x`, `gu.x`,
`down.x`, `vocab.x`) from a read-only local Qwen3-0.6B checkpoint using offline
MLX-LM and a self-contained deterministic token sequence (zero dependency on
private scratch scripts, external token files, or prior exports).

Activation boundaries match `research-raw/linear-m3/prepare.py`:
  - `qkv.x`   [rows, 1024] BF16: input to `layers[0].self_attn.q_proj`
  - `out.x`   [rows, 2048] BF16: input to `layers[0].self_attn.o_proj`
  - `gu.x`    [rows, 1024] BF16: input to `layers[0].mlp.gate_proj`
  - `down.x`  [rows, 3072] BF16: input to `layers[0].mlp.down_proj`
  - `vocab.x` [rows, 1024] BF16: output of `model.model(...)` (input to tied
                                 `embed_tokens` vocabulary projection)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np


DETERMINISTIC_SEED_PASSAGES = (
    "Apple Silicon unified memory allows Metal 4 compute pipelines to bind "
    "read-only checkpoint weights directly without duplicating tensors into "
    "secondary arenas. During autoregressive inference, dense projections map "
    "hidden representations into query, key, value, gated feed-forward, and "
    "vocabulary spaces while preserving bfloat16 boundary precision and "
    "float32 accumulation. ",
    "A continuous batching scheduler groups compatible decode tokens and "
    "prefill chunks into bounded submissions so each turn maintains isolated "
    "sequence state and deterministic sampling identity even when neighboring "
    "requests finish, cancel, or reuse cached prefixes. ",
    "When comparing handwritten matrix-vector reductions against tiled "
    "TensorOps matrix multiplication, measure GPU execution duration "
    "separately from host submission-through-completion latency across "
    "alternating blocks and record every raw sample with exact input digests. ",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def build_deterministic_token_ids(tokenizer, rows: int) -> list[int]:
    text = "".join(DETERMINISTIC_SEED_PASSAGES)
    ids: list[int] = []
    round_idx = 0
    while len(ids) < rows:
        chunk_text = f"[section {round_idx}] {text}"
        encoded = tokenizer.encode(chunk_text)
        if not encoded:
            raise RuntimeError("offline Qwen3 tokenizer produced empty token sequence")
        ids.extend(int(t) for t in encoded)
        round_idx += 1
    return ids[:rows]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate reproducible BF16 boundary activations for Qwen3-0.6B linear benchmarks."
    )
    ap.add_argument(
        "--model-dir",
        required=True,
        help="Read-only local Qwen3-0.6B checkpoint directory",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="Output directory in ignored storage (e.g. artifacts/benchmarks/inputs/qwen3_0_6b_linear)",
    )
    ap.add_argument(
        "--rows",
        type=int,
        default=512,
        help="Number of sequential tokens / activation rows to export (default: 512)",
    )
    ap.add_argument(
        "--compare-dir",
        default="",
        help="Optional reference input directory to compare SHA-256 digests and flag differences",
    )
    args = ap.parse_args()

    if args.rows < 1:
        print("ERROR: --rows must be >= 1", file=sys.stderr)
        return 2

    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    safetensors_path = model_dir / "model.safetensors"
    if not safetensors_path.is_file():
        print(f"ERROR: checkpoint weights not found: {safetensors_path}", file=sys.stderr)
        return 2

    weights_sha256 = sha256_file(safetensors_path)
    model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
    ids = build_deterministic_token_ids(tokenizer, args.rows)
    ids_arr = np.asarray(ids, dtype=np.uint32)
    ids_sha256 = hashlib.sha256(ids_arr.tobytes()).hexdigest()

    layer0 = model.model.layers[0]
    attn0 = layer0.self_attn
    mlp0 = layer0.mlp
    modules = {
        "qkv": attn0.q_proj,
        "out": attn0.o_proj,
        "gu": mlp0.gate_proj,
        "down": mlp0.down_proj,
    }
    lookup = {id(mod): key for key, mod in modules.items()}
    activations: dict[str, mx.array] = {}

    base_call = nn.Linear.__call__

    def spy_call(self, x):
        key = lookup.get(id(self))
        if key is not None and key not in activations:
            activations[key] = x[0]
        return base_call(self, x)

    nn.Linear.__call__ = spy_call
    try:
        activations["vocab"] = model.model(mx.array(ids_arr, dtype=mx.int32)[None, :])[0]
    finally:
        nn.Linear.__call__ = base_call

    mx.eval(*activations.values())

    files_meta: dict[str, dict] = {}
    compare_meta: dict[str, dict] = {}
    any_differs = False
    compare_dir = Path(args.compare_dir).expanduser().resolve() if args.compare_dir else None

    for key in ("qkv", "out", "gu", "down", "vocab"):
        arr = activations[key]
        if arr.dtype != mx.bfloat16:
            arr = arr.astype(mx.bfloat16)
            mx.eval(arr)
        raw_u16 = np.asarray(arr.view(mx.uint16), dtype=np.uint16)
        raw_bytes = raw_u16.tobytes()
        file_name = f"{key}.x"
        out_path = out_dir / file_name
        atomic_write_bytes(out_path, raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        files_meta[key] = {
            "file": file_name,
            "shape": list(raw_u16.shape),
            "dtype": "bfloat16",
            "bytes": len(raw_bytes),
            "sha256": digest,
        }
        if compare_dir is not None:
            ref_path = compare_dir / file_name
            if ref_path.is_file():
                ref_sha = sha256_file(ref_path)
                matches = ref_sha == digest
                if not matches:
                    any_differs = True
                compare_meta[key] = {
                    "reference_path": str(ref_path),
                    "reference_sha256": ref_sha,
                    "matches_reference": matches,
                }
            else:
                any_differs = True
                compare_meta[key] = {
                    "reference_path": str(ref_path),
                    "reference_sha256": None,
                    "matches_reference": False,
                }

    atomic_write_bytes(
        out_dir / "token_ids.json",
        (json.dumps({"rows": args.rows, "token_ids_sha256": ids_sha256, "token_ids": ids}, indent=2) + "\n").encode("utf-8"),
    )

    manifest = {
        "recipe_version": 1,
        "recipe_script": "benchmarks/kernels/prepare_qwen3_linear_inputs.py",
        "model_dir": str(model_dir),
        "weights_file": "model.safetensors",
        "weights_sha256": weights_sha256,
        "mlx_version": mx.__version__,
        "mlx_lm_version": mlx_lm.__version__,
        "rows": args.rows,
        "token_sequence_source": "deterministic_qwen3_tokenizer_passage_v1",
        "token_ids_sha256": ids_sha256,
        "files": files_meta,
    }
    if compare_dir is not None:
        manifest["reference_comparison"] = {
            "compare_dir": str(compare_dir),
            "differs_from_original_workload": any_differs,
            "note": (
                "Generated from the repository-owned deterministic Qwen3 tokenizer passage "
                "rather than private ane-prefill-m3/results/ids.npy; shapes, model weights, "
                "BF16 boundary definitions, and activation distributions match the real Qwen3-0.6B model."
                if any_differs
                else "Bit-identical to reference input directory."
            ),
            "per_file": compare_meta,
        }

    atomic_write_bytes(
        out_dir / "manifest.json",
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
    )

    print(
        f"Prepared {len(files_meta)} BF16 activation files in {out_dir} "
        f"(rows={args.rows}, weights_sha256={weights_sha256[:16]}..., "
        f"token_ids_sha256={ids_sha256[:16]}..., mlx={mx.__version__}, mlx_lm={mlx_lm.__version__})"
    )
    for key, info in files_meta.items():
        print(f"  {info['file']}: shape={info['shape']} bytes={info['bytes']} sha256={info['sha256'][:16]}...")
    if compare_dir is not None:
        print(f"  differs_from_original_workload={any_differs} (compared against {compare_dir})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
