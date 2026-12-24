#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fp4_entropy import conditional_entropy, entropy, model_header


def measure(raw: np.ndarray) -> dict:
    if raw.size % 132:
        raise ValueError("MXFP8 tensor is not a whole number of 128-value blocks")
    blocks = raw.reshape(-1, 132)
    scales = blocks[:, :4]
    codes = blocks[:, 4:].reshape(-1, 4, 32)
    code_hist = np.bincount(codes.ravel(), minlength=256)
    scale_hist = np.bincount(scales.ravel(), minlength=256)
    contexts = np.repeat(scales[..., None], 32, axis=-1).astype(np.uint16)
    joint = np.bincount(((contexts << 8) | codes).ravel(), minlength=65536).reshape(256, 256)
    return {
        "values": int(codes.size),
        "code_entropy": entropy(code_hist),
        "scale_entropy": entropy(scale_hist),
        "code_given_scale": conditional_entropy(joint),
        "independent_bpw": entropy(code_hist) + entropy(scale_hist) / 32,
        "scale_context_bpw": conditional_entropy(joint) + entropy(scale_hist) / 32,
        "native_bpw": 8.25,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure native DeepSeek attention MXFP8 entropy")
    parser.add_argument("--part1", type=Path, required=True)
    parser.add_argument("--part2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    header = model_header(args.part1)
    sections = header["sections"]
    with args.part2.open("rb") as f:
        f.seek(sections["meta"]["offset"])
        meta = json.loads(f.read(sections["meta"]["bytes"]))
    aggregate = np.zeros((256, 256), dtype=np.int64)
    code_hist = np.zeros(256, dtype=np.int64)
    scale_hist = np.zeros(256, dtype=np.int64)
    results = []
    with args.part2.open("rb") as f:
        for name, tensor in meta["tensors"].items():
            if tensor.get("type") != "MXFP8" or tensor.get("section", "gguf") != "gguf":
                continue
            if "attn" not in name and "indexer" not in name:
                continue
            f.seek(sections["gguf"]["offset"] + tensor["offset"])
            raw = np.frombuffer(f.read(tensor["bytes"]), dtype=np.uint8)
            if raw.size != tensor["bytes"]:
                raise IOError(f"{name}: short read")
            result = measure(raw)
            blocks = raw.reshape(-1, 132)
            scales = blocks[:, :4]
            codes = blocks[:, 4:].reshape(-1, 4, 32)
            code_hist += np.bincount(codes.ravel(), minlength=256)
            scale_hist += np.bincount(scales.ravel(), minlength=256)
            contexts = np.repeat(scales[..., None], 32, axis=-1).astype(np.uint16)
            aggregate += np.bincount(((contexts << 8) | codes).ravel(), minlength=65536).reshape(256, 256)
            results.append({"name": name, **result})
    if not results:
        raise ValueError("no attention MXFP8 tensors found")
    values = sum(r["values"] for r in results)
    summary = {
        "tensors": len(results),
        "values": values,
        "code_entropy": entropy(code_hist),
        "scale_entropy": entropy(scale_hist),
        "code_given_scale": conditional_entropy(aggregate),
        "independent_bpw": entropy(code_hist) + entropy(scale_hist) / 32,
        "scale_context_bpw": conditional_entropy(aggregate) + entropy(scale_hist) / 32,
        "native_bpw": 8.25,
        "bytes": values * 132 // 128,
    }
    output = {"summary": summary, "tensors": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
