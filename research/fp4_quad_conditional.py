#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, decode_role, model_header
from fp4_lossy import FP4_VALUES
from fp4_pair_conditional import measure, optimize_vectors, vector_candidates

QUAD_VALUES = FP4_VALUES[np.indices((16, 16, 16, 16)).reshape(4, -1).T]


def quad_histogram(scales: np.ndarray, codes: np.ndarray) -> np.ndarray:
    quads = codes.reshape(*codes.shape[:-1], 8, 4).astype(np.uint16)
    packed = (((quads[..., 0] << 4) | quads[..., 1]) << 8) | (quads[..., 2] << 4) | quads[..., 3]
    contexts = np.repeat(scales[..., None], 8, axis=-1).ravel().astype(np.uint32)
    return np.bincount((contexts << 16) | packed.ravel(), minlength=256 * 65536).reshape(256, 65536)


def optimize_quads(joint: np.ndarray, target: float, k_values: list[int], rows: int = 2304) -> dict:
    groups = vector_candidates(joint, QUAD_VALUES, k_values, 12)
    return optimize_vectors(groups, joint.sum(axis=1), 4 * joint.sum(), target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen scale-conditional four-weight vector quantization")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--targets", type=float, nargs="+", default=[1.65])
    parser.add_argument("--k", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    parser.add_argument("--fixed-rate", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    header = model_header(args.model)
    index = args.layer * 384 + args.expert
    names = [r[0] for r in ROLES]
    _, rows, cols = next(r for r in ROLES if r[0] == args.role)
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:names.index(args.role)])
    with args.model.open("rb") as f:
        f.seek(header["sections"]["experts"]["offset"] + index * 18800640 + role_offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    scales, codes = decode_role(raw, rows, cols)
    joint = quad_histogram(scales, codes)
    output = {"layer": args.layer, "expert": args.expert, "role": args.role, "targets": []}
    started = time.monotonic()
    groups = vector_candidates(joint, QUAD_VALUES, args.k, 12, args.fixed_rate)
    for target in args.targets:
        result = optimize_vectors(groups, joint.sum(axis=1), 4 * joint.sum(), target, rows)
        row = {"target": target, **measure(joint, result)}
        output["targets"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "scale_symbols"}), flush=True)
    output["elapsed_seconds"] = time.monotonic() - started
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"elapsed_seconds": output["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
