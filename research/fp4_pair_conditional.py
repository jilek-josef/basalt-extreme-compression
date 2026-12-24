#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fp4_conditional import combine_frontier, pareto_combinations
from fp4_entropy import ROLES, decode_role, entropy, model_header
from fp4_pair_vq import PAIR_VALUES, pair_histogram, weighted_kmeans


def vector_candidates(joint: np.ndarray, values: np.ndarray, k_values: list[int], table_bytes: int, fixed_rate: bool = False) -> list[list[dict]]:
    occupied = np.flatnonzero(joint.sum(axis=1))
    max_scale = int(occupied[-1])
    groups = []
    for scale in occupied:
        counts = joint[scale].astype(np.float64)
        factor = float(np.exp2(2 * (int(scale) - max_scale)))
        energy = float(np.sum(counts[:, None] * values**2) * factor)
        candidates = []
        for k in k_values:
            if k > np.count_nonzero(counts):
                continue
            if fixed_rate and k & (k - 1):
                raise ValueError("fixed-rate dictionaries need a power-of-two size")
            centers, mapping = weighted_kmeans(values, counts, k)
            reconstructed = centers[mapping].astype(np.float64)
            error = values - reconstructed
            mapped = np.bincount(mapping, weights=counts, minlength=k)
            candidates.append({
                "scale": int(scale),
                "k": k,
                "bits": (np.log2(k) if fixed_rate else entropy(mapped)) * counts.sum() + (4 + table_bytes * k) * 8,
                "mse": float(np.sum(counts[:, None] * error**2) * factor),
                "dot": float(np.sum(counts[:, None] * values * reconstructed) * factor),
                "recon_energy": float(np.sum(counts[:, None] * reconstructed**2) * factor),
                "energy": energy,
                "centers": centers,
                "mapping": mapping,
                "mapped": mapped,
            })
        groups.append(pareto_combinations([
            {"bits": c["bits"], "mse": c["mse"], "choice": c} for c in candidates
        ], float("inf")))
    return groups


def pair_candidates(joint: np.ndarray, k_values: list[int]) -> list[list[dict]]:
    return vector_candidates(joint, PAIR_VALUES, k_values, 8)


def optimize_vectors(groups: list[list[dict]], scale_hist: np.ndarray, weights: int, target: float, rows: int = 2304) -> dict:
    scale_bpw = entropy(scale_hist) / 32
    bit_cap = (target - scale_bpw) * weights
    states = [{"bits": 64.0 * rows, "mse": 0.0, "parent": None, "choice": None}]
    for group in groups:
        states = combine_frontier(states, group, bit_cap)
        if not states:
            raise ValueError(f"no conditional pair quantizer fits {target} bits/weight")
    best = min(states, key=lambda s: s["mse"])
    result = {"ideal_bpw": scale_bpw + best["bits"] / weights, "scales": []}
    while best["parent"] is not None:
        result["scales"].append(best["choice"])
        best = best["parent"]
    result["scales"].reverse()
    return result


def optimize_pairs(joint: np.ndarray, target: float, k_values: list[int], rows: int = 2304) -> dict:
    return optimize_vectors(pair_candidates(joint, k_values), joint.sum(axis=1), 2 * joint.sum(), target, rows)


def measure(joint: np.ndarray, result: dict) -> dict:
    energy = sum(c["energy"] for c in result["scales"])
    mse = sum(c["mse"] for c in result["scales"])
    recon_energy = sum(c["recon_energy"] for c in result["scales"])
    dot = sum(c["dot"] for c in result["scales"])
    return {
        "estimated_bpw": result["ideal_bpw"],
        "relative_mse": mse / energy,
        "cosine": dot / np.sqrt(energy * recon_energy),
        "scale_symbols": [{"scale": c["scale"], "k": c["k"]} for c in result["scales"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize scale-conditional pair vector quantization using only native weights")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=["gate", "up", "down"], default="gate")
    parser.add_argument("--targets", type=float, nargs="+", default=[1.65, 2.75])
    parser.add_argument("--k", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256])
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
    joint = pair_histogram(scales, codes)
    output = {"layer": args.layer, "expert": args.expert, "role": args.role, "targets": []}
    started = time.monotonic()
    for target in args.targets:
        result = optimize_pairs(joint, target, args.k, rows)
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
