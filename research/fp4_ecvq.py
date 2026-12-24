#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, decode_role, model_header
from fp4_pair_vq import (
    POINT_OF_PAIR,
    UNIQUE_VALUES,
    evaluate_pair_assignment,
    pair_histogram,
    scale_weights,
    weighted_kmeans,
)


def optimize_ecvq(
    points: np.ndarray,
    counts: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    assignment: np.ndarray,
    penalty: float,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    centers = centers.astype(np.float64).copy()
    assignment = assignment.copy()
    average_weight = weights / counts
    for _ in range(iterations):
        probabilities = np.bincount(assignment, weights=counts, minlength=len(centers)) / counts.sum()
        log_cost = np.full(len(centers), np.inf)
        used = probabilities > 0
        log_cost[used] = -np.log2(probabilities[used])
        distances = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        costs = average_weight[:, None] * distances + penalty * log_cost[None, :]
        updated = np.argmin(costs, axis=1)
        keep = np.flatnonzero(np.bincount(updated, minlength=len(centers)))
        remap = np.zeros(len(centers), dtype=np.int32)
        remap[keep] = np.arange(len(keep))
        updated = remap[updated]
        centers = centers[keep]
        for cluster in range(len(keep)):
            selected = updated == cluster
            centers[cluster] = np.average(points[selected], axis=0, weights=weights[selected])
        if np.array_equal(updated, assignment):
            assignment = updated
            break
        assignment = updated
    return centers, assignment


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen entropy-constrained pair vector quantizers on native FP4 weights")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--targets", type=float, nargs="+", default=[2.75, 3.25])
    parser.add_argument("--k", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--lambdas", type=float, nargs="+")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    header = model_header(args.model)
    index = args.layer * 384 + args.expert
    role_names = [r[0] for r in ROLES]
    role, rows, cols = next(r for r in ROLES if r[0] == args.role)
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:role_names.index(args.role)])
    offset = header["sections"]["experts"]["offset"] + index * 18800640 + role_offset
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    scales, codes = decode_role(raw, rows, cols)
    joint = pair_histogram(scales, codes)
    pair_counts = joint.sum(axis=0).astype(np.float64)
    pair_weights = (joint * scale_weights(joint)[:, None]).sum(axis=0)
    point_counts = np.zeros(len(UNIQUE_VALUES), dtype=np.float64)
    point_weights = np.zeros(len(UNIQUE_VALUES), dtype=np.float64)
    np.add.at(point_counts, POINT_OF_PAIR, pair_counts)
    np.add.at(point_weights, POINT_OF_PAIR, pair_weights)
    support = point_counts > 0
    points = UNIQUE_VALUES[support]
    counts = point_counts[support]
    weights = point_weights[support]
    k = min(args.k, len(points))
    centers, assignment = weighted_kmeans(points, weights, k, args.seed)
    lambdas = np.geomspace(1e-4, 2.0, 24).tolist() if args.lambdas is None else args.lambdas
    results = []
    started = time.monotonic()
    for penalty in lambdas:
        centers, assignment = optimize_ecvq(points, counts, weights, centers, assignment, penalty, args.iterations)
        rounded = centers.astype(np.float16).astype(np.float64)
        probabilities = np.bincount(assignment, weights=counts, minlength=len(centers)) / counts.sum()
        log_cost = np.full(len(centers), np.inf)
        used = probabilities > 0
        log_cost[used] = -np.log2(probabilities[used])
        distances = np.sum((points[:, None, :] - rounded[None, :, :]) ** 2, axis=2)
        average_weight = weights / counts
        assignment = np.argmin(average_weight[:, None] * distances + penalty * log_cost[None, :], axis=1)
        full_assignment = np.zeros(len(UNIQUE_VALUES), dtype=np.int32)
        full_assignment[support] = assignment
        pair_assignment = full_assignment[POINT_OF_PAIR]
        result = evaluate_pair_assignment(joint, pair_assignment, rounded.astype(np.float16))
        result["lambda"] = penalty
        results.append(result)
        print(
            f"lambda={penalty:.6g} k={result['k']} rate={result['ideal_bpw']:.6f} "
            f"relative_mse={result['relative_mse']:.8f}",
            flush=True,
        )
    output = {
        "layer": args.layer,
        "expert": args.expert,
        "role": args.role,
        "seed": args.seed,
        "candidates": [{k: v for k, v in r.items() if k not in ("codebook", "pair_assignment", "mapped_joint")} for r in results],
        "targets": [],
        "elapsed_seconds": time.monotonic() - started,
    }
    for target in args.targets:
        feasible = [r for r in results if r["ideal_bpw"] <= target]
        if not feasible:
            output["targets"].append({"target": target, "error": "no candidate fits"})
            continue
        best = min(feasible, key=lambda r: r["relative_mse"])
        output["targets"].append({"target": target, **{k: v for k, v in best.items() if k not in ("codebook", "pair_assignment", "mapped_joint")}})
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
