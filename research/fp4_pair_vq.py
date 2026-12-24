#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, conditional_entropy, decode_role, entropy, model_header
from fp4_lossy import FP4_VALUES

PAIR_VALUES = np.stack(np.meshgrid(FP4_VALUES, FP4_VALUES, indexing="ij"), axis=-1).reshape(256, 2)
UNIQUE_VALUES, POINT_OF_PAIR = np.unique(PAIR_VALUES, axis=0, return_inverse=True)
POINT_OF_PAIR = POINT_OF_PAIR.ravel()


def pair_histogram(scales: np.ndarray, codes: np.ndarray) -> np.ndarray:
    pairs = codes.reshape(*codes.shape[:-1], 16, 2)
    pair_codes = (pairs[..., 0].astype(np.uint16) << 4) | pairs[..., 1]
    contexts = np.repeat(scales[..., None], 16, axis=-1).ravel().astype(np.uint16)
    return np.bincount(((contexts << 8) | pair_codes.ravel()), minlength=65536).reshape(256, 256)


def scale_weights(joint: np.ndarray) -> np.ndarray:
    occupied = np.flatnonzero(joint.sum(axis=1))
    max_scale = int(occupied[-1])
    return np.ldexp(1.0, 2 * (np.arange(256) - max_scale)).astype(np.float64)


def weighted_kmeans(points: np.ndarray, weights: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    support = weights > 0
    points = points[support]
    weights = weights[support].astype(np.float64)
    if not 1 <= k <= len(points):
        raise ValueError("k is outside the occupied point count")
    rng = np.random.default_rng(seed)
    centers = np.empty((k, points.shape[1]), dtype=np.float64)
    first = int(rng.choice(len(points), p=weights / weights.sum()))
    centers[0] = points[first]
    nearest = np.sum((points - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        score = weights * nearest
        if score.sum() == 0:
            centers[i] = points[np.argmax(weights)]
        else:
            centers[i] = points[int(rng.choice(len(points), p=score / score.sum()))]
        nearest = np.minimum(nearest, np.sum((points - centers[i]) ** 2, axis=1))
    previous = None
    for _ in range(100):
        distances = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assignment = np.argmin(distances, axis=1)
        if previous is not None and np.array_equal(assignment, previous):
            break
        previous = assignment.copy()
        nearest = distances[np.arange(len(points)), assignment]
        for cluster in range(k):
            selected = assignment == cluster
            if selected.any():
                centers[cluster] = np.average(points[selected], axis=0, weights=weights[selected])
            else:
                centers[cluster] = points[int(np.argmax(weights * nearest))]
    centers = centers.astype(np.float16).astype(np.float64)
    distances = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    assignment = np.argmin(distances, axis=1)
    full_assignment = np.empty(support.shape[0], dtype=np.int32)
    full_assignment[support] = assignment
    full_assignment[~support] = 0
    return centers.astype(np.float16), full_assignment


def evaluate_pair_assignment(joint: np.ndarray, pair_assignment: np.ndarray, centers: np.ndarray) -> dict:
    k = len(centers)
    mapped = np.zeros((256, k), dtype=np.int64)
    for pair in range(256):
        mapped[:, pair_assignment[pair]] += joint[:, pair]
    rate = conditional_entropy(mapped) / 2 + entropy(joint.sum(axis=1)) / 32
    weights_by_scale = scale_weights(joint)
    reconstructed = centers[pair_assignment].astype(np.float64)
    error = PAIR_VALUES - reconstructed
    weighted_joint = joint * weights_by_scale[:, None]
    mse = np.sum(weighted_joint[:, :, None] * error[None, :, :] ** 2)
    energy = np.sum(weighted_joint[:, :, None] * PAIR_VALUES[None, :, :] ** 2)
    recon_energy = np.sum(weighted_joint[:, :, None] * reconstructed[None, :, :] ** 2)
    dot = np.sum(weighted_joint[:, :, None] * PAIR_VALUES[None, :, :] * reconstructed[None, :, :])
    return {
        "k": k,
        "ideal_bpw": rate,
        "relative_mse": float(mse / energy),
        "cosine": float(dot / np.sqrt(energy * recon_energy)),
        "codebook": centers,
        "pair_assignment": pair_assignment,
        "mapped_joint": mapped,
    }


def quantize_pairs(joint: np.ndarray, k: int, seed: int = 0) -> dict:
    weights_by_scale = scale_weights(joint)
    point_weights = np.zeros(len(UNIQUE_VALUES), dtype=np.float64)
    pair_weights = (joint * weights_by_scale[:, None]).sum(axis=0)
    np.add.at(point_weights, POINT_OF_PAIR, pair_weights)
    centers, point_assignment = weighted_kmeans(UNIQUE_VALUES, point_weights, k, seed)
    pair_assignment = point_assignment[POINT_OF_PAIR]
    return evaluate_pair_assignment(joint, pair_assignment, centers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen pairwise FP4 vector quantizers with weight-only rate-distortion")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--targets", type=float, nargs="+", default=[2.75, 3.25])
    parser.add_argument("--k", type=int, nargs="+", default=[8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256])
    parser.add_argument("--seed", type=int, default=0)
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
    results = []
    started = time.monotonic()
    for k in args.k:
        if k > len(UNIQUE_VALUES):
            continue
        result = quantize_pairs(joint, k, args.seed)
        results.append(result)
        print(f"k={k} rate={result['ideal_bpw']:.6f} relative_mse={result['relative_mse']:.8f}", flush=True)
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
