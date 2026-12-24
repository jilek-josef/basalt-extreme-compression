#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import inverse_regularize, reconstruction_metrics, untile
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from ae_weight_screen import cache_directory, load_expert

HIDDEN = 5120
FF = 2304


def assign(vectors: np.ndarray, codebook: np.ndarray, batch_size: int = 512) -> np.ndarray:
    output = np.empty(len(vectors), dtype=np.int32)
    centers2 = np.sum(codebook.astype(np.float32) ** 2, axis=1)
    for start in range(0, len(vectors), batch_size):
        batch = vectors[start:start + batch_size]
        distance = np.sum(batch * batch, axis=1)[:, None] + centers2[None, :] - 2 * batch @ codebook.T
        output[start:start + batch_size] = np.argmin(distance, axis=1)
    return output


def index_entropy(indices: np.ndarray, k: int) -> float:
    probabilities = np.bincount(indices, minlength=k).astype(np.float64) / len(indices)
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def fit_codebook(vectors: np.ndarray, k: int, steps: int, batch_size: int, seed: int) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    initial = vectors[rng.choice(len(vectors), k, replace=False)].copy()
    counts = np.ones(k, dtype=np.float64)
    history = []
    for step in range(1, steps + 1):
        batch = vectors[rng.integers(0, len(vectors), batch_size)]
        indices = assign(batch, initial, batch_size)
        unique, inverse = np.unique(indices, return_inverse=True)
        sums = np.zeros((len(unique), vectors.shape[1]), dtype=np.float64)
        for dim in range(vectors.shape[1]):
            sums[:, dim] = np.bincount(inverse, weights=batch[:, dim], minlength=len(unique))
        number = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
        updated = counts[unique] + number
        initial[unique] += ((sums - initial[unique] * number[:, None]) / updated[:, None]).astype(np.float32)
        counts[unique] = updated
        empty = np.flatnonzero(counts == 1)
        if len(empty) and step % 100 == 0:
            batch2 = np.sum(batch * batch, axis=1)[:, None] + np.sum(initial * initial, axis=1)[None, :] - 2 * batch @ initial.T
            replacement_count = min(len(empty), len(batch))
            farthest = np.argsort(np.min(batch2, axis=1))[-replacement_count:]
            chosen = empty[:replacement_count]
            initial[chosen] = batch[farthest]
            counts[chosen] = 2.0
        if step == 1 or step % 100 == 0 or step == steps:
            mse = float(np.mean((batch - initial[indices]) ** 2))
            history.append({"step": step, "batch_mse": mse, "empty_clusters": int(np.sum(counts == 1))})
    return initial.astype(np.float16), history


def grouped(tiles: np.ndarray, dim: int) -> np.ndarray:
    return tiles.reshape(-1, dim)


def overhead(codebook: np.ndarray) -> float:
    scale_bytes = 6 * (HIDDEN + FF)
    return 8 * scale_bytes / EXPERT_WEIGHTS + 8 * codebook.nbytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only LBG vector-codebook screen on normalized expert tiles")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--dimensions", default="2,4,8")
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--validation-index", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=131072)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-codebook", type=int, default=16384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_indices = [int(value) for value in args.train_indices.split(",")]
    if args.validation_index in train_indices:
        parser.error("validation expert must be held out")
    dimensions = [int(value) for value in args.dimensions.split(",")]
    if any(256 % dim or dim <= 0 for dim in dimensions):
        parser.error("dimensions must divide 256")
    started = time.monotonic()
    expert_offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    train_roles = [load_expert(args.model, expert_offset, cache, index, args.rate_n, False) for index in train_indices]
    validation = load_expert(args.model, expert_offset, cache, args.validation_index, args.rate_n, True)
    train_tiles = np.concatenate([role["tiles"] for roles in train_roles for role in roles])
    validation_tiles = np.concatenate([role["tiles"] for role in validation])
    rng = np.random.default_rng(20261223 + args.rate_n)
    candidates = []
    for dim in dimensions:
        k = round(2 ** ((args.rate_n / 16) * dim))
        if k > args.max_codebook:
            candidates.append({"dim": dim, "k": k, "status": "not_run", "reason": f"codebook exceeds research limit {args.max_codebook}"})
            continue
        vectors = grouped(train_tiles, dim)
        sample_count = min(len(vectors), max(args.samples, 16 * k))
        sample = vectors[rng.choice(len(vectors), sample_count, replace=False)]
        codebook, history = fit_codebook(sample, k, args.steps, args.batch_size, 20261223 + dim + args.rate_n)
        subset = grouped(validation_tiles, dim)
        subset = subset[np.linspace(0, len(subset) - 1, min(16384, len(subset)), dtype=int)]
        indices = assign(subset, codebook.astype(np.float32), args.batch_size)
        reconstructed = codebook[indices]
        mse = float(np.mean((reconstructed.astype(np.float32) - subset) ** 2))
        entropy = index_entropy(indices, k)
        candidates.append({"dim": dim, "k": k, "status": "complete", "validation_vectors": len(subset),
                           "normalized_mse": mse, "index_entropy_bits": entropy,
                           "ideal_index_bpw": math.log2(k) / dim, "fixed_index_bpw": math.ceil(math.log2(k)) / dim,
                           "estimated_entropy_bpw": entropy / dim,
                           "codebook_bytes": codebook.nbytes, "history": history, "codebook": codebook})
        print(json.dumps({key: value for key, value in candidates[-1].items() if key not in ("history", "codebook")}), flush=True)
    target_bpw = args.rate_n / 16 + 8 * 6 * (HIDDEN + FF) / EXPERT_WEIGHTS
    eligible = [candidate for candidate in candidates if candidate["status"] == "complete" and
                candidate["estimated_entropy_bpw"] + overhead(candidate["codebook"]) <= target_bpw + 0.001]
    if not eligible:
        eligible = [candidate for candidate in candidates if candidate["status"] == "complete"]
    best = min(eligible, key=lambda candidate: candidate["normalized_mse"])
    dim = best["dim"]
    codebook = best["codebook"]
    roles = []
    for role in validation:
        rows, cols = role["original"].shape
        vectors = grouped(role["tiles"], dim)
        indices = assign(vectors, codebook.astype(np.float32), args.batch_size)
        reconstructed = codebook[indices].reshape(role["tiles"].shape)
        public = inverse_regularize(untile(reconstructed, rows, cols), role["suh"], role["svh"])
        metrics = reconstruction_metrics(role["original"], public)
        entropy = index_entropy(indices, best["k"])
        roles.append({"role": role["role"], **metrics, "index_entropy_bits": entropy,
                      "effective_bpw": entropy / dim + overhead(codebook),
                      "pair1_relative_mse": role["pair1_relative_mse"], "pair1_cosine": role["pair1_cosine"]})
        print(json.dumps(roles[-1]), flush=True)
    public_candidates = [{key: value for key, value in candidate.items() if key != "codebook"} for candidate in candidates]
    result = {"method": "mini-batch LBG vector quantization of normalized 256-value tiles",
              "rate_n": args.rate_n, "train_indices": train_indices, "validation_index": args.validation_index,
              "steps": args.steps, "activation_calibration": False, "routing_calibration": False,
              "text_calibration": False, "uniform_expert_sampling": True,
              "selected": {key: value for key, value in best.items() if key != "codebook"},
              "selected_effective_bpw": float(np.mean([role["effective_bpw"] for role in roles])),
              "selected_mean_relative_mse": float(np.mean([role["relative_mse"] for role in roles])),
              "selected_mean_cosine": float(np.mean([role["cosine"] for role in roles])),
              "pair1_mean_relative_mse": float(np.mean([role["pair1_relative_mse"] for role in roles])),
              "pair1_mean_cosine": float(np.mean([role["pair1_cosine"] for role in roles])),
              "candidates": public_candidates, "roles": roles, "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Small research screen on one held-out expert; no production bitstream or model-level KLD.",
                              "Entropy rates estimate static arithmetic-coded indices; fixed-width indexing uses fixed_index_bpw."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), codebook=codebook, dim=dim, rate_n=args.rate_n)
    print(json.dumps({key: value for key, value in result.items() if key not in ("roles", "candidates")}, indent=2))


if __name__ == "__main__":
    main()
