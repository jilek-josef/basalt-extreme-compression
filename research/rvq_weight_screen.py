#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from vq_weight_screen import assign, fit_codebook, grouped, index_entropy, overhead


def decode_residual(vectors: np.ndarray, codebooks: list[np.ndarray], batch_size: int = 512) -> tuple[np.ndarray, list[np.ndarray]]:
    reconstructed = np.zeros_like(vectors, dtype=np.float32)
    indices = []
    for codebook in codebooks:
        current = assign(vectors - reconstructed, codebook.astype(np.float32), batch_size)
        reconstructed += codebook[current]
        indices.append(current)
    return reconstructed, indices


def fit_residual_codebooks(vectors: np.ndarray, sizes: list[int], steps: int, batch_size: int,
                           seed: int) -> tuple[list[np.ndarray], list[list[dict]]]:
    codebooks = []
    histories = []
    residual = vectors.copy()
    for stage, size in enumerate(sizes):
        codebook, history = fit_codebook(residual, size, steps, batch_size, seed + stage)
        codebooks.append(codebook)
        histories.append(history)
        indices = assign(residual, codebook.astype(np.float32), batch_size)
        residual = residual - codebook[indices]
    return codebooks, histories


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage residual vector quantization on weight-only normalized tiles")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--validation-index", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=131072)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_indices = [int(value) for value in args.train_indices.split(",")]
    if args.validation_index in train_indices:
        parser.error("validation expert must be held out")
    started = time.monotonic()
    sizes = [256, 64] if args.rate_n == 28 else [1024, 512]
    expert_offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    train_roles = [load_expert(args.model, expert_offset, cache, index, args.rate_n, False) for index in train_indices]
    validation = load_expert(args.model, expert_offset, cache, args.validation_index, args.rate_n, True)
    tiles = np.concatenate([role["tiles"] for roles in train_roles for role in roles])
    vectors = grouped(tiles, 8)
    rng = np.random.default_rng(20261223 + args.rate_n)
    sample_count = min(len(vectors), max(args.samples, 16 * max(sizes)))
    sample = vectors[rng.choice(len(vectors), sample_count, replace=False)]
    codebooks, histories = fit_residual_codebooks(sample, sizes, args.steps, args.batch_size, 20261223 + args.rate_n)
    validation_tiles = np.concatenate([role["tiles"] for role in validation])
    subset = grouped(validation_tiles, 8)
    subset = subset[np.linspace(0, len(subset) - 1, 16384, dtype=int)]
    reconstructed, subset_indices = decode_residual(subset, codebooks, args.batch_size)
    normalized_mse = float(np.mean((reconstructed - subset) ** 2))
    combined = np.concatenate(codebooks)
    roles = []
    for role in validation:
        rows, cols = role["original"].shape
        vectors = grouped(role["tiles"], 8)
        reconstructed, indices = decode_residual(vectors, codebooks, args.batch_size)
        public = inverse_regularize(untile(reconstructed.reshape(role["tiles"].shape), rows, cols), role["suh"], role["svh"])
        metrics = reconstruction_metrics(role["original"], public)
        entropies = [index_entropy(current, size) for current, size in zip(indices, sizes)]
        roles.append({"role": role["role"], **metrics, "stage_index_entropy_bits": entropies,
                      "effective_bpw": sum(entropies) / 8 + overhead(combined),
                      "pair1_relative_mse": role["pair1_relative_mse"], "pair1_cosine": role["pair1_cosine"]})
        print(json.dumps(roles[-1]), flush=True)
    result = {"method": "two-stage residual vector quantization on normalized weight tiles",
              "rate_n": args.rate_n, "vector_dim": 8, "stage_codebook_sizes": sizes,
              "fixed_index_bpw": sum(np.log2(size) for size in sizes) / 8,
              "train_indices": train_indices, "validation_index": args.validation_index,
              "steps_per_stage": args.steps, "samples": sample_count, "activation_calibration": False,
              "routing_calibration": False, "text_calibration": False, "uniform_expert_sampling": True,
              "normalized_mse": normalized_mse, "codebook_bytes": combined.nbytes,
              "mean_effective_bpw": float(np.mean([role["effective_bpw"] for role in roles])),
              "mean_relative_mse": float(np.mean([role["relative_mse"] for role in roles])),
              "mean_cosine": float(np.mean([role["cosine"] for role in roles])),
              "pair1_mean_relative_mse": float(np.mean([role["pair1_relative_mse"] for role in roles])),
              "pair1_mean_cosine": float(np.mean([role["pair1_cosine"] for role in roles])),
              "histories": histories, "roles": roles, "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Small held-out-expert research screen; entropy rates require a static arithmetic-coded bitstream."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), stage1=codebooks[0], stage2=codebooks[1])
    print(json.dumps({key: value for key, value in result.items() if key not in ("roles", "histories")}, indent=2))


if __name__ == "__main__":
    main()
