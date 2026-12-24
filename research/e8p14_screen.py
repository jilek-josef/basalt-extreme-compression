#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from e8p14 import (base_shapes, decode_vectors, normalized_mse, quantize_vectors,
                   refine_shape_indices, select_shape_indices)
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from quad_codebook_screen import sample_coordinates
from stq_datafree import TileEncoder, sample_tiles
from trellis_codebook_screen import original_error


def train_codebook(model: Path, offset: int, indices: list[int], tiles_per_role: int,
                   refine: int, shape_count: int) -> tuple[np.ndarray, np.ndarray, dict]:
    started = time.monotonic()
    vectors = []
    for index in indices:
        for role in load_expert(model, offset, cache_directory(28), index, 28, False):
            rows, cols = 5120, 2304
            scaled = untile(role["tiles"], rows, cols)
            vectors.append(sample_tiles(scaled)[:tiles_per_role].reshape(-1, 8))
    training = np.concatenate(vectors).astype(np.float32)
    shapes = base_shapes()
    selected = select_shape_indices(training, shapes, shape_count)
    if refine:
        selected = refine_shape_indices(training, shapes, selected, iterations=refine)
    selected_shapes = shapes[selected]
    step_results = []
    for step in np.arange(0.85, 1.201, 0.025):
        step_results.append({"step": float(step), "normalized_mse": normalized_mse(training, selected_shapes, float(step))})
    best = min(step_results, key=lambda row: row["normalized_mse"])
    step = np.float32(best["step"])
    info = {
        "training_indices": indices,
        "training_vectors": len(training),
        "shape_count": shape_count,
        "tiles_per_role": tiles_per_role,
        "refine_iterations": refine,
        "base_e8p_normalized_mse": normalized_mse(training, shapes, 1.0),
        "selected_normalized_mse": best["normalized_mse"],
        "selected_indices": selected.tolist(),
        "unique_shapes": len(np.unique(selected)),
        "step": float(step),
        "step_results": step_results,
        "train_seconds": time.monotonic() - started,
    }
    return selected, step, info


def sample_evaluation(role: dict, selected_shapes: np.ndarray, step: float, encoder: TileEncoder,
                      tiles: int) -> dict:
    original = role["original"]
    rows, cols = original.shape
    scaled = untile(role["tiles"], rows, cols)
    tiles_data = sample_tiles(scaled)[:tiles]
    vectors = tiles_data.reshape(-1, 8)
    indices, sign_code, shift_code, restored = quantize_vectors(vectors, selected_shapes, step)
    expected = decode_vectors(indices[:512], sign_code[:512], shift_code[:512], selected_shapes, step)
    round_trip = bool(np.allclose(restored[:512], expected, rtol=0, atol=1e-6))
    if not round_trip:
        raise AssertionError("E8P14 round-trip failed")
    coordinates = sample_coordinates(rows, cols)[:tiles]
    energy = float(np.sum(original.astype(np.float64) ** 2))
    candidate_error = original_error(tiles_data, restored.reshape(-1, 256), scaled, coordinates, role, energy)
    _, baseline = encoder.encode(tiles_data, 28)
    baseline_error = original_error(tiles_data, baseline, scaled, coordinates, role, energy)
    return {
        "normalized_mse": float(np.mean((restored - vectors) ** 2)),
        "candidate_original_error": candidate_error,
        "baseline_original_error": baseline_error,
        "original_error_ratio": candidate_error / baseline_error,
        "round_trip_verified": round_trip,
    }


def full_evaluation(role: dict, selected_shapes: np.ndarray, step: float) -> dict:
    original = role["original"]
    rows, cols = original.shape
    vectors = role["tiles"].reshape(-1, 8)
    indices, sign_code, shift_code, restored = quantize_vectors(vectors, selected_shapes, step)
    expected = decode_vectors(indices[:512], sign_code[:512], shift_code[:512], selected_shapes, step)
    if not np.allclose(restored[:512], expected, rtol=0, atol=1e-6):
        raise AssertionError("full E8P14 round-trip failed")
    public = inverse_regularize(untile(restored.reshape(-1, 256), rows, cols), role["suh"], role["svh"])
    metrics = reconstruction_metrics(original, public)
    return {"relative_mse": metrics["relative_mse"], "cosine": metrics["cosine"],
            "normalized_mse": float(np.mean((restored - vectors) ** 2))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only E8P-derived 14-bit vector quantization")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--train-indices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--tiles-per-role", type=int, default=32)
    parser.add_argument("--sample-tiles", type=int, default=128)
    parser.add_argument("--refine", type=int, default=2)
    parser.add_argument("--shape-count", type=int, choices=(32, 64, 128, 256), default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--codebook", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    train_indices = [int(value) for value in args.train_indices.split(",")]
    if not indices or args.tiles_per_role <= 0 or args.sample_tiles <= 0 or args.refine < 0 or args.workers <= 0:
        parser.error("invalid indices, tile counts, refinement or workers")
    if set(indices) & set(train_indices) and not args.codebook:
        parser.error("evaluation and training experts must be disjoint")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    if args.codebook:
        data = np.load(args.codebook)
        selected = data["indices"].astype(np.uint8)
        step = float(data["step"])
        training = {"codebook": str(args.codebook)}
    else:
        selected, step, training = train_codebook(args.model, offset, train_indices, args.tiles_per_role, args.refine, args.shape_count)
    selected_shapes = base_shapes()[selected]
    encoder = TileEncoder(args.workers, "cpu")
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            row = {"index": index, "layer": index // 384, "expert": index % 384, "role": role["role"]}
            row["sample"] = sample_evaluation(role, selected_shapes, step, encoder, args.sample_tiles)
            if args.full:
                row["full"] = full_evaluation(role, selected_shapes, step)
                row["cached_pair1_relative_mse"] = role["pair1_relative_mse"]
            results.append(row)
            print(json.dumps(row), flush=True)
    codebook_bytes = len(selected) + 2
    payload_bpw = (int(np.log2(len(selected))) + 8) / 8
    output = {
        "method": f"E8P-derived vector quantizer with {int(np.log2(len(selected)))} shape bits, 7 sign bits and 1 shift bit per 8 weights",
        "paper": "https://arxiv.org/abs/2402.04396",
        "indices": indices,
        "train_indices": train_indices,
        "training": training,
        "selected_indices": selected.tolist(),
        "step": float(step),
        "activation_calibration": False,
        "routing_calibration": False,
        "shared_codebook_bytes": codebook_bytes,
        "payload_bpw": payload_bpw,
        "effective_bpw": payload_bpw + 8 * (6 * (5120 + 2304)) / EXPERT_WEIGHTS +
                         8 * codebook_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS),
        "decoder_changed": True,
        "full_matrices": args.full,
        "results": results,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["The shared shape subset is optimized on weights only, with no global-optimality guarantee."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), indices=selected, step=np.float32(step))
    print(json.dumps({k: v for k, v in output.items() if k not in ("results", "training")}, indent=2))


if __name__ == "__main__":
    main()
