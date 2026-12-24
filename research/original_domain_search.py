#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from quad_codebook_screen import sample_coordinates
from stq import tile_weights
from stq_datafree import TileEncoder, fwht


@lru_cache(maxsize=1)
def hadamard_matrix() -> np.ndarray:
    return fwht(np.eye(128, dtype=np.float32)).astype(np.float64)


def operators(suh: np.ndarray, svh: np.ndarray, row: int, col: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = hadamard_matrix()
    br, bc = row // 128 * 128, col // 128 * 128
    left = suh[br:br + 128, None].astype(np.float64) * h[:, row - br:row - br + 16]
    right = h[:, col - bc:col - bc + 16].T * svh[bc:bc + 128][None, :].astype(np.float64)
    return left, right, left.T @ left, right @ right.T


def decoded_bit_flips(packed: np.ndarray, rate_n: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint16)
    if packed.shape != (rate_n,):
        raise ValueError("expected one PAIR1 tile")
    count = 16 * rate_n
    variants = np.tile(packed, (count, 1))
    bit = np.arange(count, dtype=np.uint16)
    variants[np.arange(count), bit // 16] ^= np.uint16(1) << (bit % 16)
    return tile_weights(variants, rate_n).view("<f2").astype(np.float32)


def residual_form(residual: np.ndarray, row: int, col: int, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    br, bc = row // 128 * 128, col // 128 * 128
    block = residual[br:br + 128, bc:bc + 128].astype(np.float64)
    return left.T @ block @ right.T


def best_flip(packed: np.ndarray, restored: np.ndarray, a: np.ndarray, b: np.ndarray,
              g: np.ndarray, rate_n: int) -> tuple[int, float, np.ndarray]:
    variants = decoded_bit_flips(packed, rate_n)
    deltas = (variants - restored[None, :]).reshape(-1, 16, 16).astype(np.float64)
    ad = a[None, :, :] @ deltas
    db = deltas @ b[None, :, :]
    scores = 2 * np.sum(deltas * g[None, :, :], axis=(1, 2)) + np.sum(ad * db, axis=(1, 2))
    best = int(np.argmin(scores))
    return best, float(scores[best]), deltas[best]


def improve_tile(packed: np.ndarray, rate_n: int, residual: np.ndarray, row: int, col: int,
                 suh: np.ndarray, svh: np.ndarray, max_flips: int) -> tuple[np.ndarray, np.ndarray, dict]:
    packed = packed.copy()
    restored = tile_weights(packed[None, :], rate_n).view("<f2").astype(np.float32)[0]
    left, right, a, b = operators(suh, svh, row, col)
    g = residual_form(residual, row, col, left, right)
    flips = []
    for _ in range(max_flips):
        bit, score, delta = best_flip(packed, restored, a, b, g, rate_n)
        if score >= -1e-12:
            break
        packed[bit // 16] ^= np.uint16(1 << (bit % 16))
        g += a @ delta @ b
        flips.append({"bit": bit, "predicted_error_reduction": -score})
    restored = tile_weights(packed[None, :], rate_n).view("<f2").astype(np.float32)[0]
    expected = float(sum(f["predicted_error_reduction"] for f in flips))
    return packed, restored, {"flips": flips, "predicted_error_reduction": expected}


def evaluate_role(role: dict, encoder: TileEncoder, rate_n: int, tile_count: int, max_flips: int) -> tuple[dict, dict]:
    original = role["original"]
    rows, cols = original.shape
    scaled = untile(role["tiles"], rows, cols)
    packed, restored = encoder.encode(role["tiles"], rate_n, reconstruct=True)
    baseline_inner = untile(restored, rows, cols)
    baseline_public = inverse_regularize(baseline_inner, role["suh"], role["svh"])
    baseline = reconstruction_metrics(original, baseline_public)
    residual = baseline_public.astype(np.float64) - original.astype(np.float64)
    energy = float(np.sum(original.astype(np.float64) ** 2))
    baseline_sample_error = float(np.sum(residual * residual) / energy)
    coordinates = sample_coordinates(rows, cols)[:tile_count]
    candidate_inner = baseline_inner.copy()
    selected_packed = []
    flips = []
    started = time.monotonic()
    for row, col in coordinates:
        index = (row // 16) * (cols // 16) + col // 16
        candidate, values, info = improve_tile(packed[index], rate_n, residual, row, col,
                                               role["suh"], role["svh"], max_flips)
        candidate_inner[row:row + 16, col:col + 16] = values.reshape(16, 16)
        left, right, _, _ = operators(role["suh"], role["svh"], row, col)
        delta = left @ (values - restored[index]).reshape(16, 16) @ right
        br, bc = row // 128 * 128, col // 128 * 128
        residual[br:br + 128, bc:bc + 128] += delta
        selected_packed.append(candidate)
        flips.append({"row": row, "col": col, **info})
    candidate_public = inverse_regularize(candidate_inner, role["suh"], role["svh"])
    candidate = reconstruction_metrics(original, candidate_public)
    candidate_sample_error = float(np.sum((candidate_public.astype(np.float64) - original) ** 2) / energy)
    result = {
        "role": role["role"],
        "rate_n": rate_n,
        "modified_tiles": len(coordinates),
        "max_flips_per_tile": max_flips,
        "accepted_flips": sum(len(f["flips"]) for f in flips),
        "baseline_relative_mse": baseline["relative_mse"],
        "candidate_relative_mse": candidate["relative_mse"],
        "baseline_cosine": baseline["cosine"],
        "candidate_cosine": candidate["cosine"],
        "cached_pair1_relative_mse": role["pair1_relative_mse"],
        "baseline_sampled_error_over_full_energy": baseline_sample_error,
        "candidate_sampled_error_over_full_energy": candidate_sample_error,
        "sampled_error_reduction": 1 - candidate_sample_error / baseline_sample_error,
        "predicted_error_reduction_over_full_energy": sum(f["predicted_error_reduction"] for f in flips) / energy,
        "actual_error_reduction_over_full_energy": baseline_sample_error - candidate_sample_error,
        "search_seconds": time.monotonic() - started,
    }
    artifact = {"coordinates": np.asarray(coordinates, dtype=np.int32),
                "packed": np.asarray(selected_packed, dtype=np.uint16), "flips": flips}
    return result, artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy PAIR1 bit flips scored in exact original-weight space")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--roles", default="gate,up,down")
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--tiles", type=int, default=16)
    parser.add_argument("--max-flips", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    roles = set(args.roles.split(","))
    if not indices or not roles.issubset({"gate", "up", "down"}) or args.tiles <= 0 or args.max_flips < 0 or args.workers <= 0:
        parser.error("invalid indices, roles, tiles, workers or flips")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    encoder = TileEncoder(args.workers, "cpu")
    results = []
    artifacts = {}
    for index in indices:
        for role in load_expert(args.model, offset, cache, index, args.rate_n, True):
            if role["role"] not in roles:
                continue
            result, artifact = evaluate_role(role, encoder, args.rate_n, args.tiles, args.max_flips)
            result.update({"index": index, "layer": index // 384, "expert": index % 384})
            results.append(result)
            artifacts[f"{index}_{role['role']}"] = artifact
            print(json.dumps(result), flush=True)
    output = {
        "method": "greedy bit flips scored with the exact quadratic original-weight error through both Hadamard transforms",
        "indices": indices,
        "roles": sorted(roles),
        "rate_n": args.rate_n,
        "tiles_per_role": args.tiles,
        "max_flips_per_tile": args.max_flips,
        "activation_calibration": False,
        "routing_calibration": False,
        "additional_bits": 0,
        "decoder_changed": False,
        "results": results,
        "mean_sampled_error_reduction": float(np.mean([r["sampled_error_reduction"] for r in results])),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            f"Only {args.tiles} tiles per projection are modified; full-matrix gains are correspondingly small.",
            "Greedy bit flips are a local search, not a proof of a global trellis optimum.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    arrays = {}
    for key, artifact in artifacts.items():
        arrays[f"{key}_coordinates"] = artifact["coordinates"]
        arrays[f"{key}_packed"] = artifact["packed"]
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    print(json.dumps({k: v for k, v in output.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
