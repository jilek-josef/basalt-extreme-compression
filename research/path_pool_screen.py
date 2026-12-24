#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states
from original_domain_search import operators, residual_form
from quad_codebook_screen import sample_coordinates
from quad_trellis import GroupSearch
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder, all_tiles


def candidate_tiles(role: dict, coordinates: list[tuple[int, int]], pins: list[int], rate_n: int,
                    workers: int) -> dict[int, np.ndarray]:
    rows, cols = role["original"].shape
    scaled = untile(role["tiles"], rows, cols)
    tiles = np.asarray([scaled[row:row + 16, col:col + 16].reshape(256) for row, col in coordinates],
                       dtype=np.float32)[:, tensor_core_perm()]
    pair = pair_decode(np.arange(65536, dtype=np.uint16), rate_n).view("<f2").astype(np.float32)
    search = GroupSearch(rate_n, 2, pair)
    result = {}
    for pin in pins:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            states = list(pool.map(lambda tile: search.run(tile, pin_pass=pin), tiles))
        result[pin] = np.asarray(states)
    return result


def select_pool(role: dict, baseline_states: np.ndarray, baseline: np.ndarray,
                candidates: dict[int, np.ndarray], coordinates: list[tuple[int, int]], pins: list[int],
                rate_n: int) -> tuple[np.ndarray, dict]:
    original = role["original"]
    rows, cols = original.shape
    public = inverse_regularize(baseline.copy(), role["suh"], role["svh"])
    baseline_metrics = reconstruction_metrics(original, public)
    residual = public.astype(np.float64) - original.astype(np.float64)
    selected_states = baseline_states.copy()
    selected = all_tiles(baseline).copy()
    counts = {pin: 0 for pin in pins}
    for tile, (row, col) in enumerate(coordinates):
        index = (row // 16) * (cols // 16) + col // 16
        current = selected[index].copy()
        left, right, a, b = operators(role["suh"], role["svh"], row, col)
        g = residual_form(residual, row, col, left, right)
        best_pin = None
        best_score = -1e-12
        best_values = None
        best_states = None
        for pin in pins:
            states = candidates[pin][tile:tile + 1]
            values = decode_states(states, rate_n)[0]
            delta = (values - current).astype(np.float64).reshape(16, 16)
            score = 2 * np.sum(g * delta) + np.sum((a @ delta) * (delta @ b))
            if score < best_score:
                best_pin, best_score, best_values, best_states = pin, score, values, states[0]
        if best_pin is not None:
            delta = (best_values - current).astype(np.float64).reshape(16, 16)
            selected_states[index] = best_states
            selected[index] = best_values
            br, bc = row // 128 * 128, col // 128 * 128
            residual[br:br + 128, bc:bc + 128] += left @ delta @ right
            counts[best_pin] += 1
    public = inverse_regularize(untile(selected, rows, cols), role["suh"], role["svh"])
    metrics = reconstruction_metrics(original, public)
    if metrics["relative_mse"] > baseline_metrics["relative_mse"] + 1e-7:
        raise AssertionError("pool selection increased original-domain error")
    return selected_states, {"metrics": metrics, "baseline_metrics": baseline_metrics,
                             "normalized_mse": float(np.mean((selected - role["tiles"]) ** 2)),
                             "chosen_by_pin": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Original-domain selection from a pool of PAIR1 closing-state paths")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--tiles", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    if not indices or args.tiles <= 0 or args.workers <= 0:
        parser.error("indices, tiles and workers must be nonempty and positive")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    encoder = TileEncoder(args.workers, "cpu")
    pools = {"short_full": [32, 64], "diverse": [8, 16, 24, 32, 40, 48, 56, 64]}
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache, index, args.rate_n, True):
            rows, cols = role["original"].shape
            coordinates = sample_coordinates(rows, cols)[:args.tiles]
            candidates = candidate_tiles(role, coordinates, sorted(set(pools["diverse"])), args.rate_n, args.workers)
            packed, restored = encoder.encode(role["tiles"], args.rate_n, reconstruct=True)
            states = tile_codewords(packed, args.rate_n)
            baseline = untile(restored, rows, cols)
            row = {"index": index, "layer": index // 384, "expert": index % 384, "role": role["role"]}
            previous = None
            for name, pins in pools.items():
                _, info = select_pool(role, states, baseline, candidates, coordinates, pins, args.rate_n)
                short = info["baseline_metrics"]["relative_mse"]
                mse = info["metrics"]["relative_mse"]
                row[name] = {"relative_mse": mse, "cosine": info["metrics"]["cosine"],
                             "normalized_mse": info["normalized_mse"],
                             "reduction_vs_shortened": 1 - mse / short,
                             "chosen_by_pin": info["chosen_by_pin"]}
                if previous is not None:
                    row[name]["reduction_vs_previous_pool"] = 1 - mse / previous
                previous = mse
            results.append(row)
            print(json.dumps(row), flush=True)
    output = {"method": "original-domain per-tile selection from diverse PAIR1 closing-state paths",
              "indices": indices, "rate_n": args.rate_n, "tiles_per_role": args.tiles,
              "activation_calibration": False, "routing_calibration": False,
              "additional_bits": 0, "decoder_changed": False, "results": results,
              "mean_diverse_reduction_vs_short_full": float(np.mean([r["diverse"]["reduction_vs_previous_pool"] for r in results])),
              "elapsed_seconds": time.monotonic() - started,
              "limitations": [f"Only {args.tiles} tiles per projection are replaced; no complete-matrix or global-optimality claim."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
