#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from fp4_entropy import model_header
from quad_trellis import GroupSearch, decode_groups, pack_states
from stq_datafree import TileEncoder
from stq import pair_decode, tensor_core_perm, tile_weights
from trellis_codebook_screen import original_error


def product_table(subcodebooks: np.ndarray) -> np.ndarray:
    if subcodebooks.shape != (4, 256):
        raise ValueError("expected four 256-entry subcodebooks")
    words = np.arange(65536, dtype=np.uint32)
    high = words >> 8
    low = words & 255
    return np.stack([subcodebooks[0, high], subcodebooks[1, high],
                     subcodebooks[2, low], subcodebooks[3, low]], axis=1).astype(np.float32)


def initial_subcodebooks(rate_n: int) -> np.ndarray:
    pair = pair_decode(np.arange(256, dtype=np.uint16), rate_n).view("<f2").astype(np.float32)
    return np.stack([pair[:, 0], pair[:, 1], pair[:, 0], pair[:, 1]]).astype(np.float16)


def update_subcodebooks(states: np.ndarray, targets: np.ndarray, previous: np.ndarray, alpha: float) -> np.ndarray:
    high = states >> 8
    low = states & 255
    groups = targets.reshape(-1, 4)
    high_counts = np.bincount(high.ravel(), minlength=256).astype(np.float64)
    low_counts = np.bincount(low.ravel(), minlength=256).astype(np.float64)
    updated = previous.astype(np.float32).copy()
    for row in range(2):
        sums = np.bincount(high.ravel(), weights=groups[:, row], minlength=256)
        updated[row] = np.divide(sums + alpha * previous[row], high_counts + alpha,
                                 out=previous[row].astype(np.float32).copy(), where=high_counts + alpha > 0)
    for row in range(2, 4):
        sums = np.bincount(low.ravel(), weights=groups[:, row], minlength=256)
        updated[row] = np.divide(sums + alpha * previous[row], low_counts + alpha,
                                 out=previous[row].astype(np.float32).copy(), where=low_counts + alpha > 0)
    return updated.astype(np.float16)


def reconstruction_mse(codebook: np.ndarray, states: np.ndarray, tiles: np.ndarray) -> float:
    restored = codebook[states]
    expected = tiles.reshape(states.shape + (codebook.shape[1],))
    return float(np.mean((restored - expected) ** 2))


def sample_coordinates(rows: int, cols: int) -> list[tuple[int, int]]:
    tk, tn = rows // 16, cols // 16
    stride = max(tk, tn) * 3 // 128
    coordinates = []
    for p in range(0, max(tk, tn) * 3, stride):
        if len(coordinates) == 128:
            break
        i, wv = divmod(p, 3)
        coordinates.append(((i % tk) * 16, ((i + wv) % tn) * 16))
    return coordinates


def evaluate(search: GroupSearch, subcodebooks: np.ndarray, role: dict, encoder: TileEncoder,
             rate_n: int, evaluation_tiles: int = 128) -> dict:
    from stq_datafree import sample_tiles
    original = role["original"]
    rows, cols = original.shape
    scaled = untile(role["tiles"], rows, cols)
    tiles = sample_tiles(scaled)[:evaluation_tiles]
    permutation = tensor_core_perm()
    states = []
    for tile in tiles:
        states.append(search.run(tile[permutation]))
    states = np.asarray(states)
    packed = pack_states(states, rate_n, 4)
    restored = decode_groups(packed, rate_n, 4, product_table(subcodebooks))
    coordinates = sample_coordinates(rows, cols)
    energy = float(np.sum(original.astype(np.float64) ** 2))
    return {"normalized_mse": float(np.mean((restored - tiles) ** 2)),
            "original_error": original_error(tiles, restored, scaled, coordinates, role, energy)}


def baseline_metrics(role: dict, encoder: TileEncoder, rate_n: int, evaluation_tiles: int = 128) -> dict:
    from stq_datafree import sample_tiles
    original = role["original"]
    rows, cols = original.shape
    scaled = untile(role["tiles"], rows, cols)
    tiles = sample_tiles(scaled)[:evaluation_tiles]
    packed, _ = encoder.encode(tiles, rate_n, reconstruct=False)
    restored = tile_weights(packed, rate_n).view("<f2").astype(np.float32)
    coordinates = sample_coordinates(rows, cols)
    energy = float(np.sum(original.astype(np.float64) ** 2))
    return {"normalized_mse": float(np.mean((restored - tiles) ** 2)),
            "original_error": original_error(tiles, restored, scaled, coordinates, role, energy)}


def main() -> None:
    parser = argparse.ArgumentParser(description="QUAD1 high/low-byte product trellis codebook experiment")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--train-expert", type=int, default=0)
    parser.add_argument("--tuning-expert", type=int, default=1)
    parser.add_argument("--validation-expert", type=int, default=3)
    parser.add_argument("--tile-stride", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluation-tiles", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.evaluation_tiles <= 0 or args.tile_stride <= 0 or args.iterations < 0:
        parser.error("invalid evaluation tile count, tile stride, or iterations")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    role = load_expert(args.model, offset, cache, args.train_expert, args.rate_n, False)[0]
    tiles = role["tiles"][::args.tile_stride]
    permutation = tensor_core_perm()
    tiles = tiles[:, permutation]
    original_subcodebooks = initial_subcodebooks(args.rate_n)
    subcodebooks = original_subcodebooks.copy()
    history = []
    for iteration in range(args.iterations):
        search = GroupSearch(args.rate_n, 4, product_table(subcodebooks))
        states = []
        for tile in tiles:
            states.append(search.run(tile))
        states = np.asarray(states)
        subcodebooks = update_subcodebooks(states, tiles, subcodebooks, 64.0)
        mse = reconstruction_mse(product_table(subcodebooks), states, tiles)
        history.append({"iteration": iteration + 1, "training_mse": mse})
        print(json.dumps(history[-1]), flush=True)
    tuning_role = load_expert(args.model, offset, cache, args.tuning_expert, args.rate_n, True)[0]
    validation_role = load_expert(args.model, offset, cache, args.validation_expert, args.rate_n, True)[0]
    encoder = TileEncoder(args.workers, "cpu")
    tuning_baseline = baseline_metrics(tuning_role, encoder, args.rate_n, args.evaluation_tiles)
    validation_baseline = baseline_metrics(validation_role, encoder, args.rate_n, args.evaluation_tiles)
    results = []
    for alpha in (0, 16, 64, 256, 1024, 8192):
        candidate = ((subcodebooks.astype(np.float32) * 64 + alpha * original_subcodebooks.astype(np.float32)) / (64 + alpha)).astype(np.float16)
        search = GroupSearch(args.rate_n, 4, product_table(candidate))
        tuned = evaluate(search, candidate, tuning_role, encoder, args.rate_n, args.evaluation_tiles)
        validated = evaluate(search, candidate, validation_role, encoder, args.rate_n, args.evaluation_tiles)
        results.append({"alpha": alpha, "tuning": tuned, "validation": validated,
                        "tuning_error_reduction": 1 - tuned["original_error"] / tuning_baseline["original_error"],
                        "validation_error_reduction": 1 - validated["original_error"] / validation_baseline["original_error"]})
        print(json.dumps(results[-1]), flush=True)
    selected = min(results, key=lambda result: result["tuning"]["original_error"])
    result = {"method": "QUAD1 product trellis codebook with high/low-byte conditional updates",
              "rate_n": args.rate_n, "train_expert": args.train_expert,
              "tuning_expert": args.tuning_expert, "validation_expert": args.validation_expert,
              "tile_stride": args.tile_stride, "iterations": args.iterations,
              "activation_calibration": False, "routing_calibration": False,
              "history": history, "selected_alpha": selected["alpha"], "evaluation_tiles": args.evaluation_tiles,
              "tuning_baseline": tuning_baseline, "validation_baseline": validation_baseline, "results": results,
              "elapsed_seconds": time.monotonic() - started,
              "limitations": [f"Small held-out-expert screen using {args.evaluation_tiles} tiles per evaluation; no production bitstream or full-model KLD."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), subcodebooks=subcodebooks, original=original_subcodebooks)
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
