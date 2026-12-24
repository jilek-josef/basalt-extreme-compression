#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, untile
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from quad_codebook_screen import sample_coordinates
from quad_trellis import GroupSearch, decode_groups, joint_pair_codebooks, pack_states
from stq import pair_decode, tensor_core_perm, tile_weights
from stq_datafree import TileEncoder, sample_tiles
from trellis_codebook_screen import original_error


def search_tiles(search: GroupSearch, tiles: np.ndarray, workers: int,
                 weights: list[np.ndarray] | None = None) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if weights is None:
            states = list(pool.map(search.run, tiles))
        else:
            states = list(pool.map(lambda item: search.run(item[0], weights=item[1]), zip(tiles, weights)))
    return np.asarray(states)


def weight_vectors(role: dict, coordinates: list[tuple[int, int]]) -> list[np.ndarray]:
    permutation = tensor_core_perm()
    suh = role["suh"].astype(np.float32)
    svh = role["svh"].astype(np.float32)
    return [(suh[row:row + 16, None] * svh[None, col:col + 16]).reshape(-1)[permutation].reshape(-1, 2) ** 2
            for row, col in coordinates]


def pair_evaluation(role: dict, encoder: TileEncoder, search: GroupSearch, pair: np.ndarray,
                    rate_n: int, workers: int, evaluation_tiles: int) -> dict:
    rows, cols = role["original"].shape
    scaled = untile(role["tiles"], rows, cols)
    tiles = sample_tiles(scaled)[:evaluation_tiles]
    permutation = tensor_core_perm()
    packed, _ = encoder.encode(tiles, rate_n, reconstruct=False)
    baseline = tile_weights(packed, rate_n).view("<f2").astype(np.float32)
    coordinates = sample_coordinates(rows, cols)[:evaluation_tiles]
    states = search_tiles(search, tiles[:, permutation], workers, weight_vectors(role, coordinates))
    candidate = decode_groups(pack_states(states, rate_n, 2), rate_n, 2, pair)
    energy = float(np.sum(role["original"].astype(np.float64) ** 2))
    baseline_error = original_error(tiles, baseline, scaled, coordinates, role, energy)
    candidate_error = original_error(tiles, candidate, scaled, coordinates, role, energy)
    return {
        "baseline_original_error": baseline_error,
        "candidate_original_error": candidate_error,
        "error_reduction": 1 - candidate_error / baseline_error,
        "baseline_normalized_mse": float(np.mean((baseline - tiles) ** 2)),
        "candidate_normalized_mse": float(np.mean((candidate - tiles) ** 2)),
    }


def update_joint(codebooks: np.ndarray, states: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, dict]:
    updated = codebooks.astype(np.float32).copy()
    groups = targets.reshape(len(targets), -1, 4)
    diagnostics = []
    for phase in (0, 1):
        selected = states[:, phase::2].ravel()
        values = groups[:, phase::2].reshape(-1, 4)
        counts = np.bincount(selected, minlength=65536).astype(np.float64)
        seen = counts > 0
        for column in range(4):
            sums = np.bincount(selected, weights=values[:, column], minlength=65536)
            updated[phase, seen, column] = sums[seen] / counts[seen]
        diagnostics.append({"phase": phase, "seen_codewords": int(np.sum(seen)),
                            "maximum_codeword_count": int(counts.max())})
    return updated.astype(np.float16).astype(np.float32), diagnostics


def joint_evaluation(codebooks: np.ndarray, search: GroupSearch, role: dict, rate_n: int,
                     workers: int, evaluation_tiles: int) -> dict:
    rows, cols = role["original"].shape
    scaled = untile(role["tiles"], rows, cols)
    tiles = sample_tiles(scaled)[:evaluation_tiles]
    permutation = tensor_core_perm()
    states = search_tiles(search, tiles[:, permutation], workers)
    restored = decode_groups(pack_states(states, rate_n, 4), rate_n, 4, codebooks)
    coordinates = sample_coordinates(rows, cols)[:evaluation_tiles]
    energy = float(np.sum(role["original"].astype(np.float64) ** 2))
    return {
        "normalized_mse": float(np.mean((restored - tiles) ** 2)),
        "original_error": original_error(tiles, restored, scaled, coordinates, role, energy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Original-scale PAIR1 search and joint QUAD1 dictionary screens")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--train-experts", default="0")
    parser.add_argument("--skip-weighted", action="store_true")
    parser.add_argument("--tuning-expert", type=int, default=1)
    parser.add_argument("--validation-expert", type=int, default=3)
    parser.add_argument("--tile-stride", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--evaluation-tiles", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tile_stride, args.iterations, args.evaluation_tiles, args.workers) <= 0:
        parser.error("tile stride, iterations, evaluation tiles and workers must be positive")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    train_indices = [int(value) for value in args.train_experts.split(",")]
    if not train_indices or args.tuning_expert in train_indices or args.validation_expert in train_indices:
        parser.error("training experts must be nonempty and disjoint from tuning and validation")
    train = [role for index in train_indices
             for role in load_expert(args.model, offset, cache, index, args.rate_n, False)]
    tuning = load_expert(args.model, offset, cache, args.tuning_expert, args.rate_n, True)
    validation = load_expert(args.model, offset, cache, args.validation_expert, args.rate_n, True)
    encoder = TileEncoder(args.workers, "cpu")
    pair = pair_decode(np.arange(65536, dtype=np.uint16), args.rate_n).view("<f2").astype(np.float32)
    pair_search = GroupSearch(args.rate_n, 2, pair)
    weighted = {}
    if not args.skip_weighted:
        for name, roles in (("tuning", tuning), ("validation", validation)):
            weighted[name] = [pair_evaluation(role, encoder, pair_search, pair, args.rate_n,
                                              args.workers, args.evaluation_tiles) for role in roles]
            print(json.dumps({"weighted_pair": name, "roles": weighted[name]}), flush=True)
    train_tiles = np.concatenate([role["tiles"][::args.tile_stride] for role in train])
    permutation = tensor_core_perm()
    train_permuted = train_tiles[:, permutation]
    codebooks = joint_pair_codebooks(args.rate_n)
    history = []
    for iteration in range(args.iterations + 1):
        search = GroupSearch(args.rate_n, 4, codebooks)
        states = search_tiles(search, train_permuted, args.workers)
        train_restored = decode_groups(pack_states(states, args.rate_n, 4), args.rate_n, 4, codebooks)
        record = {
            "iteration": iteration,
            "train_normalized_mse": float(np.mean((train_restored - train_tiles) ** 2)),
            "tuning": joint_evaluation(codebooks, search, tuning[0], args.rate_n, args.workers, args.evaluation_tiles),
            "validation": joint_evaluation(codebooks, search, validation[0], args.rate_n, args.workers, args.evaluation_tiles),
        }
        history.append(record)
        print(json.dumps({"joint": record}), flush=True)
        if iteration < args.iterations:
            codebooks, diagnostics = update_joint(codebooks, states, train_permuted)
            print(json.dumps({"dictionary_update": diagnostics}), flush=True)
    dictionary_bytes = codebooks.astype(np.float16).nbytes
    result = {
        "rate_n": args.rate_n,
        "train_experts": train_indices,
        "tuning_expert": args.tuning_expert,
        "validation_expert": args.validation_expert,
        "tile_stride": args.tile_stride,
        "iterations": args.iterations,
        "evaluation_tiles": args.evaluation_tiles,
        "activation_calibration": False,
        "routing_calibration": False,
        "weighted_pair": weighted,
        "joint_initialization": "phase-specific PAIR1 second windows with means over compatible first windows",
        "joint_history": history,
        "joint_dictionary_bytes": dictionary_bytes,
        "joint_effective_bpw_including_scales_and_dictionary":
            args.rate_n / 16 + 8 * (6 * (5120 + 2304) + dictionary_bytes) / (LAYERS * EXPERTS * EXPERT_WEIGHTS),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "The weighted PAIR1 objective uses diagonal original-scale weights inside each 16x16 tile.",
            "Joint QUAD1 is a small weight-only screen on sampled gate tiles, not a production codec or model-quality result.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), codebooks=codebooks.astype(np.float16))
    print(json.dumps({"output": str(args.output), "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
