#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import EXPERT_WEIGHTS, LAYERS, EXPERTS, model_header
from full_pin_fast import decode_states
from quad_codebook_screen import sample_coordinates
from stq import pair_decode, tensor_core_perm
from stq_datafree import sample_tiles
from trellis_codebook_screen import original_error

ROOT = Path(__file__).resolve().parents[1]
PERMUTATION = tensor_core_perm()
TRAIN_INDICES = (0, 1, 2, 3, 17, 33, 65, 129)
HELD_OUT = (12051, 8298)


def encode_custom(tiles: np.ndarray, rate_n: int, codebook: np.ndarray, pin_pass: int = 64,
                  workers: int = 8) -> np.ndarray:
    library = ctypes.CDLL(str(ROOT / "build" / "research" / "libfullpin.so"))
    function = library.full_pin_encode
    function.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_uint32, ctypes.c_uint32]
    function.restype = ctypes.c_int
    table = np.ascontiguousarray(codebook, dtype=np.float32)
    w0, w1 = (np.ascontiguousarray(table[:, i]) for i in (0, 1))
    tiles = np.ascontiguousarray(tiles, dtype=np.float32)
    states = np.empty((len(tiles), 128), dtype=np.uint16)
    result = function(rate_n, tiles.ctypes.data, len(tiles), w0.ctypes.data, w1.ctypes.data,
                      states.ctypes.data, pin_pass, workers)
    if result:
        raise RuntimeError(f"custom trellis encoder returned {result}")
    return states


def decode_custom(states: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    restored = np.empty((len(states), 256), dtype=np.float32)
    restored[:, PERMUTATION] = codebook[states].reshape(len(states), 256)
    return restored


def update_codebook(states: np.ndarray, tiles: np.ndarray, initial: np.ndarray,
                    current: np.ndarray, prior_strength: float) -> tuple[np.ndarray, dict]:
    flat_states = states.ravel()
    counts = np.bincount(flat_states, minlength=65536).astype(np.float64)
    seen = counts > 0
    updated = current.astype(np.float32).copy()
    targets = tiles[:, PERMUTATION].reshape(-1, 2)
    for column in range(2):
        sums = np.bincount(flat_states, weights=targets[:, column], minlength=65536)
        prior = initial[:, column].astype(np.float64)
        updated[seen, column] = (sums[seen] + prior_strength * prior[seen]) / (counts[seen] + prior_strength)
    restored = decode_custom(states, updated)
    return updated.astype(np.float16).astype(np.float32), {
        "seen_states": int(seen.sum()),
        "training_normalized_mse": float(np.mean((restored - tiles) ** 2)),
    }


def sample_for_role(role: dict, count: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    rows, cols = role["original"].shape
    scaled = np.ascontiguousarray(role["tiles"].reshape(rows // 16, cols // 16, 16, 16).transpose(
        0, 2, 1, 3).reshape(rows, cols))
    tiles = sample_tiles(scaled)[:count]
    return tiles, sample_coordinates(rows, cols)[:count]


def evaluate_codebook(role: dict, tiles: np.ndarray, coordinates: list[tuple[int, int]],
                      codebook: np.ndarray, workers: int) -> dict:
    states = encode_custom(tiles[:, PERMUTATION], 28, codebook, 64, workers)
    restored = decode_custom(states, codebook)
    rows, cols = role["original"].shape
    scaled = np.ascontiguousarray(role["tiles"].reshape(rows // 16, cols // 16, 16, 16).transpose(
        0, 2, 1, 3).reshape(rows, cols))
    energy = float(np.sum(role["original"].astype(np.float64) ** 2))
    return {"normalized_mse": float(np.mean((restored - tiles) ** 2)),
            "original_sample_error": original_error(tiles, restored, scaled, coordinates, role, energy)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Iteratively optimized two-weight trellis codebook")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--tile-stride", type=int, default=64)
    parser.add_argument("--sample-tiles", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--priors", type=float, nargs="+", default=[128.0, 1024.0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.iterations, args.tile_stride, args.sample_tiles, args.workers) <= 0:
        parser.error("iteration, stride, sample and worker counts must be positive")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    initial = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
    training = []
    for index in TRAIN_INDICES:
        for role in load_expert(args.model, offset, cache, index, 28, False):
            training.append(role["tiles"][::args.tile_stride])
    train_tiles = np.concatenate(training)
    del training
    held_out = {index: load_expert(args.model, offset, cache, index, 28, True) for index in HELD_OUT}
    samples = {index: [sample_for_role(role, args.sample_tiles) for role in roles]
               for index, roles in held_out.items()}
    baselines = {}
    for index, roles in held_out.items():
        baselines[index] = []
        for role, (tiles, coordinates) in zip(roles, samples[index]):
            baselines[index].append(evaluate_codebook(role, tiles, coordinates, initial, args.workers))
    snapshots = []
    history = []
    for prior in args.priors:
        codebook = initial.copy()
        for iteration in range(1, args.iterations + 1):
            states = encode_custom(train_tiles[:, PERMUTATION], 28, codebook, 16, args.workers)
            codebook, info = update_codebook(states, train_tiles, initial, codebook, prior)
            record = {"prior_strength": prior, "iteration": iteration, **info}
            history.append(record)
            snapshots.append({"prior_strength": prior, "iteration": iteration, "codebook": codebook.copy()})
            print(json.dumps(record), flush=True)
    selection = []
    for candidate in snapshots:
        role_scores = []
        for role, (tiles, coordinates), baseline in zip(held_out[12051], samples[12051], baselines[12051]):
            metrics = evaluate_codebook(role, tiles, coordinates, candidate["codebook"], args.workers)
            role_scores.append({"role": role["role"], **metrics,
                                "original_error_ratio_to_full_pin": metrics["original_sample_error"] /
                                baseline["original_sample_error"]})
        score = float(np.mean([r["original_error_ratio_to_full_pin"] for r in role_scores]))
        selection.append({"prior_strength": candidate["prior_strength"], "iteration": candidate["iteration"],
                          "mean_original_error_ratio": score, "roles": role_scores})
        print(json.dumps(selection[-1]), flush=True)
    best_index = int(np.argmin([r["mean_original_error_ratio"] for r in selection]))
    best = snapshots[best_index]
    validation = []
    for index, roles in held_out.items():
        for role, (tiles, coordinates), baseline in zip(roles, samples[index], baselines[index]):
            metrics = evaluate_codebook(role, tiles, coordinates, best["codebook"], args.workers)
            validation.append({"index": index, "role": role["role"], **metrics,
                               "baseline": baseline,
                               "original_error_ratio_to_full_pin": metrics["original_sample_error"] /
                               baseline["original_sample_error"]})
    codebook_bytes = best["codebook"].astype(np.float16).nbytes
    output = {
        "method": "Multi-start iterative Lloyd updates of a custom two-weight closing-state trellis codebook",
        "rate_n": 28, "fixed_index_bpw": 1.75,
        "scale_bpw": 8 * 6 * (5120 + 2304) / (3 * 5120 * 2304),
        "shared_codebook_bytes": codebook_bytes,
        "model_wide_codebook_bpw": 8 * codebook_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS),
        "train_indices": list(TRAIN_INDICES), "held_out_indices": list(HELD_OUT),
        "tile_stride": args.tile_stride, "training_tiles": len(train_tiles),
        "pin_pass_training": 16, "pin_pass_evaluation": 64,
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "history": history, "selection": selection,
        "selected": {"prior_strength": best["prior_strength"], "iteration": best["iteration"]},
        "validation": validation, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Sample screen uses fixed-width trellis indices; any entropy-coded full stream remains to be measured.",
                        "Codebook updates optimize normalized squared error, while model selection uses exact original-domain sample error."]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected": output["selected"], "validation": validation,
                      "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
