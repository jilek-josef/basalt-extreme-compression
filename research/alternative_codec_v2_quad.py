#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_pair import (HELD_OUT, PERMUTATION, TRAIN_INDICES, sample_for_role)
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from quad_codebook_screen import initial_subcodebooks, product_table
from quad_trellis import GroupSearch, joint_pair_codebooks
from stq_datafree import sample_tiles
from trellis_codebook_screen import original_error

ROOT = Path(__file__).resolve().parents[1]


def encode_quad(tiles: np.ndarray, codebooks: np.ndarray, pin_pass: int = 64, workers: int = 8,
                weights: np.ndarray | None = None) -> np.ndarray:
    library = ctypes.CDLL(str(ROOT / "build" / "research" / "libalternative_codec_v2_trellis.so"))
    function = library.alternative_codec_v2_quad_encode
    function.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    function.restype = ctypes.c_int
    tiles = np.ascontiguousarray(tiles, dtype=np.float32)
    table = np.ascontiguousarray(codebooks, dtype=np.float32)
    states = np.empty((len(tiles), 64), dtype=np.uint16)
    weight_data = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32).ctypes.data
    result = function(28, tiles.ctypes.data, len(tiles), table.ctypes.data, weight_data,
                      states.ctypes.data, pin_pass, workers)
    if result:
        raise RuntimeError(f"quad encoder returned {result}")
    return states


def decode_quad(states: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    phases = np.arange(64)[None, :] & 1
    values = codebooks[phases, states].reshape(len(states), 256)
    restored = np.empty((len(states), 256), dtype=np.float32)
    restored[:, PERMUTATION] = values
    return restored


def tile_weights(role: dict, tile_ids: np.ndarray) -> np.ndarray:
    rows, cols = role["original"].shape
    nt = cols // 16
    suh, svh = role["suh"], role["svh"]
    weights = []
    for index in tile_ids:
        row = (int(index) // nt) * 16
        col = (int(index) % nt) * 16
        values = (suh[row:row + 16, None].astype(np.float32) *
                  svh[None, col:col + 16].astype(np.float32)).reshape(-1)[PERMUTATION] ** 2
        weights.append(values / np.mean(values))
    return np.asarray(weights, dtype=np.float32)


def update_quad(states: np.ndarray, tiles: np.ndarray, weights: np.ndarray,
                initial: np.ndarray, current: np.ndarray, prior_strength: float) -> tuple[np.ndarray, dict]:
    targets = tiles[:, PERMUTATION].reshape(-1, 64, 4)
    updated = current.astype(np.float32).copy()
    diagnostics = []
    for phase in (0, 1):
        selected = states[:, phase::2].ravel()
        values = targets[:, phase::2].reshape(-1, 4)
        w = weights[:, phase::2].reshape(-1, 4) if weights.ndim == 3 else weights.reshape(-1, 256)[:, PERMUTATION].reshape(-1, 64, 4)[:, phase::2].reshape(-1, 4)
        counts = np.bincount(selected, weights=w[:, 0], minlength=65536).astype(np.float64)
        seen = counts > 0
        for column in range(4):
            sums = np.bincount(selected, weights=w[:, column] * values[:, column], minlength=65536)
            prior = initial[phase, :, column].astype(np.float64)
            updated[phase, seen, column] = (sums[seen] + prior_strength * prior[seen]) / (counts[seen] + prior_strength)
        diagnostics.append({"phase": phase, "seen_states": int(seen.sum())})
    restored = decode_quad(states, updated)
    return updated.astype(np.float16).astype(np.float32), {
        "training_normalized_mse": float(np.mean((restored - tiles) ** 2)), "updates": diagnostics}


def evaluate_quad(role: dict, tiles: np.ndarray, coordinates: list[tuple[int, int]], tile_ids: np.ndarray,
                  codebooks: np.ndarray, workers: int, weighted: bool = True) -> dict:
    weights = tile_weights(role, tile_ids) if weighted else None
    states = encode_quad(tiles[:, PERMUTATION], codebooks, 64, workers, weights)
    restored = decode_quad(states, codebooks)
    rows, cols = role["original"].shape
    scaled = np.ascontiguousarray(role["tiles"].reshape(rows // 16, cols // 16, 16, 16).transpose(
        0, 2, 1, 3).reshape(rows, cols))
    energy = float(np.sum(role["original"].astype(np.float64) ** 2))
    return {"normalized_mse": float(np.mean((restored - tiles) ** 2)),
            "original_sample_error": original_error(tiles, restored, scaled, coordinates, role, energy)}


def initializations() -> dict[str, np.ndarray]:
    product = product_table(initial_subcodebooks(28))
    return {"joint_pair": joint_pair_codebooks(28), "byte_product": np.stack([product, product])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Broad multi-start weighted four-weight joint trellis codebook")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--tile-stride", type=int, default=128)
    parser.add_argument("--sample-tiles", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.iterations, args.tile_stride, args.sample_tiles, args.workers) <= 0:
        parser.error("iteration, stride, sample and worker counts must be positive")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    train_parts, weight_parts = [], []
    for index in TRAIN_INDICES:
        for role in load_expert(args.model, offset, cache, index, 28, True):
            ids = np.arange(0, len(role["tiles"]), args.tile_stride)
            train_parts.append(role["tiles"][ids])
            weight_parts.append(tile_weights(role, ids))
    train_tiles = np.concatenate(train_parts)
    train_weights = np.concatenate(weight_parts)
    del train_parts, weight_parts
    held_out = {index: load_expert(args.model, offset, cache, index, 28, True) for index in HELD_OUT}
    samples = {index: [sample_for_role(role, args.sample_tiles) for role in roles]
               for index, roles in held_out.items()}
    sample_ids = {index: [np.asarray([(row // 16) * (role["original"].shape[1] // 16) + col // 16
                                      for row, col in coordinates], dtype=np.int64)
                          for role, (_, coordinates) in zip(roles, samples[index])]
                  for index, roles in held_out.items()}
    initial = initializations()["joint_pair"]
    baselines = {}
    for index, roles in held_out.items():
        baselines[index] = [evaluate_quad(role, tiles, coords, ids, initial, args.workers, False)
                            for role, (tiles, coords), ids in zip(roles, samples[index], sample_ids[index])]
    starts = [("joint_pair", 128.0), ("joint_pair", 1024.0), ("byte_product", 128.0)]
    snapshots = []
    history = []
    inits = initializations()
    for name, prior in starts:
        codebooks = inits[name].copy()
        for iteration in range(1, args.iterations + 1):
            states = encode_quad(train_tiles[:, PERMUTATION], codebooks, 16, args.workers, train_weights)
            codebooks, info = update_quad(states, train_tiles, train_weights, inits[name], codebooks, prior)
            record = {"initialization": name, "prior_strength": prior, "iteration": iteration, **info}
            history.append(record)
            snapshots.append({"initialization": name, "prior_strength": prior,
                              "iteration": iteration, "codebooks": codebooks.copy()})
            print(json.dumps(record), flush=True)
    selection = []
    for candidate in snapshots:
        role_scores = []
        for role, (tiles, coords), ids, baseline in zip(held_out[12051], samples[12051], sample_ids[12051], baselines[12051]):
            metrics = evaluate_quad(role, tiles, coords, ids, candidate["codebooks"], args.workers)
            role_scores.append({"role": role["role"], **metrics,
                                "original_error_ratio_to_joint_start": metrics["original_sample_error"] /
                                baseline["original_sample_error"]})
        selection.append({"initialization": candidate["initialization"], "prior_strength": candidate["prior_strength"],
                          "iteration": candidate["iteration"], "roles": role_scores,
                          "mean_original_error_ratio": float(np.mean([r["original_error_ratio_to_joint_start"] for r in role_scores]))})
        print(json.dumps(selection[-1]), flush=True)
    best = snapshots[int(np.argmin([r["mean_original_error_ratio"] for r in selection]))]
    validation = []
    for index, roles in held_out.items():
        for role, (tiles, coords), ids, baseline in zip(roles, samples[index], sample_ids[index], baselines[index]):
            metrics = evaluate_quad(role, tiles, coords, ids, best["codebooks"], args.workers)
            validation.append({"index": index, "role": role["role"], **metrics, "joint_start_baseline": baseline})
    codebook_bytes = best["codebooks"].astype(np.float16).nbytes
    output = {
        "method": "Multi-start original-scale-weighted joint four-weight closing-state trellis with iterative conditional-mean updates",
        "rate_n": 28, "fixed_index_bpw": 1.75, "train_indices": list(TRAIN_INDICES),
        "held_out_indices": list(HELD_OUT), "training_tiles": len(train_tiles), "tile_stride": args.tile_stride,
        "shared_codebook_bytes": codebook_bytes,
        "model_wide_codebook_bpw": 8 * codebook_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS),
        "scale_bpw": 8 * 6 * (5120 + 2304) / (3 * 5120 * 2304),
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "history": history, "selection": selection,
        "selected": {k: best[k] for k in ("initialization", "prior_strength", "iteration")},
        "validation": validation, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Original-scale weights are the diagonal tile approximation; reported original-domain errors are exact for the sampled tiles.",
                        "This is a fixed-width sample screen until a complete entropy-coded stream is measured."]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected": output["selected"], "validation": validation,
                      "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
