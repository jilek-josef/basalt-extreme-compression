#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_pair import (HELD_OUT, PERMUTATION, decode_custom, encode_custom,
                                       evaluate_codebook, sample_for_role)
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from stq import pair_decode
from stq_datafree import all_tiles, fwht

TRAIN_EXACT = (0, 1, 17, 65, 129, 257)


def original_adjoint(residual: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    scaled = residual * suh[:, None] * svh[None, :]
    return fwht(np.swapaxes(fwht(scaled), 0, 1)).swapaxes(0, 1)


def original_gradient(role: dict, restored_tiles: np.ndarray, tile_ids: np.ndarray) -> tuple[np.ndarray, float]:
    rows, cols = role["original"].shape
    modified = role["tiles"].copy()
    modified[tile_ids] = restored_tiles
    public = inverse_regularize(untile(modified, rows, cols), role["suh"], role["svh"])
    residual = public.astype(np.float64) - role["original"].astype(np.float64)
    error = float(np.sum(residual * residual))
    gradient = original_adjoint(residual.astype(np.float32), role["suh"], role["svh"])
    return all_tiles(gradient)[tile_ids], error


def exact_update(roles: list[dict], tile_ids: list[np.ndarray], codebook: np.ndarray,
                 initial: np.ndarray, learning_rate: float, prior_strength: float,
                 workers: int) -> tuple[np.ndarray, dict]:
    counts = np.zeros(65536, dtype=np.float64)
    gradients = np.zeros((65536, 2), dtype=np.float64)
    energies = [float(np.sum(role["original"].astype(np.float64) ** 2)) for role in roles]
    energy_reference = float(np.mean(energies))
    sampled_error = 0.0
    sampled_baseline = 0.0
    for role, ids, energy in zip(roles, tile_ids, energies):
        weight = energy_reference / energy
        states = encode_custom(role["tiles"][ids][:, PERMUTATION], 28, codebook, 16, workers)
        restored = decode_custom(states, codebook)
        gradient, error = original_gradient(role, restored, ids)
        flat_states = states.ravel()
        values = gradient[:, PERMUTATION].reshape(-1, 2)
        counts += np.bincount(flat_states, minlength=65536) * weight
        for column in range(2):
            gradients[:, column] += np.bincount(flat_states, weights=values[:, column] * weight,
                                                minlength=65536)
        sampled_error += error * weight
        original = role["original"].astype(np.float64)
        sampled_baseline += float(np.sum(original * original)) * weight
    seen = counts > 0
    updated = codebook.copy()
    direction = gradients + prior_strength * (codebook - initial)
    updated[seen] -= learning_rate * direction[seen] / counts[seen, None]
    updated = updated.astype(np.float16).astype(np.float32)
    return updated, {"exact_sampled_relative_error": sampled_error / sampled_baseline,
                     "seen_states": int(seen.sum()),
                     "mean_absolute_update": float(np.mean(np.abs(updated - codebook))),
                     "maximum_absolute_update": float(np.max(np.abs(updated - codebook)))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact original-domain gradient optimization of a custom trellis codebook")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--tile-stride", type=int, default=128)
    parser.add_argument("--sample-tiles", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--prior", type=float, default=32.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.iterations, args.tile_stride, args.sample_tiles, args.workers) <= 0 or args.prior < 0:
        parser.error("invalid iteration, sampling, worker or prior setting")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    roles = [role for index in TRAIN_EXACT for role in load_expert(args.model, offset, cache, index, 28, True)]
    tile_ids = [np.arange(0, len(role["tiles"]), args.tile_stride) for role in roles]
    initial = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
    held_out = {index: load_expert(args.model, offset, cache, index, 28, True) for index in HELD_OUT}
    samples = {index: [sample_for_role(role, args.sample_tiles) for role in expert_roles]
               for index, expert_roles in held_out.items()}
    baselines = {index: [evaluate_codebook(role, tiles, coordinates, initial, args.workers)
                         for role, (tiles, coordinates) in zip(expert_roles, samples[index])]
                 for index, expert_roles in held_out.items()}
    history = []
    snapshots = []
    for learning_rate in args.learning_rates:
        codebook = initial.copy()
        for iteration in range(1, args.iterations + 1):
            codebook, info = exact_update(roles, tile_ids, codebook, initial, learning_rate, args.prior, args.workers)
            record = {"learning_rate": learning_rate, "iteration": iteration, **info}
            history.append(record)
            snapshots.append({"learning_rate": learning_rate, "iteration": iteration, "codebook": codebook.copy()})
            print(json.dumps(record), flush=True)
    selection = []
    for candidate in snapshots:
        scores = []
        for role, sample, baseline in zip(held_out[12051], samples[12051], baselines[12051]):
            metrics = evaluate_codebook(role, *sample, candidate["codebook"], args.workers)
            scores.append({"role": role["role"], **metrics,
                           "original_error_ratio_to_full_pin": metrics["original_sample_error"] /
                           baseline["original_sample_error"]})
        selection.append({"learning_rate": candidate["learning_rate"], "iteration": candidate["iteration"],
                          "roles": scores,
                          "mean_original_error_ratio": float(np.mean([s["original_error_ratio_to_full_pin"] for s in scores]))})
        print(json.dumps(selection[-1]), flush=True)
    best = snapshots[int(np.argmin([s["mean_original_error_ratio"] for s in selection]))]
    validation = []
    for index, expert_roles in held_out.items():
        for role, sample, baseline in zip(expert_roles, samples[index], baselines[index]):
            metrics = evaluate_codebook(role, *sample, best["codebook"], args.workers)
            validation.append({"index": index, "role": role["role"], **metrics, "baseline": baseline,
                               "original_error_ratio_to_full_pin": metrics["original_sample_error"] /
                               baseline["original_sample_error"]})
    codebook_bytes = best["codebook"].astype(np.float16).nbytes
    output = {
        "method": "Exact original-domain gradient descent on a custom two-weight closing-state trellis codebook",
        "rate_n": 28, "fixed_index_bpw": 1.75, "train_indices": list(TRAIN_EXACT),
        "held_out_indices": list(HELD_OUT), "tile_stride": args.tile_stride, "prior_strength": args.prior,
        "shared_codebook_bytes": codebook_bytes,
        "model_wide_codebook_bpw": 8 * codebook_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS),
        "scale_bpw": 8 * 6 * (5120 + 2304) / (3 * 5120 * 2304),
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "history": history, "selection": selection,
        "selected": {"learning_rate": best["learning_rate"], "iteration": best["iteration"]},
        "validation": validation, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["The exact gradient uses fixed trellis assignments during each codeword update; reassignment makes the total procedure heuristic.",
                        "Sample quality is measured exactly in original-weight space, but a complete coded matrix remains necessary for any claimed win."]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected": output["selected"], "validation": validation,
                      "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
