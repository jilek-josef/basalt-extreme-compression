#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from original_domain_search import operators, residual_form
from stq import tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder


def select_direction(role: dict, baseline_states: np.ndarray, candidate_states: np.ndarray,
                     rate_n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    original = role["original"]
    rows, cols = original.shape
    baseline = decode_states(baseline_states, rate_n)
    candidate = decode_states(candidate_states, rate_n)
    public = inverse_regularize(untile(baseline, rows, cols), role["suh"], role["svh"])
    baseline_metrics = reconstruction_metrics(original, public)
    residual = public.astype(np.float64) - original.astype(np.float64)
    selected_states = baseline_states.copy()
    selected = baseline.copy()
    accepted = 0
    for index in range(len(selected_states)):
        if np.array_equal(baseline_states[index], candidate_states[index]):
            continue
        row = (index // (cols // 16)) * 16
        col = (index % (cols // 16)) * 16
        delta = (candidate[index] - baseline[index]).astype(np.float64).reshape(16, 16)
        left, right, a, b = operators(role["suh"], role["svh"], row, col)
        g = residual_form(residual, row, col, left, right)
        score = 2 * np.sum(g * delta) + np.sum((a @ delta) * (delta @ b))
        if score < -1e-12:
            selected_states[index] = candidate_states[index]
            selected[index] = candidate[index]
            br, bc = row // 128 * 128, col // 128 * 128
            residual[br:br + 128, bc:bc + 128] += left @ delta @ right
            accepted += 1
    selected_public = inverse_regularize(untile(selected, rows, cols), role["suh"], role["svh"])
    metrics = reconstruction_metrics(original, selected_public)
    return selected_states, selected, {"accepted_tiles": accepted, "metrics": metrics,
                                       "baseline_metrics": baseline_metrics,
                                       "normalized_mse": float(np.mean((selected - role["tiles"]) ** 2))}


def select_paths(role: dict, short_states: np.ndarray, full_states: np.ndarray, rate_n: int) -> tuple[dict, np.ndarray]:
    forward_states, forward, forward_info = select_direction(role, short_states, full_states, rate_n)
    reverse_states, reverse, reverse_info = select_direction(role, full_states, short_states, rate_n)
    short_metrics = forward_info["baseline_metrics"]
    full_metrics = reverse_info["baseline_metrics"]
    if forward_info["metrics"]["relative_mse"] <= reverse_info["metrics"]["relative_mse"]:
        direction, states, info = "short_to_full", forward_states, forward_info
    else:
        direction, states, info = "full_to_short", reverse_states, reverse_info
    selected_metrics = info["metrics"]
    if selected_metrics["relative_mse"] > min(short_metrics["relative_mse"], full_metrics["relative_mse"]) + 1e-7:
        raise AssertionError("path selection increased original-domain error")
    result = {
        "role": role["role"],
        "shortened_relative_mse": short_metrics["relative_mse"],
        "full_pin_relative_mse": full_metrics["relative_mse"],
        "selected_relative_mse": selected_metrics["relative_mse"],
        "selected_reduction_vs_shortened": 1 - selected_metrics["relative_mse"] / short_metrics["relative_mse"],
        "selected_reduction_vs_full_pin": 1 - selected_metrics["relative_mse"] / full_metrics["relative_mse"],
        "shortened_cosine": short_metrics["cosine"],
        "full_pin_cosine": full_metrics["cosine"],
        "selected_cosine": selected_metrics["cosine"],
        "shortened_normalized_mse": float(np.mean((decode_states(short_states, rate_n) - role["tiles"]) ** 2)),
        "full_normalized_mse": float(np.mean((decode_states(full_states, rate_n) - role["tiles"]) ** 2)),
        "selected_normalized_mse": info["normalized_mse"],
        "selected_direction": direction,
        "accepted_short_to_full": forward_info["accepted_tiles"],
        "accepted_full_to_short": reverse_info["accepted_tiles"],
        "cached_pair1_relative_mse": role["pair1_relative_mse"],
    }
    return result, states


def main() -> None:
    parser = argparse.ArgumentParser(description="Bidirectional original-domain selection between shortened and full PAIR1 paths")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--roles", default="gate,up,down")
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    roles = set(args.roles.split(","))
    if not indices or not roles.issubset({"gate", "up", "down"}) or args.workers <= 0:
        parser.error("invalid indices, roles or workers")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    short_encoder = TileEncoder(args.workers, "cpu")
    permutation = tensor_core_perm()
    results = []
    artifacts = {}
    for index in indices:
        for role in load_expert(args.model, offset, cache, index, args.rate_n, True):
            if role["role"] not in roles:
                continue
            role_started = time.monotonic()
            short_packed, _ = short_encoder.encode(role["tiles"], args.rate_n, reconstruct=False)
            short_states = tile_codewords(short_packed, args.rate_n)
            full_states = encode(role["tiles"][:, permutation], args.rate_n, 64, args.workers)
            row, selected_states = select_paths(role, short_states, full_states, args.rate_n)
            row.update({"index": index, "layer": index // 384, "expert": index % 384,
                        "elapsed_seconds": time.monotonic() - role_started})
            results.append(row)
            artifacts[f"{index}_{role['role']}"] = selected_states
            print(json.dumps(row), flush=True)
    output = {
        "method": "bidirectional greedy original-domain selection between shortened and full closing-state PAIR1 paths",
        "indices": indices,
        "roles": sorted(roles),
        "rate_n": args.rate_n,
        "activation_calibration": False,
        "routing_calibration": False,
        "additional_bits": 0,
        "decoder_changed": False,
        "results": results,
        "mean_reduction_vs_shortened": float(np.mean([r["selected_reduction_vs_shortened"] for r in results])),
        "mean_reduction_vs_full_pin": float(np.mean([r["selected_reduction_vs_full_pin"] for r in results])),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Selection is greedy over two complete paths per tile, not a proof of global original-domain optimality."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **artifacts)
    print(json.dumps({k: v for k, v in output.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
