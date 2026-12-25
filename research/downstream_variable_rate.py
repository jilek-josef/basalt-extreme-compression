#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from alternative_codec_v2_combined_codec import decode_custom_stream
from datafree_proxy_ablation import (RATES, all_weighted_deltas, build_weighted_cache, normalized_mean_square,
                                     serialize_with_scale_payload, weighted_direction)
from fp4_entropy import model_header
from full_pin_fast import decode_states
from sparse_residual_v2_fullpin_cuda import encode as encode_full_cuda
from sparse_residual_v2_variable_rate import encode_rate_map, optimize_selection
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder

ROOT = Path(__file__).resolve().parents[1]


def weighted_sse(candidate: dict, original: np.ndarray, row_weights: np.ndarray | None) -> float:
    delta = candidate["public"].astype(np.float64) - original.astype(np.float64)
    if row_weights is not None:
        delta *= np.sqrt(row_weights)[:, None]
    return float(np.sum(delta * delta))


def make_candidate(original: np.ndarray, states: np.ndarray, selection: np.ndarray, scale_payload: bytes,
                   codebooks: np.ndarray, row_weights: np.ndarray | None, byte_cap: int,
                   rates: np.ndarray = RATES) -> dict:
    flags = np.zeros(len(selection), dtype=np.int64)
    stream = serialize_with_scale_payload(states, selection, flags, rates, scale_payload)
    if len(stream) > byte_cap:
        raise ValueError("candidate exceeded its baseline byte cap")
    decoded = decode_custom_stream(stream, rates, original.shape[0], original.shape[1], codebooks)
    np.testing.assert_array_equal(decoded["states"], states)
    np.testing.assert_array_equal(decoded["selection"], selection)
    np.testing.assert_array_equal(decoded["custom"], flags)
    candidate = {"states": decoded["states"], "tiles": decoded["tiles"], "public": decoded["public"],
                 "selection": decoded["selection"], "stream": stream}
    candidate["metrics"] = reconstruction_metrics(original, candidate["public"])
    candidate["weighted_sse"] = weighted_sse(candidate, original, row_weights)
    return candidate


def summary(candidate: dict) -> dict:
    return {"bytes": len(candidate["stream"]), "sha256": hashlib.sha256(candidate["stream"]).hexdigest(),
            **candidate["metrics"], "weighted_sse": candidate["weighted_sse"]}


def encode_role(role: dict, baseline_stream: bytes, down_original: np.ndarray, codebooks: np.ndarray,
                short_encoder: TileEncoder, joint_iterations: int, block_workers: int, lean: bool = False,
                rates: np.ndarray = RATES) -> dict:
    original = role["original"]
    rows, cols = original.shape
    baseline = decode_custom_stream(baseline_stream, rates, rows, cols, codebooks)
    np.testing.assert_array_equal(baseline["suh"], role["suh"])
    np.testing.assert_array_equal(baseline["svh"], role["svh"])
    if np.any(baseline["custom"]):
        raise ValueError("joint screen requires fixed full/short baseline streams")
    scale_bytes = int.from_bytes(baseline_stream[:4], "little")
    scale_payload = baseline_stream[-scale_bytes:]
    row_weights = normalized_mean_square(down_original, axis=0) if role["role"] in ("gate", "up") else None
    baseline_candidate = {"states": baseline["states"], "tiles": baseline["tiles"], "public": baseline["public"],
                          "selection": baseline["selection"], "stream": baseline_stream}
    baseline_candidate["metrics"] = reconstruction_metrics(original, baseline["public"])
    baseline_candidate["weighted_sse"] = weighted_sse(baseline_candidate, original, row_weights)
    cache = build_weighted_cache(role["suh"], role["svh"], rows, cols, row_weights, None, workers=4)
    full_states, short_states, full_tiles, short_tiles = [], [], [], []
    search_pool = ThreadPoolExecutor(max_workers=2)
    permuted = role["tiles"][:, tensor_core_perm()]
    for rate in rates:
        full_future = search_pool.submit(encode_full_cuda, permuted, int(rate), 64, 1)
        short_packed, _ = short_encoder.encode(role["tiles"], int(rate), reconstruct=False)
        full = full_future.result()
        short = tile_codewords(short_packed, int(rate))
        full_states.append(full)
        short_states.append(short)
        full_tiles.append(decode_states(full, int(rate)))
        short_tiles.append(decode_states(short, int(rate)))
    search_pool.shutdown()
    full_states = np.asarray(full_states)
    short_states = np.asarray(short_states)
    tile_options = np.asarray([np.stack(pair) for pair in zip(full_tiles, short_tiles)])
    full_tiles = tile_options[:, 0]
    short_tiles = tile_options[:, 1]
    tile_indices = np.arange(len(baseline["selection"]))
    selection = baseline["selection"]
    full_selected = full_states[selection, tile_indices]
    short_selected = short_states[selection, tile_indices]
    full_selected_tiles = full_tiles[selection, tile_indices]
    short_selected_tiles = short_tiles[selection, tile_indices]
    candidates = {"baseline": baseline_candidate}
    directions = (("fixed_forward", True),) if lean else (("fixed_forward", True), ("fixed_reverse", False))
    for name, start_full in directions:
        refined = weighted_direction(original, full_selected, short_selected, full_selected_tiles, short_selected_tiles,
                                     selection, role["suh"], role["svh"], cache, start_full,
                                     row_weights, None, block_workers)
        candidate = make_candidate(original, refined["states"], selection, scale_payload, codebooks,
                                   row_weights, len(baseline_stream), rates=rates)
        candidate["accepted_tiles"] = refined["accepted"]
        candidates[name] = candidate
    alternatives = tile_options.reshape(len(rates) * 2, len(selection), 256)
    flags = np.zeros(len(selection), dtype=np.int64)
    budget = len(baseline_stream) - 4 - len(scale_payload) - len(encode_rate_map(flags, 2))

    def allocate(start: dict, objective_cache: list[dict], objective_weights: np.ndarray | None) -> tuple[dict, list[dict]]:
        current = start
        history = []
        for iteration in range(joint_iterations):
            residual = current["public"].astype(np.float64) - original.astype(np.float64)
            deltas = all_weighted_deltas(residual, current["tiles"], alternatives, objective_cache, objective_weights)
            deltas = deltas.reshape(len(selection), len(rates), 2)
            paths = np.argmin(deltas, axis=2)
            best_deltas = np.min(deltas, axis=2)
            new_selection, _, rate_info = optimize_selection(best_deltas, rates, budget)
            if new_selection.shape != selection.shape or paths.shape != (len(selection), len(rates)):
                raise ValueError(f"invalid allocation shapes: selection={new_selection.shape}, paths={paths.shape}")
            selected_paths = paths[tile_indices, new_selection]
            if full_states.shape != (len(rates), len(selection), 128):
                raise ValueError(f"invalid full-state option shape: {full_states.shape}")
            new_states = full_states[new_selection, tile_indices]
            short_option = selected_paths == 1
            new_states[short_option] = short_states[new_selection[short_option], tile_indices[short_option]]
            proposed = make_candidate(original, new_states, new_selection, scale_payload, codebooks,
                                      row_weights, len(baseline_stream), rates=rates)
            objective_sse = weighted_sse(proposed, original, objective_weights)
            history.append({"iteration": iteration + 1, "objective_sse": objective_sse,
                            "weighted_sse": proposed["weighted_sse"],
                            **proposed["metrics"], "bytes": len(proposed["stream"]),
                            "rate_counts": rate_info["rate_counts"],
                            "slack_bytes": len(baseline_stream) - len(proposed["stream"]),
                            "changed_rates": int(np.count_nonzero(new_selection != current["selection"]))})
            if objective_sse >= weighted_sse(current, original, objective_weights) - 1e-9:
                break
            current = proposed
        return current, history

    initial_joint = joint = history = None
    if not lean:
        initial_joint = min(candidates.values(), key=lambda candidate: candidate["weighted_sse"])
        joint, history = allocate(initial_joint, cache, row_weights)
        candidates["joint"] = joint
    original_cache = (cache if row_weights is None else
                      build_weighted_cache(role["suh"], role["svh"], rows, cols, None, None, workers=4))
    identity_refined = weighted_direction(original, full_selected, short_selected, full_selected_tiles, short_selected_tiles,
                                          selection, role["suh"], role["svh"], original_cache, True,
                                          None, None, block_workers)
    identity_candidate = make_candidate(original, identity_refined["states"], selection, scale_payload,
                                        codebooks, row_weights, len(baseline_stream), rates=rates)
    identity_candidate["accepted_tiles"] = identity_refined["accepted"]
    candidates["identity_forward"] = identity_candidate
    start_names = (["fixed_forward"] if lean else
                   ["baseline", "fixed_forward"] + (["identity_forward"] if row_weights is not None else []))
    mse_trials = {}
    for start_name in start_names:
        trial, trial_history = allocate(candidates[start_name], original_cache, None)
        mse_trials[start_name] = {"candidate": trial, "history": trial_history}
    initial_mse_name = min(mse_trials, key=lambda name: mse_trials[name]["candidate"]["metrics"]["relative_mse"])
    joint_mse = mse_trials[initial_mse_name]["candidate"]
    mse_history = mse_trials[initial_mse_name]["history"]
    candidates["joint_mse"] = joint_mse
    if not lean:
        if np.array_equal(joint_mse["selection"], selection):
            candidates["joint_mse_downstream"] = candidates["fixed_forward"]
        else:
            selected = joint_mse["selection"]
            refined = weighted_direction(original, full_states[selected, tile_indices], short_states[selected, tile_indices],
                                         full_tiles[selected, tile_indices], short_tiles[selected, tile_indices],
                                         selected, role["suh"], role["svh"], cache, True,
                                         row_weights, None, block_workers)
            candidates["joint_mse_downstream"] = make_candidate(original, refined["states"], selected, scale_payload,
                                                                  codebooks, row_weights, len(baseline_stream), rates=rates)
    if np.array_equal(joint_mse["selection"], selection):
        candidates["joint_mse_identity"] = candidates["identity_forward"]
    else:
        selected = joint_mse["selection"]
        refined = weighted_direction(original, full_states[selected, tile_indices], short_states[selected, tile_indices],
                                     full_tiles[selected, tile_indices], short_tiles[selected, tile_indices],
                                     selected, role["suh"], role["svh"], original_cache, True,
                                     None, None, block_workers)
        candidates["joint_mse_identity"] = make_candidate(original, refined["states"], selected, scale_payload,
                                                            codebooks, row_weights, len(baseline_stream), rates=rates)
    best = min(candidates.values(), key=lambda candidate: candidate["metrics"]["relative_mse"])
    return {
        "role": role["role"], "energy": float(np.sum(original.astype(np.float64) ** 2)),
        "tile_count": len(selection), "baseline_bytes": len(baseline_stream),
        "baseline_sha256": hashlib.sha256(baseline_stream).hexdigest(),
        "baseline_rate_counts": {str(int(rate)): int(np.sum(selection == i)) for i, rate in enumerate(rates)},
        "fixed_forward_accepted_tiles": candidates["fixed_forward"]["accepted_tiles"],
        "fixed_reverse_accepted_tiles": candidates.get("fixed_reverse", {}).get("accepted_tiles"),
        "identity_forward_accepted_tiles": candidates["identity_forward"]["accepted_tiles"],
        "joint_start": next((name for name, candidate in candidates.items() if candidate is initial_joint), None),
        "joint_history": history, "joint_rate_counts": ({
            str(int(rate)): int(np.sum(joint["selection"] == i)) for i, rate in enumerate(rates)}
            if joint is not None else None),
        "joint_mse_start": initial_mse_name,
        "joint_mse_trials": {name: {**summary(trial["candidate"]), "history": trial["history"]}
                             for name, trial in mse_trials.items()},
        "joint_mse_history": mse_history, "joint_mse_rate_counts": {
            str(int(rate)): int(np.sum(joint_mse["selection"] == i)) for i, rate in enumerate(rates)},
        "candidates": {name: summary(candidate) for name, candidate in candidates.items()},
        "best_candidate": next(name for name, candidate in candidates.items() if candidate is best),
        "best_stream": best["stream"],
    }


def aggregate(rows: list[dict]) -> dict:
    names = list(rows[0]["candidates"])
    output = {}
    for name in names:
        baseline_energy = sum(row["energy"] for row in rows)
        mse = sum(row["candidates"][name]["relative_mse"] * row["energy"] for row in rows) / baseline_energy
        output[name] = {
            "relative_mse": mse,
            "mean_role_cosine": float(np.mean([row["candidates"][name]["cosine"] for row in rows])),
            "bytes": sum(row["candidates"][name]["bytes"] for row in rows),
        }
    output["best_of_candidates"] = {
        "relative_mse": sum(row["candidates"][row["best_candidate"]]["relative_mse"] * row["energy"] for row in rows) /
                        sum(row["energy"] for row in rows),
        "mean_role_cosine": float(np.mean([row["candidates"][row["best_candidate"]]["cosine"] for row in rows])),
        "bytes": sum(row["candidates"][row["best_candidate"]]["bytes"] for row in rows),
    }
    baseline_mse = output["baseline"]["relative_mse"]
    for metrics in output.values():
        metrics["relative_mse_change_percent"] = 100 * (metrics["relative_mse"] / baseline_mse - 1)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only joint downstream and variable-rate PAIR1 screen")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298])
    parser.add_argument("--roles", choices=("gate", "up", "down"), nargs="+", default=["gate", "up", "down"])
    parser.add_argument("--rates", type=int, nargs="+", default=RATES.tolist())
    parser.add_argument("--joint-iterations", type=int, default=3)
    parser.add_argument("--lean-mse", action="store_true")
    parser.add_argument("--block-workers", type=int, default=8)
    parser.add_argument("--baseline-template", default="alternative-codec-v2-combined-fixed-full-{index}-{role}-fixed.bin")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "downstream-variable-rate-screen.json")
    args = parser.parse_args()
    if args.joint_iterations < 0 or args.block_workers < 1:
        parser.error("invalid iteration or worker setting")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rates = np.asarray(args.rates, dtype=np.int64)
    if len(rates) < 2 or np.any(rates < 24) or np.any(rates > 64) or np.any(rates % 2) or not np.all(np.diff(rates) > 0):
        parser.error("rates must be strictly increasing even values in 24..64")
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2") for rate in rates])
    short_encoder = TileEncoder(1, "cuda")
    document = {
        "method": ("Lean forward and original-MSE joint allocation with identity post-refinement" if args.lean_mse else
                   "Bidirectional downstream and identity refinement with multi-start exact-delta rate allocation"),
        "indices": args.indices, "rates": rates.tolist(), "joint_iterations": args.joint_iterations,
        "lean_mse": args.lean_mse,
        "weight_only": True, "activation_calibration": False, "router_calibration": False,
        "uniform_rule": True, "original_mse_best_of_mechanical_candidates": True,
        "byte_rule": "Each candidate must be no larger than its existing variable-rate baseline stream.",
        "results": [], "complete": False,
    }
    started = time.monotonic()
    for index in args.indices:
        loaded = load_expert(model, offset, cache_directory(28), index, 28, True)
        roles = {role["role"]: role for role in loaded}
        expert_row = {"index": index, "roles": []}
        for name in args.roles:
            role_started = time.monotonic()
            baseline_path = ROOT / "results" / args.baseline_template.format(index=index, role=name)
            row = encode_role(roles[name], baseline_path.read_bytes(), roles["down"]["original"], codebooks,
                              short_encoder, args.joint_iterations, args.block_workers, lean=args.lean_mse, rates=rates)
            best_stream = row.pop("best_stream")
            stream_name = f"{args.output.stem}-{index}-{name}-best.bin"
            (args.output.parent / stream_name).write_bytes(best_stream)
            row["best_stream_name"] = stream_name
            row["elapsed_seconds"] = time.monotonic() - role_started
            expert_row["roles"].append(row)
            document["elapsed_seconds"] = time.monotonic() - started
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(document, indent=2) + "\n")
            print(json.dumps({"index": index, "role": name, "best": row["best_candidate"],
                              "baseline_mse": row["candidates"]["baseline"]["relative_mse"],
                              "best_mse": row["candidates"][row["best_candidate"]]["relative_mse"],
                              "elapsed_seconds": row["elapsed_seconds"]}), flush=True)
        expert_row["aggregate"] = aggregate(expert_row["roles"])
        document["results"].append(expert_row)
        args.output.write_text(json.dumps(document, indent=2) + "\n")
    document["aggregate"] = aggregate([role for expert in document["results"] for role in expert["roles"]])
    document["complete"] = True
    document["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"complete": True, "aggregate": document["aggregate"],
                      "elapsed_seconds": document["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
