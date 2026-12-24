#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from path_select_fast import select_direction, select_paths
from sparse_residual_v2_path_codec import decode_stream, serialize_stream
from sparse_residual_v2_variable_rate import all_exact_option_deltas, optimize_selection
from stq import tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder

SELECTED_INDICES = (12051, 8298)
ROLE_NAMES = ("gate", "up", "down")


def absolute_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    return float(np.mean((reconstructed.astype(np.float64) - original.astype(np.float64)) ** 2))


def evaluate_role(role: dict, index: int, rates: np.ndarray, workers: int,
                  v2_record: dict | None, path_artifact: Path | None) -> dict:
    started = time.monotonic()
    original = role["original"]
    rows, cols = original.shape
    tile_count = len(role["tiles"])
    permutation = tensor_core_perm()
    permuted = role["tiles"][:, permutation]
    short_encoder = TileEncoder(workers, "cpu")
    state_options = []
    tile_options = []
    path_results = []
    baseline_states = None
    baseline_tiles = None
    baseline_result = None
    for rate in rates:
        rate_started = time.monotonic()
        full_states = encode(permuted, int(rate), 64, workers)
        short_packed, _ = short_encoder.encode(role["tiles"], int(rate), reconstruct=False)
        short_states = tile_codewords(short_packed, int(rate))
        state_options.append(np.stack((full_states, short_states)))
        full_tiles = decode_states(full_states, int(rate))
        short_tiles = decode_states(short_states, int(rate))
        tile_options.append(np.stack((full_tiles, short_tiles)))
        if rate == 28:
            baseline_result, baseline_states = select_paths(role, short_states, full_states, int(rate))
            baseline_tiles = decode_states(baseline_states, int(rate))
            if path_artifact is not None:
                saved = np.load(path_artifact)[f"{index}_{role['role']}"]
                np.testing.assert_array_equal(saved, baseline_states)
            path_results.append({
                "rate_n": int(rate),
                "direction": baseline_result["selected_direction"],
                "shortened_relative_mse": baseline_result["shortened_relative_mse"],
                "shortened_cosine": baseline_result["shortened_cosine"],
                "full_pin_relative_mse": baseline_result["full_pin_relative_mse"],
                "full_pin_cosine": baseline_result["full_pin_cosine"],
                "selected_relative_mse": baseline_result["selected_relative_mse"],
                "selected_cosine": baseline_result["selected_cosine"],
                "selected_reduction_vs_full_pin": baseline_result["selected_reduction_vs_full_pin"],
                "accepted_short_to_full": baseline_result["accepted_short_to_full"],
                "accepted_full_to_short": baseline_result["accepted_full_to_short"],
                "elapsed_seconds": time.monotonic() - rate_started,
            })
        else:
            selected_states, selected_tiles, info = select_direction(role, full_states, short_states, int(rate))
            path_results.append({
                "rate_n": int(rate),
                "direction": "full_to_short",
                "full_pin_relative_mse": info["baseline_metrics"]["relative_mse"],
                "full_pin_cosine": info["baseline_metrics"]["cosine"],
                "selected_relative_mse": info["metrics"]["relative_mse"],
                "selected_cosine": info["metrics"]["cosine"],
                "selected_reduction_vs_full_pin": 1 - info["metrics"]["relative_mse"] /
                                                   info["baseline_metrics"]["relative_mse"],
                "accepted_full_to_short": info["accepted_tiles"],
                "elapsed_seconds": time.monotonic() - rate_started,
            })
    state_options = np.asarray(state_options)
    tile_options = np.asarray(tile_options)
    tile_indices = np.arange(tile_count)

    def score(current_tiles: np.ndarray, current_public: np.ndarray):
        residual = current_public.astype(np.float64) - original.astype(np.float64)
        full_deltas = all_exact_option_deltas(residual, role["suh"], role["svh"], current_tiles, tile_options[:, 0])
        short_deltas = all_exact_option_deltas(residual, role["suh"], role["svh"], current_tiles, tile_options[:, 1])
        use_short = short_deltas < full_deltas
        return np.where(use_short, short_deltas, full_deltas), use_short

    def reconstruct(selection: np.ndarray, use_short: np.ndarray):
        paths = use_short[tile_indices, selection].astype(np.int64)
        states = state_options[selection, paths, tile_indices]
        tiles = tile_options[selection, paths, tile_indices]
        public = inverse_regularize(untile(tiles, rows, cols), role["suh"], role["svh"])
        metrics = reconstruction_metrics(original, public)
        return states, tiles, public, metrics

    full28 = int(np.flatnonzero(rates == 28)[0])
    full28_tiles = tile_options[full28, 0]
    full28_public = inverse_regularize(untile(full28_tiles, rows, cols), role["suh"], role["svh"])
    full_deltas = all_exact_option_deltas(full28_public.astype(np.float64) - original.astype(np.float64),
                                          role["suh"], role["svh"], full28_tiles, tile_options[:, 0])
    selection, _, rate_info = optimize_selection(full_deltas, rates)
    use_short = np.zeros((tile_count, len(rates)), dtype=bool)
    states, tiles, candidate_public, candidate_metrics = reconstruct(selection, use_short)
    v2_refinement_results = []
    for iteration in range(2):
        current_deltas = all_exact_option_deltas(candidate_public.astype(np.float64) - original.astype(np.float64),
                                                 role["suh"], role["svh"], tiles, tile_options[:, 0])
        new_selection, _, new_info = optimize_selection(current_deltas, rates)
        new_states, new_tiles, new_public, new_metrics = reconstruct(new_selection, use_short)
        v2_refinement_results.append({"iteration": iteration + 1, "relative_mse": new_metrics["relative_mse"],
                                      "cosine": new_metrics["cosine"], "slack_bytes": new_info["slack_bytes"]})
        if new_metrics["relative_mse"] >= candidate_metrics["relative_mse"]:
            break
        selection, rate_info = new_selection, new_info
        states, tiles, candidate_public, candidate_metrics = new_states, new_tiles, new_public, new_metrics
    v2_stream = serialize_stream(states, selection, rates, role["suh"], role["svh"])
    v2_decoded = decode_stream(v2_stream, rates, rows, cols)
    np.testing.assert_array_equal(v2_decoded["states"], states)
    np.testing.assert_array_equal(v2_decoded["tiles"], tiles)
    np.testing.assert_array_equal(v2_decoded["public"], candidate_public)
    candidate_metrics = reconstruction_metrics(original, v2_decoded["public"])
    v2_reproduction_relative_mse = candidate_metrics["relative_mse"]
    v2_reproduction_cosine = candidate_metrics["cosine"]
    plain_n28_bytes = tile_count * 56 + role["suh"].nbytes + role["svh"].nbytes
    v2_reproduction_bytes = len(v2_stream)
    if v2_record is None:
        v2_record = {
            "candidate_relative_mse": v2_reproduction_relative_mse,
            "candidate_mse": absolute_mse(original, v2_decoded["public"]),
            "candidate_cosine": v2_reproduction_cosine,
            "candidate_effective_bpw": 8.0 * v2_reproduction_bytes / original.size,
            "candidate_bytes": v2_reproduction_bytes,
        }
    v2_start = (selection.copy(), rate_info, states, tiles, candidate_public, candidate_metrics)

    deltas, use_short = score(tiles, candidate_public)
    selection, _, rate_info = optimize_selection(deltas, rates)
    states, tiles, candidate_public, candidate_metrics = reconstruct(selection, use_short)
    if candidate_metrics["relative_mse"] > v2_reproduction_relative_mse:
        selection, rate_info, states, tiles, candidate_public, candidate_metrics = v2_start
        accepted_use_short = np.zeros((tile_count, len(rates)), dtype=bool)
    else:
        accepted_use_short = use_short.copy()
    refinement_results = []
    for iteration in range(2):
        deltas, use_short = score(tiles, candidate_public)
        new_selection, _, new_info = optimize_selection(deltas, rates)
        new_states, new_tiles, new_public, new_metrics = reconstruct(new_selection, use_short)
        refinement_results.append({"iteration": iteration + 1, "relative_mse": new_metrics["relative_mse"],
                                   "cosine": new_metrics["cosine"], "slack_bytes": new_info["slack_bytes"]})
        if new_metrics["relative_mse"] >= candidate_metrics["relative_mse"]:
            break
        selection, rate_info = new_selection, new_info
        states, tiles, candidate_public, candidate_metrics = new_states, new_tiles, new_public, new_metrics
        accepted_use_short = use_short.copy()
    stream = serialize_stream(states, selection, rates, role["suh"], role["svh"])
    decoded = decode_stream(stream, rates, rows, cols)
    np.testing.assert_array_equal(decoded["selection"], selection)
    np.testing.assert_array_equal(decoded["states"], states)
    np.testing.assert_array_equal(decoded["tiles"], tiles)
    np.testing.assert_array_equal(decoded["public"], candidate_public)
    candidate_metrics = reconstruction_metrics(original, decoded["public"])
    baseline_bytes = plain_n28_bytes
    candidate_bytes = len(stream)
    final_short = accepted_use_short[tile_indices, selection]
    path_counts = {str(int(rate)): int(np.sum(final_short[selection == option]))
                   for option, rate in enumerate(rates)}
    result = {
        "index": index,
        "layer": index // 384,
        "expert": index % 384,
        "role": role["role"],
        "rates": rates.tolist(),
        "total_tiles": tile_count,
        "strongest_v2_relative_mse": v2_record["candidate_relative_mse"],
        "strongest_v2_mse": v2_record["candidate_mse"],
        "strongest_v2_cosine": v2_record["candidate_cosine"],
        "strongest_v2_effective_bpw": v2_record["candidate_effective_bpw"],
        "strongest_v2_bytes": v2_record["candidate_bytes"],
        "v2_reproduction_relative_mse": v2_reproduction_relative_mse,
        "v2_reproduction_cosine": v2_reproduction_cosine,
        "v2_refinement_results": v2_refinement_results,
        "v2_reproduction_bytes": v2_reproduction_bytes,
        "v2_reproduction_effective_bpw": 8.0 * v2_reproduction_bytes / original.size,
        "v2_map_bytes": v2_decoded["map_bytes"],
        "v2_trellis_bytes": v2_decoded["trellis_bytes"],
        "v2_scale_bytes": v2_decoded["scale_bytes"],
        "v2_roundtrip": {
            "states_exact": True,
            "rate_map_exact": True,
            "tiles_exact": True,
            "public_weights_exact": True,
            "stream_sha256": hashlib.sha256(v2_stream).hexdigest(),
            "decoded_stream_bytes": v2_reproduction_bytes,
        },
        "baseline_bidirectional_n28_relative_mse": baseline_result["selected_relative_mse"],
        "baseline_bidirectional_n28_cosine": baseline_result["selected_cosine"],
        "candidate_relative_mse": candidate_metrics["relative_mse"],
        "candidate_mse": absolute_mse(original, decoded["public"]),
        "candidate_cosine": candidate_metrics["cosine"],
        "baseline_bytes": baseline_bytes,
        "candidate_bytes": candidate_bytes,
        "candidate_effective_bpw": 8.0 * candidate_bytes / original.size,
        "within_plain_n28_budget": candidate_bytes <= baseline_bytes,
        "beats_v2_at_equal_or_lower_rate": bool(candidate_bytes <= v2_record["candidate_bytes"] and
                                               candidate_metrics["relative_mse"] < v2_record["candidate_relative_mse"]),
        "improves_v2_within_plain_n28_budget": bool(
            candidate_bytes <= baseline_bytes and candidate_metrics["relative_mse"] < v2_record["candidate_relative_mse"]),
        "beats_bidirectional_n28_at_equal_or_lower_rate": bool(
            candidate_bytes <= baseline_bytes and
            candidate_metrics["relative_mse"] < baseline_result["selected_relative_mse"]),
        "reduction_vs_v2": 1 - candidate_metrics["relative_mse"] / v2_record["candidate_relative_mse"],
        "reduction_vs_bidirectional_n28": 1 - candidate_metrics["relative_mse"] /
                                           baseline_result["selected_relative_mse"],
        "map_bytes": decoded["map_bytes"],
        "trellis_bytes": decoded["trellis_bytes"],
        "scale_bytes": decoded["scale_bytes"],
        "selection_metadata_bytes": 0,
        "new_shared_table_bytes": 0,
        "slack_bytes": baseline_bytes - candidate_bytes,
        "rate_counts": {str(int(rate)): int(np.sum(selection == option)) for option, rate in enumerate(rates)},
        "short_path_counts_by_rate": path_counts,
        "path_selection_results": path_results,
        "refinement_results": refinement_results,
        "roundtrip": {
            "states_exact": True,
            "rate_map_exact": True,
            "tiles_exact": True,
            "public_weights_exact": True,
            "stream_sha256": hashlib.sha256(stream).hexdigest(),
            "decoded_stream_bytes": len(stream),
        },
        "elapsed_seconds": time.monotonic() - started,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Bidirectional path selection combined with variable-rate PAIR1 and real stream decoding")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--roles", default="gate,up,down")
    parser.add_argument("--rates", default="24,26,28,30,32")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--v2-summary", type=Path, default=Path("results/sparse-residual-v2-summary.json"))
    parser.add_argument("--allow-held-out", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    roles = tuple(role for role in ROLE_NAMES if role in args.roles.split(","))
    rates = np.asarray([int(value) for value in args.rates.split(",")], dtype=np.int64)
    allowed_indices = SELECTED_INDICES + ((1001, 7003) if args.allow_held_out else ())
    if (not indices or any(index not in allowed_indices for index in indices) or not roles or args.workers <= 0
            or 28 not in rates or np.any(rates < 24) or np.any(rates > 64) or np.any(rates % 2)
            or np.any(np.diff(rates) <= 0)):
        parser.error("invalid indices, roles, rates, or workers")
    v2 = json.loads(args.v2_summary.read_text())
    v2_records = {(expert["index"], role["role"]): role
                  for expert in v2["experts"] for role in expert["roles"]}
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    results = []
    started = time.monotonic()
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            if role["role"] not in roles:
                continue
            artifact = Path(f"results/path-select-n28-{index}-{role['role']}.npz")
            row = evaluate_role(role, index, rates, args.workers, v2_records.get((index, role["role"])),
                                artifact if artifact.exists() else None)
            results.append(row)
            print(json.dumps(row), flush=True)
    output = {
        "method": "Bidirectional original-domain path selection combined with exact-scored variable-rate PAIR1",
        "indices": indices,
        "held_out_mode": args.allow_held_out,
        "roles": list(roles),
        "rates": rates.tolist(),
        "complete_matrices": True,
        "activation_calibration": False,
        "text_calibration": False,
        "routing_calibration": False,
        "hessian_calibration": False,
        "backend": "cpu",
        "strongest_verified_baseline": "v2 variable-rate full-pass PAIR1 results/sparse-residual-v2-summary.json",
        "path_screen": "Bidirectional at n=28; exact greedy full-to-short at each other rate",
        "path_metadata": "No path bitmap: each selected path is embodied directly in the tile's packed PAIR1 codewords",
        "stream_format": "Self-delimiting raw-histogram rANS rate map, packed variable-rate states, FP16 suh/svh; fixed shared rate alphabet and existing PAIR1 tables",
        "any_v2_win": any(row["beats_v2_at_equal_or_lower_rate"] for row in results),
        "all_v2_wins": all(row["beats_v2_at_equal_or_lower_rate"] for row in results),
        "results": results,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Two experts only; no downstream quality or full-model claim.",
            "Greedy path choice and rate allocation are not jointly optimal.",
            "Full-to-short selection at non-n28 rates is one direction; bidirectional selection there may leave additional gain.",
            "The research stream decoder is not integrated into a production engine or model pack.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
