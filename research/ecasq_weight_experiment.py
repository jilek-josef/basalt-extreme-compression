#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from ecasq_weight_codec import (approximate_dp, decode_ecasq, encode_ecasq, exact_dp, expected_metrics, refine)
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from quad_codebook_screen import sample_coordinates
from sparse_residual_v2_variable_rate import decode_rate_map, exact_option_deltas, optimize_selection
from stq import tensor_core_perm
from stq_datafree import all_tiles, sample_tiles, splitmix

TARGET_BPW = 1.7600694444444445
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)


def region_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    original = np.asarray(original, dtype=np.float64).ravel()
    reconstructed = np.asarray(reconstructed, dtype=np.float64).ravel()
    delta = reconstructed - original
    return {"relative_mse": float(delta @ delta / (original @ original)),
            "cosine": float(original @ reconstructed / np.sqrt((original @ original) * (reconstructed @ reconstructed))),
            "sse": float(delta @ delta), "energy": float(original @ original)}


def public_for_tiles(role: dict, ids: np.ndarray, restored: np.ndarray) -> np.ndarray:
    rows, cols = role["original"].shape
    modified = role["tiles"].copy()
    modified[ids] = restored
    return inverse_regularize(untile(modified, rows, cols), role["suh"], role["svh"])


def baseline_regions(role: dict, ids: np.ndarray, workers: int) -> dict:
    rows, cols = role["original"].shape
    permutation = tensor_core_perm()
    original_tiles = all_tiles(role["original"])[ids]
    states = encode(role["tiles"][ids][:, permutation], 28, 64, workers)
    full_tiles = decode_states(states, 28)
    full_public = public_for_tiles(role, ids, full_tiles)
    full_region = all_tiles(full_public)[ids]
    alternatives = [full_tiles if rate == 28 else
                    decode_states(encode(role["tiles"][ids][:, permutation], int(rate), 64, workers), int(rate))
                    for rate in RATES]
    alternatives = np.asarray(alternatives)
    current_tiles = full_tiles
    current_public = full_public
    current_metrics = region_metrics(original_tiles, all_tiles(current_public)[ids])
    current_info = {"sample_bytes": len(ids) * 56, "map_bytes": 0}
    for iteration in range(3):
        residual = current_public.astype(np.float64) - role["original"].astype(np.float64)
        deltas = []
        for sample, tile_index in enumerate(ids):
            row = int((tile_index // (cols // 16)) * 16)
            col = int((tile_index % (cols // 16)) * 16)
            deltas.append(exact_option_deltas(residual, role["suh"], role["svh"], row, col,
                                              current_tiles[sample], alternatives[:, sample]))
        selection, map_data, rate_info = optimize_selection(np.asarray(deltas), RATES, len(ids) * 56)
        decoded_selection = decode_rate_map(map_data, len(ids), len(RATES))
        np.testing.assert_array_equal(selection, decoded_selection)
        selected_tiles = alternatives[selection, np.arange(len(ids))]
        selected_public = public_for_tiles(role, ids, selected_tiles)
        selected_metrics = region_metrics(original_tiles, all_tiles(selected_public)[ids])
        if selected_metrics["sse"] >= current_metrics["sse"] - 1e-15:
            break
        current_tiles, current_public, current_metrics = selected_tiles, selected_public, selected_metrics
        current_info = rate_info
    return {"full_pin": region_metrics(original_tiles, full_region),
            "variable_rate": {**current_metrics, "sample_bytes": current_info["sample_bytes"],
                              "map_bytes": current_info["map_bytes"], "rate_map_roundtrip_verified": True,
                              "sample_baseline_bytes": len(ids) * 56}}


def group_seed(index: int, group: int, config_tag: int) -> int:
    return splitmix(20261224 ^ splitmix(index * 1000003 + group * 97 + config_tag * 7919))


def solve_group(x: np.ndarray, group: int, index: int, config: dict, multipliers: np.ndarray) -> dict:
    p = np.linspace(x.min(), x.max(), config["candidates"]).astype(np.float16).astype(np.float64)
    p[0], p[-1] = x.min(), x.max()
    p = np.unique(p)
    candidates = []
    for multiplier in multipliers:
        q = approximate_dp(x, p, config["levels"], float(multiplier))
        expected = expected_metrics(x, q)
        expected_bpw = expected["entropy"] + 8 * (4 * len(q) + 4) / len(x)
        candidates.append({"multiplier": float(multiplier), "q": q, "expected": expected,
                           "expected_bpw": expected_bpw})
    feasible = [c for c in candidates if c["expected_bpw"] <= TARGET_BPW]
    if not feasible:
        chosen = min(candidates, key=lambda c: c["expected_bpw"])
    else:
        chosen = min(feasible, key=lambda c: c["expected"]["expected_mse"])
    if config["refinement_rounds"]:
        q = refine(x, p, chosen["q"], chosen["multiplier"], config["refinement_rounds"])
        expected = expected_metrics(x, q)
        chosen = {**chosen, "q": q, "expected": expected,
                  "expected_bpw": expected["entropy"] + 8 * (4 * len(q) + 4) / len(x)}
    encoded = encode_ecasq(x, chosen["q"], group_seed(index, group, config["tag"]))
    symbols, restored = decode_ecasq(encoded, len(x))
    if not np.array_equal(symbols, encoded["symbols"]) or not np.array_equal(restored, encoded["restored"]):
        raise AssertionError("ECASQ rANS round trip failed")
    return {"group": group, "weights": len(x), "levels": len(chosen["q"]),
            "multiplier": chosen["multiplier"], "expected_bpw": chosen["expected_bpw"],
            "actual_bpw": 8 * encoded["payload_bytes"] / len(x),
            "expected_mse_sum": encoded["expected"]["expected_mse"],
            "expected_entropy": encoded["expected"]["entropy"],
            "surrogate_entropy": encoded["expected"]["surrogate_entropy"],
            "actual_mse_sum": encoded["actual_mse"], "mean_bias": encoded["mean_bias"],
            "actual_dot": float(np.asarray(x, dtype=np.float64) @ restored),
            "actual_reconstruction_energy": float(restored @ restored),
            "payload_bytes": encoded["payload_bytes"], "roundtrip_verified": True}


def run_approximate(x: np.ndarray, index: int, config: dict, multipliers: np.ndarray) -> dict:
    groups = [solve_group(x[start:start + config["group_size"]], start // config["group_size"], index,
                          config, multipliers)
              for start in range(0, len(x), config["group_size"])]
    expected_sse = sum(g["expected_mse_sum"] for g in groups)
    actual_sse = sum(g["actual_mse_sum"] for g in groups)
    payload_bytes = sum(g["payload_bytes"] for g in groups) + 16
    result = {"config": {k: v for k, v in config.items() if k != "tag"},
              "expected_unbiased_relative_mse": expected_sse / float(x @ x),
              "actual_realization_relative_mse": actual_sse / float(x @ x),
              "actual_bpw_including_global_seed_frame": 8 * payload_bytes / len(x),
              "payload_bytes": payload_bytes, "groups": groups,
              "meets_target_bpw": 8 * payload_bytes / len(x) <= TARGET_BPW}
    result["cosine"] = float(sum(g["actual_dot"] for g in groups) /
                             np.sqrt(float(x @ x) * sum(g["actual_reconstruction_energy"] for g in groups)))
    return result


def exact_real_groups(x: np.ndarray, index: int, multipliers: np.ndarray) -> list[dict]:
    output = []
    group = np.sort(x[:256].astype(np.float64))
    for multiplier in multipliers:
        q = exact_dp(group, 4, float(multiplier))
        encoded = encode_ecasq(group, q, group_seed(index, 0, 991))
        symbols, restored = decode_ecasq(encoded, len(group))
        np.testing.assert_array_equal(symbols, encoded["symbols"])
        np.testing.assert_array_equal(restored, encoded["restored"])
        output.append({"index": index, "multiplier": float(multiplier), "levels": len(q),
                       "expected_entropy": encoded["expected"]["entropy"],
                       "expected_unbiased_relative_mse": encoded["expected"]["expected_mse"] / float(group @ group),
                       "actual_realization_relative_mse": encoded["actual_mse"] / float(group @ group),
                       "actual_bpw": 8 * encoded["payload_bytes"] / len(group),
                       "payload_bytes": encoded["payload_bytes"], "roundtrip_verified": True})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded exact and approximate ECASQ evaluation on native expert weights")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--sample-blocks", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    multipliers = np.logspace(-4, 0, 9)
    configurations = [
        {"group_size": 1024, "candidates": 64, "levels": 8, "refinement_rounds": 5, "tag": 101},
        {"group_size": 4096, "candidates": 128, "levels": 16, "refinement_rounds": 5, "tag": 202},
        {"group_size": 4096, "candidates": 128, "levels": 32, "refinement_rounds": 5, "tag": 303},
    ]
    output = {"paper": "Entropy-Constrained Adaptive Stochastic Quantization, arXiv:2608.18147v2",
              "paper_url": "https://arxiv.org/abs/2608.18147v2",
              "target_bpw": TARGET_BPW, "indices": [12051, 8298], "sample_128x128_blocks_per_expert": args.sample_blocks,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "end_to_end_calibration": False,
              "randomness": "PCG64 seeded deterministically from a fixed global constant, expert index, group index and configuration; no random draws or per-group seeds are transmitted. A 16-byte global algorithm/frame field is charged per expert.",
              "rate_accounting": "Actual static rANS payload, four-byte stream frame, FP16 dictionary values, uint16 rANS frequencies per level and global framing. Ideal entropy is never substituted for measured bytes.",
              "exact_dp_status": "Section 4 true expected-output-entropy Lagrangian DP; exhaustive-small-vector tests verify the recurrence. Real exact-DP groups use 256 weights and at most four levels.",
              "approx_dp_status": "Section 5 joint interval/bit-entropy surrogate DP, followed by Section 6 three-color refinement using true expected output entropy. These are not exact ECASQ solutions.",
              "experts": []}
    for index in (12051, 8298):
        role = load_expert(args.model, offset, cache_directory(28), index, 28, True)[0]
        rows, cols = role["original"].shape
        block_cols = cols // 128
        block_choices = np.linspace(0, (rows // 128) * block_cols - 1, args.sample_blocks, dtype=np.int64)
        ids_parts = []
        for block in block_choices:
            block_row = (int(block) // block_cols) * 128
            block_col = (int(block) % block_cols) * 128
            ids_parts.append(np.asarray([((block_row // 16 + tr) * (cols // 16) + block_col // 16 + tc)
                                         for tr in range(8) for tc in range(8)], dtype=np.int64))
        ids = np.concatenate(ids_parts)
        original_region = all_tiles(role["original"])[ids].ravel()
        baselines = baseline_regions(role, ids, args.workers)
        expert = {"index": index, "region_weights": len(original_region), "baselines": baselines,
                  "exact_dp": exact_real_groups(original_region, index, np.asarray([0.001, 0.03, 0.3])),
                  "approximate": []}
        for config in configurations:
            result = run_approximate(original_region, index, config, multipliers)
            expert["approximate"].append(result)
            print(json.dumps({"index": index, "approximate": result}), flush=True)
        expert["baselines"]["full_pin"]["cosine"] = baselines["full_pin"]["cosine"]
        output["experts"].append(expert)
        print(json.dumps({"index": index, "baselines": baselines, "exact_dp": expert["exact_dp"]}), flush=True)
    output["elapsed_seconds"] = time.monotonic() - started
    output["limitations"] = [
        "Bounded sampled original-weight regions only; no complete-matrix candidate result is claimed.",
        "Stochastic ECASQ is evaluated both by its expected unbiased MSE and by the single deterministic realization actually stored.",
        "The variable-rate baseline is rerun on the identical tile subset with its real rate map and up to two refinement rounds; full-matrix scores remain in sparse-residual-v2-summary.json.",
        "No official ECASQ repository was used; this is an independent NumPy implementation checked against the paper equations and exhaustive small solvers."
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
