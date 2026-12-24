#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from entropy_trellis_screen import (TARGET_BPW, decode_streams, encode, encode_streams, fit_context_models,
                                    original_metrics, penalty_table, sample)
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from full_pin_fast import decode_states, encode as full_pin_encode
from stq import tensor_core_perm
from stq_datafree import all_tiles

MODEL_INDICES = (0, 1, 2, 3, 17, 33)
TUNING_INDICES = (65, 129, 257, 513)
HELD_OUT = (12051, 8298)
SHARED_BYTES = 8 * 256 * 16 * 2
SHARED_BPW = 8 * SHARED_BYTES / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
SCALE_BPW = 8 * (6 * (5120 + 2304)) / EXPERT_WEIGHTS


def block_sample(role: dict, count: int) -> dict:
    rows, cols = role["original"].shape
    block_cols = cols // 128
    blocks = np.linspace(0, (rows // 128) * block_cols - 1, count, dtype=np.int64)
    ids = []
    for block in blocks:
        br = (int(block) // block_cols) * 128
        bc = (int(block) % block_cols) * 128
        ids.extend(((br // 16 + tr) * (cols // 16) + bc // 16 + tc)
                   for tr in range(8) for tc in range(8))
    ids = np.asarray(ids, dtype=np.int64)
    return {"tiles": role["tiles"][ids], "ids": ids,
            "original": all_tiles(role["original"])[ids].ravel()}


def block_metrics(role: dict, selected: dict, states: np.ndarray, rate_n: int) -> dict:
    rows, cols = role["original"].shape
    modified = role["tiles"].copy()
    modified[selected["ids"]] = decode_states(states, rate_n)
    public = inverse_regularize(untile(modified, rows, cols), role["suh"], role["svh"])
    reconstructed = all_tiles(public)[selected["ids"]].ravel().astype(np.float64)
    original = selected["original"].astype(np.float64)
    delta = reconstructed - original
    return {"relative_mse": float(delta @ delta / (original @ original)),
            "cosine": float(original @ reconstructed / np.sqrt((original @ original) * (reconstructed @ reconstructed))),
            "normalized_mse": float(np.mean((decode_states(states, rate_n) - selected["tiles"]) ** 2))}


def coded_rate(states: np.ndarray, models: list, rate_n: int, shift: int) -> tuple[dict, np.ndarray]:
    streams, initial, payload_bytes = encode_streams(states, models, rate_n, shift)
    restored = decode_streams(streams, models, len(states), rate_n, shift, initial)
    if not np.array_equal(states, restored):
        raise AssertionError("sequential conditional-rANS state recovery failed")
    coded_bits = 8 * payload_bytes / len(states)
    return {"payload_bytes": payload_bytes, "coded_bits_per_tile": coded_bits,
            "effective_bpw": coded_bits / 256 + SCALE_BPW + SHARED_BPW,
            "raw_initial_bytes": len(initial), "stream_header_bytes": 4 * 127,
            "shared_frequency_bytes": SHARED_BYTES, "sequential_decode_verified": True}, restored


def concatenate_tiles(records: list[dict]) -> np.ndarray:
    return np.concatenate([record["selected"]["tiles"] for record in records])[:, tensor_core_perm()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Higher-rate entropy-priced PAIR1 with disjoint model/tuning/held-out experts")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rates", type=int, nargs="+", default=[30, 32])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32])
    parser.add_argument("--context-shifts", type=int, nargs="+", default=[8, 0])
    parser.add_argument("--train-tiles", type=int, default=64)
    parser.add_argument("--evaluation-blocks", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(rate not in (30, 32) for rate in args.rates) or any(value < 0 for value in args.lambdas):
        parser.error("this driver evaluates n=30/32 with nonnegative lambdas")
    if any(shift not in (0, 8) for shift in args.context_shifts):
        parser.error("context shifts must be zero or eight")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    model_roles = [role for index in MODEL_INDICES for role in load_expert(args.model, offset, cache, index, 28, True)]
    tuning_roles = [role for index in TUNING_INDICES for role in load_expert(args.model, offset, cache, index, 28, True)]
    held_out = []
    for index in HELD_OUT:
        for role in load_expert(args.model, offset, cache, index, 28, True):
            held_out.append({"index": index, "role": role, "selected": block_sample(role, args.evaluation_blocks)})
    model_samples = [sample(role, args.train_tiles) for role in model_roles]
    tuning_samples = [sample(role, args.train_tiles) for role in tuning_roles]
    models, penalties = {}, {}
    tuning_states_zero = {}
    for rate in args.rates:
        states = encode(np.concatenate([selected["tiles"] for selected in model_samples])[:, tensor_core_perm()],
                        rate, None, 0.0, workers=args.workers)
        for shift in args.context_shifts:
            models[rate, shift] = fit_context_models(states, rate, shift)
            penalties[rate, shift] = penalty_table(models[rate, shift])
        tuning_states_zero[rate] = states[:0]
    tuning_records = [{"role": role, "selected": selected} for role, selected in zip(tuning_roles, tuning_samples)]
    tuning_tiles = np.concatenate([record["selected"]["tiles"] for record in tuning_records])[:, tensor_core_perm()]
    held_out_tiles = np.concatenate([item["selected"]["tiles"] for item in held_out])[:, tensor_core_perm()]
    baseline_states = [full_pin_encode(item["selected"]["tiles"][:, tensor_core_perm()], 28, 64, args.workers)
                       for item in held_out]
    baseline = []
    for item, states in zip(held_out, baseline_states):
        baseline.append({"index": item["index"], "role": item["role"]["role"],
                         **block_metrics(item["role"], item["selected"], states, 28)})
    tuning_results = []
    held_results = []
    for rate in args.rates:
        for shift in args.context_shifts:
            table = penalties[rate, shift]
            for lambda_value in args.lambdas:
                tuning_states = encode(tuning_tiles, rate, table, lambda_value, shift, args.workers)
                rate_info, _ = coded_rate(tuning_states, models[rate, shift], rate, shift)
                role_errors = []
                offset_tiles = 0
                for record in tuning_records:
                    count = len(record["selected"]["tiles"])
                    metrics = original_metrics(record["role"], record["selected"],
                                               tuning_states[offset_tiles:offset_tiles + count], rate)
                    role_errors.append(metrics["original_error"])
                    offset_tiles += count
                tuning_row = {"rate_n": rate, "context_shift": shift, "lambda": lambda_value,
                              **rate_info, "mean_original_error": float(np.mean(role_errors))}
                tuning_results.append(tuning_row)
                states = encode(held_out_tiles, rate, table, lambda_value, shift, args.workers)
                held_rate_info, _ = coded_rate(states, models[rate, shift], rate, shift)
                role_results = []
                offset_tiles = 0
                for item in held_out:
                    count = len(item["selected"]["tiles"])
                    role_results.append({"index": item["index"], "role": item["role"]["role"],
                                         **block_metrics(item["role"], item["selected"],
                                                         states[offset_tiles:offset_tiles + count], rate)})
                    offset_tiles += count
                held_results.append({"rate_n": rate, "context_shift": shift, "lambda": lambda_value,
                                     **held_rate_info,
                                     "mean_relative_mse": float(np.mean([r["relative_mse"] for r in role_results])),
                                     "mean_cosine": float(np.mean([r["cosine"] for r in role_results])),
                                     "roles": role_results})
                print(json.dumps({key: value for key, value in held_results[-1].items() if key != "roles"}), flush=True)
    feasible = [row for row in tuning_results if row["effective_bpw"] <= TARGET_BPW]
    if feasible:
        selected = min(feasible, key=lambda row: row["mean_original_error"])
        selection_rule = "lowest tuning original-domain error among candidates meeting the target"
    else:
        selected = min(tuning_results, key=lambda row: row["effective_bpw"])
        selection_rule = "no tuning candidate met the target; selected the lowest measured tuning bitrate"
    selected_held = next(row for row in held_results if row["rate_n"] == selected["rate_n"] and
                         row["context_shift"] == selected["context_shift"] and row["lambda"] == selected["lambda"])
    output = {"method": "Entropy-priced full-closing PAIR1 at nominal rates n=30 and n=32 with real sequential conditional-rANS streams",
              "target_bpw": TARGET_BPW, "rates": args.rates, "lambdas": args.lambdas,
              "model_fit_indices": list(MODEL_INDICES), "lambda_tuning_indices": list(TUNING_INDICES),
              "held_out_indices": list(HELD_OUT), "train_tiles_per_role": args.train_tiles,
              "held_out_128x128_blocks_per_role": args.evaluation_blocks,
              "shared_frequency_bytes": SHARED_BYTES, "shared_frequency_bpw": SHARED_BPW,
              "scale_bpw": SCALE_BPW,
              "rate_accounting": "Raw 16-bit initial state per tile, 127 actual rANS payloads, 127 four-byte stream headers, additive-one-smoothed model table, usual FP16 scales and all finite-stream bytes. No ideal entropy substitution.",
              "selection_rule": selection_rule, "selected_tuning": selected, "selected_held_out": selected_held,
              "baseline_full_pin_n28": baseline,
              "mean_full_pin_relative_mse": float(np.mean([row["relative_mse"] for row in baseline])),
              "full_matrix_variable_rate_reference": {"indices": [12051, 8298],
                  "relative_mse": [0.09587635484319734, 0.09588575056866329],
                  "source": "results/sparse-residual-v2-summary.json"},
              "tuning_results": tuning_results, "held_out_results": held_results,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "end_to_end_calibration": False,
              "normalization_note": "All nominal rates use the same n=28 RMS/Hadamard normalization to isolate entropy coding; reconstruction uses the matching native n=30/32 PAIR1 table.",
              "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Bounded original-weight blocks only; a complete matrix is justified only if the selected measured stream is competitive in rate and distortion.",
                              "Models and lambda/context selection use disjoint training experts, but this small screen does not establish full-model generalization or decoder throughput."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected_tuning": selected, "selected_held_out": {k: v for k, v in selected_held.items() if k != "roles"},
                      "mean_full_pin_relative_mse": output["mean_full_pin_relative_mse"],
                      "output": str(args.output), "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
