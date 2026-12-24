#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined import public_for_tiles, region_metrics
from alternative_codec_v2_pair import PERMUTATION
from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from ae_weight_screen import cache_directory, load_expert
from entropy_trellis_rates import block_sample
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from sparse_residual_v2_variable_rate import (all_exact_option_deltas, encode_rate_map, exact_option_deltas,
                                               lagrangian_selection, repair_selection)
from stq import tile_codewords
from stq_datafree import TileEncoder, all_tiles
from pair1_tables import fixed_codebooks


def upgrade_stream(role: dict, current_stream: bytes, current_rates: np.ndarray, expanded_rates: np.ndarray,
                   block_count: int, workers: int) -> dict:
    rows, cols = role["original"].shape
    if block_count == 0:
        ids = np.arange(len(role["tiles"]), dtype=np.int64)
        selected = {"ids": ids, "original": all_tiles(role["original"])[ids].ravel()}
    else:
        selected = block_sample(role, block_count)
    selected["original64"] = selected["original"].astype(np.float64)
    ids = selected["ids"]
    current = decode_custom_stream(current_stream, current_rates, rows, cols, fixed_codebooks(current_rates),
                                   ids, role["tiles"])
    current_metrics = region_metrics(selected, current["public"])
    tile_count = len(ids)
    state_options = []
    tile_options = []
    short_encoder = TileEncoder(workers, "cpu")
    for rate in expanded_rates:
        full_states = encode(role["tiles"][ids][:, PERMUTATION], int(rate), 64, workers)
        short_packed, _ = short_encoder.encode(role["tiles"][ids], int(rate), reconstruct=False)
        short_states = tile_codewords(short_packed, int(rate))
        state_options.append(np.stack((full_states, short_states)))
        tile_options.append(np.stack((decode_states(full_states, int(rate)), decode_states(short_states, int(rate)))))
    state_options = np.asarray(state_options)
    tile_options = np.asarray(tile_options)
    rates = expanded_rates
    selection = np.zeros(tile_count, dtype=np.int64)
    for option, rate in enumerate(current_rates):
        selection[current["selection"] == option] = int(np.flatnonzero(rates == rate)[0])
    paths = np.zeros(tile_count, dtype=np.int64)
    tile_indices = np.arange(tile_count)
    residual = current["public"].astype(np.float64) - role["original"].astype(np.float64)
    if block_count == 0:
        alternatives = tile_options.reshape(-1, tile_count, 256)
        all_deltas = all_exact_option_deltas(residual, role["suh"], role["svh"], current["tiles"],
                                             alternatives).reshape(tile_count, len(rates), 2)
    else:
        all_deltas = np.empty((tile_count, len(rates), 2))
        for sample, tile_index in enumerate(ids):
            row = int((tile_index // (cols // 16)) * 16)
            col = int((tile_index % (cols // 16)) * 16)
            for option in range(len(rates)):
                all_deltas[sample, option] = exact_option_deltas(
                    residual, role["suh"], role["svh"], row, col,
                    current["tiles"][sample], tile_options[option, :, sample])
    best_deltas = np.min(all_deltas, axis=2)
    scale_bytes = int.from_bytes(current_stream[:4], "little")
    flag_data = encode_rate_map(np.zeros(tile_count, dtype=np.int64), 2)
    budget_bytes = len(current_stream) - 4 - scale_bytes - len(flag_data)
    best = {"selection": selection.copy(), "predicted": 0.0, "bytes": len(current_stream)}
    for _ in range(6):
        map_data = encode_rate_map(selection, len(rates))
        target_words = (budget_bytes - len(map_data)) // 2
        selection = lagrangian_selection(best_deltas, rates, target_words)
        selection = repair_selection(selection, best_deltas, rates, target_words)
        map_data = encode_rate_map(selection, len(rates))
        total_bytes = 2 * int(rates[selection].sum()) + len(map_data)
        predicted = float(best_deltas[np.arange(tile_count), selection].sum())
        if total_bytes <= budget_bytes and predicted < best["predicted"]:
            best = {"selection": selection.copy(), "predicted": predicted, "bytes": total_bytes}
    selection = best["selection"]
    paths = np.argmin(all_deltas, axis=2)[tile_indices, selection]
    states = state_options[selection, paths, tile_indices]
    tiles = tile_options[selection, paths, tile_indices]
    public = public_for_tiles(role, ids, tiles)
    metrics = region_metrics(selected, public)
    candidate_stream = serialize_custom_stream(states, selection, np.zeros(tile_count, dtype=np.int64),
                                               rates, role["suh"], role["svh"])
    accepted = len(candidate_stream) <= len(current_stream) and metrics["sse"] < current_metrics["sse"] - 1e-12
    decoded = decode_custom_stream(candidate_stream, rates, rows, cols, fixed_codebooks(rates), ids, role["tiles"])
    np.testing.assert_array_equal(decoded["states"], states)
    np.testing.assert_array_equal(decoded["tiles"], tiles)
    np.testing.assert_array_equal(decoded["public"], public)
    proposed = {"proposed_metrics": metrics, "proposed_bytes": len(candidate_stream),
                "proposed_rate_counts": {str(int(rate)): int(np.sum(selection == option))
                                         for option, rate in enumerate(rates)},
                "proposed_decode_verified": True,
                "rejection_reason": None if accepted else ("byte_budget" if len(candidate_stream) > len(current_stream)
                                                            else "realized_mse")}
    if not accepted:
        return {"accepted": False, "current_metrics": current_metrics, "candidate_metrics": current_metrics,
                "current_bytes": len(current_stream), "candidate_bytes": len(current_stream),
                "stream": current_stream, "rates": current_rates, "selection": current["selection"],
                "public": current["public"], "predicted_sse_change": best["predicted"],
                "attempted_stream": candidate_stream, "attempted_rates": rates,
                "attempted_selection": selection, **proposed}
    return {"accepted": True, "current_metrics": current_metrics, "candidate_metrics": metrics,
            "current_bytes": len(current_stream), "candidate_bytes": len(candidate_stream),
            "stream": candidate_stream, "rates": rates, "selection": selection, "public": public,
            "predicted_sse_change": best["predicted"], "decode_verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Current-stream constrained full/short PAIR1 upgrades to rates 34/36")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298])
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--start", choices=("bounded", "full-gate"), default="bounded")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    current_rates = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
    expanded_rates = np.asarray([24, 26, 28, 30, 32, 34, 36], dtype=np.int64)
    output = {"method": "Budget-constrained mixed-rate upgrades from the current valid fixed-table stream",
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "results": []}
    for index in args.indices:
        role = load_expert(model, offset, cache_directory(28), index, 28, True)[0]
        current_path = (root / "results" / f"alternative-codec-v2-extended-rates-bounded-{index}-5.bin"
                        if args.start == "bounded" else
                        root / "results" / f"alternative-codec-v2-combined-fixed-full-{index}-gate-fixed.bin")
        result = upgrade_stream(role, current_path.read_bytes(), current_rates, expanded_rates, args.blocks, args.workers)
        stream_path = args.output.with_name(f"{args.output.stem}-{index}.bin")
        stream_path.write_bytes(result.pop("stream"))
        result["serialized_stream_path"] = str(stream_path)
        result["serialized_stream_sha256"] = hashlib.sha256(stream_path.read_bytes()).hexdigest()
        attempted_stream = result.pop("attempted_stream", None)
        if attempted_stream is not None:
            attempted_path = args.output.with_name(f"{args.output.stem}-{index}-attempt.bin")
            attempted_path.write_bytes(attempted_stream)
            result["attempted_stream_path"] = str(attempted_path)
            result["attempted_stream_sha256"] = hashlib.sha256(attempted_stream).hexdigest()
        result.pop("attempted_rates", None)
        result.pop("attempted_selection", None)
        rates = result.pop("rates")
        selection = result.pop("selection")
        result["rate_counts"] = {str(int(rate)): int(np.sum(selection == option)) for option, rate in enumerate(rates)}
        result.pop("public")
        result["index"] = index
        output["results"].append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    output["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
