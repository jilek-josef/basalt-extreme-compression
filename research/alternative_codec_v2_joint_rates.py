#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined import region_metrics
from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from alternative_codec_v2_pair import PERMUTATION
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from sparse_residual_v2_variable_rate import all_exact_option_deltas, encode_rate_map, exact_option_deltas
from stq import tile_codewords
from stq_datafree import TileEncoder, all_tiles

RATES = np.asarray([24, 26, 28, 30, 32, 34, 36], dtype=np.int64)


def joint_upgrade(role: dict, current_stream: bytes, workers: int, block_index: int = 0,
                  max_iterations: int = 64) -> dict:
    rows, cols = role["original"].shape
    block_cols = cols // 128
    br = (block_index // block_cols) * 128
    bc = (block_index % block_cols) * 128
    ids = np.asarray([((br // 16 + tr) * (cols // 16) + bc // 16 + tc)
                      for tr in range(8) for tc in range(8)], dtype=np.int64)
    selected = {"ids": ids, "original": all_tiles(role["original"])[ids].ravel()}
    selected["original64"] = selected["original"].astype(np.float64)
    full_current = decode_custom_stream(current_stream, RATES[:5], rows, cols, fixed_codebooks(RATES[:5]))
    current = {"states": full_current["states"][ids], "selection": full_current["selection"][ids],
               "tiles": full_current["tiles"][ids], "public": full_current["public"]}
    base_tiles = full_current["tiles"].copy()

    def public_for_current(restored: np.ndarray) -> np.ndarray:
        modified = base_tiles.copy()
        modified[ids] = restored
        return inverse_regularize(untile(modified, rows, cols), role["suh"], role["svh"])

    current_states = current["states"].copy()
    current_selection = current["selection"].copy()
    current_tiles = current["tiles"].copy()
    current_metrics = region_metrics(selected, current["public"])
    state_options, tile_options = [], []
    short_encoder = TileEncoder(workers, "cpu")
    for rate in RATES:
        full_states = encode(role["tiles"][ids][:, PERMUTATION], int(rate), 64, workers)
        short_packed, _ = short_encoder.encode(role["tiles"][ids], int(rate), reconstruct=False)
        short_states = tile_codewords(short_packed, int(rate))
        state_options.append(np.stack((full_states, short_states)))
        tile_options.append(np.stack((decode_states(full_states, int(rate)), decode_states(short_states, int(rate)))))
    state_options = np.asarray(state_options)
    tile_options = np.asarray(tile_options)
    selection = current_selection.copy()
    states = current_states.copy()
    tiles = current_tiles.copy()
    public = current["public"].copy()
    scale_bytes = int.from_bytes(current_stream[:4], "little")
    representation_bytes = len(encode_rate_map(np.zeros(len(ids), dtype=np.int64), 2))
    current_block_stream = serialize_custom_stream(current_states, current_selection,
                                                    np.zeros(len(ids), dtype=np.int64), RATES[:5],
                                                    role["suh"], role["svh"])
    current_bytes = len(current_block_stream)
    history = []
    for _ in range(max_iterations):
        residual = public.astype(np.float64) - role["original"].astype(np.float64)
        alternatives = tile_options.reshape(-1, len(ids), 256)
        if len(ids) == len(role["tiles"]):
            deltas = all_exact_option_deltas(residual, role["suh"], role["svh"], tiles,
                                             alternatives).reshape(len(ids), len(RATES), 2)
        else:
            deltas = np.empty((len(ids), len(RATES), 2))
            for sample, tile_index in enumerate(ids):
                row = int((tile_index // (cols // 16)) * 16)
                col = int((tile_index % (cols // 16)) * 16)
                deltas[sample] = exact_option_deltas(residual, role["suh"], role["svh"], row, col,
                                                     tiles[sample], tile_options[:, :, sample].reshape(-1, 256)
                                                     ).reshape(len(RATES), 2)
        best = None
        for tile in range(len(ids)):
            previous_option = int(selection[tile])
            for option in range(len(RATES)):
                for path in range(2):
                    if option == previous_option and np.array_equal(states[tile], state_options[option, path, tile]):
                        continue
                    trial = selection.copy()
                    trial[tile] = option
                    map_data = encode_rate_map(trial, len(RATES))
                    total_bytes = 2 * int(RATES[trial].sum()) + len(map_data) + 4 + scale_bytes + representation_bytes
                    if total_bytes > current_bytes:
                        continue
                    delta = float(deltas[tile, option, path])
                    if delta < -1e-12 and (best is None or delta < best[0]):
                        best = (delta, tile, option, path, total_bytes)
        if best is None:
            break
        delta, tile, option, path, total_bytes = best
        selection[tile] = option
        states[tile] = state_options[option, path, tile]
        tiles[tile] = tile_options[option, path, tile]
        public = public_for_current(tiles)
        joint_sse = region_metrics(selected, public)["sse"]
        history.append({"tile": tile, "rate_n": int(RATES[option]), "path": path,
                        "predicted_delta": delta, "actual_joint_sse": joint_sse,
                        "serialized_bytes": total_bytes})
    public = public_for_current(tiles)
    final_metrics = region_metrics(selected, public)
    accepted = final_metrics["sse"] < current_metrics["sse"] - 1e-12 and history
    stream = serialize_custom_stream(states, selection, np.zeros(len(ids), dtype=np.int64),
                                     RATES, role["suh"], role["svh"])
    decoded = decode_custom_stream(stream, RATES, rows, cols, fixed_codebooks(RATES), ids, base_tiles)
    np.testing.assert_array_equal(decoded["states"], states)
    np.testing.assert_array_equal(decoded["tiles"], tiles)
    np.testing.assert_array_equal(decoded["suh"], role["suh"])
    np.testing.assert_array_equal(decoded["svh"], role["svh"])
    np.testing.assert_array_equal(decoded["public"], public)
    if not accepted:
        return {"accepted": False, "current_metrics": current_metrics, "candidate_metrics": current_metrics,
                "current_bytes": current_bytes, "candidate_bytes": current_bytes,
                "stream": current_block_stream, "selection": current_selection, "public": current["public"],
                "history": history, "rejection_reason": "no_joint_improvement_within_budget"}
    return {"accepted": True, "current_metrics": current_metrics, "candidate_metrics": final_metrics,
            "current_bytes": current_bytes, "candidate_bytes": len(stream), "stream": stream,
            "selection": selection, "public": public, "history": history, "decode_verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact joint block coordinate allocation for fixed PAIR1 rates")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    output = {"method": "Steepest coordinate descent on exact 128x128 original-domain block residuals",
              "local_search_not_global_optimality": True, "activation_calibration": False,
              "text_calibration": False, "routing_calibration": False, "hessian_fisher_calibration": False,
              "results": []}
    for index in args.indices:
        role = load_expert(model, offset, cache_directory(28), index, 28, True)[0]
        current_path = root / "results" / f"alternative-codec-v2-combined-fixed-full-{index}-gate-fixed.bin"
        result = joint_upgrade(role, current_path.read_bytes(), args.workers)
        stream_path = args.output.with_name(f"{args.output.stem}-{index}.bin")
        stream_path.write_bytes(result.pop("stream"))
        result["serialized_stream_path"] = str(stream_path)
        result["serialized_stream_sha256"] = hashlib.sha256(stream_path.read_bytes()).hexdigest()
        result.pop("selection")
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
