#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from alternative_codec_v2_pair import PERMUTATION, decode_custom, encode_custom
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from quad_trellis import pack_states
from rans import StaticModel
from stq import pair_decode, tile_codewords

ROOT = Path(__file__).resolve().parents[1]
SHARED_BYTES = 2 * 262144 + 3 * 56 * 256 * 2
SHARED_BPW = 8 * SHARED_BYTES / (LAYERS * EXPERTS * EXPERT_WEIGHTS)


def encode_byte_stream(packed: np.ndarray, frequencies: np.ndarray) -> tuple[list[bytes], list[StaticModel]]:
    columns = packed.view(np.uint8).reshape(len(packed), 56)
    streams, models = [], []
    for column in range(56):
        model = StaticModel(frequencies[column].astype(np.int64) + 1, precision=12)
        streams.append(model.encode(columns[:, column].astype(np.uint16)))
        models.append(model)
    return streams, models


def decode_byte_stream(streams: list[bytes], models: list[StaticModel], count: int) -> np.ndarray:
    columns = np.empty((count, 56), dtype=np.uint8)
    for column, (stream, model) in enumerate(zip(streams, models)):
        columns[:, column] = model.decode(stream, count).astype(np.uint8)
    return columns.view("<u2").reshape(count, 28)


def metrics_for_states(role: dict, states: np.ndarray, codebook: np.ndarray) -> tuple[dict, np.ndarray]:
    restored = decode_custom(states, codebook)
    rows, cols = role["original"].shape
    public = inverse_regularize(untile(restored, rows, cols), role["suh"], role["svh"])
    metrics = reconstruction_metrics(role["original"], public)
    original = role["original"].astype(np.float64)
    metrics["absolute_mse"] = float(np.mean((public.astype(np.float64) - original) ** 2))
    return metrics, public


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete custom-trellis matrix with original-domain model selection and real rANS")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--role", required=True, choices=("gate", "up", "down"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    role = next(role for role in load_expert(args.model, offset, cache_directory(28), args.index, 28, True)
                if role["role"] == args.role)
    fixed = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
    pair = np.load(ROOT / "research" / "alternative_codec_v2_pair_codebook.npy").astype(np.float32)
    exact = np.load(ROOT / "research" / "alternative_codec_v2_exact_codebook.npy").astype(np.float32)
    frequency_array = np.load(ROOT / "research" / "alternative_codec_v2_rans_frequencies.npy")
    frequencies = dict(zip(("fixed", "pair", "exact"), frequency_array))
    baseline_data = json.loads((ROOT / "results" / "alternative-codec-v2-full-pin-baseline.json").read_text())
    baseline = next(row for row in baseline_data["results"] if row["index"] == args.index and row["role"] == args.role)
    candidates = {"fixed": {"codebook": fixed, "metrics": {
        "relative_mse": baseline["full_pin_relative_mse"], "cosine": baseline["full_pin_cosine"]}}}
    states_by_name = {}
    for name, codebook in (("pair", pair), ("exact", exact)):
        states = encode_custom(role["tiles"][:, PERMUTATION], 28, codebook, 64, args.workers)
        metrics, _ = metrics_for_states(role, states, codebook)
        candidates[name] = {"codebook": codebook, "metrics": metrics}
        states_by_name[name] = states
        print(json.dumps({"index": args.index, "role": args.role, "candidate": name, "metrics": metrics}), flush=True)
    selected_name = min(candidates, key=lambda name: candidates[name]["metrics"]["relative_mse"])
    if selected_name == "fixed":
        states_by_name["fixed"] = encode_custom(role["tiles"][:, PERMUTATION], 28, fixed, 64, args.workers)
    states = states_by_name[selected_name]
    packed = pack_states(states, 28, 2)
    streams, models = encode_byte_stream(packed, frequencies[selected_name])
    rows, cols = role["original"].shape
    weights = rows * cols
    rans_index_bytes = sum(map(len, streams))
    rans_header_bytes = 4 * len(streams)
    scale_payload = zlib.compress(role["suh"].tobytes() + role["svh"].tobytes(), 9)
    if zlib.decompress(scale_payload) != role["suh"].tobytes() + role["svh"].tobytes():
        raise AssertionError("scale payload did not round-trip")
    scale_bytes = len(scale_payload)
    choice_header_bytes = 17
    rans_total = rans_index_bytes + rans_header_bytes + scale_bytes + choice_header_bytes
    raw_total = packed.nbytes + scale_bytes + choice_header_bytes
    tile_count = len(packed)
    compressed_columns = [column for column in range(56) if len(streams[column]) + 4 < tile_count]
    selective_index_bytes = (sum(len(streams[column]) for column in compressed_columns) +
                             (56 - len(compressed_columns)) * tile_count)
    selective_header_bytes = 7 + 4 * len(compressed_columns)
    selective_total = selective_index_bytes + selective_header_bytes + scale_bytes + choice_header_bytes
    use_rans = selective_total <= raw_total
    if use_rans:
        columns = packed.view(np.uint8).reshape(tile_count, 56).copy()
        for column in compressed_columns:
            columns[:, column] = models[column].decode(streams[column], tile_count).astype(np.uint8)
        restored_packed = columns.view("<u2").reshape(tile_count, 28)
        if not np.array_equal(packed, restored_packed):
            raise AssertionError("selective complete rANS matrix did not round-trip")
        transport = "selective_shared_byte_position_rANS"
        index_bytes = selective_index_bytes
        stream_header_bytes = selective_header_bytes
        matrix_bytes = selective_total
    else:
        restored_packed = packed
        transport = "raw_packed_uint16_fallback"
        index_bytes = packed.nbytes
        stream_header_bytes = 0
        matrix_bytes = raw_total
    restored_states = tile_codewords(restored_packed, 28)
    if not np.array_equal(states, restored_states):
        raise AssertionError("packed custom trellis states did not round-trip")
    selected_metrics, _ = metrics_for_states(role, restored_states, candidates[selected_name]["codebook"])
    matrix_bpw = 8 * matrix_bytes / weights
    effective_bpw = matrix_bpw + SHARED_BPW
    result = {
        "index": args.index, "layer": args.index // 384, "expert": args.index % 384,
        "role": args.role, "rate_n": 28, "selected_representation": selected_name,
        "selection_rule": "Minimum complete original-weight MSE among full-pass PAIR1, normalized-Lloyd custom trellis, and exact-gradient custom trellis; 16-bit header plus one byte choice field per matrix.",
        "selected_relative_mse": selected_metrics["relative_mse"], "selected_cosine": selected_metrics["cosine"],
        "selected_absolute_mse": selected_metrics["absolute_mse"],
        "full_pin_baseline_relative_mse": baseline["full_pin_relative_mse"],
        "full_pin_baseline_cosine": baseline["full_pin_cosine"],
        "relative_mse_change_vs_full_pin": selected_metrics["relative_mse"] / baseline["full_pin_relative_mse"] - 1,
        "transport": transport, "raw_alternative_bytes": raw_total, "rans_alternative_bytes": rans_total,
        "selective_rans_bytes": selective_total, "compressed_byte_positions": len(compressed_columns),
        "matrix_bytes": matrix_bytes, "matrix_bpw_excluding_amortized_shared_tables": matrix_bpw,
        "index_stream_bytes": index_bytes, "stream_length_bytes": stream_header_bytes,
        "scale_bytes": scale_bytes, "raw_scale_bytes": 2 * (rows + cols),
        "scale_round_trip_verified": True, "choice_header_bytes": choice_header_bytes,
        "shared_codebook_and_frequency_bytes": SHARED_BYTES, "shared_model_wide_bpw": SHARED_BPW,
        "effective_bpw": effective_bpw, "target_bpw": 1.7600694444444445,
        "meets_target_bpw": effective_bpw <= 1.7600694444444445,
        "rans_round_trip_verified": use_rans, "trellis_round_trip_verified": True,
        "candidates": {name: {"metrics": value["metrics"]} for name, value in candidates.items()},
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Shared tables are amortized over all 15360 model experts; their absolute byte count is reported separately.",
                        "Per-matrix selection is exact among three evaluated paths, not a global codebook or transform optimum."]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
