#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, untile
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from full_pin_fast import decode_states, encode as full_pin_encode
from quad_codebook_screen import sample_coordinates
from rans import ContextModel
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import sample_tiles
from trellis_codebook_screen import original_error
from quad_trellis import pack_states

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "build" / "research" / "libentropin.so"
TARGET_BPW = 1.7600694444444445


def step_bits(rate_n: int) -> np.ndarray:
    indices = np.arange(8)
    return ((indices + 1) * rate_n // 8) - (indices * rate_n // 8)


def encode(tiles: np.ndarray, rate_n: int, penalties: np.ndarray | None, lambda_value: float,
           context_shift: int = 8, workers: int = 4) -> np.ndarray:
    library = ctypes.CDLL(str(LIBRARY))
    function = library.entropy_pin_encode
    function.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                         ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    function.restype = ctypes.c_int
    pair = pair_decode(np.arange(65536, dtype=np.uint16), rate_n).view("<f2").astype(np.float32)
    w0, w1 = (np.ascontiguousarray(pair[:, i]) for i in (0, 1))
    tiles = np.ascontiguousarray(tiles, dtype=np.float32)
    if tiles.ndim != 2 or tiles.shape[1] != 256:
        raise ValueError("expected permuted tiles [T,256]")
    states = np.empty((len(tiles), 128), dtype=np.uint16)
    penalty_data = None if penalties is None else np.ascontiguousarray(penalties, dtype=np.float32).ctypes.data
    result = function(rate_n, tiles.ctypes.data, len(tiles), w0.ctypes.data, w1.ctypes.data,
                      penalty_data, float(lambda_value), context_shift, states.ctypes.data, 64, workers)
    if result:
        raise RuntimeError(f"entropy-priced trellis encoder returned {result}")
    return states


def transition_parts(states: np.ndarray, rate_n: int, context_shift: int) -> tuple[np.ndarray, np.ndarray]:
    states = np.asarray(states, dtype=np.uint16)
    if states.ndim != 2 or states.shape[1] != 128:
        raise ValueError("expected states [T,128]")
    ks = step_bits(rate_n)[np.arange(128) % 8].astype(np.uint16)
    previous = states >> ks
    branches = states & ((1 << ks) - 1)
    contexts = (previous >> context_shift) & 255
    return contexts.astype(np.uint16), branches.astype(np.uint16)


def fit_context_models(states: np.ndarray, rate_n: int, context_shift: int) -> list[ContextModel]:
    contexts, branches = transition_parts(states, rate_n, context_shift)
    models = []
    for phase in range(8):
        selected = np.arange(phase, 128, 8)
        selected = selected[selected > 0]
        combined = contexts[:, selected].ravel().astype(np.int64) * 16 + branches[:, selected].ravel()
        counts = np.bincount(combined, minlength=256 * 16).reshape(256, 16) + 1
        models.append(ContextModel(counts, precision=12))
    return models


def penalty_table(models: list[ContextModel]) -> np.ndarray:
    probabilities = np.stack([model.freq for model in models]).astype(np.float64) / 4096.0
    if np.any(probabilities <= 0):
        raise ValueError("smoothing failed to cover a branch")
    return (-np.log2(probabilities)).astype(np.float32)


def transition_cost(states: np.ndarray, penalties: np.ndarray, rate_n: int, context_shift: int) -> np.ndarray:
    contexts, branches = transition_parts(states, rate_n, context_shift)
    phases = np.arange(128) % 8
    costs = penalties[phases[None, :], contexts, branches]
    costs[:, 0] = 0.0
    return costs.sum(axis=1, dtype=np.float64)


def encode_streams(states: np.ndarray, models: list[ContextModel], rate_n: int,
                   context_shift: int) -> tuple[list[bytes], bytes, int]:
    contexts, branches = transition_parts(states, rate_n, context_shift)
    streams = [models[pi % 8].encode(branches[:, pi], contexts[:, pi]) for pi in range(1, 128)]
    initial = states[:, 0].astype("<u2").tobytes()
    return streams, initial, len(initial) + sum(map(len, streams)) + 4 * len(streams)


def decode_streams(streams: list[bytes], models: list[ContextModel], count: int, rate_n: int,
                   context_shift: int, initial_data: bytes) -> np.ndarray:
    if len(streams) != 127:
        raise ValueError("expected one stream per trellis position after the initial state")
    if len(initial_data) != 2 * count:
        raise ValueError("raw initial-state byte count mismatch")
    states = np.zeros((count, 128), dtype=np.uint16)
    states[:, 0] = np.frombuffer(initial_data, dtype="<u2")
    ks = step_bits(rate_n)
    for pi in range(1, 128):
        kc = int(ks[pi % 8])
        previous = states[:, pi - 1]
        retained = previous & ((1 << (16 - kc)) - 1)
        contexts = (retained >> context_shift) & 255
        branch = models[pi % 8].decode(streams[pi - 1], count, contexts)
        states[:, pi] = (retained << kc) | branch
    return states


def sample(role: dict, count: int) -> dict:
    rows, cols = role["original"].shape
    scaled = untile(role["tiles"], rows, cols)
    return {"tiles": sample_tiles(scaled)[:count], "coordinates": sample_coordinates(rows, cols)[:count],
            "scaled": scaled, "energy": float(np.sum(role["original"].astype(np.float64) ** 2))}


def original_metrics(role: dict, selected: dict, states: np.ndarray, rate_n: int) -> dict:
    restored = decode_states(states, rate_n)
    return {"normalized_mse": float(np.mean((restored - selected["tiles"]) ** 2)),
            "original_error": original_error(selected["tiles"], restored, selected["scaled"],
                                             selected["coordinates"], role, selected["energy"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Entropy-priced PAIR1 trellis with real conditional-rANS streams")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--train-tiles", type=int, default=32)
    parser.add_argument("--evaluation-tiles", type=int, default=128)
    parser.add_argument("--lambdas", default="0,0.002,0.005,0.01,0.02,0.04")
    parser.add_argument("--context-shifts", default="8,0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_indices = [int(value) for value in args.train_indices.split(",")]
    indices = [int(value) for value in args.indices.split(",")]
    if not train_indices or set(train_indices) & set(indices):
        parser.error("training and evaluation experts must be disjoint")
    lambdas = [float(value) for value in args.lambdas.split(",")]
    shifts = [int(value) for value in args.context_shifts.split(",")]
    if any(shift < 0 or shift > 8 for shift in shifts) or any(value < 0 for value in lambdas):
        parser.error("invalid context shift or lambda")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    permutation = tensor_core_perm()
    train_states = []
    for index in train_indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            selected = sample(role, args.train_tiles)
            train_states.append(encode(selected["tiles"][:, permutation], 28, None, 0.0, workers=args.workers))
    train_states = np.concatenate(train_states)
    models = {shift: fit_context_models(train_states, 28, shift) for shift in shifts}
    penalties = {shift: penalty_table(models[shift]) for shift in shifts}
    validation = []
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            selected = sample(role, args.evaluation_tiles)
            validation.append({"index": index, "role": role, "selected": selected})
    reference_states = [full_pin_encode(item["selected"]["tiles"][:, permutation], 28, 64, args.workers)
                        for item in validation]
    baseline_states = encode(np.concatenate([item["selected"]["tiles"] for item in validation])[:, permutation],
                             28, None, 0.0, workers=args.workers)
    baseline_offset = 0
    baseline = []
    for item, reference in zip(validation, reference_states):
        count = len(item["selected"]["tiles"])
        row = {"index": item["index"], "role": item["role"]["role"],
               "full_pin": original_metrics(item["role"], item["selected"], reference, 28),
               "normal_pin": original_metrics(item["role"], item["selected"], baseline_states[baseline_offset:baseline_offset + count], 28)}
        baseline_offset += count
        baseline.append(row)
    output_baseline = {"per_role": baseline,
                       "mean_full_pin_original_error": float(np.mean([row["full_pin"]["original_error"] for row in baseline])),
                       "mean_normal_pin_original_error": float(np.mean([row["normal_pin"]["original_error"] for row in baseline]))}
    print(json.dumps(output_baseline), flush=True)
    results = []
    for shift in shifts:
        table = penalties[shift]
        for lambda_value in lambdas:
            states = encode(np.concatenate([item["selected"]["tiles"] for item in validation])[:, permutation],
                            28, table, lambda_value, shift, args.workers)
            streams, initial_data, payload_bytes = encode_streams(states, models[shift], 28, shift)
            restored_states = decode_streams(streams, models[shift], len(states), 28, shift, initial_data)
            if not np.array_equal(states, restored_states):
                raise AssertionError("conditional-rANS state round-trip failed")
            packed = pack_states(states[:16], 28, 2)
            if not np.array_equal(tile_codewords(packed, 28), states[:16]):
                raise AssertionError("packed PAIR1 state round-trip failed")
            role_results = []
            offset_tiles = 0
            for item in validation:
                count = len(item["selected"]["tiles"])
                role_results.append({"index": item["index"], "role": item["role"]["role"],
                                     **original_metrics(item["role"], item["selected"], states[offset_tiles:offset_tiles + count], 28)})
                offset_tiles += count
            coded_bits = 8 * payload_bytes / len(states)
            shared_bytes = 8 * 256 * 16 * 2
            bpw = coded_bits / 256 + 8 * (6 * (5120 + 2304)) / EXPERT_WEIGHTS + \
                8 * shared_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
            result = {"context_shift": shift, "lambda": lambda_value, "payload_bytes": payload_bytes,
                      "coded_bits_per_tile": coded_bits, "effective_bpw": bpw,
                      "at_or_below_target": bpw <= TARGET_BPW + 1e-12,
                      "mean_original_error": float(np.mean([row["original_error"] for row in role_results])),
                      "mean_normalized_mse": float(np.mean([row["normalized_mse"] for row in role_results])),
                      "modeled_bits_per_tile_including_raw_initial": float(np.mean(transition_cost(states, table, 28, shift))) + 16.0,
                      "round_trip_verified": True, "roles": role_results}
            result["relative_mse_ratio_to_full_pin"] = result["mean_original_error"] / output_baseline["mean_full_pin_original_error"]
            results.append(result)
            print(json.dumps({key: value for key, value in result.items() if key != "roles"}), flush=True)
    output = {"method": "Full closing-state PAIR1 with a charged raw initial state and distortion plus lambda transition-entropy objective",
              "paper": "https://doi.org/10.1109/26.275294",
              "train_indices": train_indices, "indices": indices,
              "train_tiles_per_role": args.train_tiles, "evaluation_tiles_per_role": args.evaluation_tiles,
              "rate_n": 28, "target_bpw": TARGET_BPW,
              "shared_frequency_bytes": 8 * 256 * 16 * 2,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "baseline": output_baseline, "results": results,
              "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Sampled tiles and real sample streams, not complete matrices.",
                              "Transition models use 8-bit contexts and additive-one smoothing; lambda is screened on weights only.",
                              "The Lagrangian search is exact for its quantized normalized objective, not a global original-domain or entropy-optimal proof.",
                              "The first 16-bit state is stored raw per tile, so no free initial-state information is assumed. A zero-pin variant was rejected after a measured 13% sample MSE regression."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("results", "baseline")}, indent=2))


if __name__ == "__main__":
    main()
