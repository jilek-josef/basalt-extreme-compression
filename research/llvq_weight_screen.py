#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from full_pin_fast import decode_states, encode
from llvq_numpy import (build_tables, encode_directions, normalized_points, pack_shapes,
                        unrank_points, unpack_shapes)
from stq import tensor_core_perm
from stq_datafree import TileEncoder

ROOT = Path(__file__).resolve().parents[1]
TARGET_BPW = 1.7600694444444445


def fit_gains(scores: np.ndarray, count: int) -> np.ndarray:
    values = np.sort(np.asarray(scores, dtype=np.float64))
    centers = np.quantile(values, (np.arange(count) + 0.5) / count)
    for _ in range(100):
        assignments = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        counts = np.bincount(assignments, minlength=count)
        updated = centers.copy()
        for index in range(count):
            if counts[index]:
                updated[index] = np.mean(values[assignments == index])
        if np.array_equal(updated, centers):
            break
        centers = updated
    return centers.astype(np.float16)


def prepare_sample(role: dict, index: int, group: int) -> dict:
    original = role["original"]
    rows, cols = original.shape
    layer, expert = divmod(index, EXPERTS)
    name = f"model.layers.{layer}.mlp.experts.{expert}.{role['role']}_proj.weight"
    row_scales = np.sqrt(np.mean(original.astype(np.float64) ** 2, axis=1)).astype(np.float16)
    rotated = rotate_rows(original, name)
    normalized = np.divide(rotated, row_scales[:, None].astype(np.float32),
                           out=np.zeros_like(rotated), where=row_scales[:, None] > 0)
    usable_cols = cols // 384 * 384
    if not usable_cols:
        raise ValueError("matrix has no complete 384-value sample region")
    slot = index * 17 + group * 31 + ("gate", "up", "down").index(role["role"]) * 7
    row = (slot % (rows // 128)) * 128
    col = ((slot * 11 + group) % (usable_cols // 384)) * 384
    blocks = normalized[row:row + 128, col:col + 384].reshape(-1, 24)
    scales = np.repeat(row_scales[row:row + 128].astype(np.float32), 384)
    tiles = role["tiles"].reshape(rows // 16, cols // 16, 256)[row // 16:row // 16 + 8,
                                                               col // 16:col // 16 + 24].reshape(-1, 256)
    return {"index": index, "role": role["role"], "name": name, "row": row, "col": col,
            "original": original[row:row + 128, col:col + 384], "blocks": blocks, "scales": scales,
            "tiles": tiles, "suh": role["suh"][row:row + 128], "svh": role["svh"][col:col + 384]}


def rotate_rows(values: np.ndarray, name: str, inverse: bool = False) -> np.ndarray:
    from higgs3_weight_screen import rotate_groups
    return rotate_groups(values, name, 128, 128, inverse=inverse)


def encode_sample(sample: dict, tables, shells: tuple[int, ...]) -> dict:
    started = time.monotonic()
    encoded = encode_directions(sample["blocks"], tables, shells)
    encoded["encode_seconds"] = time.monotonic() - started
    return encoded


def baseline_metrics(sample: dict, shortened_encoder: TileEncoder, workers: int) -> dict:
    permutation = tensor_core_perm()
    full_states = encode(sample["tiles"][:, permutation], 28, 64, workers)
    full_restored = untile(decode_states(full_states, 28), 128, 384)
    full_public = inverse_regularize(full_restored, sample["suh"], sample["svh"])
    _, short_restored = shortened_encoder.encode(sample["tiles"], 28)
    short_public = inverse_regularize(untile(short_restored, 128, 384), sample["suh"], sample["svh"])
    return {"full_pin": reconstruction_metrics(sample["original"], full_public),
            "shortened": reconstruction_metrics(sample["original"], short_public)}


def evaluate_sample(sample: dict, encoded: dict, tables, gains: np.ndarray, gain_bits: int,
                    baseline: dict) -> dict:
    gain_indices = np.argmin(np.abs(encoded["scores"][:, None] - gains[None, :]), axis=1)
    payload, bits_per_block = pack_shapes(encoded["shapes"], gain_indices, tables.shape_bits, gain_bits)
    shapes, decoded_gains = unpack_shapes(payload, len(gain_indices), tables.shape_bits, gain_bits)
    points, cosets = unrank_points(tables, shapes)
    if not np.array_equal(points, encoded["points"]) or not np.array_equal(cosets, encoded["cosets"]):
        raise AssertionError("LLVQ serialized shape changed its lattice point")
    unit = normalized_points(points)
    reconstructed = unit * gains[decoded_gains, None].astype(np.float32)
    reconstructed = (reconstructed.reshape(-1) * sample["scales"]).reshape(128, 384)
    public = rotate_rows(reconstructed, sample["name"], inverse=True)
    metrics = reconstruction_metrics(sample["original"], public)
    rows, cols = sample["original"].shape
    full_rows = 2304 if sample["role"] == "down" else 5120
    full_weights = EXPERT_WEIGHTS // 3
    full_blocks = full_weights // 24
    full_payload = (full_blocks * bits_per_block + 7) // 8
    row_scale_bytes = 2 * full_rows
    shared_gain_bytes = gains.nbytes
    bpw = bits_per_block / 24 + 8 * row_scale_bytes / full_weights + \
        8 * shared_gain_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
    return {**{key: sample[key] for key in ("index", "role", "row", "col")},
            "gain_bits": gain_bits, "shape_bits": tables.shape_bits, "bits_per_block": bits_per_block,
            **metrics, "full_pin_relative_mse": baseline["full_pin"]["relative_mse"],
            "relative_mse_ratio_to_full_pin": metrics["relative_mse"] / baseline["full_pin"]["relative_mse"],
            "shortened_pair1_relative_mse": baseline["shortened"]["relative_mse"],
            "sample_blocks": len(shapes), "sample_values": sample["original"].size,
            "sample_payload_bytes": len(payload), "full_matrix_payload_bytes": full_payload,
            "row_scale_bytes": row_scale_bytes, "shared_gain_bytes": shared_gain_bytes,
            "effective_bpw": bpw, "at_or_below_target": bpw <= TARGET_BPW + 1e-12,
            "packed_stream_round_trip_verified": True, "encode_seconds": encoded["encode_seconds"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded weight-only LLVQ shell-8 screen against full PAIR1")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--shell", type=int, default=8, choices=range(2, 13))
    parser.add_argument("--sample-groups", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_indices = [int(value) for value in args.train_indices.split(",")]
    indices = [int(value) for value in args.indices.split(",")]
    if not train_indices or set(train_indices) & set(indices) or args.sample_groups <= 0:
        parser.error("training and evaluation experts must be nonempty and disjoint")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    tables = build_tables(16 * args.shell)
    shells = tuple(range(2, args.shell + 1))
    shortened_encoder = TileEncoder(args.workers, "cpu")
    train_encoded = []
    training_samples = []
    for index in train_indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            for group in range(args.sample_groups):
                sample = prepare_sample(role, index, group)
                training_samples.append(sample)
                train_encoded.append(encode_sample(sample, tables, shells))
    gains_by_bits = {bits: fit_gains(np.concatenate([item["scores"] for item in train_encoded]), 1 << bits)
                     for bits in (1, 2)}
    print(json.dumps({"shell": args.shell, "shape_count": tables.shape_count,
                      "gains": {bits: values.tolist() for bits, values in gains_by_bits.items()}}), flush=True)
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            for group in range(args.sample_groups):
                sample = prepare_sample(role, index, group)
                encoded = encode_sample(sample, tables, shells)
                baseline = baseline_metrics(sample, shortened_encoder, args.workers)
                for bits in (1, 2):
                    row = evaluate_sample(sample, encoded, tables, gains_by_bits[bits], bits, baseline)
                    row["sample_group"] = group
                    results.append(row)
                    print(json.dumps(row), flush=True)
    output = {
        "method": "Bounded multi-shell LLVQ shape-gain search with exact Golay indexing and shared Lloyd gain centroids",
        "paper": "https://arxiv.org/abs/2603.11021",
        "reference_implementation": "https://github.com/ModelCloud/GPTQModel/blob/main/gptqmodel/quantization/llvq_codec.py",
        "reference_commit": "3eb3e28aee845c6c8292ff9240805eda6d95b7e8",
        "shell": args.shell, "radius_squared": tables.radius_squared,
        "shape_count": tables.shape_count, "shape_bits": tables.shape_bits,
        "shells_searched": list(shells), "golay_candidates_per_parity_per_shell": 1,
        "train_indices": train_indices, "indices": indices,
        "gain_centroids": {str(bits): values.tolist() for bits, values in gains_by_bits.items()},
        "sample_groups_per_role": args.sample_groups,
        "sample_values_per_group": 49152,
        "complete_matrices": False,
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "results": results, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Each sample is a 128x384 original-weight region. Full matrices are evaluated only if this screen is competitive.",
                        "The nearest-Golay-candidate search is bounded; it does not prove the closest lattice point among all shells.",
                        "Gains are fitted on weights from disjoint experts, without activations. Shared indexing tables are generated from the fixed lattice definition and are not serialized in the model.",
                        "The down-projection screen excludes the final 128 columns to retain complete Hadamard/vector sample regions; full rate accounting still charges the entire matrix."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **{f"gain_bits_{bits}": values for bits, values in gains_by_bits.items()})
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
