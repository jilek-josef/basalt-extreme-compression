#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from llvq_numpy import build_tables, normalized_points, unrank_points
from llvq_weight_screen import baseline_metrics, encode_sample, fit_gains, prepare_sample, rotate_rows
from rans import StaticModel
from stq_datafree import TileEncoder

ROOT = Path(__file__).resolve().parents[1]
TARGET_BPW = 1.7600694444444445


def bitplanes(words: np.ndarray, width: int) -> np.ndarray:
    words = np.asarray(words, dtype=np.uint64)
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    return ((words[:, None] >> shifts) & 1).astype(np.uint16)


def fit_bitplane_models(words: np.ndarray, width: int) -> list[StaticModel]:
    planes = bitplanes(words, width)
    return [StaticModel(np.bincount(planes[:, index], minlength=2), precision=12) for index in range(width)]


def encode_bitplanes(words: np.ndarray, models: list[StaticModel]) -> tuple[list[bytes], np.ndarray]:
    planes = bitplanes(words, len(models))
    streams = [model.encode(planes[:, index]) for index, model in enumerate(models)]
    return streams, planes


def decode_bitplanes(streams: list[bytes], models: list[StaticModel], count: int) -> np.ndarray:
    if len(streams) != len(models):
        raise ValueError("missing bitplane streams")
    width = len(models)
    planes = np.stack([model.decode(stream, count) for stream, model in zip(streams, models)], axis=1)
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    words = np.sum(planes.astype(np.uint64) << shifts, axis=1, dtype=np.uint64)
    return words.astype(np.uint64), planes


def main() -> None:
    parser = argparse.ArgumentParser(description="Real rANS bitplane transport for shell-9 LLVQ")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--shell", type=int, default=9, choices=range(2, 13))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_indices = [int(value) for value in args.train_indices.split(",")]
    indices = [int(value) for value in args.indices.split(",")]
    if not train_indices or set(train_indices) & set(indices):
        parser.error("training and evaluation experts must be disjoint")
    started = time.monotonic()
    tables = build_tables(16 * args.shell)
    shells = tuple(range(2, args.shell + 1))
    width = tables.shape_bits + 2
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    train_encoded = []
    for index in train_indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            sample = prepare_sample(role, index, 0)
            encoded = encode_sample(sample, tables, shells)
            train_encoded.append(encoded)
    gains = fit_gains(np.concatenate([item["scores"] for item in train_encoded]), 4).astype(np.float32)
    word_list = []
    for encoded in train_encoded:
        gain_indices = np.argmin(np.abs(encoded["scores"][:, None] - gains[None, :]), axis=1)
        word_list.append(encoded["shapes"].astype(np.uint64) | (gain_indices.astype(np.uint64) << tables.shape_bits))
    models = fit_bitplane_models(np.concatenate(word_list), width)
    shared_bytes = gains.astype(np.float16).nbytes + sum(model.freq.astype(np.uint16).nbytes for model in models)
    encoder = TileEncoder(args.workers, "cpu")
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            sample = prepare_sample(role, index, 0)
            encoded = encode_sample(sample, tables, shells)
            gain_indices = np.argmin(np.abs(encoded["scores"][:, None] - gains[None, :]), axis=1)
            words = encoded["shapes"].astype(np.uint64) | (gain_indices.astype(np.uint64) << tables.shape_bits)
            streams, _ = encode_bitplanes(words, models)
            payload_bytes = sum(map(len, streams)) + 4 * len(streams)
            restored_words, _ = decode_bitplanes(streams, models, len(words))
            shapes = restored_words & ((1 << tables.shape_bits) - 1)
            restored_gains = restored_words >> tables.shape_bits
            points, cosets = unrank_points(tables, shapes)
            if not np.array_equal(points, encoded["points"]) or not np.array_equal(cosets, encoded["cosets"]):
                raise AssertionError("rANS shape decode mismatch")
            reconstructed = normalized_points(points) * gains[restored_gains, None]
            reconstructed = (reconstructed.reshape(-1) * sample["scales"]).reshape(128, 384)
            public = rotate_rows(reconstructed, sample["name"], inverse=True)
            metrics = reconstruction_metrics(sample["original"], public)
            baseline = baseline_metrics(sample, encoder, args.workers)
            full_weights = EXPERT_WEIGHTS // 3
            full_blocks = full_weights // 24
            full_rows = 2304 if sample["role"] == "down" else 5120
            coded_bits_per_block = 8 * payload_bytes / len(words)
            projected_full_payload = int(np.ceil(coded_bits_per_block * full_blocks / 8))
            bpw = coded_bits_per_block / 24 + 8 * (2 * full_rows) / full_weights + \
                8 * shared_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
            raw_payload = (len(words) * width + 7) // 8
            row = {"index": index, "role": sample["role"], "row": sample["row"], "col": sample["col"],
                   **metrics, "full_pin_relative_mse": baseline["full_pin"]["relative_mse"],
                   "relative_mse_ratio_to_full_pin": metrics["relative_mse"] / baseline["full_pin"]["relative_mse"],
                   "sample_blocks": len(words), "sample_values": sample["original"].size,
                   "nominal_bits_per_block": width, "coded_bits_per_block": coded_bits_per_block,
                   "saved_bits_per_block": width - coded_bits_per_block,
                   "sample_raw_payload_bytes": raw_payload, "sample_rans_payload_bytes": payload_bytes,
                   "sample_rans_stream_length_bytes": 4 * len(streams),
                   "projected_full_payload_bytes_from_sample_rate": projected_full_payload,
                   "row_scale_bytes": 2 * full_rows, "shared_gain_and_frequency_bytes": shared_bytes,
                   "effective_bpw": bpw, "at_or_below_target": bpw <= TARGET_BPW + 1e-12,
                   "packed_stream_round_trip_verified": True}
            results.append(row)
            print(json.dumps(row), flush=True)
    output = {
        "method": "Shell-9 LLVQ shape-gain with shared two-bit gains and real static-rANS bitplane transport",
        "source": "https://arxiv.org/abs/2603.11021",
        "train_indices": train_indices, "indices": indices,
        "shape_bits": tables.shape_bits, "gain_bits": 2, "nominal_bits_per_block": width,
        "gain_centroids": gains.tolist(), "rans_precision": 12,
        "shared_gain_and_frequency_bytes": shared_bytes,
        "sample_values_per_role": 49152, "complete_matrices": False,
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "results": results, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Measured rANS payloads and round trips cover 128x384 samples, not complete matrices.",
                        "Full payload byte counts are projections from the measured sample rate, not verified full-matrix streams.",
                        "Bitplane models and gains are trained on weights from disjoint experts, with no activation or text calibration.",
                        "The bounded LLVQ direction search is not an exact nearest-lattice-point proof."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
