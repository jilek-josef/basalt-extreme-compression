#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, untile
from fp4_entropy import model_header
from stq_datafree import TileEncoder, sample_tiles
from stq import pair_decode, tile_weights
from trellis_codebook_screen import conditional_codebook, decode_with_codebook, original_error


def shrink_codebook(learned: np.ndarray, counts: np.ndarray, baseline: np.ndarray, alpha: float) -> np.ndarray:
    denominator = counts[:, None] + alpha
    numerator = learned.astype(np.float32) * counts[:, None] + alpha * baseline
    return np.divide(numerator, denominator, out=baseline.copy(), where=denominator > 0).astype(np.float16)


def sample_coordinates(rows: int, cols: int) -> list[tuple[int, int]]:
    tk, tn = rows // 16, cols // 16
    stride = max(tk, tn) * 3 // 128
    coordinates = []
    for p in range(0, max(tk, tn) * 3, stride):
        if len(coordinates) == 128:
            break
        i, wv = divmod(p, 3)
        coordinates.append(((i % tk) * 16, ((i + wv) % tn) * 16))
    return coordinates


def evaluate(codebook: np.ndarray, packed: np.ndarray, tiles: np.ndarray, scaled: np.ndarray,
             coordinates: list[tuple[int, int]], role: dict, energy: float, rate_n: int) -> dict:
    restored = decode_with_codebook(packed, rate_n, codebook)
    return {
        "normalized_mse": float(np.mean((restored - tiles) ** 2)),
        "original_error": original_error(tiles, restored, scaled, coordinates, role, energy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Layer-conditioned PAIR1 codebook with shrinkage")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--layer", type=int, default=21)
    parser.add_argument("--train-experts", default="0,24,48,72,96,120,144,168,192,216,240,264,288,312,336")
    parser.add_argument("--tuning-expert", type=int, default=360)
    parser.add_argument("--validation-expert", type=int, default=3)
    parser.add_argument("--tile-stride", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    train_experts = [int(value) for value in args.train_experts.split(",")]
    if args.validation_expert in train_experts or args.tuning_expert in train_experts:
        parser.error("tuning and validation experts must be held out")
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    encoder = TileEncoder(args.workers, "cpu")
    tiles = []
    for expert in train_experts:
        index = args.layer * 384 + expert
        role = load_expert(args.model, offset, cache, index, args.rate_n, False)[0]
        tiles.append(role["tiles"][::args.tile_stride])
    training = np.concatenate(tiles)
    packed, _ = encoder.encode(training, args.rate_n, reconstruct=False)
    learned, counts = conditional_codebook(packed, training, args.rate_n)
    baseline = pair_decode(np.arange(65536, dtype=np.uint16), args.rate_n).view("<f2").astype(np.float32)
    alphas = (0, 32, 128, 512, 2048, 8192)

    def load_validation(expert: int):
        index = args.layer * 384 + expert
        role = load_expert(args.model, offset, cache, index, args.rate_n, True)[0]
        rows, cols = role["original"].shape
        scaled = untile(role["tiles"], rows, cols)
        sample = sample_tiles(scaled)
        encoded, _ = encoder.encode(sample, args.rate_n, reconstruct=False)
        coordinates = sample_coordinates(rows, cols)
        energy = float(np.sum(role["original"].astype(np.float64) ** 2))
        return role, sample, encoded, scaled, coordinates, energy

    tuning = load_validation(args.tuning_expert)
    validation = load_validation(args.validation_expert)

    def baseline_metrics(record):
        role, sample, encoded, scaled, coordinates, energy = record
        restored = tile_weights(encoded, args.rate_n).view("<f2").astype(np.float32)
        return {"normalized_mse": float(np.mean((restored - sample) ** 2)),
                "original_error": original_error(sample, restored, scaled, coordinates, role, energy)}

    tuning_baseline = baseline_metrics(tuning)
    validation_baseline = baseline_metrics(validation)
    results = []
    for alpha in alphas:
        codebook = shrink_codebook(learned, counts, baseline, alpha)
        role, sample, encoded, scaled, coordinates, energy = tuning
        tuned = evaluate(codebook, encoded, sample, scaled, coordinates, role, energy, args.rate_n)
        role, sample, encoded, scaled, coordinates, energy = validation
        validated = evaluate(codebook, encoded, sample, scaled, coordinates, role, energy, args.rate_n)
        results.append({"alpha": alpha, "tuning": tuned, "validation": validated,
                        "tuning_error_reduction": 1 - tuned["original_error"] / tuning_baseline["original_error"],
                        "validation_error_reduction": 1 - validated["original_error"] / validation_baseline["original_error"]})
    selected = min(results, key=lambda result: result["tuning"]["original_error"])
    result = {"method": "layer-conditioned conditional-mean PAIR1 codebook with shrinkage selected on a held-out tuning expert",
              "rate_n": args.rate_n, "layer": args.layer, "train_experts": train_experts,
              "tuning_expert": args.tuning_expert, "validation_expert": args.validation_expert,
              "tile_stride": args.tile_stride, "training_pairs": training.shape[0] * 128,
              "seen_codeword_fraction": float(np.mean(counts > 0)), "activation_calibration": False,
              "routing_calibration": False, "selected_alpha": selected["alpha"],
              "tuning_baseline": tuning_baseline, "validation_baseline": validation_baseline, "results": results,
              "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Layer codebook is evaluated on 128 tiles from one held-out expert; no production bitstream or full-model KLD."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), codebook=learned, counts=counts)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
