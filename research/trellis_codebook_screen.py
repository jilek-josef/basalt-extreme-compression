#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from fp4_entropy import model_header
from stq_datafree import TileEncoder, sample_tiles
from stq import pair_decode, tensor_core_perm, tile_codewords, tile_weights


def conditional_codebook(packed: np.ndarray, tiles: np.ndarray, rate_n: int) -> tuple[np.ndarray, np.ndarray]:
    codewords = tile_codewords(packed, rate_n).ravel()
    permutation = tensor_core_perm()
    target0 = tiles[:, permutation[0::2]].ravel()
    target1 = tiles[:, permutation[1::2]].ravel()
    counts = np.bincount(codewords, minlength=65536).astype(np.float64)
    sum0 = np.bincount(codewords, weights=target0, minlength=65536)
    sum1 = np.bincount(codewords, weights=target1, minlength=65536)
    codebook = pair_decode(np.arange(65536, dtype=np.uint16), rate_n).view("<f2").astype(np.float32)
    seen = counts > 0
    codebook[seen, 0] = sum0[seen] / counts[seen]
    codebook[seen, 1] = sum1[seen] / counts[seen]
    return codebook.astype(np.float16), counts


def decode_with_codebook(packed: np.ndarray, rate_n: int, codebook: np.ndarray) -> np.ndarray:
    codewords = tile_codewords(packed, rate_n)
    permutation = tensor_core_perm()
    output = np.empty((len(packed), 256), dtype=np.float32)
    output[:, permutation[0::2]] = codebook[codewords, 0]
    output[:, permutation[1::2]] = codebook[codewords, 1]
    return output


def original_error(tiles: np.ndarray, restored: np.ndarray, scaled: np.ndarray, coordinates: list[tuple[int, int]],
                   role: dict, energy: float) -> float:
    modified = scaled.copy()
    for (row, col), tile in zip(coordinates, restored):
        modified[row:row + 16, col:col + 16] = tile.reshape(16, 16)
    original = role["original"].astype(np.float64)
    public = inverse_regularize(modified, role["suh"], role["svh"])
    return float(np.sum((public.astype(np.float64) - original) ** 2)) / energy


def main() -> None:
    parser = argparse.ArgumentParser(description="Conditional-mean PAIR1 codebook optimization on weight tiles")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--validation-index", type=int, default=3)
    parser.add_argument("--tile-stride", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_indices = [int(value) for value in args.train_indices.split(",")]
    if args.validation_index in train_indices or args.tile_stride <= 0:
        parser.error("invalid train/validation split or tile stride")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    encoder = TileEncoder(args.workers, "cpu")
    sums0 = np.zeros(65536, dtype=np.float64)
    sums1 = np.zeros(65536, dtype=np.float64)
    counts = np.zeros(65536, dtype=np.float64)
    permutation = tensor_core_perm()
    training_pairs = 0
    for index in train_indices:
        for role in load_expert(args.model, offset, cache, index, args.rate_n, False):
            tiles = role["tiles"][::args.tile_stride]
            packed, _ = encoder.encode(tiles, args.rate_n, reconstruct=False)
            codewords = tile_codewords(packed, args.rate_n).ravel()
            target0 = tiles[:, permutation[0::2]].ravel()
            target1 = tiles[:, permutation[1::2]].ravel()
            counts += np.bincount(codewords, minlength=65536)
            sums0 += np.bincount(codewords, weights=target0, minlength=65536)
            sums1 += np.bincount(codewords, weights=target1, minlength=65536)
            training_pairs += len(codewords)
    codebook = pair_decode(np.arange(65536, dtype=np.uint16), args.rate_n).view("<f2").astype(np.float32)
    seen = counts > 0
    codebook[seen, 0] = sums0[seen] / counts[seen]
    codebook[seen, 1] = sums1[seen] / counts[seen]
    codebook = codebook.astype(np.float16)
    role = load_expert(args.model, offset, cache, args.validation_index, args.rate_n, True)[0]
    original = role["original"]
    rows, cols = original.shape
    scaled = untile(role["tiles"], rows, cols)
    tiles = sample_tiles(scaled)
    packed, _ = encoder.encode(tiles, args.rate_n, reconstruct=False)
    baseline = tile_weights(packed, args.rate_n).view("<f2").astype(np.float32)
    updated = decode_with_codebook(packed, args.rate_n, codebook)
    tk, tn = rows // 16, cols // 16
    stride = max(tk, tn) * 3 // 128
    coordinates = []
    for p in range(0, max(tk, tn) * 3, stride):
        if len(coordinates) == 128:
            break
        i, wv = divmod(p, 3)
        coordinates.append(((i % tk) * 16, ((i + wv) % tn) * 16))
    energy = float(np.sum(original.astype(np.float64) ** 2))
    baseline_error = original_error(tiles, baseline, scaled, coordinates, role, energy)
    updated_error = original_error(tiles, updated, scaled, coordinates, role, energy)
    result = {"method": "conditional-mean outputs for PAIR1 codewords with unchanged trellis bitstreams",
              "rate_n": args.rate_n, "train_indices": train_indices, "validation_index": args.validation_index,
              "tile_stride": args.tile_stride, "training_pairs": training_pairs,
              "seen_codewords": int(np.sum(seen)), "seen_codeword_fraction": float(np.mean(seen)),
              "codebook_bytes": codebook.nbytes, "activation_calibration": False, "routing_calibration": False,
              "baseline_normalized_mse": float(np.mean((baseline - tiles) ** 2)),
              "updated_normalized_mse": float(np.mean((updated - tiles) ** 2)),
              "baseline_sampled_error_over_full_energy": baseline_error,
              "updated_sampled_error_over_full_energy": updated_error,
              "original_weight_error_reduction": 1 - updated_error / baseline_error,
              "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Conditional means are trained on weights from three experts and evaluated on one held-out expert.",
                              "The updated codebook requires a lookup-table decoder; original-weight error uses 128 validation tiles."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), codebook=codebook, counts=counts)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
