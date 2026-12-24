#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from stq_datafree import TileEncoder
from stq import tile_weights


def dct16() -> np.ndarray:
    n = np.arange(16)
    k = np.arange(16)[:, None]
    matrix = np.cos(np.pi * (n + 0.5) * k / 16) * np.sqrt(np.where(k == 0, 1 / 16, 2 / 16))
    return matrix.astype(np.float32)


def tile_transform(tiles: np.ndarray, matrix: np.ndarray, inverse: bool = False) -> np.ndarray:
    blocks = tiles.reshape(-1, 16, 16)
    restored = blocks @ matrix if inverse else blocks @ matrix.T
    return restored.reshape(tiles.shape)


def encode_dct_expert(base: Path, index: int, rate_n: int, workers: int) -> dict:
    started = time.monotonic()
    offset = model_header(base)["sections"]["experts"]["offset"]
    roles = load_expert(base, offset, cache_directory(rate_n), index, rate_n, True)
    encoder = TileEncoder(workers, "cpu")
    matrix = dct16()
    results = []
    total_bytes = 0
    for role in roles:
        rows, cols = role["original"].shape
        transformed = tile_transform(role["tiles"], matrix)
        packed, reconstructed = encoder.encode(transformed, rate_n)
        reference = tile_weights(packed, rate_n).view("<f2").astype(np.float32)
        parity = float(np.linalg.norm(reference - reconstructed) / np.linalg.norm(reconstructed))
        if parity > 1e-6:
            raise ValueError(f"packed DCT reconstruction mismatch: {parity}")
        restored = tile_transform(reference, matrix, inverse=True)
        public = inverse_regularize(untile(restored, rows, cols), role["suh"], role["svh"])
        metrics = reconstruction_metrics(role["original"], public)
        compressed_bytes = packed.nbytes + role["suh"].nbytes + role["svh"].nbytes
        total_bytes += compressed_bytes
        results.append({"role": role["role"], **metrics, "packed_parity_relative_rms": parity,
                        "compressed_bytes": compressed_bytes, "pair1_relative_mse": role["pair1_relative_mse"],
                        "pair1_cosine": role["pair1_cosine"]})
        print(json.dumps(results[-1]), flush=True)
    return {"method": "PAIR1 with an orthonormal DCT-II transform along each 16x16 tile's last dimension",
            "rate_n": rate_n, "index": index, "decoder_compatible_with_current_pair1": False,
            "activation_calibration": False, "routing_calibration": False,
            "mean_relative_mse": float(np.mean([role["relative_mse"] for role in results])),
            "mean_cosine": float(np.mean([role["cosine"] for role in results])),
            "pair1_mean_relative_mse": float(np.mean([role["pair1_relative_mse"] for role in results])),
            "pair1_mean_cosine": float(np.mean([role["pair1_cosine"] for role in results])),
            "compressed_bytes": total_bytes, "roles": results, "elapsed_seconds": time.monotonic() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-expert DCT-column PAIR1 experiment")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--index", type=int, default=3)
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = encode_dct_expert(args.model, args.index, args.rate_n, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "roles"}, indent=2))


if __name__ == "__main__":
    main()
