#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from stq import pair_decode, tensor_core_perm

ROOT = Path(__file__).resolve().parents[1]


def encode(tiles: np.ndarray, rate_n: int, pin_pass: int = 64, workers: int = 4) -> np.ndarray:
    library = ctypes.CDLL(str(ROOT / "build" / "research" / "libfullpin.so"))
    function = library.full_pin_encode
    function.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_uint32, ctypes.c_uint32]
    function.restype = ctypes.c_int
    pair = pair_decode(np.arange(65536, dtype=np.uint16), rate_n).view("<f2").astype(np.float32)
    w0, w1 = (np.ascontiguousarray(pair[:, i]) for i in (0, 1))
    tiles = np.ascontiguousarray(tiles, dtype=np.float32)
    if tiles.ndim != 2 or tiles.shape[1] != 256:
        raise ValueError("expected permuted tiles [T, 256]")
    states = np.empty((len(tiles), 128), dtype=np.uint16)
    result = function(rate_n, tiles.ctypes.data, len(tiles), w0.ctypes.data, w1.ctypes.data,
                      states.ctypes.data, pin_pass, workers)
    if result:
        raise RuntimeError(f"full-pin encoder returned {result}")
    return states


def decode_states(states: np.ndarray, rate_n: int) -> np.ndarray:
    pair = pair_decode(np.arange(65536, dtype=np.uint16), rate_n).view("<f2").astype(np.float32)
    restored = np.empty((len(states), 256), dtype=np.float32)
    restored[:, tensor_core_perm()] = pair[states].reshape(len(states), 256)
    return restored


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-matrix original-domain MSE with the complete PAIR1 closing-state search")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    if not indices or args.workers <= 0:
        parser.error("indices and workers must be nonempty and positive")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    permutation = tensor_core_perm()
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache, index, args.rate_n, True):
            role_started = time.monotonic()
            tiles = role["tiles"][:, permutation]
            states = encode(tiles, args.rate_n, 64, args.workers)
            restored = decode_states(states, args.rate_n)
            rows, cols = role["original"].shape
            public = inverse_regularize(untile(restored, rows, cols), role["suh"], role["svh"])
            metrics = reconstruction_metrics(role["original"], public)
            short_mse = role["pair1_relative_mse"]
            row = {
                "index": index,
                "layer": index // 384,
                "expert": index % 384,
                "role": role["role"],
                "shortened_pin_relative_mse": short_mse,
                "full_pin_relative_mse": metrics["relative_mse"],
                "relative_mse_change": metrics["relative_mse"] / short_mse - 1,
                "shortened_pin_cosine": role["pair1_cosine"],
                "full_pin_cosine": metrics["cosine"],
                "full_normalized_mse": float(np.mean((restored - role["tiles"]) ** 2)),
                "encode_seconds": time.monotonic() - role_started,
            }
            results.append(row)
            print(json.dumps(row), flush=True)
    output = {
        "method": "full closing-state search on complete matrices, scored in original-weight space",
        "indices": indices,
        "rate_n": args.rate_n,
        "activation_calibration": False,
        "routing_calibration": False,
        "additional_bits": 0,
        "decoder_changed": False,
        "results": results,
        "mean_relative_mse_change": float(np.mean([r["relative_mse_change"] for r in results])),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["The search is exact for the normalized fixed-table objective, not a proof of a global original-domain or arbitrary-codebook optimum."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
