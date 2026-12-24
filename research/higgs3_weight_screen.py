#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from stq_datafree import fwht, signs
from vq_weight_screen import assign

ROOT = Path(__file__).resolve().parents[1]
TARGET_BPW = 1.7600694444444445


def pack_indices(indices: np.ndarray) -> bytes:
    indices = np.asarray(indices)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices > 31):
        raise ValueError("expected one-dimensional five-bit indices")
    shifts = np.arange(4, -1, -1, dtype=np.uint8)
    bits = ((indices.astype(np.uint8)[:, None] >> shifts) & 1).ravel()
    return np.packbits(bits).tobytes()


def unpack_indices(payload: bytes, count: int) -> np.ndarray:
    if count < 0 or len(payload) != (5 * count + 7) // 8:
        raise ValueError("payload length does not match the five-bit index count")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:5 * count]
    shifts = np.arange(4, -1, -1, dtype=np.uint8)
    return np.sum(bits.reshape(count, 5).astype(np.uint8) << shifts, axis=1, dtype=np.uint8)


def fit_gaussian_grid(samples: int, steps: int, starts: int, seed: int,
                      count: int = 32, dimensions: int = 3) -> tuple[np.ndarray, list[dict]]:
    if min(samples, steps, starts, count, dimensions) <= 0:
        raise ValueError("grid fitting parameters must be positive")
    validation_rng = np.random.default_rng(seed + 991)
    validation = validation_rng.standard_normal((131072, dimensions), dtype=np.float32)
    candidates = []
    for start in range(starts):
        rng = np.random.default_rng(seed + start)
        train = rng.standard_normal((samples, dimensions), dtype=np.float32)
        centers = train[rng.choice(samples, count, replace=False)].copy()
        history = []
        for step in range(1, steps + 1):
            indices = assign(train, centers, batch_size=8192)
            counts = np.bincount(indices, minlength=count)
            previous = centers.copy()
            for dim in range(dimensions):
                sums = np.bincount(indices, weights=train[:, dim], minlength=count)
                np.divide(sums, counts, out=centers[:, dim], where=counts > 0)
            if np.any(counts == 0):
                error = train - centers[indices]
                centers[counts == 0] = train[np.argsort(np.sum(error * error, axis=1))[-np.sum(counts == 0):]]
            change = float(np.max(np.abs(centers - previous)))
            if step == 1 or step % 16 == 0 or step == steps or change < 1e-6:
                history.append({"step": step, "maximum_center_change": change})
            if change < 1e-6:
                break
        centers = centers.astype(np.float16)
        indices = assign(validation, centers.astype(np.float32), batch_size=8192)
        restored = centers[indices].astype(np.float32)
        mse = float(np.mean((restored - validation) ** 2))
        candidates.append({"start": start, "seed": seed + start, "grid": centers,
                           "validation_gaussian_mse": mse, "history": history})
        print(json.dumps({key: value for key, value in candidates[-1].items() if key != "grid"}), flush=True)
    selected = min(candidates, key=lambda candidate: candidate["validation_gaussian_mse"])
    selected_grid = selected["grid"]
    for candidate in candidates:
        candidate["selected"] = candidate is selected
        candidate["grid"] = candidate["grid"].tolist()
    return selected_grid, candidates


def rotate_groups(values: np.ndarray, name: str, group_size: int, hadamard_size: int,
                  inverse: bool = False) -> np.ndarray:
    flat = np.ascontiguousarray(values, dtype=np.float32)
    shape = flat.shape
    flat = flat.ravel()
    if len(flat) % group_size or group_size % hadamard_size:
        raise ValueError("values and scale groups must be divisible by the Hadamard size")
    if hadamard_size != 128:
        raise ValueError("the shared FWHT implementation uses 128-value runs")
    sign = signs(0, name, hadamard_size)
    if inverse:
        return (fwht(flat.reshape(-1, hadamard_size)) * sign).reshape(shape)
    return fwht(flat.reshape(-1, hadamard_size) * sign).reshape(shape)


def encode_role(original: np.ndarray, name: str, grid: np.ndarray, group_size: int,
                hadamard_size: int) -> dict:
    flat = np.ascontiguousarray(original, dtype=np.float32).ravel()
    if flat.size % 3:
        raise ValueError("the p=3 codec requires a weight count divisible by three")
    groups = flat.reshape(-1, group_size)
    norms = np.linalg.norm(groups, axis=1)
    normalized = np.divide(groups, norms[:, None], out=np.zeros_like(groups), where=norms[:, None] > 0)
    normalized *= np.sqrt(group_size)
    rotated = rotate_groups(normalized, name, group_size, hadamard_size).reshape(groups.shape)
    indices = assign(rotated.reshape(-1, 3), grid.astype(np.float32), batch_size=8192)
    points = grid[indices].astype(np.float32).reshape(groups.shape)
    denominator = np.sum(points.astype(np.float64) ** 2, axis=1)
    coefficients = np.divide(np.sum(rotated * points, axis=1, dtype=np.float64), denominator,
                             out=np.zeros(len(groups), dtype=np.float64), where=denominator > 0)
    norm_scales = (norms / np.sqrt(group_size)).astype(np.float16)
    ls_scales = (norms * coefficients / np.sqrt(group_size)).astype(np.float16)
    return {"payload": pack_indices(indices), "norm_scales": norm_scales,
            "ls_scales": ls_scales, "index_count": len(indices)}


def decode_role(payload: bytes, scales: np.ndarray, shape: tuple[int, int], name: str,
                grid: np.ndarray, group_size: int, hadamard_size: int) -> np.ndarray:
    count = int(np.prod(shape))
    if count % 3 or len(scales) != count // group_size:
        raise ValueError("invalid shape or scale count")
    indices = unpack_indices(payload, count // 3)
    points = grid[indices].astype(np.float32).reshape(-1, group_size)
    rotated = (points * scales[:, None]).ravel()
    return rotate_groups(rotated, name, group_size, hadamard_size, inverse=True).reshape(shape)


def public_grid(grid: np.ndarray) -> np.ndarray:
    return grid.astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser(description="HIGGS-like Gaussian-Lloyd p=3, n=32 complete-matrix screen")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--group-size", type=int, default=512)
    parser.add_argument("--hadamard-size", type=int, choices=(128,), default=128)
    parser.add_argument("--samples", type=int, default=131072)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.group_size % args.hadamard_size or args.hadamard_size & (args.hadamard_size - 1):
        parser.error("the scale group must contain a whole number of power-of-two Hadamard runs")
    if not 0 < args.hadamard_size <= 128:
        parser.error("the shared FWHT implementation supports power-of-two runs up to 128")
    indices = [int(value) for value in args.indices.split(",")]
    started = time.monotonic()
    if args.grid:
        grid = public_grid(np.load(args.grid)["grid"])
        fitting = {"loaded_grid": str(args.grid)}
    else:
        grid, fitting = fit_gaussian_grid(args.samples, args.steps, args.starts, args.seed)
    if grid.shape != (32, 3):
        raise ValueError("expected a 32-point, three-dimensional FP16 grid")
    pin_path = ROOT / "results" / "alternative-codec-v2-full-pin-baseline.json"
    full_pin = {(row["index"], row["role"]): row for row in json.loads(pin_path.read_text())["results"]}
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    results = []
    for index in indices:
        layer, expert = divmod(index, EXPERTS)
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            original = role["original"]
            name = f"model.layers.{layer}.mlp.experts.{expert}.{role['role']}_proj.weight"
            encoded = encode_role(original, name, grid, args.group_size, args.hadamard_size)
            for scale_rule in ("norm", "ls"):
                scales = encoded[f"{scale_rule}_scales"]
                restored = decode_role(encoded["payload"], scales, original.shape, name, grid,
                                       args.group_size, args.hadamard_size)
                metrics = reconstruction_metrics(original, restored)
                payload_bytes = len(encoded["payload"]) + scales.nbytes
                grid_bpw = 8 * grid.nbytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
                bpw = 8 * payload_bytes / original.size + grid_bpw
                reference = full_pin[(index, role["role"])]
                row = {"index": index, "layer": layer, "expert": expert, "role": role["role"],
                       "scale_rule": scale_rule, **metrics,
                       "shortened_pair1_relative_mse": role["pair1_relative_mse"],
                       "full_pin_relative_mse": reference["full_pin_relative_mse"],
                       "relative_mse_ratio_to_full_pin": metrics["relative_mse"] / reference["full_pin_relative_mse"],
                       "payload_bytes": len(encoded["payload"]), "scale_bytes": scales.nbytes,
                       "matrix_bytes": payload_bytes, "shared_grid_bytes": grid.nbytes,
                       "effective_bpw": bpw, "at_or_below_target": bpw <= TARGET_BPW + 1e-12,
                       "decoded_from_packed_stream": True}
                results.append(row)
                print(json.dumps(row), flush=True)
    output = {
        "method": "HIGGS-like RHT with a shared Gaussian full-batch-Lloyd 32-point three-dimensional grid",
        "paper": "https://arxiv.org/abs/2411.17525",
        "official_grid_status": "The inspected Hugging Face get_higgs_grid and author repository have no p=3,n=32 grid; this is a locally generated Gaussian-Lloyd approximation, not an official precomputed grid.",
        "official_repository": "https://github.com/BlackSamorez/higgs_quantization",
        "official_repository_commit": "9b2ac54fe032d6dc77f8b3b8808dc11fdeb4f005",
        "indices": indices, "group_size": args.group_size, "hadamard_size": args.hadamard_size,
        "nominal_index_bpw": 5 / 3, "complete_matrices": True,
        "packed_stream_round_trip_verified": True,
        "grid_fitting": fitting,
        "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
        "results": results, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Full-batch Lloyd finds a local stationary Gaussian quantizer, not a certified globally optimal CLVQ grid.",
                        "The grid is fitted only to synthetic Gaussian samples. DeepSeek weights are never used for grid fitting.",
                        "No production decoder or model-level KLD/top-token evaluation is included."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), grid=grid)
    print(json.dumps({key: value for key, value in output.items() if key not in ("results", "grid_fitting")}, indent=2))


if __name__ == "__main__":
    main()
