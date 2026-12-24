#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, entropy, model_header
from fp4_lossy import FP4_VALUES


def nearest_d8(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    rounded = np.rint(points)
    odd = np.asarray(rounded.sum(axis=-1), dtype=np.int64) & 1
    error = points - rounded
    flip = np.argmax(np.abs(error), axis=-1)
    direction = np.where(np.take_along_axis(error, flip[..., None], axis=-1)[..., 0] < 0, -1.0, 1.0)
    correction = np.zeros_like(rounded)
    np.put_along_axis(correction, flip[..., None], (odd * direction)[..., None], axis=-1)
    return rounded + correction


def nearest_e8(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1] != 8:
        raise ValueError("E8 vectors must have eight coordinates")
    even = nearest_d8(points)
    half = nearest_d8(points - 0.5) + 0.5
    use_half = np.sum((points - half) ** 2, axis=-1) < np.sum((points - even) ** 2, axis=-1)
    return np.rint(2 * np.where(use_half[..., None], half, even)).astype(np.int16)


def hadamard32(blocks: np.ndarray) -> np.ndarray:
    out = np.array(blocks, dtype=np.float64, copy=True)
    if out.shape[-1] != 32:
        raise ValueError("Hadamard blocks must have 32 coordinates")
    width = 1
    while width < 32:
        pair = out.reshape(*out.shape[:-1], 32 // (2 * width), 2, width)
        a = pair[..., 0, :].copy()
        b = pair[..., 1, :].copy()
        pair[..., 0, :] = a + b
        pair[..., 1, :] = a - b
        width *= 2
    return out / np.sqrt(32.0)


def normalize_blocks(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    blocks = np.asarray(weights, dtype=np.float64).reshape(-1, 32)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    normalized = np.divide(blocks, rms[:, None], out=np.zeros_like(blocks), where=rms[:, None] > 0)
    return normalized, rms


def quantize(weights: np.ndarray, step: float, gain_bits: int = 4, rotate: bool = False) -> dict:
    if not 0 < step or not 0 <= gain_bits <= 8:
        raise ValueError("step must be positive and gain_bits in 0..8")
    original = np.asarray(weights, dtype=np.float64).reshape(-1, 32)
    normalized, rms = normalize_blocks(original)
    transformed = hadamard32(normalized) if rotate else normalized
    points = nearest_e8((transformed.reshape(-1, 8) / step).reshape(-1, 8))
    dictionary, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    gain_steps = 1 << gain_bits
    gain_index = np.zeros(rms.shape, dtype=np.int16)
    nonzero = rms > 0
    gain_index[nonzero] = np.rint(np.log2(rms[nonzero]) * gain_steps).astype(np.int16)
    gains = np.where(nonzero, np.exp2(gain_index / gain_steps), 0.0)
    decoded = points.astype(np.float64) * (step / 2)
    if rotate:
        decoded = hadamard32(decoded.reshape(-1, 32)).reshape(-1, 8)
    decoded = (decoded.reshape(-1, 32) * gains[:, None]).reshape(-1)
    flat = original.ravel()
    mse = float(np.mean((flat - decoded) ** 2))
    energy = float(np.mean(flat * flat))
    point_entropy = entropy(counts)
    gain_entropy = entropy(np.bincount(gain_index - gain_index.min()))
    overhead_bytes = 12 * len(dictionary) + 4 * len(np.unique(gain_index)) + 8 * (flat.size // 5120)
    result = {
        "step": step,
        "gain_bits": gain_bits,
        "rotation": "hadamard32" if rotate else "none",
        "relative_mse": mse / energy if energy else 0.0,
        "cosine": float(np.dot(flat, decoded) / np.sqrt(np.sum(flat * flat) * np.sum(decoded * decoded))) if energy else 1.0,
        "normalized_bias": float(np.mean(decoded - flat) / np.sqrt(energy)) if energy else 0.0,
        "vector_entropy_bits": point_entropy,
        "gain_entropy_bits": gain_entropy,
        "ideal_bpw": point_entropy / 8 + gain_entropy / 32,
        "estimated_bpw": point_entropy / 8 + gain_entropy / 32 + 0.005 + 8 * overhead_bytes / flat.size,
        "dictionary_points": len(dictionary),
        "max_coordinate_twice": int(np.max(np.abs(points))),
        "dictionary": dictionary,
        "indices": inverse,
        "gain_index": gain_index,
    }
    return result


def read_role(model: Path, layer: int, expert: int, role_name: str):
    header = model_header(model)
    names = [r[0] for r in ROLES]
    role, rows, cols = next(r for r in ROLES if r[0] == role_name)
    from fp4_entropy import decode_role
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:names.index(role_name)])
    offset = header["sections"]["experts"]["offset"] + (layer * 384 + expert) * 18800640 + role_offset
    with model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    scales, codes = decode_role(raw, rows, cols)
    values = FP4_VALUES[codes] * np.exp2(np.repeat(scales[..., None], 32, axis=-1).astype(np.float64) - 127)
    return values.reshape(-1), rows, cols


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen weight-only E8 lattice quantization on native DeepSeek FP4")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--steps", type=float, nargs="+", default=[0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    parser.add_argument("--targets", type=float, nargs="+", default=[1.65, 2.75])
    parser.add_argument("--gain-bits", type=int, default=4)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    weights, rows, cols = read_role(args.model, args.layer, args.expert, args.role)
    results = []
    started = time.monotonic()
    for step in args.steps:
        result = quantize(weights, step, args.gain_bits, args.rotate)
        public = {k: v for k, v in result.items() if k not in ("dictionary", "indices", "gain_index")}
        results.append(public)
        print(json.dumps(public), flush=True)
    targets = []
    for target in args.targets:
        feasible = [r for r in results if r["estimated_bpw"] <= target]
        targets.append({"target": target, **(min(feasible, key=lambda r: r["relative_mse"]) if feasible else {"error": "no candidate fits"})})
    output = {
        "layer": args.layer,
        "expert": args.expert,
        "role": args.role,
        "weights": weights.size,
        "candidates": results,
        "targets": targets,
        "elapsed_seconds": time.monotonic() - started,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"targets": targets, "elapsed_seconds": output["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
