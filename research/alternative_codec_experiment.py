#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import EXPERT_WEIGHTS, model_header
from lattice_weight_codec import (ALPHABET, coordinate_histogram, decode_coordinates, decode_lattice_points,
                                  decode_vectors, encode_coordinates, encode_vectors, entropy_bits,
                                  ideal_coordinate_bpw, lattice_points, vector_dictionary)
from rans import StaticModel

TARGET_BPW = 1.7600694444444445
INDICES = (12051, 8298)
BINS = 256
CLIP = 8.0


def metadata_bytes(rows: int, cols: int, kind: str, levels: int = 0) -> int:
    common = 2 * (rows + cols) + 2 * ALPHABET + 16
    if kind in ("d4", "e8"):
        return common + 2
    return common + 2 * levels + 2 * (levels - 1)


def normalized_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    original = np.asarray(original).ravel()
    reconstructed = np.asarray(reconstructed).ravel()
    return float(np.mean((reconstructed.astype(np.float64) - original.astype(np.float64)) ** 2) /
                 np.mean(original.astype(np.float64) ** 2))


def public_metrics(role: dict, reconstructed: np.ndarray) -> dict:
    original64 = role["original"].astype(np.float64)
    delta = reconstructed.astype(np.float64) - original64
    return {**reconstruction_metrics(role["original"], reconstructed),
            "absolute_mse": float(np.mean(delta * delta)),
            "original_mean_square": float(np.mean(original64 * original64))}


def reconstruct_role(role: dict, flat_tiles: np.ndarray) -> np.ndarray:
    rows, cols = role["original"].shape
    inner = untile(flat_tiles.reshape(role["tiles"].shape).astype(np.float32), rows, cols)
    return inverse_regularize(inner, role["suh"], role["svh"])


def lattice_screen(role: dict, family: str, tiles: np.ndarray, steps: np.ndarray) -> dict:
    rows, cols = role["original"].shape
    full_weights = role["tiles"].size
    overhead = metadata_bytes(rows, cols, family)
    flat = tiles.ravel()
    candidates = []
    for step in steps:
        points = lattice_points(flat, family, float(step))
        decoded = decode_lattice_points(points, family, float(step))
        candidates.append({"step": float(step),
                           "ideal_bpw": ideal_coordinate_bpw(points, full_weights, overhead),
                           "sample_normalized_relative_mse": normalized_mse(flat, decoded)})
    feasible = [c for c in candidates if c["ideal_bpw"] <= TARGET_BPW]
    selected = min(feasible, key=lambda c: c["sample_normalized_relative_mse"]) if feasible else None
    return {"family": family, "overhead_bytes_per_full_matrix": overhead,
            "candidates": candidates, "selected": selected}


def vector_overhead(rows: int, cols: int, codebook_size: int, dimension: int) -> int:
    return 2 * (rows + cols) + 16 + 2 + codebook_size * (dimension + 4)


def vector_candidate(family: str, flat: np.ndarray, full_weights: int, rows: int, cols: int,
                     step: float) -> dict | None:
    base_family = family[:2]
    points = lattice_points(flat, base_family, step)
    try:
        dictionary, _, counts = vector_dictionary(points)
    except ValueError:
        return None
    dimension = points.shape[1]
    overhead = vector_overhead(rows, cols, len(dictionary), dimension)
    decoded = decode_lattice_points(points, base_family, step)
    return {"step": step, "ideal_bpw": entropy_bits(counts) / points.size + 8 * overhead / full_weights,
            "sample_normalized_relative_mse": normalized_mse(flat, decoded),
            "codebook_points": len(dictionary), "overhead_bytes": overhead}


def vector_screen(role: dict, family: str, tiles: np.ndarray, steps: np.ndarray) -> dict:
    rows, cols = role["original"].shape
    flat = tiles.ravel()
    candidates = [result for step in steps if (result := vector_candidate(
        family, flat, role["tiles"].size, rows, cols, float(step))) is not None]
    feasible = [c for c in candidates if c["ideal_bpw"] <= TARGET_BPW]
    selected = min(feasible, key=lambda c: c["sample_normalized_relative_mse"]) if feasible else None
    return {"family": family, "candidates": candidates, "selected": selected}


def binned_moments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    indices = np.clip(np.floor((flat + CLIP) * (BINS / (2 * CLIP))).astype(np.int64), 0, BINS - 1)
    counts = np.bincount(indices, minlength=BINS).astype(np.int64)
    sums = np.bincount(indices, weights=flat, minlength=BINS)
    squares = np.bincount(indices, weights=flat * flat, minlength=BINS)
    return indices, counts, sums, squares


def lloyd_max_at_penalty(counts: np.ndarray, sums: np.ndarray, squares: np.ndarray,
                         levels: int, penalty: float) -> dict:
    count_prefix = np.concatenate(([0], np.cumsum(counts)))
    sum_prefix = np.concatenate(([0.0], np.cumsum(sums)))
    square_prefix = np.concatenate(([0.0], np.cumsum(squares)))
    previous = np.full(BINS + 1, np.inf)
    previous[0] = 0.0
    parents = np.full((levels + 1, BINS + 1), -1, dtype=np.int16)
    for level in range(1, levels + 1):
        current = np.full(BINS + 1, np.inf)
        for end in range(level, BINS + 1):
            starts = np.arange(level - 1, end)
            n = count_prefix[end] - count_prefix[starts]
            s = sum_prefix[end] - sum_prefix[starts]
            ss = square_prefix[end] - square_prefix[starts]
            cost = ss - np.divide(s * s, n, out=np.zeros_like(s), where=n > 0)
            entropy = np.where(n > 0, -n * np.log(np.maximum(n, 1)), 0.0)
            scores = previous[starts] + cost + penalty * entropy
            scores[n <= 0] = np.inf
            choice = int(np.argmin(scores))
            current[end] = scores[choice]
            parents[level, end] = starts[choice]
        previous = current
    if not np.isfinite(previous[BINS]):
        raise RuntimeError("Lloyd-Max dynamic program failed")
    starts = []
    end = BINS
    for level in range(levels, 0, -1):
        start = int(parents[level, end])
        if level > 1:
            starts.append(start)
        end = start
    starts.reverse()
    boundaries = [0] + starts + [BINS]
    cell_counts = np.diff(count_prefix[boundaries]).astype(np.int64)
    cell_sums = np.diff(sum_prefix[boundaries])
    centers = (cell_sums / cell_counts).astype(np.float16)
    return {"starts": starts, "counts": cell_counts, "centers": centers}


def lloyd_max_candidates(values: np.ndarray, full_weights: int, overhead: int,
                         levels: int = 8, iterations: int = 18) -> list[dict]:
    indices, counts, sums, squares = binned_moments(values)
    sample_weights = counts.sum()
    solutions = {}

    def evaluate(penalty: float) -> dict:
        quantizer = lloyd_max_at_penalty(counts, sums, squares, levels, penalty)
        key = tuple(quantizer["starts"])
        rate = (entropy_bits(quantizer["counts"]) / sample_weights + 8 * overhead / full_weights)
        cells = np.searchsorted(np.asarray(quantizer["starts"]), indices, side="right")
        reconstructed = quantizer["centers"][cells].astype(np.float64)
        result = {"penalty": penalty, "ideal_bpw": rate,
                  "sample_normalized_relative_mse": normalized_mse(values, reconstructed),
                  "starts": quantizer["starts"], "counts": quantizer["counts"],
                  "centers": quantizer["centers"]}
        solutions[key] = result
        return result

    low = 0.0
    high = 1e-4
    evaluate(low)
    while evaluate(high)["ideal_bpw"] > TARGET_BPW:
        high *= 2
        if high > 100:
            raise RuntimeError("cannot reach Lloyd-Max target rate")
    for _ in range(iterations):
        middle = (low + high) / 2
        if evaluate(middle)["ideal_bpw"] > TARGET_BPW:
            low = middle
        else:
            high = middle
    feasible = [candidate for candidate in solutions.values() if candidate["ideal_bpw"] <= TARGET_BPW]
    feasible.sort(key=lambda c: c["sample_normalized_relative_mse"])
    return feasible


def public_lloyd_candidate(candidate: dict) -> dict:
    return {"penalty": candidate["penalty"], "ideal_bpw": candidate["ideal_bpw"],
            "sample_normalized_relative_mse": candidate["sample_normalized_relative_mse"],
            "starts": candidate["starts"], "counts": candidate["counts"].tolist(),
            "centers": candidate["centers"].astype(float).tolist()}


def lloyd_max_screen(role: dict, tiles: np.ndarray) -> dict:
    rows, cols = role["original"].shape
    overhead = metadata_bytes(rows, cols, "lloyd_max", 8)
    feasible = lloyd_max_candidates(tiles, role["tiles"].size, overhead)
    return {"family": "lloyd_max", "levels": 8, "bins": BINS, "clip": CLIP,
            "overhead_bytes_per_full_matrix": overhead,
            "evaluated_feasible": [public_lloyd_candidate(c) for c in feasible],
            "selected": public_lloyd_candidate(feasible[0]) if feasible else None}


def lattice_full(role: dict, family: str, steps: np.ndarray, evaluations: int) -> dict:
    rows, cols = role["original"].shape
    weights = role["tiles"].size
    overhead = metadata_bytes(rows, cols, family)
    flat = role["tiles"].ravel()
    candidates = []
    for step in steps:
        points = lattice_points(flat, family, float(step))
        decoded = decode_lattice_points(points, family, float(step))
        candidates.append({"step": float(step),
                           "ideal_bpw": ideal_coordinate_bpw(points, weights, overhead),
                           "normalized_relative_mse": normalized_mse(flat, decoded)})
    feasible = [c for c in candidates if c["ideal_bpw"] <= TARGET_BPW]
    feasible.sort(key=lambda c: c["normalized_relative_mse"])
    attempts = []
    best = None
    for candidate in feasible[:evaluations]:
        step = candidate["step"]
        points = lattice_points(flat, family, step)
        stream, frequencies = encode_coordinates(points)
        bpw = 8 * (len(stream) + overhead) / weights
        attempt = {**candidate, "actual_bpw": bpw, "stream_bytes": len(stream),
                   "frequency_bytes": frequencies.nbytes, "scale_step_header_bytes": overhead - frequencies.nbytes}
        if bpw <= TARGET_BPW:
            decoded = decode_lattice_points(points, family, step)
            public = reconstruct_role(role, decoded)
            attempt.update(public_metrics(role, public))
            if best is None or attempt["relative_mse"] < best["relative_mse"]:
                best = attempt
        attempts.append(attempt)
    if best is None:
        return {"family": family, "candidates": candidates, "attempts": attempts, "selected": None}
    step = best["step"]
    points = lattice_points(flat, family, step)
    stream, frequencies = encode_coordinates(points)
    restored = decode_coordinates(stream, frequencies, points.size, points.shape)
    if not np.array_equal(points, restored):
        raise AssertionError("lattice rANS round trip failed")
    best["rans_round_trip_verified"] = True
    best["coordinate_entropy_bpw"] = entropy_bits(coordinate_histogram(points)) / weights
    best["beats_pair1_mse"] = best["relative_mse"] < role["pair1_relative_mse"]
    return {"family": family, "overhead_bytes": overhead, "candidates": candidates,
            "attempts": attempts, "selected": best}


def vector_full(role: dict, family: str, steps: np.ndarray, evaluations: int) -> dict:
    rows, cols = role["original"].shape
    weights = role["tiles"].size
    flat = role["tiles"].ravel()
    base_family = family[:2]
    candidates = [result for step in steps if (result := vector_candidate(
        family, flat, weights, rows, cols, float(step))) is not None]
    for candidate in candidates:
        candidate["normalized_relative_mse"] = candidate.pop("sample_normalized_relative_mse")
    feasible = [c for c in candidates if c["ideal_bpw"] <= TARGET_BPW]
    feasible.sort(key=lambda c: c["normalized_relative_mse"])
    attempts = []
    best = None
    for candidate in feasible[:evaluations]:
        step = candidate["step"]
        points = lattice_points(flat, base_family, step)
        stream, dictionary, frequencies = encode_vectors(points)
        overhead = vector_overhead(rows, cols, len(dictionary), points.shape[1])
        bpw = 8 * (len(stream) + overhead) / weights
        attempt = {**candidate, "actual_bpw": bpw, "stream_bytes": len(stream),
                   "dictionary_bytes": dictionary.nbytes, "frequency_bytes": frequencies.nbytes,
                   "scale_step_header_bytes": overhead - dictionary.nbytes - frequencies.nbytes}
        if bpw <= TARGET_BPW:
            decoded = decode_lattice_points(points, base_family, step)
            public = reconstruct_role(role, decoded)
            attempt.update(public_metrics(role, public))
            if best is None or attempt["relative_mse"] < best["relative_mse"]:
                best = attempt
        attempts.append(attempt)
    if best is None:
        return {"family": family, "candidates": candidates, "attempts": attempts, "selected": None}
    points = lattice_points(flat, base_family, best["step"])
    stream, dictionary, frequencies = encode_vectors(points)
    restored = decode_vectors(stream, dictionary, frequencies, len(points), points.shape[1])
    if not np.array_equal(points, restored):
        raise AssertionError("vector lattice rANS round trip failed")
    best["rans_round_trip_verified"] = True
    best["vector_entropy_bpw"] = entropy_bits(vector_dictionary(points)[2]) / weights
    best["beats_pair1_mse"] = best["relative_mse"] < role["pair1_relative_mse"]
    return {"family": family, "candidates": candidates, "attempts": attempts, "selected": best}


def lloyd_max_full(role: dict, evaluations: int) -> dict:
    rows, cols = role["original"].shape
    weights = role["tiles"].size
    overhead = metadata_bytes(rows, cols, "lloyd_max", 8)
    flat = role["tiles"].ravel()
    feasible = lloyd_max_candidates(flat, weights, overhead)
    attempts = []
    best = None
    for candidate in feasible[:evaluations]:
        counts = np.zeros(ALPHABET, dtype=np.int64)
        counts[:8] = candidate["counts"]
        model = StaticModel(counts)
        indices, _, _, _ = binned_moments(flat)
        cells = np.searchsorted(np.asarray(candidate["starts"]), indices, side="right").astype(np.uint16)
        stream = model.encode(cells)
        frequencies = model.freq.astype("<u2")
        bpw = 8 * (len(stream) + overhead) / weights
        attempt = {**public_lloyd_candidate(candidate), "actual_bpw": bpw,
                   "stream_bytes": len(stream), "frequency_bytes": frequencies.nbytes,
                   "scale_codebook_header_bytes": overhead - frequencies.nbytes}
        if bpw <= TARGET_BPW:
            decoded = candidate["centers"][cells].astype(np.float32)
            public = reconstruct_role(role, decoded)
            attempt.update(public_metrics(role, public))
            if best is None or attempt["relative_mse"] < best["relative_mse"]:
                best = attempt
        attempts.append(attempt)
    if best is None:
        return {"family": "lloyd_max", "attempts": attempts, "selected": None}
    candidate = next(c for c in feasible if c["starts"] == best["starts"])
    counts = np.zeros(ALPHABET, dtype=np.int64)
    counts[:8] = candidate["counts"]
    model = StaticModel(counts)
    indices, _, _, _ = binned_moments(flat)
    cells = np.searchsorted(np.asarray(candidate["starts"]), indices, side="right").astype(np.uint16)
    stream = model.encode(cells)
    restored = model.decode(stream, weights)
    if not np.array_equal(cells, restored):
        raise AssertionError("Lloyd-Max rANS round trip failed")
    best["rans_round_trip_verified"] = True
    best["symbol_entropy_bpw"] = entropy_bits(counts) / weights
    best["beats_pair1_mse"] = best["relative_mse"] < role["pair1_relative_mse"]
    return {"family": "lloyd_max", "levels": 8, "bins": BINS, "clip": CLIP,
            "overhead_bytes": overhead, "attempts": attempts, "selected": best}


def sample_tiles(tiles: np.ndarray, maximum: int) -> np.ndarray:
    if len(tiles) <= maximum:
        return tiles
    return tiles[np.linspace(0, len(tiles) - 1, maximum, dtype=np.int64)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded weight-only lattice and entropy-constrained scalar codec experiment")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--mode", choices=("screen", "full"), required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=list(INDICES))
    parser.add_argument("--candidates", nargs="+", choices=("d4", "e8", "d4v", "e8v", "lloyd_max"),
                        default=["d4v", "e8v", "lloyd_max"])
    parser.add_argument("--sample-tiles", type=int, default=512)
    parser.add_argument("--evaluations", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_tiles <= 0 or args.evaluations <= 0:
        parser.error("sample and evaluation counts must be positive")
    started = time.monotonic()
    expert_offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    step_grids = {
        "d4": np.linspace(0.60, 1.60, 26 if args.mode == "screen" else 41),
        "e8": np.linspace(1.20, 3.40, 23 if args.mode == "screen" else 45),
        "d4v": np.linspace(0.60, 1.80, 25) if args.mode == "screen" else np.linspace(0.80, 1.60, 17),
        "e8v": np.linspace(0.80, 3.20, 25) if args.mode == "screen" else np.linspace(1.35, 2.10, 16),
    }
    output = {"experiment": "Non-PAIR1 weight-only MSE-first alternative codec research",
              "mode": args.mode, "indices": args.indices, "target_bpw": TARGET_BPW,
              "pair1": {"rate_n": 28, "effective_bpw": TARGET_BPW},
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "per_expert_bespoke_rules": False,
              "rate_accounting": "Measured static rANS stream plus frequencies, FP16 row/column scales, per-matrix FP16 lattice step or Lloyd-Max centers/uint16 boundaries, and 16 header bytes per matrix. Coordinate codecs transmit uint16[256] frequencies. Vector codecs use precision-16 rANS and transmit an int8[dictionary_size,dimension] point dictionary plus one uint32 frequency per dictionary point.",
              "lattice_math": "D4={integer 4-vectors with even coordinate sum}; E8=D8 union (D8+1/2^8). Exact nearest-point encoding and one transmitted lattice step per matrix. d4/e8 entropy-code integer coordinates independently; d4v/e8v entropy-code whole-vector dictionary indices.",
              "lloyd_max_math": "Eight-cell entropy-constrained Lloyd-Max quantizer on the same orthogonal normalized coefficients. Dynamic programming minimizes empirical squared error plus lambda times empirical symbol entropy over 256 fixed bins; FP16 centroids and bin boundaries are transmitted.",
              "idealized_gaussian_reference": {"formula": "D/sigma^2=2^(-2R)",
                                                "relative_mse_at_1.75_bpw": 2 ** -3.5,
                                                "relative_mse_at_target_bpw": 2 ** (-2 * TARGET_BPW),
                                                "status": "Shannon rate-distortion bound for an iid Gaussian source, not a rigorous bound for these deterministic model weights."},
              "experts": []}
    for index in args.indices:
        roles = load_expert(args.model, expert_offset, cache, index, 28, True)
        expert_result = {"index": index, "layer": index // 384, "expert": index % 384, "roles": []}
        for role in roles:
            role_result = {"role": role["role"], "rows": role["original"].shape[0],
                           "cols": role["original"].shape[1],
                           "pair1_relative_mse": role["pair1_relative_mse"],
                           "pair1_cosine": role["pair1_cosine"], "methods": []}
            tiles = sample_tiles(role["tiles"], args.sample_tiles) if args.mode == "screen" else role["tiles"]
            for family in args.candidates:
                if args.mode == "screen":
                    if family == "lloyd_max":
                        result = lloyd_max_screen(role, tiles)
                    elif family.endswith("v"):
                        result = vector_screen(role, family, tiles, step_grids[family])
                    else:
                        result = lattice_screen(role, family, tiles, step_grids[family])
                else:
                    if family == "lloyd_max":
                        result = lloyd_max_full(role, args.evaluations)
                    elif family.endswith("v"):
                        result = vector_full(role, family, step_grids[family], args.evaluations)
                    else:
                        result = lattice_full(role, family, step_grids[family], args.evaluations)
                role_result["methods"].append(result)
                print(json.dumps({"index": index, "role": role["role"], "method": family,
                                  "selected": result["selected"]}), flush=True)
            expert_result["roles"].append(role_result)
        if args.mode == "full":
            for family in args.candidates:
                selected = [next(m for m in r["methods"] if m["family"] == family)["selected"]
                            for r in expert_result["roles"]]
                if all(selected):
                    expert_result.setdefault("method_means", {})[family] = {
                        "mean_relative_mse": float(np.mean([s["relative_mse"] for s in selected])),
                        "mean_cosine": float(np.mean([s["cosine"] for s in selected])),
                        "mean_actual_bpw": float(np.mean([s["actual_bpw"] for s in selected])),
                        "mean_pair1_relative_mse": float(np.mean([r["pair1_relative_mse"] for r in expert_result["roles"]])),
                        "all_roles_beat_pair1_mse": all(s["beats_pair1_mse"] for s in selected)}
        output["experts"].append(expert_result)
    output["elapsed_seconds"] = time.monotonic() - started
    output["limitations"] = [
        "Two experts only; no full-model, generation-quality, or decoder-throughput validation.",
        "No rigorous model-specific rate-distortion lower bound or global-optimality claim is established.",
        "Screen rates are empirical entropies with full-matrix side information; full rates use measured rANS streams."
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "elapsed_seconds": output["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
