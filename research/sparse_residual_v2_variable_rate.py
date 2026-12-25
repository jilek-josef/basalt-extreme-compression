#!/usr/bin/env python3
from __future__ import annotations

import argparse
import heapq
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from original_domain_search import hadamard_matrix, operators, residual_form
from rans import StaticModel
from stq import tensor_core_perm
from sparse_residual_screen import position_stream_size, quantize_int8

SELECTED_INDICES = (12051, 8298)
ROLE_NAMES = ("gate", "up", "down")
RANS_PRECISION = 12


def encode_rate_map(selection: np.ndarray, rate_count: int) -> bytes:
    selection = np.asarray(selection, dtype=np.uint16)
    counts = np.bincount(selection, minlength=rate_count)
    if counts.sum() > 65535:
        raise ValueError("rate map exceeds uint16 histogram counts")
    model = StaticModel(counts, RANS_PRECISION)
    return counts.astype("<u2").tobytes() + bytes([RANS_PRECISION]) + model.encode(selection)


def decode_rate_map(data: bytes, count: int, rate_count: int) -> np.ndarray:
    histogram_bytes = 2 * rate_count
    if len(data) < histogram_bytes + 1:
        raise ValueError("truncated rate map")
    counts = np.frombuffer(data[:histogram_bytes], dtype="<u2").astype(np.int64)
    precision = data[histogram_bytes]
    if counts.sum() != count:
        raise ValueError("rate map count mismatch")
    return StaticModel(counts, precision).decode(data[histogram_bytes + 1:], count)


def exact_option_deltas(residual: np.ndarray, suh: np.ndarray, svh: np.ndarray, row: int, col: int,
                        baseline_tile: np.ndarray, alternatives: np.ndarray) -> np.ndarray:
    left, right, a, b = operators(suh, svh, row, col)
    g = residual_form(residual, row, col, left, right)
    deltas = (alternatives - baseline_tile[None, :]).reshape(-1, 16, 16).astype(np.float64)
    ad = a[None, :, :] @ deltas
    db = deltas @ b[None, :, :]
    return 2 * np.sum(g[None, :, :] * deltas, axis=(1, 2)) + np.sum(ad * db, axis=(1, 2))


def all_exact_option_deltas(residual: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                            baseline_tiles: np.ndarray, alternatives: np.ndarray) -> np.ndarray:
    rows, cols = residual.shape
    tile_cols = cols // 16
    output = np.empty((len(baseline_tiles), len(alternatives)), dtype=np.float64)
    h = hadamard_matrix()
    for br in range(0, rows, 128):
        for bc in range(0, cols, 128):
            indices = np.asarray([((br // 16 + tr) * tile_cols + bc // 16 + tc)
                                  for tr in range(8) for tc in range(8)], dtype=np.int64)
            left = np.empty((64, 128, 16), dtype=np.float64)
            right = np.empty((64, 16, 128), dtype=np.float64)
            for p in range(64):
                tr, tc = divmod(p, 8)
                left[p] = suh[br:br + 128, None].astype(np.float64) * h[:, tr * 16:(tr + 1) * 16]
                right[p] = h[:, tc * 16:(tc + 1) * 16].T * svh[bc:bc + 128][None, :].astype(np.float64)
            a = left.transpose(0, 2, 1) @ left
            b = right @ right.transpose(0, 2, 1)
            block = residual[br:br + 128, bc:bc + 128]
            g = left.transpose(0, 2, 1) @ block @ right.transpose(0, 2, 1)
            delta = (alternatives[:, indices] - baseline_tiles[indices][None, :]).transpose(1, 0, 2)
            delta = delta.reshape(64, len(alternatives), 16, 16).astype(np.float64)
            ad = a[:, None, :, :] @ delta
            db = delta @ b[:, None, :, :]
            output[indices] = (2 * np.sum(g[:, None, :, :] * delta, axis=(2, 3))
                               + np.sum(ad * db, axis=(2, 3)))
    return output


def lagrangian_selection(deltas: np.ndarray, rates: np.ndarray, target_words: int) -> np.ndarray:
    slopes = -np.diff(deltas, axis=1) / np.diff(rates)[None, :]
    finite = slopes[np.isfinite(slopes) & (slopes > 0)]
    high = max(1.0, float(np.max(finite)) * 2 if finite.size else 1.0)
    low = 0.0
    selection = np.argmin(deltas, axis=1)
    for _ in range(60):
        middle = (low + high) / 2
        candidate = np.argmin(deltas + middle * rates[None, :], axis=1)
        words = int(rates[candidate].sum())
        if words > target_words:
            low = middle
        else:
            high = middle
            selection = candidate
    return selection


def repair_selection(selection: np.ndarray, deltas: np.ndarray, rates: np.ndarray,
                     target_words: int) -> np.ndarray:
    selection = selection.copy()
    tile_count, rate_count = deltas.shape
    current_words = int(rates[selection].sum())

    def push(tile: int, upgrade: bool, heap: list) -> None:
        current = int(selection[tile])
        best = None
        for option in range(rate_count):
            difference = int(rates[option] - rates[current])
            if (upgrade and difference <= 0) or (not upgrade and difference >= 0):
                continue
            ratio = float((deltas[tile, option] - deltas[tile, current]) / abs(difference))
            candidate = (ratio, tile, option, current)
            if best is None or candidate < best:
                best = candidate
        if best is not None:
            heapq.heappush(heap, best)

    def heap_for(upgrade: bool) -> list:
        heap = []
        for tile in range(tile_count):
            push(tile, upgrade, heap)
        return heap

    if current_words > target_words:
        heap = heap_for(False)
        while current_words > target_words and heap:
            _, tile, option, previous = heapq.heappop(heap)
            old = int(selection[tile])
            if old != previous or int(rates[option]) >= int(rates[old]):
                continue
            current_words += int(rates[option] - rates[old])
            selection[tile] = option
            push(tile, False, heap)
    elif current_words < target_words:
        heap = heap_for(True)
        while current_words < target_words and heap:
            _, tile, option, previous = heapq.heappop(heap)
            old = int(selection[tile])
            added = int(rates[option] - rates[old])
            if old != previous or added <= 0:
                continue
            if current_words + added > target_words:
                continue
            current_words += added
            selection[tile] = option
            push(tile, True, heap)
    if int(rates[selection].sum()) > target_words:
        raise AssertionError("rate repair failed")
    return selection


def optimize_selection(deltas: np.ndarray, rates: np.ndarray,
                       budget_bytes: int | None = None) -> tuple[np.ndarray, bytes, dict]:
    tile_count = len(deltas)
    if not len(rates):
        raise ValueError("rate alphabet must not be empty")
    baseline = len(rates) // 2
    base_bytes = tile_count * 2 * int(rates[baseline]) if budget_bytes is None else budget_bytes
    map_data = encode_rate_map(np.full(tile_count, baseline, dtype=np.int64), len(rates))
    best = None
    for _ in range(6):
        target_words = (base_bytes - len(map_data)) // 2
        selection = lagrangian_selection(deltas, rates, target_words)
        selection = repair_selection(selection, deltas, rates, target_words)
        map_data = encode_rate_map(selection, len(rates))
        total_bytes = 2 * int(rates[selection].sum()) + len(map_data)
        if total_bytes > base_bytes:
            continue
        predicted = float(deltas[np.arange(tile_count), selection].sum())
        if best is None or predicted < best[2]:
            best = (selection.copy(), map_data, predicted)
        if total_bytes == base_bytes:
            break
    if best is None:
        raise RuntimeError("could not fit variable-rate candidate")
    selection, map_data, predicted = best
    total_bytes = 2 * int(rates[selection].sum()) + len(map_data)
    info = {
        "map_bytes": len(map_data),
        "trellis_bytes": 2 * int(rates[selection].sum()),
        "sample_bytes": total_bytes,
        "sample_baseline_bytes": base_bytes,
        "slack_bytes": base_bytes - total_bytes,
        "predicted_sse_change": predicted,
        "rate_counts": {str(int(rate)): int(np.sum(selection == i)) for i, rate in enumerate(rates)},
        "mean_rate_n": float(np.mean(rates[selection])),
    }
    return selection, map_data, info


def exact_correction_option(original: np.ndarray, baseline_public: np.ndarray, count: int) -> dict:
    if count == 0:
        return {"count": 0, "correction_bytes": 0, "sse_reduction": 0.0,
                "positions": np.empty(0, dtype=np.int64), "values": np.empty(0, dtype=np.float32)}
    residual = (original - baseline_public).ravel()
    scale, codes, decoded = quantize_int8(residual)
    gains = 2.0 * residual.astype(np.float64) * decoded.astype(np.float64) - decoded.astype(np.float64) ** 2
    positions = np.argpartition(gains, -count)[-count:]
    positions = np.sort(positions.astype(np.int64))
    rice_bits, position_bytes = position_stream_size(positions, residual.size)
    selected = gains[positions]
    return {
        "count": count,
        "correction_bytes": position_bytes + count + 2,
        "position_bytes": position_bytes,
        "value_bytes": count,
        "scale_bytes": 2,
        "rice_bits": rice_bits,
        "value_scale": float(scale),
        "sse_reduction": float(selected.sum()),
        "positions": positions,
        "values": decoded[positions],
    }


def evaluate_role(role: dict, rates: np.ndarray, tile_count: int, workers: int,
                  correction_counts: tuple[int, ...] = ()) -> dict:
    started = time.monotonic()
    original = role["original"]
    rows, cols = original.shape
    total_tiles = len(role["tiles"])
    indices = (np.arange(total_tiles) if tile_count == 0 else
               np.linspace(0, total_tiles - 1, tile_count, dtype=np.int64))
    if len(np.unique(indices)) != len(indices):
        raise ValueError("sample tile indices are not unique")
    permutation = tensor_core_perm()
    permuted = role["tiles"][:, permutation]
    baseline_states = encode(permuted, 28, 64, workers)
    baseline_tiles = decode_states(baseline_states, 28)
    baseline_inner = untile(baseline_tiles, rows, cols)
    baseline_public = inverse_regularize(baseline_inner, role["suh"], role["svh"])
    baseline_metrics = reconstruction_metrics(original, baseline_public)
    baseline_mse = float(np.mean((baseline_public.astype(np.float64) - original.astype(np.float64)) ** 2))
    residual = baseline_public.astype(np.float64) - original.astype(np.float64)
    baseline_seconds = time.monotonic() - started
    alternatives_started = time.monotonic()
    alternatives = [baseline_tiles[indices] if rate == 28 else
                    decode_states(encode(permuted[indices], int(rate), 64, workers), int(rate))
                    for rate in rates]
    alternatives = np.asarray(alternatives)
    alternatives_seconds = time.monotonic() - alternatives_started
    scoring_started = time.monotonic()
    if tile_count == 0:
        deltas = all_exact_option_deltas(residual, role["suh"], role["svh"], baseline_tiles, alternatives)
    else:
        deltas = np.empty((len(indices), len(rates)), dtype=np.float64)
        for sample, tile_index in enumerate(indices):
            row = int((tile_index // (cols // 16)) * 16)
            col = int((tile_index % (cols // 16)) * 16)
            deltas[sample] = exact_option_deltas(residual, role["suh"], role["svh"], row, col,
                                                 baseline_tiles[tile_index], alternatives[:, sample])
    scoring_seconds = time.monotonic() - scoring_started
    selection_started = time.monotonic()
    sample_baseline_bytes = len(indices) * 56
    correction_header_bytes = 1 if correction_counts else 0

    def select(deltas_now: np.ndarray, correction: dict):
        selection_now, map_now, info = optimize_selection(
            deltas_now, rates, sample_baseline_bytes - correction["correction_bytes"] - correction_header_bytes)
        variable_predicted = info["predicted_sse_change"]
        info["variable_predicted_sse_change"] = variable_predicted
        info["predicted_sse_change"] = variable_predicted - correction["sse_reduction"]
        info["sample_bytes"] += correction["correction_bytes"] + correction_header_bytes
        info["correction_header_bytes"] = correction_header_bytes
        info["sample_baseline_bytes"] = sample_baseline_bytes
        info["slack_bytes"] = sample_baseline_bytes - info["sample_bytes"]
        info.update({key: value for key, value in correction.items() if key not in ("positions", "values")})
        return selection_now, map_now, info

    def reconstruct(selection_now: np.ndarray, correction: dict):
        tiles_now = baseline_tiles.copy()
        tiles_now[indices] = alternatives[selection_now, np.arange(len(indices))]
        public_now = inverse_regularize(untile(tiles_now, rows, cols), role["suh"], role["svh"])
        if correction["count"]:
            public_now = public_now.copy()
            public_now.ravel()[correction["positions"]] += correction["values"]
        metrics_now = reconstruction_metrics(original, public_now)
        mse_now = float(np.mean((public_now.astype(np.float64) - original.astype(np.float64)) ** 2))
        return public_now, metrics_now, mse_now

    best = None
    allocation_results = []
    for count in (0,) + correction_counts:
        correction = exact_correction_option(original, baseline_public, count)
        selection, map_data, rate_info = select(deltas, correction)
        public_now, metrics_now, mse_now = reconstruct(selection, correction)
        allocation_results.append({"count": count, "relative_mse": metrics_now["relative_mse"],
                                   "cosine": metrics_now["cosine"], "slack_bytes": rate_info["slack_bytes"],
                                   "rate_counts": rate_info["rate_counts"]})
        if best is None or metrics_now["relative_mse"] < best[5]["relative_mse"]:
            best = (selection, map_data, rate_info, correction, public_now, metrics_now, mse_now)
    refinement_results = []
    for iteration in range(2 if tile_count == 0 else 0):
        selection, map_data, rate_info, correction, candidate_public, candidate_metrics, candidate_mse = best
        current_tiles = alternatives[selection, np.arange(len(indices))]
        current_deltas = all_exact_option_deltas(candidate_public.astype(np.float64) - original.astype(np.float64),
                                                 role["suh"], role["svh"], current_tiles, alternatives)
        new_selection, new_map, new_info = select(current_deltas, correction)
        public_now, metrics_now, mse_now = reconstruct(new_selection, correction)
        refinement_results.append({"iteration": iteration + 1, "relative_mse": metrics_now["relative_mse"],
                                   "cosine": metrics_now["cosine"], "slack_bytes": new_info["slack_bytes"]})
        if metrics_now["relative_mse"] >= candidate_metrics["relative_mse"]:
            break
        best = (new_selection, new_map, new_info, correction, public_now, metrics_now, mse_now)
    selection, map_data, rate_info, correction, candidate_public, candidate_metrics, candidate_mse = best
    selection_seconds = time.monotonic() - selection_started
    baseline_bytes = total_tiles * 56 + role["suh"].nbytes + role["svh"].nbytes
    candidate_bytes = baseline_bytes + rate_info["sample_bytes"] - rate_info["sample_baseline_bytes"]
    decoded_map = decode_rate_map(map_data, len(selection), len(rates))
    np.testing.assert_array_equal(decoded_map, selection)
    equal_rate = candidate_bytes <= baseline_bytes
    result = {
        "role": role["role"],
        "rates": rates.tolist(),
        "modified_tiles": len(indices),
        "total_tiles": total_tiles,
        "baseline_full_pin_mse": baseline_mse,
        "baseline_full_pin_relative_mse": baseline_metrics["relative_mse"],
        "baseline_full_pin_cosine": baseline_metrics["cosine"],
        "cached_shortened_relative_mse": role["pair1_relative_mse"],
        "candidate_mse": candidate_mse,
        "candidate_relative_mse": candidate_metrics["relative_mse"],
        "candidate_cosine": candidate_metrics["cosine"],
        "actual_sse_change": (candidate_metrics["relative_mse"] - baseline_metrics["relative_mse"]) *
                             float(np.sum(original.astype(np.float64) ** 2)),
        "baseline_bytes": baseline_bytes,
        "candidate_bytes": candidate_bytes,
        "candidate_effective_bpw": 8.0 * candidate_bytes / original.size,
        "equal_or_lower_than_full_pin_n28": equal_rate,
        "beats_full_pin_n28_at_equal_or_lower_rate": bool(
            equal_rate and candidate_metrics["relative_mse"] < baseline_metrics["relative_mse"]),
        "relative_mse_reduction_vs_full_pin": 1 - candidate_metrics["relative_mse"] / baseline_metrics["relative_mse"],
        "allocation_results": allocation_results,
        "refinement_results": refinement_results,
        **rate_info,
        "baseline_seconds": baseline_seconds,
        "alternatives_seconds": alternatives_seconds,
        "scoring_seconds": scoring_seconds,
        "selection_seconds": selection_seconds,
        "elapsed_seconds": time.monotonic() - started,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact-original-error variable-rate full-pass PAIR1 screen")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--roles", default="gate,up,down")
    parser.add_argument("--rates", default="24,26,28,30,32,34,36,38")
    parser.add_argument("--tiles", type=int, default=256, help="sampled tiles per role; 0 means complete matrices")
    parser.add_argument("--corrections", default="", help="comma-separated full-matrix correction counts to jointly optimize")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    roles = tuple(role for role in ROLE_NAMES if role in args.roles.split(","))
    rates = np.asarray([int(value) for value in args.rates.split(",")], dtype=np.int64)
    correction_counts = tuple(int(value) for value in args.corrections.split(",") if value)
    if (not indices or any(index not in SELECTED_INDICES for index in indices) or not roles or args.tiles < 0
            or args.workers <= 0 or 28 not in rates or np.any(rates < 24) or np.any(rates > 64)
            or np.any(rates % 2) or np.any(np.diff(rates) <= 0) or any(count <= 0 for count in correction_counts)
            or len(set(correction_counts)) != len(correction_counts) or (correction_counts and args.tiles != 0)):
        parser.error("invalid indices, roles, rates, tiles, corrections, or workers")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            if role["role"] not in roles:
                continue
            row = evaluate_role(role, rates, args.tiles, args.workers, correction_counts)
            row.update({"index": index, "layer": index // 384, "expert": index % 384})
            results.append(row)
            print(json.dumps(row), flush=True)
    output = {
        "method": "Full-pass PAIR1 variable-rate allocation with exact original-weight scoring and iterative re-scoring",
        "indices": indices,
        "roles": list(roles),
        "rates": rates.tolist(),
        "tiles_per_role": args.tiles,
        "correction_counts_per_role": list(correction_counts),
        "complete_matrices": args.tiles == 0,
        "activation_calibration": False,
        "text_calibration": False,
        "routing_calibration": False,
        "backend": "cpu",
        "rate_map": "rANS precision 12, uint16 raw histogram per role, one-byte precision, actual payload and padding counted",
        "correction_format": "Optional joint bundles: exact quantized SSE-gain ranking, Rice positions, int8 values, FP16 scale and one-byte count header per role",
        "selection": "Lagrangian initialization, exact-score gain-per-word repair, measured allocation choice, up to two full-matrix re-scoring passes; no optimality claim",
        "baseline": "full closing-state PAIR1 n=28, pin_pass=64",
        "any_equal_or_lower_rate_win": any(row["beats_full_pin_n28_at_equal_or_lower_rate"] for row in results),
        "results": results,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Rate-option scores are exact at the current candidate; measured acceptance and iterative re-scoring address Hadamard interactions without a joint optimality proof.",
            "Sampled runs modify only the selected tiles; full-matrix runs are required for a general per-role conclusion.",
            "Variable-rate tiles require a rate-map-aware research decoder.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
