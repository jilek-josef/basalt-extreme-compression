#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from fp4_entropy import EXPERT_WEIGHTS, model_header
from stq_datafree import TileEncoder, all_tiles, global_scale, regularize

SELECTED_INDICES = (12051, 8298)
ROLE_NAMES = ("gate", "up", "down")
GLOBAL_COUNTS = {
    28: (4096, 16384, 65536, 131072),
    26: (32768, 65536, 81920, 90112, 98304),
}


class BitWriter:
    def __init__(self) -> None:
        self.data = bytearray()
        self.accumulator = 0
        self.bit_count = 0
        self.total_bits = 0

    def write(self, value: int, count: int) -> None:
        if count < 0 or value < 0 or (count < value.bit_length()):
            raise ValueError("invalid bit write")
        self.accumulator |= value << self.bit_count
        self.bit_count += count
        self.total_bits += count
        while self.bit_count >= 8:
            self.data.append(self.accumulator & 255)
            self.accumulator >>= 8
            self.bit_count -= 8

    def finish(self) -> bytes:
        if self.bit_count:
            self.data.append(self.accumulator & 255)
            self.accumulator = 0
            self.bit_count = 0
        return bytes(self.data)


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0

    def read(self, count: int) -> int:
        value = 0
        for i in range(count):
            byte = self.position // 8
            bit = self.position % 8
            if byte >= len(self.data):
                raise ValueError("truncated bitstream")
            value |= ((self.data[byte] >> bit) & 1) << i
            self.position += 1
        return value


def sorted_gaps(positions: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.int64)
    if positions.ndim != 1 or np.any(positions < 0) or (len(positions) > 1 and np.any(np.diff(positions) <= 0)):
        raise ValueError("positions must be sorted, unique, and nonnegative")
    return np.diff(np.concatenate((np.array([-1], dtype=np.int64), positions))) - 1


def rice_parameter(gaps: np.ndarray, universe: int) -> tuple[int, int]:
    best = None
    for rice_bits in range(max(1, universe.bit_length())):
        bits = int(np.sum(gaps >> rice_bits, dtype=np.int64)) + len(gaps) * (rice_bits + 1)
        candidate = (bits, rice_bits)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("empty gaps")
    return best[1], best[0]


def encode_positions(positions: np.ndarray, universe: int) -> bytes:
    if len(positions) == 0:
        return b""
    if positions[-1] >= universe:
        raise ValueError("position outside universe")
    gaps = sorted_gaps(positions)
    rice_bits, expected_bits = rice_parameter(gaps, universe)
    writer = BitWriter()
    for gap in gaps:
        value = int(gap)
        writer.write(1 << (value >> rice_bits), (value >> rice_bits) + 1)
        if rice_bits:
            writer.write(value & ((1 << rice_bits) - 1), rice_bits)
    if writer.total_bits != expected_bits:
        raise AssertionError("Rice bit count mismatch")
    return bytes([rice_bits]) + writer.finish()


def decode_positions(data: bytes, count: int, universe: int) -> np.ndarray:
    if count == 0:
        if data:
            raise ValueError("nonempty empty-position stream")
        return np.empty(0, dtype=np.int64)
    if not data or data[0] >= max(1, universe.bit_length()):
        raise ValueError("invalid Rice parameter")
    rice_bits = data[0]
    reader = BitReader(data[1:])
    positions = np.empty(count, dtype=np.int64)
    previous = -1
    for i in range(count):
        quotient = 0
        while reader.read(1) == 0:
            quotient += 1
        gap = (quotient << rice_bits) | reader.read(rice_bits)
        previous += gap + 1
        if previous >= universe:
            raise ValueError("decoded position outside universe")
        positions[i] = previous
    if (reader.position + 7) // 8 != len(data) - 1:
        raise ValueError("unused position-stream bytes")
    return positions


def quantize_int8(values: np.ndarray) -> tuple[np.float16, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    scale = np.float16(maximum / 127.0)
    work_scale = float(scale) if scale != 0 else 1.0
    codes = np.clip(np.rint(values / work_scale), -127, 127).astype(np.int8)
    decoded = codes.astype(np.float32) * np.float32(scale)
    return scale, codes, decoded


def largest_positions(residual: np.ndarray, count: int) -> np.ndarray:
    flat = residual.ravel()
    if not 0 < count <= flat.size:
        raise ValueError("invalid sparse correction count")
    positions = np.argpartition(np.abs(flat), -count)[-count:]
    return np.sort(positions.astype(np.int64))


def position_stream_size(positions: np.ndarray, universe: int) -> tuple[int, int]:
    if len(positions) == 0:
        return 0, 0
    rice_bits, payload_bits = rice_parameter(sorted_gaps(positions), universe)
    return rice_bits, 1 + (payload_bits + 7) // 8


def global_correction(residual: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, dict]:
    positions = largest_positions(residual, count)
    rice_bits, position_bytes = position_stream_size(positions, residual.size)
    scale, codes, decoded = quantize_int8(residual.ravel()[positions])
    info = {
        "representation": "global_topk_sorted_rice_positions_int8_values",
        "count": count,
        "rice_bits": rice_bits,
        "position_bytes": position_bytes,
        "value_bytes": codes.nbytes,
        "scale_bytes": 2,
        "value_scale": float(scale),
    }
    info["correction_bytes"] = info["position_bytes"] + info["value_bytes"] + info["scale_bytes"]
    return positions, decoded, info


def tile_correction(residual: np.ndarray, per_tile: int,
                    max_correction_bytes: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    rows, cols = residual.shape
    tiles = all_tiles(residual)
    if not 0 < per_tile <= 256:
        raise ValueError("invalid per-tile correction count")
    local = np.argpartition(np.abs(tiles), -per_tile, axis=1)[:, -per_tile:]
    local.sort(axis=1)
    selected = np.take_along_axis(tiles, local, axis=1)
    scale, codes, decoded = quantize_int8(selected.ravel())
    local = local.ravel()
    tile_ids = np.repeat(np.arange(len(tiles), dtype=np.int64), per_tile)
    count = len(local)
    if max_correction_bytes is not None:
        count = max(0, min(count, (max_correction_bytes - 2) // 2))
    local = local[:count]
    tile_ids = tile_ids[:count]
    codes = codes[:count]
    decoded = decoded[:count]
    within_rows = local // 16
    within_cols = local % 16
    positions = ((tile_ids // (cols // 16)) * (16 * cols) + (tile_ids % (cols // 16)) * 16
                 + within_rows * cols + within_cols).astype(np.int64)
    info = {
        "representation": "tile_topq_uint8_local_positions_int8_values",
        "per_tile": per_tile,
        "count": count,
        "position_bytes": local.astype(np.uint8).nbytes,
        "value_bytes": codes.nbytes,
        "scale_bytes": 2,
        "value_scale": float(scale),
        "max_correction_bytes": max_correction_bytes,
    }
    info["correction_bytes"] = info["position_bytes"] + info["value_bytes"] + info["scale_bytes"]
    if max_correction_bytes is not None and info["correction_bytes"] > max_correction_bytes:
        raise AssertionError("tile correction exceeds its byte cap")
    return positions, decoded, info


def base_statistics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    reference = original.astype(np.float64)
    restored = reconstructed.astype(np.float64)
    residual = reference - restored
    return {
        "sse": float(np.sum(residual * residual)),
        "dot": float(np.sum(reference * restored)),
        "reference_energy": float(np.sum(reference * reference)),
        "reconstructed_energy": float(np.sum(restored * restored)),
        "count": original.size,
    }


def metrics_from_sums(sse: float, dot: float, reference_energy: float, reconstructed_energy: float,
                      count: int) -> dict:
    return {
        "mse": sse / count,
        "relative_mse": sse / reference_energy,
        "cosine": dot / math.sqrt(reference_energy * reconstructed_energy),
        "_sse": sse,
        "_dot": dot,
        "_reference_energy": reference_energy,
        "_reconstructed_energy": reconstructed_energy,
        "_count": count,
    }


def corrected_metrics(stats: dict, original: np.ndarray, reconstructed: np.ndarray, residual: np.ndarray,
                      positions: np.ndarray, correction: np.ndarray) -> dict:
    if len(positions) == 0:
        return metrics_from_sums(**stats)
    original_flat = original.ravel()
    restored_flat = reconstructed.ravel()
    residual_flat = residual.ravel()
    r = residual_flat[positions].astype(np.float64)
    c = correction.astype(np.float64)
    o = original_flat[positions].astype(np.float64)
    b = restored_flat[positions].astype(np.float64)
    sse = stats["sse"] + float(np.sum((r - c) ** 2 - r * r))
    dot = stats["dot"] + float(np.sum(c * o))
    energy = stats["reconstructed_energy"] + float(np.sum(2.0 * c * b + c * c))
    return metrics_from_sums(sse, dot, stats["reference_energy"], energy, stats["count"])


def candidate_record(metrics: dict, base_bytes: int, correction_bytes: int, rate_n: int,
                     candidate_id: str, representation: dict | None = None) -> dict:
    record = dict(metrics)
    record.update({
        "candidate_id": candidate_id,
        "rate_n": rate_n,
        "base_bytes": base_bytes,
        "correction_bytes": correction_bytes,
        "compressed_bytes": base_bytes + correction_bytes,
        "base_bpw": 8.0 * base_bytes / metrics["_count"],
        "correction_bpw": 8.0 * correction_bytes / metrics["_count"],
        "effective_bpw": 8.0 * (base_bytes + correction_bytes) / metrics["_count"],
    })
    if representation:
        record.update(representation)
    return record


def encode_pair1(role: dict, rate_n: int, layer: int, expert: int,
                 encoder: TileEncoder) -> tuple[np.ndarray, int, float]:
    original = role["original"]
    rows, cols = original.shape
    if rate_n == 28:
        tiles = role["tiles"]
        suh = role["suh"]
        svh = role["svh"]
        scale = next(item["global_scale"] for item in role["cached_summary"]["roles"] if item["role"] == role["role"])
    else:
        name = f"model.layers.{layer}.mlp.experts.{expert}.{role['role']}_proj.weight"
        inner, suh32, svh32 = regularize(original, name)
        scale = global_scale(inner, encoder, rate_n)
        tiles = all_tiles(inner * np.float32(scale))
        suh = (suh32 / np.float32(scale)).astype(np.float16)
        svh = svh32.astype(np.float16)
    packed, reconstructed = encoder.encode(tiles, rate_n)
    public = inverse_regularize(untile(reconstructed, rows, cols), suh, svh)
    return public, packed.nbytes + suh.nbytes + svh.nbytes, float(scale)


def strip_private(value):
    if isinstance(value, dict):
        return {key: strip_private(item) for key, item in value.items() if not key.startswith("_")}
    if isinstance(value, list):
        return [strip_private(item) for item in value]
    return value


def run_expert(base: Path, expert_offset: int, index: int, workers: int,
               selected_roles: tuple[str, ...]) -> dict:
    started = time.monotonic()
    layer, expert = divmod(index, 384)
    roles = load_expert(base, expert_offset, cache_directory(28), index, 28, True)
    roles = [role for role in roles if role["role"] in selected_roles]
    cached = json.loads((cache_directory(28) / f"{index:05d}.json").read_text())
    for role in roles:
        role["cached_summary"] = cached
    encoder = TileEncoder(workers, "cpu")
    rates = {}
    for rate_n in (28, 26):
        role_results = []
        for role in roles:
            original = role["original"]
            reconstructed, base_bytes, scale = encode_pair1(role, rate_n, layer, expert, encoder)
            residual = original - reconstructed
            stats = base_statistics(original, reconstructed)
            plain = candidate_record(metrics_from_sums(**stats), base_bytes, 0, rate_n, "plain")
            candidates = [plain]
            for count in GLOBAL_COUNTS[rate_n]:
                positions, correction, info = global_correction(residual, count)
                metrics = corrected_metrics(stats, original, reconstructed, residual, positions, correction)
                candidates.append(candidate_record(metrics, base_bytes, info["correction_bytes"], rate_n,
                                                   f"global_k{count}", info))
            tile_settings = [(1, None), (2, None), (4, None)] if rate_n == 28 else [(1, None)]
            if rate_n == 26:
                tile_settings.append((2, original.size // 64))
            for per_tile, byte_cap in tile_settings:
                positions, correction, info = tile_correction(residual, per_tile, byte_cap)
                metrics = corrected_metrics(stats, original, reconstructed, residual, positions, correction)
                suffix = "_n28_byte_cap" if byte_cap is not None else ""
                candidates.append(candidate_record(metrics, base_bytes, info["correction_bytes"], rate_n,
                                                   f"tile_q{per_tile}{suffix}", info))
            role_results.append({
                "role": role["role"],
                "global_scale": scale,
                "cached_n28_relative_mse": role["pair1_relative_mse"],
                "cached_n28_cosine": role["pair1_cosine"],
                "candidates": candidates,
            })
            print(json.dumps({"index": index, "role": role["role"], "rate_n": rate_n,
                              "plain_relative_mse": plain["relative_mse"],
                              "plain_effective_bpw": plain["effective_bpw"]}), flush=True)
        aggregates = []
        for ci, candidate in enumerate(role_results[0]["candidates"]):
            selected = [role["candidates"][ci] for role in role_results]
            totals = {key: sum(item["_" + key] for item in selected)
                      for key in ("sse", "dot", "reference_energy", "reconstructed_energy", "count")}
            aggregate = metrics_from_sums(**totals)
            aggregate.update({
                "candidate_id": candidate["candidate_id"],
                "rate_n": rate_n,
                "base_bytes": sum(item["base_bytes"] for item in selected),
                "correction_bytes": sum(item["correction_bytes"] for item in selected),
                "compressed_bytes": sum(item["compressed_bytes"] for item in selected),
                "mean_role_cosine": float(np.mean([item["cosine"] for item in selected])),
            })
            aggregate["base_bpw"] = 8.0 * aggregate["base_bytes"] / aggregate["_count"]
            aggregate["correction_bpw"] = 8.0 * aggregate["correction_bytes"] / aggregate["_count"]
            aggregate["effective_bpw"] = 8.0 * aggregate["compressed_bytes"] / aggregate["_count"]
            aggregates.append(aggregate)
        rates[str(rate_n)] = {"roles": role_results, "candidates": aggregates}

    plain28 = next(item for item in rates["28"]["candidates"] if item["candidate_id"] == "plain")
    for rate in rates.values():
        baseline_by_role = {role["role"]: role["candidates"][0] for role in rates["28"]["roles"]}
        for role in rate["roles"]:
            baseline = baseline_by_role[role["role"]]
            for candidate in role["candidates"]:
                equal_rate = candidate["effective_bpw"] <= baseline["effective_bpw"] + 1e-12
                candidate["equal_or_lower_than_plain_n28"] = equal_rate
                candidate["beats_plain_n28_at_equal_or_lower_rate"] = bool(
                    equal_rate and candidate["relative_mse"] < baseline["relative_mse"])
        for candidate in rate["candidates"]:
            equal_rate = candidate["effective_bpw"] <= plain28["effective_bpw"] + 1e-12
            candidate["equal_or_lower_than_plain_n28"] = equal_rate
            candidate["beats_plain_n28_at_equal_or_lower_rate"] = bool(
                equal_rate and candidate["relative_mse"] < plain28["relative_mse"])
    feasible26 = [item for item in rates["26"]["candidates"] if item["equal_or_lower_than_plain_n28"]]
    best26 = min(feasible26, key=lambda item: item["relative_mse"]) if feasible26 else None
    return {
        "index": index,
        "layer": layer,
        "expert": expert,
        "roles": list(selected_roles),
        "cached_n28_expert_relative_mse": cached["relative_mse"],
        "cached_n28_expert_cosine": cached["cosine"],
        "best_n26_at_or_below_plain_n28": best26,
        "rates": rates,
        "elapsed_seconds": time.monotonic() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only PAIR1 sparse largest-residual correction screen")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default=",".join(map(str, SELECTED_INDICES)))
    parser.add_argument("--roles", default=",".join(ROLE_NAMES))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = tuple(int(value) for value in args.indices.split(","))
    roles = tuple(value for value in ROLE_NAMES if value in args.roles.split(","))
    if not indices or any(index not in SELECTED_INDICES for index in indices) or len(set(indices)) != len(indices):
        parser.error("indices must be unique selected experts: 12051,8298")
    if not roles or args.workers <= 0:
        parser.error("invalid roles or worker count")
    started = time.monotonic()
    expert_offset = model_header(args.model)["sections"]["experts"]["offset"]
    experts = [run_expert(args.model, expert_offset, index, args.workers, roles) for index in indices]
    any_win = any(candidate["beats_plain_n28_at_equal_or_lower_rate"]
                  for expert in experts for rate in expert["rates"].values() for candidate in rate["candidates"])
    result = {
        "method": "PAIR1 plus sparse largest original-weight residual corrections",
        "selected_indices": list(indices),
        "source_model": str(args.model),
        "reference_weights": "native MXFP4 decoded to float32",
        "activation_calibration": False,
        "text_calibration": False,
        "routing_calibration": False,
        "uniform_deterministic_rule_for_every_expert": True,
        "backend": "cpu",
        "global_counts_per_role": {str(key): list(value) for key, value in GLOBAL_COUNTS.items()},
        "tile_counts_per_role": {"28": [1, 2, 4], "26": [1, "2 capped to plain n=28 bytes"]},
        "position_value_formats": {
            "global": "sorted flat positions; zero-based gaps Rice coded with a transmitted 1-byte parameter; signed int8 values; one FP16 scale per role",
            "tile": "canonical tile-major order; 8-bit local positions; signed int8 values; one FP16 scale per role",
        },
        "bit_accounting": "Includes PAIR1 words, FP16 suh/svh, correction positions and values, per-role value scales, Rice parameters, and final-byte padding.",
        "full_expert_weights": EXPERT_WEIGHTS,
        "any_equal_or_lower_rate_win_over_plain_n28": any_win,
        "experts": experts,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Two deterministic random experts only; no generalization or full-model quality claim.",
            "Research bitstreams and bit accounting, not an integrated production decoder or measured decode-speed result.",
            "Original-weight MSE and cosine do not establish perplexity, activation, or downstream quality.",
            "The n=26 global scale is selected independently per role by the same PAIR1 sample search used by the encoder.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(strip_private(result), indent=2) + "\n")
    print(json.dumps(strip_private({key: value for key, value in result.items() if key != "experts"}), indent=2))
    for expert in experts:
        print(json.dumps(strip_private({"index": expert["index"],
                                        "best_n26_at_or_below_plain_n28": expert["best_n26_at_or_below_plain_n28"]}),
                         indent=2))


if __name__ == "__main__":
    main()
