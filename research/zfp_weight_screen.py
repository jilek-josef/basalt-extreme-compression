#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "build" / "zfp" / "lib" / "libzfp.so"
TARGET_BPW = 1.7600694444444445


def load_library(path: Path = LIBRARY) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    signatures = {
        "zfp_stream_open": (pointer, [pointer]),
        "zfp_stream_close": (None, [pointer]),
        "zfp_stream_set_rate": (ctypes.c_double, [pointer, ctypes.c_double, ctypes.c_int, ctypes.c_uint, ctypes.c_int]),
        "zfp_stream_maximum_size": (size, [pointer, pointer]),
        "zfp_stream_set_bit_stream": (None, [pointer, pointer]),
        "zfp_stream_rewind": (None, [pointer]),
        "zfp_compress": (size, [pointer, pointer]),
        "zfp_decompress": (size, [pointer, pointer]),
        "zfp_field_1d": (pointer, [pointer, ctypes.c_int, size]),
        "zfp_field_2d": (pointer, [pointer, ctypes.c_int, size, size]),
        "zfp_field_set_pointer": (None, [pointer, pointer]),
        "zfp_field_free": (None, [pointer]),
        "stream_open": (pointer, [pointer, size]),
        "stream_close": (None, [pointer]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = arguments
    return lib


def zfp_round_trip(values: np.ndarray, rate: float, dimensions: int = 2,
                   library_path: Path = LIBRARY) -> tuple[bytes, np.ndarray, dict]:
    if dimensions not in (1, 2) or not math.isfinite(rate) or not 0 < rate <= 32:
        raise ValueError("zfp dimensions must be 1 or 2 and rate must be in (0, 32]")
    source = np.ascontiguousarray(values, dtype=np.float32)
    if source.ndim != 2 or min(source.shape) == 0 or not np.isfinite(source).all():
        raise ValueError("expected a nonempty, finite two-dimensional FP32 array")
    lib = load_library(library_path)
    nx, ny = source.shape[1], source.shape[0]
    field = lib.zfp_field_1d(source.ctypes.data, 3, source.size) if dimensions == 1 else \
        lib.zfp_field_2d(source.ctypes.data, 3, nx, ny)
    stream = bits = None
    try:
        if not field:
            raise MemoryError("zfp field allocation failed")
        stream = lib.zfp_stream_open(None)
        if not stream:
            raise MemoryError("zfp stream allocation failed")
        actual_rate = lib.zfp_stream_set_rate(stream, rate, 3, dimensions, 0)
        capacity = lib.zfp_stream_maximum_size(stream, field)
        if not capacity:
            raise RuntimeError("zfp returned a zero buffer capacity")
        buffer = np.zeros(capacity, dtype=np.uint8)
        bits = lib.stream_open(buffer.ctypes.data, capacity)
        if not bits:
            raise MemoryError("zfp bitstream allocation failed")
        lib.zfp_stream_set_bit_stream(stream, bits)
        lib.zfp_stream_rewind(stream)
        compressed = lib.zfp_compress(stream, field)
        if not compressed or compressed > capacity:
            raise RuntimeError(f"zfp compression failed or overflowed: {compressed} / {capacity}")
        restored = np.empty_like(source)
        lib.zfp_field_set_pointer(field, restored.ctypes.data)
        lib.zfp_stream_rewind(stream)
        decoded = lib.zfp_decompress(stream, field)
        if decoded != compressed:
            raise RuntimeError(f"zfp decode consumed {decoded} bytes, expected {compressed}")
        if not np.isfinite(restored).all():
            raise FloatingPointError("zfp produced non-finite weights")
        metadata = {
            "dimensions": dimensions,
            "requested_rate_bpw": rate,
            "actual_rate_bpw": actual_rate,
            "buffer_capacity_bytes": capacity,
            "compressed_bytes": compressed,
            "serialized_header_bytes": 0,
            "shape_metadata": "Implicit from the model manifest; fixed dimensions, rate, and type for all matrices.",
        }
        return buffer[:compressed].tobytes(), restored, metadata
    finally:
        if stream:
            lib.zfp_stream_close(stream)
        if bits:
            lib.stream_close(bits)
        if field:
            lib.zfp_field_free(field)


def evaluate_role(role: dict, rate: float, domain: str, dimensions: int,
                  full_pin: dict, library_path: Path) -> dict:
    original = role["original"]
    source = original if domain == "native" else untile(role["tiles"], *original.shape)
    started = time.monotonic()
    payload, restored, codec = zfp_round_trip(source, rate, dimensions, library_path)
    public = restored if domain == "native" else inverse_regularize(restored, role["suh"], role["svh"])
    scale_bytes = 0 if domain == "native" else role["suh"].nbytes + role["svh"].nbytes
    total_bytes = len(payload) + scale_bytes + codec["serialized_header_bytes"]
    metrics = reconstruction_metrics(original, public)
    index, name = role["index"], role["role"]
    reference = full_pin.get((index, name), {})
    return {
        "index": index,
        "layer": index // 384,
        "expert": index % 384,
        "role": name,
        "domain": domain,
        "dimensions": dimensions,
        "shape": list(original.shape),
        **metrics,
        "pair1_shortened_relative_mse": role["pair1_relative_mse"],
        "pair1_shortened_cosine": role["pair1_cosine"],
        "relative_mse_ratio_to_shortened_pair1": metrics["relative_mse"] / role["pair1_relative_mse"],
        "full_pin_relative_mse": reference.get("full_pin_relative_mse"),
        "relative_mse_ratio_to_full_pin": metrics["relative_mse"] / reference["full_pin_relative_mse"] if reference else None,
        "payload_bytes": len(payload),
        "scale_bytes": scale_bytes,
        "total_bytes": total_bytes,
        "effective_bpw": 8 * total_bytes / original.size,
        "target_bpw": TARGET_BPW,
        "at_or_below_target": 8 * total_bytes / original.size <= TARGET_BPW + 1e-12,
        "codec": codec,
        "encode_decode_seconds": time.monotonic() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete-matrix fixed-rate zfp compression on original DeepSeek weights")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--rate", type=float, default=1.75)
    parser.add_argument("--domains", choices=("native", "regularized", "both"), default="both")
    parser.add_argument("--dimensions", type=int, choices=(1, 2), default=2)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--full-pin", type=Path, default=ROOT / "results" / "alternative-codec-v2-full-pin-baseline.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    if not indices or args.rate <= 0:
        parser.error("expert indices and rate must be positive")
    domains = ("native", "regularized") if args.domains == "both" else (args.domains,)
    pin_data = json.loads(args.full_pin.read_text())
    full_pin = {(row["index"], row["role"]): row for row in pin_data["results"]}
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache_directory(28), index, 28, True):
            role["index"] = index
            for domain in domains:
                row = evaluate_role(role, args.rate, domain, args.dimensions, full_pin, args.library)
                results.append(row)
                print(json.dumps(row), flush=True)
    output = {
        "method": "LLNL zfp fixed-rate block transform coding of complete DeepSeek matrices",
        "source": "https://github.com/LLNL/zfp",
        "paper": "https://doi.org/10.1109/TVCG.2014.2346458",
        "source_commit": "2a564ed1b2e0490e0db79f0e8129046175f2f245",
        "indices": indices,
        "domains": list(domains),
        "complete_matrices": True,
        "round_trip_verified": True,
        "activation_calibration": False,
        "text_calibration": False,
        "routing_calibration": False,
        "rate_rule": "One fixed rate and representation for every expert and role; original-domain MSE is reported without training.",
        "summary_by_domain": [
            {"domain": domain,
             "matrices": sum(row["domain"] == domain for row in results),
             "mean_relative_mse": float(np.mean([row["relative_mse"] for row in results if row["domain"] == domain])),
             "mean_pair1_relative_mse": float(np.mean([row["pair1_shortened_relative_mse"] for row in results if row["domain"] == domain])),
             "mean_cosine": float(np.mean([row["cosine"] for row in results if row["domain"] == domain])),
             "mean_relative_mse_ratio_to_full_pin": float(np.mean([row["relative_mse_ratio_to_full_pin"] for row in results if row["domain"] == domain]))}
            for domain in domains
        ],
        "any_candidate_beats_pair1": any(row["relative_mse"] < row["pair1_shortened_relative_mse"] for row in results),
        "results": results,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["zfp uses native FP32 arrays and its own block transform; no PAIR1 trellis is involved.",
                        "Each stream was decoded with the official zfp library. No specialized on-demand DeepSeek decoder was built.",
                        "A per-role fixed configuration is known to the decoder and therefore adds no serialized header; any future per-matrix configuration selection must be charged separately."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
