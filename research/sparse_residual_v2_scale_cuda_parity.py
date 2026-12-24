#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

import alternative_codec_v2_combined as combined
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from sparse_residual_v2_path_codec import decode_rate_map_prefix
from stq_datafree import TileEncoder
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]
RATES = (24, 26, 28, 30, 32)


def gpu_state() -> str:
    command = ["nvidia-smi", "--query-gpu=name,power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu",
               "--format=csv,noheader"]
    return subprocess.check_output(command, text=True).strip()


def compare_tile_sets(tiles: np.ndarray, workers: int) -> list[dict]:
    rows = []
    cpu = TileEncoder(workers, "cpu")
    cuda = TileEncoder(1, "cuda")
    for rate in RATES:
        expected_packed, expected_recon = cpu.encode(tiles, rate, reconstruct=True)
        actual_packed, actual_recon = cuda.encode(tiles, rate, reconstruct=True)
        mismatched_words = int(np.sum(actual_packed != expected_packed))
        mismatched_values = int(np.sum(actual_recon != expected_recon))
        rows.append({"rate_n": rate, "mismatched_packed_words": mismatched_words,
                     "mismatched_reconstructed_values": mismatched_values,
                     "exact": mismatched_words == 0 and mismatched_values == 0})
        if mismatched_words or mismatched_values:
            raise ValueError(f"CUDA/CPU real-tile mismatch at n={rate}: {mismatched_words} words, "
                             f"{mismatched_values} values")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Bit-identical CUDA shortened-search validation on complete real matrices")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--sample-tiles", type=int, default=256)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", type=Path, required=True)
    args = parser.parse_args()
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    role = next(item for item in load_expert(model, offset, cache_directory(28), args.index, 28, True)
                if item["role"] == args.role)
    output = {"index": args.index, "role": args.role, "workers_cpu": args.workers,
              "gpu_state_before": gpu_state(), "complete_matrix": True,
              "algorithm_or_pin_change": False}
    sample_ids = np.linspace(0, len(role["tiles"]) - 1, args.sample_tiles, dtype=np.int64)
    output["real_tile_parity"] = compare_tile_sets(role["tiles"][sample_ids], args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"sample_tile_parity": "exact", "rates": RATES}), flush=True)

    full_rate_rows = []
    for rate in RATES:
        started = time.monotonic()
        expected, _ = TileEncoder(args.workers, "cpu").encode(role["tiles"], rate, reconstruct=False)
        cpu_seconds = time.monotonic() - started
        started = time.monotonic()
        actual, _ = TileEncoder(1, "cuda").encode(role["tiles"], rate, reconstruct=False)
        cuda_seconds = time.monotonic() - started
        mismatch = int(np.sum(actual != expected))
        row = {"rate_n": rate, "cpu_seconds": cpu_seconds, "cuda_seconds": cuda_seconds,
               "mismatched_packed_words": mismatch, "exact": mismatch == 0,
               "measured_speedup": cpu_seconds / cuda_seconds}
        full_rate_rows.append(row)
        output["complete_rate_parity"] = full_rate_rows
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if mismatch:
            output["status"] = "stopped: exact CUDA parity failed; no safe acceleration or stream claim"
            args.output.write_text(json.dumps(output, indent=2) + "\n")
            raise ValueError(f"complete real-matrix CUDA mismatch at n={rate}: {mismatch} words")

    class CudaEncoder:
        def __init__(self, workers: int, _backend: str = "cpu") -> None:
            self.encoder = TileEncoder(1, "cuda")

        def encode(self, *args, **kwargs):
            return self.encoder.encode(*args, **kwargs)

    combined.TileEncoder = CudaEncoder
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.monotonic()
    result = combined.evaluate(role, fixed_codebooks(),
                               args.workers, False, 0, args.index, None, args.stream)
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    wall_seconds = time.monotonic() - started
    stream = args.stream.read_bytes()
    reference = args.reference.read_bytes()
    if stream != reference:
        mismatch = sum(a != b for a, b in zip(stream, reference)) + abs(len(stream) - len(reference))
        output["status"] = "stopped: complete scale-compressed stream mismatch"
        output["stream_mismatch_bytes"] = mismatch
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        raise ValueError(f"complete stream mismatch: {mismatch} bytes")
    output.update({
        "status": "complete: exact states and stream",
        "complete_stream_bytes": len(stream),
        "complete_stream_sha256": hashlib.sha256(stream).hexdigest(),
        "bit_identical_stream": True,
        "cuda_complete_wall_seconds": wall_seconds,
        "cuda_complete_user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,
        "cuda_complete_system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,
        "max_rss_kib": usage_after.ru_maxrss,
        "candidate_relative_mse": result["candidate_metrics"]["relative_mse"],
        "candidate_cosine": result["candidate_metrics"]["cosine"],
        "gpu_state_after": gpu_state(),
    })
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("complete_rate_parity",)}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
