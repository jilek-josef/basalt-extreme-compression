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
from full_pin_fast import encode as encode_cpu
from sparse_residual_v2_fullpin_cuda import encode as encode_cuda
from stq import tensor_core_perm
from stq_datafree import TileEncoder
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]
RATES = (24, 26, 28, 30, 32)


def gpu_state() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu",
         "--format=csv,noheader"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete-matrix pin-64 CUDA parity for the fixed scale-compressed encoder")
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
    output = {"index": args.index, "role": args.role, "pin_pass": 64,
              "gpu_state_before": gpu_state(), "algorithm_or_pin_change": False}
    ids = np.linspace(0, len(role["tiles"]) - 1, args.sample_tiles, dtype=np.int64)
    tiles = role["tiles"][ids][:, tensor_core_perm()]
    sample_rows = []
    for rate in RATES:
        expected = encode_cpu(tiles, rate, 64, args.workers)
        actual = encode_cuda(tiles, rate, 64, 1)
        mismatch = int(np.sum(actual != expected))
        sample_rows.append({"rate_n": rate, "mismatched_states": mismatch, "exact": mismatch == 0})
        if mismatch:
            raise ValueError(f"sample full-pin mismatch at n={rate}: {mismatch} states")
    output["real_tile_parity"] = sample_rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"real_tile_parity": "exact", "rates": RATES}), flush=True)

    rows = []
    full_tiles = role["tiles"][:, tensor_core_perm()]
    for rate in RATES:
        started = time.monotonic()
        expected = encode_cpu(full_tiles, rate, 64, args.workers)
        cpu_seconds = time.monotonic() - started
        started = time.monotonic()
        actual = encode_cuda(full_tiles, rate, 64, 1)
        cuda_seconds = time.monotonic() - started
        mismatch = int(np.sum(actual != expected))
        row = {"rate_n": rate, "cpu_seconds": cpu_seconds, "cuda_seconds": cuda_seconds,
               "mismatched_states": mismatch, "exact": mismatch == 0,
               "measured_speedup": cpu_seconds / cuda_seconds}
        rows.append(row)
        output["complete_rate_parity"] = rows
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if mismatch:
            output["status"] = "stopped: complete full-pin parity failure"
            args.output.write_text(json.dumps(output, indent=2) + "\n")
            raise ValueError(f"complete full-pin mismatch at n={rate}: {mismatch} states")

    combined.encode = encode_cuda

    class CudaShortEncoder:
        def __init__(self, workers: int, _backend: str = "cpu") -> None:
            self.encoder = TileEncoder(1, "cuda")

        def encode(self, *args, **kwargs):
            return self.encoder.encode(*args, **kwargs)

    combined.TileEncoder = CudaShortEncoder
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.monotonic()
    result = combined.evaluate(role, fixed_codebooks(),
                               args.workers, False, 0, args.index, None, args.stream)
    after = resource.getrusage(resource.RUSAGE_SELF)
    wall = time.monotonic() - started
    stream = args.stream.read_bytes()
    if stream != args.reference.read_bytes():
        output["status"] = "stopped: final stream mismatch"
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        raise ValueError("final scale-compressed stream mismatch")
    output.update({
        "status": "complete: exact states and stream",
        "complete_stream_bytes": len(stream),
        "complete_stream_sha256": hashlib.sha256(stream).hexdigest(),
        "bit_identical_stream": True,
        "complete_wall_seconds": wall,
        "user_cpu_seconds": after.ru_utime - before.ru_utime,
        "system_cpu_seconds": after.ru_stime - before.ru_stime,
        "max_rss_kib": after.ru_maxrss,
        "candidate_relative_mse": result["candidate_metrics"]["relative_mse"],
        "candidate_cosine": result["candidate_metrics"]["cosine"],
        "gpu_state_after": gpu_state(),
    })
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "complete_rate_parity"}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
