#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import alternative_codec_v2_combined as combined
from alternative_codec_v2_combined_codec import decode_custom_stream
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from sparse_residual_v2_path_codec import decode_rate_map_prefix
from stq_datafree import TileEncoder
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)


def profile_role(index: int, role_name: str, workers: int, reference: Path,
                 output: Path, stream_path: Path) -> None:
    timers = {}

    def record(name: str, started: float) -> None:
        elapsed = time.monotonic() - started
        seconds, calls = timers.get(name, (0.0, 0))
        timers[name] = (seconds + elapsed, calls + 1)

    wall_started = time.monotonic()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    started = time.monotonic()
    role = next(item for item in load_expert(model, offset, cache_directory(28), index, 28, True)
                if item["role"] == role_name)
    record("normalization_and_native_load_seconds", started)
    codebooks = fixed_codebooks()
    full_encode = combined.encode
    short_encode = TileEncoder.encode
    optimize = combined.optimize_selection
    custom_serialize = combined.serialize_custom_stream
    baseline_serialize = combined.serialize_stream
    z_compress = combined.zlib.compress

    def timed_full(*args, **kwargs):
        call_started = time.monotonic()
        result = full_encode(*args, **kwargs)
        record("full_pin_all_rates_seconds", call_started)
        return result

    def timed_short(self, *args, **kwargs):
        call_started = time.monotonic()
        result = short_encode(self, *args, **kwargs)
        record("shortened_all_rates_seconds", call_started)
        return result

    def timed_optimize(*args, **kwargs):
        call_started = time.monotonic()
        result = optimize(*args, **kwargs)
        record("exact_allocation_seconds", call_started)
        return result

    def timed_custom_serialize(*args, **kwargs):
        call_started = time.monotonic()
        result = custom_serialize(*args, **kwargs)
        record("candidate_pack_seconds", call_started)
        return result

    def timed_baseline_serialize(*args, **kwargs):
        call_started = time.monotonic()
        result = baseline_serialize(*args, **kwargs)
        record("baseline_pack_seconds", call_started)
        return result

    def timed_compress(*args, **kwargs):
        call_started = time.monotonic()
        result = z_compress(*args, **kwargs)
        record("scale_compression_seconds", call_started)
        return result

    combined.encode = timed_full
    TileEncoder.encode = timed_short
    combined.optimize_selection = timed_optimize
    combined.serialize_custom_stream = timed_custom_serialize
    combined.serialize_stream = timed_baseline_serialize
    combined.zlib.compress = timed_compress
    result = combined.evaluate(role, codebooks, workers, False, 0, index, None, stream_path)
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    stream = stream_path.read_bytes()
    expected = reference.read_bytes()
    if stream != expected:
        raise ValueError("profiled stream is not byte-identical to the reference")
    started = time.monotonic()
    decoded = decode_custom_stream(stream, RATES, *role["original"].shape, codebooks)
    np.testing.assert_array_equal(decoded["suh"], role["suh"])
    np.testing.assert_array_equal(decoded["svh"], role["svh"])
    record("verification_seconds", started)
    combined.encode = full_encode
    TileEncoder.encode = short_encode
    combined.optimize_selection = optimize
    combined.serialize_custom_stream = custom_serialize
    combined.serialize_stream = baseline_serialize
    combined.zlib.compress = z_compress
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "index": index,
        "role": role_name,
        "workers": workers,
        "wall_seconds": time.monotonic() - wall_started,
        "user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,
        "system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,
        "max_rss_kib": usage_after.ru_maxrss,
        "phases": {name: {"seconds": seconds, "calls": calls} for name, (seconds, calls) in timers.items()},
        "reference_stream": str(reference),
        "profiled_stream": str(stream_path),
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "bit_identical_to_reference": True,
        "scale_recovery_exact": True,
        "candidate_relative_mse": result["candidate_metrics"]["relative_mse"],
        "candidate_cosine": result["candidate_metrics"]["cosine"],
    }
    output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"profile_output": str(output), "wall_seconds": document["wall_seconds"],
                      "bit_identical_to_reference": True}), flush=True)


def parallel_gates(workers: int, output: Path) -> None:
    jobs = [(1001, Path("results/sparse-residual-v2-scale-1001-gate-fixed.bin")),
            (7003, Path("results/sparse-residual-v2-scale-7003-gate-fixed.bin"))]
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    processes = []
    for index, reference in jobs:
        child_output = Path(f"results/sparse-residual-v2-scale-parallel-{index}-gate.json")
        child_stream = Path(f"results/sparse-residual-v2-scale-parallel-{index}-gate-fixed.bin")
        command = [sys.executable, str(Path(__file__).resolve()), "profile", "--index", str(index),
                   "--role", "gate", "--workers", str(workers), "--reference", str(reference),
                   "--output", str(child_output), "--stream", str(child_stream)]
        processes.append((index, child_output, subprocess.Popen(command, cwd=ROOT,
                                                               stdout=subprocess.PIPE,
                                                               stderr=subprocess.STDOUT,
                                                               text=True)))
    child_rows = []
    failed = False
    for index, child_output, process in processes:
        log, _ = process.communicate()
        if process.returncode:
            failed = True
        child_rows.append({"index": index, "returncode": process.returncode,
                           "output": str(child_output), "log": log})
    wall = time.monotonic() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    document = {
        "workers_per_role": workers,
        "aggregate_worker_threads": workers * len(jobs),
        "parallel_wall_seconds": wall,
        "children_user_cpu_seconds": after.ru_utime - before.ru_utime,
        "children_system_cpu_seconds": after.ru_stime - before.ru_stime,
        "children_max_rss_kib": after.ru_maxrss,
        "children": child_rows,
        "all_streams_bit_identical": not failed,
    }
    if failed:
        output.write_text(json.dumps(document, indent=2) + "\n")
        raise RuntimeError("parallel prototype failed")
    for index, _ in jobs:
        profile = json.loads(Path(f"results/sparse-residual-v2-scale-parallel-{index}-gate.json").read_text())
        if not profile["bit_identical_to_reference"]:
            raise ValueError("non-identical parallel stream")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bit-identical fixed scale-compressed encoder feasibility prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)
    profile = subparsers.add_parser("profile")
    profile.add_argument("--index", type=int, required=True)
    profile.add_argument("--role", required=True)
    profile.add_argument("--workers", type=int, default=24)
    profile.add_argument("--reference", type=Path, required=True)
    profile.add_argument("--output", type=Path, required=True)
    profile.add_argument("--stream", type=Path, required=True)
    parallel = subparsers.add_parser("parallel")
    parallel.add_argument("--workers", type=int, default=12)
    parallel.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "profile":
        profile_role(args.index, args.role, args.workers, args.reference, args.output, args.stream)
    else:
        parallel_gates(args.workers, args.output)


if __name__ == "__main__":
    main()
