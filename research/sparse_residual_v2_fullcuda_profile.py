#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np

import alternative_codec_v2_combined as combined
import alternative_codec_v2_combined_codec as combined_codec
import sparse_residual_v2_path_codec as path_codec
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from sparse_residual_v2_fullpin_cuda import encode as full_cuda_encode
from sparse_residual_v2_scale_heldout import inspect_fixed_stream
from stq_datafree import TileEncoder
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase profile for the bit-identical full-CUDA fixed encoder")
    parser.add_argument("--index", type=int, default=1001)
    parser.add_argument("--role", default="gate")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", type=Path, required=True)
    args = parser.parse_args()
    timers = {}

    def record(name: str, started: float) -> None:
        seconds, calls = timers.get(name, (0.0, 0))
        timers[name] = (seconds + time.monotonic() - started, calls + 1)

    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    started = time.monotonic()
    role = next(item for item in load_expert(model, offset, cache_directory(28), args.index, 28, True)
                if item["role"] == args.role)
    record("normalization_and_native_load_seconds", started)
    codebooks = fixed_codebooks()
    exact_deltas = combined.all_exact_option_deltas
    public_for_tiles = combined.public_for_tiles
    optimize = combined.optimize_selection
    z_compress = combined.zlib.compress
    pack_custom = combined_codec.pack_states
    pack_baseline = path_codec.pack_states
    custom_serialize = combined.serialize_custom_stream
    baseline_serialize = combined.serialize_stream
    custom_decode = combined.decode_custom_stream

    class TimedShortEncoder:
        def __init__(self, workers: int, _backend: str = "cpu") -> None:
            self.encoder = TileEncoder(1, "cuda")

        def encode(self, *args, **kwargs):
            call_started = time.monotonic()
            result = self.encoder.encode(*args, **kwargs)
            record("shortened_cuda_call_seconds", call_started)
            return result

    def timed_full(*args, **kwargs):
        call_started = time.monotonic()
        result = full_cuda_encode(*args, **kwargs)
        record("full_pin_cuda_call_seconds", call_started)
        return result

    def timed_deltas(*args, **kwargs):
        call_started = time.monotonic()
        result = exact_deltas(*args, **kwargs)
        record("original_domain_scoring_seconds", call_started)
        return result

    def timed_public(*args, **kwargs):
        call_started = time.monotonic()
        result = public_for_tiles(*args, **kwargs)
        record("hadamard_public_transform_seconds", call_started)
        return result

    def timed_optimize(*args, **kwargs):
        call_started = time.monotonic()
        result = optimize(*args, **kwargs)
        record("exact_allocation_seconds", call_started)
        return result

    def timed_compress(*args, **kwargs):
        call_started = time.monotonic()
        result = z_compress(*args, **kwargs)
        record("scale_compression_seconds", call_started)
        return result

    def timed_pack_custom(*args, **kwargs):
        call_started = time.monotonic()
        result = pack_custom(*args, **kwargs)
        record("candidate_pack_seconds", call_started)
        return result

    def timed_pack_baseline(*args, **kwargs):
        call_started = time.monotonic()
        result = pack_baseline(*args, **kwargs)
        record("baseline_pack_seconds", call_started)
        return result

    def timed_custom_serialize(*args, **kwargs):
        call_started = time.monotonic()
        result = custom_serialize(*args, **kwargs)
        record("candidate_stream_assembly_seconds", call_started)
        return result

    def timed_baseline_serialize(*args, **kwargs):
        call_started = time.monotonic()
        result = baseline_serialize(*args, **kwargs)
        record("baseline_stream_assembly_seconds", call_started)
        return result

    def timed_custom_decode(*args, **kwargs):
        call_started = time.monotonic()
        result = custom_decode(*args, **kwargs)
        record("candidate_verification_seconds", call_started)
        return result

    combined.encode = timed_full
    combined.TileEncoder = TimedShortEncoder
    combined.all_exact_option_deltas = timed_deltas
    combined.public_for_tiles = timed_public
    combined.optimize_selection = timed_optimize
    combined.zlib.compress = timed_compress
    combined_codec.pack_states = timed_pack_custom
    path_codec.pack_states = timed_pack_baseline
    combined.serialize_custom_stream = timed_custom_serialize
    combined.serialize_stream = timed_baseline_serialize
    combined.decode_custom_stream = timed_custom_decode
    before = resource.getrusage(resource.RUSAGE_SELF)
    wall_started = time.monotonic()
    result = combined.evaluate(role, codebooks, args.workers, False, 0, args.index, None, args.stream)
    after = resource.getrusage(resource.RUSAGE_SELF)
    wall = time.monotonic() - wall_started
    stream = args.stream.read_bytes()
    if stream != args.reference.read_bytes():
        raise ValueError("profiled full-CUDA stream mismatch")
    started = time.monotonic()
    codebooks = fixed_codebooks()
    inspect_fixed_stream(stream, role, codebooks)
    record("independent_verification_seconds", started)
    document = {
        "index": args.index,
        "role": args.role,
        "wall_seconds": wall,
        "user_cpu_seconds": after.ru_utime - before.ru_utime,
        "system_cpu_seconds": after.ru_stime - before.ru_stime,
        "max_rss_kib": after.ru_maxrss,
        "phases": {name: {"seconds": seconds, "calls": calls} for name, (seconds, calls) in timers.items()},
        "bit_identical_stream": True,
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "candidate_relative_mse": result["candidate_metrics"]["relative_mse"],
        "candidate_cosine": result["candidate_metrics"]["cosine"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2), flush=True)


if __name__ == "__main__":
    main()
