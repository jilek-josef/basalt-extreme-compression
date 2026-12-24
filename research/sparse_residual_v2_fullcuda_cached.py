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
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from sparse_residual_v2_cached_scoring import build_operator_cache, parallel_all_exact_option_deltas
from sparse_residual_v2_fullpin_cuda import encode as full_cuda_encode
from sparse_residual_v2_scale_heldout import inspect_fixed_stream
from stq_datafree import TileEncoder
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-CUDA encoding with bit-identical cached original-domain operators")
    parser.add_argument("--index", type=int, default=1001)
    parser.add_argument("--role", default="gate")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--scoring-workers", type=int, default=8)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", type=Path, required=True)
    args = parser.parse_args()
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    started = time.monotonic()
    role = next(item for item in load_expert(model, offset, cache_directory(28), args.index, 28, True)
                if item["role"] == args.role)
    normalization_seconds = time.monotonic() - started
    rows, cols = role["original"].shape
    started = time.monotonic()
    cache = build_operator_cache(role["suh"], role["svh"], rows, cols)
    cache_seconds = time.monotonic() - started
    scoring_seconds = 0.0
    scoring_calls = 0

    def cached_deltas(residual, suh, svh, baseline_tiles, alternatives):
        nonlocal scoring_seconds, scoring_calls
        call_started = time.monotonic()
        result = parallel_all_exact_option_deltas(residual, suh, svh, baseline_tiles, alternatives, cache,
                                                  args.scoring_workers)
        scoring_seconds += time.monotonic() - call_started
        scoring_calls += 1
        return result

    combined.all_exact_option_deltas = cached_deltas
    combined.encode = full_cuda_encode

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
        raise ValueError("cached full-CUDA stream mismatch")
    inspect_fixed_stream(stream, role, fixed_codebooks())
    document = {
        "index": args.index,
        "role": args.role,
        "wall_seconds": wall,
        "normalization_seconds": normalization_seconds,
        "operator_cache_build_seconds": cache_seconds,
        "cached_scoring_seconds": scoring_seconds,
        "cached_scoring_calls": scoring_calls,
        "scoring_workers": args.scoring_workers,
        "scoring_seconds_including_cache_build": scoring_seconds + cache_seconds,
        "user_cpu_seconds": after.ru_utime - before.ru_utime,
        "system_cpu_seconds": after.ru_stime - before.ru_stime,
        "max_rss_kib": after.ru_maxrss,
        "bit_identical_stream": True,
        "scale_recovery_exact": True,
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "candidate_relative_mse": result["candidate_metrics"]["relative_mse"],
        "candidate_cosine": result["candidate_metrics"]["cosine"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2), flush=True)


if __name__ == "__main__":
    main()
