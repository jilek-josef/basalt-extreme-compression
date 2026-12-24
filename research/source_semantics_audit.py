#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from sparse_residual_v2_fullpin_cuda import encode as full_cuda_encode
from stq_datafree import TileEncoder
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit deterministic combined-codec source changes on one complete real matrix")
    parser.add_argument("--variant", choices=("current", "full-start", "no-reuse", "legacy-copies", "start-score-diff"), required=True)
    parser.add_argument("--index", type=int, default=1001)
    parser.add_argument("--role", default="gate")
    parser.add_argument("--stream", type=Path, required=True)
    args = parser.parse_args()
    source = (ROOT / "research" / "alternative_codec_v2_combined.py").read_text()
    if args.variant == "full-start":
        old = "        change = deltas(current_tiles, current_public, 2, (full28, other_path))[:, 0, 0]"
        new = "        change = deltas(current_tiles, current_public, 2)[:, full28, other_path]"
        if old not in source:
            raise ValueError("full-start source anchor missing")
        source = source.replace(old, new)
    elif args.variant == "start-score-diff":
        old = """            if only is not None:
                return all_exact_option_deltas(residual, role["suh"], role["svh"],
                                               current_tiles, alternatives).reshape(tile_count, 1, 1)"""
        new = """            if only is not None:
                single = all_exact_option_deltas(residual, role["suh"], role["svh"], current_tiles, alternatives)
                full_alternatives = tile_options[:, :representations].reshape(-1, tile_count, 256)
                full = all_exact_option_deltas(residual, role["suh"], role["svh"], current_tiles, full_alternatives)
                expected = full.reshape(tile_count, len(RATES), representations)[:, only[0], only[1]]
                mismatch = ~np.isclose(single[:, 0], expected, rtol=0.0, atol=0.0)
                print(json.dumps({"start_path": only[1], "score_mismatches": int(mismatch.sum()),
                                  "max_abs_score_difference": float(np.max(np.abs(single[:, 0] - expected)))}), flush=True)
                return single.reshape(tile_count, 1, 1)"""
        if old not in source:
            raise ValueError("start-score source anchor missing")
        source = source.replace(old, new)
    elif args.variant == "no-reuse":
        old = """        if unchanged_deltas is not None:
            all_deltas = unchanged_deltas
            unchanged_deltas = None
        else:
            all_deltas = deltas(tiles, public, representations)"""
        if old not in source:
            raise ValueError("reuse source anchor missing")
        source = source.replace(old, "        all_deltas = deltas(tiles, public, representations)")
        source = source.replace("    unchanged_deltas = None\n", "")
        source = source.replace("            unchanged_deltas = all_deltas\n", "")
    else:
        old = """    if len(ids) == len(role["tiles"]):
        return inverse_regularize(untile(restored, rows, cols), role["suh"], role["svh"])
    modified = role["tiles"].copy()"""
        if old not in source:
            raise ValueError("public-copy source anchor missing")
        source = source.replace(old, "    modified = role[\"tiles\"].copy()")
        source = source.replace("    selected[\"original64\"] = selected[\"original\"].astype(np.float64)\n", "")
        source = source.replace("    original64 = role[\"original\"].astype(np.float64)\n", "")
        source = source.replace("selected[\"original64\"]", "selected[\"original\"].astype(np.float64)")
        source = source.replace("current_public.astype(np.float64) - original64",
                                "current_public.astype(np.float64) - role[\"original\"].astype(np.float64)")
    namespace = {"__file__": str(ROOT / "research" / "alternative_codec_v2_combined.py"), "__name__": "source_audit"}
    exec(compile(source, namespace["__file__"], "exec"), namespace)
    namespace["encode"] = full_cuda_encode
    namespace["search_executor"] = None

    class CudaShortEncoder:
        def __init__(self, workers: int, _backend: str = "cpu") -> None:
            self.encoder = TileEncoder(1, "cuda")

        def encode(self, *args, **kwargs):
            return self.encoder.encode(*args, **kwargs)

    namespace["TileEncoder"] = CudaShortEncoder
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    role = next(item for item in load_expert(model, offset, cache_directory(28), args.index, 28, True)
                if item["role"] == args.role)
    codebooks = fixed_codebooks()
    result = namespace["evaluate"](role, codebooks, 24, False, 0, args.index, None, args.stream)
    stream = args.stream.read_bytes()
    print(json.dumps({"variant": args.variant, "index": args.index, "role": args.role,
                      "bytes": len(stream), "sha256": hashlib.sha256(stream).hexdigest(),
                      "relative_mse": result["candidate_metrics"]["relative_mse"],
                      "cosine": result["candidate_metrics"]["cosine"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
