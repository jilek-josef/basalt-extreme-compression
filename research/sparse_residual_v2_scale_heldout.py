#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined import evaluate
from alternative_codec_v2_combined_codec import decode_custom_stream
from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from fp4_entropy import model_header
from sparse_residual_v2_path_codec import decode_rate_map_prefix
from pair1_tables import fixed_codebooks

RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
ROOT = Path(__file__).resolve().parents[1]


def inspect_fixed_stream(stream: bytes, role: dict, codebooks: np.ndarray) -> dict:
    rows, cols = role["original"].shape
    decoded = decode_custom_stream(stream, RATES, rows, cols, codebooks)
    np.testing.assert_array_equal(decoded["suh"], role["suh"])
    np.testing.assert_array_equal(decoded["svh"], role["svh"])
    selection, rate_map_bytes = decode_rate_map_prefix(stream[4:], len(role["tiles"]), len(RATES))
    flags, representation_map_bytes = decode_rate_map_prefix(stream[4 + rate_map_bytes:], len(role["tiles"]), 2)
    if np.any(flags):
        raise ValueError("fixed stream contains custom-table flags")
    trellis_bytes = int(2 * RATES[selection].sum())
    scale_bytes = int.from_bytes(stream[:4], "little")
    padding_bytes = len(stream) - 4 - rate_map_bytes - representation_map_bytes - trellis_bytes - scale_bytes
    if padding_bytes:
        raise ValueError("unexpected stream padding")
    metrics = reconstruction_metrics(role["original"], decoded["public"])
    return {
        "decoded": decoded,
        "metrics": metrics,
        "rate_map_bytes": rate_map_bytes,
        "representation_map_bytes": representation_map_bytes,
        "trellis_bytes": trellis_bytes,
        "compressed_scale_bytes": scale_bytes,
        "framing_bytes": 4,
        "padding_bytes": padding_bytes,
        "custom_tiles": int(flags.sum()),
        "scale_recovery_exact": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out validation of the unchanged fixed scale-compressed combined codec")
    parser.add_argument("--index", type=int, required=True, choices=(1001, 7003))
    parser.add_argument("--role", required=True, choices=("gate", "up", "down"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--raw-summary", type=Path, default=Path("results/sparse-residual-v2-heldout-summary.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", type=Path, required=True)
    parser.add_argument("--validate-existing", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("workers must be positive")
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    role = next(item for item in load_expert(model, offset, cache_directory(28), args.index, 28, True)
                if item["role"] == args.role)
    codebooks = fixed_codebooks()
    result = None if args.validate_existing else evaluate(role, codebooks, args.workers, False, 0,
                                                          args.index, None, args.stream)
    stream = args.stream.read_bytes()
    stream_sha256 = hashlib.sha256(stream).hexdigest()
    if result is not None and stream_sha256 != result["serialized_stream_sha256"]:
        raise ValueError("saved stream digest mismatch")
    if result is not None and len(stream) != result["candidate_stream_bytes"]:
        raise ValueError("saved stream length mismatch")
    checked = inspect_fixed_stream(stream, role, codebooks)
    if result is not None and abs(checked["metrics"]["relative_mse"] - result["candidate_metrics"]["relative_mse"]) > 1e-12:
        raise ValueError("independent decoded MSE mismatch")
    raw_document = json.loads(args.raw_summary.read_text())
    raw_expert = next(item for item in raw_document["experts"] if item["index"] == args.index)
    raw = next(item for item in raw_expert["roles"] if item["role"] == args.role)
    relative_mse = checked["metrics"]["relative_mse"]
    candidate_bytes = len(stream)
    output = {
        "method": "Unchanged Agent 1 fixed full/short PAIR1 with exact rate reallocation and lossless scale compression",
        "index": args.index,
        "layer": args.index // 384,
        "expert": args.index % 384,
        "role": args.role,
        "representation": "fixed_short_only",
        "custom_codebooks_used": False,
        "shared_table_bytes": 0,
        "complete_matrix": True,
        "activation_calibration": False,
        "text_calibration": False,
        "routing_calibration": False,
        "hessian_fisher_calibration": False,
        "relative_mse": relative_mse,
        "cosine": checked["metrics"]["cosine"],
        "stream_bytes": candidate_bytes,
        "accounted_bytes": candidate_bytes,
        "effective_bpw": 8.0 * candidate_bytes / role["original"].size,
        "rate_map_bytes": checked["rate_map_bytes"],
        "representation_map_bytes": checked["representation_map_bytes"],
        "trellis_bytes": checked["trellis_bytes"],
        "compressed_scale_bytes": checked["compressed_scale_bytes"],
        "raw_scale_bytes": role["suh"].nbytes + role["svh"].nbytes,
        "scale_savings_bytes": role["suh"].nbytes + role["svh"].nbytes - checked["compressed_scale_bytes"],
        "framing_bytes": checked["framing_bytes"],
        "padding_bytes": checked["padding_bytes"],
        "custom_tiles": checked["custom_tiles"],
        "scale_recovery_exact": checked["scale_recovery_exact"],
        "independent_decode_metrics_match": True,
        "stream_path": str(args.stream),
        "stream_sha256": stream_sha256,
        "agent_result": result,
        "raw_combined": {
            "relative_mse": raw["candidate_relative_mse"],
            "cosine": raw["candidate_cosine"],
            "bytes": raw["candidate_bytes"],
            "effective_bpw": raw["candidate_effective_bpw"],
            "rate_map_bytes": raw["map_bytes"],
        },
        "scale_incremental_mse_reduction": 1 - relative_mse / raw["candidate_relative_mse"],
        "byte_change_vs_raw_combined": candidate_bytes - raw["candidate_bytes"],
        "beats_raw_combined_at_equal_or_lower_rate": bool(
            relative_mse < raw["candidate_relative_mse"] and candidate_bytes <= raw["candidate_bytes"]),
        "improves_raw_combined_within_plain_n28_budget": bool(
            relative_mse < raw["candidate_relative_mse"] and candidate_bytes <= 2595328),
        "source_result_stream": str(args.stream),
        "recovered_from_existing_stream": args.validate_existing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
