#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import alternative_codec_v2_combined as combined
from alternative_codec_v2_combined_codec import decode_custom_stream
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from entropy_trellis_rates import block_sample
from stq import pair_decode

CURRENT_RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
EXPANDED_RATES = np.asarray([24, 26, 28, 30, 32, 34, 36], dtype=np.int64)


def run(rate_sets: list[np.ndarray], indices: list[int], blocks: int, workers: int, prefix: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    output = {"method": "Fixed full/short PAIR1 with current and expanded nominal rate alphabets",
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "bounded_blocks_per_gate": blocks, "results": []}
    for index in indices:
        role = load_expert(model, offset, cache_directory(28), index, 28, True)[0]
        role_rows = []
        for rates in rate_sets:
            combined.RATES = rates
            fixed_codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                                        for rate in rates])
            stream_path = prefix.with_name(f"{prefix.stem}-{index}-{len(rates)}.bin")
            result = combined.evaluate(role, fixed_codebooks,
                                       workers, False, blocks, index, root / "research", stream_path)
            stream = stream_path.read_bytes()
            selected = block_sample(role, blocks)
            decoded = decode_custom_stream(stream, rates, role["original"].shape[0], role["original"].shape[1],
                                           fixed_codebooks, selected["ids"], role["tiles"])
            metrics = combined.region_metrics(selected, decoded["public"])
            result["decoded_metrics"] = metrics
            result["rate_counts"] = {str(int(rate)): int(np.sum(decoded["selection"] == option))
                                     for option, rate in enumerate(rates)}
            result["rate_count"] = len(rates)
            result["stream_sha256"] = hashlib.sha256(stream).hexdigest()
            role_rows.append(result)
            print(json.dumps({"index": index, "rate_count": len(rates), "metrics": metrics,
                              "bytes": result["candidate_accounted_bytes"],
                              "rate_counts": result["rate_counts"]}), flush=True)
        current, expanded = role_rows
        output["results"].append({"index": index, "current": current, "expanded": expanded,
                                  "equal_budget_mse_improvement": expanded["candidate_metrics"]["sse"] <
                                  current["candidate_metrics"]["sse"] and
                                  expanded["candidate_accounted_bytes"] <= current["candidate_accounted_bytes"]})
    output["elapsed_seconds"] = 0.0
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded fixed-table expanded-rate evaluation")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298])
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    output = run([CURRENT_RATES, EXPANDED_RATES], args.indices, args.blocks, args.workers,
                 args.output.with_suffix(""))
    output["endpoint_22"] = {"status": "unsupported_by_fixed_PAIR1", "minimum_native_rate_n": 24,
                             "reason": "The shipped PAIR1 table and full/short encoders accept even rates 24..64; rate 22 has no native fixed-table representation."}
    output["elapsed_seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
