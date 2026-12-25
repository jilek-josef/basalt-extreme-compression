#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from datafree_proxy_ablation import apply_row_gram, build_weighted_cache, row_gram_sse, weighted_direction
from fp4_entropy import model_header
from sparse_residual_v2_fullpin_cuda import encode_natural
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder

ROOT = Path(__file__).resolve().parents[1]
RATE_N = 28


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only identity, diagonal and block-correlated downstream selection")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298])
    parser.add_argument("--roles", choices=("gate", "up"), nargs="+", default=["gate", "up"])
    parser.add_argument("--methods", choices=("identity", "diagonal", "correlation"), nargs="+",
                        default=["diagonal", "correlation"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "downstream-correlation-screen.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    short_encoder = TileEncoder(1, "cuda")
    permutation = tensor_core_perm()
    table = pair_decode(np.arange(65536, dtype=np.uint16), RATE_N).view("<f2").astype(np.float32)

    def decode(states: np.ndarray) -> np.ndarray:
        restored = np.empty((len(states), 256), dtype=np.float32)
        restored[:, permutation] = table[states].reshape(len(states), 256)
        return restored

    document = {
        "method": "Fixed-n28 full/short selection using selectable identity, diagonal, or exact 128-row Gram objectives",
        "indices": args.indices, "roles": args.roles, "methods": args.methods, "rate_n": RATE_N,
        "weight_only": True, "activation_calibration": False, "router_calibration": False,
        "fixed_bytes_and_scales": True, "complete": False, "results": [],
    }
    started = time.monotonic()
    for index in args.indices:
        loaded = load_expert(model, offset, cache_directory(RATE_N), index, RATE_N, True)
        roles = {role["role"]: role for role in loaded}
        gram_started = time.monotonic()
        down64 = roles["down"]["original"].astype(np.float64)
        gram = down64.T @ down64
        gram /= np.mean(np.diag(gram))
        diagonal = np.diag(gram).copy()
        gram_seconds = time.monotonic() - gram_started
        expert = {"index": index, "gram_seconds": gram_seconds,
                  "off_diagonal_frobenius_over_diagonal_frobenius": float(np.sqrt(
                      max(0.0, float(np.sum(gram * gram) - np.sum(diagonal * diagonal)) /
                          np.sum(diagonal * diagonal)))), "roles": []}
        for role_name in args.roles:
            role_started = time.monotonic()
            role = roles[role_name]
            original = role["original"]
            rows, cols = original.shape
            full = encode_natural(role["tiles"], RATE_N, 64, 1)
            short_packed, _ = short_encoder.encode(role["tiles"], RATE_N, reconstruct=False)
            short = tile_codewords(short_packed, RATE_N)
            full_tiles = decode(full)
            short_tiles = decode(short)
            baseline = inverse_regularize(untile(short_tiles, rows, cols), role["suh"], role["svh"])
            candidates = {"baseline": {"public": baseline, "accepted": 0}}
            correlation_cache = None
            for method in args.methods:
                weights = np.maximum(diagonal, 0.1) if method == "diagonal" else None
                if method == "correlation":
                    correlation_cache = build_weighted_cache(role["suh"], role["svh"], rows, cols,
                                                              None, None, workers=4)
                    apply_row_gram(correlation_cache, gram)
                    cache = correlation_cache
                else:
                    cache = build_weighted_cache(role["suh"], role["svh"], rows, cols, weights, None, workers=4)
                chosen = weighted_direction(original, full, short, full_tiles, short_tiles,
                                            np.zeros(len(short), dtype=np.int64), role["suh"], role["svh"],
                                            cache, True, weights, None, args.workers)
                candidates[method] = {"public": chosen["public"], "accepted": chosen["accepted"]}
                if method != "correlation":
                    del cache
            if correlation_cache is None:
                correlation_cache = build_weighted_cache(role["suh"], role["svh"], rows, cols, None, None, workers=4)
                for block in correlation_cache:
                    br = block["br"]
                    block["row_gram"] = gram[br:br + 128, br:br + 128]
            row = {"role": role_name, "energy": float(np.sum(original.astype(np.float64) ** 2)),
                   "candidates": {}}
            for name, candidate in candidates.items():
                residual = candidate["public"].astype(np.float64) - original.astype(np.float64)
                row["candidates"][name] = {**reconstruction_metrics(original, candidate["public"]),
                                           "accepted_tiles": candidate["accepted"],
                                           "block_gram_sse": row_gram_sse(residual, correlation_cache)}
            row["best_candidate"] = min(row["candidates"], key=lambda name: row["candidates"][name]["relative_mse"])
            row["elapsed_seconds"] = time.monotonic() - role_started
            expert["roles"].append(row)
            document["elapsed_seconds"] = time.monotonic() - started
            args.output.write_text(json.dumps(document, indent=2) + "\n")
            print(json.dumps({"index": index, "role": role_name, "best": row["best_candidate"],
                              "candidates": row["candidates"], "elapsed_seconds": row["elapsed_seconds"]}), flush=True)
        document["results"].append(expert)
        args.output.write_text(json.dumps(document, indent=2) + "\n")
    for name in ("baseline", *args.methods):
        roles = [role for expert in document["results"] for role in expert["roles"]]
        document.setdefault("aggregate", {})[name] = {
            "relative_mse": sum(role["candidates"][name]["relative_mse"] * role["energy"] for role in roles) /
                            sum(role["energy"] for role in roles),
            "mean_role_cosine": float(np.mean([role["candidates"][name]["cosine"] for role in roles])),
            "block_gram_sse": sum(role["candidates"][name]["block_gram_sse"] for role in roles),
        }
    document["complete"] = True
    document["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"complete": True, "aggregate": document["aggregate"],
                      "elapsed_seconds": document["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
