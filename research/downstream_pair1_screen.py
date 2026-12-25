#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from datafree_proxy_ablation import downstream_refinement, output_metrics, silu
from fp4_entropy import model_header
from sparse_residual_v2_fullpin_cuda import encode_natural
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder

ROOT = Path(__file__).resolve().parents[1]
RATE_N = 28


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick fixed-n28 strict versus proxy-only downstream screen")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298, 1001, 7003])
    parser.add_argument("--roles", choices=("gate", "up", "down"), nargs="+", default=["gate", "up", "down"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "downstream-pair1-screen.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.monotonic()
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    short_encoder = TileEncoder(1, "cuda")
    permutation = tensor_core_perm()
    table = pair_decode(np.arange(65536, dtype=np.uint16), RATE_N).view("<f2").astype(np.float32)

    def decode(states: np.ndarray) -> np.ndarray:
        restored = np.empty((len(states), 256), dtype=np.float32)
        restored[:, permutation] = table[states].reshape(len(states), 256)
        return restored

    output = {
        "method": "Fixed-n28 PAIR1 strict and proxy-only downstream refinement on the older compact representation",
        "rate_n": RATE_N,
        "indices": args.indices,
        "roles": args.roles,
        "activation_calibration": False,
        "text_calibration": False,
        "full_model_kld_evaluated": False,
        "rates_maps_and_scales_unchanged": True,
        "experts": [],
    }
    aggregate = {name: [] for name in ("baseline", "strict", "proxy_only")}
    output_changes = {name: [] for name in ("strict", "proxy_only")}
    for index in args.indices:
        roles = [role for role in load_expert(model, offset, cache_directory(RATE_N), index, RATE_N, True)
                 if role["role"] in args.roles]
        originals = {role["role"]: role["original"] for role in roles}
        down_original = originals["down"]
        matrices = {name: {} for name in aggregate}
        role_rows = []
        x = np.random.default_rng(90211 + index).standard_normal((512, 2304), dtype=np.float32)
        gate_original = x @ originals["gate"].T
        up_original = x @ originals["up"].T
        expert_original = silu(gate_original) * up_original @ down_original.T
        for role in roles:
            name = role["role"]
            original = role["original"]
            rows, cols = original.shape
            full = encode_natural(role["tiles"], RATE_N, 64, 1)
            short_packed, _ = short_encoder.encode(role["tiles"], RATE_N, reconstruct=False)
            short = tile_codewords(short_packed, RATE_N)
            full_tiles = decode(full)
            short_tiles = decode(short)
            baseline_public = inverse_regularize(untile(short_tiles, rows, cols), role["suh"], role["svh"])
            matrices["baseline"][name] = baseline_public
            baseline_metrics = reconstruction_metrics(original, baseline_public)
            record = {"role": name, "baseline": baseline_metrics, "variants": {}}
            selection = np.zeros(len(short), dtype=np.int64)
            for variant, guard in (("strict", True), ("proxy_only", False)):
                chosen = downstream_refinement(role, selection, short, short_tiles, full[None], short[None],
                                                full_tiles[None], short_tiles[None], down_original,
                                                block_workers=args.workers, guard_original_mse=guard)
                matrices[variant][name] = chosen["public"]
                metrics = reconstruction_metrics(original, chosen["public"])
                record["variants"][variant] = {
                    **metrics,
                    "original_weight_mse_non_worse": metrics["relative_mse"] <= baseline_metrics["relative_mse"],
                    "direction": chosen["direction"],
                    "accepted_full_to_short": chosen["accepted_full_to_short"],
                    "accepted_short_to_full": chosen["accepted_short_to_full"],
                    "states_differ_from_baseline": bool(np.any(chosen["states"] != short)),
                }
            role_rows.append(record)
        for variant in aggregate:
            aggregate[variant].append(float(np.mean([
                reconstruction_metrics(originals[role["role"]], matrices[variant][role["role"]])["relative_mse"]
                for role in roles
            ])))
        full_outputs = {}
        for variant in aggregate:
            hidden = silu(x @ matrices[variant]["gate"].T) * (x @ matrices[variant]["up"].T)
            full_outputs[variant] = output_metrics(expert_original, hidden @ matrices[variant]["down"].T)
        for variant in ("strict", "proxy_only"):
            output_changes[variant].append(100 * (full_outputs[variant]["relative_mse"] /
                                                  full_outputs["baseline"]["relative_mse"] - 1.0))
        row = {"index": index, "roles": role_rows, "full_expert_output_metrics": full_outputs}
        output["experts"].append(row)
        print(json.dumps({"index": index, "full_expert_output_metrics": full_outputs}), flush=True)
    output["mean_role_relative_mse"] = {name: float(np.mean(values)) for name, values in aggregate.items()}
    output["mean_synthetic_output_mse_change_percent"] = {
        name: float(np.mean(values)) for name, values in output_changes.items()
    }
    output["elapsed_seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "experts"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
