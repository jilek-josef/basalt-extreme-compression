#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert, untile
from fp4_entropy import model_header
from quad_codebook_screen import sample_coordinates
from quad_trellis import GroupSearch, decode_groups, pack_states
from stq import pair_decode, tensor_core_perm, tile_weights
from stq_datafree import TileEncoder, sample_tiles
from trellis_codebook_screen import original_error


def search_tiles(search: GroupSearch, tiles: np.ndarray, workers: int, pin_pass: int) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        states = list(pool.map(lambda tile: search.run(tile, pin_pass=pin_pass), tiles))
    return np.asarray(states)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare full and shortened tail-biting PAIR1 searches")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--indices", default="12051,8298")
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--tiles", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",")]
    if not indices or args.tiles <= 0 or args.workers <= 0:
        parser.error("indices, tiles and workers must be nonempty and positive")
    started = time.monotonic()
    offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    encoder = TileEncoder(args.workers, "cpu")
    pair = pair_decode(np.arange(65536, dtype=np.uint16), args.rate_n).view("<f2").astype(np.float32)
    permutation = tensor_core_perm()
    results = []
    for index in indices:
        for role in load_expert(args.model, offset, cache, index, args.rate_n, True):
            original = role["original"]
            rows, cols = original.shape
            scaled = untile(role["tiles"], rows, cols)
            tiles = sample_tiles(scaled)[:args.tiles]
            search = GroupSearch(args.rate_n, 2, pair)
            short_states = search_tiles(search, tiles[:, permutation], args.workers, 32)
            full_states = search_tiles(search, tiles[:, permutation], args.workers, 64)
            short = decode_groups(pack_states(short_states, args.rate_n, 2), args.rate_n, 2, pair)
            full = decode_groups(pack_states(full_states, args.rate_n, 2), args.rate_n, 2, pair)
            production_packed, _ = encoder.encode(tiles, args.rate_n, reconstruct=False)
            production = tile_weights(production_packed, args.rate_n).view("<f2").astype(np.float32)
            coordinates = sample_coordinates(rows, cols)[:args.tiles]
            energy = float(np.sum(original.astype(np.float64) ** 2))
            short_error = original_error(tiles, short, scaled, coordinates, role, energy)
            full_error = original_error(tiles, full, scaled, coordinates, role, energy)
            short_mse = float(np.mean((short - tiles) ** 2))
            full_mse = float(np.mean((full - tiles) ** 2))
            row = {
                "index": index,
                "layer": index // 384,
                "expert": index % 384,
                "role": role["role"],
                "shortened_normalized_mse": short_mse,
                "full_normalized_mse": full_mse,
                "normalized_mse_ratio": full_mse / short_mse,
                "shortened_original_error": short_error,
                "full_original_error": full_error,
                "original_error_reduction": 1 - full_error / short_error,
                "changed_tiles": int(np.sum(np.any(short_states != full_states, axis=1))),
                "shortened_production_value_match_fraction": float(np.mean(short == production)),
            }
            results.append(row)
            print(json.dumps(row), flush=True)
    result = {
        "method": "NumPy full closing-state pass versus the shortened pass for the fixed normalized PAIR1 objective",
        "indices": indices,
        "rate_n": args.rate_n,
        "tiles_per_role": args.tiles,
        "activation_calibration": False,
        "routing_calibration": False,
        "additional_bits": 0,
        "decoder_changed": False,
        "results": results,
        "mean_original_error_reduction": float(np.mean([r["original_error_reduction"] for r in results])),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            f"The comparison uses {args.tiles} sampled tiles per projection, not complete matrices.",
            "The full pass optimizes the normalized fixed-table objective; it is not a global original-domain or arbitrary-codebook proof.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
