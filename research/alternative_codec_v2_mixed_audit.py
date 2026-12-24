#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined import public_for_tiles, region_metrics
from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from alternative_codec_v2_pair import PERMUTATION
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode
from sparse_residual_v2_variable_rate import all_exact_option_deltas
from stq import tile_codewords
from stq_datafree import TileEncoder, all_tiles

RATES = np.asarray([24, 26, 28, 30, 32, 34, 36], dtype=np.int64)


def main() -> None:
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    role = load_expert(model, offset, cache_directory(28), 12051, 28, True)[0]
    rows, cols = role["original"].shape
    ids = np.arange(len(role["tiles"]), dtype=np.int64)
    selected = {"ids": ids, "original": all_tiles(role["original"])[ids].ravel()}
    short_encoder = TileEncoder(12, "cpu")
    output = {"method": "Full-gate over-budget references for the mixed-rate rejection audit",
              "index": 12051, "activation_calibration": False, "text_calibration": False,
              "routing_calibration": False, "hessian_fisher_calibration": False, "results": []}
    for rate in (34, 36):
        full_states = encode(role["tiles"][:, PERMUTATION], rate, 64, 12)
        short_packed, _ = short_encoder.encode(role["tiles"], rate, reconstruct=False)
        short_states = tile_codewords(short_packed, rate)
        full_tiles = decode_states(full_states, rate)
        short_tiles = decode_states(short_states, rate)
        full_public = public_for_tiles(role, ids, full_tiles)
        residual = full_public.astype(np.float64) - role["original"].astype(np.float64)
        delta = all_exact_option_deltas(residual, role["suh"], role["svh"], full_tiles,
                                        short_tiles[None, :, :])[:, 0]
        use_short = delta < 0
        states = np.where(use_short[:, None], short_states, full_states)
        tiles = np.where(use_short[:, None], short_tiles, full_tiles)
        public = public_for_tiles(role, ids, tiles)
        metrics = region_metrics(selected, public)
        selection = np.full(len(ids), 5 if rate == 34 else 6, dtype=np.int64)
        stream = serialize_custom_stream(states, selection, np.zeros(len(ids), dtype=np.int64),
                                         RATES, role["suh"], role["svh"])
        decoded = decode_custom_stream(stream, RATES, rows, cols, fixed_codebooks(RATES))
        np.testing.assert_array_equal(decoded["states"], states)
        np.testing.assert_array_equal(decoded["tiles"], tiles)
        np.testing.assert_array_equal(decoded["public"], public)
        path = root / "results" / f"alternative-codec-v2-mixed-rates-overbudget-12051-n{rate}.bin"
        path.write_bytes(stream)
        row = {"rate_n": rate, "metrics": metrics, "stream_bytes": len(stream),
               "short_tiles": int(use_short.sum()), "stream_path": str(path),
               "stream_sha256": hashlib.sha256(stream).hexdigest(), "decode_verified": True}
        output["results"].append(row)
        output_path = root / "results" / "alternative-codec-v2-mixed-rates-overbudget-12051.json"
        output["elapsed_seconds"] = time.monotonic() - started
        output_path.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
