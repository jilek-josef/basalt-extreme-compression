#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_pair import PERMUTATION, encode_custom, update_codebook
from ae_weight_screen import cache_directory, load_expert
from entropy_trellis_screen import original_metrics, sample
from fp4_entropy import model_header
from full_pin_fast import encode
from stq import pair_decode

RATES = (24, 26, 28, 30, 32)
TRAIN_INDICES = (0, 1, 2, 3, 17, 33, 65, 129)


def main() -> None:
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    parts = []
    for index in TRAIN_INDICES:
        for role in load_expert(model, offset, cache, index, 28, False):
            parts.append(role["tiles"][::128])
    train_tiles = np.concatenate(parts)
    held_out = [(index, load_expert(model, offset, cache, index, 28, True)[0]) for index in (12051, 8298)]
    selected = {index: sample(role, 64) for index, role in held_out}
    codebooks = []
    results = []
    for rate in RATES:
        initial = pair_decode(np.arange(65536, dtype=np.uint16), rate).view("<f2").astype(np.float32)
        codebook = initial.copy()
        history = []
        for iteration in range(1, 3):
            states = encode_custom(train_tiles[:, PERMUTATION], rate, codebook, 16, 12)
            codebook, info = update_codebook(states, train_tiles, initial, codebook, 128.0)
            history.append({"iteration": iteration, **info})
        codebooks.append(codebook.astype(np.float16))
        for index, role in held_out:
            fixed_states = encode(selected[index]["tiles"][:, PERMUTATION], rate, 64, 12)
            custom_states = encode_custom(selected[index]["tiles"][:, PERMUTATION], rate, codebook, 64, 12)
            fixed_metrics = original_metrics(role, selected[index], fixed_states, rate)
            custom_metrics = original_metrics(role, selected[index], custom_states, rate)
            row = {"index": index, "rate_n": rate, "fixed": fixed_metrics, "custom": custom_metrics,
                   "custom_error_ratio": custom_metrics["original_error"] / fixed_metrics["original_error"],
                   "history": history}
            results.append(row)
            print(json.dumps(row), flush=True)
    np.save(root / "research" / "alternative_codec_v2_combined_codebooks.npy", np.stack(codebooks))
    output = {"method": "Matched-rate deterministic custom pair-trellis codebooks for combined-codec integration",
              "rates": list(RATES), "train_indices": list(TRAIN_INDICES), "training_tiles": len(train_tiles),
              "updates_per_rate": 2, "prior_strength": 128.0, "pin_pass_training": 16,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "results": results, "elapsed_seconds": time.monotonic() - started}
    (root / "results" / "alternative-codec-v2-combined-rate-training.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": "results/alternative-codec-v2-combined-rate-training.json",
                      "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
