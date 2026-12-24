#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_pair import PERMUTATION, TRAIN_INDICES, encode_custom
from alternative_codec_v2_train import byte_frequencies
from ae_weight_screen import cache_directory, load_expert, untile
from fp4_entropy import model_header
from stq import pair_decode
from stq_datafree import sample_tiles


def main() -> None:
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    fixed = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
    pair = np.load(root / "research" / "alternative_codec_v2_pair_codebook.npy").astype(np.float32)
    exact = np.load(root / "research" / "alternative_codec_v2_exact_codebook.npy").astype(np.float32)
    states_by_name = {"fixed": [], "pair": [], "exact": []}
    for index in TRAIN_INDICES:
        for role in load_expert(model, offset, cache_directory(28), index, 28, False):
            rows, cols = role["original_shape"] if "original_shape" in role else ((2304, 5120) if role["role"] != "down" else (5120, 2304))
            tiles = sample_tiles(untile(role["tiles"], rows, cols))
            for name, codebook in (("fixed", fixed), ("pair", pair), ("exact", exact)):
                states_by_name[name].append(encode_custom(tiles[:, PERMUTATION], 28, codebook, 64, 12))
        print(json.dumps({"frequency_training_expert": index}), flush=True)
    frequencies = []
    rates = {}
    for name in ("fixed", "pair", "exact"):
        states = np.concatenate(states_by_name[name])
        frequencies.append(byte_frequencies(states))
        rates[name] = {"tiles": len(states)}
    np.save(root / "research" / "alternative_codec_v2_rans_frequencies.npy", np.stack(frequencies))
    output = {"method": "Shared byte-position models trained on full 64-step closing-state paths",
              "train_indices": list(TRAIN_INDICES), "rates": rates,
              "unseen_symbol_rule": "Add one to normalized frequencies before the final rANS normalization",
              "elapsed_seconds": time.monotonic() - started}
    (root / "results" / "alternative-codec-v2-frequency-training.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
