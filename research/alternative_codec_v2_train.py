#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from alternative_codec_v2_exact import TRAIN_EXACT, exact_update
from alternative_codec_v2_pair import PERMUTATION, TRAIN_INDICES, encode_custom, update_codebook
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from quad_trellis import pack_states
from rans import StaticModel
from stq import pair_decode


def byte_frequencies(states: np.ndarray) -> np.ndarray:
    packed = pack_states(states, 28, 2)
    bytes_by_position = packed.view(np.uint8).reshape(len(packed), 56)
    return np.stack([StaticModel(np.bincount(bytes_by_position[:, column], minlength=256), precision=12).freq
                     for column in range(56)]).astype(np.uint16)


def main() -> None:
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    cache = cache_directory(28)
    initial = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
    pair_parts = []
    for index in TRAIN_INDICES:
        for role in load_expert(model, offset, cache, index, 28, False):
            pair_parts.append(role["tiles"][::64])
    pair_tiles = np.concatenate(pair_parts)
    pair_codebook = initial.copy()
    pair_history = []
    for iteration in range(1, 3):
        states = encode_custom(pair_tiles[:, PERMUTATION], 28, pair_codebook, 16, 12)
        pair_codebook, info = update_codebook(states, pair_tiles, initial, pair_codebook, 128.0)
        pair_history.append({"iteration": iteration, **info})
        print(json.dumps({"pair": pair_history[-1]}), flush=True)
    exact_roles = [role for index in TRAIN_EXACT for role in load_expert(model, offset, cache, index, 28, True)]
    exact_ids = [np.arange(0, len(role["tiles"]), 128) for role in exact_roles]
    exact_codebook = initial.copy()
    exact_history = []
    for iteration in range(1, 5):
        exact_codebook, info = exact_update(exact_roles, exact_ids, exact_codebook, initial, 1.0, 32.0, 12)
        exact_history.append({"iteration": iteration, **info})
        print(json.dumps({"exact": exact_history[-1]}), flush=True)
    frequency_models = {}
    for name, codebook in (("fixed", initial), ("pair", pair_codebook), ("exact", exact_codebook)):
        states = encode_custom(pair_tiles[::8, PERMUTATION], 28, codebook, 16, 12)
        frequency_models[name] = byte_frequencies(states)
        print(json.dumps({"frequency_model": name, "tiles": len(states)}), flush=True)
    np.save(root / "research" / "alternative_codec_v2_pair_codebook.npy", pair_codebook.astype(np.float16))
    np.save(root / "research" / "alternative_codec_v2_exact_codebook.npy", exact_codebook.astype(np.float16))
    np.save(root / "research" / "alternative_codec_v2_rans_frequencies.npy",
            np.stack([frequency_models[name] for name in ("fixed", "pair", "exact")]))
    output = {"method": "Deterministic shared artifacts for complete custom-trellis validation",
              "train_indices_pair": list(TRAIN_INDICES), "train_indices_exact": list(TRAIN_EXACT),
              "pair_history": pair_history, "exact_history": exact_history,
              "pair_codebook_bytes": 262144, "exact_codebook_bytes": 262144,
              "rans_frequency_bytes_per_model": 56 * 256 * 2,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "elapsed_seconds": time.monotonic() - started}
    (root / "results" / "alternative-codec-v2-training-artifacts.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
