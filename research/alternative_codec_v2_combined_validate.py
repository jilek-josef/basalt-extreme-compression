#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream
from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from sparse_residual_v2_path_codec import decode_rate_map_prefix

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
SHARED_BYTES = 5 * 262144
SHARED_BPW = 8 * SHARED_BYTES / (LAYERS * EXPERTS * EXPERT_WEIGHTS)


def main() -> None:
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    codebooks = np.load(ROOT / "research" / "alternative_codec_v2_combined_codebooks.npy")
    leader_document = json.loads((ROOT / "results" / "sparse-residual-v2-path-summary.json").read_text())
    output = {"method": "Independent saved-stream validation of complete custom and fixed combined-codec gates",
              "leader_source": "results/sparse-residual-v2-path-summary.json",
              "shared_custom_codebook_bytes": SHARED_BYTES, "shared_custom_bpw": SHARED_BPW,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "experts": []}
    for index in (12051, 8298):
        role = load_expert(model, offset, cache_directory(28), index, 28, True)[0]
        rows, cols = role["original"].shape
        leader_expert = next(item for item in leader_document["experts"] if item["index"] == index)
        leader = next(item for item in leader_expert["roles"] if item["role"] == "gate")
        representations = {}
        combined_results = []
        for name in ("fixed", "custom"):
            path = ROOT / "results" / f"alternative-codec-v2-combined-{name}-full-{index}-gate.json"
            document = json.loads(path.read_text())
            result = document["results"][0]
            stream = Path(result["serialized_stream_path"]).read_bytes()
            assert hashlib.sha256(stream).hexdigest() == result["serialized_stream_sha256"]
            assert len(stream) == result["candidate_stream_bytes"]
            decoded = decode_custom_stream(stream, RATES, rows, cols, codebooks)
            metrics = reconstruction_metrics(role["original"], decoded["public"])
            assert abs(metrics["relative_mse"] - result["candidate_metrics"]["relative_mse"]) < 1e-12
            assert abs(metrics["cosine"] - result["candidate_metrics"]["cosine"]) < 2e-7
            selection, rate_map_bytes = decode_rate_map_prefix(stream[4:], len(role["tiles"]), len(RATES))
            flags, representation_map_bytes = decode_rate_map_prefix(stream[4 + rate_map_bytes:], len(role["tiles"]), 2)
            trellis_bytes = int(2 * RATES[selection].sum())
            scale_bytes = int.from_bytes(stream[:4], "little")
            padding_bytes = len(stream) - 4 - rate_map_bytes - representation_map_bytes - trellis_bytes - scale_bytes
            assert padding_bytes == 0
            assert representation_map_bytes == result["representation_map_bytes"]
            assert scale_bytes == result["scale_bytes"]
            accounted_bytes = len(stream) + (SHARED_BYTES / (LAYERS * EXPERTS) if name == "custom" else 0)
            assert abs(accounted_bytes - result["candidate_accounted_bytes"]) < 1e-8
            representations[name] = {
                "relative_mse": metrics["relative_mse"], "cosine": metrics["cosine"],
                "stream_bytes": len(stream), "accounted_bytes": accounted_bytes,
                "effective_bpw": 8 * len(stream) / role["original"].size + (SHARED_BPW if name == "custom" else 0.0),
                "rate_map_bytes": rate_map_bytes, "representation_map_bytes": representation_map_bytes,
                "trellis_bytes": trellis_bytes, "compressed_scale_bytes": scale_bytes,
                "framing_bytes": 4, "padding_bytes": padding_bytes,
                "custom_tiles": int(flags.sum()), "shared_bytes": SHARED_BYTES if name == "custom" else 0,
                "json_path": str(path.relative_to(ROOT)),
                "stream_path": result["serialized_stream_path"], "stream_sha256": result["serialized_stream_sha256"],
                "independent_decode_metrics_match": True,
            }
            combined_results.append(result)
        fixed, custom = representations["fixed"], representations["custom"]
        leader_row = {"relative_mse": leader["candidate_relative_mse"], "cosine": leader["candidate_cosine"],
                      "bytes": leader["candidate_bytes"], "effective_bpw": leader["candidate_effective_bpw"]}
        for name, candidate in representations.items():
            candidate["beats_leader"] = bool(candidate["relative_mse"] < leader_row["relative_mse"] and
                                             candidate["accounted_bytes"] <= leader_row["bytes"])
            candidate["mse_reduction_vs_leader"] = 1 - candidate["relative_mse"] / leader_row["relative_mse"]
        custom_effect = {
            "custom_relative_mse_increase_over_fixed": custom["relative_mse"] / fixed["relative_mse"] - 1,
            "custom_accounted_byte_change_over_fixed": custom["accounted_bytes"] - fixed["accounted_bytes"],
            "custom_has_incremental_mse_gain_over_fixed": custom["relative_mse"] < fixed["relative_mse"],
            "preferred_representation": "fixed_short_only",
        }
        output["experts"].append({"index": index, "role": "gate", "leader": leader_row,
                                  "fixed": fixed, "custom": custom, "custom_effect": custom_effect})
        combined_path = ROOT / "results" / f"alternative-codec-v2-combined-full-{index}-gate.json"
        combined = json.loads(combined_path.read_text())
        combined["results"] = combined_results
        combined_path.write_text(json.dumps(combined, indent=2) + "\n")
    output["conclusion"] = {
        "custom_increment_over_fixed_exists_on_both_gates": False,
        "custom_and_fixed_both_beat_leader_on_both_gates": all(e["custom"]["beats_leader"] and e["fixed"]["beats_leader"]
                                                                  for e in output["experts"]),
        "interpretation": "Scale compression and exact rate reallocation produce the main full-gate gain. The bounded custom-table increment reverses on both complete gates; the fixed-table ablation has lower MSE on both.",
    }
    path = ROOT / "results" / "alternative-codec-v2-combined-summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
