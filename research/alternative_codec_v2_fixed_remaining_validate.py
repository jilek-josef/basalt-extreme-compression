#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream
from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from fp4_entropy import model_header
from sparse_residual_v2_path_codec import decode_rate_map_prefix
from pair1_tables import fixed_codebooks

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
ROLES = ("gate", "up", "down")


def main() -> None:
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    codebooks = fixed_codebooks()
    leader_document = json.loads((ROOT / "results" / "sparse-residual-v2-path-summary.json").read_text())
    output = {"method": "Complete fixed full/short PAIR1 with exact rate reallocation and lossless scale compression",
              "leader_source": "results/sparse-residual-v2-path-summary.json", "complete_roles": 6,
              "custom_codebooks_used": False, "shared_table_bytes": 0,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "experts": []}
    for index in (12051, 8298):
        loaded = load_expert(model, offset, cache_directory(28), index, 28, True)
        leader_expert = next(item for item in leader_document["experts"] if item["index"] == index)
        role_rows = []
        for role_name in ROLES:
            path = ROOT / "results" / f"alternative-codec-v2-combined-fixed-full-{index}-{role_name}.json"
            document = json.loads(path.read_text())
            result = document["results"][0]
            role = next(item for item in loaded if item["role"] == role_name)
            rows, cols = role["original"].shape
            stream = Path(result["serialized_stream_path"]).read_bytes()
            assert hashlib.sha256(stream).hexdigest() == result["serialized_stream_sha256"]
            assert len(stream) == result["candidate_stream_bytes"]
            decoded = decode_custom_stream(stream, RATES, rows, cols, codebooks)
            metrics = reconstruction_metrics(role["original"], decoded["public"])
            assert abs(metrics["relative_mse"] - result["candidate_metrics"]["relative_mse"]) < 1e-12
            assert abs(metrics["cosine"] - result["candidate_metrics"]["cosine"]) < 2e-7
            selection, rate_map_bytes = decode_rate_map_prefix(stream[4:], len(role["tiles"]), len(RATES))
            flags, representation_map_bytes = decode_rate_map_prefix(stream[4 + rate_map_bytes:], len(role["tiles"]), 2)
            assert not np.any(flags)
            trellis_bytes = int(2 * RATES[selection].sum())
            scale_bytes = int.from_bytes(stream[:4], "little")
            padding_bytes = len(stream) - 4 - rate_map_bytes - representation_map_bytes - trellis_bytes - scale_bytes
            assert padding_bytes == 0 and representation_map_bytes == result["representation_map_bytes"]
            leader = next(item for item in leader_expert["roles"] if item["role"] == role_name)
            candidate_bytes = len(stream)
            role_rows.append({
                "role": role_name, "relative_mse": metrics["relative_mse"], "cosine": metrics["cosine"],
                "stream_bytes": candidate_bytes, "effective_bpw": 8 * candidate_bytes / role["original"].size,
                "rate_map_bytes": rate_map_bytes, "representation_map_bytes": representation_map_bytes,
                "trellis_bytes": trellis_bytes, "compressed_scale_bytes": scale_bytes,
                "framing_bytes": 4, "padding_bytes": padding_bytes, "shared_table_bytes": 0,
                "json_path": str(path.relative_to(ROOT)), "stream_path": result["serialized_stream_path"],
                "stream_sha256": result["serialized_stream_sha256"], "independent_decode_metrics_match": True,
                "leader_relative_mse": leader["candidate_relative_mse"], "leader_cosine": leader["candidate_cosine"],
                "leader_bytes": leader["candidate_bytes"], "leader_effective_bpw": leader["candidate_effective_bpw"],
                "beats_leader": bool(metrics["relative_mse"] < leader["candidate_relative_mse"] and
                                     candidate_bytes <= leader["candidate_bytes"]),
                "mse_reduction_vs_leader": 1 - metrics["relative_mse"] / leader["candidate_relative_mse"],
            })
        fixed_mse = float(np.mean([row["relative_mse"] for row in role_rows]))
        fixed_cosine = float(np.mean([row["cosine"] for row in role_rows]))
        total_bytes = sum(row["stream_bytes"] for row in role_rows)
        leader_mse = leader_expert["candidate_relative_mse"]
        output["experts"].append({
            "index": index, "roles": role_rows, "all_roles_beat_leader": all(row["beats_leader"] for row in role_rows),
            "candidate_relative_mse": fixed_mse, "candidate_mean_role_cosine": fixed_cosine,
            "candidate_bytes": total_bytes, "candidate_effective_bpw": 8 * total_bytes / (3 * loaded[0]["original"].size),
            "leader_relative_mse": leader_mse, "leader_mean_role_cosine": leader_expert["candidate_mean_role_cosine"],
            "leader_bytes": leader_expert["candidate_bytes"],
            "leader_effective_bpw": leader_expert["candidate_effective_bpw"],
            "relative_mse_reduction_vs_leader": 1 - fixed_mse / leader_mse,
            "byte_change_vs_leader": total_bytes - leader_expert["candidate_bytes"],
            "complete_expert_win": bool(all(row["beats_leader"] for row in role_rows) and fixed_mse < leader_mse and
                                        total_bytes <= leader_expert["candidate_bytes"]),
        })
    output["all_six_roles_win"] = all(row["beats_leader"] for expert in output["experts"] for row in expert["roles"])
    output["complete_expert_candidates"] = [{"index": expert["index"],
                                             "relative_mse": expert["candidate_relative_mse"],
                                             "mean_role_cosine": expert["candidate_mean_role_cosine"],
                                             "bytes": expert["candidate_bytes"],
                                             "effective_bpw": expert["candidate_effective_bpw"],
                                             "relative_mse_reduction_vs_leader": expert["relative_mse_reduction_vs_leader"]}
                                            for expert in output["experts"]]
    path = ROOT / "results" / "alternative-codec-v2-fixed-complete-summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
