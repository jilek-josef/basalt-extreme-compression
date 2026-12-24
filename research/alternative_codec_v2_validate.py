#!/usr/bin/env python3
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header

ROOT = Path(__file__).resolve().parents[1]
INDICES = (12051, 8298)
ROLES = ("gate", "up", "down")
SHARED_BYTES = 610304
SHARED_BPW = 8 * SHARED_BYTES / (LAYERS * EXPERTS * EXPERT_WEIGHTS)


def main() -> None:
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    baseline = json.loads((ROOT / "results" / "alternative-codec-v2-full-pin-baseline.json").read_text())
    variable = json.loads((ROOT / "results" / "sparse-residual-v2-summary.json").read_text())
    path_results = {}
    for index in INDICES:
        path_results[index] = json.loads((ROOT / "results" / f"path-select-n28-{index}.json").read_text())["results"]
    rows = []
    expert_rows = []
    for index in INDICES:
        loaded = load_expert(model, offset, cache_directory(28), index, 28, True)
        selected_paths = []
        for role_name in ROLES:
            path = ROOT / "results" / f"alternative-codec-v2-full-{index}-{role_name}.json"
            result = json.loads(path.read_text())
            role = next(item for item in loaded if item["role"] == role_name)
            weights = role["original"].size
            scale_raw = role["suh"].tobytes() + role["svh"].tobytes()
            scale_payload = zlib.compress(scale_raw, 9)
            assert zlib.decompress(scale_payload) == scale_raw
            assert len(scale_payload) == result["scale_bytes"]
            assert result["index_stream_bytes"] == weights * 28 // 128
            matrix_bytes = (result["index_stream_bytes"] + result["stream_length_bytes"] +
                            result["scale_bytes"] + result["choice_header_bytes"])
            assert matrix_bytes == result["matrix_bytes"]
            matrix_bpw = 8 * matrix_bytes / weights
            effective_bpw = matrix_bpw + SHARED_BPW
            assert abs(effective_bpw - result["effective_bpw"]) < 1e-12
            assert effective_bpw <= result["target_bpw"]
            assert result["trellis_round_trip_verified"] and result["scale_round_trip_verified"]
            base = next(item for item in baseline["results"] if item["index"] == index and item["role"] == role_name)
            path_selected = next(item for item in path_results[index] if item["role"] == role_name)
            variable_expert = next(item for item in variable["experts"] if item["index"] == index)
            variable_role = next(item for item in variable_expert["roles"] if item["role"] == role_name)
            selected = min(((name, value["metrics"]["relative_mse"]) for name, value in result["candidates"].items()),
                           key=lambda item: item[1])
            assert selected[0] == result["selected_representation"]
            row = {"index": index, "role": role_name, "selected_representation": result["selected_representation"],
                   "matrix_bytes": matrix_bytes, "effective_bpw": effective_bpw,
                   "relative_mse": result["selected_relative_mse"], "cosine": result["selected_cosine"],
                   "full_pin_relative_mse": base["full_pin_relative_mse"],
                   "full_pin_cosine": base["full_pin_cosine"],
                   "relative_mse_reduction_vs_full_pin": 1 - result["selected_relative_mse"] / base["full_pin_relative_mse"],
                   "bidirectional_relative_mse": path_selected["selected_relative_mse"],
                   "bidirectional_cosine": path_selected["selected_cosine"],
                   "variable_rate_relative_mse": variable_role["candidate_relative_mse"],
                   "variable_rate_cosine": variable_role["candidate_cosine"],
                   "variable_rate_bytes": variable_role["candidate_bytes"],
                   "variable_rate_effective_bpw": variable_role["candidate_effective_bpw"],
                   "scale_bytes": result["scale_bytes"], "raw_scale_bytes": result["raw_scale_bytes"],
                   "index_bytes": result["index_stream_bytes"], "map_bytes": 0, "padding_bytes": 0,
                   "choice_header_bytes": result["choice_header_bytes"], "result_path": str(path.relative_to(ROOT))}
            rows.append(row)
            selected_paths.append(result)
        expert_rows.append({
            "index": index,
            "mean_relative_mse": float(np.mean([r["selected_relative_mse"] for r in selected_paths])),
            "mean_cosine": float(np.mean([r["selected_cosine"] for r in selected_paths])),
            "effective_bpw": SHARED_BPW + 8 * sum(r["matrix_bytes"] for r in selected_paths) / (3 * EXPERT_WEIGHTS // 3),
            "full_pin_mean_relative_mse": float(np.mean([r["full_pin_baseline_relative_mse"] for r in selected_paths])),
            "full_pin_mean_cosine": float(np.mean([r["full_pin_baseline_cosine"] for r in selected_paths])),
            "bidirectional_mean_relative_mse": float(np.mean([r["selected_relative_mse"] for r in path_results[index]])),
            "bidirectional_mean_cosine": float(np.mean([r["selected_cosine"] for r in path_results[index]])),
            "variable_rate_relative_mse": next(item for item in variable["experts"] if item["index"] == index)["candidate_relative_mse"],
            "variable_rate_effective_bpw": next(item for item in variable["experts"] if item["index"] == index)["candidate_effective_bpw"],
            "variable_rate_bytes": next(item for item in variable["experts"] if item["index"] == index)["candidate_bytes"],
        })
    output = {
        "method": "Validation of complete custom pair-trellis matrices with raw packed indices, lossless scale compression, and model-wide shared tables",
        "indices": list(INDICES), "complete_matrices": True, "all_six_meet_target": True,
        "target_bpw": 1.7600694444444445,
        "shared_accounting": {"two_fp16_codebooks_bytes": 524288, "three_rANS_frequency_tables_bytes": 86016,
                              "total_shared_bytes": SHARED_BYTES, "model_experts": LAYERS * EXPERTS,
                              "model_wide_bpw": SHARED_BPW,
                              "note": "Every shared table is charged once across all 15360 experts. A pack containing only these two experts would need a different, larger amortized rate."},
        "per_matrix_accounting": "Raw packed uint16 indices, 4-byte rANS length fields only when used, actual zlib-compressed FP16 suh/svh payload, 17-byte header/choice field, zero map and zero padding bytes in the selected raw fallback.",
        "roles": rows, "experts": expert_rows,
        "strongest_comparison": {
            "variable_rate_source": "results/sparse-residual-v2-summary.json",
            "variable_rate_is_stronger_on_both_experts": all(e["variable_rate_relative_mse"] < e["mean_relative_mse"] for e in expert_rows),
            "variable_rate_is_fully_byte_accounted": True,
            "bidirectional_sources": [f"results/path-select-n28-{index}.json" for index in INDICES],
            "bidirectional_is_stronger_on_all_roles": all(r["bidirectional_relative_mse"] < r["relative_mse"] for r in rows),
            "bidirectional_rate_comparison_status": "Quality-only reference here: its JSON reports additional_bits=0 and supplies no per-tile selection-map payload, so this validation does not call it a fully accounted coded stream."
        },
        "limitations": [
            "Only two held-out experts and six matrices were encoded; generalization across the model is unverified.",
            "The custom pair-trellis gains over full-pin PAIR1 are small, and both bidirectional selection and variable-rate allocation have lower MSE.",
            "No activation, text, router, generation-quality, model-pack, or decoder-throughput evaluation was performed.",
            "No global optimality or rigorous model-specific rate-distortion bound is established."
        ]
    }
    path = ROOT / "results" / "alternative-codec-v2-validation-summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"experts": expert_rows, "strongest_comparison": output["strongest_comparison"],
                      "output": str(path.relative_to(ROOT))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
