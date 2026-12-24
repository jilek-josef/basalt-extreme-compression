#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
from fp4_entropy import model_header

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)


def main() -> None:
    binary = ROOT / "build" / "research" / "native_fixed_stream"
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-I", "basalt/include",
                    "research/native_fixed_stream.cpp", "-o", str(binary), "-lz"], cwd=ROOT, check=True)
    base = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(base)["sections"]["experts"]["offset"]
    original_summary = json.loads((ROOT / "results" / "alternative-codec-v2-fixed-complete-summary.json").read_text())
    fresh_summary = json.loads((ROOT / "results" / "sparse-residual-v2-scale-summary.json").read_text())
    inventory = [(expert["index"], role) for expert in original_summary["experts"] for role in expert["roles"]]
    inventory += [(expert["index"], role) for expert in fresh_summary["experts"] for role in expert["roles"]]
    results = []
    with tempfile.TemporaryDirectory(prefix="native-fixed-stream-") as temporary:
        temporary_path = Path(temporary)
        for index, record in inventory:
            role = next(item for item in load_expert(base, offset, cache_directory(28), index, 28, True)
                        if item["role"] == record["role"])
            rows, cols = role["original"].shape
            stream_path = ROOT / record["stream_path"]
            stream = stream_path.read_bytes()
            assert hashlib.sha256(stream).hexdigest() == record["stream_sha256"]
            decoded = decode_custom_stream(stream, RATES, rows, cols, fixed_codebooks(RATES))
            runs = []
            for iteration in range(3):
                reconstruction_path = temporary_path / "weights.f32"
                scales_path = temporary_path / "scales.f16"
                completed = subprocess.run([str(binary), str(stream_path), str(rows), str(cols),
                                            str(reconstruction_path), str(scales_path)], cwd=ROOT, check=True,
                                           capture_output=True, text=True)
                native = np.fromfile(reconstruction_path, dtype=np.float32).reshape(rows, cols)
                np.testing.assert_array_equal(native, decoded["public"])
                assert scales_path.read_bytes() == role["suh"].tobytes() + role["svh"].tobytes()
                runs.append(json.loads(completed.stdout))
            metrics = reconstruction_metrics(role["original"], native)
            assert abs(metrics["relative_mse"] - record["relative_mse"]) < 1e-10
            assert abs(metrics["cosine"] - record["cosine"]) < 2e-7
            results.append({"index": index, "role": record["role"], "stream_path": record["stream_path"],
                            "stream_sha256": record["stream_sha256"], "bitwise_reconstruction_match": True,
                            "exact_fp16_scale_match": True, "relative_mse": metrics["relative_mse"],
                            "cosine": metrics["cosine"],
                            "decode_ms_median": statistics.median(run["decode_ms"] for run in runs),
                            "max_rss_kb_median": statistics.median(run["max_rss_kb"] for run in runs),
                            "workspace_bytes_median": statistics.median(run["workspace_bytes"] for run in runs)})
            print(json.dumps(results[-1]), flush=True)
        malformed = []
        source = inventory[0][1]
        stream_path = ROOT / source["stream_path"]
        role = load_expert(base, offset, cache_directory(28), 12051, 28, True)[0]
        rows, cols = role["original"].shape
        valid = stream_path.read_bytes()
        cases = {
            "truncated": valid[:-1],
            "trailing_byte": valid + b"\x00",
            "bad_precision": valid[:14] + b"\x0d" + valid[15:],
            "corrupt_scales": valid[:-1] + bytes([valid[-1] ^ 1]),
        }
        for name, data in cases.items():
            path = temporary_path / f"{name}.bin"
            path.write_bytes(data)
            completed = subprocess.run([str(binary), str(path), str(rows), str(cols)], cwd=ROOT,
                                       capture_output=True, text=True)
            assert completed.returncode != 0, name
            malformed.append({"case": name, "rejected": True, "diagnostic": completed.stderr.strip()})
        bad_geometry = subprocess.run([str(binary), str(stream_path), "2303", str(cols)], cwd=ROOT,
                                      capture_output=True, text=True)
        assert bad_geometry.returncode != 0
        malformed.append({"case": "bad_geometry", "rejected": True, "diagnostic": bad_geometry.stderr.strip()})
    output = {"method": "Standalone native fixed full/short variable-rate PAIR1 reader proof",
              "streams_verified": len(results), "all_bitwise_reconstruction_and_scale_matches": True,
              "all_stream_hashes_verified": True, "malformed_cases": malformed,
              "results": results, "dependency": "System zlib already installed; no added package or Basalt production change",
              "benchmark_scope": "Standalone parse plus full-matrix reconstruction only; no full-model speed claim",
              "production_comparison": "Not measured: existing native PAIR1 uses a single-rate pair-major pack, whereas this proof reads the self-delimiting research stream format",
              "integration_blocker": "Production ingestion needs a registered variable-rate container and pair-major layout conversion or a separate reader path; existing single-rate pack behavior was not changed",
              "engram_and_non_routed_components_changed": False}
    path = ROOT / "results" / "native-fixed-stream-verification.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(path), "streams_verified": len(results), "malformed_cases": len(malformed)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
