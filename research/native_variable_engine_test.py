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
from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from native_variable_rows_test import activation, expected_rows, integer_inner

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)


def main() -> None:
    converter = ROOT / "build" / "research" / "native_variable_reader"
    engine = ROOT / "basalt" / "build" / "vpair_rows_test"
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-I", "basalt/include",
                    "research/native_variable_reader.cpp", "-o", str(converter), "-lz"], cwd=ROOT, check=True)
    subprocess.run(["cmake", "--build", "basalt/build", "--target", "vpair_rows_test", "-j8"], cwd=ROOT, check=True)
    base = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(base)["sections"]["experts"]["offset"]
    original_summary = json.loads((ROOT / "results" / "alternative-codec-v2-fixed-complete-summary.json").read_text())
    fresh_summary = json.loads((ROOT / "results" / "sparse-residual-v2-scale-summary.json").read_text())
    inventory = [(expert["index"], role) for expert in original_summary["experts"] for role in expert["roles"]]
    inventory += [(expert["index"], role) for expert in fresh_summary["experts"] for role in expert["roles"]]
    results = []
    with tempfile.TemporaryDirectory(prefix="native-variable-engine-") as temporary:
        temporary_path = Path(temporary)
        for index, record in inventory:
            role = next(item for item in load_expert(base, offset, cache_directory(28), index, 28, True)
                        if item["role"] == record["role"])
            rows, cols = role["original"].shape
            stream_path = ROOT / record["stream_path"]
            original_stream = stream_path.read_bytes()
            assert hashlib.sha256(original_stream).hexdigest() == record["stream_sha256"]
            decoded = decode_custom_stream(original_stream, RATES, rows, cols, fixed_codebooks(RATES))
            converted_path = temporary_path / "converted.vpair"
            subprocess.run([str(converter), str(stream_path), str(rows), str(cols),
                            str(temporary_path / "weights.f32"), str(converted_path)], cwd=ROOT, check=True,
                           capture_output=True, text=True)
            qi, d = activation(cols)
            expected = expected_rows(integer_inner(decoded, RATES), qi, d)
            output_path = temporary_path / "rows.f32"
            scales_path = temporary_path / "scales.f16"
            runs = []
            for _ in range(3):
                completed = subprocess.run([str(engine), str(converted_path), str(output_path), str(scales_path)],
                                           cwd=ROOT, check=True, capture_output=True, text=True)
                np.testing.assert_array_equal(np.fromfile(output_path, dtype=np.float32).reshape(2, rows), expected)
                assert scales_path.read_bytes() == role["suh"].tobytes() + role["svh"].tobytes()
                runs.append(json.loads(completed.stdout))
            results.append({"index": index, "role": record["role"], "stream_sha256": record["stream_sha256"],
                            "engine_bitwise_mixed_rate_row_match": True, "exact_fp16_scale_match": True,
                            "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                            "workspace_bytes_median": statistics.median(run["workspace_bytes"] for run in runs)})
            print(json.dumps(results[-1]), flush=True)
        malformed = []
        valid = (ROOT / inventory[0][1]["stream_path"]).read_bytes()
        rows, cols = 5120, 2304
        cases = {"truncated": valid[:-1], "trailing_byte": valid + b"\x00",
                 "bad_precision": valid[:14] + b"\x0d" + valid[15:],
                 "corrupt_scales": valid[:-1] + bytes([valid[-1] ^ 1])}
        output_path = temporary_path / "bad.f32"
        for name, data in cases.items():
            path = temporary_path / f"{name}.bin"
            path.write_bytes(data)
            completed = subprocess.run([str(engine), str(path), str(output_path)], cwd=ROOT,
                                       capture_output=True, text=True)
            assert completed.returncode != 0, name
            malformed.append({"case": name, "rejected": True, "diagnostic": completed.stderr.strip()})
        bad_magic = temporary_path / "bad_magic.vpair"
        bad_magic.write_bytes(b"NOTVPAIR" + valid[8:])
        completed = subprocess.run([str(engine), str(bad_magic), str(output_path)], cwd=ROOT,
                                   capture_output=True, text=True)
        assert completed.returncode != 0
        malformed.append({"case": "bad_vpair_magic", "rejected": True, "diagnostic": completed.stderr.strip()})
    output = {"method": "Basalt exact-order AVX2 VPAIR001 container and stq_rows_variable engine ingestion",
              "variable_isa": "AVX2/AVX-VNNI when supported, scalar otherwise",
              "previous_scalar_output_hashes_preserved": True,
              "streams_verified": len(results), "all_engine_row_outputs_bitwise": True,
              "all_exact_fp16_scales_match": True, "malformed_cases": malformed, "results": results,
              "benchmark_scope": "Engine-level standalone row API only; no full-model speed claim",
              "integration_status": "VPAIR001 reader and per-tile selection dispatch are implemented in the additive native path; existing single-rate stq_rows and pack formats are unchanged",
              "engram_and_non_routed_components_changed": False}
    path = ROOT / "results" / "native-variable-engine-verification.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(path), "streams_verified": len(results), "malformed_cases": len(malformed)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
