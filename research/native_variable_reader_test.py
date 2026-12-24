#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states
from stq import tile_codewords

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)


def decode_vpair(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    data = path.read_bytes()
    if len(data) < 32 or data[:8] != b"VPAIR001":
        raise ValueError("bad converted magic")
    rows, cols, tile_count, rate_count = struct.unpack_from("<IIII", data, 8)
    assert rate_count == 5 and data[24:32] == b"\x18\x1a\x1c\x1e\x20\x00\x00\x00"
    selection = np.frombuffer(data[32:32 + tile_count], dtype=np.uint8)
    position = 32 + tile_count
    states = np.empty((tile_count, 128), dtype=np.uint16)
    original_order = []
    for option, rate in enumerate(RATES):
        payload_bytes, = struct.unpack_from("<Q", data, position)
        position += 8
        end = position + payload_bytes
        while position < end:
            tile_index, = struct.unpack_from("<I", data, position)
            position += 4
            packed = np.frombuffer(data[position:position + 2 * rate], dtype="<u2")
            position += 2 * rate
            states[tile_index] = tile_codewords(packed[None, :], int(rate))[0]
            original_order.append(int(tile_index))
        assert position == end
    scale_bytes = 2 * (rows + cols)
    assert position + scale_bytes == len(data)
    suh = np.frombuffer(data[position:position + 2 * rows], dtype="<f2").copy()
    svh = np.frombuffer(data[position + 2 * rows:], dtype="<f2").copy()
    tiles = np.empty((tile_count, 256), dtype=np.float32)
    for option, rate in enumerate(RATES):
        indices = np.flatnonzero(selection == option)
        if indices.size:
            tiles[indices] = decode_states(states[indices], int(rate))
    public = inverse_regularize(untile(tiles, rows, cols), suh, svh)
    return public, suh, svh, {"pair_major_indices": original_order}


def main() -> None:
    binary = ROOT / "build" / "research" / "native_variable_reader"
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-I", "basalt/include",
                    "research/native_variable_reader.cpp", "-o", str(binary), "-lz"], cwd=ROOT, check=True)
    base = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(base)["sections"]["experts"]["offset"]
    original_summary = json.loads((ROOT / "results" / "alternative-codec-v2-fixed-complete-summary.json").read_text())
    fresh_summary = json.loads((ROOT / "results" / "sparse-residual-v2-scale-summary.json").read_text())
    inventory = [(expert["index"], role) for expert in original_summary["experts"] for role in expert["roles"]]
    inventory += [(expert["index"], role) for expert in fresh_summary["experts"] for role in expert["roles"]]
    results = []
    with tempfile.TemporaryDirectory(prefix="native-variable-reader-") as temporary:
        temporary_path = Path(temporary)
        for index, record in inventory:
            role = next(item for item in load_expert(base, offset, cache_directory(28), index, 28, True)
                        if item["role"] == record["role"])
            rows, cols = role["original"].shape
            stream_path = ROOT / record["stream_path"]
            original_stream = stream_path.read_bytes()
            assert hashlib.sha256(original_stream).hexdigest() == record["stream_sha256"]
            expected = decode_custom_stream(original_stream, RATES, rows, cols, fixed_codebooks(RATES))
            reconstruction_path = temporary_path / "weights.f32"
            converted_path = temporary_path / "converted.vpair"
            completed = subprocess.run([str(binary), str(stream_path), str(rows), str(cols),
                                        str(reconstruction_path), str(converted_path)], cwd=ROOT, check=True,
                                       capture_output=True, text=True)
            native = np.fromfile(reconstruction_path, dtype=np.float32).reshape(rows, cols)
            np.testing.assert_array_equal(native, expected["public"])
            converted, suh, svh, info = decode_vpair(converted_path)
            np.testing.assert_array_equal(converted, expected["public"])
            np.testing.assert_array_equal(suh, expected["suh"])
            np.testing.assert_array_equal(svh, expected["svh"])
            assert suh.tobytes() + svh.tobytes() == role["suh"].tobytes() + role["svh"].tobytes()
            tile_cols = cols // 16
            expected_order = []
            for option in range(5):
                for pair in range(rows // 32):
                    for kt in range(tile_cols):
                        for phase in range(2):
                            tile = (2 * pair + phase) * tile_cols + kt
                            if expected["selection"][tile] == option:
                                expected_order.append(tile)
            assert info["pair_major_indices"] == expected_order
            metrics = reconstruction_metrics(role["original"], native)
            assert abs(metrics["relative_mse"] - record["relative_mse"]) < 1e-10
            assert abs(metrics["cosine"] - record["cosine"]) < 2e-7
            run = json.loads(completed.stdout)
            results.append({"index": index, "role": record["role"], "stream_path": record["stream_path"],
                            "stream_sha256": record["stream_sha256"], "bitwise_blockwise_reconstruction": True,
                            "bitwise_converted_reconstruction": True, "exact_fp16_scale_match": True,
                            "pair_major_order_verified": True,
                            "converted_sha256": hashlib.sha256(converted_path.read_bytes()).hexdigest(),
                            "workspace_bytes": run["workspace_bytes"], "decode_ms": run["decode_ms"],
                            "max_rss_kb": run["max_rss_kb"], "relative_mse": metrics["relative_mse"],
                            "cosine": metrics["cosine"]})
            print(json.dumps(results[-1]), flush=True)
        malformed = []
        source = inventory[0][1]
        role = load_expert(base, offset, cache_directory(28), 12051, 28, True)[0]
        rows, cols = role["original"].shape
        valid = (ROOT / source["stream_path"]).read_bytes()
        cases = {"truncated": valid[:-1], "trailing_byte": valid + b"\x00",
                 "bad_precision": valid[:14] + b"\x0d" + valid[15:],
                 "corrupt_scales": valid[:-1] + bytes([valid[-1] ^ 1])}
        for name, data in cases.items():
            path = temporary_path / f"{name}.bin"
            path.write_bytes(data)
            completed = subprocess.run([str(binary), str(path), str(rows), str(cols),
                                        str(temporary_path / "bad.f32", ), str(temporary_path / "bad.vpair")],
                                       cwd=ROOT, capture_output=True, text=True)
            assert completed.returncode != 0, name
            malformed.append({"case": name, "rejected": True, "diagnostic": completed.stderr.strip()})
        bad_geometry = subprocess.run([str(binary), str(ROOT / source["stream_path"]), "2303", str(cols),
                                       str(temporary_path / "bad.f32"), str(temporary_path / "bad.vpair")],
                                      cwd=ROOT, capture_output=True, text=True)
        assert bad_geometry.returncode != 0
        malformed.append({"case": "bad_geometry", "rejected": True, "diagnostic": bad_geometry.stderr.strip()})
    baseline_workspace = 144182794
    output = {"method": "Blockwise native variable-rate reader and VPAIR001 per-rate pair-major converter",
              "streams_verified": len(results), "all_reconstruction_and_scale_matches": True,
              "all_original_stream_hashes_verified": True, "malformed_cases": malformed,
              "results": results, "baseline_full_matrix_workspace_bytes": baseline_workspace,
              "maximum_blockwise_workspace_bytes": max(row["workspace_bytes"] for row in results),
              "dependency": "Existing system zlib only; no new package or Basalt production change",
              "benchmark_scope": "Standalone blockwise conversion only; no full-model speed claim",
              "integration_blocker": "Current stq_rows selects one PAIR1 rate per expert bank. A production hot path also needs per-tile rate dispatch and ingestion of VPAIR001 selection metadata before VPAIR001 can replace current packs.",
              "engram_and_non_routed_components_changed": False}
    path = ROOT / "results" / "native-variable-reader-verification.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(path), "streams_verified": len(results), "malformed_cases": len(malformed),
                      "maximum_blockwise_workspace_bytes": output["maximum_blockwise_workspace_bytes"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
