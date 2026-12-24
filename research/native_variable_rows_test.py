#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from ae_weight_screen import cache_directory, load_expert, untile
from fp4_entropy import model_header
from full_pin_fast import encode
from stq import PAIR_ROWS, pair_decode, tensor_core_perm
from stq_datafree import all_tiles, regularize

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)


def activation(n_in: int) -> tuple[np.ndarray, np.ndarray]:
    state = 0x12345678
    qi = np.empty(2 * n_in, dtype=np.int16)
    for i in range(len(qi)):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        qi[i] = int(state % 2001) - 1000
    d = np.empty(2 * (n_in // 128), dtype=np.float32)
    for i in range(len(d)):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        d[i] = np.float32(0.5) + np.float32(state % 1000) / np.float32(1000.0)
    return qi.reshape(2, n_in), d.reshape(2, n_in // 128)


def int_half_signed(raw: int, mask_abs: int) -> int:
    x = raw & mask_abs
    u = x + (x - 2048 if x > 2048 else 0)
    mag = u + (u - 4096 if u > 4096 else 0)
    return -mag if raw & 0x8000 else mag


def integer_inner(decoded: dict, rates: np.ndarray) -> np.ndarray:
    tile_count, rows, cols = len(decoded["states"]), *decoded["public"].shape
    inner = np.empty((tile_count, 256), dtype=np.int64)
    perm = tensor_core_perm()
    for tile, option in enumerate(decoded["selection"]):
        mult, rot, mask0, mask1 = PAIR_ROWS[option]
        for j, cw in enumerate(decoded["states"][tile]):
            product = (int(cw) * int(mult)) & 0xFFFFFFFF
            rotated = ((product << rot) | (product >> (32 - rot))) & 0xFFFFFFFF
            for column, value in enumerate((product, rotated)):
                mask = mask0 if column == 0 else mask1
                raw_lo, raw_hi = value & 0xFFFF, value >> 16
                result = int_half_signed(raw_lo, mask & 0x0FFF) + int_half_signed(raw_hi, (mask >> 16) & 0x0FFF)
                inner[tile, perm[2 * j + column]] = result
    return untile(inner, rows, cols)


def expected_rows(wq: np.ndarray, qi: np.ndarray, d: np.ndarray) -> np.ndarray:
    n_out, n_in = wq.shape
    output = np.zeros((2, n_out), dtype=np.float32)
    for band in range(n_out // 16):
        acc = np.zeros((2, 16), dtype=np.float32)
        for b in range(n_in // 128):
            blk = np.zeros((2, 16, 4), dtype=np.float32)
            for kh in range(4):
                qacc = np.zeros((2, 16, 4), dtype=np.int64)
                for k in range(2 * kh, 2 * kh + 2):
                    kt = 8 * b + k
                    w = wq[16 * band:16 * band + 16, 16 * kt:16 * kt + 16]
                    for t in range(2):
                        q = qi[t, 16 * kt:16 * kt + 16].astype(np.int64)
                        for o in range(16):
                            qacc[t, o, 0] += w[0, o] * q[0] + w[1, o] * q[1] + w[4, o] * q[4] + w[5, o] * q[5]
                            qacc[t, o, 1] += w[2, o] * q[2] + w[3, o] * q[3] + w[6, o] * q[6] + w[7, o] * q[7]
                            qacc[t, o, 2] += w[8, o] * q[8] + w[9, o] * q[9] + w[12, o] * q[12] + w[13, o] * q[13]
                            qacc[t, o, 3] += w[10, o] * q[10] + w[11, o] * q[11] + w[14, o] * q[14] + w[15, o] * q[15]
                blk += qacc.astype(np.float32)
            for t in range(2):
                scale = float(d[t, b] / np.float32(4096))
                for o in range(16):
                    total = np.float32((blk[t, o, 0] + blk[t, o, 2]) + (blk[t, o, 1] + blk[t, o, 3]))
                    acc[t, o] = np.float32(math.fma(float(total), scale, float(acc[t, o])))
        output[:, 16 * band:16 * band + 16] = acc
    return output


def write_single_rate_vpair(path: Path) -> None:
    rng = np.random.default_rng(28)
    original = rng.normal(size=(128, 128)).astype(np.float32)
    inner, suh, svh = regularize(original, "single-rate-dispatch-test")
    states = encode(all_tiles(inner)[:, tensor_core_perm()], 28, 8, 2)
    from quad_trellis import pack_states
    packed = pack_states(states, 28, 2)
    with path.open("wb") as f:
        f.write(b"VPAIR001")
        f.write(struct.pack("<IIII", 128, 128, 64, 5))
        f.write(b"\x18\x1a\x1c\x1e\x20\x00\x00\x00")
        f.write(bytes([2] * 64))
        for option in range(5):
            f.write(struct.pack("<Q", 0 if option != 2 else 64 * 60))
            if option == 2:
                for tile in range(64):
                    f.write(struct.pack("<I", tile))
                    f.write(packed[tile].tobytes())
        f.write(suh.astype("<f2").tobytes())
        f.write(svh.astype("<f2").tobytes())
    return states


def main() -> None:
    converter = ROOT / "build" / "research" / "native_variable_reader"
    dispatcher = ROOT / "build" / "research" / "native_variable_rows"
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-I", "basalt/include",
                    "research/native_variable_reader.cpp", "-o", str(converter), "-lz"], cwd=ROOT, check=True)
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-I", "basalt/include",
                    "research/native_variable_rows.cpp", "-o", str(dispatcher), "-lz"], cwd=ROOT, check=True)
    base = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(base)["sections"]["experts"]["offset"]
    original_summary = json.loads((ROOT / "results" / "alternative-codec-v2-fixed-complete-summary.json").read_text())
    fresh_summary = json.loads((ROOT / "results" / "sparse-residual-v2-scale-summary.json").read_text())
    inventory = [(expert["index"], role) for expert in original_summary["experts"] for role in expert["roles"]]
    inventory += [(expert["index"], role) for expert in fresh_summary["experts"] for role in expert["roles"]]
    results = []
    with tempfile.TemporaryDirectory(prefix="native-variable-rows-") as temporary:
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
            runs = []
            for _ in range(3):
                completed = subprocess.run([str(dispatcher), str(converted_path), str(output_path)], cwd=ROOT,
                                           check=True, capture_output=True, text=True)
                actual = np.fromfile(output_path, dtype=np.float32).reshape(2, rows)
                np.testing.assert_array_equal(actual, expected)
                runs.append(json.loads(completed.stdout))
            results.append({"index": index, "role": record["role"], "stream_sha256": record["stream_sha256"],
                            "bitwise_mixed_rate_row_match": True,
                            "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                            "workspace_bytes_median": statistics.median(run["workspace_bytes"] for run in runs),
                            "decode_ms_median": statistics.median(run["decode_ms"] for run in runs),
                            "max_rss_kb_median": statistics.median(run["max_rss_kb"] for run in runs)})
            print(json.dumps(results[-1]), flush=True)
        single_path = temporary_path / "single.vpair"
        states = write_single_rate_vpair(single_path)
        qi, d = activation(128)
        original = np.random.default_rng(28).normal(size=(128, 128)).astype(np.float32)
        inner, _, _ = regularize(original, "single-rate-dispatch-test")
        expected = expected_rows(integer_inner({"states": states, "selection": np.full(64, 2), "public": original}, RATES), qi, d)
        output_path = temporary_path / "single.f32"
        completed = subprocess.run([str(dispatcher), str(single_path), str(output_path)], cwd=ROOT, check=True,
                                   capture_output=True, text=True)
        np.testing.assert_array_equal(np.fromfile(output_path, dtype=np.float32).reshape(2, 128), expected)
        malformed = []
        valid = (ROOT / inventory[0][1]["stream_path"]).read_bytes()
        rows, cols = 5120, 2304
        cases = {"truncated": valid[:-1], "trailing_byte": valid + b"\x00",
                 "bad_precision": valid[:14] + b"\x0d" + valid[15:],
                 "corrupt_scales": valid[:-1] + bytes([valid[-1] ^ 1])}
        for name, data in cases.items():
            path = temporary_path / f"{name}.bin"
            path.write_bytes(data)
            completed = subprocess.run([str(dispatcher), str(path), str(output_path)], cwd=ROOT,
                                       capture_output=True, text=True)
            assert completed.returncode != 0, name
            malformed.append({"case": name, "rejected": True, "diagnostic": completed.stderr.strip()})
        bad_magic = temporary_path / "bad_magic.vpair"
        bad_magic.write_bytes(b"NOTVPAIR" + valid[8:])
        completed = subprocess.run([str(dispatcher), str(bad_magic), str(output_path)], cwd=ROOT,
                                   capture_output=True, text=True)
        assert completed.returncode != 0
        malformed.append({"case": "bad_vpair_magic", "rejected": True, "diagnostic": completed.stderr.strip()})
    output = {"method": "Reusable per-tile variable-rate PAIR1 row dispatcher",
              "streams_verified": len(results), "all_mixed_rate_row_outputs_bitwise": True,
              "constant_rate_reference_verified": True, "malformed_cases": malformed, "results": results,
              "benchmark_scope": "Standalone mixed-rate row execution only; no full-model speed claim",
              "integration_blocker": "Production ingestion still needs to pass VPAIR001 selection metadata into the engine's row API and register the container. Existing stq_rows and pack formats were not changed.",
              "engram_and_non_routed_components_changed": False}
    path = ROOT / "results" / "native-variable-rows-verification.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(path), "streams_verified": len(results), "malformed_cases": len(malformed)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
