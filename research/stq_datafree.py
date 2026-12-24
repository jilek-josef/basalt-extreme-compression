#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
import stq
from fp4_entropy import EXPERT_BYTES, ROLES, decode_role, model_header
from fp4_lossy import FP4_VALUES

CODEBOOK_SCALE = np.float32(1.24371088)


def splitmix(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def signs(seed: int, name: str, length: int) -> np.ndarray:
    state = seed
    for b in name.encode():
        state = splitmix(state ^ b)
    state = splitmix(state)
    out = np.empty(length, dtype=np.float32)
    for i in range(length):
        state = splitmix(state)
        out[i] = 1.0 if state & 1 == 0 else -1.0
    return out


def fwht(m: np.ndarray) -> np.ndarray:
    if not m.shape[-1] or m.shape[-1] % 128:
        raise ValueError("Hadamard runs have 128 columns")
    shape = m.shape
    v = np.array(m, dtype=np.float32, copy=True, order="C").reshape(*shape[:-1], shape[-1] // 128, 128)
    h = 1
    while h < 128:
        pairs = v.reshape(*v.shape[:-1], 128 // (2 * h), 2, h)
        a = pairs[..., 0, :].copy()
        b = pairs[..., 1, :]
        pairs[..., 0, :] = a + b
        pairs[..., 1, :] = a - b
        h *= 2
    v *= np.float32(1.0 / math.sqrt(128.0))
    return v.reshape(shape)


def native_matrix(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    scales, codes = decode_role(raw, rows, cols)
    values = FP4_VALUES[codes].astype(np.float32) * np.exp2(scales.astype(np.float32) - 127.0)[..., None]
    return values.reshape(rows, cols).T.copy()


def regularize(public: np.ndarray, name: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = public.shape
    if rows % 128 or cols % 128:
        raise ValueError("matrix dimensions must be multiples of 128")
    sign = signs(seed, name, rows + cols)
    out_rms = np.sqrt(np.sum(public * public, axis=0, dtype=np.float32) / np.float32(rows))
    out_rms /= np.float32(np.mean(out_rms, dtype=np.float64))
    svh = sign[rows:] * np.maximum(np.abs(out_rms), 1e-30)
    work = public / svh[None, :]
    work = fwht(work)
    in_rms = np.sqrt(np.sum(work * work, axis=1, dtype=np.float32) / np.float32(cols))
    in_rms = np.where(np.abs(in_rms) < 1e-30, 0.1, in_rms)
    suh = sign[:rows] * in_rms / -CODEBOOK_SCALE
    work /= suh[:, None]
    work = fwht(np.swapaxes(work, 0, 1)).swapaxes(0, 1).copy()
    return work, suh.astype(np.float32), svh.astype(np.float32)


def all_tiles(inner: np.ndarray) -> np.ndarray:
    rows, cols = inner.shape
    return inner.reshape(rows // 16, 16, cols // 16, 16).transpose(0, 2, 1, 3).reshape(-1, 256).copy()


def sample_tiles(inner: np.ndarray) -> np.ndarray:
    rows, cols = inner.shape
    tk, tn = rows // 16, cols // 16
    pair_count = max(tk, tn) * 3
    stride = max(1, pair_count // 128)
    tiles = []
    for p in range(0, pair_count, stride):
        if len(tiles) == 128:
            break
        i, wv = divmod(p, 3)
        r0 = (i % tk) * 16
        c0 = ((i + wv) % tn) * 16
        tiles.append(inner[r0:r0 + 16, c0:c0 + 16].reshape(256))
    return np.asarray(tiles, dtype=np.float32)


class TileEncoder:
    def __init__(self, workers: int = 12, backend: str = "cpu"):
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be cpu or cuda")
        name = "zig-out/lib/libstqpair1.so" if backend == "cuda" else "zig-out/lib/libstqcpu.so"
        path = Path(__file__).parent / "stq_cpu" / name
        self.library = ctypes.CDLL(str(path))
        self.function = self.library.stq_encode_tiles
        self.function.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.function.restype = ctypes.c_int
        self.workers = workers

    def encode(self, tiles: np.ndarray, rate_n: int, reconstruct: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        tiles = np.ascontiguousarray(tiles, dtype=np.float32)
        if tiles.ndim != 2 or tiles.shape[1] != 256:
            raise ValueError("expected tiles [T, 256]")
        packed = np.empty((len(tiles), rate_n), dtype=np.uint16)
        recon = np.empty_like(tiles) if reconstruct else None
        result = self.function(rate_n, tiles.ctypes.data, len(tiles), packed.ctypes.data,
                               None if recon is None else recon.ctypes.data, self.workers)
        if result:
            raise RuntimeError(f"PAIR1 encoder returned {result}")
        return packed, recon


def global_scale(inner: np.ndarray, encoder: TileEncoder, rate_n: int) -> float:
    tiles = sample_tiles(inner)
    phi = np.float32(2.0 - (1.0 + math.sqrt(5.0)) / 2.0)

    def score(g: np.float32) -> float:
        _, recon = encoder.encode(tiles * g, rate_n)
        return float(np.mean((recon.astype(np.float64) / g - tiles) ** 2))

    a, b = np.float32(0.5), np.float32(1.5)
    x1, x2 = a + phi * (b - a), b - phi * (b - a)
    f1, f2 = score(x1), score(x2)
    for _ in range(8):
        if b - a <= 0.03:
            break
        left = f1 < f2
        a_new, b_new = (a, x2) if left else (x1, b)
        probe = a_new + phi * (b_new - a_new) if left else b_new - phi * (b_new - a_new)
        fp = score(probe)
        a, b = a_new, b_new
        if left:
            x2, f2 = x1, f1
            x1, f1 = probe, fp
        else:
            x1, f1 = x2, f2
            x2, f2 = probe, fp
    return float((a + b) / 2)


def pair_major_tiles(packed: np.ndarray, rows: int, cols: int) -> np.ndarray:
    it, ot = cols // 16, rows // 16
    return packed.reshape(it, ot // 2, 2, packed.shape[-1]).transpose(1, 0, 2, 3)


def encode_matrix(raw: np.ndarray, rows: int, cols: int, rate_n: int, name: str, encoder: TileEncoder,
                  sign_seed: int = 0) -> tuple[bytes, dict]:
    original = native_matrix(raw, rows, cols)
    inner, suh, svh = regularize(original, name, sign_seed)
    g = global_scale(inner, encoder, rate_n)
    inner *= np.float32(g)
    packed, _ = encoder.encode(all_tiles(inner), rate_n, reconstruct=False)
    it, ot = cols // 16, rows // 16
    pair_major = pair_major_tiles(packed, rows, cols)
    suh16 = (suh / np.float32(g)).astype(np.float16)
    svh16 = svh.astype(np.float16)
    blob = pair_major.tobytes() + suh16.tobytes() + svh16.tobytes()
    reconstructed = stq.weight(stq.pair_major_to_pack(pair_major, it, ot, rate_n), suh16, svh16, rate_n)
    delta = reconstructed - original.astype(np.float64)
    mse = float(np.mean(delta * delta))
    energy = float(np.mean(original.astype(np.float64) ** 2))
    cosine = float(np.sum(reconstructed * original) /
                   np.sqrt(np.sum(reconstructed * reconstructed) * np.sum(original.astype(np.float64) ** 2)))
    return blob, {
        "rows": rows, "cols": cols, "rate_n": rate_n, "global_scale": g, "sign_seed": sign_seed,
        "relative_mse": mse / energy, "cosine": cosine, "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (rows * cols),
    }


def encode_expert(raw: np.ndarray, rate_n: int, encoder: TileEncoder, layer: int = 0, expert: int = 0,
                  sign_seed: int = 0) -> tuple[bytes, dict]:
    if raw.size != EXPERT_BYTES:
        raise ValueError("incomplete native expert")
    parts, roles = [], []
    position = 0
    started = time.monotonic()
    for role, rows, cols in ROLES:
        role_bytes = rows * cols // 32 * 17
        name = f"model.layers.{layer}.mlp.experts.{expert}.{role}_proj.weight"
        blob, info = encode_matrix(raw[position:position + role_bytes], rows, cols, rate_n, name, encoder, sign_seed)
        info["role"] = role
        roles.append(info)
        parts.append(blob)
        position += role_bytes
    scales = b"".join(part[-2 * (rows + cols):] for part, (_, rows, cols) in zip(parts, ROLES))
    blob = b"".join(part[:-(2 * (rows + cols))] for part, (_, rows, cols) in zip(parts, ROLES)) + scales
    expected = 3 * 5120 * 2304 * rate_n // 128 + 6 * (5120 + 2304)
    if len(blob) != expected or any(len(part) - 2 * (rows + cols) != rows * cols * rate_n // 128
                                    for part, (_, rows, cols) in zip(parts, ROLES)):
        raise AssertionError("PAIR1 expert layout is inconsistent")
    summary = {
        "layer": layer, "expert": expert, "rate_n": rate_n, "sign_seed": sign_seed,
        "actual_bpw": 8 * len(blob) / (3 * 5120 * 2304), "compressed_bytes": len(blob),
        "weight_average_relative_mse": sum(r["relative_mse"] for r in roles) / 3,
        "weight_average_cosine": sum(r["cosine"] for r in roles) / 3,
        "activation_calibration": False, "routing_calibration": False, "hessian": "identity",
        "elapsed_seconds": time.monotonic() - started, "roles": roles,
    }
    return blob, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only RMS/Hadamard PAIR1 encoding of one native expert")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--rate-n", type=int, default=28)
    parser.add_argument("--sign-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.rate_n % 2 or not 24 <= args.rate_n <= 64:
        parser.error("PAIR1 rate must be even, in 24..64")
    header = model_header(args.model)
    offset = header["sections"]["experts"]["offset"] + (args.layer * 384 + args.expert) * EXPERT_BYTES
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(EXPERT_BYTES), dtype=np.uint8)
    if raw.size != EXPERT_BYTES:
        raise ValueError("incomplete native expert")
    encoder = TileEncoder(args.workers, args.backend)
    blob, summary = encode_expert(raw, args.rate_n, encoder, args.layer, args.expert, args.sign_seed)
    for info in summary["roles"]:
        print(json.dumps(info), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(blob)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "roles"}, indent=2))


if __name__ == "__main__":
    main()
