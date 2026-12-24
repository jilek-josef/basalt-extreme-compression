#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, VALUES, conditional_entropy, decode_role, entropy, model_header, rd_candidates
from rans import ContextModel, StaticModel

MAGIC = b"FP4ECQ1\0"
HEADER = struct.Struct("<8sIIIIQQHH")
PRECISION = 12
FP4_VALUES = np.concatenate((VALUES, -VALUES))


def mapping_for_candidate(cuts: list[int], reconstruction: list[float]) -> tuple[np.ndarray, np.ndarray]:
    mapping = np.empty(16, dtype=np.uint8)
    codebook = []
    for lo, hi in zip(cuts, cuts[1:]):
        centroid = np.float16(reconstruction[lo])
        if centroid == 0:
            symbol = len(codebook)
            codebook.append(centroid)
            mapping[lo:hi] = symbol
            mapping[8 + lo:8 + hi] = symbol
        else:
            symbol = len(codebook)
            codebook.extend((centroid, -centroid))
            mapping[lo:hi] = symbol
            mapping[8 + lo:8 + hi] = symbol + 1
    return mapping, np.asarray(codebook, dtype=np.float16)


def mapped_joint(joint: np.ndarray, mapping: np.ndarray, n_symbols: int) -> np.ndarray:
    out = np.zeros((256, n_symbols), dtype=np.int64)
    for code in range(16):
        out[:, mapping[code]] += joint[:, code]
    return out


def distortion(joint: np.ndarray, mapping: np.ndarray, codebook: np.ndarray) -> dict:
    occupied = np.flatnonzero(joint.sum(axis=1))
    max_scale = int(occupied[-1])
    scale_weights = np.ldexp(1.0, 2 * (np.arange(256) - max_scale)).astype(np.float64)
    reconstructed = codebook[mapping].astype(np.float64)
    error = FP4_VALUES - reconstructed
    mse = np.sum(joint * scale_weights[:, None] * error[None, :] ** 2)
    energy = np.sum(joint * scale_weights[:, None] * FP4_VALUES[None, :] ** 2)
    recon_energy = np.sum(joint * scale_weights[:, None] * reconstructed[None, :] ** 2)
    dot = np.sum(joint * scale_weights[:, None] * FP4_VALUES[None, :] * reconstructed[None, :])
    return {
        "relative_mse": float(mse / energy),
        "cosine": float(dot / np.sqrt(energy * recon_energy)),
        "snr_db": float(10 * np.log10(energy / mse)) if mse else None,
    }


def encode_lossy(raw: np.ndarray, rows: int, cols: int, target_bpw: float) -> tuple[bytes, dict]:
    started = time.monotonic()
    scales, codes = decode_role(raw, rows, cols)
    flat_codes = codes.ravel()
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel()
    scale_counts = np.bincount(scales.ravel(), minlength=256)
    joint = np.bincount(
        ((contexts.astype(np.uint16) << 4) | flat_codes), minlength=4096
    ).reshape(256, 16)
    code_hist = joint.sum(axis=0)
    candidates = rd_candidates(code_hist, joint, entropy(scale_counts))
    choices = []
    for candidate in candidates:
        mapping, codebook = mapping_for_candidate(candidate["cuts"], candidate["reconstruction"])
        mapped = mapped_joint(joint, mapping, len(codebook))
        rate = conditional_entropy(mapped) + entropy(scale_counts) / 32
        if rate <= target_bpw:
            choices.append({
                **distortion(joint, mapping, codebook),
                "ideal_bpw": rate,
                "cuts": candidate["cuts"],
                "mapping": mapping,
                "codebook": codebook,
                "joint": mapped,
            })
    if not choices:
        raise ValueError(f"no scalar quantizer fits {target_bpw} bits/weight")
    choices.sort(key=lambda c: (c["relative_mse"], c["ideal_bpw"]))
    scale_model = StaticModel(scale_counts, PRECISION)
    scale_stream = scale_model.encode(scales.ravel())
    last_error = None
    for choice in choices:
        code_model = ContextModel(choice["joint"], PRECISION)
        code_stream = code_model.encode(choice["mapping"][flat_codes], contexts)
        present = [i for i, model in enumerate(code_model.models) if model is not None]
        tables = bytearray(scale_model.freq.astype("<u2").tobytes())
        for context in present:
            tables.append(context)
            tables.extend(code_model.freq[context].astype("<u2").tobytes())
        tables.extend(choice["codebook"].astype("<f2").tobytes())
        header = HEADER.pack(
            MAGIC, rows, cols, len(present), PRECISION, len(scale_stream), len(code_stream), len(choice["codebook"]), 0
        )
        blob = header + bytes(tables) + scale_stream + code_stream
        actual_bpw = 8 * len(blob) / (rows * cols)
        if actual_bpw <= target_bpw:
            info = {
                "rows": rows,
                "cols": cols,
                "weights": rows * cols,
                "target_bpw": target_bpw,
                "native_bytes": rows * cols // 32 * 17,
                "compressed_bytes": len(blob),
                "actual_bpw": actual_bpw,
                "scale_stream_bytes": len(scale_stream),
                "code_stream_bytes": len(code_stream),
                "table_and_header_bytes": len(blob) - len(scale_stream) - len(code_stream),
                "scale_contexts": len(present),
                "symbols": len(choice["codebook"]),
                "cuts": choice["cuts"],
                "codebook": [float(x) for x in choice["codebook"]],
                "mapping": choice["mapping"].tolist(),
                "relative_mse": choice["relative_mse"],
                "cosine": choice["cosine"],
                "snr_db": choice["snr_db"],
                "encode_seconds": time.monotonic() - started,
            }
            return blob, info
        last_error = f"best candidate reached {actual_bpw:.8f} bits/weight"
    raise ValueError(f"no encoded scalar quantizer fits {target_bpw} bits/weight; {last_error}")


def decode_lossy(blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    started = time.monotonic()
    if len(blob) < HEADER.size:
        raise ValueError("truncated FP4ECQ header")
    magic, rows, cols, n_contexts, precision, scale_bytes, code_bytes, n_symbols, reserved = HEADER.unpack_from(blob)
    if magic != MAGIC or precision != PRECISION or rows <= 0 or cols <= 0 or cols % 32 or reserved:
        raise ValueError("invalid FP4ECQ header")
    if n_contexts > 256 or not 1 <= n_symbols <= 16:
        raise ValueError("invalid FP4ECQ table dimensions")
    table_bytes = 512 + n_contexts * (1 + 2 * n_symbols) + 2 * n_symbols
    scale_start = HEADER.size + table_bytes
    code_start = scale_start + scale_bytes
    end = code_start + code_bytes
    if end != len(blob):
        raise ValueError("FP4ECQ lengths do not match the blob")
    scale_freq = np.frombuffer(blob, dtype="<u2", count=256, offset=HEADER.size).astype(np.int64)
    context_freq = np.zeros((256, n_symbols), dtype=np.int64)
    position = HEADER.size + 512
    seen = set()
    for _ in range(n_contexts):
        context = blob[position]
        position += 1
        if context in seen:
            raise ValueError("duplicate scale context")
        seen.add(context)
        context_freq[context] = np.frombuffer(blob, dtype="<u2", count=n_symbols, offset=position)
        position += 2 * n_symbols
    codebook = np.frombuffer(blob, dtype="<f2", count=n_symbols, offset=position).copy()
    position += 2 * n_symbols
    if position != scale_start:
        raise AssertionError("quantizer table length mismatch")
    scale_model = StaticModel(scale_freq, PRECISION)
    code_model = ContextModel(context_freq, PRECISION)
    scales = scale_model.decode(blob[scale_start:code_start], rows * (cols // 32)).astype(np.uint8)
    scales = scales.reshape(rows, cols // 32)
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel()
    symbols = code_model.decode(blob[code_start:end], rows * cols, contexts).astype(np.uint8)
    symbols = symbols.reshape(rows, cols // 32, 32)
    info = {
        "rows": rows,
        "cols": cols,
        "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (rows * cols),
        "decode_seconds": time.monotonic() - started,
    }
    return scales, symbols, codebook, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Weight-only entropy-constrained scalar quantization of native MXFP4")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    header = model_header(args.model)
    index = args.layer * 384 + args.expert
    if index < 0 or index >= 40 * 384:
        parser.error("layer or expert is out of range")
    role_names = [r[0] for r in ROLES]
    role, rows, cols = next(r for r in ROLES if r[0] == args.role)
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:role_names.index(args.role)])
    offset = header["sections"]["experts"]["offset"] + index * 18800640 + role_offset
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    blob, info = encode_lossy(raw, rows, cols, args.target)
    scales, symbols, codebook, decode_info = decode_lossy(blob)
    original_scales, original_codes = decode_role(raw, rows, cols)
    expected_symbols = np.asarray(info["mapping"], dtype=np.uint8)[original_codes]
    if not np.array_equal(scales, original_scales):
        raise AssertionError("scale stream round trip failed")
    if not np.array_equal(symbols, expected_symbols):
        raise AssertionError("quantized symbol stream round trip failed")
    if not np.array_equal(codebook, np.asarray(info["codebook"], dtype=np.float16)):
        raise AssertionError("quantizer codebook round trip failed")
    info.update(decode_info)
    info.update({"layer": args.layer, "expert": args.expert, "role": args.role, "entropy_round_trip": True})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(blob)
        info["output"] = str(args.output)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
