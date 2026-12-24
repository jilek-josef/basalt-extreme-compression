#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, conditional_entropy, decode_role, entropy, model_header
from rans import ContextModel, StaticModel

MAGIC = b"FP4EC01\0"
HEADER = struct.Struct("<8sIIIIQQ")
PRECISION = 12


def pack_native(scales: np.ndarray, codes: np.ndarray) -> bytes:
    if codes.ndim != 3 or codes.shape[-1] != 32 or scales.shape != codes.shape[:-1]:
        raise ValueError("expected scales [rows, blocks] and codes [rows, blocks, 32]")
    out = np.empty((*scales.shape, 17), dtype=np.uint8)
    out[..., 0] = scales
    out[..., 1:] = codes[..., :16] | (codes[..., 16:] << 4)
    return out.tobytes()


def encode_role(raw: np.ndarray, rows: int, cols: int) -> tuple[bytes, dict]:
    started = time.monotonic()
    scales, codes = decode_role(raw, rows, cols)
    scale_counts = np.bincount(scales.ravel(), minlength=256)
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel()
    joint = np.bincount(
        ((contexts.astype(np.uint16) << 4) | codes.ravel()), minlength=4096
    ).reshape(256, 16)
    scale_model = StaticModel(scale_counts, PRECISION)
    code_model = ContextModel(joint, PRECISION)
    scale_stream = scale_model.encode(scales.ravel())
    code_stream = code_model.encode(codes.ravel(), contexts)
    tables = bytearray(scale_model.freq.astype("<u2").tobytes())
    present = [i for i, model in enumerate(code_model.models) if model is not None]
    for context in present:
        tables.append(context)
        tables.extend(code_model.freq[context].astype("<u2").tobytes())
    header = HEADER.pack(MAGIC, rows, cols, len(present), PRECISION, len(scale_stream), len(code_stream))
    blob = header + bytes(tables) + scale_stream + code_stream
    ideal = conditional_entropy(joint) + entropy(scale_counts) / 32
    info = {
        "rows": rows,
        "cols": cols,
        "weights": rows * cols,
        "native_bytes": rows * cols // 32 * 17,
        "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (rows * cols),
        "ideal_context_bpw": ideal,
        "scale_stream_bytes": len(scale_stream),
        "code_stream_bytes": len(code_stream),
        "table_and_header_bytes": len(blob) - len(scale_stream) - len(code_stream),
        "scale_contexts": len(present),
        "encode_seconds": time.monotonic() - started,
    }
    return blob, info


def decode_role_blob(blob: bytes) -> tuple[bytes, dict]:
    started = time.monotonic()
    if len(blob) < HEADER.size:
        raise ValueError("truncated FP4EC header")
    magic, rows, cols, n_contexts, precision, scale_bytes, code_bytes = HEADER.unpack_from(blob)
    if magic != MAGIC or precision != PRECISION or rows <= 0 or cols <= 0 or cols % 32:
        raise ValueError("invalid FP4EC header")
    if n_contexts > 256:
        raise ValueError("too many scale contexts")
    table_bytes = 256 * 2 + n_contexts * 33
    scale_start = HEADER.size + table_bytes
    code_start = scale_start + scale_bytes
    end = code_start + code_bytes
    if end != len(blob):
        raise ValueError("FP4EC lengths do not match the blob")
    scale_freq = np.frombuffer(blob, dtype="<u2", count=256, offset=HEADER.size).astype(np.int64)
    context_freq = np.zeros((256, 16), dtype=np.int64)
    position = HEADER.size + 512
    seen = set()
    for _ in range(n_contexts):
        context = blob[position]
        position += 1
        if context in seen:
            raise ValueError("duplicate scale context")
        seen.add(context)
        context_freq[context] = np.frombuffer(blob, dtype="<u2", count=16, offset=position)
        position += 32
    if position != scale_start:
        raise AssertionError("context table length mismatch")
    scale_model = StaticModel(scale_freq, PRECISION)
    code_model = ContextModel(context_freq, PRECISION)
    scale_values = scale_model.decode(blob[scale_start:code_start], rows * (cols // 32))
    scales = scale_values.astype(np.uint8).reshape(rows, cols // 32)
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel()
    code_values = code_model.decode(blob[code_start:end], rows * cols, contexts)
    if code_values.size and code_values.max() >= 16:
        raise ValueError("decoded an invalid FP4 code")
    codes = code_values.astype(np.uint8).reshape(rows, cols // 32, 32)
    raw = pack_native(scales, codes)
    info = {
        "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (rows * cols),
        "decode_seconds": time.monotonic() - started,
    }
    return raw, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Losslessly entropy-code one native DeepSeek MXFP4 matrix role")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    header = model_header(args.model)
    index = args.layer * 384 + args.expert
    if index < 0 or index >= 40 * 384:
        parser.error("layer or expert is out of range")
    role, rows, cols = next(r for r in ROLES if r[0] == args.role)
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:[x[0] for x in ROLES].index(args.role)])
    offset = header["sections"]["experts"]["offset"] + index * 18800640 + role_offset
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    blob, info = encode_role(raw, rows, cols)
    decoded, decode_info = decode_role_blob(blob)
    if decoded != raw.tobytes():
        raise AssertionError("FP4EC round trip differs from the native bytes")
    info.update(decode_info)
    info.update({"layer": args.layer, "expert": args.expert, "role": args.role, "round_trip": True})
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
