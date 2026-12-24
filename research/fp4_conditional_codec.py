#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from fp4_conditional import optimize_exact
from fp4_entropy import ROLES, decode_role, entropy, model_header
from fp4_lossy import FP4_VALUES
from rans import ContextModel, StaticModel

MAGIC = b"FP4ECS1\0"
MAGIC_ROWS = b"FP4ECR2\0"
HEADER = struct.Struct("<8sIIIIQQ")
PRECISION = 12


def conditional_distortion(joint: np.ndarray, choices: list[dict]) -> dict:
    mse = energy = recon_energy = dot = 0.0
    max_scale = int(np.flatnonzero(joint.sum(axis=1))[-1])
    for choice in choices:
        scale = choice["scale"]
        counts = joint[scale].astype(np.float64)
        factor = float(np.exp2(2 * (scale - max_scale)))
        reconstructed = choice["codebook"][choice["mapping"]].astype(np.float64)
        mse += np.sum(counts * (FP4_VALUES - reconstructed) ** 2) * factor
        energy += np.sum(counts * FP4_VALUES**2) * factor
        recon_energy += np.sum(counts * reconstructed**2) * factor
        dot += np.sum(counts * FP4_VALUES * reconstructed) * factor
    return {
        "relative_mse": float(mse / energy),
        "cosine": float(dot / np.sqrt(energy * recon_energy)),
        "snr_db": float(10 * np.log10(energy / mse)) if mse else None,
    }


def encode_solution(
    scales: np.ndarray,
    codes: np.ndarray,
    joint: np.ndarray,
    solution: dict,
    row_independent: bool = False,
) -> tuple[bytes, dict]:
    scale_counts = joint.sum(axis=1)
    scale_model = StaticModel(scale_counts, PRECISION)
    context_counts = np.zeros((256, 16), dtype=np.int64)
    mappings = np.zeros((256, 16), dtype=np.uint8)
    for choice in solution["scales"]:
        scale = choice["scale"]
        mappings[scale, :len(choice["mapping"])] = choice["mapping"]
        context_counts[scale, :len(choice["codebook"])] = choice["mapped_hist"]
    contexts = np.repeat(scales[..., None], 32, axis=-1)
    symbols = mappings[contexts, codes]
    code_model = ContextModel(context_counts, PRECISION)
    present = sorted(choice["scale"] for choice in solution["scales"])
    by_scale = {choice["scale"]: choice for choice in solution["scales"]}
    if row_independent:
        tables = bytearray(scale_model.freq.astype("<u2").tobytes())
        tables.extend(scale_model.cumulative.astype("<u2").tobytes())
        tables.extend(bytes(1024))
        for scale in present:
            choice = by_scale[scale]
            n_symbols = len(choice["codebook"])
            record_offset = HEADER.size + len(tables)
            struct.pack_into("<I", tables, 512 + 514 + 4 * scale, record_offset)
            record = bytearray(100)
            record[0] = scale
            record[1] = n_symbols
            record[2:34] = code_model.freq[scale].astype("<u2").tobytes()
            record[34:68] = code_model.cumulative[scale].astype("<u2").tobytes()
            record[68:68 + 2 * n_symbols] = choice["codebook"].astype("<f2").tobytes()
            tables.extend(record)
    else:
        tables = bytearray(scale_model.freq.astype("<u2").tobytes())
        for scale in present:
            choice = by_scale[scale]
            n_symbols = len(choice["codebook"])
            tables.extend((scale, n_symbols))
            tables.extend(code_model.freq[scale, :n_symbols].astype("<u2").tobytes())
            tables.extend(choice["codebook"].astype("<f2").tobytes())
    if row_independent:
        scale_parts = []
        code_parts = []
        scale_offset = code_offset = 0
        for row in range(scales.shape[0]):
            scale_part = scale_model.encode(scales[row].ravel())
            code_part = code_model.encode(symbols[row].ravel(), contexts[row].ravel())
            tables.extend(struct.pack("<II", scale_offset, code_offset))
            scale_parts.append(scale_part)
            code_parts.append(code_part)
            scale_offset += len(scale_part)
            code_offset += len(code_part)
        scale_stream = b"".join(scale_parts)
        code_stream = b"".join(code_parts)
    else:
        scale_stream = scale_model.encode(scales.ravel())
        code_stream = code_model.encode(symbols.ravel(), contexts.ravel())
    magic = MAGIC_ROWS if row_independent else MAGIC
    header = HEADER.pack(magic, scales.shape[0], scales.shape[1] * 32, len(present), PRECISION, len(scale_stream), len(code_stream))
    blob = header + bytes(tables) + scale_stream + code_stream
    info = {
        "ideal_bpw": solution["ideal_bpw"],
        "actual_bpw": 8 * len(blob) / symbols.size,
        "compressed_bytes": len(blob),
        "scale_stream_bytes": len(scale_stream),
        "code_stream_bytes": len(code_stream),
        "table_and_header_bytes": len(blob) - len(scale_stream) - len(code_stream),
        "row_independent": row_independent,
    }
    return blob, info


def encode_conditional(raw: np.ndarray, rows: int, cols: int, target_bpw: float, row_independent: bool = False) -> tuple[bytes, dict]:
    started = time.monotonic()
    scales, codes = decode_role(raw, rows, cols)
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel().astype(np.uint16)
    joint = np.bincount(((contexts << 4) | codes.ravel()), minlength=4096).reshape(256, 16)
    search_target = target_bpw
    for _ in range(16):
        solution = optimize_exact(joint, search_target)
        blob, info = encode_solution(scales, codes, joint, solution, row_independent)
        if info["actual_bpw"] <= target_bpw:
            distortion = conditional_distortion(joint, solution["scales"])
            info.update({
                "rows": rows,
                "cols": cols,
                "weights": rows * cols,
                "target_bpw": target_bpw,
                "search_target_bpw": search_target,
                "native_bytes": rows * cols // 32 * 17,
                "scale_contexts": len(solution["scales"]),
                **distortion,
                "quantizers": [
                    {
                        "scale": c["scale"],
                        "cuts": c["cuts"],
                        "codebook": [float(x) for x in c["codebook"]],
                        "mapping": c["mapping"].tolist(),
                    }
                    for c in solution["scales"]
                ],
                "encode_seconds": time.monotonic() - started,
            })
            return blob, info
        overhead = info["actual_bpw"] - solution["ideal_bpw"]
        search_target = target_bpw - overhead - 0.00005
    raise ValueError(f"could not fit the complete stream under {target_bpw} bits/weight")


def decode_conditional(blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    started = time.monotonic()
    if len(blob) < HEADER.size:
        raise ValueError("truncated FP4ECS header")
    magic, rows, cols, n_contexts, precision, scale_bytes, code_bytes = HEADER.unpack_from(blob)
    if magic not in (MAGIC, MAGIC_ROWS) or precision != PRECISION or rows <= 0 or cols <= 0 or cols % 32:
        raise ValueError("invalid FP4ECS header")
    if not 1 <= n_contexts <= 256:
        raise ValueError("invalid scale context count")
    scale_freq = np.frombuffer(blob, dtype="<u2", count=256, offset=HEADER.size).astype(np.int64)
    context_counts = np.zeros((256, 16), dtype=np.int64)
    codebooks = np.zeros((256, 16), dtype=np.float16)
    n_symbols = np.zeros(256, dtype=np.uint8)
    seen = set()
    if magic == MAGIC_ROWS:
        position = HEADER.size + 512 + 514 + 1024
        for _ in range(n_contexts):
            if position + 100 > len(blob):
                raise ValueError("truncated FP4ECR quantizer")
            scale = blob[position]
            count = blob[position + 1]
            directory = HEADER.size + 512 + 514 + 4 * scale
            if scale in seen or not 1 <= count <= 16 or struct.unpack_from("<I", blob, directory)[0] != position:
                raise ValueError("invalid or duplicate scale quantizer")
            seen.add(scale)
            n_symbols[scale] = count
            context_counts[scale] = np.frombuffer(blob, dtype="<u2", count=16, offset=position + 2)
            codebooks[scale] = np.frombuffer(blob, dtype="<f2", count=16, offset=position + 68)
            position += 100
    else:
        position = HEADER.size + 512
        for _ in range(n_contexts):
            scale = blob[position]
            count = blob[position + 1]
            position += 2
            if scale in seen or not 1 <= count <= 16:
                raise ValueError("invalid or duplicate scale quantizer")
            seen.add(scale)
            n_symbols[scale] = count
            context_counts[scale, :count] = np.frombuffer(blob, dtype="<u2", count=count, offset=position)
            position += 2 * count
            codebooks[scale, :count] = np.frombuffer(blob, dtype="<f2", count=count, offset=position)
            position += 2 * count
    if magic == MAGIC_ROWS:
        if position + 8 * rows > len(blob):
            raise ValueError("truncated FP4ECR row table")
        row_table = position
        position += 8 * rows
    scale_start = position
    code_start = scale_start + scale_bytes
    end = code_start + code_bytes
    if end != len(blob):
        raise ValueError("FP4ECS lengths do not match the blob")
    scale_model = StaticModel(scale_freq, PRECISION)
    code_model = ContextModel(context_counts, PRECISION)
    scales = np.empty((rows, cols // 32), dtype=np.uint8)
    symbols = np.empty((rows, cols // 32, 32), dtype=np.uint8)
    if magic == MAGIC_ROWS:
        for row in range(rows):
            scale_offset, code_offset = struct.unpack_from("<II", blob, row_table + 8 * row)
            next_scale = struct.unpack_from("<I", blob, row_table + 8 * (row + 1))[0] if row + 1 < rows else scale_bytes
            next_code = struct.unpack_from("<I", blob, row_table + 8 * (row + 1) + 4)[0] if row + 1 < rows else code_bytes
            if scale_offset > next_scale or next_scale > scale_bytes or code_offset > next_code or next_code > code_bytes:
                raise ValueError("invalid FP4ECR row offsets")
            scales[row] = scale_model.decode(blob[scale_start + scale_offset:scale_start + next_scale], cols // 32)
            contexts = np.repeat(scales[row], 32)
            symbols[row] = code_model.decode(blob[code_start + code_offset:code_start + next_code], cols, contexts).reshape(cols // 32, 32)
    else:
        scales[:] = scale_model.decode(blob[scale_start:code_start], rows * (cols // 32)).reshape(rows, cols // 32)
        contexts = np.repeat(scales[..., None], 32, axis=-1).ravel()
        symbols[:] = code_model.decode(blob[code_start:end], rows * cols, contexts).reshape(rows, cols // 32, 32)
    info = {
        "rows": rows,
        "cols": cols,
        "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (rows * cols),
        "row_independent": magic == MAGIC_ROWS,
        "decode_seconds": time.monotonic() - started,
    }
    return scales, symbols, codebooks, n_symbols, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact scale-conditional scalar compression of native MXFP4")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--row-independent", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    header = model_header(args.model)
    index = args.layer * 384 + args.expert
    role_names = [r[0] for r in ROLES]
    role, rows, cols = next(r for r in ROLES if r[0] == args.role)
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:role_names.index(args.role)])
    offset = header["sections"]["experts"]["offset"] + index * 18800640 + role_offset
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    blob, info = encode_conditional(raw, rows, cols, args.target, args.row_independent)
    scales, symbols, codebooks, n_symbols, decode_info = decode_conditional(blob)
    original_scales, original_codes = decode_role(raw, rows, cols)
    mappings = np.zeros((256, 16), dtype=np.uint8)
    for quantizer in info["quantizers"]:
        mappings[quantizer["scale"]] = quantizer["mapping"]
    expected = mappings[np.repeat(original_scales[..., None], 32, axis=-1), original_codes]
    if not np.array_equal(scales, original_scales) or not np.array_equal(symbols, expected):
        raise AssertionError("conditional scalar entropy round trip failed")
    for quantizer in info["quantizers"]:
        scale = quantizer["scale"]
        if not np.array_equal(codebooks[scale, :n_symbols[scale]], np.asarray(quantizer["codebook"], dtype=np.float16)):
            raise AssertionError("conditional codebook round trip failed")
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
