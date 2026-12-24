#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from fp4_conditional_codec import HEADER, decode_conditional
from fp4_expert import assemble, split
from rans import ContextModel, StaticModel

MAGIC = b"FP4ECI4\0"
PRECISION = 12


def encode_interleaved(scales: np.ndarray, symbols: np.ndarray, codebooks: np.ndarray, n_symbols: np.ndarray,
                       lanes: int = 4) -> tuple[bytes, dict]:
    started = time.monotonic()
    rows = scales.shape[0]
    cols = symbols.shape[1] * 32
    if lanes not in (1, 2, 4) or symbols.shape[0] != rows or cols % 32:
        raise ValueError("invalid interleave or matrix geometry")
    scale_model = StaticModel(np.bincount(scales.ravel(), minlength=256), PRECISION)
    flat_scales = scales.reshape(rows, -1)
    contexts = np.repeat(flat_scales[..., None], 32, axis=-1).ravel().astype(np.uint16)
    joint = np.bincount(((contexts << 4) | symbols.ravel()), minlength=4096).reshape(256, 16)
    code_model = ContextModel(joint, PRECISION)
    present = np.flatnonzero(joint.sum(axis=1))
    tables = bytearray(scale_model.freq.astype("<u2").tobytes())
    tables.extend(scale_model.cumulative.astype("<u2").tobytes())
    tables.extend(bytes(1024))
    for scale in present:
        count = int(n_symbols[scale])
        if not 1 <= count <= 16:
            raise ValueError("invalid scale quantizer")
        record_offset = HEADER.size + len(tables)
        struct.pack_into("<I", tables, 512 + 514 + 4 * scale, record_offset)
        record = bytearray(100)
        record[0] = scale
        record[1] = count
        record[2:34] = code_model.freq[scale].astype("<u2").tobytes()
        record[34:68] = code_model.cumulative[scale].astype("<u2").tobytes()
        record[68:100] = codebooks[scale].astype("<f2").tobytes()
        tables.extend(record)
    records = bytearray()
    scale_parts, code_parts = [], []
    scale_offset = code_offset = 0
    flat_symbols = symbols.reshape(rows, -1)
    for row in range(rows):
        record = bytearray(8 + 4 * lanes)
        struct.pack_into("<II", record, 0, scale_offset, code_offset)
        row_contexts = np.repeat(flat_scales[row], 32)
        for lane in range(lanes):
            scale_part = scale_model.encode(flat_scales[row, lane::lanes])
            code_part = code_model.encode(flat_symbols[row, lane::lanes], row_contexts[lane::lanes])
            if len(scale_part) > 65535 or len(code_part) > 65535:
                raise ValueError("row stream exceeds the 16-bit index")
            struct.pack_into("<H", record, 8 + 2 * lane, len(scale_part))
            struct.pack_into("<H", record, 8 + 2 * lanes + 2 * lane, len(code_part))
            scale_parts.append(scale_part)
            code_parts.append(code_part)
            scale_offset += len(scale_part)
            code_offset += len(code_part)
        records.extend(record)
    scale_stream = b"".join(scale_parts)
    code_stream = b"".join(code_parts)
    header = HEADER.pack(MAGIC, rows, cols, len(present), PRECISION | (lanes << 16), len(scale_stream), len(code_stream))
    blob = header + bytes(tables) + bytes(records) + scale_stream + code_stream
    return blob, {
        "rows": rows,
        "cols": cols,
        "lanes": lanes,
        "original_bytes": 0,
        "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (rows * cols),
        "row_table_bytes": len(records),
        "scale_stream_bytes": len(scale_stream),
        "code_stream_bytes": len(code_stream),
        "encode_seconds": time.monotonic() - started,
    }


def decode_interleaved(blob: bytes) -> tuple[np.ndarray, np.ndarray, dict]:
    if len(blob) < HEADER.size:
        raise ValueError("truncated interleaved header")
    magic, rows, cols, n_contexts, precision, scale_bytes, code_bytes = HEADER.unpack_from(blob)
    lanes = precision >> 16
    if magic != MAGIC or precision & 0xFFFF != PRECISION or lanes not in (1, 2, 4):
        raise ValueError("invalid interleaved header")
    if rows <= 0 or cols <= 0 or cols % 32 or not 1 <= n_contexts <= 256:
        raise ValueError("invalid interleaved geometry")
    scale_freq = np.frombuffer(blob, dtype="<u2", count=256, offset=HEADER.size).astype(np.int64)
    context_counts = np.zeros((256, 16), dtype=np.int64)
    codebooks = np.zeros((256, 16), dtype=np.float16)
    n_symbols = np.zeros(256, dtype=np.uint8)
    seen = set()
    position = HEADER.size + 512 + 514 + 1024
    for _ in range(n_contexts):
        if position + 100 > len(blob):
            raise ValueError("truncated interleaved quantizer")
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
    stride = 8 + 4 * lanes
    if position + stride * rows > len(blob):
        raise ValueError("truncated interleaved row table")
    row_table = position
    scale_start = row_table + stride * rows
    code_start = scale_start + scale_bytes
    if code_start + code_bytes != len(blob):
        raise ValueError("interleaved stream lengths do not match")
    scale_model = StaticModel(scale_freq, PRECISION)
    code_model = ContextModel(context_counts, PRECISION)
    scales = np.empty((rows, cols // 32), dtype=np.uint8)
    symbols = np.empty((rows, cols), dtype=np.uint8)
    for row in range(rows):
        record = row_table + row * stride
        scale_offset, code_offset = struct.unpack_from("<II", blob, record)
        for lane in range(lanes):
            scale_size = struct.unpack_from("<H", blob, record + 8 + 2 * lane)[0]
            scales[row, lane::lanes] = scale_model.decode(blob[scale_start + scale_offset:scale_start + scale_offset + scale_size],
                                                         cols // 32 // lanes)
            scale_offset += scale_size
        row_contexts = np.repeat(scales[row], 32)
        for lane in range(lanes):
            code_size = struct.unpack_from("<H", blob, record + 8 + 2 * lanes + 2 * lane)[0]
            try:
                symbols[row, lane::lanes] = code_model.decode(blob[code_start + code_offset:code_start + code_offset + code_size],
                                                              cols // lanes, row_contexts[lane::lanes])
            except ValueError as error:
                raise ValueError(f"row {row} lane {lane}: {error}") from error
            code_offset += code_size
    return scales, symbols, {"rows": rows, "cols": cols, "lanes": lanes, "codebooks": codebooks, "n_symbols": n_symbols}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FP4ECR row streams to independent interleaved rANS streams")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    original = args.input.read_bytes()
    parts = []
    for begin, end in split(original):
        scales, symbols, codebooks, n_symbols, _ = decode_conditional(original[begin:end])
        blob, info = encode_interleaved(scales, symbols, codebooks, n_symbols, args.lanes)
        decoded_scales, decoded_symbols, decoded_info = decode_interleaved(blob)
        if not np.array_equal(scales, decoded_scales) or not np.array_equal(symbols, decoded_symbols.reshape(symbols.shape)):
            raise AssertionError("interleaved entropy round trip failed")
        if not np.array_equal(codebooks, decoded_info["codebooks"]) or not np.array_equal(n_symbols, decoded_info["n_symbols"]):
            raise AssertionError("interleaved codebook round trip failed")
        info["original_bytes"] = end - begin
        info["overhead_bpw"] = info["actual_bpw"] - 8 * (end - begin) / info["rows"] / info["cols"]
        parts.append(blob)
    output = assemble(parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    result = {
        "input": str(args.input),
        "output": str(args.output),
        "original_bytes": len(original),
        "compressed_bytes": len(output),
        "overhead_bytes": len(output) - len(original),
        "overhead_bpw": 8 * (len(output) - len(original)) / (3 * 2304 * 5120),
        "lanes": args.lanes,
        "round_trip": True,
        "roles": parts and [len(part) for part in parts],
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
