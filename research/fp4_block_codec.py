#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from fp4_conditional_codec import HEADER, decode_conditional
from fp4_expert import assemble, split
from rans import ContextModel, StaticModel

MAGIC = b"FP4ECB3\0"
PRECISION = 12
LANES = 32
ROW_BLOCK = 32
BLOCK_RECORD = struct.Struct("<III" + "H" * LANES)


def model_tables(scales: np.ndarray, symbols: np.ndarray, codebooks: np.ndarray,
                 n_symbols: np.ndarray) -> tuple[bytes, StaticModel, ContextModel]:
    scale_model = StaticModel(np.bincount(scales.ravel(), minlength=256), PRECISION)
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel().astype(np.uint16)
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
    return bytes(tables), scale_model, code_model


def encode_block(scales: np.ndarray, symbols: np.ndarray, codebooks: np.ndarray,
                 n_symbols: np.ndarray, row_block: int = ROW_BLOCK) -> tuple[bytes, dict]:
    rows, blocks = scales.shape
    symbols = symbols.reshape(rows, -1)
    cols = symbols.shape[1]
    if row_block not in (1, 2, 4, 8, 16, 32):
        raise ValueError("row block must be a power of two in 1..32")
    if symbols.shape != (rows, cols) or blocks * 32 != cols or rows % row_block or cols % LANES:
        raise ValueError("matrix geometry is not divisible into 32-lane, 32-row blocks")
    tables, scale_model, code_model = model_tables(scales, symbols, codebooks, n_symbols)
    records = bytearray()
    scale_parts, code_parts = [], []
    scale_offset = code_offset = 0
    for first in range(0, rows, row_block):
        last = first + row_block
        row_scales = scales[first:last]
        scale_part = scale_model.encode(row_scales.ravel())
        if len(scale_part) > 0xFFFFFFFF:
            raise ValueError("scale stream is too large")
        code_sizes = []
        for lane in range(LANES):
            code_part = code_model.encode(symbols[first:last, lane::LANES].ravel(),
                                          np.repeat(row_scales[..., None], 32, axis=-1).reshape(row_block, cols)[:, lane::LANES].ravel())
            if len(code_part) > 65535:
                raise ValueError("code stream exceeds the 16-bit index")
            code_parts.append(code_part)
            code_sizes.append(len(code_part))
        records.extend(BLOCK_RECORD.pack(scale_offset, code_offset, len(scale_part), *code_sizes))
        scale_parts.append(scale_part)
        scale_offset += len(scale_part)
        code_offset += sum(code_sizes)
    scale_stream = b"".join(scale_parts)
    code_stream = b"".join(code_parts)
    header = HEADER.pack(MAGIC, rows, cols, len(code_model.models) - sum(model is None for model in code_model.models),
                         PRECISION | (row_block << 16), len(scale_stream), len(code_stream))
    blob = header + tables + bytes(records) + scale_stream + code_stream
    return blob, {"rows": rows, "cols": cols, "row_block": row_block, "lanes": LANES,
                  "compressed_bytes": len(blob), "actual_bpw": 8 * len(blob) / (rows * cols),
                  "block_table_bytes": len(records), "scale_stream_bytes": len(scale_stream),
                  "code_stream_bytes": len(code_stream)}


def decode_block(blob: bytes) -> tuple[np.ndarray, np.ndarray, dict]:
    if len(blob) < HEADER.size:
        raise ValueError("truncated block header")
    magic, rows, cols, n_contexts, precision, scale_bytes, code_bytes = HEADER.unpack_from(blob)
    row_block = precision >> 16
    if magic != MAGIC or precision & 0xFFFF != PRECISION or row_block not in (1, 2, 4, 8, 16, 32):
        raise ValueError("invalid block header")
    if rows <= 0 or cols <= 0 or rows % row_block or cols % LANES or not 1 <= n_contexts <= 256:
        raise ValueError("invalid block geometry")
    scale_freq = np.frombuffer(blob, dtype="<u2", count=256, offset=HEADER.size).astype(np.int64)
    context_counts = np.zeros((256, 16), dtype=np.int64)
    codebooks = np.zeros((256, 16), dtype=np.float16)
    n_symbols = np.zeros(256, dtype=np.uint8)
    seen = set()
    position = HEADER.size + 512 + 514 + 1024
    for _ in range(n_contexts):
        if position + 100 > len(blob):
            raise ValueError("truncated block quantizer")
        scale = blob[position]
        count = blob[position + 1]
        directory = HEADER.size + 512 + 514 + 4 * scale
        if scale in seen or not 1 <= count <= 16 or struct.unpack_from("<I", blob, directory)[0] != position:
            raise ValueError("invalid or duplicate block quantizer")
        seen.add(scale)
        n_symbols[scale] = count
        context_counts[scale] = np.frombuffer(blob, dtype="<u2", count=16, offset=position + 2)
        codebooks[scale] = np.frombuffer(blob, dtype="<f2", count=16, offset=position + 68)
        position += 100
    block_count = rows // row_block
    if position + BLOCK_RECORD.size * block_count > len(blob):
        raise ValueError("truncated block table")
    block_table = position
    scale_start = block_table + BLOCK_RECORD.size * block_count
    code_start = scale_start + scale_bytes
    if code_start + code_bytes != len(blob):
        raise ValueError("block stream lengths do not match")
    scale_model = StaticModel(scale_freq, PRECISION)
    code_model = ContextModel(context_counts, PRECISION)
    scales = np.empty((rows, cols // 32), dtype=np.uint8)
    symbols = np.empty((rows, cols), dtype=np.uint8)
    for block, first in enumerate(range(0, rows, row_block)):
        last = first + row_block
        values = BLOCK_RECORD.unpack_from(blob, block_table + block * BLOCK_RECORD.size)
        scale_offset, code_offset, scale_size, *code_sizes = values
        row_scales = scale_model.decode(blob[scale_start + scale_offset:scale_start + scale_offset + scale_size],
                                       row_block * (cols // 32)).reshape(row_block, cols // 32)
        scales[first:last] = row_scales
        row_contexts = np.repeat(row_scales[..., None], 32, axis=-1).reshape(row_block, cols)
        for lane, code_size in enumerate(code_sizes):
            part = blob[code_start + code_offset:code_start + code_offset + code_size]
            code_offset += code_size
            count = row_block * (cols // LANES)
            contexts = row_contexts[:, lane::LANES].ravel()
            symbols[first:last, lane::LANES] = code_model.decode(part, count, contexts).reshape(row_block, -1)
    return scales, symbols.reshape(rows, cols // 32, 32), {"rows": rows, "cols": cols, "codebooks": codebooks, "n_symbols": n_symbols,
                             "row_block": row_block, "lanes": LANES}


def convert_expert(original: bytes, row_block: int = ROW_BLOCK) -> tuple[bytes, list[dict]]:
    output = []
    infos = []
    for begin, end in split(original):
        scales, symbols, codebooks, n_symbols, _ = decode_conditional(original[begin:end])
        blob, info = encode_block(scales, symbols, codebooks, n_symbols, row_block)
        decoded_scales, decoded_symbols, decoded_info = decode_block(blob)
        if not np.array_equal(scales, decoded_scales) or not np.array_equal(symbols, decoded_symbols):
            raise AssertionError("block entropy round trip failed")
        if not np.array_equal(codebooks, decoded_info["codebooks"]) or not np.array_equal(n_symbols, decoded_info["n_symbols"]):
            raise AssertionError("block codebook round trip failed")
        info["original_bytes"] = end - begin
        info["overhead_bpw"] = info["actual_bpw"] - 8 * (end - begin) / info["rows"] / info["cols"]
        infos.append(info)
        output.append(blob)
    return assemble(output), infos


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FP4ECR rows to 32-row, 32-lane block rANS streams")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--row-block", type=int, choices=(1, 2, 4, 8, 16, 32), default=ROW_BLOCK)
    args = parser.parse_args()
    original = args.input.read_bytes()
    output, infos = convert_expert(original, args.row_block)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    result = {"input": str(args.input), "output": str(args.output), "original_bytes": len(original),
              "compressed_bytes": len(output), "overhead_bytes": len(output) - len(original),
              "overhead_bpw": 8 * (len(output) - len(original)) / (3 * 2304 * 5120),
              "row_block": args.row_block, "lanes": LANES, "round_trip": True, "roles": infos}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
