#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from fp4_conditional_codec import decode_conditional, encode_conditional
from fp4_entropy import EXPERT_BYTES, ROLES, decode_role, model_header

MAGIC = b"FP4ECX1\0"
HEADER = struct.Struct("<8sIIII")


def assemble(parts: list[bytes]) -> bytes:
    if len(parts) != 3 or any(len(part) > 0xFFFFFFFF for part in parts):
        raise ValueError("an FP4ECX expert needs three matrix streams")
    gate_offset = HEADER.size
    up_offset = gate_offset + len(parts[0])
    down_offset = up_offset + len(parts[1])
    total = down_offset + len(parts[2])
    return HEADER.pack(MAGIC, gate_offset, up_offset, down_offset, total) + b"".join(parts)


def split(blob: bytes) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    if len(blob) < HEADER.size:
        raise ValueError("truncated FP4ECX expert")
    magic, gate, up, down, total = HEADER.unpack_from(blob)
    if magic != MAGIC or gate != HEADER.size or not gate < up < down < total or total != len(blob):
        raise ValueError("invalid FP4ECX offsets")
    return (gate, up), (up, down), (down, total)


def encode_expert(raw: np.ndarray, target_bpw: float, verify: bool = True) -> tuple[bytes, dict]:
    if raw.size != EXPERT_BYTES:
        raise ValueError(f"expected {EXPERT_BYTES} native expert bytes")
    started = time.monotonic()
    parts = []
    roles = []
    offset = 0
    for role, rows, cols in ROLES:
        role_bytes = rows * cols // 32 * 17
        blob, info = encode_conditional(raw[offset:offset + role_bytes], rows, cols, target_bpw, True)
        if verify:
            scales, symbols, codebooks, n_symbols, decode_info = decode_conditional(blob)
            original_scales, original_codes = decode_role(raw[offset:offset + role_bytes], rows, cols)
            mappings = np.zeros((256, 16), dtype=np.uint8)
            for quantizer in info["quantizers"]:
                mappings[quantizer["scale"]] = quantizer["mapping"]
            expected = mappings[np.repeat(original_scales[..., None], 32, axis=-1), original_codes]
            if not np.array_equal(scales, original_scales) or not np.array_equal(symbols, expected):
                raise AssertionError(f"{role}: entropy round trip failed")
            for quantizer in info["quantizers"]:
                scale = quantizer["scale"]
                if not np.array_equal(codebooks[scale, :n_symbols[scale]], np.asarray(quantizer["codebook"], dtype=np.float16)):
                    raise AssertionError(f"{role}: codebook round trip failed")
            info.update(decode_info)
        info["role"] = role
        roles.append(info)
        parts.append(blob)
        offset += role_bytes
    blob = assemble(parts)
    info = {
        "target_bpw": target_bpw,
        "native_bytes": raw.size,
        "compressed_bytes": len(blob),
        "actual_bpw": 8 * len(blob) / (3 * 2304 * 5120),
        "compression_ratio": raw.size / len(blob),
        "weight_average_relative_mse": sum(r["relative_mse"] for r in roles) / 3,
        "weight_average_cosine": sum(r["cosine"] for r in roles) / 3,
        "roles": roles,
        "encode_seconds": time.monotonic() - started,
    }
    return blob, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode one complete native DeepSeek expert with independent role streams")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    index = args.layer * 384 + args.expert
    if index < 0 or index >= 40 * 384:
        parser.error("layer or expert is out of range")
    header = model_header(args.model)
    offset = header["sections"]["experts"]["offset"] + index * EXPERT_BYTES
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(EXPERT_BYTES), dtype=np.uint8)
    if raw.size != EXPERT_BYTES:
        raise ValueError("expert is not fully downloaded")
    blob, info = encode_expert(raw, args.target)
    split(blob)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(blob)
    info.update({"layer": args.layer, "expert": args.expert, "output": str(args.output), "round_trip": True})
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "roles"}, indent=2))
    for role in info["roles"]:
        print(json.dumps({k: role[k] for k in ("role", "actual_bpw", "relative_mse", "cosine", "compressed_bytes")}))


if __name__ == "__main__":
    main()
