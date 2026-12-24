#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools"))
import model_file as MF  # noqa: E402

HIDDEN = 5120
FF = 2304
LAYERS = 40
EXPERTS = 384
ROLES = (("gate", 2304, 5120), ("up", 2304, 5120), ("down", 5120, 2304))
VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
EXPERT_BYTES = 3 * HIDDEN * FF * 17 // 32
EXPERT_WEIGHTS = 3 * HIDDEN * FF


def entropy(counts: np.ndarray) -> float:
    p = np.asarray(counts, dtype=np.float64).ravel()
    p = p[p > 0]
    if not p.size:
        return 0.0
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def conditional_entropy(joint: np.ndarray) -> float:
    return entropy(joint) - entropy(joint.sum(axis=-1))


def model_header(path: Path) -> dict:
    with path.open("rb") as f:
        head = f.read(MF.HEADER_BYTES)
    if len(head) != MF.HEADER_BYTES:
        raise ValueError(f"{path}: incomplete Basalt header")
    magic, version, n, file_bytes, part, extra, _, pack_id = MF.HEADER.unpack_from(head)
    if magic != MF.MAGIC or version not in (MF.LEGACY_VERSION, MF.VERSION) or part != 0:
        raise ValueError(f"{path}: not part 1 of a supported Basalt pack")
    sections = {}
    for i in range(n):
        name, off, size, digest, pt, _ = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
        name = name.rstrip(b"\0").decode()
        sections[name] = {"offset": off, "bytes": size, "part": pt, "sha256": digest.hex()}
    if "experts" not in sections or sections["experts"]["part"] != 0:
        raise ValueError(f"{path}: routed experts are not in part 1")
    expected = LAYERS * EXPERTS * EXPERT_BYTES
    if sections["experts"]["bytes"] != expected:
        raise ValueError(f"{path}: expert section has {sections['experts']['bytes']} bytes, expected {expected}")
    return {
        "version": version,
        "file_bytes": file_bytes,
        "extra_parts": extra,
        "pack_id": pack_id.hex(),
        "sections": sections,
    }


def decode_role(raw: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    blocks = raw.reshape(rows, cols // 32, 17)
    packed = blocks[..., 1:]
    codes = np.concatenate((packed & 15, packed >> 4), axis=-1)
    return blocks[..., 0], codes


def rd_candidates(code_hist: np.ndarray, joint: np.ndarray, scale_entropy: float) -> list[dict]:
    signed = code_hist.reshape(2, 8).astype(np.float64)
    q = signed.sum(axis=0)
    q /= q.sum()
    scales = np.arange(256)
    max_scale = int(np.flatnonzero(joint.sum(axis=1))[-1])
    scale_weights = np.ldexp(1.0, 2 * (scales - max_scale))
    weighted = (joint.reshape(256, 2, 8) * scale_weights[:, None, None]).sum(axis=(0, 1))
    candidates = []
    for mask in range(1 << 7):
        cuts = [0] + [i + 1 for i in range(7) if mask >> i & 1] + [8]
        recon = np.empty(8)
        probabilities = []
        for lo, hi in zip(cuts, cuts[1:]):
            mass = q[lo:hi].sum()
            if mass == 0:
                recon[lo:hi] = VALUES[lo]
                continue
            weight = weighted[lo:hi].sum()
            centroid = np.dot(weighted[lo:hi], VALUES[lo:hi]) / weight if weight else np.dot(q[lo:hi], VALUES[lo:hi]) / mass
            recon[lo:hi] = centroid
            probabilities.extend((mass / 2, mass / 2) if centroid > 1e-15 else (mass,))
        p = np.asarray(probabilities)
        rate = float(-np.sum(p[p > 0] * np.log2(p[p > 0]))) + scale_entropy / 32
        mse = np.dot(weighted, (VALUES - recon) ** 2)
        energy = np.dot(weighted, VALUES**2)
        candidates.append({
            "rate": rate,
            "relative_mse": float(mse / energy),
            "cuts": cuts,
            "reconstruction": recon.tolist(),
        })
    return candidates


def best_rd(code_hist: np.ndarray, joint: np.ndarray, scale_hist: np.ndarray, targets: list[float]) -> list[dict]:
    candidates = rd_candidates(code_hist, joint, entropy(scale_hist))
    out = []
    for target in targets:
        feasible = [c for c in candidates if c["rate"] <= target]
        best = min(feasible, key=lambda c: c["relative_mse"])
        out.append({"target": target, **best})
    return out


def metrics_from(stats: dict) -> dict:
    h_code = entropy(stats["code_hist"])
    h_scale = entropy(stats["scale_hist"])
    h_code_scale = conditional_entropy(stats["joint"])
    h_scale_previous = conditional_entropy(stats["scale_previous_hist"])
    return {
        "code_entropy": h_code,
        "scale_entropy": h_scale,
        "canonical_zero_code_entropy": entropy(stats["canonical_hist"]),
        "code_given_scale": h_code_scale,
        "code_given_previous": conditional_entropy(stats["code_previous_hist"]),
        "scale_given_previous_in_row": h_scale_previous,
        "code_given_previous_row": conditional_entropy(stats["vertical_hist"]),
        "independent_bpw": h_code + h_scale / 32,
        "scale_context_bpw": h_code_scale + h_scale / 32,
        "row_context_bpw": h_code_scale + h_scale_previous / 32,
    }


def role_statistics(scales: np.ndarray, codes: np.ndarray) -> dict:
    code_hist = np.bincount(codes.ravel(), minlength=16)
    scale_hist = np.bincount(scales.ravel(), minlength=256)
    scale_context = np.repeat(scales[..., None], 32, axis=-1).astype(np.uint16)
    joint = np.bincount(((scale_context << 4) | codes).ravel(), minlength=4096).reshape(256, 16)
    previous = np.concatenate((np.full((*codes.shape[:-1], 1), 16, dtype=np.uint8), codes[..., :-1]), axis=-1)
    code_previous = np.bincount(
        ((previous.astype(np.uint16) << 4) | codes).ravel(), minlength=17 * 16
    ).reshape(17, 16)
    scale_previous = np.bincount(
        ((scales[:, :-1].astype(np.uint16) << 8) | scales[:, 1:]).ravel(), minlength=65536
    ).reshape(256, 256)
    vertical = np.bincount(
        ((codes[:-1].astype(np.uint16) << 4) | codes[1:]).ravel(), minlength=256
    ).reshape(16, 16)
    canonical = codes.copy()
    canonical[canonical == 8] = 0
    canonical_hist = np.bincount(canonical.ravel(), minlength=16)
    stats = {
        "weights": int(codes.size),
        "code_hist": code_hist,
        "scale_hist": scale_hist,
        "joint": joint,
        "code_previous_hist": code_previous,
        "scale_previous_hist": scale_previous,
        "vertical_hist": vertical,
        "canonical_hist": canonical_hist,
    }
    stats["metrics"] = metrics_from(stats)
    return stats


def public_statistics(stats: dict, targets: list[float], include_rd: bool = True) -> dict:
    result = {"weights": stats["weights"], **metrics_from(stats)}
    if "compression" in stats:
        result["compression"] = stats["compression"]
    if include_rd:
        result["scalar_rd"] = best_rd(stats["code_hist"], stats["joint"], stats["scale_hist"], targets)
    return result


def merge_statistics(total: dict, current: dict) -> None:
    total["weights"] += current["weights"]
    for key in ("code_hist", "scale_hist", "joint", "code_previous_hist", "scale_previous_hist", "vertical_hist", "canonical_hist"):
        total[key] += current[key]


def compression_benchmark(raw: np.ndarray, scales: np.ndarray, codes: np.ndarray) -> dict:
    import zstandard as zstd

    bitplanes = np.packbits(np.stack([((codes >> i) & 1) for i in range(4)], axis=0), axis=-1).ravel()
    packed_codes = ((codes[..., 0::2] << 4) | codes[..., 1::2]).ravel()
    streams = {
        "raw": raw.tobytes(),
        "scale_and_unpacked_codes": scales.tobytes() + codes.astype(np.uint8).tobytes(),
        "scale_and_packed_codes": scales.tobytes() + packed_codes.tobytes(),
        "scale_and_bitplanes": scales.tobytes() + bitplanes.tobytes(),
    }
    out = {}
    for level in (3, 19):
        cctx = zstd.ZstdCompressor(level=level)
        out[f"zstd_{level}"] = {name: len(cctx.compress(data)) for name, data in streams.items()}
    return out


def downloaded_prefix(path: Path) -> int:
    journal = path.with_name(path.name + ".ranges.json")
    if not journal.exists():
        return path.stat().st_size
    state = json.loads(journal.read_text())
    done = set(state["done"])
    position = state["prefix"]
    chunk = 64 << 20
    while position in done:
        position += chunk
    return min(position, state["size"])


def init_entropy_worker(path: str, offset: int, targets: list[float], compression: bool = False, first: int = 0) -> None:
    global _SCAN_PATH, _SCAN_OFFSET, _SCAN_TARGETS, _SCAN_COMPRESSION, _SCAN_FIRST
    _SCAN_PATH = path
    _SCAN_OFFSET = offset
    _SCAN_TARGETS = targets
    _SCAN_COMPRESSION = compression
    _SCAN_FIRST = first


def entropy_expert(index: int) -> tuple[int, dict, dict]:
    with open(_SCAN_PATH, "rb", buffering=0) as f:
        f.seek(_SCAN_OFFSET + index * EXPERT_BYTES)
        raw = np.frombuffer(f.read(EXPERT_BYTES), dtype=np.uint8)
    if raw.size != EXPERT_BYTES:
        raise IOError(f"expert {index}: short read")
    role_stats = {}
    offset = 0
    for role, rows, cols in ROLES:
        role_bytes = rows * cols // 32 * 17
        scales, codes = decode_role(raw[offset:offset + role_bytes], rows, cols)
        role_stats[role] = role_statistics(scales, codes)
        if _SCAN_COMPRESSION and index == _SCAN_FIRST:
            role_stats[role]["compression"] = compression_benchmark(raw[offset:offset + role_bytes], scales, codes)
        offset += role_bytes
    public = {role: public_statistics(stats, _SCAN_TARGETS) for role, stats in role_stats.items()}
    return index, role_stats, public


def scan(args: argparse.Namespace) -> dict:
    path = args.model.resolve()
    header = model_header(path)
    section = header["sections"]["experts"]
    source_bytes = downloaded_prefix(path)
    available = max(0, (source_bytes - section["offset"]) // EXPERT_BYTES)
    requested = LAYERS * EXPERTS if args.experts < 0 else args.experts
    indices = list(range(args.start, LAYERS * EXPERTS, args.stride))[:requested]
    indices = [i for i in indices if i < available]
    if not indices:
        raise ValueError(f"no complete experts available; {available} are present")
    totals = {name: {"weights": 0} for name, _, _ in ROLES}
    per_expert = []
    per_layer = {}
    started = time.monotonic()

    def results():
        init_entropy_worker(str(path), section["offset"], args.targets, args.compression, indices[0])
        if args.workers == 1:
            for index in indices:
                yield entropy_expert(index)
        else:
            with mp.Pool(args.workers, initializer=init_entropy_worker,
                         initargs=(str(path), section["offset"], args.targets, args.compression, indices[0])) as pool:
                yield from pool.imap(entropy_expert, indices)

    for number, (index, role_stats, public) in enumerate(results(), 1):
        layer, expert = divmod(index, EXPERTS)
        for role, _, _ in ROLES:
            stats = role_stats[role]
            if role not in totals or "code_hist" not in totals[role]:
                totals[role] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
            else:
                merge_statistics(totals[role], stats)
            layer_key = str(layer)
            if layer_key not in per_layer:
                per_layer[layer_key] = {}
            if role not in per_layer[layer_key]:
                per_layer[layer_key][role] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
            else:
                merge_statistics(per_layer[layer_key][role], stats)
        expert_result = {
            "layer": layer,
            "expert": expert,
            "roles": public,
        }
        per_expert.append(expert_result)
        if args.progress and (number % args.progress == 0 or number == len(indices)):
            elapsed = time.monotonic() - started
            print(f"{number}/{len(indices)} experts, {elapsed:.1f}s, last L{layer:02d} E{expert:03d}", file=sys.stderr, flush=True)
    all_stats = None
    for role in totals.values():
        if all_stats is None:
            all_stats = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in role.items()}
        else:
            merge_statistics(all_stats, role)
    return {
        "source": {
            "path": str(path),
            "observed_file_bytes": path.stat().st_size,
            "pack_id": header["pack_id"],
            "expert_section_sha256": section["sha256"],
            "expert_offset": section["offset"],
            "available_experts": int(available),
        },
        "geometry": {
            "layers": LAYERS,
            "experts_per_layer": EXPERTS,
            "hidden": HIDDEN,
            "intermediate": FF,
            "expert_bytes": EXPERT_BYTES,
            "expert_weights": EXPERT_WEIGHTS,
            "native_bpw": 4.25,
        },
        "selection": {"start": args.start, "stride": args.stride, "count": len(indices), "workers": args.workers},
        "targets": args.targets,
        "aggregate": public_statistics(all_stats, args.targets),
        "roles": {role: public_statistics(stats, args.targets) for role, stats in totals.items()},
        "layers": {
            layer: {role: public_statistics(stats, args.targets) for role, stats in roles.items()}
            for layer, roles in per_layer.items()
        },
        "experts": per_expert,
        "elapsed_seconds": time.monotonic() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure native DeepSeek MXFP4 expert entropy and scalar rate-distortion")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--experts", type=int, default=-1)
    parser.add_argument("--targets", type=float, nargs="+", default=[2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75])
    parser.add_argument("--compression", action="store_true")
    parser.add_argument("--progress", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.start < 0 or args.stride <= 0 or args.experts == 0 or args.experts < -1:
        parser.error("start must be nonnegative, stride positive, and experts positive or -1")
    if args.workers <= 0:
        parser.error("workers must be positive")
    result = scan(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "experts": result["selection"]["count"],
        "aggregate": {k: v for k, v in result["aggregate"].items() if k != "scalar_rd"},
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
