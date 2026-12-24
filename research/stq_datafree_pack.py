#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools"))
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
import model_sections as S
from checkpoint import bounded_imap
from model_file import ModelFile
from fp4_entropy import EXPERT_BYTES, EXPERT_WEIGHTS, EXPERTS, LAYERS
from stq_datafree import TileEncoder, encode_expert

_SOURCE = ""
_OFFSET = 0
_RATE_N = 0
_CACHE = None
_ENCODER = None


def init_worker(source: str, offset: int, rate_n: int, cache: str | None, backend: str) -> None:
    global _SOURCE, _OFFSET, _RATE_N, _CACHE, _ENCODER
    _SOURCE, _OFFSET, _RATE_N = source, offset, rate_n
    _CACHE = Path(cache) if cache else None
    if _CACHE:
        _CACHE.mkdir(parents=True, exist_ok=True)
    _ENCODER = TileEncoder(1, backend)


def encode_index(index: int) -> tuple[int, bytes, dict]:
    cache_path = _CACHE / f"{index:05d}.pair1" if _CACHE else None
    summary_path = _CACHE / f"{index:05d}.json" if _CACHE else None
    if cache_path and cache_path.exists() and summary_path.exists():
        blob = cache_path.read_bytes()
        summary = json.loads(summary_path.read_text())
        if hashlib.sha256(blob).hexdigest() != summary["sha256"]:
            raise IOError(f"cached expert {index} has a SHA-256 mismatch")
        return index, blob, summary
    with open(_SOURCE, "rb", buffering=0) as f:
        f.seek(_OFFSET + index * EXPERT_BYTES)
        raw = np.frombuffer(f.read(EXPERT_BYTES), dtype=np.uint8)
    layer, expert = divmod(index, EXPERTS)
    blob, info = encode_expert(raw, _RATE_N, _ENCODER, layer, expert)
    summary = {
        "layer": layer, "expert": expert, "bytes": len(blob), "bpw": info["actual_bpw"],
        "relative_mse": info["weight_average_relative_mse"], "cosine": info["weight_average_cosine"],
        "roles": info["roles"], "elapsed_seconds": info["elapsed_seconds"],
    }
    if cache_path:
        summary["sha256"] = hashlib.sha256(blob).hexdigest()
        temporary_blob = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.pair1.tmp")
        temporary_blob.write_bytes(blob)
        temporary_blob.replace(cache_path)
        temporary_summary = summary_path.with_name(f"{summary_path.stem}.{os.getpid()}.json.tmp")
        temporary_summary.write_text(json.dumps(summary, separators=(",", ":")) + "\n")
        temporary_summary.replace(summary_path)
    return index, blob, summary


def reclaim_cached_blob(cache_dir: str, index: int) -> int:
    path = Path(cache_dir) / f"{index:05d}.pair1"
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return 0
    path.unlink()
    return size


def layout_text(sizes: list[int], rate_n: int) -> str:
    lines = []
    layer_offset = 0
    type_id = 192 + (rate_n - 24) // 2
    expected = 3 * 5120 * 2304 * rate_n // 128 + 6 * (5120 + 2304)
    for layer in range(LAYERS):
        current = sizes[layer * EXPERTS:(layer + 1) * EXPERTS]
        if any(size != expected for size in current):
            raise ValueError("a uniform PAIR1 pack has a variable expert size")
        lines.append(f"{layer} {type_id} {type_id} {layer_offset} {expected} {type_id}")
        for expert, size in enumerate(current):
            lines.append(f"e {layer} {expert} {type_id} {type_id} {type_id} {size}")
        layer_offset += sum(current)
    header = f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert {EXPERTS}, total {sum(sizes)})\n"
    return header + "\n".join(lines) + "\n"


def partial_expert_count(path: Path, blob_bytes: int, total: int) -> int:
    prefix = 2 << 20
    if path.stat().st_size < prefix:
        raise ValueError("staged pack is shorter than the alignment prefix")
    return min((path.stat().st_size - prefix) // blob_bytes, total)


def read_resumed_expert(path: Path, cache: Path, index: int, blob_bytes: int, rate_n: int) -> tuple[bytes, dict]:
    summary = json.loads((cache / f"{index:05d}.json").read_text())
    if summary["bytes"] != blob_bytes or summary["roles"][0]["rate_n"] != rate_n:
        raise ValueError(f"cached expert {index} does not match the resume rate")
    with path.open("rb") as f:
        f.seek((2 << 20) + index * blob_bytes)
        blob = f.read(blob_bytes)
    if len(blob) != blob_bytes:
        raise IOError(f"staged expert {index} is truncated")
    if hashlib.sha256(blob).hexdigest() != summary["sha256"]:
        raise IOError(f"staged expert {index} has a SHA-256 mismatch")
    return blob, summary


def build(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    base = args.base.resolve()
    rate_n = round(args.target * 16)
    if rate_n % 2 or not 24 <= rate_n <= 64 or abs(args.target * 16 - rate_n) > 1e-8:
        raise ValueError("PAIR1 target must be a multiple of 0.125 in 1.5..4.0")
    mf = ModelFile(str(base))
    if json.loads(mf.read("meta")).get("arch") != "deepseek41":
        raise ValueError("the base is not a DeepSeek-V4.1 pack")
    source, expert_offset, expert_bytes = mf.at("experts")
    if expert_bytes != LAYERS * EXPERTS * EXPERT_BYTES:
        raise ValueError("unexpected native expert section size")
    meta = json.loads(mf.read("meta"))
    sizes: list[int | None] = [None] * (LAYERS * EXPERTS)
    summaries: list[dict | None] = [None] * (LAYERS * EXPERTS)
    stats = {
        "format": "PAIR1 H128 weight-RMS identity-Hessian trellis",
        "target_bpw": args.target, "rate_n": rate_n,
        "activation_calibration": False, "routing_calibration": False, "hessian": "identity",
        "uniform_expert_rule": True, "engram": "copied byte-for-byte",
        "base": base.name, "workers": args.workers, "encode_backend": args.backend,
        "reclaim_cache": bool(args.reclaim_cache),
    }
    reclaimed_cache_bytes = 0
    expected_blob_bytes = 3 * 5120 * 2304 * rate_n // 128 + 6 * (5120 + 2304)
    resume_count = partial_expert_count(args.resume, expected_blob_bytes, LAYERS * EXPERTS) if args.resume else 0
    stats["resumed_experts"] = resume_count

    def chunks():
        nonlocal reclaimed_cache_bytes
        completed = 0
        for index in range(resume_count):
            blob, summary = read_resumed_expert(args.resume, Path(args.cache_dir), index, expected_blob_bytes, rate_n)
            sizes[index] = len(blob)
            summaries[index] = summary
            completed += 1
            yield blob
            if args.reclaim_cache:
                reclaimed_cache_bytes += reclaim_cached_blob(args.cache_dir, index)
        if resume_count:
            print(f"resumed {resume_count} verified experts", file=sys.stderr, flush=True)
        with mp.Pool(args.workers, initializer=init_worker, initargs=(source, expert_offset, rate_n, args.cache_dir, args.backend)) as pool:
            for index, blob, summary in bounded_imap(pool, encode_index, range(resume_count, LAYERS * EXPERTS), args.depth):
                sizes[index] = len(blob)
                summaries[index] = summary
                completed += 1
                if completed % args.progress == 0 or completed == len(sizes):
                    print(f"encoded {completed}/{len(sizes)} experts in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
                yield blob
                if args.reclaim_cache:
                    reclaimed_cache_bytes += reclaim_cached_blob(args.cache_dir, index)

    if args.out.exists() and not args.force:
        raise FileExistsError(f"{args.out} exists (use --force to replace it)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial, writer = S.stage_pack(args.out)
    ok = False
    try:
        written = writer.add_chunks("experts", chunks())
        final_sizes = [int(x) for x in sizes]
        writer.add_bytes("experts.layout", layout_text(final_sizes, rate_n).encode())
        if written != sum(final_sizes):
            raise IOError("expert stream size mismatch")
        for name in mf.sections:
            if name in ("experts", "experts.layout", "meta"):
                continue
            path, offset, size = mf.at(name)
            if size >= 100 << 20:
                print(f"copying {name} ({size / 2**30:.2f} GiB)", file=sys.stderr, flush=True)
            writer.add_file(name, path, offset, size)
            if writer.entries[-1][3] != mf.sections[name][2]:
                raise IOError(f"copied section {name} does not match the source SHA-256")
        total_weights = LAYERS * EXPERTS * EXPERT_WEIGHTS
        stats.update({
            "experts_bytes": written, "experts_gib": written / 2**30,
            "actual_bpw": 8 * written / total_weights,
            "mean_relative_mse": sum(s["relative_mse"] for s in summaries) / len(summaries),
            "min_relative_mse": min(s["relative_mse"] for s in summaries),
            "max_relative_mse": max(s["relative_mse"] for s in summaries),
            "mean_cosine": sum(s["cosine"] for s in summaries) / len(summaries),
            "min_cosine": min(s["cosine"] for s in summaries),
            "max_cosine": max(s["cosine"] for s in summaries),
        })
        active_other = sum(size for name, (_, size, _) in mf.sections.items()
                           if name not in ("experts", "experts.layout", "engram", "meta"))
        stats["active_model_bytes"] = written + active_other
        stats["disk_engram_bytes"] = mf.sections["engram"][1]
        new_meta = dict(meta)
        if args.name:
            new_meta["name"] = args.name
        new_meta["stq_datafree"] = stats
        writer.add_bytes("meta", json.dumps(new_meta, indent=2).encode())
        writer.close()
        ok = True
    finally:
        if not ok:
            try:
                writer.f.close()
            except OSError:
                pass
            print(f"staging preserved at {partial}", file=sys.stderr, flush=True)
    S.publish_pack(partial, args.out, force=args.force)
    stats.update({"output": str(args.out), "file_bytes": args.out.stat().st_size,
                  "elapsed_seconds": time.monotonic() - started, "reclaimed_cache_bytes": reclaimed_cache_bytes})
    if args.verify:
        packed = ModelFile(str(args.out))
        for name in packed.names():
            if not packed.verify(name):
                raise IOError(f"section hash verification failed: {name}")
        stats["section_hashes_verified"] = True
    if args.resume and args.resume != partial:
        args.resume.unlink()
    if args.stats:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.stats.with_suffix(args.stats.suffix + ".tmp")
        temporary.write_text(json.dumps({"summary": stats, "experts": summaries}, separators=(",", ":")) + "\n")
        temporary.replace(args.stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a DeepSeek pack with uniform weight-only RMS/Hadamard PAIR1 experts")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--cache-dir")
    parser.add_argument("--resume", type=Path, help="verified staging file from an interrupted build")
    parser.add_argument("--reclaim-cache", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--progress", type=int, default=16)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or args.depth <= 0 or args.progress <= 0:
        parser.error("invalid worker count, depth, or progress")
    if args.reclaim_cache and not args.cache_dir:
        parser.error("--reclaim-cache requires --cache-dir")
    if args.resume and not args.cache_dir:
        parser.error("--resume requires --cache-dir for expert SHA-256 verification")
    print(json.dumps(build(args), indent=2))


if __name__ == "__main__":
    main()
