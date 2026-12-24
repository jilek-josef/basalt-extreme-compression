#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools"))
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
import model_sections as S  # noqa: E402
from checkpoint import bounded_imap  # noqa: E402
from fp4_expert import encode_expert  # noqa: E402
from fp4_entropy import EXPERT_BYTES, EXPERT_WEIGHTS, EXPERTS, LAYERS  # noqa: E402
from model_file import ModelFile  # noqa: E402

_SOURCE = ""
_OFFSET = 0
_TARGET = 0.0
_CACHE = None
_FINAL = None


def init_worker(source: str, offset: int, target: float, cache: str | None = None, final: str | None = None) -> None:
    global _SOURCE, _OFFSET, _TARGET, _CACHE, _FINAL
    _SOURCE = source
    _OFFSET = offset
    _TARGET = target
    _CACHE = Path(cache) if cache else None
    _FINAL = final
    if _CACHE:
        _CACHE.mkdir(parents=True, exist_ok=True)


def encode_index(index: int) -> tuple[int, bytes, dict]:
    cache_path = _CACHE / f"{index:05d}.fp4ecx" if _CACHE else None
    summary_path = _CACHE / f"{index:05d}.json" if _CACHE else None
    if cache_path and cache_path.exists() and summary_path.exists():
        blob = cache_path.read_bytes()
        summary = json.loads(summary_path.read_text())
        import hashlib
        if hashlib.sha256(blob).hexdigest() != summary["sha256"]:
            raise IOError(f"cached expert {index} has a SHA-256 mismatch")
        return index, blob, summary
    source = _FINAL if _FINAL and Path(_FINAL).exists() else _SOURCE
    with open(source, "rb", buffering=0) as f:
        f.seek(_OFFSET + index * EXPERT_BYTES)
        raw = np.frombuffer(f.read(EXPERT_BYTES), dtype=np.uint8)
    if raw.size != EXPERT_BYTES:
        raise IOError(f"expert {index}: short read")
    blob, info = encode_expert(raw, _TARGET, False)
    layer, expert = divmod(index, EXPERTS)
    summary = {
        "layer": layer,
        "expert": expert,
        "bytes": len(blob),
        "bpw": info["actual_bpw"],
        "relative_mse": info["weight_average_relative_mse"],
        "cosine": info["weight_average_cosine"],
        "roles": [
            {"role": r["role"], "bpw": r["actual_bpw"], "relative_mse": r["relative_mse"], "cosine": r["cosine"]}
            for r in info["roles"]
        ],
    }
    if cache_path:
        import hashlib
        summary["sha256"] = hashlib.sha256(blob).hexdigest()
        temporary_blob = cache_path.with_suffix(".tmp")
        temporary_blob.write_bytes(blob)
        temporary_blob.replace(cache_path)
        temporary_summary = summary_path.with_suffix(".tmp")
        temporary_summary.write_text(json.dumps(summary, separators=(",", ":")) + "\n")
        temporary_summary.replace(summary_path)
    return index, blob, summary


def reclaim_cached_blob(cache_dir: str, index: int) -> int:
    path = Path(cache_dir) / f"{index:05d}.fp4ecx"
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return 0
    path.unlink()
    return size


def layout_text(sizes: list[int]) -> str:
    lines = []
    total = sum(sizes)
    layer_offset = 0
    for layer in range(LAYERS):
        current = sizes[layer * EXPERTS:(layer + 1) * EXPERTS]
        widest = max(current)
        lines.append(f"{layer} 216 216 {layer_offset} {widest} 216")
        for expert, size in enumerate(current):
            lines.append(f"e {layer} {expert} 216 216 216 {size}")
        layer_offset += sum(current)
    header = f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert {EXPERTS}, total {total})\n"
    return header + "\n".join(lines) + "\n"


def build(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    base = args.base.resolve()
    mf = ModelFile(str(base))
    meta = json.loads(mf.read("meta"))
    if meta.get("arch") != "deepseek41":
        raise ValueError("the base is not a DeepSeek-V4.1 pack")
    source, expert_offset, expert_bytes = mf.at("experts")
    expected = LAYERS * EXPERTS * EXPERT_BYTES
    if expert_bytes != expected:
        raise ValueError(f"native expert section has {expert_bytes} bytes, expected {expected}")
    sizes: list[int | None] = [None] * (LAYERS * EXPERTS)
    summaries: list[dict | None] = [None] * (LAYERS * EXPERTS)
    stats = {
        "format": "FP4ECR2 scale-conditional scalar rANS",
        "target_bpw": args.target,
        "activation_calibration": False,
        "routing_calibration": False,
        "engram": "copied byte-for-byte",
        "base": base.name,
        "workers": args.workers,
        "reclaim_cache": bool(args.reclaim_cache),
    }

    reclaimed_cache_bytes = 0

    def chunks():
        nonlocal reclaimed_cache_bytes
        completed = 0
        with mp.Pool(args.workers, initializer=init_worker, initargs=(source, expert_offset, args.target, args.cache_dir)) as pool:
            for index, blob, summary in bounded_imap(pool, encode_index, range(LAYERS * EXPERTS), args.depth):
                sizes[index] = len(blob)
                summaries[index] = summary
                completed += 1
                if completed % args.progress == 0 or completed == len(sizes):
                    elapsed = time.monotonic() - started
                    print(f"encoded {completed}/{len(sizes)} experts in {elapsed:.1f}s", file=sys.stderr, flush=True)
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
        writer.add_bytes("experts.layout", layout_text(final_sizes).encode())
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
        new_meta = dict(meta)
        if args.name:
            new_meta["name"] = args.name
        total_weights = LAYERS * EXPERTS * EXPERT_WEIGHTS
        stats.update({
            "experts_bytes": written,
            "experts_gib": written / 2**30,
            "actual_bpw": 8 * written / total_weights,
            "mean_relative_mse": sum(s["relative_mse"] for s in summaries) / len(summaries),
            "min_relative_mse": min(s["relative_mse"] for s in summaries),
            "max_relative_mse": max(s["relative_mse"] for s in summaries),
            "mean_cosine": sum(s["cosine"] for s in summaries) / len(summaries),
            "min_cosine": min(s["cosine"] for s in summaries),
            "max_cosine": max(s["cosine"] for s in summaries),
        })
        active_other = sum(
            size for name, (_, size, _) in mf.sections.items()
            if name not in ("experts", "experts.layout", "engram", "meta")
        )
        stats["active_model_bytes"] = written + active_other
        stats["disk_engram_bytes"] = mf.sections["engram"][1] if "engram" in mf.sections else 0
        new_meta["fp4ecr"] = stats
        writer.add_bytes("meta", json.dumps(new_meta, indent=2).encode())
        writer.close()
        ok = True
    finally:
        if not ok:
            try:
                writer.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, args.out, force=args.force)
    stats["output"] = str(args.out)
    stats["file_bytes"] = args.out.stat().st_size
    stats["elapsed_seconds"] = time.monotonic() - started
    stats["reclaimed_cache_bytes"] = reclaimed_cache_bytes
    if args.verify:
        packed = ModelFile(str(args.out))
        for name in packed.names():
            if not packed.verify(name):
                raise IOError(f"section hash verification failed: {name}")
        stats["section_hashes_verified"] = True
    if args.stats:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.stats.with_suffix(args.stats.suffix + ".tmp")
        temporary.write_text(json.dumps({"summary": stats, "experts": summaries}, separators=(",", ":")) + "\n")
        temporary.replace(args.stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a native DeepSeek Basalt pack to row-parallel FP4ECR")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--cache-dir")
    parser.add_argument("--reclaim-cache", action="store_true",
                        help="unlink each cached expert blob after its bytes are written; keep its statistics")
    parser.add_argument("--name")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--progress", type=int, default=16)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or args.depth <= 0 or args.progress <= 0 or not 0 < args.target < 4.25:
        parser.error("invalid worker count, depth, progress, or target")
    if args.reclaim_cache and not args.cache_dir:
        parser.error("--reclaim-cache requires --cache-dir")
    stats = build(args)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
