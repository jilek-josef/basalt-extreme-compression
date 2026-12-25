#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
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

from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from sparse_residual_v2_fullcuda_native import NativeRoleEncoder
from sparse_residual_v2_pipeline_pair import GpuMonitor
from sparse_residual_v2_persistent_pipeline import RamMonitor

EXPERT_COUNT = LAYERS * EXPERTS
ROLE_NAMES = ("gate", "up", "down")
MATRIX_CAP = 3317760
LENGTH_BYTES = 4
PAYLOAD_CAP = MATRIX_CAP - LENGTH_BYTES
EXPERT_CAP = 3 * MATRIX_CAP
TYPE_ID = 224
RATE_ALPHABET = [32, 34, 36, 38, 40]
_ENCODER = None
_MODEL = None
_OFFSET = 0
_WORK_DIR = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        while chunk := f.read(64 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_checkpoint(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    temporary.replace(path)


def layout_text(sizes: list[int]) -> str:
    if len(sizes) != EXPERT_COUNT or any(size <= 0 or size > EXPERT_CAP for size in sizes):
        raise ValueError("invalid MORAX expert sizes")
    lines = []
    offset = 0
    for layer in range(LAYERS):
        current = sizes[layer * EXPERTS:(layer + 1) * EXPERTS]
        lines.append(f"{layer} {TYPE_ID} {TYPE_ID} {offset} {EXPERT_CAP} {TYPE_ID}")
        for expert, size in enumerate(current):
            lines.append(f"e {layer} {expert} {TYPE_ID} {TYPE_ID} {TYPE_ID} {size}")
        offset += sum(current)
    header = f"# experts v8: MORAX variable streams (n_expert {EXPERTS}, total {offset})\n"
    return header + "\n".join(lines) + "\n"


def init_worker(model: str, workers: int, scoring_workers: int, transform_workers: int,
                downstream_workers: int, work_dir: str) -> None:
    global _ENCODER, _MODEL, _OFFSET, _WORK_DIR
    _MODEL = Path(model)
    _OFFSET = model_header(_MODEL)["sections"]["experts"]["offset"]
    _WORK_DIR = Path(work_dir)
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _ENCODER = NativeRoleEncoder(workers, scoring_workers, transform_workers,
                                 downstream_workers=downstream_workers, morax_lean=True,
                                 target_bpw=2.25, container_reserved_bytes=LENGTH_BYTES, gpu_decode=True)


def encode_expert(index: int) -> tuple[int, bytes, dict]:
    started = time.monotonic()
    roles = load_expert(_MODEL, _OFFSET, cache_directory(28), index, 28, True)
    load_seconds = time.monotonic() - started
    payloads = []
    role_rows = []
    for role in roles:
        name = role["role"]
        stream_path = _WORK_DIR / f"{os.getpid()}-{name}.bin"
        result = _ENCODER.encode(index, name, None, None, stream_path, roles=roles)
        stream = stream_path.read_bytes()
        stream_path.unlink()
        if len(stream) > PAYLOAD_CAP or result["candidate_stream_bytes"] != len(stream) or \
                result["byte_cap"] != PAYLOAD_CAP or not result["within_baseline_bytes"] or \
                not result["states_and_scales_exact"]:
            raise ValueError(f"invalid MORAX stream for {index} {name}: bytes={len(stream)}, "
                             f"cap={result['byte_cap']}, valid={result['within_baseline_bytes']}")
        refinement = result["state_refinement"]
        selected = refinement["selected_metrics"]
        energy = selected["sse"] / selected["relative_mse"]
        role_rows.append({
            "role": name, "bytes": len(stream), "sha256": hashlib.sha256(stream).hexdigest(),
            "relative_mse": result["candidate_relative_mse"], "cosine": result["candidate_cosine"],
            "energy": energy, "selected_candidate": refinement["selected_candidate"],
            "bounded_baseline_relative_mse": refinement["bounded_baseline_metrics"]["relative_mse"],
            "elapsed_seconds": result["total_role_seconds_including_validation"],
        })
        payloads.append(stream)
    blob = b"".join(payloads)
    layer, expert = divmod(index, EXPERTS)
    return index, blob, {
        "index": index, "layer": layer, "expert": expert, "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(), "load_seconds": load_seconds,
        "elapsed_seconds": time.monotonic() - started, "roles": role_rows,
    }


def resumed_chunks(path: Path, experts: list[dict]):
    with path.open("rb", buffering=0) as f:
        f.seek(2 << 20)
        for expected in experts:
            blob = f.read(expected["bytes"])
            if len(blob) != expected["bytes"] or hashlib.sha256(blob).hexdigest() != expected["sha256"]:
                raise IOError(f"resume prefix mismatch at expert {expected['index']}")
            yield blob


def build(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    source = args.source.resolve()
    output = args.out.resolve()
    model = args.model.resolve()
    if output.exists():
        raise FileExistsError(f"final output already exists: {output}")
    mf = ModelFile(str(source))
    if len(mf.parts) != 1 or json.loads(mf.read("meta")).get("arch") != "deepseek41":
        raise ValueError("MORAX expects a one-file DeepSeek-V4.1 non-expert source pack")
    if not 1 <= args.limit <= EXPERT_COUNT or not 1 <= args.workers <= 32 or args.depth < args.workers:
        raise ValueError("invalid limit or worker settings")
    source_sha256 = args.source_sha256 or sha256_file(source)
    previous_elapsed = 0.0
    experts: list[dict] = []
    resume_count = 0
    if args.resume:
        previous = json.loads(args.checkpoint.read_text())
        if previous["output"] != output.name or previous["source_sha256"] != source_sha256 or \
                previous["payload_cap"] != PAYLOAD_CAP or previous["rate_alphabet"] != RATE_ALPHABET or \
                previous["limit"] != args.limit:
            raise ValueError("resume configuration differs from the checkpoint")
        experts = previous["experts"]
        resume_count = previous["next_index"]
        previous_elapsed = previous.get("elapsed_seconds", 0.0)
        if len(experts) != resume_count or resume_count > args.limit or not args.resume.is_file():
            raise ValueError("invalid resume checkpoint or staging file")
    sizes = [int(row["bytes"]) for row in experts]
    lengths = [int(role["bytes"]) for row in experts for role in row["roles"]]
    non_expert_bytes = sum(size for name, (_, size, _) in mf.sections.items()
                           if name not in ("experts", "experts.layout", "meta"))
    required = non_expert_bytes + EXPERT_COUNT * EXPERT_CAP + EXPERT_COUNT * 3 * LENGTH_BYTES
    required += int(args.free_reserve_gib * (1 << 30))
    if args.resume:
        required += args.resume.stat().st_size
    free_bytes = os.statvfs(output.parent).f_bavail * os.statvfs(output.parent).f_frsize
    if free_bytes < required:
        raise RuntimeError(f"insufficient free space: {free_bytes / 2**30:.2f} GiB available, "
                           f"{required / 2**30:.2f} GiB required including reserve")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial, writer = S.stage_pack(output)
    document = {
        "status": "in_progress", "output": output.name, "partial_name": partial.name,
        "next_index": resume_count, "limit": args.limit, "full_model": False,
        "source": source.name, "source_sha256": source_sha256, "base": model.name,
        "payload_cap": PAYLOAD_CAP, "total_matrix_cap": MATRIX_CAP, "rate_alphabet": RATE_ALPHABET,
        "workers": args.workers, "scoring_workers": args.scoring_workers,
        "transform_workers": args.transform_workers, "downstream_workers": args.downstream_workers,
        "experts": experts, "elapsed_seconds": previous_elapsed,
    }
    write_checkpoint(args.checkpoint, document)
    stats = {
        "format": "MORAX lean multi-start original-MSE variable-rate PAIR1",
        "container": "expert-major gate/up/down compressed streams with uint32 little-endian lengths",
        "layout_type_id": TYPE_ID, "payload_cap": PAYLOAD_CAP, "total_matrix_cap": MATRIX_CAP,
        "length_bytes_per_matrix": LENGTH_BYTES, "target_bpw": 2.25, "rate_alphabet": RATE_ALPHABET,
        "activation_calibration": False, "routing_calibration": False, "uniform_expert_rule": True,
        "engram": "copied byte-for-byte", "base": model.name, "non_expert_source": source.name,
        "source_sha256": source_sha256, "workers": args.workers,
        "scoring_workers": args.scoring_workers, "transform_workers": args.transform_workers,
        "downstream_workers": args.downstream_workers, "power_limit_watts": 400,
        "resumed_experts": resume_count,
    }
    encode_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        def chunks():
            nonlocal resume_count
            if resume_count:
                yield from resumed_chunks(args.resume, experts)
                print(f"resumed {resume_count} verified experts", file=sys.stderr, flush=True)
            if resume_count == args.limit:
                return
            encode_started = time.monotonic()
            with mp.Pool(args.workers, initializer=init_worker,
                         initargs=(str(model), args.workers, args.scoring_workers, args.transform_workers,
                                   args.downstream_workers, str(args.work_dir))) as pool:
                gpu = GpuMonitor()
                ram = RamMonitor([process.pid for process in pool._pool])
                try:
                    for index, blob, summary in bounded_imap(pool, encode_expert,
                                                             range(resume_count, args.limit), args.depth):
                        if index != resume_count:
                            raise IOError("MORAX worker result ordering mismatch")
                        yield blob
                        sizes.append(summary["bytes"])
                        lengths.extend(role["bytes"] for role in summary["roles"])
                        experts.append(summary)
                        resume_count += 1
                        if resume_count % args.progress == 0 or resume_count == args.limit:
                            writer.f.flush()
                            document.update({"next_index": resume_count,
                                             "elapsed_seconds": previous_elapsed + time.monotonic() - started})
                            write_checkpoint(args.checkpoint, document)
                            print(json.dumps({"encoded_experts": resume_count, "total": args.limit,
                                              "elapsed_seconds": document["elapsed_seconds"],
                                              "seconds_per_expert": document["elapsed_seconds"] / max(1, resume_count),
                                              "free_gib": os.statvfs(output.parent).f_bavail *
                                                          os.statvfs(output.parent).f_frsize / 2**30}), flush=True)
                finally:
                    stats["encode_gpu_monitor"] = gpu.stop()
                    stats["encode_ram_monitor"] = ram.stop()
                    stats["encode_seconds"] = time.monotonic() - encode_started
            pool.join()
        written = writer.add_chunks("experts", chunks())
        if resume_count != args.limit or written != sum(sizes):
            raise IOError("expert prefix or size mismatch")
        if args.limit < EXPERT_COUNT:
            writer.f.close()
            document.update({"status": "partial", "next_index": resume_count,
                             "elapsed_seconds": previous_elapsed + time.monotonic() - started})
            write_checkpoint(args.checkpoint, document)
            stats.update({"status": "partial", "next_index": resume_count, "partial_name": partial.name,
                          "experts_bytes": written})
            if args.stats:
                args.stats.parent.mkdir(parents=True, exist_ok=True)
                args.stats.write_text(json.dumps({"summary": stats, "experts": experts}, indent=2) + "\n")
            return stats
        writer.add_bytes("experts.layout", layout_text(sizes).encode())
        writer.add_bytes("morax.lengths", np.asarray(lengths, dtype="<u4").tobytes())
        for name in mf.sections:
            if name in ("experts", "experts.layout", "meta"):
                continue
            path, offset, size = mf.at(name)
            if size >= 100 << 20:
                print(f"copying {name} ({size / 2**30:.2f} GiB)", file=sys.stderr, flush=True)
            writer.add_file(name, path, offset, size)
            if writer.entries[-1][3] != mf.sections[name][2]:
                raise IOError(f"copied section {name} changed its SHA-256")
        role_rows = [role for row in experts for role in row["roles"]]
        energy = sum(role["energy"] for role in role_rows)
        active_other = sum(size for name, (_, size, _) in mf.sections.items()
                           if name not in ("experts", "experts.layout", "engram", "meta"))
        length_table_bytes = EXPERT_COUNT * 3 * LENGTH_BYTES
        stats.update({
            "experts_bytes": written, "experts_gib": written / 2**30,
            "length_table_bytes": length_table_bytes,
            "actual_bpw": 8 * (written + length_table_bytes) / (EXPERT_COUNT * EXPERT_WEIGHTS),
            "mean_relative_mse": sum(role["relative_mse"] * role["energy"] for role in role_rows) / energy,
            "mean_baseline_relative_mse": sum(role["bounded_baseline_relative_mse"] * role["energy"]
                                               for role in role_rows) / energy,
            "mean_cosine": float(np.mean([role["cosine"] for role in role_rows])),
            "active_model_bytes": written + length_table_bytes + active_other,
            "disk_engram_bytes": mf.sections["engram"][1],
        })
        stats["relative_mse_improvement_percent"] = 100 * (1 - stats["mean_relative_mse"] /
                                                              stats["mean_baseline_relative_mse"])
        meta = json.loads(mf.read("meta"))
        meta["name"] = args.name or output.stem
        meta["morax"] = stats
        meta["stq_datafree"] = stats
        writer.add_bytes("meta", json.dumps(meta, indent=2).encode())
        writer.close()
    except BaseException:
        document.update({"status": "interrupted", "next_index": resume_count,
                         "elapsed_seconds": previous_elapsed + time.monotonic() - started})
        write_checkpoint(args.checkpoint, document)
        try:
            writer.f.close()
        except OSError:
            pass
        print(f"staging preserved at {partial}", file=sys.stderr, flush=True)
        raise
    finally:
        encode_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        elapsed = max(stats.get("encode_seconds", 1e-9), 1e-9)
        stats["encode_effective_cpu_cores"] = (
            encode_after.ru_utime - encode_before.ru_utime + encode_after.ru_stime - encode_before.ru_stime) / elapsed
    staged = ModelFile(str(partial))
    for name in staged.names():
        if not staged.verify(name):
            raise IOError(f"section hash verification failed: {name}")
    S.publish_pack(partial, output, args.force)
    stats.update({
        "status": "complete", "full_model": True, "section_hashes_verified": True,
        "output": output.name, "file_bytes": output.stat().st_size,
        "file_sha256": sha256_file(output),
        "elapsed_seconds": previous_elapsed + time.monotonic() - started,
    })
    document.update({"status": "complete", "full_model": True, "next_index": EXPERT_COUNT,
                     "stats": stats, "elapsed_seconds": stats["elapsed_seconds"]})
    write_checkpoint(args.checkpoint, document)
    if args.stats:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps({"summary": stats, "experts": experts}, separators=(",", ":")) + "\n")
    if args.resume:
        args.resume.unlink()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a complete lean MORAX-2.25 Basalt pack")
    parser.add_argument("--source", type=Path, required=True, help="One-file pack supplying all non-expert sections")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "results" / "morax-2.25-work")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--scoring-workers", type=int, default=8)
    parser.add_argument("--transform-workers", type=int, default=4)
    parser.add_argument("--downstream-workers", type=int, default=8)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--progress", type=int, default=16)
    parser.add_argument("--limit", type=int, default=EXPERT_COUNT)
    parser.add_argument("--free-reserve-gib", type=float, default=8.0)
    parser.add_argument("--name")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.depth < args.workers or args.progress < 1 or args.free_reserve_gib < 0:
        parser.error("invalid depth, progress, or reserve")
    if args.resume and not args.checkpoint.exists():
        parser.error("--resume requires an existing checkpoint")
    print(json.dumps(build(args), indent=2))


if __name__ == "__main__":
    main()
