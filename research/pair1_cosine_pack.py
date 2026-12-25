#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools"))
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
from checkpoint import bounded_imap
from model_file import ENTRY, HEADER, HEADER_BYTES, ModelFile

from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
import datafree_proxy_ablation as downstream_module
from datafree_proxy_ablation import downstream_refinement
from fp4_entropy import EXPERTS, LAYERS, ROLES, model_header
from sparse_residual_v2_native import inverse_regularize as native_inverse_regularize
from pair1_cosine_gpu import select_normalized_cuda
from pair1_cosine_objective import select_normalized_tiles
from sparse_residual_v2_fullpin_cuda import encode_natural as full_cuda_encode
from sparse_residual_v2_native import pack_states
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder, pair_major_tiles

RATE_N = 28
EXPERT_COUNT = LAYERS * EXPERTS
BLOB_BYTES = 3 * 5120 * 2304 * RATE_N // 128 + 6 * (5120 + 2304)
SCALE_BYTES = 6 * (5120 + 2304)
_BASE = None
_BASE_OFFSET = 0
_CACHE = None
_BASELINE = None
_BASELINE_OFFSET = 0
_COSINE_WEIGHT = 1.0
_SHORT_ENCODER = None
_PAIR_TABLE = None
_PERMUTATION = None
_FULL_EXECUTOR = None
_SHORT_EXECUTOR = None
_PREFETCH_EXECUTOR = None
_PREFETCH = None
_OVERLAP = False
_STRIDE = 1
_LIMIT = EXPERT_COUNT
_GPU_SCORE = False
_DOWNSTREAM_PROXY = False
_DOWNSTREAM_WORKERS = 8


def init_worker(base: str, base_offset: int, cache: str, baseline: str, baseline_offset: int,
                cosine_weight: float, overlap: bool = False, stride: int = 1, limit: int = EXPERT_COUNT,
                gpu_score: bool = False, downstream_proxy: bool = False, downstream_workers: int = 8) -> None:
    global _BASE, _BASE_OFFSET, _CACHE, _BASELINE, _BASELINE_OFFSET, _COSINE_WEIGHT, _SHORT_ENCODER
    global _PAIR_TABLE, _PERMUTATION, _FULL_EXECUTOR, _SHORT_EXECUTOR, _PREFETCH_EXECUTOR, _PREFETCH, _OVERLAP
    global _STRIDE, _LIMIT, _GPU_SCORE, _DOWNSTREAM_PROXY, _DOWNSTREAM_WORKERS
    _BASE = Path(base)
    _BASE_OFFSET = base_offset
    _CACHE = Path(cache)
    _BASELINE = Path(baseline)
    _BASELINE_OFFSET = baseline_offset
    _COSINE_WEIGHT = cosine_weight
    _SHORT_ENCODER = TileEncoder(1, "cuda")
    _PAIR_TABLE = pair_decode(np.arange(65536, dtype=np.uint16), RATE_N).view("<f2").astype(np.float32)
    _PERMUTATION = tensor_core_perm()
    for executor in (_FULL_EXECUTOR, _SHORT_EXECUTOR, _PREFETCH_EXECUTOR):
        if executor is not None:
            executor.shutdown(wait=True)
    _FULL_EXECUTOR = ThreadPoolExecutor(max_workers=1) if overlap else None
    _SHORT_EXECUTOR = ThreadPoolExecutor(max_workers=1) if overlap else None
    _PREFETCH_EXECUTOR = ThreadPoolExecutor(max_workers=1) if overlap else None
    _PREFETCH = None
    _OVERLAP = overlap
    _STRIDE = stride
    _LIMIT = limit
    _GPU_SCORE = gpu_score
    _DOWNSTREAM_PROXY = downstream_proxy
    _DOWNSTREAM_WORKERS = downstream_workers
    downstream_module.inverse_regularize = (lambda inner, suh, svh: native_inverse_regularize(inner, suh, svh, 16)) \
        if downstream_proxy else inverse_regularize


def decode_cached(states: np.ndarray) -> np.ndarray:
    restored = np.empty((len(states), 256), dtype=np.float32)
    restored[:, _PERMUTATION] = _PAIR_TABLE[states].reshape(len(states), 256)
    return restored


def select_downstream_proxy(role: dict, full: np.ndarray, short: np.ndarray,
                            full_tiles: np.ndarray, short_tiles: np.ndarray,
                            down_original: np.ndarray) -> dict:
    started = time.monotonic()
    selection = np.zeros(len(short), dtype=np.int64)
    chosen = downstream_refinement(role, selection, short, short_tiles, full[None], short[None],
                                   full_tiles[None], short_tiles[None], down_original,
                                   block_workers=_DOWNSTREAM_WORKERS, guard_original_mse=False, cache_workers=4)
    rows, cols = role["original"].shape
    baseline_public = native_inverse_regularize(untile(short_tiles, rows, cols), role["suh"], role["svh"], 16)
    baseline = reconstruction_metrics(role["original"], baseline_public)
    metrics = reconstruction_metrics(role["original"], chosen["public"])
    chosen.update({
        "baseline_relative_mse": baseline["relative_mse"],
        "baseline_cosine": baseline["cosine"],
        "relative_mse": metrics["relative_mse"],
        "cosine": metrics["cosine"],
        "baseline_normalized_objective": 0.0,
        "normalized_objective": 0.0,
        "changed_tiles": int(np.count_nonzero(np.any(chosen["states"] != short, axis=1))),
        "original_mse_guard_would_reject": baseline["relative_mse"] <= metrics["relative_mse"],
        "selection_seconds": time.monotonic() - started,
    })
    return chosen


def full_search(role: dict) -> tuple[np.ndarray, float]:
    started = time.monotonic()
    states = full_cuda_encode(role["tiles"], RATE_N, 64, 1)
    return states, time.monotonic() - started


def short_search(role: dict) -> tuple[np.ndarray, float]:
    started = time.monotonic()
    packed, _ = _SHORT_ENCODER.encode(role["tiles"], RATE_N, reconstruct=False)
    return packed, time.monotonic() - started


def prepare_search(index: int):
    roles = load_expert(_BASE, _BASE_OFFSET, _CACHE, index, RATE_N, True)
    full_futures = [_FULL_EXECUTOR.submit(full_search, role) for role in roles]
    short_futures = [_SHORT_EXECUTOR.submit(short_search, role) for role in roles]
    return roles, full_futures, short_futures


def encode_index(index: int) -> tuple[int, bytes, dict]:
    global _PREFETCH
    started = time.monotonic()
    load_started = time.monotonic()
    if _OVERLAP and _PREFETCH is not None and _PREFETCH[0] == index:
        roles, full_futures, short_futures = _PREFETCH[1].result()
    else:
        roles = load_expert(_BASE, _BASE_OFFSET, _CACHE, index, RATE_N, True)
        if _OVERLAP:
            full_futures = [_FULL_EXECUTOR.submit(full_search, role) for role in roles]
            short_futures = [_SHORT_EXECUTOR.submit(short_search, role) for role in roles]
    if _OVERLAP and index + _STRIDE < _LIMIT:
        _PREFETCH = (index + _STRIDE, _PREFETCH_EXECUTOR.submit(prepare_search, index + _STRIDE))
    load_seconds = time.monotonic() - load_started
    read_started = time.monotonic()
    with _BASELINE.open("rb", buffering=0) as f:
        f.seek(_BASELINE_OFFSET + index * BLOB_BYTES)
        baseline_blob = f.read(BLOB_BYTES)
    baseline_read_seconds = time.monotonic() - read_started
    if len(baseline_blob) != BLOB_BYTES:
        raise IOError(f"baseline expert {index} is truncated")
    payloads = []
    records = []
    expert_sse = baseline_sse = energy = 0.0
    baseline_trellis_position = 0
    for role_index, role in enumerate(roles):
        rows, cols = ROLES[role_index][1:]
        if role["original"].shape != (cols, rows):
            raise ValueError("public matrix geometry does not match the native role")
        role_started = time.monotonic()
        if _OVERLAP:
            full, full_seconds = full_futures[role_index].result()
            short_packed, short_seconds = short_futures[role_index].result()
        else:
            full = full_cuda_encode(role["tiles"], RATE_N, 64, 1)
            full_seconds = time.monotonic() - role_started
            short_started = time.monotonic()
            short_packed, _ = _SHORT_ENCODER.encode(role["tiles"], RATE_N, reconstruct=False)
            short_seconds = time.monotonic() - short_started
        short = tile_codewords(short_packed, RATE_N)
        expected_baseline = pair_major_tiles(short_packed, rows, cols).tobytes()
        role_bytes = rows * cols * RATE_N // 128
        if baseline_blob[baseline_trellis_position:baseline_trellis_position + role_bytes] != expected_baseline:
            raise ValueError(f"baseline state mismatch for expert {index}, role {role['role']}")
        scale_start = BLOB_BYTES - SCALE_BYTES + role_index * 2 * (rows + cols)
        expected_scales = role["suh"].astype("<f2").tobytes() + role["svh"].astype("<f2").tobytes()
        if baseline_blob[scale_start:scale_start + len(expected_scales)] != expected_scales:
            raise ValueError(f"baseline scale mismatch for expert {index}, role {role['role']}")
        if _DOWNSTREAM_PROXY:
            decode_started = time.monotonic()
            full_tiles = decode_cached(full)
            short_tiles = decode_cached(short)
            decode_seconds = time.monotonic() - decode_started
            selected = select_downstream_proxy(role, full, short, full_tiles, short_tiles, roles[2]["original"])
        elif _GPU_SCORE:
            decode_seconds = 0.0
            selected = select_normalized_cuda(role, full, short, _COSINE_WEIGHT,
                                              table=_PAIR_TABLE, permutation=_PERMUTATION)
        else:
            decode_started = time.monotonic()
            full_tiles = decode_cached(full)
            short_tiles = decode_cached(short)
            decode_seconds = time.monotonic() - decode_started
            selected = select_normalized_tiles(role, full, short, full_tiles, short_tiles, _COSINE_WEIGHT)
        pack_started = time.monotonic()
        packed = pack_states(selected["states"], RATE_N, 2)
        payloads.append(pair_major_tiles(packed, rows, cols).tobytes())
        pack_seconds = time.monotonic() - pack_started
        original = role["original"].astype(np.float64)
        role_energy = float(np.sum(original * original))
        delta = selected["public"].astype(np.float64) - original
        expert_sse += float(np.sum(delta * delta))
        baseline_sse += selected["baseline_relative_mse"] * role_energy
        energy += role_energy
        records.append({
            "role": role["role"],
            "baseline_relative_mse": selected["baseline_relative_mse"],
            "baseline_cosine": selected["baseline_cosine"],
            "relative_mse": selected["relative_mse"],
            "cosine": selected["cosine"],
            "baseline_normalized_objective": selected["baseline_normalized_objective"],
            "normalized_objective": selected["normalized_objective"],
            "changed_tiles": selected["changed_tiles"],
            "original_mse_guard_would_reject": selected.get("original_mse_guard_would_reject"),
            "selection_seconds": selected["selection_seconds"],
            "full_search_seconds": full_seconds,
            "short_search_seconds": short_seconds,
            "decode_seconds": decode_seconds,
            "pack_seconds": pack_seconds,
            "role_seconds": time.monotonic() - role_started,
        })
        baseline_trellis_position += role_bytes
    blob = b"".join(payloads) + baseline_blob[-SCALE_BYTES:]
    if len(blob) != BLOB_BYTES:
        raise AssertionError("invalid expert blob size")
    layer, expert = divmod(index, EXPERTS)
    summary = {
        "index": index,
        "layer": layer,
        "expert": expert,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "baseline_relative_mse": baseline_sse / energy,
        "relative_mse": expert_sse / energy,
        "baseline_mean_role_cosine": float(np.mean([r["baseline_cosine"] for r in records])),
        "mean_role_cosine": float(np.mean([r["cosine"] for r in records])),
        "baseline_normalized_objective": float(np.mean([r["baseline_normalized_objective"] for r in records])),
        "normalized_objective": float(np.mean([r["normalized_objective"] for r in records])),
        "changed_tiles": sum(r["changed_tiles"] for r in records),
        "original_mse_guard_would_reject": (any(bool(r["original_mse_guard_would_reject"]) for r in records)
                                             if _DOWNSTREAM_PROXY else None),
        "load_seconds": load_seconds,
        "baseline_read_seconds": baseline_read_seconds,
        "elapsed_seconds": time.monotonic() - started,
        "roles": records,
    }
    return index, blob, summary


def worker_main(connection, base: str, base_offset: int, cache: str, baseline: str, baseline_offset: int,
                cosine_weight: float, stride: int, limit: int, gpu_score: bool = False,
                downstream_proxy: bool = False, downstream_workers: int = 8) -> None:
    try:
        init_worker(base, base_offset, cache, baseline, baseline_offset, cosine_weight,
                    overlap=True, stride=stride, limit=limit, gpu_score=gpu_score,
                    downstream_proxy=downstream_proxy, downstream_workers=downstream_workers)
        connection.send({"type": "ready"})
        while True:
            index = connection.recv()
            if index is None:
                break
            _, blob, summary = encode_index(index)
            connection.send({"type": "result", "index": index, "blob": blob, "summary": summary})
    except (BrokenPipeError, EOFError):
        pass
    except BaseException:
        try:
            connection.send({"type": "error", "traceback": traceback.format_exc()})
        except (BrokenPipeError, EOFError):
            pass


def overlapped_results(context, base: Path, base_offset: int, cache: Path, baseline: Path,
                       baseline_offset: int, cosine_weight: float, workers: int, start: int, stop: int,
                       gpu_score: bool = False, downstream_proxy: bool = False, downstream_workers: int = 8):
    processes = []
    connections = []
    pending = {}
    active = set()
    next_result = start
    try:
        for slot in range(workers):
            parent, child = context.Pipe(duplex=True)
            process = context.Process(target=worker_main,
                                      args=(child, str(base), base_offset, str(cache), str(baseline),
                                            baseline_offset, cosine_weight, workers, stop, gpu_score,
                                            downstream_proxy, downstream_workers))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        for connection in connections:
            message = connection.recv()
            if message["type"] == "error":
                raise RuntimeError(message["traceback"])
        for slot, connection in enumerate(connections):
            index = start + slot
            if index < stop:
                connection.send(index)
                active.add(connection)
            else:
                connection.send(None)
        while active:
            for connection in mp.connection.wait(active):
                message = connection.recv()
                if message["type"] == "error":
                    raise RuntimeError(message["traceback"])
                index = message["index"]
                pending[index] = (message["blob"], message["summary"])
                following = index + workers
                if following < stop:
                    connection.send(following)
                else:
                    connection.send(None)
                    active.remove(connection)
                while next_result in pending:
                    blob, summary = pending.pop(next_result)
                    yield next_result, blob, summary
                    next_result += 1
        if next_result != stop:
            raise RuntimeError(f"worker queue ended at expert {next_result}, expected {stop}")
    finally:
        for connection in connections:
            try:
                connection.close()
            except OSError:
                pass
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()


def threaded_results(base: Path, base_offset: int, cache: Path, baseline: Path,
                     baseline_offset: int, cosine_weight: float, workers: int, start: int, stop: int,
                     gpu_score: bool = False, downstream_proxy: bool = False, downstream_workers: int = 8):
    init_worker(str(base), base_offset, str(cache), str(baseline), baseline_offset, cosine_weight,
                overlap=False, gpu_score=gpu_score, downstream_proxy=downstream_proxy,
                downstream_workers=downstream_workers)
    pack_states(np.zeros((1, 128), dtype=np.uint16), RATE_N, 2)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}
        next_submit = start
        next_result = start
        for _ in range(min(2 * workers, stop - start)):
            pending[next_submit] = executor.submit(encode_index, next_submit)
            next_submit += 1
        while pending:
            index, blob, summary = pending.pop(next_result).result()
            yield index, blob, summary
            next_result += 1
            if next_submit < stop:
                pending[next_submit] = executor.submit(encode_index, next_submit)
                next_submit += 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(64 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_checkpoint(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n")
    temporary.replace(path)


def finalize(partial: Path, output: Path, mf: ModelFile, section_digest: bytes,
             baseline: Path, baseline_sha256: str, base: Path, cosine_weight: float,
             experts: list[dict], overlap: bool = False, cpu_threads: int = 0, gpu_score: bool = False,
             downstream_proxy: bool = False) -> dict:
    metadata = json.loads(mf.read("meta"))
    stats = {
        "format": "Fixed-n28 PAIR1 full/short normalized-tile MSE/cosine selection",
        "objective": "Per-tile normalized relative MSE + cosine_weight * (1 - cosine)",
        "cosine_weight": cosine_weight,
        "overlap": overlap,
        "cpu_threads": cpu_threads,
        "gpu_score": gpu_score,
        "rate_n": RATE_N,
        "activation_calibration": False,
        "routing_calibration": False,
        "uniform_expert_rule": True,
        "engram": "unchanged baseline bytes",
        "base": base.name,
        "baseline": baseline.name,
        "baseline_sha256": baseline_sha256,
        "mean_relative_mse": float(np.mean([e["relative_mse"] for e in experts])),
        "mean_baseline_relative_mse": float(np.mean([e["baseline_relative_mse"] for e in experts])),
        "mean_cosine": float(np.mean([e["mean_role_cosine"] for e in experts])),
        "mean_baseline_cosine": float(np.mean([e["baseline_mean_role_cosine"] for e in experts])),
        "changed_tiles": sum(e["changed_tiles"] for e in experts),
        "downstream_proxy": downstream_proxy,
    }
    if downstream_proxy:
        stats["format"] = "Fixed-n28 PAIR1 proxy-only downstream refinement with original-MSE guard diagnostics"
        stats["original_mse_guard_would_reject_roles"] = sum(
            bool(role["original_mse_guard_would_reject"]) for expert in experts for role in expert["roles"])
        stats["original_mse_guard_would_reject_experts"] = sum(
            bool(expert["original_mse_guard_would_reject"]) for expert in experts)
        stats["proxy_and_strict_identical_roles"] = sum(
            not role["original_mse_guard_would_reject"] for expert in experts for role in expert["roles"])
    metadata["name"] = output.stem
    metadata["stq_datafree"] = stats
    meta_offset, meta_size, _ = mf.sections["meta"]
    encoded = json.dumps(metadata, separators=(",", ":")).encode()
    if len(encoded) > meta_size:
        raise ValueError("updated metadata exceeds the existing section")
    encoded = encoded.ljust(meta_size, b" ")
    meta_digest = hashlib.sha256(encoded).digest()
    with partial.open("r+b", buffering=0) as f:
        f.seek(meta_offset)
        f.write(encoded)
        f.seek(0)
        header = bytearray(f.read(HEADER_BYTES))
        digests = {"experts": section_digest, "meta": meta_digest}
        for position, name in enumerate(mf.names()):
            if name not in digests:
                continue
            offset, size, _ = mf.sections[name]
            ENTRY.pack_into(header, HEADER.size + position * ENTRY.size, name.encode(), offset, size,
                            digests[name], mf.part_of[name], b"\0" * 15)
        f.seek(0)
        f.write(header)
        f.flush()
        os.fsync(f.fileno())
    packed = ModelFile(str(partial))
    if not packed.verify("experts") or not packed.verify("meta"):
        raise IOError("final section hash verification failed")
    partial.replace(output)
    stats["file_bytes"] = output.stat().st_size
    stats["file_sha256"] = sha256_file(output)
    return stats


def build(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    base = args.base.resolve()
    baseline = args.baseline.resolve()
    output = args.out.resolve()
    partial = output.with_name(output.name + ".partial")
    if baseline.parent != output.parent:
        raise ValueError("output must be beside the baseline for copy-on-write cloning")
    if output.exists():
        raise FileExistsError(f"final output already exists: {output}")
    if args.limit < 1 or args.limit > EXPERT_COUNT:
        raise ValueError("limit must be in 1..15360")
    if not 1 <= args.workers <= 8 or args.progress <= 0 or args.free_reserve_gib < 0:
        raise ValueError("invalid worker, progress, or reserve setting")
    if args.cpu_threads < 0 or args.cpu_threads > 32:
        raise ValueError("CPU threads must be in 0..32")
    if args.cpu_threads and not args.overlap:
        raise ValueError("--cpu-threads requires --overlap")
    if not np.isfinite(args.cosine_weight) or args.cosine_weight < 0:
        raise ValueError("cosine weight must be finite and nonnegative")
    if not partial.exists():
        if args.resume:
            raise FileNotFoundError("resume requires the partial pack")
        subprocess.run(["cp", "--reflink=always", str(baseline), str(partial)], check=True)
    elif not args.resume:
        raise FileExistsError("partial output exists; use --resume with its checkpoint")
    if not args.checkpoint.exists() and args.resume:
        raise FileNotFoundError("resume requires its checkpoint")
    mf = ModelFile(str(partial))
    if len(mf.parts) != 1:
        raise ValueError("the cosine experiment expects the one-file compact baseline")
    _, expert_offset, expert_bytes = mf.at("experts")
    if expert_bytes != EXPERT_COUNT * BLOB_BYTES:
        raise ValueError("baseline is not a fixed-n28 compact PAIR1 pack")
    base_offset = model_header(base)["sections"]["experts"]["offset"]
    baseline_sha256 = args.baseline_sha256 or sha256_file(baseline)
    cache = args.cache.resolve()
    previous_elapsed = 0.0
    if args.resume:
        checkpoint = json.loads(args.checkpoint.read_text())
        if (checkpoint["baseline_sha256"] != baseline_sha256 or checkpoint["cosine_weight"] != args.cosine_weight or
                checkpoint.get("downstream_proxy", False) != args.downstream_proxy):
            raise ValueError("resume configuration differs from the checkpoint")
        next_index = checkpoint["next_index"]
        experts = checkpoint["experts"]
        previous_elapsed = checkpoint.get("elapsed_seconds", 0.0)
        if len(experts) != next_index or next_index > args.limit:
            raise ValueError("checkpoint expert count or limit mismatch")
        if next_index:
            with partial.open("rb", buffering=0) as f:
                f.seek(expert_offset + (next_index - 1) * BLOB_BYTES)
                last = f.read(BLOB_BYTES)
            if hashlib.sha256(last).hexdigest() != experts[-1]["sha256"]:
                raise IOError("last checkpoint expert does not match the partial pack")
    else:
        next_index = 0
        experts = []
    digest = hashlib.sha256()
    with partial.open("rb", buffering=0) as f:
        f.seek(expert_offset)
        remaining = next_index * BLOB_BYTES
        while remaining:
            chunk = f.read(min(64 << 20, remaining))
            if not chunk:
                raise IOError("partial expert prefix is truncated")
            digest.update(chunk)
            remaining -= len(chunk)
    free_bytes = os.statvfs(output.parent).f_bavail * os.statvfs(output.parent).f_frsize
    required_bytes = (args.limit - next_index) * BLOB_BYTES + int(args.free_reserve_gib * (1 << 30))
    if free_bytes < required_bytes:
        raise RuntimeError(f"insufficient free space: {free_bytes / 2**30:.2f} GiB available, "
                           f"{required_bytes / 2**30:.2f} GiB required including reserve")
    document = {
        "status": "in_progress",
        "next_index": next_index,
        "limit": args.limit,
        "rate_n": RATE_N,
        "cosine_weight": args.cosine_weight,
        "overlap": args.overlap,
        "cpu_threads": args.cpu_threads,
        "gpu_score": args.gpu_score,
        "downstream_proxy": args.downstream_proxy,
        "baseline_sha256": baseline_sha256,
        "base": base.name,
        "baseline": baseline.name,
        "output": output.name,
        "experts": experts,
        "elapsed_seconds": previous_elapsed,
        "full_model": False,
    }
    write_checkpoint(args.checkpoint, document)
    context = mp.get_context("spawn")
    try:
        with partial.open("r+b", buffering=0) as output_file, ExitStack() as stack:
            if args.overlap:
                if args.cpu_threads:
                    results = threaded_results(base, base_offset, cache, baseline, expert_offset,
                                               args.cosine_weight, args.cpu_threads, next_index, args.limit,
                                               gpu_score=args.gpu_score, downstream_proxy=args.downstream_proxy,
                                               downstream_workers=args.downstream_workers)
                else:
                    results = overlapped_results(context, base, base_offset, cache, baseline, expert_offset,
                                                 args.cosine_weight, args.workers, next_index, args.limit,
                                                 gpu_score=args.gpu_score, downstream_proxy=args.downstream_proxy,
                                                 downstream_workers=args.downstream_workers)
                stack.callback(results.close)
            else:
                pool = stack.enter_context(context.Pool(
                    args.workers, initializer=init_worker,
                    initargs=(str(base), base_offset, str(cache), str(baseline), expert_offset, args.cosine_weight,
                              args.overlap, 1, EXPERT_COUNT, args.gpu_score, args.downstream_proxy,
                              args.downstream_workers)))
                pending = range(next_index, args.limit)
                results = bounded_imap(pool, encode_index, pending, args.workers)
            for index, blob, summary in results:
                if index != next_index or len(blob) != BLOB_BYTES or summary["sha256"] != hashlib.sha256(blob).hexdigest():
                    raise IOError("worker result ordering, size, or hash mismatch")
                free_bytes = os.statvfs(output.parent).f_bavail * os.statvfs(output.parent).f_frsize
                if free_bytes < int(args.free_reserve_gib * (1 << 30)):
                    raise RuntimeError("free-space reserve reached; the completed prefix can be resumed")
                output_file.seek(expert_offset + index * BLOB_BYTES)
                output_file.write(blob)
                digest.update(blob)
                experts.append(summary)
                next_index += 1
                if next_index % args.progress == 0 or next_index == args.limit:
                    output_file.flush()
                    document.update({"next_index": next_index, "elapsed_seconds": previous_elapsed + time.monotonic() - started})
                    write_checkpoint(args.checkpoint, document)
                    print(json.dumps({"encoded_experts": next_index, "total": args.limit,
                                      "elapsed_seconds": document["elapsed_seconds"],
                                      "seconds_per_expert": document["elapsed_seconds"] / next_index,
                                      "free_gib": free_bytes / 2**30}), flush=True)
        if next_index != args.limit:
            raise RuntimeError("worker queue ended before the requested limit")
        if next_index < EXPERT_COUNT:
            document.update({"status": "partial", "next_index": next_index,
                             "elapsed_seconds": previous_elapsed + time.monotonic() - started})
            write_checkpoint(args.checkpoint, document)
            return document
        stats = finalize(partial, output, mf, digest.digest(), baseline, baseline_sha256,
                         base, args.cosine_weight, experts, overlap=args.overlap,
                         cpu_threads=args.cpu_threads, gpu_score=args.gpu_score,
                         downstream_proxy=args.downstream_proxy)
        document.update({"status": "complete", "full_model": next_index == EXPERT_COUNT,
                         "next_index": next_index, "stats": stats,
                         "elapsed_seconds": previous_elapsed + time.monotonic() - started})
        write_checkpoint(args.checkpoint, document)
        return document
    except BaseException:
        document.update({"status": "interrupted", "next_index": next_index,
                         "elapsed_seconds": previous_elapsed + time.monotonic() - started})
        write_checkpoint(args.checkpoint, document)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-model fixed-n28 PAIR1 MSE/cosine ablation")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=cache_directory(RATE_N))
    parser.add_argument("--baseline-sha256")
    parser.add_argument("--cosine-weight", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--gpu-score", action="store_true")
    parser.add_argument("--downstream-proxy-only", dest="downstream_proxy", action="store_true")
    parser.add_argument("--downstream-workers", type=int, default=8)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--progress", type=int, default=16)
    parser.add_argument("--limit", type=int, default=EXPERT_COUNT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--free-reserve-gib", type=float, default=8.0)
    args = parser.parse_args()
    if args.downstream_proxy and args.gpu_score:
        parser.error("--downstream-proxy-only uses CPU weighted scoring and cannot be combined with --gpu-score")
    if args.downstream_workers < 1:
        parser.error("--downstream-workers must be positive")
    result = build(args)
    print(json.dumps({"status": result["status"], "next_index": result["next_index"],
                      "full_model": result["full_model"], "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
