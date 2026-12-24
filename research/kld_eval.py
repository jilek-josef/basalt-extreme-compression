#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools"))
import model_file as MF  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402

VOCAB = 129280
RECORD_BYTES = 12 + 4 * VOCAB
ROWS_PER_CHUNK = 256


def section_table(path: Path) -> dict:
    with path.open("rb") as f:
        head = f.read(MF.HEADER_BYTES)
    magic, version, count, _, part, _, _, _ = MF.HEADER.unpack_from(head)
    if magic != MF.MAGIC or part != 0:
        raise ValueError(f"{path}: not a Basalt pack")
    out = {}
    for i in range(count):
        name, offset, size, _, pt, _ = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
        out[name.rstrip(b"\0").decode()] = (pt, offset, size)
    return out


def read_section(path: Path, name: str) -> bytes:
    with path.open("rb") as f:
        head = f.read(MF.HEADER_BYTES)
    _, _, count, _, _, _, _, _ = MF.HEADER.unpack_from(head)
    for i in range(count):
        raw_name, offset, size, _, pt, _ = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
        if raw_name.rstrip(b"\0").decode() != name:
            continue
        if pt != 0:
            raise ValueError(f"{name} is not in part 1")
        with path.open("rb") as f:
            f.seek(offset)
            data = f.read(size)
        if len(data) != size:
            raise IOError(f"{name}: short read")
        return data
    raise KeyError(name)


def pack_tokenizer(path: Path) -> Tokenizer:
    vocab = json.loads(read_section(path, "tokenizer/vocab.json"))
    merges = [line for line in read_section(path, "tokenizer/merges.txt").decode().splitlines()
              if line and not line.startswith("#")]
    types = json.loads(read_section(path, "tokenizer/token_type.json"))
    tokens = [None] * (max(vocab.values()) + 1)
    for token, index in vocab.items():
        tokens[index] = token
    for i, token in enumerate(tokens):
        if token is None:
            tokens[i] = f"[PAD{i}]"
    return Tokenizer(tokens, merges, types, pre="joyai-llm")


def make_chunks(model: Path, text: Path, count: int) -> np.ndarray:
    tokenizer = pack_tokenizer(model)
    ids = tokenizer.encode(text.read_text(encoding="utf-8"))
    required = count * 512
    if len(ids) < required:
        raise ValueError(f"{text} has only {len(ids)} tokens, needs {required}")
    chunks = np.asarray(ids[:required], dtype=np.int32).reshape(count, 512)
    chunks[:, 0] = 0
    return chunks


def read_placement(path: Path | str) -> dict:
    text = Path(path).read_text()
    homes = re.search(r"expert homes of (\d+) per layer: main card (\d+), second card (\d+), RAM (\d+), file (\d+)", text)
    if homes is None:
        raise ValueError(f"{path}: no expert-home placement")
    spill = re.search(r"warning: (\d+) experts on SSD \((\d+(?:\.\d+)?) GiB\)", text)
    copies = re.search(r"main card copies (\d+)", text)
    vram_tier = re.search(r"VRAM expert tier (?:[0-9.]+ GiB, )?(\d+) of \d+ experts per layer", text)
    return {
        "main_card_per_layer": int(homes.group(2)),
        "ram_per_layer": int(homes.group(4)),
        "file_backed_per_layer": int(homes.group(5)),
        "ssd_spill_experts": int(spill.group(1)) if spill else 0,
        "ssd_spill_gib": float(spill.group(2)) if spill else 0.0,
        "main_card_copies_per_layer": int(copies.group(1)) if copies else 0,
        "vram_tier_experts_per_layer": int(vram_tier.group(1)) if vram_tier else None,
    }


def cgroup_snapshot(pid: int, root: Path = Path("/sys/fs/cgroup")) -> dict:
    for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
        if not line.startswith("0::"):
            continue
        group = line[4:]
        directory = root / group.lstrip("/")
        maximum = directory / "memory.max"
        current = directory / "memory.current"
        if not maximum.is_file() or not current.is_file():
            return {}
        result = {
            "path": group,
            "memory_max": maximum.read_text().strip(),
            "memory_current_bytes": int(current.read_text()),
        }
        peak = directory / "memory.peak"
        if peak.is_file():
            result["memory_peak_bytes"] = int(peak.read_text())
        return result
    return {}


def memory_snapshot(pid: int, log_path: Path | None = None, cgroup_root: Path = Path("/sys/fs/cgroup")) -> dict:
    fields = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "RssAnon:", "RssFile:")):
            name, value = line.split(":", 1)
            fields[name] = int(value.strip().split()[0]) * 1024
    host = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemFree:", "MemAvailable:", "SwapFree:")):
            name, value = line.split(":", 1)
            host[name] = int(value.strip().split()[0]) * 1024
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], text=True
    )
    gpu = []
    for line in output.splitlines():
        raw_pid, raw_memory = line.rsplit(",", 1)
        gpu.append({"pid": int(raw_pid), "memory_mib": int(raw_memory.strip().split()[0])})
    result = {"pid": pid, "timestamp": time.time(), **fields, "host_memory": host,
              "gpu_processes": gpu, "cgroup": cgroup_snapshot(pid, cgroup_root)}
    if log_path is not None:
        result["expert_placement"] = read_placement(log_path)
    return result


def write_row_manifest(path: Path) -> str:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    path.with_suffix(".sha256").write_text(f"{digest}  {path}\n")
    return digest


def run_engine(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    chunks = make_chunks(args.model, args.text, args.chunks)
    rows_path = args.out / "rows.bin"
    state_path = args.out / "state.json"
    start = 0
    if state_path.exists() and not args.restart:
        state = json.loads(state_path.read_text())
        if state["model"] != str(args.model) or state["chunks"] > args.chunks:
            raise ValueError("resume state belongs to another model or a longer run")
        start = state["next_chunk"]
        expected_bytes = start * ROWS_PER_CHUNK * RECORD_BYTES
        if rows_path.stat().st_size > expected_bytes:
            with rows_path.open("r+b") as f:
                f.truncate(expected_bytes)
        elif rows_path.stat().st_size < expected_bytes:
            raise ValueError("rows.bin length does not match resume state")
    elif rows_path.exists():
        rows_path.unlink()
    log = (args.out / "engine.log").open("ab" if start else "wb")
    command = [
        str(args.engine), "--serve", "--model", str(args.model), "--gpu", args.gpu,
        "--max-context", "1024", "--prompt-cache", "0", "--ppl-out", str(rows_path),
        "--spec", "0", "--kv", "fp16", "--ple-io", "direct", *shlex.split(args.extra),
    ]
    started = time.monotonic()
    engine = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    try:
        for line in engine.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"engine exited before READY; see {log.name}")
        if args.memory_out:
            args.memory_out.parent.mkdir(parents=True, exist_ok=True)
            args.memory_out.write_text(json.dumps(memory_snapshot(engine.pid, Path(log.name)), indent=2) + "\n")
        for index in range(start, 0 if args.load_only else args.chunks):
            ids = ",".join(str(int(x)) for x in chunks[index])
            engine.stdin.write(f"GEN 1 score=255 score_top=0 ppl_t={args.ppl_t} {ids}\n")
            engine.stdin.flush()
            for line in engine.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(f"chunk {index}: {line.strip()}")
                if line.startswith("DONE"):
                    break
            else:
                raise RuntimeError(f"engine exited at chunk {index}; see {log.name}")
            expected = (index + 1) * ROWS_PER_CHUNK * RECORD_BYTES
            if rows_path.stat().st_size != expected:
                raise IOError(f"chunk {index}: rows.bin is {rows_path.stat().st_size} bytes, expected {expected}")
            temporary = state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"model": str(args.model), "chunks": args.chunks, "next_chunk": index + 1}) + "\n")
            temporary.replace(state_path)
            print(f"chunk {index + 1}/{args.chunks} in {time.monotonic() - started:.1f}s", flush=True)
        engine.stdin.write("QUIT\n")
        engine.stdin.flush()
        engine.wait(timeout=60)
    finally:
        if engine.poll() is None:
            engine.kill()
        log.close()
    digest = None if args.load_only else write_row_manifest(rows_path)
    return {"model": str(args.model), "rows": 0 if args.load_only else args.chunks * ROWS_PER_CHUNK,
            "rows_file": str(rows_path), "rows_sha256": digest}


def records(path: Path):
    with path.open("rb") as f:
        while True:
            head = f.read(12)
            if not head:
                break
            if len(head) != 12:
                raise ValueError(f"{path}: truncated record header")
            position, target = struct.unpack("<qi", head)
            lp = np.frombuffer(f.read(4 * VOCAB), dtype="<f4")
            if lp.size != VOCAB:
                raise ValueError(f"{path}: truncated logits")
            yield position, target, lp


def chunk_bootstrap(nll_base: list[float], nll_test: list[float], kld: np.ndarray, same: list[float], resamples: int = 2000) -> dict:
    groups = [np.arange(start, min(start + ROWS_PER_CHUNK, len(kld))) for start in range(0, len(kld), ROWS_PER_CHUNK)]
    if len(groups) < 2:
        return {}
    rng = np.random.default_rng(0)
    divergences, agreements, ratios = [], [], []
    delta = np.asarray(nll_test) - np.asarray(nll_base)
    for _ in range(resamples):
        selected = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        divergences.append(float(np.mean(kld[selected])))
        agreements.append(float(np.mean(np.asarray(same)[selected])))
        ratios.append(float(np.exp(np.mean(delta[selected]))))
    return {
        "chunks": len(groups), "resamples": resamples, "confidence": 0.95,
        "kld_mean": np.percentile(divergences, [2.5, 97.5]).tolist(),
        "top1_agreement": np.percentile(agreements, [2.5, 97.5]).tolist(),
        "ppl_ratio": np.percentile(ratios, [2.5, 97.5]).tolist(),
    }


def score(baseline_path: Path, test_path: Path, limit: int | None = None) -> dict:
    nll_base, nll_test, kld, same, drift, per_chunk = [], [], [], [], [], []
    count = 0
    for (position_a, target_a, base), (position_b, target_b, test) in zip(records(baseline_path), records(test_path)):
        if limit is not None and count >= limit:
            break
        if position_a != position_b or target_a != target_b:
            raise ValueError("baseline and test rows are not aligned")
        base64 = base.astype(np.float64)
        test64 = test.astype(np.float64)
        p = np.exp(base64)
        mask = base > -16.0
        divergence = float(np.sum(p[mask] * (base64[mask] - test64[mask])))
        top_base = int(np.argmax(base))
        top_test = int(np.argmax(test))
        nll_base.append(-float(base[target_a]))
        nll_test.append(-float(test[target_a]))
        kld.append(divergence)
        same.append(float(top_base == top_test))
        drift.append(abs(float(test[top_base] - base[top_base])))
        per_chunk.append((position_a, divergence))
        count += 1
    if count == 0:
        raise ValueError("no rows to score")
    baseline_rows = baseline_path.stat().st_size // RECORD_BYTES
    test_rows = test_path.stat().st_size // RECORD_BYTES
    if limit is None:
        if count != baseline_rows or count != test_rows:
            raise ValueError("baseline and test have different row counts")
    elif limit <= 0 or count != limit or count > baseline_rows or count > test_rows:
        raise ValueError("baseline and test do not have the requested row count")
    for values in (nll_base, nll_test, kld, drift):
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite values in the quality rows")
    kld_array = np.asarray(kld)
    return {
        "rows": count,
        "base_ppl": float(np.exp(np.mean(nll_base))),
        "test_ppl": float(np.exp(np.mean(nll_test))),
        "ppl_ratio": float(np.exp(np.mean(nll_test) - np.mean(nll_base))),
        "kld_mean": float(np.mean(kld_array)),
        "kld_median": float(np.median(kld_array)),
        "kld_p99": float(np.percentile(kld_array, 99)),
        "kld_max": float(np.max(kld_array)),
        "top1_agreement": float(np.mean(same)),
        "mean_abs_top_logp_delta": float(np.mean(drift)),
        "chunk_bootstrap_95": chunk_bootstrap(nll_base, nll_test, kld_array, same),
        "baseline": str(baseline_path),
        "test": str(test_path),
    }


def paired_score(baseline_path: Path, test_a_path: Path, test_b_path: Path, limit: int | None = None) -> dict:
    test_a = score(baseline_path, test_a_path, limit)
    test_b = score(baseline_path, test_b_path, limit)
    nll_a, nll_b, kld_delta, top_delta, direct_top = [], [], [], [], []
    count = 0
    for (position, target, base), (position_a, target_a, a), (position_b, target_b, b) in zip(
        records(baseline_path), records(test_a_path), records(test_b_path)
    ):
        if limit is not None and count >= limit:
            break
        if position != position_a or position != position_b or target != target_a or target != target_b:
            raise ValueError("paired rows are not aligned")
        base64 = base.astype(np.float64)
        p = np.exp(base64)
        mask = base > -16.0
        kld_a = float(np.sum(p[mask] * (base64[mask] - a[mask])))
        kld_b = float(np.sum(p[mask] * (base64[mask] - b[mask])))
        nll_a.append(-float(a[target]))
        nll_b.append(-float(b[target]))
        kld_delta.append(kld_b - kld_a)
        top_delta.append(float(np.argmax(b) == np.argmax(base)) - float(np.argmax(a) == np.argmax(base)))
        direct_top.append(float(np.argmax(a) == np.argmax(b)))
        count += 1
    if count == 0:
        raise ValueError("no rows to compare")
    return {
        "test_a": test_a,
        "test_b": test_b,
        "paired": {
            "rows": count,
            "test_b_minus_test_a": {
                "kld_mean": float(np.mean(kld_delta)),
                "top1_agreement": float(np.mean(top_delta)),
                "ppl_ratio": float(np.exp(np.mean(nll_b) - np.mean(nll_a))),
            },
            "top1_agreement_a_b": float(np.mean(direct_top)),
            "difference_chunk_bootstrap_95": chunk_bootstrap(nll_a, nll_b, np.asarray(kld_delta), top_delta),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and score full-vocabulary native references through Basalt")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--text", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--engine", type=Path, default=ROOT / "basalt" / "bin" / "basalt")
    run.add_argument("--gpu", default="0")
    run.add_argument("--chunks", type=int, default=100)
    run.add_argument("--ppl-t", type=int, default=3)
    run.add_argument("--extra", default="")
    run.add_argument("--restart", action="store_true")
    run.add_argument("--load-only", action="store_true")
    run.add_argument("--memory-out", type=Path)
    run.set_defaults(function=run_engine)
    compare = sub.add_parser("score")
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--test", type=Path, required=True)
    compare.add_argument("--out", type=Path)
    compare.add_argument("--rows", type=int)
    pair = sub.add_parser("pair")
    pair.add_argument("--baseline", type=Path, required=True)
    pair.add_argument("--test-a", type=Path, required=True)
    pair.add_argument("--test-b", type=Path, required=True)
    pair.add_argument("--out", type=Path)
    pair.add_argument("--rows", type=int)
    args = parser.parse_args()
    if args.command == "run":
        result = run_engine(args)
    elif args.command == "pair":
        result = paired_score(args.baseline, args.test_a, args.test_b, args.rows)
    else:
        result = score(args.baseline, args.test, args.rows)
    if args.command != "run" and args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
