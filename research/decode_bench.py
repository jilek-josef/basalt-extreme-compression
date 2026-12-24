#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from kld_eval import VOCAB, memory_snapshot, read_placement


def validate_token_ids(text: str) -> str:
    values = [int(value) for value in text.replace(",", " ").split()]
    if not values:
        raise ValueError("empty token fixture")
    if any(value < 0 or value >= VOCAB for value in values):
        raise ValueError(f"token id outside the model's vocabulary (0..{VOCAB - 1})")
    return text.strip()


def parse_bdone(line: str) -> dict:
    fields = line.split()
    if len(fields) < 12 or fields[0] != "BDONE":
        raise ValueError(f"invalid BDONE line: {line}")
    generated = int(fields[2])
    decode_ms = float(fields[4])
    windows = int(fields[7])
    return {
        "generated": generated,
        "finish": fields[3],
        "decode_ms": decode_ms,
        "accepted": int(fields[5]),
        "offered": int(fields[6]),
        "windows": windows,
        "hits": int(fields[8]),
        "lookups": int(fields[9]),
        "offloaded": int(fields[10]),
        "file_lookups": int(fields[11]),
        "decode_tokens_per_second": 1000.0 * generated / decode_ms,
        "milliseconds_per_window": decode_ms / windows,
    }


def decode_request(engine: subprocess.Popen, max_new: int, ids: str) -> tuple[dict, float | None]:
    engine.stdin.write(f"BGEN 0 {max_new} temp=0 {ids}\n")
    engine.stdin.flush()
    prompt_ms = None
    result = None
    for line in engine.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line.strip())
        if line.startswith("PP "):
            prompt_ms = float(line.split()[3])
        if line.startswith("BDONE "):
            result = parse_bdone(line)
            break
    if result is None:
        raise RuntimeError("engine exited before BDONE")
    return result, prompt_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure one fixed decode request through Basalt's serving loop")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens-file", type=Path, default=Path("basalt/data/bench/deepseek41/conv.ids"))
    parser.add_argument("--engine", type=Path, default=Path("basalt/bin/basalt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--spec", type=int, default=8)
    parser.add_argument("--ram-reserve-mib", type=int, default=20480)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--warm-repeat", action="store_true")
    args = parser.parse_args()
    ids = validate_token_ids(args.tokens_file.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = (args.out.parent / "engine.log").open("w")
    command = [
        str(args.engine), "--serve", "--model", str(args.model), "--gpu", args.gpu,
        "--max-context", "1024", "--prompt-cache", "0", "--checkpoint-pool-mib", "0",
        "--spec", str(args.spec), "--kv", "fp16", "--ple-io", "direct",
        "--ram-reserve-mib", str(args.ram_reserve_mib),
        "--draft-log", str(args.out.parent / "draft.log"),
    ]
    started = time.monotonic()
    engine = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    try:
        for line in engine.stdout:
            if line.startswith("READY"):
                break
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
        else:
            raise RuntimeError(f"engine exited before READY; see {log.name}")
        load_seconds = time.monotonic() - started
        snapshot = memory_snapshot(engine.pid, Path(log.name))
        result, prompt_ms = decode_request(engine, args.max_new, ids)
        after_decode = memory_snapshot(engine.pid, Path(log.name))
        power = subprocess.check_output([
            "nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits", "--id", args.gpu
        ], text=True).strip()
        result.update({
            "model": str(args.model), "max_new": args.max_new, "spec": args.spec,
            "prompt_ms": prompt_ms, "load_seconds": load_seconds, "memory": snapshot,
            "memory_after_decode": after_decode,
            "power_limit_watts": float(power), "tokens_file": str(args.tokens_file),
        })
        if args.warm_repeat:
            result["warm_repeat"], result["warm_repeat_prompt_ms"] = decode_request(engine, args.max_new, ids)
            result["memory_after_warm_repeat"] = memory_snapshot(engine.pid, Path(log.name))
        engine.stdin.write("QUIT\n")
        engine.stdin.flush()
        engine.wait(timeout=60)
    finally:
        if engine.poll() is None:
            engine.kill()
        log.close()
    result["placement"] = read_placement(log.name)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
