#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def download_chunk(url: str, start: int, end: int, temporary: Path) -> tuple[int, Path]:
    temporary.parent.mkdir(parents=True, exist_ok=True)
    expected = end - start + 1
    if temporary.exists() and temporary.stat().st_size == expected:
        return start, temporary
    command = [
        "curl", "-L", "--fail", "--silent", "--show-error", "--retry", "8", "--retry-all-errors",
        "--retry-delay", "3", "--range", f"{start}-{end}", "--output", str(temporary), url,
    ]
    subprocess.run(command, check=True)
    if temporary.stat().st_size != expected:
        raise IOError(f"range {start}-{end}: got {temporary.stat().st_size} bytes, expected {expected}")
    return start, temporary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(64 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume a large HTTP file with journaled parallel ranges")
    parser.add_argument("--url", required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--final", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=64)
    args = parser.parse_args()
    if args.size <= 0 or args.workers <= 0 or args.chunk_mib <= 0:
        parser.error("size, workers and chunk size must be positive")
    target = args.file
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = target.stat().st_size if target.exists() else 0
    if prefix > args.size:
        parser.error("existing file is larger than the expected object")
    journal_path = target.with_name(target.name + ".ranges.json")
    if journal_path.exists():
        journal = json.loads(journal_path.read_text())
        if journal["url"] != args.url or journal["size"] != args.size or journal["prefix"] > prefix:
            raise ValueError("range journal does not match the current file")
        done = {int(x) for x in journal["done"]}
        prefix = journal["prefix"]
    else:
        done = set()
    chunk_bytes = args.chunk_mib << 20
    ranges = []
    start = prefix
    while start < args.size:
        end = min(args.size - 1, start + chunk_bytes - 1)
        if start not in done:
            ranges.append((start, end))
        start = end + 1
    print(f"prefix={prefix} remaining_ranges={len(ranges)} bytes={args.size}", flush=True)
    started = time.monotonic()
    temporary_dir = target.with_name(target.name + ".parts")
    temporary_dir.mkdir(parents=True, exist_ok=True)
    with target.open("r+b" if target.exists() else "w+b") as output:
        output.truncate(args.size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(download_chunk, args.url, start, end, temporary_dir / f"{start:012d}.part"): (start, end)
                for start, end in ranges
            }
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                start, temporary = future.result()
                data = temporary.read_bytes()
                output.seek(start)
                output.write(data)
                temporary.unlink()
                done.add(start)
                completed += 1
                if completed % 8 == 0 or completed == len(ranges):
                    temporary_journal = journal_path.with_suffix(".tmp")
                    temporary_journal.write_text(json.dumps({
                        "url": args.url,
                        "size": args.size,
                        "prefix": prefix,
                        "done": sorted(done),
                    }, separators=(",", ":")) + "\n")
                    temporary_journal.replace(journal_path)
                    elapsed = time.monotonic() - started
                    print(f"ranges {completed}/{len(ranges)} elapsed={elapsed:.1f}s", flush=True)
        output.flush()
        os.fsync(output.fileno())
    if len(done) != (args.size - prefix + chunk_bytes - 1) // chunk_bytes:
        raise IOError("range journal is incomplete")
    actual = sha256(target)
    if actual != args.sha256:
        raise IOError(f"SHA-256 mismatch: {actual} != {args.sha256}")
    if args.final:
        args.final.parent.mkdir(parents=True, exist_ok=True)
        if args.final.exists():
            raise FileExistsError(args.final)
        target.replace(args.final)
        journal_path.unlink(missing_ok=True)
        try:
            temporary_dir.rmdir()
        except OSError:
            pass
        print(f"published {args.final}", flush=True)
    print(f"verified {target} {actual}", flush=True)


if __name__ == "__main__":
    main()
