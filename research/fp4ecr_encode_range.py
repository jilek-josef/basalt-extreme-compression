#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from fp4ecr_pack import bounded_imap, encode_index, init_worker
from fp4_entropy import EXPERT_BYTES, EXPERTS, LAYERS, downloaded_prefix, model_header


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode a range of native experts into an atomic reusable cache")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=LAYERS * EXPERTS)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--depth", type=int, default=32)
    args = parser.parse_args()
    path = args.model.resolve()
    section = model_header(path)["sections"]["experts"]
    source_bytes = downloaded_prefix(path)
    available = max(0, (source_bytes - section["offset"]) // EXPERT_BYTES)
    stop = min(args.stop, available)
    if args.start < 0 or stop <= args.start:
        parser.error(f"range {args.start}..{stop} is empty; {available} experts are complete")
    started = time.monotonic()
    completed = 0
    total_bytes = 0
    with mp.Pool(args.workers, initializer=init_worker, initargs=(str(path), section["offset"], args.target, args.cache_dir)) as pool:
        for index, blob, summary in bounded_imap(pool, encode_index, range(args.start, stop), args.depth):
            completed += 1
            total_bytes += len(blob)
            if completed % 16 == 0 or completed == stop - args.start:
                print(f"cached {completed}/{stop - args.start} experts, last index {index}, {time.monotonic() - started:.1f}s", flush=True)
    print(json.dumps({"experts": completed, "bytes": total_bytes, "cache_dir": args.cache_dir, "target": args.target}, indent=2))


if __name__ == "__main__":
    main()
