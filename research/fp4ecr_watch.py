#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from fp4ecr_pack import bounded_imap, encode_index, init_worker
from fp4_entropy import EXPERT_BYTES, EXPERTS, LAYERS, downloaded_prefix, model_header


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a downloading native pack and encode every newly contiguous expert")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--final-model", type=Path, required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--poll", type=int, default=30)
    args = parser.parse_args()
    partial = args.model.resolve()
    final = args.final_model.resolve()
    section = model_header(partial)["sections"]["experts"]
    total = LAYERS * EXPERTS
    next_index = args.start
    started = time.monotonic()
    while next_index < total:
        source = final if final.exists() else partial
        available = total if source == final else max(0, (downloaded_prefix(source) - section["offset"]) // EXPERT_BYTES)
        if available <= next_index:
            time.sleep(args.poll)
            continue
        stop = available
        print(f"encoding experts {next_index}..{stop - 1} at {args.target} bits", flush=True)
        with mp.Pool(args.workers, initializer=init_worker,
                     initargs=(str(source), section["offset"], args.target, args.cache_dir, str(final))) as pool:
            for index, blob, summary in bounded_imap(pool, encode_index, range(next_index, stop), args.depth):
                next_index = index + 1
                if next_index % 64 == 0 or next_index == stop:
                    print(f"cached through {next_index - 1}; elapsed {time.monotonic() - started:.1f}s", flush=True)
    print(f"all {total} experts cached at {args.target} bits", flush=True)


if __name__ == "__main__":
    main()
