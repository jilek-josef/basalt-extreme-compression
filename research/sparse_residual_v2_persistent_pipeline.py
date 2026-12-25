#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import resource
import threading
import time
import traceback
from pathlib import Path

from sparse_residual_v2_pipeline_pair import GpuMonitor

ROOT = Path(__file__).resolve().parents[1]
ALL_JOBS = [(1001, "gate"), (7003, "gate"), (1001, "up"), (7003, "up"), (1001, "down"), (7003, "down"),
            (12051, "gate"), (8298, "gate"), (12051, "up"), (8298, "up"), (12051, "down"), (8298, "down")]


class RamMonitor:
    def __init__(self, pids: list[int]) -> None:
        self.pids = pids
        self.samples_kib = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self) -> None:
        while not self.stop_event.is_set():
            total = 0
            for pid in self.pids:
                try:
                    total += int(Path(f"/proc/{pid}/statm").read_text().split()[1])
                except (FileNotFoundError, ProcessLookupError):
                    pass
            self.samples_kib.append(total * os.sysconf("SC_PAGE_SIZE") // 1024)
            self.stop_event.wait(0.25)

    def stop(self) -> dict:
        self.stop_event.set()
        self.thread.join()
        return {"sample_count": len(self.samples_kib),
                "sampled_simultaneous_peak_kib": max(self.samples_kib, default=0)}


def worker_main(slot: int, connection, workers: int, scoring_workers: int, transform_workers: int, run_name: str,
                downstream: bool = False, downstream_workers: int = 8,
                morax_lean: bool = False, target_bpw: float | None = None, gpu_decode: bool = False) -> None:
    started = time.monotonic()
    try:
        from sparse_residual_v2_fullcuda_native import NativeRoleEncoder

        with NativeRoleEncoder(workers, scoring_workers, transform_workers, downstream=downstream,
                               downstream_workers=downstream_workers,
                               morax_lean=morax_lean, target_bpw=target_bpw, gpu_decode=gpu_decode) as encoder:
            connection.send({"type": "ready", "slot": slot, "startup_seconds": time.monotonic() - started})
            while True:
                job = connection.recv()
                if job is None:
                    break
                index, role = job
                output = ROOT / "results" / f"sparse-residual-v2-persistent-{run_name}-{index}-{role}.json"
                stream = ROOT / "results" / f"sparse-residual-v2-persistent-{run_name}-{index}-{role}-fixed.bin"
                reference = (None if morax_lean else
                             ROOT / "results" / f"sparse-residual-v2-scale-{index}-{role}-fixed.bin")
                expected = ROOT / "results" / f"datafree-downstream-heldout-{index}-{index}-{role}-downstream-fixed.bin"
                result = encoder.encode(index, role, reference, output, stream,
                                        expected_stream=expected if downstream and expected.exists() else None)
                connection.send({"type": "result", "slot": slot, "job": job, "metrics": result})
    except Exception:
        connection.send({"type": "error", "slot": slot, "traceback": traceback.format_exc()})


def run_queue(queue_size: int, slots: int, run_name: str, workers: int, scoring_workers: int,
              output: Path, transform_workers: int = 4, downstream: bool = False,
              downstream_workers: int = 8, morax_lean: bool = False,
              target_bpw: float | None = None, gpu_decode: bool = False) -> dict:
    if not 1 <= queue_size <= len(ALL_JOBS) or not 1 <= slots <= queue_size:
        raise ValueError("queue size and slots must be in 1..len(ALL_JOBS), with slots <= queue size")
    context = mp.get_context("spawn")
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    monitor = GpuMonitor()
    started = time.monotonic()
    processes, connections = [], []
    results = []
    ram_monitor = None
    try:
        for slot in range(slots):
            parent, child = context.Pipe(duplex=True)
            process = context.Process(target=worker_main,
                                      args=(slot, child, workers, scoring_workers, transform_workers, run_name,
                                            downstream, downstream_workers, morax_lean, target_bpw, gpu_decode))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        ram_monitor = RamMonitor([process.pid for process in processes])
        ready = {}
        for connection in connections:
            message = connection.recv()
            if message["type"] == "error":
                raise RuntimeError(message["traceback"])
            ready[message["slot"]] = message["startup_seconds"]
        dispatch_started = time.monotonic()
        pending = list(ALL_JOBS[:queue_size])
        active = set(connections)
        for connection in connections:
            job = pending.pop(0)
            connection.send(job)
        while active:
            for connection in mp.connection.wait(active):
                message = connection.recv()
                if message["type"] == "error":
                    raise RuntimeError(message["traceback"])
                results.append(message)
                if pending:
                    connection.send(pending.pop(0))
                else:
                    connection.send(None)
                    active.remove(connection)
        queue_seconds = time.monotonic() - dispatch_started
        for process in processes:
            process.join()
            if process.exitcode:
                raise RuntimeError(f"worker exited with {process.exitcode}")
        wall = time.monotonic() - started
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        ram = ram_monitor.stop()
        ram_monitor = None
        gpu = monitor.stop()
        monitor = None
        rows = []
        for message in results:
            metrics = message["metrics"]
            valid = (metrics["within_baseline_bytes"] if morax_lean else
                     metrics.get("validation_passed", False) if downstream else metrics["bit_identical_stream"])
            if not valid or not metrics["states_and_scales_exact"]:
                raise ValueError("worker returned an invalid stream")
            rows.append({
                "slot": message["slot"],
                "index": message["job"][0],
                "role": message["job"][1],
                "wall_seconds": metrics["wall_seconds"],
                "total_role_seconds_including_validation": metrics["total_role_seconds_including_validation"],
                "cached_scoring_seconds": metrics["cached_scoring_seconds"],
                "allocation_seconds": metrics["allocation_seconds"],
                "profile_seconds": metrics.get("profile_seconds", {}),
                "profile_calls": metrics.get("profile_calls", {}),
                "user_cpu_seconds": metrics["user_cpu_seconds"],
                "system_cpu_seconds": metrics["system_cpu_seconds"],
                "max_rss_kib": metrics["max_rss_kib"],
                "stream_sha256": metrics["stream_sha256"],
                "candidate_relative_mse": metrics["candidate_relative_mse"],
                "candidate_stream_bytes": metrics["candidate_stream_bytes"],
                "byte_cap": metrics["byte_cap"],
                "state_refinement": metrics.get("state_refinement"),
                "states_scales_and_stream_exact": True,
                "bit_identical_stream": metrics["bit_identical_stream"],
                "validation_passed": True,
            })
        peak_rss = max(row["max_rss_kib"] for row in rows)
        slot_peaks = {}
        for row in rows:
            slot_peaks[row["slot"]] = max(slot_peaks.get(row["slot"], 0), row["max_rss_kib"])
        document = {
            "method": "Persistent spawned workers with retained CUDA workspaces, cached decode tables and scoring executors",
            "run_name": run_name,
            "queue_size": queue_size,
            "slots": slots,
            "jobs": [list(job) for job in ALL_JOBS[:queue_size]],
            "workers_per_role": workers,
            "scoring_workers_per_slot": scoring_workers,
            "transform_workers_per_slot": transform_workers,
            "cuda_tile_batch": 1024,
            "startup_seconds": dispatch_started - started,
            "queue_seconds_excluding_startup": queue_seconds,
            "wall_seconds": wall,
            "seconds_per_role": wall / queue_size,
            "worker_startup_seconds": ready,
            "children_user_cpu_seconds": after.ru_utime - before.ru_utime,
            "children_system_cpu_seconds": after.ru_stime - before.ru_stime,
            "effective_cpu_cores": (after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime) / wall,
            "aggregate_worker_peak_rss_upper_bound_kib": sum(slot_peaks.values()),
            "simultaneous_single_worker_peak_rss_kib": peak_rss,
            "ram_monitor": ram,
            "gpu_monitor": gpu,
            "all_states_scales_and_streams_exact": True,
            "all_validation_passed": True,
            "all_bit_identical_streams": all(row["bit_identical_stream"] is True for row in rows),
            "downstream": downstream,
            "downstream_workers": downstream_workers,
            "morax_lean": morax_lean,
            "target_bpw": target_bpw,
            "gpu_decode": gpu_decode,
            "power_limit_watts": 400,
            "roles": rows,
            "full_model_encoding_started": False,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(document, indent=2) + "\n")
        print(json.dumps({"run_name": run_name, "queue_size": queue_size, "slots": slots,
                          "wall_seconds": wall, "seconds_per_role": wall / queue_size,
                          "effective_cpu_cores": document["effective_cpu_cores"],
                          "aggregate_worker_peak_rss_upper_bound_kib": document["aggregate_worker_peak_rss_upper_bound_kib"],
                          "sampled_simultaneous_peak_rss_kib": ram["sampled_simultaneous_peak_kib"],
                          "mean_gpu_utilization_percent": gpu.get("mean_gpu_utilization_percent"),
                          "all_states_scales_and_streams_exact": True}), flush=True)
        return document
    finally:
        if ram_monitor is not None:
            ram_monitor.stop()
        if monitor is not None:
            monitor.stop()
        for connection in connections:
            try:
                connection.close()
            except OSError:
                pass
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()


def run_suite(workers: int, scoring_workers: int, output: Path, transform_workers: int = 4,
              downstream: bool = False, downstream_workers: int = 8,
              morax_lean: bool = False, target_bpw: float | None = None, gpu_decode: bool = False) -> dict:
    configurations = [(2, 1), (2, 2), (4, 2), (4, 4), (6, 3), (6, 6)]
    runs = []
    for queue_size, slots in configurations:
        prefix = "morax-2.25-" if morax_lean and target_bpw == 2.25 else ""
        name = f"{prefix}q{queue_size:02d}-s{slots:02d}"
        runs.append(run_queue(queue_size, slots, name, workers, scoring_workers,
                              output.with_name(f"sparse-residual-v2-persistent-{name}.json"), transform_workers,
                              downstream=downstream, downstream_workers=downstream_workers,
                              morax_lean=morax_lean, target_bpw=target_bpw, gpu_decode=gpu_decode))
        output.write_text(json.dumps({"status": "partial", "runs": runs}, indent=2) + "\n")
    best = min(runs, key=lambda run: run["seconds_per_role"])
    sequential = runs[0]
    pair = runs[1]
    document = {
        "method": "Bounded persistent multi-role native/CUDA encoder queue",
        "configurations": runs,
        "pair_speedup": sequential["wall_seconds"] / pair["wall_seconds"],
        "best_configuration": best["run_name"],
        "best_seconds_per_role": best["seconds_per_role"],
        "best_aggregate_worker_peak_rss_upper_bound_kib": best["aggregate_worker_peak_rss_upper_bound_kib"],
        "full_model_extrapolation": {
            "role_count": 46080,
            "best_measured_queue_eta_days": best["seconds_per_role"] * 46080 / 86400,
            "sequential_pair_eta_days": sequential["seconds_per_role"] * 46080 / 86400,
            "assumptions": [
                "Constant throughput at the best measured queue depth; no linear improvement beyond six roles is assumed.",
                "Role variation, full-model I/O and startup of a real model-wide driver are excluded.",
                "The ETA is evidence from six complete roles, not a full-model encoding run.",
            ],
        },
        "one_day_target": {
            "target_seconds_per_role": 86400 / 46080,
            "best_measured_seconds_per_role": best["seconds_per_role"],
            "best_measured_eta_days": best["seconds_per_role"] * 46080 / 86400,
            "remaining_speedup_required": best["seconds_per_role"] / (86400 / 46080),
            "target_reached": best["seconds_per_role"] <= 86400 / 46080,
        },
        "all_states_scales_and_streams_exact": True,
        "full_model_encoding_started": False,
    }
    output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"output": str(output), "best_configuration": best["run_name"],
                      "best_seconds_per_role": best["seconds_per_role"],
                      "full_model_eta_days": document["full_model_extrapolation"]["best_measured_queue_eta_days"]},
                     indent=2), flush=True)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent exact multi-role native/CUDA encoder queue")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--queue-size", type=int, default=2)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--run-name", default="dev")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--scoring-workers", type=int, default=8)
    parser.add_argument("--transform-workers", type=int, default=4)
    parser.add_argument("--downstream", action="store_true")
    parser.add_argument("--downstream-workers", type=int, default=8)
    parser.add_argument("--morax-lean", action="store_true")
    parser.add_argument("--target-bpw", type=float)
    parser.add_argument("--gpu-decode", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "sparse-residual-v2-persistent-pipeline.json")
    args = parser.parse_args()
    if args.suite:
        run_suite(args.workers, args.scoring_workers, args.output, args.transform_workers,
                  downstream=args.downstream, downstream_workers=args.downstream_workers,
                  morax_lean=args.morax_lean, target_bpw=args.target_bpw, gpu_decode=args.gpu_decode)
    else:
        output = args.output.with_name(f"sparse-residual-v2-persistent-{args.run_name}.json")
        run_queue(args.queue_size, args.slots, args.run_name, args.workers, args.scoring_workers, output,
                  args.transform_workers, downstream=args.downstream, downstream_workers=args.downstream_workers,
                  morax_lean=args.morax_lean, target_bpw=args.target_bpw, gpu_decode=args.gpu_decode)


if __name__ == "__main__":
    main()
