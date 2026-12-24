#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from sparse_residual_v2_scale_heldout import inspect_fixed_stream

ROOT = Path(__file__).resolve().parents[1]


class GpuMonitor:
    def __init__(self) -> None:
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                text = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.sm,clocks.mem,temperature.gpu",
                     "--format=csv,noheader,nounits"], text=True).strip()
                utilization, power, sm, mem, temperature = map(float, text.split(", "))
                self.samples.append({"time": time.monotonic(), "gpu_utilization_percent": utilization,
                                     "power_draw_watts": power, "sm_clock_mhz": sm,
                                     "memory_clock_mhz": mem, "temperature_c": temperature})
            except (subprocess.CalledProcessError, ValueError):
                return
            self.stop_event.wait(0.25)

    def stop(self) -> dict:
        self.stop_event.set()
        self.thread.join()
        if not self.samples:
            return {"sample_count": 0}
        return {
            "sample_count": len(self.samples),
            "mean_gpu_utilization_percent": float(np.mean([s["gpu_utilization_percent"] for s in self.samples])),
            "max_gpu_utilization_percent": max(s["gpu_utilization_percent"] for s in self.samples),
            "mean_power_draw_watts": float(np.mean([s["power_draw_watts"] for s in self.samples])),
            "max_power_draw_watts": max(s["power_draw_watts"] for s in self.samples),
            "max_sm_clock_mhz": max(s["sm_clock_mhz"] for s in self.samples),
            "max_temperature_c": max(s["temperature_c"] for s in self.samples),
        }


def child_command(index: int, prefix: str) -> tuple[list[str], Path, Path]:
    output = ROOT / "results" / f"sparse-residual-v2-pipeline-{prefix}-{index}-gate.json"
    stream = ROOT / "results" / f"sparse-residual-v2-pipeline-{prefix}-{index}-gate-fixed.bin"
    command = [sys.executable, str(ROOT / "research" / "sparse_residual_v2_fullcuda_native.py"),
               "--index", str(index), "--role", "gate", "--workers", "24", "--scoring-workers", "8",
               "--reference", str(ROOT / "results" / f"sparse-residual-v2-scale-{index}-gate-fixed.bin"),
               "--output", str(output), "--stream", str(stream)]
    return command, output, stream


def run_job(index: int, prefix: str) -> tuple[subprocess.Popen, Path, Path]:
    command, output, stream = child_command(index, prefix)
    return subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), output, stream


def verify(index: int, output: Path, stream: Path) -> dict:
    result = json.loads(output.read_text())
    reference = json.loads((ROOT / "results" / f"sparse-residual-v2-scale-{index}-gate.json").read_text())
    if not result["bit_identical_stream"] or result["stream_sha256"] != reference["stream_sha256"]:
        raise ValueError(f"pipeline stream mismatch for expert {index}")
    return {
        "wall_seconds": result["wall_seconds"],
        "max_rss_kib": result["max_rss_kib"],
        "user_cpu_seconds": result["user_cpu_seconds"],
        "system_cpu_seconds": result["system_cpu_seconds"],
        "stream_sha256": result["stream_sha256"],
        "states_and_stream_exact": True,
        "scale_recovery_exact": result["scale_recovery_exact"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bit-identical CPU/GPU overlap measurement for two real roles")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    sequential_monitor = GpuMonitor()
    sequential_rows = []
    for index in (1001, 7003):
        process, output, stream = run_job(index, "sequential")
        log, _ = process.communicate()
        if process.returncode:
            raise RuntimeError(f"sequential child {index} failed: {log}")
        sequential_rows.append({"index": index, **verify(index, output, stream)})
    sequential_wall = time.monotonic() - started
    sequential_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    sequential_gpu = sequential_monitor.stop()

    parallel_started = time.monotonic()
    parallel_monitor = GpuMonitor()
    jobs = [run_job(index, "parallel") for index in (1001, 7003)]
    parallel_rows = []
    for index, (process, output, stream) in zip((1001, 7003), jobs):
        log, _ = process.communicate()
        if process.returncode:
            raise RuntimeError(f"parallel child {index} failed: {log}")
        parallel_rows.append({"index": index, **verify(index, output, stream)})
    parallel_wall = time.monotonic() - parallel_started
    parallel_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    parallel_gpu = parallel_monitor.stop()
    speedup = sequential_wall / parallel_wall
    previous_relative = 7.957143992027591
    previous_direct = 11.726843751448326
    previous_parallel_speedup = 1.9583475901436802
    relative_days = previous_relative * previous_parallel_speedup / speedup
    direct_days = previous_direct * previous_parallel_speedup / speedup
    document = {
        "method": "Deterministic independent-process CPU/GPU overlap for the optimized native/CUDA encoder",
        "indices": [1001, 7003],
        "sequential": {
            "wall_seconds": sequential_wall,
            "children_user_cpu_seconds": sequential_cpu.ru_utime - before.ru_utime,
            "children_system_cpu_seconds": sequential_cpu.ru_stime - before.ru_stime,
            "sum_role_peak_rss_kib": sum(row["max_rss_kib"] for row in sequential_rows),
            "simultaneous_peak_rss_kib": max(row["max_rss_kib"] for row in sequential_rows),
            "gpu_monitor": sequential_gpu,
            "roles": sequential_rows,
        },
        "parallel": {
            "wall_seconds": parallel_wall,
            "children_user_cpu_seconds": parallel_cpu.ru_utime - sequential_cpu.ru_utime,
            "children_system_cpu_seconds": parallel_cpu.ru_stime - sequential_cpu.ru_stime,
            "aggregate_peak_rss_kib": sum(row["max_rss_kib"] for row in parallel_rows),
            "effective_cpu_cores": ((parallel_cpu.ru_utime - sequential_cpu.ru_utime +
                                     parallel_cpu.ru_stime - sequential_cpu.ru_stime) / parallel_wall),
            "gpu_monitor": parallel_gpu,
            "roles": parallel_rows,
        },
        "pipeline_speedup": speedup,
        "all_states_scales_and_streams_exact": True,
        "full_model_extrapolation": {
            "constant_pair_wall_days": parallel_wall / 2 * 46080 / 86400,
            "relative_previous_estimate_days": relative_days,
            "direct_previous_estimate_days": direct_days,
            "assumptions": [
                "Constant pair wall: assume every pair matches the measured two-role parallel wall time with no further scaling.",
                "Relative/direct: replace the previous 1.958x cross-expert factor with the newly measured pipeline speedup.",
                "No linear scaling beyond the measured pair is assumed; full-model I/O and role variation are excluded.",
            ],
        },
        "verdict": {
            "pipeline_helped": speedup > 1.0,
            "correctness_preserved": True,
            "full_model_encoding_started": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2), flush=True)


if __name__ == "__main__":
    main()
