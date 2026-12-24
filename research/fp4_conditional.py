#!/usr/bin/env python3
from __future__ import annotations

import argparse
import heapq
import json
import time
from pathlib import Path

import numpy as np

from fp4_entropy import ROLES, decode_role, entropy, model_header, rd_candidates
from fp4_lossy import FP4_VALUES, mapping_for_candidate


def candidates_for_scale(joint: np.ndarray, scale: int, max_scale: int) -> list[dict]:
    full = np.zeros((256, 16), dtype=np.int64)
    full[scale] = joint
    code_hist = joint.astype(np.int64)
    factor = float(np.exp2(2 * (scale - max_scale)))
    energy = float(np.sum(code_hist * FP4_VALUES**2) * factor)
    candidates = []
    for base in rd_candidates(code_hist, full, 0.0):
        mapping, codebook = mapping_for_candidate(base["cuts"], base["reconstruction"])
        reconstructed = codebook[mapping].astype(np.float64)
        mse = float(np.sum(code_hist * (FP4_VALUES - reconstructed) ** 2) * factor)
        mapped_hist = np.bincount(mapping, weights=code_hist, minlength=len(codebook))
        rate = entropy(mapped_hist)
        candidates.append({
            "scale": scale,
            "cuts": base["cuts"],
            "mapping": mapping,
            "codebook": codebook,
            "mapped_hist": mapped_hist,
            "bits": rate * code_hist.sum(),
            "mse": mse,
            "energy": energy,
        })
    return candidates


def select_at_penalty(groups: list[list[dict]], penalty: float, total_weights: int, total_energy: float, scale_bpw: float) -> dict:
    selected = []
    bits = 0.0
    mse = 0.0
    energy = 0.0
    for group in groups:
        choice = min(group, key=lambda c: c["mse"] / total_energy + penalty * c["bits"] / total_weights)
        selected.append(choice)
        bits += choice["bits"]
        mse += choice["mse"]
        energy += choice["energy"]
    return {
        "ideal_bpw": scale_bpw + bits / total_weights,
        "relative_mse": mse / total_energy,
        "energy_fraction": energy / total_energy,
        "scales": selected,
    }


def optimize(joint: np.ndarray, target: float) -> dict:
    occupied = np.flatnonzero(joint.sum(axis=1))
    max_scale = int(occupied[-1])
    groups = [candidates_for_scale(joint[s], int(s), max_scale) for s in occupied]
    total_weights = int(joint.sum())
    total_energy = sum(group[0]["energy"] for group in groups)
    scale_bpw = entropy(joint.sum(axis=1)) / 32
    solutions = {}

    def at(penalty: float) -> dict:
        result = select_at_penalty(groups, penalty, total_weights, total_energy, scale_bpw)
        key = tuple((c["scale"], tuple(c["cuts"])) for c in result["scales"])
        solutions[key] = result
        return result

    low = 0.0
    high = 1e-6
    while at(high)["ideal_bpw"] > target:
        high *= 2
        if high > 1e6:
            raise ValueError("cannot reach the target rate")
    for _ in range(60):
        middle = (low + high) / 2
        result = at(middle)
        if result["ideal_bpw"] > target:
            low = middle
        else:
            high = middle
    feasible = [r for r in solutions.values() if r["ideal_bpw"] <= target]
    best = min(feasible, key=lambda r: r["relative_mse"])
    return best


def pareto_combinations(states: list[dict], bit_cap: float) -> list[dict]:
    states.sort(key=lambda s: (s["bits"], s["mse"]))
    frontier = []
    best_mse = float("inf")
    for state in states:
        if state["bits"] > bit_cap + 1e-9:
            continue
        if state["mse"] < best_mse - 1e-12:
            frontier.append(state)
            best_mse = state["mse"]
    return frontier


def combine_frontier(states: list[dict], group: list[dict], bit_cap: float, stream_at: int = 262144) -> list[dict]:
    if len(states) * len(group) <= stream_at:
        combined = []
        for state in states:
            for candidate in group:
                combined.append({
                    "bits": state["bits"] + candidate["bits"],
                    "mse": state["mse"] + candidate["mse"],
                    "parent": state,
                    "choice": candidate["choice"],
                })
        return pareto_combinations(combined, bit_cap)
    heap = [
        (state["bits"] + group[0]["bits"], state["mse"] + group[0]["mse"], parent, 0)
        for parent, state in enumerate(states)
    ]
    heapq.heapify(heap)
    frontier = []
    best_mse = float("inf")
    while heap:
        bits, mse, parent, index = heapq.heappop(heap)
        if index + 1 < len(group):
            state, candidate = states[parent], group[index + 1]
            heapq.heappush(heap, (state["bits"] + candidate["bits"], state["mse"] + candidate["mse"], parent, index + 1))
        if bits > bit_cap + 1e-9:
            break
        if mse < best_mse - 1e-12:
            frontier.append({"bits": bits, "mse": mse, "parent": states[parent], "choice": group[index]["choice"]})
            best_mse = mse
    return frontier


def optimize_exact(joint: np.ndarray, target: float) -> dict:
    occupied = np.flatnonzero(joint.sum(axis=1))
    max_scale = int(occupied[-1])
    groups = []
    for scale in occupied:
        candidates = candidates_for_scale(joint[scale], int(scale), max_scale)
        groups.append(pareto_combinations([
            {"bits": c["bits"], "mse": c["mse"], "choice": c} for c in candidates
        ], float("inf")))
    total_weights = int(joint.sum())
    total_energy = sum(group[0]["choice"]["energy"] for group in groups)
    scale_bpw = entropy(joint.sum(axis=1)) / 32
    bit_cap = (target - scale_bpw) * total_weights
    states = [{"bits": 0.0, "mse": 0.0, "parent": None, "choice": None}]
    for group in groups:
        states = combine_frontier(states, group, bit_cap)
        if not states:
            raise ValueError(f"no scale-conditional scalar quantizer fits {target} bits/weight")
    best = min(states, key=lambda s: s["mse"])
    ideal_bpw = scale_bpw + best["bits"] / total_weights
    relative_mse = best["mse"] / total_energy
    choices = []
    while best["parent"] is not None:
        choices.append(best["choice"])
        best = best["parent"]
    choices.reverse()
    return {
        "ideal_bpw": ideal_bpw,
        "relative_mse": relative_mse,
        "energy_fraction": 1.0,
        "scales": choices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen scale-conditional scalar FP4 quantizers")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--role", choices=[r[0] for r in ROLES], default="gate")
    parser.add_argument("--targets", type=float, nargs="+", default=[2.75, 3.25])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    header = model_header(args.model)
    index = args.layer * 384 + args.expert
    role_names = [r[0] for r in ROLES]
    role, rows, cols = next(r for r in ROLES if r[0] == args.role)
    role_offset = sum(r[1] * r[2] // 32 * 17 for r in ROLES[:role_names.index(args.role)])
    offset = header["sections"]["experts"]["offset"] + index * 18800640 + role_offset
    with args.model.open("rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(rows * cols // 32 * 17), dtype=np.uint8)
    if raw.size != rows * cols // 32 * 17:
        raise ValueError("matrix role is not fully downloaded")
    scales, codes = decode_role(raw, rows, cols)
    contexts = np.repeat(scales[..., None], 32, axis=-1).ravel().astype(np.uint16)
    joint = np.bincount(((contexts << 4) | codes.ravel()), minlength=4096).reshape(256, 16)
    output = {"layer": args.layer, "expert": args.expert, "role": args.role, "targets": []}
    started = time.monotonic()
    for target in args.targets:
        result = optimize_exact(joint, target)
        row = {
            "target": target,
            "ideal_bpw": result["ideal_bpw"],
            "relative_mse": result["relative_mse"],
            "scales": [
                {
                    "scale": c["scale"],
                    "cuts": c["cuts"],
                    "symbols": len(c["codebook"]),
                    "bits_per_weight": c["bits"] / joint[c["scale"]].sum(),
                    "relative_mse": c["mse"] / c["energy"],
                }
                for c in result["scales"]
            ],
        }
        output["targets"].append(row)
        print(json.dumps(row, indent=2), flush=True)
    output["elapsed_seconds"] = time.monotonic() - started
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
