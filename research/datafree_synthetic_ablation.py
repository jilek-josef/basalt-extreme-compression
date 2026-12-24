#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))

from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode as encode_full_cpu
from original_domain_search import hadamard_matrix
from sparse_residual_v2_fullpin_cuda import encode as encode_full_cuda
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder

RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
INDICES = (12051, 8298)
ROLES = ("gate", "up", "down")


def output_metrics(reference: np.ndarray, restored: np.ndarray) -> dict:
    reference = reference.astype(np.float64)
    restored = restored.astype(np.float64)
    delta = restored - reference
    return {
        "relative_mse": float(np.sum(delta * delta) / np.sum(reference * reference)),
        "cosine": float(np.sum(reference * restored) /
                        np.sqrt(np.sum(reference * reference) * np.sum(restored * restored))),
    }


def silu(values: np.ndarray) -> np.ndarray:
    return values / (1 + np.exp(-values))


def quadratic_score(residual: np.ndarray, left: np.ndarray, right: np.ndarray,
                    a: np.ndarray, b: np.ndarray, delta: np.ndarray) -> float:
    g = left.T @ residual @ right.T
    return float(2 * np.sum(g * delta) + np.sum((a @ delta) * (delta @ b)))


def block_operators(suh: np.ndarray, svh: np.ndarray, activations_t: np.ndarray,
                    rows: int, cols: int, br: int, bc: int) -> dict:
    h = hadamard_matrix()
    left = np.empty((64, 128, 16), dtype=np.float64)
    right = np.empty((64, 16, 128), dtype=np.float64)
    tile_cols = cols // 16
    indices = np.empty(64, dtype=np.int64)
    for p in range(64):
        tr, tc = divmod(p, 8)
        left[p] = suh[br:br + 128, None].astype(np.float64) * h[:, tr * 16:(tr + 1) * 16]
        public_right = h[:, tc * 16:(tc + 1) * 16].T * svh[bc:bc + 128][None, :].astype(np.float64)
        right[p] = public_right @ activations_t[bc:bc + 128]
        indices[p] = (br // 16 + tr) * tile_cols + bc // 16 + tc
    return {
        "indices": indices,
        "left": left,
        "right": right,
        "a": left.transpose(0, 2, 1) @ left,
        "b": right @ right.transpose(0, 2, 1),
    }


def objective_residual(public: np.ndarray, original: np.ndarray, activations: np.ndarray) -> np.ndarray:
    return (activations @ (public.astype(np.float64) - original.astype(np.float64)).T).T


def coordinate_descent(original: np.ndarray, current_states: np.ndarray, current_tiles: np.ndarray,
                       full_states: np.ndarray, short_states: np.ndarray,
                       full_tiles: np.ndarray, short_tiles: np.ndarray,
                       suh: np.ndarray, svh: np.ndarray, activations: np.ndarray,
                       max_sweeps: int = 4) -> dict:
    rows, cols = original.shape
    states = current_states.copy()
    tiles = current_tiles.copy()
    is_full = np.all(states == full_states, axis=1)
    is_short = np.all(states == short_states, axis=1)
    if not np.all(is_full | is_short):
        raise ValueError("baseline contains a state outside the same-rate full/short candidates")
    if np.any(is_full & is_short & np.any(full_tiles != short_tiles, axis=1)):
        raise ValueError("ambiguous full/short baseline state")
    activations_t = np.ascontiguousarray(activations.T, dtype=np.float64)
    residual = objective_residual(inverse_regularize(untile(tiles, rows, cols), suh, svh),
                                  original, activations)
    initial_sse = float(np.sum(residual * residual))
    history = []
    for sweep in range(1, max_sweeps + 1):
        accepted_full_to_short = 0
        accepted_short_to_full = 0
        for br in range(0, rows, 128):
            for bc in range(0, cols, 128):
                operators = block_operators(suh, svh, activations_t, rows, cols, br, bc)
                block_residual = residual[br:br + 128]
                for p, tile in enumerate(operators["indices"]):
                    use_full = not is_full[tile]
                    candidate_states = full_states if use_full else short_states
                    candidate_tiles = full_tiles if use_full else short_tiles
                    if np.array_equal(states[tile], candidate_states[tile]):
                        continue
                    delta = (candidate_tiles[tile] - tiles[tile]).reshape(16, 16).astype(np.float64)
                    score = quadratic_score(block_residual, operators["left"][p], operators["right"][p],
                                            operators["a"][p], operators["b"][p], delta)
                    if not np.isfinite(score):
                        raise FloatingPointError("non-finite synthetic quadratic score")
                    if score < -1e-12:
                        block_residual += operators["left"][p] @ delta @ operators["right"][p]
                        states[tile] = candidate_states[tile]
                        tiles[tile] = candidate_tiles[tile]
                        is_full[tile] = use_full
                        if use_full:
                            accepted_short_to_full += 1
                        else:
                            accepted_full_to_short += 1
        sse = float(np.sum(residual * residual))
        history.append({
            "sweep": sweep,
            "training_sse": sse,
            "training_sse_ratio_to_baseline": sse / initial_sse if initial_sse else 0.0,
            "accepted_full_to_short": accepted_full_to_short,
            "accepted_short_to_full": accepted_short_to_full,
        })
        if accepted_full_to_short + accepted_short_to_full == 0:
            break
    public = inverse_regularize(untile(tiles, rows, cols), suh, svh)
    actual = objective_residual(public, original, activations)
    final_sse = float(np.sum(actual * actual))
    if final_sse > initial_sse + 1e-9 * max(initial_sse, 1.0):
        raise AssertionError("coordinate descent regressed the training objective")
    return {
        "states": states,
        "tiles": tiles,
        "public": public,
        "initial_sse": initial_sse,
        "final_sse": final_sse,
        "changed_tiles": int(np.count_nonzero(np.any(states != current_states, axis=1))),
        "history": history,
    }


def parity_check() -> dict:
    tiles = np.random.default_rng(90210).standard_normal((8, 256), dtype=np.float32)
    permuted = tiles[:, tensor_core_perm()]
    full_cuda = encode_full_cuda(permuted, 28, pin_pass=64, workers=1)
    full_cpu = encode_full_cpu(permuted, 28, 64, 4)
    short_cuda_packed, short_cuda_tiles = TileEncoder(1, "cuda").encode(tiles, 28, reconstruct=True)
    short_cpu_packed, short_cpu_tiles = TileEncoder(1, "cpu").encode(tiles, 28, reconstruct=True)
    np.testing.assert_array_equal(full_cuda, full_cpu)
    np.testing.assert_array_equal(short_cuda_packed, short_cpu_packed)
    np.testing.assert_array_equal(short_cuda_tiles, short_cpu_tiles)
    np.testing.assert_array_equal(decode_states(full_cuda, 28), decode_states(full_cpu, 28))
    short_cuda = tile_codewords(short_cuda_packed, 28)
    np.testing.assert_array_equal(decode_states(short_cuda, 28), short_cuda_tiles)
    return {
        "rate_n": 28,
        "tile_count": len(tiles),
        "full_cuda_matches_cpu": True,
        "short_cuda_matches_cpu": True,
        "decoded_tiles_match": True,
        "full_and_short_states_differ": bool(np.any(full_cuda != short_cuda)),
    }


def candidate_states(role: dict, short_encoder: TileEncoder) -> tuple[np.ndarray, ...]:
    selection_tiles = role["tiles"]
    permuted = selection_tiles[:, tensor_core_perm()]
    full_states, short_states, full_tiles, short_tiles = [], [], [], []
    for rate in RATES:
        full = encode_full_cuda(permuted, int(rate), pin_pass=64, workers=1)
        packed, _ = short_encoder.encode(selection_tiles, int(rate), reconstruct=False)
        short = tile_codewords(packed, int(rate))
        full_states.append(full)
        short_states.append(short)
        full_tiles.append(decode_states(full, int(rate)))
        short_tiles.append(decode_states(short, int(rate)))
    return tuple(np.asarray(value) for value in (full_states, short_states, full_tiles, short_tiles))


def serialize_byte_preserving(states: np.ndarray, baseline: dict, baseline_bytes: bytes) -> bytes:
    selected = serialize_custom_stream(states, baseline["selection"], baseline["custom"], RATES,
                                       baseline["suh"], baseline["svh"])
    selected_scale_bytes = int.from_bytes(selected[:4], "little")
    selected_trellis_end = len(selected) - selected_scale_bytes
    selected_trellis_start = selected_trellis_end - baseline["trellis_bytes"]
    baseline_trellis_start = baseline["rate_map_bytes"] - baseline["trellis_bytes"]
    output = (baseline_bytes[:baseline_trellis_start] + selected[selected_trellis_start:selected_trellis_end] +
              baseline_bytes[baseline["rate_map_bytes"]:])
    if len(output) != len(baseline_bytes):
        raise AssertionError("selected stream changed total byte count")
    return output


def synthetic_inputs(index: int, evaluation: bool) -> np.ndarray:
    seed = 90211 + index if evaluation else 90210 + index
    count = 512 if evaluation else 128
    return np.random.default_rng(seed).standard_normal((count, 2304), dtype=np.float32)


def run(indices: tuple[int, ...], role_names: tuple[str, ...], max_sweeps: int,
        output_path: Path, stream_prefix: str) -> dict:
    started = time.monotonic()
    parity = parity_check()
    print(json.dumps({"synthetic_cuda_parity": parity}), flush=True)
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                          for rate in RATES])
    short_encoder = TileEncoder(1, "cuda")
    document = {
        "experiment": "synthetic-activation full/short state-selection ablation",
        "synthetic": True,
        "method": "Coordinate descent on exact synthetic projection-output quadratic errors; fixed rates and representations",
        "indices": list(indices),
        "roles": list(role_names),
        "rates": RATES.tolist(),
        "training_inputs": "np.random.default_rng(90210 + index).standard_normal((128,2304), dtype=np.float32)",
        "evaluation_inputs": "np.random.default_rng(90211 + index).standard_normal((512,2304), dtype=np.float32)",
        "evaluation_inputs_used_for_selection": False,
        "real_text": False,
        "measured_activations": False,
        "router_data": False,
        "hessian_fisher": False,
        "end_to_end_calibration": False,
        "production_pack": False,
        "custom_tables_used": False,
        "max_sweeps": max_sweeps,
        "cuda_parity": parity,
        "results": [],
        "limitations": [
            "All selection and evaluation inputs are independent synthetic Gaussian matrices; this is not measured model quality.",
            "Only same-rate full/short states vary. Held-out regression is measured, while non-regression is enforced only on training inputs.",
        ],
    }

    def save() -> None:
        document["elapsed_seconds"] = time.monotonic() - started
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(document, indent=2) + "\n")

    baseline_hashes = {}
    for index in indices:
        loaded = load_expert(model, offset, cache_directory(28), index, 28, keep_reconstruction=True)
        roles = {role["role"]: role for role in loaded}
        originals = {name: role["original"] for name, role in roles.items()}
        train_x = synthetic_inputs(index, evaluation=False)
        eval_x = synthetic_inputs(index, evaluation=True)
        train_hidden = silu(train_x @ originals["gate"].T) * (train_x @ originals["up"].T)
        eval_hidden = silu(eval_x @ originals["gate"].T) * (eval_x @ originals["up"].T)
        expert_reference = eval_hidden @ originals["down"].T
        expert_result = {"index": index, "roles": [], "direct_evaluation": {}, "full_expert_evaluation": {}}
        document["results"].append(expert_result)
        baselines, selected = {}, {}
        for role_name in role_names:
            role = roles[role_name]
            original = role["original"]
            rows, cols = original.shape
            baseline_path = ROOT / "results" / f"alternative-codec-v2-combined-fixed-full-{index}-{role_name}-fixed.bin"
            baseline_bytes = baseline_path.read_bytes()
            baseline_hash = hashlib.sha256(baseline_bytes).hexdigest()
            baseline_hashes[str(baseline_path)] = baseline_hash
            baseline = decode_custom_stream(baseline_bytes, RATES, rows, cols, codebooks)
            np.testing.assert_array_equal(baseline["suh"], role["suh"])
            np.testing.assert_array_equal(baseline["svh"], role["svh"])
            if np.any(baseline["custom"] != 0):
                raise ValueError("fixed baseline unexpectedly contains custom-table flags")
            all_full, all_short, all_full_tiles, all_short_tiles = candidate_states(role, short_encoder)
            tile_indices = np.arange(len(baseline["selection"]))
            options = baseline["selection"]
            full = all_full[options, tile_indices]
            short = all_short[options, tile_indices]
            full_tiles = all_full_tiles[options, tile_indices]
            short_tiles = all_short_tiles[options, tile_indices]
            activations = train_hidden if role_name == "down" else train_x
            chosen = coordinate_descent(original, baseline["states"], baseline["tiles"], full, short,
                                        full_tiles, short_tiles, role["suh"], role["svh"], activations,
                                        max_sweeps=max_sweeps)
            selected_bytes = serialize_byte_preserving(chosen["states"], baseline, baseline_bytes)
            stream_path = ROOT / "results" / f"{stream_prefix}-{index}-{role_name}-fixed.bin"
            stream_path.write_bytes(selected_bytes)
            decoded = decode_custom_stream(stream_path.read_bytes(), RATES, rows, cols, codebooks)
            np.testing.assert_array_equal(decoded["states"], chosen["states"])
            np.testing.assert_array_equal(decoded["public"], chosen["public"])
            np.testing.assert_array_equal(decoded["selection"], baseline["selection"])
            np.testing.assert_array_equal(decoded["custom"], baseline["custom"])
            np.testing.assert_array_equal(decoded["suh"], baseline["suh"])
            np.testing.assert_array_equal(decoded["svh"], baseline["svh"])
            baselines[role_name] = baseline["public"]
            selected[role_name] = decoded["public"]
            train_reference = activations @ original.T
            train_baseline = activations @ baseline["public"].T
            train_selected = activations @ decoded["public"].T
            role_result = {
                "role": role_name,
                "baseline_stream": str(baseline_path.relative_to(ROOT)),
                "baseline_stream_sha256": baseline_hash,
                "selected_stream": str(stream_path.relative_to(ROOT)),
                "selected_stream_sha256": hashlib.sha256(selected_bytes).hexdigest(),
                "baseline_bytes": len(baseline_bytes),
                "selected_bytes": len(selected_bytes),
                "byte_count_identical": True,
                "rate_selection_identical": True,
                "representation_flags_identical": True,
                "scales_identical": True,
                "independent_decode_verified": True,
                "selected_states_verified": True,
                "selected_public_weights_verified": True,
                "changed_tiles": chosen["changed_tiles"],
                "selection_history": chosen["history"],
                "baseline_training_output": output_metrics(train_reference, train_baseline),
                "selected_training_output": output_metrics(train_reference, train_selected),
                "baseline_weight": reconstruction_metrics(original, baseline["public"]),
                "selected_weight": reconstruction_metrics(original, decoded["public"]),
            }
            role_result["training_objective_nonregression"] = bool(
                role_result["selected_training_output"]["relative_mse"] <=
                role_result["baseline_training_output"]["relative_mse"] + 1e-12)
            expert_result["roles"].append(role_result)
            save()
            print(json.dumps({"index": index, "role": role_name, "changed_tiles": chosen["changed_tiles"],
                              "bytes": len(selected_bytes), "decode_verified": True}), flush=True)
        for role_name in role_names:
            reference_inputs = eval_hidden if role_name == "down" else eval_x
            reference = reference_inputs @ originals[role_name].T
            baseline_metrics = output_metrics(reference, reference_inputs @ baselines[role_name].T)
            selected_metrics = output_metrics(reference, reference_inputs @ selected[role_name].T)
            expert_result["direct_evaluation"][role_name] = {
                "baseline": baseline_metrics,
                "synthetic_selected": selected_metrics,
                "generalizes": selected_metrics["relative_mse"] <= baseline_metrics["relative_mse"],
                "relative_mse_change": selected_metrics["relative_mse"] / baseline_metrics["relative_mse"] - 1,
            }
        for name, weights in (("baseline", baselines), ("synthetic_selected", selected)):
            hidden = silu(eval_x @ weights["gate"].T) * (eval_x @ weights["up"].T)
            restored = hidden @ weights["down"].T
            expert_result["full_expert_evaluation"][name] = output_metrics(expert_reference, restored)
        full_base = expert_result["full_expert_evaluation"]["baseline"]["relative_mse"]
        full_selected = expert_result["full_expert_evaluation"]["synthetic_selected"]["relative_mse"]
        expert_result["full_expert_evaluation"]["generalizes"] = full_selected <= full_base
        expert_result["full_expert_evaluation"]["relative_mse_change"] = full_selected / full_base - 1
        save()
    for path, expected in baseline_hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"baseline stream changed: {path}")
    document["baseline_streams_unchanged"] = True
    document["all_selected_streams_decode_verified"] = True
    save()
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic-activation same-rate full/short PAIR1 state ablation")
    parser.add_argument("--indices", type=int, nargs="+", default=list(INDICES))
    parser.add_argument("--roles", choices=ROLES, nargs="+", default=list(ROLES))
    parser.add_argument("--max-sweeps", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "datafree-synthetic-ablation.json")
    parser.add_argument("--stream-prefix", default="datafree-synthetic-ablation")
    args = parser.parse_args()
    if not args.indices or not args.roles or args.max_sweeps <= 0:
        parser.error("indices, roles and a positive sweep bound are required")
    result = run(tuple(args.indices), tuple(args.roles), args.max_sweeps, args.output, args.stream_prefix)
    print(json.dumps({"output": str(args.output), "indices": result["indices"],
                      "all_selected_streams_decode_verified": result["all_selected_streams_decode_verified"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
