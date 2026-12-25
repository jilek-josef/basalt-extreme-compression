#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, reconstruction_metrics, untile
from fp4_entropy import model_header
from full_pin_fast import decode_states, encode as encode_full_cpu
from original_domain_search import hadamard_matrix
from quad_trellis import pack_states
from sparse_residual_v2_fullpin_cuda import encode as encode_full_cuda
from sparse_residual_v2_variable_rate import encode_rate_map
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder, all_tiles

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
FLOOR = 0.1


def serialize_with_scale_payload(states: np.ndarray, selection: np.ndarray, custom: np.ndarray,
                                 rates: np.ndarray, scale_payload: bytes) -> bytes:
    states = np.ascontiguousarray(states, dtype=np.uint16)
    parts = [None] * len(states)
    for option, rate in enumerate(rates):
        indices = np.flatnonzero(selection == option)
        if indices.size:
            packed = pack_states(states[indices], int(rate), 2)
            for index, tile in zip(indices, packed):
                parts[index] = tile.tobytes()
    if any(part is None for part in parts):
        raise AssertionError("missing packed tile")
    return (len(scale_payload).to_bytes(4, "little") + encode_rate_map(selection, len(rates)) +
            encode_rate_map(custom, 2) + b"".join(parts) + scale_payload)


def normalized_mean_square(values: np.ndarray, axis: int) -> np.ndarray:
    mean_square = np.mean(values.astype(np.float64) ** 2, axis=axis)
    return np.maximum(mean_square / np.mean(mean_square), FLOOR)


def build_weighted_cache(suh: np.ndarray, svh: np.ndarray, rows: int, cols: int,
                         row_weights: np.ndarray | None, col_weights: np.ndarray | None,
                         workers: int = 1) -> list[dict]:
    h = hadamard_matrix()
    tile_cols = cols // 16

    def make_block(br: int, bc: int) -> dict:
        indices = np.asarray([((br // 16 + tr) * tile_cols + bc // 16 + tc)
                              for tr in range(8) for tc in range(8)], dtype=np.int64)
        left = np.empty((64, 128, 16), dtype=np.float64)
        right = np.empty((64, 16, 128), dtype=np.float64)
        for p in range(64):
            tr, tc = divmod(p, 8)
            left[p] = suh[br:br + 128, None].astype(np.float64) * h[:, tr * 16:(tr + 1) * 16]
            right[p] = h[:, tc * 16:(tc + 1) * 16].T * svh[bc:bc + 128][None, :].astype(np.float64)
        if row_weights is not None:
            left *= np.sqrt(row_weights[br:br + 128])[None, :, None]
        if col_weights is not None:
            right *= np.sqrt(col_weights[bc:bc + 128])[None, None, :]
        return {"indices": indices, "left": left, "right": right,
                "a": left.transpose(0, 2, 1) @ left, "b": right @ right.transpose(0, 2, 1),
                "br": br, "bc": bc}

    jobs = [(br, bc) for br in range(0, rows, 128) for bc in range(0, cols, 128)]
    if workers == 1:
        return [make_block(br, bc) for br, bc in jobs]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda job: make_block(*job), jobs))


def apply_row_gram(cache: list[dict], row_gram: np.ndarray) -> list[dict]:
    for block in cache:
        br = block["br"]
        gram = row_gram[br:br + 128, br:br + 128]
        left = block["left"]
        score_left = gram @ left
        block["score_left"] = score_left
        block["a"] = left.transpose(0, 2, 1) @ score_left
        block["row_gram"] = gram
    return cache


def row_gram_sse(residual: np.ndarray, cache: list[dict]) -> float:
    total = 0.0
    for block in cache:
        br, bc = block["br"], block["bc"]
        local = residual[br:br + 128, bc:bc + 128]
        total += float(np.sum((block["row_gram"] @ local) * local))
    return total


def weighted_score(residual: np.ndarray, left: np.ndarray, right: np.ndarray,
                   a: np.ndarray, b: np.ndarray, delta: np.ndarray,
                   br: int, bc: int, row_weights: np.ndarray | None = None,
                   col_weights: np.ndarray | None = None) -> float:
    block_residual = residual[br:br + 128, bc:bc + 128]
    if row_weights is not None:
        block_residual = block_residual * np.sqrt(row_weights[br:br + 128])[:, None]
    if col_weights is not None:
        block_residual = block_residual * np.sqrt(col_weights[bc:bc + 128])[None, :]
    left_t = left.T if left.ndim == 2 else left.transpose(0, 2, 1)
    right_t = right.T if right.ndim == 2 else right.transpose(0, 2, 1)
    g = left_t @ block_residual @ right_t
    ad = a @ delta
    db = delta @ b
    return float(2 * np.sum(g * delta) + np.sum(ad * db))


def weighted_direction(original: np.ndarray, full_states: np.ndarray, short_states: np.ndarray,
                       full_tiles: np.ndarray, short_tiles: np.ndarray, selection: np.ndarray,
                       suh: np.ndarray, svh: np.ndarray, cache: list[dict], start_full: bool,
                       row_weights: np.ndarray | None, col_weights: np.ndarray | None,
                       block_workers: int = 1) -> dict:
    rows, cols = original.shape
    states = full_states.copy() if start_full else short_states.copy()
    tiles = full_tiles.copy() if start_full else short_tiles.copy()
    public = inverse_regularize(untile(tiles, rows, cols), suh, svh)
    residual = public.astype(np.float64) - original.astype(np.float64)
    if block_workers < 1:
        raise ValueError("block_workers must be positive")

    def refine_block(block: dict) -> int:
        br, bc = block["br"], block["bc"]
        left, right, a, b = block["left"], block["right"], block["a"], block["b"]
        accepted = 0
        for position, tile in enumerate(block["indices"]):
            if np.array_equal(states[tile], short_states[tile] if start_full else full_states[tile]):
                continue
            row = int((tile // (cols // 16)) * 16)
            col = int((tile % (cols // 16)) * 16)
            delta = ((short_tiles[tile] - tiles[tile]) if start_full else
                     (full_tiles[tile] - tiles[tile])).reshape(16, 16).astype(np.float64)
            score = weighted_score(residual, block.get("score_left", left)[position], right[position],
                                   a[position], b[position], delta, br, bc, row_weights, col_weights)
            if score < -1e-12:
                states[tile] = short_states[tile] if start_full else full_states[tile]
                tiles[tile] = short_tiles[tile] if start_full else full_tiles[tile]
                residual[br:br + 128, bc:bc + 128] += left[position] @ delta @ right[position]
                accepted += 1
        return accepted

    if block_workers == 1:
        accepted = sum(refine_block(block) for block in cache)
    else:
        with ThreadPoolExecutor(max_workers=block_workers) as executor:
            accepted = sum(executor.map(refine_block, cache))
    public = inverse_regularize(untile(tiles, rows, cols), suh, svh)
    delta = public.astype(np.float64) - original.astype(np.float64)
    if row_weights is not None:
        delta = delta * np.sqrt(row_weights)[:, None]
    if col_weights is not None:
        delta = delta * np.sqrt(col_weights)[None, :]
    return {"states": states, "tiles": tiles, "public": public,
            "weighted_sse": float(np.sum(delta * delta)), "accepted": accepted}


def all_weighted_deltas(residual: np.ndarray, baseline_tiles: np.ndarray, alternatives: np.ndarray,
                        cache: list[dict], row_weights: np.ndarray | None,
                        col_weights: np.ndarray | None = None) -> np.ndarray:
    output = np.empty((len(baseline_tiles), len(alternatives)), dtype=np.float64)
    for block in cache:
        br, bc = block["br"], block["bc"]
        indices = block["indices"]
        block_residual = residual[br:br + 128, bc:bc + 128]
        if row_weights is not None:
            block_residual = block_residual * np.sqrt(row_weights[br:br + 128])[:, None]
        if col_weights is not None:
            block_residual = block_residual * np.sqrt(col_weights[bc:bc + 128])[None, :]
        left = block.get("score_left", block["left"]).transpose(0, 2, 1)
        right = block["right"].transpose(0, 2, 1)
        g = left @ block_residual @ right
        delta = (alternatives[:, indices] - baseline_tiles[indices][None, :]).transpose(1, 0, 2)
        delta = delta.reshape(len(indices), len(alternatives), 16, 16).astype(np.float64)
        ad = block["a"][:, None, :, :] @ delta
        db = delta @ block["b"][:, None, :, :]
        output[indices] = (2 * np.sum(g[:, None, :, :] * delta, axis=(2, 3)) +
                           np.sum(ad * db, axis=(2, 3)))
    return output


def select_states(original: np.ndarray, full_states: np.ndarray, short_states: np.ndarray,
                  full_tiles: np.ndarray, short_tiles: np.ndarray, selection: np.ndarray,
                  suh: np.ndarray, svh: np.ndarray, cache: list[dict],
                  row_weights: np.ndarray | None, col_weights: np.ndarray | None,
                  baseline_states: np.ndarray | None = None, baseline_tiles: np.ndarray | None = None,
                  block_workers: int = 1, guard_original_mse: bool = True,
                  guard_proxy: bool = True) -> dict:
    forward = weighted_direction(original, full_states, short_states, full_tiles, short_tiles,
                                 selection, suh, svh, cache, True, row_weights, col_weights, block_workers)
    chosen = forward
    chosen["direction"] = "full_to_short"
    chosen["accepted_full_to_short"] = forward["accepted"]
    chosen["accepted_short_to_full"] = 0
    if (baseline_states is not None or baseline_tiles is not None) and (guard_proxy or guard_original_mse):
        if baseline_states is None or baseline_tiles is None:
            raise ValueError("baseline states and tiles must be supplied together")
        public = inverse_regularize(untile(baseline_tiles, *original.shape), suh, svh)
        baseline_delta = public.astype(np.float64) - original.astype(np.float64)
        delta = baseline_delta
        if row_weights is not None:
            delta = delta * np.sqrt(row_weights)[:, None]
        if col_weights is not None:
            delta = delta * np.sqrt(col_weights)[None, :]
        baseline_sse = float(np.sum(delta * delta))
        if guard_original_mse:
            candidate_delta = chosen["public"].astype(np.float64) - original.astype(np.float64)
            original_mse_regressed = (float(np.sum(baseline_delta * baseline_delta)) <=
                                      float(np.sum(candidate_delta * candidate_delta)))
        if ((guard_proxy and baseline_sse <= chosen["weighted_sse"]) or
                (guard_original_mse and original_mse_regressed)):
            chosen = {"states": baseline_states.copy(), "tiles": baseline_tiles.copy(), "public": public,
                      "weighted_sse": baseline_sse, "accepted": 0, "direction": "baseline",
                      "accepted_full_to_short": 0, "accepted_short_to_full": 0}
    return chosen


def downstream_refinement(role: dict, selection: np.ndarray, states: np.ndarray, tiles: np.ndarray,
                          full_states: np.ndarray, short_states: np.ndarray,
                          full_tiles: np.ndarray, short_tiles: np.ndarray,
                          down_original: np.ndarray | None, block_workers: int = 1,
                          guard_original_mse: bool = True, cache_workers: int | None = None,
                          guard_proxy: bool = True) -> dict:
    tile_indices = np.arange(len(selection))
    row_weights = normalized_mean_square(down_original, axis=0) if role["role"] in ("gate", "up") else None
    cache = build_weighted_cache(role["suh"], role["svh"], *role["original"].shape, row_weights, None,
                                 workers=block_workers if cache_workers is None else cache_workers)
    return select_states(role["original"], full_states[selection, tile_indices],
                         short_states[selection, tile_indices], full_tiles[selection, tile_indices],
                         short_tiles[selection, tile_indices], selection, role["suh"], role["svh"], cache,
                         row_weights, None, states, tiles, block_workers=block_workers,
                         guard_original_mse=guard_original_mse, guard_proxy=guard_proxy)


def output_metrics(reference: np.ndarray, restored: np.ndarray) -> dict:
    reference64 = reference.astype(np.float64)
    restored64 = restored.astype(np.float64)
    delta = restored64 - reference64
    return {"relative_mse": float(np.sum(delta * delta) / np.sum(reference64 * reference64)),
            "cosine": float(np.sum(reference64 * restored64) /
                            np.sqrt(np.sum(reference64 * reference64) * np.sum(restored64 * restored64)))}


def silu(values: np.ndarray) -> np.ndarray:
    return values / (1 + np.exp(-values))


def weight_metrics(original: np.ndarray, restored: np.ndarray) -> dict:
    return reconstruction_metrics(original, restored)


def main() -> None:
    parser = argparse.ArgumentParser(description="Data-free fixed-rate full-to-short proxy ablation")
    parser.add_argument("--index", type=int, choices=(12051, 8298, 1001, 7003))
    parser.add_argument("--role", choices=("gate", "up", "down"))
    parser.add_argument("--objective", choices=("identity", "input_diag", "downstream", "downstream_gate_up", "downstream_proxy_only"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "datafree-proxy-ablation.json")
    parser.add_argument("--baseline-template", default="alternative-codec-v2-combined-fixed-full-{index}-{role}-fixed.bin")
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--save-streams", action="store_true",
                        help="Persist every guarded variant in complete-experiment mode")
    args = parser.parse_args()
    if args.role is not None and args.objective is None:
        parser.error("--role requires --objective")
    if args.role is not None and args.index is None:
        parser.error("single-cell runs require --index")
    indices = [args.index] if args.index is not None else [12051, 8298]
    roles_to_run = [args.role] if args.role is not None else ["gate", "up", "down"]
    objectives_to_run = [args.objective] if args.objective is not None else ["identity", "input_diag", "downstream"]
    output = {
        "method": "Data-free fixed-rate full-to-short path ablation with exact blockwise weighted errors",
        "indices": indices,
        "rates": RATES.tolist(),
        "floor_rule": "max(mean_square / mean(mean_square), 0.1)",
        "objectives": {
            "identity": "Original-weight MSE; identity input covariance",
            "input_diag": "Normalized original-column mean-square diagonal input covariance",
            "downstream": "Gate/up output-channel importance from down input-column mean-square; down uses identity",
            "downstream_gate_up": "The same gate/up output-channel importance, preserving the down stream exactly",
            "downstream_proxy_only": "The downstream proxy must improve; original-weight MSE may regress",
        },
        "evaluation_inputs": "np.random.default_rng(90211 + index).standard_normal((512,2304), dtype=np.float32)",
        "activation_calibration": False,
        "text_calibration": False,
        "router_calibration": False,
        "hessian_fisher_calibration": False,
        "end_to_end_calibration": False,
        "custom_tables_used": False,
        "selection_guard": {
            "proxy_objective_must_improve": True,
            "original_weight_mse_must_not_worsen": args.objective != "downstream_proxy_only",
            "proxy_only_original_weight_mse_may_regress": args.objective == "downstream_proxy_only",
            "serialized_bytes_must_not_increase": True,
        },
        "results": [],
    }
    model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    fixed_codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                                for rate in RATES])
    short_encoder = TileEncoder(1, "cuda")
    short_cpu_encoder = TileEncoder(24, "cpu")
    for index in indices:
        loaded = load_expert(model, offset, cache_directory(28), index, 28, True)
        roles = {role["role"]: role for role in loaded}
        originals = {name: role["original"] for name, role in roles.items()}
        baselines = {}
        variants = {name: {} for name in roles}
        role_rows = []
        x = np.random.default_rng(90211 + index).standard_normal((512, 2304), dtype=np.float32)
        gate_original = x @ originals["gate"].T
        up_original = x @ originals["up"].T
        hidden_original = silu(gate_original) * up_original
        expert_original = hidden_original @ originals["down"].T
        for role_name in roles_to_run:
            role = roles[role_name]
            rows, cols = role["original"].shape
            baseline_path = ROOT / "results" / args.baseline_template.format(index=index, role=role_name)
            baseline_stream = baseline_path.read_bytes()
            baseline = decode_custom_stream(baseline_stream, RATES, rows, cols, fixed_codebooks)
            baseline_scale_bytes = int.from_bytes(baseline_stream[:4], "little")
            baseline_scale_payload = baseline_stream[-baseline_scale_bytes:]
            baselines[role_name] = baseline["public"]
            np.testing.assert_array_equal(baseline["suh"], role["suh"])
            np.testing.assert_array_equal(baseline["svh"], role["svh"])
            selection = baseline["selection"]
            flags = baseline["custom"]
            full_states = []
            short_states = []
            full_tiles = []
            short_tiles = []
            parity = []
            permuted = role["tiles"][:, tensor_core_perm()]
            for rate in RATES:
                cuda_full = encode_full_cuda(permuted, int(rate), 64, 1)
                cpu_full = encode_full_cpu(permuted[:16], int(rate), 64, 4)
                np.testing.assert_array_equal(cuda_full[:16], cpu_full)
                short_packed, _ = short_encoder.encode(role["tiles"], int(rate), reconstruct=False)
                short_cpu_packed, _ = short_cpu_encoder.encode(role["tiles"][:16], int(rate), reconstruct=False)
                np.testing.assert_array_equal(short_packed[:16], short_cpu_packed)
                cuda_short = tile_codewords(short_packed, int(rate))
                full_states.append(cuda_full)
                short_states.append(cuda_short)
                full_tiles.append(decode_states(cuda_full, int(rate)))
                short_tiles.append(decode_states(cuda_short, int(rate)))
                parity.append({"rate_n": int(rate), "full_short_cuda_parity": True})
            full_states = np.asarray(full_states)
            short_states = np.asarray(short_states)
            full_tiles = np.asarray(full_tiles)
            short_tiles = np.asarray(short_tiles)
            option_indices = selection
            full_selected = full_states[option_indices, np.arange(len(selection))]
            short_selected = short_states[option_indices, np.arange(len(selection))]
            full_selected_tiles = full_tiles[option_indices, np.arange(len(selection))]
            short_selected_tiles = short_tiles[option_indices, np.arange(len(selection))]
            row_weights = None
            col_weights = None
            objective_weights = {}
            for objective in objectives_to_run:
                if objective == "input_diag":
                    col_weights = normalized_mean_square(role["original"], axis=0)
                elif objective in ("downstream", "downstream_gate_up", "downstream_proxy_only") and role_name in ("gate", "up"):
                    row_weights = normalized_mean_square(originals["down"], axis=0)
                else:
                    row_weights = None
                objective_weights[objective] = (row_weights, col_weights)
                row_weights = None
                col_weights = None
            baseline_row = {
                "index": index,
                "role": role_name,
                "baseline_bytes": len(baseline_stream),
                "baseline_stream_sha256": hashlib.sha256(baseline_stream).hexdigest(),
                "baseline_weight_metrics": weight_metrics(role["original"], baseline["public"]),
                "cuda_parity": parity,
                "variants": {},
            }
            for objective, (row_weights, col_weights) in objective_weights.items():
                if objective == "downstream_gate_up" and role_name == "down":
                    chosen = {"states": baseline["states"], "tiles": baseline["tiles"],
                              "public": baseline["public"], "direction": "baseline",
                              "accepted_full_to_short": 0, "accepted_short_to_full": 0}
                else:
                    cache = build_weighted_cache(role["suh"], role["svh"], rows, cols, row_weights, col_weights)
                    chosen = select_states(role["original"], full_selected, short_selected,
                                           full_selected_tiles, short_selected_tiles, selection,
                                           role["suh"], role["svh"], cache, row_weights, col_weights,
                                           baseline["states"], baseline["tiles"],
                                           guard_original_mse=objective != "downstream_proxy_only")
                stream = serialize_with_scale_payload(chosen["states"], selection, flags, RATES,
                                                       baseline_scale_payload)
                if len(stream) != len(baseline_stream):
                    raise ValueError("variant changed total bytes")
                decoded = decode_custom_stream(stream, RATES, rows, cols, fixed_codebooks)
                np.testing.assert_array_equal(decoded["states"], chosen["states"])
                np.testing.assert_array_equal(decoded["public"], chosen["public"])
                np.testing.assert_array_equal(decoded["suh"], baseline["suh"])
                np.testing.assert_array_equal(decoded["svh"], baseline["svh"])
                variants[role_name][objective] = decoded["public"]
                candidate_weight_metrics = weight_metrics(role["original"], decoded["public"])
                variant_record = {
                    "weight_metrics": candidate_weight_metrics,
                    "bytes": len(stream),
                    "byte_identical": len(stream) == len(baseline_stream),
                    "decode_verified": True,
                    "scale_recovery_exact": True,
                    "stream_sha256": hashlib.sha256(stream).hexdigest(),
                    "direction": chosen["direction"],
                    "accepted": chosen["direction"] != "baseline",
                    "original_weight_mse_non_worse":
                        candidate_weight_metrics["relative_mse"] <= baseline_row["baseline_weight_metrics"]["relative_mse"],
                    "accepted_full_to_short": chosen["accepted_full_to_short"],
                    "accepted_short_to_full": chosen["accepted_short_to_full"],
                }
                if args.save_streams and args.role is None:
                    stream_path = args.output.parent / f"{args.output.stem}-{index}-{role_name}-{objective}-fixed.bin"
                    stream_path.parent.mkdir(parents=True, exist_ok=True)
                    stream_path.write_bytes(stream)
                    variant_record["stream_name"] = stream_path.name
                baseline_row["variants"][objective] = variant_record
            role_rows.append(baseline_row)
        if args.role is not None:
            stream_path = (args.stream if args.stream is not None else
                           ROOT / "results" / f"datafree-proxy-ablation-{index}-{args.role}-{args.objective}.bin")
            stream_path.parent.mkdir(parents=True, exist_ok=True)
            stream_path.write_bytes(stream)
            output["cell"] = {"index": index, "role": args.role, "objective": args.objective,
                              "variant_stream": str(stream_path)}
            output["results"].append({"index": index, "roles": role_rows})
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(output, indent=2) + "\n")
            print(json.dumps({"output": str(args.output), "cell": output["cell"]}, indent=2), flush=True)
            return
        direct = {}
        full_outputs = {}
        for role_name in ("gate", "up", "down"):
            direct[role_name] = {}
            for candidate in ("original", "baseline", *objectives_to_run):
                weights = originals[role_name] if candidate == "original" else (
                    baselines[role_name] if candidate == "baseline" else variants[role_name][candidate])
                if role_name in ("gate", "up"):
                    restored = x @ weights.T
                    reference = gate_original if role_name == "gate" else up_original
                else:
                    restored = hidden_original @ weights.T
                    reference = expert_original
                direct[role_name][candidate] = output_metrics(reference, restored)
        for candidate in ("original", "baseline", *objectives_to_run):
            gate = originals["gate"] if candidate == "original" else (
                baselines["gate"] if candidate == "baseline" else variants["gate"][candidate])
            up = originals["up"] if candidate == "original" else (
                baselines["up"] if candidate == "baseline" else variants["up"][candidate])
            down = originals["down"] if candidate == "original" else (
                baselines["down"] if candidate == "baseline" else variants["down"][candidate])
            hidden = silu(x @ gate.T) * (x @ up.T)
            restored = hidden @ down.T
            full_outputs[candidate] = output_metrics(expert_original, restored)
        output["results"].append({
            "index": index,
            "roles": role_rows,
            "direct_output_metrics": direct,
            "full_expert_output_metrics": full_outputs,
        })
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(path), "indices": output["indices"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
