#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from alternative_codec_v2_pair import PERMUTATION, decode_custom, encode_custom
from ae_weight_screen import cache_directory, inverse_regularize, load_expert, untile
from entropy_trellis_rates import block_sample
from fp4_entropy import EXPERT_WEIGHTS, EXPERTS, LAYERS, model_header
from full_pin_fast import decode_states, encode
from sparse_residual_v2_path_codec import decode_rate_map_prefix, serialize_stream
from sparse_residual_v2_variable_rate import (all_exact_option_deltas, encode_rate_map, exact_option_deltas,
                                               optimize_selection)
from stq import tile_codewords
from stq_datafree import TileEncoder, all_tiles

RATES = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
SHARED_BYTES = 5 * 262144
SHARED_BPW = 8 * SHARED_BYTES / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
SHARED_BYTES_PER_MATRIX = SHARED_BYTES / (LAYERS * EXPERTS)
search_executor = None
natural_encode = None
TARGET_BPW = None


def public_for_tiles(role: dict, ids: np.ndarray, restored: np.ndarray) -> np.ndarray:
    rows, cols = role["original"].shape
    if len(ids) == len(role["tiles"]):
        return inverse_regularize(untile(restored, rows, cols), role["suh"], role["svh"])
    modified = role["tiles"].copy()
    modified[ids] = restored
    return inverse_regularize(untile(modified, rows, cols), role["suh"], role["svh"])


def decode_baseline_sample(data: bytes, rates: np.ndarray, tile_count: int, rows: int, cols: int,
                           role: dict, ids: np.ndarray) -> dict:
    selection, position = decode_rate_map_prefix(data, tile_count, len(rates))
    states = np.empty((tile_count, 128), dtype=np.uint16)
    for tile, option in enumerate(selection):
        nbytes = 2 * int(rates[option])
        states[tile] = tile_codewords(np.frombuffer(data[position:position + nbytes], dtype="<u2")[None, :],
                                      int(rates[option]))[0]
        position += nbytes
    scale_bytes = 2 * (rows + cols)
    if position + scale_bytes != len(data):
        raise ValueError("baseline sample stream has missing or trailing bytes")
    suh = np.frombuffer(data[position:position + 2 * rows], dtype="<f2").copy()
    svh = np.frombuffer(data[position + 2 * rows:], dtype="<f2").copy()
    tiles = np.empty((tile_count, 256), dtype=np.float32)
    for option, rate in enumerate(rates):
        indices = np.flatnonzero(selection == option)
        if indices.size:
            tiles[indices] = decode_states(states[indices], int(rate))
    return {"selection": selection, "states": states, "tiles": tiles,
            "public": public_for_tiles(role, ids, tiles), "suh": suh, "svh": svh}


def region_metrics(selected: dict, public: np.ndarray) -> dict:
    ids = selected["ids"]
    original = selected["original64"]
    restored = all_tiles(public)[ids].ravel().astype(np.float64)
    delta = restored - original
    return {"relative_mse": float(delta @ delta / (original @ original)),
            "cosine": float(original @ restored / np.sqrt((original @ original) * (restored @ restored))),
            "sse": float(delta @ delta)}


def evaluate(role: dict, codebooks: np.ndarray, workers: int, allow_custom: bool, block_count: int,
             index: int, cache_dir: Path | None = None, stream_path: Path | None = None,
             state_refiner=None, allow_original_mse_regression: bool = False, lean_refiner=None,
             container_reserved_bytes: int = 0) -> dict:
    if block_count == 0:
        ids = np.arange(len(role["tiles"]), dtype=np.int64)
        selected = {"tiles": role["tiles"], "ids": ids,
                    "original": all_tiles(role["original"])[ids].ravel()}
    else:
        selected = block_sample(role, block_count)
    selected["original64"] = selected["original"].astype(np.float64)
    original64 = role["original"].astype(np.float64)
    shared_bytes = SHARED_BYTES if allow_custom else 0
    shared_bytes_per_matrix = SHARED_BYTES_PER_MATRIX if allow_custom else 0.0
    representations = 3 if allow_custom else 2
    ids = selected["ids"]
    rows, cols = role["original"].shape
    tile_count = len(ids)
    short_encoder = TileEncoder(workers, "cpu")
    source_tiles = role["tiles"][ids]
    full_function = natural_encode or encode
    full_input = source_tiles if natural_encode is not None else source_tiles[:, PERMUTATION]
    permuted_tiles = source_tiles[:, PERMUTATION] if allow_custom and natural_encode is not None else full_input
    state_options, tile_options = [], []
    for option, rate in enumerate(RATES):
        cache_path = (cache_dir / f"alternative_codec_v2_combined_options_{index}_{role['role']}_{rate}.npz"
                      if cache_dir is not None and block_count == 0 else None)
        if cache_path is not None and cache_path.exists():
            cached = np.load(cache_path)
            state_option = cached["states"]
            tile_option = cached["tiles"]
            expected_representations = 3 if allow_custom else 2
            if state_option.shape != (expected_representations, tile_count, 128) or \
                    tile_option.shape != (expected_representations, tile_count, 256):
                raise ValueError(f"invalid cached option shape for expert {index}, rate {rate}")
        else:
            if search_executor is not None:
                full_future = search_executor.submit(full_function, full_input, int(rate), 64, workers)
                short_packed, _ = short_encoder.encode(source_tiles, int(rate), reconstruct=False)
                full_states = full_future.result()
            else:
                full_states = full_function(full_input, int(rate), 64, workers)
                short_packed, _ = short_encoder.encode(source_tiles, int(rate), reconstruct=False)
            short_states = tile_codewords(short_packed, int(rate))
            custom_states = (encode_custom(permuted_tiles, int(rate),
                                           codebooks[option].astype(np.float32), 64, workers)
                             if allow_custom else full_states)
            if allow_custom:
                state_option = np.stack((full_states, short_states, custom_states))
                tile_option = np.stack((decode_states(full_states, int(rate)),
                                        decode_states(short_states, int(rate)),
                                        decode_custom(custom_states, codebooks[option].astype(np.float32))))
            else:
                state_option = np.stack((full_states, short_states))
                tile_option = np.stack((decode_states(full_states, int(rate)),
                                        decode_states(short_states, int(rate))))
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_path, states=state_option, tiles=tile_option)
        state_options.append(state_option)
        tile_options.append(tile_option)
        print(json.dumps({"index": index, "rate_n": int(rate), "representation_ready": True}), flush=True)
    state_options = np.asarray(state_options)
    tile_options = np.asarray(tile_options)
    tile_indices = np.arange(tile_count)

    def reconstruct(selection: np.ndarray, paths: np.ndarray):
        states = state_options[selection, paths, tile_indices]
        tiles = tile_options[selection, paths, tile_indices]
        public = public_for_tiles(role, ids, tiles)
        return states, tiles, public, region_metrics(selected, public)

    def deltas(current_tiles: np.ndarray, current_public: np.ndarray, representations: int,
               only: tuple[int, int] | None = None):
        residual = current_public.astype(np.float64) - original64
        if block_count == 0:
            alternatives = (tile_options[only[0], only[1]][None, :, :] if only is not None else
                            tile_options[:, :representations].reshape(-1, tile_count, 256))
            if only is not None:
                return all_exact_option_deltas(residual, role["suh"], role["svh"],
                                               current_tiles, alternatives).reshape(tile_count, 1, 1)
            return all_exact_option_deltas(residual, role["suh"], role["svh"],
                                           current_tiles, alternatives).reshape(tile_count, len(RATES), representations)
        if only is not None:
            output = np.empty(tile_count)
            for sample, tile_index in enumerate(ids):
                row = int((tile_index // (cols // 16)) * 16)
                col = int((tile_index % (cols // 16)) * 16)
                output[sample] = exact_option_deltas(residual, role["suh"], role["svh"], row, col,
                                                      current_tiles[sample], tile_options[only][None, sample])[0]
            return output.reshape(tile_count, 1, 1)
        output = np.empty((tile_count, len(RATES), representations))
        for sample, tile_index in enumerate(ids):
            row = int((tile_index // (cols // 16)) * 16)
            col = int((tile_index % (cols // 16)) * 16)
            for ri in range(len(RATES)):
                for path in range(representations):
                    output[sample, ri, path] = exact_option_deltas(
                        residual, role["suh"], role["svh"], row, col,
                        current_tiles[sample], tile_options[ri, path, sample][None, :])[0]
        return output

    base_option = len(RATES) // 2
    starts = []
    for start_path, other_path in ((0, 1), (1, 0)):
        initial_selection = np.full(tile_count, base_option, dtype=np.int64)
        initial_paths = np.full(tile_count, start_path, dtype=np.int64)
        _, current_tiles, current_public, _ = reconstruct(initial_selection, initial_paths)
        change = deltas(current_tiles, current_public, 2, (base_option, other_path))[:, 0, 0]
        initial_paths[change < 0] = other_path
        starts.append(reconstruct(initial_selection, initial_paths))
    states, tiles, public, metrics = min(starts, key=lambda item: item[3]["sse"])
    selection = np.full(tile_count, base_option, dtype=np.int64)
    paths = np.full(tile_count, int(np.argmin([start[3]["sse"] for start in starts])), dtype=np.int64)
    baseline_history = []
    unchanged_deltas = None
    for iteration in range(4):
        all_deltas = deltas(tiles, public, 2)
        new_paths = np.argmin(all_deltas, axis=2)
        new_selection, _, rate_info = optimize_selection(np.min(all_deltas, axis=2), RATES)
        selected_paths = new_paths[tile_indices, new_selection]
        new_states, new_tiles, new_public, new_metrics = reconstruct(new_selection, selected_paths)
        baseline_history.append({"iteration": iteration + 1, **new_metrics, "slack_bytes": rate_info["slack_bytes"]})
        if new_metrics["sse"] >= metrics["sse"] - 1e-12:
            unchanged_deltas = all_deltas
            break
        states, tiles, public, metrics = new_states, new_tiles, new_public, new_metrics
        selection, paths = new_selection, selected_paths
    baseline_stream = serialize_stream(states, selection, RATES, role["suh"], role["svh"])
    baseline_decoded = decode_baseline_sample(baseline_stream, RATES, tile_count, rows, cols, role, ids)
    np.testing.assert_array_equal(baseline_decoded["states"], states)
    np.testing.assert_array_equal(baseline_decoded["tiles"], tiles)
    np.testing.assert_array_equal(baseline_decoded["public"], public)
    baseline_bytes = len(baseline_stream)
    if TARGET_BPW is not None:
        baseline_bytes = min(baseline_bytes, int(np.floor(selected["original"].size * TARGET_BPW / 8)))
    baseline_bytes -= container_reserved_bytes
    if baseline_bytes <= 0:
        raise ValueError("container reservation leaves no payload budget")
    baseline_metrics = region_metrics(selected, public)
    scale_payload = role.get("scale_payload")
    if scale_payload is None:
        scale_payload = zlib.compress(role["suh"].astype("<f2").tobytes() + role["svh"].astype("<f2").tobytes(), 9)
    initial_flags = (paths == 2).astype(np.int64)
    initial_stream = serialize_custom_stream(states, selection, initial_flags, RATES, role["suh"], role["svh"],
                                             scale_payload=scale_payload)
    have_bounded_candidate = len(initial_stream) + shared_bytes_per_matrix <= baseline_bytes
    candidate_history = []
    for iteration in range(3):
        if unchanged_deltas is not None:
            all_deltas = unchanged_deltas
            unchanged_deltas = None
        else:
            all_deltas = deltas(tiles, public, representations)
        new_paths = np.argmin(all_deltas, axis=2)
        best_deltas = np.min(all_deltas, axis=2)
        for _ in range(6):
            new_selection, _, rate_info = optimize_selection(best_deltas, RATES, int(baseline_bytes))
            selected_paths = new_paths[tile_indices, new_selection]
            custom_flags = (selected_paths == 2).astype(np.int64)
            flag_data = encode_rate_map(custom_flags, 2)
            budget = baseline_bytes - shared_bytes_per_matrix - len(scale_payload) - 4 - len(flag_data)
            new_selection, _, rate_info = optimize_selection(best_deltas, RATES, int(budget))
        selected_paths = new_paths[tile_indices, new_selection]
        custom_flags = (selected_paths == 2).astype(np.int64)
        flag_data = encode_rate_map(custom_flags, 2)
        new_states, new_tiles, new_public, new_metrics = reconstruct(new_selection, selected_paths)
        total_bytes = 4 + rate_info["sample_bytes"] + len(flag_data) + len(scale_payload) + shared_bytes_per_matrix
        candidate_history.append({"iteration": iteration + 1, **new_metrics,
                                  "custom_tiles": int(custom_flags.sum()), "total_accounted_bytes": total_bytes,
                                  "flag_map_bytes": len(flag_data)})
        if total_bytes > baseline_bytes or (have_bounded_candidate and new_metrics["sse"] >= metrics["sse"] - 1e-12):
            break
        states, tiles, public, metrics = new_states, new_tiles, new_public, new_metrics
        selection, paths = new_selection, selected_paths
        have_bounded_candidate = True
    if not have_bounded_candidate:
        raise RuntimeError("no candidate fits the hard byte cap")
    custom_flags = (paths == 2).astype(np.int64)
    refinement_report = None
    unrefined_stream = None
    if lean_refiner is not None:
        if block_count != 0 or allow_custom or state_refiner is not None:
            raise ValueError("lean refinement requires a complete fixed-table matrix and no other refiner")
        bounded_metrics = metrics
        refined = lean_refiner(role=role, rates=RATES, codebooks=codebooks, selection=selection,
                               states=states, tiles=tiles, public=public, metrics=metrics,
                               state_options=state_options, tile_options=tile_options,
                               reconstruct=reconstruct, deltas=deltas, optimize_selection=optimize_selection,
                               scale_payload=scale_payload, baseline_bytes=baseline_bytes,
                               measure=lambda candidate_public: region_metrics(selected, candidate_public))
        states, tiles, public = refined["states"], refined["tiles"], refined["public"]
        selection = refined["selection"]
        custom_flags = np.zeros(tile_count, dtype=np.int64)
        metrics = region_metrics(selected, public)
        if metrics["sse"] > bounded_metrics["sse"] + 1e-12:
            raise AssertionError("lean refinement regressed bounded original-weight MSE")
        refinement_report = refined["report"]
    if state_refiner is not None:
        if block_count != 0 or allow_custom:
            raise ValueError("state refinement requires a complete fixed-table matrix")
        unrefined_stream = serialize_custom_stream(states, selection, custom_flags, RATES, role["suh"], role["svh"],
                                                   scale_payload=scale_payload)
        unrefined_metrics = metrics
        refined = state_refiner(role=role, selection=selection, states=states, tiles=tiles,
                                full_states=state_options[:, 0], short_states=state_options[:, 1],
                                full_tiles=tile_options[:, 0], short_tiles=tile_options[:, 1])
        states, tiles, public = refined["states"], refined["tiles"], refined["public"]
        metrics = region_metrics(selected, public)
        if metrics["sse"] > unrefined_metrics["sse"] + 1e-12 and not allow_original_mse_regression:
            raise AssertionError("state refinement regressed original-weight MSE")
        refinement_report = {key: value for key, value in refined.items() if key not in ("states", "tiles", "public")}
    flag_data = encode_rate_map(custom_flags, 2)
    stream = serialize_custom_stream(states, selection, custom_flags, RATES, role["suh"], role["svh"],
                                     scale_payload=scale_payload)
    if unrefined_stream is not None and len(stream) != len(unrefined_stream):
        raise AssertionError("state refinement changed the stream byte count")
    decoded = decode_custom_stream(stream, RATES, rows, cols, codebooks, ids, role["tiles"])
    np.testing.assert_array_equal(decoded["states"], states)
    np.testing.assert_array_equal(decoded["tiles"], tiles)
    np.testing.assert_array_equal(decoded["public"], public)
    serialized_stream_path = None
    serialized_stream_sha256 = None
    if stream_path is not None:
        stream_path.parent.mkdir(parents=True, exist_ok=True)
        stream_path.write_bytes(stream)
        serialized_stream_path = str(stream_path)
        serialized_stream_sha256 = hashlib.sha256(stream).hexdigest()
    candidate_bytes = len(stream) + shared_bytes_per_matrix
    if candidate_bytes > baseline_bytes:
        raise AssertionError("candidate exceeds the hard byte cap")
    candidate_metrics = region_metrics(selected, decoded["public"])
    result = {"baseline_metrics": baseline_metrics, "baseline_bytes": baseline_bytes,
            "baseline_roundtrip": True, "baseline_history": baseline_history,
            "candidate_metrics": candidate_metrics, "candidate_stream_bytes": len(stream),
            "serialized_stream_path": serialized_stream_path, "serialized_stream_sha256": serialized_stream_sha256,
            "candidate_accounted_bytes": candidate_bytes, "candidate_roundtrip": True,
            "custom_tiles": int(custom_flags.sum()), "shared_codebook_bytes": shared_bytes,
            "shared_bpw": SHARED_BPW if allow_custom else 0.0, "scale_bytes": len(scale_payload),
            "raw_scale_bytes": role["suh"].nbytes + role["svh"].nbytes,
            "representation_map_bytes": len(flag_data), "allocation_history": candidate_history,
            "within_baseline_bytes": candidate_bytes <= baseline_bytes,
            "target_bpw": TARGET_BPW,
            "rate_alphabet": RATES.tolist(),
            "byte_cap": baseline_bytes,
            "fully_accounted_bounded_win": candidate_bytes <= baseline_bytes and
            candidate_metrics["sse"] < baseline_metrics["sse"]}
    if refinement_report is not None:
        result["state_refinement"] = refinement_report
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined PAIR1 with optional matched-rate custom pair tables")
    parser.add_argument("--indices", type=int, nargs="+", default=[12051, 8298])
    parser.add_argument("--roles", choices=("gate", "up", "down"), nargs="+", default=["gate"])
    parser.add_argument("--blocks", type=int, default=2, help="128x128 blocks per role; zero means the complete role")
    parser.add_argument("--representations", choices=("both", "fixed", "custom"), default="both")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cache-dir", type=Path, default=Path("research"))
    parser.add_argument("--output", type=Path, default=Path("results/alternative-codec-v2-combined-gate.json"))
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    model = root / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
    offset = model_header(model)["sections"]["experts"]["offset"]
    codebooks = np.load(root / "research" / "alternative_codec_v2_combined_codebooks.npy")
    output = {"method": "Matched-rate custom pair tables inside full/short variable-rate PAIR1 with charged representation maps",
              "shared_codebook_bytes": SHARED_BYTES, "shared_bpw": SHARED_BPW,
              "activation_calibration": False, "text_calibration": False, "routing_calibration": False,
              "hessian_fisher_calibration": False, "complete_matrices": args.blocks == 0, "results": []}
    enabled = [False, True] if args.representations == "both" else [args.representations == "custom"]
    for index in args.indices:
        roles = [role for role in load_expert(model, offset, cache_directory(28), index, 28, True)
                 if role["role"] in args.roles]
        for role in roles:
            for allow_custom in enabled:
                result = evaluate(role, codebooks, args.workers, allow_custom, args.blocks,
                                  index, args.cache_dir,
                                  args.output.with_name(f"{args.output.stem}-{'custom' if allow_custom else 'fixed'}.bin")
                                  if args.blocks == 0 else None)
                result.update({"index": index, "role": role["role"],
                               "representation": "fixed_short_custom" if allow_custom else "fixed_short_only"})
                output["results"].append(result)
                output["elapsed_seconds"] = time.monotonic() - started
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(output, indent=2) + "\n")
                print(json.dumps(result), flush=True)
    output["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "elapsed_seconds": output["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
