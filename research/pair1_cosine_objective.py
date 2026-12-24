from __future__ import annotations

import time

import numpy as np

from ae_weight_screen import inverse_regularize, untile
from sparse_residual_v2_cached_scoring import build_operator_cache


def objective_metrics(original: np.ndarray, reconstructed: np.ndarray, cosine_weight: float) -> dict:
    reference = original.astype(np.float64)
    restored = reconstructed.astype(np.float64)
    delta = restored - reference
    energy = float(np.sum(reference * reference))
    mse = float(np.sum(delta * delta) / energy)
    cosine = float(np.sum(reference * restored) / np.sqrt(energy * float(np.sum(restored * restored))))
    return {"relative_mse": mse, "cosine": cosine, "objective": mse + cosine_weight * (1.0 - cosine)}


def select_normalized_tiles(role: dict, full_states: np.ndarray, short_states: np.ndarray,
                            full_tiles: np.ndarray, short_tiles: np.ndarray,
                            cosine_weight: float = 1.0) -> dict:
    if not np.isfinite(cosine_weight) or cosine_weight < 0:
        raise ValueError("cosine weight must be finite and nonnegative")
    original_tiles = role["tiles"].astype(np.float64)
    if original_tiles.shape != full_tiles.shape or original_tiles.shape != short_tiles.shape:
        raise ValueError("normalized tile shape mismatch")
    if full_states.shape != short_states.shape or full_states.shape != (len(original_tiles), 128):
        raise ValueError("normalized state shape mismatch")
    started = time.monotonic()
    reference_energy = np.sum(original_tiles * original_tiles, axis=1)

    def scores(tiles):
        values = tiles.astype(np.float64)
        delta = values - original_tiles
        mse = np.divide(np.sum(delta * delta, axis=1), reference_energy,
                        out=np.zeros(len(values)), where=reference_energy > 0)
        norm = np.sum(values * values, axis=1)
        denominator = np.sqrt(reference_energy * norm)
        cosine = np.divide(np.sum(original_tiles * values, axis=1), denominator,
                           out=np.ones(len(values)), where=denominator > 0)
        return mse + cosine_weight * (1.0 - np.clip(cosine, -1.0, 1.0))

    full_score = scores(full_tiles)
    short_score = scores(short_tiles)
    choose_full = full_score < short_score
    states = np.where(choose_full[:, None], full_states, short_states)
    tiles = np.where(choose_full[:, None], full_tiles, short_tiles)
    original = role["original"]
    rows, cols = original.shape
    public = inverse_regularize(untile(tiles, rows, cols), role["suh"], role["svh"])
    baseline_public = inverse_regularize(untile(short_tiles, rows, cols), role["suh"], role["svh"])
    baseline = objective_metrics(original, baseline_public, cosine_weight)
    result = objective_metrics(original, public, cosine_weight)
    return {
        "states": states,
        "tiles": tiles,
        "public": public,
        "baseline_relative_mse": baseline["relative_mse"],
        "baseline_cosine": baseline["cosine"],
        "baseline_objective": baseline["objective"],
        "relative_mse": result["relative_mse"],
        "cosine": result["cosine"],
        "objective": result["objective"],
        "cosine_weight": cosine_weight,
        "baseline_normalized_objective": float(np.mean(short_score)),
        "normalized_objective": float(np.mean(np.minimum(full_score, short_score))),
        "changed_tiles": int(np.count_nonzero(choose_full)),
        "selection_seconds": time.monotonic() - started,
    }


def select_states(role: dict, full_states: np.ndarray, short_states: np.ndarray,
                  full_tiles: np.ndarray, short_tiles: np.ndarray,
                  cosine_weight: float = 1.0, start_full: bool = False) -> dict:
    if not np.isfinite(cosine_weight) or cosine_weight < 0:
        raise ValueError("cosine weight must be finite and nonnegative")
    original = role["original"]
    rows, cols = original.shape
    if rows % 128 or cols % 128:
        raise ValueError("matrix dimensions must be multiples of 128")
    if full_states.shape != short_states.shape or full_states.ndim != 2 or full_states.shape[1] != 128:
        raise ValueError("expected matching full/short states [T,128]")
    if full_tiles.shape != short_tiles.shape or full_tiles.shape != (len(full_states), 256):
        raise ValueError("expected matching full/short tiles [T,256]")
    if len(full_states) != (rows // 16) * (cols // 16):
        raise ValueError("tile count does not match matrix geometry")

    started = time.monotonic()
    states = (full_states if start_full else short_states).copy()
    tiles = (full_tiles if start_full else short_tiles).copy()
    initial_states = states.copy()
    initial_tiles = tiles.copy()
    alternative_states = short_states if start_full else full_states
    alternative_tiles = short_tiles if start_full else full_tiles
    public = inverse_regularize(untile(tiles, rows, cols), role["suh"], role["svh"])
    baseline_public = public.copy()
    baseline = objective_metrics(original, public, cosine_weight)
    original64 = original.astype(np.float64)
    residual = public.astype(np.float64) - original64
    energy = float(np.sum(original64 * original64))
    sse = float(np.sum(residual * residual))
    dot = float(np.sum(original64 * public))
    norm = float(np.sum(public.astype(np.float64) ** 2))

    def objective(sse_value, dot_value, norm_value):
        return sse_value / energy + cosine_weight * (1.0 - dot_value / np.sqrt(energy * norm_value))

    current_objective = objective(sse, dot, norm)
    cache = build_operator_cache(role["suh"], role["svh"], rows, cols)
    accepted = 0
    for block in cache:
        ids = block["indices"]
        left, right, a, b = block["left"], block["right"], block["a"], block["b"]
        br, bc = block["br"], block["bc"]
        original_block = original64[br:br + 128, bc:bc + 128]
        residual_block = residual[br:br + 128, bc:bc + 128]
        public_block = original_block + residual_block
        old_block_sse = float(np.sum(residual_block * residual_block))
        old_block_dot = float(np.sum(original_block * public_block))
        old_block_norm = float(np.sum(public_block * public_block))
        deltas = (alternative_tiles[ids] - tiles[ids]).reshape(64, 16, 16).astype(np.float64)
        left_t = left.transpose(0, 2, 1)
        right_t = right.transpose(0, 2, 1)
        original_projection = left_t @ original_block @ right_t
        residual_projection = left_t @ residual_block @ right_t
        original_delta = np.sum(original_projection * deltas, axis=(1, 2))
        residual_delta = np.sum(residual_projection * deltas, axis=(1, 2))
        norm_delta = np.sum((a @ deltas) * (deltas @ b), axis=(1, 2))
        candidate_sse = sse + 2.0 * residual_delta + norm_delta
        candidate_dot = dot + original_delta
        candidate_norm = norm + 2.0 * (residual_delta + original_delta) + norm_delta
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = candidate_sse / energy + cosine_weight * (1.0 - candidate_dot / np.sqrt(energy * candidate_norm))
        improving = np.flatnonzero(scores < current_objective - 1e-15)
        best = int(np.argmin(scores))
        public_deltas = left @ deltas @ right

        def evaluate(choices):
            changed_block = public_block + np.sum(public_deltas[choices], axis=0)
            changed_residual = changed_block - original_block
            new_sse = sse - old_block_sse + float(np.sum(changed_residual * changed_residual))
            new_dot = dot - old_block_dot + float(np.sum(original_block * changed_block))
            new_norm = norm - old_block_norm + float(np.sum(changed_block * changed_block))
            return objective(new_sse, new_dot, new_norm), changed_residual, new_sse, new_dot, new_norm

        chosen = None
        if len(improving):
            evaluated = evaluate(improving)
            if evaluated[0] < current_objective:
                chosen = improving, evaluated
        if chosen is None and scores[best] < current_objective - 1e-15:
            indices = np.asarray([best])
            evaluated = evaluate(indices)
            if evaluated[0] < current_objective:
                chosen = indices, evaluated
        if chosen is not None:
            indices, (_, changed_residual, sse, dot, norm) = chosen
            states[ids[indices]] = alternative_states[ids[indices]]
            tiles[ids[indices]] = alternative_tiles[ids[indices]]
            residual[br:br + 128, bc:bc + 128] = changed_residual
            current_objective = objective(sse, dot, norm)
            accepted += len(indices)

    public = inverse_regularize(untile(tiles, rows, cols), role["suh"], role["svh"])
    result = objective_metrics(original, public, cosine_weight)
    if result["objective"] > baseline["objective"]:
        states = initial_states
        tiles = initial_tiles
        public = baseline_public
        result = baseline.copy()
        accepted = 0
    return {
        "states": states,
        "tiles": tiles,
        "public": public,
        "baseline_relative_mse": baseline["relative_mse"],
        "baseline_cosine": baseline["cosine"],
        "baseline_objective": baseline["objective"],
        "relative_mse": result["relative_mse"],
        "cosine": result["cosine"],
        "objective": result["objective"],
        "cosine_weight": cosine_weight,
        "accepted_tile_choices": accepted,
        "changed_tiles": int(np.count_nonzero(np.any(states != initial_states, axis=1))),
        "selection_seconds": time.monotonic() - started,
    }
