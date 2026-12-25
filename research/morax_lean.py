from __future__ import annotations

import numpy as np

from datafree_proxy_ablation import build_weighted_cache, normalized_mean_square, weighted_direction
from sparse_residual_v2_variable_rate import encode_rate_map


def refine(role: dict, down_original: np.ndarray, original_cache: list[dict], rates: np.ndarray,
           selection: np.ndarray, states: np.ndarray, tiles: np.ndarray, public: np.ndarray, metrics: dict,
           state_options: np.ndarray, tile_options: np.ndarray, reconstruct, deltas, optimize_selection,
           scale_payload: bytes, baseline_bytes: int, measure, workers: int = 8,
           cache_workers: int = 4, iterations: int = 2) -> dict:
    original = role["original"]
    rows, cols = original.shape
    tile_indices = np.arange(len(selection))
    row_weights = normalized_mean_square(down_original, axis=0) if role["role"] in ("gate", "up") else None
    downstream_cache = (original_cache if row_weights is None else
                        build_weighted_cache(role["suh"], role["svh"], rows, cols, row_weights, None,
                                             workers=cache_workers))
    full_states, short_states = state_options[:, 0], state_options[:, 1]
    full_tiles, short_tiles = tile_options[:, 0], tile_options[:, 1]
    full_selected = full_states[selection, tile_indices]
    short_selected = short_states[selection, tile_indices]
    full_selected_tiles = full_tiles[selection, tile_indices]
    short_selected_tiles = short_tiles[selection, tile_indices]
    baseline = {"states": states, "tiles": tiles, "public": public, "selection": selection, "metrics": metrics}

    def candidate(refined: dict, selected: np.ndarray) -> dict:
        return {**refined, "selection": selected, "metrics": measure(refined["public"])}

    downstream_raw = weighted_direction(original, full_selected, short_selected, full_selected_tiles, short_selected_tiles,
                                        selection, role["suh"], role["svh"], downstream_cache, True,
                                        row_weights, None, workers)
    downstream = candidate(downstream_raw, selection)
    identity_raw = weighted_direction(original, full_selected, short_selected, full_selected_tiles, short_selected_tiles,
                                      selection, role["suh"], role["svh"], original_cache, True,
                                      None, None, workers)
    identity = candidate(identity_raw, selection)
    joint = downstream
    history = []
    flags = np.zeros(len(selection), dtype=np.int64)
    flag_data = encode_rate_map(flags, 2)
    budget = baseline_bytes - 4 - len(scale_payload) - len(flag_data)
    for iteration in range(iterations):
        all_deltas = deltas(joint["tiles"], joint["public"], 2)
        paths = np.argmin(all_deltas, axis=2)
        best_deltas = np.min(all_deltas, axis=2)
        new_selection, _, rate_info = optimize_selection(best_deltas, rates, int(budget))
        selected_paths = paths[tile_indices, new_selection]
        new_states, new_tiles, new_public, new_metrics = reconstruct(new_selection, selected_paths)
        total_bytes = 4 + rate_info["sample_bytes"] + len(flag_data) + len(scale_payload)
        history.append({"iteration": iteration + 1, **new_metrics, "total_bytes": total_bytes,
                        "rate_counts": rate_info["rate_counts"], "slack_bytes": baseline_bytes - total_bytes})
        if total_bytes > baseline_bytes or new_metrics["sse"] >= joint["metrics"]["sse"] - 1e-12:
            break
        joint = {"states": new_states, "tiles": new_tiles, "public": new_public,
                 "selection": new_selection, "metrics": new_metrics}
    if np.array_equal(joint["selection"], selection):
        post = identity
        post_accepted = identity_raw["accepted"]
    else:
        selected = joint["selection"]
        post_raw = weighted_direction(original, full_states[selected, tile_indices], short_states[selected, tile_indices],
                                      full_tiles[selected, tile_indices], short_tiles[selected, tile_indices],
                                      selected, role["suh"], role["svh"], original_cache, True,
                                      None, None, workers)
        post = candidate(post_raw, selected)
        post_accepted = post_raw["accepted"]
    candidates = {"baseline": baseline, "downstream_forward": downstream,
                  "identity_forward": identity, "joint_mse": joint, "post_joint_identity": post}
    best_name = min(candidates, key=lambda name: candidates[name]["metrics"]["sse"])
    best = candidates[best_name]
    return {
        "states": best["states"], "tiles": best["tiles"], "public": best["public"], "selection": best["selection"],
        "report": {
            "algorithm": "lean_morax_mse",
            "selected_candidate": best_name,
            "bounded_baseline_metrics": metrics,
            "selected_metrics": best["metrics"],
            "downstream_accepted_tiles": downstream_raw["accepted"],
            "identity_accepted_tiles": identity_raw["accepted"],
            "post_identity_accepted_tiles": post_accepted,
            "joint_history": history,
            "joint_mse_metrics": joint["metrics"],
            "candidate_metrics": {name: value["metrics"] for name, value in candidates.items()},
            "byte_cap": baseline_bytes,
            "weight_only": True,
        },
    }
