from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from original_domain_search import hadamard_matrix


def build_operator_cache(suh: np.ndarray, svh: np.ndarray, rows: int, cols: int) -> list[dict]:
    h = hadamard_matrix()
    tile_cols = cols // 16
    cache = []
    h_columns = (np.arange(8)[:, None] * 16 + np.arange(16)[None, :]).ravel()
    for br in range(0, rows, 128):
        for bc in range(0, cols, 128):
            p = np.arange(64)
            indices = (br // 16 + p // 8) * tile_cols + bc // 16 + p % 8
            left = h[:, h_columns].reshape(128, 8, 16).transpose(1, 0, 2).copy()
            left = np.repeat(left, 8, axis=0)
            left *= suh[br:br + 128].astype(np.float64)[None, :, None]
            right = h[:, h_columns].reshape(128, 8, 16).transpose(1, 2, 0).copy()
            right = np.tile(right, (8, 1, 1))
            right *= svh[bc:bc + 128].astype(np.float64)[None, None, :]
            cache.append({
                "indices": indices,
                "left": left,
                "right": right,
                "a": left.transpose(0, 2, 1) @ left,
                "b": right @ right.transpose(0, 2, 1),
                "br": br,
                "bc": bc,
            })
    return cache


def cached_all_exact_option_deltas(residual: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                                   baseline_tiles: np.ndarray, alternatives: np.ndarray,
                                   cache: list[dict]) -> np.ndarray:
    rows, cols = residual.shape
    output = np.empty((len(baseline_tiles), len(alternatives)), dtype=np.float64)
    for block in cache:
        indices = block["indices"]
        left = block["left"]
        right = block["right"]
        a = block["a"]
        b = block["b"]
        br, bc = block["br"], block["bc"]
        g = left.transpose(0, 2, 1) @ residual[br:br + 128, bc:bc + 128] @ right.transpose(0, 2, 1)
        delta = (alternatives[:, indices] - baseline_tiles[indices][None, :]).transpose(1, 0, 2)
        delta = delta.reshape(64, len(alternatives), 16, 16).astype(np.float64)
        ad = a[:, None, :, :] @ delta
        db = delta @ b[:, None, :, :]
        output[indices] = (2 * np.sum(g[:, None, :, :] * delta, axis=(2, 3))
                           + np.sum(ad * db, axis=(2, 3)))
    return output


def _score_block(block: dict, residual: np.ndarray, baseline_tiles: np.ndarray,
                 alternatives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = block["indices"]
    left = block["left"]
    right = block["right"]
    a = block["a"]
    b = block["b"]
    br, bc = block["br"], block["bc"]
    g = left.transpose(0, 2, 1) @ residual[br:br + 128, bc:bc + 128] @ right.transpose(0, 2, 1)
    delta = (alternatives[:, indices] - baseline_tiles[indices][None, :]).transpose(1, 0, 2)
    delta = delta.reshape(64, len(alternatives), 16, 16).astype(np.float64)
    ad = a[:, None, :, :] @ delta
    db = delta @ b[:, None, :, :]
    scores = (2 * np.sum(g[:, None, :, :] * delta, axis=(2, 3))
              + np.sum(ad * db, axis=(2, 3)))
    return indices, scores


def parallel_all_exact_option_deltas(residual: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                                     baseline_tiles: np.ndarray, alternatives: np.ndarray,
                                     cache: list[dict], workers: int,
                                     executor: ThreadPoolExecutor | None = None) -> np.ndarray:
    output = np.empty((len(baseline_tiles), len(alternatives)), dtype=np.float64)
    if executor is None:
        with ThreadPoolExecutor(max_workers=workers) as owned:
            results = owned.map(lambda block: _score_block(block, residual, baseline_tiles, alternatives), cache)
            for indices, scores in results:
                output[indices] = scores
    else:
        results = executor.map(lambda block: _score_block(block, residual, baseline_tiles, alternatives), cache)
        for indices, scores in results:
            output[indices] = scores
    return output
