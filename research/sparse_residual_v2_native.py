from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from sparse_residual_v2_cached_scoring import _score_block as reference_score_block

_LIBRARY = None


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        path = Path(__file__).resolve().parents[1] / "build" / "research" / "libsparse_residual_v2_native.so"
        library = ctypes.CDLL(str(path))
        library.sparse_pack_states.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        library.sparse_pack_states.restype = ctypes.c_int
        library.sparse_lagrangian_selection.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                        ctypes.c_size_t, ctypes.c_int64, ctypes.c_void_p]
        library.sparse_lagrangian_selection.restype = None
        library.sparse_lagrangian_selection_workers.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                                 ctypes.c_size_t, ctypes.c_int64, ctypes.c_void_p,
                                                                 ctypes.c_int]
        library.sparse_lagrangian_selection_workers.restype = None
        library.sparse_repair_selection.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                    ctypes.c_size_t, ctypes.c_int64, ctypes.c_void_p]
        library.sparse_repair_selection.restype = ctypes.c_int
        library.sparse_inverse_regularize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        library.sparse_inverse_regularize.restype = ctypes.c_int
        library.sparse_score_block.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        library.sparse_score_block.restype = ctypes.c_int
        _LIBRARY = library
    return _LIBRARY


def pack_states(states: np.ndarray, rate_n: int, group_size: int) -> np.ndarray:
    states = np.ascontiguousarray(states, dtype=np.uint16)
    if states.ndim != 2 or states.shape[1] != 256 // group_size or group_size != 2:
        raise ValueError("invalid group states")
    output = np.empty((len(states), rate_n), dtype=np.uint16)
    result = _library().sparse_pack_states(states.ctypes.data, len(states), rate_n, output.ctypes.data)
    if result:
        raise RuntimeError(f"native packing returned {result}")
    return output


def lagrangian_selection(deltas: np.ndarray, rates: np.ndarray, target_words: int, workers: int = 1) -> np.ndarray:
    deltas = np.ascontiguousarray(deltas, dtype=np.float64)
    rates = np.ascontiguousarray(rates, dtype=np.int64)
    if deltas.ndim != 2 or rates.ndim != 1 or deltas.shape[1] != len(rates) or len(rates) < 2:
        raise ValueError("invalid deltas or rates")
    if not 1 <= workers <= 64:
        raise ValueError("invalid Lagrangian worker count")
    selection = np.empty(deltas.shape[0], dtype=np.int64)
    _library().sparse_lagrangian_selection_workers(deltas.ctypes.data, rates.ctypes.data,
                                                   deltas.shape[0], deltas.shape[1], target_words,
                                                   selection.ctypes.data, workers)
    return selection


def repair_selection(selection: np.ndarray, deltas: np.ndarray, rates: np.ndarray,
                     target_words: int) -> np.ndarray:
    deltas = np.ascontiguousarray(deltas, dtype=np.float64)
    rates = np.ascontiguousarray(rates, dtype=np.int64)
    selection = np.ascontiguousarray(selection, dtype=np.int64).copy()
    if deltas.ndim != 2 or rates.ndim != 1 or deltas.shape[1] != len(rates):
        raise ValueError("invalid deltas or rates")
    result = _library().sparse_repair_selection(deltas.ctypes.data, rates.ctypes.data,
                                                deltas.shape[0], deltas.shape[1], target_words, selection.ctypes.data)
    if result:
        raise AssertionError("native rate repair failed")
    return selection


def inverse_regularize(inner: np.ndarray, suh: np.ndarray, svh: np.ndarray, workers: int = 4) -> np.ndarray:
    inner = np.ascontiguousarray(inner, dtype=np.float32)
    suh = np.ascontiguousarray(suh, dtype=np.float16)
    svh = np.ascontiguousarray(svh, dtype=np.float16)
    if inner.ndim != 2 or inner.shape[0] % 128 or inner.shape[1] % 128:
        raise ValueError("inner matrix dimensions must be multiples of 128")
    rows, cols = inner.shape
    if suh.shape != (rows,) or svh.shape != (cols,) or not 1 <= workers <= 64:
        raise ValueError("invalid native inverse-regularization arguments")
    output = np.empty_like(inner)
    result = _library().sparse_inverse_regularize(inner.ctypes.data, suh.ctypes.data, svh.ctypes.data,
                                                  rows, cols, workers, output.ctypes.data)
    if result:
        raise RuntimeError(f"native inverse regularization returned {result}")
    return output


def score_block(block: dict, residual: np.ndarray, baseline_tiles: np.ndarray, alternatives: np.ndarray,
                output: np.ndarray) -> None:
    left = np.ascontiguousarray(block["left"], dtype=np.float64)
    right = np.ascontiguousarray(block["right"], dtype=np.float64)
    a = np.ascontiguousarray(block["a"], dtype=np.float64)
    b = np.ascontiguousarray(block["b"], dtype=np.float64)
    indices = np.ascontiguousarray(block["indices"], dtype=np.int64)
    residual = np.ascontiguousarray(residual, dtype=np.float64)
    baseline_tiles = np.ascontiguousarray(baseline_tiles, dtype=np.float32)
    alternatives = np.ascontiguousarray(alternatives, dtype=np.float32)
    if residual.ndim != 2 or residual.shape[0] % 128 or residual.shape[1] % 128:
        raise ValueError("invalid residual geometry")
    if baseline_tiles.ndim != 2 or baseline_tiles.shape[1] != 256 or alternatives.ndim != 3 or \
            alternatives.shape[1:] != baseline_tiles.shape or alternatives.shape[2] != 256:
        raise ValueError("invalid scoring tiles")
    tile_count = len(baseline_tiles)
    alternative_count = len(alternatives)
    if output.shape != (tile_count, alternative_count):
        raise ValueError("invalid scoring output")
    output = np.ascontiguousarray(output, dtype=np.float64)
    residual_address = residual.ctypes.data + 8 * (block["br"] * residual.shape[1] + block["bc"])
    result = _library().sparse_score_block(left.ctypes.data, right.ctypes.data, a.ctypes.data, b.ctypes.data,
                                           residual_address, residual.shape[1], baseline_tiles.ctypes.data,
                                           alternatives.ctypes.data, indices.ctypes.data, alternative_count,
                                           tile_count, output.ctypes.data)
    if result:
        raise RuntimeError(f"native block scoring returned {result}")


def parallel_score_blocks(cache: list[dict], residual: np.ndarray, baseline_tiles: np.ndarray,
                          alternatives: np.ndarray, executor) -> np.ndarray:
    output = np.empty((len(baseline_tiles), len(alternatives)), dtype=np.float64)
    results = executor.map(lambda block: reference_score_block(block, residual, baseline_tiles, alternatives), cache)
    for indices, scores in results:
        output[indices] = scores
    return output


def native_scoring_compatible() -> bool:
    from sparse_residual_v2_cached_scoring import _score_block, build_operator_cache
    from stq_datafree import all_tiles

    rng = np.random.default_rng(90210)
    residual = rng.standard_normal((128, 128))
    suh = (rng.standard_normal(128) * 0.03).astype(np.float16)
    svh = (rng.standard_normal(128) * 0.04).astype(np.float16)
    baseline = all_tiles(rng.standard_normal((128, 128)).astype(np.float32))
    alternatives = np.asarray([baseline] + [all_tiles(rng.standard_normal((128, 128)).astype(np.float32))
                                            for _ in range(9)])
    cache = build_operator_cache(suh, svh, 128, 128)
    output = np.empty((len(baseline), len(alternatives)))
    for block in cache:
        _, expected = _score_block(block, residual, baseline, alternatives)
        score_block(block, residual, baseline, alternatives, output)
        if not np.array_equal(output[block["indices"]], expected):
            return False
    return True
