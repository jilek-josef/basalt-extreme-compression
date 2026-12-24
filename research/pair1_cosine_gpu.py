from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numpy as np

from ae_weight_screen import untile
from pair1_cosine_objective import objective_metrics
from sparse_residual_v2_native import inverse_regularize as native_inverse_regularize
from stq import pair_decode, tensor_core_perm

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "build" / "research" / "libpair1_cosine_gpu.so"
_LIBRARY = None
_TABLE = None
_PERMUTATION = None


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        library = ctypes.CDLL(str(LIBRARY))
        function = library.pair1_cosine_select
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double,
                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        function.restype = ctypes.c_int
        _LIBRARY = function
    return _LIBRARY


def select_normalized_cuda(role: dict, full_states: np.ndarray, short_states: np.ndarray,
                           cosine_weight: float = 1.0, table: np.ndarray | None = None,
                           permutation: np.ndarray | None = None) -> dict:
    global _TABLE, _PERMUTATION
    if not np.isfinite(cosine_weight) or cosine_weight < 0:
        raise ValueError("cosine weight must be finite and nonnegative")
    original = np.ascontiguousarray(role["tiles"], dtype=np.float32)
    full = np.ascontiguousarray(full_states, dtype=np.uint16)
    short = np.ascontiguousarray(short_states, dtype=np.uint16)
    if original.ndim != 2 or original.shape[1] != 256 or full.shape != short.shape or full.shape != (len(original), 128):
        raise ValueError("invalid normalized tile or state shapes")
    if table is None:
        if _TABLE is None:
            _TABLE = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
        table = _TABLE
    if permutation is None:
        if _PERMUTATION is None:
            _PERMUTATION = tensor_core_perm().astype(np.int32)
        permutation = _PERMUTATION
    table = np.ascontiguousarray(table, dtype=np.float32)
    permutation = np.ascontiguousarray(permutation, dtype=np.int32)
    if table.shape != (65536, 2) or permutation.shape != (256,):
        raise ValueError("invalid PAIR1 table or permutation")
    w0 = np.ascontiguousarray(table[:, 0], dtype=np.float32)
    w1 = np.ascontiguousarray(table[:, 1], dtype=np.float32)
    inverse = np.ascontiguousarray(np.argsort(permutation), dtype=np.int32)
    selected_states = np.empty_like(full)
    selected_tiles = np.empty_like(original)
    full_scores = np.empty(len(original), dtype=np.float64)
    short_scores = np.empty(len(original), dtype=np.float64)
    changed = ctypes.c_int()
    started = time.monotonic()
    result = _library()(original.ctypes.data, full.ctypes.data, short.ctypes.data, len(original), cosine_weight,
                        w0.ctypes.data, w1.ctypes.data, permutation.ctypes.data, inverse.ctypes.data,
                        selected_states.ctypes.data, selected_tiles.ctypes.data, full_scores.ctypes.data,
                        short_scores.ctypes.data, ctypes.byref(changed))
    if result:
        raise RuntimeError(f"CUDA normalized selection returned {result}")
    cuda_seconds = time.monotonic() - started
    rows, cols = role["original"].shape
    public_started = time.monotonic()
    public = native_inverse_regularize(untile(selected_tiles, rows, cols), role["suh"], role["svh"], workers=4)
    public_seconds = time.monotonic() - public_started
    baseline_started = time.monotonic()
    if "pair1_relative_mse" in role and "pair1_cosine" in role:
        baseline_mse = float(role["pair1_relative_mse"])
        baseline_cosine = float(role["pair1_cosine"])
        baseline = {"relative_mse": baseline_mse, "cosine": baseline_cosine,
                    "objective": baseline_mse + cosine_weight * (1.0 - baseline_cosine)}
    else:
        restored = np.empty((len(short_states), 256), dtype=np.float32)
        restored[:, permutation] = table[short_states].reshape(len(short_states), 256)
        baseline_public = native_inverse_regularize(untile(restored, rows, cols), role["suh"], role["svh"], workers=4)
        baseline = objective_metrics(role["original"], baseline_public, cosine_weight)
    baseline_seconds = time.monotonic() - baseline_started
    metrics_started = time.monotonic()
    result = objective_metrics(role["original"], public, cosine_weight)
    metrics_seconds = time.monotonic() - metrics_started
    return {
        "states": selected_states,
        "tiles": selected_tiles,
        "public": public,
        "baseline_relative_mse": baseline["relative_mse"],
        "baseline_cosine": baseline["cosine"],
        "baseline_objective": baseline["objective"],
        "relative_mse": result["relative_mse"],
        "cosine": result["cosine"],
        "objective": result["objective"],
        "cosine_weight": cosine_weight,
        "baseline_normalized_objective": float(np.mean(short_scores)),
        "normalized_objective": float(np.mean(np.minimum(full_scores, short_scores))),
        "changed_tiles": changed.value,
        "full_scores": full_scores,
        "short_scores": short_scores,
        "profile_seconds": {"cuda_call": cuda_seconds, "selected_public": public_seconds,
                            "baseline_public_and_metrics": baseline_seconds, "selected_metrics": metrics_seconds},
        "selection_seconds": time.monotonic() - started,
    }
