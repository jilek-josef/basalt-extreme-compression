from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from stq import tensor_core_perm

_LIBRARY = None
_PERMUTATION = np.ascontiguousarray(tensor_core_perm(), dtype=np.int32)


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        path = Path(__file__).resolve().parents[1] / "build" / "research" / "libmorax_decode.so"
        library = ctypes.CDLL(str(path))
        library.morax_decode_states.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        library.morax_decode_states.restype = ctypes.c_int
        _LIBRARY = library
    return _LIBRARY


def decode_states(states: np.ndarray, rate_n: int, table: np.ndarray) -> np.ndarray:
    states = np.ascontiguousarray(states, dtype=np.uint16)
    table = np.ascontiguousarray(table, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 128 or table.shape != (65536, 2):
        raise ValueError("invalid MORAX decode inputs")
    output = np.empty((len(states), 256), dtype=np.float32)
    result = _library().morax_decode_states(states.ctypes.data, len(states), rate_n,
                                            table.ctypes.data, _PERMUTATION.ctypes.data, output.ctypes.data)
    if result:
        raise RuntimeError(f"CUDA decode returned {result}")
    return output
