from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from stq import tensor_core_perm, tile_codewords

_LIBRARY = None


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        path = Path(__file__).resolve().parents[1] / "build" / "research" / "libsparse_residual_v2_fullpin.so"
        library = ctypes.CDLL(str(path))
        function = library.fullpin_encode_tiles
        function.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        function.restype = ctypes.c_int
        _LIBRARY = function
    return _LIBRARY


def encode(tiles: np.ndarray, rate_n: int, pin_pass: int = 64, workers: int = 1,
           device_input: np.ndarray | None = None) -> np.ndarray:
    tiles = np.ascontiguousarray(tiles, dtype=np.float32)
    if tiles.ndim != 2 or tiles.shape[1] != 256:
        raise ValueError("expected permuted tiles [T,256]")
    if not 1 <= pin_pass <= 64 or workers <= 0:
        raise ValueError("invalid pin pass or worker count")
    if device_input is None:
        device_input = np.empty_like(tiles)
    elif device_input.shape != tiles.shape or device_input.dtype != np.float32 or not device_input.flags.c_contiguous:
        raise ValueError("device workspace must match the float32 tile shape and be C-contiguous")
    packed = np.empty((len(tiles), rate_n), dtype=np.uint16)
    device_input[:, tensor_core_perm()] = tiles
    result = _library()(rate_n, device_input.ctypes.data, len(tiles), packed.ctypes.data, None,
                        workers, pin_pass)
    if result:
        raise RuntimeError(f"full-pin CUDA encoder returned {result}")
    return tile_codewords(packed, rate_n)



def encode_natural(tiles: np.ndarray, rate_n: int, pin_pass: int = 64, workers: int = 1) -> np.ndarray:
    tiles = np.ascontiguousarray(tiles, dtype=np.float32)
    if tiles.ndim != 2 or tiles.shape[1] != 256:
        raise ValueError("expected natural-layout tiles [T,256]")
    if not 1 <= pin_pass <= 64 or workers <= 0:
        raise ValueError("invalid pin pass or worker count")
    packed = np.empty((len(tiles), rate_n), dtype=np.uint16)
    result = _library()(rate_n, tiles.ctypes.data, len(tiles), packed.ctypes.data, None, workers, pin_pass)
    if result:
        raise RuntimeError(f"full-pin CUDA encoder returned {result}")
    return tile_codewords(packed, rate_n)
