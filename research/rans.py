from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

RANS_L = 1 << 23
_FAST = None


def _load_fast():
    global _FAST
    if _FAST is not None:
        return _FAST
    path = Path(__file__).resolve().parents[1] / "build" / "research" / "libfp4ecr_fast.so"
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        _FAST = False
        return _FAST
    lib.fp4_rans_encode_static.restype = ctypes.c_size_t
    lib.fp4_rans_encode_static.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.fp4_rans_encode_context.restype = ctypes.c_size_t
    lib.fp4_rans_encode_context.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                           ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    _FAST = lib
    return lib


def _fast_encode(symbols, contexts, freq, cumulative, precision, static):
    lib = _load_fast()
    if not lib:
        return None
    symbols = np.ascontiguousarray(symbols, dtype=np.uint16)
    freq = np.ascontiguousarray(freq, dtype=np.uint32)
    cumulative = np.ascontiguousarray(cumulative, dtype=np.uint32)
    capacity = 4 + 3 * symbols.size
    out = (ctypes.c_uint8 * capacity)()
    if static:
        result = lib.fp4_rans_encode_static(symbols.ctypes.data, symbols.size, freq.ctypes.data, cumulative.ctypes.data,
                                           precision, out, capacity)
    else:
        contexts = np.ascontiguousarray(contexts, dtype=np.uint16)
        result = lib.fp4_rans_encode_context(symbols.ctypes.data, contexts.ctypes.data, symbols.size, freq.ctypes.data,
                                            cumulative.ctypes.data, precision, out, capacity)
    if result == 0:
        raise RuntimeError("C++ rANS encoder rejected the stream")
    return bytes(out[:result])


def normalize_frequencies(counts: np.ndarray, precision: int = 12) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("counts must be a nonempty one-dimensional nonnegative histogram")
    if not 8 <= precision <= 16:
        raise ValueError("precision must be in 8..16")
    total = 1 << precision
    used = np.flatnonzero(counts)
    if used.size > total:
        raise ValueError("more nonempty symbols than frequency slots")
    ideal = counts.astype(np.float64) * (total / counts.sum())
    freq = np.floor(ideal).astype(np.int64)
    freq[freq == 0] = 1
    freq[counts == 0] = 0
    while freq.sum() < total:
        candidates = used
        score = ideal[candidates] - freq[candidates]
        i = candidates[int(np.argmax(score))]
        freq[i] += 1
    while freq.sum() > total:
        candidates = used[freq[used] > 1]
        if not candidates.size:
            raise AssertionError("frequency normalization failed")
        score = (freq[candidates] - ideal[candidates]) / freq[candidates]
        i = candidates[int(np.argmax(score))]
        freq[i] -= 1
    return freq.astype(np.uint32)


class StaticModel:
    def __init__(self, counts: np.ndarray, precision: int = 12):
        self.precision = precision
        self.total = 1 << precision
        self.freq = normalize_frequencies(counts, precision)
        self.cumulative = np.zeros(self.freq.size + 1, dtype=np.uint32)
        np.cumsum(self.freq, out=self.cumulative[1:])
        if self.cumulative[-1] != self.total:
            raise AssertionError("invalid cumulative frequencies")
        self.lookup = np.empty(self.total, dtype=np.uint16)
        for symbol in np.flatnonzero(self.freq):
            self.lookup[self.cumulative[symbol]:self.cumulative[symbol + 1]] = symbol

    def encode(self, symbols) -> bytes:
        symbols = np.asarray(symbols, dtype=np.uint16).ravel()
        if symbols.size and (symbols.max() >= self.freq.size or self.freq[symbols].min() == 0):
            raise ValueError("symbol with zero probability")
        fast = _fast_encode(symbols, None, self.freq, self.cumulative, self.precision, True)
        return self._encode_python(symbols) if fast is None else fast

    def _encode_python(self, symbols) -> bytes:
        x = RANS_L
        emitted = bytearray()
        freq = self.freq
        cumulative = self.cumulative
        total = self.total
        threshold_base = ((RANS_L >> self.precision) << 8)
        for symbol in reversed(symbols):
            f = int(freq[symbol])
            threshold = threshold_base * f
            while x >= threshold:
                emitted.append(x & 255)
                x >>= 8
            x = (x // f) * total + x % f + int(cumulative[symbol])
        return x.to_bytes(4, "little") + bytes(reversed(emitted))

    def decode(self, data: bytes, count: int) -> np.ndarray:
        if count < 0 or len(data) < 4:
            raise ValueError("invalid rANS stream")
        x = int.from_bytes(data[:4], "little")
        position = 4
        out = np.empty(count, dtype=np.uint16)
        mask = self.total - 1
        freq = self.freq
        cumulative = self.cumulative
        lookup = self.lookup
        for i in range(count):
            slot = x & mask
            symbol = int(lookup[slot])
            out[i] = symbol
            x = int(freq[symbol]) * (x >> self.precision) + slot - int(cumulative[symbol])
            while x < RANS_L:
                if position >= len(data):
                    raise ValueError("truncated rANS stream")
                x = (x << 8) | data[position]
                position += 1
        if position != len(data) or x != RANS_L:
            raise ValueError("invalid rANS stream termination")
        return out


class ContextModel:
    def __init__(self, counts: np.ndarray, precision: int = 12):
        counts = np.asarray(counts, dtype=np.int64)
        if counts.ndim != 2:
            raise ValueError("context counts must be a matrix")
        self.precision = precision
        self.total = 1 << precision
        self.models = [StaticModel(row, precision) if row.sum() else None for row in counts]
        self.freq = np.zeros(counts.shape, dtype=np.uint32)
        self.cumulative = np.zeros((counts.shape[0], counts.shape[1] + 1), dtype=np.uint32)
        self.lookup = np.zeros((counts.shape[0], self.total), dtype=np.uint16)
        for context, model in enumerate(self.models):
            if model is not None:
                self.freq[context] = model.freq
                self.cumulative[context] = model.cumulative
                self.lookup[context] = model.lookup

    def encode(self, symbols, contexts) -> bytes:
        symbols = np.asarray(symbols, dtype=np.uint16).ravel()
        contexts = np.asarray(contexts, dtype=np.uint16).ravel()
        if symbols.size != contexts.size or (contexts.size and contexts.max() >= len(self.models)):
            raise ValueError("symbol and context counts differ or a context is invalid")
        if self.cumulative.shape[1] == 17:
            fast = _fast_encode(symbols, contexts, self.freq, self.cumulative, self.precision, False)
            if fast is not None:
                return fast
        return self._encode_python(symbols, contexts)

    def _encode_python(self, symbols, contexts) -> bytes:
        x = RANS_L
        emitted = bytearray()
        freq = self.freq
        cumulative = self.cumulative
        total = self.total
        threshold_base = (RANS_L >> self.precision) << 8
        for symbol, context in zip(reversed(symbols), reversed(contexts)):
            f = int(freq[context, symbol])
            if f == 0:
                raise ValueError("symbol with zero probability in its context")
            threshold = threshold_base * f
            while x >= threshold:
                emitted.append(x & 255)
                x >>= 8
            x = (x // f) * total + x % f + int(cumulative[context, symbol])
        return x.to_bytes(4, "little") + bytes(reversed(emitted))

    def decode(self, data: bytes, count: int, contexts) -> np.ndarray:
        contexts = np.asarray(contexts, dtype=np.uint16).ravel()
        if count != contexts.size or len(data) < 4 or (contexts.size and contexts.max() >= len(self.models)):
            raise ValueError("invalid rANS stream or contexts")
        x = int.from_bytes(data[:4], "little")
        position = 4
        out = np.empty(count, dtype=np.uint16)
        mask = self.total - 1
        freq = self.freq
        cumulative = self.cumulative
        lookup = self.lookup
        for i, context in enumerate(contexts):
            slot = x & mask
            symbol = int(lookup[context, slot])
            out[i] = symbol
            f = int(freq[context, symbol])
            if f == 0:
                raise ValueError("invalid symbol in context")
            x = f * (x >> self.precision) + slot - int(cumulative[context, symbol])
            while x < RANS_L:
                if position >= len(data):
                    raise ValueError("truncated rANS stream")
                x = (x << 8) | data[position]
                position += 1
        if position != len(data) or x != RANS_L:
            raise ValueError("invalid rANS stream termination")
        return out
