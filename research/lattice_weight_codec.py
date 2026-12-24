from __future__ import annotations

import math

import numpy as np

from fp4_e8 import nearest_d8, nearest_e8
from rans import StaticModel

ALPHABET = 256
OFFSET = 128


def nearest_d4(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1] != 4:
        raise ValueError("D4 vectors must have four coordinates")
    return nearest_d8(points).astype(np.int16)


def lattice_points(values: np.ndarray, family: str, step: float) -> np.ndarray:
    if not math.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    values = np.asarray(values)
    if family == "d4":
        return nearest_d4(values.reshape(-1, 4) / step)
    if family == "e8":
        return nearest_e8(values.reshape(-1, 8) / step)
    raise ValueError("family must be d4 or e8")


def decode_lattice_points(points: np.ndarray, family: str, step: float) -> np.ndarray:
    divisor = 1.0 if family == "d4" else 2.0
    return (points.astype(np.float32) * np.float32(step / divisor)).reshape(-1)


def coordinate_histogram(points: np.ndarray) -> np.ndarray:
    if points.size and (points.min() < -OFFSET or points.max() >= ALPHABET - OFFSET):
        raise ValueError("lattice coordinate exceeds the transmitted alphabet")
    return np.bincount((points.ravel() + OFFSET).astype(np.uint16), minlength=ALPHABET).astype(np.int64)


def entropy_bits(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.int64)
    occupied = counts[counts > 0].astype(np.float64)
    total = occupied.sum()
    if not total:
        return 0.0
    return float(np.sum(occupied * (math.log2(total) - np.log2(occupied))))


def encode_coordinates(points: np.ndarray) -> tuple[bytes, np.ndarray]:
    counts = coordinate_histogram(points)
    model = StaticModel(counts)
    symbols = (points.ravel() + OFFSET).astype(np.uint16)
    return model.encode(symbols), model.freq.astype("<u2")


def decode_coordinates(data: bytes, frequencies: np.ndarray, count: int, shape: tuple[int, ...]) -> np.ndarray:
    counts = np.asarray(frequencies, dtype=np.uint16).astype(np.int64)
    model = StaticModel(counts)
    symbols = model.decode(data, count)
    points = symbols.astype(np.int16) - OFFSET
    return points.reshape(shape)


def ideal_coordinate_bpw(points: np.ndarray, full_weights: int, overhead_bytes: int) -> float:
    return entropy_bits(coordinate_histogram(points)) / points.size + 8 * overhead_bytes / full_weights


def vector_dictionary(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dictionary, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    if len(dictionary) > 65536:
        raise ValueError("vector dictionary exceeds the uint16 symbol alphabet")
    if dictionary.size and (dictionary.min() < -128 or dictionary.max() > 127):
        raise ValueError("vector codebook coordinate does not fit int8")
    return dictionary.astype(np.int8), inverse.astype(np.uint16).ravel(), counts.astype(np.int64)


def encode_vectors(points: np.ndarray) -> tuple[bytes, np.ndarray, np.ndarray]:
    dictionary, inverse, counts = vector_dictionary(points)
    model = StaticModel(counts, precision=16)
    return model.encode(inverse), dictionary, model.freq.astype("<u4")


def decode_vectors(data: bytes, dictionary: np.ndarray, frequencies: np.ndarray,
                   count: int, dimension: int) -> np.ndarray:
    model = StaticModel(np.asarray(frequencies, dtype=np.uint32).astype(np.int64), precision=16)
    indices = model.decode(data, count)
    return dictionary[indices].astype(np.int16).reshape(count, dimension)
