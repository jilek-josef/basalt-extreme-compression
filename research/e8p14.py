from __future__ import annotations

import itertools

import numpy as np

PADDING_TEXT = """
3 1 1 1 3 3 3 3
1 3 1 1 3 3 3 3
1 1 3 1 3 3 3 3
1 1 1 3 3 3 3 3
3 3 3 1 3 3 1 1
3 3 3 1 3 1 3 1
3 3 3 1 1 3 3 1
3 3 3 1 3 1 1 3
3 3 3 1 1 3 1 3
3 3 3 1 1 1 3 3
3 3 1 3 3 3 1 1
3 3 1 3 3 1 3 1
3 3 1 3 1 3 3 1
3 3 1 3 3 1 1 3
3 3 1 3 1 3 1 3
3 3 1 3 1 1 3 3
3 1 3 3 3 3 1 1
3 1 3 3 3 1 3 1
3 1 3 3 1 3 3 1
3 1 3 3 3 1 1 3
3 1 3 3 1 3 1 3
1 3 3 3 1 1 3 3
1 3 3 3 3 3 1 1
1 3 3 3 3 1 3 1
1 3 3 3 1 3 3 1
1 3 3 3 3 1 1 3
1 3 3 3 1 3 1 3
1 1 3 3 1 3 3 3
3 3 1 1 3 3 3 1
"""


def base_shapes() -> np.ndarray:
    central = [value for value in itertools.product((0.5, 1.5, 2.5), repeat=8)
               if sum(x * x for x in value) <= 10.0]
    padding = np.fromstring(PADDING_TEXT, sep=" ").reshape(29, 8) / 2.0
    shapes = np.concatenate([np.asarray(central, dtype=np.float32), padding.astype(np.float32)])
    if shapes.shape != (256, 8):
        raise AssertionError("unexpected E8P shape count")
    return shapes


def candidate_codebook(shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    patterns = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.float32)
    parity = (patterns < 0).sum(axis=1).astype(np.int64) & 1
    candidates, signs = [], []
    for shape in np.asarray(shapes, dtype=np.float32):
        required = int(round(float(shape.sum()))) & 1
        allowed = patterns[parity == required]
        candidates.append(shape[None, :] * allowed)
        signs.append(allowed)
    return np.concatenate(candidates), np.concatenate(signs)


def candidate_errors(vectors: np.ndarray, candidates: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    if step <= 0:
        raise ValueError("step must be positive")
    x = np.asarray(vectors, dtype=np.float32).reshape(-1, 8)
    energy = np.sum(x * x, axis=1)
    plus = step * (candidates + 0.25)
    minus = step * (candidates - 0.25)
    plus_error = energy[:, None] + np.sum(plus * plus, axis=1)[None, :] - 2 * (x @ plus.T)
    minus_error = energy[:, None] + np.sum(minus * minus, axis=1)[None, :] - 2 * (x @ minus.T)
    return plus_error, minus_error


def shape_errors(vectors: np.ndarray, shapes: np.ndarray, step: float = 1.0) -> np.ndarray:
    candidates, _ = candidate_codebook(shapes)
    output = np.empty((len(vectors), len(shapes)), dtype=np.float32)
    for first in range(0, len(vectors), 128):
        last = min(first + 128, len(vectors))
        plus, minus = candidate_errors(vectors[first:last], candidates, step)
        output[first:last] = np.minimum(plus, minus).reshape(last - first, len(shapes), 128).min(axis=2)
    return output


def encode_vectors(vectors: np.ndarray, shapes: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, ...]:
    candidates, signs = candidate_codebook(shapes)
    plus, minus = candidate_errors(vectors, candidates, step)
    best = np.argmin(np.minimum(plus, minus), axis=1)
    indices = (best // 128).astype(np.uint8)
    sign_code = np.sum((signs[best] < 0)[:, :7].astype(np.uint8) << np.arange(7, dtype=np.uint8), axis=1)
    shift_code = (plus[np.arange(len(best)), best] < minus[np.arange(len(best)), best]).astype(np.uint8)
    restored = step * (candidates[best] + np.where(shift_code, 0.25, -0.25)[:, None])
    return indices, sign_code.astype(np.uint8), shift_code, restored.astype(np.float32)


def decode_vectors(indices: np.ndarray, sign_code: np.ndarray, shift_code: np.ndarray,
                   shapes: np.ndarray, step: float = 1.0) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.uint8)
    sign_code = np.asarray(sign_code, dtype=np.uint8)
    shift_code = np.asarray(shift_code, dtype=np.uint8)
    shapes = np.asarray(shapes, dtype=np.float32)
    base = shapes[indices]
    required = np.rint(base.sum(axis=1)).astype(np.int64) & 1
    flips = (sign_code[:, None] >> np.arange(7, dtype=np.uint8)) & 1
    last = required ^ (flips.sum(axis=1).astype(np.int64) & 1)
    flips = np.concatenate([flips, last[:, None].astype(np.uint8)], axis=1)
    signs = np.where(flips, -1.0, 1.0).astype(np.float32)
    restored = signs * base + np.where(shift_code, 0.25, -0.25)[:, None]
    return (restored * step).astype(np.float32)


def quantize_vectors(vectors: np.ndarray, shapes: np.ndarray, step: float = 1.0,
                     block: int = 512) -> tuple[np.ndarray, ...]:
    x = np.asarray(vectors, dtype=np.float32).reshape(-1, 8)
    if block <= 0:
        raise ValueError("block must be positive")
    indices = np.empty(len(x), dtype=np.uint8)
    signs = np.empty(len(x), dtype=np.uint8)
    shifts = np.empty(len(x), dtype=np.uint8)
    restored = np.empty_like(x)
    for first in range(0, len(x), block):
        last = min(first + block, len(x))
        indices[first:last], signs[first:last], shifts[first:last], restored[first:last] = encode_vectors(
            x[first:last], shapes, step)
    return indices, signs, shifts, restored


def select_shape_indices(vectors: np.ndarray, shapes: np.ndarray, count: int = 64,
                         step: float = 1.0) -> np.ndarray:
    if not 1 <= count <= len(shapes) or count > 256:
        raise ValueError("invalid shape count")
    errors = shape_errors(vectors, shapes, step)
    best = np.full(len(vectors), np.inf, dtype=np.float64)
    selected = []
    available = np.ones(len(shapes), dtype=bool)
    for _ in range(count):
        scores = np.minimum(best[:, None], errors).sum(axis=0)
        scores[~available] = np.inf
        index = int(np.argmin(scores))
        selected.append(index)
        available[index] = False
        best = np.minimum(best, errors[:, index])
    return np.asarray(selected, dtype=np.uint8)


def refine_shape_indices(vectors: np.ndarray, shapes: np.ndarray, initial: np.ndarray,
                         step: float = 1.0, iterations: int = 2) -> np.ndarray:
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    errors = shape_errors(vectors, shapes, step)
    selected = np.asarray(initial, dtype=np.int64)
    for _ in range(iterations):
        assignments = np.argmin(errors[:, selected], axis=1)
        updated = selected.copy()
        for index in range(len(selected)):
            mask = assignments == index
            if np.any(mask):
                updated[index] = int(np.argmin(errors[mask].sum(axis=0)))
        if np.array_equal(updated, selected):
            break
        selected = updated
    return selected.astype(np.uint8)


def normalized_mse(vectors: np.ndarray, shapes: np.ndarray, step: float = 1.0) -> float:
    errors = shape_errors(vectors, shapes, step)
    return float(np.mean(np.min(errors, axis=1)) / 8.0)
