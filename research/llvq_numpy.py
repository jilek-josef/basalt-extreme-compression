from __future__ import annotations

from typing import NamedTuple

import numpy as np

# Research port of the Apache-2.0 GPT-QModel LLVQ codec, revision 3eb3e28a.
# https://github.com/ModelCloud/GPTQModel/blob/main/gptqmodel/quantization/llvq_codec.py
WEIGHTS = (0, 8, 12, 16, 24)
GOLAY_GENERATOR = 0xC75


class Tables(NamedTuple):
    golay: np.ndarray
    order: np.ndarray
    group: np.ndarray
    offsets: np.ndarray
    values: np.ndarray
    cumulative: np.ndarray
    radius_squared: int
    shape_count: int
    shape_bits: int


def golay_words() -> list[int]:
    words = []
    for message in range(1 << 12):
        code = 0
        value, factor = message, GOLAY_GENERATOR
        while factor:
            if factor & 1:
                code ^= value
            value <<= 1
            factor >>= 1
        code |= (code.bit_count() & 1) << 23
        words.append(code)
    return words


def build_tables(radius_squared: int) -> Tables:
    if radius_squared < 16 or radius_squared % 16:
        raise ValueError("LLVQ radius must be a positive multiple of 16 in checkpoint coordinates")
    golay = np.array([[(word >> i) & 1 for i in range(24)] for word in golay_words()], dtype=np.int64)
    weights = golay.sum(axis=1)
    groups = np.searchsorted(WEIGHTS, weights)
    order = np.argsort(-golay, axis=1, kind="stable")
    cumulative = np.zeros((10, 24, radius_squared + 1, 2, 7), dtype=np.int64)
    values = np.zeros((10, 24, 7), dtype=np.int64)
    sizes = []
    for group in range(10):
        parity, wi = divmod(group, 5)
        suffix = np.zeros((radius_squared + 1, 2), dtype=np.int64)
        suffix[:, 0] = 1
        for i in reversed(range(24)):
            residue = parity + 2 * (i < WEIGHTS[wi])
            symbols = [x for x in range(-13, 14) if (x - residue) % 4 == 0]
            counts = cumulative[group, i]
            for j, x in enumerate(symbols):
                values[group, i, j] = x
                parity_flip = ((x - residue) // 4) & 1
                energy = x * x
                if energy > radius_squared:
                    continue
                legal = suffix[:radius_squared + 1 - energy]
                counts[energy:, :, j] = legal[:, ::-1] if parity_flip else legal
            np.cumsum(counts, axis=-1, out=counts)
            suffix = counts[:, :, -1]
        sizes.append(suffix[radius_squared, parity])
    groups = np.concatenate((groups, groups + 5))
    offsets = np.concatenate(([0], np.cumsum(np.asarray(sizes)[groups])))
    shape_count = int(offsets[-1])
    if radius_squared == 192 and shape_count != 111043117458001:
        raise AssertionError(f"unexpected LLVQ shape count {shape_count}")
    return Tables(golay, order, groups, offsets, values, cumulative, radius_squared,
                  shape_count, max(1, (shape_count - 1).bit_length()))


def rank_points(tables: Tables, cosets: np.ndarray, points: np.ndarray) -> np.ndarray:
    cosets = np.asarray(cosets, dtype=np.int64)
    points = np.asarray(points, dtype=np.int64)
    if points.shape != (len(cosets), 24):
        raise ValueError("expected one 24-coordinate integer point per coset")
    groups = tables.group[cosets]
    parity = cosets // 4096
    remaining = np.full(len(cosets), tables.radius_squared, dtype=np.int64)
    order = tables.order[cosets % 4096]
    ordered = np.take_along_axis(points, order, axis=1)
    rank = np.zeros(len(cosets), dtype=np.int64)
    for i in range(24):
        cumulative = tables.cumulative[groups, i, remaining, parity]
        values = tables.values[groups, i]
        x = ordered[:, i]
        j = np.argmax(values == x[:, None], axis=1)
        if np.any(values[np.arange(len(cosets)), j] != x):
            raise ValueError("point coordinate is incompatible with its Golay coset")
        offset = cumulative[np.arange(len(cosets)), np.maximum(j - 1, 0)] * (j > 0)
        rank += offset
        residue = cosets // 4096 + 2 * tables.golay[cosets % 4096, order[:, i]]
        parity ^= ((x - residue) // 4) & 1
        remaining -= x * x
    if np.any(remaining < 0) or np.any(parity):
        raise ValueError("point violates the radius or parity constraint")
    return rank + tables.offsets[cosets]


def unrank_points(tables: Tables, shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shapes = np.asarray(shapes, dtype=np.int64)
    if np.any(shapes < 0) or np.any(shapes >= tables.shape_count):
        raise ValueError("shape index is outside the bounded lattice")
    cosets = np.searchsorted(tables.offsets[1:], shapes, side="right")
    groups = tables.group[cosets]
    parity = cosets // 4096
    remaining = np.full(len(cosets), tables.radius_squared, dtype=np.int64)
    order = tables.order[cosets % 4096]
    rank = shapes - tables.offsets[cosets]
    coordinates = []
    for i in range(24):
        cumulative = tables.cumulative[groups, i, remaining, parity]
        values = tables.values[groups, i]
        j = np.sum(rank[:, None] >= cumulative, axis=1)
        x = values[np.arange(len(cosets)), j]
        coordinates.append(x)
        offset = cumulative[np.arange(len(cosets)), np.maximum(j - 1, 0)] * (j > 0)
        rank -= offset
        residue = cosets // 4096 + 2 * tables.golay[cosets % 4096, order[:, i]]
        parity ^= ((x - residue) // 4) & 1
        remaining -= x * x
    if np.any(rank) or np.any(remaining < 0) or np.any(parity):
        raise ValueError("invalid shape index traceback")
    ordered = np.stack(coordinates, axis=1)
    points = np.empty_like(ordered)
    np.put_along_axis(points, order, ordered, axis=1)
    return points, cosets


def encode_directions(blocks: np.ndarray, tables: Tables, shells: tuple[int, ...]) -> dict[str, np.ndarray]:
    blocks = np.ascontiguousarray(blocks, dtype=np.float32)
    if blocks.ndim != 2 or blocks.shape[1] != 24 or not np.isfinite(blocks).all():
        raise ValueError("expected finite blocks of 24 weights")
    direction = blocks / np.maximum(np.linalg.norm(blocks, axis=1, keepdims=True), 1e-30)
    best = np.zeros_like(blocks)
    best_coset = np.zeros(len(blocks), dtype=np.int64)
    score = np.zeros(len(blocks), dtype=np.float32)
    for shell in shells:
        target = direction * np.sqrt(16 * shell)
        for parity in (0, 1):
            a = np.rint((target - parity) / 4) * 4 + parity
            b = np.rint((target - parity - 2) / 4) * 4 + parity + 2
            difference = (target - b) ** 2 - (target - a) ** 2
            costs = difference @ tables.golay.T.astype(np.float32)
            code = np.argmin(costs, axis=1)
            mask = tables.golay[code].astype(bool)
            point = np.where(mask, b, a)
            flips = (((point.astype(np.int64) - parity - 2 * mask) // 4).sum(axis=1) - parity) & 1
            residual = target - point
            position = np.argmax(np.abs(residual), axis=1)
            step = np.where(residual[np.arange(len(blocks)), position] >= 0, 4.0, -4.0)
            point[np.arange(len(blocks)), position] += step * flips
            energy = np.sum(point.astype(np.int64) ** 2, axis=1)
            dots = np.sum(point * blocks, axis=1) / np.sqrt(np.maximum(energy, 1))
            dots[energy > tables.radius_squared] = -np.inf
            take = dots > score
            best[take] = point[take]
            best_coset[take] = code[take] + 4096 * parity
            score[take] = dots[take]
    shapes = rank_points(tables, best_coset, best.astype(np.int64))
    return {"shapes": shapes, "cosets": best_coset, "points": best.astype(np.int64), "scores": score}


def normalized_points(points: np.ndarray) -> np.ndarray:
    points = points.astype(np.float32)
    return points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-30)


def pack_shapes(shapes: np.ndarray, gains: np.ndarray, shape_bits: int, gain_bits: int = 1) -> tuple[bytes, int]:
    shapes = np.asarray(shapes, dtype=np.uint64)
    gains = np.asarray(gains, dtype=np.uint64)
    if shapes.shape != gains.shape or shapes.ndim != 1 or gain_bits < 1 or np.any(gains >= (1 << gain_bits)):
        raise ValueError("expected matching shape indices and valid gain fields")
    if np.any(shapes >= (1 << shape_bits)):
        raise ValueError("shape index exceeds its field width")
    bits_per_block = shape_bits + gain_bits
    words = shapes | (gains << shape_bits)
    shifts = np.arange(bits_per_block - 1, -1, -1, dtype=np.uint64)
    bits = ((words[:, None] >> shifts) & 1).astype(np.uint8).ravel()
    return np.packbits(bits).tobytes(), bits_per_block


def unpack_shapes(payload: bytes, count: int, shape_bits: int, gain_bits: int = 1) -> tuple[np.ndarray, np.ndarray]:
    bits_per_block = shape_bits + gain_bits
    if count < 0 or len(payload) != (count * bits_per_block + 7) // 8:
        raise ValueError("payload length does not match shape and gain fields")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:count * bits_per_block]
    shifts = np.arange(bits_per_block - 1, -1, -1, dtype=np.uint64)
    words = np.sum(bits.reshape(count, bits_per_block).astype(np.uint64) << shifts, axis=1, dtype=np.uint64)
    return words & ((1 << shape_bits) - 1), words >> shape_bits
