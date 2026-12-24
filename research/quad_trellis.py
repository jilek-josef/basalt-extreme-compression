from __future__ import annotations

import numpy as np

from stq import pair_decode, tensor_core_perm


def group_steps(rate_n: int, group_size: int) -> np.ndarray:
    if 256 % group_size:
        raise ValueError("group size must divide 256")
    indices = np.arange(256 // group_size + 1, dtype=np.int64)
    return ((indices[1:] * group_size * rate_n) >> 4) - ((indices[:-1] * group_size * rate_n) >> 4)


def pack_states(states: np.ndarray, rate_n: int, group_size: int) -> np.ndarray:
    states = np.asarray(states, dtype=np.uint16)
    if states.ndim != 2 or states.shape[1] != 256 // group_size:
        raise ValueError("invalid group states")
    steps = group_steps(rate_n, group_size)
    output = np.zeros((len(states), rate_n), dtype=np.uint16)
    for tile, row in enumerate(states):
        for t, cw in enumerate(row):
            k = int(steps[t])
            end = ((t + 1) * group_size * rate_n) >> 4
            for b in range(k):
                bit = (int(cw) >> (k - 1 - b)) & 1
                p = end - k + b
                half_index = (p // 32) * 2 + int(p % 32 < 16)
                output[tile, half_index] |= bit << (15 - p % 16)
    return output


def group_codewords(packed: np.ndarray, rate_n: int, group_size: int) -> np.ndarray:
    groups = 256 // group_size
    packed = np.ascontiguousarray(packed, dtype="<u2")
    if packed.ndim != 2 or packed.shape[1] != rate_n:
        raise ValueError("invalid packed group tiles")
    words = packed.reshape(-1, rate_n).view("<u4").astype(np.uint64)
    nw = words.shape[1]
    ends = ((np.arange(1, groups + 1, dtype=np.int64) * group_size * rate_n) >> 4)
    hi = (ends - 1) // 32
    lo = (hi - 1) % nw
    values = (words[:, lo] << np.uint64(32)) | words[:, hi]
    shifts = ((hi + 1) * 32 - ends).astype(np.uint64)
    return ((values >> shifts[None, :]) & np.uint64(0xFFFF)).astype(np.uint16)


def decode_groups(packed: np.ndarray, rate_n: int, group_size: int, codebook: np.ndarray) -> np.ndarray:
    codewords = group_codewords(packed, rate_n, group_size)
    groups = 256 // group_size
    permutation = tensor_core_perm().reshape(groups, group_size)
    output = np.empty((len(packed), 256), dtype=np.float32)
    codebook = np.asarray(codebook)
    if codebook.ndim == 2:
        output[:, permutation.reshape(-1)] = codebook[codewords].reshape(len(packed), 256)
    elif codebook.shape == (2, 65536, group_size):
        for phase in (0, 1):
            positions = permutation[phase::2].reshape(-1)
            output[:, positions] = codebook[phase, codewords[:, phase::2]].reshape(len(packed), -1)
    else:
        raise ValueError("invalid group codebook")
    return output


def joint_pair_codebooks(rate_n: int) -> np.ndarray:
    pair_steps = group_steps(rate_n, 2)
    words = np.arange(65536, dtype=np.uint32)
    tables = []
    for phase in (0, 1):
        second = int(pair_steps[phase + 1])
        base = words >> np.uint32(second)
        missing = np.arange(1 << second, dtype=np.uint32) << np.uint32(16 - second)
        candidates = base[:, None] | missing[None, :]
        left = pair_decode(candidates.astype(np.uint16), rate_n).view("<f2").astype(np.float32).mean(axis=1)
        right = pair_decode(words.astype(np.uint16), rate_n).view("<f2").astype(np.float32)
        tables.append(np.concatenate([left, right], axis=1))
    return np.stack(tables)


class GroupSearch:
    def __init__(self, rate_n: int, group_size: int, codebook: np.ndarray):
        self.rate_n = rate_n
        self.group_size = group_size
        self.groups = 256 // group_size
        self.codebook = np.ascontiguousarray(codebook, dtype=np.float32)
        if self.codebook.shape not in ((65536, group_size), (2, 65536, group_size)):
            raise ValueError("codebook must contain 65536 group values, optionally in two phases")
        self.steps = group_steps(rate_n, group_size)
        if np.max(self.steps) > 16:
            raise ValueError("group step exceeds the 16-bit window")
        self.width = 16
        self.stride = 1 << (self.width - int(np.min(self.steps)))

    def run(self, tile: np.ndarray, pin_pass: int | None = None, weights: np.ndarray | None = None) -> np.ndarray:
        tile = np.ascontiguousarray(tile, dtype=np.float32)
        if tile.shape != (256,):
            raise ValueError("expected one permuted 256-value tile")
        scale_weights = None
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float32)
            if (weights.shape != (self.groups, self.group_size) or np.any(weights < 0)
                    or not np.all(np.isfinite(weights))):
                raise ValueError("weights must be finite, nonnegative values for every tile group")
            energy = np.mean(weights)
            scale_weights = np.sqrt(weights / energy) if energy > 0 else np.zeros_like(weights)
        pin_pass = self.groups // 4 if pin_pass is None else pin_pass
        output = np.zeros(self.groups, dtype=np.uint16)
        pin = 0
        pinned = False
        for pass_index in range(2):
            steps = 2 * pin_pass if pass_index == 0 else self.groups
            roll = self.groups - pin_pass if pass_index == 0 else 0
            previous = np.zeros(self.stride, dtype=np.float16)
            current = np.zeros(self.stride, dtype=np.float16)
            back = np.zeros((self.groups, self.stride), dtype=np.uint32)
            for step in range(steps):
                pi = (step + roll) & (self.groups - 1)
                kc = int(self.steps[pi & 7])
                kn = int(self.steps[(pi + 1) & 7])
                sb = self.width - kn
                edges_count = 1 << sb
                fresh_count = 1 << kn
                edges = np.arange(edges_count, dtype=np.int32)
                target = tile[pi * self.group_size:(pi + 1) * self.group_size]
                codebook = self.codebook if self.codebook.ndim == 2 else self.codebook[pi & 1]
                if scale_weights is None:
                    costs = np.sum((codebook - target) ** 2, axis=1)
                else:
                    costs = np.sum(((codebook - target) * scale_weights[pi]) ** 2, axis=1)
                best = np.full(edges_count, 65504.0 if step == 0 else np.inf, dtype=np.float32)
                row = back[pi, :edges_count]
                for fresh in range(fresh_count):
                    codewords = (fresh << sb) | edges
                    if step == 0:
                        error = costs[codewords]
                        if pinned:
                            error = np.where(codewords >> kc == pin, error, 65504.0)
                    else:
                        error = previous[codewords >> kc].astype(np.float32) + costs[codewords]
                    better = error < best
                    best[better] = error[better]
                    row[better] = fresh
                current[:edges_count] = best.astype(np.float16)
                previous, current = current, previous
            edge = pin
            if pass_index == 0:
                closing = 1 << (self.width - int(self.steps[(roll + steps) & 7]))
                edge = int(np.argmin(previous[:closing]))
            st = steps
            while st > 0:
                st -= 1
                pi = (st + roll) & (self.groups - 1)
                sb = self.width - int(self.steps[(pi + 1) & 7])
                cw = (int(back[pi, edge]) << sb) | edge
                edge = cw >> int(self.steps[pi & 7])
                if pass_index == 1:
                    output[pi] = cw
                elif pi == 0:
                    break
            pin = edge
            pinned = True
        return output
