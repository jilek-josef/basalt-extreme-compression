from __future__ import annotations

import math

import numpy as np

from rans import StaticModel


def binary_entropy(y: np.ndarray | float) -> np.ndarray | float:
    y = np.asarray(y, dtype=np.float64)
    return np.where(y > 0, -y * np.log2(np.maximum(y, 1e-300)), 0.0)


def expected_metrics(x: np.ndarray, q: np.ndarray) -> dict:
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    q = np.asarray(q, dtype=np.float64).ravel()
    if q.ndim != 1 or len(q) < 2 or np.any(np.diff(q) <= 0) or q[0] > x[0] or q[-1] < x[-1]:
        raise ValueError("Q must be strictly increasing and span X")
    lower = np.searchsorted(q, x, side="right") - 1
    upper = np.searchsorted(q, x, side="left")
    a, b = q[lower], q[upper]
    span = b - a
    up = np.divide(x - a, span, out=np.zeros_like(x), where=span > 0)
    counts = np.zeros(len(q), dtype=np.float64)
    np.add.at(counts, lower, 1.0 - up)
    np.add.at(counts, upper, up)
    variance = (b - x) * (x - a)
    probabilities = counts / len(x)
    entropy = float(np.sum(binary_entropy(probabilities)))
    joint_counts = np.zeros(2 * (len(q) - 1), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        if lo == hi:
            if lo == 0:
                joint_counts[0] += 1.0
            else:
                joint_counts[2 * (lo - 1) + 1] += 1.0
        else:
            joint_counts[2 * lo] += 1.0 - up[i]
            joint_counts[2 * lo + 1] += up[i]
    surrogate = float(np.sum(binary_entropy(joint_counts / len(x))))
    return {"expected_mse": float(np.sum(variance)), "counts": counts, "entropy": entropy,
            "surrogate_entropy": surrogate, "up_probabilities": up,
            "lower_indices": lower, "upper_indices": upper}


def interval_tables(x: np.ndarray, p: np.ndarray, sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    if sample_weights is None:
        order = np.argsort(x)
        x = x[order]
        sample_weights = np.ones(len(x), dtype=np.float64)
    else:
        order = np.argsort(x)
        x = x[order]
        sample_weights = np.asarray(sample_weights, dtype=np.float64).ravel()[order]
    p = np.asarray(p, dtype=np.float64).ravel()
    size = len(p)
    c = np.full((size, size), np.inf)
    u = np.zeros((size, size))
    d = np.zeros((size, size))
    first_count = np.zeros((size, size))
    for a in range(size - 1):
        left = int(np.searchsorted(x, p[a], side="right"))
        equal_first = int(np.searchsorted(x, p[a], side="left"))
        for b in range(a + 1, size):
            right = int(np.searchsorted(x, p[b], side="right"))
            values = x[left:right]
            weights = sample_weights[left:right]
            n = float(weights.sum())
            sx = float(weights @ values)
            sx2 = float(weights @ (values * values))
            span = p[b] - p[a]
            c[a, b] = (p[a] + p[b]) * sx - n * p[a] * p[b] - sx2
            u[a, b] = (sx - n * p[a]) / span
            d[a, b] = (n * p[b] - sx) / span
            first_count[a, b] = float(sample_weights[equal_first:left].sum())
    return c, u, d, first_count


def exact_dp(x: np.ndarray, max_levels: int, multiplier: float,
             sample_weights: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if sample_weights is None:
        sample_weights = np.ones(len(x), dtype=np.float64)
    else:
        sample_weights = np.asarray(sample_weights, dtype=np.float64).ravel()
    order = np.argsort(x)
    x = x[order]
    sample_weights = sample_weights[order]
    unique, inverse = np.unique(x, return_inverse=True)
    sample_weights = np.bincount(inverse, weights=sample_weights)
    x = unique
    d = len(x)
    total_weight = float(sample_weights.sum())
    if max_levels < 2 or max_levels > d or multiplier < 0 or total_weight <= 0:
        raise ValueError("invalid exact ECASQ settings")
    c, u, down, _ = interval_tables(x, x, sample_weights)
    energy = float(sample_weights @ (x * x))
    if energy <= 0:
        return np.array([x[0], x[-1]]) if x[-1] > x[0] else np.array([x[0], x[0] + 1.0])
    c = c / energy
    previous = np.full((d, d), np.inf)
    previous[0, 1:] = c[0, 1:] + multiplier * binary_entropy((down[0, 1:] + sample_weights[0]) / total_weight)
    parents = np.full((max_levels + 1, d, d), -1, dtype=np.int32)
    for level in range(3, max_levels + 1):
        current = np.full((d, d), np.inf)
        for ell in range(1, d):
            for j in range(ell, d):
                ks = np.arange(ell + 1)
                scores = previous[ks, ell] + multiplier * binary_entropy((u[ks, ell] + down[ell, j]) / total_weight)
                choice = int(np.argmin(scores))
                current[ell, j] = c[ell, j] + scores[choice]
                parents[level, ell, j] = choice
        previous = current
    scores = previous[:, d - 1] + multiplier * binary_entropy(u[:, d - 1] / total_weight)
    ell = int(np.argmin(scores))
    j = d - 1
    level = max_levels
    indices = [j]
    while level > 2:
        indices.append(ell)
        predecessor = int(parents[level, ell, j])
        j = ell
        ell = predecessor
        level -= 1
    indices.append(0)
    indices = sorted(set(indices))
    return x[np.asarray(indices, dtype=np.int64)]


def approximate_dp(x: np.ndarray, permissible: np.ndarray, max_levels: int,
                   multiplier: float) -> np.ndarray:
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    p = np.asarray(permissible, dtype=np.float64).ravel()
    if len(p) < 2 or np.any(np.diff(p) <= 0) or max_levels < 2 or multiplier < 0:
        raise ValueError("invalid approximate ECASQ settings")
    c, u, d, first_count = interval_tables(x, p)
    energy = float(x @ x)
    if energy <= 0:
        return np.array([p[0], p[-1]])
    c = c / energy
    size = len(p)
    phi = binary_entropy(u / len(x)) + binary_entropy(d / len(x))
    phi_first = binary_entropy(u / len(x)) + binary_entropy((d + first_count) / len(x))
    left = np.flatnonzero(p <= x[0])
    right = np.flatnonzero(p >= x[-1])
    if not len(left) or not len(right):
        raise ValueError("P must span X")
    previous = np.full(size, np.inf)
    first_parent = np.full(size, -1, dtype=np.int32)
    for j in range(1, size):
        choices = left[left < j]
        if len(choices):
            scores = c[choices, j] + multiplier * phi_first[choices, j]
            best = int(np.argmin(scores))
            previous[j] = scores[best]
            first_parent[j] = choices[best]
    parents = np.full((max_levels + 1, size), -1, dtype=np.int32)
    best_cost = np.inf
    best_level, best_right = -1, -1
    for level in range(2, max_levels + 1):
        if level > 2:
            current = np.full(size, np.inf)
            for j in range(1, size):
                ks = np.arange(j)
                scores = previous[ks] + c[ks, j] + multiplier * phi[ks, j]
                choice = int(np.argmin(scores))
                current[j] = scores[choice]
                parents[level, j] = choice
            previous = current
        for j in right:
            if previous[j] < best_cost:
                best_cost = previous[j]
                best_level, best_right = level, j
    if best_level < 0:
        raise RuntimeError("approximate ECASQ found no spanning quantizer")
    indices = [best_right]
    level, j = best_level, best_right
    while level > 2:
        j = int(parents[level, j])
        indices.append(j)
        level -= 1
    indices.append(int(first_parent[j]))
    return p[np.asarray(sorted(set(indices)), dtype=np.int64)]


def refine(x: np.ndarray, permissible: np.ndarray, q: np.ndarray, multiplier: float,
           rounds: int = 5) -> np.ndarray:
    p = np.asarray(permissible, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).copy()
    energy = float(np.sum(np.asarray(x, dtype=np.float64) ** 2))

    def objective(candidate: np.ndarray) -> float:
        metrics = expected_metrics(x, candidate)
        return metrics["expected_mse"] / energy + multiplier * metrics["entropy"]

    current = objective(q)
    for _ in range(rounds):
        improved = False
        for color in range(3):
            for index in range(1, len(q) - 1):
                if index % 3 != color:
                    continue
                lo = int(np.searchsorted(p, q[index - 1], side="right"))
                hi = int(np.searchsorted(p, q[index + 1], side="left")) - 1
                best_value = q[index]
                best_cost = current
                while lo <= hi:
                    middle = (lo + hi) // 2
                    candidate = q.copy()
                    candidate[index] = p[middle]
                    cost = objective(candidate)
                    if cost < best_cost - 1e-15:
                        best_cost, best_value = cost, p[middle]
                    if p[middle] < q[index]:
                        lo = middle + 1
                    else:
                        hi = middle - 1
                if best_value != q[index]:
                    q[index] = best_value
                    current = best_cost
                    improved = True
        if not improved:
            break
    return q


def stochastic_symbols(x: np.ndarray, q: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64)
    lower = np.searchsorted(q, x, side="right") - 1
    upper = np.searchsorted(q, x, side="left")
    a, b = q[lower], q[upper]
    up = np.divide(x - a, b - a, out=np.zeros_like(x), where=b - a > 0)
    rng = np.random.default_rng(seed)
    symbols = np.where(rng.random(len(x)) < up, upper, lower).astype(np.uint16)
    return symbols, q[symbols]


def encode_ecasq(x: np.ndarray, q: np.ndarray, seed: int) -> dict:
    q16 = np.asarray(q, dtype=np.float16)
    q = q16.astype(np.float64)
    expected = expected_metrics(x, q)
    counts = np.maximum(1, np.rint(expected["counts"] * 1_000_000).astype(np.int64))
    model = StaticModel(counts, precision=12)
    symbols, restored = stochastic_symbols(x, q, seed)
    stream = model.encode(symbols)
    framing = (len(stream)).to_bytes(4, "little")
    metadata = q16.tobytes() + model.freq.astype("<u2").tobytes()
    return {"stream": stream, "framing": framing, "metadata": metadata,
            "q": q16, "frequencies": model.freq.astype("<u2"), "symbols": symbols,
            "restored": restored, "expected": expected,
            "payload_bytes": len(stream) + len(framing) + len(metadata),
            "actual_mse": float(np.sum((restored - np.asarray(x, dtype=np.float64)) ** 2)),
            "mean_bias": float(np.mean(restored - np.asarray(x, dtype=np.float64)))}


def decode_ecasq(data: dict, count: int) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(data["q"], dtype=np.float16)
    frequencies = np.asarray(data["frequencies"], dtype=np.uint16).astype(np.int64)
    model = StaticModel(frequencies, precision=12)
    symbols = model.decode(data["stream"], count)
    return symbols, q[symbols].astype(np.float64)
