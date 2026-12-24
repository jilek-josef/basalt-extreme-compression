from __future__ import annotations

import itertools
import unittest

import numpy as np

from fp4_e8 import hadamard32, nearest_e8, normalize_blocks, quantize


class E8Test(unittest.TestCase):
    def test_nearest_matches_brute_force_local_lattices(self):
        rng = np.random.default_rng(913)
        points = rng.normal(size=(32, 8)) * 1.7
        offsets = np.asarray(list(itertools.product((-1, 0, 1), repeat=8)), dtype=np.float64)
        for point, encoded in zip(points, nearest_e8(points)):
            integer = np.floor(point)[:, None] + offsets.T
            even = integer[:, np.asarray(integer.sum(axis=0), dtype=np.int64) % 2 == 0]
            half_base = np.floor(point - 0.5)[:, None] + offsets.T
            half_base = half_base[:, np.asarray(half_base.sum(axis=0), dtype=np.int64) % 2 == 0]
            candidates = np.concatenate((even, half_base + 0.5), axis=1)
            best = np.min(np.sum((candidates - point[:, None]) ** 2, axis=0))
            got = np.sum((encoded / 2 - point) ** 2)
            self.assertAlmostEqual(got, best, places=10)

    def test_hadamard_is_orthogonal_and_symmetric(self):
        rng = np.random.default_rng(87)
        x = rng.normal(size=(17, 32))
        transformed = hadamard32(x)
        np.testing.assert_allclose(hadamard32(transformed), x, atol=1e-12)
        np.testing.assert_allclose(np.sum(transformed * transformed, axis=1), np.sum(x * x, axis=1), rtol=1e-12)

    def test_normalization_handles_zero_blocks(self):
        normalized, rms = normalize_blocks(np.array([[0.0] * 32, [2.0] * 32]))
        np.testing.assert_array_equal(normalized[0], np.zeros(32))
        np.testing.assert_allclose(normalized[1], np.ones(32))
        np.testing.assert_array_equal(rms, [0.0, 2.0])

    def test_quantize_zero_weights(self):
        result = quantize(np.zeros(64), 1.1)
        self.assertEqual(result["relative_mse"], 0.0)
        self.assertEqual(result["dictionary_points"], 1)
        np.testing.assert_array_equal(result["gain_index"], np.zeros(2, dtype=np.int16))


if __name__ == "__main__":
    unittest.main()
