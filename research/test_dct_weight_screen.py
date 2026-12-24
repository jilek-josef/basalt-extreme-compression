from __future__ import annotations

import unittest

import numpy as np

import dct_weight_screen as D


class DctScreenTest(unittest.TestCase):
    def test_dct_is_orthonormal(self):
        matrix = D.dct16()
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(16), atol=2e-7, rtol=2e-7)

    def test_tile_transform_round_trip(self):
        rng = np.random.default_rng(31)
        tiles = rng.standard_normal((12, 256)).astype(np.float32)
        matrix = D.dct16()
        transformed = D.tile_transform(tiles, matrix)
        restored = D.tile_transform(transformed, matrix, inverse=True)
        np.testing.assert_allclose(restored, tiles, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
