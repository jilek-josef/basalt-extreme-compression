from __future__ import annotations

import unittest

import numpy as np

from higgs3_weight_screen import (decode_role, encode_role, fit_gaussian_grid, pack_indices,
                                  rotate_groups, unpack_indices)


class Higgs3WeightScreenTest(unittest.TestCase):
    def test_five_bit_packing_for_every_symbol_and_padding(self):
        indices = np.arange(256, dtype=np.uint8) % 32
        for count in range(len(indices) + 1):
            payload = pack_indices(indices[:count])
            self.assertEqual(len(payload), (5 * count + 7) // 8)
            np.testing.assert_array_equal(unpack_indices(payload, count), indices[:count])

    def test_signed_hadamard_round_trip(self):
        rng = np.random.default_rng(701)
        values = rng.standard_normal((2, 512)).astype(np.float32)
        transformed = rotate_groups(values, "test.matrix", 512, 128)
        restored = rotate_groups(transformed, "test.matrix", 512, 128, inverse=True)
        np.testing.assert_allclose(restored, values, atol=2e-6, rtol=2e-6)

    def test_complete_stream_round_trip_with_both_scale_rules(self):
        rng = np.random.default_rng(702)
        original = rng.standard_normal((8, 1536)).astype(np.float32)
        grid, _ = fit_gaussian_grid(samples=8192, steps=12, starts=1, seed=704)
        encoded = encode_role(original, "test.matrix", grid, 512, 128)
        self.assertEqual(len(encoded["payload"]), original.size * 5 // 24)
        for rule in ("norm", "ls"):
            restored = decode_role(encoded["payload"], encoded[f"{rule}_scales"], original.shape,
                                   "test.matrix", grid, 512, 128)
            second = decode_role(encoded["payload"], encoded[f"{rule}_scales"], original.shape,
                                 "test.matrix", grid, 512, 128)
            np.testing.assert_array_equal(restored, second)
            self.assertTrue(np.isfinite(restored).all())
            self.assertLess(np.mean((restored - original) ** 2), np.mean(original ** 2))

    def test_gaussian_grid_fitting_is_finite(self):
        grid, history = fit_gaussian_grid(samples=4096, steps=8, starts=1, seed=703,
                                         count=16, dimensions=2)
        self.assertEqual(grid.shape, (16, 2))
        self.assertEqual(grid.dtype, np.float16)
        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue(history[0]["selected"])


if __name__ == "__main__":
    unittest.main()
