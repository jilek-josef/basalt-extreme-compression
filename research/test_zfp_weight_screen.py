from __future__ import annotations

import unittest

import numpy as np

from zfp_weight_screen import LIBRARY, zfp_round_trip


@unittest.skipUnless(LIBRARY.is_file(), "build zfp before testing its Python binding")
class ZfpWeightScreenTest(unittest.TestCase):
    def test_fixed_rate_2d_round_trip_is_deterministic(self):
        rng = np.random.default_rng(417)
        source = rng.standard_normal((16, 32)).astype(np.float32)
        first, restored, info = zfp_round_trip(source, 1.75)
        second, second_restored, _ = zfp_round_trip(source, 1.75)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(restored, second_restored)
        self.assertEqual(len(first), source.size * 1.75 / 8)
        self.assertEqual(info["actual_rate_bpw"], 1.75)
        self.assertEqual(info["serialized_header_bytes"], 0)
        self.assertGreater(np.mean((restored - source) ** 2), 0)
        x, y = np.meshgrid(np.linspace(0, 4, 32), np.linspace(0, 4, 16))
        smooth = np.sin(x) * np.cos(y)
        _, smooth_restored, _ = zfp_round_trip(smooth, 1.75)
        self.assertLess(np.mean((smooth_restored - smooth) ** 2), np.mean(smooth ** 2))

    def test_1d_round_trip_accounts_for_padding(self):
        rng = np.random.default_rng(418)
        source = rng.standard_normal((3, 5)).astype(np.float32)
        payload, restored, info = zfp_round_trip(source, 1.75, dimensions=1)
        self.assertEqual(restored.shape, source.shape)
        self.assertEqual(len(payload), 8)
        self.assertTrue(np.isfinite(restored).all())
        self.assertGreater(8 * len(payload) / source.size, 1.75)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            zfp_round_trip(np.zeros((2, 3), dtype=np.float32), 0)
        with self.assertRaises(ValueError):
            zfp_round_trip(np.zeros((2, 3), dtype=np.float32), 1.75, dimensions=3)
        with self.assertRaises(ValueError):
            zfp_round_trip(np.full((4, 4), np.nan, dtype=np.float32), 1.75)


if __name__ == "__main__":
    unittest.main()
