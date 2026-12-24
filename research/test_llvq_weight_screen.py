from __future__ import annotations

import unittest

import numpy as np

from ae_weight_screen import inverse_regularize
from llvq_weight_screen import baseline_metrics, fit_gains
from stq_datafree import TileEncoder, all_tiles


class LlvqWeightScreenTest(unittest.TestCase):
    def test_pair1_baseline_untiles_before_inverse_transform(self):
        rng = np.random.default_rng(991)
        inner = rng.standard_normal((128, 384)).astype(np.float32)
        tiles = all_tiles(inner)
        original = inverse_regularize(inner, np.ones(128, dtype=np.float16),
                                      np.ones(384, dtype=np.float16))
        sample = {"tiles": tiles, "original": original,
                  "suh": np.ones(128, dtype=np.float16), "svh": np.ones(384, dtype=np.float16)}
        baseline = baseline_metrics(sample, TileEncoder(1, "cpu"), 1)
        for name in ("full_pin", "shortened"):
            self.assertLess(baseline[name]["relative_mse"], 0.15)
            self.assertGreater(baseline[name]["cosine"], 0.9)

    def test_gain_centroids_are_stored_fp16(self):
        scores = np.array([1.0, 1.01, 0.99, 3.0, 3.01, 2.99])
        gains = fit_gains(scores, 2)
        self.assertEqual(gains.dtype, np.float16)
        np.testing.assert_allclose(gains, [1.0, 3.0], atol=0.01, rtol=0)


if __name__ == "__main__":
    unittest.main()
