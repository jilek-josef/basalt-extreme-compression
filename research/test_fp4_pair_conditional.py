from __future__ import annotations

import unittest

import numpy as np

from fp4_pair_conditional import measure, optimize_pairs, pair_candidates


class ConditionalPairTest(unittest.TestCase):
    def test_full_pair_alphabet_is_lossless(self):
        joint = np.zeros((256, 256), dtype=np.int64)
        joint[120].reshape(16, 16)[1:, 1:] = 1
        candidates = pair_candidates(joint, [225])
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][0]["choice"]["mse"], 0.0)
        self.assertAlmostEqual(candidates[0][0]["choice"]["bits"], np.log2(225) * 225 + (4 + 8 * 225) * 8, places=8)

    def test_optimizer_fits_the_rate(self):
        joint = np.zeros((256, 256), dtype=np.int64)
        joint[120] = np.arange(1, 257)
        result = optimize_pairs(joint, 4.5, [4, 16, 64, 256], rows=64)
        metrics = measure(joint, result)
        self.assertLessEqual(metrics["estimated_bpw"], 4.5)
        self.assertAlmostEqual(metrics["relative_mse"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
