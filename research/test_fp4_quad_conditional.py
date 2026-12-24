from __future__ import annotations

import unittest

import numpy as np

from fp4_pair_conditional import measure, vector_candidates
from fp4_quad_conditional import QUAD_VALUES, optimize_quads


class ConditionalQuadTest(unittest.TestCase):
    def test_lossless_rate_and_distortion(self):
        joint = np.zeros((256, 65536), dtype=np.int64)
        for i in range(1, 5):
            joint[120, (i << 12) | (i << 8) | (i << 4) | i] = 1
        candidates = vector_candidates(joint, QUAD_VALUES, [4], 12)
        self.assertEqual(candidates[0][0]["choice"]["mse"], 0.0)
        self.assertEqual(candidates[0][0]["choice"]["bits"], 2 * 4 + (4 + 12 * 4) * 8)
        result = optimize_quads(joint, 31.0, [4], rows=1)
        metrics = measure(joint, result)
        self.assertLessEqual(metrics["estimated_bpw"], 31.0)
        self.assertAlmostEqual(metrics["relative_mse"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
