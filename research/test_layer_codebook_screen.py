from __future__ import annotations

import unittest

import numpy as np

import layer_codebook_screen as L


class LayerCodebookTest(unittest.TestCase):
    def test_shrinkage_interpolates_counts_and_prior(self):
        learned = np.array([[2.0, 4.0], [5.0, 6.0]], dtype=np.float16)
        counts = np.array([10.0, 20.0])
        baseline = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        result = L.shrink_codebook(learned, counts, baseline, 0.0)
        np.testing.assert_array_equal(result, learned)
        result = L.shrink_codebook(learned, counts, baseline, 20.0)
        np.testing.assert_allclose(result[1], [4.0, 5.0], atol=0.002)

    def test_zero_count_keeps_original_codebook(self):
        learned = np.zeros((2, 2), dtype=np.float16)
        counts = np.zeros(2)
        baseline = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        result = L.shrink_codebook(learned, counts, baseline, 0.0)
        np.testing.assert_array_equal(result, baseline)


if __name__ == "__main__":
    unittest.main()
