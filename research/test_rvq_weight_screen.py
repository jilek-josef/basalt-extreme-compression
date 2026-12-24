from __future__ import annotations

import unittest

import numpy as np

import rvq_weight_screen as R


class ResidualVectorCodebookTest(unittest.TestCase):
    def test_two_stage_reconstruction_adds_both_stages(self):
        vectors = np.array([[1.0, 1.0], [3.0, 3.0]], dtype=np.float32)
        first = np.array([[1.0, 1.0]], dtype=np.float32)
        second = np.array([[0.0, 0.0], [2.0, 2.0]], dtype=np.float32)
        reconstructed, indices = R.decode_residual(vectors, [first, second], batch_size=1)
        np.testing.assert_array_equal(reconstructed, vectors)
        np.testing.assert_array_equal(indices[0], [0, 0])
        np.testing.assert_array_equal(indices[1], [0, 1])

    def test_residual_fit_returns_finite_stages_and_history(self):
        rng = np.random.default_rng(17)
        vectors = rng.standard_normal((64, 4)).astype(np.float32)
        codebooks, histories = R.fit_residual_codebooks(vectors, [2, 2], 5, 8, 4)
        self.assertEqual([codebook.shape for codebook in codebooks], [(2, 4), (2, 4)])
        self.assertEqual([history[-1]["step"] for history in histories], [5, 5])
        self.assertTrue(all(np.all(np.isfinite(codebook)) for codebook in codebooks))


if __name__ == "__main__":
    unittest.main()
