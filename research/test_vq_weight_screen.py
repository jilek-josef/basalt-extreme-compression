from __future__ import annotations

import unittest

import numpy as np

import vq_weight_screen as V


class VectorCodebookTest(unittest.TestCase):
    def test_assign_selects_the_exact_centroid(self):
        codebook = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        indices = V.assign(codebook, codebook, batch_size=1)
        np.testing.assert_array_equal(indices, [0, 1])

    def test_index_entropy(self):
        self.assertEqual(V.index_entropy(np.array([0, 1, 2, 3]), 4), 2.0)
        self.assertLess(V.index_entropy(np.array([0, 0, 0, 1]), 4), 2.0)

    def test_fit_codebook_separates_two_clusters(self):
        rng = np.random.default_rng(19)
        vectors = np.concatenate([rng.normal(-2.0, 0.05, (100, 2)), rng.normal(2.0, 0.05, (100, 2))]).astype(np.float32)
        codebook, _ = V.fit_codebook(vectors, 2, 120, 32, 9)
        centers = np.sort(codebook[:, 0].astype(np.float32))
        np.testing.assert_allclose(centers, [-2.0, 2.0], atol=0.2)
        indices = V.assign(vectors, codebook.astype(np.float32))
        mse = np.mean((codebook[indices] - vectors) ** 2)
        self.assertLess(mse, 0.02)

    def test_reseed_handles_more_empty_clusters_than_batch_points(self):
        rng = np.random.default_rng(27)
        vectors = rng.standard_normal((1024, 8)).astype(np.float32)
        codebook, history = V.fit_codebook(vectors, 600, 100, 32, 2)
        self.assertEqual(codebook.shape, (600, 8))
        self.assertTrue(np.all(np.isfinite(codebook)))
        self.assertEqual(history[-1]["step"], 100)

    def test_grouped_preserves_tile_values(self):
        tiles = np.arange(512, dtype=np.float32).reshape(2, 256)
        grouped = V.grouped(tiles, 4)
        self.assertEqual(grouped.shape, (128, 4))
        np.testing.assert_array_equal(grouped.reshape(tiles.shape), tiles)


if __name__ == "__main__":
    unittest.main()
