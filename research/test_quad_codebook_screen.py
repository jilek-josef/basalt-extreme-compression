from __future__ import annotations

import unittest

import numpy as np

import quad_codebook_screen as Q


class QuadCodebookTest(unittest.TestCase):
    def test_product_table_byte_mapping(self):
        indices = np.arange(256)
        subcodebooks = np.stack([indices, indices + 1000, indices + 2000, indices + 3000]).astype(np.float16)
        table = Q.product_table(subcodebooks)
        np.testing.assert_array_equal(table[0x0102], [1, 1001, 2002, 3002])
        np.testing.assert_array_equal(table[0xFF00], [255, 1255, 2000, 3000])

    def test_history_metric_preserves_tile_group_shape(self):
        states = np.zeros((2, 64), dtype=np.uint16)
        tiles = np.ones((2, 256), dtype=np.float32)
        codebook = np.ones((65536, 4), dtype=np.float32)
        self.assertEqual(Q.reconstruction_mse(codebook, states, tiles), 0.0)

    def test_updates_use_counts_and_keep_unseen_entries(self):
        states = np.array([[0x0000, 0x0001, 0x0100, 0x0101]], dtype=np.uint16)
        targets = np.arange(16, dtype=np.float32).reshape(1, 16)
        previous = Q.initial_subcodebooks(28)
        updated = Q.update_subcodebooks(states, targets, previous, 0.0)
        self.assertAlmostEqual(float(updated[0, 0]), 2.0)
        self.assertAlmostEqual(float(updated[2, 0]), 6.0)
        self.assertTrue(np.all(np.isfinite(updated)))
        np.testing.assert_array_equal(updated[:, 255], previous[:, 255])


if __name__ == "__main__":
    unittest.main()
