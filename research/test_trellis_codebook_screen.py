from __future__ import annotations

import unittest

import numpy as np

import trellis_codebook_screen as T
from stq import pair_decode, tile_weights


class TrellisCodebookTest(unittest.TestCase):
    def test_original_codebook_decodes_identically(self):
        rng = np.random.default_rng(33)
        packed = rng.integers(0, 65536, (2, 28), dtype=np.uint16)
        codebook = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2")
        expected = tile_weights(packed, 28).view("<f2").astype(np.float32)
        actual = T.decode_with_codebook(packed, 28, codebook)
        np.testing.assert_array_equal(actual, expected)

    def test_conditional_means_use_seen_codewords_only(self):
        packed = np.zeros((1, 28), dtype=np.uint16)
        tiles = np.zeros((1, 256), dtype=np.float32)
        codebook, counts = T.conditional_codebook(packed, tiles, 28)
        self.assertEqual(counts.sum(), 128)
        self.assertEqual(codebook[0, 0], 0)
        self.assertEqual(codebook[0, 1], 0)
        baseline = pair_decode(np.array([1], dtype=np.uint16), 28).view("<f2")[0]
        np.testing.assert_array_equal(codebook[1], baseline)
        restored = T.decode_with_codebook(packed, 28, codebook)
        np.testing.assert_array_equal(restored, tiles)


if __name__ == "__main__":
    unittest.main()
