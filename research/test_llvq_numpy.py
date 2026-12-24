from __future__ import annotations

import unittest

import numpy as np

from llvq_numpy import (build_tables, encode_directions, golay_words, normalized_points,
                        pack_shapes, rank_points, unrank_points, unpack_shapes)


class LlvqNumpyTest(unittest.TestCase):
    def test_golay_and_reference_shape_cardinalities(self):
        words = np.asarray(golay_words(), dtype=np.uint64)
        weights = np.array([int(word).bit_count() for word in words])
        self.assertEqual(len(np.unique(words)), 4096)
        np.testing.assert_array_equal(np.bincount(weights, minlength=25)[[0, 8, 12, 16, 24]],
                                      [1, 759, 2576, 759, 1])
        self.assertEqual(build_tables(192).shape_count, 111043117458001)
        shell8 = build_tables(128)
        self.assertEqual(shell8.shape_count, 1041831750961)
        self.assertEqual(shell8.shape_bits, 40)

    def test_zero_and_encoded_shapes_round_trip(self):
        tables = build_tables(128)
        first, cosets = unrank_points(tables, np.array([0]))
        self.assertEqual(rank_points(tables, cosets, first)[0], 0)
        zero = np.zeros((1, 24), dtype=np.int64)
        zero_shape = rank_points(tables, np.array([0]), zero)
        decoded_zero, _ = unrank_points(tables, zero_shape)
        np.testing.assert_array_equal(decoded_zero, zero)
        rng = np.random.default_rng(812)
        blocks = rng.standard_normal((16, 24)).astype(np.float32)
        encoded = encode_directions(blocks, tables, shells=(2, 3, 4, 5, 6, 7, 8))
        restored, restored_cosets = unrank_points(tables, encoded["shapes"])
        np.testing.assert_array_equal(restored, encoded["points"])
        np.testing.assert_array_equal(restored_cosets, encoded["cosets"])
        np.testing.assert_allclose(np.linalg.norm(normalized_points(restored), axis=1), 1,
                                   atol=1e-6, rtol=1e-6)

    def test_all_coset_boundaries_round_trip(self):
        tables = build_tables(128)
        points, cosets = unrank_points(tables, tables.offsets[:-1])
        np.testing.assert_array_equal(cosets, np.arange(8192))
        np.testing.assert_array_equal(rank_points(tables, cosets, points), tables.offsets[:-1])

    def test_packed_shape_and_gain_fields(self):
        tables = build_tables(128)
        shapes = np.array([0, 1, 12345, tables.shape_count - 1], dtype=np.uint64)
        for gain_bits in (1, 2):
            gains = np.arange(len(shapes), dtype=np.uint64) % (1 << gain_bits)
            payload, bits = pack_shapes(shapes, gains, tables.shape_bits, gain_bits)
            self.assertEqual(bits, tables.shape_bits + gain_bits)
            decoded_shapes, decoded_gains = unpack_shapes(payload, len(shapes), tables.shape_bits, gain_bits)
            np.testing.assert_array_equal(decoded_shapes, shapes)
            np.testing.assert_array_equal(decoded_gains, gains)


if __name__ == "__main__":
    unittest.main()
