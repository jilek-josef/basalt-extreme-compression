from __future__ import annotations

import itertools
import unittest

import numpy as np

from alternative_codec_experiment import binned_moments, lloyd_max_at_penalty, lloyd_max_candidates, metadata_bytes
from lattice_weight_codec import (decode_coordinates, decode_lattice_points, decode_vectors, encode_coordinates,
                                  encode_vectors, entropy_bits, ideal_coordinate_bpw, lattice_points, nearest_d4)


class AlternativeCodecTest(unittest.TestCase):
    def test_d4_matches_local_brute_force(self):
        rng = np.random.default_rng(12051)
        points = rng.normal(size=(24, 4)) * 1.3
        offsets = np.asarray(list(itertools.product((-2, -1, 0, 1, 2), repeat=4)))
        encoded = nearest_d4(points)
        for point, actual in zip(points, encoded):
            candidates = np.floor(point)[:, None] + offsets.T
            candidates = candidates[:, candidates.sum(axis=0).astype(np.int64) % 2 == 0]
            expected = np.min(np.sum((candidates - point[:, None]) ** 2, axis=0))
            self.assertAlmostEqual(np.sum((actual - point) ** 2), expected, places=10)

    def test_lattice_rans_round_trip_d4_and_e8(self):
        rng = np.random.default_rng(8298)
        values = rng.normal(size=(32, 8)).astype(np.float32)
        for family in ("d4", "e8"):
            points = lattice_points(values, family, 0.9)
            stream, frequencies = encode_coordinates(points)
            restored = decode_coordinates(stream, frequencies, points.size, points.shape)
            np.testing.assert_array_equal(restored, points)
            decoded = decode_lattice_points(restored, family, 0.9)
            self.assertEqual(decoded.shape, (values.size,))
            rate = ideal_coordinate_bpw(points, 100 * values.size, 100)
            self.assertGreater(rate, entropy_bits(np.bincount(points.ravel() + 128, minlength=256)) / points.size)

    def test_vector_dictionary_rans_round_trip(self):
        rng = np.random.default_rng(234)
        values = rng.normal(size=(16, 8)).astype(np.float32)
        for family in ("d4", "e8"):
            points = lattice_points(values, family, 1.2)
            stream, dictionary, frequencies = encode_vectors(points)
            restored = decode_vectors(stream, dictionary, frequencies, len(points), points.shape[1])
            np.testing.assert_array_equal(restored, points)
            self.assertEqual(dictionary.dtype, np.int8)

    def test_lloyd_max_is_a_partition_with_transmitted_centers(self):
        rng = np.random.default_rng(31)
        values = rng.normal(size=(8, 256)).astype(np.float32)
        _, counts, sums, squares = binned_moments(values)
        low = lloyd_max_at_penalty(counts, sums, squares, 8, 0.0)
        high = lloyd_max_at_penalty(counts, sums, squares, 8, 1000.0)
        self.assertEqual(len(low["starts"]), 7)
        self.assertEqual(low["counts"].sum(), values.size)
        self.assertTrue(np.all(low["counts"] > 0))
        self.assertLess(entropy_bits(high["counts"]), entropy_bits(low["counts"]))

    def test_lloyd_max_candidates_fit_accounted_target(self):
        rng = np.random.default_rng(147)
        values = rng.normal(size=(4, 256)).astype(np.float32)
        overhead = metadata_bytes(2304, 5120, "lloyd_max", 8)
        candidates = lloyd_max_candidates(values, 2304 * 5120, overhead, iterations=8)
        self.assertTrue(candidates)
        self.assertTrue(all(c["ideal_bpw"] <= 1.7600694444444445 for c in candidates))
        self.assertEqual(candidates[0]["counts"].sum(), values.size)


if __name__ == "__main__":
    unittest.main()
