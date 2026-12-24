from __future__ import annotations

import itertools
import unittest

import numpy as np

from e8p14 import (base_shapes, decode_vectors, encode_vectors, normalized_mse,
                   quantize_vectors, refine_shape_indices, select_shape_indices, shape_errors)


class E8P14Test(unittest.TestCase):
    def test_shape_enumeration(self):
        shapes = base_shapes()
        self.assertEqual(shapes.shape, (256, 8))
        self.assertEqual(np.sum(np.sum(shapes[:227] ** 2, axis=1) <= 10.0), 227)
        np.testing.assert_allclose(np.sum(shapes[227:] ** 2, axis=1), 12.0)

    def test_parity_search_matches_bruteforce(self):
        rng = np.random.default_rng(20261223)
        shapes = base_shapes()[::37]
        vectors = rng.standard_normal((5, 8)).astype(np.float32)
        actual = shape_errors(vectors, shapes)
        sign_patterns = np.asarray(list(itertools.product((-1.0, 1.0), repeat=8)))
        for i, vector in enumerate(vectors):
            for j, shape in enumerate(shapes):
                required = int(round(float(shape.sum()))) & 1
                best = np.inf
                for signs in sign_patterns:
                    if int(np.sum(signs < 0)) & 1 != required:
                        continue
                    for shift in (-0.25, 0.25):
                        error = float(np.sum((signs * shape + shift - vector) ** 2))
                        best = min(best, error)
                self.assertAlmostEqual(actual[i, j], best, delta=1e-5)

    def test_encode_decode_round_trip_and_lattice_membership(self):
        rng = np.random.default_rng(79)
        vectors = rng.standard_normal((37, 8)).astype(np.float32)
        shapes = base_shapes()
        indices, sign_code, shift_code, restored = encode_vectors(vectors, shapes)
        decoded = decode_vectors(indices, sign_code, shift_code, shapes)
        np.testing.assert_allclose(restored, decoded, rtol=0, atol=1e-6)
        sums = decoded.sum(axis=1)
        self.assertTrue(np.all(np.abs(sums - np.rint(sums)) < 1e-5))
        self.assertTrue(np.all(np.rint(sums).astype(np.int64) % 2 == 0))

    def test_shape_selection_and_blocked_encoding(self):
        rng = np.random.default_rng(83)
        vectors = rng.standard_normal((1024, 8)).astype(np.float32)
        shapes = base_shapes()
        selected = select_shape_indices(vectors, shapes, 64)
        self.assertEqual(len(selected), 64)
        self.assertEqual(len(np.unique(selected)), 64)
        subset = shapes[selected]
        self.assertGreaterEqual(normalized_mse(vectors, subset), normalized_mse(vectors, shapes))
        refined = refine_shape_indices(vectors, shapes, selected, iterations=2)
        self.assertLessEqual(normalized_mse(vectors, shapes[refined]), normalized_mse(vectors, subset))
        indices, signs, shifts, restored = quantize_vectors(vectors, shapes[refined], block=13)
        expected = encode_vectors(vectors, subset)
        np.testing.assert_array_equal(indices, expected[0])
        np.testing.assert_array_equal(signs, expected[1])
        np.testing.assert_array_equal(shifts, expected[2])
        np.testing.assert_allclose(restored, expected[3], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
