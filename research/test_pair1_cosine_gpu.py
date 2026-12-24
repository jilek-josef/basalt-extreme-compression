from __future__ import annotations

import unittest

import numpy as np

from full_pin_fast import decode_states
from pair1_cosine_gpu import LIBRARY, select_normalized_cuda
from pair1_cosine_objective import select_normalized_tiles
from stq_datafree import all_tiles, regularize


@unittest.skipUnless(LIBRARY.is_file(), "build the CUDA normalized scorer first")
class Pair1CosineGpuTest(unittest.TestCase):
    def test_cuda_matches_cpu_selection_and_tiles(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "pair1-cosine-gpu-test")
        role = {"original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        full = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        short = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        expected = select_normalized_tiles(role, full, short, decode_states(full, 28), decode_states(short, 28), 1.0)
        actual = select_normalized_cuda(role, full, short, 1.0)
        np.testing.assert_array_equal(actual["states"], expected["states"])
        np.testing.assert_array_equal(actual["tiles"], expected["tiles"])
        np.testing.assert_array_equal(actual["public"], expected["public"])
        self.assertEqual(actual["changed_tiles"], expected["changed_tiles"])
        self.assertAlmostEqual(actual["normalized_objective"], expected["normalized_objective"], delta=1e-10)
        self.assertAlmostEqual(actual["baseline_normalized_objective"], expected["baseline_normalized_objective"], delta=1e-10)

    def test_zero_cosine_weight_matches_cpu(self):
        rng = np.random.default_rng(7003)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "pair1-mse-gpu-test")
        role = {"original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        full = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        short = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        expected = select_normalized_tiles(role, full, short, decode_states(full, 28), decode_states(short, 28), 0.0)
        actual = select_normalized_cuda(role, full, short, 0.0)
        np.testing.assert_array_equal(actual["states"], expected["states"])
        np.testing.assert_array_equal(actual["tiles"], expected["tiles"])


if __name__ == "__main__":
    unittest.main()
