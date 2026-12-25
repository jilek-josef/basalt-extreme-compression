from __future__ import annotations

import unittest

import numpy as np

from full_pin_fast import encode as encode_cpu
from sparse_residual_v2_fullpin_cuda import encode as encode_cuda
from sparse_residual_v2_fullpin_cuda import encode_natural as encode_natural_cuda
from stq import tensor_core_perm


class FullPinCudaTest(unittest.TestCase):
    def test_random_tiles_match_cpu_at_all_combined_rates(self):
        rng = np.random.default_rng(12051)
        tiles = rng.standard_normal((5, 256)).astype(np.float32)
        for rate in (24, 26, 28, 30, 32):
            with self.subTest(rate=rate):
                expected = encode_cpu(tiles, rate, 64, 4)
                actual = encode_cuda(tiles, rate, 64, 1)
                np.testing.assert_array_equal(actual, expected)

    def test_runtime_pin_32_also_matches_cpu(self):
        rng = np.random.default_rng(8298)
        tiles = rng.standard_normal((5, 256)).astype(np.float32)
        expected = encode_cpu(tiles, 28, 32, 4)
        actual = encode_cuda(tiles, 28, 32, 1)
        np.testing.assert_array_equal(actual, expected)

    def test_1024_tile_batch_boundary_matches_cpu(self):
        rng = np.random.default_rng(7003)
        tiles = rng.standard_normal((1025, 256)).astype(np.float32)
        expected = encode_cpu(tiles, 28, 64, 4)
        actual = encode_cuda(tiles, 28, 64, 1)
        np.testing.assert_array_equal(actual, expected)

    def test_natural_layout_matches_permuted_entry(self):
        rng = np.random.default_rng(7003)
        tiles = rng.standard_normal((1025, 256), dtype=np.float32)
        permuted = tiles[:, tensor_core_perm()]
        for rate in (24, 26, 28, 30, 32):
            with self.subTest(rate=rate):
                expected = encode_cuda(permuted, rate, 64, 1)
                actual = encode_natural_cuda(tiles, rate, 64, 1)
                np.testing.assert_array_equal(actual, expected)

    def test_reused_device_workspace_is_overwritten(self):
        rng = np.random.default_rng(1001)
        workspace = np.empty((5, 256), dtype=np.float32)
        for _ in range(2):
            tiles = rng.standard_normal((5, 256)).astype(np.float32)
            expected = encode_cpu(tiles, 28, 64, 4)
            actual = encode_cuda(tiles, 28, 64, 1, workspace)
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
