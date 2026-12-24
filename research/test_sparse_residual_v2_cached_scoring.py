from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sparse_residual_v2_cached_scoring import (build_operator_cache, cached_all_exact_option_deltas,
                                               parallel_all_exact_option_deltas)
from sparse_residual_v2_variable_rate import all_exact_option_deltas
from stq_datafree import all_tiles


class CachedScoringTest(unittest.TestCase):
    def test_cached_scores_are_bit_identical(self):
        rng = np.random.default_rng(1001)
        residual = rng.standard_normal((256, 256)).astype(np.float64)
        suh = (rng.standard_normal(256) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(256) * 0.04).astype(np.float16)
        baseline = all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
        alternatives = np.asarray([all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
                                   for _ in range(6)])
        cache = build_operator_cache(suh, svh, 256, 256)
        expected = all_exact_option_deltas(residual, suh, svh, baseline, alternatives)
        actual = cached_all_exact_option_deltas(residual, suh, svh, baseline, alternatives, cache)
        np.testing.assert_array_equal(actual, expected)
        residual2 = rng.standard_normal((256, 256)).astype(np.float64)
        expected2 = all_exact_option_deltas(residual2, suh, svh, baseline, alternatives)
        actual2 = cached_all_exact_option_deltas(residual2, suh, svh, baseline, alternatives, cache)
        np.testing.assert_array_equal(actual2, expected2)
        parallel = parallel_all_exact_option_deltas(residual2, suh, svh, baseline, alternatives, cache, 4)
        np.testing.assert_array_equal(parallel, expected2)
        with ThreadPoolExecutor(max_workers=4) as executor:
            persistent = parallel_all_exact_option_deltas(residual2, suh, svh, baseline, alternatives, cache, 4,
                                                          executor=executor)
            np.testing.assert_array_equal(persistent, expected2)
            repeated = parallel_all_exact_option_deltas(residual, suh, svh, baseline, alternatives, cache, 4,
                                                        executor=executor)
            np.testing.assert_array_equal(repeated, expected)


if __name__ == "__main__":
    unittest.main()
