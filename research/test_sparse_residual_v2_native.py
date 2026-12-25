from __future__ import annotations

import unittest
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "basalt" / "tools" / "convert"))

from ae_weight_screen import inverse_regularize as reference_inverse
from quad_trellis import pack_states as reference_pack_states
from sparse_residual_v2_cached_scoring import _score_block, build_operator_cache
from sparse_residual_v2_native import (inverse_regularize, lagrangian_selection, native_scoring_compatible,
                                       pack_states, parallel_score_blocks, repair_selection, score_block)
from stq_datafree import all_tiles
from sparse_residual_v2_variable_rate import lagrangian_selection as reference_selection
from sparse_residual_v2_variable_rate import repair_selection as reference_repair
from sparse_residual_v2_variable_rate import optimize_selection, encode_rate_map, decode_rate_map
import sparse_residual_v2_variable_rate as variable


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.original_lagrangian = variable.lagrangian_selection
        self.original_repair = variable.repair_selection

    def tearDown(self):
        variable.lagrangian_selection = self.original_lagrangian
        variable.repair_selection = self.original_repair

    def test_native_packing_matches_reference_at_every_rate(self):
        rng = np.random.default_rng(1001)
        states = rng.integers(0, 65536, (17, 128), dtype=np.uint16)
        for rate in range(24, 65, 2):
            with self.subTest(rate=rate):
                expected = reference_pack_states(states, rate, 2)
                actual = pack_states(states, rate, 2)
                np.testing.assert_array_equal(actual, expected)

    def test_native_lagrangian_matches_reference(self):
        rng = np.random.default_rng(7003)
        rates = np.array([24, 26, 28, 30, 32], dtype=np.int64)
        for count in (1, 7, 128):
            deltas = rng.standard_normal((count, len(rates)))
            for target in (count * 24, count * 27, count * 28, count * 30, count * 32):
                with self.subTest(count=count, target=target):
                    expected = reference_selection(deltas, rates, target)
                    for workers in (1, 2, 4, 8):
                        actual = lagrangian_selection(deltas, rates, target, workers)
                        np.testing.assert_array_equal(actual, expected)

    def test_native_repair_matches_python_budgets_and_ties(self):
        rng = np.random.default_rng(33)
        rates = np.array([24, 26, 28, 30, 32], dtype=np.int64)
        for count in (1, 2, 7, 64):
            deltas = rng.standard_normal((count, len(rates)))
            for selection in (np.zeros(count, dtype=np.int64),
                              np.full(count, 2, dtype=np.int64),
                              np.full(count, 4, dtype=np.int64),
                              rng.integers(0, len(rates), count)):
                words = int(rates[selection].sum())
                for target in (max(count * 24, words - 7), max(count * 24, words - 2), words, words + 2, words + 7):
                    with self.subTest(count=count, target=target):
                        expected = reference_repair(selection, deltas, rates, target)
                        actual = repair_selection(selection, deltas, rates, target)
                        np.testing.assert_array_equal(actual, expected)
        tied = np.zeros((4, len(rates)), dtype=np.float64)
        tied[:, 0] = 2.0
        tied[:, 1] = 1.0
        tied[:, 3] = -1.0
        tied[:, 4] = -2.0
        selection = np.full(4, 2, dtype=np.int64)
        for target in (4 * 28 - 4, 4 * 28 + 4):
            expected = reference_repair(selection, tied, rates, target)
            actual = repair_selection(selection, tied, rates, target)
            np.testing.assert_array_equal(actual, expected)

    def test_native_inverse_is_bitwise_identical(self):
        rng = np.random.default_rng(12051)
        inner = rng.standard_normal((256, 256), dtype=np.float32)
        suh = rng.standard_normal(256).astype(np.float16)
        svh = rng.standard_normal(256).astype(np.float16)
        expected = reference_inverse(inner, suh, svh)
        for workers in (1, 2, 4, 8):
            with self.subTest(workers=workers):
                np.testing.assert_array_equal(inverse_regularize(inner, suh, svh, workers), expected)

    def test_native_block_scoring_is_bitwise_identical(self):
        if not native_scoring_compatible():
            self.skipTest("system CBLAS differs from this interpreter's NumPy BLAS")
        rng = np.random.default_rng(7003)
        residual = rng.standard_normal((256, 256))
        suh = (rng.standard_normal(256) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(256) * 0.04).astype(np.float16)
        baseline = all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
        alternatives = np.asarray([baseline] + [all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
                                                for _ in range(9)])
        cache = build_operator_cache(suh, svh, 256, 256)
        with ThreadPoolExecutor(max_workers=4) as executor, \
                patch("sparse_residual_v2_native.score_block", wraps=score_block) as native_score:
            actual = parallel_score_blocks(cache, residual, baseline, alternatives, executor)
        self.assertEqual(native_score.call_count, len(cache))
        for block in cache:
            indices, expected = _score_block(block, residual, baseline, alternatives)
            np.testing.assert_array_equal(actual[indices], expected)

    def test_native_selection_preserves_complete_optimizer_and_map(self):
        rng = np.random.default_rng(29)
        rates = np.array([24, 26, 28, 30, 32], dtype=np.int64)
        deltas = rng.standard_normal((128, len(rates)))
        expected, expected_map, expected_info = optimize_selection(deltas, rates)
        import sparse_residual_v2_variable_rate as variable
        variable.lagrangian_selection = lagrangian_selection
        variable.repair_selection = repair_selection
        actual, actual_map, actual_info = optimize_selection(deltas, rates)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual_map, expected_map)
        self.assertEqual(actual_info["trellis_bytes"], expected_info["trellis_bytes"])
        np.testing.assert_array_equal(decode_rate_map(actual_map, len(actual), len(rates)), actual)


if __name__ == "__main__":
    unittest.main()
