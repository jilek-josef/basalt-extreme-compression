from __future__ import annotations

import unittest

import numpy as np

import sparse_residual_v2_variable_rate as S


class VariableRateTest(unittest.TestCase):
    def test_rate_map_round_trip_and_metadata_size(self):
        rng = np.random.default_rng(4)
        for selection in (np.zeros(37, dtype=np.int64), np.arange(37) % 8,
                          rng.integers(0, 8, 1000)):
            encoded = S.encode_rate_map(selection, 8)
            decoded = S.decode_rate_map(encoded, len(selection), 8)
            np.testing.assert_array_equal(decoded, selection)
            self.assertGreaterEqual(len(encoded), 2 * 8 + 1 + 4)

    def test_exact_option_delta_matches_dense_public_error(self):
        rng = np.random.default_rng(19)
        residual = rng.standard_normal((128, 128)).astype(np.float64)
        suh = (rng.standard_normal(128) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(128) * 0.04).astype(np.float16)
        baseline = rng.standard_normal(256).astype(np.float32)
        alternatives = rng.standard_normal((4, 256)).astype(np.float32)
        scores = S.exact_option_deltas(residual, suh, svh, 0, 0, baseline, alternatives)
        from original_domain_search import operators
        left, right, _, _ = operators(suh, svh, 0, 0)
        expected = []
        for alternative in alternatives:
            delta = left @ (alternative - baseline).reshape(16, 16).astype(np.float64) @ right
            changed = residual + delta
            expected.append(float(np.sum(changed * changed) - np.sum(residual * residual)))
        np.testing.assert_allclose(scores, expected, rtol=1e-9, atol=1e-10)

    def test_block_vectorized_deltas_match_scalar(self):
        rng = np.random.default_rng(27)
        residual = rng.standard_normal((256, 256)).astype(np.float64)
        suh = (rng.standard_normal(256) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(256) * 0.04).astype(np.float16)
        from stq_datafree import all_tiles
        baseline = all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
        alternatives = np.asarray([all_tiles(rng.standard_normal((256, 256)).astype(np.float32)) for _ in range(3)])
        actual = S.all_exact_option_deltas(residual, suh, svh, baseline, alternatives)
        expected = np.empty_like(actual)
        for index in range(len(baseline)):
            row, col = divmod(index, 16)
            expected[index] = S.exact_option_deltas(residual, suh, svh, row * 16, col * 16,
                                                    baseline[index], alternatives[:, index])
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)

    def test_correction_option_uses_quantized_gain_and_charges_stream(self):
        original = np.array([1.0, -2.0, 0.5, 0.1], dtype=np.float32)
        baseline = np.zeros(4, dtype=np.float32)
        option = S.exact_correction_option(original, baseline, 2)
        restored = baseline.copy()
        restored.ravel()[option["positions"]] += option["values"]
        before = float(np.sum((baseline - original) ** 2))
        after = float(np.sum((restored - original) ** 2))
        self.assertAlmostEqual(option["sse_reduction"], before - after, delta=1e-6)
        self.assertEqual(option["correction_bytes"], option["position_bytes"] + 2 + 2)
        self.assertEqual(len(option["positions"]), 2)

    def test_optimizer_respects_exact_byte_budget_and_improves(self):
        rng = np.random.default_rng(8)
        rates = np.array([24, 26, 28, 30, 32, 34, 36, 38])
        tile_count = 128
        baseline_error = rng.uniform(0.08, 0.12, tile_count)
        slope = rng.uniform(0.005, 0.02, tile_count)
        deltas = (rates[None, :] - 28) * slope[:, None]
        deltas += rng.normal(0, 0.0001, deltas.shape)
        deltas[:, 2] = 0.0
        selection, encoded, info = S.optimize_selection(deltas, rates)
        self.assertLessEqual(info["sample_bytes"], info["sample_baseline_bytes"])
        self.assertLess(info["predicted_sse_change"], 0.0)
        np.testing.assert_array_equal(S.decode_rate_map(encoded, tile_count, len(rates)), selection)
        self.assertEqual(info["trellis_bytes"], 2 * int(rates[selection].sum()))
        self.assertEqual(info["map_bytes"], len(encoded))

    def test_repair_handles_tight_budget(self):
        rates = np.array([24, 26, 28, 30, 32])
        deltas = np.tile((rates - 28) * -0.01, (8, 1))
        selection = np.full(8, 4, dtype=np.int64)
        repaired = S.repair_selection(selection, deltas, rates, 8 * 28 - 3)
        self.assertLessEqual(int(rates[repaired].sum()), 8 * 28 - 3)


if __name__ == "__main__":
    unittest.main()
