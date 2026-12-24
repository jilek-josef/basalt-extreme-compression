from __future__ import annotations

import itertools
import unittest

import numpy as np

from ecasq_weight_codec import (approximate_dp, decode_ecasq, encode_ecasq, exact_dp, expected_metrics,
                                interval_tables, refine)


class ECASQWeightTest(unittest.TestCase):
    def test_paper_three_entry_example(self):
        metrics = expected_metrics(np.array([0.0, 1.0, 10.0]), np.array([0.0, 10.0]))
        self.assertAlmostEqual(metrics["expected_mse"], 9.0, places=12)
        np.testing.assert_allclose(metrics["counts"], [1.9, 1.1])
        self.assertAlmostEqual(metrics["entropy"], 0.9480782435939055, places=12)

    def test_exact_dp_matches_brute_force(self):
        x = np.array([-1.0, -0.2, 0.1, 0.4, 0.8, 1.3, 2.0])
        multiplier = 0.2
        energy = float(x @ x)

        def objective(q):
            metrics = expected_metrics(x, q)
            return metrics["expected_mse"] / energy + multiplier * metrics["entropy"]

        expected = np.inf
        for internal_count in range(3):
            for internal in itertools.combinations(x[1:-1], internal_count):
                q = np.asarray([x[0], *internal, x[-1]])
                expected = min(expected, objective(q))
        actual = exact_dp(x, 4, multiplier)
        self.assertAlmostEqual(objective(actual), expected, places=10)

    def test_approximate_dp_matches_brute_force_surrogate(self):
        x = np.array([-1.0, -0.2, 0.1, 0.4, 0.8, 1.3, 2.0])
        multiplier = 0.2
        energy = float(x @ x)

        def objective(q):
            metrics = expected_metrics(x, q)
            return metrics["expected_mse"] / energy + multiplier * metrics["surrogate_entropy"]

        expected = np.inf
        for internal_count in range(3):
            for internal in itertools.combinations(x[1:-1], internal_count):
                q = np.asarray([x[0], *internal, x[-1]])
                expected = min(expected, objective(q))
        actual = approximate_dp(x, x, 4, multiplier)
        self.assertAlmostEqual(objective(actual), expected, places=10)

    def test_interval_cost_matches_direct_definition(self):
        x = np.array([0.0, 0.2, 0.7, 1.0])
        c, u, d, _ = interval_tables(x, x)
        self.assertAlmostEqual(c[0, 3], 0.2 * 0.8 + 0.3 * 0.7, places=12)
        self.assertAlmostEqual(u[0, 3], 0.0 + 0.2 + 0.7 + 1.0, places=12)
        self.assertAlmostEqual(d[0, 3] + 1.0, 1.0 + 0.8 + 0.3 + 0.0, places=12)

    def test_realization_is_deterministic_and_rans_round_trips(self):
        rng = np.random.default_rng(12051)
        x = rng.normal(size=97)
        q = np.linspace(x.min(), x.max(), 9).astype(np.float16)
        first = encode_ecasq(x, q, 8298)
        second = encode_ecasq(x, q, 8298)
        np.testing.assert_array_equal(first["symbols"], second["symbols"])
        symbols, restored = decode_ecasq(first, len(x))
        np.testing.assert_array_equal(symbols, first["symbols"])
        np.testing.assert_array_equal(restored, first["restored"])
        self.assertEqual(first["payload_bytes"],
                         len(first["stream"]) + len(first["framing"]) + len(first["metadata"]))

    def test_refinement_does_not_worsen_exact_lagrangian(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=40)
        p = np.linspace(x.min(), x.max(), 24).astype(np.float16).astype(np.float64)
        p[0], p[-1] = x.min(), x.max()
        q = approximate_dp(x, p, 6, 0.1)
        refined = refine(x, p, q, 0.1, rounds=2)
        energy = float(x @ x)
        old = expected_metrics(x, q)
        new = expected_metrics(x, refined)
        self.assertLessEqual(new["expected_mse"] / energy + 0.1 * new["entropy"],
                             old["expected_mse"] / energy + 0.1 * old["entropy"] + 1e-12)


if __name__ == "__main__":
    unittest.main()
