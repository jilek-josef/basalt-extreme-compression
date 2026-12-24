from __future__ import annotations

import unittest

import numpy as np

from sparse_residual_v2_path_variable import evaluate_role
from stq_datafree import all_tiles


class PathVariableTest(unittest.TestCase):
    def test_combined_candidate_round_trips_and_preserves_v2(self):
        rng = np.random.default_rng(55)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        role = {
            "role": "synthetic",
            "original": original,
            "tiles": all_tiles(rng.standard_normal((128, 128)).astype(np.float32)),
            "suh": (rng.standard_normal(128) * 0.03).astype(np.float16),
            "svh": (rng.standard_normal(128) * 0.04).astype(np.float16),
            "pair1_relative_mse": 1.0,
            "pair1_cosine": 0.0,
        }
        v2 = {"candidate_relative_mse": 1.0, "candidate_mse": 1.0, "candidate_bytes": 4096,
              "candidate_cosine": 0.0, "candidate_effective_bpw": 1.0}
        result = evaluate_role(role, 12051, np.array([24, 26, 28, 30, 32]), 4, v2, None)
        self.assertLessEqual(result["candidate_bytes"], result["baseline_bytes"])
        self.assertLessEqual(result["candidate_relative_mse"], result["v2_reproduction_relative_mse"])
        self.assertEqual(len(result["path_selection_results"]), 5)
        self.assertTrue(result["roundtrip"]["states_exact"])
        self.assertTrue(result["roundtrip"]["public_weights_exact"])
        self.assertEqual(result["candidate_bytes"], result["map_bytes"] + result["trellis_bytes"] +
                         result["scale_bytes"])

    def test_held_out_uses_decoded_v2_baseline(self):
        rng = np.random.default_rng(77)
        role = {
            "role": "synthetic",
            "original": rng.standard_normal((128, 128)).astype(np.float32),
            "tiles": all_tiles(rng.standard_normal((128, 128)).astype(np.float32)),
            "suh": (rng.standard_normal(128) * 0.03).astype(np.float16),
            "svh": (rng.standard_normal(128) * 0.04).astype(np.float16),
            "pair1_relative_mse": 1.0,
            "pair1_cosine": 0.0,
        }
        result = evaluate_role(role, 1001, np.array([24, 26, 28, 30, 32]), 4, None, None)
        self.assertEqual(result["strongest_v2_relative_mse"], result["v2_reproduction_relative_mse"])
        self.assertEqual(result["strongest_v2_bytes"], result["v2_reproduction_bytes"])
        self.assertTrue(result["v2_roundtrip"]["public_weights_exact"])
        self.assertEqual(result["v2_reproduction_bytes"], result["v2_map_bytes"] +
                         result["v2_trellis_bytes"] + result["v2_scale_bytes"])


if __name__ == "__main__":
    unittest.main()
