from __future__ import annotations

import unittest

import numpy as np

from entropy_trellis_screen import (decode_streams, encode, encode_streams, fit_context_models,
                                    penalty_table, transition_cost)
from full_pin_fast import decode_states, encode as full_pin_encode
from quad_trellis import pack_states
from stq import tensor_core_perm, tile_codewords


@unittest.skipUnless(__import__('pathlib').Path('build/research/libentropin.so').is_file(),
                     "build the entropy-priced encoder first")
class EntropyTrellisScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2401)
        cls.tiles = rng.standard_normal((12, 256)).astype(np.float32)
        cls.permuted = cls.tiles[:, tensor_core_perm()]
        cls.states = encode(cls.permuted, 28, None, 0.0)

    def test_raw_initial_state_rans_and_packed_state_round_trip(self):
        models = fit_context_models(self.states, 28, 8)
        streams, initial_data, payload_bytes = encode_streams(self.states, models, 28, 8)
        restored = decode_streams(streams, models, len(self.states), 28, 8, initial_data)
        np.testing.assert_array_equal(restored, self.states)
        packed = pack_states(self.states, 28, 2)
        np.testing.assert_array_equal(tile_codewords(packed, 28), self.states)
        self.assertGreater(payload_bytes, 0)

    def test_normal_pin_matches_full_pin(self):
        expected = full_pin_encode(self.permuted, 28, 64, 4)
        np.testing.assert_array_equal(self.states, expected)

    def test_no_penalty_is_deterministic(self):
        models = fit_context_models(self.states, 28, 8)
        states = encode(self.permuted, 28, penalty_table(models), 0.0)
        np.testing.assert_array_equal(states, self.states)

    def test_lagrangian_does_not_regress(self):
        models = fit_context_models(self.states, 28, 8)
        penalties = penalty_table(models)
        lambda_value = 0.01
        candidate = encode(self.permuted, 28, penalties, lambda_value)
        restored = decode_states(candidate, 28)
        baseline = decode_states(self.states, 28)
        candidate_objective = np.sum((restored - self.tiles) ** 2, axis=1, dtype=np.float64) + \
            lambda_value * transition_cost(candidate, penalties, 28, 8)
        baseline_objective = np.sum((baseline - self.tiles) ** 2, axis=1, dtype=np.float64) + \
            lambda_value * transition_cost(self.states, penalties, 28, 8)
        self.assertLessEqual(float(np.mean(candidate_objective)), float(np.mean(baseline_objective)) + 1e-4)


if __name__ == "__main__":
    unittest.main()
