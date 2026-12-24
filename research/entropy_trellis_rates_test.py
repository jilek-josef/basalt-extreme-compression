from __future__ import annotations

import unittest

import numpy as np

from entropy_trellis_screen import decode_streams, encode, encode_streams, fit_context_models
from quad_trellis import pack_states
from stq import tensor_core_perm, tile_codewords


class EntropyTrellisRatesTest(unittest.TestCase):
    def test_higher_rate_sequential_rans_and_packed_round_trips(self):
        rng = np.random.default_rng(3032)
        tiles = rng.normal(size=(7, 256)).astype(np.float32)
        for rate in (30, 32):
            with self.subTest(rate=rate):
                states = encode(tiles[:, tensor_core_perm()], rate, None, 0.0, workers=2)
                for shift in (0, 8):
                    models = fit_context_models(states, rate, shift)
                    streams, initial, payload = encode_streams(states, models, rate, shift)
                    restored = decode_streams(streams, models, len(states), rate, shift, initial)
                    np.testing.assert_array_equal(restored, states)
                    self.assertEqual(len(initial), 2 * len(states))
                    self.assertGreater(payload, len(initial) + 4 * 127)
                packed = pack_states(states, rate, 2)
                np.testing.assert_array_equal(tile_codewords(packed, rate), states)


if __name__ == "__main__":
    unittest.main()
