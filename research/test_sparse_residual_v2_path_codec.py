from __future__ import annotations

import unittest

import numpy as np

from ae_weight_screen import inverse_regularize, untile
from full_pin_fast import decode_states, encode
from sparse_residual_v2_path_codec import decode_rate_map_prefix, decode_stream, serialize_stream
from sparse_residual_v2_variable_rate import encode_rate_map
from stq import tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder


class PathCodecTest(unittest.TestCase):
    def test_map_prefix_stops_before_payload(self):
        rng = np.random.default_rng(8)
        selection = rng.integers(0, 5, 257)
        encoded = encode_rate_map(selection, 5) + b"variable-rate payload"
        decoded, consumed = decode_rate_map_prefix(encoded, len(selection), 5)
        np.testing.assert_array_equal(decoded, selection)
        self.assertEqual(encoded[consumed:], b"variable-rate payload")

    def test_complete_stream_round_trip(self):
        rng = np.random.default_rng(29)
        rates = np.array([24, 26, 28, 30, 32])
        tiles = rng.standard_normal((64, 256)).astype(np.float32)
        permuted = tiles[:, tensor_core_perm()]
        encoder = TileEncoder(2, "cpu")
        full_states = []
        short_states = []
        for rate in rates:
            full_states.append(encode(permuted, int(rate), 64, 2))
            packed, _ = encoder.encode(tiles, int(rate), reconstruct=False)
            short_states.append(tile_codewords(packed, int(rate)))
        full_states = np.asarray(full_states)
        short_states = np.asarray(short_states)
        selection = np.arange(64) % len(rates)
        short = (np.arange(64) % 3 == 0).astype(np.int64)
        states = np.where(short[:, None] != 0,
                          short_states[selection, np.arange(64)], full_states[selection, np.arange(64)])
        suh = (rng.standard_normal(128) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(128) * 0.04).astype(np.float16)
        stream = serialize_stream(states, selection, rates, suh, svh)
        decoded = decode_stream(stream, rates, 128, 128)
        np.testing.assert_array_equal(decoded["selection"], selection)
        np.testing.assert_array_equal(decoded["states"], states)
        expected_tiles = np.empty_like(tiles)
        for option, rate in enumerate(rates):
            indices = np.flatnonzero(selection == option)
            expected_tiles[indices] = decode_states(states[indices], int(rate))
        np.testing.assert_array_equal(decoded["tiles"], expected_tiles)
        expected_public = inverse_regularize(untile(expected_tiles, 128, 128), suh, svh)
        np.testing.assert_array_equal(decoded["public"], expected_public)
        np.testing.assert_array_equal(decoded["suh"], suh)
        np.testing.assert_array_equal(decoded["svh"], svh)
        self.assertEqual(len(stream), decoded["map_bytes"] + decoded["trellis_bytes"] + decoded["scale_bytes"])
        with self.assertRaises(ValueError):
            decode_stream(stream + b"trailing", rates, 128, 128)


if __name__ == "__main__":
    unittest.main()
