from __future__ import annotations

import unittest

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from full_pin_fast import encode
from stq import pair_decode
from stq_datafree import TileEncoder, all_tiles, regularize


class AlternativeCodecV2ExtendedRatesTest(unittest.TestCase):
    def test_expanded_alphabet_stream_reconstructs_weights(self):
        rng = np.random.default_rng(3436)
        original = rng.normal(size=(128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "expanded-rate-test")
        tiles = all_tiles(inner)
        rates = np.asarray([24, 26, 28, 30, 32, 34, 36], dtype=np.int64)
        codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                              for rate in rates])
        selection = np.arange(64) % len(rates)
        custom = np.zeros(64, dtype=np.int64)
        states = np.empty((64, 128), dtype=np.uint16)
        for option, rate in enumerate(rates):
            indices = np.flatnonzero(selection == option)
            states[indices] = encode(tiles[indices], int(rate), 8, 2)
        stream = serialize_custom_stream(states, selection, custom, rates, suh, svh)
        decoded = decode_custom_stream(stream, rates, 128, 128, codebooks)
        np.testing.assert_array_equal(decoded["selection"], selection)
        np.testing.assert_array_equal(decoded["states"], states)
        np.testing.assert_array_equal(decoded["suh"], suh.astype(np.float16))
        np.testing.assert_array_equal(decoded["svh"], svh.astype(np.float16))

    def test_rate_22_is_rejected_by_native_pair1_encoder(self):
        rng = np.random.default_rng(22)
        tiles = rng.normal(size=(2, 256)).astype(np.float32)
        with self.assertRaises(RuntimeError):
            TileEncoder(1, "cpu").encode(tiles, 22, reconstruct=False)


if __name__ == "__main__":
    unittest.main()
