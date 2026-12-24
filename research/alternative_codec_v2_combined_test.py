from __future__ import annotations

import unittest

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from alternative_codec_v2_pair import PERMUTATION, encode_custom
from full_pin_fast import encode
from stq import pair_decode
from stq_datafree import all_tiles, regularize


class AlternativeCodecV2CombinedTest(unittest.TestCase):
    def test_serialized_custom_representation_reconstructs_weights(self):
        rng = np.random.default_rng(12051)
        original = rng.normal(size=(128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "combined-codec-test")
        tiles = all_tiles(inner)
        rates = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
        codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                              for rate in rates])
        selection = np.arange(64) % len(rates)
        custom = (np.arange(64) % 3 == 0).astype(np.int64)
        states = np.empty((64, 128), dtype=np.uint16)
        for option, rate in enumerate(rates):
            for flag in (0, 1):
                indices = np.flatnonzero((selection == option) & (custom == flag))
                if not indices.size:
                    continue
                if flag:
                    states[indices] = encode_custom(tiles[indices][:, PERMUTATION], int(rate),
                                                   codebooks[option].astype(np.float32), 8, 2)
                else:
                    states[indices] = encode(tiles[indices][:, PERMUTATION], int(rate), 8, 2)
        stream = serialize_custom_stream(states, selection, custom, rates, suh, svh)
        decoded = decode_custom_stream(stream, rates, 128, 128, codebooks)
        np.testing.assert_array_equal(decoded["selection"], selection)
        np.testing.assert_array_equal(decoded["custom"], custom)
        np.testing.assert_array_equal(decoded["states"], states)
        np.testing.assert_array_equal(decoded["public"],
                                      __import__('ae_weight_screen').inverse_regularize(
                                          __import__('ae_weight_screen').untile(decoded["tiles"], 128, 128),
                                          suh.astype(np.float16), svh.astype(np.float16)))


if __name__ == "__main__":
    unittest.main()
