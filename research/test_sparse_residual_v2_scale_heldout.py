from __future__ import annotations

import unittest

import numpy as np

from alternative_codec_v2_combined_codec import serialize_custom_stream
from full_pin_fast import encode
from sparse_residual_v2_scale_heldout import RATES, inspect_fixed_stream
from stq import pair_decode, tensor_core_perm
from stq_datafree import all_tiles, regularize


class ScaleHeldOutTest(unittest.TestCase):
    def test_fixed_stream_recovers_scales_and_framing(self):
        rng = np.random.default_rng(1001)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "held-out-fixed-scale-test")
        tiles = all_tiles(inner)
        role = {"original": original, "tiles": tiles, "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        selection = np.arange(64) % len(RATES)
        states = np.empty((64, 128), dtype=np.uint16)
        codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                              for rate in RATES])
        for option, rate in enumerate(RATES):
            indices = np.flatnonzero(selection == option)
            states[indices] = encode(tiles[indices][:, tensor_core_perm()], int(rate), 64, 2)
        stream = serialize_custom_stream(states, selection, np.zeros(64, dtype=np.int64),
                                         RATES, role["suh"], role["svh"])
        checked = inspect_fixed_stream(stream, role, codebooks)
        self.assertTrue(checked["scale_recovery_exact"])
        self.assertEqual(checked["padding_bytes"], 0)
        self.assertEqual(checked["custom_tiles"], 0)
        self.assertEqual(checked["framing_bytes"], 4)
        self.assertEqual(len(stream), 4 + checked["rate_map_bytes"] + checked["representation_map_bytes"] +
                         checked["trellis_bytes"] + checked["compressed_scale_bytes"])


if __name__ == "__main__":
    unittest.main()
