from __future__ import annotations

import unittest

import numpy as np

from full_pin_fast import decode_states, encode
from quad_trellis import GroupSearch
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder


class FullPinFastTest(unittest.TestCase):
    def test_cpp_matches_reference_and_production(self):
        rng = np.random.default_rng(20261223)
        tiles = rng.standard_normal((4, 256)).astype(np.float32)
        permuted = tiles[:, tensor_core_perm()]
        pair = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
        reference = GroupSearch(28, 2, pair)
        expected = {pin: np.asarray([reference.run(tile, pin_pass=pin) for tile in permuted])
                    for pin in (32, 64)}
        for pin in (32, 64):
            actual = encode(permuted, 28, pin, 2)
            np.testing.assert_array_equal(actual, expected[pin])
            self.assertTrue(np.all(np.isfinite(decode_states(actual, 28))))
        production, _ = TileEncoder(2, "cpu").encode(tiles, 28, reconstruct=False)
        np.testing.assert_array_equal(encode(permuted, 28, 32, 2), tile_codewords(production, 28))


if __name__ == "__main__":
    unittest.main()
