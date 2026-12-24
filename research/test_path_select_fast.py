from __future__ import annotations

import unittest

import numpy as np

from full_pin_fast import encode
from path_select_fast import select_paths
from stq import tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder, all_tiles


class PathSelectFastTest(unittest.TestCase):
    def test_selection_does_not_increase_original_error(self):
        rng = np.random.default_rng(53)
        original = rng.standard_normal((256, 256)).astype(np.float32)
        inner = rng.standard_normal((256, 256)).astype(np.float32)
        role = {"role": "gate", "original": original,
                "tiles": all_tiles(inner),
                "suh": (rng.standard_normal(256) * 0.03).astype(np.float16),
                "svh": rng.standard_normal(256).astype(np.float16),
                "pair1_relative_mse": 0.0}
        packed, _ = TileEncoder(2, "cpu").encode(role["tiles"], 28, reconstruct=False)
        short_states = tile_codewords(packed, 28)
        full_states = encode(role["tiles"][:, tensor_core_perm()], 28, 64, 2)
        result, selected = select_paths(role, short_states, full_states, 28)
        self.assertEqual(selected.shape, short_states.shape)
        self.assertLessEqual(result["selected_relative_mse"],
                             min(result["shortened_relative_mse"], result["full_pin_relative_mse"]) + 1e-7)


if __name__ == "__main__":
    unittest.main()
