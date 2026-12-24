from __future__ import annotations

import unittest

import numpy as np

from ae_weight_screen import untile
from path_pool_screen import candidate_tiles, select_pool
from quad_codebook_screen import sample_coordinates
from stq import tile_codewords
from stq_datafree import TileEncoder, all_tiles


class PathPoolScreenTest(unittest.TestCase):
    def test_pool_selection_does_not_increase_original_error(self):
        rng = np.random.default_rng(61)
        inner = rng.standard_normal((256, 256)).astype(np.float32)
        role = {"original": rng.standard_normal((256, 256)).astype(np.float32),
                "tiles": all_tiles(inner),
                "suh": (rng.standard_normal(256) * 0.03).astype(np.float16),
                "svh": rng.standard_normal(256).astype(np.float16)}
        coordinates = [(0, 0), (16, 16), (128, 128), (240, 240)]
        candidates = candidate_tiles(role, coordinates, [32, 64], 28, 2)
        packed, restored = TileEncoder(2, "cpu").encode(role["tiles"], 28, reconstruct=True)
        states = tile_codewords(packed, 28)
        _, info = select_pool(role, states, untile(restored, 256, 256), candidates, coordinates, [32, 64], 28)
        self.assertLessEqual(info["metrics"]["relative_mse"], info["baseline_metrics"]["relative_mse"] + 1e-7)


if __name__ == "__main__":
    unittest.main()
