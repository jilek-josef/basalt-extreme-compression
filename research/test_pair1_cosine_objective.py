from __future__ import annotations

import unittest

import numpy as np

from ae_weight_screen import inverse_regularize, reconstruction_metrics, untile
from full_pin_fast import decode_states, encode
from pair1_cosine_objective import objective_metrics, select_normalized_tiles, select_states
from quad_trellis import pack_states
from stq import tile_codewords
from stq_datafree import TileEncoder, all_tiles, regularize


class Pair1CosineObjectiveTest(unittest.TestCase):
    def make_role(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "pair1-cosine-objective-test")
        return {"original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}

    def test_cosine_objective_improves_and_roundtrips(self):
        role = self.make_role()
        full = encode(role["tiles"], 28, 64, 2)
        packed, _ = TileEncoder(1, "cpu").encode(role["tiles"], 28, reconstruct=False)
        short = tile_codewords(packed, 28)
        full_tiles = decode_states(full, 28)
        short_tiles = decode_states(short, 28)
        baseline_public = inverse_regularize(untile(short_tiles, 128, 128), role["suh"], role["svh"])
        baseline = objective_metrics(role["original"], baseline_public, 1.0)
        selected = select_states(role, full, short, full_tiles, short_tiles, cosine_weight=1.0)
        self.assertLessEqual(selected["objective"], baseline["objective"])
        self.assertLessEqual(selected["relative_mse"], baseline["relative_mse"] * 2)
        np.testing.assert_array_equal(selected["states"], tile_codewords(pack_states(selected["states"], 28, 2), 28))
        restored_tiles = decode_states(selected["states"], 28)
        np.testing.assert_array_equal(restored_tiles, selected["tiles"])
        restored = inverse_regularize(untile(restored_tiles, 128, 128), role["suh"], role["svh"])
        np.testing.assert_array_equal(restored, selected["public"])
        metrics = reconstruction_metrics(role["original"], restored)
        self.assertAlmostEqual(metrics["relative_mse"], selected["relative_mse"], places=12)
        self.assertAlmostEqual(metrics["cosine"], selected["cosine"], delta=1e-7)

    def test_zero_cosine_weight_cannot_worsen_mse(self):
        role = self.make_role()
        full = encode(role["tiles"], 28, 64, 2)
        packed, _ = TileEncoder(1, "cpu").encode(role["tiles"], 28, reconstruct=False)
        short = tile_codewords(packed, 28)
        full_tiles = decode_states(full, 28)
        short_tiles = decode_states(short, 28)
        baseline = reconstruction_metrics(role["original"], inverse_regularize(
            untile(short_tiles, 128, 128), role["suh"], role["svh"]))
        selected = select_states(role, full, short, full_tiles, short_tiles, cosine_weight=0.0)
        self.assertLessEqual(selected["relative_mse"], baseline["relative_mse"])

    def test_normalized_cosine_selection_improves_tile_objective(self):
        role = self.make_role()
        full = encode(role["tiles"], 28, 64, 2)
        packed, _ = TileEncoder(1, "cpu").encode(role["tiles"], 28, reconstruct=False)
        short = tile_codewords(packed, 28)
        selected = select_normalized_tiles(role, full, short, decode_states(full, 28),
                                           decode_states(short, 28), cosine_weight=1.0)
        self.assertLessEqual(selected["normalized_objective"], selected["baseline_normalized_objective"])
        np.testing.assert_array_equal(selected["states"], tile_codewords(pack_states(selected["states"], 28, 2), 28))
        restored = inverse_regularize(untile(decode_states(selected["states"], 28), 128, 128),
                                      role["suh"], role["svh"])
        np.testing.assert_array_equal(restored, selected["public"])

    def test_invalid_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            select_states({}, None, None, None, None, cosine_weight=-1.0)


if __name__ == "__main__":
    unittest.main()
