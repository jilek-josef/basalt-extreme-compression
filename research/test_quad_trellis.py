from __future__ import annotations

import unittest

import numpy as np

import quad_trellis as Q
from stq import pair_decode, tensor_core_perm, tile_codewords, tile_weights
from stq_datafree import TileEncoder


class QuadTrellisTest(unittest.TestCase):
    def test_pair_windows_match_reference(self):
        rng = np.random.default_rng(71)
        packed = rng.integers(0, 65536, (3, 28), dtype=np.uint16)
        np.testing.assert_array_equal(Q.group_codewords(packed, 28, 2), tile_codewords(packed, 28))

    def test_pair_search_matches_reference_encoder(self):
        rng = np.random.default_rng(83)
        tile = rng.standard_normal(256).astype(np.float32)
        expected, _ = TileEncoder(1, "cpu").encode(tile[None, :], 28)
        codebook = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
        states = Q.GroupSearch(28, 2, codebook).run(tile[tensor_core_perm()])
        actual = Q.pack_states(states[None, :], 28, 2)
        np.testing.assert_array_equal(actual, expected)

    def test_quad_pack_round_trip(self):
        rng = np.random.default_rng(97)
        packed = rng.integers(0, 65536, (2, 28), dtype=np.uint16)
        states = Q.group_codewords(packed, 28, 4)
        actual = Q.pack_states(states, 28, 4)
        np.testing.assert_array_equal(actual, packed)

    def test_quad_search_and_reconstruction(self):
        rng = np.random.default_rng(101)
        tile = rng.standard_normal(256).astype(np.float32)
        pair = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
        codebook = np.concatenate([pair, pair], axis=1)
        states = Q.GroupSearch(28, 4, codebook).run(tile[tensor_core_perm()])
        packed = Q.pack_states(states[None, :], 28, 4)
        np.testing.assert_array_equal(Q.group_codewords(packed, 28, 4), states[None, :])
        restored = Q.decode_groups(packed, 28, 4, codebook)
        self.assertEqual(restored.shape, (1, 256))
        self.assertTrue(np.all(np.isfinite(restored)))

    def test_joint_codebook_and_search_round_trip(self):
        rng = np.random.default_rng(107)
        tile = rng.standard_normal(256).astype(np.float32)
        for rate in (28, 38):
            codebooks = Q.joint_pair_codebooks(rate)
            words = np.arange(65536, dtype=np.uint16)
            expected = pair_decode(words, rate).view("<f2").astype(np.float32)
            for phase in (0, 1):
                np.testing.assert_array_equal(codebooks[phase, :, 2:], expected)
            states = Q.GroupSearch(rate, 4, codebooks).run(tile[tensor_core_perm()], pin_pass=32)
            packed = Q.pack_states(states[None, :], rate, 4)
            np.testing.assert_array_equal(Q.group_codewords(packed, rate, 4), states[None, :])
            restored = Q.decode_groups(packed, rate, 4, codebooks)
            self.assertTrue(np.all(np.isfinite(restored)))

    def test_weighted_search_changes_costs_not_bitstream_layout(self):
        rng = np.random.default_rng(109)
        tile = rng.standard_normal(256).astype(np.float32)
        pair = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
        search = Q.GroupSearch(28, 2, pair)
        weights = np.tile(np.array([0.25, 4.0], dtype=np.float32), (128, 1))
        states = search.run(tile[tensor_core_perm()], weights=weights)
        packed = Q.pack_states(states[None, :], 28, 2)
        np.testing.assert_array_equal(Q.group_codewords(packed, 28, 2), states[None, :])
        with self.assertRaises(ValueError):
            search.run(tile[tensor_core_perm()], weights=np.zeros((128, 1), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
