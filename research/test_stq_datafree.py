import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "basalt" / "tools" / "convert"))
import exl3
import stq
import stq_datafree as S


class DataFreeTest(unittest.TestCase):
    def test_signs_match_fixed_sequence(self):
        got = S.signs(0, "expert", 6)
        np.testing.assert_array_equal(got, [1, 1, 1, -1, -1, -1])

    def test_sign_seed_changes_rotation_and_default_is_stable(self):
        rng = np.random.default_rng(91)
        original = rng.standard_normal((256, 256)).astype(np.float32)
        default_inner, _, _ = S.regularize(original, "seed-test")
        zero_inner, _, _ = S.regularize(original, "seed-test", 0)
        other_inner, other_suh, other_svh = S.regularize(original, "seed-test", 1)
        np.testing.assert_array_equal(default_inner, zero_inner)
        self.assertFalse(np.array_equal(zero_inner, other_inner))
        self.assertEqual(other_suh.shape, (256,))
        self.assertEqual(other_svh.shape, (256,))

    def test_hadamard_matches_reference_and_inverts(self):
        rng = np.random.default_rng(1701)
        m = rng.normal(size=(3, 128)).astype(np.float32)
        h = exl3.hadamard()
        expected = m @ h
        got = S.fwht(m)
        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(S.fwht(got), m, rtol=2e-6, atol=2e-6)

    def test_hadamard_multiple_runs(self):
        rng = np.random.default_rng(812)
        m = rng.normal(size=(3, 256)).astype(np.float32)
        h = exl3.hadamard()
        expected = np.concatenate((m[:, :128] @ h, m[:, 128:] @ h), axis=1)
        got = S.fwht(m)
        self.assertEqual(got.shape, m.shape)
        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-6)

    def test_tile_sampling_and_order(self):
        inner = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
        tiles = S.all_tiles(inner)
        np.testing.assert_array_equal(tiles[0].reshape(16, 16), inner[:16, :16])
        np.testing.assert_array_equal(tiles[1].reshape(16, 16), inner[:16, 16:32])
        np.testing.assert_array_equal(tiles[16].reshape(16, 16), inner[16:32, :16])
        self.assertEqual(S.sample_tiles(inner).shape, (48, 256))

    def test_pair_major_round_trip(self):
        packed = np.arange(8 * 28, dtype=np.uint16).reshape(8, 28)
        pair_major = S.pair_major_tiles(packed, 32, 64)
        self.assertEqual(pair_major.shape, (1, 4, 2, 28))
        np.testing.assert_array_equal(pair_major[0, 0, 0], packed[0])
        np.testing.assert_array_equal(pair_major[0, 0, 1], packed[1])
        np.testing.assert_array_equal(pair_major[0, 1, 0], packed[2])
        restored = stq.pair_major_to_pack(pair_major, 4, 2, 28)
        np.testing.assert_array_equal(restored.reshape(packed.shape), packed)


if __name__ == "__main__":
    unittest.main()
