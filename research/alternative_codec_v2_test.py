from __future__ import annotations

import unittest

import numpy as np

from alternative_codec_v2_pair import decode_custom, encode_custom, update_codebook, PERMUTATION
from full_pin_fast import decode_states, encode
from stq import pair_decode
from alternative_codec_v2_quad import decode_quad, encode_quad
from alternative_codec_v2_exact import original_adjoint, original_gradient
from alternative_codec_v2_full import decode_byte_stream, encode_byte_stream
from quad_trellis import pack_states
from rans import StaticModel
from ae_weight_screen import inverse_regularize, untile
from quad_trellis import GroupSearch, joint_pair_codebooks
from stq_datafree import all_tiles, regularize


class AlternativeCodecV2Test(unittest.TestCase):
    def test_custom_wrapper_matches_full_pin_reference(self):
        rng = np.random.default_rng(12051)
        tiles = rng.normal(size=(3, 256)).astype(np.float32)
        codebook = pair_decode(np.arange(65536, dtype=np.uint16), 28).view("<f2").astype(np.float32)
        expected = encode(tiles[:, PERMUTATION], 28, 8, 2)
        actual = encode_custom(tiles[:, PERMUTATION], 28, codebook, 8, 2)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(decode_custom(actual, codebook), decode_states(actual, 28))

    def test_quad_cpp_matches_python_search_and_decode(self):
        rng = np.random.default_rng(8298)
        tiles = rng.normal(size=(2, 256)).astype(np.float32)
        codebooks = joint_pair_codebooks(28).astype(np.float32)
        expected = np.asarray([GroupSearch(28, 4, codebooks).run(tile[PERMUTATION], pin_pass=8)
                               for tile in tiles])
        actual = encode_quad(tiles[:, PERMUTATION], codebooks, 8, 2)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.all(np.isfinite(decode_quad(actual, codebooks))))

    def test_original_operator_is_self_adjoint(self):
        rng = np.random.default_rng(31)
        suh = rng.normal(size=128).astype(np.float16)
        svh = rng.normal(size=128).astype(np.float16)
        x = rng.normal(size=(128, 128)).astype(np.float32)
        y = rng.normal(size=(128, 128)).astype(np.float32)
        left = np.sum(inverse_regularize(x, suh, svh).astype(np.float64) * y)
        right = np.sum(x.astype(np.float64) * original_adjoint(y, suh, svh))
        self.assertAlmostEqual(left / right, 1.0, places=6)

    def test_original_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(147)
        original = rng.normal(size=(128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "gradient-test")
        role = {"original": original, "tiles": all_tiles(inner), "suh": suh, "svh": svh}
        restored = role["tiles"][:1].copy()
        restored[0, 0] += 0.1
        gradient, error = original_gradient(role, restored, np.array([0]))
        epsilon = 1e-4
        restored[0, 0] += epsilon
        _, changed = original_gradient(role, restored, np.array([0]))
        predicted = 2 * gradient[0, 0] * epsilon
        self.assertAlmostEqual((changed - error) / predicted, 1.0, places=2)

    def test_complete_byte_stream_round_trip(self):
        rng = np.random.default_rng(234)
        states = rng.integers(0, 65536, size=(4, 128), dtype=np.uint16)
        packed = pack_states(states, 28, 2)
        columns = packed.view(np.uint8).reshape(len(packed), 56)
        frequencies = np.stack([StaticModel(np.bincount(columns[:2, j], minlength=256), precision=12).freq
                                for j in range(56)])
        streams, models = encode_byte_stream(packed, frequencies)
        restored = decode_byte_stream(streams, models, len(packed))
        np.testing.assert_array_equal(restored, packed)

    def test_update_uses_conditional_means_and_prior(self):
        codebook = np.zeros((65536, 2), dtype=np.float32)
        initial = np.ones_like(codebook)
        states = np.array([[2] * 128], dtype=np.uint16)
        tiles = np.zeros((1, 256), dtype=np.float32)
        tiles[:, PERMUTATION] = 3.0
        updated, info = update_codebook(states, tiles, initial, codebook, 128.0)
        self.assertEqual(info["seen_states"], 1)
        self.assertAlmostEqual(float(updated[2, 0]), 2.0, places=6)
        self.assertAlmostEqual(float(updated[2, 1]), 2.0, places=6)
        np.testing.assert_array_equal(updated[3], codebook[3])


if __name__ == "__main__":
    unittest.main()
