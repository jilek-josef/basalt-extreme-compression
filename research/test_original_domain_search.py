from __future__ import annotations

import unittest

import numpy as np

from ae_weight_screen import inverse_regularize
from original_domain_search import decoded_bit_flips, operators, residual_form
from stq import tile_weights


class OriginalDomainSearchTest(unittest.TestCase):
    def test_local_quadratic_matches_full_inverse_transform(self):
        rng = np.random.default_rng(20261223)
        inner = np.zeros((256, 256), dtype=np.float32)
        inner[16:32, 144:160] = rng.standard_normal((16, 16))
        suh = rng.standard_normal(256).astype(np.float16) * 0.03
        svh = rng.standard_normal(256).astype(np.float16)
        full_delta = inverse_regularize(inner, suh, svh).astype(np.float64)
        left, right, a, b = operators(suh, svh, 16, 144)
        local_delta = left @ inner[16:32, 144:160].astype(np.float64) @ right
        np.testing.assert_allclose(local_delta, full_delta[:128, 128:], rtol=2e-5, atol=2e-6)
        residual = rng.standard_normal((256, 256))
        g = residual_form(residual, 16, 144, left, right)
        delta = inner[16:32, 144:160].astype(np.float64)
        expected = 2 * np.sum(residual[:128, 128:] * local_delta) + np.sum(local_delta ** 2)
        actual = 2 * np.sum(g * delta) + np.sum((a @ delta) * (delta @ b))
        self.assertAlmostEqual(actual, expected, delta=max(1e-8, abs(expected) * 2e-5))

    def test_bit_variants_are_valid_decodable_tiles(self):
        rng = np.random.default_rng(37)
        packed = rng.integers(0, 65536, 28, dtype=np.uint16)
        original = tile_weights(packed[None, :], 28).view("<f2").astype(np.float32)[0]
        variants = decoded_bit_flips(packed, 28)
        self.assertEqual(variants.shape, (448, 256))
        self.assertTrue(np.all(np.isfinite(variants)))
        self.assertTrue(np.all(np.any(variants != original[None, :], axis=1)))


if __name__ == "__main__":
    unittest.main()
