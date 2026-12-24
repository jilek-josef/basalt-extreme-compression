from __future__ import annotations

import unittest

import numpy as np

import ae_weight_screen as A


class AutoencoderScreenTest(unittest.TestCase):
    def test_latent_quantization_is_int8_with_fixed_step(self):
        values = np.array([-10.0, -4.0, -0.1, 0.0, 0.1, 3.99, 10.0])
        quantized = A.quantize_latent(values)
        self.assertEqual(float(quantized.min()), -4.0)
        self.assertEqual(float(quantized.max()), 127 / 32)
        np.testing.assert_array_equal(quantized * 32, np.rint(quantized * 32))

    def test_inverse_regularize_round_trip(self):
        rng = np.random.default_rng(4)
        original = rng.standard_normal((256, 256)).astype(np.float32)
        inner, suh, svh = A.regularize(original, "inverse-test")
        scale = np.float32(1.07)
        reconstructed = A.inverse_regularize(inner * scale, (suh / scale).astype(np.float16), svh.astype(np.float16))
        relative_rms = np.linalg.norm(reconstructed - original) / np.linalg.norm(original)
        self.assertLess(relative_rms, 0.001)

    def test_one_training_step_updates_finite_parameters(self):
        rng = np.random.default_rng(8)
        parameters = A.initial_parameters(8, 4, 2, 0)
        moments = {name: np.zeros_like(value) for name, value in parameters.items()}
        variances = {name: np.zeros_like(value) for name, value in parameters.items()}
        x = rng.standard_normal((32, 8)).astype(np.float32)
        before = float(np.mean((A.forward(parameters, x) - x) ** 2))
        A.train_step(parameters, moments, variances, 1, x, 0.001)
        after = float(np.mean((A.forward(parameters, x) - x) ** 2))
        self.assertLess(after, before)
        self.assertTrue(all(np.all(np.isfinite(value)) for value in parameters.values()))

    def test_effective_rate_includes_scales_and_shared_decoder(self):
        parameters = A.initial_parameters(256, 128, 56, 0)
        decoder_bytes, bpw = A.effective_bpw(28, parameters)
        self.assertGreater(decoder_bytes, 0)
        self.assertGreater(bpw, 1.75)
        self.assertLess(bpw, 1.761)


if __name__ == "__main__":
    unittest.main()
