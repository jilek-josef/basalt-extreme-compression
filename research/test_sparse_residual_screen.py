from __future__ import annotations

import unittest

import numpy as np

import sparse_residual_screen as S


class SparseResidualTest(unittest.TestCase):
    def test_rice_position_round_trip(self):
        cases = [
            np.array([], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([0, 1, 17, 255, 1023], dtype=np.int64),
            np.array([3, 4, 5, 6, 7, 1023], dtype=np.int64),
        ]
        for positions in cases:
            with self.subTest(positions=positions):
                encoded = S.encode_positions(positions, 1024)
                decoded = S.decode_positions(encoded, len(positions), 1024)
                np.testing.assert_array_equal(decoded, positions)

    def test_rice_stream_has_exact_accounted_size(self):
        rng = np.random.default_rng(18)
        positions = np.sort(rng.choice(4096, 127, replace=False)).astype(np.int64)
        encoded = S.encode_positions(positions, 4096)
        gaps = S.sorted_gaps(positions)
        rice_bits, payload_bits = S.rice_parameter(gaps, 4096)
        self.assertEqual(encoded[0], rice_bits)
        self.assertEqual(len(encoded), 1 + (payload_bits + 7) // 8)
        self.assertEqual(S.position_stream_size(positions, 4096), (rice_bits, len(encoded)))

    def test_int8_values_include_fp16_scale(self):
        values = np.array([-3.0, -0.25, 0.0, 0.5, 2.0], dtype=np.float32)
        scale, codes, decoded = S.quantize_int8(values)
        self.assertEqual(scale.dtype, np.float16)
        self.assertEqual(codes.dtype, np.int8)
        self.assertEqual(codes.nbytes, len(values))
        self.assertLessEqual(float(np.max(np.abs(values - decoded))), float(scale) * 0.50001)

    def test_global_correction_metrics_match_dense_reconstruction(self):
        rng = np.random.default_rng(91)
        original = rng.standard_normal((16, 16)).astype(np.float32)
        reconstructed = (original + rng.standard_normal(original.shape) * 0.1).astype(np.float32)
        residual = original - reconstructed
        stats = S.base_statistics(original, reconstructed)
        positions, correction, info = S.global_correction(residual, 17)
        metrics = S.corrected_metrics(stats, original, reconstructed, residual, positions, correction)
        restored = reconstructed.copy()
        restored.ravel()[positions] += correction
        reference = restored.astype(np.float64) - original.astype(np.float64)
        np.testing.assert_allclose(metrics["mse"], np.mean(reference * reference), rtol=1e-9, atol=1e-14)
        self.assertLess(metrics["relative_mse"], S.metrics_from_sums(**stats)["relative_mse"])
        self.assertEqual(info["correction_bytes"], info["position_bytes"] + 17 + 2)
        decoded_positions = S.decode_positions(S.encode_positions(positions, residual.size), 17, residual.size)
        np.testing.assert_array_equal(decoded_positions, positions)

    def test_tile_correction_order_and_byte_cap(self):
        residual = np.zeros((16, 32), dtype=np.float32)
        residual[0, 0] = 1.0
        residual[0, 1] = 0.5
        residual[0, 16] = 2.0
        residual[0, 17] = 1.0
        positions, correction, info = S.tile_correction(residual, 2)
        np.testing.assert_array_equal(positions, [0, 1, 16, 17])
        np.testing.assert_allclose(np.abs(correction), [1.0, 0.5, 2.0, 1.0], rtol=0.02)
        self.assertEqual(info["correction_bytes"], 2 + 2 * 4)
        capped_positions, _, capped_info = S.tile_correction(residual, 2, max_correction_bytes=8)
        np.testing.assert_array_equal(capped_positions, [0, 1, 16])
        self.assertEqual(capped_info["correction_bytes"], 8)
        self.assertLessEqual(capped_info["correction_bytes"], 8)

    def test_empty_correction_preserves_metrics(self):
        rng = np.random.default_rng(7)
        original = rng.standard_normal((16, 16)).astype(np.float32)
        restored = rng.standard_normal((16, 16)).astype(np.float32)
        stats = S.base_statistics(original, restored)
        metrics = S.corrected_metrics(stats, original, restored, original - restored,
                                      np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
        self.assertAlmostEqual(metrics["relative_mse"], stats["sse"] / stats["reference_energy"])


if __name__ == "__main__":
    unittest.main()
