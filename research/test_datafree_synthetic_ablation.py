from __future__ import annotations

import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
sys.path.insert(0, str(ROOT / "research"))

from ae_weight_screen import inverse_regularize, untile
from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from datafree_synthetic_ablation import RATES, coordinate_descent, quadratic_score, serialize_byte_preserving
from full_pin_fast import decode_states
from full_pin_fast import encode as encode_full_cpu
from original_domain_search import operators
from sparse_residual_v2_fullpin_cuda import encode as encode_full_cuda
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder, all_tiles, regularize


class SyntheticAblationTest(unittest.TestCase):
    def test_full_and_short_cuda_n28_match_cpu_references(self):
        tiles = np.random.default_rng(90210).standard_normal((8, 256), dtype=np.float32)
        permuted = tiles[:, tensor_core_perm()]
        full_cuda = encode_full_cuda(permuted, 28, pin_pass=64, workers=1)
        full_cpu = encode_full_cpu(permuted, 28, 64, 4)
        short_cuda_packed, short_cuda_recon = TileEncoder(1, "cuda").encode(tiles, 28, reconstruct=True)
        short_cpu_packed, short_cpu_recon = TileEncoder(1, "cpu").encode(tiles, 28, reconstruct=True)
        np.testing.assert_array_equal(full_cuda, full_cpu)
        np.testing.assert_array_equal(short_cuda_packed, short_cpu_packed)
        np.testing.assert_array_equal(short_cuda_recon, short_cpu_recon)
        np.testing.assert_array_equal(decode_states(full_cuda, 28), decode_states(full_cpu, 28))
        short_cuda = tile_codewords(short_cuda_packed, 28)
        np.testing.assert_array_equal(decode_states(short_cuda, 28), short_cuda_recon)

    def test_activation_quadratic_equals_direct_projection_error_change(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128), dtype=np.float32)
        residual_public = rng.standard_normal((128, 128), dtype=np.float32)
        baseline_public = original + residual_public
        suh = (rng.standard_normal(128) * 0.03).astype(np.float16)
        svh = rng.standard_normal(128).astype(np.float16)
        activations = rng.standard_normal((9, 128), dtype=np.float32)
        left, public_right, _, _ = operators(suh, svh, 0, 0)
        right = public_right @ activations.T.astype(np.float64)
        a = left.T @ left
        b = right @ right.T
        delta = rng.standard_normal((16, 16))
        residual = residual_public.astype(np.float64) @ activations.T.astype(np.float64)
        score = quadratic_score(residual, left, right, a, b, delta)
        delta_public = left @ delta @ public_right
        activations64 = activations.astype(np.float64)
        before = activations64 @ residual_public.astype(np.float64).T
        after = activations64 @ (residual_public.astype(np.float64) + delta_public).T
        expected = np.sum(after * after) - np.sum(before * before)
        self.assertAlmostEqual(score, float(expected), delta=max(1e-8, abs(float(expected)) * 2e-12))

    def test_serialization_preserves_historical_framing_and_byte_count(self):
        rng = np.random.default_rng(12051)
        selection = rng.integers(0, len(RATES), 64, dtype=np.int64)
        states = np.empty((64, 128), dtype=np.uint16)
        changed_states = np.empty_like(states)
        for tile, option in enumerate(selection):
            packed = rng.integers(0, 65536, (1, RATES[option]), dtype=np.uint16)
            states[tile] = tile_codewords(packed, int(RATES[option]))[0]
            changed_states[tile] = tile_codewords(packed ^ np.uint16(1), int(RATES[option]))[0]
        custom = np.zeros(64, dtype=np.int64)
        suh = np.linspace(0.01, 1.0, 128, dtype=np.float16)
        svh = np.linspace(-1.0, 1.0, 128, dtype=np.float16)
        standard = serialize_custom_stream(states, selection, custom, RATES, suh, svh)
        old_scale_bytes = int.from_bytes(standard[:4], "little")
        scale_data = suh.astype("<f2").tobytes() + svh.astype("<f2").tobytes()
        historical_scale = zlib.compress(scale_data, 0)
        historical = (len(historical_scale).to_bytes(4, "little") + standard[4:-old_scale_bytes] + historical_scale)
        self.assertNotEqual(len(historical), len(standard))
        codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                              for rate in RATES])
        baseline = decode_custom_stream(historical, RATES, 128, 128, codebooks)
        selected = serialize_byte_preserving(changed_states, baseline, historical)
        self.assertEqual(len(selected), len(historical))
        trellis_start = baseline["rate_map_bytes"] - baseline["trellis_bytes"]
        self.assertEqual(selected[:trellis_start], historical[:trellis_start])
        self.assertEqual(selected[baseline["rate_map_bytes"]:], historical[baseline["rate_map_bytes"]:])
        decoded = decode_custom_stream(selected, RATES, 128, 128, codebooks)
        np.testing.assert_array_equal(decoded["states"], changed_states)
        np.testing.assert_array_equal(decoded["selection"], selection)
        np.testing.assert_array_equal(decoded["custom"], custom)

    def test_coordinate_descent_preserves_or_improves_training_projection_error(self):
        rng = np.random.default_rng(8298)
        original = rng.standard_normal((128, 128), dtype=np.float32)
        inner, suh, svh = regularize(original, "synthetic-test")
        tiles = all_tiles(inner)
        permuted = tiles[:, tensor_core_perm()]
        full = encode_full_cuda(permuted, 28, pin_pass=64, workers=1)
        short = tile_codewords(TileEncoder(1, "cuda").encode(tiles, 28, reconstruct=False)[0], 28)
        full_tiles = decode_states(full, 28)
        short_tiles = decode_states(short, 28)
        activations = rng.standard_normal((128, 128), dtype=np.float32)
        chosen = coordinate_descent(original, short, short_tiles, full, short, full_tiles, short_tiles,
                                    suh, svh, activations, max_sweeps=2)
        baseline = inverse_regularize(untile(short_tiles, 128, 128), suh, svh)
        self.assertLessEqual(chosen["final_sse"], chosen["initial_sse"] + 1e-9)
        self.assertGreaterEqual(chosen["initial_sse"], 0)
        np.testing.assert_array_equal(chosen["public"],
                                      inverse_regularize(untile(chosen["tiles"], 128, 128), suh, svh))
        self.assertTrue(np.isfinite(baseline).all())


if __name__ == "__main__":
    unittest.main()
