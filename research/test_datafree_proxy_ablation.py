from __future__ import annotations

import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

import alternative_codec_v2_combined as combined
from ae_weight_screen import inverse_regularize, reconstruction_metrics, untile
from alternative_codec_v2_combined_codec import decode_custom_stream, serialize_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from datafree_proxy_ablation import (RATES, all_weighted_deltas, apply_row_gram, build_weighted_cache,
                                     downstream_refinement, normalized_mean_square, output_metrics, row_gram_sse,
                                     select_states, serialize_with_scale_payload, silu, weighted_direction,
                                     weighted_score)
from full_pin_fast import decode_states, encode
from path_select_fast import select_direction
from sparse_residual_v2_fullcuda_native import NativeRoleEncoder
from sparse_residual_v2_variable_rate import decode_rate_map, optimize_selection
from stq import pair_decode, tensor_core_perm, tile_codewords
from stq_datafree import TileEncoder, all_tiles, regularize


class DataFreeProxyTest(unittest.TestCase):
    def test_normalized_mean_square_and_floor(self):
        values = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        weights = normalized_mean_square(values, axis=0)
        np.testing.assert_allclose(weights, [3.0, 0.1, 0.1])
        self.assertEqual(weights.shape, (3,))

    def test_weighted_score_matches_dense_error(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        suh = (rng.standard_normal(128) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(128) * 0.04).astype(np.float16)
        row_weights = normalized_mean_square(rng.random((128, 16)), axis=1)
        col_weights = normalized_mean_square(rng.random((128, 16)), axis=1)
        cache = build_weighted_cache(suh, svh, 128, 128, row_weights, col_weights)
        block = cache[0]
        residual = rng.standard_normal((128, 128)).astype(np.float64)
        delta = rng.standard_normal((16, 16)).astype(np.float64)
        score = weighted_score(residual, block["left"][0], block["right"][0],
                               block["a"][0], block["b"][0], delta, 0, 0, row_weights, col_weights)
        public_delta = block["left"][0] @ delta @ block["right"][0]
        changed = residual + public_delta
        weighted_residual = residual * np.sqrt(row_weights)[:, None] * np.sqrt(col_weights)[None, :]
        expected = float(np.sum((weighted_residual + public_delta) ** 2) - np.sum(weighted_residual ** 2))
        self.assertAlmostEqual(score, expected, delta=1e-7)

    def test_all_weighted_deltas_match_dense_error(self):
        rng = np.random.default_rng(104729)
        residual = rng.standard_normal((128, 128))
        baseline = rng.standard_normal((64, 256)).astype(np.float32)
        alternatives = rng.standard_normal((3, 64, 256)).astype(np.float32)
        suh = rng.uniform(0.5, 1.5, 128).astype(np.float16)
        svh = rng.uniform(0.5, 1.5, 128).astype(np.float16)
        row_weights = rng.uniform(0.5, 1.5, 128)
        col_weights = rng.uniform(0.5, 1.5, 128)
        cache = build_weighted_cache(suh, svh, 128, 128, row_weights, col_weights)
        actual = all_weighted_deltas(residual, baseline, alternatives, cache, row_weights, col_weights)
        weighted_residual = residual * np.sqrt(row_weights)[:, None] * np.sqrt(col_weights)[None, :]
        for tile in (0, 7, 63):
            for alternative in range(3):
                delta = (alternatives[alternative, tile] - baseline[tile]).reshape(16, 16).astype(np.float64)
                public_delta = cache[0]["left"][tile] @ delta @ cache[0]["right"][tile]
                expected = float(np.sum((weighted_residual + public_delta) ** 2 - weighted_residual ** 2))
                self.assertAlmostEqual(actual[tile, alternative], expected, delta=1e-6)

    def test_row_gram_scores_match_dense_correlated_error(self):
        rng = np.random.default_rng(13007)
        suh = rng.uniform(0.5, 1.5, 128).astype(np.float16)
        svh = rng.uniform(0.5, 1.5, 128).astype(np.float16)
        cache = build_weighted_cache(suh, svh, 128, 128, None, None)
        down = rng.standard_normal((64, 128))
        gram = down.T @ down
        apply_row_gram(cache, gram)
        residual = rng.standard_normal((128, 128))
        baseline = rng.standard_normal((64, 256)).astype(np.float32)
        alternatives = rng.standard_normal((2, 64, 256)).astype(np.float32)
        actual = all_weighted_deltas(residual, baseline, alternatives, cache, None)
        for alternative in range(2):
            delta = (alternatives[alternative, 0] - baseline[0]).reshape(16, 16).astype(np.float64)
            public_delta = cache[0]["left"][0] @ delta @ cache[0]["right"][0]
            expected = float(2 * np.sum((gram @ residual) * public_delta) +
                             np.sum((gram @ public_delta) * public_delta))
            self.assertAlmostEqual(actual[0, alternative], expected, delta=1e-6)
        self.assertAlmostEqual(row_gram_sse(residual, cache), float(np.sum((gram @ residual) * residual)), delta=1e-6)

    def test_weighted_direction_uses_each_tiles_operator(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "proxy-direction-test")
        tiles = all_tiles(inner)
        full_states = encode(tiles[:, tensor_core_perm()], 28, 64, 2)
        packed, _ = TileEncoder(1, "cpu").encode(tiles, 28, reconstruct=False)
        short_states = tile_codewords(packed, 28)
        full_tiles = decode_states(full_states, 28)
        short_tiles = decode_states(short_states, 28)
        expected, _, info = select_direction({"original": original, "tiles": tiles, "suh": suh, "svh": svh},
                                             full_states, short_states, 28)
        cache = build_weighted_cache(suh, svh, 128, 128, None, None)
        actual = weighted_direction(original, full_states, short_states, full_tiles, short_tiles,
                                    np.full(64, 2, dtype=np.int64), suh, svh, cache, True, None, None)
        self.assertEqual(actual["accepted"], info["accepted_tiles"])
        np.testing.assert_array_equal(actual["states"], expected)

    def test_downstream_refinement_uses_selected_options_and_current_baseline(self):
        rng = np.random.default_rng(1001)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "downstream-refinement-test")
        tiles = all_tiles(inner)
        full_states, short_states, full_tiles, short_tiles = [], [], [], []
        for rate in RATES:
            full = encode(tiles[:, tensor_core_perm()], int(rate), 64, 2)
            packed, _ = TileEncoder(1, "cpu").encode(tiles, int(rate), reconstruct=False)
            short = tile_codewords(packed, int(rate))
            full_states.append(full)
            short_states.append(short)
            full_tiles.append(decode_states(full, int(rate)))
            short_tiles.append(decode_states(short, int(rate)))
        full_states, short_states = np.asarray(full_states), np.asarray(short_states)
        full_tiles, short_tiles = np.asarray(full_tiles), np.asarray(short_tiles)
        selection = np.arange(64) % len(RATES)
        indices = np.arange(64)
        states = full_states[selection, indices]
        baseline_tiles = full_tiles[selection, indices]
        role = {"role": "gate", "original": original, "tiles": tiles,
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        down = rng.standard_normal((128, 128)).astype(np.float32)
        actual = downstream_refinement(role, selection, states, baseline_tiles, full_states, short_states,
                                       full_tiles, short_tiles, down)
        row_weights = normalized_mean_square(down, axis=0)
        cache = build_weighted_cache(role["suh"], role["svh"], 128, 128, row_weights, None)
        expected = select_states(original, full_states[selection, indices], short_states[selection, indices],
                                 full_tiles[selection, indices], short_tiles[selection, indices], selection,
                                 role["suh"], role["svh"], cache, row_weights, None, states, baseline_tiles)
        np.testing.assert_array_equal(actual["states"], expected["states"])
        np.testing.assert_array_equal(actual["public"], expected["public"])
        self.assertEqual(actual["weighted_sse"], expected["weighted_sse"])

    def test_identity_can_preserve_the_existing_baseline(self):
        rng = np.random.default_rng(8298)
        source = rng.standard_normal((128, 128)).astype(np.float32)
        baseline_inner, suh, svh = regularize(source, "proxy-baseline-test")
        baseline_tiles = all_tiles(baseline_inner)
        original = inverse_regularize(baseline_inner, suh, svh)
        baseline_states = encode(baseline_tiles[:, tensor_core_perm()], 28, 64, 2)
        full_states = np.zeros((64, 128), dtype=np.uint16)
        short_states = full_states.copy()
        full_tiles = np.zeros((64, 256), dtype=np.float32)
        cache = build_weighted_cache(suh, svh, 128, 128, None, None)
        chosen = select_states(original, full_states, short_states, full_tiles, full_tiles,
                               np.zeros(64, dtype=np.int64), suh, svh, cache, None, None,
                               baseline_states, baseline_tiles)
        self.assertEqual(chosen["direction"], "baseline")
        self.assertEqual(chosen["weighted_sse"], 0.0)
        np.testing.assert_array_equal(chosen["states"], baseline_states)

    def test_original_mse_guard_can_override_proxy_gain(self):
        original = np.zeros((128, 128), dtype=np.float32)
        states = np.zeros((64, 128), dtype=np.uint16)
        tiles = np.zeros((64, 256), dtype=np.float32)
        suh = np.ones(128, dtype=np.float16)
        svh = np.ones(128, dtype=np.float16)
        cache = build_weighted_cache(suh, svh, 128, 128, None, None)
        candidate = {"states": states, "tiles": tiles, "public": np.ones_like(original),
                     "weighted_sse": -1.0, "accepted": 1}
        with patch("datafree_proxy_ablation.weighted_direction", return_value=candidate):
            chosen = select_states(original, states, states, tiles, tiles,
                                   np.zeros(64, dtype=np.int64), suh, svh, cache, None, None,
                                   states, tiles)
        self.assertEqual(chosen["direction"], "baseline")
        self.assertEqual(chosen["weighted_sse"], 0.0)

    def test_original_mse_guard_uses_unweighted_baseline(self):
        original = np.zeros((128, 128), dtype=np.float32)
        states = np.zeros((64, 128), dtype=np.uint16)
        tiles = np.zeros((64, 256), dtype=np.float32)
        suh = np.ones(128, dtype=np.float16)
        svh = np.ones(128, dtype=np.float16)
        cache = build_weighted_cache(suh, svh, 128, 128, None, None)
        candidate = {"states": states, "tiles": tiles, "public": np.ones_like(original),
                     "weighted_sse": 3.0, "accepted": 1}
        with patch("datafree_proxy_ablation.weighted_direction", return_value=candidate), \
                patch("datafree_proxy_ablation.inverse_regularize", return_value=np.full_like(original, 0.1)):
            chosen = select_states(original, states, states, tiles, tiles,
                                   np.zeros(64, dtype=np.int64), suh, svh, cache,
                                   np.full(128, 400.0), None, states, tiles)
        self.assertEqual(chosen["direction"], "baseline")
        self.assertAlmostEqual(chosen["weighted_sse"], 65536.0, delta=0.01)

    def test_stream_variants_have_identical_bytes_and_decode(self):
        rng = np.random.default_rng(8298)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "proxy-stream-test")
        tiles = all_tiles(inner)
        selection = np.arange(64) % len(RATES)
        flags = np.zeros(64, dtype=np.int64)
        states = np.empty((64, 128), dtype=np.uint16)
        codebooks = np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2")
                              for rate in RATES])
        for option, rate in enumerate(RATES):
            indices = np.flatnonzero(selection == option)
            states[indices] = encode(tiles[indices][:, tensor_core_perm()], int(rate), 64, 2)
        first = serialize_custom_stream(states, selection, flags, RATES,
                                        suh.astype(np.float16), svh.astype(np.float16))
        changed = states.copy()
        alternate_packed, _ = TileEncoder(1, "cuda").encode(tiles[:1], int(RATES[selection[0]]), reconstruct=False)
        changed[0] = __import__('stq').tile_codewords(alternate_packed, int(RATES[selection[0]]))[0]
        baseline_scale_bytes = int.from_bytes(first[:4], "little")
        second = serialize_with_scale_payload(changed, selection, flags, RATES,
                                              first[-baseline_scale_bytes:])
        self.assertEqual(len(first), len(second))
        decoded = decode_custom_stream(second, RATES, 128, 128, codebooks)
        np.testing.assert_array_equal(decoded["states"], changed)
        np.testing.assert_array_equal(decoded["selection"], selection)
        np.testing.assert_array_equal(decoded["custom"], flags)
        np.testing.assert_array_equal(decoded["suh"], suh.astype(np.float16))
        np.testing.assert_array_equal(decoded["svh"], svh.astype(np.float16))

    def test_guard_free_selection_skips_both_matrix_fallbacks(self):
        original = np.zeros((128, 128), dtype=np.float32)
        states = np.zeros((64, 128), dtype=np.uint16)
        tiles = np.zeros((64, 256), dtype=np.float32)
        suh = np.ones(128, dtype=np.float16)
        svh = np.ones(128, dtype=np.float16)
        cache = build_weighted_cache(suh, svh, 128, 128, None, None)
        candidate = {"states": states, "tiles": tiles, "public": np.ones_like(original),
                     "weighted_sse": 1.0, "accepted": 1}
        with patch("datafree_proxy_ablation.weighted_direction", return_value=candidate):
            guarded = select_states(original, states, states, tiles, tiles,
                                    np.zeros(64, dtype=np.int64), suh, svh, cache, None, None,
                                    states, tiles, guard_original_mse=False)
            with patch("datafree_proxy_ablation.inverse_regularize",
                       side_effect=AssertionError("guard-free mode reconstructed the baseline")):
                unguarded = select_states(original, states, states, tiles, tiles,
                                          np.zeros(64, dtype=np.int64), suh, svh, cache, None, None,
                                          states, tiles, guard_original_mse=False, guard_proxy=False)
        self.assertEqual(guarded["direction"], "baseline")
        self.assertEqual(unguarded["direction"], "full_to_short")
        self.assertEqual(unguarded["weighted_sse"], 1.0)
        np.testing.assert_array_equal(unguarded["public"], candidate["public"])

    def test_variable_rate_allocator_uses_supplied_center_rate(self):
        rng = np.random.default_rng(3501)
        deltas = rng.standard_normal((64, 5))
        rates = np.asarray([32, 34, 36, 38, 40], dtype=np.int64)
        selection, map_data, info = optimize_selection(deltas, rates)
        np.testing.assert_array_equal(decode_rate_map(map_data, 64, len(rates)), selection)
        self.assertEqual(info["sample_baseline_bytes"], 64 * 72)
        self.assertLessEqual(info["sample_bytes"], info["sample_baseline_bytes"])
        self.assertEqual(info["sample_bytes"], 2 * int(rates[selection].sum()) + len(map_data))

    def test_output_metrics_and_silu(self):
        x = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(silu(x), x / (1 + np.exp(-x)))
        reference = np.array([1.0, 2.0, 3.0])
        metrics = output_metrics(reference, reference)
        self.assertEqual(metrics["relative_mse"], 0.0)
        self.assertAlmostEqual(metrics["cosine"], 1.0)
    def test_hard_cap_accepts_first_feasible_candidate(self):
        rng = np.random.default_rng(3601)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "hard-cap-test")
        role = {"role": "gate", "original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        rates = np.asarray([32, 34, 36, 38, 40], dtype=np.int64)
        previous_rates, previous_target = combined.RATES, combined.TARGET_BPW
        try:
            combined.RATES = rates
            combined.TARGET_BPW = 2.25
            result = combined.evaluate(role, fixed_codebooks(rates), 1, False, 0, 0)
        finally:
            combined.RATES, combined.TARGET_BPW = previous_rates, previous_target
        self.assertEqual(result["byte_cap"], 4608)
        self.assertLessEqual(result["candidate_stream_bytes"], result["byte_cap"])
        self.assertTrue(result["within_baseline_bytes"])
        self.assertTrue(result["candidate_roundtrip"])

    def test_outer_evaluator_requires_explicit_guard_free_regression_permission(self):
        rng = np.random.default_rng(7019)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "outer-guard-free-test")
        role = {"role": "gate", "original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}

        def regressed_refiner(**kwargs):
            selection = kwargs["selection"]
            indices = np.arange(len(selection))
            options = []
            for state_name, tile_name in (("full_states", "full_tiles"), ("short_states", "short_tiles")):
                states = kwargs[state_name][selection, indices]
                tiles = kwargs[tile_name][selection, indices]
                public = inverse_regularize(untile(tiles, 128, 128), role["suh"], role["svh"])
                options.append({"states": states, "tiles": tiles, "public": public,
                                "relative_mse": reconstruction_metrics(original, public)["relative_mse"]})
            chosen = max(options, key=lambda option: option["relative_mse"])
            chosen["direction"] = "regressed_test_candidate"
            return chosen

        arguments = (role, fixed_codebooks(RATES), 1, False, 0, 0)
        with self.assertRaisesRegex(AssertionError, "regressed original-weight MSE"):
            combined.evaluate(*arguments, state_refiner=regressed_refiner)
        result = combined.evaluate(*arguments, state_refiner=regressed_refiner,
                                   allow_original_mse_regression=True)
        self.assertEqual(result["state_refinement"]["direction"], "regressed_test_candidate")

    def test_native_downstream_encoder_validates_expected_stream(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "native-downstream-test")
        role = {"role": "gate", "original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        down = rng.standard_normal((128, 128)).astype(np.float32)
        roles = [role, {"role": "up", "original": down.copy()}, {"role": "down", "original": down}]
        full = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        short = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        full_tiles = decode_states(full, 28)
        short_tiles = decode_states(short, 28)
        full_options = np.repeat(full[None, :, :], len(RATES), axis=0)
        short_options = np.repeat(short[None, :, :], len(RATES), axis=0)
        full_tile_options = np.repeat(full_tiles[None, :, :], len(RATES), axis=0)
        short_tile_options = np.repeat(short_tiles[None, :, :], len(RATES), axis=0)
        selection = np.full(64, 2, dtype=np.int64)
        flags = np.zeros(64, dtype=np.int64)
        baseline = serialize_custom_stream(short, selection, flags, RATES, role["suh"], role["svh"])
        expected = downstream_refinement(role, selection, short, short_tiles, full_options, short_options,
                                         full_tile_options, short_tile_options, down)
        expected_stream = serialize_custom_stream(expected["states"], selection, flags, RATES,
                                                  role["suh"], role["svh"])
        calls = {}

        def fake_evaluate(role, codebooks, workers, allow_custom, block_count, index, cache_dir,
                          stream_path, state_refiner, allow_original_mse_regression=False):
            self.assertFalse(allow_custom)
            self.assertEqual(block_count, 0)
            calls["refiner"] = state_refiner
            calls["allow_original_mse_regression"] = allow_original_mse_regression
            selected = state_refiner(role=role, selection=selection, states=short, tiles=short_tiles,
                                     full_states=full_options, short_states=short_options,
                                     full_tiles=full_tile_options, short_tiles=short_tile_options)
            stream = serialize_custom_stream(selected["states"], selection, flags, RATES,
                                             role["suh"], role["svh"], scale_payload=role.get("scale_payload"))
            Path(stream_path).write_bytes(stream)
            return {"candidate_metrics": reconstruction_metrics(role["original"], selected["public"]),
                    "state_refinement": {"direction": selected["direction"]},
                    "candidate_stream_bytes": len(stream), "byte_cap": len(stream), "within_baseline_bytes": True}

        encoder = NativeRoleEncoder.__new__(NativeRoleEncoder)
        encoder.downstream = True
        encoder.model = Path("unused")
        encoder.expert_offset = 0
        encoder.workers = 1
        encoder.scoring_workers = 1
        encoder.transform_workers = 1
        encoder.native_scoring = False
        encoder.codebooks = fixed_codebooks(RATES)
        with tempfile.TemporaryDirectory() as directory, \
                patch("sparse_residual_v2_fullcuda_native.load_expert", return_value=roles), \
                patch("sparse_residual_v2_fullcuda_native.combined.evaluate", side_effect=fake_evaluate):
            directory = Path(directory)
            reference = directory / "baseline.bin"
            expected_path = directory / "expected.bin"
            reference.write_bytes(baseline)
            expected_path.write_bytes(expected_stream)
            stream_path = directory / "candidate.bin"
            document = encoder.encode(0, "gate", reference, directory / "result.json", stream_path,
                                      expected_stream=expected_path)
            actual = stream_path.read_bytes()
        self.assertIsNotNone(calls["refiner"])
        self.assertFalse(calls["allow_original_mse_regression"])
        self.assertTrue(document["validation_passed"])
        self.assertTrue(document["bit_identical_stream"])
        self.assertTrue(document["baseline_maps_scales_and_bytes_verified"])
        self.assertTrue(document["scale_payload_preserved"])
        self.assertEqual(actual, expected_stream)
        encoder.proxy_only = True
        encoder.guard_free = True
        guard_free_calls = []

        def record_guard_free(*args, **kwargs):
            guard_free_calls.append(kwargs)
            return downstream_refinement(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
                patch("sparse_residual_v2_fullcuda_native.downstream_refinement", side_effect=record_guard_free), \
                patch("sparse_residual_v2_fullcuda_native.reconstruction_metrics",
                      side_effect=AssertionError("guard-free mode measured the original-MSE baseline")), \
                patch("sparse_residual_v2_fullcuda_native.load_expert", return_value=roles), \
                patch("sparse_residual_v2_fullcuda_native.combined.evaluate", side_effect=fake_evaluate):
            directory = Path(directory)
            reference = directory / "baseline.bin"
            expected_path = directory / "expected.bin"
            stream_path = directory / "candidate.bin"
            reference.write_bytes(baseline)
            expected_path.write_bytes(expected_stream)
            document = encoder.encode(0, "gate", reference, directory / "result-guard-free.json", stream_path,
                                      expected_stream=expected_path)
            self.assertEqual(stream_path.read_bytes(), expected_stream)
        self.assertEqual(document["downstream_guard"], "guard_free")
        self.assertTrue(calls["allow_original_mse_regression"])
        self.assertIsNone(document["baseline_metrics"])
        self.assertTrue(document["baseline_maps_scales_and_bytes_verified"])
        self.assertFalse(guard_free_calls[0]["guard_original_mse"])
        self.assertFalse(guard_free_calls[0]["guard_proxy"])

    def test_native_baseline_encoder_preserves_reference_scale_payload(self):
        rng = np.random.default_rng(12051)
        original = rng.standard_normal((128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "native-baseline-test")
        role = {"role": "gate", "original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        states = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        selection = np.full(64, 2, dtype=np.int64)
        flags = np.zeros(64, dtype=np.int64)
        scale_data = role["suh"].astype("<f2").tobytes() + role["svh"].astype("<f2").tobytes()
        scale_payload = zlib.compress(scale_data, 0)
        baseline = serialize_custom_stream(states, selection, flags, RATES, role["suh"], role["svh"],
                                           scale_payload=scale_payload)

        def fake_evaluate(role, codebooks, workers, allow_custom, block_count, index, cache_dir,
                          stream_path, state_refiner, allow_original_mse_regression=False):
            self.assertIsNone(state_refiner)
            stream = serialize_custom_stream(states, selection, flags, RATES, role["suh"], role["svh"],
                                             scale_payload=role.get("scale_payload"))
            Path(stream_path).write_bytes(stream)
            return {"candidate_metrics": {"relative_mse": 0.0, "cosine": 1.0},
                    "candidate_stream_bytes": len(stream), "byte_cap": len(stream), "within_baseline_bytes": True}

        encoder = NativeRoleEncoder.__new__(NativeRoleEncoder)
        encoder.downstream = False
        encoder.model = Path("unused")
        encoder.expert_offset = 0
        encoder.workers = 1
        encoder.scoring_workers = 1
        encoder.transform_workers = 1
        encoder.native_scoring = False
        encoder.codebooks = fixed_codebooks(RATES)
        with tempfile.TemporaryDirectory() as directory, \
                patch("sparse_residual_v2_fullcuda_native.load_expert", return_value=[role]), \
                patch("sparse_residual_v2_fullcuda_native.combined.evaluate", side_effect=fake_evaluate):
            directory = Path(directory)
            reference = directory / "baseline.bin"
            reference.write_bytes(baseline)
            stream_path = directory / "candidate.bin"
            document = encoder.encode(0, "gate", reference, directory / "result.json", stream_path)
            actual = stream_path.read_bytes()
        self.assertTrue(document["bit_identical_stream"])
        self.assertEqual(actual, baseline)

    def test_parallel_downstream_blocks_match_serial(self):
        rng = np.random.default_rng(7003)
        original = rng.standard_normal((256, 256)).astype(np.float32)
        inner, suh, svh = regularize(original, "parallel-downstream-test")
        role = {"role": "gate", "original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        full = rng.integers(0, 65536, (256, 128), dtype=np.uint16)
        short = rng.integers(0, 65536, (256, 128), dtype=np.uint16)
        full_tiles = decode_states(full, 28)
        short_tiles = decode_states(short, 28)
        full_options = np.repeat(full[None, :, :], len(RATES), axis=0)
        short_options = np.repeat(short[None, :, :], len(RATES), axis=0)
        full_tile_options = np.repeat(full_tiles[None, :, :], len(RATES), axis=0)
        short_tile_options = np.repeat(short_tiles[None, :, :], len(RATES), axis=0)
        selection = np.full(256, 2, dtype=np.int64)
        down = rng.standard_normal((256, 256)).astype(np.float32)
        serial = downstream_refinement(role, selection, full, full_tiles, full_options, short_options,
                                       full_tile_options, short_tile_options, down, block_workers=1)
        parallel = downstream_refinement(role, selection, full, full_tiles, full_options, short_options,
                                         full_tile_options, short_tile_options, down, block_workers=4)
        self.assertGreater(serial["accepted"], 0)
        self.assertEqual(parallel["accepted"], serial["accepted"])
        self.assertEqual(parallel["weighted_sse"], serial["weighted_sse"])
        np.testing.assert_array_equal(parallel["states"], serial["states"])
        np.testing.assert_array_equal(parallel["tiles"], serial["tiles"])
        np.testing.assert_array_equal(parallel["public"], serial["public"])

    def test_proxy_only_guard_allows_weight_mse_regression(self):
        original = np.full((128, 128), 2.0, dtype=np.float32)
        suh = np.ones(128, dtype=np.float16)
        svh = np.ones(128, dtype=np.float16)
        states = np.zeros((64, 128), dtype=np.uint16)
        tiles = np.ones((64, 256), dtype=np.float32)
        selection = np.full(64, 2, dtype=np.int64)

        def fake_direction(*args, **kwargs):
            return {"states": states, "tiles": tiles, "public": np.zeros_like(original),
                    "weighted_sse": 1.0, "accepted": 1}

        with patch("datafree_proxy_ablation.weighted_direction", side_effect=fake_direction), \
                patch("datafree_proxy_ablation.inverse_regularize", side_effect=lambda inner, *args: inner):
            strict = select_states(original, states, states, tiles, tiles, selection, suh, svh, [],
                                   np.ones(128), None, states, tiles, guard_original_mse=True)
            proxy = select_states(original, states, states, tiles, tiles, selection, suh, svh, [],
                                  np.ones(128), None, states, tiles, guard_original_mse=False)
        self.assertEqual(strict["direction"], "baseline")
        self.assertEqual(strict["accepted"], 0)
        self.assertEqual(proxy["direction"], "full_to_short")
        self.assertEqual(proxy["accepted_full_to_short"], 1)
        np.testing.assert_array_equal(proxy["public"], np.zeros_like(original))


if __name__ == "__main__":
    unittest.main()
