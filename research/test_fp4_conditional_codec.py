from __future__ import annotations

import unittest

import numpy as np

from fp4_codec import pack_native
from fp4_conditional import combine_frontier
from fp4_conditional_codec import decode_conditional, encode_conditional


class ConditionalScalarRoundTripTest(unittest.TestCase):
    def test_complete_stream_and_codebooks(self):
        rng = np.random.default_rng(48)
        magnitude_p = np.array([.058, .070, .101, .050, .086, .066, .051, .019])
        probabilities = np.concatenate((magnitude_p, magnitude_p))
        probabilities /= probabilities.sum()
        rows, cols = 512, 64
        scales = rng.choice(np.array([120, 121], dtype=np.uint8), size=(rows, cols // 32), p=[.75, .25])
        codes = rng.choice(16, size=(rows, cols // 32, 32), p=probabilities).astype(np.uint8)
        raw = pack_native(scales, codes)
        blob, info = encode_conditional(np.frombuffer(raw, dtype=np.uint8), rows, cols, 3.5)
        self.assertLessEqual(info["actual_bpw"], 3.5)
        decoded_scales, symbols, codebooks, n_symbols, _ = decode_conditional(blob)
        np.testing.assert_array_equal(decoded_scales, scales)
        mappings = np.zeros((256, 16), dtype=np.uint8)
        for quantizer in info["quantizers"]:
            scale = quantizer["scale"]
            mappings[scale] = quantizer["mapping"]
            np.testing.assert_array_equal(
                codebooks[scale, :n_symbols[scale]], np.asarray(quantizer["codebook"], dtype=np.float16)
            )
        np.testing.assert_array_equal(symbols, mappings[np.repeat(scales[..., None], 32, axis=-1), codes])
        self.assertGreater(info["cosine"], .99)

    def test_row_independent_stream(self):
        rows, cols = 512, 64
        scales = np.full((rows, cols // 32), 120, dtype=np.uint8)
        scales[:, 1] = 121
        codes = (np.arange(rows * cols).reshape(rows, cols // 32, 32) % 16).astype(np.uint8)
        raw = pack_native(scales, codes)
        blob, info = encode_conditional(np.frombuffer(raw, dtype=np.uint8), rows, cols, 4.5, True)
        self.assertTrue(info["row_independent"])
        decoded_scales, symbols, _, _, decode_info = decode_conditional(blob)
        self.assertTrue(decode_info["row_independent"])
        np.testing.assert_array_equal(decoded_scales, scales)
        mappings = np.zeros((256, 16), dtype=np.uint8)
        for quantizer in info["quantizers"]:
            mappings[quantizer["scale"]] = quantizer["mapping"]
        np.testing.assert_array_equal(symbols, mappings[np.repeat(scales[..., None], 32, axis=-1), codes])

    def test_truncated_stream_is_rejected(self):
        rows, cols = 512, 64
        scales = np.full((rows, cols // 32), 120, dtype=np.uint8)
        codes = (np.arange(rows * cols).reshape(rows, cols // 32, 32) % 16).astype(np.uint8)
        raw = pack_native(scales, codes)
        blob, _ = encode_conditional(np.frombuffer(raw, dtype=np.uint8), rows, cols, 4.5)
        with self.assertRaises(ValueError):
            decode_conditional(blob[:-1])

    def test_streaming_frontier_matches_full_combinations(self):
        rng = np.random.default_rng(51)
        states = sorted([
            {"bits": float(bits), "mse": float(mse), "parent": None, "choice": None}
            for bits, mse in rng.random((37, 2))
        ], key=lambda state: (state["bits"], state["mse"]))
        group = sorted([
            {"bits": float(bits), "mse": float(mse), "choice": {"id": index}}
            for index, (bits, mse) in enumerate(rng.random((128, 2)))
        ], key=lambda candidate: (candidate["bits"], candidate["mse"]))
        streamed = combine_frontier(states, group, 4.0, stream_at=0)
        materialized = combine_frontier(states, group, 4.0, stream_at=len(states) * len(group))
        self.assertEqual(streamed, materialized)


if __name__ == "__main__":
    unittest.main()
