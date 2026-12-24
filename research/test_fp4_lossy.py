from __future__ import annotations

import unittest

import numpy as np

from fp4_codec import pack_native
from fp4_lossy import decode_lossy, encode_lossy, mapping_for_candidate


class ScalarQuantizerTest(unittest.TestCase):
    def test_symmetric_lossless_mapping_canonicalizes_zero_sign(self):
        mapping, codebook = mapping_for_candidate(list(range(9)), [0, .5, 1, 1.5, 2, 3, 4, 6])
        self.assertEqual(mapping[0], mapping[8])
        self.assertEqual(len(codebook), 15)
        for code in range(1, 8):
            self.assertEqual(float(codebook[mapping[code]]), -float(codebook[mapping[code + 8]]))

    def test_complete_stream_fits_target_and_round_trips(self):
        rng = np.random.default_rng(37)
        magnitude_p = np.array([.058, .070, .101, .050, .086, .066, .051, .019])
        probabilities = np.concatenate((magnitude_p, magnitude_p))
        probabilities /= probabilities.sum()
        rows, cols = 512, 64
        scales = rng.choice(np.array([120, 121], dtype=np.uint8), size=(rows, cols // 32), p=[.75, .25])
        codes = rng.choice(16, size=(rows, cols // 32, 32), p=probabilities).astype(np.uint8)
        raw = pack_native(scales, codes)
        blob, info = encode_lossy(np.frombuffer(raw, dtype=np.uint8), rows, cols, 3.5)
        self.assertLessEqual(info["actual_bpw"], 3.5)
        decoded_scales, symbols, decoded_book, _ = decode_lossy(blob)
        np.testing.assert_array_equal(decoded_scales, scales)
        np.testing.assert_array_equal(symbols, np.asarray(info["mapping"], dtype=np.uint8)[codes])
        np.testing.assert_array_equal(decoded_book, np.asarray(info["codebook"], dtype=np.float16))
        self.assertGreater(info["cosine"], .99)

    def test_truncated_stream_is_rejected(self):
        rows, cols = 512, 64
        scales = np.full((rows, cols // 32), 120, dtype=np.uint8)
        codes = (np.arange(rows * cols).reshape(rows, cols // 32, 32) % 16).astype(np.uint8)
        raw = pack_native(scales, codes)
        blob, _ = encode_lossy(np.frombuffer(raw, dtype=np.uint8), rows, cols, 4.5)
        with self.assertRaises(ValueError):
            decode_lossy(blob[:-1])


if __name__ == "__main__":
    unittest.main()
