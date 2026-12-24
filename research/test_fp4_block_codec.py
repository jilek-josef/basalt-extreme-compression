from __future__ import annotations

import unittest

import numpy as np

from fp4_block_codec import decode_block, encode_block
from fp4_codec import pack_native
from fp4_conditional_codec import decode_conditional, encode_conditional


class BlockCodecTest(unittest.TestCase):
    def test_symbol_and_codebook_round_trip(self):
        rng = np.random.default_rng(751)
        rows, cols = 64, 128
        scales = rng.choice(np.array([120, 121], dtype=np.uint8), size=(rows, cols // 32), p=[0.75, 0.25])
        probabilities = np.array([.058, .070, .101, .050, .086, .066, .051, .019] * 2)
        probabilities /= probabilities.sum()
        codes = rng.choice(16, size=(rows, cols // 32, 32), p=probabilities).astype(np.uint8)
        raw = pack_native(scales, codes)
        original, _ = encode_conditional(np.frombuffer(raw, dtype=np.uint8), rows, cols, 4.5, True)
        scales, symbols, codebooks, n_symbols, _ = decode_conditional(original)
        for row_block in (1, 2, 4, 8, 16, 32):
            blob, _ = encode_block(scales, symbols, codebooks, n_symbols, row_block)
            decoded_scales, decoded_symbols, info = decode_block(blob)
            np.testing.assert_array_equal(decoded_scales, scales)
            np.testing.assert_array_equal(decoded_symbols, symbols)
            np.testing.assert_array_equal(info["codebooks"], codebooks)
            np.testing.assert_array_equal(info["n_symbols"], n_symbols)


if __name__ == "__main__":
    unittest.main()
