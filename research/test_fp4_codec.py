from __future__ import annotations

import unittest

import numpy as np

from fp4_codec import decode_role_blob, encode_role, pack_native


class NativeRoundTripTest(unittest.TestCase):
    def test_random_native_bytes(self):
        rng = np.random.default_rng(27)
        scales = rng.choice(np.array([119, 120, 121], dtype=np.uint8), size=(4, 2))
        codes = rng.integers(0, 16, size=(4, 2, 32), dtype=np.uint8)
        raw = pack_native(scales, codes)
        blob, info = encode_role(np.frombuffer(raw, dtype=np.uint8), 4, 64)
        decoded, _ = decode_role_blob(blob)
        self.assertEqual(decoded, raw)
        self.assertGreater(info["table_and_header_bytes"], 0)

    def test_context_models_compress_skewed_codes(self):
        rows, cols = 512, 64
        scales = np.zeros((rows, cols // 32), dtype=np.uint8)
        scales[:, 1] = 1
        codes = np.zeros((rows, cols // 32, 32), dtype=np.uint8)
        codes[:, 1, :] = np.arange(cols)[None, :32] % 2 + 1
        raw = pack_native(scales, codes)
        blob, _ = encode_role(np.frombuffer(raw, dtype=np.uint8), rows, cols)
        self.assertLess(len(blob), len(raw) // 3)
        decoded, _ = decode_role_blob(blob)
        self.assertEqual(decoded, raw)

    def test_truncated_blob_is_rejected(self):
        scales = np.zeros((1, 1), dtype=np.uint8)
        codes = np.zeros((1, 1, 32), dtype=np.uint8)
        raw = pack_native(scales, codes)
        blob, _ = encode_role(np.frombuffer(raw, dtype=np.uint8), 1, 32)
        with self.assertRaises(ValueError):
            decode_role_blob(blob[:-1])


if __name__ == "__main__":
    unittest.main()
