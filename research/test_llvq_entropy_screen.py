from __future__ import annotations

import unittest

import numpy as np

from llvq_entropy_screen import decode_bitplanes, encode_bitplanes, fit_bitplane_models


class LlvqEntropyScreenTest(unittest.TestCase):
    def test_real_rans_bitplanes_round_trip(self):
        rng = np.random.default_rng(9901)
        train = rng.integers(0, 1 << 12, 4096, dtype=np.uint64)
        words = rng.integers(0, 1 << 12, 513, dtype=np.uint64)
        models = fit_bitplane_models(train, 44)
        streams, _ = encode_bitplanes(words, models)
        restored, planes = decode_bitplanes(streams, models, len(words))
        np.testing.assert_array_equal(restored, words)
        self.assertEqual(planes.shape, (len(words), 44))
        self.assertTrue(all(len(stream) >= 4 for stream in streams))

    def test_bitplane_frequency_table_size_is_explicit(self):
        models = fit_bitplane_models(np.array([0, 1, 2, 3], dtype=np.uint64), 8)
        self.assertEqual(sum(model.freq.astype(np.uint16).nbytes for model in models), 32)


if __name__ == "__main__":
    unittest.main()
