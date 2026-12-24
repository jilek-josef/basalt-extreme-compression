from __future__ import annotations

import unittest

import numpy as np

from rans import ContextModel, RANS_L, StaticModel, normalize_frequencies


class FrequencyTest(unittest.TestCase):
    def test_normalization_preserves_support_and_total(self):
        rng = np.random.default_rng(4)
        for n in (2, 16, 256):
            counts = rng.integers(0, 10000, size=n)
            if not counts.any():
                counts[0] = 1
            freq = normalize_frequencies(counts)
            self.assertEqual(freq.sum(), 4096)
            self.assertTrue(np.all(freq[counts == 0] == 0))
            self.assertTrue(np.all(freq[counts > 0] > 0))


class RoundTripTest(unittest.TestCase):
    def round_trip(self, symbols, counts):
        model = StaticModel(counts)
        encoded = model.encode(symbols)
        self.assertEqual(encoded, model._encode_python(symbols))
        decoded = model.decode(encoded, len(symbols))
        np.testing.assert_array_equal(decoded, symbols)
        return encoded

    def test_empty(self):
        model = StaticModel(np.array([1, 1]))
        self.assertEqual(model.encode([]), RANS_L.to_bytes(4, "little"))
        self.assertEqual(model.decode(model.encode([]), 0).size, 0)

    def test_uniform_and_skewed(self):
        rng = np.random.default_rng(8)
        symbols = rng.integers(0, 16, size=10000, dtype=np.uint16)
        self.round_trip(symbols, np.bincount(symbols, minlength=16))
        skewed = rng.choice(16, size=10000, p=np.array([.97] + [.03 / 15] * 15))
        encoded = self.round_trip(skewed, np.bincount(skewed, minlength=16))
        self.assertLess(len(encoded), len(skewed) // 3)

    def test_single_symbol(self):
        symbols = np.full(1000, 7, dtype=np.uint16)
        counts = np.zeros(16, dtype=np.int64)
        counts[7] = len(symbols)
        encoded = self.round_trip(symbols, counts)
        self.assertEqual(len(encoded), 4)

    def test_truncation_is_rejected(self):
        model = StaticModel(np.array([1, 1]))
        encoded = model.encode(np.arange(100, dtype=np.uint16) % 2)
        with self.assertRaises(ValueError):
            model.decode(encoded[:-1], 100)


class ContextRoundTripTest(unittest.TestCase):
    def test_context_dependent_stream(self):
        rng = np.random.default_rng(19)
        contexts = rng.integers(0, 2, size=20000, dtype=np.uint16)
        symbols = np.where(contexts == 0, rng.integers(0, 2, size=20000), rng.integers(1, 3, size=20000))
        counts = np.zeros((2, 3), dtype=np.int64)
        np.add.at(counts, (contexts, symbols), 1)
        model = ContextModel(counts)
        encoded = model.encode(symbols, contexts)
        self.assertEqual(encoded, model._encode_python(symbols, contexts))
        np.testing.assert_array_equal(model.decode(encoded, len(symbols), contexts), symbols)
        self.assertLess(len(encoded), 12000)


if __name__ == "__main__":
    unittest.main()
