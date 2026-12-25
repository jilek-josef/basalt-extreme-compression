from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
sys.path.insert(0, str(ROOT / "research"))

from ae_weight_screen import cache_directory, load_expert
from fp4_entropy import model_header
from morax_decode import decode_states
from sparse_residual_v2_fullpin_cuda import encode_natural
from stq import pair_decode, tensor_core_perm


class MoraxDecodeTest(unittest.TestCase):
    def setUp(self):
        if not (ROOT / "build" / "research" / "libmorax_decode.so").exists():
            self.skipTest("MORAX CUDA decode helper is not built")
        self.permutation = tensor_core_perm()

    def cpu_decode(self, states, rate, table):
        expected = np.empty((len(states), 256), dtype=np.float32)
        expected[:, self.permutation] = table[states].reshape(len(states), 256)
        return expected

    def test_random_rates_and_tile_counts_are_bitwise_identical(self):
        rng = np.random.default_rng(90210)
        for rate in (24, 28, 32, 36, 40, 64):
            table = pair_decode(np.arange(65536, dtype=np.uint16), rate).view("<f2").astype(np.float32)
            for count in (1, 64, 1024):
                with self.subTest(rate=rate, count=count):
                    states = rng.integers(0, 65536, (count, 128), dtype=np.uint16)
                    before = states.copy()
                    actual = decode_states(states, rate, table)
                    np.testing.assert_array_equal(actual, self.cpu_decode(states, rate, table))
                    np.testing.assert_array_equal(states, before)

    def test_repeated_calls_preserve_prior_outputs(self):
        rate = 36
        table = pair_decode(np.arange(65536, dtype=np.uint16), rate).view("<f2").astype(np.float32)
        states = np.random.default_rng(17).integers(0, 65536, (64, 128), dtype=np.uint16)
        first = decode_states(states, rate, table)
        saved = first.copy()
        second = decode_states(states, rate, table)
        np.testing.assert_array_equal(first, saved)
        np.testing.assert_array_equal(second, saved)

    def test_complete_real_matrix_is_bitwise_identical(self):
        model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
        offset = model_header(model)["sections"]["experts"]["offset"]
        role = load_expert(model, offset, cache_directory(28), 12051, 28, True)[0]
        rate = 36
        states = encode_natural(role["tiles"], rate, 64, 1)
        table = pair_decode(np.arange(65536, dtype=np.uint16), rate).view("<f2").astype(np.float32)
        actual = decode_states(states, rate, table)
        np.testing.assert_array_equal(actual, self.cpu_decode(states, rate, table))


if __name__ == "__main__":
    unittest.main()
