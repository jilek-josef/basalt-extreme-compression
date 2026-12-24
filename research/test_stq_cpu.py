import ctypes
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "basalt" / "tools" / "convert"))
import stq


class Pair1CpuTest(unittest.TestCase):
    def test_tile_matches_independent_decoder(self):
        library = ctypes.CDLL(str(Path(__file__).parent / "stq_cpu" / "zig-out" / "lib" / "libstqcpu.so"))
        encode = library.stq_encode_tiles
        encode.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        encode.restype = ctypes.c_int
        rng = np.random.default_rng(9823)
        tiles = rng.normal(size=(2, 256)).astype(np.float32)
        packed = np.empty((2, 28), dtype=np.uint16)
        recon = np.empty_like(tiles)
        result = encode(28, tiles.ctypes.data, 2, packed.ctypes.data, recon.ctypes.data, 2)
        self.assertEqual(result, 0)
        expected = stq.tile_weights(packed, 28).view("<f2").astype(np.float32)
        np.testing.assert_array_equal(recon, expected)

    def test_cuda_codebooks_match_every_rate(self):
        library = ctypes.CDLL(str(Path(__file__).parent / "stq_cpu" / "zig-out" / "lib" / "libstqpair1.so"))
        copy = library.stq_copy_codebook
        copy.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        copy.restype = ctypes.c_int
        w0 = np.empty(65536, dtype=np.float32)
        w1 = np.empty_like(w0)
        for rate in range(24, 65, 2):
            with self.subTest(rate=rate):
                self.assertEqual(copy(rate, w0.ctypes.data, w1.ctypes.data), 0)
                expected = stq.pair_decode(np.arange(65536, dtype=np.uint32), rate).view("<f2").astype(np.float32)
                np.testing.assert_array_equal(w0, expected[:, 0])
                np.testing.assert_array_equal(w1, expected[:, 1])

    def test_cuda_matches_cpu_at_every_rate(self):
        from stq_datafree import TileEncoder
        cpu = TileEncoder(1)
        cuda = TileEncoder(1, "cuda")
        rng = np.random.default_rng(5481)
        tiles = rng.normal(size=(2, 256)).astype(np.float32)
        for rate in range(24, 65, 2):
            with self.subTest(rate=rate):
                expected_packed, expected_recon = cpu.encode(tiles, rate)
                actual_packed, actual_recon = cuda.encode(tiles, rate)
                np.testing.assert_array_equal(actual_packed, expected_packed)
                np.testing.assert_array_equal(actual_recon, expected_recon)

    def test_cuda_batches_match_cpu(self):
        from stq_datafree import TileEncoder
        cpu = TileEncoder(4)
        cuda = TileEncoder(1, "cuda")
        for count in (257, 1030):
            with self.subTest(count=count):
                tiles = np.random.default_rng(31337 + count).normal(size=(count, 256)).astype(np.float32)
                expected_packed, expected_recon = cpu.encode(tiles, 28)
                actual_packed, actual_recon = cuda.encode(tiles, 28)
                np.testing.assert_array_equal(actual_packed, expected_packed)
                np.testing.assert_array_equal(actual_recon, expected_recon)
                np.testing.assert_array_equal(stq.tile_weights(actual_packed, 28).view("<f2").astype(np.float32), actual_recon)


if __name__ == "__main__":
    unittest.main()
