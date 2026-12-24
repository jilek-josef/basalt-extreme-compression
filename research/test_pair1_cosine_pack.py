from __future__ import annotations

import multiprocessing as mp
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import pair1_cosine_pack as pack
from quad_trellis import pack_states as reference_pack_states
from stq_datafree import all_tiles, pair_major_tiles, regularize


class Pair1CosinePackTest(unittest.TestCase):
    def test_overlap_produces_identical_expert_blob(self):
        rng = np.random.default_rng(12051)
        roles = []
        for name in ("gate", "up", "down"):
            original = rng.standard_normal((128, 128)).astype(np.float32)
            inner, suh, svh = regularize(original, f"overlap-test-{name}")
            roles.append({"role": name, "original": original, "tiles": all_tiles(inner),
                          "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)})
        full = rng.integers(0, 65536, (64, 128), dtype=np.uint16)
        short = rng.integers(0, 65536, (64, 28), dtype=np.uint16)
        scales = b"".join(role["suh"].tobytes() + role["svh"].tobytes() for role in roles)
        baseline = b"".join(pair_major_tiles(short, 128, 128).tobytes() for _ in roles) + scales
        role_bytes = 128 * 128 * 28 // 128
        blob_bytes = 3 * role_bytes + 6 * (128 + 128)

        class ShortEncoder:
            def __init__(self, workers, backend):
                pass

            def encode(self, tiles, rate, reconstruct=False):
                return short.copy(), None

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(pack, "ROLES", [("gate", 128, 128), ("up", 128, 128), ("down", 128, 128)]), \
                patch.object(pack, "BLOB_BYTES", blob_bytes), \
                patch.object(pack, "SCALE_BYTES", 6 * (128 + 128)), \
                patch.object(pack, "TileEncoder", ShortEncoder), \
                patch.object(pack, "full_cuda_encode", lambda *args: full.copy()), \
                patch.object(pack, "load_expert", lambda *args: roles), \
                patch.object(pack, "pack_states", reference_pack_states):
            baseline_path = Path(directory) / "baseline.bin"
            baseline_path.write_bytes(baseline)
            pack.init_worker("unused", 0, "unused", str(baseline_path), 0, 1.0, overlap=False)
            _, serial, serial_summary = pack.encode_index(0)
            pack.init_worker("unused", 0, "unused", str(baseline_path), 0, 1.0, overlap=True)
            _, overlapped, overlap_summary = pack.encode_index(0)
            pack.init_worker("unused", 0, "unused", str(baseline_path), 0, 1.0, overlap=False)
        self.assertEqual(overlapped, serial)
        self.assertEqual(overlap_summary["normalized_objective"], serial_summary["normalized_objective"])
        self.assertEqual(overlap_summary["relative_mse"], serial_summary["relative_mse"])
    def test_overlapped_results_preserve_expert_order(self):
        def encode(index):
            return index, bytes([index]), {"index": index}

        with patch.object(pack, "init_worker", lambda *args, **kwargs: None), \
                patch.object(pack, "encode_index", encode):
            rows = list(pack.overlapped_results(mp.get_context("fork"), Path("unused"), 0, Path("unused"),
                                                Path("unused"), 0, 1.0, 3, 0, 10))
        self.assertEqual([row[0] for row in rows], list(range(10)))
        self.assertEqual([row[1] for row in rows], [bytes([index]) for index in range(10)])
    def test_threaded_results_preserve_expert_order(self):
        def encode(index):
            return index, bytes([index]), {"index": index}

        with patch.object(pack, "init_worker", lambda *args, **kwargs: None), \
                patch.object(pack, "encode_index", encode), \
                patch.object(pack, "pack_states", lambda *args: None):
            rows = list(pack.threaded_results(Path("unused"), 0, Path("unused"), Path("unused"),
                                              0, 1.0, 3, 0, 10))
        self.assertEqual([row[0] for row in rows], list(range(10)))
        self.assertEqual([row[1] for row in rows], [bytes([index]) for index in range(10)])


if __name__ == "__main__":
    unittest.main()
