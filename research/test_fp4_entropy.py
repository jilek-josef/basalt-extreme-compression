from __future__ import annotations

import hashlib
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

import fp4_entropy as F


class EntropyTest(unittest.TestCase):
    def test_entropy_and_conditional_entropy(self):
        self.assertEqual(F.entropy(np.array([1, 1])), 1.0)
        independent = np.full((4, 4), 4)
        self.assertAlmostEqual(F.conditional_entropy(independent), 2.0)

    def test_decode_native_nibble_order(self):
        raw = np.empty(17, dtype=np.uint8)
        raw[0] = 127
        raw[1:] = np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8) << 4)
        scales, codes = F.decode_role(raw, 1, 32)
        self.assertEqual(scales.tolist(), [[127]])
        self.assertEqual(codes.tolist(), [[list(range(16)) * 2]])

    def test_lossless_partition_has_zero_scaled_mse(self):
        codes = np.arange(32, dtype=np.uint8).reshape(1, 1, 32) % 16
        scales = np.full((1, 1), 120, dtype=np.uint8)
        stats = F.role_statistics(scales, codes)
        best = F.best_rd(stats["code_hist"], stats["joint"], stats["scale_hist"], [4.0])[0]
        self.assertEqual(best["cuts"], list(range(9)))
        self.assertEqual(best["relative_mse"], 0.0)

    def test_merged_statistics_recompute_metrics(self):
        a = {
            "weights": 2,
            "code_hist": np.array([2] + [0] * 15),
            "scale_hist": np.array([2] + [0] * 255),
            "joint": np.zeros((256, 16), dtype=np.int64),
            "code_previous_hist": np.zeros((17, 16), dtype=np.int64),
            "scale_previous_hist": np.zeros((256, 256), dtype=np.int64),
            "vertical_hist": np.zeros((16, 16), dtype=np.int64),
            "canonical_hist": np.array([2] + [0] * 15),
        }
        a["joint"][0, 0] = 2
        a["code_previous_hist"][16, 0] = 2
        a["scale_previous_hist"][0, 0] = 2
        a["vertical_hist"][0, 0] = 2
        b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        b["code_hist"] = np.array([0, 2] + [0] * 14)
        b["joint"] = np.zeros((256, 16), dtype=np.int64)
        b["joint"][0, 1] = 2
        b["canonical_hist"] = b["code_hist"].copy()
        F.merge_statistics(a, b)
        self.assertEqual(F.public_statistics(a, [4.0])["code_entropy"], 1.0)

    def test_parallel_scan_matches_serial(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = np.random.default_rng(123).integers(0, 256, 2 * F.EXPERT_BYTES, dtype=np.uint8)
            offset = F.MF.HEADER_BYTES
            path = Path(directory) / "scan.basalt"
            head = F.MF.build_header(0, 0, bytes(32), offset + raw.size, [
                ("experts", 0, offset, F.LAYERS * F.EXPERTS * F.EXPERT_BYTES, hashlib.sha256(raw).digest()),
            ])
            with path.open("wb") as f:
                f.write(head)
                f.write(raw.tobytes())
            args = Namespace(model=path, experts=2, start=0, stride=1, targets=[2.75],
                             compression=False, progress=0, workers=1)
            serial = F.scan(args)
            args.workers = 2
            parallel = F.scan(args)
            for key in ("aggregate", "roles", "layers", "experts"):
                self.assertEqual(serial[key], parallel[key])


if __name__ == "__main__":
    unittest.main()
