from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import pair1_cosine_pack as pack
from model_file import ModelWriter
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

    def test_downstream_proxy_records_original_mse_guard_diagnostic(self):
        role = {"role": "gate", "original": np.full((128, 128), 2.0, dtype=np.float32),
                "suh": np.ones(128, dtype=np.float16), "svh": np.ones(128, dtype=np.float16)}
        states = np.zeros((64, 128), dtype=np.uint16)
        tiles = np.ones((64, 256), dtype=np.float32)
        chosen = {"states": states, "public": np.full_like(role["original"], 0.5),
                  "direction": "full_to_short", "accepted_full_to_short": 1, "accepted_short_to_full": 0}
        with patch.object(pack, "downstream_refinement", return_value=chosen), \
                patch.object(pack, "native_inverse_regularize", side_effect=lambda inner, *args: inner):
            selected = pack.select_downstream_proxy(role, states, states, tiles, tiles, role["original"])
        self.assertTrue(selected["original_mse_guard_would_reject"])
        self.assertGreater(selected["relative_mse"], selected["baseline_relative_mse"])
        self.assertEqual(selected["direction"], "full_to_short")
        np.testing.assert_array_equal(selected["public"], chosen["public"])

    def test_finalize_rewinds_before_reading_header(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = root / "candidate.basalt.partial"
            output = root / "candidate.basalt"
            writer = ModelWriter(str(partial))
            writer.add_bytes("experts", b"complete expert payload")
            writer.add_bytes("meta", b'{"name":"baseline"}' + b" " * 4096)
            writer.close()
            mf = pack.ModelFile(str(partial))
            experts = [{"relative_mse": 0.1, "baseline_relative_mse": 0.2,
                        "mean_role_cosine": 0.9, "baseline_mean_role_cosine": 0.8,
                        "changed_tiles": 12}]
            stats = pack.finalize(partial, output, mf, hashlib.sha256(b"complete expert payload").digest(),
                                  root / "baseline.basalt", "baseline-hash", root / "base.basalt", 1.0, experts)
            packed = pack.ModelFile(str(output))
            self.assertTrue(packed.verify("experts"))
            self.assertTrue(packed.verify("meta"))
            metadata = json.loads(packed.read("meta"))
            self.assertEqual(metadata["name"], "candidate")
            self.assertEqual(metadata["stq_datafree"]["changed_tiles"], 12)
            self.assertEqual(stats["file_bytes"], output.stat().st_size)


if __name__ == "__main__":
    unittest.main()
