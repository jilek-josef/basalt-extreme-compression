from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import kld_eval as K


def write_rows(path: Path, rows: list[tuple[int, int, np.ndarray]]) -> None:
    with path.open("wb") as f:
        for position, target, logits in rows:
            f.write(struct.pack("<qi", position, target))
            f.write(np.asarray(logits, dtype="<f4").tobytes())


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.old_vocab = K.VOCAB
        self.old_record = K.RECORD_BYTES
        self.old_chunk = K.ROWS_PER_CHUNK
        K.VOCAB = 4
        K.RECORD_BYTES = 12 + 4 * K.VOCAB

    def tearDown(self):
        K.VOCAB = self.old_vocab
        K.RECORD_BYTES = self.old_record
        K.ROWS_PER_CHUNK = self.old_chunk

    def test_limited_score_allows_a_prefix_only(self):
        base = np.log(np.array([.7, .2, .05, .05]))
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "a.bin"
            b = Path(directory) / "b.bin"
            write_rows(a, [(255, 0, base), (256, 1, base)])
            write_rows(b, [(255, 0, base)])
            self.assertEqual(K.score(a, b, 1)["rows"], 1)
            with self.assertRaises(ValueError):
                K.score(a, b, 2)

    def test_identical_and_changed_distributions(self):
        base = np.log(np.array([.7, .2, .05, .05]))
        changed = np.log(np.array([.2, .7, .05, .05]))
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "a.bin"
            b = Path(directory) / "b.bin"
            rows = [(255, 0, base), (256, 1, base)]
            write_rows(a, rows)
            write_rows(b, rows)
            same = K.score(a, b)
            self.assertAlmostEqual(same["kld_mean"], 0.0, places=7)
            self.assertEqual(same["top1_agreement"], 1.0)
            write_rows(b, [(255, 0, changed), (256, 1, changed)])
            different = K.score(a, b)
            self.assertGreater(different["kld_mean"], 0.0)
            self.assertEqual(different["top1_agreement"], 0.0)


    def test_row_manifest_contains_the_content_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.bin"
            path.write_bytes(b"test rows")
            digest = K.write_row_manifest(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(path.with_suffix(".sha256").read_text(), f"{digest}  {path}\n")

    def test_nonfinite_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "a.bin"
            b = Path(directory) / "b.bin"
            base = np.log(np.array([.7, .2, .05, .05]))
            write_rows(a, [(255, 0, base)])
            write_rows(b, [(255, 0, np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32))])
            with self.assertRaises(ValueError):
                K.score(a, b)

    def test_cgroup_limit_is_read_from_the_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for line in Path("/proc/self/cgroup").read_text().splitlines():
                if line.startswith("0::"):
                    group = line[4:]
                    path = root / group.lstrip("/")
                    path.mkdir(parents=True)
                    (path / "memory.max").write_text("128849018880\n")
                    (path / "memory.current").write_text("123456\n")
                    self.assertEqual(K.cgroup_snapshot(os.getpid(), root),
                                     {"path": group, "memory_max": "128849018880", "memory_current_bytes": 123456})
                    (path / "memory.peak").write_text("234567\n")
                    self.assertEqual(K.cgroup_snapshot(os.getpid(), root)["memory_peak_bytes"], 234567)
                    break
            else:
                self.skipTest("no cgroup v2 group")

    def test_paired_score_reports_b_minus_a(self):
        K.ROWS_PER_CHUNK = 1
        base = np.log(np.array([.7, .2, .05, .05]))
        changed = np.log(np.array([.2, .7, .05, .05]))
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.bin"
            a = Path(directory) / "a.bin"
            b = Path(directory) / "b.bin"
            rows = [(255, 0, base), (256, 0, base)]
            write_rows(reference, rows)
            write_rows(a, rows)
            write_rows(b, [(255, 0, changed), (256, 0, changed)])
            result = K.paired_score(reference, a, b)
            difference = result["paired"]["test_b_minus_test_a"]
            self.assertGreater(difference["kld_mean"], 0)
            self.assertEqual(difference["top1_agreement"], -1)
            self.assertGreater(difference["ppl_ratio"], 1)
            self.assertEqual(result["paired"]["top1_agreement_a_b"], 0)
            self.assertEqual(result["paired"]["difference_chunk_bootstrap_95"]["chunks"], 2)

    def test_chunk_bootstrap_is_deterministic(self):
        K.ROWS_PER_CHUNK = 1
        base = np.log(np.array([.7, .2, .05, .05]))
        changed = np.log(np.array([.2, .7, .05, .05]))
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "a.bin"
            b = Path(directory) / "b.bin"
            rows = [(255, 0, base), (256, 1, changed), (257, 0, base), (258, 1, changed)]
            write_rows(a, rows)
            write_rows(b, rows)
            first = K.score(a, b)["chunk_bootstrap_95"]
            second = K.score(a, b)["chunk_bootstrap_95"]
            self.assertEqual(first, second)
            self.assertEqual(first["chunks"], 4)
            self.assertEqual(first["resamples"], 2000)


if __name__ == "__main__":
    unittest.main()
