import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import stq_datafree_pack as P


class DataFreePackTest(unittest.TestCase):
    def test_uniform_layout_and_rate_type(self):
        size = 3 * 5120 * 2304 * 28 // 128 + 6 * (5120 + 2304)
        text = P.layout_text([size] * (P.LAYERS * P.EXPERTS), 28)
        lines = text.splitlines()
        self.assertEqual(lines[1], f"0 194 194 0 {size} 194")
        self.assertEqual(lines[2], f"e 0 0 194 194 194 {size}")
        self.assertEqual(len(lines), 1 + P.LAYERS * (1 + P.EXPERTS))
        with self.assertRaises(ValueError):
            P.layout_text([size - 1] * (P.LAYERS * P.EXPERTS), 28)

    def test_primary_layout_rate(self):
        size = 3 * 5120 * 2304 * 38 // 128 + 6 * (5120 + 2304)
        text = P.layout_text([size] * (P.LAYERS * P.EXPERTS), 38)
        lines = text.splitlines()
        self.assertEqual(lines[1], f"0 199 199 0 {size} 199")
        self.assertEqual(lines[2], f"e 0 0 199 199 199 {size}")
        self.assertEqual(size, 10550784)

    def test_reclaim_only_encoded_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            blob = Path(directory) / "00003.pair1"
            blob.write_bytes(b"pair")
            other = Path(directory) / "00003.json"
            other.write_text("{}")
            self.assertEqual(P.reclaim_cached_blob(directory, 3), 4)
            self.assertFalse(blob.exists())
            self.assertTrue(other.exists())
            self.assertEqual(P.reclaim_cached_blob(directory, 3), 0)

    def test_resume_verifies_staged_blobs(self):
        blob = b"0123456789abcdef"
        digest = hashlib.sha256(blob).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            partial = cache / "staged.partial"
            partial.write_bytes(b"\0" * (2 << 20) + blob)
            summary = {"bytes": len(blob), "sha256": digest, "roles": [{"rate_n": 28}]}
            (cache / "00000.json").write_text(json.dumps(summary))
            self.assertEqual(P.partial_expert_count(partial, len(blob), 2), 1)
            got, _ = P.read_resumed_expert(partial, cache, 0, len(blob), 28)
            self.assertEqual(got, blob)
            summary["sha256"] = "0" * 64
            (cache / "00000.json").write_text(json.dumps(summary))
            with self.assertRaises(IOError):
                P.read_resumed_expert(partial, cache, 0, len(blob), 28)
            partial.write_bytes(b"\0" * (2 << 20) + b"short")
            summary["sha256"] = digest
            (cache / "00000.json").write_text(json.dumps(summary))
            with self.assertRaises(IOError):
                P.read_resumed_expert(partial, cache, 0, len(blob), 28)


if __name__ == "__main__":
    unittest.main()
