from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fp4ecr_pack import EXPERTS, LAYERS, layout_text, reclaim_cached_blob


class PackLayoutTest(unittest.TestCase):
    def test_per_expert_v8_layout(self):
        sizes = [1] * (LAYERS * EXPERTS)
        text = layout_text(sizes)
        lines = text.splitlines()
        self.assertIn(f"total {len(sizes)}", lines[0])
        self.assertEqual(len(lines), 1 + LAYERS + len(sizes))
        self.assertEqual(lines[1], "0 216 216 0 1 216")
        self.assertEqual(lines[2], "e 0 0 216 216 216 1")
        self.assertEqual(lines[-1], f"e {LAYERS - 1} {EXPERTS - 1} 216 216 216 1")

    def test_reclaim_only_cached_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            blob = Path(directory) / "00007.fp4ecx"
            stats = Path(directory) / "00007.json"
            blob.write_bytes(b"packed expert")
            stats.write_text("{}")
            self.assertEqual(reclaim_cached_blob(directory, 7), len(b"packed expert"))
            self.assertFalse(blob.exists())
            self.assertEqual(stats.read_text(), "{}")
            self.assertEqual(reclaim_cached_blob(directory, 7), 0)


if __name__ == "__main__":
    unittest.main()
