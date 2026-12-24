from __future__ import annotations

import unittest

from fp4_expert import HEADER, assemble, split


class ExpertContainerTest(unittest.TestCase):
    def test_offsets(self):
        parts = [bytes(11), bytes(7), bytes(19)]
        blob = assemble(parts)
        ranges = split(blob)
        self.assertEqual([blob[a:b] for a, b in ranges], parts)
        self.assertEqual(ranges[0][0], HEADER.size)
        self.assertEqual(ranges[-1][1], len(blob))

    def test_invalid_offsets_are_rejected(self):
        blob = bytearray(assemble([bytes(3), bytes(4), bytes(5)]))
        blob[20] = 0
        with self.assertRaises(ValueError):
            split(bytes(blob))


if __name__ == "__main__":
    unittest.main()
