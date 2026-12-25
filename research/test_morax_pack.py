from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import morax_pack as pack


class FakePool:
    def __init__(self, *args, **kwargs):
        self._pool = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def join(self):
        pass


def fake_expert(index: int):
    payloads = [bytes([65 + role]) * (index + role + 1) for role in range(3)]
    roles = []
    for role, payload in enumerate(payloads):
        roles.append({"role": pack.ROLE_NAMES[role], "bytes": len(payload),
                      "sha256": hashlib.sha256(payload).hexdigest(), "relative_mse": 0.1 / (index + role + 1),
                      "cosine": 0.99, "energy": float(100 * (role + 1)), "selected_candidate": "identity_forward",
                      "bounded_baseline_relative_mse": 0.2, "elapsed_seconds": 0.01})
    blob = b"".join(payloads)
    return index, blob, {"index": index, "layer": 0, "expert": index, "bytes": len(blob),
                         "sha256": hashlib.sha256(blob).hexdigest(), "load_seconds": 0.0,
                         "elapsed_seconds": 0.01, "roles": roles}


class MoraxPackTest(unittest.TestCase):
    def prepare(self, root: Path, resume: bool = False):
        source = root / "source.basalt"
        from model_file import ModelWriter
        writer = ModelWriter(str(source))
        writer.add_bytes("experts", b"old experts")
        writer.add_bytes("experts.layout", b"old layout")
        writer.add_bytes("engram", b"engram bytes")
        writer.add_bytes("gguf", b"dense bytes")
        writer.add_bytes("meta", b'{"arch":"deepseek41","name":"source"}')
        writer.close()
        output = root / "candidate.basalt"
        args = SimpleNamespace(source=source, model=root / "unused-model.basalt", out=output,
                               checkpoint=root / "checkpoint.json", stats=root / "summary.json", resume=None,
                               source_sha256="test-source", work_dir=root / "work", workers=2,
                               scoring_workers=1, transform_workers=1, downstream_workers=1,
                               depth=2, progress=1, limit=2, free_reserve_gib=0.0, name=None, force=False)
        if resume:
            _, blob, summary = fake_expert(0)
            old = root / "old.partial"
            old.write_bytes(b"\0" * (2 << 20) + blob)
            pack.write_checkpoint(args.checkpoint, {
                "output": output.name, "source_sha256": "test-source", "payload_cap": pack.PAYLOAD_CAP,
                "rate_alphabet": pack.RATE_ALPHABET, "limit": 2, "next_index": 1, "experts": [summary],
                "elapsed_seconds": 0.5,
            })
            args.resume = old
        return args

    def run_build(self, args):
        with patch.object(pack, "EXPERT_COUNT", 2), patch.object(pack, "EXPERTS", 2), \
                patch.object(pack, "LAYERS", 1), patch.object(pack, "EXPERT_WEIGHTS", 3 * 128 * 128), \
                patch.object(pack.mp, "Pool", FakePool), patch.object(pack, "encode_expert", fake_expert), \
                patch.object(pack, "bounded_imap", lambda pool, function, pending, depth: map(function, pending)):
            return pack.build(args)

    def test_complete_pack_and_section_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.prepare(Path(directory))
            stats = self.run_build(args)
            self.assertTrue(stats["full_model"])
            self.assertTrue(stats["section_hashes_verified"])
            packed = pack.ModelFile(str(args.out))
            for name in packed.names():
                self.assertTrue(packed.verify(name), name)
            expected_blobs = [fake_expert(index)[1] for index in range(2)]
            self.assertEqual(packed.read("experts"), b"".join(expected_blobs))
            roles = [role for index in range(2) for role in fake_expert(index)[2]["roles"]]
            expected_lengths = np.asarray([role["bytes"] for role in roles], dtype="<u4")
            np.testing.assert_array_equal(np.frombuffer(packed.read("morax.lengths"), dtype="<u4"), expected_lengths)
            layout = packed.read("experts.layout").decode()
            self.assertIn(f"0 {pack.TYPE_ID} {pack.TYPE_ID} 0 {pack.EXPERT_CAP} {pack.TYPE_ID}", layout)
            self.assertIn(f"e 0 1 {pack.TYPE_ID} {pack.TYPE_ID} {pack.TYPE_ID} {len(expected_blobs[1])}", layout)
            metadata = json.loads(packed.read("meta"))
            self.assertEqual(metadata["morax"]["target_bpw"], 2.25)
            self.assertEqual(packed.read("engram"), b"engram bytes")
            self.assertEqual(packed.read("gguf"), b"dense bytes")
            checkpoint = json.loads(args.checkpoint.read_text())
            self.assertEqual(checkpoint["status"], "complete")
            self.assertEqual(checkpoint["next_index"], 2)

    def test_resume_verifies_and_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.prepare(Path(directory), resume=True)
            stats = self.run_build(args)
            self.assertEqual(stats["resumed_experts"], 1)
            self.assertFalse(args.resume.exists())
            packed = pack.ModelFile(str(args.out))
            self.assertEqual(packed.read("experts"), fake_expert(0)[1] + fake_expert(1)[1])
            for name in packed.names():
                self.assertTrue(packed.verify(name), name)
        with tempfile.TemporaryDirectory() as directory:
            _, blob, summary = fake_expert(0)
            path = Path(directory) / "bad.partial"
            path.write_bytes(b"\0" * (2 << 20) + b"corrupt")
            with self.assertRaises(IOError):
                list(pack.resumed_chunks(path, [summary]))


if __name__ == "__main__":
    unittest.main()
