from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

import numpy as np

from alternative_codec_v2_combined_codec import decode_custom_stream
from alternative_codec_v2_mixed_rates import fixed_codebooks
from sparse_residual_v2_variable_rate import all_exact_option_deltas
from stq_datafree import all_tiles

ROOT = Path(__file__).resolve().parents[1]
RATES = np.asarray([24, 26, 28, 30, 32])


class SourceSemanticsAuditTest(unittest.TestCase):
    def test_single_option_start_scores_match_full_matrix(self):
        rng = np.random.default_rng(1001)
        residual = rng.standard_normal((256, 256))
        suh = (rng.standard_normal(256) * 0.03).astype(np.float16)
        svh = (rng.standard_normal(256) * 0.04).astype(np.float16)
        baseline = all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
        alternatives = np.asarray([all_tiles(rng.standard_normal((256, 256)).astype(np.float32))
                                   for _ in range(10)])
        expected = all_exact_option_deltas(residual, suh, svh, baseline, alternatives)
        for option in range(10):
            with self.subTest(option=option):
                actual = all_exact_option_deltas(residual, suh, svh, baseline, alternatives[option:option + 1])
                np.testing.assert_array_equal(actual[:, 0], expected[:, option])

    @unittest.skipUnless((ROOT / "results" / "sparse-residual-v2-scale-1001-gate-fixed.bin").is_file() and
                         (ROOT / "results" / "native-exact-scoring-1001-gate.bin").is_file(),
                         "binary reference fixtures are not distributed with the source release")
    def test_reference_and_candidate_allocation_decisions(self):
        reference_path = ROOT / "results" / "sparse-residual-v2-scale-1001-gate-fixed.bin"
        candidate_path = ROOT / "results" / "native-exact-scoring-1001-gate.bin"
        reference_bytes = reference_path.read_bytes()
        candidate_bytes = candidate_path.read_bytes()
        self.assertEqual(len(reference_bytes), 2595322)
        self.assertEqual(len(candidate_bytes), 2595323)
        self.assertEqual(hashlib.sha256(reference_bytes).hexdigest(),
                         "e6db84e71734f3092b029dbdf4760c2e64ec75ed22debb358f88dad43ea6fb06")
        self.assertEqual(hashlib.sha256(candidate_bytes).hexdigest(),
                         "14e50535891bb98147ffb2e1cc5a14fc6cce8d79dc6440a35ae788ab1843af09")
        codebooks = fixed_codebooks(RATES)
        reference = decode_custom_stream(reference_bytes, RATES, 5120, 2304, codebooks)
        candidate = decode_custom_stream(candidate_bytes, RATES, 5120, 2304, codebooks)
        np.testing.assert_array_equal(reference["suh"], candidate["suh"])
        np.testing.assert_array_equal(reference["svh"], candidate["svh"])
        np.testing.assert_array_equal(reference["custom"], candidate["custom"])
        changed = np.flatnonzero(reference["selection"] != candidate["selection"])
        np.testing.assert_array_equal(changed, [23311, 37603])
        np.testing.assert_array_equal(reference["selection"][changed], [2, 0])
        np.testing.assert_array_equal(candidate["selection"][changed], [3, 3])
        self.assertEqual(np.count_nonzero(reference["states"] != candidate["states"]), 364)

    def test_pipeline_evidence_remains_intact(self):
        import json

        document = json.loads((ROOT / "results" / "sparse-residual-v2-persistent-pipeline.json").read_text())
        self.assertTrue(document["all_states_scales_and_streams_exact"])
        self.assertEqual(document["independent_byte_identical_stream_pairs"], 24)
        self.assertEqual(document["best_configuration"], "q06-s06")
        self.assertFalse(document["full_model_encoding_started"])


if __name__ == "__main__":
    unittest.main()
