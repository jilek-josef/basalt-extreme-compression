from __future__ import annotations

import unittest

import numpy as np

from alternative_codec_v2_combined_codec import serialize_custom_stream
from alternative_codec_v2_mixed_rates import upgrade_stream
from full_pin_fast import encode
from stq_datafree import all_tiles, regularize


class AlternativeCodecV2MixedRatesTest(unittest.TestCase):
    def make_role(self):
        rng = np.random.default_rng(3436)
        original = rng.normal(size=(128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "mixed-rate-budget-test")
        return {"original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}

    def test_constrained_upgrade_never_exceeds_current_budget(self):
        rng = np.random.default_rng(3436)
        original = rng.normal(size=(128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "mixed-rate-budget-test")
        role = {"original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        current_rates = np.asarray([24, 26, 28, 30, 32], dtype=np.int64)
        expanded_rates = np.asarray([24, 26, 28, 30, 32, 34, 36], dtype=np.int64)
        states = encode(role["tiles"], 32, 8, 2)
        selection = np.full(64, 4, dtype=np.int64)
        stream = serialize_custom_stream(states, selection, np.zeros(64, dtype=np.int64),
                                         current_rates, suh, svh)
        result = upgrade_stream(role, stream, current_rates, expanded_rates, 0, 2)
        self.assertLessEqual(result["candidate_bytes"], len(stream))
        self.assertTrue(result["candidate_metrics"]["sse"] <= result["current_metrics"]["sse"] + 1e-12)


if __name__ == "__main__":
    unittest.main()
