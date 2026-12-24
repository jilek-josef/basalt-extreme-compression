from __future__ import annotations

import unittest

import numpy as np

from alternative_codec_v2_combined_codec import serialize_custom_stream
from alternative_codec_v2_joint_rates import RATES, joint_upgrade
from full_pin_fast import encode
from stq_datafree import all_tiles, regularize


class AlternativeCodecV2JointRatesTest(unittest.TestCase):
    def test_joint_search_is_budget_and_sse_non_regressing(self):
        rng = np.random.default_rng(3436)
        original = rng.normal(size=(128, 128)).astype(np.float32)
        inner, suh, svh = regularize(original, "joint-rate-test")
        role = {"original": original, "tiles": all_tiles(inner),
                "suh": suh.astype(np.float16), "svh": svh.astype(np.float16)}
        states = encode(role["tiles"], 32, 8, 2)
        selection = np.full(64, 4, dtype=np.int64)
        stream = serialize_custom_stream(states, selection, np.zeros(64, dtype=np.int64),
                                         RATES[:5], suh, svh)
        result = joint_upgrade(role, stream, 2, max_iterations=4)
        self.assertLessEqual(result["candidate_bytes"], len(stream))
        self.assertLessEqual(result["candidate_metrics"]["sse"], result["current_metrics"]["sse"] + 1e-12)
        if result["accepted"]:
            self.assertTrue(result["decode_verified"])


if __name__ == "__main__":
    unittest.main()
