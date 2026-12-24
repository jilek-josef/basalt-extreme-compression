import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from decode_bench import decode_request, parse_bdone, read_placement, validate_token_ids


class DecodeBenchTest(unittest.TestCase):
    def test_done_metrics(self):
        row = parse_bdone("BDONE 0 64 length 1234.5 16 20 8 100 200 3 0")
        self.assertEqual(row["generated"], 64)
        self.assertEqual(row["accepted"], 16)
        self.assertEqual(row["offered"], 20)
        self.assertEqual(row["file_lookups"], 0)
        self.assertAlmostEqual(row["milliseconds_per_window"], 1234.5 / 8)
        self.assertAlmostEqual(row["decode_tokens_per_second"], 1000 * 64 / 1234.5)

    def test_decode_request_reads_prompt_and_done(self):
        engine = SimpleNamespace(
            stdin=io.StringIO(),
            stdout=iter(["PP 0 64 123.5\n", "BDONE 0 64 length 1234.5 16 20 8 100 200 3 0\n"]),
        )
        result, prompt_ms = decode_request(engine, 64, "1,2,3")
        self.assertEqual(engine.stdin.getvalue(), "BGEN 0 64 temp=0 1,2,3\n")
        self.assertEqual(prompt_ms, 123.5)
        self.assertEqual(result["generated"], 64)

    def test_token_fixture_validation(self):
        self.assertEqual(validate_token_ids("0,128803,128822"), "0,128803,128822")
        with self.assertRaises(ValueError):
            validate_token_ids("0,248045")
        with self.assertRaises(ValueError):
            validate_token_ids("")

    def test_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "engine.log"
            log.write_text(
                "basalt deepseek41: expert homes of 384 per layer: main card 21, second card 0, RAM 363, file 0; main card copies 0\n"
            )
            self.assertEqual(read_placement(log)["ssd_spill_experts"], 0)
            log.write_text(
                "basalt deepseek41: expert homes of 384 per layer: main card 23, second card 0, RAM 282, file 79; main card copies 0\n"
                "basalt: warning: 3160 experts on SSD (39.7 GiB) · free 39.7 GiB RAM\n"
            )
            placement = read_placement(log)
            self.assertEqual(placement["file_backed_per_layer"], 79)
            self.assertEqual(placement["ssd_spill_experts"], 3160)
            self.assertEqual(placement["ssd_spill_gib"], 39.7)

    def test_gpu_copies_are_separate_from_exclusive_homes(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "engine.log"
            log.write_text(
                "basalt deepseek41: expert homes of 384 per layer: main card 0, second card 0, RAM 355, file 29; main card copies 51\n"
                "basalt deepseek41: VRAM expert tier 20.05 GiB, 51 of 384 experts per layer (13%); CPU pool 15 workers\n"
                "basalt: warning: 1160 experts on SSD (11.4 GiB) · free 11.4 GiB RAM\n"
            )
            placement = read_placement(log)
            self.assertEqual(placement["main_card_per_layer"], 0)
            self.assertEqual(placement["main_card_copies_per_layer"], 51)
            self.assertEqual(placement["vram_tier_experts_per_layer"], 51)
            self.assertEqual(placement["file_backed_per_layer"], 29)

    def test_string_log_path_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "engine.log"
            log.write_text("expert homes of 384 per layer: main card 0, second card 0, RAM 355, file 29; main card copies 51\n")
            self.assertEqual(read_placement(str(log))["main_card_copies_per_layer"], 51)

    def test_missing_placement_is_not_reported_as_zero_spill(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "engine.log"
            log.write_text("no placement line\n")
            with self.assertRaises(ValueError):
                read_placement(log)


if __name__ == "__main__":
    unittest.main()
