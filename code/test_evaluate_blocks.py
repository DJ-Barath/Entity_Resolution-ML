import unittest
from pathlib import Path

from evaluate_blocks import evaluate
from split_dataset import staging_directory


class EvaluateBlocksTests(unittest.TestCase):
    def test_disjoint_chunks_and_full_coverage(self):
        with staging_directory(Path.cwd()) as directory:
            truth = directory / "truth.tsv"
            first = directory / "first.tsv"
            second = directory / "second.tsv"
            truth.write_text(
                "source1_entity_id\tmatched_entity_ids\n"
                "S1-a\tS2-a,S3-a\nS1-b\t\nS1-c\tS2-c\n"
            )
            first.write_text("source1_entity_id\tcandidate_entity_ids\nS1-a\tS2-a,S2-x\n")
            second.write_text("source1_entity_id\tcandidate_entity_ids\nS1-b\t\n")
            report = evaluate([first, second], truth)
            self.assertEqual(report["micro"]["precision"], 0.5)
            self.assertEqual(report["micro"]["recall"], 0.5)
            self.assertEqual(report["macro"]["f0_5"], 0.75)
            self.assertEqual(report["query_coverage"], 2 / 3)
            report = evaluate([first, second], truth, "all")
            self.assertEqual(report["micro"]["fn"], 2)
            self.assertEqual(report["micro"]["recall"], 1 / 3)
            with self.assertRaisesRegex(ValueError, "duplicated"):
                evaluate([first, first], truth)

