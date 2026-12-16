import csv
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from shutil import copy2

from blocking.data import Dataset, Recall, Record, SOURCE_COLUMNS, TARGET_SOURCES, verify_gallery
from split_dataset import staging_directory


def write_rows(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


class BlockingTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(staging_directory(Path.cwd()))
        self.data = Dataset.at(self.folder, "fixture")
        write_rows(self.data.source(1), SOURCE_COLUMNS, [
            ("S1-a", "Red Cedar Partners", "24 Oak Rd", "US"),
            ("S1-b", "Blue Willow Studio", "8 West Ave", "India"),
        ])
        write_rows(self.data.source(2), SOURCE_COLUMNS, [
            ("S2-a", "Red Cedar Partnrs", "24 Oak Rd", "US"),
            ("S2-b", "Blue Willow Studio", "8 West Ave", "India"),
            ("S2-c", "Red Cedar Partners", "24 Oak Rd", "France"),
        ])
        write_rows(self.data.source(3), SOURCE_COLUMNS, [
            ("S3-a", "Red Cedar Partners", "", "US"),
            ("S3-b", "Blue Willow Studio", "8 West Ave", "India"),
        ])
        write_rows(self.data.labels, ("source1_entity_id", "matched_entity_ids"), [
            ("S1-a", "S2-a,S3-a"),
            ("S1-b", "S2-b,S3-b"),
        ])

    def test_recall_counts_both_sources_and_queries_without_matches(self):
        metrics = Recall({"S1-a": {"S2-a", "S3-a"}, "S1-b": set()})
        metrics.add("S1-a", ["S2-a", "S2-c"])
        metrics.add("S1-b", [])
        report = metrics.report()
        self.assertEqual(report["link_recall"], 0.5)
        self.assertEqual(report["all_matches_recall"], 0)
        self.assertEqual(report["by_source"]["S3"]["expected"], 1)
        self.assertEqual(report["candidate_pairs"], 2)

    def test_restored_gallery_requires_explicit_override(self):
        metadata = {"gallery": self.data.gallery_identity()}
        restored = Dataset.at(self.folder / "restored", self.data.prefix)
        restored.directory.mkdir()
        for source in TARGET_SOURCES:
            copy2(self.data.source(source), restored.source(source))

        verify_gallery(metadata, self.data)
        with self.assertRaisesRegex(ValueError, "--force-gallery"):
            verify_gallery(metadata, restored)
        stderr = StringIO()
        with redirect_stderr(stderr):
            verify_gallery(metadata, restored, force_gallery=True)
        self.assertIn("--force-gallery skips the S2/S3 gallery identity check", stderr.getvalue())

    @unittest.skipUnless(find_spec("tantivy"), "Tantivy is required for this integration test")
    def test_lexical_retrieves_both_sources_with_country_filter(self):
        from blocking.lexical import LexicalConfig, LexicalRetriever, ParallelLexicalRetriever, build_index

        path = self.folder / "lexical"
        path.mkdir()
        build_index(self.data, path, LexicalConfig(threads=1))
        query = next(self.data.records(1))
        retriever = LexicalRetriever(path)
        records = [query, Record("S1-empty", "", "", query.country)]
        hit_lists = retriever.search(records, 1)
        self.assertEqual([hit.entity_id for hit in hit_lists[0]], ["S2-a", "S3-a"])
        self.assertEqual(hit_lists[1], [])
        parallel = ParallelLexicalRetriever(path, rare_grams=12, workers=2)
        self.addCleanup(parallel.close)
        self.assertEqual(parallel.search(records, 1), hit_lists)

    @unittest.skipUnless(find_spec("torch") and find_spec("faiss"), "PyTorch and FAISS are required")
    def test_dense_negative_mining_groups_countries_and_excludes_all_positives(self):
        from blocking.data import Hit
        from blocking.dense import TrainingConfig, mine_negatives

        class Retriever:
            metadata = {"backend": "dense", "config": {"country_scope": "same"}}

            def __init__(self):
                self.calls = []

            def search(self, records, top_k):
                self.calls.append([record.country for record in records])
                return [[Hit("S2-positive", 0.99), Hit("S3-positive", 0.98),
                         Hit("S3-negative", 0.96), Hit("S2-negative", 0.95)] for _ in records]

        retriever = Retriever()
        queries = {key: Record(key, "", "", country) for key, country in
                   (("S1-a", "us"), ("S1-b", "india"), ("S1-c", "us"))}
        labels = dict.fromkeys(queries, ("S2-positive", "S3-positive"))
        negatives = mine_negatives(retriever, queries, labels,
                                   TrainingConfig(hard_negatives=1, mining_batch_size=2))
        self.assertEqual(retriever.calls, [["india"], ["us", "us"]])
        self.assertEqual(negatives, dict.fromkeys(queries, ["S3-negative"]))

    @unittest.skipUnless(find_spec("torch") and find_spec("faiss"), "PyTorch and FAISS are required")
    def test_dense_trains_and_reopens_independent_country_shards(self):
        from blocking.dense import (
            AnnConfig, DenseRetriever, EncoderConfig, TrainingConfig, build_index, runtime, train,
        )

        device = runtime("cpu", 1)
        checkpoint = self.folder / "encoder.pt"
        train(self.data, checkpoint, EncoderConfig(buckets=128, token_dim=8, embedding_dim=8),
              TrainingConfig(max_anchors=2, epochs=1, batch_size=2), device)
        path = self.folder / "dense"
        path.mkdir()
        build_index(self.data, path, checkpoint, AnnConfig(threads=1, batch_size=2), device)
        retriever = DenseRetriever(path, device)
        for record, expected in zip(self.data.records(1), (["S2-a", "S3-a"], ["S2-b", "S3-b"])):
            hits = retriever.search([record], 1)[0]
            self.assertEqual([hit.entity_id for hit in hits], expected)
        self.assertEqual(retriever.search([Record("S1-empty", "Cedar", "", "missing")], 1), [[]])


if __name__ == "__main__":
    unittest.main()

