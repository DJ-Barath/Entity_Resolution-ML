import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from split_dataset import FOLDS, LABEL_FIELDS, SOURCE_FIELDS, split_dataset, staging_directory


def write_tsv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class SplitDatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(staging_directory(Path.cwd()))
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.labels = self.inputs / "train_ground_truth.tsv"
        self.s1 = [
            ("S1-a", "Cedar Works", "11 Stone Rd", "US"),
            ("S1-b", "CEDAR WORKS", "22 Main St", "US"),
            ("S1-c", "Trade Co", "23 Spring St", "US"),
            ("S1-d", "Fern Studio", "24 Spring St", "US"),
        ]
        self.s1.extend(
            (f"S1-{n}", f"Business {n}", f"{n} Station Ln", "India") for n in range(64)
        )
        self.s2 = [
            ("S2-a", "The Cedar Group", "11 Stone Rd", "US"),
            ("S2-b", "Cedar Works", "22 Main St", "US"),
            ("S2-c", "Cedar Works", "22 Main St", "US"),
            ("S2-d", "Cedar Works", "24 Spring St", "US"),
            ("S2-name", "Cedar Works", "88 First St", "US"),
            ("S2-orphan", "Bistro Le Port", "31 Rue de Lille", "France"),
        ]
        self.s3 = [
            ("S3-a", "Cedar Works", "11 Stone Rd", "US"),
            ("S3-address", "Cabinet Nord", "11 Stone Rd", "US"),
            ("S3-orphan", "BISTRO LE PORT", "31 rue de Lille", "France"),
        ]
        self.links = [
            ("S1-a", "S2-a,S3-a"),
            ("S1-b", "S2-b"),
            ("S1-c", "S2-c"),
            ("S1-d", "S2-d"),
        ]
        self.links.extend((record[0], "") for record in self.s1[4:])

    def write_inputs(self):
        for number, source in enumerate((self.s1, self.s2, self.s3), start=1):
            write_tsv(self.inputs / f"train_source{number}.tsv", SOURCE_FIELDS, source)
        write_tsv(self.labels, LABEL_FIELDS, self.links)

    def run_split(self, name="split", **kwargs):
        with redirect_stdout(io.StringIO()):
            return split_dataset(self.inputs, self.root / name, **kwargs)

    def test_outputs_are_disjoint_and_keep_labels_and_related_records(self):
        self.write_inputs()
        result = self.run_split()
        assignment, actual_links = {}, {}
        for fold in FOLDS:
            directory = self.root / "split" / fold
            for number in (1, 2, 3):
                for row in read_tsv(directory / f"{fold}_source{number}.tsv"):
                    entity_id = row["entity_id"]
                    self.assertNotIn(entity_id, assignment)
                    assignment[entity_id] = fold
            for row in read_tsv(directory / f"{fold}_ground_truth.tsv"):
                anchor, ids = row["source1_entity_id"], row["matched_entity_ids"]
                self.assertNotIn(anchor, actual_links)
                actual_links[anchor] = ids
                self.assertEqual(assignment[anchor], fold)
                for target in filter(None, ids.split(",")):
                    self.assertEqual(assignment[target], fold)

        self.assertEqual(set(assignment), {row[0] for row in self.s1 + self.s2 + self.s3})
        self.assertEqual(actual_links, dict(self.links))
        known_competitors = (
            "S1-b", "S1-c", "S1-d", "S2-b", "S2-c", "S2-d", "S2-name", "S3-address"
        )
        for entity_id in known_competitors:
            self.assertEqual(assignment["S1-a"], assignment[entity_id])
        self.assertEqual(assignment["S2-orphan"], assignment["S3-orphan"])
        self.assertEqual(set(assignment.values()), set(FOLDS))
        self.assertEqual(result["labeled_links"], 5)
        self.assertEqual(self.run_split("repeated"), result)

    def test_zero_ratio_emits_empty_tables(self):
        self.write_inputs()
        self.run_split(ratios=(1, 0, 0))
        for fold in ("evaluation", "test"):
            self.assertEqual(read_tsv(self.root / "split" / fold / f"{fold}_source1.tsv"), [])

    def test_missing_target_fails_without_publishing_partial_data(self):
        self.s2.pop(0)
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "labeled target IDs missing"):
            self.run_split()
        self.assertFalse((self.root / "split").exists())

    def test_duplicate_source_record_fails_without_publishing_partial_data(self):
        self.s2.append(self.s2[-1])
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "Duplicate source record"):
            self.run_split()
        self.assertFalse((self.root / "split").exists())

    def test_rejects_target_with_multiple_owners(self):
        self.links[1] = ("S1-b", "S2-a")
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "Repeated ground-truth target"):
            self.run_split()
        self.assertFalse((self.root / "split").exists())


if __name__ == "__main__":
    unittest.main()

