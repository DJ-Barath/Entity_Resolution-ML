"""Shared TSV schemas, text views, and candidate metrics."""

import csv
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from uuid import uuid4


SEPARATORS = re.compile(r"[^\w/\-]+|_")
SOURCE_COLUMNS = ("entity_id", "business_name", "business_address", "country")
LABEL_COLUMNS = ("source1_entity_id", "matched_entity_ids")
TARGET_SOURCES = (2, 3)


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold().replace("&", " and ")
    return " ".join(SEPARATORS.sub(" ", value).split())


def transliterate(value):
    from anyascii import anyascii

    return normalize(anyascii(value))


def country_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@dataclass(frozen=True, slots=True)
class Record:
    entity_id: str
    name: str
    address: str
    country: str


@dataclass(frozen=True, slots=True)
class Hit:
    entity_id: str
    score: float


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"{path} must include {', '.join(required)}")
        for row in reader:
            if None in row or any(row[field] is None for field in required):
                raise ValueError(f"Malformed row {reader.line_num} in {path}")
            yield tuple(row[field] for field in required)


@dataclass(frozen=True)
class Dataset:
    directory: Path
    prefix: str

    @classmethod
    def at(cls, directory, prefix=None):
        directory = Path(directory).resolve()
        return cls(directory, prefix or directory.name)

    def source(self, number):
        return self.directory / f"{self.prefix}_source{number}.tsv"

    @property
    def labels(self):
        return self.directory / f"{self.prefix}_ground_truth.tsv"

    def records(self, number, limit=None, offset=0):
        stop = None if limit is None else offset + limit
        rows = islice(read_rows(self.source(number), SOURCE_COLUMNS), offset, stop)
        for row in rows:
            entity_id, name, address, country = row
            yield Record(entity_id, name, address, country_key(country))

    def record_count(self, number):
        """Read an optional split count without scanning the TSV."""
        if self.prefix != self.directory.name:
            return None
        try:
            with (self.directory.parent / "manifest.json").open(encoding="utf-8") as stream:
                size = json.load(stream)["splits"][self.prefix]["records"][f"S{number}"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return size if type(size) is int and size >= 0 else None

    def ground_truth(self):
        for anchor, raw in read_rows(self.labels, LABEL_COLUMNS):
            yield anchor, tuple(value.strip() for value in raw.split(",") if value.strip())

    def gallery_identity(self):
        result = []
        for number in TARGET_SOURCES:
            path = self.source(number)
            stat = path.stat()
            result.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        return result

    def identity(self):
        return {"directory": str(self.directory), "prefix": self.prefix}


def batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def read_metadata(directory):
    with (Path(directory) / "metadata.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def verify_gallery(metadata, dataset, *, force_gallery=False):
    if force_gallery:
        print(
            "Warning: --force-gallery skips the S2/S3 gallery identity check. "
            "Use an index built from the same gallery.",
            file=sys.stderr,
            flush=True,
        )
        return
    if metadata["gallery"] != dataset.gallery_identity():
        raise ValueError(
            "This index was built from a different S2/S3 gallery or its source files changed. "
            "If you restored the same gallery from a copy, retry with --force-gallery."
        )


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Recall:
    def __init__(self, truth):
        self.truth = truth
        self.queries = 0
        self.with_matches = 0
        self.all_matches_found = 0
        self.candidates = 0
        self.candidate_counts = {}
        self.counts_by_source = {f"S{source}": [0, 0] for source in TARGET_SOURCES}
        self.found = 0
        self.expected = 0

    def add(self, anchor, hits):
        if anchor not in self.truth:
            raise ValueError(f"Query {anchor} has no ground truth in this split")
        return self.add_expected(self.truth[anchor], hits)

    def add_expected(self, expected, hits):
        found = expected.intersection(hits)
        self.queries += 1
        self.candidates += len(hits)
        self.candidate_counts[len(hits)] = self.candidate_counts.get(len(hits), 0) + 1
        if expected:
            self.with_matches += 1
            self.all_matches_found += found == expected
        for entity_id in expected:
            self.counts_by_source[entity_id[:2]][1] += 1
        for entity_id in found:
            self.counts_by_source[entity_id[:2]][0] += 1
        self.found += len(found)
        self.expected += len(expected)
        return len(found)

    def percentile(self, fraction):
        minimum = math.ceil(self.queries * fraction)
        total = 0
        for count, frequency in sorted(self.candidate_counts.items()):
            total += frequency
            if total >= minimum:
                return count
        return None

    def report(self):
        return {
            "queries": self.queries,
            "candidate_pairs": self.candidates,
            "candidate_count_p50": self.percentile(0.50),
            "candidate_count_p95": self.percentile(0.95),
            "matched_anchors": self.with_matches,
            "anchors_with_all_matches": self.all_matches_found,
            "all_matches_recall": self.all_matches_found / self.with_matches if self.with_matches else None,
            "links_found": self.found,
            "links_expected": self.expected,
            "link_recall": self.found / self.expected if self.expected else None,
            "by_source": {
                source: {"found": found, "expected": expected, "recall": found / expected if expected else None}
                for source, (found, expected) in self.counts_by_source.items()
            },
        }

