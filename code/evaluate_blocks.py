"""Score grouped blocker candidate TSVs against labeled Source 1 records."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from blocking.data import Recall, read_rows, write_json


def target_set(raw, anchor):
    if not raw.strip():
        return set()
    ids = [part.strip() for part in raw.split(",")]
    if any(not value.startswith(("S2-", "S3-")) or len(value) <= 3 for value in ids):
        raise ValueError(f"Invalid target ID for {anchor}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate target ID for {anchor}")
    return set(ids)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def pair_metrics(tp, candidates, expected):
    return {
        "tp": tp,
        "fp": candidates - tp,
        "fn": expected - tp,
        "precision": ratio(tp, candidates),
        "recall": ratio(tp, expected),
        "f1": ratio(2 * tp, candidates + expected),
        "f0_5": ratio(1.25 * tp, candidates + 0.25 * expected),
    }


class CandidateMetrics(Recall):
    def __init__(self):
        super().__init__({})
        self.matches_found = 0
        self.predicted_by_source = Counter()
        self.macro = Counter()
        self.singletons = 0
        self.empty_singletons = 0

    def score(self, expected, candidates):
        true_positives = self.add_expected(expected, candidates)
        self.predicted_by_source.update(value[:2] for value in candidates)
        self.matches_found += bool(true_positives)
        self.singletons += not expected
        self.empty_singletons += not expected and not candidates
        for metric, value in pair_metrics(true_positives, len(candidates), len(expected)).items():
            if metric in ("precision", "recall", "f1", "f0_5"):
                self.macro[metric] += value if value is not None else float(not expected and not candidates)

    def report(self):
        result = super().report()
        result.update({
            "micro": pair_metrics(self.found, self.candidates, self.expected),
            "macro": {key: ratio(self.macro[key], self.queries)
                      for key in ("precision", "recall", "f1", "f0_5")},
            "any_match_recall": ratio(self.matches_found, self.with_matches),
            "singleton_anchors": self.singletons,
            "empty_singleton_rate": ratio(self.empty_singletons, self.singletons),
            "by_source": {
                source: pair_metrics(found, self.predicted_by_source[source], expected)
                for source, (found, expected) in self.counts_by_source.items()
            },
        })
        return result


def evaluate(candidate_paths, ground_truth, scope="submitted"):
    pending = {}
    for anchor, raw in read_rows(ground_truth, ("source1_entity_id", "matched_entity_ids")):
        if not anchor or anchor in pending:
            raise ValueError(f"Empty or duplicate ground-truth anchor {anchor!r}")
        pending[anchor] = raw

    label_count = len(pending)
    metrics = CandidateMetrics()
    for path in candidate_paths:
        for anchor, raw in read_rows(path, ("source1_entity_id", "candidate_entity_ids")):
            if anchor not in pending:
                raise ValueError(f"{path}: anchor {anchor!r} is duplicated or absent from ground truth")
            metrics.score(target_set(pending.pop(anchor), anchor), target_set(raw, anchor))
    if not metrics.queries:
        raise ValueError("Candidate files contain no queries")

    submitted = metrics.queries
    if scope == "all":
        for anchor, raw in pending.items():
            metrics.score(target_set(raw, anchor), set())
    return {
        "scope": scope,
        "ground_truth_anchors": label_count,
        "submitted_anchors": submitted,
        "missing_anchors": len(pending),
        "query_coverage": ratio(submitted, label_count),
        **metrics.report(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True,
                        help="One grouped TSV or several disjoint query chunks")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--scope", choices=("submitted", "all"), default="submitted",
                        help="Score submitted queries, or count missing queries as empty predictions")
    parser.add_argument("--output", type=Path, help="Also write a JSON report")
    args = parser.parse_args()
    try:
        report = evaluate(args.candidates, args.ground_truth, args.scope)
        if args.output:
            if args.output.resolve() in {path.resolve() for path in (*args.candidates, args.ground_truth)}:
                raise ValueError("The JSON report must use a different path from the input TSVs")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, report)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
