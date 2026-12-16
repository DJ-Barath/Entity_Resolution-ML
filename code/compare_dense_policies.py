"""Compare dense candidate selection policies offline on one ranked pool."""

import argparse
import csv
import json
import math
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from time import perf_counter

from blocking.data import Dataset, Hit, batches, read_metadata, read_rows, verify_gallery, write_json
from blocking.progress import BatchProgress, RetrievalProgressConfig
from evaluate_blocks import CandidateMetrics, ratio, target_set
from generate_blocks import positive_int, staged_file


SOURCES = ("S2", "S3")
PAIR_FIELDS = ("source1_entity_id", "candidate_entity_id", "source", "rank", "score", "blocker")


def ranked_queries(path):
    for anchor, rows in groupby(read_rows(path, PAIR_FIELDS), key=lambda row: row[0]):
        hits = {source: [] for source in SOURCES}
        for _, target, source, rank, raw_score, blocker in rows:
            score = float(raw_score)
            if (blocker != "dense" or source not in hits or not target.startswith(f"{source}-")
                    or int(rank) != len(hits[source]) + 1
                    or not math.isfinite(score) or abs(score) > 1.00001):
                raise ValueError(f"Invalid dense ranked pair for {anchor}: {target}")
            ranked = hits[source]
            if ranked and score > ranked[-1].score:
                raise ValueError(f"Dense scores are out of order for {anchor}, {source}")
            ranked.append(Hit(target, score))
        yield anchor, hits


def policy_report(metrics):
    report = metrics.report()
    report["mean_candidates"] = ratio(metrics.candidates, metrics.queries)
    report["candidate_count_p99"] = metrics.percentile(0.99)
    report["candidate_count_max"] = max(metrics.candidate_counts, default=0)
    report["empty_candidate_queries"] = metrics.candidate_counts.get(0, 0)
    return report


def write_missing_scores(args, missed, writer):
    from blocking.dense import embed, load_encoder, read_selected, runtime
    import numpy as np

    dataset = Dataset.at(args.data_dir, args.prefix)
    metadata = read_metadata(args.index_dir)
    if metadata["backend"] != "dense":
        raise ValueError("Missing-link scoring requires the dense index used for retrieval")
    verify_gallery(metadata, dataset)
    device = runtime(args.device, args.threads)
    encoder, tokenize = load_encoder(args.index_dir / "encoder.pt", device)
    query_ids = {anchor for anchor, _ in missed}
    target_ids = {target for _, target in missed}
    queries = read_selected(dataset, 1, query_ids) if query_ids else {}
    targets = {}
    for source in (2, 3):
        identifiers = {target for target in target_ids if target.startswith(f"S{source}-")}
        if identifiers:
            targets.update(read_selected(dataset, source, identifiers))

    writer.writerow(("source1_entity_id", "candidate_entity_id", "source", "cosine",
                     "same_country", "eligible_under_country_scope"))
    progress = None if args.no_progress else BatchProgress(
        RetrievalProgressConfig(), "Scoring missing links", "links", len(missed)
    )
    scored = 0
    for batch in batches(missed, args.score_batch_size):
        left = [queries[anchor] for anchor, _ in batch]
        right = [targets[target] for _, target in batch]
        scores = np.einsum("ij,ij->i", embed(encoder, tokenize, left, device),
                           embed(encoder, tokenize, right, device))
        for query, target, score in zip(left, right, scores, strict=True):
            same_country = query.country == target.country
            eligible = same_country or metadata["config"]["country_scope"] == "all"
            writer.writerow((query.entity_id, target.entity_id, target.entity_id[:2], float(score),
                             int(same_country), int(eligible)))
        scored += len(batch)
        if progress is not None:
            progress.update(scored)
    if progress is not None:
        progress.update(scored, finished=True)


def compare(args, labeled_writer=None):
    labels = {}
    for anchor, raw in read_rows(args.ground_truth, ("source1_entity_id", "matched_entity_ids")):
        if not anchor or anchor in labels:
            raise ValueError(f"Empty or duplicate ground-truth anchor {anchor!r}")
        labels[anchor] = raw
    anchor_count = len(labels)
    per_source = {k: CandidateMetrics() for k in sorted(set(args.per_source))}
    combined = {k: CandidateMetrics() for k in sorted(set(args.combined))}
    thresholds = {value: CandidateMetrics() for value in sorted(set(args.thresholds))}
    boundary = {value: Counter(dict.fromkeys((*SOURCES, "either_source"), 0)) for value in thresholds}
    pool = CandidateMetrics()
    histogram = {source: {"positive": Counter(), "negative": Counter()} for source in SOURCES}
    missed = []
    queries = ranked_queries(args.ranked)
    pending = next(queries, None)
    progress = None if args.no_progress else BatchProgress(
        RetrievalProgressConfig(), "Comparing candidate policies", "queries"
    )
    if labeled_writer is not None:
        labeled_writer.writerow(("source1_entity_id", "candidate_entity_id", "source", "source_rank",
                                 "combined_rank", "cosine", "label"))

    for anchor, raw in read_rows(args.candidates, ("source1_entity_id", "candidate_entity_ids")):
        if anchor not in labels:
            raise ValueError(f"Query {anchor!r} is duplicated or absent from ground truth")
        expected = target_set(labels.pop(anchor), anchor)
        candidate_ids = target_set(raw, anchor)
        hits = {source: [] for source in SOURCES}
        if pending is not None and pending[0] == anchor:
            _, hits = pending
            pending = next(queries, None)
        ranked = sorted((hit for source_hits in hits.values() for hit in source_hits),
                        key=lambda hit: (-hit.score, hit.entity_id))
        if len(ranked) != len(candidate_ids) or {hit.entity_id for hit in ranked} != candidate_ids:
            raise ValueError(f"Candidate and ranked TSVs disagree at {anchor}")
        if any(len(hits[source]) > args.pool_depth for source in SOURCES):
            raise ValueError(f"Ranked pool exceeds --pool-depth at {anchor}")

        pool.score(expected, candidate_ids)
        if args.missed_scores is not None:
            missed.extend((anchor, target) for target in sorted(expected - candidate_ids))
        source_ranks = {}
        if labeled_writer is not None:
            source_ranks = {hit.entity_id: rank for source_hits in hits.values()
                            for rank, hit in enumerate(source_hits, 1)}
        for combined_rank, hit in enumerate(ranked, 1):
            source = hit.entity_id[:2]
            positive = hit.entity_id in expected
            bin_index = min(args.histogram_bins - 1,
                            max(0, int((hit.score + 1) * args.histogram_bins / 2)))
            histogram[source]["positive" if positive else "negative"][bin_index] += 1
            if labeled_writer is not None:
                labeled_writer.writerow((anchor, hit.entity_id, source, source_ranks[hit.entity_id],
                                         combined_rank, hit.score, int(positive)))

        for k, metrics in per_source.items():
            metrics.score(expected, {hit.entity_id for source_hits in hits.values() for hit in source_hits[:k]})
        for k, metrics in combined.items():
            metrics.score(expected, {hit.entity_id for hit in ranked[:k]})
        for threshold, metrics in thresholds.items():
            metrics.score(expected, {hit.entity_id for hit in ranked if hit.score >= threshold})
            capped = [source for source, source_hits in hits.items()
                      if len(source_hits) == args.pool_depth and source_hits[-1].score >= threshold]
            boundary[threshold].update(capped)
            boundary[threshold]["either_source"] += bool(capped)
        if progress is not None and pool.queries % args.progress_batch_size == 0:
            progress.update(pool.queries)

    if pending is not None:
        raise ValueError(f"Ranked TSV has an unmatched query group at {pending[0]}")
    if not pool.queries:
        raise ValueError("Candidate TSV contains no queries")
    if progress is not None:
        progress.update(pool.queries, finished=True)
    return {
        "scope": "submitted",
        "submitted_anchors": pool.queries,
        "ground_truth_anchors": anchor_count,
        "query_coverage": ratio(pool.queries, anchor_count),
        "pool_depth_per_source": args.pool_depth,
        "deep_pool": policy_report(pool),
        "per_source_top_k": {k: policy_report(metrics) for k, metrics in per_source.items()},
        "combined_top_k": {k: policy_report(metrics) for k, metrics in combined.items()},
        "threshold": {
            value: {**policy_report(metrics), "queries_at_pool_boundary": dict(boundary[value])}
            for value, metrics in thresholds.items()
        },
        "score_histogram": {
            "bin_edges": [-1 + 2 * index / args.histogram_bins for index in range(args.histogram_bins + 1)],
            "by_source": {
                source: {label: [counts[i] for i in range(args.histogram_bins)]
                         for label, counts in histograms.items()}
                for source, histograms in histogram.items()
            },
        },
    }, missed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="Grouped output from the deep retrieval run")
    parser.add_argument("--ranked", type=Path, required=True, help="The same run's --pairs output")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--pool-depth", type=positive_int, required=True, help="The retrieval run's --top-k")
    parser.add_argument("--per-source", nargs="+", type=positive_int, default=[10, 20, 40, 80])
    parser.add_argument("--combined", nargs="+", type=positive_int, default=[20, 40])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.60, 0.70, 0.80, 0.90, 0.95])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--histogram-bins", type=positive_int, default=100)
    parser.add_argument("--progress-batch-size", type=positive_int, default=512)
    parser.add_argument("--labeled-pairs", type=Path, help="Optional scored TSV with exact link-membership labels")
    parser.add_argument("--missed-scores", type=Path, help="Optionally score labeled links absent from the pool")
    parser.add_argument("--data-dir", type=Path, help="Dataset directory for missing-link scoring")
    parser.add_argument("--prefix", help="Dataset filename prefix for missing-link scoring")
    parser.add_argument("--index-dir", type=Path, help="Dense index for missing-link scoring")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--score-batch-size", type=positive_int, default=512)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if max(*args.per_source, *args.combined) > args.pool_depth:
        parser.error("All comparison K values must be at most --pool-depth")
    if any(not -1 <= threshold <= 1 for threshold in args.thresholds):
        parser.error("Thresholds must be within [-1, 1]")
    if args.missed_scores and (args.data_dir is None or args.index_dir is None):
        parser.error("--missed-scores requires --data-dir and --index-dir")
    outputs = [path.resolve() for path in (args.output, args.labeled_pairs, args.missed_scores) if path]
    if len(outputs) != len(set(outputs)):
        parser.error("The report and optional TSVs must use distinct output paths")
    return args


def main():
    args = parse_args()
    started = perf_counter()
    try:
        with ExitStack() as stack:
            destination = stack.enter_context(staged_file(args.output))
            labeled_writer = None
            if args.labeled_pairs is not None:
                path = stack.enter_context(staged_file(args.labeled_pairs))
                stream = stack.enter_context(path.open("x", encoding="utf-8", newline=""))
                labeled_writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            report, missed = compare(args, labeled_writer)
            report["offline_comparison_seconds"] = perf_counter() - started
            if args.missed_scores is not None:
                path = stack.enter_context(staged_file(args.missed_scores))
                with path.open("x", encoding="utf-8", newline="") as stream:
                    write_missing_scores(args, missed, csv.writer(stream, delimiter="\t", lineterminator="\n"))
                report["directly_scored_missing_links"] = len(missed)
            write_json(destination, report)
        print(f"Wrote comparison report to {args.output}")
    except (OSError, ValueError, RuntimeError, ImportError, csv.Error) as error:
        raise SystemExit(f"Dense comparison failed: {error}") from error


if __name__ == "__main__":
    main()
