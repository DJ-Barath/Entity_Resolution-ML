"""Build, train, and compare blocking backends. Run with --help for commands."""

import argparse
import csv
import json
import math
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from blocking.data import Dataset, Recall, batches, read_metadata, verify_gallery, write_json
from blocking.progress import RetrievalProgress, RetrievalProgressConfig
from split_dataset import staging_directory


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def load_config(args):
    if args.config is None:
        return {}
    with args.config.open(encoding="utf-8") as stream:
        settings = json.load(stream)
    if not isinstance(settings, dict) or set(settings) - {"lexical", "encoder", "training", "ann", "retrieval"}:
        raise ValueError("Config must contain only lexical, encoder, training, ann, or retrieval sections")
    return settings


def validate_common(config):
    if config.country_scope not in ("same", "all"):
        raise ValueError("country_scope must be same or all")


def validate_grams(config):
    if not 1 <= config.min_gram <= config.max_gram:
        raise ValueError("Expected 1 <= min_gram <= max_gram")


def require_positive(config, names):
    for name in names.split():
        value = getattr(config, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def progress_settings(args, settings):
    config = RetrievalProgressConfig(**settings.get("retrieval", {}))
    return None if args.no_progress else config


def build_lexical(args, dataset):
    from blocking.lexical import LexicalConfig, build_index

    config = LexicalConfig(**load_config(args).get("lexical", {}))
    validate_common(config)
    require_positive(config, "min_gram max_gram max_query_grams channel_depth rrf_constant writer_memory_mb threads")
    validate_grams(config)
    publish_index(args.index_dir, lambda directory: build_index(dataset, directory, config))


def train_dense(args, dataset):
    from blocking.dense import DenseRetriever, EncoderConfig, TrainingConfig, runtime, train

    settings = load_config(args)
    progress_config = progress_settings(args, settings)
    encoder = EncoderConfig(**settings.get("encoder", {}))
    config = TrainingConfig(**settings.get("training", {}))
    require_positive(encoder, "buckets token_dim embedding_dim min_gram max_gram name_grams address_grams")
    validate_grams(encoder)
    require_positive(config, "max_anchors epochs batch_size positives_per_anchor mining_top_k mining_batch_size")
    if config.mining_ef_search is not None:
        require_positive(config, "mining_ef_search")
    if config.batch_size < 2:
        raise ValueError("batch_size must be at least 2")
    if type(config.hard_negatives) is not int or config.hard_negatives < 0:
        raise ValueError("hard_negatives must be a nonnegative integer")
    for value in (config.learning_rate, config.temperature):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("learning_rate and temperature must be finite and positive")
    device = runtime(args.device, args.threads)
    negative_retriever = None
    if args.negative_index and config.hard_negatives:
        backend = read_metadata(args.negative_index)["backend"]
        if backend == "dense":
            negative_retriever = DenseRetriever(args.negative_index, device, config.mining_ef_search)
        elif backend == "lexical":
            from blocking.lexical import LexicalRetriever

            negative_retriever = LexicalRetriever(args.negative_index)
        else:
            raise ValueError(f"Unknown hard-negative index backend {backend!r}")
    with staged_file(args.checkpoint) as temporary:
        train(
            dataset, temporary, encoder, config, device, negative_retriever=negative_retriever,
            progress_config=progress_config, force_gallery=args.force_gallery,
        )
    print(f"Wrote encoder checkpoint to {args.checkpoint}", flush=True)


def build_dense(args, dataset):
    from blocking.dense import AnnConfig, build_index, runtime

    settings = load_config(args)
    progress_config = progress_settings(args, settings)
    config = AnnConfig(**settings.get("ann", {}))
    validate_common(config)
    require_positive(config, "hnsw_m ef_construction ef_search batch_size threads")
    if config.kind not in ("hnsw", "flat"):
        raise ValueError("ANN kind must be hnsw or flat")
    device = runtime(args.device, args.threads or config.threads)
    publish_index(
        args.index_dir,
        lambda directory: build_index(
            dataset, directory, args.checkpoint, config, device, progress_config=progress_config,
        ),
    )


def publish_index(destination, build):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Index destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with staging_directory(destination.parent) as staging:
        metadata = build(staging)
        metadata["build_seconds"] = time.perf_counter() - started
        write_json(staging / "metadata.json", metadata)
        staging.rename(destination)
    print(f"Wrote index to {destination} ({metadata['build_seconds']:.1f}s)", flush=True)


@contextmanager
def staged_file(destination):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    path = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        yield path
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        path.rename(destination)
    finally:
        path.unlink(missing_ok=True)


def query_batches(dataset, limit, offset, batch_size, by_country):
    if not by_country:
        yield from batches(dataset.records(1, limit, offset), batch_size)
        return
    countries = sorted({record.country for record in dataset.records(1, limit, offset)})
    for country in countries:
        records = (record for record in dataset.records(1, limit, offset) if record.country == country)
        yield from batches(records, batch_size)


def make_retriever(args, dataset):
    metadata = read_metadata(args.index_dir)
    verify_gallery(metadata, dataset, force_gallery=args.force_gallery)
    if metadata["backend"] == "lexical":
        from blocking.lexical import LexicalRetriever, ParallelLexicalRetriever

        if args.lexical_workers > 1:
            return ParallelLexicalRetriever(args.index_dir, args.lexical_rare_grams, args.lexical_workers), False
        return LexicalRetriever(args.index_dir, args.lexical_rare_grams), False
    if metadata["backend"] == "dense":
        from blocking.dense import DenseRetriever, runtime

        commands = metadata["config"]
        device = runtime(args.device, args.threads or commands["threads"])
        return DenseRetriever(args.index_dir, device, args.ef_search), commands["country_scope"] == "same"
    raise ValueError(f"Unknown index backend {metadata['backend']!r}")


def optional_metrics(args, dataset):
    if args.metrics is None:
        return None
    selected = None
    if args.query_limit is not None or args.query_offset:
        selected = {record.entity_id for record in dataset.records(1, args.query_limit, args.query_offset)}
    truth = {
        anchor: set(matches) for anchor, matches in dataset.ground_truth()
        if selected is None or anchor in selected
    }
    return Recall(truth)


def progress_target(dataset, limit, offset):
    size = dataset.record_count(1)
    if size is None:
        return limit
    remaining = max(0, size - offset)
    return (remaining if limit is None else min(remaining, limit)) or None


def retrieve(args, dataset):
    outputs = [path.resolve() for path in (args.output, args.pairs, args.metrics) if path]
    if len(outputs) != len(set(outputs)):
        raise ValueError("Candidates, pair details, and metrics must use distinct output paths")
    progress_config = progress_settings(args, load_config(args))
    progress = None
    if progress_config is not None:
        target = progress_target(dataset, args.query_limit, args.query_offset)
        progress = RetrievalProgress(progress_config, target)
    retriever, by_country = make_retriever(args, dataset)
    metrics = optional_metrics(args, dataset)
    started = time.perf_counter()
    total_queries, total_pairs = 0, 0
    with ExitStack() as outputs_stack:
        if args.lexical_workers > 1 and retriever.metadata["backend"] == "lexical":
            outputs_stack.callback(retriever.close)
        candidate_path = outputs_stack.enter_context(staged_file(args.output))
        pair_path = outputs_stack.enter_context(staged_file(args.pairs)) if args.pairs else None
        metrics_path = outputs_stack.enter_context(staged_file(args.metrics)) if args.metrics else None
        with ExitStack() as files:
            file = files.enter_context(candidate_path.open("x", encoding="utf-8", newline=""))
            candidates = csv.writer(file, delimiter="\t", lineterminator="\n")
            candidates.writerow(("source1_entity_id", "candidate_entity_ids"))
            details = None
            if pair_path:
                file = files.enter_context(pair_path.open("x", encoding="utf-8", newline=""))
                details = csv.writer(file, delimiter="\t", lineterminator="\n")
                details.writerow(("source1_entity_id", "candidate_entity_id", "source", "rank", "score", "blocker"))
            for batch in query_batches(dataset, args.query_limit, args.query_offset, args.batch_size, by_country):
                results = retriever.search(batch, args.top_k)
                for record, hits in zip(batch, results, strict=True):
                    ids = list(dict.fromkeys(hit.entity_id for hit in hits))
                    candidates.writerow((record.entity_id, ",".join(ids)))
                    if details is not None:
                        ranks = {}
                        for hit in hits:
                            source = hit.entity_id[:2]
                            ranks[source] = ranks.get(source, 0) + 1
                            details.writerow((record.entity_id, hit.entity_id, source, ranks[source],
                                              hit.score, retriever.metadata["backend"]))
                    if metrics:
                        metrics.add(record.entity_id, ids)
                    total_queries += 1
                    total_pairs += len(ids)
                if progress is not None:
                    progress.update(total_queries, total_pairs)
        elapsed = time.perf_counter() - started
        if metrics:
            report = metrics.report()
            report.update({
                "backend": retriever.metadata["backend"], "top_k_per_source": args.top_k,
                "country_scope": retriever.metadata["config"]["country_scope"],
                "dataset": dataset.identity(), "seconds": elapsed,
                "index_build_seconds": retriever.metadata.get("build_seconds"),
                "query_limit": args.query_limit,
                "query_offset": args.query_offset,
            })
            if retriever.metadata["backend"] == "dense":
                report.update({"ann_kind": retriever.config.kind, "ef_search": retriever.ef_search})
            else:
                report.update({
                    "lexical_workers": args.lexical_workers,
                    "lexical_rare_grams": args.lexical_rare_grams,
                })
            write_json(metrics_path, report)
    if progress is not None:
        progress.update(total_queries, total_pairs, finished=True)
    print(f"Wrote {total_pairs:,} candidates for {total_queries:,} queries in {elapsed:.1f}s", flush=True)
    if metrics:
        recall = report["link_recall"]
        print(f"Link recall: {recall:.2%}" if recall is not None else "No labeled links in queried rows")


def parser_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, handler, help_text, fold):
        subparser = commands.add_parser(name, help=help_text)
        subparser.set_defaults(handler=handler)
        subparser.add_argument("--data-dir", type=Path, default=Path("Dataset/splits") / fold)
        subparser.add_argument("--prefix", help="Filename prefix, defaults to the data directory name")
        return subparser

    lexical = command("build-lexical", build_lexical, "Build Tantivy BM25 indexes", "train")
    lexical.add_argument("--index-dir", type=Path, required=True)
    lexical.add_argument("--config", type=Path)

    training = command("train-dense", train_dense, "Train the supervised bi-encoder", "train")
    training.add_argument("--checkpoint", type=Path, required=True)
    training.add_argument("--negative-index", type=Path, help="Dense or lexical index built from this training gallery")
    training.add_argument("--config", type=Path)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.add_argument("--threads", type=positive_int, default=4)

    dense = command("build-dense", build_dense, "Encode one gallery and build FAISS indexes", "evaluation")
    dense.add_argument("--checkpoint", type=Path, required=True)
    dense.add_argument("--index-dir", type=Path, required=True)
    dense.add_argument("--config", type=Path)
    dense.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    dense.add_argument("--threads", type=positive_int)

    retrieval = command("retrieve", retrieve, "Emit grouped S1 candidates and optional evaluation metrics", "evaluation")
    retrieval.add_argument("--index-dir", type=Path, required=True)
    retrieval.add_argument("--config", type=Path, help="JSON config with retrieval progress settings")
    retrieval.add_argument("--output", type=Path, required=True)
    retrieval.add_argument("--pairs", type=Path, help="Optional scored pair-per-row TSV")
    retrieval.add_argument("--metrics", type=Path, help="Optional recall report for a labeled split")
    retrieval.add_argument("--top-k", type=positive_int, default=20, help="Candidate cap per source and query")
    retrieval.add_argument("--batch-size", type=positive_int, default=512)
    retrieval.add_argument("--query-limit", type=positive_int, help="Pair at most N S1 rows; omit to pair all remaining rows")
    retrieval.add_argument("--query-offset", type=int, default=0,
                           help="Skip this many S1 rows before applying the limit")
    retrieval.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    retrieval.add_argument("--threads", type=positive_int)
    retrieval.add_argument("--ef-search", type=positive_int, help="Override HNSW search effort")
    retrieval.add_argument("--lexical-workers", type=positive_int, default=1,
                           help="Run lexical queries concurrently")
    retrieval.add_argument("--lexical-rare-grams", type=positive_int,
                           help="Keep this many of the rarest indexed grams per lexical query channel")
    for subparser in (training, dense, retrieval):
        subparser.add_argument("--no-progress", action="store_true", help="Disable progress updates")
    for subparser in (training, retrieval):
        subparser.add_argument(
            "--force-gallery", action="store_true",
            help="Skip the S2/S3 gallery identity check when reusing an index",
        )
    return parser


def main():
    args = parser_for_cli().parse_args()
    try:
        if getattr(args, "query_offset", 0) < 0:
            raise ValueError("query offset must be nonnegative")
        args.handler(args, Dataset.at(args.data_dir, args.prefix))
    except (OSError, ValueError, RuntimeError, TypeError, ImportError, csv.Error) as error:
        print(f"Blocking failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

