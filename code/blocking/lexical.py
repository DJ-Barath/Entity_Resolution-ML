"""Disk-backed character n-gram retrieval with per-field BM25 and rank fusion."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import tantivy

from .data import Hit, TARGET_SOURCES, batches, normalize, read_metadata, transliterate, write_json


@dataclass(frozen=True)
class LexicalConfig:
    min_gram: int = 3
    max_gram: int = 3
    max_query_grams: int = 64
    channel_depth: int = 60
    rrf_constant: int = 60
    transliteration: bool = False
    country_scope: str = "same"
    writer_memory_mb: int = 256
    threads: int = 2


def ngram_analyzer(config):
    return tantivy.TextAnalyzerBuilder(
        tantivy.Tokenizer.ngram(config.min_gram, config.max_gram, False)
    ).build()


def schema_for(config):
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("entity_id", stored=True, tokenizer_name="raw", index_option="basic")
    builder.add_text_field("country", tokenizer_name="raw", index_option="basic")
    builder.add_text_field("short_name", tokenizer_name="raw", index_option="basic")
    for field in ("name", "address"):
        builder.add_text_field(field, tokenizer_name="character_grams", index_option="freq")
    if config.transliteration:
        builder.add_text_field("name_ascii", tokenizer_name="character_grams", index_option="freq")
        builder.add_text_field("short_name_ascii", tokenizer_name="raw", index_option="basic")
    return builder.build()


def build_index(dataset, directory, config):
    schema = schema_for(config)
    analyzer = ngram_analyzer(config)
    counts = {}
    for source in TARGET_SOURCES:
        path = directory / f"source{source}"
        path.mkdir()
        index = tantivy.Index(schema, path=str(path))
        index.register_tokenizer("character_grams", analyzer)
        writer = index.writer(heap_size=config.writer_memory_mb * 1024**2, num_threads=config.threads)
        count = 0
        print(f"Indexing lexical S{source}", flush=True)
        for record in dataset.records(source):
            name, address = normalize(record.name), normalize(record.address)
            document = tantivy.Document(entity_id=record.entity_id, country=record.country)
            if name:
                document.add_text("name", name)
                if len(name) < config.min_gram:
                    document.add_text("short_name", name)
            if address:
                document.add_text("address", address)
            if config.transliteration and name:
                ascii_name = transliterate(name)
                if ascii_name:
                    document.add_text("name_ascii", ascii_name)
                    if len(ascii_name) < config.min_gram:
                        document.add_text("short_name_ascii", ascii_name)
            writer.add_document(document)
            count += 1
            if count % 250_000 == 0:
                print(f"  S{source}: {count:,} records", flush=True)
        writer.commit()
        writer.wait_merging_threads()
        counts[f"S{source}"] = count
    metadata = {
        "backend": "lexical", "config": asdict(config),
        "gallery": dataset.gallery_identity(), "counts": counts,
    }
    write_json(directory / "metadata.json", metadata)
    return metadata


class LexicalRetriever:
    def __init__(self, directory, rare_grams=None):
        directory = Path(directory)
        self.metadata = read_metadata(directory)
        if self.metadata["backend"] != "lexical":
            raise ValueError(f"Expected a lexical index at {directory}")
        self.config = LexicalConfig(**self.metadata["config"])
        self.rare_grams = rare_grams
        self.analyzer = ngram_analyzer(self.config)
        self.indexes = [
            tantivy.Index.open(str(directory / f"source{source}")) for source in TARGET_SOURCES
        ]

    def grams(self, value):
        grams = list(dict.fromkeys(self.analyzer.analyze(value)))
        limit = self.config.max_query_grams
        if len(grams) > limit:
            grams = [grams[index * len(grams) // limit] for index in range(limit)]
        return grams

    def channels(self, record):
        name, address = normalize(record.name), normalize(record.address)
        views = [(name, "name", "short_name"), (address, "address", None)]
        if self.config.transliteration:
            views.append((transliterate(name), "name_ascii", "short_name_ascii"))
        channels = []
        for value, field, short_field in views:
            if not value:
                continue
            if short_field and len(value) < self.config.min_gram:
                channels.append((short_field, [value], "basic"))
            elif terms := self.grams(value):
                channels.append((field, terms, "freq"))
        return channels

    def rank_source(self, index, country, channels, top_k):
        schema = index.schema
        searcher = index.searcher()
        scores = defaultdict(float)
        country_filter = None
        if self.config.country_scope == "same":
            country_filter = tantivy.Query.term_query(schema, "country", country, "basic")
        for field, terms, option in channels:
            if self.rare_grams is not None and option == "freq":
                frequencies = [(searcher.doc_freq(field, term), term) for term in terms]
                terms = [term for count, term in sorted(frequencies) if count][:self.rare_grams]
                if not terms:
                    continue
            query = tantivy.Query.boolean_query(
                [(tantivy.Occur.Should, tantivy.Query.term_query(schema, field, term, option))
                 for term in terms]
            )
            if country_filter is not None:
                query = tantivy.Query.boolean_query(
                    [(tantivy.Occur.Must, query), (tantivy.Occur.Must, country_filter)]
                )
            results = searcher.search(query, limit=max(top_k, self.config.channel_depth), count=False)
            for rank, (_, document) in enumerate(results.hits, start=1):
                entity_id = searcher.doc(document).get_first("entity_id")
                scores[entity_id] += 1 / (self.config.rrf_constant + rank)
        ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return [Hit(entity_id, score) for entity_id, score in ordered[:top_k]]

    def search(self, records, top_k):
        results = []
        for record in records:
            channels = self.channels(record)
            candidates = []
            for index in self.indexes:
                candidates.extend(self.rank_source(index, record.country, channels, top_k))
            results.append(candidates)
        return results


class ParallelLexicalRetriever:
    """Search batches concurrently against the same immutable indexes."""

    def __init__(self, directory, rare_grams, workers):
        self.retriever = LexicalRetriever(directory, rare_grams)
        self.metadata = self.retriever.metadata
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def search(self, records, top_k):
        size = max(1, (len(records) + self.workers - 1) // self.workers)
        tasks = [self.pool.submit(self.retriever.search, batch, top_k) for batch in batches(records, size)]
        return [hits for task in tasks for hits in task.result()]

    def close(self):
        self.pool.shutdown(cancel_futures=True)

