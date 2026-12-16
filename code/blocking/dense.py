"""Supervised, multi-positive bi-encoder and sharded FAISS retrieval."""

import math
import random
import shutil
import sys
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from time import perf_counter
from zlib import crc32

import faiss
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import (
    Hit, TARGET_SOURCES, batches, normalize, read_metadata, transliterate,
    verify_gallery, write_json,
)
from .progress import BatchProgress, RetrievalProgressConfig


_UNLOADED_SHARDS = object()


@dataclass(frozen=True)
class EncoderConfig:
    buckets: int = 65_536
    token_dim: int = 48
    embedding_dim: int = 128
    min_gram: int = 2
    max_gram: int = 4
    name_grams: int = 96
    address_grams: int = 160
    transliteration: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    max_anchors: int = 50_000
    epochs: int = 3
    batch_size: int = 64
    positives_per_anchor: int = 2
    hard_negatives: int = 4
    mining_top_k: int = 12
    mining_batch_size: int = 256
    mining_ef_search: int | None = None
    learning_rate: float = 0.001
    temperature: float = 0.07
    seed: int = 42


@dataclass(frozen=True)
class AnnConfig:
    kind: str = "hnsw"
    hnsw_m: int = 16
    ef_construction: int = 100
    ef_search: int = 80
    country_scope: str = "same"
    batch_size: int = 512
    threads: int = 4


def runtime(device, threads):
    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in the installed PyTorch")
    return torch.device(device)


class Tokenizer:
    def __init__(self, config):
        self.config = config

    def grams(self, views, limit):
        tokens = {}
        for width in range(self.config.min_gram, self.config.max_gram + 1):
            for value in views:
                if value:
                    padded = f"^{value}$"
                    for offset in range(len(padded) - width + 1):
                        token = padded[offset:offset + width]
                        tokens[token] = None
        if not tokens:
            return []
        grams = list(tokens)
        if len(grams) > limit:
            grams = [grams[index * len(grams) // limit] for index in range(limit)]
        return [crc32(gram.encode("utf-8")) % self.config.buckets for gram in grams]

    def __call__(self, record):
        name = normalize(record.name)
        names = [name]
        if self.config.transliteration and name:
            ascii_name = transliterate(name)
            if ascii_name != name:
                names.append(ascii_name)
        return (
            self.grams(names, self.config.name_grams),
            self.grams([normalize(record.address)], self.config.address_grams),
        )


def pack(parts, device):
    ids, offsets = [], [0]
    for tokens in parts:
        ids.extend(tokens)
        offsets.append(len(ids))
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(offsets, dtype=torch.long, device=device),
    )


class BiEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        options = {"mode": "mean", "include_last_offset": True}
        self.names = nn.EmbeddingBag(config.buckets, config.token_dim, **options)
        self.addresses = nn.EmbeddingBag(config.buckets, config.token_dim, **options)
        self.projection = nn.Sequential(
            nn.Linear(2 * config.token_dim + 2, 2 * config.embedding_dim),
            nn.GELU(),
            nn.Linear(2 * config.embedding_dim, config.embedding_dim),
        )

    def forward(self, tokenized, device):
        name, address = zip(*tokenized)
        flags = torch.tensor(
            [(bool(left), bool(right)) for left, right in tokenized],
            dtype=torch.float32, device=device,
        )
        name_vectors = self.names(*pack(name, device))
        address_vectors = self.addresses(*pack(address, device))
        combined = torch.cat((name_vectors, address_vectors, flags), dim=1)
        return F.normalize(self.projection(combined), dim=1)


def sample_anchors(dataset, maximum, rng):
    chosen = []
    count = 0
    for anchor, matches in dataset.ground_truth():
        if not matches:
            continue
        count += 1
        if len(chosen) < maximum:
            chosen.append((anchor, matches))
        elif (index := rng.randrange(count)) < maximum:
            chosen[index] = (anchor, matches)
    return dict(chosen)


def read_selected(dataset, source, identifiers):
    remaining = set(identifiers)
    found = {}
    for record in dataset.records(source):
        if record.entity_id in remaining:
            found[record.entity_id] = record
            remaining.remove(record.entity_id)
            if not remaining:
                break
    if remaining:
        example = next(iter(remaining))
        raise ValueError(f"{len(remaining):,} requested IDs absent from {dataset.source(source)}, including {example}")
    return found


def mine_negatives(retriever, queries, labels, config, *, progress_config=None):
    if retriever is None or config.hard_negatives == 0:
        return {}
    backend = retriever.metadata["backend"]
    records = queries.values()
    groups = (records,)
    if backend == "dense" and retriever.metadata["config"]["country_scope"] == "same":
        def country(record):
            return record.country

        groups = (group for _, group in groupby(sorted(records, key=country), key=country))
    negatives = {}
    progress = None
    if progress_config is not None:
        progress = BatchProgress(progress_config, f"Mining {backend} hard negatives", "anchors", len(queries))
    for group in groups:
        for batch in batches(group, config.mining_batch_size):
            for record, hits in zip(batch, retriever.search(batch, config.mining_top_k), strict=True):
                positives = labels[record.entity_id]
                candidates = sorted(hits, key=lambda hit: (-hit.score, hit.entity_id))
                negatives[record.entity_id] = [
                    hit.entity_id for hit in candidates if hit.entity_id not in positives
                ][:config.hard_negatives]
            if progress is not None:
                progress.update(len(negatives))
    if progress is not None:
        progress.update(len(negatives), finished=True)
    return negatives


def multi_positive_loss(q_vectors, t_vectors, positive, temperature):
    logits = (q_vectors @ t_vectors.T) / temperature
    log_probabilities = F.log_softmax(logits, dim=1)
    return -((log_probabilities * positive).sum(dim=1) / positive.sum(dim=1)).mean()


def train(dataset, destination, encoder_config, config, device, lexical_retriever=None, *,
          negative_retriever=None,
          progress_config=RetrievalProgressConfig(), force_gallery=False):
    if lexical_retriever is not None:
        if negative_retriever is not None:
            raise ValueError("Pass one hard-negative retriever")
        negative_retriever = lexical_retriever
    if negative_retriever is not None:
        verify_gallery(negative_retriever.metadata, dataset, force_gallery=force_gallery)
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    if progress_config is not None:
        print("Sampling labeled S1 anchors", file=sys.stderr, flush=True)
    labels = sample_anchors(dataset, config.max_anchors, rng)
    if not labels:
        raise ValueError("Bi-encoder training requires labeled S1 anchors with matches")
    if progress_config is not None:
        print(f"Loading {len(labels):,} sampled S1 anchors", file=sys.stderr, flush=True)
    queries = read_selected(dataset, 1, labels)
    mining_started = perf_counter()
    try:
        negatives = mine_negatives(negative_retriever, queries, labels, config, progress_config=progress_config)
    finally:
        if isinstance(negative_retriever, DenseRetriever):
            negative_retriever.clear_cached_shards()
    mining_seconds = perf_counter() - mining_started
    target_ids = {entity_id for matches in labels.values() for entity_id in matches}
    target_ids.update(entity_id for matches in negatives.values() for entity_id in matches)
    if progress_config is not None:
        print(f"Loading {len(target_ids):,} S2/S3 training targets", file=sys.stderr, flush=True)
    targets = {}
    for source in TARGET_SOURCES:
        ids = {entity_id for entity_id in target_ids if entity_id.startswith(f"S{source}-")}
        if ids:
            targets.update(read_selected(dataset, source, ids))
    if len(targets) != len(target_ids):
        raise ValueError("Training labels reference an invalid source")
    if len(labels) < 2 and not any(negatives.values()):
        raise ValueError("Training needs multiple anchors or a mined hard negative")

    encoder = BiEncoder(encoder_config).to(device)
    tokenize = lru_cache(maxsize=50_000)(Tokenizer(encoder_config))
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.learning_rate)
    anchor_ids = list(labels)
    means = []
    for epoch in range(config.epochs):
        rng.shuffle(anchor_ids)
        total, steps = 0.0, 0
        progress = None
        completed = 0
        if progress_config is not None:
            progress = BatchProgress(
                progress_config, f"Training epoch {epoch + 1}/{config.epochs}", "anchors", len(anchor_ids),
            )
        for batch in batches(anchor_ids, config.batch_size):
            selected = {}
            for anchor in batch:
                positives = labels[anchor]
                selected.update(dict.fromkeys(rng.sample(
                    positives, min(len(positives), config.positives_per_anchor)
                )))
                selected.update(dict.fromkeys(negatives.get(anchor, ())))
            candidate_ids = list(selected)
            # All of an anchor's labeled targets in this batch are positives,
            # including matches sampled by a different route.
            positive = torch.tensor(
                [[target in labels[anchor] for target in candidate_ids] for anchor in batch],
                device=device, dtype=torch.bool,
            )
            if not positive.all():
                query_vectors = encoder([tokenize(queries[anchor]) for anchor in batch], device)
                target_vectors = encoder([tokenize(targets[target]) for target in candidate_ids], device)
                loss = multi_positive_loss(query_vectors, target_vectors, positive, config.temperature)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
                steps += 1
            if progress is not None:
                completed += len(batch)
                progress.update(completed)
        if not steps:
            raise ValueError("No training batch had both a positive and a negative")
        means.append(total / steps)
        if progress is not None:
            progress.update(completed, finished=True, detail=f"mean loss {means[-1]:.4f}")

    torch.save({
        "encoder_config": asdict(encoder_config),
        "training_config": asdict(config),
        "training_data": dataset.identity(),
        "anchors": len(anchor_ids),
        "mined_pairs": sum(map(len, negatives.values())),
        "mining_backend": negative_retriever.metadata["backend"] if negative_retriever is not None else None,
        "mining_seconds": mining_seconds,
        "loss": means,
        "state_dict": encoder.state_dict(),
    }, destination)


def load_encoder(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = EncoderConfig(**checkpoint["encoder_config"])
    encoder = BiEncoder(config).to(device)
    encoder.load_state_dict(checkpoint["state_dict"])
    return encoder.eval(), Tokenizer(config)


def embed(encoder, tokenize, records, device):
    with torch.inference_mode():
        encoded = encoder([tokenize(record) for record in records], device)
        return encoded.cpu().numpy()


def new_index(config, dimension):
    if config.kind == "flat":
        return faiss.IndexFlatIP(dimension)
    index = faiss.IndexHNSWFlat(dimension, config.hnsw_m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = config.ef_construction
    index.hnsw.efSearch = config.ef_search
    return index


def build_index(dataset, directory, checkpoint, config, device, *,
                progress_config=RetrievalProgressConfig()):
    encoder, tokenize = load_encoder(checkpoint, device)
    dimension = encoder.config.embedding_dim
    shards = []
    for source in TARGET_SOURCES:
        spools = {}
        count = 0
        progress = None
        if progress_config is not None:
            progress = BatchProgress(
                progress_config, f"Encoding dense S{source}", "records", dataset.record_count(source),
            )
        with ExitStack() as stack:
            for batch in batches(dataset.records(source), config.batch_size):
                vectors = embed(encoder, tokenize, batch, device)
                for record, vector in zip(batch, vectors):
                    country = record.country if config.country_scope == "same" else None
                    if country not in spools:
                        stem = f"s{source}-{len(spools)}"
                        raw = stack.enter_context((directory / f"{stem}.f32").open("xb"))
                        ids = stack.enter_context((directory / f"{stem}.ids").open("x", encoding="utf-8"))
                        spools[country] = stem, raw, ids
                    _, raw, ids = spools[country]
                    raw.write(vector.tobytes())
                    ids.write(record.entity_id + "\n")
                count += len(batch)
                if progress is not None:
                    progress.update(count)
        indexed = 0
        if progress is not None:
            progress.update(count, finished=True)
            progress = BatchProgress(progress_config, f"Building S{source} FAISS index", "vectors", count)
        for country, (stem, _, _) in spools.items():
            path = directory / f"{stem}.f32"
            rows = path.stat().st_size // (dimension * np.dtype(np.float32).itemsize)
            index = new_index(config, dimension)
            with path.open("rb") as raw:
                while (vectors := np.fromfile(raw, dtype=np.float32, count=dimension * 16_384)).size:
                    vectors = vectors.reshape(-1, dimension)
                    index.add(vectors)
                    if progress is not None:
                        indexed += len(vectors)
                        progress.update(indexed)
            faiss.write_index(index, str(directory / f"{stem}.faiss"))
            del index
            path.unlink()
            shards.append({"source": source, "country": country, "stem": stem, "records": rows})
        if progress is not None:
            progress.update(indexed, finished=True)

    shutil.copyfile(checkpoint, directory / "encoder.pt")
    metadata = {
        "backend": "dense", "config": asdict(config), "gallery": dataset.gallery_identity(),
        "shards": shards,
    }
    write_json(directory / "metadata.json", metadata)
    return metadata


class DenseRetriever:
    def __init__(self, directory, device, ef_search=None):
        self.directory = Path(directory)
        self.metadata = read_metadata(directory)
        if self.metadata["backend"] != "dense":
            raise ValueError(f"Expected a dense index at {directory}")
        self.config = AnnConfig(**self.metadata["config"])
        self.encoder, self.tokenize = load_encoder(self.directory / "encoder.pt", device)
        self.device = device
        self.ef_search = self.config.ef_search if ef_search is None else ef_search
        self.active_country = _UNLOADED_SHARDS
        self.indexes = []
        if self.config.country_scope == "all":
            self.load_country(None)

    def clear_cached_shards(self):
        self.indexes.clear()
        self.active_country = _UNLOADED_SHARDS

    def load_country(self, country):
        self.indexes.clear()
        for shard in self.metadata["shards"]:
            if shard["country"] != country:
                continue
            stem = self.directory / shard["stem"]
            index = faiss.read_index(str(stem.with_suffix(".faiss")))
            if self.config.kind == "hnsw":
                index.hnsw.efSearch = self.ef_search
            with stem.with_suffix(".ids").open(encoding="utf-8") as stream:
                identifiers = [line.rstrip("\r\n") for line in stream]
            if len(identifiers) != index.ntotal:
                raise ValueError(f"ANN index and ID map disagree for {stem}")
            self.indexes.append((index, identifiers))
        self.active_country = country

    def search(self, records, top_k):
        country = None
        if self.config.country_scope == "same":
            country = records[0].country
            if any(record.country != country for record in records):
                raise ValueError("Dense search batches must contain a single country when sharded")
        if country != self.active_country:
            self.load_country(country)
        hits = [[] for _ in records]
        if not self.indexes:
            return hits
        vectors = embed(self.encoder, self.tokenize, records, self.device)
        for index, identifiers in self.indexes:
            scores, offsets = index.search(vectors, min(top_k, index.ntotal))
            for result, row_scores, row_offsets in zip(hits, scores, offsets):
                ranked = [
                    Hit(identifiers[offset], float(score))
                    for score, offset in zip(row_scores, row_offsets)
                    if offset >= 0 and math.isfinite(score)
                ]
                result.extend(sorted(ranked, key=lambda hit: (-hit.score, hit.entity_id)))
        return hits

