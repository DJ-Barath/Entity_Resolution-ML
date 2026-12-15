# Architecture and module map

[Setup and commands](../README.md) · [Implementation plan and handoff](IMPLEMENTATION_PLAN.md)

## Problem and data contracts

The challenge matches noisy business records across three sources. S1 is the deduplicated reference. S2 and S3 are the candidate galleries. A business in S1 can have any number of matches, including zero. Important noise patterns include name aliases, reordered or missing address components, business suffix changes, and multilingual text. The labeled corpus contains US and India records. The official test also includes France, so a new country must be processed through the same pipeline. See the [problem statement](../amazon_Problem_statement.pdf).

| Artifact | Required fields or contents |
|---|---|
| `{prefix}_source1.tsv`, `{prefix}_source2.tsv`, `{prefix}_source3.tsv` | `entity_id`, `business_name`, `business_address`, `country`. IDs have their source prefix. |
| `{prefix}_ground_truth.tsv` | `source1_entity_id`, `matched_entity_ids`. The second column is a comma-separated list of S2/S3 IDs, or empty. |
| Grouped candidate TSV | `source1_entity_id`, `candidate_entity_ids`. Each queried S1 ID gets a row, even when its list is empty. |
| Optional scored pair TSV | `source1_entity_id`, `candidate_entity_id`, `source`, `rank`, `score`, `blocker`. Rank is within S2 or S3. Lexical scores are rank-fusion scores. Dense scores are inner products of normalized embeddings. |
| Planned final predictions | `source1_entity_id`, `matched_entity_ids`. Use one row per official test S1 and retain only accepted candidates. |

The original labeled corpus contains 12,527,040 source records and 7,638,365 labeled links. An audit confirmed that each labeled target has one S1 owner in the local ground truth. This property can inform postprocessing experiments while leaving room for multiple targets per S1.

## Current execution flow

```mermaid
flowchart TD
    A["Original TSVs"] --> S["Optional grouped split"]
    S --> T["Labeled train partition"]
    S --> V["Evaluation and local test partitions"]
    A --> X["Official unlabeled test"]
    T --> L["Train lexical index"]
    L --> E["Optional hard-negative mining"]
    T --> E
    E --> P["Bi-encoder checkpoint"]
    V --> G["Selected gallery S2 and S3"]
    X --> G
    G --> K["Tantivy or FAISS index"]
    P --> K
    K --> R["Retrieve for selected S1 query slice"]
    R --> C["Grouped candidates and optional scored pairs"]
    C --> M["Evaluate on available labels"]
    C -. planned .-> F["Pair classifier and final TSV"]
```

The original training directory and the derived train partition can also serve directly as retrieval galleries. A query slice applies only to S1. It leaves S2 and S3 at their full size for the selected partition.

## Module map

| Module | Responsibility and extension point |
|---|---|
| [code/folder_mount.py](../code/folder_mount.py) | Resolve the Drive dataset link, download public files, or locate and validate an existing training folder. |
| [code/split_dataset.py](../code/split_dataset.py) | Group ground-truth owners and targets, assign reproducible partitions, verify record ownership, and write split TSVs plus `manifest.json`. |
| [code/generate_blocks.py](../code/generate_blocks.py) | Validate CLI/config, dispatch build and retrieval operations, enforce gallery identity, batch S1 queries, and publish outputs. `make_retriever` is the current backend dispatch point. |
| [code/blocking/data.py](../code/blocking/data.py) | Schemas, `Dataset`, `Record`, `Hit`, shared text helpers, streaming TSV reads, gallery identity, and recall aggregation. |
| [code/blocking/lexical.py](../code/blocking/lexical.py) | Tantivy schema and index writer, BM25 query channels, reciprocal rank fusion, and threaded batch retrieval. |
| [code/blocking/dense.py](../code/blocking/dense.py) | Character tokenizer, PyTorch bi-encoder, supervised trainer, optional hard-negative mining, FAISS build/search, and checkpoint I/O. |
| [code/blocking/progress.py](../code/blocking/progress.py) | Time-throttled retrieval progress on stderr. Uses a split-manifest count or query cap when available, and running counts otherwise. |
| [code/evaluate_blocks.py](../code/evaluate_blocks.py) | Evaluate grouped candidates against labels, merge metrics across disjoint query chunks, and report query coverage, micro/macro scores, and per-source totals. |
| [code/blocking_config.json](../code/blocking_config.json) | Editable defaults for lexical, encoder, training, retrieval progress, and ANN settings. Dataset paths, query slices, and retrieval budgets are selected through the CLI or notebook. |
| [blocking_colab.ipynb](../blocking_colab.ipynb) | Dataset setup, configuration, training, index build, chunked retrieval, and optional persistence to Drive. |
| [code/test_split_dataset.py](../code/test_split_dataset.py), [code/test_blocking.py](../code/test_blocking.py), [code/test_evaluate_blocks.py](../code/test_evaluate_blocks.py) | Regression coverage for partition ownership, retrieval, and evaluation semantics. |

The current blockers call their shared normalization helpers in `blocking/data.py` directly. The older `text_normalizer*.py` utilities are independent of the blocking entry point.

## Grouped splitting and leakage controls

The splitter starts with the labeled S1 owners and their S2/S3 links. It keeps labeled targets with their owner and co-locates records with identical normalized country, name, and address profiles. It also joins bounded same-name neighborhoods so plausible hard negatives remain available within a partition. Unlinked rows may follow a matching profile or a compatible name/address hint, with seeded assignment for other rows. Same-name and same-address co-location preserves the original labels. It creates useful distractors for later mining.

Build each gallery from its own split. Mine negatives and fit only on train. Tune retrieval and classification on evaluation, and reserve the labeled local test for final comparisons. The official competition test is a separate unlabeled corpus. Evaluation and local test galleries are smaller than the full gallery, which affects candidate competition and throughput.

## Lexical retrieval

1. Build two disk-backed Tantivy indexes, one for S2 and one for S3. Each indexes the normalized name and address with character n-grams. The current JSON config enables an additional transliterated name field and uses trigrams. Short names have an exact-match field.
2. For each S1, make separate field queries against both indexes. With `country_scope: same`, wrap each query with a required country term. The optional rare-gram cap retains the lowest-document-frequency grams among the available query grams.
3. Retrieve up to `max(top_k, channel_depth)` hits per field and source. Fetch the record IDs and sum reciprocal rank contributions for IDs appearing in multiple field results. Sort by fused score with an ID tie-break at the fusion stage and keep `top_k` per source.
4. Emit grouped candidates. The threaded wrapper splits S1 batches across workers sharing the immutable indexes.

At default config, each full-feature query can issue six Tantivy searches and fetch up to 360 intermediate hits at a 20-per-source output budget. Posting-list traversal, the nested country constraint, document-frequency lookups, and stored-ID fetches are separate potential costs. Benchmark them independently. The existing lexical indexes are source-wide. Physically sharded lexical indexes are a proposed change.

## Dense retrieval

1. Sample matched S1 anchors from the training partition with the configured seed and limit. Gather positives and optional lexical hard negatives from that partition. Positives enter training from ground truth even if the lexical miner missed them.
2. Hash name and address character n-grams and pool their embeddings separately. The shared encoder combines those fields and presence flags into an L2-normalized vector. The default dimension is 128. Train with a multi-positive contrastive loss, in-batch candidates, and mined negatives when provided. The positive mask treats every known target for an anchor as positive within its batch.
3. Save `encoder.pt` with learned weights, architecture and training config, training dataset identity, and fit metrics. Reuse that checkpoint to encode another split or the competition gallery.
4. Encode S2/S3, then build FAISS indexes and companion ID maps. The default HNSW index uses inner product over normalized vectors. With `country_scope: same`, each source-country shard is built independently. `kind: flat` provides an exact-search diagnostic. The checkpoint alone cannot retrieve neighbors until the gallery has been encoded and indexed.
5. Group S1 queries by country for sharded search. Encode each query batch, run FAISS search for both source shards, and map returned offsets back to IDs. Output row order may differ from lexical retrieval, so compare by S1 ID.

## Artifact lifecycle and evaluation

An index directory contains `metadata.json` with its backend, effective build settings, and gallery file identities. Gallery verification compares absolute S2/S3 paths, sizes, and modification times. A copied dataset at a different path or a changed TSV can require rebuilding. Use new index and output paths for rebuilds. The retrieval command stages outputs before publishing completed files. On long runs, use separate chunks if you need durable checkpoints between query ranges.

The optional retrieval report provides blocker recall and candidate workload. The standalone evaluator additionally measures precision, F1 and F0.5, both pooled across links and averaged across S1 entities. It measures candidate coverage against supplied labels. A high-recall blocker can admit many negatives for the classifier to remove. The operation shared by both retrievers is the CLI/output contract. Tantivy BM25 and FAISS HNSW have separate indexing and search implementations.

The competition's final metric averages F0.5 per S1 after the matching stage. For a nonempty expected or predicted set, the per-S1 score is `1.25 × TP / (predicted_count + 0.25 × expected_count)`. An S1 with an empty expected set and an empty prediction scores 1. This makes abstention on singleton businesses part of the classifier's decision problem.
