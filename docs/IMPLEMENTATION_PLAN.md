# Implementation plan and chat handoff

[Setup and commands](../README.md) · [Architecture and module map](ARCHITECTURE.md)

## Current state

Implemented and exercised locally:

- Grouped train, evaluation, and local test splitting with an audit of all 7,638,365 labeled links. No labeled link crosses a derived partition.
- Tantivy character n-gram retrieval and supervised PyTorch bi-encoder with FAISS HNSW retrieval.
- Shared candidate writer, independent TSV evaluator, dataset downloader, and S1 slicing. Both retrieval paths have throttled progress reporting.
- Colab notebook with editable run settings. The notebook cells were syntax-checked and the dataset downloader was checked locally and with mocked downloads. A complete Colab run and live Drive download remain unverified.

The pair classifier, hybrid blocker, and final competition exporter are planned. The active optimization issue is full-scale lexical throughput.

## Measured baseline and open problem

A local benchmark indexed the full evaluation gallery of **1,031,105 S2/S3 records**, then ran both backends on the same first **350 S1 queries**. The query slice had **1,216 true links**. Each backend returned **14,000 candidate pairs** at 20 per source. The dense checkpoint was trained on **1,132 matched S1 anchors** from a separate training pilot.

| Backend | True links | Link recall | Complete-match recall | Retrieval time |
|---|---:|---:|---:|---:|
| Lexical with 4 workers and 24 rare grams | 993 | 81.66% | 64.02% | 5.0 s |
| Bi-encoder + HNSW | 917 | 75.41% | 47.26% | 0.8 s |

Both methods recovered 822 of the same links. Dense recovered 95 links missed by lexical. That is evidence for testing a hybrid. A simple union can exceed the fixed candidate budget, so its recall does not predict recall after capping.

The local reports live under `Dataset/blocking_pilot/` in `full_eval_lexical_fast_recall.json` and `full_eval_dense_recall.json`. The corresponding candidate TSVs have the same stems with `_candidates.tsv` in place of `_recall.json`. The user later observed about **2.8 S1 rows/s** in a full train-partition lexical run. A constant-rate extrapolation is roughly **175 hours** for 1,768,501 queries. The reported rate is an end-to-end observation. The dominant stage and full-run throughput have yet to be measured.

## Phase 1. Profile and speed up lexical retrieval

1. **Make a reproducible baseline.** Hold the S1 query slice, gallery, index settings, country scope, and candidate budget constant. Use a short slice to iterate and then a larger sample with common names, missing addresses, and cross-script cases. Record the command and effective config, CPU, worker count, local disk location, warm or cold state, and rates. Separate indexing time from query time.
2. **Instrument coarse stages.** Add optional batch-aggregated timings for normalization and gram preparation, document-frequency lookup, Tantivy search, stored ID fetches, rank fusion, and writing. Break lexical search out by field. Keep profiling disabled by default and use the existing progress conventions. Compare worker counts and local versus mounted storage under controlled conditions. The goal is to identify the dominant cost before changing retrieval logic.
3. **Try output-preserving changes first.** Cache immutable-index term frequencies and repeated field queries with bounded memory. Keep keys tied to the gallery/index, source, country, field, query terms, and depth as appropriate. If ID fetching is material, benchmark numeric ordinals in a fast field with batched lookup. Compare ordered candidate IDs and scores against the baseline, including tie cases, in addition to runtime and memory. Changes that alter heap tie behavior or score order need a separate evaluation.
4. **Test physical lexical sharding if posting-list search dominates.** Prototype an index per source and country behind a config setting. Preserve a documented strategy for blank countries and compare against the current source-wide index. A simpler country-specific query can change engine execution, and shard-local BM25 statistics can change results. Measure both quality and cost before choosing a default. Tune channel depth and gram caps as separate ablations.
5. **Test a hybrid only if needed.** Benchmark dense retrieval with selective lexical composite keys and a BM25 fallback for ambiguous queries. Tune fallback coverage and rank fusion on evaluation under the same per-source output budget. Compare recall, complete-match recovery, throughput, index time, disk, and peak memory. Preserve single-blocker baselines to explain where gains come from.

For any change advertised as preserving current behavior, verify candidate identity. For ranking changes, compare paired recall overall and by source, country, missing address, cross-script names, and name frequency. Report actual candidates per query and distinguish row coverage from recall on submitted rows. The current 350-query result is an initial reference, not a deployment benchmark.

## Phase 2. Add the pair classifier

The following module names are proposed and may be adjusted to fit the existing package:

| Proposed module | Responsibility |
|---|---|
| `code/matching/features.py` | Stream candidate pair rows, look up source records, and compute name, address, numeric, missingness, source, and blocker features. |
| `code/matching/labels.py` | Join candidate IDs to same-partition truth, retain positives and representative hard negatives, and track unsampled class rates. |
| `code/matching/model.py` | Train a logistic baseline and a gradient-boosted tree model, persist the feature schema and model settings, and batch-score pairs. |
| `code/matching/decision.py` | Convert scores to zero-or-more accepted matches per S1. Tune thresholds on evaluation, with optional target ownership and margin experiments. |
| `code/matching_config.json` | Feature choices, negative sampling, model settings, decision thresholds, and runtime settings. |

1. **Define labels and data boundaries.** Use ground-truth membership per S1 to label retrieved pairs within their split. Positives excluded by blocking remain missed in end-to-end evaluation. Retain hard negatives involving common names, shared addresses, and conflicting numbers. Keep evaluation and local test records out of fitting and negative mining.
2. **Build useful feature groups.** Include exact and fuzzy comparisons for raw and normalized names, IDF-weighted token overlap, address containment, component match/conflict flags, missingness, source indicators, and optional retrieval rank/score. Count rare versus common agreements. Keep corpus-derived feature statistics tied to their training provenance or explicitly document gallery-local features.
3. **Fit and select a decision rule.** Compare logistic regression and LightGBM or an equivalent tree model on the same candidates. Pick thresholds using per-S1 macro F0.5 on evaluation. Allow empty predictions and multiple accepted matches. Test any one-owner-per-target policy separately because that rule changes global decisions.
4. **Measure end to end.** Score the untouched local test once the blocker, feature set, model, and thresholds are chosen. Report blocking recall and final macro F0.5 separately. Include singleton handling and compare source/country slices. France has no labeled benchmark in the supplied training corpus.

## Phase 3. Package the competition run

1. Build the chosen indexes for the **official** `Dataset/test` gallery and query every test S1. Reuse the trained artifacts and fixed decision settings.
2. Emit `candidate_pairs.tsv` for the exact pairs scored by the final model and `matching_results.tsv` for accepted links. Include one row per test S1 in each file. Validate that target IDs exist in test S2/S3, lists have no duplicates, and accepted IDs are a subset of candidates.
3. Document reproduction commands, pinned dependencies, settings, evaluation results, and final runtime. Package the code, methodology, and outputs according to the problem statement.

## Copy into a new chat

> Read `README.md`, `docs/ARCHITECTURE.md`, and `docs/IMPLEMENTATION_PLAN.md`. This is an S1-anchored business entity resolution project with two implemented blockers and a planned pair classifier. The current priority is to profile slow full-scale lexical retrieval and improve throughput while measuring candidate recall and complete-match recall at the same per-source budget. The local 350-query benchmark and its limitations are described in the plan. Start from the current `generate_blocks.py retrieve` path, keep settings configurable, and preserve the existing candidate TSV and split boundaries.
